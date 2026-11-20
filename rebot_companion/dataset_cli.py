"""``rebot-dataset``: move episodes between armd's episode store and LeRobot v3.0 datasets on the PC.

Needs pyarrow (``--extra record``); lerobot itself is not needed (the writer is
:class:`rebot_companion.lerobot_recorder.LeRobotRecorder`).

``export``: pull the episodes of one device dataset (``GET /api/v1/episodes``, ``/episodes/<id>/data``)
and write a LeRobot v3.0 dataset (state/action only, radians)::

    rebot-dataset export --host 192.168.42.1 --dataset default --out ./pick_v1 --fps 30

armd stores measured samples with armd-monotonic timestamps. Each episode is resampled to ``--fps``
by linear interpolation between neighbouring samples. A gap between samples longer than 2 frame
periods splits the episode into parts (``--on-gap split``, default) or stops the export
(``--on-gap refuse``); parts shorter than 2 frames are dropped and listed in ``meta/rebot.json``.
``meta/rebot.json`` keeps the provenance per output episode: device episode id, joint zero offsets
and revision, profile id, armd version, source, task, stale flag.

``push``: send episodes of a PC LeRobot dataset to the device (``POST /api/v1/episodes/import``) so
they can be replayed or used in sequences::

    rebot-dataset push --host 192.168.42.1 --dataset-dir ./pick_v1 --episodes 0,2

Values are converted to radians in armd joint order: the unit mode comes from ``meta/info.json``
``unit_mode`` (``rad``, ``deg``, ``so101_norm``; ``--units`` overrides), the joint order from the
feature names matched against armd's ``joint_names``. armd validates again (joint names/order, units,
finite values, soft limits, length, capture-time joint zero) and refuses with ``IMPORT_INVALID``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import io
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rebot._auth import pin_from_env
from rebot._http import host_url
from rebot.client import ArmdClient, ObservationSchema
from rebot.errors import ArmCommandRejected, RebotError

from . import units

MAX_GAP_FRAMES = 2.0
MIN_PART_FRAMES = 2
EXPORT_FORMAT = "rebot-export/v1"


class DatasetError(RuntimeError):
    """Export or push refused (message says why)."""


def armd_url(host: str) -> str:
    return host_url("http", host, 8765)


# --------------------------------------------------------------------------- episode files


def read_episode(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """armd episode parquet -> ``(timestamp float64 [n], state float64 [n, dof], action float64 [n, dof])``."""
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(data))
    missing = {"timestamp", "observation.state", "action"} - set(table.column_names)
    if missing:
        raise DatasetError(f"episode file lacks columns {sorted(missing)}")
    ts = np.asarray(table.column("timestamp").to_pylist(), dtype=np.float64)
    state = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float64)
    action = np.asarray(table.column("action").to_pylist(), dtype=np.float64)
    if state.ndim != 2 or action.shape != state.shape or len(ts) != len(state):
        raise DatasetError(
            f"episode file has inconsistent shapes: ts {ts.shape}, state {state.shape}, action {action.shape}"
        )
    return ts, state, action


def write_episode(timestamps: Sequence[float], state: np.ndarray, action: np.ndarray) -> bytes:
    """Episode parquet in armd's layout (``timestamp`` float64, list<float32> state / action)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {
            "timestamp": pa.array([float(t) for t in timestamps], pa.float64()),
            "observation.state": pa.array(np.asarray(state, np.float32).tolist(), pa.list_(pa.float32())),
            "action": pa.array(np.asarray(action, np.float32).tolist(), pa.list_(pa.float32())),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def resample(
    ts: np.ndarray, state: np.ndarray, action: np.ndarray, fps: float, max_gap_frames: float = MAX_GAP_FRAMES
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[float]]:
    """Resample measured samples onto a ``1/fps`` grid, split at gaps longer than ``max_gap_frames`` periods.

    Returns ``(parts, gaps_s)``: each part ``(state [m, dof], action [m, dof])``, linear interpolation
    between neighbouring samples; ``gaps_s`` the gaps that caused a split.
    """
    if len(ts) == 0:
        return [], []
    order = np.argsort(ts, kind="stable")
    ts, state, action = ts[order], state[order], action[order]
    keep = np.concatenate([[True], np.diff(ts) > 0])  # drop repeated timestamps
    ts, state, action = ts[keep], state[keep], action[keep]
    if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(state)) and np.all(np.isfinite(action))):
        raise DatasetError("episode has non-finite values")
    period = 1.0 / float(fps)
    limit = max_gap_frames * period
    dts = np.diff(ts)
    cuts = [i + 1 for i in np.nonzero(dts > limit + 1e-9)[0]]
    gaps = [float(dts[c - 1]) for c in cuts]
    parts = []
    for a, b in zip([0] + cuts, cuts + [len(ts)]):
        t = ts[a:b]
        n = int(math.floor((t[-1] - t[0]) / period + 1e-9)) + 1
        grid = t[0] + np.arange(n) * period
        cols = []
        for arr in (state[a:b], action[a:b]):
            cols.append(np.stack([np.interp(grid, t, arr[:, j]) for j in range(arr.shape[1])], axis=1))
        parts.append((cols[0], cols[1]))
    return parts, gaps


# --------------------------------------------------------------------------- export


def _list_all_episodes(client: ArmdClient, dataset: str, schema: ObservationSchema, page: int = 500) -> list[dict]:
    out: list[dict] = []
    seen: set = set()
    before = None
    while True:
        batch = client.get_episodes(dataset=dataset, limit=page, before=before, schema=schema)
        new = [e for e in batch if e.get("id") not in seen]
        out.extend(new)
        seen.update(e.get("id") for e in new)
        if len(batch) < page or not new:
            break
        before = new[-1].get("id")
    return out


def export_dataset(
    client: ArmdClient,
    dataset: str,
    out: str | Path,
    fps: int = 30,
    repo_id: str | None = None,
    on_gap: str = "split",
    include_aborted: bool = False,
    log: Any = print,
) -> dict:
    """Export device dataset ``dataset`` to ``out`` (LeRobot v3.0); returns the ``meta/rebot.json`` content."""
    from .lerobot_recorder import LeRobotRecorder

    if on_gap not in ("split", "refuse"):
        raise ValueError("on_gap must be 'split' or 'refuse'")
    if fps <= 0:
        raise ValueError("fps must be positive")
    schema = client.require_teach("episodes", "Exporting episodes")
    episodes = sorted(_list_all_episodes(client, dataset, schema), key=lambda e: (e.get("recorded_at") or "", e["id"]))
    skipped: list[dict] = []
    chosen = []
    for e in episodes:
        if e.get("outcome", "ok") != "ok" and not include_aborted:
            skipped.append({"episode_id": e["id"], "reason": f"outcome {e.get('outcome')}"})
        elif e.get("units", "rad") != "rad":
            skipped.append({"episode_id": e["id"], "reason": f"units {e.get('units')}"})
        else:
            chosen.append(e)
    if not chosen:
        raise DatasetError(
            f"dataset '{dataset}' has no episodes to export ({len(episodes)} listed, {len(skipped)} skipped)"
        )
    names = chosen[0].get("joint_names") or list(schema.joint_names)
    for e in chosen:
        if (e.get("joint_names") or names) != names:
            raise DatasetError(f"episode {e['id']} has joint_names {e.get('joint_names')}, others {names}")

    loaded = []
    for e in chosen:
        ts, state, action = read_episode(client.get_episode_data(e["id"], schema=schema))
        if state.shape[1] != len(names):
            raise DatasetError(f"episode {e['id']}: {state.shape[1]} joints, joint_names has {len(names)}")
        parts, gaps = resample(ts, state, action, fps)
        if gaps and on_gap == "refuse":
            raise DatasetError(
                f"episode {e['id']} has a gap of {max(gaps):.3f} s (> {MAX_GAP_FRAMES:g} frames at {fps} fps); "
                "nothing written. Use --on-gap split to split it"
            )
        loaded.append((e, len(ts), parts, gaps))

    rec = LeRobotRecorder(
        out,
        repo_id or f"rebot/{dataset}",
        fps=fps,
        camera_url=None,
        armd_host=None,
        joint_names=names,
        unit_mode="rad",
    )
    rec.use_schema(schema)
    rec.joint_names = list(names)
    rec._custom_joint_names = True
    rows: list[dict] = []
    for e, measured, parts, gaps in loaded:
        for k, (st, ac) in enumerate(parts):
            if len(st) < MIN_PART_FRAMES:
                skipped.append({"episode_id": e["id"], "part": k, "reason": f"{len(st)} frame(s) after a gap"})
                continue
            task = e.get("task") or ""
            rec.start_episode(task=task, sample=False)
            for s_row, a_row in zip(st, ac):
                rec.add_frame(s_row.tolist(), a_row.tolist())
            rec.stop_episode()
            idx = rec.save()
            rows.append(
                {
                    "episode_index": idx,
                    "episode_id": e["id"],
                    "part": k,
                    "parts": len(parts),
                    "gaps_s": [round(g, 4) for g in gaps],
                    "frames": int(len(st)),
                    "samples_measured": int(measured),
                    "task": task,
                    "source": e.get("source"),
                    "outcome": e.get("outcome"),
                    "recorded_at": e.get("recorded_at"),
                    "joint_zero": e.get("joint_zero"),
                    "profile_id": e.get("profile_id"),
                    "armd_version": e.get("armd_version"),
                    "stale": bool(e.get("stale", False)),
                    "sequence_id": e.get("sequence_id"),
                    "repeat_index": e.get("repeat_index"),
                }
            )
        log(f"episode {e['id']}: {measured} samples -> {len(parts)} part(s)" + (f", gaps {gaps}" if gaps else ""))
    if not rows:
        raise DatasetError("every episode part was shorter than 2 frames; nothing written")

    def distinct(key: str) -> Any:
        vals = []
        for r in rows:
            if r[key] not in vals:
                vals.append(r[key])
        return vals[0] if len(vals) == 1 else vals

    meta = {
        "format": EXPORT_FORMAT,
        "exported_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {"armd": client.base_url, "dataset": dataset},
        "fps": int(fps),
        "unit_mode": "rad",
        "joint_names": list(names),
        "profile_id": distinct("profile_id") if rows else schema.profile_id,
        "armd_version": distinct("armd_version"),
        "joint_zero": distinct("joint_zero"),
        "resample": {"method": "linear", "max_gap_frames": MAX_GAP_FRAMES, "on_gap": on_gap},
        "episodes": rows,
        "skipped": skipped,
    }
    path = Path(out) / "meta" / "rebot.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# --------------------------------------------------------------------------- push


def _read_local_dataset(root: Path) -> tuple[dict, dict[int, dict], dict[int, str]]:
    """``(info, {episode_index: {timestamp, state, action, task_index}}, {task_index: task})``."""
    import pyarrow.parquet as pq

    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise DatasetError(f"{root} is not a LeRobot dataset (meta/info.json missing)")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    files = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not files:
        raise DatasetError(f"{root} has no data/chunk-*/*.parquet files")
    episodes: dict[int, dict] = {}
    for f in files:
        t = pq.read_table(
            f,
            columns=["episode_index", "frame_index", "timestamp", "observation.state", "action"]
            + (["task_index"] if "task_index" in pq.read_schema(f).names else []),
        )
        d = t.to_pydict()
        for i, ep in enumerate(d["episode_index"]):
            e = episodes.setdefault(
                int(ep), {"frame_index": [], "timestamp": [], "state": [], "action": [], "task_index": None}
            )
            e["frame_index"].append(int(d["frame_index"][i]))
            e["timestamp"].append(float(d["timestamp"][i]))
            e["state"].append(d["observation.state"][i])
            e["action"].append(d["action"][i])
            if "task_index" in d:
                e["task_index"] = int(d["task_index"][i])
    for e in episodes.values():
        order = np.argsort(e["frame_index"], kind="stable")
        for k in ("timestamp", "state", "action"):
            e[k] = np.asarray(e[k], dtype=np.float64)[order]
    tasks: dict[int, str] = {}
    tpath = root / "meta" / "tasks.parquet"
    if tpath.is_file():
        td = pq.read_table(tpath).to_pydict()
        for ti, task in zip(td.get("task_index", []), td.get("task", [])):
            tasks[int(ti)] = str(task)
    return info, episodes, tasks


def joint_permutation(names: Sequence[str] | None, armd_names: Sequence[str], assume_order: bool = False) -> list[int]:
    """Index map ``perm`` with ``armd_vec[j] = dataset_vec[perm[j]]``; refuses names that do not match armd's."""
    n = len(armd_names)
    if names is not None and list(names) == list(armd_names):
        return list(range(n))
    if names is not None and len(names) == n and sorted(names) == sorted(armd_names):
        return [list(names).index(a) for a in armd_names]
    if assume_order and (names is None or len(names) == n):
        return list(range(n))
    raise DatasetError(
        f"dataset joint names {list(names) if names is not None else None} do not match armd's {list(armd_names)}; "
        "pass --assume-armd-order only when the columns are in armd's joint order"
    )


def convert_to_armd(
    values: np.ndarray,
    mode: str,
    perm: Sequence[int],
    schema: ObservationSchema,
    bounds: dict | None = None,
) -> np.ndarray:
    """Dataset rows (dataset joint order, ``mode`` units) -> armd radians in armd joint order.

    ``bounds``: ``info.json`` ``normalization_bounds`` (limits in dataset order, gripper closed/open rad) used
    when the dataset was written; else armd's current limits and gripper policy.
    """
    reordered = np.asarray(values, dtype=np.float64)[:, list(perm)]
    if mode == "rad":
        return reordered
    gj = schema.gripper_joint
    if bounds and isinstance(bounds.get("limits"), list) and len(bounds["limits"]) == len(perm):
        limits = [bounds["limits"][p] for p in perm]
        closed, opened = bounds.get("closed_rad"), bounds.get("open_rad")
    else:
        limits = list(schema.limits)
        closed, opened = (
            units.resolve_schema_gripper_bounds(schema.gripper_policy, schema.limits, gj)
            if gj is not None
            else (None, None)
        )
    if mode == "so101_norm" and gj is None:
        raise DatasetError("so101_norm needs armd's gripper_joint in the schema")
    out = [
        units.to_armd(row, mode, limits=limits, gripper_joint=gj, closed_rad=closed, open_rad=opened)
        for row in reordered
    ]
    return np.asarray(out, dtype=np.float64)


def _check_limits(arr: np.ndarray, schema: ObservationSchema, what: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise DatasetError(f"{what} has non-finite values")
    for j, lim in enumerate(schema.limits[: arr.shape[1]]):
        lo, hi = float(lim.min_position), float(lim.max_position)
        bad = np.nonzero((arr[:, j] < lo - 1e-6) | (arr[:, j] > hi + 1e-6))[0]
        if len(bad):
            name = schema.joint_names[j] if j < len(schema.joint_names) else j
            raise DatasetError(
                f"{what}: joint {name} = {arr[bad[0], j]:.4f} rad "
                f"outside the soft limits [{lo:.3f}, {hi:.3f}] (frame {int(bad[0])}); check --units"
            )


def push_dataset(
    client: ArmdClient,
    root: str | Path,
    episodes: Sequence[int] | None = None,
    dataset: str = "default",
    task: str | None = None,
    unit_mode: str = "auto",
    assume_armd_order: bool = False,
    dry_run: bool = False,
    log: Any = print,
) -> list[dict]:
    """Push episodes of a PC LeRobot dataset to armd; returns ``[{episode_index, id | error}]``."""
    root = Path(root)
    schema = client.require_teach("episodes", "Importing episodes")
    info, eps, tasks = _read_local_dataset(root)
    feats = info.get("features") or {}
    names = (feats.get("observation.state") or {}).get("names")
    action_names = (feats.get("action") or {}).get("names")
    if action_names is not None and names is not None and list(action_names) != list(names):
        raise DatasetError(f"observation.state names {names} differ from action names {action_names}")
    perm = joint_permutation(names, schema.joint_names, assume_armd_order)
    try:
        mode = units.resolve_unit_mode(unit_mode, info, require_metadata=False)
    except ValueError as exc:
        raise DatasetError(str(exc)) from exc
    provenance: dict[int, dict] = {}
    rebot_meta = root / "meta" / "rebot.json"
    if rebot_meta.is_file():
        for row in json.loads(rebot_meta.read_text(encoding="utf-8")).get("episodes") or []:
            provenance[int(row["episode_index"])] = row
    wanted = sorted(eps) if episodes is None else [int(i) for i in episodes]
    missing = [i for i in wanted if i not in eps]
    if missing:
        raise DatasetError(f"episodes {missing} not in {root} (has {sorted(eps)})")
    fps = float(info.get("fps") or 30)
    results = []
    for i in wanted:
        e = eps[i]
        what = f"episode {i}"
        try:
            state = convert_to_armd(e["state"], mode, perm, schema, info.get("normalization_bounds"))
            action = convert_to_armd(e["action"], mode, perm, schema, info.get("normalization_bounds"))
            _check_limits(state, schema, f"{what} observation.state")
            _check_limits(action, schema, f"{what} action")
        except (DatasetError, ValueError) as exc:
            results.append({"episode_index": i, "error": "LOCAL_CHECK", "reason": str(exc)})
            log(f"{what}: not pushed: {exc}")
            continue
        ts = e["timestamp"] - e["timestamp"][0]
        prov = provenance.get(i, {})
        side: dict = {
            "dataset": dataset,
            "task": task if task is not None else tasks.get(e["task_index"], prov.get("task", "")),
            "source": "import",
            "outcome": "ok",
            "recorded_at": prov.get("recorded_at") or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_s": round(float(ts[-1]), 6),
            "frames": int(len(ts)),
            "joint_names": list(schema.joint_names),
            "units": "rad",
            "fps_nominal": fps,
            "profile_id": info.get("profile_id") or prov.get("profile_id") or schema.profile_id,
            "origin": {"dataset_dir": root.name, "episode_index": i, "unit_mode": mode},
        }
        if prov.get("joint_zero") is not None:
            side["joint_zero"] = prov["joint_zero"]
        if dry_run:
            results.append({"episode_index": i, "dry_run": True, "frames": len(ts), "unit_mode": mode})
            log(f"{what}: {len(ts)} frames ok (dry run, unit_mode {mode})")
            continue
        try:
            reply = client.import_episode(write_episode(ts, state, action), side)
        except ArmCommandRejected as exc:
            reason = exc.raw.get("reason") or exc.message
            results.append({"episode_index": i, "error": exc.code, "reason": reason})
            log(f"{what}: refused by armd: {exc.code}: {reason}")
            continue
        results.append({"episode_index": i, "id": reply.get("id"), "frames": len(ts), "unit_mode": mode})
        log(f"{what}: imported as {reply.get('id')} ({len(ts)} frames, from {mode})")
    return results


# --------------------------------------------------------------------------- CLI


def _episode_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _add_operator_args(p: argparse.ArgumentParser) -> None:
    """armd operator auth (rebot-armd >= 1.4.1 with an operator PIN): episode import is operator-only."""
    p.add_argument(
        "--operator-pin",
        default=None,
        help="armd operator PIN; operator-only calls unlock on demand (default $REBOT_OPERATOR_PIN, preferred: "
        "a command-line value shows in the process list)",
    )
    p.add_argument("--operator-token", default=None, help="operator bearer token (default $REBOT_OPERATOR_TOKEN)")
    p.add_argument(
        "--allow-insecure-auth",
        action="store_true",
        default=None,
        help="allow sending the PIN / token over plain http:// to a non-loopback host such as 192.168.42.1 "
        "(default $REBOT_ALLOW_INSECURE_OPERATOR_AUTH)",
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rebot-dataset", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="device dataset -> LeRobot v3.0 dataset on this PC")
    ex.add_argument("--host", required=True, help="armd host (192.168.42.1, host:port or URL)")
    ex.add_argument("--dataset", required=True, help="device dataset name")
    ex.add_argument("--out", required=True, help="output directory (new or empty)")
    ex.add_argument("--fps", type=int, default=30)
    ex.add_argument("--repo-id", default=None, help="LeRobot repo id (default rebot/<dataset>)")
    ex.add_argument(
        "--on-gap",
        choices=("split", "refuse"),
        default="split",
        help="what to do with a sample gap > 2 frames (default split)",
    )
    ex.add_argument("--include-aborted", action="store_true", help="also export episodes with outcome aborted")
    _add_operator_args(ex)
    pu = sub.add_parser("push", help="LeRobot dataset on this PC -> device episodes (import)")
    pu.add_argument("--host", required=True)
    pu.add_argument("--dataset-dir", required=True, help="LeRobot v3.0 dataset root")
    pu.add_argument("--episodes", type=_episode_list, default=None, help="e.g. 0,2,5-7 (default all)")
    pu.add_argument("--dataset", default="default", help="device dataset to import into")
    pu.add_argument("--task", default=None, help="task for every pushed episode (default the dataset's task)")
    pu.add_argument(
        "--units",
        choices=("auto",) + units.SUPPORTED_UNIT_MODES,
        default="auto",
        help="units of the dataset values (default: info.json unit_mode, else rad)",
    )
    pu.add_argument(
        "--assume-armd-order",
        action="store_true",
        help="joint names differ from armd's but the columns are in armd's joint order",
    )
    pu.add_argument("--dry-run", action="store_true", help="convert and check only, send nothing")
    _add_operator_args(pu)
    args = ap.parse_args(argv)
    client = ArmdClient(
        armd_url(args.host),
        timeout_sec=10.0,
        operator_token=args.operator_token,  # None: $REBOT_OPERATOR_TOKEN
        operator_pin=args.operator_pin or pin_from_env(),
        allow_insecure_operator_auth=args.allow_insecure_auth,  # None: $REBOT_ALLOW_INSECURE_OPERATOR_AUTH
    )

    def log(msg: str) -> None:
        print(msg, file=sys.stderr)

    try:
        if args.cmd == "export":
            meta = export_dataset(
                client,
                args.dataset,
                args.out,
                fps=args.fps,
                repo_id=args.repo_id,
                on_gap=args.on_gap,
                include_aborted=args.include_aborted,
                log=log,
            )
            print(json.dumps({"out": args.out, "episodes": len(meta["episodes"]), "skipped": meta["skipped"]}))
            return 0
        results = push_dataset(
            client,
            args.dataset_dir,
            episodes=args.episodes,
            dataset=args.dataset,
            task=args.task,
            unit_mode=args.units,
            assume_armd_order=args.assume_armd_order,
            dry_run=args.dry_run,
            log=log,
        )
        print(json.dumps(results))
        return 1 if any("error" in r for r in results) else 0
    except (DatasetError, RebotError, ValueError) as exc:
        print(f"rebot-dataset: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
