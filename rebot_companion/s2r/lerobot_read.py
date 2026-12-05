"""Reverse LeRobot v3.0 -> Sim ``.npz`` reader, decoder, and converter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import units
from ..lerobot_recorder import DATA_PATH, VIDEO_PATH
from ._common import (
    _VIDEO_TS_EPS_S,
    BRIDGE_FORMAT,
    S2RBridgeError,
    _atomic_stage,
    _check_dst_ready,
    _format_path_template,
    _read_json_dict,
    _require_finite_float,
    _require_pos_int,
    _require_strict_int,
    _resolve_safe_subpath,
    _RunningStats,
    _utc_now_iso,
    _validate_joint_names,
    _write_json,
)
from .images import _resolve_image_spec
from .profiles import (
    ProfileSpec,
    _matches_profile_canonical_order,
    _resolve_gripper_joint,
    check_joint_order,
    resolve_profile,
)
from .resample import _convert_rows_to_rad, _resample_episode, _resolve_unit_bounds


def _resolve_camera_key(features: dict[str, Any], camera_key: str | None) -> str:
    video_keys = [k for k, ft in features.items() if isinstance(ft, dict) and ft.get("dtype") == "video"]
    if camera_key is not None:
        if camera_key not in video_keys:
            raise S2RBridgeError(f"camera_key {camera_key!r} not found in dataset video features {video_keys!r}")
        return camera_key
    if len(video_keys) == 1:
        return video_keys[0]
    if not video_keys:
        raise S2RBridgeError("dataset has no video features (dtype='video')")
    raise S2RBridgeError(f"dataset has multiple video features {video_keys!r}; pass --camera-key to select one")


def _check_parquet_scalar_int_col(col: Any, label: str) -> None:
    import pyarrow as pa

    if not pa.types.is_integer(col.type):
        raise S2RBridgeError(f"{label} must have integer type, got {col.type}")
    if col.null_count > 0:
        raise S2RBridgeError(f"{label} contains {col.null_count} null value(s)")


def _read_episode_metadata(src: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    ep_dir = src / "meta" / "episodes"
    files = sorted(ep_dir.glob("chunk-*/*.parquet")) if ep_dir.is_dir() else []
    if not files:
        raise S2RBridgeError(f"no meta/episodes/chunk-*/*.parquet files found in {src}")
    rows: list[dict[str, Any]] = []
    for f in files:
        try:
            tbl = pq.read_table(f)
        except Exception as exc:
            raise S2RBridgeError(f"failed to read episode metadata {f}: {exc}") from exc
        if "episode_index" not in tbl.schema.names:
            raise S2RBridgeError(f"meta/episodes file {f} missing 'episode_index' column")
        for col_name in tbl.schema.names:
            if col_name in ("episode_index", "data/chunk_index", "data/file_index") or (
                col_name.startswith("videos/")
                and (col_name.endswith("/chunk_index") or col_name.endswith("/file_index"))
            ):
                _check_parquet_scalar_int_col(tbl.column(col_name), f"{f.name}:{col_name}")
        rows.extend(tbl.to_pylist())
    if not rows:
        raise S2RBridgeError(f"meta/episodes parquet files in {src} contain no episode rows")
    seen: set[int] = set()
    for row in rows:
        ep_idx = _require_strict_int(row.get("episode_index"), "meta/episodes episode_index", non_negative=True)
        if ep_idx in seen:
            raise S2RBridgeError(f"duplicate episode_index {ep_idx} in meta/episodes")
        seen.add(ep_idx)
    rows.sort(key=lambda r: _require_strict_int(r["episode_index"], "meta/episodes episode_index", non_negative=True))
    return rows


def _extract_parquet_int_1d(table: Any, col_name: str, label: str) -> np.ndarray:
    import pyarrow as pa

    col = table.column(col_name)
    if col.null_count > 0:
        raise S2RBridgeError(f"{label} contains {col.null_count} null value(s)")
    t = col.type
    if pa.types.is_integer(t):
        vals = col.to_pylist()
    elif (pa.types.is_fixed_size_list(t) and t.list_size == 1 and pa.types.is_integer(t.value_type)) or (
        (pa.types.is_list(t) or pa.types.is_large_list(t)) and pa.types.is_integer(t.value_type)
    ):
        raw = col.to_pylist()
        vals = []
        for idx, item in enumerate(raw):
            if not isinstance(item, list) or len(item) != 1:
                raise S2RBridgeError(f"{label}[{idx}] must be a 1-element integer list, got {item!r}")
            vals.append(item[0])
    else:
        raise S2RBridgeError(f"{label} must have integer type, got {t}")

    out = [_require_strict_int(v, f"{label}[{idx}]", non_negative=True) for idx, v in enumerate(vals)]
    return np.asarray(out, dtype=np.int64)


def _extract_parquet_float_1d(table: Any, col_name: str, label: str) -> np.ndarray:
    import pyarrow as pa

    col = table.column(col_name)
    if col.null_count > 0:
        raise S2RBridgeError(f"{label} contains {col.null_count} null value(s)")
    t = col.type
    if pa.types.is_floating(t) or pa.types.is_integer(t):
        vals = col.to_pylist()
    elif (
        pa.types.is_fixed_size_list(t)
        and t.list_size == 1
        and (pa.types.is_floating(t.value_type) or pa.types.is_integer(t.value_type))
    ) or (
        (pa.types.is_list(t) or pa.types.is_large_list(t))
        and (pa.types.is_floating(t.value_type) or pa.types.is_integer(t.value_type))
    ):
        raw = col.to_pylist()
        vals = []
        for idx, item in enumerate(raw):
            if not isinstance(item, list) or len(item) != 1:
                raise S2RBridgeError(f"{label}[{idx}] must be a 1-element numeric list, got {item!r}")
            vals.append(item[0])
    else:
        raise S2RBridgeError(f"{label} must have numeric type, got {t}")

    out = [_require_finite_float(v, f"{label}[{idx}]") for idx, v in enumerate(vals)]
    return np.asarray(out, dtype=np.float64)


def _load_data_file_episodes(
    data_file: Path, wanted_ep_indices: set[int], expected_dof: int
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not data_file.is_file():
        raise S2RBridgeError(f"data parquet file not found: {data_file}")
    required = ("episode_index", "frame_index", "timestamp", "observation.state", "action")
    try:
        missing = [c for c in required if c not in pq.read_schema(data_file).names]
        if missing:
            raise S2RBridgeError(f"{data_file} missing required columns: {missing}")
        tbl = pq.read_table(data_file, columns=list(required))
    except S2RBridgeError:
        raise
    except Exception as exc:
        raise S2RBridgeError(f"failed to read data parquet {data_file}: {exc}") from exc

    ep_col = _extract_parquet_int_1d(tbl, "episode_index", f"{data_file.name}:episode_index")
    fi_col = _extract_parquet_int_1d(tbl, "frame_index", f"{data_file.name}:frame_index")
    ts_col = _extract_parquet_float_1d(tbl, "timestamp", f"{data_file.name}:timestamp")
    for vec_col_name in ("observation.state", "action"):
        vcol = tbl.column(vec_col_name)
        if vcol.null_count > 0:
            raise S2RBridgeError(f"{data_file.name}:{vec_col_name} contains {vcol.null_count} null value(s)")
        vt = vcol.type
        if not (
            (pa.types.is_fixed_size_list(vt) or pa.types.is_list(vt) or pa.types.is_large_list(vt))
            and (pa.types.is_floating(vt.value_type) or pa.types.is_integer(vt.value_type))
        ):
            raise S2RBridgeError(f"{data_file.name}:{vec_col_name} must be a numeric list column, got {vt}")

    st_list = tbl.column("observation.state").to_pylist()
    ac_list = tbl.column("action").to_pylist()

    grouped: dict[int, list[int]] = {}
    for row_i, ep_val in enumerate(ep_col.tolist()):
        if ep_val in wanted_ep_indices:
            grouped.setdefault(ep_val, []).append(row_i)

    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ep_idx in sorted(wanted_ep_indices):
        idxs = grouped.get(ep_idx)
        if not idxs:
            raise S2RBridgeError(f"episode {ep_idx} has no rows in {data_file}")
        fi = fi_col[idxs]
        order = np.argsort(fi, kind="stable")
        fi_sorted = fi[order]
        if not np.array_equal(fi_sorted, np.arange(len(fi_sorted), dtype=np.int64)):
            raise S2RBridgeError(
                f"episode {ep_idx} frame_index must be contiguous 0..{len(fi_sorted) - 1} in {data_file}"
            )
        ordered = [idxs[o] for o in order.tolist()]
        ts = ts_col[ordered]
        try:
            st = np.asarray([st_list[i] for i in ordered], dtype=np.float64)
            ac = np.asarray([ac_list[i] for i in ordered], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise S2RBridgeError(f"episode {ep_idx} invalid state/action rows in {data_file}: {exc}") from exc
        if st.ndim != 2 or ac.shape != st.shape or st.shape[1] != expected_dof:
            raise S2RBridgeError(f"episode {ep_idx} invalid shape: {st.shape}/{ac.shape}, expected DOF={expected_dof}")
        if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(st)) and np.all(np.isfinite(ac))):
            raise S2RBridgeError(f"episode {ep_idx} contains non-finite timestamps, states, or actions")
        if len(ts) > 1 and not np.all(np.diff(ts) > 0.0):
            raise S2RBridgeError(f"episode {ep_idx} timestamps are not strictly increasing")
        out[ep_idx] = (ts, st, ac)
    return out


@dataclass
class _PendingVideoEpisode:
    out_idx: int
    ep_idx: int
    from_ts: float
    to_ts: float
    data_rel_ts: np.ndarray
    states_rad: np.ndarray
    actions_rad: np.ndarray


def _prepare_video_groups(
    src: Path,
    all_ep_rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    *,
    camera_key: str,
    data_path_tmpl: str,
    video_path_tmpl: str,
    dof: int,
    conv_kw: dict[str, Any],
) -> tuple[dict[Path, list[_PendingVideoEpisode]], dict[Path, int]]:
    vc_col, vf_col = f"videos/{camera_key}/chunk_index", f"videos/{camera_key}/file_index"
    vfrom_col, vto_col = f"videos/{camera_key}/from_timestamp", f"videos/{camera_key}/to_timestamp"
    req_cols = ("episode_index", "data/chunk_index", "data/file_index", vc_col, vf_col, vfrom_col, vto_col)

    all_rows_by_vpath: dict[Path, list[tuple[int, dict[str, Any]]]] = {}
    for row in all_ep_rows:
        missing = [c for c in req_cols if row.get(c) is None]
        if missing:
            raise S2RBridgeError(f"meta/episodes row for ep {row.get('episode_index')} missing columns: {missing}")
        ep_idx = _require_strict_int(row["episode_index"], "meta/episodes episode_index", non_negative=True)
        _require_strict_int(row["data/chunk_index"], f"ep {ep_idx} data/chunk_index", non_negative=True)
        _require_strict_int(row["data/file_index"], f"ep {ep_idx} data/file_index", non_negative=True)
        v_chunk = _require_strict_int(row[vc_col], f"ep {ep_idx} {vc_col}", non_negative=True)
        v_file = _require_strict_int(row[vf_col], f"ep {ep_idx} {vf_col}", non_negative=True)
        rel_v = _format_path_template(
            video_path_tmpl, "video_path", video_key=camera_key, chunk_index=v_chunk, file_index=v_file
        )
        vpath = _resolve_safe_subpath(src, rel_v, "video_path")
        all_rows_by_vpath.setdefault(vpath, []).append((ep_idx, row))
    video_ref_counts = {vp: len(items) for vp, items in all_rows_by_vpath.items()}

    data_groups: dict[Path, set[int]] = {}
    for row in selected_rows:
        ep_idx = _require_strict_int(row["episode_index"], "meta/episodes episode_index", non_negative=True)
        d_chunk = _require_strict_int(row["data/chunk_index"], f"ep {ep_idx} data/chunk_index", non_negative=True)
        d_file = _require_strict_int(row["data/file_index"], f"ep {ep_idx} data/file_index", non_negative=True)
        rel_d = _format_path_template(data_path_tmpl, "data_path", chunk_index=d_chunk, file_index=d_file)
        data_groups.setdefault(_resolve_safe_subpath(src, rel_d, "data_path"), set()).add(ep_idx)

    loaded_data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for dpath, ep_ids in data_groups.items():
        loaded_data.update(_load_data_file_episodes(dpath, ep_ids, dof))

    video_groups: dict[Path, list[_PendingVideoEpisode]] = {}
    for out_idx, row in enumerate(selected_rows):
        ep_idx = _require_strict_int(row["episode_index"], "meta/episodes episode_index", non_negative=True)
        from_ts = _require_finite_float(row[vfrom_col], f"ep {ep_idx} from_timestamp")
        to_ts = _require_finite_float(row[vto_col], f"ep {ep_idx} to_timestamp")
        if to_ts <= from_ts:
            raise S2RBridgeError(f"episode {ep_idx} has invalid video interval [{from_ts}, {to_ts}]")
        v_chunk = _require_strict_int(row[vc_col], f"ep {ep_idx} {vc_col}", non_negative=True)
        v_file = _require_strict_int(row[vf_col], f"ep {ep_idx} {vf_col}", non_negative=True)
        rel_v = _format_path_template(
            video_path_tmpl, "video_path", video_key=camera_key, chunk_index=v_chunk, file_index=v_file
        )
        vpath = _resolve_safe_subpath(src, rel_v, "video_path")
        if not vpath.is_file():
            raise S2RBridgeError(f"video file not found for episode {ep_idx}: {vpath}")
        ts, st_raw, ac_raw = loaded_data[ep_idx]
        video_groups.setdefault(vpath, []).append(
            _PendingVideoEpisode(
                out_idx=out_idx,
                ep_idx=ep_idx,
                from_ts=from_ts,
                to_ts=to_ts,
                data_rel_ts=ts - ts[0],
                states_rad=_convert_rows_to_rad(st_raw, **conv_kw),
                actions_rad=_convert_rows_to_rad(ac_raw, **conv_kw),
            )
        )

    for vpath, group in video_groups.items():
        all_intervals: list[tuple[float, float, int]] = []
        for ep_idx, row in all_rows_by_vpath.get(vpath, []):
            f_ts = _require_finite_float(row[vfrom_col], f"ep {ep_idx} from_timestamp")
            t_ts = _require_finite_float(row[vto_col], f"ep {ep_idx} to_timestamp")
            if t_ts <= f_ts:
                raise S2RBridgeError(f"episode {ep_idx} has invalid video interval [{f_ts}, {t_ts}]")
            all_intervals.append((f_ts, t_ts, ep_idx))
        all_intervals.sort(key=lambda item: (item[0], item[2]))
        for (prev_from, prev_to, prev_ep), (next_from, next_to, next_ep) in zip(all_intervals, all_intervals[1:]):
            if prev_to > next_from + _VIDEO_TS_EPS_S:
                raise S2RBridgeError(
                    f"overlapping video intervals in {vpath}: ep {prev_ep} "
                    f"[{prev_from}, {prev_to}] vs ep {next_ep} [{next_from}, {next_to}]"
                )
        group.sort(key=lambda e: (e.from_ts, e.ep_idx))
    return video_groups, video_ref_counts


def _decode_video_group(
    vpath: Path,
    group: list[_PendingVideoEpisode],
    *,
    is_packed: bool,
    src_fps: float,
    target_fps: int,
    target_h: int,
    target_w: int,
    resize_method: str,
    ep_out_dir: Path,
    state_stats: _RunningStats,
    action_stats: _RunningStats,
    written_out_indices: set[int],
) -> None:
    import av

    def _flush(ep: _PendingVideoEpisode, pts: list[float], frames: list[np.ndarray]) -> None:
        out_s, out_a, out_img = _resample_episode(
            ep_idx=ep.ep_idx,
            data_rel_ts=ep.data_rel_ts,
            states_rad=ep.states_rad,
            actions_rad=ep.actions_rad,
            video_rel_ts=np.asarray(pts, dtype=np.float64) - ep.from_ts,
            raw_frames=frames,
            src_fps=src_fps,
            target_fps=target_fps,
            target_h=target_h,
            target_w=target_w,
            resize_method=resize_method,
        )
        np.savez_compressed(ep_out_dir / f"ep_{ep.out_idx:04d}.npz", states=out_s, actions=out_a, images=out_img)
        state_stats.update(out_s)
        action_stats.update(out_a)
        written_out_indices.add(ep.out_idx)

    g_pos = 0
    cur_pts: list[float] = []
    cur_frames: list[np.ndarray] = []
    try:
        with av.open(str(vpath)) as container:
            if not container.streams.video:
                raise S2RBridgeError(f"video file {vpath} has no video stream")
            for frame_i, frame in enumerate(container.decode(video=0)):
                if g_pos >= len(group):
                    break
                if frame.time is None:
                    if is_packed:
                        raise S2RBridgeError(
                            f"packed video {vpath} yielded frame without timestamp (frame.time is None)"
                        )
                    t = frame_i / float(src_fps)
                else:
                    t = float(frame.time)
                    if not math.isfinite(t):
                        raise S2RBridgeError(f"video {vpath} yielded non-finite frame.time={frame.time!r}")

                while g_pos < len(group) and t >= group[g_pos].to_ts - _VIDEO_TS_EPS_S:
                    _flush(group[g_pos], cur_pts, cur_frames)
                    cur_pts, cur_frames = [], []
                    g_pos += 1
                if g_pos < len(group) and t >= group[g_pos].from_ts - _VIDEO_TS_EPS_S:
                    cur_pts.append(t)
                    cur_frames.append(frame.to_ndarray(format="rgb24"))
    except S2RBridgeError:
        raise
    except Exception as exc:
        raise S2RBridgeError(f"failed decoding video {vpath}: {exc}") from exc

    while g_pos < len(group):
        _flush(group[g_pos], cur_pts, cur_frames)
        cur_pts, cur_frames = [], []
        g_pos += 1


def lerobot_to_npz(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    camera_key: str | None = None,
    target_fps: int = 20,
    profile: str | Path | ProfileSpec = "b601dm",
    joint_names: Sequence[str] | None = None,
    reorder_joints: bool = False,
    unit_mode: str = "auto",
    calib_json: str | Path | None = None,
    preprocess_path: str | Path | None = None,
    image_size: tuple[int, int] | None = None,
    max_episodes: int | None = None,
) -> dict[str, Any]:
    """Convert a LeRobot v3.0 dataset directory into a Sim ``.npz`` dataset directory."""
    src, dst = Path(src_dir), Path(dst_dir)
    _check_dst_ready(dst)
    if not src.is_dir():
        raise S2RBridgeError(f"source directory not found: {src}")
    target_fps = _require_pos_int(target_fps, "target_fps")
    if max_episodes is not None:
        max_episodes = _require_pos_int(max_episodes, "max_episodes")
    target_h, target_w, resize_method, preprocess_sha256 = _resolve_image_spec(preprocess_path, image_size)

    info = _read_json_dict(src / "meta" / "info.json", "meta/info.json")
    ver = info.get("codebase_version")
    if not isinstance(ver, str) or not ver.startswith("v3.") or len(ver) <= 3:
        raise S2RBridgeError(f"unsupported LeRobot codebase_version {ver!r}; expected 'v3.x'")
    src_fps = _require_finite_float(info.get("fps"), "meta/info.json fps")
    if src_fps <= 0.0:
        raise S2RBridgeError(f"meta/info.json fps must be positive, got {src_fps!r}")
    features = info.get("features")
    if not isinstance(features, dict):
        raise S2RBridgeError("meta/info.json missing 'features' object")

    resolved_camera_key = _resolve_camera_key(features, camera_key)
    prof = resolve_profile(profile, info=info)
    state_feat, action_feat = features.get("observation.state"), features.get("action")
    if not isinstance(state_feat, dict) or not isinstance(action_feat, dict):
        raise S2RBridgeError("meta/info.json missing 'observation.state' or 'action' feature")
    state_names, action_names = state_feat.get("names"), action_feat.get("names")
    if action_names is None:
        raise S2RBridgeError("meta/info.json feature 'action' is missing 'names'")

    perm, canonical_names = check_joint_order(
        state_names, prof, reorder_joints=reorder_joints, explicit_joint_names=joint_names, action_names=action_names
    )
    dof = len(canonical_names)
    out_joint_names = (
        _validate_joint_names(list(joint_names), "joint_names")
        if joint_names is not None
        else list(prof.sim_joint_names)
    )

    try:
        resolved_mode = units.resolve_unit_mode(unit_mode, info, require_metadata=True)
    except ValueError as exc:
        msg = str(exc).replace("--action-units / --state-units", "--unit-mode")
        raise S2RBridgeError(msg) from exc

    gripper_joint, matched_profile_gripper = _resolve_gripper_joint(
        canonical_names, prof, explicit_joint_names=joint_names
    )
    effective_profile_label = prof.name if _matches_profile_canonical_order(canonical_names, prof) else "custom"
    limits, closed_rad, open_rad = _resolve_unit_bounds(
        resolved_mode,
        dof=dof,
        perm=perm,
        target_names=canonical_names,
        gripper_joint=gripper_joint,
        matched_profile_gripper=matched_profile_gripper,
        calib_json=calib_json,
        info=info,
        profile=prof,
    )

    data_path_tmpl, video_path_tmpl = info.get("data_path") or DATA_PATH, info.get("video_path") or VIDEO_PATH
    if not isinstance(data_path_tmpl, str) or not isinstance(video_path_tmpl, str):
        raise S2RBridgeError("meta/info.json must provide string 'data_path' and 'video_path'")

    all_ep_rows = _read_episode_metadata(src)
    selected_rows = all_ep_rows[:max_episodes] if max_episodes is not None else all_ep_rows
    conv_kw = dict(
        perm=perm,
        resolved_mode=resolved_mode,
        limits=limits,
        gripper_joint=gripper_joint,
        closed_rad=closed_rad,
        open_rad=open_rad,
    )
    video_groups, video_ref_counts = _prepare_video_groups(
        src,
        all_ep_rows,
        selected_rows,
        camera_key=resolved_camera_key,
        data_path_tmpl=data_path_tmpl,
        video_path_tmpl=video_path_tmpl,
        dof=dof,
        conv_kw=conv_kw,
    )

    state_stats = _RunningStats(dof)
    action_stats = _RunningStats(dof)
    written_out_indices: set[int] = set()
    with _atomic_stage(dst) as stage_dir:
        ep_out_dir = stage_dir / "episodes"
        ep_out_dir.mkdir(parents=True, exist_ok=True)
        for vpath, group in video_groups.items():
            is_packed = (
                video_ref_counts.get(vpath, 1) > 1
                or len(group) > 1
                or any(abs(e.from_ts) > _VIDEO_TS_EPS_S for e in group)
            )
            _decode_video_group(
                vpath,
                group,
                is_packed=is_packed,
                src_fps=src_fps,
                target_fps=target_fps,
                target_h=target_h,
                target_w=target_w,
                resize_method=resize_method,
                ep_out_dir=ep_out_dir,
                state_stats=state_stats,
                action_stats=action_stats,
                written_out_indices=written_out_indices,
            )

        num_episodes = len(selected_rows)
        if len(written_out_indices) != num_episodes:
            raise S2RBridgeError(f"wrote {len(written_out_indices)} episode(s), expected {num_episodes}")
        total_frames = int(state_stats.count)

        meta_dir = stage_dir / "meta"
        _write_json(
            meta_dir / "stats.json",
            {
                "observation.state": state_stats.finalize(),
                "action": action_stats.finalize(),
            },
        )
        _write_json(
            meta_dir / "info.json",
            {
                "scene": str(info.get("scene") or src.name),
                "robot": effective_profile_label,
                "fps": int(target_fps),
                "unit_mode": "rad",
                "joint_names": list(out_joint_names),
                "image_size_hw": [target_h, target_w],
                "num_episodes": num_episodes,
                "total_frames": total_frames,
                "source_format": "lerobot_v3",
                "camera_key": resolved_camera_key,
                "aspect_ratio_handling": "center_crop",
                "resize_method": resize_method,
            },
        )
        summary: dict[str, Any] = {
            "direction": "lerobot-to-npz",
            "src": str(src),
            "dst": str(dst),
            "episodes": num_episodes,
            "total_frames": total_frames,
            "source_fps": float(src_fps),
            "fps": int(target_fps),
            "camera_key": resolved_camera_key,
            "profile": effective_profile_label,
            "source_unit_mode": resolved_mode,
            "unit_mode": "rad",
            "joint_names": list(out_joint_names),
            "joint_permutation": list(perm),
            "image_size_hw": [target_h, target_w],
            "resize_method": resize_method,
        }
        _write_json(
            meta_dir / "s2r_bridge.json",
            {
                **summary,
                "format": BRIDGE_FORMAT,
                "created_at": _utc_now_iso(),
                "source_dir": str(src),
                "target_fps": int(target_fps),
                "source_joint_names": list(state_names),
                "reordered_joints": bool(perm != list(range(len(perm)))),
                "aspect_ratio_handling": "center_crop",
                "preprocess_path": str(preprocess_path) if preprocess_path is not None else None,
                "preprocess_config_sha256": preprocess_sha256,
            },
        )
    return summary
