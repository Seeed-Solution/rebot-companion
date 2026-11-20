"""``rebot-dataset`` export / push against the fake armd's teach v1 episode store.

The ``LeRobotDataset`` load of an exported dataset runs when ``lerobot`` is importable or
``REBOT_LEROBOT_PYTHON`` names a venv python with ``lerobot[dataset]`` 0.6.1 / 0.7.0, else it skips.
"""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
from fake_armd import DOF, HOME, episode_parquet, q

pq = pytest.importorskip("pyarrow.parquet")

from rebot.client import ObservationSchema  # noqa: E402
from rebot_companion import units  # noqa: E402
from rebot_companion.dataset_cli import (  # noqa: E402
    DatasetError,
    convert_to_armd,
    export_dataset,
    joint_permutation,
    main,
    push_dataset,
    read_episode,
    resample,
)
from rebot_companion.lerobot_recorder import LeRobotRecorder  # noqa: E402

NAMES = [f"joint_{i + 1}" for i in range(DOF)]


@pytest.fixture
def teach_armd(armd):
    armd.devplat = True
    armd.teach = True
    return armd


def read_local(root):
    info = json.loads((root / "meta/info.json").read_text())
    table = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pydict()
    return info, table


# --------------------------------------------------------------------------- resampling


def test_resample_linear_onto_the_fps_grid():
    ts = 10.0 + np.arange(51) * 0.02  # 50 Hz for 1 s
    state = np.stack([ts - 10.0] * 2, axis=1)
    parts, gaps = resample(ts, state, state * 2, 30)
    assert gaps == [] and len(parts) == 1
    st, ac = parts[0]
    assert len(st) == 31  # 0, 1/30, ..., 1.0
    assert st[:, 0] == pytest.approx(np.arange(31) / 30, abs=1e-9)
    assert ac[:, 1] == pytest.approx(2 * np.arange(31) / 30, abs=1e-9)


def test_resample_splits_only_at_gaps_longer_than_two_frames():
    a = np.arange(0.0, 0.5, 0.02)
    b = a[-1] + 0.06 + np.arange(0.0, 0.3, 0.02)  # 0.06 s < 2 frames at 30 fps: kept
    ts = np.concatenate([a, b])
    st = np.zeros((len(ts), 2))
    parts, gaps = resample(ts, st, st, 30)
    assert len(parts) == 1 and gaps == []
    c = b[-1] + 0.2 + np.arange(0.0, 0.3, 0.02)  # 0.2 s > 2 frames: split
    ts = np.concatenate([ts, c])
    st = np.zeros((len(ts), 2))
    parts, gaps = resample(ts, st, st, 30)
    assert len(parts) == 2 and gaps == [pytest.approx(0.2)]
    with pytest.raises(DatasetError):
        resample(np.array([0.0, 0.1]), np.array([[0.0], [math.nan]]), np.zeros((2, 1)), 30)


def test_read_episode_rejects_missing_columns():
    import pyarrow as pa

    buf = io.BytesIO()
    pq.write_table(pa.table({"timestamp": [0.0]}), buf)
    with pytest.raises(DatasetError, match="lacks columns"):
        read_episode(buf.getvalue())


# --------------------------------------------------------------------------- export


def test_export_round_trip(teach_armd, tmp_path):
    a = teach_armd.add_episode(frames=51, dataset="pick", task="pick the cup", sequence_id="S1", repeat_index=0)
    b = teach_armd.add_episode(frames=26, dataset="pick", task="place it")
    teach_armd.add_episode(dataset="other")
    teach_armd.add_episode(dataset="pick", outcome="aborted")
    teach_armd.stale_ids.add(b["id"])
    out = tmp_path / "pick_v1"
    meta = export_dataset(teach_armd.client, "pick", out, fps=30, log=lambda m: None)

    info, table = read_local(out)
    assert info["codebase_version"] == "v3.0" and info["fps"] == 30 and info["total_episodes"] == 2
    assert info["features"]["observation.state"]["names"] == NAMES and info["unit_mode"] == "rad"
    assert info["total_frames"] == 31 + 16  # 1.0 s and 0.5 s at 30 fps
    ep = np.asarray(table["episode_index"])
    st = np.asarray(table["observation.state"])
    j1 = st[ep == 0][:, 0]
    assert j1 == pytest.approx(0.2 * np.arange(31) / 30, abs=1e-6)  # J1 ramp 0 -> 0.2 rad over 1 s
    assert st[0][5] == pytest.approx(HOME[5], abs=1e-6)
    assert table["timestamp"][:3] == pytest.approx([0.0, 1 / 30, 2 / 30], abs=1e-6)
    tasks = pq.read_table(out / "meta/tasks.parquet").to_pydict()
    assert sorted(tasks["task"]) == ["pick the cup", "place it"]
    stats = json.loads((out / "meta/stats.json").read_text())
    assert {"observation.state", "action"} <= set(stats)

    rebot = json.loads((out / "meta/rebot.json").read_text())
    assert rebot == meta and rebot["format"] == "rebot-export/v1"
    assert rebot["profile_id"] == "b601dm" and rebot["armd_version"] == "1.5.0-test"
    assert rebot["joint_zero"] == {"offsets_rad": [0.0] * DOF, "rev": 3}
    rows = rebot["episodes"]
    assert [r["episode_id"] for r in rows] == [a["id"], b["id"]]
    assert rows[0]["sequence_id"] == "S1" and rows[0]["samples_measured"] == 51 and rows[0]["frames"] == 31
    assert rows[1]["stale"] is True
    assert [s["reason"] for s in rebot["skipped"]] == ["outcome aborted"]


def test_export_splits_or_refuses_a_gap(teach_armd, tmp_path):
    side = teach_armd.add_episode(frames=10, dataset="g", task="t")
    ts = [0.0 + i * 0.02 for i in range(20)] + [0.6 + i * 0.02 for i in range(20)]
    states = [q(0.01 * i) for i in range(40)]
    teach_armd.episode_data[side["id"]] = episode_parquet(ts, states, states)
    with pytest.raises(DatasetError, match="gap of 0.220 s"):
        export_dataset(teach_armd.client, "g", tmp_path / "refused", on_gap="refuse", log=lambda m: None)
    assert not (tmp_path / "refused").exists()
    meta = export_dataset(teach_armd.client, "g", tmp_path / "split", log=lambda m: None)
    assert [(r["part"], r["parts"]) for r in meta["episodes"]] == [(0, 2), (1, 2)]
    assert meta["episodes"][0]["gaps_s"] == [pytest.approx(0.22, abs=1e-3)]
    info, _ = read_local(tmp_path / "split")
    assert info["total_episodes"] == 2


def test_export_cli(teach_armd, tmp_path, capsys, monkeypatch):
    import rebot_companion.dataset_cli as cli

    teach_armd.add_episode(dataset="d", task="x")
    real = cli.ArmdClient
    monkeypatch.setattr(cli, "ArmdClient", lambda url, **kw: real(url, transport=teach_armd.transport, **kw))
    assert main(["export", "--host", teach_armd.url, "--dataset", "d", "--out", str(tmp_path / "o")]) == 0
    assert json.loads(capsys.readouterr().out)["episodes"] == 1
    assert main(["export", "--host", teach_armd.url, "--dataset", "empty", "--out", str(tmp_path / "e")]) == 2
    assert "no episodes to export" in capsys.readouterr().err


def test_push_cli_operator_pin_and_token(teach_armd, tmp_path, capsys, monkeypatch):
    """armd with an operator PIN refuses the import without credentials; --operator-pin / the token work."""
    import rebot_companion.dataset_cli as cli

    for var in ("REBOT_OPERATOR_PIN", "REBOT_OPERATOR_TOKEN", "REBOT_ALLOW_INSECURE_OPERATOR_AUTH"):
        monkeypatch.delenv(var, raising=False)
    real = cli.ArmdClient
    monkeypatch.setattr(cli, "ArmdClient", lambda url, **kw: real(url, transport=teach_armd.transport, **kw))
    teach_armd.operator_pin = "123456"
    write_local(tmp_path / "ds", teach_armd.client.get_schema(), unit_mode="rad")
    push = ["push", "--host", teach_armd.url, "--dataset-dir", str(tmp_path / "ds"), "--dataset", "mine"]

    assert main(push) == 1
    refused = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert [r["error"] for r in refused] == ["OPERATOR_REQUIRED"] and teach_armd.imports == []

    assert main([*push, "--operator-pin", "123456"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])[0]["id"] and len(teach_armd.imports) == 1
    assert teach_armd.unlocks == ["123456"]

    token = real(teach_armd.url, transport=teach_armd.transport).unlock_operator("123456")["token"]
    monkeypatch.setenv("REBOT_OPERATOR_TOKEN", token)
    assert main(push) == 0 and len(teach_armd.imports) == 2  # token from the environment

    monkeypatch.delenv("REBOT_OPERATOR_TOKEN")
    remote = ["push", "--host", "192.168.42.1", "--dataset-dir", str(tmp_path / "ds"), "--operator-pin", "123456"]
    assert main(remote) == 2  # plaintext to a non-loopback host: refused before the PIN is sent
    assert "INSECURE_TRANSPORT" in capsys.readouterr().err
    assert teach_armd.unlocks == ["123456", "123456"]


def test_export_needs_teach(armd, tmp_path):
    armd.devplat = True
    from rebot import UnsupportedError

    with pytest.raises(UnsupportedError):
        export_dataset(armd.client, "d", tmp_path / "x", log=lambda m: None)


# --------------------------------------------------------------------------- push


def write_local(root, schema, unit_mode="rad", names=None, rows=None, task="wave"):
    """A PC LeRobot dataset with one episode: J1 0 -> 0.3 rad, gripper half open."""
    rec = LeRobotRecorder(root, "t/local", fps=30, camera_url=None, armd_host=None, unit_mode=unit_mode,
                          joint_names=names or NAMES)
    rec.use_schema(schema)
    if names:
        rec.joint_names = list(names)
        rec._custom_joint_names = True
    rows = rows or [q(0.3 * i / 19)[:6] + [-2.85] for i in range(20)]
    rec.start_episode(task=task, sample=False)
    for r in rows:
        rec.add_frame(r, r)
    rec.stop_episode()
    rec.save()
    return rows


@pytest.mark.parametrize("mode", ["rad", "deg", "so101_norm"])
def test_push_converts_units_to_rad(teach_armd, tmp_path, mode):
    schema = teach_armd.client.get_schema()
    rows = write_local(tmp_path / "ds", schema, unit_mode=mode)
    info = json.loads((tmp_path / "ds/meta/info.json").read_text())
    assert info["unit_mode"] == mode
    res = push_dataset(teach_armd.client, tmp_path / "ds", dataset="mine", log=lambda m: None)
    assert len(res) == 1 and res[0]["unit_mode"] == mode and res[0]["id"]
    data, side = teach_armd.imports[-1]
    ts, st, ac = read_episode(data)
    assert st == pytest.approx(np.asarray(rows), abs=2e-4)  # float32 dataset values
    assert ts == pytest.approx(np.arange(20) / 30, abs=1e-6)
    assert side["units"] == "rad" and side["joint_names"] == NAMES and side["task"] == "wave"
    assert side["dataset"] == "mine" and side["source"] == "import" and side["frames"] == 20
    assert side["origin"]["unit_mode"] == mode
    assert teach_armd.episodes[res[0]["id"]]["dataset"] == "mine"


def test_push_reorders_joints_and_refuses_unknown_names(teach_armd, tmp_path):
    schema = teach_armd.client.get_schema()
    names = list(reversed(NAMES))
    rows = [list(reversed(q(0.1)[:6] + [-1.0]))] * 5
    write_local(tmp_path / "rev", schema, names=names, rows=rows)
    res = push_dataset(teach_armd.client, tmp_path / "rev", log=lambda m: None)
    _, st, _ = read_episode(teach_armd.imports[-1][0])
    assert res[0]["id"] and st[0] == pytest.approx(q(0.1)[:6] + [-1.0], abs=1e-6)
    assert joint_permutation(["b", "a"], ["a", "b"]) == [1, 0]
    with pytest.raises(DatasetError, match="do not match"):
        joint_permutation(["shoulder_pan.pos", "x"], ["a", "b"])
    assert joint_permutation(["s", "x"], ["a", "b"], assume_order=True) == [0, 1]


def test_push_checks_limits_locally_and_reports_armd_refusals(teach_armd, tmp_path):
    schema = teach_armd.client.get_schema()
    write_local(tmp_path / "ds", schema)
    teach_armd.import_reason = "joint_zero differs from the current calibration"
    res = push_dataset(teach_armd.client, tmp_path / "ds", log=lambda m: None)
    assert res == [{"episode_index": 0, "error": "IMPORT_INVALID", "reason": teach_armd.import_reason}]
    teach_armd.import_reason = None
    # degrees read as radians would leave the soft limits: refused before sending
    write_local(tmp_path / "deg", schema, unit_mode="deg")
    res = push_dataset(teach_armd.client, tmp_path / "deg", unit_mode="rad", log=lambda m: None)
    assert res[0]["error"] == "LOCAL_CHECK" and "outside the soft limits" in res[0]["reason"]
    assert len(teach_armd.imports) == 0
    with pytest.raises(DatasetError, match="not in"):
        push_dataset(teach_armd.client, tmp_path / "ds", episodes=[3], log=lambda m: None)
    assert push_dataset(teach_armd.client, tmp_path / "ds", dry_run=True, log=lambda m: None)[0]["dry_run"]
    assert len(teach_armd.imports) == 0


def test_convert_so101_norm_uses_recorded_bounds():
    schema = ObservationSchema.from_dict(
        {
            "dof": 3,
            "arm_dof": 2,
            "gripper_joint": 2,
            "joint_names": ["a", "b", "g"],
            "limits": [{"name": n, "min_position": -1.0, "max_position": 1.0, "max_velocity": 1, "max_acceleration": 1}
                       for n in "abg"],
            "gripper_policy": {"closed_rad": 0.0, "open_rad": 1.0},
        }
    )
    bounds = {"limits": [[-2.0, 2.0], [-1.0, 1.0], [0.0, 1.0]], "closed_rad": 0.0, "open_rad": -2.0}
    out = convert_to_armd(np.array([[50.0, -100.0, 50.0]]), "so101_norm", [0, 1, 2], schema, bounds)
    assert out[0] == pytest.approx([1.0, -1.0, -1.0])
    out = convert_to_armd(np.array([[50.0, -100.0, 50.0]]), "so101_norm", [0, 1, 2], schema)
    expected = units.to_armd([50.0, -100.0, 50.0], "so101_norm", limits=schema.limits, gripper_joint=2,
                             closed_rad=0.0, open_rad=1.0)
    assert out[0] == pytest.approx(expected)


def test_export_then_push_keeps_provenance(teach_armd, tmp_path):
    teach_armd.add_episode(frames=31, dataset="pick", task="pick the cup")
    export_dataset(teach_armd.client, "pick", tmp_path / "x", log=lambda m: None)
    res = push_dataset(teach_armd.client, tmp_path / "x", dataset="back", log=lambda m: None)
    side = teach_armd.imports[-1][1]
    assert res[0]["id"] and side["task"] == "pick the cup"
    assert side["joint_zero"] == {"offsets_rad": [0.0] * DOF, "rev": 3}
    assert side["recorded_at"] == "2026-11-19T10:00:00Z"


# --------------------------------------------------------------------------- LeRobotDataset (optional)

LOAD_SCRIPT = r"""
import json, sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(sys.argv[2], root=sys.argv[1])
items = [ds[i] for i in (0, 30, len(ds) - 1)]
print(json.dumps({"len": len(ds), "episodes": ds.num_episodes, "fps": ds.fps,
                  "ep": [int(x["episode_index"]) for x in items], "frame": [int(x["frame_index"]) for x in items],
                  "j1": [float(x["observation.state"][0]) for x in items], "task": [x["task"] for x in items]}))
"""


def lerobot_python():
    try:
        import lerobot  # noqa: F401

        return sys.executable
    except ImportError:
        return os.environ.get("REBOT_LEROBOT_PYTHON") or None


def test_exported_dataset_loads_with_lerobot(teach_armd, tmp_path):
    python = lerobot_python()
    if python is None:
        pytest.skip("lerobot not importable; set REBOT_LEROBOT_PYTHON to a venv python with lerobot[dataset]")
    teach_armd.add_episode(frames=51, dataset="pick", task="pick the cup")
    teach_armd.add_episode(frames=26, dataset="pick", task="place it")
    export_dataset(teach_armd.client, "pick", tmp_path / "lr", repo_id="rebot/pick", log=lambda m: None)
    res = subprocess.run(
        [python, "-c", LOAD_SCRIPT, str(tmp_path / "lr"), "rebot/pick"],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    assert res.returncode == 0, res.stderr[-3000:]
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out["len"] == 47 and out["episodes"] == 2 and out["fps"] == 30
    assert out["ep"] == [0, 0, 1] and out["frame"] == [0, 30, 15]
    assert out["j1"][1] == pytest.approx(0.2, abs=1e-5)
    assert out["task"] == ["pick the cup", "pick the cup", "place it"]
