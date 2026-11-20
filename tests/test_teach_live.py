"""Teach v1 against a running armd (opt-in): sequences, recording, episodes, datasets, rebot-dataset export / push.

Skipped unless ``REBOT_LIVE_ARMD`` names an armd started with the mock (or sim) follower, e.g.::

    armd --follower mock --config kits/recamera-b601dm/profile/rebot-b601dm.json --port 18930 \\
        --episodes-dir /tmp/eps   # with ARMD_POSES / ARMD_SEQUENCES / ARMD_CALIBRATION in a scratch dir
    REBOT_LIVE_ARMD=127.0.0.1:18930 uv run --extra record pytest -q tests/test_teach_live.py -s

For an armd started with ``--operator-pin <pin>``, also set ``REBOT_LIVE_PIN=<pin>``: the SDK calls unlock with
it, ``rebot-dataset`` gets ``--operator-pin``, and a push without credentials is checked to fail with
``OPERATOR_REQUIRED`` first.

Never point it at a real arm: it moves the arm, stores poses, a sequence, two datasets and episodes on the
device (it deletes the sequence and the poses at the end; episodes and datasets stay). The LeRobot load of
the export runs when lerobot is importable or ``REBOT_LEROBOT_PYTHON`` names a venv python with
``lerobot[dataset]`` (0.6.1 / 0.7.0); otherwise that part is skipped and says so.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

LIVE = os.environ.get("REBOT_LIVE_ARMD")
PIN = os.environ.get("REBOT_LIVE_PIN") or None  # armd started with --operator-pin
pytestmark = pytest.mark.skipif(not LIVE, reason="set REBOT_LIVE_ARMD=host:port of a mock-follower armd to run")

A = [0.2, -0.3, -0.4, 0.3, 0.1, 0.5, 0.0]
B = [-0.2, -0.3, -0.4, 0.3, -0.1, 0.5, 0.0]

LOAD = r"""
import json, sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(sys.argv[2], root=sys.argv[1])
items = [ds[i] for i in (0, len(ds) - 1)]
print(json.dumps({"len": len(ds), "episodes": ds.num_episodes, "fps": ds.fps,
                  "tasks": [x["task"] for x in items], "dof": len(items[0]["observation.state"])}))
"""


def _lerobot_python():
    try:
        import lerobot  # noqa: F401

        return sys.executable
    except ImportError:
        return os.environ.get("REBOT_LEROBOT_PYTHON") or None


def test_teach_round_trip_against_armd(tmp_path, capsys, monkeypatch):
    pytest.importorskip("pyarrow", reason="rebot-dataset needs pyarrow (uv run --extra record)")
    from rebot import Arm, ArmCommandRejected
    from rebot.teach import gripper_step, pose_step, replay_step, wait_step
    from rebot_companion.dataset_cli import main as dataset_main

    tag = format(int(time.time() * 1000) % 36**5, "x")
    ds, ds_back = f"live-{tag}", f"live-{tag}-back"
    pa, pb = f"la_{tag}", f"lb_{tag}"
    log = lambda *a: print("  live:", *a)  # noqa: E731
    for var in ("REBOT_OPERATOR_PIN", "REBOT_OPERATOR_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    auth_args = ["--operator-pin", PIN] if PIN else []

    with Arm(LIVE, operator_pin=PIN) as arm:
        teach = arm.capabilities.get("teach") or {}
        if not (teach.get("version", 0) >= 1 and teach.get("sequences") and teach.get("episodes")):
            pytest.skip(f"armd at {LIVE} has no capabilities.teach v1: {teach}")
        seq = None
        try:
            # dataset: a recording into a missing one is refused; create_dataset is idempotent
            with pytest.raises(ArmCommandRejected) as info:
                with arm.record(dataset=ds):
                    pass
            assert info.value.code == "DATASET_NOT_FOUND"
            assert arm.create_dataset(ds)["name"] == ds and arm.create_dataset(ds)["name"] == ds

            # two poses, the second with the gripper half open (taught with gripper "pose")
            arm.home()
            arm.move_joints(A)
            arm.save_pose(pa)
            arm.move_joints(B)
            arm.gripper_move(0.5)
            arm.save_pose(pb)
            poses = {p["name"]: p for p in arm.poses()}
            assert poses[pa]["id"] and poses[pb]["id"] and poses[pa]["stale"] is None, poses[pa]
            log("poses", pa, poses[pa]["id"], pb, poses[pb]["id"], "gripper", round(poses[pb]["positions"][6], 3))

            # record() context manager
            with arm.record(dataset=ds, task="sdk wave") as rec:
                arm.move_joints([0.0, -0.2, -0.3, 0.2, 0.0, 0.4, 0.0])
            ep = rec.episode
            assert ep and ep["source"] == "sdk" and ep["dataset"] == ds and ep["frames"] > 10 and not rec.discarded
            log("recorded", rec.episode_id, ep["frames"], "frames", ep["duration_s"], "s")

            # sequence: pose, gripper (move), wait, pose with its opening, replay
            seq = arm.save_sequence(
                f"live {tag}",
                [
                    pose_step(pa, speed_scale=0.5),
                    gripper_step("move", 0.3),
                    wait_step(0.3),
                    pose_step(pb, speed_scale=0.5, gripper="pose"),
                    replay_step(rec.episode_id, speed=1.0),
                ],
            )
            assert (
                seq["id"]
                and seq["rev"] == 1
                and [s["type"] for s in seq["steps"]] == ["pose", "gripper", "wait", "pose", "replay"]
            )
            assert seq["steps"][0]["pose_id"] == poses[pa]["id"]
            res = arm.run_sequence(seq["id"], repeat=2, record={"dataset": ds, "task": "sdk run"})
            assert res.ok and res.code is None and res.failed_step is None
            assert isinstance(res.action.id, int) and res.action.sequence_id == seq["id"]
            assert len(res.episodes) == 2, res.to_dict()
            assert {(s["repeat_index"], s["step_index"]) for s in res.steps} >= {(0, 0), (1, 4)}, res.steps
            log("run", json.dumps({k: v for k, v in res.to_dict().items() if k != "steps"}))

            # episodes / datasets
            eps = arm.episodes(dataset=ds)
            assert len(eps) == 3 and {e["source"] for e in eps} == {"sdk", "sequence"}
            runs = [e for e in eps if e["source"] == "sequence"]
            assert sorted(e["repeat_index"] for e in runs) == [0, 1] and {e["sequence_id"] for e in runs} == {seq["id"]}
            assert sorted(e["id"] for e in runs) == sorted(res.episodes)
            assert all(e["stale"] is False for e in eps), [e["stale"] for e in eps]
            summary = {d["name"]: d for d in arm.datasets()}[ds]
            assert summary["episodes"] == 3 and summary["bytes"] > 0
            log("dataset", json.dumps(summary))
        finally:
            if seq is not None:
                arm.delete_sequence(seq["id"])
            for name in (pa, pb):
                try:
                    arm.delete_pose(name)
                except ArmCommandRejected:
                    pass

    # rebot-dataset export -> LeRobot v3.0
    out = tmp_path / "export"
    assert dataset_main(["export", "--host", LIVE, "--dataset", ds, "--out", str(out), "--fps", "30", *auth_args]) == 0
    printed = capsys.readouterr().out
    meta = json.loads((out / "meta" / "rebot.json").read_text())
    info_json = json.loads((out / "meta" / "info.json").read_text())
    assert len(meta["episodes"]) == 3 and info_json["fps"] == 30 and meta["joint_names"][-1]
    print(printed)
    log("export", out, "episodes", len(meta["episodes"]), "frames", [e["frames"] for e in meta["episodes"]])

    python = _lerobot_python()
    if python is None:
        log("LeRobot load NOT RUN: lerobot not importable and REBOT_LEROBOT_PYTHON unset")
    else:
        r = subprocess.run(
            [python, "-c", LOAD, str(out), f"rebot/{ds}"],
            capture_output=True,
            text=True,
            timeout=300,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        assert r.returncode == 0, r.stderr[-3000:]
        loaded = json.loads(r.stdout.strip().splitlines()[-1])
        assert (
            loaded["episodes"] == 3
            and loaded["fps"] == 30
            and loaded["len"] == sum(e["frames"] for e in meta["episodes"])
        )
        log("LeRobot load", python, json.dumps(loaded))

    # rebot-dataset push of the export back into the device (import; the dataset is created by the import)
    if PIN:  # without credentials armd refuses the operator-only import
        assert dataset_main(["push", "--host", LIVE, "--dataset-dir", str(out), "--dataset", ds_back]) == 1
        refused = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert refused and all(r.get("error") == "OPERATOR_REQUIRED" for r in refused)
        log("push without PIN refused:", len(refused), "episodes OPERATOR_REQUIRED")
    assert dataset_main(["push", "--host", LIVE, "--dataset-dir", str(out), "--dataset", ds_back, *auth_args]) == 0
    printed = capsys.readouterr().out
    print(printed)
    pushed = json.loads(printed.strip().splitlines()[-1])
    assert len(pushed) == 3 and all(p["id"] for p in pushed)
    with Arm(LIVE, operator_pin=PIN) as arm:
        back = arm.episodes(dataset=ds_back)
        assert sorted(e["id"] for e in back) == sorted(p["id"] for p in pushed)
        assert {e["source"] for e in back} == {"import"} and all(e["stale"] is False for e in back)
        assert sorted(e["task"] for e in back) == ["sdk run", "sdk run", "sdk wave"]
        log("push", json.dumps([{k: e[k] for k in ("id", "dataset", "task", "frames", "stale")} for e in back]))
