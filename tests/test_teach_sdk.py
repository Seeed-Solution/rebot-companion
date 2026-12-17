"""Teach v1 SDK calls (sequences, recording, episodes) against the fake armd (``tests/fake_armd.py``)."""

from __future__ import annotations

import threading
import time

import pytest
from fake_armd import open_arm, q

from rebot import ActionFailed, ArmCommandRejected, SequenceResult, UnsupportedError
from rebot.arm import default_client_id
from rebot.client import ActionStatus
from rebot.teach import check_steps, gripper_step, pose_step, replay_step, wait_step


@pytest.fixture
def teach_armd(armd):
    armd.devplat = True
    armd.teach = True
    return armd


def _teach_poses(arm):
    arm.save_pose("scan", positions=q(0.3))
    arm.save_pose("bin_a", positions=q(-0.2, 0.1))


def test_teach_calls_need_the_capability(armd):
    armd.devplat = True  # capabilities version 6 but no teach
    with open_arm(armd) as arm:
        for call in (
            arm.sequences,
            arm.episodes,
            arm.datasets,
            lambda: arm.sequence("x"),
            lambda: arm.run_sequence("x"),
            lambda: arm.save_sequence("x", [wait_step(0.1)]),
        ):
            with pytest.raises(UnsupportedError) as info:
                call()
            assert "capability 'teach'" in info.value.message
        with pytest.raises(UnsupportedError):
            with arm.record():
                pass
    assert not any("sequences" in c or "record" in c or "run_sequence" in c for c in armd.commands)


def test_step_helpers_validate():
    assert pose_step("scan") == {"type": "pose", "speed_scale": 0.3, "gripper": "keep", "pose": "scan"}
    assert gripper_step("move", 0.5) == {"type": "gripper", "action": "move", "fraction": 0.5}
    assert wait_step(2) == {"type": "wait", "s": 2.0}
    assert replay_step("E1", speed=0.5) == {"type": "replay", "episode_id": "E1", "speed": 0.5, "gripper": True}
    for bad in (
        lambda: pose_step("a", speed_scale=1.5),
        lambda: pose_step("a", gripper="open"),
        lambda: gripper_step("move"),
        lambda: wait_step(61),
        lambda: replay_step("E", speed=2.0),
        lambda: check_steps([]),
        lambda: check_steps([{"type": "joints"}]),
        lambda: check_steps([wait_step(0)] * 201),
    ):
        with pytest.raises(ValueError):
            bad()


def test_save_sequence_resolves_pose_names_and_checks_revisions(teach_armd):
    with open_arm(teach_armd) as arm:
        _teach_poses(arm)
        ids = {p["name"]: p["id"] for p in arm.poses()}
        seq = arm.save_sequence("demo", [pose_step("scan"), gripper_step("open"), pose_step("bin_a", 0.5)])
        assert seq["rev"] == 1 and len(seq["id"]) == 26
        sent = teach_armd.sequences[seq["id"]]["steps"]
        assert [s.get("pose_id") for s in sent] == [ids["scan"], None, ids["bin_a"]]
        assert all("pose" not in s for s in sent)
        with pytest.raises(ValueError, match="overwrite=True"):
            arm.save_sequence("demo", [wait_step(1)])
        seq2 = arm.save_sequence("demo", [wait_step(1)], description="just wait", overwrite=True)
        assert seq2["id"] == seq["id"] and seq2["rev"] == 2 and seq2["description"] == "just wait"
        assert [s["name"] for s in arm.sequences()] == ["demo"]
        assert arm.sequence("demo")["id"] == seq["id"] and arm.sequence(seq["id"])["name"] == "demo"
        with pytest.raises(ArmCommandRejected) as info:
            arm.sequence("nope")
        assert info.value.code == "SEQUENCE_NOT_FOUND"
        with pytest.raises(ArmCommandRejected) as info:
            arm.save_sequence("other", [pose_step("missing")])
        assert info.value.code == "POSE_NOT_FOUND"
        with pytest.raises(ArmCommandRejected) as info:  # armd's own reference check
            arm.save_sequence("other", [pose_step("x", pose_id="01J00000000000000000000099")])
        assert info.value.code == "SEQUENCE_REF_MISSING" and info.value.raw["step"] == 0
        # a stale revision is refused by armd
        with pytest.raises(ArmCommandRejected) as info:
            arm.session.save_sequence("demo", [wait_step(1)], sequence_id=seq["id"], rev=1)
        assert info.value.code == "SEQUENCE_CONFLICT"
        arm.delete_sequence("demo")
        assert arm.sequences() == []


def test_run_sequence_reports_steps_in_order(teach_armd):
    teach_armd.wait_scale = 0.3  # every step lasts longer than one observation period (obs_hz 10)
    with open_arm(teach_armd) as arm:
        _teach_poses(arm)
        arm.save_sequence("demo", [pose_step("scan"), wait_step(1.0), gripper_step("open"), pose_step("bin_a")])
        res = arm.run_sequence("demo", repeat=2, tag="t1")
        assert isinstance(res, SequenceResult) and res.ok and res.code is None
        seen = [(s["repeat_index"], s["step_index"], s["step_type"]) for s in res.steps]
        assert seen == [(r, i, t) for r in (0, 1) for i, t in enumerate(("pose", "wait", "gripper", "pose"))]
        assert res.action.kind == "sequence" and res.action.state == "done" and res.action.repeats == 2
        assert res.failed_step is None and res.expected_duration_s > 0
        path, body = teach_armd.action_bodies[-1]
        assert path == "/api/v1/action/run_sequence"
        assert body == {"id": arm.sequence("demo")["id"], "repeat": 2, "tag": "t1"}
        assert teach_armd.positions[0] == pytest.approx(-0.2, abs=1e-3)
        assert teach_armd.positions[6] == pytest.approx(-5.7, abs=1e-3)  # gripper step opened it
        res = arm.run_sequence("demo", from_step=2, single_step=True)
        assert [s["step_index"] for s in res.steps] == [2]
        assert teach_armd.action_bodies[-1][1] == {
            "id": res.sequence_id,
            "repeat": 1,
            "from_step": 2,
            "single_step": True,
        }
        with pytest.raises(ValueError):
            arm.run_sequence("demo", repeat=101)
        assert res.to_dict()["ok"] is True


def test_run_sequence_failure_carries_progress(teach_armd):
    with open_arm(teach_armd) as arm:
        _teach_poses(arm)
        arm.save_sequence("demo", [pose_step("scan"), pose_step("bin_a"), wait_step(1)])
        teach_armd.sequence_fail = (1, "IK_UNREACHABLE")
        with pytest.raises(ActionFailed) as info:
            arm.run_sequence("demo")
        exc = info.value
        assert exc.code == "IK_UNREACHABLE"
        result = exc.result
        assert not result.ok and result.code == "IK_UNREACHABLE"
        assert result.failed_step["step_index"] == 1 and result.failed_step["step_type"] == "pose"


def test_stop_during_a_wait_ends_the_run(teach_armd):
    teach_armd.wait_scale = 1.0
    with open_arm(teach_armd) as arm:
        arm.save_sequence("waits", [wait_step(5.0), wait_step(5.0)])
        out: dict = {}

        def run():
            try:
                arm.run_sequence("waits")
            except ActionFailed as exc:
                out["exc"] = exc

        t = threading.Thread(target=run)
        t.start()
        time.sleep(0.4)
        arm.stop()
        t.join(5.0)
        assert not t.is_alive()
        exc = out["exc"]
        assert exc.code == "STOPPED" and exc.result.failed_step["step_type"] == "wait"
        assert exc.result.duration_s < 3.0


def test_lease_loss_ends_the_run(teach_armd):
    teach_armd.wait_scale = 1.0
    with open_arm(teach_armd, park_on_exit=False) as arm:
        arm.save_sequence("waits", [wait_step(5.0)])
        out: dict = {}

        def run():
            try:
                arm.run_sequence("waits")
            except Exception as exc:  # LEASE_LOST: ActionFailed or LeaseError
                out["exc"] = exc

        t = threading.Thread(target=run)
        t.start()
        time.sleep(0.3)
        cockpit = teach_armd.client.session(client_id="cockpit", force=True, safe_exit="off").open()
        t.join(5.0)
        cockpit.close()
        assert not t.is_alive() and getattr(out["exc"], "code", None) in ("LEASE_LOST", "LEASE")


def test_stale_data_is_refused_unless_allowed(teach_armd):
    with open_arm(teach_armd) as arm:
        _teach_poses(arm)
        arm.save_sequence("demo", [pose_step("scan")])
        teach_armd.stale_ids.add(arm.poses()[0]["id"])
        with pytest.raises(ArmCommandRejected) as info:
            arm.run_sequence("demo")
        assert info.value.code == "DATA_STALE"
        assert arm.run_sequence("demo", allow_stale=True).ok
        assert teach_armd.action_bodies[-1][1]["allow_stale"] is True


def test_run_sequence_records_one_episode_per_repeat(teach_armd):
    with open_arm(teach_armd) as arm:
        _teach_poses(arm)
        seq = arm.save_sequence("demo", [pose_step("scan"), pose_step("bin_a")])
        # like armd: recording into a dataset that does not exist is refused; create_dataset makes it
        with pytest.raises(ArmCommandRejected) as info:
            arm.run_sequence("demo", record={"dataset": "pick"})
        assert info.value.code == "DATASET_NOT_FOUND"
        assert arm.create_dataset("pick")["name"] == "pick"
        assert arm.create_dataset("pick")["name"] == "pick"  # exist_ok
        with pytest.raises(ArmCommandRejected) as info:
            arm.create_dataset("pick", exist_ok=False)
        assert info.value.code == "DATASET_EXISTS"
        res = arm.run_sequence("demo", repeat=3, record={"dataset": "pick", "task": "move it"})
        assert teach_armd.action_bodies[-1][1]["record"] == {"dataset": "pick", "task": "move it"}
        eps = arm.episodes(dataset="pick")
        assert len(eps) == 3 and {e["source"] for e in eps} == {"sequence"}
        assert sorted(e["repeat_index"] for e in eps) == [0, 1, 2]
        assert {e["sequence_id"] for e in eps} == {seq["id"]} and {e["task"] for e in eps} == {"move it"}
        assert sorted(res.episodes) == sorted(e["id"] for e in eps) and res.to_dict()["episodes"] == res.episodes
        assert res.action.sequence_id == seq["id"] and isinstance(res.action.id, int)
        assert teach_armd.recorder is None
        with pytest.raises(ValueError):
            arm.run_sequence("demo", record={"task": "no dataset"})


def test_aborted_repeat_is_discarded(teach_armd):
    with open_arm(teach_armd) as arm:
        _teach_poses(arm)
        arm.save_sequence("demo", [pose_step("scan"), pose_step("bin_a")])
        teach_armd.sequence_fail = (1, "TRACKING_STALL")
        arm.create_dataset("pick")
        with pytest.raises(ActionFailed) as info:
            arm.run_sequence("demo", repeat=2, record={"dataset": "pick"})
        assert info.value.result.failed_step["step_index"] == 1 and info.value.result.action.failed_step == 1
        assert arm.episodes(dataset="pick") == [] and teach_armd.recorder is None


def test_long_sequence_wait_is_not_capped(teach_armd):
    with open_arm(teach_armd) as arm:
        arm.save_sequence("w", [wait_step(0.1)])
        sid = arm.sequence("w")["id"]
        teach_armd.sequence_expected = 100.0
        seen: dict = {}
        arm.session.run_sequence(sid, on_ack=lambda ack, wait_s: seen.update(ack=ack, wait_s=wait_s))
        assert seen["wait_s"] == pytest.approx(205.0)  # 2 * expected + 5, no 60 s cap
        assert seen["ack"]["expected_duration_s"] == pytest.approx(100.0)


def test_guard_budget_follows_the_sequence_duration(teach_armd, monkeypatch):
    import rebot.arm as arm_mod

    monkeypatch.setattr(arm_mod, "ACTION_MAX_TIMEOUT_S", 0.2)
    monkeypatch.setattr(arm_mod, "GUARD_BUSY_MARGIN_S", 0.2)
    teach_armd.wait_scale = 1.0
    with open_arm(teach_armd) as arm:
        arm.save_sequence("w", [wait_step(1.2)])
        arm.guard(0.3)
        assert arm.run_sequence("w").ok  # 1.2 s > the 0.2 s motion budget + 0.2 s margin
        arm.feed()
        assert teach_armd.lease is not None
        arm.guard(None)


def test_record_saves_on_exit_and_discards_on_exception(teach_armd):
    with open_arm(teach_armd) as arm:
        with pytest.raises(ArmCommandRejected) as info:
            with arm.record(dataset="wave"):
                pass
        assert info.value.code == "DATASET_NOT_FOUND"
        arm.create_dataset("wave")
        with arm.record(dataset="wave", task="wave hello") as rec:
            assert rec.recording_id and rec.owner == arm.session.client_id
            assert teach_armd.recorder["owner"] == arm.session.client_id
            arm.home()
        assert not rec.discarded and rec.episode_id and rec.episode["source"] == "sdk"
        with pytest.raises(KeyError):
            with arm.record(dataset="wave") as rec2:
                raise KeyError("boom")
        assert rec2.discarded and rec2.episode is None and teach_armd.recorder is None
        assert [e["id"] for e in arm.episodes(dataset="wave")] == [rec.episode_id]
        sent = [c for c in teach_armd.commands if "/record/" in c]
        assert sent == ["/api/v1/record/start"] + ["/api/v1/record/start", "/api/v1/record/stop"] * 2
        ds = {d["name"]: d for d in arm.datasets()}
        assert ds["wave"]["episodes"] == 1 and "default" in ds


def test_record_refused_while_another_client_records(teach_armd):
    teach_armd.recorder = {"recording_id": "R", "owner": "cockpit"}
    with open_arm(teach_armd) as arm:
        with pytest.raises(ArmCommandRejected) as info:
            with arm.record():
                pass
        assert info.value.code == "RECORDER_BUSY" and info.value.raw["owner"] == "cockpit"
        with pytest.raises(ArmCommandRejected) as info:
            arm.session.record_stop()
        assert info.value.code == "RECORDER_NOT_OWNER"


def test_recording_is_dropped_when_the_owner_disconnects(teach_armd):
    arm = open_arm(teach_armd, park_on_exit=False)
    arm.session.record_start(dataset="default")
    assert teach_armd.recorder is not None
    arm.close()
    time.sleep(0.2)
    assert teach_armd.recorder is None


def test_delete_referenced_pose_or_episode_is_in_use(teach_armd):
    with open_arm(teach_armd) as arm:
        _teach_poses(arm)
        ep = teach_armd.add_episode(dataset="d")
        seq = arm.save_sequence("demo", [pose_step("scan"), replay_step(ep["id"])])
        with pytest.raises(ArmCommandRejected) as info:
            arm.delete_pose("scan")
        assert info.value.code == "IN_USE" and info.value.raw["sequences"] == [seq["id"]]
        with pytest.raises(ArmCommandRejected) as info:
            arm.session.delete_episode(ep["id"])
        assert info.value.code == "IN_USE"
        arm.delete_sequence(seq["id"])
        arm.session.delete_episode(ep["id"])
        arm.delete_pose("scan")
        assert arm.episodes() == []


def test_episode_rest_calls(teach_armd):
    a = teach_armd.add_episode(dataset="one", task="t")
    teach_armd.add_episode(dataset="two")
    teach_armd.stale_ids.add(a["id"])
    c = teach_armd.client
    assert [e["dataset"] for e in c.get_episodes()] == ["two", "one"]
    one = c.get_episodes(dataset="one")
    assert len(one) == 1 and one[0]["stale"] is True
    assert c.get_episode(a["id"])["task"] == "t"
    assert c.get_episode_data(a["id"]).startswith(b"PAR1")
    with pytest.raises(ArmCommandRejected) as info:
        c.get_episode("01J00000000000000000000777")
    assert info.value.code == "EPISODE_NOT_FOUND" and info.value.status == 404
    with pytest.raises(ValueError):
        c.get_episode("../etc")


def test_action_status_parses_sequence_fields():
    a = ActionStatus.from_dict(
        {
            "id": 3,
            "kind": "sequence",
            "state": "running",
            "step_index": 2,
            "step_type": "wait",
            "repeat_index": 1,
            "repeats": 4,
            "phase": "wait",
        }
    )
    assert (a.step_index, a.step_type, a.repeat_index, a.repeats, a.phase) == (2, "wait", 1, 4, "wait")
    b = ActionStatus.from_dict({"id": 1, "kind": "move_to", "state": "done"})
    assert b.step_index is None and b.repeats is None


def test_default_client_ids(teach_armd, monkeypatch):
    import os

    monkeypatch.delenv("REBOT_APP_NAME", raising=False)
    assert default_client_id() == f"rebot-{os.getpid()}"
    monkeypatch.setenv("REBOT_APP_NAME", "sort bins")
    assert default_client_id() == "rebot-app-sort_bins"
    with open_arm(teach_armd) as arm:
        assert arm.session.client_id == "rebot-app-sort_bins"
    assert teach_armd.acquires[-1] == ("rebot-app-sort_bins", False)
    with open_arm(teach_armd, client_id="mine") as arm:
        assert arm.session.client_id == "mine"
