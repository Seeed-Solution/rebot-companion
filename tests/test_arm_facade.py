"""rebot.Arm against the in-process fake armd (``tests/fake_armd.py``)."""

from __future__ import annotations

import time

import pytest
from fake_armd import HOME, open_arm

from rebot import (
    ActionFailed,
    Arm,
    ArmCommandRejected,
    ArmConnectionError,
    ArmFaultError,
    ArmStatus,
    GuardTimeout,
    RebotError,
    UnsupportedError,
)
from rebot.arm import _base_url


def test_lifecycle_enable_move_park_release(armd):
    with open_arm(armd) as arm:
        assert arm.state().safety_state == "Armed" and armd.is_torqued
        arm.home()
        res = arm.move_to((0.25, 0.0, 0.2))
        assert res.ok and res.action.kind == "move_to"
        assert armd.action_bodies[-1][1]["position"] == [0.25, 0.0, 0.2]
        arm.move_relative(dz=0.05)
        assert armd.action_bodies[-1][1]["d"] == [0.0, 0.0, 0.05]
    assert armd.state == "Idle" and not armd.is_torqued
    assert armd.lease is None
    assert arm.exit_outcome == "parked (torque off)"
    assert "obs_hz" not in armd.ws_paths[-1]  # capabilities version 5: no obs_rate


def test_exception_inside_block_parks_and_propagates(armd):
    with pytest.raises(KeyError):
        with open_arm(armd):
            raise KeyError("boom")
    assert armd.state == "Idle" and not armd.is_torqued and armd.lease is None


def test_park_then_motion_re_enables(armd):
    with open_arm(armd) as arm:
        arm.park()
        assert not armd.is_torqued
        arm.home()
        assert armd.is_torqued and "/api/v1/torque" in armd.commands[-3:]


def test_readable_reject_message(armd):
    armd.action_reject = (422, "IK_UNREACHABLE")
    with open_arm(armd) as arm:
        with pytest.raises(ArmCommandRejected) as info:
            arm.move_to((0.9, 0, 0.1))
        armd.action_reject = None
    err = info.value
    assert isinstance(err, RebotError) and err.code == "IK_UNREACHABLE"
    assert str(err).startswith("IK_UNREACHABLE: target (0.9, 0, 0.1) is out of reach")


def test_new_features_are_gated_on_capabilities(armd):
    with open_arm(armd) as arm:
        for call in (
            arm.poses,
            lambda: arm.save_pose("a"),
            lambda: arm.move_to_pose("a"),
            lambda: arm.delete_pose("a"),
        ):
            with pytest.raises(UnsupportedError) as info:
                call()
            assert info.value.code == "UNSUPPORTED" and "reports version 5" in info.value.message
    assert not any("/poses" in c or "move_to_pose" in c for c in armd.commands)


def test_poses_with_devplat_armd(armd):
    armd.devplat = True
    with open_arm(armd) as arm:
        assert "obs_hz=10" in armd.ws_paths[-1]
        arm.save_pose("bin_a", positions=[0.2, 0, 0, 0, 0, 1.5707963, 0])
        assert [p["name"] for p in arm.poses()] == ["bin_a"]
        res = arm.move_to_pose("bin_a", speed_scale=0.5)
        assert res.action.kind == "move_to_pose" and abs(armd.positions[0] - 0.2) < 1e-6
        assert armd.action_bodies[-1][1] == {"name": "bin_a", "speed_scale": 0.5}
        with pytest.raises(ArmCommandRejected) as info:
            arm.move_to_pose("nope")
        assert info.value.code == "POSE_NOT_FOUND"
        arm.delete_pose("bin_a")
        assert arm.poses() == []
        with pytest.raises(ValueError):
            arm.move_to_pose("bin_a", speed_scale=2.0)


def test_obs_hz_decimates_observations(armd):
    armd.devplat = True
    with open_arm(armd, obs_hz=5) as arm:
        n0 = arm.session._frames
        time.sleep(1.0)
        n = arm.session._frames - n0
    assert 3 <= n <= 7  # 50 Hz fake decimated to 5 Hz


def test_detect_and_grasp(armd):
    armd.detections = [
        {"format": "xywh_center", "class_name": "bottle", "confidence": 0.8, "x": 0.2, "y": 0.5, "w": 0.1, "h": 0.2},
        {"format": "xywh_center", "class_name": "cup", "confidence": 0.6, "x": 0.5, "y": 0.5, "w": 0.1, "h": 0.1},
        {"format": "xywh_center", "class_name": "cup", "confidence": 0.9, "x": 0.4, "y": 0.4, "w": 0.1, "h": 0.1},
        {"format": "xywh_center", "class_name": "cup", "confidence": 0.1, "x": 0.4, "y": 0.4, "w": 0.1, "h": 0.1},
    ]
    with open_arm(armd) as arm:
        cups = arm.detect("Cup")
        assert [round(c.score, 2) for c in cups] == [0.9, 0.6]
        assert armd.trigger_bodies[-1] == {"pipelines": ["yolo"]}
        assert cups[0].frame_id == 7 and cups[0].ts_ms == 1000
        assert len(arm.detect(min_score=0.0)) == 4
        res = arm.grasp(cups[0])
        assert res.holding is True and res.action.kind == "grasp"
        body = armd.action_bodies[-1][1]
        assert body["label"] == "cup" and body["frame_id"] == 7
        assert body["box_norm"] == pytest.approx([0.35, 0.35, 0.45, 0.45])
        arm.grasp("cup", box=(0.1, 0.1, 0.2, 0.2))
        with pytest.raises(ValueError):
            arm.grasp("cup")
        with pytest.raises(ValueError):
            arm.detect(pipelines=("video",))


def test_gripper_helpers(armd):
    with open_arm(armd) as arm:
        arm.gripper_open()
        assert armd.positions[6] == pytest.approx(-5.7)
        assert arm.gripper_close().holding is True
        arm.gripper_move(0.5)
        assert armd.action_bodies[-1][1] == {"command": "move", "fraction": 0.5}


def test_guard_releases_lease_when_loop_stops_feeding(armd):
    arm = open_arm(armd)
    arm.guard(0.3)
    for _ in range(4):
        time.sleep(0.1)
        arm.feed()
    assert armd.lease is not None
    time.sleep(0.6)
    assert armd.lease is None
    with pytest.raises(GuardTimeout) as info:
        arm.home()
    assert info.value.code == "GUARD_TIMEOUT"
    with pytest.raises(GuardTimeout):
        arm.feed()
    arm.close()  # no error after a trip


def test_guard_does_not_trip_during_a_long_call(armd):
    armd.action_duration = 1.0
    with open_arm(armd) as arm:
        arm.guard(0.3)
        arm.move_to((0.25, 0.0, 0.2))
        arm.feed()
        assert armd.lease is not None
        arm.guard(None)
        time.sleep(0.5)
        assert armd.lease is not None


def test_guard_trips_a_loop_that_only_polls(armd):
    # a call is not a feed(): polling state() without feed() still releases control
    arm = open_arm(armd, park_on_exit=False)
    arm.guard(0.3)
    deadline = time.monotonic() + 2.0
    with pytest.raises(GuardTimeout):
        while time.monotonic() < deadline:
            arm.state()
            time.sleep(0.05)
    for _ in range(40):  # the guard thread releases the lease right after it sets the trip
        if armd.lease is None:
            break
        time.sleep(0.05)
    assert armd.lease is None
    arm.close()


def test_guard_pauses_during_a_call_without_resetting(armd):
    # 0.2 s idle, a 1.0 s call (paused), 0.2 s idle: 0.4 s outside calls stays under 0.5 s
    armd.action_duration = 1.0
    with open_arm(armd, park_on_exit=False) as arm:
        arm.guard(0.5)
        time.sleep(0.2)
        arm.move_to((0.25, 0.0, 0.2))
        time.sleep(0.2)
        assert armd.lease is not None
        arm.feed()
        # without feeding, the idle time before and after a call adds up: 0.3 + 0.3 > 0.5
        time.sleep(0.3)
        arm.move_to((0.25, 0.0, 0.2))
        time.sleep(0.4)
        assert armd.lease is None
        with pytest.raises(GuardTimeout):
            arm.feed()


def test_guard_exempts_a_busy_call_only_up_to_its_budget(armd, monkeypatch):
    import rebot.arm as arm_mod

    monkeypatch.setattr(arm_mod, "GUARD_CALL_BUDGET_S", 0.2, raising=False)
    monkeypatch.setattr(arm_mod, "GUARD_BUSY_MARGIN_S", 0.2, raising=False)
    with open_arm(armd, park_on_exit=False) as arm:
        arm.guard(0.3)
        monkeypatch.setattr(arm.client, "get_poses", lambda: time.sleep(1.5) or [])
        arm.poses()  # hangs well past its 0.2 s budget + 0.2 s margin
        assert armd.lease is None
        with pytest.raises(GuardTimeout):
            arm.feed()


def test_guard_newer_long_call_does_not_extend_an_expired_one(armd, monkeypatch):
    import threading

    import rebot.arm as arm_mod

    monkeypatch.setattr(arm_mod, "GUARD_CALL_BUDGET_S", 0.2, raising=False)
    monkeypatch.setattr(arm_mod, "GUARD_BUSY_MARGIN_S", 0.2, raising=False)
    with open_arm(armd, park_on_exit=False) as arm:
        arm.guard(0.3)
        started = threading.Event()

        def long_call():  # overlaps with a generous budget of its own
            started.set()
            time.sleep(1.5)

        t = threading.Thread(target=lambda: arm._run(long_call, budget=30.0))
        monkeypatch.setattr(arm.client, "get_poses", lambda: time.sleep(1.5) or [])
        p = threading.Thread(target=arm.poses)  # 0.2 s budget + 0.2 s margin
        p.start()
        time.sleep(0.05)
        t.start()
        assert started.wait(1.0)
        time.sleep(0.8)  # the short call is past its own deadline, the long one is not
        assert armd.lease is None
        p.join(2.0)
        t.join(2.0)


def test_recover_clears_only_recoverable_faults(armd):
    armd.devplat = True
    with open_arm(armd) as arm:
        armd.trigger_fault("WatchdogTimeout")
        time.sleep(0.3)
        with pytest.raises(ArmFaultError) as info:
            arm.home()
        assert info.value.code == "WATCHDOG_TIMEOUT" and "arm.recover()" in info.value.message
        obs = arm.recover()
        assert obs.is_operational and armd.state == "Armed"
        assert armd.commands.count("/api/v1/safety/clear_fault") == 1

        armd.trigger_fault("FollowingError")
        time.sleep(0.3)
        with pytest.raises(ArmFaultError) as info:
            arm.recover(max_attempts=3)
        assert info.value.code == "FOLLOWING_ERROR" and "web cockpit" in info.value.message
        assert armd.commands.count("/api/v1/safety/clear_fault") == 1
    assert arm.exit_outcome.startswith("left holding: FOLLOWING_ERROR")
    assert armd.commands.count("/api/v1/safety/clear_fault") == 1


def estop_after_first_observation(armd, session):
    """Patch ``session.wait_for_observation``: the first call returns, then an E-stop latches
    and the session sees it before the caller acts on that first observation."""
    real = session.wait_for_observation
    calls = []

    def wrapped(timeout=2.0):
        obs = real(timeout)
        if not calls:
            calls.append(obs)
            with armd.lock:
                armd.do_estop()
            deadline = time.monotonic() + 2.0
            while session.epoch_id != armd.epoch and time.monotonic() < deadline:
                time.sleep(0.01)
        return obs

    session.wait_for_observation = wrapped
    return calls


def test_recover_does_not_clear_an_estop_that_latched_after_the_check(armd):
    armd.devplat = True
    with open_arm(armd, park_on_exit=False) as arm:
        armd.trigger_fault("WatchdogTimeout")
        time.sleep(0.3)
        calls = estop_after_first_observation(armd, arm.session)
        with pytest.raises(ArmFaultError) as info:
            arm.recover(max_attempts=3)
        assert calls and calls[0].recoverable
        assert info.value.code == "ESTOP"
        assert armd.state == "EStop"


def test_recover_never_clears_on_armd_without_fault_codes(armd):
    with open_arm(armd, park_on_exit=False) as arm:
        armd.trigger_fault("WatchdogTimeout")
        time.sleep(0.2)
        with pytest.raises(ArmFaultError) as info:
            arm.recover()
        assert "no fault codes" in info.value.message
    assert "/api/v1/safety/clear_fault" not in armd.commands


def test_recover_refuses_estop(armd):
    armd.devplat = True
    with open_arm(armd) as arm:
        arm.e_stop()
        time.sleep(0.2)
        with pytest.raises(ArmFaultError) as info:
            arm.recover()
        assert info.value.code == "ESTOP"
    assert "/api/v1/safety/clear_fault" not in armd.commands


def test_fault_fields_parse():
    obs = ArmStatus.from_dict(
        {
            "safety_state": {"Fault": "WatchdogTimeout"},
            "epoch_id": 1,
            "fault": {"code": "WATCHDOG_TIMEOUT", "message": "lease", "recoverable": True},
            "previous_action": {"id": 3, "kind": "move_to", "state": "done"},
            "residual_torques": [0.1, 0, 0, 0, 0, 0],
            "motion_limit": {"reason": "lead", "joint": 1, "since_ms": 5},
        }
    )
    assert obs.motion_limit["reason"] == "lead"
    assert obs.fault_code == "WATCHDOG_TIMEOUT" and obs.recoverable
    assert obs.previous_action.id == 3 and obs.previous_action.terminal
    assert obs.residual_torques[0] == 0.1
    old = ArmStatus.from_dict({"safety_state": "Armed", "epoch_id": 1})
    assert old.fault is None and not old.recoverable and old.residual_torques is None
    assert old.motion_limit is None


def test_action_completes_from_previous_action(armd):
    """With decimated observations the terminal record may only be visible as previous_action."""
    armd.devplat = True
    with open_arm(armd) as arm:
        s = arm.session
        orig = armd.complete_action

        def complete_and_replace():
            orig()
            armd.prev_action, armd.prev_action_at = dict(armd.action), time.monotonic()
            armd.action = {**armd.action, "id": armd.action["id"] + 1, "kind": "gripper", "state": "running"}
            armd.next_action_id += 1

        armd.complete_action = complete_and_replace
        res = s.move_pose([0.25, 0.0, 0.2])
        assert res.action.kind == "move_to" and res.action.state == "done"
        armd.complete_action = orig
        armd.action = None


def test_base_url(monkeypatch):
    monkeypatch.delenv("REBOT_HOST", raising=False)
    assert _base_url(None, None) == "http://127.0.0.1:8765"
    assert _base_url("192.168.42.1", None) == "http://192.168.42.1:8765"
    assert _base_url("10.0.0.2:9000", None) == "http://10.0.0.2:9000"
    assert _base_url("10.0.0.2", 9000) == "http://10.0.0.2:9000"
    assert _base_url("http://h:1/", None) == "http://h:1"
    assert _base_url("fe80::1", None) == "http://[fe80::1]:8765"
    assert _base_url("fe80::1", 9000) == "http://[fe80::1]:9000"
    assert _base_url("[fe80::1]", None) == "http://[fe80::1]:8765"
    assert _base_url("[fe80::1]:9000", None) == "http://[fe80::1]:9000"
    monkeypatch.setenv("REBOT_HOST", "10.1.1.1")
    assert _base_url(None, None) == "http://10.1.1.1:8765"


def test_unreachable_armd_is_a_clear_error():
    with pytest.raises(ArmConnectionError) as info:
        Arm("127.0.0.1", port=9, timeout=1.0)
    assert "cannot reach armd at http://127.0.0.1:9" in str(info.value)


def test_lease_busy(armd):
    with open_arm(armd):
        with pytest.raises(RebotError) as info:
            open_arm(armd)
        assert info.value.code == "LEASE_BUSY"
    assert armd.positions[:6] == pytest.approx(HOME[:6], abs=0.01)


def test_place_pose_and_position(armd):
    armd.devplat = True
    with open_arm(armd) as arm:
        arm.save_pose("bin_a")
        res = arm.place(pose="bin_a", approach_height_m=0.1, speed_scale=0.5)
        assert res.ok and res.action.kind == "place"
        assert armd.action_bodies[-1] == (
            "/api/v1/action/place",
            {"pose": "bin_a", "approach_height_m": 0.1, "release": True, "retreat": True, "speed_scale": 0.5},
        )
        arm.place(position=(0.2, 0.1, 0.05), rpy=(0, 1.5, 0), release=False, retreat=False)
        body = armd.action_bodies[-1][1]
        assert body["position"] == [0.2, 0.1, 0.05] and body["orientation"] == {"rpy": [0.0, 1.5, 0.0]}
        assert body["release"] is False and body["retreat"] is False
        with pytest.raises(ArmCommandRejected) as info:
            arm.place(pose="nope")
        assert info.value.code == "POSE_NOT_FOUND"
        with pytest.raises(ValueError):
            arm.place()
        with pytest.raises(ValueError):
            arm.place(pose="bin_a", position=(0, 0, 0))
        with pytest.raises(ValueError):
            arm.place(pose="bin_a", approach_height_m=0.5)


def test_place_unsupported(armd):
    with open_arm(armd) as arm:  # capabilities version 5
        with pytest.raises(UnsupportedError):
            arm.place(position=(0.2, 0, 0.1))
    armd.devplat = True
    armd.place_cap = False
    with open_arm(armd) as arm:
        with pytest.raises(UnsupportedError):
            arm.place(pose="x")


def test_sigterm_handler_installed_and_restored(armd):
    import signal

    before = signal.getsignal(signal.SIGTERM)
    arm = open_arm(armd)
    handler = signal.getsignal(signal.SIGTERM)
    assert handler is not before
    with pytest.raises(SystemExit) as info:
        handler(signal.SIGTERM, None)
    assert info.value.code == 143
    arm.close()
    assert signal.getsignal(signal.SIGTERM) is before
    with open_arm(armd, handle_sigterm=False):
        assert signal.getsignal(signal.SIGTERM) is before


def test_sigterm_not_installed_off_main_thread(armd):
    import signal
    import threading

    before = signal.getsignal(signal.SIGTERM)
    out = []

    def run():
        with open_arm(armd):
            out.append(signal.getsignal(signal.SIGTERM) is before)

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert out == [True]


def test_safety_description(armd):
    with open_arm(armd) as arm:
        with pytest.raises(UnsupportedError):  # armd without devplat
            arm.safety()
    armd.devplat = True
    with open_arm(armd) as arm:
        d = arm.safety()
    assert d["hardware"]["physical_estop"] is False
    assert d["limits"]["action_speed_max"]["linear_mps"] == 0.15
    assert any(f["code"] == "WATCHDOG_TIMEOUT" and f["recoverable"] for f in d["faults"])
    armd.describe_cap = False
    with open_arm(armd) as arm:
        with pytest.raises(UnsupportedError):
            arm.safety()


def test_close_from_another_thread_keeps_sigterm_restorable(armd):
    import os
    import signal
    import threading

    received = []

    def previous(signum, frame):
        received.append(signum)

    old = signal.signal(signal.SIGTERM, previous)
    try:
        arm = open_arm(armd, park_on_exit=False)
        assert signal.getsignal(signal.SIGTERM) is not previous
        t = threading.Thread(target=arm.close)
        t.start()
        t.join(5.0)
        os.kill(os.getpid(), signal.SIGTERM)  # handled like the previous handler, no SystemExit
        time.sleep(0.05)
        assert received == [signal.SIGTERM]
        arm.close()  # main thread: the previous handler is reinstalled
        assert signal.getsignal(signal.SIGTERM) is previous
    finally:
        signal.signal(signal.SIGTERM, old)


def _cup(score=0.9):
    return {"format": "xywh_center", "class_name": "cup", "confidence": score, "x": 0.4, "y": 0.4, "w": 0.1, "h": 0.1}


def test_grasp_task_is_sent_in_body(armd):
    armd.grasp_tasks_cap = True
    armd.detections = [_cup()]
    with open_arm(armd) as arm:
        det = arm.detect("cup")[0]
        assert arm.grasp_dry_run(det, task="cup") == (True, None, None)
        assert armd.action_bodies[-1][1]["task"] == "cup" and armd.action_bodies[-1][1]["dry_run"] is True
        arm.grasp(det, task="flat")
        assert armd.action_bodies[-1][1]["task"] == "flat"
        arm.grasp(det)
        assert "task" not in armd.action_bodies[-1][1]


def test_grasp_task_without_capability_raises_unsupported_before_sending(armd):
    armd.detections = [_cup()]
    with open_arm(armd) as arm:
        det = arm.detect("cup")[0]
        n = len(armd.action_bodies)
        for call in (
            lambda: arm.grasp(det, task="cup"),
            lambda: arm.grasp_dry_run(det, task="cup"),
            lambda: arm.grasp_any("cup", task="cup"),
        ):
            with pytest.raises(UnsupportedError):
                call()
        assert len(armd.action_bodies) == n


def test_grasp_dry_run_unsupported_task_returns_tuple(armd):
    armd.grasp_tasks_cap = True
    armd.dry_run_reply = {"reachable": True, "task_supported": False, "task_reason": "needs a segment model"}
    armd.detections = [_cup()]
    with open_arm(armd) as arm:
        det = arm.detect("cup")[0]
        assert arm.grasp_dry_run(det, task="cup") == (False, "TASK_UNSUPPORTED", "needs a segment model")
    armd.dry_run_reply = {"reachable": True}
    armd.unsupported_tasks = {"cup"}  # armd answers the dry run with a command rejection instead
    with open_arm(armd) as arm:
        res = arm.grasp_dry_run(det, task="cup")
        assert res[:2] == (False, "TASK_UNSUPPORTED")
        with pytest.raises(ArmCommandRejected) as exc:
            arm.grasp(det, task="cup")
        assert exc.value.code == "TASK_UNSUPPORTED"


def test_grasp_any_task_unsupported_raises_once(armd):
    armd.grasp_tasks_cap = True
    armd.dry_run_reply = {"reachable": True, "task_supported": False, "task_reason": "needs depth"}
    armd.detections = [_cup(0.9), _cup(0.8), _cup(0.7)]
    with open_arm(armd) as arm:
        with pytest.raises(ActionFailed) as exc:
            arm.grasp_any("cup", task="cup")
        assert exc.value.code == "TASK_UNSUPPORTED" and "needs depth" in exc.value.message
        assert [b["dry_run"] for _, b in armd.action_bodies if "dry_run" in b] == [True]  # one dry run only


def test_grasp_any_with_task_zero_candidates_unchanged(armd):
    armd.grasp_tasks_cap = True
    armd.detections = []
    with open_arm(armd) as arm:
        with pytest.raises(ActionFailed) as exc:
            arm.grasp_any("cup", task="cup")
        assert exc.value.code == "IK_UNREACHABLE" and "no detections" in exc.value.message
        assert armd.action_bodies == []


def test_grasp_any_with_task_grasps_first_reachable(armd):
    armd.grasp_tasks_cap = True
    armd.detections = [_cup()]
    with open_arm(armd) as arm:
        assert arm.grasp_any("cup", task="cup").holding is True
        assert armd.action_bodies[-1][1]["task"] == "cup"


def test_grasp_forwards_detection_evidence_when_grasp_backends_advertised(armd):
    armd.grasp_tasks_cap = True
    armd.grasp_backends_cap = [
        {"name": "top_down", "available": True},
        {"name": "adaptive", "available": True},
    ]
    armd.detections = [
        {
            "format": "xywh_center",
            "class_name": "banana",
            "confidence": 0.92,
            "x": 0.5,
            "y": 0.5,
            "w": 0.2,
            "h": 0.1,
            "obb_corners": [[0.4, 0.45], [0.6, 0.45], [0.6, 0.55], [0.4, 0.55]],
            "angle_deg": 15.0,
            "angle_conf": 0.88,
            "height_m": 0.035,
            "contour": [[0.4, 0.45], [0.6, 0.45], [0.6, 0.55], [0.4, 0.55]],
        }
    ]
    with open_arm(armd) as arm:
        det = arm.detect("banana")[0]
        assert det.contour_norm == [(0.4, 0.45), (0.6, 0.45), (0.6, 0.55), (0.4, 0.55)]
        assert arm.grasp_dry_run(det, task="oblique") == (True, None, None)
        ev_dry = armd.action_bodies[-1][1]["evidence"]
        assert ev_dry["obb_corners_norm"] == [[0.4, 0.45], [0.6, 0.45], [0.6, 0.55], [0.4, 0.55]]
        assert ev_dry["angle_deg"] == pytest.approx(15.0)
        assert ev_dry["angle_conf"] == pytest.approx(0.88)
        assert ev_dry["height_m"] == pytest.approx(0.035)
        assert ev_dry["contour"] == [[0.4, 0.45], [0.6, 0.45], [0.6, 0.55], [0.4, 0.55]]

        assert arm.grasp(det, task="oblique").holding is True
        assert armd.action_bodies[-1][1]["evidence"] == ev_dry

        # Out-of-frame OBB corner (u=1.08), degenerate zero-area OBB, and >128-vertex contour
        # are omitted from evidence so default grasps never fail with INVALID_COMMAND.
        det_edge = arm.detect("banana")[0]
        det_edge.obb_corners_norm = [(0.9, 0.45), (1.08, 0.45), (1.08, 0.55), (0.9, 0.55)]
        det_edge.contour_norm = [(0.4 + 0.001 * (i % 10), 0.4 + 0.001 * (i // 10)) for i in range(129)]
        arm.grasp_dry_run(det_edge, task="oblique")
        ev_edge = armd.action_bodies[-1][1]["evidence"]
        assert "obb_corners_norm" not in ev_edge
        assert "contour" not in ev_edge
        assert ev_edge["angle_deg"] == pytest.approx(15.0)
        assert ev_edge["angle_conf"] == pytest.approx(0.88)

        det_degen = arm.detect("banana")[0]
        det_degen.obb_corners_norm = [(0.5, 0.5), (0.5, 0.5), (0.5, 0.5), (0.5, 0.5)]
        det_degen.contour_norm = [(0.2, 0.2), (0.3, 0.3), (0.4, 0.4)]
        arm.grasp_dry_run(det_degen, task="oblique")
        ev_degen = armd.action_bodies[-1][1]["evidence"]
        assert "obb_corners_norm" not in ev_degen
        assert "contour" not in ev_degen

    # Without grasp_backends advertised, older armd gets no evidence field.
    armd.grasp_backends_cap = None
    with open_arm(armd) as arm:
        det = arm.detect("banana")[0]
        arm.grasp(det, task="oblique")
        assert "evidence" not in armd.action_bodies[-1][1]


def test_grasp_any_stops_on_first_candidate_for_unsupported_planner(armd):
    armd.grasp_tasks_cap = True
    armd.grasp_backends_cap = [
        {"name": "top_down", "available": True},
        {"name": "adaptive", "available": False, "reason": "needs a 6-DOF arm"},
    ]
    armd.dry_run_reply = {
        "reachable": False,
        "code": "TASK_UNSUPPORTED",
        "planner": "adaptive",
        "task_supported": False,
        "task_reason": "task oblique needs planner adaptive: needs a 6-DOF arm",
    }
    armd.detections = [_cup(0.95), _cup(0.85), _cup(0.75)]
    with open_arm(armd) as arm:
        with pytest.raises(ActionFailed) as exc:
            arm.grasp_any("cup", task="oblique")
        assert exc.value.code == "TASK_UNSUPPORTED"
        assert "planner adaptive" in exc.value.message
        dry_runs = [b for _, b in armd.action_bodies if b.get("dry_run")]
        assert len(dry_runs) == 1, f"must stop after first candidate, got {len(dry_runs)}"


def test_grasp_dry_run_preserves_detection_unavailable_when_task_supported_false(armd):
    armd.grasp_tasks_cap = True
    armd.grasp_backends_cap = [
        {"name": "top_down", "available": True},
        {"name": "adaptive", "available": True},
    ]
    armd.dry_run_reply = {
        "reachable": False,
        "code": "DETECTION_UNAVAILABLE",
        "message": "vision provider unreachable: connection refused",
        "planner": "adaptive",
        "task_supported": False,
        "task_reason": "vision provider unreachable: connection refused",
    }
    armd.detections = [_cup(0.95), _cup(0.85)]
    with open_arm(armd) as arm:
        det = arm.detect("cup")[0]
        # WS dry-run preserves DETECTION_UNAVAILABLE instead of rewriting to TASK_UNSUPPORTED.
        assert arm.grasp_dry_run(det, task="oblique") == (
            False,
            "DETECTION_UNAVAILABLE",
            "vision provider unreachable: connection refused",
        )
        # REST dry-run preserves DETECTION_UNAVAILABLE as well.
        assert arm.client.grasp_dry_run("cup", det.box_norm, task="oblique") == (
            False,
            "DETECTION_UNAVAILABLE",
            "vision provider unreachable: connection refused",
        )
        # grasp_any does NOT misclassify DETECTION_UNAVAILABLE as TASK_UNSUPPORTED.
        with pytest.raises(ActionFailed) as exc:
            arm.grasp_any("cup", task="oblique")
        assert exc.value.code == "DETECTION_UNAVAILABLE"

        # Pinned 1.6.3 top-down mapping (reachable=True, code=None, task_supported=False)
        # still maps to TASK_UNSUPPORTED.
        armd.dry_run_reply = {
            "reachable": True,
            "code": None,
            "message": None,
            "task_supported": False,
            "task_reason": "task cup needs model_kind segment, provider has detect",
        }
        assert arm.client.grasp_dry_run("cup", det.box_norm, task="cup") == (
            False,
            "TASK_UNSUPPORTED",
            "task cup needs model_kind segment, provider has detect",
        )


def test_contour_normalization_preserves_box_units_and_clamps_slightly_out_of_range():
    from rebot.detection import parse_detections

    # Normalized box near right edge with slightly out-of-range contour vertex (x=1.06):
    # must NOT divide by (640, 480); clamps to [0, 1] instead.
    dets = parse_detections(
        {
            "width": 640,
            "height": 480,
            "detections": [
                {
                    "format": "xywh_center",
                    "class_name": "banana",
                    "confidence": 0.9,
                    "x": 0.90,
                    "y": 0.40,
                    "w": 0.20,
                    "h": 0.40,
                    "contour": [[0.82, 0.25], [1.06, 0.25], [1.06, 0.55], [0.82, 0.55]],
                }
            ],
        }
    )
    assert len(dets) == 1
    assert dets[0].contour_norm == [(0.82, 0.25), (1.0, 0.25), (1.0, 0.55), (0.82, 0.55)]

    # Declared `contour_norm` on a pixel-unit box still preserves normalized units and clamps to [0, 1].
    dets_declared = parse_detections(
        {
            "width": 640,
            "height": 480,
            "detections": [
                {
                    "format": "xywh_center",
                    "class_name": "banana",
                    "confidence": 0.9,
                    "x": 576.0,
                    "y": 192.0,
                    "w": 128.0,
                    "h": 192.0,
                    "contour_norm": [[0.82, 0.25], [1.06, 0.25], [1.06, 0.55], [0.82, 0.55]],
                }
            ],
        }
    )
    assert dets_declared[0].contour_norm == [(0.82, 0.25), (1.0, 0.25), (1.0, 0.55), (0.82, 0.55)]

    # Raw pixel `contour` on a pixel-unit box divides by image dimensions and clamps to [0, 1].
    dets_px = parse_detections(
        {
            "width": 640,
            "height": 480,
            "detections": [
                {
                    "format": "xywh_center",
                    "class_name": "banana",
                    "confidence": 0.9,
                    "x": 400.0,
                    "y": 180.0,
                    "w": 160.0,
                    "h": 120.0,
                    "contour": [[320.0, 120.0], [480.0, 120.0], [480.0, 240.0], [320.0, 240.0]],
                }
            ],
        }
    )
    assert dets_px[0].contour_norm == [(0.5, 0.25), (0.75, 0.25), (0.75, 0.5), (0.5, 0.5)]


def test_arm_methods_forward_optional_tag(armd):
    armd.devplat = True
    armd.detections = [_cup()]
    with open_arm(armd) as arm:
        arm.save_pose("bin_a", positions=[0.1, 0, 0, 0, 0, 1.5707963, 0])

        arm.move_to((0.25, 0.0, 0.2))
        assert "tag" not in armd.action_bodies[-1][1]
        arm.move_to((0.25, 0.0, 0.2), tag="Step 1: move")
        assert armd.action_bodies[-1][1]["tag"] == "Step 1: move"

        arm.move_relative(dz=0.02, tag="Step 2: rel")
        assert armd.action_bodies[-1][1]["tag"] == "Step 2: rel"

        arm.gripper_open(tag="Step 3: open")
        assert armd.action_bodies[-1][1]["tag"] == "Step 3: open"

        arm.gripper_close(tag="Step 4: close")
        assert armd.action_bodies[-1][1]["tag"] == "Step 4: close"

        arm.gripper_move(0.4, tag="Step 5: grip")
        assert armd.action_bodies[-1][1]["tag"] == "Step 5: grip"

        det = arm.detect("cup")[0]
        arm.grasp(det, tag="Step 6: grasp")
        assert armd.action_bodies[-1][1]["tag"] == "Step 6: grasp"

        arm.move_to_pose("bin_a", speed_scale=0.3, tag="Step 7: pose")
        assert armd.action_bodies[-1][1]["tag"] == "Step 7: pose"

        arm.place(pose="bin_a", speed_scale=0.3, tag="Step 8: place")
        assert armd.action_bodies[-1][1]["tag"] == "Step 8: place"


def test_torque_limit_hint_on_move_joints_home_and_pose(armd):
    armd.devplat = True
    with open_arm(armd) as arm:
        arm.save_pose("blocked", positions=[0.6, 0, 0, 0, 0, 1.5707963, 0])
        armd.action_failure = ("TORQUE_LIMIT", "J2 torque limit")
        with pytest.raises(ActionFailed) as info:
            arm.move_joints([0.0, 0.04, 0, 0, 0, 1.5707963, 0], duration=0.3)  # stops inside tolerance
        assert info.value.code == "TORQUE_LIMIT"
        assert "joint move stopped because a joint pushed against an obstacle" in info.value.message
        assert "J2 torque limit" in info.value.message
        with pytest.raises(ActionFailed) as info:
            arm.move_to_pose("blocked", speed_scale=0.5)
        assert info.value.code == "TORQUE_LIMIT" and info.value.message.startswith("pose 'blocked' stopped")
        with pytest.raises(ActionFailed) as info:
            arm.home()
        assert info.value.code == "TORQUE_LIMIT" and "park() or move away" in info.value.message
        armd.action_failure = None
        assert arm.move_joints([0.1, 0, 0, 0, 0, 1.5707963, 0], duration=0.2).action.state == "done"
