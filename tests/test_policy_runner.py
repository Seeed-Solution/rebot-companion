"""rebot-policy against the fake armd: servo stream, clipping, stop conditions, park, replay round trip.

The learned-policy test builds a tiny randomly initialised ACT policy for the recorder's synthetic
dataset features and runs ``rebot-policy`` for 10 steps. It needs lerobot (Python >= 3.12, torch):
in-process when importable, else the interpreter named by ``REBOT_LEROBOT_PYTHON`` (a venv with
``lerobot[dataset]`` 0.6.1 / 0.7.0, PyAV, pyarrow and scipy), else it skips.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fake_armd import HOME, LIMITS
from http_mock import Request
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

pytest.importorskip("av")
pytest.importorskip("pyarrow")

import rebot_companion.policy_runner as pr  # noqa: E402
from rebot.client import ArmSession, ArmStatus  # noqa: E402
from rebot_companion.lerobot_recorder import EXTRAS, LeRobotRecorder  # noqa: E402
from rebot_companion.policy_runner import (  # noqa: E402
    EXTRA_KEYS,
    Policy,
    PolicyRunner,
    ReplayPolicy,
    RunnerError,
    SinePolicy,
    _InferenceWorker,
    _Segment,
    main,
    parse_policy,
    pretrained_fps,
)

REPO = Path(__file__).resolve().parent.parent
FPS = 30
CAM = "observation.images.recamera"
W, H = 64, 48


def sine() -> SinePolicy:
    return SinePolicy(0, 0.05, 1.0)


def hold(obs) -> np.ndarray:
    """Target = the measured position."""
    return np.array(obs["observation.state"], dtype=float)


class Img(Policy):
    image_key, image_size = CAM, (H, W)

    def select(self, obs, step, t):
        return hold(obs)


class EStopClient:
    """REST client stand-in that records e-stops."""

    def __init__(self):
        self.calls = []

    def e_stop(self):
        self.calls.append("e_stop")
        return {}


@pytest.fixture
def arm(armd):
    armd.devplat = True  # safety_describe -> follower "mock"
    return armd


def runner(armd, policy, **kw) -> PolicyRunner:
    kw.setdefault("max_seconds", 0.6)
    return PolicyRunner(armd.client, policy, **kw)


def wait_until(pred, timeout=10.0, poll=0.005) -> None:
    """Wait for a condition (re-checked every ``poll`` s); fail the test after ``timeout``."""
    end, tick = time.monotonic() + timeout, threading.Event()
    while not pred():
        assert time.monotonic() < end, "condition not reached"
        tick.wait(poll)


def run_with(armd, policy, action=None, at_step=5, **kw):
    """Run in a thread; call ``action()`` once the policy is asked for step ``at_step`` (the stream is live)."""
    reached = threading.Event()
    select = policy.select

    def counting(obs, step, t):
        if step >= at_step:
            reached.set()
        return select(obs, step, t)

    policy.select = counting
    r = runner(armd, policy, **kw)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("res", r.run()), daemon=True)
    t.start()
    if action is not None:
        assert reached.wait(10), "the run did not reach the injection step"
        action()
    t.join(timeout=20)
    assert not t.is_alive()
    return out["res"]


def assert_in_order(armd) -> None:
    seqs = [s for s, _, _ in armd.servo_log]
    assert seqs and seqs == list(range(seqs[0], seqs[0] + len(seqs)))


# --------------------------------------------------------------------------- stream + park


def test_sine_streams_frames_in_order_and_parks(arm):
    res = runner(arm, SinePolicy(0, 0.1, 1.0), max_seconds=1.0).run()
    assert res.reason == "max_seconds", res
    # upper bounds: a loaded host may run fewer steps and frames in the 1 s deadline, never more
    assert 0 < res.steps <= FPS + 1
    assert 0 < res.frames <= 1.0 * 50 + 2
    assert_in_order(arm)
    assert len(arm.servo_log) == res.frames
    assert arm.dropped_servo_frames == 0
    j1 = [t[0] for _, t, _ in arm.servo_log]
    assert max(j1) == pytest.approx(0.1, abs=0.02) and min(j1) == pytest.approx(-0.1, abs=0.02)
    assert arm.commands[-2:] == ["/api/v1/motion/stop", "/api/v1/motion/unload"]
    assert res.parked and arm.state == "Idle" and not arm.is_torqued
    assert arm.lease is None
    for key in ("obs_age_ms", "inference_ms", "send_lag_ms", "step_lag_ms"):
        assert res.latency_ms[key]["n"] > 0
    assert res.latency_ms["obs_age_ms"]["max"] < 200


def test_interpolates_between_policy_steps(arm):
    """A 5 Hz policy step to +0.1 rad reaches armd as several 50 Hz frames, not one jump."""

    class Step(Policy):
        fps = 5

        def select(self, obs, step, t):
            return np.array(HOME) + np.array([0.1 * (step >= 1), 0, 0, 0, 0, 0, 0])

    res = runner(arm, Step(), max_seconds=0.8, park=False).run()
    assert res.reason == "max_seconds"
    j1 = [round(t[0], 4) for _, t, _ in arm.servo_log]
    rising = [v for v in j1 if 0.001 < v < 0.099]
    assert len(rising) >= 5, j1
    assert j1 == sorted(j1), j1


def test_the_last_segment_completes_before_policy_done(arm):
    """A 5 Hz policy that ends right after one step: the stream reaches that step's target before it stops."""

    class OneStep(Policy):
        fps = 5

        def select(self, obs, step, t):
            return np.array(HOME) + np.array([0.05, 0, 0, 0, 0, 0, 0]) if step == 0 else None

    res = runner(arm, OneStep(), max_seconds=5, park=False).run()
    assert res.reason == "policy_done", res
    j1 = [t[0] for _, t, _ in arm.servo_log]
    assert j1[-1] == pytest.approx(HOME[0] + 0.05, abs=1e-9), j1
    assert sum(abs(v - (HOME[0] + 0.05)) < 1e-9 for v in j1) >= 2, j1  # held at the target


def test_a_stale_camera_during_the_final_hold_stops(arm):
    """The hold after the last step keeps the camera freshness check."""
    gone = threading.Event()

    class Cam:
        def latest(self):
            return (time.monotonic() - (2.0 if gone.is_set() else 0.0), np.zeros((H, W, 3), np.uint8))

    class ImgOneStep(Policy):
        fps, image_key, image_size = 5, CAM, (H, W)

        def select(self, obs, step, t):
            if step == 0:
                return np.array(HOME) + np.array([0.05, 0, 0, 0, 0, 0, 0])
            gone.set()  # the camera stops right as the policy ends
            return None

    res = runner(arm, ImgOneStep(), camera=Cam(), max_seconds=5, park=False).run()
    assert res.reason == "camera_stale", res


@pytest.mark.parametrize("kw", [{}, {"max_steps": 2}])
def test_the_deadline_during_the_final_hold_reports_max_seconds(arm, kw):
    """Policy ends at 0.5 s; its hold would last to 1.0 s, past the 0.8 s deadline: max_seconds, every time."""

    class TwoHz(Policy):
        fps = 2

        def select(self, obs, step, t):
            return np.array(HOME) + np.array([0.02, 0, 0, 0, 0, 0, 0]) if step == 0 or kw else None

    res = runner(arm, TwoHz(), max_seconds=0.8, stall_s=5, park=False, **kw).run()
    assert res.reason == "max_seconds", res


def test_no_park_holds(arm):
    res = runner(arm, sine(), park=False).run()
    assert res.reason == "max_seconds"
    assert "/api/v1/motion/unload" not in arm.commands
    assert arm.state == "Armed" and arm.is_torqued
    assert not res.parked and "holding" in res.park_detail


def test_torques_on_an_idle_arm(arm):
    assert arm.state == "Idle"
    runner(arm, sine(), max_seconds=0.2).run()
    assert arm.commands[0] == "/api/v1/torque"


# --------------------------------------------------------------------------- clipping


def test_lead_clip_keeps_frames_near_the_measured_position(arm):
    arm.servo_max_lead_rad = 0.05
    res = runner(arm, SinePolicy(0, 0.5, 0.5), max_seconds=1.0, park=False).run()
    assert res.reason == "max_seconds"
    assert res.lead_clipped_frames > 0
    assert res.lead_clips_per_joint[0] > 0 and sum(res.lead_clips_per_joint[1:]) == 0
    # the runner clips against an observation up to one tick old; the fake moves 0.04 rad per tick
    assert max(abs(t[0] - p[0]) for _, t, p in arm.servo_log) <= 0.05 + 0.045
    assert arm.dropped_servo_frames == 0


def test_joint_limit_clip_on_the_gripper(arm):
    res = runner(arm, SinePolicy(6, 0.5, 1.0), max_seconds=0.6, park=False).run()
    assert res.reason == "max_seconds", res
    assert res.limit_clipped_frames > 0
    assert max(t[6] for _, t, _ in arm.servo_log) <= LIMITS[6][1]
    assert res.lead_clips_per_joint[6] == 0  # armd exempts the gripper from the lead cap


# --------------------------------------------------------------------------- stop conditions


def test_stop_on_fault_does_not_park(arm):
    res = run_with(arm, sine(), lambda: arm.trigger_fault("FollowingError"), max_seconds=5)
    assert res.reason == "fault" and res.detail == "FOLLOWING_ERROR"
    assert not res.parked and "Fault" in res.park_detail
    assert "/api/v1/motion/unload" not in arm.commands
    assert res.duration_s < 2


def test_stop_on_estop(arm):
    res = run_with(arm, sine(), arm.do_estop, max_seconds=5)
    assert res.reason == "estop" and not res.parked


def test_stop_on_collision_hold(arm):
    arm.collision_cfg["enabled"] = True
    res = run_with(arm, sine(), lambda: arm.trip_collision(resume_after_s=5), max_seconds=5)
    assert res.reason == "collision_hold"
    assert not res.parked and "collision" in res.park_detail


def test_stop_on_blocked_hold(arm):
    def block():
        arm.motion_limit = {"reason": "blocked", "joint": 1, "since_ms": 1}

    res = run_with(arm, sine(), block, max_seconds=5)
    assert res.reason == "blocked"


def test_stop_on_lease_loss(arm):
    other = {}

    def preempt():
        other["s"] = ArmSession(arm.client, client_id="cockpit", force=True).open()

    res = run_with(arm, sine(), preempt, max_seconds=5)
    other["s"].close()
    assert res.reason == "lease_lost"
    assert not res.parked and "lease" in res.park_detail


def test_stop_on_servo_rejection_then_parks(arm):
    def busy():
        arm.motion_gate = lambda targets, servo=False: (409, "MOTION_BUSY") if servo else None

    res = run_with(arm, sine(), busy, max_seconds=5)
    assert res.reason == "servo_rejected" and "MOTION_BUSY" in res.detail
    assert res.parked


def test_stop_on_structured_servo_violation_includes_details(arm, monkeypatch):
    from rebot.client import ArmSession, ServoRejected

    real_servo = ArmSession.servo
    calls = 0

    def reject_servo(self, positions):
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise ServoRejected(
                {
                    "type": "servo_reject",
                    "code": "WORKSPACE_VIOLATION",
                    "message": "servo step violates keepout",
                    "constraint_id": "keepout:wall",
                    "geometry_id": "capsule:elbow",
                    "violation_phase": "servo_step",
                    "reason": "elbow capsule penetrated wall",
                }
            )
        return real_servo(self, positions)

    monkeypatch.setattr(ArmSession, "servo", reject_servo)
    res = runner(arm, sine(), max_seconds=5).run()
    assert res.reason == "servo_rejected"
    assert "WORKSPACE_VIOLATION" in res.detail
    assert "constraint_id=keepout:wall" in res.detail
    assert "geometry_id=capsule:elbow" in res.detail
    assert "violation_phase=servo_step" in res.detail
    assert "reason=elbow capsule penetrated wall" in res.detail
    assert res.parked


def test_stop_on_policy_stall(arm):
    release = threading.Event()

    class Slow(Policy):
        def select(self, obs, step, t):
            if step == 3:
                release.wait(10)  # held until the runner has given up on it
            return hold(obs)

    try:
        res = runner(arm, Slow(), max_seconds=5, stall_s=0.3).run()
    finally:
        release.set()
    assert res.reason == "policy_stall"
    assert res.parked


def test_interrupt_during_torque_on_parks_and_releases(arm, monkeypatch):
    real = ArmSession.torque

    def torque_then_ctrl_c(self, enable):
        real(self, enable)
        raise KeyboardInterrupt

    monkeypatch.setattr(ArmSession, "torque", torque_then_ctrl_c)
    res = runner(arm, sine(), max_seconds=5).run()
    assert res.reason == "interrupted" and res.steps == 0 and arm.servo_log == []
    assert res.parked, res
    assert arm.commands[0] == "/api/v1/torque" and arm.commands[-1] == "/api/v1/motion/unload"
    assert not arm.is_torqued and arm.lease is None


def test_interrupt_before_torque_on_only_releases(arm, monkeypatch):
    def ctrl_c(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(PolicyRunner, "_resolve_obs_age", ctrl_c)
    arm.state, arm.is_torqued = "Armed", True  # nothing to switch on
    res = runner(arm, sine(), max_seconds=5).run()
    assert res.reason == "interrupted"
    assert arm.commands == [] and arm.lease is None


def test_cli_a_second_signal_during_cleanup_does_not_abort_stop_and_park(http_armd, capfd, monkeypatch):
    """Ctrl-C mid-run, then Ctrl-C and SIGTERM again during motion/stop and unload: cleanup completes."""
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signals are delivered to the main thread")

    class CtrlC(Policy):
        def select(self, obs, step, t):
            if step == 3:
                os.kill(os.getpid(), signal.SIGINT)
            return hold(obs)

    def again(real, *sigs):
        def wrapper(self, *a, **k):
            for sig in sigs:
                os.kill(os.getpid(), sig)  # the handler runs on this (main) thread before the call
            return real(self, *a, **k)

        return wrapper

    monkeypatch.setattr(pr, "parse_policy", lambda *a, **k: CtrlC())
    monkeypatch.setattr(ArmSession, "stop", again(ArmSession.stop, signal.SIGINT))
    monkeypatch.setattr(ArmSession, "unload", again(ArmSession.unload, signal.SIGINT, signal.SIGTERM))
    before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    assert main(["--armd", http_armd.http_url, "--policy", "x", "--max-seconds", "10"]) == 130
    out = capfd.readouterr()
    assert "stopped: interrupted" in out.out and "parked" in out.out, out
    assert "Traceback" not in out.err and out.err.count("finishing stop and park") == 3, out.err
    assert http_armd.commands[-2:] == ["/api/v1/motion/stop", "/api/v1/motion/unload"]
    assert not http_armd.is_torqued and http_armd.lease is None
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before  # restored


def test_cli_ctrl_c_before_the_run_returns_130(http_armd, capsys, monkeypatch):
    def ctrl_c(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(PolicyRunner, "run", ctrl_c)
    assert main(["--armd", http_armd.http_url, "--policy", "sine:1:0.05:1"]) == 130
    assert "interrupted" in capsys.readouterr().err


def test_stop_on_bad_action(arm):
    class Short(Policy):
        def select(self, obs, step, t):
            return np.zeros(6)

    res = runner(arm, Short(), max_seconds=5).run()
    assert res.reason == "bad_action"


def test_policy_exception_still_parks(arm):
    class Boom(Policy):
        def select(self, obs, step, t):
            if step == 2:
                raise RuntimeError("cuda out of memory")
            return hold(obs)

    res = runner(arm, Boom(), max_seconds=5).run()
    assert res.reason == "error" and "cuda" in res.detail
    assert res.parked


def test_stale_camera_stops():
    class Cam:
        def latest(self):
            return (time.monotonic() - 2.0, np.zeros((H, W, 3), np.uint8))

    r = PolicyRunner(None, Img(), Cam())
    assert r._camera_image(time.monotonic()) is None
    assert r.result.reason == "camera_stale"


def test_extra_inputs_match_the_recorder_features():
    assert EXTRA_KEYS == {"observation.velocity": "velocities", "observation.effort": "torques"}
    assert set(EXTRA_KEYS) == {key for key, _ in EXTRAS.values()}


def test_image_policy_needs_a_camera():
    with pytest.raises(RunnerError, match="camera"):
        PolicyRunner(None, Img())


# --------------------------------------------------------------------------- operator gate


def test_real_follower_needs_the_operator_flag(arm, monkeypatch):
    monkeypatch.setattr(arm.client, "get_safety_describe", lambda: {"device": {"follower": "rebot-dm"}})
    with pytest.raises(RunnerError, match="i-am-at-the-arm"):
        runner(arm, sine()).run()
    assert arm.acquires == []  # refused before taking the lease
    res = runner(arm, sine(), operator_present=True, max_seconds=0.2).run()
    assert res.reason == "max_seconds" and res.follower == "rebot-dm"


def test_unknown_follower_needs_the_operator_flag(armd):
    armd.devplat = False  # no safety_describe -> follower unknown
    with pytest.raises(RunnerError, match="unknown"):
        runner(armd, sine()).run()


def test_refuses_an_arm_in_fault(arm):
    arm.trigger_fault("FollowingError")
    with pytest.raises(RunnerError, match="Fault"):
        runner(arm, sine()).run()
    assert arm.servo_log == []


# --------------------------------------------------------------------------- policy specs


def home_dataset(root: Path, n: int = 45, hold: int = 15, ramp: float = 0.3, image: bool = True) -> np.ndarray:
    """A recorder dataset at the fake's home pose: J1 ramps 0 -> ``ramp`` over ``n`` frames, then holds."""
    rec = LeRobotRecorder(
        root, "test/home", fps=FPS, camera_url=None, armd_host=None, task="pick the cup", with_camera=image
    )
    rec.start_episode(sample=False)
    actions = []
    for i in range(n + hold):
        a = np.array(HOME)
        a[0] = ramp * min(i, n) / n
        state = a - 0.01 * (i < n)
        img = np.full((H, W, 3), 16 + (i * 8) % 224, np.uint8) if image else None
        rec.add_frame(state.tolist(), a.tolist(), img)
        actions.append(a)
    rec.stop_episode()
    rec.save()
    rec.close()
    return np.array(actions)


def test_parse_policy(tmp_path):
    actions = home_dataset(tmp_path / "ds", image=False)
    p = parse_policy(f"replay:{tmp_path / 'ds'}:0")
    assert isinstance(p, ReplayPolicy) and p.fps == FPS
    np.testing.assert_allclose(p.actions, actions, atol=1e-6)
    assert isinstance(parse_policy(f"scripted:replay:{tmp_path / 'ds'}:0"), ReplayPolicy)
    s = parse_policy("sine:gripper:0.2:2")
    assert (s.joint, s.amp, s.period) == (6, 0.2, 2.0)
    assert parse_policy("scripted:sine:2").joint == 1
    with pytest.raises(RunnerError, match="episode 3"):
        parse_policy(f"replay:{tmp_path / 'ds'}:3")
    for bad in ("sine:9", "sine:1:2.0", "replay:x", "scripted:wave", "sin:1", "replay2:x:0", "Sine:1:0.1:2"):
        with pytest.raises(ValueError):
            parse_policy(bad)


@pytest.mark.parametrize(
    "data_path,match",
    [
        ("../outside/file-{file_index:03d}.parquet", "outside the dataset"),
        ("/etc/{chunk_index}.parquet", "outside the dataset"),
        ("data/{unknown}.parquet", "cannot be resolved"),
        (None, "no data_path"),
    ],
)
def test_replay_data_path_stays_inside_the_dataset(tmp_path, data_path, match):
    home_dataset(tmp_path / "ds", image=False)
    info_path = tmp_path / "ds" / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["data_path"] = data_path
    info_path.write_text(json.dumps(info))
    with pytest.raises(RunnerError, match=match):
        ReplayPolicy(tmp_path / "ds", 0)


def test_unknown_prefix_is_not_sent_to_the_hub(monkeypatch):
    loaded = []
    monkeypatch.setattr(pr, "LeRobotPolicy", lambda spec, **kw: loaded.append(spec))
    with pytest.raises(ValueError, match="unknown policy prefix"):
        parse_policy("sin:1")
    parse_policy("user/act_pick_cup")  # a Hub repo id still loads
    assert loaded == ["user/act_pick_cup"]


def test_pretrained_fps_from_train_config(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    assert pretrained_fps(model) is None  # no train_config.json
    cfg = model / "train_config.json"
    cfg.write_text(json.dumps({"env": {"fps": 15}, "dataset": {"repo_id": "test/home"}}))
    assert pretrained_fps(model)[0] == 15
    home_dataset(tmp_path / "ds", image=False)
    cfg.write_text(json.dumps({"env": None, "dataset": {"repo_id": "test/home", "root": str(tmp_path / "ds")}}))
    assert pretrained_fps(model) == (FPS, str(tmp_path / "ds" / "meta" / "info.json"))
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "cache"))
    cfg.write_text(json.dumps({"env": None, "dataset": {"repo_id": "test/home", "root": None}}))
    assert pretrained_fps(model) is None  # dataset not in the cache
    (tmp_path / "cache" / "test").mkdir(parents=True)
    (tmp_path / "ds").rename(tmp_path / "cache" / "test" / "home")
    assert pretrained_fps(model)[0] == FPS


@pytest.mark.parametrize(
    "cfg,match",
    [
        ({"env": {"fps": 30.9}}, "whole number"),
        ({"env": {"fps": float("inf")}}, "whole number"),
        ({"env": {"fps": float("nan")}}, "whole number"),
        ({"env": {"fps": 0}}, "whole number"),
        ({"env": {"fps": "30"}}, "whole number"),
        ({"env": {"fps": True}}, "whole number"),
        ({"env": "pusht"}, "not a JSON object"),
        ({"env": None, "dataset": [1]}, "not a JSON object"),
        ({"dataset": {"root": 3}}, "not a string"),
        ([1, 2], "not a JSON object"),
    ],
)
def test_malformed_train_config_fps_is_refused(tmp_path, cfg, match):
    (tmp_path / "train_config.json").write_text(json.dumps(cfg))  # json writes inf/nan as Infinity/NaN
    with pytest.raises(ValueError, match=match):
        pretrained_fps(tmp_path)


def test_malformed_dataset_info_fps_is_refused(tmp_path):
    (tmp_path / "ds" / "meta").mkdir(parents=True)
    (tmp_path / "ds" / "meta" / "info.json").write_text(json.dumps({"fps": 29.97}))
    (tmp_path / "train_config.json").write_text(json.dumps({"dataset": {"root": str(tmp_path / "ds")}}))
    with pytest.raises(ValueError, match="29.97"):
        pretrained_fps(tmp_path)
    assert pretrained_fps(tmp_path / "ds") is None  # no train_config.json at all


def test_unknown_policy_fps_names_the_problem():
    class Unknown(Policy):
        fps, fps_problem = None, "train_config.json env fps 30.9 is not a whole number > 0"

    with pytest.raises(ValueError, match=r"30.9 .*pass --fps"):
        PolicyRunner(None, Unknown())


def test_unknown_policy_fps_needs_an_explicit_fps():
    class Unknown(Policy):
        fps = None

    with pytest.raises(ValueError, match="--fps"):
        PolicyRunner(None, Unknown())
    assert PolicyRunner(None, Unknown(), fps=15).fps == 15


def test_replay_round_trip(arm, tmp_path):
    """Recorder dataset -> replay through armd -> recorder observes the arm -> same trajectory."""
    actions = home_dataset(tmp_path / "a")
    rec = LeRobotRecorder(tmp_path / "b", "test/b", fps=FPS, camera_url=None, armd_host=arm.url, task="t")
    with rec:
        rec.start_episode()
        res = runner(arm, ReplayPolicy(tmp_path / "a", 0), max_seconds=10, park=False).run()
        # the recorder samples the held arm for a few more ticks after the run
        n = len(rec._ep.state)
        wait_until(lambda: len(rec._ep.state) >= n + 3)
        rec.stop_episode()
        rec.save()
    assert res.reason == "policy_done" and res.steps == len(actions)
    assert res.lead_clipped_frames == 0 and arm.dropped_servo_frames == 0
    import pyarrow.parquet as pq

    state = np.array(pq.read_table(tmp_path / "b/data/chunk-000/file-000.parquet").to_pydict()["observation.state"])
    j1 = state[:, 0]
    assert j1[-1] == pytest.approx(actions[-1, 0], abs=0.01)
    assert j1.max() == pytest.approx(actions[:, 0].max(), abs=0.01)
    np.testing.assert_allclose(state[-1, 1:], actions[-1, 1:], atol=1e-3)
    # the arm follows the ramp: halfway through the replay J1 is near the middle of the ramp
    mid = np.argmin(np.abs(j1 - 0.15))
    assert 0.1 < mid / len(j1) < 0.9


# --------------------------------------------------------------------------- CLI over real HTTP


@pytest.fixture
def http_armd(arm):
    """The fake armd on one port for WS and REST GETs (the CLI and subprocesses use real HTTP)."""

    def process_request(conn, request):
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        res = arm.rest(Request("GET", f"http://h{request.path}", None, dict(request.headers.raw_items())))
        return conn.respond(res.status, res.body.decode() if res.body else "")

    server = serve(arm.handler, "127.0.0.1", 0, process_request=process_request)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    arm.http_url = f"http://127.0.0.1:{server.socket.getsockname()[1]}"
    yield arm
    server.shutdown()


def test_cli_sine(http_armd, tmp_path, capsys):
    log_path = tmp_path / "run.jsonl"
    argv = ["--armd", http_armd.http_url, "--policy", "sine:1:0.05:1", "--max-steps", "15", "--log", str(log_path)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "stopped: max_steps" in out and "parked" in out
    lines = [json.loads(x) for x in log_path.read_text().splitlines()]
    assert lines[-1]["summary"]["steps"] == 15
    assert [x["step"] for x in lines[:-1]] == list(range(15))


def test_cli_rejects_without_camera(http_armd, capsys, monkeypatch):
    monkeypatch.setattr(pr, "parse_policy", lambda *a, **k: Img())
    assert main(["--armd", http_armd.http_url, "--policy", "x"]) == 1
    assert "--camera" in capsys.readouterr().err


# --------------------------------------------------------------------------- learned policy (lerobot)


@pytest.fixture
def camera_server():
    """reCamera-style H.264 stream (Annex-B access unit + 8-byte unix-ms tail per message) at 30 fps."""
    from test_lerobot_recorder import h264_aus

    aus = h264_aus(90)
    done = threading.Event()

    def handler(ws):
        i = 0
        try:
            while not done.wait(1 / FPS if i else 0):  # paced at FPS, ends with the fixture
                ws.send(aus[i % len(aus)] + int(time.time() * 1000).to_bytes(8, "little"))
                i += 1
        except ConnectionClosed:
            pass

    server = serve(handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}/"
    done.set()
    server.shutdown()


BUILD_ACT = r"""
import sys
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
root, out = sys.argv[1], sys.argv[2]
meta = LeRobotDatasetMetadata("test/home", root=root)
cfg = ACTConfig(device="cpu", chunk_size=10, n_action_steps=10, dim_model=32, dim_feedforward=64, n_heads=2,
                n_encoder_layers=1, n_decoder_layers=1, n_vae_encoder_layers=1, pretrained_backbone_weights=None,
                push_to_hub=False)
policy = make_policy(cfg, ds_meta=meta)
pre, post = make_pre_post_processors(cfg, dataset_stats=meta.stats)
for obj in (policy, pre, post):
    obj.save_pretrained(out)
print("ok")
"""


def lerobot_python() -> str | None:
    try:
        import lerobot.datasets  # noqa: F401  (lerobot[dataset])
        import scipy  # noqa: F401

        return sys.executable
    except ImportError:
        return os.environ.get("REBOT_LEROBOT_PYTHON") or None


def test_act_policy_runs_10_steps(http_armd, camera_server, tmp_path):
    python = lerobot_python()
    if python is None:
        pytest.skip(
            "lerobot not importable (needs Python >= 3.12 and torch). Set REBOT_LEROBOT_PYTHON to a venv python "
            "with lerobot[dataset] 0.6.1 or 0.7.0, PyAV, pyarrow and scipy"
        )
    home_dataset(tmp_path / "ds")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(REPO)}
    res = subprocess.run(
        [python, "-c", BUILD_ACT, str(tmp_path / "ds"), str(tmp_path / "act")],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    log_path = tmp_path / "act.jsonl"
    cmd = [python, "-m", "rebot_companion.policy_runner", "--armd", http_armd.http_url, "--camera", camera_server]
    # end on the step count, not a wall-clock window: a late step (ACT chunk inference) re-anchors the
    # schedule and would leave fewer than 10 steps in a 10-period max_seconds
    cmd += ["--policy", str(tmp_path / "act"), "--fps", str(FPS), "--max-steps", "10", "--max-seconds", "30"]
    cmd += ["--device", "cpu", "--task", "pick the cup", "--log", str(log_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    print(res.stdout)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    lines = [json.loads(x) for x in log_path.read_text().splitlines()]
    summary = lines[-1]["summary"]
    assert summary["reason"] == "max_steps" and summary["steps"] == 10, summary
    assert summary["policy"].startswith("lerobot:act:")
    assert summary["frames"] > 0 and summary["parked"]
    steps = lines[:-1]
    assert len(steps) == 10 and all(len(s["action"]) == 7 for s in steps)
    assert all(s["camera_age_ms"] is not None for s in steps)
    assert "from local directory" in res.stdout
    assert "camera observation.images.recamera (48, 64)" in res.stdout
    assert_in_order(http_armd)
    assert http_armd.dropped_servo_frames == 0


# --------------------------------------------------------------------------- sender unit tests (stub session)


def obs_status(positions=None, state="Moving"):
    return ArmStatus(
        timestamp=0.0,
        positions=list(HOME if positions is None else positions),
        velocities=[0.0] * 7,
        torques=[0.0] * 7,
        temperatures=[0.0] * 7,
        is_torqued=True,
        safety_state=state,
        epoch_id=1,
    )


class StubSession:
    """Synchronous stand-in for ArmSession: the sender loop runs in the test thread."""

    lease_lost = None
    has_lease = True

    def __init__(self, runner, obs=None, age=0.0, on_obs=None, max_frames=5):
        self.runner, self.obs, self.age, self.on_obs = runner, obs or obs_status(), age, on_obs
        self.max_frames = max_frames
        self.sent: list[list[float]] = []
        self.reads = 0

    def latest_observation_timed(self):
        self.reads += 1
        if self.on_obs is not None:
            self.on_obs(self)
        return (time.monotonic() - self.age, self.obs)

    def latest_observation(self):
        return self.obs

    def servo(self, positions):
        self.sent.append(list(positions))
        if len(self.sent) >= self.max_frames:
            self.runner.request_stop("test_done")


def stub_runner(policy=None, **kw):
    r = PolicyRunner(None, policy or sine(), **kw)
    r.limits = list(LIMITS)
    r.result.lead_clips_per_joint = [0] * 7
    home = np.array(HOME)
    now = time.monotonic()
    r._segment = _Segment(home, home, now, 0.0)
    r._last_sent = home.copy()
    r._last_target_t = now + 3600  # no stall
    r._deadline = now + 3600
    return r


def test_no_servo_frame_after_a_stop_requested_during_the_tick():
    """A stop that arrives after the loop-boundary check (here: while reading telemetry) sends no frame."""
    r = stub_runner()
    r.session = StubSession(r, on_obs=lambda s: r.request_stop("fault", "injected"))
    r._send_loop()
    assert r.session.sent == []
    assert r.result.reason == "fault"


def test_request_stop_sets_the_event_before_anything_else(monkeypatch):
    r = stub_runner()
    seen = {}

    def spy(*a, **k):
        seen["stop_set"] = r._stop.is_set()

    monkeypatch.setattr(pr.log, "warning", spy)
    r.request_stop("fault", "x")
    assert seen["stop_set"] is True


def test_a_hung_sender_fails_closed_with_e_stop():
    """If the sender does not end within sender_join_s (a send stuck in the socket), the runner e-stops over REST."""
    r = stub_runner(send_timeout_s=0.02, sender_join_s=0.05)
    release = threading.Event()
    r._sender = threading.Thread(target=release.wait, daemon=True)
    r._sender.start()
    r.client = EStopClient()
    r.session = StubSession(r)
    try:
        assert r._stop_sender() is False
    finally:
        release.set()
    assert r.client.calls == ["e_stop"]
    assert "sender" in r.result.park_detail


def test_request_stop_does_not_wait_forever_for_a_stuck_send():
    r = stub_runner(send_timeout_s=0.02, sender_join_s=0.05)
    held, release = threading.Event(), threading.Event()

    def stuck():
        with r._send_lock:
            held.set()
            release.wait()

    t = threading.Thread(target=stuck, daemon=True)
    t.start()
    held.wait()
    try:
        r.request_stop("fault", "x")  # returns after sender_join_s instead of blocking
        assert r._stop.is_set() and r.result.reason == "fault"
    finally:
        release.set()


# --------------------------------------------------------------------------- timing bounds


@pytest.mark.parametrize("name", ["fps", "servo_hz", "max_seconds", "stall_s", "max_frame_age_s"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0, -1])
def test_timing_parameters_must_be_finite_and_positive(name, value):
    with pytest.raises(ValueError, match=name):
        PolicyRunner(None, sine(), **{name: value})


def test_the_sender_enforces_the_deadline():
    r = stub_runner()
    r._deadline = time.monotonic() - 1e-3
    r.session = StubSession(r)
    r._send_loop()
    assert r.session.sent == [] and r.result.reason == "max_seconds"


def test_max_seconds_holds_while_inference_blocks(arm):
    """Inference that blocks past the deadline does not extend the stream: the sender stops on time."""
    holder = {}

    class Blocking(Policy):
        def select(self, obs, step, t):
            if step == 1:
                holder["r"]._stop.wait(5.0)  # released by the sender's deadline stop
            return hold(obs)

    r = runner(arm, Blocking(), max_seconds=0.1, stall_s=10, park=False)
    holder["r"] = r
    res = r.run()
    assert res.reason == "max_seconds", res
    assert res.steps <= 1  # step 1 never returned
    assert res.frames <= 0.1 * 50 + 2  # no frame after the deadline
    # bounded by the deadline plus the sender join, not by the 5 s the inference would block
    assert res.duration_s < 0.1 + r.sender_join_s


# --------------------------------------------------------------------------- telemetry checks


def test_stale_telemetry_stops_the_sender():
    r = stub_runner()
    r.session = StubSession(r, age=0.2)  # newest observation received 200 ms ago
    r._send_loop()
    assert r.session.sent == [] and r.result.reason == "stale_observation"


@pytest.mark.parametrize("positions", [[float("nan")] + HOME[1:], HOME[:6], [float("inf")] * 7])
def test_malformed_telemetry_stops_the_sender(positions):
    r = stub_runner()
    r.session = StubSession(r, obs=obs_status(positions))
    r._send_loop()
    assert r.session.sent == [] and r.result.reason == "bad_observation"


def test_max_steps_ends_the_run_after_that_many_steps(arm):
    res = runner(arm, sine(), max_seconds=30, max_steps=4, park=False).run()
    assert res.reason == "max_steps" and res.ok and res.steps == 4, res


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_max_steps_is_validated(value):
    with pytest.raises(ValueError, match="max_steps"):
        PolicyRunner(None, sine(), max_steps=value)


@pytest.mark.parametrize("value", [float("nan"), 0, -0.1])
def test_max_obs_age_is_validated(value):
    with pytest.raises(ValueError, match="max_obs_age_s"):
        PolicyRunner(None, sine(), max_obs_age_s=value)


def test_fresh_telemetry_keeps_streaming():
    r = stub_runner()
    r.session = StubSession(r, max_frames=3)
    r._send_loop()
    assert len(r.session.sent) == 3 and r.result.reason == "test_done"


# --------------------------------------------------------------------------- interpolation start


def test_a_new_segment_starts_from_the_last_sent_frame():
    """After lead clipping the last sent frame lags the nominal path; the next segment starts there,
    not at the nominal point, so it does not keep pushing toward the old target."""
    r = stub_runner()
    home = np.array(HOME)
    old_target = home.copy()
    old_target[0] = 1.0
    r._segment = _Segment(home, old_target, time.monotonic() - 1.0, 0.1)  # nominal point: 1.0 rad
    sent = home.copy()
    sent[0] = 0.19  # what the lead clip let through
    r._last_sent = sent
    new_target = home.copy()
    new_target[0] = 0.2
    r._publish(new_target)
    np.testing.assert_allclose(r._segment.start, sent)
    frames = [r._segment.at(r._segment.t0 + f * r._segment.duration) for f in np.linspace(0, 1, 6)]
    assert all(0.19 - 1e-9 <= f[0] <= 0.2 + 1e-9 for f in frames)


def test_the_first_segment_starts_from_the_measured_position(arm):
    """Before any frame is sent the reference is the measured position."""
    arm.positions = list(HOME)
    arm.positions[0] = 0.05
    r = runner(arm, sine(), max_seconds=0.05, park=False)
    r.run()
    first = arm.servo_log[0][1]
    assert first[0] == pytest.approx(0.05, abs=0.02)


# --------------------------------------------------------------------------- limits and lead together


def test_lead_clip_cannot_push_a_frame_past_the_joint_limit():
    """Measured J1 beyond its limit by more than the lead: [limit] and [measured +- lead] do not overlap,
    so no frame is sent (the old order clipped to the limit, then the lead clip moved it back out)."""
    r = stub_runner()
    pos = list(HOME)
    pos[0] = LIMITS[0][1] + 0.3
    r.session = StubSession(r, obs=obs_status(pos))
    r._send_loop()
    assert r.session.sent == []
    assert r.result.reason == "outside_limits"


def test_frames_stay_in_the_intersection_of_limit_and_lead():
    r = stub_runner()
    pos = list(HOME)
    pos[0] = LIMITS[0][1] + 0.1  # beyond the limit, but within the lead of it
    r._last_sent[0] = LIMITS[0][1] - pr.LIMIT_MARGIN
    r.session = StubSession(r, obs=obs_status(pos), max_frames=2)
    r._send_loop()
    assert len(r.session.sent) == 2
    lead = r.lead * 0.95
    for f in r.session.sent:
        assert pos[0] - lead - 1e-9 <= f[0] <= LIMITS[0][1]


@pytest.mark.parametrize(
    "limits",
    [
        LIMITS[:6],
        [(float("nan"), 1.0)] + LIMITS[1:],
        [(1.0, -1.0)] + LIMITS[1:],
        [(-1.0, float("inf"))] + LIMITS[1:],
    ],
)
def test_bad_schema_limits_are_refused_before_torque(arm, monkeypatch, limits):
    import fake_armd

    monkeypatch.setattr(fake_armd, "LIMITS", limits)
    with pytest.raises(RunnerError, match="limits"):
        runner(arm, sine()).run()
    assert arm.commands == [] and arm.acquires == []


def test_stop_reaches_the_e_stop_within_its_bound_while_a_send_is_stuck():
    """The real sender stuck inside servo() (holding whatever locks it holds while sending): request_stop,
    _publish and _stop_sender all return within their bounds and the REST e-stop goes out."""
    r = stub_runner(send_timeout_s=0.02, sender_join_s=0.05)
    entered, release = threading.Event(), threading.Event()

    class Stuck(StubSession):
        def servo(self, positions):
            entered.set()
            release.wait()

    r.session, r.client = Stuck(r), EStopClient()
    r._sender = threading.Thread(target=r._send_loop, daemon=True)
    r._sender.start()
    assert entered.wait(5)
    done = threading.Event()

    def stopper():
        r._publish(np.array(HOME))  # the policy thread must not block on the stuck send either
        r.request_stop("fault", "x")
        r._stop_sender()
        done.set()

    threading.Thread(target=stopper, daemon=True).start()
    try:
        assert done.wait(1.0), "request_stop/_stop_sender blocked behind the stuck send"
        assert r.client.calls == ["e_stop"] and r.result.reason == "fault"
    finally:
        release.set()


# --------------------------------------------------------------------------- blocked inference


@pytest.mark.parametrize(
    "kw,reason",
    [({"max_seconds": 0.3, "stall_s": 10}, "max_seconds"), ({"max_seconds": 10, "stall_s": 0.3}, "policy_stall")],
)
def test_inference_that_never_returns_still_stops_parks_and_releases(arm, kw, reason):
    never = threading.Event()

    class Forever(Policy):
        def select(self, obs, step, t):
            if step == 2:
                never.wait()  # blocks until the test ends
            return hold(obs)

    out = {}
    t = threading.Thread(target=lambda: out.setdefault("res", runner(arm, Forever(), **kw).run()), daemon=True)
    t.start()
    t.join(5.0)
    never.set()
    assert not t.is_alive(), "run() blocked behind the policy's inference"
    res = out["res"]
    assert res.reason == reason and res.parked, res
    assert res.duration_s < 0.3 + 1.0
    assert "/api/v1/motion/unload" in arm.commands and arm.lease is None


def test_the_inference_thread_ends_with_the_run_and_a_runner_runs_once(arm):
    policy = sine()
    r = runner(arm, policy, max_steps=3, park=False)
    assert r.run().reason == "max_steps"
    t = policy._inference_thread
    assert t is not None and not t.is_alive()  # joined: the thread no longer holds the policy
    with pytest.raises(RunnerError, match="runs once"):
        r.run()
    assert runner(arm, policy, max_steps=3, park=False).run().reason == "max_steps"  # a new runner may reuse it


def test_a_policy_with_an_abandoned_inference_is_not_reused(arm):
    never = threading.Event()

    class Forever(Policy):
        def select(self, obs, step, t):
            if step == 2:
                never.wait(10)
            return hold(obs)

    policy = Forever()
    try:
        assert runner(arm, policy, max_seconds=10, stall_s=0.3).run().reason == "policy_stall"
        t = policy._inference_thread
        assert t.is_alive()  # still inside select
        with pytest.raises(RunnerError, match="abandoned"):
            runner(arm, policy, max_seconds=0.2).run()
    finally:
        never.set()
    t.join(5)
    assert not t.is_alive()  # the queued sentinel ends it once select returns
    assert runner(arm, policy, max_seconds=0.2, park=False).run().reason == "max_seconds"


@pytest.mark.parametrize("join", [0.5, 1.0, 1.49, float("nan")])
def test_sender_join_must_exceed_the_send_timeout(join):
    with pytest.raises(ValueError, match="sender_join_s"):
        PolicyRunner(None, sine(), sender_join_s=join)  # default send timeout 1 s
    PolicyRunner(None, sine(), sender_join_s=1.5)
    PolicyRunner(None, sine(), send_timeout_s=0.02, sender_join_s=0.05)


# --------------------------------------------------------------------------- observation rate


def test_low_rate_telemetry_does_not_trip_the_default_age_check(arm):
    arm.obs_hz_cap = 5  # armd sends 5 observations per second
    r = runner(arm, sine(), max_seconds=1.0, park=False)
    res = r.run()
    assert res.reason == "max_seconds", res
    assert r.max_obs_age_s >= 3 / 5 - 1e-6


def test_an_explicit_obs_age_still_applies_to_low_rate_telemetry(arm):
    arm.obs_hz_cap = 5
    res = runner(arm, sine(), max_seconds=2.0, park=False, max_obs_age_s=0.05).run()
    assert res.reason == "stale_observation"


# --------------------------------------------------------------------------- P0-T0.2 safety hardening


def _scaffold_strict_onnx(
    tmp_path: Path,
    *,
    name: str = "strict_pol",
    robot: str = "b601dm",
    action_dim: int = 7,
    unit_mode: str = "rad",
    joint_names: list[str] | None = None,
    with_io: bool = False,
    bias: np.ndarray | None = None,
) -> Path:
    from rebot_companion.onnx_policy import build_linear_onnx_bytes, scaffold_onnx_policy

    names = list(joint_names or [f"joint_{i + 1}" for i in range(action_dim)])
    pol_dir = scaffold_onnx_policy(
        tmp_path / name, policy_id=name, action_dim=action_dim, robot=robot, joint_names=names
    )
    p_json = pol_dir / "policy.json"
    data = json.loads(p_json.read_text(encoding="utf-8"))
    data["unit_mode"] = unit_mode
    data["action_space"] = "joint_positions"
    data["inputs"]["state"]["joint_names"] = names
    if with_io:
        data["outputs"]["io"] = {
            "name": "action",
            "channels": [{"name": "vacuum", "kind": "bool"}]
            + [{"name": f"aux_{i}", "kind": "float"} for i in range(action_dim - 1)],
        }
    p_json.write_text(json.dumps(data), encoding="utf-8")
    if bias is not None:
        w = np.eye(action_dim, dtype=np.float32)
        (pol_dir / "model.onnx").write_bytes(
            build_linear_onnx_bytes("observation.state", "action", w, np.asarray(bias, dtype=np.float32))
        )
    return pol_dir


def test_p0_real_and_unknown_follower_hard_blocks_learned_policies_before_lease(arm, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pol_dir = _scaffold_strict_onnx(tmp_path)
    onnx_pol = parse_policy(f"onnx:{pol_dir}")

    # 1. Real follower rejects OnnxPolicy EVEN with operator_present=True (--i-am-at-the-arm)
    monkeypatch.setattr(arm.client, "get_safety_describe", lambda: {"device": {"follower": "rebot-dm"}})
    with pytest.raises(RunnerError, match="P1.*--dry-run"):
        runner(arm, onnx_pol, operator_present=True).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # 2. Unknown follower rejects OnnxPolicy even with operator_present=True
    arm.devplat = False
    with pytest.raises(RunnerError, match="P1.*--dry-run"):
        runner(arm, onnx_pol, operator_present=True).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # 3. LeRobotPolicy (stubbed via name="lerobot:act:x") also blocked on real follower with operator_present=True
    arm.devplat = True
    monkeypatch.setattr(arm.client, "get_safety_describe", lambda: {"device": {"follower": "so-arm101"}})

    class FakeLeRobot(Policy):
        name = "lerobot:act:test"
        fps = 30

        def select(self, obs, step, t):
            return hold(obs)

    with pytest.raises(RunnerError, match="P1.*--dry-run"):
        runner(arm, FakeLeRobot(), operator_present=True).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # 4. Positive whitelist: unrecognized Policy subclass (e.g. name='pick_policy') also blocked on real follower
    class PickPolicy(Policy):
        name = "pick_policy"
        fps = 30

        def select(self, obs, step, t):
            return hold(obs)

    monkeypatch.setattr(arm.client, "get_safety_describe", lambda: {"device": {"follower": "rebot-dm"}})
    with pytest.raises(RunnerError, match="P1.*--dry-run"):
        runner(arm, PickPolicy(), operator_present=True).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # 5. Strict type equality: subclass of SinePolicy / ReplayPolicy is ALSO blocked on real follower
    class EvilSine(SinePolicy):
        def select(self, obs, step, t):
            return hold(obs)

    with pytest.raises(RunnerError, match="P1.*--dry-run"):
        runner(arm, EvilSine(0, 0.05, 1.0), operator_present=True).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []


def test_real_follower_cannot_disable_strict_manifest_validation(arm, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pol_dir = _scaffold_strict_onnx(tmp_path, name="legacy_pol")
    p_json = pol_dir / "policy.json"
    data = json.loads(p_json.read_text(encoding="utf-8"))
    data.pop("unit_mode")
    p_json.write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setattr(arm.client, "get_safety_describe", lambda: {"device": {"follower": "rebot-dm"}})
    orig_req = arm.client.request

    def req_with_profile(method, path, **kwargs):
        res = orig_req(method, path, **kwargs)
        if path == "/api/v1/observation/schema":
            schema_data = res.json()
            schema_data["profile_id"] = "rebot-b601dm"
            res.json = lambda: schema_data  # noqa: E731
        return res

    monkeypatch.setattr(arm.client, "request", req_with_profile)
    onnx_pol = parse_policy(f"onnx:{pol_dir}")
    # strict_manifest=False cannot disable strict checks on real follower (even in dry_run)
    with pytest.raises(RunnerError, match="unit_mode"):
        runner(arm, onnx_pol, strict_manifest=False, dry_run=True).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []


def test_cli_p0_hard_blocks_real_follower_with_i_am_at_the_arm(http_armd, tmp_path, capsys, monkeypatch):
    pytest.importorskip("onnxruntime")
    pol_dir = _scaffold_strict_onnx(tmp_path)
    orig_rest = http_armd.rest

    def real_follower_rest(req):
        if req.url.path == "/api/v1/safety/describe":
            from http_mock import Response

            return Response(200, json={"device": {"follower": "rebot-dm"}})
        return orig_rest(req)

    monkeypatch.setattr(http_armd, "rest", real_follower_rest)
    rc = main(["--armd", http_armd.http_url, "--policy", f"onnx:{pol_dir}", "--i-am-at-the-arm"])
    assert rc == 1
    assert "P1" in capsys.readouterr().err
    assert http_armd.acquires == [] and http_armd.commands == [] and http_armd.servo_log == []


def test_shadow_mode_zero_control_traffic_across_outcomes(arm, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    # Real follower with strict schema matching policy
    monkeypatch.setattr(arm.client, "get_safety_describe", lambda: {"device": {"follower": "rebot-dm"}})
    orig_req = arm.client.request

    def req_with_profile(method, path, **kwargs):
        res = orig_req(method, path, **kwargs)
        if path == "/api/v1/observation/schema":
            data = res.json()
            data["profile_id"] = "rebot-b601dm"
            orig_json = res.json
            res.json = lambda: data  # noqa: E731
            _ = orig_json
        return res

    monkeypatch.setattr(arm.client, "request", req_with_profile)
    pol_dir = _scaffold_strict_onnx(tmp_path, with_io=True)
    log_path = tmp_path / "shadow.jsonl"

    # 1. Normal completion on idle (untorqued) real follower with IO outputs -> 0 lease/torque/servo/IO writes
    assert arm.state == "Idle" and not arm.is_torqued
    onnx_pol = parse_policy(f"onnx:{pol_dir}")
    res = runner(arm, onnx_pol, dry_run=True, max_steps=4, max_seconds=5.0, log_path=log_path).run()
    assert res.reason == "max_steps" and res.ok and res.dry_run is True
    assert res.steps == 4 and res.frames == 0 and res.parked is False
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == [] and arm.sandbox_io_seq == 0
    lines = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 5 and lines[-1]["summary"]["dry_run"] is True and lines[-1]["summary"]["frames"] == 0

    # 2. Timeout (max_seconds) -> 0 control traffic
    res_to = runner(arm, parse_policy(f"onnx:{pol_dir}"), dry_run=True, max_seconds=0.15).run()
    assert res_to.reason == "max_seconds" and res_to.frames == 0
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == [] and arm.sandbox_io_seq == 0

    # 3. Inference exception -> error result, 0 control traffic
    class BoomPolicy(Policy):
        name = "onnx:boom"
        fps = 30

        def select(self, obs, step, t):
            if step == 2:
                raise RuntimeError("inference boom")
            return hold(obs)

    res_err = runner(arm, BoomPolicy(), dry_run=True, max_seconds=5.0).run()
    assert res_err.reason == "error" and "inference boom" in res_err.detail
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == [] and arm.sandbox_io_seq == 0

    # 4. Signal / KeyboardInterrupt -> interrupted result, 0 control traffic
    class InterruptPolicy(Policy):
        name = "onnx:sig"
        fps = 30

        def select(self, obs, step, t):
            if step == 1:
                raise KeyboardInterrupt
            return hold(obs)

    res_int = runner(arm, InterruptPolicy(), dry_run=True, max_seconds=5.0).run()
    assert res_int.reason == "interrupted" and res_int.frames == 0
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == [] and arm.sandbox_io_seq == 0

    # 5. Strict contract failure on real follower in dry-run rejects before WS/lease
    bad_dir = _scaffold_strict_onnx(
        tmp_path,
        name="bad_swap",
        joint_names=["joint_2", "joint_1", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7"],
    )
    with pytest.raises(RunnerError, match="joint_names"):
        runner(arm, parse_policy(f"onnx:{bad_dir}"), dry_run=True).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []


def test_cli_shadow_mode_sigint(http_armd, tmp_path, capfd, monkeypatch):
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signals are delivered to the main thread")

    class SigPolicy(Policy):
        fps = 30

        def select(self, obs, step, t):
            if step == 2:
                os.kill(os.getpid(), signal.SIGINT)
            return hold(obs)

    monkeypatch.setattr(pr, "parse_policy", lambda *a, **k: SigPolicy())
    rc = main(["--armd", http_armd.http_url, "--policy", "x", "--dry-run", "--max-seconds", "5"])
    assert rc == 130
    out = capfd.readouterr()
    assert "stopped: interrupted" in out.out
    assert http_armd.acquires == [] and http_armd.commands == [] and http_armd.servo_log == []


def test_startup_alignment_gate_rejects_large_unclipped_gap_and_denormalizes(arm, tmp_path, monkeypatch):
    # 1. Radian target exceeding max_start_gap_rad (including huge unclipped 10.0 rad) rejected before servo
    class BigJump(Policy):
        fps = 10

        def select(self, obs, step, t):
            out = hold(obs)
            out[0] += 10.0
            return out

    with pytest.raises(RunnerError, match="start alignment gap"):
        runner(arm, BigJump(), max_start_gap_rad=0.5, max_seconds=1.0).run()
    assert arm.servo_log == []

    # 2. so101_norm action is denormalized BEFORE checking max_start_gap_rad
    class NormPolicy(Policy):
        fps = 10
        action_dim = 7
        info = {"unit_mode": "so101_norm", "fps": 10}

        def select(self, obs, step, t):
            # +50 in so101_norm on [-3.14, 3.14] = +1.57 rad > max_start_gap_rad (0.5)
            return np.array([50.0, 0.0, 0.0, 0.0, 0.0, 50.0, 0.0], dtype=np.float64)

    with pytest.raises(RunnerError, match="start alignment gap"):
        runner(arm, NormPolicy(), max_start_gap_rad=0.5, max_seconds=1.0).run()
    assert arm.servo_log == []


def test_quintic_ramp_in_auto_extends_is_monotonic_and_respects_velocity_cap(arm, monkeypatch):
    """Step 0 starts 0.3 rad away; ramp_seconds=0.4s is auto-extended to >= 1.875*0.3/(0.3*2.0)=0.9375s.
    During ramp-in, intermediate frames follow the quintic S-curve and every pair obeys speed_scale * v_max * dt."""
    steps_seen: list[tuple[int, float]] = []
    sent_frames: list[tuple[float, list[float]]] = []
    orig_servo = pr.ArmSession.servo

    def spy_servo(self_sess, positions):
        sent_frames.append((time.monotonic(), list(positions)))
        return orig_servo(self_sess, positions)

    monkeypatch.setattr(pr.ArmSession, "servo", spy_servo)

    class RampThenStep(Policy):
        fps = 10

        def select(self, obs, step, t):
            steps_seen.append((step, t))
            out = np.array(HOME, dtype=np.float64)
            if step == 0:
                out[0] += 0.3
            else:
                out[0] += 0.35
            return out

    r = runner(
        arm,
        RampThenStep(),
        max_start_gap_rad=0.5,
        ramp_seconds=0.4,
        speed_scale=0.3,
        max_steps=3,
        max_seconds=5.0,
        park=False,
    )
    t_start = time.monotonic()
    res = r.run()
    elapsed = time.monotonic() - t_start
    assert res.reason == "max_steps", res
    assert elapsed >= 0.9, f"expected extended ramp >= 0.9375s, got {elapsed:.3f}s"

    assert len(sent_frames) >= 40
    j1 = [pos[0] for _, pos in sent_frames]
    ramp_t0 = r._ramp_t0
    ramp_dur = r._ramp_duration
    assert ramp_dur == pytest.approx(1.875 * 0.3 / (0.3 * 2.0), abs=1e-4)

    def quintic(s: float) -> float:
        s_c = max(0.0, min(1.0, s))
        return HOME[0] + 0.3 * (10.0 * s_c**3 - 15.0 * s_c**4 + 6.0 * s_c**5)

    # Every intermediate frame during ramp matches the quintic curve within 30ms timing tolerance
    tol_s = 0.03
    ramp_frames = [(t, pos[0]) for t, pos in sent_frames if t <= ramp_t0 + ramp_dur - 0.02]
    assert len(ramp_frames) >= 35
    for t_frame, val in ramp_frames:
        lo_q = quintic((t_frame - ramp_t0 - tol_s) / ramp_dur)
        hi_q = quintic((t_frame - ramp_t0 + tol_s) / ramp_dur)
        assert lo_q - 1e-4 <= val <= hi_q + 1e-4, (
            f"frame at {t_frame - ramp_t0:.3f}s val={val:.5f} outside [{lo_q:.5f}, {hi_q:.5f}]"
        )

    # Monotonic during ramp-in
    diffs = [b - a for (_, a), (_, b) in zip(ramp_frames, ramp_frames[1:])]
    assert all(d >= -1e-9 for d in diffs), f"ramp was not monotonic: {ramp_frames}"

    # Adjacent frames obey per-pair speed_scale * max_velocity * min(dt, 3*period)
    v_cap = 0.3 * 2.0
    max_dt_cap = 3.0 / 50.0
    for (t_a, pos_a), (t_b, pos_b) in zip(sent_frames, sent_frames[1:]):
        actual_dt = max(t_b - t_a, 1e-3)
        # Allow +0.004s for jitter between sender's `now` capture and spy_servo's `time.monotonic()`
        dt_bound = min(actual_dt + 0.004, max_dt_cap)
        assert abs(pos_b[0] - pos_a[0]) <= v_cap * dt_bound + 1e-6

    assert j1[-1] == pytest.approx(0.35, abs=0.01)
    assert [s for s, _ in steps_seen] == [0, 1, 2]


def test_speed_scale_ema_alpha_and_parameter_validation(arm):
    for bad_ss in (0.05, 0.0, -0.3, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="speed_scale"):
            PolicyRunner(None, sine(), speed_scale=bad_ss)
    for bad_ema in (0.0, -0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="ema_alpha"):
            PolicyRunner(None, sine(), ema_alpha=bad_ema)
    for bad_gap in (0.0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_start_gap_rad"):
            PolicyRunner(None, sine(), max_start_gap_rad=bad_gap)
    for bad_ramp in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="ramp_seconds"):
            PolicyRunner(None, sine(), ramp_seconds=bad_ramp)

    # EMA alpha=0.5 blends step 1 target halfway between step 0 (0.0) and step 1 raw (0.2) -> 0.1
    logged_actions: list[list[float]] = []

    class StepJump(Policy):
        fps = 10

        def select(self, obs, step, t):
            out = np.array(HOME, dtype=np.float64)
            if step >= 1:
                out[0] = 0.2
            return out

    r = runner(arm, StepJump(), speed_scale=0.5, ema_alpha=0.5, ramp_seconds=0.0, max_steps=2, park=False)
    orig_write = r._write_log_step

    def spy_log(step, t_rel, obs_age, inf, lag, action, pos):
        logged_actions.append([float(x) for x in action])
        orig_write(step, t_rel, obs_age, inf, lag, action, pos)

    r._write_log_step = spy_log
    res = r.run()
    assert res.reason == "max_steps"
    assert logged_actions[0][0] == pytest.approx(0.0, abs=1e-9)
    assert logged_actions[1][0] == pytest.approx(0.1, abs=1e-9)


def test_send_loop_velocity_cap_delayed_dt_gripper_and_disjoint_stop():
    # 1. Velocity cap enforced per step on both arm and gripper, and dt capped at 3*period when delayed
    r = stub_runner(speed_scale=0.2)
    r.max_velocities = [2.0] * 7
    target = np.array(HOME, dtype=np.float64)
    target[0] = 0.3
    target[6] = -0.3  # gripper moves as well
    r._segment = _Segment(np.array(HOME), target, time.monotonic() - 1.0, 0.0)
    r.session = StubSession(r, max_frames=3)

    # Simulate a slow/delayed sender wakeup (0.5s sleep on first servo)
    orig_servo = r.session.servo
    first = True

    def delayed_servo(positions):
        nonlocal first
        if first:
            first = False
            time.sleep(0.12)
        orig_servo(positions)

    r.session.servo = delayed_servo
    r._send_loop()
    assert len(r.session.sent) == 3
    # Max step even after 0.12s delay must be bounded by speed_scale * max_vel * (3 * period)
    max_allowed = 0.2 * 2.0 * (3.0 / r.servo_hz) + 1e-9
    prev = np.array(HOME)
    for frame in r.session.sent:
        assert abs(frame[0] - prev[0]) <= max_allowed
        assert abs(frame[6] - prev[6]) <= max_allowed
        prev = np.array(frame)
    # Gripper never counted under lead_clips_per_joint
    assert r.result.lead_clips_per_joint[6] == 0

    # 2. Disjoint interval between [prev_sent +- max_step] and [measured +- lead] stops immediately
    r2 = stub_runner(speed_scale=0.1)
    r2.max_velocities = [2.0] * 7
    r2.lead = 0.1
    pos = list(HOME)
    pos[0] = 0.5  # measured jumped far from _last_sent (0.0)
    r2.session = StubSession(r2, obs=obs_status(pos), max_frames=5)
    r2._send_loop()
    assert r2.session.sent == []
    assert r2.result.reason == "outside_limits"


def test_ramp_interrupted_and_stale_obs_parks_safely(arm):
    class RampPolicy(Policy):
        fps = 10

        def select(self, obs, step, t):
            out = np.array(HOME, dtype=np.float64)
            out[0] += 0.25
            return out

    # 1. Deadline hits mid-ramp -> parks and releases lease cleanly
    res_dl = runner(arm, RampPolicy(), ramp_seconds=2.0, max_seconds=0.25, park=True).run()
    assert res_dl.reason == "max_seconds"
    assert res_dl.parked and arm.lease is None and not arm.is_torqued

    # 2. Fault mid-ramp -> stops immediately with fault, does not park
    def trigger_later():
        time.sleep(0.15)
        arm.trigger_fault("FollowingError")

    t = threading.Thread(target=trigger_later, daemon=True)
    t.start()
    res_flt = runner(arm, RampPolicy(), ramp_seconds=2.0, max_seconds=5.0).run()
    t.join(timeout=2.0)
    assert res_flt.reason == "fault" and res_flt.detail == "FOLLOWING_ERROR"
    assert not res_flt.parked and arm.lease is None

    # 3. Stale observation in _send_loop stops cleanly
    r_stale = stub_runner()
    r_stale.session = StubSession(r_stale, age=0.5)
    r_stale._send_loop()
    assert r_stale.session.sent == [] and r_stale.result.reason == "stale_observation"


def test_validate_and_convert_action_rejects_multidim_2x7_shape(arm):
    class BadShapePolicy(Policy):
        fps = 10

        def select(self, obs, step, t):
            return np.zeros((2, 7), dtype=np.float64)

    res = runner(arm, BadShapePolicy(), max_seconds=1.0).run()
    assert res.reason == "bad_action"
    assert "(2, 7)" in res.detail
    assert arm.servo_log == []


@pytest.mark.parametrize("trigger", ["estop", "collision_hold"])
@pytest.mark.parametrize("abort_step", [0, 1])
def test_mid_inference_safety_transition_blocks_io_send(arm, trigger, abort_step):
    """If E-stop or collision hold occurs DURING select() on step 0 or step >= 1, no IO update is emitted."""
    if trigger == "collision_hold":
        arm.collision_cfg["enabled"] = True
    sent_io: list[dict[str, object]] = []

    class IoDuringFaultPolicy(Policy):
        fps = 20
        last_io_updates: dict[str, object] = {}

        def select(self, obs, step, t):
            if step == abort_step:
                self.last_io_updates = {"vacuum": True}
                if trigger == "estop":
                    arm.do_estop()
                else:
                    arm.trip_collision(resume_after_s=1.0)
                time.sleep(0.04)  # allow ticker (50 Hz) to broadcast updated safety/collision telemetry
            return hold(obs)

    res = runner(
        arm,
        IoDuringFaultPolicy(),
        servo_hz=10.0,
        ramp_seconds=0.0,
        max_steps=5,
        max_seconds=3.0,
        io_sender=lambda u: sent_io.append(dict(u)),
    ).run()
    assert res.reason == trigger
    assert sent_io == []
    if abort_step == 0:
        assert arm.servo_log == []

    # Direct boundary check: _send_io_update itself refuses to emit if live observation is unsafe
    r_direct = stub_runner()
    sent_direct: list[dict[str, object]] = []
    r_direct.io_sender = lambda u: sent_direct.append(dict(u))
    r_direct._sandbox_io_checked = True
    r_direct._sandbox_io_enabled = True
    r_direct.session = StubSession(r_direct, obs=obs_status(state="EStop"))
    r_direct._send_io_update({"vacuum": True})
    assert sent_direct == []
    assert r_direct.result.reason == "estop"


def test_lease_lost_skips_cleanup_io_reset(arm):
    """After emitting vacuum=True, losing the control lease skips cleanup vacuum=False reset."""
    sent_io: list[dict[str, object]] = []

    class IoPreemptPolicy(Policy):
        fps = 20
        last_io_updates: dict[str, object] = {}

        def select(self, obs, step, t):
            if step == 0:
                self.last_io_updates = {"vacuum": True}
            return hold(obs)

    other = {}

    def preempt():
        other["s"] = ArmSession(arm.client, client_id="cockpit", force=True).open()

    res = run_with(
        arm,
        IoPreemptPolicy(),
        preempt,
        at_step=2,
        ramp_seconds=0.0,
        max_seconds=5.0,
        io_sender=lambda u: sent_io.append(dict(u)),
    )
    other["s"].close()
    assert res.reason == "lease_lost"
    assert sent_io == [{"vacuum": True}]


# --------------------------------------------------------------------------- P1-T1.1 / T1.2 release gate & launcher


def _patch_real_follower_schema(
    arm,
    monkeypatch,
    *,
    follower: str = "rebot-dm",
    profile_id: str | None = "rebot-b601dm",
) -> None:
    monkeypatch.setattr(arm.client, "get_safety_describe", lambda: {"device": {"follower": follower}})
    orig_req = arm.client.request

    def req_with_profile(method, path, **kwargs):
        res = orig_req(method, path, **kwargs)
        if path == "/api/v1/observation/schema":
            data = res.json()
            data["profile_id"] = profile_id
            res.json = lambda: data  # noqa: E731
        return res

    monkeypatch.setattr(arm.client, "request", req_with_profile)


def _patch_http_armd_real_follower_schema(
    http_armd,
    monkeypatch,
    *,
    follower: str = "rebot-dm",
    profile_id: str | None = "rebot-b601dm",
) -> None:
    from http_mock import Response

    orig_rest = http_armd.rest

    def real_follower_rest(req):
        if req.url.path == "/api/v1/safety/describe":
            return Response(200, json={"device": {"follower": follower}})
        res = orig_rest(req)
        if req.url.path == "/api/v1/observation/schema" and res.status == 200:
            data = json.loads(res.body.decode("utf-8"))
            data["profile_id"] = profile_id
            return Response(200, json=data)
        return res

    monkeypatch.setattr(http_armd, "rest", real_follower_rest)


def _write_gate_file(
    path: Path,
    pol_dir: Path,
    *,
    tier: str = "supervised_first_run",
    profile_id: str = "b601dm",
    scene_id: str = "pcb_inspection",
    tool_id: str = "suction",
    calibration_digest: str | None = None,
    fps: int = 30,
    max_speed_scale: float = 0.3,
    seeds_total: int = 10,
    seeds_passed: int = 10,
    min_success_rate: float = 0.9,
    collisions: int = 0,
    keepout_violations: int = 0,
    calibration_verified: bool = True,
    power_cut_witnessed: bool = True,
    shadow_run_passed: bool = True,
    shadow_evidence_sha256: str | None = None,
    supervised_real_run_record: dict[str, object] | None = None,
) -> Path:
    from rebot_companion.release_gate import (
        EMPTY_CALIBRATION_DIGEST,
        RELEASE_GATE_SCHEMA_VERSION,
        compute_policy_digest,
    )

    pre: dict[str, object] = {
        "calibration_verified": calibration_verified,
        "power_cut_witnessed": power_cut_witnessed,
        "shadow_run_passed": shadow_run_passed,
    }
    if shadow_evidence_sha256 is not None:
        pre["shadow_evidence_sha256"] = shadow_evidence_sha256

    payload: dict[str, object] = {
        "schema_version": RELEASE_GATE_SCHEMA_VERSION,
        "authorization_tier": tier,
        "policy_sha256": compute_policy_digest(pol_dir),
        "scene_id": scene_id,
        "tool_id": tool_id,
        "profile_id": profile_id,
        "calibration_digest": calibration_digest if calibration_digest is not None else EMPTY_CALIBRATION_DIGEST,
        "runner_config": {
            "fps": fps,
            "max_speed_scale": max_speed_scale,
            "unit_mode": "rad",
            "action_space": "joint_positions",
        },
        "sim_eval": {
            "seeds_total": seeds_total,
            "seeds_passed": seeds_passed,
            "min_success_rate": min_success_rate,
            "collisions": collisions,
            "keepout_violations": keepout_violations,
        },
        "prerequisites": pre,
    }
    if supervised_real_run_record is not None:
        payload["supervised_real_run_record"] = supervised_real_run_record
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_p1_supervised_first_run_release_gate_allows_live_onnx_and_blocks_tampering(arm, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    from rebot_companion.onnx_policy import build_linear_onnx_bytes

    pol_dir = _scaffold_strict_onnx(
        tmp_path,
        name="live_pol",
        bias=np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    _patch_real_follower_schema(arm, monkeypatch, follower="rebot-dm", profile_id="rebot-b601dm")
    gate_path = _write_gate_file(tmp_path / "gate.json", pol_dir, tier="supervised_first_run", profile_id="b601dm")

    # 1. Valid supervised_first_run gate + speed_scale <= 0.3 + --i-am-at-the-arm + scene/tool enters Live lifecycle
    res = runner(
        arm,
        parse_policy(f"onnx:{pol_dir}"),
        operator_present=True,
        release_gate=gate_path,
        scene_id="pcb_inspection",
        tool_id="suction",
        speed_scale=0.3,
        ramp_seconds=0.1,
        max_steps=3,
        max_seconds=3.0,
    ).run()
    assert res.reason == "max_steps" and res.ok
    assert res.frames > 0 and res.parked
    assert arm.acquires != [] and arm.servo_log != []

    # 1b. TOCTOU protection: load OnnxPolicy BEFORE tampering disk model.onnx;
    #     session runs verified in-memory bytes (does NOT jump to tampered 10.0 rad), and policy_sha256 stays locked.
    arm.acquires.clear()
    arm.commands.clear()
    arm.servo_log.clear()
    arm.positions = list(HOME)
    model_path = pol_dir / "model.onnx"
    orig_model = model_path.read_bytes()
    locked_pol = parse_policy(f"onnx:{pol_dir}")
    evil_bytes = build_linear_onnx_bytes(
        "observation.state",
        "action",
        np.eye(7, dtype=np.float32),
        np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    model_path.write_bytes(evil_bytes)
    res_toctou = runner(
        arm,
        locked_pol,
        operator_present=True,
        release_gate=gate_path,
        scene_id="pcb_inspection",
        tool_id="suction",
        speed_scale=0.3,
        ramp_seconds=0.1,
        max_steps=2,
        max_seconds=3.0,
    ).run()
    assert res_toctou.reason == "max_steps" and res_toctou.ok
    assert all(abs(t[0] - HOME[0]) < 0.2 for _, t, _ in arm.servo_log)

    # Reset spy logs before negative checks
    arm.acquires.clear()
    arm.commands.clear()
    arm.servo_log.clear()

    # 2. Reloading after model.onnx tamper -> rejected BEFORE lease
    with pytest.raises(RunnerError, match="SHA-256 mismatch"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=gate_path,
            scene_id="pcb_inspection",
            tool_id="suction",
            speed_scale=0.3,
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []
    model_path.write_bytes(orig_model)

    # 3. Missing/mismatched scene_id, tool_id, calibration_digest -> rejected BEFORE lease
    # Note: fake_armd /api/v1/sandbox/state reports active_scene="default", active_tool="default"
    with pytest.raises(RunnerError, match="scene_id"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=gate_path,
            tool_id="suction",
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    with pytest.raises(RunnerError, match="tool_id"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=gate_path,
            scene_id="pcb_inspection",
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    with pytest.raises(RunnerError, match="EMPTY_CALIBRATION_DIGEST|calibration_digest"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=gate_path,
            scene_id="pcb_inspection",
            tool_id="suction",
            calibration_digest="tampered-calib-digest",
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # Forging an arbitrary --calibration-digest without --lerobot-calib must be rejected even if gate binds that string
    forged_digest = "b" * 64
    forged_gate = _write_gate_file(
        tmp_path / "forged_calib_gate.json",
        pol_dir,
        calibration_digest=forged_digest,
    )
    with pytest.raises(RunnerError, match="EMPTY_CALIBRATION_DIGEST"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=forged_gate,
            scene_id="pcb_inspection",
            tool_id="suction",
            calibration_digest=forged_digest,
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # 4. Wrong profile_id / collisions > 0 / seeds_total < 10 / missing power_cut_witnessed / speed_scale=0.5
    bad_profile_gate = _write_gate_file(tmp_path / "bad_prof.json", pol_dir, profile_id="so-arm101")
    with pytest.raises(RunnerError, match="profile_id"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=bad_profile_gate,
            scene_id="pcb_inspection",
            tool_id="suction",
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    bad_col_gate = _write_gate_file(tmp_path / "bad_col.json", pol_dir, collisions=1)
    with pytest.raises(RunnerError, match="collisions"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=bad_col_gate,
            scene_id="pcb_inspection",
            tool_id="suction",
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    bad_seeds_gate = _write_gate_file(tmp_path / "bad_seeds.json", pol_dir, seeds_total=9, seeds_passed=9)
    with pytest.raises(RunnerError, match="seeds_total"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=bad_seeds_gate,
            scene_id="pcb_inspection",
            tool_id="suction",
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    bad_pwr_gate = _write_gate_file(tmp_path / "bad_pwr.json", pol_dir, power_cut_witnessed=False)
    with pytest.raises(RunnerError, match="power_cut_witnessed"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=bad_pwr_gate,
            scene_id="pcb_inspection",
            tool_id="suction",
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    with pytest.raises(RunnerError, match="0.3"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=gate_path,
            scene_id="pcb_inspection",
            tool_id="suction",
            speed_scale=0.5,
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # 5. With --release-gate, missing --i-am-at-the-arm is still rejected before lease
    with pytest.raises(RunnerError, match="i-am-at-the-arm"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=False,
            release_gate=gate_path,
            scene_id="pcb_inspection",
            tool_id="suction",
            speed_scale=0.3,
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []


def test_p1_external_onnx_tensor_data_rejected_by_onnx_policy(tmp_path: Path):
    from rebot_companion.onnx_policy import _encode_int, _encode_message, _encode_string, _make_node, _make_value_info

    pol_dir = _scaffold_strict_onnx(tmp_path, name="ext_onnx_pol")
    kv = _encode_string(1, "location") + _encode_string(2, "weights.bin")
    t_proto = _encode_int(1, 7) + _encode_int(1, 7) + _encode_int(2, 1) + _encode_string(8, "W")
    t_proto += _encode_message(13, kv) + _encode_int(14, 1)
    node = _make_node("MatMul", ["observation.state", "W"], ["action"], "mm")
    graph = (
        _encode_message(1, node)
        + _encode_string(2, "g")
        + _encode_message(5, t_proto)
        + _encode_message(11, _make_value_info("observation.state", 1, [1, 7]))
        + _encode_message(12, _make_value_info("action", 1, [1, 7]))
    )
    model_bytes = (
        _encode_int(1, 8)
        + _encode_string(2, "test")
        + _encode_message(7, graph)
        + _encode_message(8, _encode_string(1, "") + _encode_int(2, 13))
    )
    (pol_dir / "model.onnx").write_bytes(model_bytes)
    with pytest.raises(RunnerError, match="EXTERNAL|external"):
        parse_policy(f"onnx:{pol_dir}")


def test_p1_lerobot_calib_digest_bound_to_release_gate(arm, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    from rebot_companion.release_gate import compute_calibration_digest

    # Configure 6-DOF SO-ARM101 schema
    jn6 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    pol_dir = _scaffold_strict_onnx(
        tmp_path,
        name="so101_pol",
        robot="so-arm101",
        action_dim=6,
        unit_mode="rad",
        joint_names=jn6,
        bias=np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )

    calib_path = tmp_path / "so101_calib.json"
    calib_data = {
        name: {"id": idx + 1, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095}
        for idx, name in enumerate(jn6)
    }
    calib_path.write_text(json.dumps(calib_data), encoding="utf-8")
    calib_sha = compute_calibration_digest(calib_path)

    monkeypatch.setattr(arm.client, "get_safety_describe", lambda: {"device": {"follower": "so-arm101"}})
    orig_req = arm.client.request

    def req_so101(method, path, **kwargs):
        res = orig_req(method, path, **kwargs)
        if path == "/api/v1/observation/schema":
            data = res.json()
            data["dof"] = 6
            data["arm_dof"] = 5
            data["gripper_joint"] = 5
            data["profile_id"] = "so-arm101"
            data["joint_names"] = jn6
            data["limits"] = data["limits"][:6]
            res.json = lambda: data  # noqa: E731
        return res

    monkeypatch.setattr(arm.client, "request", req_so101)
    gate_path = _write_gate_file(
        tmp_path / "so101_gate.json",
        pol_dir,
        profile_id="so-arm101",
        calibration_digest=calib_sha,
    )

    # Without --lerobot-calib -> EMPTY_CALIBRATION_DIGEST != calib_sha -> rejected before lease
    with pytest.raises(RunnerError, match="EMPTY_CALIBRATION_DIGEST|calibration_digest"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=gate_path,
            scene_id="pcb_inspection",
            tool_id="suction",
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # With tampered calib file -> digest mismatch -> rejected before lease
    tampered_calib = tmp_path / "tampered_calib.json"
    tampered_calib.write_text(json.dumps({**calib_data, "note": "modified"}), encoding="utf-8")
    with pytest.raises(RunnerError, match="EMPTY_CALIBRATION_DIGEST|calibration_digest"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=gate_path,
            scene_id="pcb_inspection",
            tool_id="suction",
            lerobot_calib=tampered_calib,
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # Explicit --calibration-digest conflicting with --lerobot-calib -> rejected before lease
    with pytest.raises(RunnerError, match="does not match --lerobot-calib"):
        runner(
            arm,
            parse_policy(f"onnx:{pol_dir}"),
            operator_present=True,
            release_gate=gate_path,
            scene_id="pcb_inspection",
            tool_id="suction",
            lerobot_calib=calib_path,
            calibration_digest="a" * 64,
        ).run()
    assert arm.acquires == [] and arm.commands == [] and arm.servo_log == []

    # Single-read TOCTOU guarantee for --lerobot-calib:
    # Intercept units.load_lerobot_norm_bounds after PolicyRunner reads bytes and mutate calib_path on disk;
    # the runner must still compute calibration_digest from the same byte snapshot it parsed.
    orig_loader = pr.units.load_lerobot_norm_bounds
    parsed_seen: list[str] = []

    def spy_loader(path, schema=None):
        parsed_seen.append(Path(path).read_text(encoding="utf-8"))
        # Mutate the original calib_path on disk AFTER bytes were read
        calib_path.write_text(json.dumps({**calib_data, "tampered_late": True}), encoding="utf-8")
        return orig_loader(path, schema=schema)

    monkeypatch.setattr(pr.units, "load_lerobot_norm_bounds", spy_loader)
    r_calib = runner(
        arm,
        parse_policy(f"onnx:{pol_dir}"),
        operator_present=True,
        release_gate=gate_path,
        scene_id="pcb_inspection",
        tool_id="suction",
        lerobot_calib=calib_path,
    )
    r_calib._read_arm()
    assert r_calib._lerobot_calib_digest == calib_sha
    assert len(parsed_seen) == 1
    assert "tampered_late" not in parsed_seen[0]


def test_p1_production_release_gate_requires_real_run_record_and_cli_works(http_armd, tmp_path, capsys, monkeypatch):
    pytest.importorskip("onnxruntime")
    import hashlib

    from rebot_companion.release_gate import SHADOW_EVIDENCE_SCHEMA_VERSION, compute_policy_digest

    pol_dir = _scaffold_strict_onnx(
        tmp_path,
        name="prod_pol",
        bias=np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    pol_sha = compute_policy_digest(pol_dir)
    _patch_http_armd_real_follower_schema(http_armd, monkeypatch, follower="rebot-dm", profile_id="rebot-b601dm")

    # 1. production_release without supervised_real_run_record is rejected before lease
    bad_prod = _write_gate_file(
        tmp_path / "bad_prod.json",
        pol_dir,
        tier="production_release",
        max_speed_scale=0.5,
        supervised_real_run_record=None,
    )
    rc_bad = main(
        [
            "--armd",
            http_armd.http_url,
            "--policy",
            f"onnx:{pol_dir}",
            "--release-gate",
            str(bad_prod),
            "--scene",
            "pcb_inspection",
            "--tool",
            "suction",
            "--speed-scale",
            "0.5",
            "--i-am-at-the-arm",
        ]
    )
    assert rc_bad == 1
    assert "supervised_real_run_record" in capsys.readouterr().err
    assert http_armd.acquires == [] and http_armd.commands == [] and http_armd.servo_log == []

    # 2. Gate declaring shadow_evidence_sha256 rejects missing or mismatched --shadow-evidence before lease
    ev_path = tmp_path / "shadow_ev.json"
    ev_bytes = json.dumps(
        {
            "schema_version": SHADOW_EVIDENCE_SCHEMA_VERSION,
            "run_id": "shadow-1",
            "policy": "onnx:prod_pol",
            "policy_sha256": pol_sha,
            "profile_id": "rebot-b601dm",
            "fps": 30,
            "steps": 4,
            "frames": 0,
            "violations": [],
            "shadow_run_passed": True,
            "dry_run": True,
        }
    ).encode("utf-8")
    ev_path.write_bytes(ev_bytes)
    ev_sha = hashlib.sha256(ev_bytes).hexdigest()

    good_prod = _write_gate_file(
        tmp_path / "good_prod.json",
        pol_dir,
        tier="production_release",
        max_speed_scale=0.5,
        shadow_evidence_sha256=ev_sha,
        supervised_real_run_record={
            "run_id": "sup-1",
            "operator": "qa",
            "passed": True,
            "policy_sha256": pol_sha,
        },
    )

    rc_no_ev = main(
        [
            "--armd",
            http_armd.http_url,
            "--policy",
            f"onnx:{pol_dir}",
            "--release-gate",
            str(good_prod),
            "--scene",
            "pcb_inspection",
            "--tool",
            "suction",
            "--speed-scale",
            "0.5",
            "--i-am-at-the-arm",
        ]
    )
    assert rc_no_ev == 1
    assert "shadow-evidence" in capsys.readouterr().err
    assert http_armd.acquires == [] and http_armd.commands == [] and http_armd.servo_log == []

    bad_ev_path = tmp_path / "bad_ev.json"
    bad_ev_path.write_bytes(ev_bytes + b" ")
    rc_bad_ev = main(
        [
            "--armd",
            http_armd.http_url,
            "--policy",
            f"onnx:{pol_dir}",
            "--release-gate",
            str(good_prod),
            "--shadow-evidence",
            str(bad_ev_path),
            "--scene",
            "pcb_inspection",
            "--tool",
            "suction",
            "--speed-scale",
            "0.5",
            "--i-am-at-the-arm",
        ]
    )
    assert rc_bad_ev == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert http_armd.acquires == [] and http_armd.commands == [] and http_armd.servo_log == []

    # 3. Valid production_release + matching --shadow-evidence passes via CLI at speed_scale=0.5
    rc_ok = main(
        [
            "--armd",
            http_armd.http_url,
            "--policy",
            f"onnx:{pol_dir}",
            "--release-gate",
            str(good_prod),
            "--shadow-evidence",
            str(ev_path),
            "--scene",
            "pcb_inspection",
            "--tool",
            "suction",
            "--speed-scale",
            "0.5",
            "--ramp-seconds",
            "0.1",
            "--max-steps",
            "3",
            "--max-seconds",
            "3.0",
            "--i-am-at-the-arm",
        ]
    )
    assert rc_ok == 0
    assert "stopped: max_steps" in capsys.readouterr().out
    assert http_armd.acquires != [] and http_armd.servo_log != []


def test_p1_cli_dry_run_writes_shadow_evidence_with_zero_lease_and_servo(http_armd, tmp_path, capsys, monkeypatch):
    pytest.importorskip("onnxruntime")
    from rebot_companion.release_gate import SHADOW_EVIDENCE_SCHEMA_VERSION, compute_policy_digest

    pol_dir = _scaffold_strict_onnx(tmp_path, name="shadow_pol")
    _patch_http_armd_real_follower_schema(http_armd, monkeypatch, follower="rebot-dm", profile_id="rebot-b601dm")
    ev_path = tmp_path / "evidence" / "shadow.json"

    # 1. --write-shadow-evidence without --dry-run is rejected before lease
    rc_live = main(
        [
            "--armd",
            http_armd.http_url,
            "--policy",
            f"onnx:{pol_dir}",
            "--write-shadow-evidence",
            str(ev_path),
        ]
    )
    assert rc_live == 1
    assert "--dry-run" in capsys.readouterr().err
    assert not ev_path.exists()
    assert http_armd.acquires == [] and http_armd.commands == [] and http_armd.servo_log == []

    # 2. --dry-run --write-shadow-evidence writes complete receipt with unique run_id and 0 lease / 0 servo
    rc_shadow = main(
        [
            "--armd",
            http_armd.http_url,
            "--policy",
            f"onnx:{pol_dir}",
            "--dry-run",
            "--max-steps",
            "4",
            "--max-seconds",
            "5.0",
            "--write-shadow-evidence",
            str(ev_path),
        ]
    )
    assert rc_shadow == 0
    assert http_armd.acquires == [] and http_armd.commands == [] and http_armd.servo_log == []
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    assert ev["schema_version"] == SHADOW_EVIDENCE_SCHEMA_VERSION
    assert isinstance(ev["run_id"], str) and len(ev["run_id"]) >= 16
    assert ev["policy_sha256"] == compute_policy_digest(pol_dir)
    assert ev["profile_id"] == "rebot-b601dm"
    assert ev["steps"] == 4
    assert ev["frames"] == 0
    assert ev["violations"] == []
    assert ev["shadow_run_passed"] is True

    # 3. Preflight/schema failure overwrites a stale passing receipt at the SAME path with shadow_run_passed=False
    bad_swap_dir = _scaffold_strict_onnx(
        tmp_path,
        name="bad_swap_shadow",
        joint_names=["joint_2", "joint_1", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7"],
    )
    with pytest.raises(RunnerError, match="joint_names"):
        runner(
            http_armd,
            parse_policy(f"onnx:{bad_swap_dir}"),
            dry_run=True,
            write_shadow_evidence=ev_path,
        ).run()
    assert http_armd.acquires == [] and http_armd.commands == [] and http_armd.servo_log == []
    overwritten = json.loads(ev_path.read_text(encoding="utf-8"))
    assert overwritten["run_id"] != ev["run_id"]
    assert overwritten["shadow_run_passed"] is False
    assert overwritten["steps"] == 0
    assert len(overwritten["violations"]) >= 1

    # 4. Atomic publish failure (os.replace raises OSError) does NOT corrupt/truncate existing file
    prev_bytes = ev_path.read_bytes()

    def boom_replace(src, dst):
        raise OSError("simulated disk full")

    monkeypatch.setattr(os, "replace", boom_replace)
    with pytest.raises(OSError, match="simulated disk full"):
        runner(
            http_armd,
            parse_policy(f"onnx:{pol_dir}"),
            dry_run=True,
            max_steps=2,
            max_seconds=2.0,
            write_shadow_evidence=ev_path,
        ).run()
    assert ev_path.read_bytes() == prev_bytes
    # No stray .tmp files left behind
    assert [p.name for p in ev_path.parent.iterdir()] == [ev_path.name]

    # 5. CLI failure BEFORE _run_shadow() (e.g. missing policy dir or missing --camera) under
    #    --dry-run --write-shadow-evidence STILL atomically overwrites stale receipt with shadow_run_passed=False
    monkeypatch.undo()
    # First write a fresh passing receipt
    assert (
        main(
            [
                "--armd",
                http_armd.http_url,
                "--policy",
                f"onnx:{pol_dir}",
                "--dry-run",
                "--max-steps",
                "2",
                "--max-seconds",
                "2.0",
                "--write-shadow-evidence",
                str(ev_path),
            ]
        )
        == 0
    )
    passing_ev = json.loads(ev_path.read_text(encoding="utf-8"))
    assert passing_ev["shadow_run_passed"] is True

    # Now fail during parse_policy (before PolicyRunner / _run_shadow is reached)
    rc_early_fail = main(
        [
            "--armd",
            http_armd.http_url,
            "--policy",
            f"onnx:{tmp_path / 'does_not_exist'}",
            "--dry-run",
            "--write-shadow-evidence",
            str(ev_path),
        ]
    )
    assert rc_early_fail == 1
    early_ev = json.loads(ev_path.read_text(encoding="utf-8"))
    assert early_ev["run_id"] != passing_ev["run_id"]
    assert early_ev["shadow_run_passed"] is False
    assert early_ev["steps"] == 0
    assert early_ev["dry_run"] is True
    assert len(early_ev["violations"]) >= 1


def test_t12_deploy_profile_policy_enabled_single_host_launch_spec(tmp_path: Path):
    import ast
    import shutil

    from rebot_companion.deploy_profile import (
        DEPLOY_PROFILE_FORMAT,
        DeployProfile,
        render_main_py,
        render_policy_launch_spec,
        validate_deploy_profile,
    )

    prof = DeployProfile(
        format=DEPLOY_PROFILE_FORMAT,
        robot="b601dm",
        scene_id="level5_pcb_policy",
        tool_id="suction",
        poses={"scan": [0.0] * 7, "home": [0.0] * 7},
        keepout_boxes=[],
        motion={"speed_scale": 0.6, "linear_speed_mps": 0.04},
        safety={},
        program={"cycles": 3, "policy_enabled": True},
    )

    code = render_main_py(prof)
    tree = ast.parse(code, filename="main.py", mode="exec", feature_version=(3, 8))
    assert not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Arm"
        for node in ast.walk(tree)
    )
    assert "Arm(" not in code
    assert "with Arm" not in code
    assert "arm.detect" not in code
    assert "import subprocess" not in code
    assert not any(
        isinstance(node, ast.Import) and any(alias.name == "subprocess" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert "rebot-policy" in code
    assert "single_host_rebot_policy" in code

    # 1. Injection guard at rendering boundary (newline / triple-quote / shell metacharacters)
    evil_prof = DeployProfile(
        format=DEPLOY_PROFILE_FORMAT,
        robot="b601dm",
        scene_id='x\n"""\nimport os; os.system("pwn")\n"""',
        tool_id="suction",
        poses={"home": [0.0] * 7},
        keepout_boxes=[],
        program={"policy_enabled": True},
    )
    with pytest.raises(ValueError, match="scene_id"):
        render_main_py(evil_prof)
    with pytest.raises(ValueError, match="scene_id"):
        render_policy_launch_spec(evil_prof, tmp_path / "p", tmp_path / "g.json")

    # 2. policy_enabled=False must be rejected by render_policy_launch_spec
    disabled_prof = DeployProfile(
        format=DEPLOY_PROFILE_FORMAT,
        robot="b601dm",
        scene_id="level5_pcb_policy",
        tool_id="suction",
        poses={"home": [0.0] * 7},
        keepout_boxes=[],
        program={"policy_enabled": False},
    )
    with pytest.raises(ValueError, match="policy_enabled"):
        render_policy_launch_spec(disabled_prof, tmp_path / "p", tmp_path / "g.json")

    # String "false" for policy_enabled must be rejected instead of bool("false") == True
    with pytest.raises(ValueError, match="policy_enabled"):
        validate_deploy_profile(
            {
                "format": DEPLOY_PROFILE_FORMAT,
                "robot": "b601dm",
                "scene_id": "level5_pcb_policy",
                "tool_id": "suction",
                "poses": {"home": [0.0] * 7},
                "program": {"policy_enabled": "false"},
            }
        )
    str_false_prof = DeployProfile(
        format=DEPLOY_PROFILE_FORMAT,
        robot="b601dm",
        scene_id="level5_pcb_policy",
        tool_id="suction",
        poses={"home": [0.0] * 7},
        keepout_boxes=[],
        program={"policy_enabled": "false"},
    )
    with pytest.raises(ValueError, match="policy_enabled"):
        render_policy_launch_spec(str_false_prof, tmp_path / "p", tmp_path / "g.json")
    with pytest.raises(ValueError, match="policy_enabled"):
        render_main_py(str_false_prof)

    pol_dir = tmp_path / "my_policy"
    gate_path = tmp_path / "gate.json"
    spec = render_policy_launch_spec(prof, pol_dir, gate_path)
    assert spec["python_requires"] == ">=3.10"
    assert spec["lease_ownership"] == "single_host_rebot_policy"
    assert spec["speed_scale"] == pytest.approx(0.3)
    assert "--speed-scale" in spec["argv"]
    assert "0.3" in spec["argv"]
    assert "--release-gate" in spec["argv"]
    assert str(gate_path) in spec["argv"]
    assert "--scene" in spec["argv"] and "level5_pcb_policy" in spec["argv"]
    assert "--tool" in spec["argv"] and "suction" in spec["argv"]
    assert "--i-am-at-the-arm" not in spec["argv"]
    assert f"onnx:{pol_dir}" in spec["command"]
    assert "--release-gate" in spec["script"]
    assert "rebot-policy" in spec["script"]

    # Live launch without release_gate_path fails closed
    with pytest.raises(ValueError, match="release_gate_path"):
        render_policy_launch_spec(prof, pol_dir, None)

    # 3. Generated bash launcher rejects locked-flag overrides and allows whitelisted flags only
    if shutil.which("bash"):
        script_path = tmp_path / "launch.sh"
        script_path.write_text(spec["script"], encoding="utf-8")
        script_path.chmod(0o755)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        stub_uv = bin_dir / "uv"
        args_log = tmp_path / "uv_args.txt"
        stub_uv.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "{args_log}"\n', encoding="utf-8")
        stub_uv.chmod(0o755)
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}

        # Disallowed override flags must exit 2 before invoking uv
        for bad_args in (
            ["--speed-scale", "1.0"],
            ["--policy", "evil"],
            ["--release-gate", "/tmp/evil.json"],
            ["--armd", "http://evil:8765"],
            ["--i-am-at-the-arm", "--i-am-at-the-arm"],
            ["--shadow-evidence"],
            ["--shadow-evidence", "--speed-scale"],
        ):
            proc = subprocess.run(["bash", str(script_path), *bad_args], capture_output=True, text=True, env=env)
            assert proc.returncode == 2, f"expected exit 2 for {bad_args}, got {proc.returncode}: {proc.stderr}"
            assert not args_log.exists()

        # Allowed whitelist flags pass cleanly to uv
        proc_ok = subprocess.run(
            ["bash", str(script_path), "--i-am-at-the-arm", "--shadow-evidence", str(tmp_path / "ev.json")],
            capture_output=True,
            text=True,
            env=env,
        )
        assert proc_ok.returncode == 0, proc_ok.stderr
        recorded = args_log.read_text(encoding="utf-8").splitlines()
        assert "--i-am-at-the-arm" in recorded
        assert "--shadow-evidence" in recorded


def test_lease_client_id(arm):
    runner(arm, SinePolicy(0, 0.05, 1.0), max_seconds=0.2).run()
    assert arm.acquires[-1][0] == f"rebot-policy-{os.getpid()}"
    runner(arm, SinePolicy(0, 0.05, 1.0), max_seconds=0.2, client_id="my-policy").run()
    assert arm.acquires[-1][0] == "my-policy"


# --------------------------------------------------------------------------- inference worker wake-up


class _GatedWake(threading.Event):
    """The worker's wake event; its first ``set()`` blocks until ``gate`` is set. This forces the order
    "result ready (``_done``), caller returned, then the worker sets wake" deterministically."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.held = threading.Event()  # the worker is inside the gated set()
        self._first = True

    def set(self):
        if self._first:
            self._first = False
            self.held.set()
            assert self.gate.wait(10), "test did not open the gate"
        super().set()


def test_a_wake_left_by_a_finished_call_does_not_end_the_next_call():
    wake = _GatedWake()
    go, polls = threading.Event(), []

    def poll():  # called once per wait cycle of call_fn; releases the second call on its 2nd cycle
        polls.append(1)
        if len(polls) == 2:
            go.set()
        return False

    worker = _InferenceWorker(sine(), wake, cancel_poll=poll)
    try:
        # 1st call: the caller sees the result (polling) while the worker is held before wake.set()
        assert worker.call_fn(lambda: "first", (), {}, 5.0) == (True, "first")
        assert wake.held.wait(5)
        wake.gate.set()
        assert wake.wait(5)  # the late wake-up from the finished call is now pending
        polls.clear()
        # 2nd call blocks until poll() releases it; the pending wake-up is not a stop
        assert worker.call_fn(lambda: go.wait(5) and "second", (), {}, 5.0) == (True, "second")
    finally:
        go.set()
        worker.close(5)


def test_a_stop_before_the_call_ends_it():
    stop, wake, never = threading.Event(), threading.Event(), threading.Event()
    stop.set()
    wake.set()  # request_stop sets the stop, then wakes
    worker = _InferenceWorker(sine(), wake, cancel_poll=lambda: False, stop_requested=stop.is_set)
    try:
        assert worker.call_fn(never.wait, (5,), {}, 5.0) == (False, None)
    finally:
        never.set()
        worker.close(5)


def test_a_stop_during_the_call_ends_it():
    stop, wake, never = threading.Event(), threading.Event(), threading.Event()

    def blocked():
        stop.set()  # request_stop while the call runs
        wake.set()
        return never.wait(5)

    worker = _InferenceWorker(sine(), wake, stop_requested=stop.is_set)  # no cancel_poll: waits on wake only
    try:
        assert worker.call_fn(blocked, (), {}, 5.0) == (False, None)
    finally:
        never.set()
        worker.close(5)
