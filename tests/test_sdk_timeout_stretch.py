"""Unit tests for SDK motion timeout stretching from armd's expected_duration_s."""

from __future__ import annotations

import math
import threading
import time

import pytest

from rebot._timeouts import ack_expected_duration, motion_timeout_for
from rebot.arm import GUARD_BUSY_MARGIN_S, Arm
from rebot.client import ArmSession, ArmStatus, MotionTimeout


def test_motion_timeout_for_uses_max_of_requested_and_ack():
    assert motion_timeout_for(1.53, None, {"expected_duration_s": 9.5}) == pytest.approx(2.0 * 9.5 + 5.0)
    assert motion_timeout_for(12.0, None, {"expected_duration_s": 4.0}) == pytest.approx(2.0 * 12.0 + 5.0)
    assert motion_timeout_for(1.53, None, {}) == pytest.approx(2.0 * 1.53 + 5.0)
    assert motion_timeout_for(None, None, {}) == 30.0
    assert motion_timeout_for(None, None, {"expected_duration_s": 12.0}) == pytest.approx(2.0 * 12.0 + 5.0)
    assert motion_timeout_for(1.53, 3.5, {"expected_duration_s": 9.5}) == 3.5


@pytest.mark.parametrize("bad", [None, True, False, "9.5", 0, -1.0, math.nan, math.inf])
def test_ack_expected_duration_ignores_invalid_values(bad):
    assert ack_expected_duration({"expected_duration_s": bad}) is None


def _make_fake_session(ack: dict, target: list[float], arrive_at_s: float, monkeypatch) -> tuple[ArmSession, list[str]]:
    clock = [0.0]
    stopped: list[str] = []
    cond = threading.Condition()

    s = ArmSession.__new__(ArmSession)
    s._state = cond
    s._frames = 0
    s._schema = None
    s._closed_reason = None
    s._lease_lost = None
    s._gripper_joint = None
    s._obs = ArmStatus.from_dict(
        {
            "positions": [0.0] * len(target),
            "safety_state": "Moving",
            "is_torqued": True,
            "epoch_id": 1,
        }
    )

    def fake_command(path: str, body: dict | None = None) -> dict:
        return dict(ack)

    def fake_stop() -> dict:
        stopped.append("stop")
        return {"type": "command_ack"}

    def fake_wait(timeout: float | None = None) -> bool:
        clock[0] += 1.0
        s._frames += 1
        if clock[0] >= arrive_at_s:
            s._obs = ArmStatus.from_dict(
                {
                    "positions": list(target),
                    "safety_state": "Armed",
                    "is_torqued": True,
                    "epoch_id": 1,
                }
            )
            s._frames += 2
        return True

    s.command = fake_command  # type: ignore[method-assign]
    s.stop = fake_stop  # type: ignore[method-assign]
    s._check_lease = lambda: None  # type: ignore[method-assign]
    monkeypatch.setattr(cond, "wait", fake_wait)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    return s, stopped


def test_move_to_stretches_timeout_from_ack_expected_duration(monkeypatch):
    target = [0.0, 0.0, 0.0, 2.3, 0.0, 0.0, 0.0]
    # Requested 1.53 s (old timeout 8.06 s), armd plans 9.5 s, motion finishes at 10.0 s (< 2*9.5+5 = 24.0 s).
    s, stopped = _make_fake_session(
        {"type": "command_ack", "expected_duration_s": 9.5}, target, arrive_at_s=10.0, monkeypatch=monkeypatch
    )
    obs = s.move_to(target, duration=1.53)
    assert obs is not None and obs.safety_state == "Armed"
    assert stopped == []


def test_move_to_without_ack_expected_duration_keeps_old_timeout(monkeypatch):
    target = [0.0, 0.0, 0.0, 2.3, 0.0, 0.0, 0.0]
    s, stopped = _make_fake_session({"type": "command_ack"}, target, arrive_at_s=10.0, monkeypatch=monkeypatch)
    with pytest.raises(MotionTimeout, match=r"8\.1s"):
        s.move_to(target, duration=1.53)
    assert stopped == ["stop"]


def test_arm_move_joints_extends_guard_busy_deadline(monkeypatch):
    target = [0.0, 0.0, 0.0, 2.3, 0.0, 0.0, 0.0]
    s, _ = _make_fake_session(
        {"type": "command_ack", "expected_duration_s": 20.0}, target, arrive_at_s=2.0, monkeypatch=monkeypatch
    )
    extended: list[float] = []

    arm = Arm.__new__(Arm)
    arm.session = s
    arm._guard_tripped = False
    arm._busy_lock = threading.Lock()
    arm._busy_ids = iter(range(1, 100))
    arm._busy_until = {}
    arm._busy_since = None
    arm._busy_tls = threading.local()
    arm._last_feed = 0.0
    arm._ready = lambda: None  # type: ignore[method-assign]

    orig_extend = arm._extend_busy

    def spy_extend(budget: float) -> None:
        extended.append(budget)
        orig_extend(budget)

    arm._extend_busy = spy_extend  # type: ignore[method-assign]
    obs = arm.move_joints(target, duration=1.53)
    assert obs.safety_state == "Armed"
    assert extended == [pytest.approx(2.0 * 20.0 + 5.0)]
    assert GUARD_BUSY_MARGIN_S > 0
