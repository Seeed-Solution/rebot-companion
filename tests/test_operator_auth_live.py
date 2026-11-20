"""Operator unlock against a running armd with operator auth (opt-in).

Skipped unless ``REBOT_LIVE_OPAUTH_ARMD`` names an armd (rebot-armd >= 1.4.1-rc10) started with the mock
follower and an operator PIN, and ``REBOT_LIVE_OPAUTH_PIN`` holds that PIN, e.g.::

    ARMD_POSES=/tmp/t/poses.json ARMD_DETECTOR_URL=http://127.0.0.1:9 \\
        armd --follower mock --config kits/recamera-b601dm/profile/rebot-b601dm.json --port 18941 \\
        --log-dir off --blackbox-dir off --episodes-dir /tmp/t/eps --operator-pin 123456 \\
        --operator-pin-file /tmp/t/op.pin
    REBOT_LIVE_OPAUTH_ARMD=127.0.0.1:18941 REBOT_LIVE_OPAUTH_PIN=123456 \\
        uv run pytest -q tests/test_operator_auth_live.py

Never point it at a real arm: it enables torque and stores (then deletes) a pose. The detector URL should
point nowhere so the trigger answers 502 once the operator check has passed.
"""

from __future__ import annotations

import os

import pytest

from rebot import Arm, ArmCommandRejected, DetectorUnavailable, OperatorRequired
from rebot.client import ArmdClient

LIVE = os.environ.get("REBOT_LIVE_OPAUTH_ARMD")
PIN = os.environ.get("REBOT_LIVE_OPAUTH_PIN")
pytestmark = pytest.mark.skipif(
    not (LIVE and PIN), reason="set REBOT_LIVE_OPAUTH_ARMD=host:port and REBOT_LIVE_OPAUTH_PIN of a mock armd"
)
POSE = "t24_operator_auth"


@pytest.fixture(autouse=True)
def no_env_pin(monkeypatch):
    monkeypatch.delenv("REBOT_OPERATOR_PIN", raising=False)


def test_status_without_unlock():
    st = ArmdClient(f"http://{LIVE}").auth_status()
    assert st == {"auth_enforced": True, "role": "program", "expires_in_s": None}


def test_wrong_pin_is_invalid_pin():
    with pytest.raises(ArmCommandRejected) as ei:
        ArmdClient(f"http://{LIVE}", operator_pin=PIN + "9").unlock()
    assert ei.value.code == "INVALID_PIN"


def test_operator_only_calls_without_pin():
    with Arm(LIVE, park_on_exit=False) as arm:
        with pytest.raises(OperatorRequired) as ei:
            arm.detect()
        assert "/api/v1/detection/trigger" in ei.value.message
        with pytest.raises(OperatorRequired) as ei:
            arm.save_pose(POSE)
        assert "/api/v1/poses/save" in ei.value.message


def _save_pose(arm: Arm) -> None:
    # armd with operator auth also requires ``expected_revision`` on pose writes (Arm.save_pose does not
    # send it yet), so this sends the WS command directly with the current revision.
    rev = arm.client.request("GET", "/api/v1/poses").json()["revision"]
    arm.session.command("/api/v1/poses/save", {"name": POSE, "expected_revision": rev})


def _delete_pose(arm: Arm) -> None:
    rev = arm.client.request("GET", "/api/v1/poses").json()["revision"]
    arm.session.command("/api/v1/poses/delete", {"name": POSE, "expected_revision": rev})


def test_operator_only_calls_with_pin():
    with Arm(LIVE, park_on_exit=False, operator_pin=PIN) as arm:
        _save_pose(arm)  # WS: command_reject OPERATOR_REQUIRED -> unlock -> auth -> retry
        assert POSE in {p["name"] for p in arm.poses()}
        st = arm.auth_status()
        assert st["role"] == "operator" and st["expires_in_s"] > 0
        # REST trigger passes armd's operator check; the detector itself is unreachable (502)
        with pytest.raises(DetectorUnavailable):
            arm.detect()
        _delete_pose(arm)
        arm.lock()
        assert arm.auth_status()["role"] == "program"
        # the PIN is still known: the next operator-only call unlocks again
        _save_pose(arm)
        _delete_pose(arm)
        assert POSE not in {p["name"] for p in arm.poses()}
