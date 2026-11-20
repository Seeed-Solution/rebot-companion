"""Config writes carry ``expected_revision`` (armd with operator auth requires it): read from the store's GET,
re-read and retried once on POLICY_REVISION_MISMATCH, omitted on armd without revisions."""

from __future__ import annotations

import pytest
from fake_armd import open_arm, q

from rebot import ArmCommandRejected
from rebot.teach import wait_step

PIN = "123456"


@pytest.fixture
def rev_armd(armd, monkeypatch):
    monkeypatch.delenv("REBOT_OPERATOR_PIN", raising=False)
    armd.devplat = True
    armd.teach = True
    armd.revisions_enabled = True  # GET replies carry ``revision``
    return armd


def sent(armd, path):
    return [exp for p, exp in armd.rev_writes if p == path]


def test_save_and_delete_pose_send_current_revision(rev_armd):
    with open_arm(rev_armd) as arm:
        arm.save_pose("scan", positions=q(0.3))
        arm.save_pose("bin_a", positions=q(-0.2))
        arm.delete_pose("scan")
    assert sent(rev_armd, "/api/v1/poses/save") == [1, 2]
    assert sent(rev_armd, "/api/v1/poses/delete") == [3]
    assert rev_armd.revs["poses"] == 4 and set(rev_armd.poses) == {"bin_a"}


def test_mismatch_rereads_and_retries_once(rev_armd):
    with open_arm(rev_armd) as arm:
        rev_armd.rev_bump_next = 1  # another client writes poses between our GET and our write
        arm.save_pose("scan", positions=q(0.3))
    assert sent(rev_armd, "/api/v1/poses/save") == [1, 2]
    assert "scan" in rev_armd.poses


def test_second_mismatch_is_raised(rev_armd):
    with open_arm(rev_armd) as arm:
        rev_armd.rev_bump_next = 2
        with pytest.raises(ArmCommandRejected) as ei:
            arm.save_pose("scan", positions=q(0.3))
    assert ei.value.code == "POLICY_REVISION_MISMATCH" and ei.value.raw["current_revision"] == 3
    assert len(sent(rev_armd, "/api/v1/poses/save")) == 2 and "scan" not in rev_armd.poses


def test_other_errors_unchanged_and_not_retried(rev_armd):
    with open_arm(rev_armd) as arm:
        with pytest.raises(ArmCommandRejected) as ei:
            arm.delete_pose("missing")
    assert ei.value.code == "POSE_NOT_FOUND"
    assert sent(rev_armd, "/api/v1/poses/delete") == [1]


def test_armd_without_revisions_omits_the_field(rev_armd):
    rev_armd.revisions = False
    with open_arm(rev_armd) as arm:
        arm.save_pose("scan", positions=q(0.3))
        arm.set_collision_guard(enabled=True)
        arm.session.set_keepout([{"name": "bin", "min_m": [0.3, -0.1, 0.0], "max_m": [0.4, 0.1, 0.1]}])
    assert [exp for _, exp in rev_armd.rev_writes] == [None, None, None]


def test_caller_expected_revision_is_sent_unchanged(rev_armd):
    with open_arm(rev_armd) as arm:
        with pytest.raises(ArmCommandRejected) as ei:
            arm.session.config_write("/api/v1/poses/save", {"name": "scan", "expected_revision": 9}, "/api/v1/poses")
    assert ei.value.code == "POLICY_REVISION_MISMATCH"
    assert sent(rev_armd, "/api/v1/poses/save") == [9]  # not retried


def test_operator_mode_without_revision_is_refused_by_armd(rev_armd):
    rev_armd.operator_pin = PIN
    with open_arm(rev_armd, operator_pin=PIN) as arm:
        with pytest.raises(ArmCommandRejected) as ei:
            arm.session.command("/api/v1/poses/save", {"name": "scan"})  # bypasses config_write
    assert ei.value.code == "INVALID_COMMAND"


def test_operator_mode_all_config_writes(rev_armd):
    rev_armd.operator_pin = PIN
    rev_armd.serve_gripper_calibration = True
    with open_arm(rev_armd, operator_pin=PIN) as arm:
        arm.save_pose("scan", positions=q(0.3))
        arm.delete_pose("scan")
        arm.session.set_keepout([{"name": "bin", "min_m": [0.3, -0.1, 0.0], "max_m": [0.4, 0.1, 0.1]}])
        arm.set_collision_guard(enabled=True, sensitivity="low")
        seq = arm.save_sequence("demo", [wait_step(0.1)])
        arm.delete_sequence(seq["id"])
        arm.set_gripper_calibration(points=[[0.0, 0.0], [-5.7, 0.085]])
    paths = [p for p, _ in rev_armd.rev_writes]
    assert paths == [
        "/api/v1/poses/save",
        "/api/v1/poses/delete",
        "/api/v1/workspace/keepout",
        "/api/v1/safety/collision",
        "/api/v1/sequences/save",
        "/api/v1/sequences/delete",
        "/api/v1/gripper/calibration",
    ]
    assert all(isinstance(exp, int) for _, exp in rev_armd.rev_writes)
    assert rev_armd.unlocks == [PIN]
