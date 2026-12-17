"""Safety, lifecycle, cleanup, and evidence-integrity tests for `rebot-s2r eval-real`."""

from __future__ import annotations

import hashlib
import io
import json
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fake_armd import GRIP_OPEN, HOME
from PIL import Image

from rebot.client import ArmSession
from rebot_companion.policy_runner import Policy, SinePolicy
from rebot_companion.s2r.eval_real import (
    S2REvalError,
    load_rubric_file,
    make_rubric_file_provider,
    run_eval_real,
)

SCAN_POSITIONS = [0.05, -0.1, 0.1, 0.0, 0.0, HOME[5], GRIP_OPEN]


def _setup_arm(armd: Any) -> Any:
    armd.devplat = True
    armd.action_duration = 0.05
    armd.poses["scan"] = {
        "name": "scan",
        "positions": list(SCAN_POSITIONS),
        "tcp": None,
        "saved_at_ms": 1,
    }
    return armd


def _write_placements(
    path: Path,
    *,
    target_xy_m: list[float] | None = None,
    repeats: int = 2,
) -> Path:
    data: dict[str, Any] = {
        "schema": 1,
        "scene": "module_assembly",
        "scan_pose": "scan",
        "fixtures": [
            {
                "id": "fix_a",
                "index": 0,
                "label": "slot_a",
                "start_pose_base": {"xyz_m": [0.24, -0.08, 0.02], "yaw_rad": 0.0},
                "repeats": repeats,
            }
        ],
    }
    if target_xy_m is not None:
        data["target_xy_m"] = target_xy_m
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


class _LearnedDummyPolicy(Policy):
    name = "learned-dummy"
    fps = 20

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        return np.asarray(obs["observation.state"], dtype=np.float64)


class _ShortPolicy(Policy):
    """Returns None after ``stop_at_step`` steps (before configured horizon)."""

    name = "short-policy"
    fps = 20

    def __init__(self, stop_at_step: int = 2) -> None:
        self._stop_at = stop_at_step

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        if step >= self._stop_at:
            return None
        return np.asarray(obs["observation.state"], dtype=np.float64)


class _PreemptLeasePolicy(Policy):
    """Forces lease takeover from a second session mid-run, then releases it."""

    name = "preempt-lease"
    fps = 20

    def __init__(self, armd: Any, trigger_step: int = 2) -> None:
        self._armd = armd
        self._trigger_step = trigger_step
        self._fired = False
        self.acquires_after_preempt: int | None = None

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        if step >= self._trigger_step and not self._fired:
            self._fired = True

            def _steal_and_release() -> None:
                with ArmSession(self._armd.client, client_id="other-controller", force=True, safe_exit="off"):
                    time.sleep(0.05)
                # Lease is now free again; evaluator must NOT reacquire it!
                self.acquires_after_preempt = len(self._armd.acquires)

            threading.Thread(target=_steal_and_release, daemon=True).start()
        return np.asarray(obs["observation.state"], dtype=np.float64)


class _ConfigurableCamera:
    def __init__(self, *, frame: np.ndarray | None = None, age_s: float = 0.0) -> None:
        self.frame = frame
        self.age_s = age_s

    def latest(self) -> tuple[float, np.ndarray] | None:
        if self.frame is None:
            return None
        return time.monotonic() - self.age_s, self.frame


def test_operator_presence_required_before_motion_session(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    armd.describe_cap = False  # follower unknown (non-mock)
    placements = _write_placements(tmp_path / "p.json", repeats=1)
    out = tmp_path / "out.json"

    with pytest.raises(S2REvalError, match="--i-am-at-the-arm"):
        run_eval_real(
            placements_path=placements,
            policy_spec="sine:1:0.02:2.0",
            out_path=out,
            client=armd.client,
            policy=SinePolicy(0, 0.02, 2.0),
            operator_present=False,
            confirm_reset_fn=lambda _t, _c: True,
        )
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["completed"] is False and disk["aborted"] is True
    assert armd.acquires == []
    assert "/api/v1/torque" not in armd.commands
    assert "/api/v1/action/move_to_pose" not in armd.commands


def test_learned_policy_gate_enforced_before_scan_pose_motion(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    armd.describe_cap = False  # follower unknown (non-mock)
    placements = _write_placements(tmp_path / "p.json", repeats=1)
    out = tmp_path / "out.json"

    with pytest.raises(S2REvalError, match="release gate"):
        run_eval_real(
            placements_path=placements,
            policy_spec="learned-dummy",
            out_path=out,
            client=armd.client,
            policy=_LearnedDummyPolicy(),
            operator_present=True,
            release_gate=None,
            confirm_reset_fn=lambda _t, _c: True,
        )
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["completed"] is False and disk["aborted"] is True
    assert armd.acquires == []
    assert "/api/v1/torque" not in armd.commands


def test_speed_scale_cap_enforced_and_allow_fast_recorded(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=1)
    out_refused = tmp_path / "refused.json"

    with pytest.raises(S2REvalError, match="--allow-fast"):
        run_eval_real(
            placements_path=placements,
            policy_spec="sine:1:0.02:2.0",
            out_path=out_refused,
            client=armd.client,
            policy=SinePolicy(0, 0.02, 2.0),
            speed_scale=0.8,
            allow_fast=False,
            auto_confirm=True,
        )
    assert not out_refused.exists()
    assert armd.acquires == []

    out_ok = tmp_path / "fast_ok.json"
    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=out_ok,
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        speed_scale=0.8,
        allow_fast=True,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
    )
    assert report["completed"] is True
    assert report["limits"]["speed_scale"] == 0.8
    assert report["limits"]["speed_scale_cap"] == 0.5
    assert report["limits"]["allow_fast"] is True


def test_lease_lost_mid_run_ends_run_without_reacquiring_or_parking(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=2)
    out = tmp_path / "lease_lost.json"
    pol = _PreemptLeasePolicy(armd, trigger_step=2)

    report = run_eval_real(
        placements_path=placements,
        policy_spec="preempt-lease",
        out_path=out,
        client=armd.client,
        policy=pol,
        fps=20,
        horizon_steps=15,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 1.0},
    )
    # Wait briefly for steal thread to record post-release acquire count
    time.sleep(0.1)
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "lease_lost"
    assert len(report["trials"]) == 1
    assert report["trials"][0]["status"] == "aborted"
    assert report["trials"][0]["abort_reason"] == "lease_lost"
    assert report["trials"][0]["park"]["parked"] is False
    # No lease reacquire and no unload after losing control.
    assert "/api/v1/motion/unload" not in armd.commands
    assert "/api/v1/safety/clear_fault" not in armd.commands
    assert all(cid != f"rebot-s2r-eval-park-{os.getpid()}" for cid, _ in armd.acquires)
    assert all(cid != f"rebot-s2r-eval-hold-{os.getpid()}" for cid, _ in armd.acquires)


def test_park_failure_aborts_entire_run_and_writes_report(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    armd.fail_torque_cut = True  # unload finishes but arm stays torqued -> park failure
    placements = _write_placements(tmp_path / "p.json", repeats=2)
    out = tmp_path / "park_fail.json"

    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=out,
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
    )
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "park_failed"
    assert len(report["trials"]) == 1  # trial 1 never started!
    assert report["trials"][0]["status"] == "aborted"
    assert report["denominators"]["evaluated"] == 0
    assert report["denominators"]["aborted"] == 1
    assert "/api/v1/safety/clear_fault" not in armd.commands
    assert json.loads(out.read_text(encoding="utf-8")) == report


def test_no_park_still_rechecks_safety_and_lease_after_rubric(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=2)
    out = tmp_path / "no_park_fault.json"

    def _fault_during_rubric(_trial: Any, _held: dict[str, Any]) -> dict[str, Any]:
        armd.trigger_fault("FollowingError")
        return {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0}

    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=out,
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        no_park=True,
        auto_confirm=True,
        rubric_fn=_fault_during_rubric,
    )
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "fault"
    assert len(report["trials"]) == 1  # trial 1 never started!
    assert report["trials"][0]["safety_fault"] is True
    assert armd.state == "Fault"
    assert "/api/v1/safety/clear_fault" not in armd.commands
    assert "/api/v1/motion/unload" not in armd.commands


def test_ctrl_c_during_scan_setup_parks_and_writes_abort_report(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=2)
    out = tmp_path / "ctrl_c_scan.json"

    orig_move = ArmSession.move_to_pose
    calls = {"n": 0}

    def _interrupt_move(self: ArmSession, *args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt
        return orig_move(self, *args, **kwargs)

    monkeypatch.setattr(ArmSession, "move_to_pose", _interrupt_move)
    try:
        report = run_eval_real(
            placements_path=placements,
            policy_spec="sine:1:0.02:2.0",
            out_path=out,
            client=armd.client,
            policy=SinePolicy(0, 0.02, 2.0),
            fps=20,
            horizon_steps=4,
            ramp_seconds=0.0,
            auto_confirm=True,
        )
    finally:
        monkeypatch.setattr(ArmSession, "move_to_pose", orig_move)

    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "interrupted"
    assert len(report["trials"]) == 1
    assert report["trials"][0]["abort_reason"] == "interrupted"
    assert report["trials"][0]["park"]["parked"] is True
    assert not armd.is_torqued
    assert json.loads(out.read_text(encoding="utf-8")) == report


def test_ctrl_c_during_park_writes_abort_report(armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=2)
    out = tmp_path / "ctrl_c_park.json"

    orig_unload = ArmSession.unload
    called = {"n": 0}

    def _interrupt_first_unload(self: ArmSession, *args: Any, **kwargs: Any) -> Any:
        called["n"] += 1
        if called["n"] == 1:
            os.kill(os.getpid(), signal.SIGINT)
        return orig_unload(self, *args, **kwargs)

    monkeypatch.setattr(ArmSession, "unload", _interrupt_first_unload)
    try:
        report = run_eval_real(
            placements_path=placements,
            policy_spec="sine:1:0.02:2.0",
            out_path=out,
            client=armd.client,
            policy=SinePolicy(0, 0.02, 2.0),
            fps=20,
            horizon_steps=4,
            ramp_seconds=0.0,
            auto_confirm=True,
            rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
        )
    finally:
        monkeypatch.setattr(ArmSession, "unload", orig_unload)

    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "interrupted"
    assert len(report["trials"]) == 1
    assert report["trials"][0]["park"]["parked"] is True
    assert json.loads(out.read_text(encoding="utf-8")) == report


def test_rubric_timeout_parks_and_aborts_run(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=2)
    out = tmp_path / "rubric_timeout.json"
    release_rubric = threading.Event()

    def _blocking_rubric(_trial: Any, _held: dict[str, Any]) -> dict[str, Any]:
        release_rubric.wait(2.0)
        return {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 1.0}

    try:
        report = run_eval_real(
            placements_path=placements,
            policy_spec="sine:1:0.02:2.0",
            out_path=out,
            client=armd.client,
            policy=SinePolicy(0, 0.02, 2.0),
            fps=20,
            horizon_steps=4,
            ramp_seconds=0.0,
            rubric_timeout_s=0.15,
            auto_confirm=True,
            rubric_fn=_blocking_rubric,
        )
    finally:
        release_rubric.set()

    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "rubric_timeout"
    assert len(report["trials"]) == 1
    assert report["trials"][0]["park"]["parked"] is True
    assert not armd.is_torqued
    assert json.loads(out.read_text(encoding="utf-8")) == report


def test_sigterm_triggers_bounded_cleanup_and_abort_report(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=2)
    out = tmp_path / "sigterm.json"
    release_rubric = threading.Event()

    def _send_sigterm_during_rubric(_trial: Any, _held: dict[str, Any]) -> dict[str, Any]:
        threading.Timer(0.05, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
        release_rubric.wait(2.0)
        return {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 1.0}

    try:
        report = run_eval_real(
            placements_path=placements,
            policy_spec="sine:1:0.02:2.0",
            out_path=out,
            client=armd.client,
            policy=SinePolicy(0, 0.02, 2.0),
            fps=20,
            horizon_steps=4,
            ramp_seconds=0.0,
            auto_confirm=True,
            rubric_fn=_send_sigterm_during_rubric,
        )
    finally:
        release_rubric.set()

    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "interrupted"
    assert len(report["trials"]) == 1
    assert report["trials"][0]["park"]["parked"] is True
    assert not armd.is_torqued


def test_early_stop_trial_not_scored_and_counted_separately(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=1)
    out = tmp_path / "early_stop.json"
    rubric_calls = {"n": 0}

    def _should_not_score(_t: Any, _h: dict[str, Any]) -> dict[str, Any]:
        rubric_calls["n"] += 1
        return {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 1.0}

    report = run_eval_real(
        placements_path=placements,
        policy_spec="short-policy",
        out_path=out,
        client=armd.client,
        policy=_ShortPolicy(stop_at_step=2),
        fps=20,
        horizon_steps=6,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=_should_not_score,
    )
    assert rubric_calls["n"] == 0
    assert report["completed"] is True
    assert report["aborted"] is False
    assert report["denominators"] == {
        "planned": 1,
        "attempted": 1,
        "evaluated": 0,
        "early_stop": 1,
        "invalid": 0,
        "aborted": 0,
    }
    assert report["trials"][0]["status"] == "early_stop"
    assert report["trials"][0]["valid"] is False
    assert report["trials"][0]["early_stop"] is True
    assert report["trials"][0]["early_stop_reason"] == "policy_done"
    assert report["trials"][0]["latched"] is None
    assert report["trials"][0]["park"]["parked"] is True


def test_missing_stale_and_unwritable_camera_frame_invalidate_trial(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=1)
    good_rubric = lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0}  # noqa: E731

    # 1. Missing camera frame
    rep_missing = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=tmp_path / "missing.json",
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        camera=_ConfigurableCamera(frame=None),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=good_rubric,
    )
    assert rep_missing["trials"][0]["valid"] is False
    assert rep_missing["trials"][0]["status"] == "invalid"
    assert "camera_frame_missing" in rep_missing["trials"][0]["missing_evidence"]

    # 2. Stale camera frame (age > max_frame_age_s)
    rep_stale = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=tmp_path / "stale.json",
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        camera=_ConfigurableCamera(frame=np.zeros((16, 16, 3), dtype=np.uint8), age_s=2.0),
        fps=20,
        horizon_steps=4,
        max_frame_age_s=0.2,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=good_rubric,
    )
    assert rep_stale["trials"][0]["valid"] is False
    assert "camera_frame_stale" in rep_stale["trials"][0]["missing_evidence"]

    # 3. Failed image write (evidence_dir points to an existing regular file)
    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("file", encoding="utf-8")
    rep_write = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=tmp_path / "write_fail.json",
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        camera=_ConfigurableCamera(frame=np.full((16, 16, 3), 80, dtype=np.uint8), age_s=0.0),
        evidence_dir=blocker_file,
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=good_rubric,
    )
    assert rep_write["trials"][0]["valid"] is False
    assert "camera_frame_write_failed" in rep_write["trials"][0]["missing_evidence"]


def test_preloaded_rubric_requires_trial_id_and_evidence_hash_binding(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=1)
    frame = np.full((16, 16, 3), 90, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    expected_png_sha = hashlib.sha256(buf.getvalue()).hexdigest()

    # Mismatched evidence_sha256 -> invalid trial
    wrong_rubric = tmp_path / "rubric_wrong.json"
    wrong_rubric.write_text(
        json.dumps(
            [
                {
                    "trial_id": "fix_a#r0",
                    "evidence_sha256": "0" * 64,
                    "grasp": True,
                    "mate": True,
                    "latch": True,
                    "final_xy_err_mm": 2.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    rep_bad = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=tmp_path / "bad_binding.json",
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        camera=_ConfigurableCamera(frame=frame, age_s=0.0),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=make_rubric_file_provider(load_rubric_file(wrong_rubric)),
    )
    assert rep_bad["trials"][0]["valid"] is False
    assert "rubric_evidence_sha256_mismatch" in rep_bad["trials"][0]["missing_evidence"]

    # Matching trial_id + evidence_sha256 -> valid trial
    ok_rubric = tmp_path / "rubric_ok.json"
    ok_rubric.write_text(
        json.dumps(
            [
                {
                    "trial_id": "fix_a#r0",
                    "evidence_sha256": expected_png_sha,
                    "grasp": True,
                    "mate": True,
                    "latch": True,
                    "final_xy_err_mm": 2.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    rep_ok = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=tmp_path / "ok_binding.json",
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        camera=_ConfigurableCamera(frame=frame, age_s=0.0),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=make_rubric_file_provider(load_rubric_file(ok_rubric)),
    )
    assert rep_ok["trials"][0]["valid"] is True
    assert rep_ok["trials"][0]["evidence"]["rubric_binding"]["verified"] is True
    assert rep_ok["trials"][0]["evidence"]["rubric_binding"]["evidence_sha256"] == expected_png_sha


def test_xy_error_bound_to_configured_target_xy_m(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    # Non-default target [0.30, 0.10]: measured [0.303, 0.104] -> exact 5.0 mm (not vs [0.26, 0.07]!)
    placements = _write_placements(tmp_path / "p.json", target_xy_m=[0.30, 0.10], repeats=2)
    rubrics = [
        {"grasp": True, "mate": True, "latch": True, "measured_xy_m": [0.303, 0.104]},
        {
            "grasp": True,
            "mate": True,
            "latch": True,
            "final_xy_err_mm": {"value_mm": 5.0, "target_xy_m": [0.26, 0.07]},  # wrong target!
        },
    ]
    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=tmp_path / "target_xy.json",
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda tr, _h: rubrics[tr.trial_index],
    )
    assert report["limits"]["target_xy_m"] == [0.3, 0.1]
    assert report["trials"][0]["valid"] is True
    assert report["trials"][0]["final_xy_err_mm"] == 5.0
    assert report["trials"][0]["evidence"]["final_xy_err_mm"]["target_xy_m"] == [0.3, 0.1]
    assert report["trials"][1]["valid"] is False
    assert "final_xy_err_target_mismatch" in report["trials"][1]["missing_evidence"]


def test_initial_incomplete_checkpoint_written_before_any_motion(armd: Any, tmp_path: Path) -> None:
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=1)
    out = tmp_path / "checkpoint.json"
    out.write_text(json.dumps({"stale_from_old_run": True, "completed": True}), encoding="utf-8")

    observed_initial: dict[str, Any] = {}

    def _inspect_before_motion(_trial: Any, _cfg: Any) -> bool:
        assert "/api/v1/torque" not in armd.commands
        assert armd.acquires == []
        observed_initial.update(json.loads(out.read_text(encoding="utf-8")))
        return False  # refuse reset right after inspecting initial checkpoint

    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:1:0.02:2.0",
        out_path=out,
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=False,
        confirm_reset_fn=_inspect_before_motion,
    )
    assert "stale_from_old_run" not in observed_initial
    assert observed_initial["schema"] == 1
    assert observed_initial["completed"] is False
    assert observed_initial["aborted"] is False
    assert observed_initial["trials"] == []
    assert observed_initial["denominators"]["planned"] == 1
    assert observed_initial["denominators"]["attempted"] == 0
    assert report["aborted"] is True
    assert report["abort_reason"] == "reset_refused"
