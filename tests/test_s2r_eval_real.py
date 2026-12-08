"""Mock-armd and CLI tests for the real-arm evaluation harness (`rebot-s2r eval-real`)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fake_armd import GRIP_OPEN, HOME

from rebot import Arm, ArmdClient, RebotError
from rebot_companion.policy_runner import Policy, SinePolicy
from rebot_companion.s2r.cli import _build_parser
from rebot_companion.s2r.cli import main as s2r_main
from rebot_companion.s2r.eval_real import (
    S2REvalError,
    expand_trial_plan,
    load_placements,
    prompt_operator_rubric,
    prompt_reset_confirmation,
    run_eval_real,
)

SCAN_POSITIONS = [0.05, -0.1, 0.1, 0.0, 0.0, HOME[5], GRIP_OPEN]


def _write_placements(
    path: Path,
    *,
    scan_pose: str = "scan",
    fixtures: list[dict[str, Any]] | None = None,
) -> Path:
    data = {
        "schema": 1,
        "scene": "module_assembly",
        "scan_pose": scan_pose,
        "target_xy_m": [0.26, 0.07],
        "fixtures": fixtures
        if fixtures is not None
        else [
            {
                "id": "fixture_01",
                "index": 0,
                "label": "center",
                "start_pose_base": {"xyz_m": [0.24, -0.08, 0.02], "yaw_rad": 0.0},
                "repeats": 2,
            },
            {
                "id": "fixture_02",
                "index": 1,
                "label": "offset_y",
                "start_pose_base": {"xyz_m": [0.25, -0.06, 0.02], "yaw_rad": 0.15},
                "repeats": 1,
            },
        ],
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _setup_mock_arm(armd: Any, *, save_scan: bool = True) -> Any:
    armd.devplat = True
    armd.action_duration = 0.05
    if save_scan:
        armd.poses["scan"] = {
            "name": "scan",
            "positions": list(SCAN_POSITIONS),
            "tcp": None,
            "saved_at_ms": 1,
        }
    return armd


class _FaultOnTrialPolicy(Policy):
    """Holds current position on trial 0, triggers a safety fault mid-run on trial 1."""

    name = "fault-on-trial-1"
    fps = 20

    def __init__(self, armd: Any, fault_trial: int = 1, fault_step: int = 2) -> None:
        self._armd = armd
        self._fault_trial = fault_trial
        self._fault_step = fault_step
        self._runs = -1
        self._tripped = False

    def reset(self) -> None:
        self._runs += 1

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        if self._runs == self._fault_trial and step >= self._fault_step and not self._tripped:
            self._tripped = True
            self._armd.trigger_fault("FollowingError")
        return np.asarray(obs["observation.state"], dtype=np.float64)


class _DummyCamera:
    """In-memory RGB camera source for verifying held-pose frame capture before park."""

    def __init__(self) -> None:
        self.closed = False

    def latest(self) -> tuple[float, np.ndarray]:
        return time.monotonic(), np.full((32, 32, 3), 120, dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


def test_eval_real_happy_path_captures_held_evidence_before_park(armd: Any, tmp_path: Path) -> None:
    _setup_mock_arm(armd)
    placements = _write_placements(tmp_path / "placements.json")
    out_path = tmp_path / "result.json"
    ev_dir = tmp_path / "evidence"
    cam = _DummyCamera()

    rubric_inputs = [
        {"stages": {"grasp": True, "mate": True, "latch": True}, "final_xy_err_mm": 3.2},
        {"stages": {"grasp": True, "mate": True, "latch": False}, "final_xy_err_mm": 11.4},
        {"stages": {"grasp": True, "mate": True, "latch": True}, "final_xy_err_mm": 4.8},
    ]
    held_observations_seen: list[dict[str, Any]] = []
    park_count_at_rubric: list[int] = []

    def _rubric(trial: Any, held_obs: dict[str, Any]) -> dict[str, Any]:
        held_observations_seen.append(dict(held_obs))
        # While scoring, the arm must be held (torqued & armed) and unload for THIS trial must not have run yet.
        park_count_at_rubric.append(armd.commands.count("/api/v1/motion/unload"))
        assert held_obs["captured_while_held"] is True
        assert held_obs["is_torqued"] is True
        assert held_obs["safety_state"] == "Armed"
        return rubric_inputs[trial.trial_index]

    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:0:0.03:2.0",
        out_path=out_path,
        client=armd.client,
        policy=SinePolicy(0, 0.03, 2.0),
        camera=cam,
        fps=20,
        horizon_steps=5,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=_rubric,
        evidence_dir=ev_dir,
    )

    assert report["schema"] == 1
    assert report["completed"] is True
    assert report["aborted"] is False
    assert report["abort_reason"] is None
    assert report["abort_reasons"] == []
    assert report["device"]["follower"] == "mock"
    assert report["limits"]["fps"] == 20
    assert report["limits"]["horizon_steps"] == 5
    assert len(report["limits"]["joint_limits_rad"]) == 7
    assert len(report["hashes"]["placements_sha256"]) == 64
    assert len(report["hashes"]["policy_sha256"]) == 64

    assert report["denominators"] == {
        "planned": 3,
        "attempted": 3,
        "evaluated": 3,
        "early_stop": 0,
        "invalid": 0,
        "aborted": 0,
    }
    assert report["summary"]["grasped_count"] == 3
    assert report["summary"]["mated_count"] == 3
    assert report["summary"]["latched_count"] == 2
    assert report["summary"]["success_count"] == 2
    assert report["summary"]["grasp_rate"] == 1.0
    assert report["summary"]["mate_rate"] == 1.0
    assert report["summary"]["latch_rate"] == round(2 / 3, 4)
    assert report["summary"]["success_median_xy_err_mm"] == 4.0  # median([3.2, 4.8])

    # Evidence was captured while held BEFORE park on every trial; finish() moves to scan_pose before unload.
    assert park_count_at_rubric == [0, 1, 2]
    assert armd.commands.count("/api/v1/motion/unload") == 3
    assert armd.commands.count("/api/v1/action/move_to_pose") == 6
    assert "/api/v1/safety/clear_fault" not in armd.commands
    assert not cam.closed  # borrowed camera is not closed by harness

    disk_report = json.loads(out_path.read_text(encoding="utf-8"))
    assert disk_report == report
    for idx, tr in enumerate(disk_report["trials"]):
        assert tr["status"] == "evaluated"
        assert tr["valid"] is True
        assert tr["scan_pose_check"]["verified"] is True
        assert tr["scan_pose_check"]["max_err_rad"] <= 0.05
        assert tr["reset_confirmation"]["source"] == "mock_auto_yes"
        assert tr["park"]["parked"] is True
        for st in ("grasp", "mate", "latch"):
            assert tr["evidence"]["stages"][st]["source"] == "operator"
        assert tr["evidence"]["final_xy_err_mm"]["source"] == "operator"
        frame_path = tr["evidence"]["final_frame"]["path"]
        assert frame_path is not None and Path(frame_path).is_file()
        assert Path(frame_path).name == f"trial_{idx:03d}_held.png"


def test_reset_refusal_aborts_before_arming(armd: Any, tmp_path: Path) -> None:
    _setup_mock_arm(armd)
    placements = _write_placements(tmp_path / "placements.json")
    out_path = tmp_path / "refused.json"

    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:0:0.02:2.0",
        out_path=out_path,
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=5,
        ramp_seconds=0.0,
        auto_confirm=False,
        confirm_reset_fn=lambda _trial, _cfg: False,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 1.0},
    )

    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "reset_refused"
    assert report["denominators"] == {
        "planned": 3,
        "attempted": 1,
        "evaluated": 0,
        "early_stop": 0,
        "invalid": 0,
        "aborted": 1,
    }
    assert report["trials"][0]["reset_confirmation"]["confirmed"] is False
    assert report["trials"][0]["safety_fault"] is False
    # Never armed, never moved, never streamed servo frames.
    assert "/api/v1/torque" not in armd.commands
    assert "/api/v1/action/move_to_pose" not in armd.commands
    assert armd.servo_log == []
    assert json.loads(out_path.read_text(encoding="utf-8")) == report


def test_fault_mid_run_stops_never_clears_and_preserves_partial_results(armd: Any, tmp_path: Path) -> None:
    _setup_mock_arm(armd)
    placements = _write_placements(
        tmp_path / "placements.json",
        fixtures=[
            {"id": "f0", "index": 0, "start_pose_base": {"xyz_m": [0.24, -0.08, 0.02]}, "repeats": 1},
            {"id": "f1", "index": 1, "start_pose_base": {"xyz_m": [0.25, -0.06, 0.02]}, "repeats": 1},
            {"id": "f2", "index": 2, "start_pose_base": {"xyz_m": [0.26, -0.04, 0.02]}, "repeats": 1},
        ],
    )
    out_path = tmp_path / "partial.json"
    policy = _FaultOnTrialPolicy(armd, fault_trial=1, fault_step=2)

    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:0:0.02:2.0",
        out_path=out_path,
        client=armd.client,
        policy=policy,
        fps=20,
        horizon_steps=6,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.6},
    )

    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "fault"
    assert report["denominators"] == {
        "planned": 3,
        "attempted": 2,
        "evaluated": 1,
        "early_stop": 0,
        "invalid": 0,
        "aborted": 1,
    }
    assert report["summary"]["latched_count"] == 1
    assert report["summary"]["latch_rate"] == 1.0
    assert report["summary"]["planned_latch_rate"] == round(1 / 3, 4)
    assert report["summary"]["success_median_xy_err_mm"] == 2.6

    # Trial 0 preserved, trial 1 aborted with safety_fault=True, trial 2 never started.
    assert len(report["trials"]) == 2
    assert report["trials"][0]["status"] == "evaluated"
    assert report["trials"][0]["valid"] is True
    assert report["trials"][1]["status"] == "aborted"
    assert report["trials"][1]["safety_fault"] is True
    assert report["trials"][1]["abort_reason"] == "fault"
    assert len(report["abort_reasons"]) == 1
    assert report["abort_reasons"][0]["reason"] == "fault"
    assert report["abort_reasons"][0]["safety_fault"] is True

    # Safety fault must NEVER be cleared, and arm remains in Fault state.
    assert "/api/v1/safety/clear_fault" not in armd.commands
    assert armd.state == "Fault"
    assert json.loads(out_path.read_text(encoding="utf-8")) == report


def test_missing_evidence_invalidates_single_trial_without_aborting_run(armd: Any, tmp_path: Path) -> None:
    _setup_mock_arm(armd)
    placements = _write_placements(
        tmp_path / "placements.json",
        fixtures=[
            {"id": "f0", "index": 0, "start_pose_base": {"xyz_m": [0.24, -0.08, 0.02]}, "repeats": 2},
        ],
    )
    out_path = tmp_path / "invalid_trial.json"
    rubrics = [
        {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 3.5},
        {"grasp": True, "mate": True, "latch": None, "final_xy_err_mm": 4.0},  # missing latch
    ]

    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:0:0.02:2.0",
        out_path=out_path,
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda trial, _h: rubrics[trial.trial_index],
    )

    assert report["completed"] is True
    assert report["aborted"] is False
    assert report["denominators"] == {
        "planned": 2,
        "attempted": 2,
        "evaluated": 1,
        "early_stop": 0,
        "invalid": 1,
        "aborted": 0,
    }
    assert report["trials"][0]["valid"] is True
    assert report["trials"][1]["valid"] is False
    assert report["trials"][1]["status"] == "invalid"
    assert report["trials"][1]["missing_evidence"] == ["stage.latch"]
    assert report["summary"]["latch_rate"] == 1.0
    assert report["summary"]["planned_latch_rate"] == 0.5


def test_yes_flag_refused_on_non_mock_follower(armd: Any, tmp_path: Path) -> None:
    _setup_mock_arm(armd)
    placements = _write_placements(tmp_path / "placements.json")
    out_path = tmp_path / "refused_yes.json"

    # Simulate a real-arm follower (safety_describe unavailable -> follower unknown).
    armd.describe_cap = False
    with pytest.raises(S2REvalError, match="--yes is only permitted on mock/sim followers"):
        run_eval_real(
            placements_path=placements,
            policy_spec="sine:0:0.02:2.0",
            out_path=out_path,
            client=armd.client,
            policy=SinePolicy(0, 0.02, 2.0),
            auto_confirm=True,
        )
    assert not out_path.exists()
    assert "/api/v1/torque" not in armd.commands


def test_missing_scan_pose_refused_before_arming(armd: Any, tmp_path: Path) -> None:
    _setup_mock_arm(armd, save_scan=False)
    placements = _write_placements(tmp_path / "placements.json", scan_pose="nonexistent_scan")
    out_path = tmp_path / "missing_scan.json"

    with pytest.raises(S2REvalError, match="scan pose 'nonexistent_scan' not found"):
        run_eval_real(
            placements_path=placements,
            policy_spec="sine:0:0.02:2.0",
            out_path=out_path,
            client=armd.client,
            policy=SinePolicy(0, 0.02, 2.0),
            auto_confirm=True,
        )
    assert not out_path.exists()
    assert "/api/v1/torque" not in armd.commands


def test_preexisting_estop_stops_immediately_without_clearing(armd: Any, tmp_path: Path) -> None:
    _setup_mock_arm(armd)
    armd.do_estop()
    placements = _write_placements(tmp_path / "placements.json")
    out_path = tmp_path / "estop.json"

    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:0:0.02:2.0",
        out_path=out_path,
        client=armd.client,
        policy=SinePolicy(0, 0.02, 2.0),
        auto_confirm=True,
    )
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "estop"
    assert report["denominators"]["evaluated"] == 0
    assert "/api/v1/safety/clear_fault" not in armd.commands
    assert "/api/v1/torque" not in armd.commands
    assert armd.state == "EStop"


def test_cli_defaults_and_invalid_placements_refusal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = _build_parser()
    args = parser.parse_args(["eval-real", "--placements", "p.json", "--policy", "sine:1:0.02:2.0", "--out", "r.json"])
    assert args.fps == 20
    assert args.horizon_steps == 200
    assert args.yes is False

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": 99, "scan_pose": "scan", "fixtures": []}), encoding="utf-8")
    out = tmp_path / "out.json"
    rc = s2r_main(["eval-real", "--placements", str(bad), "--policy", "sine:1:0.02:2.0", "--out", str(out)])
    assert rc == 2
    assert not out.exists()
    assert "schema must be 1" in capsys.readouterr().err


def test_interactive_prompts_reset_and_operator_rubric(tmp_path: Path) -> None:
    cfg = load_placements(_write_placements(tmp_path / "placements.json"))
    trial = expand_trial_plan(cfg)[0]

    assert prompt_reset_confirmation(trial, cfg, input_fn=lambda _: "y", output_fn=lambda _: None) is True
    assert prompt_reset_confirmation(trial, cfg, input_fn=lambda _: "yes", output_fn=lambda _: None) is True
    assert prompt_reset_confirmation(trial, cfg, input_fn=lambda _: "n", output_fn=lambda _: None) is False
    assert prompt_reset_confirmation(trial, cfg, input_fn=lambda _: "", output_fn=lambda _: None) is False

    answers = iter(["y", "y", "n", "6.5"])
    rubric = prompt_operator_rubric(
        trial,
        {"safety_state": "Armed", "is_torqued": True, "target_xy_m": [0.26, 0.07]},
        input_fn=lambda _: next(answers),
        output_fn=lambda _: None,
    )
    assert rubric["stages"] == {
        "grasp": {"passed": True, "source": "operator"},
        "mate": {"passed": True, "source": "operator"},
        "latch": {"passed": False, "source": "operator"},
    }
    assert rubric["final_xy_err_mm"] == {"value_mm": 6.5, "source": "operator", "target_xy_m": [0.26, 0.07]}

    missing_answers = iter(["y", "", "n", ""])
    rubric_missing = prompt_operator_rubric(
        trial,
        {"safety_state": "Armed", "is_torqued": True},
        input_fn=lambda _: next(missing_answers),
        output_fn=lambda _: None,
    )
    assert rubric_missing["stages"]["mate"] is None
    assert rubric_missing["final_xy_err_mm"] is None


ARMD_BIN = os.environ.get("ARMD_BIN")
DEFAULT_B601DM_PROFILE = (
    Path(__file__).resolve().parents[2] / "rebot-armd-public/kits/recamera-b601dm/profile/rebot-b601dm.json"
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.skipif(not ARMD_BIN, reason="set ARMD_BIN to run live mock-armd CLI e2e test")
def test_cli_e2e_against_live_mock_armd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile = Path(os.environ.get("ARMD_PROFILE") or DEFAULT_B601DM_PROFILE)
    if not profile.is_file():
        pytest.skip(f"B601-DM profile not found at {profile}")

    port = _free_port()
    work = tmp_path / "armd"
    work.mkdir()
    env = dict(
        os.environ,
        PORT=str(port),
        ARMD_LOG_DIR="off",
        ARMD_BLACKBOX_DIR="off",
        ARMD_POSES=str(work / "poses.json"),
        ARMD_KEEPOUT=str(work / "keepout.json"),
    )
    log_path = work / "armd.log"
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(
            [str(ARMD_BIN), "--follower", "mock", "--config", str(profile)],
            env=env,
            cwd=work,
            stdout=log_f,
            stderr=log_f,
        )
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 15.0
            while True:
                try:
                    ArmdClient(url, timeout_sec=0.5).get_schema()
                    break
                except RebotError:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        pytest.fail(f"armd failed to start: {log_path.read_text(errors='replace')[-1500:]}")
                    time.sleep(0.1)

            with Arm(url) as arm:
                arm.home()
                arm.save_pose("scan")
                arm.park()

            placements = _write_placements(
                tmp_path / "placements.json",
                fixtures=[
                    {"id": "f0", "index": 0, "start_pose_base": {"xyz_m": [0.24, -0.08, 0.02]}, "repeats": 1},
                ],
            )
            answers = iter(["y", "y", "y", "2.4"])
            monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
            out_path = tmp_path / "live_mock_result.json"
            rc = s2r_main(
                [
                    "eval-real",
                    "--armd",
                    url,
                    "--placements",
                    str(placements),
                    "--policy",
                    "sine:1:0.03:2.0",
                    "--out",
                    str(out_path),
                    "--fps",
                    "20",
                    "--horizon-steps",
                    "10",
                    "--ramp-seconds",
                    "0.0",
                    "--yes",
                ]
            )
            assert rc == 0, f"CLI exited {rc}; armd log:\n{log_path.read_text(errors='replace')[-1500:]}"
            report = json.loads(out_path.read_text(encoding="utf-8"))
            assert report["schema"] == 1
            assert report["completed"] is True
            assert report["aborted"] is False
            assert report["device"]["follower"] == "mock"
            assert report["denominators"] == {
                "planned": 1,
                "attempted": 1,
                "evaluated": 1,
                "early_stop": 0,
                "invalid": 0,
                "aborted": 0,
            }
            assert report["summary"]["latch_rate"] == 1.0
            assert report["summary"]["success_median_xy_err_mm"] == 2.4
            assert report["trials"][0]["evidence"]["held_observation"]["captured_while_held"] is True
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
