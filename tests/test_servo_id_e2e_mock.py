"""End-to-end test for `rebot-servo-id` against live `armd --follower mock` (damiao_posvel)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

from rebot import Arm
from rebot_companion.servo_id.cli import main as servo_id_main

ARMD_BIN = Path(
    os.environ.get(
        "REBOT_SERVO_ID_TEST_ARMD_BIN",
        "/tmp/claude-1000/-home-harvest-project-rebot-companion/"
        "61d8f526-854d-4356-8ada-098dfb770ce6/scratchpad/a1/tgt/debug/armd",
    )
)
B601DM_CFG = Path(
    os.environ.get(
        "REBOT_SERVO_ID_TEST_B601DM_CFG",
        "/home/harvest/project/_worktrees/armd-jog-a1/kits/recamera-b601dm/profile/rebot-b601dm.json",
    )
)
FORBIDDEN_PORTS = {18765, 18001, 18990}


def _find_free_port(low: int = 19100, high: int = 19900) -> int:
    for port in range(low, high):
        if port in FORBIDDEN_PORTS:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free TCP port found in [{low}, {high})")


def _wait_armd_ready(port: int, proc: subprocess.Popen[bytes], timeout_s: float = 15.0) -> None:
    url = f"http://127.0.0.1:{port}/api/v1/observation/schema"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"armd exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"armd on port {port} did not become ready within {timeout_s}s")


@pytest.mark.skipif(
    not (ARMD_BIN.is_file() and B601DM_CFG.is_file()),
    reason="mock armd binary or B601-DM profile fixture not present",
)
def test_e2e_mock_damiao_posvel(tmp_path: Path) -> None:
    port = _find_free_port()
    episodes_dir = tmp_path / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    log_path = tmp_path / "armd.log"

    env = os.environ.copy()
    env["ARMD_MOCK_SERVO_MODEL"] = "damiao_posvel"

    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(
            [
                str(ARMD_BIN),
                "--follower",
                "mock",
                "--config",
                str(B601DM_CFG),
                "--port",
                str(port),
                "--episodes-dir",
                str(episodes_dir),
                "--log-dir",
                "off",
                "--blackbox-dir",
                "off",
            ],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_armd_ready(port, proc)

            # 1. With gripper still closed at rest pose, preflight must refuse without writing --out.
            refused_out = tmp_path / "refused.json"
            rc_closed = servo_id_main(["--host", f"127.0.0.1:{port}", "--out", str(refused_out)])
            assert rc_closed == 2
            assert not refused_out.exists()

            # 2. Open gripper (measured) and leave arm holding at rest pose with gripper open.
            with Arm(host="127.0.0.1", port=port, enable=True, park_on_exit=False) as arm:
                arm.gripper_open()
                time.sleep(0.2)

            # 3. Run full mock identification WITHOUT --i-am-at-the-arm (default B601-DM axes: J1,J2,J3,J4,J6).
            out_json = tmp_path / "proposal.json"
            rc = servo_id_main(
                [
                    "--host",
                    f"127.0.0.1:{port}",
                    "--settle-s",
                    "1.2",
                    "--out",
                    str(out_json),
                ]
            )
            assert rc == 0, (
                f"rebot-servo-id failed (rc={rc}); armd log:\n"
                f"{log_path.read_text(errors='replace')[-2000:]}"
            )
            assert out_json.is_file()

            report = json.loads(out_json.read_text(encoding="utf-8"))
            dump_path = os.environ.get("REBOT_SERVO_ID_E2E_DUMP")
            if dump_path:
                Path(dump_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            assert report["complete"] is True
            assert report["abort_reason"] is None
            assert report["profile_id"] == "rebot_b601dm"
            assert report["follower"] == "mock"
            # Legacy armd-jog-a1 binary writes 3-column Parquet -> timing_evidence must be marked weak.
            assert report["timing_evidence"] == "weak"

            joints = {j["joint_index"]: j for j in report["joints"]}
            assert sorted(joints) == [0, 1, 2, 3, 5]  # J5 (index 4) excluded by default; gripper (6) never tested

            expected_tau = {0: 0.70, 1: 0.70, 2: 0.70, 3: 0.185, 5: 0.185}
            for idx, true_tau in expected_tau.items():
                jr = joints[idx]
                assert jr["status"] == "identified", f"joint {idx} refused: {jr['quality_codes']}"
                assert jr["quality_codes"] == []
                assert jr["timing_evidence"] == "weak"
                assert jr["tau_s"] is not None
                assert abs(jr["tau_s"] - true_tau) / true_tau < 0.10, (
                    f"joint {idx} tau_s={jr['tau_s']} too far from true {true_tau}"
                )
                assert jr["delay_ticks"] == 0, f"joint {idx} delay_ticks={jr['delay_ticks']} != 0"
                assert jr["dead_band_rad"] is not None and jr["dead_band_rad"] < 0.002

            proposal = report["proposal"]
            assert proposal is not None
            assert proposal["baseline_source"] == "kinematics_model"
            assert proposal["timing_evidence"] == "weak"
            assert proposal["partial_axes"] is True
            assert proposal["untested_axes"] == [4]
            assert proposal["refused_axes"] == []

            jog_lag = proposal["jog_lag"]
            assert len(jog_lag["tau_s"]) == 6
            assert len(jog_lag["dead_band_rad"]) == 6
            # Untested J5 retains its existing baseline tau_s (0.185).
            assert jog_lag["tau_s"][4] == pytest.approx(proposal["existing_jog_lag"]["tau_s"][4], abs=1e-6)
            assert jog_lag["feedback_age_s"] >= proposal["existing_jog_lag"]["feedback_age_s"]
            assert len(proposal["derived_caps"]["max_velocity"]) == 6
            assert all(v is not None and v > 0 for v in proposal["derived_caps"]["max_velocity"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
