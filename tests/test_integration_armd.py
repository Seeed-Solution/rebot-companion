"""rebot.Arm against a real armd binary with the mock follower.

Runs only when ``ARMD_BIN`` points to an armd build, e.g.::

    ARMD_BIN=/path/to/target/release/armd ARMD_PROFILE=/path/to/rebot-b601dm.json \
        uv run pytest tests/test_integration_armd.py

``ARMD_PROFILE`` (the B601-DM profile, 7 joints with kinematics) defaults to
``../rebot-armd-public/kits/recamera-b601dm/profile/rebot-b601dm.json``. Without it the mock
follower uses a generic 6-joint profile without Cartesian actions.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

import pytest

from rebot import Arm, ArmCommandRejected, ArmdClient, DetectorUnavailable, RebotError, UnsupportedError

ARMD_BIN = os.environ.get("ARMD_BIN")
pytestmark = pytest.mark.skipif(not ARMD_BIN, reason="set ARMD_BIN to an armd binary to run")

DEFAULT_PROFILE = (
    Path(__file__).resolve().parents[2] / "rebot-armd-public/kits/recamera-b601dm/profile/rebot-b601dm.json"
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def armd_url(tmp_path_factory):
    profile = Path(os.environ.get("ARMD_PROFILE") or DEFAULT_PROFILE)
    if not profile.is_file():
        pytest.skip(f"B601-DM profile not found at {profile}; set ARMD_PROFILE")
    work = tmp_path_factory.mktemp("armd")
    port = _free_port()
    env = dict(
        os.environ,
        PORT=str(port),
        ARMD_LOG_DIR="off",
        ARMD_BLACKBOX_DIR="off",
        ARMD_GRASP_SETUP=str(work / "grasp_setup.json"),
        ARMD_POSES=str(work / "poses.json"),
        ARMD_KEEPOUT=str(work / "keepout.json"),
        ARMD_DETECTOR_URL="http://127.0.0.1:9",  # nothing listens: detections fail deterministically
    )
    log = open(work / "armd.log", "wb")
    proc = subprocess.Popen(
        [ARMD_BIN, "--follower", "mock", "--config", str(profile)], env=env, cwd=work, stdout=log, stderr=log
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 15
    while True:
        try:
            ArmdClient(url, timeout_sec=0.5).get_schema()
            break
        except RebotError:
            if proc.poll() is not None or time.monotonic() > deadline:
                proc.kill()
                pytest.fail(f"armd did not start; log: {(work / 'armd.log').read_text()[-2000:]}")
            time.sleep(0.2)
    yield url
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
    log.close()


def _home_tcp() -> list[float]:
    from rebot_companion import kinematics  # host FK (numpy); only to pick a reachable target

    home = [0.0, 0.0, 0.0, 0.0, 0.0, 1.5707963, 0.0]
    return [float(v) for v in kinematics.tcp_pose_from_joints(home).translation]


def test_connect_enable_move_home_park_release(armd_url):
    schema = ArmdClient(armd_url).get_schema()
    print(f"\narmd capabilities version {schema.capabilities_version}, dof {schema.dof}")
    with Arm(armd_url) as arm:
        obs = arm.state()
        print(f"connected: {obs.safety_state}, torqued={obs.is_torqued}, ws={arm.session.ws_url}")
        assert obs.is_operational and obs.is_torqued
        x, y, z = _home_tcp()
        # up and sideways from home: home is the folded rest pose, and 3 cm lower puts link4 into
        # base_link (armd self-collision check: -0.003 m), so a downward step is refused
        target = (round(x, 3), round(y + 0.03, 3), round(z + 0.03, 3))
        res = arm.move_to(target, speed=0.1)
        print(f"move_to {target}: {res.action.state} in {res.duration_s:.2f}s")
        assert res.ok and res.action.kind == "move_to"
        res = arm.home()
        print(f"home: {res.action.state if res.action else 'done'} in {res.duration_s:.2f}s")
        assert res.ok
        res = arm.park()
        print(f"park: {res.action.state if res.action else 'done'}, torqued={arm.state().is_torqued}")
        assert not arm.state().is_torqued
    print(f"exit: {arm.exit_outcome}")
    obs = ArmdClient(armd_url).get_observation()
    assert not obs.is_torqued
    raw = ArmdClient(armd_url)._get("/api/v1/observation")
    print(f"after release: safety_state={obs.safety_state}, lease_holder={raw.get('lease_holder')}")
    assert raw.get("lease_holder") in (None, {}, "")


def test_errors_are_readable(armd_url):
    with Arm(armd_url) as arm:
        with pytest.raises(ArmCommandRejected) as info:
            arm.move_to((0.9, 0.0, 0.1))
        print(f"\nunreachable: {info.value}")
        assert info.value.code in ("IK_UNREACHABLE", "IK_BRANCH_FLIP", "WORKSPACE_VIOLATION")
        assert "(0.9, 0, 0.1)" in str(info.value)
        with pytest.raises(DetectorUnavailable) as det:
            arm.detect("cup")
        print(f"detect: {det.value}")
        if not arm.schema.has("poses"):
            with pytest.raises(UnsupportedError) as uns:
                arm.poses()
            print(f"poses: {uns.value}")
        else:
            arm.save_pose("it_pose")
            assert "it_pose" in [p["name"] for p in arm.poses()]
            arm.move_to_pose("it_pose")
            arm.delete_pose("it_pose")


def test_exit_parks_a_torqued_arm(armd_url):
    with Arm(armd_url) as arm:
        arm.move_relative(dz=0.02)
        assert arm.state().is_torqued
    print(f"\nexit: {arm.exit_outcome}")
    assert arm.exit_outcome == "parked (torque off)"
    assert not ArmdClient(armd_url).get_observation().is_torqued


def test_yaw_outward_fixes_the_off_axis_sequence(armd_url):
    """B601-DM: yaw 0 at (0.18, 0.10, 0.30) ends twisted and the move to y = -0.10 flips;
    yaw="outward" reaches every point with J1 at atan2(y, x)."""
    import math

    if not ArmdClient(armd_url).get_schema().capabilities.get("yaw_outward"):
        pytest.skip("armd without capability yaw_outward")
    rpy = (0.0, math.radians(40), 0.0)
    with Arm(armd_url) as arm:
        arm.home()
        arm.move_to((0.18, 0.10, 0.30), rpy=rpy)
        j1 = arm.state().positions[0]
        print(f"\nyaw 0 at (0.18, 0.10, 0.30): J1 {j1:.3f} (atan2 {math.atan2(0.10, 0.18):.3f})")
        with pytest.raises(ArmCommandRejected) as info:
            arm.move_to((0.18, -0.10, 0.30), rpy=rpy)
        print(f"yaw 0 to (0.18, -0.10, 0.30): {info.value}")
        assert info.value.code == "IK_BRANCH_FLIP" and 'yaw="outward"' in str(info.value)
        arm.home()
        for y in (0.10, -0.10, 0.0, 0.10):
            res = arm.move_to((0.18, y, 0.30), rpy=rpy, yaw="outward")
            j1 = arm.state().positions[0]
            print(f'yaw="outward" to (0.18, {y}, 0.30): {res.action.state}, J1 {j1:.3f}')
            assert res.ok and abs(j1 - math.atan2(y, 0.18)) < 0.03


def test_path_joint_reaches_a_sweep_pose_the_straight_line_refuses(armd_url):
    """B601-DM: from the joints the real camera sweep recorded at pose 5 (2026-11-21), the straight
    line to (0.217, -0.038, 0.30) pitch 35° yaw outward is refused with IK_BRANCH_FLIP and the path
    hint; path="joint" reaches the pose."""
    import math

    if not ArmdClient(armd_url).get_schema().capabilities.get("move_path_joint"):
        pytest.skip("armd without capability move_path_joint")
    q5 = [-0.21095562, -1.4457922, -2.2911425, 1.9405661, 0.017929077, -0.029373169, 0.0]
    target, rpy = (0.217, -0.038, 0.30), (0.0, math.radians(35), 0.0)
    with Arm(armd_url) as arm:
        arm.home()
        arm.move_joints(q5)
        with pytest.raises(ArmCommandRejected) as info:
            arm.move_to(target, rpy=rpy, yaw="outward")
        print(f"\nstraight line from sweep pose 5: {info.value}")
        assert info.value.code == "IK_BRANCH_FLIP" and 'path="joint" reaches it' in str(info.value)
        res = arm.move_to(target, rpy=rpy, yaw="outward", path="joint", speed_scale=1.0)
        tcp = arm.state().tcp
        err = math.dist(tcp.xyz_m, target)
        print(f'path="joint": {res.action.state} ({res.action.kind}), TCP {tcp.xyz_m}, error {err * 1000:.2f} mm')
        assert res.ok and res.action.kind == "move_to" and err < 2e-3
        assert tcp.rpy_rad[1] == pytest.approx(rpy[1], abs=0.01)
        assert tcp.rpy_rad[2] == pytest.approx(math.atan2(target[1], target[0]), abs=0.01)
