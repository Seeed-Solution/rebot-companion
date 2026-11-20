"""Unit tests for P1a operator authentication, expected_revision concurrency control, and maintenance tools."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import pytest
from fake_armd import FakeArmd
from http_mock import MockTransport
from websockets.sync.server import serve

from rebot import Arm, ArmCommandRejected, ArmdClient, LeaseError
from rebot_companion.deploy_profile import DEPLOY_PROFILE_FORMAT, apply_deploy_profile
from rebot_companion.gripper_calib import main as gripper_calib_main
from rebot_companion.mcp_server import HINTS, Controller, build_server, map_exception
from rebot_companion.scenes.cli import main as scenes_cli_main
from rebot_companion.snapshot import DetectionClient, VideoGrabber


@pytest.fixture
def auth_armd():
    fake = FakeArmd(operator_pin="1234")
    fake.devplat = True
    server = serve(fake.handler, "127.0.0.1", 0)
    port = server.socket.getsockname()[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=fake.run_ticker, daemon=True).start()
    fake.url = f"http://127.0.0.1:{port}"
    fake.transport = MockTransport(fake.rest)
    fake.client = ArmdClient(fake.url, transport=fake.transport)
    yield fake
    fake.stop()
    server.shutdown()


# ---------------------------------------------------------------------------
# 1. ArmdClient / ArmSession / Arm operator auth & Bearer propagation
# ---------------------------------------------------------------------------


def test_operator_auth_lifecycle_and_ws_enforcement(auth_armd):
    client = auth_armd.client

    st0 = client.auth_status()
    assert st0 == {"auth_enforced": True, "role": "program", "expires_in_s": None}

    # Wrong PIN fails with INVALID_PIN
    with pytest.raises(ArmCommandRejected) as bad_pin:
        client.unlock_operator("wrong")
    assert bad_pin.value.code == "INVALID_PIN"
    assert client.operator_token is None

    # Program session: normal motion allowed, safety config & force=True denied
    box = {"name": "wall", "min_m": [0.2, -0.1, 0.0], "max_m": [0.3, 0.1, 0.2]}
    with client.session(client_id="prog") as s:
        s.torque(True)
        with pytest.raises(ArmCommandRejected) as exc_ko:
            s.set_keepout([box])
        assert exc_ko.value.code == "OPERATOR_REQUIRED"

        with pytest.raises(ArmCommandRejected) as exc_col:
            s.set_collision_guard(enabled=True, sensitivity="low")
        assert exc_col.value.code == "OPERATOR_REQUIRED"

        # Another program session trying force=True is denied with OPERATOR_REQUIRED
        c2 = ArmdClient(auth_armd.url, transport=auth_armd.transport)
        with pytest.raises(LeaseError) as exc_force:
            c2.session(client_id="preemptor", force=True).open()
        assert exc_force.value.code == "OPERATOR_REQUIRED"
        assert exc_force.value.reason == "OPERATOR_REQUIRED"

        s.unload()

    # Unlock operator -> token stored on client and propagated via Bearer header on HTTP & WS
    unlocked = client.unlock_operator("1234")
    assert unlocked["role"] == "operator"
    assert isinstance(unlocked["token"], str) and unlocked["token"]
    assert client.operator_token == unlocked["token"]

    st1 = client.auth_status()
    assert st1["auth_enforced"] is True
    assert st1["role"] == "operator"
    assert isinstance(st1["expires_in_s"], int) and st1["expires_in_s"] > 0

    with client.session(client_id="op") as s:
        ack_ko = s.set_keepout([box])
        assert ack_ko["revision"] == 2
        ack_col = s.set_collision_guard(enabled=True, sensitivity="high")
        assert ack_col["revision"] == 2
        assert auth_armd.keepout == [box]
        assert auth_armd.collision_cfg == {"enabled": True, "sensitivity": "high"}

        # Operator can force=True preempt an existing holder
        op2 = ArmdClient(auth_armd.url, transport=auth_armd.transport, operator_token=client.operator_token)
        with op2.session(client_id="op2", force=True) as s2:
            assert s2.has_lease

    # Lock operator revokes token and clears client.operator_token
    locked = client.lock_operator()
    assert locked == {"role": "program"}
    assert client.operator_token is None
    assert client.auth_status()["role"] == "program"

    with client.session(client_id="after-lock") as s:
        with pytest.raises(ArmCommandRejected) as exc_after:
            s.set_keepout([])
        assert exc_after.value.code == "OPERATOR_REQUIRED"


def test_operator_token_env_fallback_and_arm_facade(auth_armd, monkeypatch):
    # Obtain a valid token via a temporary client
    tmp_client = ArmdClient(auth_armd.url, transport=auth_armd.transport)
    token = tmp_client.unlock_operator("1234")["token"]

    monkeypatch.setenv("REBOT_OPERATOR_TOKEN", token)
    c_env = ArmdClient(auth_armd.url, transport=auth_armd.transport)
    assert c_env.operator_token == token
    assert c_env.auth_status()["role"] == "operator"

    # Arm(..., operator_token=...) passes token through to ArmdClient & ArmSession
    monkeypatch.delenv("REBOT_OPERATOR_TOKEN", raising=False)
    with Arm(auth_armd.url, transport=auth_armd.transport, operator_token=token) as arm:
        cfg = arm.set_collision_guard(enabled=True, sensitivity="low", expected_revision=1)
        assert cfg["enabled"] is True
        assert cfg["revision"] == 2


def test_arm_recover_does_not_retry_operator_or_revision_errors(auth_armd):
    from rebot.arm import _HINTS

    for code in ("OPERATOR_REQUIRED", "POLICY_REVISION_MISMATCH", "PERSIST_FAILED", "SAFETY_PROFILE_INCOMPLETE"):
        assert code in _HINTS

    with Arm(auth_armd.url, transport=auth_armd.transport, park_on_exit=False) as arm:
        auth_armd.trigger_fault("WatchdogTimeout")
        import time

        time.sleep(0.2)
        with pytest.raises(ArmCommandRejected) as exc:
            arm.recover(max_attempts=3)
        assert exc.value.code == "OPERATOR_REQUIRED"
        # Must NOT retry 3 times
        assert auth_armd.commands.count("/api/v1/safety/clear_fault") == 1


# ---------------------------------------------------------------------------
# 2. expected_revision matching, mismatch, and omission when None
# ---------------------------------------------------------------------------


def test_expected_revision_match_mismatch_and_omission(armd):
    armd.devplat = True
    armd.revisions_enabled = True
    sent_bodies: list[tuple[str, dict]] = []
    orig_execute = armd.execute

    def spy_execute(path, body, conn=None):
        sent_bodies.append((path, dict(body)))
        return orig_execute(path, body, conn=conn)

    armd.execute = spy_execute

    with armd.client.session(client_id="rev") as s:
        # 1. None: the current revision is read from the store and sent
        ack0 = s.set_keepout([{"name": "b0", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.1, 0.1]}])
        assert sent_bodies[-1][1]["expected_revision"] == 1  # None: the SDK sends the store's current revision
        assert ack0["revision"] == 2

        # 2. Keepout match & mismatch
        ack1 = s.set_keepout(
            [{"name": "b1", "min_m": [0.0, 0.0, 0.0], "max_m": [0.2, 0.2, 0.2]}],
            expected_revision=2,
        )
        assert sent_bodies[-1][1]["expected_revision"] == 2
        assert ack1["revision"] == 3

        with pytest.raises(ArmCommandRejected) as exc_ko:
            s.set_keepout([], expected_revision=2)
        assert exc_ko.value.code == "POLICY_REVISION_MISMATCH"

        # 3. Collision guard match & mismatch
        cur_col = armd.client.get_collision_guard()
        assert cur_col["revision"] == 1
        ack_col = s.set_collision_guard(enabled=True, sensitivity="high", expected_revision=1)
        assert ack_col["revision"] == 2
        with pytest.raises(ArmCommandRejected) as exc_col:
            s.set_collision_guard(enabled=False, expected_revision=1)
        assert exc_col.value.code == "POLICY_REVISION_MISMATCH"

        # 4. Gripper calibration match & mismatch
        cur_cal = armd.client.get_gripper_calibration()
        assert cur_cal["revision"] == 1
        ack_cal = s.set_gripper_calibration(points=[[-5.7, 0.08], [0.0, 0.0]], offset_rad=0.01, expected_revision=1)
        assert ack_cal["revision"] == 2
        with pytest.raises(ArmCommandRejected) as exc_cal:
            s.set_gripper_calibration(offset_rad=0.02, expected_revision=1)
        assert exc_cal.value.code == "POLICY_REVISION_MISMATCH"

        # 5. Poses GET exposes revision; save_pose / delete_pose send the current one when None, check it when set
        poses_state0 = armd.client.get_poses_state()
        assert poses_state0 == {"poses": [], "revision": 1}
        poses0 = armd.client.get_poses()
        assert poses0 == []
        assert isinstance(poses0, list)
        assert poses0.revision == 1

        ack_p0 = s.save_pose("pose_compat", [0.1, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0])
        assert sent_bodies[-1][1]["expected_revision"] == 1  # None: the SDK sends the store's current revision
        assert ack_p0["revision"] == 2

        ack_p1 = s.save_pose("pose_rev", [0.2, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0], expected_revision=2)
        assert sent_bodies[-1][1]["expected_revision"] == 2
        assert ack_p1["revision"] == 3

        with pytest.raises(ArmCommandRejected) as exc_pose_save:
            s.save_pose("pose_stale", [0.3, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0], expected_revision=2)
        assert exc_pose_save.value.code == "POLICY_REVISION_MISMATCH"
        assert exc_pose_save.value.raw.get("current_revision") == 3

        ack_d0 = s.delete_pose("pose_compat")
        assert sent_bodies[-1][1]["expected_revision"] == 3  # None: the SDK sends the store's current revision
        assert ack_d0["revision"] == 4

        with pytest.raises(ArmCommandRejected) as exc_pose_del:
            s.delete_pose("pose_rev", expected_revision=3)
        assert exc_pose_del.value.code == "POLICY_REVISION_MISMATCH"
        assert exc_pose_del.value.raw.get("current_revision") == 4
        assert "pose_rev" in armd.poses

        ack_d1 = s.delete_pose("pose_rev", expected_revision=4)
        assert sent_bodies[-1][1]["expected_revision"] == 4
        assert ack_d1["revision"] == 5

        with pytest.raises(ValueError, match="expected_revision"):
            s.save_pose("bad_rev", [0.0] * 7, expected_revision=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="expected_revision"):
            s.delete_pose("bad_rev", expected_revision=True)  # type: ignore[arg-type]


def test_arm_facade_poses_revision_and_passthrough(auth_armd):
    token = auth_armd.client.unlock_operator("1234")["token"]
    sent_bodies: list[tuple[str, dict]] = []
    orig_execute = auth_armd.execute

    def spy_execute(path, body, conn=None):
        sent_bodies.append((path, dict(body)))
        return orig_execute(path, body, conn=conn)

    auth_armd.execute = spy_execute

    with Arm(auth_armd.url, transport=auth_armd.transport, operator_token=token) as arm:
        initial = arm.poses()
        assert initial == []
        assert initial.revision == 1

        arm.save_pose("p_compat", [0.1, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0])
        assert sent_bodies[-1][0] == "/api/v1/poses/save"
        assert sent_bodies[-1][1]["expected_revision"] == 1  # None: the SDK sends the store's current revision

        after_compat = arm.poses()
        assert after_compat.revision == 2
        assert [p["name"] for p in after_compat] == ["p_compat"]

        arm.save_pose("p_checked", [0.2, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0], expected_revision=2)
        assert sent_bodies[-1][0] == "/api/v1/poses/save"
        assert sent_bodies[-1][1]["expected_revision"] == 2

        with pytest.raises(ArmCommandRejected) as exc_save:
            arm.save_pose("p_stale", [0.3, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0], expected_revision=2)
        assert exc_save.value.code == "POLICY_REVISION_MISMATCH"

        arm.delete_pose("p_compat")
        assert sent_bodies[-1][0] == "/api/v1/poses/delete"
        assert sent_bodies[-1][1]["expected_revision"] == 3  # None: the SDK sends the store's current revision

        arm.delete_pose("p_checked", expected_revision=4)
        assert sent_bodies[-1][0] == "/api/v1/poses/delete"
        assert sent_bodies[-1][1]["expected_revision"] == 4
        assert arm.poses().revision == 5


# ---------------------------------------------------------------------------
# 3. deploy_profile & rebot-scene apply-profile
# ---------------------------------------------------------------------------


def _sample_profile() -> dict:
    return {
        "format": DEPLOY_PROFILE_FORMAT,
        "robot": "b601dm",
        "scene_id": "pcb_inspection",
        "tool_id": "suction",
        "poses": {"pose_a": [0.1, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0]},
        "keepout_boxes": [{"name": "new_box", "min_m": [0.2, 0.2, 0.0], "max_m": [0.3, 0.3, 0.1]}],
        "motion": {"speed_scale": 0.3},
        "safety": {"collision_guard_enabled": True, "collision_sensitivity": "high"},
    }


def test_deploy_profile_with_operator_pin_and_revisions(auth_armd, tmp_path: Path):
    profile_path = tmp_path / "prof.json"
    profile_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")

    # Without operator_pin -> fails with OPERATOR_REQUIRED
    with pytest.raises(RuntimeError, match="OPERATOR_REQUIRED"):
        apply_deploy_profile(
            profile_path,
            client=auth_armd.client,
            apply_changes=True,
            backup_path=tmp_path / "b1.json",
        )

    # With operator_pin -> unlocks, applies keepout + poses + collision guard with revisions
    res = apply_deploy_profile(
        profile_path,
        client=auth_armd.client,
        apply_changes=True,
        apply_collision_guard=True,
        operator_pin="1234",
        backup_path=tmp_path / "b2.json",
    )
    assert res["applied"] is True
    assert auth_armd.keepout_revision == 2
    assert auth_armd.collision_revision == 2
    assert auth_armd.collision_cfg == {"enabled": True, "sensitivity": "high"}
    assert "pose_a" in auth_armd.poses


def test_deploy_profile_rollback_uses_updated_revision(auth_armd, tmp_path: Path, monkeypatch):
    from rebot.client import ArmSession

    auth_armd.keepout = [{"name": "prior_box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.1, 0.1]}]
    profile_path = tmp_path / "prof_rb.json"
    prof = _sample_profile()
    prof["poses"] = {"pose_ok": [0.1] * 7, "pose_fail": [0.2] * 7}
    profile_path.write_text(json.dumps(prof), encoding="utf-8")

    orig_save_pose = ArmSession.save_pose

    def failing_save_pose(self, name, positions=None, expected_revision=None):
        if name == "pose_fail":
            raise RuntimeError("boom on pose_fail")
        return orig_save_pose(self, name, positions, expected_revision=expected_revision)

    monkeypatch.setattr(ArmSession, "save_pose", failing_save_pose)

    with pytest.raises(RuntimeError) as exc_info:
        apply_deploy_profile(
            profile_path,
            client=auth_armd.client,
            apply_changes=True,
            operator_pin="1234",
            backup_path=tmp_path / "backup.json",
        )
    msg = str(exc_info.value)
    assert "rollback=success" in msg
    assert "keepout_restored" in msg
    # Keepout mutated (rev 1 -> 2) and rolled back with expected_revision=2 (rev 2 -> 3)
    assert auth_armd.keepout_revision == 3
    assert auth_armd.keepout[0]["name"] == "prior_box"


def test_deploy_profile_rollback_logs_concurrent_revision_conflict(auth_armd, tmp_path: Path, monkeypatch, caplog):
    from rebot.client import ArmSession

    auth_armd.keepout = [{"name": "prior_box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.1, 0.1]}]
    profile_path = tmp_path / "prof_conflict.json"
    prof = _sample_profile()
    profile_path.write_text(json.dumps(prof), encoding="utf-8")

    def bump_keepout_and_fail(self, name, positions=None, expected_revision=None):
        # Simulate another operator bumping keepout revision before rollback runs
        with auth_armd.lock:
            auth_armd.keepout = [{"name": "concurrent_box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.4, 0.4, 0.4]}]
            auth_armd.keepout_revision += 1
        raise RuntimeError("mid-mutation failure")

    monkeypatch.setattr(ArmSession, "save_pose", bump_keepout_and_fail)

    with caplog.at_level(logging.WARNING, logger="rebot_companion.deploy_profile"):
        with pytest.raises(RuntimeError) as exc_info:
            apply_deploy_profile(
                profile_path,
                client=auth_armd.client,
                apply_changes=True,
                operator_pin="1234",
                backup_path=tmp_path / "backup_conflict.json",
            )
    assert "keepout_restore_conflict(POLICY_REVISION_MISMATCH" in str(exc_info.value)
    assert any("modified concurrently before rollback" in rec.message for rec in caplog.records)
    # Concurrent edit was NOT silently overwritten!
    assert auth_armd.keepout[0]["name"] == "concurrent_box"


def test_scenes_cli_apply_profile_operator_pin(tmp_path: Path, monkeypatch):
    profile_path = tmp_path / "cli_prof.json"
    profile_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")
    captured: dict = {}

    def fake_apply(profile, **kwargs):
        captured["profile"] = profile
        captured.update(kwargs)
        return {"applied": True}

    monkeypatch.setattr("rebot_companion.deploy_profile.apply_deploy_profile", fake_apply)
    rc = scenes_cli_main(["apply-profile", str(profile_path), "--yes", "--operator-pin", "9999"])
    assert rc == 0
    assert captured["operator_pin"] == "9999"
    assert captured["apply_changes"] is True


# ---------------------------------------------------------------------------
# 4. gripper_calib with operator auth & expected_revision
# ---------------------------------------------------------------------------


def test_gripper_calib_with_operator_pin_and_revisions(auth_armd, monkeypatch, capsys):
    auth_armd.gripper_zero_cap = True
    # Note: gripper_calib_main creates its own ArmdClient(url) & Arm(host=...), which use socket transport!
    # auth_armd listens on a real WS port; REST goes through http_mock unless _http.default_transport is patched.
    from rebot import _http

    monkeypatch.setattr(_http, "default_transport", auth_armd.transport)

    sent_calib_bodies: list[dict] = []
    orig_execute = auth_armd.execute

    def spy_execute(path, body, conn=None):
        if path == "/api/v1/gripper/calibration":
            sent_calib_bodies.append(dict(body))
        return orig_execute(path, body, conn=conn)

    auth_armd.execute = spy_execute

    inputs = iter(["y", "y", "80.0", "0.0", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    rc = gripper_calib_main(["--host", auth_armd.url, "--points", "2", "--operator-pin", "1234"])
    assert rc == 0
    assert len(sent_calib_bodies) == 2
    # Write 1 (offset) used revision 1; Write 2 (points + offset) used updated revision 2!
    assert sent_calib_bodies[0]["expected_revision"] == 1
    assert sent_calib_bodies[1]["expected_revision"] == 2
    assert auth_armd.gripper_calib_revision == 3


def test_gripper_calib_reports_operator_required_and_revision_mismatch(auth_armd, monkeypatch, capsys):
    from rebot import _http

    monkeypatch.setattr(_http, "default_transport", auth_armd.transport)

    # 1. Without --operator-pin or REBOT_OPERATOR_TOKEN -> prints OPERATOR_REQUIRED message
    inputs1 = iter(["y", "80.0", "0.0", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs1))
    rc1 = gripper_calib_main(["--host", auth_armd.url, "--points", "2"])
    assert rc1 == 1
    out1 = capsys.readouterr().out
    assert "OPERATOR_REQUIRED" in out1
    assert "--operator-pin" in out1

    # 2. Concurrent modification before write -> prints POLICY_REVISION_MISMATCH message
    token = auth_armd.client.unlock_operator("1234")["token"]
    monkeypatch.setenv("REBOT_OPERATOR_TOKEN", token)

    def bump_before_confirm(prompt=""):
        if "Store this calibration?" in prompt:
            with auth_armd.lock:
                auth_armd.gripper_calib_revision += 1
            return "y"
        return next(inputs2)

    inputs2 = iter(["y", "80.0", "0.0"])
    monkeypatch.setattr("builtins.input", bump_before_confirm)
    rc2 = gripper_calib_main(["--host", auth_armd.url, "--points", "2"])
    assert rc2 == 1
    out2 = capsys.readouterr().out
    assert "POLICY_REVISION_MISMATCH" in out2


# ---------------------------------------------------------------------------
# 5. mcp_server hints, operator_token wiring, and expected_revision
# ---------------------------------------------------------------------------


def test_mcp_server_hints_and_exception_mapping():
    for code in ("OPERATOR_REQUIRED", "POLICY_REVISION_MISMATCH", "PERSIST_FAILED", "SAFETY_PROFILE_INCOMPLETE"):
        assert code in HINTS
        fail = map_exception(ArmCommandRejected({"code": code, "message": "err"}))
        assert fail is not None
        assert fail.code == code
        assert fail.hint == HINTS[code]

    op_lease = map_exception(LeaseError("need op", reason="OPERATOR_REQUIRED"))
    assert op_lease is not None
    assert op_lease.code == "OPERATOR_REQUIRED"
    assert op_lease.hint == HINTS["OPERATOR_REQUIRED"]


@pytest.mark.asyncio
async def test_mcp_server_operator_token_and_expected_revision(auth_armd, monkeypatch):
    from mcp import Client
    from test_mcp_server import detector_transport
    from test_snapshot import FakeCamera, load_messages

    cam = FakeCamera(load_messages(), repeat=True)
    cam_srv = serve(cam.handler, "127.0.0.1", 0)
    threading.Thread(target=cam_srv.serve_forever, daemon=True).start()
    cam_url = f"ws://127.0.0.1:{cam_srv.socket.getsockname()[1]}/"
    try:
        # Without operator token: set_keepout returns OPERATOR_REQUIRED with hint
        ctrl_prog = Controller(
            ArmdClient(auth_armd.url, transport=auth_armd.transport),
            VideoGrabber(cam_url, backend="auto"),
            DetectionClient(auth_armd.url, transport=detector_transport()),
            allow_safety_config=True,
        )
        ctrl_prog.start()
        try:
            async with Client(build_server(ctrl_prog)) as c:
                res = await c.call_tool(
                    "set_keepout",
                    {"boxes": [{"name": "b", "min_m": [0, 0, 0], "max_m": [0.1, 0.1, 0.1]}]},
                )
                assert res.is_error
                payload = json.loads(res.content[-1].text)
                assert payload["code"] == "OPERATOR_REQUIRED"
                assert "--operator-token" in payload["hint"]
        finally:
            ctrl_prog.shutdown()

        # With operator_token: set_keepout & set_collision_guard pass expected_revision and succeed
        token = auth_armd.client.unlock_operator("1234")["token"]
        sent_paths_bodies: list[tuple[str, dict]] = []
        orig_execute = auth_armd.execute

        def spy_execute(path, body, conn=None):
            sent_paths_bodies.append((path, dict(body)))
            return orig_execute(path, body, conn=conn)

        auth_armd.execute = spy_execute

        ctrl_op = Controller(
            ArmdClient(auth_armd.url, transport=auth_armd.transport),
            VideoGrabber(cam_url, backend="auto"),
            DetectionClient(auth_armd.url, transport=detector_transport()),
            allow_safety_config=True,
            operator_token=token,
        )
        ctrl_op.start()
        try:
            async with Client(build_server(ctrl_op)) as c:
                res_ko = await c.call_tool(
                    "set_keepout",
                    {"boxes": [{"name": "b", "min_m": [0, 0, 0], "max_m": [0.1, 0.1, 0.1]}]},
                )
                assert not res_ko.is_error
                ko_data = json.loads(res_ko.content[-1].text)
                assert ko_data["revision"] == 2
                assert any(
                    p == "/api/v1/workspace/keepout" and b.get("expected_revision") == 1
                    for p, b in sent_paths_bodies
                )

                res_col = await c.call_tool("set_collision_guard", {"enabled": True, "sensitivity": "high"})
                assert not res_col.is_error
                col_data = json.loads(res_col.content[-1].text)
                assert col_data["revision"] == 2
                assert any(
                    p == "/api/v1/safety/collision" and b.get("expected_revision") == 1
                    for p, b in sent_paths_bodies
                )
        finally:
            ctrl_op.shutdown()
    finally:
        cam.stopped.set()
        cam_srv.shutdown()


def test_mcp_server_cli_operator_token_wiring(monkeypatch):
    from rebot_companion import mcp_server as mod

    seen: list[tuple[str | None, bool]] = []

    def fake_build_server(ctrl, allow_clear_fault=False, allow_preempt=False, allow_safety_config=None):
        seen.append((ctrl.client.operator_token, ctrl.client.allow_insecure_operator_auth))

        class _DummyServer:
            def run(self, _transport):
                return None

        return _DummyServer()

    monkeypatch.setattr(mod.Controller, "start", lambda self: None)
    monkeypatch.setattr(mod.Controller, "shutdown", lambda self, exc=None: None)
    monkeypatch.setattr(mod, "build_server", fake_build_server)

    monkeypatch.delenv("REBOT_OPERATOR_TOKEN", raising=False)
    monkeypatch.delenv("REBOT_ALLOW_INSECURE_OPERATOR_AUTH", raising=False)
    mod.main(["--operator-token", "cli-tok"])
    monkeypatch.setenv("REBOT_OPERATOR_TOKEN", "env-tok")
    mod.main(["--allow-insecure-auth"])
    assert seen == [("cli-tok", False), ("env-tok", True)]


# ---------------------------------------------------------------------------
# 6. Round-1 Codex fixes regression tests
# ---------------------------------------------------------------------------


def test_loopback_helper_and_plaintext_non_loopback_auth_guard(auth_armd, monkeypatch):
    from rebot import RebotError, _ws
    from rebot.client import _is_loopback_url

    assert _is_loopback_url("http://127.0.0.1:8765") is True
    assert _is_loopback_url("http://localhost:8765") is True
    assert _is_loopback_url("http://[::1]:8765") is True
    assert _is_loopback_url("ws://[::1]:8765/api/v1/ws") is True
    assert _is_loopback_url("http://192.168.42.1:8765") is False
    assert _is_loopback_url("ws://192.168.42.1:8765/api/v1/ws") is False
    assert _is_loopback_url("http://robot.local:8765") is False

    monkeypatch.delenv("REBOT_ALLOW_INSECURE_OPERATOR_AUTH", raising=False)
    monkeypatch.delenv("REBOT_OPERATOR_TOKEN", raising=False)

    # 1. Plaintext non-loopback refuses unlock_operator and Bearer auth by default
    sent_requests: list[tuple] = []

    def spy_transport(method, url, body, headers, timeout):
        sent_requests.append((method, url, headers))
        return auth_armd.transport(method, url, body, headers, timeout)

    remote = ArmdClient("http://192.168.42.1:8765", transport=spy_transport)
    # Unauthenticated GET works without opt-in flag
    assert remote.auth_status()["role"] == "program"
    sent_requests.clear()

    with pytest.raises(RebotError) as exc_unlock:
        remote.unlock_operator("1234")
    assert exc_unlock.value.code == "INSECURE_TRANSPORT"
    assert sent_requests == []  # never transmitted PIN

    remote_tok = ArmdClient("http://192.168.42.1:8765", transport=spy_transport, operator_token="tok-1")
    with pytest.raises(RebotError) as exc_req:
        remote_tok.auth_status()
    assert exc_req.value.code == "INSECURE_TRANSPORT"
    assert sent_requests == []  # never transmitted Bearer token

    with pytest.raises(RebotError) as exc_ws:
        remote_tok.session().open()
    assert exc_ws.value.code == "INSECURE_TRANSPORT"

    with pytest.raises(RebotError) as exc_arm:
        Arm("http://192.168.42.1:8765", transport=spy_transport, operator_token="tok-1")
    assert exc_arm.value.code == "INSECURE_TRANSPORT"

    # 2. Opt-in allow_insecure_operator_auth=True (or env var) allows plaintext non-loopback
    remote_allowed = ArmdClient(
        "http://192.168.42.1:8765",
        transport=spy_transport,
        allow_insecure_operator_auth=True,
    )
    unlocked = remote_allowed.unlock_operator("1234")
    assert unlocked["role"] == "operator"
    assert remote_allowed.auth_status()["role"] == "operator"

    monkeypatch.setenv("REBOT_ALLOW_INSECURE_OPERATOR_AUTH", "1")
    remote_env = ArmdClient("http://192.168.42.1:8765", transport=spy_transport, operator_token=unlocked["token"])
    assert remote_env.allow_insecure_operator_auth is True
    assert remote_env.auth_status()["role"] == "operator"
    monkeypatch.delenv("REBOT_ALLOW_INSECURE_OPERATOR_AUTH", raising=False)

    # 3. Loopback (127.0.0.1, localhost, [::1]) works without flag
    for lb_url in (auth_armd.url, "http://localhost:8765", "http://[::1]:8765"):
        c_lb = ArmdClient(lb_url, transport=auth_armd.transport)
        assert c_lb.unlock_operator("1234")["role"] == "operator"
        assert c_lb.auth_status()["role"] == "operator"

    # 4. https:// and wss:// work without allow_insecure_operator_auth
    c_tls = ArmdClient("https://192.168.42.1:8443", transport=auth_armd.transport)
    assert c_tls.unlock_operator("1234")["role"] == "operator"
    assert c_tls.auth_status()["role"] == "operator"
    s_tls = c_tls.session()
    assert s_tls.ws_url == "wss://192.168.42.1:8443/api/v1/ws"

    ws_urls_seen: list[str] = []

    def fake_ws_connect(url, **kw):
        ws_urls_seen.append(url)
        raise RuntimeError("stop after checking wss url + auth header")

    monkeypatch.setattr(_ws, "connect", fake_ws_connect)
    with pytest.raises(Exception, match="stop after checking wss url"):
        s_tls.open()
    assert ws_urls_seen == ["wss://192.168.42.1:8443/api/v1/ws"]


def test_deploy_profile_unknown_outcome_before_ack(auth_armd, tmp_path: Path, monkeypatch):
    from rebot.client import ArmConnectionError, ArmSession

    auth_armd.keepout = [{"name": "prior_box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.1, 0.1]}]
    profile_path = tmp_path / "prof_unknown.json"
    profile_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")

    # Case A: disconnect before ACK, AND server actually applied the write
    def disconnect_after_server_write(self, boxes, expected_revision=None):
        with auth_armd.lock:
            auth_armd.keepout = [dict(b) for b in boxes]
            auth_armd.keepout_revision += 1
        raise ArmConnectionError("socket dropped before ACK")

    monkeypatch.setattr(ArmSession, "set_keepout", disconnect_after_server_write)
    with pytest.raises(RuntimeError) as exc_changed:
        apply_deploy_profile(
            profile_path,
            client=auth_armd.client,
            apply_changes=True,
            operator_pin="1234",
            backup_path=tmp_path / "b_changed.json",
        )
    msg_changed = str(exc_changed.value)
    assert "none_needed" not in msg_changed
    assert "rollback=incomplete" in msg_changed
    assert "unresolved" in msg_changed
    assert "pending_verification" in msg_changed
    assert exc_changed.value.rollback_status == "incomplete"
    assert exc_changed.value.unresolved
    # Must NOT have silently overwritten the changed server state
    assert auth_armd.keepout[0]["name"] == "new_box"

    # Case B: disconnect before ACK, and server state did NOT change -> confirmed_unchanged (not none_needed)
    def disconnect_without_write(self, boxes, expected_revision=None):
        raise ArmConnectionError("timeout before request reached server")

    monkeypatch.setattr(ArmSession, "set_keepout", disconnect_without_write)
    with pytest.raises(RuntimeError) as exc_unchanged:
        apply_deploy_profile(
            profile_path,
            client=auth_armd.client,
            apply_changes=True,
            operator_pin="1234",
            backup_path=tmp_path / "b_unchanged.json",
        )
    msg_unchanged = str(exc_unchanged.value)
    assert "none_needed" not in msg_unchanged
    assert "confirmed_unchanged" in msg_unchanged
    assert exc_unchanged.value.rollback_status == "confirmed_unchanged"


def test_deploy_profile_rollback_restores_only_runtime_keepout_boxes(auth_armd, tmp_path: Path, monkeypatch):
    from rebot.client import ArmSession

    auth_armd.profile_keepout = [{"name": "base_wall", "min_m": [-0.5, -0.5, 0.0], "max_m": [-0.1, 0.5, 0.4]}]
    auth_armd.keepout = [{"name": "prior_runtime", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.1, 0.1]}]

    profile_path = tmp_path / "prof_mixed_ko.json"
    profile_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")

    def fail_pose(self, name, positions=None, expected_revision=None):
        raise RuntimeError("boom on save_pose")

    monkeypatch.setattr(ArmSession, "save_pose", fail_pose)

    with pytest.raises(RuntimeError) as exc_info:
        apply_deploy_profile(
            profile_path,
            client=auth_armd.client,
            apply_changes=True,
            operator_pin="1234",
            backup_path=tmp_path / "b_mixed.json",
        )
    assert "rollback=success" in str(exc_info.value)
    # Runtime keepout contains ONLY prior_runtime (profile box base_wall was NOT copied into runtime!)
    assert auth_armd.keepout == [{"name": "prior_runtime", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.1, 0.1]}]
    ko_resp = auth_armd.client.get_keepout()
    names = [b["name"] for b in ko_resp["boxes"]]
    assert names == ["base_wall", "prior_runtime"]


def test_deploy_profile_rollback_skips_overwrite_when_ack_omits_revision(auth_armd, tmp_path: Path, monkeypatch):
    from rebot.client import ArmSession

    auth_armd.keepout = [{"name": "prior_box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.1, 0.1]}]
    profile_path = tmp_path / "prof_no_ack_rev.json"
    profile_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")

    orig_set_keepout = ArmSession.set_keepout
    orig_set_col = ArmSession.set_collision_guard

    def set_keepout_without_rev(self, boxes, expected_revision=None):
        ack = orig_set_keepout(self, boxes, expected_revision=expected_revision)
        ack = dict(ack)
        ack.pop("revision", None)
        return ack

    def fail_after_concurrent_write(self, name, positions=None, expected_revision=None):
        # Concurrent writer modifies keepout before rollback runs
        with auth_armd.lock:
            auth_armd.keepout = [{"name": "other_writer_box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.2, 0.2, 0.2]}]
            auth_armd.keepout_revision += 1
        raise RuntimeError("boom on pose")

    monkeypatch.setattr(ArmSession, "set_keepout", set_keepout_without_rev)
    monkeypatch.setattr(ArmSession, "save_pose", fail_after_concurrent_write)

    with pytest.raises(RuntimeError) as exc_ko:
        apply_deploy_profile(
            profile_path,
            client=auth_armd.client,
            apply_changes=True,
            operator_pin="1234",
            backup_path=tmp_path / "b_norev_ko.json",
        )
    assert exc_ko.value.rollback_status == "incomplete"
    assert "ownership_unverified" in str(exc_ko.value)
    assert auth_armd.keepout[0]["name"] == "other_writer_box"

    # Also test collision guard ACK omitting revision
    monkeypatch.setattr(ArmSession, "set_keepout", orig_set_keepout)
    monkeypatch.setattr(
        ArmSession,
        "save_pose",
        lambda self, name, positions=None, expected_revision=None: {"type": "command_ack", "revision": 2},
    )

    def set_col_without_rev_then_other_writer(self, enabled=None, sensitivity=None, expected_revision=None):
        ack = orig_set_col(self, enabled=enabled, sensitivity=sensitivity, expected_revision=expected_revision)
        ack = dict(ack)
        ack.pop("revision", None)
        return ack

    monkeypatch.setattr(ArmSession, "set_collision_guard", set_col_without_rev_then_other_writer)
    # Also test unknown-outcome before ACK on collision guard
    def disconnect_col(self, enabled=None, sensitivity=None, expected_revision=None):
        with auth_armd.lock:
            auth_armd.collision_cfg = {"enabled": True, "sensitivity": "high"}
            auth_armd.collision_revision += 1
        raise RuntimeError("disconnect during set_collision_guard")

    monkeypatch.setattr(ArmSession, "set_collision_guard", disconnect_col)
    with pytest.raises(RuntimeError) as exc_col:
        apply_deploy_profile(
            profile_path,
            client=auth_armd.client,
            apply_changes=True,
            apply_collision_guard=True,
            operator_pin="1234",
            backup_path=tmp_path / "b_col_unknown.json",
        )
    assert exc_col.value.rollback_status == "incomplete"
    assert any("collision_guard" in item for item in exc_col.value.unresolved)


def test_gripper_calib_aborts_on_preread_failure_and_offset_only_safety(auth_armd, monkeypatch, capsys):
    from rebot import RebotError, _http

    monkeypatch.setattr(_http, "default_transport", auth_armd.transport)

    # 1. gripper_calib non-dry-run aborts when initial get_gripper_calibration fails
    monkeypatch.setattr(
        ArmdClient,
        "get_gripper_calibration",
        lambda self: (_ for _ in ()).throw(RebotError("read failed", code="HTTP_ERROR")),
    )
    arm_opened = []
    monkeypatch.setattr("rebot_companion.gripper_calib.Arm", lambda *a, **kw: arm_opened.append(True))

    rc = gripper_calib_main(["--host", auth_armd.url, "--operator-pin", "1234"])
    assert rc == 1
    assert arm_opened == []
    out = capsys.readouterr().out
    assert "HTTP_ERROR" in out

    # 2. ArmSession.set_gripper_calibration(offset_rad=...) refuses missing/empty jaw_opening points
    token = auth_armd.client.unlock_operator("1234")["token"]
    c_op = ArmdClient(auth_armd.url, transport=auth_armd.transport, operator_token=token)
    with c_op.session(client_id="calib-safety") as s:
        # 2a. get_gripper_calibration raises -> does NOT fabricate 2-point table
        with pytest.raises(RebotError, match="read failed"):
            s.set_gripper_calibration(offset_rad=0.02)

        # 2b. get_gripper_calibration returns empty points -> raises RebotError
        monkeypatch.setattr(ArmdClient, "get_gripper_calibration", lambda self: {"jaw_opening": {"points": []}})
        with pytest.raises(RebotError, match="missing or empty"):
            s.set_gripper_calibration(offset_rad=0.02)

        # 2c. Revision mismatch between expected_revision and fetched calibration -> POLICY_REVISION_MISMATCH
        monkeypatch.setattr(
            ArmdClient,
            "get_gripper_calibration",
            lambda self: {"revision": 5, "jaw_opening": {"points": [[0.0, 0.0], [-5.7, 0.085]], "calibrated": True}},
        )
        with pytest.raises(ArmCommandRejected) as exc_rev:
            s.set_gripper_calibration(offset_rad=0.02, expected_revision=4)
        assert exc_rev.value.code == "POLICY_REVISION_MISMATCH"


def test_action_status_positional_field_order():
    from rebot.client import ActionStatus

    st = ActionStatus(
        1,
        "gripper_zero_check",
        "done",
        None,
        None,
        None,
        1.0,
        0.0,
        1.0,
        None,
        None,
        True,
        None,
        0.02,
        0.01,
        True,
    )
    assert st.stop_rad == 0.02
    assert st.offset_rad == 0.01
    assert st.pass_ is True
    assert st.constraint_id is None


def test_cli_boundaries_catch_rebot_error_cleanly(tmp_path: Path, monkeypatch, capsys):
    from rebot import RebotError, UnsupportedError, _http

    profile_path = tmp_path / "cli_err.json"
    profile_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")

    # 1. rebot-scene apply-profile catches RebotError / UnsupportedError / INSECURE_TRANSPORT
    def raise_unsupported(*a, **kw):
        raise UnsupportedError("poses not supported on this armd")

    monkeypatch.setattr("rebot_companion.deploy_profile.apply_deploy_profile", raise_unsupported)
    rc_unsup = scenes_cli_main(["apply-profile", str(profile_path), "--yes"])
    assert rc_unsup == 1
    assert "UNSUPPORTED" in capsys.readouterr().err

    def raise_insecure(*a, **kw):
        raise RebotError("use https://", code="INSECURE_TRANSPORT")

    monkeypatch.setattr("rebot_companion.deploy_profile.apply_deploy_profile", raise_insecure)
    rc_insec = scenes_cli_main(["apply-profile", str(profile_path), "--yes", "--allow-insecure-auth"])
    assert rc_insec == 1
    assert "INSECURE_TRANSPORT" in capsys.readouterr().err

    # Verify --allow-insecure-auth forwarding in apply-profile
    seen_kw: dict = {}

    def capture_apply(profile, **kwargs):
        seen_kw.update(kwargs)
        return {"applied": False, "dry_run": True}

    monkeypatch.setattr("rebot_companion.deploy_profile.apply_deploy_profile", capture_apply)
    assert scenes_cli_main(["apply-profile", str(profile_path), "--allow-insecure-auth"]) == 0
    assert seen_kw["allow_insecure_operator_auth"] is True

    # 2. rebot-gripper-calib catches RebotError cleanly (INSECURE_TRANSPORT on non-loopback with token)
    monkeypatch.setenv("REBOT_OPERATOR_TOKEN", "tok-123")

    def fail_if_called(*a, **kw):
        raise AssertionError("should not send")

    monkeypatch.setattr(_http, "default_transport", fail_if_called)
    rc_calib = gripper_calib_main(["--host", "192.168.42.1"])
    assert rc_calib == 1
    assert "INSECURE_TRANSPORT" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 6. deploy_profile pose expected_revision progression & anti-stale rollback
# ---------------------------------------------------------------------------


def test_deploy_profile_poses_increment_expected_revision_and_rollback(auth_armd, tmp_path: Path, monkeypatch):
    from rebot.client import ArmSession

    auth_armd.poses = {"pose_existing": {"name": "pose_existing", "positions": [0.05] * 7}}
    auth_armd.poses_revision = 3

    sent_pose_ops: list[tuple[str, dict]] = []
    orig_execute = auth_armd.execute

    def spy_execute(path, body, conn=None):
        if path in ("/api/v1/poses/save", "/api/v1/poses/delete"):
            sent_pose_ops.append((path, dict(body)))
        return orig_execute(path, body, conn=conn)

    auth_armd.execute = spy_execute

    # 1. Normal multi-pose application carries & increments expected_revision per pose
    prof = _sample_profile()
    prof["poses"] = {
        "pose_existing": [0.2] * 7,
        "pose_new_1": [0.3] * 7,
        "pose_new_2": [0.4] * 7,
    }
    profile_path = tmp_path / "prof_poses_seq.json"
    profile_path.write_text(json.dumps(prof), encoding="utf-8")

    res = apply_deploy_profile(
        profile_path,
        client=auth_armd.client,
        apply_changes=True,
        operator_pin="1234",
        backup_path=tmp_path / "b_seq.json",
    )
    assert res["applied"] is True
    assert [(p, b.get("name"), b.get("expected_revision")) for p, b in sent_pose_ops] == [
        ("/api/v1/poses/save", "pose_existing", 3),
        ("/api/v1/poses/save", "pose_new_1", 4),
        ("/api/v1/poses/save", "pose_new_2", 5),
    ]
    assert auth_armd.poses_revision == 6

    # 2. Mid-mutation failure on collision_guard rolls back poses in reverse order carrying tracked revisions
    sent_pose_ops.clear()
    auth_armd.poses = {"pose_existing": {"name": "pose_existing", "positions": [0.05] * 7}}
    auth_armd.poses_revision = 10

    def fail_col(*a, **kw):
        raise RuntimeError("boom on collision_guard")

    monkeypatch.setattr(ArmSession, "set_collision_guard", fail_col)

    with pytest.raises(RuntimeError) as exc_rb:
        apply_deploy_profile(
            profile_path,
            client=auth_armd.client,
            apply_changes=True,
            apply_collision_guard=True,
            operator_pin="1234",
            backup_path=tmp_path / "b_rb.json",
        )
    assert exc_rb.value.rollback_status == "success"
    assert [(p, b.get("name"), b.get("expected_revision")) for p, b in sent_pose_ops] == [
        ("/api/v1/poses/save", "pose_existing", 10),
        ("/api/v1/poses/save", "pose_new_1", 11),
        ("/api/v1/poses/save", "pose_new_2", 12),
        ("/api/v1/poses/delete", "pose_new_2", 13),
        ("/api/v1/poses/delete", "pose_new_1", 14),
        ("/api/v1/poses/save", "pose_existing", 15),
    ]
    assert auth_armd.poses_revision == 16
    assert auth_armd.poses["pose_existing"]["positions"] == [0.05] * 7
    assert "pose_new_1" not in auth_armd.poses
    assert "pose_new_2" not in auth_armd.poses


def test_deploy_profile_pose_rollback_does_not_overwrite_concurrent_edit(auth_armd, tmp_path: Path, monkeypatch, caplog):
    from rebot.client import ArmSession

    # Case A: Concurrent operator edits an existing pose before rollback restores it -> POLICY_REVISION_MISMATCH
    auth_armd.poses = {"pose_existing": {"name": "pose_existing", "positions": [0.05] * 7}}
    auth_armd.poses_revision = 1

    prof_restore = _sample_profile()
    prof_restore["poses"] = {"pose_existing": [0.2] * 7}
    prof_restore_path = tmp_path / "prof_pose_conflict_restore.json"
    prof_restore_path.write_text(json.dumps(prof_restore), encoding="utf-8")

    def concurrent_edit_then_fail_col(*a, **kw):
        with auth_armd.lock:
            auth_armd.poses["pose_existing"] = {
                "name": "pose_existing",
                "positions": [0.88] * 7,
                "tcp": None,
                "saved_at_ms": 99,
            }
            auth_armd.poses_revision += 1
        raise RuntimeError("boom after concurrent pose edit")

    monkeypatch.setattr(ArmSession, "set_collision_guard", concurrent_edit_then_fail_col)

    with caplog.at_level(logging.WARNING, logger="rebot_companion.deploy_profile"):
        with pytest.raises(RuntimeError) as exc_restore_conflict:
            apply_deploy_profile(
                prof_restore_path,
                client=auth_armd.client,
                apply_changes=True,
                apply_collision_guard=True,
                operator_pin="1234",
                backup_path=tmp_path / "b_conflict_restore.json",
            )
    assert "pose_restore_conflict(pose_existing: POLICY_REVISION_MISMATCH" in str(exc_restore_conflict.value)
    assert any("modified concurrently before rollback of pose_existing" in r.message for r in caplog.records)
    # Concurrent operator's edit [0.88] * 7 MUST NOT be overwritten by [0.05] * 7!
    assert auth_armd.poses["pose_existing"]["positions"] == [0.88] * 7
    assert auth_armd.poses_revision == 3

    # Case B: Concurrent operator edits newly added pose before rollback deletes it -> POLICY_REVISION_MISMATCH
    caplog.clear()
    auth_armd.poses = {}
    auth_armd.poses_revision = 1

    prof_delete = _sample_profile()
    prof_delete["poses"] = {"pose_added": [0.2] * 7}
    prof_delete_path = tmp_path / "prof_pose_conflict_delete.json"
    prof_delete_path.write_text(json.dumps(prof_delete), encoding="utf-8")

    def concurrent_tweak_added_pose_then_fail(*a, **kw):
        with auth_armd.lock:
            auth_armd.poses["pose_added"] = {
                "name": "pose_added",
                "positions": [0.77] * 7,
                "tcp": None,
                "saved_at_ms": 100,
            }
            auth_armd.poses_revision += 1
        raise RuntimeError("boom after concurrent edit to added pose")

    monkeypatch.setattr(ArmSession, "set_collision_guard", concurrent_tweak_added_pose_then_fail)

    with caplog.at_level(logging.WARNING, logger="rebot_companion.deploy_profile"):
        with pytest.raises(RuntimeError) as exc_delete_conflict:
            apply_deploy_profile(
                prof_delete_path,
                client=auth_armd.client,
                apply_changes=True,
                apply_collision_guard=True,
                operator_pin="1234",
                backup_path=tmp_path / "b_conflict_delete.json",
            )
    assert "pose_delete_conflict(pose_added: POLICY_REVISION_MISMATCH" in str(exc_delete_conflict.value)
    assert any("modified concurrently before rollback deletion of pose_added" in r.message for r in caplog.records)
    # Concurrent operator's updated pose_added MUST NOT be deleted!
    assert auth_armd.poses["pose_added"]["positions"] == [0.77] * 7
    assert auth_armd.poses_revision == 3


def test_deploy_profile_pose_skips_rollback_when_ack_omits_revision_and_verifies_unknown_outcome(
    auth_armd, tmp_path: Path, monkeypatch
):
    from rebot.client import ArmConnectionError, ArmSession

    # Case A: 1st save_pose ACK omits revision while preflight had revision -> abort before 2nd pose & skip rollback
    auth_armd.poses = {"pose_a": {"name": "pose_a", "positions": [0.05] * 7}}
    auth_armd.poses_revision = 1
    prof_two_poses = _sample_profile()
    prof_two_poses["poses"] = {
        "pose_a": [0.1, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0],
        "pose_b": [0.2, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0],
    }
    prof_two_path = tmp_path / "prof_pose_norev_two.json"
    prof_two_path.write_text(json.dumps(prof_two_poses), encoding="utf-8")

    prof_path = tmp_path / "prof_pose_norev.json"
    prof_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")

    orig_save_pose = ArmSession.save_pose
    seen_pose_calls: list[tuple[str, int | None]] = []

    def save_pose_first_omits_rev_then_concurrent_edit(self, name, positions=None, expected_revision=None):
        seen_pose_calls.append((name, expected_revision))
        ack = orig_save_pose(self, name, positions, expected_revision=expected_revision)
        if name == "pose_a":
            ack = dict(ack)
            ack.pop("revision", None)
            # Concurrent operator edits pose_a right after the first ACK omitted revision
            with auth_armd.lock:
                auth_armd.poses["pose_a"]["positions"] = [0.91] * 7
                auth_armd.poses_revision += 1
        return ack

    monkeypatch.setattr(ArmSession, "save_pose", save_pose_first_omits_rev_then_concurrent_edit)

    with pytest.raises(RuntimeError) as exc_norev:
        apply_deploy_profile(
            prof_two_path,
            client=auth_armd.client,
            apply_changes=True,
            apply_collision_guard=True,
            operator_pin="1234",
            backup_path=tmp_path / "b_pose_norev.json",
        )
    assert exc_norev.value.rollback_status == "incomplete"
    assert any("ownership_unverified" in u for u in exc_norev.value.unresolved)
    # 2nd pose must NOT be written unlocked after the 1st ACK broke the revision chain
    assert seen_pose_calls == [("pose_a", 1)]
    assert "pose_b" not in auth_armd.poses
    # Operator's concurrent edit on pose_a must remain intact after rollback
    assert auth_armd.poses["pose_a"]["positions"] == [0.91] * 7

    # Case B: disconnect before ACK when server DID apply pose (even with identical coords) -> unresolved
    auth_armd.poses = {"pose_a": {"name": "pose_a", "positions": [0.1, 0.0, 0.0, 0.0, 0.0, 1.57, 0.0]}}
    auth_armd.poses_revision = 1

    def disconnect_after_server_pose_write(self, name, positions=None, expected_revision=None):
        with auth_armd.lock:
            auth_armd.poses_revision += 1
        raise ArmConnectionError("socket dropped before save_pose ACK")

    monkeypatch.setattr(ArmSession, "save_pose", disconnect_after_server_pose_write)
    with pytest.raises(RuntimeError) as exc_unknown:
        apply_deploy_profile(
            prof_path,
            client=auth_armd.client,
            apply_changes=True,
            operator_pin="1234",
            backup_path=tmp_path / "b_pose_unknown.json",
        )
    assert exc_unknown.value.rollback_status == "incomplete"
    assert any("pose(pose_a: changed_or_unverified)" == u for u in exc_unknown.value.unresolved)
