"""Tests for the stdlib-only Python 3.8 SDK on-board policy-runtime support."""

from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from http_mock import MockTransport, Request, Response
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from rebot import (
    ActionFailed,
    Arm,
    ArmCommandRejected,
    ArmConnectionError,
    ArmdClient,
    ArmStatus,
    ObservationSchema,
    PolicyHandle,
    UnsupportedError,
)


def _make_schema_dict(policy_runtime: Any = "__OMIT__") -> dict[str, Any]:
    caps: dict[str, Any] = {
        "version": 6,
        "obs_rate": True,
        "fault_codes": True,
        "poses": True,
        "place": True,
    }
    if policy_runtime != "__OMIT__":
        caps["policy_runtime"] = policy_runtime
    return {
        "dof": 7,
        "joint_names": [f"j{i + 1}" for i in range(7)],
        "limits": [
            {
                "name": f"j{i + 1}",
                "min_position": -3.14,
                "max_position": 3.14,
                "max_velocity": 2.0,
                "max_acceleration": 4.0,
            }
            for i in range(7)
        ],
        "fields": [],
        "capabilities": caps,
    }


class FakePolicyServer:
    """In-process fake armd WS + REST server focused on /api/v1/action/policy/*."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.policy_runtime_cap: Any = {
            "enabled": True,
            "backends": ["rmlp", "onnx"],
            "inputs": ["state", "image"],
            "modes": ["shadow", "live_sim", "live", "live_gated"],
        }
        self.safety_state = "Idle"
        self.is_torqued = False
        self.epoch_id = 1
        self.positions = [0.0] * 7
        self.action: dict[str, Any] | None = None
        self.previous_action: dict[str, Any] | None = None
        self.policy_state: dict[str, Any] | None = None
        self.next_action_id = 10

        self.commands: list[tuple[str, dict[str, Any]]] = []
        self.lease_gen: int | None = None
        self.lease_conn: Any = None
        self.gen_counter = 0
        self.conns: list[Any] = []

        # Fault / timing injection hooks
        self.start_reject: tuple[str, str] | None = None
        self.start_delay_s: float = 0.0
        self.async_start_delay: bool = False
        self.start_received = threading.Event()
        self.drop_start_ack: bool = False
        self.omit_start_action_id: bool = False
        self.stop_delay_s: float = 0.0
        self.fail_stop_command: bool = False
        self.stop_returns_stopped: bool = True
        self.on_start: Callable[[int, dict[str, Any]], None] | None = None
        self.auto_complete_after_s: float | None = 0.12
        self.auto_complete_terminal: tuple[str, str | None, str | None, str | None] = (
            "done",
            None,
            None,
            "MAX_SECONDS",
        )  # (state, code, message, policy_stop_reason)
        self.ack_extra: dict[str, Any] = {}  # merged into the policy start ACK
        self.action_extra: dict[str, Any] = {}  # merged into the policy action record (running and terminal)

    def rest(self, req: Request) -> Response:
        path = req.url.path
        if path == "/api/v1/observation/schema":
            return Response(200, json=_make_schema_dict(self.policy_runtime_cap))
        if path == "/api/v1/observation":
            with self.lock:
                return Response(200, json=self.observation())
        return Response(404, json={"error": "not found"})

    def observation(self) -> dict[str, Any]:
        return {
            "timestamp": time.monotonic(),
            "positions": list(self.positions),
            "velocities": [0.0] * 7,
            "torques": [0.0] * 7,
            "temperatures": [25.0] * 7,
            "is_torqued": self.is_torqued,
            "safety_state": self.safety_state,
            "epoch_id": self.epoch_id,
            "feedback_valid": True,
            "action": dict(self.action) if self.action is not None else None,
            "previous_action": dict(self.previous_action) if self.previous_action is not None else None,
            "policy": dict(self.policy_state) if self.policy_state is not None else None,
        }

    def push_obs(self) -> None:
        with self.lock:
            payload = json.dumps(self.observation())
            conns = list(self.conns)
        for ws in conns:
            try:
                ws.send(payload)
            except Exception:
                pass

    def drop_lease(self, reason: str = "preempted") -> None:
        with self.lock:
            ws = self.lease_conn
            gen = self.lease_gen
            self.lease_conn = None
            self.lease_gen = None
        if ws is not None:
            try:
                ws.send(json.dumps({"type": "lease_lost", "generation": gen, "reason": reason, "message": reason}))
            except Exception:
                pass

    def close_all_ws(self) -> None:
        with self.lock:
            conns = list(self.conns)
        for ws in conns:
            try:
                ws.close()
            except Exception:
                pass

    def run_ticker(self) -> None:
        while not self.stop_event.wait(0.03):
            self.push_obs()

    def _schedule_completion(self, action_id: int, policy_id: str, mode: str) -> None:
        delay = self.auto_complete_after_s
        if delay is None:
            return

        def finish() -> None:
            time.sleep(delay)
            with self.lock:
                if self.action is None or self.action.get("id") != action_id or self.action.get("state") != "running":
                    return
                state, code, message, stop_reason = self.auto_complete_terminal
                self.action = {
                    "id": action_id,
                    "kind": "policy",
                    "state": state,
                    "code": code,
                    "message": message,
                    "started_at": self.action["started_at"],
                    "finished_at": time.monotonic(),
                    **self.action_extra,
                }
                self.policy_state = {
                    "active": False,
                    "policy_id": policy_id,
                    "mode": mode,
                    "stop_reason": stop_reason,
                }
            self.push_obs()

        threading.Thread(target=finish, daemon=True).start()

    def handler(self, ws: Any) -> None:
        with self.lock:
            self.conns.append(ws)
        try:
            ws.send(json.dumps(self.observation()))
            while not self.stop_event.is_set():
                try:
                    raw = ws.recv(timeout=0.1)
                except TimeoutError:
                    continue
                except ConnectionClosed:
                    break
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "acquire_lease":
                    with self.lock:
                        self.gen_counter += 1
                        self.lease_gen = self.gen_counter
                        self.lease_conn = ws
                        gen = self.lease_gen
                    ws.send(json.dumps({"type": "lease_granted", "seq": msg["seq"], "generation": gen}))
                elif mtype == "release_lease":
                    with self.lock:
                        if self.lease_conn is ws:
                            self.lease_conn = None
                            self.lease_gen = None
                    ws.send(json.dumps({"type": "lease_released", "epoch_id": self.epoch_id}))
                elif mtype == "heartbeat":
                    continue
                elif mtype == "command":
                    self._handle_command(ws, msg)
        finally:
            with self.lock:
                if ws in self.conns:
                    self.conns.remove(ws)
                if self.lease_conn is ws:
                    self.lease_conn = None
                    self.lease_gen = None

    def _handle_command(self, ws: Any, msg: dict[str, Any]) -> None:
        req_id = msg["request_id"]
        path = msg["path"]
        body = msg.get("body") or {}
        with self.lock:
            self.commands.append((path, dict(body)))
            if self.lease_conn is not ws or msg.get("generation") != self.lease_gen:
                ws.send(json.dumps({"type": "command_reject", "request_id": req_id, "code": "LEASE_LOST"}))
                return

        if path == "/api/v1/torque":
            with self.lock:
                self.is_torqued = bool(body.get("enable"))
                self.safety_state = "Armed" if self.is_torqued else "Idle"
            ws.send(json.dumps({"type": "command_ack", "request_id": req_id, "epoch_id": self.epoch_id}))
            self.push_obs()
            return

        if path == "/api/v1/motion/unload":
            with self.lock:
                self.is_torqued = False
                self.safety_state = "Idle"
            ws.send(json.dumps({"type": "command_ack", "request_id": req_id, "epoch_id": self.epoch_id}))
            self.push_obs()
            return

        if path == "/api/v1/motion/stop":
            ws.send(json.dumps({"type": "command_ack", "request_id": req_id, "epoch_id": self.epoch_id}))
            return

        if path == "/api/v1/action/policy/start":
            self.start_received.set()

            def _complete_start() -> None:
                if self.start_delay_s > 0:
                    time.sleep(self.start_delay_s)
                if self.drop_start_ack:
                    return
                if self.omit_start_action_id:
                    ws.send(
                        json.dumps(
                            {
                                "type": "command_ack",
                                "request_id": req_id,
                                "epoch_id": self.epoch_id,
                                "policy_id": str(body["policy_id"]),
                                "mode": str(body["mode"]),
                            }
                        )
                    )
                    return
                if self.start_reject is not None:
                    code, message = self.start_reject
                    ws.send(
                        json.dumps(
                            {
                                "type": "command_reject",
                                "request_id": req_id,
                                "code": code,
                                "message": message,
                                "epoch_id": self.epoch_id,
                            }
                        )
                    )
                    return
                with self.lock:
                    aid = self.next_action_id
                    self.next_action_id += 1
                    pid = str(body["policy_id"])
                    mode = str(body["mode"])
                    if self.action is not None:
                        self.previous_action = dict(self.action)
                    self.action = {
                        "id": aid,
                        "kind": "policy",
                        "state": "running",
                        "started_at": time.monotonic(),
                        **self.action_extra,
                    }
                    self.policy_state = {
                        "active": True,
                        "policy_id": pid,
                        "mode": mode,
                        "stop_reason": None,
                    }
                    ack = {
                        "type": "command_ack",
                        "request_id": req_id,
                        "epoch_id": self.epoch_id,
                        "action_id": aid,
                        "policy_id": pid,
                        "artifact_digest": "sha256:deadbeef",
                        "backend": "rmlp",
                        "mode": mode,
                        "max_seconds": body.get("max_seconds"),
                        "fps": body.get("fps") or 30.0,
                        **self.ack_extra,
                    }
                ws.send(json.dumps(ack))
                self.push_obs()
                if self.on_start is not None:
                    self.on_start(aid, dict(body))
                self._schedule_completion(aid, pid, mode)

            if self.async_start_delay and self.start_delay_s > 0:
                threading.Thread(target=_complete_start, daemon=True).start()
                return
            _complete_start()
            return

        if path == "/api/v1/action/policy/stop":
            if self.stop_delay_s > 0:
                time.sleep(self.stop_delay_s)
            if self.fail_stop_command:
                ws.send(
                    json.dumps(
                        {
                            "type": "command_reject",
                            "request_id": req_id,
                            "code": "STOP_FAILED",
                            "message": "simulated stop failure",
                        }
                    )
                )
                return
            with self.lock:
                was_running = self.action is not None and self.action.get("state") == "running"
                if was_running and self.action is not None:
                    self.action = {
                        **self.action,
                        "state": "cancelled",
                        "code": "STOPPED",
                        "message": "stopped by client",
                        "finished_at": time.monotonic(),
                    }
                    if self.policy_state is not None:
                        self.policy_state = {**self.policy_state, "active": False, "stop_reason": "STOPPED"}
                stopped = self.stop_returns_stopped and was_running
            ws.send(json.dumps({"type": "command_ack", "request_id": req_id, "stopped": stopped}))
            self.push_obs()
            return

        ws.send(json.dumps({"type": "command_reject", "request_id": req_id, "code": "INVALID_COMMAND"}))


@pytest.fixture
def policy_server():
    srv_obj = FakePolicyServer()
    ws_srv = serve(srv_obj.handler, "127.0.0.1", 0)
    port = ws_srv.socket.getsockname()[1]
    threading.Thread(target=ws_srv.serve_forever, daemon=True).start()
    threading.Thread(target=srv_obj.run_ticker, daemon=True).start()
    srv_obj.url = f"http://127.0.0.1:{port}"
    srv_obj.transport = MockTransport(srv_obj.rest)
    srv_obj.client = ArmdClient(srv_obj.url, transport=srv_obj.transport)
    yield srv_obj
    srv_obj.stop_event.set()
    ws_srv.shutdown()


# ---- 1. ArmStatus.policy & ObservationSchema.policy_runtime -----------------


def test_arm_status_policy_field_backwards_compatible():
    old = ArmStatus.from_dict({"safety_state": "Idle", "epoch_id": 1})
    assert old.policy is None

    # Positional constructor without policy stays compatible
    pos_status = ArmStatus(0.0, [], [], [], [], False, "Idle", 1)
    assert pos_status.policy is None

    new_obs = ArmStatus.from_dict(
        {
            "safety_state": "Idle",
            "epoch_id": 2,
            "policy": {"active": True, "policy_id": "sort_v1", "mode": "shadow", "steps": 12},
        }
    )
    assert new_obs.policy == {"active": True, "policy_id": "sort_v1", "mode": "shadow", "steps": 12}

    bad_policy = ArmStatus.from_dict({"safety_state": "Idle", "epoch_id": 3, "policy": "invalid"})
    assert bad_policy.policy is None


def test_observation_schema_policy_runtime_helper():
    missing = ObservationSchema.from_dict(_make_schema_dict("__OMIT__"))
    assert missing.policy_runtime() is None

    bool_cap = ObservationSchema.from_dict(_make_schema_dict(True))
    assert bool_cap.policy_runtime() is None  # must be dict, not bool

    cfg = {"enabled": True, "backends": ["rmlp"], "inputs": ["state"], "modes": ["shadow", "live_sim"]}
    present = ObservationSchema.from_dict(_make_schema_dict(cfg))
    assert present.policy_runtime() == cfg


# ---- 2. Capabilities gating & shadow torque invariant ----------------------


def test_capabilities_missing_or_disabled_raises_unsupported(policy_server):
    policy_server.policy_runtime_cap = "__OMIT__"
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        assert arm.policy_runtime_capabilities() is None
        with pytest.raises(UnsupportedError):
            arm.start_policy("pol_a", mode="shadow")
        with pytest.raises(UnsupportedError):
            arm.run_policy("pol_a", mode="shadow")

    policy_server.policy_runtime_cap = {"enabled": False, "modes": ["shadow"]}
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        with pytest.raises(UnsupportedError):
            arm.run_policy("pol_a", mode="shadow")

    policy_server.policy_runtime_cap = {"enabled": True, "modes": ["shadow"]}
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        with pytest.raises(UnsupportedError):
            arm.start_policy("pol_a", mode="live_sim")

    # armd rc12 shape: {backends, inputs, modes} without "enabled" -> supported, modes still checked
    policy_server.policy_runtime_cap = {"backends": ["mlp", "tract"], "inputs": ["proprioception"], "modes": ["shadow"]}
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        assert arm.schema.has_policy_runtime()
        with pytest.raises(UnsupportedError):
            arm.start_policy("pol_a", mode="live_sim")

    policy_server.policy_runtime_cap = {"enabled": True, "modes": ["live_sim"]}
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        with pytest.raises(UnsupportedError):
            arm.start_policy("pol_a", mode="shadow")


def test_shadow_and_stop_policy_never_auto_enable_torque(policy_server):
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        res = arm.run_policy("pol_shadow", mode="shadow", fps=25.0, max_seconds=0.5, tag="s1")
        assert res.ok
        assert res.action is not None
        assert res.action.state == "done"
        assert res.status.policy is not None
        assert res.status.policy["stop_reason"] == "MAX_SECONDS"
        assert not policy_server.is_torqued

        policy_server.auto_complete_after_s = None
        handle = arm.start_policy("pol_shadow", mode="shadow")
        assert isinstance(handle, PolicyHandle)
        assert handle.stop() is True
        assert not policy_server.is_torqued

    sent_paths = [p for p, _ in policy_server.commands]
    assert "/api/v1/torque" not in sent_paths
    start_bodies = [b for p, b in policy_server.commands if p == "/api/v1/action/policy/start"]
    assert start_bodies[0] == {
        "policy_id": "pol_shadow",
        "mode": "shadow",
        "fps": 25.0,
        "max_seconds": 0.5,
        "tag": "s1",
    }
    assert "i_am_at_the_arm" not in start_bodies[0]


# ---- 3. Literal mode forwarding & terminal state preservation --------------


def test_start_policy_forwards_mode_literally_and_flags(policy_server):
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        gate = {"schema_version": 1, "policy_digest": "sha256:abc"}
        res = arm.run_policy(
            "pol_live",
            mode="live_gated",
            fps=30.0,
            max_seconds=1.0,
            i_am_at_the_arm=True,
            release_gate=gate,
            tag="g1",
        )
        assert res.ok
    _, body = next((p, b) for p, b in policy_server.commands if p == "/api/v1/action/policy/start")
    assert body["mode"] == "live_gated"
    assert body["i_am_at_the_arm"] is True
    assert body["release_gate"] == gate


def test_wait_policy_cancelled_and_failed_preserve_code_message_obs(policy_server):
    # Cancelled via STOPPED
    policy_server.auto_complete_after_s = None
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        handle = arm.start_policy("pol_cancel", mode="shadow")
        threading.Timer(0.1, handle.stop).start()
        with pytest.raises(ActionFailed) as exc:
            handle.wait(timeout_s=3.0)
        assert exc.value.code == "STOPPED"
        assert exc.value.message == "stopped by client"
        assert exc.value.obs is not None
        assert exc.value.obs.action is not None
        assert exc.value.obs.action.id == handle.action_id

    # Runtime failures with hints attached while preserving original code, message, obs
    for code, raw_msg, hint_substr in [
        ("VISION_STALE", "frame age 450ms", "camera frame is stale"),
        ("TARGET_LOST", "object disappeared", "tracked target was lost"),
        ("JUMP_LIMIT", "joint 2 delta 0.6 rad", "joint jump safety limit"),
    ]:
        policy_server.auto_complete_after_s = 0.08
        policy_server.auto_complete_terminal = ("failed", code, raw_msg, code)
        with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
            with pytest.raises(ActionFailed) as exc:
                arm.run_policy("pol_fail", mode="shadow", max_seconds=1.0)
            assert exc.value.code == code
            assert raw_msg in exc.value.message
            assert hint_substr in exc.value.message
            assert exc.value.obs is not None
            assert exc.value.obs.action is not None
            assert exc.value.obs.action.state == "failed"


def test_startup_reject_preserves_code_and_attaches_hints(policy_server):
    for code, raw_msg, hint_substr in [
        ("OPERATOR_CONFIRMATION_REQUIRED", "need i_am_at_the_arm", "i_am_at_the_arm=True"),
        ("RELEASE_GATE_REQUIRED", "missing gate", "release_gate artifact"),
        ("RELEASE_GATE_INVALID", "digest mismatch", "invalid or mismatched release_gate"),
        ("POLICY_SIM_ONLY", "sim only pack", "restricted to simulation"),
        ("FEEDBACK_UNCONFIRMED", "no joint feedback", "feedback is missing"),
        ("UNSUPPORTED_BACKEND", "torch not enabled", "backend that this armd"),
        ("INVALID_POLICY", "bad shape", "package or configuration is invalid"),
        ("POLICY_LOAD_FAILED", "corrupt rmlp", "failed to load"),
    ]:
        policy_server.start_reject = (code, raw_msg)
        with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
            with pytest.raises(ArmCommandRejected) as exc:
                arm.start_policy("pol_rej", mode="live")
            assert exc.value.code == code
            assert raw_msg in exc.value.message
            assert hint_substr in exc.value.message
    policy_server.start_reject = None


STATS = {
    "steps": 300,
    "overruns": 4,
    "skipped": 1,
    "infer_us": {"p50": 900, "p99": 2100.5, "max": 3400},
    "period_us": 33333,
}


def test_policy_telemetry_on_handle_and_action(policy_server):
    policy_server.ack_extra = {"warmup_infer_us": {"p50": 850, "max": 1900, "n": 5}, "too_slow": False}
    policy_server.action_extra = {"policy_stats": STATS}
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        handle = arm.start_policy("pol_stats", mode="shadow", max_seconds=1.0)
        assert handle.warmup_infer_us == {"p50": 850.0, "max": 1900.0, "n": 5}
        assert handle.too_slow is False
        res = handle.wait(timeout_s=3.0)
    assert res.action.policy_stats == {
        "steps": 300,
        "overruns": 4,
        "skipped": 1,
        "infer_us": {"p50": 900.0, "p99": 2100.5, "max": 3400.0},
        "period_us": 33333.0,
        "residual_enabled": False,
    }
    assert res.action.to_dict()["policy_stats"]["overruns"] == 4


def test_policy_telemetry_absent_on_older_armd(policy_server):
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        handle = arm.start_policy("pol_old", mode="shadow", max_seconds=1.0)
        assert handle.warmup_infer_us is None and handle.too_slow is None
        res = handle.wait(timeout_s=3.0)
    assert res.action.policy_stats is None


def test_shadow_too_slow_and_malformed_stats():
    from rebot.client import ActionStatus, parse_warmup_infer_us

    st = ActionStatus.from_dict(
        {"id": 3, "kind": "policy", "state": "running", "policy_stats": {"steps": "x", "infer_us": [1], "skipped": 2}}
    )
    assert st.policy_stats == {
        "steps": None,
        "overruns": None,
        "skipped": 2,
        "infer_us": None,
        "period_us": None,
        "residual_enabled": False,
    }
    st_res = ActionStatus.from_dict(
        {"id": 4, "kind": "policy", "state": "done", "policy_stats": {**STATS, "residual_enabled": True}}
    )
    assert st_res.policy_stats is not None and st_res.policy_stats["residual_enabled"] is True
    st_bad_flag = ActionStatus.from_dict(
        {"id": 5, "kind": "policy", "state": "done", "policy_stats": {**STATS, "residual_enabled": "yes"}}
    )
    assert st_bad_flag.policy_stats is not None and st_bad_flag.policy_stats["residual_enabled"] is False
    assert ActionStatus.from_dict({"id": 3, "kind": "policy", "state": "done", "policy_stats": 5}).policy_stats is None
    assert parse_warmup_infer_us({"p50": float("nan"), "max": True, "n": 3}) == {"p50": None, "max": None, "n": 3}


def test_shadow_start_reports_too_slow(policy_server):
    policy_server.ack_extra = {"warmup_infer_us": {"p50": 52000, "max": 61000, "n": 5}, "too_slow": True}
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        handle = arm.start_policy("pol_slow", mode="shadow", fps=30.0, max_seconds=1.0)
        assert handle.too_slow is True
        assert handle.warmup_infer_us["p50"] == 52000.0
        handle.wait(timeout_s=3.0)


def test_live_start_policy_too_slow_is_rejected(policy_server):
    policy_server.start_reject = ("POLICY_TOO_SLOW", "inference p99 52 ms > period 33 ms; highest fps 18")
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        with pytest.raises(ArmCommandRejected) as exc:
            arm.start_policy("pol_slow", mode="live", fps=30.0, i_am_at_the_arm=True)
    assert exc.value.code == "POLICY_TOO_SLOW"
    assert "highest fps 18" in exc.value.message
    assert "smaller model or a lower fps" in exc.value.message
    policy_server.start_reject = None


def test_wait_policy_matches_action_id_strictly_not_policy_active_flag(policy_server):
    """obs.policy.active == False from a prior run must NOT terminate a newer run."""
    policy_server.auto_complete_after_s = None
    # Seed observation with previous run's inactive policy and old action id=9
    with policy_server.lock:
        policy_server.action = {"id": 9, "kind": "policy", "state": "done", "started_at": 1.0, "finished_at": 2.0}
        policy_server.policy_state = {"active": False, "policy_id": "old", "mode": "shadow", "stop_reason": "STOPPED"}

    with policy_server.client.session(client_id="strict-id", safe_exit="off") as s:
        # Delay observation update so wait_policy sees stale active=False before action 10 completes
        def finish_later(aid: int, _body: dict[str, Any]) -> None:
            def worker() -> None:
                with policy_server.lock:
                    policy_server.policy_state = {
                        "active": False,
                        "policy_id": "old",
                        "mode": "shadow",
                        "stop_reason": "STOPPED",
                    }
                policy_server.push_obs()
                time.sleep(0.15)
                with policy_server.lock:
                    policy_server.previous_action = dict(policy_server.action)
                    policy_server.action = {
                        "id": aid,
                        "kind": "policy",
                        "state": "done",
                        "started_at": 1.0,
                        "finished_at": 2.0,
                    }
                    # Newer action supersedes action_id on obs.action -> matched via previous_action!
                    policy_server.previous_action = dict(policy_server.action)
                    policy_server.action = {"id": aid + 1, "kind": "home", "state": "running", "started_at": 2.0}
                    policy_server.policy_state = {
                        "active": False,
                        "policy_id": "pol_strict",
                        "mode": "shadow",
                        "stop_reason": "MAX_SECONDS",
                    }
                policy_server.push_obs()

            threading.Thread(target=worker, daemon=True).start()

        policy_server.on_start = finish_later
        res = s.run_policy("pol_strict", mode="shadow", max_seconds=2.0)
        assert res.action is not None
        assert res.action.id == 10
        assert res.action.state == "done"


def test_wait_policy_timeout_calls_policy_stop_not_motion_stop(policy_server):
    policy_server.auto_complete_after_s = None
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        with pytest.raises(ActionFailed) as exc:
            arm.run_policy("pol_slow", mode="shadow", timeout_s=0.25)
        assert exc.value.code == "POLICY_WAIT_TIMEOUT"
    paths = [p for p, _ in policy_server.commands]
    assert "/api/v1/action/policy/stop" in paths
    assert "/api/v1/motion/stop" not in paths


def test_wait_policy_disconnect_and_lease_loss_no_reacquire(policy_server):
    policy_server.auto_complete_after_s = None
    with policy_server.client.session(client_id="lease-loss", safe_exit="off") as s:
        handle = s.start_policy("pol_ll", mode="shadow")
        threading.Timer(0.1, lambda: policy_server.drop_lease("preempted")).start()
        with pytest.raises(ActionFailed) as exc:
            s.wait_policy(handle, timeout_s=3.0)
        assert exc.value.code == "LEASE_LOST"
        assert not s.has_lease  # did NOT auto-reacquire

    with policy_server.client.session(client_id="disc", safe_exit="off") as s:
        handle = s.start_policy("pol_dc", mode="shadow")
        threading.Timer(0.1, policy_server.close_all_ws).start()
        with pytest.raises(ArmConnectionError):
            s.wait_policy(handle, timeout_s=3.0)


# ---- 4. ACK timeout & interrupted start recovery -------------------------


def test_start_policy_ack_timeout_sends_cancel_stop_without_retry(policy_server):
    policy_server.drop_start_ack = True
    with policy_server.client.session(client_id="ack-to-ok", safe_exit="off") as s:
        with pytest.raises(ArmConnectionError) as exc:
            s.start_policy("pol_timeout", mode="shadow", load_timeout_s=0.25)
        assert "unknown" in str(exc.value).lower()
        # Session stays open because cancel stop succeeded
        assert s.closed_reason is None
        assert s.has_lease
    paths = [p for p, _ in policy_server.commands]
    assert paths.count("/api/v1/action/policy/start") == 1  # NEVER auto-retried
    assert paths.count("/api/v1/action/policy/stop") == 1


def test_start_policy_ack_timeout_when_cancel_fails_closes_session(policy_server):
    policy_server.drop_start_ack = True
    policy_server.fail_stop_command = True
    s = policy_server.client.session(client_id="ack-to-fail", safe_exit="off").open()
    try:
        with pytest.raises(ArmConnectionError) as exc:
            s.start_policy("pol_timeout_fail", mode="shadow", load_timeout_s=0.25)
        assert "unknown" in str(exc.value).lower()
        assert "closed" in str(exc.value).lower()
        assert s._ws is None
        assert not s.has_lease
    finally:
        s.close()
    assert [p for p, _ in policy_server.commands].count("/api/v1/action/policy/start") == 1


def test_start_policy_keyboard_interrupt_cancels_pending_load(policy_server, monkeypatch):
    with policy_server.client.session(client_id="kb", safe_exit="off") as s:
        real_cmd = s.command
        calls: list[str] = []

        def fake_cmd(path: str, body: dict | None = None, timeout: float | None = None, **kw: Any) -> dict:
            calls.append(path)
            if path == "/api/v1/action/policy/start":
                raise KeyboardInterrupt()
            return real_cmd(path, body, timeout=timeout, **kw)

        monkeypatch.setattr(s, "command", fake_cmd)
        with pytest.raises(KeyboardInterrupt):
            s.start_policy("pol_kb", mode="shadow")
    assert calls == ["/api/v1/action/policy/start", "/api/v1/action/policy/stop"]


# ---- 5. Stale PolicyHandle.stop() protection -------------------------------


def test_stale_policy_handle_stop_does_not_stop_newer_run(policy_server):
    policy_server.auto_complete_after_s = None
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        h1 = arm.start_policy("pol_1", mode="shadow")
        assert h1.stop() is True

        h2 = arm.start_policy("pol_2", mode="shadow")
        stop_count_before = sum(1 for p, _ in policy_server.commands if p == "/api/v1/action/policy/stop")

        # Stale handle h1 must return False immediately without sending /policy/stop
        assert h1.stop() is False
        stop_count_after = sum(1 for p, _ in policy_server.commands if p == "/api/v1/action/policy/stop")
        assert stop_count_after == stop_count_before

        # Newer handle h2 still stops cleanly
        assert h2.stop() is True
        stop_count_final = sum(1 for p, _ in policy_server.commands if p == "/api/v1/action/policy/stop")
        assert stop_count_final == stop_count_before + 1


# ---- 5b. Regression tests for validation, fail-closed stop, and handle ownership ----


def test_run_policy_invalid_timeout_raises_before_start(policy_server):
    with policy_server.client.session(client_id="bad-to", safe_exit="off") as s:
        policy_server.commands.clear()
        for bad_timeout in (0, 0.0, -1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError):
                s.run_policy("pol_bad_to", mode="shadow", timeout_s=bad_timeout)
        assert policy_server.commands == []


def test_start_policy_malformed_ack_when_cancel_fails_closes_session(policy_server):
    policy_server.omit_start_action_id = True
    policy_server.fail_stop_command = True
    s = policy_server.client.session(client_id="bad-ack-fail", safe_exit="off").open()
    try:
        with pytest.raises(ArmConnectionError) as exc:
            s.start_policy("pol_bad_ack", mode="shadow")
        msg = str(exc.value).lower()
        assert "malformed" in msg or "action_id" in msg
        assert "closed" in msg
        assert s._ws is None
        assert not s.has_lease
        assert s._active_policy_handle is None
    finally:
        s.close()
    paths = [p for p, _ in policy_server.commands]
    assert paths.count("/api/v1/action/policy/start") == 1
    assert paths.count("/api/v1/action/policy/stop") == 1


def test_wait_policy_timeout_when_stop_fails_closes_session(policy_server):
    policy_server.auto_complete_after_s = None
    policy_server.fail_stop_command = True
    s = policy_server.client.session(client_id="wait-to-fail", safe_exit="off").open()
    try:
        handle = s.start_policy("pol_slow_fail", mode="shadow")
        with pytest.raises(ArmConnectionError) as exc:
            s.wait_policy(handle, timeout_s=0.15)
        msg = str(exc.value).lower()
        assert "timed out" in msg
        assert "stop could not be confirmed" in msg
        assert "closed" in msg
        assert s._ws is None
        assert not s.has_lease
        assert s._active_policy_handle is None
    finally:
        s.close()
    paths = [p for p, _ in policy_server.commands]
    assert paths.count("/api/v1/action/policy/stop") == 1


def test_wait_policy_rejects_foreign_handle_without_touching_state(policy_server):
    policy_server.auto_complete_after_s = None
    with policy_server.client.session(client_id="sess-1", safe_exit="off") as s1:
        h1 = s1.start_policy("pol_1", mode="shadow")
        s2 = policy_server.client.session(client_id="sess-2", safe_exit="off")
        foreign = PolicyHandle(
            action_id=h1.action_id,
            policy_id="pol_foreign",
            artifact_digest="",
            backend="rmlp",
            mode="shadow",
            _session=s2,
        )
        cmds_before = len(policy_server.commands)
        # Clear cached obs / simulate closed marker to prove wait_policy rejects before reading obs
        saved_obs = s1._obs
        s1._obs = None
        try:
            with pytest.raises(ValueError, match="different ArmSession"):
                s1.wait_policy(foreign, timeout_s=0.2)
        finally:
            s1._obs = saved_obs
        assert s1._active_policy_handle is h1
        assert len(policy_server.commands) == cmds_before
        assert h1.stop() is True


def test_stop_policy_completes_immediately_while_start_ack_is_pending(policy_server):
    policy_server.auto_complete_after_s = None
    policy_server.async_start_delay = True
    policy_server.start_delay_s = 0.5
    policy_server.start_received.clear()

    with policy_server.client.session(client_id="stop-during-start", safe_exit="off") as s:
        start_exc: list[BaseException] = []
        concurrent_exc: list[BaseException] = []

        def run_start() -> None:
            try:
                s.start_policy("pol_pending", mode="shadow")
            except BaseException as exc:
                start_exc.append(exc)

        t = threading.Thread(target=run_start, daemon=True)
        t.start()
        assert policy_server.start_received.wait(timeout=2.0)

        # Concurrent start_policy on the same session must fail fast with MOTION_BUSY
        try:
            s.start_policy("pol_concurrent", mode="shadow")
        except BaseException as exc:
            concurrent_exc.append(exc)
        assert len(concurrent_exc) == 1
        assert isinstance(concurrent_exc[0], ArmCommandRejected)
        assert concurrent_exc[0].code == "MOTION_BUSY"

        # stop_policy() must NOT block behind the 500 ms start ACK
        t0 = time.monotonic()
        stopped = s.stop_policy()
        elapsed = time.monotonic() - t0
        assert stopped is False  # server had not yet finished starting
        assert elapsed < 0.15

        t.join(timeout=3.0)
        assert not t.is_alive()
        assert len(start_exc) == 1
        assert isinstance(start_exc[0], ActionFailed)
        assert start_exc[0].code == "STOPPED"
        assert s._active_policy_handle is None
        assert s._policy_start_in_flight is False
        assert policy_server.action is not None
        assert policy_server.action["state"] == "cancelled"
        stop_cmds = [p for p, _ in policy_server.commands if p == "/api/v1/action/policy/stop"]
        assert len(stop_cmds) == 2


def test_wait_policy_keyboard_interrupt_stops_and_closes_when_stop_fails(policy_server, monkeypatch):
    policy_server.auto_complete_after_s = None

    # 1. Stop succeeds on KeyboardInterrupt -> sends /policy/stop, clears handle, keeps session open
    with policy_server.client.session(client_id="wait-kb-ok", safe_exit="off") as s:
        handle = s.start_policy("pol_kb_wait", mode="shadow")
        policy_server.commands.clear()

        def interrupt_wait(_timeout: float | None = None) -> bool:
            raise KeyboardInterrupt()

        monkeypatch.setattr(s._state, "wait", interrupt_wait)
        with pytest.raises(KeyboardInterrupt):
            s.wait_policy(handle, timeout_s=5.0)

        assert [p for p, _ in policy_server.commands] == ["/api/v1/action/policy/stop"]
        assert s._active_policy_handle is None
        assert s._ws is not None
        assert s.has_lease

    # 2. Stop fails on KeyboardInterrupt -> attempts /policy/stop, closes session, drops lease, re-raises
    policy_server.fail_stop_command = True
    s2 = policy_server.client.session(client_id="wait-kb-fail", safe_exit="off").open()
    try:
        handle2 = s2.start_policy("pol_kb_wait_fail", mode="shadow")
        policy_server.commands.clear()

        def interrupt_wait2(_timeout: float | None = None) -> bool:
            raise KeyboardInterrupt()

        monkeypatch.setattr(s2._state, "wait", interrupt_wait2)
        with pytest.raises(KeyboardInterrupt):
            s2.wait_policy(handle2, timeout_s=5.0)

        assert [p for p, _ in policy_server.commands] == ["/api/v1/action/policy/stop"]
        assert s2._active_policy_handle is None
        assert s2._ws is None
        assert not s2.has_lease
    finally:
        policy_server.fail_stop_command = False
        s2.close()


# ---- 6. Loop guard integration ---------------------------------------------


def test_guard_exempts_run_policy_and_restores_feed_after_start_policy(policy_server):
    policy_server.auto_complete_after_s = 0.4
    with Arm(policy_server.url, transport=policy_server.transport, enable=False, park_on_exit=False) as arm:
        arm.guard(0.2)
        res = arm.run_policy("pol_guard", mode="shadow", max_seconds=1.0)
        assert res.ok
        assert arm.session.has_lease

        # Async start_policy restores normal feed() responsibility after returning
        policy_server.auto_complete_after_s = None
        h = arm.start_policy("pol_async", mode="shadow")
        time.sleep(0.4)
        assert not arm.session.has_lease
        with pytest.raises(Exception) as exc:
            arm.feed()
        assert getattr(exc.value, "code", None) == "GUARD_TIMEOUT"
        assert h.action_id >= 10


# ---- 7. Python 3.8 compatibility & zero third-party imports ----------------


def test_rebot_zero_third_party_imports_and_py38_runtime_syntax():
    repo_root = str(pathlib.Path(__file__).resolve().parent.parent)
    code = (
        f"import sys\n"
        f"sys.path = [{repo_root!r}] + [p for p in sys.path if 'site-packages' not in p and 'dist-packages' not in p]\n"
        f"import rebot\n"
        f"assert rebot.PolicyHandle is not None\n"
        f"print(','.join(sorted(sys.modules.keys())))\n"
    )
    res = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = set(res.stdout.strip().split(","))
    for third_party in ("numpy", "scipy", "websockets", "httpx", "av", "pyarrow", "onnxruntime", "torch"):
        assert third_party not in loaded

    # AST check: no PEP 585/604 generics (list[...], X | Y) outside type annotations in rebot/
    rebot_dir = pathlib.Path(repo_root) / "rebot"
    for py_file in sorted(rebot_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.returns is not None:
                continue
            if isinstance(node, ast.AnnAssign):
                continue
            if isinstance(node, ast.arg) and node.annotation is not None:
                continue
            if isinstance(node, getattr(ast, "Match", ())):  # ast.Match exists from 3.10; on 3.8 the parse fails
                raise AssertionError(f"Python 3.10+ match statement in {py_file}:{node.lineno}")
            # Check runtime isinstance(..., X | Y)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "isinstance":
                if (
                    len(node.args) >= 2
                    and isinstance(node.args[1], ast.BinOp)
                    and isinstance(node.args[1].op, ast.BitOr)
                ):
                    raise AssertionError(f"Python 3.10+ union in isinstance at {py_file}:{node.lineno}")
