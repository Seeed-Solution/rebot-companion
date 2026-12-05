"""Standalone PolicyRunner session-lifecycle message-trace parity tests.

Recorded BEFORE extracting session lifecycle into ``rebot_companion/policy_session.py``
and verified identical after extraction.
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import pytest

import rebot_companion.policy_runner as pr
from rebot.client import ArmSession
from rebot_companion.policy_runner import Policy, PolicyRunner, _InferenceWorker


class _TraceCamera:
    def __init__(self, trace: list[Any], image_shape: tuple[int, int] = (48, 64)) -> None:
        self._trace = trace
        self._frame = np.zeros((image_shape[0], image_shape[1], 3), dtype=np.uint8)

    def start(self) -> None:
        self._trace.append(("camera.start",))

    def wait_first(self, timeout: float) -> None:
        self._trace.append(("camera.wait_first", timeout))

    def latest(self) -> tuple[float, np.ndarray]:
        return (time.monotonic(), self._frame)

    def close(self) -> None:
        self._trace.append(("camera.close",))


class _TraceImgIOPolicy(Policy):
    name = "trace_img_io"
    fps = 20
    image_key = "observation.images.recamera"
    image_size = (48, 64)

    def __init__(self) -> None:
        self.last_io_updates: dict[str, Any] = {}

    def select(self, obs: dict[str, Any], step: int, t: float) -> np.ndarray | None:
        if step == 0:
            self.last_io_updates = {"pump": True}
            return np.array(obs["observation.state"], dtype=float)
        return None


def _install_trace_hooks(armd, monkeypatch, trace: list[Any], runner_box: dict[str, PolicyRunner]) -> None:
    orig_rest = armd.rest
    orig_handle = armd.handle
    orig_init = ArmSession.__init__
    orig_open = ArmSession.open
    orig_torque = ArmSession.torque
    orig_stop = ArmSession.stop
    orig_unload = ArmSession.unload
    orig_close = ArmSession.close
    orig_worker_close = _InferenceWorker.close
    servo_seen = False

    def traced_rest(request):
        trace.append(("rest", request.method, request.url.path))
        return orig_rest(request)

    def traced_handle(conn, msg, kind, local_gen, label, last_seq, last_req):
        nonlocal servo_seen
        if kind == "acquire_lease":
            trace.append(("ws", "acquire_lease", msg.get("client_id")))
        elif kind == "release_lease":
            trace.append(("ws", "release_lease", msg.get("client_id")))
        elif kind == "command":
            trace.append(("ws", "command", msg.get("path")))
        elif kind == "servo" and not servo_seen:
            servo_seen = True
            trace.append(("ws", "servo_first"))
        return orig_handle(conn, msg, kind, local_gen, label, last_seq, last_req)

    def traced_init(self, client, **kwargs):
        trace.append(
            (
                "session.init",
                {
                    "client_id": kwargs.get("client_id"),
                    "safe_exit": kwargs.get("safe_exit"),
                    "connect_timeout": kwargs.get("connect_timeout"),
                    "obs_hz": kwargs.get("obs_hz"),
                    "send_timeout": kwargs.get("send_timeout"),
                },
            )
        )
        return orig_init(self, client, **kwargs)

    def traced_open(self):
        trace.append(("session.open", self.ws_url.split("/api/v1/ws", 1)[1]))
        return orig_open(self)

    def traced_torque(self, enable):
        runner = runner_box["runner"]
        trace.append(("session.torque", bool(enable), bool(runner._torque_sent)))
        return orig_torque(self, enable)

    def traced_stop(self):
        trace.append(("session.stop",))
        return orig_stop(self)

    def traced_unload(self, wait=True, timeout=None):
        trace.append(("session.unload", bool(wait), timeout))
        return orig_unload(self, wait=wait, timeout=timeout)

    def traced_close(self, release=True):
        trace.append(("session.close", bool(release)))
        return orig_close(self, release=release)

    def traced_worker_close(self, timeout=1.0):
        trace.append(("worker.close", timeout))
        return orig_worker_close(self, timeout=timeout)

    monkeypatch.setattr(armd, "rest", traced_rest)
    monkeypatch.setattr(armd.transport, "handler", traced_rest)
    monkeypatch.setattr(armd, "handle", traced_handle)
    monkeypatch.setattr(ArmSession, "__init__", traced_init)
    monkeypatch.setattr(ArmSession, "open", traced_open)
    monkeypatch.setattr(ArmSession, "torque", traced_torque)
    monkeypatch.setattr(ArmSession, "stop", traced_stop)
    monkeypatch.setattr(ArmSession, "unload", traced_unload)
    monkeypatch.setattr(ArmSession, "close", traced_close)
    monkeypatch.setattr(_InferenceWorker, "close", traced_worker_close)


def test_standalone_arm_session_importable_from_policy_runner():
    assert pr.ArmSession is ArmSession


def test_standalone_lifecycle_trace_normal_run_with_camera_and_io(armd, monkeypatch):
    armd.devplat = True
    trace: list[Any] = []
    runner_box: dict[str, PolicyRunner] = {}
    _install_trace_hooks(armd, monkeypatch, trace, runner_box)

    cam = _TraceCamera(trace)
    policy = _TraceImgIOPolicy()

    def io_sender(updates: dict[str, Any]) -> None:
        trace.append(("io.send", dict(updates)))

    r = PolicyRunner(
        armd.client,
        policy,
        camera=cam,
        max_seconds=2.0,
        max_steps=1,
        connect_timeout=4.5,
        send_timeout_s=1.0,
        sender_join_s=2.0,
        io_sender=io_sender,
    )
    runner_box["runner"] = r
    res = r.run()

    expected_client_id = f"rebot-policy-{os.getpid()}"
    expected_trace = [
        ("rest", "GET", "/api/v1/observation/schema"),
        ("rest", "GET", "/api/v1/safety/describe"),
        ("rest", "GET", "/api/v1/observation/schema"),
        ("camera.start",),
        ("camera.wait_first", 4.5),
        (
            "session.init",
            {
                "client_id": expected_client_id,
                "safe_exit": "off",
                "connect_timeout": 4.5,
                "obs_hz": 50,
                "send_timeout": 1.0,
            },
        ),
        ("session.open", "?obs_hz=50"),
        ("rest", "GET", "/api/v1/observation/schema"),
        ("ws", "acquire_lease", expected_client_id),
        ("session.torque", True, True),
        ("ws", "command", "/api/v1/torque"),
        ("io.send", {"pump": True}),
        ("ws", "servo_first"),
        ("io.send", {"pump": False}),
        ("session.stop",),
        ("ws", "command", "/api/v1/motion/stop"),
        ("session.unload", True, 30.0),
        ("ws", "command", "/api/v1/motion/unload"),
        ("worker.close", 1.0),
        ("session.close", True),
        ("ws", "release_lease", expected_client_id),
        ("camera.close",),
    ]

    assert res.reason == "max_steps", res
    assert res.parked is True
    assert trace == expected_trace
    print("NORMAL_TRACE:", trace)


def test_standalone_lifecycle_trace_pre_stream_exception_parks_and_reraises(armd, monkeypatch):
    armd.devplat = True
    trace: list[Any] = []
    runner_box: dict[str, PolicyRunner] = {}
    _install_trace_hooks(armd, monkeypatch, trace, runner_box)

    cam = _TraceCamera(trace)
    policy = _TraceImgIOPolicy()

    def boom_after_torque(self):
        trace.append(("prepare.boom",))
        raise RuntimeError("pre-stream failure")

    r = PolicyRunner(
        armd.client,
        policy,
        camera=cam,
        client_id="trace-prestream-client",
        connect_timeout=3.5,
        max_seconds=2.0,
    )
    runner_box["runner"] = r
    monkeypatch.setattr(PolicyRunner, "_resolve_obs_age", boom_after_torque)

    with pytest.raises(RuntimeError, match="pre-stream failure"):
        r.run()

    expected_trace = [
        ("rest", "GET", "/api/v1/observation/schema"),
        ("rest", "GET", "/api/v1/safety/describe"),
        ("rest", "GET", "/api/v1/observation/schema"),
        ("rest", "GET", "/api/v1/sandbox/state"),
        ("camera.start",),
        ("camera.wait_first", 3.5),
        (
            "session.init",
            {
                "client_id": "trace-prestream-client",
                "safe_exit": "off",
                "connect_timeout": 3.5,
                "obs_hz": 50,
                "send_timeout": 1.0,
            },
        ),
        ("session.open", "?obs_hz=50"),
        ("rest", "GET", "/api/v1/observation/schema"),
        ("ws", "acquire_lease", "trace-prestream-client"),
        ("session.torque", True, True),
        ("ws", "command", "/api/v1/torque"),
        ("prepare.boom",),
        ("session.stop",),
        ("ws", "command", "/api/v1/motion/stop"),
        ("session.unload", True, 30.0),
        ("ws", "command", "/api/v1/motion/unload"),
        ("session.close", True),
        ("ws", "release_lease", "trace-prestream-client"),
        ("camera.close",),
    ]

    assert r.result.parked is True
    assert trace == expected_trace
    print("PRESTREAM_TRACE:", trace)
