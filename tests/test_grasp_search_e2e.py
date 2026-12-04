"""End-to-end tests of Arm.grasp_search / grasp_search_dry_run against real ``armd --follower mock``.

Runs when ``ARMD_BIN`` points to an armd binary (and ``ARMD_PROFILE`` points to the B601-DM profile).
Always binds ephemeral ports >= 19000 (never 18765/18001/18990) and terminates only its own recorded PIDs.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from rebot import Arm, ArmdClient, DetectorUnavailable, RebotError
from rebot.grasp_search import CURRENT_VIEW

ARMD_BIN = os.environ.get("ARMD_BIN")
pytestmark = pytest.mark.skipif(not ARMD_BIN, reason="set ARMD_BIN to an armd binary to run")

DEFAULT_PROFILE = Path(
    "/home/harvest/project/_worktrees/armd-jog-a1/kits/recamera-b601dm/profile/rebot-b601dm.json"
)
FORBIDDEN_PORTS = {18765, 18001, 18990}


def _free_high_port() -> int:
    for port in range(19100, 19900):
        if port in FORBIDDEN_PORTS:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port found in 19100..19899")


@contextlib.contextmanager
def _empty_detector() -> Iterator[tuple[int, dict[str, int]]]:
    port = _free_high_port()
    state = {"frame_id": 0, "triggers": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/api/mode"):
                self._send_json(200, {"api_version": 2, "mode": "off", "per_request_pipelines": True})
            elif self.path.startswith("/api/results/latest"):
                self._send_json(
                    200, {"api_version": 2, "frame_id": state["frame_id"], "age_ms": 5, "detections": []}
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            if length > 0:
                self.rfile.read(length)
            if self.path.startswith("/api/trigger"):
                state["frame_id"] += 1
                state["triggers"] += 1
                self._send_json(
                    200,
                    {
                        "api_version": 2,
                        "success": True,
                        "instance_id": "stub-1",
                        "frame_id": state["frame_id"],
                        "ts_ms": int(time.time() * 1000),
                        "age_ms": 0,
                        "detections": [],
                        "pipelines": {"yolo": {"ran": True, "ms": 1.0}},
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

    srv = HTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield port, state
    finally:
        srv.shutdown()
        srv.server_close()


@contextlib.contextmanager
def _running_armd(work: Path, detector_url: str) -> Iterator[tuple[str, int]]:
    profile = Path(os.environ.get("ARMD_PROFILE") or DEFAULT_PROFILE)
    if not profile.is_file():
        pytest.skip(f"B601-DM profile not found at {profile}; set ARMD_PROFILE")
    port = _free_high_port()
    env = dict(
        os.environ,
        PORT=str(port),
        ARMD_LOG_DIR="off",
        ARMD_BLACKBOX_DIR="off",
        ARMD_GRASP_SETUP=str(work / "grasp_setup.json"),
        ARMD_POSES=str(work / "poses.json"),
        ARMD_KEEPOUT=str(work / "keepout.json"),
        ARMD_DETECTOR_URL=detector_url,
    )
    with open(work / "armd.log", "wb") as log:
        proc = subprocess.Popen(
            [ARMD_BIN, "--follower", "mock", "--config", str(profile)],
            env=env,
            cwd=work,
            stdout=log,
            stderr=log,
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
                        pytest.fail(f"armd did not start; log: {(work / 'armd.log').read_text()[-2000:]}")
                    time.sleep(0.2)
            yield url, port
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(5)


def test_mock_armd_grasp_search_not_found_and_dry_run(tmp_path):
    """Real armd --follower mock with empty fresh detector: dry-run -> SEARCH_REQUIRED, search -> TARGET_NOT_FOUND."""
    with _empty_detector() as (det_port, det_state):
        with _running_armd(tmp_path, f"http://127.0.0.1:{det_port}") as (url, armd_port):
            assert armd_port >= 19000 and det_port >= 19000
            with Arm(url) as arm:
                arm.home()
                home_pos = list(arm.state().positions)
                p_inspect = list(home_pos)
                p_inspect[0] += 0.15
                p_scan = list(home_pos)
                p_scan[0] -= 0.15
                arm.save_pose("inspect", positions=p_inspect)
                arm.save_pose("scan_1", positions=p_scan)

                pos_before = list(arm.state().positions)
                dr = arm.grasp_search_dry_run("cup", speed_scale=0.3)
                assert dr.reachable is False
                assert dr.code == "SEARCH_REQUIRED"
                assert dr.views == [CURRENT_VIEW, "inspect", "scan_1"]
                assert arm.state().positions == pytest.approx(pos_before, abs=1e-3)

                res = arm.grasp_search("cup", speed_scale=0.3)
                assert res.holding is False
                assert res.code == "TARGET_NOT_FOUND"
                assert res.winner is None and res.grasp is None
                assert [v["pose"] for v in res.visited] == [CURRENT_VIEW, "inspect", "scan_1"]
                assert arm.state().positions[0] == pytest.approx(p_scan[0], abs=0.02)
                assert det_state["triggers"] >= 4


def test_mock_armd_no_detector_propagates_detection_unavailable(tmp_path):
    """Real armd --follower mock with no detector listening: propagates DETECTION_UNAVAILABLE."""
    with _running_armd(tmp_path, "http://127.0.0.1:9") as (url, armd_port):
        assert armd_port >= 19000
        with Arm(url) as arm:
            with pytest.raises(ValueError, match="speed_scale"):
                arm.grasp_search("cup", speed_scale=0.6)
            with pytest.raises(DetectorUnavailable) as exc_dr:
                arm.grasp_search_dry_run("cup")
            assert exc_dr.value.code == "DETECTION_UNAVAILABLE"
            with pytest.raises(DetectorUnavailable) as exc_gs:
                arm.grasp_search("cup")
            assert exc_gs.value.code == "DETECTION_UNAVAILABLE"
