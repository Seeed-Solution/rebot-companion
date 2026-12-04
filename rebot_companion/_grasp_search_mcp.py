"""MCP adapter and epoch-fenced tool registration for ``grasp_search``.

Uses a single monotonic stop-epoch per ``Controller`` (stored in a ``WeakKeyDictionary`` and
updated in O(1) without holding any lock across network I/O, so ``e_stop`` and ``stop`` never
wait behind a blocked motion or ACK) and never mutates ``session.command``. On MCP cancellation,
``motion_lock`` is retained until the outer worker callable exits and stop is confirmed; if either
fails within ``_CANCEL_WAIT_S``, control authority is revoked via ``ctrl.shutdown()`` before
releasing ``motion_lock``.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Sequence
from typing import Annotated, Any

import anyio
from pydantic import Field

from rebot.detection import Detection, detection_evidence
from rebot.errors import ActionFailed
from rebot.grasp_search import run_grasp_search

from ._grasp_tool_docs import GRASP_SEARCH_TOOL_DESC

_EPOCH_LOCK = threading.Lock()
_STOP_EPOCH: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_CANCEL_WAIT_S = 5.0


def current_stop_epoch(ctrl: Any) -> int:
    with _EPOCH_LOCK:
        return _STOP_EPOCH.get(ctrl, 0)


def bump_stop_epoch(ctrl: Any) -> int:
    """Increment the monotonic stop epoch for ``ctrl`` in O(1) (never blocks on I/O)."""
    with _EPOCH_LOCK:
        nxt = _STOP_EPOCH.get(ctrl, 0) + 1
        _STOP_EPOCH[ctrl] = nxt
        return nxt


def _stop_and_confirm(ctrl: Any) -> bool:
    """Send stop to armd if a lease is held and return True only when confirmed."""
    bump_stop_epoch(ctrl)
    if getattr(ctrl, "read_only", False):
        return True
    s = getattr(ctrl, "session", None)
    if s is None or not getattr(s, "has_lease", False):
        return True
    if not ctrl._control_still_allowed():
        with ctrl._lock:
            ctrl._close_session_silent(s)
        return False
    try:
        s.stop()
        return True
    except Exception:
        return False


class _McpArmAdapter:
    """Minimal ``Arm``-compatible facade backed by an MCP ``Controller`` and active lease session."""

    def __init__(self, ctrl: Any, session: Any, cancel_check: Callable[[], None]) -> None:
        self._ctrl = ctrl
        self._session = session
        self._cancel_check = cancel_check
        self.schema = ctrl.schema()
        self.detector = ctrl.detector

    def state(self) -> Any:
        return self._ctrl.observation()

    def poses(self) -> list[dict]:
        return self._ctrl.client.get_poses()

    def move_to_pose(self, name: str, speed_scale: float = 0.3, timeout: float | None = None) -> Any:
        self._cancel_check()
        return self._session.move_to_pose(name, speed_scale=speed_scale, timeout=timeout)

    def move_joints(
        self, positions: Sequence[float], duration: float | None = None, timeout: float | None = None
    ) -> Any:
        self._cancel_check()
        return self._session.move_to(positions, duration=duration, timeout=timeout)

    def grasp(
        self,
        det: Detection,
        timeout: float | None = None,
        task: str | None = None,
    ) -> Any:
        self._cancel_check()
        caps = getattr(self.schema, "capabilities", None)
        ev = detection_evidence(det) if (isinstance(caps, dict) and caps.get("grasp_backends")) else None
        ev_kw = {"evidence": ev} if ev else {}
        return self._session.grasp(
            det.label,
            det.box_norm,
            frame_id=det.frame_id,
            ts_ms=det.ts_ms,
            timeout=timeout,
            task=task,
            **ev_kw,
        )


def mcp_grasp_search(
    ctrl: Any,
    label: str,
    poses: Sequence[str] | None = None,
    speed_scale: float = 0.3,
    min_score: float = 0.3,
    task: str | None = None,
    max_poses: int = 4,
    timeout_s: float = 120.0,
    *,
    _start_epoch: int | None = None,
) -> dict[str, Any]:
    """Execute ``grasp_search`` through ``Controller.actuator()`` fenced by stop epoch."""
    start_epoch = current_stop_epoch(ctrl) if _start_epoch is None else _start_epoch

    def cancel_check() -> None:
        if current_stop_epoch(ctrl) != start_epoch:
            raise ActionFailed("CANCELLED", "grasp_search stopped")

    cancel_check()
    session = ctrl.actuator()
    cancel_check()
    adapter = _McpArmAdapter(ctrl, session, cancel_check)
    res = run_grasp_search(
        adapter,
        label,
        poses=poses,
        speed_scale=speed_scale,
        min_score=min_score,
        task=task,
        max_poses=max_poses,
        timeout_s=timeout_s,
        cancel_check=cancel_check,
    )
    return {
        "holding": res.holding,
        "visited": res.visited,
        "winner": res.winner,
        "grasp": ctrl._action_dict(res.grasp) if res.grasp is not None else None,
        "code": res.code,
    }


def register_grasp_search_tool(
    tool_decorator: Callable[..., Any],
    ctrl: Any,
    motion_lock: anyio.Lock,
    stop_limiter: anyio.CapacityLimiter,
    tool_fail_cls: type[Exception],
) -> None:
    """Register ``grasp_search`` on the MCP server with pre-dispatch epoch fencing and lock retention."""

    @tool_decorator(GRASP_SEARCH_TOOL_DESC)
    async def grasp_search(
        label: Annotated[str, Field(min_length=1, max_length=128)],
        poses: Annotated[list[str] | None, Field(max_length=16)] = None,
        speed_scale: Annotated[float, Field(ge=0.1, le=0.5)] = 0.3,
        min_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.3,
        task: str | None = None,
        max_poses: Annotated[int, Field(ge=1, le=16)] = 4,
        timeout_s: Annotated[float, Field(gt=0, le=600)] = 120.0,
    ) -> dict:
        if motion_lock.locked():
            raise tool_fail_cls("BUSY", "another motion tool call is running")
        async with motion_lock:
            start_epoch = current_stop_epoch(ctrl)
            done_event = threading.Event()

            def _worker() -> dict[str, Any]:
                try:
                    return ctrl.grasp_search(
                        label, poses, speed_scale, min_score, task, max_poses, timeout_s,
                        _start_epoch=start_epoch,
                    )
                finally:
                    done_event.set()

            try:
                return await anyio.to_thread.run_sync(_worker, abandon_on_cancel=True)
            except anyio.get_cancelled_exc_class():
                with anyio.CancelScope(shield=True):
                    stop_ok = await anyio.to_thread.run_sync(
                        lambda: _stop_and_confirm(ctrl), limiter=stop_limiter
                    )
                    worker_exited = await anyio.to_thread.run_sync(
                        lambda: done_event.wait(timeout=_CANCEL_WAIT_S), limiter=stop_limiter
                    )
                    if not stop_ok or not worker_exited:
                        await anyio.to_thread.run_sync(ctrl.shutdown, limiter=stop_limiter)
                raise
            except BaseException:
                bump_stop_epoch(ctrl)
                raise
