"""Teach v1 helpers: sequence steps, sequence run results and recordings (armd capability ``teach``).

A sequence is an ordered list of steps stored in armd (``sequences.json``)::

    from rebot import Arm
    from rebot.teach import gripper_step, pose_step, wait_step

    with Arm() as arm:
        arm.save_sequence("pick_demo", [
            pose_step("scan", speed_scale=0.3),
            gripper_step("open"),
            pose_step("bin_a", speed_scale=0.3),
            wait_step(1.0),
        ])
        result = arm.run_sequence("pick_demo", repeat=2)
        print(result.steps)                     # per-step progress seen during the run

Pose steps may name a pose (``pose_step("scan")``); :meth:`rebot.Arm.save_sequence` replaces the name with
the pose's stable ``pose_id`` before sending, as armd stores references by id.
"""

from __future__ import annotations

from typing import Any, List, Optional

GRIPPER_ACTIONS = ("open", "close", "move")
POSE_GRIPPER = ("keep", "pose")
REPLAY_SPEEDS = (0.5, 1.0)
WAIT_MAX_S = 60.0
MAX_STEPS = 200


def pose_step(pose: str, speed_scale: float = 0.3, gripper: str = "keep", pose_id: Optional[str] = None) -> dict:
    """Move to a saved pose. ``pose``: its name (resolved to ``pose_id`` on save) or pass ``pose_id``.

    ``gripper``: ``"keep"`` leaves the gripper as it is (default), ``"pose"`` also moves it to the pose's value.
    """
    if not 0.1 <= float(speed_scale) <= 1.0:
        raise ValueError("speed_scale must be within 0.1..1.0")
    if gripper not in POSE_GRIPPER:
        raise ValueError(f"gripper must be one of {POSE_GRIPPER}")
    step: dict = {"type": "pose", "speed_scale": float(speed_scale), "gripper": gripper}
    if pose_id is not None:
        step["pose_id"] = str(pose_id)
    else:
        step["pose"] = str(pose)
    return step


def gripper_step(action: str, fraction: Optional[float] = None) -> dict:
    """``"open"``, ``"close"`` or ``"move"`` with ``fraction`` (0 closed .. 1 open)."""
    if action not in GRIPPER_ACTIONS:
        raise ValueError(f"action must be one of {GRIPPER_ACTIONS}")
    step: dict = {"type": "gripper", "action": action}
    if action == "move":
        if fraction is None or not 0.0 <= float(fraction) <= 1.0:
            raise ValueError("gripper move needs fraction within 0..1")
        step["fraction"] = float(fraction)
    return step


def wait_step(seconds: float) -> dict:
    """Pause for ``seconds`` (0..60). A stop, fault or lease loss ends the run also during the wait."""
    if not 0.0 <= float(seconds) <= WAIT_MAX_S:
        raise ValueError(f"wait must be within 0..{WAIT_MAX_S:g} s")
    return {"type": "wait", "s": float(seconds)}


def replay_step(episode_id: str, speed: float = 1.0, gripper: bool = True) -> dict:
    """Replay a recorded episode (``speed`` 0.5 or 1.0; ``gripper=False`` keeps the gripper still)."""
    if float(speed) not in REPLAY_SPEEDS:
        raise ValueError(f"speed must be one of {REPLAY_SPEEDS}")
    return {"type": "replay", "episode_id": str(episode_id), "speed": float(speed), "gripper": bool(gripper)}


def check_steps(steps: List[dict]) -> None:
    """Client-side checks before sending (armd validates again)."""
    if not steps:
        raise ValueError("a sequence needs at least one step")
    if len(steps) > MAX_STEPS:
        raise ValueError(f"a sequence has at most {MAX_STEPS} steps")
    for i, st in enumerate(steps):
        kind = st.get("type") if isinstance(st, dict) else None
        if kind not in ("pose", "gripper", "wait", "replay"):
            raise ValueError(f"step {i}: type must be pose, gripper, wait or replay, got {kind!r}")


class SequenceResult:
    """Outcome of :meth:`rebot.Arm.run_sequence`.

    ``steps``: one entry per (repeat, step) seen during the run, in order:
    ``{"repeat_index", "step_index", "step_type", "phase", "t_s"}`` (``t_s`` seconds after the start).
    Observations arrive at ``obs_hz``, so a step shorter than one observation period can be missing.
    ``ok`` is False when the run failed; :meth:`rebot.Arm.run_sequence` then raises
    :class:`rebot.ActionFailed` whose ``result`` attribute is this object. ``episodes``: ids of the episodes
    a run with ``record`` saved (one per completed repeat).
    """

    def __init__(self, sequence: dict, repeats: int) -> None:
        self.sequence_id: str = str(sequence.get("id") or "")
        self.name: str = str(sequence.get("name") or "")
        self.repeats = int(repeats)
        self.steps: List[dict] = []
        self.action: Any = None
        self.ok = False
        self.code: Optional[str] = None
        self.message: str = ""
        self.duration_s = 0.0
        self.expected_duration_s: Optional[float] = None
        self.episodes: List[str] = []
        self._t0: Optional[float] = None

    def _progress(self, action: Any, now: float) -> None:
        if self._t0 is None:
            self._t0 = now
        self.action = action
        if getattr(action, "episodes", None):
            self.episodes = list(action.episodes)
        if action.step_index is None:
            return
        key = (action.repeat_index, action.step_index)
        last = self.steps[-1] if self.steps else None
        if last is not None and (last["repeat_index"], last["step_index"]) == key:
            if action.phase and action.phase != last["phase"]:
                last["phase"] = action.phase
            return
        self.steps.append(
            {
                "repeat_index": action.repeat_index,
                "step_index": action.step_index,
                "step_type": action.step_type,
                "phase": action.phase,
                "t_s": round(now - self._t0, 3),
            }
        )

    @property
    def failed_step(self) -> Optional[dict]:
        """The step that was running when the run failed (None after a successful run); armd's
        ``failed_step`` when it reports one, else the last step seen."""
        if self.ok:
            return None
        idx = getattr(self.action, "failed_step", None)
        if idx is not None:
            for st in reversed(self.steps):
                if st["step_index"] == idx:
                    return st
            return {
                "repeat_index": getattr(self.action, "repeat_index", None),
                "step_index": idx,
                "step_type": getattr(self.action, "step_type", None),
                "phase": None,
                "t_s": None,
            }
        return self.steps[-1] if self.steps else None

    def to_dict(self) -> dict:
        return {
            "sequence_id": self.sequence_id,
            "name": self.name,
            "ok": self.ok,
            "code": self.code,
            "message": self.message,
            "repeats": self.repeats,
            "steps": [dict(s) for s in self.steps],
            "failed_step": self.failed_step,
            "episodes": list(self.episodes),
            "duration_s": round(self.duration_s, 3),
            "expected_duration_s": self.expected_duration_s,
        }

    def __repr__(self) -> str:
        state = "ok" if self.ok else f"failed {self.code}"
        return f"SequenceResult({self.name!r}, {state}, {len(self.steps)} steps seen)"


class Recording:
    """A recording started by :meth:`rebot.Arm.record`; ``episode`` is the saved sidecar after the block."""

    def __init__(self, start_ack: dict, dataset: Optional[str], task: Optional[str]) -> None:
        self.recording_id: Optional[str] = start_ack.get("recording_id")
        self.owner: Optional[str] = start_ack.get("owner")
        self.dataset = dataset
        self.task = task
        self.episode: Optional[dict] = None
        self.discarded = False

    @property
    def episode_id(self) -> Optional[str]:
        return None if self.episode is None else self.episode.get("id")

    def __repr__(self) -> str:
        state = "discarded" if self.discarded else (f"episode {self.episode_id}" if self.episode else "recording")
        return f"Recording({self.recording_id!r}, {state})"


__all__ = [
    "pose_step",
    "gripper_step",
    "wait_step",
    "replay_step",
    "check_steps",
    "SequenceResult",
    "Recording",
]
