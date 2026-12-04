"""Unit tests for SDK grasp_search / grasp_search_dry_run and MCP grasp_search."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
from http_mock import MockTransport, Request, Response

import rebot.grasp_search as gs
from rebot import (
    ActionFailed,
    ActionResult,
    ActionStatus,
    Arm,
    ArmCommandRejected,
    ArmFaultError,
    ArmStatus,
    DetectorUnavailable,
    GraspSearchDryRunResult,
    GraspSearchResult,
    MotionTimeout,
    UnsupportedError,
)
from rebot.client import ObservationSchema
from rebot.grasp_search import CURRENT_VIEW, box_iou, is_full_view, run_grasp_search, run_grasp_search_dry_run


def _box(label: str, score: float, b: tuple[float, float, float, float]) -> dict[str, Any]:
    return {"format": "xyxy", "class_name": label, "confidence": score, "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3]}


def _status(safety: str = "Armed", action_state: str | None = None, pos: list[float] | None = None) -> ArmStatus:
    act = ActionStatus(id=1, kind="move_to", state=action_state) if action_state else None
    return ArmStatus(
        timestamp=1.0,
        positions=list(pos) if pos else [0.0] * 7,
        velocities=[0.0] * 7,
        torques=[0.0] * 7,
        temperatures=[30.0] * 7,
        is_torqued=(safety in ("Armed", "Moving")),
        safety_state=safety,
        epoch_id=1,
        action=act,
        fault={"code": "THERMAL_TRIP", "message": "hot", "recoverable": False} if safety == "Fault" else None,
    )


def _act_res(kind: str, holding: bool | None = None, code: str | None = None) -> ActionResult:
    return ActionResult(ActionStatus(id=10, kind=kind, state="done", holding=holding, code=code), _status(), {}, 0.1)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


@dataclass
class FakeDetector:
    by_pose: dict[str, list[Any]] = field(default_factory=dict)
    pose_fn: Callable[[], str] = lambda: CURRENT_VIEW
    clock: FakeClock | None = None
    step_s: float = 0.05
    trigger_supported: bool | None = True
    calls: list[dict[str, Any]] = field(default_factory=list)
    _fid: int = 1

    def detect_once(self, wait_ms: int = 2500, pipelines: Any = None) -> dict[str, Any]:
        pose = self.pose_fn()
        self.calls.append({"pose": pose, "wait_ms": wait_ms, "pipelines": pipelines})
        if self.clock is not None:
            self.clock.advance(self.step_s)
        item = self.by_pose[pose].pop(0) if self.by_pose.get(pose) else {"detections": []}
        if isinstance(item, BaseException):
            raise item
        fid = item["frame_id"] if "frame_id" in item else self._fid
        if isinstance(fid, int) and fid >= self._fid:
            self._fid = fid + 1
        raw: dict[str, Any] = {
            "success": item.get("success", True),
            "ts_ms": item.get("ts_ms", 1000 + (fid or 0)),
            "detections": item.get("detections", []),
        }
        if fid is not None:
            raw["frame_id"] = fid
        for k in ("age_ms", "instance_id", "timeout"):
            if k in item:
                raw[k] = item[k]
        return {
            "frame_id": fid,
            "ts_ms": raw["ts_ms"],
            "timeout": bool(item.get("timeout")) or raw["success"] is False,
            "pipelines": ["yolo"],
            "raw": raw,
        }


class FakeArm:
    def __init__(
        self,
        *,
        saved: list[str] | None = None,
        status: ArmStatus | None = None,
        detector: FakeDetector | None = None,
        caps: dict[str, Any] | None = None,
        clock: FakeClock | None = None,
        move_step_s: float = 0.1,
        pose_positions: dict[str, list[float]] | None = None,
    ) -> None:
        self._saved = [{"name": n, "positions": [0.0] * 7} for n in (saved or [])]
        self._pose_pos: dict[str, list[float]] = dict(pose_positions or {})
        self._status = status or _status("Armed", pos=[0.1, 0.2, 0.0, 0.0, 0.0, 1.5, 0.0])
        self.pose = CURRENT_VIEW
        self.clock = clock
        self.move_step_s = move_step_s
        self.on_state: Callable[[], None] | None = None
        self.on_move: Callable[[str, int], None] | None = None
        self.detector = detector or FakeDetector(clock=clock)
        self.detector.pose_fn = lambda: self.pose
        c = {"version": 12, "poses": True, "grasp": True, "grasp_tasks": True}
        if caps:
            c.update(caps)
        self.schema = ObservationSchema(
            dof=7, joint_names=[f"j{i}" for i in range(7)], limits=[], fields=[], capabilities=c
        )
        self.moves: list[dict[str, Any]] = []
        self.joint_moves: list[dict[str, Any]] = []
        self.grasps: list[dict[str, Any]] = []
        self.dry_runs: list[dict[str, Any]] = []
        self.move_error: dict[str, BaseException] = {}
        self.grasp_error: BaseException | None = None
        self.dry_run_reply: tuple[bool, str | None, str | None] = (True, None, None)

    def state(self) -> ArmStatus:
        if self.on_state is not None:
            self.on_state()
        return self._status

    def poses(self) -> list[dict[str, Any]]:
        return list(self._saved)

    def feed(self) -> None:
        pass

    def move_to_pose(self, name: str, speed_scale: float = 0.3, timeout: float | None = None) -> ActionResult:
        self.moves.append({"name": name, "speed_scale": speed_scale, "timeout": timeout})
        if self.clock is not None:
            self.clock.advance(self.move_step_s)
        if name in self.move_error:
            raise self.move_error[name]
        self.pose = name
        if self.on_move is not None:
            self.on_move(name, len(self.moves))
        if name in self._pose_pos:
            self._status = _status(self._status.safety_state, pos=self._pose_pos[name])
        return _act_res("move_to_pose")

    def move_joints(
        self, positions: list[float], duration: float | None = None, timeout: float | None = None
    ) -> ArmStatus:
        self.joint_moves.append({"positions": list(positions), "duration": duration, "timeout": timeout})
        if self.clock is not None:
            self.clock.advance(self.move_step_s)
        self.pose = CURRENT_VIEW
        self._status = _status(self._status.safety_state, pos=positions)
        return self._status

    def grasp(self, det: Any, timeout: float | None = None, task: str | None = None) -> ActionResult:
        self.grasps.append({"det": det, "pose": self.pose, "timeout": timeout, "task": task})
        if self.grasp_error is not None:
            raise self.grasp_error
        return _act_res("grasp", holding=True)

    def grasp_dry_run(self, det: Any, timeout: float | None = None, task: str | None = None):
        self.dry_runs.append({"det": det, "pose": self.pose, "task": task})
        return self.dry_run_reply


def test_border_margin_strict_gt_2pct_and_iou():
    assert is_full_view((0.021, 0.021, 0.979, 0.979)) is True
    assert is_full_view((0.02, 0.2, 0.5, 0.5)) is False
    assert is_full_view((0.2, 0.02, 0.5, 0.5)) is False
    assert is_full_view((0.2, 0.2, 0.98, 0.5)) is False
    assert is_full_view((0.2, 0.2, 0.5, 0.98)) is False
    assert box_iou((0.2, 0.2, 0.4, 0.4), (0.2, 0.2, 0.4, 0.4)) == pytest.approx(1.0)
    assert box_iou((0.2, 0.2, 0.5, 0.5), (0.2, 0.2, 0.35, 0.5)) == pytest.approx(0.5)
    assert box_iou((0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.7, 0.7)) == 0.0
    assert box_iou((0.0, 0.0, 0.2, 0.2), (0.0, 0.0, 0.0, 0.0)) == 0.0


def test_validation_and_view_planning_including_pose_named_current():
    arm = FakeArm(saved=["inspect", "scan_1"])
    for bad in (0.51, 0.8, 0.05, True, float("nan")):
        with pytest.raises(ValueError, match="speed_scale"):
            run_grasp_search(arm, "cup", speed_scale=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="label"):
        run_grasp_search(arm, " ")
    with pytest.raises(ValueError, match="not a string"):
        run_grasp_search(arm, "cup", poses="scan_1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_poses"):
        run_grasp_search(arm, "cup", max_poses=0)
    with pytest.raises(ValueError, match="timeout_s"):
        run_grasp_search(arm, "cup", timeout_s=0)

    arm2 = FakeArm(saved=["scan_b", "inspect", "scan_a", "current"])
    res = run_grasp_search(arm2, "cup", poses=["current", "inspect", "scan_a", "current"], max_poses=4)
    assert res.code == "TARGET_NOT_FOUND"
    assert [v["pose"] for v in res.visited] == [CURRENT_VIEW, "inspect", "current", "scan_a"]
    assert [m["name"] for m in arm2.moves] == ["inspect", "current", "scan_a"]

    arm3 = FakeArm(saved=["inspect", "scan_1"], status=_status("Moving"))
    assert [v["pose"] for v in run_grasp_search(arm3, "cup").visited] == ["inspect", "scan_1"]


def test_global_ranking_border_rule_exact_half_iou_and_reacquire():
    # Exact 0.5 IoU float boundary (0.2, 0.2, 0.5, 0.5) vs (0.2, 0.2, 0.35, 0.5) -> 0.49999999999999994 accepted
    det = FakeDetector(
        by_pose={
            CURRENT_VIEW: [{"detections": [_box("cup", 0.85, (0.3, 0.3, 0.5, 0.5))]}],
            "inspect": [{"detections": [_box("cup", 0.96, (0.02, 0.3, 0.25, 0.6))]}],
            "scan_1": [
                {"detections": [_box("cup", 0.92, (0.20, 0.20, 0.50, 0.50))]},
                {"detections": [_box("cup", 0.91, (0.20, 0.20, 0.35, 0.50))], "frame_id": 99},
            ],
            "scan_2": [{"detections": [_box("cup", 0.60, (0.4, 0.4, 0.6, 0.6))]}],
        }
    )
    arm = FakeArm(saved=["inspect", "scan_1", "scan_2"], detector=det)
    res = run_grasp_search(arm, "cup", speed_scale=0.35, task="top_down")
    assert isinstance(res, GraspSearchResult) and res.holding is True and res.winner == "scan_1" and res.code is None
    assert [v["pose"] for v in res.visited] == [CURRENT_VIEW, "inspect", "scan_1", "scan_2"]
    assert res.visited[1]["full_view"] is False and res.visited[2]["full_view"] is True
    assert [m["name"] for m in arm.moves] == ["inspect", "scan_1", "scan_2", "scan_1"]
    assert arm.grasps[0]["det"].frame_id == 99 and arm.grasps[0]["task"] == "top_down"


def test_global_ranking_current_revisit_and_overwritten_pose_rejected():
    det = FakeDetector(
        by_pose={
            CURRENT_VIEW: [
                {"detections": [_box("cup", 0.95, (0.3, 0.3, 0.5, 0.5))]},
                {"detections": [_box("cup", 0.94, (0.31, 0.3, 0.51, 0.5))], "frame_id": 50},
            ],
            "inspect": [{"detections": [_box("cup", 0.70, (0.3, 0.3, 0.5, 0.5))]}],
        }
    )
    arm = FakeArm(saved=["inspect"], detector=det, pose_positions={"inspect": [0.4, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0]})
    res = run_grasp_search(arm, "cup", speed_scale=0.3)
    assert res.holding is True and res.winner == CURRENT_VIEW and res.code is None
    assert len(arm.joint_moves) == 1 and arm.joint_moves[0]["timeout"] is not None
    assert arm.grasps[0]["det"].frame_id == 50

    # Saved pose overwritten between initial visit and revisit -> joint mismatch -> TARGET_AMBIGUOUS, no grasp
    det_ow = FakeDetector(
        by_pose={
            CURRENT_VIEW: [{"detections": []}],
            "scan_1": [
                {"detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]},
                {"detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]},
            ],
            "scan_2": [{"detections": []}],
        }
    )
    arm_ow = FakeArm(
        saved=["scan_1", "scan_2"],
        detector=det_ow,
        pose_positions={"scan_1": [0.3, 0, 0, 0, 0, 1.5, 0], "scan_2": [-0.3, 0, 0, 0, 0, 1.5, 0]},
    )

    def overwrite_on_revisit(name: str, count: int) -> None:
        if name == "scan_1" and count == 3:
            arm_ow._pose_pos["scan_1"] = [0.9, 0, 0, 0, 0, 1.5, 0]

    arm_ow.on_move = overwrite_on_revisit
    res_ow = run_grasp_search(arm_ow, "cup")
    assert res_ow.code == "TARGET_AMBIGUOUS" and res_ow.holding is False and arm_ow.grasps == []

    # Missing joint positions on revisit -> fail-closed TARGET_AMBIGUOUS
    det_empty = FakeDetector(
        by_pose={
            CURRENT_VIEW: [{"detections": []}],
            "scan_1": [
                {"detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]},
                {"detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]},
            ],
            "scan_2": [{"detections": []}],
        }
    )
    arm_empty = FakeArm(saved=["scan_1", "scan_2"], detector=det_empty)

    def clear_pos_on_revisit(name: str, count: int) -> None:
        if name == "scan_1" and count == 3:
            arm_empty._status = _status("Armed", pos=[])
            arm_empty._status.positions = []

    arm_empty.on_move = clear_pos_on_revisit
    res_empty = run_grasp_search(arm_empty, "cup")
    assert res_empty.code == "TARGET_AMBIGUOUS" and arm_empty.grasps == []

    # Missing current joint feedback before <current> revisit -> fail-closed TARGET_AMBIGUOUS, 0 joint moves
    det_cur_empty = FakeDetector(
        by_pose={
            CURRENT_VIEW: [{"detections": [_box("cup", 0.95, (0.3, 0.3, 0.5, 0.5))]}],
            "inspect": [{"detections": []}],
        }
    )
    arm_cur_empty = FakeArm(saved=["inspect"], detector=det_cur_empty)
    calls = {"n": 0}

    def drop_pos_before_revisit() -> None:
        calls["n"] += 1
        if calls["n"] >= 3:
            arm_cur_empty._status = _status("Armed", pos=[])
            arm_cur_empty._status.positions = []

    arm_cur_empty.on_state = drop_pos_before_revisit
    res_ce = run_grasp_search(arm_cur_empty, "cup")
    assert res_ce.code == "TARGET_AMBIGUOUS" and arm_cur_empty.joint_moves == [] and arm_cur_empty.grasps == []


def test_tie_broken_by_visit_order_last_pose_skip_ambiguous_and_not_found():
    det = FakeDetector(
        by_pose={
            CURRENT_VIEW: [{"detections": []}],
            "scan_1": [
                {"detections": [_box("cup", 0.8, (0.3, 0.3, 0.5, 0.5))]},
                {"detections": [_box("cup", 0.81, (0.3, 0.3, 0.5, 0.5))]},
            ],
            "scan_2": [{"detections": [_box("cup", 0.8, (0.3, 0.3, 0.5, 0.5))]}],
        }
    )
    arm = FakeArm(saved=["scan_1", "scan_2"], detector=det)
    assert run_grasp_search(arm, "cup").winner == "scan_1" and [m["name"] for m in arm.moves] == [
        "scan_1",
        "scan_2",
        "scan_1",
    ]

    det2 = FakeDetector(
        by_pose={
            CURRENT_VIEW: [{"detections": []}],
            "scan_1": [{"detections": [_box("cup", 0.5, (0.3, 0.3, 0.5, 0.5))]}],
            "scan_2": [{"detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]}],
        }
    )
    arm2 = FakeArm(saved=["scan_1", "scan_2"], detector=det2)
    assert run_grasp_search(arm2, "cup").winner == "scan_2" and len(det2.calls) == 3

    for revisit_dets in (
        [_box("cup", 0.9, (0.6, 0.6, 0.8, 0.8))],
        [_box("cup", 0.9, (0.2, 0.2, 0.4, 0.4)), _box("cup", 0.85, (0.21, 0.2, 0.41, 0.4))],
    ):
        d = FakeDetector(
            by_pose={
                CURRENT_VIEW: [{"detections": []}],
                "scan_1": [{"detections": [_box("cup", 0.9, (0.2, 0.2, 0.4, 0.4))]}, {"detections": revisit_dets}],
                "scan_2": [{"detections": []}],
            }
        )
        a = FakeArm(saved=["scan_1", "scan_2"], detector=d)
        r = run_grasp_search(a, "cup")
        assert r.code == "TARGET_AMBIGUOUS" and r.holding is False and a.grasps == []

    arm_nf = FakeArm(saved=["inspect", "scan_1"], detector=FakeDetector())
    r_nf = run_grasp_search(arm_nf, "cup")
    assert r_nf.code == "TARGET_NOT_FOUND" and r_nf.winner is None and arm_nf.pose == "scan_1" and arm_nf.grasps == []


def test_freshness_trigger_reset_and_legacy_fallback(monkeypatch):
    clock = FakeClock(100.0)
    monkeypatch.setattr(gs, "_monotonic", clock)

    # 1) Native trigger: stale age_ms retried once; fresh retry accepted
    det = FakeDetector(
        clock=clock,
        step_s=0.05,
        by_pose={
            CURRENT_VIEW: [{"instance_id": "i1", "frame_id": 50, "age_ms": 10.0, "detections": []}],
            "scan_1": [
                {
                    "instance_id": "i1",
                    "frame_id": 51,
                    "age_ms": 200.0,
                    "detections": [_box("cup", 0.99, (0.1, 0.1, 0.2, 0.2))],
                },
                {
                    "instance_id": "i1",
                    "frame_id": 52,
                    "age_ms": 20.0,
                    "detections": [_box("cup", 0.77, (0.3, 0.3, 0.5, 0.5))],
                },
            ],
        },
    )
    arm = FakeArm(saved=["scan_1"], detector=det, clock=clock)
    assert run_grasp_search(arm, "cup").holding is True and arm.grasps[0]["det"].frame_id == 52

    # 2) Native trigger: detector restart (instance_id changes, frame_id resets to 1) -> accepted
    det_rst = FakeDetector(
        clock=clock,
        step_s=0.05,
        by_pose={
            CURRENT_VIEW: [{"instance_id": "i1", "frame_id": 50, "age_ms": 5.0, "detections": []}],
            "scan_1": [
                {
                    "instance_id": "i2",
                    "frame_id": 1,
                    "age_ms": 5.0,
                    "detections": [_box("cup", 0.8, (0.3, 0.3, 0.5, 0.5))],
                }
            ],
        },
    )
    arm_rst = FakeArm(saved=["scan_1"], detector=det_rst, clock=clock)
    assert run_grasp_search(arm_rst, "cup").holding is True and arm_rst.grasps[0]["det"].frame_id == 1

    # 3) Legacy fallback: age_ms=35 < elapsed=60ms still discards attempt 0; same-instance attempt 1 accepted
    det_leg = FakeDetector(
        clock=clock,
        step_s=0.06,
        trigger_supported=False,
        by_pose={
            CURRENT_VIEW: [{"instance_id": "leg-1", "frame_id": 10, "detections": []}],
            "scan_1": [
                {
                    "instance_id": "leg-1",
                    "frame_id": 11,
                    "age_ms": 35.0,
                    "detections": [_box("cup", 0.99, (0.1, 0.1, 0.2, 0.2))],
                },
                {
                    "instance_id": "leg-1",
                    "frame_id": 12,
                    "age_ms": 10.0,
                    "detections": [_box("cup", 0.72, (0.3, 0.3, 0.5, 0.5))],
                },
            ],
        },
    )
    arm_leg = FakeArm(saved=["scan_1"], detector=det_leg, clock=clock)
    assert run_grasp_search(arm_leg, "cup").holding is True and arm_leg.grasps[0]["det"].frame_id == 12

    # 4) Legacy fallback: missing frame_id or missing instance_id fails closed (TARGET_NOT_FOUND)
    for bad_seq in (
        [
            {"instance_id": "leg-1", "frame_id": None, "detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]},
            {"instance_id": "leg-1", "frame_id": 12, "detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]},
        ],
        [
            {"frame_id": 11, "detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]},
            {"frame_id": 12, "detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]},
        ],
    ):
        d_bad = FakeDetector(
            clock=clock,
            step_s=0.05,
            trigger_supported=False,
            by_pose={CURRENT_VIEW: [{"frame_id": 10, "detections": []}], "scan_1": bad_seq},
        )
        a_bad = FakeArm(saved=["scan_1"], detector=d_bad, clock=clock)
        assert run_grasp_search(a_bad, "cup").code == "TARGET_NOT_FOUND" and a_bad.grasps == []


def test_error_propagation_and_timeouts(monkeypatch):
    arm = FakeArm(saved=["inspect", "scan_1"])
    arm.move_error["inspect"] = ArmCommandRejected({"code": "WORKSPACE_VIOLATION", "message": "keepout"})
    with pytest.raises(ArmCommandRejected) as exc:
        run_grasp_search(arm, "cup")
    assert exc.value.code == "WORKSPACE_VIOLATION" and len(arm.moves) == 1

    with pytest.raises(DetectorUnavailable):
        run_grasp_search(
            FakeArm(saved=["inspect"], detector=FakeDetector(by_pose={CURRENT_VIEW: [DetectorUnavailable("502")]})),
            "cup",
        )
    with pytest.raises(ArmFaultError):
        run_grasp_search(FakeArm(saved=["inspect"], status=_status("Fault")), "cup")
    with pytest.raises(UnsupportedError):
        run_grasp_search(FakeArm(saved=["inspect"], caps={"grasp": False}), "cup")

    arm4 = FakeArm(
        saved=[],
        detector=FakeDetector(by_pose={CURRENT_VIEW: [{"detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]}]}),
    )
    arm4.grasp_error = ActionFailed("NOT_HOLDING", "missed")
    with pytest.raises(ActionFailed) as exc4:
        run_grasp_search(arm4, "cup")
    assert exc4.value.code == "NOT_HOLDING"

    clock = FakeClock(500.0)
    monkeypatch.setattr(gs, "_monotonic", clock)

    # Between-step timeout
    arm_t1 = FakeArm(
        saved=["inspect", "scan_1"], detector=FakeDetector(clock=clock, step_s=0.4), clock=clock, move_step_s=0.5
    )
    with pytest.raises(MotionTimeout):
        run_grasp_search(arm_t1, "cup", timeout_s=1.0)
    assert [m["name"] for m in arm_t1.moves] == ["inspect"]

    # Late final detection (single view) raises MotionTimeout, not TARGET_NOT_FOUND
    with pytest.raises(MotionTimeout):
        run_grasp_search(
            FakeArm(saved=[], detector=FakeDetector(clock=clock, step_s=0.4), clock=clock), "cup", timeout_s=0.3
        )

    # Slow state() during <current> revisit pushes clock past deadline -> raises MotionTimeout before move_joints
    det_rev = FakeDetector(
        clock=clock,
        step_s=0.1,
        by_pose={
            CURRENT_VIEW: [{"detections": [_box("cup", 0.95, (0.3, 0.3, 0.5, 0.5))]}],
            "inspect": [{"detections": []}],
        },
    )
    arm_rev = FakeArm(saved=["inspect"], detector=det_rev, clock=clock, move_step_s=0.1)
    state_calls = {"n": 0}

    def slow_state_on_revisit() -> None:
        state_calls["n"] += 1
        if state_calls["n"] == 3:  # 1: initial, 2: after inspect move, 3: inside _revisit_start_pose
            clock.advance(2.0)

    arm_rev.on_state = slow_state_on_revisit
    with pytest.raises(MotionTimeout):
        run_grasp_search(arm_rev, "cup", timeout_s=1.5)
    assert arm_rev.joint_moves == []


def test_dry_run_no_motion():
    arm = FakeArm(saved=["inspect", "scan_2", "scan_1"], detector=FakeDetector())
    dr = run_grasp_search_dry_run(arm, "cup")
    assert isinstance(dr, GraspSearchDryRunResult) and dr.reachable is False and dr.code == "SEARCH_REQUIRED"
    assert dr.views == [CURRENT_VIEW, "inspect", "scan_1", "scan_2"] and arm.moves == [] and arm.grasps == []

    for reply, expected in (
        ((False, "IK_UNREACHABLE", "too far"), "IK_UNREACHABLE"),
        ((False, "TASK_UNSUPPORTED", "no depth"), "TASK_UNSUPPORTED"),
    ):
        a = FakeArm(
            saved=["inspect"],
            detector=FakeDetector(by_pose={CURRENT_VIEW: [{"detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]}]}),
        )
        a.dry_run_reply = reply
        r = run_grasp_search_dry_run(a, "cup", task="adaptive")
        assert r.reachable is False and r.code == "SEARCH_REQUIRED" and expected in (r.message or "") and a.moves == []

    a_ok = FakeArm(
        saved=["inspect"],
        detector=FakeDetector(by_pose={CURRENT_VIEW: [{"detections": [_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]}]}),
    )
    r_ok = run_grasp_search_dry_run(a_ok, "cup")
    assert r_ok.reachable is True and r_ok.code is None and r_ok.winner == CURRENT_VIEW and a_ok.moves == []

    a_mv = FakeArm(saved=["inspect"], status=_status("Moving"))
    r_mv = run_grasp_search_dry_run(a_mv, "cup")
    assert (
        r_mv.reachable is False
        and r_mv.code == "SEARCH_REQUIRED"
        and r_mv.views == ["inspect"]
        and a_mv.detector.calls == []
    )


def test_arm_facade_grasp_search_with_fake_armd(armd):
    armd.devplat = True
    frames = [
        {"frame_id": 1, "detections": []},
        {"frame_id": 2, "detections": [_box("cup", 0.85, (0.3, 0.3, 0.5, 0.5))]},
    ]
    base = armd.transport

    def transport(method, url, body_bytes, headers, timeout):
        if method == "POST" and "/api/v1/detection/trigger" in url:
            f = frames.pop(0) if frames else {"frame_id": 99, "detections": []}
            return Response(200, json={"api_version": 2, "success": True, "ts_ms": 1000, **f})
        return base(method, url, body_bytes, headers, timeout)

    with Arm(armd.url, transport=transport) as arm:
        arm.save_pose("inspect", positions=[0.1, 0, 0, 0, 0, 1.5707963, 0])
        res = arm.grasp_search("cup", speed_scale=0.3)
        assert res.holding is True and res.winner == "inspect" and res.code is None
        assert [v["pose"] for v in res.visited] == [CURRENT_VIEW, "inspect"]


def test_mcp_grasp_search_stop_send_race_and_cancel_lease_revocation(armd, monkeypatch):
    pytest.importorskip("mcp")
    from mcp import Client
    from test_snapshot import FakeCamera, load_messages
    from websockets.sync.server import serve

    import rebot_companion._grasp_search_mcp as gsm
    from rebot_companion.mcp_server import Controller, build_server
    from rebot_companion.snapshot import DetectionClient, VideoGrabber

    armd.devplat = True
    cam = FakeCamera(load_messages(), repeat=True)
    server = serve(cam.handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cam_url = f"ws://127.0.0.1:{server.socket.getsockname()[1]}/"

    fid = {"n": 10}
    in_detect = threading.Event()
    release_detect = threading.Event()
    mode: dict[str, Any] = {"block": False, "scripted": [[], [_box("cup", 0.88, (0.3, 0.3, 0.5, 0.5))]]}

    def det_handler(req: Request) -> Response:
        if req.url.path == "/api/v1/vision/mode":
            return Response(200, json={"api_version": 2, "mode": "off", "per_request_pipelines": True})
        if req.url.path == "/api/v1/detection/trigger":
            if mode["block"]:
                in_detect.set()
                release_detect.wait(timeout=5.0)
            fid["n"] += 1
            dets = mode["scripted"].pop(0) if mode["scripted"] else []
            return Response(200, json={"api_version": 2, "success": True, "frame_id": fid["n"], "detections": dets})
        return Response(404)

    ctrl = Controller(
        armd.client,
        VideoGrabber(cam_url, backend="auto"),
        DetectionClient(armd.url, transport=MockTransport(det_handler)),
        client_id="rebot-mcp",
        allow_real_arm=True,
    )

    async def _run() -> None:
        async with Client(build_server(ctrl)) as c:
            # 1) Normal run + TARGET_NOT_FOUND
            out = await c.call_tool("grasp_search", {"label": "cup", "speed_scale": 0.3})
            assert not out.is_error
            p = json.loads(out.content[0].text)
            assert p["holding"] is True and p["winner"] == "inspect" and p["code"] is None

            out2 = await c.call_tool("grasp_search", {"label": "cup", "speed_scale": 0.3})
            assert not out2.is_error and json.loads(out2.content[0].text)["code"] == "TARGET_NOT_FOUND"

            # 2) Explicit MCP stop during blocked detect -> zero later moves & shared session stays usable
            mode["block"] = True
            mode["scripted"] = [[_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]]
            in_detect.clear()
            release_detect.clear()
            before_stop = len(armd.action_bodies)
            t_stop = asyncio.create_task(c.call_tool("grasp_search", {"label": "cup", "speed_scale": 0.3}))
            assert await asyncio.to_thread(in_detect.wait, 5.0)
            await c.call_tool("stop", {})
            release_detect.set()
            r_stop = await t_stop
            assert r_stop.is_error and json.loads(r_stop.content[0].text)["code"] == "CANCELLED"
            assert len(armd.action_bodies) == before_stop
            # Next move on the shared session must still work (session.command was never mutated)
            mv_ok = await c.call_tool("move_to_pose", {"name": "inspect", "speed_scale": 0.3})
            assert not mv_ok.is_error

            # 3) Cancel during blocked detect exceeding wait -> lease revoked before lock release & 0 later motions
            monkeypatch.setattr(gsm, "_CANCEL_WAIT_S", 0.05)
            mode["block"] = True
            mode["scripted"] = [[_box("cup", 0.9, (0.3, 0.3, 0.5, 0.5))]]
            in_detect.clear()
            release_detect.clear()
            before_cancel = len(armd.action_bodies)
            t2 = asyncio.create_task(c.call_tool("grasp_search", {"label": "cup", "speed_scale": 0.3}))
            assert await asyncio.to_thread(in_detect.wait, 5.0)
            t2.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t2
            assert ctrl.lease_info()["held"] is False  # revoked while worker still blocked
            release_detect.set()
            await asyncio.sleep(0.1)
            assert len(armd.action_bodies) == before_cancel

            # 4) Re-acquire and verify failed stop during cancellation revokes lease even if worker exits quickly
            ctrl.acquire(force=False)
            ctrl.enable()
            orig_stop = ctrl.session.stop
            monkeypatch.setattr(ctrl.session, "stop", lambda: (_ for _ in ()).throw(RuntimeError("stop failed")))
            mode["block"] = True
            mode["scripted"] = [[]]
            in_detect.clear()
            release_detect.clear()
            t3 = asyncio.create_task(c.call_tool("grasp_search", {"label": "cup", "speed_scale": 0.3}))
            assert await asyncio.to_thread(in_detect.wait, 5.0)
            t3.cancel()
            release_detect.set()
            with pytest.raises(asyncio.CancelledError):
                await t3
            assert ctrl.lease_info()["held"] is False  # unconfirmed stop -> lease revoked
            monkeypatch.setattr(ctrl.session, "stop", orig_stop) if ctrl.session else None

    try:
        ctrl.start()
        ctrl.enable()
        ctrl.save_pose("inspect")
        asyncio.run(_run())
    finally:
        release_detect.set()
        ctrl.shutdown()
        cam.stopped.set()
        server.shutdown()
