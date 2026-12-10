"""Camera generation (``instance_id`` + ``frame_seq``): Detection keeps it, requests built from a detection or a
box forward it as ``generation`` only when both fields are present."""

from __future__ import annotations

import pytest
from fake_armd import open_arm

from rebot import Detection
from rebot._grasp_wire import build_grasp_body
from rebot.detection import detection_generation, make_generation
from rebot.errors import ArmCommandRejected
from rebot.measure import multiview_body

GEN = {"instance_id": "vis-42", "frame_seq": 1234}
BOX = (0.3, 0.3, 0.6, 0.7)


def _det(**kw) -> Detection:
    return Detection(label="cup", score=0.9, box_norm=BOX, frame_id=7, **kw)


def test_make_generation_needs_both_valid_fields():
    assert make_generation("a", 3) == {"instance_id": "a", "frame_seq": 3}
    for inst, seq in ((None, 3), ("a", None), ("", 3), ("a", True), ("a", "3"), (5, 3)):
        assert make_generation(inst, seq) is None
    assert detection_generation(_det()) is None
    assert detection_generation(_det(instance_id="a")) is None
    assert detection_generation(_det(instance_id="vis-42", frame_seq=1234)) == GEN


def test_detection_to_dict_carries_generation_only_when_set():
    assert "instance_id" not in _det().to_dict() and "frame_seq" not in _det().to_dict()
    d = _det(instance_id="vis-42", frame_seq=1234).to_dict()
    assert d["instance_id"] == "vis-42" and d["frame_seq"] == 1234


def test_build_grasp_body_generation():
    assert "generation" not in build_grasp_body("cup", BOX, frame_id=7)
    assert build_grasp_body("cup", BOX, frame_id=7, generation=GEN)["generation"] == GEN


def test_multiview_body_target_generation():
    assert "generation" not in multiview_body(target=_det())["target"]
    assert multiview_body(target=_det(instance_id="vis-42", frame_seq=1234))["target"]["generation"] == GEN
    assert multiview_body(target=_det(instance_id="vis-42"))["target"].get("generation") is None
    assert (
        multiview_body(target={"box_norm": list(BOX), "frame_id": 7, "generation": GEN})["target"]["generation"] == GEN
    )
    flat = {"box_norm": list(BOX), "instance_id": "vis-42", "frame_seq": 1234}
    assert multiview_body(target=flat)["target"]["generation"] == GEN
    assert "generation" not in multiview_body(target=BOX)["target"]


def test_arm_detect_and_grasp_forward_generation(armd):
    armd.detections = [{"format": "xyxy", "x0": 0.3, "y0": 0.3, "x1": 0.6, "y1": 0.7, "score": 0.9, "label": "cup"}]
    armd.camera_generation = dict(GEN)
    with open_arm(armd) as arm:
        arm.home()
        (d,) = arm.detect()
        assert (d.instance_id, d.frame_seq) == ("vis-42", 1234)
        assert arm.grasp_dry_run(d) == (True, None, None)
        assert armd.action_bodies[-1][1]["generation"] == GEN
        arm.grasp(d)
        assert armd.action_bodies[-1][1]["generation"] == GEN
        assert armd.client.grasp_dry_run("cup", list(BOX), generation=GEN) == (True, None, None)
        assert armd.rest_grasp_bodies[-1]["generation"] == GEN
        arm.grasp_dry_run(_det())
        assert "generation" not in armd.action_bodies[-1][1]


def test_older_armd_detection_has_no_generation(armd):
    armd.detections = [{"format": "xyxy", "x0": 0.3, "y0": 0.3, "x1": 0.6, "y1": 0.7, "score": 0.9, "label": "cup"}]
    with open_arm(armd) as arm:
        arm.home()
        (d,) = arm.detect()
        assert (d.instance_id, d.frame_seq) == (None, None)
        arm.grasp(d)
        assert "generation" not in armd.action_bodies[-1][1]


def test_arm_measure_multiview_forwards_generation(armd):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        arm.home()
        arm.measure_multiview("cup", target=_det(instance_id="vis-42", frame_seq=1234))
        assert armd.action_bodies[-1][1]["target"]["generation"] == GEN


def test_generation_errors_have_clear_hints():
    from rebot._hints import _HINTS
    from rebot_companion._mcp_hints import HINTS

    for code in ("CAMERA_GENERATION_REQUIRED", "CAMERA_GENERATION_CHANGED", "CALIBRATION_ORIENTATION_MISMATCH"):
        assert code in _HINTS and code in HINTS
    from rebot._hints import _call_with_hints

    def boom():
        raise ArmCommandRejected({"code": "CAMERA_GENERATION_CHANGED", "message": "camera restarted", "status": 409})

    with pytest.raises(ArmCommandRejected, match="call arm.detect\\(\\) again"):
        _call_with_hints(boom, "grasp of 'cup'")


def test_positional_order_of_client_grasp_methods_is_unchanged(armd):
    """``generation`` is last: callers passing overrides / tag positionally after ts_ms still bind correctly."""
    box = [0.3, 0.3, 0.6, 0.7]
    armd.client.grasp_dry_run("cup", box, 7, 1000.0, {"max_tilt": 1}, "t1")
    sent = armd.rest_grasp_bodies[-1]
    assert sent["overrides"] == {"max_tilt": 1} and sent["tag"] == "t1" and "generation" not in sent
    armd.client.grasp_dry_run_detail("cup", box, 7, 1000.0, {"max_tilt": 2}, "t2")
    sent = armd.rest_grasp_bodies[-1]
    assert sent["overrides"] == {"max_tilt": 2} and sent["tag"] == "t2"
