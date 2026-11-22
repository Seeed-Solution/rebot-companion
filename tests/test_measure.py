"""Object measurement: single-view ``Arm.measure`` (``POST /api/v1/grasp/measure``) and multi-view
``Arm.measure_multiview`` (action ``measure_multiview``, capability ``measure_multiview``), against the
in-process fake armd (``_scratch/measure/CONTRACT.md``)."""

from __future__ import annotations

import pytest
from fake_armd import open_arm

from rebot import (
    ActionFailed,
    ArmCommandRejected,
    MeasureResult,
    MultiViewObject,
    MultiViewResult,
    OperatorRequired,
    UnsupportedError,
)
from rebot.measure import multiview_body

PIN = "123456"


@pytest.fixture
def op_armd(armd, monkeypatch):
    monkeypatch.delenv("REBOT_OPERATOR_PIN", raising=False)
    armd.devplat = True
    armd.operator_pin = PIN
    return armd


# ---- single view -----------------------------------------------------------------


def test_measure_parses_the_reply_and_takes_no_lease(armd):
    with open_arm(armd, enable=False, park_on_exit=False) as arm:
        n_cmds = len(armd.commands)
        assert [o.label for o in arm.measure("BANANA").objects] == ["banana"], "armd filters by label"
        assert armd.measure_bodies[-1] == {"min_score": 0.3, "label": "BANANA"}
        res = arm.measure()
        assert len(armd.commands) == n_cmds, "no WS command was sent"
    assert isinstance(res, MeasureResult)
    assert res.frame_id == 11 and res.table_ok and res.why is None
    assert res.table_residual_mm == 6.5 and res.table_fit["source"] == "table_fk"
    assert [o.label for o in res.objects] == ["cup", "banana"], "best score first"
    cup, banana = res.objects
    assert not cup.measured and cup.why == "no_lens_centre" and cup.height_m is None
    assert banana.measured and banana.why is None
    assert (banana.height_m, banana.width_m, banana.length_m, banana.depth_m) == (0.041, 0.035, 0.16, 0.27)
    assert banana.box_norm == (0.30, 0.40, 0.55, 0.60) and banana.source == "depth"
    assert res.reasons == ["no_lens_centre"]
    assert res.raw["camera"]["lens_known"] is True
    assert res.to_dict()["table_fit"]["residual_median_abs_mm"] == 6.5


def test_measure_parsing_tolerates_missing_and_malformed_fields():
    res = MeasureResult.from_dict({})
    assert res.objects == [] and res.why == "no_table_fit" and not res.table_ok and res.table_residual_mm is None
    res = MeasureResult.from_dict(
        {
            "table_fit": {"ok": False, "why": "no_depth_frame", "residual": "x"},
            "frame_id": "7",
            "detections": [
                None,
                {"label": "x", "score": "bad", "box_norm": [1, 2], "measurement": {"height_m": float("nan")}},
                {"label": "y", "score": True, "measurement": None, "why": "no_depth_frame"},
            ],
        }
    )
    assert res.why == "no_depth_frame" and res.frame_id is None
    x, y = res.objects
    assert (x.score, x.box_norm, x.height_m, x.why) == (0.0, None, None, None)
    assert y.score == 0.0 and y.why == "no_depth_frame"
    assert res.reasons == ["no_depth_frame"]
    assert MeasureResult.from_dict(["not", "a", "dict"]).objects == []
    # neither a measurement nor a reason: the object says so
    assert MeasureResult.from_dict({"detections": [{"label": "z"}]}).objects[0].why == "no_measurement"


def test_measure_validates_before_sending(armd):
    with open_arm(armd, enable=False, park_on_exit=False) as arm:
        for kw in ({"min_score": 1.5}, {"min_score": True}, {"label": ""}):
            with pytest.raises(ValueError):
                arm.measure(**kw)
        with pytest.raises(ValueError, match="pipelines"):
            arm.client.measure(pipelines=["yolo"])
        assert armd.measure_bodies == []
        arm.session.measure(pipelines=["depth"], min_score=0.0)
        assert armd.measure_bodies[-1] == {"min_score": 0.0, "pipelines": ["depth"]}


def test_measure_refusals(armd):
    with open_arm(armd, enable=False, park_on_exit=False) as arm:
        armd.measure_error = (409, "ARM_MOVING")
        with pytest.raises(ArmCommandRejected) as info:
            arm.measure()
        assert info.value.code == "ARM_MOVING"
        armd.measure_error = (503, "DETECTION_UNAVAILABLE")
        with pytest.raises(ArmCommandRejected) as info:
            arm.measure()
        assert info.value.code == "DETECTION_UNAVAILABLE"
        armd.measure_error = (422, "UNSUPPORTED")
        with pytest.raises(UnsupportedError):
            arm.measure()
        armd.measure_error, armd.measure_route = None, False
        with pytest.raises(UnsupportedError, match="update rebot-armd"):
            arm.measure()


def test_measure_needs_the_operator_session(op_armd):
    with open_arm(op_armd, enable=False, park_on_exit=False) as arm:
        with pytest.raises(OperatorRequired) as info:
            arm.measure()
        assert "/api/v1/grasp/measure" in info.value.message and op_armd.unlocks == []
    with open_arm(op_armd, enable=False, park_on_exit=False, operator_pin=PIN) as arm:
        assert arm.measure().objects
        arm.measure()
    assert op_armd.unlocks == [PIN], "one unlock serves both calls"
    calls = [h for m, p, h in op_armd.rest_auth if p == "/api/v1/grasp/measure"]
    # refused without a PIN, then refused once more before the unlock; the retry and the next call carry it
    assert calls[:2] == [None, None] and len(calls) == 4
    assert all(h and h.startswith("Bearer ") for h in calls[2:])


# ---- multi view ------------------------------------------------------------------


def test_measure_multiview_sends_the_contract_body_and_parses_the_result(armd):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        arm.home()
        res = arm.measure_multiview("banana")
        path, body = armd.action_bodies[-1]
    assert path == "/api/v1/action/measure_multiview"
    assert body == {
        "label": "banana",
        "min_score": 0.3,
        "baseline_m": 0.08,
        "speed_scale": 0.3,
        "return_to_start": True,
    }
    assert isinstance(res, MultiViewResult)
    assert res.method == "motion_stereo" and res.why is None
    assert res.table_check == {"n_points": 210, "median_abs_mm": 1.4, "p90_abs_mm": 3.9} and res.table_check_mm == 1.4
    assert len(res.views) == 3 and res.views[1]["frame_id"] == 22
    (obj,) = res.objects
    assert obj.label == "banana" and obj.centroid_m == (0.25, 0.02, 0.018)
    assert (obj.top_z_m, obj.height_m, obj.width_m, obj.length_m) == (0.037, 0.037, 0.036, 0.171)
    assert (obj.yaw_deg, obj.n_points, obj.reproj_rms_px, obj.views_used) == (12.5, 143, 0.8, 3)
    assert res.action is not None and res.action.ok and res.action.action.kind == "measure_multiview"
    assert res.to_dict()["objects"][0]["centroid_m"] == [0.25, 0.02, 0.018]
    # an armd without the footprint fields: None
    assert (obj.footprint_source, obj.footprint_views, obj.length_confidence, obj.width_confidence) == (
        None,
        None,
        None,
        None,
    )
    assert res.to_dict()["objects"][0]["footprint_source"] is None


def test_measure_multiview_footprint_fields():
    new = {
        "label": "banana",
        "score": 0.85,
        "centroid_m": [0.366, 0.101, 0.028],
        "top_z_m": 0.045,
        "height_m": 0.0346,
        "width_m": 0.0686,
        "length_m": 0.1927,
        "yaw_deg": 31.2,
        "n_points": 29,
        "reproj_rms_px": 0.35,
        "views_used": 3,
        "footprint_source": "classical_mask",
        "footprint_views": 3,
        "length_confidence": "medium",
        "width_confidence": "low",
    }
    obj = MultiViewObject.from_dict(new)
    assert (obj.footprint_source, obj.footprint_views, obj.length_confidence, obj.width_confidence) == (
        "classical_mask",
        3,
        "medium",
        "low",
    )
    assert obj.raw == new and obj.length_m == 0.1927 and obj.height_m == 0.0346
    d = obj.to_dict()
    assert {k: d[k] for k in ("footprint_source", "footprint_views", "length_confidence", "width_confidence")} == {
        "footprint_source": "classical_mask",
        "footprint_views": 3,
        "length_confidence": "medium",
        "width_confidence": "low",
    }
    assert "raw" not in d
    # wrong types are dropped, not raised
    bad = MultiViewObject.from_dict({**new, "footprint_source": 3, "footprint_views": "x", "length_confidence": None})
    assert (bad.footprint_source, bad.footprint_views, bad.length_confidence) == (None, None, None)
    # positional construction of the old fields is unchanged
    assert MultiViewObject("cup", 0.5).footprint_source is None


def test_measure_multiview_targets(armd):
    armd.measure_multiview_cap = True
    armd.detections = [[0.5, 0.5, 0.2, 0.2, 0.9, "cup"]]
    with open_arm(armd) as arm:
        arm.home()
        det = arm.detect()[0]
        arm.measure_multiview(target=det, views=5, baseline_m=0.12, speed_scale=0.5, return_to_start=False)
        body = armd.action_bodies[-1][1]
        assert body["label"] == "cup", "the detection supplies the label"
        assert body["target"] == {"box_norm": list(det.box_norm), "frame_id": 7}
        sent = (body["views"], body["baseline_m"], body["speed_scale"], body["return_to_start"])
        assert sent == (5, 0.12, 0.5, False)
        arm.measure_multiview(target=(0.1, 0.2, 0.3, 0.4), min_score=0.6)
        body = armd.action_bodies[-1][1]
        assert body["target"] == {"box_norm": [0.1, 0.2, 0.3, 0.4]} and "label" not in body and body["min_score"] == 0.6


@pytest.mark.parametrize(
    "kw",
    [
        {"views": 1},
        {"views": 6},
        {"views": 3.0},
        {"baseline_m": 0.02},
        {"baseline_m": 0.2},
        {"speed_scale": 0.6},
        {"speed_scale": 0.05},
        {"min_score": -0.1},
        {"target": (0.5, 0.5, 0.4, 0.6)},
        {"target": (0.1, 0.2, 0.3)},
        {"target": {"box_norm": [0, 0, 2, 1]}},
        {"label": ""},
    ],
)
def test_measure_multiview_validates_before_sending(armd, kw):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        n = len(armd.action_bodies)
        with pytest.raises(ValueError):
            arm.measure_multiview(**kw)
        assert len(armd.action_bodies) == n


def test_measure_multiview_settle_min_s_is_sent_only_when_given(armd):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        arm.home()
        arm.measure_multiview("banana")
        assert "settle_min_s" not in armd.action_bodies[-1][1], "older armd refuses unknown fields"
        arm.measure_multiview("banana", settle_min_s=1.0)
        assert armd.action_bodies[-1][1]["settle_min_s"] == 1.0
        arm.measure_multiview("banana", settle_min_s=3)
        assert armd.action_bodies[-1][1]["settle_min_s"] == 3.0


@pytest.mark.parametrize("bad", [0.4, 3.01, -1.0, float("nan"), float("inf"), "1", True])
def test_measure_multiview_settle_min_s_out_of_range_is_refused_before_sending(armd, bad):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        n = len(armd.action_bodies)
        with pytest.raises(ValueError, match="settle_min_s"):
            arm.measure_multiview("banana", settle_min_s=bad)
        assert len(armd.action_bodies) == n
    assert multiview_body(settle_min_s=0.5)["settle_min_s"] == 0.5


def test_measure_multiview_surfaces_timing_and_settle_fields(armd):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        arm.home()
        res = arm.measure_multiview("banana")
        # the fake's default measurement has none of the newer fields: None, not an error
        assert (res.timing, res.settle_min_s, res.camera_hold, res.frame_source, res.pose_refine) == (None,) * 5
        assert res.view_timings == [None] * 3 and res.view_settle_s == [None] * 3
        m = dict(armd.multiview_measurement)
        m["views"] = [dict(v, settle_s=2.31, timing={"motion_ms": 0.0, "settle_ms": 2310.0}) for v in m["views"]]
        m.update(
            timing={"total_ms": 31234.5, "settle_ms": 6900.0},
            settle_min_s=2.0,
            camera_hold="held",
            frame_source="gray",
            pose_refine={"mode": "auto", "applied": True},
        )
        armd.multiview_measurement = m
        res = arm.measure_multiview("banana")
    assert res.timing == {"total_ms": 31234.5, "settle_ms": 6900.0} and res.settle_min_s == 2.0
    assert (res.camera_hold, res.frame_source) == ("held", "gray") and res.pose_refine["applied"] is True
    assert res.view_settle_s == [2.31] * 3 and res.view_timings[0]["settle_ms"] == 2310.0
    d = res.to_dict()
    assert d["timing"]["total_ms"] == 31234.5 and d["camera_hold"] == "held" and d["settle_min_s"] == 2.0


def test_measure_multiview_needs_the_capability(armd):
    with open_arm(armd) as arm:
        arm.home()
        n = len(armd.action_bodies)
        with pytest.raises(UnsupportedError) as info:
            arm.measure_multiview("banana")
        assert info.value.code == "UNSUPPORTED" and "measure_multiview" in info.value.message
        assert len(armd.action_bodies) == n, "nothing was sent"


@pytest.mark.parametrize(
    "code, hint",
    [
        ("TARGET_LOST", "lost the object in a view pose"),
        ("TOO_FEW_POINTS", "too few points"),
        ("IK_UNREACHABLE", "view pose out of reach"),
        ("WORKSPACE_VIOLATION", "keep-out box"),
    ],
)
def test_measure_multiview_failure_codes_get_measurement_hints(armd, code, hint):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        arm.home()
        armd.action_failure = (code, "armd says why")
        with pytest.raises(ActionFailed) as info:
            arm.measure_multiview("banana")
        armd.action_failure = None
    err = info.value
    assert err.code == code
    assert err.message.startswith("multi-view measurement of 'banana'") and hint in err.message
    assert "armd says why" in err.message


@pytest.mark.parametrize("code", ["IK_UNREACHABLE", "WORKSPACE_VIOLATION"])
def test_measure_multiview_rejection_before_the_motion(armd, code):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        arm.home()
        armd.action_reject = (422, code)
        with pytest.raises(ArmCommandRejected) as info:
            arm.measure_multiview()
        armd.action_reject = None
    assert info.value.code == code and "view pose" in str(info.value)


def test_measure_multiview_why_and_missing_measurement(armd):
    armd.measure_multiview_cap = True
    armd.multiview_measurement = {"method": "motion_stereo", "objects": [], "why": "no_triangulation"}
    with open_arm(armd) as arm:
        arm.home()
        res = arm.measure_multiview()
        assert res.why == "no_triangulation" and res.objects == [] and res.table_check == {}
        armd.multiview_measurement = None
        res = arm.measure_multiview()
        assert res.why == "no_measurement" and res.method is None


def test_measure_multiview_needs_the_operator_session(op_armd):
    op_armd.measure_multiview_cap = True
    with open_arm(op_armd) as arm:
        arm.home()
        with pytest.raises(OperatorRequired) as info:
            arm.measure_multiview()
        assert "/api/v1/action/measure_multiview" in info.value.message
    with open_arm(op_armd, operator_pin=PIN) as arm:
        arm.home()
        assert arm.measure_multiview().objects
    assert op_armd.unlocks == [PIN]


def test_multiview_body_defaults():
    assert multiview_body() == {
        "min_score": 0.3,
        "baseline_m": 0.08,
        "speed_scale": 0.3,
        "return_to_start": True,
    }


def test_multiview_body_motion_axes():
    b = multiview_body(motion="translate", axes="xy", views=5)
    assert (b["motion"], b["axes"], b["views"]) == ("translate", "xy", 5)
    assert "motion" not in multiview_body() and "axes" not in multiview_body()
    for bad in ({"motion": "spin"}, {"axes": "z"}):
        with pytest.raises(ValueError):
            multiview_body(**bad)


def test_measure_multiview_sends_motion_and_axes(armd):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        arm.home()
        arm.measure_multiview("banana", motion="translate", axes="xy", views=5)
        _, body = armd.action_bodies[-1]
    assert (body["motion"], body["axes"], body["views"]) == ("translate", "xy", 5)


def test_multiview_body_debug():
    assert "debug" not in multiview_body()
    assert multiview_body(debug=True)["debug"] is True


def test_multiview_body_pose_refine():
    assert "pose_refine" not in multiview_body()
    for mode in ("auto", "aruco", "off"):
        assert multiview_body(pose_refine=mode)["pose_refine"] == mode
    with pytest.raises(ValueError):
        multiview_body(pose_refine="markers")


def test_measure_multiview_sends_pose_refine(armd):
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        arm.home()
        arm.measure_multiview("banana", pose_refine="aruco")
        _, body = armd.action_bodies[-1]
    assert body["pose_refine"] == "aruco"
