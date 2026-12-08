"""Unit tests for multiview grasp evidence SDK support (``max_height_m``, ``measurement_ref``,
``measure=`` on ``Arm.grasp`` / ``Arm.grasp_dry_run``, and ``grasp_multiview_evidence`` capability)."""

from __future__ import annotations

import json

import pytest
from fake_armd import open_arm
from http_mock import MockTransport, Request, Response

from rebot import ArmdClient, Detection, MultiViewResult, UnsupportedError
from rebot._grasp_wire import build_grasp_body
from rebot.measure import MULTIVIEW_MAX_HEIGHT_M, multiview_body, resolve_measure_ref


def _sample_mv(ref: str | None = "mview-1-42") -> MultiViewResult:
    d = {
        "method": "motion_stereo",
        "objects": [
            {
                "label": "box",
                "score": 0.92,
                "centroid_m": [0.27, 0.0, 0.06],
                "top_z_m": 0.12,
                "height_m": 0.12,
                "width_m": 0.05,
                "length_m": 0.05,
                "yaw_deg": 15.0,
                "n_points": 80,
                "reproj_rms_px": 0.6,
                "views_used": 3,
            }
        ],
        "table_check": {"n_points": 120, "median_abs_mm": 1.1, "p90_abs_mm": 2.4},
        "views": [{"frame_id": 10}, {"frame_id": 11}, {"frame_id": 12}],
    }
    if ref is not None:
        d["measurement_ref"] = ref
    return MultiViewResult.from_dict(d)


def test_multiview_result_parses_and_serializes_measurement_ref():
    res = _sample_mv("mview-99-7")
    assert res.measurement_ref == "mview-99-7"
    assert res.to_dict()["measurement_ref"] == "mview-99-7"

    no_ref = _sample_mv(None)
    assert no_ref.measurement_ref is None
    assert no_ref.to_dict()["measurement_ref"] is None
    assert MultiViewResult.from_dict({"measurement_ref": ""}).measurement_ref is None
    assert MultiViewResult.from_dict({"measurement_ref": 123}).measurement_ref is None

    # Positional construction without measurement_ref stays backwards compatible.
    pos = MultiViewResult([], {}, [], "motion_stereo", None, {"ok": True}, "act")
    assert (pos.raw, pos.action, pos.measurement_ref) == ({"ok": True}, "act", None)


def test_multiview_body_max_height_m_validation_and_passthrough():
    lo, hi = MULTIVIEW_MAX_HEIGHT_M
    assert (lo, hi) == (0.05, 0.60)
    assert "max_height_m" not in multiview_body()
    assert multiview_body(max_height_m=0.25)["max_height_m"] == 0.25
    assert multiview_body(max_height_m=lo)["max_height_m"] == lo
    assert multiview_body(max_height_m=hi)["max_height_m"] == hi
    for bad in (0.049, 0.61, float("nan"), float("inf"), True, "0.2"):
        with pytest.raises(ValueError, match="max_height_m"):
            multiview_body(max_height_m=bad)  # type: ignore[arg-type]


def test_resolve_measure_ref_accepts_result_or_string_and_rejects_missing():
    mv = _sample_mv("mview-1-2")
    assert resolve_measure_ref(None) is None
    assert resolve_measure_ref(mv) == "mview-1-2"
    assert resolve_measure_ref("mview-direct-3") == "mview-direct-3"
    with pytest.raises(ValueError, match="measurement_ref"):
        resolve_measure_ref(_sample_mv(None))
    with pytest.raises(ValueError, match="measurement_ref"):
        resolve_measure_ref("")
    with pytest.raises(ValueError, match="measurement_ref"):
        resolve_measure_ref("x" * 129)
    with pytest.raises(TypeError, match="MultiViewResult"):
        resolve_measure_ref(42)


def test_build_grasp_body_includes_measurement_ref():
    body = build_grasp_body("box", (0.2, 0.2, 0.5, 0.6), measurement_ref="mview-5-1", dry_run=True)
    assert body["measurement_ref"] == "mview-5-1"
    assert body["dry_run"] is True
    body_no_ref = build_grasp_body("box", (0.2, 0.2, 0.5, 0.6))
    assert "measurement_ref" not in body_no_ref


def test_arm_measure_multiview_forwards_max_height_m_and_parses_ref(armd):
    armd.measure_multiview_cap = True
    armd.multiview_measurement = {
        "method": "motion_stereo",
        "objects": [{"label": "box", "height_m": 0.12, "width_m": 0.05, "length_m": 0.05}],
        "table_check": {"n_points": 100, "median_abs_mm": 1.0},
        "views": [{"frame_id": 1}, {"frame_id": 2}, {"frame_id": 3}],
        "measurement_ref": "mview-42-9",
    }
    with open_arm(armd) as arm:
        arm.home()
        res = arm.measure_multiview("box", max_height_m=0.35)
        path, body = armd.action_bodies[-1]
    assert path == "/api/v1/action/measure_multiview"
    assert body["max_height_m"] == 0.35
    assert res.measurement_ref == "mview-42-9"


def test_arm_grasp_and_dry_run_require_capability_and_forward_measure(armd):
    mv = _sample_mv("mview-7-11")
    det = Detection(label="box", score=0.95, box_norm=(0.3, 0.3, 0.6, 0.7), frame_id=19)

    with open_arm(armd) as arm:
        arm.home()
        # Without capability: fail before sending anything.
        n_before = len(armd.action_bodies)
        with pytest.raises(UnsupportedError, match="grasp_multiview_evidence"):
            arm.grasp(det, measure=mv)
        with pytest.raises(UnsupportedError, match="grasp_multiview_evidence"):
            arm.grasp_dry_run(det, measure=mv)
        assert len(armd.action_bodies) == n_before

        # Advertise capability on cached schema (both Arm.schema and ArmSession._schema).
        arm.schema.capabilities["grasp_multiview_evidence"] = True
        if getattr(arm.session, "_schema", None) is not None:
            arm.session._schema.capabilities["grasp_multiview_evidence"] = True

        # Dry-run forwards measurement_ref from MultiViewResult.
        ok, code, _ = arm.grasp_dry_run(det, measure=mv)
        assert ok is True and code is None
        dry_path, dry_body = armd.action_bodies[-1]
        assert dry_path == "/api/v1/action/grasp" and dry_body["dry_run"] is True
        assert dry_body["measurement_ref"] == "mview-7-11"

        # Live grasp forwards measurement_ref from MultiViewResult and string ref.
        arm.grasp(det, measure=mv)
        path, body = armd.action_bodies[-1]
        assert path == "/api/v1/action/grasp"
        assert body["measurement_ref"] == "mview-7-11"

        arm.grasp("box", box=(0.3, 0.3, 0.6, 0.7), measure="mview-str-3")
        path2, body2 = armd.action_bodies[-1]
        assert path2 == "/api/v1/action/grasp"
        assert body2["measurement_ref"] == "mview-str-3"


def test_rest_grasp_dry_run_capability_gate_and_forwarding():
    seen: list[dict] = []
    cap_on = {"enabled": False}

    def handler(req: Request) -> Response:
        if req.url.path == "/api/v1/observation/schema":
            caps = {"version": 6, "grasp": True}
            if cap_on["enabled"]:
                caps["grasp_multiview_evidence"] = True
            return Response(
                200,
                json={
                    "dof": 7,
                    "joint_names": [f"j{i}" for i in range(7)],
                    "limits": [],
                    "fields": [],
                    "capabilities": caps,
                },
            )
        if req.url.path == "/api/v1/action/grasp":
            seen.append(json.loads(req.content.decode("utf-8")))
            return Response(200, json={"reachable": True, "evidence_from": "multiview"})
        return Response(404, json={"error": "NOT_FOUND"})

    client = ArmdClient("http://127.0.0.1:19999", transport=MockTransport(handler))
    with pytest.raises(UnsupportedError, match="grasp_multiview_evidence"):
        client.grasp_dry_run("box", (0.2, 0.2, 0.5, 0.6), measurement_ref="mview-1-1")
    assert seen == []

    cap_on["enabled"] = True
    ok, code, msg = client.grasp_dry_run("box", (0.2, 0.2, 0.5, 0.6), measurement_ref="mview-1-1")
    assert (ok, code, msg) == (True, None, None)
    assert seen[-1]["measurement_ref"] == "mview-1-1"
    assert seen[-1]["dry_run"] is True


def test_grasp_validation_order_matches_legacy_no_ref(armd):
    with open_arm(armd) as arm:
        arm.schema.capabilities["grasp"] = False
        # Missing box raises ValueError before capability UnsupportedError (legacy parity).
        with pytest.raises(ValueError, match="box="):
            arm.grasp("cup")
        with pytest.raises(UnsupportedError, match="no grasp action"):
            arm.grasp("cup", box=(0.2, 0.2, 0.4, 0.4))
