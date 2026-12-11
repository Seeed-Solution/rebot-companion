"""Camera generation (``instance_id`` + ``frame_seq``): Detection keeps it, requests built from a detection or a
box forward it as ``generation`` only when both fields are present."""

from __future__ import annotations

import os
import socket
import subprocess
import time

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
    assert "generation" not in multiview_body(target=_det())
    b = multiview_body(target=_det(instance_id="vis-42", frame_seq=1234))
    assert b["generation"] == GEN and "generation" not in b["target"], "root only: armd refuses it inside target"
    assert "generation" not in multiview_body(target=_det(instance_id="vis-42"))
    assert multiview_body(target={"box_norm": list(BOX), "frame_id": 7, "generation": GEN})["generation"] == GEN
    flat = {"box_norm": list(BOX), "instance_id": "vis-42", "frame_seq": 1234}
    assert multiview_body(target=flat)["generation"] == GEN
    assert "generation" not in multiview_body(target=BOX)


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
        body = armd.action_bodies[-1][1]
        assert body["generation"] == GEN and "generation" not in body["target"]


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


def test_grasp_generation_keyword_for_hand_made_box(armd):
    with open_arm(armd) as arm:
        arm.home()
        assert arm.grasp_dry_run("cup", box=BOX, generation=GEN) == (True, None, None)
        assert armd.action_bodies[-1][1]["generation"] == GEN
        arm.grasp("cup", box=BOX, generation=GEN)
        assert armd.action_bodies[-1][1]["generation"] == GEN
        assert arm.grasp_dry_run_detail("cup", box=BOX, generation=GEN)
        assert armd.action_bodies[-1][1]["generation"] == GEN
        arm.grasp_dry_run("cup", box=BOX)
        assert "generation" not in armd.action_bodies[-1][1]
        with pytest.raises(ValueError, match="generation"):
            arm.grasp_dry_run("cup", box=BOX, generation={"instance_id": "x"})


@pytest.mark.skipif(
    not os.environ.get("REBOT_ARMD_BIN"), reason="set REBOT_ARMD_BIN to a built armd (camera orientation)"
)
@pytest.mark.parametrize("feature", ["off", "on"])
def test_bodies_pass_the_real_armd_parser(tmp_path, feature):
    """Bodies reach armd's real request parser (``armd --follower mock`` with a grasp-capable profile).

    Skipped unless set: ``REBOT_ARMD_BIN`` (a built armd with the camera orientation feature, e.g.
    ``<rebot-armd>/target/debug/armd``) and ``REBOT_ARMD_PROFILE`` (``kits/recamera-b601dm/profile/rebot-b601dm.json``
    of that checkout; the plain mock profile has no grasp or measure_multiview). CI without armd skips it.
    """
    from rebot import Arm
    from rebot.errors import RebotError

    profile = os.environ.get("REBOT_ARMD_PROFILE")
    if not profile:
        pytest.skip("set REBOT_ARMD_PROFILE to a profile with grasp and measure_multiview (rebot-b601dm.json)")
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k != "ARMD_CAMERA_ORIENTATION"}
    if feature == "on":
        env["ARMD_CAMERA_ORIENTATION"] = "on"
    proc = subprocess.Popen(
        [os.environ["REBOT_ARMD_BIN"], "--follower", "mock", "--config", profile, "--port", str(port),
         "--log-dir", "off", "--blackbox-dir", "off", "--episodes-dir", "off"],
        cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), 0.3).close()
                break
            except OSError:
                time.sleep(0.2)
        # Exact outcomes of armd (--follower mock, no camera). Feature off: the body parses and fails downstream
        # (no box/table geometry; no vision provider). Feature on: armd checks that vision is up before it
        # checks the generation, so every call ends VISION_UNAVAILABLE (CAMERA_GENERATION_REQUIRED is not
        # reachable without vision). The old placement (generation inside target) is a parse error in both modes.
        with Arm("127.0.0.1", port, park_on_exit=False) as arm:
            arm.home()
            det = _det(instance_id="vis-42", frame_seq=1234)

            def code(fn):
                try:
                    res = fn()
                except RebotError as exc:
                    return getattr(exc, "code", None), str(exc)
                return res, ""

            want_grasp = "VISION_UNAVAILABLE" if feature == "on" else "INVALID_COMMAND"
            want_mv = "VISION_UNAVAILABLE" if feature == "on" else "DETECTION_UNAVAILABLE"
            reachable, dry_code, _msg = arm.grasp_dry_run("cup", box=BOX, generation=GEN)
            assert (reachable, dry_code) == (False, want_grasp)
            assert code(lambda: arm.grasp("cup", box=BOX, generation=GEN))[0] == want_grasp
            assert code(lambda: arm.measure_multiview("cup", target=det))[0] == want_mv
            old = multiview_body("cup", target=_det())
            old["target"]["generation"] = GEN
            c, msg = code(lambda: arm.session._action("/api/v1/action/measure_multiview", old, 20.0, legacy_wait=None))
            assert c == "INVALID_COMMAND" and "unknown target field generation" in msg, (c, msg)
    finally:
        proc.terminate()
        proc.wait(10)


def test_detection_positional_construction_is_unchanged():
    """The camera generation fields come last: positional construction keeps its meaning."""
    import dataclasses

    names = [f.name for f in dataclasses.fields(Detection)]
    assert names[-2:] == ["instance_id", "frame_seq"]
    pos = Detection("cup", 0.9, BOX, "t1", (0.45, 0.5), None, 7, 1000.0, 12.0)
    assert (pos.track_id, pos.frame_id, pos.ts_ms, pos.length_px) == ("t1", 7, 1000.0, 12.0)
    assert pos.instance_id is None and pos.frame_seq is None


def test_real2sim_extra_targets_carry_generation():
    from rebot_companion.real2sim.adapters.rebot_capture import _normalize_extra_targets

    base = {"box_norm": list(BOX), "frame_id": 7}
    (a, b, c, d) = _normalize_extra_targets(
        [
            {**base, "generation": GEN},
            {**base, "instance_id": "vis-42", "frame_seq": 1234},
            dict(base),
            {**base, "instance_id": "vis-42"},
        ]
    )
    assert a["target"]["generation"] == GEN and b["target"]["generation"] == GEN
    assert "generation" not in c["target"] and "generation" not in d["target"]
    assert multiview_body(target=a["target"])["generation"] == GEN


def test_explicit_generation_conflicting_with_tagged_detection_is_refused(armd):
    tagged = _det(instance_id="vis-42", frame_seq=1234)
    other = {"instance_id": "vis-43", "frame_seq": 9}
    with open_arm(armd) as arm:
        arm.home()
        for call in (arm.grasp_dry_run, arm.grasp_dry_run_detail, arm.grasp):
            n = len(armd.action_bodies)
            with pytest.raises(ValueError, match="conflicts"):
                call(tagged, generation=other)
            assert len(armd.action_bodies) == n, "nothing is sent"
            call(tagged, generation=dict(GEN))  # equal values are fine
            assert armd.action_bodies[-1][1]["generation"] == GEN
        arm.grasp_dry_run(_det(), generation=other)  # an untagged detection takes the explicit value
        assert armd.action_bodies[-1][1]["generation"] == other


def test_annotated_snapshot_keeps_generation_per_box(monkeypatch):
    from rebot_companion import snapshot as snapmod

    snap = snapmod.Snapshot(jpeg=b"", width=160, height=120, device_ts_ms=1000, host_rx_ms=0)

    class Grabber:
        jpeg_quality = 70

        def snapshot(self, **_kw):
            return snap

    class Detector:
        def __init__(self, extra):
            self.extra = extra

        def latest(self, wait_ms=0):
            return {
                "frame_id": 5,
                "ts_ms": 990,
                "detections": [
                    {"format": "xyxy", "x0": 0.3, "y0": 0.3, "x1": 0.6, "y1": 0.7, "score": 0.9, "label": "cup"}
                ],
                **self.extra,
            }

    monkeypatch.setattr(snapmod, "annotate", lambda s, dets, min_score, quality=None: s)
    _, meta = snapmod.annotated_snapshot(Grabber(), Detector(GEN))
    (d,) = meta["detections"]
    assert (d["instance_id"], d["frame_seq"]) == ("vis-42", 1234)
    assert (meta["det_instance_id"], meta["det_frame_seq"]) == ("vis-42", 1234)
    _, old = snapmod.annotated_snapshot(Grabber(), Detector({}))
    assert "instance_id" not in old["detections"][0] and "det_instance_id" not in old and "det_frame_seq" not in old


_RAW_DET = {"format": "xyxy", "x0": 0.3, "y0": 0.3, "x1": 0.6, "y1": 0.7, "score": 0.9, "label": "cup"}


def test_parse_detections_keeps_generation_through_envelopes():
    from rebot.detection import parse_detections

    for payload in (
        {**GEN, "detections": [_RAW_DET]},
        {**GEN, "result": {"detections": [_RAW_DET]}},
        {**GEN, "results": {"boxes": [_RAW_DET]}},
        {"result": {**GEN, "detections": [_RAW_DET]}},
        {"data": {**GEN, "boxes": [_RAW_DET]}},
        {"data": {**GEN, "detections": [_RAW_DET]}},
        {"result": {"data": {**GEN, "boxes": [_RAW_DET]}}},
        {"instance_id": "outer", "frame_seq": 1, "data": {**GEN, "boxes": [_RAW_DET]}},  # the box supplier wins
    ):
        (d,) = parse_detections(payload)
        assert (d.instance_id, d.frame_seq) == ("vis-42", 1234), payload
    (d,) = parse_detections({"detections": [_RAW_DET]})
    assert (d.instance_id, d.frame_seq) == (None, None)
    (d,) = parse_detections({"instance_id": "vis-42", "detections": [_RAW_DET]})
    assert (d.instance_id, d.frame_seq) == (None, None), "needs both fields"


def test_frame_provenance_keys_only_when_both_present(armd):
    from rebot.detection import DetectionClient

    armd.detections = [_RAW_DET]
    dc = DetectionClient(armd.url, transport=armd.transport)
    assert "instance_id" not in dc.detect_once() and "frame_seq" not in dc.detect_once()
    armd.camera_generation = {"instance_id": "vis-42"}
    assert "instance_id" not in dc.detect_once()
    armd.camera_generation = dict(GEN)
    res = dc.detect_once()
    assert (res["instance_id"], res["frame_seq"]) == ("vis-42", 1234)


def test_parsed_detection_generation_reaches_grasp_and_multiview_root(armd):
    from rebot.detection import parse_detections

    (d,) = parse_detections({**GEN, "result": {"detections": [_RAW_DET]}})
    d.frame_id = 7
    armd.measure_multiview_cap = True
    with open_arm(armd) as arm:
        arm.home()
        arm.grasp_dry_run(d)
        assert armd.action_bodies[-1][1]["generation"] == GEN
        arm.grasp(d)
        assert armd.action_bodies[-1][1]["generation"] == GEN
        arm.measure_multiview("cup", target=d)
        body = armd.action_bodies[-1][1]
        assert body["generation"] == GEN and "generation" not in body["target"]


def test_data_envelope_generation_reaches_the_grasp_request_root(armd):
    from rebot.detection import parse_detections

    (d,) = parse_detections({"data": {**GEN, "boxes": [_RAW_DET]}})
    d.frame_id = 7
    with open_arm(armd) as arm:
        arm.home()
        arm.grasp_dry_run(d)
        assert armd.action_bodies[-1][1]["generation"] == GEN
