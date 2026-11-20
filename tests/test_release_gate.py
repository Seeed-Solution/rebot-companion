"""Tests for the T1.1 double release interlock (`rebot_companion.release_gate`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_companion.onnx_policy import (
    _encode_int,
    _encode_message,
    _encode_string,
    _make_node,
    _make_value_info,
    build_linear_onnx_bytes,
    scaffold_onnx_policy,
)
from rebot_companion.release_gate import (
    EMPTY_CALIBRATION_DIGEST,
    RELEASE_GATE_SCHEMA_VERSION,
    SHADOW_EVIDENCE_SCHEMA_VERSION,
    ReleaseGate,
    ReleaseGateError,
    compute_calibration_digest,
    compute_policy_digest,
    load_release_gate,
    reject_external_onnx_data,
    verify_release_gate,
)


def _joint_names(n: int) -> list[str]:
    """Joint names for a scaffolded policy (policy.json requires them)."""
    return [f"joint_{i + 1}" for i in range(n)]



def _make_strict_policy_dir(
    tmp_path: Path,
    *,
    name: str = "test_pol",
    robot: str = "b601dm",
    action_dim: int = 7,
    unit_mode: str = "rad",
    fps: int = 30,
    bias: np.ndarray | None = None,
) -> Path:
    pol_dir = scaffold_onnx_policy(
        tmp_path / name,
        policy_id=name,
        action_dim=action_dim,
        robot=robot,
        joint_names=_joint_names(action_dim),
    )
    p_json = pol_dir / "policy.json"
    data = json.loads(p_json.read_text(encoding="utf-8"))
    data["fps"] = fps
    data["unit_mode"] = unit_mode
    data["action_space"] = "joint_positions"
    data["inputs"]["state"]["joint_names"] = [f"joint_{i + 1}" for i in range(action_dim)]
    p_json.write_text(json.dumps(data), encoding="utf-8")
    if bias is not None:
        w = np.eye(action_dim, dtype=np.float32)
        (pol_dir / "model.onnx").write_bytes(
            build_linear_onnx_bytes("observation.state", "action", w, np.asarray(bias, dtype=np.float32))
        )
    return pol_dir


def _make_external_data_onnx_bytes(*, use_data_location: bool = True, use_external_kv: bool = True) -> bytes:
    """Construct a minimal ONNX ModelProto containing an external-storage TensorProto initializer."""
    b_dims = _encode_int(1, 7) + _encode_int(1, 7)
    b_dtype = _encode_int(2, 1)  # FLOAT
    b_name = _encode_string(8, "W_ext")
    parts = [b_dims, b_dtype, b_name]
    if use_external_kv:
        kv = _encode_string(1, "location") + _encode_string(2, "weights.bin")
        parts.append(_encode_message(13, kv))  # TensorProto.external_data = 13
    if use_data_location:
        parts.append(_encode_int(14, 1))  # TensorProto.data_location = 14 (EXTERNAL=1)
    tensor_proto = b"".join(parts)

    node = _make_node("MatMul", ["observation.state", "W_ext"], ["action"], "node_mm")
    vi_in = _make_value_info("observation.state", 1, [1, 7])
    vi_out = _make_value_info("action", 1, [1, 7])
    graph = (
        _encode_message(1, node)
        + _encode_string(2, "ext_graph")
        + _encode_message(5, tensor_proto)
        + _encode_message(11, vi_in)
        + _encode_message(12, vi_out)
    )
    opset = _encode_string(1, "") + _encode_int(2, 13)
    return (
        _encode_int(1, 8)
        + _encode_string(2, "test")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )


def _make_gate_dict(
    pol_dir: Path,
    *,
    tier: str = "supervised_first_run",
    profile_id: str = "b601dm",
    scene_id: str = "pcb_inspection",
    tool_id: str = "suction",
    calibration_digest: str = EMPTY_CALIBRATION_DIGEST,
    max_speed_scale: float = 0.3,
    unit_mode: str = "rad",
    action_space: str = "joint_positions",
    fps: int = 30,
    seeds_total: int = 10,
    seeds_passed: int = 9,
    min_success_rate: float = 0.9,
    collisions: int = 0,
    keepout_violations: int = 0,
    calibration_verified: bool = True,
    power_cut_witnessed: bool = True,
    shadow_run_passed: bool = True,
    shadow_evidence_sha256: str | None = None,
    supervised_real_run_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pre: dict[str, Any] = {
        "calibration_verified": calibration_verified,
        "power_cut_witnessed": power_cut_witnessed,
        "shadow_run_passed": shadow_run_passed,
    }
    if shadow_evidence_sha256 is not None:
        pre["shadow_evidence_sha256"] = shadow_evidence_sha256
    d: dict[str, Any] = {
        "schema_version": RELEASE_GATE_SCHEMA_VERSION,
        "authorization_tier": tier,
        "policy_sha256": compute_policy_digest(pol_dir),
        "scene_id": scene_id,
        "tool_id": tool_id,
        "profile_id": profile_id,
        "calibration_digest": calibration_digest,
        "runner_config": {
            "fps": fps,
            "max_speed_scale": max_speed_scale,
            "unit_mode": unit_mode,
            "action_space": action_space,
        },
        "sim_eval": {
            "seeds_total": seeds_total,
            "seeds_passed": seeds_passed,
            "min_success_rate": min_success_rate,
            "collisions": collisions,
            "keepout_violations": keepout_violations,
        },
        "prerequisites": pre,
    }
    if supervised_real_run_record is not None:
        d["supervised_real_run_record"] = supervised_real_run_record
    return d


def _write_shadow_evidence(
    path: Path,
    pol_dir: Path,
    *,
    schema_version: str = SHADOW_EVIDENCE_SCHEMA_VERSION,
    profile_id: str = "rebot-b601dm",
    fps: int = 30,
    steps: int = 4,
    violations: Any = None,
    shadow_run_passed: bool = True,
    dry_run: bool = True,
    policy_sha256: str | None = None,
) -> tuple[Path, str]:
    payload = {
        "schema_version": schema_version,
        "run_id": "run-001",
        "policy": "onnx:test_pol",
        "policy_sha256": policy_sha256 if policy_sha256 is not None else compute_policy_digest(pol_dir),
        "profile_id": profile_id,
        "fps": fps,
        "steps": steps,
        "frames": 0,
        "violations": [] if violations is None else violations,
        "shadow_run_passed": shadow_run_passed,
        "dry_run": dry_run,
    }
    raw = json.dumps(payload).encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def test_compute_policy_digest_changes_on_single_byte_edit(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path)
    d0 = compute_policy_digest(pol_dir)
    assert len(d0) == 64

    model_path = pol_dir / "model.onnx"
    raw = bytearray(model_path.read_bytes())
    raw[-1] ^= 0x01
    model_path.write_bytes(bytes(raw))
    d1 = compute_policy_digest(pol_dir)
    assert d1 != d0

    p_json = pol_dir / "policy.json"
    p_json.write_text(p_json.read_text(encoding="utf-8") + " ", encoding="utf-8")
    d2 = compute_policy_digest(pol_dir)
    assert d2 != d1 and d2 != d0


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"use_data_location": True, "use_external_kv": True}, "EXTERNAL"),
        ({"use_data_location": True, "use_external_kv": False}, "EXTERNAL"),
        ({"use_data_location": False, "use_external_kv": True}, "external_data"),
    ],
)
def test_reject_external_onnx_tensor_data(tmp_path: Path, kw: dict[str, bool], match: str) -> None:
    ext_bytes = _make_external_data_onnx_bytes(**kw)
    with pytest.raises(ReleaseGateError, match=match):
        reject_external_onnx_data(ext_bytes)

    pol_dir = _make_strict_policy_dir(tmp_path, name="ext_pol")
    (pol_dir / "model.onnx").write_bytes(ext_bytes)
    with pytest.raises(ReleaseGateError, match=match):
        compute_policy_digest(pol_dir)


def test_reject_external_onnx_tensor_data_inside_model_functions_field_25() -> None:
    """ModelProto.functions is field 25; external tensor data inside FunctionProto nodes must be rejected."""
    b_dims = _encode_int(1, 2)
    b_dtype = _encode_int(2, 1)
    b_name = _encode_string(8, "fn_const_ext")
    kv = _encode_string(1, "location") + _encode_string(2, "fn_weights.bin")
    tensor_proto = b_dims + b_dtype + b_name + _encode_message(13, kv) + _encode_int(14, 1)

    # AttributeProto: name=1, t=5, type=4 (TENSOR)
    attr_proto = _encode_string(1, "value") + _encode_int(20, 4) + _encode_message(5, tensor_proto)
    # NodeProto: output=2, op_type=4, attribute=5
    fn_node = _encode_string(2, "out") + _encode_string(4, "Constant") + _encode_message(5, attr_proto)
    # FunctionProto: name=1, output=5, node=7
    func_proto = _encode_string(1, "custom_fn") + _encode_string(5, "out") + _encode_message(7, fn_node)
    # Empty GraphProto + ModelProto.functions (field 25)
    empty_graph = _encode_string(2, "main")
    model_bytes = (
        _encode_int(1, 8)
        + _encode_string(2, "test")
        + _encode_message(7, empty_graph)
        + _encode_message(25, func_proto)
    )
    with pytest.raises(ReleaseGateError, match="EXTERNAL"):
        reject_external_onnx_data(model_bytes)


def test_supervised_first_run_gate_allows_without_real_run_record_and_verifies_aliases(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path, robot="b601dm")
    gate_path = tmp_path / "gate.json"
    gate_dict = _make_gate_dict(pol_dir, tier="supervised_first_run", profile_id="rebot-b601dm")
    assert "supervised_real_run_record" not in gate_dict
    gate_path.write_text(json.dumps(gate_dict), encoding="utf-8")

    gate = load_release_gate(gate_path)
    assert gate.authorization_tier == "supervised_first_run"
    assert gate.supervised_real_run_record is None

    digest = verify_release_gate(
        gate,
        policy_dir=pol_dir,
        profile_id="rebot-dm",
        speed_scale=0.3,
        unit_mode="rad",
        action_space="joint_positions",
        fps=30,
        scene_id="pcb_inspection",
        tool_id="suction",
        calibration_digest=EMPTY_CALIBRATION_DIGEST,
    )
    assert digest == gate.policy_sha256


def test_production_release_requires_complete_real_run_record(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path, robot="b601dm")
    pol_sha = compute_policy_digest(pol_dir)
    gate_path = tmp_path / "prod_gate.json"

    # 1. Missing supervised_real_run_record
    bad_prod = _make_gate_dict(pol_dir, tier="production_release", max_speed_scale=0.5)
    gate_path.write_text(json.dumps(bad_prod), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="supervised_real_run_record"):
        load_release_gate(gate_path)

    # 2. Missing 'passed' key in supervised_real_run_record
    missing_passed = _make_gate_dict(
        pol_dir,
        tier="production_release",
        max_speed_scale=0.5,
        supervised_real_run_record={"run_id": "r1", "policy_sha256": pol_sha},
    )
    gate_path.write_text(json.dumps(missing_passed), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="supervised_real_run_record.passed"):
        load_release_gate(gate_path)

    # 3. Missing 'policy_sha256' key in supervised_real_run_record
    missing_sha = _make_gate_dict(
        pol_dir,
        tier="production_release",
        max_speed_scale=0.5,
        supervised_real_run_record={"run_id": "r1", "passed": True},
    )
    gate_path.write_text(json.dumps(missing_sha), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="supervised_real_run_record.policy_sha256"):
        load_release_gate(gate_path)

    # 4. passed=False rejected
    passed_false = _make_gate_dict(
        pol_dir,
        tier="production_release",
        max_speed_scale=0.5,
        supervised_real_run_record={"run_id": "r1", "passed": False, "policy_sha256": pol_sha},
    )
    gate_path.write_text(json.dumps(passed_false), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="supervised_real_run_record.passed must be True"):
        load_release_gate(gate_path)

    # 5. policy_sha256 mismatch rejected
    wrong_sha = _make_gate_dict(
        pol_dir,
        tier="production_release",
        max_speed_scale=0.5,
        supervised_real_run_record={"run_id": "r1", "passed": True, "policy_sha256": "0" * 64},
    )
    gate_path.write_text(json.dumps(wrong_sha), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="does not match gate policy_sha256"):
        load_release_gate(gate_path)

    # 6. Manual ReleaseGate instance missing record also fails in verify_release_gate
    gate_manual = ReleaseGate(
        schema_version=RELEASE_GATE_SCHEMA_VERSION,
        authorization_tier="production_release",
        policy_sha256=pol_sha,
        scene_id="pcb_inspection",
        tool_id="suction",
        profile_id="b601dm",
        calibration_digest=EMPTY_CALIBRATION_DIGEST,
        runner_config={"fps": 30, "max_speed_scale": 0.5, "unit_mode": "rad", "action_space": "joint_positions"},
        sim_eval={
            "seeds_total": 10,
            "seeds_passed": 10,
            "min_success_rate": 0.9,
            "collisions": 0,
            "keepout_violations": 0,
        },
        prerequisites={"calibration_verified": True, "power_cut_witnessed": True, "shadow_run_passed": True},
        supervised_real_run_record=None,
    )
    with pytest.raises(ReleaseGateError, match="supervised_real_run_record"):
        verify_release_gate(
            gate_manual,
            policy_dir=pol_dir,
            profile_id="b601dm",
            speed_scale=0.3,
            unit_mode="rad",
            action_space="joint_positions",
            fps=30,
            scene_id="pcb_inspection",
            tool_id="suction",
            calibration_digest=EMPTY_CALIBRATION_DIGEST,
        )

    # 7. Valid production_release passes at speed_scale=0.5 <= max_speed_scale=0.5
    good_prod = _make_gate_dict(
        pol_dir,
        tier="production_release",
        max_speed_scale=0.5,
        supervised_real_run_record={
            "run_id": "first-run-001",
            "operator": "alice",
            "passed": True,
            "policy_sha256": pol_sha,
        },
    )
    gate_path.write_text(json.dumps(good_prod), encoding="utf-8")
    prod_gate = load_release_gate(gate_path)
    digest = verify_release_gate(
        prod_gate,
        policy_dir=pol_dir,
        profile_id="rebot-b601dm",
        speed_scale=0.5,
        unit_mode="rad",
        action_space="joint_positions",
        fps=30,
        scene_id="pcb_inspection",
        tool_id="suction",
        calibration_digest=EMPTY_CALIBRATION_DIGEST,
    )
    assert digest == prod_gate.policy_sha256

    with pytest.raises(ReleaseGateError, match="max_speed_scale"):
        verify_release_gate(
            prod_gate,
            policy_dir=pol_dir,
            profile_id="rebot-b601dm",
            speed_scale=0.6,
            unit_mode="rad",
            action_space="joint_positions",
            fps=30,
            scene_id="pcb_inspection",
            tool_id="suction",
            calibration_digest=EMPTY_CALIBRATION_DIGEST,
        )


def test_verify_release_gate_rejects_all_failure_modes(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path, robot="b601dm", fps=30)
    base = _make_gate_dict(pol_dir)
    common_rt: dict[str, Any] = {
        "policy_dir": pol_dir,
        "profile_id": "b601dm",
        "speed_scale": 0.3,
        "unit_mode": "rad",
        "action_space": "joint_positions",
        "fps": 30,
        "scene_id": "pcb_inspection",
        "tool_id": "suction",
        "calibration_digest": EMPTY_CALIBRATION_DIGEST,
    }

    # 1. Policy digest mismatch (1 byte edited in model.onnx)
    gate = ReleaseGate.from_dict(base)
    model_path = pol_dir / "model.onnx"
    orig_bytes = model_path.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0xFF
    model_path.write_bytes(bytes(tampered))
    with pytest.raises(ReleaseGateError, match="Policy SHA-256 mismatch"):
        verify_release_gate(gate, **common_rt)
    model_path.write_bytes(orig_bytes)

    # 2. Profile ID mismatch or missing
    with pytest.raises(ReleaseGateError, match="profile_id"):
        verify_release_gate(gate, **{**common_rt, "profile_id": "so-arm101"})
    with pytest.raises(ReleaseGateError, match="non-empty 'profile_id'"):
        verify_release_gate(gate, **{**common_rt, "profile_id": None})

    # 3. Missing or mismatched scene_id / tool_id / calibration_digest
    for key in ("scene_id", "tool_id", "calibration_digest"):
        with pytest.raises(ReleaseGateError, match=key):
            verify_release_gate(gate, **{**common_rt, key: None})
        with pytest.raises(ReleaseGateError, match=key):
            verify_release_gate(gate, **{**common_rt, key: "tampered_value"})

    # 4. supervised_first_run speed_scale > 0.3
    with pytest.raises(ReleaseGateError, match="0.3"):
        verify_release_gate(gate, **{**common_rt, "speed_scale": 0.5})

    bad_first_speed = _make_gate_dict(pol_dir, tier="supervised_first_run", max_speed_scale=0.5)
    with pytest.raises(ReleaseGateError, match="0.3"):
        verify_release_gate(ReleaseGate.from_dict(bad_first_speed), **common_rt)

    # 5. sim_eval thresholds
    for override, pattern in (
        ({"seeds_total": 9, "seeds_passed": 9}, "seeds_total"),
        ({"seeds_total": 10, "seeds_passed": 8, "min_success_rate": 0.9}, "success rate"),
        ({"collisions": 1}, "collisions"),
        ({"keepout_violations": 1}, "keepout_violations"),
    ):
        d = _make_gate_dict(pol_dir, **override)
        with pytest.raises(ReleaseGateError, match=pattern):
            verify_release_gate(ReleaseGate.from_dict(d), **common_rt)

    # 6. Prerequisites false
    for flag in ("calibration_verified", "power_cut_witnessed", "shadow_run_passed"):
        d = _make_gate_dict(pol_dir, **{flag: False})
        with pytest.raises(ReleaseGateError, match=flag):
            verify_release_gate(ReleaseGate.from_dict(d), **common_rt)

    # 7. unit_mode / action_space / fps mismatch & manifest.fps != gate.fps bypass attempt
    with pytest.raises(ReleaseGateError, match="unit_mode"):
        verify_release_gate(gate, **{**common_rt, "unit_mode": "so101_norm"})
    with pytest.raises(ReleaseGateError, match="action_space"):
        verify_release_gate(gate, **{**common_rt, "action_space": "cartesian_xy_target"})
    with pytest.raises(ReleaseGateError, match="Runtime fps"):
        verify_release_gate(gate, **{**common_rt, "fps": 15})

    # Even if runtime fps matches gate fps=15, manifest.fps=30 must block!
    gate_wrong_fps = ReleaseGate.from_dict(_make_gate_dict(pol_dir, fps=15))
    with pytest.raises(ReleaseGateError, match="ONNX manifest fps"):
        verify_release_gate(gate_wrong_fps, **{**common_rt, "fps": 15})


def test_shadow_evidence_sha256_and_receipt_fields_enforced(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path, robot="b601dm")
    ev_path, ev_sha = _write_shadow_evidence(tmp_path / "shadow_ev.json", pol_dir)
    gate = ReleaseGate.from_dict(_make_gate_dict(pol_dir, shadow_evidence_sha256=ev_sha))
    rt: dict[str, Any] = {
        "policy_dir": pol_dir,
        "profile_id": "b601dm",
        "speed_scale": 0.3,
        "unit_mode": "rad",
        "action_space": "joint_positions",
        "fps": 30,
        "scene_id": "pcb_inspection",
        "tool_id": "suction",
        "calibration_digest": EMPTY_CALIBRATION_DIGEST,
    }

    # Missing shadow_evidence_path when gate declares shadow_evidence_sha256 -> rejected!
    with pytest.raises(ReleaseGateError, match="shadow-evidence"):
        verify_release_gate(gate, **rt, shadow_evidence_path=None)

    # Valid shadow evidence passes
    assert verify_release_gate(gate, **rt, shadow_evidence_path=ev_path) == gate.policy_sha256

    # Tampered evidence file -> SHA-256 mismatch
    ev_bytes = ev_path.read_bytes()
    ev_path.write_bytes(ev_bytes + b" ")
    with pytest.raises(ReleaseGateError, match="Shadow evidence SHA-256 mismatch"):
        verify_release_gate(gate, **rt, shadow_evidence_path=ev_path)

    # Receipt field validations (even without hash pinning)
    gate_no_hash = ReleaseGate.from_dict(_make_gate_dict(pol_dir))
    for bad_kw, match in (
        ({"schema_version": "rebot-shadow-evidence/v0"}, "schema_version"),
        ({"dry_run": False}, "dry_run"),
        ({"shadow_run_passed": False}, "shadow_run_passed"),
        ({"policy_sha256": "f" * 64}, "policy_sha256"),
        ({"profile_id": "so-arm101"}, "profile_id"),
        ({"fps": 15}, "fps"),
        ({"steps": 0}, "steps"),
        ({"violations": [{"type": "bad_action"}]}, "violations"),
    ):
        bad_ev, _ = _write_shadow_evidence(tmp_path / "bad_ev.json", pol_dir, **bad_kw)
        with pytest.raises(ReleaseGateError, match=match):
            verify_release_gate(gate_no_hash, **rt, shadow_evidence_path=bad_ev)


def test_load_release_gate_rejects_missing_fields_and_wrong_types_and_calib_digest(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path, robot="b601dm")
    base = _make_gate_dict(pol_dir)

    with pytest.raises(ReleaseGateError, match="does not exist"):
        load_release_gate(tmp_path / "missing.json")

    bad = dict(base)
    bad["schema_version"] = "rebot-release-gate/v0"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="schema_version"):
        load_release_gate(p)

    bad_bool = _make_gate_dict(pol_dir)
    bad_bool["sim_eval"]["seeds_total"] = True
    p.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="seeds_total"):
        load_release_gate(p)

    bad_missing = dict(base)
    bad_missing.pop("calibration_digest")
    p.write_text(json.dumps(bad_missing), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="calibration_digest"):
        load_release_gate(p)

    bad_ev = _make_gate_dict(pol_dir, shadow_evidence_sha256="not-a-sha")
    p.write_text(json.dumps(bad_ev), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="shadow_evidence_sha256"):
        load_release_gate(p)

    # Calibration digest helper
    assert compute_calibration_digest(None) == EMPTY_CALIBRATION_DIGEST
    calib_file = tmp_path / "calib.json"
    calib_file.write_text('{"motor_offsets": [0, 0, 0, 0, 0, 0]}', encoding="utf-8")
    c_sha = compute_calibration_digest(calib_file)
    assert len(c_sha) == 64 and c_sha != EMPTY_CALIBRATION_DIGEST
