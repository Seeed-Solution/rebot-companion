"""Tests for the T1.1 double release interlock (`rebot_companion.release_gate`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_companion.onnx_policy import build_linear_onnx_bytes, scaffold_onnx_policy
from rebot_companion.release_gate import (
    RELEASE_GATE_SCHEMA_VERSION,
    ReleaseGate,
    ReleaseGateError,
    compute_policy_digest,
    load_release_gate,
    verify_release_gate,
)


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
    pol_dir = scaffold_onnx_policy(tmp_path / name, policy_id=name, action_dim=action_dim, robot=robot)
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


def _make_gate_dict(
    pol_dir: Path,
    *,
    tier: str = "supervised_first_run",
    profile_id: str = "b601dm",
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
        "scene_id": "pcb_inspection",
        "tool_id": "suction",
        "profile_id": profile_id,
        "calibration_digest": "calib-sha256-deadbeef",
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


def test_compute_policy_digest_changes_on_single_byte_edit(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path)
    d0 = compute_policy_digest(pol_dir)
    assert len(d0) == 64

    # 1-byte mutation in model.onnx changes digest
    model_path = pol_dir / "model.onnx"
    raw = bytearray(model_path.read_bytes())
    raw[-1] ^= 0x01
    model_path.write_bytes(bytes(raw))
    d1 = compute_policy_digest(pol_dir)
    assert d1 != d0

    # 1-byte mutation in policy.json changes digest
    p_json = pol_dir / "policy.json"
    p_json.write_text(p_json.read_text(encoding="utf-8") + " ", encoding="utf-8")
    d2 = compute_policy_digest(pol_dir)
    assert d2 != d1 and d2 != d0


def test_supervised_first_run_gate_allows_without_real_run_record_and_verifies_aliases(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path, robot="b601dm")
    gate_path = tmp_path / "gate.json"
    gate_dict = _make_gate_dict(pol_dir, tier="supervised_first_run", profile_id="rebot-b601dm")
    assert "supervised_real_run_record" not in gate_dict
    gate_path.write_text(json.dumps(gate_dict), encoding="utf-8")

    gate = load_release_gate(gate_path)
    assert gate.authorization_tier == "supervised_first_run"
    assert gate.supervised_real_run_record is None

    # Profile ID aliases ("rebot-dm", "b601_dm", "rebot_b601dm") normalize identically
    digest = verify_release_gate(
        gate,
        policy_dir=pol_dir,
        profile_id="rebot-dm",
        speed_scale=0.3,
        unit_mode="rad",
        action_space="joint_positions",
        fps=30,
    )
    assert digest == gate.policy_sha256


def test_production_release_requires_supervised_real_run_record_and_allows_higher_speed(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path, robot="b601dm")
    gate_path = tmp_path / "prod_gate.json"

    # Missing supervised_real_run_record rejected fail-closed
    bad_prod = _make_gate_dict(pol_dir, tier="production_release", max_speed_scale=0.5)
    gate_path.write_text(json.dumps(bad_prod), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="supervised_real_run_record"):
        load_release_gate(gate_path)

    # Also rejected when manually constructed and passed to verify_release_gate
    gate_manual = ReleaseGate(
        schema_version=RELEASE_GATE_SCHEMA_VERSION,
        authorization_tier="production_release",
        policy_sha256=compute_policy_digest(pol_dir),
        scene_id="pcb_inspection",
        tool_id="suction",
        profile_id="b601dm",
        calibration_digest="calib-sha256-deadbeef",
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
        verify_release_gate(gate_manual, policy_dir=pol_dir, profile_id="b601dm", speed_scale=0.3)

    # Valid production_release passes at speed_scale=0.5 <= max_speed_scale=0.5
    good_prod = _make_gate_dict(
        pol_dir,
        tier="production_release",
        max_speed_scale=0.5,
        supervised_real_run_record={
            "run_id": "first-run-001",
            "operator": "alice",
            "passed": True,
            "policy_sha256": compute_policy_digest(pol_dir),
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
    )
    assert digest == prod_gate.policy_sha256

    # Exceeding gate max_speed_scale (0.6 > 0.5) is still rejected
    with pytest.raises(ReleaseGateError, match="max_speed_scale"):
        verify_release_gate(prod_gate, policy_dir=pol_dir, profile_id="rebot-b601dm", speed_scale=0.6)


def test_verify_release_gate_rejects_all_failure_modes(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path, robot="b601dm")
    base = _make_gate_dict(pol_dir)

    # 1. Policy digest mismatch (1 byte edited in model.onnx)
    gate = ReleaseGate.from_dict(base)
    model_path = pol_dir / "model.onnx"
    orig_bytes = model_path.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0xFF
    model_path.write_bytes(bytes(tampered))
    with pytest.raises(ReleaseGateError, match="Policy SHA-256 mismatch"):
        verify_release_gate(gate, policy_dir=pol_dir, profile_id="b601dm", speed_scale=0.3)
    model_path.write_bytes(orig_bytes)

    # 2. Profile ID mismatch (including canonical_robot_id mismatch)
    with pytest.raises(ReleaseGateError, match="profile_id"):
        verify_release_gate(gate, policy_dir=pol_dir, profile_id="so-arm101", speed_scale=0.3)
    with pytest.raises(ReleaseGateError, match="non-empty 'profile_id'"):
        verify_release_gate(gate, policy_dir=pol_dir, profile_id=None, speed_scale=0.3)

    # 3. supervised_first_run speed_scale > 0.3
    with pytest.raises(ReleaseGateError, match="0.3"):
        verify_release_gate(gate, policy_dir=pol_dir, profile_id="b601dm", speed_scale=0.5)

    # Even if gate itself declares max_speed_scale=0.5 on supervised_first_run, speed_scale=0.3 is still rejected
    bad_first_speed = _make_gate_dict(pol_dir, tier="supervised_first_run", max_speed_scale=0.5)
    with pytest.raises(ReleaseGateError, match="0.3"):
        verify_release_gate(
            ReleaseGate.from_dict(bad_first_speed),
            policy_dir=pol_dir,
            profile_id="b601dm",
            speed_scale=0.3,
        )

    # 4. sim_eval thresholds: seeds_total < 10, low success rate, collisions > 0, keepout_violations > 0
    for override, pattern in (
        ({"seeds_total": 9, "seeds_passed": 9}, "seeds_total"),
        ({"seeds_total": 10, "seeds_passed": 8, "min_success_rate": 0.9}, "success rate"),
        ({"collisions": 1}, "collisions"),
        ({"keepout_violations": 1}, "keepout_violations"),
    ):
        d = _make_gate_dict(pol_dir, **override)
        with pytest.raises(ReleaseGateError, match=pattern):
            verify_release_gate(ReleaseGate.from_dict(d), policy_dir=pol_dir, profile_id="b601dm", speed_scale=0.3)

    # 5. Prerequisites false
    for flag in ("calibration_verified", "power_cut_witnessed", "shadow_run_passed"):
        d = _make_gate_dict(pol_dir, **{flag: False})
        with pytest.raises(ReleaseGateError, match=flag):
            verify_release_gate(ReleaseGate.from_dict(d), policy_dir=pol_dir, profile_id="b601dm", speed_scale=0.3)

    # 6. unit_mode / action_space / fps mismatch
    with pytest.raises(ReleaseGateError, match="unit_mode"):
        verify_release_gate(gate, policy_dir=pol_dir, profile_id="b601dm", speed_scale=0.3, unit_mode="so101_norm")
    with pytest.raises(ReleaseGateError, match="action_space"):
        verify_release_gate(
            gate, policy_dir=pol_dir, profile_id="b601dm", speed_scale=0.3, action_space="cartesian_xy_target"
        )
    with pytest.raises(ReleaseGateError, match="fps"):
        verify_release_gate(gate, policy_dir=pol_dir, profile_id="b601dm", speed_scale=0.3, fps=15)


def test_load_release_gate_rejects_missing_fields_and_wrong_types(tmp_path: Path) -> None:
    pol_dir = _make_strict_policy_dir(tmp_path, robot="b601dm")
    base = _make_gate_dict(pol_dir)

    # Missing file
    with pytest.raises(ReleaseGateError, match="does not exist"):
        load_release_gate(tmp_path / "missing.json")

    # Wrong schema_version
    bad = dict(base)
    bad["schema_version"] = "rebot-release-gate/v0"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="schema_version"):
        load_release_gate(p)

    # Bool disguised as int in sim_eval.seeds_total
    bad_bool = _make_gate_dict(pol_dir)
    bad_bool["sim_eval"]["seeds_total"] = True
    p.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="seeds_total"):
        load_release_gate(p)

    # Missing required field
    bad_missing = dict(base)
    bad_missing.pop("calibration_digest")
    p.write_text(json.dumps(bad_missing), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="calibration_digest"):
        load_release_gate(p)

    # Invalid shadow_evidence_sha256 format & shadow_evidence_path check
    bad_ev = _make_gate_dict(pol_dir, shadow_evidence_sha256="not-a-sha")
    p.write_text(json.dumps(bad_ev), encoding="utf-8")
    with pytest.raises(ReleaseGateError, match="shadow_evidence_sha256"):
        load_release_gate(p)

    ev_file = tmp_path / "shadow_evidence.json"
    ev_bytes = json.dumps(
        {"policy_sha256": compute_policy_digest(pol_dir), "shadow_run_passed": True}
    ).encode("utf-8")
    ev_file.write_bytes(ev_bytes)
    ev_sha = hashlib.sha256(ev_bytes).hexdigest()
    good_ev = _make_gate_dict(pol_dir, shadow_evidence_sha256=ev_sha)
    assert (
        verify_release_gate(
            ReleaseGate.from_dict(good_ev),
            policy_dir=pol_dir,
            profile_id="b601dm",
            speed_scale=0.3,
            shadow_evidence_path=ev_file,
        )
        == good_ev["policy_sha256"]
    )

    # Tampered shadow evidence file fails SHA-256 check
    ev_file.write_bytes(ev_bytes + b" ")
    with pytest.raises(ReleaseGateError, match="Shadow evidence SHA-256 mismatch"):
        verify_release_gate(
            ReleaseGate.from_dict(good_ev),
            policy_dir=pol_dir,
            profile_id="b601dm",
            speed_scale=0.3,
            shadow_evidence_path=ev_file,
        )
