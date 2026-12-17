"""Tests for RDP-2C residual RL parity in rebot-companion:
- Golden fixture parity (exact 3-entry digest + inference within 1e-5 across all 5 cases)
- Manifest validation negatives (fields, broadcast/array, finiteness/sign, unknown keys, paths/aliases, widths, RMLP)
- 2-entry digest unchanged + 3-entry digest tamper precedence
- Runtime NON_FINITE stops (base/residual/scale==0/pre-clamp overflow/combined overflow, PolicyRunner stop)
- Combined RMLP budget checks (2M/4M hard POLICY_TOO_LARGE, 100k/100k SG2002 ceiling warning)
- Export/packaging CLI & API round-trip + ArmdSandboxClient upload
- SDK ActionStatus.policy_stats.residual_enabled and NON_FINITE / POLICY_TOO_LARGE hints
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot._hints import _hint
from rebot.client import ActionStatus, ArmStatus
from rebot_companion.onnx_manifest import OnnxPolicyManifest, load_onnx_manifest
from rebot_companion.onnx_policy import build_linear_onnx_bytes
from rebot_companion.policy_models import (
    STATE_KEY,
    VISION_KEY,
    NonFiniteActionError,
    RmlpPolicy,
    eval_residual_step_f32,
)
from rebot_companion.policy_runner import PolicyRunner
from rebot_companion.release_gate import (
    EMPTY_CALIBRATION_DIGEST,
    RELEASE_GATE_SCHEMA_VERSION,
    ReleaseGate,
    ReleaseGateError,
    compute_policy_bundle_digest_bytes,
    compute_policy_digest,
    verify_release_gate,
)
from rebot_companion.rmlp_export import (
    RmlpActivation,
    RmlpExportError,
    RmlpLayer,
    encode_rmlp_bytes,
    export_rmlp_for_policy_dir,
    preflight_rmlp_pair_budget,
)
from rebot_companion.scenes.cli import main as scenes_main
from rebot_companion.scenes.client import ArmdSandboxClient

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "policy_residual_golden.json"


def _write_golden_case(tmp_path: Path, case: dict[str, Any]) -> Path:
    pol_dir = tmp_path / str(case["name"])
    pol_dir.mkdir(parents=True, exist_ok=True)
    (pol_dir / "policy.json").write_text(case["policy_json_text"], encoding="utf-8")
    base_path = pol_dir / case["manifest"]["model_file"]
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.write_bytes(bytes.fromhex(case["base_rmlp_hex"]))
    res_path = pol_dir / case["manifest"]["residual"]["model_file"]
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_bytes(bytes.fromhex(case["residual_rmlp_hex"]))
    return pol_dir


def _minimal_residual_manifest(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "format": "rebot-onnx-policy/v1",
        "name": "res_unit_test",
        "robot": "so-arm101",
        "action_dim": 6,
        "action_space": "joint_positions",
        "unit_mode": "rad",
        "joint_names": ["j1", "j2", "j3", "j4", "j5", "j6"],
        "model_file": "base.rmlp",
        "residual": {
            "model_file": "residual.rmlp",
            "scale": 0.5,
            "max_residual": 0.1,
            "input_includes_base_action": False,
        },
    }
    base.update(overrides)
    return base


def _identity_rmlp(in_dim: int, out_dim: int, *, weight_val: float = 0.25, bias_val: float = 0.0) -> bytes:
    w = np.zeros((out_dim, in_dim), dtype=np.float32)
    for i in range(min(in_dim, out_dim)):
        w[i, i] = np.float32(weight_val)
    b = np.full((out_dim,), np.float32(bias_val), dtype=np.float32)
    layer = RmlpLayer(in_dim=in_dim, out_dim=out_dim, activation=RmlpActivation.NONE, weights=w, bias=b)
    return encode_rmlp_bytes([layer])


# ---------------------------------------------------------------------------
# 1. Golden fixture parity (exact 3-entry digest + <= 1e-5 step parity)
# ---------------------------------------------------------------------------


def test_residual_golden_fixture_parity(tmp_path: Path) -> None:
    fixture = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert fixture["schema_version"] == "rebot-residual-golden/v1"
    tol = float(fixture["tolerance"])
    assert tol == pytest.approx(1e-5)
    assert len(fixture["cases"]) >= 5

    for case in fixture["cases"]:
        pol_dir = _write_golden_case(tmp_path, case)
        digest = compute_policy_digest(pol_dir)
        assert digest == case["expected_release_digest"], f"digest mismatch for {case['name']}"

        pol = RmlpPolicy(pol_dir)
        assert pol.is_residual is True
        assert pol.policy_sha256 == case["expected_release_digest"]

        got = pol.step_arm_rad(
            case["measured_arm_rad"],
            case["arm_limits"],
            gripper_index=case["gripper_index"],
            gripper_bounds=case["gripper_bounds"],
            vision_features=case["vision_features"],
        )
        exp = np.asarray(case["expected_arm_target_rad"], dtype=np.float32)
        max_diff = float(np.max(np.abs(got - exp)))
        assert max_diff <= tol, f"{case['name']}: max_diff={max_diff} > {tol}"

        if case["name"] == "scale_zero_rad":
            base_exp = np.asarray(case["expected_base_only_arm_rad"], dtype=np.float32)
            assert float(np.max(np.abs(got - base_exp))) <= tol

        # Verify commit_gate path produces bit-identical output to select() (no double-denormalization).
        state_in = np.asarray(case["measured_arm_rad"], dtype=np.float32)
        obs: dict[str, np.ndarray] = {STATE_KEY: state_in}
        if case["vision_features"] is not None:
            obs[VISION_KEY] = np.asarray(case["vision_features"], dtype=np.float32)
        from rebot_companion._policy_chunking import ChunkRunContext, ChunkSource, CommitGateParams

        pol.reset()
        now = time.monotonic()
        pol.sync_run_context(ChunkRunContext(mode="shadow", epoch_id=1, lease_generation=0, active_ok=True))
        pol.plan_chunk_step(obs, 0, source=ChunkSource(joint_captured_at=now))
        decision = pol.commit_gate(
            now,
            now,
            1.0 / 30.0,
            None,
            CommitGateParams(max_fresh_joint_age_ms=500.0, max_cached_joint_age_ms=500.0),
        )
        assert decision.submit is True and decision.target is not None
        direct = pol.select(obs, 0, 0.0)
        assert direct is not None
        assert np.allclose(decision.target, direct, atol=1e-7)


# ---------------------------------------------------------------------------
# 2. Manifest validation negatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mutator", "err_match"),
    [
        (lambda d: d.update(residual="not-an-object"), "INVALID_POLICY"),
        (lambda d: d["residual"].update(unknown_key=1), "unknown field 'residual.unknown_key'"),
        (lambda d: d["residual"].pop("model_file"), "residual.model_file"),
        (lambda d: d["residual"].update(model_file=""), "residual.model_file"),
        (lambda d: d["residual"].update(model_file=" residual.rmlp"), "whitespace"),
        (lambda d: d["residual"].update(model_file="../escape.rmlp"), "forbidden path"),
        (lambda d: d["residual"].update(model_file="/abs/residual.rmlp"), "safe relative path"),
        (lambda d: d["residual"].update(model_file="C:residual.rmlp"), "drive prefix"),
        (lambda d: d["residual"].update(model_file="res\x00.rmlp"), "safe relative path"),
        (lambda d: d["residual"].update(model_file="base.rmlp"), "must not alias base"),
        (lambda d: d["residual"].update(model_file="./base.rmlp"), "must not alias base"),
        (lambda d: d["residual"].update(model_file="policy.json"), "must not alias policy.json"),
        (lambda d: d["residual"].pop("scale"), "residual.scale"),
        (lambda d: d["residual"].update(scale=-0.1), ">= 0.0"),
        (lambda d: d["residual"].update(scale=float("nan")), "non-finite"),
        (lambda d: d["residual"].update(scale=float("inf")), "non-finite"),
        (lambda d: d["residual"].update(scale=1e300), "overflows f32"),
        (lambda d: d["residual"].update(scale=True), "finite number"),
        (lambda d: d["residual"].update(scale=[0.5, 0.5]), "does not match action_dim"),
        (lambda d: d["residual"].pop("max_residual"), "residual.max_residual"),
        (lambda d: d["residual"].update(max_residual=0.0), "strictly > 0.0"),
        (lambda d: d["residual"].update(max_residual=-0.1), "strictly > 0.0"),
        (lambda d: d["residual"].update(max_residual=1e-50), "strictly > 0.0"),  # underflows f32 to 0.0
        (lambda d: d["residual"].update(max_residual=[0.1] * 5), "does not match action_dim"),
        (lambda d: d["residual"].pop("input_includes_base_action"), "input_includes_base_action"),
        (lambda d: d["residual"].update(input_includes_base_action=1), "must be a boolean"),
        (lambda d: d["residual"].update(input_includes_base_action="false"), "must be a boolean"),
        (
            lambda d: d["residual"].update(
                normalization={"action_mean": [0.0] * 6, "action_std": [1.0] * 6, "state_mean": [0.0] * 6}
            ),
            "output-only",
        ),
        (lambda d: d["residual"].update(normalization={"action_mean": [0.0] * 6}), "paired"),
        (
            lambda d: d["residual"].update(normalization={"action_mean": [0.0] * 6, "action_std": [0.0] * 6}),
            "strictly > 0.0",
        ),
        (
            lambda d: d["residual"].update(normalization={"action_mean": [0.0] * 5, "action_std": [1.0] * 6}),
            "does not match expected action_dim",
        ),
        (lambda d: d.update(chunking={"chunk_size": 4, "replan_every": 2}), "chunk_size == 1"),
        (lambda d: d.update(action_space="delta_pose"), "joint_positions"),
        (
            lambda d: d.update(
                model_file="base.onnx",
                inputs={"state": {"name": "s", "shape": [1, 6]}},
                outputs={"action": {"name": "a", "shape": [1, 6]}},
            ),
            "UNSUPPORTED_BACKEND",
        ),
        (lambda d: d["residual"].update(model_file="residual.onnx"), "UNSUPPORTED_BACKEND"),
        (lambda d: d["residual"].update(model_file="residual.mlp.json"), "UNSUPPORTED_BACKEND"),
    ],
)
def test_residual_manifest_validation_negatives(mutator: Any, err_match: str) -> None:
    raw = _minimal_residual_manifest()
    mutator(raw)
    with pytest.raises(ValueError, match=err_match):
        OnnxPolicyManifest.from_dict(raw)


def test_residual_manifest_width_budget_and_null_omitted() -> None:
    # Null residual selects single-model path
    m_null = OnnxPolicyManifest.from_dict(_minimal_residual_manifest(residual=None))
    assert m_null.is_residual is False
    assert m_null.residual_spec is None

    # Residual input width exceeding 1024 rejected (state 6 + emb 1018 = 1024 base, + 6 base_action = 1030 > 1024)
    over = _minimal_residual_manifest(
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 1018,
            "history_len": 1,
            "max_staleness_ms": 200,
            "max_window_span_ms": 400,
            "encoder_artifact_sha256": "a" * 64,
            "preprocess_config_sha256": "b" * 64,
        },
        residual={
            "model_file": "residual.rmlp",
            "scale": 0.5,
            "max_residual": 0.1,
            "input_includes_base_action": True,
        },
    )
    with pytest.raises(ValueError, match="exceeds budget"):
        OnnxPolicyManifest.from_dict(over)


def test_residual_symlink_escape_and_alias_rejected(tmp_path: Path) -> None:
    pol_dir = tmp_path / "pol"
    pol_dir.mkdir()
    outside = tmp_path / "outside.rmlp"
    outside.write_bytes(_identity_rmlp(6, 6))
    (pol_dir / "base.rmlp").write_bytes(_identity_rmlp(6, 6))
    (pol_dir / "escape.rmlp").symlink_to(outside)
    (pol_dir / "alias_base.rmlp").symlink_to(pol_dir / "base.rmlp")

    # Symlink escape
    (pol_dir / "policy.json").write_text(
        json.dumps(
            _minimal_residual_manifest(
                residual={
                    "model_file": "escape.rmlp",
                    "scale": 0.5,
                    "max_residual": 0.1,
                    "input_includes_base_action": False,
                }
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside policy directory"):
        load_onnx_manifest(pol_dir)
    with pytest.raises(ReleaseGateError, match="escapes"):
        compute_policy_digest(pol_dir)

    # Symlink alias of base model
    (pol_dir / "policy.json").write_text(
        json.dumps(
            _minimal_residual_manifest(
                residual={
                    "model_file": "alias_base.rmlp",
                    "scale": 0.5,
                    "max_residual": 0.1,
                    "input_includes_base_action": False,
                }
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not alias base"):
        load_onnx_manifest(pol_dir)
    with pytest.raises(ReleaseGateError, match="must not alias base"):
        compute_policy_digest(pol_dir)


def test_residual_model_dimension_mismatch_rejected(tmp_path: Path) -> None:
    pol_dir = tmp_path / "dim_mismatch"
    pol_dir.mkdir()
    (pol_dir / "base.rmlp").write_bytes(_identity_rmlp(6, 6))
    # input_includes_base_action=True requires residual input dim 12, give 6 instead
    (pol_dir / "residual.rmlp").write_bytes(_identity_rmlp(6, 6))
    (pol_dir / "policy.json").write_text(
        json.dumps(
            _minimal_residual_manifest(
                residual={
                    "model_file": "residual.rmlp",
                    "scale": 0.5,
                    "max_residual": 0.1,
                    "input_includes_base_action": True,
                }
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="residual RMLP input_dim"):
        RmlpPolicy(pol_dir)


# ---------------------------------------------------------------------------
# 3. 2-entry digest unchanged + 3-entry tamper precedence
# ---------------------------------------------------------------------------


def test_two_entry_digest_unchanged_and_three_entry_tamper_precedence(tmp_path: Path) -> None:
    # Verify exact 2-entry digest encoding is completely unchanged.
    pj = b'{"format":"rebot-onnx-policy/v1"}'
    mb = b"RMLP\x01payload"
    import hashlib

    h = hashlib.sha256()
    for name, content in (("policy.json", pj), ("model.rmlp", mb)):
        h.update(name.encode("utf-8") + b"\x00" + str(len(content)).encode("ascii") + b"\x00" + content)
    assert compute_policy_bundle_digest_bytes(pj, mb, "model.rmlp") == h.hexdigest()

    # Verify 3-entry digest changes on any mutation and rejects broken-header tamper BEFORE decoding.
    fixture = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    case = fixture["cases"][0]
    pol_dir = _write_golden_case(tmp_path, case)
    orig_digest = compute_policy_digest(pol_dir)
    assert orig_digest == case["expected_release_digest"]

    gate = ReleaseGate.from_dict(
        {
            "schema_version": RELEASE_GATE_SCHEMA_VERSION,
            "authorization_tier": "supervised_first_run",
            "policy_sha256": orig_digest,
            "scene_id": "scn",
            "tool_id": "tl",
            "profile_id": "so-arm101",
            "calibration_digest": EMPTY_CALIBRATION_DIGEST,
            "runner_config": {
                "fps": 30,
                "max_speed_scale": 0.3,
                "unit_mode": "rad",
                "action_space": "joint_positions",
            },
            "sim_eval": {
                "seeds_total": 10,
                "seeds_passed": 10,
                "min_success_rate": 0.9,
                "collisions": 0,
                "keepout_violations": 0,
            },
            "prerequisites": {
                "calibration_verified": True,
                "power_cut_witnessed": True,
                "shadow_run_passed": True,
            },
        }
    )
    # Valid onboard verification passes (pc_live=False)
    verified = verify_release_gate(
        gate,
        policy_dir=pol_dir,
        profile_id="so-arm101",
        speed_scale=0.3,
        unit_mode="rad",
        action_space="joint_positions",
        fps=30,
        scene_id="scn",
        tool_id="tl",
        calibration_digest=EMPTY_CALIBRATION_DIGEST,
        pc_live=False,
    )
    assert verified == orig_digest

    # Same-size mutation of residual.rmlp with broken RMLP magic header -> must fail digest check!
    res_file = pol_dir / case["manifest"]["residual"]["model_file"]
    orig_res = bytearray(res_file.read_bytes())
    orig_res[:4] = b"BAD!"
    res_file.write_bytes(bytes(orig_res))
    assert compute_policy_digest(pol_dir) != orig_digest
    with pytest.raises(ReleaseGateError, match="Policy SHA-256 mismatch"):
        verify_release_gate(
            gate,
            policy_dir=pol_dir,
            profile_id="so-arm101",
            speed_scale=0.3,
            unit_mode="rad",
            action_space="joint_positions",
            fps=30,
            scene_id="scn",
            tool_id="tl",
            calibration_digest=EMPTY_CALIBRATION_DIGEST,
            pc_live=False,
        )


# ---------------------------------------------------------------------------
# 4. Runtime NON_FINITE safety (unit + PolicyRunner stop)
# ---------------------------------------------------------------------------


def test_residual_non_finite_branches_and_pre_clamp_overflow(tmp_path: Path) -> None:
    from rebot_companion.onnx_residual import ResidualPolicySpec

    ok_layer = [
        RmlpLayer(
            in_dim=6,
            out_dim=6,
            activation=RmlpActivation.NONE,
            weights=np.eye(6, dtype=np.float32),
            bias=np.zeros(6, dtype=np.float32),
        )
    ]
    huge_layer = [
        RmlpLayer(
            in_dim=6,
            out_dim=6,
            activation=RmlpActivation.NONE,
            weights=np.eye(6, dtype=np.float32) * np.float32(1e30),
            bias=np.zeros(6, dtype=np.float32),
        )
    ]
    obs = np.full(6, 1e10, dtype=np.float32)

    # 1. Base overflow -> NON_FINITE
    spec_ok = ResidualPolicySpec("r.rmlp", (0.5,) * 6, (0.1,) * 6, False)
    with pytest.raises(NonFiniteActionError, match="NON_FINITE"):
        eval_residual_step_f32(huge_layer, ok_layer, obs, spec=spec_ok)

    # 2. Residual overflow EVEN WHEN scale == 0.0 -> NON_FINITE
    spec_zero = ResidualPolicySpec("r.rmlp", (0.0,) * 6, (0.1,) * 6, False)
    with pytest.raises(NonFiniteActionError, match="NON_FINITE"):
        eval_residual_step_f32(ok_layer, huge_layer, obs, spec=spec_zero)

    # 3. Pre-clamp overflow: scale * res overflows f32 BEFORE clamp -> NON_FINITE (not silently clamped!)
    big_res = [
        RmlpLayer(
            in_dim=6,
            out_dim=6,
            activation=RmlpActivation.NONE,
            weights=np.eye(6, dtype=np.float32) * np.float32(1e20),
            bias=np.zeros(6, dtype=np.float32),
        )
    ]
    spec_big_scale = ResidualPolicySpec("r.rmlp", (1e25,) * 6, (0.1,) * 6, False)
    with pytest.raises(NonFiniteActionError, match="scaled residual"):
        eval_residual_step_f32(ok_layer, big_res, np.ones(6, dtype=np.float32), spec=spec_big_scale)

    # 4. Combined sum overflow (base_u + clamped -> inf) -> NON_FINITE
    spec_huge_max = ResidualPolicySpec("r.rmlp", (1.0,) * 6, (3e38,) * 6, False)
    near_max_layer = [
        RmlpLayer(
            in_dim=6,
            out_dim=6,
            activation=RmlpActivation.NONE,
            weights=np.eye(6, dtype=np.float32) * np.float32(2.5e38),
            bias=np.zeros(6, dtype=np.float32),
        )
    ]
    with pytest.raises(NonFiniteActionError, match="combined residual"):
        eval_residual_step_f32(near_max_layer, near_max_layer, np.ones(6, dtype=np.float32), spec=spec_huge_max)


def test_policy_runner_stops_with_non_finite_on_residual_overflow(tmp_path: Path) -> None:
    pol_dir = tmp_path / "nf_pol"
    pol_dir.mkdir()
    (pol_dir / "base.rmlp").write_bytes(_identity_rmlp(6, 6, weight_val=1.0))
    # Residual produces 1e20 * x; with scale=1e25 this overflows f32 -> NON_FINITE before clamp.
    (pol_dir / "residual.rmlp").write_bytes(_identity_rmlp(6, 6, weight_val=1e20, bias_val=1e20))
    (pol_dir / "policy.json").write_text(
        json.dumps(
            _minimal_residual_manifest(
                residual={
                    "model_file": "residual.rmlp",
                    "scale": 1e25,
                    "max_residual": 0.1,
                    "input_includes_base_action": False,
                }
            )
        ),
        encoding="utf-8",
    )
    pol = RmlpPolicy(pol_dir)
    pol.warmup = False  # exercise step-0 stop inside _shadow_loop

    class _FakeResp:
        def __init__(self, data: dict[str, Any]) -> None:
            self._data = data

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return self._data

    class _FakeClient:
        def get_safety_describe(self) -> dict[str, Any]:
            return {"device": {"follower": "mock"}, "timing": {"control_hz": 100.0}}

        def request(self, method: str, path: str, **kwargs: Any) -> _FakeResp:
            assert path == "/api/v1/observation/schema"
            return _FakeResp(
                {
                    "dof": 6,
                    "profile_id": "so-arm101",
                    "joint_names": ["j1", "j2", "j3", "j4", "j5", "j6"],
                    "limits": [
                        {
                            "name": f"j{i + 1}",
                            "min_position": -2.0,
                            "max_position": 2.0,
                            "max_velocity": 2.0,
                            "max_acceleration": 4.0,
                            "max_torque": 5.0,
                        }
                        for i in range(6)
                    ],
                }
            )

    class _FakeObsStream:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._obs = ArmStatus.from_dict(
                {
                    "timestamp": time.time(),
                    "positions": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                    "velocities": [0.0] * 6,
                    "torques": [0.0] * 6,
                    "is_torqued": True,
                    "safety_state": "OPERATIONAL",
                    "mode": "IDLE",
                }
            )

        def open(self) -> _FakeObsStream:
            return self

        def wait_for_observation(self, timeout: float) -> ArmStatus:
            return self._obs

        def latest_observation_timed(self) -> tuple[float, ArmStatus]:
            return time.monotonic(), self._obs

        def close(self) -> None:
            pass

    import rebot_companion.policy_runner as pr_mod

    orig_stream = pr_mod._ObservationStream
    pr_mod._ObservationStream = _FakeObsStream  # type: ignore[misc]
    try:
        runner = PolicyRunner(
            policy=pol,
            client=_FakeClient(),  # type: ignore[arg-type]
            dry_run=True,
            max_steps=5,
            max_seconds=5.0,
        )
        res = runner.run()
    finally:
        pr_mod._ObservationStream = orig_stream  # type: ignore[misc]

    assert res.reason == "NON_FINITE"
    assert res.steps == 0
    assert res.frames == 0


# ---------------------------------------------------------------------------
# 5. Export / packaging, combined budgets (2M/4M hard, 100k/100k warn), upload
# ---------------------------------------------------------------------------


def test_combined_budget_hard_ceiling_and_sg2002_warning(caplog: pytest.LogCaptureFixture) -> None:
    # Each model alone is within 2M/4M (~1.05M params, ~1.05M MACs), combined > 2M params -> POLICY_TOO_LARGE.
    big_w = np.zeros((1024, 1024), dtype=np.float32)
    big_b = np.zeros(1024, dtype=np.float32)
    big_rmlp = encode_rmlp_bytes([RmlpLayer(1024, 1024, RmlpActivation.NONE, big_w, big_b)])
    with pytest.raises(RmlpExportError, match="POLICY_TOO_LARGE"):
        preflight_rmlp_pair_budget(big_rmlp, big_rmlp)

    # Combined ~131k params / ~131k MACs -> succeeds with SG2002 launch ceiling warning (> 100k/100k).
    med_w = np.zeros((256, 256), dtype=np.float32)
    med_b = np.zeros(256, dtype=np.float32)
    med_rmlp = encode_rmlp_bytes([RmlpLayer(256, 256, RmlpActivation.RELU, med_w, med_b)])
    with caplog.at_level("WARNING", logger="rebot_companion.rmlp_package"):
        b_bud, r_bud, warns = preflight_rmlp_pair_budget(med_rmlp, med_rmlp)
    assert b_bud.params + r_bud.params > 100_000
    assert len(warns) == 1 and "SG2002 launch ceiling" in warns[0]


def test_export_residual_pair_onnx_roundtrip_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pol_dir = tmp_path / "pkg"
    pol_dir.mkdir()
    w_base = np.eye(6, dtype=np.float32) * np.float32(0.5)
    b_base = np.array([0.05, -0.05, 0.02, -0.02, 0.01, -0.01], dtype=np.float32)
    base_onnx = build_linear_onnx_bytes("observation.state", "action", w_base, b_base)
    (pol_dir / "model.onnx").write_bytes(base_onnx)
    (pol_dir / "policy.json").write_text(
        json.dumps(
            {
                "format": "rebot-onnx-policy/v1",
                "name": "rt_residual",
                "robot": "so-arm101",
                "fps": 30,
                "action_dim": 6,
                "action_space": "joint_positions",
                "unit_mode": "rad",
                "joint_names": ["j1", "j2", "j3", "j4", "j5", "j6"],
                "model_file": "model.onnx",
                "inputs": {"state": {"name": "observation.state", "shape": [1, 6]}},
                "outputs": {"action": {"name": "action", "shape": [1, 6]}},
            }
        ),
        encoding="utf-8",
    )

    # Residual takes [obs_in (6), base_raw (6)] -> 12 -> 6
    w_res = np.zeros((12, 6), dtype=np.float32)
    w_res[:6, :] = np.eye(6, dtype=np.float32) * np.float32(0.2)
    w_res[6:, :] = np.eye(6, dtype=np.float32) * np.float32(0.1)
    b_res = np.full(6, 0.03, dtype=np.float32)
    res_onnx_path = tmp_path / "res_src.onnx"
    res_onnx_path.write_bytes(build_linear_onnx_bytes("res_in", "res_out", w_res, b_res))

    rc = scenes_main(
        [
            "export-rmlp",
            str(pol_dir),
            "--out",
            "base.rmlp",
            "--residual",
            str(res_onnx_path),
            "--residual-out",
            "residual.rmlp",
            "--scale",
            "0.5",
            "--max-residual",
            "0.08,0.08,0.08,0.08,0.08,0.08",
            "--input-includes-base-action",
            "--json",
        ]
    )
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["rmlp_file"] == "base.rmlp"
    assert out_json["residual_rmlp_file"] == "residual.rmlp"
    assert out_json["residual_input_dim"] == 12
    assert out_json["policy_sha256"] == compute_policy_digest(pol_dir)
    assert out_json["warnings"] == []

    # Load packaged residual bundle back with RmlpPolicy and check exact math
    pol = RmlpPolicy(pol_dir)
    assert pol.is_residual is True
    assert pol.policy_sha256 == out_json["policy_sha256"]
    x = np.array([0.2, -0.3, 0.4, -0.1, 0.5, -0.2], dtype=np.float32)
    got = pol.select({STATE_KEY: x}, 0, 0.0)
    assert got is not None
    base_expected = x @ w_base + b_base
    res_expected = np.concatenate([x, base_expected]) @ w_res + b_res
    expected = base_expected + np.clip(np.float32(0.5) * res_expected, -0.08, 0.08)
    assert np.allclose(got, expected, atol=1e-5)

    # Also test API forwarding via export_rmlp_for_policy_dir with pre-encoded .rmlp inputs
    pol_dir2 = tmp_path / "pkg_rmlp"
    pol_dir2.mkdir()
    (pol_dir2 / "base.rmlp").write_bytes((pol_dir / "base.rmlp").read_bytes())
    (pol_dir2 / "policy.json").write_text(json.dumps(_minimal_residual_manifest(residual=None)), encoding="utf-8")
    prov2 = export_rmlp_for_policy_dir(
        pol_dir2,
        out_name="base.rmlp",
        residual_path=pol_dir / "residual.rmlp",
        residual_out_name="res2.rmlp",
        scale=0.5,
        max_residual=0.08,
        input_includes_base_action=True,
        verify_ort=False,
    )
    assert prov2["residual_rmlp_file"] == "res2.rmlp"
    assert prov2["policy_sha256"] == compute_policy_digest(pol_dir2)


def test_sandbox_upload_residual_policy_and_validate_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixture = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    case = fixture["cases"][0]
    pol_dir = _write_golden_case(tmp_path, case)

    # rebot-scene validate should accept the residual RMLP bundle
    assert scenes_main(["validate", str(pol_dir), "--kind", "policy"]) == 0
    assert "OK [policy]" in capsys.readouterr().out

    from rebot._http import HttpResponse

    captured: dict[str, Any] = {}

    def _fake_transport(
        method: str, url: str, body: bytes | None, headers: dict[str, str], timeout: float
    ) -> HttpResponse:
        captured["method"] = method
        captured["url"] = url
        captured["body"] = json.loads(body.decode("utf-8")) if body else {}
        return HttpResponse(200, b'{"ok": true, "id": "residual_test"}', {"Content-Type": "application/json"})

    client = ArmdSandboxClient("http://127.0.0.1:8765", transport=_fake_transport)
    reply = client.upload_policy(pol_dir)
    assert reply["ok"] is True
    files = captured["body"]["files"]
    assert set(files) == {"policy.json", "base.rmlp", "residual.rmlp"}


# ---------------------------------------------------------------------------
# 6. SDK policy_stats.residual_enabled and error hints
# ---------------------------------------------------------------------------


def test_sdk_policy_stats_residual_enabled_and_hints() -> None:
    st_default = ActionStatus.from_dict({"id": 1, "kind": "policy", "state": "done", "policy_stats": {"steps": 10}})
    assert st_default.policy_stats is not None
    assert st_default.policy_stats["residual_enabled"] is False

    st_true = ActionStatus.from_dict(
        {"id": 2, "kind": "policy", "state": "done", "policy_stats": {"steps": 10, "residual_enabled": True}}
    )
    assert st_true.policy_stats is not None
    assert st_true.policy_stats["residual_enabled"] is True

    nf_hint = _hint("NON_FINITE", "base output NaN")
    assert nf_hint is not None and "non-finite" in nf_hint.lower()

    tl_hint = _hint("POLICY_TOO_LARGE", "exceeds MAX_PARAMS")
    assert tl_hint is not None and "budget" in tl_hint.lower()
