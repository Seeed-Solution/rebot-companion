"""Unit tests for shared s2r evaluation scoring, placements validation, and reporting."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_companion.release_gate import compute_policy_bundle_digest_bytes
from rebot_companion.s2r.eval_report import (
    DEFAULT_TARGET_XY_M,
    EVAL_REPORT_SCHEMA_VERSION,
    S2REvalError,
    build_eval_lite_report,
    build_eval_report,
    compute_policy_hash,
    compute_xy_error_mm,
    expand_trial_plan,
    load_placements,
    load_rubric_file,
    score_sim_trial,
    score_trial_evidence,
    summarize_trials,
    write_eval_report_atomic,
)


def _eval_lite_reference(
    synthetic_episodes: list[tuple[int, dict[str, Any], list[float]]],
) -> dict[str, Any]:
    """Exact reference logic copied from examples/scenes/module_assembly/eval_lite.py:167-197."""
    rows: list[dict[str, Any]] = []
    for seed, stages, mod_pos in synthetic_episodes:
        xy_err_mm = float(np.linalg.norm(np.asarray(mod_pos[:2], dtype=np.float64) - np.array([0.26, 0.07])) * 1000.0)
        rows.append(
            {
                "seed": seed,
                "grasped": bool(stages.get("module_grasped", False)),
                "mated": bool(stages.get("module_mated", False)),
                "latched": bool(stages.get("latch_closed", False)),
                "final_xy_err_mm": round(xy_err_mm, 1),
            }
        )
    n = len(rows)
    succ = [r for r in rows if r["latched"]]
    med_err = float(np.median([r["final_xy_err_mm"] for r in succ])) if succ else float("nan")
    return {
        "scene": "module_assembly",
        "num_seeds": n,
        "grasped_count": sum(r["grasped"] for r in rows),
        "mated_count": sum(r["mated"] for r in rows),
        "latched_count": len(succ),
        "grasp_rate": round(sum(r["grasped"] for r in rows) / max(1, n), 4),
        "mate_rate": round(sum(r["mated"] for r in rows) / max(1, n), 4),
        "latch_rate": round(len(succ) / max(1, n), 4),
        "success_median_xy_err_mm": round(med_err, 2),
        "per_seed": rows,
    }


def test_scoring_equivalence_with_eval_lite_semantics() -> None:
    """Shared eval_report scoring matches eval_lite.py:167 and :183 exactly on synthetic stage data."""
    synthetic = [
        (1000, {"module_grasped": True, "module_mated": True, "latch_closed": True}, [0.2612, 0.0718, 0.04]),
        (1001, {"module_grasped": True, "module_mated": True, "latch_closed": True}, [0.2570, 0.0740, 0.04]),
        (1002, {"module_grasped": True, "module_mated": True, "latch_closed": False}, [0.2750, 0.0820, 0.04]),
        (1003, {"module_grasped": True, "module_mated": False, "latch_closed": False}, [0.2400, 0.0200, 0.04]),
        (1004, {"module_grasped": False, "module_mated": False, "latch_closed": False}, [0.1900, -0.0500, 0.04]),
        (1005, {"module_grasped": True, "module_mated": True, "latch_closed": True}, [0.2603, 0.0704, 0.04]),
        (1006, {"module_grasped": True, "module_mated": True, "latch_closed": True}, [0.2645, 0.0665, 0.04]),
    ]
    ref = _eval_lite_reference(synthetic)

    sim_rows = [score_sim_trial(seed, stages, pos) for seed, stages, pos in synthetic]
    lite_report = build_eval_lite_report(sim_rows)
    agg = summarize_trials(sim_rows, planned=len(synthetic))

    for key in (
        "scene",
        "num_seeds",
        "grasped_count",
        "mated_count",
        "latched_count",
        "grasp_rate",
        "mate_rate",
        "latch_rate",
        "success_median_xy_err_mm",
    ):
        assert lite_report[key] == ref[key], f"mismatch on {key}: {lite_report[key]} != {ref[key]}"

    for got_row, ref_row in zip(sim_rows, ref["per_seed"]):
        for key in ("seed", "grasped", "mated", "latched", "final_xy_err_mm"):
            assert got_row[key] == ref_row[key]
        assert got_row["success"] == got_row["latched"]

    assert agg["summary"]["grasped_count"] == ref["grasped_count"]
    assert agg["summary"]["mated_count"] == ref["mated_count"]
    assert agg["summary"]["latched_count"] == ref["latched_count"]
    assert agg["summary"]["success_count"] == ref["latched_count"]
    assert agg["summary"]["grasp_rate"] == ref["grasp_rate"]
    assert agg["summary"]["mate_rate"] == ref["mate_rate"]
    assert agg["summary"]["latch_rate"] == ref["latch_rate"]
    assert agg["summary"]["success_rate"] == ref["latch_rate"]
    assert agg["summary"]["success_median_xy_err_mm"] == ref["success_median_xy_err_mm"]

    # Also verify equivalence when scored via real-arm operator evidence pipeline.
    real_trials = []
    for _seed, stages, pos in synthetic:
        err_mm = compute_xy_error_mm(pos, DEFAULT_TARGET_XY_M)
        scored = score_trial_evidence(
            stages={
                "grasp": bool(stages["module_grasped"]),
                "mate": bool(stages["module_mated"]),
                "latch": bool(stages["latch_closed"]),
            },
            final_xy_err_mm=err_mm,
            held_observation={"captured_while_held": True, "positions_rad": [0.0] * 7},
            default_source="operator",
        )
        assert scored["valid"] is True
        real_trials.append(scored)

    real_agg = summarize_trials(real_trials, planned=len(synthetic))
    for key in (
        "grasped_count",
        "mated_count",
        "latched_count",
        "grasp_rate",
        "mate_rate",
        "latch_rate",
        "success_median_xy_err_mm",
    ):
        assert real_agg["summary"][key] == ref[key]


def test_zero_latched_trials_yields_null_median_for_strict_json(tmp_path: Path) -> None:
    rows = [
        score_sim_trial(1, {"module_grasped": True, "module_mated": False, "latch_closed": False}, [0.22, 0.01]),
        score_sim_trial(2, {"module_grasped": False, "module_mated": False, "latch_closed": False}, [0.18, -0.04]),
    ]
    agg = summarize_trials(rows, planned=2)
    assert agg["summary"]["latched_count"] == 0
    assert agg["summary"]["latch_rate"] == 0.0
    assert agg["summary"]["success_median_xy_err_mm"] is None

    report = build_eval_report(
        scene="module_assembly",
        started_at_utc="2026-12-05T12:00:00Z",
        hashes={"placements_sha256": "a" * 64, "policy_sha256": "b" * 64},
        device={"follower": "mock"},
        limits={"fps": 20, "horizon_steps": 200},
        planned=2,
        trials=rows,
        completed=True,
    )
    out = write_eval_report_atomic(tmp_path / "report.json", report)
    parsed = json.loads(out.read_text(encoding="utf-8"))
    assert parsed["schema"] == EVAL_REPORT_SCHEMA_VERSION
    assert parsed["summary"]["success_median_xy_err_mm"] is None


def test_missing_evidence_invalidates_trial_and_excludes_from_evaluated_denominator() -> None:
    held_ok = {"captured_while_held": True, "positions_rad": [0.0] * 7}

    # Missing latch stage
    inv_stage = score_trial_evidence(
        stages={"grasp": True, "mate": True, "latch": None},
        final_xy_err_mm=2.5,
        held_observation=held_ok,
    )
    assert inv_stage["valid"] is False
    assert inv_stage["status"] == "invalid"
    assert inv_stage["missing_evidence"] == ["stage.latch"]
    assert inv_stage["latched"] is None
    assert inv_stage["success"] is None

    # Missing XY error
    inv_xy = score_trial_evidence(
        stages={"grasp": True, "mate": True, "latch": True},
        final_xy_err_mm=None,
        held_observation=held_ok,
    )
    assert inv_xy["valid"] is False
    assert inv_xy["missing_evidence"] == ["final_xy_err_mm"]

    # Negative / non-finite XY error
    inv_neg = score_trial_evidence(
        stages={"grasp": True, "mate": True, "latch": True},
        final_xy_err_mm=-1.0,
        held_observation=held_ok,
    )
    assert inv_neg["valid"] is False
    assert "final_xy_err_mm" in inv_neg["missing_evidence"]

    # Held observation missing or not captured while held
    inv_held = score_trial_evidence(
        stages={"grasp": True, "mate": True, "latch": True},
        final_xy_err_mm=3.2,
        held_observation={"captured_while_held": False, "positions_rad": [0.0] * 7},
    )
    assert inv_held["valid"] is False
    assert inv_held["missing_evidence"] == ["held_observation"]

    # Valid operator-scored trial stores source == "operator"
    valid = score_trial_evidence(
        stages={"grasp": True, "mate": True, "latch": True},
        final_xy_err_mm=4.26,
        held_observation=held_ok,
        default_source="operator",
    )
    assert valid["valid"] is True
    assert valid["status"] == "evaluated"
    assert valid["final_xy_err_mm"] == 4.3
    for st in ("grasp", "mate", "latch"):
        assert valid["evidence"]["stages"][st]["source"] == "operator"
    assert valid["evidence"]["final_xy_err_mm"]["source"] == "operator"

    aborted = {"status": "aborted", "valid": False, "abort_reason": "fault"}
    agg = summarize_trials([valid, inv_stage, aborted], planned=4)
    assert agg["denominators"] == {
        "planned": 4,
        "attempted": 3,
        "evaluated": 1,
        "early_stop": 0,
        "invalid": 1,
        "aborted": 1,
    }
    assert agg["summary"]["latch_rate"] == 1.0
    assert agg["summary"]["planned_latch_rate"] == 0.25
    assert agg["summary"]["success_median_xy_err_mm"] == 4.3


def test_load_placements_valid_and_expands_repeats(tmp_path: Path) -> None:
    payload = {
        "schema": 1,
        "scene": "module_assembly",
        "scan_pose": "scan",
        "target_xy_m": [0.26, 0.07],
        "fixtures": [
            {
                "id": "slot_a",
                "index": 0,
                "label": "nominal",
                "start_pose_base": {"xyz_m": [0.24, -0.08, 0.02], "yaw_rad": 0.1},
                "repeats": 2,
            },
            {
                "id": "slot_b",
                "index": 1,
                "start_pose_base": {"xyz_m": [0.25, -0.06, 0.02], "rpy_rad": [0.0, 0.0, -0.2]},
            },
        ],
    }
    p = tmp_path / "placements.json"
    raw = json.dumps(payload, indent=2).encode("utf-8")
    p.write_bytes(raw)

    cfg = load_placements(p)
    assert cfg.schema == 1
    assert cfg.scan_pose == "scan"
    assert cfg.sha256 == hashlib.sha256(raw).hexdigest()
    assert len(cfg.fixtures) == 2

    plan = expand_trial_plan(cfg)
    assert len(plan) == 3
    assert [(t.trial_index, t.fixture.id, t.repeat_index, t.repeat_total) for t in plan] == [
        (0, "slot_a", 0, 2),
        (1, "slot_a", 1, 2),
        (2, "slot_b", 0, 1),
    ]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("", "empty"),
        ("{not-json", "invalid JSON"),
        ("[]", "JSON object"),
        (json.dumps({"scan_pose": "scan", "fixtures": []}), "schema must be 1"),
        (json.dumps({"schema": 2, "scan_pose": "scan", "fixtures": []}), "schema must be 1"),
        (json.dumps({"schema": True, "scan_pose": "scan", "fixtures": []}), "schema must be 1"),
        (json.dumps({"schema": 1, "scan_pose": "", "fixtures": []}), "scan_pose"),
        (json.dumps({"schema": 1, "scan_pose": "scan", "fixtures": []}), "non-empty list"),
        (
            json.dumps(
                {
                    "schema": 1,
                    "scan_pose": "scan",
                    "fixtures": [
                        {"id": "dup", "index": 0, "start_pose_base": {"xyz_m": [0.2, 0.0, 0.0]}},
                        {"id": "dup", "index": 1, "start_pose_base": {"xyz_m": [0.2, 0.0, 0.0]}},
                    ],
                }
            ),
            "duplicate fixture id",
        ),
        (
            json.dumps(
                {
                    "schema": 1,
                    "scan_pose": "scan",
                    "fixtures": [
                        {"id": "a", "index": 0, "start_pose_base": {"xyz_m": [0.2, 0.0, 0.0]}},
                        {"id": "b", "index": 0, "start_pose_base": {"xyz_m": [0.2, 0.0, 0.0]}},
                    ],
                }
            ),
            "duplicate fixture index",
        ),
        (
            json.dumps(
                {
                    "schema": 1,
                    "scan_pose": "scan",
                    "fixtures": [{"id": "a", "index": -1, "start_pose_base": {"xyz_m": [0.2, 0.0, 0.0]}}],
                }
            ),
            "index must be >= 0",
        ),
        (
            json.dumps(
                {
                    "schema": 1,
                    "scan_pose": "scan",
                    "fixtures": [{"id": "a", "index": 0, "start_pose_base": {"xyz_m": [0.2, 0.0]}}],
                }
            ),
            "list of 3 finite numbers",
        ),
        (
            json.dumps(
                {
                    "schema": 1,
                    "scan_pose": "scan",
                    "fixtures": [
                        {
                            "id": "a",
                            "index": 0,
                            "start_pose_base": {"xyz_m": [0.2, 0.0, 0.0], "yaw_rad": 0.0, "rpy_rad": [0, 0, 0]},
                        }
                    ],
                }
            ),
            "either yaw_rad or rpy_rad",
        ),
        (
            json.dumps(
                {
                    "schema": 1,
                    "scan_pose": "scan",
                    "fixtures": [{"id": "a", "index": 0, "start_pose_base": {"xyz_m": [0.2, 0.0, 0.0]}, "repeats": 0}],
                }
            ),
            "repeats must be >= 1",
        ),
    ],
)
def test_invalid_placements_file_refused(tmp_path: Path, content: str, match: str) -> None:
    p = tmp_path / "bad_placements.json"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(S2REvalError, match=match):
        load_placements(p)


def test_missing_placements_file_refused(tmp_path: Path) -> None:
    with pytest.raises(S2REvalError, match="not found"):
        load_placements(tmp_path / "does_not_exist.json")


def test_policy_hash_for_bundle_and_spec(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest_bytes = json.dumps({"model_file": "model.rmlp", "fps": 20}).encode("utf-8")
    model_bytes = b"RMLP-synthetic-weights-v1"
    (bundle / "policy.json").write_bytes(manifest_bytes)
    (bundle / "model.rmlp").write_bytes(model_bytes)

    digest, kind = compute_policy_hash(str(bundle))
    assert kind == "bundle"
    assert digest == compute_policy_bundle_digest_bytes(manifest_bytes, model_bytes, "model.rmlp")

    spec_digest, spec_kind = compute_policy_hash("sine:0:0.05:2.0")
    assert spec_kind == "spec"
    assert len(spec_digest) == 64


def test_atomic_write_rejects_nan_and_leaves_no_temp_files(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    with pytest.raises(ValueError):
        write_eval_report_atomic(out, {"bad": math.nan})
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_load_rubric_file_formats_and_errors(tmp_path: Path) -> None:
    sha_a = "a" * 64
    f1 = tmp_path / "rubric_list.json"
    f1.write_text(
        json.dumps(
            [
                {
                    "trial_id": "f0#r0",
                    "evidence_sha256": sha_a,
                    "grasp": True,
                    "mate": False,
                    "latch": False,
                    "final_xy_err_mm": 12.0,
                }
            ]
        )
    )
    assert len(load_rubric_file(f1)) == 1

    f2 = tmp_path / "rubric_obj.json"
    f2.write_text(
        json.dumps(
            {
                "trials": [
                    {
                        "trial_id": "f0#r0",
                        "evidence_sha256": sha_a,
                        "stages": {"grasp": True, "mate": True, "latch": True},
                        "final_xy_err_mm": 2.1,
                    }
                ]
            }
        )
    )
    assert len(load_rubric_file(f2)) == 1

    unbound = tmp_path / "rubric_unbound.json"
    unbound.write_text(json.dumps([{"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 1.0}]))
    with pytest.raises(S2REvalError, match="trial_id"):
        load_rubric_file(unbound)

    missing_sha = tmp_path / "rubric_no_sha.json"
    missing_sha.write_text(json.dumps([{"trial_id": "f0#r0", "grasp": True}]))
    with pytest.raises(S2REvalError, match="evidence_sha256"):
        load_rubric_file(missing_sha)

    bad = tmp_path / "rubric_bad.json"
    bad.write_text(json.dumps({"wrong": 123}))
    with pytest.raises(S2REvalError, match="JSON list"):
        load_rubric_file(bad)
