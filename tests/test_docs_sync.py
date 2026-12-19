"""Executable docs-to-code sync contract tests for AGENTS.md, docs/agent_reference.md, and sandbox docs.

Pure stdlib + ``rebot`` + ``pytest`` so it runs in both the main CI matrix (3.10-3.13) and ``stdlib-core`` (3.8).
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from rebot import errors as rebot_errors

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTS_MD = REPO_ROOT / "AGENTS.md"
AGENT_REFERENCE_MD = REPO_ROOT / "docs" / "agent_reference.md"
SANDBOX_WORKFLOW_MD = REPO_ROOT / "docs" / "agent_sandbox_workflow.md"

# Generic base/sentinel codes on abstract/wrapper classes in rebot/errors.py (never real specific codes).
_GENERIC_BASE_CODES = frozenset({"ERROR", "LEASE"})

# Local SDK codes emitted in rebot/ modules outside rebot/errors.py, paired with their source file.
_SDK_MODULE_ERROR_CODES: dict[str, str] = {
    "INSECURE_TRANSPORT": "rebot/_auth.py",
    "TARGET_NOT_FOUND": "rebot/grasp_search.py",
    "TARGET_AMBIGUOUS": "rebot/grasp_search.py",
    "SEARCH_REQUIRED": "rebot/grasp_search.py",
}

# Concrete local SDK error classes intentionally omitted from the beginner-facing Errors table in
# docs/agent_reference.md (low-level servo/unload/polling/preemption details). Any *new* concrete
# RebotError subclass added to rebot/errors.py must either be documented in docs/agent_reference.md
# or explicitly justified here.
INTENTIONALLY_UNDOCUMENTED_LOCAL_CODES = frozenset(
    {
        "OBSERVATION_UNAVAILABLE",
        "PREEMPT_COOLDOWN",
        "SERVO_JUMP",
        "UNLOAD_FAILED",
    }
)

# Error codes emitted remotely by rebot-armd over HTTP/WS (distinct from local SDK-defined codes).
# Notably includes CALIBRATION_OBSTRUCTED (armd src/gripper_calib.rs), FEEDBACK_SLOW (armd
# src/measure_multiview/timing.rs), and MOTOR_TIMEOUT_UNSET (armd src/api/rest.rs).
REMOTE_ARMD_ERROR_CODES = frozenset(
    {
        # Grasp, motion & IK
        "BUDGET_EXHAUSTED",
        "DROPPED",
        "GRASP_TIMEOUT",
        "GRIPPER_TIMEOUT",
        "IK_BRANCH_FLIP",
        "IK_UNREACHABLE",
        "INSUFFICIENT_EVIDENCE",
        "LIFT_TORQUE",
        "MOTION_BUSY",
        "NOT_ARMED",
        "NOT_HOLDING",
        "PLACE_TIMEOUT",
        "POSE_NOT_FOUND",
        "TARGET_DISPLACED",
        "TARGET_LOST",
        "TASK_UNSUPPORTED",
        "TRACKING_STALL",
        "WORKSPACE_VIOLATION",
        # Camera generation & calibration
        "CALIBRATION_CHANGED",
        "CALIBRATION_OBSTRUCTED",  # armd gripper_calibrate (src/gripper_calib.rs)
        "CALIBRATION_ORIENTATION_MISMATCH",
        "CAMERA_GENERATION_CHANGED",
        "CAMERA_GENERATION_REQUIRED",
        # Safety, faults, collision & RT executor
        "BUS_LOSS",
        "CAN_TX_STALLED",
        "COLLISION",
        "COLLISION_HOLD",
        "CONTROL_DEADLINE",
        "ENABLE_FAILED",
        "ESTOP_ACTIVE",
        "EXECUTOR_UNSUPPORTED",
        "FOLLOWING_ERROR",
        "HANDOVER_UNSETTLED",
        "J7_FEEDBACK_STALE",
        "JOINT_LIMIT",
        "MOTOR_TIMEOUT_UNSET",  # armd enable guard (src/api/rest.rs)
        "PLAN_STALE",
        "THERMAL_TRIP",
        "TORQUE_LIMIT",
        "TORQUE_OFF_WOULD_DROP",
        "WATCHDOG_TIMEOUT",
        # Operator auth, config, sequences & recorder
        "CONFIG_BUSY",
        "DATASET_NOT_FOUND",
        "DATA_STALE",
        "IMPORT_INVALID",
        "INVALID_PIN",
        "IN_USE",
        "POLICY_REVISION_MISMATCH",
        "RATE_LIMITED",
        "RECORDER_BUSY",
        "RECORDER_NOT_OWNER",
        "SEQUENCE_CONFLICT",
        "SEQUENCE_NOT_FOUND",
        "SEQUENCE_REF_MISSING",
        # Measurement & onboard policy
        "ARM_MOVING",
        "FEEDBACK_SLOW",  # armd measure_multiview settle check (src/measure_multiview/timing.rs)
        "MARKERS_UNAVAILABLE",
        "MOVED",
        "NOT_SETTLED",
        "OUT_OF_FRAME",
        "POLICY_TOO_SLOW",
        "STALE_TELEMETRY",
        "TOO_FEW_POINTS",
    }
)

_CANONICAL_CHUNKING_SYMBOLS: dict[str, tuple[str, ...]] = {
    "rebot_companion/onnx_manifest.py": (
        "MAX_CHUNK_SIZE",
        "MAX_POLICY_OUTPUT_DIM",
        "MAX_TEMPORAL_ENSEMBLE_K",
        "MAX_OPEN_LOOP_HORIZON_MS",
        "validate_chunking_spec",
        "validate_chunking_horizon",
    ),
    "rebot_companion/onnx_policy.py": (
        "MAX_CHUNK_SIZE",
        "MAX_POLICY_OUTPUT_DIM",
        "MAX_TEMPORAL_ENSEMBLE_K",
        "MAX_OPEN_LOOP_HORIZON_MS",
    ),
    "rebot_companion/policy_runner.py": (
        "MIN_POLICY_INPUT_AGE_MS",
        "MAX_POLICY_INPUT_AGE_MS",
        "max_policy_input_age_ms",
        "max_cached_chunk_source_age_ms",
    ),
}

# Hard-coded chunking/freshness numeric literals that must live only in Python source, not duplicated in docs.
_FORBIDDEN_DUPLICATE_BOUNDS = (
    "1..=128",
    "chunk_size * action_dim <= 1024",
    "<= 1000 ms",
    "0.0..=100.0",
    "clamp(round(2000/fps), 50, 200)",
)


def collect_local_sdk_error_codes() -> set[str]:
    """Collect concrete error codes defined in ``rebot/errors.py`` and SDK-originated modules."""
    codes: set[str] = set()
    for _, obj in inspect.getmembers(rebot_errors, inspect.isclass):
        if not issubclass(obj, rebot_errors.RebotError):
            continue
        code = getattr(obj, "code", None)
        if isinstance(code, str) and code not in _GENERIC_BASE_CODES:
            codes.add(code)

    # LeaseError maps armd lease reasons to specific error codes in __init__.
    for reason in ("controller_busy", "preemption_cooldown", "operator_required", "not_held", "lost"):
        codes.add(rebot_errors.LeaseError("lease error", reason=reason).code)

    # ArmFaultError defaults to ESTOP when e_stopped=True and no fault code is attached.
    estop_obs = SimpleNamespace(e_stopped=True, fault=None, safety_state="EStop", fault_reason=None)
    codes.add(rebot_errors.ArmFaultError(estop_obs).code)

    # SDK-originated codes emitted outside rebot/errors.py.
    for code, rel_path in _SDK_MODULE_ERROR_CODES.items():
        source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert f'"{code}"' in source or f"'{code}'" in source, f"{code} no longer found in {rel_path}"
        codes.add(code)

    return codes


def parse_documented_error_codes(markdown: str) -> set[str]:
    """Extract upper-case error codes from the ``## Errors`` Markdown table."""
    match = re.search(r"^## Errors\s*\n(.*?)(?=^## |\Z)", markdown, flags=re.MULTILINE | re.DOTALL)
    if not match:
        raise ValueError("Missing '## Errors' section")
    codes: set[str] = set()
    for line in match.group(1).splitlines():
        if not line.startswith("| `"):
            continue
        first_col = line.split("|")[1]
        # Strip parenthetical qualifiers such as (`measure`), (`GuardTimeout`), (fault, `ArmFaultError`).
        cleaned = re.sub(r"\([^)]*\)", "", first_col)
        for token in re.findall(r"`([A-Za-z0-9_]+)`", cleaned):
            codes.add(token)
    return codes


def github_heading_slugs(markdown: str) -> set[str]:
    """Compute GitHub-style heading anchors for all ATX headings outside fenced code blocks."""
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if not m:
            continue
        heading = re.sub(r"`", "", m.group(1)).strip().lower()
        # Keep alphanumerics, spaces, and hyphens; drop other punctuation.
        heading = re.sub(r"[^a-z0-9 -]", "", heading)
        base = heading.replace(" ", "-")
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        slugs.add(base if idx == 0 else f"{base}-{idx}")
    return slugs


def find_broken_markdown_links(doc_path: Path, markdown: str) -> list[str]:
    """Return descriptions of broken relative file links or missing heading anchors in ``markdown``."""
    broken: list[str] = []
    in_fence = False
    link_re = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)")
    for lineno, line in enumerate(markdown.splitlines(), start=1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for target in link_re.findall(line):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            path_part, _, anchor = target.partition("#")
            resolved = doc_path if not path_part else (doc_path.parent / path_part).resolve()
            if not resolved.exists():
                broken.append(f"{doc_path.name}:{lineno}: missing link target '{target}'")
                continue
            if anchor:
                slugs = github_heading_slugs(resolved.read_text(encoding="utf-8"))
                if anchor not in slugs:
                    broken.append(
                        f"{doc_path.name}:{lineno}: missing anchor '#{anchor}' in {resolved.relative_to(REPO_ROOT)}"
                    )
    return broken


def _defined_or_imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
    return names


def test_agent_docs_exist_and_agents_md_is_concise():
    assert AGENTS_MD.is_file(), "AGENTS.md must exist"
    assert AGENT_REFERENCE_MD.is_file(), "docs/agent_reference.md must exist and be tracked"
    lines = AGENTS_MD.read_text(encoding="utf-8").splitlines()
    assert 60 <= len(lines) <= 100, f"AGENTS.md should stay concise (~70-90 lines), got {len(lines)}"


def test_agent_markdown_links_and_anchors_resolve():
    for doc in (AGENTS_MD, AGENT_REFERENCE_MD):
        broken = find_broken_markdown_links(doc, doc.read_text(encoding="utf-8"))
        assert broken == [], f"Broken links in {doc.relative_to(REPO_ROOT)}: {broken}"


def test_error_codes_local_vs_remote_sync_with_agent_reference():
    local_codes = collect_local_sdk_error_codes()
    doc_codes = parse_documented_error_codes(AGENT_REFERENCE_MD.read_text(encoding="utf-8"))

    # Local SDK codes and remote armd-only codes must be explicitly separated with zero overlap.
    overlap = local_codes & REMOTE_ARMD_ERROR_CODES
    assert not overlap, f"Codes classified as both local SDK and remote armd: {sorted(overlap)}"

    # Every exclusion must still correspond to a real local SDK error code.
    stale_exclusions = INTENTIONALLY_UNDOCUMENTED_LOCAL_CODES - local_codes
    assert not stale_exclusions, f"Stale entries in INTENTIONALLY_UNDOCUMENTED_LOCAL_CODES: {sorted(stale_exclusions)}"

    # Verify the three audited armd remote codes are explicitly accounted for as remote armd codes.
    for remote_code in ("CALIBRATION_OBSTRUCTED", "FEEDBACK_SLOW", "MOTOR_TIMEOUT_UNSET"):
        assert remote_code in REMOTE_ARMD_ERROR_CODES
        assert remote_code not in local_codes
        assert remote_code in doc_codes

    expected_doc_codes = (local_codes - INTENTIONALLY_UNDOCUMENTED_LOCAL_CODES) | REMOTE_ARMD_ERROR_CODES
    missing_from_doc = expected_doc_codes - doc_codes
    unknown_in_doc = doc_codes - expected_doc_codes
    assert not missing_from_doc, f"Error codes missing from docs/agent_reference.md: {sorted(missing_from_doc)}"
    assert not unknown_in_doc, (
        f"Unclassified/drifted error codes in docs/agent_reference.md (add to rebot/errors.py or "
        f"REMOTE_ARMD_ERROR_CODES): {sorted(unknown_in_doc)}"
    )


def test_chunking_bounds_use_single_source_of_truth_pointers():
    # 1. Verify every canonical symbol referenced by the docs actually exists in Python source.
    for rel_path, symbols in _CANONICAL_CHUNKING_SYMBOLS.items():
        defined = _defined_or_imported_names(REPO_ROOT / rel_path)
        missing = [sym for sym in symbols if sym not in defined]
        assert not missing, f"Canonical symbols missing from {rel_path}: {missing}"

    # 2. Verify both docs point to the canonical symbols instead of duplicating numeric limits.
    for doc in (AGENT_REFERENCE_MD, SANDBOX_WORKFLOW_MD):
        text = doc.read_text(encoding="utf-8")
        for sym in (
            "MAX_CHUNK_SIZE",
            "MAX_POLICY_OUTPUT_DIM",
            "MAX_TEMPORAL_ENSEMBLE_K",
            "MAX_OPEN_LOOP_HORIZON_MS",
            "max_policy_input_age_ms",
        ):
            assert sym in text, f"{doc.relative_to(REPO_ROOT)} must reference canonical symbol {sym}"
        for literal in _FORBIDDEN_DUPLICATE_BOUNDS:
            assert literal not in text, (
                f"{doc.relative_to(REPO_ROOT)} duplicates hard-coded chunking bound {literal!r}; "
                "point to onnx_manifest.py / policy_runner.py symbols instead"
            )


def test_docs_sync_validators_reject_drift_and_broken_links():
    # Negative test: unknown code in Errors table is detected.
    fake_doc = "## Errors\n\n| Code | Meaning | What to do |\n|---|---|---|\n| `MADE_UP_CODE` | nope | stop |\n"
    parsed = parse_documented_error_codes(fake_doc)
    assert parsed == {"MADE_UP_CODE"}
    assert "MADE_UP_CODE" not in (collect_local_sdk_error_codes() | REMOTE_ARMD_ERROR_CODES)

    # Negative test: missing section raises ValueError.
    with pytest.raises(ValueError, match="Missing '## Errors'"):
        parse_documented_error_codes("# No errors section\n")

    # Negative test: broken file link and broken anchor are caught.
    bad_links = find_broken_markdown_links(
        AGENTS_MD,
        "See [missing](docs/does_not_exist.md) and [bad anchor](docs/agent_reference.md#no-such-heading).\n",
    )
    assert len(bad_links) == 2
    assert any("missing link target" in item for item in bad_links)
    assert any("missing anchor '#no-such-heading'" in item for item in bad_links)
