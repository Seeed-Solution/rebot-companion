"""Tests for Phase 2 unified tool pack config, canonical digest, schema, FK, and MCP cache/fallback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from rebot.client import ActiveTool, ObservationSchema
from rebot_companion import kinematics
from rebot_companion.scenes import (
    ToolManifest,
    list_builtin_packs,
    resolve_builtin_path,
    resolve_effective_tcp_offset,
    validate_tool_dir,
)
from rebot_companion.scenes.bundle_export import compose_mjcf_fallback, compose_mjcf_via_wasm, export_static_bundle
from rebot_companion.tool_digest import (
    _to_micro,
    canonical_tool_config_json,
    compute_tool_config_digest,
    normalize_robot_id,
    resolve_tool_config_via_armd,
    validate_armd_overlay,
    validate_jaw_opening_points,
)


def _b601dm_baseline_gripper_policy() -> dict:
    return {
        "closed_rad": 0.0,
        "open_rad": -5.7,
        "holding_gap_rad": 0.30,
        "holding_load_fraction": None,
        "holding_mode": "torque_and_gap",
        "holding_torque_nm": 0.0667,
        "contact_torque_nm": 0.6,
        "squeeze_rad": 0.15,
        "settle_ms": 300,
        "max_close_torque_nm": 1.0,
        "max_lead_rad": 0.35,
        "stream_contact_speed_rad_s": 0.3,
    }


def _b601dm_joint_map() -> list[dict]:
    return [{"sign": 1.0, "offset_rad": o} for o in kinematics.B601DM_MODEL_OFFSETS_RAD]


def test_canonical_tool_config_digest_exact_bytes_and_sha256(monkeypatch: pytest.MonkeyPatch):
    finray_dir = resolve_builtin_path("tool", "soft_finray_gripper")
    assert finray_dir is not None
    finray_raw = json.loads((finray_dir / "tool.json").read_text(encoding="utf-8"))

    # Match canonical_tool_spec.md §1 exact JSON byte string with immutable b601dm baseline
    # (incl. holding_load_fraction_um, holding_mode & max_lead_urad)
    finray_json = canonical_tool_config_json(finray_raw, "b601dm")
    expected_finray_json = (
        '{"contact_opening_um":3600,'
        '"dynamics":{"com_moment_delta_unm":18000,"mass_delta_mg":35000},'
        '"edge_to_low_um":null,'
        '"extra_points_um":['
        "[0,-82000,-22000],[0,-82000,22000],[0,82000,-22000],[0,82000,22000],"
        "[32000,-82000,-22000],[32000,-82000,22000],[32000,0,-22000],[32000,0,22000],"
        "[32000,82000,-22000],[32000,82000,22000]"
        "],"
        '"grasp_height_um":15000,'
        '"gripper_policy":{"closed_urad":0,"contact_torque_unm":600000,"holding_gap_urad":300000,'
        '"holding_load_fraction_um":null,"holding_mode":"torque_and_gap","holding_torque_unm":66700,'
        '"jaw_opening_nominal":[[-5700000,88600],[0,3600]],'
        '"max_close_torque_unm":1000000,"max_lead_urad":350000,"open_urad":-5700000,"settle_ms":300,"squeeze_urad":150000,'
        '"stream_contact_speed_urad_s":300000},'
        '"kind":"gripper",'
        '"max_grasp_width_um":75000,'
        '"physical_contact_um":[28800,0,0],'
        '"robot_id":"b601dm",'
        '"tcp_offset_um":[28800,0,0],'
        '"tool_id":"soft_finray_gripper",'
        '"v":1}'
    )
    assert finray_json == expected_finray_json

    finray_digest = compute_tool_config_digest(finray_raw, "b601dm")
    expected_finray_digest = "v1:377d453f74a2016a65bd15dfd2a471fc3c6afe9d3cf9c8f0c494fea024d14360"
    assert finray_digest == expected_finray_digest
    assert finray_digest == f"v1:{hashlib.sha256(expected_finray_json.encode('utf-8')).hexdigest()}"
    # Robot aliases normalize identically and explicit baseline matches omitted baseline
    for alias in ("rebot_b601dm", "rebot-b601dm", "rebot_dm", "rebot-dm"):
        assert normalize_robot_id(alias) == "b601dm"
        assert compute_tool_config_digest(finray_raw, alias) == finray_digest
    for unsupported_alias in ("b601_dm", "rebot_b601_dm"):
        with pytest.raises(ValueError, match="unknown robot profile"):
            compute_tool_config_digest(finray_raw, unsupported_alias)
    assert (
        compute_tool_config_digest(
            finray_raw,
            "rebot-b601dm",
            resolved_gripper_policy=_b601dm_baseline_gripper_policy(),
        )
        == finray_digest
    )

    # Stock default tool fills immutable b601dm baseline (including edge_to_low_m=0.0023, grasp_height_m=0.015)
    stock_manifest = {"id": "default", "kind": "gripper"}
    default_json = canonical_tool_config_json(stock_manifest, "b601dm")
    expected_default_json = (
        '{"contact_opening_um":0,'
        '"dynamics":null,'
        '"edge_to_low_um":2300,'
        '"extra_points_um":[],'
        '"grasp_height_um":15000,'
        '"gripper_policy":{"closed_urad":0,"contact_torque_unm":600000,"holding_gap_urad":300000,'
        '"holding_load_fraction_um":null,"holding_mode":"torque_and_gap","holding_torque_unm":66700,'
        '"jaw_opening_nominal":null,'
        '"max_close_torque_unm":1000000,"max_lead_urad":350000,"open_urad":-5700000,"settle_ms":300,"squeeze_urad":150000,'
        '"stream_contact_speed_urad_s":300000},'
        '"kind":"gripper",'
        '"max_grasp_width_um":75000,'
        '"physical_contact_um":[0,0,0],'
        '"robot_id":"b601dm",'
        '"tcp_offset_um":[0,0,0],'
        '"tool_id":"default",'
        '"v":1}'
    )
    assert default_json == expected_default_json
    default_digest = compute_tool_config_digest(stock_manifest, "b601dm")
    expected_default_digest = "v1:4d9ba4f81085d7ee9cbf2b17ce608f0b6b420d6014789ae22cd109163dac993d"
    assert default_digest == expected_default_digest
    assert default_digest == f"v1:{hashlib.sha256(expected_default_json.encode('utf-8')).hexdigest()}"
    assert (
        compute_tool_config_digest(
            stock_manifest,
            "rebot_b601dm",
            resolved_gripper_policy=_b601dm_baseline_gripper_policy(),
        )
        == default_digest
    )

    # Stock default tool fills immutable so101 baseline (from profiles/so_arm101.json, holding_load_fraction=0.18)
    so101_json = canonical_tool_config_json(stock_manifest, "so101")
    expected_so101_json = (
        '{"contact_opening_um":0,'
        '"dynamics":null,'
        '"edge_to_low_um":null,'
        '"extra_points_um":[],'
        '"grasp_height_um":15000,'
        '"gripper_policy":{"closed_urad":0,"contact_torque_unm":null,"holding_gap_urad":80000,'
        '"holding_load_fraction_um":180000,"holding_mode":"load_and_gap","holding_torque_unm":0,'
        '"jaw_opening_nominal":[[0,0],[1500000,65000]],'
        '"max_close_torque_unm":null,"max_lead_urad":null,"open_urad":1500000,"settle_ms":300,"squeeze_urad":50000,'
        '"stream_contact_speed_urad_s":null},'
        '"kind":"gripper",'
        '"max_grasp_width_um":65000,'
        '"physical_contact_um":[0,0,0],'
        '"robot_id":"so101",'
        '"tcp_offset_um":[0,0,0],'
        '"tool_id":"default",'
        '"v":1}'
    )
    assert so101_json == expected_so101_json
    so101_digest = compute_tool_config_digest(stock_manifest, "so101")
    expected_so101_digest = "v1:4a99263dd305f5bf7e7f0f6a96dc2802b6be9b4255e26b88fcbd53f3112c0ef0"
    assert so101_digest == expected_so101_digest
    assert so101_digest == f"v1:{hashlib.sha256(expected_so101_json.encode('utf-8')).hexdigest()}"
    assert compute_tool_config_digest(stock_manifest, "so_arm101") == so101_digest
    assert compute_tool_config_digest(stock_manifest, "so-arm101") == so101_digest

    # Stock default tool fills immutable so100 baseline (from profiles/so_arm100.json, holding_load_fraction=0.18)
    so100_json = canonical_tool_config_json(stock_manifest, "so100")
    expected_so100_json = (
        '{"contact_opening_um":0,'
        '"dynamics":null,'
        '"edge_to_low_um":null,'
        '"extra_points_um":[],'
        '"grasp_height_um":15000,'
        '"gripper_policy":{"closed_urad":0,"contact_torque_unm":null,"holding_gap_urad":80000,'
        '"holding_load_fraction_um":180000,"holding_mode":"load_and_gap","holding_torque_unm":0,'
        '"jaw_opening_nominal":[[0,0],[1500000,65000]],'
        '"max_close_torque_unm":null,"max_lead_urad":null,"open_urad":1500000,"settle_ms":300,"squeeze_urad":50000,'
        '"stream_contact_speed_urad_s":null},'
        '"kind":"gripper",'
        '"max_grasp_width_um":65000,'
        '"physical_contact_um":[0,0,0],'
        '"robot_id":"so100",'
        '"tcp_offset_um":[0,0,0],'
        '"tool_id":"default",'
        '"v":1}'
    )
    assert so100_json == expected_so100_json
    so100_digest = compute_tool_config_digest(stock_manifest, "so100")
    expected_so100_digest = "v1:a6d6472780495b49ed7b4284271d71afe15d9379804c758565dee1fc24a78f7f"
    assert so100_digest == expected_so100_digest
    assert so100_digest == f"v1:{hashlib.sha256(expected_so100_json.encode('utf-8')).hexdigest()}"
    assert compute_tool_config_digest(stock_manifest, "so_arm100") == so100_digest
    assert compute_tool_config_digest(stock_manifest, "so-arm100") == so100_digest

    # M10: non-stock SO-101 gripper pack inheriting SO-101 baseline gripper_policy & grasp defaults
    so101_inherited_manifest = {
        "id": "so101_inherited_gripper",
        "kind": "gripper",
        "robots": ["so101"],
        "tcp_offset": [0.02, 0.0, 0.0],
        "armd": {
            "gripper_policy": {
                "jaw_opening_nominal": [[0.0, 0.0], [1.5, 0.070]],
            },
        },
    }
    so101_inh_json = canonical_tool_config_json(so101_inherited_manifest, "so101")
    expected_so101_inh_json = (
        '{"contact_opening_um":null,'
        '"dynamics":null,'
        '"edge_to_low_um":null,'
        '"extra_points_um":[],'
        '"grasp_height_um":15000,'
        '"gripper_policy":{"closed_urad":0,"contact_torque_unm":null,"holding_gap_urad":80000,'
        '"holding_load_fraction_um":180000,"holding_mode":"load_and_gap","holding_torque_unm":0,'
        '"jaw_opening_nominal":[[0,0],[1500000,70000]],'
        '"max_close_torque_unm":null,"max_lead_urad":null,"open_urad":1500000,"settle_ms":300,"squeeze_urad":50000,'
        '"stream_contact_speed_urad_s":null},'
        '"kind":"gripper",'
        '"max_grasp_width_um":65000,'
        '"physical_contact_um":null,'
        '"robot_id":"so101",'
        '"tcp_offset_um":[20000,0,0],'
        '"tool_id":"so101_inherited_gripper",'
        '"v":1}'
    )
    assert so101_inh_json == expected_so101_inh_json
    so101_inh_digest = compute_tool_config_digest(so101_inherited_manifest, "so101")
    expected_so101_inh_digest = "v1:c756a002814cbf60a16067c3c9e169e5e59249e9637338fbaac85f1e384d957d"
    assert so101_inh_digest == expected_so101_inh_digest
    assert so101_inh_digest == f"v1:{hashlib.sha256(expected_so101_inh_json.encode('utf-8')).hexdigest()}"
    assert compute_tool_config_digest(ToolManifest.from_dict(so101_inherited_manifest), "so-arm101") == so101_inh_digest

    # M10: b601rs has no gripper policy or grasp setup (gripper_policy: null)
    b601rs_json = canonical_tool_config_json(stock_manifest, "b601rs")
    expected_b601rs_json = (
        '{"contact_opening_um":0,'
        '"dynamics":null,'
        '"edge_to_low_um":null,'
        '"extra_points_um":[],'
        '"grasp_height_um":null,'
        '"gripper_policy":null,'
        '"kind":"gripper",'
        '"max_grasp_width_um":null,'
        '"physical_contact_um":[0,0,0],'
        '"robot_id":"b601rs",'
        '"tcp_offset_um":[0,0,0],'
        '"tool_id":"default",'
        '"v":1}'
    )
    assert b601rs_json == expected_b601rs_json
    b601rs_digest = compute_tool_config_digest(stock_manifest, "b601rs")
    expected_b601rs_digest = "v1:940a10d6d0dadaa2c6d2fdf7771cb8e226805c3300233dff9661fc5b8cf89636"
    assert b601rs_digest == expected_b601rs_digest
    assert b601rs_digest == f"v1:{hashlib.sha256(expected_b601rs_json.encode('utf-8')).hexdigest()}"
    for rs_alias in ("rebot_b601rs", "rebot-b601-rs", "b601_rs", "rebot_rs"):
        assert compute_tool_config_digest(stock_manifest, rs_alias) == b601rs_digest

    # M13: changing holding_load_fraction MUST change the canonical digest (python fallback)
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        so101_mod_load = compute_tool_config_digest(
            stock_manifest,
            "so101",
            resolved_gripper_policy={
                "closed_rad": 0.0,
                "open_rad": 1.5,
                "jaw_opening_nominal": [[0.0, 0.0], [1.5, 0.065]],
                "holding_gap_rad": 0.08,
                "holding_load_fraction": 0.25,
                "holding_mode": "load_and_gap",
                "holding_torque_nm": 0.0,
                "squeeze_rad": 0.05,
            },
        )
    assert so101_mod_load != so101_digest

    # Non-gripper tools keep gripper_policy and grasp fields as null
    suction_json = canonical_tool_config_json(
        {"id": "suction", "kind": "suction", "tcp_offset": [0.0, 0.0, 0.0]},
        "b601dm",
    )
    suction_obj = json.loads(suction_json)
    assert suction_obj["gripper_policy"] is None
    assert suction_obj["max_grasp_width_um"] is None
    assert suction_obj["grasp_height_um"] is None
    assert suction_obj["edge_to_low_um"] is None

    # M17: changing grasp_height_m or edge_to_low_m changes the canonical digest
    mod_height = json.loads(json.dumps(finray_raw))
    mod_height["armd"]["grasp"]["grasp_height_m"] = 0.025
    assert compute_tool_config_digest(mod_height, "b601dm") != finray_digest

    mod_edge = json.loads(json.dumps(finray_raw))
    mod_edge["armd"]["grasp"]["edge_to_low_m"] = 0.005
    assert compute_tool_config_digest(mod_edge, "b601dm") != finray_digest

    print(f"\n[soft_finray_gripper] json={finray_json}")
    print(f"[soft_finray_gripper] digest={finray_digest}")
    print(f"[default(b601dm)] json={default_json}")
    print(f"[default(b601dm)] digest={default_digest}")
    print(f"[default(so101)] json={so101_json}")
    print(f"[default(so101)] digest={so101_digest}")
    print(f"[default(so100)] json={so100_json}")
    print(f"[default(so100)] digest={so100_digest}")
    print(f"[so101_inherited_gripper] json={so101_inh_json}")
    print(f"[so101_inherited_gripper] digest={so101_inh_digest}")
    print(f"[default(b601rs)] json={b601rs_json}")
    print(f"[default(b601rs)] digest={b601rs_digest}")


def test_to_micro_half_away_from_zero():
    assert _to_micro(0.0000005, "pos_tie") == 1
    assert _to_micro(-0.0000005, "neg_tie") == -1
    assert _to_micro(-0.0, "neg_zero") == 0
    assert _to_micro(0.0, "pos_zero") == 0
    assert _to_micro(0.0000015, "pos_tie_2") == 2
    assert _to_micro(-0.0000015, "neg_tie_2") == -2
    assert _to_micro(1_000_000.0000005, "large_pos_tie") == 1_000_000_000_001
    assert _to_micro(-1_000_000.0000005, "large_neg_tie") == -1_000_000_000_001
    assert _to_micro(1_000_000_000.0, "max_pos") == 1_000_000_000_000_000
    assert _to_micro(-1_000_000_000.0, "max_neg") == -1_000_000_000_000_000
    for bad_val in (4503599627.370497, -4503599627.370497, 1_000_000_000.000001, -1_000_000_000.000001, 1e12):
        with pytest.raises(ValueError, match="overflows"):
            _to_micro(bad_val, "huge")


def test_tool_manifest_armd_roundtrip_and_rejections(tmp_path: Path):
    finray_dir = resolve_builtin_path("tool", "soft_finray_gripper")
    assert finray_dir is not None
    raw = json.loads((finray_dir / "tool.json").read_text(encoding="utf-8"))

    manifest = validate_tool_dir(finray_dir)
    assert manifest.armd is not None
    assert manifest.tcp_site == "finray_tcp"
    assert manifest.tcp_offset == [0.0288, 0.0, 0.0]

    serialized = manifest.to_dict()
    assert serialized["armd"] == raw["armd"]
    reparsed = ToolManifest.from_dict(serialized)
    assert reparsed.armd == raw["armd"]

    # Reject unknown fields in armd and nested sub-blocks
    bad_top = json.loads(json.dumps(raw))
    bad_top["armd"]["unexpected_key"] = 123
    with pytest.raises(ValueError, match="Unknown key"):
        ToolManifest.from_dict(bad_top)

    bad_gp = json.loads(json.dumps(raw))
    bad_gp["armd"]["gripper_policy"]["bogus"] = 1
    with pytest.raises(ValueError, match="Unknown key"):
        ToolManifest.from_dict(bad_gp)

    # Reject non-finite values
    bad_nan = json.loads(json.dumps(raw))
    bad_nan["armd"]["dynamics"]["mass_delta_kg"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_armd_overlay(bad_nan["armd"])

    # Reject |tcp_offset| > 0.30 m
    bad_offset = json.loads(json.dumps(raw))
    bad_offset["tcp_offset"] = [0.31, 0.0, 0.0]
    with pytest.raises(ValueError, match="0.30"):
        ToolManifest.from_dict(bad_offset)
    with pytest.raises(ValueError, match="0.30"):
        validate_armd_overlay({}, tcp_offset=[0.20, 0.20, 0.20])

    # Reject inverted jaw_opening_nominal (polarity inverted for b601dm and non-monotonic)
    bad_inverted = json.loads(json.dumps(raw))
    bad_inverted["armd"]["gripper_policy"]["jaw_opening_nominal"] = [[-5.7, 0.0036], [0.0, 0.0886]]
    with pytest.raises(ValueError, match="inverted"):
        ToolManifest.from_dict(bad_inverted)

    with pytest.raises(ValueError, match="inverted"):
        validate_armd_overlay(
            {
                "gripper_policy": {
                    "closed_rad": 0.0,
                    "open_rad": -5.7,
                    "jaw_opening_nominal": [[-5.7, 0.0036], [0.0, 0.0886]],
                }
            }
        )

    with pytest.raises(ValueError, match="monotonic"):
        validate_armd_overlay(
            {
                "gripper_policy": {
                    "jaw_opening_nominal": [[-5.7, 0.0886], [-2.0, 0.0020], [0.0, 0.0500]],
                }
            }
        )

    # M2: underspan jaw_opening_nominal and insufficient reachable width
    with pytest.raises(ValueError, match="cover"):
        validate_jaw_opening_points(
            [[-3.0, 0.0886], [0.0, 0.0036]],
            closed_rad=0.0,
            open_rad=-5.7,
        )
    with pytest.raises(ValueError, match="cover"):
        validate_jaw_opening_points(
            [[-5.7, 0.0886], [-0.5, 0.0036]],
            closed_rad=0.0,
            open_rad=-5.7,
        )
    # Within 1e-4 rad tolerance is accepted; 5e-4 rad underspan is rejected (matching Rust)
    with pytest.raises(ValueError, match="cover"):
        validate_jaw_opening_points(
            [[-5.6995, 0.0886], [-0.0005, 0.0036]],
            closed_rad=0.0,
            open_rad=-5.7,
            max_grasp_width_m=0.075,
        )
    validate_jaw_opening_points(
        [[-5.69995, 0.0886], [-0.00005, 0.0036]],
        closed_rad=0.0,
        open_rad=-5.7,
        max_grasp_width_m=0.075,
    )
    # Reachable width below max_grasp_width_m is rejected
    with pytest.raises(ValueError, match="max_grasp_width_m"):
        validate_jaw_opening_points(
            [[-5.7, 0.060], [0.0, 0.0036]],
            closed_rad=0.0,
            open_rad=-5.7,
            max_grasp_width_m=0.075,
        )
    bad_underspan_manifest = json.loads(json.dumps(raw))
    bad_underspan_manifest["armd"]["gripper_policy"]["jaw_opening_nominal"] = [[-3.0, 0.0886], [0.0, 0.0036]]
    with pytest.raises(ValueError, match="cover"):
        ToolManifest.from_dict(bad_underspan_manifest)
    with pytest.raises(ValueError, match="cover"):
        compute_tool_config_digest(bad_underspan_manifest, "b601dm")

    # M11: kind, attach_body, edge_to_low_m bounds, and non-gripper overlay restrictions
    for bad_kind in ("custom", "welder", ""):
        bad_k = {"id": "bad_kind", "kind": bad_kind}
        if bad_kind != "":
            with pytest.raises(ValueError, match="kind"):
                ToolManifest.from_dict(bad_k)
        with pytest.raises(ValueError, match="kind"):
            compute_tool_config_digest(bad_k, "b601dm")

    with pytest.raises(ValueError, match="attach_body"):
        ToolManifest.from_dict({"id": "bad_attach", "kind": "gripper", "attach_body": "link4"})
    with pytest.raises(ValueError, match="attach_body"):
        compute_tool_config_digest({"id": "bad_attach", "kind": "gripper", "attach_body": "link4"}, "b601dm")

    for bad_edge in (0.11, -0.11):
        with pytest.raises(ValueError, match="edge_to_low_m"):
            validate_armd_overlay({"grasp": {"edge_to_low_m": bad_edge}})
    validate_armd_overlay({"grasp": {"edge_to_low_m": -0.05}})
    validate_armd_overlay({"grasp": {"edge_to_low_m": 0.05}})

    with pytest.raises(ValueError, match="gripper_policy"):
        ToolManifest.from_dict({"id": "bad_suction", "kind": "suction", "armd": {"grasp": {"max_grasp_width_m": 0.05}}})

    # M13: overlay still rejects holding_mode and max_lead_rad
    for forbidden in ({"holding_mode": "position_gap"}, {"max_lead_rad": 0.2}):
        with pytest.raises(ValueError, match="Unknown key"):
            validate_armd_overlay({"gripper_policy": forbidden})

    # M04: reserved 'default' identity rejects non-zero tcp_offset, armd overlay, non-gripper,
    # custom tool_xml, custom tcp_site, replace_*, driven/coupled/actuator, finger_geoms, io, assets
    bad_defaults = [
        {"id": "default", "kind": "gripper", "tcp_offset": [0.1, 0.0, 0.0]},
        {"id": "default", "kind": "gripper", "armd": {"dynamics": {"mass_delta_kg": 0.05}}},
        {"id": "default", "kind": "gripper", "armd": {}},
        {"id": "default", "kind": "suction"},
        {"id": "default", "kind": "gripper", "attach_body": "link4"},
        {"id": "default", "kind": "gripper", "tcp_site": "custom_tcp"},
        {"id": "default", "kind": "gripper", "tool_xml": "tool.xml"},
        {"id": "default", "kind": "gripper", "tool_xml": "custom.xml"},
        {"id": "default", "kind": "gripper", "replace_bodies": ["finger_left"]},
        {"id": "default", "kind": "gripper", "replace_geoms": ["palm"]},
        {"id": "default", "kind": "gripper", "replace_equalities": ["jaw_coupling"]},
        {"id": "default", "kind": "gripper", "replace_actuators": ["m7"]},
        {"id": "default", "kind": "gripper", "driven_joint": "custom_jaw"},
        {"id": "default", "kind": "gripper", "coupled_joint": "custom_jaw_r"},
        {"id": "default", "kind": "gripper", "actuator": "m7_custom"},
        {"id": "default", "kind": "gripper", "finger_geoms": ["pad_left"]},
        {"id": "default", "kind": "gripper", "io": [{"name": "vac", "kind": "bool"}]},
        {"id": "default", "kind": "gripper", "assets": [{"id": "mesh", "filename": "a.stl"}]},
    ]
    bare_base_xml = '<mujoco><worldbody><body name="end_link"/></worldbody></mujoco>'
    for bad_def in bad_defaults:
        with pytest.raises(ValueError, match="default|attach_body"):
            ToolManifest.from_dict(bad_def)
        with pytest.raises(ValueError, match="default|attach_body"):
            compute_tool_config_digest(bad_def, "b601dm")
        with pytest.raises(ValueError, match="default|attach_body"):
            compose_mjcf_fallback(bare_base_xml, tool_manifest=bad_def)
        with pytest.raises(ValueError, match="default|attach_body"):
            compose_mjcf_via_wasm(base_xml=bare_base_xml, tool_manifest=bad_def, allow_fallback=True)

    # M04: custom tool_xml string argument alongside id="default" also rejected at digest & exporter
    with pytest.raises(ValueError, match="default"):
        compute_tool_config_digest(
            {"id": "default", "kind": "gripper"},
            "b601dm",
            tool_xml='<mujoco><worldbody><site name="tcp" pos="0 0 0"/></worldbody></mujoco>',
        )
    with pytest.raises(ValueError, match="default"):
        compose_mjcf_fallback(
            bare_base_xml,
            tool_manifest={"id": "default", "kind": "gripper"},
            tool_xml='<mujoco><worldbody><site name="tcp" pos="0 0 0"/></worldbody></mujoco>',
        )
    with pytest.raises(ValueError, match="default"):
        compose_mjcf_via_wasm(
            base_xml=bare_base_xml,
            tool_manifest={"id": "default", "kind": "gripper"},
            tool_xml='<mujoco><worldbody><site name="tcp" pos="0 0 0"/></worldbody></mujoco>',
            allow_fallback=True,
        )

    def_xml_dir = tmp_path / "bad_default_xml"
    def_xml_dir.mkdir()
    (def_xml_dir / "tool.json").write_text(json.dumps({"id": "default", "kind": "gripper"}))
    (def_xml_dir / "tool.xml").write_text('<mujoco><worldbody><site name="tcp" pos="0 0 0"/></worldbody></mujoco>')
    with pytest.raises(ValueError, match="default"):
        validate_tool_dir(def_xml_dir)

    # Genuine bare stock default manifest round-trips and passes validate_tool_dir without tool.xml
    clean_default_dir = tmp_path / "clean_default_dir"
    clean_default_dir.mkdir()
    (clean_default_dir / "tool.json").write_text(json.dumps({"id": "default", "kind": "gripper"}))
    clean_default = validate_tool_dir(clean_default_dir)
    assert clean_default.id == "default"
    assert clean_default.replace_bodies == []
    assert clean_default.to_dict()["id"] == "default"
    assert "tool_xml" not in clean_default.to_dict()
    assert ToolManifest.from_dict(clean_default.to_dict()).id == "default"
    assert compute_tool_config_digest(clean_default, "b601dm") == compute_tool_config_digest(
        ToolManifest.from_dict(clean_default.to_dict()), "b601dm"
    )


def test_builtin_tool_packs_drift_aligned_and_bundle_export(tmp_path: Path):
    packs = list_builtin_packs()
    assert "soft_finray_gripper" in {t["id"] for t in packs["tools"]}

    cup_m = validate_tool_dir(resolve_builtin_path("tool", "wide_cup_gripper"))
    assert cup_m.tcp_site == "cup_tcp"
    assert cup_m.tcp_offset == [0.022, 0.0, 0.0]

    drv_m = validate_tool_dir(resolve_builtin_path("tool", "screwdriver"))
    assert drv_m.tcp_site == "driver_tcp"
    assert drv_m.tcp_offset == [0.05061, -0.068, 0.0]

    finray_dir = resolve_builtin_path("tool", "soft_finray_gripper")
    assert finray_dir is not None
    finray_m = validate_tool_dir(finray_dir)
    finray_xml = (finray_dir / "tool.xml").read_text(encoding="utf-8")
    assert 'name="finray_tcp"' in finray_xml
    assert 'pos="0.0288 0 0"' in finray_xml
    assert 'name="finray_jaw_left"' in finray_xml
    assert 'name="finray_jaw_right"' in finray_xml
    assert 'name="finray_jaw_coupling"' in finray_xml
    assert 'name="m7_finray"' in finray_xml

    base_xml = (
        '<mujoco model="b601dm"><worldbody>'
        '<body name="end_link" pos="0 0 0.2">'
        '<geom name="palm" type="box" pos="-0.09 0 0" size="0.02 0.09 0.03"/>'
        '<body name="finger_left"/><body name="finger_right"/>'
        "</body>"
        '<body name="cube" pos="0.25 0 0.02"><freejoint/><geom type="box" size="0.02 0.02 0.02"/></body>'
        '</worldbody><equality><joint name="jaw_coupling"/></equality>'
        '<actuator><velocity name="m7" joint="finger_left"/></actuator></mujoco>'
    )
    composed = compose_mjcf_fallback(base_xml, tool_manifest=finray_m, tool_xml=finray_xml)
    assert 'name="tcp"' in composed
    assert "0.0288 0.0 0.0" in composed
    assert 'name="finray_tcp"' not in composed
    assert "finray_jaw_coupling" in composed
    assert "m7_finray" in composed
    assert 'name="palm"' in composed  # Plan A mounts on existing B601-DM palm

    out_dir = export_static_bundle(
        out_dir=tmp_path / "bundle_finray",
        scene_id="default",
        tool_id="soft_finray_gripper",
        robot="b601dm",
        base_xml=base_xml,
        allow_fallback=True,
    )
    bundle = json.loads((out_dir / "bundle.json").read_text(encoding="utf-8"))
    assert "soft_finray_gripper" in bundle["tool_packs"]
    assert bundle["tool_manifest"]["armd"] == finray_m.armd
    assert bundle["tool_packs"]["soft_finray_gripper"]["tool_manifest"]["armd"] == finray_m.armd


def test_observation_schema_parses_active_tool_and_legacy():
    stock_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "profile_id": "b601dm",
            "limits": [],
            "active_tool": {
                "schema_version": 1,
                "id": "default",
                "is_stock": True,
                "kind": "gripper",
                "tcp_offset_m": [0.0, 0.0, 0.0],
                "config_digest": "v1:" + "0" * 64,
                "pack_digest": None,
                "commissioning_required": False,
            },
        }
    )
    assert isinstance(stock_schema.active_tool, ActiveTool)
    assert stock_schema.active_tool.id == "default"
    assert stock_schema.active_tool.is_stock is True
    assert stock_schema.active_tool.tcp_offset_m == (0.0, 0.0, 0.0)
    assert stock_schema.active_tool.commissioning_required is False

    finray_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "profile_id": "b601dm",
            "limits": [],
            "active_tool": {
                "schema_version": 1,
                "id": "soft_finray_gripper",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.0288, 0.0, 0.0],
                "config_digest": "v1:" + "a" * 64,
                "pack_digest": "sha256:" + "b" * 64,
                "commissioning_required": True,
            },
        }
    )
    assert finray_schema.active_tool is not None
    assert finray_schema.active_tool.id == "soft_finray_gripper"
    assert finray_schema.active_tool.is_stock is False
    assert finray_schema.active_tool.tcp_offset_m == pytest.approx((0.0288, 0.0, 0.0))
    assert finray_schema.active_tool.pack_digest == "sha256:" + "b" * 64
    assert finray_schema.active_tool.commissioning_required is True

    legacy_schema = ObservationSchema.from_dict({"dof": 7, "profile_id": "b601dm", "limits": []})
    assert legacy_schema.active_tool is None

    # M8: strict active_tool validation (id grammar, kind set, pack_digest grammar, bidirectional stock)
    valid_base = {
        "schema_version": 1,
        "id": "soft_finray_gripper",
        "is_stock": False,
        "kind": "gripper",
        "tcp_offset_m": [0.0288, 0.0, 0.0],
        "config_digest": "v1:" + "a" * 64,
        "pack_digest": None,
        "commissioning_required": True,
    }
    for ok_kind in ("gripper", "suction", "screwdriver"):
        parsed_ok = ActiveTool.from_dict({**valid_base, "kind": ok_kind, "tcp_offset_m": [0.0, 0.0, 0.0]})
        assert parsed_ok.kind == ok_kind
    for ok_id in ("my.tool", "_tool", "-tool", "-leading-dash", "v1.2.3"):
        parsed_id = ActiveTool.from_dict({**valid_base, "id": ok_id})
        assert parsed_id.id == ok_id
        sch_ok = ObservationSchema.from_dict(
            {"dof": 7, "profile_id": "b601dm", "limits": [], "active_tool": {**valid_base, "id": ok_id}}
        )
        assert sch_ok.active_tool is not None and sch_ok.active_tool.id == ok_id

    bad_cases = [
        {**{k: v for k, v in valid_base.items() if k != "schema_version"}},
        {**valid_base, "schema_version": 2},
        {**valid_base, "schema_version": True},
        {**valid_base, "id": ""},
        {**valid_base, "id": "."},
        {**valid_base, "id": ".."},
        {**valid_base, "id": "../bad"},
        {**valid_base, "id": "a/b"},
        {**valid_base, "id": "a\\b"},
        {**valid_base, "id": "bad id"},
        {**valid_base, "id": "a" * 65},
        {**valid_base, "id": "soft_finray_gripper\n"},
        {**valid_base, "id": "soft\x00tool"},
        {**valid_base, "id": 123},
        {**valid_base, "kind": "   "},
        {**valid_base, "kind": "welder"},
        {**valid_base, "kind": "GRIPPER"},
        {**valid_base, "is_stock": 0},
        {**valid_base, "commissioning_required": "false"},
        {**valid_base, "config_digest": "not-a-digest"},
        {**valid_base, "config_digest": "v1:" + "A" * 64},
        {**valid_base, "config_digest": "v2:" + "a" * 64},
        {**valid_base, "pack_digest": ""},
        {**valid_base, "pack_digest": "   "},
        {**valid_base, "pack_digest": "arbitrary-digest"},
        {**valid_base, "pack_digest": "sha256:" + "A" * 64},
        {**valid_base, "pack_digest": "sha256:" + "a" * 63},
        {**valid_base, "tcp_offset_m": [0.31, 0.0, 0.0]},
        {**valid_base, "tcp_offset_m": [float("nan"), 0.0, 0.0]},
        {**valid_base, "is_stock": True, "id": "not_default", "tcp_offset_m": [0.0, 0.0, 0.0]},
        {**valid_base, "is_stock": True, "id": "default", "kind": "suction", "tcp_offset_m": [0.0, 0.0, 0.0]},
        {**valid_base, "is_stock": True, "id": "default", "tcp_offset_m": [0.01, 0.0, 0.0]},
        {**valid_base, "is_stock": False, "id": "default", "tcp_offset_m": [0.0, 0.0, 0.0]},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            ActiveTool.from_dict(bad)
        sch_invalid = ObservationSchema.from_dict({"dof": 7, "profile_id": "b601dm", "limits": [], "active_tool": bad})
        assert sch_invalid.active_tool is None


def test_kinematics_tcp_pose_from_joints_with_tcp_offset():
    home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2, 0.0]
    t_end = kinematics.tcp_pose_from_joints(home_joints)
    t_finray = kinematics.tcp_pose_from_joints(home_joints, tcp_offset=(0.0288, 0.0, 0.0))
    np.testing.assert_allclose(t_finray.rotation, t_end.rotation, atol=1e-12)
    np.testing.assert_allclose(t_finray.translation - t_end.translation, [0.0288, 0.0, 0.0], atol=1e-4)

    # Arbitrary non-zero joint pose: offset must rotate with end_link frame.
    posed_joints = [0.4, -0.5, 0.8, -0.3, 0.25, 1.1, 0.0]
    t_end_p = kinematics.tcp_pose_from_joints(posed_joints)
    t_tcp_p = kinematics.tcp_pose_from_joints(posed_joints, tcp_offset=(0.0288, -0.01, 0.005))
    expected_delta = t_end_p.rotation @ np.array([0.0288, -0.01, 0.005])
    np.testing.assert_allclose(t_tcp_p.translation - t_end_p.translation, expected_delta, atol=1e-12)
    np.testing.assert_allclose(t_tcp_p.rotation, t_end_p.rotation, atol=1e-12)


def test_mcp_host_fk_fallback_unknown_without_active_tool_and_cache_invalidation():
    mcp_mod = pytest.importorskip("rebot_companion.mcp_server")
    Controller = mcp_mod.Controller

    home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, float(np.pi / 2), 0.0]

    # 1. Schema unavailable -> host FK returns None (never guesses stock B601)
    c_unavail = MagicMock()
    c_unavail.get_schema.side_effect = RuntimeError("schema endpoint down")
    ctrl_unavail = Controller(c_unavail, MagicMock(), MagicMock(), auto_lease=False)
    assert ctrl_unavail.format_tcp(None, home_joints) is None
    # Daemon-reported obs.tcp is still preserved verbatim even when schema is down
    daemon_tcp = {"xyz_m": [0.3, 0.0, 0.2], "rpy_deg": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}
    assert ctrl_unavail.format_tcp(daemon_tcp, home_joints) == daemon_tcp

    # 2. Legacy schema without active_tool -> host FK returns None
    c_legacy = MagicMock()
    c_legacy.get_schema.return_value = ObservationSchema.from_dict(
        {"dof": 7, "arm_dof": 6, "profile_id": "b601dm", "limits": []}
    )
    ctrl_legacy = Controller(c_legacy, MagicMock(), MagicMock(), auto_lease=False)
    assert ctrl_legacy.format_tcp(None, home_joints) is None

    # 3. Same profile ("b601dm", dof=7) swaps tool in safety_describe -> schema cache invalidates
    c_swap = MagicMock()
    stock_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": _b601dm_joint_map(),
            "active_tool": {
                "schema_version": 1,
                "id": "default",
                "is_stock": True,
                "kind": "gripper",
                "tcp_offset_m": [0.0, 0.0, 0.0],
                "config_digest": "v1:" + "1" * 64,
                "pack_digest": None,
                "commissioning_required": False,
            },
        }
    )
    finray_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": _b601dm_joint_map(),
            "active_tool": {
                "schema_version": 1,
                "id": "soft_finray_gripper",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.0288, 0.0, 0.0],
                "config_digest": "v1:" + "2" * 64,
                "pack_digest": None,
                "commissioning_required": True,
            },
        }
    )

    c_swap.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
        "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
    }
    c_swap.get_schema.return_value = stock_schema

    ctrl_swap = Controller(c_swap, MagicMock(), MagicMock(), auto_lease=False)
    ctrl_swap._probe_follower()
    tcp_stock = ctrl_swap.format_tcp(None, home_joints)
    assert tcp_stock is not None
    assert ctrl_swap._schema is stock_schema
    calls_before_swap = c_swap.get_schema.call_count

    # Swap tool on the exact same profile and dof
    c_swap.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
        "active_tool": {"id": "soft_finray_gripper", "config_digest": "v1:" + "2" * 64},
    }
    c_swap.get_schema.return_value = finray_schema
    ctrl_swap._probe_follower()
    assert ctrl_swap._schema is None  # invalidated on tool change!

    tcp_finray = ctrl_swap.format_tcp(None, home_joints)
    assert tcp_finray is not None
    assert ctrl_swap._schema is finray_schema
    assert tcp_finray["xyz_m"][0] == pytest.approx(tcp_stock["xyz_m"][0] + 0.0288, abs=2e-4)
    assert c_swap.get_schema.call_count > calls_before_swap


def test_non_stock_explicit_tcp_offset_required_and_armd_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Omitted tcp_offset stays None and is omitted in to_dict()
    m_omit = ToolManifest.from_dict({"id": "xml_tool", "kind": "gripper", "tcp_site": "my_tcp"})
    assert m_omit.tcp_offset is None
    assert "tcp_offset" not in m_omit.to_dict()
    assert ToolManifest.from_dict(m_omit.to_dict()).tcp_offset is None

    # Explicit [0, 0, 0] is preserved distinct from None
    m_zero = ToolManifest.from_dict({"id": "zero_tool", "kind": "gripper", "tcp_offset": [0.0, 0.0, 0.0]})
    assert m_zero.tcp_offset == [0.0, 0.0, 0.0]
    assert m_zero.to_dict()["tcp_offset"] == [0.0, 0.0, 0.0]
    assert resolve_effective_tcp_offset(m_zero) == [0.0, 0.0, 0.0]

    # Stock 'default' resolves [0, 0, 0] without explicit tcp_offset
    m_default = ToolManifest.from_dict({"id": "default", "kind": "gripper"})
    assert resolve_effective_tcp_offset(m_default) == [0.0, 0.0, 0.0]

    # Non-stock tools omitting tcp_offset are rejected everywhere (spec, validate_tool_dir, armd, fallback)
    expected_msg = "non-stock tool 'xml_tool' must declare explicit tcp_offset: \\[x, y, z\\]"
    with pytest.raises(ValueError, match=expected_msg):
        resolve_effective_tcp_offset(m_omit)
    with pytest.raises(ValueError, match=expected_msg):
        canonical_tool_config_json(m_omit, "b601dm")
    with pytest.raises(ValueError, match=expected_msg):
        compute_tool_config_digest(m_omit, "b601dm")

    xml_dir = tmp_path / "omit_tcp_tool"
    xml_dir.mkdir()
    (xml_dir / "tool.json").write_text(json.dumps({"id": "xml_tool", "kind": "gripper", "tcp_site": "my_tcp"}))
    (xml_dir / "tool.xml").write_text('<mujoco><worldbody><site name="my_tcp" pos="0.02 0 0"/></worldbody></mujoco>')
    with pytest.raises(ValueError, match=expected_msg):
        validate_tool_dir(xml_dir)

    no_xml_manifest = ToolManifest.from_dict({"id": "no_xml_tool", "kind": "gripper"})
    with pytest.raises(
        ValueError, match="non-stock tool 'no_xml_tool' must declare explicit tcp_offset: \\[x, y, z\\]"
    ):
        resolve_effective_tcp_offset(no_xml_manifest)
    with pytest.raises(
        ValueError, match="non-stock tool 'no_xml_tool' must declare explicit tcp_offset: \\[x, y, z\\]"
    ):
        compute_tool_config_digest(no_xml_manifest, "b601dm")

    # Pure-Python fallback also rejects omitted tcp_offset on non-stock tools (never clobbers ARMD_BIN)
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match=expected_msg):
            compute_tool_config_digest(m_omit, "b601dm")

    # Fallback determinism checks run in any environment without requiring armd binary
    finray_dir = resolve_builtin_path("tool", "soft_finray_gripper")
    assert finray_dir is not None
    finray_json_path = finray_dir / "tool.json"
    finray_raw = json.loads(finray_json_path.read_text(encoding="utf-8"))
    stock_manifest = {"id": "default", "kind": "gripper"}
    so101_inherited = {
        "id": "so101_inherited_gripper",
        "kind": "gripper",
        "robots": ["so101"],
        "tcp_offset": [0.02, 0.0, 0.0],
        "armd": {"gripper_policy": {"jaw_opening_nominal": [[0.0, 0.0], [1.5, 0.070]]}},
    }
    so100_inherited = {
        "id": "so100_inherited_gripper",
        "kind": "gripper",
        "robots": ["so100"],
        "tcp_offset": [0.02, 0.0, 0.0],
        "armd": {"gripper_policy": {"jaw_opening_nominal": [[0.0, 0.0], [1.5, 0.070]]}},
    }

    vectors = [
        ("soft_finray_gripper (b601dm)", finray_json_path, finray_raw, "b601dm"),
        ("default (b601dm)", stock_manifest, stock_manifest, "b601dm"),
        ("default (so101)", stock_manifest, stock_manifest, "so101"),
        ("default (so100)", stock_manifest, stock_manifest, "so100"),
        ("so101 inherited", so101_inherited, so101_inherited, "so101"),
        ("so100 inherited", so100_inherited, so100_inherited, "so100"),
        ("default (b601rs)", stock_manifest, stock_manifest, "b601rs"),
    ]
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        for label, _armd_input, py_input, robot in vectors:
            py_json = canonical_tool_config_json(py_input, robot)
            py_digest = compute_tool_config_digest(py_input, robot)
            assert py_digest == f"v1:{hashlib.sha256(py_json.encode('utf-8')).hexdigest()}", label

    # 7-vector parity between Rust `armd --tool-info` (single source of truth) and Python fallback
    from rebot_companion.tool_digest import _find_armd_bin

    if _find_armd_bin() is None:
        pytest.skip("armd binary not available for Rust --tool-info parity check")

    for label, armd_input, py_input, robot in vectors:
        armd_info = resolve_tool_config_via_armd(armd_input, robot)
        assert armd_info["ok"] is True, label
        # Default path uses armd --tool-info
        assert canonical_tool_config_json(py_input, robot) == armd_info["canonical_json"], label
        assert compute_tool_config_digest(py_input, robot) == armd_info["config_digest"], label

        # Python fallback (when armd is absent) matches Rust armd --tool-info 100%
        with monkeypatch.context() as mp:
            mp.setenv("ARMD_BIN", "")
            py_json = canonical_tool_config_json(py_input, robot)
            py_digest = compute_tool_config_digest(py_input, robot)
        assert py_json == armd_info["canonical_json"], f"{label} canonical_json mismatch"
        assert py_digest == armd_info["config_digest"], f"{label} digest mismatch"
        tm = ToolManifest.from_dict(py_input if isinstance(py_input, dict) else finray_raw)
        assert resolve_effective_tcp_offset(tm) == pytest.approx(armd_info["tcp_offset_m"], abs=1e-9), label


def test_mcp_public_get_state_swap_cooldown_and_unidentified_host_fk(monkeypatch: pytest.MonkeyPatch):
    mcp_mod = pytest.importorskip("rebot_companion.mcp_server")
    Controller = mcp_mod.Controller
    home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, float(np.pi / 2), 0.0]

    def _make_obs():
        obs = MagicMock()
        obs.safety_state = "Idle"
        obs.fault_reason = None
        obs.is_torqued = False
        obs.positions = list(home_joints)
        obs.commanded_positions = list(home_joints)
        obs.velocities = [0.0] * 7
        obs.torques = [0.0] * 7
        obs.temperatures = [25.0] * 7
        obs.fault = None
        obs.tcp = None
        obs.gripper = None
        obs.action = None
        obs.feedback_valid = True
        obs.epoch_id = 1
        obs.collision = None
        return obs

    # 1. Public get_state() refreshes after same-profile tool swap (without manual _probe_follower call)
    stock_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": _b601dm_joint_map(),
            "active_tool": {
                "schema_version": 1,
                "id": "default",
                "is_stock": True,
                "kind": "gripper",
                "tcp_offset_m": [0.0, 0.0, 0.0],
                "config_digest": "v1:" + "1" * 64,
                "pack_digest": None,
                "commissioning_required": False,
            },
        }
    )
    finray_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": _b601dm_joint_map(),
            "active_tool": {
                "schema_version": 1,
                "id": "soft_finray_gripper",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.0288, 0.0, 0.0],
                "config_digest": "v1:" + "2" * 64,
                "pack_digest": None,
                "commissioning_required": True,
            },
        }
    )

    c = MagicMock()
    c.get_observation.return_value = _make_obs()
    c.get_sandbox_state.return_value = {"mode": "none"}
    c.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
        "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
    }
    c.get_schema.return_value = stock_schema
    ctrl = Controller(c, MagicMock(), MagicMock(), auto_lease=False)

    st_stock = ctrl.get_state()
    assert st_stock["tcp"] is not None

    # Swap tool on the same profile_id="b601dm" and call public get_state() directly
    c.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
        "active_tool": {"id": "soft_finray_gripper", "config_digest": "v1:" + "2" * 64},
    }
    c.get_schema.return_value = finray_schema
    st_finray = ctrl.get_state()
    assert st_finray["tcp"] is not None
    assert st_finray["tcp"]["xyz_m"][0] == pytest.approx(st_stock["tcp"]["xyz_m"][0] + 0.0288, abs=2e-4)

    # 2. Missing schema -> unknown TCP, then recovers past retry cooldown (m1)
    now = [100.0]
    monkeypatch.setattr(mcp_mod.time, "monotonic", lambda: now[0])
    c_retry = MagicMock()
    c_retry.get_observation.return_value = _make_obs()
    c_retry.get_sandbox_state.return_value = {"mode": "none"}
    c_retry.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
        "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
    }
    c_retry.get_schema.side_effect = RuntimeError("down")
    ctrl_retry = Controller(c_retry, MagicMock(), MagicMock(), auto_lease=False)
    assert ctrl_retry.get_state()["tcp"] is None

    now[0] = 106.0  # past 5s retry cooldown
    c_retry.get_schema.side_effect = None
    c_retry.get_schema.return_value = stock_schema
    assert ctrl_retry.get_state()["tcp"] is not None

    # 3. Unidentified or unrecognized 6-axis profile -> get_state() returns tcp=None
    for bad_profile in (None, "unknown_6dof"):
        c_bad = MagicMock()
        c_bad.get_observation.return_value = _make_obs()
        c_bad.get_sandbox_state.return_value = {"mode": "none"}
        c_bad.get_safety_describe.return_value = {"device": {"follower": "sim", "dof": 7}}
        c_bad.get_schema.return_value = ObservationSchema.from_dict(
            {
                "dof": 7,
                "arm_dof": 6,
                "profile_id": bad_profile,
                "limits": [],
                "model_joint_map": _b601dm_joint_map(),
                "active_tool": {
                    "schema_version": 1,
                    "id": "default",
                    "is_stock": True,
                    "kind": "gripper",
                    "tcp_offset_m": [0.0, 0.0, 0.0],
                    "config_digest": "v1:" + "1" * 64,
                    "pack_digest": None,
                    "commissioning_required": False,
                },
            }
        )
        ctrl_bad = Controller(c_bad, MagicMock(), MagicMock(), auto_lease=False)
        assert ctrl_bad.get_state()["tcp"] is None

    # 4. move_to orientation completion rejects when active_tool is absent or profile unidentified
    c_move = MagicMock()
    c_move.get_safety_describe.return_value = {"device": {"follower": "sim", "profile_id": "b601dm", "dof": 7}}
    c_move.get_schema.return_value = ObservationSchema.from_dict(
        {"dof": 7, "arm_dof": 6, "profile_id": "b601dm", "limits": [], "model_joint_map": _b601dm_joint_map()}
    )
    ctrl_move = Controller(c_move, MagicMock(), MagicMock(), auto_lease=False)
    mock_session = MagicMock()
    mock_session.has_lease = True
    mock_session.lease_lost = None
    mock_session.closed_reason = None
    mock_session.latest_observation.return_value = _make_obs()
    ctrl_move.session = mock_session
    with pytest.raises(mcp_mod.ToolFail) as exc_info:
        ctrl_move.move_to(0.25, 0.0, 0.25, None, 30.0, None, None, 0.05, None)
    assert exc_info.value.code == "INVALID_ARGUMENT"

    # 5. M07: same-profile daemon restart with changed model_joint_map invalidates cache for get_state & move_to
    flipped_map = [{"sign": -1.0, "offset_rad": 0.2}] + _b601dm_joint_map()[1:]
    flipped_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": flipped_map,
            "active_tool": {
                "schema_version": 1,
                "id": "default",
                "is_stock": True,
                "kind": "gripper",
                "tcp_offset_m": [0.0, 0.0, 0.0],
                "config_digest": "v1:" + "1" * 64,
                "pack_digest": None,
                "commissioning_required": False,
            },
        }
    )
    c_restart = MagicMock()
    c_restart.get_observation.return_value = _make_obs()
    c_restart.get_sandbox_state.return_value = {"mode": "none"}
    c_restart.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
        "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
    }
    c_restart.get_schema.return_value = stock_schema
    ctrl_restart = Controller(c_restart, MagicMock(), MagicMock(), auto_lease=False)
    obs_nonzero = _make_obs()
    obs_nonzero.positions = [0.5, 0.0, 0.0, 0.0, 0.0, float(np.pi / 2), 0.0]
    obs_nonzero.commanded_positions = list(obs_nonzero.positions)
    c_restart.get_observation.return_value = obs_nonzero

    st_before = ctrl_restart.get_state()
    assert st_before["tcp"] is not None

    # Daemon restarts with exact same profile_id & tool digest, but changed model_joint_map
    c_restart.get_schema.return_value = flipped_schema
    st_after = ctrl_restart.get_state()
    assert st_after["tcp"] is not None
    assert st_after["tcp"]["xyz_m"] != st_before["tcp"]["xyz_m"]

    # move_to orientation completion also picks up the updated joint map
    rs_sess = MagicMock()
    rs_sess.has_lease = True
    rs_sess.lease_lost = None
    rs_sess.closed_reason = None
    rs_sess.latest_observation.return_value = obs_nonzero
    rs_sess.move_pose.return_value = MagicMock(action=None, status=obs_nonzero, duration_s=0.1)
    ctrl_restart.session = rs_sess
    ctrl_restart.move_to(0.25, 0.0, 0.25, None, 30.0, None, None, 0.05, None)
    sent_rpy = rs_sess.move_pose.call_args[1]["rpy"]
    expected_fk_yaw_deg = st_after["tcp"]["rpy_deg"][2]
    assert np.degrees(sent_rpy[2]) == pytest.approx(expected_fk_yaw_deg, abs=0.05)

    # 6. M07: consecutive safety_describe probe failures clear caches and block host FK in get_state & move_to
    c_restart.get_safety_describe.side_effect = RuntimeError("probe timeout")
    assert ctrl_restart.get_state()["tcp"] is None
    assert ctrl_restart._identity_verified is False
    assert ctrl_restart._joint_map is None
    assert ctrl_restart.format_tcp(None, obs_nonzero.positions, probe=False) is None
    assert ctrl_restart.get_state()["tcp"] is None  # second consecutive failure also returns None
    ctrl_restart._probe_follower()
    assert ctrl_restart._schema is None
    with pytest.raises(mcp_mod.ToolFail) as probe_exc:
        ctrl_restart.move_to(0.25, 0.0, 0.25, None, 30.0, None, None, 0.05, None)
    assert probe_exc.value.code == "PERMISSION_DENIED"

    # Even with allow_real_arm=True, move_to orientation completion rejects when probe fails (no stale FK reuse)
    ctrl_real = Controller(c_restart, MagicMock(), MagicMock(), auto_lease=False, allow_real_arm=True)
    c_restart.get_safety_describe.side_effect = None
    assert ctrl_real.get_state()["tcp"] is not None
    c_restart.get_safety_describe.side_effect = RuntimeError("probe timeout")
    assert ctrl_real.get_state()["tcp"] is None
    ctrl_real.session = rs_sess
    with pytest.raises(mcp_mod.ToolFail) as real_probe_exc:
        ctrl_real.move_to(0.25, 0.0, 0.25, None, 30.0, None, None, 0.05, None)
    assert real_probe_exc.value.code == "INVALID_ARGUMENT"

    # 7. M07: RS profile (or B601) with missing or malformed model_joint_map refuses silent B601-DM fallback
    for bad_jm in ([], [{"sign": 2.0, "offset_rad": 0.0}] * 6):
        c_rs = MagicMock()
        c_rs.get_observation.return_value = _make_obs()
        c_rs.get_sandbox_state.return_value = {"mode": "none"}
        c_rs.get_safety_describe.return_value = {
            "device": {"follower": "rebot-rs", "profile_id": "rebot-rs", "dof": 6},
            "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
        }
        c_rs.get_schema.return_value = ObservationSchema.from_dict(
            {
                "dof": 6,
                "arm_dof": 6,
                "profile_id": "rebot-rs",
                "limits": [],
                "model_joint_map": bad_jm,
                "active_tool": {
                    "schema_version": 1,
                    "id": "default",
                    "is_stock": True,
                    "kind": "gripper",
                    "tcp_offset_m": [0.0, 0.0, 0.0],
                    "config_digest": "v1:" + "1" * 64,
                    "pack_digest": None,
                    "commissioning_required": False,
                },
            }
        )
        ctrl_rs = Controller(c_rs, MagicMock(), MagicMock(), auto_lease=False, allow_real_arm=True)
        assert ctrl_rs.get_state()["tcp"] is None
        rs_sess2 = MagicMock()
        rs_sess2.has_lease = True
        rs_sess2.lease_lost = None
        rs_sess2.closed_reason = None
        rs_sess2.latest_observation.return_value = _make_obs()
        ctrl_rs.session = rs_sess2
        with pytest.raises(mcp_mod.ToolFail) as rs_exc:
            ctrl_rs.move_to(0.25, 0.0, 0.25, None, 30.0, None, None, 0.05, None)
        assert rs_exc.value.code == "INVALID_ARGUMENT"


def test_r3_regressions_roundtrip_and_joint_map_conflict(tmp_path: Path):
    # 1. Manifest to_dict() round-trip preserves omitted tool_xml & tcp_site (and explicit zero)
    m1 = ToolManifest.from_dict({"id": "no_xml_zero", "kind": "gripper", "tcp_offset": [0.0, 0.0, 0.0]})
    d1 = m1.to_dict()
    assert "tool_xml" not in d1
    assert "tcp_site" not in d1
    m2 = ToolManifest.from_dict(d1)
    assert resolve_effective_tcp_offset(m1) == [0.0, 0.0, 0.0]
    assert resolve_effective_tcp_offset(m2) == [0.0, 0.0, 0.0]
    assert compute_tool_config_digest(m1, "b601dm") == compute_tool_config_digest(m2, "b601dm")

    # Non-stock omitting tcp_offset cannot compute digest or resolve offset
    m_omit = ToolManifest.from_dict({"id": "no_xml_omit", "kind": "gripper"})
    assert "tcp_offset" not in m_omit.to_dict()
    with pytest.raises(ValueError, match="non-stock tool 'no_xml_omit' must declare explicit tcp_offset"):
        resolve_effective_tcp_offset(m_omit)
    with pytest.raises(ValueError, match="non-stock tool 'no_xml_omit' must declare explicit tcp_offset"):
        compute_tool_config_digest(m_omit, "b601dm")

    # Bundle export round-trip with builtin soft_finray_gripper preserves TCP offset and digest identically
    finray_dir = resolve_builtin_path("tool", "soft_finray_gripper")
    assert finray_dir is not None
    finray_m = validate_tool_dir(finray_dir)
    finray_xml = (finray_dir / "tool.xml").read_text(encoding="utf-8")
    base_xml = (
        '<mujoco model="b601dm"><worldbody>'
        '<body name="end_link" pos="0 0 0.2">'
        '<geom name="palm" type="box" pos="-0.09 0 0" size="0.02 0.09 0.03"/>'
        '<body name="finger_left"/><body name="finger_right"/>'
        "</body>"
        '<body name="cube" pos="0.25 0 0.02"><freejoint/><geom type="box" size="0.02 0.02 0.02"/></body>'
        '</worldbody><equality><joint name="jaw_coupling"/></equality>'
        '<actuator><velocity name="m7" joint="finger_left"/></actuator></mujoco>'
    )
    bundle_dir = export_static_bundle(
        out_dir=tmp_path / "bundle_roundtrip",
        scene_id="default",
        tool_id="soft_finray_gripper",
        robot="b601dm",
        base_xml=base_xml,
        allow_fallback=True,
    )
    bundle_data = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    roundtripped_tm = ToolManifest.from_dict(bundle_data["tool_manifest"])
    assert resolve_effective_tcp_offset(roundtripped_tm, finray_xml) == resolve_effective_tcp_offset(
        finray_m, finray_xml
    )
    assert compute_tool_config_digest(roundtripped_tm, "b601dm", tool_xml=finray_xml) == compute_tool_config_digest(
        finray_m, "b601dm", tool_xml=finray_xml
    )

    # 4. M07: Conflicting current model_joint_map between safety_describe and observation/schema
    mcp_mod = pytest.importorskip("rebot_companion.mcp_server")
    Controller = mcp_mod.Controller
    home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, float(np.pi / 2), 0.0]
    map_a = _b601dm_joint_map()
    map_b = [{"sign": -1.0, "offset_rad": 0.2}] + map_a[1:]

    def _make_obs():
        obs = MagicMock()
        obs.safety_state = "Idle"
        obs.fault_reason = None
        obs.is_torqued = False
        obs.positions = list(home_joints)
        obs.commanded_positions = list(home_joints)
        obs.velocities = [0.0] * 7
        obs.torques = [0.0] * 7
        obs.temperatures = [25.0] * 7
        obs.fault = None
        obs.tcp = None
        obs.gripper = None
        obs.action = None
        obs.feedback_valid = True
        obs.epoch_id = 1
        obs.collision = None
        return obs

    def _schema_with_map(jm):
        return ObservationSchema.from_dict(
            {
                "dof": 7,
                "arm_dof": 6,
                "profile_id": "b601dm",
                "limits": [],
                "model_joint_map": jm,
                "active_tool": {
                    "schema_version": 1,
                    "id": "default",
                    "is_stock": True,
                    "kind": "gripper",
                    "tcp_offset_m": [0.0, 0.0, 0.0],
                    "config_digest": "v1:" + "1" * 64,
                    "pack_digest": None,
                    "commissioning_required": False,
                },
            }
        )

    c_conf = MagicMock()
    c_conf.get_observation.return_value = _make_obs()
    c_conf.get_sandbox_state.return_value = {"mode": "none"}
    c_conf.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7, "model_joint_map": map_a},
        "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
    }
    c_conf.get_schema.return_value = _schema_with_map(map_b)

    ctrl_conf = Controller(c_conf, MagicMock(), MagicMock(), auto_lease=False)
    assert ctrl_conf.get_state()["tcp"] is None
    assert ctrl_conf._host_fk_tcp(home_joints, probe=True) is None
    assert ctrl_conf.joint_map() is None
    assert ctrl_conf._joint_map is None

    sess_conf = MagicMock()
    sess_conf.has_lease = True
    sess_conf.lease_lost = None
    sess_conf.closed_reason = None
    sess_conf.latest_observation.return_value = _make_obs()
    ctrl_conf.session = sess_conf
    with pytest.raises(mcp_mod.ToolFail) as conf_exc:
        ctrl_conf.move_to(0.25, 0.0, 0.25, None, 30.0, None, None, 0.05, None)
    assert conf_exc.value.code == "INVALID_ARGUMENT"

    # Invalid describe model_joint_map vs valid schema map also refuses host FK & orientation completion
    c_conf.get_safety_describe.return_value = {
        "device": {
            "follower": "sim",
            "profile_id": "b601dm",
            "dof": 7,
            "model_joint_map": [{"sign": 2.0, "offset_rad": 0.0}] * 6,
        },
        "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
    }
    assert ctrl_conf.get_state()["tcp"] is None
    assert ctrl_conf.joint_map() is None
    with pytest.raises(mcp_mod.ToolFail) as inv_exc:
        ctrl_conf.move_to(0.25, 0.0, 0.25, None, 30.0, None, None, 0.05, None)
    assert inv_exc.value.code == "INVALID_ARGUMENT"

    # Recovery when both sources agree
    c_conf.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7, "model_joint_map": map_b},
        "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
    }
    assert ctrl_conf.get_state()["tcp"] is not None
    assert ctrl_conf.joint_map() is not None


def test_b1_m2_sdk_joint_map_fail_closed():
    # 7-slot model_joint_map with 2nd slot (index 1) = null MUST NOT shift slots 2..6 forward!
    null_slot_2 = [
        {"sign": 1.0, "offset_rad": 0.0},
        None,
        {"sign": 1.0, "offset_rad": 0.0},
        {"sign": 1.0, "offset_rad": 0.0},
        {"sign": 1.0, "offset_rad": 0.0},
        {"sign": 1.0, "offset_rad": -float(np.pi / 2)},
        {"sign": 1.0, "offset_rad": 0.0},
    ]
    null_slot_7 = _b601dm_joint_map() + [None]
    overflow_slot = _b601dm_joint_map()[:5] + [{"sign": 1.0, "offset_rad": 10**400}]

    for bad_map in (null_slot_2, null_slot_7, overflow_slot, "not-a-list"):
        assert kinematics.JointMap.from_schema({"model_joint_map": bad_map}) is None
        sch = ObservationSchema.from_dict(
            {
                "dof": 7,
                "arm_dof": 6,
                "profile_id": "b601dm",
                "limits": [],
                "model_joint_map": bad_map,
                "active_tool": {
                    "schema_version": 1,
                    "id": "default",
                    "is_stock": True,
                    "kind": "gripper",
                    "tcp_offset_m": [0.0, 0.0, 0.0],
                    "config_digest": "v1:" + "1" * 64,
                    "pack_digest": None,
                    "commissioning_required": False,
                },
            }
        )
        assert sch.model_joint_map == []
        assert kinematics.JointMap.from_schema(sch) is None


def test_b1_m2_null_and_overflow_model_joint_map_fail_closed():
    mcp_mod = pytest.importorskip("rebot_companion.mcp_server")
    Controller = mcp_mod.Controller
    home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, float(np.pi / 2), 0.0]

    null_slot_2 = [
        {"sign": 1.0, "offset_rad": 0.0},
        None,
        {"sign": 1.0, "offset_rad": 0.0},
        {"sign": 1.0, "offset_rad": 0.0},
        {"sign": 1.0, "offset_rad": 0.0},
        {"sign": 1.0, "offset_rad": -float(np.pi / 2)},
        {"sign": 1.0, "offset_rad": 0.0},
    ]
    overflow_slot = _b601dm_joint_map()[:5] + [{"sign": 1.0, "offset_rad": 10**400}]

    # End-to-end MCP get_state + move_to omitted orientation with 2nd slot = null: no motion sent!
    obs = MagicMock()
    obs.safety_state = "Armed"
    obs.fault_reason = None
    obs.is_torqued = True
    obs.positions = list(home_joints)
    obs.commanded_positions = list(home_joints)
    obs.velocities = [0.0] * 7
    obs.torques = [0.0] * 7
    obs.temperatures = [25.0] * 7
    obs.fault = None
    obs.tcp = None
    obs.gripper = None
    obs.action = None
    obs.feedback_valid = True
    obs.epoch_id = 1
    obs.collision = None

    for bad_map in (null_slot_2, overflow_slot):
        c = MagicMock()
        c.get_observation.return_value = obs
        c.get_sandbox_state.return_value = {"mode": "none"}
        c.get_safety_describe.return_value = {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
            "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
        }
        c.get_schema.return_value = ObservationSchema.from_dict(
            {
                "dof": 7,
                "arm_dof": 6,
                "profile_id": "b601dm",
                "limits": [],
                "model_joint_map": bad_map,
                "active_tool": {
                    "schema_version": 1,
                    "id": "default",
                    "is_stock": True,
                    "kind": "gripper",
                    "tcp_offset_m": [0.0, 0.0, 0.0],
                    "config_digest": "v1:" + "1" * 64,
                    "pack_digest": None,
                    "commissioning_required": False,
                },
            }
        )
        ctrl = Controller(c, MagicMock(), MagicMock(), auto_lease=False)
        assert ctrl._host_fk_tcp(home_joints, probe=True) is None
        assert ctrl.get_state()["tcp"] is None  # no crash on OverflowError either
        sess = MagicMock()
        sess.has_lease = True
        sess.lease_lost = None
        sess.closed_reason = None
        sess.latest_observation.return_value = obs
        ctrl.session = sess
        with pytest.raises(mcp_mod.ToolFail) as exc_info:
            ctrl.move_to(0.25, 0.0, 0.25, None, 30.0, None, None, 0.05, None)
        assert exc_info.value.code == "INVALID_ARGUMENT"
        sess.move_pose.assert_not_called()


def test_m1_safety_describe_dof_conflict_blocks_host_fk():
    mcp_mod = pytest.importorskip("rebot_companion.mcp_server")
    Controller = mcp_mod.Controller
    home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, float(np.pi / 2), 0.0]

    obs = MagicMock()
    obs.safety_state = "Armed"
    obs.fault_reason = None
    obs.is_torqued = True
    obs.positions = list(home_joints)
    obs.commanded_positions = list(home_joints)
    obs.velocities = [0.0] * 7
    obs.torques = [0.0] * 7
    obs.temperatures = [25.0] * 7
    obs.fault = None
    obs.tcp = None
    obs.gripper = None
    obs.action = None
    obs.feedback_valid = True
    obs.epoch_id = 1
    obs.collision = None

    b601_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": _b601dm_joint_map(),
            "active_tool": {
                "schema_version": 1,
                "id": "default",
                "is_stock": True,
                "kind": "gripper",
                "tcp_offset_m": [0.0, 0.0, 0.0],
                "config_digest": "v1:" + "1" * 64,
                "pack_digest": None,
                "commissioning_required": False,
            },
        }
    )

    for dev_desc in (
        {"follower": "so-arm101", "dof": 6},
        {"follower": "sim", "dof": 6},
        {"follower": "so-arm101"},
    ):
        c = MagicMock()
        c.get_observation.return_value = obs
        c.get_sandbox_state.return_value = {"mode": "none"}
        c.get_safety_describe.return_value = {
            "device": dev_desc,
            "active_tool": {"id": "default", "config_digest": "v1:" + "1" * 64},
        }
        c.get_schema.return_value = b601_schema
        ctrl = Controller(c, MagicMock(), MagicMock(), auto_lease=False, allow_real_arm=True)
        assert ctrl._host_fk_tcp(home_joints, probe=True) is None
        assert ctrl.get_state()["tcp"] is None
        sess = MagicMock()
        sess.has_lease = True
        sess.lease_lost = None
        sess.closed_reason = None
        sess.latest_observation.return_value = obs
        ctrl.session = sess
        with pytest.raises(mcp_mod.ToolFail) as exc_info:
            ctrl.move_to(0.25, 0.0, 0.25, None, 30.0, None, None, 0.05, None)
        assert exc_info.value.code == "INVALID_ARGUMENT"
        sess.move_pose.assert_not_called()


def test_m2_calibration_handles_missing_model_joint_map_without_attribute_error(tmp_path: Path):
    from rebot_companion.calibration import (
        CalibrationError,
        CalibrationSample,
        HandEyeCalibration,
        HandEyeResult,
        gripper_pose,
    )
    from rebot_companion.transforms import Transform

    legacy_schema = ObservationSchema.from_dict({"dof": 7, "arm_dof": 6, "profile_id": "b601dm", "limits": []})
    jm = kinematics.JointMap.from_schema(legacy_schema)
    assert jm is None

    joints = [0.0, 0.0, 0.0, 0.0, 0.0, float(np.pi / 2), 0.0]
    with pytest.raises(ValueError, match="joint_map"):
        kinematics.tcp_pose_from_joints(joints, joint_map=jm)  # type: ignore[arg-type]

    with pytest.raises(CalibrationError, match="joint_map"):
        gripper_pose(joints, joint_map=jm)

    res = HandEyeResult("eye_in_hand", Transform())
    with pytest.raises(CalibrationError, match="joint_map"):
        res.cam_to_base(joints, joint_map=jm)

    with pytest.raises(CalibrationError, match="joint_map"):
        CalibrationSample.from_dict(
            {"joints": joints, "p_base": [0.2, 0.0, 0.1], "p_cam": [0.0, 0.0, 0.3]}, joint_map=jm
        )

    samples_file = tmp_path / "web_samples.json"
    samples_file.write_text(
        json.dumps({"samples": [{"joints": joints, "p_base": [0.2, 0.0, 0.1], "p_cam": [0.0, 0.0, 0.3]}]}),
        encoding="utf-8",
    )
    with pytest.raises(CalibrationError, match="joint_map"):
        HandEyeCalibration.load_samples(samples_file, joint_map=jm)


def test_m4_m5_m6_m7_m1_m3_tool_digest_fallback_and_authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import tempfile

    from rebot_companion.tool_digest import _find_armd_bin

    # M4, M5, M6, m1 in pure-Python fallback
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")

        # M4: reject unknown robot profile and incompatible robots list
        with pytest.raises(ValueError, match="unknown robot"):
            compute_tool_config_digest({"id": "default", "kind": "gripper"}, "garbage")
        with pytest.raises(ValueError, match="not in supported robots"):
            compute_tool_config_digest(
                {"id": "so_tool", "kind": "gripper", "robots": ["so101"], "tcp_offset": [0.01, 0.0, 0.0]},
                "b601dm",
            )
        with pytest.raises(ValueError, match="unknown robot target"):
            compute_tool_config_digest(
                {"id": "bad_robots", "kind": "gripper", "robots": ["garbage"], "tcp_offset": [0.01, 0.0, 0.0]},
                "b601dm",
            )
        with pytest.raises(ValueError, match="no gripper joint"):
            compute_tool_config_digest(
                {"id": "rs_gripper", "kind": "gripper", "tcp_offset": [0.01, 0.0, 0.0]},
                "b601rs",
            )

        # M5: merged gripper_policy threshold check (single-field overrides vs b601dm baseline)
        with pytest.raises(ValueError, match="contact_torque_nm must be below max_close_torque_nm"):
            compute_tool_config_digest(
                {
                    "id": "bad_contact",
                    "kind": "gripper",
                    "tcp_offset": [0.01, 0.0, 0.0],
                    "armd": {"gripper_policy": {"contact_torque_nm": 9.0}},
                },
                "b601dm",
            )
        with pytest.raises(ValueError, match="contact_torque_nm must be below max_close_torque_nm"):
            compute_tool_config_digest(
                {
                    "id": "bad_cap",
                    "kind": "gripper",
                    "tcp_offset": [0.01, 0.0, 0.0],
                    "armd": {"gripper_policy": {"max_close_torque_nm": 0.1}},
                },
                "b601dm",
            )
        with pytest.raises(ValueError, match="contact_torque_nm must be below max_close_torque_nm"):
            compute_tool_config_digest(
                {
                    "id": "equal_torque",
                    "kind": "gripper",
                    "tcp_offset": [0.01, 0.0, 0.0],
                    "armd": {"gripper_policy": {"contact_torque_nm": 1.0}},
                },
                "b601dm",
            )

        # M6: strict serde-equivalent type & enum validation before defaults
        for bad_wire in (
            {"id": None, "kind": "gripper"},
            {"id": "custom", "kind": " GrIpPeR ", "tcp_offset": [0.01, 0.0, 0.0]},
            {"id": "custom", "kind": None, "tcp_offset": [0.01, 0.0, 0.0]},
            {"id": "custom", "kind": "gripper", "attach_body": " end_link ", "tcp_offset": [0.01, 0.0, 0.0]},
            {"id": "custom", "kind": "gripper", "attach_body": None, "tcp_offset": [0.01, 0.0, 0.0]},
            {"id": "custom", "kind": "gripper", "robots": None, "tcp_offset": [0.01, 0.0, 0.0]},
            {"id": "default", "kind": " GrIpPeR "},
        ):
            with pytest.raises(ValueError):
                compute_tool_config_digest(bad_wire, "b601dm")

        # m1: strict 0.30 m TCP norm limit (no +1e-12 slack)
        with pytest.raises(ValueError, match="0.30"):
            compute_tool_config_digest(
                {"id": "edge_tcp", "kind": "gripper", "tcp_offset": [0.3000000000009, 0.0, 0.0]},
                "b601dm",
            )
        assert compute_tool_config_digest(
            {"id": "exact_tcp", "kind": "gripper", "tcp_offset": [0.30, 0.0, 0.0]},
            "b601dm",
        ).startswith("v1:")

    # m3: NamedTemporaryFile cleanup if json.dump raises
    created_paths: list[str] = []
    real_ntf = tempfile.NamedTemporaryFile

    def _spy_ntf(*args, **kwargs):
        f = real_ntf(*args, **kwargs)
        created_paths.append(f.name)
        return f

    with monkeypatch.context() as mp:
        mp.setattr(tempfile, "NamedTemporaryFile", _spy_ntf)
        fake_armd = tmp_path / "armd"
        fake_armd.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_armd.chmod(0o755)
        mp.setenv("ARMD_BIN", str(fake_armd))
        with pytest.raises(TypeError):
            resolve_tool_config_via_armd({"id": "bad_json", "unserializable": object()}, "b601dm")
    assert len(created_paths) == 1
    assert not Path(created_paths[0]).exists()

    # M7: non-None resolved_gripper_policy (including {}) MUST NOT bypass Rust armd --tool-info
    if _find_armd_bin() is None:
        pytest.skip("armd binary not available for M7 Rust authority check")

    bad_contact = {
        "id": "bad_contact",
        "kind": "gripper",
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {"gripper_policy": {"contact_torque_nm": 9.0}},
    }
    with pytest.raises(ValueError):
        compute_tool_config_digest(bad_contact, "b601dm", resolved_gripper_policy={})
    with pytest.raises(ValueError, match="conflicts with authoritative"):
        compute_tool_config_digest(
            {"id": "default", "kind": "gripper"},
            "b601dm",
            resolved_gripper_policy={"closed_rad": -0.5},
        )
    assert compute_tool_config_digest(
        {"id": "default", "kind": "gripper"},
        "b601dm",
        resolved_gripper_policy={},
    ) == compute_tool_config_digest({"id": "default", "kind": "gripper"}, "b601dm")


def test_m8_m9_compose_mjcf_fallback_tcp_offset_and_single_tcp_site():
    import xml.etree.ElementTree as ET

    base_with_tcp = (
        '<mujoco model="b601dm"><worldbody>'
        '<body name="end_link" pos="0 0 0.2">'
        '<site name="tcp" pos="0 0 0" size="0.004"/>'
        '<body name="finger_left"/><body name="finger_right"/>'
        "</body></worldbody></mujoco>"
    )
    tool_with_tcp = (
        '<mujoco model="custom_tool"><worldbody>'
        '<site name="tcp" pos="0.99 0 0" size="0.002"/>'
        '<body name="custom_jaw"/>'
        "</worldbody></mujoco>"
    )

    # M8: non-stock without XML and non-stock preset without manifest must fail-closed
    with pytest.raises(ValueError, match="tcp_offset"):
        compose_mjcf_fallback(base_with_tcp, tool_manifest={"id": "custom"})
    with pytest.raises(ValueError, match="tool_manifest"):
        compose_mjcf_fallback(base_with_tcp, tool_preset="custom_preset", tool_xml=tool_with_tcp)
    with pytest.raises(ValueError, match="tcp_offset"):
        compose_mjcf_fallback(base_with_tcp, tool_manifest={"id": "custom"}, tool_xml=tool_with_tcp)

    # M9: base + tool both declare <site name="tcp"> -> output contains exactly ONE tcp site with resolved offset
    composed = compose_mjcf_fallback(
        base_with_tcp,
        tool_manifest={"id": "custom_tool", "kind": "gripper", "tcp_offset": [0.03, 0.0, 0.0]},
        tool_xml=tool_with_tcp,
    )
    root = ET.fromstring(composed)
    tcp_sites = [s for s in root.iter("site") if s.get("name") == "tcp"]
    assert len(tcp_sites) == 1
    assert tcp_sites[0].get("pos") == "0.03 0.0 0.0"
    assert any(b.get("name") == "custom_jaw" for b in root.iter("body"))


def test_sync_stream_contact_speed_and_unknown_top_key_rejection(monkeypatch: pytest.MonkeyPatch):
    expected_vectors = {
        ("screwdriver", "b601dm"): "v1:aefb51d8f5467427998f38b8f1ce85eb7fd0afdd1c0c5e7ca3535cd08f519359",
        ("wide_cup_gripper", "b601dm"): "v1:9577459e12b75789d546f3f28b832a2b40712e2eb96fa220c6ed50f8e91df240",
        ("suction", "b601dm"): "v1:dccc56b1decbec1ac6b9615c1fad7f0c88420478e8de158aefa80a0074c1cb8b",
    }
    for (tool_name, robot), expected_dig in expected_vectors.items():
        tool_dir = resolve_builtin_path("tool", tool_name)
        assert tool_dir is not None
        raw = json.loads((tool_dir / "tool.json").read_text(encoding="utf-8"))
        assert compute_tool_config_digest(raw, robot) == expected_dig
        with monkeypatch.context() as mp:
            mp.setenv("ARMD_BIN", "")
            assert compute_tool_config_digest(raw, robot) == expected_dig

    # Unknown top-level keys (deny_unknown_fields parity) rejected in fallback
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match="Unknown key"):
            compute_tool_config_digest(
                {
                    "id": "typo_manifest",
                    "kind": "gripper",
                    "tcp_offset": [0.01, 0.0, 0.0],
                    "armd_": {},
                },
                "b601dm",
            )


def test_r2_final_6_majors_and_1_minor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import importlib.util
    import types
    import xml.etree.ElementTree as ET

    from rebot_companion.calibration import HandEyeCalibration
    from rebot_companion.transforms import Transform

    # Major 1: string values in model_joint_map rejected without float() coercion
    str_map = [{"sign": "1", "offset_rad": "0"}] * 6
    str_offset_map = [{"sign": 1, "offset_rad": "0.0"}] * 6
    for bad_str_map in (str_map, str_offset_map):
        assert kinematics.JointMap.from_schema({"model_joint_map": bad_str_map}) is None
        sch = ObservationSchema.from_dict(
            {"dof": 7, "profile_id": "b601dm", "limits": [], "model_joint_map": bad_str_map}
        )
        assert sch.model_joint_map == []
        assert sch._has_model_joint_map is True
        assert kinematics.JointMap.from_schema(sch) is None

    # Major 2: examples/02_hand_eye_calib.py distinguishes omitted key vs malformed key and rejects empty profile_id
    ex_path = Path(__file__).resolve().parents[1] / "examples" / "02_hand_eye_calib.py"
    spec = importlib.util.spec_from_file_location("hand_eye_calib_ex", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, float(np.pi / 2), 0.0]
    obs = MagicMock()
    obs.joint_positions = list(home_joints)
    obs.velocities = [0.0] * 7
    marker = MagicMock()
    marker.id = 0
    marker.pose = Transform.from_translation_euler([0.0, 0.0, 0.3], 0.0, 0.0, 0.0)
    marker.reprojection_error = 0.0
    marker.corners = []
    cam = MagicMock()
    cam.trigger.return_value = [marker]
    args = types.SimpleNamespace(
        vel_threshold=0.05,
        trigger_wait_ms=100,
        marker_id=None,
        samples=tmp_path / "samples.json",
    )

    # Legacy B601-DM without model_joint_map key -> succeeds with fallback
    arm_legacy = MagicMock()
    arm_legacy.get_observation.return_value = obs
    arm_legacy.get_schema.return_value = ObservationSchema.from_dict({"dof": 7, "profile_id": "b601dm", "limits": []})
    calib_ok = HandEyeCalibration()
    msg_ok = ex_mod.capture(args, arm_legacy, cam, calib_ok, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
    assert msg_ok.startswith("captured #1")

    # Malformed model_joint_map (even on b601dm) or empty/None profile_id -> fail-closed rejected
    for bad_schema_dict in (
        {"dof": 7, "profile_id": "b601dm", "limits": [], "model_joint_map": str_map},
        {"dof": 7, "profile_id": "b601dm", "limits": [], "model_joint_map": []},
        {"dof": 7, "profile_id": "", "limits": []},
        {"dof": 7, "profile_id": None, "limits": []},
    ):
        arm_bad = MagicMock()
        arm_bad.get_observation.return_value = obs
        arm_bad.get_schema.return_value = ObservationSchema.from_dict(bad_schema_dict)
        calib_bad = HandEyeCalibration()
        msg_bad = ex_mod.capture(args, arm_bad, cam, calib_bad, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
        assert msg_bad.startswith("rejected:"), (bad_schema_dict, msg_bad)
        assert len(calib_bad.samples) == 0

    # Major 3: fallback validates all remaining top-level wire types matching Rust serde
    base_valid = {"id": "wire_check", "kind": "gripper", "tcp_offset": [0.01, 0.0, 0.0]}
    bad_top_fields = [
        {"motor_to_joint_scale": "1.0"},
        {"motor_to_joint_scale": True},
        {"replace_bodies": 123},
        {"replace_bodies": ["finger_left", 123]},
        {"replace_geoms": "palm"},
        {"replace_equalities": 42},
        {"replace_actuators": [None]},
        {"finger_geoms": False},
        {"io": False},
        {"assets": "bad"},
        {"tcp_site": 123},
        {"name": 123},
        {"version": None},
        {"description": False},
        {"driven_joint": 123},
        {"coupled_joint": 123},
        {"actuator": 123},
        {"suction_range_m": "0.02"},
    ]
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        for extra in bad_top_fields:
            with pytest.raises(ValueError):
                compute_tool_config_digest({**base_valid, **extra}, "b601dm")

    # Major 4: ToolManifest.from_dict rejects unknown top-level keys and non-exact kind immediately
    with pytest.raises(ValueError, match="Unknown key"):
        ToolManifest.from_dict({**base_valid, "armd_": {}})
    for bad_kind in (" GRIPPER ", "GRIPPER", None):
        with pytest.raises(ValueError, match="kind"):
            ToolManifest.from_dict({**base_valid, "kind": bad_kind})

    # Major 5: compose_mjcf_fallback without tool_xml applies tcp_offset or fails if base lacks tcp site
    base_with_tcp = (
        '<mujoco model="b601dm"><worldbody>'
        '<body name="end_link" pos="0 0 0.2"><site name="tcp" pos="0 0 0" size="0.004"/></body>'
        "</worldbody></mujoco>"
    )
    base_without_tcp = '<mujoco model="b601dm"><worldbody><body name="end_link" pos="0 0 0.2"/></worldbody></mujoco>'
    composed_no_xml = compose_mjcf_fallback(
        base_with_tcp,
        tool_manifest={"id": "offset_only_tool", "kind": "gripper", "tcp_offset": [0.03, 0.0, 0.0]},
    )
    root_no_xml = ET.fromstring(composed_no_xml)
    sites_no_xml = [s for s in root_no_xml.iter("site") if s.get("name") == "tcp"]
    assert len(sites_no_xml) == 1
    assert sites_no_xml[0].get("pos") == "0.03 0.0 0.0"

    with pytest.raises(ValueError, match='missing <site name="tcp">'):
        compose_mjcf_fallback(
            base_without_tcp,
            tool_manifest={"id": "offset_only_tool", "kind": "gripper", "tcp_offset": [0.03, 0.0, 0.0]},
        )

    # Major 6: tool_xml with <site name="tcp"> inside child body when base has no tcp site ->
    # moved directly under end_link
    tool_nested_tcp = (
        '<mujoco model="nested_tcp_tool"><worldbody>'
        '<body name="sub_body" pos="0.10 0 0"><site name="tcp" pos="0.99 0 0"/></body>'
        "</worldbody></mujoco>"
    )
    composed_nested = compose_mjcf_fallback(
        base_without_tcp,
        tool_manifest={"id": "nested_tcp_tool", "kind": "gripper", "tcp_offset": [0.03, 0.0, 0.0]},
        tool_xml=tool_nested_tcp,
    )
    root_nested = ET.fromstring(composed_nested)
    all_tcp = [s for s in root_nested.iter("site") if s.get("name") == "tcp"]
    assert len(all_tcp) == 1
    end_link_el = next(b for b in root_nested.iter("body") if b.get("name") == "end_link")
    sub_body_el = next(b for b in root_nested.iter("body") if b.get("name") == "sub_body")
    assert [s for s in sub_body_el.findall("site") if s.get("name") == "tcp"] == []
    end_tcp = [s for s in end_link_el.findall("site") if s.get("name") == "tcp"]
    assert len(end_tcp) == 1
    assert end_tcp[0].get("pos") == "0.03 0.0 0.0"

    # Minor 1: strict 0.30 m TCP norm limit (no 1e-12 slack) in ActiveTool and MCP _host_fk_tcp
    with pytest.raises(ValueError, match="0.30"):
        ActiveTool.from_dict(
            {
                "schema_version": 1,
                "id": "edge_tool",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.3000000000009, 0.0, 0.0],
                "config_digest": "v1:" + "a" * 64,
                "pack_digest": None,
                "commissioning_required": True,
            }
        )

    mcp_mod = pytest.importorskip("rebot_companion.mcp_server")
    c_m1 = MagicMock()
    c_m1.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
        "active_tool": {"id": "edge_tool", "config_digest": "v1:" + "a" * 64},
    }
    edge_sch = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": _b601dm_joint_map(),
        }
    )
    edge_sch.active_tool = ActiveTool(
        schema_version=1,
        id="edge_tool",
        is_stock=False,
        kind="gripper",
        tcp_offset_m=(0.3000000000009, 0.0, 0.0),
        config_digest="v1:" + "a" * 64,
        pack_digest=None,
        commissioning_required=True,
    )
    c_m1.get_schema.return_value = edge_sch
    ctrl_m1 = mcp_mod.Controller(c_m1, MagicMock(), MagicMock(), auto_lease=False)
    assert ctrl_m1._host_fk_tcp(home_joints, probe=True) is None


def test_r3_review_fixes_and_settle_ms_sync(monkeypatch: pytest.MonkeyPatch):
    import importlib.util
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from unittest.mock import MagicMock

    import numpy as np

    from rebot.client import ActiveTool
    from rebot_companion import calibration, kinematics
    from rebot_companion.calibration import HandEyeCalibration, HandEyeResult, Transform
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback
    from rebot_companion.scenes.spec import ToolManifest

    home_joints = [0.0, 0.2, 0.3, 0.0, 0.1, -0.2, 0.0]

    # M1: examples/02_hand_eye_calib.py rejects empty/non-B601 profile_id and dof/arm_dof mismatch before saving
    ex_path = Path(__file__).resolve().parents[1] / "examples" / "02_hand_eye_calib.py"
    spec = importlib.util.spec_from_file_location("ex_hand_eye_calib_r3", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    obs = MagicMock()
    obs.joint_positions = list(home_joints)
    obs.velocities = [0.0] * 7
    marker = MagicMock(
        id=0,
        pose=Transform.from_rot_trans(np.eye(3), np.array([0.0, 0.0, 0.4])),
        reprojection_error=0.1,
        corners=[],
    )
    cam = MagicMock()
    cam.trigger.return_value = [marker]
    args = MagicMock(
        vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=Path("/tmp/unused_r3_samples.json")
    )

    id_map = [{"sign": 1.0, "offset_rad": 0.0} for _ in range(6)]
    for bad_sch in (
        {"dof": 7, "profile_id": "", "model_joint_map": id_map, "limits": []},
        {"dof": 7, "profile_id": "so-arm101", "model_joint_map": id_map, "limits": []},
        {"dof": 7, "arm_dof": 5, "profile_id": "b601dm", "model_joint_map": id_map, "limits": []},
        {"dof": 6, "profile_id": "b601dm", "model_joint_map": id_map, "limits": []},
        {"dof": 7, "profile_id": "b601rs", "model_joint_map": id_map, "limits": []},
        {"dof": 5, "profile_id": "b601", "model_joint_map": id_map, "limits": []},
    ):
        arm_bad = MagicMock()
        arm_bad.get_observation.return_value = obs
        arm_bad.get_schema.return_value = bad_sch
        calib_bad = HandEyeCalibration()
        msg = ex_mod.capture(args, arm_bad, cam, calib_bad, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
        assert msg.startswith("rejected:"), (bad_sch, msg)
        assert len(calib_bad.samples) == 0

    # M2: calibration.gripper_pose(..., schema=rs_schema) prefers schema model_joint_map over default B601DM map
    rs_map = [{"sign": 1.0, "offset_rad": 0.0} for _ in range(5)] + [{"sign": 1.0, "offset_rad": -float(np.pi / 2)}]
    rs_schema = {
        "dof": 6,
        "arm_dof": 6,
        "profile_id": "rebot-rs",
        "model_joint_map": rs_map,
        "limits": [],
    }
    rs_joints = [0.0, 0.25, -0.3, 0.1, 0.2, 0.4]
    p_implicit = calibration.gripper_pose(rs_joints, schema=rs_schema)
    p_explicit_none = calibration.gripper_pose(rs_joints, joint_map=None, schema=rs_schema)
    assert np.allclose(p_implicit.matrix, p_explicit_none.matrix, atol=1e-12)
    p_b601dm = calibration.gripper_pose(rs_joints, joint_map=kinematics.B601DM_JOINT_MAP)
    assert not np.allclose(p_implicit.matrix, p_b601dm.matrix, atol=1e-4)

    he_res = HandEyeResult(
        setup="eye_in_hand",
        transform=Transform.from_rot_trans(np.eye(3), np.array([0.05, 0.0, 0.02])),
    )
    assert np.allclose(
        he_res.cam_to_base(rs_joints, schema=rs_schema).matrix,
        he_res.cam_to_base(rs_joints, joint_map=None, schema=rs_schema).matrix,
        atol=1e-12,
    )
    with pytest.raises(calibration.CalibrationError):
        calibration.gripper_pose(rs_joints, schema={"dof": 7, "profile_id": "b601dm", "limits": []})

    # M4: io and assets match Rust Vec<serde_json::Value> (non-dict items allowed, parity with armd --tool-info)
    vec_val_manifest = {
        "id": "vec_val_tool",
        "kind": "suction",
        "tcp_offset": [0.01, 0.0, 0.0],
        "io": ["not_a_dict"],
        "assets": [1],
    }
    armd_dig = compute_tool_config_digest(vec_val_manifest, "b601dm")
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        py_dig = compute_tool_config_digest(vec_val_manifest, "b601dm")
    assert py_dig == armd_dig

    # M5: ToolManifest.from_dict rejects whitespace/empty attach_body
    for bad_attach in ("   ", ""):
        with pytest.raises(ValueError, match="attach_body"):
            ToolManifest.from_dict(
                {"id": "ws_attach", "kind": "gripper", "attach_body": bad_attach, "tcp_offset": [0.01, 0.0, 0.0]}
            )

    # M6: compose_mjcf_fallback requires attach_body, cleans misplaced tcp sites, accumulates base tcp pos+rot
    base_no_end_link = '<mujoco model="bad"><worldbody><body name="link5"/></worldbody></mujoco>'
    with pytest.raises(ValueError, match="end_link"):
        compose_mjcf_fallback(
            base_no_end_link,
            tool_manifest={"id": "no_end", "kind": "gripper", "tcp_offset": [0.03, 0.0, 0.0]},
        )

    base_no_tcp = '<mujoco model="no_tcp"><worldbody><body name="end_link" pos="0 0 0.2"/></worldbody></mujoco>'
    with pytest.raises(ValueError, match='missing <site name="tcp">'):
        compose_mjcf_fallback(
            base_no_tcp,
            tool_manifest={"id": "no_xml_no_tcp", "kind": "gripper", "tcp_offset": [0.03, 0.0, 0.0]},
        )

    composed_no_tcp_xml = compose_mjcf_fallback(
        base_no_tcp,
        tool_manifest={"id": "with_xml_no_tcp", "kind": "gripper", "tcp_offset": [0.03, 0.0, 0.0]},
        tool_xml='<mujoco model="t"><worldbody><geom name="p" type="box" size="0.01 0.01 0.01"/></worldbody></mujoco>',
    )
    root_mis = ET.fromstring(composed_no_tcp_xml)
    mis_sites = [s for s in root_mis.iter("site") if s.get("name") == "tcp"]
    assert len(mis_sites) == 1
    mis_end = next(b for b in root_mis.iter("body") if b.get("name") == "end_link")
    assert mis_sites[0] in mis_end.findall("site")
    assert mis_sites[0].get("pos") == "0.03 0.0 0.0"

    base_extra_tcp = (
        '<mujoco model="extra_tcp"><worldbody>'
        '<body name="end_link" pos="0 0 0.2"><site name="tcp" pos="0 0 0"/></body>'
        '<body name="other"><site name="tcp" pos="9 9 9"/></body>'
        "</worldbody></mujoco>"
    )
    root_extra = ET.fromstring(
        compose_mjcf_fallback(
            base_extra_tcp,
            tool_manifest={"id": "clean_extra", "kind": "gripper", "tcp_offset": [0.03, 0.0, 0.0]},
        )
    )
    extra_sites = [s for s in root_extra.iter("site") if s.get("name") == "tcp"]
    assert len(extra_sites) == 1
    assert extra_sites[0].get("pos") == "0.03 0.0 0.0"

    # SO-101 style base tcp site with non-zero pos + 180 deg X quat rotation: p_base + R_site * tcp_offset
    so101_base = (
        '<mujoco model="so101"><worldbody>'
        '<body name="end_link" pos="0 0 0.1">'
        '<site name="tcp" pos="0 0 -0.1" quat="0 1 0 0" size="0.004"/>'
        "</body></worldbody></mujoco>"
    )
    composed_so = compose_mjcf_fallback(
        so101_base,
        tool_manifest={"id": "so_tip", "kind": "suction", "tcp_offset": [0.01, 0.02, 0.03]},
    )
    root_so = ET.fromstring(composed_so)
    so_site = next(s for s in root_so.iter("site") if s.get("name") == "tcp")
    so_pos = [float(x) for x in so_site.get("pos", "").split()]
    # R(quat=[0,1,0,0]) = diag(1, -1, -1) => [0,0,-0.1] + [0.01, -0.02, -0.03] = [0.01, -0.02, -0.13]
    assert np.allclose(so_pos, [0.01, -0.02, -0.13], atol=1e-9)

    # M7: ToolManifest omits default robots so unrestricted suction works on so101
    suction_tm = ToolManifest.from_dict({"id": "suction", "kind": "suction", "tcp_offset": [0.0, 0.0, 0.0]})
    assert suction_tm.robots == []
    assert "robots" not in suction_tm.to_dict()
    assert compute_tool_config_digest(suction_tm, "so101").startswith("v1:")

    # Minor 1: 1-ULP sum vs direct x*x+y*y+z*z parity vector (> 0.30 m in IEEE-754)
    ulp_vec = [0.12563852293919395, 0.23291785901020606, 0.14129484246694715]
    with pytest.raises(ValueError, match="0.30"):
        ActiveTool.from_dict(
            {
                "schema_version": 1,
                "id": "ulp_tool",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": ulp_vec,
                "config_digest": "v1:" + "a" * 64,
                "pack_digest": None,
                "commissioning_required": True,
            }
        )
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match="0.30"):
            compute_tool_config_digest({"id": "ulp_tool", "kind": "gripper", "tcp_offset": ulp_vec}, "b601dm")

    # Minor 2: ActiveTool.from_dict strict integer schema_version and numeric tcp_offset_m
    for bad_sv in ("1", 1.0, True):
        with pytest.raises(ValueError, match="schema_version"):
            ActiveTool.from_dict(
                {
                    "schema_version": bad_sv,
                    "id": "default",
                    "is_stock": True,
                    "kind": "gripper",
                    "commissioning_required": False,
                    "tcp_offset_m": [0.0, 0.0, 0.0],
                    "config_digest": "v1:" + "0" * 64,
                }
            )
    for bad_off in (["0.1", 0.0, 0.0], [True, 0.0, 0.0]):
        with pytest.raises(ValueError, match="tcp_offset_m"):
            ActiveTool.from_dict(
                {
                    "schema_version": 1,
                    "id": "default",
                    "is_stock": True,
                    "kind": "gripper",
                    "commissioning_required": False,
                    "tcp_offset_m": bad_off,
                    "config_digest": "v1:" + "0" * 64,
                }
            )

    # Minor 3: ToolManifest.from_dict tool id allows dots/leading _/-, rejects '.' and '..'
    for ok_id in ("pad.v2", "_tool", "-tool"):
        tm_ok = ToolManifest.from_dict({"id": ok_id, "kind": "gripper", "tcp_offset": [0.01, 0.0, 0.0]})
        assert tm_ok.id == ok_id
    for bad_id in (".", ".."):
        with pytest.raises(ValueError, match="Invalid tool id"):
            ToolManifest.from_dict({"id": bad_id, "kind": "gripper", "tcp_offset": [0.01, 0.0, 0.0]})

    # settle_ms canonical sensitivity & bounds in fallback
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        gp_base = _b601dm_baseline_gripper_policy()
        d300 = compute_tool_config_digest(
            {"id": "default", "kind": "gripper"}, "b601dm", resolved_gripper_policy=gp_base
        )
        d600 = compute_tool_config_digest(
            {"id": "default", "kind": "gripper"},
            "b601dm",
            resolved_gripper_policy={**gp_base, "settle_ms": 600},
        )
        assert d300 != d600
        for bad_settle in (0, 5001, True, -1, "300"):
            with pytest.raises(ValueError, match="settle_ms"):
                compute_tool_config_digest(
                    {"id": "default", "kind": "gripper"},
                    "b601dm",
                    resolved_gripper_policy={**gp_base, "settle_ms": bad_settle},
                )


def test_r3_r4_mcp_host_fk_guards():
    from rebot.client import ActiveTool, ArmObservation, ObservationSchema

    mcp_mod = pytest.importorskip("rebot_companion.mcp_server")
    home_joints = [0.0, 0.2, 0.3, 0.0, 0.1, -0.2, 0.0]

    valid_sch = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "orientation_dof": 3,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": _b601dm_joint_map(),
            "active_tool": {
                "schema_version": 1,
                "id": "default",
                "is_stock": True,
                "kind": "gripper",
                "tcp_offset_m": [0.0, 0.0, 0.0],
                "config_digest": "v1:" + "0" * 64,
                "pack_digest": None,
                "commissioning_required": False,
            },
        }
    )

    # R3 M3 + R4 M4: malformed or conflicting safety_describe tool/device fields fail closed
    for bad_describe in (
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7, "model_joint_map": None},
            "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
        },
        {
            "device": {"follower": "sim", "profile_id": [], "dof": 7},
            "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
        },
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": None},
            "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
        },
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
            "active_tool": {"id": [], "config_digest": 42},
        },
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
            "active_tool": None,
        },
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
            "active_tool": {},
        },
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7, "tool_id": []},
            "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
        },
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7, "tool_config_digest": 42},
            "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
        },
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7, "tool_id": "other"},
            "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
        },
    ):
        c_m = MagicMock()
        c_m.get_safety_describe.return_value = bad_describe
        c_m.get_schema.return_value = valid_sch
        ctrl_m = mcp_mod.Controller(c_m, MagicMock(), MagicMock(), auto_lease=False)
        assert ctrl_m._host_fk_tcp(home_joints, probe=True) is None, bad_describe

        sess_m = MagicMock()
        sess_m.has_lease = True
        sess_m.lease_lost = None
        sess_m.closed_reason = None
        sess_m.latest_observation.return_value = ArmObservation.from_dict(
            {"timestamp": 1.0, "positions": list(home_joints), "velocities": [0.0] * 7}
        )
        ctrl_m.session = sess_m
        with pytest.raises(mcp_mod.ToolFail, match="current TCP orientation unavailable"):
            ctrl_m.move_to(0.25, 0.0, 0.15, 0.0, None, None, None, None, None)
        sess_m.move_to.assert_not_called()

    # R4 M3: profile/DOF mismatch in _host_fk_tcp (b601dm with dof=6, b601rs with dof=7)
    for prof, bad_dof in (("b601dm", 6), ("b601rs", 7)):
        c_dof = MagicMock()
        c_dof.get_safety_describe.return_value = {
            "device": {"follower": "sim", "profile_id": prof, "dof": bad_dof},
            "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
        }
        bad_dof_sch = ObservationSchema.from_dict(
            {
                "dof": bad_dof,
                "arm_dof": 6,
                "profile_id": prof,
                "limits": [],
                "model_joint_map": _b601dm_joint_map(),
                "active_tool": {
                    "schema_version": 1,
                    "id": "default",
                    "is_stock": True,
                    "kind": "gripper",
                    "tcp_offset_m": [0.0, 0.0, 0.0],
                    "config_digest": "v1:" + "0" * 64,
                    "pack_digest": None,
                    "commissioning_required": False,
                },
            }
        )
        c_dof.get_schema.return_value = bad_dof_sch
        ctrl_dof = mcp_mod.Controller(c_dof, MagicMock(), MagicMock(), auto_lease=False)
        assert ctrl_dof._host_fk_tcp(home_joints, probe=True) is None, (prof, bad_dof)

    # R3 m1: 1-ULP vector > 0.30 m rejected in MCP _host_fk_tcp
    ulp_vec = [0.12563852293919395, 0.23291785901020606, 0.14129484246694715]
    c_ulp = MagicMock()
    c_ulp.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
        "active_tool": {"id": "ulp_tool", "config_digest": "v1:" + "a" * 64},
    }
    ulp_sch = ObservationSchema.from_dict(
        {"dof": 7, "arm_dof": 6, "profile_id": "b601dm", "limits": [], "model_joint_map": _b601dm_joint_map()}
    )
    ulp_sch.active_tool = ActiveTool(
        schema_version=1,
        id="ulp_tool",
        is_stock=False,
        kind="gripper",
        tcp_offset_m=tuple(ulp_vec),
        config_digest="v1:" + "a" * 64,
        pack_digest=None,
        commissioning_required=True,
    )
    c_ulp.get_schema.return_value = ulp_sch
    ctrl_ulp = mcp_mod.Controller(c_ulp, MagicMock(), MagicMock(), auto_lease=False)
    assert ctrl_ulp._host_fk_tcp(home_joints, probe=True) is None


def test_r4_review_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import importlib.util
    import xml.etree.ElementTree as ET

    from rebot_companion import kinematics
    from rebot_companion.calibration import HandEyeCalibration, Transform
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback
    from rebot_companion.scenes.spec import ToolManifest, scaffold_pack

    # M1: ObservationSchema.from_dict requires strict int for dof and arm_dof
    for bad_dof in (7.9, True, "7"):
        with pytest.raises(ValueError, match="dof"):
            ObservationSchema.from_dict({"dof": bad_dof, "limits": []})
    for bad_arm_dof in (6.9, False, "6"):
        with pytest.raises(ValueError, match="arm_dof"):
            ObservationSchema.from_dict({"dof": 7, "arm_dof": bad_arm_dof, "limits": []})

    # M2 + m1: examples/02_hand_eye_calib.py pre-checks schema before camera trigger and
    # requires >=6 joints on both reads
    ex_path = Path(__file__).resolve().parents[1] / "examples" / "02_hand_eye_calib.py"
    spec = importlib.util.spec_from_file_location("ex_hand_eye_calib_r4", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    args = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=tmp_path / "samples.json")
    cam_pre = MagicMock()
    arm_pre = MagicMock()
    arm_pre.get_schema.return_value = {"dof": 7, "profile_id": "so-arm101", "limits": []}
    msg_pre = ex_mod.capture(
        args, arm_pre, cam_pre, HandEyeCalibration(), kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET
    )
    assert msg_pre.startswith("rejected:")
    arm_pre.get_observation.assert_not_called()
    cam_pre.trigger.assert_not_called()

    valid_b601_schema = {"dof": 7, "profile_id": "b601dm", "model_joint_map": _b601dm_joint_map(), "limits": []}
    marker = MagicMock(
        id=0,
        pose=Transform.from_rot_trans(np.eye(3), np.array([0.0, 0.0, 0.4])),
        reprojection_error=0.1,
        corners=[],
    )
    # Reject <6 joints on first read
    obs4 = MagicMock(joint_positions=[0.0, 0.1, 0.2, 0.3], velocities=[0.0] * 4)
    arm_4 = MagicMock()
    arm_4.get_schema.return_value = valid_b601_schema
    arm_4.get_observation.return_value = obs4
    cam_4 = MagicMock()
    msg_4 = ex_mod.capture(args, arm_4, cam_4, HandEyeCalibration(), kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
    assert msg_4.startswith("rejected:") and "< 6" in msg_4
    cam_4.trigger.assert_not_called()

    # Reject <6 joints on second read
    obs7 = MagicMock(joint_positions=[0.0, 0.1, 0.2, 0.3, 0.0, 1.57, 0.0], velocities=[0.0] * 7)
    arm_second4 = MagicMock()
    arm_second4.get_schema.return_value = valid_b601_schema
    arm_second4.get_observation.side_effect = [obs7, obs4]
    cam_second4 = MagicMock()
    cam_second4.trigger.return_value = [marker]
    calib_s4 = HandEyeCalibration()
    msg_s4 = ex_mod.capture(
        args, arm_second4, cam_second4, calib_s4, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET
    )
    assert msg_s4.startswith("rejected:") and "< 6" in msg_s4
    assert len(calib_s4.samples) == 0

    with pytest.raises(ValueError, match="at least 6"):
        kinematics.B601DM_JOINT_MAP.to_model([0.0, 0.1, 0.2, 0.3])

    # M5: compose_mjcf_fallback respects <compiler angle="degree|radian" eulerseq="..."/> for site euler
    base_deg = (
        '<mujoco model="deg"><compiler angle="degree"/><worldbody>'
        '<body name="end_link"><site name="tcp" pos="0 0 0" euler="0 0 90"/></body>'
        "</worldbody></mujoco>"
    )
    comp_deg = compose_mjcf_fallback(
        base_deg, tool_manifest={"id": "rot_tip", "kind": "suction", "tcp_offset": [0.1, 0.0, 0.0]}
    )
    site_deg = next(s for s in ET.fromstring(comp_deg).iter("site") if s.get("name") == "tcp")
    assert np.allclose([float(v) for v in site_deg.get("pos", "").split()], [0.0, 0.1, 0.0], atol=1e-9)

    base_bad_seq = (
        '<mujoco model="badseq"><compiler angle="degree" eulerseq="bad"/><worldbody>'
        '<body name="end_link"><site name="tcp" pos="0 0 0" euler="0 0 90"/></body>'
        "</worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="eulerseq"):
        compose_mjcf_fallback(
            base_bad_seq, tool_manifest={"id": "rot_tip", "kind": "suction", "tcp_offset": [0.1, 0.0, 0.0]}
        )

    # M6: compose_mjcf_fallback re-validates directly constructed ToolManifest objects
    bad_tm = ToolManifest(id="direct_bad", name="Bad", attach_body="link5", tcp_offset=[0.01, 0.0, 0.0])
    with pytest.raises(ValueError, match="attach_body"):
        compose_mjcf_fallback(
            (
                '<mujoco model="b"><worldbody><body name="end_link">'
                '<site name="tcp" pos="0 0 0"/></body></worldbody></mujoco>'
            ),
            tool_manifest=bad_tm,
        )

    # M7: scene_world_xml injecting <body name="end_link"> cannot spoof missing robot end_link
    with pytest.raises(ValueError, match="end_link"):
        compose_mjcf_fallback(
            '<mujoco model="no_end"><worldbody><body name="link5"/></worldbody></mujoco>',
            scene_world_xml=(
                '<mujoco><worldbody><body name="end_link"><site name="tcp" pos="0 0 0"/></body></worldbody></mujoco>'
            ),
            tool_manifest={"id": "spoof_test", "kind": "suction", "tcp_offset": [0.01, 0.0, 0.0]},
        )

    # M8: custom tcp_site declared in manifest is stripped from tool XML alongside tcp
    comp_tip = compose_mjcf_fallback(
        (
            '<mujoco model="base"><worldbody><body name="end_link">'
            '<site name="tcp" pos="0 0 0"/></body></worldbody></mujoco>'
        ),
        tool_manifest={"id": "tip_tool", "kind": "suction", "tcp_site": "tip", "tcp_offset": [0.02, 0.0, 0.0]},
        tool_xml=(
            '<mujoco model="t"><worldbody><site name="tip" pos="0.02 0 0"/>'
            '<geom name="g" type="box" size="0.01 0.01 0.01"/></worldbody></mujoco>'
        ),
    )
    tip_sites = [s for s in ET.fromstring(comp_tip).iter("site") if s.get("name") == "tip"]
    assert tip_sites == []

    # M9 + m2: scaffold_pack validates pack_id (rejecting 'default' before overwrite, allowing 'pad.v2')
    sc_dir = tmp_path / "existing_tool"
    sc_dir.mkdir()
    (sc_dir / "tool.json").write_text('{"keep": true}', encoding="utf-8")
    (sc_dir / "tool.xml").write_text("<keep/>", encoding="utf-8")
    with pytest.raises(ValueError, match="default"):
        scaffold_pack(sc_dir, kind="tool", pack_id="default", overwrite=True)
    assert (sc_dir / "tool.json").read_text(encoding="utf-8") == '{"keep": true}'
    assert (sc_dir / "tool.xml").read_text(encoding="utf-8") == "<keep/>"
    v2_dir = scaffold_pack(tmp_path / "pad_v2", kind="tool", pack_id="pad.v2")
    assert json.loads((v2_dir / "tool.json").read_text(encoding="utf-8"))["id"] == "pad.v2"

    # M10: id="default" rejects empty-string tcp_site, driven_joint, coupled_joint, actuator
    for bad_key in ("tcp_site", "driven_joint", "coupled_joint", "actuator"):
        with monkeypatch.context() as mp:
            mp.setenv("ARMD_BIN", "")
            with pytest.raises(ValueError, match="default"):
                compute_tool_config_digest({"id": "default", "kind": "gripper", bad_key: ""}, "b601dm")

    # M11 + R5 m5: Rust f32 narrowing parity explicitly tested via resolve_tool_config_via_armd vs Python fallback
    from rebot_companion.tool_digest import _find_armd_bin

    if _find_armd_bin() is None:
        pytest.skip("armd binary not available for Rust --tool-info parity verification")

    sq_ok_manifest = {
        "id": "f32_sq_ok",
        "kind": "gripper",
        "robots": ["b601dm"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {"gripper_policy": {"squeeze_rad": 0.500000001}},
    }
    armd_sq = resolve_tool_config_via_armd(sq_ok_manifest, "b601dm")["config_digest"]
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        py_sq = compute_tool_config_digest(sq_ok_manifest, "b601dm")
    assert py_sq == armd_sq

    ct_bad_manifest = {
        "id": "f32_ct_bad",
        "kind": "gripper",
        "robots": ["b601dm"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {"gripper_policy": {"contact_torque_nm": 0.999999999, "max_close_torque_nm": 1.0}},
    }
    with pytest.raises(ValueError):
        resolve_tool_config_via_armd(ct_bad_manifest, "b601dm")
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match="contact_torque_nm"):
            compute_tool_config_digest(ct_bad_manifest, "b601dm")


def test_r5_review_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import xml.etree.ElementTree as ET

    from rebot_companion import calibration
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback
    from rebot_companion.scenes.spec import ToolManifest, scaffold_pack
    from rebot_companion.tool_digest import _find_armd_bin

    # M4: calibration.gripper_pose enforces B601-DM dof=7 and B601-RS dof=6
    id_map = [{"sign": 1.0, "offset_rad": 0.0} for _ in range(6)]
    for bad_prof, bad_dof in (("b601dm", 6), ("b601rs", 7)):
        with pytest.raises(ValueError, match="dof"):
            calibration.gripper_pose(
                [0.0] * 6,
                schema={
                    "dof": bad_dof,
                    "arm_dof": 6,
                    "profile_id": bad_prof,
                    "model_joint_map": id_map,
                    "limits": [],
                },
            )

    # M5 + m1: MJCF <default class="..."> site inheritance & mixed-case eulerseq
    base_cls = (
        '<mujoco model="cls"><compiler angle="degree"/>'
        '<default><default class="tcp_cls"><site pos="0.1 0 0" euler="0 0 90"/></default></default>'
        '<worldbody><body name="end_link"><site name="tcp" class="tcp_cls"/></body></worldbody>'
        "</mujoco>"
    )
    comp_cls = compose_mjcf_fallback(
        base_cls, tool_manifest={"id": "cls_tip", "kind": "suction", "tcp_offset": [0.05, 0.0, 0.0]}
    )
    cls_site = next(s for s in ET.fromstring(comp_cls).iter("site") if s.get("name") == "tcp")
    assert np.allclose([float(v) for v in cls_site.get("pos", "").split()], [0.1, 0.05, 0.0], atol=1e-9)

    base_unknown_cls = (
        '<mujoco model="ucls"><worldbody>'
        '<body name="end_link"><site name="tcp" class="missing_cls"/></body>'
        "</worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="missing_cls"):
        compose_mjcf_fallback(
            base_unknown_cls, tool_manifest={"id": "ucls_tip", "kind": "suction", "tcp_offset": [0.01, 0.0, 0.0]}
        )

    # Mixed-case eulerseq="xYz" (extrinsic Y by 90 deg rotates [0.1, 0, 0] -> [0, 0, -0.1])
    base_mixed_seq = (
        '<mujoco model="mixed"><compiler angle="degree" eulerseq="xYz"/><worldbody>'
        '<body name="end_link"><site name="tcp" pos="0 0 0" euler="0 90 0"/></body>'
        "</worldbody></mujoco>"
    )
    comp_mixed = compose_mjcf_fallback(
        base_mixed_seq, tool_manifest={"id": "mix_tip", "kind": "suction", "tcp_offset": [0.1, 0.0, 0.0]}
    )
    mixed_site = next(s for s in ET.fromstring(comp_mixed).iter("site") if s.get("name") == "tcp")
    assert np.allclose([float(v) for v in mixed_site.get("pos", "").split()], [0.0, 0.0, -0.1], atol=1e-9)

    # M6: replace_bodies containing attach_body or an ancestor body fails closed
    base_anc = (
        '<mujoco model="anc"><worldbody>'
        '<body name="link5"><body name="end_link"><site name="tcp" pos="0 0 0"/></body></body>'
        "</worldbody></mujoco>"
    )
    for bad_rep in (["link5"], ["end_link"]):
        with pytest.raises(ValueError, match="replace_bodies"):
            compose_mjcf_fallback(
                base_anc,
                tool_manifest={
                    "id": "bad_rep_tool",
                    "kind": "suction",
                    "tcp_offset": [0.01, 0.0, 0.0],
                    "replace_bodies": bad_rep,
                },
                tool_xml='<mujoco><worldbody><geom name="g" type="box" size="0.01 0.01 0.01"/></worldbody></mujoco>',
            )

    # M7: All builtin tool.xml files use angle-unit-independent quats (no bare euler), preserving expected rotations
    for tool_name in ("soft_finray_gripper", "wide_cup_gripper", "screwdriver", "suction"):
        tdir = resolve_builtin_path("tool", tool_name)
        assert tdir is not None
        xml_root = ET.fromstring((tdir / "tool.xml").read_text(encoding="utf-8"))
        for elem in xml_root.iter():
            assert elem.get("euler") is None, (tool_name, elem.tag, elem.get("name"), elem.get("euler"))

    drv_xml = ET.fromstring((resolve_builtin_path("tool", "screwdriver") / "tool.xml").read_text(encoding="utf-8"))
    drv_bit = next(g for g in drv_xml.iter("geom") if g.get("name") == "driver_bit")
    w, x, y, z = (float(v) for v in drv_bit.get("quat", "").split())
    # Ry(90 deg) maps Z axis [0, 0, 1] -> X axis [1, 0, 0]
    r_z_col = [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)]
    assert np.allclose(r_z_col, [1.0, 0.0, 0.0], atol=1e-9)

    cup_xml = ET.fromstring((resolve_builtin_path("tool", "wide_cup_gripper") / "tool.xml").read_text(encoding="utf-8"))
    chord_lr = next(g for g in cup_xml.iter("geom") if g.get("name") == "cup_chord_lr")
    cw, cx, cy, cz = (float(v) for v in chord_lr.get("quat", "").split())
    # Rz(+45 deg) maps X axis [1, 0, 0] -> [cos45, sin45, 0]
    r_x_col = [1.0 - 2.0 * (cy * cy + cz * cz), 2.0 * (cx * cy + cz * cw), 2.0 * (cx * cz - cy * cw)]
    assert np.allclose(r_x_col, [np.sqrt(0.5), np.sqrt(0.5), 0.0], atol=1e-9)

    # M8 + m3: scaffold_pack pre-checks directory collisions, rolls back on write failure,
    # and avoids stripping explicit pack_id
    dir_col = tmp_path / "dir_collision"
    dir_col.mkdir()
    (dir_col / "tool.json").write_text('{"preserved": true}', encoding="utf-8")
    (dir_col / "tool.xml").mkdir()
    with pytest.raises(IsADirectoryError):
        scaffold_pack(dir_col, kind="tool", pack_id="good_id", overwrite=True)
    assert (dir_col / "tool.json").read_text(encoding="utf-8") == '{"preserved": true}'

    for bad_explicit_id in ("", " pad.v2 "):
        with pytest.raises(ValueError, match="Invalid pack id"):
            scaffold_pack(tmp_path / "bad_id_dir", kind="tool", pack_id=bad_explicit_id)

    # m2: directly constructed ToolManifest rejects string replace_bodies in to_dict()
    with pytest.raises(ValueError, match="replace_bodies"):
        ToolManifest(id="bad_seq", name="Bad", replace_bodies="arm", tcp_offset=[0.01, 0.0, 0.0]).to_dict()  # type: ignore[arg-type]

    # M9: f32 jaw_opening_nominal monotonicity & f32 open-closed span parity with Rust armd --tool-info
    non_mono_f32_manifest = {
        "id": "jaw_f32_non_mono",
        "kind": "gripper",
        "robots": ["b601dm"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {
            "gripper_policy": {
                "jaw_opening_nominal": [[-5.7, 0.08], [-5.6999989, 0.07], [0.0, 0.0]],
            }
        },
    }
    span_edge_manifest = {
        "id": "span_f32_edge",
        "kind": "gripper",
        "robots": ["b601dm"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {
            "gripper_policy": {"closed_rad": 1e-9, "open_rad": 0.1},
            "grasp": {"max_grasp_width_m": 0.0},
        },
    }
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match="monotonic"):
            compute_tool_config_digest(non_mono_f32_manifest, "b601dm")
        py_span_dig = compute_tool_config_digest(span_edge_manifest, "b601dm")

    if _find_armd_bin() is None:
        pytest.skip("armd binary not available for Rust --tool-info f32 jaw/span parity")
    with pytest.raises(ValueError):
        resolve_tool_config_via_armd(non_mono_f32_manifest, "b601dm")
    assert py_span_dig == resolve_tool_config_via_armd(span_edge_manifest, "b601dm")["config_digest"]


def test_r5_mcp_guards():
    from rebot.client import ObservationSchema

    mcp_mod = pytest.importorskip("rebot_companion.mcp_server")
    home_joints = [0.0, 0.2, 0.3, 0.0, 0.1, -0.2, 0.0]

    valid_sch = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "orientation_dof": 3,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": _b601dm_joint_map(),
            "active_tool": {
                "schema_version": 1,
                "id": "default",
                "is_stock": True,
                "kind": "gripper",
                "tcp_offset_m": [0.0, 0.0, 0.0],
                "config_digest": "v1:" + "0" * 64,
                "pack_digest": None,
                "commissioning_required": False,
            },
        }
    )

    # M1: active_tool without id/digest, padded id, and M2: conflicting device vs top-level model_joint_map
    flipped_map = [{"sign": -1.0, "offset_rad": 0.0}] + _b601dm_joint_map()[1:]
    for bad_describe in (
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
            "active_tool": {"kind": "suction"},
        },
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7},
            "active_tool": {"id": " default ", "config_digest": "v1:" + "0" * 64},
        },
        {
            "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7, "model_joint_map": _b601dm_joint_map()},
            "model_joint_map": flipped_map,
            "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
        },
    ):
        c = MagicMock()
        c.get_safety_describe.return_value = bad_describe
        c.get_schema.return_value = valid_sch
        ctrl = mcp_mod.Controller(c, MagicMock(), MagicMock(), auto_lease=False)
        assert ctrl._host_fk_tcp(home_joints, probe=True) is None, bad_describe

    # M3: model-specific follower (rebot-rs omitting profile_id/dof) rejects b601dm 7-DOF schema
    c_rs = MagicMock()
    c_rs.get_safety_describe.return_value = {
        "device": {"follower": "rebot-rs"},
        "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
    }
    c_rs.get_schema.return_value = valid_sch
    ctrl_rs = mcp_mod.Controller(c_rs, MagicMock(), MagicMock(), auto_lease=False)
    assert ctrl_rs._host_fk_tcp(home_joints, probe=True) is None


def test_r6_review_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import xml.etree.ElementTree as ET

    from rebot_companion import calibration
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback
    from rebot_companion.scenes.spec import ToolManifest, scaffold_pack
    from rebot_companion.tool_digest import _find_armd_bin

    # M2: calibration.gripper_pose rejects explicit dof=None or missing dof on schema
    id_map = [{"sign": 1.0, "offset_rad": 0.0} for _ in range(6)]
    for bad_schema in (
        {"profile_id": "b601dm", "dof": None, "arm_dof": 6, "model_joint_map": id_map, "limits": []},
        {"profile_id": "b601dm", "arm_dof": 6, "model_joint_map": id_map, "limits": []},
        {"profile_id": "b601rs", "dof": None, "arm_dof": 6, "model_joint_map": id_map, "limits": []},
    ):
        with pytest.raises(ValueError, match="dof"):
            calibration.gripper_pose([0.0] * 6, schema=bad_schema)

    # M3: base <site name="tcp" fromto="..."> rejected fail-closed
    base_fromto = (
        '<mujoco model="ft"><worldbody>'
        '<body name="end_link"><site name="tcp" fromto="0 0 0 0.05 0 0" size="0.004"/></body>'
        "</worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="fromto"):
        compose_mjcf_fallback(
            base_fromto,
            tool_manifest={"id": "ft_tip", "kind": "suction", "tcp_offset": [0.01, 0.0, 0.0]},
        )

    # M4: <frame> wrapping <site name="tcp"> fails closed instead of silently losing 0.10 m offset
    base_frame = (
        '<mujoco model="frm"><worldbody>'
        '<body name="end_link"><frame pos="0.10 0 0"><site name="tcp" pos="0 0 0"/></frame></body>'
        "</worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="frame"):
        compose_mjcf_fallback(
            base_frame,
            tool_manifest={"id": "frm_tip", "kind": "suction", "tcp_offset": [0.02, 0.0, 0.0]},
        )

    # m1: class="main" without explicit <default> succeeds as empty implicit root class
    base_main_cls = (
        '<mujoco model="maincls"><worldbody>'
        '<body name="end_link"><site name="tcp" class="main" pos="0.01 0 0"/></body>'
        "</worldbody></mujoco>"
    )
    comp_main = compose_mjcf_fallback(
        base_main_cls,
        tool_manifest={"id": "main_tip", "kind": "suction", "tcp_offset": [0.02, 0.0, 0.0]},
    )
    main_site = next(s for s in ET.fromstring(comp_main).iter("site") if s.get("name") == "tcp")
    assert np.allclose([float(v) for v in main_site.get("pos", "").split()], [0.03, 0.0, 0.0], atol=1e-9)

    # M5: ToolManifest.to_dict() rejects non-sequence tcp_offset (dict / str)
    for bad_off in ({0: 1, 0.1: 1, 0.2: 1}, "123"):
        with pytest.raises(ValueError, match="tcp_offset"):
            ToolManifest(id="bad_off", name="Bad", tcp_offset=bad_off).to_dict()  # type: ignore[arg-type]

    # M6: scaffold_pack refuses symlinks (even dangling ones) on overwrite=False and overwrite=True
    sym_dir = tmp_path / "sym_pack"
    sym_dir.mkdir()
    outside_file = tmp_path / "outside_target.xml"
    (sym_dir / "tool.xml").symlink_to(outside_file)
    with pytest.raises(FileExistsError):
        scaffold_pack(sym_dir, kind="tool", pack_id="sym_ok", overwrite=False)
    assert not outside_file.exists()
    assert (sym_dir / "tool.xml").is_symlink()

    with pytest.raises(ValueError, match="symlink"):
        scaffold_pack(sym_dir, kind="tool", pack_id="sym_ok", overwrite=True)
    assert not outside_file.exists()
    assert (sym_dir / "tool.xml").is_symlink()

    # M7: JawOpening::opening_m_at f32 parity on both boundary vectors with Rust armd --tool-info
    rej_manifest = {
        "id": "jaw_edge_rej",
        "kind": "gripper",
        "robots": ["b601dm"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {
            "gripper_policy": {"open_rad": -4.3, "jaw_opening_nominal": [[-5.7, 0.08], [0.0, 0.0]]},
            "grasp": {"max_grasp_width_m": 0.06035188044049237},
        },
    }
    acc_manifest = {
        "id": "jaw_edge_acc",
        "kind": "gripper",
        "robots": ["b601dm"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {
            "gripper_policy": {"open_rad": -3.0, "jaw_opening_nominal": [[-5.7, 0.08], [0.0, 0.0]]},
            "grasp": {"max_grasp_width_m": 0.04210626372570591},
        },
    }
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match="max_grasp_width_m"):
            compute_tool_config_digest(rej_manifest, "b601dm")
        py_acc_dig = compute_tool_config_digest(acc_manifest, "b601dm")

    if _find_armd_bin() is None:
        pytest.skip("armd binary not available for Rust --tool-info JawOpening f32 parity")
    with pytest.raises(ValueError):
        resolve_tool_config_via_armd(rej_manifest, "b601dm")
    assert py_acc_dig == resolve_tool_config_via_armd(acc_manifest, "b601dm")["config_digest"]


def test_r6_mcp_slot7_guard():
    from rebot.client import ObservationSchema

    mcp_mod = pytest.importorskip("rebot_companion.mcp_server")
    home_joints = [0.0, 0.2, 0.3, 0.0, 0.1, -0.2, 0.0]

    # M1: 7th slot conflict between safety_describe and observation/schema must fail closed
    jm_slot7_a = _b601dm_joint_map() + [{"sign": 1.0, "offset_rad": 0.0}]
    jm_slot7_b = _b601dm_joint_map() + [{"sign": -1.0, "offset_rad": 0.2}]

    c = MagicMock()
    c.get_safety_describe.return_value = {
        "device": {"follower": "sim", "profile_id": "b601dm", "dof": 7, "model_joint_map": jm_slot7_a},
        "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
    }
    c.get_schema.return_value = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "orientation_dof": 3,
            "profile_id": "b601dm",
            "limits": [],
            "model_joint_map": jm_slot7_b,
            "active_tool": {
                "schema_version": 1,
                "id": "default",
                "is_stock": True,
                "kind": "gripper",
                "tcp_offset_m": [0.0, 0.0, 0.0],
                "config_digest": "v1:" + "0" * 64,
                "pack_digest": None,
                "commissioning_required": False,
            },
        }
    )
    ctrl = mcp_mod.Controller(c, MagicMock(), MagicMock(), auto_lease=False)
    assert ctrl._host_fk_tcp(home_joints, probe=True) is None


def test_r7_review_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import importlib.util

    from rebot_companion import kinematics
    from rebot_companion.calibration import HandEyeCalibration, Transform
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback
    from rebot_companion.scenes.spec import scaffold_pack
    from rebot_companion.tool_digest import _find_armd_bin

    # M1: base <site name="tcp"> inside replace_bodies with <frame> or fromto still rejected before deletion
    base_del_frame = (
        '<mujoco model="df"><worldbody>'
        '<body name="end_link">'
        '<body name="finger_left"><frame pos="0.1 0 0"><site name="tcp" pos="0 0 0"/></frame></body>'
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="frame"):
        compose_mjcf_fallback(
            base_del_frame,
            tool_manifest={
                "id": "df_tip",
                "kind": "suction",
                "tcp_offset": [0.01, 0.0, 0.0],
                "replace_bodies": ["finger_left"],
            },
            tool_xml='<mujoco><worldbody><geom name="g" type="box" size="0.01 0.01 0.01"/></worldbody></mujoco>',
        )

    base_del_fromto = (
        '<mujoco model="dft"><worldbody>'
        '<body name="end_link">'
        '<body name="finger_left"><site name="tcp" fromto="0 0 0 0.05 0 0" size="0.004"/></body>'
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="fromto"):
        compose_mjcf_fallback(
            base_del_fromto,
            tool_manifest={
                "id": "dft_tip",
                "kind": "suction",
                "tcp_offset": [0.01, 0.0, 0.0],
                "replace_bodies": ["finger_left"],
            },
            tool_xml='<mujoco><worldbody><geom name="g" type="box" size="0.01 0.01 0.01"/></worldbody></mujoco>',
        )

    # M2: newly generated <site name="tcp"> under attach_node inheriting fromto from <default>/childclass fails closed
    base_inherited_fromto = (
        '<mujoco model="ift">'
        '<default><default class="tcp_ft"><site fromto="0 0 0 0.05 0 0" size="0.004"/></default></default>'
        '<worldbody><body name="end_link" childclass="tcp_ft"/></worldbody></mujoco>'
    )
    with pytest.raises(ValueError, match="fromto"):
        compose_mjcf_fallback(
            base_inherited_fromto,
            tool_manifest={"id": "ift_tip", "kind": "suction", "tcp_offset": [0.01, 0.0, 0.0]},
            tool_xml='<mujoco><worldbody><geom name="g" type="box" size="0.01 0.01 0.01"/></worldbody></mujoco>',
        )

    # M3: scaffold_pack rejects symlinked ancestor components (even dangling alias -> missing)
    missing_outside = tmp_path / "missing_outside"
    alias = tmp_path / "alias"
    alias.symlink_to(missing_outside)
    with pytest.raises(ValueError, match="symlink"):
        scaffold_pack(alias / "sub_pack", kind="tool", pack_id="sym_anc")
    assert not missing_outside.exists()

    # M4: examples/02_hand_eye_calib.py capture() applies schema.active_tool.tcp_offset_m to FK
    ex_path = Path(__file__).resolve().parents[1] / "examples" / "02_hand_eye_calib.py"
    spec = importlib.util.spec_from_file_location("ex_hand_eye_calib_r7", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    home_joints = [0.0, 0.2, 0.3, 0.0, 0.1, float(np.pi / 2), 0.0]
    obs = MagicMock(joint_positions=list(home_joints), velocities=[0.0] * 7)
    marker = MagicMock(
        id=0,
        pose=Transform.from_rot_trans(np.eye(3), np.array([0.0, 0.0, 0.4])),
        reprojection_error=0.1,
        corners=[],
    )
    cam = MagicMock()
    cam.trigger.return_value = [marker]
    args = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=tmp_path / "calib_samples.json")

    arm = MagicMock()
    arm.get_observation.return_value = obs
    arm.get_schema.return_value = {
        "dof": 7,
        "arm_dof": 6,
        "profile_id": "b601dm",
        "model_joint_map": _b601dm_joint_map(),
        "limits": [],
        "active_tool": {
            "schema_version": 1,
            "id": "ext_50mm",
            "is_stock": False,
            "kind": "gripper",
            "tcp_offset_m": [0.05, 0.0, 0.0],
            "config_digest": "v1:" + "a" * 64,
            "pack_digest": None,
            "commissioning_required": True,
        },
    }
    calib_tool = HandEyeCalibration()
    msg_ok = ex_mod.capture(args, arm, cam, calib_tool, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
    assert msg_ok.startswith("captured #1")
    expected_pose = kinematics.tcp_pose_from_joints(
        home_joints,
        kinematics.DEFAULT_SIGN,
        kinematics.DEFAULT_OFFSET,
        kinematics.B601DM_JOINT_MAP,
        tcp_offset=(0.05, 0.0, 0.0),
    )
    assert np.allclose(calib_tool.samples[0].gripper_pose.matrix, expected_pose.matrix, atol=1e-12)

    # M5, M6, M7: jaw_opening_nominal tolerance & travel parity with Rust armd --tool-info
    m5_underspan = {
        "id": "m5_underspan",
        "kind": "gripper",
        "robots": ["b601dm"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {"gripper_policy": {"jaw_opening_nominal": [[-5.6995, 0.08], [0.0, 0.0]]}},
    }
    m6_min_travel = {
        "id": "m6_min_travel",
        "kind": "gripper",
        "robots": ["b601dm"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {
            "gripper_policy": {"jaw_opening_nominal": [[-5.7, 1e-6], [0.0, 0.0]]},
            "grasp": {"max_grasp_width_m": 1e-6},
        },
    }
    m7_limit_tol = {
        "id": "m7_limit_tol",
        "kind": "gripper",
        "robots": ["b601dm"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {"gripper_policy": {"jaw_opening_nominal": [[-5.75005, 0.09], [0.0, 0.0]]}},
    }

    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match="cover"):
            compute_tool_config_digest(m5_underspan, "b601dm")
        with pytest.raises(ValueError, match="wider"):
            compute_tool_config_digest(m6_min_travel, "b601dm")
        py_m7_dig = compute_tool_config_digest(m7_limit_tol, "b601dm")

    if _find_armd_bin() is None:
        pytest.skip("armd binary not available for Rust --tool-info M5/M6/M7 parity")
    with pytest.raises(ValueError):
        resolve_tool_config_via_armd(m5_underspan, "b601dm")
    with pytest.raises(ValueError):
        resolve_tool_config_via_armd(m6_min_travel, "b601dm")
    assert py_m7_dig == resolve_tool_config_via_armd(m7_limit_tol, "b601dm")["config_digest"]


def test_r8_review_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import importlib.util
    import os
    import xml.etree.ElementTree as ET

    from rebot_companion import calibration, kinematics
    from rebot_companion.calibration import HandEyeCalibration, HandEyeResult, Transform
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback
    from rebot_companion.scenes.spec import scaffold_pack
    from rebot_companion.tool_digest import _find_armd_bin

    # M1: merge ALL top-level anonymous <default> blocks so second <default>'s site attrs/fromto are enforced
    base_two_defaults_pos = (
        '<mujoco model="d2">'
        '<default><site size="0.004"/></default>'
        '<default><site pos="0.10 0 0"/></default>'
        '<worldbody><body name="end_link"><site name="tcp"/></body></worldbody>'
        "</mujoco>"
    )
    comp_d2 = compose_mjcf_fallback(
        base_two_defaults_pos,
        tool_manifest={"id": "d2_tip", "kind": "suction", "tcp_offset": [0.02, 0.0, 0.0]},
    )
    d2_site = next(s for s in ET.fromstring(comp_d2).iter("site") if s.get("name") == "tcp")
    assert np.allclose([float(v) for v in d2_site.get("pos", "").split()], [0.12, 0.0, 0.0], atol=1e-9)

    base_two_defaults_fromto = (
        '<mujoco model="d2ft">'
        '<default><site size="0.004"/></default>'
        '<default><site fromto="0 0 0 0.05 0 0"/></default>'
        '<worldbody><body name="end_link"><site name="tcp"/></body></worldbody>'
        "</mujoco>"
    )
    with pytest.raises(ValueError, match="fromto"):
        compose_mjcf_fallback(
            base_two_defaults_fromto,
            tool_manifest={"id": "d2ft_tip", "kind": "suction", "tcp_offset": [0.01, 0.0, 0.0]},
        )

    # M2: ObservationSchema preserves _active_tool_invalid so capture() rejects
    # invalid active_tool (e.g. schema_version=2)
    bad_sch = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": {
                "schema_version": 2,
                "id": "ext_50mm",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.05, 0.0, 0.0],
                "config_digest": "v1:" + "a" * 64,
                "commissioning_required": True,
            },
        }
    )
    assert bad_sch._has_active_tool is True
    assert bad_sch._active_tool_invalid is True

    ex_path = Path(__file__).resolve().parents[1] / "examples" / "02_hand_eye_calib.py"
    spec = importlib.util.spec_from_file_location("ex_hand_eye_calib_r8", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    args = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=tmp_path / "r8_samples.json")
    arm_bad_tool = MagicMock()
    arm_bad_tool.get_schema.return_value = bad_sch
    cam_bad_tool = MagicMock()
    msg_bad = ex_mod.capture(
        args, arm_bad_tool, cam_bad_tool, HandEyeCalibration(), kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET
    )
    assert msg_bad.startswith("rejected:") and "active_tool" in msg_bad
    cam_bad_tool.trigger.assert_not_called()

    # M3: HandEyeResult.cam_to_base & gripper_pose apply schema.active_tool.tcp_offset_m / tcp_offset matching capture()
    ext_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": {
                "schema_version": 1,
                "id": "ext_50mm",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.05, 0.0, 0.0],
                "config_digest": "v1:" + "a" * 64,
                "commissioning_required": True,
            },
        }
    )
    q = [0.1, 0.2, -0.3, 0.4, 0.15, float(np.pi / 2), 0.0]
    g_schema = calibration.gripper_pose(q, schema=ext_schema)
    g_explicit = calibration.gripper_pose(
        q, schema={**ext_schema.__dict__, "active_tool": None} if False else None, tcp_offset=(0.05, 0.0, 0.0)
    )
    assert np.allclose(g_schema.matrix, g_explicit.matrix, atol=1e-12)
    X_eih = Transform.from_rot_trans(np.eye(3), np.array([0.02, -0.01, 0.03]))
    he_eih = HandEyeResult(setup="eye_in_hand", transform=X_eih, tcp_offset_m=(0.05, 0.0, 0.0))
    assert np.allclose(
        he_eih.cam_to_base(q, schema=ext_schema).matrix,
        (g_explicit @ X_eih).matrix,
        atol=1e-12,
    )
    with pytest.raises(calibration.CalibrationError, match="active_tool"):
        calibration.gripper_pose(q, schema=bad_sch)

    # M5: empty resolved_gripper_policy={} does not keep stock jaw_opening_nominal for non-stock so101 gripper
    so101_empty_gp_tool = {
        "id": "so101_no_jaw_ov",
        "kind": "gripper",
        "robots": ["so101"],
        "tcp_offset": [0.01, 0.0, 0.0],
        "armd": {"gripper_policy": {"holding_gap_rad": 0.09}, "grasp": {"max_grasp_width_m": 0.0}},
    }
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        d_none = compute_tool_config_digest(so101_empty_gp_tool, "so101", resolved_gripper_policy=None)
        d_empty = compute_tool_config_digest(so101_empty_gp_tool, "so101", resolved_gripper_policy={})
    assert d_none == d_empty
    assert (
        json.loads(canonical_tool_config_json(so101_empty_gp_tool, "so101"))["gripper_policy"]["jaw_opening_nominal"]
        is None
    )

    # M4: non-stock so100/so101 gripper without jaw_opening_nominal fails reachable width check against default 0.065 m
    so101_missing_jaw = {
        "id": "so101_missing_jaw",
        "kind": "gripper",
        "robots": ["so101", "so100"],
        "tcp_offset": [0.01, 0.0, 0.0],
    }
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        for rob in ("so101", "so100"):
            with pytest.raises(ValueError, match="max_grasp_width_m"):
                compute_tool_config_digest(so101_missing_jaw, rob)

    # M6 + m1: scaffold_pack rejects non-regular files (FIFO) and preserves hard-linked external files via os.replace
    hl_dir = tmp_path / "hardlink_pack"
    hl_dir.mkdir()
    outside_hard = tmp_path / "outside_hard.json"
    outside_hard.write_text('{"external_hardlink": true}', encoding="utf-8")
    os.link(outside_hard, hl_dir / "tool.json")
    scaffold_pack(hl_dir, kind="tool", pack_id="hl_ok", overwrite=True)
    assert outside_hard.read_text(encoding="utf-8") == '{"external_hardlink": true}'
    assert json.loads((hl_dir / "tool.json").read_text(encoding="utf-8"))["id"] == "hl_ok"

    fifo_dir = tmp_path / "fifo_pack"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / "tool.xml")
    with pytest.raises(ValueError, match="not a regular file"):
        scaffold_pack(fifo_dir, kind="tool", pack_id="fifo_bad", overwrite=True)

    # m2: blank robot_id fails identically regardless of armd binary presence
    for blank_rob in ("", "   "):
        with pytest.raises(ValueError, match="robot_id"):
            compute_tool_config_digest({"id": "default", "kind": "gripper"}, blank_rob)
        with monkeypatch.context() as mp:
            mp.setenv("ARMD_BIN", "")
            with pytest.raises(ValueError, match="robot_id"):
                compute_tool_config_digest({"id": "default", "kind": "gripper"}, blank_rob)

    if _find_armd_bin() is None:
        pytest.skip("armd binary not available for Rust --tool-info M4/M5 parity")
    assert d_none == resolve_tool_config_via_armd(so101_empty_gp_tool, "so101")["config_digest"]
    for rob in ("so101", "so100"):
        with pytest.raises(ValueError):
            resolve_tool_config_via_armd(so101_missing_jaw, rob)


def test_r9_review_fixes(tmp_path: Path, monkeypatch) -> None:
    """Regression coverage for R9 code review fixes (M1..M4, m1)."""
    import importlib.util
    import os
    import stat
    import xml.etree.ElementTree as ET
    from unittest.mock import MagicMock

    import numpy as np

    from rebot.client import ObservationSchema
    from rebot_companion import calibration, kinematics
    from rebot_companion.calibration import HandEyeCalibration, Transform
    from rebot_companion.scenes import spec as scene_spec
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback
    from rebot_companion.scenes.spec import scaffold_pack

    # M1: _collect_default_site_chains retains full inherited default chain for nested classes & childclass
    nested_pos_mjcf = (
        '<mujoco model="nested_def"><default><default class="parent">'
        '<site pos="0.10 0 0"/>'
        '<default class="child"><site size="0.01"/></default>'
        '</default></default><worldbody><body name="end_link">'
        '<site name="tcp" class="child"/>'
        "</body></worldbody></mujoco>"
    )
    comp_nested = compose_mjcf_fallback(
        nested_pos_mjcf, tool_manifest={"id": "ext", "kind": "suction", "tcp_offset": [0.02, 0.0, 0.0]}
    )
    site_nested = next(s for s in ET.fromstring(comp_nested).iter("site") if s.get("name") == "tcp")
    assert np.allclose([float(v) for v in site_nested.get("pos", "").split()], [0.12, 0.0, 0.0], atol=1e-9)

    nested_childcls_mjcf = (
        '<mujoco model="nested_cc"><default><default class="parent">'
        '<site pos="0.10 0 0"/>'
        '<default class="child"><site size="0.01"/></default>'
        '</default></default><worldbody><body name="end_link" childclass="child">'
        '<site name="tcp"/>'
        "</body></worldbody></mujoco>"
    )
    comp_cc = compose_mjcf_fallback(
        nested_childcls_mjcf, tool_manifest={"id": "ext", "kind": "suction", "tcp_offset": [0.02, 0.0, 0.0]}
    )
    site_cc = next(s for s in ET.fromstring(comp_cc).iter("site") if s.get("name") == "tcp")
    assert np.allclose([float(v) for v in site_cc.get("pos", "").split()], [0.12, 0.0, 0.0], atol=1e-9)

    for use_childclass in (False, True):
        site_tag = '<site name="tcp"/>' if use_childclass else '<site name="tcp" class="child"/>'
        body_open = '<body name="end_link" childclass="child">' if use_childclass else '<body name="end_link">'
        nested_fromto_mjcf = (
            '<mujoco model="nested_fromto"><default><default class="parent">'
            '<site fromto="0 0 0 0 0.1 0"/>'
            '<default class="child"><site size="0.01"/></default>'
            f"</default></default><worldbody>{body_open}{site_tag}</body></worldbody></mujoco>"
        )
        with pytest.raises(ValueError, match="fromto"):
            compose_mjcf_fallback(
                nested_fromto_mjcf, tool_manifest={"id": "ext", "kind": "suction", "tcp_offset": [0.02, 0.0, 0.0]}
            )

    # M2: _merge_gripper_policy normalizes jaw_opening alias so it overrides baseline in validation & digest
    so101_nonstock = {
        "id": "so101_custom_jaw",
        "kind": "gripper",
        "robots": ["so101"],
        "tcp_offset": [0.01, 0.0, 0.0],
    }
    alias_gp = {"jaw_opening": {"points": [[0.0, 0.0], [1.5, 0.01]]}}
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match="max_grasp_width_m"):
            compute_tool_config_digest(so101_nonstock, "so101", resolved_gripper_policy=alias_gp)
        so101_narrow = {**so101_nonstock, "armd": {"grasp": {"max_grasp_width_m": 0.01}}}
        canon = json.loads(canonical_tool_config_json(so101_narrow, "so101", resolved_gripper_policy=alias_gp))
        assert canon["gripper_policy"]["jaw_opening_nominal"] == [[0, 0], [1500000, 10000]]

    # M3: eye_in_hand calibration result stores calibration tcp_offset_m and stays invariant across tool swaps
    schema_50mm = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": {
                "schema_version": 1,
                "id": "ext_50mm",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.05, 0.0, 0.0],
                "config_digest": "v1:" + "a" * 64,
                "commissioning_required": True,
            },
        }
    )
    schema_120mm = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": {
                "schema_version": 1,
                "id": "ext_120mm",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.12, -0.02, 0.01],
                "config_digest": "v1:" + "b" * 64,
                "commissioning_required": True,
            },
        }
    )
    ex_path = Path(__file__).resolve().parents[1] / "examples" / "02_hand_eye_calib.py"
    spec = importlib.util.spec_from_file_location("test_r9_hand_eye_calib", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    true_cam_in_tcp50 = Transform.from_translation_euler([0.02, -0.03, 0.04], 5.0, -10.0, 15.0)
    true_marker_in_base = Transform.from_translation_euler([0.35, 0.05, 0.02], 0.0, 0.0, 20.0)
    calib_poses_q = [
        [0.0, 0.3, -0.2, 0.1, 0.2, float(np.pi / 2), 0.0],
        [0.4, 0.2, -0.3, 0.2, 0.5, float(np.pi / 2) + 0.3, 0.0],
        [-0.3, 0.4, -0.1, -0.2, -0.3, float(np.pi / 2) - 0.2, 0.0],
        [0.2, 0.5, -0.4, 0.3, 0.1, float(np.pi / 2) + 0.5, 0.0],
        [-0.2, 0.1, -0.5, -0.3, 0.4, float(np.pi / 2) - 0.4, 0.0],
    ]
    samples_file = tmp_path / "eih_samples.json"
    calib = HandEyeCalibration(mode="eye_in_hand", method="axxb")
    args = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=samples_file)
    for idx, q in enumerate(calib_poses_q):
        G_50 = calibration.gripper_pose(q, schema=schema_50mm)
        M_cam = (G_50 @ true_cam_in_tcp50).inverse() @ true_marker_in_base
        arm_mock = MagicMock()
        arm_mock.get_schema.return_value = schema_50mm
        arm_mock.get_observation.return_value = MagicMock(joint_positions=q, velocities=[0.0] * 7)
        cam_mock = MagicMock()
        cam_mock.trigger.return_value = [MagicMock(id=7, pose=M_cam, reprojection_error=0.0, corners=[])]
        msg = ex_mod.capture(args, arm_mock, cam_mock, calib, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
        assert msg.startswith(f"captured #{idx + 1}:")

    # Switching tools mid-calibration must be rejected by capture()
    arm_swap = MagicMock()
    arm_swap.get_schema.return_value = schema_120mm
    msg_swap = ex_mod.capture(args, arm_swap, MagicMock(), calib, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
    assert msg_swap.startswith("rejected:") and "tcp_offset_m" in msg_swap

    calib.solve()
    out_file = tmp_path / "eih_calib.json"
    calib.save_to_file(out_file)
    loaded_res = HandEyeCalibration.load_result(out_file)
    assert loaded_res.tcp_offset_m == (0.05, 0.0, 0.0)
    resumed_calib = HandEyeCalibration.load_samples(samples_file, method="axxb", mode="eye_in_hand")
    assert resumed_calib.tcp_offset_m == (0.05, 0.0, 0.0)

    q_query = [0.25, 0.35, -0.25, 0.15, 0.3, float(np.pi / 2) - 0.1, 0.0]
    expected_cam_in_base = calibration.gripper_pose(q_query, schema=schema_50mm) @ true_cam_in_tcp50
    # After swapping to 120mm tool or passing schema=None, cam_to_base still recovers exact camera pose
    assert np.allclose(
        loaded_res.cam_to_base(q_query, schema=schema_120mm).matrix, expected_cam_in_base.matrix, atol=1e-10
    )
    assert np.allclose(loaded_res.cam_to_base(q_query).matrix, expected_cam_in_base.matrix, atol=1e-10)

    # M4: _resolve_tcp_offset / gripper_pose still reject invalid schema.active_tool
    # when explicit tcp_offset=(0,0,0) is passed
    bad_sch_obj = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": {"schema_version": 2, "id": "future_tool"},
        }
    )
    bad_sch_null_dict = {
        "dof": 7,
        "arm_dof": 6,
        "profile_id": "b601dm",
        "model_joint_map": _b601dm_joint_map(),
        "active_tool": None,
    }
    for bad_sch in (bad_sch_obj, bad_sch_null_dict):
        with pytest.raises(calibration.CalibrationError, match="active_tool"):
            calibration.gripper_pose(q_query, schema=bad_sch, tcp_offset=(0.0, 0.0, 0.0))
        with pytest.raises(calibration.CalibrationError, match="active_tool"):
            loaded_res.cam_to_base(q_query, schema=bad_sch)

    # m1: _write_scaffold_files_atomically preserves original file mode and rolls back ONLY written files
    perm_dir = tmp_path / "perm_pack"
    perm_dir.mkdir()
    p1 = perm_dir / "tool.json"
    p2 = perm_dir / "tool.xml"
    p1.write_text('{"old": 1}', encoding="utf-8")
    p2.write_text("<mujoco/>", encoding="utf-8")
    os.chmod(p1, 0o640)
    os.chmod(p2, 0o644)
    scaffold_pack(perm_dir, kind="tool", pack_id="perm_ok", overwrite=True)
    assert stat.S_IMODE(p1.stat().st_mode) == 0o640
    assert stat.S_IMODE(p2.stat().st_mode) == 0o644

    # Partial staging failure: neither target file is replaced; both keep original content, mode & inode
    p1_orig_content = p1.read_bytes()
    p2_orig_inode = p2.stat().st_ino
    orig_stage = scene_spec._stage_temp_bytes
    calls = {"n": 0}

    def _fail_on_second(target: Path, data: bytes, mode: int) -> Path:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk full on second file")
        return orig_stage(target, data, mode)

    with monkeypatch.context() as mp:
        mp.setattr(scene_spec, "_stage_temp_bytes", _fail_on_second)
        with pytest.raises(OSError, match="simulated disk full"):
            scene_spec._write_scaffold_files_atomically(
                perm_dir,
                {p1: '{"new": 1}', p2: "<new/>"},
                overwrite=True,
                kind_label="tool",
                validate_fn=lambda d: MagicMock(source_dir=d),
            )
    assert p1.read_bytes() == p1_orig_content
    assert stat.S_IMODE(p1.stat().st_mode) == 0o640
    assert p2.stat().st_ino == p2_orig_inode


def test_r10_review_fixes(tmp_path: Path, monkeypatch) -> None:
    """Regression coverage for R10 code review fixes (M1..M4, m1..m3)."""
    import errno
    import importlib.util
    import math
    import os
    import stat
    from unittest.mock import MagicMock

    import numpy as np

    from rebot.client import ActiveTool, ObservationSchema
    from rebot_companion import calibration, kinematics
    from rebot_companion.calibration import CalibrationError, HandEyeCalibration, HandEyeResult, Transform
    from rebot_companion.scenes import spec as scene_spec
    from rebot_companion.scenes.spec import scaffold_pack

    ex_path = Path(__file__).resolve().parents[1] / "examples" / "02_hand_eye_calib.py"
    spec = importlib.util.spec_from_file_location("test_r10_hand_eye_calib", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    valid_tool_a = {
        "schema_version": 1,
        "id": "ext_50mm",
        "is_stock": False,
        "kind": "gripper",
        "tcp_offset_m": [0.05, 0.0, 0.0],
        "config_digest": "v1:" + "a" * 64,
        "commissioning_required": True,
    }
    valid_tool_b = {
        "schema_version": 1,
        "id": "ext_50mm_v2",
        "is_stock": False,
        "kind": "gripper",
        "tcp_offset_m": [0.05, 0.0, 0.0],
        "config_digest": "v1:" + "b" * 64,
        "commissioning_required": True,
    }
    sch_a = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": valid_tool_a,
        }
    )
    sch_b = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": valid_tool_b,
        }
    )
    alt_jmap = list(_b601dm_joint_map())
    alt_jmap[0] = {"sign": -1.0, "offset_rad": 0.0}
    sch_jmap_changed = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": alt_jmap,
            "limits": [],
            "active_tool": valid_tool_a,
        }
    )

    q = [0.1, 0.2, -0.3, 0.4, 0.15, float(np.pi / 2), 0.0]
    obs_ok = MagicMock(joint_positions=q, velocities=[0.0] * 7)
    marker = MagicMock(id=3, pose=Transform(), reprojection_error=0.0, corners=[])

    # M1: capture() rejects if active_tool or JointMap changes while cam.trigger() runs
    for changed_schema in (sch_b, sch_jmap_changed):
        samples_path = tmp_path / "m1_samples.json"
        calib_m1 = HandEyeCalibration(mode="eye_in_hand", method="axxb")
        arm_m1 = MagicMock()
        arm_m1.get_schema.side_effect = [sch_a, changed_schema]
        arm_m1.get_observation.side_effect = [obs_ok, obs_ok]
        cam_m1 = MagicMock()
        cam_m1.trigger.return_value = [marker]
        args_m1 = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=samples_path)
        msg_m1 = ex_mod.capture(args_m1, arm_m1, cam_m1, calib_m1, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
        assert msg_m1.startswith("rejected:") and "changed" in msg_m1
        assert len(calib_m1.samples) == 0
        assert not samples_path.exists()

    # M2: Directly constructed invalid ActiveTool objects are rejected by calibration & 02_hand_eye_calib
    bad_tools = [
        ActiveTool(99, "ext", False, "gripper", (0.05, 0.0, 0.0), "v1:" + "a" * 64),
        ActiveTool(1, "..", False, "gripper", (0.05, 0.0, 0.0), "v1:" + "a" * 64),
        ActiveTool(1, "ext", False, "laser", (0.05, 0.0, 0.0), "v1:" + "a" * 64),
        ActiveTool(1, "ext", False, "gripper", (0.05, 0.0, 0.0), "bad_digest"),
        ActiveTool(1, "default", True, "gripper", (0.05, 0.0, 0.0), "v1:" + "a" * 64),
    ]
    for bad_at in bad_tools:
        sch_direct_obj = ObservationSchema.from_dict(
            {
                "dof": 7,
                "arm_dof": 6,
                "profile_id": "b601dm",
                "model_joint_map": _b601dm_joint_map(),
                "limits": [],
            }
        )
        sch_direct_obj.active_tool = bad_at
        sch_direct_dict = {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "active_tool": bad_at,
        }
        for sch_variant in (sch_direct_obj, sch_direct_dict):
            with pytest.raises(CalibrationError, match="active_tool"):
                calibration.gripper_pose(q, schema=sch_variant)
            arm_bad = MagicMock()
            arm_bad.get_schema.return_value = sch_variant
            cam_bad = MagicMock()
            args_bad = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=tmp_path / "bad.json")
            msg_bad = ex_mod.capture(
                args_bad, arm_bad, cam_bad, HandEyeCalibration(), kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET
            )
            assert msg_bad.startswith("rejected:")
            cam_bad.trigger.assert_not_called()

    # M3: strict tcp_offset validation across kinematics, gripper_pose, HandEyeResult, and load_result
    for bad_off in (
        [True, "0", "0"],
        [np.bool_(True), 0.0, 0.0],
        ["0.05", 0.0, 0.0],
        [0.35, 0.0, 0.0],
        [math.nan, 0.0, 0.0],
        [0.0, 0.0],
    ):
        with pytest.raises(ValueError):
            kinematics.tcp_pose(q[:6], tcp_offset=bad_off)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            kinematics.tcp_pose_from_joints(q, tcp_offset=bad_off)  # type: ignore[arg-type]
        with pytest.raises(CalibrationError):
            calibration.gripper_pose(q, tcp_offset=bad_off)  # type: ignore[arg-type]
        with pytest.raises(CalibrationError):
            HandEyeResult(setup="eye_in_hand", transform=Transform(), tcp_offset_m=bad_off)  # type: ignore[arg-type]
        bad_file = tmp_path / "bad_tcp_offset.json"
        bad_file.write_text(
            json.dumps(
                {
                    "kind": "hand_eye_calibration",
                    "setup": "eye_in_hand",
                    "tcp_offset_m": [0.05, 0.0, 0.0] if isinstance(bad_off[0], np.bool_) else bad_off,
                    "result": {"T_cam_to_gripper": np.eye(4).tolist(), "tcp_offset_m": [True, "0", "0"]},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(CalibrationError):
            HandEyeCalibration.load_result(bad_file)

    # Valid NumPy real scalars are accepted
    np_off = [np.float64(0.05), np.int64(0), np.float32(0.0)]
    T_np = calibration.gripper_pose(q, tcp_offset=np_off)
    T_py = calibration.gripper_pose(q, tcp_offset=(0.05, 0.0, 0.0))
    assert np.allclose(T_np.matrix, T_py.matrix, atol=1e-12)

    # M4 & m3: two-phase _write_scaffold_files_atomically rollback under ENOSPC & umask mode on new files
    new_dir = tmp_path / "new_umask_pack"
    old_umask = os.umask(0o022)
    try:
        scaffold_pack(new_dir, kind="tool", pack_id="new_perm")
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE((new_dir / "tool.json").stat().st_mode) == 0o644
    assert stat.S_IMODE((new_dir / "tool.xml").stat().st_mode) == 0o644

    enospc_dir = tmp_path / "enospc_pack"
    enospc_dir.mkdir()
    ep1 = enospc_dir / "tool.json"
    ep2 = enospc_dir / "tool.xml"
    ep1.write_text('{"id": "orig_1"}', encoding="utf-8")
    ep2.write_text('<mujoco model="orig_2"/>', encoding="utf-8")
    os.chmod(ep1, 0o640)
    os.chmod(ep2, 0o644)
    ep1_inode = ep1.stat().st_ino
    ep2_inode = ep2.stat().st_ino

    real_replace = os.replace
    staged_replace_calls = {"n": 0}

    def _enospc_on_second_staged_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        src_p = Path(src)
        if src_p.name.endswith(".staged.tmp") and Path(dst) in (ep1, ep2):
            staged_replace_calls["n"] += 1
            if staged_replace_calls["n"] == 2:
                raise OSError(errno.ENOSPC, "No space left on device")
        real_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(scene_spec.os, "replace", _enospc_on_second_staged_replace)
        with pytest.raises(OSError, match="No space left on device"):
            scene_spec._write_scaffold_files_atomically(
                enospc_dir,
                {ep1: '{"id": "new_1"}', ep2: '<mujoco model="new_2"/>'},
                overwrite=True,
                kind_label="tool",
                validate_fn=lambda d: MagicMock(source_dir=d),
            )
    assert ep1.read_text(encoding="utf-8") == '{"id": "orig_1"}'
    assert ep2.read_text(encoding="utf-8") == '<mujoco model="orig_2"/>'
    assert stat.S_IMODE(ep1.stat().st_mode) == 0o640
    assert stat.S_IMODE(ep2.stat().st_mode) == 0o644
    assert ep1.stat().st_ino == ep1_inode
    assert ep2.stat().st_ino == ep2_inode
    assert [p.name for p in enospc_dir.iterdir() if p.name.endswith(".tmp")] == []

    # m1: jaw_opening mapping without "points" raises ValueError instead of dropping override
    so101_tool = {"id": "so101_typo_jaw", "kind": "gripper", "robots": ["so101"], "tcp_offset": [0.01, 0.0, 0.0]}
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match="points"):
            compute_tool_config_digest(
                so101_tool,
                "so101",
                resolved_gripper_policy={"jaw_opening": {"point": [[0.0, 0.0], [1.5, 0.05]]}},
            )

    # m2: load_result & load_samples reject mismatched top-level tcp_offset_m vs result.tcp_offset_m
    mismatch_file = tmp_path / "mismatch_tcp_offset.json"
    mismatch_file.write_text(
        json.dumps(
            {
                "kind": "hand_eye_calibration",
                "setup": "eye_in_hand",
                "tcp_offset_m": [0.05, 0.0, 0.0],
                "result": {"T_cam_to_gripper": np.eye(4).tolist(), "tcp_offset_m": [0.09, 0.0, 0.0]},
                "samples": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CalibrationError, match="conflicting tcp_offset_m"):
        HandEyeCalibration.load_result(mismatch_file)
    with pytest.raises(CalibrationError, match="conflicting tcp_offset_m"):
        HandEyeCalibration.load_samples(mismatch_file, method="axxb", mode="eye_in_hand")


def test_r11_review_fixes(tmp_path: Path, monkeypatch) -> None:
    """Regression coverage for R11 code review fixes (M1..M5, m1..m6)."""
    import importlib.util
    import os
    import stat
    import threading
    import time
    from unittest.mock import MagicMock

    import numpy as np

    from rebot.client import ObservationSchema
    from rebot_companion import calibration, kinematics
    from rebot_companion import mcp_server as mcp_mod
    from rebot_companion.calibration import CalibrationError, HandEyeCalibration, Transform
    from rebot_companion.scenes import spec as scene_spec

    # M1: KeyboardInterrupt between renames triggers full rollback and propagates
    ki_dir = tmp_path / "ki_pack"
    ki_dir.mkdir()
    kp1 = ki_dir / "tool.json"
    kp2 = ki_dir / "tool.xml"
    kp1.write_text('{"id": "ki_orig_1"}', encoding="utf-8")
    kp2.write_text('<mujoco model="ki_orig_2"/>', encoding="utf-8")
    os.chmod(kp1, 0o640)
    kp1_ino = kp1.stat().st_ino
    kp2_ino = kp2.stat().st_ino
    real_replace = os.replace
    ki_calls = {"n": 0}

    def _ki_on_second_staged(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(src).name.endswith(".staged.tmp") and Path(dst) in (kp1, kp2):
            ki_calls["n"] += 1
            if ki_calls["n"] == 2:
                raise KeyboardInterrupt()
        real_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(scene_spec.os, "replace", _ki_on_second_staged)
        with pytest.raises(KeyboardInterrupt):
            scene_spec._write_scaffold_files_atomically(
                ki_dir,
                {kp1: '{"id": "ki_new_1"}', kp2: '<mujoco model="ki_new_2"/>'},
                overwrite=True,
                kind_label="tool",
                validate_fn=lambda d: MagicMock(source_dir=d),
            )
    assert kp1.read_text(encoding="utf-8") == '{"id": "ki_orig_1"}'
    assert kp2.read_text(encoding="utf-8") == '<mujoco model="ki_orig_2"/>'
    assert stat.S_IMODE(kp1.stat().st_mode) == 0o640
    assert kp1.stat().st_ino == kp1_ino
    assert kp2.stat().st_ino == kp2_ino
    assert [p.name for p in ki_dir.iterdir() if p.name.endswith(".tmp")] == []

    # M2: concurrent writers on same target pack are serialized by flock so A's rollback never deletes B's files
    conc_dir = tmp_path / "conc_pack"
    entered_a = threading.Event()
    errors_a: list[BaseException] = []
    res_b: list[Path] = []

    def _writer_a() -> None:
        def _slow_fail_validate(d: Path):
            entered_a.set()
            time.sleep(0.15)
            raise ValueError("writer A validation failed")

        try:
            scene_spec._write_scaffold_files_atomically(
                conc_dir,
                {conc_dir / "tool.json": '{"writer": "A"}'},
                overwrite=True,
                kind_label="tool",
                validate_fn=_slow_fail_validate,
            )
        except BaseException as exc:
            errors_a.append(exc)

    def _writer_b() -> None:
        assert entered_a.wait(timeout=2.0)
        res_b.append(
            scene_spec._write_scaffold_files_atomically(
                conc_dir,
                {conc_dir / "tool.json": '{"writer": "B"}'},
                overwrite=True,
                kind_label="tool",
                validate_fn=lambda d: MagicMock(source_dir=d),
            )
        )

    ta = threading.Thread(target=_writer_a)
    tb = threading.Thread(target=_writer_b)
    ta.start()
    tb.start()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    assert len(errors_a) == 1 and isinstance(errors_a[0], ValueError)
    assert len(res_b) == 1
    assert (conc_dir / "tool.json").read_text(encoding="utf-8") == '{"writer": "B"}'

    # m4 + m5: umask untouched & cleanup OSError surfaced rather than swallowed
    def _spy_umask(_mask: int) -> int:
        raise AssertionError("os.umask should not be called by _write_scaffold_files_atomically")

    with monkeypatch.context() as mp:
        mp.setattr(scene_spec.os, "umask", _spy_umask)
        umask_dir = tmp_path / "no_umask_call"
        scene_spec._write_scaffold_files_atomically(
            umask_dir,
            {umask_dir / "tool.json": '{"ok": true}'},
            overwrite=False,
            kind_label="tool",
            validate_fn=lambda d: MagicMock(source_dir=d),
        )
        assert (umask_dir / "tool.json").exists()

    cu_dir = tmp_path / "cleanup_err_pack"
    cu_dir.mkdir()
    cu_file = cu_dir / "tool.json"
    cu_file.write_text('{"old": 1}', encoding="utf-8")
    real_unlink = Path.unlink

    def _fail_backup_unlink(self_path: Path, *args, **kwargs) -> None:
        if self_path.name.endswith(".bak.tmp"):
            raise OSError("EACCES simulated backup unlink error")
        return real_unlink(self_path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", _fail_backup_unlink)
        with pytest.raises(RuntimeError, match="post-commit cleanup failed"):
            scene_spec._write_scaffold_files_atomically(
                cu_dir,
                {cu_file: '{"new": 2}'},
                overwrite=True,
                kind_label="tool",
                validate_fn=lambda d: MagicMock(source_dir=d),
            )
    for leaked in cu_dir.glob("*.bak.tmp"):
        real_unlink(leaked)

    # M3 & m3: explicit "tcp_offset_m": null is rejected (only omitted key is legacy)
    for null_payload in (
        {
            "kind": "hand_eye_calibration",
            "setup": "eye_in_hand",
            "tcp_offset_m": None,
            "result": {"T_cam_to_gripper": np.eye(4).tolist()},
            "samples": [],
        },
        {
            "kind": "hand_eye_calibration",
            "setup": "eye_in_hand",
            "result": {"T_cam_to_gripper": np.eye(4).tolist(), "tcp_offset_m": None},
            "samples": [],
        },
    ):
        nf = tmp_path / "null_tcp.json"
        nf.write_text(json.dumps(null_payload), encoding="utf-8")
        with pytest.raises(CalibrationError, match="tcp_offset_m=None"):
            HandEyeCalibration.load_result(nf)
        with pytest.raises(CalibrationError, match="tcp_offset_m=None"):
            HandEyeCalibration.load_samples(nf, method="axxb", mode="eye_in_hand")

    # M4: gripper_pose requires profile_id when schema is supplied
    no_prof_sch = {"dof": 7, "arm_dof": 6, "model_joint_map": _b601dm_joint_map(), "limits": []}
    with pytest.raises(ValueError, match="profile_id"):
        calibration.gripper_pose([0.0] * 7, schema=no_prof_sch)

    # M5: _host_fk_tcp strictly requires len(positions) == sch.dof
    dm_sch = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": {
                "schema_version": 1,
                "id": "default",
                "is_stock": True,
                "kind": "gripper",
                "tcp_offset_m": [0.0, 0.0, 0.0],
                "config_digest": "v1:" + "0" * 64,
                "commissioning_required": False,
            },
        }
    )
    c_m5 = MagicMock()
    c_m5.get_schema.return_value = dm_sch
    c_m5.get_safety_describe.return_value = {
        "device": {"follower": "b601-dm"},
        "active_tool": {"id": "default", "config_digest": "v1:" + "0" * 64},
    }
    ctrl_m5 = mcp_mod.Controller(c_m5, MagicMock(), MagicMock(), auto_lease=False)
    assert ctrl_m5._host_fk_tcp([0.0] * 6, probe=True) is None
    assert ctrl_m5._host_fk_tcp([0.0] * 8, probe=True) is None
    assert ctrl_m5._host_fk_tcp([0.0] * 7, probe=True) is not None

    # m1 & m2: capture() compares JointMap._all_slots and pack_digest, and does not mutate calib.tcp_offset_m on reject
    ex_path = Path(__file__).resolve().parents[1] / "examples" / "02_hand_eye_calib.py"
    spec = importlib.util.spec_from_file_location("test_r11_hand_eye_calib", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    tool_p1 = {
        "schema_version": 1,
        "id": "ext_50mm",
        "is_stock": False,
        "kind": "gripper",
        "tcp_offset_m": [0.05, 0.0, 0.0],
        "config_digest": "v1:" + "a" * 64,
        "pack_digest": "sha256:" + "1" * 64,
        "commissioning_required": True,
    }
    tool_p2 = {**tool_p1, "pack_digest": "sha256:" + "2" * 64}
    jmap_7a = _b601dm_joint_map() + [{"sign": 1.0, "offset_rad": 0.0}]
    jmap_7b = _b601dm_joint_map() + [{"sign": -1.0, "offset_rad": 0.25}]
    sch_7a = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": jmap_7a,
            "limits": [],
            "active_tool": tool_p1,
        }
    )
    sch_7b_slot7 = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": jmap_7b,
            "limits": [],
            "active_tool": tool_p1,
        }
    )
    sch_7b_pack = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": jmap_7a,
            "limits": [],
            "active_tool": tool_p2,
        }
    )

    q7 = [0.1, 0.2, -0.3, 0.4, 0.15, float(np.pi / 2), 0.0]
    obs7 = MagicMock(joint_positions=q7, velocities=[0.0] * 7)
    mk = MagicMock(id=5, pose=Transform(), reprojection_error=0.0, corners=[])

    for mutated_sch in (sch_7b_slot7, sch_7b_pack):
        calib_m1 = HandEyeCalibration(mode="eye_in_hand", method="axxb")
        arm_m1 = MagicMock()
        arm_m1.get_schema.side_effect = [sch_7a, mutated_sch]
        arm_m1.get_observation.side_effect = [obs7, obs7]
        cam_m1 = MagicMock()
        cam_m1.trigger.return_value = [mk]
        args_m1 = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=tmp_path / "r11_m1.json")
        msg = ex_mod.capture(args_m1, arm_m1, cam_m1, calib_m1, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
        assert msg.startswith("rejected:") and "changed" in msg
        assert calib_m1.tcp_offset_m == (0.0, 0.0, 0.0)
        assert len(calib_m1.samples) == 0

    # m2: rejecting on missing marker does not mutate empty calib.tcp_offset_m
    calib_nomk = HandEyeCalibration(mode="eye_in_hand", method="axxb")
    arm_nomk = MagicMock()
    arm_nomk.get_schema.return_value = sch_7a
    arm_nomk.get_observation.return_value = obs7
    cam_nomk = MagicMock()
    cam_nomk.trigger.return_value = []
    args_nomk = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=tmp_path / "r11_nomk.json")
    msg_nomk = ex_mod.capture(
        args_nomk, arm_nomk, cam_nomk, calib_nomk, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET
    )
    assert msg_nomk.startswith("rejected:")
    assert calib_nomk.tcp_offset_m == (0.0, 0.0, 0.0)

    # m6: {"jaw_opening": {"points": None}} raises ValueError
    so101_tool = {"id": "so101_null_pts", "kind": "gripper", "robots": ["so101"], "tcp_offset": [0.01, 0.0, 0.0]}
    with monkeypatch.context() as mp:
        mp.setenv("ARMD_BIN", "")
        with pytest.raises(ValueError, match="points"):
            compute_tool_config_digest(
                so101_tool,
                "so101",
                resolved_gripper_policy={"jaw_opening": {"points": None}},
            )


def test_r12_review_fixes(tmp_path: Path, monkeypatch) -> None:
    """Regression coverage for R12 code review fixes (M1..M4, m1..m3)."""
    import importlib.util
    import math
    import os
    import stat
    import threading
    import time
    import xml.etree.ElementTree as ET
    from unittest.mock import MagicMock

    import numpy as np

    from rebot.client import ObservationSchema
    from rebot_companion import kinematics
    from rebot_companion.calibration import HandEyeCalibration, Transform
    from rebot_companion.scenes import spec as scene_spec
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback
    from rebot_companion.scenes.spec import pack_lock, validate_tool_dir

    # M1 (a): KeyboardInterrupt raised AFTER os.replace returns during overwrite restores both files & inodes
    ki_ow_dir = tmp_path / "ki_post_ow"
    ki_ow_dir.mkdir()
    p1 = ki_ow_dir / "tool.json"
    p2 = ki_ow_dir / "tool.xml"
    p1.write_text('{"id": "orig_1"}', encoding="utf-8")
    p2.write_text('<mujoco model="orig_2"/>', encoding="utf-8")
    os.chmod(p1, 0o640)
    p1_ino = p1.stat().st_ino
    p2_ino = p2.stat().st_ino
    real_replace = os.replace
    post_calls = {"n": 0}

    def _ki_after_first_commit(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        real_replace(src, dst)
        if Path(src).name.endswith(".staged.tmp") and Path(dst) == p1:
            post_calls["n"] += 1
            if post_calls["n"] == 1:
                raise KeyboardInterrupt()

    with monkeypatch.context() as mp:
        mp.setattr(scene_spec.os, "replace", _ki_after_first_commit)
        with pytest.raises(KeyboardInterrupt):
            scene_spec._write_scaffold_files_atomically(
                ki_ow_dir,
                {p1: '{"id": "new_1"}', p2: '<mujoco model="new_2"/>'},
                overwrite=True,
                kind_label="tool",
                validate_fn=lambda d: MagicMock(source_dir=d),
            )
    assert p1.read_text(encoding="utf-8") == '{"id": "orig_1"}'
    assert p2.read_text(encoding="utf-8") == '<mujoco model="orig_2"/>'
    assert stat.S_IMODE(p1.stat().st_mode) == 0o640
    assert p1.stat().st_ino == p1_ino
    assert p2.stat().st_ino == p2_ino
    assert [x.name for x in ki_ow_dir.iterdir() if x.name.endswith(".tmp")] == []

    # M1 (b): KeyboardInterrupt raised AFTER os.replace returns during new-file creation unlinks new file & dir
    ki_new_dir = tmp_path / "ki_post_new"
    np1 = ki_new_dir / "tool.json"
    np2 = ki_new_dir / "tool.xml"

    def _ki_after_new_commit(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        real_replace(src, dst)
        if Path(dst) == np1:
            raise KeyboardInterrupt()

    with monkeypatch.context() as mp:
        mp.setattr(scene_spec.os, "replace", _ki_after_new_commit)
        with pytest.raises(KeyboardInterrupt):
            scene_spec._write_scaffold_files_atomically(
                ki_new_dir,
                {np1: '{"id": "new_1"}', np2: '<mujoco model="new_2"/>'},
                overwrite=False,
                kind_label="tool",
                validate_fn=lambda d: MagicMock(source_dir=d),
            )
    assert not np1.exists() and not np2.exists() and not ki_new_dir.exists()

    # M2: concurrent reader under pack_lock(exclusive=False) never observes torn pair during writer rollback
    tear_dir = tmp_path / "tear_pack"
    tear_dir.mkdir()
    tp1 = tear_dir / "tool.json"
    tp2 = tear_dir / "tool.xml"
    v1_json = json.dumps(
        {
            "id": "v1_tool",
            "name": "v1",
            "kind": "gripper",
            "version": "1.0.0",
            "tool_xml": "tool.xml",
            "robots": ["b601dm"],
            "tcp_offset": [0.01, 0.0, 0.0],
        }
    )
    v1_xml = (
        '<mujoco model="v1_tool"><worldbody><geom name="g1" type="box" size="0.01 0.01 0.01"/></worldbody></mujoco>'
    )
    v2_json = v1_json.replace("v1_tool", "v2_tool")
    v2_xml = v1_xml.replace("v1_tool", "v2_tool")
    tp1.write_text(v1_json, encoding="utf-8")
    tp2.write_text(v1_xml, encoding="utf-8")

    writer_in_validate = threading.Event()
    observed_pairs: list[tuple[str, str]] = []

    def _slow_failing_writer() -> None:
        def _val(d: Path):
            writer_in_validate.set()
            time.sleep(0.15)
            raise ValueError("force rollback to v1")

        with pytest.raises(ValueError, match="force rollback"):
            scene_spec._write_scaffold_files_atomically(
                tear_dir,
                {tp1: v2_json, tp2: v2_xml},
                overwrite=True,
                kind_label="tool",
                validate_fn=_val,
            )

    def _concurrent_reader() -> None:
        assert writer_in_validate.wait(timeout=2.0)
        with pack_lock(tear_dir, exclusive=False):
            tm = validate_tool_dir(tear_dir)
            xml_t = (tear_dir / (tm.tool_xml or "tool.xml")).read_text(encoding="utf-8")
            observed_pairs.append((tm.id, ET.fromstring(xml_t).get("model") or ""))

    wt = threading.Thread(target=_slow_failing_writer)
    rt = threading.Thread(target=_concurrent_reader)
    wt.start()
    rt.start()
    wt.join(timeout=5.0)
    rt.join(timeout=5.0)
    assert observed_pairs == [("v1_tool", "v1_tool")]

    # M3: non-zero base TCP site pos + euler wraps tool geometry in __tool_mount_frame matching base TCP transform
    rot_base_xml = (
        '<mujoco model="rot_base"><compiler angle="degree"/>'
        '<worldbody><body name="gripper">'
        '<site name="tcp" pos="0 0 -0.10" euler="0 90 0"/>'
        "</body></worldbody></mujoco>"
    )
    tool_geom_xml = (
        '<mujoco model="t"><worldbody>'
        '<geom name="custom_pad" type="box" pos="0.02 0 0" size="0.01 0.01 0.01"/>'
        "</worldbody></mujoco>"
    )
    composed_m3 = compose_mjcf_fallback(
        rot_base_xml,
        tool_manifest={"id": "ext_rot", "kind": "suction", "tcp_offset": [0.05, 0.0, 0.0]},
        tool_xml=tool_geom_xml,
    )
    comp_root = ET.fromstring(composed_m3)
    mount_body = next((b for b in comp_root.iter("body") if b.get("name") == "__tool_mount_frame"), None)
    assert mount_body is not None
    assert np.allclose([float(v) for v in (mount_body.get("pos") or "").split()], [0.0, 0.0, -0.10], atol=1e-9)
    # Ry(90 deg) -> quat [cos(45 deg), 0, sin(45 deg), 0]
    assert np.allclose(
        [float(v) for v in (mount_body.get("quat") or "").split()],
        [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0],
        atol=1e-9,
    )
    assert mount_body.find("geom") is not None and mount_body.find("geom").get("name") == "custom_pad"
    tcp_site = next(s for s in comp_root.iter("site") if s.get("name") == "tcp")
    assert np.allclose([float(v) for v in (tcp_site.get("pos") or "").split()], [0.0, 0.0, -0.15], atol=1e-9)

    # M4: resolve_attach_body_name resolves <site name="tcp"> host body (SO-101 "gripper"), rejects unnamed host
    so_like_base = (
        '<mujoco model="so101"><worldbody>'
        '<body name="gripper"><site name="tcp" pos="0 0 -0.10"/></body>'
        "</worldbody></mujoco>"
    )
    composed_so = compose_mjcf_fallback(
        so_like_base,
        tool_manifest={"id": "so_ext", "kind": "suction", "attach_body": "end_link", "tcp_offset": [0.0, 0.0, 0.02]},
        tool_xml=tool_geom_xml,
    )
    so_root = ET.fromstring(composed_so)
    gripper_body = next(b for b in so_root.iter("body") if b.get("name") == "gripper")
    assert any(b.get("name") == "__tool_mount_frame" for b in gripper_body.findall("body"))

    unnamed_host_base = '<mujoco model="bad"><worldbody><body><site name="tcp"/></body></worldbody></mujoco>'
    with pytest.raises(ValueError, match="unnamed <body>"):
        compose_mjcf_fallback(
            unnamed_host_base,
            tool_manifest={"id": "so_ext", "kind": "suction", "tcp_offset": [0.0, 0.0, 0.02]},
            tool_xml=tool_geom_xml,
        )

    so101_shipped = Path("/home/harvest/project/rebot-armd-public/sim/mujoco/models/so_arm101_scene.xml")
    if so101_shipped.is_file():
        composed_shipped = compose_mjcf_fallback(
            so101_shipped.read_text(encoding="utf-8"),
            tool_manifest={
                "id": "so_shipped_ext",
                "kind": "suction",
                "robots": ["so101"],
                "replace_bodies": [],
                "replace_geoms": [],
                "replace_equalities": [],
                "replace_actuators": [],
                "tcp_offset": [0.0, 0.0, 0.02],
            },
            tool_xml=tool_geom_xml,
        )
        shipped_root = ET.fromstring(composed_shipped)
        shipped_gripper = next(b for b in shipped_root.iter("body") if b.get("name") == "gripper")
        assert any(b.get("name") == "__tool_mount_frame" for b in shipped_gripper.findall("body"))

    # m1: _stage_temp_bytes reports unlink OSError instead of swallowing when staging fails
    real_unlink = Path.unlink

    def _fail_staged_unlink(self_path: Path, *args, **kwargs) -> None:
        if self_path.name.endswith(".staged.tmp"):
            raise OSError("EIO simulated temp unlink failure")
        return real_unlink(self_path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(scene_spec.os, "chmod", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("EPERM chmod")))
        mp.setattr(Path, "unlink", _fail_staged_unlink)
        with pytest.raises(RuntimeError, match="temp cleanup failed"):
            scene_spec._stage_temp_bytes(tmp_path / "m1_stage_target.txt", b"hello", mode=0o640)
    for leaked in tmp_path.glob(".m1_stage_target.txt.*.staged.tmp"):
        real_unlink(leaked)

    # m2 & m3: 02_hand_eye_calib.py enforces len(obs.positions)==sch.dof, checks profile_id/dof, rolls back on save fail
    ex_path = Path(__file__).resolve().parents[1] / "examples" / "02_hand_eye_calib.py"
    spec = importlib.util.spec_from_file_location("test_r12_hand_eye_calib", ex_path)
    assert spec is not None and spec.loader is not None
    ex_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex_mod)

    dm_sch = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": {
                "schema_version": 1,
                "id": "ext_50mm",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.05, 0.0, 0.0],
                "config_digest": "v1:" + "a" * 64,
                "commissioning_required": True,
            },
        }
    )
    rs_sch = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 6,
            "profile_id": "b601rs",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
            "active_tool": {
                "schema_version": 1,
                "id": "ext_50mm",
                "is_stock": False,
                "kind": "gripper",
                "tcp_offset_m": [0.05, 0.0, 0.0],
                "config_digest": "v1:" + "a" * 64,
                "commissioning_required": True,
            },
        }
    )
    q7 = [0.1, 0.2, -0.3, 0.4, 0.15, float(np.pi / 2), 0.0]
    obs6 = MagicMock(joint_positions=q7[:6], velocities=[0.0] * 6)
    obs7 = MagicMock(joint_positions=q7, velocities=[0.0] * 7)
    obs8 = MagicMock(joint_positions=q7 + [0.0], velocities=[0.0] * 8)
    mk = MagicMock(id=2, pose=Transform(), reprojection_error=0.0, corners=[])

    # m2: wrong joint count under dof=7 rejected on first or second observation
    for bad_obs in (obs6, obs8):
        arm_cnt = MagicMock()
        arm_cnt.get_schema.return_value = dm_sch
        arm_cnt.get_observation.return_value = bad_obs
        args_cnt = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=tmp_path / "cnt.json")
        msg_cnt = ex_mod.capture(
            args_cnt, arm_cnt, MagicMock(), HandEyeCalibration(), kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET
        )
        assert msg_cnt.startswith("rejected:") and "expected 7" in msg_cnt

    # m2: profile_id/dof switch (b601dm/7 -> b601rs/6) during trigger rejected
    arm_prof = MagicMock()
    arm_prof.get_schema.side_effect = [dm_sch, rs_sch]
    arm_prof.get_observation.side_effect = [obs7, obs7]
    cam_prof = MagicMock()
    cam_prof.trigger.return_value = [mk]
    calib_prof = HandEyeCalibration()
    args_prof = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=tmp_path / "prof.json")
    msg_prof = ex_mod.capture(
        args_prof, arm_prof, cam_prof, calib_prof, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET
    )
    assert msg_prof.startswith("rejected:") and "changed" in msg_prof
    assert len(calib_prof.samples) == 0

    # m3: save_to_file OSError rolls back in-memory sample, marker_id & tcp_offset_m so retry succeeds
    calib_rb = HandEyeCalibration(mode="eye_in_hand", method="axxb")
    arm_rb = MagicMock()
    arm_rb.get_schema.return_value = dm_sch
    arm_rb.get_observation.return_value = obs7
    cam_rb = MagicMock()
    cam_rb.trigger.return_value = [mk]
    samples_rb = tmp_path / "rb_samples.json"
    args_rb = MagicMock(vel_threshold=0.02, trigger_wait_ms=100, marker_id=None, samples=samples_rb)
    with monkeypatch.context() as mp:
        mp.setattr(calib_rb, "save_to_file", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            ex_mod.capture(args_rb, arm_rb, cam_rb, calib_rb, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
    assert calib_rb.samples == []
    assert calib_rb.marker_id is None
    assert calib_rb.tcp_offset_m == (0.0, 0.0, 0.0)

    msg_retry = ex_mod.capture(args_rb, arm_rb, cam_rb, calib_rb, kinematics.DEFAULT_SIGN, kinematics.DEFAULT_OFFSET)
    assert msg_retry.startswith("captured #1:")
    assert len(calib_rb.samples) == 1
    assert calib_rb.marker_id == 2
    assert calib_rb.tcp_offset_m == (0.05, 0.0, 0.0)


def test_r13_review_fixes(tmp_path: Path, monkeypatch) -> None:
    """Regression coverage for final 3 Majors and 2 Minors (R13)."""
    import threading
    import time
    import xml.etree.ElementTree as ET
    from unittest.mock import MagicMock

    from rebot.client import ObservationSchema
    from rebot_companion import calibration
    from rebot_companion.calibration import CalibrationError, HandEyeResult, Transform
    from rebot_companion.scenes import spec as scene_spec
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback, export_static_bundle

    # M1: export_static_bundle reads candidate tool_packs atomically under pack_lock(exclusive=False)
    cand_dir = tmp_path / "cand_tool"
    cand_dir.mkdir()
    c_json = cand_dir / "tool.json"
    c_xml = cand_dir / "tool.xml"
    v1_j = json.dumps(
        {
            "id": "cand_v1",
            "name": "cand_v1",
            "kind": "gripper",
            "version": "1.0.0",
            "tool_xml": "tool.xml",
            "robots": ["b601dm"],
            "tcp_offset": [0.01, 0.0, 0.0],
        }
    )
    v1_x = '<mujoco model="cand_v1"><worldbody><geom name="g" type="box" size="0.01 0.01 0.01"/></worldbody></mujoco>'
    v2_j = v1_j.replace("cand_v1", "cand_v2")
    v2_x = v1_x.replace("cand_v1", "cand_v2")
    c_json.write_text(v1_j, encoding="utf-8")
    c_xml.write_text(v1_x, encoding="utf-8")

    sc_dir = tmp_path / "cand_scene"
    sc_dir.mkdir()
    (sc_dir / "scene.json").write_text(
        json.dumps(
            {
                "id": "cand_scene",
                "name": "Cand Scene",
                "version": "1.0.0",
                "world_xml": "world.xml",
                "robots": ["b601dm"],
                "default_tool": "default",
                "recommended_tools": [str(cand_dir)],
            }
        ),
        encoding="utf-8",
    )
    (sc_dir / "world.xml").write_text(
        '<mujoco model="w"><worldbody><geom name="floor" type="plane" size="1 1 0.1"/></worldbody></mujoco>',
        encoding="utf-8",
    )

    writer_in_val = threading.Event()

    def _failing_tool_writer() -> None:
        def _val(d: Path):
            writer_in_val.set()
            time.sleep(0.15)
            raise ValueError("abort v2")

        with pytest.raises(ValueError, match="abort v2"):
            scene_spec._write_scaffold_files_atomically(
                cand_dir,
                {c_json: v2_j, c_xml: v2_x},
                overwrite=True,
                kind_label="tool",
                validate_fn=_val,
            )

    out_bundle_dir = tmp_path / "bundle_out"
    wt = threading.Thread(target=_failing_tool_writer)
    wt.start()
    assert writer_in_val.wait(timeout=2.0)
    export_static_bundle(
        out_bundle_dir,
        scene_id=str(sc_dir),
        tool_id="default",
        robot="b601dm",
        allow_fallback=True,
    )
    wt.join(timeout=5.0)
    bundle_obj = json.loads((out_bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    tp_entry = bundle_obj["tool_packs"][str(cand_dir)]
    assert tp_entry["tool_manifest"]["id"] == "cand_v1"
    assert ET.fromstring(tp_entry["tool_xml"]).get("model") == "cand_v1"

    # M2: <site name="tcp"> directly under <worldbody> (no host <body>) fails closed
    worldbody_tcp_base = (
        '<mujoco model="wb_tcp"><worldbody>'
        '<site name="tcp" pos="0 0 0"/>'
        '<body name="end_link" pos="0 0 0.2"/>'
        "</worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="no host <body>"):
        compose_mjcf_fallback(
            worldbody_tcp_base,
            tool_manifest={"id": "ext", "kind": "suction", "tcp_offset": [0.02, 0.0, 0.0]},
        )

    # M3: gripper_pose and cam_to_base enforce len(joints) == schema_dof
    dm_sch = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "profile_id": "b601dm",
            "model_joint_map": _b601dm_joint_map(),
            "limits": [],
        }
    )
    he_dm = HandEyeResult(setup="eye_in_hand", transform=Transform())
    for wrong_len in ([0.0] * 6, [0.0] * 8):
        with pytest.raises(CalibrationError, match="requires 7 joint positions"):
            calibration.gripper_pose(wrong_len, schema=dm_sch)
        with pytest.raises(CalibrationError, match="requires 7 joint positions"):
            he_dm.cam_to_base(wrong_len, schema=dm_sch)

    # m1: interruption partway through building `plan` cleans up ALL created .staged.tmp files
    m1_dir = tmp_path / "partial_plan_pack"
    m1_dir.mkdir()
    mp1 = m1_dir / "tool.json"
    mp2 = m1_dir / "tool.xml"
    mp1.write_text('{"id": "orig_1"}', encoding="utf-8")
    mp2.write_text('<mujoco model="orig_2"/>', encoding="utf-8")

    real_uuid4 = scene_spec.uuid.uuid4
    uuid_calls = {"n": 0}

    def _interrupt_second_plan_uuid():
        uuid_calls["n"] += 1
        # First 2 uuid4 calls come from _stage_temp_bytes (if no mode), actually mode!=None calls uuid4 once per file
        # (2), then plan construction calls uuid4 once per file -> interrupt on the 4th call (midway through plan!).
        if uuid_calls["n"] == 4:
            raise KeyboardInterrupt("mid-plan interrupt")
        return real_uuid4()

    with monkeypatch.context() as mp:
        mp.setattr(scene_spec.uuid, "uuid4", _interrupt_second_plan_uuid)
        with pytest.raises(KeyboardInterrupt, match="mid-plan interrupt"):
            scene_spec._write_scaffold_files_atomically(
                m1_dir,
                {mp1: '{"id": "new_1"}', mp2: '<mujoco model="new_2"/>'},
                overwrite=True,
                kind_label="tool",
                validate_fn=lambda d: MagicMock(source_dir=d),
            )
    assert [x.name for x in m1_dir.iterdir() if x.name.endswith(".tmp")] == []
    assert mp1.read_text(encoding="utf-8") == '{"id": "orig_1"}'
    assert mp2.read_text(encoding="utf-8") == '<mujoco model="orig_2"/>'

    # m2: colliding __tool_mount_frame in tool_xml gets unique mount body name (__tool_mount_frame_1)
    base_offset = (
        '<mujoco model="off"><worldbody><body name="end_link">'
        '<site name="tcp" pos="0 0 0.05"/></body></worldbody></mujoco>'
    )
    colliding_tool_xml = (
        '<mujoco model="coll"><worldbody>'
        '<body name="__tool_mount_frame"><geom name="inner_g" type="box" size="0.01 0.01 0.01"/></body>'
        "</worldbody></mujoco>"
    )
    composed_coll = compose_mjcf_fallback(
        base_offset,
        tool_manifest={"id": "coll_tool", "kind": "suction", "tcp_offset": [0.02, 0.0, 0.0]},
        tool_xml=colliding_tool_xml,
    )
    coll_root = ET.fromstring(composed_coll)
    body_names = [b.get("name") for b in coll_root.iter("body") if b.get("name")]
    assert len(body_names) == len(set(body_names)), f"duplicate body names: {body_names}"
    assert "__tool_mount_frame" in body_names
    assert "__tool_mount_frame_1" in body_names


def test_r14_review_fixes(tmp_path: Path, monkeypatch) -> None:
    """Regression coverage: export_static_bundle acquires pack_lock before checking manifest existence."""
    import os
    import threading
    import time
    import xml.etree.ElementTree as ET
    from unittest.mock import MagicMock

    from rebot_companion.scenes import spec as scene_spec
    from rebot_companion.scenes.bundle_export import export_static_bundle

    cand_dir = tmp_path / "swap_tool"
    cand_dir.mkdir()
    c_json = cand_dir / "tool.json"
    c_xml = cand_dir / "tool.xml"
    v1_j = json.dumps(
        {
            "id": "swap_v1",
            "name": "swap_v1",
            "kind": "gripper",
            "version": "1.0.0",
            "tool_xml": "tool.xml",
            "robots": ["b601dm"],
            "tcp_offset": [0.01, 0.0, 0.0],
        }
    )
    v1_x = '<mujoco model="swap_v1"><worldbody><geom name="g" type="box" size="0.01 0.01 0.01"/></worldbody></mujoco>'
    v2_j = v1_j.replace("swap_v1", "swap_v2")
    v2_x = v1_x.replace("swap_v1", "swap_v2")
    c_json.write_text(v1_j, encoding="utf-8")
    c_xml.write_text(v1_x, encoding="utf-8")

    sc_dir = tmp_path / "swap_scene"
    sc_dir.mkdir()
    (sc_dir / "scene.json").write_text(
        json.dumps(
            {
                "id": "swap_scene",
                "name": "Swap Scene",
                "version": "1.0.0",
                "world_xml": "world.xml",
                "robots": ["b601dm"],
                "default_tool": "default",
                "recommended_tools": [str(cand_dir)],
            }
        ),
        encoding="utf-8",
    )
    (sc_dir / "world.xml").write_text(
        '<mujoco model="w"><worldbody><geom name="floor" type="plane" size="1 1 0.1"/></worldbody></mujoco>',
        encoding="utf-8",
    )

    between_renames = threading.Event()
    real_replace = os.replace

    def _pause_between_backup_and_install(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        real_replace(src, dst)
        if Path(src) == c_json and Path(dst).name.endswith(".bak.tmp"):
            # c_json is momentarily absent from disk here while LOCK_EX is held.
            between_renames.set()
            time.sleep(0.15)

    def _run_writer() -> None:
        scene_spec._write_scaffold_files_atomically(
            cand_dir,
            {c_json: v2_j, c_xml: v2_x},
            overwrite=True,
            kind_label="tool",
            validate_fn=lambda d: MagicMock(source_dir=d),
        )

    out_bundle_dir = tmp_path / "bundle_out"
    with monkeypatch.context() as mp:
        mp.setattr(scene_spec.os, "replace", _pause_between_backup_and_install)
        wt = threading.Thread(target=_run_writer)
        wt.start()
        assert between_renames.wait(timeout=2.0)
        export_static_bundle(
            out_bundle_dir,
            scene_id=str(sc_dir),
            tool_id=str(cand_dir),
            robot="b601dm",
            allow_fallback=True,
        )
        wt.join(timeout=5.0)

    bundle_obj = json.loads((out_bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    assert bundle_obj["tool_id"] == "swap_v2"
    tp_entry = bundle_obj["tool_packs"][str(cand_dir)]
    assert tp_entry["tool_manifest"]["id"] == "swap_v2"
    assert ET.fromstring(tp_entry["tool_xml"]).get("model") == "swap_v2"
