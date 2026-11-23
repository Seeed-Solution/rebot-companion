"""Resource-bound and safety hardening tests for real2sim (review fixes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rebot_companion.real2sim.compile_mujoco import (
    MAX_OFFSCREEN_DIM,
    compile_mujoco_scene_pack,
    validate_xml_safe,
)
from rebot_companion.real2sim.spec import SceneObjectSpec, SceneSpec
from rebot_companion.real2sim.verify import verify_scene_pack


def _box_pack(tmp_path: Path, name: str = "pack", pose_x: float = 0.25) -> Path:
    spec = SceneSpec(
        id="hardening_scene",
        table_z=0.0,
        objects=[
            SceneObjectSpec(
                id="target_box",
                kind="box",
                size_m=[0.08, 0.08, 0.08],
                pose=[pose_x, 0.0, 0.0, 0.0, 0.0, 0.0],
                pose_anchor="bottom",
                fixed=True,
            )
        ],
    )
    return compile_mujoco_scene_pack(spec, tmp_path / name)


# ---- offscreen framebuffer bounds ---------------------------------------------------


@pytest.mark.parametrize(
    "global_attrs",
    [
        'offwidth="100000" offheight="480"',
        'offwidth="640" offheight="100000"',
        'offwidth="4096" offheight="4096"',  # each dim within bound, total pixels over
        'offwidth="-1" offheight="480"',
        'offwidth="abc" offheight="480"',
    ],
)
def test_xml_guard_rejects_unbounded_offscreen_size(global_attrs: str):
    xml = f"<mujoco><visual><global {global_attrs}/></visual><worldbody/></mujoco>"
    with pytest.raises(ValueError, match="offscreen|offwidth|offheight"):
        validate_xml_safe(xml)


def test_xml_guard_accepts_bounded_offscreen_size():
    validate_xml_safe('<mujoco><visual><global offwidth="1280" offheight="720"/></visual><worldbody/></mujoco>')


@pytest.mark.parametrize(
    "elem",
    [
        '<asset><texture name="t" type="2d" builtin="checker" width="100000" height="8"/></asset>',
        '<asset><texture name="t" type="2d" builtin="checker" width="4096" height="4097"/></asset>',
        '<size memory="64G"/>',
        '<size memory="lots"/>',
    ],
)
def test_xml_guard_rejects_unbounded_texture_and_arena(elem: str):
    with pytest.raises(ValueError, match="texture|memory"):
        validate_xml_safe(f"<mujoco>{elem}<worldbody/></mujoco>")


def test_xml_guard_accepts_bounded_texture_and_arena():
    validate_xml_safe(
        '<mujoco><size memory="64M"/><asset><texture name="t" type="2d" builtin="checker" '
        'width="512" height="512"/></asset><worldbody/></mujoco>'
    )


def test_verify_rejects_huge_offscreen_in_world_xml(tmp_path: Path):
    pack = _box_pack(tmp_path)
    world = pack / "world.xml"
    text = world.read_text(encoding="utf-8")
    world.write_text(
        text.replace("<worldbody>", '<visual><global offwidth="60000" offheight="60000"/></visual><worldbody>', 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="offscreen"):
        verify_scene_pack(pack, duration_s=0.05, render_dir=tmp_path / "renders")


def test_verify_rejects_huge_offscreen_in_robot_xml(tmp_path: Path):
    pack = _box_pack(tmp_path)
    robot = tmp_path / "robot.xml"
    robot.write_text(
        '<mujoco><visual><global offwidth="9000" offheight="9000"/></visual>'
        '<worldbody><body name="b" pos="-0.3 0 0.05"><geom name="g" type="box" size="0.02 0.02 0.02"/></body>'
        "</worldbody></mujoco>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="offscreen"):
        verify_scene_pack(pack, duration_s=0.05, robot_xml=robot)


def test_verify_rejects_max_render_width_above_bound(tmp_path: Path):
    pack = _box_pack(tmp_path)
    with pytest.raises(ValueError, match="max_render_width"):
        verify_scene_pack(pack, duration_s=0.05, max_render_width=MAX_OFFSCREEN_DIM + 1)


def test_verify_replaces_xml_offscreen_size_with_render_size(tmp_path: Path, monkeypatch):
    """A bounded but large XML offscreen size is not used for the renderer framebuffer."""
    import mujoco

    pack = _box_pack(tmp_path)
    world = pack / "world.xml"
    text = world.read_text(encoding="utf-8")
    world.write_text(
        text.replace("<worldbody>", '<visual><global offwidth="3000" offheight="2000"/></visual><worldbody>', 1),
        encoding="utf-8",
    )
    seen: list[tuple[int, int]] = []

    class _SpyRenderer:
        def __init__(self, model, height, width):
            seen.append((int(model.vis.global_.offwidth), int(model.vis.global_.offheight)))
            raise RuntimeError("no GL in test")

    monkeypatch.setattr(mujoco, "Renderer", _SpyRenderer)
    report = verify_scene_pack(pack, duration_s=0.05, render_dir=tmp_path / "renders")
    assert seen == [(640, 480)]
    assert "Headless render unavailable" in report.render_note
