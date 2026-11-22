"""MCP tests for real2sim tools (``real2sim_scan_asset``, ``real2sim_build_scene``, ``real2sim_verify_scene``)."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest
import trimesh

pytest.importorskip("mcp")
pytest.importorskip("mujoco")

from mcp import Client  # noqa: E402
from test_snapshot import FakeCamera, load_messages  # noqa: E402
from websockets.sync.server import serve  # noqa: E402

from rebot_companion.mcp_server import Controller, ToolFail, build_server  # noqa: E402
from rebot_companion.snapshot import DetectionClient, VideoGrabber  # noqa: E402


def _body(res) -> dict:
    texts = [c.text for c in res.content if c.type == "text"]
    return json.loads(texts[-1])


@pytest.fixture
def camera_url():
    cam = FakeCamera(load_messages(), repeat=True)
    server = serve(cam.handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}/"
    cam.stopped.set()
    server.shutdown()


@pytest.fixture
def make_ctrl(armd, camera_url):
    made = []

    def make(**kw):
        ctrl = Controller(
            armd.client,
            VideoGrabber(camera_url, backend="auto"),
            DetectionClient(armd.url),
            client_id="rebot-mcp",
            **kw,
        )
        made.append(ctrl)
        return ctrl

    yield make
    for c in made:
        c.shutdown()


@pytest.mark.asyncio
async def test_real2sim_end_to_end_scan_build_and_verify(make_ctrl, tmp_path: Path):
    allowed_root = tmp_path / "pack_root"
    allowed_root.mkdir()

    mesh_path = allowed_root / "inputs" / "block_mm.stl"
    mesh_path.parent.mkdir(parents=True)
    trimesh.creation.box(extents=[60.0, 40.0, 30.0]).export(mesh_path)

    assets_root = allowed_root / "assets"
    bundle_pack_dir = allowed_root / "scenes" / "from_bundle"
    spec_pack_dir = allowed_root / "scenes" / "from_spec"
    render_dir = allowed_root / "renders"

    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        # 1. scan_asset
        scan_res = await c.call_tool(
            "real2sim_scan_asset",
            {
                "input_mesh": str(mesh_path),
                "output_root": str(assets_root),
                "asset_id": "test_block",
                "unit": "mm",
                "mass_kg": 0.12,
                "semantic_label": "block",
                "collision": "convex_hull",
            },
        )
        assert not scan_res.is_error, scan_res.content
        meta = _body(scan_res)
        assert meta["id"] == "test_block"
        assert meta["unit_in"] == "mm"
        assert meta["size_m"] == pytest.approx([0.06, 0.04, 0.03], abs=1e-4)
        assert (assets_root / "test_block" / "asset.json").is_file()
        assert (assets_root / "test_block" / "visual.obj").is_file()

        # 2a. build_scene from capture_bundle (matching scanned asset + primitive fallback)
        capture_bundle = {
            "method": "motion_stereo",
            "table_z": 0.0,
            "robot_model": "b601dm",
            "objects": [
                {
                    "label": "block",
                    "score": 0.95,
                    "centroid_m": [0.24, 0.04, 0.02],
                    "top_z_m": 0.03,
                    "height_m": 0.03,
                    "width_m": 0.04,
                    "length_m": 0.06,
                    "yaw_deg": 15.0,
                    "n_points": 90,
                    "reproj_rms_px": 0.9,
                    "views_used": 3,
                },
                {
                    "label": "cup",
                    "score": 0.85,
                    "centroid_m": [0.28, -0.10, 0.03],
                    "top_z_m": 0.06,
                    "height_m": 0.06,
                    "width_m": 0.05,
                    "length_m": 0.05,
                    "yaw_deg": 0.0,
                    "n_points": 70,
                    "reproj_rms_px": 1.1,
                    "views_used": 3,
                },
            ],
        }
        build_bundle_res = await c.call_tool(
            "real2sim_build_scene",
            {
                "output_dir": str(bundle_pack_dir),
                "capture_bundle": capture_bundle,
                "scene_id": "bundle_scene",
                "asset_library_dir": str(assets_root),
            },
        )
        assert not build_bundle_res.is_error, build_bundle_res.content
        bundle_info = _body(build_bundle_res)
        assert bundle_info == {
            "output_dir": str(bundle_pack_dir.resolve()),
            "scene_id": "bundle_scene",
            "objects": 2,
            "mesh_count": 2,  # 1 visual + 1 hull for test_block
            "valid": True,
        }
        assert (bundle_pack_dir / "world.xml").is_file()
        assert (bundle_pack_dir / "scene.json").is_file()

        # 2b. build_scene from scene_spec
        scene_spec = {
            "id": "spec_scene",
            "objects": [
                {
                    "id": "tray_box",
                    "kind": "box",
                    "size_m": [0.06, 0.06, 0.04],
                    "pose": [0.22, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "mass_kg": 0.1,
                },
                {
                    "id": "scanned_block",
                    "kind": "asset",
                    "asset_id": "test_block",
                    "size_m": [0.06, 0.04, 0.03],
                    "pose": [0.22, 0.10, 0.0, 0.0, 0.0, 0.25],
                },
            ],
        }
        build_spec_res = await c.call_tool(
            "real2sim_build_scene",
            {
                "output_dir": str(spec_pack_dir),
                "scene_spec": scene_spec,
                "asset_library_dir": str(assets_root),
            },
        )
        assert not build_spec_res.is_error, build_spec_res.content
        spec_info = _body(build_spec_res)
        assert spec_info == {
            "output_dir": str(spec_pack_dir.resolve()),
            "scene_id": "spec_scene",
            "objects": 2,
            "mesh_count": 2,
            "valid": True,
        }

        # 3. verify_scene on both built scenes
        verify_bundle_res = await c.call_tool(
            "real2sim_verify_scene",
            {
                "pack_dir": str(bundle_pack_dir),
                "duration_s": 0.5,
                "table_z": 0.0,
                "render_dir": str(render_dir),
            },
        )
        assert not verify_bundle_res.is_error, verify_bundle_res.content
        rep_bundle = _body(verify_bundle_res)
        assert rep_bundle["ok"] is True
        assert rep_bundle["sim_time_s"] >= 0.5
        assert len(rep_bundle["bodies"]) == 2
        assert all(b["ok"] for b in rep_bundle["bodies"])

        verify_spec_res = await c.call_tool(
            "real2sim_verify_scene",
            {
                "pack_dir": str(spec_pack_dir),
                "duration_s": 0.5,
                "table_z": 0.0,
            },
        )
        assert not verify_spec_res.is_error, verify_spec_res.content
        rep_spec = _body(verify_spec_res)
        assert rep_spec["ok"] is True
        assert {b["name"] for b in rep_spec["bodies"]} == {"tray_box", "scanned_block"}


@pytest.mark.asyncio
async def test_real2sim_security_root_traversal_and_missing_root(make_ctrl, tmp_path: Path):
    allowed_root = tmp_path / "allowed"
    outside_root = tmp_path / "outside"
    sibling_prefix_root = tmp_path / "allowed_evil"
    allowed_root.mkdir()
    outside_root.mkdir()
    sibling_prefix_root.mkdir()

    in_mesh = allowed_root / "cube.stl"
    out_mesh = outside_root / "cube.stl"
    sibling_mesh = sibling_prefix_root / "cube.stl"
    trimesh.creation.box(extents=[0.04, 0.04, 0.04]).export(in_mesh)
    trimesh.creation.box(extents=[0.04, 0.04, 0.04]).export(out_mesh)
    trimesh.creation.box(extents=[0.04, 0.04, 0.04]).export(sibling_mesh)

    valid_pack = allowed_root / "valid_pack"
    outside_pack = outside_root / "outside_pack"
    outside_pack.mkdir()

    # Missing --sandbox-pack-root -> PERMISSION_DENIED on all 3 tools
    ctrl_no_root = make_ctrl()
    async with Client(build_server(ctrl_no_root)) as c_no_root:
        for tool_name, args in (
            ("real2sim_scan_asset", {"input_mesh": str(in_mesh), "output_root": str(allowed_root / "assets")}),
            ("real2sim_build_scene", {"output_dir": str(valid_pack), "scene_spec": {"id": "s1", "objects": []}}),
            ("real2sim_verify_scene", {"pack_dir": str(allowed_root)}),
        ):
            res = await c_no_root.call_tool(tool_name, args)
            assert res.is_error is True
            assert _body(res)["code"] == "PERMISSION_DENIED"

    # Configured root -> outside paths and '..' traversal rejected with PERMISSION_DENIED
    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        # Build one valid pack first so verify_scene has something real inside allowed_root
        ok_build = await c.call_tool(
            "real2sim_build_scene",
            {"output_dir": str(valid_pack), "scene_spec": {"id": "s_ok", "objects": []}},
        )
        assert not ok_build.is_error

        traversal_mesh = f"{allowed_root}/../outside/cube.stl"
        traversal_out = f"{allowed_root}/../outside/assets"
        traversal_pack = f"{allowed_root}/../outside/outside_pack"

        cases = [
            ("real2sim_scan_asset", {"input_mesh": str(out_mesh), "output_root": str(allowed_root / "assets")}),
            ("real2sim_scan_asset", {"input_mesh": str(sibling_mesh), "output_root": str(allowed_root / "assets")}),
            ("real2sim_scan_asset", {"input_mesh": str(in_mesh), "output_root": str(outside_root / "assets")}),
            ("real2sim_scan_asset", {"input_mesh": traversal_mesh, "output_root": str(allowed_root / "assets")}),
            ("real2sim_scan_asset", {"input_mesh": str(in_mesh), "output_root": traversal_out}),
            (
                "real2sim_build_scene",
                {"output_dir": str(outside_root / "scene"), "scene_spec": {"id": "s1", "objects": []}},
            ),
            (
                "real2sim_build_scene",
                {"output_dir": traversal_out, "scene_spec": {"id": "s1", "objects": []}},
            ),
            (
                "real2sim_build_scene",
                {
                    "output_dir": str(allowed_root / "s2"),
                    "scene_spec": {"id": "s2", "objects": []},
                    "asset_library_dir": str(outside_root),
                },
            ),
            (
                "real2sim_build_scene",
                {
                    "output_dir": str(allowed_root / "s3"),
                    "scene_spec": {"id": "s3", "objects": []},
                    "asset_library_dir": traversal_out,
                },
            ),
            ("real2sim_verify_scene", {"pack_dir": str(outside_pack)}),
            ("real2sim_verify_scene", {"pack_dir": traversal_pack}),
            ("real2sim_verify_scene", {"pack_dir": str(valid_pack), "render_dir": str(outside_root / "renders")}),
            ("real2sim_verify_scene", {"pack_dir": str(valid_pack), "render_dir": traversal_out}),
        ]
        for tool_name, args in cases:
            res = await c.call_tool(tool_name, args)
            assert res.is_error is True, f"Expected PERMISSION_DENIED for {tool_name} {args}"
            assert _body(res)["code"] == "PERMISSION_DENIED"


@pytest.mark.asyncio
async def test_real2sim_read_only_and_validation_errors(make_ctrl, tmp_path: Path):
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()

    # --read-only does not expose real2sim_* tools and direct Controller calls reject with PERMISSION_DENIED
    ro_ctrl = make_ctrl(read_only=True, sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ro_ctrl, read_only=True)) as ro_client:
        names = {t.name for t in (await ro_client.list_tools()).tools}
        assert "real2sim_scan_asset" not in names
        assert "real2sim_build_scene" not in names
        assert "real2sim_verify_scene" not in names

    with pytest.raises(ToolFail) as exc_scan:
        ro_ctrl.real2sim_scan_asset(str(allowed_root / "a.stl"), str(allowed_root / "out"))
    assert exc_scan.value.code == "PERMISSION_DENIED"
    with pytest.raises(ToolFail) as exc_build:
        ro_ctrl.real2sim_build_scene(str(allowed_root / "scene"), scene_spec={"id": "s1", "objects": []})
    assert exc_build.value.code == "PERMISSION_DENIED"
    with pytest.raises(ToolFail) as exc_verify:
        ro_ctrl.real2sim_verify_scene(str(allowed_root / "scene"))
    assert exc_verify.value.code == "PERMISSION_DENIED"

    # Mutually exclusive scene_spec / capture_bundle + bad inputs
    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        both = await c.call_tool(
            "real2sim_build_scene",
            {
                "output_dir": str(allowed_root / "bad_both"),
                "scene_spec": {"id": "s1", "objects": []},
                "capture_bundle": {"objects": []},
            },
        )
        assert both.is_error is True
        assert _body(both)["code"] == "INVALID_ARGUMENT"

        neither = await c.call_tool(
            "real2sim_build_scene",
            {"output_dir": str(allowed_root / "bad_neither")},
        )
        assert neither.is_error is True
        assert _body(neither)["code"] == "INVALID_ARGUMENT"

        missing_mesh = await c.call_tool(
            "real2sim_scan_asset",
            {
                "input_mesh": str(allowed_root / "missing.stl"),
                "output_root": str(allowed_root / "assets"),
            },
        )
        assert missing_mesh.is_error is True
        assert _body(missing_mesh)["code"] == "INVALID_ARGUMENT"


def test_real2sim_mcp_lazy_import_footprint():
    """Importing rebot_companion.mcp_server must not eagerly import rebot_companion.real2sim."""
    import subprocess

    repo_root = str(Path(__file__).resolve().parent.parent)
    code = (
        f"import sys\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        f"import rebot_companion.mcp_server\n"
        f"loaded = [\n"
        f"    m for m in sys.modules\n"
        f"    if m.startswith('rebot_companion.real2sim') or m in ('mujoco', 'trimesh')\n"
        f"]\n"
        f"print(repr(loaded))\n"
    )
    res = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert eval(res.stdout.strip()) == []


@pytest.mark.asyncio
async def test_real2sim_import_error_and_invalid_verify(make_ctrl, tmp_path: Path, monkeypatch):
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    mesh_path = allowed_root / "cube.stl"
    trimesh.creation.box(extents=[0.04, 0.04, 0.04]).export(mesh_path)

    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        build_res = await c.call_tool(
            "real2sim_build_scene",
            {"output_dir": str(allowed_root / "pack"), "scene_spec": {"id": "s1", "objects": []}},
        )
        assert not build_res.is_error

        bad_dur = await c.call_tool(
            "real2sim_verify_scene",
            {"pack_dir": str(allowed_root / "pack"), "duration_s": -1.0},
        )
        assert bad_dur.is_error is True
        assert _body(bad_dur)["code"] == "INVALID_ARGUMENT"

        monkeypatch.setitem(sys.modules, "coacd", None)
        no_coacd = await c.call_tool(
            "real2sim_scan_asset",
            {
                "input_mesh": str(mesh_path),
                "output_root": str(allowed_root / "assets"),
                "collision": "coacd",
            },
        )
        assert no_coacd.is_error is True
        assert _body(no_coacd)["code"] == "UNSUPPORTED"
