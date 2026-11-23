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
        assert "real2sim_inspect_bundle" in names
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


def _write_test_bundle(bundle_dir: Path, *, frame_image_targets: dict[str, Path] | None = None) -> Path:
    from PIL import Image

    bundle_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = bundle_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    img_names = ["frame_0.png", "frame_1.png"]
    for idx, fname in enumerate(img_names):
        fpath = frames_dir / fname
        if frame_image_targets and fname in frame_image_targets:
            if fpath.exists() or fpath.is_symlink():
                fpath.unlink()
            fpath.symlink_to(frame_image_targets[fname])
        else:
            arr = Image.new("RGB", (160, 120), color=(40 + idx * 40, 120, 180))
            arr.save(fpath)

    bundle = {
        "method": "motion_stereo",
        "table_z": 0.0,
        "table_check": {"n_points": 42, "median_abs_mm": 1.2, "p90_abs_mm": 2.4},
        "robot_model": "b601dm",
        "camera_intrinsics": {
            "width": 160,
            "height": 120,
            "fx": 200.0,
            "fy": 200.0,
            "cx": 80.0,
            "cy": 60.0,
            "dist": [],
        },
        "objects": [
            {
                "label": "box_item",
                "score": 0.95,
                "centroid_m": [0.25, 0.0, 0.02],
                "top_z_m": 0.04,
                "height_m": 0.04,
                "width_m": 0.06,
                "length_m": 0.06,
                "yaw_deg": 0.0,
                "n_points": 80,
                "reproj_rms_px": 0.8,
                "views_used": 2,
            }
        ],
        "failed_targets": [],
        "frames": [
            {
                "id": "frame_0",
                "image_path": "frames/frame_0.png",
                "pose_valid": True,
                "t_cam_to_world": [
                    [0.0, -1.0, 0.0, 0.25],
                    [-1.0, 0.0, 0.0, -0.04],
                    [0.0, 0.0, -1.0, 0.45],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            },
            {
                "id": "frame_1",
                "image_path": "frames/frame_1.png",
                "pose_valid": True,
                "t_cam_to_world": [
                    [0.0, -1.0, 0.0, 0.25],
                    [-1.0, 0.0, 0.0, 0.04],
                    [0.0, 0.0, -1.0, 0.45],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            },
        ],
    }
    bpath = bundle_dir / "capture_bundle.json"
    bpath.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bpath


def _write_test_robot_xml(path: Path, *, body_pos: str = "-0.25 0.0 0.10", extra_xml: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    xml = (
        "<mujoco model=\"test_robot\">\n"
        "  <worldbody>\n"
        f"    <body name=\"arm_base\" pos=\"{body_pos}\">\n"
        "      <geom name=\"link0\" type=\"box\" size=\"0.03 0.03 0.05\" contype=\"1\" conaffinity=\"1\"/>\n"
        "    </body>\n"
        "  </worldbody>\n"
        f"{extra_xml}"
        "</mujoco>\n"
    )
    path.write_text(xml, encoding="utf-8")
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_ro", "ctrl_ro"),
    [(False, False), (False, True), (True, False), (True, True)],
)
async def test_real2sim_inspect_bundle_readonly_matrix(
    make_ctrl, tmp_path: Path, server_ro: bool, ctrl_ro: bool
):
    allowed_root = tmp_path / "allowed"
    bpath = _write_test_bundle(allowed_root / "bundle")
    bev_out = allowed_root / "nonexistent_dir" / "bev.png"

    ctrl = make_ctrl(read_only=ctrl_ro, sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl, read_only=server_ro)) as c:
        res_ro = await c.call_tool("real2sim_inspect_bundle", {"bundle_path": str(bpath)})
        assert not res_ro.is_error, res_ro.content
        summary = _body(res_ro)
        assert summary["bundle_path"] == str(bpath.resolve())
        assert summary["method"] == "motion_stereo"
        assert summary["table_z"] == 0.0
        assert summary["table_check"] == {"n_points": 42, "median_abs_mm": 1.2, "p90_abs_mm": 2.4}
        assert summary["robot_model"] == "b601dm"
        assert summary["robot_mount"] is None
        assert summary["rail_pos_m"] is None
        assert summary["frame_count"] == 2
        assert summary["valid_frame_count"] == 2
        assert summary["object_count"] == 1
        assert len(summary["objects"]) == 1
        assert summary["failed_targets"] == []
        assert summary["has_intrinsics"] is True
        assert "bev" not in summary

        res_bev = await c.call_tool(
            "real2sim_inspect_bundle",
            {"bundle_path": str(bpath), "bev_output_path": str(bev_out)},
        )
        if not server_ro and not ctrl_ro:
            assert not res_bev.is_error, res_bev.content
            bev_summary = _body(res_bev)
            assert bev_out.is_file()
            assert bev_summary["bev"]["output_path"] == str(bev_out.resolve())
            assert bev_summary["bev"]["frames_used"] == ["frame_0", "frame_1"]
        else:
            assert res_bev.is_error is True
            assert _body(res_bev)["code"] == "PERMISSION_DENIED"
            assert not bev_out.exists()
            assert not bev_out.parent.exists()


@pytest.mark.asyncio
async def test_real2sim_inspect_bundle_rejects_existing_dir_and_symlinks(make_ctrl, tmp_path: Path):
    allowed_root = tmp_path / "allowed"
    outside_root = tmp_path / "outside"
    outside_root.mkdir()
    bpath = _write_test_bundle(allowed_root / "bundle")

    existing_dir = allowed_root / "existing_dir"
    existing_dir.mkdir()
    symlink_out = allowed_root / "link_bev.png"
    symlink_out.symlink_to(allowed_root / "target_bev.png")

    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        dir_res = await c.call_tool(
            "real2sim_inspect_bundle",
            {"bundle_path": str(bpath), "bev_output_path": str(existing_dir)},
        )
        assert dir_res.is_error is True
        assert _body(dir_res)["code"] == "INVALID_ARGUMENT"
        assert list(existing_dir.iterdir()) == []

        sym_res = await c.call_tool(
            "real2sim_inspect_bundle",
            {"bundle_path": str(bpath), "bev_output_path": str(symlink_out)},
        )
        assert sym_res.is_error is True
        assert _body(sym_res)["code"] == "PERMISSION_DENIED"
        assert not (allowed_root / "target_bev.png").exists()


@pytest.mark.asyncio
async def test_real2sim_transitive_bundle_and_xml_attacks(make_ctrl, tmp_path: Path):
    from PIL import Image

    allowed_root = tmp_path / "allowed"
    outside_root = tmp_path / "outside"
    outside_root.mkdir()

    secret_png = outside_root / "secret.png"
    Image.new("RGB", (160, 120), color=(255, 0, 0)).save(secret_png)

    outside_mesh = outside_root / "evil.stl"
    trimesh.creation.box(extents=[0.04, 0.04, 0.04]).export(outside_mesh)

    evil_bundle = _write_test_bundle(
        allowed_root / "evil_bundle",
        frame_image_targets={"frame_0.png": secret_png},
    )
    bev_out = allowed_root / "blocked_bev_dir" / "bev.png"

    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        # Build a valid pack first
        pack_dir = allowed_root / "valid_pack"
        build_res = await c.call_tool(
            "real2sim_build_scene",
            {"output_dir": str(pack_dir), "scene_spec": {"id": "s1", "objects": []}},
        )
        assert not build_res.is_error

        # 1. Transitive bundle frame symlink escaping root (inspect-bundle + verify)
        res_inspect = await c.call_tool(
            "real2sim_inspect_bundle",
            {"bundle_path": str(evil_bundle), "bev_output_path": str(bev_out)},
        )
        assert res_inspect.is_error is True
        assert _body(res_inspect)["code"] == "PERMISSION_DENIED"
        assert not bev_out.parent.exists()

        render_blocked_1 = allowed_root / "render_blocked_bundle"
        res_verify_bundle = await c.call_tool(
            "real2sim_verify_scene",
            {
                "pack_dir": str(pack_dir),
                "duration_s": 0.2,
                "render_dir": str(render_blocked_1),
                "compare_bundle": str(evil_bundle),
            },
        )
        assert res_verify_bundle.is_error is True
        assert _body(res_verify_bundle)["code"] == "PERMISSION_DENIED"
        assert not render_blocked_1.exists()

        # 2. Transitive XML attacks: out-of-root mesh and <include>
        evil_xml_mesh = allowed_root / "robot_evil_mesh.xml"
        evil_xml_mesh.write_text(
            "<mujoco model=\"evil\">\n"
            "  <asset><mesh name=\"m\" file=\"../outside/evil.stl\"/></asset>\n"
            "  <worldbody><body><geom type=\"mesh\" mesh=\"m\"/></body></worldbody>\n"
            "</mujoco>\n",
            encoding="utf-8",
        )
        render_blocked_2 = allowed_root / "render_blocked_xml_mesh"
        res_xml_mesh = await c.call_tool(
            "real2sim_verify_scene",
            {
                "pack_dir": str(pack_dir),
                "duration_s": 0.2,
                "render_dir": str(render_blocked_2),
                "robot_xml": str(evil_xml_mesh),
            },
        )
        assert res_xml_mesh.is_error is True
        assert _body(res_xml_mesh)["code"] in ("PERMISSION_DENIED", "INVALID_ARGUMENT")
        assert not render_blocked_2.exists()

        evil_xml_include = allowed_root / "robot_evil_include.xml"
        evil_xml_include.write_text(
            "<mujoco model=\"evil_inc\">\n"
            "  <include file=\"../outside/other.xml\"/>\n"
            "  <worldbody><body><geom type=\"box\" size=\"0.02 0.02 0.02\"/></body></worldbody>\n"
            "</mujoco>\n",
            encoding="utf-8",
        )
        render_blocked_3 = allowed_root / "render_blocked_xml_inc"
        res_xml_inc = await c.call_tool(
            "real2sim_verify_scene",
            {
                "pack_dir": str(pack_dir),
                "duration_s": 0.2,
                "render_dir": str(render_blocked_3),
                "robot_xml": str(evil_xml_include),
            },
        )
        assert res_xml_inc.is_error is True
        assert _body(res_xml_inc)["code"] == "PERMISSION_DENIED"
        assert not render_blocked_3.exists()


@pytest.mark.asyncio
async def test_real2sim_e2e_inspect_bev_and_verify_compare_robot(make_ctrl, tmp_path: Path):
    allowed_root = tmp_path / "allowed"
    bpath = _write_test_bundle(allowed_root / "bundle")
    bev_out = allowed_root / "outputs" / "bev.png"
    pack_dir = allowed_root / "scene_pack"
    render_dir = allowed_root / "renders"
    robot_xml = _write_test_robot_xml(allowed_root / "robot.xml")

    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        inspect_res = await c.call_tool(
            "real2sim_inspect_bundle",
            {"bundle_path": str(bpath), "bev_output_path": str(bev_out)},
        )
        assert not inspect_res.is_error, inspect_res.content
        inspect_data = _body(inspect_res)
        assert inspect_data["bev"]["output_path"] == str(bev_out.resolve())
        assert bev_out.is_file()

        build_res = await c.call_tool(
            "real2sim_build_scene",
            {
                "output_dir": str(pack_dir),
                "capture_bundle": json.loads(bpath.read_text(encoding="utf-8")),
                "scene_id": "e2e_scene",
            },
        )
        assert not build_res.is_error, build_res.content

        verify_res = await c.call_tool(
            "real2sim_verify_scene",
            {
                "pack_dir": str(pack_dir),
                "duration_s": 0.3,
                "table_z": 0.0,
                "render_dir": str(render_dir),
                "compare_bundle": str(bpath),
                "robot_xml": str(robot_xml),
                "overlay_alpha": 0.45,
            },
        )
        assert not verify_res.is_error, verify_res.content
        rep = _body(verify_res)
        assert rep["ok"] is True
        assert len(rep["matched_renders"]) == 2
        assert rep["robot_collisions"] == []


def test_real2sim_cli_inspect_bundle_and_verify_flags(tmp_path: Path, capsys):
    from rebot_companion.real2sim.cli import main as cli_main

    bpath = _write_test_bundle(tmp_path / "bundle")
    bev_out = tmp_path / "cli_bev.png"
    pack_dir = tmp_path / "cli_pack"
    render_dir = tmp_path / "cli_renders"
    robot_xml = _write_test_robot_xml(tmp_path / "robot.xml")

    rc_inspect = cli_main(
        [
            "inspect-bundle",
            str(bpath),
            "--bev-out",
            str(bev_out),
            "--grid-step-m",
            "0.05",
            "--px-per-m",
            "500",
        ]
    )
    assert rc_inspect == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["object_count"] == 1
    assert inspect_out["valid_frame_count"] == 2
    assert inspect_out["bev"]["output_path"] == str(bev_out.resolve())
    assert bev_out.is_file()

    rc_build = cli_main(["build", "--bundle", str(bpath), "--output", str(pack_dir), "--id", "cli_scene"])
    assert rc_build == 0
    capsys.readouterr()

    rc_verify = cli_main(
        [
            "verify",
            str(pack_dir),
            "--duration",
            "0.2",
            "--table-z",
            "0.0",
            "--render-dir",
            str(render_dir),
            "--compare-bundle",
            str(bpath),
            "--robot-xml",
            str(robot_xml),
            "--overlay-alpha",
            "0.45",
        ]
    )
    assert rc_verify == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["ok"] is True
    assert len(verify_out["matched_renders"]) == 2
    assert verify_out["robot_collisions"] == []


@pytest.mark.asyncio
async def test_real2sim_m1_cross_container_symlinks_and_snapshot_path(make_ctrl, tmp_path: Path, monkeypatch):
    from PIL import Image

    import rebot_companion.real2sim.compile_mujoco as compile_mujoco

    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    sibling_dir = allowed_root / "sibling"
    sibling_dir.mkdir()

    sibling_xml = sibling_dir / "world.xml"
    sibling_xml.write_text("<mujoco model=\"sib\"><worldbody/></mujoco>\n", encoding="utf-8")
    sibling_snap = sibling_dir / "secret_snap.jpg"
    Image.new("RGB", (64, 48), color=(10, 20, 30)).save(sibling_snap)

    pack_dir = allowed_root / "pack_with_symlink"
    pack_dir.mkdir()
    (pack_dir / "scene.json").write_text("{}", encoding="utf-8")
    (pack_dir / "world.xml").symlink_to(sibling_xml)

    # Bundle with absolute snapshot_path pointing to sibling dir still inside allowed_root
    bundle_dir = allowed_root / "bundle_abs_snap"
    bpath = _write_test_bundle(bundle_dir)
    bundle_data = json.loads(bpath.read_text(encoding="utf-8"))
    bundle_data["snapshot_path"] = str(sibling_snap)
    bpath.write_text(json.dumps(bundle_data), encoding="utf-8")

    # Monkeypatch _read_xml_bounded to fail if called for the symlinked world.xml
    read_calls: list[Path] = []
    orig_read = compile_mujoco._read_xml_bounded

    def spy_read(path: Path, *args, **kwargs):
        read_calls.append(Path(path))
        return orig_read(path, *args, **kwargs)

    monkeypatch.setattr(compile_mujoco, "_read_xml_bounded", spy_read)

    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        res_xml = await c.call_tool("real2sim_verify_scene", {"pack_dir": str(pack_dir), "duration_s": 0.1})
        assert res_xml.is_error is True
        assert _body(res_xml)["code"] == "PERMISSION_DENIED"
        assert read_calls == []

        res_snap = await c.call_tool("real2sim_inspect_bundle", {"bundle_path": str(bpath)})
        assert res_snap.is_error is True
        assert _body(res_snap)["code"] == "PERMISSION_DENIED"


@pytest.mark.asyncio
async def test_real2sim_m2_failed_calls_leave_zero_created_dirs(make_ctrl, tmp_path: Path):
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()

    # 1. Failed inspect_bundle(..., bev_output_path=...) due to missing frame image
    bpath = _write_test_bundle(allowed_root / "bundle_missing_img")
    (allowed_root / "bundle_missing_img" / "frames" / "frame_0.png").unlink()
    nested_bev = allowed_root / "bev_new_a" / "bev_new_b" / "bev.png"

    # 2. Failed verify_scene(..., render_dir=...) where verify_scene_pack returns ok=False (uncommitted)
    pack_dir = allowed_root / "pack_fail_verify"
    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        build_res = await c.call_tool(
            "real2sim_build_scene",
            {"output_dir": str(pack_dir), "scene_spec": {"id": "s_fail", "objects": []}},
        )
        assert not build_res.is_error

        before_tree = sorted(p.relative_to(allowed_root) for p in allowed_root.rglob("*"))

        res_bev = await c.call_tool(
            "real2sim_inspect_bundle",
            {"bundle_path": str(bpath), "bev_output_path": str(nested_bev)},
        )
        assert res_bev.is_error is True
        assert _body(res_bev)["code"] == "INVALID_ARGUMENT"
        after_bev_tree = sorted(p.relative_to(allowed_root) for p in allowed_root.rglob("*"))
        assert after_bev_tree == before_tree

        # verify_scene_pack returns report.ok=False (missing compare_bundle frame image -> zero matched renders)
        nested_render = allowed_root / "render_new_a" / "render_new_b"
        res_verify = await c.call_tool(
            "real2sim_verify_scene",
            {
                "pack_dir": str(pack_dir),
                "duration_s": 0.1,
                "render_dir": str(nested_render),
                "compare_bundle": str(bpath),
            },
        )
        assert not res_verify.is_error
        rep = _body(res_verify)
        assert rep["ok"] is False
        after_verify_tree = sorted(p.relative_to(allowed_root) for p in allowed_root.rglob("*"))
        assert after_verify_tree == before_tree


def test_real2sim_m3_cli_refuses_bev_overwriting_bundle_json(tmp_path: Path):
    from rebot_companion.real2sim.cli import main as cli_main

    bpath = _write_test_bundle(tmp_path / "bundle")
    original_bytes = bpath.read_bytes()

    rc = cli_main(["inspect-bundle", str(bpath), "--bev-out", str(bpath)])
    assert rc != 0
    assert bpath.read_bytes() == original_bytes


def test_real2sim_m1_m2_tilde_runtime_error_and_entity_filename(make_ctrl, tmp_path: Path):
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))

    # m1: unresolvable ~user path maps cleanly to INVALID_ARGUMENT instead of raising RuntimeError
    with pytest.raises(ToolFail) as exc_tilde:
        ctrl._resolve_real2sim_path("~nonexistent_rebot_user_99999/file.json", must_exist=False, allow_file=True)
    assert exc_tilde.value.code == "INVALID_ARGUMENT"

    # m2: missing image named 'entity_frame.jpg' must return INVALID_ARGUMENT, not PERMISSION_DENIED
    bpath = _write_test_bundle(allowed_root / "bundle_entity")
    data = json.loads(bpath.read_text(encoding="utf-8"))
    data["frames"][0]["image_path"] = "frames/entity_frame.jpg"
    bpath.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ToolFail) as exc_entity:
        ctrl.real2sim_inspect_bundle(
            str(bpath),
            bev_output_path=str(allowed_root / "entity_bev_out" / "bev.png"),
        )
    assert exc_entity.value.code == "INVALID_ARGUMENT"
    assert not (allowed_root / "entity_bev_out").exists()


@pytest.mark.asyncio
async def test_real2sim_m3_m4_grid_step_bounds_and_cli_mcp_summary_parity(make_ctrl, tmp_path: Path, capsys):
    from rebot_companion.real2sim.cli import main as cli_main

    allowed_root = tmp_path / "allowed"
    bpath = _write_test_bundle(allowed_root / "bundle")
    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))

    # m3: Controller boundary check (0.0 < grid_step_m <= 1.0, finite)
    ok_res = ctrl.real2sim_inspect_bundle(str(bpath), grid_step_m=1.0)
    assert ok_res["object_count"] == 1
    for bad_step in (0.0, -0.05, 1.0001, 2.0, float("nan"), float("inf")):
        with pytest.raises(ToolFail) as exc_step:
            ctrl.real2sim_inspect_bundle(str(bpath), grid_step_m=bad_step)
        assert exc_step.value.code == "INVALID_ARGUMENT"

    # m3: CLI boundary check
    assert cli_main(["inspect-bundle", str(bpath), "--grid-step-m", "1.0"]) == 0
    cli_ok_summary = json.loads(capsys.readouterr().out)
    for bad_cli_step in ("0.0", "-0.05", "1.5", "nan", "inf"):
        assert cli_main(["inspect-bundle", str(bpath), "--grid-step-m", bad_cli_step]) != 0

    # m3 + m4: MCP schema rejects > 1.0 and MCP summary matches CLI summary on common fields
    async with Client(build_server(ctrl)) as c:
        mcp_res = await c.call_tool(
            "real2sim_inspect_bundle",
            {"bundle_path": str(bpath), "grid_step_m": 1.0},
        )
        assert not mcp_res.is_error, mcp_res.content
        mcp_summary = _body(mcp_res)
        assert mcp_summary == cli_ok_summary

        bad_mcp = await c.call_tool(
            "real2sim_inspect_bundle",
            {"bundle_path": str(bpath), "grid_step_m": 1.5},
        )
        assert bad_mcp.is_error is True


@pytest.mark.asyncio
async def test_real2sim_r2_top_level_robot_xml_symlink_rejected(make_ctrl, tmp_path: Path, monkeypatch):
    import rebot_companion.real2sim.compile_mujoco as compile_mujoco

    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    sibling_dir = allowed_root / "sibling"
    sibling_dir.mkdir()
    sibling_robot = sibling_dir / "robot.xml"
    sibling_robot.write_text('<mujoco model="sib_robot"><worldbody/></mujoco>\n', encoding="utf-8")

    robot_dir = allowed_root / "robot_dir"
    robot_dir.mkdir()
    top_level_symlink = robot_dir / "robot.xml"
    top_level_symlink.symlink_to(sibling_robot)

    pack_dir = allowed_root / "valid_pack"
    read_calls: list[Path] = []
    orig_read = compile_mujoco._read_xml_bounded

    def spy_read(path: Path, *args, **kwargs):
        read_calls.append(Path(path))
        return orig_read(path, *args, **kwargs)

    monkeypatch.setattr(compile_mujoco, "_read_xml_bounded", spy_read)

    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        build_res = await c.call_tool(
            "real2sim_build_scene",
            {"output_dir": str(pack_dir), "scene_spec": {"id": "s_r2", "objects": []}},
        )
        assert not build_res.is_error

        res = await c.call_tool(
            "real2sim_verify_scene",
            {"pack_dir": str(pack_dir), "duration_s": 0.1, "robot_xml": str(top_level_symlink)},
        )
        assert res.is_error is True
        assert _body(res)["code"] == "PERMISSION_DENIED"
        assert read_calls == []


@pytest.mark.asyncio
async def test_real2sim_r2_nonexistent_output_root_cleaned_on_bev_failure(make_ctrl, tmp_path: Path, monkeypatch):
    import rebot_companion.real2sim.bev as bev_mod

    bundle_root = tmp_path / "bundle_root"
    output_root = tmp_path / "bev_output_root"
    bpath = _write_test_bundle(bundle_root / "bundle")
    assert not output_root.exists()

    def failing_bev(_bundle, _bundle_dir, out_path: Path, **_kwargs):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raise ValueError("simulated bev failure")

    monkeypatch.setattr(bev_mod, "build_metric_bev", failing_bev)

    ctrl = make_ctrl(sandbox_pack_roots=(bundle_root, output_root))
    nested_bev = output_root / "sub_a" / "sub_b" / "bev.png"
    async with Client(build_server(ctrl)) as c:
        res = await c.call_tool(
            "real2sim_inspect_bundle",
            {"bundle_path": str(bpath), "bev_output_path": str(nested_bev)},
        )
        assert res.is_error is True
        assert _body(res)["code"] == "INVALID_ARGUMENT"
        assert not nested_bev.parent.exists()
        assert not output_root.exists()


def test_real2sim_r2_memory_error_cleans_dirs_and_propagates(make_ctrl, tmp_path: Path, monkeypatch):
    import rebot_companion.real2sim.bev as bev_mod

    allowed_root = tmp_path / "allowed"
    bpath = _write_test_bundle(allowed_root / "bundle")
    nested_bev = allowed_root / "mem_err_a" / "mem_err_b" / "bev.png"

    def oom_bev(_bundle, _bundle_dir, out_path: Path, **_kwargs):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raise MemoryError("simulated oom")

    monkeypatch.setattr(bev_mod, "build_metric_bev", oom_bev)

    ctrl = make_ctrl(sandbox_pack_roots=(allowed_root,))
    with pytest.raises(MemoryError, match="simulated oom"):
        ctrl.real2sim_inspect_bundle(str(bpath), bev_output_path=str(nested_bev))
    assert not (allowed_root / "mem_err_a").exists()

