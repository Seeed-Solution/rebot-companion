"""Adapter for validating and deploying compiled real2sim scene packs via ``rebot_companion.scenes``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rebot_companion.scenes.client import ArmdSandboxClient, validate_scene_tool_pack_files
from rebot_companion.scenes.spec import SceneManifest, validate_scene_dir

from ..compile_mujoco import (
    _read_pack_files_bounded,
    assert_obj_no_mtllib,
    assert_xml_no_inline_mesh,
)


def validate_rebot_scene_pack(pack_dir: str | Path, *, wasm_compat: bool = False) -> SceneManifest:
    """Validate a compiled scene pack against ``rebot_companion.scenes`` and optional WASM budgets."""
    if wasm_compat:
        root = Path(pack_dir).expanduser().resolve()
        decoded = _read_pack_files_bounded(root)
        for rel, data in decoded.items():
            low = rel.lower()
            if low.endswith(".obj"):
                assert_obj_no_mtllib(data, rel)
            elif low.endswith(".xml"):
                assert_xml_no_inline_mesh(data, rel)
        validate_scene_tool_pack_files("scene", decoded)
    return validate_scene_dir(pack_dir)


def deploy_rebot_scene_pack(
    pack_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    activate: bool = False,
    mode: str = "sim",
    tool: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Validate, upload, and optionally activate a compiled scene pack on ``armd``."""
    manifest = validate_rebot_scene_pack(pack_dir)
    client = ArmdSandboxClient(base_url=f"http://{host}:{int(port)}")
    upload_res = client.upload_scene_pack(pack_id=manifest.id, pack_dir=pack_dir)
    result: dict[str, Any] = {
        "manifest": manifest.to_dict(),
        "upload": upload_res,
    }
    if activate:
        result["activate"] = client.activate(
            mode,
            scene=manifest.id,
            tool=tool,
            seed=seed,
        )
    return result
