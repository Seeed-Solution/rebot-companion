"""Adapter for validating and deploying compiled real2sim scene packs via ``rebot_companion.scenes``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rebot_companion.scenes.client import ArmdSandboxClient
from rebot_companion.scenes.spec import SceneManifest, validate_scene_dir


def validate_rebot_scene_pack(pack_dir: str | Path) -> SceneManifest:
    """Validate a compiled scene pack against ``rebot_companion.scenes`` manifest and XML rules."""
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
