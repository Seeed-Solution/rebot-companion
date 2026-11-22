"""Headless MuJoCo stability verification and optional rendering for compiled scene packs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .compile_mujoco import build_standalone_verify_xml


@dataclass
class BodyVerifyResult:
    """Physics verification summary for a single free-joint body."""

    name: str
    initial_pos: list[float]
    final_pos: list[float]
    displacement_m: float
    max_speed_mps: float
    min_z_m: float
    has_nan: bool
    ok: bool
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "initial_pos": list(self.initial_pos),
            "final_pos": list(self.final_pos),
            "displacement_m": self.displacement_m,
            "max_speed_mps": self.max_speed_mps,
            "min_z_m": self.min_z_m,
            "has_nan": self.has_nan,
            "ok": self.ok,
            "issues": list(self.issues),
        }


@dataclass
class VerifyReport:
    """Overall physics and rendering verification report for a compiled scene pack."""

    ok: bool
    sim_time_s: float
    bodies: list[BodyVerifyResult] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    renders: list[str] = field(default_factory=list)
    render_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "sim_time_s": self.sim_time_s,
            "bodies": [b.to_dict() for b in self.bodies],
            "issues": list(self.issues),
            "renders": list(self.renders),
            "render_note": self.render_note,
        }


def verify_scene_pack(
    pack_dir: str | Path,
    *,
    duration_s: float = 2.0,
    table_z: float = 0.0,
    max_displacement_m: float = 0.25,
    max_speed_mps: float = 5.0,
    min_z_margin_m: float = 0.05,
    render_dir: str | Path | None = None,
) -> VerifyReport:
    """Simulate a compiled scene pack in MuJoCo and check stability invariants."""
    import mujoco

    if duration_s < 0.0 or not math.isfinite(duration_s):
        raise ValueError(f"duration_s must be non-negative and finite, got {duration_s!r}")

    pack = Path(pack_dir).expanduser().resolve()
    xml_str = build_standalone_verify_xml(pack, table_z=table_z)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    tracked: list[dict[str, Any]] = []
    for jnt_id in range(model.njnt):
        if model.jnt_type[jnt_id] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        body_id = int(model.jnt_bodyid[jnt_id])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        qpos_adr = int(model.jnt_qposadr[jnt_id])
        dof_adr = int(model.jnt_dofadr[jnt_id])
        init_pos = np.array(data.qpos[qpos_adr : qpos_adr + 3], dtype=np.float64)
        tracked.append(
            {
                "name": name,
                "qpos_adr": qpos_adr,
                "dof_adr": dof_adr,
                "init_pos": init_pos,
                "max_speed": 0.0,
                "min_z": float(init_pos[2]) if np.isfinite(init_pos[2]) else float("nan"),
                "has_nan": bool(not np.all(np.isfinite(init_pos))),
            }
        )

    global_nan = bool(not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)))

    while data.time < duration_s and not global_nan:
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            global_nan = True
        for item in tracked:
            q_adr = item["qpos_adr"]
            d_adr = item["dof_adr"]
            q_slice = data.qpos[q_adr : q_adr + 7]
            v_slice = data.qvel[d_adr : d_adr + 6]
            if not np.all(np.isfinite(q_slice)) or not np.all(np.isfinite(v_slice)):
                item["has_nan"] = True
                continue
            speed = float(np.linalg.norm(v_slice[:3]))
            if speed > item["max_speed"]:
                item["max_speed"] = speed
            z_val = float(q_slice[2])
            if math.isnan(item["min_z"]) or z_val < item["min_z"]:
                item["min_z"] = z_val
        if global_nan:
            break

    body_results: list[BodyVerifyResult] = []
    all_issues: list[str] = []
    if global_nan:
        all_issues.append("Simulation state contains NaN or Inf values")

    for item in tracked:
        q_adr = item["qpos_adr"]
        final_pos_arr = np.array(data.qpos[q_adr : q_adr + 3], dtype=np.float64)
        init_pos_arr = item["init_pos"]
        body_issues: list[str] = []

        if item["has_nan"] or not np.all(np.isfinite(final_pos_arr)):
            item["has_nan"] = True
            displacement = float("nan")
            body_issues.append(f"{item['name']}: non-finite state detected")
        else:
            displacement = float(np.linalg.norm(final_pos_arr - init_pos_arr))
            if item["max_speed"] > max_speed_mps:
                body_issues.append(
                    f"{item['name']}: max speed {item['max_speed']:.3f} m/s exceeds {max_speed_mps:.3f} m/s"
                )
            if displacement > max_displacement_m:
                body_issues.append(
                    f"{item['name']}: displacement {displacement:.3f} m exceeds {max_displacement_m:.3f} m"
                )
            if float(final_pos_arr[2]) < table_z - min_z_margin_m:
                body_issues.append(
                    f"{item['name']}: final_z {float(final_pos_arr[2]):.3f} m "
                    f"fell below table_z - margin ({table_z - min_z_margin_m:.3f} m)"
                )
            elif float(item["min_z"]) < table_z - min_z_margin_m:
                body_issues.append(
                    f"{item['name']}: min_z {float(item['min_z']):.3f} m "
                    f"tunneled below table_z - margin ({table_z - min_z_margin_m:.3f} m)"
                )

        body_ok = len(body_issues) == 0
        all_issues.extend(body_issues)
        body_results.append(
            BodyVerifyResult(
                name=item["name"],
                initial_pos=[float(v) for v in init_pos_arr],
                final_pos=[float(v) for v in final_pos_arr],
                displacement_m=displacement,
                max_speed_mps=float(item["max_speed"]),
                min_z_m=float(item["min_z"]),
                has_nan=bool(item["has_nan"]),
                ok=body_ok,
                issues=body_issues,
            )
        )

    renders: list[str] = []
    render_note = ""
    if render_dir is not None:
        rdir = Path(render_dir).expanduser().resolve()
        rdir.mkdir(parents=True, exist_ok=True)
        try:
            from PIL import Image

            renderer = mujoco.Renderer(model, height=480, width=640)
            try:
                for cam_name in ("top", "oblique"):
                    renderer.update_scene(data, camera=cam_name)
                    rgb = renderer.render()
                    out_png = rdir / f"{cam_name}.png"
                    Image.fromarray(rgb).save(out_png)
                    renders.append(str(out_png))
            finally:
                renderer.close()
        except Exception as exc:
            render_note = f"Headless render unavailable: {exc}"

    return VerifyReport(
        ok=len(all_issues) == 0,
        sim_time_s=float(data.time),
        bodies=body_results,
        issues=all_issues,
        renders=renders,
        render_note=render_note,
    )
