"""Collect scripted-expert single-wrist-camera demonstrations for the built-in `module_assembly` scene."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from rebot_sim.env import SimEnv

REPO_ROOT = Path(__file__).resolve().parents[3]
SCENE_DIR = REPO_ROOT / "rebot_companion" / "scenes" / "builtin" / "scenes" / "module_assembly"
TOOL_DIR = REPO_ROOT / "rebot_companion" / "scenes" / "builtin" / "tools" / "thin_compliant_gripper"

GRIP_OPEN = -2.6
GRIP_CLOSE = -1.00

R_DOWN = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
Q_SEED_DOWN = np.array([-0.3, -0.85, -1.25, 0.0, -1.05, 0.0], dtype=np.float64)


def solve_ik_tcp(
    model: mujoco.MjModel,
    qpos_template: np.ndarray,
    arm_qpos_idx: np.ndarray,
    arm_dof_idx: np.ndarray,
    target_pos: np.ndarray,
    target_mat: np.ndarray = R_DOWN,
    q_init: np.ndarray | None = None,
    max_iters: int = 120,
) -> np.ndarray:
    data = mujoco.MjData(model)
    data.qpos[:] = qpos_template
    q = (Q_SEED_DOWN if q_init is None else np.asarray(q_init, dtype=np.float64)).copy()
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    lo = np.array([model.jnt_range[model.joint(f"joint{i}").id, 0] for i in range(1, 7)])
    hi = np.array([model.jnt_range[model.joint(f"joint{i}").id, 1] for i in range(1, 7)])
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)

    for _ in range(max_iters):
        data.qpos[arm_qpos_idx] = q
        mujoco.mj_forward(model, data)
        cur_pos = data.site_xpos[sid]
        cur_mat = data.site_xmat[sid].reshape(3, 3)
        err_p = target_pos - cur_pos
        err_r = 0.5 * (
            np.cross(cur_mat[:, 0], target_mat[:, 0])
            + np.cross(cur_mat[:, 1], target_mat[:, 1])
            + np.cross(cur_mat[:, 2], target_mat[:, 2])
        )
        if np.linalg.norm(err_p) < 5e-4 and np.linalg.norm(err_r) < 5e-3:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, sid)
        J = np.vstack([jacp[:, arm_dof_idx], jacr[:, arm_dof_idx]])
        err = np.concatenate([err_p, 0.6 * err_r])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        step_norm = np.linalg.norm(dq)
        if step_norm > 0.25:
            dq *= 0.25 / step_norm
        q = np.clip(q + dq, lo + 1e-3, hi - 1e-3)
    return q


def interp_segment(q_start: np.ndarray, q_end: np.ndarray, n_steps: int) -> list[np.ndarray]:
    return [
        (1.0 - 0.5 * (1.0 - math.cos(math.pi * i / n_steps))) * q_start
        + (0.5 * (1.0 - math.cos(math.pi * i / n_steps))) * q_end
        for i in range(1, n_steps + 1)
    ]


def set_arm_to_scan(env: SimEnv, q_scan_7: np.ndarray) -> dict[str, Any]:
    env.data.qpos[env.indexer.qpos[:6]] = q_scan_7[:6]
    jaw_scale = getattr(env.tool_pack, "motor_to_joint_scale", -0.007456140350877194)
    jaw_m = float(np.clip(q_scan_7[6] * jaw_scale, 0.0, 0.042))
    env.data.qpos[env.indexer.qpos[6]] = jaw_m
    if getattr(env.indexer, "coupled_qpos", None) is not None:
        env.data.qpos[env.indexer.coupled_qpos] = jaw_m
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    for _ in range(12):
        obs, _, _, _ = env.step(q_scan_7)
    return obs


def r_down_yaw(yaw_rad: float) -> np.ndarray:
    """Top-down gripper orientation rotated by yaw_rad around world Z so fingers align with shell yaw."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ R_DOWN


def randomize_contoured_shells(env: SimEnv, seed: int) -> float:
    """Randomize target shell XY + yaw (+/-35 deg) and mirror distractor shell with guaranteed clearance."""
    rng = np.random.default_rng(seed * 7919 + 17)
    tx = float(0.242 + rng.uniform(-0.020, 0.020))
    ty = float(-0.082 + rng.uniform(-0.018, 0.018))
    tyaw = float(rng.uniform(-math.radians(35.0), math.radians(35.0)))

    # Place mirror distractor in same tray bay with >= 48 mm center-to-center clearance
    dx, dy = 0.285, -0.145
    for _ in range(30):
        cx = float(0.265 + rng.uniform(-0.032, 0.032))
        cy = float(-0.132 + rng.uniform(-0.028, 0.028))
        if math.hypot(cx - tx, cy - ty) >= 0.052:
            dx, dy = cx, cy
            break
    dyaw = float(rng.uniform(-math.radians(55.0), math.radians(55.0)))

    def _set_free(jname: str, x: float, y: float, z: float, yaw: float) -> None:
        jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            return
        adr = int(env.model.jnt_qposadr[jid])
        env.data.qpos[adr : adr + 3] = [x, y, z]
        env.data.qpos[adr + 3 : adr + 7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]

    _set_free("joint_bracket_joint", tx, ty, 0.017, tyaw)
    _set_free("distractor_shell_joint", dx, dy, 0.017, dyaw)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    return tyaw


def run_expert_episode(env: SimEnv, seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    obs, _ = env.reset(seed=seed)
    target_yaw = randomize_contoured_shells(env, seed)
    arm_qpos_idx = env.indexer.qpos[:6]
    arm_dof_idx = env.indexer.qvel[:6]

    q_scan6 = solve_ik_tcp(env.model, env.data.qpos, arm_qpos_idx, arm_dof_idx, np.array([0.25, -0.095, 0.21]))
    q_scan = np.concatenate([q_scan6, [GRIP_OPEN]])
    obs = set_arm_to_scan(env, q_scan)

    mod_pos = np.asarray(obs["objects"]["joint_bracket"]["pos"], dtype=np.float64)
    ox, oy, oz = float(mod_pos[0]), float(mod_pos[1]), float(mod_pos[2])
    r_pick = r_down_yaw(target_yaw)

    q_above6 = solve_ik_tcp(
        env.model,
        env.data.qpos,
        arm_qpos_idx,
        arm_dof_idx,
        np.array([ox, oy, 0.088]),
        target_mat=r_pick,
        q_init=q_scan6,
    )
    q_pick6 = solve_ik_tcp(
        env.model,
        env.data.qpos,
        arm_qpos_idx,
        arm_dof_idx,
        np.array([ox, oy, oz - 0.007]),
        target_mat=r_pick,
        q_init=q_above6,
    )
    q_lift6 = solve_ik_tcp(
        env.model,
        env.data.qpos,
        arm_qpos_idx,
        arm_dof_idx,
        np.array([ox, oy, 0.115]),
        target_mat=r_pick,
        q_init=q_pick6,
    )
    q_mate_above6 = solve_ik_tcp(
        env.model, env.data.qpos, arm_qpos_idx, arm_dof_idx, np.array([0.26, 0.07, 0.115]), q_init=q_lift6
    )
    q_mate_in6 = solve_ik_tcp(
        env.model, env.data.qpos, arm_qpos_idx, arm_dof_idx, np.array([0.26, 0.07, 0.022]), q_init=q_mate_above6
    )
    # Stage 3: Non-prehensile arc sweep to flip & press shut the hinged locking cover (latch_hinge <= 0.25)
    q_latch_clear6 = solve_ik_tcp(
        env.model, env.data.qpos, arm_qpos_idx, arm_dof_idx, np.array([0.34, 0.07, 0.120]), q_init=q_mate_above6
    )
    q_latch_back6 = solve_ik_tcp(
        env.model, env.data.qpos, arm_qpos_idx, arm_dof_idx, np.array([0.335, 0.07, 0.072]), q_init=q_latch_clear6
    )
    q_latch_sweep6 = solve_ik_tcp(
        env.model, env.data.qpos, arm_qpos_idx, arm_dof_idx, np.array([0.285, 0.07, 0.078]), q_init=q_latch_back6
    )
    q_latch_press6 = solve_ik_tcp(
        env.model, env.data.qpos, arm_qpos_idx, arm_dof_idx, np.array([0.265, 0.07, 0.048]), q_init=q_latch_sweep6
    )
    q_final6 = solve_ik_tcp(
        env.model, env.data.qpos, arm_qpos_idx, arm_dof_idx, np.array([0.265, 0.07, 0.115]), q_init=q_latch_press6
    )

    q_above = np.concatenate([q_above6, [GRIP_OPEN]])
    q_pick_open = np.concatenate([q_pick6, [GRIP_OPEN]])
    q_pick_closed = np.concatenate([q_pick6, [GRIP_CLOSE]])
    q_lift = np.concatenate([q_lift6, [GRIP_CLOSE]])
    q_mate_above = np.concatenate([q_mate_above6, [GRIP_CLOSE]])
    q_mate_in = np.concatenate([q_mate_in6, [GRIP_CLOSE]])
    q_mate_rel = np.concatenate([q_mate_in6, [GRIP_OPEN]])
    q_retreat = np.concatenate([q_mate_above6, [GRIP_OPEN]])
    q_latch_clear = np.concatenate([q_latch_clear6, [-0.3]])
    q_latch_back = np.concatenate([q_latch_back6, [-0.3]])
    q_latch_sweep = np.concatenate([q_latch_sweep6, [-0.3]])
    q_latch_press = np.concatenate([q_latch_press6, [-0.3]])
    q_final = np.concatenate([q_final6, [-0.3]])

    plan: list[np.ndarray] = []
    plan.extend([q_scan.copy()] * 3)
    plan.extend(interp_segment(q_scan, q_above, 14))
    plan.extend(interp_segment(q_above, q_pick_open, 12))
    plan.extend(interp_segment(q_pick_open, q_pick_closed, 8))
    plan.extend([q_pick_closed.copy()] * 14)
    plan.extend(interp_segment(q_pick_closed, q_lift, 14))
    plan.extend(interp_segment(q_lift, q_mate_above, 16))
    plan.extend(interp_segment(q_mate_above, q_mate_in, 14))
    plan.extend([q_mate_in.copy()] * 4)
    plan.extend(interp_segment(q_mate_in, q_mate_rel, 10))
    plan.extend([q_mate_rel.copy()] * 4)
    plan.extend(interp_segment(q_mate_rel, q_retreat, 10))
    # Flip & press hinged cover shut
    plan.extend(interp_segment(q_retreat, q_latch_clear, 10))
    plan.extend(interp_segment(q_latch_clear, q_latch_back, 10))
    plan.extend(interp_segment(q_latch_back, q_latch_sweep, 10))
    plan.extend(interp_segment(q_latch_sweep, q_latch_press, 10))
    plan.extend([q_latch_press.copy()] * 4)
    plan.extend(interp_segment(q_latch_press, q_final, 10))
    plan.extend([q_final.copy()] * 3)

    states, actions, images = [], [], []
    last_info: dict[str, Any] = {}
    for act in plan:
        states.append(obs["state"].astype(np.float32).copy())
        images.append(obs["image"].copy())
        actions.append(act.astype(np.float32).copy())
        obs, _, _, last_info = env.step(act)

    return (
        {
            "states": np.stack(states, axis=0),
            "actions": np.stack(actions, axis=0),
            "images": np.stack(images, axis=0),
        },
        last_info.get("task", {}),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "dataset")
    args = parser.parse_args()

    env = SimEnv(
        scene=str(SCENE_DIR),
        tool=str(TOOL_DIR),
        robot="b601dm",
        control_dt=0.05,
        render_camera="wrist",
        render_width=args.width,
        render_height=args.height,
    )

    ep_dir = args.out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    all_states, all_actions = [], []
    saved = tried = 0
    seed = args.seed_start

    while saved < args.episodes and tried < args.episodes * 2:
        ep_data, task_info = run_expert_episode(env, seed)
        tried += 1
        if bool(task_info.get("completed", False)):
            np.savez_compressed(
                ep_dir / f"ep_{saved:04d}.npz",
                states=ep_data["states"],
                actions=ep_data["actions"],
                images=ep_data["images"],
                seed=np.int64(seed),
            )
            all_states.append(ep_data["states"])
            all_actions.append(ep_data["actions"])
            saved += 1
            if saved <= 5 or saved % 20 == 0 or saved == args.episodes:
                print(f"[demo {saved:03d}/{args.episodes}] seed={seed} stages={task_info.get('stages')}", flush=True)
        seed += 1

    cat_s = np.concatenate(all_states, axis=0)
    cat_a = np.concatenate(all_actions, axis=0)
    meta_dir = args.out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "scene": "module_assembly",
        "robot": "b601dm",
        "tool": "thin_compliant_gripper",
        "fps": 20,
        "unit_mode": "rad",
        "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"],
        "image_size_hw": [args.height, args.width],
        "num_episodes": saved,
        "num_tried": tried,
        "total_frames": int(cat_s.shape[0]),
    }
    stats = {
        "observation.state": {
            "mean": cat_s.mean(axis=0).tolist(),
            "std": np.maximum(cat_s.std(axis=0), 1e-4).tolist(),
        },
        "action": {
            "mean": cat_a.mean(axis=0).tolist(),
            "std": np.maximum(cat_a.std(axis=0), 1e-4).tolist(),
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"DONE: saved {saved}/{tried} episodes ({cat_s.shape[0]} frames) to {args.out_dir}", flush=True)
    return 0 if saved == args.episodes else 1


if __name__ == "__main__":
    raise SystemExit(main())
