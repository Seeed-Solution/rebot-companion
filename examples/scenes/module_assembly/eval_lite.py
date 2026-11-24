"""Closed-loop 20-unseen-seed MuJoCo evaluation for `module_assembly` ACT-lite."""

from __future__ import annotations

import argparse
import json
import socket
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("Socket closed")
        buf.extend(chunk)
    return bytes(buf)


def run_policy_server(ckpt_path: Path, port: int) -> int:
    import torch

    sys.path.insert(0, str(THIS_DIR))
    from train_and_export import IMAGENET_MEAN, IMAGENET_STD, ModuleAssemblyACTLite

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    stats = meta["stats"]
    s_mean = np.asarray(stats["observation.state"]["mean"], dtype=np.float32)
    s_std = np.asarray(stats["observation.state"]["std"], dtype=np.float32)
    a_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
    a_std = np.asarray(stats["action"]["std"], dtype=np.float32)

    model = ModuleAssemblyACTLite(
        chunk_size=int(meta["chunk_size"]),
        hidden_dim=int(meta["hidden_dim"]),
        pretrained_backbone=False,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    mean_t = IMAGENET_MEAN.to(device)
    std_t = IMAGENET_STD.to(device)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    print(f"READY {port}", flush=True)

    conn, _ = srv.accept()
    try:
        while True:
            hdr = conn.recv(16)
            if not hdr:
                break
            h, w, s_len, _ = struct.unpack("<IIII", hdr)
            img_u8 = np.frombuffer(_recv_exact(conn, h * w * 3), dtype=np.uint8).reshape(h, w, 3).copy()
            s_raw = np.frombuffer(_recv_exact(conn, s_len * 4), dtype=np.float32).copy()
            s_norm = (s_raw - s_mean) / s_std
            with torch.no_grad():
                img_t = torch.from_numpy(img_u8).to(device).permute(2, 0, 1).float().div_(255.0)
                img_t = ((img_t - mean_t) / std_t).unsqueeze(0)
                s_t = torch.from_numpy(s_norm).to(device).unsqueeze(0)
                pred = model(img_t, s_t)[0].cpu().numpy() * a_std + a_mean
            conn.sendall(struct.pack("<II", pred.shape[0], pred.shape[1]) + pred.astype(np.float32).tobytes())
    finally:
        conn.close()
        srv.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve-policy", type=Path, default=None)
    parser.add_argument("--port", type=int, default=48920)
    parser.add_argument("--ckpt", type=Path, default=THIS_DIR / "checkpoints" / "module_assembly_act_lite.pt")
    parser.add_argument("--torch-python", type=str, default="/home/harvest/edge-inspection-assembly/.venv/bin/python")
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--replan-every", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=200)
    args = parser.parse_args()

    if args.serve_policy is not None:
        return run_policy_server(args.serve_policy, args.port)

    from rebot_sim.env import SimEnv

    sys.path.insert(0, str(THIS_DIR))
    import collect_demos as cd

    proc = subprocess.Popen(
        [args.torch_python, str(Path(__file__).resolve()), "--serve-policy", str(args.ckpt), "--port", str(args.port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    ready = proc.stdout.readline().strip()
    if not ready.startswith("READY"):
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise RuntimeError(f"Policy server failed: {ready!r}\n{err}")

    sock = socket.create_connection(("127.0.0.1", args.port), timeout=30.0)
    env = SimEnv(
        scene=str(cd.SCENE_DIR),
        tool=str(cd.TOOL_DIR),
        robot="b601dm",
        control_dt=0.05,
        render_camera="wrist",
        render_width=224,
        render_height=224,
    )
    arm_qpos_idx = env.indexer.qpos[:6]
    arm_dof_idx = env.indexer.qvel[:6]
    scan_xyz = np.array([0.25, -0.09, 0.21], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    try:
        for seed in range(args.seed_start, args.seed_start + args.num_seeds):
            obs, _ = env.reset(seed=seed)
            cd.randomize_contoured_shells(env, seed)
            q_scan6 = cd.solve_ik_tcp(env.model, env.data.qpos, arm_qpos_idx, arm_dof_idx, np.array([0.25, -0.095, 0.21]))
            obs = cd.set_arm_to_scan(env, np.concatenate([q_scan6, [cd.GRIP_OPEN]]))
            chunk: np.ndarray | None = None
            chunk_ptr = 0
            ensemble_buf: dict[int, list[np.ndarray]] = {}
            last_info: dict[str, Any] = {}

            for step in range(args.max_steps):
                if args.replan_every <= 1 or chunk is None or chunk_ptr >= args.replan_every or chunk_ptr >= len(chunk):
                    img = np.ascontiguousarray(obs["image"], dtype=np.uint8)
                    st = np.ascontiguousarray(obs["state"], dtype=np.float32)
                    sock.sendall(struct.pack("<IIII", img.shape[0], img.shape[1], len(st), 0))
                    sock.sendall(img.tobytes())
                    sock.sendall(st.tobytes())
                    k, d = struct.unpack("<II", _recv_exact(sock, 8))
                    chunk = np.frombuffer(_recv_exact(sock, k * d * 4), dtype=np.float32).reshape(k, d).copy()
                    chunk_ptr = 0
                    for offset in range(k):
                        ensemble_buf.setdefault(step + offset, []).append(chunk[offset])

                preds = ensemble_buf.pop(step, None)
                if preds is not None and len(preds) > 1:
                    w = np.exp(-0.01 * np.arange(len(preds), dtype=np.float32))
                    w /= w.sum()
                    act = np.sum(np.stack(preds, axis=0) * w[:, None], axis=0)
                elif preds is not None:
                    act = preds[0]
                else:
                    act = chunk[chunk_ptr]
                chunk_ptr += 1
                obs, _, _, last_info = env.step(act)

            stages = last_info.get("task", {}).get("stages", {})
            mod_pos = np.asarray(obs["objects"]["joint_bracket"]["pos"], dtype=np.float64)
            xy_err_mm = float(np.linalg.norm(mod_pos[:2] - np.array([0.26, 0.07])) * 1000.0)
            rows.append(
                {
                    "seed": seed,
                    "grasped": bool(stages.get("module_grasped", False)),
                    "mated": bool(stages.get("module_mated", False)),
                    "latched": bool(stages.get("latch_closed", False)),
                    "final_xy_err_mm": round(xy_err_mm, 1),
                }
            )
    finally:
        sock.close()
        proc.wait(timeout=10)

    n = len(rows)
    succ = [r for r in rows if r["latched"]]
    med_err = float(np.median([r["final_xy_err_mm"] for r in succ])) if succ else float("nan")
    report = {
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
    out_path = args.ckpt.parent / "eval_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"[module_assembly_act_lite] unseen seeds={n}: "
        f"grasped={report['grasped_count']}/{n} ({report['grasp_rate'] * 100:.1f}%), "
        f"mated={report['mated_count']}/{n} ({report['mate_rate'] * 100:.1f}%), "
        f"latched={report['latched_count']}/{n} ({report['latch_rate'] * 100:.1f}%), "
        f"success_median_err={med_err:.1f}mm",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
