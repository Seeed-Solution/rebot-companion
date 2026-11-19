"""Tests for LeRobot v3.0 -> rebot-onnx-policy/v1 exporter and CLI."""

from __future__ import annotations

import builtins
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot.client import ObservationSchema
from rebot_companion.onnx_policy import (
    ONNX_POLICY_FORMAT,
    _encode_int,
    _encode_message,
    _encode_string,
    _make_node,
    _make_tensor,
    _make_value_info,
    build_closed_loop_multimodal_onnx_bytes,
    build_linear_onnx_bytes,
    validate_execution_contract,
    validate_policy_dir,
)
from rebot_companion.policy_export import (
    compute_policy_sha256,
    export_onnx_policy_package,
    export_pytorch_policy_from_dataset,
    load_lerobot_dataset_metadata,
    main,
)
from rebot_companion.policy_runner import OnnxPolicy


def _build_mlp_onnx_bytes(
    input_name: str,
    output_name: str,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    ir_version: int = 8,
    opset_version: int = 13,
) -> bytes:
    """Build a pure-protobuf 2-layer ReLU MLP ONNX model: Relu(x @ w1 + b1) @ w2 + b2."""
    w1_f = np.asarray(w1, dtype=np.float32)
    b1_f = np.asarray(b1, dtype=np.float32)
    w2_f = np.asarray(w2, dtype=np.float32)
    b2_f = np.asarray(b2, dtype=np.float32)

    in_dim = w1_f.shape[0]
    out_dim = w2_f.shape[1]

    nodes = [
        _make_node("MatMul", [input_name, "W1"], ["h1_mm"], "n_mm1"),
        _make_node("Add", ["h1_mm", "B1"], ["h1_add"], "n_add1"),
        _make_node("Relu", ["h1_add"], ["h1_relu"], "n_relu"),
        _make_node("MatMul", ["h1_relu", "W2"], ["h2_mm"], "n_mm2"),
        _make_node("Add", ["h2_mm", "B2"], [output_name], "n_add2"),
    ]
    inits = [
        _make_tensor("W1", w1_f),
        _make_tensor("B1", b1_f),
        _make_tensor("W2", w2_f),
        _make_tensor("B2", b2_f),
    ]
    vi_in = _make_value_info(input_name, 1, [1, in_dim])
    vi_out = _make_value_info(output_name, 1, [1, out_dim])

    graph = b"".join(
        [
            *[_encode_message(1, n) for n in nodes],
            _encode_string(2, "mlp_policy_graph"),
            *[_encode_message(5, t) for t in inits],
            _encode_message(11, vi_in),
            _encode_message(12, vi_out),
        ]
    )
    opset = _encode_string(1, "") + _encode_int(2, opset_version)
    return (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )


def _write_lerobot_v3_dataset(
    root: Path,
    *,
    fps: int = 30,
    unit_mode: str | None = "rad",
    profile_id: str | None = "rebot-b601dm",
    robot_type: str = "rebot_b601_dm",
    joint_names: list[str] | None = None,
    dof: int = 7,
    state_mean: list[float] | None = None,
    state_std: list[float] | None = None,
    action_mean: list[float] | None = None,
    action_std: list[float] | None = None,
    include_camera: bool = False,
    camera_key: str = "observation.images.wrist",
    image_hw: tuple[int, int] = (64, 64),
) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)

    names = [f"joint_{i + 1}" for i in range(dof)] if joint_names is None else joint_names
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [dof], "names": names},
        "action": {"dtype": "float32", "shape": [dof], "names": names},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    if include_camera:
        h, w = image_hw
        features[camera_key] = {
            "dtype": "video",
            "shape": [h, w, 3],
            "names": ["height", "width", "channels"],
            "info": {"video.height": h, "video.width": w, "video.fps": fps, "video.channels": 3},
        }

    info: dict[str, Any] = {
        "codebase_version": "v3.0",
        "fps": fps,
        "features": features,
        "total_episodes": 2,
        "total_frames": 120,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": (
            "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4" if include_camera else None
        ),
        "robot_type": robot_type,
        "splits": {"train": "0:2"},
        "profile_id": profile_id,
    }
    if unit_mode is not None:
        info["unit_mode"] = unit_mode
        info["rebot_unit_mode"] = unit_mode

    sm = state_mean if state_mean is not None else [0.1 * i for i in range(dof)]
    ss = state_std if state_std is not None else [0.5 + 0.05 * i for i in range(dof)]
    am = action_mean if action_mean is not None else [0.05 * i for i in range(dof)]
    astd = action_std if action_std is not None else [0.4 + 0.05 * i for i in range(dof)]

    stats: dict[str, Any] = {
        "observation.state": {
            "min": [m - s for m, s in zip(sm, ss)],
            "max": [m + s for m, s in zip(sm, ss)],
            "mean": sm,
            "std": ss,
            "count": [120],
        },
        "action": {
            "min": [m - s for m, s in zip(am, astd)],
            "max": [m + s for m, s in zip(am, astd)],
            "mean": am,
            "std": astd,
            "count": [120],
        },
    }
    if include_camera:
        stats[camera_key] = {
            "min": [[[0.0]], [[0.0]], [[0.0]]],
            "max": [[[1.0]], [[1.0]], [[1.0]]],
            "mean": [[[0.485]], [[0.456]], [[0.406]]],
            "std": [[[0.229]], [[0.224]], [[0.225]]],
            "count": [24],
        }

    (meta / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (meta / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return root


def _make_schema(dof: int, profile_id: str | None, joint_names: list[str] | tuple[str, ...]) -> ObservationSchema:
    return ObservationSchema(
        dof=dof,
        joint_names=list(joint_names),
        limits=[],
        fields=[],
        profile_id=profile_id,
    )


def test_export_linear_and_mlp_passes_strict_contract_and_numerical_parity(tmp_path: Path):
    pytest.importorskip("onnxruntime")

    jn7 = ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]
    ds = _write_lerobot_v3_dataset(
        tmp_path / "ds_b601",
        fps=30,
        unit_mode="rad",
        profile_id="rebot-b601dm",
        joint_names=jn7,
        dof=7,
    )

    # 1. Pure-ONNX Linear policy
    rng = np.random.default_rng(42)
    w_lin = rng.normal(0.0, 0.3, size=(7, 7)).astype(np.float32)
    b_lin = rng.normal(0.0, 0.1, size=(7,)).astype(np.float32)
    lin_bytes = build_linear_onnx_bytes("observation.state", "action", w_lin, b_lin)
    samples = rng.normal(0.0, 1.0, size=(6, 7)).astype(np.float32)

    out_lin = tmp_path / "pkg_linear"
    res_lin = export_onnx_policy_package(
        out_lin,
        lin_bytes,
        ds,
        robot="b601dm",
        policy_id="linear_b601",
        reference_fn=lambda x: x @ w_lin + b_lin,
        sample_states=samples,
        max_abs_err=1e-4,
    )

    assert res_lin.num_samples_checked == 6
    assert res_lin.max_observed_err is not None and res_lin.max_observed_err < 1e-4

    manifest_lin = validate_policy_dir(out_lin)
    assert manifest_lin.format == ONNX_POLICY_FORMAT
    assert manifest_lin.action_space == "joint_positions"
    assert manifest_lin.has_explicit_action_space is True
    assert manifest_lin.unit_mode == "rad"
    assert manifest_lin.has_explicit_unit_mode is True
    assert manifest_lin.joint_names == tuple(jn7)
    assert manifest_lin.robot == "b601dm"
    assert manifest_lin.fps == 30
    assert "state_mean" in manifest_lin.normalization
    assert "action_std" in manifest_lin.normalization

    schema_b601 = _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=jn7)
    validate_execution_contract(manifest_lin, schema_b601, follower="rebot-dm", strict=True)

    # Verify exported package executes cleanly via OnnxPolicy
    pol = OnnxPolicy(out_lin)
    raw_state = np.array([0.2] * 7, dtype=np.float32)
    act = pol.select({"observation.state": raw_state}, step=0, t=0.0)
    assert act is not None and act.shape == (7,) and np.all(np.isfinite(act))

    # 2. Pure-ONNX 2-layer ReLU MLP policy on 6-DOF SO-ARM101 (so101_norm)
    jn6 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    ds6 = _write_lerobot_v3_dataset(
        tmp_path / "ds_so101",
        fps=25,
        unit_mode="so101_norm",
        profile_id="so-arm101",
        robot_type="so_arm101",
        joint_names=jn6,
        dof=6,
    )
    w1 = rng.normal(0.0, 0.4, size=(6, 16)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(16,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.25, size=(16, 6)).astype(np.float32)
    b2 = rng.normal(0.0, 0.05, size=(6,)).astype(np.float32)
    mlp_bytes = _build_mlp_onnx_bytes("observation.state", "action", w1, b1, w2, b2)
    samples6 = rng.normal(0.0, 1.0, size=(5, 6)).astype(np.float32)

    def _mlp_ref(x: np.ndarray) -> np.ndarray:
        h = np.maximum(x @ w1 + b1, 0.0)
        return h @ w2 + b2

    out_mlp = tmp_path / "pkg_mlp"
    res_mlp = export_onnx_policy_package(
        out_mlp,
        mlp_bytes,
        ds6,
        robot="so101",  # alias canonicalizes to so-arm101
        policy_id="mlp_so101",
        reference_fn=_mlp_ref,
        sample_states=samples6,
        max_abs_err=1e-4,
    )
    assert res_mlp.max_observed_err is not None and res_mlp.max_observed_err < 1e-4
    manifest_mlp = validate_policy_dir(out_mlp)
    assert manifest_mlp.robot == "so-arm101"
    assert manifest_mlp.unit_mode == "so101_norm"
    validate_execution_contract(
        manifest_mlp,
        _make_schema(dof=6, profile_id="so-arm101", joint_names=jn6),
        follower="so-arm101",
        strict=True,
    )


def test_numerical_mismatch_fails_closed_and_cleans_up(tmp_path: Path):
    pytest.importorskip("onnxruntime")

    ds = _write_lerobot_v3_dataset(tmp_path / "ds", dof=7)
    w = np.eye(7, dtype=np.float32)
    b = np.zeros(7, dtype=np.float32)
    onnx_bytes = build_linear_onnx_bytes("observation.state", "action", w, b)
    samples = np.ones((3, 7), dtype=np.float32)

    bad_out = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="numerical consistency check failed"):
        export_onnx_policy_package(
            bad_out,
            onnx_bytes,
            ds,
            robot="b601dm",
            policy_id="bad_parity",
            # Inject deliberate error > 1e-4
            reference_fn=lambda x: x @ w + b + 5e-4,
            sample_states=samples,
            max_abs_err=1e-4,
        )

    assert not bad_out.exists(), "Failed export must not leave unverified output directory behind"


def test_missing_unit_mode_or_joint_names_fails_closed(tmp_path: Path):
    ds_no_um = _write_lerobot_v3_dataset(tmp_path / "ds_no_um", unit_mode=None, dof=7)
    # Even if rebot_unit_mode happened to exist in info.json, explicit unit_mode must be required
    info_path = ds_no_um / "meta" / "info.json"
    info_data = json.loads(info_path.read_text(encoding="utf-8"))
    info_data["rebot_unit_mode"] = "rad"
    info_path.write_text(json.dumps(info_data), encoding="utf-8")

    with pytest.raises(ValueError, match="unit_mode"):
        load_lerobot_dataset_metadata(ds_no_um)

    # Missing joint_names in features["observation.state"]
    ds_no_jn = _write_lerobot_v3_dataset(tmp_path / "ds_no_jn", dof=7)
    info_jn = json.loads((ds_no_jn / "meta" / "info.json").read_text(encoding="utf-8"))
    info_jn["features"]["observation.state"].pop("names")
    (ds_no_jn / "meta" / "info.json").write_text(json.dumps(info_jn), encoding="utf-8")

    with pytest.raises(ValueError, match="joint_names|names"):
        load_lerobot_dataset_metadata(ds_no_jn)

    # export_onnx_policy_package also rejects missing unit_mode / joint_names before writing out_dir
    onnx_bytes = build_linear_onnx_bytes(
        "observation.state", "action", np.eye(7, dtype=np.float32), np.zeros(7, dtype=np.float32)
    )
    out_blocked = tmp_path / "blocked_out"
    with pytest.raises(ValueError, match="unit_mode"):
        export_onnx_policy_package(out_blocked, onnx_bytes, ds_no_um, robot="b601dm", policy_id="blocked")
    assert not out_blocked.exists()

    with pytest.raises(ValueError, match="joint_names|names"):
        export_onnx_policy_package(out_blocked, onnx_bytes, ds_no_jn, robot="b601dm", policy_id="blocked")
    assert not out_blocked.exists()


def test_zero_std_clamped_and_negative_std_rejected(tmp_path: Path):
    pytest.importorskip("onnxruntime")

    ds_zero = _write_lerobot_v3_dataset(
        tmp_path / "ds_zero_std",
        dof=7,
        state_std=[0.5, 0.0, 0.5, 0.5, 0.5, 0.5, 0.0],
        action_std=[0.4, 0.4, 0.0, 0.4, 0.4, 0.4, 0.4],
    )
    meta = load_lerobot_dataset_metadata(ds_zero)
    assert meta.state_std[1] == pytest.approx(1e-6)
    assert meta.state_std[6] == pytest.approx(1e-6)
    assert meta.action_std[2] == pytest.approx(1e-6)

    out_dir = tmp_path / "pkg_zero_std"
    onnx_bytes = build_linear_onnx_bytes(
        "observation.state", "action", np.eye(7, dtype=np.float32), np.zeros(7, dtype=np.float32)
    )
    export_onnx_policy_package(out_dir, onnx_bytes, ds_zero, robot="b601dm", policy_id="zero_std_ok")
    manifest = validate_policy_dir(out_dir)
    assert all(v > 0.0 for v in manifest.normalization["state_std"])
    assert all(v > 0.0 for v in manifest.normalization["action_std"])

    # Negative std must still fail closed
    ds_neg = _write_lerobot_v3_dataset(
        tmp_path / "ds_neg_std",
        dof=7,
        state_std=[0.5, -0.1, 0.5, 0.5, 0.5, 0.5, 0.5],
    )
    with pytest.raises(ValueError, match="non-negative"):
        load_lerobot_dataset_metadata(ds_neg)


def test_multimodal_image_role_export_and_missing_role_rejection(tmp_path: Path):
    pytest.importorskip("onnxruntime")

    ds = _write_lerobot_v3_dataset(
        tmp_path / "ds_cam",
        dof=7,
        include_camera=True,
        camera_key="observation.images.wrist",
        image_hw=(64, 64),
    )
    target_q = np.array([0.08, -0.35, 0.55, 0.0, 1.15, 0.0, 0.0], dtype=np.float32)
    state_gain = 0.88
    w_img = np.array(
        [
            [0.02, -0.02, 0.01, 0.0, 0.01, 0.0, 0.0],
            [-0.03, 0.03, 0.02, 0.0, -0.02, 0.0, 0.0],
            [0.01, -0.01, 0.0, 0.0, 0.01, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    onnx_bytes = build_closed_loop_multimodal_onnx_bytes(
        state_input_name="observation.state",
        image_input_name="observation.images.wrist",
        output_name="action",
        action_dim=7,
        target_q=target_q,
        state_gain=state_gain,
        image_layout="NCHW",
        image_hw=(64, 64),
        w_img=w_img,
    )

    rng = np.random.default_rng(7)
    states = rng.normal(0.0, 0.5, size=(3, 7)).astype(np.float32)
    images = rng.uniform(0.0, 1.0, size=(3, 3, 64, 64)).astype(np.float32)

    def _mm_ref(s: np.ndarray, im: np.ndarray) -> np.ndarray:
        gap = im.mean(axis=(2, 3))
        return s * state_gain + (1.0 - state_gain) * target_q + gap @ w_img

    out_mm = tmp_path / "pkg_mm"
    res = export_onnx_policy_package(
        out_mm,
        onnx_bytes,
        ds,
        robot="b601dm",
        policy_id="mm_wrist",
        image_role="wrist",
        reference_fn=_mm_ref,
        sample_states=states,
        sample_images=images,
        max_abs_err=1e-4,
    )
    assert res.max_observed_err is not None and res.max_observed_err < 1e-4
    manifest = validate_policy_dir(out_mm)
    assert manifest.inputs["image"]["name"] == "observation.images.wrist"
    assert manifest.inputs["image"]["shape"] == [1, 3, 64, 64]
    assert manifest.inputs["image"]["mean"] == pytest.approx([0.485, 0.456, 0.406])
    validate_execution_contract(
        manifest,
        _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=[f"joint_{i + 1}" for i in range(7)]),
        follower="rebot-dm",
        strict=True,
    )

    # Requesting a nonexistent camera role fails closed
    with pytest.raises(ValueError, match="image_role"):
        export_onnx_policy_package(
            tmp_path / "pkg_bad_role",
            onnx_bytes,
            ds,
            robot="b601dm",
            policy_id="bad_role",
            image_role="overhead",
        )


def test_pytorch_export_requires_torch_and_runs_parity_when_available(tmp_path: Path, monkeypatch):
    pytest.importorskip("onnxruntime")

    ds = _write_lerobot_v3_dataset(tmp_path / "ds_pt", dof=7)
    out_missing = tmp_path / "pkg_no_torch"

    real_import = builtins.__import__

    def _block_torch(name: str, *args: Any, **kwargs: Any):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_torch)
    with pytest.raises(RuntimeError, match="PyTorch is required"):
        export_pytorch_policy_from_dataset(object(), ds, out_missing, policy_id="no_torch")
    assert not out_missing.exists()

    # Restore __import__ and test full orchestration with a lightweight fake torch module
    monkeypatch.setattr(builtins, "__import__", real_import)

    w = np.eye(7, dtype=np.float32) * 0.75
    b = np.full(7, 0.05, dtype=np.float32)
    onnx_bytes = build_linear_onnx_bytes("observation.state", "action", w, b)

    class FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def detach(self) -> FakeTensor:
            return self

        def cpu(self) -> FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class FakeModel:
        def __init__(self) -> None:
            self.eval_called = False

        def eval(self) -> FakeModel:
            self.eval_called = True
            return self

        def __call__(self, x: FakeTensor) -> FakeTensor:
            return FakeTensor(x.numpy() @ w + b)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> bool:
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda arr: FakeTensor(arr)
    fake_torch.no_grad = lambda: _NoGrad()
    fake_onnx = types.ModuleType("torch.onnx")

    def _fake_export(model: Any, args: Any, f: str, **kwargs: Any) -> None:
        Path(f).write_bytes(onnx_bytes)

    fake_onnx.export = _fake_export
    fake_torch.onnx = fake_onnx
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.onnx", fake_onnx)

    model = FakeModel()
    out_pt = tmp_path / "pkg_fake_torch"
    res = export_pytorch_policy_from_dataset(
        model,
        ds,
        out_pt,
        policy_id="torch_parity_ok",
        robot="b601dm",
        num_random_samples=4,
    )
    assert model.eval_called is True
    assert res.num_samples_checked == 4
    assert res.max_observed_err is not None and res.max_observed_err < 1e-4
    manifest = validate_policy_dir(out_pt)
    validate_execution_contract(
        manifest,
        _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=[f"joint_{i + 1}" for i in range(7)]),
        follower="rebot-dm",
        strict=True,
    )


def test_cli_rebot_policy_export_outputs_sha256_and_handles_errors(tmp_path: Path, capsys):
    pytest.importorskip("onnxruntime")

    ds = _write_lerobot_v3_dataset(tmp_path / "ds_cli", dof=7)
    onnx_src = tmp_path / "src.onnx"
    onnx_src.write_bytes(
        build_linear_onnx_bytes(
            "observation.state",
            "action",
            np.eye(7, dtype=np.float32),
            np.zeros(7, dtype=np.float32),
        )
    )

    out_cli = tmp_path / "cli_pkg"
    rc = main(
        [
            "--onnx",
            str(onnx_src),
            "--dataset",
            str(ds),
            "--out",
            str(out_cli),
            "--policy-id",
            "cli_policy",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["policy_id"] == "cli_policy"
    assert payload["robot"] == "b601dm"
    assert payload["action_space"] == "joint_positions"
    assert payload["unit_mode"] == "rad"
    assert payload["policy_sha256"] == compute_policy_sha256(out_cli)
    assert len(payload["policy_sha256"]) == 64

    manifest = validate_policy_dir(out_cli)
    validate_execution_contract(
        manifest,
        _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=[f"joint_{i + 1}" for i in range(7)]),
        follower="rebot-dm",
        strict=True,
    )

    # Non-joint_positions action_space must fail closed in CLI
    bad_out = tmp_path / "cli_bad_as"
    rc_bad = main(
        [
            "--onnx",
            str(onnx_src),
            "--dataset",
            str(ds),
            "--out",
            str(bad_out),
            "--action-space",
            "cartesian_xy_target",
        ]
    )
    assert rc_bad == 1
    assert not bad_out.exists()
    err_out = capsys.readouterr().err
    assert "joint_positions" in err_out
