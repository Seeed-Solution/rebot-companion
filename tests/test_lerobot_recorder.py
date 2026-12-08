"""LeRobot recorder: synthetic observations + synthetic H.264 camera -> LeRobot v3.0 dataset.

The structural checks run with PyAV + pyarrow (dev group). Loading with ``LeRobotDataset`` needs
``lerobot`` (Python >= 3.12, torch); it runs in-process when importable, else through the
interpreter named by ``REBOT_LEROBOT_PYTHON`` (a venv with ``lerobot[dataset]`` 0.6.1 or 0.7.0), else skips.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")
pq = pytest.importorskip("pyarrow.parquet")

from rebot.client import ArmStatus  # noqa: E402
from rebot_companion.lerobot_recorder import (  # noqa: E402
    CameraFrame,
    CameraStream,
    EpisodeSummary,
    LeRobotRecorder,
    ObservationStream,
    RecorderError,
    VideoSettings,
    armd_url,
    camera_url,
)

FPS = 30
CAM = "observation.images.recamera"
W, H = 64, 48


def level(i: int) -> int:
    """Gray level drawn into synthetic camera frame ``i``."""
    return 16 + (i * 8) % 224


def h264_aus(n: int, w: int = W, h: int = H) -> list[bytes]:
    """Annex-B access units of ``n`` uniform gray frames (libx264, no B-frames)."""
    ctx = av.CodecContext.create("libx264", "w")
    ctx.width, ctx.height, ctx.pix_fmt = w, h, "yuv420p"
    ctx.time_base = Fraction(1, FPS)
    ctx.options = {"bf": "0", "g": "10", "tune": "zerolatency", "preset": "ultrafast"}
    aus = []
    for i in range(n):
        frame = av.VideoFrame.from_ndarray(np.full((h, w, 3), level(i), np.uint8), format="rgb24")
        frame.pts = i
        aus += [bytes(p) for p in ctx.encode(frame)]
    aus += [bytes(p) for p in ctx.encode(None)]
    return aus


def obs(t: float, n: int = 7) -> ArmStatus:
    pos = [round(t, 4) + j for j in range(n)]
    return ArmStatus.from_dict(
        {
            "timestamp": t,
            "positions": pos,
            "velocities": [0.1] * n,
            "torques": [0.2] * n,
            "commanded_positions": [p + 0.5 for p in pos],
            "safety_state": "Armed",
            "is_torqued": True,
        }
    )


class FakeObservations:
    """Observation source updated at 200 Hz; positions encode the host time since start."""

    def __init__(self) -> None:
        self._latest = None
        self._history = []
        self._stop = threading.Event()
        self.t0 = time.monotonic()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self._stop.wait(0.005):
            now = time.monotonic()
            self._latest = (now, obs(now - self.t0))
            self._history = self._history[-99:] + [self._latest]

    def wait_first(self, timeout: float) -> None:
        end = time.monotonic() + timeout
        while self._latest is None and time.monotonic() < end:
            time.sleep(0.01)

    def latest(self):
        return self._latest

    def at_or_before(self, t: float):
        return next((e for e in reversed(self._history) if e[0] <= t), None)

    def close(self) -> None:
        self._stop.set()


class FakeCamera(CameraStream):
    """The real PyAV decode path, fed synthetic access units at 30 fps instead of a socket."""

    def __init__(self, aus: list[bytes]) -> None:
        super().__init__("127.0.0.1")
        self.aus = aus

    def start(self) -> None:
        threading.Thread(target=self._feed, daemon=True).start()

    def _feed(self) -> None:
        for i, au in enumerate(self.aus):
            if self._stop.is_set():
                return
            self.handle(au + (1_700_000_000_000 + i * 33).to_bytes(8, "little"), time.monotonic())
            time.sleep(1 / FPS)

    def close(self) -> None:
        self._stop.set()


def decode_means(path: Path) -> list[float]:
    with av.open(str(path)) as c:
        return [float(f.to_ndarray(format="rgb24").mean()) for f in c.decode(video=0)]


def check_structure(root: Path, lengths: list[int], video: bool = True) -> dict:
    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    assert info["fps"] == FPS
    assert info["total_episodes"] == len(lengths)
    assert info["total_frames"] == sum(lengths)
    assert info["splits"] == {"train": f"0:{len(lengths)}"}
    for key in ("observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index"):
        assert key in info["features"]
    eps = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    assert [e["length"] for e in eps] == lengths
    start = 0
    for i, e in enumerate(eps):
        assert e["episode_index"] == i
        assert (e["dataset_from_index"], e["dataset_to_index"]) == (start, start + lengths[i])
        data = pq.read_table(root / info["data_path"].format(chunk_index=0, file_index=i)).to_pydict()
        assert data["index"] == list(range(start, start + lengths[i]))
        assert data["frame_index"] == list(range(lengths[i]))
        assert set(data["episode_index"]) == {i}
        np.testing.assert_allclose(data["timestamp"], np.arange(lengths[i]) / FPS, atol=1e-6)
        assert len(data["observation.state"][0]) == 7
        if video:
            vpath = root / info["video_path"].format(video_key=CAM, chunk_index=0, file_index=i)
            assert len(decode_means(vpath)) == lengths[i]
            assert e[f"videos/{CAM}/to_timestamp"] == pytest.approx(lengths[i] / FPS)
        start += lengths[i]
    stats = json.loads((root / "meta/stats.json").read_text())
    assert stats["action"]["count"] == [sum(lengths)]
    assert set(stats["action"]) == {"min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"}
    tasks = pq.read_table(root / "meta/tasks.parquet")
    assert tasks.column_names == ["task_index", "task"]
    assert json.loads(tasks.schema.metadata[b"pandas"])["index_columns"] == ["task"]
    if video:
        vinfo = info["features"][CAM]
        assert vinfo["dtype"] == "video" and vinfo["shape"] == [H, W, 3]
        assert len(stats[CAM]["mean"]) == 3
    return info


# --------------------------------------------------------------------------- scripted (add_frame)


def write_scripted(root: Path, lengths=(20, 15)) -> None:
    rec = LeRobotRecorder(
        root, "test/scripted", fps=FPS, camera_url=None, armd_host=None, task="pick the cup", with_camera=True
    )
    for n in lengths:
        rec.start_episode(sample=False)
        for i in range(n):
            o = obs(i / FPS)
            rec.add_frame(o.positions, o.commanded_positions, np.full((H, W, 3), level(i), np.uint8))
        rec.stop_episode()
        rec.save()
    rec.close()


def test_scripted_dataset(tmp_path):
    root = tmp_path / "scripted"
    write_scripted(root)
    info = check_structure(root, [20, 15])
    means = decode_means(root / info["video_path"].format(video_key=CAM, chunk_index=0, file_index=0))
    assert means == pytest.approx([level(i) for i in range(20)], abs=4)
    data = pq.read_table(root / "data/chunk-000/file-001.parquet").to_pydict()
    assert data["action"][3][0] == pytest.approx(3 / FPS + 0.5, abs=1e-4)
    assert not (root / ".recording").exists()


def test_discard_keeps_indices_contiguous(tmp_path):
    rec = LeRobotRecorder(tmp_path / "d", "test/d", fps=FPS, camera_url=None, armd_host=None, task="t")
    for n, keep in ((5, True), (7, False), (4, True)):
        rec.start_episode(sample=False)
        for i in range(n):
            rec.add_frame([i] * 7, [i] * 7)
        rec.stop_episode()
        rec.save() if keep else rec.discard()
    rec.close()
    check_structure(tmp_path / "d", [5, 4], video=False)


def test_root_must_be_empty(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "f").write_text("")
    with pytest.raises(RecorderError):
        LeRobotRecorder(tmp_path / "x", "a/b", camera_url=None, armd_host=None)


# --------------------------------------------------------------------------- live sampler


def test_live_sampling_with_synthetic_streams(tmp_path):
    root = tmp_path / "live"
    cam = FakeCamera(h264_aus(90))
    rec = LeRobotRecorder(
        root,
        "test/live",
        fps=FPS,
        task="pick the cup",
        obs_source=FakeObservations(),
        frame_source=cam,
        extras=("velocity", "effort"),
    )
    with rec:
        summaries = []
        for _ in range(2):
            rec.start_episode()
            time.sleep(0.6)
            summaries.append(rec.stop_episode())
            rec.save()
    lengths = [s.frames for s in summaries]
    assert all(15 <= n <= 20 for n in lengths), lengths
    info = check_structure(root, lengths)
    assert info["features"]["observation.velocity"]["shape"] == [7]
    data = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pydict()
    np.testing.assert_allclose(np.array(data["action"]) - np.array(data["observation.state"]), 0.5, atol=1e-5)
    # state encodes host time; consecutive rows are about one period apart (zero-order hold of a 200 Hz source)
    dt = np.diff(np.array(data["observation.state"])[:, 0])
    assert abs(np.median(dt) - 1 / FPS) < 0.01, dt
    s = summaries[0]
    assert s.obs_age_ms_max < 50 and s.camera_age_ms_max < 200
    assert s.camera_device_ms is not None and s.armd_timestamp is not None
    lines = (root / "meta/rebot_episodes.jsonl").read_text().splitlines()
    assert [json.loads(x)["episode_index"] for x in lines] == [0, 1]
    # camera frames come from the decoded stream: gray levels follow the synthetic sequence
    means = decode_means(root / "videos" / CAM / "chunk-000/file-000.mp4")
    assert all(any(abs(m - level(i)) < 6 for i in range(90)) for m in means)


def test_overdue_ticks_never_use_samples_received_after_their_due_time(tmp_path):
    src = FakeObservations()
    rec = LeRobotRecorder(tmp_path / "late", "test/late", fps=FPS, task="t", obs_source=src, camera_url=None)
    real_add = rec.add_frame
    calls = []

    def stalling_add(*a, **kw):
        calls.append(1)
        if len(calls) == 5:
            time.sleep(4 / FPS)  # the next ticks are overdue
        return real_add(*a, **kw)

    rec.add_frame = stalling_add
    with rec:
        rec.start_episode()
        started = time.monotonic()  # the sampler's t0 is no later than this
        time.sleep(0.5)
        summary = rec.stop_episode()
        rec.save()
    assert summary.late_ticks >= 1
    data = pq.read_table(tmp_path / "late/data/chunk-000/file-000.parquet").to_pydict()
    rx = np.array(data["observation.state"])[:, 0] + src.t0  # host receive time of each row's sample
    due_bound = started + np.arange(len(rx)) / FPS
    assert np.all(rx <= due_bound + 1e-3), (rx - due_bound)[rx > due_bound + 1e-3]
    assert summary.obs_age_ms_mean >= 0


def test_stop_episode_while_the_sampler_is_inside_add_frame(tmp_path):
    src = FakeObservations()
    rec = LeRobotRecorder(tmp_path / "race", "test/race", fps=FPS, task="t", obs_source=src, camera_url=None)
    stopping = threading.Event()
    real_add, real_stop = rec.add_frame, rec.stop_episode

    def slow_add(*a, **kw):
        if stopping.is_set() or len(rec._ep.state) >= 3:
            stopping.wait(2)  # hold this tick until stop_episode() has begun
            time.sleep(0.05)
        return real_add(*a, **kw)

    def stop():
        stopping.set()
        return real_stop()

    rec.add_frame = slow_add
    with rec:
        rec.start_episode()
        time.sleep(0.3)
        summary = stop()
        rec.save()
    assert summary.frames >= 3


def test_latest_only_source_updating_before_the_first_read_does_not_stop_the_sampler(tmp_path):
    class AlwaysFresh:
        """latest()-only source whose newest item always arrived just now, i.e. after any due time
        computed before the call (deterministic form of an update between clock start and first read)."""

        def latest(self):
            now = time.monotonic()
            return now, obs(now)

    rec = LeRobotRecorder(tmp_path / "fresh", "t/fresh", fps=FPS, task="t", obs_source=AlwaysFresh(), camera_url=None)
    rec.start_episode()
    time.sleep(0.2)
    summary = rec.stop_episode()
    assert rec.check_sources() is None
    assert summary.frames > 0 and summary.obs_age_ms_mean >= 0
    rec.discard()


def test_a_failing_seed_read_is_reported_by_stop_episode(tmp_path):
    class Broken:
        def latest(self):
            raise ValueError("observation source broke")

    rec = LeRobotRecorder(tmp_path / "broken", "t/b", fps=FPS, task="t", obs_source=Broken(), camera_url=None)
    rec.start_episode()
    time.sleep(0.1)
    with pytest.raises(RecorderError, match="observation source broke"):
        rec.stop_episode()
    rec.discard()


def test_failed_open_closes_the_sources_it_started(tmp_path):
    class Source:
        def __init__(self, fail: str = "") -> None:
            self.fail, self.started, self.closed = fail, False, False

        def start(self) -> None:
            if self.fail == "start":
                raise RecorderError("cannot open camera")
            self.started = True

        def wait_first(self, timeout: float) -> None:
            if self.fail == "wait":
                raise RecorderError("no data")

        def close(self) -> None:
            self.closed = True

    for fail in ("start", "wait"):
        obs_src, cam = Source(), Source(fail)
        rec = LeRobotRecorder(
            tmp_path / fail, "t/x", camera_url=None, obs_source=obs_src, frame_source=cam, with_camera=False
        )
        with pytest.raises(RecorderError):
            with rec:
                pass
        assert obs_src.started and obs_src.closed, fail
        assert cam.closed or not cam.started, fail


def test_observation_stream_is_lease_free(armd, tmp_path):
    rec = LeRobotRecorder(tmp_path / "armd", "test/armd", fps=FPS, camera_url=None, armd_host=armd.url, task="t")
    with rec:
        rec.start_episode()
        time.sleep(0.3)
        summary = rec.stop_episode()
        rec.save()
    assert summary.frames >= 5
    assert armd.acquires == []
    assert any("obs_hz=60" in p for p in armd.ws_paths)
    check_structure(tmp_path / "armd", [summary.frames], video=False)


def test_observation_stream_parse():
    s = ObservationStream("10.0.0.2")
    assert s.url == "ws://10.0.0.2:8765/api/v1/ws"
    assert s.parse(json.dumps({"type": "lease_granted"})) is None
    o = s.parse(json.dumps({"positions": [1.0] * 7, "safety_state": "Idle", "timestamp": 3.0}))
    assert o.positions == [1.0] * 7


# --------------------------------------------------------------------------- LeRobotDataset


LOAD_SCRIPT = r"""
import json, sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
root, repo_id, cam = sys.argv[1], sys.argv[2], sys.argv[3]
ds = LeRobotDataset(repo_id, root=root)
out = {"len": len(ds), "episodes": ds.num_episodes, "fps": ds.fps, "frames": []}
for i in (0, 5, 19, 20, len(ds) - 1):
    item = ds[i]
    out["frames"].append({
        "i": i, "episode": int(item["episode_index"]), "frame": int(item["frame_index"]),
        "ts": float(item["timestamp"]), "action0": float(item["action"][0]),
        "image_shape": list(item[cam].shape), "image_mean": float(item[cam].mean()) * 255,
        "task": item["task"],
    })
print(json.dumps(out))
"""


def lerobot_python() -> str | None:
    try:
        import lerobot  # noqa: F401

        return sys.executable
    except ImportError:
        return os.environ.get("REBOT_LEROBOT_PYTHON") or None


def test_lerobot_dataset_loads(tmp_path):
    python = lerobot_python()
    if python is None:
        pytest.skip(
            "lerobot not importable (needs Python >= 3.12 and torch; not a dev dependency). "
            "Set REBOT_LEROBOT_PYTHON to a venv python with lerobot[dataset] 0.6.1 or 0.7.0"
        )
    root = tmp_path / "scripted"
    write_scripted(root)
    res = subprocess.run(
        [python, "-c", LOAD_SCRIPT, str(root), "test/scripted", CAM],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    assert res.returncode == 0, res.stderr[-3000:]
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out["len"] == 35 and out["episodes"] == 2 and out["fps"] == FPS
    for f in out["frames"]:
        assert f["image_shape"] == [3, H, W]
        assert f["ts"] == pytest.approx(f["frame"] / FPS, abs=1e-4)
        assert f["image_mean"] == pytest.approx(level(f["frame"]), abs=4)
        assert f["action0"] == pytest.approx(f["frame"] / FPS + 0.5, abs=1e-4)
        assert f["task"] == "pick the cup"
    assert [(f["episode"], f["frame"]) for f in out["frames"]] == [(0, 0), (0, 5), (0, 19), (1, 0), (1, 14)]


# --------------------------------------------------------------------------- CLI


def test_cli_no_prompt(armd, tmp_path, capsys):
    from rebot_companion.lerobot_recorder import main

    root = tmp_path / "cli"
    argv = ["--armd", armd.url, "--no-camera", "--repo-id", "t/cli", "--root", str(root), "--task", "t"]
    assert main(argv + ["--episodes", "2", "--episode-s", "0.3", "--no-prompt"]) == 0
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_episodes"] == 2
    assert "2 episode(s)" in capsys.readouterr().out


def test_cli_enter_driven(armd, tmp_path, monkeypatch, capsys):
    from rebot_companion.lerobot_recorder import main

    r, w = os.pipe()
    monkeypatch.setattr(sys, "stdin", os.fdopen(r, "r"))

    def typist() -> None:
        with os.fdopen(w, "w") as f:
            # start, stop, save | start, stop, discard | start, stop, save-and-quit
            for delay, line in [(0.3, ""), (0.4, ""), (0.1, ""), (0.1, ""), (0.3, ""), (0.1, "d"), (0.1, "")]:
                time.sleep(delay)
                f.write(line + "\n")
                f.flush()
            time.sleep(0.3)
            f.write("\n")
            f.flush()
            time.sleep(0.1)
            f.write("q\n")

    threading.Thread(target=typist, daemon=True).start()
    root = tmp_path / "enter"
    argv = ["--armd", armd.url, "--no-camera", "--repo-id", "t/e", "--root", str(root), "--task", "t"]
    assert main(argv + ["--episodes", "5", "--episode-s", "10"]) == 0
    out = capsys.readouterr().out
    assert "discarded" in out
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_episodes"] == 2


def test_host_urls_bracket_ipv6_literals():
    assert armd_url("192.168.16.1") == "http://192.168.16.1:8765"
    assert armd_url("h:9000") == "http://h:9000"
    assert armd_url("fd00::2") == "http://[fd00::2]:8765"
    assert armd_url("[fd00::2]:9000") == "http://[fd00::2]:9000"
    assert camera_url("fd00::2") == "ws://[fd00::2]:8001/"
    assert camera_url("192.168.16.1") == "ws://192.168.16.1:8001/"
    assert camera_url("ws://x/y") == "ws://x/y"


def test_recorder_7dof_toolless_deg_mode(tmp_path: Path):
    """7-DOF toolless arm in deg mode records J7 as degrees (57.2957795), NOT 50.0 gripper openness."""
    import math

    from rebot.client import JointLimit, ObservationSchema

    schema = ObservationSchema(
        dof=7,
        joint_names=[f"joint_{i + 1}" for i in range(7)],
        limits=[
            JointLimit(name=f"j{i + 1}", min_position=-3.14, max_position=3.14, max_velocity=2.0, max_acceleration=5.0)
            for i in range(7)
        ],
        fields=[],
        capabilities={},
        arm_dof=7,
        gripper_joint=None,
    )
    rec = LeRobotRecorder(
        tmp_path / "rec_toolless", "test/repo", unit_mode="deg", fps=10, armd_host=None, camera_url=None
    )
    rec.schema = schema
    rec.arm_dof = 7
    rec.gripper_joint = None
    rec.limits = schema.limits
    rec._schema_fetched = True

    rec.start_episode(sample=False)
    state = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # J7 = 1.0 rad
    action = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    rec.add_frame(state=state, action=action)

    assert rec.gripper_joint is None
    assert rec.arm_dof == 7
    rec_state = rec._ep.state[0]
    expected_deg = math.degrees(1.0)  # ~57.2957795 deg
    assert rec_state[6] == pytest.approx(expected_deg, rel=1e-5)
    assert rec_state[6] != pytest.approx(50.0, rel=1e-2)


def test_recorder_add_frame_rejected_frame_preserves_state(tmp_path: Path):
    rec = LeRobotRecorder(tmp_path / "rec_reject", "test/reject", fps=10, armd_host=None, camera_url=None)
    assert rec._dof is None
    assert rec.arm_dof is None
    assert rec.gripper_joint is None

    rec.start_episode(sample=False)

    # 1. 7-element frame containing NaN is rejected
    with pytest.raises(ValueError, match="state\\[0\\] must be finite"):
        rec.add_frame(state=[float("nan")] * 7, action=[0.0] * 7)

    # State must be completely unmutated!
    assert rec._dof is None
    assert rec.arm_dof is None
    assert rec.gripper_joint is None
    assert len(rec._ep.state) == 0

    # 2. 7-element frame containing bool is rejected
    with pytest.raises(ValueError, match="state\\[0\\] must be numeric, got True"):
        rec.add_frame(state=[True] * 7, action=[0.0] * 7)

    assert rec._dof is None
    assert rec.arm_dof is None
    assert rec.gripper_joint is None
    assert len(rec._ep.state) == 0

    # 3. Subsequent valid 6-element frame succeeds and sets _dof=6
    rec.add_frame(state=[0.1] * 6, action=[0.2] * 6)
    assert rec._dof == 6
    assert len(rec._ep.state) == 1
    assert rec._ep.state[0] == [0.1] * 6
    assert rec._ep.action[0] == [0.2] * 6

    rec.stop_episode()
    rec.save()

    info = json.loads((tmp_path / "rec_reject/meta/info.json").read_text())
    assert info["features"]["observation.state"]["shape"] == [6]
    assert info["features"]["action"]["shape"] == [6]


def test_lerobot_recorder_rejects_np_bool_overflow_and_cross_episode_dof(tmp_path: Path):
    import numpy as np

    from rebot.client import JointLimit

    rec = LeRobotRecorder(
        tmp_path / "rec_hardened", "test/hardened", fps=10, camera_url=None, armd_host=None, unit_mode="deg"
    )
    rec.limits = [JointLimit(f"j{i}", -3.14, 3.14, 1.0, 1.0) for i in range(6)]
    rec.start_episode()

    # 1. numpy.bool_ elements rejected
    np_bools = np.array([True, False, True, False, True, False], dtype=bool)
    with pytest.raises(ValueError, match="state\\[0\\] must be numeric"):
        rec.add_frame(state=np_bools, action=[0.0] * 6)
    assert rec._dof is None
    assert len(rec._ep.state) == 0

    # 2. Degree conversion overflow (1e308 deg * pi/180 -> math.isfinite / OverflowError)
    with pytest.raises(ValueError, match="must be finite"):
        rec.add_frame(state=[1e308] * 6, action=[0.0] * 6)
    assert rec._dof is None
    assert len(rec._ep.state) == 0

    # 3. Valid episode 0 with 6 DOF
    rec.add_frame(state=[0.0] * 6, action=[0.0] * 6)
    assert rec._dof == 6
    rec.stop_episode()
    rec.save()

    # 4. Episode 1 attempting 7 DOF must fail closed without mutating _dof or adding rows
    rec.start_episode()
    with pytest.raises(ValueError, match="state has 7 values, expected dataset DOF 6"):
        rec.add_frame(state=[0.0] * 7, action=[0.0] * 7)
    assert rec._dof == 6
    assert len(rec._ep.state) == 0
    rec.stop_episode()
    rec.discard()


def _bframe_h264_aus(n: int = 6, w: int = W, h: int = H) -> list[tuple[bytes, int]]:
    """Annex-B H.264 AUs with B-frames (decode buffers & reorders frames across AUs)."""
    import io

    buf = io.BytesIO()
    pres_pts: list[int] = []
    with av.open(buf, mode="w", format="h264") as out_c:
        s = out_c.add_stream("libx264", rate=10)
        s.width, s.height = w, h
        s.pix_fmt = "yuv420p"
        s.max_b_frames = 2
        s.options = {"x264-params": "aud=1:repeat-headers=1:bframes=2:b-adapt=0"}
        for i in range(n):
            vf = av.VideoFrame.from_ndarray(np.full((h, w, 3), level(i), dtype=np.uint8), format="rgb24")
            vf.pts = i
            for p in s.encode(vf):
                pres_pts.append(int(p.pts))
                out_c.mux(p)
        for p in s.encode(None):
            pres_pts.append(int(p.pts))
            out_c.mux(p)
    parts = buf.getvalue().split(b"\x00\x00\x00\x01\x09")
    aus = [b"\x00\x00\x00\x01\x09" + p for p in parts[1:]]
    assert len(aus) == len(pres_pts) == n
    return list(zip(aus, pres_pts))


def test_camera_stream_carries_source_timestamps_across_delayed_decode():
    # 1. Real PyAV H.264 stream (1 s AU spacing: 0 ms, 1000 ms, 2000 ms)
    aus = h264_aus(3)
    cam = CameraStream("127.0.0.1")
    for idx, au in enumerate(aus):
        cam.handle(au + (idx * 1000).to_bytes(8, "little"), 100.0 + idx)

    history = list(cam._history)
    assert len(history) == 3
    for idx, (rx, cf) in enumerate(history):
        assert cf.device_ts_ms == idx * 1000
        assert rx == pytest.approx(100.0 + idx)
        assert round(float(cf.frame.to_ndarray(format="rgb24").mean())) == pytest.approx(level(idx), abs=3)

    # 2. Real PyAV B-frame H.264 stream with 1 s spacing: delayed & reordered output keeps source ts & rx
    b_aus = _bframe_h264_aus(6)
    cam_b = CameraStream("127.0.0.1")
    for idx, (au, _) in enumerate(b_aus):
        cam_b.handle(au + (idx * 1000).to_bytes(8, "little"), 100.0 + idx)
    # Flush remaining buffered B-frames through the underlying decoder to verify all 6 mappings
    flushed = cam_b._decoder.feed_frames(None)
    emitted = [
        (rx, cf.device_ts_ms, round(float(cf.frame.to_ndarray(format="rgb24").mean()))) for rx, cf in cam_b._history
    ]
    for frame, meta in flushed:
        orig_ts, orig_rx = meta
        emitted.append((orig_rx, orig_ts, round(float(frame.to_ndarray(format="rgb24").mean()))))
    assert len(emitted) == 6
    # First decoded frame (captured at device_ts_ms=0, rx=100.0) MUST be stamped 0 / 100.0, NEVER 1000 / 101.0
    assert emitted[0][0] == pytest.approx(100.0)
    assert emitted[0][1] == 0
    # Verify every emitted frame (in presentation order 0..5) matches the originating AU's ts, rx, and pixel level
    for pres_idx, (rx, dev_ts, mean_val) in enumerate(emitted):
        orig_idx = dev_ts // 1000
        assert b_aus[orig_idx][1] == pres_idx
        assert rx == pytest.approx(100.0 + orig_idx)
        assert mean_val == pytest.approx(level(pres_idx), abs=3)

    # 3. Deterministic delayed-output decoder test (buffers AU 0 @ ts=0,rx=10.0 until AU 1 @ ts=1000,rx=11.0)
    class _FakeFrame:
        def __init__(self, pts: int | None) -> None:
            self.pts = pts

    class _DelayedCtx:
        def __init__(self) -> None:
            self._buf: list[int | None] = []

        def decode(self, pkt):
            if pkt is None:
                out = [_FakeFrame(p) for p in self._buf]
                self._buf.clear()
                return out
            self._buf.append(pkt.pts)
            if len(self._buf) < 2:
                return []
            return [_FakeFrame(self._buf.pop(0))]

    cam_d = CameraStream("127.0.0.1")
    cam_d._decoder._ctx = _DelayedCtx()

    cam_d.handle(aus[0] + (0).to_bytes(8, "little"), 10.0)
    assert cam_d.latest() is None  # delayed: nothing emitted yet

    now = 11.0
    cam_d.handle(aus[1] + (1000).to_bytes(8, "little"), now)
    latest = cam_d.latest()
    assert latest is not None
    got_rx, got_cf = latest
    assert got_rx == pytest.approx(10.0)
    assert got_cf.device_ts_ms == 0
    assert got_cf.seq == 1
    # Age at `now = 11.0` is 1.0 s -> exceeds a 100 ms (0.1 s) freshness budget
    assert (now - got_rx) == pytest.approx(1.0)
    assert (now - got_rx) > 0.1


def test_camera_stream_and_recorder_preserve_unknown_provenance_for_missing_pts(tmp_path: Path):
    import av

    aus = h264_aus(2)

    class _BadPtsCtx:
        def __init__(self, pts_seq: list[int | None]) -> None:
            self._pts_seq = list(pts_seq)

        def decode(self, pkt):
            if pkt is None or not self._pts_seq:
                return []
            vf = av.VideoFrame.from_ndarray(np.full((24, 32, 3), 80, dtype=np.uint8), format="rgb24")
            vf.pts = self._pts_seq.pop(0)
            return [vf]

    # 1. CameraStream.handle with pts=None and unrecognized pts=999999 must never stamp current AU ts.
    cam = CameraStream("127.0.0.1")
    cam._decoder._ctx = _BadPtsCtx([None, 999999])
    cam.handle(aus[0] + (1000).to_bytes(8, "little"), 10.0)
    latest0 = cam.latest()
    assert latest0 is not None
    assert latest0[1].device_ts_ms is None
    assert latest0[1].capture_time_source == "unknown"

    cam.handle(aus[1] + (2000).to_bytes(8, "little"), 11.0)
    latest1 = cam.latest()
    assert latest1 is not None
    assert latest1[1].device_ts_ms is None
    assert latest1[1].capture_time_source == "unknown"

    # 2. CameraStream.parse also preserves unknown provenance.
    cam_p = CameraStream("127.0.0.1")
    cam_p._decoder._ctx = _BadPtsCtx([None])
    parsed_cf = cam_p.parse(aus[0] + (3000).to_bytes(8, "little"))
    assert parsed_cf is not None
    assert parsed_cf.device_ts_ms is None
    assert parsed_cf.capture_time_source == "unknown"

    # 3. LeRobotRecorder records unknown-source marker in summary and meta/rebot_episodes.jsonl.
    class _FixedObs:
        def latest(self):
            return (0.0, obs(0.0))

    class _UnknownCamSource:
        def __init__(self, cf: CameraFrame) -> None:
            self._cf = cf

        def latest(self):
            return (0.0, self._cf)

    rec = LeRobotRecorder(
        tmp_path / "ds_unknown_pts",
        "local/unknown_pts",
        fps=10,
        obs_source=_FixedObs(),
        frame_source=_UnknownCamSource(latest1[1]),
        task="test unknown pts",
        video=VideoSettings(vcodec="h264"),
    )
    with rec:
        rec.start_episode(sample=True)
        time.sleep(0.25)
        summary = rec.stop_episode()
        assert rec.save() == 0

    assert summary.frames >= 1
    assert summary.camera_device_ms is None
    assert summary.camera_capture_time_source == "unknown"
    assert summary.camera_unknown_ts_frames == summary.frames

    ep_lines = (tmp_path / "ds_unknown_pts" / "meta" / "rebot_episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ep_lines) == 1
    row = json.loads(ep_lines[0])
    assert row["camera_device_ms"] is None
    assert row["camera_capture_time_source"] == "unknown"
    assert row["camera_unknown_ts_frames"] == summary.frames


def test_episode_summary_positional_compatibility():
    # Positional construction matching the pre-existing 13-field EpisodeSummary layout must bind
    # host_start_unix and episode_index in their original slots, with new provenance fields appended at the end.
    s = EpisodeSummary(
        10,
        1.0,
        "pick",
        0,
        0,
        1.0,
        2.0,
        3.0,
        4.0,
        (0.0, 1.0),
        (100, 200),
        1700000000.0,
        7,
    )
    assert s.host_start_unix == pytest.approx(1700000000.0)
    assert s.episode_index == 7
    assert s.camera_capture_time_source is None
    assert s.camera_unknown_ts_frames == 0
