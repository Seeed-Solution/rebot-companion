"""Snapshots from a fake camera WebSocket replaying a committed H.264 fixture.

``tests/fixtures/h264_320x240_3au.bin`` holds three stream messages, each prefixed with a 4-byte
little-endian length: a P access unit, an IDR access unit (SPS + PPS + IDR) and another P access
unit, each followed by the stream's 8-byte little-endian unix-ms tail. Generated with::

    ffmpeg -f lavfi -i testsrc=size=320x240:rate=10 -frames:v 4 -c:v libx264 -g 2 -bf 0 \\
        -pix_fmt yuv420p -x264-params aud=1:repeat-headers=1:scenecut=0 \\
        -bsf:v h264_mp4toannexb -f h264 raw.h264

then split on access unit delimiters, keeping AUs 2..4 (P, IDR, P) with tails 1762000000000 + 100*i.
"""

from __future__ import annotations

import shutil
import struct
import threading
import time
from pathlib import Path

import pytest
from websockets.sync.server import serve

from rebot_companion.snapshot import (
    CameraUnavailable,
    SnapshotTimeout,
    VideoGrabber,
    is_idr,
    nal_types,
    snapshot_once,
    split_message,
)

FIXTURE = Path(__file__).parent / "fixtures" / "h264_320x240_3au.bin"
IDR_TS = 1_762_000_000_100


def load_messages() -> list[bytes]:
    data = FIXTURE.read_bytes()
    out, i = [], 0
    while i < len(data):
        (n,) = struct.unpack_from("<I", data, i)
        out.append(data[i + 4 : i + 4 + n])
        i += 4 + n
    return out


class FakeCamera:
    """Sends the given messages (in order, repeated) to every client, one every ``period`` s."""

    def __init__(self, messages: list[bytes], period: float = 0.02, repeat: bool = False) -> None:
        self.messages = messages
        self.period = period
        self.repeat = repeat
        self.clients = 0
        self.stopped = threading.Event()

    def handler(self, ws) -> None:
        self.clients += 1
        try:
            while not self.stopped.is_set():
                for m in self.messages:
                    ws.send(m)
                    time.sleep(self.period)
                if not self.repeat:
                    self.stopped.wait()  # keep the socket open, send nothing more
        except Exception:
            pass


@pytest.fixture
def camera():
    servers = []

    def start(messages, **kw):
        cam = FakeCamera(messages, **kw)
        server = serve(cam.handler, "127.0.0.1", 0)
        servers.append((cam, server))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cam.url = f"ws://127.0.0.1:{server.socket.getsockname()[1]}/"
        return cam

    yield start
    for cam, server in servers:
        cam.stopped.set()
        server.shutdown()


def test_fixture_framing():
    msgs = load_messages()
    assert len(msgs) == 3
    parsed = [split_message(m) for m in msgs]
    assert [ts for _, ts in parsed] == [IDR_TS - 100, IDR_TS, IDR_TS + 100]
    assert [is_idr(au) for au, _ in parsed] == [False, True, False]
    types = nal_types(parsed[1][0])
    assert {7, 8, 5} <= set(types)
    assert split_message(b"12345678") is None  # 8 bytes: tail only


def _assert_jpeg(snap, w=320, h=240):
    assert snap.jpeg[:3] == b"\xff\xd8\xff" and snap.jpeg[-2:] == b"\xff\xd9"
    assert (snap.width, snap.height) == (w, h)
    assert snap.device_ts_ms == IDR_TS  # P frame before the IDR is skipped
    assert abs(snap.host_rx_ms - time.time() * 1000) < 5000
    assert snap.host_rx_monotonic_ms is not None
    assert abs(snap.host_rx_monotonic_ms - time.monotonic() * 1000.0) < 5000
    assert snap.capture_age_ms is None
    assert snap.clock_uncertainty_ms is None


def test_snapshot_pyav(camera):
    pytest.importorskip("av")
    pytest.importorskip("PIL")
    cam = camera(load_messages())
    _assert_jpeg(snapshot_once(cam.url, timeout=3.0, backend="pyav"))
    _assert_jpeg(snapshot_once(cam.url, timeout=3.0, backend="pyav", max_width=160, jpeg_quality=60), 160, 120)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_snapshot_ffmpeg(camera):
    cam = camera(load_messages())
    _assert_jpeg(snapshot_once(cam.url, timeout=3.0, backend="ffmpeg"))


def test_timeout_without_idr(camera):
    msgs = load_messages()
    cam = camera([msgs[0], msgs[2]], repeat=True)  # P frames only
    t0 = time.monotonic()
    with pytest.raises(SnapshotTimeout):
        snapshot_once(cam.url, timeout=0.5, backend="ffmpeg" if shutil.which("ffmpeg") else "auto")
    assert time.monotonic() - t0 < 2.0


def test_camera_unavailable():
    with pytest.raises(CameraUnavailable):
        snapshot_once("ws://127.0.0.1:9/", timeout=1.0, backend="ffmpeg" if shutil.which("ffmpeg") else "auto")


def test_persistent_grabber_returns_latest_frame(camera):
    pytest.importorskip("av")
    pytest.importorskip("PIL")
    cam = camera(load_messages(), repeat=True)
    g = VideoGrabber(cam.url, backend="pyav")
    g.start()
    try:
        deadline = time.monotonic() + 3.0
        while g._latest is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert g._latest is not None
        clients = cam.clients
        snap = g.snapshot(max_age_ms=1000)
        assert snap.jpeg[:2] == b"\xff\xd8" and snap.width == 320
        assert snap.host_rx_monotonic_ms is not None
        assert snap.capture_age_ms is None
        assert cam.clients == clients  # served from the background decoder, no new connection
    finally:
        g.stop()


def test_persistent_grabber_snapshot_uses_monotonic_clock(monkeypatch: pytest.MonkeyPatch):
    PIL = pytest.importorskip("PIL")
    Image = PIL.Image
    import rebot_companion.snapshot as snap_mod

    g = VideoGrabber("ws://127.0.0.1:9/", backend="pyav")
    mono_now = 5000.0  # seconds
    monkeypatch.setattr(snap_mod.time, "monotonic", lambda: mono_now)
    # Wall-clock jumps far backward / forward would break time.time()-based age checks.
    monkeypatch.setattr(snap_mod.time, "time", lambda: 100.0)
    img = Image.new("RGB", (16, 12), color=(10, 20, 30))
    with g._lock:
        g._latest = (img, 123456, 100_000, mono_now * 1000.0 - 100.0)

    # Wall clock suddenly jumps +10_000s forward, yet monotonic age is only 100 ms <= 500 ms.
    monkeypatch.setattr(snap_mod.time, "time", lambda: 10_100.0)
    snap = g.snapshot(max_age_ms=500)
    assert snap.device_ts_ms == 123456
    assert snap.host_rx_monotonic_ms == pytest.approx(mono_now * 1000.0 - 100.0)
    assert snap.capture_age_ms is None

    # Advance monotonic clock past max_age_ms -> cache expires and falls through to snapshot_once.
    mono_now = 5001.0
    called: list[str] = []
    monkeypatch.setattr(snap_mod, "snapshot_once", lambda *a, **kw: called.append("once") or snap)
    g.snapshot(max_age_ms=500)
    assert called == ["once"]


def _bframe_h264_aus(n: int = 6, w: int = 64, h: int = 48) -> list[tuple[bytes, int]]:
    """Generate ``(au_bytes, presentation_idx)`` Annex-B H.264 AUs with B-frames (reordered + delayed decode)."""
    import io

    import av
    import numpy as np

    buf = io.BytesIO()
    pres_pts: list[int] = []
    with av.open(buf, mode="w", format="h264") as out_c:
        s = out_c.add_stream("libx264", rate=10)
        s.width, s.height = w, h
        s.pix_fmt = "yuv420p"
        s.max_b_frames = 2
        s.options = {"x264-params": "aud=1:repeat-headers=1:bframes=2:b-adapt=0"}
        for i in range(n):
            val = 20 + i * 35
            vf = av.VideoFrame.from_ndarray(np.full((h, w, 3), val, dtype=np.uint8), format="rgb24")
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


def test_pyav_decoder_carries_source_timestamps_and_bounds_pending_map(monkeypatch: pytest.MonkeyPatch):
    av = pytest.importorskip("av")
    Image = pytest.importorskip("PIL.Image")
    import numpy as np

    import rebot_companion.snapshot as snap_mod

    # 1. Real PyAV B-frame stream: delayed/reordered decode still maps each frame to its source AU meta.
    aus_with_pres = _bframe_h264_aus(6)
    # Confirm stream actually reorders & delays (decode order != presentation order)
    assert [pres for _, pres in aus_with_pres] != list(range(6))
    dec_b = snap_mod._PyAvDecoder()
    decoded_pairs: list[tuple[int, int, int]] = []
    for idx, (au, pres_idx) in enumerate(aus_with_pres):
        for frame, meta in dec_b.feed_frames(au, meta=(idx, pres_idx, idx * 1000)):
            mean_val = round(float(np.asarray(frame.to_ndarray(format="rgb24")).mean()))
            decoded_pairs.append((meta[0], meta[1], mean_val))
    for frame, meta in dec_b.feed_frames(None):
        mean_val = round(float(np.asarray(frame.to_ndarray(format="rgb24")).mean()))
        decoded_pairs.append((meta[0], meta[1], mean_val))
    assert len(decoded_pairs) == 6
    # Decoded output arrives in presentation order 0..5, and each frame carries its exact originating decode-order idx.
    assert [pres for _, pres, _ in decoded_pairs] == list(range(6))
    for decode_idx, pres_idx, mean_val in decoded_pairs:
        assert aus_with_pres[decode_idx][1] == pres_idx
        assert abs(mean_val - (20 + pres_idx * 35)) <= 3

    # 2. Pending metadata map stays bounded even if packets never yield frames.
    dec_bound = snap_mod._PyAvDecoder()
    for i in range(dec_bound._MAX_PENDING_META + 50):
        dec_bound._alloc_token((i,))
    assert len(dec_bound._pending_meta) == dec_bound._MAX_PENDING_META

    # 3. Deterministic delayed-output CodecContext: buffers AU 0 (ts=0) until AU 1 (ts=1000) arrives.
    class _FakeFrame:
        def __init__(self, pts: int | None, color: tuple[int, int, int]) -> None:
            self.pts = pts
            self._img = Image.new("RGB", (32, 24), color=color)

        def to_image(self):
            return self._img

    class _DelayedCtx:
        def __init__(self) -> None:
            self.buffered_pts: list[int | None] = []

        def decode(self, pkt):
            if pkt is None:
                out = [_FakeFrame(p, (200, 10, 10)) for p in self.buffered_pts]
                self.buffered_pts.clear()
                return out
            self.buffered_pts.append(pkt.pts)
            if len(self.buffered_pts) < 2:
                return []
            first = self.buffered_pts.pop(0)
            return [_FakeFrame(first, (10, 200, 10))]

    msgs = load_messages()
    idr_au, _ = split_message(msgs[1])
    p_au, _ = split_message(msgs[2])

    # Check decode_snapshot with delayed decoder and 1s-apart host arrival times
    now_mono = [100.0]
    now_wall = [1000.0]
    monkeypatch.setattr(snap_mod.time, "monotonic", lambda: now_mono[0])
    monkeypatch.setattr(snap_mod.time, "time", lambda: now_wall[0])

    orig_init = snap_mod._PyAvDecoder.__init__

    def _patched_init(self) -> None:
        orig_init(self)
        self._ctx = _DelayedCtx()

    monkeypatch.setattr(snap_mod._PyAvDecoder, "__init__", _patched_init)

    def _iter_delayed_aus():
        yield (idr_au, 0)
        now_mono[0] = 101.0  # +1000 ms later
        now_wall[0] = 1001.0
        yield (p_au, 1000)

    snap = snap_mod.decode_snapshot(_iter_delayed_aus(), backend="pyav")
    assert snap.device_ts_ms == 0
    assert snap.host_rx_ms == 1000_000
    assert snap.host_rx_monotonic_ms == pytest.approx(100_000.0)

    # Check VideoGrabber._run with the same delayed decoder and 1s spacing
    now_mono[0] = 200.0
    now_wall[0] = 2000.0

    class _FakeWs:
        def __init__(self, grabber: VideoGrabber) -> None:
            self._grabber = grabber
            self._step = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def recv(self, timeout: float = 0.5):
            if self._step == 0:
                self._step += 1
                return idr_au + (0).to_bytes(8, "little")
            if self._step == 1:
                self._step += 1
                now_mono[0] = 201.0
                now_wall[0] = 2001.0
                return p_au + (1000).to_bytes(8, "little")
            self._grabber._stop.set()
            raise TimeoutError()

    grabber = VideoGrabber("ws://127.0.0.1:9/", backend="pyav")
    monkeypatch.setattr(snap_mod._ws, "connect", lambda *a, **kw: _FakeWs(grabber))
    grabber._run()
    assert grabber._latest is not None
    _, got_dev_ts, got_rx_ms, got_rx_mono = grabber._latest
    assert got_dev_ts == 0
    assert got_rx_ms == 2000_000
    assert got_rx_mono == pytest.approx(200_000.0)
    # Confirm av is used so lint is happy
    assert av.__version__


def test_pyav_decoder_missing_or_unrecognized_pts_preserves_unknown_provenance(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("av")
    Image = pytest.importorskip("PIL.Image")

    import rebot_companion.snapshot as snap_mod

    class _FakeFrame:
        def __init__(self, pts: int | None) -> None:
            self.pts = pts
            self._img = Image.new("RGB", (16, 12), color=(40, 50, 60))

        def to_image(self):
            return self._img

    class _BadPtsCtx:
        def __init__(self, pts_seq: list[int | None]) -> None:
            self._pts_seq = list(pts_seq)

        def decode(self, pkt):
            if pkt is None or not self._pts_seq:
                return []
            return [_FakeFrame(self._pts_seq.pop(0))]

    msgs = load_messages()
    idr_au, _ = split_message(msgs[1])

    # 1. Direct _PyAvDecoder.feed_frames: pts=None and unrecognized pts MUST yield meta=None, never current AU meta.
    dec = snap_mod._PyAvDecoder()
    dec._ctx = _BadPtsCtx([None, 999999])
    out_none = dec.feed_frames(idr_au, meta=(5555, 1000, 100.0))
    assert len(out_none) == 1 and out_none[0][1] is None
    out_bad = dec.feed_frames(idr_au, meta=(6666, 2000, 200.0))
    assert len(out_bad) == 1 and out_bad[0][1] is None

    # 2. decode_snapshot preserves unknown provenance (device_ts_ms=None, capture_time_source="unknown").
    orig_init = snap_mod._PyAvDecoder.__init__

    def _patched_init(self) -> None:
        orig_init(self)
        self._ctx = _BadPtsCtx([None])

    monkeypatch.setattr(snap_mod._PyAvDecoder, "__init__", _patched_init)
    snap = snap_mod.decode_snapshot([(idr_au, 7777)], backend="pyav")
    assert snap.device_ts_ms is None
    assert snap.capture_time_source == "unknown"

    # 3. VideoGrabber._run preserves unknown provenance and snapshot() reports it.
    now_mono = [300.0]
    monkeypatch.setattr(snap_mod.time, "monotonic", lambda: now_mono[0])

    class _FakeWs:
        def __init__(self, grabber: VideoGrabber) -> None:
            self._grabber = grabber
            self._sent = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def recv(self, timeout: float = 0.5):
            if not self._sent:
                self._sent = True
                return idr_au + (8888).to_bytes(8, "little")
            self._grabber._stop.set()
            raise TimeoutError()

    grabber = VideoGrabber("ws://127.0.0.1:9/", backend="pyav")
    monkeypatch.setattr(snap_mod._ws, "connect", lambda *a, **kw: _FakeWs(grabber))
    grabber._run()
    assert grabber._latest is not None
    assert grabber._latest[1] is None
    snap_g = grabber.snapshot(max_age_ms=500)
    assert snap_g.device_ts_ms is None
    assert snap_g.capture_time_source == "unknown"
