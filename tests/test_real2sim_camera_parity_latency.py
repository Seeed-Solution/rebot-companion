"""Tests for host-side optical-onset to decoded-frame-ready latency probe."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rebot_companion.real2sim import (
    CameraParityError,
    LatencyProbeError,
    LatencySample,
    analyze_latency_pairs,
    load_and_analyze_latency_pairs,
    pair_onset_and_ready_edges,
    run_camera_parity,
)
from rebot_companion.real2sim.cli import main as real2sim_main
from tests.test_real2sim_camera_parity import _build_synthetic_scene_and_bundle


def test_latency_stats_on_synthetic_pairs_with_delayed_frames():
    # 10 synthetic pairs spaced by 1.0 s: 9 nominal (~40-48 ms) + 1 delayed frame (180 ms)
    latencies_ms = [40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 180.0]
    pairs = [(float(i + 1), float(i + 1) + lat / 1000.0) for i, lat in enumerate(latencies_ms)]

    rep = analyze_latency_pairs(pairs)
    assert rep.count == 10
    assert rep.total_onsets == 10
    assert rep.drops == 0
    assert rep.missing_edges == 0
    assert rep.repeats == 0
    assert rep.p50_ms == pytest.approx(float(np.percentile(latencies_ms, 50)), abs=1e-3)
    assert rep.p95_ms == pytest.approx(float(np.percentile(latencies_ms, 95)), abs=1e-3)
    assert rep.max_ms == pytest.approx(180.0, abs=1e-3)
    assert rep.min_ms == pytest.approx(40.0, abs=1e-3)
    assert rep.mean_ms == pytest.approx(float(np.mean(latencies_ms)), abs=1e-3)


def test_latency_missing_edges_drops_repeats_and_auxiliary_metrics():
    samples = [
        LatencySample(
            onset_s=1.0,
            frame_ready_s=1.040,
            frame_seq=10,
            receive_s=1.032,
            eval_s=1.052,
            preprocess_ms=2.5,
            uncertainty_ms=1.0,
        ),
        LatencySample(onset_s=2.0, frame_ready_s=None, dropped=True),  # missing edge
        LatencySample(
            onset_s=3.0,
            frame_ready_s=3.050,
            frame_seq=30,
            receive_s=3.040,
            eval_s=3.065,
            preprocess_ms=3.0,
            uncertainty_ms=1.5,
            repeat_count=1,
        ),
        LatencySample(
            onset_s=4.0,
            frame_ready_s=4.060,
            frame_seq=40,
            receive_s=4.048,
            eval_s=4.078,
            preprocess_ms=3.5,
            uncertainty_ms=2.0,
            dropped_frames=2,
        ),
    ]
    rep = analyze_latency_pairs(samples, max_latency_s=0.5)
    assert rep.count == 3
    assert rep.total_onsets == 4
    assert rep.missing_edges == 1
    assert rep.drops == 3  # 1 missing edge + 2 dropped_frames
    assert rep.repeats == 1
    assert rep.p50_ms == pytest.approx(50.0, abs=1e-3)
    assert rep.max_ms == pytest.approx(60.0, abs=1e-3)
    assert rep.receive_to_ready_ms is not None
    assert rep.receive_to_ready_ms["p50_ms"] == pytest.approx(10.0, abs=1e-3)
    assert rep.receive_to_ready_ms["max_ms"] == pytest.approx(12.0, abs=1e-3)
    assert rep.receive_age_ms is not None
    assert rep.receive_age_ms["p50_ms"] == pytest.approx(25.0, abs=1e-3)
    assert rep.receive_age_ms["max_ms"] == pytest.approx(30.0, abs=1e-3)
    assert rep.preprocess_ms is not None
    assert rep.preprocess_ms["p50_ms"] == pytest.approx(3.0, abs=1e-3)
    assert rep.uncertainty_ms is not None
    assert rep.uncertainty_ms["max_ms"] == pytest.approx(2.0, abs=1e-3)


def test_pair_onset_and_ready_edges_missing_and_repeated_seq():
    onsets = [1.0, 2.0, 3.0, 4.0]
    # Onset 2.0 has a missing edge; onset 3.0 has two decoded frames with identical frame_seq (camera repeat)
    events = [
        {"frame_ready_s": 1.045, "frame_seq": 100},
        {"frame_ready_s": 3.055, "frame_seq": 160},
        {"frame_ready_s": 3.088, "frame_seq": 160},
        {"frame_ready_s": 4.120, "frame_seq": 190},
    ]
    paired = pair_onset_and_ready_edges(onsets, events, max_latency_s=0.5)
    rep = analyze_latency_pairs(paired, max_latency_s=0.5)
    assert rep.count == 3
    assert rep.missing_edges == 1
    assert rep.drops == 1
    assert rep.repeats == 1
    assert rep.p50_ms == pytest.approx(55.0, abs=1e-3)
    assert rep.max_ms == pytest.approx(120.0, abs=1e-3)


def test_latency_rejects_ambiguous_pairing_and_invalid_timings():
    # 1. Overlapping interval: ready[0] >= onset[1]
    with pytest.raises(LatencyProbeError, match="ambiguous pairing"):
        analyze_latency_pairs([(1.0, 1.15), (1.10, 1.20)])

    # 2. Missing edge followed by closely spaced onset where delayed frame could belong to either
    with pytest.raises(LatencyProbeError, match="ambiguous pairing"):
        analyze_latency_pairs([(1.0, None), (1.10, 1.15)], max_latency_s=0.5)

    # 3. Multiple distinct decoded edges within one onset window
    with pytest.raises(LatencyProbeError, match="ambiguous pairing"):
        pair_onset_and_ready_edges([1.0, 2.0], [1.04, 1.08, 2.05], max_latency_s=0.5)

    # 4. Raw edge stream: missing edge + ambiguous delayed edge after closely spaced next onset
    with pytest.raises(LatencyProbeError, match="ambiguous pairing"):
        pair_onset_and_ready_edges([1.0, 1.10], [1.15], max_latency_s=0.5)

    # 5. Negative latency (causality violation)
    with pytest.raises(LatencyProbeError, match="causality violation"):
        analyze_latency_pairs([(1.0, 0.99)])

    # 6. Unbounded timing error (> max_latency_s)
    with pytest.raises(LatencyProbeError, match="unbounded timing error"):
        analyze_latency_pairs([(1.0, 1.8)], max_latency_s=0.5)

    # 7. Unbounded uncertainty
    with pytest.raises(LatencyProbeError, match="unbounded timing error"):
        analyze_latency_pairs([LatencySample(onset_s=1.0, frame_ready_s=1.04, uncertainty_ms=100.0)])

    # 8. All edges missing -> no valid pairs
    with pytest.raises(LatencyProbeError, match="no valid latency pairs"):
        analyze_latency_pairs([(1.0, None), (2.0, None)])

    # 9. Non-monotonic onsets
    with pytest.raises(LatencyProbeError, match="ambiguous pairing"):
        analyze_latency_pairs([(2.0, 2.04), (1.0, 1.04)])

    # 10. Sequence reuse across distinct optical onsets is rejected
    with pytest.raises(LatencyProbeError, match="reused across distinct"):
        analyze_latency_pairs(
            [
                LatencySample(onset_s=1.0, frame_ready_s=1.04, frame_seq=10),
                LatencySample(onset_s=2.0, frame_ready_s=2.05, frame_seq=10),
            ]
        )

    # 11. Declared uncertainty causes overlap with next onset, ceiling breach, or causality ambiguity
    with pytest.raises(LatencyProbeError, match="ambiguous pairing"):
        analyze_latency_pairs(
            [
                LatencySample(onset_s=1.00, frame_ready_s=1.09, uncertainty_ms=20.0),
                LatencySample(onset_s=1.10, frame_ready_s=1.14, uncertainty_ms=5.0),
            ]
        )
    with pytest.raises(LatencyProbeError, match="unbounded timing error"):
        analyze_latency_pairs([LatencySample(onset_s=1.0, frame_ready_s=1.49, uncertainty_ms=20.0)], max_latency_s=0.5)
    with pytest.raises(LatencyProbeError, match="causality violation"):
        analyze_latency_pairs([LatencySample(onset_s=1.0, frame_ready_s=1.01, uncertainty_ms=20.0)])

    # 12. Conflicting alias fields and malformed raw edge metadata rejected
    with pytest.raises(LatencyProbeError, match="conflicting keys"):
        analyze_latency_pairs([{"onset_s": 1.0, "frame_ready_s": 1.04, "ready_s": 1.05}])
    with pytest.raises(LatencyProbeError, match="dropped=True"):
        pair_onset_and_ready_edges([1.0], [{"frame_ready_s": 1.04, "dropped": True}])
    with pytest.raises(LatencyProbeError, match="integer"):
        pair_onset_and_ready_edges([1.0], [{"frame_ready_s": 1.04, "repeat_count": 1.9}])

    # 13. Huge max_latency_s overflow when converted to ms rejected
    with pytest.raises(LatencyProbeError, match="overflowed"):
        analyze_latency_pairs([(1.0, 1.04)], max_latency_s=1e308)

    # 14. Public pair_onset_and_ready_edges rejects seq reuse, uncertainty overlap, bad repeat event, and onset_s
    with pytest.raises(LatencyProbeError, match="reused across distinct"):
        pair_onset_and_ready_edges(
            [1.0, 2.0],
            [{"frame_ready_s": 1.1, "frame_seq": 7}, {"frame_ready_s": 2.1, "frame_seq": 7}],
        )
    with pytest.raises(LatencyProbeError, match="ambiguous pairing"):
        pair_onset_and_ready_edges(
            [1.0, 1.51],
            [{"frame_ready_s": 1.53, "uncertainty_ms": 40.0}],
            max_latency_s=0.5,
        )
    with pytest.raises(LatencyProbeError, match="unbounded timing error"):
        pair_onset_and_ready_edges(
            [1.0],
            [
                {"frame_ready_s": 1.05, "frame_seq": 5, "uncertainty_ms": 5.0},
                {"frame_ready_s": 1.08, "frame_seq": 5, "uncertainty_ms": 150.0},
            ],
        )
    with pytest.raises(LatencyProbeError, match="must not specify onset_s"):
        pair_onset_and_ready_edges([1.0], [{"onset_s": 0.9, "frame_ready_s": 1.05}])

    # 15. Dropped row with contradictory frame metadata is rejected
    with pytest.raises(LatencyProbeError, match="contradictory frame fields"):
        analyze_latency_pairs([{"onset_s": 1.0, "frame_ready_s": None, "dropped": True, "receive_s": -500.0}])

    # 16. Exact boundary latency (1.0 -> 1.1 with max_latency_s=0.1) is consistent across pairing and analysis
    paired_exact = pair_onset_and_ready_edges([1.0], [1.1], max_latency_s=0.1)
    rep_exact = analyze_latency_pairs(paired_exact, max_latency_s=0.1)
    assert rep_exact.count == 1
    assert rep_exact.max_ms == pytest.approx(100.0, abs=1e-3)


def test_camera_parity_cli_with_latency_pairs_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    pack_dir, bundle_path, lm_path, _markers = _build_synthetic_scene_and_bundle(tmp_path)
    pairs_file = tmp_path / "latency_pairs.json"
    pairs_file.write_text(
        json.dumps(
            {
                "max_latency_s": 0.5,
                "pairs": [
                    {"onset_s": 10.0, "frame_ready_s": 10.042, "frame_seq": 1, "receive_s": 10.036},
                    {"onset_s": 11.0, "frame_ready_s": None, "dropped": True},
                    {"onset_s": 12.0, "frame_ready_s": 12.058, "frame_seq": 61, "receive_s": 12.050},
                    {"onset_s": 13.0, "frame_ready_s": 13.046, "frame_seq": 91, "receive_s": 13.040},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_lat"
    rc = real2sim_main(
        [
            "camera-parity",
            str(pack_dir),
            "--compare-bundle",
            str(bundle_path),
            "--output",
            str(out_dir),
            "--landmarks",
            str(lm_path),
            "--latency-pairs",
            str(pairs_file),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == 1
    lat = payload["latency"]
    assert lat is not None
    assert lat["count"] == 3
    assert lat["drops"] == 1
    assert lat["missing_edges"] == 1
    assert lat["repeats"] == 0
    assert lat["p50_ms"] == pytest.approx(46.0, abs=1e-3)
    assert lat["max_ms"] == pytest.approx(58.0, abs=1e-3)
    assert lat["receive_to_ready_ms"]["p50_ms"] == pytest.approx(6.0, abs=1e-3)
    assert lat["receive_age_ms"] is None  # eval_s not supplied in fixture

    # Ambiguous latency pairs file fails closed before writing output report
    bad_pairs = tmp_path / "bad_pairs.json"
    bad_pairs.write_text(json.dumps([[1.0, 1.2], [1.1, 1.3]]), encoding="utf-8")
    bad_out = tmp_path / "out_bad_lat"
    with pytest.raises(CameraParityError, match="ambiguous pairing"):
        run_camera_parity(
            pack_dir,
            bundle_path,
            bad_out,
            landmarks=lm_path,
            latency_pairs=bad_pairs,
            allowed_roots=[tmp_path],
        )
    assert not (bad_out / "camera_parity_report.json").exists()

    # Direct file loader with raw edge lists
    edges_file = tmp_path / "edges.json"
    edges_file.write_text(
        json.dumps({"onsets_s": [1.0, 2.0, 3.0], "decoded_ready_s": [1.04, 3.05]}),
        encoding="utf-8",
    )
    rep_edges = load_and_analyze_latency_pairs(edges_file)
    assert rep_edges.count == 2
    assert rep_edges.drops == 1

    # Conflicting payload forms (both pairs and onsets_s) rejected
    conflict_file = tmp_path / "conflict.json"
    conflict_file.write_text(
        json.dumps({"pairs": [[1.0, 1.04]], "onsets_s": [1.0], "decoded_ready_s": [1.04]}),
        encoding="utf-8",
    )
    with pytest.raises(LatencyProbeError, match="cannot specify both"):
        load_and_analyze_latency_pairs(conflict_file)

    # Truncated JSON raises LatencyProbeError (and CameraParityError via run_camera_parity)
    broken_file = tmp_path / "broken.json"
    broken_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(LatencyProbeError, match="failed to read latency pairs"):
        load_and_analyze_latency_pairs(broken_file)
    with pytest.raises(CameraParityError, match="invalid latency pairs"):
        run_camera_parity(
            pack_dir,
            bundle_path,
            tmp_path / "out_broken_lat",
            landmarks=lm_path,
            latency_pairs=broken_file,
            allowed_roots=[tmp_path],
        )
