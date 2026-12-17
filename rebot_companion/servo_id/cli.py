"""``rebot-servo-id``: host-side servo identification CLI (excite, record, fit, propose ``jog_lag``)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from rebot._auth import pin_from_env
from rebot.errors import RebotError

from .runner import run_servo_id
from .types import DEFAULT_REPEATS, DEFAULT_SETTLE_S, PreflightError, ServoIdConfig, ServoIdReport


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def format_report(report: ServoIdReport) -> str:
    """Format a concise human-readable summary table and jog_lag proposal diff."""
    hdr = "COMPLETE" if report.complete else f"ABORTED ({report.abort_code or 'UNKNOWN'})"
    if report.diagnostic_only:
        hdr += " [diagnostic-only]"
    lines = [
        f"Servo ID: {hdr} | profile={report.profile_id or '-'} | "
        f"follower={report.follower or '-'} | timing={report.timing_evidence}"
    ]
    if report.abort_reason:
        lines.append(f"Abort reason: {report.abort_reason}")
    lines.extend(f"Warning: {w}" for w in report.warnings)
    if report.joints:
        lines.append("\nJoint           Status      tau_s   delay_ms ± unc_ms  dead_band  ho_rms  Timing  Codes")
        for j in report.joints:
            has_d = j.delay_s is not None and j.delay_uncertainty_s is not None
            d_s = f"{j.delay_s * 1000:.1f} ± {j.delay_uncertainty_s * 1000:.1f}" if has_d else "-"  # type: ignore[operator]
            t_s = "-" if j.tau_s is None else f"{j.tau_s:.4f}"
            b_s = "-" if j.dead_band_rad is None else f"{j.dead_band_rad:.4f}"
            r_s = "-" if j.held_out_rms_rad is None else f"{j.held_out_rms_rad:.4f}"
            row = f"{j.joint_name}({j.joint_index + 1})".ljust(16)
            codes = ",".join(j.quality_codes) or "-"
            lines.append(f"{row}{j.status:<12}{t_s:<8}{d_s:<19}{b_s:<11}{r_s:<8}{j.timing_evidence:<8}{codes}")
    if report.proposal is not None:
        p = report.proposal
        lines.append(f"\nProposed jog_lag (baseline={p.baseline_source}, timing={p.timing_evidence}):")
        if p.cmd_time_source != "cmd_submit_t":
            lines.append("  note: cmd_submit_t absent; command time fell back to post-submit timestamp")
        ba, aa = p.existing_jog_lag.get("feedback_age_s"), p.jog_lag.get("feedback_age_s")
        lines.append(f"  feedback_age_s: {ba:.4f} -> {aa:.4f} s")
        bc, ac = p.existing_derived_caps.get("max_velocity") or [], p.derived_caps.get("max_velocity") or []
        if bc and ac:
            parts = [
                f"J{i + 1}:{'uncapped' if b is None else f'{b:.3f}'}->{'uncapped' if a is None else f'{a:.3f}'}"
                for i, (b, a) in enumerate(zip(bc, ac))
            ]
            lines.append("  max_velocity: " + ", ".join(parts))
    elif report.lag_validation_error:
        lines.append(f"\nProposal refused: {report.lag_validation_error}")
    if report.complete:
        lines.append(f"\narm left holding at {report.start_pose or 'start'}; park it from the cockpit")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rebot-servo-id", description="Host-side servo ID and jog_lag proposal CLI.")
    specs: tuple[tuple[tuple[str, ...], dict], ...] = (
        (("--host",), {"default": os.environ.get("REBOT_HOST") or "127.0.0.1"}),
        (("--port",), {"type": int}),
        (("--axes",), {}),
        (("--amplitude",), {"type": float}),
        (("--repeats",), {"type": int, "default": DEFAULT_REPEATS}),
        (("--speed-scale",), {"type": float}),
        (("--settle-s",), {"type": float, "default": DEFAULT_SETTLE_S}),
        (("--pose",), {"choices": ("rest", "inspect")}),
        (("--profile",), {}),
        (("--dataset",), {}),
        (("-o", "--out"), {}),
        (("--json",), {"action": "store_true"}),
        (("--i-am-at-the-arm",), {"action": "store_true"}),
        (("--operator-pin",), {}),
        (("--operator-token",), {}),
        (("--allow-insecure-auth",), {"action": "store_true", "default": None}),
    )
    for flags, kw in specs:
        ap.add_argument(*flags, **kw)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = ServoIdConfig(
        host=args.host,
        port=args.port,
        axes=[p.strip() for p in args.axes.split(",") if p.strip()] if args.axes is not None else None,
        amplitude_rad=args.amplitude,
        repeats=args.repeats,
        speed_scale=args.speed_scale,
        settle_s=args.settle_s,
        pose=args.pose,
        i_am_at_the_arm=bool(args.i_am_at_the_arm),
        profile_path=args.profile,
        dataset=args.dataset,
        output_path=args.out,
        operator_pin=args.operator_pin if args.operator_pin is not None else pin_from_env(),
        operator_token=args.operator_token,
        allow_insecure_auth=args.allow_insecure_auth,
    )
    try:
        report = run_servo_id(
            cfg,
            progress_cb=None if args.json else (lambda m: print(m, file=sys.stderr)),
            warn_cb=lambda m: print(f"rebot-servo-id: warning: {m}", file=sys.stderr),
        )
    except (PreflightError, RebotError, Exception) as exc:
        tag = f"preflight refused [{exc.code}]" if isinstance(exc, PreflightError) else "error"
        msg = exc.message if isinstance(exc, PreflightError) else exc
        print(f"rebot-servo-id: {tag}: {msg}", file=sys.stderr)
        return 2
    if args.out and report.complete:
        _atomic_write_json(Path(args.out), report.to_dict())
    print(json.dumps(report.to_dict(), indent=2) if args.json else format_report(report))
    if args.json and report.complete:
        print(f"arm left holding at {report.start_pose or 'start'}; park it from the cockpit", file=sys.stderr)
    return 2 if not report.complete else (0 if (report.proposal is not None or report.diagnostic_only) else 1)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
