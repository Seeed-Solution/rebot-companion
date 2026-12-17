"""Motion and action timeout helpers derived from requested duration and armd ACK."""

import math
from typing import Any, Mapping, Optional


def ack_expected_duration(ack: Optional[Mapping[str, Any]]) -> Optional[float]:
    """Return finite positive ``expected_duration_s`` from a command ACK, or ``None``."""
    if not isinstance(ack, Mapping):
        return None
    raw = ack.get("expected_duration_s")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def motion_timeout_for(
    duration: Optional[float],
    timeout: Optional[float],
    ack: Optional[Mapping[str, Any]] = None,
) -> float:
    """Compute motion wait timeout from ``max(duration, ack['expected_duration_s'])``."""
    if timeout is not None:
        return timeout
    expected = ack_expected_duration(ack)
    if duration is None:
        effective = expected
    elif expected is None:
        effective = float(duration)
    else:
        effective = max(float(duration), expected)
    return 30.0 if effective is None else 2.0 * float(effective) + 5.0


def action_timeout_for(
    ack: Optional[Mapping[str, Any]],
    timeout: Optional[float],
    timeout_cap: Optional[float],
    default_max: float,
) -> float:
    """Compute action wait timeout from ``ack['expected_duration_s']`` and optional cap."""
    if timeout is not None:
        return timeout
    expected = ack_expected_duration(ack)
    if expected is None:
        return default_max
    cap = math.inf if timeout_cap is None else timeout_cap
    return min(2.0 * expected + 5.0, cap)
