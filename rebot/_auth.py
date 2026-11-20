"""Operator unlock for armd (``/api/v1/auth/*``, rebot-armd >= 1.4.1-rc10).

armd started with an operator PIN refuses operator-only calls (detection trigger, grasp measure,
pose / sequence saves, calibration, clearing a latched E-stop, ...) with HTTP 403 or a WS
``command_reject``, both with code ``OPERATOR_REQUIRED``. ``POST /api/v1/auth/unlock {"pin"}``
returns ``{"token", "expires_in_s"}``; REST calls carry ``Authorization: Bearer <token>`` and an open
WebSocket adopts it with ``{"type": "auth", "token"}`` (reply ``auth_ack``).

:class:`OperatorAuth` keeps the token in memory only (never logged, never in ``repr``). With a PIN it
unlocks again once when the token expired or armd answers ``OPERATOR_REQUIRED``; without one it raises
:class:`~rebot.errors.OperatorRequired`.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Dict, Optional

from . import _http
from .errors import ArmCommandRejected, OperatorRequired, UnsupportedError

PIN_ENV = "REBOT_OPERATOR_PIN"
OPERATOR_REQUIRED = "OPERATOR_REQUIRED"
_EXPIRY_MARGIN_S = 5.0  # unlock again this long before armd's expiry

HOW_TO_UNLOCK = (
    "Set REBOT_OPERATOR_PIN to the operator PIN (reCamera console, rebot-teleop settings, group "
    "Operator Access) or call arm.unlock(pin); do not write the PIN into the script."
)


def pin_from_env() -> Optional[str]:
    pin = os.environ.get(PIN_ENV, "").strip()
    return pin or None


def is_operator_required(status: int, body: Any) -> bool:
    """True for armd's ``operator_required`` refusal (REST 403 body or WS ``command_reject``)."""
    if not isinstance(body, dict):
        return False
    code = str(body.get("code") or "").upper()
    error = str(body.get("error") or "").lower()
    return status == 403 and (code == OPERATOR_REQUIRED or error == "operator_required")


def _body(res: _http.HttpResponse) -> Any:
    try:
        return res.json()
    except ValueError:
        return None


class OperatorAuth:
    """Operator session for one armd, shared by :class:`~rebot.client.ArmdClient`, its WS sessions
    and :class:`~rebot.detection.DetectionClient`."""

    def __init__(
        self,
        base_url: str,
        pin: Optional[str] = None,
        transport: Optional[_http.Transport] = None,
        timeout: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._pin = str(pin) if pin else None
        self._transport = transport
        self.timeout = timeout
        self._lock = threading.RLock()
        self._token: Optional[str] = None
        self._expires_at: Optional[float] = None  # time.monotonic()
        self._unlocked = False  # True after a successful unlock (also when armd does not enforce auth)

    def __repr__(self) -> str:
        return f"OperatorAuth({self.base_url!r}, pin={'set' if self._pin else 'unset'}, unlocked={self._unlocked})"

    # ---- state ---------------------------------------------------------------

    @property
    def has_pin(self) -> bool:
        return self._pin is not None

    @property
    def expired(self) -> bool:
        """A token is held but its lifetime (minus a margin) has passed."""
        exp = self._expires_at
        return self._token is not None and exp is not None and time.monotonic() >= exp

    @property
    def token(self) -> Optional[str]:
        """The current token, or None (never unlocked, locked, armd without auth, or expired)."""
        with self._lock:
            return None if self.expired else self._token

    def headers(self) -> Dict[str, str]:
        """``{"Authorization": "Bearer <token>"}`` while a token is held, else ``{}``."""
        tok = self.token
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    def _set(self, token: Optional[str], expires_in_s: Any, unlocked: bool) -> None:
        with self._lock:
            self._token = token or None
            exp = None
            if self._token and isinstance(expires_in_s, (int, float)) and expires_in_s > 0:
                exp = time.monotonic() + max(float(expires_in_s) - _EXPIRY_MARGIN_S, 1.0)
            self._expires_at = exp
            self._unlocked = unlocked

    # ---- REST ----------------------------------------------------------------

    def _raw(self, method: str, path: str, json: Any = None, headers: Optional[Dict[str, str]] = None):
        return _http.request(
            method,
            f"{self.base_url}{path}",
            json=json,
            timeout=self.timeout,
            transport=self._transport,
            headers=headers,
        )

    def unlock(self, pin: Optional[str] = None) -> dict:
        """``POST /api/v1/auth/unlock``. ``pin`` defaults to the configured one (and replaces it when given).

        Returns ``{"role", "expires_in_s", "auth_enforced"}`` (never the token). A wrong PIN raises
        :class:`~rebot.errors.ArmCommandRejected` with code ``INVALID_PIN`` (``RATE_LIMITED`` after
        repeated failures); an armd without operator auth raises :class:`~rebot.errors.UnsupportedError`.
        """
        with self._lock:
            if pin is not None:
                self._pin = str(pin) or None
            if self._pin is None:
                raise OperatorRequired("unlock needs a PIN. " + HOW_TO_UNLOCK)
            res = self._raw("POST", "/api/v1/auth/unlock", json={"pin": self._pin})
            if res.status == 404:
                raise UnsupportedError(
                    "this armd has no /api/v1/auth/unlock (operator PIN needs rebot-armd >= 1.4.1); "
                    "it does not enforce operator unlock"
                )
            data = _body(res)
            if not res.ok:
                data = data if isinstance(data, dict) else {}
                code = data.get("code") or data.get("error") or f"HTTP_{res.status}"
                raise ArmCommandRejected(
                    {
                        "code": code,
                        "status": res.status,
                        "message": data.get("message") or f"operator unlock failed (HTTP {res.status})",
                        **({"retry_after_s": data["retry_after_s"]} if "retry_after_s" in data else {}),
                    }
                )
            data = data if isinstance(data, dict) else {}
            token = data.get("token") if isinstance(data.get("token"), str) else None
            self._set(token, data.get("expires_in_s"), unlocked=True)
            return {
                "role": data.get("role", "operator"),
                "expires_in_s": data.get("expires_in_s"),
                "auth_enforced": token is not None,
            }

    def lock(self) -> dict:
        """``POST /api/v1/auth/lock``: revoke the token on armd and forget it here."""
        with self._lock:
            hdrs = self.headers()
            self._set(None, None, unlocked=False)
        if not hdrs:
            return {"role": "program"}
        res = self._raw("POST", "/api/v1/auth/lock", headers=hdrs)
        data = _body(res)
        return dict(data) if res.ok and isinstance(data, dict) else {"role": "program"}

    def status(self) -> dict:
        """``GET /api/v1/auth/status`` with the current token: ``{"auth_enforced", "role", "expires_in_s"}``.
        An armd without operator auth answers ``{"auth_enforced": False, "role": "operator", ...}``."""
        res = self._raw("GET", "/api/v1/auth/status", headers=self.headers())
        if res.status == 404:
            return {"auth_enforced": False, "role": "operator", "expires_in_s": None, "supported": False}
        res.raise_for_status()
        data = _body(res)
        return dict(data) if isinstance(data, dict) else {}

    def ensure_fresh(self) -> None:
        """Unlock again with the known PIN when the held token has expired."""
        with self._lock:
            if self._pin is not None and self.expired:
                self.unlock()

    def call(self, send: Callable[[Dict[str, str]], _http.HttpResponse], action: str) -> _http.HttpResponse:
        """Run ``send(headers)``; on ``OPERATOR_REQUIRED`` unlock once (with a PIN) and resend, else raise
        :class:`~rebot.errors.OperatorRequired` naming ``action``."""
        self.ensure_fresh()
        res = send(self.headers())
        if not (res.status == 403 and is_operator_required(403, _body(res))):
            return res
        if self._pin is None:
            raise self.required(action, _body(res))
        self.unlock()
        res = send(self.headers())
        if res.status == 403 and is_operator_required(403, _body(res)):
            raise self.required(action, _body(res), after_unlock=True)
        return res

    def required(self, action: str, body: Any = None, after_unlock: bool = False) -> OperatorRequired:
        detail = body.get("message") if isinstance(body, dict) else None
        if after_unlock:
            msg = f"{action}: armd still answers OPERATOR_REQUIRED after a successful unlock"
        else:
            msg = f"{action} needs operator unlock"
            if self._token:
                msg += " (the operator session expired or was locked)"
            msg += ". " + HOW_TO_UNLOCK
        if detail:
            msg += f" [armd: {detail}]"
        return OperatorRequired(msg)


__all__ = ["OperatorAuth", "PIN_ENV", "OPERATOR_REQUIRED", "HOW_TO_UNLOCK", "pin_from_env", "is_operator_required"]
