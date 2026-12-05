"""Operator unlock for armd (``/api/v1/auth/*``, rebot-armd >= 1.4.1-rc10).

armd started with an operator PIN refuses operator-only calls (detection trigger, grasp measure,
pose / sequence saves, calibration, clearing a latched E-stop, ...) with HTTP 403 or a WS
``command_reject``, both with code ``OPERATOR_REQUIRED``. ``POST /api/v1/auth/unlock {"pin"}``
returns ``{"token", "expires_in_s"}``; REST calls carry ``Authorization: Bearer <token>`` and an open
WebSocket adopts it with ``{"type": "auth", "token"}`` (reply ``auth_ack``) or on the upgrade request.

:class:`OperatorAuth` is the one token store of an :class:`~rebot.client.ArmdClient`, its WS sessions
and :class:`~rebot.detection.DetectionClient`. The token comes from ``operator_token`` /
``$REBOT_OPERATOR_TOKEN`` or from an unlock; it is kept in memory only (never logged, never in
``repr``). With a PIN (``operator_pin`` / ``$REBOT_OPERATOR_PIN``) it unlocks lazily once when the token
expired or armd answers ``OPERATOR_REQUIRED``; without one it raises
:class:`~rebot.errors.OperatorRequired`.

Credentials are not sent over plaintext ``http://`` / ``ws://`` to a non-loopback host unless
``allow_insecure`` (``allow_insecure_operator_auth=True`` / ``$REBOT_ALLOW_INSECURE_OPERATOR_AUTH=1``):
error code ``INSECURE_TRANSPORT``.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlsplit

from . import _http
from .errors import ArmCommandRejected, OperatorRequired, RebotError, UnsupportedError

PIN_ENV = "REBOT_OPERATOR_PIN"
TOKEN_ENV = "REBOT_OPERATOR_TOKEN"
INSECURE_ENV = "REBOT_ALLOW_INSECURE_OPERATOR_AUTH"
OPERATOR_REQUIRED = "OPERATOR_REQUIRED"
_EXPIRY_MARGIN_S = 5.0  # unlock again this long before armd's expiry

HOW_TO_UNLOCK = (
    "Set REBOT_OPERATOR_PIN to the operator PIN (reCamera console, rebot-teleop settings, group "
    "Operator Access) or REBOT_OPERATOR_TOKEN to an operator token, or call unlock_operator(pin); "
    "do not write the PIN into the script."
)


def pin_from_env() -> Optional[str]:
    pin = os.environ.get(PIN_ENV, "").strip()
    return pin or None


def insecure_from_env() -> bool:
    return os.environ.get(INSECURE_ENV, "").strip().lower() in ("1", "true", "yes")


def is_loopback_url(url: str) -> bool:
    """Return True when ``url`` targets a loopback host (localhost, 127.0.0.1, ::1, [::1])."""
    if not isinstance(url, str) or not url.strip():
        return False
    raw = url.strip()
    parsed = urlsplit(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower()
    return host in ("localhost", "127.0.0.1", "::1", "[::1]")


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


def auth_reply(res: _http.HttpResponse, path: str) -> dict:
    """Decode an ``/api/v1/auth/*`` reply: the JSON object, or raise.

    4xx/5xx: :class:`ArmCommandRejected` with armd's ``code`` (``INVALID_PIN`` for a bare 403, else
    ``AUTH_ERROR``); 404/405/501 without a code: :class:`UnsupportedError`.
    """
    if res.status_code >= 400:
        msg = res.text[:200].strip() or f"HTTP {res.status_code}"
        body = _body(res)
        body = body if isinstance(body, dict) else {}
        if body:
            msg = str(body.get("message") or body.get("error") or msg)
        raw_code = body.get("code") or body.get("error")
        explicit_code = raw_code.strip() if isinstance(raw_code, str) and raw_code.strip() else None
        if res.status_code in (404, 405, 501) and not explicit_code:
            raise UnsupportedError(f"armd does not support {path} (HTTP {res.status_code}); update rebot-armd")
        code = explicit_code or ("INVALID_PIN" if res.status_code == 403 else "AUTH_ERROR")
        raw = {"code": code, "message": msg, "status": res.status_code}
        if "retry_after_s" in body:
            raw["retry_after_s"] = body["retry_after_s"]
        raise ArmCommandRejected(raw)
    if not (200 <= res.status_code < 300):
        raise ArmCommandRejected(
            {
                "code": "INVALID_RESPONSE",
                "message": f"unexpected HTTP {res.status_code} from {path}",
                "status": res.status_code,
            }
        )
    try:
        data = res.json()
    except ValueError:
        raise ArmCommandRejected(
            {"code": "INVALID_RESPONSE", "message": f"invalid JSON response from {path}", "status": res.status_code}
        ) from None
    if not isinstance(data, dict):
        raise ArmCommandRejected(
            {"code": "INVALID_RESPONSE", "message": f"expected JSON object from {path}", "status": res.status_code}
        )
    return dict(data)


class OperatorAuth:
    """Operator session for one armd, shared by :class:`~rebot.client.ArmdClient`, its WS sessions
    and :class:`~rebot.detection.DetectionClient`."""

    def __init__(
        self,
        base_url: str,
        pin: Optional[str] = None,
        transport: Optional[_http.Transport] = None,
        timeout: float = 5.0,
        token: Optional[str] = None,
        allow_insecure: bool = False,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._pin_configured = str(pin) if pin else None  # operator_pin / $REBOT_OPERATOR_PIN
        self._pin = self._pin_configured  # current: the configured PIN or the last one unlock() succeeded with
        self._transport = transport
        self.timeout = timeout
        self.allow_insecure = bool(allow_insecure)
        self._clock = clock
        self._lock = threading.RLock()
        self._token: Optional[str] = token or None
        self._expires_at: Optional[float] = None  # self._now()
        self._auth_enforced: Optional[bool] = None  # False once armd reported auth_enforced: false

    def _now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    def __repr__(self) -> str:
        return (
            f"OperatorAuth({self.base_url!r}, pin={'set' if self._pin else 'unset'}, "
            f"token={'set' if self._token else 'unset'})"
        )

    # ---- state ---------------------------------------------------------------

    @property
    def has_pin(self) -> bool:
        """A PIN is known for on-demand unlocks."""
        return self._pin is not None

    @property
    def expired(self) -> bool:
        """A token is held but its lifetime (minus a margin) has passed."""
        exp = self._expires_at
        return self._token is not None and exp is not None and self._now() >= exp

    @property
    def token(self) -> Optional[str]:
        """The current token, or None (never unlocked, locked, armd without auth, or expired)."""
        with self._lock:
            return None if self.expired else self._token

    @token.setter
    def token(self, value: Optional[str]) -> None:
        """Adopt a token obtained elsewhere (``operator_token``); its lifetime is unknown here."""
        self._set(value, None)

    def headers(self) -> Dict[str, str]:
        """``{"Authorization": "Bearer <token>"}`` while a token is held, else ``{}``."""
        tok = self.token
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    def _set(self, token: Optional[str], expires_in_s: Any) -> None:
        with self._lock:
            self._token = token or None
            exp = None
            if self._token and isinstance(expires_in_s, (int, float)) and not isinstance(expires_in_s, bool):
                if expires_in_s > 0:
                    exp = self._now() + max(float(expires_in_s) - _EXPIRY_MARGIN_S, 1.0)
            self._expires_at = exp

    def require_secure(self, url: Optional[str] = None) -> None:
        """Raise ``INSECURE_TRANSPORT`` before credentials go over plaintext to a non-loopback host."""
        target = url or self.base_url
        scheme = urlsplit(target).scheme.lower()
        if scheme in ("http", "ws") and not is_loopback_url(target) and not self.allow_insecure:
            raise RebotError(
                f"Refusing to send operator credentials over plaintext non-loopback transport ({target}). "
                "Use https:// / wss://, or pass allow_insecure_operator_auth=True / "
                f"set {INSECURE_ENV}=1.",
                code="INSECURE_TRANSPORT",
            )

    # ---- REST ----------------------------------------------------------------

    def _raw(self, method: str, path: str, json: Any = None, headers: Optional[Dict[str, str]] = None):
        if headers:
            self.require_secure(f"{self.base_url}{path}")
        return _http.request(
            method,
            f"{self.base_url}{path}",
            json=json,
            timeout=self.timeout,
            transport=self._transport,
            headers=headers or None,
        )

    def unlock(self, pin: Optional[str] = None) -> dict:
        """``POST /api/v1/auth/unlock``; keeps the returned token. ``pin`` defaults to the configured one
        (and replaces it once armd accepts it). Returns armd's reply ``{"token", "expires_in_s", ...}``.

        A wrong PIN raises :class:`~rebot.errors.ArmCommandRejected` with code ``INVALID_PIN``
        (``RATE_LIMITED`` after repeated failures); an armd without operator auth raises
        :class:`~rebot.errors.UnsupportedError`; plaintext to a non-loopback host ``INSECURE_TRANSPORT``.
        """
        with self._lock:
            use = (str(pin) or None) if pin is not None else self._pin
            if use is None:
                raise OperatorRequired("unlock needs a PIN. " + HOW_TO_UNLOCK)
            self.require_secure()
            path = "/api/v1/auth/unlock"
            data = auth_reply(self._raw("POST", path, json={"pin": use}), path)
            self._pin = use  # remembered only once armd accepted it
            token = data.get("token")
            if isinstance(token, str) and token:
                self._set(token, data.get("expires_in_s"))
            return data

    def lock(self) -> dict:
        """``POST /api/v1/auth/lock``: revoke the token on armd and forget it here. A PIN given only to
        :meth:`unlock` is forgotten too; a configured PIN (``operator_pin``) keeps unlocking on demand."""
        with self._lock:
            self._pin = self._pin_configured
            hdrs = self.headers()
            path = "/api/v1/auth/lock"
            try:
                return auth_reply(self._raw("POST", path, headers=hdrs), path)
            finally:
                self._set(None, None)

    def status(self) -> dict:
        """``GET /api/v1/auth/status`` with the current token: ``{"auth_enforced", "role", "expires_in_s"}``."""
        path = "/api/v1/auth/status"
        return auth_reply(self._raw("GET", path, headers=self.headers()), path)

    def ensure_fresh(self) -> None:
        """Unlock again with the known PIN when the held token has expired."""
        with self._lock:
            if self.has_pin and self.expired:
                self.unlock()

    def call(
        self,
        send: Callable[[Dict[str, str]], _http.HttpResponse],
        action: str,
        url: Optional[str] = None,
        extra_auth: bool = False,
        body_size: int = 0,
    ) -> _http.HttpResponse:
        """Run ``send(headers)``; on ``OPERATOR_REQUIRED`` unlock once (with a PIN) and resend, else raise
        :class:`~rebot.errors.OperatorRequired` naming ``action``. ``url`` is checked by
        :meth:`require_secure` whenever credentials go out (``extra_auth``: the caller adds its own).

        armd answers an operator-only call without a token with 403 before it reads the body and closes the
        connection, so a client still writing a large body never sees the 403. With a PIN and a body larger
        than :data:`rebot._http.LARGE_BODY_BYTES` (``body_size``), this unlocks before sending when armd
        enforces operator auth. When sending fails with a closed or reset connection
        (:class:`~rebot._http.HttpSendError`: armd did not receive the whole request) and nothing was
        unlocked yet for this call, it unlocks and sends once more."""
        self.ensure_fresh()
        unlocked = False
        if body_size > _http.LARGE_BODY_BYTES and not extra_auth:
            unlocked = self._unlock_before_large_body()
        hdrs = self.headers()
        if hdrs or extra_auth:
            self.require_secure(url)
        try:
            res: Optional[_http.HttpResponse] = send(hdrs)
        except _http.HttpSendError:
            if unlocked or extra_auth or not self.has_pin:
                raise
            res = None  # armd closed the connection before it read the request: unlock and send again
        if res is not None:
            if not (res.status == 403 and is_operator_required(403, _body(res))):
                return res
            if not self.has_pin:
                raise self.required(action, _body(res))
            if unlocked:
                raise self.required(action, _body(res), after_unlock=True)
        self.unlock()
        self.require_secure(url)
        res = send(self.headers())
        if res.status == 403 and is_operator_required(403, _body(res)):
            raise self.required(action, _body(res), after_unlock=True)
        return res

    def _unlock_before_large_body(self) -> bool:
        """Unlock now when a PIN is known, no unexpired token is held and armd enforces operator auth
        (``GET /api/v1/auth/status``). Returns True when it unlocked."""
        with self._lock:
            if not self.has_pin or self.token is not None or self._auth_enforced is False:
                return False
            try:
                enforced = self.status().get("auth_enforced")
            except UnsupportedError:  # armd without /api/v1/auth/*
                enforced = False
            if enforced is False:
                self._auth_enforced = False  # an OPERATOR_REQUIRED later still unlocks on demand
                return False
            self.unlock()
            return True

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
        raw = dict(body) if isinstance(body, dict) else {}
        raw["status"] = 403
        return OperatorRequired(msg, raw)


__all__ = [
    "OperatorAuth",
    "PIN_ENV",
    "TOKEN_ENV",
    "INSECURE_ENV",
    "OPERATOR_REQUIRED",
    "HOW_TO_UNLOCK",
    "auth_reply",
    "insecure_from_env",
    "is_loopback_url",
    "pin_from_env",
    "is_operator_required",
]
