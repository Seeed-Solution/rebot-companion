"""HTTP client for hot-swapping scenes/tools and driving virtual I/O on rebot-sim."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .spec import resolve_builtin_path


class SimClientError(RuntimeError):
    """Raised when rebot-sim HTTP control returns an error or cannot be reached."""

    def __init__(self, message: str, status_code: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code  # armd's error code (e.g. POLICY_IN_USE) when the reply carried one


def _default_base_url() -> str:
    host = os.environ.get("REBOT_SIM_HTTP_HOST", os.environ.get("REBOT_HOST", "127.0.0.1"))
    port = os.environ.get("REBOT_SIM_HTTP_PORT", "8090")
    return f"http://{host}:{port}"


def resolve_pack_argument(kind: str, ref: str | Path | None) -> str | None:
    """Resolve local path or built-in pack id to an absolute path for rebot-sim."""
    if ref is None:
        return None
    raw = str(ref).strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if p.exists():
        return str(p.resolve())
    builtin = resolve_builtin_path(kind, raw)
    if builtin is not None:
        return str(builtin.resolve())
    return raw


class SimSceneClient:
    """Thin client for `rebot-sim` HTTP routes (`/sim/scene`, `/sim/io`, `/sim/state`, `/sim/reset`)."""

    def __init__(self, base_url: str | None = None, timeout_s: float = 10.0):
        self.base_url = (base_url or _default_base_url()).rstrip("/")
        self.timeout_s = float(timeout_s)

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                msg = json.loads(err_body).get("error", err_body)
            except json.JSONDecodeError:
                msg = err_body or exc.reason
            raise SimClientError(f"{method} {path} failed ({exc.code}): {msg}", status_code=exc.code) from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise SimClientError(f"Cannot reach rebot-sim at {url}: {exc}") from exc

    def get_scene(self) -> dict[str, Any]:
        return self._request("GET", "/sim/scene")

    def load_scene(
        self,
        scene: str | Path | None = None,
        *,
        tool: str | Path | None = None,
        seed: int | None = None,
        objects: str | None = None,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if scene is not None:
            payload["scene"] = resolve_pack_argument("scene", scene)
        if tool is not None:
            payload["tool"] = resolve_pack_argument("tool", tool)
        if seed is not None:
            payload["seed"] = int(seed)
        if objects is not None:
            payload["objects"] = objects
        if extra_payload:
            payload.update(extra_payload)
        return self._request("POST", "/sim/scene", payload)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        return self._request("POST", "/sim/reset", {"seed": seed})

    def state(self) -> dict[str, Any]:
        return self._request("GET", "/sim/state")

    def get_io(self) -> dict[str, Any]:
        return self._request("GET", "/sim/io")

    def set_io(self, outputs: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if outputs:
            merged.update(outputs)
        merged.update(kwargs)
        return self._request("POST", "/sim/io", merged)


DEFAULT_ARMD_HTTP_URL = "http://127.0.0.1:8765"


def _collect_pack_raw_bytes(pack_dir: str | Path) -> dict[str, bytes]:
    """Read all eligible files under `pack_dir` once as raw bytes (rejecting escaping symlinks)."""
    root = Path(pack_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Pack directory does not exist: {root}")
    out: dict[str, bytes] = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            try:
                p.resolve().relative_to(root)
            except ValueError:
                raise ValueError(f"Symlink {p} resolves outside pack directory {root}") from None
        if not p.is_file():
            continue
        try:
            p.resolve().relative_to(root)
        except ValueError:
            raise ValueError(f"Symlink {p} resolves outside pack directory {root}") from None
        rel_path = p.relative_to(root)
        if any(part.startswith(".") or part == "__pycache__" for part in rel_path.parts):
            continue
        out[rel_path.as_posix()] = p.read_bytes()
    return out


def _collect_pack_files(pack_dir: str | Path) -> dict[str, str]:
    """Encode all files under `pack_dir` for JSON upload to /api/v1/sandbox/*."""
    import base64

    out: dict[str, str] = {}
    for rel, raw in _collect_pack_raw_bytes(pack_dir).items():
        if Path(rel).suffix.lower() in {".json", ".xml", ".txt", ".md"}:
            try:
                out[rel] = raw.decode("utf-8")
                continue
            except UnicodeDecodeError:
                pass
        out[rel] = "base64:" + base64.b64encode(raw).decode("ascii")
    return out


def _validate_policy_artifact_bytes(
    policy_dir: Path,
    model_rel_posix: str,
    model_bytes: bytes,
    *,
    check_onnx_runtime: bool = True,
    manifest_dict: dict[str, Any] | None = None,
) -> None:
    """Validate a policy model artifact dispatched by file extension."""
    from ..onnx_policy import validate_policy_dir
    from ..rmlp_export import validate_rmlp_against_manifest

    low = model_rel_posix.lower()
    if low.endswith(".rmlp"):
        validate_policy_dir(policy_dir, check_runtime=False)
        raw_manifest = (
            manifest_dict
            if manifest_dict is not None
            else json.loads((policy_dir / "policy.json").read_text(encoding="utf-8"))
        )
        validate_rmlp_against_manifest(model_bytes, raw_manifest)
        return
    if low.endswith(".mlp.json"):
        validate_policy_dir(policy_dir, check_runtime=False)
        try:
            parsed = json.loads(model_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in {model_rel_posix}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{model_rel_posix} must contain a JSON object")
        return
    validate_policy_dir(policy_dir, check_runtime=check_onnx_runtime)


def _verify_release_gate_bytes(
    gate_bytes: bytes,
    policy_json_bytes: bytes,
    model_bytes: bytes,
    model_rel_posix: str,
) -> None:
    """Parse ``rebot-release-gate/v1`` bytes and verify its policy digest matches verbatim."""
    from ..release_gate import ReleaseGate, ReleaseGateError, compute_policy_bundle_digest_bytes

    try:
        gate_data = json.loads(gate_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReleaseGateError(f"Invalid JSON in release gate: {exc}") from exc
    gate = ReleaseGate.from_dict(gate_data)
    actual_digest = compute_policy_bundle_digest_bytes(policy_json_bytes, model_bytes, model_rel_posix)
    if gate.policy_sha256 != actual_digest:
        raise ReleaseGateError(
            f"Release gate policy_sha256 ({gate.policy_sha256}) does not match "
            f"policy bundle digest ({actual_digest})"
        )


class ArmdSandboxClient:
    """HTTP client for `armd` sandbox management (`/api/v1/sandbox/*`).

    Uploads and activation are operator-only on armd with an operator PIN. Requests go through
    :class:`rebot._auth.OperatorAuth` (``Authorization: Bearer``; ``operator_pin`` unlocks on demand), with the
    same ``INSECURE_TRANSPORT`` guard as :class:`rebot.client.ArmdClient`. ``operator_token`` defaults to
    ``$REBOT_OPERATOR_TOKEN``, ``allow_insecure_operator_auth`` to ``$REBOT_ALLOW_INSECURE_OPERATOR_AUTH``;
    ``auth`` shares an existing session.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 15.0,
        operator_token: str | None = None,
        operator_pin: str | None = None,
        allow_insecure_operator_auth: bool | None = None,
        auth: Any = None,
        transport: Any = None,
    ) -> None:
        from rebot._auth import TOKEN_ENV, OperatorAuth, insecure_from_env

        if base_url:
            raw = base_url
        elif os.environ.get("REBOT_ARMD_HTTP"):
            raw = os.environ["REBOT_ARMD_HTTP"]
        elif os.environ.get("REBOT_HOST"):
            raw = f"http://{os.environ['REBOT_HOST']}:8765"
        else:
            raw = DEFAULT_ARMD_HTTP_URL
        if not str(raw).startswith("http"):
            raw = f"http://{raw}"
        self.base_url = str(raw).rstrip("/")
        self.timeout = float(timeout)
        self._transport = transport
        if auth is None:
            if operator_token is None:
                operator_token = os.environ.get(TOKEN_ENV) or None
            if allow_insecure_operator_auth is None:
                allow_insecure_operator_auth = insecure_from_env()
            auth = OperatorAuth(
                self.base_url,
                pin=operator_pin,
                transport=transport,
                timeout=self.timeout,
                token=operator_token,
                allow_insecure=bool(allow_insecure_operator_auth),
            )
        self.auth = auth

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        from rebot import _http

        url = f"{self.base_url}{path}"
        data = None if body is None else _http.encode_json(body)
        try:
            res = self.auth.call(
                lambda headers: _http.request(
                    method, url, json_bytes=data, timeout=self.timeout, transport=self._transport, headers=headers
                ),
                f"{method} {path}",
                url=url,
                body_size=len(data or b""),
            )
        except _http.HttpError as exc:
            raise SimClientError(f"Cannot reach armd at {url}: {exc}") from exc
        if not res.ok:
            detail = res.text
            code = None
            try:
                reply = json.loads(detail)
                msg = reply.get("message") or reply.get("error", detail)
                code = reply.get("code") if isinstance(reply.get("code"), str) else None
            except Exception:
                msg = detail
            if code and code not in str(msg):
                msg = f"{code}: {msg}"
            raise SimClientError(f"{method} {path} returned HTTP {res.status}: {msg}", res.status, code)
        try:
            return res.json() or {}
        except ValueError as exc:
            raise SimClientError(f"{method} {path} returned invalid JSON: {exc}", res.status) from exc

    def catalog(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/sandbox/catalog")

    def upload_scene(self, scene_dir: str | Path, *, pack_id: str | None = None) -> dict[str, Any]:
        from .spec import validate_scene_dir

        root = Path(scene_dir).expanduser().resolve()
        validate_scene_dir(root)
        payload: dict[str, Any] = {"files": _collect_pack_files(root)}
        if pack_id:
            payload["id"] = pack_id
        return self._request("POST", "/api/v1/sandbox/scenes", payload)

    def upload_tool(self, tool_dir: str | Path, *, pack_id: str | None = None) -> dict[str, Any]:
        from .spec import validate_tool_dir

        root = Path(tool_dir).expanduser().resolve()
        validate_tool_dir(root)
        payload: dict[str, Any] = {"files": _collect_pack_files(root)}
        if pack_id:
            payload["id"] = pack_id
        return self._request("POST", "/api/v1/sandbox/tools", payload)

    def upload_policy(
        self,
        policy_dir: str | Path,
        *,
        pack_id: str | None = None,
        export_rmlp: bool = False,
        verify_ort: bool = True,
        release_gate_path: str | Path | None = None,
    ) -> dict[str, Any]:
        import base64
        import tempfile

        from ..onnx_policy import OnnxPolicyManifest, validate_policy_dir
        from ..release_gate import compute_policy_bundle_digest_bytes
        from ..rmlp_export import (
            boundary_probe_inputs,
            encode_rmlp_bytes,
            extract_mlp_from_onnx_bytes,
            require_ort_for_verification,
            validate_rmlp_against_manifest,
            verify_onnx_rmlp_equivalence,
        )

        root = Path(policy_dir).expanduser().resolve()
        raw_files = _collect_pack_raw_bytes(root)
        if "policy.json" not in raw_files:
            raise FileNotFoundError(f"Policy manifest not found: {root / 'policy.json'}")
        policy_json_bytes = raw_files["policy.json"]
        try:
            raw_manifest = json.loads(policy_json_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in {root / 'policy.json'}: {exc}") from exc
        if not isinstance(raw_manifest, dict):
            raise ValueError(f"{root / 'policy.json'} must contain a JSON object")

        manifest = OnnxPolicyManifest.from_dict(raw_manifest)
        raw_manifest_id = raw_manifest.get("id")
        if raw_manifest_id is not None and not isinstance(raw_manifest_id, str):
            raise ValueError(f"policy.json id must be a string, got {type(raw_manifest_id).__name__}")
        manifest_id = raw_manifest_id.strip() if isinstance(raw_manifest_id, str) else ""
        if pack_id is not None and manifest_id and pack_id != manifest_id:
            raise ValueError(f"pack_id {pack_id!r} conflicts with policy.json id {manifest_id!r}")
        effective_id = pack_id or manifest_id or manifest.name

        model_path = (root / manifest.model_file).resolve()
        try:
            model_rel_posix = model_path.relative_to(root).as_posix()
        except ValueError:
            raise ValueError(f"model_file {manifest.model_file!r} resolves outside policy dir {root}") from None
        if model_rel_posix not in raw_files:
            raise FileNotFoundError(f"Model file declared in manifest not found: {model_path}")
        model_bytes = raw_files[model_rel_posix]
        if not model_bytes:
            raise ValueError(f"Model file is empty: {model_path}")

        gate_bytes: bytes | None = None
        if release_gate_path is not None:
            gate_file = Path(release_gate_path).expanduser().resolve()
            if not gate_file.is_file():
                raise FileNotFoundError(f"Release gate file does not exist: {gate_file}")
            gate_bytes = gate_file.read_bytes()
        elif "release_gate.json" in raw_files:
            gate_bytes = raw_files["release_gate.json"]

        if export_rmlp:
            if not model_rel_posix.lower().endswith(".onnx"):
                raise ValueError(
                    f"export_rmlp=True requires an ONNX model_file, got {model_rel_posix!r}"
                )
            if verify_ort:
                require_ort_for_verification()  # before anything is staged or uploaded
            validate_policy_dir(root, check_runtime=True)
            artifact = extract_mlp_from_onnx_bytes(model_bytes)
            rmlp_bytes = encode_rmlp_bytes(artifact)
            staged_manifest = dict(raw_manifest)
            staged_manifest["model_file"] = "model.rmlp"
            validate_rmlp_against_manifest(rmlp_bytes, staged_manifest)  # decodes and checks dims
            if verify_ort:
                verify_onnx_rmlp_equivalence(
                    model_bytes,
                    rmlp_bytes,
                    extra_samples=boundary_probe_inputs(raw_manifest, artifact.input_dim),
                )

            with tempfile.TemporaryDirectory() as tmpdir:
                staged_dir = Path(tmpdir)
                staged_policy_bytes = (
                    json.dumps(staged_manifest, indent=2, ensure_ascii=False) + "\n"
                ).encode("utf-8")
                (staged_dir / "policy.json").write_bytes(staged_policy_bytes)
                (staged_dir / "model.rmlp").write_bytes(rmlp_bytes)

                compute_policy_bundle_digest_bytes(staged_policy_bytes, rmlp_bytes, "model.rmlp")
                upload_files: dict[str, bytes] = {
                    "policy.json": staged_policy_bytes,
                    "model.rmlp": rmlp_bytes,
                }
                if gate_bytes is not None:
                    _verify_release_gate_bytes(gate_bytes, staged_policy_bytes, rmlp_bytes, "model.rmlp")
                    (staged_dir / "release_gate.json").write_bytes(gate_bytes)
                    upload_files["release_gate.json"] = gate_bytes
        else:
            # the gate check (digest, external ONNX tensor data) runs before onnxruntime loads the model
            if gate_bytes is not None:
                _verify_release_gate_bytes(gate_bytes, policy_json_bytes, model_bytes, model_rel_posix)
            _validate_policy_artifact_bytes(
                root, model_rel_posix, model_bytes, check_onnx_runtime=True, manifest_dict=raw_manifest
            )
            upload_files = dict(raw_files)
            if gate_bytes is not None:
                upload_files["release_gate.json"] = gate_bytes

        encoded_files = {
            rel: {"encoding": "base64", "data": base64.b64encode(content).decode("ascii")}
            for rel, content in sorted(upload_files.items())
        }
        payload: dict[str, Any] = {"id": effective_id, "files": encoded_files}
        return self._request("POST", "/api/v1/sandbox/policies", payload)

    def delete_policy(self, policy_id: str) -> dict[str, Any]:
        """``DELETE /api/v1/sandbox/policies/{id}`` (operator-only): remove an uploaded policy from armd.

        A policy that is loaded or running is refused with HTTP 409, :class:`SimClientError` ``code``
        ``POLICY_IN_USE``. A configuration change: only when the user asks."""
        from urllib.parse import quote

        if not isinstance(policy_id, str) or not policy_id.strip():
            raise ValueError("policy_id must be a non-empty string")
        return self._request("DELETE", f"/api/v1/sandbox/policies/{quote(policy_id.strip(), safe='')}")

    def activate(
        self,
        mode: str,
        *,
        scene: str | None = None,
        tool: str | None = None,
        policy: str | None = None,
        seed: int | None = None,
        auto_start_policy: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"mode": mode, "auto_start_policy": bool(auto_start_policy)}
        if scene is not None:
            payload["scene"] = scene
        if tool is not None:
            payload["tool"] = tool
        if policy is not None:
            payload["policy"] = policy
        if seed is not None:
            payload["seed"] = seed
        return self._request("POST", "/api/v1/sandbox/activate", payload)

    def bundle(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/sandbox/bundle")

    def state(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/sandbox/state")

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {} if seed is None else {"seed": seed}
        return self._request("POST", "/api/v1/sandbox/reset", payload)

    def set_io(self, updates: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if updates:
            merged.update(updates)
        merged.update(kwargs)
        return self._request("POST", "/api/v1/sandbox/io", {"updates": merged})
