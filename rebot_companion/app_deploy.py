"""PC-side validator, atomic deployer, and remote service/log CLI (`rebot-deploy`) for reCamera apps."""

from __future__ import annotations

import argparse
import ast
import math
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

APP_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")
REMOTE_APPS_DIR = "/userdata/rebot-apps"
REMOTE_INIT_SCRIPT = "/etc/init.d/K92rebot-teleop"
ALLOWED_TOP_LEVEL_MODULES = frozenset(sys.stdlib_module_names) | {"rebot"}
_PEP585_BUILTINS = frozenset({"list", "dict", "set", "frozenset", "tuple", "type"})

DEFAULT_USER = "root"
DEFAULT_PORT = 22
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_LOG_LINES = 50
DEFAULT_CONNECT_TIMEOUT_S = 10


class AppValidationError(ValueError):
    """Raised when an app name or script fails Python 3.8 / dependency preflight checks."""


class DeployError(RuntimeError):
    """Raised when a remote ssh/scp deployment or service command fails or times out."""

    def __init__(self, message: str, *, returncode: int = 1) -> None:
        super().__init__(message)
        self.returncode = returncode


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating a reCamera app script against Python 3.8 and edge dependencies."""

    path: Path | None
    imports: tuple[str, ...]
    has_future_annotations: bool


@dataclass(frozen=True)
class CommandResult:
    """Result of executing (or dry-running) remote ssh/scp commands."""

    commands: tuple[list[str], ...]
    stdout: str = ""
    stderr: str = ""
    dry_run: bool = False


def validate_app_name(app_name: str) -> str:
    """Validate an app name against K92rebot-teleop's naming rule (`^[A-Za-z0-9._-]+$`, not `.` or `..`)."""
    if not isinstance(app_name, str) or app_name in {"", ".", ".."} or APP_NAME_RE.fullmatch(app_name) is None:
        raise AppValidationError(
            f"Invalid app name {app_name!r}: must match ^[A-Za-z0-9._-]+$ and must not be '.' or '..'."
        )
    return app_name


def validate_lines(lines: int) -> int:
    """Validate that log line count is a positive integer."""
    if isinstance(lines, bool) or not isinstance(lines, int) or lines <= 0:
        raise ValueError(f"Invalid --lines value {lines!r}: must be a positive integer.")
    return lines


def _validate_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"Invalid --timeout value {timeout!r}: must be a positive finite number.")
    return float(timeout)


def _validate_ssh_target(host: str, user: str, port: int) -> tuple[str, str, int]:
    for label, val in (("host", host), ("user", user)):
        has_bad_char = any(ch.isspace() or ord(ch) < 32 for ch in val) if isinstance(val, str) else True
        if not isinstance(val, str) or not val or val.startswith("-") or has_bad_char:
            raise ValueError(f"Invalid {label} {val!r}: must be non-empty, without whitespace or leading '-'.")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"Invalid port {port!r}: must be an integer between 1 and 65535.")
    return host, user, port


def _iter_annotation_nodes(tree: ast.AST) -> Iterator[ast.AST]:
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            yield node.annotation
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                yield node.returns
            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for arg in all_args:
                if arg.annotation is not None:
                    yield arg.annotation


def _check_python38_annotations(tree: ast.AST, filename: str, has_future_annotations: bool) -> None:
    if has_future_annotations:
        return
    for ann in _iter_annotation_nodes(tree):
        for sub in ast.walk(ann):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                lineno = getattr(sub, "lineno", "?")
                raise AppValidationError(
                    f"{filename}:{lineno}: union type syntax 'X | Y' in annotations requires Python 3.10+ "
                    "or 'from __future__ import annotations' (use typing.Union / typing.Optional for Python 3.8)."
                )
            if (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.value, ast.Name)
                and sub.value.id in _PEP585_BUILTINS
            ):
                lineno = getattr(sub, "lineno", "?")
                raise AppValidationError(
                    f"{filename}:{lineno}: builtin generic '{sub.value.id}[...]' in annotations requires "
                    "Python 3.9+ or 'from __future__ import annotations' (use typing.List/Dict/Tuple for Python 3.8)."
                )


def _check_runtime_bitor_type_calls(tree: ast.AST, filename: str) -> None:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"isinstance", "issubclass"}
            and len(node.args) >= 2
        ):
            for sub in ast.walk(node.args[1]):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                    lineno = getattr(sub, "lineno", "?")
                    raise AppValidationError(
                        f"{filename}:{lineno}: '{node.func.id}(..., X | Y)' requires Python 3.10+ "
                        "(use a tuple of types for Python 3.8)."
                    )


def _collect_and_check_imports(tree: ast.AST, filename: str) -> tuple[str, ...]:
    found: list[str] = []
    errors: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in ALLOWED_TOP_LEVEL_MODULES:
                    errors.append(f"line {node.lineno}: {alias.name!r}")
                elif alias.name not in found:
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                rel = "." * node.level + (node.module or "")
                errors.append(f"line {node.lineno}: relative import {rel!r}")
                continue
            mod = node.module or ""
            top = mod.split(".", 1)[0]
            if top not in ALLOWED_TOP_LEVEL_MODULES:
                errors.append(f"line {node.lineno}: {mod!r}")
            elif mod not in found:
                found.append(mod)

    if errors:
        joined = ", ".join(errors)
        raise AppValidationError(
            f"{filename}: unsupported edge dependencies ({joined}); "
            "only Python standard library and 'rebot' are available on reCamera."
        )
    return tuple(found)


def validate_app_source(source: str, filename: str = "<script>", *, path: Path | None = None) -> ValidationResult:
    """Validate script source code for Python 3.8 syntax and stdlib/`rebot`-only imports."""
    try:
        tree = ast.parse(source, filename=filename, mode="exec", feature_version=(3, 8))
    except SyntaxError as exc:
        lineno = exc.lineno if exc.lineno is not None else "?"
        raise AppValidationError(f"{filename}:{lineno}: Python 3.8 syntax error: {exc.msg}") from exc

    has_future_annotations = any(
        isinstance(stmt, ast.ImportFrom)
        and stmt.module == "__future__"
        and any(alias.name == "annotations" for alias in stmt.names)
        for stmt in tree.body
    )

    _check_python38_annotations(tree, filename, has_future_annotations)
    _check_runtime_bitor_type_calls(tree, filename)
    imports = _collect_and_check_imports(tree, filename)
    return ValidationResult(path=path, imports=imports, has_future_annotations=has_future_annotations)


def validate_app_script(script_path: str | Path) -> ValidationResult:
    """Read a script file and validate it for Python 3.8 syntax and stdlib/`rebot`-only imports."""
    path = Path(script_path)
    if not path.exists():
        raise FileNotFoundError(f"Script not found: {path}")
    if not path.is_file():
        raise AppValidationError(f"Script path is not a regular file: {path}")
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise AppValidationError(f"Script is not valid UTF-8: {path}") from exc
    return validate_app_source(source, filename=str(path), path=path)


def _resolve_rebot_sdk_dir() -> Path:
    import rebot

    sdk_dir = Path(rebot.__file__).resolve().parent
    if not sdk_dir.is_dir():
        raise DeployError(f"Local rebot SDK directory not found: {sdk_dir}")
    return sdk_dir


def _ssh_command(
    host: str,
    user: str,
    port: int,
    remote_cmd: str,
    *,
    connect_timeout: int = DEFAULT_CONNECT_TIMEOUT_S,
) -> list[str]:
    return [
        "ssh",
        "-p",
        str(port),
        "-o",
        f"ConnectTimeout={connect_timeout}",
        f"{user}@{host}",
        remote_cmd,
    ]


def _scp_command(
    local_path: str | Path,
    host: str,
    user: str,
    port: int,
    remote_path: str,
    *,
    recursive: bool = False,
    connect_timeout: int = DEFAULT_CONNECT_TIMEOUT_S,
) -> list[str]:
    cmd = ["scp"]
    if recursive:
        cmd.append("-r")
    cmd.extend([
        "-P",
        str(port),
        "-o",
        f"ConnectTimeout={connect_timeout}",
        str(local_path),
        f"{user}@{host}:{remote_path}",
    ])
    return cmd


def _run_commands(
    commands: Sequence[list[str]],
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    dry_run: bool = False,
) -> CommandResult:
    planned = tuple(list(cmd) for cmd in commands)
    if dry_run:
        return CommandResult(commands=planned, dry_run=True)

    stdout_parts: list[str] = []
    stderr_parts: list[str] = []

    for cmd in planned:
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
            )
        except FileNotFoundError as exc:
            missing = exc.filename or cmd[0]
            raise DeployError(f"Required executable not found: {missing}") from exc
        except subprocess.TimeoutExpired as exc:
            raise DeployError(f"Command timed out after {timeout}s: {shlex.join(cmd)}") from exc

        if proc.stdout:
            stdout_parts.append(proc.stdout)
        if proc.stderr:
            stderr_parts.append(proc.stderr)

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            msg = f"Remote command failed (exit {proc.returncode}): {shlex.join(cmd)}"
            if detail:
                msg = f"{msg}\n{detail}"
            raise DeployError(msg, returncode=proc.returncode)

    return CommandResult(
        commands=planned,
        stdout="".join(stdout_parts),
        stderr="".join(stderr_parts),
        dry_run=False,
    )


def push_app(
    script_path: str | Path,
    *,
    name: str,
    host: str,
    user: str = DEFAULT_USER,
    port: int = DEFAULT_PORT,
    copy_sdk: bool = False,
    start: bool = False,
    dry_run: bool = False,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> CommandResult:
    """Validate locally and atomically deploy `main.py` (and optionally `rebot/`) to reCamera."""
    validate_app_name(name)
    _validate_ssh_target(host, user, port)
    timeout_s = _validate_timeout(timeout)
    validate_app_script(script_path)

    pid = os.getpid()
    app_dir = f"{REMOTE_APPS_DIR}/{name}"
    remote_main = f"{app_dir}/main.py"
    remote_tmp = f"{app_dir}/.main.py.tmp.{pid}"

    commands: list[list[str]] = [
        _ssh_command(host, user, port, f"mkdir -p {shlex.quote(app_dir)}"),
        _scp_command(script_path, host, user, port, remote_tmp),
        _ssh_command(host, user, port, f"mv {shlex.quote(remote_tmp)} {shlex.quote(remote_main)}"),
    ]

    if copy_sdk:
        sdk_dir = _resolve_rebot_sdk_dir()
        remote_sdk = f"{app_dir}/rebot"
        remote_sdk_tmp = f"{app_dir}/.rebot.tmp.{pid}"
        commands.append(_scp_command(sdk_dir, host, user, port, remote_sdk_tmp, recursive=True))
        commands.append(
            _ssh_command(
                host,
                user,
                port,
                f"rm -rf {shlex.quote(remote_sdk_tmp + '/__pycache__')} {shlex.quote(remote_sdk)} "
                f"&& mv {shlex.quote(remote_sdk_tmp)} {shlex.quote(remote_sdk)}",
            )
        )

    if start:
        commands.append(
            _ssh_command(host, user, port, f"{shlex.quote(REMOTE_INIT_SCRIPT)} app-start {shlex.quote(name)}")
        )

    return _run_commands(commands, timeout=timeout_s, dry_run=dry_run)


def service_action(
    action: str,
    *,
    name: str,
    host: str,
    user: str = DEFAULT_USER,
    port: int = DEFAULT_PORT,
    dry_run: bool = False,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> CommandResult:
    """Run `K92rebot-teleop app-{start,stop,status} <name>` on the remote reCamera."""
    if action not in {"start", "stop", "status"}:
        raise ValueError(f"Unsupported service action {action!r}: expected 'start', 'stop', or 'status'.")
    validate_app_name(name)
    _validate_ssh_target(host, user, port)
    timeout_s = _validate_timeout(timeout)

    remote_cmd = f"{shlex.quote(REMOTE_INIT_SCRIPT)} {shlex.quote(f'app-{action}')} {shlex.quote(name)}"
    return _run_commands([_ssh_command(host, user, port, remote_cmd)], timeout=timeout_s, dry_run=dry_run)


def fetch_logs(
    *,
    name: str,
    host: str,
    lines: int = DEFAULT_LOG_LINES,
    user: str = DEFAULT_USER,
    port: int = DEFAULT_PORT,
    dry_run: bool = False,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> CommandResult:
    """Fetch remote app logs via `K92rebot-teleop app-logs <lines>`."""
    validate_app_name(name)
    valid_lines = validate_lines(lines)
    _validate_ssh_target(host, user, port)
    timeout_s = _validate_timeout(timeout)

    remote_cmd = f"{shlex.quote(REMOTE_INIT_SCRIPT)} app-logs {shlex.quote(str(valid_lines))}"
    return _run_commands([_ssh_command(host, user, port, remote_cmd)], timeout=timeout_s, dry_run=dry_run)


def _add_remote_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--name", required=True, help="App name under /userdata/rebot-apps/<name>")
    parser.add_argument("--host", required=True, help="reCamera IP or hostname")
    parser.add_argument("--user", default=DEFAULT_USER, help=f"SSH username (default: {DEFAULT_USER})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"SSH port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-command SSH/SCP timeout in seconds (default: {int(DEFAULT_TIMEOUT_S)})",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without connecting")


def build_parser() -> argparse.ArgumentParser:
    """Construct the `rebot-deploy` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="rebot-deploy",
        description="Validate, atomically deploy, and manage reCamera user apps (/userdata/rebot-apps/<name>).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate Python 3.8 syntax and stdlib/rebot-only imports locally")
    p_val.add_argument("script", help="Path to user app Python script")

    p_push = sub.add_parser("push", help="Validate locally and atomically upload script to reCamera")
    p_push.add_argument("script", help="Path to local Python script (uploaded as main.py)")
    _add_remote_options(p_push)
    p_push.add_argument("--copy-sdk", action="store_true", help="Also sync local rebot/ package next to main.py")
    p_push.add_argument("--start", action="store_true", help="Start the app after upload via K92rebot-teleop")

    for action in ("start", "stop", "status"):
        p_svc = sub.add_parser(action, help=f"Run K92rebot-teleop app-{action} <name> on reCamera")
        _add_remote_options(p_svc)

    p_logs = sub.add_parser("logs", help="Fetch app logs via K92rebot-teleop app-logs <lines>")
    _add_remote_options(p_logs)
    p_logs.add_argument(
        "--lines",
        type=int,
        default=DEFAULT_LOG_LINES,
        help=f"Number of log lines to retrieve (default: {DEFAULT_LOG_LINES})",
    )

    return parser


def _print_result(result: CommandResult, *, fallback_msg: str | None = None) -> None:
    if result.dry_run:
        for cmd in result.commands:
            print(shlex.join(cmd))
        return
    if result.stdout:
        sys.stdout.write(result.stdout)
        if not result.stdout.endswith("\n"):
            sys.stdout.write("\n")
    elif fallback_msg:
        print(fallback_msg)
    if result.stderr:
        sys.stderr.write(result.stderr)
        if not result.stderr.endswith("\n"):
            sys.stderr.write("\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `rebot-deploy`."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "validate":
            res = validate_app_script(args.script)
            imports_str = ", ".join(res.imports) if res.imports else "none"
            print(f"OK: {args.script} (Python 3.8 compatible; imports: {imports_str})")
            return 0

        if args.command == "push":
            res = push_app(
                args.script,
                name=args.name,
                host=args.host,
                user=args.user,
                port=args.port,
                copy_sdk=args.copy_sdk,
                start=args.start,
                dry_run=args.dry_run,
                timeout=args.timeout,
            )
            _print_result(
                res,
                fallback_msg=f"Deployed {args.script} -> {args.user}@{args.host}:{REMOTE_APPS_DIR}/{args.name}/main.py",
            )
            return 0

        if args.command in {"start", "stop", "status"}:
            res = service_action(
                args.command,
                name=args.name,
                host=args.host,
                user=args.user,
                port=args.port,
                dry_run=args.dry_run,
                timeout=args.timeout,
            )
            _print_result(res)
            return 0

        if args.command == "logs":
            res = fetch_logs(
                name=args.name,
                host=args.host,
                lines=args.lines,
                user=args.user,
                port=args.port,
                dry_run=args.dry_run,
                timeout=args.timeout,
            )
            _print_result(res)
            return 0

    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except DeployError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.returncode or 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
