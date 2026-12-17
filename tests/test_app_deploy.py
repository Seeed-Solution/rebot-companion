"""Unit tests for `rebot_companion.app_deploy` (`rebot-deploy`)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from rebot_companion import app_deploy
from rebot_companion.app_deploy import (
    AppValidationError,
    DeployError,
    fetch_logs,
    main,
    push_app,
    service_action,
    validate_app_name,
    validate_app_script,
    validate_app_source,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _completed(
    cmd: list[str], *, returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=cmd, returncode=returncode, stdout=stdout, stderr=stderr)


def test_validate_app_source_accepts_python38_stdlib_and_rebot() -> None:
    src = """
import json
import time
from pathlib import Path
from typing import Optional

from rebot import ActionFailed, Arm


def run(label: Optional[str] = None) -> int:
    flags = 1 | 2
    with Arm() as arm:
        arm.home()
        return flags
"""
    res = validate_app_source(src, filename="good.py")
    assert res.has_future_annotations is False
    assert "rebot" in res.imports
    assert "json" in res.imports
    assert "typing" in res.imports


def test_validate_app_source_accepts_future_annotations_with_bitor() -> None:
    src = """
from __future__ import annotations

from rebot import Arm


def greet(target: str | None) -> int | str:
    return target or 0
"""
    res = validate_app_source(src, filename="future.py")
    assert res.has_future_annotations is True
    assert res.imports == ("__future__", "rebot")


def test_validate_templates_pass_preflight() -> None:
    for tpl in ("demo_wave.py", "sort_by_label.py"):
        res = validate_app_script(REPO_ROOT / "examples" / "templates" / tpl)
        assert "rebot" in res.imports


@pytest.mark.parametrize(
    ("label", "source"),
    [
        (
            "match_case",
            """
from rebot import Arm
def f(x):
    match x:
        case 1:
            return Arm
""",
        ),
        (
            "union_arg_without_future",
            """
from rebot import Arm
def f(x: int | None):
    return x
""",
        ),
        (
            "union_return_without_future",
            """
def f() -> int | str:
    return 1
""",
        ),
        (
            "union_annassign_without_future",
            """
value: int | str = 1
""",
        ),
        (
            "pep585_builtin_generic_without_future",
            """
items: list[str] = []
""",
        ),
        (
            "runtime_isinstance_bitor",
            """
from __future__ import annotations
def f(x):
    return isinstance(x, int | str)
""",
        ),
    ],
)
def test_validate_app_source_rejects_python310_plus_syntax(label: str, source: str) -> None:
    with pytest.raises(AppValidationError):
        validate_app_source(source, filename=f"{label}.py")


@pytest.mark.parametrize(
    "source",
    [
        "import torch\n",
        "import numpy as np\n",
        "from scipy.spatial import transform\n",
        "def helper():\n    import numpy\n    return numpy\n",
        "async def ahelper():\n    from torch import tensor\n    return tensor\n",
        "import rebot_companion\n",
        "from . import helper\n",
    ],
)
def test_validate_app_source_rejects_non_edge_imports(source: str) -> None:
    with pytest.raises(AppValidationError):
        validate_app_source(source, filename="bad_import.py")


@pytest.mark.parametrize("name", ["demo", "sort_by_label", "app-1", "my.app_v2", "A1"])
def test_validate_app_name_accepts_valid(name: str) -> None:
    assert validate_app_name(name) == name


@pytest.mark.parametrize("name", ["", ".", "..", "../evil", "a/b", "a;rm -rf", "bad name", "app\n", "a$b"])
def test_validate_app_name_rejects_invalid(name: str) -> None:
    with pytest.raises(AppValidationError):
        validate_app_name(name)


def test_cli_validate_success_and_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = tmp_path / "good.py"
    good.write_text("import time\nfrom rebot import Arm\n", encoding="utf-8")
    assert main(["validate", str(good)]) == 0
    out = capsys.readouterr().out
    assert "OK:" in out

    bad = tmp_path / "bad.py"
    bad.write_text("import numpy\n", encoding="utf-8")
    assert main(["validate", str(bad)]) == 1
    err = capsys.readouterr().err
    assert "numpy" in err

    assert main(["validate", str(tmp_path / "missing.py")]) == 1
    assert "not found" in capsys.readouterr().err.lower()


def test_push_atomic_upload_and_exact_commands(tmp_path: Path) -> None:
    script = tmp_path / "my_app.py"
    script.write_text("from rebot import Arm\nwith Arm() as arm:\n    arm.home()\n", encoding="utf-8")

    calls: list[tuple[list[str], dict]] = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), dict(kwargs)))
        return _completed(list(cmd), returncode=0)

    pid = os.getpid()
    with patch.object(app_deploy.subprocess, "run", side_effect=fake_run):
        res = push_app(script, name="demo_app", host="192.168.42.1", user="root", port=2222)

    assert res.dry_run is False
    assert len(calls) == 3
    for _, kw in calls:
        assert kw["shell"] is False
        assert kw["timeout"] == 30.0

    # 1. mkdir -p
    assert calls[0][0][:5] == ["ssh", "-p", "2222", "-o", "ConnectTimeout=10"]
    assert calls[0][0][5] == "root@192.168.42.1"
    assert calls[0][0][6] == "mkdir -p /userdata/rebot-apps/demo_app"

    # 2. scp to atomic temp file
    assert calls[1][0][:5] == ["scp", "-P", "2222", "-o", "ConnectTimeout=10"]
    assert calls[1][0][5] == str(script)
    assert calls[1][0][6] == f"root@192.168.42.1:/userdata/rebot-apps/demo_app/.main.py.tmp.{pid}"

    # 3. atomic mv
    assert calls[2][0][:5] == ["ssh", "-p", "2222", "-o", "ConnectTimeout=10"]
    assert calls[2][0][5] == "root@192.168.42.1"
    assert (
        calls[2][0][6] == f"mv /userdata/rebot-apps/demo_app/.main.py.tmp.{pid} /userdata/rebot-apps/demo_app/main.py"
    )


def test_push_copy_sdk_and_start(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "my_app.py"
    script.write_text("from rebot import Arm\n", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        assert kwargs["shell"] is False
        calls.append(list(cmd))
        return _completed(list(cmd), returncode=0)

    pid = os.getpid()
    with patch.object(app_deploy.subprocess, "run", side_effect=fake_run):
        rc = main(
            [
                "push",
                str(script),
                "--name",
                "sorter",
                "--host",
                "192.168.42.1",
                "--copy-sdk",
                "--start",
            ]
        )

    assert rc == 0
    assert len(calls) == 6
    # 4th command: scp -r rebot -> .rebot.tmp.<pid>
    assert calls[3][:2] == ["scp", "-r"]
    assert Path(calls[3][6]).name == "rebot"
    assert calls[3][7] == f"root@192.168.42.1:/userdata/rebot-apps/sorter/.rebot.tmp.{pid}"
    # 5th command: replace old rebot atomically
    assert f"mv /userdata/rebot-apps/sorter/.rebot.tmp.{pid} /userdata/rebot-apps/sorter/rebot" in calls[4][6]
    # 6th command: app-start
    assert calls[5][6] == "/etc/init.d/K92rebot-teleop app-start sorter"
    assert "Deployed" in capsys.readouterr().out


def test_push_dry_run_does_not_invoke_subprocess(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "my_app.py"
    script.write_text("from rebot import Arm\n", encoding="utf-8")

    with patch.object(app_deploy.subprocess, "run") as mock_run:
        rc = main(
            [
                "push",
                str(script),
                "--name",
                "wave",
                "--host",
                "192.168.42.1",
                "--copy-sdk",
                "--start",
                "--dry-run",
            ]
        )

    assert rc == 0
    mock_run.assert_not_called()
    out_lines = capsys.readouterr().out.strip().splitlines()
    assert len(out_lines) == 6
    assert "mkdir -p /userdata/rebot-apps/wave" in out_lines[0]
    assert ".main.py.tmp." in out_lines[1]
    assert "mv /userdata/rebot-apps/wave/.main.py.tmp." in out_lines[2]
    assert "rebot" in out_lines[3]
    assert "app-start wave" in out_lines[5]


def test_push_rejects_invalid_script_or_name_before_ssh(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("import torch\n", encoding="utf-8")

    with patch.object(app_deploy.subprocess, "run") as mock_run:
        assert main(["push", str(bad), "--name", "demo", "--host", "192.168.42.1"]) == 1
        assert main(["push", str(bad), "--name", "../evil", "--host", "192.168.42.1"]) == 1
        mock_run.assert_not_called()


@pytest.mark.parametrize("action", ["start", "stop", "status"])
def test_service_actions_exact_ssh_command(action: str, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        assert kwargs["shell"] is False
        calls.append(list(cmd))
        return _completed(list(cmd), returncode=0, stdout=f"{action}: ok\n")

    with patch.object(app_deploy.subprocess, "run", side_effect=fake_run):
        rc = main([action, "--name", "demo_1", "--host", "192.168.42.1", "--user", "admin", "--port", "2200"])

    assert rc == 0
    assert calls == [
        [
            "ssh",
            "-p",
            "2200",
            "-o",
            "ConnectTimeout=10",
            "admin@192.168.42.1",
            f"/etc/init.d/K92rebot-teleop app-{action} demo_1",
        ]
    ]
    assert f"{action}: ok" in capsys.readouterr().out


def test_logs_default_and_custom_lines(capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        assert kwargs["shell"] is False
        calls.append(list(cmd))
        return _completed(list(cmd), returncode=0, stdout="line1\nline2\n")

    with patch.object(app_deploy.subprocess, "run", side_effect=fake_run):
        assert main(["logs", "--name", "demo_1", "--host", "192.168.42.1"]) == 0
        assert main(["logs", "--name", "demo_1", "--host", "192.168.42.1", "--lines", "120"]) == 0

    assert calls[0][-1] == "/etc/init.d/K92rebot-teleop app-logs 50"
    assert calls[1][-1] == "/etc/init.d/K92rebot-teleop app-logs 120"
    assert "line1" in capsys.readouterr().out


@pytest.mark.parametrize("bad_lines", [0, -10, True])
def test_logs_rejects_non_positive_lines(bad_lines: int) -> None:
    with patch.object(app_deploy.subprocess, "run") as mock_run:
        with pytest.raises(ValueError):
            fetch_logs(name="demo", host="192.168.42.1", lines=bad_lines)
        assert main(["logs", "--name", "demo", "--host", "192.168.42.1", "--lines", "0"]) == 1
        mock_run.assert_not_called()


def test_nonzero_exit_and_timeout_propagation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "ok.py"
    script.write_text("from rebot import Arm\n", encoding="utf-8")

    def fail_run(cmd, **kwargs):
        return _completed(list(cmd), returncode=3, stderr="permission denied")

    with patch.object(app_deploy.subprocess, "run", side_effect=fail_run):
        with pytest.raises(DeployError) as exc_info:
            service_action("status", name="demo", host="192.168.42.1")
        assert exc_info.value.returncode == 3
        assert main(["status", "--name", "demo", "--host", "192.168.42.1"]) == 3
        assert "permission denied" in capsys.readouterr().err

    def timeout_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

    with patch.object(app_deploy.subprocess, "run", side_effect=timeout_run):
        with pytest.raises(DeployError, match="timed out"):
            push_app(script, name="demo", host="192.168.42.1", timeout=5.0)
        assert main(["start", "--name", "demo", "--host", "192.168.42.1", "--timeout", "5"]) == 1
        assert "timed out" in capsys.readouterr().err


def test_rejects_unsafe_ssh_target_and_port() -> None:
    with patch.object(app_deploy.subprocess, "run") as mock_run:
        with pytest.raises(ValueError):
            service_action("start", name="demo", host="-oProxyCommand=evil")
        with pytest.raises(ValueError):
            service_action("start", name="demo", host="192.168.42.1", port=70000)
        mock_run.assert_not_called()
