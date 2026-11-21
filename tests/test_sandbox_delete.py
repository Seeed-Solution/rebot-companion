"""ArmdSandboxClient.delete_policy and ``rebot-scene delete <id> --kind policy``."""

from __future__ import annotations

import json

import pytest
from test_large_body_unlock import PIN, ClosingArmd

from rebot_companion.scenes.cli import main as scene_cli_main
from rebot_companion.scenes.client import ArmdSandboxClient, SimClientError


@pytest.fixture
def armd(monkeypatch):
    for var in ("REBOT_OPERATOR_PIN", "REBOT_OPERATOR_TOKEN", "REBOT_ALLOW_INSECURE_OPERATOR_AUTH"):
        monkeypatch.delenv(var, raising=False)
    srv = ClosingArmd()
    yield srv
    srv.close()


def test_delete_policy_unlocks_after_403(armd):
    client = ArmdSandboxClient(armd.url, operator_pin=PIN)
    assert client.delete_policy("pol_a")["id"] == "ok"
    assert armd.paths() == [
        "DELETE /api/v1/sandbox/policies/pol_a",
        "POST /api/v1/auth/unlock",
        "DELETE /api/v1/sandbox/policies/pol_a",
    ]
    assert armd.calls[-1][2] is True


def test_delete_policy_in_use_is_409(armd):
    armd.delete_status = (409, {"code": "POLICY_IN_USE", "message": "policy pol_a is loaded"})
    client = ArmdSandboxClient(armd.url, operator_pin=PIN)
    with pytest.raises(SimClientError) as ei:
        client.delete_policy("pol_a")
    assert ei.value.status_code == 409 and ei.value.code == "POLICY_IN_USE"
    assert "POLICY_IN_USE" in str(ei.value) and "is loaded" in str(ei.value)


def test_delete_policy_without_pin_raises_operator_required(armd):
    from rebot import OperatorRequired

    with pytest.raises(OperatorRequired):
        ArmdSandboxClient(armd.url).delete_policy("pol_a")
    assert armd.paths() == ["DELETE /api/v1/sandbox/policies/pol_a"]


def test_delete_policy_quotes_the_id_and_rejects_empty(armd):
    client = ArmdSandboxClient(armd.url, operator_pin=PIN)
    client.delete_policy("a b/c")
    assert armd.calls[-1][1] == "/api/v1/sandbox/policies/a%20b%2Fc"
    with pytest.raises(ValueError):
        client.delete_policy(" ")


def test_cli_delete_policy(armd, monkeypatch, capsys):
    monkeypatch.setenv("REBOT_OPERATOR_PIN", PIN)
    assert scene_cli_main(["delete", "pol_a", "--kind", "policy", "--armd-url", armd.url]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == "ok"
    assert armd.calls[-1] == ("DELETE", "/api/v1/sandbox/policies/pol_a", True)

    armd.delete_status = (409, {"code": "POLICY_IN_USE", "message": "policy pol_a is loaded"})
    assert scene_cli_main(["delete", "pol_a", "--kind", "policy", "--armd-url", armd.url]) == 1
    assert "POLICY_IN_USE" in capsys.readouterr().err


def test_cli_delete_requires_kind(armd):
    with pytest.raises(SystemExit):
        scene_cli_main(["delete", "pol_a", "--armd-url", armd.url])
