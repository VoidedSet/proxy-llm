import httpx
import respx

from proxyllm import catalog
from proxyllm.azure import AzureClient

EP = "https://x.openai.azure.com"


def client():
    return AzureClient(EP, "k", "2025-04-01-preview")


@respx.mock
def test_list_models():
    respx.get(f"{EP}/openai/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "gpt-5", "capabilities": {"chat_completion": True}}]})
    )
    ms = client().list_models()
    rec = catalog.merge(ms[0])
    assert rec["chat"] and rec["context"] == 400_000


@respx.mock
def test_deployments_unsupported_returns_none():
    respx.get(f"{EP}/openai/deployments").mock(return_value=httpx.Response(404))
    assert client().list_deployments() is None


@respx.mock
def test_probe_headers():
    respx.post(f"{EP}/openai/deployments/d1/chat/completions").mock(
        return_value=httpx.Response(200, json={}, headers={"x-ratelimit-remaining-tokens": "999"})
    )
    r = client().probe("d1")
    assert r.ok and r.headers["x-ratelimit-remaining-tokens"] == "999"


@respx.mock
def test_probe_failure_detail():
    respx.post(f"{EP}/openai/deployments/nope/chat/completions").mock(
        return_value=httpx.Response(404, json={"error": {"message": "DeploymentNotFound"}})
    )
    r = client().probe("nope")
    assert not r.ok and r.detail == "DeploymentNotFound"


def test_longest_prefix():
    assert catalog.lookup("gpt-4.1-mini")["context"] == 1_047_576
    assert catalog.lookup("unknown-model") == {}
