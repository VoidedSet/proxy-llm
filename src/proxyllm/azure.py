"""Thin Azure OpenAI data-plane client (endpoint URL + api-key only)."""
from __future__ import annotations

from dataclasses import dataclass, field

import httpx

RATE_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ms-region",
)


@dataclass
class ProbeResult:
    name: str
    ok: bool
    status: int
    detail: str = ""
    headers: dict[str, str] = field(default_factory=dict)


class AzureClient:
    def __init__(self, endpoint: str, api_key: str, api_version: str, timeout: float = 30):
        self.endpoint = endpoint.rstrip("/")
        self.api_version = api_version
        self.http = httpx.Client(headers={"api-key": api_key}, timeout=timeout)

    def list_models(self) -> list[dict]:
        r = self.http.get(f"{self.endpoint}/openai/models", params={"api-version": self.api_version})
        r.raise_for_status()
        return r.json().get("data", [])

    def list_deployments(self) -> list[dict] | None:
        """Legacy list endpoint; returns None when unsupported."""
        r = self.http.get(f"{self.endpoint}/openai/deployments", params={"api-version": "2022-12-01"})
        if r.status_code != 200:
            return None
        return r.json().get("data", [])

    def probe(self, deployment: str) -> ProbeResult:
        """Send a tiny chat request; capture status + rate-limit headers."""
        url = f"{self.endpoint}/openai/deployments/{deployment}/chat/completions"
        body = {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 16}
        try:
            r = self.http.post(url, params={"api-version": self.api_version}, json=body)
        except httpx.HTTPError as e:
            return ProbeResult(deployment, False, 0, str(e))
        hdrs = {h: r.headers[h] for h in RATE_HEADERS if h in r.headers}
        detail = ""
        if r.status_code != 200:
            try:
                detail = r.json().get("error", {}).get("message", "")[:200]
            except ValueError:
                detail = r.text[:200]
        return ProbeResult(deployment, r.status_code == 200, r.status_code, detail, hdrs)
