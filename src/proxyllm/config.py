"""Config store: ~/.proxyllm/config.toml (dir overridable via PROXYLLM_HOME)."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, asdict
from pathlib import Path

import tomli_w


def home_dir() -> Path:
    return Path(os.environ.get("PROXYLLM_HOME", Path.home() / ".proxyllm"))


def config_path() -> Path:
    return home_dir() / "config.toml"


@dataclass
class Config:
    endpoint: str = ""
    api_key: str = ""
    api_version: str = "2025-04-01-preview"
    port: int = 4000
    # optional override for Claude (Anthropic-API) deployments, e.g. https://X.services.ai.azure.com/anthropic
    anthropic_base_url: str = ""
    # role (opus/sonnet/haiku) -> deployment name
    roles: dict[str, str] = field(default_factory=dict)
    selected: list[str] = field(default_factory=list)

    def effective_key(self) -> str:
        return os.environ.get("AZURE_OPENAI_API_KEY") or self.api_key


def normalize_endpoint(url: str) -> str:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url.rstrip("/")


def load() -> Config:
    p = config_path()
    if not p.exists():
        return Config()
    data = tomllib.loads(p.read_text(encoding="utf-8"))
    known = {k: v for k, v in data.items() if k in Config.__dataclass_fields__}
    return Config(**known)


def save(cfg: Config) -> Path:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(tomli_w.dumps(asdict(cfg)).encode("utf-8"))
    try:
        p.chmod(0o600)
    except OSError:
        pass
    return p
