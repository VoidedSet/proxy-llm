"""Static model facts Azure's data plane doesn't expose (context window etc.).

Matched by longest prefix of the model id. Override/extend via ~/.proxyllm/model_info.json:
  {"gpt-5.6-luna": {"context": 400000, "max_output": 128000, "reasoning": true}}
"""
from __future__ import annotations

import json

from .config import home_dir

# prefix -> facts (context in tokens; price in USD per 1M tokens)
STATIC: dict[str, dict] = {
    "gpt-6.1-sol": {"context": 400_000, "max_output": 128_000, "reasoning": True, "vision": True, "tools": True,
                    "price": {"in": 2.00, "cached": 0.10, "out": 10.00}},
    "gpt-6-luna": {"context": 400_000, "max_output": 128_000, "reasoning": True, "vision": True, "tools": True,
                   "price": {"in": 0.10, "cached": 0.01, "out": 0.50}},
    "gpt-6": {"context": 400_000, "max_output": 128_000, "reasoning": True, "vision": True, "tools": True},
    "gpt-5.6-terra": {"context": 400_000, "max_output": 128_000, "reasoning": True, "vision": True, "tools": True,
                      "price": {"in": 2.00, "cached": 0.20, "out": 12.00}},
    "gpt-5": {"context": 400_000, "max_output": 128_000, "reasoning": True, "vision": True, "tools": True},
    "gpt-4.1": {"context": 1_047_576, "max_output": 32_768, "reasoning": False, "vision": True, "tools": True},
    "gpt-4o": {"context": 128_000, "max_output": 16_384, "reasoning": False, "vision": True, "tools": True},
    "o3": {"context": 200_000, "max_output": 100_000, "reasoning": True, "vision": True, "tools": True},
    "o4-mini": {"context": 200_000, "max_output": 100_000, "reasoning": True, "vision": True, "tools": True},
    "o1": {"context": 200_000, "max_output": 100_000, "reasoning": True, "vision": True, "tools": True},
}


def _user_overrides() -> dict:
    p = home_dir() / "model_info.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            return {}
    return {}


def lookup(model_id: str) -> dict:
    """Return static facts for a model id ({} if unknown). User overrides win."""
    table = {**STATIC, **_user_overrides()}
    mid = model_id.lower()
    best = ""
    for prefix in table:
        if mid.startswith(prefix.lower()) and len(prefix) > len(best):
            best = prefix
    return dict(table.get(best, {}))


def merge(api_model: dict) -> dict:
    """Combine a /openai/models entry with static facts into one flat record."""
    mid = api_model.get("id") or api_model.get("model") or ""
    caps = api_model.get("capabilities") or {}
    info = lookup(mid)
    return {
        "id": mid,
        "status": api_model.get("status"),
        "lifecycle": api_model.get("lifecycle_status"),
        "deprecation": api_model.get("deprecation"),
        "capabilities": [k for k, v in caps.items() if v is True],
        "chat": bool(caps.get("chat_completion")),
        "context": info.get("context"),
        "max_output": info.get("max_output"),
        "reasoning": info.get("reasoning"),
        "vision": info.get("vision"),
        "tools": info.get("tools"),
    }
