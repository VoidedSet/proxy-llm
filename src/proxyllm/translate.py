"""Anthropic Messages <-> OpenAI chat-completions translation (non-streaming)."""
from __future__ import annotations

import hashlib
import json
import uuid

from . import catalog
from .config import Config

STOP_MAP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use",
            "function_call": "tool_use", "content_filter": "end_turn"}


def resolve_deployment(model: str, cfg: Config) -> str:
    """Map the model name Claude Code sends to an Azure deployment name."""
    if model in cfg.selected or model in cfg.roles.values():
        return model
    low = model.lower()
    for role in ("opus", "haiku", "sonnet"):
        if role in low and cfg.roles.get(role):
            return cfg.roles[role]
    return cfg.roles.get("sonnet") or (cfg.selected[0] if cfg.selected else model)


def _cache_key(deployment: str, body: dict) -> str:
    """Stable key per (deployment, system, tools) to pin Azure's prompt-cache shard."""
    h = hashlib.sha256()
    h.update(deployment.encode("utf-8"))
    h.update(_text_of(body.get("system") or "").encode("utf-8"))
    for t in body.get("tools") or []:
        h.update(t.get("name", "").encode("utf-8"))
    return "proxyllm-" + h.hexdigest()[:24]


def cache_options(deployment: str) -> dict | None:
    """GPT-6 on Azure Foundry supports extended 12h prompt cache TTL."""
    if deployment.lower().startswith("gpt-6"):
        return {"ttl": "12h"}
    return None


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if b.get("type") == "text")


def request_to_openai(body: dict, deployment: str) -> dict:
    msgs: list[dict] = []
    system = body.get("system")
    if system:
        msgs.append({"role": "system", "content": _text_of(system)})

    for m in body.get("messages", []):
        content = m["content"]
        if isinstance(content, str):
            msgs.append({"role": m["role"], "content": content})
            continue
        if m["role"] == "assistant":
            text = _text_of(content)
            calls = [
                {"id": b["id"], "type": "function",
                 "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}), sort_keys=True)}}
                for b in content if b.get("type") == "tool_use"
            ]
            out: dict = {"role": "assistant", "content": text or None}
            if calls:
                out["tool_calls"] = calls
            if text or calls:
                msgs.append(out)
            continue
        # user turn: tool_results first (OpenAI needs them right after the tool_calls)
        parts: list[dict] = []
        for b in content:
            t = b.get("type")
            if t == "tool_result":
                res = b.get("content", "")
                res = _text_of(res) if not isinstance(res, str) else res
                if b.get("is_error"):
                    res = "[error] " + res
                msgs.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": res or ""})
            elif t == "text":
                parts.append({"type": "text", "text": b.get("text", "")})
            elif t == "image":
                src = b.get("source", {})
                url = src.get("url") if src.get("type") == "url" else \
                    f"data:{src.get('media_type')};base64,{src.get('data')}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
        if parts:
            msgs.append({"role": "user",
                         "content": parts if any(p["type"] != "text" for p in parts)
                         else "\n".join(p["text"] for p in parts)})

    info = catalog.lookup(deployment)
    out: dict = {"messages": msgs, "prompt_cache_key": _cache_key(deployment, body)}
    if opts := cache_options(deployment):
        out["prompt_cache_options"] = opts
    mt = body.get("max_tokens")
    if mt:
        cap = info.get("max_output")
        out["max_completion_tokens"] = min(mt, cap) if cap else mt
    if not info.get("reasoning"):  # reasoning models reject sampling params
        for k in ("temperature", "top_p"):
            if body.get(k) is not None:
                out[k] = body[k]
    if body.get("stop_sequences"):
        out["stop"] = body["stop_sequences"][:4]

    tools = body.get("tools")
    if tools:
        out["tools"] = [
            {"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}}
            for t in tools
        ]
        tc = body.get("tool_choice") or {}
        kind = tc.get("type")
        if kind == "any":
            out["tool_choice"] = "required"
        elif kind == "none":
            out["tool_choice"] = "none"
        elif kind == "tool":
            out["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
    return out


def response_to_anthropic(resp: dict, model: str) -> dict:
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content: list[dict] = []
    if msg.get("content"):
        content.append({"type": "text", "text": msg["content"]})
    for tc in msg.get("tool_calls") or []:
        try:
            args = json.loads(tc["function"].get("arguments") or "{}")
        except ValueError:
            args = {}
        content.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": args})
    if not content:
        content.append({"type": "text", "text": ""})
    u = resp.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    prompt_tok = u.get("prompt_tokens", 0)
    return {
        "id": "msg_" + uuid.uuid4().hex[:24],
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": STOP_MAP.get(choice.get("finish_reason"), "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": max(0, prompt_tok - cached),
            "output_tokens": u.get("completion_tokens", 0),
            "cache_read_input_tokens": cached,
        },
    }


def error_body(status: int, message: str) -> dict:
    kind = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
            404: "not_found_error", 429: "rate_limit_error"}.get(status, "api_error")
    return {"type": "error", "error": {"type": kind, "message": message}}
