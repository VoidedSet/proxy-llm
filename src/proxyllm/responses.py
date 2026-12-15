"""Anthropic Messages <-> OpenAI / Azure Responses API translation."""
from __future__ import annotations

import json
import uuid

from . import catalog
from .streaming import sse
from .translate import _cache_key, _text_of, cache_options


def request_to_responses(body: dict, deployment: str) -> dict:
    items: list[dict] = []
    for m in body.get("messages", []):
        content = m["content"]
        if isinstance(content, str):
            items.append({"role": m["role"], "content": content})
            continue
        if m["role"] == "assistant":
            text = _text_of(content)
            if text:
                items.append({"role": "assistant", "content": text})
            for b in content:
                if b.get("type") == "tool_use":
                    items.append({
                        "type": "function_call",
                        "call_id": b["id"],
                        "name": b["name"],
                        "arguments": json.dumps(b.get("input", {}), sort_keys=True),
                    })
            continue
        parts: list[dict] = []
        for b in content:
            t = b.get("type")
            if t == "tool_result":
                res = b.get("content", "")
                res = _text_of(res) if not isinstance(res, str) else res
                if b.get("is_error"):
                    res = "[error] " + res
                items.append({"type": "function_call_output", "call_id": b["tool_use_id"], "output": res or ""})
            elif t == "text":
                parts.append({"type": "input_text", "text": b.get("text", "")})
            elif t == "image":
                src = b.get("source", {})
                url = src.get("url") if src.get("type") == "url" else \
                    f"data:{src.get('media_type')};base64,{src.get('data')}"
                parts.append({"type": "input_image", "image_url": url})
        if parts:
            items.append({"role": "user", "content": parts})

    out: dict = {"model": deployment, "input": items, "prompt_cache_key": _cache_key(deployment, body)}
    if opts := cache_options(deployment):
        out["prompt_cache_options"] = opts
    if body.get("system"):
        out["instructions"] = _text_of(body["system"])
    mt = body.get("max_tokens")
    if mt:
        cap = catalog.lookup(deployment).get("max_output")
        out["max_output_tokens"] = min(mt, cap) if cap else mt
    tools = body.get("tools")
    if tools:
        out["tools"] = [
            {"type": "function", "name": t["name"], "description": t.get("description", ""),
             "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}
            for t in tools
        ]
        tc = body.get("tool_choice") or {}
        kind = tc.get("type")
        if kind == "any":
            out["tool_choice"] = "required"
        elif kind == "none":
            out["tool_choice"] = "none"
        elif kind == "tool":
            out["tool_choice"] = {"type": "function", "name": tc["name"]}
    return out


def responses_to_anthropic(resp: dict, model: str) -> dict:
    content: list[dict] = []
    has_tool = False
    for item in resp.get("output") or []:
        t = item.get("type")
        if t == "message":
            for c in item.get("content") or []:
                if c.get("type") == "output_text" and c.get("text"):
                    content.append({"type": "text", "text": c["text"]})
        elif t == "function_call":
            has_tool = True
            try:
                args = json.loads(item.get("arguments") or "{}")
            except ValueError:
                args = {}
            content.append({"type": "tool_use", "id": item.get("call_id") or item.get("id", ""),
                            "name": item.get("name", ""), "input": args})
    if not content:
        content.append({"type": "text", "text": ""})
    reason = (resp.get("incomplete_details") or {}).get("reason")
    stop = "tool_use" if has_tool else ("max_tokens" if reason == "max_output_tokens" else "end_turn")
    u = resp.get("usage") or {}
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    in_tok = u.get("input_tokens", 0)
    return {
        "id": "msg_" + uuid.uuid4().hex[:24],
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {
            "input_tokens": max(0, in_tok - cached),
            "output_tokens": u.get("output_tokens", 0),
            "cache_read_input_tokens": cached,
        },
    }


class ResponsesStreamTranslator:
    def __init__(self, model: str):
        self.model = model
        self.started = False
        self.block = -1
        self.items: dict[str, int] = {}
        self.has_tool = False
        self.incomplete_reason: str | None = None
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.finished = False

    def _start(self) -> list[str]:
        if self.started:
            return []
        self.started = True
        return [sse("message_start", {"type": "message_start", "message": {
            "id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant",
            "model": self.model, "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}}})]

    def feed(self, event: str, data: dict) -> list[str]:
        out = self._start()
        if event == "response.output_item.added":
            item = data.get("item") or {}
            t = item.get("type")
            iid = item.get("id") or str(self.block + 1)
            if t == "message":
                self.block += 1
                self.items[iid] = self.block
                out.append(sse("content_block_start", {"type": "content_block_start", "index": self.block,
                                                       "content_block": {"type": "text", "text": ""}}))
            elif t == "function_call":
                self.block += 1
                self.has_tool = True
                self.items[iid] = self.block
                out.append(sse("content_block_start", {
                    "type": "content_block_start", "index": self.block,
                    "content_block": {"type": "tool_use", "id": item.get("call_id") or iid,
                                      "name": item.get("name", ""), "input": {}}}))
        elif event == "response.output_text.delta":
            idx = self.items.get(data.get("item_id", ""), self.block)
            if idx >= 0 and data.get("delta"):
                out.append(sse("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                       "delta": {"type": "text_delta", "text": data["delta"]}}))
        elif event == "response.function_call_arguments.delta":
            idx = self.items.get(data.get("item_id", ""), self.block)
            if idx >= 0 and data.get("delta"):
                out.append(sse("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                       "delta": {"type": "input_json_delta", "partial_json": data["delta"]}}))
        elif event == "response.output_item.done":
            item = data.get("item") or {}
            idx = self.items.get(item.get("id", ""))
            if idx is not None:
                out.append(sse("content_block_stop", {"type": "content_block_stop", "index": idx}))
        elif event in ("response.completed", "response.incomplete"):
            resp = data.get("response") or {}
            u = resp.get("usage") or {}
            self.input_tokens = u.get("input_tokens", self.input_tokens)
            self.output_tokens = u.get("output_tokens", self.output_tokens)
            self.cached_tokens = (u.get("input_tokens_details") or {}).get("cached_tokens", self.cached_tokens)
            self.incomplete_reason = (resp.get("incomplete_details") or {}).get("reason")
        return out

    def finish(self) -> list[str]:
        if self.finished:
            return []
        self.finished = True
        out = self._start()
        stop = "tool_use" if self.has_tool else ("max_tokens" if self.incomplete_reason == "max_output_tokens" else "end_turn")
        out.append(sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {
                "input_tokens": max(0, self.input_tokens - self.cached_tokens),
                "output_tokens": self.output_tokens,
                "cache_read_input_tokens": self.cached_tokens,
            }}))
        out.append(sse("message_stop", {"type": "message_stop"}))
        return out
