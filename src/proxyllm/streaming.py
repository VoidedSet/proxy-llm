"""OpenAI chat-completions SSE chunks -> Anthropic Messages SSE events."""
from __future__ import annotations

import json
import uuid

from .translate import STOP_MAP


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


class StreamTranslator:
    def __init__(self, model: str):
        self.model = model
        self.started = False
        self.block = -1            # current anthropic block index
        self.kind: str | None = None  # 'text' | 'tool' | None
        self.tool_blocks: dict[int, int] = {}  # openai tool idx -> anthropic block idx
        self.finish_reason: str | None = None
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0

    def _start(self) -> list[str]:
        if self.started:
            return []
        self.started = True
        return [sse("message_start", {"type": "message_start", "message": {
            "id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant",
            "model": self.model, "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}}})]

    def _close(self) -> list[str]:
        if self.kind is None:
            return []
        self.kind = None
        return [sse("content_block_stop", {"type": "content_block_stop", "index": self.block})]

    def feed(self, chunk: dict) -> list[str]:
        out = self._start()
        u = chunk.get("usage")
        if u:
            self.input_tokens = u.get("prompt_tokens", self.input_tokens)
            self.output_tokens = u.get("completion_tokens", self.output_tokens)
            self.cached_tokens = (u.get("prompt_tokens_details") or {}).get("cached_tokens", self.cached_tokens)
        for ch in chunk.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                if self.kind != "text":
                    out += self._close()
                    self.block += 1
                    self.kind = "text"
                    out.append(sse("content_block_start", {"type": "content_block_start", "index": self.block,
                                                           "content_block": {"type": "text", "text": ""}}))
                out.append(sse("content_block_delta", {"type": "content_block_delta", "index": self.block,
                                                       "delta": {"type": "text_delta", "text": d["content"]}}))
            for tc in d.get("tool_calls") or []:
                idx = tc.get("index", 0)
                fn = tc.get("function") or {}
                if idx not in self.tool_blocks:
                    out += self._close()
                    self.block += 1
                    self.kind = "tool"
                    self.tool_blocks[idx] = self.block
                    out.append(sse("content_block_start", {
                        "type": "content_block_start", "index": self.block,
                        "content_block": {"type": "tool_use", "id": tc.get("id") or "call_" + uuid.uuid4().hex[:16],
                                          "name": fn.get("name", ""), "input": {}}}))
                if fn.get("arguments"):
                    out.append(sse("content_block_delta", {
                        "type": "content_block_delta", "index": self.tool_blocks[idx],
                        "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]}}))
            if ch.get("finish_reason"):
                self.finish_reason = ch["finish_reason"]
        return out

    def finish(self) -> list[str]:
        out = self._start() + self._close()
        out.append(sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": STOP_MAP.get(self.finish_reason, "end_turn"), "stop_sequence": None},
            "usage": {
                "input_tokens": max(0, self.input_tokens - self.cached_tokens),
                "output_tokens": self.output_tokens,
                "cache_read_input_tokens": self.cached_tokens,
            }}))
        out.append(sse("message_stop", {"type": "message_stop"}))
        return out
