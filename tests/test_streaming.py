import asyncio
import json

import httpx
import respx

from proxyllm import config
from proxyllm.server import create_app
from proxyllm.streaming import StreamTranslator

EP = "https://x.openai.azure.com"


def events(chunks):
    st = StreamTranslator("m")
    out = []
    for c in chunks:
        out += st.feed(c)
    out += st.finish()
    parsed = []
    for e in out:
        ev, data = e.strip().split("\n", 1)
        parsed.append((ev[7:], json.loads(data[6:])))
    return parsed


def test_text_stream():
    ev = events([
        {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    ])
    names = [e[0] for e in ev]
    assert names == ["message_start", "content_block_start", "content_block_delta", "content_block_delta",
                     "content_block_stop", "message_delta", "message_stop"]
    assert ev[-2][1]["delta"]["stop_reason"] == "end_turn"
    assert ev[-2][1]["usage"] == {"input_tokens": 5, "output_tokens": 2, "cache_read_input_tokens": 0}


def test_tool_stream_after_text():
    ev = events([
        {"choices": [{"delta": {"content": "ok"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "ls", "arguments": ""}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"a":'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '1}'}}]},
                      "finish_reason": "tool_calls"}]},
    ])
    starts = [e[1] for e in ev if e[0] == "content_block_start"]
    assert [s["index"] for s in starts] == [0, 1]
    assert starts[1]["content_block"]["name"] == "ls"
    args = "".join(e[1]["delta"]["partial_json"] for e in ev if e[1].get("delta", {}).get("type") == "input_json_delta")
    assert json.loads(args) == {"a": 1}
    assert [e[0] for e in ev].count("content_block_stop") == 2
    assert ev[-2][1]["delta"]["stop_reason"] == "tool_use"


@respx.mock
def test_endpoint_stream(tmp_path, monkeypatch):
    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))
    config.save(config.Config(endpoint=EP, api_key="k", roles={"sonnet": "d"}, selected=["d"]))
    sse_body = ('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                'data: [DONE]\n\n')
    route = respx.post(f"{EP}/openai/deployments/d/chat/completions").mock(
        return_value=httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"}))

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://t") as c:
            return await c.post("/v1/messages", json={"model": "claude-sonnet", "stream": True, "max_tokens": 5,
                                                      "messages": [{"role": "user", "content": "x"}]})
    r = asyncio.run(go())
    assert r.status_code == 200 and "event: message_stop" in r.text and '"text": "hi"' in r.text
    sent = json.loads(route.calls[0].request.content)
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}


def test_count_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://t") as c:
            return await c.post("/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": "a" * 400}]})
    assert asyncio.run(go()).json()["input_tokens"] >= 100


@respx.mock
def test_claude_passthrough_fallback_base(tmp_path, monkeypatch):
    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))
    config.save(config.Config(endpoint=EP, api_key="k", roles={"sonnet": "claude-sonnet-5-5"},
                              selected=["claude-sonnet-5-5"]))
    first = respx.post("https://x.services.ai.azure.com/anthropic/v1/messages").mock(return_value=httpx.Response(404))
    second = respx.post(f"{EP}/anthropic/v1/messages").mock(
        return_value=httpx.Response(200, json={"type": "message", "content": [{"type": "text", "text": "hi"}]}))

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://t") as c:
            return await c.post("/v1/messages", json={"model": "claude-sonnet-4", "max_tokens": 5,
                                                      "messages": [{"role": "user", "content": "x"}]})
    r = asyncio.run(go())
    assert r.status_code == 200 and r.json()["content"][0]["text"] == "hi"
    assert first.called and second.called
    sent = json.loads(second.calls[0].request.content)
    assert sent["model"] == "claude-sonnet-5-5"
    assert second.calls[0].request.headers["x-api-key"] == "k"
