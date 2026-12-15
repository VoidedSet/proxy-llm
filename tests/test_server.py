import json

import httpx
import respx
import asyncio

from proxyllm import config, translate as tr
from proxyllm.server import create_app

EP = "https://x.openai.azure.com"


def setup_cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))
    config.save(config.Config(endpoint=EP, api_key="k", roles={"sonnet": "gpt-5-luna", "haiku": "gpt-5-terra"},
                              selected=["gpt-5-luna", "gpt-5-terra"]))


def test_resolve():
    c = config.Config(roles={"sonnet": "a", "haiku": "b", "opus": "c"}, selected=["a", "b", "c"])
    assert tr.resolve_deployment("claude-3-5-haiku-latest", c) == "b"
    assert tr.resolve_deployment("claude-opus-4", c) == "c"
    assert tr.resolve_deployment("c", c) == "c"
    assert tr.resolve_deployment("weird", c) == "a"


def test_request_text_and_system():
    out = tr.request_to_openai({"model": "m", "max_tokens": 50, "system": [{"type": "text", "text": "sys"}],
                                "messages": [{"role": "user", "content": "hi"}], "temperature": 0.3}, "gpt-4o")
    assert out["messages"][0] == {"role": "system", "content": "sys"}
    assert out["max_completion_tokens"] == 50 and out["temperature"] == 0.3


def test_reasoning_drops_temperature_and_clamps():
    out = tr.request_to_openai({"max_tokens": 999999, "temperature": 1,
                                "messages": [{"role": "user", "content": "x"}]}, "gpt-5-luna")
    assert "temperature" not in out and out["max_completion_tokens"] == 128_000


def test_tools_roundtrip():
    body = {"tools": [{"name": "ls", "description": "d", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                                  {"type": "tool_use", "id": "t1", "name": "ls", "input": {"a": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "files"},
                                             {"type": "text", "text": "next"}]}]}
    out = tr.request_to_openai(body, "gpt-4o")
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["user", "assistant", "tool", "user"]
    assert out["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert out["tool_choice"] == "required" and out["tools"][0]["function"]["name"] == "ls"


def test_image_block():
    out = tr.request_to_openai({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "see"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}}]}]}, "gpt-4o")
    assert out["messages"][0]["content"][1]["image_url"]["url"] == "data:image/png;base64,AAA"


def test_response_tool_call():
    r = tr.response_to_anthropic({"choices": [{"finish_reason": "tool_calls", "message": {
        "content": None, "tool_calls": [{"id": "c1", "function": {"name": "ls", "arguments": '{"x":1}'}}]}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4}}, "m")
    assert r["stop_reason"] == "tool_use" and r["content"][0]["input"] == {"x": 1}
    assert r["usage"] == {"input_tokens": 3, "output_tokens": 4, "cache_read_input_tokens": 0}


@respx.mock
def test_endpoint_nonstream(tmp_path, monkeypatch):
    setup_cfg(tmp_path, monkeypatch)
    route = respx.post(f"{EP}/openai/deployments/gpt-5-terra/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "yo"}}],
                                               "usage": {"prompt_tokens": 1, "completion_tokens": 1}}))
    r = post("/v1/messages", json={"model": "claude-haiku-x", "max_tokens": 10,
                                     "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.json()["content"][0]["text"] == "yo"
    assert route.calls[0].request.headers["api-key"] == "k"


@respx.mock
def test_endpoint_error_mapping(tmp_path, monkeypatch):
    setup_cfg(tmp_path, monkeypatch)
    respx.post(f"{EP}/openai/deployments/gpt-5-luna/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down"}}))
    r = post("/v1/messages", json={"model": "claude-sonnet", "max_tokens": 5,
                                                            "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 429 and r.json()["error"]["type"] == "rate_limit_error"


def post(path, **kw):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://t") as c:
            return await c.post(path, **kw)
    return asyncio.run(go())


@respx.mock
def test_reasoning_effort_none_retry_with_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))
    config.save(config.Config(endpoint=EP, api_key="k", roles={"opus": "gpt-6.1-sol"}, selected=["gpt-6.1-sol"]))
    route = respx.post(f"{EP}/openai/deployments/gpt-6.1-sol/chat/completions").mock(
        side_effect=[
            httpx.Response(400, json={"error": {"message": "Function tools with reasoning_effort are not supported"}}),
            httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                                      "usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
        ]
    )
    r = post("/v1/messages", json={"model": "claude-opus-4", "max_tokens": 10,
                                   "tools": [{"name": "ls", "input_schema": {"type": "object"}}],
                                   "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.json()["content"][0]["text"] == "ok"
    assert len(route.calls) == 2
    assert json.loads(route.calls[1].request.content)["reasoning_effort"] == "none"


def test_cached_tokens_mapping():
    r = tr.response_to_anthropic({
        "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 800}},
    }, "m")
    assert r["usage"] == {"input_tokens": 200, "output_tokens": 20, "cache_read_input_tokens": 800}


@respx.mock
def test_prompt_cache_key_sent_and_fallback(tmp_path, monkeypatch):
    setup_cfg(tmp_path, monkeypatch)
    route = respx.post(f"{EP}/openai/deployments/gpt-5-luna/chat/completions").mock(
        side_effect=[
            httpx.Response(400, json={"error": {"message": "Extra inputs are not permitted: prompt_cache_key"}}),
            httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                                      "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
        ]
    )
    r = post("/v1/messages", json={"model": "claude-sonnet", "max_tokens": 5, "system": "sys",
                                   "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and len(route.calls) == 2
    assert "prompt_cache_key" in json.loads(route.calls[0].request.content)
    assert "prompt_cache_key" not in json.loads(route.calls[1].request.content)


def test_gpt6_ttl_12h():
    assert tr.request_to_openai({"messages": [{"role": "user", "content": "hi"}]}, "gpt-6-luna")["prompt_cache_options"] == {"ttl": "12h"}
    assert "prompt_cache_options" not in tr.request_to_openai({"messages": [{"role": "user", "content": "hi"}]}, "gpt-5.6-terra")


@respx.mock
def test_prompt_cache_options_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))
    config.save(config.Config(endpoint=EP, api_key="k", roles={"sonnet": "gpt-6-luna"}, selected=["gpt-6-luna"]))
    route = respx.post(f"{EP}/openai/deployments/gpt-6-luna/chat/completions").mock(
        side_effect=[
            httpx.Response(400, json={"error": {"message": "Extra inputs are not permitted: prompt_cache_options"}}),
            httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                                      "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
        ]
    )
    r = post("/v1/messages", json={"model": "claude-sonnet", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and len(route.calls) == 2
    assert json.loads(route.calls[0].request.content)["prompt_cache_options"] == {"ttl": "12h"}
    assert "prompt_cache_options" not in json.loads(route.calls[1].request.content)
