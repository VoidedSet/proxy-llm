import asyncio
import json

import httpx
import respx

from proxyllm import config, responses as respmod
from proxyllm.server import create_app

EP = "https://x.openai.azure.com"


def test_request_to_responses_tools():
    body = {
        "system": "be brief",
        "max_tokens": 50,
        "tools": [{"name": "ls", "description": "list", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "any"},
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "ls", "input": {"a": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]},
        ],
    }
    out = respmod.request_to_responses(body, "gpt-6.1-sol")
    assert out["model"] == "gpt-6.1-sol" and out["instructions"] == "be brief"
    assert out["tools"][0]["name"] == "ls" and out["tool_choice"] == "required"
    types = [i.get("type") or i.get("role") for i in out["input"]]
    assert types == ["user", "function_call", "function_call_output"]


def test_responses_stream_translator():
    st = respmod.ResponsesStreamTranslator("m")
    evs = []
    evs += st.feed("response.output_item.added", {"item": {"type": "message", "id": "m1"}})
    evs += st.feed("response.output_text.delta", {"item_id": "m1", "delta": "hi"})
    evs += st.feed("response.output_item.done", {"item": {"type": "message", "id": "m1"}})
    evs += st.feed("response.completed", {"response": {"usage": {"input_tokens": 2, "output_tokens": 3}}})
    evs += st.finish()
    text = "".join(evs)
    assert "event: message_start" in text and '"text": "hi"' in text and "event: message_stop" in text
    assert st.input_tokens == 2 and st.output_tokens == 3


@respx.mock
def test_fallback_to_responses_when_none_unsupported(tmp_path, monkeypatch):
    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))
    config.save(config.Config(endpoint=EP, api_key="k", roles={"opus": "gpt-6.1-sol"}, selected=["gpt-6.1-sol"]))
    respx.post(f"{EP}/openai/deployments/gpt-6.1-sol/chat/completions").mock(
        side_effect=[
            httpx.Response(400, json={"error": {"message": "Function tools with reasoning_effort are not supported. To use /v1/responses"}}),
            httpx.Response(400, json={"error": {"message": "Unsupported value: 'reasoning_effort' does not support 'none'"}}),
        ]
    )
    resp_route = respx.post(f"{EP}/openai/responses").mock(
        return_value=httpx.Response(200, json={
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "hello from responses"}]}],
            "usage": {"input_tokens": 4, "output_tokens": 5},
        })
    )

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://t") as c:
            return await c.post("/v1/messages", json={
                "model": "claude-opus-4", "max_tokens": 10,
                "tools": [{"name": "ls", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "hi"}],
            })

    r = asyncio.run(go())
    assert r.status_code == 200 and r.json()["content"][0]["text"] == "hello from responses"
    assert resp_route.called
