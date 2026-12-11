"""FastAPI app exposing the Anthropic API surface Claude Code needs."""
from __future__ import annotations

import json

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import config as cfgmod
from . import translate as tr
from . import usage
from .streaming import StreamTranslator, sse


def create_app() -> FastAPI:
    app = FastAPI(title="proxyllm")
    http = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=15))

    def upstream(cfg, deployment):
        return (f"{cfg.endpoint}/openai/deployments/{deployment}/chat/completions",
                {"api-version": cfg.api_version}, {"api-key": cfg.effective_key()})

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/v1/models")
    async def list_models():
        cfg = cfgmod.load()
        ids = sorted(set(cfg.selected) | set(cfg.roles.values()))
        return {"data": [{"type": "model", "id": i, "display_name": i} for i in ids],
                "has_more": False, "first_id": ids[0] if ids else None, "last_id": ids[-1] if ids else None}

    def _err(r_status: int, raw: bytes):
        try:
            msg = json.loads(raw).get("error", {}).get("message", raw.decode(errors="replace"))
        except ValueError:
            msg = raw.decode(errors="replace")
        return JSONResponse(tr.error_body(r_status, msg), status_code=r_status)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        # Azure has no tokenizer endpoint; ~4 chars/token estimate is enough for Claude Code.
        body = await request.json()
        chars = len(json.dumps(body.get("messages", []))) + len(json.dumps(body.get("system", ""))) \
            + len(json.dumps(body.get("tools", [])))
        return {"input_tokens": max(1, chars // 4)}

    @app.post("/v1/messages")
    async def messages(request: Request):
        cfg = cfgmod.load()  # re-read each call: `proxyllm select` takes effect live
        body = await request.json()
        model = body.get("model", "")
        deployment = tr.resolve_deployment(model, cfg)
        oai = tr.request_to_openai(body, deployment)
        url, params, headers = upstream(cfg, deployment)

        if not body.get("stream"):
            try:
                r = await http.post(url, params=params, headers=headers, json=oai)
            except httpx.HTTPError as e:
                return JSONResponse(tr.error_body(502, f"upstream connection error: {e}"), status_code=502)
            if r.status_code != 200:
                usage.record(deployment, 0, 0, r.status_code, r.headers)
                return _err(r.status_code, r.content)
            resp = tr.response_to_anthropic(r.json(), model or deployment)
            usage.record(deployment, resp["usage"]["input_tokens"], resp["usage"]["output_tokens"], 200, r.headers)
            return JSONResponse(resp)

        oai["stream"] = True
        oai["stream_options"] = {"include_usage": True}
        req = http.build_request("POST", url, params=params, headers=headers, json=oai)
        try:
            r = await http.send(req, stream=True)
        except httpx.HTTPError as e:
            return JSONResponse(tr.error_body(502, f"upstream connection error: {e}"), status_code=502)
        if r.status_code != 200:
            raw = await r.aread()
            await r.aclose()
            usage.record(deployment, 0, 0, r.status_code, r.headers)
            return _err(r.status_code, raw)

        async def gen():
            st = StreamTranslator(model or deployment)
            try:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    for ev in st.feed(chunk):
                        yield ev
                for ev in st.finish():
                    yield ev
                usage.record(deployment, st.input_tokens, st.output_tokens, 200, r.headers)
            except httpx.HTTPError as e:
                yield sse("error", tr.error_body(502, f"upstream stream error: {e}"))
            finally:
                await r.aclose()

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
