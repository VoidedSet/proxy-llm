"""FastAPI app exposing the Anthropic API surface Claude Code needs."""
from __future__ import annotations

import json

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import config as cfgmod
from . import translate as tr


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

    @app.post("/v1/messages")
    async def messages(request: Request):
        cfg = cfgmod.load()  # re-read each call: `proxyllm select` takes effect live
        body = await request.json()
        deployment = tr.resolve_deployment(body.get("model", ""), cfg)
        oai = tr.request_to_openai(body, deployment)
        url, params, headers = upstream(cfg, deployment)
        try:
            r = await http.post(url, params=params, headers=headers, json=oai)
        except httpx.HTTPError as e:
            return JSONResponse(tr.error_body(502, f"upstream connection error: {e}"), status_code=502)
        if r.status_code != 200:
            try:
                msg = r.json().get("error", {}).get("message", r.text)
            except ValueError:
                msg = r.text
            return JSONResponse(tr.error_body(r.status_code, msg), status_code=r.status_code)
        return JSONResponse(tr.response_to_anthropic(r.json(), body.get("model", deployment)))

    return app
