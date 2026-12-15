"""FastAPI app exposing the Anthropic API surface Claude Code needs."""
from __future__ import annotations

import json

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import config as cfgmod
from . import responses as respmod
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

    working_base: dict[str, str] = {}
    no_reasoning_tools: set[str] = set()
    use_responses: set[str] = set()
    no_cache_key: set[str] = set()
    no_cache_options: set[str] = set()

    def strip_cache_params(payload: dict, deployment: str) -> None:
        if deployment in no_cache_key:
            payload.pop("prompt_cache_key", None)
        if deployment in no_cache_options:
            payload.pop("prompt_cache_options", None)

    def handle_cache_400(raw: bytes, payload: dict, deployment: str) -> bool:
        changed = False
        if b"prompt_cache_options" in raw and "prompt_cache_options" in payload:
            no_cache_options.add(deployment)
            payload.pop("prompt_cache_options", None)
            changed = True
        if b"prompt_cache_key" in raw and "prompt_cache_key" in payload:
            no_cache_key.add(deployment)
            payload.pop("prompt_cache_key", None)
            changed = True
        return changed

    def anthropic_bases(cfg) -> list[str]:
        if cfg.anthropic_base_url:
            return [cfg.anthropic_base_url.rstrip("/")]
        if working_base.get(cfg.endpoint):
            return [working_base[cfg.endpoint]]
        host = cfg.endpoint.replace(".openai.azure.com", ".services.ai.azure.com")
        return [host + "/anthropic", cfg.endpoint + "/anthropic"]

    async def passthrough(request: Request, cfg, body: dict, deployment: str):
        """Claude deployments already speak the Anthropic API: forward as-is."""
        body = {**body, "model": deployment}
        key = cfg.effective_key()
        headers = {"x-api-key": key, "api-key": key, "content-type": "application/json",
                   "anthropic-version": request.headers.get("anthropic-version", "2023-06-01")}
        if request.headers.get("anthropic-beta"):
            headers["anthropic-beta"] = request.headers["anthropic-beta"]
        bases = anthropic_bases(cfg)
        r = None
        for i, base in enumerate(bases):
            try:
                r = await http.send(http.build_request("POST", f"{base}/v1/messages", headers=headers, json=body),
                                    stream=True)
            except httpx.HTTPError as e:
                if i == len(bases) - 1:
                    return JSONResponse(tr.error_body(502, f"upstream connection error: {e}"), status_code=502)
                continue
            if r.status_code == 404 and i < len(bases) - 1:
                await r.aclose()
                continue
            if r.status_code == 200:
                working_base[cfg.endpoint] = base
            break
        usage.record(deployment, 0, 0, r.status_code, r.headers)

        async def gen():
            try:
                async for chunk in r.aiter_raw():
                    yield chunk
            finally:
                await r.aclose()

        return StreamingResponse(gen(), status_code=r.status_code,
                                 media_type=r.headers.get("content-type", "application/json"))

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        # Azure has no tokenizer endpoint; ~4 chars/token estimate is enough for Claude Code.
        body = await request.json()
        chars = len(json.dumps(body.get("messages", []))) + len(json.dumps(body.get("system", ""))) \
            + len(json.dumps(body.get("tools", [])))
        return {"input_tokens": max(1, chars // 4)}

    async def call_responses(cfg, body: dict, model: str, deployment: str, stream: bool):
        payload = respmod.request_to_responses(body, deployment)
        strip_cache_params(payload, deployment)
        if stream:
            payload["stream"] = True
        headers = {"api-key": cfg.effective_key(), "content-type": "application/json"}
        targets = [
            (f"{cfg.endpoint}/openai/responses", {"api-version": cfg.api_version}),
            (f"{cfg.endpoint}/openai/v1/responses", {}),
        ]

        async def send_resp():
            last = None
            for i, (u, p) in enumerate(targets):
                try:
                    last = await (http.send(http.build_request("POST", u, params=p, headers=headers, json=payload), stream=True)
                                  if stream else http.post(u, params=p, headers=headers, json=payload))
                except httpx.HTTPError as e:
                    if i == len(targets) - 1:
                        raise e
                    continue
                if last.status_code == 404 and i < len(targets) - 1:
                    if stream:
                        await last.aclose()
                    continue
                break
            return last

        try:
            r = await send_resp()
        except httpx.HTTPError as e:
            return JSONResponse(tr.error_body(502, f"upstream connection error: {e}"), status_code=502)

        if r.status_code == 400 and ("prompt_cache_key" in payload or "prompt_cache_options" in payload):
            raw = (await r.aread()) if stream else r.content
            if handle_cache_400(raw, payload, deployment):
                if stream:
                    await r.aclose()
                try:
                    r = await send_resp()
                except httpx.HTTPError as e:
                    return JSONResponse(tr.error_body(502, f"upstream connection error: {e}"), status_code=502)
            elif stream:
                await r.aclose()
                usage.record(deployment, 0, 0, 400, r.headers)
                return _err(400, raw)

        if not stream:
            if r.status_code != 200:
                usage.record(deployment, 0, 0, r.status_code, r.headers)
                return _err(r.status_code, r.content)
            out = respmod.responses_to_anthropic(r.json(), model or deployment)
            usage.record(deployment, out["usage"]["input_tokens"], out["usage"]["output_tokens"], 200,
                         r.headers, cache_read=out["usage"].get("cache_read_input_tokens", 0))
            return JSONResponse(out)
        if r.status_code != 200:
            raw = await r.aread()
            await r.aclose()
            usage.record(deployment, 0, 0, r.status_code, r.headers)
            return _err(r.status_code, raw)

        async def rgen():
            st = respmod.ResponsesStreamTranslator(model or deployment)
            ev_name = ""
            try:
                async for line in r.aiter_lines():
                    if line.startswith("event:"):
                        ev_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data_s = line[5:].strip()
                        if data_s == "[DONE]":
                            break
                        try:
                            data = json.loads(data_s)
                        except ValueError:
                            continue
                        for ev in st.feed(ev_name or data.get("type", ""), data):
                            yield ev
                for ev in st.finish():
                    yield ev
                usage.record(deployment, max(0, st.input_tokens - st.cached_tokens), st.output_tokens, 200,
                             r.headers, cache_read=st.cached_tokens)
            except httpx.HTTPError as e:
                yield sse("error", tr.error_body(502, f"upstream stream error: {e}"))
            finally:
                await r.aclose()

        return StreamingResponse(rgen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/messages")
    async def messages(request: Request):
        cfg = cfgmod.load()  # re-read each call: `proxyllm select` takes effect live
        body = await request.json()
        model = body.get("model", "")
        deployment = tr.resolve_deployment(model, cfg)
        if deployment.lower().startswith("claude"):
            return await passthrough(request, cfg, body, deployment)
        stream = bool(body.get("stream"))
        if deployment in use_responses:
            return await call_responses(cfg, body, model, deployment, stream)
        oai = tr.request_to_openai(body, deployment)
        strip_cache_params(oai, deployment)
        if deployment in no_reasoning_tools and oai.get("tools"):
            oai["reasoning_effort"] = "none"
        url, params, headers = upstream(cfg, deployment)
        if stream:
            oai["stream"] = True
            oai["stream_options"] = {"include_usage": True}

        async def send_once():
            if not stream:
                return await http.post(url, params=params, headers=headers, json=oai)
            return await http.send(http.build_request("POST", url, params=params, headers=headers, json=oai), stream=True)

        try:
            r = await send_once()
        except httpx.HTTPError as e:
            return JSONResponse(tr.error_body(502, f"upstream connection error: {e}"), status_code=502)

        if r.status_code == 400 and ("prompt_cache_key" in oai or "prompt_cache_options" in oai):
            raw_ck = (await r.aread()) if stream else r.content
            if handle_cache_400(raw_ck, oai, deployment):
                if stream:
                    await r.aclose()
                try:
                    r = await send_once()
                except httpx.HTTPError as e:
                    return JSONResponse(tr.error_body(502, f"upstream connection error: {e}"), status_code=502)
            elif stream and not (oai.get("tools") and b"reasoning_effort" in raw_ck):
                await r.aclose()
                usage.record(deployment, 0, 0, 400, r.headers)
                return _err(400, raw_ck)

        if r.status_code == 400 and oai.get("tools"):
            raw = (await r.aread()) if stream else r.content
            if b"reasoning_effort" in raw:
                if stream:
                    await r.aclose()
                if b"does not support 'none'" in raw:
                    use_responses.add(deployment)
                    return await call_responses(cfg, body, model, deployment, stream)
                no_reasoning_tools.add(deployment)
                oai["reasoning_effort"] = "none"
                try:
                    r = await send_once()
                except httpx.HTTPError as e:
                    return JSONResponse(tr.error_body(502, f"upstream connection error: {e}"), status_code=502)
                if r.status_code == 400:
                    raw2 = (await r.aread()) if stream else r.content
                    if b"does not support 'none'" in raw2:
                        if stream:
                            await r.aclose()
                        use_responses.add(deployment)
                        return await call_responses(cfg, body, model, deployment, stream)
                    if stream:
                        await r.aclose()
                        usage.record(deployment, 0, 0, 400, r.headers)
                        return _err(400, raw2)
            elif stream:
                await r.aclose()
                usage.record(deployment, 0, 0, 400, r.headers)
                return _err(400, raw)

        if not stream:
            if r.status_code != 200:
                usage.record(deployment, 0, 0, r.status_code, r.headers)
                return _err(r.status_code, r.content)
            resp = tr.response_to_anthropic(r.json(), model or deployment)
            usage.record(deployment, resp["usage"]["input_tokens"], resp["usage"]["output_tokens"], 200,
                         r.headers, cache_read=resp["usage"].get("cache_read_input_tokens", 0))
            return JSONResponse(resp)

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
                usage.record(deployment, max(0, st.input_tokens - st.cached_tokens), st.output_tokens, 200,
                             r.headers, cache_read=st.cached_tokens)
            except httpx.HTTPError as e:
                yield sse("error", tr.error_body(502, f"upstream stream error: {e}"))
            finally:
                await r.aclose()

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
