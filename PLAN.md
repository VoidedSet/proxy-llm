# proxyllm — Implementation Plan

Mini-LiteLLM: lets **Claude Code** (Anthropic Messages API) talk to an **Azure OpenAI** endpoint using only `endpoint URL + api key` (no resource group / ARM access).

## 1. How it works

```
Claude Code ──(Anthropic /v1/messages)──> proxyllm (localhost:4000) ──(OpenAI chat/completions or responses, api-key header)──> https://xxxx.openai.azure.com/
```

Claude Code config (printed by `proxyllm env`):
```
ANTHROPIC_BASE_URL=http://localhost:4000
ANTHROPIC_AUTH_TOKEN=proxyllm-local   # any string, or a local token you set
ANTHROPIC_MODEL=<chosen deployment>
ANTHROPIC_DEFAULT_SONNET_MODEL / _OPUS_ / _HAIKU_ (small/fast) -> mapped per role
```

## 2. What can actually be fetched with only URL + key (data plane)

| Info | Source | Notes |
|---|---|---|
| Models available to the resource | `GET /openai/models?api-version=…` | base models: id, capabilities (chat_completion, embeddings, inference, fine_tune…), lifecycle_status, deprecation dates |
| Deployments (what you can really call) | `GET /openai/deployments?api-version=2022-12-01` (legacy, may be unsupported) → fallback: **probe** each candidate model name with a 1-token request | Azure calls use *deployment name*, not model name |
| Live rate limits | response headers `x-ratelimit-limit/remaining-requests`, `-tokens` from a probe call | gives RPM/TPM per deployment |
| Context window / max output | **not exposed** by data plane → bundled static table (`model_info.json`) keyed by model family, user-overridable | e.g. gpt-4o 128k/16k, gpt-4.1 1M/32k |
| Capabilities | list API + static table (tools, vision, reasoning, streaming) | |
| Quota / spend / region / SKU | ARM management plane — **impossible without Azure creds**; documented as out of scope | |

Probe results are cached in `~/.proxyllm/cache.json`.

## 3. Features

1. `proxyllm init` — prompt for endpoint + key, validate, store in `~/.proxyllm/config.toml` (key can also come from env `AZURE_OPENAI_API_KEY`).
2. `proxyllm models` — list all models/deployments, with capabilities + context/limits table. `--refresh`, `--json`.
3. `proxyllm select` — interactive checkbox picker; assign roles (opus/sonnet/haiku → deployment). Saved to config.
4. `proxyllm info <model>` — full metadata: list-API data, static limits, live rate-limit headers.
5. `proxyllm serve` — start proxy (`--port`, `--model`); dynamic reload of selection w/o restart.
6. `proxyllm env` — print/copy ready-to-use Claude Code env vars (and `proxyllm claude` launches Claude Code with them set).
7. `proxyllm usage` — local token/request counters from proxied traffic (SQLite/JSON) + last seen rate-limit headers.
8. Proxy translation: Anthropic ⇄ OpenAI — system prompt, messages, tool_use/tool_result ⇄ tool_calls, images, `max_tokens`→`max_completion_tokens` for reasoning models, SSE streaming event mapping, `/v1/messages/count_tokens` (tiktoken estimate), `/v1/models`, error mapping, stop reasons.

## 4. Tech stack

Python 3.11+, `uv`/pip, **FastAPI + uvicorn**, **httpx** (async, streaming), **typer** + **rich** + **questionary** (CLI/TUI), **pydantic**, **tiktoken**, pytest + respx.
Single install: `pipx install .` → command `proxyllm`.

## 5. Layout

```
proxy-llm/
  pyproject.toml  README.md  PLAN.md  .gitignore
  src/proxyllm/
    cli.py            # typer commands
    config.py         # load/save ~/.proxyllm/config.toml
    azure/client.py   # list models, deployments, probe, headers
    azure/catalog.py  # merge API + static info
    data/model_info.json
    server/app.py     # FastAPI routes
    server/translate_request.py   # anthropic -> openai
    server/translate_response.py  # openai -> anthropic (+ streaming)
    usage.py
  tests/
```

## 6. Git plan

- Branching: trunk-based; `main` always works. Short-lived `feat/*` branches, merged via PR/squash. Conventional Commits. Tags per milestone.
- `.gitignore` includes `.env`, `config.toml`, `.proxyllm/`, `__pycache__`, `.venv`. **Never commit keys.**

| # | Branch | Deliverable | Commits (examples) | Tag |
|---|---|---|---|---|
| 0 | `main` | scaffold | `chore: init repo, pyproject, gitignore, README, PLAN` | |
| 1 | `feat/config-cli` | typer skeleton, config store, `init` | `feat(config): toml config store`, `feat(cli): init command` | v0.1.0 |
| 2 | `feat/azure-discovery` | Azure client, `models`, `info`, probing, static table | `feat(azure): list models`, `feat(azure): deployment probe`, `feat(catalog): context limits table`, `feat(azure): rate-limit headers` | v0.2.0 |
| 3 | `feat/select` | interactive `select`, role mapping | `feat(cli): interactive model picker` | v0.3.0 |
| 4 | `feat/proxy-core` | non-streaming `/v1/messages`, text only | `feat(server): messages endpoint`, `feat(translate): text req/resp` | v0.4.0 |
| 5 | `feat/proxy-streaming-tools` | SSE streaming, tools, images, count_tokens | `feat(translate): streaming events`, `feat(translate): tool calls` | v0.5.0 |
| 6 | `feat/claude-integration` | `serve`, `env`, `claude` launcher, local auth token | `feat(cli): serve/env/claude` | v0.6.0 |
| 7 | `feat/usage` | usage counters, `usage` command | `feat(usage): local tracking` | v0.7.0 |
| 8 | `chore/polish` | tests, README quickstart, error messages, CI (GitHub Actions) | `test:…`, `docs:…`, `ci:…` | v1.0.0 |

## 7. Quickstart target UX

```
pipx install .
proxyllm init        # paste URL + key
proxyllm select      # pick models
proxyllm claude      # starts proxy + launches Claude Code
```

## 8. Risks / notes

- Deployment list API may be unavailable on newer api-versions → probing fallback; also let user manually add deployment names.
- Streaming tool-call delta translation is the trickiest part; build test fixtures from real recorded streams.
- Reasoning models (o-series/gpt-5) reject `temperature`/`max_tokens`; handle per-family param rules.
- Claude Code sends Claude-named models internally (e.g. haiku for background tasks); role mapping must cover all three or fall back to the main model.
- Optionally support Azure `/openai/v1/` endpoint (no api-version) as default when available.

## 9. Open questions

1. Python OK, or prefer Node/Go?
2. Which models are deployed (gpt-4.1, gpt-5, o-series)? Affects param handling.
3. Should I start by scaffolding the repo and `git init` with milestone 0–1?
