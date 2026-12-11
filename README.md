# proxyllm

Use an **Azure OpenAI** endpoint (only the URL + API key, no resource group needed) from **Claude Code**.
Claude Code speaks the Anthropic Messages API; proxyllm translates it to Azure chat-completions (streaming, tools, images included).

```
Claude Code --Anthropic /v1/messages--> proxyllm (127.0.0.1:4000) --OpenAI chat API + api-key--> https://xxxx.openai.azure.com/
```

## Quickstart

```
pip install -e .                 # or: pipx install .
proxyllm init                    # paste endpoint URL + key (validated)
proxyllm models --probe          # see models, limits, which are callable
proxyllm select                  # pick deployments for opus / sonnet / haiku roles
proxyllm claude                  # starts proxy + launches Claude Code
```

## Commands

| Command | What it does |
|---|---|
| `init` | Save endpoint + key to `~/.proxyllm/config.toml` (or use env `AZURE_OPENAI_API_KEY`) |
| `show` | Print config (key masked) |
| `models [--probe] [--all] [--json]` | List models w/ context window, max output, capabilities; `--probe` tests which are callable |
| `info <name>` | Full metadata + live rate-limit headers (RPM/TPM) from a probe call |
| `select [--opus X --sonnet Y --haiku Z]` | Map Claude Code roles to deployments (interactive without flags; `--manual` to type names) |
| `serve [--port]` | Run the proxy only |
| `env [--shell powershell\|bash\|cmd]` | Print env vars for running `claude` yourself |
| `claude [-- args]` | Proxy in background + launch `claude` |
| `usage [--days N] [--reset]` | Token/request counts and last Azure rate limits seen |

Changing `select` takes effect immediately; a running proxy re-reads config on every request.

## What Azure exposes (URL + key only)

Model list, capabilities, lifecycle/deprecation, and rate-limit headers (from responses). Context window / max output are **not** exposed, so
`proxyllm` ships a table for known families and you can add your own in `~/.proxyllm/model_info.json`:

```json
{"my-model-prefix": {"context": 400000, "max_output": 128000, "reasoning": true}}
```

Quota, spend, region and SKU need the Azure management API and credentials, so they are out of scope.

## Notes

- Model names Claude Code sends are mapped by role (`*opus*`, `*sonnet*`, `*haiku*`) or used as-is if they equal a deployment name.
- Reasoning models: `temperature`/`top_p` are dropped and `max_tokens` is clamped to the model's output limit.
- Config dir override: `PROXYLLM_HOME`. Never commit `config.toml`.
- Only GPT-style (chat-completions) deployments are supported for now; Claude deployments on Azure Foundry are future work.

## Development

```
pip install -e ".[dev]"
pytest
```
