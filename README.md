# proxyllm

Use an **Azure OpenAI** endpoint (just URL + API key, no resource group) from **Claude Code**.
It's a small local proxy: Claude Code talks Anthropic API to it, it talks Azure OpenAI chat API upstream (streaming, tools and images supported).

## Setup

```bash
git clone https://github.com/VoidedSet/proxy-llm.git && cd proxy-llm
pip install -e .
```

## Use

```bash
proxyllm init              # 1. paste endpoint (https://xxxx.openai.azure.com/) + API key
proxyllm models --probe    # 2. list models, context limits, which are callable
proxyllm select            # 3. pick deployments for opus / sonnet / haiku
proxyllm claude            # 4. start proxy + launch Claude Code
```

Prefer your own terminal? Run `proxyllm serve` in one window, and `proxyllm env` prints the variables to set before running `claude`.

## Commands

| Command | Purpose |
|---|---|
| `init` / `show` | Save / view endpoint + key (stored in `~/.proxyllm/config.toml`; env `AZURE_OPENAI_API_KEY` also works) |
| `models [--probe --all --json]` | Models, context window, max output, capabilities, callable status |
| `info <name>` | Full metadata + live rate limits (requests/tokens per minute) |
| `select [--opus X --sonnet Y --haiku Z]` | Map Claude Code roles to deployments; applies live, no restart |
| `serve` / `env` / `claude` | Run proxy / print env vars / run proxy and Claude Code together |
| `usage` | Local token + request counts and last Azure rate limits |

## Notes

- Azure doesn't expose context limits; add yours in `~/.proxyllm/model_info.json`, e.g. `{"gpt-5.6-luna": {"context": 400000, "max_output": 128000, "reasoning": true}}`.
- Quota/spend/region need Azure management credentials and aren't available.
- Only GPT-style deployments for now. Never commit `config.toml`.
- Dev: `pip install -e ".[dev]"` then `pytest`. Roadmap in [PLAN.md](PLAN.md).
