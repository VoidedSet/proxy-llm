# proxyllm

Use an Azure OpenAI endpoint (just URL + API key) from Claude Code. See [PLAN.md](PLAN.md).

```
pip install -e .
proxyllm init      # paste endpoint + key
proxyllm show      # view saved config
```

Config lives in `~/.proxyllm/config.toml` (override dir with `PROXYLLM_HOME`). The key can also come from `AZURE_OPENAI_API_KEY`.
