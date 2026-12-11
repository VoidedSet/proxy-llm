from proxyllm import config


def test_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))
    c = config.Config(endpoint="https://x.openai.azure.com", api_key="k", roles={"sonnet": "d1"})
    config.save(c)
    assert config.load() == c


def test_env_key_overrides(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "envkey")
    assert config.Config(api_key="file").effective_key() == "envkey"


def test_normalize():
    assert config.normalize_endpoint("x.openai.azure.com/") == "https://x.openai.azure.com"


def test_sync_claude_settings(tmp_path, monkeypatch):
    import json
    from proxyllm import cli

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:4000", "ANTHROPIC_MODEL": "old"},
        "theme": "dark",
    }), encoding="utf-8")
    monkeypatch.setenv("CLAUDE_SETTINGS_PATH", str(settings))
    cfg = config.Config(roles={"opus": "gpt-6.1-sol", "sonnet": "gpt-5.6-luna", "haiku": "gpt-5.6-terra"})
    assert cli._sync_claude_settings(cfg) == str(settings)
    out = json.loads(settings.read_text(encoding="utf-8"))
    assert out["theme"] == "dark"
    assert out["env"]["ANTHROPIC_MODEL"] == "gpt-5.6-luna"
    assert out["env"]["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "gpt-6.1-sol"
    assert out["env"]["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "gpt-5.6-terra"
