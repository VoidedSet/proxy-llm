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
