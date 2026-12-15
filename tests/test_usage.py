from proxyllm import usage


def test_record_and_summarize(tmp_path, monkeypatch):
    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))
    usage.record("d1", 10, 5, 200, {"x-ratelimit-remaining-tokens": "99"})
    usage.record("d1", 1, 1, 429)
    usage.record("d2", 3, 4, 200)
    s = usage.summarize()
    assert s["d1"]["requests"] == 2 and s["d1"]["errors"] == 1 and s["d1"]["in"] == 11
    assert s["d1"]["rate_limit"] == {"x-ratelimit-remaining-tokens": "99"}
    assert s["d2"]["out"] == 4
    assert usage.summarize(since=2**40) == {}


def test_fmt_tok():
    from proxyllm.cli import _fmt_tok
    assert _fmt_tok(500) == "500"
    assert _fmt_tok(12_400) == "12.4k"
    assert _fmt_tok(1_250_000) == "1.25M"


def test_est_cost_and_zero_filter(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from proxyllm import cli, usage

    monkeypatch.setenv("PROXYLLM_HOME", str(tmp_path))
    usage.record("gpt-6-luna", 1_000_000, 1_000_000, 200, cache_read=1_000_000)
    usage.record("claude-fable-5-2", 0, 0, 404)
    res = CliRunner().invoke(cli.app, ["usage"])
    assert res.exit_code == 0
    assert "gpt-6-luna" in res.output and "$0.61" in res.output
    assert "claude-fable-5-2" not in res.output
