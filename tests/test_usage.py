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
