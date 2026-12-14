"""Local usage tracking: one JSON line per proxied request in ~/.proxyllm/usage.jsonl."""
from __future__ import annotations

import json
import time

from .azure import RATE_HEADERS
from .config import home_dir


def _path():
    return home_dir() / "usage.jsonl"


def record(deployment: str, input_tokens: int, output_tokens: int, status: int, headers=None,
           cache_read: int = 0) -> None:
    rl = {h: headers[h] for h in RATE_HEADERS if headers is not None and h in headers}
    rec = {"ts": int(time.time()), "deployment": deployment, "in": input_tokens, "out": output_tokens,
           "cache_read": cache_read, "status": status, "rate_limit": rl}
    try:
        p = _path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass  # tracking must never break requests


def summarize(since: int = 0) -> dict[str, dict]:
    out: dict[str, dict] = {}
    p = _path()
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r["ts"] < since:
            continue
        d = out.setdefault(r["deployment"], {"requests": 0, "errors": 0, "in": 0, "out": 0, "cache_read": 0, "rate_limit": {}})
        d["requests"] += 1
        d["errors"] += r["status"] != 200
        d["in"] += r["in"]
        d["out"] += r["out"]
        d["cache_read"] += r.get("cache_read", 0)
        if r.get("rate_limit"):
            d["rate_limit"] = r["rate_limit"]  # latest seen
    return out
