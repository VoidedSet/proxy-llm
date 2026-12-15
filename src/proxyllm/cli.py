from __future__ import annotations

import os
import shutil

import httpx
import typer
from rich.console import Console

from . import config as cfgmod

app = typer.Typer(help="proxyllm: use Azure OpenAI from Claude Code.", no_args_is_help=True)
console = Console()


def _validate(endpoint: str, key: str, api_version: str) -> tuple[bool, str]:
    try:
        r = httpx.get(
            f"{endpoint}/openai/models",
            params={"api-version": api_version},
            headers={"api-key": key},
            timeout=20,
        )
    except httpx.HTTPError as e:
        return False, f"connection error: {e}"
    if r.status_code == 200:
        return True, f"{len(r.json().get('data', []))} models visible"
    return False, f"HTTP {r.status_code}: {r.text[:200]}"


@app.command()
def init(
    endpoint: str = typer.Option(None, help="https://xxxx.openai.azure.com/"),
    key: str = typer.Option(None, help="Azure API key"),
    skip_validate: bool = typer.Option(False, help="Don't test the credentials"),
):
    """Save endpoint + API key (validated against the endpoint)."""
    cfg = cfgmod.load()
    endpoint = endpoint or typer.prompt("Azure endpoint URL", default=cfg.endpoint or None)
    key = key or typer.prompt("API key", hide_input=True)
    cfg.endpoint = cfgmod.normalize_endpoint(endpoint)
    cfg.api_key = key.strip()
    if not skip_validate:
        ok, msg = _validate(cfg.endpoint, cfg.api_key, cfg.api_version)
        if not ok:
            console.print(f"[red]Validation failed:[/red] {msg}")
            console.print("Use --skip-validate to save anyway.")
            raise typer.Exit(1)
        console.print(f"[green]OK[/green] {msg}")
    path = cfgmod.save(cfg)
    console.print(f"Saved to {path}")


@app.command()
def show():
    """Show current config (key masked)."""
    cfg = cfgmod.load()
    k = cfg.effective_key()
    masked = (k[:4] + "â€¦" + k[-4:]) if len(k) > 8 else ("set" if k else "NOT SET")
    console.print(f"config:      {cfgmod.config_path()}")
    console.print(f"endpoint:    {cfg.endpoint or 'NOT SET'}")
    console.print(f"api key:     {masked}")
    console.print(f"api version: {cfg.api_version}")
    console.print(f"port:        {cfg.port}")
    console.print(f"roles:       {cfg.roles or '-'}")


def _client():
    from .azure import AzureClient

    cfg = cfgmod.load()
    if not cfg.endpoint or not cfg.effective_key():
        console.print("[red]Not configured.[/red] Run: proxyllm init")
        raise typer.Exit(1)
    return AzureClient(cfg.endpoint, cfg.effective_key(), cfg.api_version)


def _fmt(n):
    return "-" if n is None else (f"{n // 1000}k" if n >= 1000 else str(n))


@app.command()
def models(
    all_: bool = typer.Option(False, "--all", help="Include non-chat models (embeddings etc.)"),
    deployed_only: bool = typer.Option(False, "--deployed", help="Only show deployed models on this resource"),
    probe: bool = typer.Option(False, "--probe", help="Test which models are deployed & callable"),
    as_json: bool = typer.Option(False, "--json"),
):
    """List models on the endpoint with context limits and capabilities."""
    import json as _json

    from rich.table import Table

    from . import catalog

    client = _client()
    try:
        recs = [catalog.merge(m) for m in client.list_models()]
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]Failed to list models:[/red] {e}")
        raise typer.Exit(1)
    deps = client.list_deployments()
    dep_names = {d.get("id") for d in deps} if deps else None
    if deployed_only and dep_names is not None:
        recs = [r for r in recs if r["id"] in dep_names]
    if not all_:
        recs = [r for r in recs if r["chat"]]
    # Deduplicate by id (Azure occasionally returns duplicate entries)
    seen: dict[str, dict] = {}
    for r in recs:
        seen[r["id"]] = r
    recs = sorted(seen.values(), key=lambda r: r["id"])

    deployed: dict[str, str] = {}
    if probe:
        names = sorted(dep_names) if dep_names is not None else [r["id"] for r in recs]
        for n in names:
            res = client.probe(n)
            deployed[n] = "yes" if res.ok else f"no ({res.status})"
    if as_json:
        console.print_json(_json.dumps({"models": recs, "deployed": deployed}))
        return
    t = Table(title=f"{len(recs)} models @ {client.endpoint}")
    for c in ("model", "status", "context", "max out", "reasoning", "capabilities") + (("callable",) if probe else ()):
        t.add_column(c)
    for r in recs:
        row = [r["id"], str(r["status"] or "-"), _fmt(r["context"]), _fmt(r["max_output"]),
               "-" if r["reasoning"] is None else str(r["reasoning"]), ",".join(r["capabilities"]) or "-"]
        if probe:
            row.append(deployed.get(r["id"], "-"))
        t.add_row(*row)
    console.print(t)
    if probe:
        extra = set(deployed) - {r["id"] for r in recs}
        for n in sorted(extra):
            console.print(f"deployment [bold]{n}[/bold]: {deployed[n]}")


@app.command()
def info(name: str = typer.Argument(..., help="Model / deployment name")):
    """Everything known about one model, incl. live rate limits from a probe call."""
    from . import catalog

    client = _client()
    api = next((m for m in client.list_models() if m.get("id") == name), {"id": name})
    rec = catalog.merge(api)
    for k, v in rec.items():
        console.print(f"{k:13} {v}")
    res = client.probe(name)
    console.print(f"\nprobe:        {'OK' if res.ok else 'FAILED'} (HTTP {res.status}) {res.detail}")
    for h, v in res.headers.items():
        console.print(f"{h}: {v}")
    if res.ok and not res.headers:
        console.print("(no rate-limit headers returned by this deployment)")


ROLES = ("opus", "sonnet", "haiku")


@app.command()
def select(
    opus: str = typer.Option(None, help="Deployment for the 'opus' (big) role"),
    sonnet: str = typer.Option(None, help="Deployment for the 'sonnet' (default) role"),
    haiku: str = typer.Option(None, help="Deployment for the 'haiku' (small/fast) role"),
    manual: bool = typer.Option(False, help="Type deployment names instead of listing models"),
):
    """Pick which deployments to use and map them to Claude Code roles."""
    import questionary

    from . import catalog

    cfg = cfgmod.load()
    given = {"opus": opus, "sonnet": sonnet, "haiku": haiku}
    if any(given.values()):
        cfg.roles.update({r: v for r, v in given.items() if v})
    else:
        choices: list[str] = []
        if not manual:
            client = _client()
            deps = client.list_deployments()
            if deps:
                choices = sorted({d["id"] for d in deps})
            else:
                choices = sorted({r["id"] for r in map(catalog.merge, client.list_models()) if r["chat"]})
        for role in ROLES:
            cur = cfg.roles.get(role)
            if choices:
                ans = questionary.select(f"Model for {role}:", choices=choices,
                                         default=cur if cur in choices else None).ask()
            else:
                ans = questionary.text(f"Deployment name for {role}:", default=cur or "").ask()
            if not ans:
                raise typer.Exit(1)
            cfg.roles[role] = ans
    cfg.selected = sorted(set(cfg.roles.values()))
    cfgmod.save(cfg)
    for r in ROLES:
        console.print(f"{r:7} -> {cfg.roles.get(r, '-')}")
    synced = _sync_claude_settings(cfg)
    if synced:
        console.print(f"Synced model env in {synced}")


# Ambient settings that would make Claude Code ignore ANTHROPIC_BASE_URL
SCRUB_ENV = ("CLAUDE_CODE_USE_FOUNDRY", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
             "ANTHROPIC_API_KEY", "ANTHROPIC_FOUNDRY_API_KEY", "ANTHROPIC_FOUNDRY_RESOURCE",
             "ANTHROPIC_FOUNDRY_BASE_URL", "ANTHROPIC_FOUNDARY_API_KEY")


MODEL_ENV_KEYS = (
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
)


def _sync_claude_settings(cfg) -> str | None:
    """If ~/.claude/settings.json has an 'env' dict, keep its model keys in sync with cfg.roles."""
    import json
    from pathlib import Path

    p = Path(os.environ.get("CLAUDE_SETTINGS_PATH", Path.home() / ".claude" / "settings.json"))
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None
    env_block = data.get("env")
    if not isinstance(env_block, dict):
        return None
    desired = _claude_env(cfg, cfg.port)
    for k in MODEL_ENV_KEYS:
        if k in desired:
            env_block[k] = desired[k]
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return str(p)


def _claude_env(cfg, port: int) -> dict[str, str]:
    r = cfg.roles
    main = r.get("sonnet") or (cfg.selected[0] if cfg.selected else "")
    env = {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_AUTH_TOKEN": "proxyllm-local",
        "ANTHROPIC_MODEL": main,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": r.get("opus", main),
        "ANTHROPIC_DEFAULT_SONNET_MODEL": main,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": r.get("haiku", main),
        "ANTHROPIC_SMALL_FAST_MODEL": r.get("haiku", main),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    return {k: v for k, v in env.items() if v}


def _require_ready(cfg):
    if not cfg.endpoint or not cfg.effective_key():
        console.print("[red]Not configured.[/red] Run: proxyllm init")
        raise typer.Exit(1)
    if not cfg.roles and not cfg.selected:
        console.print("[red]No models selected.[/red] Run: proxyllm select")
        raise typer.Exit(1)


@app.command()
def serve(port: int = typer.Option(None, help="Port (default from config, 4000)"),
          host: str = typer.Option("127.0.0.1")):
    """Run the proxy server (Anthropic API in, Azure OpenAI out)."""
    import uvicorn

    from .server import create_app

    cfg = cfgmod.load()
    _require_ready(cfg)
    port = port or cfg.port
    console.print(f"proxyllm listening on http://{host}:{port}  ->  {cfg.endpoint}")
    console.print(f"roles: {cfg.roles}")
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


@app.command()
def env(shell: str = typer.Option(None, help="powershell | bash | cmd (default: auto)")):
    """Print the env vars that point Claude Code at proxyllm."""
    cfg = cfgmod.load()
    _require_ready(cfg)
    shell = shell or ("powershell" if os.name == "nt" else "bash")
    for k, v in _claude_env(cfg, cfg.port).items():
        if shell == "powershell":
            print(f'$env:{k} = "{v}"')
        elif shell == "cmd":
            print(f"set {k}={v}")
        else:
            print(f'export {k}="{v}"')


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def claude(ctx: typer.Context):
    """Start the proxy in the background and launch Claude Code against it.

    Extra args are passed to claude, e.g.  proxyllm claude -- -p "hello"
    """
    import socket
    import subprocess
    import threading
    import time

    import uvicorn

    from .server import create_app

    cfg = cfgmod.load()
    _require_ready(cfg)
    exe = shutil.which("claude")
    if not exe:
        console.print("[red]`claude` not found on PATH.[/red] Install Claude Code first.")
        raise typer.Exit(1)

    def port_open() -> bool:
        with socket.socket() as s:
            s.settimeout(0.3)
            return s.connect_ex(("127.0.0.1", cfg.port)) == 0

    server = None
    if not port_open():
        server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=cfg.port, log_level="error"))
        threading.Thread(target=server.run, daemon=True).start()
        for _ in range(50):
            if port_open():
                break
            time.sleep(0.1)
    else:
        console.print(f"[yellow]Using proxy already running on port {cfg.port}[/yellow]")
    try:
        child = {k: v for k, v in os.environ.items() if k not in SCRUB_ENV}
        code = subprocess.call([exe, *ctx.args], env={**child, **_claude_env(cfg, cfg.port)})
    finally:
        if server:
            server.should_exit = True
    raise typer.Exit(code)



def _fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    return str(n)


def _est_cost(name: str, d: dict) -> float | None:
    from . import catalog

    p = catalog.lookup(name).get("price")
    if not p:
        return None
    return (d["in"] * p["in"] + d["cache_read"] * p["cached"] + d["out"] * p["out"]) / 1_000_000


@app.command()
def usage(days: int = typer.Option(0, help="Only the last N days (0 = all time)"),
          reset: bool = typer.Option(False, help="Delete the usage log")):
    """Token/request counts seen by the proxy, plus estimated cost and last Azure rate limits."""
    import time

    from rich.table import Table

    from . import usage as u

    if reset:
        u._path().unlink(missing_ok=True)
        console.print("usage log cleared")
        return
    data = u.summarize(int(time.time()) - days * 86400 if days else 0)
    data = {k: v for k, v in data.items() if v["in"] or v["out"] or v["cache_read"]}
    if not data:
        console.print("No usage recorded yet.")
        return
    t = Table(title="proxyllm usage")
    t.add_column("deployment", no_wrap=True)
    for c in ("requests", "errors", "input tok", "cache read", "output tok", "total tok", "est. cost"):
        t.add_column(c, justify="right")
    t.add_column("last rate limit")
    ranked = sorted(data.items(), key=lambda kv: (kv[1]["in"] + kv[1]["out"] + kv[1]["cache_read"], kv[1]["requests"]), reverse=True)
    tot_req = tot_err = tot_in = tot_cr = tot_out = 0
    tot_cost = 0.0
    any_cost = False
    for name, d in ranked:
        rl = ", ".join(f"{k.replace('x-ratelimit-', '')}={v}" for k, v in d["rate_limit"].items()) or "-"
        tot = d["in"] + d["out"] + d["cache_read"]
        cost = _est_cost(name, d)
        if cost is not None:
            tot_cost += cost
            any_cost = True
        tot_req += d["requests"]
        tot_err += d["errors"]
        tot_in += d["in"]
        tot_cr += d["cache_read"]
        tot_out += d["out"]
        t.add_row(name, str(d["requests"]), str(d["errors"]),
                  _fmt_tok(d["in"]), _fmt_tok(d["cache_read"]), _fmt_tok(d["out"]), _fmt_tok(tot),
                  f"${cost:,.2f}" if cost is not None else "-", rl)
    if len(ranked) > 1:
        t.add_section()
        t.add_row("[bold]total[/bold]", str(tot_req), str(tot_err),
                  _fmt_tok(tot_in), _fmt_tok(tot_cr), _fmt_tok(tot_out),
                  _fmt_tok(tot_in + tot_cr + tot_out),
                  f"[bold]${tot_cost:,.2f}[/bold]" if any_cost else "-", "")
    console.print(t)
