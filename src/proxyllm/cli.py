from __future__ import annotations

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
    masked = (k[:4] + "…" + k[-4:]) if len(k) > 8 else ("set" if k else "NOT SET")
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
    if not all_:
        recs = [r for r in recs if r["chat"]]
    recs.sort(key=lambda r: r["id"])

    deployed: dict[str, str] = {}
    if probe:
        deps = client.list_deployments()
        names = [d.get("id") for d in deps] if deps else [r["id"] for r in recs]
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
            choices = sorted(r["id"] for r in map(catalog.merge, client.list_models()) if r["chat"])
            deps = client.list_deployments()
            if deps:
                choices = sorted({d["id"] for d in deps} | set(choices))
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
