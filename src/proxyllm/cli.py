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
