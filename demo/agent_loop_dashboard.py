import argparse
import json
import os
import time
import urllib.request
import urllib.error

from rich.align import Align
from rich.console import Console, Group
from rich.live import Live
from rich.table import Table
from rich.text import Text
from rich.panel import Panel
from rich.layout import Layout

try:
    from .utils import COMMS_DIR
    from .digits import render_big_number
except ImportError:
    from utils import COMMS_DIR
    from digits import render_big_number

POLL_INTERVAL = 0.3

ANSI_TO_RICH = {
    "1;31": "bold red",
    "1;32": "bold green",
    "1;33": "bold yellow",
    "1;34": "bold blue",
    "1;35": "bold magenta",
    "1;36": "bold cyan",
    "1;37": "bold white",
}

STATUS_STYLE = {
    "waiting": ("⏳", "dim"),
    "starting": ("▶", "bold cyan"),
    "planning": ("🧠", "bold cyan"),
    "dispatching": ("📤", "bold yellow"),
    "iterative": ("🔁", "bold cyan"),
    "team": ("👥", "bold cyan"),
    "running": ("⚡", "bold green"),
    "collecting": ("📥", "bold yellow"),
    "synthesizing": ("🧩", "bold cyan"),
    "done": ("✅", "bold white"),
    "error": ("❌", "bold red"),
}


def read_json(path: str) -> dict:
    """Read a JSON file produced by another process, returning empty state on races."""

    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def read_agent_metrics(agent_names: list[str]) -> dict[str, dict]:
    """Load the last known metrics for every visible agent."""

    metrics = {}
    for name in agent_names:
        path = os.path.join(COMMS_DIR, f"metrics_{name}.json")
        metrics[name] = read_json(path)
    return metrics


def read_state() -> dict:
    """Load high-level orchestrator state for the hero and result panels."""

    path = os.path.join(COMMS_DIR, "agent_loop_state.json")
    return read_json(path)


def fetch_server_metrics(server_url: str) -> dict:
    """Fetch llama-server Prometheus metrics when the endpoint is available."""

    try:
        req = urllib.request.Request(
            f"{server_url}/metrics",
            headers={"Accept": "text/plain"},
        )
        with urllib.request.urlopen(req, timeout=1) as resp:
            text = resp.read().decode()
    except (urllib.error.URLError, OSError):
        return {}

    result = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                result[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return result


def build_hero(metrics: dict[str, dict], state: dict) -> Panel:
    """Build the left dashboard panel with combined live throughput."""

    running_tps = 0.0
    running_count = 0
    total_tokens = 0

    for m in metrics.values():
        status = m.get("status", "waiting")
        if status == "running":
            running_tps += m.get("tps", 0.0)
            running_count += 1
        total_tokens += m.get("tokens", 0)

    big_art = render_big_number(f"{running_tps:.1f}")
    big_text = Text(big_art, style="bold bright_yellow")

    task_id = state.get("task_id", "—")
    phase = state.get("phase", "waiting")
    mode = state.get("mode", "—")
    last_task = state.get("task", "")

    if len(last_task) > 90:
        last_task = last_task[:87] + "..."

    lines = Group(
        Text(""),
        Align.center(big_text),
        Align.center(Text("tokens / sec", style="bold yellow")),
        Text(""),
        Align.center(Text(f"run: {task_id}", style="bright_white")),
        Align.center(Text(f"mode: {mode}", style="bright_white")),
        Align.center(Text(f"phase: {phase}", style="cyan")),
        Align.center(Text(f"active agents: {running_count}", style="green")),
        Text(""),
        Align.center(Text(last_task or "waiting for task...", style="dim")),
    )

    return Panel(
        lines,
        title="[bold cyan]LOCAL AGENT LOOP[/]",
        border_style="cyan",
        padding=(1, 2),
        expand=True,
    )


def build_orchestrator_panel(metrics: dict[str, dict], state: dict) -> Panel:
    """Build a compact panel for the current orchestrator status."""

    m = metrics.get("orchestrator", {})
    status = m.get("status") or state.get("phase", "waiting")
    tokens = m.get("tokens", 0)
    tps = m.get("tps", 0.0)
    elapsed = m.get("elapsed_s", 0.0)

    icon, style = STATUS_STYLE.get(status, ("•", "dim"))

    lines = [
        Text.from_markup(f" {icon} Status: [{style}]{status.upper()}[/]"),
        Text.from_markup(
            f" Tokens: [bright_white]{tokens}[/] "
            f"⏱ [bright_white]{elapsed:.1f}s[/] "
            f"⚡ [bold bright_yellow]{tps:.1f} t/s[/]"
        ),
    ]

    return Panel(
        Group(*lines),
        title="[bold cyan]ORCHESTRATOR[/]",
        border_style="bright_cyan",
        padding=(0, 1),
        expand=True,
    )


def build_agent_grid(agents: list[dict], metrics: dict[str, dict], n_cols: int = 2) -> Panel:
    """Build the specialist metrics grid."""

    table = Table(box=None, show_header=False, show_edge=False, padding=(0, 1), expand=True)

    for _ in range(n_cols):
        table.add_column(ratio=1)

    cells = []

    for agent in agents:
        name = agent["name"]
        emoji = agent.get("emoji", "")
        color = ANSI_TO_RICH.get(agent.get("color", "1;37"), "white")

        m = metrics.get(name, {})
        status = m.get("status", "waiting")
        tokens = m.get("tokens", 0)
        tps = m.get("tps", 0.0)
        elapsed = m.get("elapsed_s", 0.0)

        icon, _ = STATUS_STYLE.get(status, ("•", "dim"))

        display = name.upper().replace("_", " ")
        if len(display) > 14:
            display = display[:13] + "…"

        cell = Text.from_markup(
            f"{emoji} [{color}]{display:<14}[/] {icon}\n"
            f"   [dim]status:[/] {status}\n"
            f"   [dim]tokens:[/] {tokens}  [dim]t/s:[/] {tps:.1f}\n"
            f"   [dim]time:[/] {elapsed:.1f}s"
        )

        cells.append(cell)

        if len(cells) == n_cols:
            table.add_row(*cells)
            cells = []

    if cells:
        while len(cells) < n_cols:
            cells.append(Text(""))
        table.add_row(*cells)

    active = sum(1 for m in metrics.values() if m.get("status") == "running")
    sum_tps = sum(m.get("tps", 0.0) for m in metrics.values() if m.get("status") == "running")

    summary = Text.from_markup(
        f"\n [bold yellow]Σ {active} active[/] │ "
        f"[bold bright_yellow]{sum_tps:.1f} t/s combined[/]"
    )

    return Panel(
        Group(table, summary),
        title="[bold cyan]SPECIALISTS[/]",
        border_style="cyan",
        padding=(0, 0),
        expand=True,
    )


def build_results_panel(state: dict) -> Panel:
    """Show the last final answer preview saved by the orchestrator."""

    final = state.get("final_preview", "")
    if not final:
        final = "No final result yet."

    if len(final) > 900:
        final = final[:900] + "\n..."

    return Panel(
        Text(final, style="bright_white"),
        title="[bold cyan]LAST FINAL RESULT[/]",
        border_style="cyan",
        padding=(1, 1),
        expand=True,
    )


def build_dashboard(agents: list[dict], metrics: dict[str, dict], state: dict) -> Layout:
    """Assemble the dashboard layout from state and metrics snapshots."""

    layout = Layout()

    layout.split_row(
        Layout(name="left", ratio=2),
        Layout(name="right", ratio=3),
    )

    layout["right"].split_column(
        Layout(name="orchestrator", size=5),
        Layout(name="agents", ratio=2),
        Layout(name="results", ratio=2),
    )

    layout["left"].update(build_hero(metrics, state))
    layout["right"]["orchestrator"].update(build_orchestrator_panel(metrics, state))
    layout["right"]["agents"].update(build_agent_grid(agents, metrics))
    layout["right"]["results"].update(build_results_panel(state))

    return layout


def main() -> None:
    """Run the terminal dashboard until the process is interrupted."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--server-url", default="http://127.0.0.1:8080")
    parser.add_argument(
        "--agents",
        default="athena,hephaestus,apollo,hermes",
    )
    args = parser.parse_args()

    agent_names = [x.strip() for x in args.agents.split(",") if x.strip()]

    agents = [
        {"name": "athena", "emoji": "🦉", "color": "1;34"},
        {"name": "hephaestus", "emoji": "⚒", "color": "1;32"},
        {"name": "apollo", "emoji": "☀", "color": "1;33"},
        {"name": "hermes", "emoji": "✉", "color": "1;35"},
    ]

    agents = [a for a in agents if a["name"] in agent_names]

    console = Console()
    console.clear()

    with Live(console=console, refresh_per_second=4, screen=True) as live:
        while True:
            metrics = read_agent_metrics(["orchestrator"] + agent_names)
            state = read_state()
            live.update(build_dashboard(agents, metrics, state))
            time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
