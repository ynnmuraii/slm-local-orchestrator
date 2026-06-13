"""Interactive terminal orchestrator for the local multi-agent demo.

The orchestrator is the only process that reads user prompts.  It delegates
work to specialist processes through JSON files in ``.agent_comms`` and then
collects their responses.  Two modes are supported:

* ``iterative``: Athena -> Hephaestus -> Apollo, one stage after another.
* ``team``: several workers solve the same task in parallel, then a reviewer
  selects or merges the best answer.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from dataclasses import asdict

try:
    from .agent_modes import (
        TEAM_MODE,
        AgentTask,
        build_iterative_stage,
        build_team_review_task,
        build_team_worker_tasks,
        get_iterative_roles,
        normalize_mode,
        parse_agent_names,
    )
    from .utils import COMMS_DIR, BUILD_DIR, RESET, DIM, CYAN, GREEN, YELLOW, stream_llm, write_metrics
except ImportError:
    from agent_modes import (
        TEAM_MODE,
        AgentTask,
        build_iterative_stage,
        build_team_review_task,
        build_team_worker_tasks,
        get_iterative_roles,
        normalize_mode,
        parse_agent_names,
    )
    from utils import COMMS_DIR, BUILD_DIR, RESET, DIM, CYAN, GREEN, YELLOW, stream_llm, write_metrics


POLL_INTERVAL = 0.5
EXIT_COMMANDS = {"/exit", "exit", "quit", "/quit"}


class AgentRunError(RuntimeError):
    """Raised when a specialist reports a failed model request."""


def atomic_write_json(path: str, data: dict) -> None:
    """Write JSON through a temp file so polling readers never see partial data."""

    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def write_state(
    phase: str,
    task_id: str = "",
    task: str = "",
    mode: str = "",
    final_preview: str | None = None,
) -> None:
    """Persist the current orchestrator state for ``agent_loop_dashboard.py``.

    ``final_preview=None`` means "keep the previous preview"; passing an empty
    string intentionally clears stale dashboard output at the start of a run.
    """

    os.makedirs(COMMS_DIR, exist_ok=True)
    path = os.path.join(COMMS_DIR, "agent_loop_state.json")

    old = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                old = json.load(f)
        except Exception:
            old = {}

    state = {
        "phase": phase,
        "task_id": task_id or old.get("task_id", ""),
        "task": task or old.get("task", ""),
        "mode": mode or old.get("mode", ""),
        "final_preview": old.get("final_preview", "") if final_preview is None else final_preview,
        "updated_at": time.time(),
    }

    atomic_write_json(path, state)


def set_orchestrator_phase(phase: str, task_id: str, user_task: str, mode: str) -> None:
    """Update dashboard state and coarse orchestrator metrics together."""

    write_state(phase=phase, task_id=task_id, task=user_task, mode=mode)
    write_metrics("orchestrator", phase.split(":", 1)[0], 0, 0.0, 0.0)


def clean_old_task_files() -> None:
    """Remove stale communication files from previous runs."""

    os.makedirs(COMMS_DIR, exist_ok=True)
    for filename in os.listdir(COMMS_DIR):
        is_runtime_file = (
            filename.startswith("task_")
            or filename.startswith("result_")
            or filename.startswith("metrics_")
            or filename == "agent_loop_state.json"
        )
        if is_runtime_file:
            try:
                os.remove(os.path.join(COMMS_DIR, filename))
            except OSError:
                pass


def dispatch_agent_task(task_id: str, task: AgentTask) -> None:
    """Send one assignment to a specialist by writing its task JSON file."""

    os.makedirs(COMMS_DIR, exist_ok=True)
    path = os.path.join(COMMS_DIR, f"task_{task.agent_name}.json")
    atomic_write_json(
        path,
        {
            "task_id": task_id,
            "instruction": task.instruction,
            "system_prompt": task.system_prompt,
            "label": task.label,
        },
    )
    print(f"  → {task.agent_name} [{task.label}]: {_preview_text(task.instruction)}")


def dispatch_agent_tasks(task_id: str, tasks: list[AgentTask]) -> None:
    """Send several assignments, usually for parallel team mode."""

    print(f"{CYAN}Dispatching {len(tasks)} task(s)...{RESET}")
    for task in tasks:
        dispatch_agent_task(task_id, task)
    print()


def collect_results(task_id: str, agents: list[str], timeout_s: float = 1800.0) -> dict[str, str]:
    """Wait until all named agents write matching result files."""

    print(f"{CYAN}Waiting for specialist results...{RESET}\n")

    pending = set(agents)
    results: dict[str, str] = {}
    started_at = time.monotonic()

    while pending:
        if timeout_s > 0 and (time.monotonic() - started_at) > timeout_s:
            pending_list = ", ".join(sorted(pending))
            raise AgentRunError(f"Timed out waiting for agent result(s): {pending_list}")

        for name in list(pending):
            path = os.path.join(COMMS_DIR, f"result_{name}.json")

            if not os.path.exists(path):
                continue

            time.sleep(0.1)

            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # Ignore stale result files from previous runs.
                if data.get("task_id") != task_id:
                    os.remove(path)
                    continue

                os.remove(path)
                if data.get("error"):
                    raise AgentRunError(f"{name} failed: {data['error']}")

                results[name] = data.get("result", "")
                pending.remove(name)

                print(f"  {GREEN}✅{RESET} {name} done")

            except (json.JSONDecodeError, IOError):
                pass

        if pending:
            time.sleep(POLL_INTERVAL)

    print(f"\n{GREEN}All expected specialists finished.{RESET}\n")
    return results


def synthesize_final(api_url: str, user_task: str, results: dict[str, str]) -> str:
    """Ask the orchestrator model to merge results when no reviewer is available."""

    system = (
        "You are the final orchestrator. "
        "Merge specialist outputs into one useful final answer. "
        "Remove duplicates, resolve contradictions if possible, and preserve important details. "
        "Answer in English unless the original user task explicitly requires another language."
    )

    user = (
        f"Original user task:\n{user_task}\n\n"
        f"Specialist outputs JSON:\n{json.dumps(results, ensure_ascii=False, indent=2)}\n\n"
        "Produce the final combined result."
    )

    print(f"{CYAN}Synthesizing final result...{RESET}\n")

    final = stream_llm(
        api_url,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        agent_name="orchestrator_final",
        color="1;36",
        max_tokens=5000,
    )

    print("\n")
    return final


def run_iterative_mode(
    task_id: str,
    user_task: str,
    agents: list[str],
    task_timeout: float,
) -> tuple[list[dict], dict[str, str], str]:
    """Run Athena -> Hephaestus -> Apollo with isolated specialist contexts."""

    print(f"{CYAN}Mode: iterative pipeline{RESET}\n")

    completed: dict[str, str] = {}
    task_records: list[dict] = []

    while True:
        stage = build_iterative_stage(user_task, completed, agents)
        if stage is None:
            break

        set_orchestrator_phase(f"iterative:{stage.label}", task_id, user_task, "iterative")
        print(f"{CYAN}{stage.label.upper()} → {stage.agent_name}{RESET}")
        dispatch_agent_tasks(task_id, [stage])

        stage_results = collect_results(task_id, [stage.agent_name], timeout_s=task_timeout)
        completed.update(stage_results)
        task_records.append(_task_record(stage))

    roles = get_iterative_roles(agents)
    final_agent = roles["review"]
    final = completed.get(final_agent) or _last_result(completed)
    return task_records, completed, final


def run_team_mode(
    api_url: str,
    task_id: str,
    user_task: str,
    agents: list[str],
    review_agent: str,
    task_timeout: float,
) -> tuple[list[dict], dict[str, str], str]:
    """Run same-prompt parallel workers, then review or orchestrator synthesis."""

    print(f"{CYAN}Mode: team fan-out/fan-in{RESET}\n")

    set_orchestrator_phase("team:dispatch", task_id, user_task, TEAM_MODE)
    worker_tasks = build_team_worker_tasks(user_task, agents, review_agent=review_agent)
    dispatch_agent_tasks(task_id, worker_tasks)

    worker_names = [task.agent_name for task in worker_tasks]
    results = collect_results(task_id, worker_names, timeout_s=task_timeout)
    task_records = [_task_record(task) for task in worker_tasks]

    if review_agent in agents:
        set_orchestrator_phase("team:review", task_id, user_task, TEAM_MODE)
        review_task = build_team_review_task(user_task, results, review_agent=review_agent)
        dispatch_agent_tasks(task_id, [review_task])
        review_result = collect_results(task_id, [review_agent], timeout_s=task_timeout)
        results.update(review_result)
        task_records.append(_task_record(review_task))
        final = review_result.get(review_agent, "")
    else:
        set_orchestrator_phase("synthesizing", task_id, user_task, TEAM_MODE)
        final = synthesize_final(api_url, user_task, results)

    return task_records, results, final


def save_result(
    task_id: str,
    mode: str,
    user_task: str,
    tasks: list[dict],
    results: dict[str, str],
    final: str,
) -> str:
    """Persist a Markdown transcript of the whole multi-agent run."""

    os.makedirs(BUILD_DIR, exist_ok=True)

    path = os.path.join(BUILD_DIR, f"agent_result_{task_id}.md")

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Agent result {task_id}\n\n")
        f.write(f"Mode: `{mode}`\n\n")
        f.write("## User task\n\n")
        f.write(user_task + "\n\n")

        f.write("## Planned assignments\n\n")
        for task in tasks:
            f.write(f"### {task['name']} ({task['label']})\n\n")
            f.write(task["instruction"] + "\n\n")

        f.write("## Specialist outputs\n\n")
        for name, result in results.items():
            f.write(f"### {name}\n\n")
            f.write(result.strip() + "\n\n")

        f.write("## Final result\n\n")
        f.write(final.strip() + "\n")

    print(f"{GREEN}Saved result:{RESET} {path}")
    return path


def shutdown_agents(agents: list[str]) -> None:
    """Tell every specialist loop to exit gracefully."""

    task_id = f"shutdown_{uuid.uuid4().hex[:8]}"

    for name in agents:
        path = os.path.join(COMMS_DIR, f"task_{name}.json")
        atomic_write_json(
            path,
            {
                "task_id": task_id,
                "instruction": "__shutdown__",
                "system_prompt": "",
            },
        )


def print_help(current_mode: str, agents: list[str], review_agent: str) -> None:
    """Print terminal commands supported by the interactive loop."""

    print(f"\n{CYAN}Commands{RESET}")
    print(f"  /mode iterative  - Athena -> Hephaestus -> Apollo")
    print(f"  /mode team       - same prompt to workers, then review")
    print(f"  /agents          - show active agents")
    print(f"  /help            - show this help")
    print(f"  /exit            - stop orchestrator and specialists")
    print(f"\n{DIM}Current mode: {current_mode}; agents: {', '.join(agents)}; reviewer: {review_agent}{RESET}\n")


def handle_command(raw: str, current_mode: str, agents: list[str], review_agent: str) -> tuple[bool, str]:
    """Handle slash commands.

    Returns ``(handled, mode)``.  When ``handled`` is false, the input should be
    treated as a user task.
    """

    text = raw.strip()
    lower = text.lower()

    if lower in EXIT_COMMANDS:
        shutdown_agents(agents)
        print(f"{YELLOW}Shutdown sent to specialists. Bye.{RESET}")
        return True, "__exit__"

    if lower == "/help":
        print_help(current_mode, agents, review_agent)
        return True, current_mode

    if lower == "/agents":
        print(f"{DIM}Agents: {', '.join(agents)}; reviewer: {review_agent}{RESET}")
        return True, current_mode

    if lower.startswith("/mode"):
        parts = text.split(maxsplit=1)
        if len(parts) == 1:
            print(f"{DIM}Current mode: {current_mode}{RESET}")
            return True, current_mode
        try:
            new_mode = normalize_mode(parts[1])
        except ValueError as exc:
            print(f"{YELLOW}{exc}{RESET}")
            return True, current_mode
        print(f"{GREEN}Mode switched to {new_mode}.{RESET}")
        return True, new_mode

    if lower.startswith("/"):
        print(f"{YELLOW}Unknown command. Type /help for commands.{RESET}")
        return True, current_mode

    return False, current_mode


def _task_record(task: AgentTask) -> dict:
    """Convert an ``AgentTask`` to the compact shape used in run transcripts."""

    data = asdict(task)
    return {
        "name": data["agent_name"],
        "label": data["label"],
        "instruction": data["instruction"],
        "system_prompt": data["system_prompt"],
    }


def _preview_text(value: str, limit: int = 110) -> str:
    """Return a single-line task preview for terminal dispatch logs."""

    preview = " ".join(value.split())
    if len(preview) <= limit:
        return preview
    return preview[: limit - 3] + "..."


def _last_result(results: dict[str, str]) -> str:
    """Return the last collected result for degraded one-agent pipelines."""

    if not results:
        return ""
    return next(reversed(results.values()))


def choose_review_agent(agent_names: list[str], requested: str) -> str:
    """Choose the review agent for team mode, preferring the requested name."""

    if requested in agent_names:
        return requested
    return agent_names[-1]


def main() -> None:
    """Run the interactive terminal loop."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agents",
        default="athena,hephaestus,apollo,hermes",
        help="Comma-separated specialist names. Start one specialist loop per name.",
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--mode", default="iterative", help="Initial mode: iterative or team")
    parser.add_argument("--review-agent", default="apollo", help="Agent used to judge team-mode answers")
    parser.add_argument(
        "--task-timeout",
        type=float,
        default=1800.0,
        help="Seconds to wait for each agent result. Use 0 to wait forever.",
    )
    parser.add_argument("--no-clean", action="store_true", help="Keep existing task/result files")
    args = parser.parse_args()

    agents = parse_agent_names(args.agents)
    if not agents:
        raise SystemExit("No agents configured. Pass at least one name with --agents.")

    mode = normalize_mode(args.mode)
    review_agent = choose_review_agent(agents, args.review_agent)

    if not args.no_clean:
        clean_old_task_files()

    write_state("waiting", mode=mode, final_preview="")
    write_metrics("orchestrator", "waiting", 0, 0.0, 0.0)

    print(f"\n{CYAN}{'━' * 70}{RESET}")
    print(f"{CYAN}LOCAL AGENT LOOP{RESET}")
    print(f"{CYAN}{'━' * 70}{RESET}")
    print(f"{DIM}Agents: {', '.join(agents)}{RESET}")
    print(f"{DIM}Initial mode: {mode}; team reviewer: {review_agent}{RESET}")
    print(f"{DIM}Type a task and press Enter. Type /help for commands.{RESET}\n")

    while True:
        user_task = input("\nTask> ").strip()

        if not user_task:
            continue

        handled, next_mode = handle_command(user_task, mode, agents, review_agent)
        if handled:
            if next_mode == "__exit__":
                break
            mode = next_mode
            write_state("waiting", mode=mode)
            continue

        task_id = uuid.uuid4().hex[:8]
        write_state("starting", task_id=task_id, task=user_task, mode=mode, final_preview="")

        print(f"\n{CYAN}{'━' * 70}{RESET}")
        print(f"{CYAN}RUN {task_id} [{mode}]{RESET}")
        print(f"{CYAN}{'━' * 70}{RESET}\n")

        try:
            if mode == TEAM_MODE:
                tasks, results, final = run_team_mode(
                    args.api_url,
                    task_id,
                    user_task,
                    agents,
                    review_agent,
                    args.task_timeout,
                )
            else:
                tasks, results, final = run_iterative_mode(task_id, user_task, agents, args.task_timeout)
        except AgentRunError as exc:
            write_state("error", task_id=task_id, task=user_task, mode=mode, final_preview=str(exc))
            write_metrics("orchestrator", "error", 0, 0.0, 0.0)
            print(f"\n{YELLOW}RUN FAILED: {exc}{RESET}\n")
            continue

        write_state("done", task_id=task_id, task=user_task, mode=mode, final_preview=final.strip())
        write_metrics("orchestrator", "done", 0, 0.0, 0.0)

        print(f"\n{GREEN}{'━' * 70}{RESET}")
        print(f"{GREEN}FINAL RESULT{RESET}")
        print(f"{GREEN}{'━' * 70}{RESET}\n")
        print(final.strip())

        save_result(task_id, mode, user_task, tasks, results, final)


if __name__ == "__main__":
    main()
