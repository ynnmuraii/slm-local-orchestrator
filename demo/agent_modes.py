"""Task builders for the terminal multi-agent demo.

The functions in this module are intentionally pure: they do not read files,
call the model, or depend on terminal state.  This keeps the orchestration modes
easy to test while the process-level orchestration remains in
``agent_loop_orchestrator.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


ITERATIVE_MODE = "iterative"
TEAM_MODE = "team"

_MODE_ALIASES = {
    "iter": ITERATIVE_MODE,
    "iteration": ITERATIVE_MODE,
    "iterative": ITERATIVE_MODE,
    "chain": ITERATIVE_MODE,
    "pipeline": ITERATIVE_MODE,
    "team": TEAM_MODE,
    "parallel": TEAM_MODE,
    "race": TEAM_MODE,
    "command": TEAM_MODE,
}


@dataclass(frozen=True)
class AgentTask:
    """A single specialist assignment produced by an orchestration mode."""

    agent_name: str
    instruction: str
    system_prompt: str
    label: str


def normalize_mode(value: str) -> str:
    """Return the canonical mode name for user input or raise ``ValueError``.

    The interactive orchestrator accepts short aliases so that switching modes
    from the terminal does not require remembering exact internal names.
    """

    key = value.strip().lower()
    if key not in _MODE_ALIASES:
        allowed = ", ".join(sorted(set(_MODE_ALIASES.values())))
        raise ValueError(f"Unknown mode '{value}'. Available modes: {allowed}")
    return _MODE_ALIASES[key]


def parse_agent_names(raw: str) -> list[str]:
    """Parse a comma-separated agent list and discard empty entries."""

    return [item.strip() for item in raw.split(",") if item.strip()]


def get_iterative_roles(agent_names: Sequence[str]) -> dict[str, str]:
    """Resolve analysis, implementation, and review roles from available agents.

    Greek-god agent names are the default for the demo.  Legacy functional names
    are still accepted so older manual launches keep working.
    """

    names = list(agent_names)
    if not names:
        raise ValueError("At least one agent is required")

    return {
        "analysis": _choose_agent(names, ("athena",), 0),
        "implementation": _choose_agent(names, ("hephaestus",), 1),
        "review": _choose_agent(names, ("apollo",), 2),
    }


def build_iterative_stage(
    user_task: str,
    previous_results: Mapping[str, str],
    agent_names: Sequence[str],
) -> AgentTask | None:
    """Build the next task in the analysis -> implementation -> review chain.

    ``previous_results`` is keyed by the concrete agent names that already
    completed their stage.  The return value is ``None`` when all stages are
    complete.
    """

    roles = get_iterative_roles(agent_names)
    analysis_agent = roles["analysis"]
    implementation_agent = roles["implementation"]
    review_agent = roles["review"]

    if analysis_agent not in previous_results:
        return AgentTask(
            agent_name=analysis_agent,
            label="analysis",
            system_prompt=(
                "You are the analysis agent in a local multi-agent system. "
                "Break the request into clear subtasks, constraints, risks, and acceptance criteria. "
                "Do not write the final code."
            ),
            instruction=(
                "Analyze the request and break it into implementation-ready subtasks for the next agent.\n\n"
                f"Original request:\n{user_task}\n\n"
                "Return a structured plan with: goal, key decisions, subtasks, risks, and verification criteria."
            ),
        )

    if implementation_agent not in previous_results:
        analysis = previous_results[analysis_agent].strip()
        return AgentTask(
            agent_name=implementation_agent,
            label="implementation",
            system_prompt=(
                "You are the implementation agent in a local multi-agent system. "
                "Write concrete working code and verification commands. "
                "Use only the original request and the analysis you received."
            ),
            instruction=(
                "Write the implementation based on the previous agent's analysis.\n\n"
                f"Original request:\n{user_task}\n\n"
                f"Analysis and subtasks:\n{analysis}\n\n"
                "Return the code, file structure if needed, and concise run instructions."
            ),
        )

    if review_agent not in previous_results:
        analysis = previous_results[analysis_agent].strip()
        implementation = previous_results[implementation_agent].strip()
        return AgentTask(
            agent_name=review_agent,
            label="review",
            system_prompt=(
                "You are the review agent in a local multi-agent system. "
                "Find bugs, missing verification, and weak assumptions. "
                "If possible, return a corrected version or an exact patch."
            ),
            instruction=(
                "Review the implementation and fix any issues you find.\n\n"
                f"Original request:\n{user_task}\n\n"
                f"Analysis:\n{analysis}\n\n"
                f"Implementation:\n{implementation}\n\n"
                "Return review findings first, then the corrected final version."
            ),
        )

    return None


def build_team_worker_tasks(
    user_task: str,
    agent_names: Sequence[str],
    review_agent: str = "apollo",
) -> list[AgentTask]:
    """Build parallel tasks where every worker receives the same instruction.

    The reviewer is excluded from the worker list when present so it can judge
    the results afterwards.  This mirrors the original demo style: several
    independent attempts first, selection/synthesis second.
    """

    workers = [name for name in agent_names if name != review_agent]
    if not workers:
        workers = list(agent_names)
    if not workers:
        raise ValueError("At least one worker agent is required")

    instruction = (
        "Solve the task independently from the other agents. "
        "Do not try to guess their answers; provide your strongest version.\n\n"
        f"Task:\n{user_task}"
    )
    system_prompt = (
        "You are an independent specialist in a local multi-agent system. "
        "Provide a standalone solution, be concrete, and do not invent tool access you do not have."
    )

    return [
        AgentTask(
            agent_name=name,
            label="team_worker",
            system_prompt=system_prompt,
            instruction=instruction,
        )
        for name in workers
    ]


def build_team_review_task(
    user_task: str,
    worker_results: Mapping[str, str],
    review_agent: str = "apollo",
) -> AgentTask:
    """Build the judging task for team mode.

    The reviewer sees the original prompt and every independent answer, then
    produces a short critique plus a selected or merged final result.
    """

    results_text = _format_named_blocks(worker_results)
    return AgentTask(
        agent_name=review_agent,
        label="team_review",
        system_prompt=(
            "You are the reviewer and judge in a local multi-agent system. "
            "Compare independent answers, select the best one, or merge the strongest parts into one final result."
        ),
        instruction=(
            "Compare the independent agent answers and choose the best solution.\n\n"
            f"Original request:\n{user_task}\n\n"
            f"Agent answers:\n{results_text}\n\n"
            "Return: 1) a concise evaluation of each answer, 2) the best solution or merged final result."
        ),
    )


def _choose_agent(names: Sequence[str], preferred: Sequence[str], fallback_index: int) -> str:
    """Pick the first preferred agent name that exists or a positional fallback."""

    for candidate in preferred:
        if candidate in names:
            return candidate
    return names[min(fallback_index, len(names) - 1)]


def _format_named_blocks(values: Mapping[str, str]) -> str:
    """Format agent outputs for another LLM call without losing attribution."""

    if not values:
        return "No agent answers."
    parts = []
    for name, value in values.items():
        parts.append(f"### {name}\n{value.strip()}")
    return "\n\n".join(parts)
