import argparse
import json
import os
import time
import uuid

try:
    from .utils import COMMS_DIR, RESET, DIM, GREEN, YELLOW, LLMStreamError, stream_llm, write_metrics
except ImportError:
    from utils import COMMS_DIR, RESET, DIM, GREEN, YELLOW, LLMStreamError, stream_llm, write_metrics

POLL_INTERVAL = 0.5


def atomic_write_json(path: str, data: dict) -> None:
    """Write JSON atomically so the orchestrator never reads partial output."""

    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def wait_for_task(name: str) -> dict:
    """Poll the communication directory until this specialist receives a task."""

    os.makedirs(COMMS_DIR, exist_ok=True)
    task_path = os.path.join(COMMS_DIR, f"task_{name}.json")

    while True:
        if os.path.exists(task_path):
            time.sleep(0.1)
            try:
                with open(task_path, "r", encoding="utf-8") as f:
                    task = json.load(f)
                os.remove(task_path)
                return task
            except (json.JSONDecodeError, IOError):
                pass

        write_metrics(name, "waiting", 0, 0.0, 0.0)
        time.sleep(POLL_INTERVAL)


def main() -> None:
    """Run a persistent specialist loop for one named agent."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--api-url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--color", default="1;37")
    args = parser.parse_args()

    name = args.name
    color = args.color
    display = name.upper().replace("_", " ")

    os.makedirs(COMMS_DIR, exist_ok=True)

    print(f"\033[{color}m{'━' * 60}{RESET}")
    print(f"\033[{color}m  SPECIALIST LOOP: {display}{RESET}")
    print(f"\033[{color}m{'━' * 60}{RESET}")
    print(f"{DIM}Waiting for tasks. Use /exit in orchestrator to stop.{RESET}\n")

    while True:
        task = wait_for_task(name)

        task_id = task.get("task_id", "")
        instruction = task.get("instruction", "")
        system_prompt = task.get("system_prompt", "")

        if instruction.strip() == "__shutdown__":
            write_metrics(name, "done", 0, 0.0, 0.0)
            print(f"{YELLOW}Shutdown received. Exiting.{RESET}")
            break

        print(f"\n\033[{color}m{'─' * 60}{RESET}")
        print(f"\033[{color}mTASK {task_id}: {instruction[:140]}{RESET}")
        print(f"\033[{color}m{'─' * 60}{RESET}\n")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": instruction})

        try:
            result = stream_llm(
                args.api_url,
                messages,
                agent_name=name,
                color=color,
                max_tokens=3000,
            )
            error = ""
        except LLMStreamError as exc:
            result = ""
            error = str(exc)
            print(f"\n{YELLOW}[ERROR] {error}{RESET}\n")

        result_path = os.path.join(COMMS_DIR, f"result_{name}.json")
        payload = {
            "task_id": task_id,
            "name": name,
            "result": result,
        }
        if error:
            payload["error"] = error
        atomic_write_json(result_path, payload)

        if error:
            print(f"\n\n{YELLOW}⚠ {display} failed task {task_id}{RESET}\n")
        else:
            print(f"\n\n{GREEN}✅ {display} finished task {task_id}{RESET}\n")


if __name__ == "__main__":
    main()
