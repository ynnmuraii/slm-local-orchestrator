# Local Agent Orchestrator

![Local Agent Orchestrator demo](assets/demo.jpg)

Demonstration of capabilities for running several local LLM
agents against a single OpenAI-compatible `llama-server`.

The orchestrator accepts a prompt, delegates work through JSON files in
`demo/.agent_comms`, watches specialist results, and saves transcripts to
`demo/output`.

## Inspiration

This project is inspired by Google's Gemma concurrent agents demo:
[google-gemma/cookbook/apps/concurrent](https://github.com/google-gemma/cookbook/tree/main/apps/concurrent).
Thanks to the Gemma team for publishing a clear terminal-first example of
running several local model slots in parallel.

## Agents

Default agents use Greek-god names:

- `athena` - analysis stage in iterative mode
- `hephaestus` - implementation stage in iterative mode
- `apollo` - review and judging stage
- `hermes` - additional independent worker in team mode

## Modes

- `iterative`: Athena -> Hephaestus -> Apollo. Each stage receives only the
  original request plus the previous stage output.
- `team`: all workers receive the same prompt independently, then Apollo reviews
  the answers and selects or merges the best result.

## Start llama-server

Run `llama-server` separately. Example:

```powershell
cd C:\llm\llama.cpp-cuda

.\llama-server.exe `
  -hf unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL `
  -cmoe `
  -ngl all `
  -c 40000 `
  -np 5 `
  -fa on `
  -ctk q8_0 `
  -ctv q8_0 `
  --metrics `
  --jinja `
  --reasoning off `
  --host 127.0.0.1 `
  --port 8080 `
  -v
```

## Launch the agent loop

```powershell
.\run-agent-loop.ps1 -Mode iterative -Port 8080
```

With Windows Terminal tabs:

```powershell
.\run-agent-loop.ps1 -Mode team -Port 8080 -UseWindowsTerminal
```

Dry-run without opening windows:

```powershell
.\run-agent-loop.ps1 -Mode iterative -Port 8080 -NoServerCheck -DryRun
```

Set a custom agent timeout:

```powershell
.\run-agent-loop.ps1 -Mode team -Port 8080 -TaskTimeout 3600
```

## Orchestrator Commands

```text
/mode iterative  # Athena -> Hephaestus -> Apollo
/mode team       # same prompt to workers, then Apollo reviews
/agents          # show active agents
/help            # show commands
/exit            # stop orchestrator and specialists
```

## Manual Launch

```powershell
# Dashboard
.\.venv\Scripts\python.exe demo\agent_loop_dashboard.py `
  --server-url http://127.0.0.1:8080 `
  --agents athena,hephaestus,apollo,hermes

# Orchestrator
.\.venv\Scripts\python.exe demo\agent_loop_orchestrator.py `
  --mode iterative `
  --agents athena,hephaestus,apollo,hermes `
  --review-agent apollo `
  --task-timeout 1800 `
  --api-url http://127.0.0.1:8080/v1/chat/completions

# Specialists: run each in its own terminal
.\.venv\Scripts\python.exe demo\agent_loop_specialist.py --name athena --color "1;34"
.\.venv\Scripts\python.exe demo\agent_loop_specialist.py --name hephaestus --color "1;32"
.\.venv\Scripts\python.exe demo\agent_loop_specialist.py --name apollo --color "1;33"
.\.venv\Scripts\python.exe demo\agent_loop_specialist.py --name hermes --color "1;35"
```
