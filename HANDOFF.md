# Session handoff note

The Claude Code conversation that built this pipeline lives on the Mac
(project folder `~/Desktop/Algoverse/Persona`, which contains this repo).

**Session ID:** `75352159-9a8f-4403-9c9d-1905be9c518d`

## To pick that conversation back up

- **On the Mac (terminal):** `cd ~/Desktop/Algoverse/Persona && claude --resume 75352159-9a8f-4403-9c9d-1905be9c518d`
  (or `claude --continue` for the most recent session, or `claude --resume` for a picker)
- **Into the desktop app:** resume it in the terminal as above, then type `/desktop`
  to hand the running session over to the desktop app's chat UI.
- **To the cloud / another machine:** resume it in the terminal, then use `/teleport`
  to push it to claude.ai/code; from any other machine, `claude --teleport <session-id>`
  (or **Open in > Terminal** on the web) pulls it down. Note: a teleport creates a
  local copy — history doesn't sync back automatically.

## If you just want to continue the WORK (recommended on the GPU box)

You don't need the old conversation. Clone this repo and start fresh:

```bash
claude
```

A new session reads `README.md` (setup + pipeline commands) and `CLAUDE.md`
(guardrails). Current state: grader gate PASSED (81.73/71.71/59.27 vs paper's
81.72/71.72/59.17), all 20 tests green, pilot NOT yet run. Next step:
`python -m src.run --variant persona_summary --backend vllm`, then the text
variant, then grade + report (see README).
