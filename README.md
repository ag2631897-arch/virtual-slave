# Virtual Slave (`virtual-slave` / `agent`)

A local-first terminal AI agent built in Python around **one core agent loop**, a **pluggable 40-tool registry**, a **parallel multi-model ensemble & best-parts synthesis engine**, a **strict code-enforced permission gate**, and a **stdlib AST coding & token-efficiency engine**.

Designed for a single developer working locally—covering multi-model parallel synthesis across any number of cloud/local models, senior-level codebase analysis & atomic multi-hunk editing, phased execution plans, documentation & brainstorming, web research, persistent Markdown memory, Gmail & Google Calendar integration, an isolated Playwright browser sandbox, and a hardened Docker virtual-desktop computer sandbox.

---

## Screenshots

### CLI Banner, 40 Registered Tools & 15 Model Providers
![Virtual Slave CLI Banner and Tools](assets/screenshots/01_banner_and_40_tools.png)

### AST Coding Engine & Code-Enforced Permission Gate (`T1` Diff + `T2` Shell)
![AST Coding Engine and Permission Gate](assets/screenshots/02_permission_gate_and_diff.png)

### Offline Verification Suite (`234 passed`, `ruff` Clean) & Safety Invariants
![Offline Test Suite and Safety Invariants](assets/screenshots/03_tests_and_safety_invariants.png)

### Live Terminal Session Summarizing the Repository
![Live Terminal Session](assets/screenshots/04_live_repo_summary.png)

---

## Highlights

- **Single Agent Loop (`src/agent/loop.py`)** — One unified loop handles streaming model responses, tool dispatch, phase-completion continuation, zero-loss stale-read/old-write context compaction, token accounting, consecutive-error circuit breaking, and turn limits.
- **Multi-Model Parallel Ensemble & Best-Parts Synthesis (`src/agent/ensemble.py`)** — Run **any number of AI models simultaneously** across any mix of cloud and local providers (`--models` or `/ensemble`):
  - **`synthesize` mode (default):** Queries all configured models concurrently via `ThreadPoolExecutor`, evaluates every output, and merges the best algorithms, edge-case guards, fixes, and explanations into ONE polished unified response—for both **final answers** (streamed live) and **code-writing tool calls** (`write_file`, `edit_file`, `patch_file`).
  - **`best` mode:** Uses a compact low-token JSON judge vote to pick the single winning model output and tracks per-model win counters.
  - **Smart fast paths & resilience:** Skips the judge completely (0 extra tokens) on identical text, majority tool-call consensus, or single surviving response; survives partial provider failures/rate limits; aggregates `TokenUsage` across all members and the judge; every synthesized/winning tool call still goes through the permission gate.
- **Senior Coding Engine & Phased Feedback Loops**
  - **AST Code Intelligence (`code_intel.py`)**: `code_outline` generates compact symbol/signature/line-range maps; `analyze_code` statically flags syntax errors, nested loops, $O(n^2)$/$O(2^n)$ anti-patterns, cyclomatic complexity hotspots, and backend/security pitfalls—zero extra dependencies.
  - **Atomic Multi-Hunk Editing (`patch_file`)**: Apply 1–20 exact-match edits in a single tool call with one unified diff and instant inline Python syntax/complexity feedback after `write_file`, `edit_file`, and `patch_file`.
  - **Multi-Phase Task Tracker (`plan.py`)**: `set_plan`, `update_phase`, and `get_plan` keep long tasks structured with verifiable phases and `/plan` visibility.
- **Token-Efficiency Stack** — Anthropic ephemeral prompt caching (`prompt_caching`), cross-provider `TokenUsage` tracking (`/stats`), dynamic `tool_profile` (`auto` / `coding` / `all`) that only sends domain tools on demand, stale-read compaction, and ANSI-stripped head+tail shell compaction.
- **40 Built-in Tools across 9 Modules** — Registered via `@tool(name, description, schema, tier)` with strict JSON Schema validation (`additionalProperties: false`).
- **Code-Enforced Permission Gate (`T0`–`T3`)** — *"The model proposes, the code decides."*
  - **T0 (Read-only):** Runs without prompting (file reads, search, AST analysis, planning, web search, memory recall, isolated browser reading).
  - **T1 (Scoped writes):** Prompts for confirmation with a colorized unified diff (`y` / `n` / `a`). Protected paths and `allowed_roots` are enforced after resolving symlinks, junctions, and `..`.
  - **T2 (Shell, external sends, interactive sandbox actions):** Always prompts—never auto-approved, even with `--auto-approve-edits`. Includes a shell denylist (`rm -rf`, `sudo`, `curl | sh`, `git push --force`, etc.).
  - **T3 (Destructive):** Disabled in v1 (`delete_file` safely moves files to `.agent/trash/` with a timestamp).
- **15 Built-in Model Providers + Custom OpenAI-Compatible Endpoints** — Works out of the box with Anthropic, OpenAI, Gemini, Groq, OpenRouter, DeepSeek, Mistral, xAI, Together, Fireworks, GitHub Models, Hugging Face, Ollama, LM Studio, or any custom `--base-url`. Switch live in the REPL via `/model <provider>/<model>`.
- **Closed Browser & Computer Sandboxes**
  - **Isolated Browser (`browser_*`)**: Ephemeral Playwright context with zero access to host cookies/profiles/downloads and route-level SSRF protection (blocks `file://`, `localhost`, private/LAN IPs, cloud metadata).
  - **Closed Docker Desktop (`sandbox_*`)**: Ephemeral hardened Debian container (`--rm`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--network=none` by default, 1280×720 Xvfb virtual display, `/workspace`-only bind mount).
- **Persistent Markdown Memory & Docs Workflow** — Human-readable files in `.agent/memory/` (`profile.md`, `preferences.md`, `projects/`, `topics/`) plus structured `docs/` maintenance (`docs/index.md`).
- **Read-Only Research Sub-Agent (`run_research`)** — Spawns a non-recursive sub-loop wrapped in `CappedGate(max_tier=T0)` that cannot mutate parent plans or files and returns only a concise summary.
- **Redacted JSONL Audit Log** — Every tool call logs timestamp, redacted args, tier, decision, duration, and status to `.agent/logs/YYYY-MM-DD.jsonl`.
- **242 Offline Tests** — Deterministic `FakeModel`, `FakeHttp`, and `ScriptedConfirm` doubles cover loop behavior, multi-model parallel ensemble & synthesis, coding engine, safety boundaries, tools, memory, sandboxes, and CLI UX with zero network calls.

---

## Architecture

```text
User (REPL / One-Shot CLI)
         │
         ▼
   src/agent/cli.py  ──▶  ui.py (ANSI banner, streaming, diff prompts)
         │
         ▼
   src/agent/loop.py (Single loop, phase feedback, token compaction & stats)
         │
         ├──▶ model.py (Anthropic SDK + prompt caching + 15-provider OpenAI-compat)
         ├──▶ ensemble.py (Parallel N-model fan-out, consensus fast-paths, best-parts synthesis)
         ├──▶ permissions.py (T0–T3 gate, path confinement, shell denylist)
         ├──▶ registry.py (JSON Schema validation + safe error wrapping)
         ├──▶ code_intel.py & plan.py (Stdlib AST analysis + phased task tracker)
         ├──▶ audit.py (Redacted JSONL logging)
         └──▶ tools/
                ├── files.py      (read, list, search, write, edit, patch, move, delete)
                ├── code.py       (code_outline, analyze_code, run_shell)
                ├── plan.py       (set_plan, update_phase, get_plan)
                ├── docs.py       (write_doc, update_doc, remember, recall)
                ├── web.py        (web_search, fetch_url with SSRF protection)
                ├── research.py   (run_research read-only T0 sub-agent)
                ├── email.py      (email_search/read/draft/send, calendar_list/create)
                ├── browser.py    (isolated Playwright browser sandbox)
                └── computer.py   (hardened Docker virtual-desktop sandbox)
```

---

## Quick Start

### 1. Install

Requires **Python 3.11+**.

```bash
pip install -e ".[dev]"
```

If you want to use the isolated Playwright browser tools, install a Playwright browser binary (or use local Edge/Chromium):

```bash
playwright install chromium
```

To use the closed Docker computer sandbox (`sandbox_*`), build the hardened sandbox image:

```bash
docker build -t virtual-slave-sandbox:latest sandbox/
```

### 2. Configure a Model Provider

Export any supported provider API key (or put it in a local `.env` or `~/.config/agent/.env` — never committed):

```bash
# Pick any provider (auto-detected when ANTHROPIC_API_KEY is unset)
export ANTHROPIC_API_KEY="sk-ant-..."
# or OPENAI_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY, ...
```

Or run completely locally with **Ollama** or **LM Studio** (no API key required):

```bash
virtual-slave --model ollama/qwen2.5-coder:7b
```

### 3. Run

```bash
# Start interactive REPL (also available as `agent`)
virtual-slave

# One-shot mode
virtual-slave "analyze src/agent/ for complexity hotspots and summarize the architecture"

# Switch providers, models, or tool profiles
virtual-slave --model groq/llama-3.3-70b-versatile --tool-profile coding
virtual-slave --base-url http://localhost:1234/v1 --model local-model

# Run multiple AI models simultaneously and merge the best parts (default: synthesize)
virtual-slave --models anthropic/claude-sonnet-4-5,openai/gpt-4.1,gemini/gemini-2.5-pro,deepseek/deepseek-chat

# Pick the single best output using a dedicated judge (mix cloud + local Ollama models)
virtual-slave --models openai/gpt-4.1,groq/llama-3.3-70b-versatile,ollama/qwen2.5-coder:7b --ensemble-mode best --judge openai/gpt-4.1
```

### REPL Slash Commands

| Command | Description |
| --- | --- |
| `/help` | Show available slash commands |
| `/model [spec]` | Show active model, list presets, `/model list`, or switch live (`provider/model`) |
| `/ensemble [...]` | Manage parallel multi-model mode (`add`, `set`, `remove`, `mode synthesize\|best`, `judge`, `off`, or inspect win/synthesis stats) |
| `/plan` | Show the current multi-phase execution checklist |
| `/stats` | Show token usage, cache hits, ensemble counters, and session telemetry |
| `/tools` | List registered tools and their risk tiers |
| `/memory` | Show loaded persistent memory and index |
| `/docs` | Show `docs/index.md` and list docs |
| `/clear` | Reset the conversation history |
| `/exit` | Exit the REPL cleanly (tears down any active sandbox) |

---

## Configuration (`.agent/config.toml`)

All configuration keys are strictly validated (unknown keys are rejected so secrets cannot hide in config). Key options include:

- `provider`, `model`, `base_url`, `api_key_env`, `max_turns`, `max_tokens`
- `ensemble_models` (list of 2+ `provider/model` specs to run in parallel), `ensemble_mode` (`"synthesize"` or `"best"`), `judge_model` (optional judge/synthesizer override)
- `tool_profile` (`"auto"`, `"coding"`, `"all"`), `prompt_caching` (`true` by default)
- `allowed_roots`, `protected_paths`, `auto_approve_tiers` (only `T0` / `T1`; `T2` & `T3` are rejected)
- `memory_dir`, `log_dir`, `context_budget_chars`
- `browser_allowed_domains`, `browser_headless`
- `sandbox_image`, `sandbox_network` (`"none"` or `"bridge"` only; host networking is rejected)

See [`docs/spec.md`](docs/spec.md), [`docs/architecture.md`](docs/architecture.md), [`docs/safety.md`](docs/safety.md), [`docs/tools.md`](docs/tools.md), and [`docs/memory.md`](docs/memory.md) for full specifications.

---

## Development & Testing

```bash
# Run the full offline test suite (242 tests)
pytest -q

# Run linter
ruff check .
```

---

## License

Built by Aryan Gautam.
