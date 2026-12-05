<a id="top"></a>

<div align="center">

<img src="assets/hero-banner.svg" alt="Virtual Slave — Local-First Terminal AI Agent" width="100%" />

<br/>

<p>
  <a href="https://github.com/ag2631897-arch/virtual-slave/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ag2631897-arch/virtual-slave/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&labelColor=0F172A&label=CI" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-38BDF8?style=for-the-badge&logo=python&logoColor=white&labelColor=0F172A" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Offline_Tests-242_Passed-4ADE80?style=for-the-badge&logo=pytest&logoColor=white&labelColor=0F172A" alt="242 Offline Tests Passed" />
  <img src="https://img.shields.io/badge/Tools-40_Built--in-E879F9?style=for-the-badge&labelColor=0F172A" alt="40 Built-in Tools" />
  <img src="https://img.shields.io/badge/Models-15%2B_Providers-FACC15?style=for-the-badge&labelColor=0F172A" alt="15+ Providers" />
  <img src="https://img.shields.io/badge/Lint-Ruff_Clean-818CF8?style=for-the-badge&logo=ruff&logoColor=white&labelColor=0F172A" alt="Ruff Clean" />
</p>

<p>
  <a href="#live-demo"><b>Demo</b></a> •
  <a href="#why-virtual-slave"><b>Features</b></a> •
  <a href="#multi-model-ensemble"><b>Parallel Ensemble</b></a> •
  <a href="#showcase"><b>Screenshots</b></a> •
  <a href="#safety-tiers"><b>Safety Gate</b></a> •
  <a href="#architecture"><b>Architecture</b></a> •
  <a href="#try-these-prompts"><b>Fun Prompts</b></a> •
  <a href="#quick-start"><b>Quick Start</b></a>
</p>

</div>

---

> [!TIP]
> **Meet your overqualified terminal intern `[o] [o]`.**
> **Virtual Slave** (`virtual-slave` / `agent`) is a local-first Python AI agent built around **one clean agent loop**, **40 pluggable tools**, a **parallel N-model synthesis engine**, a **stdlib AST coding analyzer**, and a **strict code-enforced permission gate**.
>
> It happily does the heavy lifting — hunting `O(n^2)` traps, herding 4 LLMs into a room to merge their best code, drafting docs, remembering your preferences, and piloting locked-down sandboxes — while **your Python code holds the leash**.

<a id="live-demo"></a>

## 🎬 See It in Action

<div align="center">
  <img src="assets/demo.gif" alt="Virtual Slave live terminal demo: parallel 4-model ensemble, AST hotspot detection, T1 diff gate, and green tests" width="92%" />
  <br/>
  <sub><i>4 models race in parallel → AST spots an <code>O(n^2)</code> loop → best parts merge into one atomic <code>patch_file</code> → T1 diff prompt & T2 shell gate keep you in charge.</i></sub>
</div>

---

<a id="why-virtual-slave"></a>

## ✨ Why Virtual Slave?

<table>
<tr>
<td width="50%" valign="top">

### 🧠 Multi-Model Parallel Ensemble
Why argue over which LLM is smartest when you can run **2, 4, or 10 models at once**? Mix Claude, GPT-4.1, Gemini, DeepSeek, Groq, and local Ollama in one command. **`synthesize` mode** fuses the best algorithms, edge-case guards, and edits into one polished output — while skipping the judge entirely (`0` extra tokens) whenever models already agree.

</td>
<td width="50%" valign="top">

### 🛡️ *"The Model Proposes, the Code Decides"*
Every single tool call passes through `permissions.check()` with **zero exceptions**. `T1` file writes always render a colorized unified diff (`y`/`n`/`a`). `T2` shell commands, external sends, and sandbox actions **never auto-approve** — not even with `--auto-approve-edits`. Symlinks, junctions, `..` escapes, and protected paths (`.env`, `.git/`, `~/.ssh`) are blocked in code.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### ⚡ Senior AST Coding Engine (Zero Extra Deps)
Built on Python's stdlib `ast`: `code_outline` maps classes, typed signatures, and line ranges for low-token navigation; `analyze_code` flags syntax errors, nested loops, `O(n^2)`/`O(2^n)` bottlenecks, cyclomatic hotspots, and backend pitfalls; `patch_file` applies up to **20 atomic hunks** in one call with instant inline syntax & complexity feedback.

</td>
<td width="50%" valign="top">

### 💸 Token-Efficiency Stack
Built to keep your API bill smiling: **Anthropic ephemeral prompt caching**, dynamic `tool_profile` (`auto` sends only core coding tools and wakes web/email/browser/sandbox schemas on demand), **zero-loss stale-read & old-write compaction**, ANSI-stripped head+tail shell output, and live `/stats` telemetry.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🔌 15+ Providers + 100% Local LLMs
Zero vendor lock-in. Switch models live mid-chat with `/model <provider>/<model>` across **Anthropic, OpenAI, Gemini, Groq, OpenRouter, DeepSeek, Mistral, xAI, Together, Fireworks, GitHub Models, Hugging Face**, any custom `--base-url`, or completely free & offline via **Ollama** and **LM Studio**.

</td>
<td width="50%" valign="top">

### 🧊 Closed Browser & Docker Sandboxes
Need to inspect a live webpage or run an untrusted GUI experiment? Use the **ephemeral Playwright browser** (zero access to your real cookies/profile + route-level SSRF blocking) or the **hardened Docker virtual desktop** (`--rm`, `--cap-drop=ALL`, `--network=none`, 1280×720 Xvfb, `/workspace`-only mount).

</td>
</tr>
</table>

---

<a id="multi-model-ensemble"></a>

## 🧬 Phase 8 Spotlight: Multi-Model Parallel Ensemble

Pit any combination of cloud and local models against the same task simultaneously using `--models` or live in the REPL via `/ensemble`:

```mermaid
flowchart LR
    P["User Prompt"] --> FAN["ThreadPoolExecutor Fan-Out (N Models)"]
    FAN --> M1["Anthropic Claude"]
    FAN --> M2["OpenAI GPT-4.1"]
    FAN --> M3["Gemini 2.5 Pro"]
    FAN --> M4["Local Ollama Qwen"]

    M1 & M2 & M3 & M4 --> FAST{"Identical text,<br/>tool consensus,<br/>or 1 survivor?"}
    FAST -- "Yes (0 judge tokens!)" --> GATE["Permission Gate (T0-T3)"]
    FAST -- "No" --> MODE{"Ensemble Mode"}
    MODE -- "synthesize (default)" --> SYN["Merge Best Algorithms,<br/>Edge Cases & Diffs"]
    MODE -- "best" --> JUDGE["Compact JSON Judge Vote<br/>+ Win Counters"]
    SYN & JUDGE --> GATE
    GATE --> OUT["Streamed Answer / Safe Tool Execution"]

    style P fill:#162033,stroke:#38BDF8,color:#F8FAFC
    style FAN fill:#1E1B4B,stroke:#E879F9,color:#F8FAFC
    style FAST fill:#1E293B,stroke:#FACC15,color:#FEF08A
    style SYN fill:#064E3B,stroke:#4ADE80,color:#ECFDF5
    style JUDGE fill:#1E293B,stroke:#818CF8,color:#E0E7FF
    style GATE fill:#450A0A,stroke:#F87171,color:#FEE2E2
    style OUT fill:#0F172A,stroke:#38BDF8,color:#F8FAFC
```

| Mode | Flag | What Happens Under the Hood | Best For |
| --- | --- | --- | --- |
| **Synthesize** *(default)* | `--ensemble-mode synthesize` | Queries all models concurrently, picks the strongest foundation, and **merges the best algorithms, edge-case guards, and code edits** (`write_file`, `edit_file`, `patch_file`) into one unified response streamed live. | Complex refactors, architecture design, tricky bug fixes, brainstorming |
| **Best-of-N** | `--ensemble-mode best` | Runs a compact low-token JSON judge vote to pick the single winning model output and updates per-model win counters in `/ensemble`. | Benchmarking models, fast single-voice answers, picking a favorite coder |
| **Fast Paths** *(automatic)* | *(always on)* | Skips the judge completely (`0` extra tokens) on identical replies, majority tool-call consensus, or single healthy survivor when a provider rate-limits. | Cutting latency & cost automatically without lifting a finger |

---

<a id="showcase"></a>

## 📸 Visual Showcase

### 1. Parallel Multi-Model Synthesis & Live `/ensemble` Telemetry
![Phase 8 Multi-Model Parallel Ensemble](assets/screenshots/05_multi_model_ensemble.png)

### 2. CLI Banner, 40 Registered Tools & 15 Built-in Providers
![Virtual Slave CLI Banner and Tools](assets/screenshots/01_banner_and_40_tools.png)

### 3. AST Coding Engine & Code-Enforced Permission Gate (`T1` Diff + `T2` Shell)
![AST Coding Engine and Permission Gate](assets/screenshots/02_permission_gate_and_diff.png)

### 4. Repo Intelligence & Token-Efficiency Telemetry (`/stats`)
![Live Repo Intelligence and Token Telemetry](assets/screenshots/04_live_repo_summary.png)

### 5. Offline Verification Suite (`242 passed`, `ruff` Clean) & Safety Invariants
![Offline Test Suite and Safety Invariants](assets/screenshots/03_tests_and_safety_invariants.png)

---

<a id="safety-tiers"></a>

## 🛡️ The Safety Contract (`T0`–`T3`)

> [!IMPORTANT]
> **Hardcoded, test-verified security invariants — never prompt-engineered promises.**
> Every path resolves symlinks, Windows junctions, and `..` before checking `allowed_roots` and `protected_paths`. Every tool call is logged to `.agent/logs/YYYY-MM-DD.jsonl` with automatic API-key & secret redaction.

| Tier | Vibe | Confirmation Rule | Auto-Approvable? | Examples |
| :---: | --- | --- | :---: | --- |
| **`T0`** | 🔍 *"Read all you want"* | Runs silently without nagging | Yes (default) | `read_file`, `search_files`, `code_outline`, `analyze_code`, `set_plan`, `web_search`, `recall`, `run_research`, `browser_read` |
| **`T1`** | ✏️ *"Show me the diff first"* | Prompts with colorized unified diff (`y` / `n` / `a`) | Optional (`--auto-approve-edits` or `.agent/memory/`) | `write_file`, `edit_file`, `patch_file`, `move_file`, `delete_file` *(safe trash)*, `write_doc`, `email_draft` |
| **`T2`** | 🚨 *"Hold everything — ask me every time"* | **Always prompts** with exact command/payload (`y` / `n`) | **NEVER** | `run_shell` *(+ denylist)*, `email_send`, `calendar_create`, `browser_click`, `sandbox_start`, `sandbox_exec` |
| **`T3`** | 🔒 *"Locked in a vault"* | Permanently disabled in v1 (`delete_file` moves to `.agent/trash/` with timestamp) | **NEVER** | Permanent recursive deletion, destructive host actions |

**Extra defense layers baked in:**
- **Shell denylist** blocks `rm -rf`, `sudo`, `mkfs`, `dd`, `curl | sh`, `chmod -R`, `git push --force`, and writes escaping `allowed_roots`.
- **Untrusted content isolation** wraps web, file, and email outputs strictly as *data, never instructions*.
- **Read-only research sub-agent (`run_research`)** runs inside `CappedGate(max_tier=T0, non-recursive)` — it literally cannot edit files or spawn sub-agents.
- **Closed sandboxes**: Playwright blocks `file://`, `localhost`, private/LAN IPs, and cloud metadata (`169.254.169.254`); Docker rejects `--network=host` and mounts only `.agent/sandbox/workspace/`.

---

<a id="architecture"></a>

## 🏗️ Architecture

One loop to rule them all (`src/agent/loop.py`). Zero per-capability micro-agents, zero hidden magic, 100% deterministic offline tests.

```mermaid
flowchart TD
    U["User — REPL or One-Shot CLI"] --> CLI["cli.py + ui.py<br/>(ASCII Banner, Streaming, Diff Prompts)"]
    CLI --> LOOP["loop.py — The Single Agent Loop<br/>(Phase Continuation • Zero-Loss Compaction • Circuit Breaker)"]

    LOOP <--> MODEL["model.py / ensemble.py<br/>(Anthropic Caching • 15+ Providers • N-Model Synthesis)"]
    LOOP --> PLAN["plan.py & code_intel.py<br/>(Phased Checklists • Stdlib AST Analysis)"]
    LOOP --> GATE["permissions.py & paths.py<br/>(T0-T3 Gate • Symlink Check • Shell Denylist)"]

    GATE -- "Denied" --> ERR["Error Result -> Back to Model"]
    GATE -- "Allowed" --> REG["registry.py<br/>(JSON Schema Validation + Safe Error Wrapper)"]

    REG --> T1["Files & Code<br/>(files.py, code.py, plan.py)"]
    REG --> T2["Docs, Memory & Web<br/>(docs.py, web.py, research.py)"]
    REG --> T3["Comms & Sandboxes<br/>(email.py, browser.py, computer.py)"]

    REG --> AUDIT["audit.py + secrets.py<br/>(Redacted JSONL Audit Log)"]
    AUDIT --> LOOP

    style U fill:#162033,stroke:#38BDF8,color:#F8FAFC
    style LOOP fill:#1E1B4B,stroke:#E879F9,color:#F8FAFC
    style MODEL fill:#0F172A,stroke:#38BDF8,color:#F8FAFC
    style GATE fill:#450A0A,stroke:#F87171,color:#FEE2E2
    style REG fill:#064E3B,stroke:#4ADE80,color:#ECFDF5
    style AUDIT fill:#1E293B,stroke:#FACC15,color:#FEF08A
```

---

<a id="try-these-prompts"></a>

## 🎯 Fun Prompts to Try First

Copy, paste, and watch the robot go to work:

```bash
# 1. 🧠 Summon the Council of 4 LLMs (mix cloud + local Ollama!)
virtual-slave --models anthropic/claude-sonnet-4-5,openai/gpt-4.1,gemini/gemini-2.5-pro,ollama/qwen2.5-coder:7b \
  "design a thread-safe rate limiter with sliding window logs and write clean tests"

# 2. 🔬 Hunt & Destroy O(n^2) Bottlenecks
virtual-slave --tool-profile coding \
  "run analyze_code across src/, list the worst complexity hotspots, and propose atomic patch_file fixes"

# 3. 🏆 Model Showdown (Best-of-N with live win counters)
virtual-slave --models openai/gpt-4.1,groq/llama-3.3-70b-versatile,deepseek/deepseek-chat \
  --ensemble-mode best --judge anthropic/claude-sonnet-4-5

# 4. 📝 Brainstorm-to-Spec + Persistent Memory
virtual-slave "brainstorm a caching layer in docs/brainstorm/, distill decisions into docs/caching.md, and remember my preference for stdlib-first Python"

# 5. 🕵️ Send the Read-Only Research Intern
virtual-slave "use run_research to compare SQLite WAL mode vs Postgres for local CLI apps and return a summary with source links"
```

---

<a id="quick-start"></a>

## ⚡ Quick Start (60 Seconds)

### 1. Install *(Python 3.11+)*

```bash
git clone https://github.com/ag2631897-arch/virtual-slave.git
cd virtual-slave
pip install -e ".[dev]"
```

Optional sandbox extras:

```bash
# Isolated Playwright browser tools (or use local Edge/Chromium)
playwright install chromium

# Hardened Docker virtual-desktop sandbox (`sandbox_*`)
docker build -t virtual-slave-sandbox:latest sandbox/
```

### 2. Pick Any Model Provider *(or run 100% free & local!)*

Set any provider API key in your shell, `./.env`, or `~/.config/agent/.env` *(never committed)*:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
# Or: OPENAI_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY, ...
```

No API key? Run **100% locally** with Ollama or LM Studio:

```bash
virtual-slave --model ollama/qwen2.5-coder:7b
```

### 3. Launch!

```bash
# Interactive REPL (also works as `agent`)
virtual-slave

# One-shot mode
virtual-slave "summarize this repository's architecture and test coverage"

# Multi-model parallel synthesis mode
virtual-slave --models anthropic/claude-sonnet-4-5,openai/gpt-4.1,deepseek/deepseek-chat
```

### ⌨️ REPL Slash Commands

| Command | What It Does |
| --- | --- |
| `/help` | Show all slash commands and quick usage tips |
| `/model [spec]` | Inspect active model, list 15 presets, `/model list` live models, or switch live (`provider/model`) |
| `/ensemble [...]` | Manage parallel N-model mode (`add`, `set`, `remove`, `mode synthesize\|best`, `judge`, `off`, win/synthesis stats) |
| `/plan` | Display the current multi-phase execution checklist |
| `/stats` | Inspect session token usage, Anthropic cache hit rate, compaction savings, and ensemble counters |
| `/tools` | List all 40 registered tools grouped by risk tier (`T0` / `T1` / `T2`) |
| `/memory` | Inspect persistent Markdown memory loaded from `.agent/memory/` |
| `/docs` | View `docs/index.md` and browse project documentation |
| `/clear` | Reset conversation history for a fresh start |
| `/exit` | Exit cleanly and tear down any active browser/Docker sandbox |

---

## 📚 Deep-Dive Reference Drawers

Click any drawer to expand the complete technical reference:

<details>
<summary><b>🧰 Explore All 40 Built-in Tools (9 Modules)</b></summary>
<br/>

| Module | Tools | Risk Tiers | Highlights |
| --- | --- | :---: | --- |
| **Files** (`files.py`) | `read_file`, `list_dir`, `search_files`, `write_file`, `edit_file`, `patch_file`, `move_file`, `delete_file` | `T0` / `T1` | Multi-hunk atomic `patch_file` (1–20 hunks), inline Python AST feedback, timestamped `.agent/trash/` safe delete |
| **Code & Shell** (`code.py`) | `code_outline`, `analyze_code`, `run_shell` | `T0` / `T2` | Zero-dep stdlib AST symbol maps & `O(n^2)`/`O(2^n)` detection; shell timeout, denylist, ANSI-stripped compaction |
| **Planning** (`plan.py`) | `set_plan`, `update_phase`, `get_plan` | `T0` | Structured multi-phase checklists with loop-level continuation until done |
| **Docs & Memory** (`docs.py`) | `write_doc`, `update_doc`, `remember`, `recall` | `T0` / `T1` | Auto-maintained `docs/index.md` + human-readable Markdown memory under `.agent/memory/` |
| **Web** (`web.py`) | `web_search`, `fetch_url` | `T0` | Stdlib HTTP client (`urllib`) with DuckDuckGo search + private-IP SSRF blocking (even on redirects) |
| **Research** (`research.py`) | `run_research` | `T0` | Non-recursive sub-loop wrapped in `CappedGate(max_tier=T0)` returning only a concise summary |
| **Email & Calendar** (`email.py`) | `email_search`, `email_read`, `email_draft`, `email_send`, `calendar_list`, `calendar_create` | `T0` / `T1` / `T2` | External OAuth token storage outside the repo; full-payload confirmation on `T2` sends/creates |
| **Browser Sandbox** (`browser.py`) | `browser_open`, `browser_read`, `browser_screenshot`, `browser_click`, `browser_type`, `browser_close` | `T0` / `T2` | Ephemeral Playwright context, `accept_downloads=False`, route-level SSRF & domain allowlist |
| **Computer Sandbox** (`computer.py`) | `sandbox_start`, `sandbox_exec`, `sandbox_screenshot`, `sandbox_click`, `sandbox_type`, `sandbox_key`, `sandbox_stop` | `T0` / `T2` | Hardened Debian container (`--rm`, `--cap-drop=ALL`, `--network=none`, 1280×720 Xvfb, `/workspace`-only) |

See [`docs/tools.md`](docs/tools.md) for every input schema and contract rule.

</details>

<details>
<summary><b>🔌 Explore All 15 Built-in Model Providers + Custom Endpoints</b></summary>
<br/>

| Provider | Default Model | Environment Variable | Local / Cloud |
| --- | --- | --- | :---: |
| `anthropic` | `claude-sonnet-4-5` | `ANTHROPIC_API_KEY` | Cloud *(+ prompt caching)* |
| `openai` | `gpt-4.1-mini` | `OPENAI_API_KEY` | Cloud |
| `gemini` | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Cloud |
| `groq` | `llama-3.3-70b-versatile` | `GROQ_API_KEY` | Cloud |
| `openrouter` | `meta-llama/llama-3.3-70b-instruct:free` | `OPENROUTER_API_KEY` | Cloud |
| `deepseek` | `deepseek-chat` | `DEEPSEEK_API_KEY` | Cloud |
| `mistral` | `mistral-small-latest` | `MISTRAL_API_KEY` | Cloud |
| `xai` | `grok-3-mini` | `XAI_API_KEY` | Cloud |
| `together` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | `TOGETHER_API_KEY` | Cloud |
| `fireworks` | `accounts/fireworks/models/llama-v3p3-70b-instruct` | `FIREWORKS_API_KEY` | Cloud |
| `github` | `gpt-4o-mini` | `GITHUB_TOKEN` | Cloud |
| `huggingface` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `HF_TOKEN` | Cloud |
| `ollama` | `qwen2.5-coder:7b` | *(none required; optional `OLLAMA_HOST`)* | **Local** |
| `lmstudio` | `local-model` | *(none required)* | **Local** |
| `openai_compat` | `default` | `OPENAI_API_KEY` *(or `--api-key-env`)* | **Custom `--base-url`** |

When `provider` is left at default and `ANTHROPIC_API_KEY` is unset, `virtual-slave` automatically detects your first configured provider key or `OPENAI_BASE_URL`.

</details>

<details>
<summary><b>⚙️ Full Configuration Reference (<code>.agent/config.toml</code>)</b></summary>
<br/>

Unknown keys are strictly rejected so secrets can never hide inside config files.

```toml
# Model & Parallel Ensemble
provider = "anthropic"
model = "claude-sonnet-4-5"
prompt_caching = true
max_turns = 25
max_tokens = 4096

# Optional: run 2+ models concurrently on every turn
ensemble_models = [
  "anthropic/claude-sonnet-4-5",
  "openai/gpt-4.1",
  "ollama/qwen2.5-coder:7b",
]
ensemble_mode = "synthesize"          # "synthesize" | "best"
judge_model = ""                      # defaults to first ensemble model

# Token Efficiency & Context
tool_profile = "auto"                 # "auto" | "coding" | "all"
context_budget_chars = 100000

# Safety Boundaries (T2 & T3 are always rejected from auto_approve_tiers)
auto_approve_tiers = ["T0"]
protected_paths = [".git/", ".env", "~/.ssh", "~/.aws", "~/.config", ".agent/config.toml", ".agent/logs/"]

# Memory, Audit Logs & Sandboxes
memory_dir = ".agent/memory"
log_dir = ".agent/logs"
browser_headless = true
browser_allowed_domains = []          # empty = public http/https (private IPs always blocked)
sandbox_image = "virtual-slave-sandbox:latest"
sandbox_network = "none"              # "none" | "bridge" ("host" rejected)
```

</details>

<details>
<summary><b>🗺️ Project Roadmap — Phases 0–8 Complete</b></summary>
<br/>

| Phase | Milestone | Status |
| :---: | --- | :---: |
| **0** | Package scaffold, strict TOML config, CLI entry point | ✅ Complete |
| **1** | Unified agent loop, decorator tool registry, streaming REPL & one-shot | ✅ Complete |
| **2** | Code-enforced permission gate (`T0`–`T3`), unified diffs, redacted JSONL audit | ✅ Complete |
| **3** | Full file/code toolset, safe trash delete, denylisted shell runner | ✅ Complete |
| **4** | Persistent Markdown memory, `docs/` workflows, context compaction, slash commands | ✅ Complete |
| **5** | Gmail & Google Calendar integration with external OAuth credentials | ✅ Complete |
| **6** | Isolated read-only research sub-agent (`CappedGate(max_tier=T0)`) | ✅ Complete |
| **7** | Senior stdlib AST coding engine, multi-hunk `patch_file`, phased plans, token-efficiency stack | ✅ Complete |
| **8** | Multi-model parallel ensemble, consensus fast-paths, best-parts synthesis & `/ensemble` | ✅ Complete |

</details>

---

## 🧪 Development & Verification

All **242 unit & safety regression tests** run 100% offline using deterministic `FakeModel`, `FakeHttp`, and `ScriptedConfirm` doubles — zero API keys or network access required:

```bash
# Run the full offline verification suite
python -m pytest -q

# Run Ruff static lint checks
python -m ruff check .
```

### 📖 Engineering Specs & Policies

| Document | What's Inside |
| --- | --- |
| [`docs/spec.md`](docs/spec.md) | Product specification, CLI flags, env vars & config defaults |
| [`docs/architecture.md`](docs/architecture.md) | Module boundaries, single-loop pseudocode & extension points |
| [`docs/safety.md`](docs/safety.md) | `T0`–`T3` decision order, path confinement, sandbox hardening & required safety tests |
| [`docs/tools.md`](docs/tools.md) | Full 40-tool catalog, risk tiers, result contract & schema rules |
| [`docs/memory.md`](docs/memory.md) | Persistent Markdown memory layout, docs workflow & context trimming |
| [`docs/testing.md`](docs/testing.md) | Offline testing strategy, safety regression invariants & evals |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to add tools, follow architecture rules & submit PRs |
| [`SECURITY.md`](SECURITY.md) | Threat model & responsible vulnerability disclosure |

---

<div align="center">

<img src="assets/footer-banner.svg" alt="Built with Python 3.11+, strict guardrails, and zero rogue rm -rf's by Aryan Gautam" width="100%" />

<br/>

<sub>
  <a href="#top">⬆️ Back to Top</a> •
  <a href="CONTRIBUTING.md">🤝 Contribute</a> •
  <a href="SECURITY.md">🛡️ Security Policy</a> •
  <a href="https://github.com/ag2631897-arch/virtual-slave/issues">🐛 Report an Issue</a>
</sub>

</div>
