# Build plan

Rule: work only on the current phase. At the end, tick the checks, run pytest -q, report, and stop.

Current phase: complete (Phases 0-8)

## Phase 0: Scaffold
- [x] pyproject.toml with the anthropic SDK, pytest and ruff; src/agent/ package; tests/ folder
- [x] cli.py with an `agent` entry point that prints a version
- [x] config.py loads .agent/config.toml with defaults from docs/spec.md
- [x] .gitignore covers .env, .agent/, __pycache__
- [x] pytest -q runs and passes with one smoke test

## Phase 1: Loop and read-only tools
- [x] registry.py: decorator that registers name, description, schema, tier
- [x] loop.py: send messages, execute tool_use blocks, return tool_result blocks, repeat until the model stops or max_turns is hit
- [x] Tools: read_file, web_search, fetch_url (all T0)
- [x] REPL with streaming output, plus one-shot mode
- [x] Tool errors return as error results; the loop never crashes on a bad tool call
- [x] Tests use a fake model client so no network or API key is needed

## Phase 2: Permissions and write_file
- [x] permissions.py implements the decision order in docs/safety.md
- [x] Confirmation prompt with diff preview; y, n, a handling
- [x] Protected paths and allowed_roots enforced with symlink and ".." resolution
- [x] Audit log, one JSON line per tool call, with secret redaction
- [x] write_file added as T1
- [x] All required tests in docs/safety.md pass

## Phase 3: Code and file tools
- [x] list_dir, search_files, edit_file, move_file
- [x] delete_file moves to .agent/trash/
- [x] run_shell with timeout, truncation and the denylist
- [x] Demo: agent fixes a failing test in tests/fixtures/sample_repo

## Phase 4: Memory and docs
- [x] memory.py with startup loading, remember and recall
- [x] write_doc, update_doc, and docs/index.md maintenance
- [x] Context trimming with stubs
- [x] Slash commands: /help, /tools, /memory, /docs, /clear, /exit
- [x] Demo: a fact told in session 1 is recalled in session 2

## Phase 5: Email and calendar
- [x] Read-only first: email_search, email_read, calendar_list
- [x] Then email_draft
- [x] Then email_send and calendar_create as T2 with full-message confirmation
- [x] Credentials via environment or OAuth token file outside the repo

## Phase 6: Sub-agents (optional)
- [x] A research tool that runs a separate loop and returns only a summary
- [x] Sub-agent inherits the permission gate and cannot raise its own tier

## Phase 7: Senior Coding Engine, Phased Feedback Loops & Token Efficiency
- [x] Multi-phase task plan tracker (`plan.py`) and T0 planning tools (`set_plan`, `update_phase`, `get_plan`) with loop-level continuation until phases complete (respecting denials and blockers)
- [x] Stdlib AST code intelligence (`code_intel.py`), `code_outline` (T0), and `analyze_code` (T0) detecting syntax errors, nested loops, O(n^2)/O(2^n) anti-patterns, cyclomatic complexity, and backend/security pitfalls
- [x] Atomic multi-hunk `patch_file` (T1 with unified diff preview) and instant inline Python syntax/complexity feedback after `write_file`, `edit_file`, and `patch_file`
- [x] Token efficiency stack: Anthropic ephemeral prompt caching (`prompt_caching`), `TokenUsage` tracking across providers, dynamic `tool_profile` (`auto`/`coding`/`all`), zero-loss stale-read & old-write compaction in `trim_messages`, expanded skip dirs, ANSI-stripped head+tail shell compaction
- [x] Senior backend/algorithmic system prompt (`prompt.py`), CLI `--tool-profile` / `--max-turns`, REPL `/plan` and `/stats`, and verbose telemetry
- [x] Zero new third-party dependencies; full test suite and ruff lint pass

## Phase 8: Multi-Model Parallel Ensemble & Best-Parts Synthesis
- [x] `EnsembleModel` (`ensemble.py`) implementing `ModelClient` with concurrent `ThreadPoolExecutor` fan-out across any number of configured models (`N >= 2`) across any mix of providers
- [x] `synthesize` mode merges the best algorithms, edge cases, and details from all candidates into one unified answer or optimal code-edit tool call (`write_file`/`edit_file`/`patch_file`), streaming the final synthesis live
- [x] `best` mode uses a low-token JSON judge vote to select the single winning model output and track per-model win counters
- [x] Token-saving fast paths skip the judge completely on identical text, majority tool-call consensus, or single healthy survivor; fault-tolerant against partial provider failures; aggregates `TokenUsage` across all members and judge
- [x] Config keys (`ensemble_models`, `ensemble_mode`, `judge_model`), CLI flags (`--models`, `--ensemble-mode`, `--judge`), live REPL `/ensemble` management (`add`, `set`, `remove`, `mode`, `judge`, `off`), and compact UI round summaries
- [x] Zero new third-party dependencies; permission gate enforced on every synthesized/winning tool call; full test suite and ruff lint pass

## Dependency log
List each added dependency and why. Empty means none beyond Phase 0.

| Dependency | Phase | Why |
| --- | --- | --- |
| anthropic | 0 | Official SDK for the model API (messages, streaming, tool use). |
| pytest (dev) | 0 | Test runner. |
| ruff (dev) | 0 | Linter. |
| jsonschema | 1 | Validates tool inputs against each tool's JSON Schema before the gate and the tool run. Writing our own validator would be less complete and less safe. |
| playwright | Sandbox | Drives an ephemeral, isolated browser context (Edge/Chromium) with route-level SSRF/domain blocking and isolated downloads/screenshots. |

Web search and page fetching use only the standard library (urllib, html.parser), so no HTTP or HTML library was added.
