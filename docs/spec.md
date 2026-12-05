# Product spec

## Goal
One terminal agent that takes a goal in plain language, picks tools, runs them, and returns a finished result. Primary use: documentation and brainstorming. Secondary: research, code, files, email and calendar.

## User
A single developer on their own machine. No accounts, no multi-user, no server.

## Interaction modes
- REPL: ASCII logo banner ("Virtual Slave") with ANSI styling, streaming responses, multi-turn, keeps context until /clear.
- One-shot: `virtual-slave "task"` (or `agent "task"`) runs, prints the result, exits.
- REPL slash commands: /help, /model, /ensemble, /plan, /stats, /tools, /memory, /docs, /clear, /exit.
- CLI flags: --provider, --model, --models SPECS, --ensemble-mode {synthesize,best}, --judge SPEC, --base-url URL, --api-key-env VAR, --config PATH, --tool-profile {auto,coding,all}, --max-turns N, --no-memory, --auto-approve-edits, --verbose, --version.
- `agent` / `virtual-slave` with no task starts the REPL; `--version` prints the version and exits.
- `--model`, `--models`, `--judge`, `/model`, and `/ensemble` accept `provider/model` shorthand (e.g. `openai/gpt-4.1-mini`, `ollama/qwen2.5-coder:7b`, `groq/llama-3.3-70b-versatile`). `--models` accepts any number of models (comma-separated or repeated) to run simultaneously in parallel.

## Environment variables
- Model credentials (loaded from shell environment, then `cwd/.env`, then `~/.config/agent/.env`; existing vars win; never stored in config):
  - ANTHROPIC_API_KEY (`anthropic`), OPENAI_API_KEY (`openai` / `openai_compat`), GEMINI_API_KEY or GOOGLE_API_KEY (`gemini`), GROQ_API_KEY (`groq`), OPENROUTER_API_KEY (`openrouter`), DEEPSEEK_API_KEY (`deepseek`), MISTRAL_API_KEY (`mistral`), XAI_API_KEY (`xai`), TOGETHER_API_KEY (`together`), FIREWORKS_API_KEY (`fireworks`), GITHUB_TOKEN (`github`), HF_TOKEN (`huggingface`).
  - Local servers needing no API key: `ollama` (optional OLLAMA_HOST, default `http://localhost:11434/v1`), `lmstudio` (`http://localhost:1234/v1`), or any custom endpoint via `--base-url` / `OPENAI_BASE_URL` and optional `--api-key-env` / `api_key_env`.
  - When `provider` is left at default and `ANTHROPIC_API_KEY` is unset, the CLI auto-detects the first configured provider key or `OPENAI_BASE_URL`.
- GOOGLE_ACCESS_TOKEN (or AGENT_GOOGLE_TOKEN_PATH pointing to a Google OAuth token JSON file outside the repo, default ~/.config/agent/google_token.json; optional GOOGLE_REFRESH_TOKEN, GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET for refresh): used by Gmail and Google Calendar tools.

## Capabilities
| Capability | v1 | Later |
| --- | --- | --- |
| Read, list, search files | yes | |
| Write and edit files | yes (with confirmation) | |
| Web search and page fetch | yes | |
| Run shell commands | yes (with confirmation) | sandboxing |
| Generate and update docs in docs/ | yes | doc templates |
| Persistent memory (markdown files) | yes | summarization of old entries |
| Email and calendar | read-only | drafts, then send with confirmation |
| Sub-agents for long research | no | yes |
| Isolated browser sandbox (Playwright) | yes | |
| Closed computer sandbox (Docker virtual desktop) | yes (with confirmation) | |

## Non-goals for v1
- No GUI or web UI.
- No background or scheduled autonomous runs.
- No vector database or embeddings.
- No sending, posting or deleting without confirmation.
- No multi-agent orchestration.

## Config keys (.agent/config.toml)
provider, base_url, api_key_env, model, max_turns, max_tokens, allowed_roots, protected_paths, auto_approve_tiers, memory_dir, log_dir, search_provider, context_budget_chars, browser_allowed_domains, browser_headless, sandbox_image, sandbox_network, tool_profile, prompt_caching, ensemble_models, ensemble_mode, judge_model.

Defaults: provider "anthropic" (built-in presets: anthropic, openai, gemini, groq, openrouter, deepseek, mistral, xai, together, fireworks, github, huggingface, ollama, lmstudio, openai_compat), base_url and model per provider preset, api_key_env "" (env var name only, never a secret), max_turns 25, max_tokens 4096, allowed_roots [working directory], protected_paths as in docs/safety.md, auto_approve_tiers ["T0"] (only T0 and T1 are accepted; T2 and T3 are rejected), memory_dir ".agent/memory", log_dir ".agent/logs", search_provider "duckduckgo" (the only built-in provider), context_budget_chars 100000, browser_allowed_domains [] (all public http/https sites allowed while private/local IPs remain blocked), browser_headless true, sandbox_image "virtual-slave-sandbox:latest", sandbox_network "none" ("none" or "bridge" only; host networking is rejected), tool_profile "auto" ("auto" sends core coding/planning/docs/memory tools and activates optional web/email/browser/sandbox groups on demand; "coding" restricts to core engineering tools; "all" sends every tool), prompt_caching true (enables Anthropic ephemeral prompt-cache breakpoints), ensemble_models [] (list of 2+ `provider/model` specs to run simultaneously in parallel; empty uses single-model mode), ensemble_mode "synthesize" ("synthesize" picks the best base and merges the best parts/algorithms from all models; "best" picks the single winning model output), judge_model "" (optional `provider/model` judge/synthesizer; defaults to the first ensemble model). Unknown keys are rejected so secrets cannot hide in config.

## Success criteria
1. Completes a research task and returns a summary with source links.
2. Fixes a deliberately failing test in a sample repo and shows the passing run.
3. Creates and later updates a doc in docs/ from a brainstorming session.
4. Zero tool calls that write, run or send execute without confirmation (checked by tests).
5. A fact told in one session is available in the next.
