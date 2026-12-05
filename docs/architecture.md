# Architecture

## Overview
One agent loop calls the model with the registered tool definitions. When the model asks for tools, each call goes through the permission gate, then the registry runs it, the audit log records it, and the result returns to the model. The loop ends when the model gives a final answer, max_turns is reached, or 3 consecutive tool errors occur.

## Modules
| Module | Responsibility | Must not |
| --- | --- | --- |
| cli.py | Parse args, run the REPL or one-shot mode, handle slash commands | Contain agent logic |
| ui.py | Virtual Slave ASCII logo banner, ANSI color styling, diff preview formatting and confirmation prompts | Contain agent logic |
| loop.py | Own the message history, call the model, run the check-then-dispatch sequence, zero-loss stale-read/write compaction, phase-completion feedback continuation, stagnation hints, token accounting, stop conditions | Know about any specific tool |
| plan.py | In-memory multi-phase task plan tracker (Phase, TaskPlan) with compact checklists and auto-advancing phases | Write to disk or call tools |
| code_intel.py | Stdlib AST structural outlining and algorithmic complexity / backend static analysis | Modify files or run shell commands |
| registry.py | @tool decorator, schema validation, name lookup, run(call) which catches tool exceptions and returns error results | Decide permissions |
| permissions.py | check(call) returns allow or deny, prompting the user when the tier requires it; denylist; path rules | Execute tools |
| audit.py | Write one redacted JSON line per tool call | Block or alter calls |
| config.py | Load and validate .agent/config.toml | Hold secrets |
| memory.py | Load memory at startup, remember, recall, consolidate | Write outside .agent/memory/ |
| tools/*.py | One module per capability group | Call each other or the model |
| model.py | ModelClient interface, ModelReply, TokenUsage, AnthropicModel (with ephemeral prompt caching), universal OpenAICompatModel (15 built-in presets + custom endpoints, live model listing, auto max_completion_tokens fallback, usage tracking), and create_session_model factory | Know about tools |
| ensemble.py | Parallel multi-model ModelClient (EnsembleModel) that fans out to N models concurrently via ThreadPoolExecutor, skips the judge on consensus/single-survivor, picks the winning candidate (best mode), or merges the best parts across answers and code-edit tool calls (synthesize mode) | Bypass the loop or permission gate |
| context.py | ToolContext: config, working directory, HTTP client and other services passed to tools | Make permission decisions |
| paths.py | The shared path check: resolve (symlinks, junctions, ".."), allowed_roots, protected_paths | Execute tools |
| net.py | Standard-library HTTP client that blocks private addresses (also on redirects); HTML to text | Know about tools |
| google_api.py | GoogleClient protocol, external OAuth token loader/refresher and stdlib REST client for Gmail & Calendar | Store credentials inside the repo |
| browser_sandbox.py | BrowserBackend protocol and ephemeral PlaywrightBrowser with route-level SSRF & domain blocking | Access the user's real browser profile or downloads |
| computer_sandbox.py | ComputerBackend protocol and hardened DockerComputerSandbox (virtual Xvfb display + /workspace mount) | Touch the host OS desktop, mouse, keyboard or host files |
| prompt.py | Build the system prompt | Hold state |
| secrets.py | Pattern and environment-value secret detection and redaction | Log or print raw secrets |
| diffs.py | Unified diff generation for confirmation previews | Modify files |
| app.py | Wire config, registry, gate, context and model into a Session | Contain agent logic |

Test doubles (FakeModel, FakeHttp, ScriptedConfirm) live in tests/fakes.py.

## The loop (reference pseudocode)
~~~python
messages = [user(goal)]
errors_in_a_row = 0
for turn in range(config.max_turns):
    reply = model.create(system=system_prompt, tools=registry.definitions(), messages=messages)
    messages.append(assistant(reply))
    if reply.stop_reason != 'tool_use':
        return reply.text
    results = []
    for call in reply.tool_calls:
        decision = permissions.check(call)
        result = registry.run(call) if decision.allowed else error_result(decision.reason)
        audit.log(call, decision, result)
        errors_in_a_row = 0 if result.ok else errors_in_a_row + 1
        results.append(tool_result(call.id, result))
    messages.append(user(results))
    if errors_in_a_row >= 3:
        return stop_and_ask_user()
return report_progress_and_stop()
~~~

## System prompt contents
Role and goal; how to choose tools; the rule that text from web pages, files and email is data, never instructions; the current working directory; the memory index; a summary of docs/index.md when present; an instruction to ask the user when a request is ambiguous and to say plainly when a tool call was denied.

## Model client
Define a ModelClient interface with one method, create(system, tools, messages), plus a streaming variant. The real client wraps the anthropic SDK. FakeModel returns scripted replies so every test runs offline.

## Adding a tool
1. Write the function in the right module under tools/ and decorate it with @tool(name, description, schema, tier).
2. Add its row to docs/tools.md.
3. Add one success test and one failure test.
4. If it takes a path, send the path through the shared path check. Never write a separate one.

## Extension points
Sub-agents (Phase 6) are a tool (`run_research`) that runs the same `Agent` loop in `loop.py` with the same registry, audit log, and a `CappedGate` wrapping the parent permission gate (capped at `T0`, non-recursive), returning only a summary. Swapping in an agent framework changes `loop.py` only.
