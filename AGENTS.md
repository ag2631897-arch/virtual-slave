# AGENTS.md

## Project
A terminal AI agent in Python. One agent loop plus a pluggable tool registry. It researches, writes and fixes code, manages files, writes docs, and (later) handles email and calendar. Docs and brainstorming are the primary use.

## Read first
- docs/spec.md (what we are building)
- docs/architecture.md (how the parts fit)
- docs/build-plan.md (which phase we are in)
Read docs/tools.md, docs/safety.md, docs/memory.md and docs/testing.md before touching those areas.

## Commands
- Install: pip install -e ".[dev]"
- Test: pytest -q
- Lint: ruff check .
- Run REPL: agent
- Run one-shot: agent "summarize this repo"

## Architecture rules
- There is ONE agent loop, in src/agent/loop.py. Never create per-capability agents.
- Capabilities are tools in src/agent/tools/, registered through the decorator in registry.py with name, description, JSON schema and risk tier.
- Every tool call passes through permissions.check() before it runs. No exceptions.
- Tools never raise into the loop. They return a result, or an error result with is_error=true.
- The model name comes from config. Never hardcode it.
- Secrets come from environment variables or .env. Never commit them.

## DO NOT BREAK
1. Never bypass or weaken the permission gate, including "temporarily" or "for testing".
2. Never delete, overwrite or move user files without an explicit confirmation prompt.
3. Never send email, post messages or create calendar events without confirmation.
4. Never write to a path on the protected-paths list in .agent/config.toml.
5. Never rename a tool or change its schema without updating docs/tools.md and its tests in the same change.
6. Never delete, skip or loosen a test to make it pass. Fix the code.
7. Tests must use temp directories. Never read or write the real .agent/ data in tests.
8. Never add a dependency without listing it and the reason in docs/build-plan.md.
9. Never refactor or reformat files outside the current phase.
10. Never change CLI flags or config keys without updating docs/spec.md.

## Workflow
1. Find the current phase in docs/build-plan.md. Work only on that phase.
2. Before coding, list the files you will create or change.
3. Make small changes. Run pytest -q after each one.
4. Update the affected docs in the same change as the code.
5. At the end of the phase, tick the acceptance checks, then stop and report. Do not start the next phase.

## Code style
- Python 3.11+, type hints on all public functions, small functions.
- Tool descriptions are written for the model: say what the tool does, when to use it, and what it returns.
- Log every tool call as one JSON line in .agent/logs/ (name, args, risk tier, decision, duration).

## Definition of done
Tests pass, lint is clean, docs updated, acceptance checks ticked, no TODOs left in permission code.
