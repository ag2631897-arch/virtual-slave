# Contributing to Virtual Slave

Thanks for wanting to help make **Virtual Slave** sharper, safer, and even more fun to use! `[o] [o]`

Before diving into code, please read the core design docs so your change fits seamlessly into the architecture:
- [`AGENTS.md`](AGENTS.md) — non-negotiable engineering & safety rules
- [`docs/spec.md`](docs/spec.md) — CLI flags, config keys, and product scope
- [`docs/architecture.md`](docs/architecture.md) — module boundaries and the single agent loop
- [`docs/safety.md`](docs/safety.md) — the `T0`–`T3` permission gate and sandbox guarantees
- [`docs/tools.md`](docs/tools.md) — tool decorator contract and schemas

---

## Development Setup

Requires **Python 3.11+**:

```bash
git clone https://github.com/ag2631897-arch/virtual-slave.git
cd virtual-slave
pip install -e ".[dev]"
```

Run the full offline test suite and linter (no API keys or network required):

```bash
python -m pytest -q
python -m ruff check .
```

---

## Core Architecture Rules

1. **One agent loop (`src/agent/loop.py`).** Never create per-capability agent loops.
2. **Every tool call passes through `permissions.check()`.** No exceptions, no bypass flags, no "temporary" shortcuts.
3. **Tools never raise into the loop.** Return `{"ok": False, "content": "..."}` with an actionable error message.
4. **Shared path safety.** Every tool accepting a filesystem path must route it through `src/agent/paths.py` (`allowed_roots` + `protected_paths` after symlink/junction/`..` resolution).
5. **100% offline deterministic tests.** Use `FakeModel`, `FakeHttp`, `ScriptedConfirm`, and pytest's `tmp_path` — never touch real `.agent/` state or external networks in unit tests.
6. **Zero unnecessary dependencies.** Prefer Python's standard library. Any new dependency must be justified in `docs/build-plan.md`.

---

## Adding a New Tool (4 Steps)

1. Implement the tool in the appropriate module under `src/agent/tools/` and register it with `@tool(name, description, schema, tier)` (`additionalProperties: false`, concise model-facing description under 60 words).
2. Document its inputs, risk tier, and behavior in [`docs/tools.md`](docs/tools.md).
3. Add at least **one success test** and **one failure/safety test** using `tmp_path` / fakes.
4. Run `python -m pytest -q` and `python -m ruff check .` and confirm everything is green!

---

## Submitting a Pull Request

- Keep PRs small, focused, and well-tested.
- Update affected docs (`docs/spec.md`, `docs/tools.md`, `docs/architecture.md`, `README.md`) in the **same commit/PR** as the code change.
- Fill out the PR checklist in `.github/PULL_REQUEST_TEMPLATE.md`.
