## Summary

<!-- Briefly describe what this PR changes and why. -->

## Changes

- 

## Verification

- [ ] `python -m pytest -q` passes completely offline (zero network calls)
- [ ] `python -m ruff check .` passes with zero warnings
- [ ] All tests use temp directories (`tmp_path`) — never real `.agent/` data

## Architecture & Safety Checklist

- [ ] Single agent loop (`src/agent/loop.py`) preserved — no per-capability sub-loops
- [ ] Permission gate (`permissions.check()`) is **never** bypassed or weakened
- [ ] Any new/changed tool updates `docs/tools.md` and includes both a success and failure test
- [ ] Any new/changed CLI flag or config key updates `docs/spec.md`
- [ ] Any new dependency is documented with rationale in `docs/build-plan.md`
- [ ] No secrets, `.env` values, or OAuth tokens included
