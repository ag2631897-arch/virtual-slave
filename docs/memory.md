# Memory and docs-folder design

## Memory layout (.agent/memory/)
- profile.md: who the user is, stable facts only.
- preferences.md: how the user wants the agent to behave (format, length, tone).
- projects/<name>.md: one file per ongoing project: decisions, constraints, status.
- topics/<name>.md: facts and notes by subject.

## File format
Each file starts with frontmatter, then one fact per line:
---
name: <slug matching the file name>
description: <one line saying what the file covers>
updated: <YYYY-MM-DD>
---
- fact the user stated or a decision they made

## Startup behavior
1. Load profile.md and preferences.md in full into the system prompt.
2. Load an index of every other file (path plus description line) into the system prompt.
3. Everything else is read on demand with recall(topic).

## Write rules
- Save only what the user stated or decided. Do not save guesses, tool output, search results or your own advice.
- Never save secrets, passwords, API keys or ID numbers.
- Update an existing line instead of adding a duplicate.
- One fact per line. Keep files under 8 KB; when a file passes that, consolidate it.
- remember(topic, fact) appends to topics/<topic>.md and creates the file if needed.
- The user can say "forget X": delete that line completely, do not soften it.

## Docs folder (in the project the agent is working on)
- docs/index.md lists every doc with a one-line description. The agent reads it before answering project questions and updates it after write_doc.
- Every doc has a title, a one-line purpose, and a last-updated date.
- write_doc creates new docs and fails if the name exists. update_doc makes targeted edits only.
- Brainstorm flow: capture ideas in docs/brainstorm/<date>-<topic>.md during the session, then distill decisions into the real doc and note them in memory.

## Context management
- Keep the full message history in RAM for the session.
- When history passes config.context_budget_chars, replace the oldest tool results with one-line stubs, for example: [omitted: read_file src/loop.py, 4200 chars].
- Never drop the system prompt or the latest 6 messages.
