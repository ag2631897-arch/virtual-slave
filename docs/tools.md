# Tool specs

## Risk tiers
- T0 read-only: runs without a prompt.
- T1 writes inside allowed_roots: asks for confirmation and shows a diff or preview.
- T2 runs commands or sends something outside the machine: asks every time, never auto-approved.
- T3 destructive: disabled in v1. delete_file moves to .agent/trash/ instead.

## Tools
| Tool | Inputs | Tier | Phase | Notes |
| --- | --- | --- | --- | --- |
| read_file | path, offset?, limit? | T0 | 1 | Returns text with line numbers; truncates at 20,000 chars with a note |
| list_dir | path, depth? | T0 | 3 | Skips .git, node_modules, __pycache__, .venv and build caches by default |
| search_files | pattern, path?, glob? | T0 | 3 | Regex over file contents (skips VCS, venv and build/cache dirs) |
| write_file | path, content, overwrite? | T1 | 2 | Refuses to overwrite unless overwrite=true; shows diff; returns instant Python syntax/complexity feedback |
| edit_file | path, old, new | T1 | 3 | Exact-match replace; fails if old is not unique; returns instant Python syntax/complexity feedback |
| patch_file | path, edits | T1 | 7 | Atomic multi-hunk exact-match edit (1-20 edits) in one call; shows one unified diff; instant Python syntax/complexity feedback |
| move_file | src, dst | T1 | 3 | Refuses to clobber an existing dst |
| delete_file | path | T1 (always confirmed) | 3 | Moves to .agent/trash/ with a timestamp (permanent delete is T3/disabled) |
| code_outline | path?, glob?, max_files? | T0 | 7 | Compact AST/symbol map (classes, typed signatures, imports, line ranges) for low-token repo navigation |
| analyze_code | path?, glob?, max_files? | T0 | 7 | Static Python AST check for syntax, O(n^2)/O(2^n) complexity hotspots, cyclomatic complexity, and backend/security pitfalls |
| run_shell | command, cwd?, timeout? | T2 | 3 | Default timeout 60s; ANSI-stripped head+tail compaction capped at 20,000 chars |
| set_plan | goal, phases | T0 | 7 | Breaks a task into ordered verifiable phases in session memory and starts Phase 1 |
| update_phase | phase_id, status, notes? | T0 | 7 | Updates phase status (pending/in_progress/done/blocked) and auto-advances next pending phase |
| get_plan | (none) | T0 | 7 | Returns the current multi-phase checklist and next active phase |
| web_search | query, max_results? | T0 | 1 | Returns title, url, snippet |
| fetch_url | url, max_chars? | T0 | 1 | Returns page text; blocks private IP ranges |
| write_doc | name, content | T1 | 4 | Creates docs/<name>.md; fails if it exists |
| update_doc | name, old, new | T1 | 4 | Same semantics as edit_file, limited to docs/ |
| remember | topic, fact | T1 | 4 | Appends to .agent/memory/ only; auto-approved by the default path rule |
| recall | topic? | T0 | 4 | Lists or reads memory files |
| email_search | query, max_results? | T0 | 5 | Read-only Gmail search |
| email_read | id | T0 | 5 | Read-only full email message |
| email_draft | to, subject, body | T1 | 5 | Saves a draft, sends nothing |
| email_send | draft_id | T2 | 5 | Shows full message; confirmation required |
| calendar_list | range | T0 | 5 | |
| calendar_create | title, start, end, attendees? | T2 | 5 | Confirmation required |
| run_research | question, max_turns? | T0 | 6 | Runs an isolated read-only sub-agent loop capped at T0 and returns only its summary |
| browser_open | url, wait_ms? | T0 | Sandbox | Opens public http/https URL in ephemeral isolated browser; blocks private IPs & off-allowlist domains |
| browser_read | selector? | T0 | Sandbox | Reads current isolated browser page text and interactive element selectors |
| browser_screenshot | name?, full_page? | T0 | Sandbox | Saves isolated browser PNG strictly under .agent/sandbox/screenshots/ |
| browser_click | selector | T2 | Sandbox | Clicks element in isolated browser; always requires confirmation |
| browser_type | selector, text, submit? | T2 | Sandbox | Types into element in isolated browser; always requires confirmation |
| browser_close | (none) | T0 | Sandbox | Closes isolated browser and wipes ephemeral session state |
| sandbox_start | (none) | T2 | Sandbox | Starts hardened ephemeral Docker desktop container (--rm, --cap-drop=ALL, --network=none default) |
| sandbox_exec | command, timeout? | T2 | Sandbox | Runs shell command strictly inside Docker /workspace; always requires confirmation |
| sandbox_screenshot | name? | T0 | Sandbox | Captures virtual 1280x720 Xvfb screen inside Docker (never host screen) |
| sandbox_click | x, y, button?, double? | T2 | Sandbox | Clicks inside Docker virtual display; always requires confirmation |
| sandbox_type | text, press_enter? | T2 | Sandbox | Types into Docker virtual display; always requires confirmation |
| sandbox_key | keys | T2 | Sandbox | Sends key combo to Docker virtual display; always requires confirmation |
| sandbox_stop | (none) | T0 | Sandbox | Stops and removes the ephemeral Docker sandbox container |

## Result contract
Every tool returns {"ok": bool, "content": str}. On failure, ok is false and content is a short, actionable message for the model. Tools never raise into the loop. Output over 20,000 chars is truncated with a note saying how to request the rest.

## Definition rules
- Name: snake_case verb_noun.
- Description: what it does, when to use it, what it returns, in under 60 words.
- Input schema: JSON Schema with a description on every field and additionalProperties false.
- Paths: resolve to absolute, then check against allowed_roots and protected_paths before anything else.
- Each tool has at least one success test and one failure test.
