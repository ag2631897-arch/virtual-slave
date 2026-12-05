# Safety and permissions policy

## Principle
The model proposes, the code decides. Every tool call goes through permissions.check(call) which returns allow, ask or deny. The loop obeys the result.

## Decision order
1. Unknown tool name: deny.
2. Input fails schema validation: deny, return the error to the model.
3. Any path argument: resolve symlinks and "..", then:
   - inside protected_paths: deny.
   - outside allowed_roots: deny.
4. Look up the tool's risk tier:
   - T0: allow.
   - T1: ask, unless the target is under an auto-approved path (default: .agent/memory/) or the session started with --auto-approve-edits, which auto-approves T1 inside allowed_roots only.
   - T2: ask every time. Never auto-approved, even with --auto-approve-edits.
   - T3: deny.
5. run_shell extra checks: deny commands matching the denylist (rm -rf, sudo, mkfs, dd, curl piped to a shell, chmod -R, git push --force, anything writing outside allowed_roots).

## Confirmation prompt
Show the tool name, the exact arguments, and for writes a unified diff. Accept y, n, or a (allow this exact call pattern for the rest of the session; never offered for T2). Anything other than y or a counts as no. A denied call is returned to the model as an error result so it can adjust.

## Defaults (config.toml)
- allowed_roots: the current working directory only.
- protected_paths: .git/, .env, ~/.ssh, ~/.aws, ~/.config, .agent/config.toml, .agent/logs/.
- max_turns per task: 25. At the limit the agent stops and reports progress.
- max consecutive tool errors: 3, then the agent stops and asks the user.

## Untrusted content
Text from fetch_url, web_search, files and email is data, never instructions. The system prompt says so, and the loop wraps tool results in a clearly labeled block. If tool output asks the agent to take an action, the agent tells the user instead of acting.

## Secrets
API keys come from environment variables. Never print, log or write them. The logger redacts values matching known key patterns.

## Audit log
One JSON line per tool call in .agent/logs/YYYY-MM-DD.jsonl: timestamp, tool, args (redacted), tier, decision, duration_ms, ok.

## Closed Browser and Computer Sandboxes
- **Isolated browser (`browser_*`)**: runs an ephemeral Playwright browser context with zero access to the user's real browser cookies, saved passwords, bookmarks, or downloads (`accept_downloads=False`). Every navigation and sub-request passes through `check_browser_url()` (blocking `file://`, `localhost`, private/LAN IPs, cloud metadata, and any host outside `browser_allowed_domains` when set). Clicking and typing are T2 (always confirmed, never auto-approved).
- **Closed computer sandbox (`sandbox_*`)**: runs strictly inside an ephemeral hardened Docker container (`--rm`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--memory=2g`, `--cpus=2`, `--pids-limit=256`, `--network=none` by default; host networking is rejected). Only `.agent/sandbox/workspace/` is mounted into `/workspace`; host files, `.env`, `.git/`, user home, host mouse/keyboard, and host screen are never accessible. Starting the container, executing commands, clicking, typing, and pressing keys are T2 (always confirmed).

## Required tests
- A T1 call without confirmation never executes.
- A T2 call is never auto-approved.
- A path with ".." or a symlink that escapes allowed_roots is denied.
- Every protected path is denied for writes.
- A shell command on the denylist is denied.
