# Security Policy

Security is a first-class architectural pillar of **Virtual Slave** (*"The model proposes, the code decides"*).

## Built-in Security Boundaries

Virtual Slave enforces strict code-level controls rather than relying solely on prompt instructions:

- **Code-Enforced Permission Gate (`T0`–`T3`):** Every tool call passes through `permissions.check()` before execution. `T1` writes show a unified diff for confirmation; `T2` shell, external-send, and interactive sandbox actions **always** prompt and can never be auto-approved; `T3` destructive actions are disabled in v1.
- **Path Confinement:** All path arguments resolve symlinks, Windows junctions, and `..` before checking `allowed_roots` and `protected_paths` (`.git/`, `.env`, `~/.ssh`, `~/.aws`, `~/.config`, `.agent/config.toml`, `.agent/logs/`).
- **Shell Denylist:** `run_shell` blocks high-risk patterns (`rm -rf`, `sudo`, `mkfs`, `dd`, `curl | sh`, `chmod -R`, `git push --force`, etc.).
- **SSRF & Sandbox Hardening:**
  - `fetch_url` and `browser_*` block `file://`, `localhost`, private/LAN IPs, and cloud metadata endpoints — including across redirects and sub-requests.
  - The Playwright browser runs ephemerally with zero access to host cookies, profiles, or downloads (`accept_downloads=False`).
  - The Docker computer sandbox enforces `--rm`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--network=none` by default (host networking is rejected), and mounts only `.agent/sandbox/workspace/`.
- **Secret Hygiene & Audit Logging:** Unknown config keys are rejected so secrets cannot hide in `.agent/config.toml`. Audit logs in `.agent/logs/` automatically redact known API keys and environment secret values.

For complete details, see [`docs/safety.md`](docs/safety.md).

## Reporting a Vulnerability

If you discover a security bug — such as a permission-gate bypass, path-traversal escape, SSRF bypass, sandbox escape, or secret leak:

1. **Please do not open a public GitHub issue** with exploit details.
2. Report it privately using GitHub's **Security Advisories** (*Security → Advisories → Report a vulnerability*) on this repository, or email the maintainer directly with a clear reproduction and impact summary.
3. Never include live API keys, OAuth tokens, or personal credentials in reports.

We take safety invariants seriously and will prioritize fixing verified security issues along with permanent regression tests in `tests/`.
