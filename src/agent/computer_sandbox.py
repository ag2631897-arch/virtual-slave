"""Hardened, ephemeral Docker virtual-desktop sandbox for isolated computer use."""

from __future__ import annotations

import atexit
import re
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agent.config import VALID_SANDBOX_NETWORKS
from agent.paths import is_within
from agent.registry import MAX_OUTPUT_CHARS

SANDBOX_WIDTH = 1280
SANDBOX_HEIGHT = 720
DEFAULT_EXEC_TIMEOUT = 60
_KEY_COMBO_RE = re.compile(r"^[A-Za-z0-9_+ -]{1,64}$")


class ComputerSandboxError(Exception):
    """Raised when the Docker computer sandbox is unavailable or an action fails."""


@dataclass(frozen=True)
class SandboxCommandResult:
    exit_code: int
    stdout: str
    stderr: str

    def format_for_model(self) -> str:
        parts = [f"Exit code: {self.exit_code}"]
        if self.stdout:
            parts.append(f"STDOUT:\n{self.stdout.rstrip()}")
        if self.stderr:
            parts.append(f"STDERR:\n{self.stderr.rstrip()}")
        if not self.stdout and not self.stderr:
            parts.append("(no output)")
        output = "\n\n".join(parts)
        if len(output) > MAX_OUTPUT_CHARS:
            note = f"\n\n[sandbox output truncated at {MAX_OUTPUT_CHARS} chars]"
            output = output[: MAX_OUTPUT_CHARS - len(note)] + note
        return output


class ComputerBackend(Protocol):
    """Interface for the closed computer sandbox. Tests use FakeComputer."""

    def is_running(self) -> bool: ...
    def start(self) -> str: ...
    def exec_command(
        self, command: str, timeout: int = DEFAULT_EXEC_TIMEOUT
    ) -> SandboxCommandResult: ...
    def screenshot(self, path: Path) -> tuple[int, int]: ...
    def click(self, x: int, y: int, *, button: int = 1, double: bool = False) -> str: ...
    def type_text(self, text: str, *, press_enter: bool = False) -> str: ...
    def press_key(self, keys: str) -> str: ...
    def stop(self) -> None: ...


def build_docker_run_args(
    *,
    container_name: str,
    image: str,
    workspace_dir: Path,
    network: str = "none",
) -> list[str]:
    """Build hardened, ephemeral docker run arguments. Never uses host networking or host mounts."""
    if network not in VALID_SANDBOX_NETWORKS:
        allowed = sorted(VALID_SANDBOX_NETWORKS)
        raise ComputerSandboxError(
            f"Disallowed sandbox network {network!r}; only {allowed} allowed."
        )
    mount = f"{workspace_dir.resolve()}:/workspace:rw"
    return [
        "docker",
        "run",
        "-d",
        "--rm",
        "--name",
        container_name,
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=2g",
        "--cpus=2",
        "--pids-limit=256",
        f"--network={network}",
        "-e",
        "DISPLAY=:99",
        "-v",
        mount,
        image,
    ]


class DockerComputerSandbox:
    """Runs an ephemeral hardened Linux desktop container isolated from the host machine."""

    def __init__(
        self,
        *,
        sandbox_dir: Path,
        image: str = "virtual-slave-sandbox:latest",
        network: str = "none",
    ) -> None:
        self.sandbox_dir = sandbox_dir.resolve()
        self.workspace_dir = (self.sandbox_dir / "workspace").resolve()
        self.screenshots_dir = (self.sandbox_dir / "screenshots").resolve()
        self.image = image
        self.network = network
        self._container_name: str | None = None
        atexit.register(self.stop)

    def is_running(self) -> bool:
        return self._container_name is not None

    def _run_docker(
        self, args: list[str], *, timeout: int = 30
    ) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise ComputerSandboxError(
                "Docker CLI is not installed or not on PATH."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise ComputerSandboxError(f"Sandbox operation timed out after {timeout}s.") from exc
        except OSError as exc:
            raise ComputerSandboxError(f"Docker invocation failed: {exc}") from exc

    def _require_container(self) -> str:
        if not self._container_name:
            raise ComputerSandboxError(
                "Computer sandbox is not running. Call sandbox_start first."
            )
        return self._container_name

    def start(self) -> str:
        if self._container_name:
            return f"Computer sandbox already running ({self._container_name})."
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        name = f"vslave-sandbox-{uuid.uuid4().hex[:10]}"
        args = build_docker_run_args(
            container_name=name,
            image=self.image,
            workspace_dir=self.workspace_dir,
            network=self.network,
        )
        proc = self._run_docker(args, timeout=30)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            if "Unable to find image" in err or "No such image" in err:
                raise ComputerSandboxError(
                    f"Sandbox image {self.image!r} is not built yet. "
                    f"Run: docker build -t {self.image} sandbox/"
                )
            if "pipe" in err.lower() or "cannot connect" in err.lower() or "daemon" in err.lower():
                raise ComputerSandboxError(
                    "Docker daemon is not running. Start Docker Desktop first, then retry."
                )
            raise ComputerSandboxError(f"Failed to start sandbox container: {err}")
        self._container_name = name
        return (
            f"Started isolated Docker sandbox {name} "
            f"(image={self.image}, network={self.network}, "
            f"display={SANDBOX_WIDTH}x{SANDBOX_HEIGHT}, "
            f"workspace={self.workspace_dir})."
        )

    def exec_command(
        self, command: str, timeout: int = DEFAULT_EXEC_TIMEOUT
    ) -> SandboxCommandResult:
        name = self._require_container()
        proc = self._run_docker(
            ["docker", "exec", "-w", "/workspace", name, "sh", "-lc", command],
            timeout=timeout,
        )
        return SandboxCommandResult(proc.returncode, proc.stdout, proc.stderr)

    def screenshot(self, path: Path) -> tuple[int, int]:
        name = self._require_container()
        resolved = path.resolve()
        if not is_within(resolved, self.screenshots_dir):
            raise ComputerSandboxError(
                f"Screenshot path {resolved} escapes {self.screenshots_dir}."
            )
        resolved.parent.mkdir(parents=True, exist_ok=True)
        shot_cmd = self._run_docker(
            ["docker", "exec", "-e", "DISPLAY=:99", name, "scrot", "-o", "/tmp/shot.png"],
            timeout=15,
        )
        if shot_cmd.returncode != 0:
            raise ComputerSandboxError(
                f"Failed to capture virtual display screenshot: {shot_cmd.stderr.strip()}"
            )
        cp_cmd = self._run_docker(
            ["docker", "cp", f"{name}:/tmp/shot.png", str(resolved)],
            timeout=15,
        )
        if cp_cmd.returncode != 0:
            raise ComputerSandboxError(
                f"Failed to copy screenshot out of sandbox: {cp_cmd.stderr.strip()}"
            )
        return (SANDBOX_WIDTH, SANDBOX_HEIGHT)

    def click(self, x: int, y: int, *, button: int = 1, double: bool = False) -> str:
        name = self._require_container()
        if not (0 <= x < SANDBOX_WIDTH and 0 <= y < SANDBOX_HEIGHT):
            raise ComputerSandboxError(
                f"Coordinates ({x}, {y}) out of virtual screen bounds "
                f"({SANDBOX_WIDTH}x{SANDBOX_HEIGHT})."
            )
        cmd = [
            "docker",
            "exec",
            "-e",
            "DISPLAY=:99",
            name,
            "xdotool",
            "mousemove",
            "--sync",
            str(x),
            str(y),
            "click",
        ]
        if double:
            cmd.extend(["--repeat", "2"])
        cmd.append(str(button))
        proc = self._run_docker(cmd, timeout=15)
        if proc.returncode != 0:
            raise ComputerSandboxError(f"Sandbox click failed: {proc.stderr.strip()}")
        kind = "Double-clicked" if double else "Clicked"
        return f"{kind} button {button} at ({x}, {y}) inside virtual display."

    def type_text(self, text: str, *, press_enter: bool = False) -> str:
        name = self._require_container()
        proc = self._run_docker(
            [
                "docker",
                "exec",
                "-e",
                "DISPLAY=:99",
                name,
                "xdotool",
                "type",
                "--delay",
                "12",
                "--",
                text,
            ],
            timeout=20,
        )
        if proc.returncode != 0:
            raise ComputerSandboxError(f"Sandbox type failed: {proc.stderr.strip()}")
        if press_enter:
            self.press_key("Return")
        return f"Typed {len(text)} chars into virtual display" + (
            " and pressed Enter." if press_enter else "."
        )

    def press_key(self, keys: str) -> str:
        name = self._require_container()
        cleaned = keys.strip()
        if not _KEY_COMBO_RE.match(cleaned):
            raise ComputerSandboxError(f"Invalid key specification {keys!r}.")
        proc = self._run_docker(
            ["docker", "exec", "-e", "DISPLAY=:99", name, "xdotool", "key", "--", cleaned],
            timeout=15,
        )
        if proc.returncode != 0:
            raise ComputerSandboxError(f"Sandbox key press failed: {proc.stderr.strip()}")
        return f"Sent key {cleaned!r} to virtual display."

    def stop(self) -> None:
        if not self._container_name:
            return
        name = self._container_name
        self._container_name = None
        try:
            self._run_docker(["docker", "rm", "-f", name], timeout=15)
        except ComputerSandboxError:
            pass
