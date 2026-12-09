"""Isolated Python execution sandbox with wall-clock timeout, resource limits, and output truncation."""

from __future__ import annotations

import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

TRUNCATION_SUFFIX = "\n...[truncated]"

_CHILD_BOOTSTRAP = """
import os
import resource
import runpy
import sys

def _apply_limits(mem_bytes: int, cpu_sec: int) -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        target_soft = cpu_sec if hard == resource.RLIM_INFINITY else min(cpu_sec, hard)
        target_hard = (cpu_sec + 1) if hard == resource.RLIM_INFINITY else min(cpu_sec + 1, hard)
        resource.setrlimit(resource.RLIMIT_CPU, (target_soft, target_hard))
    except (ValueError, OSError):
        pass

    if sys.platform != "darwin" and hasattr(resource, "RLIMIT_AS"):
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            target_mem = mem_bytes if hard == resource.RLIM_INFINITY else min(mem_bytes, hard)
            resource.setrlimit(resource.RLIMIT_AS, (target_mem, target_mem))
        except (ValueError, OSError):
            pass

    for lim_name, val in (("RLIMIT_CORE", 0), ("RLIMIT_FSIZE", 10 * 1024 * 1024)):
        lim = getattr(resource, lim_name, None)
        if lim is not None:
            try:
                _, hard = resource.getrlimit(lim)
                target = val if hard == resource.RLIM_INFINITY else min(val, hard)
                resource.setrlimit(lim, (target, target))
            except (ValueError, OSError):
                pass

script_path = sys.argv[1]
mem_bytes = int(sys.argv[2])
cpu_sec = int(sys.argv[3])
_apply_limits(mem_bytes, cpu_sec)
sys.argv = [script_path]
runpy.run_path(script_path, run_name="__main__")
"""


@dataclass
class SandboxResult:
    """Result from running untrusted Python code in the sandbox."""

    success: bool
    output: str
    error: str | None
    returncode: int | None
    timed_out: bool
    memory_exceeded: bool
    cpu_exceeded: bool
    elapsed_ms: float

    def to_tool_output(self, max_output_chars: int = 500) -> str:
        """Return strictly length-bounded text representation for tool response."""
        return truncate_output(self.output, max_output_chars)


def truncate_output(text: str, max_chars: int = 500) -> str:
    """Truncate text so its length never exceeds max_chars."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= len(TRUNCATION_SUFFIX):
        return text[:max_chars]
    return text[: max_chars - len(TRUNCATION_SUFFIX)] + TRUNCATION_SUFFIX


def _read_capped_text(path: Path, max_bytes: int = 65536) -> str:
    """Read up to max_bytes of UTF-8 text from a file."""
    if not path.exists():
        return ""
    with path.open("rb") as f:
        data = f.read(max_bytes)
    return data.decode("utf-8", errors="replace")


def _get_tree_rss_bytes(pid: int) -> int:
    """Return total RSS in bytes for pid and all its descendant processes."""
    try:
        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total
    except psutil.Error:
        return 0


def _kill_process_group(pid: int) -> None:
    """Terminate an entire process group cleanly with SIGKILL."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def python_exec(
    code: str,
    timeout_sec: float = 3.0,
    memory_limit_mb: int = 512,
    cpu_limit_sec: int = 2,
    max_output_chars: int = 500,
) -> SandboxResult:
    """Execute Python code in an isolated subprocess with CPU, RAM, and wall-clock limits."""
    if not isinstance(code, str) or not code.strip():
        msg = "Execution error: empty code string."
        return SandboxResult(
            success=False,
            output=truncate_output(msg, max_output_chars),
            error="empty_code",
            returncode=None,
            timed_out=False,
            memory_exceeded=False,
            cpu_exceeded=False,
            elapsed_ms=0.0,
        )

    mem_limit_bytes = int(memory_limit_mb) * 1024 * 1024
    start = time.monotonic()
    timed_out = False
    memory_exceeded = False
    cpu_exceeded = False
    returncode: int | None = None

    with tempfile.TemporaryDirectory(prefix="py_sandbox_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        script_path = tmpdir / "user_code.py"
        stdout_path = tmpdir / "stdout.txt"
        stderr_path = tmpdir / "stderr.txt"
        script_path.write_text(code, encoding="utf-8")

        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir_str,
            "TMPDIR": tmpdir_str,
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }

        with stdout_path.open("wb") as out_f, stderr_path.open("wb") as err_f:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    _CHILD_BOOTSTRAP,
                    str(script_path),
                    str(mem_limit_bytes),
                    str(int(cpu_limit_sec)),
                ],
                cwd=tmpdir_str,
                env=safe_env,
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )

            poll_interval = 0.015
            while True:
                returncode = proc.poll()
                if returncode is not None:
                    break

                elapsed = time.monotonic() - start
                if elapsed > timeout_sec:
                    timed_out = True
                    _kill_process_group(proc.pid)
                    returncode = proc.wait()
                    break

                rss_bytes = _get_tree_rss_bytes(proc.pid)
                if rss_bytes > mem_limit_bytes:
                    memory_exceeded = True
                    _kill_process_group(proc.pid)
                    returncode = proc.wait()
                    break

                time.sleep(poll_interval)

        elapsed_ms = (time.monotonic() - start) * 1000.0
        stdout_text = _read_capped_text(stdout_path).strip()
        stderr_text = _read_capped_text(stderr_path).strip()

    if returncode == -getattr(signal, "SIGXCPU", 24):
        cpu_exceeded = True
    if "MemoryError" in stderr_text:
        memory_exceeded = True

    error_reason: str | None = None
    if timed_out:
        error_reason = f"TimeoutError: execution exceeded {timeout_sec:.1f}s wall-clock limit."
    elif memory_exceeded:
        error_reason = f"MemoryError: execution exceeded {memory_limit_mb}MB RAM limit."
    elif cpu_exceeded:
        error_reason = f"CPULimitError: execution exceeded {cpu_limit_sec}s CPU limit."
    elif returncode != 0:
        error_reason = stderr_text or f"Process exited with code {returncode}."

    parts: list[str] = []
    if stdout_text:
        parts.append(stdout_text)
    if error_reason:
        if stdout_text:
            parts.append(f"[stderr/error]\n{error_reason}")
        else:
            parts.append(error_reason)
    elif stderr_text:
        parts.append(f"[stderr]\n{stderr_text}")

    combined = "\n".join(parts) if parts else "(no output)"
    bounded = truncate_output(combined, max_output_chars)
    success = (returncode == 0) and not timed_out and not memory_exceeded and not cpu_exceeded

    return SandboxResult(
        success=success,
        output=bounded,
        error=error_reason,
        returncode=returncode,
        timed_out=timed_out,
        memory_exceeded=memory_exceeded,
        cpu_exceeded=cpu_exceeded,
        elapsed_ms=round(elapsed_ms, 2),
    )
