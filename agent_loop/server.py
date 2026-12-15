"""Start the escalation server on demand, and stop it again only if this process started it.

`escalation_server` in config.yaml (off when absent) names the command that starts a server such as
PolyStrata and how long to wait for it. A server that already answers is never touched, started or stopped.
"""
import atexit
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import runs
from .config import _require_loopback

READY_INTERVAL = 1.0  # seconds between two "are you ready" asks
LOG_PATH = runs.RUNS_DIR / "escalation-server.log"


class InfrastructureError(RuntimeError):
    """A server the run depends on is not available. Not a model failure: the run ends as an error."""


def base_url_of(spec: str) -> str:
    """The address in 'openai:<model>@<base url>'."""
    return spec.partition(":")[2].rpartition("@")[2]


def answers(base_url: str) -> bool:
    """True when the server lists its models (HTTP 200 on <base url>/models)."""
    try:
        # trust_env=False: the server is on this machine, no proxy from the environment may see this.
        return httpx.get(f"{base_url}/models", timeout=3, trust_env=False).status_code == 200
    except httpx.HTTPError:
        return False


def launch(argv: list[str], log_path: Path):
    """Start `argv` in its own process group, its output appended to `log_path`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
             else {"start_new_session": True})
    with open(log_path, "ab") as log:
        return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **group)


EXIT_WAIT = 30.0  # seconds to wait for the whole tree to exit, so its GPU memory is free again


def _windows_descendants(pid: int) -> list[int] | None:
    """The processes `pid` started, and theirs, from a CIM query; None when the query fails."""
    script = ("$all = Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId; "
              f"$todo = @({pid}); $seen = @(); while ($todo.Count) {{ $p = $todo[0]; $todo = @($todo | Select-Object -Skip 1); "
              f"$kids = @($all | Where-Object {{ $_.ParentProcessId -eq $p -and $_.ProcessId -ne {pid} "
              "-and $seen -notcontains $_.ProcessId } | ForEach-Object { $_.ProcessId }); "
              "$seen += $kids; $todo += $kids }; $seen -join ','")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                             capture_output=True, text=True, errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return [int(p) for p in out.stdout.strip().split(",") if p.strip().isdigit()]


def _windows_alive(pid: int) -> bool:
    """False also when tasklist cannot answer: the wait is best effort and must never raise."""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, errors="replace", timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return f'"{pid}"' in out


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _warn(message: str) -> None:
    try:
        print(f"agent-loop: {message}", file=sys.stderr)
    except (OSError, ValueError):  # stderr closed or gone: the warning must not stop the shutdown
        pass


def stop_tree(proc, *, descendants=_windows_descendants, alive=_windows_alive, group_alive=_group_alive,
              sleep=time.sleep, clock=time.monotonic, warn=_warn) -> None:
    """Stop the process and the processes it started, and wait until all of them have exited.

    Waiting for the root alone is not enough: a model server's engine is a grandchild that can still
    hold the GPU memory for a moment after the root is gone, and the next Ollama model must find it free.
    The wait ends after EXIT_WAIT seconds at most. On POSIX, members that exited but were not reaped
    (zombies, in a container whose PID 1 does not reap) count as alive, so there it can take the full wait."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        tree = descendants(proc.pid)  # before the kill: afterwards the parent links are gone
        if tree is None:
            warn("could not list the escalation server's processes; waiting for its first process only")
            tree = []
        still = lambda: [p for p in tree if alive(p)]
    else:
        still = lambda: [proc.pid] if group_alive(proc.pid) else []
    try:
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=30)
            except OSError:  # no taskkill: proc.wait below still bounds the stop
                pass
        else:
            _signal_group(proc, signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        if os.name != "nt":  # SIGTERM was not enough
            _signal_group(proc, signal.SIGKILL)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    deadline = clock() + EXIT_WAIT
    while still() and clock() < deadline:
        sleep(0.25)


def _signal_group(proc, sig) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):  # gone already, or the group is no longer ours
        pass


class EscalationServer:
    def __init__(self, launch=launch, stop=stop_tree, answers=answers, sleep=time.sleep,
                 clock=time.monotonic, log_path: Path = LOG_PATH, register=atexit.register):
        self._launch, self._stop, self._answers = launch, stop, answers
        self._sleep, self._clock, self._log_path, self._register = sleep, clock, log_path, register
        self.proc = None  # set only for a server this object started
        self._registered = False

    def ensure_up(self, spec: str, settings: dict | None) -> None:
        """Make sure the server in `spec` answers before a call; start it if `settings` say how."""
        if not settings:
            return
        base_url = base_url_of(spec)
        _require_loopback(base_url, spec)
        if self._answers(base_url):
            return
        if self.proc is None or self.proc.poll() is not None:  # never started, or it died: start it
            try:
                self.proc = self._launch(list(settings["start"]), self._log_path)
            except OSError as exc:
                self.proc = None
                raise InfrastructureError(f"could not start the escalation server: {type(exc).__name__}: {exc}") from exc
            if not self._registered:  # the server is started again for each escalation; one exit hook is enough
                self._register(self.shutdown)
                self._registered = True
        self._wait_ready(base_url, settings["ready_timeout"])

    def _wait_ready(self, base_url: str, timeout: float) -> None:
        deadline = self._clock() + timeout
        while True:
            code = self.proc.poll()
            if code not in (None, 0):  # exit code 0 can be a launcher that left the server running
                self.proc = None
                raise InfrastructureError(f"the escalation server exited with code {code} before it answered "
                                          f"(output: {self._log_path})")
            if self._answers(base_url):
                return
            if self._clock() >= deadline:
                self.shutdown()
                raise InfrastructureError(f"the escalation server did not answer within {timeout:g} s "
                                          f"(output: {self._log_path})")
            self._sleep(READY_INTERVAL)

    def shutdown(self) -> None:
        """Stop the server this object started; does nothing for one it did not start."""
        proc, self.proc = self.proc, None
        if proc is not None:
            self._stop(proc)


SERVER = EscalationServer()
