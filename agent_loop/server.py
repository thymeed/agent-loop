"""Start the escalation server on demand, and stop it again only if this process started it.

`escalation_server` in config.yaml (off when absent) names the command that starts a server such as
PolyStrata and how long to wait for it. A server that already answers is never touched, started or stopped.
"""
import atexit
import os
import signal
import subprocess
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


def stop_tree(proc) -> None:
    """Stop the process and the processes it started."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=30)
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


def _signal_group(proc, sig) -> None:
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


class EscalationServer:
    def __init__(self, launch=launch, stop=stop_tree, answers=answers, sleep=time.sleep,
                 clock=time.monotonic, log_path: Path = LOG_PATH, register=atexit.register):
        self._launch, self._stop, self._answers = launch, stop, answers
        self._sleep, self._clock, self._log_path, self._register = sleep, clock, log_path, register
        self.proc = None  # set only for a server this object started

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
            self._register(self.shutdown)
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
