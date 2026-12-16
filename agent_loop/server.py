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


def _load_kernel32():
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    # handles are pointer sized: without these types ctypes would cut them to a C int on 64-bit Windows
    for name, restype, argtypes in [
            ("CreateJobObjectW", wintypes.HANDLE, [ctypes.c_void_p, wintypes.LPCWSTR]),
            ("AssignProcessToJobObject", wintypes.BOOL, [wintypes.HANDLE, wintypes.HANDLE]),
            ("TerminateJobObject", wintypes.BOOL, [wintypes.HANDLE, wintypes.UINT]),
            ("QueryInformationJobObject", wintypes.BOOL,
             [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]),
            ("CloseHandle", wintypes.BOOL, [wintypes.HANDLE])]:
        function = getattr(k, name)
        function.restype, function.argtypes = restype, argtypes
    return k


class _WinJobs:
    """Win32 Job Objects, which hold a process and everything it starts. No method raises."""

    def __init__(self, load=_load_kernel32):
        self._load = load

    def create(self, proc):
        """A new job holding `proc` (not KILL_ON_JOB_CLOSE); None when it cannot be made or `proc` not put in it."""
        job = None
        try:
            kernel32 = self._load()
            job = kernel32.CreateJobObjectW(None, None)
            if job and kernel32.AssignProcessToJobObject(job, int(proc._handle)):
                return job
        except Exception:  # whatever ctypes raises: the caller falls back
            pass
        if job:
            self.close(job)
        return None

    def terminate(self, job) -> bool:
        try:
            return bool(self._load().TerminateJobObject(job, 1))
        except Exception:
            return False

    def active(self, job) -> int | None:
        """How many processes of the job are running; None when that cannot be asked."""
        try:
            import ctypes
            from ctypes import wintypes

            class Accounting(ctypes.Structure):  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
                _fields_ = ([(n, ctypes.c_int64) for n in ("TotalUserTime", "TotalKernelTime",
                                                            "PeriodUserTime", "PeriodKernelTime")]
                            + [(n, wintypes.DWORD) for n in ("TotalPageFaultCount", "TotalProcesses",
                                                             "ActiveProcesses", "TotalTerminatedProcesses")])

            info = Accounting()
            if not self._load().QueryInformationJobObject(job, 1, ctypes.byref(info), ctypes.sizeof(info), None):
                return None
            return info.ActiveProcesses
        except Exception:
            return None

    def close(self, job) -> None:
        try:
            self._load().CloseHandle(job)
        except Exception:
            pass


_JOBS = _WinJobs()


def launch(argv: list[str], log_path: Path, *, jobs=_JOBS):
    """Start `argv` in its own process group, its output appended to `log_path`. On Windows it is also put in
    a job object (`proc.job`), which `stop_tree` terminates; a child started before that is not in the job."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
             else {"start_new_session": True})
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **group)
    if os.name == "nt":
        proc.job = jobs.create(proc)
        if proc.job is None:
            _warn("could not put the escalation server in a job object; stopping it may leave processes behind")
    return proc


_SIGKILL = getattr(signal, "SIGKILL", 9)  # Windows has no SIGKILL; only the POSIX branch sends it


EXIT_WAIT = 30.0  # seconds to wait for the whole tree to exit, so its GPU memory is free again
EXIT_UNKNOWN = "unknown"  # the launcher exited, but its code cannot be read without reaping it


def _posix_group_table() -> dict[int, tuple[int, bool]] | None:
    """Every process as {pid: (process group, is a zombie)}; None when it cannot be read."""
    table: dict[int, tuple[int, bool]] = {}
    try:
        if Path("/proc/self/stat").exists():
            for entry in Path("/proc").iterdir():
                if entry.name.isdigit():
                    try:  # fields after the command name: state, parent, process group
                        rest = (entry / "stat").read_text().rpartition(")")[2].split()
                        table[int(entry.name)] = (int(rest[2]), rest[0] == "Z")
                    except (OSError, IndexError, ValueError):  # exited while we looked
                        continue
        else:
            out = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True,
                                 errors="replace", timeout=30)
            if out.returncode != 0:
                return None
            for line in out.stdout.splitlines():
                fields = line.split()
                table[int(fields[0])] = (int(fields[1]), len(fields) > 2 and fields[2].startswith("Z"))
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None
    return table


def _group_alive(pgid: int) -> bool:
    """True while a member of the group is running. A zombie (exited, not yet reaped) does not count: the
    unreaped launcher is kept on purpose until its stop is done, and it must not hold the wait open."""
    table = _posix_group_table()
    if table is not None:
        return any(group == pgid and not zombie for group, zombie in table.values())
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _exit_code(proc, posix: bool | None = None) -> int | str | None:
    """The exit code of `proc`, None while it runs. On POSIX this does not reap it: the unreaped launcher keeps
    its PID and process group ID reserved, so a signal to the group cannot reach a stranger's group. Without
    `os.waitid` (macOS) the code cannot be read that way, and an exited launcher gives EXIT_UNKNOWN."""
    if posix is None:
        posix = os.name != "nt"
    if not posix:
        return proc.poll()  # Windows: Popen's open handle keeps the PID reserved
    if getattr(proc, "returncode", None) is not None:
        return proc.returncode
    try:
        if not hasattr(os, "waitid"):
            return _exit_seen_by_ps(proc)
        info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except (AttributeError, ChildProcessError, OSError):  # not our child, or no PID: Popen's own answer
        return proc.poll()
    if info is None:
        return None
    return -info.si_status if info.si_code in (os.CLD_KILLED, os.CLD_DUMPED) else info.si_status


def _exit_seen_by_ps(proc) -> str | None:
    """EXIT_UNKNOWN once `proc` has exited, else None (also when `ps` cannot tell). A zombie is not reaped."""
    try:
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(proc.pid)], capture_output=True, text=True,
                             errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    state = out.stdout.strip()
    if state.startswith("Z"):
        return EXIT_UNKNOWN
    if state or _pid_alive(proc.pid):
        return None
    proc.poll()  # reaped by someone else: this only records that in `proc`; its code would be made up
    return EXIT_UNKNOWN


def _posix_descendants(pid: int) -> list[int] | None:
    """The processes `pid` started, and theirs, from the parent links; None when they cannot be read."""
    parents: dict[int, int] = {}
    try:
        if Path("/proc/self/stat").exists():
            for entry in Path("/proc").iterdir():
                if entry.name.isdigit():
                    try:  # the command name sits in parentheses and may hold spaces: split after the last one
                        parents[int(entry.name)] = int((entry / "stat").read_text().rpartition(")")[2].split()[1])
                    except (OSError, IndexError, ValueError):  # exited while we looked
                        continue
        else:
            out = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True,
                                 errors="replace", timeout=30)
            if out.returncode != 0:
                return None
            for line in out.stdout.splitlines():
                child, parent = line.split()
                parents[int(child)] = int(parent)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    found, todo = [], [pid]
    while todo:
        current = todo.pop()
        kids = [c for c, parent in parents.items() if parent == current and c != pid and c not in found]
        found += kids
        todo += kids
    return found


def _posix_start_time(pid: int) -> str | None:
    """When `pid` started, which tells it from a later process with the same PID; None when it cannot be read."""
    try:
        if Path("/proc/self/stat").exists():  # field 22; the split is after the command name, field 2
            return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19]
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True,
                             errors="replace", timeout=30)
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def _kill_pid(pid: int, sig) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):  # gone already, or not ours
        pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _port_open(base_url: str) -> bool:
    """True when something accepts a TCP connection at the host and port of `base_url`."""
    import socket
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(base_url)
        with socket.create_connection((parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)), timeout=1):
            return True
    except (OSError, ValueError):
        return False


def _warn(message: str) -> None:
    try:
        print(f"agent-loop: {message}", file=sys.stderr)
    except (OSError, ValueError):  # stderr closed or gone: the warning must not stop the shutdown
        pass


def _stop_job(proc, exited: bool, jobs, sleep, clock, warn) -> None:
    """The Windows side of `stop_tree`."""
    if getattr(proc, "job_closed", False):  # stopped before
        return
    job = getattr(proc, "job", None)
    terminated = job is not None and jobs.terminate(job)
    if not terminated:
        if exited:
            warn("could not stop the escalation server's job object; what its exited launcher left behind is not "
                 "stopped")
        else:
            warn("could not stop the escalation server's job object; stopping the launcher's tree with taskkill")
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired):  # no taskkill: the wait below still bounds the stop
                pass
    deadline = clock() + EXIT_WAIT
    if not exited:
        try:
            proc.wait(timeout=EXIT_WAIT)
        except (OSError, subprocess.TimeoutExpired):
            pass
    while terminated:
        active = jobs.active(job)
        if active == 0:
            break
        if active is None:
            warn("could not count the processes left in the escalation server's job object; not waiting for them")
            break
        if clock() >= deadline:
            warn(f"{active} processes of the escalation server are still running {EXIT_WAIT:g} s after the stop")
            break
        sleep(0.25)
    if job is not None:
        jobs.close(job)
    proc.job, proc.job_closed = None, True


def stop_tree(proc, *, jobs=_JOBS, group_alive=_group_alive,
              posix_descendants=_posix_descendants, pid_alive=_pid_alive, kill=_kill_pid,
              posix: bool | None = None, sleep=time.sleep, clock=time.monotonic, warn=_warn,
              exit_code=_exit_code, start_time=_posix_start_time) -> None:
    """Stop the process and the processes it started, and wait until all of them have exited.

    Waiting for the root alone is not enough: a model server's engine is a grandchild that can still
    hold the GPU memory for a moment after the root is gone, and the next Ollama model must find it free.
    Each wait is bounded (EXIT_WAIT seconds for the tree to exit).

    A launcher that already exited may have left the server running, so the tree is stopped then too. On
    Windows the job object of `launch` is terminated and waited for until it holds no running process; no
    remembered PID is signalled. A child started before the launcher was put in the job is not covered. When
    there is no job or it cannot be terminated, that is warned about and only a still-running launcher is
    stopped, with `taskkill /T`. On POSIX the launcher is never reaped before the stop is done: an exited,
    unreaped launcher still holds its PID and process group ID, so the signals to the group cannot reach a
    stranger; it is reaped last. A launcher reaped by someone else is not signalled (its group ID may be
    reused): that is warned about. The group is stopped, and while the root is alive its descendants too,
    since a child that started its own session left the group and, once the root is gone, loses its parent link.
    A listed descendant that is still there after the wait gets SIGKILL and up to 10 s more. A descendant gets
    SIGKILL only while its start time is the one read when it was listed, so a reused PID is left alone."""
    win = (os.name == "nt") if posix is None else not posix
    exited = exit_code(proc, not win) is not None
    if win:
        _stop_job(proc, exited, jobs, sleep, clock, warn)
        return
    if getattr(proc, "returncode", None) is not None:
        warn("the escalation server's launcher was already reaped; its process group is not signalled, since "
             "the group ID may belong to someone else now")
        return
    listed = [] if exited else posix_descendants(proc.pid)
    if listed is None:
        warn("could not list the escalation server's processes; stopping its process group only")
    tree = listed or []
    started = {p: start_time(p) for p in tree}
    same = lambda p: started[p] is not None and start_time(p) == started[p]
    still = lambda: [p for p in [proc.pid] if group_alive(p)] + [p for p in tree if pid_alive(p)]

    def exit_wait(limit):  # does not reap: see `_exit_code`
        end = clock() + limit
        while exit_code(proc, True) is None and clock() < end:
            sleep(0.05)
        return exit_code(proc, True) is not None

    _signal_group(proc, signal.SIGTERM)
    for pid in tree:
        kill(pid, signal.SIGTERM)
    if not exited and not exit_wait(30):  # SIGTERM was not enough
        _signal_group(proc, _SIGKILL)  # the root is still unreaped, so its group ID is still ours
        # list again: a member that exited meanwhile may have its PID reused by now
        again = posix_descendants(proc.pid)
        for pid in [] if again is None else [p for p in tree if p in again and same(p)]:
            kill(pid, _SIGKILL)
        exit_wait(10)
    deadline = clock() + EXIT_WAIT
    while still() and clock() < deadline:
        sleep(0.25)
    survivors = [p for p in tree if pid_alive(p) and same(p)]  # out of the group, or ignoring SIGTERM
    stubborn = group_alive(proc.pid)
    if stubborn:
        _signal_group(proc, _SIGKILL)  # also when the launcher exited: unreaped, its group ID is still ours
    for pid in survivors:
        kill(pid, _SIGKILL)
    deadline = clock() + 10
    while ((stubborn and group_alive(proc.pid)) or any(pid_alive(p) for p in survivors)) and clock() < deadline:
        sleep(0.25)
    proc.poll()  # reap the launcher now, after the group is done with


def _signal_group(proc, sig) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):  # gone already, or the group is no longer ours
        pass


class EscalationServer:
    def __init__(self, launch=launch, stop=stop_tree, answers=answers, sleep=time.sleep,
                 clock=time.monotonic, log_path: Path = LOG_PATH, register=atexit.register, port_open=None):
        self._launch, self._stop, self._answers = launch, stop, answers
        self._sleep, self._clock, self._log_path, self._register = sleep, clock, log_path, register
        self._port_open = port_open or _port_open
        self._base_url = None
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
        self._base_url = base_url
        if self.proc is not None and _exit_code(self.proc) is not None:  # it died: stop what it left behind first
            old, self.proc = self.proc, None
            self._stop(old)
            self._wait_until_silent()  # a server still closing its socket would fail the relaunch
        if self.proc is None:  # never started, or it died: start it
            if self._port_open(base_url):
                raise InfrastructureError(f"something is already listening at {base_url} but does not answer "
                                          f"{base_url}/models with HTTP 200; the escalation server was not started")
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
            code = _exit_code(self.proc)
            # exit code 0, or one that cannot be read, can be a launcher that left the server running
            if code not in (None, 0, EXIT_UNKNOWN):
                self.shutdown()  # the launcher may have left the server running: stop what it left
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
            self._wait_until_silent()

    def _wait_until_silent(self) -> None:
        """Wait until the server stops answering, so its engine has released the GPU before Ollama loads a model."""
        deadline = self._clock() + EXIT_WAIT
        while self._base_url and self._port_open(self._base_url) and self._answers(self._base_url):
            if self._clock() >= deadline:
                _warn(f"the escalation server at {self._base_url} still answers {EXIT_WAIT:g} s after it was stopped")
                return
            self._sleep(0.25)


SERVER = EscalationServer()
