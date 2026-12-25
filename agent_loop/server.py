"""Start the escalation server on demand, and stop it again only if this process started it.

`escalation_server` in config.yaml (off when absent) names the command that starts a server such as
PolyStrata and how long to wait for it. A server that already answers is never touched, started or stopped.
"""
import atexit
import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import deadline, runs
from .config import _require_loopback

READY_INTERVAL = 1.0  # seconds between two "are you ready" asks
LOG_PATH = runs.RUNS_DIR / "escalation-server.log"


class InfrastructureError(RuntimeError):
    """A server the run depends on is not available. Not a model failure: the run ends as an error."""


def base_url_of(spec: str) -> str:
    """The address in 'openai:<model>@<base url>', without trailing slashes: paths are added to it."""
    return spec.partition(":")[2].rpartition("@")[2].rstrip("/")


class WrongModelError(InfrastructureError):
    """The server does not serve the model the config names. Every attempt would meet it, so the whole eval stops."""


class Listing:
    """A /models reply with HTTP 200: the ids of the text models it lists, None when the list cannot be read."""

    def __init__(self, ids: list[str] | None):
        self.ids = ids

    @property
    def nothing_loaded(self) -> bool:
        """A list that was read and names no text model, as PolyStrata's after its engine crashed."""
        return self.ids == []


def _writes_text(entry: dict) -> bool:
    """False only for an entry that declares its output modalities without text, such as an image model."""
    architecture = entry.get("architecture")
    outputs = architecture.get("output_modalities") if isinstance(architecture, dict) else None
    return not isinstance(outputs, list) or "text" in outputs


def _listed_ids(response: httpx.Response) -> list[str] | None:
    try:  # {"object": "list", "data": [{"id": "...", "architecture": {"output_modalities": ["text"]}}]}
        data = response.json()["data"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return None
    if not isinstance(data, list):
        return None
    entries = [e for e in data if isinstance(e, dict) and isinstance(e.get("id"), str)]
    ids = [e["id"] for e in entries if _writes_text(e)]
    return ids if ids or len(entries) == len(data) else None  # an entry without an id could be the model


def wrong_model(reply: Listing, role: str, spec: str) -> str:
    """Why the server that gave `reply` cannot serve `role`'s `spec`; "" when it lists the model."""
    model = spec.partition(":")[2].rpartition("@")[0]
    if model in (reply.ids or []):
        return ""
    if reply.ids:
        names = ", ".join(repr(i[:80]) for i in reply.ids[:5]) + (", ..." if len(reply.ids) > 5 else "")
        found = f"it lists {names}"
    else:
        found = "its model list could not be read"
    # the advice comes before the names: an eval report keeps only the start of the message
    return (f"the server at {base_url_of(spec)} does not serve the configured model {model!r}. "
            f"Stop it if it was already running with another model, or make the server's start command and the "
            f"`{role}:` line match; {found}")


def answers(base_url: str) -> Listing | None:
    """None until the server answers HTTP 200 on <base url>/models, then the models it lists."""
    try:
        # trust_env=False: the server is on this machine, no proxy from the environment may see this.
        with httpx.Client(transport=deadline.LimitTransport(), trust_env=False) as client:
            response = client.get(f"{base_url}/models", timeout=deadline.quick(3))
            return Listing(_listed_ids(response)) if response.status_code == 200 else None
    except httpx.HTTPError:
        return None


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
    """Win32 Job Objects, which hold a process and everything it starts. No method raises an Exception; `create` closes
    its job and re-raises an interrupt such as Ctrl+C."""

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
        except BaseException as exc:
            if job:
                self.close(job)
            if not isinstance(exc, Exception):  # Ctrl+C: no handle may leak, and the interrupt goes on
                raise
            return None  # whatever ctypes raises: the caller falls back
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

    def resume(self, proc) -> bool:
        """Let `proc`, started suspended, run (ntdll's NtResumeProcess); False when that fails."""
        try:
            import ctypes
            from ctypes import wintypes
            ntdll = ctypes.WinDLL("ntdll")
            ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
            ntdll.NtResumeProcess.restype = ctypes.c_long  # NTSTATUS: 0 is success
            return ntdll.NtResumeProcess(int(proc._handle)) == 0
        except Exception:
            return False


_JOBS = _WinJobs()

_CREATE_SUSPENDED = 0x00000004  # Windows: the process starts with its first thread suspended


def launch(argv: list[str], log_path: Path, *, jobs=_JOBS):
    """Start `argv` in its own process group, its output appended to `log_path`. On Windows it starts
    suspended, is put in a job object (`proc.job`), which `stop_tree` terminates, and only then runs,
    so everything it starts is in the job. On POSIX it needs `waitid` (see `_waitid`): without `os.waitid` and without
    the C library's on macOS it refuses, before it makes anything."""
    if os.name != "nt" and not hasattr(os, "waitid") and _libc_waitid() is None:
        raise InfrastructureError("starting the escalation server needs waitid, which this Python does not have here; "
                                  "use a newer Python, or start the server yourself")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | _CREATE_SUSPENDED} if os.name == "nt"
             else {"start_new_session": True})
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **group)
    if os.name == "nt":
        proc.job = None
        try:
            proc.job = jobs.create(proc)
            if proc.job is None:
                _warn("could not put the escalation server in a job object; stopping it may leave processes behind")
            if not jobs.resume(proc):
                raise OSError("could not resume the escalation server launcher after putting it in a job object")
        except BaseException:  # also Ctrl+C: the suspended launcher must not be left behind
            if proc.job is not None:
                jobs.terminate(proc.job)
            try:
                proc.kill()
            except OSError:
                pass
            if proc.job is not None:
                jobs.close(proc.job)
            raise
    return proc


_SIGKILL = getattr(signal, "SIGKILL", 9)  # Windows has no SIGKILL; only the POSIX branch sends it


EXIT_WAIT = 10.0  # seconds to wait for the whole tree to exit, so its GPU memory is free again
PS_TIMEOUT = 10.0  # the longest one `ps` call may take
STOP_BUDGET = 20.0  # the longest the whole of stop_tree may take, `ps` calls included
# Part of the stop budget kept back from the wait for the tree while no SIGKILL has gone out, so that listed processes
# can still be checked and get one. It counts from the start of the stop, so a slow listing shortens the time between
# SIGTERM and SIGKILL. It leaves room for that loop's last group check and one look: `ps` calls just under 2.5 s each.
KILL_RESERVE = 5.0
# What stopping a server this object started can cost at worst: the stop budget, the exit wait, the
# last port check of that wait (1 s; it may start right at the wait's end) and a second to spare. Kept
# back from the attempt's deadline from the launch until the stop is done, so the work in between is
# cut early and the stop still fits inside the attempt.
SERVER_STOP_RESERVE = STOP_BUDGET + EXIT_WAIT + 2
_ps_until = None  # when the stop budget ends (on _ps_clock), or None when no stop is running
_ps_clock = time.monotonic  # the clock _ps_until is read on: stop_tree's own clock while a stop runs
_ALREADY_REAPED = ("the escalation server's launcher was already reaped; its process group gets no further signal, "
                   "since the group ID may belong to someone else now")


def _ps_timeout() -> float:
    """How long the next `ps` call may take: PS_TIMEOUT, cut to the remaining stop budget."""
    if _ps_until is None:
        return PS_TIMEOUT
    return min(PS_TIMEOUT, _ps_until - _ps_clock())


def _posix_group_table() -> dict[int, tuple[int, bool]] | None:
    """Every process as {pid: (process group, is a zombie)}; None when it cannot be read, or was visibly cut off: it
    does not hold this process, as a complete table does, or `ps`'s last line has no newline. A member missing from a
    cut-off table would count as gone. The cut that cannot be seen is a `ps` output that ends exactly between two lines
    after this process's own row: it is taken as it is, so the processes missing from it count as gone."""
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
            timeout = _ps_timeout()
            if timeout <= 0:
                return None
            # one -o per column: POSIX lets ps read the rest of an -o argument after "=" as header text
            out = subprocess.run(["ps", "-A", "-o", "pid=", "-o", "pgid=", "-o", "stat="], capture_output=True,
                                 text=True, errors="replace", timeout=timeout)
            # without its newline the last line was cut off, perhaps inside its group number
            if out.returncode != 0 or not out.stdout.endswith("\n"):
                return None
            for line in out.stdout.splitlines():
                fields = line.split()
                table[int(fields[0])] = (int(fields[1]), len(fields) > 2 and fields[2].startswith("Z"))
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None
    return table if os.getpid() in table else None


def _group_alive(pgid: int) -> bool | None:
    """True while a member of the group is running. A zombie (exited, not yet reaped) does not count: the
    unreaped launcher is kept on purpose until its stop is done, and it must not hold the wait open. None when
    the process table cannot be read and the group still has a process, which may be only that zombie: `stop_tree`
    then kills the group and reaps the launcher, so that afterwards only a live member gives None."""
    table = _posix_group_table()
    if table is not None:
        return any(group == pgid and not zombie for group, zombie in table.values())
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return None


# Constants for `os.waitid`. Windows has neither, so there the Linux values stand in for the tests' fake `waitid`
_P_PID = getattr(os, "P_PID", 1)
_WEXITED = getattr(os, "WEXITED", 4)
_WNOHANG = getattr(os, "WNOHANG", 1)
_WNOWAIT = getattr(os, "WNOWAIT", 0x01000000)
_CLD_KILLED = getattr(os, "CLD_KILLED", 2)
_CLD_DUMPED = getattr(os, "CLD_DUMPED", 3)
# Apple's values for the C library's `waitid`, used on macOS without `os.waitid`; WNOWAIT differs from Linux's
_DARWIN_P_PID, _DARWIN_WNOHANG, _DARWIN_WEXITED, _DARWIN_WNOWAIT = 1, 0x1, 0x4, 0x20


class _SigInfo(ctypes.Structure):
    """The start of Apple's siginfo_t (104 bytes in all); the rest is room to spare."""
    _fields_ = [("si_signo", ctypes.c_int), ("si_errno", ctypes.c_int), ("si_code", ctypes.c_int),
                ("si_pid", ctypes.c_int), ("si_uid", ctypes.c_uint), ("si_status", ctypes.c_int),
                ("rest", ctypes.c_byte * 256)]


def _libc_waitid():
    """The C library's `waitid` on macOS; None on another platform or when it cannot be found."""
    if sys.platform != "darwin":
        return None
    try:
        call = ctypes.CDLL(None, use_errno=True).waitid
    except (OSError, AttributeError):
        return None
    call.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.POINTER(_SigInfo), ctypes.c_int]
    call.restype = ctypes.c_int
    return call


def _waitid(pid: int) -> tuple[int, int] | None:
    """(si_code, si_status) of the exited child `pid`, None while it runs; it is not reaped. Raises OSError on an error,
    ChildProcessError when `pid` is not our child. `os.waitid` is looked up at call time; Python has it on macOS only
    from 3.13, so there the C library's is called without it."""
    call = None if hasattr(os, "waitid") else _libc_waitid()
    if call is None:  # with neither, `os.waitid` raises AttributeError
        info = os.waitid(_P_PID, pid, _WEXITED | _WNOHANG | _WNOWAIT)
        return None if info is None else (info.si_code, info.si_status)
    info = _SigInfo()
    if call(_DARWIN_P_PID, pid, ctypes.byref(info), _DARWIN_WEXITED | _DARWIN_WNOHANG | _DARWIN_WNOWAIT) != 0:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number))
    return None if info.si_pid == 0 else (info.si_code, info.si_status)


def _exit_code(proc, posix: bool | None = None) -> int | None:
    """The exit code of `proc`, None while it runs. On POSIX this does not reap it: the unreaped launcher keeps
    its PID and process group ID reserved, so a signal to the group cannot reach a stranger's group. `_waitid` answers
    for our own child only; `launch` refuses to start a server without it. When it says the PID is not our child
    (someone else reaped the launcher), `poll()` records that in `proc.returncode`. Any other error of it counts as
    still running, warned about once per launcher. Neither that nor a missing `waitid` (an error here) is a reason to
    call `poll()`, which would reap the launcher."""
    if posix is None:
        posix = os.name != "nt"
    if not posix:
        return proc.poll()  # Windows: Popen's open handle keeps the PID reserved
    if getattr(proc, "returncode", None) is not None:
        return proc.returncode
    try:
        info = _waitid(proc.pid)
    except ChildProcessError:  # not our child: Popen's own answer
        return proc.poll()
    except OSError as exc:
        if not getattr(proc, "exit_unreadable", False):
            proc.exit_unreadable = True
            _warn(f"cannot read whether the escalation server's launcher has exited ({exc}); it is treated as still "
                  "running")
        return None
    if info is None:
        return None
    code, status = info
    return -status if code in (_CLD_KILLED, _CLD_DUMPED) else status


def _posix_process_table() -> tuple[dict[int, tuple[int, str | None]], bool] | None:
    """Every process as {pid: (parent, start time)}, from one read, and whether that table is whole; None when it
    cannot be read or comes back empty, since a real table holds at least this process. A start time is None when
    unreadable.

    It is not whole when it was visibly cut off: it does not hold this process, or `ps`'s last line has no newline.
    Its rows are still returned, except a last line that may end inside the parent number; one that goes on past it
    gets the start time None. The cut that cannot be seen is a `ps` output that ends exactly between two lines after
    this process's own row: it counts as whole."""
    table: dict[int, tuple[int, str | None]] = {}
    ended = True  # a /proc entry is read on its own, so there is no last line to cut
    try:
        if Path("/proc/self/stat").exists():
            for entry in Path("/proc").iterdir():
                if entry.name.isdigit():
                    try:  # the command name sits in parentheses and may hold spaces: split after the last one
                        rest = (entry / "stat").read_text().rpartition(")")[2].split()
                        table[int(entry.name)] = (int(rest[1]), rest[19] if len(rest) > 19 else None)
                    except (OSError, IndexError, ValueError):  # exited while we looked
                        continue
        else:
            timeout = _ps_timeout()
            if timeout <= 0:
                return None
            out = subprocess.run(["ps", "-A", "-o", "pid=", "-o", "ppid=", "-o", "lstart="], capture_output=True,
                                 text=True, errors="replace", timeout=timeout)
            if out.returncode != 0:
                return None
            for line in out.stdout.splitlines(keepends=True):
                ended = line.endswith("\n")
                # without its newline the line was cut off; with no third column, maybe inside the parent number
                if not ended and len(line.split(None, 2)) < 3:
                    continue
                child, parent, *when = line.split(None, 2)
                # a part of a start time would read as another process's
                table[int(child)] = (int(parent), when[0].strip() if when and ended else None)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    return (table, ended and os.getpid() in table) if table else None


def _posix_descendants(pid: int) -> dict[int, str | None] | None:
    """The processes `pid` started, and theirs, as {pid: start time}, from the parent links; None when they cannot
    be read. Each start time (None when unreadable) comes from the same read as the parent link, so it is that
    process's own also when its PID is reused right after; it is written as `_posix_start_times` gives it.

    From a table that is not whole (see `_posix_process_table`), what it holds is still listed, and it is warned that
    the list may be incomplete. The cut that cannot be seen is a `ps` output that ends exactly between two lines after
    this process's own row: a process missing from it is missed without a warning."""
    read = _posix_process_table()
    if read is None:
        return None
    table, whole = read
    if not whole:
        _warn("the list of the escalation server's processes may be incomplete, so a process of it may still be "
              "running")
    found, todo = [], [pid]
    while todo:
        current = todo.pop()
        kids = [c for c, (parent, _) in table.items() if parent == current and c != pid and c not in found]
        found += kids
        todo += kids
    return {p: table[p][1] for p in found}


def _posix_start_times(pids) -> dict[int, str | None]:
    """When each of `pids` started, which tells it from a later process with the same PID, from one read of the
    process table; None for one that cannot be read. No pids, no read."""
    if not pids:
        return {}
    read = _posix_process_table()
    table = read[0] if read else {}
    return {p: table[p][1] if p in table else None for p in pids}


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
        with socket.create_connection((parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)), timeout=deadline.quick(1)):
            return True
    except (OSError, ValueError):
        return False


def _warn(message: str) -> None:
    try:
        print(f"agent-loop: {message}", file=sys.stderr)
    except (OSError, ValueError):  # stderr closed or gone: the warning must not stop the shutdown
        pass


def _stop_job(proc, exited: bool, jobs, sleep, clock, warn, stop_end) -> None:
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
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                               timeout=min(EXIT_WAIT, max(0.0, stop_end - clock())))
            except (OSError, subprocess.TimeoutExpired):  # no taskkill: the wait below still bounds the stop
                pass
    waited_from = clock()
    end = min(waited_from + EXIT_WAIT, stop_end)
    if not exited:
        try:
            proc.wait(timeout=max(0.0, end - clock()))
        except (OSError, subprocess.TimeoutExpired):
            pass
    while terminated:
        active = jobs.active(job)
        if active == 0:
            break
        if active is None:
            warn("could not count the processes left in the escalation server's job object; not waiting for them")
            break
        if clock() >= end:
            warn(f"{active} processes of the escalation server are still running {end - waited_from:g} s after the stop")
            break
        sleep(min(0.25, max(0.0, end - clock())))
    if job is not None:
        jobs.close(job)
    proc.job, proc.job_closed = None, True


def _kill_group_and_reap(proc, sleep, clock, end, then=None, again=lambda: None) -> bool:
    """SIGKILL to the launcher's group while the unreaped launcher still holds its ID, then reap the launcher,
    waiting at most until `end` for it to exit. `then`, when given, runs between the signal and the wait, and `again`
    on each round of the wait. True once it is reaped: from then on the group ID may be a stranger's."""
    _signal_group(proc, _SIGKILL)
    if then:
        then()
    while proc.poll() is None and clock() < end:
        sleep(min(0.05, max(0.0, end - clock())))
        again()
    return proc.returncode is not None


def stop_tree(proc, *, jobs=_JOBS, group_alive=_group_alive,
              posix_descendants=_posix_descendants, pid_alive=_pid_alive, kill=_kill_pid,
              posix: bool | None = None, sleep=time.sleep, clock=time.monotonic, warn=_warn,
              exit_code=_exit_code, start_times=_posix_start_times) -> None:
    """Stop the process and the processes it started, and wait until all of them have exited.

    Waiting for the root alone is not enough: a model server's engine is a grandchild that can still
    hold the GPU memory for a moment after the root is gone, and the next Ollama model must find it free.
    Each wait is bounded (EXIT_WAIT seconds for the tree to exit), and the whole stop by STOP_BUDGET.

    A launcher that already exited may have left the server running, so the tree is stopped then too. On Windows the job
    object of `launch` is terminated and waited for until it holds no running process; no remembered PID is signalled.
    When there is no job or it cannot be terminated, that is warned about and only a still-running launcher is stopped,
    with `taskkill /T`. On POSIX the launcher is not reaped before the stop is done, except when the process table
    cannot be read (below): an exited, unreaped launcher still holds its PID and process group ID, so the signals to the
    group cannot reach a stranger; it is reaped last. When the process table cannot be read, an exited launcher cannot
    be told from a live member, so the group gets SIGKILL and the launcher is reaped right after it, during the stop.
    That happens as soon as the loop that waits for the group finds the table unreadable, or when the 10 s grace after
    SIGTERM ended without the launcher's exit being seen; in that case the listed descendants get SIGKILL before the
    wait for the launcher. The launcher is checked again before every group signal: one that somebody else reaped gets
    no further group signal (its group ID may be reused), only a warning, also when that happens during the stop, and
    then the group is not waited for after the signals; if that is seen right after the descendants are listed, none of
    them is signalled either. The group is stopped, and while the root is alive its descendants too, since a child that
    started its own session left the group and, once the root is gone, loses its parent link. A listed descendant gets
    SIGTERM, and, if it is still there after the wait, SIGKILL and up to 10 s more. It gets either signal only while its
    start time is the one read when it was listed, so a reused PID is left alone; one whose start time could not be read
    gets SIGTERM but no SIGKILL. One that got no SIGKILL of its own because its start time could not be read, at the
    listing or later, and still runs at the end, is warned about. The group gets SIGKILL once; only when the process
    table is lost after that SIGKILL it gets a second one right before the launcher is reaped.

    The whole stop takes at most STOP_BUDGET (20 s), `ps` calls included: every wait ends at the sooner of its own end
    and the budget's end, each `ps` call is cut to the budget left, and none runs once it is spent. The wait for the
    tree ends KILL_RESERVE before the budget does when processes were listed and no SIGKILL has gone out.

    When the group got no SIGKILL because it was found gone, it is asked once more after the descendants' SIGKILL, and
    gets one if it is not gone. A listed descendant that the look before SIGTERM could not confirm gets no SIGTERM;
    SIGKILL after the wait still follows if a later look matches.

    A listed process that still runs and got no SIGKILL because a look at its start time failed gets another look, and
    SIGKILL if it matches, on each round of the later waits: all of them when the grace ended without the launcher's
    exit, else only the last one. The warning is for those that still run and got no SIGKILL because their start time
    could not be read.

    When the table the descendants are listed from was cut off (it lacks this process, or its last `ps` line has no
    newline), those it holds are still stopped, and one warning says the list may be incomplete."""
    stop_end = clock() + STOP_BUDGET
    global _ps_until, _ps_clock
    old_ps_until, old_ps_clock = _ps_until, _ps_clock
    _ps_until, _ps_clock = stop_end, clock
    try:
        win = (os.name == "nt") if posix is None else not posix
        exited = exit_code(proc, not win) is not None
        if win:
            _stop_job(proc, exited, jobs, sleep, clock, warn, stop_end)
            return
        if getattr(proc, "returncode", None) is not None:
            warn(_ALREADY_REAPED)
            return
        listed = [] if exited else posix_descendants(proc.pid)
        if listed is None:
            warn("could not list the escalation server's processes; stopping its process group only")
        started = listed or {}  # the start time of each, read with the listing
        group_left = lambda: group_alive(proc.pid) is not False  # None (cannot tell) counts as left

        ours = [False]  # whether this function reaped the launcher
        warned = [False]

        def reaped_elsewhere():
            """True when somebody else reaped the launcher, so its group ID may be a stranger's: warned about once.
            `exit_code` is asked afresh every time, because asking also records in `proc.returncode` that somebody
            else reaped the launcher."""
            exit_code(proc, True)
            if ours[0] or getattr(proc, "returncode", None) is None:
                return False
            if not warned[0]:
                warned[0] = True
                warn(_ALREADY_REAPED)
            return True

        def signal_group(sig, reap=False, then=None):
            """`sig` to the group, only while its ID is still ours; True when it was sent. With `reap` (SIGKILL only)
            the launcher is reaped right after it, and `then` runs before the wait for its exit. Every group signal goes
            through here, so each one is preceded by a fresh look."""
            if reaped_elsewhere():
                return False
            if reap:
                end = min(clock() + 10, stop_end)
                ours[0] = _kill_group_and_reap(proc, sleep, clock, end, then, again)
            else:
                _signal_group(proc, sig)
            return True

        def exit_wait(limit, each=lambda: None):  # does not reap: see `_exit_code`
            end = min(clock() + limit, stop_end)
            while True:
                seen = exit_code(proc, True) is not None
                if seen or clock() >= end:
                    return seen
                sleep(min(0.05, max(0.0, end - clock())))
                each()

        if reaped_elsewhere():  # its group ID may be a stranger's now, and so may the listed PIDs
            started = {}
        tree = list(started)
        # looked at right before the signals to single processes: a PID may be reused at any moment of the stop
        unread = set()  # listed with a start time that some look could not read
        reused = set()  # read with another start time once: not ours, whatever a later look says
        sent_kill = set()

        def still_listed(pids):
            """Those of `pids` that are still the listed process, from one look at their start times."""
            asked = [p for p in pids if started[p] is not None and p not in reused]
            now = start_times(asked) if asked else {}
            for p in asked:
                if now[p] is None:
                    unread.add(p)
                elif now[p] != started[p]:
                    reused.add(p)
            return [p for p in asked if now[p] == started[p]]

        def kill_same(pids):
            same = still_listed(pids)
            for p in same:
                kill(p, _SIGKILL)
                sent_kill.add(p)
            return same

        def needs_kill(p):
            """True while `p`, listed with a start time, still runs, got no SIGKILL and is not known to be reused."""
            return started[p] is not None and p not in sent_kill | reused and pid_alive(p)

        def retry():
            """SIGKILL, after one look, to those that still need it; no look if there are none. Returns the matches."""
            return kill_same([p for p in tree if needs_kill(p)])

        grace_over = False  # the grace ended without the launcher's exit: every wait from then on retries

        def again():
            if grace_over:
                retry()

        signal_group(signal.SIGTERM)
        same = still_listed(tree)
        for pid in tree:
            if started[pid] is None or pid in same:  # an unreadable start time still gets SIGTERM, never SIGKILL
                kill(pid, signal.SIGTERM)
        killed = sigkilled = False  # `killed`: SIGKILL came from `_kill_group_and_reap`; `sigkilled`: from either
        if not exited and not exit_wait(10):  # SIGTERM was not enough
            grace_over = True
            if group_alive(proc.pid) is None:
                # The table cannot be read: kill the group while its ID is still ours, then the listed processes, before
                # the wait for the launcher can spend the budget, and reap it.
                if not signal_group(_SIGKILL, reap=True, then=lambda: kill_same(tree)):
                    kill_same(tree)  # no group signal: somebody else reaped the launcher
                killed = sigkilled = True
            else:
                sigkilled = True
                signal_group(_SIGKILL)
                # not listed again: a child in its own session loses its parent link once the launcher is gone
                kill_same(tree)
                exit_wait(10, again)
        end = min(clock() + EXIT_WAIT, stop_end - KILL_RESERVE if tree and not sigkilled else stop_end)
        while True:
            alive = group_alive(proc.pid)
            if alive is None and not killed:
                # This is reached only after the launcher's exit was seen, or after the grace period and a SIGKILL.
                # Nothing tells the launcher from a live member: kill the group while its ID is still ours, then reap
                # the launcher, so that only a live member can hold the wait open. A launcher that turns out to be
                # reaped by someone else gets no signal.
                signal_group(_SIGKILL, reap=True)
                killed = sigkilled = True
                alive = group_alive(proc.pid)
            if (alive is False and not any(pid_alive(p) for p in tree)) or clock() >= end:
                break
            sleep(min(0.25, max(0.0, end - clock())))
            again()
        reaped_elsewhere()  # warns also when no group signal is left to send
        # A second SIGKILL changes nothing. The first goes out also when the launcher exited: its group ID is still ours.
        stubborn = not sigkilled and alive is not False and signal_group(_SIGKILL)  # None (cannot tell) counts as left
        # out of the group, or ignoring SIGTERM
        survivors = kill_same([p for p in tree if pid_alive(p)])
        # one "gone" may be wrong (a scan of the process table is no snapshot): ask again if the group got no SIGKILL
        if not sigkilled and not stubborn:
            stubborn = group_left() and signal_group(_SIGKILL)
        end = min(clock() + 10, stop_end)
        while ((stubborn and group_left()) or any(pid_alive(p) for p in survivors)
               or any(needs_kill(p) for p in tree)) and clock() < end:
            sleep(min(0.25, max(0.0, end - clock())))
            survivors += retry()
        unchecked = [p for p in tree
                     if (started[p] is None or p in unread) and p not in reused | sent_kill and pid_alive(p)]
        if unchecked:
            warn(f"could not confirm that the processes {unchecked} still belong to the escalation server; they may "
                 "still be running and got no SIGKILL of their own")
        proc.poll()  # reap the launcher now, after the group is done with
    finally:
        _ps_until, _ps_clock = old_ps_until, old_ps_clock


def _signal_group(proc, sig) -> None:
    if getattr(proc, "returncode", None) is not None:
        return  # already reaped (by someone else): the pid, so the group ID, may now be a stranger's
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
        self._hold = None
        self.start_seconds = None  # seconds from the last launch until it answered or the start failed; evals resets it for each attempt

    def check_served(self, role: str, spec: str, answered: bool = False) -> bool:
        """Ask the server of `spec` once. True when it lists `role`'s model. False when it has nothing loaded before
        a call, which loads the model: the caller asks again with `answered`, and then only True will do. A list still
        empty by then is no evidence of a wrong model: a plain InfrastructureError, not WrongModelError. Anything else
        raises. Nothing is started or stopped."""
        base_url = base_url_of(spec)
        _require_loopback(base_url, spec)
        cut = deadline.quick(3) < 3  # the attempt ends the ask early, maybe a moment before its clock gets there
        reply = None if deadline.expired() else self._answers(base_url)  # past the deadline nothing is asked
        if not reply:
            deadline.check()
            message = f"the server did not answer {base_url}/models with HTTP 200, so its model cannot be checked"
            raise deadline.AttemptTimeout(message) if cut else InfrastructureError(message)
        if reply.nothing_loaded:
            if not answered:
                return False
            raise InfrastructureError(f"{base_url}/models lists no text model after the answer, so the model that "
                                      "answered cannot be confirmed; the answer was thrown away")
        if problem := wrong_model(reply, role, spec):
            raise WrongModelError(problem)
        return True

    def ensure_up(self, spec: str, settings: dict | None) -> bool:
        """Make sure the server in `spec` answers before a call, with its model or nothing loaded; start it if
        `settings` say how. True when it listed the model, as `check_served`."""
        base_url = base_url_of(spec)
        _require_loopback(base_url, spec)
        if not settings:  # nothing to start or wait for
            return self.check_served("escalation", spec)
        if self.proc is not None and not deadline.holding(self._hold):  # its reserve is not held in this block
            self._release_hold()  # one set aside for this block must not come back after it
            self._hold = deadline.hold(SERVER_STOP_RESERVE)  # so its stop is paid for inside this attempt too
        if (confirmed := self._ready(base_url, spec)) is not None:
            return confirmed
        self._base_url = base_url
        if self.proc is not None and _exit_code(self.proc) is not None:  # it died: stop what it left behind first
            old, self.proc = self.proc, None
            self._cleanup_begins()
            try:
                self._stop(old)
                self._wait_until_silent()  # a server still closing its socket would fail the relaunch
            finally:
                self._release_hold()
        launched_at = None
        if self.proc is None:  # never started, or it died: start it
            deadline.check()  # nothing is launched past the attempt's deadline; the stop above can take long
            left = deadline.remaining()
            if left is not None and left <= SERVER_STOP_RESERVE:  # its stop would not fit in the time left
                raise deadline.AttemptTimeout(f"{left:g} s left, not more than the escalation server's stop "
                                              f"reserve ({SERVER_STOP_RESERVE:g} s); the server was not started")
            if self._port_open(base_url):
                raise InfrastructureError(f"something is already listening at {base_url} but does not answer "
                                          f"{base_url}/models with HTTP 200; the escalation server was not started")
            launched_at = self._clock()
            try:
                self.proc = self._launch(list(settings["start"]), self._log_path)
                self._hold = deadline.hold(SERVER_STOP_RESERVE)
            except OSError as exc:
                self.start_seconds = round(self._clock() - launched_at, 1)  # a launch that failed is a failed start too
                self.proc = None
                raise InfrastructureError(f"could not start the escalation server: {type(exc).__name__}: {exc}") from exc
            if not self._registered:  # the server is started again for each escalation; one exit hook is enough
                self._register(self.shutdown)
                self._registered = True
        try:
            try:
                timeout = deadline.cap(settings["ready_timeout"])
            except deadline.AttemptTimeout:
                self.shutdown()  # the deadline passed during the launch: stop the server this object started
                raise
            return self._wait_ready(base_url, spec, timeout, cut=timeout < settings["ready_timeout"])
        finally:
            if launched_at is not None:
                self.start_seconds = round(self._clock() - launched_at, 1)

    def _ready(self, base_url: str, spec: str) -> bool | None:
        """None until the server answers. True when it lists the model of `spec`, False when it has nothing loaded.
        One that lists something else is stopped, if this object started it, and raises WrongModelError: waiting
        longer would not change its model."""
        if deadline.expired():  # past the deadline nothing is asked
            return None
        reply = self._answers(base_url)
        if not reply:
            return None
        if reply.nothing_loaded:
            return False
        problem = wrong_model(reply, "escalation", spec)
        if problem:
            self.shutdown()
            raise WrongModelError(problem)
        return True

    def _wait_ready(self, base_url: str, spec: str, timeout: float, cut: bool = False) -> bool:
        end = self._clock() + timeout
        while True:
            code = _exit_code(self.proc)
            # exit code 0 can be a launcher that left the server running
            if code not in (None, 0):
                self.shutdown()  # the launcher may have left the server running: stop what it left
                raise InfrastructureError(f"the escalation server exited with code {code} before it answered "
                                          f"(output: {self._log_path})")
            if (confirmed := self._ready(base_url, spec)) is not None:
                return confirmed
            if self._clock() >= end:
                self.shutdown()
                message = f"the escalation server did not answer within {timeout:g} s (output: {self._log_path})"
                if cut:  # the attempt's time limit ended the wait: the stop just released the reserve, so check it now
                    raise deadline.AttemptTimeout(message)
                raise InfrastructureError(message)
            self._sleep(max(0.0, min(READY_INTERVAL, end - self._clock())))

    def shutdown(self) -> None:
        """Stop the server this object started; does nothing for one it did not start."""
        proc, self.proc = self.proc, None
        if proc is not None:
            self._cleanup_begins()
            try:
                self._stop(proc)
                self._wait_until_silent()
            finally:
                self._release_hold()

    def _cleanup_begins(self) -> None:
        """The work the server served is over: whether it ran into the reserved deadline is judged now, not after
        the stop."""
        if self._hold is not None:
            deadline.cleanup(self._hold)

    def _release_hold(self) -> None:
        if self._hold is not None:
            deadline.release(self._hold)
        self._hold = None

    def _wait_until_silent(self) -> None:
        """Wait until nothing listens at the server's address, so its engine has released the GPU before Ollama loads
        a model."""
        end = self._clock() + EXIT_WAIT
        while self._base_url and self._port_open(self._base_url):
            left = end - self._clock()
            if left <= 0:
                _warn(f"the escalation server at {self._base_url} still listens {EXIT_WAIT:g} s after it was stopped")
                return
            self._sleep(min(0.25, left))


SERVER = EscalationServer()
