"""Temporary: print how kqueue, process exit and ps behave on the macOS runner.

One line per fact, raw values only. Always exits 0.
"""

import collections
import contextlib
import ctypes
import errno
import os
import platform
import select
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

WAIT = 5
NOTE_EXITSTATUS = 0x04000000
CHILDREN = []


def emit(section, fact, value):
    print(f"{section}: {fact} = {value}", flush=True)


def describe(error):
    name = ""
    if isinstance(error, OSError) and error.errno is not None:
        name = f"{errno.errorcode.get(error.errno, error.errno)} "
    return f"ERROR {type(error).__name__}: {name}{error}"


def attempt(section, fact, call):
    """Print what call() returns or raises; return True if it did not raise."""
    try:
        emit(section, fact, call())
    except Exception as error:
        emit(section, fact, describe(error))
        return False
    return True


@contextlib.contextmanager
def child(args, **kwargs):
    process = subprocess.Popen(args, **kwargs)
    CHILDREN.append(process.pid)
    try:
        yield process
    finally:
        if process.returncode is None:
            process.kill()
            process.wait(timeout=WAIT)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe:
                with contextlib.suppress(OSError):
                    pipe.close()


def waiter(code):
    """A child that stays alive until its stdin closes, then exits with code."""
    script = f"import sys; sys.stdin.read(); raise SystemExit({code})"
    return child([sys.executable, "-c", script], stdin=subprocess.PIPE)


def new_queue():
    return contextlib.closing(select.kqueue())


def watch(queue, pid):
    event = select.kevent(
        pid,
        filter=select.KQ_FILTER_PROC,
        flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE,
        fflags=select.KQ_NOTE_EXIT | NOTE_EXITSTATUS,
    )
    queue.control([event], 0, 0)
    return "ok"


def show(events):
    return [
        {
            name: f"{getattr(event, name)!r} ({getattr(event, name):#x})"
            for name in ("ident", "filter", "data", "fflags", "flags")
        }
        for event in events
    ]


def read(queue, timeout=WAIT):
    return show(queue.control(None, 1, timeout))


def reap(process):
    """os.waitpid with a time limit; returns the raw status."""
    end = time.monotonic() + WAIT
    while True:
        pid, status = os.waitpid(process.pid, os.WNOHANG)
        if pid:
            process.returncode = os.waitstatus_to_exitcode(status)
            return f"{status!r} ({status:#x}), exitcode {process.returncode}"
        if time.monotonic() > end:
            raise TimeoutError("child did not exit")
        time.sleep(0.01)


def ps_rows(section, label, pids):
    """The ps rows of pids, always with ps's exit code and stderr: no row and a failed ps look different."""
    wanted = [str(pid) for pid in pids]
    commands = [["ps", "-A", "-o", "pid=", "-o", "pgid=", "-o", "stat="],
                ["ps", "-A", "-o", "pid=", "-o", "ppid=", "-o", "lstart="]]
    commands += [["ps", "-o", "lstart=", "-p", pid] for pid in wanted]
    for command in commands:
        name = f"{label} [{' '.join(command)}]"
        try:
            with child(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
                out, err = process.communicate(timeout=WAIT)
            lines = out.decode(errors="replace").splitlines()
            if "-p" not in command:
                lines = [x for x in lines if x.split()[:1] and x.split()[0] in wanted]
            emit(section, name, f"exit code {process.returncode}, stderr {err!r}, rows {lines!r}")
        except Exception as error:
            emit(section, name, describe(error))


def versions():
    emit("versions", "sys.version", repr(sys.version))
    emit("versions", "mac_ver", platform.mac_ver())
    emit("versions", "machine", platform.machine())
    emit("versions", "has os.waitid", hasattr(os, "waitid"))
    emit("versions", "has select.kqueue", hasattr(select, "kqueue"))
    emit("versions", "select KQ_NOTE names", [n for n in dir(select) if n.startswith("KQ_NOTE")])


def status():
    cases = [("exit 0", 0, None), ("exit 3", 3, None), ("exit 255", 255, None),
             ("SIGTERM", 0, "SIGTERM"), ("SIGKILL", 0, "SIGKILL")]
    for label, code, sig in cases:
        try:
            with new_queue() as queue, waiter(code) as process:
                attempt("status", f"{label} register", lambda: watch(queue, process.pid))
                if sig:
                    process.send_signal(getattr(signal, sig))
                else:
                    process.stdin.close()
                attempt("status", f"{label} event", lambda: read(queue))
                attempt("status", f"{label} waitpid", lambda: reap(process))
        except Exception as error:
            emit("status", label, describe(error))


def gate():
    command = ["/bin/sh", "-c", 'read -r go || exit 125; exec "$@" </dev/null', "sh",
               sys.executable, "-c", "raise SystemExit(7)"]
    for label, line in (("go written", b"go\n"), ("closed without go", None)):
        try:
            with new_queue() as queue, child(
                command, stdin=subprocess.PIPE, start_new_session=True
            ) as process:
                attempt("gate", f"{label} register", lambda: watch(queue, process.pid))
                if line:
                    process.stdin.write(line)
                process.stdin.close()
                attempt("gate", f"{label} event", lambda: read(queue))
                attempt("gate", f"{label} waitpid", lambda: reap(process))
        except Exception as error:
            emit("gate", label, describe(error))


def zombie():
    if os.name != "posix":  # os.kill(pid, 0) means something else on Windows
        raise OSError("POSIX only")

    def register(label, pid):
        try:
            with new_queue() as queue:
                if attempt("zombie", f"{label} register", lambda: watch(queue, pid)):
                    attempt("zombie", f"{label} event", lambda: read(queue, 1))
        except Exception as error:
            emit("zombie", f"{label} register", describe(error))

    with child(
        [sys.executable, "-c", "pass"], stdout=subprocess.PIPE, start_new_session=True
    ) as process:
        pid = process.pid
        if not select.select([process.stdout], [], [], WAIT)[0]:
            raise TimeoutError("no EOF from child")
        emit("zombie", "stdout read", process.stdout.read())
        time.sleep(0.5)
        ps_rows("zombie", "unreaped", [pid])
        register("unreaped", pid)
        attempt("zombie", "unreaped kill 0", lambda: os.kill(pid, 0))
        attempt("zombie", "unreaped killpg 0", lambda: os.killpg(pid, 0))
        attempt("zombie", "unreaped killpg SIGTERM", lambda: os.killpg(pid, signal.SIGTERM))
        attempt("zombie", "waitpid", lambda: reap(process))
        register("reaped", pid)
        attempt("zombie", "reaped kill 0", lambda: os.kill(pid, 0))


def gone(pid):
    """True once pid no longer exists, False if it still does after WAIT."""
    end = time.monotonic() + WAIT
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() > end:
            return False
        time.sleep(0.01)


def group():
    """A session leader that exited and is not reaped, with a member of its group still alive."""
    if os.name != "posix":
        raise OSError("POSIX only")
    script = (
        "import subprocess as s; "
        "print(s.Popen(['sleep', '20'], stdin=s.DEVNULL, stdout=s.DEVNULL, stderr=s.DEVNULL).pid, flush=True)"
    )
    member, member_gone = None, False
    try:
        with child(
            [sys.executable, "-c", script], stdout=subprocess.PIPE, start_new_session=True
        ) as process:
            pgid = process.pid
            out = b""
            end = time.monotonic() + WAIT
            while True:
                if not select.select([process.stdout], [], [], max(0, end - time.monotonic()))[0]:
                    raise TimeoutError("no EOF from leader")
                data = os.read(process.stdout.fileno(), 100)
                if not data:
                    break
                out += data
                if member is None and b"\n" in out:
                    member = int(out.split()[0])
                    CHILDREN.append(member)
            emit("group", "leader pid, member pid", (pgid, member))
            if member is None:
                raise ValueError("no member pid")
            time.sleep(0.5)
            ps_rows("group", "leader unreaped", [pgid, member])
            attempt("group", "killpg 0", lambda: os.killpg(pgid, 0))
            attempt("group", "killpg SIGTERM", lambda: os.killpg(pgid, signal.SIGTERM))
            member_gone = gone(member)
            emit("group", "member gone after SIGTERM", member_gone)
            ps_rows("group", "after SIGTERM", [member])
            attempt("group", "only zombie leader killpg 0", lambda: os.killpg(pgid, 0))
            attempt("group", "leader waitpid", lambda: reap(process))
    finally:
        if member is not None and not member_gone:
            with contextlib.suppress(ProcessLookupError):
                os.kill(member, signal.SIGKILL)
            gone(member)


def non_child():
    for label, pid in (("pid 1", 1), ("parent", os.getppid())):
        try:
            with new_queue() as queue:
                if attempt("non-child", f"{label} register", lambda: watch(queue, pid)):
                    attempt("non-child", f"{label} read", lambda: read(queue, 0))
        except Exception as error:
            emit("non-child", label, describe(error))


def consumed():
    with new_queue() as queue, waiter(0) as process:
        watch(queue, process.pid)
        process.stdin.close()
        emit("consumed", "first read", read(queue))
        attempt("consumed", "second read", lambda: read(queue, 0))
        attempt("consumed", "waitpid", lambda: reap(process))


def order():
    outcomes = collections.Counter({"reaped at once": 0, "returned 0": 0})
    longest = 0.0
    try:
        for _ in range(50):
            with new_queue() as queue, waiter(0) as process:
                watch(queue, process.pid)
                process.stdin.close()
                if not queue.control(None, 1, WAIT):
                    raise TimeoutError("no exit event")
                pid, status = os.waitpid(process.pid, os.WNOHANG)
                if pid:
                    outcomes["reaped at once"] += 1
                else:
                    outcomes["returned 0"] += 1
                    start = time.monotonic()
                    while not pid:
                        if time.monotonic() - start > WAIT:
                            raise TimeoutError("not reapable after the exit event")
                        time.sleep(0.0001)
                        pid, status = os.waitpid(process.pid, os.WNOHANG)
                        longest = max(longest, time.monotonic() - start)
                process.returncode = os.waitstatus_to_exitcode(status)
    finally:
        emit("order", "first waitpid after event", dict(outcomes))
        emit("order", "longest delay until reaped, seconds", f"{longest:.6f}")


def second_register():
    outcomes = collections.Counter()
    try:
        for _ in range(50):
            with new_queue() as queue, new_queue() as second, waiter(0) as process:
                watch(queue, process.pid)
                process.stdin.close()
                if not queue.control(None, 1, WAIT):
                    raise TimeoutError("no exit event")
                try:
                    watch(second, process.pid)
                    outcomes["success"] += 1
                except OSError as error:
                    outcomes[errno.errorcode.get(error.errno, str(error.errno))] += 1
                reap(process)
    finally:
        emit("second-register", "result after the event", dict(outcomes))


def inheritance():
    with new_queue() as queue:
        fd = queue.fileno()
        emit("inheritance", "kqueue fd", fd)
        emit("inheritance", "get_inheritable", os.get_inheritable(fd))
        script = "import os, sys; print(os.fstat(int(sys.argv[1])))"
        with child(
            [sys.executable, "-c", script, str(fd)],
            close_fds=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as process:
            out, err = process.communicate(timeout=WAIT)
            emit("inheritance", "child exit code", process.returncode)
            emit("inheritance", "child fstat stdout", repr(out))
            emit("inheritance", "child fstat stderr last line", repr(err.splitlines()[-1:]))


def ps():
    with waiter(0) as target:
        pid = str(target.pid)
        emit("ps", "child pid", pid)
        commands = [
            ["ps", "-A", "-o", "pid=,pgid=,stat="],
            ["ps", "-A", "-o", "pid=", "-o", "pgid=", "-o", "stat="],
            ["ps", "-A", "-o", "pid=,ppid=,lstart="],
            ["ps", "-A", "-o", "pid=", "-o", "ppid=", "-o", "lstart="],
            ["ps", "-o", "lstart=", "-p", pid],
        ]
        for command in commands:
            name = " ".join(command)
            try:
                with child(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
                    out, err = process.communicate(timeout=WAIT)
                lines = out.decode(errors="replace").splitlines()
                mine = lines if "-p" in command else [x for x in lines if x.split()[:1] == [pid]]
                emit("ps", f"[{name}] exit code", process.returncode)
                emit("ps", f"[{name}] stderr", repr(err))
                emit("ps", f"[{name}] first 3 lines", repr(lines[:3]))
                emit("ps", f"[{name}] child line", repr(mine[:1]))
            except Exception as error:
                emit("ps", f"[{name}]", describe(error))


def hostname():
    start = time.monotonic()
    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    seconds = time.monotonic() - start
    server.server_close()
    emit("hostname", "HTTPServer construct seconds", f"{seconds:.3f}")


def children():
    if os.name != "posix":
        raise OSError("POSIX only")
    for pid in list(CHILDREN):  # a copy: ps_rows adds its own ps processes to the list
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            emit("children", f"pid {pid} exists", False)
            continue
        except OSError as error:
            emit("children", f"pid {pid} kill 0", describe(error))
        else:
            emit("children", f"pid {pid} exists", True)
        ps_rows("children", f"pid {pid}", [pid])  # shows whether it is ours or a reused PID


def reaped_first():
    """The child is reaped before its exit event is read: does the event still come?"""
    with new_queue() as queue, waiter(3) as process:
        watch(queue, process.pid)
        process.stdin.close()
        attempt("reaped-first", "waitpid", lambda: reap(process))
        attempt("reaped-first", "event after the reap", lambda: read(queue))


def libc_waitid():
    """waitid from the C library, which Python 3.12 does not offer on macOS: read an exit without reaping it."""
    if sys.platform != "darwin":  # the struct and the constants below are Apple's
        raise OSError("macOS only")
    libc = ctypes.CDLL(None, use_errno=True)
    p_pid, wnohang, wexited, wnowait = 1, 0x1, 0x4, 0x20

    class SigInfo(ctypes.Structure):
        _fields_ = [("si_signo", ctypes.c_int), ("si_errno", ctypes.c_int), ("si_code", ctypes.c_int),
                    ("si_pid", ctypes.c_int), ("si_uid", ctypes.c_uint), ("si_status", ctypes.c_int),
                    ("rest", ctypes.c_byte * 256)]  # larger than the real struct on purpose

    libc.waitid.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.POINTER(SigInfo), ctypes.c_int]
    libc.waitid.restype = ctypes.c_int

    def ask(pid):
        info = SigInfo()
        if libc.waitid(p_pid, pid, ctypes.byref(info), wexited | wnohang | wnowait) != 0:
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number))
        return f"pid {info.si_pid}, code {info.si_code}, status {info.si_status}"

    for label, sig in (("exit 3", None), ("SIGKILL", signal.SIGKILL)):
        with waiter(3) as process:
            attempt("libc-waitid", f"{label} running", lambda: ask(process.pid))
            if sig:
                process.send_signal(sig)
            else:
                process.stdin.close()
            time.sleep(0.5)
            attempt("libc-waitid", f"{label} exited", lambda: ask(process.pid))
            attempt("libc-waitid", f"{label} asked again", lambda: ask(process.pid))
            attempt("libc-waitid", f"{label} waitpid", lambda: reap(process))
            attempt("libc-waitid", f"{label} after the reap", lambda: ask(process.pid))


def main():
    sections = [versions, status, gate, zombie, group, non_child, consumed, order,
                second_register, reaped_first, libc_waitid, inheritance, ps, hostname, children]
    for section in sections:
        try:
            section()
        except Exception as error:
            print(f"{section.__name__.replace('_', '-')}: {describe(error)}", flush=True)


if __name__ == "__main__":
    main()
