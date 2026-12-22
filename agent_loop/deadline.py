"""The deadline of the eval attempt in progress: every wait inside an attempt is cut at it."""

import contextlib
import socket
import threading
import time

import httpcore
import httpx


class AttemptTimeout(Exception):
    """The eval attempt ran past its deadline."""


# Every function reads the clock through _clock() at call time, so tests can replace it.
_clock = time.monotonic
_at: float | None = None
# True inside an until() block. Blocks do not nest, so every active hold belongs to the block in progress.
_in_block = False
# Set when the work a hold protected ran into the deadline that hold moved sooner (judged when its cleanup
# began, or else when it is released): the attempt's work time is over, and the reserved time was only for
# the cleanup. until() clears it for its block.
_spent = False

# Holds keep time in reserve: while any are active, every function below reads the deadline as
# _at - (the sum of the active holds). until() sets aside the holds made before its block and drops the
# ones made inside it on the way out.
_holds: list = []


class _Hold:
    """One reserve of seconds, kept back from the deadline until it is released."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.cleanup_reached = None  # set by cleanup(): had its moved deadline arrived when the cleanup began
        self.released = False


# The longest wait a socket or request timeout may hold: on Windows socket.settimeout raises
# OverflowError above about 2,147,483 s, and a pool wait (threading) above 4,294,967 s, so a
# far-off deadline, or a larger timeout given while a deadline is set, is cut to this.
_MAX_WAIT = 1_000_000.0


@contextlib.contextmanager
def until(at: float | None):
    """Set the deadline (a `_clock()` time, or None for none) for the block. Blocks do not nest: one inside
    another raises RuntimeError, so every reserve belongs to the one attempt in progress. Holds made before
    the block are set aside for it and come back after it unless released; holds made inside are dropped."""
    global _at, _spent, _in_block
    if _in_block:
        raise RuntimeError("deadline blocks do not nest: an until() block is already in progress")
    set_aside = list(_holds)
    _holds.clear()
    _at, _spent, _in_block = at, False, True
    try:
        yield
    finally:
        _at, _spent, _in_block = None, False, False
        _holds[:] = [handle for handle in set_aside if not handle.released]


def hold(seconds: float) -> "_Hold":
    """Keep `seconds` in reserve: from now on the deadline acts as if it were `seconds` sooner, for
    remaining(), expired(), check(), cap(), quick() and _cut(). With no deadline set, the hold
    changes nothing. Ends with release(handle), or when the until() block it was made in ends."""
    if not seconds >= 0:  # NaN fails this too; a negative hold would move the deadline later
        raise ValueError(f"a hold needs 0 or more seconds, not {seconds!r}")
    handle = _Hold(seconds)
    _holds.append(handle)
    return handle


def release(handle: "_Hold") -> None:
    """End a hold; releasing twice or an unknown handle does nothing. When the deadline it moved sooner had
    arrived as its cleanup began (see cleanup(); with no cleanup marked, as it is released), the attempt stays
    expired: the reserved time was for the cleanup, not for more work. A hold that until() set aside and
    that is released during the block stays released after it."""
    global _spent
    if handle.released:
        return
    handle.released = True
    if handle in _holds and _at is not None:
        reached = handle.cleanup_reached
        if reached is None:
            reached = _clock() >= _at - _held()
        if reached:
            _spent = True
    try:
        _holds.remove(handle)
    except ValueError:
        pass


def cleanup(handle: "_Hold") -> None:
    """Mark that the work `handle` protects is over and its cleanup begins: whether that work ran into the
    deadline the hold moved sooner is judged now, not when the cleanup ends. Only the first mark counts; an
    unknown or released handle, or one held with no deadline set, is left alone."""
    if handle in _holds and _at is not None and handle.cleanup_reached is None:
        handle.cleanup_reached = _clock() >= _at - _held()


def holding(handle: "_Hold | None") -> bool:
    """True while `handle` is an active hold: inside an until() block, one made in that block."""
    return handle in _holds


@contextlib.contextmanager
def reserve(seconds: float):
    """Hold `seconds` in reserve for the block; the hold ends when the block does, exception or not."""
    handle = hold(seconds)
    try:
        yield handle
    finally:
        release(handle)


def _held() -> float:
    """The seconds currently kept in reserve by the active holds."""
    return sum(handle.seconds for handle in _holds)


def remaining() -> float | None:
    """Time left until the deadline, or None when no deadline is set. Active holds count as if
    the deadline were that much sooner."""
    if _at is None:
        return None
    left = _at - _held() - _clock()
    return min(left, 0.0) if _spent else left


def expired() -> bool:
    """True when a deadline is set and its time has arrived, active holds included."""
    return _at is not None and (_spent or _clock() >= _at - _held())


def check() -> None:
    """Raise AttemptTimeout if the attempt's deadline has passed."""
    if expired():
        raise AttemptTimeout("the attempt ran past its deadline")


def cap(seconds: float) -> float:
    """seconds, shortened to the time left in the attempt."""
    left = remaining()
    if left is None:
        return seconds
    if left <= 0:
        raise AttemptTimeout("the attempt ran past its deadline")
    return min(seconds, left)


def quick(seconds: float) -> float:
    """The limit of a short local request that never raises AttemptTimeout: `seconds`, shortened to the time left.
    Past the deadline it is `seconds` again, for the requests made while the escalation server is stopped."""
    left = remaining()
    return seconds if left is None or left <= 0 else min(seconds, left)


class _DeadlineStream(httpx.SyncByteStream):
    """Hands chunks on one at a time, cutting the stream at the deadline."""

    def __init__(self, inner):
        self._inner = inner

    def __iter__(self):
        for chunk in self._inner:
            check()
            yield chunk

    def close(self):
        self._inner.close()


def _cut(call, timeout: float | None):
    """call(timeout) with `timeout` lowered to the time left now, never past _MAX_WAIT; AttemptTimeout when
    none is left, or when the call times out on the lowered value (a socket can time out a moment before
    the clock reaches the deadline); a call cut to _MAX_WAIT keeps its plain timeout, since that value
    is not the time left."""
    left = remaining()
    if left is not None and left <= 0:
        raise AttemptTimeout("the attempt ran past its deadline")
    if left is None:
        return call(timeout)
    if timeout is not None and timeout < left:
        return call(min(timeout, _MAX_WAIT))
    if left > _MAX_WAIT:
        return call(_MAX_WAIT)
    try:
        return call(left)
    except httpcore.TimeoutException as exc:
        raise AttemptTimeout("the attempt ran past its deadline during a request") from exc


class _DeadlineStreamOfSocket:
    """A network stream whose every read, write and TLS start gets at most the time left."""

    def __init__(self, inner):
        self._inner = inner

    def read(self, max_bytes, timeout=None):
        return _cut(lambda t: self._inner.read(max_bytes, timeout=t), timeout)

    def write(self, buffer, timeout=None):
        return _cut(lambda t: self._inner.write(buffer, timeout=t), timeout)

    def close(self):
        self._inner.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        return _DeadlineStreamOfSocket(
            _cut(lambda t: self._inner.start_tls(ssl_context, server_hostname, timeout=t), timeout))

    def get_extra_info(self, info):
        return self._inner.get_extra_info(info)


def _look_up(host, port) -> list[str]:
    """Resolve `host` in a background thread so the wait stops at the deadline, and return its addresses
    in order, each once."""
    check()
    box = {}

    def run():
        try:
            box["result"] = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except Exception as exc:
            box["exc"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(min(remaining(), _MAX_WAIT))
    if thread.is_alive():
        raise AttemptTimeout("the attempt ran past its deadline during the name lookup")
    if "exc" in box:
        exc = box["exc"]
        if isinstance(exc, OSError):
            raise httpcore.ConnectError(str(exc)) from exc
        raise httpcore.ConnectError(f"the name lookup failed: {type(exc).__name__}: {exc}") from exc
    addresses = []
    for result in box["result"]:
        address = result[4][0]
        if address not in addresses:
            addresses.append(address)
    return addresses


class _DeadlineBackend:
    """An httpcore network backend whose every connect and socket call gets at most the time left."""

    def __init__(self, inner, look_up_names=False):
        self._inner = inner
        self._look_up_names = look_up_names

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        if self._look_up_names and remaining() is not None:
            last = None
            for address in _look_up(host, port):
                try:
                    return _DeadlineStreamOfSocket(
                        _cut(lambda t: self._inner.connect_tcp(address, port, timeout=t,
                                                               local_address=local_address,
                                                               socket_options=socket_options), timeout))
                # a timed-out address moves on, as on main; AttemptTimeout (the time left ran out) still ends the loop
                except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                    last = exc
            if last is None:
                raise httpcore.ConnectError(f"no address found for {host}")
            raise last
        return _DeadlineStreamOfSocket(
            _cut(lambda t: self._inner.connect_tcp(host, port, timeout=t, local_address=local_address,
                                                   socket_options=socket_options), timeout))

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        return _DeadlineStreamOfSocket(
            _cut(lambda t: self._inner.connect_unix_socket(path, timeout=t, socket_options=socket_options), timeout))

    def sleep(self, seconds):
        self._inner.sleep(seconds)


def cut_sockets(transport: httpx.HTTPTransport, look_up_names: bool = False) -> None:
    """Cut every later socket call of `transport` at the deadline, not only the request's timeouts (httpcore reads
    the "read" timeout once per body). With `look_up_names` the name lookup stops at the deadline too. The pool's
    backend is private: if it is missing, this raises AttributeError rather than let requests run with no limit."""
    pool = transport._pool
    pool._network_backend = _DeadlineBackend(pool._network_backend, look_up_names)


class DeadlineTransport(httpx.BaseTransport):
    """An httpx transport that cuts a request at the attempt's deadline: it refuses to send once the
    deadline has passed, lowers the request's timeouts to the time left, and stops a streamed reply
    between chunks (closing the connection, which makes the model server stop generating)."""

    def __init__(self, inner: httpx.BaseTransport | None = None):
        if inner is None:
            inner = httpx.HTTPTransport(trust_env=False)  # as the clients it serves: nothing from the environment
            cut_sockets(inner)
        self._inner = inner

    def handle_request(self, request):
        left = remaining()
        if left is None:
            return self._inner.handle_request(request)
        check()
        timeout = dict(request.extensions.get("timeout") or {})
        for key in ("connect", "read", "write", "pool"):
            given = timeout.get(key)
            timeout[key] = min(left, _MAX_WAIT) if given is None else min(given, left, _MAX_WAIT)
        request.extensions["timeout"] = timeout
        response = self._inner.handle_request(request)
        # The openai client sleeps for as long as these say before it tries again, up to two minutes; without them
        # its own pause is short.
        headers = [(k, v) for k, v in response.headers.raw if k.lower() not in (b"retry-after", b"retry-after-ms")]
        return httpx.Response(
            response.status_code,
            headers=headers,
            stream=_DeadlineStream(response.stream),
            extensions=response.extensions,
        )

    def close(self):
        self._inner.close()
