"""The deadline of the eval attempt in progress: every wait inside an attempt is cut at it."""

import contextlib
import time

import httpcore
import httpx


class AttemptTimeout(Exception):
    """The eval attempt ran past its deadline."""


# Every function reads the clock through _clock() at call time, so tests can replace it.
_clock = time.monotonic
_at: float | None = None

# The longest wait a socket or request timeout may hold: on Windows socket.settimeout raises
# OverflowError above about 2,147,483 s, and a pool wait (threading) above 4,294,967 s, so a
# far-off deadline, or a larger timeout given while a deadline is set, is cut to this.
_MAX_WAIT = 1_000_000.0


@contextlib.contextmanager
def until(at: float | None):
    """Set the deadline (a `_clock()` time, or None for none) for the block; the previous one comes back after it."""
    global _at
    saved = _at
    _at = at
    try:
        yield
    finally:
        _at = saved


def remaining() -> float | None:
    """Time left until the deadline, or None when no deadline is set."""
    if _at is None:
        return None
    return _at - _clock()


def expired() -> bool:
    """True when a deadline is set and its time has arrived."""
    return _at is not None and _clock() >= _at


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


class _DeadlineBackend:
    """An httpcore network backend whose every connect and socket call gets at most the time left."""

    def __init__(self, inner):
        self._inner = inner

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        return _DeadlineStreamOfSocket(
            _cut(lambda t: self._inner.connect_tcp(host, port, timeout=t, local_address=local_address,
                                                   socket_options=socket_options), timeout))

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        return _DeadlineStreamOfSocket(
            _cut(lambda t: self._inner.connect_unix_socket(path, timeout=t, socket_options=socket_options), timeout))

    def sleep(self, seconds):
        self._inner.sleep(seconds)


def cut_sockets(transport: httpx.HTTPTransport) -> None:
    """Cut every later socket call of `transport` at the deadline, not only the request's timeouts (httpcore reads
    the "read" timeout once per body). The pool's backend is private: if it is missing, this raises AttributeError
    rather than let requests run with no limit."""
    pool = transport._pool
    pool._network_backend = _DeadlineBackend(pool._network_backend)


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
