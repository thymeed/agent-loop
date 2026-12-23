"""The deadline of the eval attempt in progress: every wait inside an attempt is cut at it."""

import contextlib
import functools
import ipaddress
import socket
import ssl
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
    is not the time left. A network error from a call given the time left is AttemptTimeout too once the deadline
    has passed: the time is spent, whatever the socket reported."""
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
    except httpcore.NetworkError as exc:
        if not expired():
            raise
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


def _resolve(host, port, wait) -> "list[str] | None":
    """The addresses of `host` in order, each once, looked up in a background thread; None when the lookup
    is still running after `wait` seconds."""
    box = {}

    def run():
        try:
            box["result"] = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except Exception as exc:
            box["exc"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(wait)
    if thread.is_alive():
        return None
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


@contextlib.contextmanager
def _spent_as_timeout():
    """A TLS socket with a timeout raises SSLWantReadError or SSLWantWriteError only when its time is spent. They
    are OSErrors, so httpcore would report a network error, and it swallows a WriteError and reads the reply."""
    try:
        yield
    except (ssl.SSLWantReadError, ssl.SSLWantWriteError) as exc:
        raise socket.timeout("timed out") from exc


class _TimedSocket:
    """A socket whose settimeout(t) holds for all the recv and send calls after it together, not for each.
    Its send and sendall both send everything. Everything else goes to the real socket."""

    def __init__(self, sock):
        self._sock = sock
        self._end = None

    def settimeout(self, timeout):
        self._end = None if timeout is None else _clock() + timeout

    def _arm(self):
        """Give the real socket the time left; socket.timeout when there is none, without calling it."""
        left = None if self._end is None else self._end - _clock()
        if left is not None and left <= 0:
            raise socket.timeout("timed out")
        self._sock.settimeout(None if left is None else min(left, _MAX_WAIT))

    def recv(self, max_bytes):
        self._arm()
        with _spent_as_timeout():
            return self._sock.recv(max_bytes)

    def sendall(self, data):
        # one send at a time, each given the time left; httpcore also sends nothing, after a call that has its result
        view = memoryview(data)
        while view:
            self._arm()
            with _spent_as_timeout():
                view = view[self._sock.send(view):]

    def send(self, data):
        self.sendall(data)
        return len(data)

    def __getattr__(self, name):
        return getattr(self._sock, name)


class _WholeStepStream:
    """A network stream whose timeout covers a step as a whole where httpcore gives it to each socket call of a loop:
    every write, and the handshake, reads and writes of TLS on top of TLS (https through an https proxy). Every
    step also ends in a timeout, not a network error, when ssl gives up with no time left, plain reads and the
    first handshake included."""

    def __init__(self, inner, plain, tls_in_tls):
        self._inner = inner
        self._plain = plain  # httpcore's SyncStream
        self._tls_in_tls = tls_in_tls

    def read(self, max_bytes, timeout=None):
        sock = self._inner.get_extra_info("socket")
        if sock is None:
            return self._inner.read(max_bytes, timeout=timeout)
        return self._plain(_TimedSocket(sock)).read(max_bytes, timeout=timeout)  # ssl giving up is a ReadTimeout

    def write(self, buffer, timeout=None):
        sock = self._inner.get_extra_info("socket")
        if sock is None:
            return self._inner.write(buffer, timeout=timeout)
        return self._plain(_TimedSocket(sock)).write(buffer, timeout=timeout)  # httpcore's error mapping

    def close(self):
        self._inner.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        sock = self._inner.get_extra_info("socket")
        if not isinstance(sock, ssl.SSLSocket):
            try:
                stream = self._inner.start_tls(ssl_context, server_hostname, timeout=timeout)
            except httpcore.ConnectError as exc:  # no socket of ours in this handshake: undo httpcore's mapping
                if not isinstance(exc.__cause__, (ssl.SSLWantReadError, ssl.SSLWantWriteError)):
                    raise
                raise httpcore.ConnectTimeout("timed out") from exc
            return _WholeStepStream(stream, self._plain, self._tls_in_tls)
        try:  # as httpcore's SyncStream.start_tls, with the socket wrapped
            return self._tls_in_tls(_TimedSocket(sock), ssl_context, server_hostname, timeout)
        except socket.timeout as exc:
            self.close()
            raise httpcore.ConnectTimeout(exc) from exc
        except OSError as exc:
            self.close()
            raise httpcore.ConnectError(exc) from exc
        except BaseException:
            self.close()
            raise

    def get_extra_info(self, info):
        return self._inner.get_extra_info(info)


class _WholeStepBackend:
    """The innermost wrapper of an httpcore backend: its streams are _WholeStepStreams."""

    def __init__(self, inner):
        from httpcore._backends.sync import SyncStream, TLSinTLSStream  # private: ImportError rather than no limit
        self._inner = inner
        self._plain, self._tls_in_tls = SyncStream, TLSinTLSStream

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        return _WholeStepStream(self._inner.connect_tcp(host, port, timeout=timeout, local_address=local_address,
                                                        socket_options=socket_options), self._plain, self._tls_in_tls)

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        return _WholeStepStream(
            self._inner.connect_unix_socket(path, timeout=timeout, socket_options=socket_options),
            self._plain, self._tls_in_tls)

    def sleep(self, seconds):
        self._inner.sleep(seconds)


def cut_sockets(transport: httpx.HTTPTransport) -> None:
    """Cut every later socket call of `transport` at the deadline, not only the request's timeouts (httpcore reads
    the "read" timeout once per body). The pool's backend is private: if it is missing, this raises
    AttributeError rather than let requests run with no limit."""
    pool = transport._pool
    pool._network_backend = _DeadlineBackend(_WholeStepBackend(pool._network_backend))


@functools.cache
def _ssl_context() -> ssl.SSLContext:
    """The one TLS context of this module's transports, built at first use: loading the certificates takes about
    0.16 s on a CI runner. It takes no certificates from the environment. httpcore sets the same ALPN list on it
    at every TLS connect."""
    return httpx.create_ssl_context(trust_env=False)


class DeadlineTransport(httpx.BaseTransport):
    """An httpx transport that cuts a request at the attempt's deadline: it refuses to send once the
    deadline has passed, lowers the request's timeouts to the time left, and stops a streamed reply
    between chunks (closing the connection, which makes the model server stop generating)."""

    def __init__(self, inner: httpx.BaseTransport | None = None):
        if inner is None:
            # as the clients it serves: no certificates or proxy from the environment
            inner = httpx.HTTPTransport(verify=_ssl_context(), trust_env=False)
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


class _Limit:
    """One end time for everything a short request does, on `_clock()`."""

    def __init__(self):
        self._end = float("inf")

    def start(self, seconds: float | None) -> None:
        self._end = float("inf") if seconds is None else _clock() + seconds

    def left(self) -> float:
        return self._end - _clock()

    def cut(self, timeout: float | None, error) -> float:
        """`timeout`, cut to the time left and to _MAX_WAIT; raises `error` when that leaves nothing, so that no
        socket is given a timeout of 0, which would make it non-blocking."""
        left = self.left()
        wait = min(left if timeout is None else min(timeout, left), _MAX_WAIT)
        if wait <= 0:
            raise error("the request ran past its total time limit")
        return wait


class _LimitStream:
    """A network stream whose every read, write and TLS start gets at most what is left of the limit."""

    def __init__(self, inner, limit: _Limit):
        self._inner = inner
        self._limit = limit

    def read(self, max_bytes, timeout=None):
        return self._inner.read(max_bytes, timeout=self._limit.cut(timeout, httpcore.ReadTimeout))

    def write(self, buffer, timeout=None):
        return self._inner.write(buffer, timeout=self._limit.cut(timeout, httpcore.WriteTimeout))

    def close(self):
        self._inner.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        wait = self._limit.cut(timeout, httpcore.ConnectTimeout)
        return _LimitStream(self._inner.start_tls(ssl_context, server_hostname, timeout=wait), self._limit)

    def get_extra_info(self, info):
        return self._inner.get_extra_info(info)


class _LimitBackend:
    """An httpcore network backend whose name lookup, connects and socket calls together end within the limit."""

    def __init__(self, inner, limit: _Limit, look_up=_resolve):
        self._inner = inner
        self._limit = limit
        self._look_up = look_up  # as _resolve: (host, port, wait) -> addresses, or None when still running

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        def connect(address, sharing=1):
            """Connect to `address`, which shares the time left equally with the `sharing - 1` not yet tried."""
            share = self._limit.left() / sharing
            wait = self._limit.cut(share if timeout is None else min(timeout, share), httpcore.ConnectTimeout)
            stream = self._inner.connect_tcp(address, port, timeout=wait, local_address=local_address,
                                             socket_options=socket_options)
            return _LimitStream(stream, self._limit)

        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            return connect(host)
        # A name: socket.create_connection would give each of its addresses the whole timeout.
        addresses = self._look_up(host, port, self._limit.cut(timeout, httpcore.ConnectTimeout))
        if addresses is None:
            raise httpcore.ConnectTimeout("the name lookup ran past the request's time limit")
        last = httpcore.ConnectError(f"no address found for {host}")
        for tried, address in enumerate(addresses):
            try:
                return connect(address, len(addresses) - tried)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last = exc
        raise last

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        wait = self._limit.cut(timeout, httpcore.ConnectTimeout)
        return _LimitStream(self._inner.connect_unix_socket(path, timeout=wait, socket_options=socket_options),
                            self._limit)

    def sleep(self, seconds):
        self._inner.sleep(seconds)


def look_up_within_the_attempt(host, port, wait) -> "list[str] | None":
    """_resolve that also stops at the attempt's deadline, raising AttemptTimeout when that is what ended it."""
    left = remaining()
    if left is None:
        return _resolve(host, port, wait)
    check()
    addresses = _resolve(host, port, min(wait, left))
    if addresses is None and left <= wait:
        raise AttemptTimeout("the attempt ran past its deadline during the name lookup")
    return addresses


def limit_sockets(transport: httpx.HTTPTransport, limit: _Limit, look_up=_resolve) -> None:
    """Put every later name lookup and socket call of `transport` under `limit`, around any wrapper already there.
    The pool's backend is private: if it is missing, this raises AttributeError."""
    pool = transport._pool
    pool._network_backend = _LimitBackend(pool._network_backend, limit, look_up)


class LimitTransport(httpx.HTTPTransport):
    """An httpx transport for short local requests: a request's timeout holds for all of it, from the name lookup
    to the last read of the body, not for each step. One request at a time. It does not read the attempt's
    deadline: the caller passes a timeout already cut to it. No certificates or proxy are taken from the environment."""

    def __init__(self):
        super().__init__(verify=_ssl_context(), trust_env=False)
        self._limit = _Limit()
        # not in limit_sockets: a transport that went through cut_sockets has this wrapper already
        self._pool._network_backend = _WholeStepBackend(self._pool._network_backend)
        limit_sockets(self, self._limit)

    def handle_request(self, request):
        self._limit.start(request.extensions.get("timeout", {}).get("read"))
        return super().handle_request(request)
