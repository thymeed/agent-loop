"""Local dashboard for runs and evals: read-only, plus one narrow write.

    python -m agent_loop.dashboard          # prints the URL to open

It reads files under runs/. The only thing it can write is an owner reply (POST
/api/owner_reply) to a run that is paused and waiting: one small JSON file inside that run's own
folder. It listens on 127.0.0.1 and nothing else, requires a random per-launch token (kept in a
cookie after the first visit), checks the Host header against DNS rebinding, accepts the write
only with an exact Origin, the per-launch CSRF header and a matching pause nonce, answers every
other request with GET only, sends no CORS headers, and serves a page whose CSP blocks inline
scripts. Everything a model wrote is data in JSON and shown as text, never as HTML.
"""
import argparse
import errno
import hmac
import io
import json
import os
import re
import secrets
import socket
import socketserver
import sys
import threading
import time
import webbrowser
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import evals, mailbox, runs

WEB_DIR = Path(__file__).resolve().parent / "web"
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/logic.js": ("logic.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "img-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
COOKIE = "dash"
PAGE_EVENTS = 200            # events per /api/trace response
MAX_POST_BYTES = 4096        # the one write path takes a tiny JSON body
POST_INTERVAL = 1.0          # seconds between writes the server will even consider
STALE_AFTER = 15 * 60        # a run with no end and no activity this long is "stopped"
MAX_PATCH_BYTES = 500_000

# each part is at most 255 characters, the longest file name the usual filesystems hold
_RUN_ID = re.compile(r"[A-Za-z0-9._-]{1,255}(?:/[A-Za-z0-9._-]{1,255}){0,3}")
_EVAL_FILE = re.compile(r"[A-Za-z0-9._-]+\.json")


def trace_path(root: Path, ident: str) -> Path | None:
    """runs/<id>/trace.jsonl for a plain id, or None. The id never leaves `root`."""
    if not _RUN_ID.fullmatch(ident or "") or ".." in ident:
        return None
    try:
        path = (root / ident / "trace.jsonl").resolve()
        if root.resolve() not in path.parents or not path.is_file():
            return None
    except OSError:  # e.g. a shorter name limit than ours: there is no such run
        return None
    return path


def read_events(path: Path) -> list[dict]:
    """Complete, valid lines only: a line still being written is skipped until it is whole."""
    data = path.read_bytes()
    complete = data[: data.rfind(b"\n") + 1]
    events = []
    for raw in complete.split(b"\n"):
        if not raw.strip():
            continue
        try:
            events.append(json.loads(raw))
        except ValueError:
            continue
    return events


def summarize_run(ident: str, path: Path) -> dict:
    events = read_events(path)
    start = next((e for e in events if e["event"] == "run_start"), {})
    end = next((e for e in reversed(events) if e["event"] == "run_end"), None)
    failed = next((e for e in reversed(events) if e["event"] == "run_error"), None)
    last = events[-1] if events else {}
    open_calls = 0
    for e in events:
        open_calls += {"llm_start": 1, "llm_end": -1, "llm_error": -1}.get(e["event"], 0)
    age = time.time() - path.stat().st_mtime
    if end:
        status = "finished"
    elif failed:
        status = "error"
    elif last.get("event") == "pause":
        status = "paused" if age < STALE_AFTER else "stopped"
    else:
        status = "running" if age < STALE_AFTER else "stopped"
    return {
        "id": ident, "status": status, "result": end.get("result") if end else None,
        "kind": start.get("kind"), "task": (start.get("task") or "")[:200],
        "models": start.get("models"), "started": events[0]["ts"] if events else None,
        "updated": path.stat().st_mtime, "events": len(events),
        "calls": sum(1 for e in events if e["event"] == "llm_end"),
        "thinking": open_calls > 0 and status == "running",
    }


class _Cache:
    """Summaries keyed by (mtime, size) so unchanged runs are not re-parsed on every poll."""

    def __init__(self):
        self._items: dict[Path, tuple[tuple[int, int], dict]] = {}

    def get(self, ident: str, path: Path) -> dict:
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        hit = self._items.get(path)
        if hit and hit[0] == key and hit[1]["status"] in ("finished", "error"):
            return hit[1]
        value = summarize_run(ident, path)
        self._items[path] = (key, value)
        return value


def list_runs(root: Path, cache: _Cache) -> list[dict]:
    found = sorted([*root.glob("*/trace.jsonl"), *root.glob("evals/*/*/trace.jsonl")],
                   key=lambda p: p.stat().st_mtime, reverse=True)[:200]
    return [cache.get(p.parent.relative_to(root).as_posix(), p) for p in found]


def list_eval_reports(root: Path) -> list[dict]:
    out = []
    for path in sorted((root / "evals").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        results = report.get("results", [])
        overall = evals.summarize(results)[-1] if results else {}
        out.append({"name": path.name, "label": report.get("label"), "started": report.get("started"),
                    "finished": report.get("finished"), "attempts": report.get("attempts"),
                    "done": len(results), "passes": overall.get("passes", 0), "n": overall.get("n", 0),
                    "rate": overall.get("rate", 0.0), "mean_tokens": overall.get("mean_tokens"),
                    "mean_seconds": overall.get("mean_seconds")})
    return out


def _drain(read1, set_timeout, clock, total_timeout: float, limit: int) -> None:
    """Discard what a client still sends: at most `limit` bytes, within `total_timeout` seconds in all. Each read
    waits only for the time left, so a client that trickles bytes cannot hold the thread past that. Stops at EOF,
    at the byte limit, at the deadline or when a read fails."""
    end, left = clock() + total_timeout, limit
    try:
        while left > 0:
            remaining = end - clock()
            if remaining <= 0:
                break
            set_timeout(remaining)
            chunk = read1(min(left, 4096))
            if not chunk:
                break
            left -= len(chunk)
    except OSError:  # the client left, or stalled until the time ran out
        pass


class _DeadlineReader(io.RawIOBase):
    """Reads a request from `sock` within `total` seconds in all, counted from now. Each read waits only for the time
    left, so a client that trickles bytes cannot hold the thread past that. After each read the socket's timeout is
    `total` again, so the answer is written with the full figure and not with what is left."""

    def __init__(self, sock, total: float, clock):
        self.sock, self.total, self.clock = sock, total, clock
        self.end = clock() + total

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        remaining = self.end - self.clock()
        if remaining <= 0:
            raise TimeoutError("the request did not arrive in time")
        self.sock.settimeout(remaining)
        try:
            return self.sock.recv_into(buffer)
        finally:
            self.sock.settimeout(self.total)


def _content_length(raw: str) -> int | None:
    """A Content-Length that is only ASCII digits (spaces and tabs around it are allowed by HTTP);
    int() alone also takes '+10', '1_0' and non-ASCII digits."""
    raw = raw.strip(" \t")
    return int(raw) if raw.isascii() and raw.isdigit() else None


def fence_for(text: str) -> str:
    """A backtick fence longer than any backtick run in `text`, so the text cannot close it early."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _block(text, lang: str = "") -> str:
    text = str(text)
    fence = fence_for(text)
    return f"{fence}{lang}\n{text}\n{fence}\n"


def export_filename(ident: str) -> str:
    name = re.sub(r"\.{2,}", ".", re.sub(r"[^A-Za-z0-9._-]+", "_", ident))
    return (name[:80].strip("._") or "run") + ".md"


def render_report(ident: str, events: list[dict], patch: str | None) -> str:
    """A run as Markdown. Everything a model wrote sits inside a code fence the text cannot
    close, so the file is safe to open in any viewer and carries no active content."""
    lines = [f"# Run {export_filename(ident)[:-3]}", ""]
    start = next((e for e in events if e.get("event") == "run_start"), {})
    end = next((e for e in reversed(events) if e.get("event") == "run_end"), None)
    lines += [f"- kind: {start.get('kind', '?')}", f"- result: {end.get('result') if end else 'not finished'}"]
    if end:
        lines += [f"- rejections: {end.get('rejections')}", f"- pauses: {end.get('pauses')}"]
    lines += ["", "## Task", "", _block(start.get("task", "")), "## Models", "",
              _block(json.dumps(start.get("models", {}), indent=2), "json"), "## Timeline", ""]
    for number, e in enumerate((e for e in events if e.get("event") in
                                {"llm_start", "llm_end", "llm_error", "node", "pause", "owner_call", "run_error"}), 1):
        kind = e["event"]
        if kind == "llm_start":
            lines += [f"### {number}. {e.get('role')} asked ({e.get('model')})", "", _block(e.get("prompt", ""))]
        elif kind == "llm_end":
            tokens = (e.get("tokens") or {}).get("total_tokens", 0)
            lines += [f"### {number}. {e.get('role')} replied ({e.get('seconds')}s, {tokens} tokens)", "", _block(e.get("reply", ""))]
        elif kind == "llm_error":
            lines += [f"### {number}. {e.get('role')} failed", "", _block(e.get("error", ""))]
        elif kind == "node":
            lines += [f"### {number}. node {e.get('node')} ({e.get('seconds')}s)", "",
                      _block(json.dumps(e.get("update", {}), indent=2, ensure_ascii=False), "json")]
        elif kind == "pause":
            lines += [f"### {number}. paused for the owner", "",
                      _block(json.dumps(e.get("info", {}), indent=2, ensure_ascii=False), "json")]
        elif kind == "owner_call":
            source = e.get("source", "terminal")
            who = "automatic reply" if source == "flag" else "owner replied"
            lines += [f"### {number}. {who} ({source})", "", _block(e.get("text", ""))]
        else:
            lines += [f"### {number}. run crashed", "", _block(e.get("error", ""))]
    if patch:
        lines += ["## Patch", "", _block(patch, "diff")]
    return "\n".join(lines)


def load_eval_report(root: Path, name: str) -> dict | None:
    if not _EVAL_FILE.fullmatch(name or "") or name not in {r["name"] for r in list_eval_reports(root)}:
        return None
    return json.loads((root / "evals" / name).read_text(encoding="utf-8"))


class Dashboard(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows SO_REUSEADDR lets another local program bind the same port

    def __init__(self, root: Path, port: int = 0, token: str | None = None):
        self.root = Path(root)
        self.token = token or secrets.token_urlsafe(24)
        self.cache = _Cache()
        self.csrf = secrets.token_urlsafe(24)  # echoed by the page on writes; a cross-site page cannot read it
        self._post_lock = threading.Lock()
        self._last_post = 0.0
        super().__init__(("127.0.0.1", port), _Handler)  # loopback only; there is no option to change it

    def allow_post(self) -> bool:
        """At most one write attempt per POST_INTERVAL, however many clients ask."""
        with self._post_lock:
            now = time.monotonic()
            if now - self._last_post < POST_INTERVAL:
                return False
            self._last_post = now
            return True

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        # not HTTPServer's server_bind, which looks up a name (getfqdn): making one took 35 s on a macOS machine
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    @property
    def port(self) -> int:
        return self.server_address[1]


class _Handler(BaseHTTPRequestHandler):
    server: Dashboard
    server_version = "agent-loop-dashboard"
    sys_version = ""
    # Seconds to receive a whole request, from the connection to the last body byte (all of it is read before anyone is
    # logged in), and the longest that one write of the answer may take.
    timeout = 10
    clock = staticmethod(time.monotonic)

    def setup(self):
        super().setup()
        # One request per connection (HTTP/1.0, no keep-alive), so one deadline for the connection covers it.
        self.rfile.close()
        self.reader = _DeadlineReader(self.connection, self.timeout, self.clock)
        self.rfile = io.BufferedReader(self.reader)

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except OSError as exc:
            # The client left, mid-request or mid-answer; anything else is ours and gets reported. EPROTOTYPE is from
            # macOS's behavior, not seen here: writing to a socket that is being torn down can fail with it.
            if not isinstance(exc, ConnectionError) and exc.errno != errno.EPROTOTYPE:
                raise
            self.close_connection = True

    def log_message(self, *args):  # request lines can carry the login token; log nothing
        pass

    # --- plumbing ---------------------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _deny(self, status: int, message: str = "forbidden") -> None:
        self._send(status, message.encode("ascii"), "text/plain; charset=utf-8")

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") in (f"127.0.0.1:{self.server.port}", f"localhost:{self.server.port}")

    def _same(self, given: str) -> bool:
        return hmac.compare_digest(given.encode("utf-8"), self.server.token.encode("utf-8"))

    def _authed(self) -> bool:
        jar = cookies.SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie", ""))
        except cookies.CookieError:
            return False
        return COOKIE in jar and self._same(jar[COOKIE].value)

    # --- routing ----------------------------------------------------------------------
    def do_GET(self):
        if not self._host_ok():
            return self._deny(403)
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if not self._authed():
            if url.path == "/" and self._same(query.get("t", [""])[0]):
                return self._send(302, b"", "text/plain", {
                    "Location": "/", "Set-Cookie": f"{COOKIE}={self.server.token}; HttpOnly; SameSite=Strict; Path=/"})
            return self._deny(403, "open the address printed in the terminal where the dashboard started")
        try:
            self._route(url.path, query)
        except Exception:  # never echo paths or internals to the client
            self._json({"error": "internal error"}, 500)

    def _method_not_allowed(self):
        self._send(405, b"method not allowed", "text/plain; charset=utf-8", {"Allow": "GET"})

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = _method_not_allowed

    def _origin_ok(self) -> bool:
        port = self.server.port
        return self.headers.get("Origin", "") in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")

    def do_POST(self):
        """The only write: leave an owner reply for a run that is waiting at a pause.

        Everything must hold before anything is written: login cookie, Host, exact Origin,
        the per-launch CSRF header, a JSON body of limited size, a run that is paused right now
        with this nonce, and an acceptable reply text. The server then writes one small file
        inside that run's own folder and nothing else."""
        # Read a small body before any early answer: a server that replies and closes with the
        # body still unread resets the connection, and the client loses the answer. A body over
        # the limit is never read (it gets 413 below), so a bogus length cannot make us buffer it.
        # Ambiguity: two different Content-Length values let a client and an intermediary frame the
        # body differently (request smuggling), so the body's end is unknown and the connection
        # cannot be reused. The same value repeated is allowed by HTTP and is read as usual.
        # The 400 goes out first, then we half-close and discard what the client still sends (at most
        # MAX_POST_BYTES, until EOF or `timeout` more seconds in all): closing with that body unread would reset
        # the connection and the client would lose the 400. This is a best effort: a body well over
        # MAX_POST_BYTES, or one that arrives later than the time allows, can still reset the connection
        # and cost the client the 400.
        values = {value.strip(" \t") for value in (self.headers.get_all("Content-Length") or [])}
        if len(values) > 1:
            self.close_connection = True
            self._deny(400, "conflicting Content-Length headers")
            try:
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                # from the socket itself: the drain has its own time, not what is left of the request's
                _drain(self.connection.recv, self.connection.settimeout, time.monotonic, self.timeout, MAX_POST_BYTES)
            except OSError:  # the client left
                pass
            return
        length = _content_length(self.headers.get("Content-Length", ""))
        try:
            body = self.rfile.read(length) if length is not None and 0 < length <= MAX_POST_BYTES else b""
        except OSError:  # the client left, or did not send what it promised before the request's deadline
            self.close_connection = True
            return
        if urlsplit(self.path).path != "/api/owner_reply":
            return self._method_not_allowed()
        if not self._host_ok() or not self._authed() or not self._origin_ok():
            return self._deny(403)
        if not hmac.compare_digest(self.headers.get("X-CSRF", "").encode("utf-8"), self.server.csrf.encode("utf-8")):
            return self._deny(403)
        if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
            return self._json({"error": "send JSON"}, 415)
        if length is None:
            return self._json({"error": "length required"}, 411)
        if not 0 < length <= MAX_POST_BYTES:
            return self._json({"error": "bad size"}, 413)
        if not self.server.allow_post():
            return self._json({"error": "slow down"}, 429)
        try:
            data = json.loads(body)
        except ValueError:
            return self._json({"error": "bad request"}, 400)
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) for k in ("id", "nonce", "text")):
            return self._json({"error": "bad request"}, 400)
        found = trace_path(self.server.root, data["id"])
        if found is None:
            return self._json({"error": "not found"}, 404)
        events = read_events(found)
        pauses = [i for i, e in enumerate(events) if e.get("event") == "pause"]
        waiting = bool(pauses) and events[pauses[-1]].get("nonce") == data["nonce"] and not any(
            e.get("event") in ("owner_call", "run_end", "run_error") for e in events[pauses[-1] + 1:])
        if not waiting:
            return self._json({"error": "that run is not waiting for this answer"}, 409)
        try:
            mailbox.write_reply(found.parent, data["nonce"], data["text"])
        except ValueError:
            return self._json({"error": "not an acceptable reply"}, 400)
        except FileExistsError:
            return self._json({"error": "an answer is already waiting"}, 409)
        except OSError:
            return self._json({"error": "could not save the reply"}, 500)
        self._json({"ok": True})

    def _route(self, path: str, query: dict) -> None:
        def arg(name: str) -> str:
            return query.get(name, [""])[0]

        root = self.server.root
        if path in STATIC:
            name, ctype = STATIC[path]
            return self._send(200, (WEB_DIR / name).read_bytes(), ctype)
        if path == "/api/runs":
            return self._json({"runs": list_runs(root, self.server.cache), "now": time.time()})
        if path == "/api/trace":
            found = trace_path(root, arg("id"))
            after = arg("after") or "0"
            if not after.isdigit():
                return self._json({"error": "bad request"}, 400)
            if found is None:
                return self._json({"error": "not found"}, 404)
            events = read_events(found)
            try:
                start = int(after)
            except ValueError:
                return self._json({"error": "bad request"}, 400)
            return self._json({"events": events[start:start + PAGE_EVENTS], "next": min(start + PAGE_EVENTS, len(events)),
                               "total": len(events)})
        if path == "/api/patch":
            found = trace_path(root, arg("id"))
            patch = found.parent / "changes.patch" if found else None
            text = None
            if patch and patch.is_file() and patch.stat().st_size <= MAX_PATCH_BYTES:
                text = patch.read_bytes().decode("utf-8", errors="replace")
            return self._json({"patch": text})
        if path == "/api/session":
            return self._json({"csrf": self.server.csrf})
        if path == "/api/export":
            found = trace_path(root, arg("id"))
            if found is None:
                return self._json({"error": "not found"}, 404)
            patch_file = found.parent / "changes.patch"
            patch = patch_file.read_bytes().decode("utf-8", errors="replace") if (
                patch_file.is_file() and patch_file.stat().st_size <= MAX_PATCH_BYTES) else None
            report = render_report(arg("id"), read_events(found), patch)
            return self._send(200, report.encode("utf-8"), "text/markdown; charset=utf-8", {
                "Content-Disposition": f'attachment; filename="{export_filename(arg("id"))}"'})
        if path == "/api/evals":
            return self._json({"reports": list_eval_reports(root)})
        if path == "/api/eval":
            report = load_eval_report(root, arg("name"))
            if report is None:
                return self._json({"error": "not found"}, 404)
            return self._json({"report": report, "summary": evals.summarize(report.get("results", []))})
        if path == "/api/compare":
            a, b = load_eval_report(root, arg("a")), load_eval_report(root, arg("b"))
            if a is None or b is None:
                return self._json({"error": "not found"}, 404)
            return self._json({"text": evals.compare(a, b)})
        self._json({"error": "not found"}, 404)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (0 picks a free one)")
    ap.add_argument("--runs", default=str(runs.RUNS_DIR), help="folder to read (default: runs)")
    ap.add_argument("--open", action="store_true", help="open the page in your browser")
    args = ap.parse_args()
    try:
        server = Dashboard(Path(args.runs), args.port)
    except OSError as exc:
        raise SystemExit(f"could not listen on 127.0.0.1:{args.port} ({exc}); try --port 0")
    url = f"http://127.0.0.1:{server.port}/?t={server.token}"
    print(f"dashboard (this machine only; can answer paused runs): {url}\nCtrl+C to stop", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
