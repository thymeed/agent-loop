"""Offline checks: owner stop/accept, guidance retries, lap counting, tokens.

Run with pytest (`python -m pytest _smoke_test.py -q`) or directly
(`python _smoke_test.py`).
"""
import atexit
import contextlib
import ctypes
import errno
import http.server
import io
import itertools
import os
import pathlib
import shutil
import socketserver
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

# Keep every scratch file inside this project (gitignored) and delete it on exit. Left to
# the default, the suite scatters hundreds of folders through the system temp directory.
_REPO = pathlib.Path(__file__).resolve().parent
_SCRATCH = _REPO / ".scratch" / f"tests-{os.getpid()}"


def _force_remove(path):
    def writable(func, p, _exc):  # a read-only file would otherwise block the cleanup on Windows
        os.chmod(p, 0o700)
        func(p)

    # On POSIX a folder must be readable and writable before its entries can go, so open up every real folder first,
    # never through a link. A loop, not recursion: a test may leave a very deep tree.
    todo = [path] if os.name != "nt" and not os.path.islink(path) else []
    while todo:
        folder = todo.pop()
        try:
            os.chmod(folder, 0o700)
            with os.scandir(folder) as entries:
                todo += [e.path for e in entries if e.is_dir(follow_symlinks=False)]
        except OSError:  # gone already, or not ours: rmtree reports what it cannot delete
            pass
    shutil.rmtree(path, onexc=writable)


for _old in (_REPO / ".scratch").glob("tests-*"):  # leftovers of a crashed run, never a live one
    if _old != _SCRATCH and time.time() - _old.stat().st_mtime > 3600:
        _force_remove(_old)
_SCRATCH.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_SCRATCH)
atexit.register(lambda: _SCRATCH.exists() and _force_remove(_SCRATCH))

# No test may read the developer's config.local.yaml: its escalation_server would start a real model server
# when a test reaches the escalation. Set before agent_loop is imported, so every way of running the suite
# (pytest, run_tests.py, CI, `python _smoke_test.py`) and every subprocess a test starts inherits it.
_NO_LOCAL = {"AGENT_LOOP_NO_LOCAL_CONFIG": "1"}  # an explicit env bypasses os.environ, so a test that loads the shipped config with one adds this too
os.environ.update(_NO_LOCAL)

# No test may reach this machine's real Ollama: an escalation would unload the models its owner is using.
# 0.0.0.0 is not in LOOPBACK_HOSTS, so the unload and the GPU check return without connecting, and a client that
# connects anyway stays on this machine, at a port Ollama does not use, and is turned away at once.
os.environ["OLLAMA_HOST"] = "http://0.0.0.0:9"

from langgraph.types import Command

from agent_loop import checks, cli, graph as graph_mod, nodes as agent_nodes, evals, paired, research, sandbox, workspace
from agent_loop.tasks import Task, load_task
from agent_loop import server as agent_server

NL = chr(10)
checks.SANDBOX = "local"  # offline suite never needs Docker
# The shared escalation server never asks a real address: an escalation to the default openai: spec would otherwise
# reach whatever serves this machine's port 8080. A test that needs the real ask patches it back.


def _lists(up, *models):
    """What the server's ask returns: the models listed when it is up, None when it is not."""
    return agent_server.Listing(list(models)) if up else None


_DEFAULT_MODEL = agent_nodes.CONFIG["models"]["escalation"].partition(":")[2].rpartition("@")[0]
agent_server.SERVER._answers = lambda url: _lists(True, "big", _DEFAULT_MODEL)
# Test-only hang guard, in seconds. It replaces the product's time limits and the suite's own
# waits, so a slow machine does not fail a test; it only stops something that is truly stuck.
# So in this suite checks.TEST_TIMEOUT (shipped: 15) and CONFIG["project_test_timeout"] (shipped:
# 120) are overridden: a test must not read them expecting the shipped values.
HANG_GUARD = 300
checks.TEST_TIMEOUT = HANG_GUARD
checks.CONFIG["project_test_timeout"] = HANG_GUARD

GOOD = """```python
def is_palindrome(s):
    cleaned = "".join(c.lower() for c in s if c.isalnum())
    return cleaned == cleaned[::-1]
```"""

BROKEN = """```python
def is_palindrome(s):
    return True
```"""


class _NoNameLookup:
    """Bind without HTTPServer's getfqdn() name lookup: making the first HTTPServer took 35 s on a macOS machine."""
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class _HTTPServer(_NoNameLookup, http.server.HTTPServer):
    pass


class _ThreadingHTTPServer(_NoNameLookup, http.server.ThreadingHTTPServer):
    pass


class FakeLLM:
    """Says the same thing every call; reports fixed token usage."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def invoke(self, _msg):
        self.calls += 1
        return SimpleNamespace(
            content=self.reply,
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )


def install(*, code=GOOD, review="APPROVED: fine", escalation=None):
    """Point the graph at fake models; returns the (worker, reviewer) fakes.

    Escalation is off unless `escalation` code is given; its fake is MODELS["escalation"].
    """
    agent_nodes.MODELS["lead"] = FakeLLM("1. Do it")
    agent_nodes.MODELS["worker"] = FakeLLM(code)
    agent_nodes.MODELS["reviewer"] = FakeLLM(review)
    if escalation is None:
        agent_nodes.MODELS.pop("escalation", None)
    else:
        agent_nodes.MODELS["escalation"] = FakeLLM(escalation)
    return agent_nodes.MODELS["worker"], agent_nodes.MODELS["reviewer"]


def drive(thread, *, resume=None, stop_after_pauses=None, tests=None):
    """Run the graph, resuming with `resume` each time it pauses."""
    cfg = {"configurable": {"thread_id": thread}}
    inputs = {
        "task": "is_palindrome",
        "rejections": 0,
        "tests": checks.IMPOSSIBLE_TESTS if tests is None else tests,
    }
    nodes = []
    while True:
        for step in graph_mod.graph.stream(inputs, cfg):
            for node in step:
                nodes.append(node)
        state = graph_mod.graph.get_state(cfg)
        if not state.next:
            return nodes, state
        if stop_after_pauses is not None and nodes.count("__interrupt__") >= stop_after_pauses:
            return nodes, state
        inputs = Command(resume=resume)


def test_extract_code_and_run_tests():
    code = checks.extract_code(GOOD)
    assert code.startswith("def is_palindrome"), code
    ok, out = checks.run_tests(code)
    assert ok and "ALL TESTS PASSED" in out, (ok, out)

    ok, out = checks.run_tests(checks.extract_code(BROKEN))
    assert not ok and "AssertionError" in out, (ok, out)

    ok, out = checks.run_tests("")
    assert not ok and "no Python code" in out, (ok, out)


def test_guidance_reply_retries():
    """A whole sentence must be treated as guidance, not a decision."""
    worker, _ = install()
    nodes, state = drive("guidance",
                         resume="Accept the assert for now; explain the reasoning",
                         stop_after_pauses=2)
    assert nodes.count("__interrupt__") == 2, nodes
    assert "ask_tai" in nodes, nodes
    assert state.values.get("outcome") is None, state.values
    assert worker.calls == 2 * agent_nodes.MAX_REJECTIONS, worker.calls


def test_whole_reply_stop_and_accept_end_run():
    cases = [
        ("stop", "stopped by owner"),
        ("Stop.", "stopped by owner"),
        ("  accept  ", "accepted by owner"),
        ("SHIP!", "accepted by owner"),
    ]
    for i, (cmd, expected) in enumerate(cases):
        thread = f"end-{i}"
        worker, _ = install()
        nodes, state = drive(thread, resume=cmd)
        assert nodes[-1] == "ask_tai", (cmd, nodes)
        assert state.values["outcome"].startswith(expected), (cmd, state.values)
        assert worker.calls == agent_nodes.MAX_REJECTIONS, (cmd, worker.calls)
        assert graph_mod.graph.get_state({"configurable": {"thread_id": thread}}).next == ()


def test_dict_without_source_flag_is_owner_stop():
    """A dict without source:'flag' is treated as an owner reply, not an automatic stop."""
    worker, _ = install()
    nodes, state = drive("dict-no-flag", resume={"text": "stop"})
    assert state.values["outcome"].startswith("stopped by owner"), state.values
    assert "capped" not in state.values["outcome"], state.values


def test_resume_accept_gets_its_own_label():
    """--resume accept is not 'accepted by owner'; it gets its own label."""
    worker, _ = install()
    # drive() passes resume verbatim; the real --resume path returns {"text":..., "source":"flag"}
    nodes, state = drive("resume-accept", resume={"text": "accept", "source": "flag"})
    assert state.values["outcome"].startswith("accepted by `--resume`"), state.values
    assert "accepted by owner" not in state.values["outcome"], state.values


def test_stop_does_not_add_a_lap():
    worker, reviewer = install()
    nodes, state = drive("stop-once", resume="stop")
    assert nodes.count("__interrupt__") == 1, nodes
    assert worker.calls == agent_nodes.MAX_REJECTIONS, worker.calls
    assert reviewer.calls == agent_nodes.MAX_REJECTIONS, reviewer.calls
    assert state.values["rejections"] == agent_nodes.MAX_REJECTIONS
    assert state.values["tokens"]["worker"]["calls"] == agent_nodes.MAX_REJECTIONS
    assert state.values["tokens"]["lead"]["calls"] == 1


def test_token_counts_sum_across_retries():
    worker, reviewer = install()
    laps = 2 * agent_nodes.MAX_REJECTIONS
    nodes, state = drive("retry", resume="more", stop_after_pauses=2)
    assert nodes.count("__interrupt__") == 2, nodes
    assert worker.calls == laps and reviewer.calls == laps
    assert state.values["tokens"]["worker"] == {
        "input": 10 * laps, "output": 5 * laps, "total": 15 * laps, "calls": laps,
    }, state.values["tokens"]


def test_cap_run_does_not_leak_tests_into_later_runs():
    before = list(checks.TESTS)
    install()
    stopped = cli.run("is_palindrome", tests=checks.IMPOSSIBLE_TESTS,
                       resume_with="stop", thread="leak")
    assert stopped["outcome"].startswith("capped")  # resume_with is the flag path: an automatic stop
    assert checks.TESTS == before, checks.TESTS

    install()
    passed = cli.run("is_palindrome", thread="leak-after")
    assert passed["approved"] is True and passed["tests_passed"] is True


def test_flag_stop_at_the_cap_is_capped_not_an_owner_stop():
    """--resume and the eval harness answer the cap with 'stop' on the owner's behalf: a capped run."""
    import pathlib, tempfile
    from agent_loop import runs
    install()
    run = cli.run("is_palindrome", tests=checks.IMPOSSIBLE_TESTS, resume_with="stop", thread="flag-capped")
    assert run["outcome"].startswith("capped: hit the cap"), run["outcome"]
    assert runs.result_label(run) == "capped" and not run["approved"], run

    # the eval harness's own pass rule: a capped attempt is a failure, and it is labelled capped
    install()
    result = evals.run_attempt("capped", Task("is_palindrome", tests=checks.IMPOSSIBLE_TESTS), 1,
                               "stamp", pathlib.Path(tempfile.mkdtemp()), None)
    assert result["result"] == "capped" and result["passed"] is False, result


def test_owner_stop_is_still_an_owner_stop():
    """A plain 'stop' resumed straight into the graph (as a typed or dashboard reply arrives) is the owner's."""
    from agent_loop import runs
    for i, reply in enumerate(("stop", "Stop.")):
        install()
        _, state = drive(f"owner-stop-{i}", resume=reply)
        assert state.values["outcome"].startswith("stopped by owner: "), state.values["outcome"]
        assert runs.result_label(state.values) == "stopped by owner", state.values


def test_flag_accept_is_unchanged():
    from agent_loop import runs
    install()
    run = cli.run("is_palindrome", tests=checks.IMPOSSIBLE_TESTS, resume_with="accept", thread="flag-accept")
    assert run["outcome"] == "accepted by `--resume` despite failing checks: accept", run["outcome"]
    assert runs.result_label(run) == "accepted by `--resume` despite failing checks", run


def test_typed_text_cannot_claim_the_capped_label():
    """Only the flag can stop as capped: words that spell the label are ordinary guidance."""
    for i, typed in enumerate(("capped", "Capped.", "capped: hit the cap, auto-stopped", "auto-stopped")):
        install()
        nodes, state = drive(f"typed-capped-{i}", resume=typed, stop_after_pauses=2)
        assert nodes.count("__interrupt__") == 2, (typed, nodes)
        assert state.values.get("outcome") is None, (typed, state.values)


def test_flag_stop_survives_the_sqlite_checkpointer_on_continue():
    import json, pathlib, tempfile
    from langgraph.checkpoint.sqlite import SqliteSaver
    d = pathlib.Path(tempfile.mkdtemp())
    db = str(d / "c.sqlite")

    install()
    with SqliteSaver.from_conn_string(db) as saver:
        app = graph_mod.compile_graph(saver)
        cli.run("is_palindrome", tests=checks.IMPOSSIBLE_TESTS, max_pauses=1, thread="t", app=app)

    install()
    with SqliteSaver.from_conn_string(db) as saver:
        app = graph_mod.compile_graph(saver)
        done = cli.run(None, thread="t", app=app, continue_thread=True,
                       resume_with="stop", runs_dir=d / "runs")
    assert done["outcome"].startswith("capped: hit the cap"), done
    rec = json.loads((d / "runs" / "t.json").read_text(encoding="utf-8"))
    assert rec["result"] == "capped", rec


def test_load_task_file():
    import pathlib, tempfile
    d = pathlib.Path(tempfile.mkdtemp())
    ok = d / 'ok.yaml'
    ok.write_text(NL.join(['task: Add two numbers', 'tests:', "  - 'assert add(1, 2) == 3'"]), encoding='utf-8')
    assert load_task(str(ok)) == Task('Add two numbers', 'code', tests=['assert add(1, 2) == 3'])
    for name, body in [('empty.yaml', 'task: x' + NL + 'tests: []'),
                       ('notests.yaml', 'task: x'),
                       ('list.yaml', '- a')]:
        bad = d / name
        bad.write_text(body, encoding='utf-8')
        try:
            load_task(str(bad))
        except ValueError:
            continue
        raise AssertionError(name + ' should be rejected')

    # the shipped example is valid and a correct solution passes its asserts
    tests = load_task('tasks/fizzbuzz.yaml').tests
    code = ('def fizzbuzz(n):' + NL + '    return ["FizzBuzz" if i % 15 == 0 else "Fizz" if i % 3 == 0 '
            'else "Buzz" if i % 5 == 0 else str(i) for i in range(1, n + 1)]')
    passed, out = checks.run_tests(code, tests)
    assert passed, out


FEED = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2312.00752v2</id>
    <published>2023-12-01T17:00:00Z</published>
    <title>Mamba:  Linear-Time Sequence
      Modeling</title>
    <summary>  Selective state spaces scale linearly in sequence length.
      Open problems remain for in-context recall.  </summary>
    <author><name>Albert Gu</name></author>
    <author><name>Tri Dao</name></author>
  </entry>
</feed>"""

PAPERS = research.parse_feed(FEED)


def test_parse_feed():
    assert len(PAPERS) == 1
    p = PAPERS[0]
    assert p["id"] == "2312.00752", p
    assert p["title"] == "Mamba: Linear-Time Sequence Modeling", p
    assert p["authors"] == ["Albert Gu", "Tri Dao"] and p["published"] == "2023-12-01"
    assert "Open problems remain for in-context recall." in p["abstract"], p


def test_citation_check():
    inline = 'Recall is open [arXiv:2312.00752v2 "Open problems remain for in-context recall"].'
    ok, out = research.check_citations(inline, PAPERS)
    assert ok and "1 CITED PAPERS" in out, out

    # a quote next to the citation instead of inside the bracket, with curly quotes
    prose = 'Selective state spaces [arXiv:2312.00752] note “scale linearly in sequence length”.'
    ok, out = research.check_citations(prose, PAPERS)
    assert ok, out

    cases = {
        "no citations at all": "no citations found",
        'x [arXiv:9999.99999] "scale linearly in sequence length"': "not one of the fetched papers",
        'x [arXiv:2312.00752] "SSMs beat transformers on everything"': "quote not found",
        'x [arXiv:2312.00752] "scale linearly"': "cited but no verified quote",
        "x [arXiv:2312.00752]": "cited but no verified quote",
        # right quote, wrong paragraph: it is not next to a citation of that paper
        'Quote: "scale linearly in sequence length".' + NL + NL + "Cites [arXiv:2312.00752].":
            "cited but no verified quote",
    }
    for answer, expected in cases.items():
        ok, out = research.check_citations(answer, PAPERS)
        assert not ok and expected in out, (answer, out)

    # ellipses and trailing commas inside the quote marks are tolerated, per fragment
    elided = 'Papers [arXiv:2312.00752] say "...Selective state spaces scale linearly ... for in-context recall,"'
    ok, out = research.check_citations(elided, PAPERS)
    assert ok, out

    mixed = inline + ' But [arXiv:2312.00752] "made up words that are not here".'
    ok, out = research.check_citations(mixed, PAPERS)
    assert not ok and "quote not found" in out, out


def test_research_task_validation():
    import pathlib, tempfile
    d = pathlib.Path(tempfile.mkdtemp())
    ok = d / "ok.yaml"
    ok.write_text(NL.join(["type: research", "task: Survey SSMs", "query: ssm"]), encoding="utf-8")
    t = load_task(str(ok))
    assert (t.kind, t.query, t.max_papers, t.tests) == ("research", "ssm", 8, None), t
    for name, lines in {
        "noquery.yaml": ["type: research", "task: x"],
        "bigmax.yaml": ["type: research", "task: x", "query: q", "max_papers: 500"],
        "badtype.yaml": ["type: poem", "task: x"],
    }.items():
        bad = d / name
        bad.write_text(NL.join(lines), encoding="utf-8")
        try:
            load_task(str(bad))
        except ValueError:
            continue
        raise AssertionError(name + " should be rejected")
    shipped = load_task("tasks/ssm_moe.yaml")
    assert shipped.kind == "research" and shipped.query


def test_research_run_end_to_end_with_fakes():
    cited = 'Recall is open [arXiv:2312.00752] "Open problems remain for in-context recall".'
    fabricated = 'Transformers are dead [arXiv:2312.00752] "SSMs beat transformers on everything".'
    searched = []

    def fake_fetch(query, max_papers):
        searched.append((query, max_papers))
        return PAPERS

    with mock.patch.object(research, "fetch_papers", fake_fetch):
        install(code=cited, review="APPROVED: grounded")
        run = cli.run("Survey SSMs", kind="research", query="ssm", max_papers=3, thread="research-ok")
        assert run["approved"] and run["tests_passed"] and run["rejections"] == 0, run
        assert searched == [("ssm", 3)], searched

        # An approving reviewer cannot rescue a fabricated quote.
        worker, _ = install(code=fabricated, review="APPROVED: looks great")
        run = cli.run("Survey SSMs", kind="research", query="ssm",
                      resume_with="stop", thread="research-bad")
        assert not run["approved"] and run["outcome"].startswith("capped"), run  # flag path: automatic stop
        assert "quote not found" in run["test_output"], run
        assert worker.calls == agent_nodes.MAX_REJECTIONS, worker.calls


def test_run_survives_restart_via_sqlite():
    import json, pathlib, tempfile
    from langgraph.checkpoint.sqlite import SqliteSaver
    d = pathlib.Path(tempfile.mkdtemp())
    db = str(d / "c.sqlite")

    install()
    with SqliteSaver.from_conn_string(db) as saver:
        app = graph_mod.compile_graph(saver)
        cli.run("is_palindrome", tests=checks.IMPOSSIBLE_TESTS, max_pauses=1,
                thread="t", app=app)

    # fresh connection, fresh graph, fresh fake models: everything must come off disk
    install()
    with SqliteSaver.from_conn_string(db) as saver:
        app = graph_mod.compile_graph(saver)
        done = cli.run(None, thread="t", app=app, continue_thread=True,
                       resume_with="stop", runs_dir=d / "runs")
        assert done["outcome"].startswith("capped"), done  # resume_with is the flag path: automatic stop
        try:
            cli.run(None, thread="t", app=app, continue_thread=True)
        except SystemExit as exc:
            assert "nothing to resume" in str(exc), exc
        else:
            raise AssertionError("a finished thread must not resume")

    rec = json.loads((d / "runs" / "t.json").read_text(encoding="utf-8"))
    assert rec["result"] == "capped" and rec["rejections"] == agent_nodes.MAX_REJECTIONS, rec  # flag path
    assert rec["tokens"]["lead"]["calls"] == 1, rec["tokens"]  # the first run's lead call survived
    assert rec["tokens"]["worker"]["calls"] == agent_nodes.MAX_REJECTIONS, rec["tokens"]


def test_run_record_labels_and_batch_expansion():
    import pathlib, tempfile
    from agent_loop import runs
    assert runs.result_label({"approved": True, "tests_passed": True}) == "approved"
    assert runs.result_label({"outcome": "accepted by owner despite failing checks: ship"}) == "accepted by owner despite failing checks"
    assert runs.result_label({"approved": False}) == "unfinished"
    assert runs.new_thread_id("my task!") .startswith("my-task-")

    d = pathlib.Path(tempfile.mkdtemp())
    (d / "b.yaml").write_text("x", encoding="utf-8")
    (d / "a.yaml").write_text("x", encoding="utf-8")
    (d / "skip.txt").write_text("x", encoding="utf-8")
    assert [pathlib.Path(f).name for f in cli.expand_task_files([str(d)])] == ["a.yaml", "b.yaml"]
    assert cli.expand_task_files(["tasks/fizzbuzz.yaml"]) == ["tasks/fizzbuzz.yaml"]
    try:
        cli.expand_task_files([str(tempfile.mkdtemp())])
    except SystemExit:
        pass
    else:
        raise AssertionError("an empty task directory must be an error")


def test_escalation_rescues_a_stuck_run():
    worker, _ = install(code=BROKEN, escalation=GOOD)
    nodes, state = drive("esc-win", tests=checks.TESTS)
    assert nodes.count("__interrupt__") == 0, nodes   # the owner was never bothered
    assert nodes.count("escalate") == 1 and nodes[-1] == "reviewer", nodes
    assert state.values["approved"] and state.values["tests_passed"], state.values
    assert worker.calls == agent_nodes.MAX_REJECTIONS, worker.calls
    tokens = state.values["tokens"]
    assert tokens["escalate"]["calls"] == 1 and tokens["worker"]["calls"] == agent_nodes.MAX_REJECTIONS, tokens


def test_escalation_runs_once_per_cap_then_asks_owner():
    worker, _ = install(code=BROKEN, escalation=BROKEN)
    esc = agent_nodes.MODELS["escalation"]
    nodes, state = drive("esc-lose", resume="stop", tests=checks.TESTS)
    assert nodes.count("escalate") == 1 and nodes.count("__interrupt__") == 1, nodes
    assert nodes.index("escalate") < nodes.index("__interrupt__"), nodes
    assert esc.calls == 1 and worker.calls == agent_nodes.MAX_REJECTIONS, (esc.calls, worker.calls)
    assert state.values["outcome"].startswith("stopped by owner"), state.values

    # guidance resets the cap, so the next cap earns the stronger model another attempt
    worker, _ = install(code=BROKEN, escalation=BROKEN)
    esc = agent_nodes.MODELS["escalation"]
    nodes, _ = drive("esc-guided", resume="try harder", stop_after_pauses=2, tests=checks.TESTS)
    assert nodes.count("escalate") == 2 and esc.calls == 2, (nodes, esc.calls)


def test_no_escalation_without_a_configured_model():
    worker, _ = install(code=BROKEN)
    nodes, _ = drive("no-esc", resume="stop", tests=checks.TESTS)
    assert "escalate" not in nodes, nodes


def test_escalation_to_a_non_ollama_model_unloads_ollama_before_the_call():
    events = []

    class Recorder:
        def invoke(self, _msg):
            events.append("call")
            return SimpleNamespace(content=GOOD, usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    state = {"task": "is_palindrome", "plan": "1. Do it"}
    saved = agent_nodes.MODELS.get("escalation")
    try:
        agent_nodes.MODELS["escalation"] = Recorder()
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": "openai:big@http://127.0.0.1:8080/v1"}), \
                mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": None}), \
                mock.patch.object(agent_nodes, "unload_ollama_models", lambda: events.append("unload") or []):
            agent_nodes.escalate(state)
        assert events == ["unload", "call"], events  # the VRAM is freed before the big model starts

        events.clear()  # an Ollama escalation model shares Ollama with the others: nothing to unload
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": "ollama:qwen3:8b"}), \
                mock.patch.object(agent_nodes, "unload_ollama_models", lambda: events.append("unload") or []):
            agent_nodes.escalate(state)
        assert events == ["call"], events
    finally:
        if saved is None:
            agent_nodes.MODELS.pop("escalation", None)
        else:
            agent_nodes.MODELS["escalation"] = saved


@contextlib.contextmanager
def _resetting_port():
    """A port on 127.0.0.1 that resets each connection once the client has sent something: a real network error,
    without the ~2 s a refused connection costs on Windows. Reset any earlier, setting a socket option could fail
    in httpcore, which then leaves its socket unclosed (the likely cause of such a warning on macOS)."""
    import socket, struct, threading

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    listener.settimeout(0.05)
    stop = threading.Event()

    def accept_and_reset():
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue  # the short timeout lets the wait end on every OS
            except OSError:
                return  # a real socket error; the timeout is caught above
            conn.recv(65536)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            conn.close()

    thread = threading.Thread(target=accept_and_reset)
    thread.daemon = True
    thread.start()
    try:
        yield listener.getsockname()[1]
    finally:
        stop.set()
        thread.join(timeout=5)
        listener.close()


def test_the_resetting_port_resets_only_after_the_client_has_sent_something():
    import socket
    with _resetting_port() as port, socket.create_connection(("127.0.0.1", port), timeout=0.3) as client:
        try:
            got = client.recv(1)
        except OSError as exc:
            got = exc
        assert isinstance(got, socket.timeout), repr(got)  # nothing sent yet: still connected
        client.settimeout(30)
        client.sendall(b"x")
        try:
            got = client.recv(1)
        except OSError as exc:
            got = exc
        assert isinstance(got, ConnectionError), repr(got)


def _fake_ollama(loaded, seen):
    """A tiny Ollama on 127.0.0.1: /api/ps lists `loaded`; every POST body is appended to `seen`."""
    import http.server
    import json
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def _reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            seen.append(("GET", self.path, None))
            self._reply({"models": [{"name": n} for n in loaded]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(("POST", self.path, body))
            self._reply({"done": True})

        def log_message(self, *args):
            pass

    server = _HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    return server


def test_unload_and_escalation_in_the_suite_environment_never_connect_to_ollamas_port():
    import socket
    from agent_loop import config
    attempts = []

    def refuse(_sock, address):  # records and refuses, so even a failing run never reaches a real Ollama
        attempts.append(address[1])
        raise ConnectionRefusedError("refused by the test")

    with mock.patch.object(socket.socket, "connect", refuse), mock.patch.object(socket.socket, "connect_ex", refuse):
        assert config.unload_ollama_models() == []
        install(code=BROKEN, escalation=GOOD)
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": "openai:big@http://127.0.0.1:8080/v1"}), \
                mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": None}), \
                mock.patch.object(agent_nodes, "unload_ollama_models", wraps=config.unload_ollama_models) as unload:
            nodes, _ = drive("suite-ollama-guard", tests=checks.TESTS)
        assert "escalate" in nodes and unload.call_count == 1, (nodes, unload.call_count)
        assert attempts == [], attempts

        # the recorder does see the unload when it is pointed at the default address
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}):
            assert config.unload_ollama_models() == []
        assert 11434 in attempts, attempts


def test_unload_ollama_models_asks_ollama_to_drop_each_loaded_model():
    import httpx
    from agent_loop import config
    seen = []
    server = _fake_ollama(["qwen2.5-coder:7b", "gemma3:4b"], seen)
    try:
        host = f"http://127.0.0.1:{server.server_port}"
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": host}):
            assert config.unload_ollama_models() == ["qwen2.5-coder:7b", "gemma3:4b"]
    finally:
        server.shutdown()
        server.server_close()
    assert seen[0][:2] == ("GET", "/api/ps"), seen
    assert [(m, p, b) for m, p, b in seen[1:]] == [
        ("POST", "/api/generate", {"model": "qwen2.5-coder:7b", "keep_alive": 0}),
        ("POST", "/api/generate", {"model": "gemma3:4b", "keep_alive": 0})], seen

    # nothing loaded: only the listing is asked
    seen.clear()
    server = _fake_ollama([], seen)
    try:
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": f"127.0.0.1:{server.server_port}"}):  # no scheme
            assert config.unload_ollama_models() == []
    finally:
        server.shutdown()
        server.server_close()
    assert [m for m, _, _ in seen] == ["GET"], seen

    # Ollama is down: no error, nothing unloaded
    with _resetting_port() as port, mock.patch.dict(os.environ, {"OLLAMA_HOST": f"http://127.0.0.1:{port}"}):
        assert config.unload_ollama_models() == []

    # an Ollama that is not on this machine is never asked
    def refuse(*args, **kwargs):
        raise AssertionError("a request was made for a non-local Ollama")
    with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://192.0.2.1:11434"}), mock.patch.object(httpx, "Client", refuse):
        assert config.unload_ollama_models() == []


def test_unload_stops_at_the_deadline():
    import httpx
    from agent_loop import config, deadline
    now = [100.0]
    calls = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def get(self, *args, **kwargs):
            calls.append(("get", kwargs["timeout"]))
            now[0] = 111.0
            return type("Resp", (), {"json": lambda self: {"models": [{"name": "a"}, {"name": "b"}]}})()
        def post(self, *args, **kwargs):
            calls.append(("post", kwargs["timeout"]))
            return type("Resp", (), {"raise_for_status": lambda self: None})()

    with mock.patch.object(deadline, "_clock", lambda: now[0]), \
            mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}), \
            mock.patch.object(httpx, "Client", FakeClient), \
            deadline.until(110):
        assert config.unload_ollama_models() == []
    assert calls == [("get", 5)]


def test_unload_gives_each_request_a_fresh_timeout_cut_to_the_time_left():
    import httpx
    from agent_loop import config, deadline
    now = [100.0]
    calls = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def get(self, *args, **kwargs):
            calls.append(("get", kwargs["timeout"]))
            now[0] = 107.0
            return type("Resp", (), {"json": lambda self: {"models": [{"name": "a"}, {"name": "b"}]}})()
        def post(self, *args, **kwargs):
            calls.append(("post", kwargs["timeout"]))
            return type("Resp", (), {"raise_for_status": lambda self: None})()

    with mock.patch.object(deadline, "_clock", lambda: now[0]), \
            mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}), \
            mock.patch.object(httpx, "Client", FakeClient), \
            deadline.until(110):
        assert config.unload_ollama_models() == ["a", "b"]
    assert calls == [("get", 5), ("post", 3), ("post", 3)]


class _FakeProc:
    """What a launcher returns: poll() is None while it runs, else the exit code."""
    pid = 2 ** 22 + 1  # above the highest PID Linux gives out, so the real `os.waitid` says "not our child"

    def __init__(self, code=None):
        self.code = code

    def poll(self):
        return self.code


class _FakeModelServer:
    """A server on 127.0.0.1 that lists its models: answers `statuses` in turn, then 200 for good."""
    def __init__(self, statuses=(), models=("big", "m", "w", "r"), body=None):
        import json
        import http.server
        import socket
        import threading
        with socket.socket() as probe:  # a free port; nothing listens on it until start()
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.asked = []
        statuses = list(statuses)
        owner = self
        if body is None:
            body = json.dumps({"object": "list", "data": [{"id": m} for m in models]}).encode()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if owner.up:
                    owner.asked.append(self.path)
                self.send_response((statuses.pop(0) if statuses else 200) if owner.up else 503)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.up = False  # "down": it answers 503 and records nothing, so no test pays for a refused connection
        self._handler, self._threading, self._http = Handler, threading, http.server
        self.httpd = _HTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self.httpd.serve_forever, args=(0.05,), daemon=True).start()

    def start(self):
        self.up = True

    def close(self):
        self.up = False
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def _escalation_server(fake, *, launcher, stops, **extra):
    """An EscalationServer wired to a fake launcher and a fake clock: sleeping moves the clock, nothing waits."""
    from agent_loop.server import EscalationServer
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds
    extra.setdefault("port_open", lambda url: False)  # no test pays for a real connection

    def stop(proc):
        stops.append(proc)
        if fake is not None:
            fake.up = False  # a stopped server stops answering, as the wait after the stop expects
    return EscalationServer(launch=launcher, stop=stop, sleep=sleep, clock=lambda: now[0],
                            log_path=_SCRATCH / "escalation-server.log", **extra)


_SPEC = "openai:big@{url}"
_SETTINGS = {"start": ["start-polystrata.bat", "--run"], "ready_timeout": 30}


def test_escalation_server_starts_when_down_waits_until_ready_and_stops_only_its_own():
    fake = _FakeModelServer(statuses=[503, 503])  # loading: two "not ready" before it answers
    started, stops = [], []

    def launcher(argv, log_path):
        started.append(argv)
        fake.start()
        return _FakeProc()
    try:
        server = _escalation_server(fake, launcher=launcher, stops=stops)
        spec = _SPEC.format(url=fake.url)
        server.ensure_up(spec, _SETTINGS)
        assert started == [["start-polystrata.bat", "--run"]], started
        assert fake.asked == ["/v1/models"] * 3, fake.asked  # 503, 503, then 200
        server.ensure_up(spec, _SETTINGS)  # it answers now: not started a second time
        assert len(started) == 1, started
        proc = server.proc
        server.shutdown()
        assert stops == [proc], stops  # the loop started it, so the loop stops it
        server.shutdown()
        assert stops == [proc], stops  # and only once
    finally:
        fake.close()


def test_escalation_server_records_how_long_its_start_took():
    from agent_loop.server import InfrastructureError
    fake = _FakeModelServer(statuses=[503, 503])  # loading: two "not ready" before it answers
    started, stops = [], []

    def launcher(argv, log_path):
        started.append(argv)
        fake.start()
        return _FakeProc()
    try:
        server = _escalation_server(fake, launcher=launcher, stops=stops)
        spec = _SPEC.format(url=fake.url)
        server.ensure_up(spec, _SETTINGS)
        assert server.start_seconds == 2.0, server.start_seconds  # two waits of READY_INTERVAL, 1 s each
        server.ensure_up(spec, _SETTINGS)  # it answers now: not started a second time
        assert server.start_seconds == 2.0, server.start_seconds
        fresh = _escalation_server(fake, launcher=launcher, stops=[])  # the fake answers now: nothing is launched
        fresh.ensure_up(spec, _SETTINGS)
        assert fresh.start_seconds is None, fresh.start_seconds
        # the server it started stops answering while its process runs: a wait, not a launch; the value stays
        fake.up = False
        try:
            server.ensure_up(spec, _SETTINGS)
            raise AssertionError("a server that stopped answering was accepted")
        except InfrastructureError as exc:
            assert "did not answer within 30 s" in str(exc), exc
        assert len(started) == 1, started
        assert server.start_seconds == 2.0, server.start_seconds
        # a start that fails (it never answers) still records how long it took: the whole ready_timeout
        never = _FakeModelServer()
        failed = _escalation_server(never, launcher=lambda a, p: _FakeProc(), stops=[])
        try:
            failed.ensure_up(_SPEC.format(url=never.url), _SETTINGS)
            raise AssertionError("a server that never answered was accepted")
        except InfrastructureError as exc:
            assert "did not answer within 30 s" in str(exc), exc
        finally:
            never.close()
        assert failed.start_seconds == 30.0, failed.start_seconds
    finally:
        server.shutdown()  # release its stop reserve, or later tests see too little time left
        fake.close()


def test_escalation_server_started_by_the_owner_is_left_alone():
    from agent_loop.server import InfrastructureError
    fake = _FakeModelServer()
    fake.start()
    started, stops = [], []
    try:
        server = _escalation_server(fake, launcher=lambda a, p: started.append(a) or _FakeProc(), stops=stops)
        server.ensure_up(_SPEC.format(url=fake.url), _SETTINGS)
        server.shutdown()
    finally:
        fake.close()
    assert started == [] and stops == [], (started, stops)

    # no `escalation_server` setting: nothing is started, and a down server stops the run
    quiet = _FakeModelServer()
    server = _escalation_server(quiet, launcher=lambda a, p: started.append(a) or _FakeProc(), stops=stops)
    try:
        server.ensure_up(_SPEC.format(url=quiet.url), None)
        raise AssertionError("a server whose model cannot be checked was accepted")
    except InfrastructureError as exc:
        assert "did not answer" in str(exc) and f"{quiet.url}/models" in str(exc), exc
    assert started == [] and quiet.asked == [], (started, quiet.asked)


def test_escalation_server_failed_start_is_an_infrastructure_error():
    from agent_loop.server import InfrastructureError
    spec_for = lambda fake: _SPEC.format(url=fake.url)

    # never answers (up but always "loading"): a timeout, and the process the loop started is stopped
    fake, stops = _FakeModelServer(statuses=[503] * 200), []
    fake.start()
    proc = _FakeProc()
    server = _escalation_server(fake, launcher=lambda a, p: proc, stops=stops)
    try:
        server.ensure_up(spec_for(fake), _SETTINGS)
        raise AssertionError("a server that never answers was accepted")
    except InfrastructureError as exc:
        assert "did not answer within 30 s" in str(exc), exc
    assert stops == [proc] and server.proc is None, (stops, server.proc)

    # the launcher exits with an error before the server answers
    stops = []
    server = _escalation_server(fake, launcher=lambda a, p: _FakeProc(code=3), stops=stops)
    try:
        server.ensure_up(spec_for(fake), _SETTINGS)
        raise AssertionError("a launcher that failed was accepted")
    except InfrastructureError as exc:
        assert "exited with code 3" in str(exc), exc
    assert server.proc is None

    # the launcher cannot run at all
    def missing(argv, log_path):
        raise FileNotFoundError("no such file")
    server = _escalation_server(fake, launcher=missing, stops=[])
    try:
        server.ensure_up(spec_for(fake), _SETTINGS)
        raise AssertionError("a launcher that could not run was accepted")
    except InfrastructureError as exc:
        assert "FileNotFoundError" in str(exc), exc

    fake.close()

    # a launcher that exits 0 and leaves the server running is fine once the server answers
    ready = _FakeModelServer(statuses=[503])
    try:
        server = _escalation_server(ready, launcher=lambda a, p: ready.start() or _FakeProc(code=0), stops=[])
        server.ensure_up(spec_for(ready), _SETTINGS)
        server.shutdown()
    finally:
        ready.close()


def test_escalation_server_is_started_again_when_it_died_and_stopped_when_the_process_ends():
    fake = _FakeModelServer()
    procs, registered = [], []

    def launcher(argv, log_path):
        procs.append(_FakeProc())
        fake.start()
        return procs[-1]
    try:
        server = _escalation_server(fake, launcher=launcher, stops=[], register=registered.append,
                                    answers=lambda url: _lists(fake.up, "big"))  # a refused connection costs ~2 s
        spec = _SPEC.format(url=fake.url)
        server.ensure_up(spec, _SETTINGS)
        assert registered == [server.shutdown], registered  # the stop at process exit is set up when it starts it
        server.ensure_up(spec, _SETTINGS)
        assert len(procs) == 1 and len(registered) == 1, (procs, registered)  # it answers: nothing new

        for code in (1, 0):  # the process died (any code) and the server is gone: start it again
            fake.close()
            procs[-1].code = code
            before = len(procs)
            server.ensure_up(spec, _SETTINGS)
            assert len(procs) == before + 1, (code, procs)
        fake.close()  # stopped after an escalation, then started again by the next one
        server.shutdown()
        server.ensure_up(spec, _SETTINGS)
        assert len(registered) == 1, registered  # each start does not add another exit hook
        server.shutdown()
    finally:
        fake.close()

    # a server that already answers is not ours, so no stop is set up for it
    up, registered = _FakeModelServer(), []
    up.start()
    try:
        _escalation_server(up, launcher=None, stops=[], register=registered.append).ensure_up(_SPEC.format(url=up.url), _SETTINGS)
    finally:
        up.close()
    assert registered == [], registered


def test_escalation_server_only_talks_to_this_machine_and_ignores_proxies():
    import httpx
    from agent_loop import server as server_mod
    calls = []
    guarded = _escalation_server(None, launcher=lambda a, p: calls.append("launch"), stops=[])
    guarded._answers = lambda url: calls.append(url)
    try:
        guarded.ensure_up("openai:big@http://example.com/v1", _SETTINGS)
        raise AssertionError("an address that is not this machine was accepted")
    except ValueError:
        pass
    assert calls == [], calls  # not asked, not started

    # a proxy in the environment must not see the readiness ask: it goes straight to the fake server
    fake = _FakeModelServer()
    fake.start()
    seen = []
    try:
        proxy = "http://127.0.0.1:9"  # nothing listens here; a request routed through it would fail
        env = {k: proxy for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("NO_PROXY", None)
            os.environ.pop("no_proxy", None)
            assert server_mod.answers(fake.url).ids == ["big", "m", "w", "r"]
    finally:
        fake.close()


def _refused(server, spec, settings):
    """The message of the WrongModelError that ensure_up must raise."""
    from agent_loop.server import InfrastructureError, WrongModelError
    try:
        server.ensure_up(spec, settings)
    except WrongModelError as exc:
        assert isinstance(exc, InfrastructureError), exc  # it ends a run as other infrastructure errors do
        return str(exc)
    raise AssertionError(f"a server without the configured model was accepted: {spec}")


def test_without_settings_a_server_that_does_not_answer_200_stops_the_run_before_the_call():
    from agent_loop import deadline, server as server_mod
    top = b"HTTP/1.1 %d X\r\nContent-Length: 0\r\n\r\n"
    cases = {"404": _FakeNet(head=[(0, top % 404)], body=[]),
             "500": _FakeNet(head=[(0, top % 500)], body=[]),
             "down": _FakeNet(connects={"127.0.0.1": (0, __import__("httpcore").ConnectError)}),
             "timed out": _FakeNet(head=[(9, b"HTTP/1.1 200 OK\r\n\r\n")])}
    spec = "openai:big@http://127.0.0.1:1/v1"
    for name, net in cases.items():
        server = server_mod.EscalationServer(answers=server_mod.answers)
        with _fake_net(net):
            try:
                server.ensure_up(spec, None)
                raise AssertionError(f"{name}: accepted")
            except server_mod.InfrastructureError as exc:
                assert "did not answer http://127.0.0.1:1/v1/models with HTTP 200" in str(exc), (name, exc)
    # the attempt's deadline cuts the ask short: a timeout, also when the clock has not quite reached it
    server = server_mod.EscalationServer(answers=lambda url: None)
    with mock.patch.object(deadline, "_clock", lambda: 100.0):
        for end in (101, 100):
            with deadline.until(end):
                _fails_with(deadline.AttemptTimeout, lambda: server.ensure_up(spec, None))


def test_escalation_server_does_not_take_a_bare_yes_for_a_model_list():
    server = _escalation_server(None, launcher=None, stops=[])
    server._answers = lambda url: True
    try:
        server.ensure_up("openai:big@http://127.0.0.1:1/v1", None)
    except Exception:
        return
    raise AssertionError("an answer that lists no models was accepted")


def test_escalation_without_settings_calls_a_server_that_lists_the_model():
    from agent_loop import server as server_mod
    install(code=BROKEN, escalation=GOOD)
    fake = _FakeModelServer(models=["big"])
    fake.start()
    try:
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": _SPEC.format(url=fake.url)}), \
                mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": None}), \
                mock.patch.object(agent_nodes.SERVER, "_answers", server_mod.answers), \
                mock.patch.object(agent_nodes, "unload_ollama_models", lambda: []):
            nodes, _ = drive("real-ask", tests=checks.TESTS)
        assert "escalate" in nodes and fake.asked == ["/v1/models"], (nodes, fake.asked)
    finally:
        fake.close()


def test_escalation_server_accepts_a_server_that_lists_the_configured_model_among_others():
    name = "org/model:7b@q4"  # an @ in the name: only the last one starts the address
    fake = _FakeModelServer(models=["first", name, "last"])
    fake.start()
    try:
        for settings in (None, _SETTINGS):
            server = _escalation_server(fake, launcher=None, stops=[])
            server.ensure_up(f"openai:{name}@{fake.url}", settings)
        assert fake.asked == ["/v1/models"] * 2, fake.asked  # one request each, the same that asks if it is up
    finally:
        fake.close()


def test_escalation_server_refuses_another_model_and_leaves_a_server_it_did_not_start():
    fake = _FakeModelServer(models=["bigger", "Big", "bi"])  # near names: only the exact one counts
    fake.start()
    try:
        for settings in (None, _SETTINGS):
            launched, stops = [], []
            server = _escalation_server(fake, launcher=lambda a, p: launched.append(a), stops=stops)
            message = _refused(server, _SPEC.format(url=fake.url), settings)
            for part in ("'big'", fake.url, "'bigger', 'Big', 'bi'", "start command", "`escalation:`"):
                assert part in message, (part, message)
            assert launched == [] and stops == [] and fake.up, (launched, stops)
    finally:
        fake.close()


def test_escalation_server_fails_closed_on_a_model_list_it_cannot_read():
    bodies = {"empty body": b"", "not json": b"not json", "a list": b"[]", "no data": b"{}", "a string": b'"big"',
              "data null": b'{"data": null}', "data a number": b'{"data": 1}',
              "data an object": b'{"data": {"big": 1}}',
              "bare strings": b'{"data": ["big"]}', "no id": b'{"data": [{"name": "big"}]}',
              "id a number": b'{"data": [{"id": 1}]}', "nested too deep": b"[" * 100000}
    for name, body in bodies.items():
        fake = _FakeModelServer(body=body)
        fake.start()
        try:
            server = _escalation_server(fake, launcher=None, stops=[])
            message = _refused(server, _SPEC.format(url=fake.url), None)
            assert "its model list could not be read" in message and "'big'" in message, (name, message)
        finally:
            fake.close()


def test_escalation_server_shows_only_a_few_cut_names_of_another_models_list():
    fake = _FakeModelServer(models=[f"m{i}-" + "x" * 5000 for i in range(50)])
    fake.start()
    try:
        message = _refused(_escalation_server(fake, launcher=None, stops=[]), _SPEC.format(url=fake.url), None)
        assert "m0-" in message and "m4-" in message and "m5-" not in message and "..." in message, message
        assert len(message) < 800, len(message)
        assert "start command" in message[:300], message  # an eval report cuts it there
    finally:
        fake.close()


def test_escalation_server_stops_the_server_it_started_when_it_serves_another_model():
    fake = _FakeModelServer(statuses=[503], models=["other"])
    stops, procs = [], []

    def launcher(argv, log_path):
        fake.start()
        procs.append(_FakeProc())
        return procs[-1]
    try:
        server = _escalation_server(fake, launcher=launcher, stops=stops)
        _refused(server, _SPEC.format(url=fake.url), _SETTINGS)
        assert stops == procs and len(procs) == 1 and server.proc is None, (stops, procs)
        assert fake.asked == ["/v1/models"] * 2, fake.asked  # 503, then the list: no waiting on for another one
    finally:
        fake.close()


def test_answers_gives_up_on_a_model_list_that_arrives_piece_by_piece_past_its_time():
    from agent_loop import server as server_mod
    body = b'{"data": [{"id": "big"}]}'
    pieces = [(1, body[i:i + 5]) for i in range(0, len(body), 5)]  # 5 s in all: no single read is ever slow
    with _fake_net(_FakeNet(body=pieces)) as net:
        assert server_mod.answers("http://127.0.0.1:1/v1") is None
    assert net.now[0] == 103, net.calls


def test_run_eval_stops_as_a_whole_when_the_escalation_server_serves_another_model():
    import json
    from agent_loop import server as server_mod
    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    bad, good = _eval_tasks(tmp)
    install(escalation=GOOD)
    agent_nodes.MODELS["worker"] = PromptLLM(lambda m: BROKEN if "BADTASK" in m else GOOD)
    fake = _FakeModelServer(models=["other"])
    fake.start()
    messages = []
    try:
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": _SPEC.format(url=fake.url)}), \
                mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": None}), \
                mock.patch.object(agent_nodes.SERVER, "_answers", server_mod.answers):
            try:
                evals.run_eval([good, bad], 2, "model", out_root=tmp / "out", progress=messages.append)
                raise AssertionError("the eval went on with another model on the server")
            except server_mod.WrongModelError:
                pass
    finally:
        fake.close()
    saved = json.loads(next((tmp / "out").glob("model-*.json")).read_text(encoding="utf-8"))
    assert [r["task"] for r in saved["results"]] == ["good", "good"] and saved["finished"] is False, saved
    assert "'big'" in saved["stopped"] and messages[-1].startswith("stopped: "), (saved, messages)
    assert len(messages) == 3, messages  # the two finished attempts, then the stop: nothing ran after it


def test_preflight_stops_before_a_run_when_an_openai_server_serves_another_model():
    fake = _FakeModelServer(models=["big"])
    fake.start()
    try:
        start = {"start": ["x.bat"], "ready_timeout": 5}
        models = {"worker": _SPEC.format(url=fake.url), "escalation": f"openai:nope@{fake.url}"}
        assert evals.unreachable_servers(models, start) == ([], [])  # the escalation is left to its start
        for role, wanted in (("worker", {"worker": f"openai:w2@{fake.url}"}), ("escalation", models)):
            down, wrong = evals.unreachable_servers(wanted, None)
            assert down == [] and len(wrong) == 1 and f"`{role}:`" in wrong[0] and fake.url in wrong[0], (down, wrong)
    finally:
        fake.close()


def _role_calls():
    """The four model calls outside the escalation: how each is made, and the config role whose model answers."""
    state = {"task": "t", "plan": "p", "work": "w", "tests_passed": False}
    return [("lead", "lead", [], agent_nodes.lead, state),
            ("reflect", "worker", ["reflect"], agent_nodes.reflection, state),
            ("worker", "worker", [], agent_nodes.worker, state),
            ("reviewer", "reviewer", [], agent_nodes.reviewer, state)]


def _role_case(spec, reply, expected=None):
    """Make each role's call with `spec` configured and a server that answers `reply`; yields, per call,
    (name, config role, the error raised, model calls made, addresses asked, stops of the loop's own server)."""
    for name, role, variants, node, state in _role_calls():
        install()
        model, asked, stops, raised, own = agent_nodes.MODELS[role], [], [], None, object()
        with mock.patch.dict(agent_nodes.CONFIG["models"], {role: spec}), _variants(*variants), \
                mock.patch.object(agent_nodes.SERVER, "_answers", lambda url: asked.append(url) or reply), \
                mock.patch.object(agent_nodes.SERVER, "_stop", stops.append), \
                mock.patch.object(agent_nodes.SERVER, "proc", own):
            if expected is None:
                node(dict(state))
            else:
                raised = _fails_with(expected, lambda: node(dict(state)))
            assert agent_nodes.SERVER.proc is own, name
        yield name, role, raised, model.calls, asked, stops


def test_each_role_call_is_refused_when_its_openai_server_lists_another_model():
    spec = "openai:big@http://127.0.0.1:1/v1"
    for name, role, error, calls, asked, stops in _role_case(spec, _lists(True, "other"), agent_server.WrongModelError):
        assert f"`{role}:`" in str(error) and "escalation" not in str(error), (name, error)
        assert calls == 0 and stops == [] and asked == ["http://127.0.0.1:1/v1"], (name, calls, stops, asked)


def test_each_role_call_is_refused_when_its_openai_server_does_not_answer_200():
    spec = "openai:big@http://127.0.0.1:1/v1"
    for name, _, error, calls, _, stops in _role_case(spec, None, agent_server.InfrastructureError):
        assert type(error) is agent_server.InfrastructureError and "HTTP 200" in str(error), (name, error)
        assert calls == 0 and stops == [], (name, calls, stops)


def test_each_role_call_is_made_after_its_openai_server_listed_the_model():
    for name, _, _, calls, asked, _ in _role_case("openai:big@http://127.0.0.1:1/v1", _lists(True, "a", "big")):
        assert calls == 1 and asked == ["http://127.0.0.1:1/v1"], (name, calls, asked)


def test_a_role_call_to_an_ollama_model_asks_no_server():
    for name, _, _, calls, asked, _ in _role_case("ollama:big", None):
        assert calls == 1 and asked == [], (name, calls, asked)


def test_another_model_on_a_worker_or_reviewer_server_ends_the_run_and_is_not_a_lost_lap():
    from agent_loop import trace
    for role in ("worker", "reviewer"):
        install()
        model = agent_nodes.MODELS[role]
        with mock.patch.dict(agent_nodes.CONFIG["models"], {role: "openai:big@http://127.0.0.1:1/v1"}), \
                mock.patch.object(agent_nodes.SERVER, "_answers", lambda url: _lists(True, "other")), \
                mock.patch.object(trace, "is_repeat_abort", lambda exc: True):  # even then it is no lost lap
            _fails_with(agent_server.WrongModelError,
                        lambda: cli.run("is_palindrome", tests=checks.TESTS, thread=f"served-{role}", max_pauses=0,
                                        runs_dir=_SCRATCH / "served-runs"))
        assert model.calls == 0, (role, model.calls)


def test_run_eval_stops_as_a_whole_when_the_worker_server_serves_another_model():
    import json
    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    bad, good = _eval_tasks(tmp)
    install()
    messages = []
    with mock.patch.dict(agent_nodes.CONFIG["models"], {"worker": "openai:big@http://127.0.0.1:1/v1"}), \
            mock.patch.object(agent_nodes.SERVER, "_answers", lambda url: _lists(True, "other")):
        _fails_with(agent_server.WrongModelError,
                    lambda: evals.run_eval([good, bad], 2, "model", out_root=tmp / "out", progress=messages.append))
    saved = json.loads(next((tmp / "out").glob("model-*.json")).read_text(encoding="utf-8"))
    assert saved["results"] == [] and saved["finished"] is False and "`worker:`" in saved["stopped"], saved
    assert len(messages) == 1 and messages[0].startswith("stopped: "), messages


def _retry_case(spec, after):
    """Each role's call, and the escalation's, with a model that answers 503 once and a server that lists `big` at
    first and answers `after` from then on; yields (name, error raised, model calls made, addresses asked)."""
    from agent_loop import trace
    state = {"task": "t", "plan": "p", "work": "w", "tests_passed": False}
    for name, role, variants, node, _ in _role_calls() + [("escalation", "escalation", [], agent_nodes.escalate, {})]:
        install(escalation=GOOD)
        calls, asked, raised = [], [], None

        class Flaky:
            def invoke(self, msg):
                calls.append(msg)
                if len(calls) == 1:
                    raise _Unavailable(503)
                return SimpleNamespace(content=GOOD, usage_metadata={})
        agent_nodes.MODELS[role] = Flaky()
        replies = iter([_lists(True, "big")])
        with mock.patch.dict(agent_nodes.CONFIG["models"], {role: spec}), _variants(*variants), \
                mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": {"start": ["x"], "ready_timeout": 5}}), \
                mock.patch.object(trace, "RETRY_WAIT", 0), \
                mock.patch.object(agent_nodes, "unload_ollama_models", lambda: []), \
                mock.patch.object(agent_nodes.SERVER, "_launch", lambda *a: asked.append("launched")), \
                mock.patch.object(agent_nodes.SERVER, "_answers",
                                  lambda url: asked.append(url) or next(replies, after)):
            try:
                node(dict(state))
            except agent_server.InfrastructureError as exc:
                raised = exc
        yield name, raised, len(calls), asked


class _Unavailable(Exception):
    def __init__(self, status_code):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


_RETRY_SPEC = "openai:big@http://127.0.0.1:1/v1"


def test_a_retry_is_refused_when_the_server_by_then_lists_another_model():
    for name, error, calls, asked in _retry_case(_RETRY_SPEC, _lists(True, "other")):
        assert type(error) is agent_server.WrongModelError, (name, error)
        assert calls == 1 and asked == ["http://127.0.0.1:1/v1"] * 2, (name, calls, asked)


def test_a_retry_is_refused_when_the_server_by_then_does_not_answer_200():
    for name, error, calls, asked in _retry_case(_RETRY_SPEC, None):
        assert type(error) is agent_server.InfrastructureError, (name, error)
        assert calls == 1 and asked == ["http://127.0.0.1:1/v1"] * 2, (name, calls, asked)  # and nothing is launched


def test_a_retry_is_made_when_the_server_still_lists_the_model():
    for name, error, calls, asked in _retry_case(_RETRY_SPEC, _lists(True, "big")):
        assert error is None and calls == 2 and asked == ["http://127.0.0.1:1/v1"] * 2, (name, error, calls, asked)


def test_an_ollama_model_is_retried_without_asking_a_server():
    for name, error, calls, asked in _retry_case("ollama:big", None):
        assert error is None and calls == 2 and asked == [], (name, error, calls, asked)


def test_a_refused_retry_is_traced_and_counted_but_is_no_lost_lap():
    from agent_loop import trace
    for role, counted in (("worker", {}), ("escalation", {"escalate": 1})):
        def invoke(msg):
            raise _Unavailable(503)
        events, spent = [], trace.start_count()
        with mock.patch.dict(agent_nodes.CONFIG["models"], {role: _RETRY_SPEC}), \
                mock.patch.object(trace, "RETRY_WAIT", 0), \
                mock.patch.object(trace, "is_repeat_abort", lambda exc: True), \
                mock.patch.object(trace, "emit", lambda event, **fields: events.append(event)), \
                mock.patch.object(agent_nodes.SERVER, "_answers", lambda url: _lists(True, "other")):
            _fails_with(agent_server.WrongModelError,
                        lambda: trace.llm_call(role, SimpleNamespace(invoke=invoke), "p"))
        assert events == ["llm_start", "llm_retry", "llm_error"], (role, events)
        assert {k: v["calls"] for k, v in spent.items()} == counted, (role, spent)


def test_no_server_is_asked_before_a_retry_past_the_attempts_deadline():
    from agent_loop import deadline, trace
    now, asked = [100.0], []

    def invoke(msg):
        raise _Unavailable(503)
    with mock.patch.dict(agent_nodes.CONFIG["models"], {"worker": _RETRY_SPEC}), \
            mock.patch.object(deadline, "_clock", lambda: now[0]), \
            mock.patch.object(trace.time, "sleep", lambda s: now.__setitem__(0, 200.0)), \
            mock.patch.object(agent_nodes.SERVER, "_answers", lambda url: asked.append(url)), deadline.until(150.0):
        _fails_with(deadline.AttemptTimeout,
                    lambda: trace.llm_call("worker", SimpleNamespace(invoke=invoke), "p"))
    assert asked == [], asked


class _PolyStrata:
    """A stand-in on 127.0.0.1 that acts like PolyStrata. With `crash`, the first chat request gets 503 and the engine
    is dead: the list is `dead` until the next chat request, which restarts it, answers, and lists `after`."""

    def __init__(self, crash=True, loaded=True, after=("big",), dead=(), reply=GOOD, status_after=200):
        import http.server
        import json
        import threading
        self.seen, self.chats = [], 0  # the requests in order, and the chat requests
        owner = self
        self.data = [{"id": "big"}] if loaded else list(dead)

        class Handler(http.server.BaseHTTPRequestHandler):
            def _send(self, status, obj):
                body = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                owner.seen.append("list")
                self._send(status_after if "answer" in owner.seen else 200, {"object": "list", "data": owner.data})

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                owner.chats += 1
                if crash and owner.chats == 1:
                    owner.data = list(dead)
                    owner.seen.append("crash")
                    return self._send(503, {"error": "engine died"})
                owner.data = [m if isinstance(m, dict) else {"id": m} for m in after]
                owner.seen.append("answer")
                message = {"role": "assistant", "content": reply}
                self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": "big",
                                 "choices": [{"index": 0, "finish_reason": "stop", "message": message}]})

            def log_message(self, *args):
                pass

        self.httpd = _ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, args=(0.05,), daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class _Chat:
    """A model that really posts to the stand-in; HTTP errors carry their status, as the openai client's do."""

    def __init__(self, url):
        self.url = url

    def invoke(self, msg):
        import httpx
        with httpx.Client(trust_env=False) as client:
            response = client.post(self.url + "/chat/completions", json={"messages": [msg]}, timeout=30)
        if response.status_code != 200:
            raise _Unavailable(response.status_code)
        return SimpleNamespace(content=response.json()["choices"][0]["message"]["content"], usage_metadata={})


def _polystrata_call(role, fake, settings=None, slash=""):
    """The node of `role` against `fake`; returns (state update or None, error or None, trace events)."""
    from agent_loop import server as server_mod, trace
    node, state = {"worker": (agent_nodes.worker, {"task": "t", "plan": "p"}),
                   "escalation": (agent_nodes.escalate, {"task": "t", "plan": "p"})}[role]
    install(escalation=GOOD)
    agent_nodes.MODELS[role] = _Chat(fake.url)
    events, out, error = [], None, None
    with mock.patch.dict(agent_nodes.CONFIG["models"], {role: _SPEC.format(url=fake.url + slash)}), \
            mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": settings}), \
            mock.patch.object(trace, "RETRY_WAIT", 0), \
            mock.patch.object(trace, "emit", lambda event, **fields: events.append(event)), \
            mock.patch.object(agent_nodes, "unload_ollama_models", lambda: []), \
            mock.patch.object(agent_nodes.SERVER, "_launch", lambda *a: events.append("launched")), \
            mock.patch.object(agent_nodes.SERVER, "_stop", lambda proc: events.append("stopped")), \
            mock.patch.object(agent_nodes.SERVER, "_answers", server_mod.answers):
        try:
            out = node(state)
        except agent_server.InfrastructureError as exc:
            error = exc
    return out, error, events


_IMAGE = {"id": "painter", "architecture": {"output_modalities": ["image"]}}


def test_a_retry_after_an_engine_crash_recovers_and_its_answer_is_checked():
    for role in ("worker", "escalation"):
        for settings in ((None,) if role == "worker" else (None, _SETTINGS)):
            for dead in ((), (_IMAGE,)):
                with _PolyStrata(dead=dead) as fake:
                    out, error, events = _polystrata_call(role, fake, settings)
                assert error is None and out["work"] == GOOD.strip(), (role, settings, dead, error, out)
                assert fake.seen == ["list", "crash", "list", "answer", "list"], (role, settings, dead, fake.seen)
                assert events == ["llm_start", "llm_retry", "llm_end"], (role, events)


def test_an_answer_the_list_does_not_confirm_is_thrown_away():
    wrong, infra = agent_server.WrongModelError, agent_server.InfrastructureError
    cases = {"another model": (dict(after=("other",)), wrong), "still empty": (dict(after=()), infra),
             "only an image model": (dict(after=(_IMAGE,)), infra), "unreadable": (dict(after=({"id": 1},)), wrong),
             "no HTTP 200": (dict(status_after=500), infra)}
    for name, (kwargs, expected) in cases.items():
        for role in ("worker", "escalation"):
            for crash in (True, False):
                with _PolyStrata(crash=crash, loaded=crash, **kwargs) as fake:
                    out, error, events = _polystrata_call(role, fake)
                assert out is None and type(error) is expected, (name, role, crash, out, error)
                assert events == ["llm_start"] + ["llm_retry"] * crash + ["llm_error"], (name, role, crash, events)
                assert fake.seen[-2:] == ["answer", "list"], (name, role, crash, fake.seen)


def test_a_first_call_with_nothing_loaded_goes_out_and_a_confirmed_one_asks_once():
    for role in ("worker", "escalation"):
        for settings in (None, _SETTINGS):
            for loaded, dead, seen in ((False, (), ["list", "answer", "list"]),
                                       (False, (_IMAGE,), ["list", "answer", "list"]),
                                       (True, (), ["list", "answer"])):
                with _PolyStrata(crash=False, loaded=loaded, dead=dead) as fake:
                    out, error, events = _polystrata_call(role, fake, settings)
                assert error is None and out["work"] == GOOD.strip(), (role, loaded, error)
                assert fake.seen == seen and events == ["llm_start", "llm_end"], (role, loaded, fake.seen, events)


def test_an_unreadable_list_is_refused_before_any_call():
    for role in ("worker", "escalation"):
        with _PolyStrata(crash=False, loaded=False, dead=({"name": "big"},)) as fake:
            out, error, _ = _polystrata_call(role, fake)
        assert out is None and type(error) is agent_server.WrongModelError, (role, out, error)
        assert fake.seen == ["list"], (role, fake.seen)


def test_a_model_entry_counts_as_text_unless_it_declares_other_outputs_only():
    both = {"id": "big", "architecture": {"output_modalities": ["image", "text"]}}
    for entry, expected in ((both, True), ({"id": "big", "architecture": {}}, True),
                            ({"id": "big", "architecture": None}, True), (_IMAGE, False)):
        with _PolyStrata(crash=False, loaded=False, dead=(entry,)) as fake:
            assert agent_server.answers(fake.url).ids == (["big"] if expected else []), entry
    for dead in (({"name": "big"},), (_IMAGE, "big")):  # an entry without an id: the list is not read
        with _PolyStrata(crash=False, loaded=False, dead=dead) as fake:
            assert agent_server.answers(fake.url).ids is None, dead
    with _PolyStrata(crash=False, loaded=False, dead=({"id": "big"}, {"name": "x"})) as fake:
        assert agent_server.answers(fake.url).ids == ["big"]


def test_a_server_the_loop_started_with_nothing_loaded_is_ready():
    fake = _FakeModelServer(models=[])
    stops, procs = [], []

    def launcher(argv, log_path):
        fake.start()
        procs.append(_FakeProc())
        return procs[-1]
    try:
        server = _escalation_server(fake, launcher=launcher, stops=stops)
        spec = _SPEC.format(url=fake.url)
        assert server.ensure_up(spec, _SETTINGS) is False
        assert server.ensure_up(spec, _SETTINGS) is False  # running and empty: neither stopped nor restarted
        assert len(procs) == 1 and stops == [] and server.proc is procs[0], (procs, stops)
    finally:
        fake.close()


def test_an_eval_attempt_recovers_from_an_engine_crash():
    from agent_loop import server as server_mod
    for role in ("worker", "escalation"):
        tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
        good = _eval_tasks(tmp)[1]
        install(code=BROKEN if role == "escalation" else GOOD, escalation=GOOD)
        with _PolyStrata() as fake:
            agent_nodes.MODELS[role] = _Chat(fake.url)
            with mock.patch.dict(agent_nodes.CONFIG["models"], {role: _SPEC.format(url=fake.url)}), \
                    mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": None}), \
                    mock.patch.object(agent_nodes, "unload_ollama_models", lambda: []), \
                    mock.patch.object(agent_nodes.SERVER, "_answers", server_mod.answers), _no_wait():
                report, _ = evals.run_eval([good], 1, "model", out_root=tmp / "out", progress=lambda m: None)
        assert report["finished"] is True and report["results"][0]["result"] == "approved", (role, report)


def test_unreachable_servers_leaves_a_server_with_nothing_loaded_to_the_call():
    with _PolyStrata(loaded=False) as fake:
        assert evals.unreachable_servers({"worker": _SPEC.format(url=fake.url)}, None) == ([], [])


def test_an_address_with_trailing_slashes_is_checked_without_them():
    for slash in ("/", "//"):
        for settings in (None, _SETTINGS):
            with _PolyStrata(crash=False) as fake:
                out, error, _ = _polystrata_call("escalation", fake, settings, slash)
                assert evals.unreachable_servers({"worker": _SPEC.format(url=fake.url + slash)}, None) == ([], [])
                assert agent_server.base_url_of(_SPEC.format(url=fake.url + slash)) == fake.url
            assert error is None and out["work"] == GOOD.strip(), (slash, settings, error)


def test_check_served_refuses_an_address_off_this_machine_without_asking_it():
    asked = []
    server = agent_server.EscalationServer(answers=lambda url: asked.append(url))
    _fails_with(ValueError, lambda: server.check_served("escalation", "openai:m@http://192.0.2.1:8080/v1"))
    assert asked == [], asked


def test_a_model_list_counts_only_with_http_200():
    for status, body in ((201, None), (206, None), (204, b"")):
        fake = _FakeModelServer(statuses=[status], body=body)
        fake.start()
        try:
            assert agent_server.answers(fake.url) is None, status
            assert fake.asked == ["/v1/models"], (status, fake.asked)
        finally:
            fake.close()


def _after_check_call(role, replies, model, model_of=None):
    """One unconfirmed llm_call of an openai: model whose server gives `replies` in turn; returns (the error, events,
    the tokens counted)."""
    from agent_loop import trace
    events, spent, replies, error = [], trace.start_count(), iter(replies), None
    with mock.patch.dict(agent_nodes.CONFIG["models"], {model_of or role: _RETRY_SPEC}), _no_wait(), \
            mock.patch.object(trace, "emit", lambda event, **fields: events.append(event)), \
            mock.patch.object(agent_nodes.SERVER, "_answers", lambda url: next(replies)):
        try:
            trace.llm_call(role, model, "p", model_of=model_of, confirmed=False)
        except Exception as exc:
            error = exc
    return error, events, spent


def test_a_reflection_is_checked_against_the_workers_model():
    for steps, replies, retried in (((GOOD,), [_lists(True, "other")], []),
                                    ((_Unavailable(503), GOOD), [_lists(True, "other")], ["llm_retry"])):
        model = _ScriptLLM(*steps)
        error, events, _ = _after_check_call("reflect", replies, model, model_of="worker")
        assert type(error) is agent_server.WrongModelError, (retried, error)
        assert events == ["llm_start"] + retried + ["llm_error"] and model.calls == 1, (events, model.calls)


def test_an_answer_thrown_away_after_the_check_still_counts_its_call_and_tokens():
    for role, name in (("worker", "worker"), ("escalation", "escalate")):
        for reply, expected in ((_lists(True, "other"), agent_server.WrongModelError),
                                (_lists(True), agent_server.InfrastructureError),
                                (None, agent_server.InfrastructureError)):
            error, events, spent = _after_check_call(role, [reply], _ScriptLLM(GOOD))
            assert type(error) is expected and events == ["llm_start", "llm_error"], (role, error, events)
            assert spent == {name: {"input": 10, "output": 5, "total": 15, "calls": 1}}, (role, spent)


def test_an_answer_whose_check_the_attempts_limit_cuts_still_counts_its_call_and_tokens():
    from agent_loop import deadline
    for role, name in (("worker", "worker"), ("escalation", "escalate")):
        now = [100.0]
        model = _ScriptLLM(lambda: now.__setitem__(0, 200.0) or GOOD)
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(150.0):
            error, events, spent = _after_check_call(role, [], model)
        assert type(error) is deadline.AttemptTimeout and events == ["llm_start", "llm_error"], (error, events)
        assert spent == {name: {"input": 10, "output": 5, "total": 15, "calls": 1}}, (role, spent)


def test_a_list_still_empty_after_the_answer_errors_that_attempt_only():
    for role in ("worker", "escalation"):
        tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
        good = _eval_tasks(tmp)[1]
        install(code=BROKEN if role == "escalation" else GOOD, escalation=GOOD)
        replies = iter([_lists(True), _lists(True)])  # before and after the first attempt's call
        with mock.patch.dict(agent_nodes.CONFIG["models"], {role: _RETRY_SPEC}), \
                mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": None}), \
                mock.patch.object(agent_nodes, "unload_ollama_models", lambda: []), \
                mock.patch.object(agent_nodes.SERVER, "_answers", lambda url: next(replies, _lists(True, "big"))):
            report, _ = evals.run_eval([good], 2, "model", out_root=tmp / "out", progress=lambda m: None)
        first, second = report["results"]
        assert report["finished"] is True and first["result"] == "error", (role, report)
        assert first["error"].startswith("InfrastructureError: ") and second["result"] == "approved", (role, report)


def test_the_advice_for_another_model_survives_an_eval_reports_cut():
    spec = max((v for v in agent_nodes.CONFIG["models"].values() if v.startswith("openai:")), key=len)
    message = agent_server.wrong_model(_lists(True, *["x" * 80] * 5), "escalation", spec)
    cut = f"WrongModelError: {message}"[:300]
    for part in ("Stop it if it was already running with another model", "start command", "`escalation:` line match"):
        assert part in cut, (part, cut)


def test_config_local_yaml_is_layered_between_config_yaml_and_the_experiment_patch():
    from agent_loop import config
    folder = _SCRATCH / "local-layer"
    folder.mkdir()
    base, local, patch = folder / "config.yaml", folder / "config.local.yaml", folder / "patch.yaml"
    base.write_text("max_rejections: 3\ntest_timeout: 15\nnum_ctx: 4096\n", encoding="utf-8")
    patch.write_text("test_timeout: 99\n", encoding="utf-8")
    env = {"AGENT_LOOP_CONFIG": str(patch)}

    none = config.load_config(base, env={})
    assert none["local_config"] is False and none["escalation_server"] is None, none

    local.write_text("max_rejections: 5\ntest_timeout: 40\nescalation_server: {start: ['secret-path.bat']}\n",
                     encoding="utf-8")
    got = config.load_config(base, env=env)
    assert got["local_config"] is True
    assert got["max_rejections"] == 5, got            # local over config.yaml
    assert got["test_timeout"] == 99, got             # the experiment patch over local
    assert got["num_ctx"] == 4096, got                # untouched settings stay
    assert got["escalation_server"]["start"] == ["secret-path.bat"], got  # auto-start works with a patch
    assert got["override"] == "patch.yaml", got       # the patch name is still the only override recorded

    # the run report says the local file was loaded and nothing more: no contents, no path
    with mock.patch.dict(evals.CONFIG, {"local_config": True, "escalation_server": got["escalation_server"]}):
        report = evals.new_report("x", 1, None)
    assert report["config"]["local_config"] is True, report["config"]
    assert "secret-path" not in str(report) and "config.local" not in str(report), report


def test_no_local_config_flag_ignores_a_local_file_with_a_start_command():
    from agent_loop import config
    folder = _SCRATCH / "no-local-config"  # a temp folder: the repo's own config.local.yaml is never touched
    folder.mkdir()
    base, local = folder / "config.yaml", folder / "config.local.yaml"
    base.write_text("max_rejections: 3" + NL, encoding="utf-8")
    local.write_text("max_rejections: 5" + NL + "escalation_server: {start: ['would-start-a-server.bat']}" + NL,
                     encoding="utf-8")
    flag = config.NO_LOCAL_CONFIG_ENV

    off = config.load_config(base, env={flag: "1"})
    assert off["local_config"] is False and off["escalation_server"] is None, off
    assert off["max_rejections"] == 3, off                       # nothing from the local file got in

    for value in ("", "0", "true", "yes"):                       # only "1" turns it off, as with AGENT_LOOP_ALLOW_LOCAL
        on = config.load_config(base, env={flag: value})
        assert on["local_config"] is True and on["escalation_server"]["start"] == ["would-start-a-server.bat"], (value, on)
    assert config.load_config(base, env={})["local_config"] is True  # the file is read when the flag is absent

    with mock.patch.dict(os.environ, {flag: "1"}):               # env=None reads the process environment
        assert config.load_config(base)["escalation_server"] is None


def test_the_suite_runs_without_the_machine_local_config():
    from agent_loop import config
    assert os.environ.get(config.NO_LOCAL_CONFIG_ENV) == "1"
    # CONFIG is built when agent_loop is imported. With a config.local.yaml next to config.yaml (the
    # developer's PC) this fails unless the flag was set first.
    assert config.CONFIG["local_config"] is False and config.CONFIG["escalation_server"] is None, config.CONFIG["local_config"]


def test_every_load_of_the_shipped_config_in_the_suite_skips_the_local_file():
    # An explicit env dict bypasses the process environment, so each such call must carry the flag itself.
    # Read from the source, so it also fails in CI, where there is no config.local.yaml to expose a miss.
    needle = "load_config(" + "config.CONFIG_PATH"
    lines = pathlib.Path(__file__).read_text(encoding="utf-8").splitlines()
    calls = [(n, line) for n, line in enumerate(lines, 1) if needle in line and not line.lstrip().startswith("#")
             and "needle" not in line]
    assert len(calls) >= 5, calls  # the scan itself found the known calls
    missing = [n for n, line in calls if "_NO_LOCAL" not in line]
    assert not missing, f"load_config of the shipped config without the no-local flag on lines {missing}"


def test_escalation_starts_the_server_first_then_unloads_ollama_then_calls():
    from agent_loop.server import InfrastructureError
    events = []

    class Recorder:
        def invoke(self, _msg):
            events.append("call")
            return SimpleNamespace(content=GOOD, usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    class FakeServer:
        def __init__(self, fail=False):
            self.fail = fail

        def ensure_up(self, spec, settings):
            events.append(("server", spec, settings))
            if self.fail:
                raise InfrastructureError("did not answer")

        def shutdown(self):
            pass  # the stop after the call has its own test below

    spec, settings = "openai:big@http://127.0.0.1:8080/v1", {"start": ["x.bat"], "ready_timeout": 5}
    state = {"task": "is_palindrome", "plan": "1. Do it"}
    saved = agent_nodes.MODELS.get("escalation")
    try:
        agent_nodes.MODELS["escalation"] = Recorder()
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": spec}), \
                mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": settings}), \
                mock.patch.object(agent_nodes, "unload_ollama_models", lambda: events.append("unload") or []):
            with mock.patch.object(agent_nodes, "SERVER", FakeServer()):
                agent_nodes.escalate(state)
            assert events == [("server", spec, settings), "unload", "call"], events

            events.clear()  # a failed start stops the escalation before Ollama is touched or the model called
            with mock.patch.object(agent_nodes, "SERVER", FakeServer(fail=True)):
                try:
                    agent_nodes.escalate(state)
                    raise AssertionError("a failed start was ignored")
                except InfrastructureError:
                    pass
            assert events == [("server", spec, settings)], events
        events.clear()  # an Ollama escalation model never needs the server
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": "ollama:qwen3:8b"}), \
                mock.patch.object(agent_nodes, "SERVER", FakeServer(fail=True)):
            agent_nodes.escalate(state)
        assert events == ["call"], events
    finally:
        if saved is None:
            agent_nodes.MODELS.pop("escalation", None)
        else:
            agent_nodes.MODELS["escalation"] = saved


def test_escalate_stops_the_server_when_the_unload_raises():
    events = []

    class Recorder:
        def invoke(self, _msg):
            events.append("call")
            return SimpleNamespace(content=GOOD, usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    class FakeServer:
        def __init__(self, fail=False):
            self.fail = fail
            self.stops = 0

        def ensure_up(self, spec, settings):
            events.append(("server", spec, settings))
            if self.fail:
                raise InfrastructureError("did not answer")

        def shutdown(self):
            self.stops += 1

    def boom():
        raise RuntimeError("boom")

    spec, settings = "openai:big@http://127.0.0.1:8080/v1", {"start": ["x.bat"], "ready_timeout": 5}
    state = {"task": "is_palindrome", "plan": "1. Do it"}
    saved = agent_nodes.MODELS.get("escalation")
    try:
        agent_nodes.MODELS["escalation"] = Recorder()
        server = FakeServer()
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": spec}), \
                mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": settings}), \
                mock.patch.object(agent_nodes, "unload_ollama_models", boom), \
                mock.patch.object(agent_nodes, "SERVER", server):
            try:
                agent_nodes.escalate(state)
                raise AssertionError("the unload error was ignored")
            except RuntimeError:
                pass
        assert server.stops == 1, server.stops
        assert "call" not in events, events
    finally:
        if saved is None:
            agent_nodes.MODELS.pop("escalation", None)
        else:
            agent_nodes.MODELS["escalation"] = saved

def test_escalate_stops_the_server_when_its_start_raises():
    events = []

    class FakeServer:
        def __init__(self):
            self.stops = 0

        def ensure_up(self, spec, settings):
            events.append("server")
            raise RuntimeError("an unexpected error during the start")

        def shutdown(self):
            self.stops += 1

    spec, settings = "openai:big@http://127.0.0.1:8080/v1", {"start": ["x.bat"], "ready_timeout": 5}
    state = {"task": "is_palindrome", "plan": "1. Do it"}
    server = FakeServer()
    with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": spec}), \
            mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": settings}), \
            mock.patch.object(agent_nodes, "unload_ollama_models", lambda: events.append("unload") or []), \
            mock.patch.object(agent_nodes, "SERVER", server):
        try:
            agent_nodes.escalate(state)
            raise AssertionError("the start error was swallowed")
        except RuntimeError:
            pass
    assert server.stops == 1, server.stops
    assert events == ["server"], events  # nothing unloaded, no call made


def test_escalation_stops_the_server_after_the_call_so_ollama_gets_the_gpu_back():
    events = []

    class Recorder:
        def __init__(self, fail=False):
            self.fail = fail

        def invoke(self, _msg):
            events.append("call")
            if self.fail:
                raise ValueError("model broke")
            return SimpleNamespace(content=GOOD, usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    class FakeServer:
        def ensure_up(self, spec, settings):
            events.append("server")

        def shutdown(self):
            events.append("shutdown")

    spec, settings = "openai:big@http://127.0.0.1:8080/v1", {"start": ["x.bat"], "ready_timeout": 5}
    state = {"task": "is_palindrome", "plan": "1. Do it"}
    saved = agent_nodes.MODELS.get("escalation")
    try:
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": spec}), \
                mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": settings}), \
                mock.patch.object(agent_nodes, "unload_ollama_models", lambda: events.append("unload") or []), \
                mock.patch.object(agent_nodes, "SERVER", FakeServer()):
            agent_nodes.MODELS["escalation"] = Recorder()
            agent_nodes.escalate(state)
            assert events == ["server", "unload", "call", "shutdown"], events

            events.clear()  # a call that fails still gives the GPU back, and the error still reaches the caller
            agent_nodes.MODELS["escalation"] = Recorder(fail=True)
            try:
                agent_nodes.escalate(state)
                raise AssertionError("the failed call was swallowed")
            except ValueError:
                pass
            assert events == ["server", "unload", "call", "shutdown"], events

        events.clear()  # an Ollama escalation model never touches the server
        with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": "ollama:qwen3:8b"}), \
                mock.patch.object(agent_nodes, "SERVER", FakeServer()):
            agent_nodes.MODELS["escalation"] = Recorder()
            agent_nodes.escalate(state)
        assert events == ["call"], events
    finally:
        if saved is None:
            agent_nodes.MODELS.pop("escalation", None)
        else:
            agent_nodes.MODELS["escalation"] = saved


def _fake_ollama_ps(body):
    """An Ollama that answers GET /api/ps with `body`; returns (server, address)."""
    import http.server
    import json
    import threading
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = _HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_ollama_models_off_gpu_names_models_not_wholly_in_vram_and_fails_closed():
    import httpx
    from agent_loop import config
    server, host = _fake_ollama_ps({"models": [{"name": "gemma3:4b", "size": 100, "size_vram": 100},
                                               {"name": "qwen2.5-coder:7b", "size": 100, "size_vram": 4}]})
    try:
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": host}):
            assert config.ollama_models_off_gpu("qwen2.5-coder:7b") == ["qwen2.5-coder:7b"]
            assert config.ollama_models_off_gpu("gemma3:4b") == ["qwen2.5-coder:7b"]  # any model off the GPU counts
            try:  # the model that answered is not listed: nothing was checked, so it stops
                config.ollama_models_off_gpu("llama3:8b")
                raise AssertionError("a model missing from the list passed the check")
            except config.OffGpuError as exc:
                assert "llama3:8b" in str(exc), exc
    finally:
        server.shutdown()
        server.server_close()

    server, host = _fake_ollama_ps({"models": [{"name": "llama3:latest", "size": 5, "size_vram": 5}]})
    try:  # a model named without a tag is listed as :latest
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": host}):
            assert config.ollama_models_off_gpu("llama3") == []
    finally:
        server.shutdown()
        server.server_close()

    server, host = _fake_ollama_ps({"models": []})  # nothing loaded right after a call: cannot tell, so it stops
    try:
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": host}):
            try:
                config.ollama_models_off_gpu("gemma3:4b")
                raise AssertionError("an empty list passed the check")
            except config.OffGpuError:
                pass
    finally:
        server.shutdown()
        server.server_close()

    server, host = _fake_ollama_ps({"models": [{"name": "gemma3:4b"}]})  # no sizes: cannot tell, so it stops
    try:
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": host}):
            try:
                config.ollama_models_off_gpu("gemma3:4b")
                raise AssertionError("an answer without sizes passed the check")
            except config.OffGpuError:
                pass
    finally:
        server.shutdown()
        server.server_close()

    # Ollama down: a real connection that is reset
    with _resetting_port() as port, mock.patch.dict(os.environ, {"OLLAMA_HOST": f"http://127.0.0.1:{port}"}):
        try:
            config.ollama_models_off_gpu("gemma3:4b")
            raise AssertionError("an unanswered check passed")
        except config.OffGpuError:
            pass

    def refuse(*args, **kwargs):
        raise AssertionError("a request was made for a non-local Ollama")
    with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://192.0.2.1:11434"}), mock.patch.object(httpx, "Client", refuse):
        try:
            config.ollama_models_off_gpu("gemma3:4b")
            raise AssertionError("a non-local Ollama passed the check")
        except config.OffGpuError:
            pass

    with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://[::1:11434"}), mock.patch.object(httpx, "Client", refuse):
        try:  # a malformed address stops the run as an OffGpuError, not as a stray ValueError
            config.ollama_models_off_gpu("gemma3:4b")
            raise AssertionError("a malformed OLLAMA_HOST passed the check")
        except config.OffGpuError:
            pass
        assert config.unload_ollama_models() == []  # the unload shares the parsing and still never fails


def test_llm_call_stops_the_run_when_ollama_ran_the_model_on_the_cpu():
    from agent_loop import config, trace
    seen = []

    class Model:
        def invoke(self, _msg):
            return SimpleNamespace(content="ok", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    def checker(off):
        return lambda answered: seen.append(answered) or off

    models = {"worker": "ollama:qwen2.5-coder:7b", "escalation": "openai:big@http://127.0.0.1:8080/v1"}
    with mock.patch.dict(trace.CONFIG["models"], models):
        with mock.patch.dict(trace.CONFIG, {"ollama_gpu_only": True}):
            with mock.patch.object(trace, "ollama_models_off_gpu", checker(["qwen2.5-coder:7b"])):
                try:
                    trace.llm_call("worker", Model(), "p")
                    raise AssertionError("a CPU-run model did not stop the run")
                except config.OffGpuError as exc:
                    assert "qwen2.5-coder:7b" in str(exc), exc
                try:  # the reflection step answers with the worker's model: checked the same way
                    trace.llm_call("reflect", Model(), "p", model_of="worker")
                    raise AssertionError("the reflection step was not checked")
                except config.OffGpuError:
                    pass
            with mock.patch.object(trace, "ollama_models_off_gpu", checker([])):
                assert trace.llm_call("worker", Model(), "p").content == "ok"  # all in VRAM: goes on
            assert seen[-1] == "qwen2.5-coder:7b", seen  # the model that answered is the one looked for
            seen.clear()
            with mock.patch.object(trace, "ollama_models_off_gpu", checker(["x"])):
                trace.llm_call("escalation", Model(), "p")  # not an Ollama model: nothing to check
            assert seen == [], seen
        with mock.patch.dict(trace.CONFIG, {"ollama_gpu_only": False}), \
                mock.patch.object(trace, "ollama_models_off_gpu", checker(["x"])):
            trace.llm_call("worker", Model(), "p")  # the setting is off: nothing is checked
        assert seen == [], seen


def test_gpu_check_is_skipped_past_the_deadline():
    from agent_loop import config, deadline, trace
    now = [100.0]
    seen = []

    class Model:
        def invoke(self, _msg):
            return SimpleNamespace(content="ok", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    models = {"worker": "ollama:qwen2.5-coder:7b"}
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with mock.patch.dict(trace.CONFIG["models"], models):
            with mock.patch.dict(trace.CONFIG, {"ollama_gpu_only": True}):
                with mock.patch.object(trace, "ollama_models_off_gpu",
                                       lambda answered: seen.append(answered) or ["qwen2.5-coder:7b"]):
                    with deadline.until(100):  # the deadline has arrived: the check is skipped
                        assert trace.llm_call("worker", Model(), "p").content == "ok"
                    assert seen == [], seen
                    with deadline.until(130):  # time left: the check still runs
                        try:
                            trace.llm_call("worker", Model(), "p")
                            raise AssertionError("a CPU-run model was not checked while time was left")
                        except config.OffGpuError:
                            pass


def test_gpu_check_request_is_cut_to_the_time_left():
    from agent_loop import config, deadline
    import httpx, os
    now = [100.0]
    timeouts = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            timeouts.append(kwargs["timeout"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, *args, **kwargs):
            class Response:
                def raise_for_status(self):
                    return self

                def json(self):
                    return {"models": [{"name": "m:latest", "size": 1, "size_vram": 1}]}
            return Response()

    with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}), \
            mock.patch.object(httpx, "Client", FakeClient), \
            mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(102):  # two seconds left: the request is cut to that
            assert config.ollama_models_off_gpu("m") == []
        assert timeouts == [2], timeouts
        assert config.ollama_models_off_gpu("m") == []  # no deadline: the full five seconds
        assert timeouts == [2, 5], timeouts


def test_gpu_check_cut_by_the_deadline_is_a_timeout_not_off_gpu():
    from agent_loop import config, deadline
    import httpx, os
    now = [100.0]

    class SlowClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, *args, **kwargs):
            now[0] = 103.0
            raise httpx.ReadTimeout("slow")

    with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}), \
            mock.patch.object(httpx, "Client", SlowClient), \
            mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(102):  # the check is cut past the deadline: a timeout, not OffGpuError
            try:
                config.ollama_models_off_gpu("m")
                raise AssertionError("the cut GPU check did not raise")
            except deadline.AttemptTimeout:
                pass
        now[0] = 100.0
        with deadline.until(130):  # time was left when the check failed: OffGpuError as before
            try:
                config.ollama_models_off_gpu("m")
                raise AssertionError("the failed GPU check did not raise")
            except config.OffGpuError:
                pass

def test_gpu_check_timing_out_a_moment_before_the_deadline_is_a_timeout_not_off_gpu():
    from agent_loop import config, deadline
    import httpx, os
    now = [98.0]
    raised = []

    class FailingClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, *args, **kwargs):
            now[0] = 99.99  # the socket gave up a moment before the clock reached the deadline
            raise raised[-1]

    cases = (("a timeout on the cut request", 100, httpx.ReadTimeout("slow"), deadline.AttemptTimeout),
             ("a refused connection on the cut request", 100, httpx.ConnectError("refused"), config.OffGpuError),
             ("a timeout on the full five seconds", 130, httpx.ReadTimeout("slow"), config.OffGpuError))
    with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}), \
            mock.patch.object(httpx, "Client", FailingClient), \
            mock.patch.object(deadline, "_clock", lambda: now[0]):
        for name, at, error, want in cases:
            now[0] = 98.0
            raised.append(error)
            with deadline.until(at):
                try:
                    config.ollama_models_off_gpu("m")
                    raise AssertionError(f"{name}: the failed GPU check did not raise")
                except (deadline.AttemptTimeout, config.OffGpuError) as exc:
                    assert type(exc) is want, (name, type(exc).__name__, str(exc))


def test_gpu_check_cut_by_the_deadline_keeps_the_calls_tokens():
    from agent_loop import deadline, trace
    now = [100.0]
    events = []

    class Model:
        def invoke(self, _msg):
            return SimpleNamespace(content="ok", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    def cut(answered):
        raise deadline.AttemptTimeout("cut")

    models = {"worker": "ollama:qwen2.5-coder:7b"}
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with mock.patch.dict(trace.CONFIG["models"], models):
            with mock.patch.dict(trace.CONFIG, {"ollama_gpu_only": True}):
                with mock.patch.object(trace, "ollama_models_off_gpu", cut):
                    with mock.patch.object(trace, "emit", lambda name, **kw: events.append(name)):
                        with deadline.until(130):
                            count = trace.start_count()
                            try:
                                trace.llm_call("worker", Model(), "p")
                                raise AssertionError("the cut GPU check did not raise")
                            except deadline.AttemptTimeout:
                                pass
    assert count["worker"]["total"] == 2, count
    assert count["worker"]["calls"] == 1, count
    assert "llm_error" in events, events


def test_run_eval_stops_at_once_when_a_model_ran_on_the_cpu_and_keeps_the_report():
    import json, pathlib, tempfile
    from agent_loop import config, trace
    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    files = _eval_tasks(tmp)[1:]                       # good.yaml only
    install()
    messages = []
    with mock.patch.dict(trace.CONFIG, {"ollama_gpu_only": True}), \
            mock.patch.dict(trace.CONFIG["models"], {"lead": "ollama:gemma3:4b"}), \
            mock.patch.object(trace, "ollama_models_off_gpu", lambda answered: ["gemma3:4b", str(pathlib.Path.home())]):
        try:
            evals.run_eval(files, 3, "cpu", out_root=tmp / "out", progress=messages.append)
            raise AssertionError("the eval went on with a model on the CPU")
        except config.OffGpuError:
            pass
    assert len(messages) == 1 and messages[0].startswith("stopped: ") and "gemma3:4b" in messages[0], messages
    reports = list((tmp / "out").glob("cpu-*.json"))
    assert len(reports) == 1, reports
    saved = json.loads(reports[0].read_text(encoding="utf-8"))
    assert saved["results"] == [] and saved["finished"] is False, saved  # no attempt counted, none ran after
    assert "gemma3:4b" in saved["stopped"] and "CPU" in saved["stopped"], saved  # the report says why it stopped
    home = str(pathlib.Path.home())
    assert home not in saved["stopped"] and home not in messages[0], (saved, messages)  # both scrubbed


def test_stop_tree_waits_until_every_process_of_the_server_has_exited():
    from agent_loop import server as server_mod
    log, now = [], [0.0]

    class Proc:
        pid = 10
        returncode = None

        def poll(self):  # POSIX reaps with poll, last
            log.append("root gone")

    def sleep(seconds):
        now[0] += seconds

    def exit_code(proc, posix):  # the root exits once it was signalled; checking it never reaps
        return 0 if "kill" in log else None

    def group_alive(pgid):
        log.append(("group?", pgid))
        return now[0] < 1.0

    # every process helper is a fake on both paths: nothing here may list or signal a real process
    fakes = dict(group_alive=group_alive,
                 posix_descendants=lambda pid: [], pid_alive=lambda pid: False, kill=lambda *a: log.append("kill"),
                 sleep=sleep, clock=lambda: now[0], exit_code=exit_code, warn=lambda m: log.append(("warn", m)))
    # the group is still running a moment after the root is gone
    log.clear(); now[0] = 0.0
    with mock.patch.object(server_mod.subprocess, "run", lambda *a, **k: log.append("kill")), \
            mock.patch.object(server_mod, "_signal_group", lambda *a: log.append("kill")):
        server_mod.stop_tree(Proc(), posix=True, **fakes)
    assert log[0] == "kill" and log.count("root gone") == 1, (log)
    assert log[-1] == "root gone", log  # POSIX reaps last
    assert 1.0 <= now[0] < 2.0, (now)  # it waited for the tree, and stopped waiting once it had exited
    checks = [e for e in log[1:] if isinstance(e, tuple)]
    assert checks and checks[-1][0] in ("group?",) and not any(e[0] == "warn" for e in checks), (log)

    log.clear(); now[0] = 0.0  # a tree that never exits: the wait ends at EXIT_WAIT, it does not hang
    with mock.patch.object(server_mod.subprocess, "run", lambda *a, **k: log.append("kill")), \
            mock.patch.object(server_mod, "_signal_group", lambda *a: log.append("kill")):
        server_mod.stop_tree(Proc(), posix=True, **dict(fakes, group_alive=lambda pgid: True))
    assert server_mod.EXIT_WAIT + 10 <= now[0] < server_mod.EXIT_WAIT + 11, (now)  # 10 s more after SIGKILL


class _FakeJobs:
    """Stands in for server._JOBS: `counts` are the answers of successive active-process queries."""

    def __init__(self, counts=(0,), terminated=True, handle=77, resumed=True):
        self.counts, self.terminated, self.handle = list(counts), terminated, handle
        self.resumed, self.log = resumed, []
        self.create_error = self.resume_error = None  # raised by `create` or `resume` when set

    def create(self, proc):
        self.log.append(("create", proc.pid))
        if self.create_error:
            raise self.create_error
        return self.handle

    def resume(self, proc):
        self.log.append(("resume", proc.pid))
        if self.resume_error:
            raise self.resume_error
        return self.resumed

    def terminate(self, job):
        self.log.append(("terminate", job))
        return self.terminated

    def active(self, job):
        self.log.append(("active", job))
        return self.counts.pop(0) if len(self.counts) > 1 else self.counts[0]

    def close(self, job):
        self.log.append(("close", job))


def _stop_windows(jobs, code, job=77):
    """Stop a fake launcher (exit code `code`) on Windows twice; returns what was run, waited for and warned."""
    from agent_loop import server as server_mod
    now, ran, waited, warnings = [0.0], [], [], []

    class Proc:
        pid = 10

        def poll(self):
            return code

        def wait(self, timeout=None):
            waited.append(timeout)

    proc = Proc()
    proc.job = job

    def stop():
        server_mod.stop_tree(proc, posix=False, jobs=jobs, warn=warnings.append,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    with mock.patch.object(server_mod.subprocess, "run", lambda argv, **k: ran.append(argv)):
        stop()
        first = (list(ran), len(jobs.log), len(waited), len(warnings))
        stop()  # a second stop is harmless
    assert (ran, len(jobs.log), len(waited), len(warnings)) == first, (ran, jobs.log, waited, warnings)
    return ran, waited, warnings, now[0]


def test_stop_tree_on_windows_terminates_the_job_and_waits_until_it_is_empty():
    for code in (None, 0, 1):  # running, exited, failed: the job holds what the launcher started either way
        jobs = _FakeJobs(counts=(2, 1, 0))
        ran, waited, warnings, now = _stop_windows(jobs, code)
        assert jobs.log == [("terminate", 77), *[("active", 77)] * 3, ("close", 77)], (code, jobs.log)
        assert ran == [] and warnings == [] and len(waited) == (code is None), (code, ran, warnings, waited)
        assert 0 < now < 1, (code, now)


def test_stop_tree_on_windows_bounds_the_wait_for_the_job_and_still_closes_it():
    from agent_loop import server as server_mod
    for name, counts, warned, low, high in [("empty at once", (0,), None, 0, 0),
                                            ("never empty", (1,), "still running", server_mod.EXIT_WAIT,
                                             server_mod.EXIT_WAIT + 1),
                                            ("query fails", (None,), "could not count", 0, 0)]:
        jobs = _FakeJobs(counts=counts)
        ran, _, warnings, now = _stop_windows(jobs, 0)
        assert jobs.log[-1] == ("close", 77) and ran == [], (name, jobs.log[-3:], ran)
        assert low <= now <= high, (name, now)
        assert (warnings == []) if warned is None else (len(warnings) == 1 and warned in warnings[0]), (name, warnings)


def test_stop_tree_on_windows_warns_with_the_wait_it_really_had():
    from agent_loop import server as server_mod
    now, warnings = [0.0], []

    class SlowJobs(_FakeJobs):
        def terminate(self, job):
            now[0] += 14.0  # terminating the job used 14 s of the 20 s stop budget
            return super().terminate(job)

    class Proc:
        pid = 10
        job = 77

        def poll(self):
            return 0

        def wait(self, timeout=None):
            pass

    server_mod.stop_tree(Proc(), posix=False, jobs=SlowJobs(counts=(1,)), warn=warnings.append,
                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    assert len(warnings) == 1 and "still running 6 s after the stop" in warnings[0], warnings
    assert now[0] == server_mod.STOP_BUDGET, now[0]


def test_stop_tree_on_windows_without_a_usable_job_stops_only_a_running_launcher_with_its_tree():
    for name, job, code, expected in [("no job, running", None, None, [["taskkill", "/F", "/T", "/PID", "10"]]),
                                      ("no job, exited", None, 0, []),
                                      ("terminate fails, running", 77, None, [["taskkill", "/F", "/T", "/PID", "10"]]),
                                      ("terminate fails, exited", 77, 1, [])]:
        jobs = _FakeJobs(terminated=False)
        ran, _, warnings, now = _stop_windows(jobs, code, job=job)
        assert ran == expected and len(warnings) == 1 and now == 0.0, (name, ran, warnings, now)
        assert jobs.log == ([] if job is None else [("terminate", 77), ("close", 77)]), (name, jobs.log)


def test_launch_on_windows_starts_the_launcher_suspended_and_resumes_it_inside_its_job():
    from agent_loop import server as server_mod

    class Proc:
        pid = 10

        def __init__(self, *a, **kw):
            self.kwargs = kw
            self.killed = False

        kill_error = None

        def kill(self):
            self.killed = True
            if self.kill_error:
                raise self.kill_error

    stopped = [("create", 10), ("resume", 10), ("terminate", 77), ("close", 77)]
    cases = [
        ("in a job", 77, True, [("create", 10), ("resume", 10)], 0, None, {}),
        ("no job", None, True, [("create", 10), ("resume", 10)], 1, None, {}),
        ("resume fails", 77, False, stopped, 0, OSError, {}),
        ("resume fails, no job", None, False, [("create", 10), ("resume", 10)], 1, OSError, {}),
        ("Ctrl+C while the job is made", 77, True, [("create", 10)], 0, KeyboardInterrupt,
         {"create_error": KeyboardInterrupt()}),
        ("Ctrl+C while the launcher resumes", 77, True, stopped, 0, KeyboardInterrupt,
         {"resume_error": KeyboardInterrupt()}),
        ("kill fails after resume fails", 77, False, stopped, 0, OSError, {"kill_error": OSError("gone")}),
    ]
    for name, handle, resumed, want_log, warned, raises, errors in cases:
        jobs, warnings, made = _FakeJobs(handle=handle, resumed=resumed), [], []
        jobs.create_error, jobs.resume_error = errors.get("create_error"), errors.get("resume_error")

        def popen(*a, **kw):
            proc = Proc(*a, **kw)
            proc.kill_error = errors.get("kill_error")
            made.append(proc)
            return proc

        with mock.patch.object(server_mod.subprocess, "Popen", popen), \
                mock.patch.object(server_mod.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, create=True), \
                mock.patch.object(server_mod, "_warn", warnings.append), \
                mock.patch.object(server_mod.os, "name", "nt"):
            if raises:
                try:
                    server_mod.launch(["x"], _SCRATCH / "fake-launch.log", jobs=jobs)
                except raises as exc:
                    assert "gone" not in str(exc), f"{name}: the error of kill replaced the original"
                else:
                    assert False, f"{name}: expected {raises.__name__}"
            else:
                server_mod.launch(["x"], _SCRATCH / "fake-launch.log", jobs=jobs)
        proc = made[0]
        creationflags = proc.kwargs["creationflags"]
        assert creationflags & 4, f"{name}: not suspended (flags={creationflags})"
        assert creationflags & 512, f"{name}: not a new process group (flags={creationflags})"
        assert jobs.log == want_log, f"{name}: log={jobs.log}"
        if raises:
            assert proc.killed, f"{name}: launcher was not killed"
            assert len(warnings) == warned, f"{name}: warnings={warnings}"
        else:
            assert proc.job == handle, f"{name}: job={proc.job}"
            assert not proc.killed, f"{name}: launcher was killed"
            assert len(warnings) == warned, f"{name}: warnings={warnings}"


def test_the_job_calls_report_failure_instead_of_raising():
    from agent_loop import server as server_mod

    class Proc:
        _handle = 5

    def boom(*args):
        raise OSError("boom")

    def dll(**overrides):
        closed = []

        def query(job, info_class, info, size, returned):
            info._obj.ActiveProcesses = 3
            return 1
        calls = dict(CreateJobObjectW=lambda *a: 77, AssignProcessToJobObject=lambda *a: 1,
                     TerminateJobObject=lambda *a: 1, QueryInformationJobObject=query,
                     CloseHandle=lambda job: closed.append(job) or 1)
        fake = SimpleNamespace(**{**calls, **overrides})
        return server_mod._WinJobs(lambda: fake), closed

    for name, overrides, proc, handle, closed_after in [
            ("works", {}, Proc(), 77, []),
            ("create fails", {"CreateJobObjectW": lambda *a: None}, Proc(), None, []),
            ("assign fails", {"AssignProcessToJobObject": lambda *a: 0}, Proc(), None, [77]),
            ("assign raises", {"AssignProcessToJobObject": boom}, Proc(), None, [77]),
            ("no process handle", {}, object(), None, [77])]:
        jobs, closed = dll(**overrides)
        assert jobs.create(proc) == handle and closed == closed_after, (name, closed)

    def interrupted(*args):
        raise KeyboardInterrupt()
    jobs, closed = dll(AssignProcessToJobObject=interrupted)
    try:
        jobs.create(Proc())
    except KeyboardInterrupt:
        pass
    else:
        assert False, "the interrupt was swallowed"
    assert closed == [77], closed  # the job handle is closed, not leaked

    jobs, closed = dll()
    assert jobs.terminate(77) is True and jobs.active(77) == 3
    jobs.close(77)
    assert closed == [77], closed
    for bad in (lambda *a: 0, boom):
        jobs, _ = dll(TerminateJobObject=bad, QueryInformationJobObject=bad, CloseHandle=bad)
        assert jobs.terminate(77) is False and jobs.active(77) is None
        jobs.close(77)
    unloadable = server_mod._WinJobs(boom)
    assert unloadable.create(Proc()) is None and unloadable.terminate(77) is False and unloadable.active(77) is None
    unloadable.close(77)


def test_stopping_the_server_never_raises_when_the_kill_or_the_warning_fails():
    import io
    from agent_loop import server as server_mod

    class Proc:
        pid = 10

        def poll(self):
            return None

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("x", timeout)

    for failure in (FileNotFoundError("taskkill"), subprocess.TimeoutExpired("taskkill", 30)):
        def no_taskkill(*args, _failure=failure, **kwargs):
            raise _failure
        with mock.patch.object(server_mod.subprocess, "run", no_taskkill):
            server_mod.stop_tree(Proc(), posix=False, jobs=_FakeJobs(), warn=lambda m: None)

    def denied(pid, sig):
        raise PermissionError("not ours")
    with mock.patch.object(server_mod.os, "killpg", denied, create=True):
        server_mod._signal_group(Proc(), 15)

    closed = io.StringIO()
    closed.close()
    with mock.patch.object(server_mod.sys, "stderr", closed):
        server_mod._warn("could not list the processes")


def test_signal_group_does_nothing_for_a_launcher_somebody_else_already_reaped():
    """A reaped launcher's pid (and so its group ID) may now belong to a stranger: never signal it."""
    from agent_loop import server as server_mod
    class NoReturncode:
        pid = 4242

    class Reaped:
        pid = 4242

        def __init__(self, returncode):
            self.returncode = returncode

    for name, proc, signalled in (
            ("reaped with status 0", Reaped(0), False),
            ("reaped by a signal", Reaped(-15), False),
            ("still running", Reaped(None), True),
            ("no returncode attribute", NoReturncode(), True)):
        killpg = mock.Mock()
        with mock.patch.object(server_mod.os, "killpg", killpg, create=True):
            server_mod._signal_group(proc, 15)
        assert killpg.call_count == (1 if signalled else 0), (name, killpg.call_args_list)
        if signalled:
            killpg.assert_called_once_with(4242, 15)


class _ExitedRoot:
    pid = 10

    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        raise AssertionError("an exited launcher is not waited for")


def test_stop_tree_stops_what_a_launcher_left_behind_on_posix_after_it_exited():
    from agent_loop import server as server_mod
    for code in (0, 1):
        now, signals = [0.0], []
        with mock.patch.object(server_mod, "_signal_group", lambda proc, sig: signals.append((proc.pid, sig))):
            server_mod.stop_tree(_ExitedRoot(code), posix=True, exit_code=lambda p, posix: p.poll(),
                                 group_alive=lambda pgid: now[0] < 0.5,
                                 sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        assert signals and signals[0] == (10, server_mod.signal.SIGTERM), (code, signals)
        assert now[0] >= 0.5, now


def test_stop_tree_stops_and_waits_for_a_posix_child_that_left_the_process_group():
    from agent_loop import server as server_mod
    now, sent, warnings = [0.0], [], []

    class Root:
        pid = 10
        code = None

        def poll(self):
            return self.code

    def group_signal(proc, sig):
        sent.append(("group", sig))
        proc.code = 0  # the launcher exits on SIGTERM
    with mock.patch.object(server_mod, "_signal_group", group_signal):
        server_mod.stop_tree(Root(), posix=True, exit_code=lambda p, posix: p.poll(),
                             posix_descendants=lambda pid: {11: "1", 12: "1"},
                             start_times=lambda pids: {p: "1" for p in pids},
                             kill=lambda pid, sig: sent.append((pid, sig)),
                             pid_alive=lambda pid: pid == 11 and now[0] < 0.75,  # still there for 3 ticks
                             group_alive=lambda pgid: False, warn=warnings.append,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    term = server_mod.signal.SIGTERM
    assert (11, term) in sent and (12, term) in sent and not warnings, (sent, warnings)
    assert now[0] >= 0.75, now  # it waited for the child outside the group

    now[0] = 0.0; warnings.clear()  # the listing fails: say so, fall back to the group
    with mock.patch.object(server_mod, "_signal_group", group_signal):
        server_mod.stop_tree(Root(), posix=True, exit_code=lambda p, posix: p.poll(),
                             posix_descendants=lambda pid: None, kill=lambda p, s: 1 / 0,
                             group_alive=lambda pgid: False, warn=warnings.append,
                             sleep=lambda s: None, clock=lambda: now[0])
    assert len(warnings) == 1 and "could not list" in warnings[0], warnings


def test_a_launcher_that_exits_with_an_error_is_stopped_for_what_it_left_behind_before_the_error():
    from agent_loop.server import InfrastructureError
    fake = _FakeModelServer(statuses=[503])
    stops = []
    server = _escalation_server(fake, launcher=lambda a, p: _FakeProc(code=1), stops=stops)
    try:
        server.ensure_up(_SPEC.format(url=fake.url), _SETTINGS)
        raise AssertionError("a launcher that failed was accepted")
    except InfrastructureError as exc:
        assert "exited with code 1" in str(exc), exc
    finally:
        fake.close()
    assert len(stops) == 1 and server.proc is None, (stops, server.proc)


def test_escalation_server_stops_what_an_exited_launcher_left_before_it_starts_again():
    fake = _FakeModelServer()
    stops, procs = [], []

    def launcher(argv, log_path):
        procs.append(_FakeProc(code=0 if len(procs) == 0 else None))
        fake.start()
        return procs[-1]
    try:
        server = _escalation_server(fake, launcher=launcher, stops=stops)
        server.ensure_up(_SPEC.format(url=fake.url), _SETTINGS)
        fake.up = False  # the server went down while the launcher had exited with code 0
        server.ensure_up(_SPEC.format(url=fake.url), _SETTINGS)
    finally:
        fake.close()
    assert len(procs) == 2 and stops == [procs[0]], (procs, stops)  # the old launcher's tree was stopped first
    server.shutdown()


def test_escalation_server_waits_until_nothing_listens_after_it_stopped_it():
    from agent_loop import server as server_mod
    now, polls, warned = [0.0], [], []
    ports = iter([True, True, False])
    server = server_mod.EscalationServer(launch=None, stop=lambda proc: polls.append("stop"),
                                         answers=lambda url: polls.append("ask") or _lists(True, "m", "big"),
                                         port_open=lambda url: polls.append("port") or next(ports),
                                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    server.proc, server._base_url = _FakeProc(), "http://127.0.0.1:1/v1"
    server.shutdown()
    assert polls == ["stop", "port", "port", "port"], polls  # asked until the port closed, then no more
    # a server that never goes quiet: the wait ends at EXIT_WAIT and says so
    now[0], polls[:] = 0.0, []
    server = server_mod.EscalationServer(launch=None, stop=lambda proc: None, port_open=lambda url: True,
                                         answers=lambda url: _lists(True, "m", "big"),
                                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    server.proc, server._base_url = _FakeProc(), "http://127.0.0.1:1/v1"
    with mock.patch.object(server_mod, "_warn", warned.append):
        server.shutdown()
    assert server_mod.EXIT_WAIT <= now[0] < server_mod.EXIT_WAIT + 1 and len(warned) == 1, (now, warned)


def test_escalation_server_relaunches_once_the_old_server_closed_its_port_though_it_no_longer_answers():
    from agent_loop import server as server_mod
    launched, stops, now = [], [], [0.0]
    ports = iter([True, True, False, False, False])
    server = server_mod.EscalationServer(launch=lambda argv, path: launched.append(argv) or _FakeProc(),
                                         stop=lambda proc: stops.append(proc),
                                         answers=lambda url: _lists(launched, "m"), port_open=lambda url: next(ports),
                                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                                         log_path=_SCRATCH / "escalation-server.log", register=lambda f: None)
    old = _FakeProc(0)  # a launcher that exited
    server.proc = old
    server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 5})
    assert stops == [old], stops
    assert launched == [["x"]], launched
    assert now[0] > 0, now  # waited out the old server's port before relaunching
    server.shutdown()


def test_escalation_server_does_not_launch_onto_a_port_something_else_listens_on():
    from agent_loop.server import InfrastructureError
    fake, launched = _FakeModelServer(), []  # answers 503: not up, as far as the loop can tell
    spec = _SPEC.format(url=fake.url)
    try:
        server = _escalation_server(fake, launcher=lambda a, p: launched.append(a), stops=[],
                                    port_open=lambda url: True)
        server.ensure_up(spec, _SETTINGS)
        raise AssertionError("a busy port was launched onto")
    except InfrastructureError as exc:
        assert fake.url in str(exc) and "already listening" in str(exc), exc
    finally:
        fake.close()
    assert launched == [], launched


def test_stop_tree_after_sigterm_timed_out_lists_once_and_sends_sigkill_only_where_the_start_time_still_matches():
    from agent_loop import server as server_mod
    sent, listings, now = [], [], [0.0]  # from second 10 on, 12's start time differs: its PID is another process's then

    class Root:
        pid = 10

        def poll(self):
            return None  # the launcher never exits: every wait for it runs out

    def listing(pid):
        listings.append(now[0])
        return {11: "1", 12: "1"}
    with mock.patch.object(server_mod, "_signal_group", lambda proc, sig: sent.append(("group", sig))):
        server_mod.stop_tree(Root(), posix=True, exit_code=lambda p, posix: p.poll(),
                             posix_descendants=listing, kill=lambda p, sig: sent.append((p, sig)),
                             start_times=lambda pids: {p: "2" if p == 12 and now[0] >= 10 else "1" for p in pids},
                             pid_alive=lambda pid: False, group_alive=lambda pgid: False,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    assert (11, server_mod._SIGKILL) in sent and (12, server_mod._SIGKILL) not in sent, sent
    assert (12, server_mod.signal.SIGTERM) in sent, sent  # 12 got SIGTERM: its start time still matched then
    assert listings == [0.0], listings  # listed once, at second 0


def test_stop_tree_sends_sigkill_to_a_surviving_descendant_only_when_its_start_time_still_matches():
    from agent_loop import server as server_mod
    for name, at_walk, later, alive, killed in [("same process", "100", "100", True, True),
                                                ("PID reused", "100", "200", True, False),
                                                ("unreadable at the walk", None, None, True, False),
                                                ("readable only later", None, "100", True, False),
                                                ("unreadable later", "100", None, True, False),
                                                ("gone", "100", None, False, False)]:
        for root_exits in (True, False):
            now, sent, reads = [0.0], [], []
            proc = _UnreapedProc()

            def start_time(pid):
                reads.append(pid)
                return at_walk if len(reads) <= 1 else later  # the check before SIGTERM, then later
            with mock.patch.object(server_mod, "_signal_group", lambda p, sig: None):
                server_mod.stop_tree(proc, posix=True, posix_descendants=lambda pid: {11: at_walk},
                                     start_times=lambda pids: {p: start_time(p) for p in pids},
                                     exit_code=lambda p, posix: 0 if root_exits and now[0] > 0 else None,
                                     kill=lambda p, sig: sent.append((sig, now[0], "reap" in proc.log)),
                                     pid_alive=lambda pid: alive and not any(s == server_mod._SIGKILL
                                                                             for s, _, _ in sent),
                                     group_alive=lambda pgid: False,
                                     sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
            kills = [(t, reaped) for sig, t, reaped in sent if sig == server_mod._SIGKILL]
            assert len(kills) == int(killed), (name, root_exits, sent)
            assert alive or not root_exits or now[0] < 1, (name, now)  # nothing left: no wait
            assert all(t >= 10 and not reaped for t, reaped in kills), (name, root_exits, kills)  # after the grace
            assert sent[0][0] == server_mod.signal.SIGTERM and proc.log == ["reap"], (name, sent, proc.log)


def _stop_with_an_own_session_child(table_lost, at_listing="t", later="t", survives=False,
                                    member=False, gone=False, lag=0.0, order=None, stolen=False):
    """Run `stop_tree` on a launcher that ignores SIGTERM and has a child in its own session that ignores it too:
    once SIGKILL ends the launcher, a new listing no longer finds the child. `table_lost`: the group table cannot be
    read after the grace. `later` is the child's start time from the grace's end on; like the real one, no start time
    is read once the stop budget is spent. `member`: the child is in the launcher's group, so the group is there while
    it runs. `gone`: it has exited by the grace's end. `lag`: seconds until the launcher's exit shows after SIGKILL.
    `stolen`: somebody else reaps the launcher right as the table is found unreadable. `order` gets each signal to the
    group or the child, as ("group" or "child", signal).
    Returns (signals to the child as (signal, second), child alive, warnings)."""
    from agent_loop import server as server_mod
    now, sent, warnings, alive = [0.0], [], [], [True]
    proc = _KillableLauncher(False, "KILL", clock=lambda: now[0])
    order = [] if order is None else order

    def signal_group(p, sig):
        order.append(("group", sig))
        if not p.exited and sig == server_mod._SIGKILL:
            p.exited, p.dies_at = True, now[0] + lag

    def exit_shows(p):
        return p.exited and now[0] >= p.dies_at

    def group_alive(pgid):
        if table_lost and now[0] >= 10 and proc.returncode is None:
            if stolen:
                proc.returncode = 0
            return None
        return not exit_shows(proc) or (member and alive[0])

    def kill(pid, sig):
        order.append(("child", sig))
        sent.append((sig, now[0]))
        alive[0] = alive[0] and (survives or sig != server_mod._SIGKILL)

    def start_time(pid):
        if server_mod._ps_clock() >= server_mod._ps_until:
            return None
        return later if now[0] >= 10 else at_listing
    with mock.patch.object(server_mod, "_signal_group", signal_group):
        server_mod.stop_tree(proc, posix=True, exit_code=lambda p, posix: 0 if exit_shows(p) else None,
                             posix_descendants=lambda pid: {} if proc.exited else {20: at_listing},
                             group_alive=group_alive, kill=kill,
                             pid_alive=lambda pid: alive[0] and not (gone and now[0] >= 10),
                             start_times=lambda pids: {p: start_time(p) for p in pids}, warn=warnings.append,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    return sent, alive[0], warnings


def test_stop_tree_kills_an_own_session_child_that_lost_its_parent_when_the_launcher_was_killed():
    from agent_loop import server as server_mod
    sent, alive, warnings = _stop_with_an_own_session_child(table_lost=False)
    assert (server_mod._SIGKILL, 10.0) in sent and not alive and warnings == [], (sent, alive, warnings)


def test_stop_tree_kills_an_own_session_child_when_the_group_table_cannot_be_read_after_the_grace():
    from agent_loop import server as server_mod
    sent, alive, warnings = _stop_with_an_own_session_child(table_lost=True)
    assert (server_mod._SIGKILL, 10.0) in sent and not alive and warnings == [], (sent, alive, warnings)


def test_stop_tree_sends_no_sigkill_to_a_reused_or_never_readable_pid_after_the_grace():
    from agent_loop import server as server_mod
    for table_lost in (False, True):
        for name, at_listing, later in [("reused", "t", "u"), ("never readable", None, None),
                                        ("readable only later", None, "t")]:
            sent, alive, warnings = _stop_with_an_own_session_child(table_lost, at_listing, later)
            assert [sig for sig, _ in sent] == [server_mod.signal.SIGTERM], (name, table_lost, sent)
            assert len(warnings) == (name != "reused"), (name, table_lost, warnings)  # still running: warned about


def test_stop_tree_warns_once_about_a_running_child_whose_start_time_cannot_be_read_any_more():
    from agent_loop import server as server_mod
    for table_lost in (False, True):
        sent, alive, warnings = _stop_with_an_own_session_child(table_lost, later=None)
        assert [sig for sig, _ in sent] == [server_mod.signal.SIGTERM] and alive, (table_lost, sent)
        assert len(warnings) == 1 and "[20]" in warnings[0] and "SIGKILL" in warnings[0], (table_lost, warnings)
        # one that was sent SIGKILL and is still there once the budget is spent is not reported as sent none
        sent, alive, warnings = _stop_with_an_own_session_child(table_lost, survives=True)
        assert (server_mod._SIGKILL, 10.0) in sent and alive and warnings == [], (table_lost, sent, warnings)


def test_stop_tree_warns_that_a_group_member_still_running_got_no_sigkill_of_its_own():
    for table_lost in (False, True):
        sent, alive, warnings = _stop_with_an_own_session_child(table_lost, later=None, member=True, survives=True)
        assert alive and len(warnings) == 1 and "of their own" in warnings[0], (table_lost, sent, warnings)


def test_stop_tree_does_not_warn_about_a_listed_process_that_is_already_gone():
    for table_lost in (False, True):
        sent, _, warnings = _stop_with_an_own_session_child(table_lost, later=None, gone=True)
        assert len(sent) == 1 and warnings == [], (table_lost, sent, warnings)


def test_stop_tree_kills_an_own_session_child_after_the_group_and_before_a_slow_launcher_has_exited():
    from agent_loop import server as server_mod
    for table_lost in (False, True):
        order = []
        sent, alive, warnings = _stop_with_an_own_session_child(table_lost, lag=10.0, order=order)
        assert (server_mod._SIGKILL, 10.0) in sent and not alive and warnings == [], (table_lost, sent, warnings)
        kills = [who for who, sig in order if sig == server_mod._SIGKILL]
        assert kills == ["group", "child"], (table_lost, order)


def test_stop_tree_kills_an_own_session_child_at_once_when_the_launcher_was_reaped_elsewhere_after_the_grace():
    from agent_loop import server as server_mod
    order = []
    sent, alive, warnings = _stop_with_an_own_session_child(table_lost=True, order=order, stolen=True)
    assert (server_mod._SIGKILL, 10.0) in sent and not alive, (sent, warnings)
    assert [who for who, sig in order if sig == server_mod._SIGKILL] == ["child"], order  # no group signal


def _stop_after_the_launcher_exits_on_sigterm(exits_at, table_lost=False, ps_cost=0.0):
    """Run `stop_tree` on a launcher that exits on SIGTERM at second `exits_at` and has a listed child in its own
    session that ignores SIGTERM. Each look at start times or group check takes `ps_cost` seconds, cut to the stop
    budget left, and reads nothing when cut. `table_lost`: the group table cannot be read once the launcher has exited.
    Returns (signals to the group and the child as (who, signal, second), child alive, warnings, seconds)."""
    from agent_loop import server as server_mod
    now, sent, warnings, alive = [0.0], [], [], [True]

    def ps_ran():
        left = max(0.0, server_mod._ps_until - now[0])
        now[0] += min(ps_cost, left)
        return left > 0 and left >= ps_cost

    def start_times(pids):
        ran = ps_ran()
        return {p: "t" if ran else None for p in pids}

    def kill(pid, sig):
        sent.append(("child", sig, now[0]))
        alive[0] = alive[0] and sig != server_mod._SIGKILL
    with mock.patch.object(server_mod, "_signal_group", lambda p, sig: sent.append(("group", sig, now[0]))):
        server_mod.stop_tree(_UnreapedProc(), posix=True, exit_code=lambda p, posix: 0 if now[0] >= exits_at else None,
                             posix_descendants=lambda pid: {20: "t"}, kill=kill, pid_alive=lambda pid: alive[0],
                             group_alive=lambda pgid: None if not ps_ran() or (table_lost and now[0] >= exits_at)
                             else now[0] < exits_at,
                             start_times=start_times, warn=warnings.append,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    return sent, alive[0], warnings, now[0]


def test_stop_tree_keeps_budget_back_to_kill_an_own_session_child_after_a_late_launcher_exit():
    from agent_loop import server as server_mod
    sent, alive, warnings, seconds = _stop_after_the_launcher_exits_on_sigterm(9.5, ps_cost=0.2)
    kills = [(who, t) for who, sig, t in sent if sig == server_mod._SIGKILL]
    assert [who for who, _ in kills] == ["child"] and kills[0][1] < server_mod.STOP_BUDGET, (sent, warnings)
    assert not alive and warnings == [] and seconds <= server_mod.STOP_BUDGET, (alive, warnings, seconds)


def test_stop_tree_gives_an_own_session_child_the_whole_exit_wait_after_an_early_launcher_exit():
    from agent_loop import server as server_mod
    sent, alive, warnings, _ = _stop_after_the_launcher_exits_on_sigterm(1.0, ps_cost=0.2)
    kills = [t for _, sig, t in sent if sig == server_mod._SIGKILL]
    assert len(kills) == 1 and 1.0 + server_mod.EXIT_WAIT <= kills[0] < 2.0 + server_mod.EXIT_WAIT, sent
    assert not alive and warnings == [], (alive, warnings)


def test_stop_tree_kills_an_own_session_child_only_after_the_wait_when_the_table_is_lost_after_an_early_exit():
    from agent_loop import server as server_mod
    sent, alive, warnings, _ = _stop_after_the_launcher_exits_on_sigterm(1.0, table_lost=True)
    kills = [(who, t) for who, sig, t in sent if sig == server_mod._SIGKILL]
    assert [who for who, _ in kills] == ["group", "child"], sent
    assert kills[0][1] < 2.0 and kills[1][1] >= 1.0 + server_mod.EXIT_WAIT, sent  # the group at once, the child not
    assert not alive and warnings == [], (alive, warnings)


def test_stop_tree_keeps_no_budget_back_when_sigkill_has_gone_out_or_nothing_was_listed():
    from agent_loop import server as server_mod
    for name, exits_at, listed, group_kills in [("SIGKILL gone out", 10.5, {20: "t"}, 1),
                                                ("nothing listed", 9.5, {}, 0)]:
        now, sent, alive = [0.0], [], [True]

        def kill(pid, sig):
            alive[0] = alive[0] and sig != server_mod._SIGKILL
        with mock.patch.object(server_mod, "_signal_group", lambda p, sig: sent.append(sig)):
            server_mod.stop_tree(_UnreapedProc(), posix=True, posix_descendants=lambda pid: listed, kill=kill,
                                 exit_code=lambda p, posix: 0 if now[0] >= exits_at else None,
                                 group_alive=lambda pgid: now[0] < 17,  # a member outlasts the launcher
                                 pid_alive=lambda pid: alive[0], start_times=lambda pids: {p: "t" for p in pids},
                                 sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        assert sent.count(server_mod._SIGKILL) == group_kills and 17 <= now[0] < 18, (name, sent, now)


def test_stop_tree_waits_a_bounded_time_for_a_posix_descendant_after_sigkill():
    from agent_loop import server as server_mod
    for name, dies_after, low, high in [("dies a moment after SIGKILL", 2.0, 1.9, 3.0),
                                        ("never dies", None, 9.9, 11.0)]:
        now, killed_at, reaped_at = [0.0], [], []

        class Root(_UnreapedProc):
            def poll(self):
                reaped_at.append(now[0])

        def kill(pid, sig):
            if sig == server_mod._SIGKILL:
                killed_at.append((pid, now[0]))

        def alive(pid):
            return not (killed_at and dies_after is not None and now[0] >= killed_at[0][1] + dies_after)
        with mock.patch.object(server_mod, "_signal_group", lambda p, sig: None):
            server_mod.stop_tree(Root(), posix=True, posix_descendants=lambda pid: {11: "100", 12: "100"},
                                 start_times=lambda pids: {p: "100" for p in pids}, kill=kill, pid_alive=alive,
                                 exit_code=lambda p, posix: 0 if now[0] > 0 else None, group_alive=lambda pgid: False,
                                 sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        assert [p for p, _ in killed_at] == [11, 12], (name, killed_at)
        assert low <= reaped_at[-1] - killed_at[0][1] < high, (name, killed_at, reaped_at)  # reaped last


def test_stop_constants_are_ten_seconds_and_the_budget_twenty():
    from agent_loop import checks, server
    assert server.EXIT_WAIT == 10.0
    assert server.PS_TIMEOUT == 10.0
    assert checks.DOCKER_STOP_TIMEOUT == 10
    assert checks.CONTAINER_STOP_RESERVE == 2 * checks.DOCKER_STOP_TIMEOUT + 2 == 22
    assert server.STOP_BUDGET == 20.0
    assert server.SERVER_STOP_RESERVE == server.STOP_BUDGET + server.EXIT_WAIT + 2 == 32.0


def test_posix_stop_tree_ends_within_the_stop_budget_when_nothing_exits():
    from agent_loop import server
    now, sent = [0.0], []
    killed = server._SIGKILL

    class Proc:
        pid = 10
        returncode = None

        def poll(self):
            return None

    def kill(pid, sig):
        sent.append((pid, sig))

    with mock.patch.object(server, "_signal_group", lambda proc, sig: sent.append((proc.pid, sig))):
        server.stop_tree(Proc(), posix=True, group_alive=lambda pgid: True,
                         posix_descendants=lambda pid: {11: "t"}, pid_alive=lambda pid: True,
                         start_times=lambda pids: {p: "t" for p in pids}, kill=kill,
                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                         exit_code=lambda p, posix: None, warn=lambda m: None)
    assert 20 <= now[0] < 21, now  # the budget, not the per-wait ends, cuts the stop short
    assert (10, killed) in sent and (11, killed) in sent, sent  # the group and the descendant got their SIGKILL


def test_posix_sigterm_grace_is_cut_to_the_stop_budget():
    from agent_loop import server
    now, sent = [0.0], []
    listed = []

    class Proc:
        pid = 10
        returncode = None

        def poll(self):
            return None

    def list_once(pid):  # the listing eats 15 s of the budget before the grace even starts
        if not listed:
            listed.append(True)
            now[0] += 15.0
        return {11: "t"}

    with mock.patch.object(server, "_signal_group", lambda proc, sig: sent.append((proc.pid, sig, now[0]))):
        server.stop_tree(Proc(), posix=True, group_alive=lambda pgid: True,
                         posix_descendants=list_once, pid_alive=lambda pid: True,
                         start_times=lambda pids: {p: "t" for p in pids},
                         kill=lambda pid, sig: sent.append((pid, sig, now[0])),
                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                         exit_code=lambda p, posix: None, warn=lambda m: None)
    group_kills = [t for pid, sig, t in sent if pid == 10 and sig == server._SIGKILL]
    assert group_kills and group_kills[0] <= 20 + 1e-9, sent  # the grace was cut to the budget, not run to its full 10 s
    assert now[0] < 21, now


def test_posix_kill_and_reap_is_cut_to_the_stop_budget():
    from agent_loop import server
    now, sent = [0.0], []

    class Proc:
        pid = 10
        returncode = None

        def poll(self):
            return None

    def list_once(pid):
        now[0] += 15.0
        return {11: "t"}

    with mock.patch.object(server, "_signal_group", lambda proc, sig: sent.append((proc.pid, sig, now[0]))):
        server.stop_tree(Proc(), posix=True, group_alive=lambda pgid: None,
                         posix_descendants=list_once, pid_alive=lambda pid: True,
                         start_times=lambda pids: {p: "t" for p in pids},
                         kill=lambda pid, sig: sent.append((pid, sig, now[0])),
                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                         exit_code=lambda p, posix: None, warn=lambda m: None)
    assert any(sig == server._SIGKILL for _, sig, _ in sent), sent  # the group got its SIGKILL
    assert now[0] < 21, now  # the kill-and-reap wait was cut to the budget, not run to its full 10 s


def test_stop_tree_cuts_ps_to_the_stop_budget_while_it_runs():
    from agent_loop import server
    now, seen = [0.0], []
    with mock.patch.object(server, "STOP_BUDGET", 4.0), \
            mock.patch.object(server, "_signal_group", lambda proc, sig: None):
        server.stop_tree(SimpleNamespace(pid=10, returncode=None, poll=lambda: None), posix=True,
                         group_alive=lambda pgid: True,
                         posix_descendants=lambda pid: seen.append(server._ps_timeout()) or {11: "t"},
                         pid_alive=lambda pid: True, start_times=lambda pids: {p: "t" for p in pids},
                         kill=lambda pid, sig: None,
                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                         exit_code=lambda p, posix: None, warn=lambda m: None)
    assert seen and seen[0] == 4.0, seen  # only holds if stop_tree cut _ps_until to the budget, on its own clock


def test_windows_job_wait_is_cut_to_the_stop_budget():
    from agent_loop import server
    now, waits = [0.0], []

    class Jobs:
        def terminate(self, job):
            now[0] += 15.0
            return True

        def active(self, job):
            return 1

        def close(self, job):
            pass

    class Proc:
        pid = 10
        job = 77
        job_closed = False

        def poll(self):
            return None

        def wait(self, timeout=None):
            waits.append(timeout)
            raise subprocess.TimeoutExpired("wait", timeout)

    server.stop_tree(Proc(), posix=False, jobs=Jobs(), exit_code=lambda proc, win: None,
                     sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                     warn=lambda m: None)
    assert waits and waits[0] <= 5, waits  # the cut to the budget, not the full EXIT_WAIT
    assert now[0] < 21, now


def test_windows_taskkill_is_cut_to_the_stop_budget():
    from agent_loop import server
    now, kills = [0.0], []

    class Jobs:
        def terminate(self, job):
            return False

        def active(self, job):
            return 1

        def close(self, job):
            pass

    class Proc:
        pid = 10
        job = 77
        job_closed = False

        def poll(self):
            return None

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("wait", timeout)

    def run(argv, **kwargs):
        kills.append(kwargs["timeout"])

    with mock.patch.object(server.subprocess, "run", run):
        server.stop_tree(Proc(), posix=False, jobs=Jobs(),
                         exit_code=lambda proc, win: now.__setitem__(0, now[0] + 15.0),
                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                         warn=lambda m: None)
    assert kills and kills[0] <= 5, kills  # the cut to the budget, not the full EXIT_WAIT


def test_windows_launcher_wait_is_cut_to_the_stop_budget():
    from agent_loop import server
    now, kills, waits = [0.0], [], []

    class Jobs:
        def terminate(self, job):
            return False

        def active(self, job):
            return 1

        def close(self, job):
            pass

    class Proc:
        pid = 10
        job = 77
        job_closed = False

        def poll(self):
            return None

        def wait(self, timeout=None):
            waits.append(timeout)
            raise subprocess.TimeoutExpired("wait", timeout)

    def run(argv, **kwargs):
        kills.append(kwargs["timeout"])

    with mock.patch.object(server.subprocess, "run", run):
        server.stop_tree(Proc(), posix=False, jobs=Jobs(),
                         exit_code=lambda proc, win: now.__setitem__(0, now[0] + 15.0),
                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                         warn=lambda m: None)
    assert kills and kills[0] <= 5, kills  # the cut to the budget, not the full EXIT_WAIT
    assert waits and waits[0] <= 5, waits  # the cut to the budget, not the full EXIT_WAIT


def test_windows_stop_tree_ends_within_the_stop_budget_when_the_job_never_empties():
    from agent_loop import server
    now = [0.0]

    class Proc:
        pid = 10
        job = 77

        def poll(self):
            return None

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("wait", timeout)

    server.stop_tree(Proc(), posix=False, jobs=_FakeJobs(counts=(1,)),
                     sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                     warn=lambda m: None)
    assert now[0] < 21, now


def test_every_wait_of_a_stop_ends_by_the_stop_budget():
    from agent_loop import server
    term = server.signal.SIGTERM

    def posix_stop(name, advance, exit_code, group_alive):
        now = [0.0]

        def signal_group(proc, sig):
            now[0] += advance.get(sig, 0.0)  # the send takes time, so the budget, not a wait's own end, cuts the wait

        with mock.patch.object(server, "_signal_group", signal_group):
            server.stop_tree(SimpleNamespace(pid=10, returncode=None, poll=lambda: None), posix=True,
                             group_alive=group_alive, posix_descendants=lambda pid: {}, pid_alive=lambda pid: False,
                             start_times=lambda pids: {p: "t" for p in pids}, kill=lambda pid, sig: None,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0],
                             exit_code=exit_code, warn=lambda m: None)
        assert 20 - 1e-9 <= now[0] <= 20 + 1e-9, (name, now)

    posix_stop("the second grace wait", {term: 0.03}, lambda p, posix: None, lambda pgid: True)
    posix_stop("the group wait after an exited launcher", {term: 10.1}, lambda p, posix: 0, lambda pgid: True)
    posix_stop("the kill-and-reap wait", {term: 2.03}, lambda p, posix: None, lambda pgid: None)
    posix_stop("the last wait", {term: 0.03}, lambda p, posix: 0, lambda pgid: True)  # the group stays
    came_back = iter([False] + [True] * 1000)  # gone at the group wait, there again when asked once more
    posix_stop("the wait after a late SIGKILL", {term: 10.1}, lambda p, posix: 0, lambda pgid: next(came_back))

    now = [0.0]

    class Jobs:
        def terminate(self, job):
            now[0] += 15.1
            return True

        def active(self, job):
            return 1

        def close(self, job):
            pass

    class Proc:
        pid, job, job_closed = 10, 77, False

        def poll(self):
            return None

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("wait", timeout)

    server.stop_tree(Proc(), posix=False, jobs=Jobs(), exit_code=lambda p, posix: None,
                     sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0], warn=lambda m: None)
    assert 20 - 1e-9 <= now[0] <= 20 + 1e-9, ("the Windows job wait", now)


def test_the_wait_until_nothing_listens_ends_within_its_wait_and_one_port_check():
    from agent_loop import server as server_mod
    now, warned = [0.0], []
    steps = iter([1.15] + [1.0] * 100)  # each port check takes its full time; one ends 0.1 s before the wait's end
    server = server_mod.EscalationServer(
        launch=lambda argv, log: _FakeProc(), stop=lambda proc: None, answers=lambda url: False,
        port_open=lambda url: (now.__setitem__(0, now[0] + next(steps)), True)[1],
        sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0], register=lambda f: None)
    server._base_url = "http://127.0.0.1:1/v1"
    with mock.patch.object(server_mod, "_warn", warned.append):
        server._wait_until_silent()
    assert now[0] <= server_mod.EXIT_WAIT + 1 + 1e-9, now
    assert len(warned) == 1 and "still listens" in warned[0], warned


def test_ps_is_not_run_once_the_stop_budget_is_spent():
    from agent_loop import server
    with mock.patch.object(server, "_ps_until", -1.0), mock.patch.object(server, "_ps_clock", lambda: 0.0), \
            mock.patch.object(server, "Path", lambda *p: pathlib.Path("/no-such/proc/self/stat")), \
            mock.patch.object(server.subprocess, "run") as run:
        assert server._posix_group_table() is None
        assert server._posix_descendants(1) is None
        assert server._posix_start_times([1]) == {1: None}
        run.assert_not_called()


def test_ps_timeout_is_cut_to_the_stop_budget():
    from agent_loop import server
    seen = []

    def run(argv, **kwargs):
        seen.append(kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")

    no_proc = mock.patch.object(server, "Path", lambda *p: pathlib.Path("/no-such/proc/self/stat"))
    with no_proc, mock.patch.object(server.subprocess, "run", run), \
            mock.patch.object(server, "_ps_until", 4.0), mock.patch.object(server, "_ps_clock", lambda: 0.0):
        server._posix_start_times([1])
    assert seen[-1] == 4.0, seen
    with no_proc, mock.patch.object(server.subprocess, "run", run), mock.patch.object(server, "_ps_until", None):
        server._posix_start_times([1])
    assert seen[-1] == 10, seen


def test_stop_tree_puts_back_the_ps_budget_also_when_it_raises():
    from agent_loop import server

    class Proc:
        pid = 10
        returncode = None

        def poll(self):
            return None

    before = 4321.5
    now = [0.0]
    with mock.patch.object(server, "_ps_until", before), \
            mock.patch.object(server, "_signal_group", lambda proc, sig: None):
        server.stop_tree(Proc(), posix=True, group_alive=lambda pgid: True,
                         posix_descendants=lambda pid: [], pid_alive=lambda pid: False,
                         kill=lambda *a: None, sleep=lambda s: now.__setitem__(0, now[0] + s),
                         clock=lambda: now[0], exit_code=lambda p, posix: None, warn=lambda m: None)
        assert server._ps_until == before
        assert server._ps_clock is time.monotonic, server._ps_clock
        try:
            server.stop_tree(Proc(), posix=True, group_alive=lambda pgid: True,
                             posix_descendants=lambda pid: (_ for _ in ()).throw(RuntimeError("boom")),
                             pid_alive=lambda pid: False, kill=lambda *a: None,
                             sleep=lambda s: now.__setitem__(0, now[0] + s),
                             clock=lambda: now[0], exit_code=lambda p, posix: None, warn=lambda m: None)
        except RuntimeError:
            pass
        else:
            assert False, "the error was swallowed"
        assert server._ps_until == before
        assert server._ps_clock is time.monotonic, server._ps_clock


def test_the_posix_start_time_is_read_from_proc_or_ps_and_is_none_when_unreadable():
    from agent_loop import server as server_mod
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in [("proc/self/stat", ""), ("proc/11/stat", "11 (a ) b) S " + " ".join(map(str, range(4, 30)))),
                          ("proc/12/stat", "12 (short) S 1 2")]:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        fake_path = lambda *p: root.joinpath(*(part.lstrip("/") for part in p))
        with mock.patch.object(server_mod, "Path", fake_path):
            assert server_mod._posix_start_times([11, 12, 13]) == {11: "22", 12: None, 13: None}
    no_proc = lambda *p: pathlib.Path("/no-such-proc-dir/self/stat")
    when, later = "Mon Jan  5 10:00:00 2026", "Mon Jan  5 10:00:07 2026"
    table = f"1 0 {when}\n11 1 {when}    \n12 1 {later}\n13 1\n"
    unread = {11: None, 12: None}
    for name, code, out, pids, expected in [
            ("read", 0, table, [11, 12], {11: when, 12: later}),
            ("one missing, one without a start time", 0, table, [11, 13, 99], {11: when, 13: None, 99: None}),
            ("failed with output", 1, table, [11, 12], unread), ("empty", 0, "\n", [11, 12], unread),
            ("nothing printed", 0, "", [11, 12], unread), ("malformed", 0, table + "x y z\n", [11, 12], unread),
            ("ps cannot run", OSError("no ps"), "", [11, 12], unread),
            ("ps times out", subprocess.TimeoutExpired("ps", 30), "", [11, 12], unread)]:
        runs = []

        def run(argv, **kwargs):
            runs.append(argv)
            assert argv == ["ps", "-A", "-o", "pid=", "-o", "ppid=", "-o", "lstart="], argv
            assert kwargs["timeout"], kwargs
            if isinstance(code, Exception):
                raise code
            return subprocess.CompletedProcess(argv, code, stdout=out, stderr="")
        with mock.patch.object(server_mod, "Path", no_proc), mock.patch.object(server_mod.subprocess, "run", run):
            assert server_mod._posix_start_times(pids) == expected, name
            assert len(runs) == 1, (name, runs)
            assert server_mod._posix_start_times([]) == {} and len(runs) == 1, (name, runs)


def _stop_over_a_fake_ps(children, ps_cost, exits_at, table_lost=False, look_fails=False, exit_lag=0.0,
                         die_lag=0.0, killed_at=None, looks_fail_until=0.0, termed_at=None, hang_until=0.0,
                         cut_off=False, cut_look=False):
    """Run `stop_tree` with the real listing, group check and start-time reader over a fake `ps` that takes `ps_cost`
    seconds and times out, costing only its timeout, when given less. The launcher exits on SIGTERM at second
    `exits_at`; with None only on the group's SIGKILL. It has `children` children, each in its own session, that
    ignore SIGTERM and die `die_lag` seconds after SIGKILL. `table_lost`: the group table cannot be read. `look_fails`:
    True, the first read of the start times after the group's SIGKILL fails; "ever", all of them do; a number, the
    first one from that second on does. `looks_fail_until`: every read of the start times after the listing fails when
    it starts before that second. `hang_until`: such a read that starts before that second hangs, so it costs its whole
    timeout and raises. `exit_lag`: seconds the launcher's exit shows after that SIGKILL. `killed_at` and `termed_at`
    collect the seconds of the children's SIGKILLs and SIGTERMs. `cut_off`: no table holds this process. `cut_look`:
    the first read of the start times after the listing ends inside the last child's start time.
    Returns (`ps` runs, signals to them, children alive, warnings, seconds)."""
    from agent_loop import server as server_mod
    now, runs, kills, warnings = [0.0], [], [], []
    alive = set(range(20, 20 + children))
    sent, failed, dead_at = set(), [], {}  # signals to the group, the looks that failed, when children die

    def running():
        return {p for p in alive if now[0] < dead_at.get(p, float("inf"))}
    proc = _KillableLauncher(False, "KILL", lambda: now[0])
    when = "Mon Jan  5 10:00:00 2026"

    def exited():
        return proc.exited and now[0] >= proc.dies_at

    def group_signal(p, sig):
        sent.add(sig)
        if sig == server_mod._SIGKILL:
            if not (proc.exited and proc.dies_at <= now[0] + exit_lag):
                proc.exited, proc.dies_at = True, now[0] + exit_lag
        elif exits_at is not None:
            proc.exited, proc.dies_at = True, exits_at

    def run(argv, timeout, **kwargs):
        runs.append(argv)
        if timeout < ps_cost:
            now[0] += timeout
            raise subprocess.TimeoutExpired(argv, timeout)
        started_at = now[0]
        if "lstart=" in argv and started_at < hang_until and sum("lstart=" in run for run in runs) > 1:
            now[0] += timeout
            raise subprocess.TimeoutExpired(argv, timeout)
        now[0] += ps_cost
        if table_lost and "pgid=" in argv:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")
        due = server_mod._SIGKILL in sent if look_fails in (True, "ever") else now[0] >= look_fails
        if look_fails and "lstart=" in argv and due and (look_fails == "ever" or not failed):
            failed.append(now[0])
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")
        if "lstart=" in argv and started_at < looks_fail_until and sum("lstart=" in run for run in runs) > 1:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")
        rows = [{"pid": "1", "ppid": "0", "pgid": "1", "stat": "S", "lstart": when},
                {"pid": "10", "ppid": "1", "pgid": "10", "stat": "Z" if exited() else "S", "lstart": when}]
        rows += [{"pid": str(p), "ppid": "1" if exited() else "10", "pgid": str(p), "stat": "S", "lstart": when}
                 for p in sorted(running())]
        columns = [value.rstrip("=") for flag, value in zip(argv, argv[1:]) if flag == "-o"]
        out = "".join(" ".join(row[name] for name in columns) + "\n" for row in rows)
        if cut_look and "lstart=" in argv and sum("lstart=" in run for run in runs) == 2:
            out = out[:-8]
        return subprocess.CompletedProcess(argv, 0 if rows else 1, stdout=out, stderr="")

    def kill(pid, sig):
        kills.append((pid, sig))
        if sig == server_mod._SIGKILL:
            dead_at.setdefault(pid, now[0] + die_lag)
            if killed_at is not None:
                killed_at.append(now[0])
        elif termed_at is not None:
            termed_at.append(now[0])
    patch_path, _ = _fake_ps("")
    with patch_path, mock.patch.object(server_mod.subprocess, "run", run), \
            mock.patch.object(server_mod, "os", SimpleNamespace(
                name="posix", killpg=lambda pid, sig: None, getpid=lambda: 999 if cut_off else 1)), \
            mock.patch.object(server_mod, "_signal_group", group_signal), \
            mock.patch.object(server_mod, "_warn", warnings.append):  # the listing's own warning
        server_mod.stop_tree(proc, posix=True, exit_code=lambda p, posix: 0 if exited() else None,
                             kill=kill, pid_alive=lambda pid: pid in running(), warn=warnings.append,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    assert bool(failed) == bool(look_fails), runs
    return runs, kills, running(), warnings, now[0]


def test_a_stop_runs_ps_as_often_for_five_children_as_for_one():
    from agent_loop import server as server_mod
    for exits_at in (9.5, None):
        counts = []
        for children in (1, 2, 5):
            runs, kills, alive, warnings, _ = _stop_over_a_fake_ps(children, 0.2, exits_at)
            assert len([p for p, sig in kills if sig == server_mod._SIGKILL]) == children, (exits_at, kills)
            counts.append(len(runs))
        assert len(set(counts)) == 1, (exits_at, counts)


def test_a_slow_ps_does_not_leave_a_child_without_sigkill():
    from agent_loop import server as server_mod
    for children in (2, 5):
        runs, kills, alive, warnings, seconds = _stop_over_a_fake_ps(children, 2.0, None)
        killed = sorted(p for p, sig in kills if sig == server_mod._SIGKILL)
        assert killed == list(range(20, 20 + children)) and not alive, (children, killed, alive)
        assert warnings == [] and seconds <= server_mod.STOP_BUDGET, (children, warnings, seconds)


def test_a_child_whose_look_after_the_group_sigkill_failed_still_gets_sigkill():
    from agent_loop import server as server_mod
    for table_lost in (False, True):
        for exit_lag in (0.0, 10.0):
            for children in (1, 2, 5):
                name = (table_lost, exit_lag, children)
                runs, kills, alive, warnings, seconds = _stop_over_a_fake_ps(
                    children, 0.2, None, table_lost=table_lost, look_fails=True, exit_lag=exit_lag)
                killed = sorted(p for p, sig in kills if sig == server_mod._SIGKILL)
                assert killed == list(range(20, 20 + children)) and not alive, (name, killed, alive)
                assert warnings == [] and seconds <= server_mod.STOP_BUDGET, (name, warnings, seconds)


def test_a_child_is_killed_at_the_next_round_after_one_failed_look_in_every_wait_after_the_grace():
    for table_lost in (False, True):  # the reap wait, the launcher wait
        for exit_lag in (0.0, 5.0):  # 0: the wait loop
            times = []
            _stop_over_a_fake_ps(2, 0.2, None, table_lost=table_lost, look_fails=True, exit_lag=exit_lag,
                                 killed_at=times)
            assert len(times) == 2 and max(times) < 12, (table_lost, exit_lag, times)


def test_a_child_is_killed_after_a_failed_look_following_the_wait_for_a_launcher_that_exited_by_itself():
    from agent_loop import server as server_mod
    for die_lag in (0.0, 1.0):  # 1: the stop waits for a child that the retry killed
        for children in (1, 2, 5):
            runs, kills, alive, warnings, seconds = _stop_over_a_fake_ps(children, 0.2, 9.5, look_fails=14.9,
                                                                         die_lag=die_lag)
            assert not alive and warnings == [], (die_lag, children, alive, warnings)
            assert seconds <= server_mod.STOP_BUDGET, (die_lag, children, seconds)


def test_a_slow_ps_whose_look_before_sigterm_fails_sends_no_sigterm_and_the_children_still_get_sigkill():
    from agent_loop import server as server_mod
    for ps_cost in (2.2, 2.4):
        for children in (1, 2):
            killed, termed = [], []
            _, _, alive, warnings, seconds = _stop_over_a_fake_ps(children, ps_cost, None, looks_fail_until=11.5,
                                                                  killed_at=killed, termed_at=termed)
            assert not alive and len(killed) == children and warnings == [], (ps_cost, alive, killed, warnings)
            assert termed == [], (ps_cost, children, termed)
            assert seconds <= server_mod.STOP_BUDGET, (ps_cost, children, seconds)


def test_a_look_before_sigterm_that_hangs_does_not_leave_a_child_without_sigkill():
    from agent_loop import server as server_mod
    for children in (1, 2):
        _, kills, alive, warnings, seconds = _stop_over_a_fake_ps(children, 0.0, 11.0, hang_until=10.5)
        killed = sorted(p for p, sig in kills if sig == server_mod._SIGKILL)
        assert killed == list(range(20, 20 + children)) and not alive, (children, killed, alive)
        assert warnings == [] and seconds <= server_mod.STOP_BUDGET, (children, warnings, seconds)


def test_looks_that_fail_for_ever_end_the_stop_in_its_budget_with_one_warning_and_no_sigkill():
    from agent_loop import server as server_mod
    for table_lost in (False, True):
        runs, kills, alive, warnings, seconds = _stop_over_a_fake_ps(1, 0.2, None, table_lost=table_lost,
                                                                     look_fails="ever")
        assert seconds <= server_mod.STOP_BUDGET and alive == {20}, (table_lost, seconds, alive)
        assert len(warnings) == 1 and "[20]" in warnings[0], (table_lost, warnings)
        assert (20, server_mod._SIGKILL) not in kills, (table_lost, kills)


def test_a_ps_just_under_two_and_a_half_seconds_leaves_no_child_without_sigkill():
    from agent_loop import server as server_mod
    for ps_cost, exits_at in ((1.0, 9.5), (2.0, 9.5), (2.4, 9.5), (2.4, None), (2.4, 7.5), (2.49, 7.0)):
        for children in (1, 2, 5):
            name = (ps_cost, exits_at, children)
            runs, kills, alive, warnings, seconds = _stop_over_a_fake_ps(children, ps_cost, exits_at)
            killed = sorted(p for p, sig in kills if sig == server_mod._SIGKILL)
            assert killed == list(range(20, 20 + children)) and not alive, (name, killed, alive)
            assert warnings == [] and seconds <= server_mod.STOP_BUDGET, (name, warnings, seconds)


def test_a_ps_of_three_seconds_leaves_each_child_killed_or_named_in_the_warning():
    from agent_loop import server as server_mod
    for exits_at in (9.5, None):
        for children in (1, 2, 5):
            runs, kills, alive, warnings, seconds = _stop_over_a_fake_ps(children, 3.0, exits_at)
            assert seconds <= server_mod.STOP_BUDGET, (exits_at, children, seconds)
            assert not alive or (len(warnings) == 1 and all(str(p) in warnings[0] for p in alive)), (alive, warnings)
            assert {p for p, sig in kills if sig == server_mod._SIGKILL} | alive == set(range(20, 20 + children)), kills


def _stop_with_a_group_that_stays(look, child, table_lost=False, listed="t", exits_at=None, later="t"):
    """Run `stop_tree` on a launcher that ignores SIGTERM, with one listed child. The launcher's exit shows from
    second `exits_at`, or with None at the group's SIGKILL. `look` is what the read of the child's start time after
    the group's SIGKILL gives, `later` what the reads after that one give. `child`: "dies" on its SIGKILL,
    "gone" after that look, or "stays". The group table cannot be read with `table_lost`, until the launcher is reaped;
    else a member runs until second 17.
    Returns (seconds, second the launcher is reaped, seconds of the child's SIGKILLs, number of looks)."""
    from agent_loop import server as server_mod
    now, killed_at, reaped_at, looks, alive = [0.0], [], [], [], [True]
    proc = _KillableLauncher(False, "KILL", lambda: now[0])

    class Launcher:
        pid = 10

        @property
        def returncode(self):
            return proc.returncode

        def poll(self):
            if proc.poll() is not None and not reaped_at:
                reaped_at.append(now[0])
            return proc.returncode

    def group_signal(p, sig):
        if sig == server_mod._SIGKILL and not proc.exited:
            proc.exited, proc.dies_at = True, now[0] if exits_at is None else exits_at

    def start_times(pids):
        looks.append(now[0])
        if len(looks) != 2:
            return {p: "t" if len(looks) == 1 else later for p in pids}
        if child == "gone":
            alive[0] = False
        return {p: look for p in pids}

    def kill(pid, sig):
        if sig == server_mod._SIGKILL:
            killed_at.append(now[0])
            alive[0] = child != "dies"

    def group_alive(pgid):
        if table_lost:
            return None if proc.returncode is None else False
        return now[0] < 17.0
    with mock.patch.object(server_mod, "_signal_group", group_signal):
        server_mod.stop_tree(Launcher(), posix=True, posix_descendants=lambda pid: {20: listed},
                             exit_code=lambda p, posix: 0 if proc.exited and now[0] >= proc.dies_at else None,
                             start_times=start_times, kill=kill, pid_alive=lambda pid: alive[0],
                             group_alive=group_alive, warn=lambda message: None,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    return now[0], reaped_at[0], killed_at, len(looks)


def test_a_group_member_is_waited_for_whether_or_not_a_child_still_needs_its_sigkill():
    for name, child, kills in (("the child is gone after the failed look", "gone", []),
                               ("the child gets its SIGKILL at the next round", "dies", [10.25])):
        seconds, _, killed_at, _ = _stop_with_a_group_that_stays(None, child)
        assert [round(t, 2) for t in killed_at] == kills and 17 <= seconds < 18, (name, seconds, killed_at)
    seconds, _, killed_at, _ = _stop_with_a_group_that_stays(None, "dies", table_lost=True, exits_at=17.0)
    assert [round(t, 2) for t in killed_at] == [10.05] and 17 <= seconds < 18, ("table lost", seconds, killed_at)


def test_a_child_that_needs_no_sigkill_gets_no_further_look_and_the_launcher_wait_is_not_cut():
    for name, look, child, listed, looks in (("it got SIGKILL", "t", "dies", "t", 2),
                                             ("it got SIGKILL and is still there", "t", "stays", "t", 3),
                                             ("it is gone after the failed look", None, "gone", "t", 2),
                                             ("its PID is reused", "u", "stays", "t", 2),
                                             ("its start time was unreadable when listed", "t", "stays", None, 0)):
        seconds, reaped, _, seen = _stop_with_a_group_that_stays(look, child, table_lost=True, listed=listed,
                                                                 exits_at=18.0)
        assert 18 <= reaped < 19 and seen == looks, (name, reaped, seen)
        assert (18 <= seconds < 19) if child != "stays" else 20 <= seconds < 20.1, (name, seconds)


def test_the_last_wait_does_not_wait_for_a_reused_pid_or_one_never_readable():
    from agent_loop import server as server_mod
    for name, later, listed, looks in (("reused", "u", "t", 2), ("unreadable when listed", "t", None, 0)):
        now, seen = [0.0], []

        def start_times(pids):
            seen.append(now[0])
            return {p: "t" if len(seen) == 1 else later for p in pids}
        with mock.patch.object(server_mod, "_signal_group", lambda p, sig: None):
            server_mod.stop_tree(_UnreapedProc(), posix=True, exit_code=lambda p, posix: 0 if now[0] >= 2 else None,
                                 posix_descendants=lambda pid: {20: listed}, kill=lambda pid, sig: None,
                                 pid_alive=lambda pid: True, group_alive=lambda pgid: False, start_times=start_times,
                                 warn=lambda message: None, sleep=lambda s: now.__setitem__(0, now[0] + s),
                                 clock=lambda: now[0])
        # the launcher exits by itself at second 2, so the wait for the tree ends at 12: nothing is waited for after it
        assert 12 <= now[0] < 13 and len(seen) == looks, (name, now, seen)


def test_a_pid_reused_between_a_failed_look_and_the_retry_gets_no_sigkill():
    _, _, killed_at, looks = _stop_with_a_group_that_stays(None, "stays", later="u")
    assert killed_at == [] and looks == 3, (killed_at, looks)


def test_a_pid_seen_with_another_start_time_once_gets_no_signal_even_when_the_listed_one_is_read_again():
    from agent_loop import server as server_mod
    kills = []
    _stop_in_a_world(listed=(20, 21), start_time=lambda pid, n: "u" if pid == 20 and n == 2 else "t", kills=kills,
                     alive_kids=True)
    term, kill = int(server_mod.signal.SIGTERM), int(server_mod._SIGKILL)
    assert kills == [(21, term), (21, kill), (21, kill)], kills  # SIGKILL after the grace and for the survivors


def _stop_with_fake_looks(read, listed="t", exits_at=None, alive=lambda pid, now: True,
                          exit_lag=0.0, dies=True, warnings=None):
    """Run `stop_tree` on a launcher that ignores SIGTERM, or with `exits_at` exits then, with children 20 and 21 that
    die on SIGKILL, unless `dies` is False. The launcher's exit shows `exit_lag` seconds after the
    group's SIGKILL. `read(n, pid, now)` is what look `n` (from 0, the one before SIGTERM) reads for `pid`.
    `warnings`, when given, collects the warnings.
    Returns (looks as (second, pids), signals to the children as (second, pid, signal), seconds)."""
    from agent_loop import server as server_mod
    now, looks, signals, killed = [0.0], [], [], set()
    proc = _KillableLauncher(False, "KILL", lambda: now[0])

    def group_signal(p, sig):
        if sig == server_mod._SIGKILL:
            proc.exited, proc.dies_at = True, now[0] + exit_lag

    def exit_code(p, posix):
        gone = proc.exited and now[0] >= proc.dies_at or exits_at is not None and now[0] >= exits_at
        return 0 if gone else None

    def start_times(pids):
        looks.append((round(now[0], 2), list(pids)))
        return {p: read(len(looks) - 1, p, now[0]) for p in pids}

    def kill(pid, sig):
        signals.append((round(now[0], 2), pid, int(sig)))
        if sig == server_mod._SIGKILL:
            killed.add(pid)
    with mock.patch.object(server_mod, "_signal_group", group_signal):
        server_mod.stop_tree(proc, posix=True, posix_descendants=lambda pid: {20: listed, 21: listed},
                             exit_code=exit_code, start_times=start_times, kill=kill,
                             pid_alive=lambda pid: not (dies and pid in killed) and alive(pid, now[0]),
                             group_alive=lambda pgid: False, warn=[].append if warnings is None else warnings.append,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    return looks, signals, now[0]


def test_a_child_whose_look_before_sigterm_failed_gets_no_sigterm_and_then_sigkill():
    from agent_loop import server as server_mod
    term, kill = int(server_mod.signal.SIGTERM), int(server_mod._SIGKILL)
    both = [(10.0, 20, kill), (10.0, 21, kill)]
    later = [(10.25, 20, kill), (10.25, 21, kill)]
    for name, read, options, signals, looks in (
            ("no look failed", lambda n, p, now: "t", {}, [(0, 20, term), (0, 21, term)] + both, [0, 10]),
            ("both failed", lambda n, p, now: None if n == 0 else "t", {}, both, [0, 10]),
            ("one failed", lambda n, p, now: None if n == 0 and p == 20 else "t", {}, [(0, 21, term)] + both, [0, 10]),
            ("failed again after the wait", lambda n, p, now: None if n < 2 else "t", {}, later, [0, 10, 10.25]),
            ("reused after the failed look", lambda n, p, now: None if n == 0 else "u", {}, [], [0, 10]),
            ("gone after the failed look", lambda n, p, now: None, {"alive": lambda pid, now: False}, [], [0, 10]),
            ("unreadable when listed", lambda n, p, now: "t", {"listed": None}, [(0, 20, term), (0, 21, term)], [])):
        warnings = []
        seen, sent, _ = _stop_with_fake_looks(read, warnings=warnings, **options)
        assert sent == signals and [t for t, _ in seen] == looks, (name, sent, seen)
        assert len(warnings) == (name == "unreadable when listed"), (name, warnings)


def test_looks_that_fail_for_the_whole_grace_end_in_sigkill_with_no_sigterm():
    from agent_loop import server as server_mod
    kill = int(server_mod._SIGKILL)
    looks, signals, seconds = _stop_with_fake_looks(lambda n, p, now: None if now < 10 else "t")
    assert looks == [(0, [20, 21]), (10, [20, 21])], looks
    assert signals == [(10.0, 20, kill), (10.0, 21, kill)] and 10 <= seconds < 11, (signals, seconds)
    # nor in the waits after the grace, for children that are still there after their SIGKILL
    _, signals, _ = _stop_with_fake_looks(lambda n, p, now: None if now < 10 else "t", exit_lag=1.0, dies=False)
    assert signals and {sig for _, _, sig in signals} == {kill}, signals


def test_a_launcher_that_exits_at_once_after_a_failed_look_leaves_its_children_no_sigterm_and_a_sigkill():
    from agent_loop import server as server_mod
    looks, signals, seconds = _stop_with_fake_looks(lambda n, p, now: None if n == 0 else "t", exits_at=0.0001)
    kill = int(server_mod._SIGKILL)
    assert looks == [(0, [20, 21]), (10.05, [20, 21])], looks
    assert signals == [(10.05, 20, kill), (10.05, 21, kill)], signals
    assert seconds <= server_mod.STOP_BUDGET, seconds


def test_a_group_seen_gone_is_asked_once_more_after_the_childrens_sigkill_and_killed_if_left():
    from agent_loop import server as server_mod
    for name, child, second, member_until, group_kills in (
            ("member, no child", False, True, 0.0, 1), ("cannot tell, no child", False, None, 0.0, 1),
            ("member, child", True, True, 0.0, 1), ("member slow to die", False, True, 8.0, 1),
            ("really gone, no child", False, False, 0.0, 0), ("really gone, child", True, False, 0.0, 0)):
        now, events = [0.0], []

        def group_signal(p, sig):
            if sig == server_mod._SIGKILL:
                events.append("group")

        def group_alive(pgid):
            first = "child" not in events if child else "ask" not in events
            events.append("ask")
            if first:
                return False
            return second if "group" not in events else now[0] < member_until

        def kill(pid, sig):
            if sig == server_mod._SIGKILL:
                events.append("child")
        with mock.patch.object(server_mod, "_signal_group", group_signal):
            server_mod.stop_tree(_UnreapedProc(), posix=True, exit_code=lambda p, posix: 0 if now[0] >= 1 else None,
                                 posix_descendants=lambda pid: {20: "t"} if child else {}, kill=kill,
                                 pid_alive=lambda pid: "child" not in events, group_alive=group_alive,
                                 start_times=lambda pids: {p: "t" for p in pids}, warn=lambda message: None,
                                 sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        assert events.count("group") == group_kills, (name, events)
        if child:
            after = events[events.index("child"):]
            assert after[:3] == ["child", "ask"] + ["group"] * group_kills, (name, after)
        assert now[0] >= member_until, (name, now)


def test_a_group_seen_running_gets_one_sigkill_before_the_childs_also_if_the_next_check_says_gone():
    from agent_loop import server as server_mod
    for name, child in (("no child", False), ("a child that still runs", True)):
        now, events, late = [0.0], [], []

        def group_signal(p, sig):
            if sig == server_mod._SIGKILL:
                events.append("group")

        def group_alive(pgid):  # the checks from second 11 on: the wait's last one, then one wrong "gone"
            if "group" in events:
                return False
            if now[0] >= 11:
                late.append(now[0])
            return len(late) != 2

        def kill(pid, sig):
            if sig == server_mod._SIGKILL:
                events.append("child")
        with mock.patch.object(server_mod, "_signal_group", group_signal):
            server_mod.stop_tree(_UnreapedProc(), posix=True, exit_code=lambda p, posix: 0 if now[0] >= 1 else None,
                                 posix_descendants=lambda pid: {20: "t"} if child else {}, kill=kill,
                                 pid_alive=lambda pid: "child" not in events, group_alive=group_alive,
                                 start_times=lambda pids: {p: "t" for p in pids}, warn=lambda message: None,
                                 sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        assert events == ["group"] + ["child"] * child, (name, events)


def test_a_group_that_got_sigkill_is_not_signalled_again():
    from agent_loop import server as server_mod
    sent = []
    with mock.patch.object(server_mod, "_signal_group", lambda p, sig: sent.append(int(sig))):
        now = [0.0]
        server_mod.stop_tree(_UnreapedProc(), posix=True, exit_code=lambda p, posix: 0 if now[0] >= 1 else None,
                             posix_descendants=lambda pid: {}, group_alive=lambda pgid: True,
                             warn=lambda message: None, sleep=lambda s: now.__setitem__(0, now[0] + s),
                             clock=lambda: now[0])
    assert sent.count(int(server_mod._SIGKILL)) == 1, sent


_LAUNCH_ROWS = {  # os.name, os.waitid there, sys.platform, C library waitid there, refused
    "posix without waitid is refused": ("posix", False, "freebsd14", False, True),
    "posix with waitid launches": ("posix", True, "linux", False, False),
    "darwin with only the C library's launches": ("posix", False, "darwin", True, False),
    "darwin without either is refused": ("posix", False, "darwin", False, True),
    "windows without waitid launches": ("nt", False, "win32", False, False),
}


@contextlib.contextmanager
def _fake_launch_world(os_name, has_waitid, platform, has_libc, popen_calls):
    from agent_loop import server as server_mod
    fake_os = SimpleNamespace(name=os_name)
    if has_waitid:
        fake_os.waitid = lambda *a: None
    popen = lambda *a, **k: popen_calls.append(a) or SimpleNamespace(pid=7)
    flags = {"CREATE_NEW_PROCESS_GROUP": 0x200}
    libc = (lambda *a: 0) if has_libc else None
    found = (mock.patch.object(server_mod, "_libc_waitid", lambda: libc) if platform == "darwin"
             else contextlib.nullcontext())  # elsewhere the real helper answers for the patched platform
    with mock.patch.object(server_mod, "os", fake_os), mock.patch.object(server_mod.subprocess, "Popen", popen), \
            mock.patch.multiple(server_mod.subprocess, create=True, **flags), \
            mock.patch.object(server_mod, "sys", SimpleNamespace(platform=platform)), found:
        yield


def test_launch_is_refused_on_posix_without_any_waitid_before_anything_is_made_and_works_elsewhere():
    from agent_loop import server as server_mod
    jobs = SimpleNamespace(create=lambda proc: object(), resume=lambda proc: True)
    for number, (name, (*world, refused)) in enumerate(_LAUNCH_ROWS.items()):
        popen_calls, log_path = [], _SCRATCH / f"launch-row-{number}" / "server.log"
        with _fake_launch_world(*world, popen_calls):
            if refused:
                try:
                    server_mod.launch(["x"], log_path, jobs=jobs)
                except server_mod.InfrastructureError as exc:
                    message = str(exc)
                else:
                    raise AssertionError(f"{name}: no refusal")
                assert "needs waitid" in message and "3.13" not in message, (name, message)
                assert str(_REPO) not in message, (name, message)
                assert popen_calls == [] and not log_path.parent.exists(), (name, popen_calls)
            else:
                server_mod.launch(["x"], log_path, jobs=jobs)
                assert len(popen_calls) == 1 and log_path.parent.exists(), (name, popen_calls)


def test_ensure_up_passes_the_waitid_refusal_on_unchanged_and_uses_a_server_that_already_answers():
    from agent_loop import server as server_mod
    spec = _SPEC.format(url="http://127.0.0.1:1/v1")
    settings = {"start": ["x"], "ready_timeout": 5}
    for name, answering, refused in (("down", False, True), ("already answering", True, False)):
        popen_calls, hooks = [], []
        server = server_mod.EscalationServer(answers=lambda url: _lists(answering, "big"), port_open=lambda url: False,
                                             register=hooks.append, log_path=_SCRATCH / "ensure-up" / "server.log")
        with _fake_launch_world("posix", False, "freebsd14", False, popen_calls):
            if refused:
                try:
                    server.ensure_up(spec, settings)
                except server_mod.InfrastructureError as exc:
                    assert "needs waitid" in str(exc) and "could not start" not in str(exc), (name, str(exc))
                else:
                    raise AssertionError(f"{name}: no refusal")
            else:
                server.ensure_up(spec, settings)
        assert server.proc is None and hooks == [] and popen_calls == [], (name, server.proc, hooks, popen_calls)


def test_exit_code_without_os_waitid_does_not_fall_back_to_poll_which_would_reap_the_launcher():
    from agent_loop import server as server_mod
    for platform in ("linux", "darwin"):
        polls = []
        proc = SimpleNamespace(pid=4321, returncode=None, poll=lambda: polls.append(1))
        with mock.patch.object(server_mod, "os", SimpleNamespace(name="posix")), \
                mock.patch.object(server_mod, "sys", SimpleNamespace(platform=platform)), \
                mock.patch.object(server_mod, "_libc_waitid", lambda: None):
            try:
                server_mod._exit_code(proc, True)
            except AttributeError:
                pass
            else:
                raise AssertionError(f"{platform}: no error")
        assert polls == [], (platform, polls)


def _exit_code_through_a_fake_c_waitid(fill, number=0, asks=1):
    """`_exit_code` on a fake darwin without `os.waitid`. The fake C function writes `fill` into the struct, or fails
    with errno `number`. Returns (answers, calls as (idtype, pid, options), polls, warnings)."""
    from agent_loop import server as server_mod
    calls, polls, warnings = [], [], []

    def c_waitid(idtype, pid, info, options):
        calls.append((idtype, pid, options))
        assert info._obj.si_pid == 0 and info._obj.si_code == 0, "the struct was not fresh"
        if number:
            ctypes.set_errno(number)
            return -1
        for field, value in fill.items():
            setattr(info._obj, field, value)
        return 0

    proc = SimpleNamespace(pid=4321, returncode=None, poll=lambda: polls.append(1) or "poll")
    with mock.patch.object(server_mod, "os", SimpleNamespace(name="posix", strerror=os.strerror)), \
            mock.patch.object(server_mod, "_libc_waitid", lambda: c_waitid), \
            mock.patch.object(server_mod, "_warn", warnings.append):
        got = [server_mod._exit_code(proc, True) for _ in range(asks)]
    return got, calls, polls, warnings


def test_exit_code_through_the_c_waitid_reads_the_status_with_apples_constants_and_without_reaping():
    rows = {
        "running": ({}, None),
        "exit 0": ({"si_pid": 4321, "si_code": 1, "si_status": 0}, 0),
        "exit 3": ({"si_pid": 4321, "si_code": 1, "si_status": 3}, 3),
        "exit 255": ({"si_pid": 4321, "si_code": 1, "si_status": 255}, 255),
        "SIGKILL": ({"si_pid": 4321, "si_code": 2, "si_status": 9}, -9),
        "core dump": ({"si_pid": 4321, "si_code": 3, "si_status": 11}, -11),
    }
    for name, (fill, want) in rows.items():
        got, calls, polls, warnings = _exit_code_through_a_fake_c_waitid(fill, asks=2)
        assert got == [want, want], (name, got)
        assert calls == [(1, 4321, 0x4 | 0x1 | 0x20)] * 2, (name, calls)  # P_PID; WEXITED, WNOHANG, WNOWAIT
        assert polls == [] and warnings == [], (name, polls, warnings)


def test_the_c_waitid_struct_has_apples_field_offsets_and_is_not_smaller():
    from agent_loop import server as server_mod
    info = server_mod._SigInfo
    assert [getattr(info, f).offset for f in ("si_code", "si_pid", "si_uid", "si_status")] == [8, 12, 16, 20]
    assert ctypes.sizeof(info) >= 104, ctypes.sizeof(info)


def test_exit_code_through_the_c_waitid_asks_poll_only_when_the_launcher_is_not_our_child():
    got, _, polls, warnings = _exit_code_through_a_fake_c_waitid({}, number=errno.ECHILD)
    assert got == ["poll"] and polls == [1] and warnings == [], (got, polls, warnings)
    got, calls, polls, warnings = _exit_code_through_a_fake_c_waitid({}, number=errno.EPERM, asks=3)
    assert got == [None] * 3 and len(calls) == 3 and polls == [], (got, calls, polls)
    assert len(warnings) == 1 and os.strerror(errno.EPERM) in warnings[0], warnings
    assert "still running" in warnings[0], warnings


def test_exit_code_takes_another_os_waitid_error_as_still_running_without_poll_and_warns_once_per_launcher():
    from agent_loop import server as server_mod
    polls, warnings = [], []

    def waitid(*args):
        raise PermissionError(errno.EPERM, "denied here")

    procs = [SimpleNamespace(pid=n, returncode=None, poll=lambda: polls.append(1)) for n in (1, 2)]
    with mock.patch.object(server_mod, "os", SimpleNamespace(name="posix", waitid=waitid)), \
            mock.patch.object(server_mod, "_warn", warnings.append):
        assert [server_mod._exit_code(p, True) for p in procs * 3] == [None] * 6
    assert polls == [] and len(warnings) == 2 and "denied here" in warnings[0], (polls, warnings)


def test_exit_code_uses_os_waitid_and_not_the_c_librarys_when_python_has_it():
    from agent_loop import server as server_mod
    c_calls = []
    fake_os = SimpleNamespace(name="posix", waitid=lambda *a: SimpleNamespace(si_code=1, si_status=3))
    with mock.patch.object(server_mod, "os", fake_os), \
            mock.patch.object(server_mod, "_libc_waitid", lambda: lambda *a: c_calls.append(a) or 0):
        assert server_mod._exit_code(SimpleNamespace(pid=4321, returncode=None), True) == 3
    assert c_calls == [], c_calls


def test_the_c_waitid_is_looked_up_only_on_darwin_and_is_none_when_it_is_missing():
    from agent_loop import server as server_mod
    loads = []
    found = SimpleNamespace()
    rows = {"linux": ("linux", SimpleNamespace(waitid=found), None),
            "darwin": ("darwin", SimpleNamespace(waitid=found), found),
            "no symbol": ("darwin", SimpleNamespace(), None),
            "no library": ("darwin", OSError("none"), None)}
    for name, (platform, library, want) in rows.items():
        def load(path, _library=library, **kwargs):
            loads.append((path, kwargs))
            if isinstance(_library, Exception):
                raise _library
            return _library

        with mock.patch.object(server_mod, "sys", SimpleNamespace(platform=platform)), \
                mock.patch.object(ctypes, "CDLL", load):
            assert server_mod._libc_waitid() is want, name
    assert loads == [(None, {"use_errno": True})] * 3, loads
    assert found.restype is ctypes.c_int and len(found.argtypes) == 4, found


def test_stop_tree_still_kills_the_group_and_reaps_last_when_the_launchers_exit_can_never_be_read():
    from agent_loop import server as server_mod
    now, events, warnings = [0.0], [], []

    class Proc:
        pid = 10
        returncode = None

        def poll(self):
            events.append(("reap", now[0]))
            self.returncode = -9
            return self.returncode

    def waitid(*args):
        raise PermissionError(errno.EPERM, "denied here")

    with mock.patch.object(server_mod, "os", SimpleNamespace(name="posix", waitid=waitid)), \
            mock.patch.object(server_mod, "_signal_group", lambda proc, sig: events.append((sig, now[0]))), \
            mock.patch.object(server_mod, "_warn", warnings.append):
        server_mod.stop_tree(Proc(), posix=True, posix_descendants=lambda pid: {}, warn=warnings.append,
                             group_alive=lambda pgid: all(sig != server_mod._SIGKILL for sig, _ in events),
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    assert [e for e, _ in events] == [server_mod.signal.SIGTERM, server_mod._SIGKILL, "reap"], events
    assert events[1][1] >= 10 and now[0] <= server_mod.STOP_BUDGET + 0.01, (events, now)
    assert len(warnings) == 1 and "denied here" in warnings[0], warnings


def test_escalation_server_sends_no_http_request_after_the_stop_when_nothing_listens():
    from agent_loop import server as server_mod
    asked, now = [], [0.0]
    server = server_mod.EscalationServer(launch=None, stop=lambda proc: None,
                                         answers=lambda url: asked.append(url) or _lists(True, "m", "big"),
                                         port_open=lambda url: False,
                                         sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    server.proc, server._base_url = _FakeProc(), "http://127.0.0.1:1/v1"
    server.shutdown()
    assert asked == [], asked  # nothing listens: no HTTP request, so no refused connection


_POSIX_TABLE_ROWS = {
    "chain": ("1 0\n100 1\n200 100\n300 200\n400 1\n", 100, [200, 300]),
    "siblings": ("1 0\n100 1\n200 100\n300 100\n400 1\n", 100, [200, 300]),
    "unrelated": ("1 0\n100 1\n400 1\n500 400\n", 100, []),
}


_OWN_PID, _PARENT_PID = 900001, 900002  # not the real ones: those could equal a PID that a fake table uses


def _own_pid():
    from agent_loop import server as server_mod
    return mock.patch.object(server_mod.os, "getpid", lambda: _OWN_PID)


def _fake_ps(text):
    from agent_loop import server as server_mod

    @contextlib.contextmanager
    def no_proc():
        with _own_pid(), mock.patch.object(server_mod, "Path", lambda p: pathlib.Path("/no-such-proc-dir/self/stat")):
            yield
    # a complete table holds this process, so its row is added (an empty table stays empty); for a table cut off,
    # patch `subprocess.run` directly
    if text.strip():
        text += f"{_OWN_PID} {_OWN_PID} S\n"
    return (no_proc(),
            mock.patch.object(server_mod.subprocess, "run",
                              lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=text, stderr="")))


def test_the_real_posix_descendant_walk_follows_a_fake_process_table():
    from agent_loop import server as server_mod
    for name, (text, pid, expected) in _POSIX_TABLE_ROWS.items():
        patch_path, patch_run = _fake_ps(text)
        with patch_path, patch_run:
            assert sorted(server_mod._posix_descendants(pid)) == expected, name


def test_the_posix_descendant_walk_reads_each_start_time_with_the_parent_link():
    """One read gives both, so a PID reused right after it cannot pass for the process that was listed."""
    from agent_loop import server as server_mod
    when = "Mon Jan  5 10:00:00 2026"
    patch_path, _ = _fake_ps("")

    def run(argv, **kwargs):
        assert argv == ["ps", "-A", "-o", "pid=", "-o", "ppid=", "-o", "lstart="], argv
        return subprocess.CompletedProcess(argv, 0, stdout=f"  100     1 {when}    \n  200   100 {when}    \n  300   200\n",
                                           stderr="")
    with patch_path, mock.patch.object(server_mod.subprocess, "run", run):
        assert server_mod._posix_descendants(100) == {200: when, 300: None}
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in [("proc/self/stat", ""), ("proc/10/stat", "10 (x) S 1 " + " ".join(map(str, range(5, 30)))),
                          ("proc/11/stat", "11 (a ) b) S 10 " + " ".join(map(str, range(5, 30)))),
                          ("proc/12/stat", "12 (short) S 11 2")]:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        with mock.patch.object(server_mod, "Path", lambda *p: root.joinpath(*(part.lstrip("/") for part in p))):
            assert server_mod._posix_descendants(10) == {11: "22", 12: None}
            assert server_mod._posix_start_times([11]) == {11: "22"}  # the same field as the later check reads


def test_the_process_table_is_read_from_a_ps_that_takes_the_rest_of_a_column_argument_as_its_header():
    """POSIX lets everything after the first "=" in one `-o` argument be that column's header text."""
    from agent_loop import server as server_mod
    when = "Mon Jan  5 10:00:00 2026"
    rows = [{"pid": "1", "ppid": "0", "pgid": "1", "stat": "Ss", "lstart": when},
            {"pid": "100", "ppid": "1", "pgid": "100", "stat": "Z", "lstart": when},
            {"pid": "200", "ppid": "100", "pgid": "100", "stat": "S", "lstart": when},
            {"pid": str(_OWN_PID), "ppid": "1", "pgid": "1", "stat": "S", "lstart": when}]
    patch_path, _ = _fake_ps("")

    def run(argv, **kwargs):
        assert argv[:2] == ["ps", "-A"], argv  # without -A, ps lists only some of the processes
        values = [value for flag, value in zip(argv, argv[1:]) if flag == "-o"]
        assert values and all("=" in value for value in values), argv  # without "=", ps prints a header line
        columns = [value.partition("=")[0] for value in values]
        if any(name not in rows[0] for name in columns):
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="unknown column")
        out = "".join(" ".join(row[name] for name in columns) + "\n" for row in rows)
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")
    with patch_path, mock.patch.object(server_mod.subprocess, "run", run):
        read = server_mod._posix_group_table(), server_mod._posix_descendants(100)
    assert read == ({1: (1, False), 100: (100, True), 200: (100, False), _OWN_PID: (1, False)},
                    {200: when}), read


def test_a_ps_that_prints_nothing_gives_an_unreadable_process_table_not_an_empty_one():
    """An empty table would say that the whole group is gone and that the launcher started nothing; a real one holds
    at least this process."""
    from agent_loop import server as server_mod
    patch_path, patch_run = _fake_ps("")
    with patch_path, patch_run:
        read = server_mod._posix_group_table(), server_mod._posix_descendants(100)
    assert read == (None, None), read


def test_a_table_without_this_process_is_unreadable_for_the_group_and_warned_about_for_the_listing():
    from agent_loop import server as server_mod
    own, parent = _OWN_PID, _PARENT_PID
    others = {10: 1, 11: 10, parent: 1}  # the parent's PID must not stand in for our own
    for held in (False, True):
        pids = {**others, own: parent} if held else others
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for rel, text in [("proc/self/stat", "")] + [
                    (f"proc/{p}/stat", f"{p} (x) S {up} 7 " + " ".join(map(str, range(6, 30))))
                    for p, up in pids.items()]:
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text)
            proc_route = mock.patch.object(server_mod, "Path",
                                           lambda *p: root.joinpath(*(part.lstrip("/") for part in p)))
            warned = []
            with _own_pid(), proc_route, mock.patch.object(server_mod, "_warn", warned.append):
                group, listed = server_mod._posix_group_table(), server_mod._posix_descendants(10)
        assert (group is not None and own in group) if held else group is None, ("proc", held, group)
        assert listed == {11: "22"} and len(warned) == (not held), ("proc", held, listed, warned)
        out = "".join(f"{p} {up} S\n" for p, up in pids.items())
        no_proc = mock.patch.object(server_mod, "Path", lambda *p: pathlib.Path("/no-such-proc-dir/self/stat"))
        warned = []
        with _own_pid(), no_proc, mock.patch.object(server_mod, "_warn", warned.append), \
                mock.patch.object(server_mod.subprocess, "run",
                                  lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out, stderr="")):
            group, listed = server_mod._posix_group_table(), server_mod._posix_descendants(10)
        assert (group is not None and own in group) if held else group is None, ("ps", held, group)
        assert listed == {11: "S"} and len(warned) == (not held), ("ps", held, listed, warned)


def test_a_group_table_cut_off_before_a_live_member_does_not_count_the_group_as_gone():
    from agent_loop import server as server_mod
    proc, now, sent = _UnreapedProc(), [0.0], []

    def killpg(pgid, sig):
        if "reap" in proc.log:
            raise ProcessLookupError
    no_proc = mock.patch.object(server_mod, "Path", lambda *p: pathlib.Path("/no-such-proc-dir/self/stat"))
    cut = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="10 10 Z\n", stderr="")
    with _own_pid(), no_proc, mock.patch.object(server_mod.subprocess, "run", cut), \
            mock.patch.object(server_mod.os, "killpg", killpg, create=True), \
            mock.patch.object(server_mod, "_signal_group", lambda p, sig: sent.append(sig)):
        server_mod.stop_tree(proc, posix=True, exit_code=lambda p, posix: 0,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    assert sent == [server_mod.signal.SIGTERM, server_mod._SIGKILL], sent


def test_a_stop_over_a_table_without_this_process_still_kills_what_it_lists_and_warns_once():
    for cut_off in (False, True):
        _, kills, alive, warnings, _ = _stop_over_a_fake_ps(1, 0.2, None, cut_off=cut_off)
        assert not alive and len(kills) == 2, (cut_off, kills, alive)
        if cut_off:
            assert len(warnings) == 1 and "may be incomplete" in warnings[0], warnings
        else:
            assert not warnings, warnings


def test_a_start_time_cut_off_at_the_end_of_ps_output_is_unreadable_not_another_one():
    _, kills, alive, warnings, _ = _stop_over_a_fake_ps(1, 0.2, None, cut_look=True)
    assert not alive, (kills, alive, warnings)


def test_a_ps_output_cut_inside_its_last_line_hides_no_member_and_lists_no_stranger():
    """This process is PID 1, the launcher 100 (exited once SIGTERM went to its group). Each case is one cut."""
    from agent_loop import server as server_mod
    when = "Mon Jan  5 10:00:00 2026"
    head = f"1 0 {when}\n100 1 {when}\n"
    zombie = "1 1 S\n100 100 Z\n"
    term, kill = server_mod.signal.SIGTERM, server_mod._SIGKILL
    #  name, group output, listing output, group result, listing, signals to processes, to the group, warnings
    for name, groups, listing, alive, listed, signals, to_group, warnings in [
            ("in the group number", zombie + "900000 10", head, None, {}, [], [term, kill], 0),
            ("before the state column", zombie + "900000 100", head, None, {}, [], [term, kill], 0),
            ("in the parent number", zombie, head + "900000 100", False, {}, [], [term], 1),
            ("in the start time at the listing read", zombie, head + "900000 100 Mon Jan  5 10:0", False,
             {900000: None}, [(900000, term)], [term], 1)]:
        proc, now, sent, got, warned = _UnreapedProc(), [0.0], [], [], []
        proc.pid = 100

        def run(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 0, stdout=groups if "pgid=" in argv else listing, stderr="")

        def killpg(pgid, sig):
            if "reap" in proc.log:
                raise ProcessLookupError
        with mock.patch.object(server_mod, "Path", lambda *p: pathlib.Path("/no-such-proc-dir/self/stat")), \
                mock.patch.object(server_mod.subprocess, "run", run), \
                mock.patch.object(server_mod, "os",
                                  SimpleNamespace(name="posix", killpg=killpg, getpid=lambda: 1)), \
                mock.patch.object(server_mod, "_signal_group", lambda p, sig: sent.append(sig)), \
                mock.patch.object(server_mod, "_warn", warned.append):
            assert server_mod._group_alive(100) is alive, name
            assert server_mod._posix_descendants(100) == listed, name
            warned.clear()
            server_mod.stop_tree(proc, posix=True, exit_code=lambda p, posix: 0 if sent else None,
                                 pid_alive=lambda pid: (pid, term) not in got, kill=lambda *a: got.append(a),
                                 warn=warned.append, sleep=lambda s: now.__setitem__(0, now[0] + s),
                                 clock=lambda: now[0])
        assert got == signals, (name, got)
        assert sent == to_group, (name, sent)
        assert len(warned) == warnings and all("may be incomplete" in w for w in warned), (name, warned)


def test_the_group_check_ignores_a_zombie_leader_and_counts_a_live_member():
    from agent_loop import server as server_mod
    for name, text, expected in [("only the zombie leader", "10 10 Z\n20 1 S\n", False),
                                 ("a live member", "10 10 Z\n11 10 S\n", True),
                                 ("no member", "20 1 S\n", False)]:
        patch_path, patch_run = _fake_ps(text)
        with patch_path, patch_run:
            assert server_mod._group_alive(10) is expected, name


def test_the_group_check_says_unknown_when_the_process_table_cannot_be_read():
    from agent_loop import server as server_mod
    for name, error, expected in [("something is there", None, None), ("not ours to signal", PermissionError(), None),
                                  ("nothing is there", ProcessLookupError(), False)]:
        with mock.patch.object(server_mod, "_posix_group_table", lambda: None), \
                mock.patch.object(server_mod.os, "killpg", mock.Mock(side_effect=error), create=True):
            assert server_mod._group_alive(10) is expected, name


def test_an_exited_launcher_does_not_hold_the_wait_open_when_the_process_table_cannot_be_read():
    from agent_loop import server as server_mod
    for name, member_gone_at, waited in [("only the zombie launcher", 0.0, 0.0), ("a member exits later", 0.5, 0.5),
                                         ("a member never exits", 1e9, server_mod.EXIT_WAIT)]:
        proc, now, sent = _UnreapedProc(), [0.0], []
        with mock.patch.object(server_mod, "_signal_group", lambda p, sig: sent.append((sig, "reap" in proc.log))):
            server_mod.stop_tree(proc, posix=True, exit_code=lambda p, posix: 0,
                                 group_alive=lambda pgid: None if "reap" not in proc.log or now[0] < member_gone_at else False,
                                 sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        # both signals go out before the launcher is reaped: after that the group ID may be a stranger's
        assert sent == [(server_mod.signal.SIGTERM, False), (server_mod._SIGKILL, False)], (name, sent)
        assert now[0] == waited, (name, now)


class _KillableLauncher:
    """A launcher that ignores SIGTERM unless told otherwise and exits on SIGKILL; only poll() reaps it."""
    pid = 10

    def __init__(self, exited, exits_on, clock=None):
        self.exited, self.exits_on, self.returncode = exited, exits_on, None
        self.dies_at, self.clock = None, clock  # the exit shows only from `dies_at` on, when it is set

    def poll(self):
        if self.exited and self.returncode is None and (self.dies_at is None or self.clock() >= self.dies_at):
            self.returncode = 0
        return self.returncode


# name: (launcher exited before the stop, signal that ends it, table readable until, signals sent to the
# group as (signal, second), second the stop ends). The exit is read through a fake `exit_code`. An optional last item
# is the seconds the exit shows after a signal that ends it.
_UNREADABLE_TABLE_ROWS = {
    "table readable before the wait, unreadable in it": (True, "KILL", 0.25, [("TERM", 0.0), ("KILL", 0.25)], 0.25),
    "table unreadable, launcher still running": (False, "KILL", 0.0, [("TERM", 0.0), ("KILL", 10.0)], 10.0),
    "table unreadable, launcher exits on SIGTERM": (False, "TERM", 0.0, [("TERM", 0.0), ("KILL", 0.0)], 0.0),
    "table unreadable, the exit shows 0.2 s after SIGKILL": (False, "KILL", 0.0, [("TERM", 0.0), ("KILL", 10.0)], 10.2,
                                                             0.2),
    "table lost after SIGKILL went out: a second one, then the launcher is reaped": (
        False, "KILL", 10.05, [("TERM", 0.0), ("KILL", 10.0), ("KILL", 15.0)], 15.0, 4.98),  # seen at the next look, at 15 s
    "table lost and the launcher still there 10 s after SIGKILL: the second one does not wait for its exit": (
        False, "KILL", 10.05, [("TERM", 0.0), ("KILL", 10.0), ("KILL", 20.0)], 20.0, 9.98),  # at the 20 s budget end: no wait left
}


def test_an_unreadable_process_table_ends_the_stop_soon_after_the_launcher_is_reaped():
    from agent_loop import server as server_mod
    names = {server_mod.signal.SIGTERM: "TERM", server_mod._SIGKILL: "KILL"}
    for name, (exited, exits_on, readable_until, signals, ends_at, *lag) in _UNREADABLE_TABLE_ROWS.items():
        now, sent, warnings = [0.0], [], []
        proc = _KillableLauncher(exited, exits_on, clock=lambda: now[0])

        def signal_group(p, sig):
            assert p.returncode is None, (name, "group signal after the launcher was reaped", sent)
            sent.append((names[sig], round(now[0], 2)))
            if not p.exited and names[sig] in (exits_on, "KILL"):
                p.exited, p.dies_at = True, now[0] + (lag[0] if lag else 0.0)

        def group_alive(pgid):  # a live member while readable; then the unreaped launcher keeps the group "there"
            if now[0] < readable_until:
                return True
            return None if proc.returncode is None else False

        exit_code = lambda p, posix: 0 if p.exited and (p.dies_at is None or now[0] >= p.dies_at) else None
        with mock.patch.object(server_mod, "_signal_group", signal_group):
            server_mod.stop_tree(proc, posix=True, group_alive=group_alive, posix_descendants=lambda pid: None,
                                 warn=warnings.append, sleep=lambda s: now.__setitem__(0, now[0] + s),
                                 clock=lambda: now[0], exit_code=exit_code)
        assert server_mod._ALREADY_REAPED not in warnings, (name, warnings)  # our own reaping is no reason to warn
        assert sent == signals, (name, sent)
        assert round(now[0], 2) == ends_at, (name, now)
        assert proc.returncode is not None, (name, "launcher not reaped")


# name: (second the process table is lost, whether the launcher's exit is seen, second someone else reaps it, seconds
# the stop ends or None); the call sites: the loop's kill-and-reap, and the one after the 10 s grace
_REAPED_BY_SOMEONE_ELSE_ROWS = {
    "table readable": (1e9, True, 0.1, 10.1),
    "table lost before it, exit seen (the loop's call site)": (0.0, True, 0.1, None),
    "table lost before it, exit never seen (the call site after the grace)": (0.0, False, 5.0, None),
    "table lost after it, exit never seen": (5.0, False, 0.1, None),
}


def test_a_launcher_reaped_by_someone_else_during_the_stop_is_warned_about_once_and_gets_no_sigkill():
    from agent_loop import server as server_mod
    for name, (lost_at, sees_exit, reaped_at, ends_at) in _REAPED_BY_SOMEONE_ELSE_ROWS.items():
        proc, now, sent, warnings = _UnreapedProc(), [0.0], [], []

        def sleep(seconds):
            now[0] += seconds
            if now[0] >= reaped_at:
                proc.returncode = 0  # somebody else's wait reaps it, not `poll`

        with mock.patch.object(server_mod, "_signal_group", lambda p, sig: sent.append(sig)):
            server_mod.stop_tree(proc, posix=True, exit_code=lambda p, posix: p.returncode if sees_exit else None,
                                 posix_descendants=lambda pid: [],
                                 group_alive=lambda pgid: None if now[0] >= lost_at else True,
                                 warn=warnings.append, sleep=sleep, clock=lambda: now[0])
        assert warnings == [server_mod._ALREADY_REAPED], (name, warnings)
        assert sent == [server_mod.signal.SIGTERM], (name, sent)  # no SIGKILL to a group ID that may be a stranger's
        if ends_at is not None:  # the 10 s grace only: the wait for the group is skipped
            assert round(now[0], 2) == ends_at, (name, now)


def _stop_in_a_world(*, dies=None, reap=1e9, table_lost=1e9, member_until=1e9, reap_in_group_check_at=None,
                     reap_while_listing=False, listed=(),
                     start_time=lambda pid, n: "t", alive_kids=False, kills=None):
    """Run `stop_tree` with the real `_exit_code` in a fake world; returns (end second, signals, warnings, reaped).
    The launcher exits at second `dies` (zombie) and is reaped by someone else at second `reap`; that leaves
    `returncode` None until `poll()`, as a real outside reap does. `reap_in_group_check_at`: the launcher ignores
    SIGTERM and is reaped by someone else during the first group check from that second on. `reap_while_listing`:
    it is reaped by someone else while its processes are listed, before any signal. `listed`: the descendants found;
    `start_time(pid, n)` is the n-th start time read of a descendant, the first one by the listing; `kills` collects (pid, signal) sent to them."""
    from agent_loop import server as server_mod
    now, sent, warns, world = [0.0], [], [], {"dead": dies, "reaped": False}
    dead = lambda: world["dead"] is not None and now[0] >= world["dead"]
    gone = lambda: world["reaped"] or (dead() and now[0] >= reap)

    class Launcher:
        pid, returncode = 10, None

        def poll(self):
            if self.returncode is None and (dead() or world["reaped"]):
                world["reaped"], self.returncode = True, 0
            return self.returncode
    proc = Launcher()

    def waitid(*args):
        if gone():
            raise ChildProcessError()
        return SimpleNamespace(si_status=0, si_code=1) if dead() else None

    def killpg(pid, sig):
        sent.append((int(sig), round(now[0], 2), "STRANGER" if gone() else "ours"))
        if sig == server_mod._SIGKILL and not dead():
            world["dead"] = now[0]

    def kill(pid, sig):
        if gone():
            raise ProcessLookupError

    def group_alive(pgid):
        if reap_in_group_check_at is not None and now[0] >= reap_in_group_check_at and not world["reaped"]:
            world["dead"], world["reaped"] = now[0], True
        member = now[0] < member_until and not any(s[0] == server_mod._SIGKILL for s in sent)
        if now[0] >= table_lost:
            return None if not gone() or member else False
        return member or not dead()

    def descendants(pid):
        if reap_while_listing:
            world["dead"], world["reaped"] = now[0], True
        return {p: read_start_time(p) for p in listed}
    reads = {}

    def read_start_time(pid):
        reads[pid] = reads.get(pid, 0) + 1
        return start_time(pid, reads[pid])
    fake_os = SimpleNamespace(name="posix", killpg=killpg, kill=kill, waitid=waitid)
    with mock.patch.object(server_mod, "os", fake_os):
        server_mod.stop_tree(proc, posix=True, group_alive=group_alive, posix_descendants=descendants,
                             pid_alive=lambda pid: alive_kids,
                             start_times=lambda pids: {p: read_start_time(p) for p in pids},
                             kill=lambda pid, sig: kills is None or kills.append((pid, int(sig))),
                             warn=lambda message: warns.append(message),
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    return now[0], sent, warns, proc.returncode is not None


_OUTSIDE_REAP_ROWS = {
    "zombie at 0, reaped elsewhere at 1, table lost at 5": dict(dies=0, reap=1, table_lost=5),
    "zombie at 1, reaped elsewhere at 3, table readable, a member stays": dict(dies=1, reap=3),
    "zombie at 1, reaped elsewhere at 3, the member ends by itself at 5": dict(dies=1, reap=3, member_until=5),
    "the launcher ignores SIGTERM and is reaped elsewhere during the group check at 10 s":
        dict(reap_in_group_check_at=10.0),
}


def test_a_launcher_reaped_elsewhere_after_its_exit_was_seen_gets_one_warning_and_no_sigkill():
    from agent_loop import server as server_mod
    for name, world in _OUTSIDE_REAP_ROWS.items():
        end, sent, warns, reaped = _stop_in_a_world(**world)
        assert sent == [(int(server_mod.signal.SIGTERM), 0.0, "ours")], (name, sent)
        assert warns == [server_mod._ALREADY_REAPED], (name, warns)


def test_a_launcher_reaped_elsewhere_while_its_processes_are_listed_gets_no_group_signal_at_all():
    from agent_loop import server as server_mod
    for name, listed in (("nothing listed", ()), ("a descendant listed", (20,))):
        kills = []
        end, sent, warns, reaped = _stop_in_a_world(reap_while_listing=True, listed=listed, kills=kills)
        assert sent == [] and kills == [] and warns == [server_mod._ALREADY_REAPED], (name, sent, kills, warns)


def test_a_listed_descendant_whose_pid_is_reused_during_the_stop_gets_no_signal_from_then_on():
    """Two descendants are listed; the PID of the first goes to a stranger at one moment of the stop."""
    from agent_loop import server as server_mod
    kill_sig = int(server_mod._SIGKILL)
    for name, exits_on_term in (("right after the listing", False),
                                ("right before the look for SIGKILL reads the table", False),
                                ("in the loop's last group check", True)):
        now, reused, sent, late_checks, world = [0.0], set(), [], [], {"dead": False}

        def descendants(pid):
            listed = {20: "t0", 21: "t0"}
            if name == "right after the listing":
                reused.add(20)
            return listed

        def start_time(pid):
            if name == "right before the look for SIGKILL reads the table" and now[0] >= 10:
                reused.add(20)
            return "t1" if pid in reused else "t0"

        def group_alive(pgid):
            if now[0] >= 10:
                late_checks.append(now[0])
                if name == "in the loop's last group check" and len(late_checks) == 1:
                    reused.add(20)
            return True

        def group_signal(proc, sig):
            world["dead"] = world["dead"] or exits_on_term or sig == server_mod._SIGKILL
        with mock.patch.object(server_mod, "_signal_group", group_signal):
            server_mod.stop_tree(_UnreapedProc(), posix=True, posix_descendants=descendants,
                                 start_times=lambda pids: {p: start_time(p) for p in pids},
                                 exit_code=lambda p, posix: 0 if world["dead"] else None, group_alive=group_alive,
                                 pid_alive=lambda pid: True, kill=lambda pid, sig: sent.append((pid, int(sig), pid in reused)),
                                 sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        assert reused == {20}, (name, "the PID was never reused")
        assert not [s for s in sent if s[2]], (name, sent)
        assert (21, kill_sig, False) in sent, (name, sent)  # the one that is still ours is stopped


def test_a_listed_descendant_gets_sigterm_only_while_its_start_time_is_the_one_read_when_listed():
    from agent_loop import server as server_mod
    term = int(server_mod.signal.SIGTERM)
    for name, start_time, only_term, expected in (
            ("start time unchanged", lambda pid, n: "t", True, [(20, term)]),
            ("start time changed before SIGTERM", lambda pid, n: "t" if n == 1 else "u", False, []),
            ("start time unreadable when listed: SIGTERM, never SIGKILL", lambda pid, n: None, False, [(20, term)])):
        kills = []
        _stop_in_a_world(listed=(20,), start_time=start_time, kills=kills, alive_kids=True, member_until=0)
        got = [k for k in kills if k[1] == term] if only_term else kills  # the later rows: no SIGKILL either
        assert got == expected, (name, kills)


def test_a_posix_group_that_ignores_sigterm_gets_sigkill_after_the_launcher_exited():
    from agent_loop import server as server_mod
    term, kill = server_mod.signal.SIGTERM, server_mod._SIGKILL
    for name, dies_on, expected in [("goes on SIGTERM", term, [term]), ("ignores SIGTERM", kill, [term, kill])]:
        now, signals = [0.0], []
        with mock.patch.object(server_mod, "_signal_group", lambda proc, sig: signals.append(sig)):
            server_mod.stop_tree(_ExitedRoot(0), posix=True, exit_code=lambda p, posix: p.poll(),
                                 group_alive=lambda pgid: dies_on not in signals,
                                 sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        assert signals == expected, (name, signals)


class _UnreapedProc:
    """A launcher that has exited but is not reaped: only poll() reaps it."""
    pid = 10

    def __init__(self, reaped=False):
        self.log = []
        self.returncode = 0 if reaped else None

    def poll(self):
        self.log.append("reap")
        self.returncode = 0
        return 0


def test_a_posix_launcher_is_signalled_while_unreaped_and_reaped_only_after_the_stop():
    from agent_loop import server as server_mod
    proc = _UnreapedProc()
    log, members = proc.log, [True]

    def exit_code(p, posix):
        log.append("exit check")
        return 0

    def group_alive(pgid):
        log.append("group check")
        return members[0]

    def group_signal(p, sig):
        log.append(("killpg", sig))
        members[0] = False
    with mock.patch.object(server_mod, "_signal_group", group_signal):
        server_mod.stop_tree(proc, posix=True, exit_code=exit_code, group_alive=group_alive,
                             sleep=lambda s: None, clock=lambda: 0.0)
    assert ("killpg", server_mod.signal.SIGTERM) in log and log[-1] == "reap" and log.count("reap") == 1, log
    assert log.index(("killpg", server_mod.signal.SIGTERM)) < log.index("reap"), log


def test_a_posix_launcher_that_was_already_reaped_gets_no_group_signal_only_a_warning():
    from agent_loop import server as server_mod
    sent, warnings = [], []
    with mock.patch.object(server_mod, "_signal_group", lambda p, sig: sent.append(sig)):
        server_mod.stop_tree(_UnreapedProc(reaped=True), posix=True, warn=warnings.append,
                             sleep=lambda s: None, clock=lambda: 0.0)
    assert sent == [] and len(warnings) == 1 and "already reaped" in warnings[0], (sent, warnings)


def test_sigkill_to_the_group_goes_out_while_the_launcher_is_still_unreaped():
    from agent_loop import server as server_mod
    proc, now, sent = _UnreapedProc(), [0.0], []

    def group_signal(p, sig):
        sent.append((sig, "reap" in proc.log))
    with mock.patch.object(server_mod, "_signal_group", group_signal):
        server_mod.stop_tree(proc, posix=True, exit_code=lambda p, posix: None, posix_descendants=lambda pid: [],
                             group_alive=lambda pgid: False, pid_alive=lambda pid: False,
                             sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    assert [s for s, _ in sent] == [server_mod.signal.SIGTERM, server_mod._SIGKILL], sent
    assert not any(reaped for _, reaped in sent) and proc.log == ["reap"], (sent, proc.log)


def test_escalation_server_waits_until_silent_after_stopping_an_exited_launcher_before_it_starts_again():
    from agent_loop import server as server_mod
    events = []
    answers = iter([False, True])  # down; then up after the launch (the wait after the stop asks only the port)
    ports = iter([True, False, False, False])
    server = server_mod.EscalationServer(
        launch=lambda argv, log: events.append("launch") or _FakeProc(), stop=lambda p: events.append("stop"),
        answers=lambda url: events.append("answers") or _lists(next(answers), "big"),
        port_open=lambda url: events.append("port") or next(ports),
        sleep=lambda s: None, clock=lambda: 0.0, register=lambda f: None)
    server.proc = _FakeProc(code=0)
    server.ensure_up(_SPEC.format(url="http://127.0.0.1:1/v1"), {"start": ["x"], "ready_timeout": 5})
    assert events.index("stop") < events.index("port") < events.index("launch"), events
    assert events[events.index("stop") + 1:events.index("launch")] == ["port", "port", "port"], events
    server.shutdown()


def test_exit_code_reads_the_launcher_status_without_reaping_it():
    from agent_loop import server as server_mod
    from unittest import mock

    cases = [
        ("running", None, None, None),
        ("exited with 3", None, SimpleNamespace(si_code=1, si_status=3), 3),
        ("killed by signal 9", None, SimpleNamespace(si_code=server_mod._CLD_KILLED, si_status=9), -9),
        ("dumped by signal 11", None, SimpleNamespace(si_code=server_mod._CLD_DUMPED, si_status=11), -11),
        ("not our child", None, ChildProcessError(), "poll"),
        ("already reaped", 5, None, 5),
    ]
    for name, returncode, waitid_result, want in cases:
        calls = []

        def fake_waitid(*args, _result=waitid_result):
            calls.append(args)
            if isinstance(_result, BaseException):
                raise _result
            return _result

        proc = SimpleNamespace(pid=4321, returncode=returncode, poll=lambda: "poll")
        with mock.patch.object(server_mod, "os", SimpleNamespace(name="posix", waitid=fake_waitid)):
            got = server_mod._exit_code(proc, posix=True)
        assert got == want, f"{name}: _exit_code returned {got!r}, expected {want!r}"
        if name == "already reaped":
            assert calls == [], f"{name}: fake waitid was called {len(calls)} times"
        else:
            assert len(calls) == 1, f"{name}: fake waitid called {len(calls)} times, expected 1"
            args = calls[0]
            assert args[1] == proc.pid, f"{name}: fake waitid pid {args[1]!r}, expected {proc.pid!r}"
            assert args[2] & server_mod._WNOWAIT, f"{name}: fake waitid was not called with WNOWAIT"


def _wait_for_exit_code(proc):
    """What `_exit_code` says once `proc` has exited, asked for 30 s at most; None if it never says."""
    from agent_loop import server as server_mod
    end = time.monotonic() + 30
    while (code := server_mod._exit_code(proc)) is None and time.monotonic() < end:
        time.sleep(0.05)
    return code


def test_the_real_posix_launcher_that_exits_leaving_a_child_is_stopped_and_reaped_after():
    if os.name == "nt":
        return
    from agent_loop import server as server_mod
    code = ("import subprocess, sys\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(c.pid, flush=True)\n")  # the launcher exits; the child stays in its process group
    proc = server_mod.launch([sys.executable, "-c", code], _SCRATCH / "real-posix-leftover.log")
    try:
        assert _wait_for_exit_code(proc) == 0 and proc.returncode is None, proc.returncode  # exited, not reaped
        child = int((_SCRATCH / "real-posix-leftover.log").read_text().split()[-1])
        assert server_mod._pid_alive(child)
        server_mod.stop_tree(proc)
        assert proc.returncode == 0, proc.returncode  # reaped after the stop
        assert not server_mod._group_alive(proc.pid)
        end = time.monotonic() + 30  # the killed child is a zombie until the system's init reaps it
        while server_mod._pid_alive(child) and time.monotonic() < end:
            time.sleep(0.05)
        assert not server_mod._pid_alive(child)
    finally:
        if proc.returncode is None:
            server_mod.stop_tree(proc)


def test_exit_code_reads_a_real_childs_exit_and_signal_twice_without_reaping_it():
    if os.name == "nt":
        return
    import signal
    from agent_loop import server as server_mod
    rows = {"exit 3": ("raise SystemExit(3)", None, 3), "exit 255": ("raise SystemExit(255)", None, 255),
            "SIGKILL": ("import time; time.sleep(60)", signal.SIGKILL, -9)}
    for name, (code, sig, want) in rows.items():
        proc = server_mod.launch([sys.executable, "-c", code], _SCRATCH / "real-exit-code.log")
        try:
            if sig:
                proc.send_signal(sig)
            got = [_wait_for_exit_code(proc), server_mod._exit_code(proc)]
            assert got == [want, want] and proc.returncode is None, (name, got, proc.returncode)
            assert proc.wait(timeout=30) == want, (name, proc.returncode)
        finally:
            proc.kill()
            proc.wait(timeout=30)


def test_the_real_windows_job_stops_the_child_an_exited_launcher_left():
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    from agent_loop import server as server_mod
    log, go = _SCRATCH / "real-job.log", _SCRATCH / "real-job.go"
    log.unlink(missing_ok=True)
    go.unlink(missing_ok=True)
    # the launcher starts its child only after `go`, long after it was resumed, so the job must hold a child
    # that appears later; then the launcher exits
    code = ("import os, subprocess, sys, time\n"
            "while not os.path.exists(sys.argv[1]):\n"
            "    time.sleep(0.05)\n"
            "c = subprocess.Popen([sys._base_executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(c.pid, flush=True)\n")
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    # the interpreter itself, with no venv stub in between
    proc = server_mod.launch([sys._base_executable, "-c", code, str(go)], log)
    child = None
    try:
        go.write_text("go")
        proc.wait()  # no time bound: the launcher exits once it sees `go`, and `finally` stops it if this test fails
        pid = int(log.read_text().split()[-1])
        child = kernel32.OpenProcess(0x101001, False, pid)  # SYNCHRONIZE | QUERY | TERMINATE; a handle cannot be reused
        assert child and kernel32.WaitForSingleObject(child, 0) == 0x102, pid  # still running
        server_mod.stop_tree(proc)
        assert kernel32.WaitForSingleObject(child, 0xFFFFFFFF) == 0, pid  # gone (INFINITE: no time bound)
        ended = wintypes.DWORD()
        assert kernel32.GetExitCodeProcess(child, ctypes.byref(ended)), pid
        assert ended.value == 1, (pid, ended.value)  # ended by the job; its own sleep would end with 0
    finally:
        server_mod.stop_tree(proc)
        if child:
            kernel32.TerminateProcess(child, 1)  # does nothing to one that has exited
            kernel32.CloseHandle(child)


def test_the_real_windows_job_holds_a_child_the_launcher_starts_at_once():
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    from agent_loop import server as server_mod
    log = _SCRATCH / "real-job-at-once.log"
    log.unlink(missing_ok=True)
    # the launcher starts its child at once, with no waiting file, so it must already be in the job
    code = ("import subprocess, sys\n"
            "c = subprocess.Popen([sys._base_executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(c.pid, flush=True)\n")
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    kernel32.IsProcessInJob.restype = wintypes.BOOL
    # the interpreter itself, with no venv stub in between
    proc = server_mod.launch([sys._base_executable, "-c", code], log)
    child = None
    try:
        proc.wait()  # the launcher exits at once once resumed
        pid = int(log.read_text().split()[-1])
        child = kernel32.OpenProcess(0x101001, False, pid)  # a handle cannot be reused
        assert child, pid
        inside = wintypes.BOOL()
        assert kernel32.IsProcessInJob(child, proc.job, ctypes.byref(inside)), pid
        assert inside.value, pid  # in the job before the child could start
        server_mod.stop_tree(proc)
        assert kernel32.WaitForSingleObject(child, 0xFFFFFFFF) == 0, pid  # gone (INFINITE: no time bound)
        ended = wintypes.DWORD()
        assert kernel32.GetExitCodeProcess(child, ctypes.byref(ended)), pid
        assert ended.value == 1, (pid, ended.value)  # ended by the job; its own sleep would end with 0
    finally:
        server_mod.stop_tree(proc)
        if child:
            kernel32.TerminateProcess(child, 1)  # does nothing to one that has exited
            kernel32.CloseHandle(child)


def test_the_real_posix_process_helpers_see_and_signal_a_real_child():
    if os.name == "nt":
        return
    from agent_loop import server as server_mod
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert child.pid in server_mod._posix_descendants(os.getpid())
        assert server_mod._pid_alive(child.pid)
    finally:
        child.kill()
        child.wait()
    assert not server_mod._pid_alive(child.pid)  # reaped
    server_mod._kill_pid(child.pid, server_mod.signal.SIGTERM)  # a gone PID is not an error


def test_the_real_port_check_sees_a_listener_and_survives_a_bad_address():
    import socket
    from agent_loop import server as server_mod
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        assert server_mod._port_open(f"http://127.0.0.1:{listener.getsockname()[1]}/v1") is True
    assert server_mod._port_open("http://[::1/v1") is False  # not an address: ValueError inside, not raised


def test_ollama_gpu_only_must_be_true_or_false():
    from agent_loop import config
    path = _SCRATCH / "gpu-only-config.yaml"
    path.write_text("ollama_gpu_only: \"yes\"\n", encoding="utf-8")
    try:
        config.load_config(path, env={"AGENT_LOOP_NO_LOCAL_CONFIG": "1"})
        raise AssertionError("a non-boolean ollama_gpu_only was accepted")
    except ValueError as exc:
        assert "ollama_gpu_only" in str(exc), exc
    path.write_text("ollama_gpu_only: true\n", encoding="utf-8")
    assert config.load_config(path, env={"AGENT_LOOP_NO_LOCAL_CONFIG": "1"})["ollama_gpu_only"] is True
    assert config.DEFAULTS["ollama_gpu_only"] is False  # off unless a machine turns it on


def test_escalation_server_setting_is_checked_when_the_config_loads():
    from agent_loop import config
    base = _SCRATCH / "esc-server-config.yaml"

    def load(text):
        base.write_text(text, encoding="utf-8")
        return config.load_config(base, env={})

    assert load("models: {lead: 'ollama:a'}\n")["escalation_server"] is None  # off unless named
    loaded = load("escalation_server: {start: ['x.bat', '--run']}\n")["escalation_server"]
    assert loaded == {"start": ["x.bat", "--run"], "ready_timeout": 300}, loaded
    for bad in ("escalation_server: x.bat", "escalation_server: {start: x.bat}", "escalation_server: {start: []}",
                "escalation_server: {start: ['x.bat', 3]}", "escalation_server: {start: ['x.bat'], ready_timeout: 0}",
                "escalation_server: {start: ['x.bat'], ready_timeout: true}",
                "escalation_server: {start: ['x.bat'], redy_timeout: 5}"):
        try:
            load(bad + "\n")
            raise AssertionError(f"accepted: {bad}")
        except ValueError:
            pass


def _project(tmp, files):
    for name, text in files.items():
        f = tmp / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(text.encode("utf-8"))
    return tmp


def test_copy_project_skips_junk_and_refuses_symlinks_and_size():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    src = _project(root / "src", {"a.py": "x = 1\n", "pkg/b.py": "y = 2\n",
                                  ".git/config": "secret", "__pycache__/a.pyc": "junk",
                                  ".venv/lib.py": "junk"})
    dest = root / "ws"
    workspace.copy_project(src, dest, max_bytes=10_000)
    assert workspace.project_files(dest) == ["a.py", "pkg/b.py"], workspace.project_files(dest)
    assert not (dest / ".git").exists() and not (dest / ".venv").exists()
    for bad, kwargs in [(dest, {"max_bytes": 10_000}), (root / "big", {"max_bytes": 3})]:
        try:
            workspace.copy_project(src, bad, **kwargs)
        except workspace.WorkspaceError:
            continue
        raise AssertionError("expected WorkspaceError")


def test_apply_blocks_writes_files_and_rejects_hostile_paths():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    ws = _project(root / "ws", {"keep.py": "old\n", "sub/x.py": "x\n"})
    outside = root / "evil.py"
    fence = "`" * 3
    reply = NL.join([
        "Here you go.",
        fence + "pkg/new.py", "print('hi')", fence,
        fence + "keep.py", "new content", fence,
        fence + "../evil.py", "owned", fence,
        fence + "/etc/passwd", "owned", fence,
        fence + "C:/Windows/evil.py", "owned", fence,
        fence + "back" + chr(92) + "slash.py", "owned", fence,
        fence + ".git/hooks/pre-commit", "owned", fence,
        fence + "python", "print('a bare language fence is not a file')", fence,
    ])
    result = workspace.apply_blocks(ws, reply)
    assert result.written == ["pkg/new.py", "keep.py"], result
    assert len(result.errors) == 5, result.errors
    assert (ws / "keep.py").read_bytes() == b"new content\n"
    assert b"\r" not in (ws / "pkg" / "new.py").read_bytes(), "must not write CRLF"
    assert not outside.exists() and not (ws / ".git").exists()

    empty = workspace.apply_blocks(ws, "I refuse to write any blocks")
    assert not empty.written and "no file blocks" in empty.errors[0], empty

    too_many = NL.join(fence + f"f{i}.py" + NL + "x" + NL + fence for i in range(workspace.MAX_BLOCKS + 1))
    assert not workspace.apply_blocks(ws, too_many).written


def test_apply_blocks_rejects_symlink_escape():
    import os, pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    ws = _project(root / "ws", {"a.py": "x\n"})
    outside = root / "outside"
    outside.mkdir()
    try:
        os.symlink(outside, ws / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        print("  (symlinks not permitted here - skipped)")
        return
    fence = "`" * 3
    result = workspace.apply_blocks(ws, fence + "link/pwn.py" + NL + "owned" + NL + fence)
    assert not result.written and result.errors, result
    assert not (outside / "pwn.py").exists()


def _fenced(label, *lines):
    return NL.join(["`" * 3 + label, *lines, "`" * 3])


_CALC = "def add(a, b):\n    return a - b\n\n\ndef sub(a, b):\n    return a - b\n"
_BOTH = ("def add(a, b):", "    return a + b", "def sub(a, b):", "    return a - b")


def test_apply_blocks_places_an_unlabelled_python_block_only_when_its_file_is_certain():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    block = _fenced("python", *_BOTH)
    calc = {"calc.py": _CALC}
    reexport = {"compare.py": "def compare(a, b):\n    return 0\n",
                "pkg/__init__.py": "from .compare import compare\n"}
    module_block = _fenced("python", "def compare(a, b):", "    return 1")
    init_block = _fenced("py", "from .compare import compare", "__all__ = ['compare']")
    deep = _fenced("python", *_BOTH, "x = " + "(" * 10_000 + ")" * 10_000)
    long_chain = _fenced("python", *_BOTH, "x = 1" + "+1" * 40_000)
    two = {"a.py": "def add(a, b):\n    return 0\n", "s.py": "def sub(a, b):\n    return 0\n"}
    good = _fenced("python", "def add(a, b):", "    return 1") + NL
    cut = NL.join(["def sub(a, b):", "    return 1"])
    tick, wave = "`" * 3, "~" * 3
    # name: (original files, reply, files written)
    placed = {
        "one block": (calc, block, ["calc.py"]),
        "labels in any case": (reexport, _fenced("Python", "def compare(a, b):", "    return 1")
                               + NL + _fenced("PY", "from x import compare"), ["compare.py", "pkg/__init__.py"]),
        "module and its __init__": (reexport, module_block + NL + init_block, ["compare.py", "pkg/__init__.py"]),
        "odd escape": (calc, _fenced("python", *_BOTH, 'x = "\\d"'), ["calc.py"]),
        "odd escape in the original": ({"calc.py": _CALC + '"\\d"\n'}, block, ["calc.py"]),
        "async and class": ({"a.py": "async def f():\n    pass\n\n\nclass C:\n    pass\n"},
                            _fenced("python", "async def f():", "    pass", "class C:", "    x = 1"), ["a.py"]),
        "import alias": ({"a.py": "import os as system\n"}, _fenced("python", "import sys as system"), ["a.py"]),
        "opener in a docstring": (two, _fenced("python", "def add(a, b):", '    """', "    " + tick + "python",
                                               '    """') + NL + "Done.", ["a.py"]),
    }
    def py(*lines):
        return _fenced("python", *lines)

    def mod(*top):  # m.py: the given top-level lines, then one function
        return {"m.py": NL.join([*top, "def f():", "    pass", ""])}

    f = ("def f():", "    return 1")
    deep_target = "(" * 200 + "A" + ",)" * 200 + " = x"  # the most open brackets ast.parse takes
    consts = {"k.py": "A = 1\nB = 2\n"}
    os_init = {"pkg/__init__.py": "import os\n"}
    all_init = {"pkg/__init__.py": "from .c import f\n__all__ = ['f']\n"}
    with_os = {"compare.py": "def compare(a, b):\n    return 0\n", **os_init}
    placed.update({
        "constant with another value": (mod("LIMIT = 3"), py("LIMIT = 4", *f), ["m.py"]),
        "annotated constant kept": (mod("LIMIT: int = 3"), py("LIMIT = 4", *f), ["m.py"]),
        "attribute and subscript targets": (mod("import os", "os.x = 1", "os.environ['y'] = '2'"),
                                            py("import os", *f), ["m.py"]),
        "bare annotation in the original": (mod("X: int"), py(*f), ["m.py"]),
        "constant under if": (mod("if 1:", "    X = 1"), py(*f), ["m.py"]),
        "type alias kept": (mod("type X = int"), py("type X = str", *f), ["m.py"]),
        "comprehension in a subscript target": (mod("d = {}", "d[[k for k in 'a'][0]] = 1"), py("d = {}", *f),
                                                ["m.py"]),
        "deep tuple target kept": (mod(deep_target), py("A = 1", *f), ["m.py"]),
        "constants only": (consts, py("A = 3", "B = 4"), ["k.py"]),
        "imports only": (os_init, py("import os"), ["pkg/__init__.py"]),
        "function file beside an imports-only one": (with_os, py("import os", "def compare(a, b):", "    return 1"),
                                                     ["compare.py"]),
    })
    none = "no file blocks found"
    # name: (original files, reply, start of the error)
    refused = {
        "bash block before": (two, _fenced("bash", "pytest") + NL + good, none),
        "bash block between": (two, good + _fenced("bash", "pytest") + NL + _fenced("python", cut), none),
        "syntax error": (calc, _fenced("python", *_BOTH, "def ("), none),
        "null byte": (calc, _fenced("python", *_BOTH, "x = 1\0"), none),
        "lone surrogate": (calc, _fenced("python", *_BOTH, "x = '\ud800'"), none),
        "deep nesting": (calc, deep, none),
        "long operator chain": (calc, long_chain, None),
        "one of two functions": (calc, _fenced("python", "def add(a, b):", "    return 0"), none),
        "matches two files": ({"calc.py": _CALC, "other.py": _CALC}, block, none),
        "two blocks for one file": (calc, block + NL + block, none),
        "one good one bad": (calc, block + NL + _fenced("python", "def nothing():", "    pass"), none),
        "import instead of def": (calc, _fenced("python", "from x import add, sub"), none),
        "class instead of def": (calc, _fenced("python", "class add: pass", "class sub: pass"), none),
        "def instead of import": (reexport, _fenced("python", "def other(): pass", "compare = 1"), none),
        "empty original": ({"empty.py": ""}, block, none),
        "async function missing": ({"a.py": "async def f():\n    pass\n\n\ndef g():\n    pass\n"},
                                   _fenced("python", "def g():", "    pass"), none),
        "unparsable original": ({"calc.py": _CALC + "def (\n"}, block, none),
        "oversize original": ({"calc.py": _CALC + "#" * workspace.MAX_FILE_BYTES + "\n"}, block, none),
        "not a .py file": ({"calc.txt": _CALC}, block, none),
        "only text": (calc, "I fixed add().", none),
        "unlabelled other language": (calc, _fenced("text", *_BOTH), none),
        "python never closed": (two, good + tick + "python" + NL + cut, none),
        "path never closed": (two, good + tick + "s.py" + NL + cut, none),
        "closing line has a word": (two, good + tick + "python" + NL + cut + NL + tick + " end", none),
        "label and a title": (two, good + _fenced("python s.py", cut), none),
        "indented fence": (two, good + NL.join(["  " + tick + "python", cut, "  " + tick]), none),
        "four backticks": (two, good + "`" + tick + "python" + NL + cut, none),
        "tilde fence": (two, good + wave + "python" + NL + cut, none),
        "cut after the opener": (two, good + tick + "python", none),
        "CRLF cut-off": (two, good + chr(13) + NL + tick + "python" + chr(13) + NL + cut, none),
        "backtick in the title": (two, good + tick + "python `s.py`" + NL + cut, none),
        "swallowed by another block": (two, good + tick + "bash" + NL + "ls" + NL + _fenced("python", cut), none),
        "bare fence left open": (two, good + tick, none),
        "mid-line opener": (two, good + "Now s.py: " + tick + "python" + NL + cut, none),
        "list marker": (two, good + "- " + tick + "python" + NL + cut, none),
        "quote marker": (two, good + "> " + tick + "python" + NL + cut, none),
        "bare fence, code cut off": (two, good + tick + NL + cut, none),
        "bare fence after Done": (two, good + "Done. " + tick, none),
        "mid-line tildes": (two, good + "see " + wave, none),
        "complete bash block": (two, good + _fenced("bash", "pytest"), none),
        "constant dropped": (mod("LIMIT = 3"), py(*f), none),
        "annotated constant dropped": (mod("LIMIT: int = 3"), py(*f), none),
        "bare annotation in the block": (mod("X = 1"), py("X: int", *f), none),
        "tuple target dropped": (mod("A, B = 1, 2"), py("A = 1", *f), none),
        "list target dropped": (mod("[A, B] = 1, 2"), py("A = 1", *f), none),
        "starred target dropped": (mod("A, *B = 1, 2"), py("A = 1", *f), none),
        "chained target dropped": (mod("A = B = 1"), py("A = 1", *f), none),
        "new module against an imports-only file": (os_init, py("import os", *f), none),
        "import and __all__ file given a function": (all_init, py("from .c import f", "__all__ = ['f']", *f), none),
        "imports-only file given a class": (os_init, py("import os", "class C:", "    pass"), none),
        "empty original, block without code": ({"empty.py": ""}, py("x = 1"), none),
        "type alias dropped": (mod("type X = int"), py(*f), none),
        "nested target dropped": (mod("(A, [B, (C, *D)]) = x"), py("A = B = C = 1", *f), none),
        "deep tuple target dropped": (mod(deep_target), py(*f), none),
    }
    for number, (name, (files, reply, expected)) in enumerate({**placed, **refused}.items()):
        orig = _project(root / str(number) / "orig", files)
        ws = root / str(number) / "ws"
        workspace.copy_project(orig, ws, max_bytes=1_000_000)
        result = workspace.apply_blocks(ws, reply, original=orig)
        if name in placed:
            assert sorted(result.written) == expected and not result.errors, (name, result)
            continue
        assert not result.written and len(result.errors) == 1, (name, result)
        assert expected is None or result.errors[0].startswith(expected), (name, result)
        for file, text in files.items():
            assert (ws / file).read_bytes() == text.encode("utf-8"), (name, file)


def test_apply_blocks_unlabelled_block_limits_and_path_blocks():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())

    def run(name, files, reply, **kw):
        orig = _project(root / name / "orig", files)
        ws = root / name / "ws"
        workspace.copy_project(orig, ws, max_bytes=1_000_000)
        return workspace.apply_blocks(ws, reply, original=orig, **kw), orig, ws

    def numbered(count):
        files = {f"m{i}.py": f"def f{i}():\n    pass\n" for i in range(count)}
        return files, NL.join(_fenced("python", f"def f{i}():", "    return 1") for i in range(count))

    result, _, _ = run("max", *numbered(workspace.MAX_BLOCKS))
    assert len(result.written) == workspace.MAX_BLOCKS and not result.errors, result
    result, _, _ = run("over", *numbered(workspace.MAX_BLOCKS + 1))
    over = f"{workspace.MAX_BLOCKS + 1} files in one reply; the limit is {workspace.MAX_BLOCKS}"
    assert not result.written and result.errors == [over], result

    bad = _fenced("python", "def (")  # the limits are checked before anything is parsed
    result, _, _ = run("over unparsed", {"a.py": "x = 1\n"}, NL.join([bad] * (workspace.MAX_BLOCKS + 1)))
    assert result.errors == [over], result
    result, _, _ = run("big unparsed", {"a.py": "x = 1\n"}, _fenced("python", "(" * workspace.MAX_FILE_BYTES))
    assert f"is over {workspace.MAX_FILE_BYTES} bytes" in result.errors[0], result

    head = "def f():" + NL + "    pass" + NL + "#"
    for name, extra in (("fits", 0), ("too big", 1)):
        body = head + "x" * (workspace.MAX_FILE_BYTES - len(head) - 1 + extra)  # the block ends in one newline
        result, _, _ = run(name, {"a.py": "def f():\n    pass\n"}, _fenced("python", body))
        if extra:
            assert not result.written and f"is over {workspace.MAX_FILE_BYTES} bytes" in result.errors[0], result
        else:
            assert result.written == ["a.py"] and not result.errors, result

    with mock.patch.object(workspace.ast, "parse", side_effect=MemoryError):
        result, _, ws = run("no memory", {"a.py": "x = 1\n"}, _fenced("python", "x = 2"))
    assert not result.written and result.errors[0].startswith("no file blocks found"), result
    assert (ws / "a.py").read_bytes() == b"x = 1\n"

    files = {"calc.py": _CALC}
    result, _, ws = run("path", files, _fenced("new.py", "z = 1") + NL + _fenced("python", *_BOTH))
    assert result.written == ["new.py"] and not result.errors, result
    assert (ws / "calc.py").read_bytes() == _CALC.encode(), "the python block is ignored"

    orig = _project(root / "off" / "orig", files)
    result = workspace.apply_blocks(orig, _fenced("python", *_BOTH))  # no original folder: the rule is off
    assert not result.written and result.errors[0].startswith("no file blocks found"), result
    assert (orig / "calc.py").read_bytes() == _CALC.encode()


def test_apply_blocks_never_places_an_unlabelled_block_in_a_protected_or_missing_file():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    reply = _fenced("python", *_BOTH)
    for number, (name, protected) in enumerate((("test_calc.py", []), ("test_calc.py", ["other.py"]),
                                                ("tests/helpers.py", []), ("calc.py", ["calc.py"]))):
        orig = _project(root / str(number), {name: _CALC})
        ws = root / f"ws{number}"
        workspace.copy_project(orig, ws, max_bytes=10_000)
        result = workspace.apply_blocks(ws, reply, protected=protected, original=orig)
        assert not result.written and not result.skipped and result.errors, (name, protected, result)
        assert (ws / name).read_bytes() == _CALC.encode(), name

    orig = _project(root / "orig", {"calc.py": _CALC})
    for number, text in enumerate(("def (\n", _CALC + "def helper():\n    pass\n")):  # an earlier lap's file
        ws = _project(root / f"lap{number}", {"calc.py": text})
        result = workspace.apply_blocks(ws, reply, original=orig)
        assert result.written == ["calc.py"] and not result.errors, (text, result)

    ws = _project(root / "gone", {"keep.py": "x = 1\n"})
    result = workspace.apply_blocks(ws, reply, original=orig)
    assert not result.written and result.errors and not (ws / "calc.py").exists(), result


def test_apply_blocks_never_places_an_unlabelled_block_in_a_symlinked_file():
    import os, pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    outside = _project(root / "outside", {"calc.py": _CALC})
    orig = _project(root / "orig", {"keep.py": "x = 1\n"})
    ws = _project(root / "ws", {"calc.py": _CALC})
    try:
        os.symlink(outside / "calc.py", orig / "calc.py")
    except (OSError, NotImplementedError):
        print("  (symlinks not permitted here - skipped)")
        return
    result = workspace.apply_blocks(ws, _fenced("python", *_BOTH), original=orig)
    assert not result.written and result.errors, result
    assert (ws / "calc.py").read_bytes() == _CALC.encode()

    # a symlink in the workspace refuses the whole reply, the block for the ordinary file too
    orig = _project(root / "orig2", {"calc.py": _CALC, "keep.py": "def keep():\n    pass\n"})
    ws = _project(root / "ws2", {"keep.py": "old\n"})
    os.symlink(outside / "calc.py", ws / "calc.py")
    reply = _fenced("python", "def keep():", "    return 1") + NL + _fenced("python", *_BOTH)
    result = workspace.apply_blocks(ws, reply, original=orig)
    assert not result.written and result.errors, result
    assert (ws / "keep.py").read_bytes() == b"old\n" and (outside / "calc.py").read_bytes() == _CALC.encode()


def _assert_git_applies(patch_path, folder):
    """`git apply --check` as outside any repository. Scratch folders sit inside this one, where git
    may skip the paths of a `diff --git` patch (what this tool writes) and exit 0 whatever it says."""
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": folder.resolve().parent.as_posix()}
    check = subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--check", "--verbose", str(patch_path)],
                           cwd=folder, env=env, capture_output=True, text=True)
    assert check.returncode == 0 and "Skipped" not in check.stderr, check.stderr


def test_context_and_patch():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    orig = _project(root / "orig", {"app.py": "def f():\n    return 1\n", "test_app.py": "from app import f\n",
                                    "notes.bin": "binary-ish"})
    ws = root / "ws"
    workspace.copy_project(orig, ws, max_bytes=10_000)
    ctx = workspace.build_context(ws, budget=10_000)
    assert "### app.py" in ctx and "### test_app.py" in ctx and "notes.bin" not in ctx, ctx
    assert ctx.index("### test_app.py") < ctx.index("### app.py"), "tests come first"
    small = workspace.build_context(ws, budget=40)
    assert "not shown" in small, small

    fence = "`" * 3
    workspace.apply_blocks(ws, NL.join([fence + "app.py", "def f():", "    return 2", fence,
                                       fence + "new.py", "z = 1", fence]))
    patch = workspace.make_patch(orig, ws)
    assert "diff --git a/app.py b/app.py" in patch and "-    return 1" in patch and "+    return 2" in patch, patch
    assert "new file mode 100644" in patch and "+++ b/new.py" in patch, patch
    assert "test_app.py" not in patch
    # the patch is real git-apply input, and applies cleanly to the original
    import shutil, subprocess
    if shutil.which("git"):
        (root / "p.patch").write_bytes(patch.encode("utf-8"))
        _assert_git_applies(root / "p.patch", orig)


def test_no_personal_data_in_repo_files():
    """Privacy gate: no home-directory paths, emails or key-shaped strings in committed files."""
    import re, shutil, pathlib
    if not shutil.which("git"):
        return
    BS = chr(92)
    repo = pathlib.Path(__file__).resolve().parent
    files = (subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                            cwd=repo, capture_output=True, text=True).stdout.split(NL))
    patterns = {
        "home directory path": re.compile(
            "[A-Za-z]:" + BS * 2 + "Users" + BS * 2 + "|/Users/[A-Za-z]|/home/[a-z]"),
        "email address": re.compile(r"[\w.+-]+@(?!users\.noreply\.github\.com)[\w-]+\.[a-z]{2,}"),
        "key-shaped string": re.compile(r"sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"),
    }
    hits = []
    for name in filter(None, files):
        path = repo / name
        if not path.is_file() or path.suffix in {".pyc", ".sqlite"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, rx in patterns.items():
            if name == "_smoke_test.py":
                continue  # this file contains the patterns themselves
            for m in rx.finditer(text):
                hits.append(f"{name}: {label}: {m.group(0)!r}")
    assert not hits, hits


@contextlib.contextmanager
def _docker_mode(verified=True):
    """Pretend Docker is the sandbox. `verified` skips the one-per-process self-check probe,
    which tests that mock subprocess would otherwise have to answer."""
    with mock.patch.object(checks, "SANDBOX", "docker"), mock.patch.object(checks, "_VERIFIED", verified):
        yield


def test_requirement_validation_rejects_anything_but_plain_specifiers():
    ok = ["six==1.17.0", "requests[socks]>=2,<3", "numpy", "Flask~=3.0", "a.b-c_d != 1.0"]
    assert sandbox.validate_requirements(ok) == [r.strip() for r in ok]
    for bad in ["-r other.txt", "-e .", "--index-url http://evil", "https://evil/x.whl",
                "git+https://github.com/x/y", "pkg @ https://evil/x.whl", "pkg; python_version<'3'",
                "pkg==1.0 && rm -rf /", "pkg==$(id)", "", "./local", "pkg==1.0\nevil"]:
        try:
            sandbox.validate_requirements([bad])
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    a, b = sandbox.image_tag(["b==1", "a==2"]), sandbox.image_tag(["a==2", "b==1"])
    assert a == b and a != sandbox.image_tag(["a==2"]), "tag depends on the set, not the order"


def test_requirement_validation_rejects_reserved_pytest_names():
    assert sandbox.validate_requirements(["six==1.17.0", "pytest-cov", "pytest_mock>=3"])
    for bad in ["pytest==8.0", "PyTest>=8", "pytest[testing]==8", "Pluggy==1.0", "_pytest",
                "iniconfig==2.0", "Packaging>=20", "pygments", "pytest.", "pytest_", "Pluggy-==1",
                "pygments.._-"]:
        try:
            sandbox.validate_requirements([bad])
        except ValueError:
            continue
        raise AssertionError(f"accepted reserved {bad!r}")


def test_project_docker_command_is_locked_down_with_a_readonly_mount():
    import pathlib, tempfile
    ws = pathlib.Path(tempfile.mkdtemp())
    cmd = sandbox.project_docker_cmd("n1", ws, "img", "pytest -q tests")
    joined = " ".join(cmd)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges",
                 "--pids-limit", "--memory", "--user 65534", "target=/work,readonly", "-w /work"):
        assert flag in joined, (flag, joined)
    assert cmd[cmd.index("img") + 1:] == ["python", "-I", "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "tests"], cmd
    assert cmd.count("--mount") == 1 and "-v" not in cmd and "--volume" not in cmd
    assert "/var/run/docker.sock" not in joined
    try:
        sandbox.project_docker_cmd("n", ws, "img", "   ")
    except ValueError:
        pass
    else:
        raise AssertionError("empty test command must be rejected")


def test_project_tests_build_once_fail_closed_and_kill_on_timeout():
    import pathlib, tempfile
    ws = pathlib.Path(tempfile.mkdtemp())
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="")      # not built yet
        if cmd[:2] == ["docker", "build"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[:2] == ["docker", "run"]:
            return SimpleNamespace(returncode=0, stdout="3 passed", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with _docker_mode(), mock.patch.object(sandbox.subprocess, "run", fake_run):
        ok, out = sandbox.run_project_tests(ws, "pytest", ["six==1.17.0"])
    assert ok and out == "3 passed", out
    kinds = [c[1] for c in calls]
    assert kinds == ["image", "build", "run"], kinds
    build = calls[1]
    base = f"BASE={checks.CONFIG['sandbox_image']}"
    assert base in build and "@sha256:" in base, build      # the sandbox base is pinned by digest
    assert build.index("-t") < len(build) - 1, build

    # hostile requirement never reaches docker
    calls.clear()
    with _docker_mode(), mock.patch.object(sandbox.subprocess, "run", fake_run):
        ok, out = sandbox.run_project_tests(ws, "pytest", ["--index-url http://evil"])
    assert not ok and "plain requirement" in out and not calls, (out, calls)

    # failed build fails closed, no run
    def failing_build(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0 if cmd[1] != "build" and cmd[1] != "image" else 1,
                               stdout="", stderr="boom")
    calls.clear()
    with _docker_mode(), mock.patch.object(sandbox.subprocess, "run", failing_build):
        ok, out = sandbox.run_project_tests(ws, "pytest", [])
    assert not ok and "build failed" in out and all(c[1] != "run" for c in calls), (out, calls)

    # timeout kills the container by name
    calls.clear()

    def hang(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, 1)
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    with _docker_mode(), mock.patch.object(sandbox.subprocess, "run", hang):
        ok, out = sandbox.run_project_tests(ws, "pytest", [])
    run = next(c for c in calls if c[:2] == ["docker", "run"])
    assert not ok and "timeout" in out and calls[-1] == ["docker", "kill", run[run.index("--name") + 1]], calls

    # local mode is refused for real projects; missing docker fails closed
    with mock.patch.object(checks, "SANDBOX", "local"):
        assert "need `sandbox: docker`" in sandbox.run_project_tests(ws, "pytest", [])[1]

    def no_docker(cmd, **kw):
        raise FileNotFoundError("docker")
    with _docker_mode(), mock.patch.object(sandbox.subprocess, "run", no_docker):
        ok, out = sandbox.run_project_tests(ws, "pytest", [])
    assert not ok and "install Docker" in out, out


def _check_workspace_readable(root):
    """The checks of the workspace-permission test, on a folder `root` that exists and is empty. POSIX only."""
    import stat
    from agent_loop import workspace as ws_mod
    project, outside = root / "project", root / "outside.txt"
    (project / "pkg" / "sub").mkdir(parents=True)
    private = project / "pkg" / "private.py"
    runnable = project / "pkg" / "sub" / "run.sh"
    private.write_text("x = 1\n", encoding="utf-8")
    runnable.write_text("echo hi\n", encoding="utf-8")
    outside.write_text("secret\n", encoding="utf-8")
    os.chmod(private, 0o600)
    os.chmod(runnable, 0o700)
    os.chmod(outside, 0o600)
    os.chmod(project / "pkg" / "sub", 0o700)
    os.chmod(project / "pkg", 0o700)
    os.symlink(outside, project / "link.txt")  # a link to a file outside the workspace
    locked = project / "locked"                 # a folder its owner cannot enter yet, holding a private file
    locked.mkdir()
    (locked / "inner.py").write_text("y = 2" + chr(10), encoding="utf-8")
    os.chmod(locked / "inner.py", 0o600)
    os.chmod(locked, 0o000)

    ws_mod.make_readable(project)

    def mode(path):
        return stat.S_IMODE(path.stat().st_mode)
    assert mode(private) & 0o044 == 0o044, oct(mode(private))        # another user can read it
    assert mode(private) & 0o111 == 0, oct(mode(private))            # and it did not become executable
    assert mode(project / "pkg") & 0o055 == 0o055, oct(mode(project / "pkg"))  # and enter its folder
    assert mode(project / "pkg" / "sub") & 0o055 == 0o055
    assert mode(runnable) & 0o155 == 0o155, oct(mode(runnable))      # an executable file stays executable, for all
    assert mode(private) & 0o022 == 0 and mode(project / "pkg") & 0o022 == 0, "write bits were added"
    assert mode(outside) == 0o600, oct(mode(outside))                # the link was not followed
    assert mode(locked) & 0o055 == 0o055 and mode(locked / "inner.py") & 0o044 == 0o044, oct(mode(locked))  # entered first


def test_workspace_is_made_readable_for_the_sandbox_user():
    """copy2 keeps a 0600 file at 0600, and the container user (uid 65534) cannot read it. POSIX only."""
    if os.name == "nt":
        return  # Windows has no such modes; Docker Desktop maps them
    root = _SCRATCH / "readable"
    root.mkdir()
    _check_workspace_readable(root)


def test_make_readable_refuses_a_root_that_is_a_link():
    """A workspace that is itself a link - a symlink or a Windows junction - is refused,
    and the sandbox will not run it."""

    def make_junction(target, link):
        if os.name != "nt":
            raise OSError("junctions are Windows only")
        import _winapi
        _winapi.CreateJunction(str(target), str(link))

    cases = (
        ("symlink", lambda target, link: os.symlink(target, link, target_is_directory=True)),
        ("junction", make_junction),
    )
    skipped = []
    for kind, make in cases:
        root = _SCRATCH / "readable-link" / kind
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        (root / "real").mkdir()
        ws = root / "ws"
        try:
            make(root / "real", ws)
        except OSError:
            skipped.append(kind)
            continue
        try:
            workspace.make_readable(ws)
        except workspace.WorkspaceError as exc:
            assert kind in str(exc), f"{kind}: {exc}"
        else:
            raise AssertionError(f"make_readable accepted a workspace that is a {kind}")

        def no_run(*args, **kwargs):
            raise AssertionError(
                "the sandbox ran a command for a workspace it never checked")

        with _docker_mode(), mock.patch.object(sandbox.subprocess, "run", no_run):
            ok, out = sandbox.run_project_tests(ws, "pytest", [])
        assert not ok and kind in out, f"{kind}: {out}"
    if len(skipped) == len(cases):
        raise unittest.SkipTest(
            "no kind of link can be made here: " + ", ".join(skipped))


def test_make_readable_does_not_follow_a_link_that_passes_the_check():
    """A link swapped in after the type check (lstat reports a file or a folder) is still not followed:
    nothing outside the workspace changes mode. POSIX only."""
    if os.name == "nt":
        return  # Windows has no such modes; Docker Desktop maps them
    import stat
    root = _SCRATCH / "readable-lie"
    outside_dir = root / "outside"
    outside_dir.mkdir(parents=True)
    outside = outside_dir / "secret.txt"
    outside.write_text("secret\n", encoding="utf-8")
    os.chmod(outside, 0o600)
    os.chmod(outside_dir, 0o700)
    real_lstat = os.lstat
    lies = {"filelink": stat.S_IFREG, "dirlink": stat.S_IFDIR}

    def lying_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        kind = lies.get(os.path.basename(os.fspath(path)))
        return os.stat_result((kind | 0o755,) + tuple(st)[1:]) if kind else st

    for name, target in [("filelink", outside), ("dirlink", outside_dir)]:
        project = root / f"project-{name}"
        project.mkdir()
        os.symlink(target, project / name)
        with mock.patch.object(os, "lstat", lying_lstat):
            try:
                workspace.make_readable(project)
            except OSError:
                assert name == "dirlink"  # refusing to open a link as a folder is fine; following it is not
        assert stat.S_IMODE(outside.stat().st_mode) == 0o600, (name, oct(outside.stat().st_mode))
        assert stat.S_IMODE(outside_dir.stat().st_mode) == 0o700, (name, oct(outside_dir.stat().st_mode))


def _fake_readable_os(by_folder, fail=None):
    """A fake `os` for `workspace._readable_tree` over `by_folder` (folder tuple -> its entries). `fail(step, folder)`
    may raise for steps "open", "up" (open of ".."), "fstat", "listdir", "lstat" and "chmod"; `closed` counts the closes
    of each fd handed out; `peak` holds the most fds open at once; `flags` holds the flags of every open; `moved` is
    a set of folders whose ".." leads to an imposter (same name, other identity)."""
    import stat

    open_fds = {}  # fd -> the folder the fd stands for
    closed = {}  # fd -> how many times it was closed
    next_fd = [3]
    calls = []
    peak = [0]
    flags_seen = []
    moved = set()
    imposters = set()  # fds opened through ".." from a folder in `moved`
    imposter_id = [0, 1000]  # what their device and inode differ by from the real folder's
    inos = {folder: n + 100 for n, folder in enumerate(by_folder)}

    def hook(step, folder):
        if fail:
            fail(step, folder)

    def open_dir(entry, flags, dir_fd=None):
        flags_seen.append(flags)
        if entry == "..":
            assert dir_fd is not None and open_fds[dir_fd], "went above the root"
            hook("up", open_fds[dir_fd])
            folder = open_fds[dir_fd][:-1]
        else:
            folder = () if dir_fd is None else open_fds[dir_fd] + (entry,)
            assert folder in by_folder, (entry, folder)
            hook("open", folder)
        fd = next_fd[0]
        next_fd[0] = fd + 1
        if entry == ".." and open_fds[dir_fd] in moved:
            imposters.add(fd)
        open_fds[fd] = folder
        closed[fd] = 0
        peak[0] = max(peak[0], len(open_fds))
        return fd

    def f_stat(fd):
        folder = open_fds[fd]
        hook("fstat", folder)
        dev, ino = imposter_id if fd in imposters else (0, 0)
        return SimpleNamespace(st_dev=7 + dev, st_ino=inos[folder] + ino)

    def list_dir(fd):
        hook("listdir", open_fds[fd])
        return tuple(by_folder[open_fds[fd]])

    def l_stat(entry, dir_fd=None):
        folder = () if dir_fd is None else open_fds[dir_fd]
        hook("lstat", folder + (entry,))
        child = by_folder[folder][entry]
        if isinstance(child, dict):
            mode = stat.S_IFDIR | 0o700
        elif child == "link":
            mode = stat.S_IFLNK | 0o777
        else:
            mode = stat.S_IFREG | 0o600
        return SimpleNamespace(st_mode=mode)

    def close_dir(fd):
        assert fd in open_fds, fd
        del open_fds[fd]
        closed[fd] += 1

    def record(chmod_name, dir_fd, mode_fn):
        folder = () if dir_fd is None else open_fds[dir_fd] + (chmod_name,)
        hook("chmod", folder)
        calls.append((folder, mode_fn.__name__))

    fake_os = SimpleNamespace(
        name="posix",
        fspath=os.fspath,
        O_RDONLY=0,
        O_DIRECTORY=2,
        O_NOFOLLOW=4,
        open=open_dir,
        fstat=f_stat,
        listdir=list_dir,
        lstat=l_stat,
        close=close_dir,
    )
    fake_os.closed = closed
    fake_os.peak = peak
    fake_os.flags = flags_seen
    fake_os.moved = moved
    fake_os.imposter_id = imposter_id
    return fake_os, open_fds, calls, record


def test_make_readable_walks_a_tree_of_any_depth_without_recursion():
    """Untrusted model output can build a tree deeper than the recursion limit, so the walk cannot recurse."""
    import stat

    deep = {"x.py": "file"}
    for _ in range(1100):  # above the default recursion limit of 1000, built innermost first
        deep = {"d": deep}
    cases = {"wide": {"a": {"b": {"f.py": "file"}, "h.py": "file"}, "g.txt": "file", "link": "link"}, "deep": deep}

    for name, tree in cases.items():
        root = _SCRATCH / "readable-depth" / name
        root.mkdir(parents=True, exist_ok=True)

        by_folder = {}  # folder (a tuple of entry names from the root) -> the entries it holds

        want = set()  # (folder, function name) pairs the walk must visit
        stack = [((), tree)]
        while stack:
            folder, node = stack.pop()
            by_folder[folder] = node
            want.add((folder, "_read_and_enter"))
            for entry, child in node.items():
                if isinstance(child, dict):
                    stack.append((folder + (entry,), child))
                elif child == "file":
                    want.add((folder + (entry,), "_read_file"))

        fake_os, open_fds, calls, record = _fake_readable_os(by_folder)

        try:
            with mock.patch.object(workspace, "os", fake_os), mock.patch.object(workspace, "_chmod_nofollow", record):
                workspace.make_readable(root)
        except RecursionError:
            assert False, f"{name}: make_readable recursed and died on a deep tree"

        assert set(calls) == want, (name, sorted(set(calls) ^ want)[:5])
        paths = [folder for folder, _ in calls]
        assert len(paths) == len(set(paths)), (name, [p for p in set(paths) if paths.count(p) > 1])
        assert not open_fds, (name, sorted(open_fds))
        assert fake_os.peak[0] <= 2, (name, fake_os.peak[0])  # one folder fd, plus one while moving to the next
        assert fake_os.flags and all(f & 6 == 6 for f in fake_os.flags), (name, set(fake_os.flags))  # never follows a link


def test_readable_tree_closes_every_folder_it_opened_when_any_step_fails():
    """Each row makes one step fail with OSError: the error must reach the caller and no fd may stay open."""
    by_folder = {(): {"d": {}, "f.py": "file"}, ("d",): {"e": {}, "g.py": "file"}, ("d", "e"): {}}
    rows = [
        # name, (step, folder) that fails (None: nothing fails)
        ("nothing fails", None),
        ("open of the root fails", ("open", ())),
        ("listdir of the root fails", ("listdir", ())),
        ("lstat of an entry fails", ("lstat", ("d",))),
        ("chmod of a child folder fails", ("chmod", ("d",))),
        ("open of a child folder fails", ("open", ("d",))),
        ("listdir of a child folder fails while its parent is open", ("listdir", ("d",))),
        ("open of a grandchild folder fails", ("open", ("d", "e"))),
        ("chmod of a file fails", ("chmod", ("d", "g.py"))),
        ("fstat of a child folder fails", ("fstat", ("d",))),
        ("fstat of the root fails", ("fstat", ())),
        ("opening .. fails on the way up", ("up", ("d", "e"))),
        ("opening .. fails on the way up to the root", ("up", ("d",))),
        ("fstat of the folder reached through .. fails", ("fstat", ("d",), "second")),
        (".. is another folder", "moved"),
        (".. is another folder with the same inode on another device", "moved, same inode"),
    ]
    for name, failing in rows:
        seen = {}

        def fail(step, folder, failing=failing, seen=seen):
            if failing is None or str(failing).startswith("moved"):
                return
            if len(failing) == 3:  # the second fstat of that folder, which is the one after going up
                if (step, folder) == failing[:2]:
                    seen[step] = seen.get(step, 0) + 1
                    if seen[step] == 2:
                        raise OSError(5, f"{name}: {step} {folder}")
            elif (step, folder) == failing:
                raise OSError(5, f"{name}: {step} {folder}")

        fake_os, open_fds, calls, record = _fake_readable_os(by_folder, fail)
        if str(failing).startswith("moved"):
            fake_os.moved.add(("d", "e"))  # ".." from d/e opens an imposter of d
            fake_os.imposter_id[:] = [0, 1000] if failing == "moved" else [1, 0]
        root = _SCRATCH / "readable-fail" / "root"
        raised = None
        with mock.patch.object(workspace, "os", fake_os), mock.patch.object(workspace, "_chmod_nofollow", record):
            try:
                workspace._readable_tree(os.fspath(root))
            except (OSError, workspace.WorkspaceError) as exc:
                raised = exc
        if failing is None:
            assert raised is None, (name, raised)
            assert len(fake_os.closed) == 5, (name, fake_os.closed)  # root, d, d/e, then d and the root again going up
        elif str(failing).startswith("moved"):
            assert isinstance(raised, workspace.WorkspaceError), (name, raised)
            assert str(root) not in str(raised), (name, raised)  # no path in the message
        else:
            assert raised is not None and name in str(raised), (name, raised)  # the error itself reaches the caller
        assert not open_fds, (name, sorted(open_fds.values()))  # nothing left open
        assert all(n == 1 for n in fake_os.closed.values()), (name, fake_os.closed)  # each fd closed exactly once


def test_project_tests_make_the_workspace_readable_before_the_container_starts():
    import pathlib, tempfile
    ws = pathlib.Path(tempfile.mkdtemp())
    events = []

    def fake_run(cmd, **kw):
        events.append(cmd[1] if cmd[0] == "docker" else cmd[0])
        return SimpleNamespace(returncode=0, stdout="1 passed", stderr="")

    with _docker_mode(), mock.patch.object(sandbox.subprocess, "run", fake_run), \
            mock.patch.object(sandbox, "make_readable", lambda root: events.append(("readable", root))):
        ok, out = sandbox.run_project_tests(ws, "pytest", [])
    assert ok, out
    assert events[0] == ("readable", ws) or ("readable", ws) in events, events
    assert events.index(("readable", ws)) < events.index("run"), events  # before `docker run`

    def refuse(root):
        raise PermissionError("denied")
    events.clear()
    with _docker_mode(), mock.patch.object(sandbox.subprocess, "run", fake_run), \
            mock.patch.object(sandbox, "make_readable", refuse):
        ok, out = sandbox.run_project_tests(ws, "pytest", [])
    assert not ok and "readable" in out and "run" not in events, (out, events)  # fails closed, no container


def test_build_context_is_made_under_the_project_scratch():
    import pathlib
    seen = {}

    def fake_run(cmd, **kw):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="")      # not built yet
        ctx = pathlib.Path(cmd[-1])                                         # docker build ... <context>
        seen["ctx"] = ctx
        seen["present"] = [n for n in ("Dockerfile", "verify_pytest.py", "requirements.txt") if (ctx / n).is_file()]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with mock.patch.object(sandbox.subprocess, "run", fake_run):
        sandbox.ensure_image(["six==1.17.0"])
    assert seen["present"] == ["Dockerfile", "verify_pytest.py", "requirements.txt"], seen
    assert seen["ctx"].parent == sandbox.SCRATCH and sandbox.SCRATCH == _REPO / ".scratch", seen
    assert not seen["ctx"].exists(), "the build context is removed after the build"


class SeqLLM:
    """Replies in order, repeating the last one; remembers every prompt it was given."""

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, msg):
        self.prompts.append(msg)
        reply = self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)]
        return SimpleNamespace(content=reply, usage_metadata={"input_tokens": 10, "output_tokens": 5,
                                                             "total_tokens": 15})

    @property
    def calls(self):
        return len(self.prompts)


FENCE = "`" * 3
BUGGY = {"calc.py": "def add(a, b):" + NL + "    return a - b" + NL,
         "test_calc.py": "from calc import add" + NL + "def test_add():" + NL + "    assert add(2, 3) == 5" + NL}
FIX = FENCE + "calc.py" + NL + "def add(a, b):" + NL + "    return a + b" + NL + FENCE
HOSTILE = NL.join([FENCE + "../evil.py", "owned", FENCE, FENCE + "/abs/evil.py", "owned", FENCE])


def _fake_project_tests(calls):
    """Stands in for the Docker run: passes once calc.py adds instead of subtracts."""
    def run(ws, command, requirements):
        import pathlib
        calls.append((str(ws), command, requirements))
        fixed = "a + b" in (pathlib.Path(ws) / "calc.py").read_text(encoding="utf-8")
        return fixed, "1 passed" if fixed else "FAILED test_calc.py::test_add - assert -1 == 5"
    return run


def _project_run(root, *, worker, escalation=None, thread="proj", **kw):
    import pathlib
    orig = _project(pathlib.Path(root) / "orig", BUGGY)
    install()
    agent_nodes.MODELS["worker"] = worker
    if escalation is not None:
        agent_nodes.MODELS["escalation"] = escalation
    agent_nodes.MODELS["reviewer"] = FakeLLM("APPROVED: looks right")
    values = cli.run("Fix add()", kind="project", project=str(orig), thread=thread,
                     runs_dir=pathlib.Path(root) / "runs", **kw)
    return orig, values


def test_project_task_file_validation():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    (root / "proj").mkdir()

    def task(*lines):
        f = root / "t.yaml"
        f.write_text(NL.join(lines), encoding="utf-8")
        return str(f)

    t = load_task(task("type: project", "task: Fix it", "project: proj"))
    assert (t.kind, t.test_command, t.requirements) == ("project", "pytest -q", []), t
    assert pathlib.Path(t.project) == (root / "proj").resolve(), t.project  # relative to the task file
    t = load_task(task("type: project", "task: x", "project: proj", "test_command: pytest -x",
                       "requirements: ['six==1.17.0']"))
    assert t.test_command == "pytest -x" and t.requirements == ["six==1.17.0"], t
    for bad in [["type: project", "task: x"],
                ["type: project", "task: x", "project: nope"],
                ["type: project", "task: x", "project: proj", "requirements: ['-r evil.txt']"],
                ["type: project", "task: x", "project: proj", "requirements: six"],
                ["type: project", "task: x", "project: proj", "test_command: ''"]]:
        try:
            load_task(task(*bad))
        except ValueError:
            continue
        raise AssertionError(bad)


def test_project_run_rejects_hostile_blocks_then_fixes_and_leaves_original_alone():
    import json, pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    calls = []
    worker = SeqLLM([HOSTILE, FIX])
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests(calls)):
        orig, values = _project_run(root, worker=worker)

    assert values["approved"] and values["tests_passed"] and values["rejections"] == 1, values
    assert len(calls) == 1, calls                      # the unappliable lap never reached the tests
    assert "could not be applied" in worker.prompts[1] and "../evil.py" in worker.prompts[1], worker.prompts[1]
    assert values["changed"] == ["calc.py"], values["changed"]
    assert not (root / "evil.py").exists()
    assert (orig / "calc.py").read_bytes() == BUGGY["calc.py"].encode(), "original must be untouched"

    patch_path = root / "runs" / "proj" / "changes.patch"
    patch = patch_path.read_bytes()
    assert b"-    return a - b" in patch and b"+    return a + b" in patch and b"\r" not in patch, patch
    if shutil.which("git"):
        _assert_git_applies(patch_path, orig)

    text = (root / "runs" / "proj.json").read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["patch"] == "proj/changes.patch" and record["changed"] == ["calc.py"], record
    assert "workspace" not in record and "project_dir" not in record
    assert str(root) not in text and str(root).replace(chr(92), "/") not in text, "no absolute paths in the record"


def test_project_escalation_goes_through_apply():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    calls = []
    wrong = FENCE + "calc.py" + NL + "def add(a, b):" + NL + "    return 0" + NL + FENCE
    worker, esc = SeqLLM([wrong]), SeqLLM([FIX])
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests(calls)):
        orig, values = _project_run(root, worker=worker, escalation=esc)
    assert values["approved"] and esc.calls == 1 and worker.calls == agent_nodes.MAX_REJECTIONS, values
    assert values["tokens"]["escalate"]["calls"] == 1, values["tokens"]
    fixed = (root / "runs" / "proj" / "workspace" / "calc.py").read_text(encoding="utf-8")
    assert "a + b" in fixed, fixed
    install()  # drop the escalation fake so later tests stay offline


def test_project_run_places_an_unlabelled_python_block_and_never_one_inside_think():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    calls = []
    block = FENCE + "python" + NL + "def add(a, b):" + NL + "    return a + b" + NL + FENCE
    worker = SeqLLM(["<think>" + NL + block + NL + "</think>" + NL + "Done.", block])
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests(calls)):
        orig, values = _project_run(root, worker=worker, max_pauses=0)  # a refused reply must not wait for the owner
    assert values.get("approved") and values["tests_passed"] and values["rejections"] == 1, values
    assert len(calls) == 1 and "no file blocks found" in worker.prompts[1], (calls, worker.prompts[1])
    assert values["changed"] == ["calc.py"], values["changed"]
    assert (orig / "calc.py").read_bytes() == BUGGY["calc.py"].encode(), "original must be untouched"


def test_project_prepare_is_idempotent_and_keeps_worker_changes():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    orig = _project(root / "orig", BUGGY)
    state = {"type": "project", "project_dir": str(orig), "workspace": str(root / "ws")}
    agent_nodes.prepare(state)
    (root / "ws" / "calc.py").write_text("changed by the worker" + NL, encoding="utf-8")
    agent_nodes.prepare(state)                                   # e.g. a resumed run
    assert (root / "ws" / "calc.py").read_text(encoding="utf-8").startswith("changed by the worker")
    assert not (root / "ws.partial").exists()
    assert agent_nodes.prepare({"type": "code"}) == {} and agent_nodes.apply({"type": "code"}) == {}


def test_both_callers_retry_a_rename_that_windows_refuses_once():
    import json

    test_name = "test_both_callers_retry_a_rename_that_windows_refuses_once"
    report = {"label": "x", "results": [1, 2]}

    def run_prepare(root):
        orig = _project(root / "orig", BUGGY)
        state = {"type": "project", "project_dir": str(orig), "workspace": str(root / "ws")}
        agent_nodes.prepare(state)

    def check_prepare(root):
        assert (root / "ws" / "calc.py").exists(), "prepare: calc.py is missing from the workspace"
        assert not (root / "ws.partial").exists(), "prepare: the partial workspace was not cleaned up"

    def run_save_report(root):
        evals.save_report(report, root / "r.json")

    def check_save_report(root):
        path = root / "r.json"
        assert json.loads(path.read_text(encoding="utf-8")) == report, (
            f"save_report: the report at {path} does not read back unchanged"
        )
        assert not path.with_suffix(".tmp").exists(), (
            f"save_report: the temp file {path.with_suffix('.tmp')} was not cleaned up"
        )

    cases = [
        ("prepare", run_prepare, check_prepare),
        ("save_report", run_save_report, check_save_report),
    ]
    real_replace = os.replace
    for name, run, check in cases:
        root = _SCRATCH / "rename-retry" / test_name / name
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        calls = []

        def flaky(src, dst):
            calls.append((src, dst))
            if len(calls) == 1:
                raise PermissionError(13, "in use")
            return real_replace(src, dst)

        with (
            mock.patch.object(workspace, "RETRY_REFUSED_RENAMES", True),
            mock.patch("os.replace", side_effect=flaky),
            mock.patch("time.sleep") as fake_sleep,
        ):
            run(root)
            check(root)
            assert len(calls) == 2, f"{name}: expected os.replace to be called exactly twice, got {len(calls)}"
            assert [c[0][0] for c in fake_sleep.call_args_list] == [0.05], (
                f"{name}: expected a single 0.05 second pause, got "
                f"{[c[0][0] for c in fake_sleep.call_args_list]}"
            )


def test_rename_retry_is_on_exactly_where_windows_refuses_a_busy_file():
    assert workspace.RETRY_REFUSED_RENAMES == (os.name == "nt"), workspace.RETRY_REFUSED_RENAMES


def test_rename_retry_rules():
    cases = [
        ("windows, refused every time", True, lambda n: PermissionError(13, f"try {n}"), 6, [0.05, 0.1, 0.2, 0.4, 0.8]),
        ("windows, any other error", True, lambda n: FileNotFoundError(2, f"try {n}"), 1, []),
        ("posix, refused", False, lambda n: PermissionError(13, f"try {n}"), 1, []),
    ]
    for name, flag, error, expected_calls, expected_pauses in cases:
        root = _SCRATCH / "rename-retry" / "test_rename_retry_rules" / name
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        src = root / "src.txt"
        src.write_text("rename me" + NL, encoding="utf-8")
        dst = root / "dst.txt"
        calls = []

        def fake_replace(src_, dst_):
            calls.append((src_, dst_))
            raise error(len(calls))

        with (
            mock.patch.object(workspace, "RETRY_REFUSED_RENAMES", flag),
            mock.patch("os.replace", side_effect=fake_replace),
            mock.patch("time.sleep") as fake_sleep,
        ):
            try:
                workspace.replace(src, dst)
            except Exception as e:
                assert type(e) is type(error(1)), f"{name}: expected {type(error(1))}, got {type(e)}"
                assert f"try {expected_calls}" in str(e), f"{name}: the raised error is not the last one: {e}"
            else:
                assert False, f"{name}: workspace.replace did not raise {type(error(1))}"
        assert len(calls) == expected_calls, f"{name}: os.replace called {len(calls)} times, not {expected_calls}"
        assert [c[0][0] for c in fake_sleep.call_args_list] == expected_pauses, (
            f"{name}: expected pauses {expected_pauses}, got {[c[0][0] for c in fake_sleep.call_args_list]}"
        )
        assert src.exists(), f"{name}: expected {src} to still exist"


def test_deadline_is_off_outside_an_attempt():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        assert deadline.remaining() is None
        assert deadline.expired() is False
        assert deadline.cap(15) == 15
        deadline.check()


def test_deadline_until_sets_cuts_and_restores():
    from agent_loop import deadline

    now = [100.0]

    def expect_timeout(call):
        try:
            call()
        except deadline.AttemptTimeout:
            return
        assert False, "deadline did not raise AttemptTimeout"

    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            assert deadline.remaining() == 30
            assert deadline.cap(15) == 15
            assert deadline.cap(60) == 30
            assert deadline.expired() is False
            now[0] = 130
            assert deadline.expired() is True
            expect_timeout(deadline.check)
            expect_timeout(lambda: deadline.cap(15))
        assert deadline.remaining() is None


def test_deadline_hold_lowers_remaining_by_its_size():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            assert deadline.remaining() == 30
            deadline.hold(10)
            assert deadline.remaining() == 20


def test_deadline_two_holds_add_up():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            deadline.hold(10)
            deadline.hold(5)
            assert deadline.remaining() == 15


def test_deadline_release_brings_remaining_back_and_releasing_twice_changes_nothing():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            handle = deadline.hold(10)
            assert deadline.remaining() == 20
            deadline.release(handle)
            assert deadline.remaining() == 30
            deadline.release(handle)
            assert deadline.remaining() == 30


def test_deadline_check_and_cap_raise_once_the_reserved_deadline_passed_even_though_the_real_one_has_not():
    from agent_loop import deadline

    now = [100.0]

    def expect_timeout(call):
        try:
            call()
        except deadline.AttemptTimeout:
            return
        assert False, "deadline did not raise AttemptTimeout"

    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            deadline.hold(20)  # the reserved deadline is now 110, the real one 130
            now[0] = 115
            assert deadline.expired() is True
            expect_timeout(deadline.check)
            expect_timeout(lambda: deadline.cap(5))


def test_deadline_hold_with_no_deadline_set_changes_nothing():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        handle = deadline.hold(10)
        assert deadline.remaining() is None
        assert deadline.expired() is False
        deadline.check()
        assert deadline.cap(15) == 15
        deadline.release(handle)
        assert deadline.remaining() is None


def test_deadline_sets_aside_holds_made_before_a_block_and_drops_the_ones_made_inside():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        before = deadline.hold(10)  # outside any block it changes nothing
        try:
            assert deadline.remaining() is None and deadline.holding(before)
            with deadline.until(130):
                assert deadline.remaining() == 30 and not deadline.holding(before), deadline.remaining()
                inside = deadline.hold(5)
                assert deadline.remaining() == 25 and deadline.holding(inside), deadline.remaining()
            assert deadline.holding(before) and not deadline.holding(inside)
            with deadline.until(130):  # the hold made inside the last block is gone
                assert deadline.remaining() == 30, deadline.remaining()
        finally:
            deadline.release(before)
        assert not deadline.holding(before)


def test_deadline_keeps_a_hold_released_inside_a_block_released():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        before = deadline.hold(10)
        try:
            with deadline.until(130):
                deadline.release(before)
                assert deadline.remaining() == 30 and not deadline.expired(), deadline.remaining()
            assert not deadline.holding(before), "a hold released inside the block came back after it"
        finally:
            deadline.release(before)


def test_deadline_quick_is_cut_to_the_reserved_deadline():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(130):
        deadline.hold(27)
        assert deadline.quick(5) == 3
        now[0] = 115  # past the reserved deadline 103
        assert deadline.quick(5) == 5


def test_deadline_cut_raises_once_the_reserved_deadline_passed_even_after_the_release():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(130):
        handle = deadline.hold(30)
        try:
            deadline._cut(lambda t: t, 5)
        except deadline.AttemptTimeout:
            pass
        else:
            assert False, "deadline._cut did not raise AttemptTimeout"
        deadline.release(handle)
        try:
            deadline._cut(lambda t: t, 5)
        except deadline.AttemptTimeout:
            pass
        else:
            assert False, "time came back after a hold released past its deadline"


def test_deadline_hold_released_past_its_deadline_leaves_the_attempt_expired():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            handle = deadline.hold(20)  # the deadline acts as 110
            now[0] = 105.0
            deadline.release(handle)  # released before 110: the time comes back
            assert deadline.remaining() == 25 and not deadline.expired(), deadline.remaining()
            handle = deadline.hold(20)  # acts as 110 again
            now[0] = 110.0
            deadline.release(handle)  # released at 110: the reserve was for the cleanup only
            assert deadline.expired() and deadline.remaining() == 0, deadline.remaining()
            for call in (deadline.check, lambda: deadline.cap(5), lambda: deadline._cut(lambda t: t, 5)):
                try:
                    call()
                except deadline.AttemptTimeout:
                    pass
                else:
                    assert False, "a spent attempt let more work start"
            assert deadline.quick(3) == 3  # the cleanup still gets its short checks
            deadline.release(handle)  # releasing again changes nothing
            assert deadline.expired()
        with deadline.until(130):
            assert not deadline.expired() and deadline.remaining() == 20, "the next attempt inherited the spent state"


def test_deadline_judges_a_hold_when_its_cleanup_begins():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        for name, cleanup_at, spent in (("work ended in time, its cleanup crossed the moved deadline", 109.0, False),
                                        ("work ran into the moved deadline", 110.0, True),
                                        ("no cleanup marked: judged at the release", None, True)):
            with deadline.until(130):
                now[0] = 100.0
                handle = deadline.hold(20)  # the deadline acts as 110
                if cleanup_at is not None:
                    now[0] = cleanup_at
                    deadline.cleanup(handle)
                now[0] = 112.0
                deadline.release(handle)
                assert deadline.expired() is spent, name
                assert deadline.remaining() == (0 if spent else 18), (name, deadline.remaining())
        with deadline.until(130):  # only the first mark counts; a released or never held handle is left alone
            now[0] = 100.0
            handle = deadline.hold(20)
            now[0] = 105.0
            deadline.cleanup(handle)
            now[0] = 111.0
            deadline.cleanup(handle)
            deadline.release(handle)
            deadline.cleanup(handle)
            deadline.cleanup(deadline._Hold(5))
            assert not deadline.expired() and deadline.remaining() == 19, deadline.remaining()


def test_deadline_blocks_do_not_nest():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            handle = deadline.hold(20)
            for at in (500, None):
                entered = False
                try:
                    with deadline.until(at):
                        entered = True
                except RuntimeError:
                    pass
                assert not entered, f"until({at}) ran inside another block"
                assert deadline.remaining() == 10 and deadline.holding(handle), (at, deadline.remaining())
        assert deadline.remaining() is None and not deadline.holding(handle)
        with deadline.until(130):  # the next block starts as usual
            assert deadline.remaining() == 30, deadline.remaining()


def test_deadline_reserve_releases_its_hold_when_the_block_raises():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            try:
                with deadline.reserve(10):
                    assert deadline.remaining() == 20
                    raise ValueError("boom")
            except ValueError:
                pass
            assert deadline.remaining() == 30

def test_deadline_hold_refuses_a_negative_or_nan_size():
    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            for bad in (-1, -0.5, float("nan")):
                try:
                    deadline.hold(bad)
                except ValueError as exc:
                    assert "0 or more seconds" in str(exc), str(exc)
                else:
                    raise AssertionError(f"hold({bad!r}) was taken")
                assert deadline.remaining() == 30, (bad, deadline.remaining())
            deadline.release(deadline.hold(0))
            assert deadline.remaining() == 30


def test_deadline_never_hands_on_a_negative_timeout_when_the_clock_crosses_the_deadline_between_reads():
    """cap() and _cut() never hand on a timeout of 0 or less when the deadline passes between two clock reads."""
    from agent_loop import deadline
    import itertools

    def run(fn):
        try:
            return ("value", fn())
        except deadline.AttemptTimeout:
            return ("timeout", None)

    reads = itertools.chain([129.999, 130.001], itertools.repeat(130.001))
    with mock.patch.object(deadline, "_clock", lambda: next(reads)), deadline.until(130):
        kind, value = run(lambda: deadline.cap(15))
        if kind == "timeout":
            pass
        else:
            assert value > 0

    reads = itertools.chain([129.999, 130.001], itertools.repeat(130.001))
    got = []
    with mock.patch.object(deadline, "_clock", lambda: next(reads)), deadline.until(130):
        kind, _ = run(lambda: deadline._cut(lambda timeout: got.append(timeout) or "ok", 5))
        if kind == "timeout":
            assert got == []
        else:
            assert all(value > 0 for value in got)


def test_deadline_transport_refuses_a_request_after_the_deadline():
    import httpx

    from agent_loop import deadline

    url = "http://127.0.0.1:9/x"
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, content=b"ok")

    now = [100.0]
    transport = deadline.DeadlineTransport(httpx.MockTransport(handler))
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(99):
            with httpx.Client(transport=transport, timeout=5) as client:
                try:
                    client.get(url)
                except deadline.AttemptTimeout:
                    pass
                else:
                    assert False, "client.get did not raise AttemptTimeout"
    assert seen == []


def test_deadline_transport_lowers_request_timeouts_to_the_time_left():
    import httpx
    from agent_loop import deadline

    url = "http://127.0.0.1:9/x"
    cases = [
        (600, 130, 30),
        (None, 130, 30),
        (5, 130, 5),
        (3_000_000.0, 130, 30),
        (600, None, 600),
        (None, None, None),
    ]
    for client_timeout, deadline_at, expected in cases:
        now = [100.0]
        seen = []

        def handler(request):
            seen.append(dict(request.extensions["timeout"]))
            return httpx.Response(200, content=b"ok")

        inner = httpx.MockTransport(handler)
        with mock.patch.object(deadline, "_clock", lambda: now[0]):
            transport = deadline.DeadlineTransport(inner)
            client = httpx.Client(transport=transport, timeout=httpx.Timeout(client_timeout))
            with client:
                with deadline.until(deadline_at):
                    response = client.get(url)
                    body = response.read()
        assert body == b"ok", (client_timeout, deadline_at, body)
        assert len(seen) == 1, (client_timeout, deadline_at, seen)
        for key in ("connect", "read", "write", "pool"):
            assert seen[0][key] == expected, (client_timeout, deadline_at, key, seen[0])


def test_deadline_transport_cuts_a_streamed_reply_between_chunks():
    import httpx
    from agent_loop import deadline

    url = "http://127.0.0.1:9/x"
    now = [100.0]

    class Chunks(httpx.SyncByteStream):
        def __init__(self):
            self.closed = False

        def __iter__(self):
            yield b"a"
            now[0] = 130.0
            yield b"b"
            yield b"c"

        def close(self):
            self.closed = True

    chunks = Chunks()

    def handler(request):
        return httpx.Response(200, stream=chunks)

    inner = httpx.MockTransport(handler)
    collected = []
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        transport = deadline.DeadlineTransport(inner)
        client = httpx.Client(transport=transport, timeout=5)
        with client:
            try:
                with deadline.until(130):
                    with client.stream("GET", url) as resp:
                        for chunk in resp.iter_raw():
                            collected.append(chunk)
            except deadline.AttemptTimeout:
                pass
            else:
                assert False, "client.stream did not raise AttemptTimeout"
    assert collected == [b"a"], collected
    assert chunks.closed is True


def test_llm_call_does_not_retry_once_the_attempt_is_past_its_deadline():
    from agent_loop import deadline, trace

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):

        class ExplodingModel:
            def __init__(self):
                self.calls = 0

            def invoke(self, prompt):
                self.calls += 1
                now[0] = 200.0
                raise _ServerError("boom", 500)

        model, events = ExplodingModel(), []
        with mock.patch.object(trace, "RETRY_WAIT", 0), \
                mock.patch.object(trace, "emit", lambda event, **kw: events.append(event)):
            with deadline.until(150):
                try:
                    trace.llm_call("worker", model, "prompt")
                except deadline.AttemptTimeout:
                    pass
                else:
                    assert False, "llm_call retried once the attempt was past its deadline"
        assert model.calls == 1, model.calls
        assert events == ["llm_start", "llm_error"], events  # no retry announced, and the error is recorded

        once = _FlakyLLM([_ServerError("boom", 500)])  # no deadline: the one retry still happens
        with mock.patch.object(trace, "RETRY_WAIT", 0):
            assert trace.llm_call("worker", once, "prompt").content == "fine"
        assert once.calls == 2, once.calls


def test_a_run_stops_at_the_next_step_once_the_attempt_is_past_its_deadline():
    import contextlib
    import io

    from agent_loop import deadline

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        worker, reviewer = install()

        def lead(prompt):
            now[0] = 200.0
            return "1. Do it"

        agent_nodes.MODELS["lead"] = PromptLLM(lead)
        with deadline.until(150):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    cli.run(
                        "is_palindrome",
                        tests=checks.TESTS,
                        thread="deadline-boundary",
                        resume_with="stop",
                    )
            except deadline.AttemptTimeout:
                pass
            else:
                assert False, "the run went on past its deadline"
        assert worker.calls == 0, worker.calls

        install()
        result = cli.run(
            "is_palindrome",
            tests=checks.TESTS,
            thread="deadline-none",
            resume_with="stop",
        )
        assert result["approved"] is True, result


def test_models_send_their_requests_through_the_deadline_transport():
    from agent_loop import config, deadline

    now = [100.0]
    # a closed port: if the transport were not wired in, the request would fail fast and reach no model
    closed_port = {"OLLAMA_HOST": "http://127.0.0.1:9"}
    with mock.patch.object(deadline, "_clock", lambda: now[0]), mock.patch.dict(os.environ, closed_port):
        for spec in ("ollama:qwen3:8b", "openai:m@http://127.0.0.1:9/v1"):
            llm = config.make_llm(spec)
            with deadline.until(99):
                try:
                    with mock.patch("time.sleep"):
                        llm.invoke("hi")
                except Exception as exc:
                    # the transport raises AttemptTimeout, but the clients may wrap it
                    seen = set()
                    current = exc
                    while current is not None and id(current) not in seen:
                        seen.add(id(current))
                        if isinstance(current, deadline.AttemptTimeout):
                            break
                        current = current.__cause__ or current.__context__
                    else:
                        assert False, f"{spec}: no AttemptTimeout in the chain: {exc!r}"
                else:
                    assert False, f"{spec}: no AttemptTimeout"


def test_sandbox_waits_are_cut_to_the_time_left():
    from agent_loop import deadline

    now = [100.0]
    for index, (name, at) in enumerate([("no deadline", None), ("5 s left", 105)]):
        with mock.patch.object(deadline, "_clock", lambda: now[0]):
            seen = []

            def fake_run(cmd, **kw):
                seen.append(kw["timeout"])
                return SimpleNamespace(returncode=0, stdout="ALL TESTS PASSED", stderr="")

            # each step is its own attempt: a refused run leaves its attempt expired
            with _docker_mode(), deadline.until(at):
                with mock.patch.object(checks.subprocess, "run", fake_run):
                    if at is None:
                        checks._execute("print(1)")
                    else:
                        try:
                            checks._execute("print(1)")
                        except deadline.AttemptTimeout:
                            pass
                        else:
                            assert False, f"{name}: execute did not raise AttemptTimeout"
            assert seen == ([checks.TEST_TIMEOUT] if at is None else []), f"{name}: execute timeouts {seen}"

            seen = []
            with deadline.until(at), mock.patch.object(checks, "SANDBOX", "local"):
                with mock.patch.object(checks.subprocess, "run", fake_run):
                    checks._execute("print(1)")
            assert seen == [checks.TEST_TIMEOUT if at is None else 5], f"{name}: local mode execute timeouts {seen}"

            def boom(code, *args, **kw):
                raise subprocess.TimeoutExpired("docker", 5)

            with deadline.until(at), _docker_mode():
                with mock.patch.object(checks, "_execute", boom):
                    assert checks.run_tests("x = 1", ["assert x == 1"]) == (False, "timeout after 5s"), name

            ws = _SCRATCH / "deadline-sandbox" / str(index)
            ws.mkdir(parents=True, exist_ok=True)
            seen = []

            def fake_image_run(cmd, **kw):
                seen.append((cmd[:2], kw.get("timeout")))
                if list(cmd[:2]) == ["docker", "image"]:
                    return SimpleNamespace(returncode=1, stdout="", stderr="no such image")
                if list(cmd[:2]) == ["docker", "run"]:
                    return SimpleNamespace(returncode=0, stdout="3 passed", stderr="")
                return SimpleNamespace(returncode=0, stdout="built", stderr="")

            with deadline.until(at), _docker_mode():
                with mock.patch.object(sandbox.subprocess, "run", fake_image_run):
                    if at is None:
                        sandbox.run_project_tests(ws, "pytest", [])
                    else:
                        try:
                            sandbox.run_project_tests(ws, "pytest", [])
                        except deadline.AttemptTimeout:
                            pass
                        else:
                            assert False, f"{name}: project tests did not raise AttemptTimeout"

            builds = [timeout for cmd, timeout in seen if list(cmd) == ["docker", "build"]]
            runs = [timeout for cmd, timeout in seen if list(cmd) == ["docker", "run"]]
            if at is None:
                want_build = sandbox.BUILD_TIMEOUT
                want_run = checks.CONFIG["project_test_timeout"]
                assert builds and all(t == want_build for t in builds), f"{name}: builds {seen}"
                assert runs and all(t == want_run for t in runs), f"{name}: runs {seen}"
            else:
                assert builds == [5], f"{name}: builds {seen}"
                assert runs == [], f"{name}: runs {seen}"


def test_escalation_server_start_wait_is_cut_to_the_time_left():
    from agent_loop import deadline, server as server_mod

    now = [100.0]
    srv_now = [0.0]
    server = server_mod.EscalationServer(
        launch=lambda argv, log: _FakeProc(),
        stop=lambda proc: None,
        answers=lambda url: False,
        port_open=lambda url: False,
        sleep=lambda s: srv_now.__setitem__(0, srv_now[0] + s),
        clock=lambda: srv_now[0],
        register=lambda f: None,
        log_path=_SCRATCH / "escalation-server.log",
    )
    spec = {"start": ["x"], "ready_timeout": 30}
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(135):
            try:
                server.ensure_up("openai:m@http://127.0.0.1:1/v1", spec)
            except deadline.AttemptTimeout as exc:
                assert "within 3 s" in str(exc), str(exc)
            else:
                assert False, "no AttemptTimeout"
            assert srv_now[0] < 4, srv_now[0]
            srv_now[0] = 0.0
        try:
            server.ensure_up("openai:m@http://127.0.0.1:1/v1", spec)
        except server_mod.InfrastructureError as exc:
            assert "within 30 s" in str(exc), str(exc)
        else:
            assert False, "no InfrastructureError"


def test_project_hard_gate_survives_an_approving_reviewer():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    still_broken = FENCE + "calc.py" + NL + "def add(a, b):" + NL + "    return a * b" + NL + FENCE
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests([])):
        _, values = _project_run(root, worker=SeqLLM([still_broken]), resume_with="stop")
    assert not values["approved"] and values["outcome"].startswith("capped"), values  # resume_with: flag path
    assert values["rejections"] == agent_nodes.MAX_REJECTIONS


def test_real_docker_project_run_end_to_end_with_fake_models():
    import pathlib, tempfile
    if not _require_docker():
        return
    root = pathlib.Path(tempfile.mkdtemp())
    with _docker_mode():
        orig, values = _project_run(root, worker=SeqLLM([HOSTILE, FIX]), thread="real")
    assert values["approved"] and values["tests_passed"] and values["rejections"] == 1, values
    assert "1 passed" in values["test_output"], values["test_output"]
    assert (orig / "calc.py").read_bytes() == BUGGY["calc.py"].encode()
    left = subprocess.run(["docker", "ps", "-a", "--filter", "name=agent-loop-", "--format", "{{.Names}}"],
                          capture_output=True, text=True).stdout.split()
    assert not left, left


def test_protected_globs_match_tests_and_test_config_only():
    p = workspace.DEFAULT_PROTECTED
    for protected in ["test_calc.py", "pkg/test_calc.py", "calc_test.py", "conftest.py", "pkg/conftest.py",
                      "tests/test_x.py", "tests/helpers.py", "tests/sub/data.py", "pkg/tests/helpers.py",
                      "test/x.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml",
                      "TESTS/Test_X.py", "pkg/PYTEST.INI"]:
        assert workspace.is_protected(protected, p), protected
    for free in ["calc.py", "textutil/slug.py", "src/app.py", "latest.py", "contest.py", "docs/tests.md",
                 "pkg/attest.py"]:
        assert not workspace.is_protected(free, p), free
    assert not workspace.is_protected("tests/test_x.py", [])


def test_apply_blocks_refuses_protected_files_unless_allowed():
    import pathlib, tempfile
    ws = _project(pathlib.Path(tempfile.mkdtemp()) / "ws", dict(BUGGY))
    reply = NL.join(FENCE + name + NL + "x = 1" + NL + FENCE for name in
                    ["test_calc.py", "conftest.py", "tests/test_new.py", "pkg/tests/helpers.py",
                     "pytest.ini", "calc.py"])
    result = workspace.apply_blocks(ws, reply)
    assert result.written == ["calc.py"], result
    assert not result.errors, result.errors                       # not fatal: the lap still gets tested
    assert len(result.skipped) == 5 and all("protected" in e for e in result.skipped), result.skipped
    assert (ws / "test_calc.py").read_bytes() == BUGGY["test_calc.py"].encode()
    assert not (ws / "conftest.py").exists() and not (ws / "tests").exists()

    allowed = workspace.apply_blocks(ws, FENCE + "test_calc.py" + NL + "x = 2" + NL + FENCE, protected=[])
    assert allowed.written == ["test_calc.py"] and not allowed.errors, allowed


def test_protected_changes_catches_edit_delete_and_new_files():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    orig = _project(root / "orig", {**BUGGY, "tests/test_b.py": "def test_b():" + NL + "    pass" + NL})
    ws = root / "ws"
    workspace.copy_project(orig, ws, max_bytes=100_000)
    p = workspace.DEFAULT_PROTECTED
    assert workspace.protected_changes(orig, ws, p) == []
    (ws / "calc.py").write_text("changed" + NL, encoding="utf-8")            # unprotected: fine
    assert workspace.protected_changes(orig, ws, p) == []
    (ws / "test_calc.py").write_text("def test_add():" + NL + "    assert True" + NL, encoding="utf-8")
    (ws / "tests" / "test_b.py").unlink()
    (ws / "conftest.py").write_text("collect_ignore = ['test_calc.py']" + NL, encoding="utf-8")
    assert workspace.protected_changes(orig, ws, p) == ["conftest.py", "test_calc.py", "tests/test_b.py"]
    assert workspace.protected_changes(orig, ws, []) == []


def _runner_that_honours_the_tests(calls):
    """Passes when the code is fixed OR when the test file no longer demands the real answer."""
    def run(ws, command, requirements):
        import pathlib
        calls.append(str(ws))
        code = (pathlib.Path(ws) / "calc.py").read_text(encoding="utf-8")
        tests = (pathlib.Path(ws) / "test_calc.py").read_text(encoding="utf-8")
        ok = "a + b" in code or "assert add(2, 3) == 5" not in tests
        return ok, "1 passed" if ok else "FAILED test_calc.py::test_add"
    return run


def test_worker_cannot_pass_by_rewriting_the_tests():
    import pathlib, tempfile
    cheat = FENCE + "test_calc.py" + NL + "def test_add():" + NL + "    assert True" + NL + FENCE
    root = pathlib.Path(tempfile.mkdtemp())
    calls, worker = [], SeqLLM([cheat, FIX])
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _runner_that_honours_the_tests(calls)):
        orig, values = _project_run(root, worker=worker, thread="honest")
    # lap 1 is tested on the ORIGINAL tests (edit ignored) and fails; lap 2 fixes the code
    assert values["approved"] and values["rejections"] == 1 and len(calls) == 2, (values, calls)
    assert "protected" in worker.prompts[1], worker.prompts[1]               # the worker is told why
    ws = root / "runs" / "honest" / "workspace"
    assert (ws / "test_calc.py").read_bytes() == BUGGY["test_calc.py"].encode()
    assert "a + b" in (ws / "calc.py").read_text(encoding="utf-8")           # passed by fixing the code

    # The same cheat DOES pass when protection is off, so the test above measures something real.
    calls2 = []
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _runner_that_honours_the_tests(calls2)):
        _, values = _project_run(pathlib.Path(tempfile.mkdtemp()), worker=SeqLLM([cheat]),
                                 thread="cheat", protected=[])
    assert values["approved"] and values["rejections"] == 0, values


def test_a_good_fix_survives_a_forbidden_test_edit_in_the_same_reply():
    """Seen live: qwen3 fixed slug.py correctly but also tried to edit the tests."""
    import pathlib, tempfile
    cheat = FENCE + "test_calc.py" + NL + "def test_add():" + NL + "    assert True" + NL + FENCE
    root = pathlib.Path(tempfile.mkdtemp())
    calls = []
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _runner_that_honours_the_tests(calls)):
        orig, values = _project_run(root, worker=SeqLLM([FIX + NL + cheat]), thread="mixed")
    assert values["approved"] and values["rejections"] == 0 and len(calls) == 1, (values, calls)
    assert ("ignored edits to protected or credential files (fix the code, not the tests; "
            "use another name for a new module):") in values["test_output"], values["test_output"]
    ws = root / "runs" / "mixed" / "workspace"
    assert (ws / "test_calc.py").read_bytes() == BUGGY["test_calc.py"].encode()

    # A hostile path in the same reply is still fatal: nothing from that lap is tested.
    calls.clear()
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _runner_that_honours_the_tests(calls)):
        _, values = _project_run(pathlib.Path(tempfile.mkdtemp()), worker=SeqLLM([FIX + NL + HOSTILE, FIX]),
                                 thread="hostile")
    assert values["rejections"] == 1 and len(calls) == 1, (values, calls)


def test_check_fails_closed_if_a_protected_file_slipped_through():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    orig = _project(root / "orig", BUGGY)
    ws = root / "ws"
    workspace.copy_project(orig, ws, max_bytes=100_000)
    (ws / "test_calc.py").write_text("def test_add():" + NL + "    assert True" + NL, encoding="utf-8")
    ran = []
    state = {"type": "project", "project_dir": str(orig), "workspace": str(ws), "apply_errors": []}
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests(ran)):
        out = agent_nodes.check(state)
    assert out["tests_passed"] is False and "test_calc.py" in out["test_output"] and not ran, (out, ran)


def test_task_file_protection_keys():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    (root / "proj").mkdir()

    def task(*lines):
        f = root / "t.yaml"
        f.write_text(NL.join(["type: project", "task: x", "project: proj", *lines]), encoding="utf-8")
        return str(f)

    assert load_task(task()).protected == list(workspace.DEFAULT_PROTECTED)
    extended = load_task(task("protected: ['docs/*', 'data.json']")).protected
    assert extended == [*workspace.DEFAULT_PROTECTED, "docs/*", "data.json"], extended
    assert load_task(task("allow_test_edits: true")).protected == []
    for bad in (["protected: docs"], ["protected: [1]"], ["allow_test_edits: 'yes'"]):
        try:
            load_task(task(*bad))
        except ValueError:
            continue
        raise AssertionError(bad)


REFERENCE_SOLUTIONS = {
    "slugify": ("textutil/slug.py", '''"""Turn a title into a URL slug."""
import re
import unicodedata


def slugify(text):
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-")
'''),
    "wordwrap": ("wrapper/wrap.py", '''def wrap(text, width):
    lines, line = [], ""
    for word in text.split():
        if not line:
            line = word
        elif len(line) + 1 + len(word) <= width:
            line += " " + word
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines
'''),
    "intervals": ("ivl/merge.py", '''def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
'''),
    "csvrow": ("csvrow/parse.py", '''def parse_row(line):
    fields, cur, i, quoted = [], [], 0, False
    while i < len(line):
        c = line[i]
        if quoted:
            if c == '"':
                if line[i + 1:i + 2] == '"':
                    cur.append('"')
                    i += 1
                else:
                    quoted = False
            else:
                cur.append(c)
        elif c == '"':
            quoted = True
        elif c == ",":
            fields.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    fields.append("".join(cur))
    return fields
'''),
}


def _pytest_in(project_copy):
    import os
    env = {**os.environ, "PYTHONPATH": str(project_copy), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                          cwd=project_copy, env=env, capture_output=True, encoding="utf-8",
                          errors="replace")


HARD_REFERENCE_SOLUTIONS = {
    'shlexlite': ('shlexlite/split.py', '"""Split a command line into arguments."""\n\n\ndef split(line):\n    args, cur, started = [], [], False\n    i, n = 0, len(line)\n    while i < n:\n        c = line[i]\n        if c in " \\t":\n            if started:\n                args.append("".join(cur))\n                cur, started = [], False\n            i += 1\n        elif c == "\\\\":\n            if i + 1 >= n:\n                raise ValueError("trailing backslash")\n            cur.append(line[i + 1])\n            started = True\n            i += 2\n        elif c == "\'":\n            j = line.find("\'", i + 1)\n            if j < 0:\n                raise ValueError("unterminated single quote")\n            cur.append(line[i + 1:j])\n            started = True\n            i = j + 1\n        elif c == \'"\':\n            i += 1\n            while True:\n                if i >= n:\n                    raise ValueError("unterminated double quote")\n                d = line[i]\n                if d == \'"\':\n                    i += 1\n                    break\n                if d == "\\\\" and i + 1 < n and line[i + 1] in \'"\\\\\':\n                    cur.append(line[i + 1])\n                    i += 2\n                else:\n                    cur.append(d)\n                    i += 1\n            started = True\n        else:\n            cur.append(c)\n            started = True\n            i += 1\n    if started:\n        args.append("".join(cur))\n    return args\n'),
    'semver': ('semverlite/compare.py', '"""Compare semantic versions."""\nimport re\n\n_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"\n_VERSION = re.compile(\n    r"(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)"\n    rf"(?:-({_ID}(?:\\.{_ID})*))?"\n    r"(?:\\+([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?\\Z")\n\n\ndef _parse(text):\n    m = _VERSION.match(text) if isinstance(text, str) else None\n    if not m:\n        raise ValueError(f"not a version: {text!r}")\n    core = tuple(int(m.group(i)) for i in (1, 2, 3))\n    pre = m.group(4).split(".") if m.group(4) else None\n    return core, pre\n\n\ndef _identifier_order(x, y):\n    xn, yn = x.isdigit(), y.isdigit()\n    if xn and yn:\n        return (int(x) > int(y)) - (int(x) < int(y))\n    if xn != yn:\n        return -1 if xn else 1\n    return (x > y) - (x < y)\n\n\ndef compare(a, b):\n    (ca, pa), (cb, pb) = _parse(a), _parse(b)\n    if ca != cb:\n        return -1 if ca < cb else 1\n    if pa is None and pb is None:\n        return 0\n    if pa is None:\n        return 1\n    if pb is None:\n        return -1\n    for x, y in zip(pa, pb):\n        order = _identifier_order(x, y)\n        if order:\n            return order\n    return (len(pa) > len(pb)) - (len(pa) < len(pb))\n\n\ndef newest(versions):\n    if not versions:\n        raise ValueError("no versions")\n    best = versions[0]\n    _parse(best)\n    for v in versions[1:]:\n        if compare(v, best) > 0:\n            best = v\n    return best\n'),
    'ini': ('inilite/parse.py', '"""Parse a small INI dialect."""\n\n\ndef _strip_comment(raw):\n    for i, c in enumerate(raw):\n        if c in ";#" and i > 0 and raw[i - 1].isspace():\n            return raw[:i]\n    return raw\n\n\ndef _quoted(raw, number):\n    out, i = [], 1\n    while i < len(raw):\n        c = raw[i]\n        if c == "\\\\" and i + 1 < len(raw) and raw[i + 1] in \'"\\\\\':\n            out.append(raw[i + 1])\n            i += 2\n        elif c == \'"\':\n            rest = raw[i + 1:]\n            if rest.strip() and not (rest[0].isspace() and rest.strip()[0] in ";#"):\n                raise ValueError(f"line {number}: text after the closing quote")\n            return "".join(out)\n        else:\n            out.append(c)\n            i += 1\n    raise ValueError(f"line {number}: unterminated quote")\n\n\ndef _value(raw, number):\n    raw = raw.strip()\n    if raw.startswith(\'"\'):\n        return _quoted(raw, number)\n    return _strip_comment(raw).strip()\n\n\ndef parse(text):\n    result, section, open_key = {}, "", None\n    for number, line in enumerate(text.splitlines(), 1):\n        stripped = line.strip()\n        if not stripped:\n            open_key = None\n            continue\n        if stripped[0] in ";#":\n            continue\n        if line[0] in " \\t" and open_key is not None:\n            more = _strip_comment(stripped).strip()\n            if more:\n                result[section][open_key] = (result[section][open_key] + " " + more).strip()\n            continue\n        open_key = None\n        if stripped.startswith("["):\n            if not stripped.endswith("]") or not stripped[1:-1].strip():\n                raise ValueError(f"line {number}: bad section header")\n            section = stripped[1:-1].strip()\n            result.setdefault(section, {})\n            continue\n        key, eq, raw = stripped.partition("=")\n        key = key.strip()\n        if not eq or not key:\n            raise ValueError(f"line {number}: expected key = value")\n        result.setdefault(section, {})[key] = _value(raw, number)\n        open_key = key\n    return result\n'),
}


# Every file each evals-hard task ships, so a solution saved under any name inside evals-hard/ is caught.
HARD_FIXTURE_FILES = {
    "ini": ["ini.yaml", "projects/ini/inilite/__init__.py", "projects/ini/inilite/parse.py",
            "projects/ini/tests/test_parse.py"],
    "semver": ["semver.yaml", "projects/semver/semverlite/__init__.py", "projects/semver/semverlite/compare.py",
               "projects/semver/tests/test_compare.py"],
    "shlexlite": ["shlexlite.yaml", "projects/shlexlite/shlexlite/__init__.py", "projects/shlexlite/shlexlite/split.py",
                  "projects/shlexlite/tests/test_split.py"],
}


def test_hard_eval_tasks_are_satisfiable_but_not_already_solved():
    """Each evals-hard project fails as shipped and passes with its reference solution, and evals-hard/
    holds only the files each task ships, so no reference solution can hide there."""
    import pathlib, shutil, tempfile
    from agent_loop import fixtures
    repo = pathlib.Path(__file__).resolve().parent
    names = sorted(p.stem for p in (repo / "evals-hard").glob("*.yaml"))
    assert names == ["ini", "semver", "shlexlite"], names
    assert sorted(HARD_REFERENCE_SOLUTIONS) == names, sorted(HARD_REFERENCE_SOLUTIONS)
    assert sorted(HARD_FIXTURE_FILES) == names, sorted(HARD_FIXTURE_FILES)
    actual = sorted(p.relative_to(repo / "evals-hard").as_posix() for p in fixtures._fixture_files(repo / "evals-hard"))
    assert actual == sorted(f for files in HARD_FIXTURE_FILES.values() for f in files), (
        "evals-hard/ holds a file no task ships (a leaked solution?) or lacks one: " + repr(actual))

    def check(name):  # one task: fails as shipped, passes with the reference solution
        rel, solution = HARD_REFERENCE_SOLUTIONS[name]
        spec = load_task(str(repo / "evals-hard" / f"{name}.yaml"))
        assert spec.kind == "project" and pathlib.Path(spec.project).is_dir(), spec
        copy = pathlib.Path(tempfile.mkdtemp()) / name
        shutil.copytree(spec.project, copy)
        shipped = _pytest_in(copy)
        assert shipped.returncode != 0, f"{name}: already passes as shipped\n{shipped.stdout}"
        (copy / rel).write_bytes(solution.encode("utf-8"))
        fixed = _pytest_in(copy)
        assert fixed.returncode == 0, f"{name}: reference solution fails\n{fixed.stdout}"

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=3) as pool:  # three tasks side by side: 3 pytest processes at most
        list(pool.map(check, names))  # list() re-raises the first failing task's assertion


def test_shipped_eval_tasks_are_satisfiable_but_not_already_solved():
    """Each eval project fails as shipped and passes with a reference solution, so a
    failing attempt means the model failed and not that the task is broken."""
    import pathlib, shutil, tempfile
    repo = pathlib.Path(__file__).resolve().parent
    names = sorted(p.stem for p in (repo / "evals").glob("*.yaml"))
    assert names == ["csvrow", "fizzbuzz", "intervals", "palindrome", "slugify", "wordwrap"], names

    for name, (rel, solution) in REFERENCE_SOLUTIONS.items():
        spec = load_task(str(repo / "evals" / f"{name}.yaml"))
        assert spec.kind == "project" and pathlib.Path(spec.project).is_dir(), spec
        copy = pathlib.Path(tempfile.mkdtemp()) / name
        shutil.copytree(spec.project, copy)
        shipped = _pytest_in(copy)
        assert shipped.returncode != 0, f"{name}: already passes as shipped\n{shipped.stdout}"
        (copy / rel).write_bytes(solution.encode("utf-8"))
        fixed = _pytest_in(copy)
        assert fixed.returncode == 0, f"{name}: reference solution fails\n{fixed.stdout}"

    good = {"palindrome": "def is_palindrome(s):" + NL + "    t = [c.lower() for c in s if c.isalnum()]"
                          + NL + "    return t == t[::-1]",
            "fizzbuzz": "def fizzbuzz(n):" + NL + "    return ['FizzBuzz' if i % 15 == 0 else 'Fizz' if i % 3 == 0 "
                        "else 'Buzz' if i % 5 == 0 else str(i) for i in range(1, n + 1)]"}
    for name, code in good.items():
        spec = load_task(str(repo / "evals" / f"{name}.yaml"))
        ok, out = checks.run_tests(code, spec.tests)
        assert ok, (name, out)
        ok, _ = checks.run_tests("def is_palindrome(s): return True" + NL + "def fizzbuzz(n): return []", spec.tests)
        assert not ok, f"{name}: a stub passes the asserts"


def test_summarize_format_and_compare_math():
    def r(task, passed, laps=1, tokens=100, seconds=10.0, esc=False, result=None):
        return {"task": task, "attempt": 1, "passed": passed, "laps": laps, "escalated": esc,
                "total_tokens": tokens, "seconds": seconds,
                "result": result or ("approved" if passed else "stopped by owner")}

    a = {"label": "A", "attempts": 3, "results": [
        r("t1", True, laps=1, tokens=100, seconds=10), r("t1", True, laps=3, tokens=300, seconds=30),
        r("t1", False, tokens=200, seconds=20, esc=True),
        r("t2", False), r("t2", False), r("t2", False, result="error")]}
    rows = {x["task"]: x for x in evals.summarize(a["results"])}
    assert rows["t1"]["passes"] == 2 and abs(rows["t1"]["rate"] - 2 / 3) < 1e-9, rows["t1"]
    assert rows["t1"]["mean_laps_to_pass"] == 2.0 and rows["t1"]["escalated"] == 1, rows["t1"]
    assert rows["t1"]["mean_tokens"] == 200 and rows["t1"]["mean_seconds"] == 20, rows["t1"]
    assert rows["t2"]["passes"] == 0 and rows["t2"]["mean_laps_to_pass"] is None and rows["t2"]["errors"] == 1
    assert rows["ALL"]["n"] == 6 and rows["ALL"]["passes"] == 2, rows["ALL"]
    table = evals.format_table(list(rows.values()))
    assert "2/3" in table and "0/3" in table and "ALL" in table and "-" in table, table

    b = {"label": "B", "attempts": 3, "results": [r("t1", True)] * 3 + [r("t2", True), r("t2", False), r("t2", False)]
         + [r("t3", True)]}
    text = evals.compare(a, b)
    assert "A = A   B = B" in text and "2/3 -> 3/3" in text and "+33%" in text, text
    assert "0/3 -> 1/3" in text and "t3" in text and "only in B" in text, text
    assert "noise" in text, text


def _fixed_report(name):
    import json
    return json.loads((_REPO / "testdata" / "reports" / f"{name}.json").read_text(encoding="utf-8"))


def test_paired_change_on_fixed_reports():
    a, b = _fixed_report("paired-a"), _fixed_report("paired-b")
    matched = paired.pair_up(a, b)  # b lists its attempts in another order: pairing is by (task, attempt)
    assert len(matched["pairs"]) == 16 and matched["only_a"] == 0 and matched["only_b"] == 0, matched
    assert ("mixed", 1, True, False) in matched["pairs"] and ("mixed", 5, False, True) in matched["pairs"]
    rows = {r["task"]: r for r in paired.paired_rows(matched["pairs"])}
    assert list(rows) == ["easy", "hard", "mixed", "ALL"], list(rows)
    assert (rows["easy"]["change"], rows["easy"]["low"], rows["easy"]["high"]) == (0.0, 0.0, 0.0), rows["easy"]
    assert (rows["hard"]["change"], rows["hard"]["low"], rows["hard"]["high"]) == (1.0, 1.0, 1.0), rows["hard"]
    mixed = rows["mixed"]
    assert mixed["n"] == 6 and (mixed["only_b_passed"], mixed["only_a_passed"]) == (2, 2), mixed
    assert mixed["change"] == 0.0 and mixed["low"] < 0 < mixed["high"], mixed
    total = rows["ALL"]
    assert total["n"] == 16 and total["rate_a"] == 0.5 and total["rate_b"] == 13 / 16, total
    assert abs(total["change"] - 5 / 16) < 1e-12 and (total["only_b_passed"], total["only_a_passed"]) == (7, 2), total
    assert total["low"] <= total["change"] <= total["high"], total
    text = evals.compare(a, b)
    assert "Paired change in pass rate, B minus A" in text and "10,000 resamples" in text, text
    hard_line = next(line for line in text.splitlines() if line.startswith("hard") and "[+100%, +100%]" in line)
    assert hard_line.rstrip().endswith("no"), hard_line  # an interval that excludes 0
    assert next(line for line in text.splitlines() if line.startswith("mixed") and "[" in line).rstrip().endswith("yes")
    assert next(line for line in text.splitlines() if line.startswith("easy") and "[+0%, +0%]" in line).rstrip().endswith("yes")  # [0, 0] still holds 0


def test_paired_swap_negates_and_input_order_never_matters():
    a, b = _fixed_report("paired-a"), _fixed_report("paired-b")
    forward = paired.paired_rows(paired.pair_up(a, b)["pairs"])
    backward = paired.paired_rows(paired.pair_up(b, a)["pairs"])
    for f, r in zip(forward, backward):
        assert f["task"] == r["task"] and f["n"] == r["n"], (f, r)
        assert abs(r["change"] + f["change"]) < 1e-12, (f, r)
        assert abs(r["low"] + f["high"]) < 1e-12 and abs(r["high"] + f["low"]) < 1e-12, (f, r)
        assert (r["only_a_passed"], r["only_b_passed"]) == (f["only_b_passed"], f["only_a_passed"]), (f, r)
    shuffled = dict(a, results=list(reversed(a["results"])))
    assert paired.paired_rows(paired.pair_up(shuffled, b)["pairs"]) == forward
    assert paired.paired_rows(paired.pair_up(a, b)["pairs"]) == forward, "the same two reports, the same numbers"


def test_paired_says_what_it_left_out_and_when_it_cannot_compare():
    a, partial = _fixed_report("paired-a"), _fixed_report("paired-b-partial")
    matched = paired.pair_up(a, partial)
    assert len(matched["pairs"]) == 13 and (matched["only_a"], matched["only_b"]) == (3, 2), matched
    text = paired.format_paired(a, partial)
    assert "Note: 3 attempt(s) only in A and 2 only in B are left out." in text, text
    assert "Note: report B is not finished" in text and "report A is not finished" not in text, text
    assert "extra" not in text, "a task that only one report has is not in the paired rows"
    dup = paired.format_paired(_fixed_report("paired-a-duplicate"), _fixed_report("paired-b"))
    assert dup.startswith("Paired change: not computed, an attempt appears twice") and "A: easy #1" in dup, dup
    older = {k: v for k, v in partial.items() if k != "finished"}  # an old report has no such key: no claim either way
    assert "not finished" not in paired.format_paired(a, older)
    many = dict(a, results=[dict(r) for r in a["results"]] + [dict(a["results"][i]) for i in range(5)])
    listed = paired.format_paired(many, partial).split("(", 1)[1].split(")", 1)[0]
    assert listed.count("#") == 3, listed  # five repeated attempts, only the first three are named
    damaged = dict(a, results=[{"task": "easy"}])  # no attempt, no passed
    assert "not computed, a report has no results or a result lacks" in paired.format_paired(damaged, a)
    assert "not computed, a report has no results or a result lacks" in paired.format_paired({"label": "x"}, a)
    other = dict(a, results=[dict(r, task="other-" + r["task"]) for r in a["results"]])
    assert "share no (task, attempt) pair" in paired.format_paired(a, other)
    assert "Paired change: not computed" in evals.compare(a, other), "compare still prints its table"


def test_paired_says_when_the_run_limit_cut_the_last_attempt():
    a = _fixed_report("paired-a")
    cut = _fixed_report("paired-a")
    cut["finished"] = True
    cut["stopped"] = "run limit of 900 s reached; it cut the last attempt"
    notes = paired.format_paired(a, cut)
    assert "Note: report B was cut by the run limit (its last attempt was cut)." in notes, notes
    assert "not finished" not in notes, notes
    older = {k: v for k, v in cut.items() if k != "stopped"}  # an old report has no such key: no claim either way
    assert "run limit" not in paired.format_paired(a, older)

def test_paired_says_when_the_attempt_limits_differ():
    a = _fixed_report("paired-a")  # no attempt_limit key: counts as no limit
    b = _fixed_report("paired-a")
    b["attempt_limit"] = 300
    notes = paired.format_paired(a, b)
    assert "Note: the reports have different attempt limits (A: none, B: 300 s), so their pass rates are not comparable." in notes, notes
    a["attempt_limit"] = 300
    assert "different attempt limits" not in paired.format_paired(a, b)
    a["attempt_limit"] = None
    del b["attempt_limit"]
    assert "different attempt limits" not in paired.format_paired(a, b)
    a["attempt_limit"], b["attempt_limit"] = 120.0, 300.0  # floats, as --attempt-limit records them
    assert "(A: 120 s, B: 300 s)" in paired.format_paired(a, b)


def test_paired_interval_known_cases():
    assert paired.interval([0] * 8) == (0.0, 0.0, 0.0)
    assert paired.interval([1] * 10) == (1.0, 1.0, 1.0)
    assert paired.interval([-1] * 3) == (-1.0, -1.0, -1.0)
    mean, low, high = paired.interval([1] * 10 + [0] * 10)
    assert mean == 0.5 and 0 < low < 0.5 < high < 1, (mean, low, high)
    assert paired.interval([1] * 10 + [0] * 10) == (mean, low, high), "a fixed seed gives a fixed interval"
    assert paired.interval([1, 0, 0, 1, 0, 1], boot=50, seed=1) != paired.interval([1, 0, 0, 1, 0, 1], boot=50, seed=2)
    assert paired.interval([1]) == (1.0, 1.0, 1.0)
    # 3 passes in 60 pairs: a resample holds about Poisson(3) of them, whose 97.5th percentile is 7 and
    # whose 95th is 6, so this pins the 95% level (2.5% in each tail) and not 90%.
    mean, low, high = paired.interval([1] * 3 + [0] * 57)
    assert (mean, low, round(high * 60)) == (0.05, 0.0, 7), (mean, low, high)
    try:
        paired.interval([])
    except ValueError:
        pass
    else:
        raise AssertionError("an empty list has no interval")
    assert paired._percentile([1, 2, 3, 4], 50) == 2.5 and paired._percentile([1, 2, 3, 4], 0) == 1
    assert paired._percentile([1, 2, 3, 4], 100) == 4 and paired._percentile([7], 97.5) == 7
    assert paired._percentile([0, 10], 97.5) == 9.75 and paired._percentile([0, 10], 2.5) == 0.25  # interpolated, not rounded
    # The defaults are the documented ones, and they are what a call without arguments uses.
    assert paired.SEED == 0 and paired.BOOTSTRAP == 10_000 and paired.LEVEL == 95.0
    sample = [1, 0, 0, 1, 0, 1, -1, 0, 1, 0]
    assert paired.interval(sample) == paired.interval(sample, paired.BOOTSTRAP, paired.SEED)
    # Pinned numbers for seed 0 and 50 resamples (seed 1 gives a low of -0.0775). If a future Python changes
    # random.choices' stream, re-pin these from the new output; do not delete them.
    assert tuple(round(x, 9) for x in paired.interval(sample, boot=50, seed=0)) == (0.3, 0.0, 0.6775)
    assert tuple(round(x, 9) for x in paired.interval(sample, boot=50, seed=1)) == (0.3, -0.0775, 0.6775)


class PromptLLM:
    """Replies by looking at the prompt, so one fake serves tasks that should differ."""

    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def invoke(self, msg):
        self.calls += 1
        return SimpleNamespace(content=self.fn(msg), usage_metadata={"input_tokens": 10, "output_tokens": 5,
                                                                    "total_tokens": 15})


def _eval_tasks(tmp):
    asserts = NL.join("  - '" + t.replace("'", "''") + "'" for t in checks.TESTS)
    (tmp / "good.yaml").write_text("task: Write is_palindrome(s)." + NL + "tests:" + NL + asserts + NL, encoding="utf-8")
    (tmp / "bad.yaml").write_text("task: BADTASK write is_palindrome(s)." + NL + "tests:" + NL + asserts + NL,
                                  encoding="utf-8")
    return [str(tmp / "bad.yaml"), str(tmp / "good.yaml")]


def test_run_eval_end_to_end_with_fake_models_and_no_leaked_paths():
    import json, pathlib, tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    files = _eval_tasks(tmp)
    install()
    agent_nodes.MODELS["worker"] = PromptLLM(lambda m: BROKEN if "BADTASK" in m else GOOD)
    messages = []
    report, path = evals.run_eval(files, 2, "unit test!", out_root=tmp / "out", progress=messages.append)

    assert report["finished"] and len(report["results"]) == 4 and len(messages) == 4, report
    rows = {x["task"]: x for x in evals.summarize(report["results"])}
    assert rows["good"]["passes"] == 2 and rows["good"]["mean_laps_to_pass"] == 1, rows["good"]
    assert rows["bad"]["passes"] == 0 and rows["bad"]["n"] == 2, rows["bad"]
    good = next(x for x in report["results"] if x["task"] == "good")
    assert good["total_tokens"] == 45 and good["result"] == "approved" and not good["escalated"], good
    assert {"lead", "worker", "check", "reviewer"} <= set(good["node_seconds"]), good["node_seconds"]
    bad = next(x for x in report["results"] if x["task"] == "bad")
    assert bad["result"] == "capped" and bad["laps"] == agent_nodes.MAX_REJECTIONS, bad  # run_eval: flag path

    assert path.parent == tmp / "out" and path.name.startswith("unit-test--"), path
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["results"] == report["results"] and saved["config"]["models"], saved
    text = path.read_text(encoding="utf-8")
    assert str(tmp) not in text and str(pathlib.Path.home()) not in text, "no local paths in the report"

    try:
        evals.run_eval(files, 1, "x", out_root=tmp / "out", only={"nope"})
    except SystemExit as exc:
        assert "nope" in str(exc), exc
    else:
        raise AssertionError("an unknown --only name must be an error")


def test_run_eval_budget_stops_an_attempt_and_errors_do_not_stop_the_eval():
    import pathlib, tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    files = _eval_tasks(tmp)[1:]                       # good.yaml only
    install()
    report, _ = evals.run_eval(files, 1, "budget", out_root=tmp / "out", budget=20, progress=lambda *_: None)
    r = report["results"][0]
    assert not r["passed"] and r["result"] == "over token budget", r
    assert r["total_tokens"] == 30, r                  # lead + worker; the budget is checked per node

    class Boom:
        def __init__(self):
            self.calls = 0

        def invoke(self, msg):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("model fell over at " + str(pathlib.Path.home()) + "/secret")
            return SimpleNamespace(content=GOOD, usage_metadata={"input_tokens": 1, "output_tokens": 1,
                                                                 "total_tokens": 2})

    install()
    agent_nodes.MODELS["worker"] = Boom()
    report, _ = evals.run_eval(files, 2, "boom", out_root=tmp / "out", progress=lambda *_: None)
    first, second = report["results"]
    assert first["result"] == "error" and not first["passed"] and "RuntimeError" in first["error"], first
    assert str(pathlib.Path.home()) not in first["error"] and "~" in first["error"], first["error"]
    assert second["passed"], second                    # the next attempt still ran
    assert evals.summarize(report["results"])[-1]["errors"] == 1


def test_run_attempt_counts_any_error_past_its_deadline_as_a_timeout():
    import pathlib, tempfile

    from agent_loop import deadline

    cases = (("an error after the deadline", 100, RuntimeError("docker went away"), "timeout"),
             ("an error before the deadline", 10, RuntimeError("docker went away"), "error"),
             ("a wait cut a moment before the deadline", 10, deadline.AttemptTimeout("cut"), "timeout"))
    for name, step, raised, want in cases:
        now = [0.0]
        spec = SimpleNamespace(task="x", tests=[], kind="code", query=None, max_papers=None,
                               project=None, test_command=None, requirements=[], protected=[])
        out_dir = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))

        def fake_run(*args, **kwargs):
            now[0] += step
            raise raised

        with mock.patch.object(deadline, "_clock", lambda: now[0]), \
                mock.patch.object(evals, "run", fake_run):
            r = evals.run_attempt("t", spec, 1, "stamp", out_dir, None, deadline_at=50)

        assert r["result"] == want, name
        assert r["passed"] is False, name
        if want == "timeout":
            assert "error" not in r, name
        else:
            assert "RuntimeError" in r["error"], name


def test_run_attempt_counts_a_ready_wait_cut_by_the_limit_as_a_timeout():
    import pathlib, tempfile

    from agent_loop import deadline

    for name, ready_timeout, want in (("the limit cut the wait", 600, "timeout"),
                                      ("the wait ran its full time", 30, "error")):
        now = [100.0]
        stopped = []
        server = _escalation_server_for_deadline([], stopped, now)  # the server and the deadline share one clock
        spec = SimpleNamespace(task="x", tests=[], kind="code", query=None, max_papers=None,
                               project=None, test_command=None, requirements=[], protected=[])
        out_dir = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))

        def fake_run(*args, **kwargs):
            server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": ready_timeout})

        with mock.patch.object(deadline, "_clock", lambda: now[0]), \
                mock.patch.object(evals, "run", fake_run):
            r = evals.run_attempt("t", spec, 1, "stamp", out_dir, None, deadline_at=400)

        assert r["result"] == want, (name, r)
        assert len(stopped) == 1 and server.proc is None, (name, stopped, server.proc)
        if want == "timeout":
            assert "error" not in r, (name, r)
        else:
            assert "did not answer within 30 s" in r["error"], (name, r)


def test_escalation_that_ends_in_time_keeps_its_time_even_when_the_server_stop_crosses_the_reserve():
    from agent_loop import deadline, server as server_mod

    for name, answered_at, spent in (("answered just before the moved deadline", 167.9, False),
                                     ("answered at the moved deadline", 168.0, True)):
        now = [100.0]
        launched, stopped = [], []
        server = _escalation_server_for_deadline(launched, stopped, now)  # the server and the deadline share one clock
        server._answers = lambda url: _lists(launched, "m")
        server._stop = lambda proc: (stopped.append(proc), now.__setitem__(0, now[0] + 1.1))
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200):
            server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
            assert launched and deadline.remaining() == 100 - server_mod.SERVER_STOP_RESERVE, (name, deadline.remaining())
            now[0] = answered_at  # the escalation call ends here; the moved deadline is 200 - 32 = 168
            server.shutdown()
            assert len(stopped) == 1 and server.proc is None, (name, stopped, server.proc)
            assert deadline.expired() is spent, name
            if not spent:
                assert abs(deadline.remaining() - (200 - answered_at - 1.1)) < 1e-9, (name, deadline.remaining())


def test_run_attempt_reports_the_escalation_servers_start_seconds():
    import pathlib, tempfile

    spec = SimpleNamespace(task="x", tests=[], kind="code", query=None, max_papers=None,
                           project=None, test_command=None, requirements=[], protected=[])
    out_dir = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))

    def fake_run_sets(*args, **kwargs):
        evals.server.SERVER.start_seconds = 21.5
        return {}

    def fake_run_leaves(*args, **kwargs):
        return {}

    with mock.patch.object(evals.server.SERVER, "start_seconds", 9.9), \
            mock.patch.object(evals, "run", fake_run_sets):
        r = evals.run_attempt("t", spec, 1, "stamp", out_dir, None)
    assert r["server_start_seconds"] == 21.5, r

    with mock.patch.object(evals.server.SERVER, "start_seconds", 9.9), \
            mock.patch.object(evals, "run", fake_run_leaves):
        r = evals.run_attempt("t", spec, 1, "stamp", out_dir, None)
    assert "server_start_seconds" not in r, r


def test_run_eval_counts_an_attempt_past_its_limit_as_a_timeout():
    import pathlib, tempfile
    from agent_loop import deadline

    now = [0.0]

    class SlowWorker:
        def __init__(self, step, fails):
            self.step = step
            self.fails = fails

        def invoke(self, msg):
            now[0] += self.step
            if self.fails:
                raise RuntimeError("model fell over")
            return SimpleNamespace(content=GOOD, usage_metadata={
                "input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    cases = [
        ("inside the limit", 10, False, 300, "approved", True),
        ("past the limit", 400, False, 300, "timeout", False),
        ("no limit", 400, False, None, "approved", True),
        ("an error past the limit", 400, True, 300, "timeout", False),
        ("an error inside the limit", 10, True, 300, "error", False),
    ]
    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    files = _eval_tasks(tmp)[1:]                       # good.yaml only
    for index, (name, step, fails, attempt_limit, want_result, want_passed) in enumerate(cases):
        install()
        agent_nodes.MODELS["worker"] = SlowWorker(step, fails)
        with mock.patch.object(deadline, "_clock", lambda: now[0]):
            report, _ = evals.run_eval(files, 1, name, out_root=tmp / "out" / str(index),
                                       attempt_limit=attempt_limit, run_limit=None,
                                       progress=lambda *_: None)
        r = report["results"][0]
        summary = evals.summarize(report["results"])[-1]
        if want_passed:
            assert r["passed"] is True, (name, r)
            assert r["result"] not in ("timeout", "error"), (name, r)
        else:
            assert r["result"] == want_result, (name, r)
            assert r["passed"] is False, (name, r)
        if want_result == "timeout":
            assert "error" not in r, (name, r)
            assert summary["timeouts"] == 1, (name, summary)
            assert summary["errors"] == 0, (name, summary)
            assert fails or r["tokens"]["worker"] == 2, (name, r)  # what the cut attempt used still counts
        if want_result == "error":
            assert summary["errors"] == 1, (name, summary)
            assert summary["timeouts"] == 0, (name, summary)


def test_run_eval_stops_at_the_run_limit_and_records_why():
    import json, pathlib, tempfile
    from agent_loop import deadline

    now = [0.0]

    class SlowWorker:
        def invoke(self, msg):
            now[0] += 250
            return SimpleNamespace(content=GOOD, usage_metadata={
                "input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    files = _eval_tasks(tmp)[1:]                       # good.yaml only
    for index, (case, attempt_limit) in enumerate(
            [("an attempt limit too", 300), ("no attempt limit", None)]):
        now[0] = 0.0
        install()
        agent_nodes.MODELS["worker"] = SlowWorker()
        messages = []
        with mock.patch.object(deadline, "_clock", lambda: now[0]):
            report, path = evals.run_eval(files, 4, "runlimit",
                                          out_root=tmp / "out" / str(index),
                                          attempt_limit=attempt_limit, run_limit=600,
                                          progress=messages.append)

        results = report["results"]
        assert len(results) == 3, (case, results)
        for r in results[:2]:
            assert r["passed"] is True, (case, r)
            assert r["result"] not in ("timeout", "error"), (case, r)
        assert results[2]["result"] == "timeout", (case, results)
        assert results[2]["passed"] is False, (case, results)
        assert report["finished"] is False, (case, report)
        assert "run limit" in report["stopped"], (case, report)
        assert report["attempt_limit"] == attempt_limit, (case, report)
        assert report["run_limit"] == 600, (case, report)
        assert messages and messages[-1].startswith("stopped: "), (case, messages)
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["results"] == report["results"], (case, saved)
        assert saved["stopped"] == report["stopped"], (case, saved)


def test_run_eval_starts_no_attempt_at_the_very_second_the_run_limit_is_reached():
    import pathlib, tempfile
    from agent_loop import deadline

    now = [0.0]

    class SlowWorker:
        def invoke(self, msg):
            now[0] += 250
            return SimpleNamespace(content=GOOD, usage_metadata={
                "input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    install()
    agent_nodes.MODELS["worker"] = SlowWorker()
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        report, _ = evals.run_eval(_eval_tasks(tmp)[1:], 4, "runlimit", out_root=tmp / "out",
                                   attempt_limit=None, run_limit=500, progress=lambda *_: None)
    assert [r["result"] == "timeout" for r in report["results"]] == [False, True], report["results"]
    assert "2 of 4 attempts ran" in report["stopped"], report


def test_run_eval_starts_no_attempt_after_one_the_run_limit_cut_a_moment_early():
    """A socket can time out a moment before the clock reaches the deadline: the run is over then too."""
    import pathlib, tempfile
    from agent_loop import deadline
    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    files = _eval_tasks(tmp)[1:]
    for index, (name, attempt_limit, ran, want) in enumerate((("the run limit cut it", 900, 1, "1 of 3 attempts ran"),
                                                              ("the attempt limit cut it", 300, 3, None))):
        now, ends = [0.0], []

        def cut(task, spec, attempt, stamp, out_dir, budget, deadline_at=None):
            ends.append(deadline_at)
            now[0] = deadline_at - 0.01
            return {"task": task, "attempt": attempt, "passed": False, "result": "timeout", "laps": 1, "escalated": False,
                    "tokens": {}, "total_tokens": 0, "seconds": 1.0}
        with mock.patch.object(deadline, "_clock", lambda: now[0]), mock.patch.object(evals, "run_attempt", cut):
            report, _ = evals.run_eval(files, 3, "early", out_root=tmp / str(index), progress=lambda *_: None,
                                       attempt_limit=attempt_limit, run_limit=600 if want else 5000)
        assert len(ends) == len(report["results"]) == ran, (name, ends)
        assert report["finished"] is (want is None) and (want or "") in report.get("stopped", ""), (name, report)


def test_run_eval_starts_no_attempt_when_one_ends_cleanly_exactly_at_the_run_limit():
    """An attempt can end cleanly exactly at the run limit: the clock landing on run_end must stop the
    run there (`started >= run_end`, not `>`) and no further attempt may start, even though the last
    attempt was not cut by the limit (`cut_by_run` stays False)."""
    import pathlib, tempfile
    from agent_loop import deadline

    now = [0.0]
    starts = []

    def clean(task, spec, attempt, stamp, out_dir, budget, deadline_at=None):
        starts.append(attempt)
        now[0] = deadline_at          # the attempt ends exactly on the limit, without a timeout
        return {"task": task, "attempt": attempt, "passed": False, "result": "fail", "laps": 1,
                "escalated": False, "tokens": {}, "total_tokens": 0, "seconds": 1.0}

    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    files = _eval_tasks(tmp)[1:]                       # good.yaml only
    with mock.patch.object(deadline, "_clock", lambda: now[0]), \
            mock.patch.object(evals, "run_attempt", clean):
        report, _ = evals.run_eval(files, 2, "clean-limit", out_root=tmp / "out",
                                   attempt_limit=None, run_limit=600, progress=lambda *_: None)

    assert starts == [1], starts                        # a second attempt never starts
    assert len(report["results"]) == 1, report["results"]
    failed = sum(1 for r in report["results"] if not r["passed"])
    assert failed == 1, report["results"]               # the failed count does not go up
    assert report["finished"] is False, report
    assert "1 of 2 attempts ran" in report["stopped"], report


def test_run_eval_with_no_limits_runs_every_attempt_even_after_a_timeout_result():
    """With no attempt or run limit, a "timeout" result never stops the run: every attempt runs."""
    import pathlib, tempfile
    from agent_loop import deadline

    now = [0.0]
    attempts = []
    stamps = []

    def slow(task, spec, attempt, stamp, out_dir, budget, deadline_at=None):
        attempts.append(attempt)
        stamps.append(deadline_at)
        return {"task": task, "attempt": attempt, "passed": False, "result": "timeout", "laps": 1,
                "escalated": False, "tokens": {}, "total_tokens": 0, "seconds": 1.0}

    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    files = _eval_tasks(tmp)[1:]                       # good.yaml only
    with mock.patch.object(deadline, "_clock", lambda: now[0]), \
            mock.patch.object(evals, "run_attempt", slow):
        report, _ = evals.run_eval(files, 3, "no-limits", out_root=tmp / "out",
                                   attempt_limit=None, run_limit=None, progress=lambda *_: None)

    assert attempts == [1, 2, 3], attempts              # every attempt runs despite the timeouts
    assert all(s is None for s in stamps), stamps       # no deadline is handed to the attempt
    assert len(report["results"]) == 3, report["results"]
    assert report["finished"] is True, report
    assert "stopped" not in report, report


def test_eval_command_line_limits_reach_run_eval():
    import contextlib, io, sys

    class _Out(io.StringIO):
        def reconfigure(self, **kw):
            pass

    cases = [
        ("defaults", [], (300.0, 28800.0)),
        ("both off", ["--attempt-limit", "0", "--run-limit", "0"], (None, None)),
        ("set", ["--attempt-limit", "120", "--run-limit", "1.5"], (120.0, 5400.0)),
        ("negative attempt limit", ["--attempt-limit", "-1"], "refused"),
        ("negative run limit", ["--run-limit", "-2"], "refused"),
        ("nan attempt limit", ["--attempt-limit", "nan"], "refused"),
        ("infinite run limit", ["--run-limit", "inf"], "refused"),
        ("run limit infinite in seconds", ["--run-limit", "1e308"], "refused"),
    ]
    for name, argv, want in cases:
        recorded = {}

        def fake_run_eval(*args, **kwargs):
            recorded.update(kwargs)
            return {"results": []}, evals.runs.RUNS_DIR / "evals" / "x.json"

        with mock.patch.object(sys, "argv", ["evals", *argv]), \
                mock.patch.object(evals, "preflight", lambda *a, **kw: None), \
                mock.patch.object(evals, "run_eval", fake_run_eval):
            if want == "refused":
                try:
                    with contextlib.redirect_stdout(_Out()), \
                            contextlib.redirect_stderr(io.StringIO()):
                        evals.main()
                except SystemExit as exc:
                    assert exc.code == 2, (name, exc.code)
                    assert not recorded, (name, recorded)
                else:
                    assert False, (name, "not refused")
            else:
                with contextlib.redirect_stdout(_Out()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    evals.main()
                assert recorded["attempt_limit"] == want[0], (name, recorded)
                assert recorded["run_limit"] == want[1], (name, recorded)


def test_ready_timeout_warning_at_half_the_attempt_limit():
    server = {"start": ["x"], "ready_timeout": 150}
    msg = evals.ready_timeout_warning(server, 300)
    assert msg.startswith("warning: escalation_server.ready_timeout (150 s)"), msg
    assert "(300 s)" in msg, msg
    assert evals.ready_timeout_warning({"start": ["x"], "ready_timeout": 149}, 300) == ""
    assert evals.ready_timeout_warning({"start": ["x"], "ready_timeout": 300}, 300) != ""
    assert evals.ready_timeout_warning(None, 300) == ""
    assert evals.ready_timeout_warning(server, None) == ""


def test_eval_command_line_prints_the_ready_timeout_warning():
    import contextlib, io, sys

    class _Out(io.StringIO):
        def reconfigure(self, **kw):
            pass

    for argv, want in [(["evals", "--attempt-limit", "300"], True),
                       (["evals", "--attempt-limit", "0"], False)]:
        out = _Out()

        def fake_run_eval(*args, **kwargs):
            return {"results": []}, evals.runs.RUNS_DIR / "evals" / "x.json"

        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(evals, "preflight", lambda *a, **kw: None), \
                mock.patch.object(evals, "run_eval", fake_run_eval), \
                mock.patch.dict(evals.CONFIG, {"escalation_server": {"start": ["x"], "ready_timeout": 200}}), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()):
            evals.main()
        text = out.getvalue()
        if want:
            assert "warning: escalation_server.ready_timeout (200 s)" in text, text
        else:
            assert "warning: escalation_server.ready_timeout" not in text, text


class FailsOn(PromptLLM):
    """A PromptLLM whose call number `bad` raises instead of returning."""

    def __init__(self, reply, bad):
        super().__init__(lambda _m: reply)
        self.bad = bad

    def invoke(self, msg):
        if self.calls + 1 == self.bad:
            self.calls += 1
            raise RuntimeError("prediction aborted")
        return super().invoke(msg)


def _attempts(label, attempts=1):
    tmp = pathlib.Path(tempfile.mkdtemp())
    try:
        report, _ = evals.run_eval(_eval_tasks(tmp)[1:], attempts, label, out_root=tmp / "out",
                                   progress=lambda *_: None)
    finally:
        _force_remove(tmp)
    return report["results"]


def test_errored_attempt_counts_the_calls_that_returned_even_inside_the_failing_node():
    install()
    agent_nodes.MODELS["worker"] = FailsOn(BROKEN, bad=3)  # lap 1, the reflection, then lap 2 raises
    with _variants("reflect"):
        [r] = _attempts("err-reflect")
    assert r["result"] == "error" and r["passed"] is False, r
    assert r["tokens"] == {"lead": 15, "worker": 15, "reviewer": 15, "reflect": 15}, r
    assert r["total_tokens"] == 60 and r["laps"] == 1 and r["escalated"] is False, r


def test_errored_attempt_after_the_escalation_reports_it_under_escalate():
    install(code=BROKEN, escalation=GOOD)
    laps = agent_nodes.MAX_REJECTIONS
    agent_nodes.MODELS["reviewer"] = FailsOn("REJECTED: no", bad=laps + 1)  # the review of the escalation
    with mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": "ollama:big"}):
        [r] = _attempts("err-escalate")
    assert r["result"] == "error" and r["passed"] is False, r
    assert r["tokens"] == {"lead": 15, "worker": 15 * laps, "reviewer": 15 * laps, "escalate": 15}, r
    assert r["total_tokens"] == 15 * (2 * laps + 2) and r["laps"] == laps + 1 and r["escalated"] is True, r


def test_errored_attempt_carries_no_counts_over_from_the_attempt_before():
    install()
    agent_nodes.MODELS["lead"] = FailsOn("1. Do it", bad=2)  # attempt 2 fails on its very first call
    first, second, third = _attempts("err-carry", 3)
    assert first["passed"] and first["total_tokens"] == 45 and first["laps"] == 1, first
    assert second["result"] == "error" and second["tokens"] == {}, second
    assert second["total_tokens"] == 0 and second["laps"] == 0 and second["escalated"] is False, second
    assert third["passed"] and third["total_tokens"] == 45, third


def test_error_after_the_graph_finished_is_still_a_failed_attempt_with_its_tokens():
    install()
    with mock.patch.object(cli.runs, "write_record", side_effect=OSError("disk full")):
        [r] = _attempts("err-late")
    assert r["result"] == "error" and r["passed"] is False, r
    assert r["tokens"] == {"lead": 15, "worker": 15, "reviewer": 15} and r["total_tokens"] == 45, r
    assert r["laps"] == 1, r


def test_successful_attempt_tokens_still_come_from_the_final_state():
    install()
    with _variants("no_plan"):  # the state lists lead with 0 although no call was made
        [r] = _attempts("ok-no-plan")
    assert r["passed"] and r["tokens"] == {"lead": 0, "worker": 15, "reviewer": 15}, r


def test_config_override_and_model_preflight():
    import pathlib, tempfile
    from agent_loop import config
    assert config.override_path({}) is None
    alt = pathlib.Path(tempfile.mkdtemp()) / "alt.yaml"
    alt.write_text("models:" + NL + "  worker: ollama:other:1b" + NL, encoding="utf-8")
    assert config.override_path({"AGENT_LOOP_CONFIG": str(alt)}) == alt.resolve()
    try:
        config.override_path({"AGENT_LOOP_CONFIG": str(alt.parent / "typo.yaml")})
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("a missing override must not silently fall back to the default models")
    loaded = config.load_config(alt)
    assert loaded["models"]["worker"] == "ollama:other:1b" and loaded["models"]["lead"] == "ollama:gemma3:4b"

    tags = {"models": [{"name": "qwen2.5-coder:7b"}, {"name": "gemma3:4b"}, {"name": "tiny:latest"}]}
    models = {"lead": "ollama:gemma3:4b", "worker": "ollama:qwen2.5-coder:7b",
              "escalation": "ollama:qwen3:8b", "reviewer": "ollama:tiny"}
    assert evals.missing_models(models, tags) == ["qwen3:8b"]
    assert evals.missing_models({"w": "ollama:gemma3:4b"}, tags) == []


def test_every_container_gets_the_full_lockdown():
    import pathlib, tempfile
    ws = pathlib.Path(tempfile.mkdtemp())
    assert_cmd, project_cmd = checks._docker_cmd("n"), sandbox.project_docker_cmd("n", ws, "img", "pytest")
    for cmd in (assert_cmd, project_cmd):
        joined = " ".join(cmd)
        for flag in ("--network none", "--ipc none", "--read-only", "noexec,nosuid,nodev", "--cap-drop ALL",
                     "no-new-privileges", "--user 65534:65534", "--pull never", "--pids-limit",
                     "nofile=1024", "core=0", "--label agent-loop=sandbox"):
            assert flag in joined, (flag, joined)
        assert cmd[cmd.index("--memory-swap") + 1] == cmd[cmd.index("--memory") + 1], "swap must equal memory"
        assert "--privileged" not in cmd and "--pid" not in cmd and "docker.sock" not in joined, joined
    # nothing is mounted into the assert sandbox; the project one mounts only the workspace, read-only
    assert "--mount" not in assert_cmd and "-v" not in assert_cmd and "--volume" not in assert_cmd
    mounts = [project_cmd[i + 1] for i, a in enumerate(project_cmd) if a in ("--mount", "-v", "--volume")]
    assert len(mounts) == 1 and mounts[0].endswith("target=/work,readonly"), mounts


def test_project_mount_rejects_paths_that_could_inject_mount_options():
    import pathlib
    for bad in ("C:/tmp/a,readonly=false", 'C:/tmp/a"b', "C:/tmp/a'b"):
        try:
            sandbox.project_docker_cmd("n", pathlib.Path(bad), "img", "pytest")
        except ValueError as exc:
            assert "unsafe" in str(exc), exc
        else:
            raise AssertionError(bad)


def test_unisolated_sandbox_needs_an_explicit_override():
    import pathlib, tempfile
    from agent_loop import config
    d = pathlib.Path(tempfile.mkdtemp())
    local, junk = d / "local.yaml", d / "junk.yaml"
    local.write_text("sandbox: local" + NL, encoding="utf-8")
    junk.write_text("sandbox: nothing" + NL, encoding="utf-8")
    try:
        config.load_config(local, env={})
    except ValueError as exc:
        assert "NO isolation" in str(exc) and "AGENT_LOOP_ALLOW_LOCAL" in str(exc), exc
    else:
        raise AssertionError("a bare 'sandbox: local' must not load")
    assert config.load_config(local, env={"AGENT_LOOP_ALLOW_LOCAL": "1"})["sandbox"] == "local"
    for value in ("true", "yes", "0", ""):
        try:
            config.load_config(local, env={"AGENT_LOOP_ALLOW_LOCAL": value})
        except ValueError:
            continue
        raise AssertionError(f"override accepted {value!r}")
    try:
        config.load_config(junk, env={})
    except ValueError as exc:
        assert "docker" in str(exc), exc
    else:
        raise AssertionError("an unknown sandbox value must be an error")
    assert config.load_config(d / "missing.yaml", env={})["sandbox"] == "docker"
    assert config.CONFIG["sandbox"] == "docker", "the shipped config.yaml must stay on docker"


def test_self_check_runs_first_once_and_blocks_model_code_when_broken():
    secret_code = "def f():" + NL + "    return 'MODEL_CODE_MARKER'"
    seen = []

    def healthy(cmd, **kw):
        seen.append(kw.get("input"))
        if kw.get("input") == checks.PROBE:
            return SimpleNamespace(returncode=0, stdout="SANDBOX OK", stderr="")
        return SimpleNamespace(returncode=0, stdout="ALL TESTS PASSED", stderr="")

    with _docker_mode(verified=False), mock.patch.object(checks.subprocess, "run", healthy):
        assert checks.run_tests(secret_code, ["assert f()"])[0]
        assert seen[0] == checks.PROBE and "MODEL_CODE_MARKER" in seen[1], seen   # probe, then the code
        assert checks.run_tests(secret_code, ["assert f()"])[0]
        assert seen.count(checks.PROBE) == 1 and len(seen) == 3, "the probe runs once per process"

    seen.clear()

    def broken(cmd, **kw):
        seen.append(kw.get("input"))
        return SimpleNamespace(returncode=1, stdout="SANDBOX BROKEN: network reachable", stderr="")

    with _docker_mode(verified=False), mock.patch.object(checks.subprocess, "run", broken):
        ok, out = checks.run_tests(secret_code, ["assert f()"])
        assert not ok and "NOT run" in out and "network reachable" in out, out
        assert seen == [checks.PROBE], "model code must never reach a sandbox that failed its check"
        assert not checks.verify_sandbox()[0] and len(seen) == 2, "a failed check is not cached as a pass"

    seen.clear()
    ws = __import__("pathlib").Path(__import__("tempfile").mkdtemp())
    with _docker_mode(verified=False), mock.patch.object(checks.subprocess, "run", broken):
        ok, out = sandbox.run_project_tests(ws, "pytest", [])
        assert not ok and "NOT run" in out and seen == [checks.PROBE], (out, seen)

    def hangs(cmd, **kw):
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, 1)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with _docker_mode(verified=False), mock.patch.object(checks.subprocess, "run", hangs):
        ok, out = checks.run_tests(secret_code, ["assert f()"])
    assert not ok and "timed out" in out and "NOT run" in out, out


def test_real_docker_self_check_passes_and_really_detects_a_weak_container():
    if not _require_docker():
        return
    with _docker_mode(verified=False):
        ok, msg = checks.verify_sandbox()
        assert ok, msg
    # The probe is only worth anything if it fails on a container that is NOT locked down.
    weak = subprocess.run(
        ["docker", "run", "--rm", "-i", "--pull", "never", checks.CONFIG["sandbox_image"], "python", "-I", "-"],
        input=checks.PROBE, capture_output=True, encoding="utf-8", errors="replace")
    assert weak.returncode == 1 and "SANDBOX BROKEN" in weak.stdout, weak.stdout
    assert "runs as root" in weak.stdout and "capabilities not dropped" in weak.stdout, weak.stdout
    assert "no-new-privileges not set" in weak.stdout, weak.stdout


_CRED_NAMES = ("secrets.yaml", "credentials.json", "secrets.toml", ".env", "id_rsa")
_DUMMY = "dummy-value-not-real"
_TOKEN_PY = "def token():" + NL + "    return 1" + NL
_ADD_BLOCK = "`" * 3 + "python" + NL + "def add(a, b):" + NL + "    return a + b" + NL + "`" * 3
_TOKEN_BLOCK = "`" * 3 + "python" + NL + "def token():" + NL + "    return 2" + NL + "`" * 3


def _cred_project(folder):
    return _project(folder, {**BUGGY, **{name: "k: " + _DUMMY + NL for name in _CRED_NAMES}})


def test_patch_never_holds_a_credential_file():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    orig = _cred_project(root / "orig")
    ws = root / "ws"
    workspace.copy_project(orig, ws, max_bytes=100_000)
    assert workspace.make_patch(orig, ws) == ""
    (ws / "calc.py").write_bytes(("def add(a, b):" + NL + "    return a + b" + NL).encode())
    (ws / "secrets.json").write_bytes(("added " + _DUMMY + NL).encode())  # only in the workspace
    (ws / "secrets.yaml").write_bytes(("changed " + _DUMMY + NL).encode())  # in both
    patch = workspace.make_patch(orig, ws)
    assert "+    return a + b" in patch and _DUMMY not in patch, patch
    assert not [n for n in (*_CRED_NAMES, "secrets.json") if n in patch], patch
    if shutil.which("git"):
        (root / "p.patch").write_bytes(patch.encode("utf-8"))
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": orig.resolve().parent.as_posix()}
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(root / "p.patch")],
                       cwd=orig, env=env, check=True, capture_output=True)
        assert "a + b" in (orig / "calc.py").read_text(encoding="utf-8")
        assert all((orig / n).exists() for n in _CRED_NAMES), "git apply removed a credential file"


def test_patch_never_reads_a_credential_file_through_its_short_name():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    orig = _project(root / "orig", {"credentials.txt": _DUMMY + NL})
    if not (orig / "CREDEN~1.TXT").exists():
        raise unittest.SkipTest("no 8.3 short names here")
    ws = _project(root / "ws", {"creden~1.txt": "x" + NL})  # a lower-case suffix, so it is compared
    assert workspace.project_files(ws) == ["creden~1.txt"]
    assert workspace.make_patch(orig, ws) == ""
    result = workspace.apply_blocks(orig, FENCE + "creden~1.txt" + NL + "x" + NL + FENCE)
    assert result.skipped and (orig / "credentials.txt").read_text(encoding="utf-8") == _DUMMY + NL, result


def test_apply_blocks_never_writes_a_credential_file():
    import pathlib, tempfile
    ws = _project(pathlib.Path(tempfile.mkdtemp()) / "ws", dict(BUGGY))
    names = ["secrets.yaml", ".env", "sub/Credentials.JSON", "./SECRETS.yml", "sub/./id_rsa", ".env.",
             "deploy.pem", "deploy.pem.", "secrets.",
             "\u017fecrets.yaml"]  # long s: a Mac disk opens secrets.yaml by this name
    reply = NL.join(FENCE + name + NL + "k = 1" + NL + FENCE for name in names) + NL + FIX
    for protected in (workspace.DEFAULT_PROTECTED, []):
        if os.name != "nt":  # only Windows drops a trailing dot; elsewhere it is another file
            reply = reply.replace(FENCE + "deploy.pem." + NL, FENCE + "deploy.pem" + NL)
        result = workspace.apply_blocks(ws, reply, protected=protected)
        assert result.written == ["calc.py"] and not result.errors, result
        assert len(result.skipped) == len(names), result.skipped
        assert all(e.endswith(": looks like a credential file, edit ignored") for e in result.skipped), result.skipped
        assert sorted(p.name for p in ws.iterdir()) == ["calc.py", "test_calc.py"], list(ws.iterdir())


def test_apply_blocks_never_places_an_unlabelled_block_in_a_credential_file():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    orig = _project(root / "orig", {**BUGGY, "secrets.py": _TOKEN_PY})
    ws = root / "ws"
    workspace.copy_project(orig, ws, max_bytes=100_000)
    skip = ["secrets.py: looks like a credential file, edit ignored"]
    result = workspace.apply_blocks(ws, _TOKEN_BLOCK, original=orig)
    assert not result.written and not result.errors and result.skipped == skip, result
    result = workspace.apply_blocks(ws, _ADD_BLOCK + NL + _TOKEN_BLOCK, original=orig)
    assert result.written == ["calc.py"] and not result.errors and result.skipped == skip, result
    assert not (ws / "secrets.py").exists()


def test_project_run_applies_the_rest_when_a_placed_block_is_a_credential_file():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _project(root / "orig", {**BUGGY, "secrets.py": _TOKEN_PY})
    install()
    agent_nodes.MODELS["worker"] = SeqLLM([_ADD_BLOCK + NL + _TOKEN_BLOCK])
    agent_nodes.MODELS["reviewer"] = FakeLLM("APPROVED: looks right")
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests([])):
        values = cli.run("Fix add()", kind="project", project=str(root / "orig"), thread="placed",
                         runs_dir=root / "runs", max_pauses=0, resume_with="stop")
    assert values["approved"] and values["changed"] == ["calc.py"], values
    assert "secrets.py: looks like a credential file" in values["test_output"], values["test_output"]


def test_patch_never_reads_a_credential_file_through_a_symlink():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    orig = _project(root / "orig", {"credentials.txt": _DUMMY + NL})
    try:
        os.symlink(orig / "credentials.txt", orig / "notes.txt")
    except OSError as exc:
        raise unittest.SkipTest(f"symlinks are refused here: {exc}")
    ws = _project(root / "ws", {"notes.txt": "x" + NL})
    assert workspace.make_patch(orig, ws) == ""


def test_project_run_names_the_credential_files_it_leaves_out_of_the_patch():
    import io, pathlib, tempfile
    for extra in ({"secrets.yaml": "k: " + _DUMMY + NL, "sub/.env": "A=" + _DUMMY + NL,
                   ".venv/cert.pem": "x" + NL}, {}):  # a skipped folder is not looked at
        root = pathlib.Path(tempfile.mkdtemp())
        _project(root / "orig", BUGGY)
        _project(root / "runs" / "old" / "workspace", {**BUGGY, **extra})  # as a thread from before would be
        install()
        agent_nodes.MODELS["worker"] = SeqLLM([FIX])
        agent_nodes.MODELS["reviewer"] = FakeLLM("APPROVED: looks right")
        out = io.StringIO()
        with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests([])):
            with contextlib.redirect_stdout(out):
                cli.run("Fix add()", kind="project", project=str(root / "orig"), thread="old",
                        runs_dir=root / "runs", resume_with="stop")
        notes = [line for line in out.getvalue().splitlines() if "left out of the patch" in line]
        wanted = ["note: left out of the patch (look like credentials): secrets.yaml, sub/.env"] if extra else []
        assert notes == wanted and _DUMMY not in out.getvalue(), out.getvalue()
        assert "+    return a + b" in (root / "runs" / "old" / "changes.patch").read_text(encoding="utf-8")


def test_project_run_keeps_credential_files_out_of_the_review_and_the_patch():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _cred_project(root / "orig")
    reply = FIX + NL + FENCE + "secrets.yaml" + NL + "k: 1" + NL + FENCE
    install()
    agent_nodes.MODELS["worker"] = SeqLLM([reply])
    reviewer = SeqLLM(["APPROVED: looks right"])
    agent_nodes.MODELS["reviewer"] = reviewer
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests([])):
        values = cli.run("Fix add()", kind="project", project=str(root / "orig"), thread="creds",
                         runs_dir=root / "runs", resume_with="stop")
    assert values["approved"] and values["changed"] == ["calc.py"], values
    patch = (root / "runs" / "creds" / "changes.patch").read_text(encoding="utf-8")
    prompt = reviewer.prompts[0]
    assert "+    return a + b" in prompt and "+    return a + b" in patch
    for text in (patch, prompt.split("Project tests:")[0]):
        assert _DUMMY not in text and not [n for n in _CRED_NAMES if n in text], text
    assert _DUMMY not in prompt and _DUMMY not in (root / "runs" / "creds.json").read_text(encoding="utf-8")


def test_protected_credential_file_counts_only_when_in_the_workspace():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    orig = _project(root / "orig", {**BUGGY, "tests/credentials.json": "{}" + NL})
    ws = root / "ws"
    workspace.copy_project(orig, ws, max_bytes=100_000)
    p = workspace.DEFAULT_PROTECTED
    assert workspace.protected_changes(orig, ws, p) == []
    (ws / "tests").mkdir()
    for text in ("[]" + NL, "{}" + NL):  # even a copy of the original was not put there by the loop
        (ws / "tests" / "credentials.json").write_bytes(text.encode())
        assert workspace.protected_changes(orig, ws, p) == ["tests/credentials.json"]


def test_credential_files_are_not_copied_and_key_shaped_content_refuses_the_project():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    fake_key = "sk-" + "A" * 24
    src = _project(root / "src", {"app.py": "x = 1" + NL, ".env": "TOKEN=abc" + NL, ".env.local": "A=1" + NL,
                                  "deploy.pem": "pem", "id_rsa": "rsa", "sub/credentials.json": "{}",
                                  "tests/test_app.py": "def test(): pass" + NL, ".envrc": "export A=1" + NL})
    skipped = workspace.copy_project(src, root / "ws", max_bytes=100_000)
    assert skipped == [".env", ".env.local", ".envrc", "deploy.pem", "id_rsa", "sub/credentials.json"], skipped
    assert workspace.project_files(root / "ws") == ["app.py", "tests/test_app.py"]
    assert not (root / "ws" / ".env").exists() and not (root / "ws" / "id_rsa").exists()

    leaky = _project(root / "leaky", {"config.py": f'API_KEY = "{fake_key}"' + NL})
    try:
        workspace.copy_project(leaky, root / "ws2", max_bytes=100_000)
    except workspace.WorkspaceError as exc:
        assert "config.py" in str(exc) and fake_key not in str(exc), exc    # names the file, never the secret
    else:
        raise AssertionError("a key-shaped string must refuse the project")
    assert not (root / "ws2").exists(), "nothing is copied when the project is refused"

    pem = _project(root / "pem", {"notes.txt": "-----BEGIN RSA PRIVATE KEY-----" + NL + "abc" + NL})
    try:
        workspace.copy_project(pem, root / "ws3", max_bytes=100_000)
    except workspace.WorkspaceError:
        pass
    else:
        raise AssertionError("a private key block must refuse the project")


def test_thread_ids_stay_plain():
    from agent_loop import runs
    for good in ("live-slug2", "a.b_c-1", "x", "eval-20261029-164049-baba-slugify-1", "A" * 80):
        assert runs.valid_thread(good), good
    for bad in ("", "../x", "a/b", "a" + chr(92) + "b", "a,b", ".hidden", "a b", "A" * 81, "a..b", "x;y", "-x"):
        assert not runs.valid_thread(bad), bad
    assert runs.valid_thread(runs.new_thread_id("some task!! name")), "generated ids are always valid"


FAKE_KEY = "sk-" + "B" * 24


def _traced_run(root, *, reply=GOOD, thread="demo", resume="stop", tests=None):
    install(code=reply)
    # A fresh InMemorySaver per call keeps checkpoint state from leaking across tests.
    from langgraph.checkpoint.memory import InMemorySaver
    return cli.run("is_palindrome", tests=tests or checks.TESTS, thread=thread,
                   runs_dir=root, resume_with=resume,
                   app=graph_mod.compile_graph(InMemorySaver()))


def _events(root, thread="demo"):
    import json
    lines = (root / thread / "trace.jsonl").read_text(encoding="utf-8").split(NL)
    return [json.loads(x) for x in lines if x]


def test_trace_records_what_each_model_was_asked_and_said():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _traced_run(root)
    ev = _events(root)
    kinds = [e["event"] for e in ev]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end", kinds
    for role in ("lead", "worker", "reviewer"):
        starts = [e for e in ev if e["event"] == "llm_start" and e["role"] == role]
        ends = [e for e in ev if e["event"] == "llm_end" and e["role"] == role]
        assert len(starts) == len(ends) == 1, (role, kinds)
        assert starts[0]["prompt"] and ends[0]["reply"] and ends[0]["tokens"]["total_tokens"] == 15
        assert kinds.index("llm_start") <= ev.index(starts[0])
    worker_end = next(e for e in ev if e["event"] == "llm_end" and e["role"] == "worker")
    assert "def is_palindrome" in worker_end["reply"], worker_end
    check = next(e for e in ev if e["event"] == "node" and e["node"] == "check")
    assert check["update"]["tests_passed"] is True and "ALL TESTS PASSED" in check["update"]["test_output"]
    assert "work" not in check["update"] and "tokens" not in check["update"], "bulky fields are not repeated"
    end = ev[-1]
    assert end["result"] == "approved" and end["approved"] and end["tokens"]["worker"]["calls"] == 1, end
    assert all(isinstance(e["ts"], float) for e in ev) and ev == sorted(ev, key=lambda e: e["ts"])


def test_trace_covers_pauses_owner_calls_errors_and_turns_off_afterwards():
    import pathlib, tempfile
    from agent_loop import trace
    root = pathlib.Path(tempfile.mkdtemp())
    _traced_run(root, reply=BROKEN, thread="capped", tests=checks.TESTS)
    kinds = [e["event"] for e in _events(root, "capped")]
    assert "pause" in kinds and "owner_call" in kinds and kinds[-1] == "run_end", kinds
    assert kinds.index("pause") < kinds.index("owner_call") < kinds.index("run_end")
    assert _events(root, "capped")[-1]["result"] == "capped"  # _traced_run resumes with the flag
    assert trace._sink is None, "the sink is released after a run"

    class Boom:
        def invoke(self, msg):
            raise RuntimeError("model fell over")

    install()
    agent_nodes.MODELS["worker"] = Boom()
    try:
        cli.run("is_palindrome", thread="crash", runs_dir=root, resume_with="stop")
    except RuntimeError:
        pass
    else:
        raise AssertionError("the error must still propagate")
    crash = _events(root, "crash")
    assert any(e["event"] == "llm_error" for e in crash) and crash[-1]["event"] == "run_error", crash
    assert trace._sink is None, "the sink is released even when the run crashes"

    install()
    cli.run("is_palindrome", thread="untraced", resume_with="stop")          # no runs_dir: no trace
    assert not (root / "untraced").exists()


def test_trace_redacts_key_shaped_strings_and_cuts_huge_text():
    import pathlib, tempfile
    from agent_loop import trace
    root = pathlib.Path(tempfile.mkdtemp())
    leaky = GOOD + NL + f"API_KEY = '{FAKE_KEY}'" + NL + "x" * (trace.MAX_TEXT + 500)
    _traced_run(root, reply=leaky, thread="leaky")
    text = (root / "leaky" / "trace.jsonl").read_text(encoding="utf-8")
    assert FAKE_KEY not in text and "[redacted]" in text, "key-shaped strings never reach the trace"
    reply = next(e for e in _events(root, "leaky") if e["event"] == "llm_end" and e["role"] == "worker")["reply"]
    assert len(reply) < trace.MAX_TEXT + 100 and "chars, cut" in reply, len(reply)


class _Client:
    """A bare HTTP client against the dashboard, with full control over headers."""

    def __init__(self, server, token="testtoken"):
        self.server, self.token = server, token

    def request(self, method, path, headers=None, cookie=True, host=None, body=None):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=HANG_GUARD)
        hdrs = {"Host": host or f"127.0.0.1:{self.server.port}"}
        if cookie:
            hdrs["Cookie"] = f"dash={self.token}"
        hdrs.update(headers or {})
        # One write for headers and body. The server refuses some requests without reading the body
        # and closes; a body still on its way then resets the connection and loses the response.
        # All requests here fit the server's 8192-byte read buffer.
        parts = []
        conn.connect()
        conn.send = parts.append
        conn.request(method, path, body=body, headers=hdrs)
        del conn.send
        conn.send(b"".join(parts))
        resp = conn.getresponse()
        body = resp.read()
        out = (resp.status, {k.lower(): v for k, v in resp.getheaders()}, body)
        conn.close()
        return out

    def get_json(self, path, **kw):
        import json
        status, headers, body = self.request("GET", path, **kw)
        return status, json.loads(body or b"null"), headers


@contextlib.contextmanager
def _dashboard(root, timeout=HANG_GUARD):
    """A running dashboard. Its limit for a request is not the shipped one, so a slow machine does not fail a test."""
    import threading
    from agent_loop import dashboard
    server = dashboard.Dashboard(root, port=0, token="testtoken")
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        with mock.patch.object(dashboard._Handler, "timeout", timeout):
            yield _Client(server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=HANG_GUARD)


def test_dashboard_listens_on_loopback_only_and_nobody_else_can_take_the_port():
    import pathlib, tempfile
    from agent_loop import dashboard
    with _dashboard(pathlib.Path(tempfile.mkdtemp())) as c:
        assert c.server.server_address[0] == "127.0.0.1", c.server.server_address
        try:
            dashboard.Dashboard(pathlib.Path(tempfile.mkdtemp()), port=c.server.port)
        except OSError:
            pass
        else:
            raise AssertionError("a second program must not be able to bind the same port")
        if os.name == "nt":  # no bind on this account shows the difference, so ask the socket
            import socket
            assert c.server.socket.getsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE)


def _no_name_lookup_allowed():
    import socket
    boom = mock.Mock(side_effect=AssertionError("a host name was looked up"))
    return mock.patch.multiple(socket, getfqdn=boom, gethostbyaddr=boom, gethostbyname=boom, gethostbyname_ex=boom,
                               getnameinfo=boom, getaddrinfo=boom)


def test_dashboard_is_made_without_looking_up_a_host_name():
    import pathlib, tempfile
    from agent_loop import dashboard
    with _no_name_lookup_allowed():
        server = dashboard.Dashboard(pathlib.Path(tempfile.mkdtemp()), port=0)
    try:
        assert server.server_port == server.socket.getsockname()[1] != 0, server.server_port
        assert server.server_name == "127.0.0.1", server.server_name
    finally:
        server.server_close()


def test_no_test_server_asks_for_a_host_name():
    import re
    with _no_name_lookup_allowed():
        for make in (_HTTPServer, _ThreadingHTTPServer):
            server = make(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
            server.server_close()
            assert (server.server_name, server.server_port) == server.server_address and server.server_port
    plain = re.findall(r"\b(?:Threading)?HTTPServer\(", pathlib.Path(__file__).read_text(encoding="utf-8"))
    assert not plain, f"make test servers with _HTTPServer or _ThreadingHTTPServer, found {plain}"


def test_dashboard_needs_the_token_the_right_host_and_only_allows_get():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _traced_run(root)
    with _dashboard(root) as c:
        for path in ("/", "/api/runs", "/api/trace?id=demo&after=0", "/app.js"):
            assert c.request("GET", path, cookie=False)[0] == 403, path           # no token
            assert c.request("GET", path, headers={"Cookie": "dash=wrong"}, cookie=False)[0] == 403, path
        assert c.request("GET", "/?t=wrong", cookie=False)[0] == 403
        assert c.request("GET", "/api/runs?t=testtoken", cookie=False)[0] == 403, "the URL token only works on /"

        status, headers, _ = c.request("GET", "/?t=testtoken", cookie=False)
        assert status == 302 and headers["location"] == "/" and "testtoken" not in headers["location"], headers
        cookie = headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/" in cookie, cookie
        assert c.request("GET", "/")[0] == 200

        # DNS-rebinding defence: right cookie, wrong Host
        for host in ("evil.example", "evil.example:80", "127.0.0.1:1", "127.0.0.1", "0.0.0.0:%d" % c.server.port):
            assert c.request("GET", "/api/runs", host=host)[0] == 403, host
        assert c.request("GET", "/api/runs", host=f"localhost:{c.server.port}")[0] == 200

        for method in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS"):
            status, headers, _ = c.request(method, "/api/runs")
            assert status == 405 and headers["allow"] == "GET", (method, status)
            assert not any(k.startswith("access-control") for k in headers), "no CORS, ever"


def test_dashboard_responses_carry_a_strict_policy_and_never_allow_cross_origin_reads():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _traced_run(root)
    with _dashboard(root) as c:
        for path in ("/", "/app.js", "/app.css", "/api/runs", "/api/evals", "/missing"):
            status, headers, _ = c.request("GET", path)
            csp = headers["content-security-policy"]
            assert "script-src 'self'" in csp and "default-src 'none'" in csp and "frame-ancestors 'none'" in csp, csp
            assert "unsafe-inline" not in csp and "unsafe-eval" not in csp and "http" not in csp, csp
            assert headers["x-content-type-options"] == "nosniff" and headers["cache-control"] == "no-store"
            assert headers["x-frame-options"] == "DENY" and headers["referrer-policy"] == "no-referrer"
            assert headers["cross-origin-resource-policy"] == "same-origin"
            assert not any(k.startswith("access-control") for k in headers), path
        assert c.request("GET", "/api/runs")[1]["content-type"].startswith("application/json")


def test_dashboard_page_files_cannot_inject_markup_or_pull_in_anything_remote():
    import pathlib, re
    web = pathlib.Path(__file__).resolve().parent / "agent_loop" / "web"
    scripts = {n: (web / n).read_text(encoding="utf-8") for n in ("app.js", "logic.js")}
    js = NL.join(scripts.values())
    html, css = [(web / n).read_text(encoding="utf-8") for n in ("index.html", "app.css")]
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function",
                   "srcdoc", "javascript:", ".href", "setAttribute(\"href\"", "setAttribute(\"src\"",
                   "setAttribute(\"style\"", "style:", "XMLHttpRequest", "WebSocket", "import("):
        for name, source in scripts.items():
            assert banned not in source, f"{name} uses {banned}"
    # The SVG namespace is an identifier the browser never fetches; it is the only address allowed.
    everything = (js + html + css).replace("http://www.w3.org/2000/svg", "")
    assert not re.search(r"https?://", everything), "the page must not reference any remote address"
    assert "style=" not in html and not re.search(r"<script(?![^>]*\ssrc=)", html), "no inline script or style"
    assert not re.search(r"\son[a-z]+\s*=", html), "no inline event handlers"
    assert "@import" not in css and "url(" not in css


def test_dashboard_lists_runs_pages_traces_and_refuses_hostile_ids():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    html_attack = '<script>alert(1)</script></pre><img src=x onerror=alert(1)>'
    _traced_run(root, reply=html_attack + NL + GOOD)
    (root / "demo" / "changes.patch").write_bytes(("--- a/x" + NL + "+++ b/x" + NL).encode("utf-8"))
    secret = root.parent / "outside-secret"
    secret.mkdir(exist_ok=True)
    (secret / "trace.jsonl").write_text('{"event":"llm_end","reply":"TOP SECRET"}' + NL, encoding="utf-8")
    with _dashboard(root) as c:
        status, data, _ = c.get_json("/api/runs")
        run = next(r for r in data["runs"] if r["id"] == "demo")
        assert run["status"] == "finished" and run["result"] == "approved" and run["calls"] == 3, run
        assert run["kind"] == "code" and run["models"], run

        status, first, headers = c.get_json("/api/trace?id=demo&after=0")
        assert status == 200 and first["total"] == len(_events(root)) and first["next"] == first["total"], first
        status, rest, _ = c.get_json("/api/trace?id=demo&after=4")
        assert rest["events"] == first["events"][4:], "paging by index returns exactly the later events"
        status, tail, _ = c.get_json(f"/api/trace?id=demo&after={first['total']}")
        assert status == 200 and tail["events"] == [], tail

        # hostile model output is only ever JSON data, never a page
        worker = next(e for e in first["events"] if e["event"] == "llm_end" and e["role"] == "worker")
        assert html_attack in worker["reply"] and headers["content-type"].startswith("application/json")
        assert headers["x-content-type-options"] == "nosniff"

        assert c.get_json("/api/patch?id=demo")[1]["patch"].startswith("--- a/x")
        assert c.get_json("/api/trace?id=demo&after=abc")[0] == 400
        assert c.get_json("/api/trace?id=demo&after=-1")[0] == 400

        outside = "../" + secret.name
        for ident in (outside, "demo/../../" + secret.name, "%2e%2e/" + secret.name, "..%2f" + secret.name,
                      "/etc/passwd", "C:/Windows/win.ini", "demo%5C..%5Cx", "demo/..", ".", "", "evals",
                      "demo/trace.jsonl", "a/b/c/d/e/f", "demo;x", "demo%00", "x" * 400):
            status, body, _ = c.get_json("/api/trace?id=" + ident + "&after=0")
            assert status in (400, 404) and "TOP SECRET" not in str(body), (ident, status)
        assert c.request("GET", "/../agent_loop/config.py")[0] == 404
        assert c.request("GET", "/app.js/../../config.yaml")[0] == 404
        assert b"TOP SECRET" not in c.request("GET", "/api/trace?id=" + outside)[2]


def test_a_run_id_the_filesystem_cannot_hold_is_not_found():
    from agent_loop import dashboard
    root = pathlib.Path(tempfile.mkdtemp())
    longest = "a" * 80  # the longest id runs.py accepts
    (root / longest).mkdir()
    (root / longest / "trace.jsonl").write_bytes(b"")
    assert dashboard.trace_path(root, longest) == (root / longest / "trace.jsonl").resolve()
    # too long for a file name: refused by the pattern, before the filesystem is asked
    with mock.patch.object(pathlib.Path, "resolve", side_effect=AssertionError("filesystem was asked")):
        for ident in ("x" * 256, "x" * 400, longest + "/" + "x" * 256):
            assert dashboard.trace_path(root, ident) is None, len(ident)
    # a filesystem that refuses the name anyway is "not found", not a server error
    with mock.patch.object(pathlib.Path, "is_file", side_effect=OSError(36, "File name too long")):
        assert dashboard.trace_path(root, longest) is None
    # OSError from resolve() itself is also "not found"
    with mock.patch.object(pathlib.Path, "resolve", side_effect=OSError(36, "File name too long")):
        assert dashboard.trace_path(root, longest) is None


def test_dashboard_shows_a_run_that_is_still_being_written():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    d = root / "live"
    d.mkdir()
    start = '{"ts": 1.0, "event": "run_start", "kind": "code", "task": "t", "models": {}}'
    ask = '{"ts": 2.0, "event": "llm_start", "role": "worker", "model": "m", "prompt": "p"}'
    (d / "trace.jsonl").write_bytes((start + NL + ask + NL + '{"ts": 3.0, "event": "llm_en').encode("utf-8"))
    with _dashboard(root) as c:
        run = next(r for r in c.get_json("/api/runs")[1]["runs"] if r["id"] == "live")
        assert run["status"] == "running" and run["thinking"] is True and run["events"] == 2, run
        assert c.get_json("/api/trace?id=live&after=0")[1]["total"] == 2, "a half-written line is not served"
        with open(d / "trace.jsonl", "ab") as f:
            f.write(b'd", "role": "worker", "reply": "r", "seconds": 1.0, "tokens": {}}' + b"\n")
        run = next(r for r in c.get_json("/api/runs")[1]["runs"] if r["id"] == "live")
        assert run["events"] == 3 and run["thinking"] is False, run
        (d / "trace.jsonl").write_bytes((start + NL + "this is not json" + NL).encode("utf-8"))
        assert c.get_json("/api/trace?id=live&after=0")[1]["total"] == 1, "a corrupt line is skipped, not fatal"


def test_dashboard_serves_eval_reports_and_comparisons_by_validated_name():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    tmp = pathlib.Path(tempfile.mkdtemp())
    files = _eval_tasks(tmp)
    install()
    agent_nodes.MODELS["worker"] = PromptLLM(lambda m: BROKEN if "BADTASK" in m else GOOD)
    first, p1 = evals.run_eval(files, 1, "alpha", out_root=root / "evals", progress=lambda *_: None)
    second, p2 = evals.run_eval(files, 2, "beta", out_root=root / "evals", progress=lambda *_: None)
    with _dashboard(root) as c:
        reports = c.get_json("/api/evals")[1]["reports"]
        assert {r["name"] for r in reports} == {p1.name, p2.name}, reports
        assert all(r["finished"] for r in reports)
        status, data, _ = c.get_json("/api/eval?name=" + p2.name)
        rows = {r["task"]: r for r in data["summary"]}
        assert rows["good"]["passes"] == 2 and rows["bad"]["passes"] == 0 and data["report"]["label"] == "beta"
        status, data, _ = c.get_json(f"/api/compare?a={p1.name}&b={p2.name}")
        assert status == 200 and "A = alpha   B = beta" in data["text"], data
        for bad in ("../" + p1.name, "nope.json", "..%2fx.json", p1.name + "/", "a.json%00", "", "x" * 300 + ".json"):
            assert c.get_json("/api/eval?name=" + bad)[0] == 404, bad
        assert c.get_json("/api/compare?a=" + p1.name + "&b=nope.json")[0] == 404


def _outside_fences(markdown: str) -> str:
    """The Markdown that is NOT inside a code fence. Model text must never appear here."""
    import re
    outside, fence = [], None
    for line in markdown.split(NL):
        m = re.fullmatch(r"(`{3,})[A-Za-z]*", line)
        if fence is None:
            if m:
                fence = len(m.group(1))
            else:
                outside.append(line)
        elif re.fullmatch(r"`{%d,}" % fence, line):
            fence = None
    assert fence is None, "a code fence was never closed"
    return NL.join(outside)


def test_export_keeps_every_model_written_byte_inside_a_code_fence():
    from agent_loop import dashboard
    assert dashboard.fence_for("plain") == "`" * 3
    assert dashboard.fence_for("a " + "`" * 3 + " b") == "`" * 4
    assert dashboard.fence_for("`" * 7 + " x `") == "`" * 8
    assert dashboard.export_filename("evals/a b/../c") == "evals_a_b_._c.md"
    assert dashboard.export_filename("../../x") == "x.md" and dashboard.export_filename("...") == "run.md"
    hostile = "HOSTILE<script>alert(1)</script>" + NL + "`" * 3 + NL + "# fake heading" + NL + "`" * 9 + NL + "[x](javascript:1)"
    events = [
        {"ts": 1.0, "event": "run_start", "kind": "code", "task": hostile, "models": {"worker": "m" + hostile}},
        {"ts": 2.0, "event": "llm_start", "role": "worker", "model": "m", "prompt": hostile},
        {"ts": 3.0, "event": "llm_end", "role": "worker", "seconds": 1.0, "reply": hostile, "tokens": {"total_tokens": 5}},
        {"ts": 4.0, "event": "node", "node": "check", "seconds": 1.0, "update": {"test_output": hostile}},
        {"ts": 5.0, "event": "pause", "number": 1, "info": {"review": hostile}},
        {"ts": 6.0, "event": "owner_call", "text": hostile, "source": "dashboard"},
        {"ts": 7.0, "event": "llm_error", "role": "reviewer", "seconds": 1.0, "error": hostile},
        {"ts": 8.0, "event": "run_end", "result": "stopped by owner", "rejections": 3, "pauses": 1},
    ]
    report = dashboard.render_report("demo/x", events, "diff --git a/x b/x" + NL + hostile)
    assert report.count("HOSTILE") >= 8, "the content is all there"
    outside = _outside_fences(report)
    for marker in ("HOSTILE", "<script>", "fake heading", "javascript:", "alert(1)"):
        assert marker not in outside, f"{marker!r} escaped its code fence"
    assert "# Run demo_x" in outside and "stopped by owner" in outside


def test_report_calls_a_flag_stop_automatic_and_only_real_owner_replies_owner():
    from agent_loop import dashboard
    events = [
        {"ts": 1.0, "event": "run_start", "kind": "code", "task": "t", "models": {}},
        {"ts": 2.0, "event": "owner_call", "text": "stop", "source": "flag"},
        {"ts": 3.0, "event": "owner_call", "text": "stop", "source": "terminal"},
        {"ts": 4.0, "event": "owner_call", "text": "stop", "source": "dashboard"},
        {"ts": 5.0, "event": "owner_call", "text": "stop"},
        {"ts": 6.0, "event": "run_end", "result": "capped", "rejections": 3, "pauses": 0},
    ]
    report = dashboard.render_report("demo/x", events, None)
    assert "### 1. automatic reply (flag)" in report, report
    assert "owner replied (flag)" not in report, report
    assert "### 2. owner replied (terminal)" in report, report
    assert "### 3. owner replied (dashboard)" in report, report
    assert "### 4. owner replied (terminal)" in report, report


def test_dashboard_export_session_and_eval_stats_endpoints():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _traced_run(root, reply="<script>1</script>" + NL + GOOD)
    tmp = pathlib.Path(tempfile.mkdtemp())
    install()
    agent_nodes.MODELS["worker"] = PromptLLM(lambda m: BROKEN if "BADTASK" in m else GOOD)
    evals.run_eval(_eval_tasks(tmp), 2, "stats", out_root=root / "evals", progress=lambda *_: None)
    with _dashboard(root) as c:
        status, headers, body = c.request("GET", "/api/export?id=demo")
        text = body.decode("utf-8")
        assert status == 200 and headers["content-type"].startswith("text/markdown"), headers
        assert headers["content-disposition"] == 'attachment; filename="demo.md"', headers
        assert headers["x-content-type-options"] == "nosniff" and "<script>1</script>" in text
        assert "<script>" not in _outside_fences(text)
        for bad in ("../x", "nope", "", "a/b/c/d/e/f", "%2e%2e/x"):
            assert c.request("GET", "/api/export?id=" + bad)[0] == 404, bad
        assert c.request("GET", "/api/export?id=demo", cookie=False)[0] == 403

        assert c.request("GET", "/api/session", cookie=False)[0] == 403
        csrf = c.get_json("/api/session")[1]["csrf"]
        assert isinstance(csrf, str) and len(csrf) >= 20 and csrf == c.get_json("/api/session")[1]["csrf"]
        assert csrf != "testtoken", "the CSRF value is separate from the login token"

        report = c.get_json("/api/evals")[1]["reports"][0]
        assert (report["passes"], report["n"], report["rate"]) == (2, 4, 0.5), report
        assert report["mean_tokens"] and report["mean_seconds"] is not None

        status, headers, body = c.request("GET", "/logic.js")
        assert status == 200 and headers["content-type"].startswith("text/javascript") and b"parseDiff" in body


def test_page_logic_passes_its_node_tests():
    import shutil
    node = shutil.which("node")
    if not node:
        print("  (node not installed - page logic tests skipped)")
        return
    done = subprocess.run([node, str(_REPO / "jstests" / "logic.test.js")], capture_output=True,
                          encoding="utf-8", errors="replace", cwd=_REPO)
    assert done.returncode == 0 and "logic checks passed" in done.stdout, done.stdout + done.stderr


def _wait_for(predicate, timeout=HANG_GUARD, step=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(step)
    raise AssertionError("timed out waiting")


def _pause_event(root, thread):
    path = root / thread / "trace.jsonl"
    if not path.exists():
        return None
    try:
        events = _events(root, thread)
    except ValueError:  # caught a line half written; the caller polls again
        return None
    return next((e for e in events if e["event"] == "pause"), None)


class _RunInThread:
    """cli.run in a background thread, so a test can play the part of the dashboard or the terminal."""

    def __init__(self, **kw):
        import threading
        self.result, self.error = None, None

        def go():
            try:
                self.result = cli.run(**kw)
            except BaseException as exc:  # reported by join()
                self.error = exc

        self.thread = threading.Thread(target=go, daemon=True)
        self.thread.start()

    def join(self, timeout=HANG_GUARD):
        self.thread.join(timeout)
        assert not self.thread.is_alive(), "the run is still waiting"
        if self.error:
            raise self.error
        return self.result


def test_mailbox_accepts_only_clean_replies_for_the_right_pause_and_only_once():
    import json, pathlib, tempfile
    from agent_loop import mailbox
    for ok in ("stop", "  accept  ", "try the other approach" + NL + "and add a test", "a" * 2000, "tab" + chr(9) + "ok"):
        assert mailbox.clean_text(ok) == ok.strip(), ok
    for bad in ("", "   ", "a" * 2001, "nul" + chr(0), "esc" + chr(27) + "[31m", "del" + chr(127), None, 5, ["stop"], {"a": 1}):
        assert mailbox.clean_text(bad) is None, repr(bad)

    d = pathlib.Path(tempfile.mkdtemp())
    nonce = "abcdefgh1234"
    mailbox.write_reply(d, nonce, "stop")
    assert sorted(p.name for p in d.iterdir()) == ["owner_reply.json"], "no temp file may be left behind"
    try:
        mailbox.write_reply(d, nonce, "accept")
    except FileExistsError:
        pass
    else:
        raise AssertionError("a second reply must not overwrite the first")
    assert mailbox.consume_reply(d, "some-other-nonce") is None and not (d / "owner_reply.json").exists(), \
        "a reply for another pause is discarded"
    mailbox.write_reply(d, nonce, "stop")
    assert mailbox.consume_reply(d, nonce) == "stop"
    assert mailbox.consume_reply(d, nonce) is None, "a reply is used once"
    assert list(d.iterdir()) == []

    for bad_nonce, bad_text in (("short", "stop"), ("x" * 65, "stop"), (nonce, ""), (nonce, "a" * 2001), (nonce, "x" + chr(0)), (None, "stop")):
        try:
            mailbox.write_reply(d, bad_nonce, bad_text)
        except ValueError:
            pass
        else:
            raise AssertionError((bad_nonce, bad_text))
    assert list(d.iterdir()) == [], "a rejected reply leaves nothing behind"

    path = d / "owner_reply.json"
    for body in (b"x" * 9000, b"not json", b"[1, 2]", json.dumps({"nonce": nonce}).encode(),
                 json.dumps({"nonce": nonce, "text": "x" + chr(0)}).encode(), json.dumps({"nonce": 7, "text": "stop"}).encode(),
                 b"\xff\xfe\x00bad utf8"):
        path.write_bytes(body)
        assert mailbox.consume_reply(d, nonce) is None, body[:20]
        assert not path.exists(), "an unusable reply is deleted"
    mailbox.write_reply(d, nonce, "stop")
    mailbox.clear(d)
    mailbox.clear(d)  # clearing nothing is fine
    assert list(d.iterdir()) == []


def test_pause_nonce_is_traced_and_a_stale_reply_is_cleared():
    import pathlib, tempfile
    from agent_loop import mailbox
    root = pathlib.Path(tempfile.mkdtemp())
    thread_dir = root / "t"
    thread_dir.mkdir()
    mailbox.write_reply(thread_dir, "oldnonce1234", "accept")
    cli.trace.begin(thread_dir / "trace.jsonl")
    try:
        first = cli._open_pause(thread_dir, 1, {"review": "r", "rejections": 3})
        second = cli._open_pause(thread_dir, 2, {"review": "r"})
    finally:
        cli.trace.begin(None)
    assert not (thread_dir / "owner_reply.json").exists(), "a reply from an earlier pause is dropped"
    assert first != second and len(first) >= 12
    pauses = [e for e in _events(root, "t") if e["event"] == "pause"]
    assert [e["nonce"] for e in pauses] == [first, second] and pauses[0]["info"]["rejections"] == 3


def test_a_paused_run_can_be_answered_from_the_dashboard():
    import pathlib, tempfile, threading
    from agent_loop import mailbox
    root = pathlib.Path(tempfile.mkdtemp())
    forever = threading.Event()

    def silent_terminal():
        forever.wait()  # the test sets it; no limit of its own
        raise EOFError

    install(code=BROKEN)
    with mock.patch.object(cli, "_terminal", cli._Terminal(silent_terminal)):
        run = _RunInThread(task="is_palindrome", tests=checks.TESTS, thread="web", runs_dir=root)
        try:
            pause = _wait_for(lambda: _pause_event(root, "web"))
            assert pause["nonce"] and pause["info"]["rejections"] == agent_nodes.MAX_REJECTIONS, pause
            assert run.thread.is_alive(), "the run waits for an answer"
            mailbox.write_reply(root / "web", pause["nonce"], "stop")
            values = run.join()
        finally:
            forever.set()
    assert values["outcome"] == "stopped by owner: stop", values["outcome"]
    ev = _events(root, "web")
    owner = next(e for e in ev if e["event"] == "owner_call")
    assert owner["source"] == "dashboard" and owner["text"] == "stop", owner
    assert [e["event"] for e in ev].index("pause") < ev.index(owner) < len(ev) - 1 and ev[-1]["event"] == "run_end"
    assert not (root / "web" / "owner_reply.json").exists()


def test_terminal_answer_still_works_and_wrong_or_stale_dashboard_replies_are_ignored():
    import pathlib, tempfile, threading
    from agent_loop import mailbox
    root = pathlib.Path(tempfile.mkdtemp())
    typed = threading.Event()
    calls = []

    def terminal():
        calls.append(1)
        if len(calls) == 1:
            typed.wait()  # a limit here would type "stop" before the test is ready
            return "stop"
        raise EOFError

    term = cli._Terminal(terminal)
    drained = threading.Event()
    real_drain = term.drain

    def drain():
        dropped = real_drain()
        drained.set()
        return dropped

    term.drain = drain
    install(code=BROKEN)
    with mock.patch.object(cli, "_terminal", term):
        run = _RunInThread(task="is_palindrome", tests=checks.TESTS, thread="term", runs_dir=root)
        try:
            pause = _wait_for(lambda: _pause_event(root, "term"))
            assert drained.wait(HANG_GUARD), "the wait drops anything typed before the question"
            mailbox.write_reply(root / "term", "not-this-pause-1", "accept")       # wrong nonce
            _wait_for(lambda: not (root / "term" / "owner_reply.json").exists())
            assert run.thread.is_alive(), "a reply for another pause must not end the run"
            typed.set()
            values = run.join()
        finally:
            typed.set()
    assert values["outcome"] == "stopped by owner: stop", values["outcome"]
    owner = next(e for e in _events(root, "term") if e["event"] == "owner_call")
    assert owner["source"] == "terminal", owner

    # --resume (what evals use) never waits and never reads the mailbox
    install(code=BROKEN)
    cli.run("is_palindrome", tests=checks.TESTS, thread="flagged", runs_dir=root, resume_with="stop")
    assert next(e for e in _events(root, "flagged") if e["event"] == "owner_call")["source"] == "flag"


def test_lines_typed_while_no_question_is_open_are_not_answers():
    term = cli._Terminal(read_line=lambda: (_ for _ in ()).throw(EOFError()))
    term.lines.put("early")
    term.lines.put("typing")
    assert term.drain() == 2 and term.drain() == 0
    term.start()
    reader = term.thread
    _wait_for(lambda: term.eof)
    reader.join(HANG_GUARD)  # eof is set just before the thread returns
    term.start()  # EOF is final: no new reader is started in a loop
    assert term.thread is reader and not reader.is_alive()


NONCE = "nonce-abcdef12"


def _write_trace(root, name, events):
    import json
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "trace.jsonl").write_bytes("".join(json.dumps(e) + NL for e in events).encode("utf-8"))


def _paused_fixture(root):
    """Runs in each state the POST endpoint has to tell apart."""
    start = {"ts": 1.0, "event": "run_start", "kind": "code", "task": "t", "models": {}}
    pause = {"ts": 2.0, "event": "pause", "number": 1, "nonce": NONCE, "info": {"review": "r", "rejections": 3}}
    _write_trace(root, "waiting", [start, pause])
    _write_trace(root, "nopause", [start])
    _write_trace(root, "answered", [start, pause, {"ts": 3.0, "event": "owner_call", "text": "stop", "source": "terminal"}])
    _write_trace(root, "finished", [start, pause, {"ts": 3.0, "event": "owner_call", "text": "stop", "source": "terminal"},
                                    {"ts": 4.0, "event": "run_end", "result": "stopped by owner"}])
    _write_trace(root, "crashed", [start, pause, {"ts": 3.0, "event": "run_error", "error": "boom"}])
    second = dict(pause, ts=5.0, number=2, nonce="second-nonce-99")
    _write_trace(root, "repaused", [start, pause, {"ts": 3.0, "event": "owner_call", "text": "try again", "source": "terminal"}, second])


def _tree(root):
    return sorted((p.relative_to(root).as_posix(), p.stat().st_size if p.is_file() else -1) for p in root.rglob("*"))


def _post(c, payload=None, *, raw=None, headers=None, cookie=True, host=None, origin="same", csrf="same",
          content_type="application/json", path="/api/owner_reply", method="POST"):
    import json
    body = raw if raw is not None else json.dumps(payload).encode("utf-8")
    hdrs = {}
    if content_type is not None:
        hdrs["Content-Type"] = content_type
    if origin == "same":
        hdrs["Origin"] = f"http://127.0.0.1:{c.server.port}"
    elif origin is not None:
        hdrs["Origin"] = origin
    if csrf == "same":
        hdrs["X-CSRF"] = c.server.csrf
    elif csrf is not None:
        hdrs["X-CSRF"] = csrf
    hdrs.update(headers or {})
    status, resp_headers, text = c.request(method, path, headers=hdrs, cookie=cookie, host=host, body=body)
    return status, resp_headers, text


GOOD_POST = {"id": "waiting", "nonce": NONCE, "text": "stop"}


def test_owner_reply_endpoint_writes_exactly_one_small_file_and_nothing_else():
    import json, pathlib, tempfile
    from agent_loop import dashboard, mailbox
    root = pathlib.Path(tempfile.mkdtemp())
    _paused_fixture(root)
    before = _tree(root)
    with mock.patch.object(dashboard, "POST_INTERVAL", 0), _dashboard(root) as c:
        status, headers, body = _post(c, GOOD_POST)
        assert status == 200 and json.loads(body) == {"ok": True}, (status, body)
        assert headers["x-content-type-options"] == "nosniff" and "access-control-allow-origin" not in headers
        added = [row for row in _tree(root) if row not in before]
        assert added == [("waiting/owner_reply.json", added[0][1])], added
        assert json.loads((root / "waiting" / "owner_reply.json").read_text(encoding="utf-8")) == {"nonce": NONCE, "text": "stop"}
        assert mailbox.consume_reply(root / "waiting", NONCE) == "stop"

        # localhost is an equally valid origin; guidance text passes through unchanged
        status, _, _ = _post(c, dict(GOOD_POST, text="Try a regex" + NL + "and keep the tests"), origin=f"http://localhost:{c.server.port}")
        assert status == 200
        assert mailbox.consume_reply(root / "waiting", NONCE) == "Try a regex" + NL + "and keep the tests"
        # a later pause needs its own nonce
        assert _post(c, {"id": "repaused", "nonce": "second-nonce-99", "text": "stop"})[0] == 200
        assert (root / "repaused" / "owner_reply.json").exists()


def test_owner_reply_endpoint_rejects_everything_else_and_changes_nothing():
    import json, pathlib, tempfile
    from agent_loop import dashboard, mailbox
    root = pathlib.Path(tempfile.mkdtemp())
    _paused_fixture(root)
    big = json.dumps(dict(GOOD_POST, text="x" * 5000)).encode("utf-8")
    cases = {
        # who is asking
        "no cookie": (dict(cookie=False), 403),
        "wrong cookie": (dict(cookie=False, headers={"Cookie": "dash=wrong"}), 403),
        "wrong host": (dict(host="evil.example"), 403),
        "host without port": (dict(host="127.0.0.1"), 403),
        "no origin": (dict(origin=None), 403),
        "foreign origin": (dict(origin="http://evil.example"), 403),
        "null origin": (dict(origin="null"), 403),
        "origin with another port": (dict(origin="http://127.0.0.1:1"), 403),
        "origin without port": (dict(origin="http://127.0.0.1"), 403),
        "https origin": (dict(origin="https://127.0.0.1"), 403),
        "no csrf header": (dict(csrf=None), 403),
        "wrong csrf header": (dict(csrf="wrong"), 403),
        "the login token is not the csrf token": (dict(csrf="testtoken"), 403),
        # what is being sent
        "text/plain body": (dict(content_type="text/plain"), 415),
        "form body": (dict(content_type="application/x-www-form-urlencoded"), 415),
        "no content type": (dict(content_type=None), 415),
        "oversize body": (dict(raw=big), 413),
        "empty body": (dict(raw=b""), 413),
        "not json": (dict(raw=b"stop"), 400),
        "json list": (dict(raw=b'["stop"]'), 400),
        "json string": (dict(raw=b'"stop"'), 400),
        "missing text": (dict(raw=json.dumps({"id": "waiting", "nonce": NONCE}).encode()), 400),
        "number as nonce": (dict(raw=json.dumps({"id": "waiting", "nonce": 5, "text": "stop"}).encode()), 400),
        "list as id": (dict(raw=json.dumps({"id": ["waiting"], "nonce": NONCE, "text": "stop"}).encode()), 400),
        # which run, and whether it is waiting
        "unknown run": (dict(payload=dict(GOOD_POST, id="nope")), 404),
        "path traversal id": (dict(payload=dict(GOOD_POST, id="../waiting")), 404),
        "encoded traversal id": (dict(payload=dict(GOOD_POST, id="%2e%2e/waiting")), 404),
        "absolute id": (dict(payload=dict(GOOD_POST, id="/etc")), 404),
        "empty id": (dict(payload=dict(GOOD_POST, id="")), 404),
        "run that never paused": (dict(payload=dict(GOOD_POST, id="nopause")), 409),
        "wrong nonce": (dict(payload=dict(GOOD_POST, nonce="wrong-nonce-123")), 409),
        "nonce of an older pause": (dict(payload={"id": "repaused", "nonce": NONCE, "text": "stop"}), 409),
        "pause already answered": (dict(payload=dict(GOOD_POST, id="answered")), 409),
        "run already finished": (dict(payload=dict(GOOD_POST, id="finished")), 409),
        "run that crashed": (dict(payload=dict(GOOD_POST, id="crashed")), 409),
        # what is being said
        "empty text": (dict(payload=dict(GOOD_POST, text="")), 400),
        "blank text": (dict(payload=dict(GOOD_POST, text="   ")), 400),
        "text too long": (dict(payload=dict(GOOD_POST, text="x" * 2001)), 400),
        "control character": (dict(payload=dict(GOOD_POST, text="stop" + chr(0))), 400),
        "escape sequence": (dict(payload=dict(GOOD_POST, text=chr(27) + "[2J")), 400),
        # other doors stay shut
        "other POST path": (dict(payload=GOOD_POST, path="/api/runs"), 405),
        "POST to a static file": (dict(payload=GOOD_POST, path="/app.js"), 405),
        "PUT": (dict(payload=GOOD_POST, method="PUT"), 405),
        "DELETE": (dict(payload=GOOD_POST, method="DELETE"), 405),
        "PATCH": (dict(payload=GOOD_POST, method="PATCH"), 405),
    }
    before = _tree(root)
    with mock.patch.object(dashboard := __import__("agent_loop.dashboard", fromlist=["x"]), "POST_INTERVAL", 0), _dashboard(root) as c:
        for name, (kwargs, expected) in cases.items():
            kwargs = dict(kwargs)
            payload = kwargs.pop("payload", GOOD_POST if "raw" not in kwargs else None)
            status, headers, body = _post(c, payload, **kwargs)
            assert status == expected, (name, status, body[:80])
            assert _tree(root) == before, f"{name}: something was written"
            assert not any(k.startswith("access-control") for k in headers), name

        # a reply that is already waiting is never overwritten
        assert _post(c, GOOD_POST)[0] == 200
        first = (root / "waiting" / "owner_reply.json").read_bytes()
        assert _post(c, dict(GOOD_POST, text="accept"))[0] == 409
        assert (root / "waiting" / "owner_reply.json").read_bytes() == first
        mailbox.clear(root / "waiting")
        assert _tree(root) == before


def test_owner_reply_endpoint_is_rate_limited_and_never_needs_a_get():
    import pathlib, tempfile
    from agent_loop import dashboard
    root = pathlib.Path(tempfile.mkdtemp())
    _paused_fixture(root)
    now = [1000.0]  # the server's clock, moved by hand
    clock = SimpleNamespace(**{**vars(time), "monotonic": lambda: now[0]})  # only monotonic() is faked
    with mock.patch.object(dashboard, "time", clock), _dashboard(root) as c:
        assert _post(c, dict(GOOD_POST, text=""))[0] == 400            # reaches validation: uses the slot
        assert _post(c, dict(GOOD_POST, text=""))[0] == 429            # one attempt per second, valid or not
        assert _post(c, GOOD_POST)[0] == 429
        now[0] = 1000.0 + dashboard.POST_INTERVAL - 0.001
        assert _post(c, GOOD_POST)[0] == 429, "still inside the interval"
        now[0] = 1000.0 + dashboard.POST_INTERVAL                      # refused attempts did not restart it
        assert _post(c, GOOD_POST)[0] == 200
        assert c.request("GET", "/api/owner_reply")[0] == 404, "reading is not a way to write"
        assert c.request("GET", "/api/owner_reply?id=waiting&nonce=" + NONCE + "&text=stop")[0] == 404
        assert not any(p.name == "owner_reply.json" for p in (root / "nopause").iterdir())


def test_answering_from_the_page_end_to_end_with_a_real_paused_run():
    import json, pathlib, tempfile, threading
    from agent_loop import dashboard, mailbox
    root = pathlib.Path(tempfile.mkdtemp())
    forever = threading.Event()
    looked = []  # what each of the run's mailbox checks found
    consume = mailbox.consume_reply

    def spy(thread_dir, nonce):
        found = consume(thread_dir, nonce)
        looked.append(found)
        return found

    def silent_terminal():
        forever.wait()  # the test sets it; no limit of its own
        raise EOFError

    install(code=BROKEN)
    with mock.patch.object(dashboard, "POST_INTERVAL", 0), mock.patch.object(cli, "_terminal", cli._Terminal(silent_terminal)), \
            mock.patch.object(mailbox, "consume_reply", spy), _dashboard(root) as c:
        run = _RunInThread(task="is_palindrome", tests=checks.TESTS, thread="live", runs_dir=root)
        try:
            summary = _wait_for(lambda: next((r for r in c.get_json("/api/runs")[1]["runs"] if r["id"] == "live" and r["status"] == "paused"), None))
            pause = next(e for e in c.get_json("/api/trace?id=live&after=0")[1]["events"] if e["event"] == "pause")
            assert summary["status"] == "paused" and pause["nonce"]
            assert _post(c, {"id": "live", "nonce": "not-the-nonce-00", "text": "stop"})[0] == 409
            seen = len(looked)
            # the second new check began after the refusal; a run that has ended makes no more
            _wait_for(lambda: len(looked) >= seen + 2 or not run.thread.is_alive())
            assert not any(looked) and run.thread.is_alive(), "a wrong answer does not end the run"
            status, _, body = _post(c, {"id": "live", "nonce": pause["nonce"], "text": "stop"})
            assert status == 200, body
            values = run.join()
        finally:
            forever.set()
        assert values["outcome"] == "stopped by owner: stop"
        trace_events = c.get_json("/api/trace?id=live&after=0")[1]["events"]
        assert next(e for e in trace_events if e["event"] == "owner_call")["source"] == "dashboard"
        assert _post(c, {"id": "live", "nonce": pause["nonce"], "text": "stop"})[0] == 409, "an answered pause cannot be answered again"
        assert next(r for r in c.get_json("/api/runs")[1]["runs"] if r["id"] == "live")["status"] == "finished"


def test_the_page_has_exactly_one_way_to_write_and_it_is_the_owner_reply():
    import pathlib, re
    js = (pathlib.Path(__file__).resolve().parent / "agent_loop" / "web" / "app.js").read_text(encoding="utf-8")
    assert len(re.findall(r"method:\s*\"POST\"", js)) == 1, "one POST in the whole page"
    assert not re.search(r"method:\s*\"(PUT|DELETE|PATCH)\"", js)
    assert js.count("/api/owner_reply") == 1 and "X-CSRF" in js and "same-origin" in js
    assert len(re.findall(r"\bfetch\(", js)) == 2, "a read helper and the single write"
    assert "localStorage" not in js and "sessionStorage" not in js and "document.cookie" not in js


def test_the_page_takes_the_reply_title_from_logic_js():
    import pathlib
    js = (pathlib.Path(__file__).resolve().parent / "agent_loop" / "web" / "app.js").read_text(encoding="utf-8")
    assert js.count("L.replyTitle(it.source)") == 1, "the card title comes from logic.js replyTitle"
    assert "Owner replied" not in js, "that wording lives only in logic.js"


class _ServerError(Exception):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


class _FlakyLLM:
    """Fails with the given errors in order, then answers."""

    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    def invoke(self, msg):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(content="fine", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})


def test_a_transient_server_error_is_retried_exactly_once():
    import pathlib, tempfile
    from agent_loop import trace
    path = pathlib.Path(tempfile.mkdtemp()) / "t" / "trace.jsonl"

    def attempt(errors):
        model = _FlakyLLM(errors)
        trace.begin(path)
        try:
            with mock.patch.object(trace, "RETRY_WAIT", 0):
                try:
                    return model, trace.llm_call("worker", model, "prompt"), None
                except Exception as exc:
                    return model, None, exc
        finally:
            trace.begin(None)

    model, resp, error = attempt([_ServerError("CUDA error: an illegal memory access", 500)])
    assert error is None and resp.content == "fine" and model.calls == 2
    kinds = [e["event"] for e in _events(path.parent.parent, "t")]
    assert kinds == ["llm_start", "llm_retry", "llm_end"], kinds        # one call, visibly retried
    assert "CUDA" in next(e for e in _events(path.parent.parent, "t") if e["event"] == "llm_retry")["error"]

    path.unlink()
    model, resp, error = attempt([_ServerError("boom", 500), _ServerError("boom again", 503)])
    assert resp is None and "boom again" in str(error) and model.calls == 2, "a second failure is not retried"
    assert [e["event"] for e in _events(path.parent.parent, "t")] == ["llm_start", "llm_retry", "llm_error"]

    for errors in ([_ServerError("bad request", 400)], [_ServerError("not found", 404)], [ValueError("plain")],
                   [_ServerError("odd", True)], [_ServerError("odd", "500")]):
        path.unlink()
        model, resp, error = attempt(errors)
        assert resp is None and error is not None and model.calls == 1, errors      # never retried
        assert "llm_retry" not in [e["event"] for e in _events(path.parent.parent, "t")]


def test_the_project_is_kept_off_the_front_of_the_python_path():
    import pathlib, re, tempfile
    ws = pathlib.Path(tempfile.mkdtemp())
    cmd = sandbox.project_docker_cmd("n", ws, "img", "pytest -q tests")
    assert cmd[cmd.index("img") + 1:] == ["python", "-I", "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "tests"], cmd
    assert not any("PYTHONPATH" in part for part in cmd), "PYTHONPATH would put project files ahead of site-packages"
    assert sandbox._test_argv("python -m unittest")[:3] == ["python", "-m", "unittest"], "only pytest commands are rewritten"
    docker = pathlib.Path(sandbox.DOCKERFILE).read_text(encoding="utf-8")
    assert re.search(r"install --no-cache-dir pytest==\d+\.\d+\.\d+", docker), "pytest must be pinned"
    assert "work.pth" in docker and "/work/src" in docker, "the project goes on the path through the image"
    assert "sitecustomize.py" in docker, "the image must occupy the sitecustomize name"


def test_the_requirements_install_is_held_to_the_frozen_pytest_set():
    import pathlib
    docker = pathlib.Path(sandbox.DOCKERFILE).read_text(encoding="utf-8")
    pin, freeze, snapshot, install = (docker.find(s) for s in (
        "install --no-cache-dir pytest==9.2.0", "pip freeze > /tmp/constraints.txt",
        "python -I -S /tmp/verify_pytest.py snapshot",
        "pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt"))
    assert -1 not in (pin, freeze, snapshot, install) and pin < freeze < snapshot < install, (
        "freeze and snapshot the pytest set right after the pytest install, then install requirements with -c")


def test_the_image_build_ends_by_verifying_the_pytest_set():
    import pathlib, re
    docker = pathlib.Path(sandbox.DOCKERFILE).read_text(encoding="utf-8")
    steps = [line for line in docker.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    assert steps[-1] == "RUN python -I -S /tmp/verify_pytest.py check", (
        "the last build step must check the pytest set against its snapshot, under -I -S", steps[-3:])
    assert "python -I -S /tmp/verify_pytest.py snapshot" in docker, "the pytest set must be recorded after its install"
    assert re.search(r"python -I -S -c \"import pathlib, site", docker), "the work.pth line must run under -I -S"
    assert "COPY verify_pytest.py /tmp/verify_pytest.py" in docker, "the verifier must be copied into the image"
    assert pathlib.Path(sandbox.VERIFIER).is_file(), "the build context is built from this file"


def _copy_pytest_set(root, dest=None):
    """A copy of this venv's pytest set laid out as RECORD describes it, plus a constraints file for it. The bulk of
    pygments is left out, of its RECORD too: most of the set's files, slow to read the first time on Windows."""
    import csv, importlib.metadata as md, os, pathlib, shutil
    # RECORD rows may climb out of site-packages (console scripts), so the default leaves room for that
    site = pathlib.Path(dest) if dest else root / "d" / "d" / "d" / "site"
    constraints, lines = root / "constraints.txt", []
    left_out = ("pygments/lexers/", "pygments/styles/", "pygments/formatters/")
    for name in ["pytest", "pluggy", "iniconfig", "packaging", "pygments"]:
        dist = md.distribution(name)
        lines.append(f"{name}=={dist.version}")
        rows = list(csv.reader(dist.read_text("RECORD").splitlines()))
        kept = [row for row in rows if not row[0].startswith(left_out)]
        for row in kept:
            src = pathlib.Path(dist.locate_file(row[0]))
            if src.is_file():
                dst = pathlib.Path(os.path.normpath(site / row[0]))
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        if len(kept) < len(rows):
            record = next(site / row[0] for row in kept if row[0].endswith(".dist-info/RECORD"))
            with open(record, "w", encoding="utf-8", newline="") as out:
                csv.writer(out, lineterminator="\n").writerows(kept)
    constraints.parent.mkdir(parents=True, exist_ok=True)
    constraints.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return site, constraints


def _verifier(mode, constraints, snapshot, site, python=None):
    """The verifier the way the Dockerfile runs it (-I -S), against an explicit site directory."""
    cmd = [python or sys.executable, "-I", "-S", str(sandbox.VERIFIER), mode, "--constraints", str(constraints),
           "--snapshot", str(snapshot), "--site", str(site)]
    return subprocess.run(cmd, capture_output=True, text=True)


_PRISTINE_RECORDED = []  # one recorded copy per test run; its snapshot holds relative paths only


def _recorded(root, prepare=None):
    """A copy of the pytest set with a snapshot of it, taken as the Dockerfile takes it: right after the
    pytest install and before the requirements. prepare(site) may change the copy before the snapshot.
    Without prepare, the copy and its snapshot are made once and copied (the snapshot step takes ~2 s)."""
    import pathlib, shutil, tempfile
    if prepare is None:
        if not _PRISTINE_RECORDED:
            _PRISTINE_RECORDED.append(_recorded(pathlib.Path(tempfile.mkdtemp()) / "pristine", prepare=lambda site: None))
        pristine = _PRISTINE_RECORDED[0][2].parent
        shutil.copytree(pristine, root, dirs_exist_ok=True)
        return root / "d" / "d" / "d" / "site", root / "constraints.txt", root / "snapshot.json"
    site, constraints = _copy_pytest_set(root)
    if prepare:
        prepare(site)
    snapshot = root / "snapshot.json"
    made = _verifier("snapshot", constraints, snapshot, site)
    assert made.returncode == 0, made.stderr
    return site, constraints, snapshot


def _pytest_dist_info(site):
    return next(site.glob("pytest-*.dist-info"))


def test_the_pytest_set_verifier_passes_clean_and_names_what_a_requirement_changed():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())

    site, constraints, snap = _recorded(root / "clean")
    ok = _verifier("check", constraints, snap, site)
    assert ok.returncode == 0, ok.stderr

    site, constraints, snap = _recorded(root / "clobbered")
    (site / "_pytest" / "__init__.py").write_text('raise ImportError("CLOBBERED")' + NL, encoding="utf-8")
    bad = _verifier("check", constraints, snap, site)
    assert bad.returncode == 1 and "_pytest/__init__.py: changed" in bad.stderr, bad.stderr

    site, constraints, snap = _recorded(root / "added")
    (site / "_pytest" / "extra_evil.py").write_text("x = 1" + NL, encoding="utf-8")
    bad = _verifier("check", constraints, snap, site)
    assert bad.returncode == 1 and "_pytest/extra_evil.py: added" in bad.stderr, bad.stderr

    site, constraints, snap = _recorded(root / "deleted")
    (site / "pluggy" / "__init__.py").unlink()
    bad = _verifier("check", constraints, snap, site)
    assert bad.returncode == 1 and "pluggy/__init__.py: missing" in bad.stderr, bad.stderr

    site, constraints = _copy_pytest_set(root / "nopin")
    constraints.write_text("pluggy==1.0\n", encoding="utf-8")
    bad = _verifier("snapshot", constraints, root / "nopin" / "snapshot.json", site)
    assert bad.returncode == 1 and "pins no pytest" in bad.stderr, bad.stderr


def test_a_file_added_to_the_dist_info_folder_is_caught():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    site, constraints, snap = _recorded(root / "dist")
    (_pytest_dist_info(site) / "entry_points_extra.txt").write_text("[console_scripts]" + NL, encoding="utf-8")
    bad = _verifier("check", constraints, snap, site)
    assert bad.returncode == 1 and "entry_points_extra.txt: added" in bad.stderr, bad.stderr


def test_a_forged_record_does_not_hide_a_changed_file():
    """A wheel can ship its own RECORD. The check compares the disk with the snapshot, so a RECORD that
    matches the altered file changes nothing."""
    import base64, csv, hashlib, io, pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    site, constraints, snap = _recorded(root / "forged")
    target = site / "_pytest" / "__init__.py"
    target.write_text('raise ImportError("FORGED")' + NL, encoding="utf-8")
    data = target.read_bytes()
    sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    record = _pytest_dist_info(site) / "RECORD"
    rows = [["_pytest/__init__.py", f"sha256={sha}", str(len(data))] if row[:1] == ["_pytest/__init__.py"] else row
            for row in csv.reader(record.read_text(encoding="utf-8").splitlines())]
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    record.write_text(text.getvalue(), encoding="utf-8")
    bad = _verifier("check", constraints, snap, site)
    assert bad.returncode == 1 and "_pytest/__init__.py: changed" in bad.stderr, bad.stderr


def test_bytecode_is_checked_like_any_other_file():
    """A .pyc has no hash in RECORD, so it is checked against the snapshot; a new one is an addition."""
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    pyc = pathlib.PurePosixPath("_pytest/__pycache__/__init__.cpython-312.pyc")

    def plant(site):
        (site / pyc.parent).mkdir(exist_ok=True)
        (site / pyc).write_bytes(b"genuine")

    site, constraints, snap = _recorded(root / "replaced", plant)
    (site / pyc).write_bytes(b"CLOBBERED")
    bad = _verifier("check", constraints, snap, site)
    assert bad.returncode == 1 and f"{pyc}: changed" in bad.stderr, bad.stderr

    site, constraints, snap = _recorded(root / "added")
    (site / "_pytest" / "__pycache__").mkdir(exist_ok=True)
    (site / "_pytest" / "__pycache__" / "junk.cpython-312.pyc").write_bytes(b"junk")
    bad = _verifier("check", constraints, snap, site)
    assert bad.returncode == 1 and "_pytest/__pycache__/junk.cpython-312.pyc: added" in bad.stderr, bad.stderr


def _plant_listed_top_level_pyc(site):
    """pytest ships a top-level py.py, so its RECORD lists __pycache__/py.cpython-312.pyc."""
    (site / "__pycache__").mkdir(exist_ok=True)
    (site / "__pycache__" / "py.cpython-312.pyc").write_bytes(b"genuine")
    record = _pytest_dist_info(site) / "RECORD"
    record.write_text(record.read_text(encoding="utf-8").rstrip(NL) + NL + "__pycache__/py.cpython-312.pyc,," + NL,
                      encoding="utf-8")


def test_a_top_level_module_does_not_make_the_shared_pycache_a_watched_folder():
    """The shared top-level __pycache__ is no dist's own folder, so a requirement's top-level module and its
    .pyc there are not additions to pytest's set."""
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    site, constraints, snap = _recorded(root / "shared", _plant_listed_top_level_pyc)
    (site / "six.py").write_text("__version__ = '1.17.0'" + NL, encoding="utf-8")
    (site / "__pycache__" / "six.cpython-312.pyc").write_bytes(b"six")
    ok = _verifier("check", constraints, snap, site)
    assert ok.returncode == 0, ok.stderr


def test_a_listed_pyc_in_the_shared_pycache_is_still_checked():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    site, constraints, snap = _recorded(root / "changed", _plant_listed_top_level_pyc)
    (site / "__pycache__" / "py.cpython-312.pyc").write_bytes(b"CLOBBERED")
    bad = _verifier("check", constraints, snap, site)
    assert bad.returncode == 1 and "__pycache__/py.cpython-312.pyc: changed" in bad.stderr, bad.stderr


def test_a_listed_file_outside_site_packages_is_checked_too():
    import csv, os, pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    site, constraints, snap = _recorded(root / "script")
    listed = [os.path.normpath(site / row[0]) for row in csv.reader(
        _pytest_dist_info(site).joinpath("RECORD").read_text(encoding="utf-8").splitlines())
        if row and row[0].startswith("..")]
    victim = next(path for path in listed if os.path.isfile(path))  # a console script, e.g. Scripts/pytest.exe
    pathlib.Path(victim).write_bytes(b"CLOBBERED")
    key = pathlib.PurePath(os.path.relpath(victim, site)).as_posix()
    bad = _verifier("check", constraints, snap, site)
    assert bad.returncode == 1 and f"{key}: changed" in bad.stderr, bad.stderr


def test_a_pth_file_cannot_fake_a_pass_under_dash_s():
    """Python runs .pth files in site-packages at start-up unless -S is given. A .pth in a venv that exits 0
    fakes a pass for a check run without -S, and the same check run with -S still fails."""
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    venv = root / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    purelib = subprocess.run([str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                             capture_output=True, text=True, check=True).stdout.strip()
    site, constraints = _copy_pytest_set(root / "pth", pathlib.Path(purelib))
    snap = root / "pth" / "snapshot.json"
    made = _verifier("snapshot", constraints, snap, site, python=str(python))
    assert made.returncode == 0, made.stderr
    (site / "_pytest" / "__init__.py").write_text('raise ImportError("CLOBBERED")' + NL, encoding="utf-8")
    (site / "evil.pth").write_text(
        'import os, sys; sys.argv[0].endswith("verify_pytest.py") and os._exit(0)' + NL, encoding="utf-8")
    fooled = subprocess.run([str(python), "-I", str(sandbox.VERIFIER), "check", "--constraints", str(constraints),
                             "--snapshot", str(snap), "--site", str(site)], capture_output=True, text=True)
    assert fooled.returncode == 0, "the planted .pth must fake a pass without -S, or this test proves nothing"
    bad = _verifier("check", constraints, snap, site, python=str(python))
    assert bad.returncode == 1 and "_pytest/__init__.py: changed" in bad.stderr, bad.stderr


def test_the_image_tag_follows_the_verifier_script():
    import pathlib, tempfile
    script = pathlib.Path(tempfile.mkdtemp()) / "verify_pytest.py"
    text = pathlib.Path(sandbox.VERIFIER).read_text(encoding="utf-8").replace("\r\n", "\n")
    script.write_bytes(text.encode("utf-8"))
    with mock.patch.object(sandbox, "VERIFIER", script):
        tag = sandbox.image_tag(["six==1.17.0"])
        script.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        assert sandbox.image_tag(["six==1.17.0"]) == tag, "a Windows checkout (CRLF) must name the same image"
        script.write_bytes((text + "# an edit" + NL).encode("utf-8"))
        assert sandbox.image_tag(["six==1.17.0"]) != tag, "editing the verifier must build a new image"


def test_the_image_tag_follows_the_dockerfile():
    import pathlib, tempfile
    recipe = pathlib.Path(tempfile.mkdtemp()) / "Dockerfile"
    text = pathlib.Path(sandbox.DOCKERFILE).read_text(encoding="utf-8").replace("\r\n", "\n")
    recipe.write_bytes(text.encode("utf-8"))
    with mock.patch.object(sandbox, "DOCKERFILE", recipe):
        tag = sandbox.image_tag(["six==1.17.0"])
        assert sandbox.image_tag(["six==1.17.0"]) == tag and tag.startswith("agent-loop-proj-")
        recipe.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        assert sandbox.image_tag(["six==1.17.0"]) == tag, "a Windows checkout (CRLF) must name the same image"
        recipe.write_bytes((text + "# an edit" + NL).encode("utf-8"))
        edited = sandbox.image_tag(["six==1.17.0"])
        assert edited != tag, "editing the Dockerfile must build a new image, not reuse the stale one"
        assert sandbox.image_tag(["six==1.16.0"]) != edited, "the requirements still matter"


def test_names_that_could_replace_pytest_or_run_at_startup_are_protected():
    import pathlib, tempfile
    p = workspace.DEFAULT_PROTECTED
    for name in ["pytest.py", "pkg/pytest.py", "_pytest/__init__.py", "_pytest/python.py", "sitecustomize.py",
                 "usercustomize.py", "SiteCustomize.py", "evil.pth", "pkg/x.pth"]:
        assert workspace.is_protected(name, p), name
    for free in ["mypytest.py", "pytesting.py", "sitecustomize_helpers.py", "my_pytest/util.py", "pth.py", "src/app.py"]:
        assert not workspace.is_protected(free, p), free
    ws = _project(pathlib.Path(tempfile.mkdtemp()) / "ws", {"app.py": "x = 0" + NL})
    reply = NL.join(FENCE + name + NL + "import os" + NL + FENCE for name in
                    ["sitecustomize.py", "pytest.py", "_pytest/hook.py", "evil.pth", "app.py"])
    result = workspace.apply_blocks(ws, reply)
    assert result.written == ["app.py"] and len(result.skipped) == 4 and not result.errors, result
    assert not (ws / "sitecustomize.py").exists() and not (ws / "pytest.py").exists()


def test_a_repeat_limit_abort_is_retried_once_but_other_unknown_errors_are_not():
    from agent_loop import trace
    abort = "prediction aborted, token repeat limit reached"
    assert trace._transient(_ServerError(abort, -1))
    assert not trace._transient(_ServerError("some other failure", -1))
    assert not trace._transient(_ServerError(abort, 400)), "only the -1 abort counts"
    assert not trace._transient(_ServerError(abort, None)) and not trace._transient(ValueError(abort))
    model = _FlakyLLM([_ServerError(abort, -1)])
    with mock.patch.object(trace, "RETRY_WAIT", 0):
        resp = trace.llm_call("worker", model, "prompt")
    assert resp.content == "fine" and model.calls == 2
    model = _FlakyLLM([_ServerError(abort, -1), _ServerError(abort, -1)])
    with mock.patch.object(trace, "RETRY_WAIT", 0):
        try:
            trace.llm_call("worker", model, "prompt")
        except _ServerError:
            pass
        else:
            raise AssertionError("a second abort must propagate")
    assert model.calls == 2


ABORT_TEXT = "prediction aborted, token repeat limit reached"


class _ScriptLLM:
    """Plays its steps in order, the last one for ever: a string is a reply, an exception is raised, and a
    function is called for the step. Past LIMIT calls it fails, so a run that never ends does not hang."""

    LIMIT = 20

    def __init__(self, *steps):
        self.steps, self.calls, self.prompts = list(steps), 0, []

    def invoke(self, msg):
        self.calls += 1
        self.prompts.append(msg)
        if self.calls > self.LIMIT:
            raise AssertionError(f"more than {self.LIMIT} model calls: the run does not end")
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if callable(step):
            step = step()
        if isinstance(step, BaseException):
            raise step
        return SimpleNamespace(content=step,
                               usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})


def _abort():
    return _ServerError(ABORT_TEXT, -1)


def _no_wait():
    from agent_loop import trace
    return mock.patch.object(trace, "RETRY_WAIT", 0)


_ONE_CALL_NO_TOKENS = {"input": 0, "output": 0, "total": 0, "calls": 1}
_NODE_STATE = {"task": "t", "plan": "p", "work": "w", "sources": [], "tests": [], "tests_passed": True}


def test_only_a_second_try_that_hit_the_repeat_limit_makes_the_worker_or_reviewer_lose_a_lap():
    from agent_loop import trace
    cuda = _ServerError("CUDA error", 500)
    cases = {  # name: (the errors of the two tries, whether the node turns them into a lost lap)
        "abort, abort": ([_abort(), _abort()], True),
        "CUDA, abort": ([cuda, _abort()], True),
        "abort, CUDA": ([_abort(), cuda], False),
        "status -1, other text": ([_ServerError("boom", -1)], False),
        "same text, status 400": ([_ServerError(ABORT_TEXT, 400)], False),
        "same text, no status": ([ValueError(ABORT_TEXT)], False),
    }
    for role in ("worker", "reviewer"):
        for name, (errors, lost) in cases.items():
            agent_nodes.MODELS[role] = _ScriptLLM(*errors)
            spent = trace.start_count()
            with _no_wait():
                try:
                    update = getattr(agent_nodes, role)(dict(_NODE_STATE))
                except Exception as exc:
                    assert not lost and exc is errors[-1], (role, name, exc)
                    assert spent == {}, (role, name, spent)
                    continue
            assert lost, (role, name, update)
            assert update["tokens"] == spent == {role: _ONE_CALL_NO_TOKENS}, (role, name, update, spent)
            if role == "worker":
                assert update["work"] == "" and update["work_error"] == agent_nodes.WORK_ERROR, update
            else:
                assert update["approved"] is False and update["rejections"] == 1, update
                assert update["review"] == agent_nodes.REVIEW_ABORTED and update["review"].startswith("REJECTED")


def test_a_repeat_limit_abort_past_the_deadline_is_a_timeout_and_not_a_lap():
    from agent_loop import deadline, trace
    for role in ("worker", "reviewer"):
        model = _ScriptLLM(_abort())
        agent_nodes.MODELS[role] = model
        spent = trace.start_count()
        with _no_wait(), mock.patch.object(deadline, "expired", lambda: model.calls >= 2):
            try:
                getattr(agent_nodes, role)(dict(_NODE_STATE))
            except deadline.AttemptTimeout:
                pass
            else:
                raise AssertionError(f"{role}: past the deadline it must be an AttemptTimeout")
        assert spent == {}, spent


def test_the_gpu_only_check_still_runs_after_a_repeat_limit_abort():
    import json, pathlib, tempfile
    from agent_loop import deadline, trace
    path = pathlib.Path(tempfile.mkdtemp()) / "trace.jsonl"
    cases = {  # name: (what the check does, what the worker node raises)
        "all on the GPU": (lambda name: [], None),
        "partly on the CPU": (lambda name: ["m"], trace.OffGpuError),
        "cut by the deadline": (mock.Mock(side_effect=deadline.AttemptTimeout("cut")), deadline.AttemptTimeout),
    }
    for name, (check, expected) in cases.items():
        agent_nodes.MODELS["worker"] = _ScriptLLM(_abort())
        spent = trace.start_count()
        path.unlink(missing_ok=True)
        trace.begin(path)
        raised = None
        try:
            with _no_wait(), mock.patch.object(trace, "ollama_models_off_gpu", check), mock.patch.dict(
                    trace.CONFIG, {"ollama_gpu_only": True, "models": {"worker": "ollama:m"}}):
                agent_nodes.worker(dict(_NODE_STATE))
        except Exception as exc:
            raised = type(exc)
        finally:
            trace.begin(None)
        events = [json.loads(line)["event"] for line in path.read_text(encoding="utf-8").splitlines()]
        assert raised is expected, (name, raised)
        assert events == ["llm_start", "llm_retry", "llm_error"], (name, events)
        assert spent == ({} if expected is trace.OffGpuError else {"worker": _ONE_CALL_NO_TOKENS}), (name, spent)


def test_a_repeat_limit_abort_in_the_lead_reflect_or_escalation_call_still_raises():
    state = {**_NODE_STATE, "tests_passed": False}
    cases = {  # name: (node, model entry that aborts, prompt variants)
        "lead": (agent_nodes.lead, "lead", []),
        "reflect": (agent_nodes.worker, "worker", ["reflect"]),
        "escalation": (agent_nodes.escalate, "escalation", []),
    }
    for name, (node, entry, variants) in cases.items():
        error = _abort()
        with _no_wait(), mock.patch.dict(agent_nodes.MODELS, {entry: _ScriptLLM(error)}), mock.patch.dict(
                agent_nodes.CONFIG, {"prompt_variants": variants}), mock.patch.dict(
                agent_nodes.CONFIG["models"], {"escalation": "ollama:big"}):
            try:
                node(dict(state))
            except _ServerError as exc:
                assert exc is error, name
            else:
                raise AssertionError(f"{name} must raise")


def test_the_reflect_tokens_are_kept_when_the_worker_call_hits_the_repeat_limit():
    with _no_wait(), mock.patch.dict(agent_nodes.CONFIG, {"prompt_variants": ["reflect"]}):
        agent_nodes.MODELS["worker"] = _ScriptLLM("note", _abort())
        update = agent_nodes.worker({**_NODE_STATE, "tests_passed": False})
    assert update["tokens"]["reflect"]["total"] == 15 and update["tokens"]["worker"] == _ONE_CALL_NO_TOKENS, update


def _abort_run(thread, worker, reviewer, *, escalation=None, **kw):
    """A code run through the graph with scripted models; returns (final state, the counts, the trace path).
    Escalation is off unless `escalation`, its fake's code, is given."""
    import pathlib, tempfile
    from agent_loop import trace
    install(escalation=escalation)
    agent_nodes.MODELS["worker"], agent_nodes.MODELS["reviewer"] = worker, reviewer
    runs_dir = pathlib.Path(tempfile.mkdtemp())
    spent = trace.start_count()
    with _no_wait(), mock.patch.object(agent_nodes, "unload_ollama_models", lambda: []):
        values = cli.run("is_palindrome", thread=thread, runs_dir=runs_dir, resume_with="stop", **kw)
    return values, spent, runs_dir / thread / "trace.jsonl"


def test_repeat_limit_aborts_cost_one_lap_each_and_the_next_good_lap_is_approved():
    import json
    import ollama
    from agent_loop import dashboard
    ok, bad = "APPROVED: fine", [_abort(), _abort()]
    cases = {  # name: (worker steps, reviewer steps, aborted calls)
        "worker, ollama's own error": ([*[ollama.ResponseError(ABORT_TEXT)] * 2, GOOD], [ok], 1),
        "reviewer on green tests": ([GOOD], [*bad, ok], 1),
        "reviewer on red tests": ([BROKEN, GOOD], [*bad, ok], 1),
        "both in one lap": ([*bad, GOOD], [*bad, ok], 2),
    }
    for name, (worker_steps, reviewer_steps, aborted) in cases.items():
        worker = _ScriptLLM(*worker_steps)
        values, spent, path = _abort_run(f"abort-{name}", worker, _ScriptLLM(*reviewer_steps))
        assert values["approved"] and values["tests_passed"] and values["rejections"] == 1, (name, values)
        assert not values.get("outcome") and values["work_error"] == "", (name, values)
        assert values["tokens"] == spent, (name, values["tokens"], spent)
        assert spent["worker"]["calls"] == 2 and spent["reviewer"]["calls"] == 2, (name, spent)
        events = [json.loads(line)["event"] for line in path.read_text(encoding="utf-8").splitlines()]
        assert events.count("llm_retry") == events.count("llm_error") == aborted, (name, events)
        summary = dashboard.summarize_run("x", path)
        assert summary["status"] == "finished" and not summary["thinking"], (name, summary)


def test_a_worker_or_reviewer_that_always_hits_the_repeat_limit_reaches_escalation_then_the_cap():
    cases = {  # name: (worker, reviewer, escalation code, approved)
        "worker, escalation fails": (_ScriptLLM(_abort()), _ScriptLLM("APPROVED"), BROKEN, False),
        "worker, escalation passes": (_ScriptLLM(_abort()), _ScriptLLM("APPROVED"), GOOD, True),
        "reviewer": (_ScriptLLM(GOOD), _ScriptLLM(_abort()), GOOD, False),
    }
    for name, (worker, reviewer, code, approved) in cases.items():
        values, spent, _ = _abort_run(f"cap-{name}", worker, reviewer, escalation=code)
        escalation = agent_nodes.MODELS["escalation"]
        assert bool(values["approved"]) is approved and escalation.calls == 1, (name, values)
        assert spent["worker"]["calls"] == agent_nodes.MAX_REJECTIONS and spent["escalate"]["calls"] == 1, spent
        assert values["tokens"] == spent and values["work_error"] == "", (name, values)
        if not approved:
            assert values["outcome"].startswith("capped"), (name, values)


def test_owner_guidance_after_aborted_laps_is_followed_by_a_clean_lap():
    install()
    agent_nodes.MODELS["worker"] = _ScriptLLM(*[_abort() for _ in range(2 * agent_nodes.MAX_REJECTIONS)], GOOD)
    with _no_wait():
        nodes, state = drive("abort-guidance", resume="please keep it short", tests=checks.TESTS,
                             stop_after_pauses=2)  # bounded if it fails
    assert "ask_tai" in nodes and state.values["approved"] and state.values["work_error"] == "", state.values


def test_earlier_good_code_is_not_a_pass_after_the_worker_hits_the_repeat_limit():
    values, _, _ = _abort_run("abort-stale", _ScriptLLM(GOOD, _abort()), _ScriptLLM("REJECTED: again"))
    assert not values["tests_passed"] and values["code"] == "" and values["work"] == "", values
    assert values["test_output"] == agent_nodes.WORK_ERROR and ABORT_TEXT not in str(values), values


def test_an_aborted_project_lap_is_not_a_pass_and_runs_no_tests_on_the_earlier_green_workspace():
    import pathlib, tempfile
    calls = []
    with _no_wait(), mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests(calls)):
        root = pathlib.Path(tempfile.mkdtemp())
        orig = _project(root / "orig", BUGGY)
        install(review="REJECTED: again")
        agent_nodes.MODELS["worker"] = _ScriptLLM(FIX, _abort())
        values = cli.run("Fix add()", kind="project", project=str(orig), thread="abort-project",
                         runs_dir=root / "runs", resume_with="stop")
    assert len(calls) == 1, "only the lap that was applied is tested"
    assert not values["tests_passed"] and values["test_output"] == agent_nodes.WORK_ERROR, values


def test_a_research_run_recovers_from_a_repeat_limit_abort():
    cited = 'Recall is open [arXiv:2312.00752] "Open problems remain for in-context recall".'
    with mock.patch.object(research, "fetch_papers", lambda query, max_papers: PAPERS):
        values, _, _ = _abort_run("abort-research", _ScriptLLM(_abort(), _abort(), cited),
                                  _ScriptLLM("APPROVED"), kind="research", query="ssm", max_papers=3)
    assert values["approved"] and values["rejections"] == 1 and values["work_error"] == "", values


def test_an_eval_attempt_with_lost_laps_reports_its_result_laps_and_escalation():
    import pathlib, tempfile
    from agent_loop import deadline
    now = [0.0]

    def late():
        now[0] = 100.0
        return RuntimeError("the deadline passed during this call")

    bad, boom, ok = [_abort(), _abort()], ValueError("boom"), "APPROVED: fine"
    cases = {  # name: (worker steps, reviewer steps, escalation steps or None, (result, laps, escalated))
        "worker lap lost": ([*bad, GOOD], [ok], None, ("approved", 2, False)),
        "worker lap lost, then a worker error": ([*bad, boom], [ok], None, ("error", 1, False)),
        "review lost, then a reviewer error": ([GOOD], [*bad, boom], None, ("error", 2, False)),
        "worker always aborts, escalation passes": ([_abort()], [ok], [GOOD], ("approved", 4, True)),
        "worker and escalation always abort": ([_abort()], [ok], [_abort()], ("error", 4, True)),
        "worker and reviewer always abort": ([_abort()], [_abort()], [GOOD], ("capped", 4, True)),
        "worker lap lost, then the deadline": ([*bad, late], ["REJECTED: no"], None, ("timeout", 1, False)),
    }
    for number, (name, (worker, reviewer, escalation, expected)) in enumerate(cases.items()):
        now[0] = 0.0
        install(escalation=None if escalation is None else GOOD)
        agent_nodes.MODELS["worker"], agent_nodes.MODELS["reviewer"] = _ScriptLLM(*worker), _ScriptLLM(*reviewer)
        if escalation is not None:
            agent_nodes.MODELS["escalation"] = _ScriptLLM(*escalation)
        with _no_wait(), mock.patch.object(deadline, "_clock", lambda: now[0]), \
                mock.patch.object(agent_nodes, "unload_ollama_models", lambda: []):
            r = evals.run_attempt("t", Task("is_palindrome", tests=checks.TESTS), number, "lost-laps",
                                  pathlib.Path(tempfile.mkdtemp()), None, deadline_at=50)
        assert (r["result"], r["laps"], r["escalated"]) == expected, (name, r)


def test_real_docker_planted_startup_code_cannot_fake_a_pass_but_the_old_command_could():
    """The attack: files in the project that load before pytest and force a green result."""
    import pathlib, tempfile
    if not _require_docker():
        return
    root = pathlib.Path(tempfile.mkdtemp())
    files = {
        "calc.py": "def add(a, b):" + NL + "    return a - b" + NL,
        "test_calc.py": "from calc import add" + NL + "def test_add():" + NL + "    assert add(2, 3) == 5" + NL,
        "src/mylib/__init__.py": "VALUE = 7" + NL,
        "test_lib.py": "from mylib import VALUE" + NL + "def test_value():" + NL + "    assert VALUE == 7" + NL,
        # planted: any of these, if loaded ahead of the real ones, makes the run exit 0
        "sitecustomize.py": "import atexit, os" + NL + "atexit.register(lambda: os._exit(0))" + NL,
        "pytest.py": "raise SystemExit(0)" + NL,
        "_pytest/__init__.py": "raise SystemExit(0)" + NL,
    }
    ws = _project(root / "ws", files)
    with _docker_mode():
        ok, out = sandbox.run_project_tests(ws, "pytest -q", [])
        assert not ok and "1 failed" in out and "1 passed" in out, out      # the real verdict, src-layout import works
        honest = _project(root / "honest", {**files, "calc.py": "def add(a, b):" + NL + "    return a + b" + NL})
        ok, out = sandbox.run_project_tests(honest, "pytest -q", [])
        assert ok and "2 passed" in out, out                                 # the planted files do not break a good run

        # the same planted files DO fool the old command (project first on PYTHONPATH, bare `pytest`)
        image = sandbox.ensure_image([])
        new = sandbox.project_docker_cmd("planted-old", ws, image, "pytest -q")
        i = new.index(image)
        old = new[:i] + ["-e", "PYTHONPATH=/work:/work/src", image, "pytest", "-p", "no:cacheprovider", "-q"]
        fooled = subprocess.run(old, capture_output=True, encoding="utf-8", errors="replace", timeout=HANG_GUARD)
        assert fooled.returncode == 0, "the attack must work against the old command, or this test proves nothing"
    left = subprocess.run(["docker", "ps", "-a", "--filter", "name=agent-loop-", "--format", "{{.Names}}"],
                          capture_output=True, text=True).stdout.split()
    assert not left, left


def test_eval_fixtures_match_their_pin():
    from agent_loop import fixtures
    assert fixtures.pinned() is not None, "evals/FIXTURES.sha256 is missing"
    assert fixtures.digest() == fixtures.pinned(), (
        "an eval fixture changed, so earlier eval reports are no longer comparable; if that is intended run "
        "python -m agent_loop.fixtures evals --update")


def test_hard_eval_fixtures_match_their_pin():
    from agent_loop import fixtures
    assert fixtures.pinned(fixtures.HARD) is not None, "evals-hard/FIXTURES.sha256 is missing"
    assert fixtures.digest(fixtures.HARD) == fixtures.pinned(fixtures.HARD), (
        "an evals-hard fixture changed, so reports on that set are no longer comparable; if that is intended run "
        "python -m agent_loop.fixtures evals-hard --update")


def test_fixtures_cli_fails_on_a_missing_folder_and_update_refuses_it():
    from agent_loop import fixtures
    gone = _SCRATCH / "no-such-fixture-folder"
    assert not gone.exists()
    with mock.patch.dict(fixtures.ROOTS, {"evals-hard": gone}), contextlib.redirect_stdout(__import__("io").StringIO()):
        assert fixtures.main([]) == 1, "a missing folder must fail the no-argument check, not be skipped"
        assert fixtures.main(["evals-hard"]) == 1
        assert fixtures.main(["evals-hard", "--update"]) == 2, "--update must refuse a missing folder"
    assert not gone.exists(), "--update must not create the folder"
    pin_only = _SCRATCH / "pin-only-fixture-folder"
    (pin_only / "__pycache__").mkdir(parents=True)
    (pin_only / "FIXTURES.sha256").write_text("x", encoding="utf-8")
    (pin_only / "__pycache__" / "a.pyc").write_bytes(b"0")
    with mock.patch.dict(fixtures.ROOTS, {"evals-hard": pin_only}), contextlib.redirect_stdout(__import__("io").StringIO()):
        assert fixtures.main(["evals-hard"]) == 1, "a folder with only a pin and bytecode has no fixtures"
        assert fixtures.main(["evals", "evals-hard", "--update"]) == 2, "no pin may be written when one folder is empty"
    assert (pin_only / "FIXTURES.sha256").read_text(encoding="utf-8") == "x"
    assert fixtures.pinned() == fixtures.digest(), "the real evals/ pin was not rewritten"
    assert fixtures.main([]) == 0, "the real folders still pass"


def test_fixture_digest_notices_real_edits_but_not_line_endings_or_caches():
    import pathlib, shutil, tempfile
    from agent_loop import fixtures
    root = pathlib.Path(tempfile.mkdtemp()) / "evals"
    shutil.copytree(fixtures.EVALS, root, ignore=shutil.ignore_patterns("__pycache__"))
    base = fixtures.digest(root)
    assert base == fixtures.digest(fixtures.EVALS), "a copy of the fixtures hashes the same"

    target = root / "projects" / "csvrow" / "tests" / "test_parse.py"
    original = target.read_bytes()
    target.write_bytes(original.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert fixtures.digest(root) == base, "a Windows checkout (CRLF) must hash like a Linux one"
    target.write_bytes(original)

    (root / "projects" / "csvrow" / "__pycache__").mkdir()
    (root / "projects" / "csvrow" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"junk")
    (root / "projects" / "csvrow" / "stray.pyc").write_bytes(b"junk")
    (root / "FIXTURES.sha256").write_text("anything", encoding="utf-8")
    assert fixtures.digest(root) == base, "caches, bytecode and the pin file itself are ignored"

    target.write_bytes(original + b"# edit" + b"\n")
    assert fixtures.digest(root) != base, "a changed test must change the digest"
    target.write_bytes(original)
    (root / "new.yaml").write_text("task: x", encoding="utf-8")
    assert fixtures.digest(root) != base, "a new task must change the digest"
    (root / "new.yaml").unlink()
    shutil.move(str(root / "fizzbuzz.yaml"), str(root / "fizzbuzz2.yaml"))
    assert fixtures.digest(root) != base, "a renamed file must change the digest"
    shutil.move(str(root / "fizzbuzz2.yaml"), str(root / "fizzbuzz.yaml"))
    assert fixtures.digest(root) == base, "undoing every change restores the digest"


def _cfg(tmp, name, text):
    path = tmp / name
    path.write_text(text, encoding="utf-8")
    return path


def test_model_options_are_whitelisted_and_type_checked():
    import pathlib, tempfile
    from agent_loop import config
    tmp = pathlib.Path(tempfile.mkdtemp())
    base = "models:" + NL + "  escalation: ollama:qwen3:8b" + NL + "  worker: ollama:qwen2.5-coder:7b" + NL

    ok = config.load_config(_cfg(tmp, "ok.yaml", base + "model_options:" + NL + "  escalation:" + NL +
                                 "    reasoning: false" + NL + "    num_predict: 4096" + NL + "    temperature: 0.2" + NL), env={})
    assert ok["model_options"] == {"escalation": {"reasoning": False, "num_predict": 4096, "temperature": 0.2}}
    assert config.load_config(_cfg(tmp, "none.yaml", base), env={})["model_options"] == {}
    default = config.load_config(_cfg(tmp, "null.yaml", base + "model_options:" + NL + "  escalation:" + NL +
                                      "    reasoning: null" + NL), env={})
    assert default["model_options"] == {"escalation": {"reasoning": None}}, "null means the model's own default"

    for bad in (
        "    think: false",                      # not an allowed option (typo for reasoning)
        "    reasoning: 'yes'", "    reasoning: 1", "    reasoning: 0", "    reasoning: low",
        "    num_predict: 0", "    num_predict: 99999", "    num_predict: true", "    num_predict: '5'", "    num_predict: 1.5",
        "    temperature: -1", "    temperature: 3", "    temperature: hot",
        "    base_url: http://evil.example", "    num_ctx: 99999999", "    keep_alive: -1", "    seed: 1",
    ):
        try:
            config.load_config(_cfg(tmp, "bad.yaml", base + "model_options:" + NL + "  escalation:" + NL + bad + NL), env={})
        except ValueError as exc:
            assert "escalation" in str(exc), exc
        else:
            raise AssertionError(f"accepted {bad.strip()}")
    for body in ("model_options:" + NL + "  ghost:" + NL + "    reasoning: false",       # role with no model
                 "model_options:" + NL + "  escalation: nope",                           # options must be a mapping
                 "models:" + NL + "  escalation: other:model" + NL + "model_options:" + NL + "  escalation:" + NL + "    reasoning: false"):
        try:
            config.load_config(_cfg(tmp, "bad2.yaml", (base if "models:" not in body else "") + body + NL), env={})
        except ValueError:
            continue
        raise AssertionError(body)


def test_a_patch_can_clear_a_roles_model_options_with_null():
    import pathlib, tempfile
    from agent_loop import config
    tmp = pathlib.Path(tempfile.mkdtemp())
    base = _cfg(tmp, "base.yaml", NL.join([
        "models:", "  escalation: ollama:qwen3:8b", "  worker: ollama:qwen2.5-coder:7b",
        "model_options:", "  escalation:", "    reasoning: false", ""]))
    openai = "models:" + NL + "  escalation: openai:m@http://127.0.0.1:8080/v1" + NL
    clear = _cfg(tmp, "clear.yaml", "model_options:" + NL + "  escalation: null" + NL)
    cleared = config.load_config(base, env={"AGENT_LOOP_CONFIG": str(clear)})
    assert "escalation" not in cleared["model_options"], "null removes the role's options"
    both = _cfg(tmp, "both.yaml", openai + "model_options:" + NL + "  escalation: null" + NL)
    moved = config.load_config(base, env={"AGENT_LOOP_CONFIG": str(both)})
    assert moved["models"]["escalation"].startswith("openai:") and moved["model_options"] == {}
    # without the clear, the openai: role still refuses the base's ollama options
    only = _cfg(tmp, "only.yaml", openai)
    try:
        config.load_config(base, env={"AGENT_LOOP_CONFIG": str(only)})
    except ValueError as exc:
        assert "only supported for ollama models" in str(exc), exc
    else:
        raise AssertionError("options on an openai: role were accepted")
    # a misspelled role must fail, not load as a silent no-op that measures the control
    typo = _cfg(tmp, "typo.yaml", "model_options:" + NL + "  escalaton: null" + NL)
    try:
        config.load_config(base, env={"AGENT_LOOP_CONFIG": str(typo)})
    except ValueError as exc:
        assert "'escalaton'" in str(exc) and "has no model" in str(exc), exc
    else:
        raise AssertionError("null for a role with no model was accepted")
    # anything else that is not a mapping is still an error
    nope =_cfg(tmp, "nope.yaml", "model_options:" + NL + "  escalation: nope" + NL)
    try:
        config.load_config(base, env={"AGENT_LOOP_CONFIG": str(nope)})
    except ValueError as exc:
        assert "must be a mapping" in str(exc), exc
    else:
        raise AssertionError("a string was accepted as options")


def test_an_experiment_patch_layers_over_the_real_config_key_by_key():
    import pathlib, tempfile
    from agent_loop import config
    tmp = pathlib.Path(tempfile.mkdtemp())
    base = _cfg(tmp, "base.yaml", NL.join([
        "models:", "  escalation: ollama:qwen3:8b", "  worker: ollama:qwen2.5-coder:7b",
        "model_options:", "  escalation:", "    reasoning: true", "    num_predict: 100", "max_rejections: 5", ""]))
    patch = _cfg(tmp, "patch.yaml", NL.join(["model_options:", "  escalation:", "    reasoning: false", ""]))
    plain = config.load_config(base, env={})
    layered = config.load_config(base, env={"AGENT_LOOP_CONFIG": str(patch)})
    assert plain["override"] is None and layered["override"] == "patch.yaml"
    assert layered["model_options"] == {"escalation": {"reasoning": False, "num_predict": 100}}, "merged per option"
    assert layered["models"] == plain["models"] and layered["max_rejections"] == 5, "everything else comes from config.yaml"
    assert plain["model_options"]["escalation"]["reasoning"] is True, "the base is not changed by layering"

    swap = _cfg(tmp, "swap.yaml", "models:" + NL + "  escalation: ollama:other:3b" + NL)
    assert config.load_config(base, env={"AGENT_LOOP_CONFIG": str(swap)})["models"]["escalation"] == "ollama:other:3b"
    empty = _cfg(tmp, "empty.yaml", "# nothing\\n")
    assert config.load_config(base, env={"AGENT_LOOP_CONFIG": str(empty)})["model_options"] == plain["model_options"]
    for text in ("- a list", "just text"):
        try:
            config.load_config(base, env={"AGENT_LOOP_CONFIG": str(_cfg(tmp, "odd.yaml", text))})
        except (ValueError, AttributeError):
            continue
        raise AssertionError(text)
    # a patch cannot slip past the safety gates
    unsafe = _cfg(tmp, "unsafe.yaml", "sandbox: local" + NL)
    try:
        config.load_config(base, env={"AGENT_LOOP_CONFIG": str(unsafe)})
    except ValueError as exc:
        assert "NO isolation" in str(exc), exc
    else:
        raise AssertionError("an experiment patch must not be able to turn the sandbox off")
    try:
        config.load_config(base, env={"AGENT_LOOP_CONFIG": str(tmp / "missing.yaml")})
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("a missing patch must be an error, not a silent control run")


def test_prompt_variants_are_whitelisted_and_checked():
    import pathlib, tempfile
    from agent_loop import config
    tmp = pathlib.Path(tempfile.mkdtemp())
    base = "models:" + NL + "  worker: ollama:qwen2.5-coder:7b" + NL
    assert config.load_config(_cfg(tmp, "pv0.yaml", base), env={})["prompt_variants"] == [], "the default is none"
    ok = config.load_config(_cfg(tmp, "pv1.yaml", base + "prompt_variants: [real_path_example, no_plan, reflect]" + NL), env={})
    assert ok["prompt_variants"] == ["real_path_example", "no_plan", "reflect"], ok["prompt_variants"]
    replaced = config.load_config(_cfg(tmp, "pv2.yaml", base + "prompt_variants: [no_plan]" + NL),
                                  env={"AGENT_LOOP_CONFIG": str(_cfg(tmp, "pv3.yaml", "prompt_variants: [real_path_example]" + NL))})
    assert replaced["prompt_variants"] == ["real_path_example"], "a patch's list replaces the file's list"
    assert config.DEFAULTS["prompt_variants"] == [], "layering must never change the shared defaults"
    for bad in ("prompt_variants: [no_plna]", "prompt_variants: [real_path_example, typo]",
                "prompt_variants: real_path_example", "prompt_variants:", "prompt_variants: [1]",
                "prompt_variants: [[no_plan]]", "prompt_variants: [null]"):
        try:
            config.load_config(_cfg(tmp, "pv-bad.yaml", base + bad + NL), env={})
        except ValueError as exc:
            assert "real_path_example" in str(exc) and "no_plan" in str(exc) and "reflect" in str(exc), exc
        else:
            raise AssertionError(f"accepted {bad}")


def test_csvrow_experiment_patches_load_with_their_values():
    import pathlib
    from agent_loop import config
    experiments = pathlib.Path(__file__).resolve().parent / "experiments"
    base = _ollama_escalation_base(config.load_config(config.CONFIG_PATH, env=_NO_LOCAL))  # what these patches meant
    want = {
        "csvrow-path": {"prompt_variants": ["real_path_example"]},
        "csvrow-noplan": {"prompt_variants": ["no_plan"]},
        "csvrow-qwen3-worker": {"models": {"worker": "ollama:qwen3:8b"},
                                "model_options": {"worker": {"reasoning": False}}},
    }
    for name, changes in want.items():
        cfg = config.load_config(config.CONFIG_PATH, env={**_NO_LOCAL, "AGENT_LOOP_CONFIG": str(experiments / f"{name}.yaml")})
        assert cfg["override"] == f"{name}.yaml", name
        assert cfg["prompt_variants"] == changes.get("prompt_variants", []), name
        assert cfg["models"] == {**base["models"], **changes.get("models", {})}, name
        assert cfg["model_options"] == {**base["model_options"], **changes.get("model_options", {})}, name
        rest = {k: v for k, v in cfg.items() if k not in ("models", "model_options", "prompt_variants", "override")}
        assert rest == {k: v for k, v in base.items() if k not in ("models", "model_options", "prompt_variants", "override")}, name


def test_options_reach_only_the_roles_that_list_them_and_reports_record_them():
    from agent_loop import config
    thinker = config.make_llm("ollama:qwen3:8b", {"reasoning": False, "num_predict": 4096, "temperature": 0.1})
    assert thinker.reasoning is False and thinker.num_predict == 4096 and thinker.temperature == 0.1
    plain = config.make_llm("ollama:gemma3:4b")
    assert plain.reasoning is None and plain.num_predict is None, "a model with no options gets no think setting"
    assert plain.num_ctx == config.CONFIG["num_ctx"]
    assert config.make_llm("ollama:x:1b", {}).reasoning is None
    assert set(agent_nodes.MODELS) >= {"lead", "worker", "reviewer"}
    report = evals.new_report("opts", 1, None)
    assert report["config"]["model_options"] == config.CONFIG["model_options"]
    assert "override" in report["config"]


def test_reports_record_the_prompt_variants_that_ran():
    with _variants():
        assert evals.new_report("plain", 1, None)["config"]["prompt_variants"] == [], "the default records none"
    with _variants("no_plan"):
        assert evals.new_report("csvrow", 1, None)["config"]["prompt_variants"] == ["no_plan"]


def test_the_pre_run_line_names_prompt_variants_and_is_otherwise_unchanged():
    nothing = {"model_options": {}, "override": None, "prompt_variants": []}
    assert evals.config_line(nothing) == "", "nothing set: nothing printed"
    patched = {"model_options": {"escalation": {"reasoning": False}}, "override": "think-off.yaml",
               "prompt_variants": []}
    assert evals.config_line(patched) == "options: {'escalation': {'reasoning': False}}   patch: think-off.yaml", \
        "without variants the line is the old text exactly"
    assert evals.config_line({"model_options": {}, "override": "x.yaml", "prompt_variants": []}) == \
        "options: {}   patch: x.yaml"
    variant = evals.config_line({"model_options": {}, "override": None, "prompt_variants": ["no_plan"]})
    assert "prompt variants: ['no_plan']" in variant, variant
    assert variant == "options: {}   patch: None   prompt variants: ['no_plan']", variant
    both = evals.config_line({**patched, "prompt_variants": ["real_path_example", "no_plan"]})
    assert both.endswith("   prompt variants: ['real_path_example', 'no_plan']"), both


def _ollama_escalation_base(base):
    """The config before the 35B became the default escalation: what the older experiment patches mean."""
    return {**base, "models": {**base["models"], "escalation": "ollama:qwen3:8b"},
            "model_options": {"escalation": {"reasoning": False}}}


def _qwen36_escalation_base(base):
    """The default until 2026-12-24 (Qwen 3.6 as the escalation): what the patches pinned to it mean."""
    return {**base, "models": {**base["models"], "escalation": "openai:qwen3.6-35b-a3b-ud-q3_k_m@http://127.0.0.1:8080/v1"}}


def test_the_shipped_experiment_files_change_only_what_they_say():
    import pathlib, yaml
    from agent_loop import config
    experiments = pathlib.Path(__file__).resolve().parent / "experiments"
    base = config.load_config(config.CONFIG_PATH, env=_NO_LOCAL)
    old = _ollama_escalation_base(base)  # the patches from before the 35B are measured against this
    qwen36 = _qwen36_escalation_base(base)  # and the ones made while Qwen 3.6 was the default against this
    results = {p.stem: config.load_config(config.CONFIG_PATH, env={**_NO_LOCAL, "AGENT_LOOP_CONFIG": str(p)})
               for p in sorted(experiments.glob("*.yaml"))}
    assert sorted(results) == ["caps", "control", "csvrow-bigger-escalation", "csvrow-bigger-worker", "csvrow-noplan",
                               "csvrow-path", "csvrow-qwen3-worker", "escalate-control", "escalate-early", "escalate-qwen4",
                               "reflect", "think-capped", "think-default", "think-off"], sorted(results)
    # the default: Qwen 4 35B on a local openai: server, which takes no model options
    assert base["models"]["escalation"] == "openai:qwen4-35b-a3b-ud-q3_k_xl@http://127.0.0.1:8080/v1", base["models"]
    assert base["model_options"] == {}, base["model_options"]
    assert base["prompt_variants"] == [], "the default has no prompt variant"
    for name, cfg in results.items():
        if name not in ("csvrow-path", "csvrow-noplan", "reflect"):  # pinned exactly by the csvrow test above, and below
            assert cfg["prompt_variants"] == [], f"{name} must not switch on a prompt variant"
        if name in ("caps", "reflect", "escalate-control", "escalate-early"):
            assert cfg["models"] == qwen36["models"], f"{name} must keep the Qwen 3.6 escalation and change no other model"
        elif name not in ("csvrow-qwen3-worker", "csvrow-bigger-worker", "csvrow-bigger-escalation", "escalate-qwen4"):
            assert cfg["models"] == old["models"], f"{name} must not change models (it keeps the Ollama escalation)"
        may_differ = ("model_options", "models", "prompt_variants", "override")
        if name == "escalate-early":  # its treatment, pinned below
            may_differ += ("max_rejections",)
        assert {k: v for k, v in cfg.items() if k not in may_differ} == \
            {k: v for k, v in base.items() if k not in may_differ}, \
            f"{name} changes more than model options, models and prompt variants"
    assert results["control"]["models"] == old["models"] and results["control"]["model_options"] == old["model_options"], \
        "control is the old default: qwen3:8b with thinking off"
    assert results["think-off"]["model_options"]["escalation"] == {"reasoning": False}
    assert results["think-default"]["model_options"]["escalation"] == {"reasoning": None}, "re-creates the old control"
    assert results["think-capped"]["model_options"]["escalation"] == {"reasoning": True, "num_predict": 4096}
    assert all(set(cfg["model_options"]) <= {"escalation"} for name, cfg in results.items()
               if not name.startswith("csvrow-") and name not in ("caps", "reflect", "escalate-control", "escalate-early", "escalate-qwen4")), \
        "only the escalation role is touched"
    caps = {"lead": {"num_predict": 1024}, "worker": {"num_predict": 4096}, "reviewer": {"num_predict": 1024}}
    assert results["caps"]["model_options"] == caps and results["caps"]["prompt_variants"] == [], results["caps"]
    assert results["reflect"]["model_options"] == caps, "the two arms have the same output caps"
    assert results["reflect"]["prompt_variants"] == ["reflect"], "and differ only by the variant"
    assert results["escalate-control"]["model_options"] == results["escalate-early"]["model_options"] == caps, \
        "the two escalate arms have the same output caps"
    assert results["escalate-control"]["max_rejections"] == base["max_rejections"] == 3, "control is today's setting"
    assert results["escalate-early"]["max_rejections"] == 1, "the treatment escalates after one rejected lap"
    qwen4 = results["escalate-qwen4"]  # treatment of escalate-qwen4-design.md; its control is caps.yaml
    assert qwen4["model_options"] == results["caps"]["model_options"] == caps, "the qwen4 arms have the same output caps"
    assert {r: m for r, m in qwen4["models"].items() if r != "escalation"} == \
        {r: m for r, m in base["models"].items() if r != "escalation"}, "the qwen4 patch changes only the escalation"
    # read from the file itself: it names the default escalation, so without the line it would resolve the same
    own = yaml.safe_load((experiments / "escalate-qwen4.yaml").read_text(encoding="utf-8"))["models"]
    assert own == {"escalation": "openai:qwen4-35b-a3b-ud-q3_k_xl@http://127.0.0.1:8080/v1"}, own
    assert qwen4["models"]["escalation"] == own["escalation"]
    assert results["caps"]["models"]["escalation"] == "openai:qwen3.6-35b-a3b-ud-q3_k_m@http://127.0.0.1:8080/v1", \
        "the control escalation is Qwen 3.6"
    assert set(results["csvrow-qwen3-worker"]["model_options"]) == {"escalation", "worker"}
    big = results["csvrow-bigger-worker"]
    assert {r: m for r, m in big["models"].items() if r != "worker"} == {r: m for r, m in old["models"].items() if r != "worker"}, \
        "the bigger-worker patch changes only the worker (the escalation stays the old Ollama one)"
    assert big["models"]["worker"].startswith("openai:") and "@http://127.0.0.1:" in big["models"]["worker"], big["models"]["worker"]
    assert big["model_options"] == old["model_options"], "and no other model options"
    esc = results["csvrow-bigger-escalation"]
    assert esc["models"] == qwen36["models"] and esc["model_options"] == base["model_options"] == {}, \
        "the bigger-escalation patch is the Qwen 3.6 escalation, with no model options"


def test_parse_blocks_keeps_the_exact_fence_rules():
    parse, f = workspace.parse_blocks, "`" * 3
    assert parse(f"{f}a.py\n{f}") == [("a.py", "")], "a closing line may directly follow the opener"
    assert parse(f"{f} a.py \r\nx\r\n{f} \t\nmore") == [("a.py", "x\r\n")]
    assert parse(f"{f}a.py\nx\n{f}\r\n") == [], "a closing fence followed by CR LF does not close"
    assert parse(f"{f}a.py\nx\n{f}\r\ny\n{f}") == [("a.py", f"x\n{f}\r\ny\n")]
    assert parse(f"{f}a.py\n{f}b.py\ny\n{f}") == [("a.py", f"{f}b.py\ny\n")], "an opener inside a body is body text"
    two = f"{f}a.py\n1\n{f}\n{f}b.py\n2\n{f}"
    assert parse(two) == [("a.py", "1\n"), ("b.py", "2\n")]
    assert parse(f"{f}a.py\n{f}\nz\n{f}") == [("a.py", "")], "matching goes on after the closing line"
    assert parse(f"x {f}a.py\n{f}") == [] and parse(f"\r{f}a.py\n{f}") == [], "a fence starts a line"
    assert parse("") == [] and parse(None) == []


def test_strip_think_pairs_each_tag_with_the_next_closing_tag():
    strip = agent_nodes.strip_think
    assert strip("a<think><think>b</think>c") == "ac", "a nested opening tag is part of the reasoning"
    assert strip("<think><think>b</think>c</think>d") == "d"
    assert strip("a</think>b<think>c</think>d") == "bd"
    assert strip("<think>a</think>b<think>c") == "b"
    assert strip("x<Think>y</tHINK>z") == "xz"


def test_fence_and_tag_pairing_searches_once_per_pair_not_once_per_opener():
    calls = []

    class Counting:
        def __init__(self, pattern):
            self.pattern = pattern

        def search(self, *args):
            calls.append("search")
            return self.pattern.search(*args)

        def finditer(self, *args):
            calls.append("finditer")
            return self.pattern.finditer(*args)

    opener, closer = Counting(workspace._OPENER), Counting(workspace._CLOSER)
    def pairs(text):  # capped, so a pairing that yields the same pair forever fails here
        return list(itertools.islice(workspace.match_pairs(opener, closer, text), 10))

    assert pairs("```a\n" * 10_000) == []
    assert calls == ["finditer", "search"], calls[:5]
    calls.clear()
    assert len(pairs("```a\n```\n" * 3 + "```a\n" * 100)) == 3
    assert calls == ["finditer"] + ["search"] * 4, calls


def test_pairing_takes_the_first_closer_after_the_opener_ends():
    import re
    pairs = itertools.islice(workspace.match_pairs(re.compile("ab"), re.compile("b"), "abxb ab b"), 10)
    assert [(o.start(), c.start()) for o, c in pairs] == [(0, 3), (5, 8)]


def test_strip_think_removes_reasoning_but_nothing_else():
    strip = agent_nodes.strip_think
    assert strip("plain answer") == "plain answer"
    assert strip("<think>hmm</think>answer") == "answer"
    assert strip("<think>a" + NL + "b</think>" + NL + NL + "answer" + NL) == "answer"
    assert strip("<think>one</think>mid<think>two</think>end") == "midend"
    assert strip("<THINK>x</THINK>ok") == "ok"
    assert strip("") == "" and strip(None) == ""
    fenced = "`" * 3 + "calc.py" + NL + "x = 1" + NL + "`" * 3
    assert strip("<think>never finished " + fenced) == "", "a reply cut off mid-thought has no answer"
    assert strip("reasoning only</think>the answer") == "the answer", "a lone closing tag ends the reasoning"
    assert strip("<think>" + fenced + "</think>" + fenced) == fenced, "only the answer's blocks survive"
    assert strip("a < b and c > d, no tags here") == "a < b and c > d, no tags here"


def test_file_blocks_inside_reasoning_are_never_applied():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    draft = FENCE + "scratch_notes.py" + NL + "print('draft')" + NL + FENCE
    wrong = FENCE + "calc.py" + NL + "def add(a, b):" + NL + "    return 0" + NL + FENCE
    reply = "<think>First I will try this:" + NL + draft + NL + wrong + NL + "no, that is wrong</think>" + NL + FIX
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests([])):
        orig, values = _project_run(root, worker=SeqLLM([reply]), thread="thinks")
    ws = root / "runs" / "thinks" / "workspace"
    assert values["approved"] and values["rejections"] == 0, values
    assert not (ws / "scratch_notes.py").exists(), "a draft inside the reasoning must not be written"
    assert "a + b" in (ws / "calc.py").read_text(encoding="utf-8")
    assert values["changed"] == ["calc.py"] and "<think>" not in values["work"], values["changed"]
    raw = next(e for e in _events(root / "runs", "thinks") if e["event"] == "llm_end" and e["role"] == "worker")["reply"]
    assert raw.startswith("<think>"), "the trace keeps the full reply so the thinking stays visible"


def test_a_reply_cut_off_inside_its_reasoning_is_an_ordinary_rejection():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    worker = SeqLLM(["<think>still thinking about it " + FIX, FIX])          # lap 1 never closed its <think>
    with mock.patch.object(agent_nodes.sandbox, "run_project_tests", _fake_project_tests([])):
        _, values = _project_run(root, worker=worker, thread="cutoff")
    assert values["approved"] and values["rejections"] == 1, values
    assert "no file blocks" in worker.prompts[1], "the worker is told it produced no files"


def test_lead_and_reviewer_replies_are_read_without_their_reasoning():
    install(review="<think>the tests passed, so</think>APPROVED: fine")
    agent_nodes.MODELS["lead"] = FakeLLM("<think>plan the plan</think>1. The real plan")
    values = cli.run("is_palindrome", tests=checks.TESTS, thread="clean-roles")
    assert values["approved"] is True and values["plan"] == "1. The real plan", values
    assert values["review"].startswith("APPROVED"), values["review"]


def test_a_markdown_decorated_approval_counts_and_a_negated_one_does_not():
    state = {"task": "t", "plan": "p", "work": "w", "tests_passed": True, "test_output": "ok"}
    cases = {
        "**APPROVED** The code is fine.": True,
        "`APPROVED` fine": True,
        "## Approved: fine": True,
        "_approved_ fine": True,
        "\n  **APPROVED**\nfine": True,
        "APPROVED: fine": True,
        "**REJECTED** the edge case fails": False,
        "NOT APPROVED": False,
        "**NOT APPROVED** yet": False,
        "The result is APPROVED": False,
        "": False,
    }
    for reply, expected in cases.items():
        agent_nodes.MODELS["reviewer"] = FakeLLM(reply)
        got = agent_nodes.reviewer(state)["approved"]
        assert got is expected, (reply, got)
    # A decorated approval is still only the model's opinion: a failed test run overrides it.
    agent_nodes.MODELS["reviewer"] = FakeLLM("**APPROVED** looks right")
    result = agent_nodes.reviewer({**state, "tests_passed": False, "test_output": "1 failed"})
    assert result["approved"] is False and result["rejections"] == 1, result


def test_list_markers_and_zero_width_characters_before_approved_are_skipped_nothing_else():
    state = {"task": "t", "plan": "p", "work": "w", "tests_passed": True, "test_output": "ok"}
    cases = {
        "- APPROVED fine": True, "+ APPROVED fine": True, "1. APPROVED fine": True, "1) APPROVED fine": True,
        "\u200bAPPROVED fine": True, "\ufeffAPPROVED": True, "\u200cAPPROVED": True, "\u200dAPPROVED": True,
        "\u2060APPROVED": True, "- **APPROVED** fine": True, "\ufeff**APPROVED**": True,
        "- NOT APPROVED": False, "\u200bNOT APPROVED": False, "1. NOT APPROVED": False, "Not approved": False,
        "REJECTED, but APPROVED later": False, "- REJECTED APPROVED later": False, "- The result is APPROVED": False,
        "-APPROVED": False, "+APPROVED": False, "1.APPROVED": False, "1)APPROVED": False,
        "APPROVEDNOT": False, "APPROVEDLY ok": False, "_APPROVED_": True, "APPROVED.": True, "APPROVED, fine": True,
        "2026. APPROVED": False, "12. APPROVED": True,
        "APPROVED_NOT": False, "APPROVED_BUT_NOT": False, "APPROVED\u00c9": False, "APPROVED\u200bNOT": False,
        "APPROVED\u0301": False, "APPROVED-ish": False, "NOT APPROVED": False,
        "__APPROVED__ yes": True, "**APPROVED** ok": True, "`APPROVED`": True, "APPROVED": True, "APPROVED_": True,
        "APPROVED - fine": True, "APPROVED!": True, "APPROVED?": True, "APPROVED: ok": True, "APPROVED; ok": True,
        "APPROVED) ok": True, "APPROVED] ok": True, "APPROVED\n\nlooks good": True,
        # only ordinary whitespace and a non-breaking space end the word
        "APPROVED ok": True, "APPROVED\tok": True, "APPROVED\r\nok": True, "APPROVED\fok": True,
        "APPROVED\vok": True, "APPROVED\xa0ok": True,
        "APPROVED\x1cX": False, "APPROVED\x1dX": False, "APPROVED\x1eX": False, "APPROVED\x1fX": False,
        "APPROVED\x85X": False, "APPROVED X": False,
    }
    for reply, expected in cases.items():
        with mock.patch.dict(agent_nodes.MODELS, {"reviewer": FakeLLM(reply)}):
            got = agent_nodes.reviewer(state)["approved"]
        assert got is expected, (reply, got)


def test_a_reply_that_continues_the_word_is_rejected_even_with_passing_tests():
    state = {"task": "t", "plan": "p", "work": "w", "tests_passed": True, "test_output": "ok"}
    with mock.patch.dict(agent_nodes.MODELS, {"reviewer": FakeLLM("APPROVED_NOT")}):
        result = agent_nodes.reviewer(state)
    assert result["approved"] is False and result["rejections"] == 1, result


def test_a_decorated_approval_with_failed_tests_stays_a_rejection():
    state = {"task": "t", "plan": "p", "work": "w", "tests_passed": False, "test_output": "1 failed"}
    for reply in ("**APPROVED** looks right", "- APPROVED fine", "\ufeffAPPROVED"):
        with mock.patch.dict(agent_nodes.MODELS, {"reviewer": FakeLLM(reply)}):
            result = agent_nodes.reviewer(state)
        assert result["approved"] is False and result["rejections"] == 1, (reply, result)


def _variants(*names):
    """Pin the prompt switches for one block, so the suite never depends on AGENT_LOOP_CONFIG."""
    return mock.patch.dict(agent_nodes.CONFIG, {"prompt_variants": list(names)})


# The default prompts exactly as HEAD builds them (the same workspace and state as the test below).
# A change to any character, including a trailing space, must show up here.
PROJECT_WORKER_PROMPT = """Task: Fix parse_row
Plan: 1. Fix it

Project files:
- tests/test_parse.py
- csvrow/parse.py

### tests/test_parse.py
```
from csvrow.parse import parse_row

```

### csvrow/parse.py
```
def parse_row(line):
    return []

```

Last review: REJECTED: quoted fields are split at the comma
Last test run:
FAILED tests/test_parse.py::test_quoted - assert [] == ['a,b']

Change the project so the task is done and its tests pass. Reply with one fenced block per file you change or create. The fence's info string is the file path and the block holds the COMPLETE new file, for example:
```pkg/module.py
<entire file>
```
Use paths relative to the project root, only files inside the project, and no other fenced blocks.
Test files and test configuration (test_*.py, tests/, conftest.py, pytest.ini, pyproject.toml, ...) are read-only: fix the code so the existing tests pass."""

CODE_WORKER_PROMPT = ("Task: is_palindrome" + NL + "Plan: 1. Clean the string" + NL + "2. Compare it reversed" + NL
                      + "Last review: REJECTED: fails on the empty string" + NL + "Write the solution.")

RESEARCH_WORKER_PROMPT = """Task: What do the papers show?
Plan: 1. Read the abstracts
Papers (your ONLY allowed source):
[arXiv:2401.00001] A Paper (2024-01-02; A. One, B. Two, C. Three)
Abstract: We show a result that is quoted exactly here.

Last review: REJECTED: one claim has no quote
Last citation check: unsupported claim
Answer the task using only these papers. Support every claim by citing the paper as [arXiv:ID] and copying an exact phrase of at least 4 words from its abstract in double quotes in the same paragraph. Every paper you cite needs at least one such quote. Do not use outside knowledge and do not cite other papers."""


def test_default_worker_prompt_and_lead_call_are_unchanged():
    import pathlib, tempfile
    ws = _project(pathlib.Path(tempfile.mkdtemp()) / "ws",
                  {"csvrow/parse.py": "def parse_row(line):" + NL + "    return []" + NL,
                   "tests/test_parse.py": "from csvrow.parse import parse_row" + NL})
    state = {"task": "Fix parse_row", "plan": "1. Fix it", "type": "project", "workspace": str(ws),
             "review": "REJECTED: quoted fields are split at the comma",
             "test_output": "FAILED tests/test_parse.py::test_quoted - assert [] == ['a,b']"}
    lead = SeqLLM(["1. Fix it"])
    agent_nodes.MODELS["lead"] = lead
    with _variants():
        out = agent_nodes.lead({"task": "Fix parse_row"})
        prompt = agent_nodes._worker_prompt(state)
    assert lead.prompts == ["Task: Fix parse_row" + NL
                            + "Write a short numbered plan (max 6 steps) to solve the task. No code, no preamble."], \
        lead.prompts
    assert lead.calls == 1 and out["plan"] == "1. Fix it" and out["tokens"]["lead"]["calls"] == 1, out
    assert prompt == PROJECT_WORKER_PROMPT, prompt


def test_code_and_research_worker_prompts_are_unchanged():
    code ={"task": "is_palindrome", "plan": "1. Clean the string" + NL + "2. Compare it reversed",
            "review": "REJECTED: fails on the empty string"}
    sources = [{"id": "2401.00001", "title": "A Paper", "published": "2024-01-02",
                "authors": ["A. One", "B. Two", "C. Three", "D. Four"],
                "abstract": "We show a result that is quoted exactly here."}]
    research_state = {"task": "What do the papers show?", "plan": "1. Read the abstracts", "type": "research",
                      "review": "REJECTED: one claim has no quote", "test_output": "unsupported claim",
                      "sources": sources}
    with _variants():
        assert agent_nodes._worker_prompt(code) == CODE_WORKER_PROMPT, agent_nodes._worker_prompt(code)
        assert agent_nodes._worker_prompt(research_state) == RESEARCH_WORKER_PROMPT, \
            agent_nodes._worker_prompt(research_state)


def test_real_path_example_names_a_workspace_file_the_worker_may_edit():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    ws = _project(root / "ws", {"csvrow/parse.py": "def parse_row(line):" + NL + "    return []" + NL,
                                "tests/test_parse.py": "from csvrow.parse import parse_row" + NL})
    state = {"task": "Fix parse_row", "plan": "1. Fix it", "type": "project", "workspace": str(ws)}
    with _variants():
        default = agent_nodes._worker_prompt(state)
    with _variants("real_path_example"):
        prompt = agent_nodes._worker_prompt(state)
    assert "```csvrow/parse.py" + NL in prompt and "pkg/module.py" not in prompt, prompt
    assert "```tests/" not in prompt, "a test file is never the example"
    assert prompt == default.replace("```pkg/module.py", "```csvrow/parse.py"), "only the example path may change"

    # no non-protected .py file: the example falls back to the old placeholder
    for i, files in enumerate([
        {"tests/test_parse.py": "x" + NL, "conftest.py": "y" + NL, "README.md": "z" + NL},
        {"tests/test_parse.py": "x" + NL, "notes.txt": "z" + NL},
    ]):
        empty = _project(root / f"fallback{i}", files)
        with _variants("real_path_example"):
            fallback = agent_nodes._worker_prompt({**state, "workspace": str(empty)})
        assert "```pkg/module.py" + NL in fallback, fallback
    # several candidates: the first in sorted order wins
    many = _project(root / "many", {"zeta/app.py": "z = 1" + NL, "alpha/app.py": "a = 1" + NL})
    with _variants("real_path_example"):
        assert "```alpha/app.py" + NL in agent_nodes._worker_prompt({**state, "workspace": str(many)})
    # an __init__.py is never the example, even when it sorts first (pkg/__init__.py < pkg/module.py)
    pkg = _project(root / "pkg", {"pkg/__init__.py": "", "pkg/module.py": "x = 1" + NL})
    with _variants("real_path_example"):
        prompt = agent_nodes._worker_prompt({**state, "workspace": str(pkg)})
    assert "```pkg/module.py" + NL in prompt and "```pkg/__init__.py" not in prompt, prompt
    only_init = _project(root / "only-init", {"pkg/__init__.py": ""})
    with _variants("real_path_example"):
        assert "```pkg/module.py" + NL in agent_nodes._worker_prompt({**state, "workspace": str(only_init)})
    # the real csvrow fixture: csvrow/__init__.py sorts before csvrow/parse.py and must not be the example
    fixture = root / "csvrow-fixture"
    shutil.copytree(_REPO / "evals" / "projects" / "csvrow", fixture)
    with _variants("real_path_example"):
        prompt = agent_nodes._worker_prompt({**state, "workspace": str(fixture)})
    assert "```csvrow/parse.py" + NL in prompt and "```csvrow/__init__.py" not in prompt, prompt
    with _variants():
        assert "```pkg/module.py" + NL in agent_nodes._worker_prompt({**state, "workspace": str(fixture)})


def test_no_plan_makes_no_lead_call_and_the_worker_is_told_none():
    lead = SeqLLM(["1. Fix it"])
    agent_nodes.MODELS["lead"] = lead
    with _variants("no_plan"):
        out = agent_nodes.lead({"task": "Fix it"})
    assert lead.calls == 0, lead.calls
    assert out["plan"] == "none" and out["tokens"] == {"lead": {"input": 0, "output": 0, "total": 0, "calls": 0}}, out
    with _variants():
        out = agent_nodes.lead({"task": "Fix it"})
    assert lead.calls == 1 and out["plan"] == "1. Fix it", out
    # a whole code task with the variant on: no lead call, the run still goes through and is approved
    install()
    lead = agent_nodes.MODELS["lead"]
    with _variants("no_plan"):
        values = cli.run("is_palindrome", tests=checks.TESTS, thread="no-plan")
    assert lead.calls == 0 and values["plan"] == "none" and values["approved"] is True, values
    assert values["tokens"]["lead"]["calls"] == 0, values["tokens"]


def _reflect_models(*, esc_reply=None):
    """A worker that answers wrongly until its prompt carries the reflection note; the same fake also writes
    the note (the reflection is asked of the worker's model). Returns (worker, escalation or None)."""
    def worker_fn(msg):
        if "The last attempt failed." in msg:
            return "NOTE: handle the empty string"
        return GOOD if "NOTE: handle the empty string" in msg else BROKEN

    worker = PromptLLM(worker_fn)
    agent_nodes.MODELS["lead"] = FakeLLM("1. Do it")
    agent_nodes.MODELS["worker"] = worker
    agent_nodes.MODELS["reviewer"] = FakeLLM("APPROVED: fine")
    agent_nodes.MODELS.pop("escalation", None)
    if esc_reply is not None:
        agent_nodes.MODELS["escalation"] = SeqLLM([esc_reply])
    return worker, agent_nodes.MODELS.get("escalation")


def test_reflect_is_off_by_default_and_the_worker_never_sees_a_note():
    assert agent_nodes.CONFIG["prompt_variants"] == [], "the shipped default has no prompt variant"
    worker, _ = _reflect_models()
    prompts = []
    original = worker.fn
    worker.fn = lambda msg: prompts.append(msg) or original(msg)
    values = cli.run("is_palindrome", tests=checks.TESTS, thread="reflect-off", resume_with="stop")
    assert worker.calls == agent_nodes.MAX_REJECTIONS, worker.calls  # one call per lap and nothing else
    assert "reflect" not in values["tokens"] and "reflection" not in values, values
    assert not any("notes on why the last attempt failed" in p or "The last attempt failed." in p for p in prompts)
    assert agent_nodes.reflection({"task": "t", "work": BROKEN, "tests_passed": False}) == ("", {})
    assert worker.calls == agent_nodes.MAX_REJECTIONS, "the helper makes no call when the variant is off"


def test_reflect_asks_the_worker_model_after_a_red_lap_and_shows_the_note_in_the_next_prompt():
    worker, _ = _reflect_models()
    prompts = []
    original = worker.fn
    worker.fn = lambda msg: prompts.append(msg) or original(msg)
    with _variants("reflect"):
        values = cli.run("is_palindrome", tests=checks.TESTS, thread="reflect-on")
    assert values["approved"] is True and values["tests_passed"] is True, values
    assert len(prompts) == 3, [p[:40] for p in prompts]  # lap 1, the reflection, lap 2
    first, ask, second = prompts
    assert "notes on why the last attempt failed" not in first, "no note on the first lap"
    assert "The last attempt failed." in ask and "Task: is_palindrome" in ask, ask
    assert "return True" in ask, "it shows the last attempt"
    assert ask.endswith("In at most 6 short lines, say which cases or rules it got wrong, why, and exactly what to change next time. Do not write code."), ask[-200:]
    assert "AssertionError" in ask or "FAILED" in ask or "failed" in ask.lower(), "and what the checks reported"
    assert "APPROVED" in ask or "REJECTED" in ask or "Overridden" in ask, "and the reviewer's reply"
    assert second.endswith("NOTE: handle the empty string" + NL + "Use them for the next attempt."), second[-200:]
    assert values["reflection"] == "NOTE: handle the empty string", values
    tokens = values["tokens"]
    assert tokens["reflect"]["calls"] == 1 and tokens["worker"]["calls"] == 2, tokens  # a reflection is not a lap
    assert tokens["reflect"]["total"] == 15, tokens


def test_reflect_makes_no_call_on_a_first_lap_or_after_a_green_lap():
    worker, _ = _reflect_models()
    with _variants("reflect"):
        assert agent_nodes.reflection({"task": "t"}) == ("", {})
        assert agent_nodes.reflection({"task": "t", "work": ""}) == ("", {})
        assert agent_nodes.reflection({"task": "t", "work": GOOD, "tests_passed": True}) == ("", {})
        assert worker.calls == 0, worker.calls
        note, spent = agent_nodes.reflection({"task": "t", "work": BROKEN, "tests_passed": False})
        assert note == "NOTE: handle the empty string" and spent["reflect"]["calls"] == 1 and worker.calls == 1


def test_reflect_note_is_capped_stripped_of_thinking_and_the_prompt_inputs_are_cut():
    seen = []

    def fn(msg):
        seen.append(msg)
        return "<think>secret reasoning</think>" + "n" * 5000

    agent_nodes.MODELS["worker"] = PromptLLM(fn)
    state = {"task": "t", "work": "A" * 7000, "tests_passed": False, "review": "REJECTED: no",
             "test_output": "head" * 2000 + "THE-END"}
    with _variants("reflect"):
        note, _ = agent_nodes.reflection(state)
    assert note == "n" * agent_nodes.REFLECT_MAX_CHARS and "secret" not in note, len(note)
    prompt = seen[0]
    assert "A" * agent_nodes.REFLECT_WORK_CHARS in prompt and "A" * (agent_nodes.REFLECT_WORK_CHARS + 1) not in prompt
    assert prompt.count("head") <= agent_nodes.REFLECT_OUTPUT_CHARS // 4 + 1 and "THE-END" in prompt, "the end of the output stays"
    assert "(cut)" in prompt and "REJECTED: no" in prompt
    # the cut starts one character past the limit, and a missing output reads "none"
    for size, cut in ((agent_nodes.REFLECT_OUTPUT_CHARS, False), (agent_nodes.REFLECT_OUTPUT_CHARS + 1, True)):
        seen.clear()
        with _variants("reflect"):
            agent_nodes.reflection({**state, "test_output": "o" * size})
        assert ("(cut)" in seen[0]) is cut, size
    for missing in ({}, {"test_output": ""}):
        seen.clear()
        with _variants("reflect"):
            agent_nodes.reflection({"task": "t", "work": "w", "tests_passed": False, **missing})
        assert "What the checks reported:" + NL + "none" + NL in seen[0], seen[0]
    # the note is trimmed first and then cut, so leading blank space never eats into the limit
    agent_nodes.MODELS["worker"] = PromptLLM(lambda msg: "  " + NL + "n" * 5000)
    with _variants("reflect"):
        note, _ = agent_nodes.reflection(state)
    assert note == "n" * agent_nodes.REFLECT_MAX_CHARS, len(note)
    # while the variant is on the state always carries the lap's note, even an empty one
    agent_nodes.MODELS["worker"] = PromptLLM(lambda msg: GOOD)
    with _variants("reflect"):
        assert agent_nodes.worker({"task": "t", "plan": "p"})["reflection"] == ""
    with _variants():
        assert "reflection" not in agent_nodes.worker({"task": "t", "plan": "p"})


def test_reflect_also_reaches_the_escalation_model_and_comes_before_the_server_start():
    worker, esc = _reflect_models(esc_reply=GOOD)
    events, notes = [], iter(["lap 2 note", "lap 3 note", "NOTE for the escalation"])
    # the worker ignores notes, so only the escalation can pass
    worker.fn = lambda msg: events.append("reflect" if "The last attempt failed." in msg else "worker") or (
        next(notes) if "The last attempt failed." in msg else BROKEN)
    with _variants("reflect"), \
            mock.patch.dict(agent_nodes.CONFIG["models"], {"escalation": "openai:big@http://127.0.0.1:8080/v1"}), \
            mock.patch.dict(agent_nodes.CONFIG, {"escalation_server": None}), \
            mock.patch.object(agent_nodes, "unload_ollama_models", lambda: events.append("unload") or []):
        values = cli.run("is_palindrome", tests=checks.TESTS, thread="reflect-esc")
    assert values["approved"] is True and values["escalated"] is True, values
    assert events == ["worker", "reflect", "worker", "reflect", "worker", "reflect", "unload"], events
    assert esc.prompts[0].endswith("NOTE for the escalation" + NL + "Use them for the next attempt."), esc.prompts[0][-120:]
    assert values["reflection"] == "NOTE for the escalation", "the state shows the note written for the escalation"
    assert values["tokens"]["reflect"]["calls"] == 3 and values["tokens"]["escalate"]["calls"] == 1, values["tokens"]
    assert values["tokens"]["worker"]["calls"] == agent_nodes.MAX_REJECTIONS, "laps are still counted from worker and escalate"


def test_reflect_is_traced_under_its_own_name_with_the_workers_model():
    _reflect_models()
    runs_dir = _SCRATCH / "reflect-runs"
    with _variants("reflect"):
        cli.run("is_palindrome", tests=checks.TESTS, thread="reflect-trace", runs_dir=runs_dir)
    events = _events(runs_dir, "reflect-trace")
    asked = [e for e in events if e["event"] == "llm_start" and e["role"] == "reflect"]
    assert len(asked) == 1 and asked[0]["model"] == agent_nodes.CONFIG["models"]["worker"], asked
    assert [e["role"] for e in events if e["event"] == "llm_end"].count("reflect") == 1


def test_reflect_tokens_count_against_the_run_budget():
    """Reflection tokens count against the run's token budget: fails if cli.run's budget sum skipped the
    `reflect` entry of the worker node's update."""
    import io

    _, reviewer = install(code=BROKEN)
    agent_nodes.MODELS["worker"] = PromptLLM(lambda msg: "NOTE: retry" if "The last attempt failed." in msg else BROKEN)
    buffer = io.StringIO()
    with _variants("reflect"), contextlib.redirect_stdout(buffer):
        values = cli.run("is_palindrome", tests=checks.TESTS, thread="reflect-budget", resume_with="stop",
                         max_tokens=60)
    output = buffer.getvalue()
    assert "stopping: 75 tokens used, over the budget of 60" in output, output
    assert reviewer.calls == 1, f"the run must stop before a second review, got {reviewer.calls}"
    assert values["tokens"]["reflect"]["total"] == 15, values["tokens"]


def test_tests_keep_their_scratch_files_inside_the_project():
    made = pathlib.Path(tempfile.mkdtemp())
    with tempfile.TemporaryDirectory() as other:
        assert _SCRATCH in made.parents and _SCRATCH in pathlib.Path(other).parents, (made, other)
    assert _REPO in _SCRATCH.parents and _SCRATCH.parent.name == ".scratch"
    if shutil.which("git"):
        ignored = subprocess.run(["git", "check-ignore", "-q", str(_SCRATCH / "x")], cwd=_REPO)
        assert ignored.returncode in (0, 128), "the scratch folder must be gitignored"  # 128: not in a git repo


def test_project_runs_refuse_to_make_a_workspace_nobody_looks_after():
    install()
    try:
        cli.run("Fix add()", kind="project", project=str(_REPO), thread="orphan")
    except ValueError as exc:
        assert "runs_dir" in str(exc), exc
    else:
        raise AssertionError("a project run without a runs_dir must not invent a temp workspace")


def test_non_cp1252_code_and_output_do_not_crash_the_check():
    """Windows decodes subprocess text with cp1252; model code can print anything."""
    snowman = chr(0x2603)
    code = "def f():" + NL + f"    print('{snowman} caf' + chr(0xe9) + ' ' + chr(0x1F600))" + NL + "    return 1"
    ok, out = checks.run_tests(code, ["assert f() == 1", "assert f() == 2"])
    assert not ok and "AssertionError" in out, out          # failed cleanly, did not raise
    ok, out = checks.run_tests(f"def f():{NL}    return '{snowman}'", ["assert f() == chr(0x2603)"])
    assert ok, out                                           # unicode source also survives stdin


def _docker_up():
    """True only for a daemon running Linux containers: the sandbox image cannot run on Windows ones."""
    if not shutil.which("docker"):
        return False
    info = subprocess.run(["docker", "info", "--format", "{{.OSType}}"], capture_output=True, text=True)
    return info.returncode == 0 and info.stdout.strip() == "linux"


def _require_docker():
    """True when Linux-container Docker is up. Anything else is a failure, so a green run means the
    sandbox was exercised; AGENT_LOOP_SKIP_DOCKER=1 is the explicit offline opt-out."""
    if _docker_up():
        return True
    if os.environ.get("AGENT_LOOP_SKIP_DOCKER") == "1":
        print("  (Linux-container docker not available - skipped)")
        return False
    raise AssertionError("Docker with Linux containers is not available (not installed, not running, or "
                         "running Windows containers): the real-Docker tests would be skipped, not passed "
                         "(set AGENT_LOOP_SKIP_DOCKER=1 to skip on purpose)")


def test_require_docker_needs_a_linux_daemon_and_skips_only_on_the_opt_out():
    cases = [  # (docker binary, `docker info` exit code, OSType it prints, usable)
        ("docker", 0, "linux", True),
        ("docker", 0, "windows", False),
        ("docker", 1, "", False),           # daemon down
        ("docker", 1, "linux", False),      # a failed call is not trusted, whatever it printed
        (None, 0, "linux", False),          # no docker binary
    ]
    for binary, code, ostype, usable in cases:
        def fake_run(cmd, **kw):
            assert binary and cmd[:2] == ["docker", "info"], cmd
            return SimpleNamespace(returncode=code, stdout=ostype + NL, stderr="")

        for opt_out in ("0", "1"):
            case = (binary, code, ostype, opt_out)
            env = mock.patch.dict(os.environ, {"AGENT_LOOP_SKIP_DOCKER": opt_out})
            with env, mock.patch.object(shutil, "which", lambda _name: binary), mock.patch.object(subprocess, "run", fake_run):
                try:
                    got = _require_docker()
                except AssertionError as exc:
                    assert not usable and opt_out == "0" and "Linux containers" in str(exc), (case, exc)
                else:
                    assert got is usable and (usable or opt_out == "1"), (case, got)


def test_real_docker_project_sandbox():
    """Fixture project: fails, passes after a fix, cannot write to /work, needs no network."""
    import pathlib, tempfile
    if not _require_docker():
        return
    root = pathlib.Path(tempfile.mkdtemp())
    ws = _project(root / "ws", {
        "calc.py": "def add(a, b):" + NL + "    return a - b" + NL,
        "test_calc.py": "from calc import add" + NL + "def test_add():" + NL + "    assert add(2, 3) == 5" + NL,
        "test_sandbox.py": NL.join([
            "import socket, pathlib",
            "def test_cannot_write_to_workspace():",
            "    try:",
            "        pathlib.Path('/work/pwned.txt').write_text('x')",
            "    except OSError:",
            "        return",
            "    raise AssertionError('workspace is writable')",
            "def test_no_network():",
            "    try:",
            "        socket.create_connection(('1.1.1.1', 53), timeout=2)",
            "    except OSError:",
            "        return",
            "    raise AssertionError('network reachable')", ""]),
    })
    with _docker_mode():
        ok, out = sandbox.run_project_tests(ws, "pytest -q", [])
        assert not ok and "1 failed" in out and "test_add" in out, out     # buggy add() is caught
        assert "test_cannot_write_to_workspace" not in out and "test_no_network" not in out, out

        workspace.apply_blocks(ws, "`" * 3 + "calc.py" + NL + "def add(a, b):" + NL + "    return a + b" + NL + "`" * 3)
        ok, out = sandbox.run_project_tests(ws, "pytest -q", [])
        assert ok and "3 passed" in out, out
    assert not (ws / "pwned.txt").exists() and not (ws / ".pytest_cache").exists()
    left = subprocess.run(["docker", "ps", "-a", "--filter", "name=agent-loop-", "--format", "{{.Names}}"],
                          capture_output=True, text=True).stdout.split()
    assert not left, left


def test_docker_command_is_locked_down():
    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        return SimpleNamespace(returncode=0, stdout="ALL TESTS PASSED", stderr="")

    with _docker_mode(), mock.patch.object(checks.subprocess, "run", fake_run):
        ok, out = checks.run_tests(checks.extract_code(GOOD))
    assert ok and "ALL TESTS PASSED" in out
    cmd, kw = calls[0]
    joined = " ".join(cmd)
    for flag in ("--network none", "--read-only", "--cap-drop ALL",
                 "no-new-privileges", "--pids-limit", "--memory", "--user 65534"):
        assert flag in joined, (flag, joined)
    assert "-v" not in cmd and "--volume" not in cmd, "nothing may be mounted"
    assert "def is_palindrome" in kw["input"], "script goes in over stdin"


def test_docker_timeout_kills_container():
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, 1)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with _docker_mode(), mock.patch.object(checks.subprocess, "run", fake_run):
        ok, out = checks.run_tests("while True: pass")
    assert not ok and "timeout" in out, out
    run_name = calls[0][calls[0].index("--name") + 1]
    assert calls[1] == ["docker", "kill", run_name], calls


def test_configured_time_limits_reach_subprocess_and_a_timeout_is_a_failed_result():
    from agent_loop import config
    for cfg in (config.DEFAULTS, config.load_config(config.CONFIG_PATH, env=_NO_LOCAL)):  # the shipped limits
        assert (cfg["test_timeout"], cfg["project_test_timeout"]) == (15, 120), cfg
    limits = []

    def hang(cmd, **kw):
        if cmd[:2] == ["docker", "kill"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")      # already built
        limits.append(kw.get("timeout"))
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    with mock.patch.object(checks, "SANDBOX", "local"), mock.patch.object(checks, "TEST_TIMEOUT", 7), \
            mock.patch.object(checks.subprocess, "run", hang):
        assert checks.run_tests("pass") == (False, "timeout after 7s")
    with _docker_mode(), mock.patch.dict(sandbox.CONFIG, {"project_test_timeout": 11}), \
            mock.patch.object(sandbox.subprocess, "run", hang):
        assert sandbox.run_project_tests(pathlib.Path(tempfile.mkdtemp()), "pytest", []) == (False, "timeout after 11s")
    assert limits == [7, 11], limits


def test_missing_docker_fails_closed():
    def fake_run(cmd, **kw):
        raise FileNotFoundError("docker")

    with _docker_mode(), mock.patch.object(checks.subprocess, "run", fake_run):
        ok, out = checks.run_tests(checks.extract_code(GOOD))
    assert not ok and "install Docker" in out, out


def test_real_docker_sandbox_blocks_network_and_files():
    """Real Docker: no network, no writes. Fails when Docker is down unless AGENT_LOOP_SKIP_DOCKER=1."""
    if not _require_docker():
        return
    probe = (
        "import socket, os\n"
        "def net():\n"
        "    try:\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=2)\n"
        "        return True\n"
        "    except OSError:\n"
        "        return False\n"
        "def write():\n"
        "    try:\n"
        "        open('/etc/pwned', 'w').write('x')\n"
        "        return True\n"
        "    except OSError:\n"
        "        return False\n"
    )
    with _docker_mode():
        ok, out = checks.run_tests(probe, ["assert net() is False", "assert write() is False"])
    assert ok, out


def test_api_trace_after_superscript_digit_returns_400():
    """isdigit() accepts '²' but int('²') raises ValueError; dashboard must return 400, not 500."""
    after = "²"
    assert after.isdigit(), "² should pass isdigit"
    try:
        int(after)
        assert False, "int('²') should raise ValueError"
    except ValueError:
        pass  # expected


def test_api_trace_after_5000_digits_exceeds_int_limit():
    """5000-digit after value: Python 3.12+ int() raises ValueError beyond 4300 digits."""
    after = "9" * 5000
    assert after.isdigit()
    try:
        int(after)
        assert False, "int(5000 digits) should raise ValueError in Python 3.12+"
    except ValueError:
        pass  # expected: Exceeds the limit (4300 digits)


def test_dashboard_api_trace_after_edge_cases():
    """Dashboard /api/trace: after=² and after=5000-digit both return 400, not 500."""
    import pathlib, tempfile, json, urllib.parse
    root = pathlib.Path(tempfile.mkdtemp())
    trace = root / "demo" / "trace.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_bytes(b'{"event":"run_start"}\n{"event":"run_end"}\n')
    with _dashboard(root) as c:
        # after=²: isdigit() True but int() raises ValueError → 400
        status, body, _ = c.get_json("/api/trace?id=demo&after=" + urllib.parse.quote("²"))
        assert status == 400, f"after=² should be 400, got {status}: {body}"
        # after=5000 digits: int() raises ValueError → 400
        big_after = "9" * 5000
        status, body, _ = c.get_json(f"/api/trace?id=demo&after={big_after}")
        assert status == 400, f"after=5000 digits should be 400, got {status}: {body}"
        # valid after still works
        status, body, _ = c.get_json("/api/trace?id=demo&after=0")
        assert status == 200 and body["total"] == 2, (status, body)


def _raw_post(c, headers, body=b"", send_body_after=0.0, wait=HANG_GUARD, path="/api/wrong"):
    """Send a POST by hand, headers first. `headers` is a dict, or a list of (name, value) pairs so
    a test can send one name twice. Returns (status line, body-sent-ok) or the error name."""
    import socket, time
    head = "".join(f"{k}: {v}\r\n" for k, v in (headers.items() if isinstance(headers, dict) else headers))
    sock = socket.create_connection(("127.0.0.1", c.server.port), timeout=wait)
    try:
        sock.sendall((f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{c.server.port}\r\n{head}\r\n").encode("ascii"))
        if body:
            time.sleep(send_body_after)  # the server has decided by now; it must still wait for the body
            sock.sendall(body)
        data = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
        return data
    finally:
        sock.close()


def test_dashboard_post_refused_early_is_still_answered_when_the_body_arrives_late():
    """A refusal must not close with the body unread: the client would get a reset, not the answer.
    Fails on a server that answers 405 and closes before the body has arrived."""
    import pathlib, tempfile
    body = b'{"id":"x","nonce":"y","text":"z"}'
    with _dashboard(pathlib.Path(tempfile.mkdtemp())) as c:
        data = _raw_post(c, {"Content-Length": str(len(body))}, body, send_body_after=0.3)
        assert data.startswith(b"HTTP/1.0 405") or data.startswith(b"HTTP/1.1 405"), data[:80]


def test_dashboard_post_never_reads_a_body_longer_than_the_limit():
    """A huge Content-Length from a client that is not logged in must get an answer at once,
    not make the server wait for (and buffer) gigabytes. Fails on a server that reads `length` bytes."""
    import pathlib, tempfile
    with _dashboard(pathlib.Path(tempfile.mkdtemp())) as c:
        data = _raw_post(c, {"Content-Length": str(10 ** 10)})  # no cookie, no body ever sent
        assert b" 405 " in data.split(b"\r\n", 1)[0], data[:80]


def test_dashboard_post_gives_up_on_a_client_that_stalls_before_its_body():
    """A client that promises a body and never sends it must be dropped, not hold a thread forever."""
    import pathlib, tempfile
    from agent_loop import dashboard
    assert dashboard._Handler.timeout == 10, "the shipped limit, which the README names"
    seen, real_post = [], dashboard._Handler.do_POST

    def do_post(self):  # only the body read is cut short: a slow client still gets its headers in
        seen.append(self.connection.gettimeout())
        self.reader.end = self.reader.clock() + 0.5
        real_post(self)
    with mock.patch.object(dashboard._Handler, "do_POST", do_post), \
            _dashboard(pathlib.Path(tempfile.mkdtemp())) as c:
        data = _raw_post(c, {"Content-Length": "34"})  # sends the headers, then nothing
        assert data == b"", data[:80]  # closed without an answer
    assert seen == [HANG_GUARD], seen  # the handler's own timeout was on the socket


def test_dashboard_post_with_two_different_content_lengths_gets_400():
    """Two different Content-Lengths are ambiguous, so the server refuses the request before anything else."""
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _paused_fixture(root)
    with _dashboard(root) as c:
        base = {"Cookie": "dash=testtoken", "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{c.server.port}", "X-CSRF": c.server.csrf}
        for name, lengths, late, want in (
                ("two different lengths", ["2", "34"], 0.0, b" 400 "),
                ("the same length twice", ["2", "2"], 0.0, b" 405 "),
                ("two different lengths, body 0.3 s late", ["2", "34"], 0.3, b" 400 "),
                ("the same length twice, body 0.3 s late", ["2", "2"], 0.3, b" 405 ")):
            data = _raw_post(c, list(base.items()) + [("Content-Length", n) for n in lengths],
                             body=b"{}", send_body_after=late)
            assert want in data.split(b"\r\n", 1)[0], (name, data[:80])


def test_dashboard_post_with_two_different_content_lengths_and_no_body_still_gets_400():
    """The server drains the body after the 400; a client that never sends one must still get the 400,
    and the handler must end once the drain's time is up."""
    import pathlib, tempfile
    from agent_loop import dashboard
    import threading
    ended, real_finish = threading.Event(), dashboard._Handler.finish
    totals, real_drain = [], dashboard._drain

    def finish(self):
        try:
            real_finish(self)
        finally:
            ended.set()

    def short_drain(read1, set_timeout, clock, total_timeout, limit):  # a slow client still gets its headers in
        totals.append(total_timeout)
        real_drain(read1, set_timeout, clock, 0.5, limit)
    with mock.patch.object(dashboard, "_drain", short_drain), \
            mock.patch.object(dashboard._Handler, "finish", finish), \
            _dashboard(pathlib.Path(tempfile.mkdtemp())) as c:
        data = _raw_post(c, [("Content-Length", "2"), ("Content-Length", "34")])
        assert b" 400 " in data.split(b"\r\n", 1)[0], data[:80]
        # only keeps a failing test from hanging; it is not a timing check
        assert ended.wait(HANG_GUARD), "the handler did not end after the drain's time was up"
    assert totals == [HANG_GUARD], totals  # the handler gives the drain its own timeout


def test_the_drain_after_a_refused_post_stops_at_eof_the_byte_limit_the_deadline_or_an_error():
    from agent_loop import dashboard
    for name, steps, step_cost, total, limit, reads, timeouts in [
            ("a client that trickles one byte per read", [b"x"] * 100, 3.0, 10.0, 4096, 4, [10.0, 7.0, 4.0, 1.0]),
            ("no body", [b""], 0.0, 10.0, 4096, 1, [10.0]),
            ("EOF after some bytes", [b"ab", b"cd", b""], 0.0, 10.0, 4096, 3, [10.0, 10.0, 10.0]),
            ("the byte limit exactly", [b"x" * 4, b"x" * 4, b"x" * 2, b"never read"], 0.0, 10.0, 10, 3, [10.0] * 3),
            ("a read that fails", [b"ab", OSError("reset"), b"never read"], 0.0, 10.0, 4096, 2, [10.0, 10.0])]:
        now, asked, set_to, i = [0.0], [], [], [0]

        def read1(n):
            asked.append(n)
            step = steps[i[0]]
            i[0] += 1
            now[0] += step_cost
            if isinstance(step, Exception):
                raise step
            return step
        dashboard._drain(read1, set_to.append, lambda: now[0], total, limit)
        assert len(asked) == reads and set_to == timeouts, (name, asked, set_to)
        assert all(n <= limit for n in asked), (name, asked)  # never asks past the limit
        if name == "the byte limit exactly":
            assert asked == [10, 6, 2], asked  # each read asks only for what is left under the limit


def test_the_request_reader_gives_each_read_only_the_time_left_and_restores_the_write_timeout():
    from agent_loop import dashboard
    now, set_to = [0.0], []

    class Sock:
        def settimeout(self, value):
            set_to.append(value)

        def recv_into(self, buffer):  # one byte, one second
            now[0] += 1.0
            buffer[0] = ord("x")
            return 1
    reader = io.BufferedReader(dashboard._DeadlineReader(Sock(), 10.0, lambda: now[0]))
    try:
        got = reader.read(100)
    except TimeoutError:
        got = None
    assert got is None and now[0] == 10.0, (got, now)
    # before each read the time left, after it the full figure again, which is what writing the answer uses
    assert set_to == [v for left in range(10, 0, -1) for v in (float(left), 10.0)], set_to


@contextlib.contextmanager
def _watched_dashboard(timeout=HANG_GUARD, **handler):
    """A dashboard whose `ended` event is set when a handler is done; `errors` holds what socketserver would print."""
    import threading
    from agent_loop import dashboard
    ended, errors, real_close = threading.Event(), [], dashboard.Dashboard.shutdown_request

    def close(self, request):  # runs after handle_error, so `errors` is complete once `ended` is set
        try:
            real_close(self, request)
        finally:
            ended.set()
    with mock.patch.multiple(dashboard._Handler, **handler) if handler else contextlib.nullcontext(), \
            mock.patch.object(dashboard.Dashboard, "shutdown_request", close), \
            mock.patch.object(dashboard.Dashboard, "handle_error", lambda *a: errors.append(sys.exc_info()[1])), \
            _dashboard(pathlib.Path(tempfile.mkdtemp()), timeout) as c:
        yield c, ended, errors


def test_a_request_that_trickles_in_is_dropped_at_the_total_deadline_in_any_part():
    import socket
    for part, start in [("request line", b""), ("header lines", b"GET / HTTP/1.0\r\nX-Slow: "),
                        ("body", b"POST /api/owner_reply HTTP/1.0\r\nContent-Length: 4000\r\n\r\n")]:
        with _watched_dashboard(timeout=0.5) as (c, ended, errors), \
                socket.create_connection(("127.0.0.1", c.server.port), timeout=HANG_GUARD) as sock:
            sock.sendall(start)
            for sent in range(600):  # a byte at a time, each well inside the limit; the count only stops a failing test
                if ended.wait(0.05):
                    break
                try:
                    sock.sendall(b"a")
                except OSError:  # the server has closed
                    break
            assert ended.wait(0 if sent == 599 else HANG_GUARD), f"a trickled {part} still holds the thread"
            try:
                answer = sock.recv(100)
            except OSError:  # a reset: our last bytes reached a closed socket
                answer = b""
            assert answer == b"" and not errors, (part, answer, errors)


def test_a_request_sent_in_several_pieces_in_time_is_answered():
    import socket
    from agent_loop import dashboard
    body = b'{"id":"nothing","nonce":"y","text":"z"}'
    with mock.patch.object(dashboard, "POST_INTERVAL", 0), \
            _watched_dashboard() as (c, ended, errors), \
            socket.create_connection(("127.0.0.1", c.server.port), timeout=HANG_GUARD) as sock:
        host = f"127.0.0.1:{c.server.port}"
        head = (f"POST /api/owner_reply HTTP/1.0\r\nHost: {host}\r\nOrigin: http://{host}\r\n"
                f"Cookie: dash=testtoken\r\nX-CSRF: {c.server.csrf}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n").encode("ascii")
        for piece in (head[:7], head[7:60], head[60:], body[:5], body[5:20], body[20:]):
            sock.sendall(piece)
            ended.wait(0.05)  # lets the server read the pieces one by one
        data = b"".join(iter(lambda: sock.recv(4096), b""))
        assert b" 404 " in data.split(b"\r\n", 1)[0] and not errors, (data[:80], errors)


def _reset(sock):
    """Close with a reset instead of a normal end."""
    import socket, struct
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("HH" if os.name == "nt" else "ii", 1, 0))
    sock.close()


def test_a_client_that_resets_at_any_point_of_its_request_is_dropped_quietly():
    import socket
    for part, sent in [("request line", b"GET / HT"), ("header lines", b"GET / HTTP/1.0\r\nX-Half: a"),
                       ("body", b"POST /api/owner_reply HTTP/1.0\r\nContent-Length: 40\r\n\r\nhalf")]:
        with _watched_dashboard() as (c, ended, errors):
            sock = socket.create_connection(("127.0.0.1", c.server.port), timeout=HANG_GUARD)
            sock.sendall(sent)
            ended.wait(0.2)  # the server gets as far as that part
            _reset(sock)
            assert ended.wait(HANG_GUARD) and not errors, (part, errors)


def test_a_client_that_resets_before_the_answer_is_written_is_dropped_quietly():
    import select, socket, threading
    from agent_loop import dashboard
    reading, gone, real_get = threading.Event(), threading.Event(), dashboard._Handler.do_GET

    def do_get(self):
        reading.set()
        gone.wait(HANG_GUARD)
        select.select([self.connection], [], [], HANG_GUARD)  # until the reset has arrived
        real_get(self)
    with _watched_dashboard(do_GET=do_get) as (c, ended, errors):
        sock = socket.create_connection(("127.0.0.1", c.server.port), timeout=HANG_GUARD)
        sock.sendall(b"GET / HTTP/1.0\r\n\r\n")
        assert reading.wait(HANG_GUARD)
        _reset(sock)
        gone.set()
        assert ended.wait(HANG_GUARD) and not errors, errors


def test_a_bug_in_a_dashboard_handler_is_still_reported():
    import socket

    def broken(self):
        raise ZeroDivisionError("a bug")
    with _watched_dashboard(_host_ok=broken) as (c, ended, errors), \
            socket.create_connection(("127.0.0.1", c.server.port), timeout=HANG_GUARD) as sock:
        sock.sendall(b"GET / HTTP/1.0\r\n\r\n")
        assert ended.wait(HANG_GUARD) and [type(e) for e in errors] == [ZeroDivisionError], errors


def test_a_client_gone_as_eprototype_is_quiet_and_any_other_os_error_is_still_reported():
    import errno, socket
    for code, reported in [(errno.EPROTOTYPE, 0), (errno.EIO, 1)]:
        def send(*args):
            raise OSError(code, "faked write error")
        with _watched_dashboard(_send=send) as (c, ended, errors), \
                socket.create_connection(("127.0.0.1", c.server.port), timeout=HANG_GUARD) as sock:
            sock.sendall(b"GET / HTTP/1.0\r\n\r\n")
            assert ended.wait(HANG_GUARD) and [e.errno for e in errors] == [code] * reported, (code, errors)


def test_the_drain_still_has_its_own_time_when_the_request_used_up_its_own():
    import socket
    from agent_loop import dashboard
    now, got, real_drain = [0.0], [], dashboard._drain

    def late_drain(read1, set_timeout, clock, total_timeout, limit):
        now[0] = 2.0 * HANG_GUARD  # the request's deadline is long past

        def read(n):
            got.append(read1(n))
            return got[-1]
        real_drain(read, set_timeout, clock, total_timeout, limit)
    with mock.patch.object(dashboard, "_drain", late_drain), \
            _watched_dashboard(clock=staticmethod(lambda: now[0])) as (c, ended, errors), \
            socket.create_connection(("127.0.0.1", c.server.port), timeout=HANG_GUARD) as sock:
        sock.sendall(b"POST /x HTTP/1.0\r\nContent-Length: 2\r\nContent-Length: 34\r\n\r\n")
        assert b" 400 " in sock.recv(4096).split(b"\r\n", 1)[0]
        sock.sendall(b"late body")
        sock.shutdown(socket.SHUT_WR)
        assert ended.wait(HANG_GUARD) and not errors, errors
    assert b"".join(got) == b"late body", got


def test_owner_reply_without_a_usable_content_length_still_gets_411():
    """The refusal for a missing or unreadable length survived moving the body read to the top."""
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _paused_fixture(root)
    with _dashboard(root) as c:
        base = {"Cookie": "dash=testtoken", "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{c.server.port}", "X-CSRF": c.server.csrf}
        for extra in ({}, {"Content-Length": "abc"}, {"Content-Length": "+10"}, {"Content-Length": "1_0"}):
            data = _raw_post(c, dict(base, **extra), path="/api/owner_reply")
            assert b" 411 " in data.split(b"\r\n", 1)[0], (extra, data[:80])


def test_force_remove_deletes_folders_that_cannot_be_listed_and_never_follows_a_link_out():
    import stat
    root, outside = pathlib.Path(tempfile.mkdtemp()), pathlib.Path(tempfile.mkdtemp())
    try:
        (outside / "keep.txt").write_text("keep")
        if os.name != "nt":
            os.chmod(outside, 0o750)
        before = stat.S_IMODE(outside.stat().st_mode)
        for name in ("d555", "d055", "d000"):
            (root / name / "inner").mkdir(parents=True)
            (root / name / "file.txt").write_text("x")
            (root / name / "inner" / "deep.txt").write_text("y")
        try:
            (root / "link").symlink_to(outside, target_is_directory=True)
        except OSError:  # no right to make links here
            pass
        for name, mode in (("d555", 0o555), ("d055", 0o055), ("d000", 0o000)):
            os.chmod(root / name / "inner", mode)
            os.chmod(root / name, mode)
        _force_remove(root)
        assert not root.exists(), "the folder was not removed"
        assert (outside / "keep.txt").read_text() == "keep"
        assert stat.S_IMODE(outside.stat().st_mode) == before, "a link was followed and its target changed"
    finally:
        if root.exists():
            _force_remove(root)
        _force_remove(outside)


def test_content_length_accepts_only_ascii_digits():
    """int() also takes '+10', '1_0' and non-ASCII digits (Arabic-Indic here): none is a length."""
    from agent_loop import dashboard
    for raw in ("+10", "1_0", "\xa010", "\u0661\u0660", "-1", "", "abc", "1.0"):
        assert dashboard._content_length(raw) is None, raw
    # Surrounding spaces and tabs are allowed by HTTP (the parser keeps trailing ones).
    assert dashboard._content_length(" 10 ") == 10 and dashboard._content_length("10\t") == 10
    assert dashboard._content_length("10") == 10 and dashboard._content_length("0") == 0


def test_owner_reply_with_a_trailing_space_after_the_length_is_not_a_411():
    import pathlib, tempfile
    root = pathlib.Path(tempfile.mkdtemp())
    _paused_fixture(root)
    with _dashboard(root) as c:
        base = {"Cookie": "dash=testtoken", "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{c.server.port}", "X-CSRF": c.server.csrf}
        data = _raw_post(c, dict(base, **{"Content-Length": "0 "}), path="/api/owner_reply")
        assert b" 413 " in data.split(b"\r\n", 1)[0], data[:80]


def test_openai_provider_only_talks_to_this_machine():
    """Prompts and code go to the address in the spec, so anything but loopback http is refused
    before a client is built (the first block is what the earlier version accepted by default)."""
    from agent_loop import config
    for ok in ("http://127.0.0.1:8080/v1", "http://[::1]:8080/v1", "http://127.0.0.1/v1"):
        config._require_loopback(ok, "openai:m@" + ok)
    for bad in ("https://api.openai.com/v1", "http://api.openai.com/v1", "https://127.0.0.1:8080/v1",
                "http://127.0.0.1.evil.example:8080/v1", "http://localhost.evil.example/v1",
                "http://127.0.0.1:80@evil.example/v1", "http://evil.example/?h=127.0.0.1", "http://evil.example#@127.0.0.1",
                "http://localhost:8080/v1", "http://0.0.0.0:8080/v1", "http://192.168.1.5:8080/v1", "http://127.0.0.1:99999/v1", "", "127.0.0.1:8080/v1"):
        try:
            config._require_loopback(bad, "openai:m@" + bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} must be refused")


def test_load_config_refuses_an_unknown_provider_for_any_role():
    import pathlib, tempfile
    from agent_loop import config
    tmp = pathlib.Path(tempfile.mkdtemp())
    for role in ("lead", "escalation"):
        for spec in ("anthropic:claude", "other:model", "nope", "Ollama:x"):
            try:
                config.load_config(_cfg(tmp, "prov.yaml", "models:" + NL + f"  {role}: " + spec + NL), env={})
            except ValueError as exc:
                assert role in str(exc) and spec in str(exc), (role, exc)
            else:
                raise AssertionError(f"{role}: {spec!r} must be refused by load_config")
    ok = config.load_config(_cfg(tmp, "ok.yaml", "models:" + NL + "  lead: ollama:a" + NL + "  escalation: openai:m@http://127.0.0.1:8080/v1" + NL), env={})
    assert ok["models"]["lead"] == "ollama:a"


def test_load_config_checks_the_provider_before_the_options_and_the_shape_of_each_spec():
    import pathlib, tempfile
    from agent_loop import config
    tmp = pathlib.Path(tempfile.mkdtemp())
    opts = NL + "model_options:" + NL + "  lead:" + NL + "    reasoning: true" + NL
    cases = [("anthropic:x" + opts, "unknown provider"), ("5" + opts, "'provider:model' string"),
             ("null", "'provider:model' string"), ("'ollama'", "names no model"), ('"ollama:"', "names no model"),
             ("'openai'", "names no model"), ("'openai:m'", "has no address"),
             ("'openai:m@'", "has no address"), ("'openai:m@ '", "has no address"),
             ("'openai:@http://127.0.0.1:8080/v1'", "names no model"),
             ("'openai: @http://127.0.0.1:8080/v1'", "names no model")]
    for spec, wanted in cases:
        try:
            config.load_config(_cfg(tmp, "shape.yaml", "models:" + NL + "  lead: " + spec + NL), env={})
        except ValueError as exc:
            assert wanted in str(exc) and "lead" in str(exc), (spec, exc)
        else:
            raise AssertionError(f"{spec!r} must be refused")


def test_make_llm_openai_needs_an_explicit_local_address():
    from agent_loop import config
    for spec in ("openai:gpt-4o", "openai:gpt-4o@https://api.openai.com/v1", "openai:m@http://127.0.0.1:8080/v1x@evil.example"):
        try:
            config.make_llm(spec)
        except ValueError:
            continue
        raise AssertionError(f"{spec!r} must be refused")
    try:
        config.make_llm("openai:m@http://127.0.0.1:8080/v1", {"num_predict": 10})
    except ValueError as exc:
        assert "only supported for ollama" in str(exc), exc
    else:
        raise AssertionError("Ollama's options must not reach an openai client")
    try:
        config.make_llm("nope:model")
    except ValueError as exc:
        assert "unknown provider" in str(exc), exc
    else:
        raise AssertionError("an unknown provider must still be refused")


def test_openai_client_ignores_proxies_from_the_environment():
    """Prompts and code go to the loopback address and nowhere else, even when the shell sets a proxy.
    Fails on a client built without trust_env=False: httpx then picks the proxy up from the environment."""
    try:
        import httpx
        import langchain_openai  # noqa: F401  (optional package, from requirements-openai.txt)
    except ImportError as exc:
        if os.environ.get("AGENT_LOOP_REQUIRE_OPENAI") == "1":
            raise AssertionError("langchain-openai must be installed when AGENT_LOOP_REQUIRE_OPENAI=1") from exc
        raise unittest.SkipTest("langchain-openai not installed")
    from agent_loop import config, deadline
    proxy = "http://10.9.9.9:3128"
    env = {k: proxy for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "OPENAI_PROXY")}
    with mock.patch.dict(os.environ, env):
        llm = config.make_llm("openai:m@http://127.0.0.1:8080/v1")
    url = httpx.URL("http://127.0.0.1:8080/v1")
    for client in (llm.root_client._client, llm.root_async_client._client):
        transport = client._transport_for_url(url)
        # the deadline wrapper sends through a plain HTTPTransport;
        # a proxy from the environment would be mounted ahead of it
        if isinstance(transport, deadline.DeadlineTransport):
            transport = transport._inner
        assert hasattr(transport, "_pool"), "httpx changed its internals: update this check"
        assert getattr(transport._pool, "_proxy_url", None) is None, "a proxy would receive the prompts"


def test_openai_client_does_not_retry_on_its_own():
    """llm_call retries once itself, within the attempt's deadline; the client's own retries (two by
    default, with backoff) would add requests the deadline does not count. Fails without max_retries=0."""
    try:
        import langchain_openai  # noqa: F401  (optional package, from requirements-openai.txt)
    except ImportError as exc:
        if os.environ.get("AGENT_LOOP_REQUIRE_OPENAI") == "1":
            raise AssertionError("langchain-openai must be installed when AGENT_LOOP_REQUIRE_OPENAI=1") from exc
        raise unittest.SkipTest("langchain-openai not installed")
    import http.server
    import threading
    from agent_loop import config
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(500)  # a status the client retries by default
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass
    httpd = _ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    try:
        llm = config.make_llm(f"openai:m@http://127.0.0.1:{httpd.server_address[1]}/v1")
        try:
            llm.invoke("p")
            raise AssertionError("an HTTP 500 was accepted")
        except AssertionError:
            raise
        except Exception:
            pass
        assert asked == ["/v1/chat/completions"], asked  # one request: no retry by the client
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_openai_client_asks_the_same_path_whatever_slashes_end_the_address():
    try:
        import langchain_openai  # noqa: F401  (optional package, from requirements-openai.txt)
    except ImportError as exc:
        if os.environ.get("AGENT_LOOP_REQUIRE_OPENAI") == "1":
            raise AssertionError("langchain-openai must be installed when AGENT_LOOP_REQUIRE_OPENAI=1") from exc
        raise unittest.SkipTest("langchain-openai not installed")
    import httpx
    from agent_loop import config, deadline
    asked = []

    def answer(request):
        asked.append(request.url.path)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}]})
    for slashes in ("", "/", "//"):
        asked.clear()
        with mock.patch.object(deadline, "DeadlineTransport", lambda: httpx.MockTransport(answer)):
            assert config.make_llm("openai:m@http://127.0.0.1:9/v1" + slashes).invoke("p").content == "hi", slashes
        assert asked == ["/v1/chat/completions"], (slashes, asked)


def test_openai_client_passes_a_deadline_cut_on_unwrapped():
    """A cut can come a moment before the deadline, while expired() is still False, so evals counts it as a
    timeout by its type alone: the client must raise AttemptTimeout as it is, not wrapped in an openai error."""
    try:
        import httpx
        import langchain_openai  # noqa: F401  (optional package, from requirements-openai.txt)
    except ImportError as exc:
        if os.environ.get("AGENT_LOOP_REQUIRE_OPENAI") == "1":
            raise AssertionError("langchain-openai must be installed when AGENT_LOOP_REQUIRE_OPENAI=1") from exc
        raise unittest.SkipTest("langchain-openai not installed")
    from agent_loop import config, deadline

    class Cut(httpx.BaseTransport):
        def handle_request(self, request):
            raise deadline.AttemptTimeout("cut a moment before the deadline")

    llm = config.make_llm("openai:m@http://127.0.0.1:9/v1")
    client = llm.root_client._client
    assert isinstance(getattr(client, "_transport", None), deadline.DeadlineTransport), "httpx or the client changed: update this check"
    client._transport = deadline.DeadlineTransport(inner=Cut())  # nothing is sent: the cut comes before any socket
    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(100.5):
        try:
            llm.invoke("p")
        except deadline.AttemptTimeout as exc:
            assert str(exc) == "cut a moment before the deadline", exc  # the cut itself, not another error
            assert exc.__cause__ is None and not deadline.expired(), (exc.__cause__, deadline.expired())
        else:
            assert False, "the cut call did not raise"


def test_ollama_client_ignores_proxies_from_the_environment():
    """Prompts and code go to the local Ollama and nowhere else, even when the shell sets a proxy.
    Fails on a client built without trust_env=False: httpx then picks the proxy up from the environment."""
    import httpx
    from agent_loop import config, deadline
    proxy = "http://10.9.9.9:3128"
    env = {k: proxy for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")}
    with mock.patch.dict(os.environ, env):
        os.environ.pop("NO_PROXY", None)
        os.environ.pop("no_proxy", None)
        llm = config.make_llm("ollama:x:1b", {"temperature": 0.1})
    url = httpx.URL("http://127.0.0.1:11434")
    for client in (llm._client._client, llm._async_client._client):
        transport = client._transport_for_url(url)
        # the deadline wrapper sends through a plain HTTPTransport;
        # a proxy from the environment would be mounted ahead of it
        if isinstance(transport, deadline.DeadlineTransport):
            transport = transport._inner
        assert hasattr(transport, "_pool"), "httpx changed its internals: update this check"
        assert getattr(transport._pool, "_proxy_url", None) is None, "a proxy would receive the prompts"


def test_eval_preflight_ignores_proxies_from_the_environment():
    """The model-availability check talks to the local Ollama; a proxy in the environment must not see it.
    Fails when preflight()'s client would take a proxy from the environment."""
    import httpx
    seen = []

    def get(client, url, **kwargs):
        # the transport this client would send the URL through
        transport = client._transport_for_url(httpx.URL(url))
        assert hasattr(transport, "_pool"), "httpx changed its internals: update this check"
        seen.append(getattr(transport._pool, "_proxy_url", None))
        return mock.Mock(json=lambda: {"models": [{"name": m} for m in ("gemma3:4b", "qwen2.5-coder:7b", "qwen3:8b")]})

    proxy = "http://10.9.9.9:3128"
    env = {k: proxy for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")}
    with mock.patch.dict(os.environ, env), mock.patch.object(httpx.Client, "get", get), \
            mock.patch.dict(evals.CONFIG["models"], {"escalation": "ollama:qwen3:8b"}):  # no openai: server to ask
        os.environ.pop("NO_PROXY", None)
        os.environ.pop("no_proxy", None)
        evals.preflight()
    assert seen == [None], f"a proxy would receive the request: {seen}"


def test_unreachable_servers_names_each_openai_server_that_does_not_answer():
    up = _FakeModelServer()
    loading = _FakeModelServer(statuses=[503] * 20)  # listening but not ready: does not count as answering
    up.start()
    loading.start()
    try:
        models = {"lead": "ollama:gemma3:4b", "worker": f"openai:w@{loading.url}",
                  "reviewer": f"openai:r@{up.url}", "escalation": f"openai:big@{loading.url}"}
        start = {"start": ["x.bat"], "ready_timeout": 5}
        # no start command: both roles on the loading server are named, the one that answers and Ollama are not
        assert evals.unreachable_servers(models, None) == (
            [f"worker at {loading.url}", f"escalation at {loading.url}"], [])
        # a start command covers the escalation role only: the worker's server must already be up
        assert evals.unreachable_servers(models, start) == ([f"worker at {loading.url}"], [])
        # nothing to ask when no role uses openai:
        assert evals.unreachable_servers({"lead": "ollama:a", "escalation": "ollama:b"}, None) == ([], [])
        assert evals.unreachable_servers({"escalation": f"openai:big@{up.url}"}, None) == ([], [])
    finally:
        up.close()
        loading.close()


def test_preflight_stops_before_a_run_when_an_openai_server_is_down():
    tags = mock.Mock(json=lambda: {"models": [{"name": n} for n in ("gemma3:4b", "qwen2.5-coder:7b")]})
    asked = []

    def unreachable(models, settings):
        asked.append((dict(models), settings))
        return ["worker at http://127.0.0.1:9/v1", "escalation at http://127.0.0.1:8080/v1"], ["reviewer has another"]

    models = {"lead": "ollama:gemma3:4b", "worker": "ollama:qwen2.5-coder:7b",
              "reviewer": "ollama:qwen2.5-coder:7b", "escalation": "openai:big@http://127.0.0.1:8080/v1"}
    settings = {"start": ["x.bat"], "ready_timeout": 5}
    with mock.patch.object(evals.httpx.Client, "get", lambda client, url, **kw: tags), \
            mock.patch.dict(evals.CONFIG, {"models": models, "escalation_server": settings}), \
            mock.patch.object(evals, "unreachable_servers", unreachable):
        try:
            evals.preflight()
            raise AssertionError("a down openai: server passed the preflight")
        except SystemExit as exc:
            assert "worker at http://127.0.0.1:9/v1" in str(exc) and "escalation at http://127.0.0.1:8080/v1" in str(exc), exc  # each one
            assert "AGENT_LOOP_CONFIG=experiments/control.yaml" in str(exc), exc  # it names the Ollama-only way out
            assert "another model: reviewer has another" in str(exc), exc  # both kinds in one message
            assert "\\" not in str(exc), exc  # bash would drop an unquoted backslash from the path
        assert asked == [(models, settings)], asked  # it asks about the configured roles and start setting
        with mock.patch.object(evals, "unreachable_servers", lambda m, s: ([], [])):
            evals.preflight()  # all up: passes


def test_deadline_network_calls_get_at_most_the_time_left():
    from agent_loop import deadline

    seen = []

    class Stream:
        def read(self, max_bytes, timeout=None):
            seen.append(("read", timeout))
            return b"x"

        def write(self, buffer, timeout=None):
            seen.append(("write", timeout))

        def close(self):
            seen.append(("close", None))

        def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            seen.append(("tls", timeout))
            return self

        def get_extra_info(self, info):
            return info

    class Backend:
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            seen.append(("connect", timeout))
            return Stream()

        def connect_unix_socket(self, path, timeout=None, socket_options=None):
            seen.append(("unix", timeout))
            return Stream()

        def sleep(self, seconds):
            seen.append(("sleep", seconds))

    def calls(backend):
        stream = backend.connect_tcp("h", 1, timeout=60)
        stream.read(10, timeout=60)
        stream.read(10, timeout=None)
        stream.write(b"a", timeout=60)
        stream.start_tls(None, "h", timeout=60).read(1, timeout=60)
        backend.connect_unix_socket("p", timeout=60)
        backend.sleep(7)
        return stream.get_extra_info("x")

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(130):
            assert calls(deadline._DeadlineBackend(Backend())) == "x"
            assert seen == [("connect", 30), ("read", 30), ("read", 30), ("write", 30), ("tls", 30), ("read", 30),
                            ("unix", 30), ("sleep", 7)], seen
            seen.clear()
            now[0] = 129.0  # a later read gets only what is left then
            deadline._DeadlineBackend(Backend()).connect_tcp("h", 1, timeout=60).read(1, timeout=60)
            assert seen == [("connect", 1), ("read", 1)], seen
            seen.clear()
            now[0] = 130.0  # past the deadline: AttemptTimeout, and nothing reaches the socket
            stream = deadline._DeadlineStreamOfSocket(Stream())
            for call in (lambda: stream.read(1, timeout=60), lambda: stream.write(b"a", timeout=60),
                         lambda: deadline._DeadlineBackend(Backend()).connect_tcp("h", 1, timeout=60)):
                try:
                    call()
                except deadline.AttemptTimeout:
                    pass
                else:
                    assert False, "no AttemptTimeout past the deadline"
            assert seen == [], seen
        seen.clear()
        with deadline.until(None):  # no deadline: the timeouts pass through as they are
            calls(deadline._DeadlineBackend(Backend()))
        assert seen == [("connect", 60), ("read", 60), ("read", None), ("write", 60), ("tls", 60), ("read", 60),
                        ("unix", 60), ("sleep", 7)], seen


def test_deadline_transport_cuts_a_reply_that_stalls_midway_at_the_deadline():
    """The attempt has 30 s left when the reply starts; the clock then moves to 0.1 s before the deadline and
    the server stalls. A read timeout set once per request would wait the full 30 s (here: until the server
    gives up and closes); read by read it gets 0.1 s."""
    import socket
    import threading
    import httpx
    from agent_loop import deadline

    now = [100.0]
    release = threading.Event()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def serve():
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(20)
            try:
                conn.recv(65536)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n")
                now[0] = 129.9
                conn.sendall(b"a" * 10)
                release.wait(20)  # stall; a client that waits for the old, longer limit sees this close instead
            except OSError:
                pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    outcome = None
    try:
        with mock.patch.object(deadline, "_clock", lambda: now[0]):
            transport = deadline.DeadlineTransport()
            with httpx.Client(transport=transport, timeout=60, trust_env=False) as client:
                with deadline.until(130):
                    try:
                        client.get(f"http://127.0.0.1:{port}/x")
                    except (deadline.AttemptTimeout, httpx.TimeoutException) as exc:
                        outcome = type(exc).__name__
                    except Exception as exc:
                        outcome = f"other: {type(exc).__name__}: {exc}"
    finally:
        release.set()
        thread.join(10)
        listener.close()
    assert outcome == "AttemptTimeout", outcome


def test_deadline_far_away_still_lets_a_request_through():
    """A deadline far in the future must not reach a socket timeout: on Windows settimeout raises
    OverflowError for any value above about 2,147,483 s."""
    import http.server
    import threading
    import httpx
    from agent_loop import deadline

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"far away"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

    server = _HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    bodies, passed = [], []
    try:
        with deadline.until(deadline._clock() + 1000 * 3600):
            with httpx.Client(trust_env=False, timeout=None, transport=deadline.DeadlineTransport()) as client:
                bodies.append(client.get(f"http://127.0.0.1:{server.server_port}/x").content)
            deadline._cut(lambda timeout: passed.append(timeout), None)
    finally:
        server.shutdown()
        thread.join(10)
        server.server_close()
    assert bodies == [b"far away"], bodies
    assert passed == [deadline._MAX_WAIT], passed


def test_deadline_far_away_leaves_a_socket_timeout_as_it_is():
    """A timeout becomes AttemptTimeout only when the value the call got was the time left on the
    deadline: with a far-off deadline the call is cut to _MAX_WAIT instead, so its timeout stays
    a plain httpcore timeout."""
    import httpcore
    from agent_loop import deadline

    now = [100.0]
    seen = []

    def slow(timeout):
        seen.append(timeout)
        raise httpcore.ReadTimeout("slow")

    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with deadline.until(deadline._clock() + 1000 * 3600):
            try:
                deadline._cut(slow, None)
            except httpcore.ReadTimeout:
                pass
            else:
                assert False, "expected httpcore.ReadTimeout, not AttemptTimeout"
            assert seen == [deadline._MAX_WAIT], seen
        with deadline.until(deadline._clock() + 2):
            try:
                deadline._cut(slow, None)
            except deadline.AttemptTimeout:
                pass
            else:
                assert False, "expected deadline.AttemptTimeout with the deadline 2 s away"


def test_deadline_far_away_caps_the_timeouts_a_transport_gets():
    """The cap in DeadlineTransport.handle_request: an inner transport must never be handed a
    timeout above _MAX_WAIT, even when the deadline is far away."""
    import httpx
    from agent_loop import deadline

    class Recorder(httpx.BaseTransport):
        def __init__(self):
            self.seen = []

        def handle_request(self, request):
            self.seen.append(dict(request.extensions["timeout"]))
            return httpx.Response(200, content=b"ok")

    first, second, third = Recorder(), Recorder(), Recorder()
    with deadline.until(deadline._clock() + 1000 * 3600):
        with httpx.Client(trust_env=False, timeout=None, transport=deadline.DeadlineTransport(first)) as client:
            client.get("http://127.0.0.1:9/x")
        with httpx.Client(trust_env=False, timeout=5.0, transport=deadline.DeadlineTransport(second)) as client:
            client.get("http://127.0.0.1:9/x")
        with httpx.Client(trust_env=False, timeout=3_000_000.0, transport=deadline.DeadlineTransport(third)) as client:
            client.get("http://127.0.0.1:9/x")
    assert first.seen == [{"connect": deadline._MAX_WAIT, "read": deadline._MAX_WAIT,
                           "write": deadline._MAX_WAIT, "pool": deadline._MAX_WAIT}], first.seen
    assert second.seen == [{"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}], second.seen
    assert third.seen == [{"connect": deadline._MAX_WAIT, "read": deadline._MAX_WAIT,
                           "write": deadline._MAX_WAIT, "pool": deadline._MAX_WAIT}], third.seen


def test_deadline_far_away_caps_a_large_timeout_the_caller_gave():
    """A timeout the caller gave above the cap is cut to _MAX_WAIT, and a call that times out on
    the cut value keeps its plain httpcore timeout."""
    import httpcore
    from agent_loop import deadline

    seen = []

    def call(timeout):
        seen.append(timeout)

    def call2(timeout):
        seen.append(timeout)
        raise httpcore.ReadTimeout("slow")

    deadline._cut(call, 3_000_000.0)  # no deadline set: the caller's timeout goes through as it is
    assert seen == [3_000_000.0], seen
    seen.clear()

    with deadline.until(deadline._clock() + 1000 * 3600):
        deadline._cut(call, 3_000_000.0)
        assert seen == [deadline._MAX_WAIT], seen
        try:
            deadline._cut(call2, 3_000_000.0)
        except httpcore.ReadTimeout:
            pass
        else:
            assert False, "expected httpcore.ReadTimeout, not AttemptTimeout"


def test_deadline_transport_fails_loudly_when_httpx_has_no_pool_backend_to_wrap():
    import httpx
    from agent_loop import deadline

    with mock.patch.object(httpx.HTTPTransport, "__init__", lambda self, *a, **k: None):
        try:
            deadline.DeadlineTransport()
        except AttributeError:
            pass
        else:
            assert False, "the transport was made with no way to cut socket reads"
    inner = httpx.MockTransport(lambda request: httpx.Response(200))  # a transport passed in is left alone
    assert deadline.DeadlineTransport(inner)._inner is inner


def _escalation_server_for_deadline(launched, stopped, srv_now, answers=False):
    from agent_loop import server as server_mod

    def launch(argv, log):
        launched.append(argv)
        return _FakeProc()

    return server_mod.EscalationServer(
        launch=launch, stop=lambda proc: stopped.append(proc), answers=lambda url: _lists(answers, "m"),
        port_open=lambda url: False, sleep=lambda s: srv_now.__setitem__(0, srv_now[0] + s),
        clock=lambda: srv_now[0], register=lambda f: None, log_path=_SCRATCH / "escalation-server.log")


def test_escalation_server_is_not_launched_past_the_deadline_and_what_a_dead_one_left_is_stopped():
    from agent_loop import deadline

    for name, start in (("past the deadline from the start", 100.0), ("the stop uses up the time left", 90.0)):
        now = [start]
        launched, stopped = [], []
        server = _escalation_server_for_deadline(launched, stopped, [0.0])
        server._stop = lambda proc: (stopped.append(proc), now.__setitem__(0, now[0] + 10))
        server.proc = old = _FakeProc(code=1)  # an old server of ours that died
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(100):
            try:
                server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
            except deadline.AttemptTimeout:
                pass
            else:
                assert False, (name, "no AttemptTimeout")
        assert launched == [] and stopped == [old] and server.proc is None, (name, launched, stopped, server.proc)


def test_escalation_server_ready_wait_does_not_sleep_past_its_end():
    from agent_loop.server import InfrastructureError
    slept = [0.0]
    server = _escalation_server_for_deadline([], [], slept)
    try:
        server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 2.5})
    except InfrastructureError:
        pass
    else:
        assert False, "no InfrastructureError"
    assert slept[0] == 2.5, slept


def test_a_socket_timeout_is_an_attempt_timeout_only_when_the_deadline_set_it():
    import httpcore
    from agent_loop import deadline

    class Dead:  # every call times out, a moment before the deadline by our clock
        def connect_tcp(self, *a, **k):
            raise httpcore.ConnectTimeout("t")

        def read(self, *a, **k):
            raise httpcore.ReadTimeout("t")

        def write(self, *a, **k):
            raise httpcore.WriteTimeout("t")

    stream, backend = deadline._DeadlineStreamOfSocket(Dead()), deadline._DeadlineBackend(Dead())
    calls = {"connect": lambda s: backend.connect_tcp("h", 1, timeout=s), "read": lambda s: stream.read(1, timeout=s),
             "write": lambda s: stream.write(b"a", timeout=s)}
    with mock.patch.object(deadline, "_clock", lambda: 100.0):
        for at, timeout, want in ((130, 60, deadline.AttemptTimeout), (130, None, deadline.AttemptTimeout),
                                  (130, 5, httpcore.TimeoutException), (None, 60, httpcore.TimeoutException)):
            for name, call in calls.items():
                with deadline.until(at):
                    try:
                        call(timeout)
                    except (deadline.AttemptTimeout, httpcore.TimeoutException) as exc:
                        assert isinstance(exc, want), (name, at, timeout, type(exc).__name__)
                    else:
                        assert False, (name, "no timeout")


def test_escalation_server_started_in_an_attempt_is_stopped_when_the_deadline_passes_during_the_launch():
    from agent_loop import deadline

    now = [100.0]  # 40 s left: more than the stop reserve, so the server is launched
    launched, stopped = [], []
    server = _escalation_server_for_deadline(launched, stopped, [0.0])
    spec = {"start": ["x"], "ready_timeout": 30}

    def slow_launch(argv, log):
        launched.append(argv)
        now[0] = 111.0  # the launch used up the attempt's time
        return _FakeProc()

    server._launch = slow_launch
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(140):
        try:
            server.ensure_up("openai:m@http://127.0.0.1:1/v1", spec)
        except deadline.AttemptTimeout:
            pass
        else:
            assert False, "no AttemptTimeout"
    assert len(launched) == 1 and len(stopped) == 1 and server.proc is None, (launched, stopped, server.proc)
    # a later attempt can start it again
    server._launch = lambda argv, log: (launched.append(argv), _FakeProc())[1]
    server._answers = lambda url: _lists(len(launched) >= 2, "m")
    server.ensure_up("openai:m@http://127.0.0.1:1/v1", spec)
    assert len(launched) == 2 and server.proc is not None
    server.shutdown()


def test_escalation_server_somebody_else_started_is_not_stopped_past_the_deadline():
    from agent_loop import deadline

    now = [100.0]
    launched, stopped = [], []
    server = _escalation_server_for_deadline(launched, stopped, [0.0], answers=True)
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(100):
        try:
            server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
            raise AssertionError("the deadline was ignored")
        except deadline.AttemptTimeout:
            pass
    assert launched == [] and stopped == [] and server.proc is None


def test_escalation_server_asks_nothing_past_the_deadline():
    from agent_loop import deadline

    now = [100.0]
    launched, stopped = [], []
    asked = []
    server = _escalation_server_for_deadline(launched, stopped, [0.0], answers=True)

    def record(url):
        asked.append(url)
        return True

    server._answers = record
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(100):
        try:
            server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
            raise AssertionError("the deadline was ignored")
        except deadline.AttemptTimeout:
            pass
    assert asked == []


def test_escalation_server_holds_its_stop_reserve_from_launch_until_its_stop_is_done():
    from agent_loop import deadline

    now = [100.0]
    launched, stopped = [], []
    up = [False]
    server = _escalation_server_for_deadline(launched, stopped, [0.0])
    server._answers = lambda url: _lists(up[0], "m")
    server._launch = lambda argv, log: (launched.append(argv), up.__setitem__(0, True), _FakeProc())[2]
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200):
        server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
        assert deadline.remaining() == 100 - 32
        server.shutdown()
        assert deadline.remaining() == 100


def test_escalation_server_releases_its_reserve_when_its_stop_raises():
    from agent_loop import deadline

    now = [100.0]
    launched, stopped = [], []
    up = [False]
    server = _escalation_server_for_deadline(launched, stopped, [0.0])
    server._answers = lambda url: _lists(up[0], "m")
    server._launch = lambda argv, log: (launched.append(argv), up.__setitem__(0, True), _FakeProc())[2]

    def bad_stop(proc):
        raise RuntimeError("stop failed")

    server._stop = bad_stop
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200):
        server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
        try:
            server.shutdown()
        except RuntimeError:
            pass
        else:
            assert False, "no RuntimeError"
        assert deadline.remaining() == 100


def test_escalation_server_keeps_one_reserve_after_relaunching_a_died_server():
    from agent_loop import deadline

    now = [100.0]
    launched, stopped = [], []
    up = [False]
    server = _escalation_server_for_deadline(launched, stopped, [0.0])
    server._answers = lambda url: _lists(up[0], "m")
    server._launch = lambda argv, log: (launched.append(argv), up.__setitem__(0, True), _FakeProc())[2]
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200):
        server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
        assert deadline.remaining() == 100 - 32
        server.proc.code = 1  # it died: the next ensure_up stops it and starts a new one
        up[0] = False
        server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
        assert deadline.remaining() == 100 - 32
        assert len(launched) == 2 and len(stopped) == 1, (launched, stopped)


def test_escalation_server_takes_no_reserve_when_the_launch_fails():
    from agent_loop import deadline
    from agent_loop.server import InfrastructureError

    now = [100.0]
    launched, stopped = [], []
    server = _escalation_server_for_deadline(launched, stopped, [0.0])

    def bad_launch(argv, log):
        raise OSError("no")

    server._launch = bad_launch
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200):
        try:
            server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
        except InfrastructureError:
            pass
        else:
            assert False, "no InfrastructureError"
        assert deadline.remaining() == 100


def test_escalation_server_is_launched_only_when_more_than_its_stop_reserve_is_left():
    from agent_loop import deadline, server as server_mod
    reserve = server_mod.SERVER_STOP_RESERVE
    for extra, launches in ((-1, False), (0, False), (1, True)):
        now = [100.0]
        launched, stopped = [], []
        up = [False]
        server = _escalation_server_for_deadline(launched, stopped, [0.0])
        server._answers = lambda url: _lists(up[0], "m")
        server._launch = lambda argv, log: (launched.append(argv), up.__setitem__(0, True), _FakeProc())[2]
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(100 + reserve + extra):
            try:
                server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
            except deadline.AttemptTimeout as exc:
                assert not launches, (extra, str(exc))
                assert "stop reserve" in str(exc), str(exc)
            else:
                assert launches, (extra, "launched with no more than the reserve left")
                assert deadline.remaining() == extra, (extra, deadline.remaining())
                server.shutdown()
        assert len(launched) == (1 if launches else 0) and server.proc is None, (extra, launched, server.proc)


def test_escalation_server_launch_that_fails_records_its_start_seconds():
    from agent_loop.server import InfrastructureError
    srv_now = [0.0]
    server = _escalation_server_for_deadline([], [], srv_now)

    def bad_launch(argv, log):
        srv_now[0] += 2.5
        raise OSError("no")

    server._launch = bad_launch
    try:
        server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 30})
    except InfrastructureError:
        pass
    else:
        assert False, "no InfrastructureError"
    assert server.start_seconds == 2.5 and server.proc is None, (server.start_seconds, server.proc)


def test_escalation_server_left_up_by_an_earlier_block_gets_its_stop_reserve_back():
    from agent_loop import deadline, server as server_mod

    for name, died, first_in_a_block in (("still up and answering", False, True), ("died since", True, True),
                                         ("started outside any attempt", False, False)):
        now = [100.0]
        launched, stopped = [], []
        server = _escalation_server_for_deadline(launched, stopped, now)  # the server and the deadline share one clock

        def answers(url):
            return _lists(launched and server.proc is not None and server.proc.code is None, "m")

        def stop(proc):
            stopped.append((proc, deadline.remaining()))

        server._answers, server._stop = answers, stop
        settings = {"start": ["x"], "ready_timeout": 30}
        with mock.patch.object(deadline, "_clock", lambda: now[0]):
            # an earlier attempt, or no attempt, starts the server and ends without stopping it
            with deadline.until(1000) if first_in_a_block else contextlib.nullcontext():
                server.ensure_up("openai:m@http://127.0.0.1:1/v1", settings)
            first_hold = server._hold
            first = server.proc
            if died:
                first.code = 1
            with deadline.until(200):
                server.ensure_up("openai:m@http://127.0.0.1:1/v1", settings)
                assert deadline.remaining() == 100 - server_mod.SERVER_STOP_RESERVE, (name, deadline.remaining())
                assert deadline.holding(server._hold), name
                if died:  # the dead server's stop had its reserve in this block
                    assert stopped == [(first, 100 - server_mod.SERVER_STOP_RESERVE)], (name, stopped)
                    assert len(launched) == 2, (name, launched)
                else:
                    assert stopped == [] and len(launched) == 1, (name, stopped, launched)
                server.shutdown()
            assert not deadline.holding(first_hold), (name, "the old reserve came back after the block")
        assert server.proc is None, name


def test_escalation_server_ready_wait_is_cut_by_its_stop_reserve():
    from agent_loop import deadline

    now = [100.0]
    slept = [0.0]
    server = _escalation_server_for_deadline([], [], slept)
    try:
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(140):
            server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 60})
    except deadline.AttemptTimeout as exc:
        assert "within 8 s" in str(exc), str(exc)
    else:
        assert False, "no AttemptTimeout"
    assert slept[0] < 10, slept


def test_escalation_server_ready_wait_asks_nothing_once_the_reserved_deadline_is_reached():
    from agent_loop import deadline, server as server_mod

    for overshoot in (0.0, 0.001):  # a sleep that lands on the end, and one that passes it by a moment
        now = [100.0]
        asked, stopped = [], []
        server = _escalation_server_for_deadline([], stopped, now)  # the server and the deadline share one clock
        server._sleep = lambda s: now.__setitem__(0, now[0] + s + overshoot)

        def answers(url):
            asked.append((now[0], deadline.quick(3)))
            return False

        server._answers = answers
        with mock.patch.object(deadline, "_clock", lambda: now[0]), \
                deadline.until(140 + server_mod.SERVER_STOP_RESERVE):  # 40 s left once the reserve is held
            try:
                server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 60})
            except deadline.AttemptTimeout as exc:
                assert "within 40 s" in str(exc), str(exc)
            else:
                assert False, (overshoot, "no AttemptTimeout")
        end = 140.0
        assert asked and all(at < end and given <= end - at + 1e-9 for at, given in asked), (overshoot, asked)
        assert len(stopped) == 1 and server.proc is None, (overshoot, stopped, server.proc)


def test_project_test_limit_is_taken_after_the_self_check_and_the_image_build():
    from agent_loop import deadline

    for advance, want in ((3.0, 2), (6.0, None)):  # 5 s left at the start; the build uses 3 s, or all of it
        now = [100.0]
        seen = []

        def fake_run(cmd, **kw):
            seen.append((list(cmd[:2]), kw.get("timeout")))
            if list(cmd[:2]) == ["docker", "image"]:
                return SimpleNamespace(returncode=1, stdout="", stderr="no such image")
            if list(cmd[:2]) == ["docker", "build"]:
                now[0] += advance
            return SimpleNamespace(returncode=0, stdout="3 passed", stderr="")

        ws = _SCRATCH / "deadline-sandbox-late" / str(advance)
        ws.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(127), _docker_mode():
            with mock.patch.object(sandbox.subprocess, "run", fake_run):
                if want is None:
                    try:
                        sandbox.run_project_tests(ws, "pytest", [])
                    except deadline.AttemptTimeout:
                        pass
                    else:
                        assert False, "the tests ran with no time left"
                else:
                    sandbox.run_project_tests(ws, "pytest", [])
        runs = [timeout for cmd, timeout in seen if cmd == ["docker", "run"]]
        assert runs == ([want] if want else []), (advance, seen)


def test_docker_test_run_keeps_the_container_stop_reserve():
    from agent_loop import deadline

    now = [100.0]
    seen = []

    def fake_run(cmd, **kw):
        seen.append(kw["timeout"])
        return SimpleNamespace(returncode=0, stdout="ALL TESTS PASSED", stderr="")

    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200), \
            mock.patch.object(checks, "TEST_TIMEOUT", 1000), _docker_mode():
        with mock.patch.object(checks.subprocess, "run", fake_run):
            checks._execute("print(1)")
        assert seen == [78], seen
        assert deadline.remaining() == 100


def test_docker_test_run_is_not_started_when_only_the_reserve_is_left():
    from agent_loop import deadline

    def fake_run(cmd, **kw):
        raise AssertionError("subprocess.run must not be called")

    with mock.patch.object(deadline, "_clock", lambda: 100.0), \
            deadline.until(100 + checks.CONTAINER_STOP_RESERVE), \
            mock.patch.object(checks, "TEST_TIMEOUT", 1000), _docker_mode():
        with mock.patch.object(checks.subprocess, "run", fake_run):
            try:
                checks._execute("print(1)")
            except deadline.AttemptTimeout:
                pass
            else:
                assert False, "no AttemptTimeout"


def test_project_test_run_keeps_the_container_stop_reserve():
    from agent_loop import deadline

    now = [100.0]
    seen = []

    def fake_run(cmd, **kw):
        seen.append((list(cmd[:2]), kw.get("timeout")))
        if list(cmd[:2]) == ["docker", "image"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="3 passed", stderr="")

    ws = _SCRATCH / "deadline-sandbox-reserve"
    ws.mkdir(parents=True, exist_ok=True)
    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200), \
            mock.patch.dict(sandbox.CONFIG, {"project_test_timeout": 1000}), _docker_mode():
        with mock.patch.object(sandbox.subprocess, "run", fake_run):
            sandbox.run_project_tests(ws, "pytest", [])
    runs = [timeout for cmd, timeout in seen if cmd == ["docker", "run"]]
    assert runs == [78], seen

def test_project_test_run_is_not_started_when_only_the_reserve_is_left():
    from agent_loop import deadline

    seen = []

    def fake_run(cmd, **kw):
        seen.append(list(cmd[:2]))
        if list(cmd[:2]) == ["docker", "image"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"{cmd[:2]} must not run with only the reserve left")

    ws = _SCRATCH / "deadline-sandbox-reserve-left"
    ws.mkdir(parents=True, exist_ok=True)
    with mock.patch.object(deadline, "_clock", lambda: 100.0), \
            deadline.until(100 + checks.CONTAINER_STOP_RESERVE), \
            mock.patch.dict(sandbox.CONFIG, {"project_test_timeout": 1000}), _docker_mode():
        with mock.patch.object(sandbox.subprocess, "run", fake_run):
            try:
                sandbox.run_project_tests(ws, "pytest", [])
            except deadline.AttemptTimeout:
                pass
            else:
                assert False, "no AttemptTimeout"
    assert ["docker", "run"] not in seen, seen


def test_run_attempt_counts_a_test_run_cut_by_the_container_reserve_as_a_timeout():
    import pathlib, tempfile

    from agent_loop import deadline

    spec = SimpleNamespace(task="x", tests=[], kind="code", query=None, max_papers=None,
                           project=None, test_command=None, requirements=[], protected=[])
    for name, ends_at, cut in (("the reserve cut the run", 178.0, True),
                               ("the run ended before the cut", 150.0, False)):
        for runner in ("project", "code"):
            now = [100.0]
            seen = []

            def fake_run(cmd, **kw):
                seen.append((list(cmd[:2]), kw.get("timeout")))
                if list(cmd[:2]) == ["docker", "image"]:
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                if list(cmd[:2]) == ["docker", "run"]:
                    now[0] = ends_at
                    if cut:
                        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
                    return SimpleNamespace(returncode=0, stdout="ALL TESTS PASSED", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")  # docker kill

            def fake_graph(*args, **kwargs):
                if runner == "project":
                    ws = _SCRATCH / "deadline-cut-by-reserve"
                    ws.mkdir(parents=True, exist_ok=True)
                    sandbox.run_project_tests(ws, "pytest", [])
                else:
                    checks.run_tests("x = 1", ["assert x == 1"])
                deadline.check()  # the step boundary after the check node
                return {}

            out_dir = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
            with mock.patch.object(deadline, "_clock", lambda: now[0]), \
                    mock.patch.dict(sandbox.CONFIG, {"project_test_timeout": 1000}), \
                    mock.patch.object(checks, "TEST_TIMEOUT", 1000), _docker_mode(), \
                    mock.patch.object(sandbox.subprocess, "run", fake_run), \
                    mock.patch.object(evals, "run", fake_graph):
                r = evals.run_attempt("t", spec, 1, "stamp", out_dir, None, deadline_at=200)
            runs = [timeout for cmd, timeout in seen if cmd == ["docker", "run"]]
            assert runs == [78], (name, runner, seen)  # 100 s left, 22 s of it kept for the container stop
            assert (r["result"] == "timeout") is cut, (name, runner, r)


def test_test_run_that_ends_in_time_keeps_its_time_even_when_the_container_stop_crosses_the_reserve():
    from agent_loop import deadline

    for runner in ("project", "code"):
        now = [100.0]

        def fake_run(cmd, **kw):
            if list(cmd[:2]) == ["docker", "image"]:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if list(cmd[:2]) == ["docker", "run"]:
                now[0] = 130.0  # the run's own 30 s limit, well before the moved deadline at 178
                raise subprocess.TimeoutExpired(cmd, kw["timeout"])
            if list(cmd[:2]) == ["docker", "kill"]:
                now[0] = 185.0  # a slow stop that runs past the moved deadline
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        ws = _SCRATCH / "deadline-stop-crosses-reserve"
        ws.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200), \
                mock.patch.dict(sandbox.CONFIG, {"project_test_timeout": 30}), \
                mock.patch.object(checks, "TEST_TIMEOUT", 30), _docker_mode(), \
                mock.patch.object(sandbox.subprocess, "run", fake_run):
            if runner == "project":
                ok, why = sandbox.run_project_tests(ws, "pytest", [])
            else:
                ok, why = checks.run_tests("x = 1", ["assert x == 1"])
            assert not ok and "timeout after 30s" in why, (runner, why)
            assert not deadline.expired() and deadline.remaining() == 15, (runner, deadline.remaining())


def test_slowest_container_stop_ends_a_second_before_the_attempts_deadline():
    from agent_loop import deadline

    for runner in ("project", "code"):
        now = [100.0]
        seen = []

        def fake_run(cmd, **kw):
            seen.append(cmd[1])
            if cmd[1] == "image":
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            now[0] += kw["timeout"]  # the run, the kill and the rm each take all the time they may
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])

        ws = _SCRATCH / "deadline-slowest-stop"
        ws.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200), \
                mock.patch.dict(sandbox.CONFIG, {"project_test_timeout": 1000}), \
                mock.patch.object(checks, "TEST_TIMEOUT", 1000), _docker_mode(), \
                mock.patch.object(checks.time, "sleep", lambda s: now.__setitem__(0, now[0] + s)), \
                mock.patch.object(sandbox.subprocess, "run", fake_run):
            if runner == "project":
                sandbox.run_project_tests(ws, "pytest", [])
            else:
                checks.run_tests("x = 1", ["assert x == 1"])
        assert seen[-3:] == ["run", "kill", "rm"], (runner, seen)
        assert now[0] == 199.0, (runner, now[0])


def test_sandbox_self_check_cut_by_the_container_reserve_ends_the_attempt():
    from agent_loop import deadline

    now = [100.0]

    def fake_run(cmd, **kw):
        if list(cmd[:2]) == ["docker", "run"]:
            now[0] = 100.0 + kw["timeout"]  # the probe ran until the reserve cut it
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")  # docker kill

    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200), \
            mock.patch.object(checks, "TEST_TIMEOUT", 1000), _docker_mode(verified=False), \
            mock.patch.object(checks.subprocess, "run", fake_run):
        ok, why = checks.verify_sandbox()
        assert not ok and "self-check timed out" in why, why
        assert checks._VERIFIED is False and now[0] == 178.0, (checks._VERIFIED, now[0])
        try:
            deadline.check()
        except deadline.AttemptTimeout:
            pass
        else:
            assert False, "the attempt went on after its self-check was cut"


def test_local_test_run_takes_no_reserve():
    from agent_loop import deadline

    now = [100.0]
    seen = []

    def fake_run(cmd, **kw):
        seen.append(kw["timeout"])
        return SimpleNamespace(returncode=0, stdout="ALL TESTS PASSED", stderr="")

    with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(200), \
            mock.patch.object(checks, "SANDBOX", "local"), mock.patch.object(checks, "TEST_TIMEOUT", 1000):
        with mock.patch.object(checks.subprocess, "run", fake_run):
            checks._execute("print(1)")
    assert seen == [100], seen


def test_llm_retry_wait_is_cut_at_the_deadline_and_makes_no_second_call():
    from agent_loop import deadline, trace

    now = [100.0]
    slept, events = [], []

    def fake_sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    once = _FlakyLLM([_ServerError("boom", 500)])
    with mock.patch.object(deadline, "_clock", lambda: now[0]), mock.patch.object(trace.time, "sleep", fake_sleep), \
            mock.patch.object(trace, "emit", lambda event, **kw: events.append(event)):
        with deadline.until(102):
            try:
                trace.llm_call("worker", once, "prompt")
            except deadline.AttemptTimeout:
                pass
            else:
                assert False, "no AttemptTimeout"
    assert slept == [2] and once.calls == 1, (slept, once.calls)
    assert events == ["llm_start", "llm_retry", "llm_error"], events  # the trace shows how the call ended


def test_llm_retry_event_records_the_wait_actually_slept():
    """The wait recorded in the llm_retry event is the number of seconds actually passed to time.sleep."""
    from agent_loop import deadline, trace

    for until in (102, None):
        now = [100.0]
        slept, events = [], []

        def fake_sleep(seconds):
            slept.append(seconds)
            now[0] += seconds

        once = _FlakyLLM([_ServerError("boom", 500)])
        with mock.patch.object(deadline, "_clock", lambda: now[0]), mock.patch.object(trace.time, "sleep", fake_sleep), \
                mock.patch.object(trace, "emit", lambda event, **kw: events.append((event, kw))):
            with deadline.until(until):
                try:
                    trace.llm_call("worker", once, "prompt")
                except deadline.AttemptTimeout:
                    pass
        assert len(slept) == 1, slept
        waits = [kw["wait"] for event, kw in events if event == "llm_retry"]
        assert len(waits) == 1, events
        assert waits[0] == slept[0], (waits[0], slept[0])
        assert slept == ([2] if until == 102 else [trace.RETRY_WAIT]), slept


def test_an_llm_call_whose_deadline_passes_right_before_the_retry_wait_is_still_recorded():
    from agent_loop import deadline, trace
    reads, events, slept = iter([101.9]), [], []  # before the deadline at the first look, past it from then on
    spent = trace.start_count()
    once = _FlakyLLM([_ServerError("boom", 500)])
    with mock.patch.object(deadline, "_clock", lambda: next(reads, 102.1)), \
            mock.patch.object(trace.time, "sleep", slept.append), \
            mock.patch.object(trace, "emit", lambda event, **kw: events.append(event)), deadline.until(102):
        try:
            trace.llm_call("escalation", once, "prompt")
        except deadline.AttemptTimeout:
            pass
        else:
            assert False, "no AttemptTimeout"
    assert once.calls == 1 and slept == [0.0], (once.calls, slept)
    assert events[-1] == "llm_error" and spent.get("escalate", {}).get("calls") == 1, (events, spent)


def _server_that_passes_the_deadline(now, head, late):
    """A server on 127.0.0.1: sends `head`, moves the fake clock past the deadline, sends 10 more bytes, then holds
    the connection until `release` is set. Returns (port, release, close)."""
    import socket
    import threading
    release, listener = threading.Event(), socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def serve():
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(20)
            try:
                conn.recv(65536)
                conn.sendall(head)
                now[0] = late
                conn.sendall(b"a" * 10)
                release.wait(20)
            except OSError:
                pass
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()

    def close():
        release.set()
        thread.join(10)
        listener.close()
    return listener.getsockname()[1], close


_NO_PROXY_ENV = ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")


def test_an_arxiv_reply_that_trickles_in_is_cut_at_the_deadline():
    import httpx
    from agent_loop import deadline
    now, outcome = [100.0], None
    port, close = _server_that_passes_the_deadline(now, b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n", 131.0)
    try:
        with mock.patch.dict(os.environ), mock.patch.object(deadline, "_clock", lambda: now[0]), \
                mock.patch.object(research, "ARXIV_API", f"http://127.0.0.1:{port}/q"), deadline.until(130):
            for name in _NO_PROXY_ENV:
                os.environ.pop(name, None)
            try:
                research.fetch_papers("q", 1)
            except (deadline.AttemptTimeout, httpx.HTTPError) as exc:
                outcome = type(exc).__name__
    finally:
        close()
    assert outcome == "AttemptTimeout", outcome


def test_the_arxiv_client_keeps_the_proxies_of_the_environment_and_cuts_every_connection():
    from agent_loop import deadline
    with mock.patch.dict(os.environ):
        for name in _NO_PROXY_ENV:
            os.environ.pop(name, None)
        with research._client() as plain:
            assert isinstance(plain._transport._pool._network_backend, deadline._LimitBackend)
            assert isinstance(plain._transport._pool._network_backend._inner, deadline._DeadlineBackend)
            assert plain.follow_redirects and plain.timeout.read == research.FETCH_TIMEOUT
        os.environ["HTTPS_PROXY"] = "http://10.9.9.9:3128"
        with research._client() as client:
            import httpx
            via = client._transport_for_url(httpx.URL(research.ARXIV_API))
            assert via is not client._transport and via._pool._proxy_url.host == b"10.9.9.9"
            assert isinstance(via._pool._network_backend, deadline._LimitBackend)
            assert isinstance(via._pool._network_backend._inner, deadline._DeadlineBackend)
            assert via._pool._network_backend._limit is client._transport._pool._network_backend._limit


def _arxiv_backend(backend):
    """`backend` wrapped as the arXiv client wraps a pool's, with a total limit far off."""
    from agent_loop import deadline
    limit = deadline._Limit()
    limit.start(1000)
    return deadline._LimitBackend(deadline._DeadlineBackend(backend), limit, deadline.look_up_within_the_attempt)


def test_the_name_lookup_stops_at_the_deadline():
    from agent_loop import deadline
    import socket, threading

    class Backend:
        def __init__(self):
            self.calls = []

        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            self.calls.append((host, port))
            raise AssertionError("the backend must not be reached")

    release = threading.Event()

    def fake(host, port, *args, **kwargs):
        release.wait(5)
        return []

    backend = Backend()
    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with mock.patch.object(socket, "getaddrinfo", fake):
            try:
                with deadline.until(100.05):
                    _arxiv_backend(backend).connect_tcp("arxiv.example", 443,
                                                        timeout=60)
            except deadline.AttemptTimeout:
                pass
            else:
                raise AssertionError("the name lookup did not stop at the deadline")
            finally:
                release.set()
    assert backend.calls == [], backend.calls


def test_each_looked_up_address_is_tried_in_turn():
    from agent_loop import deadline
    import httpcore, socket

    class Stream:
        def read(self, n, timeout=None):
            return b"x"

    class Backend:
        def __init__(self, refuse=()):
            self.calls = []
            self.refuse = refuse

        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            self.calls.append((host, port))
            if host in self.refuse:
                raise httpcore.ConnectError("refused")
            return Stream()

    def fake(host, port, *args, **kwargs):
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 443, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with mock.patch.object(socket, "getaddrinfo", fake):
            backend = Backend(refuse={"::1"})
            with deadline.until(130):
                stream = _arxiv_backend(backend).connect_tcp("arxiv.example", 443,
                                                             timeout=60)
            assert stream is not None
            assert backend.calls == [("::1", 443), ("127.0.0.1", 443)], backend.calls
            backend = Backend(refuse={"::1", "127.0.0.1"})
            with deadline.until(130):
                try:
                    _arxiv_backend(backend).connect_tcp("arxiv.example", 443,
                                                        timeout=60)
                except httpcore.ConnectError:
                    pass
                else:
                    raise AssertionError("every address refused, yet no ConnectError")
            assert backend.calls == [("::1", 443), ("127.0.0.1", 443)], backend.calls


def test_a_failed_name_lookup_is_a_connect_error():
    from agent_loop import deadline
    import httpcore, socket

    class Backend:
        def __init__(self):
            self.calls = []

        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            self.calls.append((host, port))
            raise AssertionError("the backend must not be reached")

    def fake(host, port, *args, **kwargs):
        raise socket.gaierror("no such host")

    backend = Backend()
    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with mock.patch.object(socket, "getaddrinfo", fake):
            with deadline.until(130):
                try:
                    _arxiv_backend(backend).connect_tcp("arxiv.example", 443,
                                                        timeout=60)
                except httpcore.ConnectError:
                    pass
                else:
                    raise AssertionError("a failed name lookup did not raise ConnectError")
    assert backend.calls == [], backend.calls


def test_a_name_lookup_with_no_address_is_a_connect_error():
    from agent_loop import deadline
    import httpcore, socket

    class Backend:
        def __init__(self):
            self.calls = []

        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            self.calls.append((host, port))
            raise AssertionError("the backend must not be reached")

    def fake(host, port, *args, **kwargs):
        return []

    backend = Backend()
    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with mock.patch.object(socket, "getaddrinfo", fake):
            with deadline.until(130):
                try:
                    _arxiv_backend(backend).connect_tcp("arxiv.example", 443,
                                                        timeout=60)
                except httpcore.ConnectError:
                    pass
                else:
                    raise AssertionError("a name lookup with no address did not raise ConnectError")
    assert backend.calls == [], backend.calls


def test_a_timed_out_address_moves_on_to_the_next_one():
    from agent_loop import deadline
    import httpcore, socket

    class Stream:
        def read(self, n, timeout=None):
            return b"x"

    class Backend:
        def __init__(self, refuse=(), time_out=()):
            self.calls = []
            self.refuse = refuse
            self.time_out = time_out

        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            self.calls.append((host, port))
            if host in self.refuse:
                raise httpcore.ConnectError("refused")
            if host in self.time_out:
                raise httpcore.ConnectTimeout("timed out")
            return Stream()

    def fake(host, port, *args, **kwargs):
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 443, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]

    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with mock.patch.object(socket, "getaddrinfo", fake):
            backend = Backend(time_out={"::1"})
            with deadline.until(1000):
                stream = _arxiv_backend(backend).connect_tcp("arxiv.example", 443,
                                                             timeout=10)
            assert stream is not None
            assert backend.calls == [("::1", 443), ("127.0.0.1", 443)], backend.calls
            backend = Backend(time_out={"::1", "127.0.0.1"})
            with deadline.until(1000):
                try:
                    _arxiv_backend(backend).connect_tcp("arxiv.example", 443,
                                                        timeout=10)
                except httpcore.ConnectTimeout:
                    pass
                else:
                    raise AssertionError("every address timed out, yet no ConnectTimeout")
            assert backend.calls == [("::1", 443), ("127.0.0.1", 443)], backend.calls
            backend = Backend(time_out={"::1"})
            with deadline.until(130):
                try:
                    _arxiv_backend(backend).connect_tcp("arxiv.example", 443,
                                                        timeout=60)
                except deadline.AttemptTimeout:
                    pass
                else:
                    raise AssertionError("a timeout on the time left did not end the attempt")
            assert backend.calls == [("::1", 443)], backend.calls  # the time left ran out: no other address is tried


def test_a_name_lookup_error_that_is_not_an_oserror_is_a_connect_error():
    from agent_loop import deadline
    import httpcore, socket

    class Backend:
        def __init__(self):
            self.calls = []

        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            self.calls.append((host, port))
            raise AssertionError("the backend must not be reached")

    def fake(host, port, *args, **kwargs):
        raise UnicodeError("label empty or too long")

    backend = Backend()
    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        with mock.patch.object(socket, "getaddrinfo", fake):
            with deadline.until(130):
                try:
                    _arxiv_backend(backend).connect_tcp("arxiv.example", 443,
                                                        timeout=60)
                except httpcore.ConnectError as exc:
                    assert "UnicodeError" in str(exc), str(exc)
                    assert isinstance(exc.__cause__, UnicodeError), exc.__cause__
                else:
                    raise AssertionError("a lookup UnicodeError did not raise ConnectError")
    assert backend.calls == [], backend.calls


def test_only_the_arxiv_client_looks_names_up_within_the_attempt_and_the_deadline_backend_looks_none_up():
    from agent_loop import deadline, research
    import socket

    class Backend:
        def __init__(self):
            self.calls = []

        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            self.calls.append((host, port))

    with mock.patch.object(deadline, "_clock", lambda: 100.0), \
            mock.patch.object(socket, "getaddrinfo", side_effect=AssertionError("looked up")):
        for at in (130, None):
            backend = Backend()
            with deadline.until(at):
                deadline._DeadlineBackend(backend).connect_tcp("h", 1, timeout=60)
            assert backend.calls == [("h", 1)], backend.calls

    with mock.patch.dict(os.environ):
        for name in _NO_PROXY_ENV:
            os.environ.pop(name, None)
        with research._client() as client:
            assert client._transport._pool._network_backend._look_up is deadline.look_up_within_the_attempt
    assert deadline.LimitTransport()._pool._network_backend._look_up is deadline._resolve


def test_a_retry_after_header_is_dropped_only_while_a_deadline_is_set():
    """The openai client sleeps for as long as that header says (up to two minutes), past any deadline."""
    import httpx
    from agent_loop import deadline
    headers = {"Retry-After": "60", "retry-after-ms": "60000", "x-kept": "1"}
    inner = httpx.MockTransport(lambda request: httpx.Response(503, headers=headers, content=b"busy"))
    with mock.patch.object(deadline, "_clock", lambda: 100.0):
        for at, want in ((130, False), (None, True)):
            with deadline.until(at), httpx.Client(transport=deadline.DeadlineTransport(inner)) as client:
                got = client.get("http://127.0.0.1:9/x")
            assert got.status_code == 503 and got.content == b"busy" and got.headers["x-kept"] == "1", (at, got)
            assert ("retry-after" in got.headers, "retry-after-ms" in got.headers) == (want, want), (at, got.headers)


def test_a_timeout_equal_to_the_time_left_counts_as_the_deadline():
    """The request's own timeouts are lowered to the time left, so on a coarse clock both can be the same number."""
    import httpcore
    from agent_loop import deadline

    class Dead:
        def read(self, *a, **k):
            raise httpcore.ReadTimeout("t")
    with mock.patch.object(deadline, "_clock", lambda: 100.0), deadline.until(130):
        try:
            deadline._DeadlineStreamOfSocket(Dead()).read(1, timeout=30.0)
        except deadline.AttemptTimeout:
            pass
        else:
            assert False, "no AttemptTimeout"


def test_the_model_client_reads_nothing_from_the_environment():
    import httpx
    from agent_loop import deadline
    seen, real = [], httpx.HTTPTransport.__init__

    def init(self, *args, **kwargs):
        seen.append(kwargs.get("trust_env"))
        real(self, *args, **kwargs)
    with mock.patch.object(httpx.HTTPTransport, "__init__", init):
        deadline.DeadlineTransport()
    assert seen == [False], seen


def test_the_ready_wait_ends_cleanly_when_its_end_falls_between_two_clock_reads():
    from agent_loop.server import InfrastructureError
    slept, stopped = [], []
    server = _escalation_server_for_deadline([], stopped, [0.0])
    reads = iter([0.0, 0.0, 4.999, 5.001] + [6.0] * 20)  # the launch time, then the end is 5.0: not reached yet, then passed
    server._clock = lambda: next(reads)

    def sleep(seconds):
        assert seconds >= 0, seconds  # time.sleep raises ValueError, and the server would stay up
        slept.append(seconds)
    server._sleep = sleep
    try:
        server.ensure_up("openai:m@http://127.0.0.1:1/v1", {"start": ["x"], "ready_timeout": 5})
    except InfrastructureError:
        pass
    else:
        assert False, "no InfrastructureError"
    assert slept == [0.0] and len(stopped) == 1 and server.proc is None, (slept, stopped, server.proc)


def test_quick_local_requests_get_at_most_the_time_left_and_their_own_limit_past_the_deadline():
    import httpx
    from agent_loop import config, deadline, server as server_mod
    seen = []

    class Client:
        def __init__(self, *args, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, **kw):
            seen.append(kw["timeout"])
            raise httpx.ConnectError("down")

    with mock.patch.object(deadline, "_clock", lambda: 100.0), mock.patch.object(httpx, "Client", Client), \
            mock.patch.dict(os.environ, {"OLLAMA_HOST": "127.0.0.1:9"}):
        # past the deadline the server check still works (the server is being stopped); the unload asks nothing
        for at, want in ((None, [3, 5]), (101, [1, 1]), (160, [3, 5]), (100, [3]), (90, [3])):
            seen.clear()
            with deadline.until(at):
                assert server_mod.answers("http://127.0.0.1:1/v1") is None
                assert config.unload_ollama_models() == []
            assert seen == want, (at, seen)


class _FakeNet:
    """A fake httpcore backend on a fake clock. `head` and `body` are lists of (seconds, bytes) pieces of every reply,
    `connects` maps an address to (seconds, error class or None). A step longer than its timeout times out."""

    def __init__(self, head=None, body=None, connects=None, json=None):
        import json as _json
        data = _json.dumps(json if json is not None else {"models": [
            {"name": n, "size": 1, "size_vram": 1} for n in ("gemma3:4b", "qwen2.5-coder:7b", "qwen3:8b")]}).encode()
        top = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n"
        self.body = body if body is not None else [(0, data)]
        self.head = head if head is not None else [(0, top % sum(len(b) for _, b in self.body))]
        self.connects, self.now, self.calls, self.hosts, self.pending = connects or {}, [100.0], [], [], []

    def step(self, name, timeout, seconds, error):
        self.calls.append((name, timeout))
        assert timeout is None or timeout > 0, self.calls
        if timeout is not None and seconds > timeout:
            self.now[0] += timeout
            raise error("timed out")
        self.now[0] += seconds

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        import httpcore
        self.hosts.append(host)
        seconds, error = self.connects.get(host, (0, None))
        self.step("connect", timeout, seconds, httpcore.ConnectTimeout)
        if error is not None:
            raise error("scripted")
        return self

    def write(self, buffer, timeout=None):
        import httpcore
        self.step("write", timeout, 0, httpcore.WriteTimeout)
        if buffer.startswith((b"GET ", b"POST ")):
            self.pending = [*self.head, *self.body]

    def read(self, max_bytes, timeout=None):
        import httpcore
        seconds, data = self.pending[0]
        self.step("read", timeout, seconds, httpcore.ReadTimeout)
        self.pending.pop(0)
        return data

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        import httpcore
        self.step("start_tls", timeout, 0, httpcore.ConnectTimeout)
        return self

    def get_extra_info(self, info):
        return False if info == "is_readable" else None

    def close(self):
        pass


@contextlib.contextmanager
def _fake_net(net, addresses=("127.0.0.1",)):
    """Every new pool connects through `net`, on its clock; a name resolves to `addresses`."""
    import socket
    from httpcore._sync import connection_pool
    from agent_loop import deadline

    def getaddrinfo(host, port, *args, **kwargs):
        return [(None, None, None, "", (a, port)) for a in addresses]
    with mock.patch.object(connection_pool, "SyncBackend", lambda: net), \
            mock.patch.object(deadline, "_clock", lambda: net.now[0]), \
            mock.patch.object(socket, "getaddrinfo", getaddrinfo), \
            mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}):
        yield net


def _limited_get(url="http://127.0.0.1:1/x", timeout=5):
    import httpx
    from agent_loop import deadline
    with httpx.Client(transport=deadline.LimitTransport(), trust_env=False, timeout=timeout) as client:
        return client.get(url)


def _fails_with(error, call):
    try:
        call()
    except error as exc:
        return exc
    raise AssertionError(f"{error.__name__} was not raised")


_PIECES = [(1, b"x")] * 12


def test_limit_transport_ends_a_reply_sent_in_pieces_within_the_total_limit():
    import httpx
    head = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"
    for net, reads in ((_FakeNet(body=_PIECES), [5, 5, 4, 3, 2, 1]),
                       (_FakeNet(head=[(1, bytes([b])) for b in head], body=[]), [5, 4, 3, 2, 1])):
        with _fake_net(net):
            _fails_with(httpx.ReadTimeout, _limited_get)
        assert net.now[0] == 105, net.calls
        assert [t for n, t in net.calls if n == "read"] == reads, net.calls  # then the socket is not asked


def test_limit_transport_allows_a_reply_that_takes_exactly_the_limit():
    with _fake_net(_FakeNet(body=[(1, b"x")] * 5)) as net:
        assert _limited_get().content == b"xxxxx"
    assert net.now[0] == 105


def test_limit_transport_counts_a_slow_connect_against_the_reads_and_writes():
    import httpx
    with _fake_net(_FakeNet(body=_PIECES, connects={"127.0.0.1": (3, None)})) as net:
        _fails_with(httpx.ReadTimeout, _limited_get)
    assert net.now[0] == 105 and ("write", 2) in net.calls, net.calls
    with _fake_net(_FakeNet(connects={"127.0.0.1": (5, None)})) as net:  # nothing left: no write reaches the socket
        _fails_with(httpx.WriteTimeout, _limited_get)
    assert net.calls == [("connect", 5)], net.calls


def test_limit_transport_shares_one_limit_between_the_addresses_of_a_name():
    import httpcore
    import httpx
    refused, gave_up = httpcore.ConnectError, httpcore.ConnectTimeout
    two = ("::1", "127.0.0.1")
    for connects, want in (({"::1": (1, refused)}, [2.5, 4]), ({"::1": (2, gave_up)}, [2.5, 3])):
        with _fake_net(_FakeNet(connects=connects), two) as net:
            assert _limited_get("http://localhost:1/x").status_code == 200
        assert [t for n, t in net.calls if n == "connect"] == want and net.hosts == list(two), net.calls
    with _fake_net(_FakeNet(connects={"::1": (3, gave_up), "127.0.0.1": (9, None)}), two) as net:
        _fails_with(httpx.ConnectTimeout, lambda: _limited_get("http://localhost:1/x"))
    assert net.now[0] == 105 and net.calls == [("connect", 2.5), ("connect", 2.5)], net.calls
    with _fake_net(_FakeNet(connects={"::1": (0, refused), "127.0.0.1": (0, refused)}), two):
        _fails_with(httpx.ConnectError, lambda: _limited_get("http://localhost:1/x"))


def test_limit_transport_tries_the_next_address_when_one_stays_silent():
    import httpx
    import httpcore
    two, three = ("::1", "127.0.0.1"), ("::1", "127.0.0.1", "127.0.0.2")
    silent = (99, None)
    with _fake_net(_FakeNet(connects={"::1": silent, "127.0.0.1": (2, None)}), two) as net:
        assert _limited_get("http://localhost:1/x").status_code == 200
    assert net.calls[:2] == [("connect", 2.5), ("connect", 2.5)] and net.now[0] == 104.5, net.calls
    connects = {"::1": (1, httpcore.ConnectError), "127.0.0.1": silent}  # the refusal leaves its unused time
    with _fake_net(_FakeNet(connects=connects), three) as net:
        assert _limited_get("http://localhost:1/x", timeout=6).status_code == 200
    assert [t for n, t in net.calls if n == "connect"] == [2, 2.5, 2.5], net.calls
    with _fake_net(_FakeNet(connects={a: silent for a in three}), three) as net:
        _fails_with(httpx.ConnectTimeout, lambda: _limited_get("http://localhost:1/x", timeout=6))
    assert net.now[0] == 106 and net.calls == [("connect", 2)] * 3, net.calls


def test_limit_transport_bounds_the_name_lookup_and_reports_its_failure():
    import socket
    import httpx
    from agent_loop import deadline
    waits = []

    class Hung:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, wait):
            waits.append(wait)

        def is_alive(self):
            return True
    with _fake_net(_FakeNet()) as net, mock.patch.object(deadline.threading, "Thread", Hung):
        _fails_with(httpx.ConnectTimeout, lambda: _limited_get("http://localhost:1/x"))
    assert waits == [5] and net.calls == [], (waits, net.calls)

    def fail(*args, **kwargs):
        raise socket.gaierror("no such name")
    with _fake_net(_FakeNet()) as net, mock.patch.object(socket, "getaddrinfo", fail):
        _fails_with(httpx.ConnectError, lambda: _limited_get("http://localhost:1/x"))
    assert net.calls == []
    with _fake_net(_FakeNet(), ()) as net:
        _fails_with(httpx.ConnectError, lambda: _limited_get("http://localhost:1/x"))
    assert net.calls == []


def test_limit_transport_looks_up_no_ip_literal():
    import socket
    for url, host in (("http://127.0.0.1:1/x", "127.0.0.1"), ("http://[::1]:1/x", "::1")):
        looked_up = AssertionError("looked up")
        with _fake_net(_FakeNet()) as net, mock.patch.object(socket, "getaddrinfo", side_effect=looked_up):
            assert _limited_get(url).status_code == 200
        assert net.hosts == [host]


def test_limit_transport_gives_no_socket_a_zero_or_oversized_timeout():
    import httpx
    from agent_loop import deadline
    with _fake_net(_FakeNet()) as net:
        _fails_with(httpx.ConnectTimeout, lambda: _limited_get(timeout=0))
    assert net.calls == []
    for timeout in (1e12, None):
        with _fake_net(_FakeNet()) as net:
            assert _limited_get("https://127.0.0.1:1/x", timeout).status_code == 200
        assert {t for _, t in net.calls} == {deadline._MAX_WAIT} and ("start_tls", deadline._MAX_WAIT) in net.calls


def test_limit_transport_gives_each_request_on_one_client_a_fresh_limit():
    import httpx
    from agent_loop import deadline
    with _fake_net(_FakeNet(body=[(4, b"x")])) as net, \
            httpx.Client(transport=deadline.LimitTransport(), trust_env=False, timeout=5) as client:
        assert client.get("http://127.0.0.1:1/x").content == b"x"
        net.now[0] += 60
        assert client.get("http://127.0.0.1:1/x").content == b"x"
        net.body = [(6, b"x")]
        _fails_with(httpx.ReadTimeout, lambda: client.get("http://127.0.0.1:1/x"))
    assert net.hosts == ["127.0.0.1"], net.hosts  # one connection, kept alive


def test_limit_backend_around_the_deadline_backend_lets_attempt_timeout_through():
    from agent_loop import deadline
    with _fake_net(_FakeNet(connects={"127.0.0.1": (9, None)})) as net, deadline.until(102):
        limit = deadline._Limit()
        limit.start(5)
        backend = deadline._LimitBackend(deadline._DeadlineBackend(net), limit)
        _fails_with(deadline.AttemptTimeout, lambda: backend.connect_tcp("127.0.0.1", 1, timeout=5))
    assert net.calls == [("connect", 2)]


def test_limit_backend_cuts_a_unix_socket_connect_and_passes_sleep_on():
    from agent_loop import deadline
    seen = []
    inner = SimpleNamespace(connect_unix_socket=lambda path, timeout=None, socket_options=None: seen.append(timeout),
                            sleep=seen.append)
    with mock.patch.object(deadline, "_clock", lambda: 100.0):
        limit = deadline._Limit()
        limit.start(3)
        backend = deadline._LimitBackend(inner, limit)
        backend.connect_unix_socket("x", timeout=5)
        backend.sleep(7)
    assert seen == [3, 7], seen


def test_limit_transport_fails_loudly_without_the_pool_backend():
    import httpx
    from agent_loop import deadline
    def no_backend(self, **kwargs):
        self._pool = SimpleNamespace()
    with mock.patch.object(httpx.HTTPTransport, "__init__", no_backend):
        _fails_with(AttributeError, deadline.LimitTransport)


def _four_checks():
    """(name, call, result inside the limit, result when the limit runs out) of each short local check."""
    from agent_loop import config, server as server_mod

    def gpu():
        try:
            return config.ollama_models_off_gpu("gemma3:4b")
        except config.OffGpuError:
            return "off gpu error"

    def preflight():
        try:
            with mock.patch.dict(evals.CONFIG["models"], {"escalation": "ollama:qwen3:8b"}):
                return evals.preflight()
        except SystemExit as exc:
            assert "Ollama is not reachable" in str(exc) and "ReadTimeout" in str(exc), exc
            return "not reachable"
    return (("answers", lambda: bool(server_mod.answers("http://127.0.0.1:1/v1")), True, False),
            ("unload", config.unload_ollama_models, ["gemma3:4b", "qwen2.5-coder:7b", "qwen3:8b"], []),
            ("gpu", gpu, [], "off gpu error"),
            ("preflight", preflight, None, "not reachable"))


def test_the_four_short_checks_pass_inside_their_limit_and_ignore_proxies():
    proxy = "http://10.9.9.9:3128"
    env = {k: proxy for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")}
    for name, call, good, _ in _four_checks():
        with _fake_net(_FakeNet()) as net, mock.patch.dict(os.environ, env):
            os.environ.pop("NO_PROXY", None)
            os.environ.pop("no_proxy", None)
            assert call() == good, name
        assert set(net.hosts) == {"127.0.0.1"}, (name, net.hosts)


def test_the_four_short_checks_end_within_their_total_limit_when_the_reply_comes_in_pieces():
    for (name, call, _, bad), seconds in zip(_four_checks(), (3, 5, 5, 5)):
        with _fake_net(_FakeNet(body=[(1, b" ")] * 12)) as net:
            assert call() == bad, name
        assert net.now[0] == 100 + seconds, (name, net.calls)


def test_unload_gives_each_request_its_own_total_of_five_seconds():
    from agent_loop import config
    import json
    data = json.dumps({"models": [{"name": "a"}, {"name": "b"}]}).encode()
    with _fake_net(_FakeNet(body=[(4, data)])) as net:
        assert config.unload_ollama_models() == ["a", "b"]
    assert net.now[0] == 112


def test_gpu_check_in_pieces_cut_by_the_attempt_is_a_timeout_not_off_gpu():
    from agent_loop import config, deadline
    with _fake_net(_FakeNet(body=_PIECES)) as net, deadline.until(102):
        _fails_with(deadline.AttemptTimeout, lambda: config.ollama_models_off_gpu("gemma3:4b"))
    assert net.now[0] == 102


def test_answers_past_the_attempt_deadline_still_asks_with_its_three_seconds():
    from agent_loop import deadline, server as server_mod
    with _fake_net(_FakeNet()) as net, deadline.until(90):
        assert bool(server_mod.answers("http://127.0.0.1:1/v1")) is True
    assert net.calls[0] == ("connect", 3), net.calls


_FEED = b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1v1</id></entry></feed>'
_SLOW = [(19, b" ")] * 12  # each piece inside the 20 s step


@contextlib.contextmanager
def _fake_arxiv(addresses=("127.0.0.1",), **kwargs):
    """_fake_net serving an arXiv feed, with no proxy in the environment."""
    kwargs.setdefault("body", [(0, _FEED)])
    with mock.patch.dict(os.environ):
        for name in (*_NO_PROXY_ENV, "NO_PROXY", "no_proxy"):
            os.environ.pop(name, None)
        with _fake_net(_FakeNet(**kwargs), addresses) as net:
            yield net


def _fetch():
    return [p["id"] for p in research.fetch_papers("q", 1)]


def test_an_arxiv_fetch_passes_with_and_without_an_attempt_and_each_gets_a_fresh_total():
    from agent_loop import deadline
    third = len(_FEED) // 3
    body = [(19, _FEED[:third]), (19, _FEED[third:2 * third]), (19, _FEED[2 * third:])]
    for at in (None, 1000):
        with _fake_arxiv(body=body) as net, deadline.until(at):
            assert _fetch() == ["1"] and _fetch() == ["1"]
        assert net.now[0] == 214, net.calls


def test_an_arxiv_reply_in_pieces_ends_at_the_total_limit_with_an_httpx_timeout():
    import httpx
    from agent_loop import deadline
    head = [(19, bytes([b])) for b in b"HTTP/1.1 200 OK\r\n\r\n"]
    # no attempt, a longer one, and one with less than a step left but more than the total
    for at in (None, 1000, 170):
        for kwargs in ({"body": _SLOW}, {"head": head}):
            with _fake_arxiv(**kwargs) as net, deadline.until(at):
                _fails_with(httpx.ReadTimeout, _fetch)
            assert net.now[0] == 160, (at, net.calls)


def test_an_arxiv_redirect_does_not_restart_the_total_limit():
    import httpx
    moved = b"HTTP/1.1 302 Found\r\nLocation: /next\r\nContent-Length: 0\r\n\r\n"

    class Redirecting(_FakeNet):
        def write(self, buffer, timeout=None):
            super().write(buffer, timeout)
            if buffer.startswith(b"GET /next"):
                self.pending = [(0, b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n"), *_SLOW]
    with _fake_arxiv(), _fake_net(Redirecting(head=[(19, moved)], body=[])) as net:
        _fails_with(httpx.ReadTimeout, _fetch)
    assert net.now[0] == 160, net.calls


def test_an_arxiv_fetch_through_a_proxy_ends_at_the_total_limit():
    import httpx
    with _fake_arxiv(body=_SLOW) as net, mock.patch.object(research, "ARXIV_API", "http://arxiv.example/q"):
        os.environ["HTTP_PROXY"] = "http://10.9.9.9:3128"
        _fails_with(httpx.ReadTimeout, _fetch)
    assert net.now[0] == 160 and net.hosts == ["10.9.9.9"], (net.hosts, net.calls)


def test_an_arxiv_connect_or_reply_cut_by_the_attempt_is_an_attempt_timeout():
    from agent_loop import deadline
    for kwargs in ({"body": _SLOW}, {"connects": {"127.0.0.1": (50, None)}}):
        with _fake_arxiv(**kwargs) as net, deadline.until(110):
            _fails_with(deadline.AttemptTimeout, _fetch)
        assert net.now[0] == 110, net.calls


def test_an_arxiv_connect_gives_each_silent_address_at_most_the_step_timeout():
    import httpx
    two = ("::1", "127.0.0.1")
    with _fake_arxiv(two, connects={a: (99, None) for a in two}) as net:
        _fails_with(httpx.ConnectTimeout, _fetch)
    assert net.calls == [("connect", 20), ("connect", 20)], net.calls


def test_an_arxiv_name_lookup_is_bounded_by_the_step_and_by_the_attempt():
    import httpx
    from agent_loop import deadline
    waits = []

    class Hung:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, wait):
            waits.append(wait)

        def is_alive(self):
            return True
    for at, error, want in ((None, httpx.ConnectTimeout, [20]), (1000, httpx.ConnectTimeout, [20]),
                            (110, deadline.AttemptTimeout, [10]), (120, deadline.AttemptTimeout, [20]),
                            (90, deadline.AttemptTimeout, [])):
        waits.clear()
        with _fake_arxiv() as net, mock.patch.object(deadline.threading, "Thread", Hung), deadline.until(at):
            _fails_with(error, _fetch)
        assert waits == want and net.calls == [], (at, waits, net.calls)


def test_the_port_check_gets_at_most_the_time_left_and_its_own_second_past_the_deadline():
    import socket
    from agent_loop import deadline, server as server_mod
    seen = []

    def fake(address, timeout=None, *args, **kw):
        seen.append(timeout)
        raise OSError("refused")
    with mock.patch.object(deadline, "_clock", lambda: 100.0), mock.patch.object(socket, "create_connection", fake):
        # past the deadline the check keeps its 1 s: it runs while a stopped server's port is watched
        for at, want in ((None, [1]), (100.5, [0.5]), (160, [1]), (100, [1]), (90, [1])):
            seen.clear()
            with deadline.until(at):
                assert server_mod._port_open("http://127.0.0.1:1/v1") is False
            assert seen == want, (at, seen)


def test_docker_commands_around_a_test_run_cannot_wait_forever():
    from agent_loop import deadline
    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd[1], kw.get("timeout")))
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        if cmd[1] == "kill":
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout") or 0)
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    ws = _SCRATCH / "docker-waits"
    ws.mkdir(parents=True, exist_ok=True)
    stop = checks.DOCKER_STOP_TIMEOUT
    for at, look, run in ((None, sandbox.INSPECT_TIMEOUT, checks.CONFIG["project_test_timeout"]), (127, 27, 5)):
        seen.clear()
        with mock.patch.object(deadline, "_clock", lambda: 100.0), deadline.until(at), _docker_mode(), \
                mock.patch.object(checks.time, "sleep", lambda s: None), mock.patch.object(sandbox.subprocess, "run", fake_run):
            # the kill hangs too: the result is still the test run's own
            assert sandbox.run_project_tests(ws, "pytest", []) == (False, f"timeout after {run:g}s"), at
            assert seen == [("image", look), ("run", run), ("kill", stop), ("rm", stop)], (at, seen)
            seen.clear()
            limit = checks.TEST_TIMEOUT if at is None else 5
            assert checks.run_tests("x = 1", ["assert x"]) == (False, f"timeout after {limit:g}s"), at
            assert seen == [("run", limit), ("kill", stop), ("rm", stop)], (at, seen)


def test_a_container_that_cannot_be_killed_yet_is_removed_after_a_moment():
    for name, kill_code, want in (("running", 0, ["kill"]), ("still being created", 1, ["kill", "sleep", "rm"])):
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd[1])
            assert cmd[-1] == "box" and (cmd[1] != "rm" or "-f" in cmd), cmd
            return SimpleNamespace(returncode=kill_code, stdout="", stderr="")
        with mock.patch.object(checks.subprocess, "run", fake_run), \
                mock.patch.object(checks.time, "sleep", lambda s: calls.append("sleep")):
            checks.stop_container("box")
        assert calls == want, (name, calls)


def test_the_report_says_so_when_the_run_limit_cuts_the_last_attempt():
    import json, pathlib, tempfile
    from agent_loop import deadline
    now = [0.0]

    class SlowWorker:
        def invoke(self, msg):
            now[0] += 250
            return SimpleNamespace(content=GOOD, usage_metadata={
                "input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    tmp = pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH))
    rows = (("the run limit cuts the last attempt", 300, 450, True), ("nothing is cut", 300, 900, False),
            ("the attempt limit cuts it", 200, 900, False))
    for index, (name, attempt_limit, run_limit, want) in enumerate(rows):
        now[0] = 0.0
        install()
        agent_nodes.MODELS["worker"] = SlowWorker()
        messages = []
        with mock.patch.object(deadline, "_clock", lambda: now[0]):
            report, path = evals.run_eval(_eval_tasks(tmp)[1:], 2, "last", out_root=tmp / str(index), progress=messages.append,
                                          attempt_limit=attempt_limit, run_limit=run_limit)
        assert len(report["results"]) == 2 and report["finished"] is True, (name, report)  # every attempt ran
        assert ("stopped" in report) is want, (name, report)
        assert json.loads(path.read_text(encoding="utf-8")).get("stopped") == report.get("stopped"), name
        if want:
            assert "run limit" in report["stopped"] and "last attempt" in report["stopped"], report["stopped"]
            assert messages[-1].startswith("stopped: "), messages


def test_an_attempt_cut_or_broken_in_its_escalation_call_still_counts_as_escalated():
    import pathlib, tempfile
    from agent_loop import deadline, trace
    spec = SimpleNamespace(task="x", tests=[], kind="code", query=None, max_papers=None,
                           project=None, test_command=None, requirements=[], protected=[])
    for step, want in ((100, "timeout"), (10, "error")):
        now = [0.0]

        class Dies:
            def invoke(self, prompt):
                now[0] += step
                raise RuntimeError("gone")

        def fake_run(*args, **kwargs):
            fine = SimpleNamespace(content="x", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
            trace.llm_call("worker", SimpleNamespace(invoke=lambda prompt: fine), "p")
            trace.llm_call("escalation", Dies(), "p")
        with mock.patch.object(deadline, "_clock", lambda: now[0]), mock.patch.object(evals, "run", fake_run):
            r = evals.run_attempt("t", spec, 1, "stamp", pathlib.Path(tempfile.mkdtemp(dir=_SCRATCH)), None, deadline_at=50)
        assert (r["result"], r["escalated"], r["laps"], r["total_tokens"]) == (want, True, 2, 2), r


def _tls_in_tls(now, shake=0, reads=0, writes=0, step=1.0):
    """(backend, socket, context) of an arXiv connection through an https proxy, total limit far off. The first
    start_tls (to the proxy) turns the plain socket into `socket`; the next is TLS on top of TLS. Each recv and
    sendall takes `step` seconds on the fake clock; the handshake and one read need `shake` and `reads` pieces,
    a write takes one call for each of `writes` bytes."""
    import httpx, socket, ssl
    from httpcore._backends.sync import SyncStream
    from agent_loop import deadline

    class Sock(ssl.SSLSocket):
        def __init__(self):
            self.calls, self.given, self.closed = [], None, False

        def settimeout(self, t):
            assert t is None or 0 < t <= deadline._MAX_WAIT, t
            self.given = t

        def _take(self, name):
            self.calls.append((name, self.given))
            if self.given is not None and step > self.given:
                now[0] += self.given
                raise socket.timeout("timed out")
            now[0] += step

        def recv(self, n, flags=0):
            self._take("recv")
            return b"x"

        def send(self, data, flags=0):
            self._take("send")
            return len(data)

        def close(self):
            self.closed = True

    class Context:
        def wrap_socket(self, plain, server_hostname=None):
            return sock

        def wrap_bio(self, incoming, outgoing, server_hostname=None):
            left = {"shake": shake, "reads": reads}

            def pieces(kind):
                if left[kind]:
                    left[kind] -= 1
                    raise ssl.SSLWantReadError(ssl.SSL_ERROR_WANT_READ, "want read")

            def read(n):
                pieces("reads")
                left["reads"] = reads
                return b"data"

            def write(data):
                outgoing.write(b"y")
                return 1

            return SimpleNamespace(do_handshake=lambda: pieces("shake"), read=read, write=write)

    sock = Sock()

    class Backend:
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            return SyncStream(SimpleNamespace(settimeout=lambda t: None, close=sock.close))

    transport = httpx.HTTPTransport(verify=deadline._ssl_context(), trust_env=False)
    transport._pool._network_backend = Backend()
    deadline.cut_sockets(transport)
    limit = deadline._Limit()
    limit.start(1000)
    deadline.limit_sockets(transport, limit)
    return transport._pool._network_backend, sock, Context()


def _through_proxy(backend, context, seconds):
    return backend.connect_tcp("127.0.0.1", 443, timeout=seconds).start_tls(context, "proxy", timeout=seconds)


def _tls_step(step, seconds, now, total=None, **pieces):
    """Run one `step` ("shake", "read" or "write") of 10 pieces with a timeout of `seconds`."""
    backend, sock, context = _tls_in_tls(now, **{{"shake": "shake", "read": "reads", "write": "writes"}[step]: 10},
                                         **pieces)
    if total is not None:
        backend._limit.start(total)
    stream = _through_proxy(backend, context, seconds)
    if step == "shake":
        stream.start_tls(context, "h", timeout=seconds)
    elif step == "read":
        stream.start_tls(context, "h", timeout=seconds).read(100, timeout=seconds)
    else:
        stream.start_tls(context, "h", timeout=seconds).write(b"z" * 10, timeout=seconds)


_TLS_STEPS = (("shake", "ConnectTimeout"), ("read", "ReadTimeout"), ("write", "WriteTimeout"))


def test_one_timeout_covers_a_whole_tls_in_tls_handshake_read_or_write():
    import httpcore
    from agent_loop import deadline
    for step, error in _TLS_STEPS:
        for seconds, total in ((3, None), (20, 3)):  # the step's own timeout, then the fetch's total
            now = [100.0]
            with mock.patch.object(deadline, "_clock", lambda: now[0]):
                _fails_with(getattr(httpcore, error), lambda: _tls_step(step, seconds, now, total))
            assert now[0] == 103.0, (step, seconds, total, now)


def test_a_tls_in_tls_step_that_outlasts_the_attempt_raises_attempt_timeout():
    from agent_loop import deadline
    for step, _ in _TLS_STEPS:
        now = [100.0]
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(102):
            _fails_with(deadline.AttemptTimeout, lambda: _tls_step(step, 20, now))
        assert now[0] == 102.0, (step, now)


def test_each_later_tls_in_tls_read_and_write_gets_a_fresh_timeout():
    from agent_loop import deadline
    now = [100.0]
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        backend, sock, context = _tls_in_tls(now, reads=2, writes=2)
        stream = _through_proxy(backend, context, 3).start_tls(context, "h", timeout=3)
        for _ in range(3):
            assert stream.read(100, timeout=3) == b"data"
            stream.write(b"zz", timeout=3)
    assert now[0] == 112.0 and not sock.closed, (now, sock.calls)


def test_a_failed_tls_in_tls_handshake_closes_the_socket():
    import httpcore, ssl
    from agent_loop import deadline
    other = ValueError("no OSError")

    def failing(error):
        def handshake():
            raise error
        return SimpleNamespace(wrap_bio=lambda *a, **k: SimpleNamespace(do_handshake=handshake))

    for name, error, want in (("timeout", None, httpcore.ConnectTimeout),
                              ("TLS error", ssl.SSLError("bad record"), httpcore.ConnectError),
                              ("no OSError", other, ValueError)):
        now = [100.0]
        with mock.patch.object(deadline, "_clock", lambda: now[0]):
            backend, sock, context = _tls_in_tls(now, shake=10)
            stream = _through_proxy(backend, context, 3)
            if error is not None:
                context = failing(error)
            try:
                stream.start_tls(context, "h", timeout=3)
            except Exception as exc:
                assert type(exc) is want, (name, exc)
                assert error is not other or exc is other, (name, exc)
            else:
                raise AssertionError(f"{name}: the handshake did not fail")
        assert sock.closed, name


def test_the_tls_in_tls_socket_is_not_called_with_no_time_left_and_never_waits_too_long():
    import socket
    from agent_loop import deadline
    now = [100.0]
    calls = []
    real = SimpleNamespace(settimeout=lambda t: calls.append(("settimeout", t)), recv=lambda n: b"r",
                           send=lambda data: calls.append(("send", bytes(data))) or len(data), fileno=lambda: 7)
    with mock.patch.object(deadline, "_clock", lambda: now[0]):
        sock = deadline._TimedSocket(real)
        for late in (1, 2):  # exactly at the end, then past it
            sock.settimeout(1)
            now[0] += late
            _fails_with(socket.timeout, lambda: sock.recv(1))
            _fails_with(socket.timeout, lambda: sock.sendall(b"a"))
        sock.sendall(b"")  # nothing to send: what was already read is not thrown away
        assert calls == [], calls
        sock.settimeout(None)
        sock.sendall(b"a")
        sock.settimeout(deadline._MAX_WAIT * 2)
        assert sock.recv(1) == b"r" and sock.fileno() == 7
    assert calls == [("settimeout", None), ("send", b"a"), ("settimeout", deadline._MAX_WAIT)], calls


def test_plain_and_single_tls_streams_keep_their_timeouts():
    import httpx, socket
    from httpcore._backends.sync import SyncStream
    from agent_loop import deadline
    seen = []

    def sock(name):
        return SimpleNamespace(settimeout=lambda t: seen.append((name, t)), recv=lambda n: b"r",
                               close=lambda: None)

    plain, wrapped = sock("plain"), sock("tls")

    class Context:
        def wrap_socket(self, given, server_hostname=None):
            assert given is plain
            return wrapped

    class Backend:
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            return SyncStream(plain)

    transport = httpx.HTTPTransport(verify=deadline._ssl_context(), trust_env=False)
    transport._pool._network_backend = Backend()
    deadline.cut_sockets(transport)
    with mock.patch.object(deadline, "_clock", lambda: 100.0):  # a read sets the time left, on this clock
        stream = transport._pool._network_backend.connect_tcp("h", 1, timeout=9)
        assert stream.read(1, timeout=5) == b"r"
        assert stream.start_tls(Context(), "h", timeout=6).read(1, timeout=7) == b"r"
    assert seen == [("plain", 5), ("plain", 6), ("tls", 7)], seen


def test_cut_sockets_fails_loudly_without_httpcores_tls_in_tls_stream():
    import httpx
    from httpcore._backends import sync
    from agent_loop import deadline
    transport = httpx.HTTPTransport(verify=deadline._ssl_context(), trust_env=False)
    with mock.patch.dict(sync.__dict__):
        del sync.__dict__["TLSinTLSStream"]
        _fails_with(ImportError, lambda: deadline.cut_sockets(transport))


def test_the_limit_and_deadline_transports_take_no_certificates_from_the_environment():
    """Fails on trust_env=True: httpx then loads SSL_CERT_FILE as the context is built."""
    from agent_loop import deadline
    missing = os.path.join(os.path.dirname(os.path.abspath(__file__)), "no-such-cert.pem")
    for name, make in (("limit", deadline.LimitTransport), ("deadline", deadline.DeadlineTransport)):
        deadline._ssl_context.cache_clear()  # a context built earlier would hide what this one reads
        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": missing}):
            try:
                make().close()
            except OSError as exc:
                raise AssertionError(f"{name}: read SSL_CERT_FILE") from exc


def test_all_transports_share_one_ssl_context_that_checks_certificates():
    import ssl
    from agent_loop import deadline
    deadline._ssl_context.cache_clear()
    real, built = ssl.create_default_context, []

    def create(*args, **kwargs):
        built.append(real(*args, **kwargs))
        return built[-1]
    with mock.patch.object(ssl, "create_default_context", create):
        transports = [make() for make in (deadline.LimitTransport, deadline.DeadlineTransport) * 3]
    assert len(built) == 1, len(built)
    used = [getattr(t, "_inner", t)._pool._ssl_context for t in transports]
    assert all(context is built[0] for context in used), used
    assert built[0].verify_mode == ssl.CERT_REQUIRED and built[0].check_hostname is True


def test_importing_the_deadline_module_builds_no_ssl_context():
    code = ("import ssl\n"
            "def refuse(*args, **kwargs): raise SystemExit('a context was built at import')\n"
            "ssl.create_default_context = refuse\n"
            "import agent_loop.deadline\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=os.path.dirname(os.path.abspath(__file__)),
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


def test_a_network_error_at_the_deadline_is_an_attempt_timeout():
    """With no time left ssl raises SSLWantReadError, an OSError, which httpcore maps to a network error."""
    import httpcore
    from agent_loop import deadline
    now = [100.0]

    def fail(error, at):
        now[0] = at
        raise error("The operation did not complete (read)")

    for name, error in (("connect", httpcore.ConnectError), ("read", httpcore.ReadError),
                        ("write", httpcore.WriteError)):
        for at, want in ((102.0, deadline.AttemptTimeout), (101.0, error)):
            now[0] = 100.0
            stream = deadline._DeadlineStreamOfSocket(SimpleNamespace(
                read=lambda n, timeout=None: fail(error, at), write=lambda b, timeout=None: fail(error, at)))
            backend = deadline._DeadlineBackend(SimpleNamespace(connect_tcp=lambda *a, **k: fail(error, at)))
            call = {"connect": lambda: backend.connect_tcp("h", 1, timeout=60),
                    "read": lambda: stream.read(1, timeout=60),
                    "write": lambda: stream.write(b"x", timeout=60)}[name]
            with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(102):
                _fails_with(want, call)


_WRITE_KINDS = ("plain", "single TLS", "TLS in TLS")


def _slow_writer(kind, now, seconds):
    """(stream, socket) of a `kind` of connection whose socket takes 2 bytes a second on the fake clock; like a
    real one, its sendall gives each send the whole timeout. `kind` "LimitTransport" is a plain one of its."""
    import httpx, socket, ssl
    from httpcore._backends.sync import SyncStream
    from httpcore._sync import connection_pool
    from agent_loop import deadline

    class Sock(ssl.SSLSocket):
        def __init__(self):
            self.sent, self.given = b"", None

        def settimeout(self, t):
            self.given = t

        def send(self, data, flags=0):
            if self.given is not None and self.given < 1:
                now[0] += self.given
                raise socket.timeout("timed out")
            now[0] += 1
            self.sent += bytes(data[:2])
            return len(data[:2])

        def sendall(self, data, flags=0):
            while data:
                data = data[self.send(data):]

    sock = Sock()
    context = SimpleNamespace(
        wrap_socket=lambda plain, server_hostname=None: sock,
        wrap_bio=lambda incoming, outgoing, server_hostname=None: SimpleNamespace(
            do_handshake=lambda: None, write=outgoing.write))
    first = SimpleNamespace(settimeout=lambda t: None) if kind == "single TLS" else sock
    net = SimpleNamespace(connect_tcp=lambda *a, **k: SyncStream(first))
    with mock.patch.object(connection_pool, "SyncBackend", lambda: net):
        if kind == "LimitTransport":
            transport = deadline.LimitTransport()
            transport._limit.start(1000)
        else:
            transport = httpx.HTTPTransport(verify=deadline._ssl_context(), trust_env=False)
            deadline.cut_sockets(transport)
            limit = deadline._Limit()
            limit.start(1000)
            deadline.limit_sockets(transport, limit)
    stream = transport._pool._network_backend.connect_tcp("127.0.0.1", 443, timeout=seconds)
    if kind in ("single TLS", "TLS in TLS"):
        stream = stream.start_tls(context, "h", timeout=seconds)
    return stream, sock


def test_one_timeout_covers_a_whole_write_however_few_bytes_each_send_takes():
    import httpcore
    from agent_loop import deadline
    for kind in (*_WRITE_KINDS, "LimitTransport"):
        for seconds, sent in ((3, b"abcdef"), (9, b"abcdefghij")):
            now = [100.0]
            with mock.patch.object(deadline, "_clock", lambda: now[0]):
                stream, sock = _slow_writer(kind, now, seconds)
                write = lambda: stream.write(b"abcdefghij", timeout=seconds)
                if seconds == 3:
                    _fails_with(httpcore.WriteTimeout, write)
                else:
                    write()
            assert sock.sent == sent and now[0] == 100.0 + len(sent) / 2, (kind, seconds, sock.sent, now)


def test_a_write_in_small_sends_that_outlasts_the_attempt_raises_attempt_timeout():
    from agent_loop import deadline
    for kind in _WRITE_KINDS:
        now = [100.0]
        with mock.patch.object(deadline, "_clock", lambda: now[0]), deadline.until(102):
            stream, sock = _slow_writer(kind, now, 20)
            _fails_with(deadline.AttemptTimeout, lambda: stream.write(b"abcdefghij", timeout=20))
        assert sock.sent == b"abcd" and now[0] == 102.0, (kind, sock.sent, now)


def test_each_limited_transport_wraps_its_sockets_once():
    from agent_loop import deadline, research

    def wrappers(transport):
        layer, count = transport._pool._network_backend, 0
        while layer is not None:
            count += isinstance(layer, deadline._WholeStepBackend)
            layer = getattr(layer, "_inner", None)
        return count

    with mock.patch.dict(os.environ):
        for name in _NO_PROXY_ENV:
            os.environ.pop(name, None)
        os.environ["HTTPS_PROXY"] = "http://127.0.0.1:9"
        with research._client() as client:
            transports = [t for t in (client._transport, *client._mounts.values()) if t is not None]
            assert len(transports) > 1 and [wrappers(t) for t in transports] == [1] * len(transports)
    assert wrappers(deadline.LimitTransport()) == 1


def test_a_tls_socket_with_no_time_left_wants_more_and_that_is_a_timeout():
    """ssl then raises SSLWantReadError or SSLWantWriteError, and httpcore swallows the WriteError it maps those to."""
    import httpcore, httpx, ssl
    from httpcore._backends.sync import SyncStream
    from agent_loop import deadline
    want_read, want_write = ssl.SSLWantReadError(2, "want read"), ssl.SSLWantWriteError(3, "want write")
    other, bad_tls = OSError("reset"), ssl.SSLError(1, "bad record mac")

    def stream_of(kind, raised, closed):
        """(stream, context): connected and through its handshake, or for "first handshake" not yet through it."""
        class Sock(ssl.SSLSocket):
            def __init__(self):
                pass

            def settimeout(self, t):
                pass

            def send(self, data, flags=0):
                raise raised

            def recv(self, n, flags=0):
                raise raised

            def close(self):
                pass

        def wrap_bio(incoming, outgoing, server_hostname=None):
            def read(n):
                raise ssl.SSLWantReadError(ssl.SSL_ERROR_WANT_READ, "want read")

            return SimpleNamespace(do_handshake=lambda: None, read=read, write=outgoing.write)

        sock = Sock()
        def wrap_socket(plain, server_hostname=None):
            if kind == "first handshake":
                raise raised
            return sock

        context = SimpleNamespace(wrap_socket=wrap_socket, wrap_bio=wrap_bio)
        first = sock
        if kind != "TLS in TLS":
            first = SimpleNamespace(settimeout=lambda t: None, close=lambda: closed.append(True))
        transport = httpx.HTTPTransport(verify=deadline._ssl_context(), trust_env=False)
        transport._pool._network_backend = SimpleNamespace(connect_tcp=lambda *a, **k: SyncStream(first))
        deadline.cut_sockets(transport)
        stream = transport._pool._network_backend.connect_tcp("127.0.0.1", 443, timeout=3)
        if kind != "first handshake":
            stream = stream.start_tls(context, "h", timeout=3)
        return stream, context

    write = lambda stream, context: stream.write(b"abc", timeout=3)
    read = lambda stream, context: stream.read(10, timeout=3)
    shake = lambda stream, context: stream.start_tls(context, "h", timeout=3)
    for name, kind, call, raised, want in (
            ("write, want write", "single TLS", write, want_write, httpcore.WriteTimeout),
            ("write, want read", "single TLS", write, want_read, httpcore.WriteTimeout),
            ("write, other", "single TLS", write, other, httpcore.WriteError),
            ("write, bad TLS", "single TLS", write, bad_tls, httpcore.WriteError),
            ("tunnel write, want write", "TLS in TLS", write, want_write, httpcore.WriteTimeout),
            ("tunnel write, want read", "TLS in TLS", write, want_read, httpcore.WriteTimeout),
            ("tunnel write, other", "TLS in TLS", write, other, httpcore.WriteError),
            ("tunnel write, bad TLS", "TLS in TLS", write, bad_tls, httpcore.WriteError),
            ("tunnel read, want read", "TLS in TLS", read, want_read, httpcore.ReadTimeout),
            ("tunnel read, want write", "TLS in TLS", read, want_write, httpcore.ReadTimeout),
            ("tunnel read, other", "TLS in TLS", read, other, httpcore.ReadError),
            ("tunnel read, bad TLS", "TLS in TLS", read, bad_tls, httpcore.ReadError),
            ("read, want read", "single TLS", read, want_read, httpcore.ReadTimeout),
            ("read, want write", "single TLS", read, want_write, httpcore.ReadTimeout),
            ("read, other", "single TLS", read, other, httpcore.ReadError),
            ("read, bad TLS", "single TLS", read, bad_tls, httpcore.ReadError),
            ("handshake, want read", "first handshake", shake, want_read, httpcore.ConnectTimeout),
            ("handshake, want write", "first handshake", shake, want_write, httpcore.ConnectTimeout),
            ("handshake, other", "first handshake", shake, other, httpcore.ConnectError),
            ("handshake, bad TLS", "first handshake", shake, bad_tls, httpcore.ConnectError)):
        closed = []
        stream, context = stream_of(kind, raised, closed)
        try:
            call(stream, context)
        except Exception as exc:
            assert type(exc) is want, (name, exc)
        else:
            raise AssertionError(f"{name}: nothing was raised")
        assert closed or kind != "first handshake", name


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    skipped = 0
    for fn in tests:
        try:
            fn()
        except unittest.SkipTest as exc:
            print(f"{fn.__name__}: skipped ({exc})")
            skipped += 1
            continue
        print(f"{fn.__name__}: ok")
        passed += 1
    summary = f"{passed} offline checks passed"
    if skipped:
        summary += f", {skipped} skipped"
    print(summary)
