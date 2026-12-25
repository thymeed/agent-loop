import re
import shutil
from pathlib import Path

from langgraph.graph import END
from langgraph.types import interrupt

from . import research, sandbox, trace, workspace
from .checks import TESTS, extract_code, run_tests
from .config import CONFIG, make_llm, unload_ollama_models
from .server import SERVER
from .state import State, usage

MAX_REJECTIONS = CONFIG["max_rejections"]
APPROVED_TAG = "APPROVED"
MAX_PATCH_CHARS = 6000
# A reply stopped for repeating (trace.is_repeat_abort) costs a lap; fixed texts, never the server's.
WORK_ERROR = "the worker's reply was stopped because it kept repeating itself; a shorter answer is needed"
REVIEW_ABORTED = "REJECTED: no review was given because the reply was stopped for repeating."

# Owner calls at the interrupt that end the run instead of asking for another lap.
STOP_WORDS = {"stop", "quit", "end", "halt", "abort"}
ACCEPT_WORDS = {"accept", "approve", "ship"}

# One chat model per role; tests swap entries for fakes.
MODELS = {role: make_llm(spec, CONFIG["model_options"].get(role)) for role, spec in CONFIG["models"].items()}


_THINK_TAG = re.compile(r"<think>", re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)  # never closed: a token cap cut it off
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)


def strip_think(text: str) -> str:
    """The reply without the model's reasoning.

    Thinking models (qwen3 and friends) return their reasoning inside <think> tags unless the
    client separates it. Reasoning often contains draft code blocks, so it must never be parsed
    for answers: file blocks inside it would otherwise be written to the workspace."""
    text = text or ""
    kept, pos = [], 0
    for start, end in workspace.match_pairs(_THINK_TAG, _THINK_CLOSE, text):
        kept.append(text[pos:start.start()])
        pos = end.end()
    text = _THINK_OPEN.sub("", "".join(kept) + text[pos:])
    parts = _THINK_CLOSE.split(text)  # a lone closing tag: everything before it was reasoning
    return parts[-1].strip()


def answer_text(resp) -> str:
    """What a model actually answered: its reply with the reasoning removed."""
    return strip_think(str(resp.content))


def _checked_call(role: str, model_of: str | None = None):
    """The model call of `role` (answered by `model_of`'s model), handed out only once an openai: server showed
    that it serves that model, or has nothing loaded (llm_call then checks the answer). The check is made here,
    so a caller's `try` around the call never covers it."""
    key = model_of or role
    confirmed = trace.check_served(key)
    return lambda prompt: trace.llm_call(role, MODELS[key], prompt, model_of=model_of, confirmed=confirmed)


def lead(s: State):
    if "no_plan" in CONFIG["prompt_variants"]:  # experiment: the worker gets no plan, and no call is made
        return {"plan": "none", "tokens": {"lead": {"input": 0, "output": 0, "total": 0, "calls": 0}}}
    msg = (
        f"Task: {s['task']}\n"
        "Write a short numbered plan (max 6 steps) to solve the task. "
        "No code, no preamble."
    )
    resp = _checked_call("lead")(msg)
    return {"plan": answer_text(resp), "tokens": {"lead": usage(resp)}}


def search(s: State):
    """Research mode: fetch the papers the answer has to be grounded in."""
    papers = research.fetch_papers(s["query"], s.get("max_papers", 8))
    return {"sources": papers}


def is_research(s: State) -> bool:
    return s.get("type") == "research"


def is_project(s: State) -> bool:
    return s.get("type") == "project"


def after_lead(s: State):
    if is_research(s):
        return "search"
    return "prepare" if is_project(s) else "worker"


def prepare(s: State):
    """Project mode: copy the project into the workspace once; the original is never written."""
    if not is_project(s):
        return {}
    dest = Path(s["workspace"])
    if not dest.exists():  # a resumed run keeps the files the worker already changed
        partial = dest.with_name(dest.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        skipped = workspace.copy_project(Path(s["project_dir"]), partial,
                                         max_bytes=CONFIG["max_project_bytes"])
        workspace.replace(partial, dest)
        if skipped:
            print("note: not copied into the workspace (look like credentials): " + ", ".join(skipped))
    return {}


def _protected(s: State):
    """The task's protected globs; a missing key means the defaults, an empty list means none."""
    protected = s.get("protected")
    return workspace.DEFAULT_PROTECTED if protected is None else protected


def apply(s: State):
    """Project mode: write the worker's file blocks into the workspace, safely."""
    if not is_project(s):
        return {}
    result = workspace.apply_blocks(Path(s["workspace"]), s.get("work", ""),
                                    protected=_protected(s), original=Path(s["project_dir"]))
    return {"changed": sorted(set(s.get("changed", [])) | set(result.written)),
            "apply_errors": result.errors, "apply_notes": result.skipped}


def _example_path(s: State) -> str:
    """The file-block example's path: the first workspace .py file the worker may edit (not an
    __init__.py), else pkg/module.py."""
    if "real_path_example" in CONFIG["prompt_variants"]:
        for name in workspace.project_files(Path(s["workspace"])):
            if (name.endswith(".py") and Path(name).name != "__init__.py"
                    and not workspace.is_protected(name, _protected(s))):
                return name
    return "pkg/module.py"


def _worker_prompt(s: State) -> str:
    if is_project(s):
        context = workspace.build_context(Path(s["workspace"]), budget=CONFIG["max_context_chars"])
        return (
            f"Task: {s['task']}\n"
            f"Plan: {s['plan']}\n\n"
            f"{context}\n"
            f"Last review: {s.get('review', 'none')}\n"
            f"Last test run:\n{s.get('test_output', 'none')}\n\n"
            "Change the project so the task is done and its tests pass. Reply with one fenced "
            "block per file you change or create. The fence's info string is the file path "
            "and the block holds the COMPLETE new file, for example:\n"
            f"```{_example_path(s)}\n<entire file>\n```\n"
            "Use paths relative to the project root, only files inside the project, and no "
            "other fenced blocks."
            + ("\nTest files and test configuration (test_*.py, tests/, conftest.py, pytest.ini, "
               "pyproject.toml, ...) are read-only: fix the code so the existing tests pass."
               if _protected(s) else "")
        )
    if is_research(s):
        return (
            f"Task: {s['task']}\n"
            f"Plan: {s['plan']}\n"
            f"Papers (your ONLY allowed source):\n{research.format_papers(s['sources'])}\n\n"
            f"Last review: {s.get('review', 'none')}\n"
            f"Last citation check: {s.get('test_output', 'none')}\n"
            "Answer the task using only these papers. Support every claim by citing the paper "
            'as [arXiv:ID] and copying an exact phrase of at least 4 words from its abstract '
            'in double quotes in the same paragraph. Every paper you cite needs at least one '
            "such quote. Do not use outside knowledge and do not cite other papers."
        )
    return (
        f"Task: {s['task']}\n"
        f"Plan: {s['plan']}\n"
        f"Last review: {s.get('review', 'none')}\n"
        "Write the solution."
    )


REFLECT_WORK_CHARS = 6000    # how much of the last attempt the reflection prompt shows
REFLECT_OUTPUT_CHARS = 3000  # how much of the check output (its end, where pytest's summary is)
REFLECT_MAX_CHARS = 1500     # how much of the reflection the next prompt keeps


def reflection(s: State) -> tuple[str, dict]:
    """The `reflect` variant (off by default): after a red lap, the worker's model writes a few lines on what
    the last attempt got wrong, and the next prompt shows them. Returns (note, token counts); ("", {}) when
    the variant is off, on the first lap, or when the last lap was green. The note is only ever text in a
    prompt: nothing parses it, and its length is capped."""
    if "reflect" not in CONFIG["prompt_variants"] or not s.get("work") or s.get("tests_passed"):
        return "", {}
    output = s.get("test_output") or "none"
    if len(output) > REFLECT_OUTPUT_CHARS:
        output = "... (cut)\n" + output[-REFLECT_OUTPUT_CHARS:]
    msg = (
        f"Task: {s['task']}\n\n"
        f"Your last attempt:\n{s['work'][:REFLECT_WORK_CHARS]}\n\n"
        f"What the checks reported:\n{output}\n\n"
        f"The reviewer said:\n{s.get('review', 'none')}\n\n"
        "The last attempt failed. In at most 6 short lines, say which cases or rules it got wrong, why, and "
        "exactly what to change next time. Do not write code."
    )
    resp = _checked_call("reflect", model_of="worker")(msg)
    return answer_text(resp).strip()[:REFLECT_MAX_CHARS], {"reflect": usage(resp)}


def _reflect_update(note: str) -> dict:
    """The state's `reflection` while the variant is on (empty when this lap had none, so an old note never lingers)."""
    return {"reflection": note} if "reflect" in CONFIG["prompt_variants"] else {}


def _with_reflection(prompt: str, note: str) -> str:
    if not note:
        return prompt
    return (prompt + "\n\nYour own notes on why the last attempt failed (written after it ran):\n" + note
            + "\nUse them for the next attempt.")


def worker(s: State):
    note, spent = reflection(s)
    call = _checked_call("worker")
    try:
        resp = call(_with_reflection(_worker_prompt(s), note))
    except Exception as exc:
        if not trace.is_repeat_abort(exc):
            raise
        work, work_error, used = "", WORK_ERROR, usage(None)
    else:
        work, work_error, used = answer_text(resp), "", usage(resp)
    return {"work": work, "work_error": work_error, "tokens": {"worker": used, **spent}, **_reflect_update(note)}


def escalate(s: State):
    """One attempt by the stronger model at the cap; its tokens are reported separately."""
    note, spent = reflection(s)  # before the server start: that unloads the Ollama model the note needs
    spec = CONFIG["models"].get("escalation", "ollama:")
    prompt = _with_reflection(_worker_prompt(s), note)
    if spec.partition(":")[0] == "ollama":
        resp = trace.llm_call("escalation", MODELS["escalation"], prompt)
    else:
        try:
            confirmed = SERVER.ensure_up(spec, CONFIG["escalation_server"])  # first: a failed start leaves Ollama alone
            unload_ollama_models()  # a server on this GPU needs the VRAM the idle Ollama models hold
            resp = trace.llm_call("escalation", MODELS["escalation"], prompt, confirmed=confirmed)
        finally:
            SERVER.shutdown()  # gives the GPU back to Ollama's next role; a server we did not start stays up
    return {"work": answer_text(resp), "work_error": "", "escalated": True,
            "tokens": {"escalate": usage(resp), **spent}, **_reflect_update(note)}


def check(s: State):
    """Deterministic gate: run the code against the tests, or verify the citations."""
    if s.get("work_error"):  # there is no reply: nothing is run, and nothing earlier counts for this lap
        failed = {"tests_passed": False, "test_output": s["work_error"]}
        return failed if is_research(s) or is_project(s) else {**failed, "code": ""}
    if is_research(s):
        passed, output = research.check_citations(s.get("work", ""), s["sources"])
        return {"tests_passed": passed, "test_output": output}
    if is_project(s):
        if s.get("apply_errors"):  # a reply that could not be applied is never tested as if it had been
            return {"tests_passed": False, "test_output":
                    "your reply could not be applied:\n- " + "\n- ".join(s["apply_errors"])}
        # Belt and braces: whatever got past apply, edited tests never count as a pass.
        tampered = workspace.protected_changes(Path(s["project_dir"]), Path(s["workspace"]),
                                               _protected(s))
        if tampered:
            return {"tests_passed": False, "test_output":
                    "protected test/config files differ from the original: " + ", ".join(tampered)}
        passed, output = sandbox.run_project_tests(
            Path(s["workspace"]), s.get("test_command", "pytest -q"), s.get("requirements", []))
        if s.get("apply_notes"):  # first, so the output tail cannot cut it off
            output = ("note: ignored edits to protected or credential files (fix the code, not the tests; "
                      "use another name for a new module):\n- "
                      + "\n- ".join(s["apply_notes"]) + "\n" + output)
        return {"tests_passed": passed, "test_output": output}
    code = extract_code(s.get("work", ""))
    passed, output = run_tests(code, s.get("tests"))
    return {"code": code, "tests_passed": passed, "test_output": output}


def reviewer(s: State):
    if is_project(s):
        patch = workspace.make_patch(Path(s["project_dir"]), Path(s["workspace"]))
        if len(patch) > MAX_PATCH_CHARS:
            patch = patch[:MAX_PATCH_CHARS] + "\n... (diff truncated)\n"
        msg = (
            f"Task: {s['task']}\n"
            f"Changes made to the project (unified diff):\n{patch or '(no changes)'}\n\n"
            f"Project tests: {'PASSED' if s.get('tests_passed') else 'FAILED'}\n"
            f"{s.get('test_output', '')}\n\n"
            "Judge whether the change does what the task asks, without breaking anything "
            "else. Your reply MUST start with the single word "
            f"{APPROVED_TAG} or REJECTED, then a short reason."
        )
    elif is_research(s):
        msg = (
            f"Task: {s['task']}\n"
            f"Answer:\n{s['work']}\n\n"
            f"Citation check: {'PASSED' if s.get('tests_passed') else 'FAILED'}\n"
            f"{s.get('test_output', '')}\n\n"
            "Judge whether the answer addresses the task and whether the claims follow "
            "from the quoted evidence. Your reply MUST start with the single word "
            f"{APPROVED_TAG} or REJECTED, then a short reason."
        )
    else:
        tests = s.get("tests") or TESTS
        msg = (
            f"Task: {s['task']}\n"
            f"Plan:\n{s['plan']}\n"
            f"Solution:\n{s['work']}\n\n"
            f"Automated tests run by the harness:\n" + "\n".join(tests) + "\n"
            f"Test result: {'PASSED' if s.get('tests_passed') else 'FAILED'}\n"
            f"Test output:\n{s.get('test_output', '')}\n\n"
            "Check the solution against the task. Your reply MUST start with the "
            f"single word {APPROVED_TAG} or REJECTED, then a short reason."
        )
    call = _checked_call("reviewer")
    try:
        resp = call(msg)
    except Exception as exc:
        if not trace.is_repeat_abort(exc):
            raise
        return {"review": REVIEW_ABORTED, "approved": False, "rejections": s.get("rejections", 0) + 1,
                "tokens": {"reviewer": usage(None)}}
    text = answer_text(resp)
    # The prompt asks for a reply that starts with the word, and models often write it as markdown
    # ("**APPROVED** ...", "- APPROVED", "1. APPROVED"), sometimes after a zero-width character or a BOM.
    # Only leading decoration is skipped, so "NOT APPROVED" is still a rejection.
    model_ok = re.sub(r"^(?:[\s*_`#>\u200b\u200c\u200d\u2060\ufeff]|[-+](?=\s)|\d{1,3}[.)](?=\s))+", "", text).upper()
    # The word must end there, by an allow-list: after APPROVED and any closing "*", "_" or "`", only the
    # end of the text, ordinary whitespace, a non-breaking space or one of . , : ; ! ? ) ] may follow. "APPROVED_NOT", "APPROVEDNOT",
    # "APPROVED-ish", "APPROVEDÉ" and "APPROVED" plus a zero-width or combining character are not approvals.
    model_ok = re.match(re.escape(APPROVED_TAG) + r"[*_`]*(?:\Z|[ \t\r\n\f\v\xa0]|[.,:;!?)\]])", model_ok) is not None
    tests_ok = bool(s.get("tests_passed"))
    if model_ok and not tests_ok:
        text += "\n[check] Overridden: automated tests failed."
    ok = model_ok and tests_ok
    return {
        "review": text,
        "approved": ok,
        "rejections": s.get("rejections", 0) + (0 if ok else 1),
        "tokens": {"reviewer": usage(resp)},
    }


CAPPED_OUTCOME = "capped: hit the cap, auto-stopped"
ACCEPTED_FLAGGED_OUTCOME = "accepted by `--resume` despite failing checks"


def ask_tai(s: State):
    choice = interrupt({
        "review": s["review"],
        "rejections": s["rejections"],
        "test_output": s.get("test_output", ""),
        "options": "reply exactly 'stop' or 'accept' to end the run; "
                   "anything longer is guidance and retries",
    })
    # --resume and the eval harness answer with {"text", "source": "flag"}; a typed or dashboard
    # reply is a plain string, so no owner's words can set the source.
    if isinstance(choice, dict):
        text, flagged = (choice.get("text") or "").strip(), choice.get("source") == "flag"
    else:
        text, flagged = (choice or "").strip(), False
    cmd = text.lower().strip(" .!?")
    plan = s["plan"] + "\nOwner call: " + text

    # Whole-reply match only: "accept the assert for now" is guidance, not a decision.
    if cmd in STOP_WORDS:
        if flagged:  # an automatic stop at the cap, not the owner deciding
            return {"plan": plan, "outcome": CAPPED_OUTCOME}
        return {"plan": plan, "outcome": f"stopped by owner: {text}"}
    if cmd in ACCEPT_WORDS:
        if flagged:
            return {"plan": plan, "outcome": f"{ACCEPTED_FLAGGED_OUTCOME}: {text}"}
        return {"plan": plan, "outcome": f"accepted by owner despite failing checks: {text}"}
    return {"plan": plan, "rejections": 0, "escalated": False}


def after_ask(s: State):
    """Owner can end the run here; otherwise send it back for another lap."""
    return END if s.get("outcome") else "worker"


def route(s: State):
    # Tests are the hard gate: a model "APPROVED" cannot override a red run.
    if s.get("approved") and s.get("tests_passed"):
        return END
    if s.get("rejections", 0) >= MAX_REJECTIONS:
        if "escalation" in MODELS and not s.get("escalated"):
            return "escalate"
        return "ask_tai"
    return "worker"
