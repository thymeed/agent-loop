"""Append-only trace of a run: what each model was asked and what it answered.

One JSON object per line in runs/<thread>/trace.jsonl, read by the dashboard. The files hold
your prompts (including project code), so they stay local under the gitignored runs/ and
key-shaped strings are redacted before anything is written.
"""
import json
import threading
import time
from pathlib import Path

from . import deadline, server
from .config import CONFIG, OffGpuError, ollama_models_off_gpu
from .state import merge_usage, usage
from .workspace import SECRET_CONTENT

MAX_TEXT = 50_000       # one prompt or reply; longer text is cut
MAX_UPDATE_TEXT = 4_000  # one field of a node update
_lock = threading.Lock()
_sink: Path | None = None  # one run at a time per process, evals included
_spent: dict = {}  # the state's `tokens` shape: returned calls, lost laps and failed escalations since start_count()


def begin(path: Path | None) -> None:
    """Send events to `path` (None turns tracing off)."""
    global _sink
    _sink = path
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)


def start_count() -> dict:
    """Start a fresh token count and return it; llm_call fills it in. A run that raises returns no
    state, and a node that raises records none of its own calls, so this is what is left to report."""
    global _spent
    _spent = {}
    return _spent


def clean(value, limit: int = MAX_TEXT) -> str:
    text = SECRET_CONTENT.sub("[redacted]", str(value))
    if len(text) > limit:
        text = text[:limit] + f"\n... ({len(text)} chars, cut)"
    return text


def emit(event: str, **fields) -> None:
    if _sink is None:
        return
    line = json.dumps({"ts": round(time.time(), 3), "event": event, **fields}, ensure_ascii=False)
    with _lock:
        # newline="\n": one complete line per event, even on Windows, so a reader can tell
        # a finished line from one still being written.
        with open(_sink, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")


RETRY_WAIT = 5.0  # seconds before the one retry of a transient server error


def is_repeat_abort(exc: Exception) -> bool:
    """Ollama aborting a generation that got stuck repeating tokens (status -1)."""
    return getattr(exc, "status_code", None) == -1 and "repeat limit" in str(exc).lower()


def _transient(exc: Exception) -> bool:
    """A failure worth one more try: a server-side error (5xx) such as Ollama's occasional CUDA
    crash, or Ollama aborting a generation that got stuck repeating tokens (status -1; sampling is
    random, so a second try usually comes out differently)."""
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or isinstance(status, bool):
        return False
    return status in (500, 502, 503, 504) or is_repeat_abort(exc)


def _check_gpu(role: str, model_of: str | None, started: float, ran: dict) -> None:
    """Under ollama_gpu_only, stop the run if the call just made left a model partly on the CPU.
    `ran` is what the call used, kept if the deadline cuts the check."""
    spec = CONFIG["models"].get(model_of or role, "")
    if not (CONFIG.get("ollama_gpu_only") and spec.startswith("ollama:")) or deadline.expired():
        return
    try:
        off = ollama_models_off_gpu(spec.partition(":")[2])  # right after the call, while that model is loaded
        if off:
            raise OffGpuError(f"Ollama ran {', '.join(off)} partly on the CPU; ollama_gpu_only stops the run")
    except OffGpuError as exc:
        emit("llm_error", role=role, seconds=round(time.monotonic() - started, 2), error=clean(str(exc), 400))
        raise
    except deadline.AttemptTimeout as exc:
        # the check was cut by the deadline, but the call had already returned: its tokens are kept
        emit("llm_error", role=role, seconds=round(time.monotonic() - started, 2), error=clean(str(exc), 400))
        name = "escalate" if role == "escalation" else role  # the name the node reports its tokens under
        _spent.update(merge_usage(_spent, {name: ran}))
        raise


def _record_error(role: str, started: float, exc: Exception) -> None:
    emit("llm_error", role=role, seconds=round(time.monotonic() - started, 2),
         error=clean(f"{type(exc).__name__}: {exc}", 400))
    # a failed escalation call still ran: the attempt's result counts it as escalated
    # (other failed calls, bar a lost lap and an answer thrown away, add no tokens or laps)
    if role == "escalation":
        _spent.update(merge_usage(_spent, {"escalate": {"calls": 1}}))


def check_served(key: str, answered: bool = False) -> bool:
    """`EscalationServer.check_served` for `key`'s openai: model. True with no request for any other provider."""
    spec = CONFIG["models"].get(key, "")
    return spec.partition(":")[0] != "openai" or server.SERVER.check_served(key, spec, answered)


def llm_call(role: str, model, prompt: str, model_of: str | None = None, confirmed: bool = False):
    """model.invoke(prompt), recorded as llm_start / llm_end (or llm_error).

    `model_of` names the config role whose model answers when the trace role is a different name
    (the reflection step is traced as "reflect" and answered by the worker's model).
    A transient server error is retried exactly once, after a short wait, and the retry is
    recorded as llm_retry. Any other error, or a second failure, propagates. Before the retry an openai:
    server is checked again (the first call's check is the caller's, and `confirmed` is its result); its refusal
    propagates as it is. Unless the last check before the call saw the model listed, the server must list it after
    the answer, or the answer is thrown away, the check's error propagates and the call is counted with its tokens.
    A worker or reviewer call whose second try hit the repeat limit is still counted, as one call with
    no tokens: the node turns it into a lost lap."""
    emit("llm_start", role=role, model=CONFIG["models"].get(model_of or role, "?"), prompt=clean(prompt))
    started = time.monotonic()
    for attempt in (1, 2):
        try:
            resp = model.invoke(prompt)
            break
        except Exception as exc:
            # past the attempt's deadline, no retry, whatever the error
            if attempt == 1 and _transient(exc) and not deadline.expired():
                left = deadline.remaining()  # not `cap`: raising here would skip the record of this call below
                wait = RETRY_WAIT if left is None else max(0.0, min(RETRY_WAIT, left))
                emit("llm_retry", role=role, wait=wait, error=clean(f"{type(exc).__name__}: {exc}", 400))
                time.sleep(wait)
                if not deadline.expired():
                    try:
                        confirmed = check_served(model_of or role)  # the server may serve another model by now
                    except Exception as refused:  # no model error: no lost lap and no further try
                        _record_error(role, started, refused)
                        raise
                    continue
            lost_lap = role in ("worker", "reviewer") and is_repeat_abort(exc) and not deadline.expired()
            if lost_lap:
                _check_gpu(role, model_of, started, usage(None))  # the model ran, so this still applies
            _record_error(role, started, exc)
            if lost_lap:
                _spent.update(merge_usage(_spent, {role: usage(None)}))
            if deadline.expired() and not isinstance(exc, deadline.AttemptTimeout):
                raise deadline.AttemptTimeout("the attempt ran past its deadline during a model call") from exc
            raise
    if not confirmed:  # nothing was loaded before the call: who answered is known only now
        try:
            check_served(model_of or role, answered=True)
        except Exception as refused:  # the model ran: its call and tokens count, but the answer is not used
            emit("llm_error", role=role, seconds=round(time.monotonic() - started, 2),
                 error=clean(f"{type(refused).__name__}: {refused}", 400))
            _spent.update(merge_usage(_spent, {"escalate" if role == "escalation" else role: usage(resp)}))
            raise
    _check_gpu(role, model_of, started, usage(resp))
    name = "escalate" if role == "escalation" else role  # the name the node reports its tokens under
    _spent.update(merge_usage(_spent, {name: usage(resp)}))
    meta = getattr(resp, "usage_metadata", None) or {}
    emit("llm_end", role=role, seconds=round(time.monotonic() - started, 2), reply=clean(resp.content),
         tokens={k: int(meta.get(k) or 0) for k in ("input_tokens", "output_tokens", "total_tokens")})
    return resp


# Fields already recorded elsewhere in the trace, or too bulky to repeat on every node.
_SKIP = {"tokens", "work", "code", "plan"}


def summarize_update(update) -> dict:
    """A node's state update, trimmed for the trace."""
    out = {}
    for key, value in (update or {}).items():
        if key in _SKIP:
            continue
        if key == "sources":
            out[key] = [p.get("id", "?") for p in value]
        elif isinstance(value, str):
            out[key] = clean(value, MAX_UPDATE_TEXT)
        elif isinstance(value, list):
            out[key] = [clean(v, 500) for v in value][:50]
        else:
            out[key] = value
    return out
