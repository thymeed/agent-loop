"""Settings: built-in defaults, then config.yaml, then an optional experiment patch.

AGENT_LOOP_CONFIG names a small YAML *patch* that is layered over config.yaml, so an experiment
holds only what differs and cannot drift from the real config.
"""
import os
from pathlib import Path

import yaml

DEFAULTS = {
    "models": {
        "lead": "ollama:gemma3:4b",
        "worker": "ollama:qwen2.5-coder:7b",
        "reviewer": "ollama:qwen2.5-coder:7b",
    },
    "model_options": {},
    "escalation_server": None,
    "prompt_variants": [],
    "max_rejections": 3,
    "test_timeout": 15,
    "sandbox": "docker",
    "sandbox_image": "python:3.12-slim",
    "sandbox_memory": "256m",
    "sandbox_cpus": 1,
    "num_ctx": 8192,
    "max_project_bytes": 500_000,
    "max_context_chars": 12_000,
    "project_memory": "512m",
    "project_test_timeout": 120,
    "ollama_gpu_only": False,
}

LOCAL_CONFIG_NAME = "config.local.yaml"
# Set to "1", it makes load_config skip config.local.yaml. The test suite sets it, so no test can start
# the escalation server named in a developer's machine-local file.
NO_LOCAL_CONFIG_ENV = "AGENT_LOOP_NO_LOCAL_CONFIG"
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
DEFAULT_CONFIG_PATH = CONFIG_PATH

# The only per-role model options, each with its check. Anything else is an error: a typo in an
# experiment must not silently change what is being measured, and an option a model rejects
# (reasoning on a model that cannot think) must be opt-in per role.
MODEL_OPTION_RULES = {
    "reasoning": (lambda v: v is None or isinstance(v, bool), "true, false or null (the model's own default)"),
    "num_predict": (lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 32768,
                    "a whole number from 1 to 32768"),
    "temperature": (lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 2,
                    "a number from 0 to 2"),
}

# Prompt changes that only an experiment patch switches on (`prompt_variants`). The default is none,
# so the prompts are unchanged; an unknown name is an error, so a typo cannot measure the control.
PROMPT_VARIANTS = ("real_path_example", "no_plan", "reflect")


def override_path(env=None) -> Path | None:
    """The experiment patch named by AGENT_LOOP_CONFIG, or None.

    A named file that does not exist is an error: silently ignoring it would make an
    experiment measure the control."""
    named = (os.environ if env is None else env).get("AGENT_LOOP_CONFIG")
    if not named:
        return None
    path = Path(named).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"AGENT_LOOP_CONFIG points at a missing file: {named}")
    return path


def _layer(cfg: dict, source: Path) -> None:
    loaded = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{source.name}: expected a mapping at the top level")
    loaded = dict(loaded)
    cfg["models"].update(loaded.pop("models", None) or {})
    for role, options in (loaded.pop("model_options", None) or {}).items():
        if options is None:  # null clears the role's options (a patch cannot delete a key otherwise)
            if role not in cfg["models"]:  # a typo must not load as a silent no-op
                raise ValueError(f"model_options for {role!r}, which has no model")
            cfg["model_options"].pop(role, None)
            continue
        if not isinstance(options, dict):
            raise ValueError(f"model_options for {role!r} must be a mapping")
        cfg["model_options"].setdefault(role, {}).update(options)  # key by key, per role
    cfg.update(loaded)


def _check_model_options(cfg: dict) -> None:
    for role, options in cfg["model_options"].items():
        spec = cfg["models"].get(role)
        if spec is None:
            raise ValueError(f"model_options for {role!r}, which has no model")
        if spec.partition(":")[0] != "ollama":
            raise ValueError(f"model_options for {role!r}: options are only supported for ollama models")
        for key, value in options.items():
            if key not in MODEL_OPTION_RULES:
                raise ValueError(f"unknown model option {key!r} for {role!r} "
                                 f"(allowed: {', '.join(sorted(MODEL_OPTION_RULES))})")
            check, wanted = MODEL_OPTION_RULES[key]
            if not check(value):
                raise ValueError(f"model option {key!r} for {role!r} must be {wanted}, got {value!r}")


def _check_prompt_variants(cfg: dict) -> None:
    allowed = ", ".join(PROMPT_VARIANTS)
    if not isinstance(cfg["prompt_variants"], list):
        raise ValueError(f"prompt_variants must be a list of names (allowed: {allowed})")
    for name in cfg["prompt_variants"]:
        if not isinstance(name, str) or name not in PROMPT_VARIANTS:
            raise ValueError(f"unknown prompt variant {name!r} (allowed: {allowed})")


def _check_escalation_server(cfg: dict) -> None:
    """`escalation_server` is off (null) or {start: [command, args...], ready_timeout: seconds}."""
    server = cfg["escalation_server"]
    if server is None:
        return
    if not isinstance(server, dict) or set(server) - {"start", "ready_timeout"}:
        raise ValueError("escalation_server must be a mapping with only 'start' and 'ready_timeout'")
    start = server.get("start")
    if not (isinstance(start, list) and start and all(isinstance(a, str) and a for a in start)):
        raise ValueError("escalation_server.start must be a list: the command, then its arguments")
    timeout = server.setdefault("ready_timeout", 300)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError(f"escalation_server.ready_timeout must be a number of seconds above 0, got {timeout!r}")


def load_config(path: Path = CONFIG_PATH, env=None) -> dict:
    cfg = {**DEFAULTS, "models": dict(DEFAULTS["models"]),
           "model_options": {role: dict(o) for role, o in DEFAULTS["model_options"].items()},
           "prompt_variants": list(DEFAULTS["prompt_variants"])}
    if path.exists():
        _layer(cfg, path)
    local = path.with_name(LOCAL_CONFIG_NAME)  # machine-specific settings, ignored by git: layered before the patch
    skip_local = (os.environ if env is None else env).get(NO_LOCAL_CONFIG_ENV) == "1"
    cfg["local_config"] = local.is_file() and not skip_local  # only the fact is recorded, never the file or its path
    if cfg["local_config"]:
        _layer(cfg, local)
    override = override_path(env)
    if override is not None:
        _layer(cfg, override)
    cfg["override"] = override.name if override else None
    for role, spec in cfg["models"].items():  # before the options check, which reads the provider
        if not isinstance(spec, str):
            raise ValueError(f"models.{role} must be a 'provider:model' string, got {spec!r}")
        provider, sep, model = spec.partition(":")
        if provider not in ("ollama", "openai"):
            raise ValueError(f"models.{role}: unknown provider in {spec!r} (use 'ollama:<model>' or 'openai:<model>@<address>')")
        if not sep or not model.strip():
            raise ValueError(f"models.{role}: {spec!r} names no model (write 'ollama:<model>' or 'openai:<model>@<address>')")
        if provider == "openai":
            name, at, address = model.rpartition("@")
            if not at or not address.strip():
                raise ValueError(f"models.{role}: {spec!r} has no address (write 'openai:<model>@http://127.0.0.1:<port>/v1')")
            if not name.strip():
                raise ValueError(f"models.{role}: {spec!r} names no model (write 'openai:<model>@http://127.0.0.1:<port>/v1')")
    _check_model_options(cfg)
    _check_prompt_variants(cfg)
    _check_escalation_server(cfg)
    if not isinstance(cfg["ollama_gpu_only"], bool):
        raise ValueError(f"ollama_gpu_only must be true or false, got {cfg['ollama_gpu_only']!r}")
    if cfg["sandbox"] not in ("docker", "local"):
        raise ValueError(f"sandbox must be 'docker' or 'local', got {cfg['sandbox']!r}")
    if cfg["sandbox"] == "local" and (os.environ if env is None else env).get("AGENT_LOOP_ALLOW_LOCAL") != "1":
        # One config line must not be enough to run model-written code on this machine.
        raise ValueError(
            "sandbox: local runs model-written code with NO isolation (your files, your network, "
            "your account). Use sandbox: docker. If you really mean it, also set the environment "
            "variable AGENT_LOOP_ALLOW_LOCAL=1.")
    return cfg


LOOPBACK_HOSTS = ("127.0.0.1", "::1")  # not "localhost": the hosts file decides where that goes


def _require_loopback(base_url: str, spec: str) -> None:
    """Prompts and code go to this address, so it must be this machine. Nothing else is accepted."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(base_url)
        parts.port  # raises ValueError for a bad port
    except ValueError:
        raise ValueError(f"{spec!r}: {base_url!r} is not a valid address") from None
    if parts.scheme != "http" or parts.hostname not in LOOPBACK_HOSTS or parts.username or parts.password:
        raise ValueError(f"{spec!r}: the openai provider only talks to this machine "
                         f"(http://127.0.0.1 or http://[::1]), not {base_url!r}")


def make_llm(spec: str, options: dict | None = None):
    """Build a chat model from 'provider:model' and that role's (already validated) options."""
    provider, _, model = spec.partition(":")
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        # The transport cuts a request at the eval attempt's deadline and does nothing outside an attempt.
        from .deadline import DeadlineTransport
        # Ollama's default context is small and silently truncates long prompts.
        # trust_env=False: Ollama runs on this machine, so an HTTP_PROXY/ALL_PROXY in the environment
        # must not carry prompts and code elsewhere (httpx follows those variables by default).
        return ChatOllama(model=model, num_ctx=CONFIG["num_ctx"], client_kwargs={"trust_env": False},
                          sync_client_kwargs={"transport": DeadlineTransport()},
                          **(options or {}))
    if provider == "openai":
        # An OpenAI-compatible server on this machine, e.g. "openai:model@http://127.0.0.1:8080/v1".
        if options:  # the per-role options are Ollama's; load_config refuses them here, and so does this
            raise ValueError(f"{spec!r}: model options are only supported for ollama models")
        model, _, base_url = model.rpartition("@")
        if not model:
            raise ValueError(f"{spec!r}: write the model and its address as 'openai:<model>@http://127.0.0.1:<port>/v1'")
        _require_loopback(base_url, spec)
        base_url = base_url.rstrip("/")  # the client adds paths to it, as the model check does
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ValueError("the openai provider needs the optional package: pip install -r requirements-openai.txt") from exc
        # The address is this machine, so the client must not route it through a proxy from the
        # environment (HTTP_PROXY, ALL_PROXY, OPENAI_PROXY): that would send prompts and code elsewhere.
        import httpx
        from .deadline import DeadlineTransport
        # A local server needs no key; this value is never a real credential.
        return ChatOpenAI(model=model,
                          base_url=base_url,
                          api_key="not-needed-for-a-local-server",
                          max_retries=0,  # llm_call retries once itself, within the attempt's deadline
                          http_client=httpx.Client(trust_env=False, transport=DeadlineTransport()),
                          http_async_client=httpx.AsyncClient(trust_env=False),
                          openai_proxy=None)
    raise ValueError(f"unknown provider {provider!r} in {spec!r}")


class OffGpuError(RuntimeError):
    """An Ollama model ran (partly) on the CPU while `ollama_gpu_only` is set: the whole run stops."""


def _ollama_base() -> str | None:
    """This machine's Ollama address from OLLAMA_HOST, or None when it is not on this machine."""
    from urllib.parse import urlsplit
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    if "://" not in host:
        host = "http://" + host
    parts = urlsplit(host)
    if parts.hostname not in (*LOOPBACK_HOSTS, "localhost"):
        return None
    return f"{parts.scheme}://{parts.netloc}"


def _tagged(name: str) -> str:
    return name if ":" in name else name + ":latest"  # how Ollama lists a model named without a tag


def ollama_models_off_gpu(answered: str) -> list[str]:
    """Names of the loaded Ollama models that are not wholly in VRAM (`size_vram` below `size`).

    `answered` is the model that has just answered; it must be in the list, or nothing was checked.
    Fails closed: when the check cannot be made (Ollama not on this machine, not answering, an
    answer without the sizes, or `answered` not loaded), it raises OffGpuError, because the run
    must not go on unchecked."""
    import httpx
    from . import deadline
    try:
        base = _ollama_base()
    except ValueError as exc:  # a malformed OLLAMA_HOST
        raise OffGpuError(f"could not check where Ollama's models run: OLLAMA_HOST: {exc}") from exc
    if base is None:
        raise OffGpuError("ollama_gpu_only is set but Ollama is not on this machine, so its GPU use cannot be checked")
    limit = deadline.quick(5)
    try:
        # trust_env=False: same reason as the ChatOllama client, no proxy from the environment.
        with httpx.Client(transport=deadline.LimitTransport(), trust_env=False, timeout=limit) as client:
            models = client.get(f"{base}/api/ps").raise_for_status().json()["models"]
        off = [m["name"] for m in models if int(m["size_vram"]) < int(m["size"])]
        loaded = [_tagged(m["name"]) for m in models]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        # a request cut to the time left can time out a moment before the clock reaches the deadline
        if deadline.expired() or (limit < 5 and isinstance(exc, httpx.TimeoutException)):
            raise deadline.AttemptTimeout("the attempt ran past its deadline during the GPU check") from exc
        raise OffGpuError(f"could not check where Ollama's models run: {type(exc).__name__}: {exc}") from exc
    if _tagged(answered) not in loaded:
        raise OffGpuError(f"{answered} was not loaded right after its call, so where it ran cannot be checked")
    return off


def unload_ollama_models() -> list[str]:
    """Ask Ollama to unload every model it has loaded; returns the names it was asked to unload.

    Ollama keeps a model in VRAM for minutes after its last call. When the escalation model is served by
    another process on the same GPU (an `openai:` server such as PolyStrata), those models hold memory it
    needs, and it runs slower. Best effort: Ollama down, not on this machine, or any error leaves the models
    loaded and the run goes on. Only this machine's Ollama is asked (127.0.0.1, ::1 or localhost)."""
    import httpx
    from . import deadline
    unloaded: list[str] = []
    try:
        base = _ollama_base()
        if base is None:
            return unloaded
        # trust_env=False: same reason as the ChatOllama client, no proxy from the environment.
        with httpx.Client(transport=deadline.LimitTransport(), trust_env=False) as client:
            if deadline.expired():
                return unloaded
            loaded = [m["name"] for m in client.get(f"{base}/api/ps", timeout=deadline.quick(5)).json().get("models", [])]
            for name in loaded:
                if deadline.expired():
                    return unloaded
                client.post(f"{base}/api/generate", json={"model": name, "keep_alive": 0}, timeout=deadline.quick(5)).raise_for_status()
                unloaded.append(name)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return unloaded


CONFIG = load_config()
