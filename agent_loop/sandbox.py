"""Docker sandbox for `type: project` tasks: pytest on a read-only workspace.

Same lockdown as the assert sandbox in checks.py, plus the workspace mounted read-only.
Third-party packages are installed only while building the image, never at test time.
"""
import hashlib
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from . import checks, deadline
from .config import CONFIG
from .workspace import WorkspaceError, make_readable

DOCKERFILE = Path(__file__).resolve().parent.parent / "sandbox" / "Dockerfile"
VERIFIER = Path(__file__).resolve().parent.parent / "sandbox" / "verify_pytest.py"  # the image's last build step
SCRATCH = Path(__file__).resolve().parent.parent / ".scratch"  # build contexts go here, never the system temp
INSPECT_TIMEOUT = 60
BUILD_TIMEOUT = 600
UNSAFE_MOUNT_CHARS = (",", '"', "'", chr(10), chr(13))
OUTPUT_TAIL = 3000

# One requirement: name, optional [extras], optional version clauses. No URLs, markers,
# flags (-r, -e, --index-url) or anything a shell or pip option parser would act on.
_VERSION = r"(?:==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9.*+!_-]+"
_REQUIREMENT = re.compile(
    rf"^[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[A-Za-z0-9,._-]+\])?(?:\s*{_VERSION}(?:\s*,\s*{_VERSION})*)?$")
# pytest and its unconditional runtime deps, from the image's pytest 9.2.0 metadata (importlib.metadata
# requires(), with extras and marker-gated deps left out). The image holds them fixed; a requirement
# naming one would replace a fixed package that decides every verdict. The list assumes the image's
# Python 3.12; recheck it when the base image or the pytest pin changes.
_RESERVED = frozenset({"pytest", "pluggy", "iniconfig", "packaging", "pygments"})
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _canonical(requirement: str) -> str:
    """PEP 503 name of a requirement: no extras or versions, lowercase, runs of -_. as one '-'."""
    name = _NAME.match(requirement.strip()).group(0)
    return re.sub(r"[-_.]+", "-", name).lower().strip("-")


class SandboxError(RuntimeError):
    """The sandbox image could not be prepared."""


def validate_requirements(requirements: list[str]) -> list[str]:
    bad = [r for r in requirements if not isinstance(r, str) or not _REQUIREMENT.match(r.strip())]
    if bad:
        raise ValueError(f"not a plain requirement specifier (name plus optional versions): {bad}")
    reserved = [r for r in requirements if _canonical(r) in _RESERVED]
    if reserved:
        raise ValueError(f"reserved name, the sandbox holds pytest and its dependencies fixed: {reserved}")
    return [r.strip() for r in requirements]


def _text_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()  # CRLF == LF


def image_tag(requirements: list[str]) -> str:
    """Names the image by what is in it: the base, the Dockerfile, the verifier it runs and the
    requirements, so editing either file builds a fresh image instead of silently reusing a stale one."""
    key = "\n".join([CONFIG["sandbox_image"], _text_digest(DOCKERFILE), _text_digest(VERIFIER),
                     *sorted(requirements)])
    return "agent-loop-proj-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def ensure_image(requirements: list[str]) -> str:
    """Tag of the test image for these requirements, building it once if it is missing."""
    requirements = validate_requirements(requirements)
    tag = image_tag(requirements)
    try:
        if subprocess.run(["docker", "image", "inspect", tag], capture_output=True,
                          timeout=deadline.cap(INSPECT_TIMEOUT)).returncode == 0:
            return tag
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as ctx:
            shutil.copy(DOCKERFILE, Path(ctx) / "Dockerfile")
            shutil.copy(VERIFIER, Path(ctx) / "verify_pytest.py")
            (Path(ctx) / "requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")
            print(f"building sandbox image {tag} (requirements: {requirements or 'none'}) ...")
            build = subprocess.run(
                ["docker", "build", "--build-arg", f"BASE={CONFIG['sandbox_image']}", "-t", tag, ctx],
                capture_output=True, encoding="utf-8", errors="replace", timeout=deadline.cap(BUILD_TIMEOUT))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxError(f"could not build the sandbox image: {exc} "
                           "(install Docker and start it)") from exc
    if build.returncode != 0:
        raise SandboxError("sandbox image build failed:\n" + (build.stdout + build.stderr)[-1500:])
    return tag


def _test_argv(command: str) -> list[str]:
    argv = shlex.split(command)
    if not argv:
        raise ValueError("test_command is empty")
    if argv[0] == "pytest":
        # -I: ignore PYTHONPATH and keep the working directory off sys.path, so nothing in the project
        # can shadow pytest or run at interpreter start-up (the image's work.pth adds the project
        # AFTER the standard library). -B: /work is read-only, write no bytecode.
        return ["python", "-I", "-B", "-m", "pytest", "-p", "no:cacheprovider", *argv[1:]]
    return argv


def project_docker_cmd(name: str, workspace: Path, image: str, command: str) -> list[str]:
    source = str(Path(workspace).resolve())
    if any(ch in source for ch in UNSAFE_MOUNT_CHARS):
        # --mount takes comma-separated key=value options; a comma would inject more of them.
        raise ValueError(f"workspace path has characters that are unsafe in a docker mount: {source!r}")
    return [
        "docker", "run", "--rm", "--name", name,
        *checks.lockdown_flags(memory=CONFIG["project_memory"], cpus=CONFIG["sandbox_cpus"],
                               pids=256, tmp_mb=64),
        "--mount", f"type=bind,source={source},target=/work,readonly",
        "-w", "/work",
        # No PYTHONPATH: it would put project files ahead of site-packages. The image's work.pth
        # makes /work and /work/src importable after them instead.
        "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/tmp",
        image, *_test_argv(command),
    ]


def run_project_tests(workspace: Path, command: str, requirements: list[str]) -> tuple[bool, str]:
    """Run the project's tests in the sandbox. Failures come back as (False, text); the only exception is
    deadline.AttemptTimeout when the attempt's deadline has passed before the test run starts."""
    if checks.SANDBOX != "docker":
        return False, "project tasks need `sandbox: docker` in config.yaml (no local mode for real projects)"
    safe, why = checks.verify_sandbox()  # same lockdown flags; refuse to run anything if it is not real
    if not safe:
        return False, why
    try:
        make_readable(workspace)  # the container user is not the owner of these files
    except WorkspaceError as exc:
        return False, str(exc)
    except OSError as exc:
        return False, f"could not make the workspace readable for the sandbox: {exc}"
    try:
        image = ensure_image(requirements)
        name = f"agent-loop-{uuid.uuid4().hex[:12]}"
        with deadline.reserve(checks.CONTAINER_STOP_RESERVE) as held:
            timeout = deadline.cap(CONFIG["project_test_timeout"])  # after the self-check and the build, which take time
            try:
                proc = subprocess.run(project_docker_cmd(name, workspace, image, command),
                                      capture_output=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
            except subprocess.TimeoutExpired:
                deadline.cleanup(held)  # the run is over: whether its time ran out is judged now, not after the stop
                checks.stop_container(name)
                return False, f"timeout after {timeout:g}s"
    except (SandboxError, ValueError) as exc:
        return False, str(exc)
    except OSError as exc:
        return False, f"could not start sandbox: {exc} (install Docker and start it)"
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, (output[-OUTPUT_TAIL:] or "(no output)")
