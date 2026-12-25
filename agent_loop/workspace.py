"""Project workspaces: copy a project, show it to the worker, apply its file blocks safely.

Everything here is pure file handling with no model calls. `apply_blocks` is the
security boundary for paths written by a model.
"""
import ast
import difflib
import fnmatch
import os
import re
import shutil
import stat
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
             ".mypy_cache", ".ruff_cache", ".tox", "runs"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".json", ".rst"}
# The tests are the grade, so the worker may not edit them or the files that steer
# test collection. fnmatch's `*` crosses `/`, so `tests/*` covers nested paths.
DEFAULT_PROTECTED = ("test_*.py", "*_test.py", "conftest.py", "tests/*", "*/tests/*",
                     "test/*", "*/test/*", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml",
                     # names that would replace pytest or run at interpreter start-up if they got
                     # onto the path (the sandbox also keeps the project off the front of it)
                     "pytest.py", "_pytest/*", "sitecustomize.py", "usercustomize.py", "*.pth")
MAX_BLOCKS = 20             # files the worker may write per lap
MAX_FILE_BYTES = 100_000    # one written file

# ```path/to/file.py  (fence info string is the path)  ...content...  ```
_OPENER = re.compile(r"^```[ \t]*(?P<path>[^\s`]+)[ \t]*\r?\n", re.MULTILINE)
_CLOSER = re.compile(r"^```[ \t]*$", re.MULTILINE)
# Info strings that are a language, not a path: they carry no file name.
_LANGUAGES = {"python", "py", "text", "txt", "bash", "sh", "shell", "diff", "yaml", "json",
              "toml", "markdown", "md", "console", "output"}


class WorkspaceError(ValueError):
    """The project cannot be used as a workspace."""


# On Windows a rename can fail for a moment while a virus scanner or indexer holds the file.
RENAME_PAUSES = (0.05, 0.1, 0.2, 0.4, 0.8)  # seconds between tries

# Only Windows refuses a rename for a moment; on POSIX a `PermissionError` from a rename is
# permanent, so it is raised at once.
RETRY_REFUSED_RENAMES = os.name == "nt"


def replace(src, dst) -> None:
    """`os.replace`, retried after each pause while it raises `PermissionError` (Windows only);
    the last error is raised."""
    if not RETRY_REFUSED_RENAMES:
        os.replace(src, dst)
        return
    for pause in RENAME_PAUSES:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(pause)
    os.replace(src, dst)


# Files that look like credentials are never copied into a workspace: the workspace is
# mounted into a container that runs model-written code.
SECRET_NAMES = (".env", ".env.*", ".envrc", "*.pem", "*.key", "*.p12", "*.pfx", "*.kdbx", "id_rsa*", "id_dsa*",
                "id_ecdsa*", "id_ed25519*", ".npmrc", ".pypirc", ".netrc", ".git-credentials",
                "credentials", "credentials.*", "secrets.*", "*.token")
# Key-shaped strings inside ordinary files. A hit refuses the project instead of copying it.
SECRET_CONTENT = re.compile(r"sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
                            r"|-----BEGIN [A-Z ]*PRIVATE KEY-----")
MAX_SCAN_BYTES = 1_000_000


def _is_secret_name(name: str) -> bool:
    """True if a file of this name looks like a credential file; any letter case."""
    return any(fnmatch.fnmatchcase(name.casefold(), pat) for pat in SECRET_NAMES)


def copy_project(src: Path, dest: Path, *, max_bytes: int) -> list[str]:
    """Copy `src` to a fresh `dest`, skipping junk dirs; refuse symlinks and huge projects.

    Credential-looking files are skipped (their names are returned); a file that contains
    a key-shaped string makes the whole copy fail, naming the file but never the secret."""
    src = Path(src)
    if not src.is_dir():
        raise WorkspaceError(f"project directory not found: {src}")
    if dest.exists():
        raise WorkspaceError(f"workspace already exists: {dest}")
    total = 0
    files: list[Path] = []
    skipped: list[str] = []
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.is_symlink():
            raise WorkspaceError(f"symlinks are not allowed in a project: {rel}")
        if path.is_file():
            if _is_secret_name(path.name):
                skipped.append(rel.as_posix())
                continue
            size = path.stat().st_size
            total += size
            if total > max_bytes:
                raise WorkspaceError(f"project is over the {max_bytes}-byte limit")
            if path.suffix in TEXT_SUFFIXES and size <= MAX_SCAN_BYTES:
                if SECRET_CONTENT.search(path.read_text(encoding="utf-8", errors="ignore")):
                    raise WorkspaceError(
                        f"{rel.as_posix()} contains what looks like a secret (API key or private key); "
                        "remove it from the project before using it with this tool")
            files.append(rel)
    for rel in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, target)
    dest.mkdir(parents=True, exist_ok=True)  # an empty project still gets a workspace
    return sorted(skipped)


def secret_files(root: Path) -> list[str]:
    """Credential-named files under `root` as posix paths, sorted; names only, nothing is read."""
    return sorted(
        p.relative_to(root).as_posix() for p in Path(root).rglob("*")
        if p.is_file() and _is_secret_name(p.name)
        and not any(part in SKIP_DIRS for part in p.relative_to(root).parts)
    )


def _read_and_enter(mode: int) -> int:
    """Add read and search, keeping whatever the folder already had."""
    return stat.S_IMODE(mode) | 0o555


def _read_file(mode: int) -> int:
    """Add read, plus execute where the owner can already execute."""
    current = stat.S_IMODE(mode)
    return current | 0o444 | (0o111 if current & 0o100 else 0)


def _chmod_nofollow(name: str, dir_fd, mode_fn) -> None:
    """Apply `mode_fn` to `name`'s own mode, never following a symlink."""
    if os.chmod in os.supports_follow_symlinks:  # macOS and the BSDs: lchmod
        mode = os.lstat(name, dir_fd=dir_fd).st_mode
        if not stat.S_ISLNK(mode):
            os.chmod(name, mode_fn(mode), dir_fd=dir_fd, follow_symlinks=False)
    else:  # Linux: chmod(2) has no nofollow, so go through the /proc/self/fd handle
        fd = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=dir_fd)
        try:
            st = os.fstat(fd)
            if stat.S_ISLNK(st.st_mode):
                return
            os.chmod(f"/proc/self/fd/{fd}", mode_fn(st.st_mode))
        finally:
            os.close(fd)


def make_readable(root: Path) -> None:
    """Let every user read the workspace and enter its folders (POSIX only; a no-op on Windows).

    `copy_project` keeps each file's mode, so a project file that is 0600 stays 0600, and the sandbox
    container runs as another user (uid 65534) that then sees nothing. This only adds read, and execute
    on folders and on files the owner can already execute; it never adds write. Symlinks are skipped,
    not followed, so a link cannot make this change a file outside the workspace; a root that is itself a
    symlink or a junction is refused with WorkspaceError, on every OS."""
    if Path(root).is_symlink():
        raise WorkspaceError(f"workspace root is a symlink: {root}")
    if Path(root).is_junction():
        raise WorkspaceError(f"workspace root is a junction: {root}")
    if os.name == "nt":
        return
    _readable_tree(os.fspath(root))


def _readable_tree(root: str) -> None:
    """Make folder `root` and everything under it readable, without recursing: the tree comes from model output and
    can be deeper than Python's recursion limit or the open-file limit. Only the current folder stays open (two
    for a moment while moving); the stack holds each parent's identity and its entries still to visit. Below the root
    each folder is opened by its name from its parent, never by a full path, and going up opens ".." and checks that it
    is the parent the walk came from, so a folder moved meanwhile cannot lead the walk out of the tree."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW  # Windows has no such flags and never gets here
    _chmod_nofollow(root, None, _read_and_enter)  # before opening it: the owner may not be able to enter it yet
    fd = os.open(root, flags)  # always the one open folder; the finally closes it
    try:
        st = os.fstat(fd)
        ident, entries = (st.st_dev, st.st_ino), iter(os.listdir(fd))
        stack = []  # (identity, remaining entries) of each folder above the current one
        while True:
            entry = next(entries, None)
            if entry is None:
                if not stack:
                    return
                parent = os.open("..", flags, dir_fd=fd)
                try:
                    st = os.fstat(parent)
                    if (st.st_dev, st.st_ino) != stack[-1][0]:
                        raise WorkspaceError("a workspace folder was moved while it was being made readable")
                except BaseException:
                    os.close(parent)
                    raise
                ident, entries = stack.pop()
                fd, old = parent, fd
                os.close(old)
                continue
            mode = os.lstat(entry, dir_fd=fd).st_mode
            if stat.S_ISDIR(mode):
                _chmod_nofollow(entry, fd, _read_and_enter)
                child = os.open(entry, flags, dir_fd=fd)
                try:
                    st = os.fstat(child)
                    child_entries = iter(os.listdir(child))
                except BaseException:
                    os.close(child)  # nothing keeps it open yet, and the finally only knows the current folder
                    raise
                stack.append((ident, entries))
                ident, entries = (st.st_dev, st.st_ino), child_entries
                fd, old = child, fd
                os.close(old)
            elif stat.S_ISREG(mode):
                _chmod_nofollow(entry, fd, _read_file)
    finally:
        os.close(fd)


def project_files(root: Path) -> list[str]:
    """Text files of the workspace as posix paths, sorted."""
    return sorted(
        p.relative_to(root).as_posix() for p in Path(root).rglob("*")
        if p.is_file() and not p.is_symlink() and p.suffix in TEXT_SUFFIXES
        and not any(part in SKIP_DIRS for part in p.relative_to(root).parts)
    )


def build_context(root: Path, *, budget: int, first: tuple[str, ...] = ()) -> str:
    """File tree plus file contents that fit `budget` characters; tests first, then `first`."""
    names = project_files(root)
    names.sort(key=lambda n: (not Path(n).name.startswith("test_") and not n.startswith("tests/"),
                              n not in first, n))
    parts, used, omitted = [], 0, []
    for name in names:
        text = (Path(root) / name).read_text(encoding="utf-8", errors="replace")
        block = f"### {name}\n```\n{text}\n```\n"
        if used + len(block) > budget:
            omitted.append(name)
            continue
        parts.append(block)
        used += len(block)
    out = "Project files:\n" + "\n".join(f"- {n}" for n in names) + "\n\n" + "\n".join(parts)
    if omitted:
        out += "\n(not shown, over the context budget: " + ", ".join(omitted) + ")\n"
    return out


@dataclass
class Applied:
    written: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)   # fatal: the lap is not tested
    skipped: list[str] = field(default_factory=list)  # edits to protected files, ignored


def match_pairs(opener: re.Pattern, closer: re.Pattern, text: str):
    """(opening match, closing match) pairs, as `opener.*?closer` would match them over and over, in one pass.
    For patterns whose closers cannot overlap and whose opener can end in only one place, as here.

    A lazy `.*?` reads to the end of the text from every opener that has no closer, which is quadratic in a
    runaway reply, and no deadline can cut a regex short."""
    closers = closer.finditer(text)
    end = next(closers, None)
    pos = 0
    while start := opener.search(text, pos):
        while end and end.start() < start.end():
            end = next(closers, None)
        if not end:
            return  # so no later opener has a closer either
        yield start, end
        pos = end.end()


def parse_blocks(reply: str) -> list[tuple[str, str]]:
    """(path, content) for each fenced block whose info string is a file path."""
    reply = reply or ""
    blocks = []
    for start, end in match_pairs(_OPENER, _CLOSER, reply):
        path = start["path"].strip()
        if path.lower() in _LANGUAGES:
            continue
        blocks.append((path, reply[start.end():end.start()]))
    return blocks


_FENCE = re.compile(r"```|~~~")  # any run of three or more, anywhere


def _top_names(source: str | bytes) -> set[tuple[str, str]] | None:
    """(kind, name) for each top-level function, class, import binding and constant; None if it does not parse.

    Parsed only, never run."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # odd escapes warn, and -W error would turn that into a failure
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(("def", node.name))
        elif isinstance(node, ast.ClassDef):
            names.add(("class", node.name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(("import", alias.asname or alias.name) for alias in node.names)
        else:
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, ast.AnnAssign) and node.value:
                targets = [node.target]
            elif isinstance(node, getattr(ast, "TypeAlias", ())):  # Python 3.12 on
                targets = [node.name]
            else:
                continue
            while targets:  # a loop, so nesting cannot exhaust the stack; attributes and subscripts are not entered
                target = targets.pop()
                if isinstance(target, ast.Name):
                    names.add(("constant", target.id))
                elif isinstance(target, (ast.Tuple, ast.List)):
                    targets.extend(target.elts)
                elif isinstance(target, ast.Starred):
                    targets.append(target.value)
    return names


def _has_code(names: set[tuple[str, str]]) -> bool:
    return any(kind in ("def", "class") for kind, _ in names)


def _place_blocks(original: Path, root: Path, reply: str, protected) -> tuple[list[tuple[str, str]], str | None]:
    """(path, content) for unlabelled python blocks, only if each belongs to exactly one existing file.

    A block belongs to a file when it has every top-level name of that file in `original`, and a file without
    functions or classes takes only a block without them. All or nothing: any doubt returns no blocks, with
    an error only for the count and size limits."""
    reply = reply or ""
    bodies, kept, pos = [], [], 0
    for start, end in match_pairs(_OPENER, _CLOSER, reply):
        if start["path"].lower() in ("python", "py"):
            bodies.append(reply[start.end():end.start()])
            kept.append(reply[pos:start.start()])
            pos = end.end()
    rest = "".join(kept) + reply[pos:]  # the reply without the python blocks
    if len(bodies) > MAX_BLOCKS:
        return [], f"{len(bodies)} files in one reply; the limit is {MAX_BLOCKS}"
    if any(len(body.encode("utf-8", errors="replace")) > MAX_FILE_BYTES for body in bodies):
        return [], f"python block: file is over {MAX_FILE_BYTES} bytes"
    if _FENCE.search(rest):  # an unfinished, unclear or other block: applying the others would lose it
        return [], None
    wanted = [_top_names(body) for body in bodies]
    if not wanted or None in wanted:
        return [], None
    barred = (*protected, *DEFAULT_PROTECTED)  # a test is never a target, even if test edits are allowed
    files = {}
    for name in project_files(original):
        path = original / name
        if name.endswith(".py") and not is_protected(name, barred) and path.stat().st_size <= MAX_FILE_BYTES:
            names = _top_names(path.read_bytes())
            if names:
                files[name] = names
    placed = {}
    for body, found in zip(bodies, wanted):
        matches = [name for name, names in files.items() if names <= found and _has_code(names) == _has_code(found)]
        if len(matches) != 1 or matches[0] in placed:
            return [], None
        target, error = _check_path(root, matches[0])  # here too, so one bad target refuses the whole reply
        # a credential file is never copied; apply_blocks skips it and the rest of the reply counts
        if error or not (target.is_file() or _is_secret_name(target.name)):
            return [], None
        placed[matches[0]] = body
    return list(placed.items()), None


def _check_path(root: Path, raw: str) -> tuple[Path | None, str | None]:
    """The resolved target inside `root`, or an error string."""
    if "\\" in raw or ":" in raw:
        return None, f"{raw}: use plain relative posix paths (no backslashes or drive letters)"
    posix = PurePosixPath(raw)
    if posix.is_absolute() or ".." in posix.parts:
        return None, f"{raw}: path must be relative and stay inside the project"
    if any(part in SKIP_DIRS for part in posix.parts):
        return None, f"{raw}: writing into {sorted(set(posix.parts) & SKIP_DIRS)[0]} is not allowed"
    root_real = Path(root).resolve()
    target = (root_real / posix).resolve()
    if root_real != target and root_real not in target.parents:
        return None, f"{raw}: resolves outside the project"
    # A symlink anywhere on the path could point out of the workspace.
    probe = root_real
    for part in posix.parts:
        probe = probe / part
        if probe.is_symlink():
            return None, f"{raw}: path goes through a symlink"
    return target, None


def is_protected(path: str, patterns) -> bool:
    """True if `path` (posix, relative) matches a protected glob; case-insensitive, like Windows."""
    path = PurePosixPath(path).as_posix().lower()
    name = path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatchcase(path, p.lower()) or fnmatch.fnmatchcase(name, p.lower())
               for p in patterns)


def protected_changes(original: Path, root: Path, patterns) -> list[str]:
    """Protected files that were edited, deleted or added in `root` compared to `original`.

    Independent of apply_blocks, so a path that slipped past it is still caught."""
    if not patterns:
        return []
    names = set(project_files(original)) | set(project_files(root))
    changed = []
    for name in sorted(n for n in names if is_protected(n, patterns)):
        old, new = Path(original) / name, Path(root) / name
        if _is_secret_name(old.name):  # never copied, so it counts only if something put one in the workspace
            if new.exists():
                changed.append(name)
            continue
        if old.exists() != new.exists() or (old.exists() and old.read_bytes() != new.read_bytes()):
            changed.append(name)
    return changed


def apply_blocks(root: Path, reply: str, protected=DEFAULT_PROTECTED, original: Path | None = None) -> Applied:
    """Write the reply's file blocks into `root`. Bad blocks are reported, never written.

    With `original` (the untouched project), a reply with no path block may still be placed; see `_place_blocks`."""
    result = Applied()
    blocks = parse_blocks(reply)
    if not blocks and original is not None:
        blocks, error = _place_blocks(Path(original), Path(root), reply, protected)
        if error:
            result.errors.append(error)
            return result
    if not blocks:
        result.errors.append("no file blocks found; reply with one ```path/to/file.py block "
                             "per changed file, containing the complete new file")
        return result
    if len(blocks) > MAX_BLOCKS:
        result.errors.append(f"{len(blocks)} files in one reply; the limit is {MAX_BLOCKS}")
        return result
    for raw, content in blocks:
        target, error = _check_path(root, raw)
        if error is None and len(content.encode("utf-8")) > MAX_FILE_BYTES:
            error = f"{raw}: file is over {MAX_FILE_BYTES} bytes"
        # the resolved name, also without the trailing dots that Windows drops
        if error is None and (_is_secret_name(target.name) or _is_secret_name(target.name.rstrip(". "))):
            result.skipped.append(f"{raw}: looks like a credential file, edit ignored")
            continue
        if error is None and is_protected(raw, protected):
            # Not fatal: the rest of the reply may be a fine fix. The tests stay untouched,
            # and `protected_changes` re-checks that before they run.
            result.skipped.append(f"{raw}: protected test or config file, edit ignored")
            continue
        if error is None and target.is_dir():
            error = f"{raw}: is a directory"
        if error:
            result.errors.append(error)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        # bytes, not write_text: Windows would turn every LF into CRLF and pollute the diff
        target.write_bytes((content if content.endswith("\n") else content + "\n").encode("utf-8"))
        result.written.append(PurePosixPath(raw).as_posix())
    return result


def _lines(path: Path) -> list[str]:
    """Lines with their original endings (CRLF files must diff and apply as CRLF)."""
    if not path.exists():
        return []
    return path.read_bytes().decode("utf-8", errors="replace").splitlines(keepends=True)


def make_patch(original: Path, workspace: Path) -> str:
    """Unified diff (git-apply style, a/ and b/ prefixes) from `original` to `workspace`."""
    names = set(project_files(original)) | set(project_files(workspace))
    chunks = []
    for name in sorted(names):
        old, new = Path(original) / name, Path(workspace) / name
        # resolved too: Windows also opens a file by its short name (CREDEN~1.TXT)
        if _is_secret_name(old.resolve().name):
            continue
        old_lines, new_lines = _lines(old), _lines(new)
        if old_lines == new_lines:
            continue
        header = ["--- /dev/null\n" if not old.exists() else f"--- a/{name}\n",
                  "+++ /dev/null\n" if not new.exists() else f"+++ b/{name}\n"]
        diff = list(difflib.unified_diff(old_lines, new_lines, n=3))[2:]
        if diff and not diff[-1].endswith("\n"):
            diff[-1] += "\n\\ No newline at end of file\n"
        mode = "new file mode 100644\n" if not old.exists() else ""
        chunks.append(f"diff --git a/{name} b/{name}\n{mode}" + "".join(header + diff))
    return "".join(chunks)
