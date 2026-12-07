"""Fingerprint of the eval fixtures (everything under evals/ and under evals-hard/).

    python -m agent_loop.fixtures                    # check every fixture folder against its FIXTURES.sha256
    python -m agent_loop.fixtures evals-hard         # check one folder
    python -m agent_loop.fixtures evals --update     # rewrite one folder's pin after an intentional change

Eval reports are only comparable while the tasks and projects behind them are unchanged, so an
edit to a fixture has to be a deliberate act: the test suite fails until the pin is updated. A pin is
only ever rewritten for a folder named on the command line, so one folder's change cannot re-pin another.
"""
import hashlib
import sys
from pathlib import Path

EVALS = Path(__file__).resolve().parent.parent / "evals"
HARD = EVALS.parent / "evals-hard"  # the harder task set, pinned on its own so the six tasks in evals/ keep their pin
ROOTS = {"evals": EVALS, "evals-hard": HARD}
PIN = EVALS / "FIXTURES.sha256"
_SKIP_DIRS = {"__pycache__", ".pytest_cache"}


def _fixture_files(root: Path) -> list[Path]:
    """The files a pin covers: not the pin file itself, bytecode or caches."""
    return sorted(p for p in Path(root).rglob("*")
                  if p.is_file() and p.name != PIN.name and p.suffix != ".pyc"
                  and not (set(p.relative_to(root).parts) & _SKIP_DIRS))


def digest(root: Path = EVALS) -> str:
    """One hash over every fixture file's path and content.

    Line endings are normalised so a Windows checkout and a Linux one agree, and caches,
    bytecode and the pin file itself are ignored."""
    files = _fixture_files(root)
    total = hashlib.sha256()
    for path in files:
        content = path.read_bytes().replace(b"\r\n", b"\n")
        total.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0" + hashlib.sha256(content).digest())
    return total.hexdigest()


def pinned(root: Path = EVALS) -> str | None:
    pin = Path(root) / PIN.name
    return pin.read_text(encoding="utf-8").strip() if pin.is_file() else None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    update = "--update" in args
    names = [a for a in args if a != "--update"]
    unknown = [n for n in names if n not in ROOTS]
    if unknown or (update and not names):
        print(f"usage: python -m agent_loop.fixtures [{'|'.join(ROOTS)}] [--update]  "
              + (f"(unknown folder: {', '.join(unknown)})" if unknown else "(--update needs a folder name)"))
        return 2
    todo = names or list(ROOTS)
    empty = [n for n in todo if not ROOTS[n].is_dir() or not _fixture_files(ROOTS[n])]
    for name in empty:
        print(f"{name}: the folder is missing or has no fixture files, so nothing can be checked or pinned")
    if update and empty:
        return 2  # every named folder is checked before any pin is written
    status = 1 if empty else 0
    for name in todo:
        if name in empty:
            continue
        root = ROOTS[name]
        current = digest(root)
        if update:
            (root / PIN.name).write_text(current + "\n", encoding="utf-8", newline="\n")
            print(f"pinned {current[:16]}... in {name}/{PIN.name}")
        elif pinned(root) == current:
            print(f"{name}: eval fixtures match their pin")
        else:
            print(f"{name}: eval fixtures differ from {name}/{PIN.name}: reports made before this change are no "
                  f"longer comparable. If the change is intended, run: python -m agent_loop.fixtures {name} --update")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
