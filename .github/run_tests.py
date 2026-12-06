"""Run one half of _smoke_test.py, split by .github/timing-tests.txt.

    python .github/run_tests.py blocking   # everything not listed
    python .github/run_tests.py timing     # only the listed tests

Extra arguments go to pytest. pytest silently ignores an unknown --deselect id, so every listed
name is checked against what pytest collects before anything runs.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUITE = "_smoke_test.py"
LIST = Path(__file__).resolve().parent / "timing-tests.txt"
PYTEST = [sys.executable, "-W", "error", "-m", "pytest"]


def listed(path: Path) -> list[str]:
    lines = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line]


def collected() -> list[str]:
    done = subprocess.run([*PYTEST, SUITE, "--collect-only", "-q"], cwd=ROOT, capture_output=True,
                          encoding="utf-8", errors="replace")
    if done.returncode != 0:
        sys.exit(f"could not collect {SUITE}:\n{done.stdout}{done.stderr}")
    prefix = SUITE + "::"
    return [line[len(prefix):] for line in done.stdout.splitlines() if line.startswith(prefix)]


def problems(names: list[str], tests: list[str]) -> list[str]:
    found = [] if names else ["the list is empty"]
    found += [f"{n}: no such test in {SUITE}" for n in names if n not in tests]
    found += [f"{n}: listed twice" for n in sorted(set(names)) if names.count(n) > 1]
    # --deselect matches by prefix, so a listed name must not also take an unlisted test with it
    found += [f"{n}: would also deselect {t}" for n in names for t in tests if t.startswith(n) and t not in names]
    return found


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("blocking", "timing"):
        sys.exit("usage: run_tests.py blocking|timing [pytest arguments]")
    names = listed(LIST)
    bad = problems(names, collected())
    if bad:
        sys.exit(f"stale or wrong entry in .github/{LIST.name}:\n  " + "\n  ".join(bad))
    if argv[0] == "blocking":
        select = [SUITE, *(f"--deselect={SUITE}::{n}" for n in names)]
    else:
        select = [f"{SUITE}::{n}" for n in names]
    return subprocess.run([*PYTEST, *select, "-q", *argv[1:]], cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
