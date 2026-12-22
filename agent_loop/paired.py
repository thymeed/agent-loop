"""Paired bootstrap intervals for the pass-rate change between two eval reports.

An attempt is paired with the attempt of the same task and the same number in the other report. The
change is B's pass rate minus A's, over the pairs, with a 95% interval from resampling the pairs (the same
resampled pairs for both reports, as in a paired bootstrap): 10,000 resamples, a fixed seed, percentile
interval. The same two reports always give the same numbers.

What pairing does and does not do: attempt 3 of A and attempt 3 of B are two independent runs, so
matching them by number adds nothing beyond matching them by task. It does stop a task that has more
attempts in one report from counting more there, and it keeps task difficulty out of the difference.
"""
import random

BOOTSTRAP = 10_000
SEED = 0
LEVEL = 95.0


def _percentile(ordered: list[float], q: float) -> float:
    """The q-th percentile of a sorted list, by linear interpolation between neighbours."""
    pos = (len(ordered) - 1) * q / 100
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def interval(diffs: list[int], boot: int = BOOTSTRAP, seed: int = SEED) -> tuple[float, float, float]:
    """(mean, low, high) of the per-pair differences, the interval from resampling the pairs."""
    n = len(diffs)
    if n == 0:
        raise ValueError("no pairs")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(boot))
    tail = (100 - LEVEL) / 2
    return sum(diffs) / n, _percentile(means, tail), _percentile(means, 100 - tail)


def pair_up(a: dict, b: dict) -> dict:
    """Match the attempts of two reports by (task, attempt number).

    Returns {"pairs": [(task, attempt, passed in A, passed in B)] sorted, "only_a": n, "only_b": n,
    "duplicates": [keys]}. An attempt key that appears twice in one report cannot be paired and is
    listed instead of being guessed at."""
    seen: dict[str, dict] = {}
    duplicates: list[str] = []
    for side, report in (("a", a), ("b", b)):
        found: dict = {}
        for r in report["results"]:
            key = (r["task"], r["attempt"])
            if key in found:
                duplicates.append(f"{side.upper()}: {key[0]} #{key[1]}")
            found[key] = bool(r["passed"])
        seen[side] = found
    both = sorted(set(seen["a"]) & set(seen["b"]))
    return {
        "pairs": [(task, n, seen["a"][(task, n)], seen["b"][(task, n)]) for task, n in both],
        "only_a": len(set(seen["a"]) - set(seen["b"])),
        "only_b": len(set(seen["b"]) - set(seen["a"])),
        "duplicates": duplicates,
    }


def paired_rows(pairs: list[tuple], boot: int = BOOTSTRAP, seed: int = SEED) -> list[dict]:
    """One row per task (sorted) plus an ALL row: pass rates, change, interval, and who won each flip."""
    tasks = sorted({p[0] for p in pairs})
    rows = []
    for name, group in [*((t, [p for p in pairs if p[0] == t]) for t in tasks), ("ALL", pairs)]:
        diffs = [int(pb) - int(pa) for _, _, pa, pb in group]
        mean, low, high = interval(diffs, boot, seed)
        rows.append({
            "task": name,
            "n": len(group),
            "rate_a": sum(pa for _, _, pa, _ in group) / len(group),
            "rate_b": sum(pb for _, _, _, pb in group) / len(group),
            "change": mean,
            "low": low,
            "high": high,
            "only_b_passed": sum(1 for d in diffs if d > 0),
            "only_a_passed": sum(1 for d in diffs if d < 0),
        })
    return rows


def _pct(x: float) -> str:
    return f"{x * 100:+.0f}%"


def format_paired(a: dict, b: dict, boot: int = BOOTSTRAP, seed: int = SEED) -> str:
    """The paired section printed after the per-task table; says why when it cannot be computed."""
    try:
        matched = pair_up(a, b)
    except (KeyError, TypeError):  # a hand-edited or damaged report: say so instead of failing the whole comparison
        return "Paired change: not computed, a report has no results or a result lacks task, attempt or passed."
    notes = []
    if matched["duplicates"]:
        return ("Paired change: not computed, an attempt appears twice in one report ("
                + ", ".join(matched["duplicates"][:3]) + ").")
    if not matched["pairs"]:
        return "Paired change: not computed, the two reports share no (task, attempt) pair."
    for label, report in (("A", a), ("B", b)):
        if report.get("finished") is False:
            notes.append(f"report {label} is not finished (a run that stopped early)")
        elif report.get("stopped"):
            notes.append(f"report {label} was cut by the run limit (its last attempt was cut)")
    limits = [report.get("attempt_limit") for report in (a, b)]
    if limits[0] != limits[1]:
        shown = ["none" if v is None else f"{v:g} s" for v in limits]
        notes.append(f"the reports have different attempt limits (A: {shown[0]}, B: {shown[1]}), so their pass rates are not comparable")
    if matched["only_a"] or matched["only_b"]:
        notes.append(f"{matched['only_a']} attempt(s) only in A and {matched['only_b']} only in B are left out")
    head = (f"{'task':16s} {'pairs':>5s} {'A rate':>7s} {'B rate':>7s} {'change B-A':>11s} "
            f"{f'{LEVEL:.0f}% interval':>16s} {'B only':>7s} {'A only':>7s}  includes 0")
    lines = [f"Paired change in pass rate, B minus A ({boot:,} resamples of the pairs, seed {seed}):", head, "-" * len(head)]
    for r in paired_rows(matched["pairs"], boot, seed):
        includes_zero = r["low"] <= 0 <= r["high"]
        lines.append(
            f"{r['task']:16s} {r['n']:>5d} {r['rate_a'] * 100:>6.0f}% {r['rate_b'] * 100:>6.0f}% {_pct(r['change']):>11s} "
            f"{f'[{_pct(r['low'])}, {_pct(r['high'])}]':>16s} {r['only_b_passed']:>7d} {r['only_a_passed']:>7d}  "
            f"{'yes' if includes_zero else 'no'}")
    lines.append("B only / A only: pairs where just that report passed. 'includes 0: yes' means no change is within the interval.")
    lines += [f"Note: {n}." for n in notes]
    return "\n".join(lines)
