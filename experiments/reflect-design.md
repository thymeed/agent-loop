# "reflect" experiment: design (pre-registered 2026-12-06)

Status: written before any attempt of this experiment. Do not edit the rule after seeing results; add a dated note instead.

Requires, merged before this note: the paired intervals in `--compare` (PR #16) and the hard task set `evals-hard/` (the hard-set PR). This note describes the experiment as it is run once both exist.

## Question
After a red lap, does making the worker write a few lines on what its last attempt got wrong, and showing them in the next
prompt, raise the pass rate on the tasks the setup still fails? The variant is `reflect` (README, "The `reflect` variant").
It is off by default and stays off unless the owner decides otherwise.

## Arms
| Id | Config patch | What differs |
|----|--------------|--------------|
| control | `experiments/caps.yaml` | nothing: output caps (`num_predict`) on the lead, worker and reviewer |
| reflect | `experiments/reflect.yaml` | the same caps, plus `prompt_variants: [reflect]` |

Everything else is the default config: the 4B lead, the 7B worker and reviewer, the 35B on PolyStrata as the escalation
(started on demand). The caps are on in both arms so a runaway generation cannot decide a run. The escalation is an
`openai:` model, which takes no options.

## Tasks and sample
`csvrow` plus every task in `evals-hard/` (the hard set, frozen before this run: see its design note), 5 attempts each, one
run per arm, `--budget` unset, one arm at a time on the GPU, control first, then reflect. Both arms are made fresh for this
experiment: no earlier report is reused as the control, because the earlier reports used no caps.

## What counts
- Pass = the run ends with the task's own tests green in the sandbox.
- An infrastructure error counts as a failure. If an arm has more than 3 errors, that arm is rerun once from scratch and the
  rerun is used.
- The measure is the change in pass rate, reflect minus control, per task and over all attempts, with the paired 95%
  interval that `python -m agent_loop.evals --compare control.json reflect.json` prints (attempt N of a task is paired with
  attempt N of the same task). Pairing by number only keeps task difficulty out of the difference; the two attempts of a pair
  are independent runs.

## Decision table (one row applies)
| Over all attempts | Outcome |
|-------------------|---------|
| change >= +15 points and the interval excludes 0 | CANDIDATE: worth a larger run before anyone turns it on. Still off by default. |
| interval excludes 0 with a negative change | HARMFUL: say so, leave it off. |
| anything else | NOT SHOWN: report it as a null. Leave it off. |

## Secondary measures (reported, never decide)
Per arm: mean tokens and mean seconds per attempt, the number of escalations and escalation passes, and for the reflect arm
the number of `reflect` calls (from the token counts) and a read of at least three reflection notes from the traces (are they
specific or generic?). The extra cost is reported as a percentage.

## Report
One line per arm: passes/attempts, per-task passes, mean seconds, mean tokens, errors, then the paired table and the outcome
from the decision table. Nulls are reported the same as wins. Reports go to `runs/evals/` with labels `reflect-control` and
`reflect-on`.

## Limits, stated up front
- 5 attempts per task: one flipped attempt moves a task by 20 points, and the all-attempts interval will be wide.
- One machine, one day, two runs one after the other: a drift between them (thermals, the GPU shared with other programs) is
  not controlled.
- A task kept in the hard set because it failed once is easier to improve on than a random task (regression to the mean). The
  control here is a fresh run, which removes that part of the effect only.

## Dated note, 2026-12-07: result and decision (appended; nothing above is edited)
Outcome from the decision table: **NOT SHOWN**. The paired change over the 19 pairs is -11 points (interval -32 to +11) and
includes 0, so it is a null. I decided the `reflect` variant stays off by default.

Both runs used `experiments/caps.yaml` (control) and `experiments/reflect.yaml` (reflect) on `csvrow` plus `evals-hard/`,
5 attempts per task, one run at a time. The control run was killed at the start of shlexlite attempt 5, so I kept it as it
is: 19 attempts, `finished: False`. The reflect run has all 20. An earlier 3-attempt control partial
(`reflect-control-20261206-223826-2f9c.json`) is left out. The compare pairs 19 attempts and leaves out one that exists only
in the reflect report, shlexlite attempt 5 (checked from the two `results` lists).

### Arms
| Arm | Report | Attempts | Passed | csvrow | ini | semver | shlexlite | Errors |
|-----|--------|----------|--------|--------|-----|--------|-----------|--------|
| control | `reflect-control-20261206-230415-a204.json` | 19 | 7 | 4/5 | 0/5 | 1/5 | 2/4 | 1 |
| reflect | `reflect-on-20261207-011951-d0ee.json` | 20 | 5 | 5/5 | 0/5 | 0/5 | 0/5 | 0 |

An error counts as a failure. One error is fine: only more than 3 would have forced a rerun.

### Paired change in pass rate, reflect minus control
10,000 resamples of the pairs, seed 0.

| Task | Pairs | Control | Reflect | Change | 95% interval | Reflect only | Control only |
|------|-------|---------|---------|--------|--------------|--------------|--------------|
| csvrow | 5 | 80% | 100% | +20% | [+0%, +60%] | 1 | 0 |
| ini | 5 | 0% | 0% | +0% | [+0%, +0%] | 0 | 0 |
| semver | 5 | 20% | 0% | -20% | [-60%, +0%] | 0 | 1 |
| shlexlite | 4 | 50% | 0% | -50% | [-100%, +0%] | 0 | 2 |
| ALL | 19 | 37% | 26% | -11% | [-32%, +11%] | 1 | 3 |

Every interval includes 0. One flipped attempt moves a task by 20 points, so none of the per-task differences can be told
from noise. `ini` was 0 of 5 in both arms, so no change could show there.

### Secondary measures (reported, never decide)
| Measure | Control (19) | Reflect (20) | Change |
|---------|--------------|--------------|--------|
| Mean tokens per attempt | 29,920 | 39,847 | +33% |
| Mean seconds per attempt | 329.9 | 357.9 | +8.5% |
| Escalated attempts | 18 | 20 | |
| Escalation passes | 7 | 5 | |

- Reflect calls: 60 in the 20 reflect traces, 3 per attempt. All 20 reflect attempts used 4 laps; the 5 passes were all
  `csvrow`.
- Reflection notes: I read the first note in four traces (ini 1, semver 1, shlexlite 1, csvrow 1). The ini note is specific:
  it names the failing test `windows_line_endings_are_accepted` and the line to change. The semver note restates the
  task as a five-item list of things the code did not do. The shlexlite note names backslash handling inside quotes and the
  empty quoted string. The csvrow note says to strip spaces around fields, which the task forbids ("Do not strip spaces").
  I did not check whether the other notes were correct.
- Slow attempts (over 800 s) in the reflect run: ini 2 (873.5 s), shlexlite 2 (1004.9 s) and shlexlite 4 (1195.3 s). I did not look into
  why.

### What this does not show
- The control is the killed run, so the compare prints "report A is not finished".
- This is one run per arm on one machine, as stated in the limits above, so a difference between the runs from thermals or a
  shared GPU is not controlled.
- The interval over all pairs runs from -32 to +11 points: it rules out a gain of more than 11 points, but not a loss of up
  to 32.
- Every pass in both arms came after an escalation (7 of 7 in control, 5 of 5 in reflect), so the 35B did the passing work
  in both arms.

## Dated note, 2026-12-16: the control's slow attempts (appended; nothing above is edited)

- The slow-attempts bullet above lists only the reflect run. The control run also had two attempts over 800 s: ini 2
  (995.5 s) and semver 1 (977.8 s). I did not look into why.
