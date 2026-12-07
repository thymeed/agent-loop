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
