# "escalate early" experiment: design (pre-registered 2026-12-08)

Status: written before any attempt of this experiment. Do not edit the rule after seeing results; add a dated note instead.

Requires, merged before any run: the fix that keeps the tokens of an attempt that ends in an error. Without it such an attempt
records 0 tokens, which lowers its arm's tokens per pass.

## Question
Does handing a task to the 35B after the first rejected lap, instead of after the third, keep the pass rate and cost fewer
tokens per pass? In the reflect experiment every pass came after an escalation (7 of 7 in control, 5 of 5 in reflect), on
these same four tasks (`experiments/reflect-design.md`).

## Arms
| Id | Config patch | `max_rejections` | Laps per attempt, at most |
|----|--------------|------------------|---------------------------|
| control | `experiments/escalate-control.yaml` | 3 (today) | 4: three by the 7B, then the 35B as lap 4 |
| early | `experiments/escalate-early.yaml` | 1 | 2: one by the 7B, then the 35B as lap 2 |

The escalation gets one attempt in both arms; if it is rejected, the attempt ends. So the early arm also gets fewer laps.
That is part of the treatment, not something this experiment separates out.

Everything else is the same in both arms: the 4B lead, the 7B worker and reviewer, the same 35B on PolyStrata as the
escalation (started on demand), the same output caps (`num_predict`: lead 1024, worker 4096, reviewer 1024), no token
budget (`--budget` unset), no prompt variants.

No model call sets a seed, so I do not assume that two runs sample the same way. "Same seeds" here means the bootstrap seed (0).

## Tasks and sample
`csvrow` (from `evals/`) plus `shlexlite`, `semver` and `ini` (`evals-hard/`), **20 attempts each per arm**: 80 attempts per
arm, 80 pairs. One arm at a time on the GPU, control first, then early. Both arms are made fresh; no earlier report is reused.

PowerShell, from the repository root. The variable stays set in the shell, so each arm sets it again.

```
$env:AGENT_LOOP_CONFIG = "experiments\escalate-control.yaml"; .\.venv\Scripts\python.exe -m agent_loop.evals evals\csvrow.yaml evals-hard --attempts 20 --label escalate-control
$env:AGENT_LOOP_CONFIG = "experiments\escalate-early.yaml"; .\.venv\Scripts\python.exe -m agent_loop.evals evals\csvrow.yaml evals-hard --attempts 20 --label escalate-early
```

## Measures
- Pass = the run ends with the task's own tests green in the sandbox and the reviewer approving.
- **Primary:** change in pass rate, early minus control, over all pairs (attempt N of a task is paired with attempt N of the
  same task), with the paired bootstrap 95% interval from `agent_loop/paired.py` (10,000 resamples, seed 0).
- **Secondary: tokens per pass** = all tokens of all attempts in the arm, failed attempts included, divided by the number of
  passes.
- **Secondary: wall time per pass** = all seconds of all attempts in the arm divided by the number of passes. Reported only;
  it does not decide.

## Decision rule
Adopt `early` only if **both** hold; otherwise keep today's setting (escalation as lap 4):
1. The lower bound of the 95% interval of the pass-rate change is above -10 points: `low` > -0.10 in the output of the
   command below, which prints fractions (strictly, unrounded).
2. Tokens per pass in `early` are at least 20% below control (early <= 0.8 x control, unrounded).

If either arm has no pass, tokens per pass cannot be compared: keep today's setting.

Adopting means setting `max_rejections: 1` in `config.yaml`, as a separate change.

## Errors and stopped runs
- An infrastructure error counts as a failure. If an arm has more than 8 errors (of 80), that arm is rerun once from
  scratch, right away and before the next arm starts, and the rerun is used. If the rerun also has more than 8 errors,
  the rule is not applied, today's setting stays, and I decide whether to run again.
  If the control rerun also has more than 8 errors, the early arm waits for my decision.
- An errored attempt keeps the tokens of every model call that returned before the error. A call that raises returns no
  token counts, so it is not counted. The number of errors per arm is reported next to the figure.
- The rule is applied only when both reports are `finished: true` with 80 attempts. A run that stops early is not restarted
  without my decision, and no partial report is mixed with a new one.

## Computing the numbers
The rule only accepts two reports whose recorded `config` shows `max_rejections` 3 for control and 1 for early, the output
caps above in both, the same models, and no prompt variants. A report that fails the config check is not used; that arm
is run again. `--compare` prints the table and the interval in whole percents;
the rule uses the unrounded values. PowerShell, with the two report paths in place of `CONTROL.json` and `EARLY.json`:

```
.\.venv\Scripts\python.exe -c "import json,sys; from agent_loop import paired; R=[json.load(open(p,encoding='utf-8')) for p in sys.argv[1:3]]; a=paired.paired_rows(paired.pair_up(*R)['pairs'])[-1]; print('pairs',a['n'],'change',a['change'],'low',a['low'],'high',a['high']); [print(r['label'],r['config']['max_rejections'],r['config']['model_options'],r['config']['models'],r['config']['prompt_variants'],'budget',r['budget'],'finished',r['finished'],'attempts',len(r['results']),'passes',n,'errors',sum(x['result']=='error' for x in r['results']),'tokens/pass',sum(x['total_tokens'] for x in r['results'])/n if n else None,'secs/pass',sum(x['seconds'] for x in r['results'])/n if n else None) for r in R for n in [sum(x['passed'] for x in r['results'])]]" CONTROL.json EARLY.json
```

## Report
One line per arm: passes/attempts, per-task passes, tokens per pass, wall time per pass, escalations and escalation passes,
errors; then the paired table and which side of the rule applies. Nulls are reported the same as wins. Reports go to
`runs/evals/` with labels `escalate-control` and `escalate-early`. A memory sampler runs alongside.

## Limits, stated up front
- At 80 pairs I estimate the interval at about plus or minus 10 points (normal approximation, using the reflect run's 4
  discordant pairs out of 19). So condition 1 needs an observed change of about 0 or better: a treatment that is truly equal
  can still be rejected.
- One machine, two runs one after the other: a drift between them (thermals, the GPU shared with other programs) is not
  controlled.
- Four project tasks only. It says nothing about code or research tasks, which the same setting also controls.

## Dated note, 2026-12-14: result and decision (appended; nothing above is edited)
Outcome: **neither condition holds, so today's setting stays** (`max_rejections: 3`, the escalation as lap 4). Nothing in
`config.yaml` changes.

| Condition | Needed | Measured | Holds |
|-----------|--------|----------|-------|
| 1. Lower bound of the pass-rate change | `low` > -0.10 | `low` = -0.2625 (change -0.175, `high` -0.1) | no |
| 2. Tokens per pass, early vs control | early <= 0.8 x control (92,790.05) | early 283,206.0 vs control 115,987.57 (2.44 x) | no |

Both reports pass the config check: `max_rejections` 3 and 1, the same output caps, the same four models, no prompt
variants, no budget, `finished: True`, 80 attempts each. Neither arm had an error, so no rerun was needed.

- Control: `escalate-control-20261208-075731-3c46.json`, started 2026-12-08 07:57.
- Early: `escalate-early-20261214-044039-2e08.json`, started 2026-12-14 04:40. The arms ran 6 days apart, not one right
  after the other; drift between them is not controlled (see the limits above).
- An earlier early run, `escalate-early-20261213-200909-e33d.json`, was stopped by my decision at 46 of 80 attempts so the PC
  could be used for something else. It is `finished: False`, is left out, and the early arm was run again in full.
  It had reached csvrow, ini and 6 semver attempts. Its csvrow was 15 of 20 (2 of them passed at lap 1, without an
  escalation), against 9 of 20 in the full early run: the same arm moved by 6 passes on one task from one run to the next.

### Arms
| Arm | Passed | csvrow | ini | semver | shlexlite | Escalated | Escalation passes | Errors | Tokens per pass | Seconds per pass |
|-----|--------|--------|-----|--------|-----------|-----------|-------------------|--------|-----------------|------------------|
| control | 23/80 | 19/20 | 0/20 | 0/20 | 4/20 | 80 | 23 | 0 | 115,987.57 | 1,157.9 |
| early | 9/80 | 9/20 | 0/20 | 0/20 | 0/20 | 80 | 9 | 0 | 283,206.0 | 3,021.3 |

Every attempt in both arms escalated, and every pass came after the escalation.

### Paired change in pass rate, early minus control
80 pairs, 10,000 resamples, seed 0.

| Task | Pairs | Control | Early | Change | 95% interval | Early only | Control only |
|------|-------|---------|-------|--------|--------------|------------|--------------|
| csvrow | 20 | 95% | 45% | -50% | [-70%, -30%] | 0 | 10 |
| ini | 20 | 0% | 0% | +0% | [+0%, +0%] | 0 | 0 |
| semver | 20 | 0% | 0% | +0% | [+0%, +0%] | 0 | 0 |
| shlexlite | 20 | 20% | 0% | -20% | [-40%, -5%] | 0 | 4 |
| ALL | 80 | 29% | 11% | -18% | [-26%, -10%] | 0 | 14 |

There is no pair where only the early arm passed. Over all pairs the interval lies wholly below 0: this is a loss, not a
null.

### Secondary measures (reported, never decide)
| Measure | Control | Early | Change |
|---------|---------|-------|--------|
| Total tokens, all 80 attempts | 2,667,714 | 2,548,854 | -4.5% |
| Mean tokens per attempt | 33,346 | 31,861 | -4.5% |
| Total seconds, all 80 attempts | 26,632 | 27,192 | +2.1% |
| Mean seconds per attempt | 332.9 | 339.9 | +2.1% |

Per attempt the early arm cost about the same as control, but it passed 9 times instead of 23, so the cost per pass went up.

### What this does not show
- Why the 35B passed less often when it came in at lap 2. I did not read the traces to find out.
- Anything about code or research tasks, or about tasks the setup already passes without an escalation.
- One run per arm on one machine, 6 days apart, so drift between the runs is not controlled.

## Dated note, 2026-12-16: the stopped early run (appended; nothing above is edited)

- The stopped early run `escalate-early-20261213-200909-e33d.json` (46 of 80 attempts, left out) had csvrow 15 of 20,
  2 of them passed on lap 1 with no escalation.
- The full early run had csvrow 9 of 20 and no lap-1 pass.
- The stopped run decides nothing; this is only for the record.
