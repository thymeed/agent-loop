# Qwen 4 escalation experiment: design (pre-registered 2026-12-14)

Status: written before any attempt of this experiment. Do not edit the rule after seeing results; add a dated note instead.

Requires, before any run: the escalate-early experiment (`experiments/escalate-design.md`) finished, with its result
note merged, and, if that result adopts `max_rejections: 1`, that change merged in `config.yaml`. Both arms here use
whatever `max_rejections` `config.yaml` holds at that point.

## Question
Is Qwen 4 35B-A3B (UD-Q3_K_XL) a better escalation model than today's Qwen 3.6 35B-A3B (UD-Q3_K_M), each run the way I
would actually run it? I switch only if Qwen 4 is clearly better on pass rate; a tie keeps 3.6.

## Arms
| Id | Config patch | Escalation model | Served by |
|----|--------------|------------------|-----------|
| control | `experiments/caps.yaml` | `qwen3.6-35b-a3b-ud-q3_k_m` (today's default) | today's PolyStrata install |
| qwen4 | `experiments/escalate-qwen4.yaml` | `qwen4-35b-a3b-ud-q3_k_xl` | a separate, newer PolyStrata install |

Each model runs with its own tuned engine flags, as each install's start script launches it, because the question is
which setup I would run, not which model is better under matched settings. Besides `--model` and `--expert-profile`,
which both installs pass, the flags are:
- 3.6: `--max-context 131072 --conversation-cache-mib auto --tail-skip 6 --kv q4_0`.
- Qwen 4: `--max-context 131072 --basinkv --basinkv-kv-quant wht_int4 --tail-skip 4 --defer-rank 4 --ram-experts-mib -1
  --vram-pool --threads 12`.

So the arms differ in model, quantization, engine build and flags together. That is the treatment; this experiment
does not separate them.

Everything else is the same in both arms: the 4B lead, the 7B worker and reviewer, `max_rejections` from `config.yaml`,
the same output caps on the Ollama roles (`num_predict`: lead 1024, worker 4096, reviewer 1024), no token budget
(`--budget` unset), no prompt variants. Neither arm sends a reasoning setting to the escalation; each server uses its
own defaults.

**The escalation runs uncapped in both arms, as today.** The `openai:` provider takes no model options, so no output cap
is set; each call can run up to the server's context. Long reasoning is not cut off; it shows up as tokens and wall time
per pass, which are recorded for both arms.

Both servers listen on 127.0.0.1:8080, and the eval starts the escalation server on demand. The start command holds a
local path, so it stays in the gitignored `config.local.yaml` (`escalation_server.start`), never in a tracked file.
Before each arm, that line points at the arm's own start script.

## Tasks and sample
`csvrow` (from `evals/`) plus `shlexlite`, `semver` and `ini` (`evals-hard/`), **20 attempts each per arm**: 80 attempts per
arm, 80 pairs. One arm at a time on the GPU, control first, then qwen4. Both arms are made fresh; no earlier report is
reused, including the escalate-early reports.

**A freshly started engine per arm.** Before each arm nothing listens on 8080, so the eval starts the arm's server at
the arm's first escalation. That start happens inside an attempt, so its time is in that attempt's seconds. After the
control arm its server is stopped and 8080 is checked free before qwen4 starts. Each install writes its own engine log;
an arm counts only if its own install's log shows a start during the arm and the other install's log shows none.

PowerShell, from the repository root. The variable stays set in the shell, so each arm sets it again.

```
$env:AGENT_LOOP_CONFIG = "experiments\caps.yaml"; .\.venv\Scripts\python.exe -m agent_loop.evals evals\csvrow.yaml evals-hard --attempts 20 --label escalate-qwen36
$env:AGENT_LOOP_CONFIG = "experiments\escalate-qwen4.yaml"; .\.venv\Scripts\python.exe -m agent_loop.evals evals\csvrow.yaml evals-hard --attempts 20 --label escalate-qwen4
```

## Measures
- Pass = the run ends with the task's own tests green in the sandbox and the reviewer approving.
- **Primary:** change in pass rate, qwen4 minus control, over all pairs (attempt N of a task is paired with attempt N of
  the same task), with the paired bootstrap 95% interval from `agent_loop/paired.py` (10,000 resamples, seed 0).
- **Recorded, not deciding: tokens per pass** = all tokens of all attempts in the arm, failed attempts included, divided
  by the number of passes. Also the escalation's own output tokens per arm, summed from `tokens.escalate.output` in
  the per-attempt run files under `runs/evals/<report name>/` (the report itself holds only input plus output per role).
- **Recorded, not deciding: wall time per pass** = all seconds of all attempts in the arm divided by the number of passes.

## Decision rule
Switch the escalation to Qwen 4 only if the lower bound of the 95% interval of the pass-rate change is above 0:
`low` > 0 in the output of the command below, which prints fractions (strictly, unrounded). Otherwise, a tie included,
the escalation stays Qwen 3.6. Tokens and wall time per pass do not decide.

Switching means changing the `escalation` model in `config.yaml` (and the start command in my own
`config.local.yaml`), as a separate change.

## Errors and stopped runs
- An infrastructure error counts as a failure. If an arm has more than 8 errors (of 80), that arm is rerun once from
  scratch, right away and before the next arm starts, and the rerun is used. If the rerun also has more than 8 errors,
  the rule is not applied, the escalation stays 3.6, and I decide whether to run again.
  If the control rerun also has more than 8 errors, the qwen4 arm waits for my decision.
- An errored attempt keeps the tokens of every model call that returned before the error. The number of errors per arm
  is reported next to the figure.
- The rule is applied only when both reports are `finished: true` with 80 attempts. A run that stops early is not
  restarted without my decision, and no partial report is mixed with a new one.

## Computing the numbers
The rule only accepts two reports whose recorded `config` shows the same `max_rejections`, the output caps above, the
same lead, worker and reviewer, the arm's own escalation model, and no prompt variants. A report that fails this check
is not used; that arm is run again. The command is the one in `experiments/escalate-design.md` ("Computing the
numbers"), with the control report in place of `CONTROL.json` and the qwen4 report in place of `EARLY.json`; it prints
`change`, `low` and `high` for qwen4 minus control, and each report's config, passes, errors, tokens per pass and
seconds per pass.

## Report
One line per arm: passes/attempts, per-task passes, tokens per pass, wall time per pass, escalations and escalation passes,
escalation output tokens, errors; then the paired table and which side of the rule applies. Nulls are reported the same
as wins. Reports go to `runs/evals/` with labels `escalate-qwen36` and `escalate-qwen4`. A memory sampler runs alongside.

## Limits, stated up front
- At 80 pairs I estimate the interval at about plus or minus 10 points (the estimate in `experiments/escalate-design.md`).
  With the bar at a lower bound above 0, Qwen 4 needs an observed gain of roughly +10 points to pass. A real but smaller
  gain keeps 3.6.
- Uncapped escalation calls can be long: in the escalate-early control arm, 3.6's single escalation call per attempt
  produced 4,885 to 62,792 output tokens (median 12,942.5, 80 attempts). A run's length is not known in advance.
- The two builds differ in more than the model: my 3.6 build is a refusal-removed ("heretic") one and the Qwen 4 build is
  not. These four tasks are not security tasks, so a difference in refusals on security work is not measured here.
- One machine, two runs one after the other: a drift between them (thermals, the GPU shared with other programs) is not
  controlled.
- Four project tasks only. It says nothing about code or research tasks, which the same setting also controls.

## Dated note, 2026-12-23: new decision rule, limits and warm-up (appended; nothing above is edited)
Written before either run below. It replaces the parts of the design it names; the rest stands, the two models, the
engine flags, the tasks and 20 attempts per task included.

**Also replaced above.**
- "Question": "clearly better" now means the 6 passes of the rule below.
- "Arms" and "Limits": the escalation still has no output cap, but the attempt limit now cuts long reasoning.
- "A freshly started engine per arm": the engine starts and stops at each escalation, not once per arm. The check of
  each install's log stays.
- "Tasks and sample": both commands also get `--attempt-limit 360 --run-limit 10`.
- "Measures": the primary measure is the number of passes out of 80, not the paired interval.
- "Limits": the roughly +10 points Qwen 4 needed no longer apply.
- "Computing the numbers": a model's 80 attempts may come from several reports, not only one, and a report that fails
  the config check does not mean the whole arm is run again (see "Errors and stopped runs" below).

**Why.** The first control run (`escalate-qwen36-20261215-045518-b6a8.json`) took too long and I stopped it at 54 of 80
attempts. During it the Ollama worker and reviewer ran on the CPU, because the escalation engine kept its GPU memory.
That run is not used. Since then the loop stops the engine after each escalation, a run stops when an Ollama model is
not on the GPU (`ollama_gpu_only`), and attempts and runs have time limits. So the earlier control result, 23 of 80 on
2026-12-08 (`escalate-control-20261208-075731-3c46.json`), is history and not the number to beat.

**Runs.** Both models are run fresh, first Qwen 3.6 until its 80 attempts are complete, then Qwen 4: the same commit,
tasks, attempt limit, `ready_timeout` and `ollama_gpu_only: true`. The commit is `main` once this note and the limits of
the short local checks (#38) are merged; its hash is written down before the first run.

**Decision rule** (replaces "Decision rule" above). Switch the escalation to Qwen 4 only if it passes at least 6 more of
its 80 attempts than Qwen 3.6. Otherwise, a tie included, it stays Qwen 3.6. The paired interval, tokens per pass and
wall time per pass are reported and do not decide.

**Limits.**
- 6 minutes per attempt and 10 hours per run: `--attempt-limit 360 --run-limit 10`. A run also ends at 2 PM: one that
  starts less than 10 hours before gets a shorter `--run-limit` at launch that ends it then. The `--run-limit` may
  differ between parts and between models: it is written down for each part, but it is not one of the settings that must
  match.
- The 6 minutes include the engine's start, at each escalation, and the 32 s the loop keeps back to stop it.
- The engine has 60 s to answer after it starts (`ready_timeout: 60`). One that does not, or that exits first, counts as
  an error, unless the attempt's own limit comes first: then it is a `timeout`, a fail.
- An attempt cut by its own 6-minute limit (result `timeout`) is a fail, not an error, also when something else failed
  in it. It can end before 360 s, because the loop keeps time back for the cleanup. If its log names another error, it
  is listed next to the results.
- Apart from the attempts of a dropped part (see "Errors and stopped runs" below), an attempt is missing, not a fail,
  and is run again, in two cases only: it has no result because the run ended or was stopped for any reason (an Ollama
  model off the GPU included), or it has the result `timeout` and started less than 6 minutes before its run's time
  limit (`--run-limit`) was due, so that the run's limit cut it and not its own. The report shows the second kind as
  `timeout` too, so I take it out by hand, using the report's start time, its `run_limit` and the times in the attempt's
  `trace.jsonl`. Every other `timeout` is a fail, also in the last attempt of a run.

**Before each run**, and before each part of a resumed one: one uncounted warm-up call to every Ollama model used, and
one start and stop of the engine. Once, before the first run, a smoke test records, for each model, the engine's start
time and Ollama's reload time after an escalation. Its attempts are not counted. If either engine takes over 28 s to
start, I decide about the attempt limit before any run. That decision rests on load times only, never on passes. A
changed limit is the same for both models and goes in a dated note before the first run.

**Errors and stopped runs** (replaces the last point of "Errors and stopped runs" above).
- The rule is applied only when each model has 80 counted attempts, 20 per task, from one report or several. A part that
  stopped early may say `finished: false`. A missing attempt is not counted, even in a report that says `finished:
  true`.
- The rerun for more than 8 errors stays, for both models. The errors are counted over all counted attempts of a run;
  those in a dropped part do not count.
- A run that stops early is finished by running only the missing number of attempts of each task, on the same commit and
  settings. It is redone in full only if the commit or a setting can no longer be reproduced; the earlier parts are then
  dropped, whatever they show. If the redo needs another commit or a setting both models share, both are redone, so they
  still match. A finished attempt is never rerun because of its result.
- Each part writes its own report. Passes, errors, tokens and seconds are added up. Every part has to pass the config
  check above and have run on the commit and settings written down at launch. A part that fails this is dropped whole,
  whatever it shows, and its attempts are missing and run again. The paired interval is given only when each model has a
  single report of 80 attempts, since the attempt numbers start again in each part.

**Written down at launch:** commit, `ollama_gpu_only`, `ready_timeout`, both limits, model, quantization, engine build,
flags and start time.

**Limits of this rule.** In the 2026-12-08 run, 24 of the 80 attempts took over 6 minutes, and 2 of those passed, so the
attempt limit can cost passes. 6 of 80 is 7.5 points, less than the roughly 10 points the design's rule needed. A gain
that small can be chance, so a switch under this rule does not show that Qwen 4 is better in general.

## Dated note, 2026-12-23 (second): both models are run again after two fixes (appended; nothing above is edited)
Written after a finished Qwen 3.6 run whose result I know, and before any counted Qwen 4 attempt. It replaces the
parts of the first note of this date that it names; the rest of that note stands.

**What happened.** The Qwen 3.6 run under the first note (`escalate-qwen36-20261223-052541-b033.json`, commit
`19914e2`) finished with 80 counted attempts: 13 passes, 10 timeouts, 7 errors. Two things other than the quality of
the code shaped it:
- 47 of the 64 answers the escalation gave were refused before any test, because their code block was labelled
  `python` and not with the file path. In the run of 2026-12-08 it was 39 of 80. The comparison could have measured
  how a model labels its blocks more than whether its code works.
- All 7 errors were Ollama stopping a worker or reviewer reply that kept repeating itself, twice in a row. Each ended
  its attempt, 6 of them before the escalation was asked.

**What changes in the loop,** for both models alike:
- A reply with no path on any block is accepted when it is certain which existing file each `python` or `py` block
  replaces: the block has every top-level function, class, import, constant and type alias of exactly one file of the
  original project, tests and protected files left out, and no two blocks match the same file. A file without
  functions or classes takes only a block without them. Any other code fence, or any doubt, refuses the whole reply.
  Replies with a path block are handled as before.
- A worker reply stopped for repeating twice in a row fails its lap, and a reviewer reply stopped that way is a
  rejection. Neither ends the attempt as an error any more. The same stop in any other call, the lead's or the
  escalation's, still does.

**One setting changes,** the same for both models: `project_test_timeout: 30`, so one test run in the sandbox is
stopped after 30 s instead of 120. In the run above, `shlexlite` attempt 17 lost 240 of its 360 s to two test runs
that never finished. The other 216 test runs of that run took at most 4.84 s each, and the 243 of the 2026-12-08 run
at most 5.73 s. A test run that is stopped fails its lap, as before. The value is written down at launch with the
other settings.

**Runs** (replaces the commit in "Runs" of the first note). The run above was complete and valid under the first note:
7 errors are not more than 8. I drop it anyway, after seeing its result, because of the two problems above. This is an
exception, made once, to two rules in "Errors and stopped runs" of that note: that a run is redone in full only if the
commit or a setting can no longer be reproduced, and that a finished attempt is never rerun because of its result.
None of its attempts count. Both models are run fresh, 80 attempts each, first Qwen 3.6 and then Qwen 4, on one new
commit: `main` once both fixes and this note are merged. Its hash is written down before the first run. From then on
that section applies again as written.

**Not changed.** The decision rule (at least 6 more passes than Qwen 3.6, otherwise it stays Qwen 3.6), the limits of
6 minutes per attempt and 10 hours per run with the end at 2 PM, `ready_timeout: 60`, `ollama_gpu_only: true`, the
tasks, the engine flags, the prompts and the warm-up. Qwen 4 took 32.9 s to start once in the smoke test, over the 28
s mark of the first note; I kept the 6 minutes.

**What I knew when writing this.** The results above: 12 of the 13 passes were in `csvrow` and 1 in `semver`. A dry
check of the saved answers, without running them, places 46 of the 47 refused ones. I ran one of them, from `csvrow`,
through the loop with the first fix: it fails 1 of its 11 tests. I do not know how many of the others would pass. No
Qwen 4 attempt has been counted. The smoke test was one uncounted `csvrow` attempt per model: both passed through the
escalation, and both answers had the file path on their block.

**Before the first run.** One uncounted attempt per model on the new commit, to see that the loop still runs from
start to end. Each has its own report and label and is never added to the 80. Its result decides nothing about the
models. If one shows that the loop needs another fix, no run starts before a new dated note.

## Dated note, 2026-12-24: result and decision (appended; nothing above is edited)
Outcome: **the rule is met, so the escalation switches to Qwen 4.** It passed 60 of its 80 attempts and Qwen 3.6 passed
27 of 80: 33 more, and the rule needed at least 6 more. `config.yaml` now names Qwen 4.

Both reports pass the config check: `max_rejections` 3, the same output caps, the same lead, worker and reviewer, each
run's own escalation model, no prompt variants, no budget, `finished: true`, 80 attempts each, 20 per task. The settings
written down at launch are equal: commit `d5e287f`, `ollama_gpu_only: true`, `ready_timeout: 60`,
`project_test_timeout: 30`, 360 s per attempt, Ollama 0.40.25. Neither run had an error, so no rerun was needed. No
attempt is missing and none was cut by its run's limit.

- Qwen 3.6: `escalate-redo-qwen36-20261224-034412-8617.json`, started 2026-12-24 03:44, `--run-limit 10`.
- Qwen 4: `escalate-redo-qwen4-20261224-082106-25a8.json`, started 2026-12-24 08:21, `--run-limit 5.633`, so that it
  would end at 2 PM. It ended at 11:05.
- Engine logs: Qwen 3.6's install shows 80 starts for its run, the warm-up just before it and 79 escalations, and none
  for the other. Qwen 4's shows 79, the warm-up and 78 escalations, and none for the other.
- Every Qwen 4 start also had the flag `--vram-reserve-mib 640`. It is not in the flag list under "Arms" or in the
  settings I wrote down at launch; PolyStrata appears to add it itself.

### Runs
| Escalation | Passed | csvrow | ini | semver | shlexlite | Escalated | Escalation passes | Errors | Timeouts | Tokens per pass | Seconds per pass |
|------------|--------|--------|-----|--------|-----------|-----------|-------------------|--------|----------|-----------------|------------------|
| Qwen 3.6 | 27/80 | 15/20 | 0/20 | 9/20 | 3/20 | 79 | 26 | 0 | 14 | 73,376.8 | 612.5 |
| Qwen 4 | 60/80 | 18/20 | 11/20 | 13/20 | 18/20 | 78 | 58 | 0 | 0 | 27,057.6 | 163.9 |

Three passes came without an escalation: one `csvrow` attempt in the Qwen 3.6 run, two in the Qwen 4 run.

All 14 timeouts were cut by the attempt's own limit during the escalation call, before its answer was complete: 4 in
`csvrow`, 4 in `ini`, 1 in `semver`, 5 in `shlexlite`. One of them, `shlexlite` attempt 9, also has an Ollama reply that
was stopped for repeating itself. If all 14 had passed, Qwen 3.6 would have 41, still 19 fewer than Qwen 4.

### Paired change in pass rate, Qwen 4 minus Qwen 3.6 (reported, does not decide)
80 pairs, 10,000 resamples, seed 0.

| Task | Pairs | Qwen 3.6 | Qwen 4 | Change | 95% interval | Qwen 4 only | Qwen 3.6 only |
|------|-------|----------|--------|--------|--------------|-------------|---------------|
| csvrow | 20 | 75% | 90% | +15% | [-10%, +40%] | 5 | 2 |
| ini | 20 | 0% | 55% | +55% | [+35%, +75%] | 11 | 0 |
| semver | 20 | 45% | 65% | +20% | [-15%, +55%] | 9 | 5 |
| shlexlite | 20 | 15% | 90% | +75% | [+55%, +90%] | 15 | 0 |
| ALL | 80 | 34% | 75% | +41% | [+26%, +55%] | 40 | 7 |

Most of the gain is in `ini` and `shlexlite`. In `csvrow` and `semver` the interval includes 0.

### Secondary measures (reported, never decide)
| Measure | Qwen 3.6 | Qwen 4 |
|---------|----------|--------|
| Total tokens, all 80 attempts | 1,981,173 | 1,623,453 |
| Total seconds, all 80 attempts | 16,537.8 | 9,833.9 |
| Mean seconds per attempt | 206.7 | 122.9 |
| Complete escalation answers | 65 | 78 |
| Escalation output tokens in those answers | 769,544 | 367,603 |
| Median output tokens per answer | 12,101 | 3,773 |
| Median output tokens per second | 99.9 | 92.1 |
| Median engine start, seconds | 16.8 | 27.3 |

The tokens of a reply that was cut are not recorded, so the token figures are too low, most of all for Qwen 3.6: its 14
cut escalation answers are missing, and so are the worker and reviewer replies that Ollama stopped for repeating
themselves, 7 in the Qwen 3.6 run and 4 in the Qwen 4 run. Qwen 4 was faster per attempt because its answers were
shorter, not because it wrote faster.

### What this does not show
- Which part of the change helped. The two setups differ in model, quantization, engine build and flags together.
- That Qwen 4 is better in general. These are four project tasks, with one run per model on one machine, one after the
  other. Code tasks, research tasks and security work were not measured.
- How either model does with the default `project_test_timeout: 120` or without the 6-minute limit.
