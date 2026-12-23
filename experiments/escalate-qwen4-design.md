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
