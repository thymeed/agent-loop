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
