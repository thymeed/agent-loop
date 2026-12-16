# csvrow "bigger-escalation" experiment: design (2026-12-06, nothing has run)

Status: the owner has answered the three open questions (below) but has not yet OKed starting the run. Once he does,
and before any attempt, this rule is frozen; after that add a dated note instead of editing it. Follows
`csvrow-bigger-worker.md` (which is not edited).

## Question
Bigger worker: control 1/10, bigger worker 10/10 (d = 9). Does the big model also help when it only gets the
escalation attempt? In control, 9 of 10 attempts hit the 3-rejection cap and escalated to `qwen3:8b`, and 0 of those
escalations passed. If a 35B escalation rescues those, the big model is needed once per stuck run, not on every lap.

## Variants
| Id | Change | How it is built |
|----|--------|-----------------|
| control | none (worker 7B, escalation `qwen3:8b`) | existing report `csvrow-control-20261206-041032-67d8` (1/10); reused, see Open questions |
| bigger-escalation | escalation role is `openai:qwen3.6-35b-a3b-ud-q3_k_m@http://127.0.0.1:8080/v1`; worker, lead, reviewer unchanged | config patch `experiments/csvrow-bigger-escalation.yaml` plus the null clear described below (merged, PR #7) |

## Code change needed first (done: own unit, PR #7)
The patch alone did not load. `config.yaml` sets `model_options.escalation.reasoning: false`, a patch cannot delete a key,
and `config._check_model_options` refuses options for any non-`ollama` spec. Real output, run 2026-12-06 with the draft patch:
`ValueError: model_options for 'escalation': options are only supported for ollama models`.
The fix, merged in PR #7: a patch can write `model_options: {escalation: null}` to clear that role's options. A null for a
role that has no model raises, so a misspelled role cannot load as a silent no-op. The check that refuses options on
`openai:` roles stays. A test shows the refusal still fires without the clear, and that the clear is what lets the
openai escalation load.

## Known confound
The control's escalation is `qwen3:8b` with thinking off (`reasoning: false`). The `openai:` provider takes no options,
so the 35B runs with the server's own thinking budget (48,579 output tokens in the bigger-worker runs). A difference d
therefore measures model size and thinking together; it cannot say which one helped.

## Sample
10 attempts of bigger-escalation, `--only csvrow --attempts 10`. Control: 10 attempts (reused or fresh, per the owner).

## What counts
- Pass = the run ends with the task's own tests green in the sandbox.
- Infrastructure errors count as failures. If a variant has more than 2 errors out of 10, rerun that variant once
  from scratch and use the rerun.
- d = bigger-escalation passes minus control passes, out of 10.

## Decision table (one row applies; rows cover every integer d)
| d | Outcome |
|---|---------|
| d <= 2 | DROP the variant: not shown to help. |
| 3 <= d <= 5 | REPEAT: run 10 more attempts of the variant and of control. Over the combined 20 each, ADOPT-CANDIDATE if d >= 6, otherwise DROP. |
| d >= 6 | ADOPT-CANDIDATE. |

ADOPT-CANDIDATE is not adoption. A candidate must also run the other five eval tasks at `--attempts 3` and lose no more
than one pass in total against the baseline before it becomes default.

## Secondary measures (reported, never decide)
- Per variant: attempts that escalated, and escalation passes among them (read from the reports; "not measured" if not exposed).
- Mean seconds and tokens per attempt.

## Report
One line per variant: passes/10, d, mean seconds, errors, escalations and escalation passes, outcome from the table.
Nulls are reported the same as wins. Reports go to `runs/evals/` with labels `csvrow-<id>`.

## Questions put to the owner (answered 2026-12-06)
1. Control: reuse `csvrow-control-20261206-041032-67d8` (same config, same day, 1/10) or run a fresh one?
   Answer: reuse. The bigger-worker rule asked for a fresh control, so this is a deliberate difference from it.
2. Is the table above (copied from the bigger-worker rule) the one you want? Answer: yes.
3. OK to run the code change as its own unit before any run? Answer: yes; it is PR #7, merged.


## Dated note, 2026-12-06: results and decision (appended; the rule above is not edited)
The status line at the top of this file predates the runs: both ran on 2026-12-06 and nothing above is changed.

Results (read from the report files in `runs/evals/`, all `finished: True`, no `--budget`):
- csvrow, `csvrow-bigger-escalation-20261206-142703-d204`: **10/10** against the reused control `csvrow-control-20261206-041032-67d8` at **1/10**, so d = 9. Decision table: d >= 6, ADOPT-CANDIDATE.
  0 errors; 10 escalations, 10 escalation passes (control: 9 escalations, 0 passes). Mean 146.8 s and 19,504 tokens per attempt (control: 35.7 s and 10,259).
  All 10 patches changed only `csvrow/parse.py`; the test-file hash equals the fixture in all 10. Against Python's `csv` module, each patch matches on 23 of 25 inputs
  and differs on the same two (`''` and `a"b,c`), as the bigger-worker patches did. So 10/10 means 10/10 on the 11 tests.
- The other five tasks, `bigger-escalation-others-20261206-152133-0a0d`, 3 attempts each: **15/15** (fizzbuzz, intervals, palindrome, slugify, wordwrap 3/3 each), 0 errors,
  3 escalations. The baseline for the same five (`baseline-20261029-170057-83ae`) was 13/15 (intervals 2/3, slugify 2/3). The condition "lose no more than one pass in total
  against the baseline" is met (+2, no task lost a pass).

Decision (owner, 2026-12-06): "Once main CI on 56df0da is green, I'm adopting bigger-escalation as the default." Main CI on `56df0da` was green (all five jobs `success`).
`config.yaml` now sends the escalation to the 35B on PolyStrata and sets no model options for it. The control and think-* patches and the older csvrow patches were pinned to
`ollama:qwen3:8b` (thinking off, as before), and each of the nine patches resolves to the same configuration as before the change.

Caveats that stay attached to this decision:
- The baseline ran with `--budget 40000` and a thinking-on `qwen3:8b` escalation. The five-task run had no budget and the 35B escalation, so the comparison is not like for like.
- The control's escalation is `qwen3:8b` with thinking off; the 35B runs with the server's own thinking budget. d = 9 measures model size and thinking together; it does not say which one helped.
- Only 3 attempts per task on the five tasks (one flip moves a task by 33 points) and 10 on csvrow.
- Mean seconds per attempt on csvrow went from 35.7 to 146.8, and the easy tasks that never escalate were slower than in the baseline (cause not tested). Seconds on this GPU also depend
  on Ollama models sharing it: a fix that unloads them before the escalation call is in `agent_loop/nodes.py` (PR #9).
- The default now needs PolyStrata running on 127.0.0.1:8080 and `requirements-openai.txt`. Without PolyStrata an attempt that reaches the escalation fails at that call; there is no start-up check yet.


## Dated note, 2026-12-06 (evening): two runs on main `5f156ba` (appended; nothing above is edited)
Both read from the report files in `runs/evals/`, both `finished: True`, no `--budget`.

**Run 1: csvrow, 10 attempts, the old escalation model on the same terms as the 35B.** Report `escalation-8b-capped-csvrow-20261206-175005-32a6.json`.
Patch (a local file, not committed): escalation `ollama:qwen3:8b`, `reasoning: null` (the model's own thinking), `num_predict: 12288`, and top-level `num_ctx: 16384`,
which applies to every Ollama role (today's 35B csvrow run used 8192 for the lead, worker and reviewer).
- **1/10 passed** (attempt 10, 2 laps, no escalation); **8 capped**; **1 error**. 8 escalations, 0 escalation passes (the 35B run: 10 escalations, 10 passes; the control: 9 and 0).
  Mean 217.0 s and about 17,730 tokens per attempt (35B run: 146.8 s and 19,504; control: 35.7 s and 10,259).
- The first try, with no `num_predict`, was cancelled after 20 minutes on attempt 1's escalation call, still generating (GPU at 95% throughout).
  Its partial folder is `escalation-8b-thinking-csvrow-20261206-172732-8c73`; it has no report and is not counted.
- Attempt 4's error is `ResponseError: prediction aborted, token repeat limit reached`, raised by the 7B worker in lap 2 after one retry, at 21.7 s, before any escalation.
  It is not an out-of-memory or load failure: the trace and the run log have no match for `out of memory`, `cudaMalloc`, `failed to load`, `unable to load`, `CUDA error` or `oom`
  (Ollama's own server log was not searched).
- 7 of the 8 escalation calls ended at exactly 12,288 output tokens; the eighth used 10,827. The cap probably cut the thinking off, but the replies were not read, so this run does
  not cleanly separate model size from the cap. It is also a different model family and quantization from the 35B, so it does not isolate size.

**Run 2: all six tasks, 3 attempts each, default config, PolyStrata closed at the start (the loop started it).** Report `default-full-ondemand-20261206-182648-4038.json`
(`local_config: true`, no patch).
- **16/18 passed**: csvrow 2/3, slugify 2/3, fizzbuzz, intervals, palindrome, wordwrap 3/3 each. 0 errors. 7 escalations, 5 escalation passes
  (csvrow 3 escalations, 2 passed; slugify 3, 2 passed; intervals 1, passed). The two failures are `capped` after the one escalation attempt.
- 1,100.8 s in total (mean 61.2 s per attempt) and 116,091 tokens (mean about 6,450).
- csvrow attempt 3: the 35B answered in 122 s with 6,756 output tokens (not cut off) and its patch left 6 of 11 tests failing (the first shown is `parse_row("a,,c,")` returning
  `['a', '', 'c']`). Not read beyond the trace: why the 35B got those cases wrong.
- Before the run nothing listened on 8080; after it ended nothing listens on 8080 and no process has `polystrata` or `8080` in its command line. The one `llama-server.exe` left belongs to Ollama
  (its parent is `ollama.exe serve`).
- Against the earlier same-day 35B runs (csvrow 10/10, the other five 15/15) this is csvrow 2/3 and the other five 14/15 (slugify 2/3). At these sample sizes one flip moves a task by 33 points,
  so this is not a measured change.

## Dated note, 2026-12-16: start-up check (appended; nothing above is edited)

- The note above says "there is no start-up check yet". Since #12 (`532317a`) there is one in `evals.py`: before the
  first attempt it asks every `openai:` server in the config for `<address>/models` and stops, naming each one that does
  not answer with HTTP 200.
- `loop.py` still has no such check. When `escalation_server` is set, the escalation server is not asked, since the loop
  starts it on demand.
