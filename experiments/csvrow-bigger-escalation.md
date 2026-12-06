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
