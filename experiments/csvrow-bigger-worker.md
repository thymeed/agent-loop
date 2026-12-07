# csvrow "bigger-worker" experiment: design (pre-registered 2026-12-06)

Status: written before any attempt. Do not edit the rule after seeing results; add a dated note instead.

## Question
All four csvrow variants dropped (control, path, no-plan, qwen3-worker). The open question:
is the limit the model size (4B lead / 7B coder), or the prompt/task design?
Test with a bigger worker: Qwen3.6-35B-A3B heretic (Q3_K_M, 64k context) served by PolyStrata
at 127.0.0.1:8080 (OpenAI-compatible endpoint).

## Variant
| Id | Change | How it is built |
|----|--------|-----------------|
| control | none | `experiments/control.yaml` |
| bigger-worker | worker is `openai:qwen3.6-35b-a3b-ud-q3_k_m@http://127.0.0.1:8080/v1` | config patch `experiments/csvrow-bigger-worker.yaml` |

The bigger-worker uses PolyStrata's OpenAI-compatible endpoint on localhost. No code changes.
The lead and reviewer stay on their ollama models (gemma3:4b and qwen2.5-coder:7b).

## Sample
10 attempts per variant, `--only csvrow --attempts 10`: 20 attempts total.
Run control first, then bigger-worker.

## What counts
- Pass = the run ends with the task's own tests green in the sandbox.
- Infrastructure errors count as failures. If a variant has more than 2 errors out of 10,
  rerun that variant once from scratch and use the rerun.
- d = bigger-worker passes minus control passes, out of 10.

## Decision table (one row applies; rows cover every integer d)
| d | Outcome |
|---|---------|
| d <= 2 | DROP the variant: not shown to help. |
| 3 <= d <= 5 | REPEAT: run 10 more attempts of the variant and of control. Over the combined 20 each,
  ADOPT-CANDIDATE if d >= 6, otherwise DROP. |
| d >= 6 | ADOPT-CANDIDATE. |

ADOPT-CANDIDATE is not adoption. A candidate must also run the other five eval tasks at
`--attempts 3` and lose no more than one pass in total against the baseline before it becomes default.

## Secondary measure (reported, never decides)
Per variant, the share of attempts whose first worker reply applied at least one file block.
Read from the traces; if the traces do not expose it cleanly, say so and report "not measured".

## Report
One line per variant: passes/10, d, mean seconds, errors, outcome from the table.
Nulls are reported the same as wins. Reports go to `runs/evals/` with labels `csvrow-<id>`.

## Note 2026-12-06 (after the rule above, rule unchanged)
"No code changes" was wrong: the `openai:` provider did not exist. It was added to `agent_loop/config.py`
and accepts only an explicit loopback `http` address (a spec without one, or with any other host, is refused
before a client is built). It needs `pip install -r requirements-openai.txt`.


## Dated note, 2026-12-06: results (appended; the rule above is not edited)
The status line at the top of this file predates the runs. Read from the report files in `runs/evals/`, both `finished: True`, no `--budget`:
- csvrow, `csvrow-bigger-worker-20261206-041926-0683`: **10/10** against the control `csvrow-control-20261206-041032-67d8` at **1/10**, so d = 9. Decision table: d >= 6,
  ADOPT-CANDIDATE. 0 errors, 0 escalations. Mean 163.0 s and 17,294 tokens per attempt (control: 35.7 s and 10,259, 9 escalations, 0 escalation passes).
- Secondary measure (first worker reply applied at least one file block): not measured here.
- Not adopted as the default worker: the follow-up, `csvrow-bigger-escalation.md`, tested the 35B on the escalation attempt only, and that variant became the default.
  The candidate condition (the other five tasks, 3 attempts each, no more than one pass lost against the baseline) is recorded in that file for that variant; no five-task run of the bigger worker is recorded here.
