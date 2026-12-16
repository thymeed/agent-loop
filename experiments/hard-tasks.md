# Hard task set: how the tasks were chosen (rule written 2026-12-07, before any attempt)

Status: written before the screening run. Do not edit the rule after seeing results; add a dated note instead.

## Question
`evals/` has six tasks and the current setup passes almost all of them, so a change that helps or hurts shows up as
a tie. Add a few tasks that the current setup (4B lead, 7B worker and reviewer, 35B escalation) still fails, each with
its own tests, so future changes have room to show a difference.

## Candidates
Five small project tasks, each a package with a stub that fails and a test file, written to have exact edge cases the way
`csvrow` does: `shlexlite` (command-line splitting with quotes and escapes), `semver` (Semantic Versioning 2.0.0
precedence), `bucket` (token bucket with an injected clock), `osa` (optimal string alignment distance and a closest-match
helper), `ini` (a small INI dialect with quotes, inline comments and continuation lines). Every task text states every
rule its tests check. Each has a reference solution kept in the test suite, which must pass all of its tests while the
shipped stub fails them.

## Screening run
Default config plus output caps on every Ollama role (`num_predict`: lead 1024, worker 4096, reviewer 1024), no token
budget, 3 attempts per candidate, one run at a time, in the order above. The escalation is the 35B on PolyStrata, started
on demand.

## Rule
- A candidate is KEPT if it passes at most 1 of its 3 attempts.
- A candidate that passes 2 or 3 of 3 is DROPPED (not hard enough).
- An attempt that ends in an infrastructure error counts as a failure, but a candidate with 2 or more errors in its 3
  attempts is rerun once from scratch and the rerun is used.
- The set is whatever is kept. If fewer than 3 candidates are kept, say so and add candidates in a new dated note; do
  not loosen the rule.

## Selection bias, stated up front
A task kept because it failed in the screening run looks harder than it is by chance alone. So the screening run is never
used as a baseline: any comparison on these tasks uses a fresh run made after the set was frozen.

## Report
One line per candidate: passes out of 3, escalations and escalation passes, mean seconds, errors, KEPT or DROPPED. Drops
are reported the same as keeps.

## Result note 2026-12-07

Set frozen: `evals-hard/` holds three tasks, `shlexlite`, `semver` and `ini`. That is the rule's minimum (3 kept), so the set has 3 tasks. Bucket and osa were dropped and are not shipped. The screening run is never a baseline for these tasks (selection bias, see above); compare only with fresh runs made after the set was frozen.

Screening run: default config plus output caps (`experiments/caps.yaml`), 3 attempts per candidate, 15 attempts, 0 errors. One line per candidate:

- shlexlite: 1 of 3 passed; all 3 attempts escalated, 1 of 3 escalated attempts passed; mean 163.6 s; errors 0; KEPT
- semver: 0 of 3 passed; all 3 attempts escalated, 0 of 3 escalated attempts passed; mean 218.2 s; errors 0; KEPT
- bucket: 2 of 3 passed; all 3 attempts escalated, 2 of 3 escalated attempts passed; mean 143.7 s; errors 0; DROPPED
- osa: 2 of 3 passed; all 3 attempts escalated, 2 of 3 escalated attempts passed; mean 201.5 s; errors 0; DROPPED
- ini: 0 of 3 passed; all 3 attempts escalated, 0 of 3 escalated attempts passed; mean 351.2 s; errors 0; KEPT

## Dated note, 2026-12-16: when the rule was written (appended; nothing above is edited)

- I first wrote the rule, in a scratch copy, at 2026-12-06 20:58:49 local time, 16 s before the screening run started
  (20:59:05, `hard-screen-20261206-205905-9ab9.json`).
- The "2026-12-07" in the title is the UTC date of that moment.
