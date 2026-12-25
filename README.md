# agent-loop

Lead → worker → check → reviewer loop with a 3-rejection cap, built on LangGraph
and local models: `gemma3:4b` plans and `qwen2.5-coder:7b` writes and reviews (both on Ollama), and
Qwen4-35B-A3B, served by PolyStrata on this machine, gets one escalation attempt at the cap
(set per role in `config.yaml`).
Three kinds of task share the loop: **code** (a function checked by asserts), **project**
(changes to a real directory, checked by its own pytest) and **research** (answers checked
against fetched arXiv abstracts). Model output is never trusted: everything it writes runs in
a locked-down Docker sandbox, and deterministic checks, not the models, decide what passes.

- `lead` writes a short plan.
- `worker` writes a solution (code in a fenced block).
- `check` extracts that code and runs it in a Docker sandbox (see below) against fixed
  asserts, storing `tests_passed` / `test_output`.
- `reviewer` sees the task, solution, and real test results. A model "APPROVED"
  cannot override a failing run — `route` requires `tests_passed` to finish.
- After 3 rejections an optional stronger model gets one attempt (see Escalation),
  then the graph pauses at `ask_tai`. A reply that is *exactly*
  `stop` or `accept` (case and trailing punctuation ignored) ends the run and
  records an `outcome`; anything longer is guidance, resets the counter, and
  sends it back for another lap.
- Ollama stops a reply that keeps repeating tokens; the call is retried once. If the second try is
  stopped the same way, a `worker` or `reviewer` call costs one lap instead of ending the run: the
  worker's lap fails without anything being checked, and a stopped review counts as a rejection.
  The call is counted with 0 tokens. The same stop in any other call still ends the run with an error.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Needs Ollama (with the models above pulled) and Docker running.

**The default escalation model needs PolyStrata.** `config.yaml` sends the escalation attempt to
`qwen4-35b-a3b-ud-q3_k_xl` on PolyStrata at `127.0.0.1:8080` through the `openai:` provider, so
PolyStrata must be running with that model, and the extra package below must be installed
(`requirements-openai.txt`; without it the loop stops at start-up and says so). Without PolyStrata
`loop.py` runs, but stops when an attempt reaches the escalation, before the call; `evals.py` stops
before the first attempt and names the server (see "Starting the server on demand" for starting it
automatically). To go back to Qwen 3.6, set `escalation:` in `config.yaml` to
`openai:qwen3.6-35b-a3b-ud-q3_k_m@http://127.0.0.1:8080/v1` and have PolyStrata serve that model. If
`escalation_server` is set, its command must start the model that `escalation:` names. To go back to
`qwen3:8b` on Ollama (`ollama pull qwen3:8b`; thinking off, as before): run with
`AGENT_LOOP_CONFIG=experiments/control.yaml`, or in `config.yaml` set `escalation: ollama:qwen3:8b`
and add `model_options: {escalation: {reasoning: false}}`. To turn escalation off, delete the
`escalation:` line.

### Optional: a local OpenAI-compatible server for a role

A role in `config.yaml` can use a model served on this machine through an OpenAI-compatible API,
written `openai:<model>@http://127.0.0.1:<port>/v1`. This needs one extra package:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-openai.txt
```

Only `127.0.0.1` and `[::1]` over plain `http` are accepted (not `localhost`, no credentials in the address),
and the client ignores proxy settings in the environment, so it sends prompts and code only to this machine.
`model_options` are Ollama's and are refused for these roles. Example: `experiments/csvrow-bigger-worker.yaml`.
A role that has options set (the escalation role does, once switched back to `qwen3:8b`) also needs
`model_options: {escalation: null}` in the patch when it moves to an `openai:` model, which clears them.
A null for a role that has no model is an error, so a misspelled role name cannot pass silently.
Before an escalation call to an `openai:` model, the loop asks this machine's Ollama to unload the models it has loaded
(`keep_alive: 0`), because they hold VRAM the other server needs; if Ollama cannot be reached, the run goes on.

**Starting the server on demand.** Set `escalation_server` and the loop starts the server itself when it is down.
Before an escalation to an `openai:` model, if `<address>/models` does not answer with HTTP 200, the loop runs `start`
(the command, then its arguments), waits until that address answers, then unloads Ollama and makes the call.
`ready_timeout` is the wait in seconds (default 300). If something else already accepts connections at that address,
the loop does not launch onto it: the run ends with an `InfrastructureError`. Right after the call, even one that
fails, the loop stops the server, with the processes it started, waits for them to exit (how long is below), and then
waits up to 10 s more until nothing listens at the address, so the Ollama models get the GPU back for the next step (it
says so on stderr if something still listens there after that, or, on Windows, if the job object that holds the server
cannot be used: a running launcher is still stopped with its tree, but what an exited launcher left behind is not);
the next escalation starts it again. It stops only a server the loop started; a server you started yourself is never
stopped. If the command cannot run, exits with an error before the server answers, or the timeout passes, the run ends
with an `InfrastructureError` (an eval attempt is counted as an error, not a failed attempt, unless the
attempt's time limit cut the wait: then it is a `timeout`). A launcher that exits
with code 0 is not an error, since it may have left the server running; the loop still stops what the launcher left
behind, also when it exits with an error and before it starts the launcher again, and it waits until nothing listens
at the old server's address before it does. On Windows, the launcher starts suspended, is put in a job object and only
then runs, so every process it starts is in the job, and the stop terminates the job and waits (up to 10 s) until no
process in it is running (it says so on stderr if some still are). If the job cannot be created or used, a
still-running launcher is stopped with its tree (`taskkill /T`) and nothing else is signalled.

On POSIX the launcher is not reaped until its stop is done (the one exception is below), so its PID and process group ID
stay reserved and the signals to its process group, also after it exited, cannot reach a stranger's group. Processes
that left the group are stopped too, but only while the launcher is still running (once it exited they lose their parent
link). Each of them gets SIGTERM, and SIGKILL if it is still running after the wait, but only while its start time (from
`/proc`, else `ps`) is still the one read when it was listed. When the start time could not be read at the listing, it
gets SIGTERM but no SIGKILL; a read that fails right before SIGTERM means no SIGTERM for that process. A later read that
fails before SIGKILL is tried again until the stop ends: in every later wait if the launcher outlived the wait after
SIGTERM, else only in the last one. A listed process that got no SIGKILL of its own because its start time could not be
read, and that is still running at the end, is reported on stderr. A process group with a member still running after the
wait gets SIGKILL too, whether or not the launcher has exited. Zombies of the group do not count as members when
waiting.

If the process table (`/proc` or `ps`) cannot be read, or the group check sees that it is cut off, an exited launcher
cannot be told from a running member, so the group gets SIGKILL and the launcher is reaped right after it, during the
stop: as soon as the wait for the group finds the table unreadable, or at the end of the 10-second grace period after
SIGTERM when the launcher's exit was not seen. The launcher is checked again before every group signal: one that
something else reaped, before or during the stop, gets no further group signal, only a warning; if that is seen right
after the launcher's processes are listed, none of them is signalled either. The group gets SIGKILL once; only when the
table is lost after that SIGKILL does it get a second one right before the launcher is reaped. A cut-off list of the
launcher's processes is still used, and warned about on stderr.

Stopping the processes takes at most 20 s on every platform, `ps` calls included (each may take up to 10 s, cut to what is
left of the 20 s, and none runs once they are spent; no pause runs past the 20 s); the wait until nothing listens at the
address can add up to 10 s, plus its last port check of up to 1 s. An eval attempt keeps 32 s back from its deadline
(20 s, 10 s, 1 s for that last check and 1 s to spare) while a server
is up that the attempt started or, once the attempt escalates, that an earlier attempt started and the loop still tracks,
so the stop fits inside the attempt's time limit (see "Time limits" under Evals).

On macOS starting the server also works with Python 3.12. The loop reads that the launcher exited without reaping it
with `waitid`: Python's `os.waitid` where it has it, else on macOS the C library's, through `ctypes`. If that call fails
although the launcher is still the loop's own child, the launcher counts as still running and the loop warns once. On a
system where neither is available the loop does not start the server and the run ends with an `InfrastructureError`; a
server you started yourself is still used.

The server's output goes to `runs/escalation-server.log`. The setting is off unless named. Your command holds a local
path, so put it in `config.local.yaml` next to `config.yaml`; git ignores that file and the loop loads it by itself when
it exists. It is layered after `config.yaml` and before the `AGENT_LOOP_CONFIG` patch, so the automatic start works with
an experiment patch too (a key in the patch wins over the same key in `config.local.yaml`). Setting the environment
variable `AGENT_LOOP_NO_LOCAL_CONFIG=1` makes the loop skip the file (only the value `1` counts); the test suite sets
it, so no test starts your server. An eval report records `local_config: true` when the file was loaded, and nothing
from it:

```yaml
escalation_server:
  start: ["C:\\path\\to\\your\\start-polystrata.bat"]
  ready_timeout: 300
```

The command must start the model that `escalation:` names, so change the two together. This also holds when an
experiment patch sets `escalation:`, as `caps` and `reflect` do.

**The model is checked.** Before every call to an `openai:` model, whatever the role, the loop looks for the configured
model name among the ids in the server's `<address>/models` reply, also for a server that was already up, and again
before a retry. Only an exact match counts. If the list names other models only, or cannot be read, the run ends with a
`WrongModelError` (an `InfrastructureError`) and that call is not made. An entry that declares output modalities without
`text`, such as an image model, does not count as a model here. A list with no model in it means nothing is loaded
(PolyStrata's after its engine crashed): the call goes out, and the list is asked again after the answer. The answer is
used only if the list then names the model; otherwise it is thrown away. If the list then names other models only, or
cannot be read, the run ends with the same `WrongModelError`. If it still has no model in it (the engine stopped again
right after the answer), that is an `InfrastructureError`, not a wrong model: an eval records that attempt as `error`
and goes on. A server that does not answer `<address>/models` with HTTP 200 ends the run with an `InfrastructureError`,
since its model cannot be checked (in an eval that attempt is an `error`, or a `timeout` when less than 3 s of it were
left). The one exception is the first call of an escalation with `escalation_server` set: the loop starts the server
then, but not before a retry. A server the loop started is stopped; one you started is left running. On a
`WrongModelError`, `evals.py` saves the report so far, without the attempt that was running, and stops the whole eval,
since every later attempt would meet the same server.

Start PolyStrata with `--strict-model` as well. Without it, PolyStrata answers a request for Qwen 4 with Qwen 3.6 and
no error when Qwen 3.6 is loaded. With it, the server itself refuses a name that is not the loaded model or one of its
aliases.

**Stopping when Ollama falls back to the CPU.** Set `ollama_gpu_only: true` (off by default; a machine setting,
so `config.local.yaml` is a good place) and, after every call to an `ollama:` model, the loop asks this machine's
Ollama (`/api/ps`) where its loaded models are. If any is not wholly in VRAM, the run stops with an `OffGpuError`;
it also stops when that cannot be checked (Ollama not on this machine, no answer, no sizes in the answer, or
the model that just answered not in the list).
`evals.py` does not count it as one attempt's error: it saves the report so far, without the attempt that was
running, and stops the whole eval.

Before the first attempt, `evals.py` asks every `openai:` server in the config for `<address>/models`
and stops, naming each one that does not answer with HTTP 200 and each one whose list cannot be read or names other
models only (a list with no model in it passes here; the check at each call covers it).
The escalation server is not asked when `escalation_server` is set, since the loop starts it on demand and checks
its model then; a server for any other role must already be up.

## Run

```powershell
.\.venv\Scripts\python.exe loop.py                      # built-in palindrome task, interactive owner call
.\.venv\Scripts\python.exe loop.py tasks/fizzbuzz.yaml   # your own task (see below)
.\.venv\Scripts\python.exe loop.py --cap --resume stop   # force the cap, then end as capped (not an owner stop)
.\.venv\Scripts\python.exe loop.py --max-pauses 1        # pause once and exit
.\.venv\Scripts\python.exe -m pytest _smoke_test.py -q   # tests: fake models, no Ollama; needs Docker running
$env:AGENT_LOOP_SKIP_DOCKER=1; .\.venv\Scripts\python.exe -m pytest _smoke_test.py -q   # same, skipping the Docker tests
node jstests\logic.test.js                               # the dashboard page's logic (needs Node)
```

More than one task, or a directory, runs them one after another and prints a summary:

```powershell
.\.venv\Scripts\python.exe loop.py tasks --resume stop
```

## Saved runs and resuming

Everything lands in `runs/` (gitignored). `runs/checkpoints.sqlite` holds the graph
state after every node, and `runs/<thread>.json` is the final record of a run: result,
answer, review, test output and the token table. The thread id defaults to
`<task>-<timestamp>`; set your own with `--thread`.

If a run is killed, or stopped with `--max-pauses`, pick it up later, even from a new
process (it asks the owner call again if it was paused at one):

```powershell
.\.venv\Scripts\python.exe loop.py --continue <thread>
```

## Escalation

When a task hits the rejection cap, the model under `escalation:` in `config.yaml` (Qwen 4 35B on
PolyStrata; see Install) gets one attempt, with the same prompt and the same `check`, before the
owner is asked. Its tokens show on their own `escalate` row. An owner reply that is guidance
resets the cap and earns another escalation. Delete the `escalation:` line to turn it off; the
escalation model should differ from the worker to be worth anything.

Qwen 4 35B-A3B replaced Qwen 3.6 35B-A3B as the escalation on 2026-12-24. I ran 80 attempts per model on
`csvrow`, `ini`, `semver` and `shlexlite`: Qwen 4 passed 60 and Qwen 3.6 passed 27, and the mean time per
attempt was 122.9 seconds against 206.7. Both runs used settings that are not the defaults and can change
the result: 6 minutes per attempt (`--attempt-limit 360`; the default is 5), 30 seconds per project test
run (`project_test_timeout: 30`; the default is 120), and output caps (`num_predict`: 1,024 tokens for
the lead and the reviewer, 4,096 for the worker; the default is none). I did not compare the two models
with the default settings. These are four project tasks on one machine, so the result says nothing about
code or research tasks. Decision record for this switch: `experiments/escalate-qwen4-design.md`; for the
earlier switch to Qwen 3.6, with its numbers and caveats: `experiments/csvrow-bigger-escalation.md`. How
to go back to Qwen 3.6: see Install.

Neither 35B takes model options: each runs with the server's own thinking budget. The old
`qwen3:8b` escalation ran with thinking **off** (`model_options: escalation: reasoning: false`),
which follows from the experiment below. When a thinking model does think, its reasoning is stripped from the reply
before anything is parsed, so draft file blocks inside it can never reach the workspace; the
dashboard still shows the full text.

### Escalation findings (2026-10-29)

Question: is `qwen3:8b`'s thinking worth its cost as the escalation model? Three variants ran one
after another on the three tasks that actually reach escalation (`csvrow`, `slugify`, `intervals`),
5 attempts each (15 per variant), `--budget 40000`. The rule was fixed before running: adopt a
variant only if its pass count is at most 2 below the control's **and** its mean seconds are at
least 30% lower.

| variant | passes | mean seconds | mean tokens | escalated, then rescued | rule |
|---|---|---|---|---|---|
| thinking default (control) | 10/15 | 90.4 | 7,257 | 5, then 1 | |
| thinking off | 9/15 | 30.0 | 5,081 | 7, then 2 | adopted |
| thinking on, capped at 4,096 tokens | 7/15 | 62.3 | 6,869 | 8, then 0 | not adopted: 3 below |

What it shows, and what it does not:

- The saving is almost all one task. `csvrow` escalations took 233 s with default thinking and
  7 s with it off, and none rescued anything in any variant: 0 of 15 `csvrow` attempts passed
  (0 of 3 in the earlier baseline too). That task was beyond both models in these runs.
  Later note (added 2026-12-05, about the 2026-10-30 runs): `csvrow` is rarely solved, not never.
  With stricter tests (11 instead of 6), the control passed 1 of 10 (re-scored from saved code) and
  the path variant 1 of 10. The real passes (control attempt 9, path attempt 2) were approved on the
  first lap, with no escalation. Control attempt 10 was also approved under the 6 tests but has a
  quoting bug. Across the 2026-10-30 `csvrow` runs, escalation (`qwen3:8b`) rescued no attempt. See
  "csvrow findings (2026-10-30)" below.
- On `slugify` and `intervals`, thinking off rescued as many attempts as the other settings
  (2, 1 and 0 rescues for off, default and capped). Those counts are tiny: no evidence that
  thinking helps, not proof that it does not.
- Thinking off's missing pass is one attempt lost to an Ollama abort ("token repeat limit
  reached") before escalation was even reached; the control lost one the same way. Such aborts
  are now retried once.
- Only 10 attempts per variant can tell them apart (`csvrow` is 0 for all), so one flipped
  attempt is 10 points. Read this as "about three times faster at no visible cost", not as a
  ranking of the settings.
- The control ran after the reasoning-stripping fix, so it is not the setup of the earlier
  baseline: compare variants with each other, not with the baseline.

Reports are in `runs/evals/` (`control`, `think-off`, `think-capped`) and the patches in
`experiments/`. `experiments/think-default.yaml` re-creates the old control now that thinking is
off in `config.yaml`.

`_smoke_test.py` is also pytest-ready (`def test_*()` functions), so `pytest`
will collect it in CI.

Every run prints token usage per node (with call counts) from
`response.usage_metadata`, summed across retries.

### csvrow findings (2026-10-30)

Question: is `csvrow` unsolved because of the prompt or because of the models? Four variants ran
one after another on `csvrow` only, 10 attempts each, with the same models and `config.yaml`
unless stated below. The control ran first, under the original 6 tests, and was re-scored; the
other three ran later on the 11 tests. The pre-registered design is in `experiments/csvrow-design.md`.

The four variants:

- control: no change.
- path: the file-block example in the worker prompt uses a real project path (`csvrow/parse.py`)
  instead of `pkg/module.py`.
- no-plan: the worker gets the task and tests with no lead plan.
- qwen3-worker: the worker is `qwen3:8b` with reasoning off.

The rule was fixed before running. A variant is a candidate only if it passes at least 6 more
attempts out of 10 than the control. At 2 or fewer more, it is dropped. At 3 to 5 more, it is
repeated for 10 more attempts each and decided on the combined 20.

Two changes were made before any run. The fourth variant was first `plan-only`, then replaced by
`no-plan`, because the lead's prompt already says "No code, no preamble". The csvrow tests were
extended from 6 to 11 after control attempt #10 passed with a doubled-quote bug (`"a"",b"` came
back split). The control was then re-scored from its saved code, with no new model runs.

| Variant | Passes /10 | d | Mean s | Errors | Outcome |
|---------|------------|---|--------|--------|---------|
| control (re-scored) | 1 | - | 29 | 0 | - |
| path | 1 | 0 | 32 | 0 | dropped |
| no-plan | 0 | -1 | 27 | 0 | dropped |
| qwen3-worker | 0 | -1 | 52 | 0 | dropped |

The control's original report, made under 6 tests, says 2/10. Failed attempts ended at the
rejection cap. The control's original report calls those stops "stopped by owner".

The secondary measure (first worker reply applied at least one file block) was 9/10 for control,
and 10/10 for path, no-plan and qwen3-worker. The stray `pkg/csvrow/parse.py` write that the
example path invites happened in 3/10 control attempts, 0/10 path, 0/10 no-plan and 2/10
qwen3-worker attempts. The control's mean time comes from its original run.

What it shows, and what it does not:

- The results are preliminary: 10 attempts per variant, one task, one machine. One flipped
  attempt is 10 points.
- No variant was shown to help, so all three were dropped. Nothing changed in the defaults.
- Moving the example path removed the stray-file writes but not the low pass rate. Dropping the
  plan, or switching the worker to `qwen3:8b`, did not help either.
- Model size is a likely limit (a 4B lead and a 7B coder). This was not tested in these runs; see
  "csvrow findings (2026-12-06)" below.
- The raw reports are in `runs/evals/`, which is not committed, so readers cannot check these
  numbers from the repository. The design file `experiments/csvrow-design.md` is the committed
  record.

## Your own tasks

A task is a YAML file with a description and Python asserts. The worker's code is
placed above the asserts, so they call the function by name:

```yaml
task: Write fizzbuzz(n) in Python that returns a list of strings for 1..n ...
tests:
  - 'assert fizzbuzz(0) == []'
  - 'assert fizzbuzz(15)[-1] == "FizzBuzz"'
```

See `tasks/fizzbuzz.yaml`. `--cap` only works with the built-in task.

## Project tasks

`type: project` points the loop at a real directory and gates the result on the
project's own tests (`tasks/fix_slugify.yaml`, demo in `projects/slugify_demo/`):

```yaml
type: project
task: Make slugify() fold accents and collapse repeated dashes.
project: ../projects/slugify_demo   # relative to the task file
test_command: pytest -q             # default
requirements: ['six==1.17.0']       # optional; installed at image build time only
```

- Your project is never written. It is copied to `runs/<thread>/workspace`; the worker
  replies with whole files (` ```path/to/file.py ` blocks), which are applied only if the
  path is relative and inside the project (no `..`, drive letters, symlinks or `.git`).
  A bad path fails the lap; nothing from that reply is tested.
  A block for a file with a credential-like name (`.env`, `secrets.*`, ...) is ignored; the
  rest of the reply still counts. This includes Python modules such as `secrets.py`.
  A reply with no path block at all can still be applied: each block labelled `python` or `py`
  must have every top-level function, class, import and constant (type aliases included) of
  exactly one existing `.py` file in your project (never a test or protected file), and no two
  blocks may match the same file. A file without functions or classes matches only a block
  without them. A file with none of these names, over 100,000 bytes, or that does not parse is
  never matched. Any other code fence in the reply (three or more backticks or tildes outside
  those blocks) refuses it. If any block cannot be placed this way, nothing is written.
- Tests run with `pytest` (`python -I -m pytest`, pinned in the image) in the Docker sandbox:
  workspace mounted read-only, no network. On POSIX systems (not Windows) the loop first adds
  read permission (and enter permission on folders) for every user, because the container runs
  as another user and a project file that is `0600` would otherwise be invisible to it; it also
  makes a file the owner can already run runnable for everyone, never adds write, and skips
  symlinks. Packages in `requirements:` are installed while the
  image is built, never at test time, and they are code that runs inside the image. `pytest` and
  its dependencies (`pluggy`, `iniconfig`, `packaging`, `pygments`) are reserved there (any
  spelling is refused), since the image holds them fixed. Only `pytest` is pinned to a version;
  its dependencies are frozen at the versions pip resolved right after installing it, and the
  requirements install is held to those, so a requirement that needs another one fails the build
  rather than replacing it. The build context is made under `.scratch/`, never the system temp.
  The build also runs `sandbox/verify_pytest.py`: it records pytest's files right after that
  install and fails the build if a requirement, by accident, overwrites pytest's or its
  dependencies' files, or adds a file to their own package or dist-info folders (pip overwrites
  silently). A new file at the top level of site-packages is not seen, including a new top-level
  module and its `.pyc` in the shared `__pycache__`. It is NOT a defence against a hostile
  package, which can run code in every test process through a `.pth` file (even under `-I`) and
  can shadow pytest from the interpreter's stdlib directory. Only `pytest` commands get the `-I`
  treatment; another `test_command` still runs, but without that protection.
- **The worker cannot edit the tests.** This exists because it happened: in live runs the worker
  rewrote the tests it was being graded on, so a "pass" meant nothing. Do not loosen it to save a
  retry. `test_*.py`, `tests/`, `conftest.py`, `pytest.ini`, `pyproject.toml` and similar are
  protected: edits to them are ignored (the rest of the reply still counts) and checked again by
  content before every test run. Add globs with `protected: [...]`, or turn it off with
  `allow_test_edits: true` for tasks that need new tests.
- The result is `runs/<thread>/changes.patch`. Review it, then `git apply` it yourself
  from the project directory.
- Limits: Python and pytest only; small models often fail the whole-file format on
  large files; the worker sees about `max_context_chars` of the project per prompt.

### csvrow findings (2026-12-06): was model size the limit?

Question: the 2026-10-30 runs left open whether the 4B lead and 7B coder were the limit on `csvrow`.
Two runs on `csvrow` only, 10 attempts each, gave the 35B (Qwen3.6-35B-A3B, Q3_K_M, served by PolyStrata on
this machine) the worker role in one and only the escalation attempt in the other. The control was the
unchanged config. The rule was written before the runs (`experiments/csvrow-bigger-worker.md`,
`experiments/csvrow-bigger-escalation.md`): drop a variant that passes 2 or fewer more attempts than the
control, repeat (10 more attempts each) at 3 to 5 more, make it a candidate at 6 or more, and a candidate
must also run the other five tasks 3 times each and lose no more than one pass in total against the baseline.
The last row of the table came later and was not part of that plan.

| Variant | Passes /10 | Escalations, then passes | Mean s | Mean tokens |
|---------|------------|--------------------------|--------|-------------|
| control (7B worker, `qwen3:8b` escalation, thinking off) | 1 | 9, then 0 | 35.7 | 10,259 |
| 35B as the worker | 10 | 0 | 163.0 | 17,294 |
| 35B as the escalation only | 10 | 10, then 10 | 146.8 | 19,504 |
| `qwen3:8b` escalation, thinking on, capped at 12,288 output tokens, context 16,384 (later run) | 1 | 8, then 0 | 217.0 | 17,730 |

Both 35B variants are 9 passes above the control, so both were candidates. The other five tasks with the 35B
escalation, 3 attempts each, passed 15 of 15 (the baseline for the same five was 13 of 15), so the
escalation variant became the default (`experiments/csvrow-bigger-escalation.md` has the decision and its
caveats; Qwen 4 replaced it on 2026-12-24, see "Escalation"). A later run of the default config of
that time (the Qwen 3.6 escalation) on all six tasks, 3 attempts each, passed 16 of 18 (`csvrow` 2/3,
`slugify` 2/3, the other four 3/3 each), with 7 escalations and 5 escalation passes.

What it shows, and what it does not:

- On this task and these 11 tests, the 35B passes where the 7B and the 8B do not, even when it only gets the
  one escalation attempt. So the models were a limit on `csvrow`, and one 35B call at the escalation step was
  enough in all 10 `csvrow` attempts, so the big model is not needed on every lap. It was not enough every
  time on the full run: 5 of its 7 escalations passed.
- Size and thinking are not separated. The control's escalation ran with thinking off and the 35B runs with
  its server's own thinking budget. The `qwen3:8b` run with thinking on is not a clean test of either: 7 of
  its 8 escalation calls ended at exactly 12,288 output tokens (the eighth used 10,827), and it is a
  different model family and quantization from the 35B.
- 10 of 10 means 10 of 10 on the 11 tests. Each of the ten escalation patches matches Python's `csv` module on
  23 of 25 test inputs and differs on the same two (`''` and `a"b,c`).
- The price is time and a server: mean seconds per attempt on `csvrow` went from 35.7 to 146.8, and the
  default escalation needs PolyStrata on 127.0.0.1:8080 (it can be started on demand; see "Starting the
  server on demand").
- The samples are small: one task, one machine, 10 attempts per variant, and 3 per task on the other five,
  where one flipped attempt moves a task by 33 points. The 16 of 18 run is not a measured change from the
  earlier 15 of 15 and 10 of 10.
- The raw reports are in `runs/evals/`, which is not committed. The design notes, with dated result notes, are.

## Evals

Measure instead of guessing. `evals/` holds six fixed tasks with deterministic tests: two code
tasks and four small projects. Ollama must be running with the configured models pulled (the
harness checks first).

```powershell
.\.venv\Scripts\python.exe -m agent_loop.evals --attempts 3 --label baseline --budget 40000
.\.venv\Scripts\python.exe -m agent_loop.evals --compare runs\evals\<a>.json runs\evals\<b>.json
```

- Each attempt runs without a terminal (the owner call at the cap is `stop`), in its own thread,
  and the report `runs/evals/<label>-<timestamp>.json` is saved after every attempt, with a trace
  per attempt beside it. A failed attempt is recorded and the rest continue.
- `--compare` also prints the **paired change in pass rate**, B minus A, per task and overall, with a
  95% interval (`agent_loop/paired.py`). An attempt is paired with the same task and attempt number in
  the other report; the interval comes from resampling those pairs 10,000 times with a fixed seed, so the
  same two reports always print the same numbers. "includes 0: yes" means no change is within the
  interval. Attempts that only one report has are left out and counted, a report that stopped early
  is flagged, and two reports with different attempt limits get a note that their pass rates are not
  comparable (a report without `attempt_limit`, from before the limit, counts as no limit). The two
  attempts of a pair are independent runs, so pairing by number only keeps task difficulty out of the
  difference; it does not make them matched samples. The interval says nothing
  about runs made on other days or machines.
- `--only a,b` picks tasks, `--attempts N` repeats each, `--budget TOKENS` stops an attempt at the
  first node boundary after its total passes that number.
- **Time limits.** `--attempt-limit SECONDS` (default 300) cuts an attempt at that time and records
  it as a failed attempt with result `timeout` (the `tmo` column of the table; not counted as an
  error). `--run-limit HOURS` (default 8) ends the eval: no attempt starts after it, the attempt
  running then is cut at it, and the report says why it stopped under `stopped`. `0` turns either
  limit off, and the report records both. The cut lands where the attempt waits: each socket read,
  write and connect of a model request or of the arXiv fetch, the retry wait after a model error, a
  sandbox test run, an image check or build, or the escalation server's start; otherwise the run
  stops at its next step. Cleanup that must finish is paid for inside the limit: 32 s are kept back
  from the attempt's deadline while an escalation server is up that the attempt started or, once the
  attempt escalates, that an earlier attempt started and the loop still tracks (the stop, 20 s at
  most, the wait until nothing listens at its address, 10 s, its last port check, up to 1 s, and
  1 s to spare; see "Starting the server on demand"); the
  server is not started when no more than that is left, and its readiness is not asked once the
  deadline with those 32 s held has arrived. While a test container runs, 22 s are kept back
  (`docker kill` and `docker rm -f`, 10 s each, the 1 s pause between them, and 1 s to spare; a test
  run is not started when no more than that is left). So the attempt's own work is cut that much
  earlier and the cleanup still ends by the limit. Work cut that way ends the attempt: when that
  earlier deadline has arrived by the time the cleanup begins, the time kept back is not given back
  and the attempt counts as `timeout`; work that ended before it keeps the time left, even when its
  cleanup runs past that deadline. The limits of the short local checks are cut to the time left.
  Each holds for the whole request, not for each step (connecting, each read), so an answer that
  comes in pieces cannot take longer: the `ollama_gpu_only` check after a call (5 s, skipped once the
  deadline has passed), the Ollama unload before an `openai:` escalation (5 s for each request, none
  sent once the deadline has passed), the check whether the escalation server answers (3 s) and the
  check that nothing else listens at its address before it is started (1 s). The `openai` client
  makes no retries of its own (`max_retries=0`). The arXiv fetch takes at most 60 s in all, redirects
  included, also outside an attempt, and gives each connect, read and write at most 20 s (through a
  SOCKS proxy, the proxy's own handshake only has the 60 s). It looks up the host's address in a
  background thread whose wait stops at those 20 s, at the 60 s or at the attempt's deadline,
  whichever comes first, then tries each
  address in turn, moving on from one that refuses or times out. Each attempt in which the loop
  started the escalation server records `server_start_seconds`, how long that start took (also one
  that failed), and before the first attempt `evals.py` warns when `escalation_server.ready_timeout`
  is at least half of `--attempt-limit`, since a slow start can then use up most of an attempt. An
  attempt counts as escalated once its escalation call has started, even if that call then fails or
  is cut, so older reports can show fewer escalations for attempts that ended in an error.
- **Experiments are small patches.** `AGENT_LOOP_CONFIG` names a YAML file layered over
  `config.yaml` (models and `model_options` merge key by key), so it holds only the difference.
  `experiments/` has, among others, `control` (the old default escalation, `qwen3:8b` with thinking off),
  `think-default` (that model's own thinking), `think-off` and `think-capped`. In PowerShell:
  `$env:AGENT_LOOP_CONFIG = "experiments\think-off.yaml"`. A patch cannot turn the sandbox off or
  use an unknown option. Per-role `model_options` allow `reasoning`, `num_predict` and
  `temperature` only (`model_options: {escalation: null}` in a patch clears that role's options, needed
  when a patch moves the role to an `openai:` model; a null for a role with no model is an error);
  a thinking model's reasoning is stripped from its answer before use.
  A patch may also set `prompt_variants` (`real_path_example`, `no_plan`, `reflect`), which switch on prompt
  changes for experiments; an unknown name is an error, and the default is none.
- **The `reflect` variant** (off by default; `experiments/reflect.yaml` turns it on). After a red lap, the
  worker's model is asked for at most 6 short lines on which cases or rules the last attempt got wrong and what
  to change, and the next prompt shows them (kept to 1,500 characters; nothing parses them). It costs one more
  model call per red lap, also before the escalation call, and shows under its own `reflect` row
  in the token table, not as a lap; its tokens count against `--budget`.
  `experiments/caps.yaml` is the matching control: the same output caps (`num_predict`) on every
  Ollama role and no variant. Both patches also set the Qwen 3.6 escalation, the default when they were
  used. The experiment did not show that the variant helps, so it stays off:
  `experiments/reflect-design.md` has the design, written before any run, and the result.
- **Fixtures are frozen on purpose.** `evals/projects/slugify` is a copy of `projects/slugify_demo`
  so editing the demo cannot change eval numbers. `evals/FIXTURES.sha256` pins everything under
  `evals/`; the test suite fails if a fixture changes until you run
  `python -m agent_loop.fixtures evals --update` (the folder name is required), because earlier
  reports are no longer comparable after
  a change.
- **Hard set.** `evals-hard/` holds three harder project tasks, `shlexlite`, `semver` and `ini`, that
  the first screening run failed most of the time (rule and results in `experiments/hard-tasks.md`).
  Run it by passing the folder: `.\.venv\Scripts\python.exe -m agent_loop.evals evals-hard --attempts 3 --label hard`.
  It is pinned on its own (`evals-hard/FIXTURES.sha256`, checked by `python -m agent_loop.fixtures evals-hard`),
  and its reference solutions are kept in `_smoke_test.py`, not in the folder.
- Read the numbers with care: at 3-5 attempts per task, one flipped attempt moves a task by 20-33
  points. Treat differences of that size as noise and repeat before trusting them.

## Dashboard

See what the models are doing, live, and answer a paused run from the page:

```powershell
.\.venv\Scripts\python.exe -m agent_loop.dashboard    # prints a URL with a one-time token
```

Open that URL in your browser. Press `?` on the page for the keyboard shortcuts.

**Runs.** Search and filter by status. For one run you get a timeline of every model call
(full prompt and reply, tokens, seconds), the tests' output, reviews, pauses and the final
result, with filters (model calls, node results, pauses, only failures) and a search box.
*Charts* shows time and tokens per role and node and a call-by-call strip. *Patch* shows the
change as a unified or side-by-side diff. *Export report* downloads the run as Markdown.
Eval attempts are hidden from the list by default (use the "eval attempts" chip).

**Evals.** Every report with its pass rate, per-task bars, a trend across reports, every
attempt, and a comparison of any two ticked reports.

**Deep links.** `#run=<id>`, `#run=<id>&view=charts` (or `patch`), `#eval=<report>.json`.

**Answering a paused run.** When a run stops at the rejection cap and waits for you, the page
shows the last review and test output with **Stop run**, **Accept anyway** (a second click
confirms, and says if the tests failed) and a box for guidance. Your answer is used exactly
like a line typed in the terminal (the exact-word `stop` / `accept` rule is unchanged), and
whichever of the terminal or the page answers first wins. Evals never wait.

### What the dashboard can and cannot do

It is read-only with one exception, the owner reply:

- Listens on `127.0.0.1` only (no option to change that); the port cannot be shared with
  another program; every request needs the random per-launch token; unexpected `Host`
  headers are refused; no CORS headers are ever sent.
- A request has 10 seconds in all to arrive, from the connection to the last byte of its body, so a
  client that sends it a few bytes at a time is dropped, logged in or not. One
  with conflicting `Content-Length` headers gets up to 10 more seconds after its 400.
- The page makes no outside requests, loads no outside code, has a strict content-security
  policy (no inline script or style), and shows model output as plain text. Tests fail if the
  page code uses `innerHTML` and similar, references a remote address, or has more than the
  single write below.
- **The one write.** `POST /api/owner_reply` leaves a small file, `runs/<thread>/owner_reply.json`.
  It is accepted only when ALL of these hold: login cookie, exact `Origin`, the per-launch CSRF
  header, a JSON body of at most 4 KB, a run that is paused right now with that pause's random
  nonce, reply text of 1-2000 characters with no control characters, no reply already waiting,
  and at most one attempt per second. The run uses the reply once and deletes it. A reply for
  another pause is discarded.
- It cannot start or stop runs, run code, change `config.yaml`, or write anywhere else.
- It serves only files under `runs/`, with names checked against a strict pattern.

Runs write `runs/<thread>/trace.jsonl` (prompts and replies, key-shaped strings redacted).
Those files contain your project code, so they stay local and gitignored. Runs made before
tracing existed have no trace; they still appear under Evals. The page refreshes by polling
every second or two. Stop the dashboard with Ctrl+C.

## Research mode

`type: research` tasks answer from recent arXiv papers instead of writing code
(`tasks/ssm_moe.yaml`). `query` is passed to arXiv verbatim (quoted phrases,
`AND`/`OR`, `abs:`/`ti:` prefixes); `max_papers` is 1-30, newest first.

```yaml
type: research
task: What open problems do these papers identify for SSMs and MoEs?
query: '(abs:"state space model" OR abs:"mamba") AND abs:"mixture of experts"'
```

Flow: `lead` → `search` (fetch papers) → `worker` (answers only from them) →
`check` → `reviewer`. The `check` node is deterministic: every cited `[arXiv:ID]`
must be a fetched paper, quoted spans of 4+ words must appear verbatim in the
abstract of a paper cited in the same paragraph (`...` / `…` split a quote into
fragments), and every cited paper needs at least one verified quote. A model
"APPROVED" cannot override a failed check, same as for code.

What this does and does not prove: citations and quotes are real. Whether the
conclusion is right is still a judgment. Only abstracts are used. Small local
models often paraphrase instead of quoting and will hit the rejection cap; use a
stronger `worker` model in `config.yaml`. Research mode needs network access for
arXiv; it runs no model-written code, so the Docker sandbox is not involved.

## The `check` sandbox

By default (`sandbox: docker` in `config.yaml`) `check` runs model-written code in
a throwaway container: no network, read-only filesystem, 16 MB tmpfs, memory/CPU/pid
limits, all capabilities dropped, non-root user, script passed over stdin (nothing
mounted). On timeout the container is killed by name. If Docker is missing the
check fails closed with an install hint.

`sandbox: local` runs a plain `python -I` subprocess instead. That code runs as your
user with your files, environment and network, so the config refuses to load unless
you also set the environment variable `AGENT_LOOP_ALLOW_LOCAL=1`. Project tasks never
run locally. The offline test suite sets it internally and only ever runs fixed code.

The image is pinned by digest in `config.yaml`. To refresh it on purpose:
`docker pull python:3.12-slim`, then copy the digest from
`docker image inspect python:3.12-slim` into `sandbox_image`.
The sandbox is exercised against real Docker by `_smoke_test.py` whenever the
daemon is running (skipped otherwise, so a green run without Docker proves less).

## Safety

Model-written code is the threat. These layers apply on every run:

1. **Container.** No network or IPC, read-only root, a small `noexec` tmpfs, no
   swap, memory/CPU/process/file limits, all capabilities dropped,
   `no-new-privileges`, non-root user, no image pull at run time, nothing mounted
   except (project tasks) the workspace copy, read-only.
2. **Self-check.** Before the first model code of a process runs, a probe runs inside
   the real container and verifies root, capabilities, `no-new-privileges`, network,
   root-filesystem writes, visible host paths and cgroup limits. If anything is off
   the run stops and says the model code was not run.
3. **Pinned image.** `sandbox_image` is a digest, not a tag.
4. **No silent unisolated mode.** `sandbox: local` needs `AGENT_LOOP_ALLOW_LOCAL=1`.
5. **Your project is a copy.** Files that look like credentials (`.env`, `.env.*`,
   `.envrc`, `*.pem`, `*.key`, `id_rsa*`, `.npmrc`, `secrets.*`, ...) are not copied, written or put in
   `changes.patch`. The name alone decides, so a module such as `secrets.py` is left out
   too and the loop cannot edit it. A project containing a
   key-shaped string or private key block is refused. Worker file paths are validated
   (no `..`, absolute paths, drive letters, symlinks, `.git`), and the tests are
   read-only to the worker.
6. **Plain names.** Thread ids (`--thread`, `--continue`) become folders and mount
   paths, so they allow only letters, digits, `.`, `_` and `-`.
7. **Bounded.** A rejection cap, one escalation per cap, test timeouts, `--budget` tokens per eval
   attempt, and a time limit per eval attempt and per eval run.
8. **Project code cannot replace pytest.** The test image pins pytest, puts the project on
   `sys.path` after the standard library (`work.pth`), occupies the `sitecustomize` name, and
   runs `python -I -m pytest`, so a worker-written `pytest.py` or `sitecustomize.py` cannot load
   first and force a pass. Those names, `_pytest/` and `*.pth` are also protected. A test plants
   exactly those files in a real container, checks the verdict is still the real one, and checks
   the same files DO fool the old command, so the test can fail. The image tag includes the
   Dockerfile and its verifier, so editing either rebuilds the image instead of reusing a stale one.

Known limit of item 8: a hostile requirement can still shadow pytest from the interpreter's stdlib
directory, or run code in every test through a `.pth` file. The build check catches accidents only.

What this does not give you: a container shares a kernel with its host (Docker
Desktop's WSL2 VM, here), so an escape is unlikely but not impossible. The image
build step has network access (that is where `requirements:` are installed). Stronger
isolation is outside this repo: run everything in a dedicated WSL2 distro with the
Windows drives and interop turned off, ideally with rootless Docker. The code under
test runs in the same process as pytest and can patch it, so a pass is evidence only
for code you trust enough to run; the sandbox and protected tests limit this but do
not remove it.

## Layout

- `loop.py` — entry point.
- `config.yaml` — per-role models (`provider:model`), per-role `model_options`, caps, timeouts, sandbox.
- `agent_loop/` — the graph and its nodes (`state.py`, `nodes.py`, `graph.py`, `cli.py`), the checks
  (`checks.py`, `research.py`, `sandbox.py`, `workspace.py`), `config.py`, `tasks.py`, run records and
  traces (`runs.py`, `trace.py`, `mailbox.py`), evals (`evals.py`, `paired.py`, `fixtures.py`) and the dashboard
  (`dashboard.py` with `web/`).
- `tasks/`, `projects/` — example tasks and the demo project. `evals/` — frozen eval fixtures.
  `experiments/` — config patches for evals. `sandbox/Dockerfile` — the project test image, and
  `sandbox/verify_pytest.py` — snapshots pytest's files after its install and checks them at the
  end of the build.
- `_smoke_test.py`, `jstests/` — Python and page-logic tests. `testdata/reports/` — small fixed eval
  reports the paired-interval tests read.
