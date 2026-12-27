# collect/: rollouts, trajectory store and filtering

The data-collection side of tuk-cua: run agents on generated tasks in OSWorld-style Ubuntu VMs, keep only
checker-verified episodes, and turn them into one-step SFT samples in the Holo function-calling format.

This is the infrastructure we actually ran, lightly cleaned. It assumes a "server" that holds the run queue and
GPUs, plus one or more VM hosts reached over ssh. Host names, addresses and paths in it are placeholders
(`user@server.example`, `/path/to/cua22`, `~/.cua22/hosts.conf`): adapt them to your machines.

| path | what |
|---|---|
| `make_queue.sh`, `add_batches.py`, `rebatch.py`, `prioritize.py` | one run = one task list x one agent preset, split into batches |
| `worker_*.sh`, `lib/worker.sh`, `lib/worker_rolling.sh`, `lib/common.sh`, `lib/orch.py` | workers that claim batches (atomic `mkdir`), start VMs and run the agent |
| `ctl.sh`, `drain.sh`, `status.sh`, `finalize.sh`, `tunnel.sh`, `box_check.sh` | scaling, draining, status, ssh tunnels to the model endpoint |
| `runners/run_cua22_agent.sh` | maps a preset (`holo4-27b` teacher, `holo-3.1-4b` student, ...) to `run_multienv_holo.py` arguments |
| `cua22_traj/` | trajectory store (`store.py`, `loader.py`), rejection-sampling filter (`filt.py`, loop detection in `holo.py`), SFT converters (`sft.py`), render checks; see `docs/TRAJ.md` |
| `rollout/` | a small HTTP rollout service on top of the queue (`docs/ROLLOUT_SERVICE.md`) |
| `handoff_queue.py`, `handoff_report.py`, `lib/handoff/`, `cua22_traj/handoff.py` | mixed-policy rollouts (student acts for k steps, teacher takes over). Used for the second SFT round in the paper ("teacher takeovers of the student's own failed episodes"), which did **not** beat tuk-cua-4B |
| `tests/` | tests with fake runners / docker / ssh (no VMs needed): `bash tests/run_all.sh`. The `tests/traj/` tests need fixtures generated first with `tests/traj/make_fixtures.py` (needs an OSWorld checkout) |

## How the M1 data was collected (paper, Section 3)

1. Generate tasks with `tasks/` (108 code-defined families with programmatic checkers, a multi-app composer, and
   infeasible tasks with feasible twins).
2. **Student first:** queue every task twice for the student (`holo-3.1-4b` preset, served by vLLM).
3. **Teacher where it matters:** queue the teacher (`holo4-27b`) on the tasks the student failed, plus a 15% sample
   of solved tasks for calibration.
4. Ingest the result dirs into a `cua22_traj` store; keep checker-verified episodes only (`filter_store`).
5. Build the mix with `train/scripts/sft_v1_mix.py` (pools -> student-agreement prefilter with
   `train/scripts/sft_v1_prefilter.py` -> `build`), then `sft_v1_format_check.py` and `sft_v1_pack.py`.

Every rollout uses the same Holo agent loop as the evaluation (`eval/osworld/holo/`), so training samples are
token-identical to what the model sees at inference.
