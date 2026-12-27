# Rollout service (design + skeleton)

Goal: an online-RL learner calls `submit(tasks, K, policy)` and gets back trajectories with rewards, produced on the whole
VM pool (server up to 4 VMs + laptop up to 5), without caring which machine ran what. **Status: skeleton that works end to
end on the fake runner (tests/test_rollout.py); not yet run against real VMs. Nothing in it needs the GPU.**

```
learner / script ──► RolloutService (python, or HTTP :8765 on the server) ──► queue run "rollout" (files on the server)
                          ▲  status/results read result.txt etc.                │  batches p<prio>_<job>_<NNN>.json (+ .opts.json)
                          │                                                     ▼
          results/<job>/s<k>/pyautogui/screenshot/<model>/<domain>/<task>/   worker_server.sh --daemon   worker_laptop.sh --daemon
          (agent_steps.jsonl, step_*.png, result.txt ...  = what cua22_traj reads)        │ run_cua22_agent.sh ► run_multienv_holo.py
                                                                                          ▼
                                                                   vLLM on the 5090 (one endpoint, both machines)
```

The service has **no state of its own**: a job is `jobs/<job>/spec.json` plus queue batches plus result dirs; restart it and
nothing is lost. It never starts VMs: the ordinary queue workers do (run them once in `--daemon` mode, see 5).

## 1. Python interface

```python
from rollout import RolloutService
svc = RolloutService("rollout", preset="holo-3.1-4b")          # run dir ~/cua22/runs/rollout, bound to one preset (agent family)
job = svc.submit(
    tasks=["chrome/bb5e4c0d-...", {"domain": "os", "id": "94d95f96-..."}],   # 'domain/id' | {domain,id} | bare id + task_index
    samples=8,                                                    # K independent rollouts per task (results/<job>/s0..s7)
    policy={"model": "student-v12", "temperature": 1.0, "top_p": 0.95, "max_steps": 30, "enable_thinking": True},
    priority=5,                                                   # 0 first .. 9 last; FIFO within a priority
    task_config_dir="/path/generated_tasks",                      # --test_config_base_dir for tasks not in OSWorld (task generator)
    tag="iter-12")                                                # free text
for r in svc.iter_finished(job, include="trajectory"):            # yields each rollout as soon as its result.txt exists
    ...                                                           # r["reward"], r["trajectory"] (cua22.traj/1 record), r["task_dir"]
svc.wait(job, timeout=3600); svc.status(job, detail=True); svc.results(job, since=cursor, include="reward")
svc.cancel(job)                                                   # withdraw unclaimed batches (running ones finish)
svc.pool(); svc.scale("laptop", 3, drain=True); svc.pause(drain=True); svc.resume()
```

`policy.model` is the served model name (vLLM `--served-model-name`, or a LoRA adapter name) and also the result-dir key;
allowed extra fields: `temperature top_p top_k max_tokens enable_thinking reasoning_effort max_steps base_url
final_step_policy max_images presence_penalty`. They become runner flags in the batch's `.opts.json` (`extra_args`), so every
rollout records which policy produced it (`agent_request_static.json` has the sampling and config).

Rollout profile (2026-12-04): each job runs under a profile from `configs/rollout_profiles.json` (default `train`: settle
20 s after reset, 10 s before evaluate, 5 s after each action, per-task step cap `min(50, 3*est_steps+10)` with tasks batched
per cap). Profile flags come before the policy flags, so a policy field overrides them; an explicit `max_steps` disables the
cap. `profile="none"` sends no profile flags. See README "Rollout profiles".

### Rollout record (what `results()` yields)

```json
{"rollout_id": "j1764636000123/chrome/bb5e4c0d-.../s3", "job": "j1764636000123", "domain": "chrome", "task_id": "bb5e...",
 "sample": 3, "state": "done", "reward": 1.0, "reward_status": "ok", "success": true, "steps": 17, "terminal": "DONE",
 "infeasible": false, "batch": "p5_j1764636000123_012", "task_dir": "/path/to/cua22/runs/rollout/results/j.../s3/pyautogui/...",
 "finished_at": 1764639000.2, "trajectory": { ...cua22.traj/1 compact record, only with include="trajectory"... }}
```

* `state`: `queued` (batch unclaimed) · `running` (batch claimed, task not finished yet) · `done` (result.txt parsed) ·
  `failed` (batch ended without result.txt after `max_retries` re-queues, or unparsable result.txt: `reward` null) · `cancelled`.
* `reward` = OSWorld evaluator score in [0, 1] from `result.txt` (the runner writes FAIL as 0, and an infeasible task answered
  `[TASK=INFEASIBLE]` as 1 via the evaluator). The service adds no shaping.
* `include`: `path` (task_dir only) · `reward` (+ steps/terminal from summary.json) · `trajectory` (`cua22_traj.load_task_dir`:
  steps, quality stats, `format_verified`; use `cua22_traj` converters on it, see TRAJ.md).
* Order of `results()`: completion time; `since` = the `next` cursor returned by the previous call (cursor = number of
  finished rollouts already seen). A job is `done` when no rollout is queued or running.

## 2. HTTP interface (stdlib server, `python -m rollout --run rollout --preset holo-3.1-4b serve --port 8765`, localhost only)

| route | body / query | returns |
|---|---|---|
| `POST /v1/rollouts` | `{tasks, samples, policy, priority, batch_size, tag, task_config_dir, extra_args, profile}` | 202 `{job, total}` |
| `GET /v1/rollouts` | | `{jobs: [status...]}` |
| `GET /v1/rollouts/<job>` | `?detail=1` per-rollout rows, `?wait=SECS` long-poll until done | status: `{job,state,total,counts,mean_reward,model,samples,priority,batches,retries}` |
| `GET /v1/rollouts/<job>/results` | `?since=N&include=reward\|trajectory\|path&wait=SECS` | `{items:[rollout...], next}` |
| `DELETE /v1/rollouts/<job>` | | `{withdrawn_batches}` |
| `GET /v1/pool` | | machines (phase, vms, batch, desired), `total_vms`, `queued_batches`, `running_batches` |
| `POST /v1/pool/scale` | `{machine, vms: N\|"auto"\|0\|"exit", drain: bool}` | pool |
| `POST /v1/pool/pause` / `resume` | `{drain: bool}` / `{vms: {server, laptop}}` | pool |

`RolloutClient` (rollout/client.py) wraps these. Errors: `{"error": "..."}` with 400 (bad request / unknown policy field) / 404 / 500.

## 3. How a job maps onto the queue

* One run (default `rollout`) is long-lived; all jobs share it. Batch name `p<prio>_<job>_<NNN>`; workers claim in name order,
  so higher priority first, then oldest job. `job` ids are `j<epoch_ms>` (monotonic).
* A batch holds tasks of **one** sample index (one result dir per batch), at most `batch_size` of them. Order is
  task-chunk-major, sample-minor, so the K samples of a task finish about together (a GRPO group completes early).
  `batch_size` defaults to `ceil(N*K / current pool VMs)` capped at 8: small batches keep VMs busy and latency low; the cost is
  one runner start (python imports, ~10-20 s) per batch. OSWorld's docker provider recreates the container for every task
  anyway, so there is no per-batch VM boot penalty beyond that.
* Retries: a rollout whose batch is `done` but has no result.txt (runner exception, VM start failure) is re-queued as batch
  `..._r<NNN>`, up to `max_retries` (default 1) per rollout, then reported `failed`. Drained / crashed batches are re-claimed
  by the workers themselves (finished tasks are never re-run).
* Cancel: unclaimed batch files are removed; a worker that claimed just before notices the missing file, releases and moves on.

## 4. Pool control around policy updates

There is one vLLM endpoint on the 5090; a weight swap while rollouts run mixes policies. Pattern:

```python
svc.pause(drain=True)       # park both workers; running batches are released NOW (finished tasks kept), VMs removed
... load new weights / switch the LoRA name on vLLM ...
svc.submit(..., policy={"model": "student-v13"})   # or keep the same name if weights are swapped in place
svc.resume()                # server back to auto (memwatch rule), laptop back to its previous count
```

Staleness is explicit: every rollout carries the model name it was sampled with (result-dir key, `agent_request_static.json`,
`trajectory.teacher_model`), so an async learner can filter by policy version. With in-place weight swaps use `drain=True`;
with versioned adapter names no pause is needed.

## 5. Running it

```bash
# once, server:    bash ~/cua22/build/orchestrate/worker_server.sh rollout holo-3.1-4b 3 --daemon     (tmux window)
# once, laptop:    bash .../vmhost/orchestrate/worker_laptop.sh rollout holo-3.1-4b 5 --daemon
# service, server: cd ~/cua22/build/orchestrate && python3 -m rollout --run rollout --preset holo-3.1-4b serve
```

The preset binds the run to one agent family (`run_cua22_agent.sh` presets: `holo4-27b holo-3.1-4b holo-3.1-0.8b qwen3.5-4b
qwen3.5-0.8b`); `policy.model` only changes the served model name. The workers' readiness gate checks that vLLM serves the *run's
preset name*; when rollouts use other adapter names start the workers with `--no-vllm-check` (open question 3).

## 6. Not done / open design questions (for the RL stack)

1. **Log-probs and token ids.** The runner logs raw responses but not per-token logprobs; the learner would re-tokenise the
   trajectory (`cua22_traj` SFT converter gives the exact chat format) and recompute logprobs, which is fine for GRPO-style
   updates but not exactly the sampled tokens. Exact on-policy needs `logprobs`/`return_token_ids` in the request (a runner change).
2. **Task-level scheduling.** Batches mean the last VMs idle while the slowest task of a batch finishes (~half a task time per
   VM per batch). A long-lived runner process that pulls tasks from a directory would remove that tail and the per-batch start cost;
   it needs a change inside `run_multienv_holo.py` (out of scope here).
3. **Model-name gate.** The vLLM readiness check compares against the preset; per-job adapter names need `--no-vllm-check` or a
   per-batch model check (small change in `lib/worker.sh`, `opts.model` is already carried).
4. **Reward semantics.** Raw OSWorld score only. Partial credit, step penalties, infeasible-task handling and format-error shaping are
   the learner's choice; the record carries `steps`, `terminal`, `infeasible` and the quality stats for that.
5. **Throughput budget.** ~9 VMs, 20-30 steps/task at roughly 10-40 s/step (27B teacher; the 4B student is faster) is on the order of
   20-60 rollouts/hour/VM-pool before the single GPU saturates; the service does not model GPU contention (rollouts and training
   cannot share the 5090 at the same time).
6. **Auth / multi-tenant.** Localhost only, no auth; one learner per run. Several concurrent jobs share the pool FIFO by priority.
7. **Generated tasks.** `task_config_dir` points the runner at another `evaluation_examples`-style tree (`examples/<domain>/<id>.json`);
   the task generator must write that layout. Task setup/evaluator functions must exist in the OSWorld clone the runner uses.
