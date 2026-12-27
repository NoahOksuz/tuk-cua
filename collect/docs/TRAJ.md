# cua22_traj: trajectory store, rejection filter, SFT converters

Package `cua22_traj/` (stdlib only; PIL only for `--materialize-images`, jinja2 only for `check-template`).
Run from the orchestrate dir: `python -m cua22_traj {ingest,filter,sft-holo,sft-qwen35,check-template,stats}`.
Tests: `python -m unittest discover -s tests/traj -t .` (97 tests, ~5 s, no GPU/VM/network).

## 1. Input: the runner's result dir

`<results_root>/pyautogui/screenshot/<model>/<domain>/<task_id>/` written by `run_multienv_holo.py`:
`agent_steps.jsonl` (one line per step: full request with `image_ref` chunks, raw response, parsed output,
`executed` tool calls), `agent_request_static.json` (system prompt, tools, sampling, config), `step_*.png`,
`zoom_*.png`, `result.txt` (written last: its absence = in flight / killed), `summary.json`, `traj.jsonl`.
A queue run dir adds `queue/bNN.json`, `claims/bNN/owner`, `done/bNN`, and sample dirs `results/sN/...`.
`ingest` accepts a run dir, a results root, or one task dir. Dirs with only `traj.jsonl` (EvoCUA) are skipped
and counted (`skipped_legacy`); `--include-legacy` stores outcome-only records (`agent="legacy"`, no steps,
`format_verified=false`, not usable for SFT).

## 2. Store layout

```
<store>/manifest.json         schema "cua22.traj.store/1", counters
<store>/index.json            {traj_id: {hash, task_id, domain, agent, success, result, n_steps, ...}}
<store>/trajectories.jsonl    one compact record per line (no static request info, no quadratic history)
<store>/statics/<id>.json     deduped system prompt/tools/sampling/config (id = sha256[:16], `base_url` dropped)
<store>/images/<ab>/<sha>.png only with --copy-images [copy|hardlink|symlink]; raw-file sha256, paths then relative
```
Ingest is idempotent/incremental: `content_hash` = sha256 over agent_steps/static/result/summary/traj plus the
ingest metadata (source, split, run, machine, batch, sample, teacher, threshold). Unchanged dirs are skipped,
changed ones replace their line (never duplicate), in-flight dirs are skipped (`--include-incomplete` keeps them
with `complete=false`). A broken dir is reported in `errors` and never stops the run. Reading:
`Store(path).iter_records()` re-attaches `static` and makes image paths absolute.

## 3. Trajectory record (`cua22.traj/1`)

| field | type | notes |
|---|---|---|
| schema | str | `cua22.traj/1` |
| traj_id | str | `<run or local>/<model_dir>/<domain>/<task_id>[/s<k>]`, unique key |
| task_id, domain | str | from the path |
| instruction | str | summary.json, else first logged request |
| agent | str | `holo` \| `qwen35` \| `legacy` |
| teacher_model | str | `--teacher-model` or the served model name in the static file |
| model_dir | str | result sub-dir (the preset) |
| source, split | str\|null | `--source`, `--split`, `--split-map` ({task_id or domain/task_id: split}) |
| run, machine, batch, batch_vms | str\|null, int\|null | from queue/claims/done (machine = first word of `claims/bNN/owner` before `-`, e.g. server, laptop) |
| sample_idx | int | `results/sN` -> N, else 0 |
| task_dir | str | absolute origin dir |
| complete | bool | result.txt present |
| outcome | obj | result (float\|null), result_status (ok\|incomplete\|bad_result), success (result >= success_threshold), success_threshold, terminal (DONE\|FAIL\|null, as executed), terminal_by_model (null when the harness forced it), final_step_override, hit_step_limit, n_steps (model steps), n_actions, max_steps, infeasible_task |
| tokens | obj | prompt/completion/cached_tokens, model_calls (summed over every attempt) |
| quality | obj | n_parse_error_steps (no tool call / length cut / invalid JSON args / fallback parser), n_no_tool_call_steps, n_length_steps, n_invalid_json_steps, n_fallback_parser_steps, n_tool_error_steps (error or skipped call), n_retry_steps, max_repeat_run (same tool+args in a row), max_cycle_run (period 2/3 cycle), max_same_obs_action_run (same screenshot sha + same action), loop_detected (repeat>=4 or cycle>=6 or stuck>=3; raw runs kept so the filter can re-threshold), budget_alert_steps |
| format_verified | bool | rebuild of every step's request == logged request (see 4) |
| format_mismatch_steps, format_detail | list[int], str\|null | where it differs |
| images | obj | n_refs, n_missing |
| log | obj | corrupt_lines, truncated_tail (killed mid-write), traj_error |
| static_id | str | key into `statics/` |
| content_hash, ingested_at | str, float | |
| steps | list | compact turns, below |

Holo step: `step, time, screen_size, is_last_step, budget_alert (bool: the <system_alert> user message was sent),
images_evicted, n_attempts, obs {type,file,sha256,mime,path} (the observation image), content (null kept),
tool_calls [OpenAI shape, arguments = JSON string], reasoning (teacher; never part of history), finish_reason,
usage {prompt,completion,cached tokens}, latency_s, parse_notes, calls [{tool_call_id,name,status
(ok|error|skipped|terminal|not_run_after_answer), raw_arguments, tool_result (str, or [text, image_ref] for
zoom), terminal, pyautogui, zoom_box}], actions, terminal, final_step_override`.
Qwen step: `step, time, is_last_step, n_attempts, obs (processed-image ref with transform), content,
reasoning, returned_to_agent (history text), finish_reason, usage, low_level_instruction, actions, terminal,
final_step_override`.

## 4. Why requests are not stored, and the verification

`rebuild_holo_requests` / `rebuild_qwen_requests` rebuild each step's request exactly as `HoloAgent.predict` /
`QwenAgent.predict` build it (system prompt, user instruction, `<observation>\n`+image+`\n</observation>`, the
`<system_alert>` message, `trim_to_last_n_images(max_images)` counting tool-message images, assistant message
with parsed content/tool_calls only (content None kept when tool calls exist, "" when neither), tool messages in
dispatch order incl. empty GUI results, update_plan text, zoom [text,image], error texts; Qwen: folded
screenshots, `<tool_response>` wrappers, empty think prefix). At ingest each rebuilt request is compared with
`attempts[-1].request_messages`; `format_verified=false` means the converter drifted from the runner and
the record is excluded from SFT by default. `tests/traj/make_fixtures.py` regenerates fixtures with the real
agent code to catch such drift.

## 5. Rejection-sampling filter

`python -m cua22_traj filter --store S --out ids.txt|ids.json|DIR` (`DIR` = new store). Defaults = clean
successes: success only, format verified, 0 parse-error steps, no loops, no final-step override. Flags:
`--no-success-only --success-threshold T --min-steps N --max-steps N --max-parse-errors N (-1 any)
--max-tool-errors N --strict (both 0) --keep-loops --loop-repeat/--loop-cycle/--loop-stuck
--keep-final-override --allow-unverified --require-answer --infeasible {keep,drop,only}
--domains/--exclude-domains/--sources/--splits/--agents/--teacher-models a,b --dedupe-per-task K
(best K per task: fewest steps, then tokens) --max-per-domain N (round-robin over tasks) --seed`.
The drop reasons are counted and printed. API: `select_records(records, **opts)`, `filter_store(store, out, **opts)`.

## 6. SFT samples

`sft-holo` / `sft-qwen35` apply the filter flags by default (`--no-filter` to convert everything, `--ids FILE`
to use a filter output). One JSON line per trainable step:

```
{ "sample_id": "<traj_id>#<step>",
  "messages": [system, user(instruction), ...history..., TARGET assistant],   # target is always last
  "tools": [...18 Holo tool schemas...] | null (Qwen: computer_use schema is inside the system text),
  "chat_template_kwargs": {"enable_thinking": true},                          # from the run's sampling
  "meta": {traj_id, task_id, domain, step, n_steps, n_images_in_prompt, teacher_model, agent, source, split,
           reward, success, target_kind (gui|answer|zoom|plan; qwen gui|answer), tool_names, has_reasoning,
           run, sample_idx, is_terminal, [action]},
  "weight": 1.0 }
```
History = exactly the logged request (system, `<observation>` messages with at most 3 images, older ones the text
chunk `[screenshot evicted]`, assistant `{content, tool_calls}` without reasoning, `tool` messages). Target =
`{"role":"assistant","content":..., "tool_calls":[...]}` identical to the message that enters the next request;
`--keep-reasoning` adds the teacher reasoning to the target only: `reasoning_content` (`--reasoning-format
field`, default) or a `<think>\n..\n</think>\n\n` content prefix (`think_tags`). A history message that contains
reasoning is refused (counted `step_dropped_reasoning_in_history`). Not targets by default: steps with no tool
call, finish_reason length, errored/skipped tool calls, fallback-parsed calls, the step-limit step
(`--allow-tool-error-targets`, `--allow-override-targets`).
Options: `--image-format {image_url,image,ref}` `--image-url-mode {path,file,data}` `--arguments-format
{json_string,dict}` `--steps {all,last_k,stride}` `--last-k --stride --max-samples-per-traj (terminal step kept
unless --no-keep-terminal) --target-kinds --terminal-only --weight-answer --per-traj-normalize --seed`;
Qwen: `--materialize-images DIR` (smart_resize factor 32 PNGs, sha-checked against what the model saw),
`--keep-history-think`, `--no-empty-think-prefix`. Python: `iter_sft_holo(records, **opts)` with `weight_fn(rec, step, kind)`.

### Example (Holo, `--keep-reasoning`, last step of a zoom task, truncated)

```json
{"sample_id": "traj_run_holo/holo4-27b/chrome/t-zoom-0003#5",
 "messages": [
  {"role": "system", "content": "You are Holo, a computer-use agent designed by H Company.\n\n# Workflow\n\n...[13431 chars]"},
  {"role": "user", "content": "Read the small print and click it."},
  {"role": "user", "content": [{"type": "text", "text": "<observation>\n"}, {"type": "text", "text": "[screenshot evicted]"}, {"type": "text", "text": "\n</observation>"}]},
  {"role": "assistant", "content": "Doing the next thing.", "tool_calls": [{"id": "chatcmpl-tool-..", "type": "function", "function": {"name": "zoom_desktop", "arguments": "{\"x\": 300, \"y\": 300, \"zoom_factor\": 3}"}}]},
  {"role": "tool", "tool_call_id": "chatcmpl-tool-..", "content": [{"type": "text", "text": "Zoomed x3 on the region around (300, 300) ..."}, {"type": "text", "text": "[screenshot evicted]"}]},
  "... 2 more observation/assistant/tool rounds ...",
  {"role": "user", "content": [{"type": "text", "text": "<observation>\n"}, {"type": "image_url", "image_url": {"url": "/abs/path/step_4_....png"}}, {"type": "text", "text": "\n</observation>"}]},
  {"role": "assistant", "content": "Doing the next thing.", "reasoning_content": "<teacher reasoning, target only>",
   "tool_calls": [{"id": "chatcmpl-tool-..", "type": "function", "function": {"name": "answer", "arguments": "{\"content\": \"Done.\"}"}}]}],
 "tools": ["<18 tool schemas>"], "chat_template_kwargs": {"enable_thinking": true},
 "meta": {"task_id": "t-zoom-0003", "domain": "chrome", "step": 5, "n_steps": 5, "n_images_in_prompt": 3,
          "teacher_model": "holo4-27b", "source": "osworld-test", "split": "train", "reward": 1.0,
          "target_kind": "answer", "tool_names": ["answer"], "has_reasoning": true, "is_terminal": true},
 "weight": 1.0}
```

## 7. Chat-template facts (checked by `check-template` against the real `chat_template.jinja` files)

* Holo4-27B and Holo-3.1/Qwen3.5 templates iterate `tool_call.arguments|items`: they need **dict** arguments
  (vLLM parses the JSON string before templating). Use `--arguments-format dict` for training; samples whose
  history/target has non-JSON arguments are then dropped (`step_dropped_bad_arguments`).
* Holo4 template: every assistant turn is rendered `<think>\n{reasoning_content}\n</think>\n\n...` (preserve_thinking
  default true), so history turns become empty think blocks, and the generation prompt (enable_thinking true) ends
  with `<think>\n`; reasoning must come as `reasoning_content` (`field`). `think_tags` would double-wrap there
  (flagged by the check). Holo-3.1/Qwen3.5 template: history turns before the last user turn get no think block,
  only the last assistant turn does, and it splits `<think>` out of content, so both formats render the same.
* `reasoning_effort` is not set by the runner, so the Holo4 template injects its default `xhigh` instruction into
  the system turn: render with the sample's `chat_template_kwargs`.
* Tool messages are merged into one `user` turn of `<tool_response>` blocks; images render as `<|vision_start|>
  <|image_pad|><|vision_end|>` (count = `meta.n_images_in_prompt`).

## 8. Python API

`load_task_dir(task_dir, *, meta=None, success_threshold=1.0)`, `reward_from_task_dir(task_dir) -> (reward|None,
status)`, `ingest(path, store_dir, *, source, split, split_map, teacher_model, copy_images, include_incomplete,
include_legacy, ...) -> stats`, `filter_store`, `select_records`, `iter_sft_holo`, `iter_sft_qwen35`, `Store`.
