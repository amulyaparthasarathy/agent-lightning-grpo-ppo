<a name="workshop-8--collect-evidence-and-verify-independent-reload"></a>

# Read your results

**[Run on Modal](../READER_TRAINING.md)** · Unit 7 of 8 · Next: [Recover, stop and clean up](09-recover-and-retain.md)

At the repository root use the same local Bash client, profile and `train_plan`. You need a fresh output directory and the completed or partial allocation you inspected in Unit 6. If needed, [restore the session](09-recover-and-retain.md#restore-the-local-session). Collection reads provider storage and writes a bounded local copy. It submits no training stage. By the end you should be able to point to your actual optimizer calls, a real agent/tool interaction and the checkpoint identity used by a separate evaluation worker.

## 1. Bring the evidence home

```bash
reader collect --plan "$train_plan" --out "$reader_dir/training-evidence"
```

Inspect `training-evidence/collection.json` under your session directory. For operational completion require exit 0, `evidence_complete: true`, `operational_completion: completed` and empty `collection_errors`. Exit 2 with JSON means the evidence is incomplete. Inspect the index, named stage, errors and any partial files. If the CLI returns only an error (for example a size ceiling or existing directory), retain the directory and diagnose that error. Use a fresh destination for any later collection.

A **checkpoint** stores the trained state for a particular update. A **checkpoint inventory** lists role files, their sizes and hashes. Collection copies selected JSON, JSONL, log and text evidence within `bounds.collection_gib` (2 GiB in the example). It leaves checkpoint tensors on the Volume. [Collection implementation](../../scripts/reader_training.py)

## 2. Match the training and reload records

In `training-evidence/grpo-matched-v2/`, open `training/completion.json` beside `checkpoint-eval/completion.json`. Repeat for `ppo-mc-matched-v2`. IDs and digests vary by allocation.

| Compare | What should agree or differ |
|---|---|
| `plan_sha256` and `checkpoint_sha256` | Same plan and checkpoint digest for training and reload **within** one algorithm. In `training/checkpoints/global_step_2/matched_identity.json`, find the actor file inventory and, for PPO-MC, the critic inventory. |
| `worker.call_id` and `worker.container_id` | Both identities differ between training and evaluation. The reload's `training_worker` identifies the worker that saved the checkpoint. |
| Actual updates and evaluation | In each stage’s `audit/events-*.jsonl`, count `optimizer_step` by role. Training has two actor calls and either zero or two critic calls. Reload has none, one `weight_refresh` at step 2 and 64 scored cases in its completion’s `evaluation`. |

If any identity or count disagrees, keep the records and report reload as unverified. A matching folder name is insufficient. Passing these checks qualifies a fresh worker for inference with saved weights. Resuming training from optimizer state needs a separate test. [How training and reload are joined](../../experiment/reader_evidence.py)

### Read the optimizer and refresh events

After collecting all six completed stages, print a small summary from the local files. This reads the audit events and completion records; it starts no worker. A missing file means that stage's evidence has not been collected or did not complete, so return to its receipt rather than substituting an empty result.

```bash
.venv/bin/python - "$reader_dir/training-evidence" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
for algorithm in ("grpo-matched-v2", "ppo-mc-matched-v2"):
    for stage in ("baseline", "training", "checkpoint-eval"):
        run = root / algorithm / stage
        completion = json.loads((run / "completion.json").read_text())
        audit_files = sorted((run / "audit").glob("events-*.jsonl"))
        if not audit_files:
            raise SystemExit(f"No collected audit files for {algorithm}/{stage}. Inspect its receipt.")
        events = [json.loads(line) for path in audit_files
                  for line in path.read_text().splitlines()]
        steps = Counter(e["role"] for e in events if e["event"] == "optimizer_step")
        gradients = [{k: e[k] for k in ("role", "preclip_finite", "optimizer_called")}
                     for e in events if e["event"] == "gradient_step"]
        print(json.dumps({
            "algorithm": algorithm, "stage": stage,
            "optimizer_calls": {role: steps[role] for role in ("actor", "critic")},
            "weight_refresh_steps": sorted(e["step"] for e in events if e["event"] == "weight_refresh"),
            "gradient_checks": gradients,
            "learning_diagnostics": completion.get("learning_diagnostics"),
            "evaluation": completion.get("evaluation"),
        }, indent=2))
PY
```

For both algorithms, expect no optimizer calls in baseline or reload, refresh `[0]` in baseline, `[0, 1, 2]` in training and `[2]` in reload. Training has two actor calls; PPO-MC also has two critic calls. Each training gradient record should have `preclip_finite: true` and `optimizer_called: true`. `learning_diagnostics.losses_by_update` identifies the finite loss values for each trained role and update. Evaluation records should show 64 selected, completed and reward-confirmed attempts. The absent training diagnostics in evaluation stages are expected. [Completion checks](../../experiment/reader_evidence.py)

Finite zero losses or gradients can be valid. For GRPO, inspect `learning_diagnostics.collections` and `informative_reward_groups`: when all four attempts in a group receive the same reward, the group's task-relative advantage is zero. Report that observation even if optimizer calls and checkpoint reload passed. The inspector above summarizes evidence; the collection validator and the identity comparisons remain the completion checks.

## 3. Decide what the result establishes

| Where to look | What you can inspect |
|---|---|
| Your printed local session directory | `profile.json`, the two plans, and submission receipts with plan hashes and call IDs. The practice plan is separate. |
| Local `training-evidence/collection.json` and its per-algorithm stage directories | The supervisor index, operation results and downloaded stage evidence. Check `collection_errors` for partial downloads. |
| W&B project in Forge | Hosted metrics. Find each stage by the ID or run name in the training plan’s `jobs[].stages[].wandb`. Collection checks local evidence of logging and explicitly leaves hosted history independently unverified. |
| Your Modal Volume | Prepared weights and data at `paths.model` and `paths.data`. Each stage writes to its plan’s `jobs[].stages[].output`. The native tensors are under the training stage’s `checkpoints/global_step_2/`, including the actor and, for PPO-MC, the critic. |

After a funded stage has run and `collect` has copied its files, open `training-evidence/<algorithm>/<stage>/`. A partial stage may only have its earliest records.

| Compare these layers | Files and what they establish |
|---|---|
| Bound inputs → stage settings | `request.json` identifies the plan, job and stage. `run_plan.json` records the launcher’s trainer overrides and selected data files. `resolved_config.json` records the composed trainer configuration just before training or evaluation. |
| Trainer settings → served requests | Gateway and controller options come from the shared launcher. Read `logs/gateway.log` and `logs/controller.log` for service activity. Inspect `traces/trajectory-*.jsonl` for the harness client’s generation defaults, actual model calls, tool observations and rewards. The composed trainer file covers only the trainer portion of the run. |
| Collections → actual updates and reload | In `audit/events-*.jsonl`, `collection_manifest` reconciles episodes to fragments, `matched_advantages` records row and rollout counts, and `optimizer_step`, `weight_refresh` and `native_checkpoint_saved` record what ran. Compare `metrics.jsonl`, `completion.json` and `receipt.json` with the fresh evaluation worker’s checkpoint digest and update counts. |

Read `algorithms.<algorithm>.harness_integration_qualified` and its per-stage `model_tool_integration` in `collection.json`. Each stage needs a tool call, its observation in a subsequent model request and a delivered terminal reward. Zero is a valid reward. Read `informative_grpo_reward_groups` for variation among siblings. In the [measured short calculator run](../READER_QUALIFICATION_2026-11-19.md#live-gpu-outcomes) GRPO had zero informative groups in sixteen despite completing its updates.

### Follow one of your actual agent interactions

The integration report names the spans that form a verified chain. A **span** is one recorded operation, such as a model call or a tool call. The command below opens the first chain reported for your GRPO baseline, checks the downloaded trace's hash and prints its four linked records. It selects a chain for inspection, not an answer with a favorable reward. [Trace and chain schema](../../experiment/reader_integration.py)

```bash
.venv/bin/python - "$reader_dir/training-evidence/grpo-matched-v2/baseline" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
completion = json.loads((run / "completion.json").read_text())
coverage = completion["model_tool_integration"]["coverage"]
entry = next((item for item in coverage if item["chains"]), None)
if entry is None:
    raise SystemExit("No qualified chain in this stage. Inspect its integration gaps and traces.")
trace = run / "traces" / entry["file"]
raw = trace.read_bytes()
if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
    raise SystemExit("Downloaded trace differs from its recorded hash.")
records = [json.loads(line) for line in raw.splitlines()]
spans = {record["span_id"]: record for record in records if record.get("span_id")}
chain = entry["chains"][0]
print("trace:", trace, "case:", chain["case_id"], "tool call:", chain["tool_call_id"])
for label, key in (("Model action", "model_span"), ("Tool result", "tool_span"),
                   ("Model continuation", "continuation_span"), ("Scored episode", "episode_span")):
    record = spans[chain[key]]
    print("\n" + label)
    print(json.dumps({k: record[k] for k in
                     ("kind", "execution_status", "inputs", "outputs")}, indent=2))
PY
```

Inspect the following connections in the printed records:

| Record | Find this | What the connection means |
|---|---|---|
| Model action | A `calculate` call in `outputs.content`, with its `id` and JSON `arguments` | The model chose an operation and its inputs. The asset-status task uses `lookup_asset`. |
| Tool result | The same ID in `inputs.tool_call_id`, matching arguments and `outputs.result` | The harness executed that request and received the observation. |
| Model continuation | A `FunctionExecutionResultMessage` in `inputs.messages`, with that `call_id` and observation content | The next model request included the actual tool result. |
| Scored episode | The final `outputs.raw_answer`, `outputs.reward` and `outputs.reward_posted` | The answer was scored and its reward was delivered. A delivered zero still demonstrates this connection. |

Use timestamps and span identities when reading the full JSONL file: records are written when operations finish, so the enclosing episode can appear near the end. A tool can return successfully while the final answer is wrong. An answer can also be correct without a tool call. The all-stage integration fields establish coverage separately from correctness, while this one trace helps you understand the mechanism. Repeat the inspection with a `training` or `checkpoint-eval` directory to examine those stages.

**Finish the inspection** by recording which stages completed, whether independent reload and integration qualified, and which paired baseline/reload answers improved or regressed. A working pipeline alone leaves useful learning and performance on fresh cases open. For incomplete stages, record exactly which evidence is missing. [Interpret a measured result](../learning/07-read-the-experiment-results.md) · [Full evidence and build qualifications](evidence-reference.md)

Your completion note should distinguish three conclusions: **operational completion**, **observed agent/tool integration**, and **learning or behavior**. For example, a run may complete all six stages and reload both checkpoints while GRPO has no informative reward groups. Preserve all three observations rather than reducing them to a single success label. Proceed to the retention page with the tested source, both plan identities, your collection and the native checkpoint locations recorded.

[Previous: Launch training and watch it](07-launch-and-monitor.md) · [All units](../READER_TRAINING.md#itinerary) · [Next: Recover, stop and clean up](09-recover-and-retain.md)
