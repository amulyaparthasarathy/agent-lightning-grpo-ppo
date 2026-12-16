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

### Print your training signal

[Unit 6](07-launch-and-monitor.md#connect-this-to-reinforcement-learning) compared the first update of each method. Neither had a successful attempt. Did your run have a similar surprise? After a complete collection, run this local check. It reads the losses, preclip norms and groups with a mix of rewards for each update.

<details>
<summary>Show the local command and how it matches measurements</summary>

Losses and metrics carry step numbers. The audit identifies the collection by iteration and counts optimizer calls separately for each role. Gradient events lack step numbers, so the check finds the single matching event between that iteration's advantage calculation and weight refresh. It checks the norm against the step's logged metric. Missing or ambiguous records stop the comparison.

```bash
.venv/bin/python - "$reader_dir/training-evidence" <<'PY'
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
output = []

def require(ok, message):
    if not ok:
        raise ValueError(message)

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def indexed(records, key, expected):
    result = {key(row): row for row in records}
    require(len(records) == len(result) and set(result) == set(expected),
            f"Missing, duplicate or unexpected records for {expected}")
    return result

where = "collection"
try:
    report = json.loads((root / "collection.json").read_text())
    require(report["evidence_complete"] is True and report["collection_errors"] == [],
            "Incomplete collection")
    for method in ("grpo-matched-v2", "ppo-mc-matched-v2"):
        where = method
        run = root / method / "training"
        completion = json.loads((run / "completion.json").read_text())
        require(completion["plan_sha256"] == report["plan_sha256"], "Plan mismatch")
        diag = completion["learning_diagnostics"]
        events = [e for path in (run / "audit").glob("events-*.jsonl") for e in rows(path)]
        def audit(name):
            return [e for e in events if e["event"] == name]

        steps = (1, 2)
        roles = {"actor": "actor/pg_loss"}
        if method == "ppo-mc-matched-v2":
            roles["critic"] = "critic/vf_loss"
        metrics = indexed(rows(run / "metrics.jsonl"), lambda r: r["step"], steps)
        batches = indexed(diag["collections"], lambda r: r["iteration"], steps)
        groups = indexed(audit("matched_advantages"), lambda e: e["iteration"], steps)
        refresh = indexed(audit("weight_refresh"), lambda e: e["step"], (0, 1, 2))
        calls = indexed(audit("optimizer_step"), lambda e: (e["count"], e["role"]),
                        [(i, role) for i in steps for role in roles])
        losses = indexed(diag["losses_by_update"], lambda r: (r["step"], r["metric"]),
                         [(i, key) for i in steps for key in roles.values()])
        gradients = audit("gradient_step")
        require(len(gradients) == len(calls), "Gradient count mismatch")
        output.append(method)
        for i in steps:
            where = f"{method} update {i}"
            m = metrics[i]["metrics"]
            same = groups[i]["constant_groups"]
            require(type(same) is int and m["training/n_groups"] == 8
                    and groups[i]["real_rollouts"] == batches[i]["real_rollouts"] == 32
                    and 0 <= same <= 8 and same == batches[i]["constant_groups"]
                    == m["training/n_zero_adv_groups"], "Group count mismatch")
            start, end = groups[i]["time"], refresh[i]["time"]
            require(refresh[i-1]["time"] < start < end, "Ambiguous update boundaries")
            line = f"  update {i}: {8-same} of 8 groups with a mix of rewards"
            for role, key in roles.items():
                call = calls[i, role]["time"]
                matches = [e for e in gradients if e["role"] == role and start < e["time"] < end]
                require(len(matches) == 1 and start < call < matches[0]["time"],
                        f"Check {role} gradient and optimizer events")
                event = matches[0]
                norm, loss = event["preclip_norm"], losses[i, key]["value"]
                require(event["optimizer_called"] is True and event["preclip_finite"] is True
                        and type(norm) in (int, float) and type(loss) in (int, float)
                        and math.isfinite(norm) and norm >= 0 and math.isfinite(loss)
                        and norm == m[role + "/grad_norm"] and loss == m[key],
                        f"Check {role} measurements")
                if role == "actor":
                    line += f" | actor loss {loss:.3g} | actor gradient norm {norm:.4f}"
                else:
                    line += f" | critic loss {loss:.4f} | critic gradient norm {norm:.2f}"
            output.append(line)
except (OSError, KeyError, ValueError, TypeError, AttributeError) as error:
    sys.exit(f"Cannot verify {where} ({error}). Check collection.json and the stage records.")
print(*output, sep="\n")
PY
```

</details>

**Output from the author's run on December 13, 2026**

```text
grpo-matched-v2
  update 1: 0 of 8 groups with a mix of rewards | actor loss 0 | actor gradient norm 0.0000
  update 2: 1 of 8 groups with a mix of rewards | actor loss -3.73e-09 | actor gradient norm 2.4594
ppo-mc-matched-v2
  update 1: 0 of 8 groups with a mix of rewards | actor loss -0.0183 | actor gradient norm 12.2329 | critic loss 1.8337 | critic gradient norm 89.58
  update 2: 0 of 8 groups with a mix of rewards | actor loss -0.245 | actor gradient norm 13.5072 | critic loss 3.1305 | critic gradient norm 280.14
```

Compare your two GRPO updates. Did a mixed group coincide with a nonzero gradient? For PPO-MC, the count describes rewards within each question. The critic can still give different predictions across tokens. Judge the saved policy separately on the evaluation questions.

If the check stops, keep the files. Inspect the named stage's receipt, audit and local metrics. This example expects one metric row per update as in the author's run. A different layout needs inspection before comparison. A missing measurement is never evidence of zero.

<details>
<summary>Optional: Check the critic's predictions before each update</summary>

After the check above, read the two `critic_preupdate` events. Check each update's token count against `matched_advantages.generated_tokens` before comparing the mean squared error and the fraction of predictions outside the possible return range.

```bash
.venv/bin/python - "$reader_dir/training-evidence" <<'PY'
import json
import math
import sys
from pathlib import Path

audit = Path(sys.argv[1]) / "ppo-mc-matched-v2" / "training" / "audit"
try:
    events = [json.loads(line) for path in audit.glob("events-*.jsonl")
              for line in path.read_text().splitlines()]

    def by_update(name):
        records = [e for e in events if e["event"] == name]
        if sorted(e["iteration"] for e in records) != [1, 2]:
            raise ValueError(f"Expected one {name} record per update")
        return {e["iteration"]: e for e in records}

    predictions = by_update("critic_preupdate")
    advantages = by_update("matched_advantages")
    results = []
    for step in (1, 2):
        p = predictions[step]["prediction"]
        mse, outside, n = p["mse"], p["out_of_unit_interval"], p["value"]["n"]
        tokens = advantages[step]["generated_tokens"]
        counts = (n, p["return"]["n"], tokens)
        if not all(type(count) is int and count == tokens for count in counts):
            raise ValueError(f"Update {step} token counts disagree with matched_advantages")
        if not (type(outside) is int and type(mse) in (int, float)
                and math.isfinite(mse) and mse >= 0 and n > 0 and 0 <= outside <= n):
            raise ValueError("Invalid prediction diagnostics")
        results.append(f"Update {step}: MSE {mse:.4f}, outside [0, 1] {outside}/{n}")
except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
    sys.exit(f"Check the PPO-MC training audit ({error}).")
print(*results, sep="\n")
PY
```

**Output from the author's run on December 13, 2026**

```text
Update 1: MSE 2.7183, outside [0, 1] 5060/6593
Update 2: MSE 4.4370, outside [0, 1] 2020/2619
```

The critic's training loss weights episodes equally and uses clipping. Use these direct measurements to [assess prediction quality](07-launch-and-monitor.md#reading-4-was-the-critic-a-useful-predictor).

</details>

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
