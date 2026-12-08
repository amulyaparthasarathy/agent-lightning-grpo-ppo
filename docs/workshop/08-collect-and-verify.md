# Workshop 8 · Collect evidence and verify independent reload

At the repository root use the same local Bash client, profile and `train_plan`. You need a fresh output directory and the completed or partial allocation you inspected in Workshop 7. If needed, [restore the session](09-recover-and-retain.md#restore-the-local-session). Collection reads provider storage and writes a bounded local copy. It submits no training stage.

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

**Finish the inspection** by recording which stages completed, whether independent reload and integration qualified, and which paired baseline/reload answers improved or regressed. A working pipeline alone leaves useful learning and performance on fresh cases open. For incomplete stages, record exactly which evidence is missing. [Interpret a measured result](../learning/07-read-the-experiment-results.md) · [Full evidence and build qualifications](evidence-reference.md)

[Previous](07-launch-and-monitor.md) · [Workshop index](../READER_TRAINING.md) · [Next](09-recover-and-retain.md)
