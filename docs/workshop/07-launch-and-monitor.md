<a name="workshop-7--launch-and-monitor-the-six-stage-workflow"></a>

# Launch training and watch it

**[Run on Modal](../READER_TRAINING.md)** · Unit 6 of 8 · Next: [Read your results](08-collect-and-verify.md)

Use the same local Bash terminal at the checkout root, `reader` client and asset-bound `train_plan`. Confirm the passing preflight from Unit 5 and the funding for the entire allocation. If the terminal changed, [restore the session](09-recover-and-retain.md#restore-the-local-session). This is the GPU spending boundary. One launch submits **both algorithms and all six stages** to a detached supervisor, the process that schedules workers and records their outcomes.

## 1. Submit the workflow once

First print the scheduled stages and W&B run IDs from your local plan. These names connect the supervisor, worker files and hosted metrics:

```bash
.venv/bin/python - "$train_plan" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
for job in plan["jobs"]:
    print(job["algorithm"])
    for stage in job["stages"]:
        print(" ", stage["name"], "W&B ID:", stage["wandb"]["id"])
        print("    Volume path:", stage["output"])
PY
```

Expect `grpo-matched-v2` and `ppo-mc-matched-v2`, each with `baseline`, `training` and `checkpoint-eval`. Each algorithm starts from the prepared base model. The PPO-MC job does not continue from the GRPO checkpoint. The output paths are relative to your Volume. Once those identities match your intended allocation, submit it:

```bash
reader launch --plan "$train_plan" --out "$reader_dir/training-submission.json"
```

Launch checks the durable preflight, reserves `qualification-allocation` in the registry and submits the supervisor. Keep the client open through image resolution and submission. Expect `status: submitted`, a provider-assigned `call_id` and the plan hash in the receipt. If acknowledgment is missing or the reservation already exists, keep that receipt, inspect status and reconcile owned calls. Changing `experiment` or `attempt` cannot release the reservation. [Owned cancellation](09-recover-and-retain.md#stop-an-owned-operation)

## 2. Follow one job through its three workers

```bash
reader status --plan "$train_plan"
```

Read `operations.launch.submission` for the submission acknowledgment and call ID. Read `index.status` for the supervisor’s reported workflow state and `index.jobs` for the per-job stage records. `operations.launch.result` is not populated by this workflow, so a null value there is expected. Poll with the same query. Each job follows the sequence below. The supervisor uses one GPU lane across both jobs, even with concurrent-file support on Volume v2.

The reader profile requires `bounds.concurrency=1`; changing it is not a supported way to launch parallel seeds. The workshop qualification exercised sequential GPU stages on v2; multiple GPU writers remain untested. Several agent episodes can progress within a stage, which is different from running independent training jobs in parallel. [Contract](../../experiment/reader_contract.py) · [Worker settings](training-settings.md#where-the-recipe-runs)

| Stage for each algorithm | Look for this evidence | If it is missing |
|---|---|---|
| Baseline | 64 scored episodes from the base actor, zero optimizer calls. A live chain links a model action to the tool, the observation in a subsequent model call and a delivered reward. | A completed baseline lacking a chain causes training and reload for that algorithm to be skipped with `baseline_integration_unqualified`. |
| Training | Two collections of 8 questions × 4 complete attempts. Two actor optimizer calls, also two critic calls for PPO-MC. Serving refresh at steps 0, 1 and 2. Native step-two checkpoint with hashes for each role. | A missing reward or missing generated tokens invalidates the collection. Keep the failure. Four confirmed zero rewards in one group are valid data. |
| Checkpoint evaluation | A different worker verifies and loads the checkpoint, refreshes at step 2 and evaluates all 64 cases with zero optimizer calls. | Check the matched checkpoint digest, distinct call/container identities and complete evaluation receipt. A directory name alone cannot establish reload. |

Use the `app_id` in `training-submission.json` to open the corresponding App in the selected Modal workspace. Use the printed W&B IDs to find each stage in your existing project. Unit 7 collects `logs/gateway.log`, `logs/controller.log`, `logs/trainer.log` and audit records for detailed local inspection. A growing hosted chart is useful progress information. The terminal receipts and collected evidence establish completion.

For the calculator, the harness asks the model for an action, runs the tool, feeds its observation into the next request and verifies the final answer. In training, the gateway samples at temperature 1.0. Baseline and reload request greedy answers at 0.0. The controller can run up to eight episodes inside a worker. vLLM serves the actor with a 4,096-token context and a 0.5 GPU memory fraction. These fixed settings govern traffic and memory inside one stage. [Serving settings](training-settings.md#where-the-recipe-runs)

At each update, the trainer masks tool observations and gives each of the 32 attempts the same total loss weight. It processes one fragment row per GPU microbatch and accumulates before calling each trained role's optimizer. The actor learning rate is `1e-6`, the PPO-MC critic rate is `1e-5`. The fixed clipping, KL and entropy settings and their effects are in the [update table](training-settings.md#how-a-collection-changes-the-weights). [Token masks](../learning/03-trajectories-tokens-and-fragments.md) · [One complete update](../learning/06-one-complete-training-update.md)

The GPU stage performs its CUDA/kernel checks before running the model. If it fails there, inspect that stage's `gpu-preflight.json` and `gpu-preflight.log` before interpreting training metrics. If training does run, inspect finite role losses and gradient events, then ask how many GRPO groups had different rewards among their four attempts. Constant groups are valid completed data but provide no relative task-reward signal. A completed optimizer call and a useful policy improvement are separate observations. [Metric interpretation](evidence-reference.md#reading-the-collected-metrics)

**Ready to collect** when the supervisor reports a terminal outcome, including failure. If all stages completed, expect 384 episodes across the two jobs. Exit 2 with JSON can also mean pending, skipped or failed stages. Read the index and receipts before deciding what happened. If a call is unknown, reconcile it in Unit 8. Partial evidence can be collected while investigating.

[Previous: Check that everything is ready](06-bind-and-preflight.md) · [All units](../READER_TRAINING.md#itinerary) · [Next: Read your results](08-collect-and-verify.md)
