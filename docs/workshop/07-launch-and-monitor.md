<a name="workshop-7--launch-and-monitor-the-six-stage-workflow"></a>

# Launch training and watch it

**[Run on Modal](../READER_TRAINING.md)** · Unit 6 of 8 · Next: [Read your results](08-collect-and-verify.md)

In the December 13 run, **both GRPO and PPO-MC failed all 32 attempts in their first training update**. Why was GRPO's actor gradient zero while PPO-MC's gradient had a norm of 12.23?

You'll launch both methods once, follow their progress and use a completed run to answer three questions.

1. [Did the experiment execute successfully?](#step-3-check-progress)
2. [Did the optimizer receive a learning signal?](#connect-this-to-reinforcement-learning)
3. [Did the saved policy improve its behavior?](#reading-5-compare-the-saved-policies)

| Time | Cost | Accounts |
|---|---|---|
| About 50 minutes, mostly waiting | CPU supervisor and GPU workers, including startup | Modal and Weights & Biases (W&B) |

The supervisor ran for 45.80 minutes in the [December 13 qualification](../READER_QUALIFICATION_2026-12-13.md). The six-stage app posted $4.96 before credits. Your costs and times can differ.

**Studying offline?** Skip the launch and [explore the recorded updates](#connect-this-to-reinforcement-learning) with Python and the repository. You need no account for that exercise.

## Before you begin

For a live run, use the repository root and the Bash terminal from [Unit 5](06-bind-and-preflight.md). Check these items before launch.

- Your asset-bound `train_plan` passed remote CPU preflight. Look for `completed` on the preflight action and `passed` on its result. Local plan validation alone cannot establish this.
- You have [budgeted for the whole run](04-profile-and-allocation.md).

**New terminal before the first launch?** [Restore your session](09-recover-and-retain.md#restore-the-local-session), then follow [Preflight submitted, training not yet launched](09-recover-and-retain.md#choose-your-return-point). Select your preparation download, resume the binding and run `preflight_status after`. Skip the billable preflight and optional exercise.

**Reservation attempted or launch uncertain?** Skip Steps 1 and 2. [Check progress](#step-3-check-progress) and [reconcile uncertain work](09-recover-and-retain.md#if-a-check-or-submission-fails).

## What you are starting

On Modal, a **supervisor** schedules one GPU stage at a time. Each method starts from the same prepared model and gets its own three workers. Parallel training jobs are unsupported, even on Volume v2.

```mermaid
flowchart LR
    A["Baseline<br/>Score 64 questions"] --> B["Training<br/>2 updates of 32 attempts<br/>Save the policy"]
    B --> C["Checkpoint evaluation<br/>Reload and score the same 64"]
```

In each update the agent tries eight questions four times each, sampling at temperature 1.0. During evaluation it chooses the highest-probability next token at each step. Both evaluations use the same questions, separate from training. Expect 192 episodes per method, 384 in total. [Serving and worker settings](training-settings.md#where-the-recipe-runs)

<a name="1-submit-the-workflow-once"></a>

## Step 1: Confirm what will run

Print the stages in your plan and the name each one will have in W&B.

```bash
.venv/bin/python - "$train_plan" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
for job in plan["jobs"]:
    print(job["algorithm"])
    for stage in job["stages"]:
        print("   ", stage["name"], "| W&B run:", stage["wandb"]["name"])
first = plan["jobs"][0]["stages"][0]["wandb"]
print("W&B project:", first["entity"] + "/" + first["project"])
PY
```

**Expected output** for the [Unit 3 example](04-profile-and-allocation.md#inspect-the-saved-plan). Look for your own experiment and attempt at the start of every name. Here `reader-calc-001-a01` is the shared prefix for six separate W&B runs, one per stage.

```text
grpo-matched-v2
    baseline | W&B run: reader-calc-001-a01-grpo-matched-v2-baseline
    training | W&B run: reader-calc-001-a01-grpo-matched-v2-training
    checkpoint-eval | W&B run: reader-calc-001-a01-grpo-matched-v2-checkpoint-eval
ppo-mc-matched-v2
    baseline | W&B run: reader-calc-001-a01-ppo-mc-matched-v2-baseline
    training | W&B run: reader-calc-001-a01-ppo-mc-matched-v2-training
    checkpoint-eval | W&B run: reader-calc-001-a01-ppo-mc-matched-v2-checkpoint-eval
W&B project: my-wandb-team/agent-rl-lab
```

Check the last line against your [Unit 2 worksheet](03-provider-accounts.md#your-six-name-worksheet). Keep the project and all six names handy for [Watch your run in W&B](watch-your-run-in-wandb.md).

## Step 2: Launch once

**Online, billable GPU work** · For a first launch only, run the whole block once. Keep the terminal open through image resolution and submission.

```bash
check_launch_ready &&
    reader launch --plan "$train_plan" --out "$reader_dir/training-submission.json"
```

**What does each line do?** You can repeat `check_launch_ready` on its own. This [read-only check](../../scripts/reader_preparation.py) compares your profile, plans, prepared inputs and Unit 5 report with the saved receipts. It also looks for conflicting reports. Expect `Local checks passed.` It writes nothing and contacts no provider.

The `&&` runs [`reader launch`](../../scripts/reader_training.py) only after the local check passes. The client verifies the workspace, resources and durable preflight on Modal. Just before requesting the reservation, it creates `launch-attempt.json` in your session. Keep this file. It records intent. Only a `submitted` receipt confirms that Modal acknowledged the call.

**Output from the author's run on December 13, 2026** (receipt excerpt). Account and infrastructure identifiers are redacted. Timestamps and the workspace verification method are omitted.

```text
{
  "status": "submitted",
  "action": "launch",
  "plan_sha256": "ca0f32f43597c8fa5775b276189464aa7bb4016737b10de3ff8a1abd2d9a4b4d",
  "ownership": {
    "workspace": "<redacted>",
    "environment": "<redacted>",
    "volume_id": "<redacted>",
    "registry_id": "<redacted>",
    "volume_backend_version": 2
  },
  "call_id": "<redacted>",
  "automatic_retry": false,
  "image_id": "<redacted>",
  "app_id": "<redacted>"
}
```

`submitted` acknowledges the submission. The run continues on Modal when the command returns. Keep the receipt. Its `app_id` identifies your app in Modal.

> **Did the command stop?** If it explicitly says it stopped before requesting a reservation, follow [Unit 8's first-launch checks](09-recover-and-retain.md#before-or-after-the-reservation). If the reservation might have been requested, keep the files and check progress. Never launch again to diagnose a missing response.

<details>
<summary>What if the launch command stops?</summary>

| Message or symptom | What to do |
|---|---|
| A report is empty or has no completed preflight | Keep it. For a known first launch, [recheck the original call](09-recover-and-retain.md#when-a-status-query-fails). |
| Local check failed | Resolve the reported mismatch. Keep all records and repeat only the read-only check while investigating. |
| `launch-attempt.json` exists | [Reconcile the session in Unit 8](09-recover-and-retain.md#before-or-after-the-reservation). Never delete the file to bypass the check. |
| `Registry qualification allocation already reserved` or `Durable submission reservation exists` | Check status and [troubleshoot the reservation in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). Changing the experiment or attempt cannot release the reservation. |
| `Submission receipt exists` or `Execution requires a new --out submission receipt` | Read the existing receipt, then check status. |
| `Remote path collision` | Preserve the existing outputs and [investigate the collision](09-recover-and-retain.md#if-a-check-or-submission-fails). |
| Missing acknowledgment after a possible reservation | Work may be running. Follow Step 3 and keep the original files. |

</details>

<a name="2-follow-one-job-through-its-three-workers"></a>

## Step 3: Check progress

**New terminal?** [Restore your session](09-recover-and-retain.md#restore-the-local-session), verify your Modal context and return here. Skip launch.

Run once. `reader status` asks Modal for a snapshot. The [local inspector](../../scripts/reader_inspect.py) checks it against your original files. Stay on the same clean commit. Even a documentation change can change your plan fingerprint.

```bash
unset status_file status_code
if [[ -n ${reader_dir:-} && -d $reader_dir && ! -L $reader_dir &&
      ${train_plan:-} == "$reader_dir/training-plan.json" &&
      ${reader_profile:-} == "$reader_dir/profile.json" ]] &&
   declare -F reader >/dev/null &&
   status_file=$(mktemp -- "$reader_dir/status-XXXXXX")
then
    status_code=0
    reader status --plan "$train_plan" > "$status_file" || status_code=$?
    printf 'Report: %s\nCLI exit: %s\n' "$status_file" "$status_code"
    .venv/bin/python scripts/reader_inspect.py progress \
        --session "$reader_dir" --report "$status_file" --cli-exit "$status_code"
else
    printf '%s\n' 'No query. Restore the session in Unit 8 and check folder permissions.' >&2
    false
fi
```

The report's `plan_sha256` identifies your **query**. Plans with different W&B projects can share a folder and study key. The inspector matches your saved launch receipt to the registry and checks that the supervisor belongs to the same plan and call.

**Follow the local decision, even after CLI exit `0`.** Exit `0` means the status evidence checks passed. Exit `2` with a consistent report means evidence is incomplete. Command errors can also return `2`. Read any error above the report path.

**Simulated examples** · What distinguishes these two snapshots? Both have exit `2` and no supervisor index.

Here the CPU records match, but the inspector finds no training receipt.

```text
No training submission appears in these records.
No local launch-attempt.json was found.
Status cannot rule out a reservation.
For a known first launch, return to Unit 6 Step 1.
If a reservation was possible, do not relaunch. Investigate in Unit 8.
```

After launch, a matching submission receipt identifies the supervisor call even before its first update.

```text
Submission confirmed. No supervisor index yet. Wait a minute and check again.
```

A later snapshot can show work in progress with the same exit `2`.

```text
Supervisor started
grpo-matched-v2 (started)
  baseline -> started
ppo-mc-matched-v2 (planned)
Evidence incomplete.
Check again manually while work progresses.
```

If the report is complete but your local `training-submission.json` is missing, the inspector cannot confirm whose run it is.

```text
CLI exit: 0
Uncertain. Preserve the files and reconcile in Unit 8. Work may be running. Do not relaunch.
```

| Snapshot | Next step |
|---|---|
| Status returned no report | Keep the empty file. [Recover the read-only query in Unit 8](09-recover-and-retain.md#when-a-status-query-fails). |
| Submission confirmed, no index | Check once more after a minute. Still absent? Inspect the call in Modal. The launch result can stay `null`. |
| Supervisor started | Check manually every few minutes while progressing. A planned stage has no recorded call ID yet. Work may already be running. A submitted worker may still be starting. |
| Failed, skipped, cancelled or unknown | The other method may still be running. [Reconcile in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails) before collecting partial evidence. |
| Status evidence checks passed | [Collect and independently verify the files in Unit 7](08-collect-and-verify.md#1-bring-the-evidence-home). Judge learning separately. |
| Workflow completed with incomplete evidence | Preserve the report. Read `incomplete_reason` and investigate the gaps in [Unit 7](08-collect-and-verify.md#1-bring-the-evidence-home) and [Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). Do not relaunch. |
| Uncertain, missing output or error | Keep the report and receipts. [Reconcile in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). Never relaunch to investigate. |

A started worker sent a heartbeat. That tells you it was active then. It may have stopped since. Missing or conflicting records cannot establish inactivity. A snapshot alone cannot authorize cancellation.

<details>
<summary>December 13, 2026 · Historical completion excerpt</summary>

The earlier summary read the author's final `collection.json`. The job names shown here use the practice template's prefix, `reader-reference-001-a01`. For your own run, use the names printed in Step 1.

```text
results complete: True
run: completed
reader-reference-001-a01-grpo-matched-v2 -> completed
    baseline -> completed
    training -> completed
    checkpoint-eval -> completed
reader-reference-001-a01-ppo-mc-matched-v2 -> completed
    baseline -> completed
    training -> completed
    checkpoint-eval -> completed
grpo-matched-v2 | GRPO groups with different rewards: 1
summary: operational and harness evidence observed; learning success not established
```

</details>

Once the supervisor reports progress, use these historical stage times as a guide.

| Stage | GRPO, December 13 | PPO-MC, December 13 |
|---|---:|---:|
| `baseline` | 4.9 min | 5.3 min |
| `training` | 8.5 min | 10.7 min |
| `checkpoint-eval` | 6.6 min | 8.3 min |

<details>
<summary>What if a stage stops or the summary reports gaps?</summary>

Open the printed report path privately. Find the job and stage under `index.jobs`.

- **Skipped** · A `reason` of `baseline_integration_unqualified` means the baseline lacked a verified chain from tool action through observation to reward. `dependency_or_supervisor_failed` points to an earlier failure.
- **Failed, cancelled or unknown** · Check `stage.error`. For early GPU failures, inspect `gpu-preflight.json` and `gpu-preflight.log` after collection.
- **Completed with incomplete evidence** · Read `incomplete_reason` and compare the stage receipts. This field also appears during normal progress.
- **Complete evidence with gaps** · Read each method's `qualification_gaps`. All six stages can finish without any mixed GRPO groups.

</details>

## Step 4: Know where to look

| Where | What you can check | What still needs evidence |
|---|---|---|
| Terminal | Submission, stage states and final GRPO group count | Individual attempts |
| Modal app | Worker state and live logs | Whether behavior improved |
| [W&B project](watch-your-run-in-wandb.md) | Evaluation scores, group counts, losses and preclip gradient norms | Individual rewards and optimizer calls |
| Local `metrics.jsonl` and `completion.json` | Per-step values and stage summaries after collection | Independent hosted delivery |
| Local `audit/events-*.jsonl` | Reward groups, critic diagnostics, clipping, optimizer calls and saves | Effects on later answers |
| Local `traces/trajectory-*.jsonl` | Agent messages, tool results, answers and rewards | Why the model chose an action |

## Connect this to reinforcement learning

**Predict before reading.** Both methods earned zero rewards in update 1. Which one could still give different tokens different advantages? An advantage measures how much better or worse the outcome was than a reference.

The actor is the model that chooses the next token. The **loss** is the number training tries to minimize. A **gradient** tells the optimizer how the loss would change as the model weights change. Its **norm** measures the gradient's size. Start with the measurements before clipping.

| December 13 measurement | GRPO 1 | GRPO 2 | PPO-MC 1 | PPO-MC 2 |
|---|---:|---:|---:|---:|
| Successful attempts out of 32 | 0 | 5 | 0 | 4 |
| Groups with a mix of rewards out of 8 | 0 | 1 | 0 | 0 |
| Actor loss (`actor/pg_loss`) | 0 | −3.73 × 10⁻⁹ | −0.0183 | −0.2448 |
| Actor gradient norm | **0** | 2.4594 | **12.2329** | 13.5072 |
| Critic loss (`critic/vf_loss`) | No critic | No critic | 1.8337 | 3.1305 |
| Critic gradient norm | No critic | No critic | 89.58 | 280.14 |

The [public measurements](../../evidence/reader-qualification-20261213.json) cover groups, losses and preclip norms. Attempt rewards, local postclip norms and prediction errors below come from the same run's collected records. [Print your own training signal in Unit 7](08-collect-and-verify.md#print-your-training-signal).

<details>
<summary>Try it offline with the recorded run</summary>

From the repository root, print the update number, count of mixed groups and actor gradient norm. This reads a public file with the Python standard library.

```bash
python3 - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("evidence/reader-qualification-20261213.json").read_text())
for method, run in data["algorithms"].items():
    train = run["stages"]["training"]
    for batch in train["collections"]:
        step = batch["iteration"]
        norm = train["preclip_gradient_norms"]["actor"][step - 1]
        print(method, step, 8 - batch["constant_groups"], f"{norm:.4f}")
PY
```

**Expected output** from the committed qualification summary.

```text
grpo-matched-v2 1 0 0.0000
grpo-matched-v2 2 1 2.4594
ppo-mc-matched-v2 1 0 12.2329
ppo-mc-matched-v2 2 0 13.5072
```

Try adding `if method.startswith("grpo"): continue` inside the outer loop, then changing `"actor"` to `"critic"`. Compare the two norms with the table above.

</details>

### Reading 1: When every attempt earns the same reward

GRPO compares each attempt with the average reward of **all four** attempts at that question. When every reward matches that average, every advantage is zero.

| Four rewards from the run | Average | What GRPO can distinguish |
|---|---:|---|
| 0, 0, 0, 0 | 0 | All four match the average |
| 1, 1, 1, 1 | 1 | All four match the average |
| 0, 1, 0, 0 | 0.25 | Attempt 2 scored above the average |

In update 1 all eight groups looked like the first row. Every advantage was zero. The actor gradient was zero even though the optimizer ran. In update 2 one group looked like the second row. Four successes still gave GRPO no relative reward information.

### Reading 2: One mixed group changes the gradient

Only one group in update 2 had a mix of rewards. Its mean was 0.25 and its sample standard deviation was 0.5.

| Attempt | Reward | Reward minus mean | Approximate advantage |
|---:|---:|---:|---:|
| 1 | 0 | −0.25 | −0.5 |
| 2 | 1 | +0.75 | +1.5 |
| 3 | 0 | −0.25 | −0.5 |
| 4 | 0 | −0.25 | −0.5 |

The advantages balance. The actor loss was nearly zero, yet the gradient norm reached **2.4594**. Different attempts generated different tokens in different contexts. Changing a weight can affect their probabilities differently, even when their contributions to the loss cancel.

<details>
<summary>Calculate the advantages and check the evidence</summary>

The sample variance divides by three for four attempts. A small constant keeps the denominator positive.

$$
s = \sqrt{\frac{3(0-0.25)^2 + (1-0.25)^2}{4-1}} = 0.5
$$

$$
A_i = \frac{r_i - \bar r}{s + 10^{-6}}
$$

The values are approximately −0.499999, +1.499997, −0.499999 and −0.499999. Group the `collection_manifest` trajectories by group ID, keeping the attempt order within each group. All 64 recomputed GRPO advantages matched the rollout-level `collected_rows.grpo` records. The `matched_advantages` event saves detailed trainer tensors for the first four fragment rows only. Those rows missed the mixed group.

The loss gives each attempt the same total weight. At a current-to-old policy probability ratio of one, centered advantages cancel in the scalar objective. Their derivatives can differ. The tiny residual here is consistent with numerical precision. [Chapter 4 explains the calculation](../learning/04-grpo-step-by-step.md#why-near-zero-loss-can-still-yield-a-gradient).

</details>

### Reading 3: Why PPO-MC had a gradient

PPO-MC uses a **critic** to predict the expected return given the history so far. Its pretrained backbone turns each history into a set of features. A new **value head** combines those features into one number. Its weights start at random, so different inputs can produce different predictions even before the critic learns which calculator attempts tend to succeed.

For each generated token, the trainer subtracts the prediction from the episode's final reward. It standardizes these differences across generated tokens and saves the resulting advantages **before updating the critic**. The actor then uses those cached advantages, even though the critic has changed.

In update 1 every reward was zero, but the predictions and advantages varied. PPO-MC's actor gradient norm was **12.23**. Other collections could still produce a zero gradient.

**Gradient clipping** limits the norm to 1.0 before the optimizer uses the gradient. This is separate from clipping in the policy or critic loss. Compare these recorded preclip and local postclip norms.

| Role | Update 1 | Update 2 |
|---|---:|---:|
| GRPO actor | 0 → 0 | 2.4594 → ≈1 |
| PPO-MC actor | 12.2329 → ≈1 | 13.5072 → ≈1 |
| PPO-MC critic | 89.58 → ≈1 | 280.14 → ≈1 |

Each GRPO training update made one actor optimizer call. Each PPO-MC update made one critic optimizer call followed by one actor optimizer call. The audit records each call as `optimizer_step`. Gradient size alone cannot tell you how much the weights changed or whether the agent improved. [How a collection changes the weights](training-settings.md#how-a-collection-changes-the-weights)

### Reading 4: Was the critic a useful predictor?

Check `critic_preupdate` in the audit records. It compares predictions with actual returns on fresh attempts before that update trains the critic. Smaller prediction errors are better.

| Generated-token diagnostic | Update 1 | Update 2 |
|---|---:|---:|
| Mean absolute error | 1.311 | 1.542 |
| Mean squared error (MSE) | 2.7183 | 4.4370 |
| Predictions outside [0, 1] | 5,060 of 6,593 | 2,020 of 2,619 |
| MSE of the earlier training average | No earlier data | 0.0451 |

All returns were zero or one. On update 2, simply predicting the previous collection's average reward of zero gave much lower MSE than the critic. The critic predicted poorly on these attempts.

<details>
<summary>Why was the zero predictor's MSE 0.0451 when 4 of 32 attempts succeeded?</summary>

Each valid generated token inherits its episode's final reward. Predicting zero gives a squared error of 1 for each token in a successful episode and 0 for each token in a failed episode.

The four successful episodes contributed 118 tokens. The other 28 contributed 2,501. Average the squared errors over all 2,619 tokens.

**MSE = (118 × 1 + 2,501 × 0) / 2,619 = 118 / 2,619 ≈ 0.0451**

The success fraction counts each episode once, so it is 4 / 32 = 0.125. The successful episodes were shorter on average, so they account for a smaller share of tokens. The prediction diagnostic weights tokens equally. The clipped critic training objective gives each episode equal total weight.

</details>

<details>
<summary>Why use these errors instead of the critic loss?</summary>

Each generated token counts equally in the prediction diagnostics. The training objective `critic/vf_loss` gives each episode equal total weight. It compares errors with and without limiting the prediction change and uses the larger squared error. You cannot read token prediction error directly from that loss. Also, all returns in update 1 were zero, so explained variance was undefined despite a numeric value in the log. [Chapter 5 explores critic quality](../learning/05-ppo-mc-step-by-step.md#did-the-trained-critic-predict-well).

</details>

### Reading 5: Compare the saved policies

A separate worker reloaded each saved policy and scored the same 64 evaluation questions as its baseline. A gain means a previously incorrect answer became correct. A loss is the reverse.

| Paired result | GRPO | PPO-MC |
|---|---:|---:|
| Correct before → after | 27 → 25 | 27 → 30 |
| Gained | 0 | 5 |
| Lost | 2 | 2 |
| Unchanged correctness | 62 | 57 |

PPO-MC gained three correct answers overall on this panel. GRPO lost two. These are descriptive results from one short run. They cannot establish reliable improvement or which method is better.

## Check your work

- [ ] You can tell a submitted request from a completed six-stage workflow.
- [ ] You can explain the first update's zero versus 12.23 gradient norms.
- [ ] You can name a record that proves an optimizer call and a separate measurement that checks behavior.

**Interpret.** If a GRPO loss chart looks flat at zero, where would you look next?

<details>
<summary>Answer</summary>

Check for groups with a mix of rewards, then read the actor gradient norm before clipping. The second GRPO update had one mixed group and a norm of 2.4594. To judge behavior, compare paired evaluation outcomes.

</details>

## Clean up

Keep the files for Unit 7. Workers stop when their stages finish. Stored assets and checkpoints continue to incur charges. The entire replacement Volume held 116.74 GiB, about $0.35 per day at the historical list price. [Troubleshoot an uncertain launch first](09-recover-and-retain.md#if-a-check-or-submission-fails). Only [stop an owned operation](09-recover-and-retain.md#stop-an-owned-operation) if you intend to cancel it.

## Next steps

While stages run, [watch your run in W&B](watch-your-run-in-wandb.md). After completion, collect the evidence. After failure or cancellation, confirm inactivity before collecting partial results.

[Previous: Check that everything is ready](06-bind-and-preflight.md) · [All units](../READER_TRAINING.md#itinerary) · [Next: Read your results](08-collect-and-verify.md)
