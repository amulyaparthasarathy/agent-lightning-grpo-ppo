# Watch your run in W&B

**[Run on Modal](../READER_TRAINING.md)** · Companion to [Unit 6, Launch training and watch it](07-launch-and-monitor.md)

Can you spot the GRPO update that had a gradient even though its loss looked like zero? Use eight core metrics in Weights & Biases (W&B) to find it and check what happened after training.

| Time | Cost | What you need |
|---|---|---|
| About 10 minutes (core steps) | No additional training | Your W&B project and the six run names from [Unit 6, Step 1](07-launch-and-monitor.md#step-1-confirm-what-will-run) |

## Step 1: Open your project

Use the `W&B project` line you printed in Unit 6. Substitute its two parts in `https://forge.coreweave.com/wandb/ENTITY/PROJECT`. Open the [project you configured](03-provider-accounts.md#3-select-a-wb-project-and-create-a-wb-api-key) and search the runs table for your experiment name and attempt number.

## Step 2: Find your six runs

Each stage has its own run. Match these endings to the full names in your plan. Stages run one at a time, so you may see only a few runs at first.

| Run name ends with | Logged steps | What to look for |
|---|---|---|
| `grpo-matched-v2-baseline` | 0 | Starting score |
| `grpo-matched-v2-training` | 1 and 2 | Two GRPO updates |
| `grpo-matched-v2-checkpoint-eval` | 2 | Reloaded GRPO score |
| `ppo-mc-matched-v2-baseline` | 0 | Starting score |
| `ppo-mc-matched-v2-training` | 1 and 2 | Two PPO-MC updates |
| `ppo-mc-matched-v2-checkpoint-eval` | 2 | Reloaded PPO-MC score |

If a run is missing, confirm the project, filters and stage identity. Check [the supervisor's progress](07-launch-and-monitor.md#2-follow-one-job-through-its-three-workers). A stage may still be waiting, or it may have failed or been skipped. If a completed stage is missing, compare its local records after collection. Don't relaunch to fix a chart.

## Step 3: Open these metrics

Open each training run and find the exact keys below. Read the two individual values in a chart or table. Two points are too few to establish a trend. The core examples show update 1 → update 2 from the [December 13 run](../READER_QUALIFICATION_2026-12-13.md).

### First check what the actor experienced

| Metric in both training runs | GRPO | PPO-MC | How to read it |
|---|---|---|---|
| `training/reward` | 0 → 0.15625 | 0 → 0.125 | Fraction of 32 attempts that succeeded. Training questions and sampling differ from evaluation. |
| `training/n_zero_adv_groups` | 8 → 7 | 8 → 8 | Count of groups with identical rewards. Subtract from 8 to find groups with a mix of rewards. |
| `training/n_sample_trained` | 72 → 70 | 73 → 70 | Training rows used. More rows do not mean more attempts. |

**Watch the group name.** In this implementation `training/n_zero_adv_groups` counts constant rewards even for PPO-MC. An 8 means no within-question reward variation. PPO-MC can still have varying advantages because the critic's prediction changes with the history.

**Why more than 32 rows?** An episode is one complete attempt. A training fragment is a row of tokens from that attempt. A tool result can change the context for the next model call, so a single episode can need several rows. Each episode still gets equal total loss weight. [How calls share a row](../learning/03-trajectories-tokens-and-fragments.md#when-do-the-calls-share-a-row)

### Then check the gradients and losses

| Metric | GRPO training | PPO-MC training | How to read it |
|---|---|---|---|
| `actor/pg_loss` | 0 → −3.73 × 10⁻⁹ | −0.0183 → −0.2448 | Policy loss at the update. A value near zero can hide a nonzero gradient. |
| `actor/grad_norm` | 0 → 2.4594 | 12.2329 → 13.5072 | Actor gradient size before clipping. A larger value cannot establish a better policy. |
| `critic/vf_loss` | No critic | 1.8337 → 3.1305 | Clipped training objective with equal weight per episode. Use the audit for prediction accuracy. |
| `critic/grad_norm` | No critic | 89.58 → 280.14 | Critic gradient size before clipping. The optimizer uses the clipped gradient. |

**Try it.** Look at GRPO update 2. How many groups had a mix of rewards? Did the actor have a gradient?

<details>
<summary>Answer for the December 13 run</summary>

Seven groups had identical rewards, leaving one mixed group. The actor gradient norm was 2.4594. The loss looked almost unchanged because the advantages balanced. [Work through the four attempts](07-launch-and-monitor.md#reading-2-one-mixed-group-changes-the-gradient).

</details>

### Optional exercise · Where did your step time go?

Which GRPO phase took longest? Did attempts wait longer than they ran? Check W&B or [`grpo-matched-v2/training/metrics.jsonl`](08-collect-and-verify.md#where-to-look).

**November 24 asset-status run** · 32 attempts per update, [eight-runner limit](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/blob/7f1e13d7bacb477c9e5e95a16868a2b0f2484ee6/experiment/launch.py#L293-L298).

| Selected timers (s) | [Update 1](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/blob/4a9f67471a00f2ec3a099081db9ac216c5ab156d/evidence/phase3-qualification-20261124/a07/grpo-matched-v2/training.json#L3589-L3594) | [Update 2](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/blob/4a9f67471a00f2ec3a099081db9ac216c5ab156d/evidence/phase3-qualification-20261124/a07/grpo-matched-v2/training.json#L3692-L3697) |
|---|---:|---:|
| [Collection](https://github.com/microsoft/agent-lightning/blob/cbc56e41e0eab643aa71d195e92e5bba652fa683/agentlightning/verl/trainer.py#L482-L496) · `timing_s/gen` | 39.17 | 30.58 |
| Recompute log probabilities · `timing_s/old_log_prob` | 8.08 | 4.71 |
| Actor update · `timing_s/update_actor` | 24.44 | 16.85 |
| Refresh weights · `timing_s/update_weights` | 1.94 | 2.59 |
| Total · `timing_s/step` | 74.58 | 55.38 |

Compare `timing/rollout_queue_wait_s/mean` and `timing/rollout_run_duration_s/mean`.

| [Mean per attempt (s)](https://github.com/microsoft/agent-lightning/blob/cbc56e41e0eab643aa71d195e92e5bba652fa683/agentlightning/verl/trainer.py#L213-L267) | [1](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/blob/4a9f67471a00f2ec3a099081db9ac216c5ab156d/evidence/phase3-qualification-20261124/a07/grpo-matched-v2/training.json#L3517-L3529) | [2](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/blob/4a9f67471a00f2ec3a099081db9ac216c5ab156d/evidence/phase3-qualification-20261124/a07/grpo-matched-v2/training.json#L3620-L3632) |
|---|---:|---:|
| Waiting (including launch) | 16.5 | 11.3 |
| Running | 9.1 | 7.0 |

<details>
<summary>Answers</summary>

Collection took longest. Its share (`gen` / `step`) rose from 52.5% to 55.2% as total time fell faster. Attempts overlap within collection. Average waiting exceeded running time, consistent with the runner limit.

</details>

## Step 4: Compare the two evaluation runs for each method

Find `val/reward` in the baseline and checkpoint evaluation runs. Each has **one** point. The score is the fraction correct on the same 64 questions. Training step 2 describes an update. Evaluation step 2 describes the saved model after both updates.

| Metric | Baseline, step 0 | Checkpoint evaluation, step 2 |
|---|---:|---:|
| GRPO `val/reward` | 0.421875 (27/64) | 0.390625 (25/64) |
| PPO-MC `val/reward` | 0.421875 (27/64) | 0.46875 (30/64) |

The scores describe this panel. They cannot tell you which questions changed or establish reliable improvement. [Compare the paired outcomes](07-launch-and-monitor.md#reading-5-compare-the-saved-policies).

## What W&B cannot show

After collection, find the matching method and stage. Use these files to answer questions the eight core metrics leave open.

| Question | Local record |
|---|---|
| Which four attempts produced the mixed rewards? | `collection_manifest` in the training audit |
| What happened after gradient clipping? Did the optimizer run? | `gradient_step` and `optimizer_step` in the training audit |
| How accurate were the critic's predictions? | `critic_preupdate` in the PPO-MC training audit |
| Which questions changed, and what did the agent write? | Paired baseline and checkpoint evaluation trajectories |

The author's six local `metrics.jsonl` histories contained 454 numeric values. A separate hosted readback matched all 454 within the recorded tolerances. Collecting your local files alone doesn't verify hosted delivery.

## Check your work

- [ ] You can locate two training runs with two updates each and four single-score evaluations.
- [ ] You can explain why eight constant-reward groups did not rule out a PPO-MC gradient.
- [ ] You can name the local record that checks whether the optimizer ran.

## Next steps

[Return to Unit 6](07-launch-and-monitor.md#check-your-work) · [Print your training signal in Unit 7](08-collect-and-verify.md#print-your-training-signal) · [Choose how to inspect an experiment](../OBSERVABILITY.md)
