# Run agent training in your own Modal environment

**What happens when a language model calls a calculator, receives the correct result, and still gives the wrong answer?**

You'll train two copies of **Llama 3.2 3B Instruct** on math word problems. Trace a calculator call, learn how two reinforcement learning methods use the final reward and investigate which answers changed.

**[Start Unit 1 · Set up your workspace and preview the run](workshop/01-local-workspace.md)**

Allow about five minutes for Unit 1 commands, plus reading time. Start without a cloud account. No local GPU is required.

> **[Budget before Unit 4](#time-and-cost).** GPU work starts in Unit 6.

## Itinerary

Use one session folder for all eight units of a run.

| Unit | Question you'll answer |
|---|---|
| <a name="client-and-source"></a>[1 · Set up your workspace and preview the run](workshop/01-local-workspace.md) | Of 384 planned attempts, how many supply training data and how many only measure performance? |
| <a name="configure-a-reader-owned-allocation"></a>[2 · Connect your Modal, Hugging Face and W&B accounts](workshop/03-provider-accounts.md) | If you can open the model in your browser, can a worker on Modal download it? |
| <a name="5-fill-in-the-reader-json"></a>[3 · Describe your run and set a budget](workshop/04-profile-and-allocation.md) | Two plans pass local checks. How can you tell which one describes your run? |
| <a name="create-storage-and-prepare-the-model-and-data"></a>[4 · Prepare the model and questions](workshop/05-prepare-assets.md) | If one agent scores higher, could it simply have had easier questions? |
| <a name="bind-actual-inputs-preflight-then-launch"></a>[5 · Check that everything is ready](workshop/06-bind-and-preflight.md) | What can you learn from a calculator test before the model takes a turn? |
| [6 · Launch training and watch it](workshop/07-launch-and-monitor.md) | Both methods scored 0/32 in the recorded first update. Why did only PPO-MC have a nonzero actor gradient? |
| <a name="find-your-outputs-and-interpret-the-result"></a>[7 · Read your results](workshop/08-collect-and-verify.md) | PPO-MC went from 27 to 30 correct out of 64. How many questions switched between right and wrong? |
| <a name="stop-and-recover-within-ownership"></a>[8 · Recover, stop and clean up](workshop/09-recover-and-retain.md) | You closed the terminal during a build. How can you tell whether the worker is still running? |

**Unsure whether the run started?** [Check existing work](workshop/09-recover-and-retain.md#if-a-check-or-submission-fails). Never relaunch to check progress. After a confirmed failure, check that all workers have stopped before collecting partial evidence in Unit 7.

<a name="optional-local-rehearsal"></a>

### Learn without an account

After Unit 1, continue to Unit 2 for the cloud workshop or pick a local exercise below. The times are estimates. None of these exercises starts a cloud worker.

- [Unit 1 · Preview the six stages](workshop/01-local-workspace.md) (about 5 minutes for the commands).
- <a name="try-a-plan-without-an-account"></a>[Practice · Predict the workload and change one setting](workshop/02-practice-plan.md) (5 minutes).
- [Unit 3 · Can you predict GPU costs by counting attempts?](workshop/04-profile-and-allocation.md#connect-this-to-reinforcement-learning) Use the table.
- [Unit 4 · Count questions and attempts on paper](workshop/05-prepare-assets.md#connect-this-to-reinforcement-learning) (3 minutes). Use the table and skip `count_cases`.
- [Unit 5 · Predict whether a calculator error should pass the check](workshop/06-bind-and-preflight.md#optional-exercise) (2 minutes). Read the simulated replies and skip `show_probe`.
- [Unit 6 · Compare the recorded gradients](workshop/07-launch-and-monitor.md#connect-this-to-reinforcement-learning) using the public run data.
- [Unit 7 · Count gains and losses](workshop/08-collect-and-verify.md) (5 minutes) or [change one simulated answer](workshop/08-collect-and-verify.md#change-one-answer-without-an-account) (5 minutes).
- [Unit 8 · Estimate a week of storage costs](workshop/09-recover-and-retain.md#retain-the-evidence) (2 minutes).

<a name="what-a-completed-workshop-gives-you"></a>

## How the agent learns

In [this teaching example](learning/02-follow-one-calculator-task.md), the calculator returns `36` for `(7+5)*3`. A **verifier** checks the model's final answer against a separate answer key.

| Calculator result | Final answer | Reward |
|---|---|---|
| 36 | 36 | 1 |
| 36 | 35 | 0 |

Reinforcement learning uses rewards to adjust the model's choices. The calculator and verifier stay fixed.

- **GRPO** (group relative policy optimization) compares each reward with the average of four attempts at the same question. Four equal rewards give no relative signal.
- **PPO-MC** (proximal policy optimization with Monte Carlo returns) trains a second model, the **critic**, to predict the final reward from the conversation so far. It compares the actual reward with that prediction.

### What you'll run

Both methods start from the same pretrained model. Each stage covers 64 attempts.

| Stage | What happens |
|---|---|
| Baseline | Score the starting model on 64 evaluation questions. |
| Training | For each of two updates, the trainer schedules eight questions from a pool of 256. The agent tries each four times. |
| Checkpoint evaluation | A fresh worker loads the saved model state (the **checkpoint**) and scores the same 64 questions. |

That's 192 attempts per method and **384 attempts across six stages**. Of those, **128 supply training data** (2 methods × 2 updates × 8 questions × 4 attempts). The other **256** score the starting and saved policies. Even a training batch can give the actor a [zero gradient](workshop/07-launch-and-monitor.md#connect-this-to-reinforcement-learning).

## What you need

**To begin**, bring basic Python and Unix skills, Bash on Linux or WSL2, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), an editor and internet access. Use a clean full clone. uv can install Python 3.12.

**For cloud work**, you'll need a funded Modal workspace with H100 access, individual Hugging Face approval for Llama and a Weights & Biases (W&B) project you can read and write.

## Time and cost

Check current rates. The [sample configuration](workshop/reader-profile.md#allocation-bounds) uses a **$148 planning allowance** for $147.08 in budgeted expenses. It sets no provider billing cap. Charges can exceed it.

| Units | What can cost money |
|---|---|
| 1 to 3 | Local planning and online account setup start no workers. |
| 4 | Storage, software builds and CPU preparation can cost money even on failure. |
| 5 | Preflight checks files and access on a billable CPU worker without running the model. |
| 6 | Launch starts a CPU supervisor. The first GPU worker can incur charges before it scores a single baseline question. |
| 7 and 8 | Downloads may incur transfer charges. Storage charges can continue after workers stop. Nothing expires automatically on the review date. |

### December 13, 2026 example

The [Modal workshop qualification](READER_QUALIFICATION_2026-12-13.md) covered two historical allocations under one **$40** ceiling.

- On the first allocation, building and installing FlashAttention took **about 51 minutes** with normal caching. CPU preflight later failed.
- On the second allocation, the supervisor ran for **about 46 minutes**. Its six-stage app accounted for **$4.96** of the **$5.75** posted across both allocations before credits at 04:14 UTC.

Allow about 50 minutes for Unit 6, plus setup, builds, queues and investigation. Posted charges can change. Your costs and times may differ.

## Where the work happens

Your local client submits preparation, then preflight. After preflight passes, launch the **supervisor** to schedule GPU workers and track progress.

```mermaid
flowchart TD
    C["Local Python client"] -->|"Prepare and check"| P["Modal CPU workers<br/>Preparation and preflight"]
    C -->|"Launch"| S["Modal CPU supervisor"]
    S -->|"One stage at a time"| G["Modal H100 GPU workers<br/>One per stage"]
    P <-->|Model and data| V[("Persistent Modal Volume")]
    G <-->|Inputs and outputs| V
    G -->|"Stage metrics"| W["W&B"]
    V -->|"Collect files"| L["Local evidence"]
```

The **Volume** stores prepared inputs and keeps checkpoint tensors (model and optimizer data) on Modal. Your client downloads selected metadata, checkpoint inventories, logs and traces of individual attempts.

### From one question to a training update

The **agent harness** runs the calculator when requested and adds the result to the next model request. Agent Lightning routes requests to **vLLM**, which generates replies using the current weights. This is **inference**.

```mermaid
flowchart TD
    Q["Training question"] --> H["Agent harness"]
    H <-->|Tool call and result| T["Calculator tool"]
    H <--> A["Agent Lightning<br/>gateway"]
    A <--> I["vLLM inference"]
    H -->|"Final answer"| F["Independent verifier"]
    F -->|"Final reward 0 or 1"| A
    A -->|"Recorded calls and rewards"| B["Collect 32 attempts<br/>8 questions × 4 each"]
    B -->|"One training update"| R["VERL + lab code<br/>GRPO or<br/>PPO-MC"]
    R -->|"Updated weights"| I
```

The harness posts the verifier's reward to Agent Lightning, which links it to the recorded model calls. **Training waits for all 32 attempts.** A single calculator call triggers no update. VERL runs the lab's training code and refreshes vLLM's weights. Neither evaluation stage updates the model.

<a name="limits-to-understand-before-starting"></a>

## How to tell what changed

**Can all six stages finish and the score fall?** On December 13, GRPO went from 27/64 to 25/64. PPO-MC went from 27/64 to 30/64.

| Question | Evidence to inspect |
|---|---|
| Did the run finish? | Check stage results and [verify the recorded updates](workshop/08-collect-and-verify.md#read-the-optimizer-and-refresh-events). |
| Did the tool result reach the model? | [Trace a request](workshop/08-collect-and-verify.md#follow-one-of-your-actual-agent-interactions) through the calculator result, next model call and posted reward. A posted zero still demonstrates that connection. |
| Was there a training signal? | [Watch your run in W&B](workshop/watch-your-run-in-wandb.md). Check reward variation and gradient size. A gradient measures how the loss changes as weights vary. It can be zero even when the optimizer ran. |
| Did answers improve? | Compare the same questions before training and after reload. Count both gains and losses. |

[Unit 7](workshop/08-collect-and-verify.md#compare-all-64-questions) matches each question by ID and text and counts gains, regressions and ties automatically. You inspect individual trace pairs to see how the agent's actions and answers changed.

One short run on reused questions cannot rank the methods or establish improvement on new questions.

Unit 8 restores your terminal session. Checkpoint evaluation reloads weights for scoring. This workshop does not test resuming training from saved optimizer state.

## Configuration and evidence references

<a name="section-shortcuts"></a>

| What do you need? | Go to |
|---|---|
| Connect accounts | <a name="1-select-a-modal-workspace-and-environment"></a>[Modal](workshop/03-provider-accounts.md#1-select-a-modal-workspace-and-environment) · <a name="2-obtain-hugging-face-access-to-the-pinned-model"></a>[Hugging Face](workshop/03-provider-accounts.md#2-obtain-hugging-face-access-to-the-pinned-model) · <a name="3-select-a-wb-project-and-create-a-wb-api-key"></a>[W&B](workshop/03-provider-accounts.md#3-select-a-wb-project-and-create-a-wb-api-key) · <a name="4-create-the-secret-in-the-exact-modal-environment"></a>[Secret](workshop/03-provider-accounts.md#4-create-the-secret-in-the-exact-modal-environment) |
| Plan a run | [All 41 profile fields](workshop/reader-profile.md) · <a name="6-review-the-allocation-before-the-first-submission"></a>[budget](workshop/04-profile-and-allocation.md#2-check-what-you-can-fund) · <a name="make-the-real-preparation-plan-locally"></a>[preparation plan](workshop/04-profile-and-allocation.md#3-bind-those-choices-to-the-clean-source) |
| Predict the workload | <a name="model-episodes-and-updates"></a>[Model, seeds and episodes](workshop/training-settings.md#model-episodes-and-updates) · <a name="predict-the-work-without-a-model"></a>[workload exercise](workshop/02-practice-plan.md#3-predict-the-work-without-a-model) |
| Understand training | <a name="read-the-effective-recipe"></a>[Training settings](workshop/training-settings.md) · <a name="how-a-collection-changes-the-weights"></a>[weight updates](workshop/training-settings.md#how-a-collection-changes-the-weights) · <a name="where-the-recipe-runs"></a>[worker and serving settings](workshop/training-settings.md#where-the-recipe-runs) |
| Return to a run | <a name="resume-from-another-terminal"></a>[Restore a terminal](workshop/09-recover-and-retain.md#restore-the-local-session) · <a name="if-a-check-or-submission-fails"></a>[investigate a failure](workshop/09-recover-and-retain.md#if-a-check-or-submission-fails) |
| Verify the run | <a name="what-the-reference-workflow-qualifies"></a>[Evidence guide](workshop/evidence-reference.md) · <a name="prepared-inputs-and-worker-identities"></a>[prepared inputs and worker identities](workshop/evidence-reference.md#prepared-inputs-and-worker-identities) · <a name="reading-the-collected-metrics"></a>[collected metrics](workshop/evidence-reference.md#reading-the-collected-metrics) · <a name="historical-matching-build-limits-and-next-seams"></a>[build limits](workshop/evidence-reference.md#historical-matching-build-limits-and-next-seams) |
| Inspect agent behavior | [Inspection tools](OBSERVABILITY.md) · [behavior analysis](learning/labs/behavior-analysis.md) · [Docent pilot with synthetic traces](workshop/docent-pilot-record.md) |

- [Concept guide](learning/README.md) · [Local tool exercise](TASK_ADAPTATION.md#run-the-local-checks)
- Earlier runs · [Calculator](READER_QUALIFICATION_2026-11-19.md) · [Asset status](PHASE3_QUALIFICATION_2026-11-24.md)
- [Compare Modal and Tinker](workshop/choose-your-route.md) · [Run on Tinker](workshop/tinker-calculator.md) · [Tinker itinerary](workshop/tinker-calculator.md#itinerary)

**[Start Unit 1](workshop/01-local-workspace.md)**
