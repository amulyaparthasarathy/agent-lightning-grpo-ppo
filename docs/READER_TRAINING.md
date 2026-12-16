# Run agent training in your own Modal environment

**What happens when a language model calls a calculator, receives the correct result, and still gives the wrong answer?**

You'll train two copies of **Llama 3.2 3B Instruct** on math word problems. Trace a calculator call, learn how two reinforcement learning methods use the final reward and investigate which answers changed.

**[Start Unit 1 · Preview the run](workshop/01-local-workspace.md)**

Allow five minutes for the commands, plus reading time. You need no cloud account for Unit 1. The entire workshop runs without a local GPU.

> **[Budget before Unit 4](#time-and-cost).** GPU work starts in Unit 6.

## Itinerary

Use one session folder for all eight units.

| Unit and action | What you'll learn | What to look for |
|---|---|---|
| <a name="client-and-source"></a>[1 · Preview the run](workshop/01-local-workspace.md) | How to estimate work | Matching plan fingerprints and six stages |
| <a name="configure-a-reader-owned-allocation"></a>[2 · Connect accounts](workshop/03-provider-accounts.md) | What each service provides | Correct workspace, visible Secret, model access and project name |
| <a name="5-fill-in-the-reader-json"></a>[3 · Set a budget](workshop/04-profile-and-allocation.md) | What the plan covers | Valid plan, inputs still missing |
| <a name="create-storage-and-prepare-the-model-and-data"></a>[4 · Prepare inputs](workshop/05-prepare-assets.md) | How to identify the model and data | File list shows Llama and four question sets |
| <a name="bind-actual-inputs-preflight-then-launch"></a>[5 · Check readiness](workshop/06-bind-and-preflight.md) | Why files need remote checks | Remote check shows `completed` and `passed` |
| [6 · Launch once](workshop/07-launch-and-monitor.md) | How to track progress | Six stages completed or a failure recorded |
| <a name="find-your-outputs-and-interpret-the-result"></a>[7 · Read results](workshop/08-collect-and-verify.md) | How to verify a fresh evaluation | Matching checkpoint fingerprints and different worker IDs |
| <a name="stop-and-recover-within-ownership"></a>[8 · Review resources](workshop/09-recover-and-retain.md) | What persists after workers stop | Worker states and a storage review date |

**If the Unit 6 run fails**, continue to Unit 7 for partial evidence. If submission is uncertain, [check existing work](workshop/09-recover-and-retain.md#if-a-check-or-submission-fails). Never relaunch to check progress.

### Optional local rehearsal

<a name="try-a-plan-without-an-account"></a>[Practice without an account](workshop/02-practice-plan.md) reuses your Unit 1 plan to predict the workload and try another task. Or go straight to Unit 2.

<a name="what-a-completed-workshop-gives-you"></a>

## How the agent learns

In [this teaching example](learning/02-follow-one-calculator-task.md), the calculator returns `36` for `(7+5)*3`. A **verifier** checks the model's final answer against a separate answer key.

| Calculator result | Final answer | Reward |
|---|---|---|
| 36 | 36 | 1 |
| 36 | 35 | 0 |

Reinforcement learning uses rewards to adjust the model's choices. The calculator and verifier stay fixed. The two methods use different comparisons.

- **GRPO** (group relative policy optimization) compares each reward with the average of four attempts at the same question. Four equal rewards give no relative signal.
- **PPO-MC** (proximal policy optimization with Monte Carlo returns) trains a second model, the **critic**, to predict the final reward from the conversation so far. It compares the actual reward with that prediction.

### What you'll run

Both methods start from the same pretrained model.

| Stage | What happens | Attempts |
|---|---|---:|
| Baseline | Score the starting model on 64 evaluation questions. | 64 |
| Training | Each of two updates schedules eight questions from a pool of 256 training questions, with four attempts each. | 64 |
| Checkpoint evaluation | A fresh worker loads the saved model state (the **checkpoint**) and scores the same 64 questions. | 64 |

That's 192 attempts per method and **384 attempts across six stages**.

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
| 6 | Launch starts the CPU supervisor. GPU work starts with baseline evaluation, before training. |
| 7 and 8 | Downloads may incur transfer charges. Storage charges can continue after workers stop. Nothing expires automatically on the review date. |

### December 13, 2026 example

The [Modal workshop qualification](READER_QUALIFICATION_2026-12-13.md) covered two historical allocations under one **$40** ceiling.

- Building and installing FlashAttention, a training library, took **about 51 minutes** on the first allocation with normal caching. That allocation failed CPU preflight.
- On the second allocation, the supervisor ran for **about 46 minutes**. Its six-stage app accounted for **$4.96** of the **$5.75** posted across both allocations before credits at 04:14 UTC.

Allow about 50 minutes for Unit 6, plus setup, builds, queues and investigation. Posted charges can change. Your costs and times may differ.

## Where the work happens

Your local client submits preparation, then preflight. After preflight passes, launch the **supervisor** to schedule GPU workers and track progress.

```mermaid
flowchart TD
    C["Local Python client"] -->|"Prepare and check"| P["Modal CPU workers<br/>Preparation and preflight"]
    C -->|"Launch"| S["Modal CPU supervisor"]
    S -->|"One stage at a time"| G["Modal H100 GPU workers<br/>One per stage"]
    P <-->|Files and checks| V[("Persistent Modal Volume")]
    G <-->|Inputs and outputs| V
    G -->|"Stage metrics"| W["W&B"]
    V -->|"Client downloads selected files"| L["Local evidence"]
```

The **Volume** stores prepared inputs and keeps checkpoint tensors (model and optimizer data) on Modal. Your client downloads selected metadata, checkpoint inventories, logs and traces of individual attempts.

### From one question to a training update

The **agent harness** runs the calculator when requested and adds the result to the next model request. Agent Lightning routes requests to **vLLM**, which generates replies using the current weights. This is **inference**.

```mermaid
flowchart TD
    Q["Training question"] --> H["Agent harness"]
    H <-->|Expression and result| T["Calculator tool"]
    H <-->|Requests and replies| A["Agent Lightning gateway<br/>Record model calls"]
    A <--> I["vLLM inference"]
    H -->|"Final answer"| F["Independent verifier"]
    F -->|"Harness posts reward 0 or 1"| A
    A -->|"Calls linked to rewards"| B["Collect 32 attempts<br/>8 questions × 4 each"]
    B -->|"One training update"| R["VERL with the lab's<br/>GRPO or PPO-MC code"]
    R -->|"Updated inference weights"| I
```

Agent Lightning links each attempt's recorded calls to its final reward. **Training waits for all 32 attempts.** A single calculator call triggers no update. VERL runs the lab's training code and refreshes vLLM's weights. Neither evaluation stage updates the model.

<a name="limits-to-understand-before-starting"></a>

## How to tell what changed

**Can all six stages finish and the score fall?** On December 13, GRPO went from 27/64 to 25/64. PPO-MC went from 27/64 to 30/64.

| Question | Evidence to inspect |
|---|---|
| Did the run finish? | Check stage results and [verify the recorded updates](workshop/08-collect-and-verify.md#read-the-optimizer-and-refresh-events). |
| Did the tool result reach the model? | [Trace a request](workshop/08-collect-and-verify.md#follow-one-of-your-actual-agent-interactions) through the calculator result, next model call and posted reward. A posted zero still demonstrates that connection. |
| Was there a training signal? | [Watch your run in W&B](workshop/watch-your-run-in-wandb.md). Check reward variation and gradient size, which measures how sensitive the loss is to weight changes. |
| Did answers improve? | Compare the same questions before training and after reload. Count both gains and losses. |

Unit 7 covers training diagnostics and individual traces. A full comparison is manual. For each method, match baseline and reload traces by `case_id`. Require one scored answer per question on each side.

One short run on reused questions cannot rank the methods or establish improvement on new questions.

Unit 8 restores your terminal session. Checkpoint evaluation reloads weights for scoring. This workshop does not test resuming training from saved optimizer state.

## Configuration and evidence references

- <a name="read-the-effective-recipe"></a>[Training settings](workshop/training-settings.md) · [All 41 profile fields](workshop/reader-profile.md)
- <a name="what-the-reference-workflow-qualifies"></a>[Evidence and build limits](workshop/evidence-reference.md) · [Choose how to inspect an experiment](OBSERVABILITY.md)
- [Concept guide](learning/README.md) · [Local tool exercise](TASK_ADAPTATION.md#run-the-local-checks) · [Behavior analysis](learning/labs/behavior-analysis.md) · [Docent pilot with synthetic traces](workshop/docent-pilot-record.md)
- Earlier runs · [Calculator](READER_QUALIFICATION_2026-11-19.md) · [Asset status](PHASE3_QUALIFICATION_2026-11-24.md)
- [Compare Modal and Tinker](workshop/choose-your-route.md) · [Run on Tinker](workshop/tinker-calculator.md) · [Tinker itinerary](workshop/tinker-calculator.md#itinerary)

### Section shortcuts

- Training · <a name="model-episodes-and-updates"></a>[model, seeds and episodes](workshop/training-settings.md#model-episodes-and-updates) · <a name="how-a-collection-changes-the-weights"></a>[weight updates](workshop/training-settings.md#how-a-collection-changes-the-weights) · <a name="where-the-recipe-runs"></a>[worker and serving settings](workshop/training-settings.md#where-the-recipe-runs) · <a name="predict-the-work-without-a-model"></a>[workload exercise](workshop/02-practice-plan.md#3-predict-the-work-without-a-model)
- Accounts · <a name="1-select-a-modal-workspace-and-environment"></a>[Modal](workshop/03-provider-accounts.md#1-select-a-modal-workspace-and-environment) · <a name="2-obtain-hugging-face-access-to-the-pinned-model"></a>[Hugging Face](workshop/03-provider-accounts.md#2-obtain-hugging-face-access-to-the-pinned-model) · <a name="3-select-a-wb-project-and-create-a-wb-api-key"></a>[W&B](workshop/03-provider-accounts.md#3-select-a-wb-project-and-create-a-wb-api-key) · <a name="4-create-the-secret-in-the-exact-modal-environment"></a>[Secret](workshop/03-provider-accounts.md#4-create-the-secret-in-the-exact-modal-environment)
- Run · <a name="6-review-the-allocation-before-the-first-submission"></a>[budget](workshop/04-profile-and-allocation.md#2-check-what-you-can-fund) · <a name="make-the-real-preparation-plan-locally"></a>[preparation plan](workshop/04-profile-and-allocation.md#3-bind-those-choices-to-the-clean-source) · <a name="if-a-check-or-submission-fails"></a>[failure diagnosis](workshop/09-recover-and-retain.md#if-a-check-or-submission-fails) · <a name="resume-from-another-terminal"></a>[terminal recovery](workshop/09-recover-and-retain.md#restore-the-local-session)
- Evidence · <a name="prepared-inputs-and-worker-identities"></a>[prepared inputs and worker identities](workshop/evidence-reference.md#prepared-inputs-and-worker-identities) · <a name="reading-the-collected-metrics"></a>[collected metrics](workshop/evidence-reference.md#reading-the-collected-metrics) · <a name="historical-matching-build-limits-and-next-seams"></a>[historical matching and build limits](workshop/evidence-reference.md#historical-matching-build-limits-and-next-seams)

**[Start Unit 1](workshop/01-local-workspace.md)**
