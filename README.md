<a name="agent-lightning-grpo-and-ppo-mc"></a>

# Train a tool-using agent with reinforcement learning

How does a language model learn to use a tool, read its response and produce a correct answer?

In this hands-on lab you train a language model to solve math word problems with a calculator. You follow the agent as it requests a calculation, receives the result and earns a reward for its final answer. You train two copies of the same starting model, each with a different reinforcement learning method. The model’s **policy** gives the probability of each possible next token.

- **GRPO** (group relative policy optimization) compares several attempts at the same question to decide which actions to reinforce.
- **PPO-MC** (proximal policy optimization with Monte Carlo returns) trains a second model, called a critic, to predict how much reward to expect.

You can run the lab on Modal or Tinker without a local GPU.

> This is an independent educational project. It is not an official resource from Microsoft, Modal, Tinker or any other provider it uses.

## What you will do

1. **Measure the starting point.** Score the starting pretrained model on 64 evaluation questions.
2. **Train.** The agent makes four attempts at each of eight questions. The trainer uses those 32 attempts to update the model. Repeat once with a new batch.
3. **Measure again.** Reload each saved policy for independent evaluation on the same 64 questions. Only the Modal run verified that a separate physical worker loaded the policy.
4. **Read what changed.** Compare answers question by question, follow one tool call from request to reward, and read the training metrics.

You do this once for GRPO and once for PPO-MC.

<a name="run-the-workshop-in-your-own-environment"></a>

## Choose where to run

| | Run on Modal | Run on Tinker |
|---|---|---|
| **What you operate** | The full open-source training stack (Agent Lightning, VERL, vLLM) on one H100 GPU in your own Modal workspace | A hosted training API, driven from a CPU-only client on your computer |
| **Model** | Llama 3.2 3B Instruct, dense training | Qwen3.5-4B, rank-8 LoRA adapter |
| **Accounts you need** | Modal, Hugging Face access to the gated Llama model, Weights & Biases | Tinker |
| **Choose it to learn** | GPU images, storage, checkpoints and model serving alongside both methods | The agent loop, advantages and losses without operating GPUs |
| **Author's run on December 13, 2026** | 46 minutes of supervisor time for six GPU stages. $5.75 posted. [Report](docs/READER_QUALIFICATION_2026-12-13.md#measured-stage-outcomes) | About $0.86 estimated. [Report](docs/TINKER_QUALIFICATION_2026-12-13.md) |
| **Start here** | **[Run on Modal](docs/READER_TRAINING.md)** | **[Run on Tinker](docs/workshop/tinker-calculator.md)** |

Both routes run both methods. If you are unsure, read [Compare Modal and Tinker](docs/workshop/choose-your-route.md).

**What those figures cover.** The Modal amount is posted usage before credits for a failed first attempt plus the successful run, under a $40 ceiling. The first setup also included a 51-minute library build. The Tinker estimate uses recorded token counts at list prices before credits. The invoice can differ. Neither is a quote. Set your own ceiling before you start.

> **Tinker account limit.** The short Tinker workshop requires eligible credits to cover the run. Accounts funded only by a payment card are not supported yet. Read [Tinker accounts and budgets](docs/workshop/tinker-accounts-and-budgets.md) before you begin.

<a name="credential-free-offline-quick-start"></a>

## Get the code

```bash
git clone https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo.git
cd agent-lightning-grpo-ppo
```

Install your chosen client in this folder or try the [exercises you can run without an account](docs/learning/README.md#exercises-you-can-run-without-an-account). Most need only Python 3.12. Each page lists any extras.

## Results from the author's runs

| Run | GRPO | PPO-MC | Source |
|---|---|---|---|
| Modal, 2 updates (the workshop) | 27/64 → 25/64 | 27/64 → 30/64 | [Report](docs/READER_QUALIFICATION_2026-12-13.md#measured-stage-outcomes) |
| Tinker, 2 updates (the workshop) | 51/64 → 55/64 | 51/64 → 53/64 | [Report](docs/TINKER_QUALIFICATION_2026-12-13.md) |
| Modal, 20 updates, mean of three seeds | 41.7% → 52.1% | 40.1% → 51.0% | [Chapter 7](docs/learning/07-read-the-experiment-results.md#preserve-every-baseline-and-paired-outcome) |
| Tinker, 20 updates, one seed | 51/64 → 56/64 | 51/64 → 52/64 | [Results](docs/TINKER_SEED101_RESULTS_2026-12-14.md) |

Each pair is the score before training and the score of the saved model after training. These are small runs on a reused set of 64 questions, with a different model on each provider. They do not rank the two methods or the two providers. [Limitations](docs/workshop/choose-your-route.md#limitations-to-understand-before-running)

> **Why did one score go down?** A training run can finish without error and still produce a model that scores lower. In that Modal run, only 1 of 16 GRPO groups had a mix of rewards. That alone cannot explain the score drop. In the lab you check whether your run had a learning signal, how the optimizer responded and which answers changed. Start with [Launch training and watch it](docs/workshop/07-launch-and-monitor.md).

## Learn to inspect agent behavior

A score tells you how often the agent was right. It does not tell you what the agent did.

- [Choose how to inspect an experiment](docs/OBSERVABILITY.md). Choose among transcripts, question-by-question scores, W&B metrics and Docent.
- [From reward to behavior](docs/learning/labs/behavior-analysis.md). Read agent transcripts and see why two attempts with the same reward can fail in different ways. Runs locally with Python 3.12.
- [Investigate with Docent](docs/learning/labs/docent.md). Optional. Prepare transcripts for a hosted behavior analysis.

The last two exercises use 14 authored example transcripts. They do not import your own run. To open a transcript from your own Modal run, see [Follow one of your actual agent interactions](docs/workshop/08-collect-and-verify.md#follow-one-of-your-actual-agent-interactions).

## Learn the concepts

The [eight-chapter guide](docs/learning/README.md) follows one calculator answer from the agent's request to a model update. Read it before, during or after your run.

1. [Why train through the real agent harness?](docs/learning/01-agent-training-and-frameworks.md)
2. [Follow one calculator task](docs/learning/02-follow-one-calculator-task.md)
3. [Trajectories, tokens and fragments](docs/learning/03-trajectories-tokens-and-fragments.md)
4. [GRPO step by step](docs/learning/04-grpo-step-by-step.md)
5. [PPO-MC step by step](docs/learning/05-ppo-mc-step-by-step.md)
6. [One complete training update](docs/learning/06-one-complete-training-update.md)
7. [Read the experiment results](docs/learning/07-read-the-experiment-results.md)
8. [Run and adapt an agent-training workflow](docs/learning/08-reproduce-and-operate.md)

Unfamiliar term? See the [glossary](docs/learning/glossary.md).

<a name="explore-learning-over-20-updates"></a>

## Go further

- [Study what changes over 20 updates](docs/workshop/tinker-learning-study.md). Work through a completed 20-update run on your own computer. Running it on your own account is not supported yet.
- [Adapt the agent to a different tool](docs/TASK_ADAPTATION.md). Replace the calculator with an asset-status lookup and a new scorer.
- [See a score that hides a regression](docs/learning/07-read-the-experiment-results.md#recovery-readiness-on-the-same-24-cases). On a harder task, the score rose from 9/24 to 12/24 while the trained agent chose `not_ready` on all 24 cases.
- [Practice without an account](docs/workshop/02-practice-plan.md). Optional. Plan a run and predict its workload before you spend anything.

<a name="what-happened-on-the-recovery-task"></a>
<a name="current-project-direction"></a>
<a name="completed-exploratory-comparison"></a>
<a name="publication-and-execution-boundaries"></a>
<a name="historical-operations-and-retained-records"></a>
<a name="1-inspect-the-published-result-without-cloud-access"></a>
<a name="2-local-client-setup"></a>
<a name="3-accounts-and-runtime-boundaries"></a>
<a name="4-reproducibility-levels-and-limits"></a>
<a name="5-prepare-on-modal-then-pass-the-smoke-checks"></a>
<a name="6-persistence-and-remaining-work"></a>
<a name="7-navigation"></a>

## Project records

The run reports, verification records and history of this project live outside the learning path.

- [Project history](docs/PROJECT_HISTORY.md)
- [Project plan](docs/PROJECT_PLAN.md) and [current handoff](docs/PROJECT_CONTINUATION.md) for contributors
- [Evidence index](evidence/README.md) and [source map](docs/learning/source-map.md)

## License

Original code is [MIT](LICENSE). Original prose and figures are [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Third-party code, models and datasets keep their own terms. See [license scope](LICENSING.md) and the [rights inventory](docs/THIRD_PARTY_RIGHTS.md).
