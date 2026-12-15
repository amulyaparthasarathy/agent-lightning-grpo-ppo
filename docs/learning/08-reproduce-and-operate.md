# 8. Run and adapt an agent-training workflow

**Start by [choosing Modal or Tinker](../workshop/choose-your-route.md).** Both routes have live calculator GRPO and learned-critic PPO-MC evidence. Each workshop takes you from its own client and account setup through baseline evaluation, training, checkpoint saving and independent evaluation. Follow one provider's full itinerary; the Tinker path does not require completing the Modal setup. This chapter connects those operations to the mechanics and historical results you already studied.

| Reader path | Start here | What you take away |
|---|---|---|
| Run on Modal | Follow the [Modal workshop](../READER_TRAINING.md). Unit 1 prepares the client and previews the run. Units 2 to 8 operate your allocation. You can skip the optional practice page. | Operate Agent Lightning, VERL and vLLM on GPU workers, then evaluate a native checkpoint on a fresh worker. |
| Run on Tinker | Follow the [Tinker calculator workshop](../workshop/tinker-calculator.md) from CPU client setup through retained artifacts. | Operate the agent locally, train hosted LoRA actor/critic clients, then evaluate the saved actor from a new interpreter. |
| Learn the mechanics | Run the synthetic example below, then try the [asset harness exercise](../TASK_ADAPTATION.md#run-the-local-checks). | Explain why a split episode keeps its weight and how a tool observation becomes part of the next model input. |
| Inspect a completed experiment | Run the second check below and read the [six measured runs](07-read-the-experiment-results.md#preserve-every-baseline-and-paired-outcome). | Reproduce the published calculation from files in your checkout. |
| Analyze agent behavior | Complete the [local behavior-analysis lab](labs/behavior-analysis.md) with Python 3.12 and the standard library. | Annotate authored traces and propose a controlled follow-up. Its separate public-summary check derives counts from completed Tinker evidence; neither activity runs a model or reconstructs unavailable raw traces. |
| Choose an analysis tool | Follow the [observability guide](../OBSERVABILITY.md), then optionally [prepare the Docent exercise](labs/docent.md#prepare-the-local-bundle). | Connect local trace evidence to experiment metrics and auditable judgments. Prepare offline or inspect the [completed synthetic pilot](../workshop/docent-pilot-record.md). |

## Two credential-free checks

Use a Unix terminal, Python 3.12 and the [repository checkout](../../README.md#credential-free-offline-quick-start). Start in its root, where you can see `experiment/`, `scripts/` and `evidence/`. Both commands use the standard library. Once you have the checkout, neither needs a download, an account or a GPU.

**1. Predict what happens when one attempt is split.** Two synthetic attempts, A and B, have mean token losses of 2 and 8. A is stored first as one row, then as three equal-length rows with means 1, 2 and 3. If each row gets one vote, which attempt gains influence?

```bash
python3 experiment/cpu_accounting_demo.py
```

Read the `unsplit` and `fragmented` sections of the printed JSON.

| Representation | Rows for A, B | Mean over rows | Mean over the two attempts |
|---|---|---:|---:|
| Unsplit | 1, 1 | 5 | 5 |
| Fragmented | 3, 1 | 3.5 | 5 |

A now gets three of four votes in the row mean. Averaging within each attempt first gives A half the total weight in either representation. The numbers in this fixture are supplied token losses. For the masks that determine which positions count, see [Chapter 3](03-trajectories-tokens-and-fragments.md#equal-weight-for-each-real-rollout).

**2. Reproduce a measured result.** Look at the final GRPO scores for seeds 2001, 2002 and 2003 in the [committed results](../../evidence/phase2-r03/per_seed_results.csv). The model solved 36, 30 and 34 of the same 64 development questions. Predict the mean across the three runs using $100(36+30+34)/(3\times64)$ percent. Then run the checker.

```bash
python3 scripts/check_phase2_results.py
```

| Algorithm | Printed mean baseline | Printed mean final |
|---|---:|---:|
| GRPO | 41.666667% | 52.083333% |
| PPO-MC | 40.104167% | 51.041667% |

Expect `PASS: 12 artifact hashes; 24 stage summaries; six runs; three contrasts.` The 24 summaries include six qualification stages. Only the six 20-update study runs enter these means. The checker compares recorded checkpoint identities and worker call IDs. Rehashing the actual model tensors would require checkpoint bytes beyond the public checkout. If a script cannot be found, check your working directory. If a hash or a count fails, inspect the named evidence file against the committed revision before interpreting the numbers. [Checker source](../../scripts/check_phase2_results.py)

**Try one change on paper.** Use only seed 2001. Its final GRPO accuracy is 36/64, or 56.25%. Removing two seeds changes which runs you are describing. Even the three-run mean measures performance on just one reused question panel.

## From a client plan to a served checkpoint

A *plan* records the source revision, task, assets, resources and expected stages for one allocation. A *receipt* records evidence that an operation actually happened. Both workshops use source-bound plans and retain the identity of the policy that produced each collection. Their launchers and resource formats are different; a Modal profile is not a Tinker plan. Predict which receipt would tell you that an independent evaluator used the saved policy.

The following diagram is the **Modal** workflow. It explains why this route needs remote asset preparation, a Volume and a fresh GPU worker.

```mermaid
flowchart TD
    P["Local client writes a reader-owned preparation plan"] --> U["Online setup creates storage and registry"]
    U --> D["Remote CPU prepares model and task data"]
    D --> B["Client binds the returned asset manifest"]
    B --> C["Remote CPU checks the bound inputs and tool"]
    C --> E["GPU worker evaluates the base policy"]
    E --> T["Training worker collects episodes and updates the model"]
    T --> S["Worker saves the native step-two checkpoint"]
    S --> R["Fresh GPU worker loads and evaluates it"]
    R --> L["Client collects receipts and checks the stage identities"]
```

Once your accounts, project and Secret are ready, [reader setup](../workshop/05-prepare-assets.md) creates the storage and registry used by later workers. The Unit 1 preview plan stays on your computer. Setup uses the separate preparation plan from Unit 3. The diagram follows one algorithm through the qualification. Your local terminal sends the requests and reads the evidence. On Modal the harness builds prompts, executes tools and posts rewards. Agent Lightning connects the interaction to the trainer, VERL updates the trainable weights, and vLLM serves the refreshed actor. The two algorithms share this route. PPO-MC also trains and saves a critic. The fresh-worker evaluation receipt ties a complete panel to the saved checkpoint and a different worker. Its optimizer count should be zero. [Chapter 6 reload exercise](06-one-complete-training-update.md#check-that-the-saved-actor-served-the-independent-evaluation)

Follow the [Modal procedure](../READER_TRAINING.md) for its commands and receipts. The [Volume v2 workshop qualification](../READER_QUALIFICATION_2026-12-13.md) observed Volume v2 and completed the six calculator stages, including independent worker reloads. It did not qualify a fully cold build of every parent layer or concurrent GPU writers. The [earlier calculator qualification](../READER_QUALIFICATION_2026-11-19.md#live-gpu-outcomes) remains a separate historical run, with its own scores and earlier storage boundary.

On **Tinker**, the CPU client prepares the public data and tokenizer, checks the account and reserves a bounded batch. It runs the agent's tool loop locally while the service samples the actor and updates the trainable adapters. After each collection it saves role training states and publishes the actor for the next collection. At the end, a new local interpreter loads the final sampler by checkpoint path and evaluates the same panel. Tinker supplies the model service; this route does not create a Modal Volume, image or GPU worker. [Tinker dispatch and reload](../workshop/tinker-calculator.md#6-dispatch-refresh-and-save)

The local Tinker process must remain available during collection. Its hosted receipts identify clients and checkpoints, but do not expose a physical GPU worker identity or immutable served-weight revision. A saved sampler establishes inference reload; a separate training-state checkpoint is required for optimizer recovery. The [recorded PPO-MC recovery](../TINKER_QUALIFICATION_2026-12-13.md#interruption-and-recovery) exercised one such restoration and continuation. Follow the documented reconciliation procedure before retrying an operation whose remote outcome is unknown.

Both completed workshops measure execution and integration on one fixed panel with two actor updates per algorithm. Their model, parameter, renderer and optimizer differences prevent a controlled backend comparison. Neither establishes reliable improvement on fresh questions. Read the [capabilities and limitations](../workshop/choose-your-route.md) alongside each run's paired outcomes.

For a longer worked example, inspect the [completed Tinker diagnostic](../workshop/tinker-learning-study.md#read-the-completed-seed-101-comparison-locally). Its local exercises compare development outcomes over 20 updates and show how mixed-reward groups and critic errors affect interpretation. Hosted study execution currently requires the original lab account; its evidence exercises are available to every reader.

## Change the agent's job

Suppose the question changes from “what is (7+5)*3?” to “what is the backup health of asset-281?” A calculator result needs a numerical answer. An asset lookup returns several facts and the final answer must identify the requested asset and report both status fields. The trainer can still use one terminal reward per completed attempt. The work is in specifying what the agent sees, what the tool accepts and how the harness establishes a trustworthy outcome.

Follow the [calculator-to-asset walkthrough](../TASK_ADAPTATION.md#the-two-workflows). Run the local tool, inspect a scripted continuation and change one answer field. Then decide which attempts belong in a four-member training group. The [asset qualification](../PHASE3_QUALIFICATION_2026-11-24.md) shows what happened with a real model after the harness correction. Both baseline and reload scored 64/64, leaving no measured improvement for training to explain.

Those live asset results belong to the Modal route. The older [Tinker asset companion](../../companion/README.md) is a separate diagnostic with local tests, not a live-qualified replacement for the calculator workshop. Porting another task to Tinker requires its own harness, verifier, collection and checkpoint checks.

**One last check.** A colleague says, “The calculator returned 36, the optimizer ran, and the saved policy reloaded. We taught the model to answer more questions correctly.” Which evidence would you ask for?

Start with the final answer and the verifier’s score for that episode. Then compare the starting and reloaded policies on the same questions. A tool receipt tells you what the model saw. An optimizer receipt tells you that the trainer took a step. A reload receipt identifies the policy that served the evaluation. Only the paired answers tell you which cases improved and which regressed. You can make that comparison with the [calculator seed pairs](07-read-the-experiment-results.md#preserve-every-baseline-and-paired-outcome) or the [recovery transitions](07-read-the-experiment-results.md#follow-the-same-case-through-both-evaluations).

Return to the [learning index](README.md) or use the [source map](source-map.md) to locate the implementation and the original execution evidence.
