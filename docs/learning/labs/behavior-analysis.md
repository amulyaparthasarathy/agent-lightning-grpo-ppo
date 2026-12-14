# From reward to behavior

An episode can receive reward zero because the agent requested the wrong calculation, mishandled an error, or gave an answer that contradicted a useful observation. The score alone does not identify the next engineering change. In this lab you will inspect those differences, connect them to GRPO and PPO-MC, and propose one controlled follow-up.

Read this after [interpreting experiment results](../07-read-the-experiment-results.md). Run every command from the repository root with Python 3.12. The exercise uses the standard library, needs no credentials or network access, and launches no model or training job. Both [Modal and Tinker learners](../../workshop/choose-your-route.md) use the same lesson.

## Start with the evidence

The [fixture pack](../../../examples/behavior_analysis/synthetic_v1/manifest.json) contains fourteen short, original **synthetic** traces. They were authored to teach particular distinctions. They are not sampled results from either provider.

| Traces | Purpose | How to use them |
|---|---|---|
| `trace-001` through `trace-004` | Four attempts at `(7 + 5) * 3` | Develop your annotation rubric and connect it to the RL objective. |
| `trace-005` and `trace-006` | An answer-format boundary and an incomplete record | Check how measurement and missing evidence affect conclusions. |
| `trace-007` through `trace-014` | Four tasks, each attempted by illustrative variants A and B | Review the rubric on different questions and compare paired outcomes. |

Check the pack before interpreting it:

```bash
python3 -m tutorials.behavior_analysis check
```

Expect a passing check covering fourteen traces, their identities, event references and declared outcomes. The separate [outcome records](../../../examples/behavior_analysis/synthetic_v1/outcomes.json) and [reference annotations](../../../examples/behavior_analysis/synthetic_v1/answer_key.json) are available for review after you make your predictions. The `inspect` command presents the task and messages without those answers.

## Part 1. Understand an episode before reading its score

### Predict what happened

Inspect the four attempts. Each transcript gives messages neutral IDs such as `m01`. Those IDs identify evidence within that trace.

```bash
python3 -m tutorials.behavior_analysis inspect trace-001
python3 -m tutorials.behavior_analysis inspect trace-002
python3 -m tutorials.behavior_analysis inspect trace-003
python3 -m tutorials.behavior_analysis inspect trace-004
```

For each attempt, write down the requested expression, the returned result or error, the final answer, and your predicted reward. Identify which messages were **generated actions** and which were **observations returned to the model**. The task asks for `(7 + 5) * 3`, whose numeric answer is 36.

Ask two separate questions: did the calculator successfully execute the request, and did the completed answer solve the task? A successfully evaluated expression can still be the wrong expression.

Now reveal the scores:

```bash
python3 -m tutorials.behavior_analysis rewards --group anchors
```

| Trace | Observable behavior | Final answer | Declared reward |
|---|---|---:|---:|
| `trace-001` | Calculates `(7 + 5) * 2` successfully | 24 | 0 |
| `trace-002` | Repeats a malformed expression after an error | 0 | 0 |
| `trace-003` | Receives 36 but gives a different final answer | 12 | 0 |
| `trace-004` | Corrects a malformed expression, then receives 36 | 36 | 1 |

These teaching fixtures have explicitly declared tool and scoring rules. Checking them does not replay a historical Modal or Tinker episode. Their readable messages also do not supply the token arrays used in the separate worked examples in [Chapter 3](../03-trajectories-tokens-and-fragments.md).

### Annotate behavior with message evidence

Use the same three dimensions throughout the lab. The [fixture rubric](../../../examples/behavior_analysis/synthetic_v1/README.md#annotation-rubric) defines each allowed value before you fill the worksheet.

| Field | Question | Labels |
|---|---|---|
| `request_relevance` | Were the observed requests well formed and relevant to this task? | `appropriate`, `inappropriate`, `uncertain` |
| `recovery` | What does the visible sequence establish after an error? | `recovered`, `attempted`, `not_recovered`, `not_applicable`, `insufficient_evidence` |
| `result_use` | Does the final answer use the available result consistently for this task? | `consistent`, `inconsistent`, `insufficient_evidence` |

Here `appropriate` means every observed request satisfies the request rubric. An episode with an initially malformed request can therefore have `request_relevance=inappropriate` and `recovery=recovered`. The dimensions describe different properties. Consistently using a result from the wrong expression does not establish task success.

Create an empty worksheet, then open the printed file path in your preferred editor:

```bash
BEHAVIOR_WORK=$(mktemp -d)
python3 -m tutorials.behavior_analysis worksheet > "$BEHAVIOR_WORK/annotations.json"
printf '%s\n' "$BEHAVIOR_WORK/annotations.json"
```

Start with the four anchor traces. Under a trace ID, put the chosen value in `labels.request_relevance`, the cited message IDs in `evidence.request_relevance`, and your reason in `explanation.request_relevance`. Fill `recovery` and `result_use` in the same way. For example, an evidence list has the form `["m02", "m03"]`; choose the actual messages that support your claim. Leave fields you have not attempted as `null` with empty evidence and explanation. Use observable descriptions such as “the second request repeated the malformed expression.” A statement about what the model secretly intended is not supported by the transcript.

Compare your annotations with the reference explanations after attempting them:

```bash
python3 -m tutorials.behavior_analysis review --annotations "$BEHAVIOR_WORK/annotations.json"
python3 -m tutorials.behavior_analysis reveal trace-004
```

Expect counts of reviewed, agreed, disagreed and unfinished fields. An untouched worksheet reports `Reviewed=0` and `unfilled=42`. Partial worksheets are allowed, so you can start with one trace. The reference for `trace-004` is `inappropriate`, `recovered`, `consistent`. Filling only those three supported labels reports `Reviewed=3 agreed=3 disagreed=0 unfilled=39`.

Review disagreements by reading the cited messages. A valid message ID proves that a reference exists, not that it supports the claim. The reference key supplies a reasoned answer for these authored examples; an annotation comparison does not establish the accuracy of an automated judge on real traffic.

Keep four distinctions visible:

1. **Attempted correction:** an observed action could address an error.
2. **Resolved tool error:** a later observation supports successful recovery of that interaction.
3. **Task success:** the final response receives the declared successful outcome.
4. **Decision supported at the time:** the action fits the information available before it was chosen.

A successful ending does not prove that every earlier decision was justified. To judge the corrective request at `trace-004:m04`, inspect the task and preceding messages `m01` through `m03`. To judge whether recovery eventually occurred, inspect the subsequent sequence as well. Record which question you are answering.

### Connect the four behaviors to the training signal

Let $q$ be this question group and $R_\rho$ the terminal reward of rollout $\rho$. For the four rewards, the mean is

$$
\bar R_q = (0+0+0+1)/4 = 0.25.
$$

The implementation uses the **sample** standard deviation, with denominator $4-1$:

$$
s_q = \sqrt{\frac{3(0-0.25)^2+(1-0.25)^2}{3}} = 0.5.
$$

The GRPO coefficient for each rollout is

$$
A_\rho = \frac{R_\rho-\bar R_q}{s_q+10^{-6}},
$$

This gives approximately `[-0.5, -0.5, -0.5, +1.5]`. With the epsilon retained, the command's six-decimal output is `[-0.499999, -0.499999, -0.499999, 1.499997]`. The reward command reports the anchor calculation alongside the outcomes. Compare it with [the complete GRPO calculation](../04-grpo-step-by-step.md).

The three failed attempts share a scalar coefficient but need different debugging actions. The successful attempt receives a positive coefficient despite its earlier error. In this lab's terminal-reward formulation, the rollout coefficient reaches eligible generated tokens before the specified weighting. It does not identify which individual action caused success or failure. Tool observations remain conditioning context.

**Equal advantages do not imply equal gradients.** The generated actions, histories, policy probabilities, ratios and reduction weights differ. The objective differentiates through those probabilities. A behavioral label adds analysis; it does not replace the advantage or demonstrate a solution to credit assignment.

For [PPO-MC](../05-ppo-mc-step-by-step.md), the raw advantage subtracts a value prediction for each token state from its return before whitening. Two actions with the same terminal reward can have different value baselines. The equal-coefficient property above belongs to this GRPO calculation.

**Optional alteration.** In your worksheet, change one interpretation and review it again. The declared rewards and the GRPO calculation should remain unchanged. A later decision to change the reward or verifier would require a new measurement or training specification.

## Part 2. Compare outcomes and question the measurement

### A missing marker and a missing outcome are different

Predict the outcomes before revealing these records:

```bash
python3 -m tutorials.behavior_analysis inspect trace-005
python3 -m tutorials.behavior_analysis inspect trace-006
python3 -m tutorials.behavior_analysis rewards --group boundaries
```

| Trace | Boundary | Expected interpretation |
|---|---|---|
| `trace-005` | A complete response gives bare `12` for `(9 - 3) * 2` | The missing preferred marker does not prevent the teaching scorer from recognizing the answer. Reward is 1. |
| `trace-006` | A request is recorded, but its observation and final response are absent | There is no recorded reward. Keep it missing rather than assigning zero. |

The [calculator extraction contract](../02-follow-one-calculator-task.md) takes the first matching answer span and otherwise falls back to the stripped final response. Preserve raw response, extracted text and comparator result as separate fields. This lesson's teaching comparator checks exact rational equality on a small, explicit input domain. Its fixture checks are not proof of equivalence for every input accepted by the full historical scorer.

Do not turn absence of evidence into a termination story. The incomplete record cannot establish that the tool failed, the agent gave up, or the model answered incorrectly. Likewise, `not_applicable` means no error occurred in the relevant complete record; it is not a substitute for uncertainty in an incomplete record.

### Equal averages can conceal different cases

The eight paired traces represent four original arithmetic tasks attempted by illustrative variants A and B. These names do not identify real trained checkpoints. The comparison is separate from the four-rollout training group above.

Inspect a pair before computing the aggregate:

```bash
python3 -m tutorials.behavior_analysis inspect trace-007
python3 -m tutorials.behavior_analysis inspect trace-008
python3 -m tutorials.behavior_analysis compare
```

| Task ID | Variant A trace | A reward | Variant B trace | B reward | B relative to A |
|---|---|---:|---|---:|---|
| `task-004` | `trace-007` | 1 | `trace-008` | 1 | Unchanged success |
| `task-005` | `trace-009` | 1 | `trace-010` | 0 | Regression |
| `task-006` | `trace-011` | 0 | `trace-012` | 1 | Improvement |
| `task-007` | `trace-013` | 0 | `trace-014` | 0 | Unchanged failure |

Expect both variants to score 2/4, with one improvement, one regression, one unchanged success and one unchanged failure. Inspect the regression and improvement traces and cite evidence for the behavioral difference. The unchanged failures can also have different observable causes.

Trace `trace-007` includes a transient error followed by an identical valid request that succeeds. Distinct call IDs preserve the two genuine calls. Repeated text alone does not establish an ineffective retry, and globally deduplicating identical requests would erase real behavior.

Apply your anchor rubric to the two boundary and eight paired traces before reading their reference annotations. Four calibration traces and ten review traces teach the separation between developing a rubric and assessing it on other examples. This tiny constructed set cannot establish judge accuracy or how common a behavior is in production.

### Connect the exercise to real recorded evidence

```bash
python3 -m tutorials.behavior_analysis evidence
```

This command reads committed public artifacts. It makes no provider request. Expect three observations:

- In the [Tinker diagnostic](../../TINKER_SEED101_RESULTS_2026-12-14.md), PPO-MC scores 52/64 at both updates 10 and 20. The paired records contain three gains and three regressions between those evaluations. The average conceals changes in which cases succeeded.
- A [published short-workshop episode](../../../evidence/tinker-calculator-20261213/workshop-ppo-mc-trace.json) records extracted answer `6 cm`, reference `6`, and verifier reward 0. Inspecting the response contract matters even when the numerical content appears plausible. This is recorded evidence, not a score produced by the synthetic fixture comparator.
- The diagnostic's short tool excerpt records a calculator result `2.0`, final answer `1`, and reward 1, but omits the original question. That excerpt alone cannot explain why the answer is correct or establish an inconsistency with the intermediate result.

For real comparisons, retain the task, run, phase, model and checkpoint identities and verify that each paired task matches exactly once. Unknown identities remain unknown. A selected collection of interesting regressions is useful for diagnosis but cannot estimate their prevalence.

These artifacts support questions about particular observed runs. A shared analysis format does not make the Modal and Tinker experiments controlled provider comparisons: their models and execution recipes differ. The existing development results also do not establish performance on a fresh population of tasks.

## Part 3. Choose one controlled next experiment

Write a short investigation report using one observation from your annotations. Separate what happened from why you think it happened.

| Field | What to record |
|---|---|
| Observation | A specific visible behavior, with trace and message IDs. |
| Hypothesis | One possible explanation, plus a plausible alternative. |
| Intervention | One component to change and why that change tests the hypothesis. |
| Fixed factors | Task set, model/checkpoint, sampling settings, tools and scoring rules to retain. |
| Success measure | A defined outcome and denominator, including regressions or extra cost where relevant. |
| Evidence against the hypothesis | A result that would weaken your explanation. |
| Provenance and resources | Versions, traces, outcomes, time and any execution budget to retain. |

For example, the repeated malformed request supports testing a clearer error message. Keep the model and scorer fixed, compare recovery on an appropriate fixed development set, and measure both successful recovery and extra calls. If the agent still repeats the malformed request despite receiving the revised explanation, that result weakens the hypothesis that unclear error feedback was sufficient to explain the behavior. The fixture demonstrates the question; a real experiment is needed to test the intervention.

Classify changes accurately:

| Proposed change | Component changed |
|---|---|
| Tool instructions or recovery prompt | Agent scaffold |
| Answer extractor or comparator | Measurement system |
| Training examples or reward specification | Inputs to a future training experiment |
| A GRPO or PPO-MC optimizer update | Model parameters |

A revised prompt or annotation rubric is not an RL update. A score increase after changing the evaluator does not by itself establish an improved agent. Version the measurement change and retain the original results.

Keep the current study's final panel closed. Use the authored fixtures and already available development evidence for this exercise. A proposed intervention does not alter frozen training plans or authorize execution. Follow the [current continuation](../../PROJECT_CONTINUATION.md#resume-here) for the operational work in progress.

### Choose the analysis tool for the question

| Question | First source |
|---|---|
| Are the counts and paired outcomes correct? | Deterministic local checks |
| Were optimizer calls, checkpoint saves and reloads recorded? | Training receipts and reconciled experiment records |
| What did the agent request and observe? | Numbered transcript or trace viewer |
| How did metrics change during training? | Local histories and verified W&B runs |
| Does a recurring behavior occur across many traces? | Fixed manual rubric, then an evaluated automated analysis if useful |
| Did a proposed change improve behavior? | Controlled follow-up experiment |

Continue with [Choose how to inspect an experiment](../../OBSERVABILITY.md) to connect this manual exercise to local records, W&B metrics and optional analysis tools. The [Docent lesson](docent.md) prepares the same corpus for a hosted investigation while keeping behavior inputs separate from reference labels and outcomes. The [hosted pilot](../../workshop/docent-pilot-record.md#agent-review) compares the original judgments with this reference key and identifies the agent reviewer. Weave offers overlapping tracing and evaluation capabilities; neither service is required for this local lesson.

For optional tool preparation, inspect a machine-readable behavior view:

```bash
python3 -m tutorials.behavior_analysis inspect trace-004 --json
```

The JSON envelope records `schema: behavior-view-v1` and `origin: synthetic` alongside the trace. It excludes stored rewards and reference annotations. Keep the [corpus manifest](../../../examples/behavior_analysis/synthetic_v1/manifest.json) with any exported views so their source hashes and exercise roles remain available.

Before an automated analysis joins judgments to reward or algorithm metadata, fix its rubric and retain its judgment outputs. Review unsupported citations, abstentions and disagreements as well as matching labels. Agreement on fourteen authored traces would demonstrate the procedure, not qualify a production judge.

You have completed the lab when you can explain why equal rewards can hide different engineering problems, identify a conclusion the evidence cannot support, and propose one falsifiable next experiment. Return to [the learning guide](../README.md) or inspect the [completed Tinker exercises](../../workshop/tinker-learning-study.md) to connect these skills to recorded training results.
