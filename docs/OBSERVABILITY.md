# Choose how to inspect an agent experiment

Start with the question you want to answer. A reward curve describes outcomes over time; a transcript shows what the agent requested and observed; a behavioral annotation adds an interpretation that needs supporting evidence. This guide connects those views for both the [Modal and Tinker routes](workshop/choose-your-route.md).

You can learn the complete inspection procedure with the committed local examples. W&B is useful for experiment histories, and Docent is an optional next step for a repeatable behavioral investigation. You do not need to install every tool or run another training job to begin.

## Begin with a transcript and a prediction

From the repository root, use Python 3.12 and the standard library:

```bash
python3 -m tutorials.behavior_analysis inspect trace-004
python3 -m tutorials.behavior_analysis rewards --group anchors
python3 -m tutorials.behavior_analysis compare
```

First predict whether the agent recovered from the reported error. Then compare your interpretation with its reward. The anchor group has rewards `[0, 0, 0, 1]`. The paired example gives both illustrative variants 2/4 correct answers, while one case improves and another regresses. These are original synthetic teaching traces, not new model results.

Complete the [local behavioral-analysis lesson](learning/labs/behavior-analysis.md) to annotate messages, check an explanation and propose one controlled follow-up. Its manual worksheet is the starting point for the optional automated analysis. Both providers share this method; the available evidence and account requirements differ.

## Match the question to the evidence

| Your question | Start here | What it can establish |
|---|---|---|
| Did the model request the right calculation, and what did the tool return? | Numbered transcript or the route's local trace inspector | Visible actions, observations and their order. A successful tool call is separate from a successful final answer. |
| Which questions improved or regressed? | A deterministic join of baseline and later outcomes by task ID | Paired changes with an explicit denominator. Inspect the corresponding traces to investigate how behavior differed. |
| Did training run, and did evaluation use the saved policy? | Optimizer, refresh, checkpoint and independent-evaluation receipts | Recorded operations and policy identities. These do not by themselves establish useful learning. |
| How did reward, losses or critic errors change across updates? | Local metrics and verified W&B histories | The numerical history for the recorded run. A curve does not identify the cause of a change. |
| Did the agent recover after a tool error across this collection? | A fixed manual rubric, followed optionally by a Docent Reading step | Evidence-based labels to inspect and compare. Model judgments remain claims that can be wrong. |
| Does an annotation really follow from the trace? | Its cited messages and a separate human reference | Agreement, disagreement, unsupported citations and missing evidence. A citation's existence does not prove that it supports a claim. |
| Did the proposed fix improve the agent? | A controlled follow-up experiment with fixed evaluation rules | Evidence about the intervention. Revising an analysis rubric alone is not an RL update. |

Use a deterministic check for arithmetic and counts. Use manual or model-assisted reading when the question requires interpreting a sequence. Docent's [Analysis Plans](https://docs.transluce.org/analysis/analysis-plans) combine deterministic DQL queries with language-model Reading steps; keep that distinction visible in your report.

## Keep experiment tracking and behavioral analysis connected

Where a route enables W&B, it hosts the training and evaluation history alongside retained local records. The current routes connect to it differently:

| Route | Existing tracking behavior | Reader action |
|---|---|---|
| Modal short workshop | Stage metrics are sent to the writable W&B project configured for the allocation. W&B credentials are part of this route's setup. | Match stage IDs to the plan and inspect local collected records. Collection verifies local logging evidence. Independent hosted-history readback is a separate check. [Watch your run in W&B](workshop/watch-your-run-in-wandb.md) or follow [Unit 7](workshop/08-collect-and-verify.md#3-decide-what-the-result-establishes). |
| Tinker short workshop | The client retains local JSONL journals and result files. W&B is not required and the short runner does not automatically upload its history. | Use the [episode inspector](workshop/tinker-calculator.md#7-read-the-paired-result-and-trace-one-episode). The learning-study guide explains retrospective import and separately approved synchronization. |
| Tinker learning study | The durable local journal supplies an optional W&B synchronization package. The completed seed-101 histories passed hosted readback. | Preview locally before upload and follow the [existing synchronization procedure](workshop/tinker-learning-study.md#collect-and-compare-the-terminal-policies). The current hosted study fixes the original lab account and W&B destination; new learner destinations remain an implementation gap. |

W&B synchronization does not resume training. Keep the model's saved state, the journal and the upload cursor distinct. Docent analysis also operates after trace collection; it does not change the sampler, optimizer, reward or accounting ledger.

[Weave](https://docs.coreweave.com/products/wandb/weave) supports agent tracing and evaluation, including model judges, so its capabilities overlap with this investigation. This lesson does not require a migration. The historical Modal recorder has [optional Weave hooks](../experiment/observed_runtime.py); this addition does not provide or qualify a new shared Weave integration for both routes. Choose the tool that helps answer the question while preserving an inspectable local record.

## Inspect the records you already have

For a new learner, the committed examples above are sufficient. For your own completed run, restore the environment and paths from its workshop before using its inspector.

**Modal:** [Unit 7's actual-interaction exercise](workshop/08-collect-and-verify.md#follow-one-of-your-actual-agent-interactions) checks a collected trace hash and prints the linked model action, tool result, model continuation and scored episode. Use the previously collected files. Its earlier `reader collect` step reads provider storage and is a separate operation. Modal trace rows are nested spans written when operations finish. Concatenating file rows is not a chronological transcript.

**Tinker short workshop:** with `PY` and `ATTEMPT` set as in [Step 7](workshop/tinker-calculator.md#7-read-the-paired-result-and-trace-one-episode), the existing command reads a retained attempt:

```bash
"$PY" -m companion.inspect_episode "$ATTEMPT"
```

**Tinker learning study:** with the existing `PLAN`, `RUN` and output directory `S` from that lesson, inspect a training snapshot and prepare a tracking preview locally:

```bash
python3 -m companion.study_tracking trajectory --plan "$PLAN" --run-dir "$RUN" --position early
python3 -m companion.study_tracking preview --plan "$PLAN" --run-dir "$RUN" --output "$S/diagnostic.json"
```

These commands need the retained run files; a fresh clone does not include the private journals. The study inspector selects a training episode and exposes inputs and fragment summaries. It is not a complete paired-development transcript exporter. The [current source](../companion/study_tracking.py) and [workshop](workshop/tinker-learning-study.md#read-a-trajectory-and-a-critic-prediction) define what is returned.

## Prepare the optional Docent exercise

Docent helps you apply one behavior question across runs and inspect the messages behind each explanation. The lesson's [data-flow diagram](learning/labs/docent.md#where-docent-fits-in-this-lab) shows how the local fixtures, hosted collection, analysis model and learner review connect, with a short note on what is shared.

After the manual lesson, prepare the same fourteen authored traces for Docent. This first step runs locally without a Docent account, SDK installation or network access:

```bash
DOCENT_WORK="$PWD/.local/docent-behavior-pilot"
python3 -m tutorials.docent_analysis prepare --out "$DOCENT_WORK"
python3 -m tutorials.docent_analysis verify --bundle "$DOCENT_WORK"
```

Inspect the verified bundle and keep this directory for the [Docent lesson](learning/labs/docent.md) and its later receipts. The bundle keeps behavior inputs separate from stored outcomes and human labels, preserves source message identities and records the analysis configuration. The optional SDK environment lives under [analysis/docent](../analysis/docent/) so analysis dependencies do not enter the training environments.

The [hosted pilot](workshop/docent-pilot-record.md) verified the fourteen synthetic imports, exact DQL selection and one recovery Reading. The worked disagreement shows how a valid citation can accompany a wrong explanation. The [validation handoff](workshop/docent-live-validation.md) gives the import and recovery checks.

The provided Docent exercise uses synthetic fixtures. It does not automatically import a Modal allocation, Tinker journal or W&B run. A future authentic case study needs a verified adapter and complete, authorized source interactions. Retained local traces can be analyzed after training ends; new sampling is unnecessary merely to populate this lesson.

## Preserve what each record actually establishes

| Available source | Useful for | Boundary to retain |
|---|---|---|
| [Fourteen authored fixtures](../examples/behavior_analysis/synthetic_v1/) | Learning annotation, recovery, pairing and judge review | Synthetic origin; thirteen complete traces and one deliberately incomplete record. They are not a population sample. |
| [Published short Tinker episode records](../evidence/tinker-calculator-20261213/) | Inspecting selected real questions, histories, tool observations and training fragments | Selected teaching records, not every evaluation trajectory. Extracted answers are distinct from raw final responses. |
| [Seed-101 public summary](../evidence/tinker-seed101-20261214/results.json) | Reproducing curves, paired outcomes and selected episode summaries | Some excerpts omit the original question. They cannot explain all regressions or reconstruct complete conversations. |
| Your collected Modal traces or retained Tinker journals | An authentic investigation tied to a particular execution | Verify completeness, chronology, task and policy identity before interpreting or exporting. Those private records are not automatically part of this public lesson. |

Keep source hashes, task IDs, run and phase, model/checkpoint identity where known, message and tool-call IDs, completeness, and the original outcomes. Preserve unknown fields as unknown. Keep human labels and recorded rewards out of the behavioral judge's inputs unless the question explicitly requires them. A later join can relate fixed judgments to outcomes without altering the original score.

For a before/after case comparison, confirm that the same task appears exactly once on each side and that both transcripts belong to the claimed policies. Different Modal and Tinker models and recipes prevent a causal provider comparison even if their traces use a common display format. Use development evidence for exploration and keep the study's final panel closed.

Finish with a short report: one observation, cited evidence, a hypothesis and alternative, one proposed change, fixed factors, and a result that would weaken the hypothesis. The [local lesson's investigation template](learning/labs/behavior-analysis.md#part-3-choose-one-controlled-next-experiment) provides the structure. Continue with the [Docent exercise](learning/labs/docent.md) only when repeating that investigation benefits from a hosted analysis tool.
