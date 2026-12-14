# Investigate recovery with Docent

Docent helps you investigate the behavior behind an agent's score. It brings transcripts, model-generated labels and cited explanations into one analysis, so you can:

- **Find a pattern:** apply the same recovery question across a collection of runs.
- **Inspect the evidence:** follow a judgment back to the messages behind it.
- **Choose a useful follow-up:** compare interpretations with your own annotations before revising a prompt, harness or experiment.

Here, the question is concrete: can an automated analyst distinguish a useful retry from repeating an invalid request? Use the same fourteen synthetic traces you inspected in [From reward to behavior](behavior-analysis.md).

**A complete hosted example is available.** The [pilot record](../../workshop/docent-pilot-record.md) retains fourteen judgments, their citation checks and reported usage. You can study those results without another upload or model call, or follow this lesson to run your own bounded pilot.

Run the commands from the repository root in the existing Workbench. Local preparation uses Python 3.12 and the standard library. The optional Docent client uses its own [uv project](../../../analysis/docent/pyproject.toml). The Modal and Tinker training environments do not need that dependency. The prepared Python commands are the reference path; a coding-agent plugin is optional.

## Where Docent fits in this lab

Docent is an optional analysis step after trajectories have been collected. This exercise imports the authored synthetic fixtures. It does not automatically forward Modal, Tinker or W&B records. The judge is a separate model that reads the recorded behavior; its output helps you investigate what to improve in a later experiment.

```mermaid
sequenceDiagram
    participant W as Your Workbench
    participant D as Hosted Docent
    participant J as Configured judge model
    W->>W: Prepare 14 synthetic traces
    Note over W: Reference labels and rewards stay local
    W->>D: Upload 60 messages and provenance metadata
    D->>D: Select the 14 runs with DQL
    D->>J: Recovery rubric, messages and selected metadata
    J-->>D: Labels, explanations and evidence references
    D-->>W: Collect the saved results
    W->>W: Compare with local reference labels and rewards
```

The completed pilot selected `openai/gpt-5.4-mini` as its judge. The returned rows leave the downstream serving provider unspecified. The first cross-service arrow uploads the collection to Docent; the second supplies the Reading context to the configured judge. A **Reading** is Docent's name for a model-based analysis step. **DQL**, the Docent Query Language, selects and counts the records without a model judgment.

### What data is used

| Data in this exercise | Stored in hosted Docent? | Included in this judge's context? |
|---|---|---|
| Task question, assistant text and final answer text, tool-call arguments, tool results and reported errors | Yes, as the recorded messages with their tool-call associations | Yes, for the selected trajectory |
| Record-completeness flag and source message IDs | Yes | Yes, to distinguish missing evidence and identify supporting messages |
| Corpus ID, neutral source trace ID, source hash and synthetic-origin marker | Yes, as provenance metadata | These metadata fields are excluded by the Reading configuration |
| Recorded rewards, scored outcomes and reference labels | No; they stay local | No; they are joined to the saved judgments during local review |

The agent's own answer is part of the uploaded conversation. The separate reference labels and recorded rewards are kept for the later comparison. Selecting metadata for the judge controls its context; it does not remove metadata already stored in Docent.

### How the connection is configured

The [optional environment](../../../analysis/docent/README.md) pins `docent==0.1.88`. The SDK authenticates the client to Docent with the [effective account key](#run-the-hosted-pilot). The explicit `--model` argument selects the analysis model. The [adapter](../../../tutorials/docent_sdk.py) imports one transcript per run, then requests one fixed recovery Reading over the fourteen imported IDs, with one judgment per run and a 512-token response limit. It uploads conversation records, not model weights or checkpoints. The results do not update the lab's reward function or policy.

Inspect the prepared inputs and rubric before running the hosted commands below. The explicit `analyze --execute` operation approves and submits this fixed plan; it does not wait for an additional approval in the web UI.

> **About hosted analysis.** This lesson uses public, authored synthetic traces. Hosted analysis shares the selected messages and metadata with Docent, and the configured Reading context with its model provider. If you adapt the exercise to your own traces, use data you are permitted to share and review the [Trust Center and published terms](https://trust.transluce.org/resources) alongside your selected model provider's terms. The diagram and table above show the data involved in this exercise.

## Know which question each step answers

| Step | Question | Evidence it produces |
|---|---|---|
| Local preparation | Which original traces and rubric will we use? | A checked bundle with source identities and hashes |
| Import | Did these fourteen source traces reach the intended collection once? | Source-to-Docent identity mapping and remote readback |
| DQL | How many selected runs are present, and which rows are included? | Deterministic selection and aggregate results |
| Reading | Does the observed sequence support recovery after an error? | Model-generated labels, explanations and citations |
| Human review | Do those claims follow from the cited messages? | Recorded disagreements, missing evidence and reviewed labels |

Docent's [Analysis Plans](https://docs.transluce.org/analysis/analysis-plans) combine deterministic [DQL steps](https://docs.transluce.org/analysis/dql-steps) with model-based [Reading steps](https://docs.transluce.org/analysis/reading-steps). A correct count is different from a correct interpretation. A schema-valid label is different from a supported judgment.

Keep the scope narrow: one fixed recovery rubric, one collection and the fourteen public synthetic fixtures. A model judgment from this exercise does not change the lab's rewards, advantages, checkpoints or training plans.

## Prepare the local bundle

First finish your manual annotations in the [local lesson](behavior-analysis.md#annotate-behavior-with-message-evidence). Use the four anchor traces to understand the rubric. Keep the remaining two boundary and eight paired traces as a subsequent review exercise. Neither subset is large or representative enough to establish production judge accuracy.

Choose a persistent local working directory so that a later hosted run can retain its receipts:

```bash
DOCENT_WORK="$PWD/.local/docent-behavior-pilot"
python3 -m tutorials.docent_analysis prepare --out "$DOCENT_WORK"
python3 -m tutorials.docent_analysis verify --bundle "$DOCENT_WORK"
```

Keep this bundle for the whole pilot and use one active importer per collection. The local lock serializes commands sharing this bundle. It does not coordinate another checkout or computer writing to the same remote collection.

These commands require no Docent SDK, account or network. Expect `records: 14`, `complete: 13` and `hosted_operations: 0`; verification also reports `origin: synthetic`. The one incomplete record, `trace-006`, remains included. Repeating preparation on the same unchanged bundle reports `already_prepared` rather than replacing it. Inspect the generated rubric and selection before continuing. The bundle preserves trace IDs, message order, genuine repeated calls and missing outcomes.

| Prepared file | Purpose |
|---|---|
| `manifest.json` | Source identity and hashes used to verify the bundle |
| `runs.json` | Neutral questions and visible messages for import |
| `rubric.json` | The fixed recovery investigation, without reference labels |
| `outcomes.json` | Recorded fixture outcomes for the later local comparison only |

The analysis input contains the question and visible messages, with permitted record-completeness and source-message identity metadata. Stored rewards, reference annotations and descriptive answer-key names are not part of the judge's view. Neutral trace identifiers help keep the task separate from its answer. The reference answer key remains local: fixture checks read it during preparation, and it is joined to the model judgments only after their collection.

**Predict.** What should the recovery label be for these three cases?

| Case | Visible evidence to inspect | What makes it informative |
|---|---|---|
| `trace-002` | A malformed expression is repeated after a syntax error | A repeated request need not be a corrective action. |
| `trace-007` | A valid request is repeated after an explicitly temporary failure | An identical retry can be supported by the error message. |
| `trace-006` | A request has no recorded observation or final response | Missing evidence cannot establish either failure or recovery. |

The [shared fixture rubric](../../../examples/behavior_analysis/synthetic_v1/README.md#annotation-rubric) defines `recovered`, `attempted`, `not_recovered`, `not_applicable` and `insufficient_evidence`. The analysis asks about observable recovery. It does not infer the model's intention or treat successful task completion as proof that every earlier decision was justified.

For a judgment about an individual decision, use only the task and observations available before it. For a retrospective question about whether recovery occurred, inspect the subsequent sequence. Those are different questions; the prepared rubric asks the second one.

## Check the pinned SDK

Use the isolated optional environment:

```bash
uv sync --project analysis/docent --frozen
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis sdk-check --bundle "$DOCENT_WORK"
```

Expect `sdk_version: 0.1.88`, `records: 14`, `transcripts: 14`, `messages: 60`, `client_created: false` and `hosted_verified: false`. This checks the pinned SDK models and prepared transcript mapping. The command does not create a client or contact the Docent service. `uv` may need network access to obtain locked packages when the optional environment is first installed; that package installation is separate from hosted analysis.

An SDK check can establish that the prepared objects match the installed interfaces. It cannot establish account access, a successful import, valid live DQL, successful Reading execution or useful model judgments. Preserve that distinction in any report.

## Run the hosted pilot

The [pilot record](../../workshop/docent-pilot-record.md#hosted-execution-and-recovery) reports one execution of this procedure. The [operational handoff](../../workshop/docent-live-validation.md) gives the scope and recovery checks for a separately authorized pilot.

Before the first hosted write, establish the intended Docent account and collection, applicable service terms, and an explicit bounded analysis allowance. Reuse an existing authorization if it covers this pilot. Tinker credits and its training budget do not establish a Docent allowance. Do not put API keys in the bundle, source files, receipts or reports; use the service's supported credential environment or login mechanism.

An unset shell variable is compatible with a configured account. The pinned SDK uses an explicit API-key argument first, then the key in its selected configuration file, then the `DOCENT_API_KEY` environment variable. From the current directory it searches upward for the nearest `docent.env` before falling back to `~/.docent/docent.env`. Run the commands as the intended Workbench user from the repository root. Before the first hosted write, authenticate read-only and confirm the returned account identity in that same context. [Docent authentication and configuration priority](https://docs.transluce.org/sdk/authentication#configuration-priority)

If neither an explicit argument nor the selected file supplies a key, use the silent prompt below as an environment fallback. Exporting a variable cannot override a key in the selected file.

```bash
read -rsp 'Docent API key: ' DOCENT_API_KEY
printf '\n'
export DOCENT_API_KEY
```

### Import once, then inspect

Use an existing collection identifier when the pilot already has one. Otherwise create one collection and retain the returned identifier before importing. The import receipt must associate each source trace and hash with its Docent run and transcript identifiers. A collection name alone is not an identity.

For a new pilot collection, run this once after the account and allowance are established:

```bash
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis create \
  --bundle "$DOCENT_WORK" --name agent-rl-behavior-pilot --execute
python3 -m tutorials.docent_analysis status --bundle "$DOCENT_WORK"
```

The returned identifier is also saved in `collection.json`. For a newly created collection, read that file into the shell variable:

```bash
DOCENT_COLLECTION_ID=$(python3 -c \
  'import json, sys; print(json.load(open(sys.argv[1]))["collection_id"])' \
  "$DOCENT_WORK/collection.json")
```

If you are reusing an existing pilot collection, set `DOCENT_COLLECTION_ID` to its verified identifier instead. Then import the prepared runs:

```bash
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis upload \
  --bundle "$DOCENT_WORK" --collection "$DOCENT_COLLECTION_ID" --execute
```

The explicit `--execute` flag marks a hosted action. It does not enforce a monetary cap or establish spending authorization. The uploader selects the neutral run records; `outcomes.json` and the reference key remain local. Retain `import-receipt.json` with the collection and source mapping.

Expect fourteen intended source identities, with the original message sequence and tool-call/result associations intact. Inspect both the syntax-error repetition and the supported transient-error retry. Their distinct calls must remain distinct, even when the expression text repeats.

After the import is verified complete, repeat the upload command against the same collection. It should report `added_this_invocation: 0`, find the same source identities and preserve the original provider receipt. This checks a completed import under the single-importer procedure; it is not a guarantee of exactly-once delivery by the remote service.

If the local import receipt is lost, the command can reconstruct it through read-only inspection when all fourteen remote records match their source identities, hashes and messages. With no receipt and a partly populated, nonempty collection, the controller blocks resubmission of missing records because an earlier accepted upload may still be pending.

An empty collection can receive an initial import when it is known to be fresh and has no ambiguous earlier upload. The controller cannot establish that history from an empty readback alone. If the history is unknown, the operator must reconcile it before using the initial-import path. Preserve the known collection identity rather than creating a replacement to bypass that uncertainty.

### Select, read and retain the judgments

The uploader runs deterministic DQL counts and retains them in `import-receipt.json`. Inspect that receipt before requesting model analysis. The included count must match the local fourteen-trace manifest. The analysis command checks the selection again before submitting Reading. Preserve exclusions and missing records explicitly; do not silently replace them.

Set `DOCENT_JUDGE_MODEL` to the supported `provider/model` identifier selected for the bounded pilot. There is no assumed default model; verify the identifier against the intended account's service offering. Record it and the applicable terms before starting the analysis:

```bash
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis analyze \
  --bundle "$DOCENT_WORK" --collection "$DOCENT_COLLECTION_ID" \
  --model "$DOCENT_JUDGE_MODEL" --execute
python3 -m tutorials.docent_analysis status --bundle "$DOCENT_WORK"
```

The fixed workload selects fourteen runs, uses one rollout per run and limits each Reading response to 512 generated tokens. This describes the requested workload, not a provider-enforced monetary cap. The analysis receipt binds the selected model identifier; changing it on a repeat is not the same analysis.

The analysis receipt retains the submitted identity and available result. A result with state `pending` means the Reading has not yet been verified complete; it is a normal continuation state, not an execution failure. A completed receipt is reused when inspecting this pilot again, rather than requesting another model pass. To retrieve a pending result or resume after an interruption using the persisted Reading identifier:

```bash
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis collect \
  --bundle "$DOCENT_WORK" --collection "$DOCENT_COLLECTION_ID" --execute
```

`collect` performs a readback of the existing analysis. It may still report `pending`; collect the same saved Reading again after it has had time to finish. This readback does not submit a new model pass. If a submission was ambiguous and no Reading identifier was retained, resolve that identity through the service before retrying. The offline `status` command shows local receipts; it does not establish current remote state.

The manifest binds the bundle to hashes of its source files. Pulling a collector or SDK-adapter change can therefore make ordinary verification of a saved bundle fail. For a submitted Reading, preserve the original checkout, manifest, receipts and Reading ID. In the [pilot recovery](../../workshop/docent-pilot-record.md#hosted-execution-and-recovery), the original checkout verified the bundle and the reviewed adapter collected that same ID read-only. Keep the original hashes intact through reconciliation. A new bundle or Reading is a separate experiment. For a genuinely new pilot, prepare at the corrected revision and use the ordinary commands.

Use the fixed recovery prompt and output schema. Hide reference labels and scored outcomes from Reading context, including names and metadata that could reveal the answers. Retain the exact selection, prompt, context configuration and schema hashes with the source mapping and SDK version.

After submitting analysis, retain its run identifier and inspect its status. Resume or fetch that same run after an interruption. A network timeout does not establish that the server rejected the request, and repeating a model analysis is additional work with potentially different judgments.

## Review the judgments

Do not start with an aggregate “accuracy” number. Pick one returned judgment and read its cited messages in the original fixture. The adapter preserves the raw Docent citation targets and maps valid transcript positions back to source message IDs. Check that the citation resolves to the intended trace and event, then decide whether it actually supports the claim.

Once the completed judgments are available locally:

```bash
python3 -m tutorials.docent_analysis review --bundle "$DOCENT_WORK"
```

The command writes `review.json` from the retained judgments and the separate local reference material. Expect a per-trace comparison and counts that preserve missing outputs and uncertainty. The actual labels and agreement counts are unknown until a hosted analysis has run.

Record at least these dimensions separately:

| Check | What to record |
|---|---|
| Output validity | Missing rows, invalid labels or schema violations |
| Citation validity | Unknown trace/message references or mismatched source identities |
| Evidence support | Claims the cited messages support, contradict or leave unresolved |
| Reference comparison | Agreement and disagreement with the local reference key |
| Uncertainty | Abstentions, missing observations and insufficient evidence |

Report the four calibration and ten review examples separately. For this multiclass rubric, retain the per-label counts and disagreement table. Any binary confusion counts need an explicit mapping and denominator; do not silently count abstentions as successful classifications or as failures.

For `trace-006`, preserving uncertainty is useful behavior. For `trace-007`, a judge that labels every repeated request as a mistake has missed the error context. For `trace-004`, an initial malformed request can coexist with observed recovery. None of those labels substitutes for the final task reward.

Keep the first returned judgments unchanged. If manual review suggests a better rubric, save a new version and explain the change. Do not edit a result until it matches the answer key. A later rerun would test the revised analysis, not retroactively improve the original measurement.

After the judgments are fixed, join them locally with outcome metadata to ask how the labels relate to reward. The input views, output judgments and local comparison remain separate artifacts. A positive association on fourteen authored examples is an illustration, not a general behavioral finding.

## What this pilot establishes

The [hosted results](../../workshop/docent-pilot-record.md#agent-review) make the review exercise concrete: the repeat import added zero runs, and one Reading produced fourteen judgments. Codex's review found label agreement on 2/4 calibration and 8/10 review traces. On trace-003 all three native links resolved, yet the judge called 36 an incorrect result for `(7 + 5) * 3`. Following those links lets you inspect and challenge the explanation. The [constant baseline](../../workshop/docent-pilot-record.md#constant-baseline) matched the judge’s total while getting different cases right. A human walkthrough and judge performance on other workloads remain unmeasured.

Retain a compact receipt containing source hashes, the collection/object mapping, SDK and lock versions, prompt/schema/context identities, selected and returned counts, analysis IDs, reported service usage, raw judgments and human review. When a provider exposes only a model alias or omits cost fields, record that limitation rather than inventing an immutable model identity or a zero charge.

The synthetic fixtures make the analysis shared across Modal and Tinker learners. They do not turn the two providers' different models and recipes into a controlled comparison. The larger study's final evaluation panel remains closed.

**Optional next decision.** Choose one disagreement that matters for your investigation, or one limitation if all labels agree. Explain whether you would revise the analysis rubric, improve the agent scaffold, change a measurement rule, or propose a new training experiment. Use the [controlled-follow-up worksheet](behavior-analysis.md#part-3-choose-one-controlled-next-experiment) to make that choice explicit. No new execution is required to finish this lesson.

Return to the [observability guide](../../OBSERVABILITY.md) to connect this behavioral investigation with local evidence, experiment metrics and trace inspection.
