# Validate the optional Docent workflow

This handoff defines the bounded service procedure for [the Docent lesson](../learning/labs/docent.md). The [first pilot record](docent-pilot-record.md) documents the completed import, same-ID collection after a collector repair, and agent review of all fourteen results.

## Goal and scope

Validate one complete path: prepare the existing fourteen public synthetic traces, import them into one intended Docent collection, run one fixed recovery investigation, inspect its citations, compare its judgments with the separate local reference key, and retain an auditable result. Identify who performed the review. Codex review is agent review; a fresh-reader human pilot remains unperformed unless a person actually completes it.

Use the existing Workbench and the optional pinned `analysis/docent` uv project. Reuse the local behavioral-analysis exercise. Do not rerun Modal or Tinker training to obtain data for this pilot. Private journals, authentic training traces, the closed final panel, checkpoints and account billing settings are outside this assignment.

The pilot's rubric asks whether a visible error is followed by supported corrective action or recovery. It distinguishes `recovered`, `attempted`, `not_recovered`, `not_applicable` and `insufficient_evidence`. It is separate from the three-dimensional manual annotation exercise and from task success. Keep one rubric version fixed for the initial assessment.

## Authority and the single admission decision

Start by reading the current task, `AGENTS.md`, [project plan](../PROJECT_PLAN.md) and [continuation](../PROJECT_CONTINUATION.md). An existing valid authorization covering this Docent pilot remains usable; do not ask the user to approve routine local checks, repairs or read-only reconciliation again.

The repository does not grant a new monetary allowance. Read the available Docent account and usage terms and any existing task-specific allowance. If a bounded allowance has not already been given, complete the local preparation, interface checks and concrete execution proposal first. Then ask once for the remaining spending decision, identifying the intended account, one collection, fourteen selected traces, one fixed Reading pass, applicable pricing or free allowance, and a bounded recovery provision. Do not invent a dollar amount or assume another provider's credits apply.

After admission, continue through routine inspection, read-only reconciliation and cause-directed local repairs within that scope. An ambiguous write must be reconciled before retrying. Expanding the corpus, rubric, number of model analysis passes or spending limit is a changed action, rather than a routine recovery.

Verify the effective account with read-only authentication before the first write, using the same Workbench user and working directory as the hosted commands. An empty shell variable alone is inconclusive. An explicit SDK key takes precedence over a configuration-file key, which takes precedence over the environment variable. The nearest `docent.env` in the current directory or its ancestors overrides `~/.docent/docent.env`. Request a credential only if the intended account still lacks one. The [learner setup](../learning/labs/docent.md#run-the-hosted-pilot) gives the silent environment fallback. Never print or commit keys. [SDK authentication](https://docs.transluce.org/sdk/authentication#configuration-priority) Keep private account readbacks and operational receipts in the ignored local working directory; publish only the evidence appropriate for this public synthetic exercise.

## 1. Verify the merged source and prepare locally

Use a clean checkout of the reviewed merge. Record its commit and the optional dependency-lock hash. Preserve unrelated work. If the implementation differs from the reviewed source, inspect the difference before running the service path.

Retain one persistent bundle for the pilot and use one active importer per collection. The file lock serializes processes using that local bundle only. It is not a remote lock and does not coordinate imports from other checkouts or computers.

```bash
DOCENT_WORK="$PWD/.local/docent-behavior-pilot"
python3 -m tutorials.behavior_analysis check
python3 -m tutorials.docent_analysis prepare --out "$DOCENT_WORK"
python3 -m tutorials.docent_analysis verify --bundle "$DOCENT_WORK"
uv sync --project analysis/docent --frozen
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis sdk-check --bundle "$DOCENT_WORK"
```

The first three Python commands are local standard-library operations. The final command checks the pinned SDK models without constructing a client or making a service request; `uv sync` may download locked packages when creating the optional environment.

Confirm the bundle contains exactly the fourteen original traces, thirteen complete records and the fixed recovery analysis. The pinned SDK check should construct fourteen runs, fourteen transcripts and sixty messages, with `client_created: false` and `hosted_verified: false`. Reference outcomes and answer-key labels must remain outside the judge input; completeness and source-message identity metadata are permitted. Inspect neutral names, context configuration, explicit synthetic provenance, message order, repeated-call identities, missing records and the source hashes. These checks are necessary preparation, not a claim of successful hosted execution.

## 2. Establish the collection and read back the import

Prefer the known intended collection identifier if one already exists. Before creating a collection, inspect available receipts and remote identity evidence for a prior attempt. Create at most one collection for this pilot, and record its identifier immediately.

Only if this is a new pilot collection:

```bash
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis create \
  --bundle "$DOCENT_WORK" --name agent-rl-behavior-pilot --execute
python3 -m tutorials.docent_analysis status --bundle "$DOCENT_WORK"
```

For a new collection, `collection.json` retains the provider identifier:

```bash
DOCENT_COLLECTION_ID=$(python3 -c \
  'import json, sys; print(json.load(open(sys.argv[1]))["collection_id"])' \
  "$DOCENT_WORK/collection.json")
```

For an existing collection, bind `DOCENT_COLLECTION_ID` to its verified identifier instead. Then upload the prepared runs:

```bash
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis upload \
  --bundle "$DOCENT_WORK" --collection "$DOCENT_COLLECTION_ID" --execute
```

`--execute` acknowledges an external action; it is not a provider spending cap. Retain `import-receipt.json`. Only the neutral run records belong in the hosted import. Keep `outcomes.json` and reference annotations local.

Check every imported source identity and content hash against the bundle. Retain the mapping to Docent runs, transcripts and citation targets. Verify the relevant message sequences, including both distinct calls in `trace-002` and both distinct calls in `trace-007`. Inspect the incomplete `trace-006` without fabricating a tool result or terminal reward.

After verifying a completed import, repeat the upload command against the same collection. Confirm `added_this_invocation: 0`, unchanged remote source identities and preservation of the original provider receipt. This validates repeat behavior for a completed import under the single-importer procedure, not an exactly-once guarantee from the service.

Exercise receipt recovery only after all fourteen remote records have been verified: preserve the original receipt, reconstruct the mapping through read-only inspection, then compare the recovered identities with the original. With no receipt and a partly populated, nonempty collection, the controller blocks another upload because an earlier accepted job could still be pending.

A known fresh empty collection with no ambiguous earlier upload can receive its initial import. An empty readback alone cannot establish that an earlier unknown submission failed, and the controller cannot infer lost history from it. The operator must establish freshness or reconcile the earlier operation before proceeding when that history is unknown.

## 3. Execute one fixed investigation

Inspect the deterministic DQL counts retained by upload in `import-receipt.json` and compare the source identities with the local fourteen-trace baseline. The analysis command checks the selection again before requesting Reading. Do not proceed with a duplicated, incomplete or mismatched selection.

Set `DOCENT_JUDGE_MODEL` to the supported `provider/model` identifier covered by the approved pilot and preserve the applicable service terms. Do not invent a default from an older example:

```bash
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis analyze \
  --bundle "$DOCENT_WORK" --collection "$DOCENT_COLLECTION_ID" \
  --model "$DOCENT_JUDGE_MODEL" --execute
python3 -m tutorials.docent_analysis status --bundle "$DOCENT_WORK"
```

Retain `analysis-receipt.json`; an existing completed receipt must be reused rather than initiating a fresh analysis. The selected model identifier is bound to that receipt. The fixed workload is fourteen selected runs, one rollout per run and at most 512 generated tokens per Reading response; this is not a monetary cap.

Submit the fixed Reading plan once. Persist the provider analysis identifier and inspect that same operation until its state is established. Retain its actual prompt, schema, context configuration, SDK version, exposed judge-model settings, raw outputs and reported usage. An SDK success or accepted submission is not a completed analysis.

A Reading that returns only partial results or lacks a verified terminal state remains `pending`. Treat this as normal asynchronous progress, not a failed attempt. With the persisted Reading identifier, retrieve that same operation after an interruption or while it is pending:

```bash
uv run --project analysis/docent --frozen python -m tutorials.docent_analysis collect \
  --bundle "$DOCENT_WORK" --collection "$DOCENT_COLLECTION_ID" --execute
```

`collect` is read-only service access and may return `pending` again. Continue readback of the same saved Reading until completion can be established; no new model submission is needed for this continuation. Offline `status` reports local receipt state only. If a submission is ambiguous and its identifier is missing, establish the remote identity through service readback before another submission. Do not submit a replacement model analysis merely because the response was lost. If a replacement is necessary, first establish the original operation's disposition and that the replacement fits the approved recovery allowance.

If ordinary verification fails after pulling a collector or SDK-adapter change, check the source hashes bound by the original manifest. Preserve the original checkout, manifest, receipts and Reading ID. Reconcile the existing operation before any retry. In the [reviewed pilot recovery](docent-pilot-record.md#hosted-execution-and-recovery), the original checkout verified the bundle, the corrected adapter collected the saved ID read-only, and the original checkout ran local review. Do not refresh the old manifest, replace its hashes or create a new bundle or Reading to bypass verification. For a genuinely new pilot, prepare at the corrected revision and follow the ordinary commands.

## 4. Review results without answer leakage

After the completed judgments have been retained:

```bash
python3 -m tutorials.docent_analysis review --bundle "$DOCENT_WORK"
```

This local command writes `review.json` from the returned judgments and local reference material. Check the report's actual counts; no hosted agreement rate was established by preparing the SDK workflow.

Validate one returned judgment per selected trace, the allowed recovery labels, and citation references back to the intended source messages. Record missing or malformed outputs rather than filling them with expected answers. Check evidence support manually, not only whether the cited IDs exist.

Compare against the separate local reference key after the returned judgments are fixed. Report calibration and review subsets separately, including abstentions, unsupported citations and disagreements. The key was authored for this synthetic teaching pack; agreement does not qualify a judge on real workloads.

Retain at least one fully worked review, including the returned label, cited messages, reference comparison and reviewer explanation. Check citation support across all fourteen short traces, recording whether the reviewer is a person or an agent. If all labels agree, record a limitation that still matters. Do not invent an error merely to populate a disagreement table.

Join outcomes only after preserving the judgment outputs. Interpret differences as observations about this selected authored corpus. They provide no causal comparison between Modal and Tinker and no new evidence from the closed final panel.

## Recovery decisions

| Observed problem | Next action |
|---|---|
| Local bundle or SDK check fails | Repair the smallest cause, retain the failure and rerun the affected check. No service request is needed. |
| Collection or import submission has an unknown result | Inspect the known collection and receipts. Reconstruct identities before retrying a write. |
| No import receipt exists and some, but not all, records are visible | The controller blocks missing-record resubmission. Preserve the collection and reconcile the earlier operation. |
| An empty collection has unknown upload history | Establish that it is fresh or reconcile earlier submissions before initial upload. The empty readback cannot establish rejection of an earlier request. |
| Duplicate or conflicting source identities appear | Stop ingestion, retain the inventory and determine their origin. Do not delete unrelated remote data. |
| DQL returns the wrong set | Correct the selection under a recorded revision before requesting model analysis. |
| Reading is `pending` or has only partial results | Use `collect` with its saved identifier. This is read-only continuation of the existing submission, not a new attempt. |
| Reading submission times out | Inspect the submitted analysis by its recorded identity; resume retrieval rather than submitting again. |
| A model judgment has unsupported citations | Record the result and manual assessment. This is a finding, not necessarily an execution failure. |
| Pricing or remaining allowance cannot support the next billable action | Preserve completed work and identify the precise missing decision once. |

The pilot should give Codex room to fix ordinary integration issues without repeated permission requests. That autonomy does not justify guessing a remote write's outcome, hiding a changed rubric, or silently increasing paid work.

## Acceptance and report

Publish a concise validation record with links to retained, redacted evidence. Distinguish these outcomes:

| Claim | Required evidence |
|---|---|
| Prepared locally | Source and bundle hashes, local checks and pinned SDK check |
| Imported successfully | Collection identity, fourteen matched source records and original message/call associations |
| Completed import can be repeated without additions | Same source identities before and after, `added_this_invocation: 0`, preserved provider receipt and successful read-only reconstruction with all fourteen records present |
| Selection is correct | DQL rows matching the local manifest exactly |
| Reading completed | Provider operation identity and terminal state, returned rows and usage where available |
| Judgments are inspectable | Schema/citation checks plus a documented reference comparison and identified reviewer |
| Lesson is reproducible as documented | Exact commands, actual outputs, tested environment and any deviations |

Record time spent preparing, importing and reviewing separately where practical. Record reported service usage and charges if available; unavailable fields remain unavailable. A model alias is not an immutable weight identity. A rerun may produce different labels or prose even with the same recorded settings.

Update the Docent lesson and [continuation](../PROJECT_CONTINUATION.md) with the observed status and limitations. A successful pilot can change “awaiting hosted validation” to a claim about this particular execution. Keep local verification, hosted verification, agent review, human review and broader judge quality separate. Use a focused PR for any code or documentation fixes discovered during the pilot, then review and merge according to the user's existing authorization.

The final report should answer: what ran, what was verified, what the analyst got right or wrong, what it cost or left unreported, whether repeating ingestion was safe, and one bounded next recommendation. Do not expand into a new training or observability project as part of closeout.
