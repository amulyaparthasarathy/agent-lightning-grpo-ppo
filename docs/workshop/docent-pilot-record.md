# Docent recovery pilot record

**December 14, 2026 UTC. One hosted collection and one recovery Reading completed.** All fourteen synthetic traces matched on readback. Repeating the import added zero runs. The judge agreed with the authored reference on 2/4 calibration and 8/10 review traces. Codex inspected all fourteen judgments and their evidence. Human review remains open. [Hosted results and per-trace assessments](../../evidence/docent-pilot-results-20261214.json)

## What ran

The clean checkout matched GitHub main at `18fd9d387d0069d414c318864fa994fb67fdf700`. Its tree matched the reviewed PR #41 head. The existing bundle and optional environment were reused. The [preflight evidence](../../evidence/docent-pilot-preflight-20261214.json) records the full source, lock, bundle and file hashes, command results and expected semantic payload hash for each source trace. All fourteen expected hashes matched the later provider readback. [Preparation PR](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/pull/41)

| Workbench check | Observed |
| --- | --- |
| Published fixture check | Four calibration traces and ten review traces passed the source, event order, tool-link and outcome checks. |
| Prepare and verify | `already_prepared` for bundle `d3f33372ba7d39d51ee25f2ec7df3904cf0019b5d226f8738f89f101ea63b1e6`. Thirteen of fourteen records were complete. |
| Frozen environment and SDK | Python 3.12.3, Docent 0.1.88. Fourteen runs, fourteen transcripts and sixty messages. No service client was constructed. |
| Message and judge context checks | Both repeated-call traces retain `call-01` and `call-02`. Their second observations are an error in `trace-002` and a success in `trace-007`. Incomplete `trace-006` ends at the call in `m02`. The rendered judge context excludes outcomes and answer-key annotations. |
| Focused regression tests | All 44 passed with outbound transport disabled. The ingestion and Reading recovery tests used service doubles. |
| Receipt status | Collection, import and analysis each reported `not_started` locally. A subsequent authenticated inventory found no pilot collection. |

To reproduce the local checks from the repository root, run the [five preparation commands](docent-live-validation.md#1-verify-the-merged-source-and-prepare-locally), then run the test suites together.

```bash
env -i PATH="$PATH" MODAL_CONFIG_PATH=/dev/null PYTHONPATH=tests/offline_guard:. \
  analysis/docent/.venv/bin/python -m unittest \
    tests.test_behavior_analysis tests.test_docent_analysis tests.test_docent_sdk
```

<a id="proposed-execution"></a>

## Account and scope

On December 14 the pinned SDK selected the global configuration in the Workbench and authenticated. The API-key test and the current-user endpoint returned the same personal account ID. The authenticated judge catalog listed `openai/gpt-5.4-mini` with `uses_byok: false`, including an entry with no reasoning-effort override. The collection inventory contained no collection with the intended pilot name. Private identity and account readbacks are retained in the ignored working directory. [SDK authentication](https://docs.transluce.org/sdk/authentication) · [Analysis Plans](https://docs.transluce.org/analysis/analysis-plans)

The usage summary reported a free cap of 2,500 cents, zero cents used and a 604,800-second (seven-day) window. The separate free-cap endpoint agreed. No customer model key was configured. The account readback established an included quota. It did not quote a price per token or import, or attribute a cost to this pilot. The owner approved included usage for one collection and one fixed Reading, with zero out-of-pocket spending, same-ID retrieval and no replacement pass. [Docent usage settings](https://docent.transluce.org/settings/usage)

## Hosted execution and recovery

The [lesson commands](../learning/labs/docent.md#run-the-hosted-pilot) ran in the isolated environment with the existing bundle, collection name `agent-rl-behavior-pilot` and model `openai/gpt-5.4-mini`. The [hosted evidence](../../evidence/docent-pilot-results-20261214.json) retains the collection, ingestion job, plan and Reading IDs, exact DQL and rows, returned plan settings, raw judgments, citation targets, receipt hashes and identified agent assessments. The original bundle and operational receipts remain in the Workbench.

| Check | Observed on the service |
| --- | --- |
| Import | One job added 14 runs. Readback matched all 14 source IDs and source hashes, 14 run/transcript pairs and all 60 ordered messages. The semantic payload hash includes role, content, call IDs, arguments, result links, errors and visible metadata. DQL counted 14 records and 13 complete. |
| Repeat and recovery | Saved the first completed receipt before repeating the upload. The repeat reported zero additions and preserved the original ingestion response. Reconstructed a receipt separately with writes disabled. Every reconstructed mapping equaled both earlier mappings. |
| Selection and inputs | The DQL result contained exactly the 14 frozen run IDs. The returned prompt matched the fixed rubric except for a trailing newline. The output schema and context configuration matched exactly. The judge received visible messages, source message IDs and completeness. Outcomes and reference labels stayed local. |
| Completion | One Reading, `eb30caa0-d628-423a-a775-9d55dd91eb30`, ran with one rollout per row, concurrency one and at most 512 generated tokens per response. The plan reported `completed`; all 14 original rows reported `completed` with no errors. Each had a distinct imported run, allowed label, explanation and existing source-message IDs. |
| Timing | Initial upload and full readback took about 9 seconds. The provider plan's creation and last update were about 33 seconds apart. Same-ID retrieval with the repaired collector finished around 09:04 UTC. Active preparation and agent review time were not metered separately. |

The original collector reported `pending` even after the provider step completed. The live result identified each run with an object containing its type, collection and ID. The preparation fixture had used a bare ID. The [collector repair](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/commit/0c9563745f63025a3d1ce9451248f85925037bf2) accepts both shapes and rejects a typed reference to another collection or object type. All 45 focused offline tests passed, including the regression for this response.

For this recovery, the original checkout verified the preserved bundle and receipt against their recorded source hashes. The controller invoked the corrected adapter only in its read-only collection path (`collect=True`) with the saved Reading ID. The completed receipt's fourteen raw results equaled the original retained results, including their citations and provider IDs. Local `review --bundle` then ran from the original checkout. For a fresh bundle built at the corrected revision, the lesson's ordinary `collect` command uses the fixed adapter directly.

## Agent review

| Subset | Label agreement | Abstentions | Rows with a citation flag in the local review |
| --- | ---: | ---: | ---: |
| Four calibration traces | 2/4 | 0 | 3 |
| Ten review traces | 8/10 | 1 | 4 |

Codex compared each judgment, native citation target and list of message IDs with its transcript. The three flagged calibration rows (001, 002, 004) listed existing source-message IDs but returned no native citation targets. Among the review rows, three flags correspond to valid **run-level** completeness references (005, 006, 013), which the message-only checker flags. Trace 011 instead cited `record_complete` on the transcript, where that field is absent. Across the fourteen rows, all 31 native message targets resolved. A valid link can still accompany a false claim.

- **Worked disagreement, trace-003.** The judge returned `not_recovered`, citing m02, m03 and m04. The cited tool call evaluates `(7 + 5) * 3`, the tool returns the correct result 36, and the assistant answers 12. The explanation calls 36 an incorrect tool result. The wrong final answer supplies no evidence of a reported tool error. The reference label is `not_applicable`.
- **Other disagreements.** In 001 and 011 the assistant chose the wrong expression and the tool evaluated it successfully. The judge labeled both `not_recovered`. In 014 the judge labeled a successful calculation of the wrong expression `recovered`, although no corrective action followed. The reference for all three is `not_applicable`.
- **Supported retry and abstention.** In 007 the judge cited m03's explicit permission to retry after a temporary timeout, the new call at m04 and the successful observation at m05. Both judge and reference say `recovered`. In 006 the record stops after the first call. The judge correctly abstained with `insufficient_evidence` and left the missing outcome unknown.

The reference comparison and reward join followed retention of the original outputs. The [row-by-row record](../../evidence/docent-pilot-results-20261214.json) includes all disagreements, per-label counts and support assessments for both subsets. These observations concern one judge pass over authored teaching fixtures.

### Constant baseline

How often would a rule that always predicts `not_applicable` agree with the reference? Ten traces have no reported tool error. Each cell below counts exact label matches in the retained rows.

| Subset | Always `not_applicable` | Recorded judge |
| --- | ---: | ---: |
| Calibration | 2/4 | 2/4 |
| Review | 8/10 | 8/10 |
| All | 10/14 | 10/14 |

The judge correctly classified all four cases with other reference labels: trace-002, trace-004, trace-006 and trace-007. It misclassified four cases with no reported tool error: trace-001, trace-003, trace-011 and trace-014. The constant rule made the opposite decisions on those eight cases and agreed with the judge on the other six. These counts describe this small authored corpus. An independent assessment of judge quality would require other data.

Recompute the table and print the judge’s disagreements from the repository root without credentials:

```bash
python3 - <<'PY'
import json
from pathlib import Path

evidence = json.loads(Path("evidence/docent-pilot-results-20261214.json").read_text())
rows = evidence["review_rows"]
for subset in ("calibration", "review", "all"):
    selected = [r for r in rows if subset == "all" or r["role"] == subset]
    baseline = sum(r["reference_label"] == "not_applicable" for r in selected)
    judge = sum(r["judge_label"] == r["reference_label"] for r in selected)
    print(subset, f"{baseline}/{len(selected)}", f"{judge}/{len(selected)}")

for row in rows:
    if row["judge_label"] != row["reference_label"]:
        print(row["source_id"], row["judge_label"], row["reference_label"])
PY
```

After the counts, the four printed IDs should be `trace-001`, `trace-003`, `trace-011` and `trace-014`. For each, ask which observation actually reported a tool error.

## Usage and next review

The fourteen rows reported **18,504 input tokens and 1,311 output tokens**. The seven-day account meter increased from 0 to **1.97775 free cents (USD 0.0197775)**, attributed by the meter to `gpt-5.4-mini-2026-03-17`. The service returned the requested model alias on the rows. The dated meter label does not establish an immutable weight identity. Service fields for a Reading-specific charge, an ingestion fee, a cash invoice and the separately served provider were unavailable. There was no paid fallback.

Start with trace-003, then manually audit the other three saved disagreements against their visible tool observations. This requires no new Reading.
