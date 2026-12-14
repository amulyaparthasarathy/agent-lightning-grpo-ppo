# Docent recovery pilot record

**December 14, 2026 UTC. The Workbench checks passed. Hosted validation is awaiting account access and a task-specific allowance.** The collection, imported messages, repeat import, DQL rows, Reading completion and citations all remain unverified on the service. Service-reported usage and cost are unavailable. There are no judgments to compare with the reference key and no agent or human review of hosted outputs.

## What ran

The clean checkout matched GitHub main at `18fd9d387d0069d414c318864fa994fb67fdf700`. Its tree matched the reviewed PR #41 head. The existing bundle and optional environment were reused. The [preflight evidence](../../evidence/docent-pilot-preflight-20261214.json) records the full source, lock, bundle and file hashes, command results and expected semantic payload hash for each source trace. These fourteen hashes can be compared with the eventual provider readback. [Preparation PR](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/pull/41)

| Workbench check | Observed |
| --- | --- |
| Published fixture check | Four calibration traces and ten review traces passed the source, event order, tool-link and outcome checks. |
| Prepare and verify | `already_prepared` for bundle `d3f33372ba7d39d51ee25f2ec7df3904cf0019b5d226f8738f89f101ea63b1e6`. Thirteen of fourteen records were complete. |
| Frozen environment and SDK | Python 3.12.3, Docent 0.1.88. Fourteen runs, fourteen transcripts and sixty messages. No service client was constructed. |
| Message and judge context checks | Both repeated-call traces retain `call-01` and `call-02`. Their second observations are an error in `trace-002` and a success in `trace-007`. Incomplete `trace-006` ends at the call in `m02`. The rendered judge context excludes outcomes and answer-key annotations. |
| Focused regression tests | All 44 passed with outbound transport disabled. The ingestion and Reading recovery tests used service doubles. |
| Receipt status | Collection, import and analysis each reported `not_started` locally. Remote inventory still requires authentication. |

To reproduce the local checks from the repository root, run the [five preparation commands](docent-live-validation.md#1-verify-the-merged-source-and-prepare-locally), then run the test suites together.

```bash
env -i PATH="$PATH" MODAL_CONFIG_PATH=/dev/null PYTHONPATH=tests/offline_guard:. \
  analysis/docent/.venv/bin/python -m unittest \
    tests.test_behavior_analysis tests.test_docent_analysis tests.test_docent_sdk
```

## Proposed execution

Use the owner's designated account on hosted Docent. The SDK found no credential in its environment or configuration search path. An unauthenticated GET of the service's judge-model catalog returned HTTP 401. The public Analysis Plans example uses `openai/gpt-5.4-mini` for a per-transcript Reading. It is the proposed model, pending confirmation that the designated account supports it for this Reading. The public setup and Reading documentation inspected did not establish an applicable rate, included quota or remaining balance. No Docent-specific allowance was found in the assignment, handoff or preparation PR. [SDK authentication](https://docs.transluce.org/sdk/authentication) · [Analysis Plans](https://docs.transluce.org/analysis/analysis-plans) · [Reading steps](https://docs.transluce.org/analysis/reading-steps)

1. With the credential configured privately, check account identity, enabled model, applicable terms and coverage for ingestion and analysis. Reconcile any earlier attempt before creating the single intended collection, `agent-rl-behavior-pilot`. Proceed within a confirmed included allowance or an explicit all-in spending ceiling supported by the applicable rates.
2. Import only the fourteen neutral runs. Save the original completed receipt byte-for-byte before the repeat check. Match source and provider identities, observed payload hashes, message order and call/result links for all fourteen. Require DQL counts of fourteen total and thirteen complete. Repeat against the same collection, require zero additions and compare all identities to the saved original. Reconstruct the mapping from full readback and retain it separately.
3. Compare the exact DQL selection to the fourteen mapped run IDs. Submit one `recovery-v1` Reading, one rollout per trace, concurrency one and 512 generated tokens per response (7,168 across the selected rows). Input tokens and account charges are separate. Resolve ambiguous writes by readback. Recovery covers local repairs and collection of the same Reading ID. The proposal includes zero replacement Readings.
4. Retain the raw returned rows, prompt, schema, model settings and provider plan state before opening the comparison. Require a terminal completed or cached step and fourteen distinct results. Check each label, explanation, source-message ID and native citation against its actual transcript. Report unsupported evidence as returned. Report agent assessment separately for the four calibration and ten review traces, including one worked comparison. Record any service-reported tokens, cache state and charges, marking missing fields unavailable.

The [execution handoff](docent-live-validation.md) supplies the hosted commands and recovery procedure. The next action is to authenticate read-only and reconcile the account and collection once the credential and bounded allowance are available.
