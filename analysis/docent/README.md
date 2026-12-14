# Optional Docent analysis environment

This Python 3.12 environment pins `docent==0.1.88` and its dependency closure for the [optional behavioral-analysis lesson](../../docs/learning/labs/docent.md). The standard-library [local lesson](../../docs/learning/labs/behavior-analysis.md) does not need it. Neither the root client lock nor either training backend depends on Docent.

From the repository root, install the optional client environment:

```bash
uv sync --project analysis/docent --frozen
```

The first installation downloads Python packages and needs network access. It does not create a Docent client, upload data, or execute a judge. Keep using the existing Workbench; no additional container or local GPU is needed. `--frozen` uses the committed lock. With all packages cached, add `--offline` to the installation command.

The [lesson](../../docs/learning/labs/docent.md) supplies the complete preparation, SDK-check and hosted commands. Run its optional SDK commands with `analysis/docent/.venv/bin/python` from the repository root. The SDK contract check constructs fourteen agent runs and transcripts containing sixty messages, thirteen complete records and one incomplete record. It leaves the missing outcome missing and excludes both outcomes and the human answer key. It creates no service client and requires no credentials.

## What has been verified locally

The adapter uses the installed SDK's data models, context renderer and Reading interfaces. The published wheel hash is `eaa091fb2b707baa3cc15b132f80bba1d57949a70f57e400326b67caadac65c8`; the lock records the resolved package artifacts. The contract tests exercise generated object IDs, tool-call/result associations, repeated genuine calls, incomplete records, judge-context isolation, complete collection reads and recovery from an interrupted service double.

Run those tests with outbound transport disabled:

```bash
env -i PATH="$PATH" MODAL_CONFIG_PATH=/dev/null \
  PYTHONPATH=tests/offline_guard:. \
  analysis/docent/.venv/bin/python -m unittest -v tests.test_docent_sdk
```

The environment-clearing and transport-denial settings above belong only to tests. The service double does not establish successful upload, judging, service prices or hosted citation behavior. The [hosted pilot record](../../docs/workshop/docent-pilot-record.md) documents the separate service execution, collector repair and citation findings.

## The adapter's execution boundary

[`tutorials/docent_sdk.py`](../../tutorials/docent_sdk.py) delays SDK imports. Its `sdk_contract` function constructs data models only. Constructing `DocentBackend` authenticates using the SDK, including its API-key test request, and belongs only inside an explicitly selected hosted command. For future hosted work, confirm the effective account by read-only authentication from the intended repository directory and Workbench user before writing. The pinned SDK prefers an explicit API-key argument, then a key in its selected configuration, then the environment variable. Discovery searches upward for `docent.env` before selecting `~/.docent/docent.env`, so an unset shell variable is insufficient evidence of a missing credential. The lesson’s silent environment fallback applies only when no higher-priority key takes precedence. Keep keys out of examples, bundles, receipts and Git. [SDK authentication](https://docs.transluce.org/sdk/authentication#configuration-priority) This lesson does not install the coding-agent plugin or change account preferences.

The installed SDK normally retries some ingestion POSTs and can submit pending Reading steps when a process exits. The adapter sets `auto_flush=False` and overrides the pinned ingestion retry helper to make one POST attempt. The controller records intent before submitting work and reconciles ambiguous outcomes before any retry. The explicit analysis operation approves only its fixed plan, uses one Reading over fourteen selected runs, one rollout per input, at most 512 generated judge tokens per result, and concurrency one. The operator supplies an approved model identifier; no service model or price is assumed here.

Collection reads use ordered keyset pages and count reconciliation. A truncated or changing collection is rejected. Imported source identities remain metadata; Docent generates its own run and transcript IDs. A read-only collection command for a known Reading uses its persisted provider IDs and never registers or submits a new analysis. Complete result rows and a completed or cached provider plan step are both required before completion is reported.

Resolved citations retain their provider targets and source-message mapping. A citation to the correct message is evidence to inspect, not proof that the explanation is correct. Returned raw results, errors, available token usage and cache information remain available for that review. Missing service fields are not treated as zero cost or proof of a cache hit.

## Upstream references

- [SDK installation](https://docs.transluce.org/installation) and [release package](https://pypi.org/project/docent/0.1.88/).
- [SDK ingestion and generated IDs](https://docs.transluce.org/ingestion/sdk).
- [Analysis Plans](https://docs.transluce.org/analysis/analysis-plans) and [Reading context and citations](https://docs.transluce.org/analysis/reading-steps).

The API is versioned here by the installed wheel and lock. A future SDK upgrade needs the contract tests and a separate live compatibility check before the lesson claims hosted support for that version.
