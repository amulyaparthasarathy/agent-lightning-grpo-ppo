<a name="workshop-5--create-storage-and-prepare-model-and-data"></a>

# Prepare the model and questions

**[Run on Modal](../READER_TRAINING.md)** · Unit 4 of 8 · Next · [Check that everything is ready](06-bind-and-preflight.md)

**If one agent scores higher, could it simply have had easier questions?**

Give GRPO and PPO-MC the same starting model and the same test questions. A CPU worker prepares these inputs once. You'll bring home a **manifest**, a list of files, fingerprints and question IDs. It lets you check what the worker prepared without copying the model to your laptop.

| Time | Cost | Accounts |
|---|---|---|
| [3-minute panel exercise](#connect-this-to-reinforcement-learning) | Free | None |
| Setup and preparation vary with the build | Storage, build, CPU and transfer can cost money | Modal, Hugging Face and W&B |

Allow time for the first build. On [December 13](../READER_QUALIFICATION_2026-12-13.md#fresh-acquisition-and-binding), building and installing **FlashAttention alone** took 50 minutes 44 seconds. Your cache and build times can differ. GPU work starts in Unit 6.

**Predict** · If the training pool holds 256 questions, will each method try all 256?

## Before you begin

Start in interactive Bash without `set -e` at the clean repository commit from [Unit 3](04-profile-and-allocation.md). Use the same `reader` shortcut, session, funded profile and preparation plan. You can skip optional practice.

**New terminal?** [Restore the existing session](09-recover-and-retain.md#restore-the-local-session) first. Already downloaded? [Inspect the original folder](#4-inspect-the-inputs-you-prepared) offline, even after a confirmed training launch. If you submitted preparation and still need the download, [check its progress](#3-wait-for-preparation-and-collect-its-manifest). If you're unsure whether setup or submission happened, [check the existing work](09-recover-and-retain.md#if-a-check-or-submission-fails) before creating anything.

**Local, free** · Load the [Bash shortcuts](../../scripts/reader_preparation.sh). The [local checks](../../scripts/reader_preparation.py) verify your calculator profile and plan. This command also sets `reader_env` for the Secret listing.

```bash
source scripts/reader_preparation.sh && check_preparation_plan
```

Look for the same `plan_sha256` as in Unit 3, `training_admissible: false` and your environment name. If any check fails, keep the files and resolve it before continuing.

**Online, read only** · [Check the profile and workspace](03-provider-accounts.md#1-select-a-modal-workspace-and-environment) against your worksheet. [List the Secret](03-provider-accounts.md#4-create-the-secret-in-the-exact-modal-environment) with `--env "$reader_env"` in that exact environment. Use your approved Hugging Face account and W&B project.

## 1. Create the two resources once

The **Volume** keeps files after a worker exits. The **Dict** is a key/value store. The lab calls it the registry. It records reservations, submissions and results. Later you will compare the two records of the same work.

```mermaid
flowchart TD
    B["Local Bash client"] -->|Submit| C["Modal CPU worker"]
    B -->|Reserve| D["Modal Dict"]
    C -->|Result| D
    C -->|Files| V["Modal Volume"]
    D -->|Status| L["Local files"]
    V -->|Manifest and logs| L
    style B fill:none,stroke:none
    style L fill:none,stroke:none
```

> **Online, one time.** Storage can keep costing money after compute stops. Proceed only with confirmed funding and two unused names. Skip setup if you already verified both resources with the owner.

```bash
check_first_setup && reader setup --plan "$prep_plan"
```

Expect `status: resources_created`. [Setup](../../scripts/reader_training.py) checks the authenticated workspace and asks Modal to verify that the Secret contains `HF_TOKEN` and `WANDB_API_KEY`. Key presence alone cannot prove access. Setup requests a [v2 Volume](https://modal.com/docs/guide/volumes#volumes-v2) first, then creates the Dict in the same environment.

**Only the Volume exists?** Keep both names and [investigate in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). Setup refuses an existing name, so repeating it cannot finish the pair. Existing v1 allocations still support status, collection and cancellation of owned work.

## 2. Submit CPU preparation

> **Online, billable build and CPU work.** Preparation requests 4 CPUs and 16 GiB of memory. Even a failed attempt can cost money. Submit once, after successful setup.

```bash
check_first_preparation &&
    reader prepare --plan "$prep_plan" --out "$reader_dir/preparation-submission.json"
```

Leave the command running through the build. Look in `preparation-submission.json` for `submitted`, the preparation fingerprint and a `call_id`. This **submission receipt** confirms the request. The worker writes a separate result under `prepare/` on the Volume. Check `ownership.volume_backend_version` for the backend actually assigned.

**No acknowledgment?** The client can reserve `asset-allocation` before the local receipt exists. Changing the attempt cannot release it. Keep the files and [reconcile the call](09-recover-and-retain.md#if-a-check-or-submission-fails). Never resubmit or cancel to diagnose uncertainty. [Stop an owned operation](09-recover-and-retain.md#stop-an-owned-operation) only to deliberately interrupt work on that plan.

## 3. Wait for preparation and collect its manifest

**Online, read only** · In a restored terminal, [recheck the profile, workspace, environment and credential overrides](03-provider-accounts.md#1-select-a-modal-workspace-and-environment) first. After a confirmed submission, load the shortcuts and query the registry once.

```bash
source scripts/reader_preparation.sh && preparation_status
```

**Simulated output** · Your saved path, call ID and fingerprint will differ.

```text
Report: <session>/prepare-status-<suffix>
CLI exit: 2
Preparation: completed fc-prepare <preparation fingerprint>
```

**Why exit 2?** The client reports `evidence_complete: false` until all six GPU stages finish. A command error can also return 2. Read the last line. The shortcut checks the submitted call, the worker's own fingerprint and the manifest. The top-level hash alone only identifies the query.

| Last verified state | Next action |
|---|---|
| Pending | Repeat only `preparation_status` while the matching call is confirmed active. |
| Missing, failed or still `unknown` after exit | Keep reports and logs. [Diagnose in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). |
| Completed | Match the call ID and Unit 3 fingerprint, then download once. |

**Online download, potentially billable** · Check your transfer allowance. After a matching completion in this shell, enter the full path to a new folder inside your session, such as `.local/reader-Ab12Cd/prepared`. Use your own session name and omit the trailing slash. For example, a folder called `prepared` needs two unused names, `prepared` and `.collect-prepared`. Start the folder name with a letter or digit. Use letters, digits, spaces, hyphens or underscores.

```bash
collect_inputs
```

**Simulated output** · Last two lines of a successful preparation download.

```text
Collector exit: 2
Local check passed. The preparation plan, receipt and manifest match.
```

Keep both printed paths private. The first folder contains receipts, the manifest and logs. Its companion holds the destination name, original CLI output and exit code. The weights, questions and staging files stay on the Volume.

**Partial download?** A readable manifest can survive a failed transfer. Preserve both folders. After resolving the problem and confirming preparation completed, repeat only the download into a new path such as `prepared-2`. For conflicting records, consult the owner before any further transfer.

## 4. Inspect the inputs you prepared

**Local, free** · Enter the full path to the folder containing `collection.json`, including your session directory and any alternate folder name. A name like `prepared` alone is insufficient. This loads all the shortcuts for Units 4 and 5 and restores `prepared_dir` in a fresh session.

```bash
source scripts/reader_preparation.sh && check_inputs
```

The shortcut matches your local submission to the registry snapshot, the worker's plan and receipt, and the complete manifest. It checks the transfer records when available. Older downloads can lack the companion folder. A disk-only check cannot confirm the original CLI outcome. Investigate unexpected loss with the owner.

**Expected output** · After the path and preparation fingerprint, look for these [model checks](../../experiment/reader_assets.py).

- `meta-llama/Llama-3.2-3B-Instruct` at `0cb88a4f764b7a12671c53f0838cd831a0843b95`.
- The `llama3_json` parser interprets tool calls. The fixed-date chat template keeps the date constant between evaluations. Its SHA-256 starts with `a71867480844`. The shortcut compares the full fingerprint.

The last six lines describe the question files.

```text
eval_main.jsonl 64
eval_main.parquet 64
eval_smoke.jsonl 8
eval_smoke.parquet 8
train_main.parquet 256
train_smoke.parquet 16
```

<details>
<summary>Where are the actual files?</summary>

The four paths in `profile.json` are relative to the Volume mounted at `/data`. `paths.model` holds the weights, tokenizer and template. `paths.staging` retains the Calc-X archive and extracted train and test files for verification. `paths.data` holds the prepared files. The experiment root under `paths.output` holds receipts and logs.

</details>

## Connect this to reinforcement learning

A **panel** is an ordered set of questions. The smaller smoke panels support quick checks. Use this table even if you have no account.

| Panel | Rows | Purpose |
|---|---:|---|
| `train_main` | 256 | Training pool |
| `train_smoke` | 16 | First 16 training cases |
| `eval_main` | 64 | Same questions before and after training |
| `eval_smoke` | 8 | Separate evaluation cases |

**Answer to the opening prediction** · Each method runs 2 updates × 8 questions × 4 attempts = **64 training episodes**. That's only 16 question slots. Four attempts at one question let [GRPO compare rewards within a group](../learning/04-grpo-step-by-step.md). They don't add four distinct questions.

**Change one thing on paper** · Keep 32 attempts per update and try each question twice. How many question slots fit now? What comparison gets smaller?

You can fit 16 questions per update. Each group now has just two rewards to compare. If both attempts earn the same reward, the group supplies no relative reward signal. [Unit 6](07-launch-and-monitor.md) shows what happened in the recorded updates.

### Optional exercise

**Predict** · How many distinct question IDs appear across all six files? Count from the table. With a selected download, check your prediction locally.

```bash
count_cases
```

```text
Distinct case IDs: 328
```

**Why 328?** The 16 training smoke IDs repeat the first 16. Each evaluation JSONL file repeats its Parquet IDs in order. That leaves 256 + 64 + 8. Seed 329 fixes selection for the same inputs. Preparation reserves the 72 evaluation cases first and excludes overlaps from training. Only `question` goes into the prompt. The verifier keeps `result` to score the final answer.

These checks cover the recorded IDs. Unit 5 checks actual bytes and rows. The [historical data comparison](evidence-reference.md#historical-matching-build-limits-and-next-seams) is separate. Your run keeps its own identity.

## Check your work

- [ ] The completed preparation receipt matches my plan and call.
- [ ] My recorded folder has an error-free collection and a matching manifest.
- [ ] The model, template and [prepared panels](evidence-reference.md#prepared-inputs-and-worker-identities) match the expected inputs.

Before training, keep this shell and `prepared_dir` for Unit 5. After a confirmed launch, skip binding and submissions. You can [revisit the saved calculator check](06-bind-and-preflight.md#reopen-the-saved-calculator-check-offline) offline. Storage charges can continue. [Review retention](09-recover-and-retain.md#retain-the-evidence) before leaving an allocation idle.

[Previous · Describe your run and set a budget](04-profile-and-allocation.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Check that everything is ready](06-bind-and-preflight.md)
