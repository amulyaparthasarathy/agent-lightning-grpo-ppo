<a name="workshop-5--create-storage-and-prepare-model-and-data"></a>

# Prepare the model and questions

**[Run on Modal](../READER_TRAINING.md)** · Unit 4 of 8 · Next · [Check that everything is ready](06-bind-and-preflight.md)

**Which model and questions will GRPO and PPO-MC share?**

You'll ask a Modal CPU worker to prepare one starting model and one set of calculator problems for both methods. If they start from different weights or face different test questions, a score difference could come from the inputs. You'll bring back a **manifest**, a list of files, fingerprints and question IDs, and check it against the worker's result.

**Predict** · If the training pool has 256 questions, will each method try all 256 in this run?

## Before you begin

Use the repository root, clean commit and funded `profile.json` from [Unit 3](04-profile-and-allocation.md). You can skip optional practice.

**New terminal?** [Restore the existing Bash session](09-recover-and-retain.md#restore-the-local-session) first. You'll need `reader`, `reader_dir`, `reader_profile`, `prep_plan` and `MODAL_PROFILE`. Resume at the first unfinished step. If setup or submission might already have happened, [reconcile the existing work](09-recover-and-retain.md#if-a-check-or-submission-fails) before creating anything.

**Local** · Validate the preparation plan, check that your profile selects `calculator-v1` and restore the environment name for the Secret listing. Unit 8 does not restore `reader_env`.

```bash
reader validate --plan "$prep_plan" &&
reader_env=$(.venv/bin/python - "$reader_profile" "$prep_plan" <<'PY'
from pathlib import Path
import sys
from experiment.reader_assets import read

profile, plan = map(Path, sys.argv[1:])
p = read(profile)
if profile.name != "profile.json" or p["fixture"] or p["task"] != "calculator-v1":
    sys.exit("Stop. Select your Unit 3 calculator profile.")
if read(plan)["assets"] is not None:
    sys.exit("Stop. Select the preparation plan.")
print(p["modal"]["environment"])
PY
) && printf 'Environment: %s\n' "$reader_env"
```

Stop on any error. Expect your Unit 3 `plan_sha256`, the fingerprint of the whole plan, and `training_admissible: false`.

**Online** · [Recheck the Modal profile and workspace](03-provider-accounts.md#1-select-a-modal-workspace-and-environment). Match the printed environment to your worksheet and [list the Secret there](03-provider-accounts.md#4-create-the-secret-in-the-exact-modal-environment) using `--env "$reader_env"`. You'll need the approved Hugging Face account and W&B project from Unit 2.

## 1. Create the two resources once

A **Volume** keeps files after the worker exits. A **Dict** is a key/value store. The lab calls it the registry and uses it to record reservations, submissions and results. Later, Bash collects evidence from both resources into local files.

```mermaid
flowchart TD
    B["Local Bash client"] -->|Submit| C["Modal CPU worker"]
    B -->|Reserve| D["Modal Dict"]
    C -->|Result| D
    C -->|Files| V["Modal Volume"]
    D -->|Status| L["Local<br/>files"]
    V -->|Manifest and logs| L
    style B fill:none,stroke:none
    style L fill:none,stroke:none
```

> **Online, one time.** Storage can cost money and charges can continue after compute stops. Proceed only with funding and two unused names. Let setup create both resources.

```bash
reader setup --plan "$prep_plan"
```

Expect `status: resources_created`. [Setup](../../scripts/reader_training.py) checks the authenticated workspace and asks Modal to verify that the named Secret contains `HF_TOKEN` and `WANDB_API_KEY`. It requests a [v2 Volume](https://modal.com/docs/guide/volumes#volumes-v2) first, then creates the Dict in the same environment. Key presence alone cannot prove access.

**Only the Volume exists?** Stop. Setup refuses an existing name, so repeating it cannot finish the pair. Keep both names and inspect them in the intended environment with Unit 8. Existing v1 allocations still support status, collection and cancellation of owned work.

## 2. Submit CPU preparation

A **submission receipt** records the request. Its `call_id` identifies the remote call. The worker writes a separate receipt when it runs, under the experiment root in `prepare/` on the Volume.

> **Billable build and CPU work.** Preparation requests 4 CPUs and 16 GiB of memory. A build or a failed attempt can cost money. GPU work starts in Unit 6. Submit once, only after successful setup.

```bash
reader prepare --plan "$prep_plan" --out "$reader_dir/preparation-submission.json"
```

Leave the command running through any build. Expect `submitted`, your preparation fingerprint and a call ID in `preparation-submission.json`. Check `ownership.volume_backend_version` for the backend Modal actually returned. Setup's `version=2` was the request.

The client can reserve `asset-allocation` before a local receipt exists. Changing the attempt number cannot clear that reservation. If the command exits without acknowledgment, keep the files and [reconcile the call](09-recover-and-retain.md#if-a-check-or-submission-fails). Never repeat preparation or cancel a call to diagnose uncertainty. [Stop an owned operation](09-recover-and-retain.md#stop-an-owned-operation) only when you intend to cancel it, using the plan that submitted it.

## 3. Wait for preparation and collect its manifest

**Online, read only** · `reader status` asks the registry what happened. Use interactive Bash without `set -e` for both `status` and `collect`. Exit 2 with a usable JSON report and `evidence_complete: false` is expected because the six GPU stages haven't finished. An error message instead of a report also returns 2. In that case stop and [diagnose the failure](09-recover-and-retain.md#if-a-check-or-submission-fails).

This saves each report separately and checks the submission and worker against your plan. A **pending** call here means a confirmed submission with no result yet.

<details>
<summary>Required · Copy the preparation_status function once per Bash session</summary>

```bash
preparation_status() {
    local file rc=0
    file=$(mktemp "$reader_dir/prepare-status-XXXXXX") || return 1
    reader status --plan "$prep_plan" > "$file" || rc=$?
    printf 'Report: %s\nCLI exit: %s\n' "$file" "$rc"
    .venv/bin/python - "$prep_plan" "$file" "$rc" <<'PY'
from pathlib import Path
import sys
from experiment.reader_assets import read
from experiment.reader_contract import digest

path, file, rc = sys.argv[1:]
if rc != "2":
    sys.exit("Stop. Unexpected exit before launch. Check Unit 8.")
try:
    report = read(file)
    sha = digest(read(path))
    ops = report["operations"]
    if report["plan_sha256"] != sha or report["evidence_complete"] is not False:
        sys.exit("Stop. Check the query and original plan in Unit 8.")
    if report["index"] is not None or ops["launch"] != {"submission": None, "result": None}:
        sys.exit("Stop. Reconcile possible launch activity in Unit 8.")
    sent = read(Path(path).parent / "preparation-submission.json")
    op = ops["prepare"]
    if sent != op["submission"] or sent["status"] != "submitted":
        sys.exit("Stop. Reconcile the preparation submission in Unit 8.")
    call = sent["call_id"]
    if not isinstance(call, str) or not call or sent["action"] != "prepare" or sent["plan_sha256"] != sha:
        sys.exit("Stop. Check the original submission in Unit 8.")
    done = op["result"]
    if done is None:
        sys.exit(f"Preparation: pending for {call}. Confirm call activity.")
    if done["action"] != "prepare" or done["call_id"] != call or done["plan_sha256"] != sha:
        sys.exit("Stop. Reconcile conflicting receipts in Unit 8.")
    if done["status"] != "completed" or not done["result"]:
        sys.exit("Preparation failed or incomplete. Inspect the report with Unit 8.")
    print("Preparation: completed", call, sha)
except (OSError, ValueError, KeyError, TypeError):
    sys.exit("Stop. Missing or invalid report or receipt. Check Unit 8.")
PY
}
```

</details>

**Check progress** with this command.

```bash
preparation_status
```

Look for the saved path, CLI exit and `Preparation: completed` with your call ID and Unit 3 fingerprint. The top-level hash identifies your query. The check also requires `operations.prepare.result.plan_sha256` to match.

| What you see | What to do |
|---|---|
| Missing record after an attempt | Reconcile. Absence cannot rule out a reservation. |
| `unknown` during a build | Let the original terminal finish. |
| Still `unknown` after exit | Stop and reconcile. The worker may be running. |
| `submitted` with no result | Poll only while the matching call is confirmed pending or running. |
| `failed` | Preserve receipts and logs. Investigate the cause. |
| `completed` | Continue only if the plan and call checks passed. |

**Online download** · Check your transfer allowance. Downloads can cost money. Choose an unused directory inside your session, for example the path printed by the first command. The client creates it.

```bash
printf 'Example: %s/prepared\n' "$reader_dir"
read -r -p 'New collection directory: ' download &&
    reader collect --plan "$prep_plan" --out "$download"
```

Expect exit 2 with the incomplete evidence report here too. Keep the path. Only selected files such as logs, receipts and the manifest come back. The weights, questions and staging files stay on the Volume.

**Partial download?** A readable `prepare/assets.json` can survive another file's failed download. Preserve the directory. After resolving the cause and confirming preparation completed, repeat only the download into an unused path ending in `/prepared-2` inside your session. Never resubmit preparation to replace a download.

## 4. Inspect the inputs you prepared

**Local** · Paste the exact collection directory when prompted. Record the successful path with your session name. Unit 8 restores the main variables only. In a new terminal, restore them, validate the preparation plan and repeat this block with that same path. Never pick a directory by date. This compares the local submission, the registry snapshot in `collection.json` and the downloaded worker receipt. It also checks the whole manifest against the result.

<details>
<summary>Required · Copy the check_inputs function once per Bash session</summary>

```bash
check_inputs() {
    if [[ -z ${prepared_dir:-} ]]
    then
        echo 'Stop. Enter the exact collection directory.'
        return 1
    fi
    .venv/bin/python - "$prep_plan" "$prepared_dir" <<'PY'
from pathlib import Path
import sys
from experiment.reader_assets import read, validate_manifest
from experiment.reader_contract import digest

plan, folder = map(Path, sys.argv[1:])
try:
    p = read(plan)
    report = read(folder / "collection.json")
    op = report["operations"]["prepare"]
    sent = read(plan.parent / "preparation-submission.json")
    done = op["result"]
    sha = digest(p)
    if p["profile"]["fixture"] or p["profile"]["task"] != "calculator-v1" or p["assets"] is not None:
        sys.exit("Stop. Select your calculator preparation plan.")
    if report["collection_errors"] != [] or report["plan_sha256"] != sha:
        sys.exit("Stop. Incomplete collection or different plan. Review Step 3.")
    if not done or sent != op["submission"] or sent["status"] != "submitted":
        sys.exit("Stop. Check the submission and result in Unit 8.")
    for row in (sent, done):
        if row["action"] != "prepare" or row["plan_sha256"] != sha:
            sys.exit("Stop. Wrong preparation receipt. Review Step 3.")
    if not isinstance(sent["call_id"], str) or not sent["call_id"] or sent["call_id"] != done["call_id"]:
        sys.exit("Stop. Check the call IDs in Unit 8.")
    if done["status"] != "completed" or done != read(folder / "prepare/receipt.json"):
        sys.exit("Stop. Check the worker receipt in Unit 8.")
    assets = read(folder / "prepare/assets.json")
    if assets != done["result"]:
        sys.exit("Stop. Manifest differs from the result. Check the directory.")
    validate_manifest(assets)
    model = assets["model"]
    template = model["manifest"]["template_sha256"]
    if template != model["files"]["chat_template.jinja"]["sha256"]:
        sys.exit("Stop. Template fingerprint differs. Review the inputs.")
    print(folder, sha)
    print(model["id"], model["revision"], model["parser"])
    print("Template", template)
    for name, panel in assets["data"]["files"].items():
        print(name, panel["rows"])
except (OSError, ValueError, KeyError, TypeError, AttributeError):
    sys.exit("Stop. Missing or invalid collection or inputs. Review Step 3.")
PY
}
```

</details>

**Select and inspect** the exact directory containing `collection.json`.

```bash
read -r -p 'Exact collection directory: ' prepared_dir && check_inputs
```

Stop on any error. Expect the preparation hash and these [model checks](../../experiment/reader_assets.py).

- `meta-llama/Llama-3.2-3B-Instruct` at `0cb88a4f764b7a12671c53f0838cd831a0843b95`.
- `llama3_json` interprets tool calls. The fixed-date chat template formats messages so the date doesn't change between evaluations. Its SHA-256 starts with `a71867480844`. The block compares the full fingerprint.

The four paths in `profile.json` are relative to the Volume mounted at `/data`. `paths.model` holds the weights, tokenizer and template. `paths.staging` retains the Calc-X archive and extracted train and test files. Keep them for verification. `paths.data` holds the prepared files. The experiment root under `paths.output` holds receipts and logs.

A **panel** is an ordered set of questions. Small smoke panels support quick checks.

| Parquet panel | Rows | Purpose |
|---|---:|---|
| `train_main` | 256 | Training pool |
| `train_smoke` | 16 | First 16 training cases |
| `eval_main` | 64 | Before and after training |
| `eval_smoke` | 8 | Separate evaluation cases |

Seed 329 fixes selection for the same inputs. Preparation reserves the 72 evaluation cases first and excludes overlaps from training. Only `question` goes into the prompt. The verifier keeps `result` to score the final answer.

**Prediction answer** · No. Each method runs 2 updates × 8 questions × 4 attempts = **64 training episodes**. Both methods use the same 64 main evaluation questions before training and after loading their saved models.

### Optional exercise

Six files appear. How many distinct case IDs do they contain?

```bash
.venv/bin/python - "$prepared_dir/prepare/assets.json" <<'PY'
from experiment.reader_assets import read, validate_manifest
import sys

a = read(sys.argv[1])
validate_manifest(a)
panels = a["data"]["files"]
print(len({case for panel in panels.values() for case in panel["case_ids"]}))
PY
```

**Answer** · 256 + 64 + 8 = **328**. The 16 training smoke IDs repeat the first 16. Each evaluation JSONL file repeats its Parquet IDs in order. The validator checks these ID relationships. Unit 5 checks actual bytes and rows. The [historical data comparison](evidence-reference.md#historical-matching-build-limits-and-next-seams) is separate. Your run keeps its own identity.

## Check your work

- [ ] The completed preparation receipt matches my plan and call.
- [ ] My recorded folder has an error-free collection and a matching manifest.
- [ ] The model, template and [prepared panels](evidence-reference.md#prepared-inputs-and-worker-identities) match the expected inputs.

You've identified the inputs both methods will share. Keep `prepared_dir` and `check_inputs` for Unit 5.

[Previous · Describe your run and set a budget](04-profile-and-allocation.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Check that everything is ready](06-bind-and-preflight.md)
