<a name="workshop-6--bind-the-asset-manifest-and-pass-preflight"></a>

# Check that everything is ready

**[Run on Modal](../READER_TRAINING.md)** · Unit 5 of 8 · Next · [Launch training and watch it](07-launch-and-monitor.md)

**How do I know the worker checked this exact plan?**

You'll make a training plan that includes the manifest from [Unit 4](05-prepare-assets.md). Then you'll ask a CPU worker to compare that plan with the files and software on Modal. This check is called **preflight**.

**Predict** · If the calculator returns 20 for `(2 + 3) * 4`, have you shown that Llama can use it?

**Before you begin** · Keep the same clean commit, Bash terminal, `reader` shortcut, funded profile and accounts. You'll need the preparation plan, submission receipt and the exact collection directory you verified. Planning is offline. Preflight is billable. The first GPU stage comes in Unit 6.

**New terminal?** [Restore the main session](09-recover-and-retain.md#restore-the-local-session), then repeat [Unit 4 Step 4](05-prepare-assets.md#4-inspect-the-inputs-you-prepared) to restore `check_inputs` and select `prepared_dir`. Use your recorded path, including any alternate folder name. If you can't identify it, stop and reconcile the collections.

## 1. Make a plan for these exact inputs

The preparation plan says where to put the files. The training plan also records which files to use. **Binding** means including the entire manifest in the new plan. Changing the manifest changes the plan fingerprint, even if the experiment directory stays the same.

**Local** · First validate the preparation plan and check the collection again. The block does both, then asks you to choose one path.

- **`create`** for the first plan. `reader plan --assets` reads the selected manifest and writes a new file. If the file exists or creation fails, stop. Keep all files.
- **`resume`** only for a known saved training plan. Skip creation and check the existing file against the selected manifest. Never use resume to dismiss a creation error.

The function stops on a failed creation, even if an older plan is present. It checks the full manifest on both paths. A successful check records the training fingerprint in `bound_sha` for Step 2.

<details>
<summary>Required · Copy the bind_inputs function once per Bash session</summary>

```bash
train_plan="$reader_dir/training-plan.json"
bind_inputs() {
    local mode
    unset bound_sha
    reader validate --plan "$prep_plan" || return 1
    check_inputs || return 1
    read -r -p 'Type create or resume: ' mode || return 1
    if [[ $mode == create ]]
    then
        reader plan --assets "$prepared_dir/prepare/assets.json" \
            --out "$train_plan" || return 1
    elif [[ $mode != resume ]]
    then
        echo 'Stop. Choose create or resume.'
        return 1
    fi
    reader validate --plan "$train_plan" || return 1
    bound_sha=$(.venv/bin/python - "$prep_plan" "$train_plan" "$prepared_dir" <<'PY'
from pathlib import Path
import sys
from experiment.reader_assets import read
from experiment.reader_contract import digest

before, after, folder = map(Path, sys.argv[1:])
try:
    p, t = read(before), read(after)
    for key in ("source", "profile", "root"):
        if p[key] != t[key]:
            sys.exit("Stop. Plans differ in " + key + ". Check the session.")
    if t["assets"] != read(folder / "prepare/assets.json"):
        sys.exit("Stop. Training plan uses a different manifest. Check the folder.")
    if t["training_admissible"] is not True or digest(p) == digest(t):
        sys.exit("Stop. Check the selected plans.")
    print(digest(t))
except (OSError, ValueError, KeyError, TypeError):
    sys.exit("Stop. Recover the original plans and collection in Unit 8.")
PY
    ) || return 1
    printf 'Verified training plan: %s\n' "$bound_sha"
}
```

</details>

**Run the local checks.** If you restored a session with a saved training plan, choose `resume`.

```bash
bind_inputs
```

**Check the output.** Stop on any error, including a missing file or stale plan. Compare the original profile, commit and selected folder. Never edit an existing plan to make it pass.

| Compare | Expect |
|---|---|
| Preparation hash | Same as Unit 4 |
| Training hash | Different from preparation |
| Training creation and validation | Same hash |
| On resume | Same saved training hash and same complete manifest |
| Source, profile and root | Unchanged |

Record both hashes. Both validations should report `valid: true` and `offline: true`. Only the training plan has `training_admissible: true`. Its local inputs are complete. Ownership and availability remain `UNVERIFIED` because neither command contacted Modal.

## 2. Verify the Volume in the worker environment

The worker reads the weight files to check their fingerprints without running the model. It also checks the following.

- **Data** · Reproduce selection from the staged inputs. Check file bytes, ordered IDs, questions, answers and separation of training and evaluation cases.
- **Software** · Check the packaged source, pinned Agent Lightning checkout, backend files, package versions and dependency conflicts.
- **Model access** · Load the local tokenizer, verify special tokens and the chat template, then read the pinned Hugging Face revision metadata.
- **Project access** · Find the existing W&B project among those the worker can read.
- **Task** · Check that the verifier accepts a matching answer and rejects a wrong one. Check the calculator's input format, a valid expression and the expected error for an unknown symbol. [Follow a calculator attempt](../learning/02-follow-one-calculator-task.md)

**Historical example** · On [December 13, 2026](../READER_QUALIFICATION_2026-12-13.md#first-preflight-failure-and-recovery), the first allocation passed asset verification. Google API Core was 2.46.1 instead of 2.44.0 and TensorBoard was 2.22.0 instead of 2.21.0. Preflight blocked the run before any GPU stage.

### Check for previous work

Successful preparation normally leaves an `asset-allocation` reservation in the Dict. Keep it. It does not block the first preflight.

A `submission:preflight:<root>` entry records an attempt to submit preflight for this experiment directory. If the outcome is uncertain, [reconcile in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails).

**Stop if training might already have started.** Even an empty, unreadable or `unknown` local `training-submission.json` needs investigation. Never resubmit or cancel to diagnose uncertainty. [Stop owned work](09-recover-and-retain.md#stop-an-owned-operation) only to request deliberate cancellation with the correct plan.

### Save and interpret status

**Online, read only** · `reader status` saves a snapshot of the registry when you redirect its output. Use interactive Bash without `set -e`. Before launch, exit 2 with a usable report and `evidence_complete: false` is expected. An error instead of JSON can also return 2.

The top-level `plan_sha256` identifies the query. The registry looks up work by action and experiment root. Two plans can share a root. Check the worker's fingerprint too.

Read these fields under `operations.preflight`.

| Field | Required after preflight |
|---|---|
| `submission` | Submitted for the training plan |
| `result` | Completed for that plan and call |
| `result.result` | Checks passed for that plan |

Use `before` to check for existing work before the first submission. Use `after` to inspect a confirmed submission. The function prints the saved path, the CLI exit code and a local summary. It checks the preparation and preflight receipts against their own plans.

<details>
<summary>Required · Copy the preflight_status function once per Bash session</summary>

```bash
preflight_status() {
    local mode=$1 rc=0 launch="$reader_dir/training-submission.json"
    unset status_file
    if [[ -z ${bound_sha:-} ]]
    then
        echo 'Stop. Run bind_inputs in Step 1.'
        return 1
    fi
    if [[ -e $launch || -L $launch ]]
    then
        echo 'Stop. Local launch receipt exists. Reconcile in Unit 8.'
        return 1
    fi
    status_file=$(mktemp "$reader_dir/preflight-status-XXXXXX") || return 1
    reader status --plan "$train_plan" > "$status_file" || rc=$?
    printf 'Report: %s\nCLI exit: %s\n' "$status_file" "$rc"
    .venv/bin/python - "$prep_plan" "$train_plan" "$status_file" "$bound_sha" "$mode" "$rc" <<'PY'
from pathlib import Path
import sys
from experiment.reader_assets import read
from experiment.reader_contract import digest

prep, train, report = map(Path, sys.argv[1:4])
sha, mode, rc = sys.argv[4:]

def stop(reason):
    sys.exit("Stop. " + reason + " Reconcile in Unit 8.")

def receipt(action, name, expected):
    op = ops[action]
    sent = read(train.parent / (name + "-submission.json"))
    if sent != op["submission"] or sent["status"] != "submitted":
        stop("Check the submission for " + action + ".")
    call = sent["call_id"]
    if not isinstance(call, str) or not call or sent["action"] != action or sent["plan_sha256"] != expected:
        stop("Check the submission identity for " + action + ".")
    done = op["result"]
    if done is None and action == "preflight":
        sys.exit(f"Preflight: pending for {call}. Confirm call activity before polling.")
    if not done or done["action"] != action or done["call_id"] != call:
        stop("Missing or conflicting worker receipt for " + action + ".")
    if done["plan_sha256"] != expected:
        stop("Wrong worker plan for " + action + ".")
    if done["status"] != "completed":
        stop(action + " status: " + str(done["status"]) + ".")
    return done["result"]

if rc != "2":
    stop("Unexpected CLI exit before launch.")
try:
    data, training = read(report), read(train)
    ops = data["operations"]
    if data["plan_sha256"] != sha or digest(training) != sha or data["evidence_complete"] is not False:
        stop("Wrong plan or unexpected evidence state.")
    launch = train.parent / "training-submission.json"
    if launch.exists() or launch.is_symlink():
        stop("Local launch receipt exists.")
    empty = {"submission": None, "result": None}
    if data["index"] is not None or ops["launch"] != empty:
        stop("Check existing launch activity.")
    if receipt("prepare", "preparation", digest(read(prep))) != training["assets"]:
        stop("Preparation differs from the bound inputs.")
    if mode == "before":
        local = train.parent / "preflight-submission.json"
        if local.exists() or local.is_symlink() or ops["preflight"] != empty:
            stop("Existing or uncertain preflight. Check its status.")
        print("Preflight: no submission recorded for this root")
    elif mode == "after":
        check = receipt("preflight", "preflight", sha)
        if check["status"] != "passed" or check["plan_sha256"] != sha:
            stop("Check the inner preflight result.")
        print("Preflight: completed and passed for", sha)
    else:
        stop("Expected before or after.")
except (OSError, ValueError, KeyError, TypeError, AttributeError):
    stop("Missing or invalid JSON, receipt or field. Inspect the saved files.")
PY
}
```

</details>

**Already have a confirmed preflight submission?** First copy the `preflight_status` function above into your current Bash session. Skip only the billable **Submit once** step. Go to [Check the worker's receipt](#check-the-workers-receipt) and run `preflight_status after`.

### Submit once

> **Online, billable CPU work** · Recheck the [Modal context](03-provider-accounts.md#1-select-a-modal-workspace-and-environment) and funding. A build can also cost money. A status query cannot rule out every stop flag or reservation. If any history is unresolved, stop and [investigate](09-recover-and-retain.md#if-a-check-or-submission-fails).

Only for a **first submission**, run the following. The `&&` allows submission only if the status check succeeds.

```bash
preflight_status before &&
    reader preflight --plan "$train_plan" --out "$reader_dir/preflight-submission.json"
```

Expect `Preflight: no submission recorded for this root` followed by the CLI submission receipt with `submitted`, the training fingerprint and a `call_id`. During a build, `unknown` can appear while the original command runs. If it exits without confirmation, preserve the receipt and reconcile.

### Check the worker's receipt

**Online, read only** · For a confirmed submission, run this check before proceeding to Unit 6.

```bash
preflight_status after
```

**Illustrative local summary** · The path and fingerprint vary. The saved file contains the original CLI JSON.

```text
Report: <session>/preflight-status-<suffix>
CLI exit: 2
Preflight: completed and passed for <validated training fingerprint>
```

- **Pending** · Repeat only `preflight_status after` while the same call is confirmed pending or running.
- **Failed, missing or conflicting** · Keep the report and [investigate in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). Check package evidence for version drift and the project and Secret for access errors.
- **Completed and passed** · Match the printed fingerprint to Step 1. The check requires `operations.preflight.result.plan_sha256` and the inner fingerprint to match the validated training plan. Preparation keeps its own fingerprint.

At launch the client separately compares the registry receipt with `preflight/receipt.json` on the Volume. The status query alone cannot establish that durable match.

### Optional exercise

**Local** · After a pass, inspect the two calculator requests in your saved report. Which response looks like a failure?

```bash
.venv/bin/python - "$status_file" <<'PY'
import sys
from experiment.reader_assets import read

try:
    done = read(sys.argv[1])["operations"]["preflight"]["result"]
    checks = done["result"]["task_probe"]["checks"]
    if len(checks) != 2:
        sys.exit("Stop. Check the two calculator probes in your report.")
    for check in checks:
        reply = check["observed"]
        print(check["request"]["expression"], "->", reply["result"][0]["content"])
        print("Tool error:", reply["is_error"], "Check passed:", check["valid"])
except (OSError, ValueError, KeyError, TypeError, IndexError):
    sys.exit("Stop. Check the saved report and preflight result with Unit 8.")
PY
```

**Prediction answer** · The calculator should return `20` for `(2 + 3) * 4` and report an unknown identifier for `unknown_reader_symbol + 1`. Both checks pass because the second request deliberately tests error handling. The probe supplies each expression. Llama has yet to choose a tool or generate an answer. W&B writes, inference, optimization, checkpoint reload and learning remain unverified.

## Check your work

- [ ] Both plans validate and the training plan contains the exact selected manifest.
- [ ] The query, submissions, call IDs and worker results agree with the right plans.
- [ ] Preflight completed and passed for the training fingerprint. No unresolved or previously launched work remains.

You have checked the inputs and the worker environment for a specific training plan. Keep `train_plan` and both submission receipts. If you changed shells after a confirmed submission, follow **New terminal?** at the top of this page. Copy and run `bind_inputs`. Choose `resume` at the prompt, then copy `preflight_status` and run `preflight_status after` without resubmitting. If inputs changed, stop and reconcile them before continuing. [Unit 6](07-launch-and-monitor.md) starts the supervisor and the first GPU evaluation.

[Previous · Prepare the model and questions](05-prepare-assets.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Launch training and watch it](07-launch-and-monitor.md)
