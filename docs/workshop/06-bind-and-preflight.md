<a name="workshop-6--bind-the-asset-manifest-and-pass-preflight"></a>

# Check that everything is ready

**[Run on Modal](../READER_TRAINING.md)** · Unit 5 of 8 · Next · [Launch training and watch it](07-launch-and-monitor.md)

**What can you learn about the agent before running the model?**

In [Unit 4](05-prepare-assets.md) you checked a list of files. Now you'll put that list into a training plan and ask a CPU worker to check the actual files, software and calculator. That check is called **preflight**.

| Time | Cost | Accounts |
|---|---|---|
| [2-minute calculator exercise](#optional-exercise) | Free to read | None |
| Bind the inputs, a few minutes | Free locally | No login needed |
| Preflight varies with the build and file checks | Build and CPU can cost money | Modal, Hugging Face and W&B |

**Predict** · The calculator returns 20 for `(2 + 3) * 4`. Have you shown that Llama can use it?

**Before you begin** · Keep the same clean commit, interactive Bash terminal, `reader` shortcut, funded profile and selected `prepared_dir`. You'll need the preparation plan and its submission receipt. Storage charges can continue.

**New terminal?** [Restore the main session](09-recover-and-retain.md#restore-the-local-session), then repeat [Unit 4 Step 4](05-prepare-assets.md#4-inspect-the-inputs-you-prepared). That command loads the shortcuts and selects the exact collection, including any alternate folder name. If you can't identify it, reconcile the collections with the owner first.

**Already launched?** Skip binding and submission. [Reopen the saved calculator check](#reopen-the-saved-calculator-check-offline) offline. For an uncertain launch, [check the original operation](09-recover-and-retain.md#if-a-check-or-submission-fails).

## 1. Make a plan for these exact inputs

The preparation plan says **where** to put the files. The training plan adds **which files** to use. Including the entire manifest is called **binding**. Changing the manifest changes the new plan's fingerprint even if the experiment folder stays the same.

**Local, free** · Choose the path that matches your session. Both paths recheck the selected collection and validate both plans.

- Type `create` once to run `reader plan --assets` with the selected manifest. If creation fails or the file already exists, keep every file and investigate before proceeding.
- Type `resume` for a known saved training plan. This skips creation and compares the saved plan to the entire selected manifest. A creation error needs investigation before you can trust an existing plan.

```bash
bind_inputs
```

**Illustrative last line** · Record the full 64-character fingerprint printed in place of the placeholder.

```text
Verified training plan: <training fingerprint>
```

The [shortcut](../../scripts/reader_preparation.sh) saves this value in `bound_sha`. Check the CLI summaries before continuing.

| Compare | Expect |
|---|---|
| Preparation hash | Same as Unit 4 |
| Training hash | Different from preparation |
| Training creation and validation | Same hash |
| On resume | Same saved training hash and same complete manifest |
| Source, profile and root | Unchanged |

Both validations should report `valid: true` and `offline: true`. Only the training plan has `training_admissible: true`. Its local inputs are complete. Ownership and availability remain `UNVERIFIED` because neither command contacted Modal.

If validation fails, check your original profile, commit and collection. [Find the original checkout](09-recover-and-retain.md#find-the-original-checkout) if the revision changed. Preserve both plans.

## 2. Verify the Volume in the worker environment

**Predict** · The model bytes match. Can a package update still block training?

Yes. On [December 13, 2026](../READER_QUALIFICATION_2026-12-13.md#first-preflight-failure-and-recovery), the first allocation passed asset verification. Google API Core was 2.46.1 instead of 2.44.0 and TensorBoard was 2.22.0 instead of 2.21.0. Preflight blocked the run before any GPU stage. The [replacement allocation](../READER_QUALIFICATION_2026-12-13.md#replacement-preparation-and-preflight) passed with the reviewed versions.

<details>
<summary>What does the CPU worker actually check?</summary>

The [preflight worker](../../experiment/reader_preflight.py) reads the weights to check their fingerprints without running the model.

- **Data** · Reproduce selection from the staged inputs. Check bytes, ordered IDs, questions, answers and separation of training and evaluation cases.
- **Software** · Check the packaged source, pinned Agent Lightning checkout, backend files, package versions and dependency conflicts.
- **Model access** · Load the local tokenizer, verify special tokens and the chat template, then read the pinned Hugging Face revision metadata.
- **Project access** · Find the existing W&B project among those the worker can read.
- **Task** · Verify that the scorer accepts a matching answer and rejects a wrong one. Check the calculator's input format, a valid expression and the expected error for an unknown symbol. [Follow a calculator attempt](../learning/02-follow-one-calculator-task.md)

</details>

### Check for previous work

Successful preparation normally leaves an `asset-allocation` reservation in the Dict. Keep it. That reservation alone does not block preflight. A `submission:preflight:<root>` entry records an attempt to submit preflight for this experiment directory.

| What you can verify | Next action |
|---|---|
| First preflight, no unresolved work | [Submit once](#submit-once) |
| Confirmed preflight submission | [Check the worker's receipt](#check-the-workers-receipt) |
| Uncertain submission or possible launch | [Investigate in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails) |

Even an empty, unreadable or `unknown` local `training-submission.json` needs investigation. Never resubmit or cancel to diagnose uncertainty. [Stop owned work](09-recover-and-retain.md#stop-an-owned-operation) only to deliberately interrupt the correct plan.

### Save and interpret status

The [status shortcut](../../scripts/reader_preparation.py) checks the plans and folder, runs one read-only `reader status` query and saves a fresh report. Both commands below use it. The top-level `plan_sha256` identifies the **query**. Two plans can use the same experiment root, so the worker must also identify **what it checked**.

| Under `operations.preflight` | Required after preflight |
|---|---|
| `submission` | Submitted for the training plan |
| `result` | Completed for that plan and call |
| `result.result` | Checks passed for that plan |

**Already submitted?** After restoring and binding with `resume`, skip the next billable step. Go directly to [Check the worker's receipt](#check-the-workers-receipt).

### Submit once

> **Online, billable CPU work** · Recheck the [Modal context](03-provider-accounts.md#1-select-a-modal-workspace-and-environment) and funding. Preflight requests 4 CPUs and 16 GiB of memory. A build can also cost money. A status query cannot rule out every stop flag or reservation. If any history is unresolved, [investigate](09-recover-and-retain.md#if-a-check-or-submission-fails).

For a **first submission** only, run this block. The `&&` allows submission only after the read-only check succeeds. Keep interactive Bash open without `set -e`.

```bash
preflight_status before &&
    reader preflight --plan "$train_plan" --out "$reader_dir/preflight-submission.json"
```

Look for `Preflight: no submission recorded for this root` followed by the CLI receipt with `submitted`, the training fingerprint and a `call_id`. During a build, `unknown` can appear while the original command runs. If it exits without confirmation, keep the receipt and reconcile with the owner.

### Check the worker's receipt

**Online, read only** · In a restored terminal, [recheck the profile, workspace, environment and credential overrides](03-provider-accounts.md#1-select-a-modal-workspace-and-environment) first. After confirmed submission, check the original call.

```bash
preflight_status after
```

**Simulated output** · Your path and fingerprint will differ.

```text
Report: <session>/preflight-status-<suffix>
CLI exit: 2
Preflight: completed and passed for <training fingerprint>
```

The client can return 2 for incomplete GPU evidence or for a command error. Use the local verdict after the exit code.

- **Pending** · Repeat only `preflight_status after` while the same call is confirmed pending or running.
- **Failed, missing or conflicting** · Keep the report and [investigate in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). Check package evidence for version drift and the project and Secret for access errors.
- **Completed and passed** · Match the printed fingerprint to Step 1 and record this `Report` path. The shortcut checks the worker receipt and inner result against the training plan. Preparation keeps its own fingerprint.

At launch the client separately compares the registry receipt with `preflight/receipt.json` on the Volume. The status query alone cannot establish that durable match.

### Optional exercise

**Local, free** · One calculator reply reports a tool error. Predict whether preflight should pass. After a successful check, inspect the two requests in your saved report. Without a run, use the example below.

```bash
show_probe
```

**Simulated output** from the two [calculator probes](../../experiment/reader_calculator.py).

```text
(2 + 3) * 4 -> 20
Tool error: False Check passed: True
unknown_reader_symbol + 1 -> Error executing tool calculate: Unknown identifier: unknown_reader_symbol
Tool error: True Check passed: True
```

**Answer** · Both checks pass. The second reply says `Unknown identifier` because the request deliberately uses an unknown symbol. An ordinary number in response would fail the check.

**Who chose the expression?** The probe supplied both requests. Llama has yet to choose a tool, read its reply or submit an answer for a reward. In [Unit 6](07-launch-and-monitor.md), watch for the first baseline evaluation, where the model makes those choices. W&B writes, inference, optimization, checkpoint reload and learning remain unverified at preflight.

### Reopen the saved calculator check offline

**Returning readers only** · Use the original clean commit. In a fresh terminal, [restore your session](09-recover-and-retain.md#restore-the-local-session) and [select the preparation download](05-prepare-assets.md#4-inspect-the-inputs-you-prepared). Skip binding, status queries and submissions.

```bash
show_probe saved
```

Enter the full `Report` path you recorded after preflight passed, then the training fingerprint from Step 1. Expect the [same two replies](#optional-exercise). This checks the saved files, including any launch receipt. It cannot tell you whether training is running now. If the records disagree, [investigate in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails).

## Check your work

- [ ] Both plans validate and the training plan contains the exact selected manifest.
- [ ] The query, submissions, call IDs and worker results agree with the right plans.
- [ ] Preflight passed for the training fingerprint. No unresolved or previously launched work remains.

Keep `train_plan`, the two submission receipts and your original files. If you change terminals before launch, follow **New terminal?** above, run `bind_inputs` with `resume`, then run `preflight_status after` for a confirmed preflight. [Unit 6](07-launch-and-monitor.md) starts the supervisor and the first GPU evaluation.

[Previous · Prepare the model and questions](05-prepare-assets.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Launch training and watch it](07-launch-and-monitor.md)
