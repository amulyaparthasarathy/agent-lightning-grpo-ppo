<a name="workshop-9--recover-your-terminal-stop-owned-work-and-retain-evidence"></a>

# Recover, stop and clean up

**[Run on Modal](../READER_TRAINING.md)** · Unit 8 of 8 · Next · [Read the experiment results](../learning/07-read-the-experiment-results.md)

**You closed your terminal during a build. Is the worker still running?**

Closing Bash loses local names such as `reader_dir`. The remote worker can keep running. Even after the last worker stops, the saved checkpoints can still cost money.

| Time | Cost | Accounts |
|---|---|---|
| [Storage exercise](#retain-the-evidence), 2 minutes | Free | None |
| [Restore a terminal](#restore-the-local-session), 2 minutes | Free locally | No login needed |
| [Investigate an uncertain call](#if-a-check-or-submission-fails), varies | Workers and storage may still incur charges | Original Modal workspace |

These times are estimates. If you control the allocation, you're the owner. Finished Unit 7? Go straight to [retention and cleanup](#retain-the-evidence).

```mermaid
flowchart TD
    A["Lost terminal"] --> B["Restore local names"]
    B --> C{"Know what happened?"}
    C -->|No| D["Match receipts and calls"]
    C -->|Yes| E{"Still active?"}
    E -->|Yes| F["Monitor the original call"]
    E -->|No| G["Review files and costs"]
```

## Restore the local session

**Local, free** · Open fresh interactive Bash at the original repository root with the Unit 1 Python environment. Use your saved session path, for example `.local/reader-Ab12Cd`. A newer folder could belong to a different run.

**Only reading a completed training download?** If the checkout changed, use [Unit 7's offline archive reader](08-collect-and-verify.md#read-an-older-download). Skip restoration and all online steps. For a preparation download from Unit 4, [find the original checkout](#find-the-original-checkout) instead.

**Predict** · You saved `profile.json` but haven't made a preparation plan. Will restoration switch your Modal login?

Load the [Bash shortcuts](../../scripts/reader_recovery.sh) into this terminal. `source` makes the commands available here. Expect no output. If it fails, [check the revision](#find-the-original-checkout).

```bash
source scripts/reader_recovery.sh
```

**Unfinished profile?** If `profile.json` is unreadable, preserve the original. Only repair an offline draft in your editor when there are no funded plans, receipts or attempted operations. Otherwise recover the original files with the owner. A failed restore clears the session variables and `reader`. Wait for a successful restore before running any Unit 3 commands.

Run the shortcut directly in this shell. At the prompt, enter the existing **session folder**, one level above your download.

```bash
restore_reader
```

**Example from a practice session** · Your path will differ.

```text
Local only. No preparation plan. Modal selection unchanged.
Selected file: /lab/.local/reader-Ab12Cd/practice-profile.json
```

**Answer** · No. The selected file tells `reader` which configuration to use. The separate `MODAL_PROFILE` variable tells the client which saved login to request. The [local check](../../scripts/reader_recovery.py) changes that variable only after validating the funded plan and checking the label. It never signs in.

| Result | What to check |
|---|---|
| Local only | Practice or draft. The previous Modal selection stays in place. |
| Template label | No automatic selection. Check the actual profile name in Unit 2. |
| Modal profile printed | Compare it, the expected workspace and environment, and each plan fingerprint with your notes. |
| Error or mismatch | Keep every file. Resolve the problem before continuing. A failed restore leaves the previous Modal selection in place. |

Restoration rebuilds `reader`, selects an absolute session path and clears earlier collection and stop choices. Funded sessions with validated plans need no practice copy. Optional practice is never required.

**Before any online action** · If no profile was selected, explicitly select your verified existing login. [Repeat the Unit 2 context checks](03-provider-accounts.md#1-select-a-modal-workspace-and-environment), including credential overrides, workspace and environment. For the Secret listing, set `reader_env` again. Use your [worksheet](03-provider-accounts.md#your-six-name-worksheet) before planning and the [first Unit 4 block](05-prepare-assets.md#before-you-begin) once you have a funded preparation plan. Keep identifiers and logs private.

### Find the original checkout

Your plans record the exact Git commit used to create them. Even a documentation change or a merge with identical files gives you a different commit. This check can stop before the inspector reads your download.

1. Keep the original session and any download folders in place. `Checkout changed` prints both commits. Compare `Saved commit` with your run notes. For `Uncommitted changes`, preserve your edits and use the revision in your notes. If you can't verify the revision, ask the allocation owner to confirm it before continuing.
2. Use the original checkout or a separate clean copy with the same Git origin. Run `git rev-parse HEAD` and `git status --short`. Expect the full saved commit and no file changes. Never discard work or edit a plan to make it match.
3. Follow the guide for that revision in a fresh terminal with its Python environment. [Restore the session](#restore-the-local-session). For prepared inputs, [select the Unit 4 folder](05-prepare-assets.md#4-inspect-the-inputs-you-prepared). For training results, [select the Unit 7 collection](08-collect-and-verify.md#select-your-collection). Use the original **absolute paths** for your session and download. No new plan, submission or repeat download is needed.

An older revision may predate the analysis commands. For a completed training download, try the [read-only archive exercise](08-collect-and-verify.md#read-an-older-download) from a newer clean checkout. For operations, follow the original guide. Copying newer scripts into the old checkout would change the source again.

### Choose your return point

Follow the last step you can verify. If a submission is uncertain, [investigate](#if-a-check-or-submission-fails) before following any link that can start work.

**Practice or unfinished setup**

- **Practice** · [Unit 1 Step 3](01-local-workspace.md#3-create-the-local-reader-session) explains the files you already have. Keep this folder. If the practice plan exists, compare its printed fingerprint with your notes and continue to [Unit 2](03-provider-accounts.md).
- **Draft** · Preserve the original and finish [Unit 3](04-profile-and-allocation.md) offline. For a typo in an offline plan use [a separate session](04-profile-and-allocation.md#found-a-typo-after-planning). If work might exist, recover the original files with the owner.

<details>
<summary>Practice only · I lost the terminal before making my first plan</summary>

After restoring the practice file, run this guarded version of [Unit 1 Step 4](01-local-workspace.md#step-4-preview-the-run) locally. Expect two matching plan fingerprints. On failure keep the files. Optional practice can be skipped.

```bash
practice="$reader_dir/practice-plan.json"
if [[ $reader_profile == "$reader_dir/practice-profile.json" &&
      ! -e $practice && ! -L $practice ]]
then
    reader plan --out "$practice" && reader validate --plan "$practice"
else
    echo 'Keep the existing files. Check the selected session.'
fi
```

</details>

**Funded run** · Keep the original profile, manifest, receipts, plans and partial downloads.

- **No submission yet** · [Start Unit 4](05-prepare-assets.md#before-you-begin). If both resources already exist, verify their identities with the owner and skip setup. For partial setup, use the table below.
- **Preparation submitted** · [Run preparation_status with prep_plan](05-prepare-assets.md#3-wait-for-preparation-and-collect-its-manifest). If the worker failed, preserve the report. If preparation completed but the download failed, fix the cause and repeat only the download into a new folder.
- **Prepared inputs available** · [Run check_inputs](05-prepare-assets.md#4-inspect-the-inputs-you-prepared) with your exact `prepared_dir`, including any alternate folder. **Before launch only** · [Run bind_inputs](06-bind-and-preflight.md#1-make-a-plan-for-these-exact-inputs) and choose `resume` for an existing training plan. This restores `bound_sha`.
- **Preflight submitted, training not yet launched** · Run the two shortcuts above to select your folder and resume the binding. [Review the status checks](06-bind-and-preflight.md#save-and-interpret-status), skip **Submit once**, then run [preflight_status after](06-bind-and-preflight.md#check-the-workers-receipt). Expect a matching result, a pending call or a reason to investigate. Never repeat preflight to recover the terminal.
- **Reservation attempted or uncertain** · [Check where the command stopped](#before-or-after-the-reservation). Skip binding and launch. [Check progress in Unit 6](07-launch-and-monitor.md#2-follow-one-job-through-its-three-workers). One method can fail while the other runs. After completion or confirmed inactive failure, [collect results in Unit 7](08-collect-and-verify.md#1-bring-the-evidence-home).
- **Revisit the exercises offline** · After a confirmed launch, [select your preparation download](05-prepare-assets.md#4-inspect-the-inputs-you-prepared). [Count the cases](05-prepare-assets.md#optional-exercise) or [reopen the saved calculator check](06-bind-and-preflight.md#reopen-the-saved-calculator-check-offline). Neither requires a new status query.
- **Results downloaded** · [Select the exact evidence_dir](08-collect-and-verify.md#select-your-collection) and run the local analyses. Even if the collector exited 0, a failed local check blocks analysis. Keep both the download and its `.collect-*` folder. Resolve contradictory reports with the owner before continuing.

## If a check or submission fails

**Predict** · A build lost its connection after it reserved the work. You have no call ID. Would a second submission tell you whether the first one started?

A reservation records intent. The worker may have started before its acknowledgment reached you. Preserve the session, CLI errors, app and call IDs. A second submission cannot resolve that uncertainty.

**Working on your own?** [Match the submission to a call](#match-a-submission-to-a-call) and check activity in Modal. If you can't account for the work, keep the records and pause new submissions.

| Symptom | First check |
|---|---|
| Only the Volume exists | Confirm both resource names and the environment with the owner. Setup refuses existing names. |
| Access denied | Verify workspace, environment, Secret keys, model approval and project membership. Read access doesn't prove write access. |
| Build failed or `unknown` | Let the original command finish. Keep build and package logs. Check costs even if no GPU started. |
| Existing output or reservation | Keep it. Changing the attempt cannot release `asset-allocation` or `qualification-allocation`. Normal preparation still allows a first preflight check. [If a reservation blocks another run](#when-a-reservation-blocks-another-run) |
| Collector exit 0, local check failed | Keep the download and its `.collect-*` folder. Compare the session, fingerprints and reports with the owner before analysis. No new transfer or online query is needed to inspect the mismatch. |
| Partial download | Review `collection_errors`. Preserve the folder. Diagnose the transfer before considering another download. |

### When a status query fails

**A failed read tells you nothing about the worker.** A shortcut creates a file before it asks Modal for status. If the connection fails, that file can be empty. Keep it and fix the query error first.

- **Waiting for a CPU worker?** Repeat only `preparation_status` for preparation or `preflight_status after` for a submitted preflight. If the `before` check failed and you know preflight was never submitted, repeat `preflight_status before` alone. Skip the submission blocks while investigating.
- **Certain you have never requested a training reservation?** If readiness flags an empty file or an early progress report, run [`preflight_status after`](06-bind-and-preflight.md#check-the-workers-receipt) again. In a new terminal, first [restore the session and resume the binding](#choose-your-return-point). Look for `completed and passed` with your training fingerprint. Run `check_launch_ready` alone in the same shell. If it passes, return to [Unit 6 Step 1](07-launch-and-monitor.md#step-1-confirm-what-will-run).
- **Launch attempted or uncertain?** Skip binding and launch. Repeat only the [progress query](07-launch-and-monitor.md#step-3-check-progress) or [diagnose the original operation](#match-a-submission-to-a-call).

A fresh check covers only the empty files and matching early reports that existed when the query began. It cannot clear a damaged report, a conflicting receipt or any sign of training. Keep all the records and investigate those cases with the owner.

### Before or after the reservation?

**Only ran `check_launch_ready`?** It reads local files. You can run it again without using your first launch.

**Example of an early failure** · The first line identifies the check. The last line tells you where the client stopped.

```text
ERROR: Check your Modal login, profile and workspace (AuthError).
This command stopped before requesting a reservation. See Unit 8.
```

**The client said `This command stopped before requesting a reservation`** · That invocation made no reservation request. For example, the workspace lookup may have failed. If this was your only attempt, the error is resolved, and there is no `launch-attempt.json`, submission receipt for training or conflicting history, return to [Unit 6 Step 1](07-launch-and-monitor.md#1-submit-the-workflow-once). In a fresh shell, first follow [Preflight submitted](#choose-your-return-point). Keep the same session and skip setup, preparation and CPU submission.

**A request may have gone out** · The client creates `launch-attempt.json` just before requesting the reservation. Keep it even if `training-submission.json` never appeared. Skip launch and [check the original operation](#match-a-submission-to-a-call) with the owner. A progress report can show no launch while a reservation exists. Neither a quiet report nor missing files authorize another attempt.

### Match a submission to a call

**Local, free** · For a submitted or uncertain operation, [restore the original session](#restore-the-local-session) first. Run each shortcut directly in the same interactive Bash terminal, without pipes, subshells or `set -e`. For incomplete resource setup with no operation, use the table above.

```bash
select_operation
```

Enter `prepare`, `preflight` or `launch`. Compare the printed plan fingerprint with your notes. Preparation has its own plan. Preflight and launch use the same training plan. If the selection fails or the fingerprint differs, keep your records and consult the owner.

**Online, read only** · Verify the [Modal context](03-provider-accounts.md#1-select-a-modal-workspace-and-environment) first. The [client](../../scripts/reader_training.py) needs the original Volume, Dict and Secret even for status, collection and stop. Existing v1 Volumes still support these operations. The next command queries status once and saves a new report and error file locally.

```bash
diagnose
```

**Simulated output** · Here the local and remote submissions agree.

```text
Status exit 2, file /lab/.local/reader-Ab12Cd/diagnosis-K8rV3w
Matching submission fc-prepare. Check activity independently.
```

**What to do with the result**

| What you see | Next action |
|---|---|
| Matching submission | Check the call, tasks and containers in Modal. Monitor active work. |
| No stop selection | Keep the report. Compare the receipt and any error with the activity in Modal. |
| No query or missing output | Verify the original folder, checkout, plan and profile. No decision is available. |

`Status exit` belongs to the client. Exit 2 can mean an incomplete report or a command error. Exit 0 means the client reported complete operational evidence. Neither proves inactivity. The shortcut returns success only for a matching submission eligible for a separate stop decision.

<details>
<summary>How to reconcile an uncertain call with the owner</summary>

1. Compare the query's `plan_sha256` with your notes. The registry looks up submissions by action and output root, so the query hash alone cannot identify the work. Match each local submission to its remote call ID, fingerprint and resource IDs. Keep the earlier preparation hash.
2. A pending CPU call can have no result yet. Launch can keep `result: null`. Match `index.plan` and `index.owner` to the training plan and supervisor call. A missing row cannot rule out a call, reservation or stop marker.
3. A **heartbeat** is a periodic message from a worker. A submitted worker might still be starting. A started worker's heartbeat must agree with its call ID, output path and timing. The calculator plan allows one active stage across both methods.
4. A failed worker can still be a cancellation target. A failed call without a heartbeat, missing ID or conflicting record needs owner investigation. Preserve reservations. Never cancel or resubmit to diagnose.

</details>

For active runs, [return to monitoring](#choose-your-return-point). Only if you decide to interrupt work, read [Stop an owned operation](#stop-an-owned-operation).

### When a reservation blocks another run

The workshop has no command to release a reservation. A reservation alone cannot tell you whether a GPU ran or what you owe. Keep the original records. If any call, task or container is unaccounted for, pause here.

Once you confirm all work has stopped, review [charges and retained storage](#retain-the-evidence). If the reservation prevents a new run, you can finish with the [offline exercise](08-collect-and-verify.md#change-one-answer-without-an-account) or plan a fresh allocation.

For a new allocation, [check the remaining budget](04-profile-and-allocation.md#2-check-what-you-can-fund) first. The $148 example is a planning allowance. New builds, CPU time and storage can add to ongoing charges for the original Volume.

Start a [separate session](01-local-workspace.md#3-create-the-local-reader-session) and [make a new plan](04-profile-and-allocation.md#1-fill-in-the-allocation) with unused app, Volume and registry names. Choose a new experiment label to distinguish the runs in W&B. The new allocation needs its own setup, preparation and CPU preflight.

## Stop an owned operation

**Optional, online and state-changing** · Skip this section to keep the run going. [Restore](#restore-the-local-session) and [diagnose](#if-a-check-or-submission-fails) in this shell. A saved report alone cannot authorize a stop.

**A stop applies to the whole plan.** The call ID you type identifies the submission you checked. The client can target additional calls and prevent later work. In particular, stopping preflight can block launch because they share `train_plan`. Preparation uses `prep_plan`.

<details>
<summary>I own this work and intend to stop the entire plan</summary>

Confirm the current activity, exact calls, account, workspace, environment and resource IDs independently. If anything differs or the query gave no selection, consult the owner. Otherwise run the command directly, then type `STOP`, one space and the matching call ID. Pressing Enter alone makes no request.

```bash
stop_confirmed
```

The shortcut consumes the selection on the first attempt, including a declined confirmation. It rechecks the plans, profile, local receipts and saved report before requesting a stop. The remote state could change between diagnosis and the request.

Expect `status: cancellation_requested`. Check `owned_calls` for targets and `errors` for failed requests. The client can write a stop marker even with no known IDs or when cancellations fail. Verify status again and check Modal independently, even with an empty error list. Never retry automatically. Record unresolved calls and keep all reservations.

</details>

## Retain the evidence

**Local, free, no account** · At the [December 13, 2026 snapshot](../READER_QUALIFICATION_2026-12-13.md), all five apps had stopped. The first Volume still held 6.00 GiB and the second held 116.74 GiB, including native checkpoints.

**Predict** · At the historical price of USD 0.09 per GiB per 30 days, would a week of storage for both Volumes cost more or less than USD 1?

From the repository root with the Unit 1 Python environment, calculate the estimate before allowances. Round once at the end.

```bash
.venv/bin/python - <<'PY'
daily = (6.00 + 116.74) * 0.09 / 30
print(f"1 day: USD {daily:.2f}")
print(f"7 days: USD {7 * daily:.2f}")
PY
```

**Expected output at those sizes and price**

```text
1 day: USD 0.37
7 days: USD 2.58
```

**Change one thing** · Replace `7 * daily` with `30 * daily` and change the label to `30 days`. Expect USD 11.05. Multiplying the rounded daily display by 30 would give a different answer.

That estimate assumes constant storage. At the snapshot, USD 5.75 in posted gross usage across both allocations already included the USD 4.96 six-stage app. Gross means before credits. Compare current usage, applied credits and outstanding reservations. Late charges can still arrive.

### Clean up after the run

**Predict** · You have the local Unit 7 download. Could you use it alone to load the trained policy tomorrow?

| Location | What you would lose |
|---|---|
| Local session | Profiles, plans, receipts, logs, transfer records and partial or complete downloads |
| Modal Volume | Prepared inputs, staging files and native checkpoint tensors |
| Modal Dict | Reservations, submission records, stop markers and supervisor state |
| W&B | Hosted histories, subject to the account's retention rules |

**Answer** · The download includes an inventory of the checkpoint. Loading the policy requires the actual weights. Even a successful evaluation reload leaves open whether you could resume training with the saved optimizer state. [Tinker recovery](tinker-calculator.md#8-recover-and-retain-evidence) follows another procedure.

1. **Confirm inactivity.** Account for every call, task and container. If any are uncertain, [investigate first](#if-a-check-or-submission-fails).
2. **Decide what must survive.** Keep the original session, downloads and transfer folders together. Verify the files you need for analysis. If future work needs tensors, keep the Volume until the owner has verified a usable copy. Check W&B delivery separately.
3. **Set a review date.** The sample's `retention_days: 7` schedules no deletion. Estimate costs with your sizes, price and allowances. Record a responsible owner and the next billing check.
4. **Retire only approved resources.** For your own allocation, match the exact workspace, environment, resource names and IDs with the owner. Review each Volume and Dict separately. Before any removal through Modal's resource controls, confirm no other work depends on it, retention permits removal and the required evidence and accounting records are safe. Keep unresolved reservations intact. Verify the resulting inventory and subsequent bills.

These steps leave the historical allocations and retention decisions in place. Nothing in this lesson deletes a resource.

**Check your handoff**

- [ ] Last verified state, time, revision and plan fingerprints
- [ ] Outstanding calls, reservations, charges and next check
- [ ] Local evidence paths, remote assets, tensors, registry and hosted run IDs
- [ ] Retention owner and review date

[Previous · Read your results](08-collect-and-verify.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Read the experiment results](../learning/07-read-the-experiment-results.md)
