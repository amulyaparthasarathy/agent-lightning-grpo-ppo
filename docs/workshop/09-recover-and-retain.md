<a name="workshop-9--recover-your-terminal-stop-owned-work-and-retain-evidence"></a>

# Recover, stop and clean up

**[Run on Modal](../READER_TRAINING.md)** · Unit 8 of 8 · Next: [Read the experiment results](../learning/07-read-the-experiment-results.md)

These commands recover the reader session and inspect or cancel its existing Modal allocation. They do not resume model optimization from a native checkpoint. Tinker's separately qualified optimizer recovery uses [its own commands and state](tinker-calculator.md#8-recover-and-retain-evidence).

Use this page when a shell closes, a submission is ambiguous, or the allocation is finished. Restoring local variables is offline. Checking provider state, cancelling calls and collecting from storage are online operations for your own allocation.

## Restore the local session

Open a fresh Bash terminal at the **same clean checkout root and commit**. Paste the directory printed in Unit 1, for example `.local/reader-Ab12Cd`. This block restores local names for the existing files. It makes no new plan or submission. It also works if you skipped the optional practice page.

```bash
read -r -p 'Existing reader session directory: ' reader_dir
reader_profile="$reader_dir/practice-profile.json"
prep_plan="$reader_dir/preparation-plan.json"
train_plan="$reader_dir/training-plan.json"
reader() { .venv/bin/python scripts/reader_training.py "$@" --profile "$reader_profile"; }
if test -f "$reader_dir/profile.json"; then
    reader_profile="$reader_dir/profile.json"
    MODAL_PROFILE="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["modal"]["profile"])' "$reader_profile")"
    export MODAL_PROFILE
fi
```

Before any online action, validate the appropriate saved plan locally. This picks the most advanced plan you have. If only the Unit 1 practice plan exists, the subshell validates the saved sample configuration. If there is no saved plan yet, return to account/profile setup before any provider operation.

```bash
if test -f "$train_plan"; then
    reader validate --plan "$train_plan"
elif test -f "$prep_plan"; then
    reader validate --plan "$prep_plan"
elif test -f "$reader_dir/practice-plan.json"; then
    (reader_profile="$reader_dir/practice-profile.json"; reader validate --plan "$reader_dir/practice-plan.json")
else
    printf 'No saved plan yet. Continue account/profile setup in Units 2 and 3.\n'
fi
```

For a saved plan, expect its original matching hash. For a new session, expect the no-plan message instead. If a profile is unreadable, or validation fails, check the directory, revision and profile against the original inputs. Resume at the first unfinished step. For an online allocation, recheck the [Modal context](03-provider-accounts.md#1-select-a-modal-workspace-and-environment) before using the saved plan. For practice alone you can finish here.

## Stop an owned operation

Run this only when you intend to cancel work. Select the exact plan that submitted it. For preparation substitute `"$prep_plan"` for `"$train_plan"` below. Preflight and launch use the training plan. In the same local Bash session submit the cancellation request.

```bash
reader stop-owned --plan "$train_plan"
```

Expect `status: cancellation_requested`. Inspect `owned_calls` and `errors`. The client marks this plan stopped and requests cancellation for known owned calls. A missing call ID leaves the outcome unknown. Check the [preparation status](05-prepare-assets.md#3-wait-for-preparation-and-collect-its-manifest) or [training status](07-launch-and-monitor.md#2-follow-one-job-through-its-three-workers) and the owned provider calls. Preserve reservations while reconciling outstanding work and exposure. An old v1 Volume can still be inspected and collected, and its owned calls cancelled.

## If a check or submission fails

| Symptom | Next action |
|---|---|
| Missing baseline, dirty checkout or stale plan | Check history, Git status, revision and profile. Keep prior receipts. Make a fresh plan only against the intended clean source. |
| Invalid name, wrong workspace or missing Secret | Compare exact provider names with the naming rule. Check credential overrides, token workspace, environment and Secret keys before any resource creation. |
| Access denied during preparation or preflight | Confirm the HF token belongs to the approved account and can download the pinned repository. For W&B check the URL segments, project existence and the key’s membership. If logging fails after preflight, check run-write permission. |
| Setup created only the Volume | Inspect Volume and Dict in the exact environment. Setup creates them in order and refuses existing names. Repeating it cannot repair a partial setup. |
| Unknown submission or existing reservation | A missing acknowledgment or call ID can mean work is still running. Inspect status, receipts and owned calls before considering another action. Use the [plan-specific stop](#stop-an-owned-operation) if needed. |
| Registry reports an allocation already reserved | Preparation reserves `asset-allocation` and launch reserves `qualification-allocation` in the Dict, even before a worker is confirmed. Changing only `attempt` or `experiment` leaves these reservations in place. Reconcile old work and exposure before planning any separately funded fresh allocation with new resources. |
| `status` or `collect` exits 2 | If JSON was returned, inspect the operations, supervisor index and incomplete evidence. A run may be pending, skipped or failed. If the CLI prints an error instead, diagnose that error. Never infer a retry from the exit code. |
| Receipt or collection destination already exists | Read the existing receipt. Collect again only to a new directory so the partial evidence remains available. |
| Image build or dependency guard fails | Preserve the failure and review the build evidence and exposure. A historical cached build does not establish a successful cold build today. |

## Retain the evidence

Keep the profile, plans, submission receipts and each partial or final collection together with the revision and run identity. If needed, [collect](08-collect-and-verify.md#1-bring-the-evidence-home) to a new directory. Assets and checkpoint tensors stay in your Volume. Stopping a worker does not delete them. The example's `bounds.retention_days=7` is a date to review storage and charges. It schedules no deletion. A local inventory describes the remote files and cannot restore their bytes.

**Workshop complete** when you can identify the last established state, any unresolved calls, where the evidence and tensors live, and who will review retained storage and when. For a successful run, keep the case-level results alongside the reload proof. For a partial run, keep the failure and unknowns. Return to the [results chapter](../learning/07-read-the-experiment-results.md) to interpret what the measurements support.

[Previous: Read your results](08-collect-and-verify.md) · [All units](../READER_TRAINING.md#itinerary) · [Next: Read the experiment results](../learning/07-read-the-experiment-results.md)
