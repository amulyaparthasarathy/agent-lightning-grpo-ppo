<a name="workshop-9--recover-your-terminal-stop-owned-work-and-retain-evidence"></a>

# Recover, stop and clean up

**[Run on Modal](../READER_TRAINING.md)** · Unit 8 of 8 · Next · [Read the experiment results](../learning/07-read-the-experiment-results.md)

**What is still running, what survives and what could still cost money?**

**Predict** · You closed Bash during a build. Does that mean the worker stopped? If the provider later shows zero tasks, is the bill final?

A lost terminal tells you nothing about remote activity. First recover the local names. Then match the saved request to the remote work. Decide separately whether to stop anything and how long to keep the files.

| Situation | Start here |
|---|---|
| Lost terminal | [Restore locally](#restore-the-local-session). |
| Half-finished setup or uncertain request | [Investigate](#if-a-check-or-submission-fails). |
| Confirmed active call | Follow progress with the original plan. |
| Failure or partial download | [Return to the affected step](#choose-your-return-point). |
| Finished | [Review retention](#retain-the-evidence). |

```mermaid
flowchart TD
    A["Restore local names"] --> B{"Remote state known?"}
    B -->|Yes| D{"Active?"}
    B -->|No| C["Reconcile receipts and calls"]
    D -->|No| F["Keep the evidence"]
    D -->|Yes| E["Monitor owned work"]
    F --> G["Review storage and costs"]
```

## Restore the local session

**Local, free** · Open a fresh Bash terminal at the same clean repository root and commit. Use the Unit 1 Python environment and your original folder, for example `.local/reader-Ab12Cd`. Optional practice isn't required. Never select a folder by date.

**Saw `Checkout changed` or `Uncommitted changes`?** [Find the original checkout](#find-the-original-checkout) before restoring. A failed restore leaves your previous Modal profile in place. If you only want to study a completed download, you can [read it offline in Unit 7](08-collect-and-verify.md#read-an-older-download) from a clean copy without restoring.

The function checks the session before changing your shell. It validates saved plans against the checkout and configuration. Only a validated, nonfixture calculator plan can select a Modal CLI profile here. A profile name alone cannot establish account access.

**Unreadable unfinished `profile.json`?** Only if there is no preparation or training plan, no receipt and no attempted operation, preserve the draft and finish the [offline Unit 3 correction](04-profile-and-allocation.md) before restoring again. Otherwise recover the original files and [reconcile with the allocation owner](#if-a-check-or-submission-fails).

<details>
<summary>Required · Copy restore_reader into the new Bash session</summary>

```bash
restore_reader() {
    unset stop_ticket operation_plan operation_action operation_sha snapshot restored_dir
    unset prepared_dir evidence_dir bound_sha reader_env
    local folder choice
    read -r -p 'Existing Unit 1 session directory: ' folder || return 1
    choice=$(.venv/bin/python - "$folder" <<'PY'
from pathlib import Path
import sys
from experiment import reader_contract as c
from scripts.reader_inspect import CheckoutMismatch, read, validate_plans

d = Path(sys.argv[1])
def stop(message):
    sys.exit("Stop. " + message)

def exists(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        stop("Check the original file: " + path.name)
    return path.is_file()

try:
    if not sys.argv[1] or not d.is_dir() or d.is_symlink():
        stop("Find the original session directory.")
    sample = read(Path("examples/reader-profile.synthetic.json"))
    profile = d/"profile.json"
    prep, train = d/"preparation-plan.json", d/"training-plan.json"
    active = exists(profile)
    has_p, has_t = exists(prep), exists(train)
    if (has_t and not has_p) or (has_p and not active):
        stop("Recover the original profile and both required plans.")
    for action in ("preparation", "preflight", "training"):
        if exists(d/(action+"-submission.json")) and not (has_p if action == "preparation" else has_t):
            stop("Submission without its plan. Reconcile before proceeding.")
    if active:
        p = read(profile)
        c.validate_profile(p)
        if p["task"] != "calculator-v1":
            stop("Check the calculator profile.")
    if has_p:
        base, bound = read(prep), read(train) if has_t else None
        validate_plans(p, base, bound)
        print(prep.name, c.digest(base), file=sys.stderr)
        if has_t:
            print(train.name, c.digest(bound), file=sys.stderr)
        m = p["modal"]
        print("Expected:", m["workspace"], m["environment"], file=sys.stderr)
        if m["profile"] == sample["modal"]["profile"]:
            print("Template label. No selection. Verify manually in Unit 2.", file=sys.stderr)
        else:
            print(m["profile"])
    else:
        practice = d/"practice-profile.json"
        if not exists(practice) or read(practice) != sample:
            stop("Check the original practice copy.")
        file = d/"practice-plan.json"
        if exists(file):
            plan = read(file)
            c.validate(plan)
            if (plan["profile"] != sample or plan["assets"] is not None
                    or plan["source"] != c.source_identity(clean=True)):
                stop("Check the practice plan and original source.")
            print(file.name, c.digest(plan), file=sys.stderr)
        print("Local only. No preparation plan. Modal selection unchanged.", file=sys.stderr)
except CheckoutMismatch as exc:
    stop(str(exc))
except (RuntimeError, OSError, KeyError, TypeError, ValueError, AttributeError, IndexError):
    stop("Check the directory, profile, plans and clean source. Preserve all files.")
PY
    ) || return 1
    restored_dir=$(cd -- "$folder" && pwd -P) || return 1
    reader_dir=$restored_dir
    reader_template=examples/reader-profile.synthetic.json
    reader_profile="$reader_dir/practice-profile.json"
    if [[ -f $reader_dir/profile.json ]]
    then
        reader_profile="$reader_dir/profile.json"
    fi
    prep_plan="$reader_dir/preparation-plan.json"
    train_plan="$reader_dir/training-plan.json"
    reader() { .venv/bin/python scripts/reader_training.py "$@" --profile "$reader_profile"; }
    if [[ -n $choice ]]
    then
        export MODAL_PROFILE="$choice"
        printf 'Modal profile: %s\n' "$choice"
    fi
    printf 'Selected file: %s\n' "$reader_profile"
}
```

</details>

Run it once. Compare the printed file, saved plan fingerprints and any Modal names with your records. Stop on an error or mismatch. An existing shell selection may still be present after failure or a local-only restore.

```bash
restore_reader
```

Restore selects an absolute folder and clears prior stop and folder choices. A funded session with validated plans needs no practice copy. A retained template label or a draft without a plan leaves `MODAL_PROFILE` unchanged. For the Secret listing, restore `reader_env` with the first [Unit 4 block](05-prepare-assets.md#before-you-begin).

**Before every online check** · Explicitly select your verified existing Unit 2 profile if restore made no selection. Match the printed names to your worksheet and [verify the Modal context](03-provider-accounts.md#1-select-a-modal-workspace-and-environment), including credential overrides. Use the original account and environment. If work might exist, recover the original revision, profile, manifest and plans. Never regenerate a plan to claim existing work.

### Find the original checkout

Your plans record the exact Git commit used to create them. Even a documentation change or a merge with identical files gives you a different commit. This check can stop before the inspector reads your download.

1. Keep the original session and any download folders in place. `Checkout changed` prints both commits. Compare `Saved commit` with your run notes. For `Uncommitted changes`, preserve your edits and use the revision in your notes. If you can't verify the revision, ask the allocation owner to confirm it before continuing.
2. Use the original checkout or a separate clean copy with the same Git origin. Run `git rev-parse HEAD` and `git status --short`. Expect the full saved commit and no file changes. Never discard work or edit a plan to make it match.
3. Follow the guide for that revision in a fresh terminal with its Python environment. [Restore the session](#restore-the-local-session) and, if already downloaded, [select the collection](08-collect-and-verify.md#select-your-collection) again. Enter the original **absolute paths** for both. No new plan, submission or repeat download is needed.

An older revision may predate the analysis commands. For an existing download, try the [read-only archive exercise](08-collect-and-verify.md#read-an-older-download) from a newer clean checkout. For operations, follow the original guide. Copying newer scripts into the old checkout would change the source again.

### Choose your return point

**Practice only, local** · Keep this folder. [Unit 1 Step 3](01-local-workspace.md#3-create-the-local-reader-session) is reference only. If the practice plan already exists, skip creation. Otherwise use this guarded version of [Step 4](01-local-workspace.md#step-4-preview-the-run) and compare the two fingerprints there.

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

Stop on failure. Continue to [Unit 2](03-provider-accounts.md) without optional practice.

- **Draft only** · If no plan exists for the draft and no operation was attempted, preserve the original and finish [Unit 3](04-profile-and-allocation.md) offline. For an offline plan with a typo, use [a separate session](04-profile-and-allocation.md#found-a-typo-after-planning). Never edit files to claim remote work.
- **Preparation** · For a confirmed call, including failed or partial preparation, [copy and run preparation_status with prep_plan](05-prepare-assets.md#3-wait-for-preparation-and-collect-its-manifest). On worker failure preserve the report and diagnose below. Only if preparation **completed** but download failed, repeat just the download into a fresh folder. Never repeat setup or preparation.
- **Before launch** · [Copy check_inputs and select the exact prepared_dir](05-prepare-assets.md#4-inspect-the-inputs-you-prepared), including any alternate folder. [Copy and run bind_inputs](06-bind-and-preflight.md#1-make-a-plan-for-these-exact-inputs). Choose `resume` for an existing plan to recover `bound_sha`. For confirmed preflight, [copy preflight_status](06-bind-and-preflight.md#save-and-interpret-status), skip only **Submit once**, then run `preflight_status after`. Diagnose failures below.
- **Launch attempted** · Any local launch receipt rules out another submission. [Check Unit 6 Step 3](07-launch-and-monitor.md#2-follow-one-job-through-its-three-workers). After completion or confirmed inactive failure, [collect training evidence](08-collect-and-verify.md#1-bring-the-evidence-home). Already downloaded? [Reselect the successful evidence_dir](08-collect-and-verify.md#select-your-collection) and copy the inspectors again.

## If a check or submission fails

**Read first** · Keep the session, CLI errors, app and call IDs, and partial downloads. If you arrived here directly, [restore the session](#restore-the-local-session) first. A reservation records intent. It can survive a lost acknowledgment.

| Symptom | Safest check |
|---|---|
| Only the Volume exists | Check both names in the intended environment. Setup refuses existing names. Don't repeat it. |
| Access denied | Check workspace, environment, Secret keys, model approval and project membership. Project readability doesn't prove write access. |
| Build failed | Keep package and build logs. Review exposure even if no GPU started. |
| `unknown` during a build | Let the original terminal finish. If still uncertain, reconcile calls and receipts. |
| Reservation or existing output | Preserve it. Changing the experiment or attempt cannot release `asset-allocation` or `qualification-allocation`. |
| Partial collection | Review `collection_errors`. Use a fresh directory only after diagnosing the cause. |

The [client](../../scripts/reader_training.py) needs access to the Volume, Dict and named Secret even for status, collection and stop. If access is missing, preserve the error and involve the allocation owner. Existing v1 Volumes still support these operations.

**Local** · [Restore first](#restore-the-local-session). In interactive Bash without `set -e`, select the original action. Compare the printed fingerprint with your records. Stop on failure.

```bash
select_operation() {
    unset stop_ticket operation_plan operation_action operation_sha snapshot
    local action file
    [[ -n ${restored_dir:-} && $reader_dir == "$restored_dir" ]] || return 1
    read -r -p 'Original action (prepare, preflight or launch): ' action || return 1
    case "$action" in
        prepare) file=$prep_plan ;;
        preflight|launch) file=$train_plan ;;
        *) echo 'Stop. Check the original action.'; return 1 ;;
    esac
    reader validate --plan "$file" || return 1
    operation_sha=$(.venv/bin/python -c '
import sys
from experiment.reader_contract import digest
from experiment.reader_assets import read
print(digest(read(sys.argv[1])))' "$file") || return 1
    operation_plan=$file
    operation_action=$action
}
select_operation
```

**Online, read only** · Check the Modal context above. Save a snapshot even when the outcome is uncertain. Only a matching submitted call with no terminal result can pass the additional local check for an optional stop.

A **heartbeat** is a worker's periodic message with its call ID, time and output path. A submitted worker may still be starting. Once it has started, its heartbeat must agree with the stage record. The calculator plan allows one active stage across both methods.

<details>
<summary>Required · Copy both diagnosis functions in this shell</summary>

```bash
stop_binding() {
    .venv/bin/python - "$restored_dir" "$reader_dir" "$reader_profile" "$prep_plan" \
        "$train_plan" "$operation_action" "$operation_plan" "$operation_sha" "$snapshot" <<'PY'
import math, os, re, sys
from pathlib import Path
from experiment import reader_contract as c, matched_supervisor as sup
from experiment.reader_assets import read

def require(ok):
    if not ok:
        raise ValueError

def timestamp(x):
    require(type(x) in (int, float) and math.isfinite(x) and x > 0)
    return x

try:
    home, d, profile, prep, train, action, path, sha, snap = sys.argv[1:]
    d, path, snap = map(Path, (d, path, snap))
    require(not any(Path(x).is_symlink() for x in (profile, prep, path)))
    require(str(d.resolve()) == home == str(d) and snap.parent == d
            and not snap.is_symlink() and snap.is_file())
    require(Path(profile) == d/"profile.json" and Path(prep) == d/"preparation-plan.json"
            and Path(train) == d/"training-plan.json"
            and path == Path(prep if action == "prepare" else train))
    cfg, base, p = map(read, (profile, prep, path))
    c.validate_current(base, cfg)
    c.validate_current(p, cfg, training=action != "prepare")
    m = cfg["modal"]
    require(cfg["task"] == "calculator-v1" and base["assets"] is None
            and os.environ["MODAL_PROFILE"] == m["profile"])
    r = read(snap)
    require(c.digest(p) == sha == r["plan_sha256"] and r["evidence_complete"] is False)
    require("operational_completion" not in r and "algorithms" not in r)
    names = {"prepare":"preparation", "preflight":"preflight", "launch":"training"}
    require(action in names and set(r["operations"]) == set(names))
    calls = set()
    stores = set()
    for key, stem in names.items():
        op = r["operations"][key]
        sent, done = op["submission"], op["result"]
        local = d/(stem+"-submission.json")
        require(not local.is_symlink())
        if list(names).index(key) > list(names).index(action):
            require(not local.exists() and sent is None and done is None)
            continue
        expected = c.digest(base) if key == "prepare" else sha
        call, owner = sent["call_id"], sent["ownership"]
        require(sent == read(local) and sent["action"] == key
                and sent["plan_sha256"] == expected and sent["status"] == "submitted"
                and re.fullmatch(r"fc-[A-Za-z0-9_-]+", call) and call not in calls
                and owner["workspace"] == m["workspace"] and owner["environment"] == m["environment"])
        stores.add((owner["volume_id"], owner["registry_id"]))
        require(len(stores) == 1 and all(isinstance(x, str) and x.strip() for x in next(iter(stores))))
        calls.add(call)
        if key == action:
            selected = call
            require(done is None)
            continue
        require(done["action"] == key and done["plan_sha256"] == expected
                and done["call_id"] == call and done["status"] == "completed")
        body = done["result"]
        if key == "prepare":
            require(c.digest(body) == c.digest(p["assets"]))
        else:
            require(body["status"] == "passed" and body["plan_sha256"] == sha)
    i = r["index"]
    if action != "launch":
        require(i is None and "incomplete_reason" not in r)
    else:
        require(r["incomplete_reason"] == "ValueError: Incomplete or mismatched supervisor index"
                and i["plan"] == p and i["study_key"] == sup.key(p) and i["status"] == "started"
                and i["owner"] == {"plan_sha256":sha, "call_id":selected}
                and set(i["jobs"]) == {j["job_id"] for j in p["jobs"]})
        active = 0
        for job in p["jobs"]:
            state = i["jobs"][job["job_id"]]
            rows = state["stages"]
            require(isinstance(rows, list) and len(rows) <= len(job["stages"]))
            last = rows[-1]["status"] if rows else "planned"
            gated = (len(rows) == 1 and last == "completed" and state["status"] == "failed"
                     and state["dependency_gate"]["admitted"] is False)
            require(state["status"] == last or gated)
            for step, row in zip(job["stages"], rows):
                cid = row["call_id"]
                require(row["stage"] == step["name"] and row["output"] == step["output"]
                        and re.fullmatch(r"fc-[A-Za-z0-9_-]+", cid) and cid not in calls)
                calls.add(cid)
                start = timestamp(row["submitted_at"])
                updated = timestamp(i["updated_at"])
                require(start <= updated)
                if "heartbeat" in row or row["status"] in ("started", "failed"):
                    beat = row["heartbeat"]
                    require(beat["call_id"] == cid and beat["output"] == row["output"]
                            and start <= timestamp(beat["time"]) <= updated + 5)
                if row["status"] == "completed":
                    proof = row["result"]
                    require(proof["status"] == "completed" and proof["call_id"] == cid
                            and proof["output"] == step["output"]
                            and proof["completion"]["stage"] == step["name"]
                            and proof["completion"]["worker"]["call_id"] == cid
                            and proof["completion"]["plan_sha256"] == sha)
                elif row["status"] == "failed":
                    require(row is rows[-1] and start <= timestamp(row["finished_at"]) <= updated
                            and row["cancellation_requested"] is True and row.get("result") is None
                            and isinstance(row["error"], str) and row["error"])
                else:
                    require(row is rows[-1] and row["status"] in ("submitted","started")
                            and "finished_at" not in row and "error" not in row
                            and row.get("result") is None and not row.get("cancellation_requested"))
                    active += 1
        require(active <= p["bounds"]["concurrency"])
    print(selected, c.digest([home, d.stat().st_ino, action, str(path), sha, str(snap), c.file_hash(snap)]))
except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError, RuntimeError, OverflowError):
    sys.exit("No stop selection. Review the saved query and receipts with the owner.")
PY
}

diagnose() {
    unset stop_ticket snapshot
    local rc=0 err
    [[ -n ${operation_plan:-} && $reader_dir == "$restored_dir" ]] || return 1
    snapshot=$(mktemp "$reader_dir/diagnosis-XXXXXX") || return 1
    err=$(mktemp "$reader_dir/diagnostic-errors-XXXXXX") || return 1
    reader status --plan "$operation_plan" > "$snapshot" 2>"$err" || rc=$?
    if [[ -s $err ]]; then printf 'Inspect privately: %s\n' "$err"; fi
    printf 'Status exit %s, file %s\n' "$rc" "$snapshot"
    if [[ $rc == 2 && ! -s $err ]] && stop_ticket=$(stop_binding)
    then
        printf 'Matching submission %s. Check activity independently.\n' "${stop_ticket%% *}"
    else
        unset stop_ticket
        echo 'No stop selection. Inspect the report or CLI error.'
    fi
}
```

</details>

```bash
diagnose
```

Exit 2 with usable incomplete JSON can be normal. A CLI error, invalid report or unexpected exit needs investigation. Exit 0 means complete operational evidence. Neither exit proves inactivity.

1. `plan_sha256` identifies the query. Operations are looked up by action and root. Check each submission and CPU receipt against its own local call ID and hash. Preparation keeps its earlier hash. An active CPU call can lack a result.
2. Launch can keep `result: null`. Match `index.plan` and `index.owner` to the training plan and supervisor call. Check job and stage states. Missing rows cannot rule out calls, reservations or stop flags.
3. Check active calls, tasks and containers separately in Modal. Keep all reservations. A normal preparation reservation alone doesn't prevent first preflight. Take missing IDs, unknown work or contradictions to the allocation owner. Never cancel or resubmit to diagnose.

One method can fail while the other runs. A failed worker can still be a cancellation target. If its identity is uncertain, including a failure before its first heartbeat, keep the snapshot and consult the owner.

Only then consider whether to [stop an owned operation](#stop-an-owned-operation).

## Stop an owned operation

**Optional, online and state-changing** · Start with [restore](#restore-the-local-session) and [diagnosis](#if-a-check-or-submission-fails) in this shell. If there is no stop selection, the CLI reported an error or an identity differs, stop here and consult the owner. A saved query alone isn't permission.

Confirm ownership, **current activity**, the exact calls, account, workspace, environment and resource IDs independently. Reconcile any uncertainty with the owner.

Preparation uses `prep_plan`. Preflight and launch **share** `train_plan`. A stop affects the whole plan, can target additional calls and can prevent later work. Only to request that effect, type `STOP`, a space and the matching call ID.

The local recheck and remote request are separate. Work can change between them.

```bash
stop_confirmed() {
    local prior=${stop_ticket:-} answer current
    unset stop_ticket
    [[ -n $prior ]] || { echo 'Stop unavailable. Diagnose first.'; return 1; }
    read -r -p 'I own active work, verified Modal and intend a plan-wide stop: ' answer &&
        [[ $answer == "STOP ${prior%% *}" ]] &&
        current=$(stop_binding) && [[ $current == "$prior" ]] || {
            echo 'No request. Reconcile with the owner.'
            return 1
        }
    reader stop-owned --plan "$operation_plan"
}
stop_confirmed
```

Expect `status: cancellation_requested`. After identity checks the client can write a stop marker even with no known IDs or if cancellations fail. `owned_calls` lists targeted calls. `errors` lists failed requests. Even an empty error list cannot prove inactivity. Inspect status again and check Modal independently. Record outstanding calls and preserve reservations. Never retry automatically. Stopping compute neither erases storage nor settles charges.

## Retain the evidence

**Optional exercise, local and free** · From the repository root with the Unit 1 client, use the public numbers below. At the [December 13, 2026 snapshot](../READER_QUALIFICATION_2026-12-13.md), all five apps had stopped. Predict the daily storage estimate for the two retained Volumes at the historical price.

```bash
.venv/bin/python - <<'PY'
print(round((6.00 + 116.74) * 0.09 / 30, 2))
PY
```

**Answer** · About USD 0.37 a day before allowances, using USD 0.09 per GiB per 30 days. The USD 5.75 posted gross across both allocations included the USD 4.96 six-stage app. Gross usage precedes credits. Billing can arrive late or change. Reconcile posted usage, applied credits and outstanding reservations before reporting settlement.

| Where | What survives |
|---|---|
| Local session | Profiles, plans, receipts, logs and selected evidence. Keep partial copies too. |
| Volume | Prepared inputs, staging and native checkpoint tensors. An inventory can't restore their bytes. |
| Dict | Reservations, submission records, stop markers and supervisor state. |
| W&B | Hosted histories subject to account retention. Check delivery separately. |
| Billing | Usage, allowances, credits and delayed adjustments. |

The sample's `retention_days: 7` sets a review interval. It schedules no deletion. Keep existing retention decisions. Restoring Bash recovers names. Reloading weights enables scoring. Resuming optimizer-state training requires separate evidence. [Tinker recovery](tinker-calculator.md#8-recover-and-retain-evidence) follows another procedure.

**Return to your prediction** · Closing Bash cannot confirm a worker stopped. Even zero active tasks leave storage and delayed usage to review.

**Check your handoff**

- [ ] Last verified state, time, revision and fingerprints
- [ ] Outstanding calls, reservations, charges and next check
- [ ] Local evidence paths, remote assets, tensors, registry and hosted run IDs
- [ ] Retention owner and review date

[Previous · Read your results](08-collect-and-verify.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Read the experiment results](../learning/07-read-the-experiment-results.md)
