<a name="workshop-8--collect-evidence-and-verify-independent-reload"></a>

# Read your results

**[Run on Modal](../READER_TRAINING.md)** · Unit 7 of 8 · Next · [Recover, stop and clean up](09-recover-and-retain.md)

**Did the trained agent change its behavior?** PPO-MC went from 27 to 30 correct on the same 64 questions. **Predict** how many questions changed from wrong to right or right to wrong. Would you bet on three?

You'll separate what ran, what the agent did, what reached the optimizer and what changed after reload.

**Local, free** · Start at the repository root with the Unit 1 Python environment. No account or run is needed for this first exercise.

A **gain** is a newly correct answer. A **loss** here is a newly wrong answer. A tie keeps the same correctness, even if the wording changed. Subtract losses from the starting score to find how many stayed correct.

```bash
.venv/bin/python - <<'PY'
from experiment.reader_assets import read

runs = read("evidence/reader-qualification-20261213.json")["algorithms"]
for name, run in runs.items():
    x, y = (run["stages"][k] for k in ("baseline", "checkpoint-eval"))
    p = run["paired_evaluation"]
    n, g, l = p["paired_cases"], p["post_wins"], p["post_losses"]
    a, b = x["correct"], y["correct"]
    right, wrong = a-l, n-a-g
    if not (p["available"] and n == x["episodes"] == y["episodes"] == 64
            and min(right, wrong, g, l) >= 0 and right+wrong == p["ties"]
            and right+g == b and b-a == g-l):
        raise SystemExit("Check the paired totals.")
    print(name, a, "to", b, "gains", g, "losses", l, "changed", g+l)
    print("Stayed right/wrong", right, wrong, "ties", p["ties"])
    print("Net", b-a, "percentage points", 100*(b-a)/n)
    print("With a chain", x["episodes_with_valid_tool_chain"],
          "to", y["episodes_with_valid_tool_chain"])
PY
```

**December 13, 2026 measurements** · [Public summary](../../evidence/reader-qualification-20261213.json)

| Of 64 | GRPO | PPO-MC |
|---|---:|---:|
| Correct | 27 → 25 | 27 → 30 |
| Gains / losses | 0 / 2 | 5 / 2 |
| Stayed right / wrong | 25 / 37 | 25 / 32 |
| Ties | 62 | 57 |
| Net correct | −2 | +3 |
| Percentage points | −3.125 | +4.6875 |

**Answer** · Seven changed for PPO-MC. Five gains offset two losses. GRPO had more episodes with a verified calculator interaction, 53 → 54, even as its score fell. Seeing the tool result doesn't guarantee a correct answer.

This file can't name the changed cases. The [older six-run study](../learning/07-read-the-experiment-results.md) used different runs. If you're studying offline, use the public numbers in [your findings](#record-your-findings) and mark individual answers unknown.

## 1. Bring the evidence home

**Predict** · Your download finishes with exit 0. Does that prove the files belong to your run?

Imagine comparing the starting policy from one run with the reloaded policy from another. Both scores could be correct, yet the difference would tell you little about what training changed. First match each worker's receipt (its record of the work) to the plan and call you submitted.

Use the original calculator session at the same clean commit. **New terminal?** [Restore the session](09-recover-and-retain.md#restore-the-local-session) first. **Already downloaded?** Skip the online step and [select your collection](#select-your-collection).

| Last verified state | Next action |
|---|---|
| Finished | Collect once. |
| Failed or cancelled and inactive | Collect what's available. Keep partial results. |
| Confirmed active | Follow [Unit 6 progress](07-launch-and-monitor.md#2-follow-one-job-through-its-three-workers). |
| Missing or uncertain | [Reconcile first](09-recover-and-retain.md#if-a-check-or-submission-fails). |

### First download

**Online, potentially billable** · Confirm the original Modal workspace, environment, profile and funding. Check `bounds.collection_gib` in `profile.json` (2 GiB in the example). [Collection](../../scripts/reader_training.py) copies selected JSON, JSONL, log and text files. It starts no workers. A limit or error can leave a partial folder.

In interactive Bash at the repository root, copy this block once. Enter an unused name such as `results-2` inside your session. The [local inspector](../../scripts/reader_inspect.py) checks your plans before the transfer and the files afterwards. For `results-2`, the block first creates a private folder named `.collect-results-2` beside the download. Both names must be unused. Keep the two folders together and their paths private.

```bash
collect_results() {
    unset evidence_dir
    local name dest log rc=0 LC_ALL=C
    local inspect=(.venv/bin/python scripts/reader_inspect.py collection
        --session "${reader_dir:-}" --plan "${train_plan:-}" --profile "${reader_profile:-}")
    if declare -F reader >/dev/null && [[ -n ${reader_dir:-} ]] &&
       IFS= read -r -p 'New folder name: ' name && [[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] &&
       dest="$reader_dir/$name" && "${inspect[@]}" --folder "$dest" --before &&
       log="$reader_dir/.collect-$name" && mkdir -m 700 -- "$log" &&
       printf '%s\n' "$name" > "$log/destination" && : > "$log/stdout.json"
    then
        printf 'Directory: %s\nRecords: %s\n' "$dest" "$log"
        reader collect --plan "$train_plan" --out "$dest" >> "$log/stdout.json" 2>/dev/null || rc=$?
        printf 'Collector exit: %s\n' "$rc"
        printf '%s\n' "$rc" > "$log/exit" || return 1
        "${inspect[@]}" --folder "$dest" --fresh || return $?
        evidence_dir=$dest
    else
        echo 'No transfer. Check the session and destination in Unit 8.' >&2
        return 1
    fi
}
collect_results
```

**Simulated output** · Last two lines for a matching download.

```text
Collector exit: 0
Local check passed. Both plans and all six stages match.
```

**Answer** · No. Here the two reports agreed, but a downloaded worker receipt named another call.

```text
Collector exit: 0
Local check failed. Keep the files and investigate in Unit 8.
```

The check matches the collector's printed report (saved as `stdout.json`) to `collection.json`. It also checks the saved folder name and exit code. A consistent incomplete report and a command error can both produce collector exit 2. Follow the **local** decision below. On success, Bash sets `evidence_dir` for you. Skip to [Where to look](#where-to-look).

### Select your collection

**Local, free** · Use this only for an existing download. For your first download, [start here](#1-bring-the-evidence-home). [Restore your original session](09-recover-and-retain.md#restore-the-local-session) first in a new terminal. Enter the exact collection path you kept, including the session directory. This works offline without the first block. It never picks the newest folder.

```bash
unset evidence_dir
if IFS= read -r -p 'Exact collection directory: ' selected && [[ -n $selected ]] &&
   [[ -f scripts/reader_inspect.py && -x .venv/bin/python ]]
then
    .venv/bin/python scripts/reader_inspect.py collection --session "${reader_dir:-}" \
        --plan "${train_plan:-}" --profile "${reader_profile:-}" --folder="$selected" &&
        evidence_dir=$selected
else
    echo 'No selection. Check the session in Unit 8.' >&2
    false
fi
```

Reopening and both later exercises check the same private transfer records every time. A missing file inside that directory or a disagreement stops the check. For example, after a terminal restart you can still see this message.

```text
Local check failed. Saved exit disagrees with the collection. Keep both folders and reconcile in Unit 8.
```

**Older download?** If the whole records directory is absent, expect `Disk records only. No transfer records to check the original CLI outcome.` You can still check the files offline. The inspector cannot tell an older download from one whose entire records directory disappeared. If you expected those records, stop and [reconcile in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails).

| Local result | Next step |
|---|---|
| Passed (0) | Use `$evidence_dir` below. |
| Incomplete (2) | Keep the partial files and [investigate in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). |
| Failed (1) or no decision | Keep all files and [reconcile in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). |

**Partial download** · The inspector classifies the report and compares available records. A failed transfer can leave a missing or truncated file (2). An intact receipt naming a different call is a conflict (1). Neither result selects the folder. A missing index leaves the supervisor unverified.

Even a completed supervisor summary can have download errors. Keep `collection_errors` and any `incomplete_reason` private. Never resubmit to fill a gap.

**What passed?** For a complete collection, both paths compare your profile, plans, prepared inputs and three submission receipts with the saved registry records. The downloaded preparation and preflight plans, receipts and results must agree. The supervisor's plan and index must identify your launch. The [stage checks](../../experiment/reader_evidence.py) then join each worker's call ID to its receipt, completion and local logging identity.

The reported byte count must cover the required records. The inspector checks their combined size without opening tensors or totaling every file.

This establishes record consistency. It cannot detect coordinated edits, verify checkpoint tensors, confirm hosted W&B delivery or show improvement. The next exercises recheck your selection before reading audits and traces.

### Where to look

Start at `$evidence_dir/` with `collection.json` and `supervisor/index.json`. Under each `<method>/<stage>/` ask these questions.

| Question | File |
|---|---|
| Which plan, job and stage? | `request.json` |
| Which data and overrides? | `run_plan.json` |
| What did the trainer use? | `resolved_config.json` |
| Were the services active? | `logs/gateway.log` and `logs/controller.log` |
| What reached the model? | `traces/trajectory-*.jsonl` |
| What ran and in what order? | `audit/events-*.jsonl` |
| What did each update measure? | `metrics.jsonl` |

## 2. Match the training and reload records

A **checkpoint** stores model and optimizer state. The downloaded **inventory** lists files, sizes and hashes. Compare the digest of the parsed inventory within each method. [The launcher](../../experiment/matched_launch.py) recomputed role file sizes and hashes and the resolved configuration hash on the Volume, checked the inventory against the plan and algorithm, and verified the final step and directory. Here you can compare the recorded inventories only.

### Read the optimizer and refresh events

**Local** · Coming from a shortcut? [Select your collection](#select-your-collection) first. A refresh copies weights to the inference engine. An optimizer call asks the trainer to update parameters. Predict which stages can refresh weights without training.

<details>
<summary>Required · Copy read_updates for both exercises</summary>

```bash
read_updates() {
    .venv/bin/python scripts/reader_inspect.py collection --session "${reader_dir:-}" \
        --plan "${train_plan:-}" --profile "${reader_profile:-}" --folder "${evidence_dir:-}" ||
        { unset evidence_dir; return 1; }
    .venv/bin/python - "$train_plan" "$evidence_dir" <<'PY'
import json, math, re, sys
from pathlib import Path
from experiment import reader_contract as c
from experiment.reader_assets import read
from experiment.reader_evidence import loss_evidence

p, root = read(sys.argv[1]), Path(sys.argv[2])
lines = []
def need(ok, reason):
    if not ok:
        raise ValueError(reason)

def rows(path):
    data = [json.loads(s) for s in path.read_text().splitlines()]
    need(data, "empty " + path.name)
    return data

def events(name):
    return [e for e in audit if e["event"] == name]

def keyed(items, key, expected):
    out = {key(e): e for e in items}
    need(len(items) == len(out) and set(out) == set(expected), "missing or duplicate event")
    return out

def finite(x):
    return type(x) in (int, float) and math.isfinite(x)

def observed(items):
    groups, seen, cases = {}, set(), {}
    tokens = 0
    for a in items:
        rid, group, case = a["rollout"], a["group"], a["case_id"]
        reward, n = a["reward"], a["original_generated_tokens"]
        need(isinstance(rid, str) and rid.strip() and rid not in seen, "rollout ID")
        need((isinstance(group, str) and group.strip()) or
             (type(group) is int and group >= 0), "group ID")
        need(case in p["assets"]["data"]["files"]["train_main.parquet"]["case_ids"]
             and cases.setdefault(group, case) == case, "group question")
        need(finite(reward) and reward in (0, 1) and type(n) is int and n > 0, "reward or tokens")
        seen.add(rid)
        groups.setdefault(group, []).append(reward)
        tokens += n
    need(len(seen) == 32 and len(groups) == len(set(cases.values())) == 8
         and all(len(g) == 4 for g in groups.values()), "eight groups of four")
    return sum(len(set(g)) == 1 for g in groups.values()), tokens

where = "collection"
try:
    for job in p["jobs"]:
        method = job["algorithm"]
        roles = {"actor": "actor/pg_loss"}
        if method == "ppo-mc-matched-v2":
            roles["critic"] = "critic/vf_loss"
        for stage in job["stages"]:
            name = stage["name"]
            where = method + "/" + name
            run = root / where
            proof = read(run/"completion.json")
            audit = [e for f in (run/"audit").glob("events-*.jsonl") for e in rows(f)]
            training = name == "training"
            last = 0 if name == "baseline" else 2
            steps = [1, 2] if training else []
            refresh = [0, 1, 2] if training else [last]
            end, = events("trainer_returned")
            finish, = events("wandb_finished")
            need(end["global_step"] == last and end["validation_only"] is (not training)
                 and end["pid"] == proof["worker"]["trainer_pid"]
                 and finish["id"] == proof["wandb_id"], "terminal records")
            weights = keyed(events("weight_refresh"), lambda e: e["step"], refresh)
            calls = keyed(events("optimizer_step"), lambda e: (e["count"], e["role"]),
                          [(i, role) for i in steps for role in roles])
            grads = events("gradient_step")
            need(len(grads) == len(calls), "gradient count")
            if not training:
                need(not events("matched_advantages") and not events("critic_preupdate"),
                     "training evidence in evaluation")
            need([e["step"] for e in events("native_checkpoint_saved")] ==
                 ([2] if training else []), "checkpoint saves")
            counts = {r: sum(role == r for _, role in calls) for r in ("actor", "critic")}
            lines.append((where, counts, "refresh", refresh))
            if not training:
                ev = proof["evaluation"]
                need(ev["attempts_selected"] == ev["completed"] ==
                     ev["reward_posts_confirmed"] == 64, "evaluation")
                if name == "checkpoint-eval":
                    old, new = saved["worker"], proof["worker"]
                    need(proof["training_worker"] == old and old["call_id"] != new["call_id"]
                         and old["container_id"] != new["container_id"]
                         and proof["checkpoint_sha256"] == digest, "reload identity")
                    lines.append(("Reload", digest))
                    for label, worker in (("Training", old), ("Evaluation", new)):
                        lines.append((label, "call", worker["call_id"], "container", worker["container_id"]))
                continue

            saved = proof
            ident = read(run/"checkpoints/global_step_2/matched_identity.json")
            digest = c.digest(ident)
            need(digest == saved["checkpoint_sha256"] and ident["step"] == 2
                 and ident["algorithm"] == method and ident["plan_sha256"] == c.digest(p)
                 and ident["resolved_config_sha256"] == c.file_hash(run/"resolved_config.json")
                 and set(ident["roles"]) == set(roles), "inventory identity")
            for files in ident["roles"].values():
                for kind in ("model", "optim", "extra_state"):
                    item = files[kind + "_world_size_1_rank_0.pt"]
                    need(item["bytes"] > 0 and re.fullmatch("[0-9a-f]{64}", item["sha256"]),
                         "role inventory")
            diag = proof["learning_diagnostics"]
            logs = rows(run/"metrics.jsonl")
            need(loss_evidence(logs, roles) == diag["losses_by_update"], "loss mismatch")
            metrics = keyed(logs, lambda r: r["step"], steps)
            batch = keyed(diag["collections"], lambda e: e["iteration"], steps)
            groups = keyed(events("matched_advantages"), lambda e: e["iteration"], steps)
            manifests = keyed(events("collection_manifest"), lambda e: e["iteration"], steps)
            critics = keyed(events("critic_preupdate"), lambda e: e["iteration"],
                            steps if "critic" in roles else [])
            mixed = 0
            for i in steps:
                where = f"{method} update {i}"
                g, m = groups[i], metrics[i]["metrics"]
                same, tokens = observed(manifests[i]["trajectories"])
                mixed += 8-same
                expected = dict(iteration=i, generated_tokens=tokens, real_rollouts=32, constant_groups=same)
                need(c.digest(batch[i]) == c.digest(expected)
                     and c.digest({k:g[k] for k in expected}) == c.digest(expected)
                     and m["training/n_groups"] == 8 and finite(m["training/n_zero_adv_groups"])
                     and m["training/n_zero_adv_groups"] == same, "batch or token mismatch")
                start, stop = g["time"], weights[i]["time"]
                need(weights[i-1]["time"] < start < stop, "update boundaries")
                lines.append((where, "mixed groups", 8-same, "of 8"))
                for role, key in roles.items():
                    grad, = [e for e in grads if e["role"] == role and start < e["time"] < stop]
                    norm = grad["preclip_norm"]
                    need(start < calls[i, role]["time"] < grad["time"]
                         and grad["preclip_finite"] is True and grad["optimizer_called"] is True
                         and finite(norm) and norm >= 0 and finite(m[role+"/grad_norm"])
                         and norm == m[role+"/grad_norm"],
                         "gradient or call order")
                    lines.append((role, "loss", m[key], "preclip norm", norm))
                if critics:
                    pred = critics[i]["prediction"]
                    mse, outside = pred["mse"], pred["out_of_unit_interval"]
                    need(all(type(n) is int and n == tokens for n in
                             (pred["value"]["n"], pred["return"]["n"]))
                         and finite(mse) and mse >= 0 and type(outside) is int
                         and 0 <= outside <= tokens, "critic measurements")
                    lines.append(("Critic MSE", mse, "outside", outside, "of", tokens))
            label = ("observed" if mixed else "not observed") if not critics else "not applicable"
            need(type(diag["informative_reward_groups"]) is int and diag["informative_reward_groups"] == mixed
                 and diag["informative_group_relative_task_advantage"] == label, "mixed groups")
except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as err:
    sys.exit(f"Stop at {where}. Check audit, metrics and inventory ({err}).")
for line in lines:
    print(*line)
PY
}
```

</details>

Run the check. It waits until both methods pass before printing any call counts.

```bash
read_updates
```

| Stage per method | Actor / critic calls | Refresh steps |
|---|---|---|
| Baseline | 0 / 0 | 0 |
| Training, GRPO | 2 / 0 | 0, 1, 2 |
| Training, PPO-MC | 2 / 2 | 0, 1, 2 |
| Reload | 0 / 0 | 2 |

**Answer** · Both evaluations refresh without optimizing. Check the same step 2 inventory digest, the original `training_worker` and different call and container IDs. This supports reload for inference. An inventory can't restore tensors or prove optimizer-state training can resume.

### Print your training signal

**Local** · Use the output above. If you landed here directly, [select the folder](#select-your-collection), then [copy and run read_updates](#read-the-optimizer-and-refresh-events).

Each update has eight questions with four attempts each. The check recounts mixed groups from individual rewards and sums positive token counts before comparing summaries. It also matches recorded losses to local metrics. Gradient events have no step number. For each role it requires one optimizer call followed by its gradient record between the advantage calculation and refresh. This example assumes one metric row per step. Split logs need separate inspection. Missing evidence never means zero.

**December 13 measurements**, rounded. Only GRPO update 2 had a mixed group, one of eight. The other three updates each had zero. Compare the actor loss and gradient norm before clipping.

| Update | Loss | Norm |
|---|---:|---:|
| GRPO 1 | 0 | 0 |
| GRPO 2 | −3.73e−9 | 2.4594 |
| PPO-MC 1 | −0.0183 | 12.2329 |
| PPO-MC 2 | −0.245 | 13.5072 |

**Why can a real call have zero gradient?** With siblings `[0, 0, 0, 0]`, each reward equals the group mean. GRPO gets zero relative task signal. `[0, 0, 0, 1]` gives a contrast. All eight groups were constant at update 1. PPO-MC compares returns with token-level predictions, which can vary even when every attempt fails. [Unit 6 explanation](07-launch-and-monitor.md#connect-this-to-reinforcement-learning)

**Optional exercise** · Did the critic's mean squared prediction error (MSE) fall? Compare the `Critic MSE` lines after checking that prediction and return counts match the generated tokens. Here are the December 13 measurements.

| Critic | Update 1 | Update 2 |
|---|---:|---:|
| Loss | 1.8337 | 3.1305 |
| Preclip norm | 89.58 | 280.14 |
| MSE | 2.7183 | 4.4370 |
| Outside [0, 1] | 5060 / 6593 | 2020 / 2619 |

**Answer** · MSE rose on these batches. The [training loss](07-launch-and-monitor.md#reading-4-was-the-critic-a-useful-predictor) uses clipping and episode weighting. It measures something different from direct token prediction error.

## 3. Decide what the result establishes

### Follow one of your actual agent interactions

A **trace** records one attempt. A **span** records one operation within it. Can a wrong answer still demonstrate that the model received a calculator result?

**Local** · [Select your collection](#select-your-collection) first. The block below rebuilds the [integration report](../../experiment/reader_integration.py) from local files, including their hashes and stage identities. It opens the first available baseline chain, regardless of reward. Keep traces private.

<details>
<summary>Copy read_cases once for the walkthrough and paired exercise</summary>

```bash
read_cases() {
    .venv/bin/python scripts/reader_inspect.py collection --session "${reader_dir:-}" \
        --plan "${train_plan:-}" --profile "${reader_profile:-}" --folder "${evidence_dir:-}" ||
        { unset evidence_dir; return 1; }
    .venv/bin/python - "$train_plan" "$evidence_dir" <<'PY'
import json, sys
from pathlib import Path
from experiment import reader_contract as c, reader_integration as ri, summarize
from experiment.reader_assets import read

p, root = read(sys.argv[1]), Path(sys.argv[2])
ids = p["assets"]["data"]["files"]["eval_main.parquet"]["case_ids"]
before, after = "baseline", "checkpoint-eval"

def need(ok, message):
    if not ok:
        raise ValueError(message)

def panel(job, stage):
    name = stage["name"]
    run = root/job["algorithm"]/name
    request = c.stage_request(p, job, stage)
    need(read(run/"request.json") == request, "stage request")
    proof = read(run/"completion.json")
    actual = ri.report(run, request)
    need(actual == proof["model_tool_integration"] and actual["trace_files"] == 64,
         "trace list, hash or chain")
    summary, attempts = summarize.summarize(run, name, "val")
    need(summary["attempt_files_total"] == len(attempts) == 64
         and not summary["invalid_records"] and not summary["unclassified_attempt_files"]
         and all(summary[k] == proof["evaluation"][k] for k in summary if k != "run_dir"),
         "evaluation totals")
    cases = {}
    for entry, (meta, episode) in zip(actual["coverage"], attempts, strict=True):
        key = episode["case_id"]
        out = episode["outputs"]
        need("invalid_trace" not in entry and entry["episode_outcome"] == "historical_complete"
             and entry["file"] == "trajectory-" + episode["trace_id"] + ".jsonl"
             and key == meta["case_id"] and key in ids and key not in cases
             and episode["eval_split"] == "heldout" and episode["route_mode"] == "val"
             and episode["execution_status"] == "ok" and episode["exception"] is None
             and out["reward_posted"] is True and summarize.number(out["reward"])
             and out["reward"] in (0, 1) and isinstance(out["raw_answer"], str),
             "invalid, duplicate or unscored case")
        question = episode["inputs"]["question"]
        need(isinstance(question, str) and question.strip() and isinstance(out["answer"], str),
             "question or answer")
        cases[key] = (out["reward"], out["raw_answer"], entry, question, out["answer"])
    need(set(cases) == set(ids) and len(cases) == 64, "case coverage")
    return cases

def show_chain(job, cases):
    for _, _, entry, _, _ in cases.values():
        if not entry["chains"]:
            continue
        path = root/job["algorithm"]/before/"traces"/entry["file"]
        need(c.file_hash(path) == entry["sha256"], "trace changed")
        records = [json.loads(s) for s in path.read_text().splitlines()]
        spans = {r["span_id"]: r for r in records if r.get("span_id")}
        chain = entry["chains"][0]
        print(path, chain["case_id"], "tool_call_id", chain["tool_call_id"])
        for key in ("model_span", "tool_span", "continuation_span", "episode_span"):
            r = spans[chain[key]]
            print(key, json.dumps({k: r[k] for k in
                  ("span_id", "parent_span_id", "kind", "execution_status", "inputs", "outputs")}, indent=2))
        return True
    return False

shown, panels = False, []
try:
    for job in p["jobs"]:
        name = job["algorithm"]
        stages = {s["name"]: s for s in job["stages"]}
        left = panel(job, stages[before])
        right = panel(job, stages[after])
        need(all(left[k][3] == right[k][3] for k in ids), "changed question")
        panels.append((job, left, right))
    for job, left, right in panels:
        name = job["algorithm"]
        if not shown:
            shown = show_chain(job, left)
        print(name, "correct", sum(x[0] for x in left.values()),
              "to", sum(x[0] for x in right.values()))
        for label, sign in (("gain", 1), ("regression", -1), ("tie", 0)):
            keys = [k for k in ids if right[k][0]-left[k][0] == sign]
            print(label, len(keys))
            if keys:
                k = keys[0]
                for phase, cases in ((before, left), (after, right)):
                    reward, raw, entry, question, answer = cases[k]
                    print(k, phase, entry["file"], question)
                    print("raw_answer", repr(raw), "answer", repr(answer), "posted reward", reward)
    if not shown:
        print("No verified baseline chain. Inspect integration gaps.")
except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError) as err:
    sys.exit(f"Stop at {name}. Check the stage and its trace inventory ({err}).")
PY
}
```

</details>

```bash
read_cases
```

Follow `span_id` and `parent_span_id` from each operation to its enclosing episode. Match `tool_call_id` across requests. Enclosing spans can finish last.

| Record | Find |
|---|---|
| Model action | `calculate`, its ID and arguments in `outputs.content` |
| Tool observation | Same ID and arguments, then `outputs.result` |
| Later model request | The same ID and observation in `inputs.messages` |
| Scored episode | `raw_answer`, extracted `answer`, binary `reward` and `reward_posted` in `outputs` |

**Answer** · Yes. The later request shows delivery. It cannot prove that the model relied on the result. A posted zero still closes the chain. Reader v2 needs at least one verified chain in **each** of the three stages for a method to qualify. The baseline check also gates training. This walkthrough replays evaluation traces. The training integration flag comes from the recorded report.

### Compare all 64 questions

**Local** · Use the paired lines from [read_cases](#follow-one-of-your-actual-agent-interactions). All four panels must pass before counts print. Each method needs matching `case_id` and identical nonempty recorded question text before and after reload. This checks posted scores without reconstructing the dataset or rescoring answers. Include answers without a tool call. An episode with two calls still counts once. Require exactly one completed, posted binary reward per expected ID on each side. A missing reward leaves the comparison unresolved.

Why read IDs from the bound manifest? [summarize.py](../../experiment/summarize.py) defaults to `baseline-eval` and `reload-eval` for comparisons and needs a held-out file. Our stages are `baseline` and `checkpoint-eval`. The original `eval_main.jsonl` stays on the Volume. The code uses the matching ordered Parquet IDs from the plan. `historical_complete` is the parser's label for completed calculator episodes, including yours.

**Try it** · Check that gains, regressions and ties sum to 64 and gains minus regressions equal the score change. For each method open the printed filenames under `<method>/<stage>/traces/` inside your selected directory. Compare the first gain and regression if present. If either is absent, inspect a tie if available. Follow the question, tool arguments, result and final answer on both sides. A tie can hide a different strategy. The counts alone can't explain the change.

### Record your findings

- **Execution** · Which workers finished? Did the saved checkpoint reload independently?
- **Behavior** · Which observation reached a later request? What answer and reward followed?
- **Training signal** · Which calls, mixed groups, losses and norms did you observe?
- **Same questions** · How many gains, losses and ties? Describe one pair.
- **Limits** · What is missing? Local logging receipts leave [hosted W&B history](watch-your-run-in-wandb.md) independently unverified. The [December 13 qualification](../READER_QUALIFICATION_2026-12-13.md) checked it separately.
- **Next hypothesis** · For example, did a regression follow a changed calculation or a changed interpretation of the same result? Use the saved traces.

**Check your work** · Record verified results or explicit gaps for each question. One short run cannot establish generalization or algorithm superiority. Even a [completed calculator run](../READER_QUALIFICATION_2026-11-19.md#live-gpu-outcomes) can have no mixed GRPO groups. Keep the evidence and [reference](evidence-reference.md) with your notes.

[Previous · Launch training and watch it](07-launch-and-monitor.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Recover, stop and clean up](09-recover-and-retain.md)
