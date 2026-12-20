<a name="workshop-8--collect-evidence-and-verify-independent-reload"></a>

# Read your results

**[Run on Modal](../READER_TRAINING.md)** · Unit 7 of 8 · Next · [Recover, stop and clean up](09-recover-and-retain.md)

**Did the trained agent change its behavior?** PPO-MC went from 27 to 30 correct on the same 64 questions. **Predict** how many questions changed from wrong to right or right to wrong. Would you bet on three?

You'll separate what ran, what the agent did, what reached the optimizer and what changed after reload.

| Time | Cost | Accounts |
|---|---|---|
| Public exercise, about 5 minutes | Free | None |
| Optional practice, about 5 minutes | Free | None |
| First download, varies with size | Transfer may cost money | Original Modal workspace |
| Review a saved run, allow 15 minutes | Free locally | No login needed |

These are planning estimates. [Remote storage](09-recover-and-retain.md#retain-the-evidence) can keep accruing charges while you work offline.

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

This file can't name the changed cases. The [older six-run study](../learning/07-read-the-experiment-results.md) used different runs.

**No account?** Try the [practice lab](#change-one-answer-without-an-account) below. **Have a run?** Go to [your download](#1-bring-the-evidence-home) or [read an older download](#read-an-older-download).

## Change one answer without an account

**Optional · local · free** · Use the Unit 1 environment. You'll compare two simulated sets of answers on the same three questions. The practice files are separate from the December 13 measurements and any run of your own.

**Predict** · The calculator returns 5 for `2+3` both times. The agent first answers −1 and later answers 5. Must the total score go up?

At the repository root, use `--answer` to set the later answer to question A. A correct final answer earns 1. A wrong one earns 0.

```bash
.venv/bin/python scripts/reader_practice.py --answer 5
```

**Simulated output** · Find these lines near the top. Each batch contains eight training questions with four attempts each. A group is **mixed** when its attempts earn different rewards.

```text
Batch 1 | mixed groups 0/8
  First group [0, 0, 0, 0] | advantages [0.0, 0.0, 0.0, 0.0]
Batch 2 | mixed groups 1/8
  First group [0, 1, 0, 0] | advantages [-0.5, 1.5, -0.5, -0.5]
```

An **advantage** tells GRPO how well an attempt did compared with others on the **same** question. Positive values favor the choices the agent made. Negative values discourage them. An all-zero group gives no relative reward signal.

In the first group of batch 2, the average reward is 0.25. The successful attempt is 0.75 above average. Divide by the sample standard deviation of 0.5, plus a tiny constant, to get an advantage near **+1.5**. [Work through the calculation in Unit 6](07-launch-and-monitor.md#reading-2-one-mixed-group-changes-the-gradient).

Now find the **evaluation** on three separate questions. A chain means the calculator result reached a later model request.

```text
Simulation | correct 2 -> 2 | episodes with a chain 1 -> 1
  Gains 1
  Regressions 1
  Ties 1
```

Open `baseline-A.jsonl` and `checkpoint-eval-A.jsonl` in the printed practice folder. Each line records one operation. Find `call-1` in the calculator request, the tool's response and the next model request. On the last line, compare `answer` and `reward`. The final answer earns the point. **Which question cost the agent that point elsewhere?**

**Change one thing** · Keep the training rewards and tool results fixed. Give the later answer to A as −1 again. Predict the new counts, then check them.

```bash
.venv/bin/python scripts/reader_practice.py --answer -1
```

<details>
<summary>Check the two scores and explain what stayed fixed</summary>

On the first pass A improved, B regressed and C stayed correct. On the second pass A stayed wrong. B still regressed, so the score fell by one.

```text
Simulation | correct 2 -> 1 | episodes with a chain 1 -> 1
  Gains 0
  Regressions 1
  Ties 2
```

Both passes show the same advantages and the same number of tool interactions. You changed an evaluation answer by hand. The simulation ran no optimizer or model, so it cannot tell you whether training caused a change in behavior.

</details>

Each command creates a fresh folder under `.local` starting with `unit7-`. When done, you can remove just the exact folders printed by these two commands. The [practice script](../../scripts/reader_practice.py) uses the same group counting, tool matching and paired comparison as the run analysis. It creates no plans, checkpoints or receipts.

**Continue without an account** · If you came straight here from Unit 1, [try the public comparison](#read-your-results) first. Skip the download and private commands. Compare the [recorded training measurements](#print-your-training-signal) and [simulated interaction](#follow-one-of-your-actual-agent-interactions), then [connect the two to reinforcement learning](#connect-this-to-reinforcement-learning). Use public numbers in [your findings](#record-your-findings) and mark individual December 13 answers unknown.

## 1. Bring the evidence home

**Predict** · Your download finishes with exit 0. Does that prove the files belong to your run?

Imagine comparing the starting policy from one run with the reloaded policy from another. Both scores could be correct, yet the difference would tell you little about what training changed. First match each worker's receipt (its record of the work) to the plan and call you submitted.

**Already downloaded?** Skip the online step. At the original clean commit, [restore the session](09-recover-and-retain.md#restore-the-local-session) in a new terminal and [select your collection](#select-your-collection). At a later commit, you can [read an older download](#read-an-older-download) offline.

**Need to collect?** Use your original calculator session and [restore it](09-recover-and-retain.md#restore-the-local-session) first in a new terminal. Even a change to the guide can trigger `Checkout changed`. The inspector prints the saved and current commits. [Find the original checkout](09-recover-and-retain.md#find-the-original-checkout) before continuing. Keep your files and plans.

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
| Checkout changed or uncommitted changes (1) | [Return to the original checkout](09-recover-and-retain.md#find-the-original-checkout) or [read an older download](#read-an-older-download) from a clean copy. |
| Other failure (1) or no decision | Keep all files and [reconcile in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails). |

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

### Read an older download

**Local, free** · You already have a complete calculator download and want to study it from a newer checkout. Skip session restoration. Keep the output private.

**Predict** · You pulled an update to this guide. Which commit should you cite for the weights, and which for the analysis?

Use a clean [Unit 1 checkout](01-local-workspace.md) with the same Git origin and the run commit in its history. Keep the download inside the original session with its profile, both plans, three submission receipts and any transfer records. Have the **training** fingerprint you recorded in [Unit 5](06-bind-and-preflight.md#1-make-a-plan-for-these-exact-inputs) ready. The public summary alone cannot run this exercise.

```bash
.venv/bin/python scripts/reader_archive.py
```

Enter the exact collection directory (for example, the full path to `results-2`), then paste the 64 characters after `Verified training plan` from your notes. Keep the preparation fingerprint separate. Computing a new value from the download would defeat this cross-check.

**Expected result** · Look for `Archive analysis only. No session restored.` The **run commit** identifies the code that trained the model. The **analysis commit** identifies the code reading the saved records today. Record both. A different analysis commit doesn't mean the model received another update.

**Failed or incomplete?** Keep the files and check the session and fingerprint against your notes. For missing history or an unsupported runtime, [find the original checkout](09-recover-and-retain.md#find-the-original-checkout). Never rebuild a plan or repeat a submission to fill a gap.

**December 13 archive check** · The owner ran the [archive reader](../../scripts/reader_archive.py) offline on the retained calculator download. The update measurements and paired counts agreed with the [public summary](../../evidence/reader-qualification-20261213.json). The check used disk records only. It could not confirm the original transfer exit code.

Here is the PPO-MC comparison reconstructed from those public counts. Seven questions switched between right and wrong. Why did the score go up by only three?

```text
ppo-mc-matched-v2 | correct 27 -> 30 | episodes with a chain 53 -> 53
  Gains 5
  Regressions 2
  Ties 57
```

Five gains minus two regressions give three. The unchanged chain count tells you how many episodes included a verified tool interaction in each panel. You still need individual traces to tell whether the same questions had one.

**Both reports printed?** Skip the next two commands. Read the [optimizer and refresh lines](#read-the-optimizer-and-refresh-events), then [follow one tool result](#follow-one-of-your-actual-agent-interactions). Can you find a nonzero gradient and a wrong answer in the same run? What would you still need to establish improvement?

<details>
<summary>What did the archive check verify?</summary>

The [archive reader](../../scripts/reader_archive.py) reconstructs the run's source and packaged file fingerprints from local Git history without running old code. It accepts matching runtimes and one reviewed pair whose only difference affects a separate 256-question holdout audit. It checks the same session, transfer records, worker receipts and six stages as the regular reader. Both analyses must pass before either report appears.

If you see `Disk records only`, the original transfer outcome remains unverified. [Investigate unexpected loss](09-recover-and-retain.md#if-a-check-or-submission-fails).

This check cannot verify model bytes or live provider state. It leaves your shell and Modal profile alone and grants no permission to collect, launch or stop work.

</details>

## 2. Match the training and reload records

**Predict** · Which worker can load new weights and answer questions without making a single optimizer call?

A **checkpoint** saves training state. A **refresh** copies weights to the engine that generates answers. An **optimizer call** asks the trainer to update parameters. A worker can refresh weights just to evaluate them.

### Read the optimizer and refresh events

**Local, free** · Already ran the archive reader? Use its first report and skip this command. Both regular commands use your own [selected collection](#select-your-collection). Each rechecks the original session and download. Keep the output private. With no download, use the [recorded measurements](#print-your-training-signal) and simulated examples instead.

```bash
.venv/bin/python scripts/reader_inspect.py updates \
    --session="${reader_dir:-}" --plan="${train_plan:-}" --profile="${reader_profile:-}" \
    --folder="${evidence_dir:-}" || { unset evidence_dir; false; }
```

**Simulated output** · Excerpt from a synthetic GRPO run. Count the actor calls, then check the first gradient.

```text
grpo-matched-v2
  baseline | actor 0 | critic 0 | refresh 0
  training | actor 2 | critic 0 | refresh 0, 1, 2
  Update 1 | mixed groups 0/8
    actor loss 0 | preclip norm 0
  Update 2 | mixed groups 1/8
    actor loss 0 | preclip norm 1.5
  checkpoint-eval | actor 0 | critic 0 | refresh 2
```

**Answer** · Both evaluation workers refresh without optimizing. The baseline uses step 0. The new evaluation worker loads step 2. Only training calls the optimizer, twice for the actor in each method and twice for the critic in PPO-MC.

Find `Step 2 inventory matches` for each method. An **inventory** lists checkpoint filenames, sizes and hashes. Look for different call and container IDs on the two lines below it. The inventory should agree **within** a method, while the workers should differ. This supports an independent reload for inference.

<details>
<summary>What did the local check establish?</summary>

The [launcher](../../experiment/matched_launch.py) checked the actual checkpoint files on the Volume. Here the [analysis code](../../scripts/reader_analysis.py) compares the saved inventory with the training plan, method, configuration hash, training receipt and reload record. Your download cannot verify the tensor bytes or show that training can resume from the saved optimizer state.

The inspector reads all six stages before displaying results. For each update it counts groups from the rewards, adds up generated tokens and matches losses and gradient norms to the metrics. A gradient record has no step number. Its role and time must place it after the corresponding optimizer call, between the advantage calculation and the next refresh. This exercise expects one metrics row per step. Split logs require separate inspection.

</details>

**If either regular command fails**, the selection clears. For `Local check failed`, follow the [local result table](#select-your-collection). The checkout or session can fail before any trace is read. `Analysis stopped` identifies the stage and records to inspect. Missing evidence never means zero. Preserve the files, [investigate in Unit 8](09-recover-and-retain.md#if-a-check-or-submission-fails), then [select the collection again](#select-your-collection) once resolved. Neither command transfers files or starts work.

### Print your training signal

**Predict** · If the actor loss rounds to zero, must the gradient also be zero? Compare the two GRPO updates in [your output](#read-the-optimizer-and-refresh-events) or use the table below.

**December 13 measurements**, rounded. The norm is the size of the actor gradient before clipping. Each update covers eight questions, with four attempts per question. A group is **mixed** if its attempts earned different rewards.

| Update | Mixed groups | Actor loss | Norm |
|---|---:|---:|---:|
| GRPO 1 | 0 | 0 | 0 |
| GRPO 2 | 1 | −3.73e−9 | 2.4594 |
| PPO-MC 1 | 0 | −0.0183 | 12.2329 |
| PPO-MC 2 | 0 | −0.245 | 13.5072 |

**Try it** · Take four rewards `[0, 0, 0, 0]`. Subtract their mean from each. Now change the second reward to 1 and repeat. Which attempt gets a positive relative signal?

<details>
<summary>Check your calculation and explain the two gradients</summary>

The first four differences are zero. For `[0, 1, 0, 0]` the mean is 0.25. The differences are `[−0.25, 0.75, −0.25, −0.25]` before scaling. Only the second attempt is above average.

GRPO had no within-question contrast in update 1. The optimizer ran with zero actor gradient. In update 2, one mixed group provided a contrast. Contributions to the loss nearly cancelled, yet changing a weight affected the different generated tokens differently. The gradient was nonzero. [Work through the scaling in Unit 6](07-launch-and-monitor.md#connect-this-to-reinforcement-learning).

PPO-MC subtracts the critic's prediction from the return at each generated token. Even when every attempt fails, predictions can vary with the history. Zero mixed groups alone tells you little about PPO-MC's gradient.

</details>

**Optional exercise** · Did the critic predict the returns more accurately on the second batch? Compare your `Critic MSE` lines or use the December 13 measurements. MSE is the mean squared prediction error over generated tokens.

| Critic | Update 1 | Update 2 |
|---|---:|---:|
| Loss | 1.8337 | 3.1305 |
| Preclip norm | 89.58 | 280.14 |
| MSE | 2.7183 | 4.4370 |
| Outside [0, 1] | 5060 / 6593 | 2020 / 2619 |

**Answer** · MSE rose on these two different batches. The [critic training loss](07-launch-and-monitor.md#reading-4-was-the-critic-a-useful-predictor) uses clipping and episode weighting. To find out whether answers changed, turn to the same evaluation questions before and after training.

## 3. Decide what the result establishes

### Follow one of your actual agent interactions

**Predict** · A calculator returns the right number. The next model request contains that number. Can the episode still earn zero?

A **trace** records one attempt. Each operation in it is a **span**. The command follows the first verified baseline interaction it finds, regardless of reward, then pairs the evaluation answers for both methods.

**No download?** Skip the command and use the simulated output below.

**Already read an archive?** Skip this command and use the second report.

**Local, free** · For the regular command, [select your collection](#select-your-collection) first. You can run this independently of `updates`. Keep questions, answers, identifiers and trace paths private.

```bash
.venv/bin/python scripts/reader_inspect.py cases \
    --session="${reader_dir:-}" --plan="${train_plan:-}" --profile="${reader_profile:-}" \
    --folder="${evidence_dir:-}" || { unset evidence_dir; false; }
```

**Simulated output** · One synthetic question. Follow the number from the tool to the scored answer.

```text
  Question 'Calculate 0+5' | case 'eval_main0'
  Episode 'episode' | tool_call_id 'call-1'
  Model 'request' requested calculate '{"expression": "0+5"}'
  Tool 'tool' returned '5'
  Later request 'final' received '5'
  Raw answer '### ANSWER: -1 ###' | answer '-1' | posted reward 0
```

**Answer** · Yes. The tool returned 5 and the model received 5. The final answer was −1. Delivery tells us what the model could see. It cannot tell us why the model answered that way.

**With your own download** · Open the printed baseline trace. Match each `span_id` to the enclosing episode through `parent_span_id`. Match the calculator call ID across the three operations. The episode may finish last.

| Record | Find |
|---|---|
| Model action | `calculate`, its ID and arguments in `outputs.content` |
| Tool observation | Same ID and arguments, then `outputs.result` |
| Later model request | The same ID and observation in `inputs.messages` |
| Scored episode | `raw_answer`, extracted `answer`, binary `reward` and `reward_posted` in `outputs` |

A posted zero still completes the chain. The workshop requires at least one verified chain in each stage for a method to meet its integration criterion. The baseline check also gates training. This command rebuilds the [integration report](../../experiment/reader_integration.py) for evaluation traces. Training coverage comes from the saved report. If no baseline chain is available, the command reports the gap.

### Compare all 64 questions

Find the paired counts in [the same output](#follow-one-of-your-actual-agent-interactions). Each method gets a summary plus the first available example of each outcome.

**Simulated output** · From the same synthetic run. What did the unchanged total hide?

```text
grpo-matched-v2 | correct 2 -> 2 | episodes with a chain 1 -> 1
  Gains 1
  Regressions 1
  Ties 62
```

This example has one gain, one regression and 62 ties. One wrong answer became correct while another went the other way. Check your own counts with two identities.

- Gains + regressions + ties = 64.
- Gains − regressions = final correct − baseline correct.

**With your own download**, open the two printed filenames under `<method>/<stage>/traces/` in the selected directory. Start with a regression or gain. If neither exists, choose a tie. Did the calculation change, did the agent interpret the same result differently, or did it answer without a tool? A tie can hide a change in strategy.

<details>
<summary>Which answers count, and when does the comparison stop?</summary>

The inspector checks all four sets of 64 answers before printing any trace or comparison. It verifies stage requests, trace hashes and evaluation totals. Each expected `case_id` must have the same nonempty question text across the four sets and one completed, posted binary reward per set. A missing reward leaves the comparison unresolved. An answer without a tool counts. Two calls in one attempt still count once.

The original `eval_main.jsonl` stays on the Volume. The inspector uses the ordered IDs in the plan's Parquet manifest and [summarize.py](../../experiment/summarize.py) with the workshop's `baseline` and `checkpoint-eval` stages. It checks posted scores without reconstructing the dataset or rescoring answers.

</details>

## Connect this to reinforcement learning

**Predict** · In the December 13 run, GRPO's second update had one mixed group out of eight and an actor gradient norm of 2.4594. After reload, 54 of 64 episodes had a verified calculator interaction. Only 25 answers were correct. **At least how many episodes had a verified interaction and still earned zero?**

<details>
<summary>Check your lower bound</summary>

Even if all 25 correct answers came from those 54 episodes, **54 − 25 = 29** still earned zero. If one correct answer came from outside that group, the minimum rises to 30.

The gradient tells you training received a signal. The interaction tells you the tool result reached the model. The reward depends on the final answer. After reload, one more episode had a verified interaction and two fewer answers were correct.

Did either newly wrong answer gain a verified interaction? You need the paired traces to find out. The public totals count episodes, so they also leave the number of individual calls unknown.

</details>

Trace the signal through [GRPO's group comparison](../learning/04-grpo-step-by-step.md), [PPO-MC's critic](../learning/05-ppo-mc-step-by-step.md) and [one complete update](../learning/06-one-complete-training-update.md).

### Record your findings

- **Execution** · Which workers finished? Did the saved checkpoint reload independently?
- **Behavior** · Which observation reached a later request? What answer and reward followed?
- **Training signal** · Which calls, mixed groups, losses and norms did you observe?
- **Same questions** · How many gains, losses and ties? Describe one pair.
- **Limits** · What is missing? Local logging receipts leave [hosted W&B history](watch-your-run-in-wandb.md) independently unverified. The [December 13 qualification](../READER_QUALIFICATION_2026-12-13.md) checked it separately.
- **Next hypothesis** · For example, did a regression follow a changed calculation or a changed interpretation of the same result? Use the saved traces.

**Check your work** · Record verified results or explicit gaps for each question. One short run cannot establish generalization or algorithm superiority. Even a [completed calculator run](../READER_QUALIFICATION_2026-11-19.md#live-gpu-outcomes) can have no mixed GRPO groups. Keep the evidence and [reference](evidence-reference.md) with your notes.

[Previous · Launch training and watch it](07-launch-and-monitor.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Recover, stop and clean up](09-recover-and-retain.md)
