<a name="optional-workshop-2--make-and-inspect-an-offline-practice-plan"></a>

# Practice without an account

**[Run on Modal](../READER_TRAINING.md)** · Optional practice · Continue the route: [Connect your Modal, Hugging Face and W&B accounts](03-provider-accounts.md)

How much work will the trainer do? Predict the workload from your Unit 1 plan, then switch tasks and see which parts of the plan change.

| Time | Cost | Accounts |
|---|---|---|
| About 5 minutes for the commands, plus reading time | None | None |

**What you will do**

- Read the facts a plan records about a run
- Predict the number of episodes and optimizer calls, then check your prediction
- Plan a second task in a throwaway folder
- Change one setting and watch the plan's fingerprint change

**Before you begin**

- [Unit 1](01-local-workspace.md) completed, with its terminal still open. If you closed it, follow [Restore the local session](09-recover-and-retain.md#restore-the-local-session) first.

**You can repeat this page as often as you like.** It reuses the Unit 1 plan and creates a fresh folder for the second task. Nothing here changes your session's run configuration, so you can return to it at any point in the route.

<a name="1-save-a-plan-for-the-calculator"></a>

## Step 1: Read the plan from Unit 1

Define a practice shortcut. It runs the client with the sample configuration in whichever folder you name, and it leaves your `reader` shortcut alone.

```bash
practice() { local dir="$1"; shift; .venv/bin/python scripts/reader_training.py "$@" --profile "$dir/practice-profile.json"; }
test -f "$reader_dir/practice-plan.json" || practice "$reader_dir" plan --out "$reader_dir/practice-plan.json"
practice "$reader_dir" validate --plan "$reader_dir/practice-plan.json"
```

The second line creates the plan only if it is missing. The client never overwrites a saved plan.

**Expected output.** The same block you saw in Unit 1, with `valid: true` and the same `plan_sha256`.

<a name="2-read-what-the-client-scheduled"></a>

Now print the facts the plan records.

```bash
.venv/bin/python - "$reader_dir/practice-plan.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
print("source commit:", plan["source"]["commit"])
print("task:", plan["task_identity"]["name"])
print("prepared model and data:", plan["assets"])
for job in plan["jobs"]:
    shared = job["seed_streams"]["paired_question_order"]
    print(job["algorithm"], "| run seed", job["run_seed"], "| question-order seed", shared)
PY
```

**Expected output.** Your commit can differ.

```text
source commit: f5bcf15a43ef6b692374d16014174449a74715a4
task: calculator-v1
prepared model and data: None
grpo-matched-v2 | run seed 9001 | question-order seed 1028282608
ppo-mc-matched-v2 | run seed 9001 | question-order seed 1028282608
```

**What this shows.**

- The plan is tied to one commit of the source. That is the commit you checked in Unit 1.
- No model or data has been prepared, which is one reason this plan cannot train.
- Both methods share one question-order seed, so they are scheduled the same batches of training questions. Open the file and look under `seed_streams` to see that every other random stream differs between the two methods.

The run configuration lets you choose a supported task, your accounts and your spending limits. It has no field for the learning rate, the model family or the number of training updates. Those are fixed by the recipe. See [Training settings](training-settings.md#model-episodes-and-updates).

<a name="3-predict-the-work-without-a-model"></a>

## Step 2: Predict the workload

Predict the number of episodes, actor optimizer calls and critic optimizer calls for each method. Use what you know from Unit 1. Baseline and the final evaluation each score 64 questions once. Each of the two training updates collects four attempts on each of eight questions.

```bash
.venv/bin/python - "$reader_dir/practice-plan.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
for job in plan["jobs"]:
    stages = [stage["name"] for stage in job["stages"]]
    updates = job["steps"] * stages.count("training")
    evaluations = stages.count("baseline") + stages.count("checkpoint-eval")
    episodes = evaluations * 64 + updates * 8 * 4
    critic_calls = updates if job["algorithm"] == "ppo-mc-matched-v2" else 0
    print(job["algorithm"], "episodes", episodes, "actor", updates, "critic", critic_calls)
PY
```

**Expected output.**

```text
grpo-matched-v2 episodes 192 actor 2 critic 0
ppo-mc-matched-v2 episodes 192 actor 2 critic 2
```

Each method accounts for 64 + 2 × 8 × 4 + 64 = 192 episodes. The `actor` and `critic` columns count planned optimizer calls. No episodes have run.

## Step 3: Plan a second task

The lab ships a second task. Instead of a calculator, the agent looks up the status of an asset. Plan it in a new throwaway folder.

```bash
practice_dir=$(mktemp -d .local/practice-XXXXXX)
cp examples/reader-profile.asset.synthetic.json "$practice_dir/practice-profile.json"
practice "$practice_dir" plan --out "$practice_dir/practice-plan.json"
practice "$practice_dir" validate --plan "$practice_dir/practice-plan.json"
printf 'Practice folder: %s\n' "$practice_dir"
```

**Expected output.** Two matching summary blocks, then the folder name. The last six characters are random.

```text
Practice folder: .local/practice-xr8Mho
```

Each time you repeat this step you get a new folder, so it never collides with an earlier plan.

Print the task and the schedule.

```bash
.venv/bin/python - "$practice_dir/practice-plan.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
print("task:", plan["task_identity"]["name"])
for job in plan["jobs"]:
    print(job["algorithm"], "updates", job["steps"], "stages", len(job["stages"]))
PY
```

**Expected output.**

```text
task: asset-status-v1
grpo-matched-v2 updates 2 stages 3
ppo-mc-matched-v2 updates 2 stages 3
```

## Step 4: See what changes a fingerprint

Change one setting in the throwaway configuration, then plan again to a new file.

```bash
.venv/bin/python - "$practice_dir/practice-profile.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
profile = json.loads(path.read_text())
profile["attempt"] = 2
path.write_text(json.dumps(profile, indent=2) + "\n")
print("attempt is now", profile["attempt"])
PY
practice "$practice_dir" plan --out "$practice_dir/changed-plan.json"
```

Compare this summary with the one from Step 3.

| Fingerprint | Step 3 | After the change |
|---|---|---|
| `configuration_sha256` | `74963ccd…` | `a9ec2446…` |
| `plan_sha256` | `c75a38a7…` | `a72d9010…` |
| `source_sha256` | `b4634725…` | `b4634725…` |

Your values can differ from these. Changing the configuration changes both the configuration and plan fingerprints. You did not change the source, so its fingerprint stayed the same.

Now ask the client to check the first plan against the changed configuration.

```bash
practice "$practice_dir" validate --plan "$practice_dir/practice-plan.json"
```

**Expected output.**

```text
ERROR: Configuration changed; regenerate plan
```

An exit code of `2` is expected here. A plan is valid only for the exact source and configuration that produced it. When you later hold a trained model, its plan tells you which code and which settings made it.

## Connect this to reinforcement learning

Both tasks have the same schedule. Each method has 192 planned episodes and two training updates. That means two actor optimizer calls for each method and two critic optimizer calls for PPO-MC alone.

**Interpret.** When you switched tasks, did you change the starting policy, the environment or the learning method?

<details>
<summary>Answer</summary>

The **environment**. In reinforcement learning the environment is everything the agent acts on and is scored by. Here that is the questions, the tool the agent can call and the scorer that turns a final answer into a reward.

Both tasks use the same starting pretrained model. Its **policy** assigns probabilities to the next token given the history. Different questions and tool instructions can change those probabilities even with the same weights. The **learning methods** did not change either. Each method keeps its training settings when you switch tasks.

That separation is what lets you reuse a training pipeline on a new problem. [Adapt the agent to a different tool](../TASK_ADAPTATION.md) shows exactly which files define the environment. [Chapter 2](../learning/02-follow-one-calculator-task.md) follows one episode through it.

</details>

## Check your work

- [ ] Step 1 printed the same `plan_sha256` you saw in Unit 1
- [ ] Your workload prediction matched the output of Step 2, or you can explain the difference
- [ ] Step 3 printed `task: asset-status-v1`
- [ ] Step 4 ended with `Configuration changed; regenerate plan`

## Clean up

Check that `practice_dir` still names the temporary `.local/practice-` folder printed in Step 3. Remove only that folder. Keep your `.local/reader-` session folder.

```bash
rm -r "$practice_dir"
```

## Next steps

**Continue the route** · [Connect your Modal, Hugging Face and W&B accounts](03-provider-accounts.md)

Or stop here. For more local practice, try the [scripted asset exercise](../TASK_ADAPTATION.md#run-the-local-checks).
