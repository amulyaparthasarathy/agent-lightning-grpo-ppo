<a name="workshop-1--prepare-the-local-workspace"></a>

# Set up your workspace and preview the run

**[Run on Modal](../READER_TRAINING.md)** · Unit 1 of 8 · Next: [Connect your Modal, Hugging Face and W&B accounts](03-provider-accounts.md)

In this unit you install the lab client on your computer and use it to preview the training run you will launch later. After the initial downloads, the preview works offline. It sends nothing to Modal.

| Time | Cost | Accounts |
|---|---|---|
| About 5 minutes for the commands, plus reading time | None | None |

**What you will do**

- Get a copy of the lab source that the client can trust
- Install the client that plans, submits and collects your run
- Create a private session folder with a sample run configuration
- Preview the six stages of the run and count the work each one does

**Before you begin**

- A Bash terminal on Linux or WSL2. An existing Unix development container works.
- Git
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs Python 3.12 if you do not have it
- Network access for the clone and the package downloads

## What you are setting up

In this unit your computer runs a small client that plans the work. In later units, you use the same client to submit the plan and download results. Training runs on Modal workers, which send metrics to Weights & Biases.

```mermaid
flowchart LR
    A["Your computer<br/>lab client"] -->|"plan and submit"| B["Modal<br/>CPU and GPU workers"]
    B -->|"metrics"| C["Weights and Biases"]
    B -->|"results you download"| A
```

You need no local PyTorch, CUDA or model weights. A later unit builds a Modal image with the training software and downloads the model weights and questions to persistent storage on Modal.

<a name="1-open-the-repository-root"></a>

## Step 1: Get the lab source

If you already cloned the repository from the README, or you work in an existing clean checkout, move into that folder and skip the clone.

```bash
git clone https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo.git
cd agent-lightning-grpo-ppo
```

Check the copy.

```bash
git merge-base --is-ancestor 5c069f7e9cc23d03050d13360ce43e27e47e54aa HEAD && echo "history ok"
git status --short
git rev-parse HEAD
```

**Expected output.** Your commit ID can differ from this one.

```text
history ok
f5bcf15a43ef6b692374d16014174449a74715a4
```

The middle command prints nothing when your copy has no local changes.

**Why this matters.** Every run records exactly which source code produced it. That is how you can later say which code trained a given model. Use a full Git clone with no uncommitted edits. The first command checks that the required starting commit is an ancestor of your copy. The second confirms there are no edits. The third prints the commit ID that your run will record.

| If you see | Do this |
|---|---|
| No `history ok` line | Your copy is a ZIP download or a shallow clone. Make a fresh full clone with the command above. |
| File names printed by `git status --short` | You have local edits. Keep them somewhere else and work from a fresh clone. |

<a name="2-install-the-local-client"></a>

## Step 2: Install the client

```bash
uv sync --locked --inexact --python 3.12
.venv/bin/python --version
.venv/bin/python scripts/reader_training.py --help
```

**Expected output** from the last two commands. The help text continues after these lines, and your Python patch version can differ.

```text
Python 3.12.3
usage: reader_training.py [-h] --profile PROFILE [--plan PLAN]
                          [--assets ASSETS] [--out OUT]
                          {plan,validate,setup,prepare,preflight,launch,status,collect,stop-owned}
```

**What you installed.** `uv sync` reads the lock file in the repository and builds a private environment in `.venv/`. You get the same package versions this lab was tested with, including the Modal SDK. You call that environment by path, so you never need to activate it.

The help text lists nine commands. Here is where each one fits.

| Command | What it does | Where you use it |
|---|---|---|
| `plan`, `validate` | Describe the run and check the description. Both work offline. | This unit, then [Describe your run and set a budget](04-profile-and-allocation.md) |
| `setup`, `prepare` | Create storage, then download the model and questions | [Prepare the model and questions](05-prepare-assets.md) |
| `preflight` | Check on Modal that everything is ready | [Check that everything is ready](06-bind-and-preflight.md) |
| `launch`, `status` | Start training and follow it | [Launch training and watch it](07-launch-and-monitor.md) |
| `collect` | Download the results | [Read your results](08-collect-and-verify.md) |
| `stop-owned` | Stop work that you started | [Recover, stop and clean up](09-recover-and-retain.md) |

| If you see | Do this |
|---|---|
| `uv: command not found` | [Install uv](https://docs.astral.sh/uv/getting-started/installation/), open a new terminal and repeat this step. |
| An import error from the help command | Confirm you are in the repository root and that `uv sync` finished without errors. |

<a name="3-create-the-local-reader-session"></a>

## Step 3: Create a session folder

Your session folder keeps the run configuration, saved plans and downloaded results for one run together.

```bash
mkdir -p .local
reader_dir=$(mktemp -d .local/reader-XXXXXX)
reader_template=examples/reader-profile.synthetic.json
reader_profile="$reader_dir/practice-profile.json"
cp "$reader_template" "$reader_profile"
reader() { .venv/bin/python scripts/reader_training.py "$@" --profile "$reader_profile"; }
printf 'Reader session: %s\n' "$reader_dir"
```

**Expected output.** The last six characters are random.

```text
Reader session: .local/reader-OG56Ze
```

Write this folder name down. You need it if you close the terminal.

**What you created.**

- **A session folder under `.local/`.** Git ignores `.local/`, so your private files never count as edits to the source.
- **A sample run configuration,** `practice-profile.json`. The client calls this file a *profile*. It names the accounts, the model, the task and the spending limits for a run. Open it and find `"fixture": true`. That line marks it as a sample. The client refuses to submit a sample run to Modal, so you can experiment safely. You write your real configuration in [Describe your run and set a budget](04-profile-and-allocation.md).
- **A `reader` shortcut.** It runs the client with your configuration, so the commands in every later unit stay short.

> **Keep this terminal open.** The shortcut and the folder name live in this terminal session. If you close it, follow [Restore the local session](09-recover-and-retain.md#restore-the-local-session). Do not create a second session folder.

## Step 4: Preview the run

Ask the client to plan the run, then check the plan.

```bash
reader plan --out "$reader_dir/practice-plan.json"
reader validate --plan "$reader_dir/practice-plan.json"
```

**Expected output.** Both commands print the same block. Your fingerprints can differ from this example.

```text
{
  "valid": true,
  "offline": true,
  "plan_sha256": "cfccfb3303b55412b179314eeb1713d03dbb75695e4ffdc5203c0e1454280405",
  "configuration_sha256": "4fa9953d62573b328f675710c0bce27c276d89e1c0782bbde25e2d78e432ed02",
  "source_sha256": "b4634725989d9a53645033622e44403d9b37cf49ae595080ecaf75d5b3fe1080",
  "training_admissible": false,
  "source_clean": true,
  "ownership": "UNVERIFIED",
  "availability": "UNVERIFIED",
  "assets": "not acquired/verified"
}
```

The three long values are fingerprints. For this preview, the same source and configuration produce the same values. Even a change to a tracked Markdown file changes the source fingerprint.

A **plan** is the client's saved description of the work it would submit. Here is how to read the summary.

| Line | Meaning |
|---|---|
| `valid: true` | The configuration passed every local check. |
| `offline: true` | Nothing was sent to Modal. |
| `plan_sha256` | A fingerprint of the whole plan. `plan` and `validate` must print the same value. If the source or configuration changed, validation fails. |
| `training_admissible: false` | The plan's local inputs are not complete enough to train. This is expected for the sample configuration. In [Unit 5](06-bind-and-preflight.md), you bind a manifest listing the prepared model and data files to a plan with your own configuration. Then `true` means the plan passed local checks. Remote preflight must still verify the files and access on Modal before training can start. |
| `ownership`, `availability`: `UNVERIFIED` | The client has not contacted your accounts yet. |
| `assets: not acquired/verified` | The model and questions have not been downloaded yet. |

| If you see | Do this |
|---|---|
| `ERROR: [Errno 17] File exists` | You ran `plan` twice. The client never overwrites a saved plan. Run only the `validate` command. |
| `ERROR: Stale source; regenerate plan` | The repository changed after you made the plan. Return to Step 1 and confirm your copy is clean. |

Now list the stages in the plan.

```bash
.venv/bin/python - "$reader_dir/practice-plan.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
for job in plan["jobs"]:
    stages = ", ".join(stage["name"] for stage in job["stages"])
    print(f'{job["algorithm"]}: {job["steps"]} updates, seed {job["run_seed"]}, stages: {stages}')
PY
```

**Expected output.**

```text
grpo-matched-v2: 2 updates, seed 9001, stages: baseline, training, checkpoint-eval
ppo-mc-matched-v2: 2 updates, seed 9001, stages: baseline, training, checkpoint-eval
```

`grpo-matched-v2` is GRPO and `ppo-mc-matched-v2` is PPO-MC. The suffix names the recipe that both methods share.

Each method runs three stages, one after another, with one GPU active at a time. That makes six stages in total.

- **`baseline`** scores the starting pretrained model on 64 evaluation questions.
- **`training`** runs two training updates.
- **`checkpoint-eval`** loads the saved model in a fresh worker and scores it on the same 64 questions. This shows that the saved model can be loaded and scored outside the training process. It does not explain why a score changed. You investigate that in [Read your results](08-collect-and-verify.md).

Both methods use run seed 9001 and share a question-order seed, so they get the same scheduled batches of training questions. Their other random choices, such as which tokens the agent samples, are separate.

## Connect this to reinforcement learning

The **actor** is the model that chooses the next token. Its **policy** gives the probabilities of those choices. PPO-MC also trains a **critic** to predict the return. In this lab, the return is the reward at the end of the episode.

- An **episode** is one attempt at one question, from the first model call to the scored answer.
- A **group** contains four attempts at the same question.
- A **training update** is one complete round of collecting eight groups (32 episodes) and training on them. The preview labels these rounds `updates`.

An **optimizer** uses a learning signal to adjust model weights. Each GRPO training update makes one actor optimizer call. Each PPO-MC training update makes one critic optimizer call followed by one actor optimizer call. A call alone does not prove that the model improved.

| Stage | Episodes | Actor optimizer calls | Critic optimizer calls | What it tells you |
|---|---:|---:|---:|---|
| GRPO `baseline` | 64 | 0 | 0 | How the starting policy performs |
| GRPO `training` | 2 × 32 = 64 | 2 | 0 | Whether attempts at the same question earned different rewards |
| GRPO `checkpoint-eval` | 64 | 0 | 0 | How the saved policy performs |
| PPO-MC `baseline` | 64 | 0 | 0 | How the same starting policy performs |
| PPO-MC `training` | 2 × 32 = 64 | 2 | 2 | How many times the trainer calls each optimizer |
| PPO-MC `checkpoint-eval` | 64 | 0 | 0 | How the saved policy performs |
| **Whole run** | **384** | **4** | **2** | |

Each method runs 64 + 64 + 64 = 192 episodes. These are planned counts. They become real only if every stage completes.

**Interpret.** Each method collects its own 64 training episodes on the same scheduled question batches. Why does PPO-MC make twice as many optimizer calls?

<details>
<summary>Answer</summary>

Both methods compare the observed reward with a reference to calculate an **advantage**, a measure of how much better or worse an attempt did than expected.

**GRPO** uses the average reward of the four attempts at the same question. That gives it a reference without training a critic. If all four rewards are equal, their advantages are zero. See the [recorded example](07-launch-and-monitor.md#connect-this-to-reinforcement-learning).

**PPO-MC** uses a learned critic to predict the expected return given the history so far. That prediction is the reference. Training the critic takes the extra optimizer call.

For the mathematics, read [Chapter 4, GRPO step by step](../learning/04-grpo-step-by-step.md) and [Chapter 5, PPO-MC step by step](../learning/05-ppo-mc-step-by-step.md).

</details>

<a name="checkpoint"></a>

## Check your work

You are ready for the next unit when all four are true.

- [ ] Step 1 printed `history ok` and a commit ID, and `git status --short` printed nothing
- [ ] The help command listed nine commands
- [ ] You wrote down your session folder name
- [ ] `plan` and `validate` printed the same `plan_sha256`, with `valid: true`

## What you accomplished

You installed and verified the local client, then created and validated a training plan at no cost. You counted six scheduled stages and 384 planned episodes. You can now explain why each training update takes one optimizer call for GRPO and two for PPO-MC.

## Clean up

There are no cloud resources to clean up. Keep your session folder for the next unit.

## Next steps

**Next unit** · [Connect your Modal, Hugging Face and W&B accounts](03-provider-accounts.md)

Optional · [Practice without an account](02-practice-plan.md) reuses this plan for a workload prediction and repeats the preview for a second task.
