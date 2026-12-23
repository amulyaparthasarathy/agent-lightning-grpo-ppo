<a name="workshop-4--complete-the-reader-profile-and-review-the-allocation"></a>

# Describe your run and set a budget

**[Run on Modal](../READER_TRAINING.md)** · Unit 3 of 8 · Next · [Prepare the model and questions](05-prepare-assets.md)

Two plans can both pass local checks. How do you know which one describes your run?

You'll turn the six names from [Unit 2](03-provider-accounts.md) into a private configuration, budget for six GPU stages and check the destinations before spending anything.

| Time | Cost | Accounts |
|---|---|---|
| Allow a few minutes to edit and check the plan, plus budget review | Free locally | No login needed |

**Before you begin** · Bring your [six names](03-provider-accounts.md#your-six-name-worksheet) and funding estimates. Use the clean checkout, Bash session and `reader` function from [Unit 1](01-local-workspace.md#3-create-the-local-reader-session). The commands work offline without a GPU. You can skip optional practice.

**New terminal?** [Restore the existing session](09-recover-and-retain.md#restore-the-local-session) first. Before `profile.json` exists, recovery selects the practice file. Afterwards it selects your copy. For an offline preparation plan, the steps below keep the existing files. If you attempted setup, submitted work or aren't sure, [recover the original operation](09-recover-and-retain.md#if-a-check-or-submission-fails). Never repeat setup to recover a shell.

## 1. Fill in the allocation

A **profile** describes your choices. A **plan** records those choices alongside the source revision, file fingerprints and scheduled work. The preparation plan tells a worker where to put the model and questions.

**Predict** · If you double the training allowance and raise the total to cover it, will the actor get twice as many updates?

Load the [shortcuts](../../scripts/reader_profile.sh) and select a private copy of the Unit 1 template.

```bash
source scripts/reader_profile.sh && initialize_profile
```

Expect `Created` or `Keeping` followed by a path ending in `/profile.json`. Stop on an error. The practice files and your Modal login selection stay unchanged.

**Already have an offline preparation plan?** Leave `profile.json` unchanged and go straight to [Step 3](#3-bind-those-choices-to-the-clean-source) to review and validate your saved plan.

Open `profile.json` in your editor. Use the [complete example and all 41 fields](reader-profile.md) for details. The names below are fictitious.

1. **Accounts.** Copy `modal.profile`, `modal.workspace`, `modal.environment`, `modal.secret`, `wandb.entity` and `wandb.project` from your worksheet. Enter names only.
2. **New resources.** Choose unused names following the [Unit 2 rules](03-provider-accounts.md#check-names-before-creating-anything). The app groups workers. The registry records reservations and progress. The Volume holds persistent files. Leave creation to the lab.
3. **Run identity.** Set `experiment` to your label and `attempt` to an integer from 1 to 99. Attempt 1 becomes `a01`. This number identifies the allocation, separate from an agent's attempts at a question.
4. **Paths.** Keep the four separate Volume paths for model, data, staging and output. With `paths.output` set to `reader-runs` and `experiment` set to `reader-calc-001`, expect `reader-runs/reader-calc-001/a01`.
5. **Recipe.** Keep the schema, pinned Llama model, tokenizer settings, tool parser, calculator task and both algorithms. Each GPU stage requests one H100, 16 CPUs and 192 GiB of host memory. Keep one stage at a time. [Training settings](training-settings.md)
6. **Funding.** Review the time limits, rates, storage and spending allowances in `bounds` in Step 2.

| Field | Example |
|---|---|
| `modal.app` | `reader-calc-001-app` |
| `modal.registry` | `reader-calc-001-registry` |
| `modal.volume` | `reader-calc-001-volume` |

## 2. Check what you can fund

Review the [bounds and accepted ranges](reader-profile.md#allocation-bounds) with whoever funds the workspace. The **training allowance** must cover the GPU stages and the CPU supervisor that schedules them.

- Six stages × 3,600 seconds gives **21,600 GPU seconds**.
- The supervisor deadline adds a fixed 600 seconds, giving **22,200 seconds**. The startup check has its own setting.
- The [validator](../../experiment/reader_contract.py) conservatively applies the worker rate to both, even though the profile declares a lower supervisor rate. `(21,600 + 22,200) / 3,600 × $10` gives about **$121.67**. The example allows **$125**.

The **total allocation** also covers work outside training.

| Planning item | USD |
|---|---:|
| Training and supervisor | 125.00 |
| Preparation and preflight | 5.00 |
| Image builds | 10.00 |
| Storage | 7.00 |
| Collection, 2 GiB × 0.04 | 0.08 |
| **Combined** | **147.08** |
| **Configured total** | **148.00** |

Collection costs $0.04 per GiB in this calculation. The validator uses `collection_gib` to include it in the total. With these settings, $147.07 falls short.

The $148 planning allowance sets no billing cap. Check [current prices](https://modal.com/pricing), other usage and separate [Modal budget controls](https://modal.com/docs/guide/budgets). Actual charges can exceed your plan.

**When charges can start** · Unit 4 can incur storage, build and CPU charges. Unit 5 runs billable CPU preflight. Unit 6 starts GPU work. Storage can continue after workers stop. Review the files within the seven days you budgeted. The retention setting does not delete them.

**Historical example** · The [December 13 qualification](../READER_QUALIFICATION_2026-12-13.md) had a $40 authorization ceiling across two historical allocations. Posted gross usage before credits was $5.75, including $4.96 for the successful six-stage app. Your costs can differ.

## 3. Bind those choices to the clean source

### Review your destinations before creating a plan

Open the selected `profile.json` and compare these items with your notes.

- [ ] All six names match your [Unit 2 worksheet](03-provider-accounts.md#your-six-name-worksheet), including the environment and project.
- [ ] The app, registry, Volume and four paths match your storage choices.
- [ ] The experiment label and attempt give the intended output directory.
- [ ] The training allowance and total cover the bounds you reviewed.

A typo like `agent-rl-labs` instead of `agent-rl-lab` can pass validation. An offline check cannot tell which account, environment or project you intended.

For a new allocation, change `"fixture": true` to `"fixture": false` and save. This removes the practice safeguard. Saving submits nothing.

### Create and validate the plan

**Local, free** · One shortcut runs the [profile checks](../../scripts/reader_profile.py) and the offline planning commands from Unit 1.

```bash
plan_preparation
```

For a new plan, the shortcut runs `reader plan` to save your choices in `preparation-plan.json`. It runs `reader validate` on both new and existing plans, then inspects the saved file. Only after all checks pass does it export your chosen `MODAL_PROFILE` in this terminal. On failure, stop. Your previous selection stays in place.

**Read the terminal summaries.** On first use, compare `plan_sha256` from `plan` and `validate`. They must match. Record the hash with your session folder. On repeat visits, only validation runs. Compare its hash with your record. The commit and tracked files, including Markdown, affect it.

Check the rest of the CLI summary.

- `valid`, `offline` and `source_clean` should all be `true`.
- `training_admissible` should be `false` and `assets` should say `not acquired/verified`.
- `ownership` and `availability` should both say `UNVERIFIED`. Planning contacted no providers.

### Inspect the saved plan

Read the last part of the same output. Even a valid plan could point at the wrong project. Compare its destinations and allowances with your notes.

**Expected inspection output** for the fictitious allocation in the [profile reference](reader-profile.md). Your names and allowances may differ.

```text
Selected profile.json and preparation-plan.json
profile.fixture false assets null
modal.profile reader-lab
modal.workspace my-modal-workspace
modal.environment main
modal.app reader-calc-001-app
modal.registry reader-calc-001-registry
modal.volume reader-calc-001-volume
modal.secret reader-lab-credentials
wandb.entity my-wandb-team
wandb.project agent-rl-lab
paths.model reader-assets/llama3b-v1
paths.data reader-assets/calculator-v1
paths.staging reader-staging/preparation-a01
paths.output reader-runs
root reader-runs/reader-calc-001/a01
grpo-matched-v2 2 updates
baseline, training, checkpoint-eval
ppo-mc-matched-v2 2 updates
baseline, training, checkpoint-eval
GPU seconds 21600
Supervisor seconds 22200
Training $125
Total $148
```

**Does a larger allowance buy more updates?** The recipe still schedules two updates per method. The training allowance covers the planned GPU and supervisor time. The total also includes preparation, builds, storage and collection.

**Why is training still blocked?** The saved plan has `assets null` because the model and questions have no verified file list yet. [Unit 4](05-prepare-assets.md) prepares them. [Unit 5](06-bind-and-preflight.md) uses their manifest, a list of files and hashes, to create a training plan. Even when `training_admissible` becomes `true` locally, that exact plan must pass remote CPU preflight before launch.

## Connect this to reinforcement learning

**Predict** · Four of the six stages only evaluate the model. How many attempts use GPU time without an optimizer update?

GRPO and PPO-MC train independent copies of the same starting model. Each method evaluates 64 questions before training and again after reloading the saved model. Each trains twice, with four attempts on each of eight questions per update. Each attempt is one episode.

| Count | GRPO | PPO-MC | Both |
|---|---:|---:|---:|
| Train<br>episodes | 64 | 64 | 128 |
| Eval<br>episodes | 128 | 128 | 256 |
| All<br>episodes | 192 | 192 | 384 |
| Actor calls | 2 | 2 | 4 |
| Critic calls | 0 | 2 | 2 |

Each method makes two optimizer calls for its actor, the model choosing tokens. PPO-MC also makes two for its critic, which predicts reward. The 256 evaluation episodes use GPU inference to generate answers with no optimizer calls.

**If 256 of 384 episodes are evaluations, do they account for two-thirds of GPU spending?** Episode counts alone can't tell you. Answer lengths vary and training also computes gradients and updates weights. Compare measured stage durations and billed rates to estimate the split.

## If a check fails

### Found a typo after planning?

**Only planned offline, with no remote operation attempted** · Keep the original folder and write down its name. In a fresh Bash terminal at the same clean checkout, repeat [Unit 1 Steps 3 and 4](01-local-workspace.md#3-create-the-local-reader-session) to make a separate session and practice plan. Return to Step 1 here, enter the corrected names in the new copy and review them before planning. Confirm the corrected project in the inspection output.

**Setup attempted, resources or receipts exist, or submission is uncertain** · Stop. Keep the original profile, plans, receipts and reservations. [Reconcile existing work](09-recover-and-retain.md#if-a-check-or-submission-fails) in that session before making another plan. Never retry setup to check what happened.

### Other checks

- **Name or path rejected** · Use exact compatible identifiers and four distinct resource names including the Secret. Restore the separate relative paths from the template. Avoid absolute paths, `..` and nested destinations.
- **Budget rejected** · Check the training minimum and then the total, including collection. Stop if funding falls short.
- **Stale source or changed profile** · Compare `git status --short`, `git rev-parse HEAD`, the plan's `source.commit` and saved profile. Return to the original inputs or use the recovery steps above.

## Check your work

- [ ] The selected `profile.json` matches the preparation plan and `fixture` is false.
- [ ] Names, root, six stages, time bounds and funding match my choices.
- [ ] The hashes agree and training is blocked pending prepared inputs.

You've described a run against a specific revision without reserving resources. Keep this session and revision.

Before going online, [recheck the Modal context](03-provider-accounts.md#1-select-a-modal-workspace-and-environment). Continue only with permission and funding.

[Previous · Connect your Modal, Hugging Face and W&B accounts](03-provider-accounts.md) · [All units](../READER_TRAINING.md#itinerary) · [Next · Prepare the model and questions](05-prepare-assets.md)
