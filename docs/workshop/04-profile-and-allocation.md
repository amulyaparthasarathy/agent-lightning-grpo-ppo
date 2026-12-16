<a name="workshop-4--complete-the-reader-profile-and-review-the-allocation"></a>

# Describe your run and set a budget

**[Run on Modal](../READER_TRAINING.md)** · Unit 3 of 8 · Next: [Prepare the model and questions](05-prepare-assets.md)

Return to the local Bash terminal at the checkout root with the calculator session created in [Unit 1](01-local-workspace.md#3-create-the-local-reader-session). Use the same `reader` function and client. You can skip the optional practice page. This page only edits local files and validates a plan. It connects the names you saw in the provider interfaces to the resources the workers will request. If you closed Bash, [restore the session](09-recover-and-retain.md#restore-the-local-session) first.

## 1. Fill in the allocation

Make a separate working copy of the saved template once. If you already edited `profile.json`, keep that file and select it as `reader_profile`. The original fixture remains available for the optional local rehearsal.

```bash
reader_profile="$reader_dir/profile.json"
cp -n "$reader_dir/practice-profile.json" "$reader_profile"
```

Open that file in your editor. The examples below are fictitious. Use the [complete 41-field reference, example JSON and accepted ranges](reader-profile.md) while editing.

| In the JSON | What to enter | Example |
|---|---|---|
| `fixture` | Set to false for your own allocation. | `false` |
| `modal.profile`, `modal.workspace`, `modal.environment`, `modal.secret` | Copy the CLI label, authenticated workspace name, listed environment and Secret name from Unit 2. | `reader-lab`, `my-modal-workspace`, `main`, `reader-lab-credentials` |
| `wandb.entity`, `wandb.project` | Copy the two segments from the existing project URL. | `my-wandb-team`, `agent-rl-lab` |
| `modal.app`, `modal.registry`, `modal.volume` | Choose distinct, unused names. Reserve the Volume and registry names on paper. Setup creates both. | `reader-calc-001-app`, `reader-calc-001-registry`, `reader-calc-001-volume` |
| `paths`, `experiment`, `attempt` | Keep the template’s four separate storage paths. Choose a label and attempt number. | `paths.output=reader-runs`, `experiment=reader-calc-001`, `attempt=1` produce `reader-runs/reader-calc-001/a01` |

Keep the template's pinned model, tokenizer/parser, algorithms and resource sizes. The GPU stages each request one H100, 16 CPUs and 192 GiB of **host** RAM. The standard allocation runs one GPU stage at a time. [Fixed training settings](training-settings.md)

## 2. Check what you can fund

Review every `bounds` field with the person funding the account. With the example 3,600-second stage limit, six GPU stages reserve 21,600 seconds plus a supervisor deadline of 22,200 seconds. The validator prices both at the example worker rate of $10/hour, about $121.67 together. The example allocates $125 to training, $5 to preparation, $10 to builds, $7 to storage and $0.08 to evidence collection. A $148 total covers the $147.08 sum. Actual charges can exceed it. This is a reader planning allowance, with no provider-enforced cap or grant of execution authority. [Budget fields and limits](reader-profile.md#allocation-bounds)

## 3. Bind those choices to the clean source

The preparation plan describes where the worker will put the model and data. Select your Modal profile from the edited JSON and validate this first plan locally. Expect matching hashes and `training_admissible: false` because there are no prepared assets yet.

```bash
MODAL_PROFILE="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["modal"]["profile"])' "$reader_profile")"
export MODAL_PROFILE
prep_plan="$reader_dir/preparation-plan.json"
reader plan --out "$prep_plan"
reader validate --plan "$prep_plan"
```

**Ready for setup** when the two `plan_sha256` values match, `training_admissible` is false and your funding covers the selected bounds. In `preparation-plan.json` check `profile.modal`, `root` and `bounds.max_gpu_seconds`. False training admission is expected here: you have described destinations, but have not prepared and bound the actual model/data files. If validation rejects a name or a path, compare the literal provider identifier and the path rules in the profile reference. Reconcile an old plan or receipt before creating a new session. Keep this profile and revision through collection.

[Previous: Connect your Modal, Hugging Face and W&B accounts](03-provider-accounts.md) · [All units](../READER_TRAINING.md#itinerary) · [Next: Prepare the model and questions](05-prepare-assets.md)
