<a name="workshop-6--bind-the-asset-manifest-and-pass-preflight"></a>

# Check that everything is ready

**[Run on Modal](../READER_TRAINING.md)** · Unit 5 of 8 · Next: [Launch training and watch it](07-launch-and-monitor.md)

Start at the checkout root with the same Bash client, owned profile and the manifest from Unit 4. You will first make a new plan locally, then ask a remote CPU worker to check the files it describes. By the end, the exact plan you intend to launch will have a successful, durable preflight record. No new values are needed. If Bash lost the session variables, [restore the session](09-recover-and-retain.md#restore-the-local-session).

## 1. Make a plan for these exact inputs

The preparation plan named destinations before any files existed. Give the client the manifest returned by **your** preparation. Its file hashes become part of the training plan’s identity.

```bash
train_plan="$reader_dir/training-plan.json"
reader plan --assets "$reader_dir/prepared/prepare/assets.json" --out "$train_plan"
reader validate --plan "$train_plan"
```

Compare the two new `plan_sha256` values. They should match each other, differ from the preparation hash and report `training_admissible: true`. Open `training-plan.json` and find the manifest in `assets`. Ownership and availability still read `UNVERIFIED` in offline output. If the file is missing, return to the preparation collection. If the client rejects its task or hashes, compare the selected profile, revision and returned manifest before going online.

`training_admissible: true` means that the local plan has the required structure, source and asset identities. The remote files and provider access are checked next. Keep the preparation plan as well: its identity belongs to the earlier preparation submission, while the new plan binds those returned assets to training.

## 2. Verify the Volume in the worker environment

Preflight is a billable remote CPU check in the training image. The worker rehashes files on the Volume, checks source and dependency identities, loads the tokenizer, exercises valid and invalid tool requests, and checks HF and W&B read access. It reads weight files to verify hashes without loading a model for inference. For the calculator, `task_identity.visible_fields` admits the question to the prompt. The verifier keeps the expected result to score the final answer. [Follow a calculator attempt](../learning/02-follow-one-calculator-task.md)

```bash
reader preflight --plan "$train_plan" --out "$reader_dir/preflight-submission.json"
```

Wait for `status: submitted`. Then query progress from the same local terminal.

```bash
reader status --plan "$train_plan"
```

Look for this structure in the status output. This is an illustrative excerpt of a successful CPU preflight, not a measured result from your allocation:

```json
{
  "evidence_complete": false,
  "operations": {
    "preflight": {
      "result": {
        "status": "completed",
        "result": {"status": "passed"}
      }
    }
  }
}
```

The two status fields answer different questions: the outer `completed` says the CPU action finished; the inner `passed` says its checks succeeded. `evidence_complete: false` and exit 2 are expected because the six GPU stages have not run. GPU kernels, model loading and agent execution are checked inside those later stages. CPU preflight success does not establish a model result.

**Ready to launch** when the two preflight statuses match this excerpt. A submitted call ID alone is insufficient. Launch compares the registry record with the durable preflight receipt on the Volume and the hash of this plan. If a package, tool or input check fails, inspect its receipt. For a project read failure, compare the Secret identity and W&B project URL. Preserve an unknown submission for [reconciliation](09-recover-and-retain.md#stop-an-owned-operation).

[Previous: Prepare the model and questions](05-prepare-assets.md) · [All units](../READER_TRAINING.md#itinerary) · [Next: Launch training and watch it](07-launch-and-monitor.md)
