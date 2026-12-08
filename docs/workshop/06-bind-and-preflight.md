# Workshop 6 · Bind the asset manifest and pass preflight

Start at the checkout root with the same Bash client, owned profile and the manifest from Workshop 5. You will first make a new plan locally, then ask a remote CPU worker to check the files it describes. No new values are needed. If Bash lost the session variables, [restore the session](09-recover-and-retain.md#restore-the-local-session).

## 1. Make a plan for these exact inputs

The preparation plan named destinations before any files existed. Give the client the manifest returned by **your** preparation. Its file hashes become part of the training plan’s identity.

```bash
train_plan="$reader_dir/training-plan.json"
reader plan --assets "$reader_dir/prepared/prepare/assets.json" --out "$train_plan"
reader validate --plan "$train_plan"
```

Compare the two new `plan_sha256` values. They should match each other, differ from the preparation hash and report `training_admissible: true`. Open `training-plan.json` and find the manifest in `assets`. Ownership and availability still read `UNVERIFIED` in offline output. If the file is missing, return to the preparation collection. If the client rejects its task or hashes, compare the selected profile, revision and returned manifest before going online.

## 2. Verify the Volume in the worker environment

Preflight is a billable remote CPU check in the training image. The worker rehashes files on the Volume, checks source and dependency identities, loads the tokenizer, exercises valid and invalid tool requests, and checks HF and W&B read access. It reads weight files to verify hashes without loading a model for inference. For the calculator, `task_identity.visible_fields` admits the question to the prompt. The verifier keeps the expected result to score the final answer. [Follow a calculator attempt](../learning/02-follow-one-calculator-task.md)

```bash
reader preflight --plan "$train_plan" --out "$reader_dir/preflight-submission.json"
```

Wait for `status: submitted`. Then query progress from the same local terminal.

```bash
reader status --plan "$train_plan"
```

**Ready to launch** when `operations.preflight.result.status` reads `completed` and `operations.preflight.result.result.status` reads `passed`. Exit 2 with a report is expected at this point. A submitted call ID alone is insufficient. Launch compares the registry record with the durable preflight receipt on the Volume and the hash of this plan. If a package, tool or input check fails, inspect its receipt. For a project read failure, compare the Secret identity and W&B project URL. Preserve an unknown submission for [reconciliation](09-recover-and-retain.md#stop-an-owned-operation).

[Previous](05-prepare-assets.md) · [Workshop index](../READER_TRAINING.md) · [Next](07-launch-and-monitor.md)
