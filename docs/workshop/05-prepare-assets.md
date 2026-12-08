# Workshop 5 · Create storage and prepare model and data

Use your funded allocation, clean checkout and local Bash client from Workshop 4. You need the selected `MODAL_PROFILE`, `reader_profile`, `reader_dir` and `prep_plan`. If the terminal changed, [restore the session](09-recover-and-retain.md#restore-the-local-session). The **Volume** is persistent storage shared by the workers. The **registry** is a Modal Dict, a key/value store for reservations, call identities and progress.

## 1. Create the two resources once

**First resource creation by the reader CLI.** Account, project and Secret setup already used the providers. The next command verifies the authenticated workspace and existing Secret with both required keys. It then creates a **fresh Volume with `version=2`** followed by the Dict in the configured environment. Both names must be unused. Precreating the Volume causes setup to fail. Use it only when you can fund the allocation.

```bash
reader setup --plan "$prep_plan"
```

Wait for `status: resources_created`. If only the Volume exists, inspect both names in the same environment. Repeating setup will collide with that Volume. Preserve the partial allocation. The `version=2` argument records the **requested** version. After submission inspect `ownership.volume_backend_version` in the receipt for the backend metadata actually returned. Status and collection also expose this under `operations.<action>.submission`. Existing v1 allocations retain version-neutral inspection, collection and owned cancellation. [Setup implementation](../../scripts/reader_training.py) · [Volume versions](https://modal.com/docs/guide/volumes#volumes-v2)

## 2. Submit CPU preparation

The next command can start a billable image build and CPU worker (4 CPUs, 16 GiB). A **receipt** records what happened to a request. Its call ID identifies the remote invocation. Leave the terminal open until the submission returns.

```bash
reader prepare --plan "$prep_plan" --out "$reader_dir/preparation-submission.json"
```

Expect `status: submitted` and a provider-assigned `call_id` in `preparation-submission.json`. Preparation reserves `asset-allocation` in the Dict, acquires the pinned Llama weights and tokenizer and installs the fixed-date tool template. It selects Calc-X questions with seed 329, retaining raw inputs in staging. It writes a **manifest**, a list of file identities, sizes, hashes and ordered case IDs. The asset template generates synthetic data instead. [Prepared inputs](evidence-reference.md#prepared-inputs-and-worker-identities)

If the submission is unknown, the client may have lost its acknowledgment while the worker continued. Keep the receipt and reservation. Inspect the following status report and known owned calls. A new attempt number in the same Dict does not clear the reservation. [Stop or reconcile](09-recover-and-retain.md#stop-an-owned-operation)

## 3. Wait for preparation and collect its manifest

```bash
reader status --plan "$prep_plan"
```

Run status and collection interactively. A shell using `set -e` can exit on an expected 2 before you read the report.

Repeat that read-only provider query until `operations.prepare.result.status` is `completed`. Exit 2 with JSON is expected because the six GPU stages are still incomplete. An error message in place of JSON needs diagnosis. For an access error check the approved HF identity and Secret in Workshop 3. Once preparation succeeds, collect into a fresh local directory.

```bash
reader collect --plan "$prep_plan" --out "$reader_dir/prepared"
```

**Ready to bind** when `prepared/prepare/assets.json` exists under your printed session path and `prepared/collection.json` has an empty `collection_errors` list. Expect exit 2 here too. Open the manifest and locate the model revision, file hashes and data inventory. The bounded download brings back that description. Weights and staging stay on the Volume for verification. Preserve a partial download and use a different destination if collection needs repeating.

[Previous](04-profile-and-allocation.md) · [Workshop index](../READER_TRAINING.md) · [Next](06-bind-and-preflight.md)
