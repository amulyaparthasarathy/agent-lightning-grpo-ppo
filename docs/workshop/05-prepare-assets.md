<a name="workshop-5--create-storage-and-prepare-model-and-data"></a>

# Prepare the model and questions

**[Run on Modal](../READER_TRAINING.md)** · Unit 4 of 8 · Next: [Check that everything is ready](06-bind-and-preflight.md)

Use your funded allocation, clean checkout and local Bash client from Unit 3. You need the selected `MODAL_PROFILE`, `reader_profile`, `reader_dir` and `prep_plan`. If the terminal changed, [restore the session](09-recover-and-retain.md#restore-the-local-session). By the end, your own Volume will hold the pinned model and fixed task files, and you will have inspected a local manifest that identifies them.

The **Volume** is persistent storage shared by the workers. The **registry** is a Modal Dict, a key/value store for reservations, call identities and progress. All commands on this page run in your local terminal. The `prepare` command submits the download and preparation work to Modal.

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

While the original command is building an image, the receipt can already say `unknown` with a null `call_id`. The client reserves the submission before resolving the image. Watch the original terminal for build output and let it finish. If the command has exited and the submission is still unknown, the client may have lost its acknowledgment while the worker continued. Keep the receipt and reservation. Inspect the following status report and known owned calls. A new attempt number in the same Dict does not clear the reservation. [Stop or reconcile](09-recover-and-retain.md#stop-an-owned-operation)

## 3. Wait for preparation and collect its manifest

```bash
reader status --plan "$prep_plan"
```

Run status and collection interactively. A shell using `set -e` can exit on an expected 2 before you read the report.

Repeat that read-only provider query until `operations.prepare.result.status` is `completed`. Exit 2 with JSON is expected because the six GPU stages are still incomplete. An error message in place of JSON needs diagnosis. For an access error check the approved HF identity and Secret in Unit 2. Once preparation succeeds, collect into a fresh local directory.

```bash
reader collect --plan "$prep_plan" --out "$reader_dir/prepared"
```

Expect exit 2 here too. Check that `prepared/prepare/assets.json` exists under your printed session path and `prepared/collection.json` has an empty `collection_errors` list. The bounded download brings back the manifest and logs. Weights and staging stay on the Volume for verification. Preserve a partial download and use a different destination if collection needs repeating.

## 4. Inspect the inputs you prepared

Print the important identities and panel sizes from your downloaded manifest. This command reads local JSON only:

```bash
.venv/bin/python - "$reader_dir/prepared/prepare/assets.json" <<'PY'
import json
import sys
from pathlib import Path

assets = json.loads(Path(sys.argv[1]).read_text())
model = assets["model"]
print("model:", model["id"])
print("revision:", model["revision"])
print("tool parser:", model["parser"])
print("template SHA-256:", model["manifest"]["template_sha256"])
for name in ("train_main.parquet", "train_smoke.parquet",
             "eval_main.parquet", "eval_smoke.parquet"):
    panel = assets["data"]["files"][name]
    print(f"{name}: {panel['rows']} rows; SHA-256 {panel['sha256']}")
PY
```

Expect `meta-llama/Llama-3.2-3B-Instruct`, revision `0cb88a4f764b7a12671c53f0838cd831a0843b95`, and parser `llama3_json`. The template hash identifies the actual formatting the harness and serving model will use. The same model can behave differently if that formatting changes. [Model verification](../../experiment/reader_assets.py)

| Prepared panel | Rows | Use in this workshop |
|---|---:|---|
| `train_main.parquet` | 256 | Pool from which each training update selects eight questions, with four attempts per question |
| `train_smoke.parquet` | 16 | Nested training subset retained in the prepared assets; the matched reader training stages use the main pool |
| `eval_main.parquet` | 64 | The fixed baseline and checkpoint-evaluation cases for both algorithms |
| `eval_smoke.parquet` | 8 | Separate small evaluation panel retained in the assets; this six-stage workflow evaluates the 64-case panel |

In the manifest, each panel also has ordered `case_ids`. Preparation checks the split boundaries and the JSONL/Parquet copies. For the calculator, the agent sees `question`. The expected `result` stays with the verifier. A local manifest is a description of prepared inputs. Unit 5 rechecks the actual bytes on the Volume before admitting training.

**Ready to bind** when preparation completed, collection has no download errors, and the manifest's model identity and four panel counts match these expectations. Keep the manifest, prepared files and source revision together through the remaining units.

[Previous: Describe your run and set a budget](04-profile-and-allocation.md) · [All units](../READER_TRAINING.md#itinerary) · [Next: Check that everything is ready](06-bind-and-preflight.md)
