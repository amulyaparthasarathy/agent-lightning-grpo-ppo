# Reader profile reference · all 41 fields

**Modal route** · [Itinerary](../READER_TRAINING.md#itinerary) · [Choose Modal or Tinker](choose-your-route.md)

This profile belongs to `scripts/reader_training.py`. Tinker uses the [plans and effective settings in its workshop](tinker-calculator.md#2-freeze-the-questions-and-the-two-recipes); these 41 fields do not configure Tinker.

Use this reference while filling in the private JSON in Workshop 4. These are the fields in the standard calculator profile. Account names and funding limits come from your allocation. The task template supplies the fixed recipe. Keep credentials in the named Modal Secret. Supply its name in the profile.

## Fictitious calculator allocation

```json
{
  "schema": "reader-task-v2",
  "fixture": false,
  "modal": {
    "profile": "reader-lab",
    "workspace": "my-modal-workspace",
    "environment": "main",
    "app": "reader-calc-001-app",
    "registry": "reader-calc-001-registry",
    "volume": "reader-calc-001-volume",
    "secret": "reader-lab-credentials"
  },
  "paths": {
    "model": "reader-assets/llama3b-v1",
    "data": "reader-assets/calculator-v1",
    "staging": "reader-staging/preparation-a01",
    "output": "reader-runs"
  },
  "experiment": "reader-calc-001",
  "attempt": 1,
  "wandb": {"entity": "my-wandb-team", "project": "agent-rl-lab"},
  "model": {
    "id": "meta-llama/Llama-3.2-3B-Instruct",
    "revision": "0cb88a4f764b7a12671c53f0838cd831a0843b95",
    "profile": "llama3b",
    "parser": "llama3_json"
  },
  "task": "calculator-v1",
  "algorithms": ["grpo-matched-v2", "ppo-mc-matched-v2"],
  "resources": {"gpu": "H100!", "cpu": 16, "memory_mib": 196608},
  "bounds": {
    "stage_seconds": 3600,
    "startup_seconds": 600,
    "preparation_seconds": 3600,
    "preflight_seconds": 900,
    "concurrency": 1,
    "worker_hourly_usd": 10,
    "supervisor_hourly_usd": 0.1,
    "preparation_budget_usd": 5,
    "training_budget_usd": 125,
    "build_budget_usd": 10,
    "storage_gib": 300,
    "retention_days": 7,
    "storage_budget_usd": 7,
    "collection_gib": 2,
    "total_budget_usd": 148
  }
}
```

| Reader JSON field | Action | Where to get the value or what it controls |
|---|---|---|
| `schema` | Keep fixed | `reader-task-v2` for new plans. |
| `fixture` | Must replace | Change the practice template’s `true` to `false` for the real allocation. |
| `modal.profile` | Must replace | Local label from `modal profile current`. |
| `modal.workspace` | Must replace | Workspace name reported by `modal token info`. |
| `modal.environment` | Must replace | Existing namespace selected from `modal environment list`. |
| `modal.secret` | Must replace | Exact name of your two-key Secret in that environment. |
| `modal.app` | Choose/review | Fresh name for the app under which workers run. |
| `modal.volume` | Choose/review | Fresh name for persistent files. Leave this name unused so reader setup can create the v2 Volume. |
| `modal.registry` | Choose/review | Fresh name for the Modal Dict (key/value store). Setup creates it for reservations, operation status and call identities. |
| `wandb.entity`, `wandb.project` | Must replace | Exact owning namespace and existing project from the W&B project URL. |
| `experiment`, `attempt` | Choose/review | Label this allocation and choose an integer 1–99 (start with 1). Together they name the run directory, e.g. `reader-runs/reader-calc-001/a01`. |
| `paths.model` | Choose/review | Destination for the pinned weights and tokenizer inside the Volume. Preparation populates it. Model selection is fixed below. |
| `paths.data` | Choose/review | Prepared task data in the same Volume. Use the selected task’s template default for a first run. |
| `paths.staging` | Choose/review | Acquisition and preparation files retained for independent verification. |
| `paths.output` | Choose/review | Parent directory for this allocation’s stage evidence and checkpoints. |
| `model.id`, `model.revision`, `model.profile`, `model.parser` | Keep fixed | Exact Hub identifier, commit, lab model/tokenizer configuration and tool-call parser shown above. |
| `task` | Choose/review | Select `calculator-v1` or `asset-status-v1` via its template. Omit `purpose` for this six-stage procedure. The [asset development variant](../TASK_ADAPTATION.md#greedy-evaluation-does-not-test-sampled-training) has different stages. |
| `algorithms` | Keep fixed | Both algorithm IDs in the order shown. |
| `resources.gpu`, `resources.cpu`, `resources.memory_mib` | Keep fixed | `H100!`, 16 CPUs and 196608 MiB host memory per GPU worker. |

All four paths are relative to the root of your Volume, mounted at `/data` on workers. For example, `reader-assets/llama3b-v1` becomes `/data/reader-assets/llama3b-v1` remotely. Use 1–180 characters from ASCII letters, digits, underscore, dot, slash and hyphen. Empty components, `.`, `..`, a leading slash and the protected first components `models`, `runs`, `exports`, `restored`, `phase2`, `data-small` are rejected. The four paths must differ and none may contain another.

## Allocation bounds

All `bounds` values must be positive and finite. Times, sizes, days and concurrency below require integers. The dollar figures are **example planning allowances**. Review current prices, existing exposure, capacity and retention for your separately funded account. Your actual provider charges can exceed $148. This JSON neither enforces a provider spending cap nor grants spending authority. [Modal pricing](https://modal.com/pricing) · [Budget validation](../../experiment/reader_contract.py)

| Field under `bounds` | Action | Example | Meaning and accepted limits |
|---|---|---:|---|
| `stage_seconds` | Choose/review | 3600 | Deadline per GPU stage, 300–7200 seconds. |
| `startup_seconds` | Choose/review | 600 | Startup heartbeat deadline, 60–1800 seconds and strictly less than the stage deadline. |
| `preparation_seconds` | Choose/review | 3600 | CPU asset preparation, 300–3600 seconds. |
| `preflight_seconds` | Choose/review | 900 | CPU verification, 60–900 seconds. |
| `concurrency` | Keep fixed | 1 | Exactly one GPU stage at a time. |
| `worker_hourly_usd` | Choose/review | 10 | Combined worker rate used in reservations, minimum $7/hour. |
| `supervisor_hourly_usd` | Choose/review | 0.10 | Declared supervisor rate, minimum $0.07/hour. The six-stage reservation charges supervisor time at the higher example worker rate. |
| `preparation_budget_usd` | Choose/review | 5 | Preparation and preflight allowance, minimum $3. |
| `training_budget_usd` | Choose/review | 125 | Must cover all six stage deadlines plus the supervisor deadline at the worker rate. |
| `build_budget_usd` | Choose/review | 10 | Image-build allowance, minimum $5. Cache availability, build time and cold-build compatibility can vary. |
| `storage_gib` | Choose/review | 300 | Monitored file-size threshold for the four paths, 100–300 GiB. Usage can overshoot between checks. |
| `retention_days` | Choose/review | 7 | Review retained files in 1–7 days. No automatic expiry or deletion takes place. |
| `storage_budget_usd` | Choose/review | 7 | At least `storage_gib × 0.09 × retention_days / 30` dollars. Ongoing retention can incur additional charges. |
| `collection_gib` | Choose/review | 2 | Bounded evidence download, 1–5 GiB per collection. Reserve $0.04/GiB in the total. |
| `total_budget_usd` | Choose/review | 148 | At least the sum of training, preparation, build and storage allowances plus the collection reservation. |

For the example, six stage deadlines total 21,600 seconds. The supervisor gets those 21,600 seconds **plus 600**, so the training allowance must cover `(21,600 + 22,200) × $10 / 3,600`, about $121.67. The example reserves $125 for that category. All categories together require `$125 + $5 + $10 + $7 + $0.08 = $147.08`. A previously successful cached image provides no measurement of a fresh cold build.

[Previous · Complete the reader profile and review the allocation](04-profile-and-allocation.md) · [Workshop index](../READER_TRAINING.md) · [Next · Create storage and prepare model and data](05-prepare-assets.md)
