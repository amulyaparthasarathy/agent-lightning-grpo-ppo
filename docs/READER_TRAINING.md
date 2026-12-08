# Reader-owned reference training

**Start with [Workshop 1 · Prepare the local workspace](workshop/01-local-workspace.md).** If you can read basic Python, you can plan an experiment in which a model learns from attempts to use a calculator. In Workshops 1–2 you will inspect the proposed work and predict its size without running a model. You can finish there.

With your own funded accounts, Workshops 3–9 take the same calculator recipe through preparation, two short training jobs and independent evaluation of the saved weights. The recipe pairs group relative policy optimization (GRPO) and a Monte Carlo form of proximal policy optimization (PPO-MC) using the same pinned Llama 3.2 3B Instruct model. The workshop numbers describe operations. The [eight chapters](learning/README.md) explain the mechanics and measured results.

## Where the work happens

| Where | What happens there | What crosses the boundary |
|---|---|---|
| Your computer | Bash and the Python client make plans and read evidence. An optional, separate CPU harness can run a scripted tool interaction. | Offline practice stays here. The funded route sends plans and saves submission receipts. |
| Provider accounts | Your Modal workspace owns the workers and storage. Hugging Face supplies approved model files. Weights & Biases (W&B) receives stage metrics. | The worker receives private credentials through a named Modal Secret. The profile contains names and paths. |
| Modal CPU → GPU → local client | CPU workers prepare and verify inputs. A supervisor schedules one GPU stage at a time. Each algorithm evaluates, trains, then reloads on a fresh worker. | A persistent Volume holds inputs and checkpoint tensors. The client collects bounded evidence for inspection. |

## What you need

For the offline route, bring Bash on Linux or WSL2 (an existing Unix Workbench works), Git, uv, an editor, and network access for the initial clone and uncached packages or Python 3.12. After installation, the practice plan and workload exercise run without network access. The optional [asset exercise](TASK_ADAPTATION.md#run-the-local-checks) installs a separate locked CPU environment and uses local sockets.

The funded route additionally requires a Modal workspace with GPU access, individual access to the gated Hugging Face model, a writable W&B project, and a budget covering compute, builds, collection and retention. The example $148 allocation is a planning worksheet. It grants no spending authority and sets no provider cap.

## Itinerary

| Workshop | Leave with |
|---|---|
| <a name="client-and-source"></a>[1 · Prepare the local workspace](workshop/01-local-workspace.md) | Clean full checkout, commit ID and locked client |
| <a name="try-a-plan-without-an-account"></a>[2 · Make and inspect an offline practice plan](workshop/02-practice-plan.md) | Validated practice plan and predicted episode/update counts |
| <a name="configure-a-reader-owned-allocation"></a>[3 · Configure Modal, Hugging Face and W&B](workshop/03-provider-accounts.md) | Verified account names and a named two-key Modal Secret |
| <a name="5-fill-in-the-reader-json"></a>[4 · Complete the reader profile and review the allocation](workshop/04-profile-and-allocation.md) | Private profile, reviewed bounds and a preparation plan |
| <a name="create-storage-and-prepare-the-model-and-data"></a>[5 · Create storage and prepare model and data](workshop/05-prepare-assets.md) | Fresh Volume and registry, preparation receipt and downloaded asset manifest |
| <a name="bind-actual-inputs-preflight-then-launch"></a>[6 · Bind the asset manifest and pass preflight](workshop/06-bind-and-preflight.md) | Asset-bound training plan and passing CPU preflight receipt |
| [7 · Launch and monitor the six-stage workflow](workshop/07-launch-and-monitor.md) | One submission receipt and a supervisor index for both jobs |
| <a name="find-your-outputs-and-interpret-the-result"></a>[8 · Collect evidence and verify independent reload](workshop/08-collect-and-verify.md) | Bounded evidence directory and a training/reload identity comparison |
| <a name="stop-and-recover-within-ownership"></a>[9 · Recover your terminal, stop owned work and retain evidence](workshop/09-recover-and-retain.md) | Recovered shell, retained receipts and a storage review decision |

**The credential-free route ends after Workshop 2.** Keep your plan and compare the two algorithm predictions. You may also try the [local calculator-to-asset extension](TASK_ADAPTATION.md#run-the-local-checks) or inspect [historical calculator evidence](READER_QUALIFICATION_2026-11-19.md#live-gpu-outcomes). Start Workshop 3 only if you choose the reader-funded route.

## Configuration and evidence references

<a name="read-the-effective-recipe"></a>[Effective training settings](workshop/training-settings.md) · [All 41 profile fields and example JSON](workshop/reader-profile.md) · <a name="what-the-reference-workflow-qualifies"></a>[Qualification, metrics and build limits](workshop/evidence-reference.md)

### Section shortcuts

- Recipe · <a name="model-episodes-and-updates"></a>[model, seeds and episodes](workshop/training-settings.md#model-episodes-and-updates) · <a name="how-a-collection-changes-the-weights"></a>[weight updates](workshop/training-settings.md#how-a-collection-changes-the-weights) · <a name="where-the-recipe-runs"></a>[worker and serving settings](workshop/training-settings.md#where-the-recipe-runs) · <a name="predict-the-work-without-a-model"></a>[workload exercise](workshop/02-practice-plan.md#3-predict-the-work-without-a-model)
- Accounts · <a name="1-select-a-modal-workspace-and-environment"></a>[Modal](workshop/03-provider-accounts.md#1-select-a-modal-workspace-and-environment) · <a name="2-obtain-hugging-face-access-to-the-pinned-model"></a>[Hugging Face](workshop/03-provider-accounts.md#2-obtain-hugging-face-access-to-the-pinned-model) · <a name="3-select-a-wb-project-and-create-a-wb-api-key"></a>[W&B](workshop/03-provider-accounts.md#3-select-a-wb-project-and-create-a-wb-api-key) · <a name="4-create-the-secret-in-the-exact-modal-environment"></a>[Secret](workshop/03-provider-accounts.md#4-create-the-secret-in-the-exact-modal-environment)
- Allocation · <a name="6-review-the-allocation-before-the-first-submission"></a>[budget](workshop/04-profile-and-allocation.md#2-check-what-you-can-fund) · <a name="make-the-real-preparation-plan-locally"></a>[preparation plan](workshop/04-profile-and-allocation.md#3-bind-those-choices-to-the-clean-source) · <a name="if-a-check-or-submission-fails"></a>[failure diagnosis](workshop/09-recover-and-retain.md#if-a-check-or-submission-fails) · <a name="resume-from-another-terminal"></a>[terminal recovery](workshop/09-recover-and-retain.md#restore-the-local-session)
- Evidence · <a name="prepared-inputs-and-worker-identities"></a>[prepared inputs and worker identities](workshop/evidence-reference.md#prepared-inputs-and-worker-identities) · <a name="reading-the-collected-metrics"></a>[collected metrics](workshop/evidence-reference.md#reading-the-collected-metrics) · <a name="historical-matching-build-limits-and-next-seams"></a>[historical matching and build limits](workshop/evidence-reference.md#historical-matching-build-limits-and-next-seams)
