# Run agent training in your own Modal environment

**Modal route.** Start with [Choose your training route](workshop/choose-your-route.md) if you are deciding between providers. Continue here to operate the Agent Lightning, VERL and vLLM stack on Modal, or follow [Run on Tinker](workshop/tinker-calculator.md) for hosted Qwen LoRA training. Both methods are live-qualified on the calculator panel. Each route has its own client setup, account requirements, plans and recovery commands.

**Start with [Workshop 1 · Prepare the local workspace](workshop/01-local-workspace.md), then follow Workshops 3–9.** You will create your own training allocation, prepare a model and calculator tasks, measure a baseline, train, and inspect an independent evaluation of the saved weights. The instructions assume basic Python and a Unix terminal, with the reinforcement-learning explanations linked when they become useful.

The recipe pairs group relative policy optimization (GRPO) and a Monte Carlo form of proximal policy optimization (PPO-MC) using the same pinned Llama 3.2 3B Instruct model. Each algorithm gets a 64-case baseline, two training updates and a separate 64-case checkpoint evaluation. A supervisor schedules the six stages on one GPU lane. You will use the existing public reader client throughout. The [eight chapters](learning/README.md) explain the mechanics and measured results.

**Workshop 2 is optional.** It lets you inspect a local practice plan and predict the workload before using accounts. The cloud path includes the session setup it needs in Workshop 1 and works without completing that exercise.

## What a completed workshop gives you

You should be able to point to a real calculator interaction, explain how its answer earned a reward, identify the recorded training updates, and show that another worker loaded the checkpoint for evaluation. You will also have case-level baseline/reload results and know which cases improved or regressed. A completed workflow is an operational result; improved model quality is a separate experimental outcome.

Practice that interpretation in the shared [behavior-analysis lab](learning/labs/behavior-analysis.md): inspect authored traces locally, explain what a reward conceals and justify one controlled follow-up. The same lesson supports the Tinker route.

Use the [observability guide](OBSERVABILITY.md) to choose between collected traces, paired outcomes, W&B metrics and optional Docent analysis. This Modal recipe still requires its writable W&B project. The optional Docent lesson starts with local synthetic preparation, has no effect on the training stack and has not yet passed a hosted service pilot.

The [historical calculator qualification](READER_QUALIFICATION_2026-11-19.md) and [asset-status qualification](PHASE3_QUALIFICATION_2026-11-24.md) establish earlier live runs of the public reader workflow. The [Volume v2 workshop qualification](READER_QUALIFICATION_2026-12-13.md) exercised the current six-stage workshop on newly provisioned Volume v2 storage, with one GPU lane. It records the normal-cache image build, a dependency correction and the actual scores. Each workspace still needs its own access and funding checks. Keep the [qualification and build boundaries](workshop/evidence-reference.md) with your results.

## Where the work happens

| Where | What happens there | What crosses the boundary |
|---|---|---|
| Your computer | Bash and the Python client make plans, submit actions and read evidence. An optional, separate CPU harness can run a scripted tool interaction. | The client sends plans and saves submission receipts. A local plan alone submits no worker. |
| Provider accounts | Your Modal workspace owns the workers and storage. Hugging Face supplies approved model files. Weights & Biases (W&B) receives stage metrics. | The worker receives private credentials through a named Modal Secret. The profile contains names and paths. |
| Modal CPU → GPU → local client | CPU workers prepare and verify inputs. A supervisor schedules one GPU stage at a time. Each algorithm evaluates, trains, then reloads on a fresh worker. | A persistent Volume holds inputs and checkpoint tensors. The client collects bounded evidence for inspection. |

## What you need

Bring Bash on Linux or WSL2 (an existing Unix Workbench works), Git, uv, an editor, and network access for the initial clone and uncached packages or Python 3.12. A local GPU is not required. The client setup stays separate from the remote CUDA/training stack.

For this Modal route, you also need a workspace with GPU access, individual access to the gated Hugging Face model, a writable W&B project, and a budget covering compute, builds, collection and retention. The example $148 allocation is a planning worksheet. It grants no spending authority and sets no provider cap. Workshops 3–4 connect your account names and resource choices to that allocation before setup creates anything. Tinker uses its own account and local evidence files; the Modal/Hugging Face/W&B credential setup below is not a prerequisite for that route.

## Limits to understand before starting

- The reference reader supports the pinned Llama model, two updates and one GPU stage at a time. New Volume v2 storage was observed in the workshop qualification. Multiple concurrent GPU writers and parallel multi-seed execution remain unqualified; Volume v2 alone does not change the supervisor's single-lane schedule.
- Native actor and critic checkpoints contain training state, but this Modal workshop qualifies independent evaluation reload. It does not demonstrate resumed optimizer-state training. Terminal-session recovery in Workshop 9 recovers the existing allocation's status and evidence.
- The image build used normal provider caches. A completely cold build of every parent layer, fresh-account access and future capacity are not established by a previous success. Build failures and retained storage can incur costs.
- One seed, two updates and a reused evaluation panel establish the workflow. They do not establish reliable improvement, generalization or a ranking of Modal against Tinker. The routes use different base models and trainable parameters.

See the [route comparison](workshop/choose-your-route.md) for the alternatives and the [qualification reference](workshop/evidence-reference.md) for source-bound measurements.

After client installation, the optional practice plan runs without network access. The separate [asset exercise](TASK_ADAPTATION.md#run-the-local-checks) installs a locked CPU environment and uses local sockets. Neither is a requirement for the cloud route.

## Itinerary

Follow the Modal route in this order. Run one operation, inspect its outcome and continue at the page's completion checkpoint. `submitted` means the provider accepted work, not that it finished. The Tinker route has a [separate itinerary](workshop/tinker-calculator.md#itinerary); do not combine its plans or commands with this reader client.

| Workshop | What you do | What you inspect before continuing |
|---|---|---|
| <a name="client-and-source"></a>[1 · Prepare the local workspace](workshop/01-local-workspace.md) | Open a full checkout, install the client and create a local session | Clean commit identity, working client help and saved session directory |
| <a name="configure-a-reader-owned-allocation"></a>[3 · Configure Modal, Hugging Face and W&B](workshop/03-provider-accounts.md) | Select your accounts, project and Secret | Effective Modal workspace/environment, model access and exact project names |
| <a name="5-fill-in-the-reader-json"></a>[4 · Complete the reader profile and review the allocation](workshop/04-profile-and-allocation.md) | Fill in your configuration and validate the preparation plan | Matching plan hashes, selected resources and reviewed bounds |
| <a name="create-storage-and-prepare-the-model-and-data"></a>[5 · Create storage and prepare model and data](workshop/05-prepare-assets.md) | Create fresh storage and submit CPU preparation | Completed preparation and the returned model/data manifest |
| <a name="bind-actual-inputs-preflight-then-launch"></a>[6 · Bind the asset manifest and pass preflight](workshop/06-bind-and-preflight.md) | Bind the actual files and verify them remotely | New plan identity, training admission and passing preflight receipt |
| [7 · Launch and monitor the six-stage workflow](workshop/07-launch-and-monitor.md) | Submit both algorithms and follow baseline, training and reload | Supervisor progress, actual stage outcomes and recorded work |
| <a name="find-your-outputs-and-interpret-the-result"></a>[8 · Collect evidence and verify independent reload](workshop/08-collect-and-verify.md) | Download evidence and inspect interactions, updates and outcomes | Complete evidence, a real tool chain, checkpoint identity and fresh-worker evaluation |
| <a name="stop-and-recover-within-ownership"></a>[9 · Recover your terminal, stop owned work and retain evidence](workshop/09-recover-and-retain.md) | Reconcile calls and retain results and model state | Last established state, finished compute and a storage review decision |

### Optional local rehearsal

<a name="try-a-plan-without-an-account"></a>[Workshop 2 · Make and inspect an offline practice plan](workshop/02-practice-plan.md) uses the local session from Workshop 1. It produces a validated fixture plan and predicted episode/update counts without contacting a provider. You can finish with that exercise or continue to Workshop 3. The [local calculator-to-asset extension](TASK_ADAPTATION.md#run-the-local-checks) is another optional way to explore the harness before model execution.

## Configuration and evidence references

<a name="read-the-effective-recipe"></a>[Effective training settings](workshop/training-settings.md) · [All 41 profile fields and example JSON](workshop/reader-profile.md) · <a name="what-the-reference-workflow-qualifies"></a>[Qualification, metrics and build limits](workshop/evidence-reference.md)

### Section shortcuts

- Recipe · <a name="model-episodes-and-updates"></a>[model, seeds and episodes](workshop/training-settings.md#model-episodes-and-updates) · <a name="how-a-collection-changes-the-weights"></a>[weight updates](workshop/training-settings.md#how-a-collection-changes-the-weights) · <a name="where-the-recipe-runs"></a>[worker and serving settings](workshop/training-settings.md#where-the-recipe-runs) · <a name="predict-the-work-without-a-model"></a>[workload exercise](workshop/02-practice-plan.md#3-predict-the-work-without-a-model)
- Accounts · <a name="1-select-a-modal-workspace-and-environment"></a>[Modal](workshop/03-provider-accounts.md#1-select-a-modal-workspace-and-environment) · <a name="2-obtain-hugging-face-access-to-the-pinned-model"></a>[Hugging Face](workshop/03-provider-accounts.md#2-obtain-hugging-face-access-to-the-pinned-model) · <a name="3-select-a-wb-project-and-create-a-wb-api-key"></a>[W&B](workshop/03-provider-accounts.md#3-select-a-wb-project-and-create-a-wb-api-key) · <a name="4-create-the-secret-in-the-exact-modal-environment"></a>[Secret](workshop/03-provider-accounts.md#4-create-the-secret-in-the-exact-modal-environment)
- Allocation · <a name="6-review-the-allocation-before-the-first-submission"></a>[budget](workshop/04-profile-and-allocation.md#2-check-what-you-can-fund) · <a name="make-the-real-preparation-plan-locally"></a>[preparation plan](workshop/04-profile-and-allocation.md#3-bind-those-choices-to-the-clean-source) · <a name="if-a-check-or-submission-fails"></a>[failure diagnosis](workshop/09-recover-and-retain.md#if-a-check-or-submission-fails) · <a name="resume-from-another-terminal"></a>[terminal recovery](workshop/09-recover-and-retain.md#restore-the-local-session)
- Evidence · <a name="prepared-inputs-and-worker-identities"></a>[prepared inputs and worker identities](workshop/evidence-reference.md#prepared-inputs-and-worker-identities) · <a name="reading-the-collected-metrics"></a>[collected metrics](workshop/evidence-reference.md#reading-the-collected-metrics) · <a name="historical-matching-build-limits-and-next-seams"></a>[historical matching and build limits](workshop/evidence-reference.md#historical-matching-build-limits-and-next-seams)
