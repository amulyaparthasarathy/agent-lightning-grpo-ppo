# Choose Modal or Tinker

Both routes teach the same sequence: let an agent attempt a task, verify the outcome, turn its actions into training data, update the policy, and evaluate a saved checkpoint independently. **Choose the execution provider and the learning algorithm separately.** GRPO and learned-critic PPO-MC are implemented on both providers.

Choose **[Modal](../READER_TRAINING.md)** if you want to operate and understand Agent Lightning, VERL, vLLM, GPU images, persistent Volumes and native checkpoints. Choose **[Tinker](tinker-calculator.md)** if you want to focus on the agent, training data and objectives while a hosted service performs model sampling and parameter updates. The intended Tinker setup is a standard funded account with an explicit experiment budget and no requirement for an expiring grant. Its short-workshop runner still enforces credit-only coverage; see [accounts and budgets](tinker-accounts-and-budgets.md) for the remaining implementation work. Neither route needs a local GPU. You can study the [shared chapters](../learning/README.md) and public evidence without a training-provider account.

## What stays the same?

The calculator workshops use the same selected question panel, calculator tool, bounded AutoGen/MCP interaction and independent answer verifier. The agent can answer directly, request a calculation, inspect an observation and continue within the declared limits. A successful tool call does not guarantee a correct final answer.

For **each algorithm**, the full workshop contains:

| Stage | Episodes | Learning operation |
|---|---:|---|
| Baseline | 64 | Evaluate the initial policy; no optimizer calls |
| Training | 64 | Two collections, each with eight questions and four attempts per question; two actor steps, plus two critic steps for PPO-MC |
| Independent checkpoint evaluation | 64 | Load the saved actor and evaluate the same 64 questions; no optimizer calls |
| **Total per algorithm** | **192** | **384 episodes for both algorithms** |

Both recipes preserve generated-action masks, equal total weight per real episode across its fragments, the declared clipping rules, and a policy refresh between collections. GRPO uses normalized differences within each four-attempt reward group. PPO-MC uses a separately learned value prediction, terminal Monte Carlo returns and advantages cached before the critic update. Uniform-reward GRPO groups stay in the scheduled update with zero advantages. These shared choices let you compare the learning mechanics. The small Tinker feasibility run is separate from the full workshop.

The [Modal effective settings](training-settings.md) and [Tinker effective settings](tinker-calculator.md#2-freeze-the-questions-and-the-two-recipes) state the exact recipes. Training question groups match, while Tinker fixes the recorded GRPO order where two cases arrived in another order in the Modal PPO collection. Identical seed numbers do not imply identical sampled text across the two stacks.

## What changes with the provider?

**Dense training** updates the model's full trainable weights. **LoRA**, or low-rank adaptation, learns small adapter matrices while the base weights stay frozen. This changes which parameters can learn and which files must be saved; both choices can use GRPO or PPO-MC.

| Decision | Modal workshop | Tinker workshop |
|---|---|---|
| Model and trainable parameters | Pinned Llama 3.2 3B Instruct; dense updates | Hosted Qwen3.5-4B; rank-8 attention LoRA adapters |
| Where the agent runs | AutoGen, calculator and verifier run on the remote worker | AutoGen, calculator and verifier run in your CPU client environment |
| Training and sampling | Agent Lightning connects the harness to VERL/FSDP and vLLM on one H100 stage at a time | The lab client constructs trajectories and differentiable custom losses; Tinker performs hosted model forward/backward, optimization and sampling |
| PPO-MC critic | Separate model with a scalar value head | Separate LoRA training client predicts value as the difference between the log probabilities of two fixed tokens; this is a different value parameterization |
| Preparing training rows | Agent Lightning's exact-prefix merging can combine compatible calls and split incompatible contexts | One training fragment per sampled model call; episode weights span all fragments |
| Accounts and funding | Modal GPU access, Hugging Face access to the gated Llama weights, a writable W&B project and your own budget | Tinker model access and your own bounded budget. Standard funding is the intended default; the current runner still requires verified eligible-credit coverage. No Modal, W&B or gated Llama credentials are required for the short workshop. |
| Local prerequisites | Git, uv, Python 3.12 and a Linux/WSL client or existing compatible container | Git, uv, Python 3.12, CPU PyTorch, Bubblewrap and `/usr/bin/python3.12` for the isolated verifier; use the documented Linux/WSL setup |
| What you operate | Resource profile, image/dependency stack, asset preparation, GPU stages, Volume and evidence collection | CPU process, data/renderer, hosted training clients, operation journal, checkpoints and evidence exports |
| Persistence | Native role checkpoints and run artifacts on a Modal Volume; collected evidence and W&B metrics | Hosted sampler/training-state checkpoints plus local journals and downloaded adapter exports |
| Cost accounting | GPU/CPU/memory time, builds, storage and applicable transfer | Hosted sampling/training operations and applicable checkpoint storage/export; record outstanding submissions and delayed billing |

Tinker here means **Thinking Machines' hosted service**. A Tinker-compatible API deployed on Modal, such as the separate CMU example discussed in [Chapter 1](../learning/01-agent-training-and-frameworks.md), is a different deployment. The Tinker route in this repository does not require you to deploy that stack.

## Follow one complete path

Read [Chapter 1](../learning/01-agent-training-and-frameworks.md) for the model/harness distinction. Then follow the numbered itinerary for your chosen route. The table maps the same milestones across providers. Each route provides its own variables, plans and credential checks. Switching providers requires that route's setup and a new plan.

| Milestone | Modal path | Tinker path |
|---|---|---|
| Prepare the client | [Unit 1](01-local-workspace.md) and [optional practice](02-practice-plan.md) | [Step 1: CPU client](tinker-calculator.md#1-set-up-the-cpu-client) |
| Understand inputs and learning | [Effective settings](training-settings.md), shared Chapters 2–6 | [Steps 2–4](tinker-calculator.md#2-freeze-the-questions-and-the-two-recipes): freeze data, inspect the tool loop and derive the loss |
| Establish access and budget | [Unit 2 · Accounts](03-provider-accounts.md), [Unit 3 · Run configuration and budget](04-profile-and-allocation.md), [Unit 4 · Preparation](05-prepare-assets.md) and [Unit 5 · Preflight](06-bind-and-preflight.md) | [Step 5: account and batch reservation](tinker-calculator.md#5-check-the-credited-account-and-reserve-the-batch) |
| Train and evaluate the checkpoint | [Unit 6 · Launch training and watch it](07-launch-and-monitor.md), then [Unit 7 · Read your results](08-collect-and-verify.md) | [Step 6: dispatch](tinker-calculator.md#6-dispatch-refresh-and-save), then [Step 7: paired results and episode evidence](tinker-calculator.md#7-read-the-paired-result-and-trace-one-episode) |
| Recover and retain | [Unit 8](09-recover-and-retain.md) | [Step 8](tinker-calculator.md#8-recover-and-retain-evidence) |

**Completion means inspecting evidence**, including case counts, tool observations and independent rewards, acknowledged optimizer steps, policy refreshes, checkpoint identity, paired outcomes and resource disposition. A passing setup check alone does not complete the workshop. After either route, [Chapter 7](../learning/07-read-the-experiment-results.md) explains how to interpret what changed.

Continue with [Analyze agent behavior](../learning/labs/behavior-analysis.md) to practice the same investigation locally: inspect authored traces, distinguish tool success from task success, and justify one follow-up. The lesson uses Python 3.12 and the standard library and works independently of either provider account.

Choose the analysis tool separately from the training provider. The [observability guide](../OBSERVABILITY.md) explains when to use local transcripts, paired outcome checks, W&B histories and optional Docent analysis. Both routes share the local lesson and synthetic Docent preparation. The [hosted results](docent-pilot-record.md) cover those fourteen synthetic fixtures. Authentic provider journals require separate adapters.

## Limitations to understand before running

### Comparable methods do not establish a provider ranking

Both routes share the concept chapters, but each has its own setup, accounts, budget, commands and evidence checks.

The models, tokenizers, renderers, dense versus LoRA parameter updates, learning rates, context limits and critic implementations differ. Modal serves a 4,096-token context. The Tinker recipe admits at most 2,048 prompt plus 1,024 generated tokens per call. The same textual task can therefore lead to different tokens and actions. Together these differences prevent a controlled comparison of provider costs or scores. The results do not establish that one method is better.

The two-update workshop qualifications establish operation on one fixed panel and seed schedule. They do not establish reliable policy improvement, critic calibration, statistical superiority or generalization to new tasks. The earlier three-seed Modal calculator study is a separate experiment. Its results do not supply missing Tinker seeds. See the [Modal report](../READER_QUALIFICATION_2026-12-13.md), [Tinker report](../TINKER_QUALIFICATION_2026-12-13.md) and [historical study](../PHASE2_CLOSEOUT_2026-11-15.md).

### Parallel seeds are a future extension

The current Modal reader contract enforces **one GPU lane**. Actual Volume v2 creation and serial cross-worker checkpoint reads passed, but simultaneous GPU writers remain untested. A v2 Volume alone does not make this workflow a qualified parallel experiment runner. This concerns the lab's tested workflow, not a general limit on the provider's storage service.

The Tinker recipe fixes its seed and question schedule, and its collector runs episodes sequentially. Independent training clients and provider concurrency capabilities do not establish that this lab's budgeting, evidence and recovery work correctly for concurrent seeds. Neither workshop offers a qualified parallel-seed switch. That extension needs explicit seed schedules, isolated run/checkpoint/output identities, safe shared accounting, provider capacity checks and an end-to-end concurrency test. Do not reuse one writable run directory across concurrent jobs. [Modal contract](../../experiment/reader_contract.py) · [Tinker recipe](../../companion/recipe.py) · [Tinker collector](../../companion/workshop.py)

### Reload, resumed training and export are different checks

**Modal:** the qualification saved native actor/critic state and evaluated the saved actor in a distinct worker. It did not test resuming training from those optimizer states. The evidence collector does not download the large native checkpoints; retaining a result JSON is not retaining model state. Image-cache resolution and a fresh FlashAttention compilation were observed, but a fully cold rebuild of every parent layer remains untested.

**Tinker:** independent actor reload and a critic prediction readback passed. The interrupted PPO-MC run also restored both role training states after collection 1 and completed collection 2 with verified replay of retained work. This establishes that specific recovery, not arbitrary recovery from an unknown optimizer outcome. Tinker did not expose optimizer-moment arrays for independent bitwise comparison or a distinct physical GPU-worker identity. Downloaded adapter hashes were verified; running those adapters in an independent local inference engine was not qualified. Adapter exports do not retain the hosted optimizer moments.

Sampler checkpoints support inference. Continuing training requires the correct training-state checkpoint and reconciliation of accepted operations. Follow the route's recovery procedure before resubmitting work.

### Model access, client compatibility and retention are part of the recipe

The Modal reader validates a fixed model/parser/worker combination. Its successful H100 execution does not qualify replacing the GPU, model or package versions. Tinker uses a pinned SDK and renderer with a provider-reported model ID; the API did not expose an immutable served-weight revision. Its token-based critic is a lab implementation, not evidence that the pinned API offers Modal's native scalar-head interface. Both recipes require new checks when those assumptions change.

The Tinker verifier requires working Bubblewrap namespaces and the documented system Python path. Native Windows/macOS execution and every CPU architecture were not qualified by the reported runs. Use the stated Linux/WSL setup and pass its scripted verifier checks before model dispatch. Neither route needs a local CUDA stack.

Set a retention period for your own run. The short Tinker recipe requests a **six-hour checkpoint TTL by default**; the operator separately extended selected qualification checkpoints to seven days. That extension is not a default for new readers. The longer learning study uses its own seven-day policy. Modal Volumes and downloaded files have their own storage and backup obligations. Verify exports before deleting the source, and use current account pricing and storage limits. The qualification's historical credits, budget and retention dates do not apply to your account.

### Funding and cost measurements have boundaries

**Learner direction:** use a standard funded account and a finite experiment budget. Promotional credits are optional and keep their actual eligibility and expiry terms. The lab should not require every learner to obtain an expiring grant. Account funding, the execution deadline and checkpoint lifetime are separate concepts. [Accounts and budgets](tinker-accounts-and-budgets.md)

**Current implementation:** the short Tinker runner still requires eligible-credit coverage, storage headroom and no uncovered overage. Its cumulative guard caps exposure at the lesser of USD 250 and verified starting eligible credits after other obligations. Adding a card does not enable standard billing in this guard. The next accounting change must support ordinary funding and any explicitly budgeted paid fallback while preserving gross reservations and historical liabilities. Read [Step 5](tinker-calculator.md#5-check-the-credited-account-and-reserve-the-batch) for the existing credit-only procedure. Its narrowly scoped no-card exception is not applicable to an account with a payment card. [Implemented accounting policy](../../companion/accounting.py)

The Modal report contains posted usage at a stated readback time. The Tinker report contains a recorded-token estimate and gross reservations while posted usage and applied credits were still unavailable. Those different measurements do not establish an end-to-end price comparison. Include preparation, failed attempts, recovery, evaluation and retention when budgeting your own run.

### Longer Tinker studies currently use the original account

The [learning-study route](tinker-learning-study.md) continues the original qualification account and its existing ledger, including earlier liabilities. It fixes W&B uploads to `amulyap-stanford-university/agentic-rl-lab`; a configurable public-learner account and W&B destination route is not implemented yet. Its offline planning, trajectory and historical-results exercises remain usable without those accounts. The short two-update workshop has a separate recipe and accounting procedure.

The current grant-backed study freezes a seven-day checkpoint lifetime and reserves another 30 minutes for closeout before credit expiry. Its dispatch gate therefore requires more than seven days and 30 minutes of remaining grant lifetime. This limitation still applies to the current code. The planned standard-account mode should apply funding expiry only where relevant, while retaining a finite execution deadline and an explicit checkpoint TTL. A shorter TTL is a separate retention choice, rather than the primary fix for standard-account onboarding.

The seed-101 diagnostic verified both hosted W&B histories against the local journals, including numerical values, table contents, finished state and zero added rows on repeat sync. The scored evidence and a plotting script are also available without a W&B account. [Diagnostic evidence](../TINKER_SEED101_RESULTS_2026-12-14.md)

### Calculator is the shared live-qualified task

Asset-status and recovery have separate historical Modal evidence and limitations. The earlier Tinker asset companion is a small diagnostic with a different interaction protocol, not a second complete Tinker task workshop. Start with calculator before using the [task adaptation guide](../TASK_ADAPTATION.md).

**Choose a study length after choosing a provider.** The short Tinker workshop runs two actor updates. The seed-101 diagnostic completed 20 per method on the same question schedule. The proposed balanced six-run designs have a separate frozen final panel and fresh per-run initialization; neither has run. Their next decision requires settling existing obligations and recalculating both cost and runtime forecasts. [Learning-study route](tinker-learning-study.md) · [Diagnostic results and study decision](../TINKER_SEED101_RESULTS_2026-12-14.md)

## Evidence and next reading

- [Modal workshop qualification](../READER_QUALIFICATION_2026-12-13.md) and [public measurements](../../evidence/reader-qualification-20261213.json).
- [Tinker workshop qualification](../TINKER_QUALIFICATION_2026-12-13.md) and [public case, update and export records](../../evidence/tinker-calculator-20261213/qualification.json).
- [Tinker 20-update diagnostic](../TINKER_SEED101_RESULTS_2026-12-14.md) and [local evidence exercises](tinker-learning-study.md#read-the-completed-seed-101-comparison-locally).
- [Shared learning guide](../learning/README.md) for the derivations and [source map](../learning/source-map.md) for implementation references.

Choose your next action: **[start Modal Unit 1](01-local-workspace.md)**, **[start Tinker Step 1](tinker-calculator.md#1-set-up-the-cpu-client)**, or **[study the mechanics locally](../learning/README.md)**.
