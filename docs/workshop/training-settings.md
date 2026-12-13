# Effective training settings

**Modal route** · [Itinerary](../READER_TRAINING.md#itinerary) · [Choose Modal or Tinker](choose-your-route.md)

These tables describe the Llama/Agent Lightning/VERL recipe running on Modal. The [Tinker recipe](tinker-calculator.md#2-freeze-the-questions-and-the-two-recipes) shares the calculator panels and loss accounting while using Qwen attention LoRA, different fixed learning rates and a different critic parameterization. Use the effective settings for the route you are executing.

## From profile to evidence

```mermaid
flowchart TD
    A["Reader profile + committed source"] --> B["Preparation plan: destinations"]
    B --> C["CPU preparation returns asset manifest"]
    C --> D["Training plan binds the manifest"]
    D --> E["Stage request: plan, job, stage"]
    E --> F["Shared launcher + matched overrides"]
    F --> G["Resolved trainer configuration"]
    F --> H["Gateway, controller and harness"]
    G --> I["Runtime events, traces and receipts"]
    H --> I
```

Read the diagram from top to bottom. The reader JSON chooses the task, accounts, names, paths and bounds. The planner binds that profile to the source revision and generates a job for each algorithm. After preparation, the training plan also binds the model and data manifest. Each stage receives its own request from that plan. [Reader plan builder](../../experiment/reader_contract.py)

The [matched launcher](../../experiment/matched_launch.py) starts with the [shared main launch settings](../../experiment/launch.py), then applies the job and stage settings. For example, main starts at 20 training steps. The reader job supplies `steps = 2`, which replaces 20 in `trainer.total_training_steps`. The worker uses Hydra to compose the VERL and Agent Lightning defaults, the Calc-X example settings and those final overrides, in that order. It checks the result and writes `resolved_config.json`. The gateway and controller run as separate processes. The task harness sets model-call limits, and the [matched runtime](../../experiment/matched_runtime.py) implements the actual optimizer batch and loss weighting. [Pinned configuration builder](https://github.com/microsoft/agent-lightning/blob/cbc56e41e0eab643aa71d195e92e5bba652fa683/examples/calc_x/train_calc_agent.py#L103)

## Model, episodes and updates

| Setting and effective value | What it controls | Source or key | Editable in reader JSON? |
|---|---|---|---|
| Llama 3.2 3B Instruct, `meta-llama/Llama-3.2-3B-Instruct` at `0cb88a4f764b7a12671c53f0838cd831a0843b95` | Pins the starting weights, tokenizer and compatible tool-call format. | `model.id`, `revision`, `profile=llama3b`, `parser=llama3_json` | No |
| Calculator or synthetic asset status | Selects the questions, agent, tool and answer verifier. Both tasks run GRPO and PPO-MC. | `task`, `algorithms`, plan’s `task_identity` | Task template only |
| Run seed 9001, calculator selection seed 329 | 329 selects the calculator data. Training uses a derived question-order seed shared by the pair and per-algorithm streams for sampling and optimization. | `jobs[].run_seed`, `jobs[].seed_streams`, [seed derivation](../../experiment/matched_contract.py) | No |
| 8 questions × 4 attempts = 32 real episodes per collection | The four attempts on one question form its reward comparison group. One episode can produce multiple training rows when its model calls have different contexts. | `data.train_batch_size`, `actor_rollout_ref.rollout.n` | No |
| Two collections per algorithm | Two actor optimizer calls for GRPO and two for PPO-MC. PPO-MC also makes two critic calls. | `jobs[].steps`, `trainer.total_training_steps`, `critic.enable` | No |
| 64 baseline episodes and 64 reload episodes per algorithm, one answer per case | Scores the starting and terminal actors on the same panel, with zero optimizer calls in both evaluation stages. | `eval_main.parquet`, `rollout.val_kwargs.n=1`, `trainer.val_only` | No |
| Temperature 1.0 in training, 0.0 in evaluation | Samples alternatives during collection and requests greedy answers for the two evaluations. | Gateway `default_proxy.train.temperature` and `default_proxy.val.temperature` | No |

## How a collection changes the weights

In the keys below, `actor` abbreviates `actor_rollout_ref.actor`. The [actor and critic settings](../../experiment/ppo_contract.py) feed the [matched configuration](../../experiment/matched_launch.py). The worker installs the [matched loss and batch operations](../../experiment/matched_runtime.py) before training.

| Setting and effective value | What it controls | Source or key | Editable in reader JSON? |
|---|---|---|---|
| AdamW learning rates of `1e-6` for the actor and `1e-5` for the PPO-MC critic | Scales each role’s parameter update. GRPO has no trained critic. | `actor.optim.lr`, `critic.optim.lr` | No |
| GRPO uses four rewards per question. PPO-MC uses discount γ = 1, GAE λ = 1 and terminal bootstrap = 0 | GRPO centers and scales rewards within each group. PPO-MC uses the terminal reward as the return, subtracts the old value at each generated token and whitens those advantages over valid tokens in the collection. | `algorithm.adv_estimator`, `gamma`, `lam` and runtime `advantages` | No |
| Actor ratio clip 0.8–1.3, dual-clip factor 3.0 for negative advantages. Critic value clip ±0.5 | Limits the actor surrogate and clips the new value prediction relative to the old one inside the critic loss. Each role also clips its accumulated gradient norm at 1.0. | `actor.clip_ratio_low/high/c` (0.2/0.3/3.0), `critic.cliprange_value`, role `optim.clip_grad` | No |
| Reward KL off, actor KL penalty off, entropy coefficient 0 | Neither a base-policy divergence penalty nor an entropy bonus contributes to the objective. | `algorithm.use_kl_in_reward`, `actor.use_kl_loss`, `actor.entropy_coeff` | No |
| One row per GPU microbatch, one epoch, whole collection per optimizer call | A role accumulates gradients across all retained rows. Its nominal `ppo_mini_batch_size=8` is replaced at update time by the actual fragment-row count. Even a 33-row collection of 32 episodes yields one call per trained role. | Role `ppo_micro_batch_size_per_gpu`, `ppo_epochs` and runtime `patch_update` | No |
| Equal weight of 1/32 per episode | Divide each episode’s share among its generated tokens across **all** fragments. Observations have zero direct loss weight. PPO-MC’s config says `critic.loss_agg_mode=token-mean`, but the installed value loss uses the same matched episode weights as the actor. | `actor.policy_loss.loss_mode=per_rollout_mean` and runtime `rollout_weights`, `normalize`, `value_loss` | No |

Follow one collection. The trainer stores the old log probabilities, returns and advantages before either role updates. PPO-MC fits its critic first. The actor then uses the cached advantages, even though the critic has changed. GRPO goes directly to the actor update. After the actor step the trainer refreshes vLLM’s inference weights, so the next collection samples the updated policy. After the second refresh it saves the terminal checkpoint. A fresh worker reloads step 2 for evaluation. [Chapter 6 walks through the tensors, backward passes and update order](../learning/06-one-complete-training-update.md)

## Where the recipe runs

| Setting and effective value | What it controls | Source or key | Editable in reader JSON? |
|---|---|---|---|
| GPU stage requests one `H100!`, 16 CPUs and 192 GiB host RAM. CPU preparation/preflight uses 4 CPUs and 16 GiB. Supervisor uses 1 CPU and 2 GiB. | Each stage gets a single-use worker. The supervisor schedules at most one GPU stage at a time. | [Modal functions](../../reader_app.py), `resources`, `bounds.concurrency=1` | No |
| vLLM context of 4096 tokens, tensor parallel size 1, up to 32 sequences, GPU memory utilization 0.5, eager execution | Bounds the serving engine on that GPU. The memory fraction is a vLLM setting, distinct from the worker’s host RAM. | `actor_rollout_ref.rollout` keys `max_model_len`, `tensor_model_parallel_size`, `max_num_seqs`, `gpu_memory_utilization`, `enforce_eager` | No |
| Data prompt/response limits 2048/1024 tokens. Trajectory prompt/response limits 2048/2048 | The data loader and the trace adapter have separate limits. The adapter constructs training rows from model calls. | `data.max_prompt_length/max_response_length`, `agentlightning.trace_aggregator.trajectory_max_prompt_length/trajectory_max_response_length` | No |
| Generation cap 1024 tokens per request, two tool iterations, parallel tool calls off | Bounds one model response and the harness’s tool loop within an episode. | `AGL_MAX_TOKENS`, `max_tool_iterations`, `parallel_tool_calls` in the [calculator](../../experiment/observed_calc_agent.py) and [asset](../../experiment/asset_agent.py) harnesses | No |
| Controller pool up to 8 local runners, synchronous collection, rollout timeout 300 s | Several episodes can progress inside one stage. The trainer waits for the collection before it updates. | Controller `local_runner.maximum_size`, `agentlightning.async_rollout.enabled`, `agentlightning.rollout_timeout_seconds` | No |
| Actor and PPO-MC critic offload parameters and optimizer state to CPU and enable gradient checkpointing | Uses host memory and recomputation to fit training on one GPU. | `actor_rollout_ref.actor.fsdp_config` and `critic.fsdp` offload flags, role model `enable_gradient_checkpointing` | No |
| Terminal native checkpoint at step 2 | The trainer saves at the last step even though `trainer.save_freq=20`. It retains actor state and, for PPO-MC, critic state. The separate reload stage evaluates with zero updates. | `trainer.default_local_dir`, `trainer.resume_from_path`, [checkpoint checks](../../experiment/matched_launch.py) | Output parent only |
| Fresh Modal Volume v2 mounted at `/data` | Persists inputs, stage outputs and checkpoints across workers. v2 supports concurrent access to distinct files. Each stage owns a separate output directory. Workers reload committed data on entry and commit their receipts and outputs. | [Reader setup](../../scripts/reader_training.py), [worker and supervisor](../../experiment/matched_remote.py), [Modal Volumes](https://modal.com/docs/guide/volumes#volumes-v2) | Volume name and paths only |

## Find the evidence for a setting

Start in the collected algorithm/stage directory. For each fixed trainer key above, find the value in `resolved_config.json`. Use these companion records to read what the other components received and what actually happened.

| Question | Consumer and evidence |
|---|---|
| Which model, data, parser and seed streams were selected? | CPU preparation inventories the model/tokenizer files and selected case IDs in `prepare/assets.json`. The plan records `profile.model`, `task_identity` and `jobs[].seed_streams`. The stage request binds the job and assets to the worker. |
| What reached the trainer and serving engine? | Compare `run_plan.json` launcher overrides with the composed trainer file, including learning rates, clipping, KL, entropy, rollout counts, microbatch size, offload and serving memory. The gateway and controller have separate logs under `logs/`. Harness requests and observations are recorded under `traces/`. |
| How were tokens masked and episodes weighted? | The matched runtime conserves generated tokens across fragments. Use the collection and advantage events in `audit/events-*.jsonl` for admitted rows, generated-token counts and real rollout counts. The [mask example](../learning/03-trajectories-tokens-and-fragments.md) shows how observations enter context. |
| Did the roles actually step, refresh and save? | Join `optimizer_step`, `weight_refresh` and `native_checkpoint_saved` events with `metrics.jsonl` and `completion.json`. The checkpoint inventory identifies the saved role files. The separate evaluation completion identifies the worker and digest used at reload. |
| Which resources were requested and used? | The bound profile and worker declaration specify CPU, GPU and host RAM. The submission receipt records observed Volume backend metadata. A request or a memory-fraction setting alone cannot establish measured peak usage. |

[Previous · Launch and monitor the six-stage workflow](07-launch-and-monitor.md) · [Workshop index](../READER_TRAINING.md) · [Next · Collect evidence and verify independent reload](08-collect-and-verify.md)
