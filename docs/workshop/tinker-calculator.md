# Run on Tinker · Train a calculator agent

**Tinker route** · [Choose Modal or Tinker](choose-your-route.md) · [Shared learning guide](../learning/README.md)

Can an agent decide when to call a calculator, learn from the answer it eventually gives, and still use its tools after you reload its weights? Measure the starting policy, train it twice, then give the same questions to a fresh sampling client. You can work through data preparation, the calculator and the training arithmetic on a CPU before connecting an account.

| Capability | Run on Modal | Run on Tinker |
|---|---|---|
| Who runs the agent? | A worker runs AutoGen, the MCP calculator and the verifier. | Your Linux client runs AutoGen, the same MCP calculator and verifier. Thinking Machines runs inference and differentiates the model. |
| What changes during training? | Dense Llama 3.2 3B Instruct parameters. PPO-MC has a separate scalar value head. | Rank-8 attention LoRA on Qwen3.5-4B. PPO-MC has a separate LoRA client and a scalar read from two logits. |
| What can you inspect? | Native role files, worker identities, W&B histories and paired case results. | Local JSONL with exact histories, tokens, sampled log probabilities, training rows, provider receipts and paired results. A fresh interpreter can identify a sampler by its checkpoint path. |
| What has run? | 192 episodes per algorithm, 384 combined. [Modal report](../READER_QUALIFICATION_2026-12-13.md) | 192 workshop episodes per algorithm, 384 combined. A separate eight-episode feasibility run exercised the critic before the full runs. [Tinker report](../TINKER_QUALIFICATION_2026-12-13.md) |

The same case panel and loss accounting let you study both methods. Differences in the base model, tokenizer, tool syntax, parameters, optimizer rates and serving engines prevent a controlled backend speed or accuracy comparison. Such a comparison would first need a common model, adapter, renderer and objective on both services. CMU's SkyRL Tinker-compatible API on Modal is another deployment. [Shared concepts](../learning/README.md) · [Run on Modal](../READER_TRAINING.md)

For inspection, use the [observability guide](../OBSERVABILITY.md) to move from a local episode to paired outcomes, experiment metrics and optional behavioral analysis. This short runner retains local journals and does not automatically upload to W&B or Docent. The existing learning-study synchronization and the optional synthetic Docent exercise have separate procedures; neither is a prerequisite for this workshop.

## Itinerary

Follow the steps below in one Linux client environment. The local exercises prepare you to inspect the hosted run; paid model execution starts in Step 6. If you are already following the Modal workshops, start this route at Step 1 so the client dependencies, plans and evidence paths agree.

| Step | What you do | Check before continuing |
|---|---|---|
| [1 · Set up the CPU client](#1-set-up-the-cpu-client) | Install the local agent, renderer and loss dependencies | The pinned client versions and renderer load; the isolated verifier can run |
| [2 · Freeze the questions and recipes](#2-freeze-the-questions-and-the-two-recipes) | Prepare calculator data and plans for both algorithms | Case identities, source, parameters and episode counts match your chosen allocation |
| [3 · Follow a tool call](#3-follow-a-tool-call-through-the-verifier) | Replay the agent and verifier locally with scripted model responses | Observations reach the next prompt and the verifier scores the final answer |
| [4 · Find the learning signal](#4-find-the-learning-signal) | Inspect masks, episode weights, GRPO advantages and the PPO-MC critic | Numerical checks pass and you can explain which targets train each role |
| [5 · Check access and budget](#5-check-the-credited-account-and-reserve-the-batch) | Verify your own Tinker account, credit coverage and storage | The cumulative ledger covers the batch and any outstanding work |
| [6 · Dispatch, refresh and save](#6-dispatch-refresh-and-save) | Run the diagnostic, then the two full workshops | Role updates, refreshed samplers and terminal states are acknowledged |
| [7 · Read the result and trace an episode](#7-read-the-paired-result-and-trace-one-episode) | Inspect local receipts, reward chains and independent actor evaluation | 192 episodes per full algorithm, zero evaluation updates and paired outcomes |
| [8 · Recover and retain evidence](#8-recover-and-retain-evidence) | Reconcile interruptions, verify exports and review expiry | Last accepted operation, retained state and remaining charges are known |

## Scope and limits

- **Local execution:** the agent, calculator, verifier and custom-loss calculations run on your CPU client. It must remain running and connected during hosted work. The verifier requires Linux isolation with Bubblewrap and `/usr/bin/python3.12`; installing an uv-managed interpreter alone does not create that system path. This is not a native Windows or macOS walkthrough.
- **Account funding:** the intended learner setup is a standard funded Tinker account, without an expiring promotional grant as a prerequisite. The current accounting guard still admits only credit-backed allocations, including the bounded same-day exception explained in Step 5. It caps cumulative exposure at $250 or the smaller verified balance; adding a payment card does not implement standard-account admission in this runner. The author's historical grant is not available to readers. Read [accounts and budgets](tinker-accounts-and-budgets.md) for the updated direction and remaining implementation work. [Accounting implementation](../../companion/accounting.py)
- **Model and critic:** this qualified recipe fixes Qwen3.5-4B and rank-8 attention LoRA. The pinned Tinker 0.40.1 interface exposes no native scalar value-head factory, so PPO-MC learns a separate causal logit-difference critic. Its updates and reload were demonstrated, but useful value calibration is unestablished. The provider does not expose an immutable served-weight revision or physical GPU-worker identity. [Qualification and SDK review](../TINKER_QUALIFICATION_2026-12-13.md)
- **Scheduling:** the current runner collects episodes sequentially, uses one fixed seed schedule and runs the two recipes separately. It is not a qualified parallel multi-seed launcher. A service's ability to accept concurrent requests does not establish correct experiment scheduling or cost accounting for a new campaign. [Collection loop](../../companion/workshop.py) · [Fixed recipe](../../companion/recipe.py)
- **Evidence and recovery:** JSONL journals and checkpoints provide the evidence for this route. The short qualification writes local journals. The [learning-study route](tinker-learning-study.md) provides an optional W&B synchronization command over local records. Independent actor evaluation uses a new local process and sampler client, without proving that the provider allocated a new physical worker. PPO-MC training recovery was demonstrated at a sealed collection boundary; arbitrary interrupted optimizer calls must still be reconciled before resubmission.
- **Storage and results:** the default checkpoint TTL is six hours. The seven-day retention recorded for the short-workshop qualification was a separate extension. Downloaded LoRA adapters omit optimizer moments, and successful export does not demonstrate serving them on another inference stack. One seed, two updates and the reused panel establish execution, not reliable learning or generalization. [Retention and recovery](#8-recover-and-retain-evidence)

For the guided 20-update or replicated calculator study, use the [learning-study workshop](tinker-learning-study.md). This page retains the qualified two-update recipe and its original funding and retention procedures.

## 1. Set up the CPU client

Use a Linux/WSL2 shell with Git, uv, Python 3.12, `/usr/bin/python3.12`, and Bubblewrap (`bwrap`). The original Calc-X scorer parses numerical expressions with SymPy. The adapter runs it in an isolated subprocess with read-only dependencies. Your computer needs network access for setup and a few GB for dependencies and exports. You can use this path without Modal credentials, W&B or a gated Llama download. Step 5 checks the account and budget. The runner checks the selected model's availability in Step 6 before creating the training clients.

Check the two system prerequisites in the existing Workbench before installation. Expect a path for `bwrap` and a Python 3.12 version. If either is missing, configure it in that Linux environment before continuing. The harness check in Step 3 also tests whether that environment permits the required isolation.

```bash
command -v bwrap
/usr/bin/python3.12 --version
```

```bash
git clone https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo.git
cd agent-lightning-grpo-ppo
# In an existing checkout, start here.
umask 077
export W="$PWD/.local/tinker-calculator"
mkdir -p "$W"
uv sync --locked --inexact --group reader-harness --group tinker --python 3.12
export PY="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}/bin/python"
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  'torch==2.9.1+cpu' 'sympy==1.14.0'
"$PY" -m companion.hosted prepare-renderer
"$PY" -c 'import torch,tinker; print(torch.__version__,tinker.__version__)'
```

Expect `2.9.1+cpu 0.40.1` and renderer revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The download contains tokenizer and chat-template files. Local PyTorch differentiates functions of log probabilities. The large model weights stay hosted. If rendering fails offline, rerun the renderer preparation with network access and check the revision. [Pinned renderer](../../companion/hosted.py)

## 2. Freeze the questions and the two recipes

Only the question reaches the agent. Case IDs, split membership and reference answers remain with the controller. Fetch the original public archive, check the two released Parquet hashes, and apply the Modal selection with seed 329.

```bash
uvx --from gdown==5.2.0 gdown 1FQMyKLLd6hP9dw9rfZn1EZOWNvKaDsqw -O "$W/calc-x.zip"
"$PY" -m companion.prepare_calculator "$W/calc-x.zip" "$W/inputs"
export DATA="$W/inputs/data"
for alg in grpo ppo-mc; do
  "$PY" -m companion.workshop plan --algorithm "$alg" --data "$DATA" --plans "$W/$alg.json"
done
"$PY" -m companion.workshop plan --diagnostic --algorithm ppo-mc --data "$DATA" --plans "$W/feasibility.json"
"$PY" -m json.tool "$W/grpo.json"
```

The report includes the Git commit and plan digest for each measured batch. The commands above bind the commit you actually checked out. To reproduce the measured plan digest, use a clean checkout at the reported execution commit and the same pinned client versions. Later documentation commits also change the plan digest.

Expect 256 training and 64 fixed evaluation cases, plus separate smoke files. Each full plan selects the same two groups of eight **questions**, with four attempts per question. The declared workload is 64 baseline + 64 training + 64 checkpoint evaluation. The feasibility plan instead schedules 2 + 4 + 2. An existing output path means a plan or input set already exists. Inspect it first. After source changes create a new plan file and keep the earlier attempt.

| Effective setting | Both Tinker algorithms |
|---|---|
| Starting model | Hosted `Qwen/Qwen3.5-4B`, text renderer with thinking disabled. Record the provider's model and tokenizer identity. An immutable served-weight revision is unavailable in this interface. |
| Data and seeds | Matched run seed 9001. The two observed Modal collections supply the training case IDs. Both routes use a single declared order within each collection. The Tinker loader fixes the recorded GRPO manifest order, including two cases returned in another order by Modal PPO. Per-call seeds derive from the algorithm’s sampling stream, stage, case, attempt and turn. Baseline and reload share evaluation seeds. |
| Sampling | Training temperature 1.0, evaluation 0.0, top-p 1, top-k disabled. At most 2,048 prompt tokens, 1,024 new tokens per call, two tool iterations and one final reflection. Maximum admitted model input plus response is 3,072 tokens. Modal serving allowed a 4,096-token context. |
| Optimizer | Separate AdamW state per role, constant learning rate 0.0001, betas 0.9/0.999, epsilon 1e-8, weight decay 0.01, global norm clip 1.0. Train rank-8 attention adapters only. The larger fixed learning rate gives low-rank parameters a larger nominal step than the dense Modal actor (1e-6) and critic (1e-5). This is a recipe choice without a tuning study. |
| Collection/update | One complete collection per optimizer call. GRPO has two actor calls. PPO-MC has two critic calls and two actor calls. Evaluations have zero updates. No KL penalty or entropy bonus. |
| Actor loss | Recompute old actor log probabilities before updates. Bound log-ratio to ±20, clip ratio to [0.8, 1.3], dual-clip negative advantages at factor 3. Each real episode gets 1/32 of the objective. |
| Critic loss | Terminal Monte Carlo returns with γ = λ = 1 and true-terminal bootstrap 0. Whiten advantages over generated tokens using sample variance + 1e-8. Clip changes in value to ±0.5 within the squared-error loss. |

The plan binds the code commit, client versions, content digest over ordered case records, verifier hash, token limits and model configuration. A changed prompt, label or stale plan stops execution. [Freeze implementation](../../companion/recipe.py) · [Modal effective settings](training-settings.md)

## 3. Follow a tool call through the verifier

Predict which messages the model receives after an invalid calculator expression. Run the replay with no service credential. This uses the actual agent, stdio calculator, renderer and scorer.

```bash
HF_HUB_OFFLINE=1 "$PY" -m unittest -v companion.test_calculator.Harness
```

One script answers directly and earns zero. Another calls the calculator with an unknown identifier, sees the error, calls it with `7+5`, sees `12`, and answers `### ANSWER: 12 ###`. A third script replays a collected Modal billet calculation, including the tool observation and its verified zero reward. Expect four passing tests, including the first-call rule for parallel tool envelopes. The third model call is a text reflection with tools disabled. If this fails, inspect the calculator's returned observation or the rendered tool list at that turn. A model request that reaches the token limit retains its actual stop reason. AutoGen decides termination. A failed episode without a terminal verification cannot enter training.

Qwen expresses calls with `<tool_call>` and named parameter tags. The adapter converts a single parsed call into AutoGen’s function-call object and passes the actual tool observation back through the chat template. No lookup slot is reserved. Tool requests and final answers are generated actions. Calculator outputs enter later model inputs. [Provider adapter](../../companion/calculator.py) · [Shared trajectory lesson](../learning/02-follow-one-calculator-task.md)

## 4. Find the learning signal

```bash
"$PY" -m unittest -v companion.test_calculator.Method
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 "$PY" -m unittest -v companion.test_calculator_reload
```

Expect the shared-fixture comparison and derivative checks to pass, followed by a separate interpreter reading a CPU critic checkpoint. Service operations in this exercise are doubles. If values agree but the actor loss differs, compare the advantage population and the denominator probability before changing an optimizer setting.

Suppose a turn starts with prompt tokens `[7,8]` and generates `[20,29]`. The training inputs are `[7,8,20]`, next-token labels `[8,20,29]`, and action mask `[0,1,1]`. Another turn in the same episode can have a rebuilt prompt with an observation. It gets its own row. If the episode generates one more token there, each of its three generated tokens weighs 1/(32 × 3). Splitting a row never earns another episode share.

Four rewards `[0,0,0,1]` have mean 0.25 and sample standard deviation 0.5. GRPO assigns approximately −0.5 to each failure and +1.5 to the success by dividing by 0.5 + 1e-6. Four identical rewards yield zeros. The group stays in the collection and the scheduled optimizer still steps. The sampled log probabilities remain in the trace. The recomputed pre-update actor probabilities supply the ratio denominator. [GRPO derivation](../learning/04-grpo-step-by-step.md)

For PPO-MC the independent critic scores two fixed vocabulary labels at each generated position. With causal prefix h, V(h) = log p(“1” | h) − log p(“0” | h). The softmax normalizer cancels, leaving an unbounded logit difference. The two target rows share exactly the same causal inputs. Appending the label to the context would evaluate a different function. Only earlier sampled actions and observations can condition a prediction. The input omits the current action at its prediction position, the expected answer and the reward. Initial values are the separate adapter model’s starting log odds, which can be outside [0,1].

For a successful episode with an old value of 0.4 the return is 1 and the raw advantage is 0.6. Cache this at every generated token, whiten across all generated tokens in the collection, then update the critic using half the larger of the new and clipped squared errors. The actor still receives the cached whitened advantages. A critic that fits poorly can complete both optimizer calls. [PPO-MC derivation](../learning/05-ppo-mc-step-by-step.md) · [Causal targets and custom losses](../../companion/objectives.py)

### From one fragment to a hosted update

| Operation | CPU client | Hosted model |
|---|---|---|
| Sample the policy | Render the history, run the calculator, append the observation and score the terminal answer. | Return the generated action tokens and their sampled log probabilities. |
| Cache the old policy | Shift each fragment by one token. Identify the first generated target and keep its per-episode weight. | Evaluate the original targets before changing the actor. For PPO-MC also evaluate both fixed critic labels at each causal position. |
| Build the loss | Use PyTorch to differentiate the clipped objective with respect to those returned log probabilities. Save the old values and advantages for the whole collection. | The SDK propagates the supplied derivatives into the role’s LoRA parameters. |
| Take a step | Wait for the role’s optimizer acknowledgment. Save the role states and bind the next collection to its actor snapshot. | Apply AdamW to that role’s parameters and moments. A sampler reads an actor snapshot for inference. |

For one negative advantage, predict which direction the actor gradient pushes the sampled action when the ratio is one. Increasing its log probability increases the minimized loss. In a constant-reward GRPO group the advantage is zero and the direct policy gradient from that group vanishes.

## 5. Check the credited account and reserve the batch

This step documents the unchanged credit-only accounting interface. The [standard-account direction](tinker-accounts-and-budgets.md) removes an expiring promotional grant as a learner prerequisite, but that admission mode still needs implementation. Account funding, the experiment's finite spending authorization and checkpoint retention are separate checks.

Authenticate locally using the SDK or the Workbench secret mechanism. Keep account records under the private workshop directory. These readbacks identify the organization and current storage. The SDK billing usage view reports gross estimated usage and can lag. For the current guard, check Billing → Balance for available eligible credit and due amounts and record a documented grant expiry when available. The completed qualification used an explicitly authorized credit-only day with no payment method and free storage. That is a historical account snapshot; the owner has since reported adding a card. The deadline in the ledger describes the dispatch window, not a promised grant expiry.

```bash
export TK="$(dirname "$PY")/tinker"
"$TK" auth login  # only when a credential is not already connected
"$TK" --format json auth whoami > "$W/identity.json"
"$TK" --format json billing checkpoint-storage > "$W/storage.json"
end=$(date -u -d '1 hour hence' +%Y-%m-%dT%H:00:00Z)
start=$(date -u -d '48 hours ago' +%Y-%m-%dT%H:00:00Z)
"$TK" --format json billing usage "$start" "$end" > "$W/usage.json"
"$PY" -m companion.accounting status
```

The empty assignment ledger prints zero reviews and an empty batch list. It lives under `~/.local/state/agent-lightning/tinker-calculator/` across checkouts and processes. Keep this directory on persistent storage. A new attempt keeps every earlier reservation. Billing access errors require a redacted account-side readback from someone with billing access. Public model prices alone cannot establish eligibility. [Catalog and pricing terms](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) · [Storage limits](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)

Create a review from verified account facts before each batch. The following template belongs to the current credit-only guard and intentionally leaves the account fields empty. Use the organization URN from the identity readback. Enter the eligible balance before subtracting the other obligations you list. Use upper-bound prices before credits. Include storage, checkpoint creation, export, transfer and any other applicable non-token charges in the batch allowance. Keep a separate reserve for final accounting and retention. Until standard-account admission is implemented, this interface still requires all work to fit inside eligible credit.

```bash
cat > "$W/review-template.json" <<'JSON'
{
  "account_reference": "", "evidence": "", "checked_at": "", "expiry": "",
  "eligible_usd": null, "other_obligations_usd": null, "closeout_usd": null,
  "prefill_per_m": null, "sample_per_m": null, "train_per_m": null,
  "batch_non_token_usd": null, "storage_plan": "",
  "storage_headroom_bytes": null, "storage_free_slots": null,
  "no_overage_required": false, "covered_operations_verified": false,
  "reconciled_attempts": {}
}
JSON
review=$(mktemp "$W/review-XXXXXX.json")
cp "$W/review-template.json" "$review"
"${EDITOR:-vi}" "$review"
"$PY" -m companion.accounting review "$review"
```

When a credit-only operator explicitly authorizes a single UTC day with unknown grant expiry, set `expiry` to JSON `null`, `operator_verified_credit_only_today` and `no_payment_method` to `true`, and `authorization_date_utc` to the verified UTC date. Keep `covered_operations_verified` false if grant-specific terms are unavailable. Record the balance and monitor accepted operations, applicable charges, delayed usage and storage. Stop submitting if the credits disappear, billing is restricted or costs are uncovered.

**The same-day exception requires an account with no payment method.** An account with an added card must not set `no_payment_method` to `true`. In particular, the owner's earlier qualification review cannot be copied as a current account review. Adding a card does not remove any expiry attached to existing promotional credits, and does not grant a new experiment budget. Follow the [funding update](tinker-accounts-and-budgets.md) for standard-account implementation status.

Use offset-aware ISO timestamps, `free` or `existing-paid` for the storage plan, and a reference to your private evidence. For each earlier unsettled attempt record its ID and your provider reconciliation in `reconciled_attempts`. Check outstanding work and competing account usage before submitting a replacement. Leave ambiguous charges reserved. Submitting a batch atomically reserves its maximum token exposure plus the stated non-token allowance. The current guard caps the assignment at the lower of $250 and the verified initial eligible balance net of existing obligations. This is an implementation ceiling, not a requirement to have or spend $250, and it does not grant access to the author's credits. Use your own funded allocation. A successful review records facts and submits no model work.

## 6. Dispatch, refresh and save

```text
64 baseline episodes on actor v0
             ↓
8 questions × 4 attempts on v0 → cache old probabilities and advantages
             ↓                  → PPO-MC critic step, then actor step
save training state and publish v1
             ↓
8 questions × 4 attempts on v1 → second update, publish v2 and export
             ↓
new interpreter → load v2 by path → evaluate the same 64 cases
```

Start with the eight-episode PPO feasibility plan. It checks the risky learned-critic path cheaply. With credit headroom reserved and free storage verified, the following command starts **paid execution**. It prints an exclusive attempt directory before the first submission.

```bash
"$PY" -m companion.workshop run --diagnostic --algorithm ppo-mc \
  --data "$DATA" --plans "$W/feasibility.json"
```

Expect one critic receipt followed by one actor receipt, a sampler checkpoint, separate training states, two exported adapters, an independently reloaded critic prediction and paired two-case scores. Keep constant groups and lower scores in the evidence. Record the actual diagnostic result and reconcile its reservation before proceeding.

For each full plan, refresh the account review from Step 5, then run the corresponding command. Each command owns its producer, session closure, a separate reload interpreter and output directory. The local process and network connection must remain available.

```bash
"$PY" -m companion.workshop run --algorithm grpo --data "$DATA" --plans "$W/grpo.json"
# Update the account review using the GRPO receipts before starting PPO-MC.
"$PY" -m companion.workshop run --algorithm ppo-mc --data "$DATA" --plans "$W/ppo-mc.json"
```

Expect 192 episodes in each final result. GRPO records two actor calls. PPO-MC records two actor and two critic calls. The actor refresh after the first collection binds the second collection to a new sampler path. Both evaluations have zero training updates. A timeout leaves an outstanding operation to reconcile in Step 8. [Producer, reload and receipts](../../companion/workshop.py)

## 7. Read the paired result and trace one episode

```bash
read -r -p 'Attempt directory printed by the launcher: ' ATTEMPT
"$PY" -m json.tool "$ATTEMPT/result.json"
"$PY" -m companion.inspect_episode "$ATTEMPT"
```

The inspector picks a training episode with a tool observation when one exists. Follow the observation to the extracted answer and binary reward, then inspect each fragment’s context count, generated-token weight, first old probability and advantage. PPO-MC also prints its cached first value. The inspector joins the real episode ID and sampled sequence IDs, verifies the token shift and total episode weight, and shows which role stepped, which sampler was refreshed and which policy was independently evaluated. The evaluation cases are a separate panel. Subtract regressions from gains to obtain the paired change in correct cases.

Practice explaining those observations in the [local behavior-analysis lab](../learning/labs/behavior-analysis.md). The optional [Docent lesson](../learning/labs/docent.md) currently prepares authored teaching traces, not your attempt journal. A future real-trace import must preserve the original question, chronology, raw response, extracted answer and policy identity; a shortened episode summary is insufficient.

<a id="follow-the-december-13-tinker-training-receipts"></a>

### Follow the Tinker training receipts

You can inspect the published episode on a CPU without signing into either provider. For readability the examples use the first tool-using training episode with a nonzero advantage and a short extracted answer when available. Predict which tokens enter the loss after the calculator replies. Then reconstruct the shifted training labels from the recorded prompt and actions.

```bash
"$PY" - <<'PYTHON'
import json
from pathlib import Path
d = Path('evidence/tinker-calculator-20261213')
for alg in ('grpo','ppo-mc'):
    trace = json.loads((d/f'workshop-{alg}-trace.json').read_text())
    mass = 0.0
    for f in trace['fragments']:
        labels = (f['prompt'] + f['actions'])[1:]
        start = f['first_action_target']
        assert labels[start:] == f['actions']
        assert len(f['actions']) == len(f['old_logp']) == len(f['advantages'])
        mass += len(f['actions']) * f['weight']
        print(alg, 'turn', f['turn'], 'masked', start, 'generated', len(f['actions']))
    print('episode weight', round(mass, 8))
    assert abs(mass - 1/32) < 1e-7
PYTHON
```

Expect each episode to contribute 0.03125. The action positions include any generated tool syntax and the assistant’s answer. The calculator reply conditions the next fragment and has zero direct loss weight. A failed assertion identifies a token shift, a fragment from another episode or a changed weight.

**GRPO**. In `training-1/aqua_rat__7Pyp9JMh43nVgiGX/2` the agent requested `1000000 * 1.25 * 0.65 * 1.45`. The tool returned `1178125.0`. The verifier scored the extracted answer `E` against reference `E` and assigned reward 1. The four attempts on this question received [0, 0, 1, 1].

| Fragment | Context labels masked | Action tokens | Weight per action | First sampled log p | First old actor log p | First old value | First advantage |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 491 | 308 | 6.5513627e-05 | -0.127112 | -0.127112 | — | 0.866024 |
| 2 | 567 | 169 | 6.5513627e-05 | -1.6325 | -1.6325 | — | 0.866024 |

The collection’s GRPO actor loss at the old policy was 1.49012e-08. At ratio one, centered group advantages sum to approximately zero. Their gradients multiply different token log-probability derivatives. The provider reported an unclipped gradient L2 mean of 0.0631509 for this step.

Collection 1 consumed these rows and published actor v1. The independent process loaded v2 and scored 55/64, from 51/64 with v0. It gained 6 cases and regressed on 2. [Training fragments](../../evidence/tinker-calculator-20261213/workshop-grpo-trace.json)

**PPO-MC**. In `training-1/ape210k__00444672/0` the agent requested `96/16`. The tool returned `6.0`. The verifier scored the extracted answer `6 cm` against reference `6` and assigned reward 0. The calculator found the numeric result, but the extracted text included a unit. All four attempts received rewards [0, 1, 1, 0].

| Fragment | Context labels masked | Action tokens | Weight per action | First sampled log p | First old actor log p | First old value | First advantage |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 388 | 437 | 7.0067265e-05 | -4.76256 | -4.76256 | 3.5625 | -0.499859 |
| 2 | 438 | 9 | 7.0067265e-05 | -0.217032 | -0.217032 | 3.625 | -0.511663 |

The first causal value was 3.5625, giving raw advantage 0 − (3.5625) = -3.5625. Whitening over the collection’s generated tokens gave -0.499859. The critic stepped first. The actor consumed the advantage computed with that old value.

Collection 1 consumed these rows and published actor v1. The independent process loaded v2 and scored 53/64, from 51/64 with v0. It gained 5 cases and regressed on 3. [Training fragments](../../evidence/tinker-calculator-20261213/workshop-ppo-mc-trace.json)

Try setting each fragment’s weight to the inverse of its own generated-token count times 1/32 in the CPU example. An episode with two fragments now weighs twice as much. [Paired case outcomes, training receipts and adapter hashes](../../evidence/tinker-calculator-20261213/qualification.json) · [Modal case walkthrough](../learning/02-follow-one-calculator-task.md)

## 8. Recover and retain evidence

```bash
"$PY" -m companion.accounting status
tail -n 5 "$ATTEMPT/events.jsonl"
"$TK" checkpoint --help
"$TK" --format json billing checkpoint-storage > "$W/storage-after.json"
```

Join the last submitted fingerprint to the accepted provider operation ID, session metadata, optimizer acknowledgment and checkpoint list. A local timeout can follow remote acceptance. Wait for the existing future or reconcile its provider state before replacing it. Keep the failed directory. If a producer completed and its reload never started, use the saved handoff and its existing reservation:

```bash
"$PY" -m companion.workshop reload --algorithm grpo --data "$DATA" \
  --plans "$W/grpo.json" --attempt "$ATTEMPT"
```

If evaluation itself was interrupted, first reconcile the earlier request and checkpoint in the account review. Use a fresh review and this replacement command. It creates a new directory, validates the sealed producer handoff, re-exports the saved adapters, retains scored evaluation cases and requests only the remaining cases. The earlier financial hold persists. A completed result is rejected.

```bash
"$PY" -m companion.workshop recover-reload --algorithm grpo --data "$DATA" \
  --plans "$W/grpo.json" --attempt "$ATTEMPT"
```

Use the matching algorithm and plan. Add `--diagnostic` for a feasibility handoff. A repeated phase ID is rejected. The handoff binds the source, plan, baseline, sampler checkpoint, role checkpoints and producer process. The PPO reload compares the restored critic on a retained causal row. Reloading with optimizer state and continuing optimization are distinct tests. A sampler snapshot supports inference. Recovery of optimizer moments requires the role's training-state checkpoint and the SDK's `create_training_client_from_state_with_optimizer` operation.

For a training interruption, the producer seals a journal prefix after each full collection once **all** trained roles have acknowledged their state saves. After the provider reconciliation and a fresh review, resume using that boundary:

```bash
"$PY" -m companion.workshop recover-training --algorithm ppo-mc --data "$DATA" \
  --plans "$W/ppo-mc.json" --attempt "$ATTEMPT"
```

The new attempt imports the completed baseline and collection evidence, checks each checkpoint against provider metadata and loads the role weights **and optimizer moments**. A new sampler snapshot precedes the next collection. A later optimizer submission in the old journal prevents replay from an earlier boundary. Keep that attempt and reconcile the newer state. In a CPU interruption fixture, the actor and critic moments both reached step 2 after restoration. The live PPO-MC recovery restored both native role states with optimizer moments, then completed the second critic and actor updates.

**Recovery after a source repair.** In the live PPO-MC run Qwen generated two complete tool envelopes in one response. The initial adapter raised an exception after the service had already returned the tokens. Modal sends `parallel_tool_calls=False`. Its pinned vLLM 0.22 server exposes the first parsed call to the agent. The corrected Tinker adapter applies the same rule while retaining every generated token and sampled log probability in the training row. A CPU regression exercises two distinct calculator calls and observes only the first result. [Pinned single-call behavior](https://docs.vllm.ai/en/v0.22.0/api/vllm/entrypoints/openai/utils/)

If a compatible harness repair is necessary, keep the failed directory, reconcile provider state and regenerate the plan at the repaired clean commit. Review the remaining allocation first. For a full PPO-MC run:

```bash
fixed="$W/ppo-mc-$(git rev-parse --short HEAD).json"
"$PY" -m companion.workshop plan --algorithm ppo-mc --data "$DATA" --plans "$fixed"
"$PY" -m companion.workshop recover-training --replay-repair --algorithm ppo-mc \
  --data "$DATA" --plans "$fixed" --attempt "$ATTEMPT"
```

The CPU client checks that the numerical recipe, panel, verifier, model configuration and client lock still match. It feeds every completed episode's accepted samples through the current renderer, agent, calculator and verifier, comparing the exact prompt, sampling settings, agent messages and terminal answer. A mismatch fails before a new financial reservation or service session. A successful recovery opens the sealed role states with their optimizer moments. It also opens the original collection sampler and consumes any retained partial-collection turns at the same prompt and seed. The first unseen turn requires a new provider request. The original and replacement journals and financial holds survive independently. [Replay checks](../../companion/replay.py)

Terminal adapters download into `actor-export/` and, for PPO-MC, `critic-export/`. The export event records each file's byte count and SHA-256. Keep the exports, plans and receipts together. The rank-8 export contains adapter tensors and a PEFT configuration. Keep the base model name and tokenizer revision from the plan alongside them. The downloaded adapters omit the optimizer moments. External weights preserve the adapter for later use, but loading and serving it on another inference stack remains a separate compatibility check. The hosted native states carry optimizer state for their TTL. Check the provider-reported expiry of every state and the remaining storage obligation. The recipe requests a six-hour TTL; the short-workshop qualification's seven-day terminal retention was separately arranged and does not apply to a new run. Back up exports before expiry and retain private evidence while charges settle.

```bash
"$PY" - "$ATTEMPT" <<'PY'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1])
exports = [json.loads(line) for line in (d/'events.jsonl').read_text().splitlines()
           if json.loads(line)['event'] == 'export']
assert len(exports) == (2 if json.loads((d/'plan.json').read_text())['algorithm'] == 'ppo-mc' else 1)
for role, event in zip(('actor','critic'), exports):
    for name, receipt in event['files'].items():
        path = d/f'{role}-export'/name
        assert path.stat().st_size == receipt['bytes']
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == receipt['sha256']
    print(role, 'export verified')
PY
```

After provider usage, storage, failed submissions and credit application have reconciled, record actual gross cost and credit coverage. A pending charge stays held. Use the private billing evidence as the final argument.

```bash
read -r -p 'Reconciled gross USD: ' gross
read -r -p 'Applied credit USD: ' credit
read -r -p 'Private reconciliation evidence reference: ' receipt
"$PY" -m companion.accounting settle "$(basename "$ATTEMPT")" "$gross" "$credit" "$receipt"
```

Results, optimizer receipts, credit application and first-time-reader usability answer different questions. Publish the redacted counts, methods and measured limits. Keep raw account identities and signed download URLs private.

**Workshop complete** when you can trace a scored episode to its update, identify the independently evaluated checkpoint, explain the paired changes and account for retained artifacts and outstanding charges. Return to the [shared results lesson](../learning/07-read-the-experiment-results.md) to interpret the measurements, or [compare the two training routes](choose-your-route.md) before choosing another experiment.
