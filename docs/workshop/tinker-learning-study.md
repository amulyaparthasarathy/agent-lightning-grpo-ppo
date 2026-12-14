# Study what changes over training on Tinker

Choose this route to follow a policy through many updates, then compare each seed's starting and trained policies on the same questions. You can complete the planning, trajectory and historical results exercises locally. Run commands from the repository root with Python 3.12. The hosted steps require the [qualified CPU environment, renderer and verifier](tinker-calculator.md#1-set-up-the-cpu-client).

| Level | What you can observe | Evidence available today |
|---|---|---|
| Short qualification | A tool action, terminal reward, two updates, saved states and a fresh evaluation process | Hosted GRPO 51/64 → 55/64 and PPO-MC 51/64 → 53/64. Each used 64 baseline, 64 training and 64 reload episodes. Eight feasibility episodes belong to a separate run. [Report](../TINKER_QUALIFICATION_2026-12-13.md) |
| Guided learning run | Inspect updates 1, 10 and 20 on seed 101, then compare the same development cases at 0, 10 and 20 | Both hosted Tinker methods completed, including W&B verification. [Seed-101 results](../TINKER_SEED101_RESULTS_2026-12-14.md) |
| Replicated study | Fresh seeds 11, 22 and 33 per method, with one balanced 100- or 50-update target | The [Tinker decision](../TINKER_SEED101_RESULTS_2026-12-14.md) records feasibility. See [Chapter 7](../learning/07-read-the-experiment-results.md#preserve-every-baseline-and-paired-outcome) for the separate completed Modal 20-update comparison. |

**Current account scope.** Hosted learning-study execution continues the original qualification account and its existing accounting ledger, including earlier liabilities. Its plans fix the W&B destination to `amulyap-stanford-university/agentic-rl-lab`. There is no configurable public-learner account or W&B destination route for this study yet; changing the plan by hand fails validation, and creating an empty ledger does not establish a new allowance. The offline planning, trajectory and historical-results exercises remain usable without those accounts. The [short two-update workshop](tinker-calculator.md) has a separate recipe and accounting procedure.

**Funding requirements.** The intended learner default is a standard funded account without an expiring promotional grant as a prerequisite. The original account has an explicitly bounded operating policy for checkpoint fee uncertainty and paid fallback. New learner accounts still require separate implementation. [Accounts and budgets](tinker-accounts-and-budgets.md) records the current implementation gap and the next bounded change. A funded account still needs a finite campaign budget, an execution deadline and explicit checkpoint retention.

The learning study gives checkpoints a seven-day retention period. Plan each run so its starting sampler survives through the terminal comparison. The [diagnostic closeout](../TINKER_SEED101_RESULTS_2026-12-14.md) records the observed lifetimes and remaining accounting obligations for that execution.

The [observability guide](../OBSERVABILITY.md) connects this study's local trajectories and W&B histories to the shared manual behavior lesson and optional Docent preparation. Begin with the existing records. Docent's hosted pilot remains pending and its prepared synthetic corpus does not import the study journals, change the frozen plans or open the final panel.

## Read the completed seed-101 comparison locally

Predict whether the net score change will equal the number of newly correct cases. Run this from the repository root to check both methods on the same 64 cases.

```bash
python - <<'PYTHON'
import json
from pathlib import Path

arms = json.loads(Path("evidence/tinker-seed101-20261214/results.json").read_text())
for arm in arms:
    terminal = next(e for e in arm["development"] if e["actor_step"] == 20)
    pairs = terminal["paired"].values()
    gains = sum(after > before for before, after in pairs)
    regressions = sum(after < before for before, after in pairs)
    print(arm["algorithm"], terminal["correct"], gains, regressions, 64 - gains - regressions)
PYTHON
```

The four numbers are terminal correct answers, gains, regressions and unchanged cases.

```text
grpo 56 7 2 55
ppo-mc 52 4 3 57
```

Change the selected update from 20 to 10 to inspect the midpoint. A gain and a regression cancel in the net score. The per-case pairs preserve both events. Compare the curves with the generated-token critic errors and counts of mixed-reward groups in the [hosted diagnostic report](../TINKER_SEED101_RESULTS_2026-12-14.md). The run uses one seed, the original qualification ledger and the fixed W&B destination.

To inspect the first scored GRPO episode with a calculator request, read the recorded arguments, result, final answer and verifier reward.

```bash
python - <<'PYTHON'
import json
from pathlib import Path

path = Path("evidence/tinker-seed101-20261214/results.json")
grpo = next(arm for arm in json.loads(path.read_text()) if arm["algorithm"] == "grpo")
episode = grpo["tool_example"]
call = episode["requests"][0]
print(call["name"], json.loads(call["arguments"])["expression"])
print(episode["results"][0]["result"], episode["answer"], episode["reward"])
PYTHON
```

```text
calculate (5/6) / (5/12)
2.0 1 1
```

The calculator supplies an intermediate value. The verifier scores the completed answer. This excerpt reproduces the recorded tool interaction and verifier reward; it omits the original question, so it does not contain enough information to independently check why the final answer is 1. Use it to distinguish the tool observation from the final answer. The same evidence file includes trajectories from updates 1, 10 and 20 for both methods.

For complete, inspectable teaching examples, follow [Analyze agent behavior](../learning/labs/behavior-analysis.md). Its authored questions and traces let you predict rewards, cite evidence for different failure modes and propose a controlled follow-up. Those synthetic examples are separate from this diagnostic; they do not fill in its missing original questions or change its recorded outcomes.

## Freeze the learning run

Predict the workload for one diagnostic arm. Twenty updates at eight questions and four attempts per question give 640 training episodes. Development evaluation runs at 0, 10 and 20 on 64 cases, adding 192 episodes and zero optimizer calls.

```bash
umask 077
export S="$(mktemp -d)"
python3 -m companion.study plan --phase diagnostic --algorithm grpo --seed 101 --out "$S/grpo.json"
python3 -m companion.study plan --phase diagnostic --algorithm ppo-mc --seed 101 --out "$S/ppo.json"
python3 -m companion.study validate --plan "$S/grpo.json"
python3 -m companion.study status --plan "$S/grpo.json" --run-dir "$S/grpo-run"
```

Both summaries should report the same schedule hash. Their protocol hashes and W&B IDs differ. Status initially reports a null step and zero attempts. The saved plan includes the source commit, renderer revision, client versions, optimizer settings, inference limits, evaluation schedule and retention policy. A plan without a binding is usable for offline study. Hosted admission requires a separately frozen, bound condition.

Try the main seed pair. Predict how many times the training pool is presented, then inspect the saved plans.

```bash
for a in grpo ppo-mc; do
  python3 -m companion.study plan --phase main --algorithm "$a" --seed 11 --out "$S/main-$a.json"
done
python3 - "$S" <<'PY'
from pathlib import Path
import json, sys
p, q = [json.loads((Path(sys.argv[1])/f"main-{a}.json").read_text()) for a in ("grpo","ppo-mc")]
assert p["groups"] == q["groups"]
cases = [cid for group in p["groups"] for cid in group]
print(len(cases), len(set(cases)), len(cases)/256, p["evaluation_steps"])
PY
```

Expect `800 256 3.125 [0, 10, 20, 40, 60, 80, 100]`. Each full pass ranks all 256 case IDs by a seed- and pass-specific hash. A seed pair shares the ordering stream. Each algorithm gets separate streams for actor initialization (the qualified `actor_optimizer` stream), sampling and, for PPO-MC, critic initialization. Within one run each evaluation of a given case uses the same per-turn seeds. A constant-reward group stays in its assigned position. The schedule hash and boundary chain protect this sequence on resume. [Plan implementation](../../companion/study_plan.py)

## Read a trajectory and a critic prediction

Start with the real [qualified training fragments and token exercise](tinker-calculator.md#7-read-the-paired-result-and-trace-one-episode). In the recorded PPO-MC case the calculator returned 6, the extracted answer was “6 cm”, and the verifier assigned 0. Predict whether the old first-position value of 3.5625 overestimated that return.

```bash
python3 - <<'PY'
import json
from pathlib import Path
p = Path("evidence/tinker-calculator-20261213/workshop-ppo-mc-trace.json")
t = json.loads(p.read_text())
for row in t["fragments"]:
    print(len(row["actions"]), row["old_value"][0], round(row["advantages"][0], 4))
print("episode weight", sum(len(r["actions"])*r["weight"] for r in t["fragments"]))
PY
```

Expect 437 and nine generated tokens across the two fragments, and a total weight of 1/32. Tool observations enter the next prompt. Only generated positions contribute to the loss. For GRPO, four rewards on the same question determine sample-standard-deviation-normalized advantages. For PPO-MC, each generated position receives the terminal return, the old causal value is subtracted, and the valid-token advantages are whitened. The critic steps first, followed by one actor optimizer call for the complete collection. The next collection samples from refreshed actor weights. Substitute the GRPO trace and inspect its advantages without reading a critic value. [Objectives](../../companion/objectives.py)

A causal log-probability difference can exceed one or fall below zero. Compare pre-update critic mean squared error against predicting the mean return across generated positions in earlier collections. The first collection has no prior mean. Explained variance is undefined for constant target returns. The actor takes a single optimizer step per collection. At the loss evaluation the old and current actor generally agree, so ratios near one and little clipping are expected. Several PPO epochs would change the experiment.

To inspect **existing hosted** case outcomes locally, import the released measurements. This requires neither a W&B installation nor private journals.

```bash
python3 -m companion.study_tracking import --output "$S/imported"
python3 -m companion.study_tracking compare "$S/imported"/*.json > "$S/historical-comparison.json"
```

Expect three logical packages, including the separate feasibility run. For full GRPO the six gained cases and two regressions explain the net four. PPO-MC gained five and lost three. Missing historical fields stay missing. Supplying repeated `--attempt DIRECTORY` options enriches the import from original hash-matched journals. Keep the private package local. [Public paired outcomes](../../evidence/tinker-calculator-20261213/qualification.json)

## Prepare the final questions

The 64 development cases have been inspected repeatedly. The separate final panel uses the released Calc-X test file. The controller holds the reference answers, while the agent receives only the question and answer-format instruction. After completing the [public data preparation](tinker-calculator.md#2-freeze-the-questions-and-the-two-recipes), rebuild the frozen rows.

```bash
"$PY" -m companion.study_panel "$W/inputs" "$S/final.json"
```

Expect 256 cases and digest `a06d5695449aceed21c5c0f48eaa189dc7b1e65d8d46218957e8ac4a0bd15408`. Preparation verifies both released member hashes, reconstructs the historical 256 training and 64+8 evaluation questions and ranks candidates by a versioned hash. It excludes matching IDs, normalized text, numeric-substitution templates and character similarity of at least 0.90 against both prior and selected questions. Before reaching 256 it rejected 47 ID/text matches and one near duplicate. The repeated audit found zero flagged pairs. These checks address the lab's recorded panels. Semantic paraphrases and model pretraining exposure remain possible. Inspect the rejection reasons in the [panel commitment](../../companion/calculator-final-v1.json).

## Operate a separately authorized segment

**Hosted execution.** The [campaign operating record](../TINKER_CAMPAIGN_2026-12-13.md) preserves the original account's project binding, reviewed execution source and 14 frozen protocols. The [diagnostic results](../TINKER_SEED101_RESULTS_2026-12-14.md) record completion and the remaining settlement requirements. For a new campaign, first agree its envelope and exact protocols. When continuing an existing campaign, reuse its recorded authorization and phase-selection conditions; routine account readbacks and permitted recovery do not require repeating the spending decision. In the existing credit-bearing organization, the operator must verify the dedicated project's display name `agentic-rl-lab` and actual project ID. The JSON binding has `organization_id` (SDK organization URN), `account_id` (SDK user URN) and `project_id`. Use private files in the Workbench. Freeze at a clean source revision before approving the resulting hashes. Every later session passes the saved ID explicitly, including evaluation and recovery. The SDK reports the caller and the session's actual project. [Pinned client interface](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/serviceclient/)

```bash
# The earlier exercises used temporary storage. Keep paid state on the persistent Workbench.
export S="$W/learning-study"
mkdir -m 700 "$S"
"$PY" -m companion.study_panel "$W/inputs" "$S/final.json"
python3 -m companion.study_accounting templates > "$S/templates.json"
# BINDING points to the verified private project and account binding.
mkdir "$S/plans"
for phase in diagnostic main fallback; do
  seeds=(11 22 33)
  if [[ "$phase" == diagnostic ]]; then seeds=(101); fi
  for seed in "${seeds[@]}"; do
    for alg in grpo ppo-mc; do
      python3 -m companion.study plan --phase "$phase" --algorithm "$alg" --seed "$seed" \
        --binding "$BINDING" --out "$S/plans/$phase-$alg-$seed.json"
    done
  done
done
python3 -m companion.study validate --plan "$S/plans/diagnostic-grpo-101.json"
python3 - "$S/plans" <<'PYTHON'
import json, sys
from pathlib import Path
print(json.dumps([json.loads(p.read_text())["protocol_sha256"] for p in sorted(Path(sys.argv[1]).glob("*.json"))], indent=2))
PYTHON
```

The templates carry no spending authority and still describe the default credit-only guard. `AUTH` must refer to the separately approved protocol allowlist, owner evidence, spending cap, headroom and authorized interval. For **each new segment**, obtain a fresh `REVIEW` file with reconciled account facts, prices, non-token exposure, storage, consumers, the currently required credit expiry and earlier liabilities. The Workbench ledger belongs to the original account. A new directory or an empty ledger cannot start another allowance. The initial authorization lists both diagnostic hashes and the hashes of every balanced design the owner may later select. On the first main or fallback reservation, include the template's `phase_decision` in the review, with the owner's choice, budget/time evidence and score-independent selection. The ledger verifies completion of both diagnostic arms and locks one target across the six runs. The optional extension requires its own four predeclared hashes and decision after the completed main study. The review must cover the full retention period. [Accounting and settlement](../../companion/study_accounting.py)

**Current credit-expiry compatibility limit.** The existing guard reserves the full seven-day checkpoint lifetime plus 30 minutes for closeout before grant expiry. Each segment must finish before `credit_expiry - 7 days - 30 minutes`. A grant with seven days or less remaining cannot start a segment under this policy, even when training itself would fit. This is a constraint of the current grant-backed runner, not the intended standard-account requirement. The next funding change should support an authorized standard account without inventing a grant expiry or shortening checkpoint retention solely to fit a promotion. The current CLI has no funding-mode or TTL override.

Checkpoint TTL remains independent of account funding. Each run's baseline sampler must survive until its terminal comparison completes, and the campaign still needs a finite execution deadline. A shorter retention period, if operationally useful, remains a separately reviewed and frozen protocol choice.

These shell functions show exactly which operation a future owner would dispatch. Each invocation starts its own interpreter. Supply the fresh review path as the first argument.

```bash
export PLAN="$S/plans/diagnostic-grpo-101.json" RUN="$S/diagnostic-grpo-101"
segment() {
  local review_path="$1" action="$2"
  shift 2
  "$PY" -m companion.study "$action" --plan "$PLAN" --run-dir "$RUN" \
    --authorization "$AUTH" --review "$review_path" --data "$DATA" --final-file "$S/final.json" "$@"
}
segment "$INIT_REVIEW" train --until 0
segment "$BASELINE_REVIEW" evaluate --panel development --step 0
segment "$FIRST_BLOCK_REVIEW" train --until 10
segment "$MIDPOINT_REVIEW" evaluate --panel development --step 10
python3 -m companion.study status --plan "$PLAN" --run-dir "$RUN"
```

Expect a starting sampler and both required role states for PPO-MC (actor only for GRPO), followed by a separate evaluation process with zero updates. At 10, training is paused. Inspect the trajectory and accounting before continuing the same plan through 20. Repeat the guided sequence with the bound diagnostic PPO-MC plan and a separate run directory. For a 100-update run the absolute endpoints advance by at most ten. Perform development evaluations when due. Use status again after interruption. A completed step stays sealed. Returned samples from a partial collection can be replayed against the identical sampler and prompt. An unresolved submission, or optimizer intent beyond a sealed state, requires provider reconciliation. Keep that attempt's journal and gross hold. Use `python3 -m companion.study_accounting status` to inspect shared financial holds. With verified final billing, storage closure, session closure and applied credits, `python3 -m companion.study_accounting settle ATTEMPT EVIDENCE.json` records a settlement. The same workbench must retain the original ledger and attempt evidence. Every temporary and retained checkpoint has a seven-day TTL from creation. Finish each run's terminal comparison before its starting sampler expires.

An interrupted ledger closeout can be reconciled with provider evidence tied to the exact journal hash, including when moving from a completed diagnostic to the main study. This retains the financial hold until billing settles. An ambiguous optimizer outcome or unknown HTTP submission is a different case: the current runner stops and has no general automatic reconciliation/resume command. Investigate the provider result and prepare a reviewed recovery procedure before dispatching again.

```bash
segment "$SECOND_BLOCK_REVIEW" train --until 20
segment "$ENDPOINT_REVIEW" evaluate --panel development --step 20
for position in early middle late; do
  python3 -m companion.study_tracking trajectory --plan "$PLAN" --run-dir "$RUN" --position "$position"
done
python3 -m companion.study_tracking preview --plan "$PLAN" --run-dir "$RUN" --output "$S/diagnostic.json"
```

Compare one error category across the three snapshots. A valid request names `calculate` and supplies a string `expression`. Count valid requests per requested tool call, successful executions per executed call, truncations per model turn and solved tasks per terminal episode. A well-formed call and an executed tool can still lead to a wrong answer. For GRPO, report the mixed-reward fraction out of eight question groups. Constant groups give zero advantages. For PPO-MC, compare value errors on generated positions. A zero or undefined diagnostic is a result. The commands above describe prospective output from an authorized run. To inspect the same guided run from a fresh shell, restore the persistent path used in the workshop and read the existing plan.

```bash
W="$PWD/.local/tinker-calculator"
S="$W/learning-study"
PLAN="$S/plans/diagnostic-grpo-101.json"
RUN="$S/diagnostic-grpo-101"
python3 -m companion.study status --plan "$PLAN" --run-dir "$RUN"
```

For further hosted work, restore the CPU interpreter, input paths, approved authorization and a fresh review before using `segment` again.

## Collect and compare the terminal policies

The primary endpoint is the declared terminal checkpoint. A secondary development result uses the most successes among scheduled development checkpoints, breaking ties at the earliest step. Final scoring opens after training and all scheduled development evaluations for that run. The baseline and terminal policy use the same ordered final cases. Delay release of final outcomes until the entire campaign's tuning and budget decisions are frozen. The diagnostic uses development cases only.

```bash
# Use a separately authorized completed main run, with PLAN and RUN set to that condition.
segment "$FINAL_BASE_REVIEW" evaluate --panel final --step 0
segment "$FINAL_TRAINED_REVIEW" evaluate --panel final --step 100
python3 -m companion.study_tracking preview --plan "$PLAN" --run-dir "$RUN" --final --output "$S/main-final.json"
python3 -m companion.study_tracking compare --panel final "$S/main-final.json"
```

Expect the before/after score for each of 256 IDs, gains, regressions and mean change. Pass each completed seed's package to `compare`. Report every training seed, the mean paired change and the sample standard deviation **across seeds**. The paired case standard error within one policy pair describes variation **across questions** under a question-sampling interpretation. All seeds reuse those same questions. The six main runs supply three training replicates per algorithm. A run with no gain belongs in the report.

For approved W&B uploads, install the optional `wandb` client in a separate CPU environment and explicitly synchronize. Inspect the local preview first. The saved destination is `amulyap-stanford-university/agentic-rl-lab`. The plan fixes one run ID per condition. Attempt IDs retain the segment history. Progress summaries exclude final outcomes by default.

```bash
uv run --no-project --with wandb==0.24.2 python -m companion.study_tracking sync \
  --plan "$PLAN" --run-dir "$RUN" --upload
```

Add `--ledger PATH` to a preview or sync to read posted charges and applied credits from the shared ledger. Without posted evidence, leave these fields missing. W&B installation and data delivery are separate from model execution. The local journal owns model history. W&B's append step tracks deliveries, while `actor_step`, `critic_step`, `episodes_seen` and `sampled_tokens` describe training. Resume the same model through the training command and its saved role states. Repeat sync to read back remote history after an upload failure. An ambiguous pending row blocks further delivery until reconciled. If W&B definitively confirms non-delivery after the previous writer and queue close, `sync --confirmed-absence FILE --upload` accepts the exact saved destination, event key, intent nonce, row digest and provider evidence. A temporarily empty remote history cannot authorize a resend. To synchronize an imported qualification after separate approval, use `sync --imported-package "$S/imported/qualification-workshop-grpo.json" --upload` from the environment containing W&B and point to the retained path of your offline import package. Keep the one-writer state on the same persistent Workbench. [W&B resume behavior](https://docs.coreweave.com/products/wandb/runs/resuming.md) · [Tinker RL outputs](https://tinker-docs.thinkingmachines.ai/cookbook/rl/rl-logging/)

**The two hosted diagnostic runs passed readback.** After syncing each frozen ID, the operator compared its numerical history to the local journal package and fetched each table to compare its columns and cells. Both runs reached the server-side finished state. A repeat sync added zero rows, and the subsequent readback found the same unique journal keys and values. Follow these checks on future runs, including after a delayed acknowledgment. [W&B results and run links](../TINKER_SEED101_RESULTS_2026-12-14.md)

Use those histories to locate an update, then inspect the matching case records and actual messages before explaining a behavioral change. The [optional Docent lesson](../learning/labs/docent.md) teaches that investigation on authored fixtures with a separate human reference. It adds no automatic W&B-to-Docent transfer and does not remove the current account or destination restrictions.

<a id="proposed-campaign-and-decision-at-update-10"></a>

## Plan a balanced study and review its budget

The command below reproduces the original illustrative proposal. For the completed diagnostic's next decision, use the [measured forecast and settlement requirements](../TINKER_SEED101_RESULTS_2026-12-14.md#balanced-study-decision). Its closeout totals include open diagnostic holds; recompute both study lengths after supported settlement.

```bash
python3 -m companion.study_accounting proposal --prefill-per-m .10 --sample-per-m .50 \
  --train-per-m .737 --non-token-per-segment 0
```

| Condition | Training / development / final episodes | Projected gross | Gross at token limits |
|---|---:|---:|---:|
| Diagnostic, two runs × 20 updates | 1,280 / 384 / 0 | $7.71 | $55.74 |
| Primary proposal, six runs × 100 | 19,200 / 2,688 / 3,072 | $115.58 | $836.13 |
| Balanced alternative, six fresh runs × 50 | 9,600 / 1,920 / 3,072 | $58.34 | $422.61 |

The [generated proposal](tinker-campaign-proposal.json) lists the seeds, evaluation schedule, per-arm forecast and hard bounds. These illustrative prices are USD per million uncached input, output and training tokens. Zero non-token cost assumes reviewed free storage and no additional charges. The projection scales the qualification's observed sampling totals per episode and estimated training work per update. Neither forecast is a posted invoice. The hard bounds include the scheduled evaluations. Price the upcoming segment at full prompt, output, turn and training limits, and reserve non-token exposure separately. Delayed billing and deletion keep liabilities open. The published $12.493639 in older holds and $25 headroom still count. Posted usage, funding availability, actual project ID, storage capacity and campaign deadline need current readback. The current credit-only guard additionally requires eligible credit, applied-credit evidence and grant expiry; the planned standard-account path must account for authorized paid charges separately from optional promotional credits.

Propose up to **$200 additional gross** across the diagnostic, study, retries, storage and final scoring. The historical-rate projection for diagnostic plus main is $123.28. Neither the 100- nor 50-update design fits at worst case. At update 10 inspect operations, token lengths, checkpoint lifetime, billing lag and time remaining. After the 20-update diagnostic, decide **before main training** whether all three pairs plausibly fit at 100, choose the independently frozen 50-update design, or stop. Reconciled usage may release held exposure. A favorable forecast cannot admit a segment whose hard bound fails. Optional seeds 44 and 55 require budget and time after the three pairs, irrespective of scores. The example grants no execution authority. The original account’s subsequent mandate delegated a balanced study choice subject to completion, billing and time gates. Its [measured forecast](../TINKER_SEED101_RESULTS_2026-12-14.md) supersedes this illustrative estimate. Extension seeds are excluded. Parallel reader qualification remains [tracked separately](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/pull/30).

The diagnostic-first sequence, trajectory inspection, reproducible output package and optional group-size exercise draw on [CMU Agents Assignment 3 at the inspected revision](https://github.com/cmu-agents/assignment-3/tree/88d1b1fa2aea58938d6d251847ce5559c4ac6558). CMU self-hosts a Tinker-compatible SkyRL service on Modal. Its GRPO normalization, constant-group handling, weights, adapters and SDK differ here. Its `ppo` loss is a clipped actor surrogate. Our PPO-MC also trains a learned critic. To explore group size without changing the frozen condition, recompute the [four-attempt worked example](../learning/04-grpo-step-by-step.md) using two attempts and compare the fraction of constant groups.
