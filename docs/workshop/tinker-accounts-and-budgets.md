# Tinker accounts and experiment budgets

**The intended learner setup is a standard funded Tinker account. An expiring promotional or academic grant is optional.** The lab should support a bounded experiment without requiring a grant-expiry date when the selected funding source has no applicable expiry. General standard-account support still needs an implementation change in the current runners.

Start with your own Tinker organization and project, confirm that its funding is usable, and choose an experiment budget. Tinker's [getting-started guide](https://tinker-docs.thinkingmachines.ai/tinker/quickstart/) directs users to configure billing. Its [account documentation](https://tinker-docs.thinkingmachines.ai/tinker/data-model/) says an organization needs a balance or enterprise agreement before training and sampling. A recorded payment method alone is not evidence of an available balance, configured automatic replenishment, or a particular spending allowance. Follow the funding arrangement shown for your account.

## Keep account funding, credits and retention separate

| Item | What it means for the lab |
|---|---|
| Standard account funding | The default learner scenario. Verify usable funding and select a finite experiment budget. No promotional-grant deadline is required when it does not apply. |
| Promotional or prepaid credits | Optional funding with its own balance, eligibility and expiry terms. Adding a card does not remove those terms. |
| Experiment authorization | A specific workload, gross spending ceiling and execution deadline. These remain finite even when account funding has no applicable expiry. |
| Checkpoint retention | A separate lifetime for saved weights and optimizer state. Checkpoints must survive the required evaluation and recovery window, and storage must fit the budget. |

“No applicable funding expiry” and “credit expiry unknown” are different facts. The provider's [service terms](https://thinkingmachines.ai/legal/terms/) allow prepaid credits to expire and specify a default lifetime unless different terms apply. Do not describe all Tinker balances as permanent. The public learner path should avoid depending on a particular grant while respecting the actual terms of any credits it uses.

## What the current code supports

The short workshop and the default learning-study policy use verified prices and eligible credit. The original qualification account also has a scoped campaign policy for an undocumented checkpoint-operation fee. Its $200 operating ceiling includes a single $20 contingency and up to $50 paid fallback. The diagnostic counts the entire outstanding fee pool against its $105 ceiling. These are local operating controls. A delayed charge can exceed the assumption. [Short-workshop accounting](../../companion/accounting.py) · [Learning-study accounting](../../companion/study_accounting.py)

For this campaign, record token rates and free storage separately. The provider documents a null estimated cost for checkpoint operations. Keep save, load and rotation counts with their journals. Keep the pool across attempts, recoveries and phase changes. An attributed posted fee moves that amount from uncertainty to a known liability. Final settlement needs operation-level billing, applied credit, session closure and closed storage obligations. An unchanged balance leaves the pool in place. [Billing field semantics](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/billingusageevent/) · [Storage rates and limits](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)

Use `python -m companion.study_accounting status` to inspect holds, final gross, applied credit, non-credit service and cash payments. Keep a purchase of prepaid credit separate from gross service usage. Record a fresh private billing observation with `python -m companion.study_accounting observe PLAN AUTH REVIEW`, including after dispatch ends. An earlier readback cannot undo a later exhausted reserve. The runner initiates no top-ups. The account review must establish how automatic payments work and protect at least $25 after existing liabilities.

| Current behavior | Consequence |
|---|---|
| Reservations depend on eligible credit and verified coverage | A credit card does not increase the runner's computed allowance. |
| The short workshop has a narrowly scoped same-day exception requiring `no_payment_method=true` | An account with a card cannot truthfully use that exception. Preserve historical reviews, but do not copy their no-card assertion into a new review. |
| The learning study requires a credit expiry and subtracts seven-day retention plus 30 minutes | That is a limitation of the current credit-only admission policy, not a universal deadline for Tinker accounts. |
| Default credit-only continuation requires earlier settled gross charges to be fully credit-covered | Ordinary billing requires a tested admission and settlement policy for paid charges. |
| The longer study requires the original qualification ledger and fixes its W&B destination | Public learners still need configurable account initialization and tracking destinations. |

The offline exercises remain available. The current hosted commands require the funding checks their implementations actually enforce. A fake future expiry, an inaccurate no-card assertion or a replacement empty ledger does not establish a supported standard-account run.

An account with a card can still use the existing credit-funded mode when its credit expiry, coverage and budget are verified. Check the terms of that account's funding rather than copying another experiment's grant dates or allowance. The [completed diagnostic](../TINKER_SEED101_RESULTS_2026-12-14.md) records the original account's execution and remaining obligations.

## Read a completed diagnostic reservation

The two seed-101 runs left $55.742304 in token reservations and one $20 checkpoint-fee reserve at diagnostic closeout. The four earlier holds remained separate. The local journals support a token-cost estimate. Releasing an attempt’s hold also requires attributable final gross, applied credit, checkpoint fees and closure of its storage liability. The report shows how this distinction affects the six-run forecast. [Diagnostic accounting](../TINKER_SEED101_RESULTS_2026-12-14.md)

A reservation is a conservative allowance for unresolved work. It is not a statement that the provider charged that amount. The closeout forecast counts the open diagnostic holds and fee reserve before adding the next study's estimated work and margin. Once attributable settlement replaces holds with final charges, recompute both study lengths. Each new segment must still fit its full reservation bound, available funding, checkpoint capacity and remaining time.

## Next implementation: standard accounts with bounded spending

The next accounting change should make ordinary funded accounts the normal learner path while retaining an explicit credits-only option. Use the existing runner and journal rather than introducing another training stack.

1. **Represent the funding choice explicitly.** Distinguish standard funding, credits only, and credits with an explicitly allowed paid fallback. Treat no applicable expiry as a documented state, separately from unknown credit expiry. These are requirements, not existing CLI flags.
2. **Keep one finite experiment budget.** Count gross posted charges, outstanding reservations, failed attempts, recovery, evaluation, storage and closeout. Promotional credits reduce the eventual paid charge without expanding the approved workload. Keep an explicit ceiling for any paid fallback.
3. **Record settlement accurately.** Preserve gross usage, actual credits applied and resulting paid charges as separate values. Do not release a hold because an estimate is lower or a card has been added. Unknown credit coverage cannot be treated as free work.
4. **Separate deadlines.** Keep an execution authorization deadline and bounded segments. Apply a funding-expiry constraint only where the selected funding requires it. Keep checkpoint TTL and storage obligations regardless of funding mode. Shorten TTL when appropriate for retention and cost, rather than making it the only way to use a standard account.
5. **Support the learner's own accounts.** Accept actual organization/project identifiers and W&B destinations. Initialize a ledger for a genuinely new account without importing the author's liabilities. Preserve the existing account's full history when changing its funding mode or project.
6. **Test the transition.** Cover standard funding without an invented expiry, unknown or expired credits, fallback enabled and disabled, paid-charge ceilings, mixed credit/cash settlement, delayed billing, retained checkpoints and preservation of historical liabilities.

The next execution proposal should use the selected account funding and a bounded diagnostic workload. A payment method is an account setup fact, not an open-ended training budget. The [current continuation](../PROJECT_CONTINUATION.md#resume-here) records the owner's latest account update, implementation status and execution authority.

Return to the [route chooser](choose-your-route.md), the [short Tinker workshop](tinker-calculator.md), or the [longer learning study](tinker-learning-study.md).
