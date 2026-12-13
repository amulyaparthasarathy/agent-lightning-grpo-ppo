# Calculator qualification on hosted Tinker · December 13, 2026 UTC

**Live feasibility passed.** Tinker accepted eight PPO-MC episodes, a critic step followed by an actor step, and independent reload. The fixed two-case evaluation scored 2/2 before training and 1/2 after reload. The four training attempts received rewards 0, 1, 1 and 0. The critic’s predictions on its retained row matched exactly after restoration. Both role adapters exported and passed local byte-count and SHA-256 checks. The full GRPO workshop completed 192 episodes, including two actor updates and independent evaluation of the saved actor. The full PPO-MC allocation is running. [Diagnostic receipts](../evidence/tinker-calculator-20261213/qualification.json) · [Workshop](workshop/tinker-calculator.md) · [PR #22](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/pull/22)

| Evidence | Modal, completed December 13 | Hosted Tinker, this assignment |
|---|---|---|
| Base and parameterization | Llama 3.2 3B Instruct, dense actor and separate scalar critic | Qwen3.5-4B, rank-8 attention LoRA, independent critic logit difference |
| GRPO baseline / train / reload | 64 / 64 / 64, two acknowledged actor steps | 64 / 64 / 64, two acknowledged actor steps |
| PPO-MC baseline / train / reload | 64 / 64 / 64, two critic and two actor steps | Full qualification in progress |
| Paired scores | GRPO 27 → 25, PPO-MC 27 → 30, each out of 64 | GRPO 51 → 55, with six gains and two regressions. Full PPO-MC pending. |
| Checkpoints | Native role files and independent worker evaluation | Diagnostic saved two sampler versions, two training states and two adapters |
| Financial disposition | Prior allocation closed to dispatch | Owner verified $250 available and $0 due. The current UTC day is authorized on free storage. Diagnostic and GRPO reservations remain in the ledger. |

The Modal figures belong to execution source `26b91c36d491ac0ad3964d01e57b534113ad727b`. Main and the PR #31 merge were independently read at `62afaf7b7a029b973f935b765926cd8a9d18c531`. The initial PR #22 head was `7ef13551d27b66a75310a3dc35ae5476406ee919`. Its asset diagnostic and historical proposal remain available in Git. [Modal evidence](READER_QUALIFICATION_2026-12-13.md)

## Local validation

The 20 focused tests passed at implementation `4686e9bc58d1d98e2e7fec153d6596958405f927`. The transport-identity and closure update at `ecb58a8dedf7022660024f152615cf039fc697de` passed the duplicate/ambiguous submission test. Python compilation and the branch whitespace check passed. All 218 relative file references in the nine inspected Markdown files resolved. The first CPU training-recovery test found a fixture that searched only the old attempt directory for new checkpoints. After correcting the fixture, both restored Adam step counters reached 2.

SDK 0.40.1 exposes training log probabilities and client-defined differentiable losses. Inspection of its public client factories found no native scalar value-head interface. The chosen value parameterization and its causal alignment are described in [Workshop Step 4](workshop/tinker-calculator.md#4-find-the-learning-signal).

The public release ZIP was downloaded without a training-provider credential. Both source Parquet hashes matched the Modal acquisition. Fresh selection reproduced the same ordered 256 training and 64 evaluation questions and labels, with combined content SHA-256 `ec318ab6fcd9166b219ee8791e99fd09f298c4d11a2a6a0ccef6bbb72155ddd5`. The observed Modal collection manifests supplied eight case IDs for each update. Only the order of two cases in the second collection differed between the Modal manifests.

| Check | What the result establishes |
|---|---|
| Real Qwen template, scripted model tokens, AutoGen and stdio MCP | Direct answer, tool error, successful tool use, two-iteration reflection and independent scoring run on CPU. The recorded Modal billet episode replays its tool observation and zero reward through the adapter. |
| Matched runtime and SDK CPU arithmetic | Sample-standard-deviation GRPO, generated-token PPO whitening, shifted labels, equal episode weights across fragments, asymmetric and dual clipping, clipped value loss and local derivatives. Constant groups retain their optimizer call. |
| Separate tiny causal model and pinned SDK custom-loss derivative | Opposite gradients reach the two critic labels on identical input histories. Critic-before-actor receipts use cached old values, while sampled and recomputed actor log probabilities stay distinct. |
| New interpreter and recovery fixtures | Eight PPO diagnostic episodes, one critic and one actor call on service doubles, independent critic prediction and paired evaluation. A GRPO fixture retained an already-scored evaluation case after an interruption. Another fixture restores both role optimizers at a sealed collection boundary. These runs supply no hosted gradients or scores. |
| Financial and transport checks | A duplicate or ambiguous optimizer submission cannot be resent by the guard. Outstanding gross reservations remain across attempts and source changes. Unsettled provider operations need a reconciliation record before another reservation. |

Run the focused checks using the [CPU client environment](workshop/tinker-calculator.md#1-set-up-the-cpu-client).

```bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 "$PY" -m unittest -v \
  companion.test_calculator companion.test_calculator_reload companion.test_hosted
```

## First live batch and remaining decisions

The feasibility batch ran at source `53cf511f0eba84b1f0c1bca65fd764077de2a1ec`, plan `13e7ab3acffef9442fc508e0622471a1fbe1c95d4b487212920841069f1787ca`. The owner verified $250 of available credit and explicitly authorized same-day execution on free storage without a known grant expiry. After diagnostic closure the account showed six checkpoints, no active sessions and no priced billing events. The ledger retained the diagnostic reservation when it reserved the full GRPO run.

For Qwen3.5-4B the public catalog lists $0.10/M uncached input tokens, $0.50/M generated tokens and $0.737/M training tokens. Training-client forward-only passes use the training rate. At those prices the **token-only upper bounds** are $0.270779 for the eight-episode PPO diagnostic, $1.716978 for full GRPO and $4.334236 for full PPO-MC. The calculation charges full prompts, up to three model calls per episode, old forward plus custom forward/backward, paired critic targets and the final critic readback. Each batch adds verified non-token exposure and keeps a separate closeout reserve. These amounts are estimates. [Model catalog and terms](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) · [Storage limits and billing](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)

Source-bound plans were generated at `ecb58a8dedf7022660024f152615cf039fc697de` with the public inputs. The feasibility digest is `e5b651155d997365f590ea1f96ac919b0cc5d40f57109fa31ce9c1c714790464`. Full GRPO is `b897b62e707b59d595917e5bb90e9f95de973d9791042189b7dfcc854ecc8417` and full PPO-MC is `66923dece27dda441b2ebf306a083cf452af0d03bcc4727a61da75525492d1f3`. These hashes identify this exact code and CPU environment. Regenerate plans for a new checkout revision.

Verify at least seven available checkpoint slots and 7 GB of headroom for the PPO diagnostic (two sampler saves, two role states, two exports and one contingency slot). The full PPO reservation uses ten slots and 10 GB. The operator must confirm that size and retention exposure fit the existing plan. The provider reports checkpoint size after saving. The requested TTL is six hours. The reservation leaves expiry margin for outstanding work. No account-specific expiry has been established.

The full GRPO adapter was downloaded and verified. The 192-episode PPO-MC workshop and its paired interpretation remain in progress. The diagnostic supplies the first hosted evidence and does not fulfill a full workshop allocation.
