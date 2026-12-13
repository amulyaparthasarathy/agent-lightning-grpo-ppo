# Hosted Tinker calculator qualification · December 13, 2026 UTC

Each calculator recipe completed 192 episodes and independently evaluated the saved actor on the original 64 questions. PPO-MC also restored its separately learned critic and reproduced its predictions on a retained causal row. The eight-episode feasibility check is separate from the 384 workshop episodes. [Run on Tinker](workshop/tinker-calculator.md) · [Paired case evidence and receipts](../evidence/tinker-calculator-20261213/qualification.json) · [PR #22](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/pull/22)

| Route and method | Baseline | Training episodes | Reload | Gained / regressed | Actor / critic steps |
|---|---:|---:|---:|---:|---:|
| Tinker PPO-MC feasibility | 2/2 | 4 | 1/2 | 0 / 1 | 1 / 1 |
| Tinker GRPO | 51/64 | 64 | 55/64 | 6 / 2 | 2 / 0 |
| Tinker PPO-MC | 51/64 | 64 | 53/64 | 5 / 3 | 2 / 2 |
| Modal GRPO | 27/64 | 64 | 25/64 | 0 / 2 | 2 / 0 |
| Modal PPO-MC | 27/64 | 64 | 30/64 | 5 / 2 | 2 / 2 |

Both providers ran the bounded AutoGen calculator, the same tool and the independent verifier. Modal trained dense Llama 3.2 3B Instruct and used a separate scalar critic. Tinker trained Qwen3.5-4B attention adapters and read critic values as two causal logits’ difference. The model, renderer, update sizes and critic parameterization changed across providers. The paired scores describe these particular policies and questions. A controlled backend study would require matching those choices. [Modal execution and evidence](READER_QUALIFICATION_2026-12-13.md) · [Effective settings](workshop/tinker-calculator.md#2-freeze-the-questions-and-the-two-recipes)

## Hosted evidence

The service reported Qwen/Qwen3.5-4B for both the base model and tokenizer, rank 8 and AdamW. The saved adapters contain 304 weight tensors per role across attention projections. Their PEFT configurations record rank 8, alpha 32 and dropout 0. The pinned local renderer revision is `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The API exposes no immutable served-weight revision. Each full-workshop training collection used eight fixed questions with four attempts each. Sampling probabilities and recomputed pre-update probabilities were recorded separately. The two Tinker baselines were collected separately and matched on every case. The 64 baseline and 64 reload episodes per method made zero optimizer calls.

| Method / collection | Correct training attempts | Mixed / constant groups | Fragments / action tokens | Role objective | Provider unclipped gradient L2 mean |
|---|---:|---:|---:|---|---|
| workshop GRPO 1 | 11/32 | 2 / 6 | 43 / 22694 | actor 1.49012e-08 | actor 0.0631509 |
| workshop GRPO 2 | 21/32 | 2 / 6 | 55 / 18620 | actor -2.79397e-09 | actor 0.0775849 |
| feasibility PPO-MC 1 | 2/4 | 1 / 0 | 6 / 1791 | critic 8.62876, actor 0.00501498 | critic 58.8861, actor 0.393365 |
| workshop PPO-MC 1 | 16/32 | 2 / 6 | 46 / 19351 | critic 14.5987, actor -0.0074904 | critic 100.719, actor 0.104949 |
| workshop PPO-MC 2 | 18/32 | 5 / 3 | 61 / 17236 | critic 8.60465, actor -0.0306833 | critic 49.1487, actor 0.34742 |

Constant GRPO groups entered the scheduled actor step with zero advantages. Each real episode contributed 1/32 of its full collection’s objective. The PPO-MC critic took its clipped squared-error step first. The actor then used the whitened return-minus-old-value advantages cached before that step. See the real tool observations, generated-token weights and consuming updates in the [episode walkthrough](workshop/tinker-calculator.md#7-read-the-paired-result-and-trace-one-episode).

The full PPO-MC critic’s cached values spanned -21.375 to 22.4375. On the first generated position of the retained probe row, the old value was 3.1875 and the value after the final critic update was 2.5. Values changed at 248/251 generated positions in that row. Its maximum absolute prediction difference on independent restore was 0. Both actors refreshed after collection 1 and the reload process opened the terminal sampler by checkpoint path. Restoring critic weights with optimizer state and checking a forward pass establishes prediction identity. In this run both role training states were restored with Adam moments after collection 1 and both roles completed collection 2. The API did not expose optimizer moment arrays for independent bitwise comparison.

## Interruption and recovery

During collection 2, attempt 1 on `aqua_rat__xDKNSZQpBGK5Zczh` returned two tool calls in one response. The original adapter stopped after the provider returned that response. At that point 101 episodes had terminated, both collection-1 optimizers had acknowledged, and no collection-2 optimizer had been submitted. The session and all accepted operation fingerprints were reconciled. The two native step-1 training states and the step-1 sampler matched their provider metadata.

The corrected adapter exposes the first call, matching the Modal server’s single-call setting. All 101 completed episodes replayed on CPU with matching messages, observations, prompts, sampling settings and rewards. A fresh reserved attempt restored both role optimizers, used the original step-1 sampler, and reused 9 recorded sampling responses from the partial collection, including the triggering response. The other sampled actions continued from that history. The 192 PPO-MC episode identities and four optimizer calls span both source-bound attempts. [Recovery procedure](workshop/tinker-calculator.md#8-recover-and-retain-evidence)

## Source and retention

Historical Modal execution used `26b91c36d491ac0ad3964d01e57b534113ad727b`. Main was verified at `62afaf7b7a029b973f935b765926cd8a9d18c531`. The original asset companion began at PR #22 head `7ef13551d27b66a75310a3dc35ae5476406ee919`. The source-bound calculator plans below were generated before allocation.

| Tinker batch | Execution source | Plan SHA-256 |
|---|---|---|
| workshop ppo-mc, original | `53cf511f0eba84b1f0c1bca65fd764077de2a1ec` | `2240180b57d8db9a8490ff7d0af98e58ecf1163d22bb6252c8e73c87493c77e2` |
| workshop grpo | `53cf511f0eba84b1f0c1bca65fd764077de2a1ec` | `870e6edc3cce9fe7644b5f86895a8821a164af27468c9f0495228f0dc57acf14` |
| feasibility ppo-mc | `53cf511f0eba84b1f0c1bca65fd764077de2a1ec` | `13e7ab3acffef9442fc508e0622471a1fbe1c95d4b487212920841069f1787ca` |
| workshop ppo-mc | `ede62364137ce79facb2dd8834bb82f6347d4d6e` | `3946de77d1473a36654679b1844ea3e49f26118454447489e3e08a5983f4c25b` |

Every adapter export was downloaded to the Workbench and independently hashed. Each export contains the PEFT configuration and Safetensors weights. Private journals retain exact requests, generation tokens, log probabilities, verifier outputs, training rows, stage and policy identities and provider receipts. The public evidence includes terminal adapter hashes, per-case score pairs, each collection’s training rewards and a complete masked-row example per method. The workshop also gives the commands to verify a new run. First-time human completion, physical worker identity and memory use were unmeasured.

## Campaign cost and closeout

The owner verified $250 available, $0 due and no payment card before dispatch. They authorized same-day credit-only use with an unknown grant expiry. The CLI and SDK authenticated with the Workbench login and the environment key unset. The service reported a zero storage rate. Four bounded allocations shared one ledger, including the interrupted PPO-MC producer and its recovery.

| Reservation | Gross USD held |
|---|---:|
| Eight-episode PPO-MC feasibility | 1.270779 |
| Full GRPO | 2.716978 |
| Original PPO-MC | 5.334236 |
| PPO-MC recovery and independent evaluation | 3.171646 |
| **Total held for delayed or outstanding usage** | **12.493639** |

At 2026-12-13 13:23 UTC, the account usage API returned zero event rows. Posted usage and applied credits were still unobservable. The $25 closeout allowance was a separate planning reserve. The ledger keeps the gross holds open until posting and credit application reconcile. Pricing the recorded operations at $0.10/M input tokens, $0.50/M generated tokens and $0.737/M training tokens gives **$0.859711** for tokens before credits using the full uncached input rate. This estimate counts each accepted sample once, including the retained PPO-MC turns, and includes the critic identity probes. Provider token accounting and caching can change the amount. [Catalog and pricing terms](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)

Five terminal training-state and sampler checkpoints totaling 316,187,303 bytes have verified free retention for seven days, until December 20 at 13:23 UTC. Other campaign checkpoints keep their six-hour TTL. All five final and diagnostic adapter exports have verified local hashes. Four private attempt archives, including the failed producer, preserve the journals, plans and available artifacts in the Workbench outside the Git checkout. No owned active session remained at the closing readback. The account remained on free storage. [Financial and retention readbacks](../evidence/tinker-calculator-20261213/closeout.json) · [Free storage limits](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)

## Local validation

The 20 focused tests passed at implementation `4686e9bc58d1d98e2e7fec153d6596958405f927`. The transport-identity and closure update at `ecb58a8dedf7022660024f152615cf039fc697de` passed the duplicate/ambiguous submission test. Python compilation and the branch whitespace check passed. All 218 relative file references in the nine inspected Markdown files resolved. The first CPU training-recovery test found a fixture that searched only the old attempt directory for new checkpoints. After correcting the fixture, both restored Adam step counters reached 2.

SDK 0.40.1 exposes training log probabilities and client-defined differentiable losses. Inspection of its public client factories found no native scalar value-head interface. The chosen value parameterization and its causal alignment are described in [Workshop Step 4](workshop/tinker-calculator.md#4-find-the-learning-signal).

The public release ZIP was downloaded without a training-provider credential. Both source Parquet hashes matched the Modal acquisition. Fresh selection reproduced the same ordered 256 training and 64 evaluation questions and labels, with combined content SHA-256 `ec318ab6fcd9166b219ee8791e99fd09f298c4d11a2a6a0ccef6bbb72155ddd5`. The observed Modal collection manifests supplied eight case IDs for each update. Only the order of two cases in the second collection differed between the Modal manifests.

| Check | What the result establishes |
|---|---|
| Real Qwen template, scripted model tokens, AutoGen and stdio MCP | Direct answer, tool error, successful tool use, two-iteration reflection and independent scoring run on CPU. The recorded Modal billet episode replays its tool observation and zero reward through the adapter. |
| Matched runtime and SDK CPU arithmetic | Sample-standard-deviation GRPO, generated-token PPO whitening, shifted labels, equal episode weights across fragments, asymmetric and dual clipping, clipped value loss and local derivatives. Constant groups retain their optimizer call. |
| Separate tiny causal model and pinned SDK custom-loss derivative | Opposite gradients reach the two critic labels on identical input histories. Critic-before-actor receipts use cached old values, while sampled and recomputed actor log probabilities stay distinct. |
| New interpreter and recovery fixtures | Eight PPO diagnostic episodes, one critic and one actor call on service doubles, independent critic prediction and paired evaluation. A GRPO fixture retained an already-scored evaluation case after an interruption. Another fixture restores both role optimizers at a sealed collection boundary. Those fixtures exercise failure paths locally. The hosted results above come from separate service calls. |
| Financial and transport checks | A duplicate or ambiguous optimizer submission cannot be resent by the guard. Outstanding gross reservations remain across attempts and source changes. Unsettled provider operations need a reconciliation record before another reservation. |

After the credit-window change, both focused accounting tests passed. After the parallel-call repair, the new harness regression and three reload/recovery tests passed. The live replay also compared 101 completed episodes before the recovery reservation.

The two published episode examples reproduced exactly 1/32 of their respective collection weights. The documentation check resolved 223 relative links across eight files and validated shell syntax in all 17 workshop command blocks.

Run the focused checks using the [CPU client environment](workshop/tinker-calculator.md#1-set-up-the-cpu-client).

```bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 "$PY" -m unittest -v \
  companion.test_calculator companion.test_calculator_reload companion.test_hosted
```
