# Hosted Tinker seed-101 diagnostic

Both Qwen/Qwen3.5-4B attention-LoRA policies completed 20 actor updates from fresh initialization. Each update used eight frozen questions and four attempts per question. PPO-MC also updated a separate learned critic 20 times. Each independent development evaluation used the same 64 cases and performed zero optimizer updates. The diagnostic kept the final panel closed. The single seed supports a paired description of these runs. Replicated learning performance remains unknown. [Frozen plans and operating policy](TINKER_CAMPAIGN_2026-12-13.md)

## Development outcomes

| Algorithm | Actor update | Correct / 64 | Gained vs. baseline | Regressed | Unchanged |
|---|---:|---:|---:|---:|---:|
| GRPO | 0 | 51/64 | 0 | 0 | 64 |
| GRPO | 10 | 53/64 | 6 | 4 | 54 |
| GRPO | 20 | 56/64 | 7 | 2 | 55 |
| PPO-MC | 0 | 51/64 | 0 | 0 | 64 |
| PPO-MC | 10 | 52/64 | 4 | 3 | 57 |
| PPO-MC | 20 | 52/64 | 4 | 3 | 57 |

Between updates 10 and 20, GRPO had 3 gains and 0 regressions, while PPO-MC had 3 gains and 3 regressions. The unchanged PPO-MC total conceals case-level changes.

![Seed-101 development scores, mixed-reward GRPO groups, and PPO-MC critic error by actor update](../evidence/tinker-seed101-20261214/learning.png)

## Training signals

GRPO collected 433/640 correct training episodes. 38/160 question groups (23.75%) contained both reward values. The remaining groups had zero within-question reward variation. Updates 15 and 16 returned zero actor gradient norms. A recorded optimizer call therefore does not by itself establish a reward-driven parameter change.

PPO-MC collected 402/640 correct training episodes. The critic predicts a scalar using the difference between the log probabilities of the readout tokens “1” and “0”. The scale is unbounded. Mean squared prediction error on generated positions moved from 18.39 on the first collection to 0.2124 on the last. These are on-policy training collections with different sampled episodes. The corresponding terminal prior-mean benchmark was 0.2614.

| Range across 20 updates | GRPO | PPO-MC |
|---|---:|---:|
| Actor loss | -2.98e-08 to 1.304e-08 | -0.4085 to 0.01677 |
| Unclipped actor gradient L2 | 0 to 0.2836 | 0.08958 to 0.22 |
| Output tokens per turn | 231.8 to 720.7 | 195.8 to 800.5 |
| Policy ratio mean | 1 to 1 | 1 to 1 |
| Critic loss | — | 0.0922 to 7.585 |
| Unclipped critic gradient L2 | — | 1.364 to 42.27 |
| Critic MSE | — | 0.2025 to 18.39 |
| Explained variance | — | -71.65 to 0.1453 |

The PPO-MC critic beat the prior-mean benchmark on 3 of 19 comparable training collections. Its terminal explained variance was -0.0296. A smaller terminal error alone cannot establish consistent critic accuracy. Both actors made one on-policy update per collection. The recorded probability ratio was 1 on every scored training token, so no token crossed the clipping threshold.

The evidence file contains each update’s losses, pre-update value and advantage distributions, clipping measurements, per-role optimizer receipts and every paired case outcome. Both arms ran the frozen temperature, token limits, reward and verifier throughout. The Modal H100/Llama workshop uses a different base model, renderer, update parameterization and critic. It supplies a separate teaching example. [Scored evidence](../evidence/tinker-seed101-20261214/results.json) · [Modal and Tinker route comparison](workshop/choose-your-route.md)

## Scored episodes

The trajectory inspector selects the lexicographically first training episode at updates 1, 10 and 20. Selection is independent of reward. Each full episode contributes total weight 1/32, distributed across its generated tokens.

| Method | Update | Case | Tool calls / turns | Output tokens | Reward |
|---|---:|---|---:|---:|---:|
| GRPO | 1 | `ape210k__00402088` | 0/1 | 1024 | 0 |
| GRPO | 10 | `ape210k__00067949` | 0/1 | 201 | 0 |
| GRPO | 20 | `ape210k__00202840` | 1/2 | 661 | 1 |
| PPO-MC | 1 | `ape210k__00402088` | 0/1 | 1024 | 0 |
| PPO-MC | 10 | `ape210k__00067949` | 0/1 | 1024 | 0 |
| PPO-MC | 20 | `ape210k__00202840` | 0/1 | 623 | 0 |

For a worked tool call, the first GRPO training collection contains case `ape210k__00635219`. The agent asked the calculator for `(5/6) / (5/12)`, received `2.0`, and submitted `1` as its final answer. The independent verifier assigned reward 1. The calculator result was an intermediate value. The public excerpt omits the original question, so the recorded verifier reward cannot be independently checked from this excerpt alone. [Inspect a trajectory locally](workshop/tinker-learning-study.md)

## Attempts, checkpoints and tracking

| Method | Segment | Sessions | Completed training / development episodes | Acknowledged optimizer calls | Wall minutes | Next token bound USD | Committed incl. reserve USD |
|---|---|---:|---:|---:|---:|---:|---:|
| GRPO | Initialize | 1 | 0 / 0 | 0 | 0.58 | 0.000000 | 20.000000 |
| GRPO | Development 0 | 1 | 0 / 64 | 0 | 6.11 | 0.137626 | 20.137626 |
| GRPO | Train to 10 | 1 | 320 / 0 | 10 | 32.98 | 7.208633 | 27.346259 |
| GRPO | Development 10 | 1 | 0 / 64 | 0 | 5.84 | 0.137626 | 27.483885 |
| GRPO | Train to 20 | 1 | 320 / 0 | 10 | 34.06 | 7.208633 | 34.692518 |
| GRPO | Development 20 | 1 | 0 / 64 | 0 | 5.87 | 0.137626 | 34.830144 |
| PPO-MC | Initialize | 1 | 0 / 0 | 0 | 0.66 | 0.000000 | 34.830144 |
| PPO-MC | Development 0 | 1 | 0 / 64 | 0 | 6.67 | 0.137626 | 34.967770 |
| PPO-MC | Train to 10 | 1 | 320 / 0 | 20 | 40.14 | 20.249641 | 55.217411 |
| PPO-MC | Development 10 | 1 | 0 / 64 | 0 | 4.91 | 0.137626 | 55.355037 |
| PPO-MC | Train to 20 | 1 | 320 / 0 | 20 | 35.79 | 20.249641 | 75.604678 |
| PPO-MC | Development 20 | 1 | 0 / 64 | 0 | 4.48 | 0.137626 | 75.742304 |

GRPO used 6 serial segments over 89.6 elapsed minutes, with 0 failed attempts. The journals record 42 checkpoint saves and 36 permitted intermediate deletions. The local inputs, successor state and producer were verified before rotation. Seven-day retention covers baseline, midpoint and terminal role states and samplers.

PPO-MC used 6 serial segments over 95.1 elapsed minutes, with 0 failed attempts. The journals record 63 checkpoint saves and 54 permitted intermediate deletions. The local inputs, successor state and producer were verified before rotation. Seven-day retention covers baseline, midpoint and terminal role states and samplers.

| W&B run | Unique history rows | Numerical values compared | Tables compared | Hosted state | Rows added on repeat sync |
|---|---:|---:|---:|---|---:|
| [GRPO](https://wandb.ai/amulyap-stanford-university/agentic-rl-lab/runs/b3ae641fd09f0862e5731be4) | 36 | 1216 | 26 | finished | 0 |
| [PPO-MC](https://wandb.ai/amulyap-stanford-university/agentic-rl-lab/runs/b43596f423386a764b638eb0) | 36 | 1404 | 26 | finished | 0 |

The hosted links require W&B project access. The public evidence and plot are available without that access. The uploader reused each frozen logical ID. Readback matched journal values and every table’s columns and cells before and after the repeat sync. Reproduce the plot from the committed evidence with this command.

```bash
python scripts/plot_tinker_seed101.py evidence/tinker-seed101-20261214/results.json /tmp/seed101.png
```

## Source and recovery evidence

Execution used `64bbbac4eec336158c705dc3c1145e96b37f140f`. The ordered question schedule for both arms has SHA-256 `2329d2dbb73623c6fa7385b13a4d4264d170bdabdbe3d2a81e57e1a05fe467d2`. The bound GRPO protocol is `e2adb29d1608aa503df52ea3c36be7ff411decb7c283db702816df4ad0b0f157` and the bound PPO-MC protocol is `74934e1c4d1358b19a0ea20afd621d9b030b259fc519ae0055746c09e1d8ce1c`. The fourteen predeclared conditions and earlier hashes are recorded in the [source supersession report](TINKER_CAMPAIGN_2026-12-13.md).

The first initialization began at 2026-12-13 23:39:43 UTC and the last independent evaluation closed at 2026-12-14 02:44:52 UTC, 185.2 minutes later. Both hosted histories passed verification by 2026-12-14 02:49:18 UTC. All 1,280 scheduled training episodes and 384 development episodes finished. The actor optimizers acknowledged 40 updates and the PPO-MC critic acknowledged 20. The six evaluations acknowledged zero. No recovery attempt or final-panel sample ran.

The closeout inventory confirmed 6 GRPO and 9 PPO-MC checkpoints at steps 0, 10 and 20. All 90 obsolete intermediate checkpoints had confirmed deletion receipts. The five pre-existing checkpoints were preserved. The retained diagnostic checkpoints expire from 2026-12-20 23:40:10 UTC through 2026-12-21 02:39:36 UTC. The journals survive provider checkpoint expiry. The serial process boundaries exercised restoration from saved role states and samplers. Recovery after a failed or ambiguous optimizer request was not exercised.

## Gross exposure and billing at closeout

The journal-based token estimate was $6.77 ($1.80 GRPO and $4.97 PPO-MC). It prices every prompt token as uncached, the actual sampled outputs, and the estimated training work for the recorded actor and critic rows. The published rates per million tokens were $0.10 uncached prefill, $0.02 cached prefill, $0.50 generation and $0.737 training. [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)

The account grant ledger showed an aggregate debit of $6.711489094 between pre-admission and 2026-12-14 02:45:34 UTC. The latest usage bucket ended at 2026-12-13 22:00:00 UTC, before the first diagnostic session. The readback contained no project-attributed diagnostic usage rows. No attempt had all the evidence needed to allocate final gross and applied credits. Accounting therefore retained every reservation. Aggregate debits and token estimates describe overlapping usage and must not be added together. [Billing usage schema](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/billingusageevent/)

| Ledger measure | USD |
|---|---:|
| Diagnostic known-cost holds, 12 attempts | 55.742304 |
| Shared unresolved fee reserve | 20.000000 |
| Largest recorded diagnostic admission exposure, including reserve | 75.742304 of 105 |
| Additional gross allowance available at closeout | 124.257696 of 200 |
| Historical gross holds, separate from additional campaign | 12.493639 |
| All account reservation holds, excluding the fee reserve | 68.235943 |
| Sum of final gross / applied credit from settled diagnostic attempts (none) | 0.000000 / 0.000000 |
| Cash payments initiated | 0.000000 |

The free storage plan remained in effect and the operator preserved $25 of account headroom. Checkpoint operation costs remain unpriced in the usage schema. The single $20 contingency stays open through retention and delayed billing. The $200 operating ceiling and $50 cash limit are operator controls. [Free storage terms](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)

## Balanced-study decision

For each algorithm, the forecast uses the more expensive and slower observed segment of each type. A 256-case final evaluation costs four development evaluations in the forecast. Each candidate includes all six fresh initializations, every scheduled development panel and separate baseline and terminal final evaluations for all six runs. For planning only, the recovery allowance models one extra initialization, one ten-update block and one 256-case evaluation per algorithm. The time estimate includes the longest observed inter-segment review gap and per-run tracking verification.

| Method | Initialization USD / min | Ten training updates USD / min | Independent 64-case evaluation USD / min |
|---|---:|---:|---:|
| GRPO | 0.0000 / 0.58 | 0.9147 / 34.06 | 0.0152 / 6.11 |
| PPO-MC | 0.0000 / 0.66 | 2.5349 / 40.14 | 0.0154 / 6.67 |

The planning exposure is the existing $75.742304 commitment plus 1.30 times the remaining scheduled and recovery estimates. The historical holds and protected headroom continue to constrain account funding separately. Seven-day storage on the free tier adds zero known storage charge. The shared checkpoint contingency is included once.

These are forecasts under the **closeout reservation state**. The existing commitment includes $55.742304 of diagnostic holds, rather than the much smaller token estimate. The 100-update design exceeds the $200 ceiling in that state. Attributable settlement can replace holds with final charges and change the forecast, so recalculate both designs before selecting a length. The token estimate and aggregate grant debit alone do not authorize releasing holds.

| Six-run design | Estimated scheduled USD | Recovery USD | Gross exposure with 30% margin | Hours with 30% margin | Future scheduled holds if none settle |
|---|---:|---:|---:|---:|---:|
| 100 updates per run | 104.87 | 3.58 | 216.71 | 68.73 | 836.134548 |
| 50 updates per run | 52.94 | 3.58 | 149.21 | 41.41 | 422.608926 |

Both wall-time forecasts fit the calendar interval before January 14. The free plan has 100 checkpoint slots. Starting with 20 in the closeout inventory, the 100-update design retains 105 additional milestone checkpoints if none expire during execution. Its schedule would need to accommodate expiry. The 50-update design retains 75 additional checkpoints and peaks at up to 98 slots during rotation under the same assumption. Per-segment capacity checks still apply.

**Resolve settlement throughput before selecting a design.** No diagnostic hold had final session-attributed gross, applied-credit, checkpoint-fee and storage-closure evidence at closeout. The current release cadence therefore cannot support a conservative six-run completion forecast. The following calculation shows where admission would stop if holds remained outstanding. Recovery is excluded from this calculation.

| Design | First blocked scheduled segment | Already committed | Full next bound | Resulting gross exposure |
|---|---|---:|---:|---:|
| 100 | tinker-main-ppo-mc-s11, train through 30 | 190.805182 | 20.249641 | 211.054823 |
| 50 | tinker-fallback-ppo-mc-s11, train through 50 | 195.123673 | 20.249641 | 215.373314 |

Use a closed diagnostic attempt to obtain final gross, applied credit, final checkpoint fee and closure of storage liability. Record its settlement against the original hold, then measure how often similar releases can occur before a required checkpoint expires. Recalculate both forecasts with the original ledger before recording any phase choice. Without settlement, the fallback would need at least $298.351230 in net hold reductions over its six scheduled runs, even before recovery. The same seeds and target must apply to all six runs. Neither balanced design was selected or launched.
