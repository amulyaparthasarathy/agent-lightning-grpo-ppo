# Seed-101 diagnostic execution record

**Stopped before the first reservation, December 13, 2026 UTC.** The dedicated Tinker project exists, the 14 protocols are frozen, and only the seed-101 pair has execution authority. Tinker supplied the grant balance, expiry, aggregate credit draw and free-storage usage. The available billing records leave the fee for checkpoint operations unresolved. The first GRPO segment saves an actor state and sampler and therefore needs that fee bound before it can start.

## Project and campaign

The authenticated organization matched the original qualification ledger. The principal held the org-admin role and could read the organization audit log. The admin project inventory contained only Default. The provider advertised POST on the projects collection. A single create request added `agentic-rl-lab`. A subsequent project lookup, direct Project Manager grant and project-created audit event confirmed ownership and permissions for training, sampling, checkpoint access and rotation. The project has no org-wide or team sharing. The Workbench retains the private binding and provider receipts. [Provider role definitions](https://tinker-docs.thinkingmachines.ai/tinker/data-model/)

The clean execution worktree is pinned to `c23aad5a7e18ad519c5f8b9593822865a12067ba`. The immutable private authorization file uses the first Workbench UTC observation of the mandate, **2026-12-13 22:22:28 UTC**, and expires **2027-01-14 00:00 UTC**. The cumulative new gross ceiling is $200, credit only, with at least $25 headroom. The operator separately caps diagnostic exposure at $105. The diagnostic admission cutoff is December 18 at 12:00 UTC, allowing the full 12-hour lease before the December 19 00:00 UTC completion deadline. The runner inserts its immutable ledger authority only at the first successful reservation. No such transaction occurred. The main/fallback phase decision is unset.

The binding changed only the provider binding, W&B group and ID, and derived protocol digest. A field-by-field comparison covered all 14 plans. The original unbound diagnostic plans reproduced exactly. Each algorithm pair retained its ordered question schedule. Both diagnostic plans share schedule SHA-256 `2329d2dbb73623c6fa7385b13a4d4264d170bdabdbe3d2a81e57e1a05fe467d2`. W&B entity/project is `amulyap-stanford-university/agentic-rl-lab`.

| Condition | Bound protocol SHA-256 | W&B run ID |
|---|---|---|
| diagnostic-grpo-s101 | `2482301128f59a81530650353618ed1b1bdca0402fffda311454fce3d98619f0` | `153697479d2293cc13a62f2d` |
| diagnostic-ppo-mc-s101 | `3486511fb431d5484bf6ee1f1cb898e91c69d5f1ae3e536a200d920221df9186` | `c67e52fa56b02f8787142b9d` |
| main-grpo-s11 | `48ec942f49c673b9ca33d7e7dfd4a47bbd63bde74523986adf1d8607b79f46d4` | `9fbef0c2ad82b8483662d421` |
| main-ppo-mc-s11 | `d3c8778ca03634b3c9cd51897c3c27e02319540a761a4d2eedc936a050af1a12` | `73dfecc7e5b737ce035b057f` |
| main-grpo-s22 | `ecf5a03d7e25f1ca4cf2980863a5645839d8bd7e5a10e4646050d9fe02bf3529` | `8711f2d43384519f451db47b` |
| main-ppo-mc-s22 | `9e0f9d78e5d8412e1b2ff3652369ecb4dd803834da67e81893fa5e3e70e4cd05` | `700fc445d3bf034b8a283c77` |
| main-grpo-s33 | `ced7729f3f668439f2910551228b385a79ceaed694c7d4e4313a18e9fad6befc` | `f1b40da6874765847e1346a6` |
| main-ppo-mc-s33 | `f7da6d18043a5c446f7e55f8f2693d968e0a8bfb16cf30972a9fe5ef0c01fd36` | `2111434766ea528995b8c2d8` |
| fallback-grpo-s11 | `bf292e7bd825e903b117ba1d1d3c9aac35900e18c6c967becac934ffc2d5cdd5` | `2ca186199e4569fff31299b2` |
| fallback-ppo-mc-s11 | `e2fe74710b971b74c0d51d0b479e2f5aefdc82b893f7a269fc39c9fabbd9e230` | `ab5af2464b0ed24170d1e7c1` |
| fallback-grpo-s22 | `2f0d6b0ab67811a03977c914297f5479931821041d8cd7939e58368e6a8e8dbd` | `fe5e609c14d949ec464ef62b` |
| fallback-ppo-mc-s22 | `db7942000fc1dacdce9e762c7f9eb9785577f160389fdf38c0c8085191928a92` | `4a6fcc8cc093790abb8a9c01` |
| fallback-grpo-s33 | `f319355d7f8697397d7c1e4ae33c23bcdac7074ab79a75f0a2101caaee0a5036` | `b6e92e246e9d7a9341693e37` |
| fallback-ppo-mc-s33 | `21a548c42e5713f722b6b14043993faa380d2afaed27b9788092959ce4c39449` | `fda5d455caf441a384995aad` |

## Admission evidence

The December 13 readbacks were taken in the original credit-bearing organization. The grant record specifies USD cents. Its access schedule is $250 from 2026-10-31 21:00 UTC until **2027-11-01 21:00 UTC**, exclusive. The live balance was **$249.155761756**. During this execution review the owner independently read **$249.16 available to spend** in the dashboard, matching the provider ledger to the displayed cent. One aggregate automated invoice deduction of **$0.844238244** matched the sum of priced usage. The grant is scoped to one contract and the product, tag and usage-specifier filters were empty. There was no diagnostic usage.

| Check | Result |
|---|---|
| Model and prices | Qwen/Qwen3.5-4B, 65,536 context, trainable and sampleable. USD per million tokens was $0.10 uncached prefill, $0.02 cached, $0.50 sampled and $0.737 training. Bound all prefill at $0.10. [Rate card](https://thinkingmachines.ai/tinker/pricing/) |
| Storage and consumers | Free storage at $0/GB-month. Five historical private checkpoints occupied 316,187,303 bytes. Free-tier headroom was 95 slots and 99,683,812,697 bytes. The dedicated project had zero stored checkpoints and zero sessions. All seven prior sessions finished. All 47 reads, 29 writes and five downloads in the day's checkpoint audit traced to those sessions or their owner. [Storage terms](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/) |
| Historical usage and holds | The seven-day readback returned 38 buckets. Two checkpoint buckets counted 17 and 12 operations with null costs. The invoice-rate watermark was null. All four historical attempts were matched to closed sessions. Their full $12.493639 gross remains reserved. The aggregate credit deduction supplies no per-attempt final settlement. |
| Credit available for planning | $249.155761756 less $12.493639 historical holds and $25 headroom leaves $211.662122756 before any other commitments. The original ledger's hash matched the readiness readback. No diagnostic attempt, settlement or hold was added. The full $200 campaign and $105 diagnostic ceilings remain unused. |
| Missing rate | The public price list states token and storage prices. The usage schema separately describes operations billed per checkpoint, and the gross-cost field is null for those operations. Neither the historical aggregate deduction nor free storage establishes a maximum future checkpoint-operation fee. The Workbench Console connection redirected to sign-in. [Checkpoint billing field](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/checkpointbillingevent/) · [Usage cost semantics](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/billingusageevent/) |

**Reservation calculation.** For each algorithm, schedule one initialization, three independent 64-case development evaluations and two ten-update blocks. Allow at most one additional attempt of each type per algorithm for cause-directed recovery. Preserve seven-day checkpoint TTL, with intermediate rotation only after successor verification. The following token bounds round each individual reservation up to microdollars.

| Segment | GRPO token bound | PPO-MC token bound | Maximum checkpoint saves per attempt, GRPO / PPO-MC |
|---|---:|---:|---:|
| Initialization | $0 | $0 | 2 / 3 |
| Ten-update block | $7.208633 | $20.249641 | 20 / 30 |
| Development evaluation | $0.137626 | $0.137626 | 0 / 0 |

The twelve scheduled token reservations sum to **$55.742304**. The six recovery token reservations add **$27.733526**, for **$83.475830**. That leaves **$21.524170** in the diagnostic ceiling for all non-token exposure across the eighteen possible attempts. This residual is a budget constraint. Admission needs a supported price or upper bound for the actual segment, including its checkpoint operations. The readiness proposal's illustrative $1 per attempt has no evidentiary weight.

The Workbench controller selects the next diagnostic segment from sealed status and records settled diagnostic gross + outstanding diagnostic holds + full next-attempt bound before invoking the frozen runner. Its separate $105 check was exercised locally on an in-memory ledger, including exact-cap acceptance, a one-microdollar excess and the cutoff. A read-only real-ledger preview selected GRPO initialization, with $0 settled, $0 held and the next gross bound unknown. The runner's native $200 cumulative accounting and serial lease remain in place. Account and consumer readbacks require renewal before admission.

## Outcomes and decision

| Algorithm | Training episodes completed / scheduled | Development episodes completed / scheduled | Actor updates completed / scheduled | Critic updates completed / scheduled |
|---|---:|---:|---:|---:|
| GRPO | 0 / 640 | 0 / 192 | 0 / 20 | 0 / 0 |
| PPO-MC | 0 / 640 | 0 / 192 | 0 / 20 | 0 / 20 |

There were zero diagnostic attempts, including failures and recoveries. The evaluation schedule is steps 0, 10 and 20 in independent processes with zero optimizer calls. No diagnostic scores, paired transitions, informative-group counts, critic metrics, trajectories, checkpoint recoveries or retention receipts exist. No final-panel evaluation occurred. Both bound local W&B previews had zero records. Destination readback found neither bound run ID. Numerical history, table equality, finished-state and idempotent re-sync qualification require actual diagnostic journals. The [readiness procedure](TINKER_DIAGNOSTIC_PROPOSAL_2026-12-13.md#workbench-and-wb-validation) describes the live checks.

| Later design, six serial runs | Training / development / final episodes | Historical-rate token projection | Gross at token limits before non-token charges | Rough serial wall time |
|---|---|---:|---:|---:|
| 100 updates, seeds 11/22/33 per method | 19,200 / 2,688 / 3,072 | $115.58 | $836.13 | 54.2 hours |
| 50 updates, same three seed pairs | 9,600 / 1,920 / 3,072 | $58.34 | $422.61 | 31.7 hours |

These are planning estimates from the original Tinker Qwen qualification. For time, divide each algorithm's recorded two-update elapsed time by its 192 episodes (21 min 53 s for GRPO, 28 min 9 s for PPO-MC), multiply by that algorithm's proposed episode count and sum both arms. The PPO-MC window includes its interruption and recovery. The estimate does not model different episode lengths, checkpoint rotation, segment readbacks, billing delays or extra recoveries. Costs use the [existing projection and token limits](workshop/tinker-campaign-proposal.json). Both hard token totals exceed the campaign ceiling. The diagnostic should supply actual rate, duration and hold-release evidence before a study-length decision.

**Recommended decision: resolve checkpoint-operation pricing first.** Obtain the applicable Tinker contract rate, or provider confirmation that saves, loads and permitted rotation carry no separate operation fee, and account for any automatic card-charge trigger or other obligation. Recheck the funding and compute the full next reservation. The owner already authorized the diagnostic pair within the recorded bounds. No additional scientific or spending decision is needed to start it if admission succeeds. The main and fallback designs require a later explicit, score-independent selection. This campaign continues the original account and ledger. Standard-account support for other learners is still pending.
