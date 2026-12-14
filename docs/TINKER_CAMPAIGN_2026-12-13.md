# Tinker campaign operating record, December 13, 2026 UTC

**Subsequent execution.** The December 13 Console readback resolved the payment setting. Both diagnostic arms then completed. The dated record below preserves the earlier admission decision. [Seed-101 results](./TINKER_SEED101_RESULTS_2026-12-14.md)

**The seed-101 diagnostic stopped before its first reservation.** The dedicated project and Stanford credit balance were verified. The owner supplied a current dashboard value of $249.16. The authenticated grant record gave $249.155761756 and an exclusive expiry of November 1, 2027 at 21:00 UTC. Neither the readbacks available to the operator nor the supplied dashboard text established whether usage can trigger an automatic card replenishment, or its threshold and amount. The Console billing view required an interactive sign-in. No applicable provider-side project spending cap was established. The owner authorized a limited checkpoint-price contingency and required a stop for unresolved payment behavior. The accounting change and source supersession preceded all study work. [Earlier blocked execution](TINKER_DIAGNOSTIC_2026-12-13.md) · [Tinker billing setup](https://tinker-docs.thinkingmachines.ai/tinker/quickstart/) · [Provider service terms](https://thinkingmachines.ai/legal/terms/)

## Account, prices and admission

| Verified or authorized item | Evidence and disposition |
|---|---|
| Organization and project | Provider identity matched the original ledger. The dedicated writable project was in that organization, with a direct Project Manager grant. |
| Other work | Seven historical sessions, zero active sessions. All four old reservations remain unsettled at $12.493639. The account-wide $0.844238244 priced usage and aggregate promotional deduction agree. Neither attributes settlement to individual attempts. |
| Model and rates | Qwen/Qwen3.5-4B. Per million tokens, $0.10 uncached prefill, $0.02 cached prefill, $0.50 generated and $0.737 training. The reservation uses uncached input. |
| Storage | Free plan, five historical checkpoints occupying 316,187,303 bytes. 95 slots and at least 99,683,812,697 bytes available by the conservative decimal cap. Seven-day TTL. Zero new files stored at the provider. |
| Operation price | A separate checkpoint operation price could not be established. The usage API preserves nulls for two historical buckets of 17 and 12 operations. |
| Funding controls | $200 additional gross, including up to $50 paid fallback. Maintain $25 of protected headroom. Customer-side controls use provider evidence and a $20 uncertainty reserve. Delayed or unexpected charges can exceed this assumption. |
| Current campaign activity | Zero attempts and reservations. The campaign initiated zero payments and incurred zero service usage or storage obligations. No applied credits are attributable to it. Pending account-level cash charges remain unverified. The full $20 pool remains allocated. Before other verified obligations, $180 of gross allowance is available for known costs. |
| Evidence still needed | One account-specific readback of payment behavior and any pending nonhistorical charge or cash purchase. Include the trigger and charge amount if automatic replenishment is on. A provider support confirmation covers an account whose Console omits the setting. |

The grant record covers the original contract and shows no product filters. The known token operations are priced. The new runner also counts possible uncovered checkpoint fees toward the cash limit. No automatic replenishment, storage upgrade or payment was initiated. The fee pool follows the campaign through evaluation, supported retries and closeout. [Model rate card](https://thinkingmachines.ai/tinker/pricing/) · [Checkpoint usage fields](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/billingusageevent/) · [Free storage terms](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)

## Diagnostic workload and next segment

| Known cost at token limits | GRPO | PPO-MC |
|---|---:|---:|
| Initialization | $0.000000 | $0.000000 |
| Each 64-case development evaluation | $0.137626 | $0.137626 |
| Each ten-update training block | $7.208633 | $20.249641 |

The twelve scheduled segments total **$55.742304**. One cause-directed initialization, training and evaluation recovery per algorithm adds up to **$27.733526** across six additional attempts. The one shared $20 reserve brings the diagnostic envelope to **$103.475830**, leaving **$1.524170** under $105. The first GRPO initialization has zero known token cost and would create one actor state and one sampler. Its admission would count $20 of operating exposure before any known charges. No checkpoint receipt or bill exists for that proposed operation.

Each arm schedules 640 training episodes, 192 development episodes, 20 actor updates, and zero evaluation optimizer calls. PPO-MC adds 20 critic updates. Both arms completed zero episodes and updates. Development scores at 0, 10 and 20, paired changes, mixed reward groups, critic metrics, trajectories and checkpoint recovery evidence require actual journals. The diagnostic schedules no final-panel evaluation.

The first admissible command is GRPO `train --until 0` in the pinned worktree after refreshing the account review. Inspect the initialization receipts, storage, usage and billing before admitting the baseline. Execute serially through the two ten-update blocks with independent development evaluation at 0, 10 and 20. At 10 inspect journal integrity, token lengths, informative groups, critic metrics where applicable, checkpoint lifetimes and budget. The supervisor waits for the operator to refresh provider evidence and consumes a source- and state-bound review once per segment. Its preview selected only the intended GRPO initialization. The private launcher selects the compatible Workbench interpreter and cached tokenizer. A fresh process can reconstruct the next step from the same evidence. No worker was left dispatching while payment behavior remained unresolved.

## Reviewed execution identity

[PR #35](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/pull/35) preserved the original credit-only record. [PR #36](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/pull/36) implemented the scoped operating policy. Independent review identified and corrected stale billing replay, use of the protected balance, possible non-credit checkpoint fees, excess known-cost settlement and extra diagnostic endpoints. The compatible Workbench CPU suite passed **64/64 in 53.825 seconds** on `c5f1de57cb115fda524d1718b38ab9f40c41752e`. The network-denying guard and isolated verifier were active. Ruff and the whitespace check passed. The prior 56-test validation belongs to the prior source.

The clean execution worktree is pinned to the reviewed merge `64bbbac4eec336158c705dc3c1145e96b37f140f`. The earlier worktree at `c23aad5a7e18ad519c5f8b9593822865a12067ba` and its fourteen bound plans remain available. Comparison of every field of each pair found differences only in source revision, protocol digest and W&B ID/group. All seven algorithm pairs have identical ordered question schedules. The two diagnostic input loaders also checked the original verifier, data, frozen final-panel rows and pinned critic readout tokens offline. The frozen authorization digest is `05b8b54ad29fa3c56aa563e1787edfb89dba5087aa32532d58453c55d2e827f7`. The original authorization start is December 13 at 22:22:28 UTC. Diagnostic admission closes December 18 at 12:00 UTC and completion is due December 19 at 00:00 UTC. Campaign expiry is January 14, 2027 at 00:00 UTC.

| Condition | Original protocol → operating protocol | Original W&B ID → operating ID |
|---|---|---|
| diagnostic-grpo-s101 | `2482301128f59a81530650353618ed1b1bdca0402fffda311454fce3d98619f0` → `e2adb29d1608aa503df52ea3c36be7ff411decb7c283db702816df4ad0b0f157` | `153697479d2293cc13a62f2d` → `b3ae641fd09f0862e5731be4` |
| diagnostic-ppo-mc-s101 | `3486511fb431d5484bf6ee1f1cb898e91c69d5f1ae3e536a200d920221df9186` → `74934e1c4d1358b19a0ea20afd621d9b030b259fc519ae0055746c09e1d8ce1c` | `c67e52fa56b02f8787142b9d` → `b43596f423386a764b638eb0` |
| main-grpo-s11 | `48ec942f49c673b9ca33d7e7dfd4a47bbd63bde74523986adf1d8607b79f46d4` → `ab683a624b4f262ef3450c742b0520be492e059d4cc808537e7a2295e1096432` | `9fbef0c2ad82b8483662d421` → `33a5bcf0c7382a8ce06dd804` |
| main-ppo-mc-s11 | `d3c8778ca03634b3c9cd51897c3c27e02319540a761a4d2eedc936a050af1a12` → `aed7280a154a054016b5a9d696739a1343ad9ff9e9d99de4e24802119ec2f936` | `73dfecc7e5b737ce035b057f` → `5ac2a93cfc1ea5856275b3a1` |
| main-grpo-s22 | `ecf5a03d7e25f1ca4cf2980863a5645839d8bd7e5a10e4646050d9fe02bf3529` → `d5594490caadbad7460b98d06555deeed51116985cbe371156cb46fd7e1c3042` | `8711f2d43384519f451db47b` → `e9ee9a7f5ce4cf509cb71807` |
| main-ppo-mc-s22 | `9e0f9d78e5d8412e1b2ff3652369ecb4dd803834da67e81893fa5e3e70e4cd05` → `4d2a3d07accc415f2bdc6f98e3579433a0382773290893e67b8e8dbb1c07b16d` | `700fc445d3bf034b8a283c77` → `a3cd227cdba9640062e9f717` |
| main-grpo-s33 | `ced7729f3f668439f2910551228b385a79ceaed694c7d4e4313a18e9fad6befc` → `09583d0ae6fa329369ffe514808bc094392c2f680eaa5496287f7dcb20d69979` | `f1b40da6874765847e1346a6` → `93851143c5145ab3cec16b68` |
| main-ppo-mc-s33 | `f7da6d18043a5c446f7e55f8f2693d968e0a8bfb16cf30972a9fe5ef0c01fd36` → `62790d0f8d431473d693cfe6fdccbcf1f35f25e2e65e5d5b9424d5520ed69094` | `2111434766ea528995b8c2d8` → `88b33441657dfcbca1744524` |
| fallback-grpo-s11 | `bf292e7bd825e903b117ba1d1d3c9aac35900e18c6c967becac934ffc2d5cdd5` → `66f70a3b332ebf8222e21226ec72aac7a36611e5c29caed94f9e5e5e308f7715` | `2ca186199e4569fff31299b2` → `f5dadaae6fbbbecf7cfdf8f5` |
| fallback-ppo-mc-s11 | `e2fe74710b971b74c0d51d0b479e2f5aefdc82b893f7a269fc39c9fabbd9e230` → `c6f6aa742a121948e07a07da3f05a6ed0e794d3af458a9c3fec1e21cd2051af6` | `ab5af2464b0ed24170d1e7c1` → `e0ba043a7368a42d259752cd` |
| fallback-grpo-s22 | `2f0d6b0ab67811a03977c914297f5479931821041d8cd7939e58368e6a8e8dbd` → `8c124ff58e4bbeb0ae72e4ab38ebac19ed005a9bae78b5591587869907686b44` | `fe5e609c14d949ec464ef62b` → `50c2435ec40ebea11506e11c` |
| fallback-ppo-mc-s22 | `db7942000fc1dacdce9e762c7f9eb9785577f160389fdf38c0c8085191928a92` → `5cd5503cb6b5a90f4cfae3369c9bb721df2b61d9739fe8c430d55de68b36f258` | `4a6fcc8cc093790abb8a9c01` → `521e388a28b9babc47df36b2` |
| fallback-grpo-s33 | `f319355d7f8697397d7c1e4ae33c23bcdac7074ab79a75f0a2101caaee0a5036` → `7a28b0ff8336e344a9769a940aca6f13f7cfa4aae5477d30db438a839a83edd5` | `b6e92e246e9d7a9341693e37` → `4068bd849c8f2a3f5beef2e0` |
| fallback-ppo-mc-s33 | `21a548c42e5713f722b6b14043993faa380d2afaed27b9788092959ce4c39449` → `8570ce9433c0c16d101b76889062e5bb897fbfebf4f9726340b1b79aa8cda077` | `fda5d455caf441a384995aad` → `cabea1f58f8003ab17a82a8a` |

The two new local diagnostic packages contained zero records and zero attempts. Read-only W&B enumeration at 23:09 UTC found none of the 28 original or superseding IDs in the intended project. No tracking uploads occurred. Once a logical run is complete, compare every numerical history value and every uploaded table's columns, rows and cells with the journal package. Poll within a bounded interval for the eventual finished state, repeat sync to the frozen ID and require exactly the same history count and unique journal keys. A tracking failure is handled from the existing package. [W&B verification procedure](TINKER_DIAGNOSTIC_PROPOSAL_2026-12-13.md#workbench-and-wb-validation)

## Conditional study decision

**Resolve the payment behavior first.** Neither three-seed design has been selected. For scale only, the short qualification projected $115.58 and 54.2 serial hours for 100 updates across six runs, or $58.34 and 31.7 hours for 50 updates. Applying 30% to those estimates alone gives $150.26 and 70.46 hours, or $75.85 and 41.21 hours. These figures predate diagnostic measurements and exclude recovery and fee uncertainty. They cannot establish feasibility.

After both diagnostic arms and tracking checks finish, use measured per-algorithm token and operation counts, checkpoint retention, billing lag, remaining recovery needs and elapsed time. Test the six 100-update runs first. Count prior campaign spend, open liabilities and the shared fee pool once, then apply a 30% margin to *remaining* known cost and runtime. Include baseline and terminal final-panel comparisons in both estimates. If the larger design fails, apply the same calculation to six 50-update runs. Record exactly one choice if it fits. The decision uses no development scores. The Tinker qualification's two-update scores and the separate Modal experiments remain the available hosted teaching evidence. [Learning-study workshop](workshop/tinker-learning-study.md)
