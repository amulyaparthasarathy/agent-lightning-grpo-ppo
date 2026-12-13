# Seed 101 Tinker diagnostic execution proposal

**Historical proposal, December 13, 2026 UTC.** The subsequent [project setup, bound identities and execution record](TINKER_DIAGNOSTIC_2026-12-13.md) supersedes the proposed authorization and account gate below.

**Original request.** Request one future credit-only authorization for both algorithms, with up to **$101.475830 additional gross** including technical recovery, a **$0 card-spend limit**, and a hard stop at **2026-12-19 00:00 UTC**. The earliest proposed start is December 14 at 00:00 UTC, after approval and admission. The authenticated Tinker project list currently contains only the Default project. The dedicated project and funding evidence below are prerequisites to issuing the two hosted protocol hashes. The $200 wider campaign ceiling confers no execution authority.

## Frozen diagnostic

The execution source is PR #34 merge `c23aad5a7e18ad519c5f8b9593822865a12067ba`, including PR #33. Both source-bound plans reproduced the ordered schedule `2329d2dbb73623c6fa7385b13a4d4264d170bdabdbe3d2a81e57e1a05fe467d2`. Each uses the qualified Qwen3.5-4B rank-8 attention adapters, eight questions × four attempts × 20 updates, and 64 development cases at each of steps 0, 10 and 20. Train and evaluate one segment at a time. Each development evaluation starts a fresh process, reads back the saved actor sampler and makes zero optimizer calls. The pair totals 1,280 training episodes, 384 development episodes, 40 actor updates, 20 critic updates, and zero final-panel episodes. A single seed on this reused development panel can diagnose behavior and execution. It cannot establish across-seed learning.

| Algorithm | Source-bound protocol SHA-256 before project binding | W&B ID before binding |
|---|---|---|
| GRPO | `38b68c07e0eef3a7be41370bf3e58afaf5b3119677a2463d009570df01515f8c` | `fb476aa22c78358d01a1a66a` |
| Learned-critic PPO-MC | `b565f200fe90f4a42a7739f890453516309e917d6bada7f5e1cfe2c083febc79` | `eb364a5abe9a7fe6d288e8ed` |

The plan generator includes the binding in both identities. Issue the final hashes from a clean checkout at the execution source, after matching the actual project name and ID to the original ledger organization and authenticated account. Require those two hashes in the authorization. Use one canonical run directory per algorithm on the Workbench. The runner freezes the authorization on first reservation, so a later main study would require a separate accounting decision. [Plan generator](../companion/study_plan.py) · [Local and hosted command sequences](workshop/tinker-learning-study.md)

## Account readback

At about 21:26 UTC the standalone metadata clients authenticated, matched the original ledger organization and reported the model both trainable and sampleable. The authenticated project list returned one live project, marked default and named `Default`. The dedicated `agentic-rl-lab` had **no visible provider ID**. The console requires a separate interactive login. The W&B project of the same name is readable.

| Evidence | December 13 observation |
|---|---|
| Owner's dashboard | Stanford CS329Z grant $250.00, $249.16 remaining, October 31, 2026 through November 1, 2027. Card added. Exact expiry time, grant applicability to each planned operation, non-token fee ceiling and other commitments require account evidence. |
| Published prices per million tokens | $0.10 uncached prefill, $0.02 cached prefill, $0.50 sample, $0.737 train. Reservations use full uncached prefill. [Model catalog](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) |
| Free storage | Effective rate $0/GB-month. Both the org storage readback and owned inventory reported five checkpoints and 316,187,303 bytes. The free tier leaves **95 slots and 99,683,812,697 bytes** using a conservative decimal 100 GB limit. All five were private. [Storage terms](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/) |
| Work and consumers | Zero active accessible sessions. All seven visible sessions had finished, one with an error. The day's 47 checkpoint reads and 29 writes traced to these sessions, and five downloads to the authenticated owner. Recheck sessions, consumers and storage before each reservation. |
| Usage API | December 6 22:00 through December 13 22:00 UTC, queried during the last hour. Of 36 buckets, priced usage totaled **$0.844238244 gross**. Two checkpoint buckets covering 29 operations had null costs. Invoice-rate watermark and applied credit were unavailable. [Provider usage semantics](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/billingusageevent/) |

All four private ledger entries matched the released plan identities and held amounts. The database hash before and after the read-only inspection matched. No study authority or study segment exists in that ledger. The spend estimates below use the provider's session attribution. The unpriced checkpoint buckets had no session attribution.

| Original attempt | Gross held | Priced gross usage estimate |
|---|---:|---:|
| Feasibility PPO-MC | $1.270779 | $0.032180177 |
| Workshop GRPO | $2.716978 | $0.227347687 |
| Interrupted workshop PPO-MC | $5.334236 | $0.280571040 |
| Recovered workshop PPO-MC | $3.171646 | $0.304139340 |
| **Total** | **$12.493639** | **$0.844238244** |

Keep every hold pending final usage and applied-credit evidence. The difference between $250.00 and the displayed balance cannot settle an attempt. For planning only, $249.16 less the four holds and $25 protected headroom leaves $211.666361 before other obligations. Each new admission checks both the original and current eligible credit, open holds, campaign exposure and the full cost bound. [Reservation and settlement implementation](../companion/study_accounting.py)

## Segment reservations and recovery

Run GRPO through its step-20 development evaluation, then PPO-MC through the same sequence. Each cell gives the gross ceiling for **one** segment in USD, rounded up to the runner's microdollar precision. The arithmetic reserves three turns per episode, 2,048 prefill and 1,024 sampled tokens per turn, and the maximum training work for each role. Include **$1.00 per attempt** as a proposed upper allowance for all non-token operations and seven-day retention. Admission requires evidence that the segment fits this allowance, including up to 20 GRPO or 30 PPO-MC checkpoint saves in a ten-update block. A null provider cost cannot establish a zero charge.

| Serial operation per algorithm | Scheduled count | GRPO gross per segment | PPO-MC gross per segment | Additional free slots / GB required (GRPO, PPO-MC) |
|---|---:|---:|---:|---|
| Initialize at 0 | 1 | 1.000000 | 1.000000 | 2 / 2, 3 / 3 |
| Independent development evaluation at 0, 10, 20 | 3 | 1.137626 | 1.137626 | 0, 0 |
| Train through 10, then through 20 | 2 | 8.208633 | 21.249641 | 4 / 4, 6 / 6 |
| **Six scheduled segments per algorithm** | | **20.830144** | **46.912160** | |

The twelve scheduled segments reserve up to **$67.742304**. The historical-rate token projection for the scheduled pair is $7.705018 before non-token costs. For recovery, allow each algorithm **one additional initialization, one training block of at most ten remaining updates and one development evaluation**. Those six attempts allow **$33.733526** in total. The combined ceiling is **$101.475830**, with a maximum of 18 reservations. Check the attempt counts against the journal before each reservation. The runner enforces the aggregate dollar cap, protocol allowlist, per-segment workload and serial lease. The operator enforces the narrower retry counts. Retain gross holds for failed and ambiguous attempts. Reprice and stop for a new decision if the verified non-token upper bound, retry allowance or deadline would be exceeded.

1. At every admission obtain a review less than one hour old. Verify eligible balance, grant coverage and exact expiry, competing obligations, the dedicated project binding, current prices and storage, consumers, outstanding work, and per-attempt provider evidence for previous holds. Allow no paid fallback. Each segment has at most 12 hours and must finish by the earliest applicable authorization, credit-expiry-minus-seven-days-and-30-minutes, or checkpoint deadline.
2. Save the initial sampler and training state for each role. At each update, verify the successor before rotating eligible intermediate checkpoints from this diagnostic. Keep the initial, step-10 and terminal states and sampler for seven days from creation. Finish each terminal comparison while its baseline is valid. Historical artifacts are outside rotation.
3. At step 10 inspect receipts, paired case IDs, trajectories, token lengths, mixed-group fractions or critic errors, storage, gross exposure and remaining time. Continue the frozen condition when it fits, regardless of score. At step 20 confirm all 64 scores per evaluation, actor/critic counts and zero evaluation updates. Preserve the journal, checkpoint identities and W&B preview.
4. On interruption, stop submissions and inspect status, journal hash, accepted operation IDs, provider session closure and outstanding holds. Resume the same plan, directory and absolute endpoint from the last sealed state, including PPO-MC optimizer moments for both roles. Replay accepted partial samples only against their original sampler, prompt and seed. Reconcile a sealed-but-interrupted closeout using provider evidence tied to the exact journal hash. A delayed rotation requires a readback confirming deletion. An unresolved HTTP submission or optimizer intent beyond the last sealed state has no general automated resume path. Investigate read-only and stop dispatch unless definitive evidence and a supported recovery path resolve it. Never repeat an ambiguous update or edit a sealed journal to clear a guard.

## Workbench and W&B validation

The complete PR #33 targeted command passed on the existing Linux Workbench in **54.938 seconds**, with Python 3.12, Tinker 0.40.1, torch 2.9.1+cpu, the network-denying test guard, offline renderer and original Bubblewrap verifier. The prior seven errors cleared without source or isolation changes. The suite uses CPU fixtures and service doubles.

| Test module | Passed |
|---|---:|
| Study plan | 5 |
| Study execution | 5 |
| Study accounting | 13 |
| Study tracking | 10 |
| Calculator, including all four Harness cases | 10 |
| Independent calculator reload | 3 |
| Hosted companion | 9 |
| Matched holdout contamination check | 1 |
| **Total** | **56 passed, 0 failures, 0 errors, 0 skips** |

Both source plans validated against the installed versions, original calculator data and verifier. Local input preparation reproduced the 256 final rows required by the input loader, digest `a06d5695449aceed21c5c0f48eaa189dc7b1e65d8d46218957e8ac4a0bd15408`. The frozen diagnostic schedules zero evaluations on those rows. Each diagnostic preview contained zero attempts and zero history records.

The public evidence and four hash-matched private journals reproduced the same three W&B identities in `amulyap-stanford-university/agentic-rl-lab`. The enriched PPO-MC package preserves both producer and recovery in one logical run. W&B 0.24.2 read the existing credential probe's finished state, summary value 1 and step-zero history value 1. None of the three historical IDs or two provisional diagnostic IDs had a remote run at readback.

| Imported condition | Stable W&B ID | Public / journal-enriched records | Reproduced before → after |
|---|---|---:|---|
| Feasibility PPO-MC | `e03ccd1961ae00de` | 3 / 5 | 2/2 → 1/2 |
| Workshop GRPO | `09b30aa5b3424489` | 4 / 7 | 51/64 → 55/64 |
| Workshop PPO-MC | `abe65fb5c44497f7` | 4 / 8 | 51/64 → 53/64 |

For a separately authorized W&B pilot, select one reviewed package and its frozen ID. Keep one writer and its persistent delivery ledger. After explicit sync, use the public API to read the exact entity/project/ID and configuration digest. Join full history to the local preview by journal key. Compare actual numeric metrics and axes, paired outcomes and table cells, including missing values. Confirm the terminal server state is `finished`. Sync the identical package again, then reread the complete history and require zero new rows, no duplicate keys and the same values. If delivery is ambiguous, preserve its pending record until provider readback resolves it. A finished credential probe and local mocks qualify only the checks they performed. [Tracking commands and upload procedure](workshop/tinker-learning-study.md)

**Next action.** Resolve access to the dedicated Tinker project in the original organization and the outstanding grant terms in one account review. Repeat the read-only name/ID check, freeze the two bound plans at the execution source, compare their schedules and previews, and attach those hashes to this proposal for a single execution decision. Public standard-account support, other seeds, uploads and final scoring are outside this readiness assignment.
