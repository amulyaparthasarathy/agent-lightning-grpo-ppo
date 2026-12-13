# Public calculator workshop qualification, December 13, 2026

The public calculator workflow completed all six GPU stages on the second allocation. The first allocation established fresh Volume v2 provisioning and asset acquisition, then stopped at CPU preflight. The two sets of results retain their own source and plan identities.

## First execution source and allocation

The execution checkout matched public main at `2cc133a4926d7d6b9aef83dce4c401703d93fa7e`. The public reader client generated and validated the same preparation plan on Python 3.12.3. The allocation used `reader-task-v2`, one H100 lane, the fixed calculator seed schedule, and the GRPO and PPO-MC stages described in the [workshop](READER_TRAINING.md).

| Preparation identity | SHA-256 |
|---|---|
| Source inventory | `32c07909b9549dbe73307fd4da5b636711da0981faf42bbc2e097b249e4b28b0` |
| Configuration | `5c8573fabb607f51af23335e3d5fca51690a752a4960466761024fec069b4098` |
| Preparation plan | `38dcbbf49cfc5cad45c75177a69a6df9a90f5948803ccd6bbf1ed4f6dfebfa7c` |

The GPU stage deadline was 1,200 seconds, with 600 seconds for startup. The longest stage in the [November qualification](READER_QUALIFICATION_2026-11-19.md#live-gpu-outcomes) took 889 seconds. The reader reserved 7,200 GPU seconds and 7,800 supervisor seconds at its conservative worker rate of $7/hour. That yields $29.17 rounded, covered by the $29.20 training allowance. At published prices, the H100, 16 physical cores and 192 GiB of memory total $6.58/hour. CPU preparation and preflight requested four cores and 16 GiB each. [Modal pricing](https://modal.com/pricing)

The $38.24 allocation also reserved $3 for preparation and preflight, $5 for builds, $1 for one day of storage up to 300 GiB, and $0.04 for 1 GiB of evidence transfer. The operator kept an additional $1.76 available for delayed charges and closeout. These figures describe gross exposure before credits.

## Provider and storage checks

The personal workspace authenticated successfully. The selected environment contained the named Secret with the required Hugging Face and W&B keys. A local HEAD request verified gated access to a pinned Llama weight shard. An independent W&B API query verified the existing diagnostic run's identity, finished state, summary ping of 1 and matching step-zero history. The original failed check remains in the private handoff alongside the later readback.

The reader created fresh storage with its standard setup command. Modal Volume metadata returned backend version 2, and the preparation submission recorded `ownership.volume_backend_version: 2`. Normal image resolution built new layers, including the CPU compilation of FlashAttention. The original client and its submission reservation survived a Workbench session interruption while the image was building.

## Fresh acquisition and binding

The personal build log records 50 minutes 44 seconds to build FlashAttention 2.8.3 and install its wheel. The client recorded 83 image build starts during first preparation, including the shared training stack, the reader overlay and source-copy layers. Normal cache resolution was enabled. The build did not force a cache miss for the upstream CUDA base or every parent layer.

The preparation worker acquired two weight shards totaling 6,425,529,048 bytes from `meta-llama/Llama-3.2-3B-Instruct` at `0cb88a4f764b7a12671c53f0838cd831a0843b95`. It applied the pinned chat template with the `llama3_json` parser. Fresh train and test Parquet inputs matched the November source hashes. The training main/smoke and evaluation main/smoke panels contained 256, 16, 64 and 8 cases respectively. The bounded preparation collection returned 158,913 bytes and zero download errors. Its manifest matched the worker result. Binding those assets produced matching local plan and validation hashes with training admission enabled.

| Execution input | SHA-256 |
|---|---|
| Packaged runtime | `d35194e68391533ac347614de3c15486031bc371c92ec148af38e945b935ea62` |
| Asset-bound training plan | `d5b76c2a1a9608048957ec862995002c0e460e9e5e532ea7eac654fcafa4decf` |
| Asset manifest, canonical JSON | `aa61b73a69098f72d6cc5efcbbd75794d53894d898f1d31124f9d84601372658` |
| Model manifest file | `a6294d901619d6f2468ef2bb446bae983b5238224e99d03ef0b705cf1e85f1aa` |
| Effective chat template | `a718674808440b537a553c15e0557b5b45d6d76e49ad9ddbc1a9e92447843e2c` |
| Data manifest, canonical JSON | `2f7ab7cda660fa557bcb617bdc4481007a9a5ef99fba275ebbb04fc952453edd` |
| Calculator task identity | `49c73175bc0c098671deb7600fdb88c3a543d429ee71b2e883597e53d1ced7d7` |
| Acquired training Parquet | `d3cfeb2b869e76500f5734c4a7d3ded97ac14299a6636d30d0d461574bf10c16` |
| Acquired test Parquet | `7bad3039690001c01d73c79a585e07ea3ef98c1698e667540e9a419eb81caf86` |

## First preflight failure and recovery

The first preflight reverified the asset bytes and reached the package gate. It found the six reviewed dependency conflicts, with zero new or missing conflicts. Two installed distributions differed from their reviewed versions. Google API Core was 2.46.1 instead of 2.44.0, and TensorBoard was 2.22.0 instead of 2.21.0. The gate rejected that image. Both apps stopped with zero active tasks. The first allocation ran zero GPU stages. Its partial collection downloaded 357,001 bytes with no errors. The retained Volume held 6,439,101,550 file bytes across 90 files.

[Corrected execution source](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/commit/26b91c36d491ac0ad3964d01e57b534113ad727b) installs the two reviewed wheels by SHA-256 in the existing reader overlay. Seventeen local wheel and dependency-classifier tests passed, including the real-wheel regression. The classifier, training code and seed schedule are unchanged. Both algorithms use run seed 9001 with a paired question-order stream of 1028282608.

At initial reconciliation, the provider had posted $0.77642376 across the first two apps, including the open billing hour. The replacement reserved $38.24. The remaining $1.76 covers the first attempt, including its posted charges, possible billing delay and one day of storage for its prepared assets. Both attempts share one $40 gross ceiling.

The replacement setup created a separate Volume and registry. Provider metadata returned backend version 2 again. The source-bound replacement preparation plan was `f312e029a37f31c41d3dc11a5705af6a07631028aac263b435a4b2ad74afc079`. Its local source inventory hash was `101658cf05bef9e8373a659743fedd9c8dde45a049dd235e2afae3a6cf11daf2` and its configuration hash was `1728476f6c758e008ba4c80aa92c3bb3a18868cf8238bca5d59a055e2e8eee04`. All profile bounds and the scientific recipe carried over. The replacement used its own fresh inputs.

## Replacement preparation and preflight

The second preparation independently downloaded the model and calculator data. Its weight file hashes, panel hashes and ordered panel IDs agree with the first acquisition. The new manifest and source identities below belong to the second allocation. The preparation collection transferred 158,904 bytes with zero errors.

| Replacement identity | SHA-256 |
|---|---|
| Packaged runtime | `7fee083d58f9875285906c8510479b904f7c458a49db122637c2719e0d8353d3` |
| Asset-bound training plan | `ca0f32f43597c8fa5775b276189464aa7bb4016737b10de3ff8a1abd2d9a4b4d` |
| Asset manifest, canonical JSON | `fc59a61a57c91ba4238068bb58faa49b57f1dc51b78d8f44bfbb277a48307929` |
| Model manifest file | `3a367c57f948b63cc353cb2a955b0fdc0d6d1416ece597fb00078c517832b6b4` |
| Data manifest, canonical JSON | `573be8cd9439c475fac8a58a4798dc7f3c2139b201a3ebde2c7321db99b4f3c6` |

The remote CPU preflight passed for this exact training plan. Runtime inspection found Google API Core 2.44.0 and TensorBoard 2.21.0, zero version drift and exactly the six reviewed exceptions. The worker checked actual model and dataset bytes, tokenizer and template identity, gated model access and W&B project read access. The stdio calculator returned 20 for `(2 + 3) * 4` and the expected error for an unknown symbol. Preparation, preflight and supervisor submission receipts recorded the same replacement image and Volume backend version 2.

## Measured stage outcomes

Each worker passed the GPU kernel check on an NVIDIA H100 80GB HBM3 with Torch 2.11.0+cu130. The runtime used Agent Lightning 1.0.3, VERL 0.8.0, vLLM 0.22.0, FlashAttention 2.8.3 and Transformers 5.22.2. The supervisor took 45.80 minutes. The six worker receipts account for 44.31 minutes from worker entry to finish. The longest stage was PPO-MC training at 10.68 minutes.

| Algorithm and stage | Episodes | Correct on the fixed panel | Episodes with a valid tool chain | Actor / critic optimizer calls | Worker seconds |
|---|---:|---:|---:|---:|---:|
| GRPO baseline | 64 | 27 | 53 | 0 / 0 | 294.78 |
| GRPO training | 64 | | 41 | 2 / 0 | 510.00 |
| GRPO checkpoint reload | 64 | 25 | 54 | 0 / 0 | 395.17 |
| PPO-MC baseline | 64 | 27 | 53 | 0 / 0 | 317.91 |
| PPO-MC training | 64 | | 41 | 2 / 2 | 641.07 |
| PPO-MC checkpoint reload | 64 | 30 | 53 | 0 / 0 | 499.45 |

A valid chain links a generated calculator request to the executed arguments, the returned observation, the next model request and the posted terminal reward. A delivered zero reward still qualifies that connection. All six stages met the integration rule. Both training stages contained two 32-rollout collections, with finite required losses and preclip gradient checks. The serving-weight refresh returned at steps 0, 1 and 2 in training, at step 0 in baseline and at step 2 in reload.

GRPO's first eight reward groups were constant. One group in its second collection had differing rewards. Actor losses were 0 and approximately −3.73 × 10⁻⁹, with preclip gradient norms of 0 and 2.4594. PPO-MC actor losses were −0.01832 and −0.24483, and critic losses were 1.83374 and 3.13053. An optimizer call, or a change in loss, establishes neither the direction nor the generality of a behavioral improvement.

The training workers saved model, optimizer and extra state at step two. GRPO's actor inventory contained 40,146,400,251 bytes. PPO-MC's actor and critic inventories totaled 78,716,827,965 bytes. Each algorithm's evaluation ran in a distinct container, verified its own checkpoint identity and performed zero optimizer updates.

Comparing the same 64 case IDs before and after training, GRPO gained zero cases, lost two and tied on 62. PPO-MC gained five, lost two and tied on 57. The measurements qualify the workshop's operation and model/tool integration on this seed. Repeatable policy improvement on fresh cases remains open. The [machine-readable measurements](../evidence/reader-qualification-20261213.json) include per-stage counts, finite losses and gradient norms, refresh steps, checkpoint file hashes, configuration hashes and hosted metric coverage.

## Evidence and resource closeout

The public collector returned `evidence_complete: true` with zero collection errors. A separate local audit compared every eligible path and byte size against the terminal Volume inventory. All **714 eligible files, 66,254,398 bytes**, arrived inside the 1 GiB bound. Replaying the repository's trace checks against the local copy reproduced all six integration reports across 384 real episode traces. Each reload named its training checkpoint and a different container. Every native role file's size matched the provider inventory. The model and native tensors remain on Modal.

Hosted API readback found six finished W&B runs under their planned identities. All **454 numeric metric values** logged locally matched hosted history within relative tolerance 10⁻⁶ and absolute tolerance 10⁻¹². The baseline, training and reload histories contain steps 0, 1–2 and 2 respectively. The earlier diagnostic write was verified using its existing run, including summary and step-zero history. The private helper now polls for up to 120 seconds with progressive backoff and sanitized diagnostics. Seven offline private helper tests passed. The reviewed public change passed 51 focused reader, dependency, wheel and readback tests with network transport denied.

At **04:14 UTC on December 13**, Modal's billing report covered every compute hour and all five owned apps. It showed **$5.74908409 gross before credits**. The failed allocation's preparation/build and preflight apps accounted for $0.77642376. The replacement's preparation/build and preflight apps accounted for $0.00833624, and its six-stage supervisor app accounted for $4.96432409. Billing can revise posted rows. The provider call graphs showed ten successful calls and one failed preflight. All five apps were stopped, with zero tasks and zero owned containers. The allocation is closed to dispatch.

| Retained item | Measured size | One day at $0.09/GiB per 30-day month |
|---|---:|---:|
| First Volume, including failed-attempt evidence | 6.00 GiB | $0.0180 |
| Replacement Volume, including native checkpoints | 116.74 GiB | $0.3502 |

**Review retention and posted charges by December 14, 2026 at 01:47 UTC**, using the earlier allocation's one-day horizon for both Volumes. Both registries and both Volumes are retained. Continuing at the measured size costs approximately $0.37 per additional day at list price before included allowances. The private ledger keeps $1.76 for delayed billing, $1.02 for one-day storage and $0.04 for collection above the posted amount. Posted charges plus these accounting holds total $8.56908409 of the closed $40 ceiling. Longer retention requires continued accounting. [Modal pricing](https://modal.com/pricing)

This qualification exercised a fresh CPU build of the heavy FlashAttention layer, normal image-cache resolution, actual Volume v2 provisioning and serial cross-worker checkpoint reads. A fully cold build from every parent layer and simultaneous GPU writers on Volume v2 remain untested. The next research milestone is the independently prepared [hosted-Tinker companion](https://github.com/amulyaparthasarathy/agent-lightning-grpo-ppo/pull/22). Its renderer preparation and nine local tests passed in a separate worktree. Paid Tinker execution requires its own authorization.
