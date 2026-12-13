# Public calculator workshop qualification, December 13, 2026

## Execution source and allocation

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

The reader created fresh storage with its standard setup command. Modal Volume metadata returned backend version 2, and the preparation submission recorded `ownership.volume_backend_version: 2`. Normal image resolution built new layers, including starting the CPU compilation of FlashAttention. The original client and its submission reservation survived a Workbench session interruption while the image was building.
