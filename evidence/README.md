# Evidence to retain

## Current calculator workshops

Both providers have completed the baseline, training and independent checkpoint-evaluation path for GRPO and learned-critic PPO-MC. The [route selection guide](../docs/workshop/choose-your-route.md) explains what is comparable and what differs.

| Route | Qualification and public evidence | Scope |
|---|---|---|
| Modal | [December 13 report](../docs/READER_QUALIFICATION_2026-12-13.md), [stage and checkpoint measurements](reader-qualification-20261213.json) | 384 episodes, actual Volume v2, six GPU stages, fresh-worker evaluation and W&B readback |
| Tinker | [December 13 report](../docs/TINKER_QUALIFICATION_2026-12-13.md), [paired cases and update receipts](tinker-calculator-20261213/qualification.json), [closeout](tinker-calculator-20261213/closeout.json) | 384 workshop episodes plus eight feasibility episodes, independent reload and specific PPO-MC training-state recovery |

These are small operational qualifications with different models and parameterizations. They do not establish a provider ranking or reliable learning. Public summaries and selected examples are not the full private journals or model weights. The older records below keep their original source identities.

## Historical experiments

The closed seed-2001 pilot has separate P01 and P02 receipts and a raw-trace diagnosis of P02 development decisions and class-conditional training signal. [Pilot evidence](phase4c-functional-pilot/) · [Learning diagnosis and offline reproduction](../docs/PHASE4C_PILOT_LEARNING_DIAGNOSIS.md)

**Phase 4A offline verification, November 24, 2026:** [`phase4a-offline-20261124/`](phase4a-offline-20261124/README.md) holds prompt-budget measurements, a replay of recorded prompt token counts, candidate plan identities and a scripted calibration report. It contains no live model result; see the [verification report](../docs/PHASE4A_VERIFICATION.md).

**Completed Phase 2 r03, November 15, 2026:** [closeout](../docs/PHASE2_CLOSEOUT_2026-11-15.md), [selected evidence index](phase2-r03/EVIDENCE_INDEX.md), [six-run CSV](phase2-r03/per_seed_results.csv), and [publication manifest](phase2-r03/manifest.json). Run `python3 scripts/check_phase2_results.py` from the repository root for offline arithmetic/hash checks. All six study seeds/arms are retained; qualification and prior failures are separate. The older records below remain history, with their original source and retention scopes.

The completed `preserve-20261114-01` workflow has a [closeout report](../docs/PRESERVATION_CLOSEOUT_2026-11-14.md) and [machine-readable revision/identity index](preservation-closeout-2026-11-14.json). These add original/replication backup, conversion, publication and independent retrieval evidence without replacing the historical experiment records.

The [final archive locator](preservation-closeout-archive-2026-11-14.json) records the immutable private HF revision and checksums for the historical report snapshot, index, terminal readback and stopped-app evidence. The subsequent [GitHub-only review](../docs/GITHUB_CLOSEOUT_REVIEW_2026-11-14.md) distinguishes fresh repository checks from that completed execution.

This directory contains small, reviewed records from actual runs: [GRPO smoke and reload](grpo-smoke-01.md), and [20-step GRPO with final paired evaluation](grpo-main-01.md) with its [64-case comparison](grpo-main-01-cases.csv). Earlier verification records remain historical accounts of their respective milestones.

After each useful experiment, preserve the source commit, resolved configuration, model revision, dataset-selection hashes, actual completed step count, environment manifest, evaluation summary, selected trajectories, failures, and checkpoint identity. Record whether an output is synthetic, local-only, or from an actual model run. Missing results remain missing.

For a new **Modal** run, use your profile's Volume and output paths and the [collection and verification procedure](../docs/workshop/08-collect-and-verify.md). The evidence collector excludes native checkpoints and model weights; those remain in the Volume unless separately preserved. The older `/data/runs/NAME`, `/data/submissions/NAME` and `cs329z-agent-lightning` names belong to the historical runbook, not a new reader's allocation.

For a new **Tinker** run, retain the local operation journal, plan, result and export hashes as well as the provider checkpoint identities. Sampler and training-state checkpoints have different purposes and explicit expiry. Follow [Tinker recovery and retention](../docs/workshop/tinker-calculator.md#8-recover-and-retain-evidence) before closing the assignment. Local output is not automatically uploaded to W&B or stored in a Modal Volume.

Keep a separate durable copy of useful evidence and any checkpoints you need. A local directory, cloud Volume, W&B view, or ignored file is not by itself a backup. Confirm the export is readable before deleting runtime storage. Never commit credentials or company/customer data.

The original CPU illustration is under `../experiment/example_outputs/cpu-accounting/` and is explicitly synthetic. It is not an RL result. Code can be recreated from Git; a stochastic historical run should be preserved as evidence rather than assumed reproducible byte for byte.
