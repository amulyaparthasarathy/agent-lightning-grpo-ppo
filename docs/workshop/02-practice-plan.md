# Optional Workshop 2 · Make and inspect an offline practice plan

**Modal route** · [Itinerary](../READER_TRAINING.md#itinerary) · [Choose Modal or Tinker](choose-your-route.md)

Use the same local Bash terminal, repository root and reader session from [Workshop 1](01-local-workspace.md#3-create-the-local-reader-session). This optional exercise runs without accounts, downloads or a GPU. You can skip it and continue directly to [Workshop 3](03-provider-accounts.md) for cloud execution. A **profile** supplies values to the client. A **plan** is the client's saved description of the proposed work. Predict whether a plan with example identities and no prepared files can start training.

## 1. Save a plan for the calculator

Use the directory printed in Workshop 1, for example `.local/reader-Ab12Cd`. Its saved practice profile is a copy of the committed calculator template. The `reader` function always passes the currently selected profile to the client. Select the fixture copy explicitly so this rehearsal does not change your real allocation if you return later.

```bash
reader_profile="$reader_dir/practice-profile.json"
reader plan --out "$reader_dir/practice-plan.json"
reader validate --plan "$reader_dir/practice-plan.json"
```

Compare the two printed `plan_sha256` values. Each is a fingerprint of the entire plan. They should match, with `valid: true`, `offline: true`, `training_admissible: false` and `UNVERIFIED` ownership and availability. A fixture is example input that the client refuses to submit. If the source or profile changed, check the commit and profile before making a fresh plan. Preserve earlier files. If you lost the terminal, [restore the session](09-recover-and-retain.md#restore-the-local-session).

## 2. Read what the client scheduled

Open `practice-plan.json` inside the printed session directory in your editor. Find `source.commit` (the revision from Workshop 1), `task_identity.name` (`calculator-v1`) and `assets` (`null`). In `jobs`, find one entry for each algorithm. Look for `run_seed: 9001`, `steps: 2` and three entries in `stages` on each job. A seed initializes the random streams the recipe uses for question order, sampling and optimization. The pinned model, tokenizer and tool parser are shared. The profile lets you choose a supported task and allocation. It has no fields for selecting an arbitrary learning rate, model family or update count. [Model and workload settings](training-settings.md#model-episodes-and-updates)

## 3. Predict the work without a model

A rollout is one attempt at a question, including tool calls and the final answer. For each algorithm, baseline and reload each score 64 cases once. Each training step collects eight questions with four attempts per question. Before running the calculation, predict how many episodes and optimizer calls a completed job would record. [One calculator episode](../learning/02-follow-one-calculator-task.md)

```bash
.venv/bin/python - "$reader_dir/practice-plan.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
for job in plan["jobs"]:
    stages = [stage["name"] for stage in job["stages"]]
    updates = job["steps"] * stages.count("training")
    evaluations = stages.count("baseline") + stages.count("checkpoint-eval")
    episodes = evaluations * 64 + updates * 8 * 4
    critic_calls = updates if job["algorithm"] == "ppo-mc-matched-v2" else 0
    print(job["algorithm"], "episodes", episodes, "actor", updates, "critic", critic_calls)
PY
```

Expected for either template:

```text
grpo-matched-v2 episodes 192 actor 2 critic 0
ppo-mc-matched-v2 episodes 192 actor 2 critic 2
```

Each algorithm accounts for 64 + 2 × 8 × 4 + 64 = 192 episodes. Both train the actor (the policy that chooses actions). Only PPO-MC also trains a critic to predict returns. These counts assume all six stages complete. The plan itself has run zero episodes. [GRPO groups](../learning/04-grpo-step-by-step.md) · [PPO-MC critic](../learning/05-ppo-mc-step-by-step.md)

**Try the second task.** Create a separate session using [Workshop 1's session block](01-local-workspace.md#3-create-the-local-reader-session), changing just its template assignment to `reader_template=examples/reader-profile.asset.synthetic.json`. Then repeat steps 1–3 here. Expect `asset-status-v1` and `lookup_asset` in the task identity, the same printed counts and a matching pair of hashes for that task. To continue with the calculator, [restore its printed session directory](09-recover-and-retain.md#restore-the-local-session).

**Offline finish.** You can stop with the saved plan, its matching validation hash and your prediction. For a local change to the calculator example, try the [scripted asset exercise](../TASK_ADAPTATION.md#run-the-local-checks). Continue to Workshop 3 only to set up a reader-funded allocation.

[Previous](01-local-workspace.md) · [Workshop index](../READER_TRAINING.md) · [Next](03-provider-accounts.md)
