"""Freeze one scientific condition. Segment limits and attempts never change the question order."""

import json
import re
import subprocess
from pathlib import Path

from companion.study_panel import LEGACY, MANIFEST
from experiment.matched_contract import ALGORITHMS, digest, file_hash, streams

VERSION = "calculator-learning-v1"
ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).with_name(VERSION + ".json")
PHASES = {
    "diagnostic": ((101,), (0, 10, 20)),
    "main": ((11, 22, 33), (0, 10, 20, 40, 60, 80, 100)),
    "fallback": ((11, 22, 33), (0, 10, 20, 40, 50)),
    "extension": ((44, 55), (0, 10, 20, 40, 60, 80, 100)),
}


def read(path):
    return json.loads(Path(path).read_text())


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def question_groups(ids, ordering_seed, updates):
    if len(ids) != 256 or len(set(ids)) != len(ids):
        raise ValueError("Expected the complete distinct 256-question training pool")
    schedule = []
    for pass_index in range((updates + 31) // 32):
        ordered = sorted(ids, key=lambda cid: (digest([VERSION, ordering_seed, pass_index, cid]), cid))
        schedule.extend(ordered[i : i + 8] for i in range(0, 256, 8))
    return schedule[:updates]


def freeze(algorithm, run_seed, phase="main", *, source=None, binding=None):
    if algorithm not in ("grpo", "ppo-mc") or phase not in PHASES or type(run_seed) is not int:
        raise ValueError("Unknown study condition")
    seeds, evaluations = PHASES[phase]
    if run_seed not in seeds:
        raise ValueError(f"Use a declared {phase} seed from {seeds}")
    source = revision() if source is None else source
    if not re.fullmatch(r"[a-f0-9]{40}", source):
        raise ValueError("Invalid source commit")
    binding = dict(binding or {})
    if set(binding) - {"organization_id", "account_id", "project_id", "project_name"}:
        raise ValueError("Unknown binding field")
    binding.setdefault("project_name", "agentic-rl-lab")
    for k in ("organization_id", "account_id", "project_id"):
        binding.setdefault(k, None)
    ids = [binding[k] for k in ("organization_id", "account_id", "project_id")]
    if (
        binding["project_name"] != "agentic-rl-lab"
        or binding["project_id"] == binding["project_name"]
        or (
            any(x is not None for x in ids)
            and not all(isinstance(x, str) and re.fullmatch(r"[a-zA-Z0-9_@.+:-]{1,200}", x) for x in ids)
        )
    ):
        raise ValueError("Freeze all three provider identifiers together; use the actual project ID")
    qualified = read(CONFIG)
    if algorithm == "grpo":
        qualified["critic_optimizer"] = None
    target = evaluations[-1]
    legacy, final = read(LEGACY)["files"], read(MANIFEST)
    seed_streams = streams(run_seed, ALGORITHMS[algorithm == "ppo-mc"])
    groups = question_groups(
        legacy["train_main.parquet"]["case_ids"], seed_streams["paired_question_order"], target
    )
    logical_id = f"tinker-{phase}-{algorithm}-s{run_seed}"
    plan = dict(
        **qualified,
        study_id=VERSION,
        kind=VERSION,
        logical_run_id=logical_id,
        phase=phase,
        source=source,
        algorithm=algorithm,
        run_seed=run_seed,
        seeds=seed_streams,
        target_updates=target,
        groups=groups,
        schedule_sha256=digest(groups),
        questions_per_update=8,
        group_size=qualified["attempts"],
        evaluation_steps=list(evaluations),
        evaluation=legacy["eval_main.parquet"]["case_ids"],
        final_evaluation=final["case_ids"],
        final_evaluation_steps=[] if phase == "diagnostic" else [0, target],
        final_panel=final["version"],
        final_rows_sha256=final["rows_sha256"],
        datasets={"legacy": file_hash(LEGACY), "final": file_hash(MANIFEST)},
        primary="terminal",
        secondary="highest development successes, earliest scheduled step breaks ties",
        normalization="sample SD GRPO with zero constant groups; PPO-MC valid-generated-token whitening",
        episode_weighting="equal total generated-token weight per real episode",
        parameter_update_mode="rank-8 attention LoRA",
        provider="tinker",
        harness_sha256=file_hash(ROOT / "companion/calculator.py"),
        objectives_sha256=file_hash(ROOT / "companion/objectives.py"),
        binding=binding,
        ttl_seconds=604800,
        segment_max_updates=10,
        segment_max_seconds=43200,
        concurrency=1,
        cumulative_cap_usd=200,
        minimum_headroom_usd=25,
        retention="initial, scheduled milestones, terminal and latest; verify successor before retiring predecessor",
    )
    group = f"calc-v1-tinker-{phase}-{algorithm}-{digest([source, qualified, binding])[:10]}"
    plan["wandb"] = {
        "id": digest(plan)[:24],
        "name": logical_id,
        "group": group,
        "entity": "amulyap-stanford-university",
        "project": "agentic-rl-lab",
    }
    return {**plan, "protocol_sha256": digest(plan)}


def validate(plan, *, dispatch=False):
    expected = freeze(
        plan["algorithm"], plan["run_seed"], plan["phase"], source=plan["source"], binding=plan["binding"]
    )
    if digest(plan) != digest(expected):
        raise ValueError("Frozen condition or protocol hash differs from the declared recipe")
    if dispatch:
        from companion.hosted import check_source

        check_source(plan["source"])
        if not all(plan["binding"].values()):
            raise ValueError("A hosted run needs a frozen account, organization and project ID")
    return plan


def load_inputs(plan, data_dir, final_file, verifier):
    from companion.recipe import freeze as qualified_recipe

    fixture, cases = qualified_recipe(data_dir, verifier, plan["algorithm"])
    for key in read(CONFIG):
        if fixture[key] != plan[key]:
            raise ValueError(f"Qualified client, model, data or objective differs: {key}")
    final = read(final_file)
    if (
        digest(final) != plan["final_rows_sha256"]
        or [r["case_id"] for r in final] != plan["final_evaluation"]
    ):
        raise ValueError("Final panel content or order differs")
    return {**cases, **{row["case_id"]: row for row in final}}


def workload(plan):
    return {
        "logical_run_id": plan["logical_run_id"],
        "protocol_sha256": plan["protocol_sha256"],
        "schedule_sha256": plan["schedule_sha256"],
        "actor_updates": plan["target_updates"],
        "critic_updates": plan["target_updates"] if plan["algorithm"] == "ppo-mc" else 0,
        "training_episodes": sum(len(group) for group in plan["groups"]) * plan["attempts"],
        "development_episodes": len(plan["evaluation"]) * len(plan["evaluation_steps"]),
        "final_episodes": len(plan["final_evaluation"]) * len(plan["final_evaluation_steps"]),
        "hosted_binding_frozen": all(plan["binding"].values()),
        "dispatch_authorized": False,
        "dependencies": [
            "pinned CPU client and local renderer",
            "verified Calc-X inputs and final rows",
            "separate owner authorization and account review",
            "shared budget ledger",
        ],
        "max_updates_per_segment": plan["segment_max_updates"],
        "concurrency": plan["concurrency"],
    }
