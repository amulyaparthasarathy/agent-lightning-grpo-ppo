"""Freeze source, public inputs, operation limits and the Modal calculator question groups."""

import importlib.metadata
import json
import subprocess

import pyarrow.parquet as pq

from companion.hosted import MODEL, RANK, RENDERER, ROOT
from companion.calculator import VERIFIER
from companion.objectives import optimizer
from experiment.matched_contract import ALGORITHMS, digest, file_hash, streams
from experiment.reader_assets import verify_data

# Case order from the GRPO collection manifests at the December Modal qualification.
# PPO used the same groups. Asynchronous completion swapped two rows in collection 2.
GROUPS = [
    [
        "ape210k__00444672",
        "aqua_rat__g5QXn1BLZKvpON3Z",
        "math_qa__i8PbfIcNK6z6WGz0",
        "ape210k__00402088",
        "aqua_rat__db1jTFSZ7XMnFGfd",
        "aqua_rat__LHIlgV49XIatPJ45",
        "ape210k__00626999",
        "aqua_rat__7Pyp9JMh43nVgiGX",
    ],
    [
        "ape210k__00198485",
        "aqua_rat__xDKNSZQpBGK5Zczh",
        "ape210k__00892497",
        "ape210k__01183757",
        "ape210k__01021681",
        "ape210k__00455044",
        "math_qa__jNzkTvlSAM0PYRdD",
        "math_qa__NYuzfi1gryJN5xna",
    ],
]


def freeze(directory, verifier, algorithm, diagnostic=False):
    manifest = verify_data(directory)
    lock = json.loads((ROOT / "experiment/matched_data_lock.json").read_text())["files"]
    for name in ("train_main.parquet", "eval_main.parquet"):
        if manifest["files"][name]["case_ids"] != lock[name]["case_ids"]:
            raise ValueError(f"Ordered panel differs: {name}")
    train, evaluation = [
        pq.read_table(directory / f"{split}_main.parquet").to_pylist() for split in ("train", "eval")
    ]
    if digest([train, evaluation]) != CONTENT:
        raise ValueError("Frozen questions or results differ")
    if file_hash(verifier) != VERIFIER:
        raise ValueError("Unexpected verifier source")
    plan = dict(
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        model=MODEL,
        renderer=RENDERER,
        sdk="0.40.1",
        algorithm=algorithm,
        client_versions={
            k: importlib.metadata.version(k)
            for k in (
                "torch",
                "transformers",
                "tinker",
                "sympy",
                "tokenizers",
                "autogen-agentchat",
                "autogen-ext",
                "mcp-server-calculator",
            )
        },
        renderer_options={"thinking": False, "generation_prompt": True, "stop_token": 248046},
        seed_rule="seed(actor_sampling, stage or eval, case_id, attempt), then seed(stream, turn_index)",
        kind="feasibility" if diagnostic else "workshop",
        rank=RANK,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
        data_sha256=CONTENT,
        verifier_sha256=VERIFIER,
        run_seed=9001,
        seeds=streams(9001, ALGORITHMS[algorithm == "ppo-mc"]),
        groups=[GROUPS[0][:1]] if diagnostic else GROUPS,
        evaluation=[c["case_id"] for c in (evaluation[:2] if diagnostic else evaluation)],
        attempts=4,
        temperatures=dict(train=1.0, evaluation=0.0),
        max_prompt=2048,
        max_tokens=1024,
        tool_iterations=2,
        max_turns=3,
        top_p=1.0,
        top_k=-1,
        actor_optimizer=optimizer("actor").model_dump(),
        critic_optimizer=optimizer("critic").model_dump() if algorithm == "ppo-mc" else None,
        actor_clip=[0.8, 1.3, 3.0],
        value_clip=0.5,
        critic_targets=[16, 15],
        ttl_seconds=21600,
    )
    return plan, {c["case_id"]: c for c in train + evaluation}


CONTENT = "ec318ab6fcd9166b219ee8791e99fd09f298c4d11a2a6a0ccef6bbb72155ddd5"
