"""Join a sampled episode, its loss rows, update receipts and paired evaluation."""

import argparse
import json
import math
from pathlib import Path


def inspect(directory, episode=None):
    plan = json.loads((directory / "plan.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    with (directory / "events.jsonl").open() as stream:
        events = [json.loads(line) for line in stream]
    rows = [e for e in events if e["event"] == "training_row"]
    observations = [
        e
        for e in events
        if e["event"] == "agent_message"
        and e["message"]["type"] == "ToolCallExecutionEvent"
        and e["episode"].startswith("training-")
    ]
    if episode is None:
        episode = observations[0]["episode"] if observations else rows[0]["episode"]
    rows = [r for r in rows if r["episode"] == episode]
    (terminal,) = [e for e in events if e["event"] == "terminal" and e["episode"] == episode]
    received = [e["sample"] for e in events if e["event"] == "sample_received" and e["episode"] == episode]
    step = rows[0]["collection"]
    share = 0.0
    summary = []
    for r, turn in zip(rows, received, strict=True):
        if (
            turn["sequence_id"] != r["sequence"]
            or r["policy"] != terminal["policy"]
            or r["targets"][r["start"] :] != turn["tokens"]
        ):
            raise ValueError("Trace and training row differ")
        share += len(turn["tokens"]) * r["weight"]
        summary.append(
            dict(
                context_targets=r["start"],
                generated=len(turn["tokens"]),
                token_weight=r["weight"],
                first_sample_logp=turn["logprobs"][0],
                first_old_logp=r["old_logprobs"][0],
                first_advantage=r["advantages"][0],
                first_old_value=r["old_values"][0] if r["old_values"] else None,
            )
        )
    if not math.isclose(share, 1 / (plan["attempts"] * len(plan["groups"][step - 1]))):
        raise ValueError("Episode mass differs from its collection share")
    (fresh,) = [
        e
        for e in events
        if e["event"] == "checkpoint"
        and e["step"] == step
        and e["checkpoint"]["checkpoint_type"] == "sampler"
    ]
    return dict(
        episode=episode,
        observations=[e["message"]["content"] for e in observations if e["episode"] == episode],
        answer=terminal["answer"],
        reward=terminal["reward"],
        rows=summary,
        total_weight=share,
        collection=step,
        updates=[e["role"] for e in events if e["event"] == "optimizer_ack" and e["collection"] == step],
        next_sampler=fresh["checkpoint"]["tinker_path"],
        evaluated_policy=result["policy"],
        gains=len(result["gains"]),
        regressions=len(result["regressions"]),
        baseline_correct=sum(result["baseline"].values()),
        reload_correct=sum(result["reload"].values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attempt", type=Path)
    p.add_argument("--episode")
    a = p.parse_args()
    print(json.dumps(inspect(a.attempt, a.episode), indent=2))
