"""Seal complete role-state boundaries and import the last safe one into a fresh attempt."""

import hashlib
import json

from companion.hosted import write
from experiment.matched_contract import digest, file_hash


def seal(out, plan, step, baseline, states, probe_row):
    journal = out / "events.jsonl"
    data = dict(
        plan=digest(plan),
        step=step,
        baseline=baseline,
        states=states,
        probe_row=probe_row,
        journal_bytes=journal.stat().st_size,
        journal_sha256=file_hash(journal),
    )
    write(out / f"step-{step}.json", dict(data=data, digest=digest(data)))


def recover(parent, out, plan, repair=None):
    if (parent / "handoff.json").exists():
        raise ValueError("Producer completed; use its evaluation handoff")
    original = json.loads((parent / "plan.json").read_text())
    if repair is not None and (
        repair["original_plan"] != digest(original)
        or repair["replacement_plan"] != digest(plan)
        or repair["journal_sha256"] != file_hash(parent / "events.jsonl")
        or {**original, "source": plan["source"]} != plan
    ):
        raise ValueError("Invalid source-repair evidence")
    if original != plan and repair is None:
        raise ValueError("Training recovery requires the original plan and source")
    boundaries = sorted(parent.glob("step-*.json"))
    if not boundaries:
        raise ValueError("No complete collection with every required training-state checkpoint")
    saved = json.loads(boundaries[-1].read_text())
    data = saved["data"]
    if saved["digest"] != digest(data) or data["plan"] != digest(original):
        raise ValueError("Training-state boundary identity differs")
    with (parent / "events.jsonl").open("rb") as src:
        prefix = src.read(data["journal_bytes"])
        if hashlib.sha256(prefix).hexdigest() != data["journal_sha256"]:
            raise ValueError("Training journal prefix differs")
        tail = [json.loads(raw) for raw in src]
        for e in tail:
            if e["event"] == "optimizer_ack" or (e["event"] == "http_submit" and e["route"] == "optim_step"):
                raise ValueError(
                    "Later optimizer submission exists; reconcile the newer state before recovery"
                )
    with (out / "events.jsonl").open("xb") as dest:
        dest.write(prefix)
    if repair:
        from companion.replay import transcripts

        if any(e["event"] == "http_unresolved" for e in tail):
            raise ValueError("Unresolved submission in partial collection")
        accepted = transcripts(tail)
        if accepted:
            (snapshot,) = [
                e["checkpoint"]
                for e in tail
                if e["event"] == "checkpoint"
                and e["step"] == data["step"]
                and e["checkpoint"]["checkpoint_type"] == "sampler"
            ]
            if any(
                t["sample"]["policy"] != snapshot["tinker_path"]
                for ep in accepted.values()
                for t in ep["turns"]
            ):
                raise ValueError("Retained collection uses a different sampler")
            write(out / "partial-collection.json", dict(snapshot=snapshot, episodes=accepted))
        write(out / "source-repair.json", repair)
        data = {**data, "plan": digest(plan)}
        saved = dict(data=data, digest=digest(data))
    write(out / "resume.json", data)
    write(out / boundaries[-1].name, saved)
    return data["step"]
