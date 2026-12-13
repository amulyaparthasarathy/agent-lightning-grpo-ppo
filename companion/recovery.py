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


def recover(parent, out, plan):
    if (parent / "handoff.json").exists():
        raise ValueError("Producer completed; use its evaluation handoff")
    if json.loads((parent / "plan.json").read_text()) != plan:
        raise ValueError("Training recovery requires the original plan and source")
    boundaries = sorted(parent.glob("step-*.json"))
    if not boundaries:
        raise ValueError("No complete collection with every required training-state checkpoint")
    saved = json.loads(boundaries[-1].read_text())
    data = saved["data"]
    if saved["digest"] != digest(data) or data["plan"] != digest(plan):
        raise ValueError("Training-state boundary identity differs")
    with (parent / "events.jsonl").open("rb") as src:
        prefix = src.read(data["journal_bytes"])
        if hashlib.sha256(prefix).hexdigest() != data["journal_sha256"]:
            raise ValueError("Training journal prefix differs")
        for raw in src:
            e = json.loads(raw)
            if e["event"] == "optimizer_ack" or (e["event"] == "http_submit" and e["route"] == "optim_step"):
                raise ValueError(
                    "Later optimizer submission exists; reconcile the newer state before recovery"
                )
    with (out / "events.jsonl").open("xb") as dest:
        dest.write(prefix)
    write(out / "resume.json", data)
    write(out / boundaries[-1].name, saved)
    return data["step"]
