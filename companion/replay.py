"""Replay accepted samples only when the policy, rendered prefix and sampling settings match."""

from types import SimpleNamespace


class ReceiptSampler:
    def __init__(self, live, transcript, policy, emit):
        self.live = live
        self.transcript = transcript
        self.policy = policy
        self.emit = emit
        self.index = 0

    async def sample(self, prompt, *, num_samples, sampling_params):
        turns = self.transcript["turns"]
        if self.index == len(turns):
            if self.transcript["terminal"] is not None or self.live is None:
                raise ValueError("Replay requested an unrecorded continuation")
            return await self.live.sample(prompt, num_samples=num_samples, sampling_params=sampling_params)
        turn = turns[self.index]
        sample = turn["sample"]
        if (
            num_samples != 1
            or sample["policy"] != self.policy
            or sample["prompt"] != prompt.to_ints()
            or turn["params"] != sampling_params.model_dump(mode="json")
        ):
            raise ValueError("Accepted sample belongs to a different policy, prompt or seed")
        self.index += 1
        self.emit("sample_reused", sequence=sample["sequence_id"], turn=self.index - 1)
        return SimpleNamespace(
            sequences=[
                SimpleNamespace(
                    sequence_id=sample["sequence_id"],
                    tokens=sample["tokens"],
                    logprobs=sample["logprobs"],
                    stop_reason=sample["stop"],
                )
            ]
        )

    def verify(self, episode):
        if self.index != len(self.transcript["turns"]):
            raise ValueError("Episode omitted a retained sampled turn")
        terminal = self.transcript["terminal"]
        if terminal is not None and (episode.episode_id, episode.reward) != (
            terminal["episode"],
            terminal["reward"],
        ):
            raise ValueError("Replayed terminal episode or verifier result differs")


def transcripts(events):
    episodes = {}
    requests = {}
    for e in events:
        kind = e["event"]
        if kind == "sample_requested":
            key = e["episode"], e["turn"]
            if key in requests:
                raise ValueError("Duplicate sample request")
            requests[key] = e
        elif kind == "sample_received":
            key = e["episode"], e["turn"]
            request = requests.pop(key)
            sample = e["sample"]
            ep = episodes.setdefault(e["episode"], {"turns": [], "terminal": None})
            if (
                len(ep["turns"]) != e["turn"]
                or request["policy"] != sample["policy"]
                or request["prompt"] != sample["prompt"]
                or ep["terminal"] is not None
            ):
                raise ValueError("Recorded sample does not match its request")
            ep["turns"].append({"params": request["params"], "sample": sample})
        elif kind == "terminal":
            ep = episodes[e["episode"]]
            if ep["terminal"] is not None:
                raise ValueError("Duplicate terminal receipt")
            ep["terminal"] = e
    if requests:
        raise ValueError("Unresolved sampling request requires reconciliation")
    return episodes


async def verify_repair(parent, plan, cases, tok, verifier):
    """Check the inherited contract and run each completed episode without a live sampler."""
    import json
    import subprocess
    from companion.calculator import calculator_workbench, play
    from companion.hosted import ROOT
    from experiment.matched_contract import digest, file_hash, seed

    original = json.loads((parent / "plan.json").read_text())
    if {**original, "source": plan["source"]} != plan:
        raise ValueError("Repair changed frozen settings beyond the Git revision")
    subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            original["source"],
            plan["source"],
            "--",
            "companion/objectives.py",
            "companion/recipe.py",
            "companion/grpo.py",
            "companion/hosted.py",
            "companion/eval_utils.py",
            "experiment/matched_contract.py",
            "uv.lock",
        ],
        cwd=ROOT,
        check=True,
    )
    journal = parent / "events.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    episodes = transcripts(events)
    observations = {}
    for e in events:
        if e["event"] == "agent_message":
            observations.setdefault(e["episode"], []).append((e["message"]["type"], e["message"]["content"]))
    count = 0
    async with calculator_workbench() as bench:
        for identity, transcript in episodes.items():
            term = transcript["terminal"]
            if term is None:
                continue
            stage, case, attempt = identity.split("/")
            stream = seed(
                plan["seeds"]["actor_sampling"],
                stage if stage.startswith("training-") else "eval",
                case,
                int(attempt),
            )
            received = []

            def emit(kind, **data):
                if kind == "agent_message":
                    received.append((data["message"]["type"], data["message"]["content"]))
                if kind == "terminal" and (data["raw"], data["answer"]) != (term["raw"], term["answer"]):
                    raise ValueError("Repaired harness changed the terminal answer")

            policy = term["policy"]
            client = ReceiptSampler(None, transcript, policy, emit)
            ep = await play(
                tok, client, bench, policy, cases[case], stage, int(attempt), stream, verifier, emit
            )
            client.verify(ep)
            if received != observations[identity]:
                raise ValueError("Repaired harness changed a recorded agent message or tool observation")
            count += 1
    return dict(
        original_plan=digest(original),
        replacement_plan=digest(plan),
        journal_sha256=file_hash(journal),
        completed_replayed=count,
        original_source=original["source"],
        replacement_source=plan["source"],
    )
