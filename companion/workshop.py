"""Local planning and hosted calculator qualification. Run with --help for entry points."""

import argparse
import asyncio
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import httpx
import tinker
import torch

from companion import accounting, recovery, replay
from companion.calculator import calculator_workbench, play
from companion.hosted import MODEL, RANK, check_source, record, sampler, tokenizer, write
from companion.limits import calculator_limits, wait_for_receipt
from companion.objectives import Fragment, forward, fragments, update, value_data, values
from companion.recipe import freeze
from experiment.matched_contract import digest, file_hash, seed


def load(path):
    return json.loads(path.read_text())


def role_client(service, role, plan, emit):
    selected = plan["seeds"]["actor_optimizer" if role == "actor" else "critic_init"]
    client = wait_for_receipt(
        service.create_lora_training_client(
            base_model=MODEL,
            rank=RANK,
            seed=selected,
            train_attn=True,
            train_mlp=False,
            train_unembed=False,
            optimizer=tinker.types.AdamOptimizerConfig(),
            user_metadata={"role": role, "plan": digest(plan)},
        )
    )
    info = client.get_info()
    if (
        info.model_data.model_name != MODEL
        or info.is_lora is not True
        or info.lora_rank != RANK
        or info.optimizer_config.type != "adamw"
    ):
        raise ValueError("Hosted model identity differs")
    emit("trainer", role=role, info=info.model_dump(mode="json"))
    return client


def metadata(rest, path):
    run = tinker.types.ParsedCheckpointTinkerPath.from_tinker_path(path).training_run_id
    (item,) = [c for c in rest.list_checkpoints(run).result(timeout=120).checkpoints if c.tinker_path == path]
    return item


def save(client, rest, kind, role, step, plan, out, emit):
    name = f"{out.name}-{role}-{step}"
    meta = dict(plan=digest(plan), step=str(step), role=role)
    ttl = plan["ttl_seconds"]
    if kind == "external":
        future = client.save_weights_external(name, ttl_seconds=ttl)
    else:
        method = client.save_state if kind == "training" else client.save_weights_for_sampler
        future = method(name, ttl_seconds=ttl, user_metadata=meta)
    path = wait_for_receipt(future).path
    run = client.get_info().model_id
    segment = {"external": "external_weights", "training": "weights", "sampler": "sampler_weights"}[kind]
    if path != f"tinker://{run}/{segment}/{name}":
        raise ValueError("Checkpoint belongs to a different step or training run")
    item = metadata(rest, path)
    if (
        item.checkpoint_type != kind
        or item.public
        or item.base_model not in (MODEL, None)
        or not item.expires_at
        or not 0 < (item.expires_at - item.time).total_seconds() <= ttl + 1
        or item.expires_at <= datetime.now(UTC)
        or not 0 < (item.size_bytes or 0) <= 10**9
        or (kind != "external" and item.user_metadata != meta)
    ):
        raise ValueError("Checkpoint metadata, size or expiry outside the reservation")
    emit("checkpoint", role=role, step=step, checkpoint=item.model_dump(mode="json"))
    return item.model_dump(mode="json")


def export(rest, checkpoint, directory, emit):
    signed = rest.get_external_weights_urls(checkpoint["tinker_path"]).result(timeout=120)
    directory.mkdir(mode=0o700)
    inventory = {}
    total = 0
    for name, url in signed.urls.items():
        dest = (directory / name).resolve()
        if not dest.is_relative_to(directory.resolve()) or not url.startswith("https://"):
            raise ValueError("Unexpected export member")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", url, timeout=120) as response, dest.open("xb") as f:
            if response.status_code != 200:
                raise ValueError(f"Export readback HTTP {response.status_code}")
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > 10**9:
                    raise ValueError("Export exceeds byte reservation")
                f.write(chunk)
        inventory[name] = dict(bytes=dest.stat().st_size, sha256=file_hash(dest))
    if not any(n.endswith(".safetensors") for n in inventory) or not total:
        raise ValueError("Missing exported adapter weights")
    emit("export", checkpoint=checkpoint["tinker_path"], files=inventory)


async def collect(
    plan, cases, ids, repeats, stage, policy, sample_client, tok, verifier, emit, retained=None
):
    episodes = []
    async with calculator_workbench() as bench:
        for cid in ids:
            for attempt in range(repeats):
                # Both evaluations use identical seeds as well as identical question order.
                stream = seed(plan["seeds"]["actor_sampling"], stage if repeats > 1 else "eval", cid, attempt)
                identity = f"{stage}/{cid}/{attempt}"
                transcript = retained.get(identity) if retained else None
                client = (
                    replay.ReceiptSampler(sample_client, transcript, policy, emit)
                    if transcript
                    else sample_client
                )
                episode = await play(
                    tok, client, bench, policy, cases[cid], stage, attempt, stream, verifier, emit
                )
                if transcript:
                    client.verify(episode)
                episodes.append(episode)
    return episodes


def produce(service, rest, plan, cases, tok, verifier, out, emit):
    roles = {}
    states = {}
    start = 0
    if (out / "resume.json").exists():
        boundary = load(out / "resume.json")
        start, baseline, states = boundary["step"], boundary["baseline"], boundary["states"]
        probe_row = boundary["probe_row"]
        for role, saved in states.items():
            path = saved["tinker_path"]
            if (
                metadata(rest, path).model_dump(mode="json") != saved
                or saved["checkpoint_type"] != "training"
            ):
                raise ValueError("Recovery role state differs")
            roles[role] = wait_for_receipt(service.create_training_client_from_state_with_optimizer(path))
            emit("training_restored", role=role, step=start, path=path, model=roles[role].get_info().model_id)
    else:
        for role in ["actor", "critic"] if plan["algorithm"] == "ppo-mc" else ["actor"]:
            roles[role] = role_client(service, role, plan, emit)
    actor, critic = roles["actor"], roles.get("critic")
    if critic is not None and critic.get_info().model_id == actor.get_info().model_id:
        raise ValueError("Actor and critic share a training identity")
    steps = len(plan["groups"])
    partial_file = out / "partial-collection.json"
    partial = load(partial_file) if partial_file.exists() else None
    for step in range(start, steps + 1):
        retained = None
        if partial and step == start:
            snapshot = partial["snapshot"]
            if metadata(rest, snapshot["tinker_path"]).model_dump(mode="json") != snapshot:
                raise ValueError("Retained collection sampler metadata changed")
            retained = partial["episodes"]
            emit("checkpoint", role="actor", step=step, checkpoint=snapshot, reused=True)
        else:
            snapshot = save(actor, rest, "sampler", "actor", step, plan, out, emit)
        policy = snapshot["tinker_path"]
        if step == steps:
            break
        sampling = sampler(service, policy, out)
        if step == 0:
            evaluated = asyncio.run(
                collect(plan, cases, plan["evaluation"], 1, "baseline", policy, sampling, tok, verifier, emit)
            )
            baseline = {e.case_id: e.reward for e in evaluated}
        ids = plan["groups"][step]
        episodes = asyncio.run(
            collect(
                plan, cases, ids, 4, f"training-{step + 1}", policy, sampling, tok, verifier, emit, retained
            )
        )
        rows = fragments(episodes, policy, ids)

        def collection_event(event, **data):
            emit(event, collection=step + 1, **{"policy": policy, **data})

        update(actor, critic, rows, collection_event)
        for role, client in roles.items():
            states[role] = save(client, rest, "training", role, step + 1, plan, out, emit)
        probe_row = vars(rows[0])
        recovery.seal(out, plan, step + 1, baseline, states, probe_row)
    probe = None
    if critic is not None:
        r = Fragment(**probe_row)
        (prediction,) = values([r], forward(critic, value_data([r])))
        probe = dict(row=vars(r), values=prediction.tolist())
    exports = {
        role: save(client, rest, "external", role, steps, plan, out, emit) for role, client in roles.items()
    }
    handoff = dict(
        exports=exports,
        plan=digest(plan),
        producer=os.getpid(),
        snapshot=snapshot,
        states=states,
        baseline=baseline,
        probe=probe,
    )
    write(out / "handoff.json", handoff)
    write(out / "handoff.sha256.json", digest(handoff))
    for role, external in exports.items():
        export(rest, external, out / f"{role}-export", emit)


def recover_reload(parent, out, plan):
    """Keep verified producer evidence and finished evaluation cases; preserve the failed journal in place."""
    if (parent / "result.json").exists():
        raise ValueError("A completed evaluation already exists")
    if load(parent / "plan.json") != plan:
        raise ValueError("Recovery requires the original source-bound plan")
    h = load(parent / "handoff.json")
    if h["plan"] != digest(plan) or digest(h) != load(parent / "handoff.sha256.json"):
        raise ValueError("Missing or invalid completed producer handoff")
    completed = {}
    with (parent / "events.jsonl").open() as src, (out / "events.jsonl").open("x") as dest:
        for line in src:
            event = json.loads(line)
            if event["event"] == "terminal" and event["episode"].startswith("checkpoint-eval/"):
                cid = event["case_id"]
                if (
                    cid in completed
                    or cid not in plan["evaluation"]
                    or event["policy"] != h["snapshot"]["tinker_path"]
                    or event["reward"] not in (0, 1)
                ):
                    raise ValueError("Invalid prior evaluation receipt")
                completed[cid] = event["reward"]
            if event["event"] != "export":
                dest.write(line)
    for name in ("handoff.json", "handoff.sha256.json"):
        write(out / name, load(parent / name))
    write(
        out / "recovered.json",
        dict(parent=parent.name, journal_sha256=file_hash(parent / "events.jsonl"), scores=completed),
    )
    return len(plan["evaluation"]) - len(completed)


def evaluate(service, rest, plan, cases, tok, verifier, out, emit):
    h = load(out / "handoff.json")
    if (
        digest(h) != load(out / "handoff.sha256.json")
        or h["plan"] != digest(plan)
        or h["producer"] == os.getpid()
    ):
        raise ValueError("Expected a fresh interpreter and unchanged handoff")
    if (out / "recovered.json").exists():
        for role, external in h["exports"].items():
            export(rest, external, out / f"{role}-export", emit)
    for saved in [h["snapshot"], *h["states"].values()]:
        if metadata(rest, saved["tinker_path"]).model_dump(mode="json") != saved:
            raise ValueError("Independent checkpoint readback differs")
    if h["probe"]:
        path = h["states"]["critic"]["tinker_path"]
        critic = wait_for_receipt(service.create_training_client_from_state_with_optimizer(path))
        row = Fragment(**h["probe"]["row"])
        (pred,) = values([row], forward(critic, value_data([row])))
        torch.testing.assert_close(pred, torch.tensor(h["probe"]["values"]), rtol=1e-4, atol=1e-4)
        emit("critic_reload", path=path, values=pred.tolist(), model=critic.get_info().model_id)
    path = h["snapshot"]["tinker_path"]
    sample_client = sampler(service, path, out)
    after = load(out / "recovered.json")["scores"] if (out / "recovered.json").exists() else {}
    remaining = [cid for cid in plan["evaluation"] if cid not in after]
    episodes = asyncio.run(
        collect(plan, cases, remaining, 1, "checkpoint-eval", path, sample_client, tok, verifier, emit)
    )
    after.update({e.case_id: e.reward for e in episodes})
    before = h["baseline"]
    if set(before) != set(after) or len(after) != len(plan["evaluation"]):
        raise ValueError("Evaluation panels differ")
    with (out / "events.jsonl").open() as stream:
        events = [json.loads(line) for line in stream]
    steps = len(plan["groups"])
    calls = {
        role: sum(e["event"] == "optimizer_ack" and e["role"] == role for e in events)
        for role in ("actor", "critic")
    }
    if calls != {"actor": steps, "critic": steps * int(plan["algorithm"] == "ppo-mc")}:
        raise ValueError("Optimizer receipt count differs")
    episode_count = sum(e["event"] == "terminal" for e in events)
    if episode_count != 2 * len(plan["evaluation"]) + 4 * sum(map(len, plan["groups"])):
        raise ValueError("Episode count differs from the frozen recipe")
    write(
        out / "result.json",
        dict(
            kind=plan["kind"],
            algorithm=plan["algorithm"],
            plan=digest(plan),
            optimizer_calls=calls,
            baseline=before,
            reload=after,
            gains=[k for k in before if after[k] > before[k]],
            regressions=[k for k in before if after[k] < before[k]],
            evaluation_updates=0,
            policy=path,
            episodes=episode_count,
            process=os.getpid(),
        ),
    )


def caps(plan, reload):
    steps = len(plan["groups"])
    train = sum(map(len, plan["groups"])) * 4
    roles = 1 + (plan["algorithm"] == "ppo-mc")
    return dict(
        create_session=1,
        create_model=0 if reload else roles,
        load_weights=int(reload and roles == 2),
        asample=3 * (len(plan["evaluation"]) + (0 if reload else train)),
        create_sampling_session=1 if reload else steps,
        join_sampling_session=1 if reload else steps,
        optim_step=0 if reload else roles * steps,
        forward_backward=(2 if roles == 2 else 0) if reload else train * 3 * 3 * (2 * roles - 1) + 2,
        save_weights=0 if reload else roles * steps,
        save_weights_for_sampler=0 if reload else steps + 1,
        save_weights_external=0 if reload else roles,
        copy_weights=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run", "reload", "recover-reload", "recover-training"])
    parser.add_argument("--algorithm", choices=["grpo", "ppo-mc"], required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--verifier", type=Path, default=Path(__file__).with_name("eval_utils.py"))
    parser.add_argument("--plans", type=Path, required=True, help="Frozen plan JSON")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--attempt", type=Path, help="Existing attempt directory for independent reload")
    parser.add_argument(
        "--replay-repair",
        action="store_true",
        help="Audit a source repair by replaying every completed episode before restoring",
    )
    args = parser.parse_args()
    if args.replay_repair and args.action != "recover-training":
        parser.error("--replay-repair requires recover-training")
    verifier = args.verifier.resolve()
    plan, cases = freeze(args.data, verifier, args.algorithm, args.diagnostic)
    if args.action == "plan":
        check_source(plan["source"])
        write(args.plans, plan)
        print(
            f"{plan['kind']} {args.algorithm}: {len(plan['evaluation'])} evaluation cases, "
            f"{len(plan['groups'])} training collections, plan {digest(plan)}"
        )
        return
    check_source(plan["source"])
    if load(args.plans) != plan or os.getenv("TINKER_BASE_URL"):
        raise ValueError("Frozen plan or provider endpoint differs")
    tok = tokenizer()
    if [tok.encode(k, add_special_tokens=False) for k in ("1", "0")] != [[16], [15]]:
        raise ValueError("Critic readout token identity differs")
    is_reload = args.action in ("reload", "recover-reload")
    start_step = 0
    if args.action == "reload":
        if args.attempt is None:
            parser.error("reload requires --attempt")
        out = args.attempt.resolve()
    else:
        if bool(args.attempt) != args.action.startswith("recover-"):
            parser.error("recovery requires the prior --attempt; run allocates a new directory")
        out = args.plans.resolve().parent / uuid4().hex
        out.mkdir(mode=0o700)
        write(out / "plan.json", plan)
        print(f"Attempt {out}", flush=True)
        remaining = recover_reload(args.attempt.resolve(), out, plan) if is_reload else None
        if args.action == "recover-training":
            prior = args.attempt.resolve()
            repair = (
                asyncio.run(replay.verify_repair(prior, plan, cases, tok, verifier))
                if args.replay_repair
                else None
            )
            start_step = recovery.recover(prior, out, plan, repair)
        accounting.reserve(out.name, digest(plan), plan, remaining_eval=remaining, start_step=start_step)
    deadline = accounting.begin_phase(out.name, digest(plan), "reload" if is_reload else "run")
    limits = caps(plan, is_reload)
    if start_step:
        roles = 1 + (plan["algorithm"] == "ppo-mc")
        limits.update(
            create_model=0,
            load_weights=roles,
            optim_step=roles * (len(plan["groups"]) - start_step),
            asample=12 * sum(map(len, plan["groups"][start_step:])),
        )
    if is_reload and (out / "recovered.json").exists():
        limits["asample"] = 3 * (len(plan["evaluation"]) - len(load(out / "recovered.json")["scores"]))

    def emit(event, **data):
        record(out, event, phase=args.action, utc=datetime.now(UTC).isoformat(), **data)

    with (
        calculator_limits(limits, deadline, emit),
        tinker.ServiceClient(
            user_metadata={"attempt": out.name, "plan": digest(plan), "phase": args.action}
        ) as service,
    ):
        rest = service.create_rest_client()
        account = rest.whoami().result(timeout=120).org_urn
        accounting.check_account(out.name, account)
        available = rest.get_server_capabilities().result(timeout=120).supported_models
        if MODEL not in {
            m.model_name for m in available if m.trainable is not False and m.sampleable is not False
        }:
            raise ValueError("Model unavailable to this account")
        (evaluate if is_reload else produce)(service, rest, plan, cases, tok, verifier, out, emit)
    emit("session_closed", status="success")
    if not is_reload:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "companion.workshop",
                "reload",
                "--algorithm",
                args.algorithm,
                "--data",
                str(args.data),
                "--verifier",
                str(verifier),
                "--plans",
                str(args.plans),
                "--attempt",
                str(out),
                *(["--diagnostic"] if args.diagnostic else []),
            ],
            check=True,
        )
    else:
        print((out / "result.json").read_text())


if __name__ == "__main__":
    main()
