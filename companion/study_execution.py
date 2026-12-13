"""Serial execution of a frozen learning run. Every invocation is a bounded, separately reserved segment."""

import asyncio
import fcntl
import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

from experiment.matched_contract import digest

VERIFIER = Path(__file__).with_name("eval_utils.py")


def load(path):
    return json.loads(path.read_bytes())


def _sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(path, data):
    """Atomically publish immutable evidence, even across a process or host interruption."""
    tmp = path.parent / (".pending-" + uuid4().hex)
    try:
        with tmp.open("x") as file:
            json.dump(data, file, sort_keys=True, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.link(tmp, path)
        _sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _utc():
    return datetime.now(UTC).isoformat()


def _process():
    # PID reuse across days/boots does not turn an independent evaluation into its producer.
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    start_ticks = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
    return f"{boot}/{os.getpid()}/{start_ticks}"


@contextmanager
def _writer(run):
    run.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (run / ".writer").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Journal:
    def __init__(self, out, plan, segment_id):
        self.path = out / "events.jsonl"
        self.identity = {
            "logical_run_id": plan["logical_run_id"],
            "plan": plan["protocol_sha256"],
            "execution_attempt": out.name,
            "segment_id": segment_id,
            "pid": os.getpid(),
        }
        self.sha = hashlib.sha256()
        self.size = 0
        self.lock = Lock()

    def __call__(self, event, **fields):
        line = (
            json.dumps(
                dict(event=event, utc=_utc(), **fields, **self.identity),
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode()
        with self.lock, self.path.open("ab") as out:
            out.write(line)
            out.flush()
            os.fsync(out.fileno())
            self.sha.update(line)
            self.size += len(line)

    def seal(self):
        return {
            "attempt": self.identity["execution_attempt"],
            "segment_id": self.identity["segment_id"],
            "journal_bytes": self.size,
            "journal_sha256": self.sha.hexdigest(),
        }


def _verify_prefix(run, data):
    sha = hashlib.sha256()
    remaining = data["journal_bytes"]
    if remaining <= 0:
        raise ValueError("Missing sealed journal")
    checkpoints, updates, scores = {}, [], {}
    with (run / "attempts" / data["attempt"] / "events.jsonl").open("rb") as src:
        while remaining:
            line = src.readline(remaining)
            if not line.endswith(b"\n"):
                raise ValueError("Incomplete sealed journal")
            sha.update(line)
            remaining -= len(line)
            if line.startswith(
                (b'{"event":"optimizer_ack",', b'{"event":"checkpoint",', b'{"event":"evaluated_case",')
            ):
                e = json.loads(line)
                if e["execution_attempt"] != data["attempt"] or e["plan"] != data["plan"]:
                    raise ValueError("Sealed receipt has a different attempt or protocol")
                if e["event"] == "evaluated_case":
                    if (
                        e["policy"] != data["policy"]
                        or e["panel"] != data["panel"]
                        or e["step"] != data["step"]
                        or e["case_id"] in scores
                    ):
                        raise ValueError("Evaluation receipt has a different policy, panel or duplicate case")
                    scores[e["case_id"]] = e["reward"]
                if e["event"] == "optimizer_ack":
                    if "scores" in data:
                        raise ValueError("Evaluation journal contains optimizer activity")
                    if e["collection"] == data["step"]:
                        updates.append(e["role"])
                if e["event"] == "checkpoint" and e["step"] == data["step"]:
                    key = (e["role"], e["checkpoint"]["checkpoint_type"])
                    if key in checkpoints:
                        raise ValueError("Ambiguous checkpoint receipt")
                    checkpoints[key] = e["checkpoint"]
    if sha.hexdigest() != data["journal_sha256"]:
        raise ValueError("Sealed journal hash differs")
    if "scores" in data and data["scores"] != scores:
        raise ValueError("Evaluation scores differ from local case receipts")
    if "states" in data:
        expected = {(r, "training"): item for r, item in data["states"].items()}
        expected["actor", "sampler"] = data["snapshot"]
        order = (["critic"] if "critic" in data["states"] else []) + ["actor"]
        if checkpoints != expected or updates != (order if data["step"] else []):
            raise ValueError("Sealed role checkpoints or ordered optimizer receipts differ")


def _roles(plan):
    return ["actor", "critic"] if plan["algorithm"] == "ppo-mc" else ["actor"]


def _boundaries(plan, run):
    found = {}
    previous = None
    files = list((run / "boundaries").glob("step-*.json"))
    for step in range(len(files)):
        path = run / "boundaries" / f"step-{step}.json"
        if not path.exists():
            raise ValueError("Gap or invalid name in frozen run boundaries")
        seal = load(path)
        b = seal["data"]
        if (
            digest(b) != seal["digest"]
            or b["plan"] != plan["protocol_sha256"]
            or b["previous"] != previous
            or b["step"] != step
            or step > plan["target_updates"]
            or b["schedule_sha256"] != plan["schedule_sha256"]
            or set(b["states"]) != set(_roles(plan))
        ):
            raise ValueError("Boundary chain, schedule or role set differs")
        for role, kind, item in [
            ("actor", "sampler", b["snapshot"]),
            *((r, "training", s) for r, s in b["states"].items()),
        ]:
            if item["checkpoint_type"] != kind or item["user_metadata"] != {
                "plan": digest(plan),
                "step": str(step),
                "role": role,
            }:
                raise ValueError("Checkpoint role, protocol or step differs")
        previous = seal["digest"]
        found[step] = b
    return found


def _evaluations(plan, run, boundaries):
    results = {}
    for path in (run / "evaluations").glob("*.json"):
        result = load(path)
        panel, step = result["panel"], result["step"]
        ids = plan["evaluation"] if panel == "development" else plan["final_evaluation"]
        allowed = plan["evaluation_steps"] if panel == "development" else plan["final_evaluation_steps"]
        if (
            panel not in ("development", "final")
            or step not in allowed
            or step not in boundaries
            or path.name != f"{panel}-{step}.json"
            or result["plan"] != plan["protocol_sha256"]
            or result["digest"] != digest({k: v for k, v in result.items() if k != "digest"})
            or result["policy"] != boundaries[step]["snapshot"]["tinker_path"]
            or result["process"] == boundaries[step]["process"]
            or result["evaluation_updates"] != 0
            or set(result["scores"]) != set(ids)
            or any(v not in (0, 1) for v in result["scores"].values())
        ):
            raise ValueError("Evaluation receipt differs from frozen panel or sampler")
        _verify_prefix(run, result)
        results[(panel, step)] = result
    return results


def _attempts(plan, run):
    found = []
    for path in (run / "attempts").glob("*/attempt.json"):
        item = load(path)
        if item["plan"] != plan["protocol_sha256"] or path.parent.name != item["attempt"]:
            raise ValueError("Attempt identity differs from frozen run")
        found.append(item)
    found.sort(key=lambda r: r["segment_id"])
    if [item["segment_id"] for item in found] != list(range(1, len(found) + 1)):
        raise ValueError("Missing execution attempt")
    return found


def _tail(plan, run, attempts, latest):
    """Decode only the unsealed tail. Completed updates cannot be played a second time."""
    events = []
    for attempt in attempts:
        first = latest["segment_id"] if latest else 1
        if attempt["segment_id"] < first:
            continue
        path = run / "attempts" / attempt["attempt"] / "events.jsonl"
        if not path.exists():
            continue
        with path.open("rb") as journal:
            if latest and attempt["segment_id"] == first:
                journal.seek(latest["journal_bytes"])
            for line in journal:
                e = json.loads(line)
                if (
                    e["plan"] != plan["protocol_sha256"]
                    or e["execution_attempt"] != attempt["attempt"]
                    or e["segment_id"] != attempt["segment_id"]
                ):
                    raise ValueError("Journal entry identity differs")
                events.append(e)
    return events


def _inspect_tail(events):
    from companion.replay import transcripts

    pending = set()
    for e in events:
        k = e["event"]
        if e.get("route") == "delete_checkpoint":
            # The account ledger persisted the path before submission. Only absence on an
            # owned provider readback can clear it, including an interrupted/unknown DELETE.
            continue
        if k in ("http_submit", "http_accept", "http_unresolved"):
            op = (e["execution_attempt"], e["route"], e["fingerprint"])
            if k == "http_submit":
                pending.add(op)
            elif k == "http_accept":
                pending.remove(op)
            else:
                raise ValueError("Unresolved HTTP submission requires provider reconciliation")
        if k in ("optimizer_intent", "optimizer_ack") or (k == "http_submit" and e["route"] == "optim_step"):
            raise ValueError("Optimizer submission beyond last sealed boundary requires reconciliation")
    if pending:
        raise ValueError("Interrupted HTTP submission requires provider reconciliation")
    return transcripts(events)


def status(plan, run_dir):
    run = Path(run_dir)
    if (run / "plan.json").exists() and load(run / "plan.json") != plan:
        raise ValueError("Run directory belongs to a different frozen condition")
    b = _boundaries(plan, run)
    latest_step = max(b, default=None)
    latest = b.get(latest_step)
    evals = _evaluations(plan, run, b)
    attempts = _attempts(plan, run)
    if latest:
        _verify_prefix(run, latest)
    blocked, accepted = None, {}
    try:
        accepted = _inspect_tail(_tail(plan, run, attempts, latest))
    except ValueError as exc:
        blocked = str(exc)
    due = [s for s in plan["evaluation_steps"] if s in b and ("development", s) not in evals]
    training_done = latest_step == plan["target_updates"]
    evaluation_done = (
        training_done and not due and all(("final", s) in evals for s in plan["final_evaluation_steps"])
    )
    previous = None
    if attempts:
        outcome = run / "attempts" / attempts[-1]["attempt"] / "outcome.json"
        previous = load(outcome)["state"] if outcome.exists() else "interrupted_or_active"
    return {
        "plan": plan["protocol_sha256"],
        "logical_run_id": plan["logical_run_id"],
        "step": latest_step,
        "training_complete": training_done,
        "evaluation_complete": evaluation_done,
        "due_development": due,
        "evaluations": sorted(f"{p}-{s}" for p, s in evals),
        "last_attempt": previous,
        "reconciliation_required": blocked,
        "attempts": len(attempts),
        "accepted_tail_samples": sum(len(t["turns"]) for t in accepted.values()),
    }


def _readback(rest, saved):
    from companion.workshop import metadata

    item = metadata(rest, saved["tinker_path"])
    if item.model_dump(mode="json") != saved or not item.expires_at or item.expires_at <= datetime.now(UTC):
        raise ValueError("Checkpoint expired or differs from frozen readback")


def _capture(rest, plan, out, roles, step, journal, previous, run):
    from companion.workshop import save

    states = {r: save(c, rest, "training", r, step, plan, out, journal) for r, c in roles.items()}
    snapshot = save(roles["actor"], rest, "sampler", "actor", step, plan, out, journal)
    b = dict(
        plan=plan["protocol_sha256"],
        step=step,
        schedule_sha256=plan["schedule_sha256"],
        states=states,
        snapshot=snapshot,
        previous=digest(previous) if previous else None,
        process=_process(),
        **journal.seal(),
    )
    _publish(run / "boundaries" / f"step-{step}.json", {"data": b, "digest": digest(b)})
    return b


def _restore(service, rest, plan, latest, journal):
    from companion.limits import wait_for_receipt
    from companion.workshop import role_client

    if latest is None:
        roles = {r: role_client(service, r, plan, journal) for r in _roles(plan)}
    else:
        roles = {}
        for role, state in latest["states"].items():
            _readback(rest, state)
            path = state["tinker_path"]
            c = wait_for_receipt(service.create_training_client_from_state_with_optimizer(path))
            info = c.get_info()
            if (
                info.model_data.model_name != plan["model"]
                or info.is_lora is not True
                or info.lora_rank != plan["rank"]
                or info.optimizer_config.type != "adamw"
            ):
                raise ValueError("Restored role model, adapter or optimizer differs")
            journal("training_restored", role=role, step=latest["step"], path=path, model=info.model_id)
            roles[role] = c
    if len({c.get_info().model_id for c in roles.values()}) != len(roles):
        raise ValueError("Restored actor and critic share a model identity")
    return roles


def _episodes(service, rest, plan, cases, tok, verifier, out, journal, latest, panel, step, retained):
    from companion.hosted import sampler
    from companion.workshop import collect

    snapshot = latest["snapshot"]
    _readback(rest, snapshot)
    policy = snapshot["tinker_path"]
    sample_client = sampler(service, policy, out, emit=journal)
    stage = f"{panel}-{step}"
    ids, repeats = (
        (plan["groups"][step - 1], plan["attempts"])
        if panel == "training"
        else (plan["evaluation"] if panel == "development" else plan["final_evaluation"], 1)
    )
    # A replay reconstructs the complete Episode for the loss. Keep original durable receipts once.
    stage_retained = {k: v for k, v in retained.items() if k.startswith(stage + "/")}
    allowed = {f"{stage}/{cid}/{a}" for cid in ids for a in range(repeats)}
    if not stage_retained.keys() <= allowed:
        raise ValueError("Accepted sample outside frozen schedule")

    def emit(event, **data):
        old = stage_retained.get(data.get("episode"))
        if old:
            if event in ("sample_requested", "sample_received") and data["turn"] < len(old["turns"]):
                return
            if event in ("terminal", "agent_message") and old["terminal"] is not None:
                return
        journal(event, **data)

    return asyncio.run(
        collect(plan, cases, ids, repeats, stage, policy, sample_client, tok, verifier, emit, stage_retained)
    )


def _perform(
    service, rest, plan, cases, tok, verifier, run, out, journal, b, retained, action, until, panel, step
):
    from companion import study_accounting as account
    from companion.objectives import fragments, update

    if action == "evaluate":
        latest = b[step]
        episodes = _episodes(
            service, rest, plan, cases, tok, verifier, out, journal, latest, panel, step, retained
        )
        for episode in episodes:
            journal(
                "evaluated_case",
                panel=panel,
                step=step,
                case_id=episode.case_id,
                reward=episode.reward,
                policy=latest["snapshot"]["tinker_path"],
            )
        result = dict(
            plan=plan["protocol_sha256"],
            panel=panel,
            step=step,
            scores={e.case_id: e.reward for e in episodes},
            evaluation_updates=0,
            policy=latest["snapshot"]["tinker_path"],
            process=_process(),
            **journal.seal(),
        )
        _publish(run / "evaluations" / f"{panel}-{step}.json", {**result, "digest": digest(result)})
        return "evaluation_completed"
    latest = b[max(b)] if b else None
    roles = _restore(service, rest, plan, latest, journal)
    if latest is None:
        _capture(rest, plan, out, roles, 0, journal, None, run)
        return "paused"
    for n in range(latest["step"] + 1, until + 1):
        episodes = _episodes(
            service, rest, plan, cases, tok, verifier, out, journal, latest, "training", n, retained
        )
        policy = latest["snapshot"]["tinker_path"]
        rows = fragments(episodes, policy, plan["groups"][n - 1])

        def emit(event, collection=n, policy=policy, **fields):
            journal(event, collection=collection, policy=policy, **fields)

        update(roles["actor"], roles.get("critic"), rows, emit, study_diagnostics=True)
        successor = _capture(rest, plan, out, roles, n, journal, latest, run)
        account.rotate(rest, plan, out.name, latest, successor)
        latest = successor
    return "training_completed" if until == plan["target_updates"] else "paused"


def _caps(plan, updates, eval_cases, initial):
    roles = len(_roles(plan))
    episodes = updates * plan["questions_per_update"] * plan["attempts"]
    captures = updates + int(initial)
    return {
        "create_session": 1,
        "create_model": roles if initial else 0,
        "load_weights": roles if updates else 0,
        "asample": plan["max_turns"] * (episodes + eval_cases),
        "create_sampling_session": updates + int(eval_cases > 0),
        "join_sampling_session": updates + int(eval_cases > 0),
        "optim_step": roles * updates,
        "forward_backward": episodes * plan["max_turns"] * 3 * (2 * roles - 1),
        "save_weights": roles * captures,
        "save_weights_for_sampler": captures,
        "save_weights_external": 0,
        "delete_checkpoint": (roles + 1) * updates,
        "copy_weights": 0,
    }


def execute(
    plan,
    run_dir,
    *,
    data_dir,
    final_file,
    action,
    authorization,
    review,
    until=None,
    panel="development",
    step=None,
    verifier=VERIFIER,
):
    """Initialize, advance through an absolute step, or independently evaluate a saved milestone.

    Admission is checked before ServiceClient creates a session. Repeating a finished command is local.
    """
    import tinker

    from companion import study_accounting as account
    from companion.hosted import tokenizer
    from companion.limits import calculator_limits
    from companion.study_plan import load_inputs, validate

    validate(plan, dispatch=True)
    if os.getenv("TINKER_BASE_URL"):
        raise ValueError("Use the qualified provider endpoint")
    run = Path(run_dir).resolve()
    with _writer(run):
        for name in ("attempts", "boundaries", "evaluations"):
            (run / name).mkdir(exist_ok=True, mode=0o700)
        manifest = run / "plan.json"
        if manifest.exists():
            if load(manifest) != plan:
                raise ValueError("Run directory belongs to a different frozen condition")
        else:
            _publish(manifest, plan)
        b = _boundaries(plan, run)
        latest = b[max(b)] if b else None
        if latest:
            _verify_prefix(run, latest)
        evals = _evaluations(plan, run, b)
        attempts = _attempts(plan, run)
        retained = _inspect_tail(_tail(plan, run, attempts, latest))
        start = latest["step"] if latest else 0
        initial = latest is None
        updates = eval_cases = 0
        if action == "train":
            if type(until) is not int or not 0 <= until <= plan["target_updates"]:
                raise ValueError("Training needs an absolute step within the frozen target")
            if latest and until <= start:
                return status(plan, run)
            if initial and until != 0:
                raise ValueError("Initialize the starting sampler with --until 0")
            if any(s < until and ("development", s) not in evals for s in plan["evaluation_steps"]):
                raise ValueError("Stop and complete the scheduled development evaluation first")
            updates = until - start
            if updates > plan["segment_max_updates"]:
                raise ValueError("Segment exceeds declared update limit")
        elif action == "evaluate":
            if panel not in ("development", "final"):
                raise ValueError("Unknown evaluation panel")
            allowed = plan["evaluation_steps"] if panel == "development" else plan["final_evaluation_steps"]
            if step not in allowed or step not in b:
                raise ValueError("Missing or unscheduled evaluation checkpoint")
            if (panel, step) in evals:
                return status(plan, run)
            if panel == "final" and (
                start != plan["target_updates"]
                or any(("development", s) not in evals for s in plan["evaluation_steps"])
            ):
                raise ValueError(
                    "Final panel opens only after terminal training and all development evaluations"
                )
            if b[step]["process"] == _process() or any(a.get("process") == _process() for a in attempts):
                raise ValueError("Evaluation requires a fresh local process")
            _verify_prefix(run, b[step])
            eval_cases = len(plan["evaluation"] if panel == "development" else plan["final_evaluation"])
        else:
            raise ValueError("Expected train or evaluate")

        stage = f"training-{start + 1}" if action == "train" else f"{panel}-{step}"
        for identity in retained:
            old = identity.split("/")[0]
            kind, number = old.rsplit("-", 1)
            if old != stage and (kind, int(number)) not in evals:
                raise ValueError("Resume the interrupted collection or evaluation before another stage")
        required = [b[s] for s in plan["evaluation_steps"] if s in b]
        for boundary in required:
            for saved in [boundary["snapshot"], *boundary["states"].values()]:
                if datetime.fromisoformat(saved["expires_at"]) <= datetime.now(UTC):
                    raise ValueError("A required baseline or milestone checkpoint has expired")
        cases = load_inputs(plan, data_dir, final_file, verifier)
        tok = tokenizer()
        if [tok.encode(k, add_special_tokens=False) for k in ("1", "0")] != [[16], [15]]:
            raise ValueError("Pinned critic readout token identity differs")
        attempt, segment_id = uuid4().hex, len(attempts) + 1
        out = run / "attempts" / attempt
        out.mkdir(mode=0o700)
        _sync_dir(out.parent)
        _publish(
            out / "attempt.json",
            {
                "attempt": attempt,
                "plan": plan["protocol_sha256"],
                "segment_id": segment_id,
                "started": _utc(),
                "process": _process(),
                "action": action,
                "from_step": start,
                "until": until,
                "panel": panel if action == "evaluate" else None,
                "step": step,
            },
        )
        with (out / "events.jsonl").open("xb") as fresh:
            os.fsync(fresh.fileno())
        _sync_dir(out)
        with ExitStack() as lease:
            try:
                deadline = lease.enter_context(
                    account.segment(
                        plan,
                        attempt,
                        train_steps=updates,
                        eval_cases=eval_cases,
                        initial=initial,
                        authorization=authorization,
                        review=review,
                        run_dir=run,
                    )
                )
            except BaseException as error:
                _publish(
                    out / "outcome.json",
                    {"state": "admission_denied", "ended": _utc(), "exception_type": type(error).__name__},
                )
                raise
            journal = Journal(out, plan, segment_id)
            try:
                _publish(out / "pricing.json", account.reserved_prices(plan, attempt))
                for boundary in required:
                    expires = datetime.fromisoformat(boundary["snapshot"]["expires_at"]).timestamp()
                    deadline = min(deadline, expires)
                with (
                    calculator_limits(_caps(plan, updates, eval_cases, initial), deadline, journal),
                    tinker.ServiceClient(
                        project_id=plan["binding"]["project_id"],
                        display_name=plan["logical_run_id"],
                        user_metadata={"plan": plan["protocol_sha256"], "attempt": attempt},
                    ) as service,
                ):
                    sid = account.verify_binding(service, plan, attempt)
                    journal("session_verified", session_id=sid)
                    rest = service.create_rest_client()
                    available = rest.get_server_capabilities().result(timeout=120).supported_models
                    if plan["model"] not in {
                        m.model_name
                        for m in available
                        if m.trainable is not False and m.sampleable is not False
                    }:
                        raise ValueError("Frozen model unavailable")
                    for boundary in required:
                        _readback(rest, boundary["snapshot"])
                    state = _perform(
                        service,
                        rest,
                        plan,
                        cases,
                        tok,
                        verifier,
                        run,
                        out,
                        journal,
                        b,
                        retained,
                        action,
                        until,
                        panel,
                        step,
                    )
                journal("session_closed", status="success")
            except BaseException as error:
                _publish(
                    out / "outcome.json",
                    {"state": "failed", "ended": _utc(), "exception_type": type(error).__name__},
                )
                raise
            _publish(out / "outcome.json", {"state": state, "ended": _utc()})
        return status(plan, run)
