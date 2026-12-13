"""Export calculator journals locally, inspect trajectories, or explicitly synchronize W&B."""

import argparse
import fcntl
import json
import os
import sqlite3
from collections import Counter, defaultdict
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from companion.study_analysis import Collection, compare, paired
from experiment.matched_contract import digest, file_hash

ENTITY = "amulyap-stanford-university"
PROJECT = "agentic-rl-lab"
DEFAULT_EVIDENCE = (
    Path(__file__).resolve().parents[1] / "evidence/tinker-calculator-20261213/qualification.json"
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    # A preview is safe to regenerate. Never expose a partial preview to a concurrent sync.
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def record(key, metrics):
    return {"key": key, "metrics": metrics}


def config(plan):
    fields = (
        "study_id",
        "source",
        "model",
        "renderer",
        "algorithm",
        "phase",
        "target_updates",
        "sdk",
        "rank",
        "train_attn",
        "train_mlp",
        "train_unembed",
        "data_sha256",
        "verifier_sha256",
        "actor_optimizer",
        "critic_optimizer",
        "temperatures",
    )
    condition = {k: plan.get(k) for k in fields}
    condition.update(
        {
            k: plan.get(k)
            for k in (
                "datasets",
                "final_panel",
                "objectives_sha256",
                "harness_sha256",
                "normalization",
                "episode_weighting",
                "group_size",
                "questions_per_update",
                "attempts",
            )
        }
    )
    return dict(
        logical_run_id=plan["logical_run_id"],
        seed=plan["run_seed"],
        imported=False,
        target_updates=plan["target_updates"],
        protocol_sha256=plan["protocol_sha256"],
        comparison_condition={
            **condition,
            "provider": "hosted-tinker",
            "parameter_update": "attention-LoRA",
        },
        wandb=plan["wandb"],
        frozen_plan=plan,
    )


def stage_of(event):
    if event.get("episode"):
        return event["episode"].split("/", 1)[0]
    if "collection" in event:
        return f"training-{event['collection']}"
    return None


def read_journal(path, stages, attempts, *, plan=None, include_final=False):
    attempt = path.parent.name
    metadata = dict(
        attempt=attempt,
        first_utc=None,
        last_utc=None,
        checkpoints=[],
        samplers=[],
        trainers=[],
        submitted=Counter(),
        unresolved=Counter(),
        reused_sample_count=0,
        sampled_input_tokens=0,
        sampled_output_tokens=0,
        training_sequence_positions=0,
        session_ids=[],
    )
    # A failed client can leave immutable attempt metadata without opening a journal.
    if not path.exists():
        attempts.append(metadata)
        return
    with path.open() as f:
        for line in f:
            event = json.loads(line)
            kind = event["event"]
            if plan is not None and (
                event.get("plan") != plan["protocol_sha256"]
                or event.get("logical_run_id") != plan["logical_run_id"]
                or event.get("execution_attempt") != attempt
            ):
                raise ValueError("Event belongs to a different attempt or frozen plan")
            stage = stage_of(event)
            if stage and stage.startswith("final-") and not include_final:
                continue
            utc = event.get("utc")
            if utc:
                metadata["first_utc"] = min(utc, metadata["first_utc"] or utc)
                metadata["last_utc"] = max(utc, metadata["last_utc"] or utc)
            if stage:
                stages[stage].consume(event, attempt)
            if kind == "sample_received":
                metadata["sampled_input_tokens"] += len(event["sample"]["prompt"])
                metadata["sampled_output_tokens"] += len(event["sample"]["tokens"])
            elif kind == "training_row":
                metadata["training_sequence_positions"] += len(event["inputs"])
            elif kind == "session_verified":
                metadata["session_ids"].append(event["session_id"])
            if kind == "checkpoint":
                saved = event["checkpoint"]
                metadata["checkpoints"].append(
                    dict(
                        step=event["step"],
                        role=event["role"],
                        **{
                            k: saved.get(k)
                            for k in ("tinker_path", "checkpoint_type", "size_bytes", "expires_at")
                        },
                    )
                )
            elif kind == "sampler_loaded":
                metadata["samplers"].append({k: event.get(k) for k in ("policy", "sampler_id", "process")})
            elif kind == "trainer":
                metadata["trainers"].append(
                    dict(role=event["role"], model_id=event["info"].get("model_id"))
                )
            elif kind == "http_submit":
                metadata["submitted"][event["route"]] += 1
            elif kind == "http_unresolved":
                metadata["unresolved"][event["route"]] += 1
            elif kind == "sample_reused":
                metadata["reused_sample_count"] += 1
    attempts.append(metadata)


def checked_boundary(path, directory, plan):
    from companion.study_execution import _boundaries, _verify_prefix

    step = int(path.stem.removeprefix("step-"))
    b = _boundaries(plan, directory)[step]
    _verify_prefix(directory, b)
    return b


def segment_cost(meta, attempt, plan):
    prices = attempt.get("prices")
    train_positions = meta["training_sequence_positions"] * 3 * (3 if plan["algorithm"] == "ppo-mc" else 1)
    counts = (meta["sampled_input_tokens"], meta["sampled_output_tokens"], train_positions)
    estimate = None
    if prices:
        keys = ("prefill_per_m", "sample_per_m", "train_per_m")
        estimate = str(
            sum(Decimal(str(prices[k])) * n for n, k in zip(counts, keys, strict=True)) / 1000000
        )
    return dict(
        estimated_uncached_token_usd=estimate,
        prices=prices,
        training_token_compute_estimate=train_positions,
        non_token_hold_usd=attempt.get("non_token_upper_usd"),
        observed_gross_usd=None,
        observed_credits_usd=None,
    )


def accounting_rows(ledger, plan, attempts):
    from companion.study_accounting import usd

    rows = []
    with sqlite3.connect(Path(ledger).resolve().as_uri() + "?mode=ro", uri=True) as db:
        for attempt in attempts:
            row = db.execute(
                "SELECT held,gross,covered FROM batches WHERE attempt=? AND plan=?",
                (attempt["attempt"], plan["protocol_sha256"]),
            ).fetchone()
            if row is None:
                if (
                    attempt.get("state") == "admission_denied"
                    and not attempt["submitted"]
                    and not attempt["session_ids"]
                ):
                    continue
                raise ValueError("No accounting record for this protocol and execution attempt")
            held, gross, covered = row
            rows.append(
                record(
                    "reservation-" + attempt["attempt"],
                    dict(attempt=attempt["attempt"], reserved_usd=usd(held)),
                )
            )
            if gross is not None:
                rows.append(
                    record(
                        "settlement-" + attempt["attempt"],
                        dict(
                            attempt=attempt["attempt"],
                            observed_gross_usd=usd(gross),
                            observed_credits_usd=None if covered is None else usd(covered),
                        ),
                    )
                )
    return rows


def study_package(plan, directory, include_final=False, ledger=None):
    from companion.study_execution import _attempts, _boundaries, _verify_prefix
    from companion.study_plan import validate

    validate(plan)
    stages = defaultdict(Collection)
    attempts = []
    directory = Path(directory)
    records = []
    if (directory / "plan.json").exists() and read(directory / "plan.json") != plan:
        raise ValueError("Run directory belongs to a different protocol")
    cumulative_cost = Decimal(0)
    cumulative_output = 0
    cumulative_input = 0
    earlier_actions = Counter()
    for inputs in _attempts(plan, directory):
        path = directory / "attempts" / inputs["attempt"] / "events.jsonl"
        if inputs.get("panel") == "final" and not include_final:
            continue
        read_journal(path, stages, attempts, plan=plan, include_final=include_final)
        meta = attempts[-1]
        # A genuine hold has a separate immutable price receipt after admission.
        pricing = path.parent / "pricing.json"
        if pricing.exists():
            inputs = {**inputs, **read(pricing)}
        meta.update(
            segment_id=inputs["segment_id"],
            action=inputs["action"],
            source=plan["source"],
            from_step=inputs["from_step"],
            original_start=inputs.get("started"),
            step=inputs["step"],
            until=inputs["until"],
            cost=segment_cost(meta, inputs, plan),
        )
        key = (inputs["action"], inputs["from_step"], inputs["until"], inputs["panel"], inputs["step"])
        meta["previous_attempts_same_block"] = earlier_actions[key]
        earlier_actions[key] += 1
        cumulative_input += meta["sampled_input_tokens"]
        cumulative_output += meta["sampled_output_tokens"]
        estimate = meta["cost"]["estimated_uncached_token_usd"]
        if cumulative_cost is not None:
            cumulative_cost = None if estimate is None else cumulative_cost + Decimal(estimate)
        meta.update(
            cumulative_sampled_input_tokens=cumulative_input,
            cumulative_sampled_output_tokens=cumulative_output,
            cumulative_estimated_token_usd=None if cumulative_cost is None else float(cumulative_cost),
        )
        outcome = path.parent / "outcome.json"
        if outcome.exists():
            meta.update(read(outcome))
            records.append(record("attempt-" + meta["attempt"], dict(meta)))
    evaluated = defaultdict(dict)
    by_step = _boundaries(plan, directory)
    boundaries = list(by_step.values())
    for b in boundaries:
        _verify_prefix(directory, b)
    for path in sorted((directory / "evaluations").glob("*.json")):
        if path.name.startswith("final-") and not include_final:
            continue
        receipt = read(path)
        panel, step = receipt["panel"], receipt["step"]
        ids = plan["evaluation"] if panel == "development" else plan["final_evaluation"]
        if (
            receipt["digest"] != digest({k: v for k, v in receipt.items() if k != "digest"})
            or receipt["plan"] != plan["protocol_sha256"]
            or receipt["evaluation_updates"] != 0
            or receipt["policy"] != by_step[step]["snapshot"]["tinker_path"]
            or receipt["process"] == by_step[step]["process"]
            or set(receipt["scores"]) != set(ids)
            or step
            not in (plan["evaluation_steps"] if panel == "development" else plan["final_evaluation_steps"])
            or panel not in ("final", "development")
            or path.name != f"{panel}-{step}.json"
        ):
            raise ValueError("Evaluation differs from frozen panel, process or sampler")
        _verify_prefix(directory, receipt)
        evaluated[panel][step] = receipt
    latest = max((b["step"] for b in boundaries), default=0)
    if include_final and not (
        latest == plan["target_updates"] and {0, latest} <= evaluated["final"].keys()
    ):
        raise ValueError("Final report requires completed training and both sealed final evaluations")
    episodes_seen = sampled_tokens = return_n = return_sum = 0
    for b in sorted(boundaries, key=lambda item: item["step"]):
        step = b["step"]
        if step == 0:
            continue
        collection = stages[f"training-{step}"]
        metrics = collection.summary(return_sum / return_n if return_n else None, return_n)
        if metrics["role_optimizer_calls"] != {"actor": 1, "critic": int(plan["algorithm"] == "ppo-mc")}:
            raise ValueError("Boundary is missing its optimizer receipts")
        expected_episodes = {
            f"training-{step}/{cid}/{k}"
            for cid in plan["groups"][step - 1]
            for k in range(plan["attempts"])
        }
        if set(collection.episodes) != expected_episodes or any(
            ep.terminal is None or ep.terminal[2] != boundaries[step - 1]["snapshot"]["tinker_path"]
            for ep in collection.episodes.values()
        ):
            raise ValueError("Sealed training cases or sampling policy differ from frozen schedule")
        if metrics["episodes"] != len(plan["groups"][step - 1]) * plan["attempts"]:
            raise ValueError("Incomplete sealed training collection")
        episodes_seen += metrics["episodes"]
        sampled_tokens += metrics["output_tokens"]
        return_sum += collection.returns.total
        return_n += collection.returns.n
        records.append(
            record(
                f"training-{step}",
                dict(
                    **metrics,
                    actor_step=step,
                    critic_step=step if plan["algorithm"] == "ppo-mc" else 0,
                    episodes_seen=episodes_seen,
                    sampled_tokens=sampled_tokens,
                    next_sampler=b["snapshot"]["tinker_path"],
                    retained_at_boundary={k: s.get("tinker_path") for k, s in b["states"].items()},
                ),
            )
        )
    for panel, by_step in evaluated.items():
        for step, receipt in sorted(by_step.items()):
            scores = receipt["scores"]
            expected = stages[f"{panel}-{step}"]
            observed = {s.terminal[0]: s.terminal[1] for s in expected.episodes.values() if s.terminal}
            if (
                scores != observed
                or expected.role_updates
                or any(s.terminal[2] != receipt["policy"] for s in expected.episodes.values() if s.terminal)
            ):
                raise ValueError("Evaluation journal and selected sampler or case outcomes differ")
            metrics = paired(by_step[0]["scores"], scores)
            records.append(
                record(
                    f"{panel}-{step}",
                    dict(
                        **metrics,
                        actor_step=step,
                        evaluation_updates=0,
                        policy=receipt["policy"],
                        panel=panel,
                        trajectory=expected.summary(),
                        local_process=receipt.get("process"),
                    ),
                )
            )
    completed = evaluated.get("development", {})
    if set(completed) == set(plan["evaluation_steps"]):
        winner = min(completed, key=lambda step: (-sum(completed[step]["scores"].values()), step))
        target = plan["target_updates"]
        records.append(
            record(
                "development-selection",
                dict(
                    primary_step=target,
                    primary_policy=completed[target]["policy"],
                    secondary_step=winner,
                    secondary_policy=completed[winner]["policy"],
                    rule=plan["secondary"],
                    secondary_correct=sum(completed[winner]["scores"].values()),
                    cases=len(completed[winner]["scores"]),
                ),
            )
        )
    if ledger:
        records.extend(accounting_rows(ledger, plan, attempts))
    return dict(schema=1, config=config(plan), records=records, attempt_manifest=attempts)


def import_qualification(evidence, attempt_dirs=()):
    """Import released facts first, then enrich using byte-identical original journals."""
    summaries = read(evidence)
    evidence_hash = file_hash(evidence)
    directories = {}
    for directory in attempt_dirs:
        path = Path(directory) / "events.jsonl"
        key = file_hash(path)
        if key in directories and directories[key].resolve() != path.parent.resolve():
            raise ValueError("Duplicate input journal")
        directories[key] = path.parent
    packages = []
    for q in summaries:
        identity = f"qualification-{q['kind']}-{q['algorithm']}"
        dest = dict(
            entity=ENTITY,
            project=PROJECT,
            name=identity,
            group=f"calculator-qualification-{q['algorithm']}",
            id=digest([identity, q["plan"]])[:16],
        )
        cond = dict(
            study_id="calculator-qualification",
            phase=q["kind"],
            algorithm=q["algorithm"],
            provider="hosted-tinker",
            model=q["provider_model"],
            source=q["source"],
            parameter_update="rank-8 attention LoRA",
            target_updates=len(q["training"]),
        )
        cfg = dict(
            logical_run_id=identity,
            seed=9001,
            protocol_sha256=q["plan"],
            imported=True,
            target_updates=len(q["training"]),
            comparison_condition=cond,
            source_evidence_sha256=evidence_hash,
            original_start=q["start"],
            original_end=q["end"],
            source_repair=q["repair"],
            wandb=dest,
        )
        records = []
        episodes_seen = sampled_tokens = 0
        for tr in q["training"]:
            groups = list(tr["group_rewards"].values())
            rewards = [r for g in groups for r in g]
            episodes_seen += len(rewards)
            sampled_tokens += tr["action_tokens"]
            records.append(
                record(
                    f"published-training-{tr['step']}",
                    dict(
                        actor_step=tr["step"],
                        critic_step=tr["step"] if q["algorithm"] == "ppo-mc" else 0,
                        episodes_seen=episodes_seen,
                        sampled_tokens=sampled_tokens,
                        episodes=len(rewards),
                        correct=sum(rewards),
                        incorrect=len(rewards) - sum(rewards),
                        success=sum(rewards) / len(rewards),
                        mixed_group_fraction=sum(max(g) != min(g) for g in groups) / len(groups),
                        optimizer_receipt_metrics={
                            r["role"]: r["optimizer_metrics"] for r in tr["updates"]
                        },
                        loss={r["role"]: r["loss"] for r in tr["updates"]},
                        **tr,
                    ),
                )
            )
        before = {k: v["before"] for k, v in q["paired"].items()}
        after = {k: v["after"] for k, v in q["paired"].items()}
        records.append(
            record(
                f"development-{len(q['training'])}",
                dict(
                    **paired(before, after),
                    actor_step=len(q["training"]),
                    evaluation_updates=q["evaluation_updates"],
                    original_utc=q["end"],
                    panel="historical evaluation",
                    imported=True,
                ),
            )
        )
        records.append(
            record(
                "published-manifest",
                dict(
                    source=q["source"],
                    original_utc=q["end"],
                    journal_sha256=q["journal_sha256"],
                    token_accounting=q["token_accounting"],
                    optimizer_calls=q["optimizer_calls"],
                    case_table=[q["trace"]],
                    checkpoints=q["checkpoints"],
                    exports=q["exports"],
                    source_repair=q["repair"],
                ),
            )
        )
        manifest = []
        hashes = [(q["journal_sha256"], q["source"], q["plan"], "completed")]
        if q["repair"]:
            repair = q["repair"]
            hashes.append(
                (repair["journal_sha256"], repair["original_source"], repair["original_plan"], "failed")
            )
        for journal_hash, source, plan_hash, outcome in hashes:
            directory = directories.pop(journal_hash, None)
            if directory is None:
                continue
            plan = read(directory / "plan.json")
            if digest(plan) != plan_hash or plan["source"] != source:
                raise ValueError("Imported source or plan differs from the released evidence")
            accumulator = defaultdict(Collection)
            read_journal(directory / "events.jsonl", accumulator, manifest)
            attempt = directory.name
            inherited = None
            if outcome == "completed" and q["repair"]:
                inherited = read(directory / "resume.json")
                if read(directory / "source-repair.json") != q["repair"]:
                    raise ValueError("Historical repair lineage differs")
                from hashlib import sha256

                with (directory / "events.jsonl").open("rb") as journal:
                    if (
                        sha256(journal.read(inherited["journal_bytes"])).hexdigest()
                        != inherited["journal_sha256"]
                    ):
                        raise ValueError("Inherited journal prefix differs")
                manifest[-1]["inherited_through_step"] = inherited["step"]
                manifest[-1]["inherited_journal_bytes"] = inherited["journal_bytes"]
                manifest[-1]["parent_journal_sha256"] = q["repair"]["journal_sha256"]
            manifest[-1].update(source=source, plan=plan_hash, status=outcome, journal_sha256=journal_hash)
            records.append(record(f"attempt-{attempt}", manifest[-1]))
            if outcome != "completed":
                continue
            result = read(directory / "result.json")
            if (
                result["baseline"] != before
                or result["reload"] != after
                or result["plan"] != plan_hash
                or result["episodes"] != q["episodes"]
            ):
                raise ValueError("Result and released case pairs differ")
            return_sum = return_n = 0
            for tr in q["training"]:
                group = accumulator[f"training-{tr['step']}"]
                m = group.summary(return_sum / return_n if return_n else None, return_n)
                return_n += group.returns.n
                return_sum += group.returns.total
                row_source = source
                if inherited and tr["step"] <= inherited["step"]:
                    row_source = q["repair"]["original_source"]
                    m["attempts"] = []
                    m["parent_journal_sha256"] = q["repair"]["journal_sha256"]
                records.append(
                    record(
                        f"journal-training-{tr['step']}",
                        dict(**m, actor_step=tr["step"], source=row_source, imported=True),
                    )
                )
        packages.append(dict(schema=1, config=cfg, records=records, attempt_manifest=manifest))
    if directories:
        raise ValueError("A journal does not match any released journal hash")
    return packages


def flatten(prefix, values):
    result = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flatten(name, value))
        elif isinstance(value, (int, float, str, bool)) or value is None:
            result[name] = float(value) if isinstance(value, str) and key.endswith("_usd") else value
    return result


class WandbSink:
    """Load the optional SDK only for an explicit upload. Verify delivery via its public API."""

    def __init__(self, config):
        import wandb

        self.wandb = wandb
        self.config = config
        self.dest = config["wandb"]
        self.path = "/".join(self.dest[k] for k in ("entity", "project", "id"))
        self.run = None

    def history(self):
        api = self.wandb.Api()
        # A list query avoids treating permission or network failures as a missing run.
        matches = list(api.runs("/".join(self.path.split("/")[:2]), filters={"name": self.dest["id"]}))
        if not matches:
            return None
        if len(matches) != 1 or matches[0].id != self.dest["id"]:
            raise ValueError("Ambiguous W&B run identity")
        run = matches[0]
        if run.config.get("journal_config_sha256") != digest(self.config):
            raise ValueError("W&B destination is occupied by a different condition")
        result = {}
        for r in run.scan_history():
            if not r.get("journal_key") or not r.get("journal_sha256"):
                raise ValueError("Found unrelated W&B history")
            if r["journal_key"] in result:
                raise ValueError("Duplicate W&B history entry")
            result[r["journal_key"]] = r["journal_sha256"]
        return result

    def open(self, existing):
        self.run = self.wandb.init(
            **self.dest,
            mode="online",
            resume="must" if existing else "never",
            save_code=False,
            config={**self.config, "journal_config_sha256": digest(self.config)},
        )
        if (
            self.run.id != self.dest["id"]
            or self.run.entity != self.dest["entity"]
            or self.run.project != self.dest["project"]
        ):
            raise ValueError("W&B initialized an unexpected destination")
        for axis in ("actor_step", "critic_step", "episodes_seen", "sampled_tokens"):
            self.run.define_metric(axis)
        for prefix in ("training", "development", "final", "published", "journal"):
            self.run.define_metric(prefix + "/*", step_metric="actor_step", step_sync=False)

    def append(self, r):
        data = r["metrics"]
        prefix = r["key"].split("-")[0]
        axes = ("actor_step", "critic_step", "episodes_seen", "sampled_tokens")
        # Large arrays stay in the local journal. Pairs and compact trajectories become
        # W&B tables, while small manifests keep references to the original checkpoints.
        scalars = {
            k: v
            for k, v in data.items()
            if k not in axes
            and k
            not in (
                "paired",
                "case_table",
                "trajectory",
                "checkpoints",
                "samplers",
                "trainers",
                "exports",
                "group_rewards",
            )
        }
        row = flatten(prefix, scalars)
        for key in axes:
            if key in data:
                row[key] = data[key]
        if "trajectory" in data:
            row.update(flatten(prefix + "/trajectory", data["trajectory"]))
        for k in ("attempts", "segments", "session_ids"):
            if k in data:
                row[prefix + "/" + k] = data[k]
        for k in ("checkpoints", "samplers", "trainers", "exports"):
            if k in data:
                row[prefix + "/" + k] = data[k]
        if data.get("group_rewards"):
            row[prefix + "/group_rewards"] = self.wandb.Table(
                columns=["case_id", "rewards_by_attempt"],
                data=[[cid, rewards] for cid, rewards in data["group_rewards"].items()],
            )
        if data.get("paired"):
            row[prefix + "/paired_cases"] = self.wandb.Table(
                columns=["case_id", "before", "after"],
                data=[[cid, *scores] for cid, scores in data["paired"].items()],
            )
        cases = data.get("case_table") or data.get("trajectory", {}).get("case_table")
        if cases:
            columns = sorted(set().union(*(v.keys() for v in cases)))
            row[prefix + "/cases"] = self.wandb.Table(
                columns=columns, data=[[c.get(k) for k in columns] for c in cases]
            )
        self.run.log(dict(row, journal_key=r["key"], journal_sha256=digest(r)))

    def close(self):
        if self.run is not None:
            self.run.finish()


@contextmanager
def writer_lock(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another tracking writer owns this logical run") from exc
        yield


def synchronize(package, state_root, make_sink=WandbSink, *, resolution=None):
    """Mark every append pending before submission. Only matching remote rows clear pending."""
    cfg = package["config"]
    dest = cfg["wandb"]
    state = state_root / digest([dest[k] for k in ("entity", "project", "id")])
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    with writer_lock(state / "writer.lock"), sqlite3.connect(state / "delivery.sqlite") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS delivery (key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, acknowledged INTEGER NOT NULL)"
        )
        db.execute("CREATE TABLE IF NOT EXISTS intents (key TEXT PRIMARY KEY, nonce TEXT NOT NULL)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS resolutions (nonce TEXT PRIMARY KEY, evidence TEXT NOT NULL)"
        )
        db.execute("CREATE TABLE IF NOT EXISTS identity (hash TEXT PRIMARY KEY)")
        db.execute("INSERT INTO identity SELECT ? WHERE NOT EXISTS(SELECT 1 FROM identity)", (digest(cfg),))
        if db.execute("SELECT hash FROM identity").fetchone()[0] != digest(cfg):
            raise ValueError("Local cursor belongs to a different frozen configuration")
        db.commit()
        records = package["records"]
        fingerprints = {r["key"]: digest(r) for r in records}
        if len(fingerprints) != len(records):
            raise ValueError("Duplicate journal history key")
        sink = make_sink(cfg)
        written = 0

        def reconcile(remote):
            for key, token in remote.items():
                saved = db.execute("SELECT fingerprint FROM delivery WHERE key=?", (key,)).fetchone()
                if key in fingerprints and token != fingerprints[key]:
                    raise ValueError("Remote and local record differ")
                if saved and saved[0] != token:
                    raise ValueError("Remote row differs from pending append")
                if not saved and fingerprints.get(key) != token:
                    raise ValueError("Unknown remote row requires its original export")
                db.execute("INSERT OR REPLACE INTO delivery VALUES(?,?,1)", (key, token))
            for key, token, acknowledged in db.execute("SELECT * FROM delivery").fetchall():
                if key in fingerprints and fingerprints[key] != token:
                    raise ValueError("Previously published row changed")
                if key not in remote:
                    nonce = db.execute("SELECT nonce FROM intents WHERE key=?", (key,)).fetchone()
                    if (
                        resolution
                        and not acknowledged
                        and nonce
                        and key in fingerprints
                        and resolution.get("nonce") == nonce[0]
                        and resolution.get("key") == key
                        and resolution.get("record_sha256") == token
                        and resolution.get("wandb") == dest
                        and resolution.get("prior_writer_and_queue_closed") is True
                        and resolution.get("provider_confirmed_non_delivery") is True
                        and isinstance(resolution.get("provider_evidence"), str)
                        and resolution["provider_evidence"].strip()
                    ):
                        db.execute(
                            "INSERT INTO resolutions VALUES(?,?)", (nonce[0], json.dumps(resolution))
                        )
                        db.execute("DELETE FROM delivery WHERE key=?", (key,))
                        continue
                    raise ValueError(
                        ("Acknowledged row missing" if acknowledged else "Unknown append outcome")
                        + f" for {key} (nonce {nonce[0] if nonce else None}, record {token}); reconcile remote history before retrying"
                    )
            db.commit()

        existing = sink.history()
        reconcile(existing or {})
        todo = [r for r in records if r["key"] not in (existing or {})]
        if todo:
            try:
                sink.open(existing is not None)
                for r in todo:
                    db.execute("INSERT OR REPLACE INTO intents VALUES(?,?)", (r["key"], uuid4().hex))
                    db.execute("INSERT INTO delivery VALUES(?,?,0)", (r["key"], fingerprints[r["key"]]))
                    db.commit()
                    sink.append(r)
                    written += 1
            finally:
                sink.close()
            reconcile(sink.history() or {})
        return dict(
            confirmed=db.execute("SELECT COUNT(*) FROM delivery WHERE acknowledged").fetchone()[0],
            appended=written,
            logical_run_id=cfg["logical_run_id"],
        )


def trajectory(plan, directory, position):
    target = plan["target_updates"]
    step = {"early": 1, "middle": max(1, (target + 1) // 2), "late": target}.get(position)
    step = int(position) if step is None else step
    path = directory / "boundaries" / f"step-{step}.json"
    boundary = checked_boundary(path, directory, plan)
    stages = defaultdict(Collection)
    # Only load the selected collection. The journal preserves exact model inputs and evidence.
    name = f"training-{step}"
    selected = stages[name]
    for p in sorted((directory / "attempts").glob("*/events.jsonl")):
        with p.open() as f:
            for line in f:
                event = json.loads(line)
                if stage_of(event) == name:
                    if event.get("plan") != plan["protocol_sha256"]:
                        raise ValueError("Trajectory plan differs")
                    selected.consume(event, p.parent.name)
    identity = sorted(selected.rows_by_episode)[0]
    ep = selected.episodes[identity]
    # Retain only this episode's sampled model inputs for the trace, exclusively local.
    inputs = {}
    for p in sorted((directory / "attempts").glob("*/events.jsonl")):
        with p.open() as f:
            for line in f:
                event = json.loads(line)
                if event.get("episode") == identity and event["event"] == "sample_requested":
                    inputs[event["turn"]] = {
                        "input_token_ids": event["prompt"],
                        "messages": event["messages"],
                    }
    fragments = selected.rows_by_episode[identity]
    return dict(
        step=step,
        case=ep.summary(identity),
        model_inputs=inputs,
        tool_messages=list(ep.messages.values()),
        fragments=fragments,
        episode_weight=sum(r["token_weight"] * r["generated_tokens"] for r in fragments),
        optimizer_order=list(selected.role_updates),
        refreshed_sampler=boundary["snapshot"]["tinker_path"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("preview", "sync", "trajectory"):
        p = commands.add_parser(name)
        p.add_argument("--plan", type=Path, required=name != "sync")
        p.add_argument("--run-dir", type=Path, required=name != "sync")
        if name in ("preview", "sync"):
            p.add_argument(
                "--ledger", type=Path, help="Optional read-only shared campaign ledger for posted charges"
            )
            p.add_argument(
                "--final",
                action="store_true",
                help="Release terminal final report after both final evaluations",
            )
        if name == "sync":
            p.add_argument("--imported-package", type=Path)
            p.add_argument(
                "--confirmed-absence",
                type=Path,
                help="Reviewed definitive non-delivery receipt for one pending append",
            )
            p.add_argument("--upload", action="store_true", required=True)
        if name == "preview":
            p.add_argument("--output", type=Path)
        if name == "trajectory":
            p.add_argument(
                "--position", default="early", help="early, middle, late, or a completed training step"
            )
    p = commands.add_parser("import")
    p.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    p.add_argument("--attempt", type=Path, action="append", default=[])
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("compare")
    p.add_argument("packages", type=Path, nargs="+")
    p.add_argument("--panel", choices=["development", "final"], default="development")
    args = parser.parse_args(argv)
    if args.action == "import":
        packages = import_qualification(args.evidence, args.attempt)
        for package in packages:
            write(args.output / (package["config"]["logical_run_id"] + ".json"), package)
        return dict(imported=len(packages), private_journals=len(args.attempt), output=str(args.output))
    if args.action == "compare":
        return compare([read(p) for p in args.packages], args.panel)
    if args.action == "trajectory":
        return trajectory(read(args.plan), args.run_dir, args.position)
    if args.action == "sync" and args.imported_package:
        if args.plan or args.run_dir or args.final or args.ledger:
            parser.error("Use one imported package or one frozen study")
        package = read(args.imported_package)
        if package["config"].get("imported") is not True:
            parser.error("Expected a qualification import package")
    else:
        if not args.plan or not args.run_dir:
            parser.error("Specify --plan and --run-dir")
        package = study_package(read(args.plan), args.run_dir, args.final, args.ledger)
    if args.action == "preview":
        if args.output:
            write(args.output, package)
            return dict(records=len(package["records"]), output=str(args.output))
        return package
    return synchronize(
        package,
        Path.home() / ".local/state/agent-lightning/wandb",
        resolution=read(args.confirmed_absence) if args.confirmed_absence else None,
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
