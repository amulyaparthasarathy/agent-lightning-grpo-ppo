"""Account-wide Tinker learning-study reservations, project binding and checkpoint rotation.

Offline proposal and templates use no SDK. Paid callers hold the original Workbench
ledger's serial lease from reservation through session closure.
"""

import argparse
import fcntl
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path

from companion import accounting, study_funding, study_plan
from experiment.matched_contract import digest, file_hash

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/tinker-calculator-20261213"
TTL = 7 * 86400
MAX_STEPS = 10
MAX_SECONDS = 12 * 3600
HEADROOM = accounting.micro(25)
MAX_GROSS = accounting.micro(200)
PRICE_KEYS = ("prefill_per_m", "sample_per_m", "train_per_m")
ACTIVE = ContextVar("study_segment", default=None)


def load(path):
    return json.loads(Path(path).read_text())


def tokens(algorithm, steps, evaluation):
    if algorithm not in ("grpo", "ppo-mc") or any(type(x) is not int or x < 0 for x in (steps, evaluation)):
        raise ValueError("Invalid workload")
    train = steps * 32
    turns = (train + evaluation) * 3
    # Upper bound: three turns per episode, old forward + custom forward/backward.
    # The causal critic consumes TWO target rows for every actor row.
    training = train * 3 * 3072 * 3 * (3 if algorithm == "ppo-mc" else 1)
    return (turns * 2048, turns * 1024, training)


def cost(counts, prices):
    rates = [Decimal(str(prices[k])) for k in PRICE_KEYS]
    if any(not r.is_finite() or r <= 0 for r in rates):
        raise ValueError("Positive gross token prices are required")
    return sum(n * r for n, r in zip(counts, rates, strict=True)) / 1000000


def usd(micro_usd):
    return format(Decimal(micro_usd) / 1000000, ".6f")


def proposal(prices, non_token_per_segment, final_cases=256):
    if type(final_cases) is not int or not 1 <= final_cases <= 256:
        raise ValueError("Use the number of frozen eligible final cases")
    historical = {r["algorithm"]: r for r in load(EVIDENCE / "qualification.json") if r["kind"] == "workshop"}
    report = {
        "paid_authorization": False,
        "proposed_new_gross_cap_usd": 200,
        "minimum_headroom_usd": 25,
        "prices_usd_per_million": prices,
        "non_token_usd_per_segment": str(non_token_per_segment),
        "closeout": load(EVIDENCE / "closeout.json")["held_usd"],
        "checkpoint_ttl_seconds": TTL,
        "segment_max_updates": MAX_STEPS,
        "segment_max_hours": 12,
        "final_cases": final_cases,
        "concurrency": 1,
        "optional_seeds": [44, 55],
        "optional_enabled": False,
        "conditions": {},
    }
    for phase in ("diagnostic", "main", "fallback"):
        seed_ids, eval_steps = study_plan.PHASES[phase]
        name = "balanced_fallback" if phase == "fallback" else phase
        seeds, dev, steps = len(seed_ids), len(eval_steps), eval_steps[-1]
        final = 0 if phase == "diagnostic" else 2
        eval_cases = dev * 64 + final * final_cases
        trains = steps * 32
        segments = 1 + steps // MAX_STEPS + dev + final
        non_token = accounting.micro(non_token_per_segment) * segments
        runs = {}
        for algorithm, record in historical.items():
            hard = accounting.micro(cost(tokens(algorithm, steps, eval_cases), prices))
            observed = record["token_accounting"]
            # Qualification pools baseline, training and reload sampling. Project those
            # two sampling totals per episode; project training work per actor update.
            historical_scale = Decimal(trains + eval_cases) / record["episodes"]
            projection = cost(
                (
                    historical_scale * observed["prefill"],
                    historical_scale * observed["sampled"],
                    Decimal(steps) / 2 * observed["training_upper_estimate"],
                ),
                prices,
            )
            runs[algorithm] = {
                "token_bound_usd": usd(hard),
                "gross_bound_usd": usd(hard + non_token),
                "projected_gross_usd": usd(accounting.micro(projection) + non_token),
            }
        report["conditions"][name] = {
            "seeds_per_algorithm": seeds,
            "seeds": list(seed_ids),
            "evaluation_steps": list(eval_steps),
            "final_evaluation_steps": [0, steps] if final else [],
            "target": steps,
            "training_episodes": trains * 2 * seeds,
            "development_episodes": 64 * dev * 2 * seeds,
            "final_episodes": final_cases * final * 2 * seeds,
            "segments_per_run": segments,
            "per_run": runs,
            "gross_bound_usd": usd(
                sum(accounting.micro(r["gross_bound_usd"]) for r in runs.values()) * seeds
            ),
            "projected_gross_usd": usd(
                sum(accounting.micro(r["projected_gross_usd"]) for r in runs.values()) * seeds
            ),
        }
    return report


def templates():
    binding = {
        "organization_id": None,
        "account_id": None,
        "project_id": None,
        "project_name": "agentic-rl-lab",
    }
    return {
        "authorization": {
            "kind": "tinker-learning-campaign-v1",
            "owner_approved": False,
            "owner_evidence": None,
            "binding": binding,
            "protocol_hashes": [],
            "starts_at": None,
            "expires_at": None,
            "gross_cap_usd": None,
            "headroom_usd": 25,
        },
        "review": dict(
            checked_at=None,
            credit_expiry=None,
            binding=binding,
            account_evidence=None,
            project_name_id_evidence=None,
            no_overage_required=False,
            covered_operations_verified=False,
            no_external_checkpoint_consumers=False,
            no_outstanding_provider_work=False,
            eligible_usd=None,
            other_obligations_usd=None,
            storage_free_slots=None,
            storage_headroom_bytes=None,
            non_token_upper_usd=None,
            non_token_evidence=None,
            reconciled_attempts={},
            interrupted_attempts={},
            phase_decision=None,
            **dict.fromkeys(PRICE_KEYS),
        ),
        "phase_decision": {
            "phase": None,
            "owner_evidence": None,
            "budget_and_time_evidence": None,
            "independent_of_scores": False,
        },
    }


def nonempty(fields, names):
    return all(isinstance(fields.get(k), str) and bool(fields[k].strip()) for k in names)


def _verify_inputs(plan, auth, facts, now):
    binding = plan["binding"]
    if (
        not nonempty(binding, ("account_id", "organization_id", "project_id"))
        or binding["project_id"] == "agentic-rl-lab"
        or binding["project_name"] != "agentic-rl-lab"
        or binding != facts["binding"]
        or binding != auth["binding"]
    ):
        raise ValueError("Expected the frozen credit account and dedicated project ID")
    dates = [
        accounting.timestamp(x)
        for x in (auth["starts_at"], auth["expires_at"], facts["checked_at"], facts["credit_expiry"])
    ]
    start, end, checked, credit_expiry = dates
    if (
        auth.get("kind") != "tinker-learning-campaign-v1"
        or auth.get("owner_approved") is not True
        or not nonempty(auth, ("owner_evidence",))
        or not start <= now < end
    ):
        raise ValueError("Missing current separate owner campaign authorization")
    hashes = auth["protocol_hashes"]
    if (
        not isinstance(hashes, list)
        or not hashes
        or any(not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
        or plan["protocol_sha256"] not in hashes
    ):
        raise ValueError("Frozen protocol is outside the campaign authorization")
    funding_checks = (
        () if study_funding.enabled(auth) else ("no_overage_required", "covered_operations_verified")
    )
    if (
        not timedelta() <= now - checked < timedelta(hours=1)
        or not nonempty(facts, ("account_evidence", "project_name_id_evidence", "non_token_evidence"))
        or not all(
            facts.get(k) is True
            for k in (
                *funding_checks,
                "no_external_checkpoint_consumers",
                "no_outstanding_provider_work",
            )
        )
    ):
        raise ValueError("Refresh credit, project, storage, open work and consumer readbacks")
    if not 0 < accounting.micro(auth["gross_cap_usd"], ROUND_FLOOR) <= MAX_GROSS or (
        accounting.micro(auth["headroom_usd"], ROUND_FLOOR) < HEADROOM
    ):
        raise ValueError("Campaign requires <= $200 additional gross and >= $25 headroom")
    if plan["ttl_seconds"] != TTL:
        raise ValueError("Retention differs from the reviewed seven-day policy")
    deadline = min(now + timedelta(seconds=MAX_SECONDS), end, credit_expiry - timedelta(seconds=TTL + 1800))
    if deadline <= now:
        raise ValueError("Insufficient grant lifetime for dispatch, retention and closeout")
    return deadline.timestamp()


def _tables(db):
    # Use individual DDL statements. SQLite executescript() would commit BEGIN IMMEDIATE.
    db.execute(
        "CREATE TABLE IF NOT EXISTS study_authority (singleton INTEGER PRIMARY KEY CHECK(singleton=1), auth TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS study_runs (logical TEXT PRIMARY KEY, protocol TEXT UNIQUE, directory TEXT UNIQUE)"
    )
    db.execute("""CREATE TABLE IF NOT EXISTS study_segments (
        attempt TEXT PRIMARY KEY, protocol TEXT, facts TEXT, review_hash TEXT UNIQUE, status TEXT)""")
    db.execute(
        "CREATE TABLE IF NOT EXISTS study_anchors (protocol TEXT, path TEXT, sha256 TEXT, PRIMARY KEY(protocol,path))"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS study_choices (kind TEXT PRIMARY KEY, phase TEXT, evidence TEXT, protocols TEXT)"
    )
    db.execute("CREATE TABLE IF NOT EXISTS study_sessions (session TEXT PRIMARY KEY, attempt TEXT UNIQUE)")
    db.execute("CREATE TABLE IF NOT EXISTS study_settlements (attempt TEXT PRIMARY KEY, evidence TEXT)")
    db.execute("""CREATE TRIGGER IF NOT EXISTS study_settlement_guard BEFORE UPDATE OF gross ON batches
               WHEN EXISTS(SELECT 1 FROM study_segments WHERE attempt=NEW.attempt)
                AND NOT EXISTS(SELECT 1 FROM study_settlements WHERE attempt=NEW.attempt)
               BEGIN SELECT RAISE(ABORT, 'Use the study settlement with final provider evidence'); END""")
    db.execute("""CREATE TABLE IF NOT EXISTS study_deletions (
        path TEXT PRIMARY KEY, protocol TEXT, attempt TEXT, confirmed INTEGER NOT NULL DEFAULT 0)""")


def _original(db, binding):
    first = db.execute("SELECT facts FROM reviews ORDER BY id LIMIT 1").fetchone()
    if first is None or json.loads(first[0])["account_reference"] != binding["organization_id"]:
        raise ValueError("Use the original credit-bearing account ledger")
    # The public closeout provides the four original liabilities. A newly created or
    # partially copied ledger must never stand in for the owner's accounting history.
    return json.loads(first[0])


def _check_history(db):
    history = load(EVIDENCE / "qualification.json")
    closeout = load(EVIDENCE / "closeout.json")
    (feasibility,) = [r for r in history if r["kind"] == "feasibility"]
    (grpo,) = [r for r in history if r["kind"] == "workshop" and r["algorithm"] == "grpo"]
    (ppo,) = [r for r in history if r["kind"] == "workshop" and r["algorithm"] == "ppo-mc"]
    ordered = [feasibility["plan"], grpo["plan"], ppo["repair"]["original_plan"], ppo["plan"]]
    expected = list(zip(ordered, map(accounting.micro, closeout["batch_holds_usd"]), strict=True))
    actual = [(p, held) for p, held in db.execute("SELECT plan, held FROM batches") if p in ordered]
    if sorted(actual) != sorted(expected):
        raise ValueError("Original qualification reservations or settlements missing")


def _check_local_evidence(db, protocol, directory, interrupted=None):
    for path, expected in db.execute("SELECT path,sha256 FROM study_anchors WHERE protocol=?", (protocol,)):
        if file_hash(directory / path) != expected:
            raise ValueError("Local evidence differs from the account ledger")
    for attempt, state in db.execute(
        "SELECT attempt,status FROM study_segments WHERE protocol=?", (protocol,)
    ).fetchall():
        folder = directory / "attempts" / attempt
        if not (folder / "attempt.json").is_file() or not (folder / "events.jsonl").is_file():
            raise ValueError(
                "Missing earlier attempt or journal; reconcile the original work before dispatch"
            )
        if state == "reserved":
            proof = (interrupted or {}).get(attempt, {})
            path = folder / "events.jsonl"
            if (
                proof.get("provider_operations_match_journal") is not True
                or proof.get("no_active_consumers") is not True
                or not nonempty(proof, ("provider_evidence",))
                or proof.get("journal_sha256") != file_hash(path)
            ):
                raise ValueError("Interrupted process requires hash-bound provider reconciliation")
            _seal_local_evidence(db, protocol, directory, attempt)
            db.execute(
                "UPDATE study_segments SET status='interrupted-reconciled' WHERE attempt=?", (attempt,)
            )


def _seal_local_evidence(db, protocol, directory, attempt):
    folder = directory / "attempts" / attempt
    candidates = [folder / name for name in ("attempt.json", "events.jsonl", "outcome.json", "pricing.json")]
    candidates += list((directory / "boundaries").glob("step-*.json"))
    candidates += list((directory / "evaluations").glob("*.json"))
    for path in candidates:
        if path.is_file():
            db.execute(
                "INSERT OR IGNORE INTO study_anchors VALUES (?,?,?)",
                (protocol, str(path.relative_to(directory)), file_hash(path)),
            )


def _paired_conditions(plan, phase):
    seeds, _ = study_plan.PHASES[phase]
    return [
        study_plan.freeze(algorithm, seed, phase, source=plan["source"], binding=plan["binding"])
        for seed in seeds
        for algorithm in ("grpo", "ppo-mc")
    ]


def _phase_gate(db, plan, auth, facts):
    phase = plan["phase"]
    if phase == "diagnostic":
        return
    decision = facts.get("phase_decision")
    kind = "extension" if phase == "extension" else "primary"
    selected = db.execute(
        "SELECT phase,evidence,protocols FROM study_choices WHERE kind=?", (kind,)
    ).fetchone()
    if selected:
        if (
            selected[0] != phase
            or plan["protocol_sha256"] not in json.loads(selected[2])
            or (decision is not None and decision != json.loads(selected[1]))
        ):
            raise ValueError("Run conflicts with frozen campaign choice")
        return
    if (
        not isinstance(decision, dict)
        or decision.get("phase") != phase
        or not nonempty(decision, ("owner_evidence", "budget_and_time_evidence"))
        or decision.get("independent_of_scores") is not True
    ):
        raise ValueError("A separate balanced budget and time decision is required before the phase")
    protocols = sorted(p["protocol_sha256"] for p in _paired_conditions(plan, phase))
    if not set(protocols) <= set(auth["protocol_hashes"]):
        raise ValueError("Pre-authorize every frozen algorithm/seed in the balanced phase")
    # Verify the prior pair(s) at their declared targets, including evaluation receipts.
    # Sealed local outcomes establish completion; their actual scores never enter selection.
    from companion.study_execution import status

    for prior in _paired_conditions(plan, "main" if phase == "extension" else "diagnostic"):
        protocol = prior["protocol_sha256"]
        row = db.execute("SELECT directory FROM study_runs WHERE protocol=?", (protocol,)).fetchone()
        if row is None:
            raise ValueError("Complete the preceding diagnostic or main study before this phase")
        directory = Path(row[0])
        _check_local_evidence(db, protocol, directory, facts.get("interrupted_attempts"))
        result = status(prior, directory)
        if not result["evaluation_complete"] or result["reconciliation_required"]:
            raise ValueError("Prior phase still has incomplete evaluation or unresolved work")
    db.execute(
        "INSERT INTO study_choices VALUES (?,?,?,?)",
        (kind, phase, json.dumps(decision), json.dumps(protocols)),
    )


def _reserve(db, plan, attempt, auth, facts, train_steps, eval_cases, initial, run_dir):
    now = datetime.now(UTC)
    deadline = _verify_inputs(plan, auth, facts, now)
    if not 0 <= train_steps <= MAX_STEPS or not 0 <= eval_cases <= 256:
        raise ValueError("Segment exceeds the bounded workload")
    if type(initial) is not bool or (initial + (train_steps > 0) + (eval_cases > 0)) != 1:
        raise ValueError("Reserve exactly one initialization, training block or evaluation")
    roles = 1 + (plan["algorithm"] == "ppo-mc")
    # The starting boundary already occupies storage. Training stops at the next
    # evaluation milestone, so only a working boundary and successor can be added
    # before one is retired. A delayed deletion halts the block at that boundary.
    slots = (roles + 1) * (1 if initial else min(train_steps, 2))
    if (
        type(facts["storage_free_slots"]) is not int
        or type(facts["storage_headroom_bytes"]) is not int
        or (facts["storage_free_slots"] < slots or facts["storage_headroom_bytes"] < slots * 10**9)
    ):
        raise ValueError("Insufficient verified free storage headroom for checkpoint rotation")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", attempt):
        raise ValueError("Invalid execution attempt identity")
    folder = Path(run_dir) / "attempts" / attempt
    manifest = load(folder / "attempt.json")
    if (
        manifest.get("plan") != plan["protocol_sha256"]
        or manifest.get("attempt") != attempt
        or (folder / "events.jsonl").stat().st_size != 0
    ):
        raise ValueError("Reservation requires the matching prepublished attempt with an empty journal")
    bound = accounting.micro(cost(tokens(plan["algorithm"], train_steps, eval_cases), facts))
    operating = study_funding.enabled(auth)
    bound += accounting.micro(
        facts["known_non_token_upper_usd"] if operating else facts["non_token_upper_usd"]
    )
    _tables(db)
    first = _original(db, plan["binding"])
    _check_history(db)
    authority = json.dumps(auth, sort_keys=True)
    db.execute("INSERT OR IGNORE INTO study_authority VALUES (1,?)", (authority,))
    if db.execute("SELECT auth FROM study_authority").fetchone() != (authority,):
        raise ValueError("Account already holds a different frozen campaign authorization")
    _phase_gate(db, plan, auth, facts)
    run = plan["logical_run_id"], plan["protocol_sha256"], str(Path(run_dir).resolve())
    db.execute("INSERT OR IGNORE INTO study_runs VALUES (?,?,?)", run)
    if db.execute("SELECT * FROM study_runs WHERE logical=?", run[:1]).fetchone() != run:
        raise ValueError("Run protocol or canonical state directory changed")
    _check_local_evidence(db, run[1], Path(run[2]), facts.get("interrupted_attempts"))
    if db.execute(
        """SELECT 1 FROM batches WHERE (NOT ? OR attempt NOT IN (SELECT attempt FROM study_segments))
                    AND gross IS NOT NULL AND
                    (covered IS NULL OR gross != covered OR evidence IS NULL OR trim(evidence)='')""",
        (operating,),
    ).fetchone():
        raise ValueError("An earlier gross charge lacks full verified credit coverage")
    unsettled = db.execute("SELECT attempt,held FROM batches WHERE gross IS NULL").fetchall()
    reconciled = facts["reconciled_attempts"]
    if not isinstance(reconciled, dict) or not nonempty(reconciled, (a for a, _ in unsettled)):
        raise ValueError("Need provider evidence for every outstanding attempt")
    held = sum(value for _, value in unsettled)
    (gross,) = db.execute("SELECT COALESCE(SUM(gross),0) FROM batches").fetchone()
    (campaign,) = db.execute("""SELECT COALESCE(SUM(COALESCE(gross,held)),0) FROM batches
                               JOIN study_segments USING(attempt)""").fetchone()
    original_credit = accounting.micro(first["eligible_usd"], ROUND_FLOOR) - accounting.micro(
        first["other_obligations_usd"]
    )
    current_credit = accounting.micro(facts["eligible_usd"], ROUND_FLOOR) - accounting.micro(
        facts["other_obligations_usd"]
    )
    headroom = accounting.micro(auth["headroom_usd"])
    available = min(
        original_credit - gross - held - headroom,
        current_credit - held - headroom,
        accounting.micro(auth["gross_cap_usd"], ROUND_FLOOR) - campaign,
    )
    if operating:
        category = "init" if initial else "train" if train_steps else "evaluate"
        if (
            plan["phase"] == "diagnostic"
            and eval_cases
            and (eval_cases != 64 or manifest["panel"] != "development")
        ):
            raise ValueError("Diagnostic requires the scheduled 64-case development evaluation")
        endpoint = 0 if initial else manifest["until"] if train_steps else manifest["step"]
        study_funding.prepare(
            db, plan, auth, facts, attempt, bound, original_credit, now, (category, endpoint)
        )
    elif bound > available:
        raise ValueError("Insufficient unreserved cumulative credit or campaign budget")
    db.execute(
        "INSERT INTO study_segments VALUES (?,?,?,?,?)",
        (attempt, run[1], json.dumps(facts, allow_nan=False), digest(facts), "reserved"),
    )
    # Old qualification status/settlement readers and reservations see new liabilities.
    db.execute("INSERT INTO batches VALUES (?,?,?,NULL,NULL,NULL,NULL,?)", (attempt, run[1], bound, deadline))
    return deadline


def _observe_operating_review(plan, auth, facts):
    if not study_funding.enabled(auth):
        return
    if (
        plan["binding"] != auth["binding"]
        or facts["binding"] != auth["binding"]
        or plan["protocol_sha256"] not in auth["protocol_hashes"]
        or auth.get("owner_approved") is not True
        or not timedelta()
        <= datetime.now(UTC) - accounting.timestamp(facts["checked_at"])
        < timedelta(hours=1)
        or not nonempty(facts, ("account_evidence", "project_name_id_evidence"))
    ):
        raise ValueError("Observation requires current verified account and frozen binding")
    with accounting.transaction() as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='study_authority'").fetchone():
            frozen = db.execute("SELECT auth FROM study_authority").fetchone()
            if frozen and json.loads(frozen[0]) != auth:
                raise ValueError("Observation differs from frozen campaign authority")
        _original(db, plan["binding"])
        _check_history(db)
        study_funding.observe(db, auth, facts)


def record_operating_review(plan, auth, facts):
    """Record an account observation without admitting a segment or opening a session."""
    if not accounting.DB.is_file() or not study_funding.enabled(auth):
        raise ValueError("Original operating ledger required")
    with (accounting.STATE / "study-dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _observe_operating_review(plan, auth, facts)


@contextmanager
def segment(plan, attempt, *, train_steps, eval_cases, initial, authorization, review, run_dir):
    auth, facts = load(authorization), load(review)
    if not accounting.DB.is_file():
        raise ValueError("Original qualification account ledger is required for dispatch")
    with (accounting.STATE / "study-dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _observe_operating_review(plan, auth, facts)
        with accounting.transaction() as db:
            deadline = _reserve(db, plan, attempt, auth, facts, train_steps, eval_cases, initial, run_dir)
        active = ACTIVE.set((plan["protocol_sha256"], attempt, deadline))
        status = "failed"
        try:
            yield deadline
            status = "closed"
        finally:
            ACTIVE.reset(active)
            with accounting.transaction() as db:
                _seal_local_evidence(db, plan["protocol_sha256"], Path(run_dir).resolve(), attempt)
                db.execute("UPDATE study_segments SET status=? WHERE attempt=?", (status, attempt))


def _active(plan, attempt):
    lease = ACTIVE.get()
    if lease is None or lease[:2] != (plan["protocol_sha256"], attempt) or time.time() >= lease[2]:
        raise ValueError("No current bound segment reservation")


def reserved_prices(plan, attempt):
    _active(plan, attempt)
    with accounting.transaction() as db:
        row = db.execute(
            "SELECT facts FROM study_segments WHERE attempt=? AND protocol=?",
            (attempt, plan["protocol_sha256"]),
        ).fetchone()
        auth = json.loads(db.execute("SELECT auth FROM study_authority").fetchone()[0])
        facts = json.loads(row[0])
        pricing = {
            "prices": {k: facts[k] for k in PRICE_KEYS},
            "non_token_upper_usd": facts["non_token_upper_usd"],
        }
        if study_funding.enabled(auth):
            (receipt,) = db.execute(
                "SELECT receipt FROM operating_admissions WHERE attempt=?", (attempt,)
            ).fetchone()
            pricing.update(
                checkpoint_policy=study_funding.POLICY,
                known_non_token_upper_usd=facts["known_non_token_upper_usd"],
                campaign_admission_micro_usd=json.loads(receipt),
            )
        return pricing


def _session(rest, plan, session_id, attempt=None):
    from tinker.types import SessionSearchRequest

    binding = plan["binding"]
    request = SessionSearchRequest(session_id=session_id, project_ids=[binding["project_id"]])
    rows = rest.search_sessions(request).result(timeout=120).sessions
    if len(rows) != 1:
        raise ValueError("Missing or ambiguous owned project session")
    session = rows[0]
    metadata = session.user_metadata or {}
    if (
        session.session_id != session_id
        or session.project_id != binding["project_id"]
        or metadata.get("plan") != plan["protocol_sha256"]
        or (attempt is not None and metadata.get("attempt") != attempt)
    ):
        raise ValueError("Provider session project or provenance differs")
    return session


def verify_binding(service, plan, attempt):
    """Read back caller identity and the actual SDK-created session before model work."""
    _active(plan, attempt)
    rest = service.create_rest_client()
    identity = rest.whoami().result(timeout=120)
    if (identity.org_urn, identity.user_urn) != (
        plan["binding"]["organization_id"],
        plan["binding"]["account_id"],
    ):
        raise ValueError("Provider organization/account differs from the frozen binding")
    sid = service.holder.get_session_id()
    _session(rest, plan, sid, attempt)
    with accounting.transaction() as db:
        db.execute("INSERT INTO study_sessions VALUES (?,?)", (sid, attempt))
    _reconcile_deletions(rest)
    return sid


def _remote(rest, path):
    from tinker.types import ParsedCheckpointTinkerPath

    run = ParsedCheckpointTinkerPath.from_tinker_path(path).training_run_id
    page = rest.list_checkpoints(run).result(timeout=120)
    if page.cursor is not None and (
        page.cursor.offset != 0 or len(page.checkpoints) != page.cursor.total_count
    ):
        raise ValueError("Incomplete provider checkpoint inventory")
    items = page.checkpoints
    matches = [x.model_dump(mode="json") for x in items if x.tinker_path == path]
    if len(matches) > 1:
        raise ValueError("Ambiguous checkpoint readback")
    return matches[0] if matches else None


def _reconcile_deletions(rest):
    with accounting.transaction() as db:
        pending = db.execute("SELECT path FROM study_deletions WHERE confirmed=0").fetchall()
    for (path,) in pending:
        if _remote(rest, path) is not None:
            raise ValueError("Checkpoint deletion unresolved; retain storage exposure and inspect provider")
        with accounting.transaction() as db:
            db.execute("UPDATE study_deletions SET confirmed=1 WHERE path=?", (path,))


def _owned_boundary(rest, plan, boundary):
    roles = {"actor", "critic"} if plan["algorithm"] == "ppo-mc" else {"actor"}
    if set(boundary["states"]) != roles:
        raise ValueError("Checkpoint boundary lacks required role state")
    step = boundary["step"]
    checkpoints = [("actor", "sampler", boundary["snapshot"])]
    checkpoints.extend((role, "training", item) for role, item in boundary["states"].items())
    paths = []
    from tinker.types import ParsedCheckpointTinkerPath

    for role, kind, item in checkpoints:
        path = item["tinker_path"]
        parsed = ParsedCheckpointTinkerPath.from_tinker_path(path)
        run = parsed.training_run_id
        sid, separator, _ = run.rpartition(":train:")
        if (
            not separator
            or item["public"]
            or parsed.checkpoint_type != kind
            or item["checkpoint_type"] != kind
            or item["user_metadata"] != {"plan": digest(plan), "role": role, "step": str(step)}
            or accounting.timestamp(item["expires_at"]) <= datetime.now(UTC)
            or _remote(rest, path) != item
        ):
            raise ValueError("Missing, expired or foreign checkpoint boundary")
        with accounting.transaction() as db:
            owner = db.execute(
                """SELECT attempt FROM study_sessions JOIN study_segments USING(attempt)
                                  WHERE session=? AND protocol=?""",
                (sid, plan["protocol_sha256"]),
            ).fetchone()
        if owner is None:
            raise ValueError("Checkpoint producer is outside the campaign ledger")
        _session(rest, plan, sid, owner[0])
        if run not in rest.get_session(sid, access_scope="owned").result(timeout=120).training_run_ids:
            raise ValueError("Checkpoint training run is outside owned session")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate boundary checkpoint")
    return paths


def rotate(rest, plan, attempt, previous, successor):
    """Retire obsolete states only under the serial lease, after the successor was sealed.

    All sampling futures and state saves have completed at this entry point. Fresh
    operator evidence excludes external consumers. An ambiguous delete is read back
    before future work and never resent. Provider TTL also bounds orphan lifetimes.
    """
    _active(plan, attempt)
    if previous is None or previous["step"] in {0, plan["target_updates"], *plan["evaluation_steps"]}:
        return
    if successor["step"] != previous["step"] + 1:
        raise ValueError("Checkpoint successor must be the next complete boundary")
    _owned_boundary(rest, plan, successor)
    paths = _owned_boundary(rest, plan, previous)
    for path in paths:
        _active(plan, attempt)
        with accounting.transaction() as db:
            db.execute(
                "INSERT INTO study_deletions(path,protocol,attempt) VALUES (?,?,?)",
                (path, plan["protocol_sha256"], attempt),
            )
        rest.delete_checkpoint_from_tinker_path(path).result(timeout=120)
    _reconcile_deletions(rest)


def settle(attempt, evidence):
    if (
        evidence.get("attempt") != attempt
        or evidence.get("all_operations_billed") is not True
        or evidence.get("storage_liability_closed") is not True
        or not nonempty(evidence, ("billing_evidence", "applied_credit_evidence", "session_closure_evidence"))
    ):
        raise ValueError("Require final billing, coverage, storage and session-closure evidence")
    gross = accounting.micro(evidence["gross_usd"])
    covered = accounting.micro(evidence["applied_credit_usd"], ROUND_FLOOR)
    if covered > gross:
        raise ValueError("Credit exceeds gross usage")
    with (accounting.STATE / "study-dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with accounting.transaction() as db:
            previous = db.execute(
                """SELECT s.protocol,b.gross FROM study_segments s JOIN batches b USING(attempt)
                                     WHERE attempt=?""",
                (attempt,),
            ).fetchone()
            if previous is None or previous[0] != evidence["protocol_sha256"] or previous[1] is not None:
                raise ValueError("Missing, mismatched or already settled study segment")
            study_funding.record_fee(db, attempt, evidence, gross)
            record = json.dumps(evidence, allow_nan=False)
            db.execute("INSERT INTO study_settlements VALUES (?,?)", (attempt, record))
            db.execute(
                "UPDATE batches SET gross=?,covered=?,evidence=? WHERE attempt=?",
                (gross, covered, record, attempt),
            )


def account_status(readback=False):
    if not accounting.DB.is_file():
        return {"campaign_initialized": False}
    with sqlite3.connect(f"file:{accounting.DB}?mode=ro", uri=True) as db:
        gross, held, credit, unsettled = db.execute("""SELECT SUM(gross),
                COALESCE(SUM(CASE WHEN gross IS NULL THEN held ELSE 0 END),0), SUM(covered),
                COUNT(*)-COUNT(gross) FROM batches""").fetchone()
        totals = {
            "account_held_usd": usd(held),
            "settled_gross_usd": None if gross is None else usd(gross),
            "posted_credit_applied_usd": None if credit is None else usd(credit),
            "unsettled_reservations": unsettled,
        }
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='study_authority'").fetchone():
            return {"campaign_initialized": False, **totals}
        (raw,) = db.execute("SELECT auth FROM study_authority").fetchone()
        auth = json.loads(raw)
        if study_funding.enabled(auth):
            gross, credit, fees, held = study_funding.amounts(db)
            payments, observed = db.execute(
                "SELECT MAX(payments), MAX(fees) FROM operating_observations WHERE authority=?",
                (digest(auth),),
            ).fetchone()
            totals.update(
                study_gross_usd=usd(gross),
                study_applied_credits_usd=usd(credit),
                study_noncredit_service_usd=usd(gross - credit),
                study_known_holds_usd=usd(held),
                cash_payments_at_review_usd=usd(payments),
                settled_checkpoint_fees_usd=usd(fees),
                checkpoint_fees_at_review_usd=usd(max(fees, observed)),
                unsettled_observed_checkpoint_fees_usd=usd(max(0, observed - fees)),
                unresolved_checkpoint_reserve_usd=usd(max(0, study_funding.RESERVE - max(fees, observed))),
            )
        if readback:
            import tinker

            if os.getenv("TINKER_BASE_URL"):
                raise ValueError("Use the qualified provider endpoint")
            with (accounting.STATE / "study-dispatch.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                rest = tinker.RestClient()  # SDK 0.40.1 metadata client opens no training session.
                who = rest.whoami().result(timeout=120)
                if (who.org_urn, who.user_urn) != (
                    auth["binding"]["organization_id"],
                    auth["binding"]["account_id"],
                ):
                    raise ValueError("Readback account differs from the frozen campaign")
                _reconcile_deletions(rest)
        (pending,) = db.execute("SELECT count(*) FROM study_deletions WHERE confirmed=0").fetchone()
        return {
            "campaign_initialized": True,
            **totals,
            "pending_checkpoint_deletions": pending,
            "choices": dict(db.execute("SELECT kind,phase FROM study_choices")),
            "gross_cap_usd": auth["gross_cap_usd"],
            "expires_at": auth["expires_at"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("proposal", help="Offline workload, historical-rate projection and worst case")
    for key in PRICE_KEYS:
        p.add_argument("--" + key.replace("_", "-"), required=True)
    p.add_argument("--non-token-per-segment", required=True)
    p.add_argument("--final-cases", type=int, default=256)
    sub.add_parser(
        "templates", help="Offline, deliberately incomplete campaign authorization and review JSON"
    )
    status = sub.add_parser("status", help="Account-wide ledger totals and pending checkpoint deletions")
    status.add_argument(
        "--readback", action="store_true", help="Explicit hosted metadata lookup for pending deletes"
    )
    observation = sub.add_parser(
        "observe", help="Persist a fresh operating account review without admitting work"
    )
    for name in ("plan", "authorization", "review"):
        observation.add_argument(name, type=Path)
    settlement = sub.add_parser(
        "settle", help="Record final gross usage and applied credit in the original ledger"
    )
    settlement.add_argument("attempt")
    settlement.add_argument("evidence", type=Path)
    args = parser.parse_args()
    if args.action == "observe":
        record_operating_review(load(args.plan), load(args.authorization), load(args.review))
        print(json.dumps({"observed": True}))
        return
    if args.action == "status":
        print(json.dumps(account_status(args.readback), indent=2))
        return
    if args.action == "settle":
        settle(args.attempt, load(args.evidence))
        print(json.dumps({"settled": args.attempt}))
        return
    result = (
        templates()
        if args.action == "templates"
        else proposal({k: getattr(args, k) for k in PRICE_KEYS}, args.non_token_per_segment, args.final_cases)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
