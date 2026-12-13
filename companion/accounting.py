"""One private, transactional ledger per Workbench user for this Tinker assignment."""

import argparse
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import json
from pathlib import Path
import sqlite3
import time

STATE = Path.home() / ".local/state/agent-lightning/tinker-calculator"
DB = STATE / "ledger.sqlite3"


def micro(value, rounding=ROUND_CEILING):
    d = Decimal(str(value))
    if not d.is_finite() or d < 0:
        raise ValueError("Expected a nonnegative USD amount")
    return int((d * 1_000_000).to_integral_value(rounding=rounding))


@contextmanager
def transaction():
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(DB, timeout=30, isolation_level=None)
    try:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS reviews (id INTEGER PRIMARY KEY, facts TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS batches
                   (attempt TEXT PRIMARY KEY, plan TEXT, held INTEGER, gross INTEGER, covered INTEGER,
                    evidence TEXT, review_id INTEGER UNIQUE, deadline REAL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS phases
                   (attempt TEXT, phase TEXT, PRIMARY KEY(attempt, phase))""")
        yield db
        db.commit()
    finally:
        db.close()


def timestamp(value):
    t = datetime.fromisoformat(value)
    if t.utcoffset() is None:
        raise ValueError("Account times require a UTC offset")
    return t


def same_day_credit(facts):
    checked_day = timestamp(facts["checked_at"]).astimezone(UTC).date().isoformat()
    return (
        facts.get("operator_verified_credit_only_today") is True
        and facts.get("storage_plan") == "free"
        and facts.get("no_payment_method") is True
        and facts.get("authorization_date_utc") == checked_day
    )


def review(facts):
    for field in ("account_reference", "evidence", "storage_plan", "checked_at"):
        if not facts.get(field):
            raise ValueError(f"Missing verified account field {field}")
    for field in (
        "eligible_usd",
        "closeout_usd",
        "other_obligations_usd",
        "prefill_per_m",
        "sample_per_m",
        "train_per_m",
        "batch_non_token_usd",
    ):
        micro(facts[field])
    if any(micro(facts[k]) == 0 for k in ("train_per_m", "prefill_per_m", "sample_per_m")):
        raise ValueError("Record gross prices before credits")
    if (
        facts["no_overage_required"] is not True
        or (facts.get("covered_operations_verified") is not True and not same_day_credit(facts))
        or facts["storage_plan"] not in ("free", "existing-paid")
        or facts["storage_headroom_bytes"] <= 0
        or facts["storage_free_slots"] <= 0
    ):
        raise ValueError("Verify credit coverage, storage and overage settings")
    if not facts.get("expiry") and not same_day_credit(facts):
        raise ValueError("An expiry or explicit same-day credit authorization is required")
    if facts.get("expiry") and timestamp(facts["expiry"]) <= timestamp(facts["checked_at"]):
        raise ValueError("Credit has expired")
    with transaction() as db:
        first = db.execute("SELECT facts FROM reviews ORDER BY id LIMIT 1").fetchone()
        if first and json.loads(first[0])["account_reference"] != facts["account_reference"]:
            raise ValueError("Assignment ledger belongs to a different account")
        unsettled = {r[0] for r in db.execute("SELECT attempt FROM batches WHERE gross IS NULL")}
        if any(not facts.get("reconciled_attempts", {}).get(a) for a in unsettled):
            raise ValueError("Record outstanding provider operation/checkpoint state before a new batch")
        db.execute("INSERT INTO reviews(facts) VALUES (?)", (json.dumps(facts, allow_nan=False),))


def bounds(plan, facts, remaining_eval=None, start_step=0):
    ntrain = sum(map(len, plan["groups"][start_step:])) * plan["attempts"]
    samples = ((1 if start_step else 2) * len(plan["evaluation"]) + ntrain) * plan["max_turns"]
    roles = 1 + 2 * (plan["algorithm"] == "ppo-mc")
    # Old forward + SDK custom forward + backward. Each critic row has two targets.
    train_tokens = ntrain * 3 * (2048 + 1024) * 3 * roles
    # Final critic identity probe before and after independent reload: two target rows each.
    train_tokens += 4 * (2048 + 1024) * (roles > 1)
    if remaining_eval is not None:
        samples = remaining_eval * plan["max_turns"]
        train_tokens = 2 * (2048 + 1024) * (roles > 1)
    token_cost = (
        samples * (2048 * Decimal(str(facts["prefill_per_m"])) + 1024 * Decimal(str(facts["sample_per_m"])))
        + train_tokens * Decimal(str(facts["train_per_m"]))
    ) / 1_000_000
    return micro(token_cost) + micro(facts["batch_non_token_usd"])


def reserve(attempt, plan_hash, plan, remaining_eval=None, start_step=0):
    with transaction() as db:
        row = db.execute("SELECT id,facts FROM reviews ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            raise ValueError("Missing verified account review")
        facts = json.loads(row[1])
        now = datetime.now(UTC)
        if not timedelta(0) <= now - timestamp(facts["checked_at"]) < timedelta(hours=1):
            raise ValueError("Refresh balance, concurrent use, prices and storage headroom")
        first = json.loads(db.execute("SELECT facts FROM reviews ORDER BY id LIMIT 1").fetchone()[0])
        ceiling = min(
            micro(250), micro(first["eligible_usd"], ROUND_FLOOR) - micro(first["other_obligations_usd"])
        )
        spent, held = db.execute(
            "SELECT coalesce(sum(gross),0),coalesce(sum(CASE WHEN gross IS NULL THEN held END),0) FROM batches"
        ).fetchone()
        available = micro(facts["eligible_usd"], ROUND_FLOOR) - micro(facts["other_obligations_usd"])
        limit = min(ceiling - spent - held, available - held) - micro(facts["closeout_usd"])
        cost = bounds(plan, facts, remaining_eval, start_step)
        # Each checkpoint capped at 1 GB by readback. Include intermediates and an emergency save.
        steps, roles = len(plan["groups"]), 1 + (plan["algorithm"] == "ppo-mc")
        slots = (steps - start_step + 1) + (steps - start_step) * roles + roles + 1
        if remaining_eval is not None:
            slots = 1
        if facts["storage_free_slots"] < slots or facts["storage_headroom_bytes"] < slots * 10**9:
            raise ValueError("Insufficient checkpoint storage headroom")
        deadline = now + timedelta(hours=8)
        if same_day_credit(facts):
            day_start = (
                timestamp(facts["checked_at"])
                .astimezone(UTC)
                .replace(hour=0, minute=0, second=0, microsecond=0)
            )
            deadline = min(deadline, day_start + timedelta(days=1))
        if facts.get("expiry"):
            deadline = min(
                deadline, timestamp(facts["expiry"]) - timedelta(seconds=plan["ttl_seconds"] + 1800)
            )
        if cost > limit or deadline <= now:
            raise ValueError("Insufficient unreserved credit or expiry margin")
        db.execute(
            "INSERT INTO batches VALUES (?,?,?,NULL,NULL,NULL,?,?)",
            (attempt, plan_hash, cost, row[0], deadline.timestamp()),
        )
        return cost, deadline.timestamp()


def check_account(attempt, org):
    with transaction() as db:
        (facts,) = db.execute(
            "SELECT facts FROM reviews JOIN batches ON reviews.id=batches.review_id WHERE attempt=?",
            (attempt,),
        ).fetchone()
        if json.loads(facts)["account_reference"] != org:
            raise ValueError("Connected account differs from the verified credit account")


def begin_phase(attempt, plan_hash, phase):
    with transaction() as db:
        row = db.execute("SELECT plan,deadline,gross FROM batches WHERE attempt=?", (attempt,)).fetchone()
        if not row or row[0] != plan_hash or row[1] <= time.time() or row[2] is not None:
            raise ValueError("Invalid or expired reservation")
        db.execute("INSERT INTO phases VALUES (?,?)", (attempt, phase))
        return row[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("review").add_argument("facts", type=Path)
    sub.add_parser("status")
    settle = sub.add_parser("settle")
    for name in ("attempt", "gross", "credit", "evidence"):
        settle.add_argument(name)
    args = p.parse_args()
    if args.action == "review":
        review(json.loads(args.facts.read_text()))
    with transaction() as db:
        if args.action == "settle":
            gross, covered = micro(args.gross), micro(args.credit)
            if covered > gross or not args.evidence.strip():
                raise ValueError("Invalid settlement")
            if (
                db.execute(
                    "UPDATE batches SET gross=?,covered=?,evidence=? WHERE attempt=? AND gross IS NULL",
                    (gross, covered, args.evidence, args.attempt),
                ).rowcount
                != 1
            ):
                raise ValueError("Missing or already settled reservation")
        print(
            json.dumps(
                dict(
                    reviews=db.execute("SELECT count(*) FROM reviews").fetchone()[0],
                    batches=db.execute("SELECT attempt,held,gross,covered FROM batches").fetchall(),
                    unit="micro USD",
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
