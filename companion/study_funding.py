"""Operating limits for the original qualification account's shared checkpoint contingency.

All ledger amounts are integer microdollars. Provider readbacks remain operator evidence.
No function in this module initiates a payment or changes provider settings.
"""

import json
from datetime import timedelta
from decimal import ROUND_FLOOR

from companion import accounting as ledger

POLICY = "checkpoint-contingency-v1"
RESERVE = ledger.micro(20)
CASH_LIMIT = ledger.micro(50)
DIAGNOSTIC_LIMIT = ledger.micro(105)


def enabled(auth):
    policy = auth.get("checkpoint_policy")
    if policy not in (None, POLICY):
        raise ValueError("Unknown checkpoint pricing policy")
    return policy == POLICY


def amounts(db):
    """Final gross, promotional credit, final checkpoint fees and open known-cost holds."""
    return db.execute(
        """SELECT COALESCE(SUM(b.gross),0), COALESCE(SUM(b.covered),0),
                  COALESCE(SUM(f.checkpoint_fee),0),
                  COALESCE(SUM(CASE WHEN b.gross IS NULL THEN b.held ELSE 0 END),0)
           FROM operating_admissions a JOIN batches b USING(attempt)
           LEFT JOIN operating_fees f USING(attempt)"""
    ).fetchone()


def observe(db, auth, facts):
    """Persist fresh billing observations even if the following reservation is denied."""
    from experiment.matched_contract import digest

    db.execute("""CREATE TABLE IF NOT EXISTS operating_observations (
        authority TEXT, checked REAL, payments INTEGER, fees INTEGER, facts TEXT,
        PRIMARY KEY(authority,checked))""")
    authority = digest(auth)
    checked = ledger.timestamp(facts["checked_at"]).timestamp()
    payments = ledger.micro(facts["campaign_cash_payments_usd"])
    fees = ledger.micro(facts["campaign_checkpoint_fees_observed_usd"])
    raw = json.dumps(facts, sort_keys=True, allow_nan=False)
    last = db.execute(
        """SELECT checked,payments,fees,facts FROM operating_observations
                      WHERE authority=? ORDER BY checked DESC LIMIT 1""",
        (authority,),
    ).fetchone()
    if last:
        if checked == last[0] and raw == last[3]:
            return
        if checked <= last[0] or payments < last[1] or fees < last[2]:
            raise ValueError("Stale or decreasing campaign billing evidence")
        earlier = json.loads(last[3])
        if (
            any(
                earlier.get(k) is not True
                for k in ("no_unexplained_charges", "published_rates_match", "free_storage_verified")
            )
            or earlier.get("checkpoint_operation_rate_usd") is not None
            or earlier.get("storage_rate_usd_per_gb_month") is None
            or ledger.micro(earlier["storage_rate_usd_per_gb_month"]) != 0
            or earlier.get("auto_recharge_mode") not in ("off", "threshold")
        ) and not str(facts.get("billing_resolution_evidence") or "").strip():
            raise ValueError("Recorded billing conflict requires resolution evidence")
    db.execute(
        "INSERT INTO operating_observations VALUES (?,?,?,?,?)", (authority, checked, payments, fees, raw)
    )


def prepare(db, plan, auth, facts, attempt, bound, original_credit, now, work):
    if (
        ledger.micro(auth["checkpoint_contingency_usd"]) != RESERVE
        or not 0 <= ledger.micro(auth["cash_cap_usd"]) <= CASH_LIMIT
        or not 0 < ledger.micro(auth["diagnostic_cap_usd"]) <= DIAGNOSTIC_LIMIT
    ):
        raise ValueError("Invalid operating authorization")
    if (
        facts.get("checkpoint_operation_rate_usd", "missing") is not None
        or facts.get("non_token_upper_usd", "missing") is not None
        or facts.get("unpriced_operations") != ["checkpoint_save", "checkpoint_load", "checkpoint_rotation"]
    ):
        raise ValueError("New checkpoint tariff or incompatible verified-price claim; investigate")
    if any(
        facts.get(k) is not True
        for k in (
            "known_operations_credit_eligible",
            "published_rates_match",
            "usage_reconciled",
            "no_unexplained_charges",
            "free_storage_verified",
        )
    ) or any(
        not isinstance(facts.get(k), str) or not facts[k].strip()
        for k in (
            "payment_evidence",
            "checkpoint_price_evidence",
            "storage_price_evidence",
        )
    ):
        raise ValueError("Missing operating funding, tariff or payment evidence")
    if facts.get("storage_rate_usd_per_gb_month") is None or ledger.micro(
        facts["storage_rate_usd_per_gb_month"]
    ):
        raise ValueError("Operating policy requires verified zero storage rate")
    if ledger.micro(facts["known_non_token_upper_usd"]) != 0:
        raise ValueError("Unexpected non-token charge; review the applicable tariff")
    phase = plan["phase"]
    if phase not in ("diagnostic", "main", "fallback"):
        raise ValueError("Phase outside operating campaign")
    if phase == "diagnostic":
        cutoff = ledger.timestamp(auth["diagnostic_admit_before"])
        if now >= cutoff or cutoff + timedelta(hours=12) > ledger.timestamp(auth["diagnostic_complete_by"]):
            raise ValueError("Diagnostic lease cannot fit admission window")
    db.execute("""CREATE TABLE IF NOT EXISTS operating_admissions (
               attempt TEXT PRIMARY KEY, phase TEXT, protocol TEXT, work TEXT, endpoint INTEGER,
               payments INTEGER, fee_observed INTEGER, receipt TEXT)""")
    db.execute("CREATE TABLE IF NOT EXISTS operating_fees (attempt TEXT PRIMARY KEY, checkpoint_fee INTEGER)")
    gross, credits, settled_fees, held = amounts(db)
    if db.execute("""SELECT 1 FROM batches b JOIN operating_fees f USING(attempt)
                  WHERE b.gross - f.checkpoint_fee > b.held""").fetchone():
        raise ValueError("Settled known cost exceeded its bound; investigate tariff")
    previous_payments, previous_fees = db.execute(
        "SELECT COALESCE(MAX(payments),0),COALESCE(MAX(fee_observed),0) FROM operating_admissions"
    ).fetchone()
    payments = ledger.micro(facts["campaign_cash_payments_usd"])
    # Prepaid principal is cash already spent. Only its verified unused portion can fund new usage.
    prepaid = ledger.micro(facts["unused_campaign_prepaid_usd"], ROUND_FLOOR)
    fee_observed = ledger.micro(facts["campaign_checkpoint_fees_observed_usd"])
    cash_cap = ledger.micro(auth["cash_cap_usd"], ROUND_FLOOR)
    if (
        payments < previous_payments
        or payments > cash_cap
        or prepaid > payments
        or fee_observed < max(previous_fees, settled_fees)
        or fee_observed >= RESERVE
    ):
        raise ValueError("Payment or checkpoint contingency exhausted or inconsistent")
    # A posted but unsettled fee still occupies the original pool. Only fee amounts already
    # included in final gross reduce the additional pool counted below.
    reserve = RESERVE - settled_fees
    cap = ledger.micro(auth["gross_cap_usd"], ROUND_FLOOR)
    if phase == "diagnostic":
        cap = min(cap, ledger.micro(auth["diagnostic_cap_usd"], ROUND_FLOOR))
    exposure = gross + held + reserve + bound
    if exposure > cap:
        raise ValueError("Insufficient operating campaign or diagnostic allowance")
    protected = ledger.micro(auth["headroom_usd"])
    eligible = ledger.micro(facts["eligible_usd"], ROUND_FLOOR) - ledger.micro(facts["other_obligations_usd"])
    history_held, history_gross = db.execute(
        """SELECT COALESCE(SUM(CASE WHEN gross IS NULL THEN held ELSE 0 END),0), COALESCE(SUM(gross),0)
           FROM batches WHERE attempt NOT IN (SELECT attempt FROM operating_admissions)"""
    ).fetchone()
    credit = min(eligible, original_credit - history_gross - credits) - history_held - protected
    if credit + prepaid < 0:
        raise ValueError("Existing funding below protected headroom")
    mode = facts["auto_recharge_mode"]
    if mode == "threshold":
        threshold = ledger.micro(facts["auto_recharge_threshold_usd"])
        if eligible - history_held - held - reserve - bound <= threshold:
            raise ValueError("Admission could trigger automatic replenishment")
    elif mode != "off":
        raise ValueError("Unresolved automatic payment behavior")
    shortfall = max(0, held + reserve + bound - credit)
    if shortfall > prepaid and not (
        facts.get("protected_credit_floor_verified") is True
        and facts.get("direct_paid_fallback_verified") is True
        and str(facts.get("credit_floor_evidence") or "").strip()
    ):
        raise ValueError("Credit-first charges could consume protected headroom")
    # The fee pool can be credit-ineligible even when every token is covered.
    # Both cash scenarios include the same fee pool. Budget only their maximum.
    possible_noncredit = max(
        shortfall, 0 if facts.get("checkpoint_credit_coverage_verified") is True else reserve
    )
    cash_used = max(payments, gross - credits + prepaid)
    future_cash = max(0, possible_noncredit - prepaid)
    if cash_used + future_cash > cash_cap:
        raise ValueError("Insufficient verified paid fallback")
    category, endpoint = work
    if phase == "diagnostic":
        if endpoint not in {"init": (0,), "train": (10, 20), "evaluate": (0, 10, 20)}[category]:
            raise ValueError("Unscheduled diagnostic endpoint")
        targets = dict(
            db.execute(
                """SELECT endpoint,COUNT(*) FROM operating_admissions
               WHERE protocol=? AND work=? GROUP BY endpoint""",
                (plan["protocol_sha256"], category),
            )
        )
        if endpoint in targets and (
            sum(n - 1 for n in targets.values()) or not str(facts.get("recovery_evidence") or "").strip()
        ):
            raise ValueError("Diagnostic recovery allowance or cause evidence missing")
    receipt = {
        "settled_gross": gross,
        "posted_credits": credits,
        "held": held,
        "bound": bound,
        "unresolved_checkpoint_reserve": RESERVE - fee_observed,
        "unsettled_checkpoint_fees": fee_observed - settled_fees,
        "operating_exposure": exposure,
        "cash_exposure": cash_used + future_cash,
        "cash_payments": payments,
        "unused_prepaid": prepaid,
        "settled_noncredit_service": gross - credits,
        "historical_holds": history_held,
        "protected_headroom": protected,
    }
    db.execute(
        "INSERT INTO operating_admissions VALUES (?,?,?,?,?,?,?,?)",
        (
            attempt,
            phase,
            plan["protocol_sha256"],
            category,
            endpoint,
            payments,
            fee_observed,
            json.dumps(receipt, sort_keys=True),
        ),
    )


def record_fee(db, attempt, evidence, gross):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='operating_admissions'").fetchone():
        return
    if db.execute("SELECT 1 FROM operating_admissions WHERE attempt=?", (attempt,)).fetchone():
        fee = ledger.micro(evidence["final_checkpoint_fee_usd"])
        if fee > gross:
            raise ValueError("Checkpoint fee exceeds settled gross")
        db.execute("INSERT INTO operating_fees VALUES (?,?)", (attempt, fee))
