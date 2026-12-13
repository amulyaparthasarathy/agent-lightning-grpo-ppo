"""Offline ledger and pinned SDK-shaped storage/session fixtures; no provider calls."""

import json
import multiprocessing
import os
import sqlite3
import unittest
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from companion import accounting as ledger
from companion import study_accounting as study

PRICES = {"prefill_per_m": ".10", "sample_per_m": ".50", "train_per_m": ".737"}


class Receipt:
    def __init__(self, value):
        self.value = value

    def result(self, timeout):
        return self.value


def lease_probe(plan, options, queue):
    try:
        with study.segment(plan, "competitor", **options):
            queue.put("unexpected admission")
    except BlockingIOError:
        queue.put("locked")


class AccountTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.enterContext(patch.multiple(ledger, STATE=self.dir, DB=self.dir / "ledger.sqlite3"))
        self.binding = {
            "project_id": "proj-synthetic",
            "account_id": "user-synthetic",
            "organization_id": "org-synthetic",
            "project_name": "agentic-rl-lab",
        }
        self.plan = {
            "binding": self.binding,
            "phase": "diagnostic",
            "protocol_sha256": "1" * 64,
            "algorithm": "ppo-mc",
            "logical_run_id": "unit",
            "ttl_seconds": study.TTL,
            "target_updates": 100,
            "evaluation_steps": [0, 10, 20, 40, 60, 80, 100],
        }
        self.now = datetime.now(UTC)
        self.auth = {
            "kind": "tinker-learning-campaign-v1",
            "owner_approved": True,
            "owner_evidence": "fixture",
            "starts_at": (self.now - timedelta(hours=1)).isoformat(),
            "expires_at": (self.now + timedelta(days=14)).isoformat(),
            "binding": self.binding,
            "gross_cap_usd": 200,
            "headroom_usd": 25,
            "protocol_hashes": [self.plan["protocol_sha256"]],
        }
        self.review = dict(
            binding=self.binding,
            checked_at=self.now.isoformat(),
            eligible_usd=250,
            other_obligations_usd=0,
            no_overage_required=True,
            covered_operations_verified=True,
            credit_expiry=(self.now + timedelta(days=20)).isoformat(),
            storage_headroom_bytes=12 * 10**9,
            storage_free_slots=12,
            non_token_upper_usd="1",
            non_token_evidence="fixture",
            account_evidence="fixture",
            project_name_id_evidence="fixture",
            no_external_checkpoint_consumers=True,
            no_outstanding_provider_work=True,
            reconciled_attempts={},
            **PRICES,
        )
        self.directory = self.dir / "one"
        self.directory.mkdir()
        self.a = self.dir / "authorization.json"
        self.r = self.dir / "review.json"
        history = study.load(study.EVIDENCE / "qualification.json")
        plans = [
            history[1]["plan"],
            history[0]["plan"],
            history[2]["repair"]["original_plan"],
            history[2]["plan"],
        ]
        holds = study.load(study.EVIDENCE / "closeout.json")["batch_holds_usd"]
        with ledger.transaction() as db:
            db.execute(
                "INSERT INTO reviews(facts) VALUES (?)",
                (
                    json.dumps(
                        {
                            "account_reference": self.binding["organization_id"],
                            "eligible_usd": 250,
                            "other_obligations_usd": 0,
                        }
                    ),
                ),
            )
            for i, (plan, held) in enumerate(zip(plans, holds, strict=True)):
                key = f"fixture-obligation-{i}"
                db.execute(
                    "INSERT INTO batches VALUES(?,?,?,NULL,NULL,NULL,NULL,?)",
                    (key, plan, ledger.micro(held), 0),
                )
                self.review["reconciled_attempts"][key] = "fixture provider receipts"
        self.opts = {
            "train_steps": 0,
            "eval_cases": 64,
            "initial": False,
            "authorization": self.a,
            "review": self.r,
            "run_dir": self.directory,
        }

    def admit(self, name="A", **opts):
        self.a.write_text(json.dumps(self.auth))
        self.r.write_text(json.dumps(self.review))
        options = {**self.opts, **opts}
        folder = options["run_dir"] / "attempts" / name
        if not folder.exists():
            folder.mkdir(parents=True)
            (folder / "attempt.json").write_text(
                json.dumps({"plan": self.plan["protocol_sha256"], "attempt": name})
            )
            (folder / "events.jsonl").touch()
        return study.segment(self.plan, name, **options)

    def receipt(self, attempt):
        folder = self.directory / "attempts" / attempt
        (folder / "events.jsonl").write_text('{"event":"fixture"}\n')

    def test_bounds_and_new_workload(self):
        old_plan = {"groups": [range(8)] * 100, "attempts": 4, "evaluation": range(64), "max_turns": 3}
        for alg, approx in (("ppo-mc", "202.78"), ("grpo", "72.36")):
            old = ledger.bounds({**old_plan, "algorithm": alg}, {**PRICES, "batch_non_token_usd": 0})
            self.assertAlmostEqual(old / 1e6, float(approx), places=2)
            bound = study.cost(study.tokens(alg, 100, 128), PRICES)
            probes = Decimal(4 * 3072 if alg == "ppo-mc" else 0) * Decimal(PRICES["train_per_m"]) / 1000000
            self.assertEqual(ledger.micro(bound + probes), old)
        proposal = study.proposal(PRICES, 0)["conditions"]
        self.assertEqual(proposal["main"]["training_episodes"], 19200)
        self.assertEqual(proposal["main"]["gross_bound_usd"], "836.134506")
        self.assertEqual(proposal["balanced_fallback"]["training_episodes"], 9600)
        self.assertEqual(proposal["diagnostic"]["final_episodes"], 0)

    def test_lease_survives_competing_process(self):
        with self.admit():
            self.receipt("A")
            ctx = multiprocessing.get_context("fork")
            queue = ctx.Queue()
            child = ctx.Process(target=lease_probe, args=(self.plan, self.opts, queue))
            child.start()
            child.join(10)
            self.assertEqual(child.exitcode, 0)
            self.assertEqual(queue.get(timeout=3), "locked")
        with ledger.transaction() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM batches").fetchone(), (5,))

    def test_shared_gross_prior_liabilities_and_failed_attempts(self):
        self.review["eligible_usd"] = "38.5"  # $12.493639 prior, $25 held out; eval+non-token > remaining
        with self.assertRaisesRegex(ValueError, "unreserved"), self.admit():
            self.fail()
        self.review["eligible_usd"] = 250
        self.auth["gross_cap_usd"] = "1.20"
        with self.assertRaisesRegex(RuntimeError, "interrupted"), self.admit():
            self.receipt("A")
            raise RuntimeError("interrupted")
        with self.assertRaisesRegex(ValueError, "outstanding attempt"), self.admit("B"):
            self.fail()
        self.review["reconciled_attempts"]["A"] = "provider closed, charges delayed"
        with self.assertRaisesRegex(ValueError, "unreserved"), self.admit("B"):
            self.fail()
        self.auth["gross_cap_usd"] = 200
        with self.assertRaisesRegex(ValueError, "different frozen"), self.admit("B"):
            self.fail()
        with ledger.transaction() as db:
            self.assertGreater(db.execute("SELECT held FROM batches WHERE attempt='A'").fetchone()[0], 10**6)
            self.assertEqual(
                db.execute("SELECT status FROM study_segments WHERE attempt='A'").fetchone(), ("failed",)
            )

    def test_balanced_choice_requires_completed_pairs_and_locks_target(self):
        from companion.study_plan import freeze

        def frozen(phase, seed, algo="grpo"):
            return freeze(algo, seed, phase, source="b" * 40, binding=self.binding)

        main = frozen("main", 11)
        choices = study._paired_conditions(main, "main")
        auth = {"protocol_hashes": [p["protocol_sha256"] for p in choices]}
        d = {
            "phase": "main",
            "owner_evidence": "fixture",
            "budget_and_time_evidence": "fixture",
            "independent_of_scores": True,
        }
        with ledger.transaction() as db:
            study._tables(db)
            with self.assertRaisesRegex(ValueError, "balanced budget"):
                study._phase_gate(db, main, auth, {})
            with self.assertRaisesRegex(ValueError, "every frozen"):
                study._phase_gate(
                    db, main, {"protocol_hashes": auth["protocol_hashes"][1:]}, {"phase_decision": d}
                )
            with self.assertRaisesRegex(ValueError, "Complete the preceding"):
                study._phase_gate(db, main, auth, {"phase_decision": d})
            for prior in study._paired_conditions(main, "diagnostic"):
                db.execute(
                    "INSERT INTO study_runs VALUES (?,?,?)",
                    (
                        prior["logical_run_id"],
                        prior["protocol_sha256"],
                        str(self.dir / prior["logical_run_id"]),
                    ),
                )
            with (
                patch(
                    "companion.study_execution.status",
                    return_value={"evaluation_complete": False, "reconciliation_required": None},
                ),
                self.assertRaisesRegex(ValueError, "incomplete evaluation"),
            ):
                study._phase_gate(db, main, auth, {"phase_decision": d})
            with patch(
                "companion.study_execution.status",
                return_value={"evaluation_complete": True, "reconciliation_required": None},
            ):
                study._phase_gate(db, main, auth, {"phase_decision": d})
            study._phase_gate(db, choices[-1], auth, {})
            with self.assertRaisesRegex(ValueError, "frozen campaign choice"):
                study._phase_gate(db, frozen("fallback", 33), auth, {})
            with self.assertRaisesRegex(ValueError, "balanced budget"):
                study._phase_gate(db, frozen("extension", 44), auth, {})

    def test_interrupted_process_reconciliation_is_journal_bound(self):
        with self.admit():
            self.receipt("A")
        with ledger.transaction() as db:
            db.execute("UPDATE study_segments SET status='reserved' WHERE attempt='A'")
            db.execute("DELETE FROM study_anchors WHERE protocol=?", (self.plan["protocol_sha256"],))
        self.review["reconciled_attempts"]["A"] = "closed with unposted usage"
        with self.assertRaisesRegex(ValueError, "hash-bound provider"), self.admit("B"):
            self.fail()
        journal = self.directory / "attempts/A/events.jsonl"
        self.review["interrupted_attempts"] = {
            "A": {
                "journal_sha256": study.file_hash(journal),
                "provider_evidence": "fixture matched accepted operation receipts and output tokens",
                "provider_operations_match_journal": True,
                "no_active_consumers": True,
            }
        }
        with self.admit("B"):
            self.receipt("B")
        self.assertTrue(study.account_status()["campaign_initialized"])

    def test_phase_transition_reconciles_completed_interrupted_prior(self):
        from companion.study_plan import freeze

        # A last evaluation can be sealed before a killed process closes its ledger
        # segment. Repeating that completed evaluation is a local no-op, so the
        # next phase must accept the same hash-bound reconciliation as a resume.
        for phase, seed, preceding in (("main", 11, "diagnostic"), ("extension", 44, "main")):
            with self.subTest(phase=phase), ledger.transaction() as db:
                study._tables(db)
                plan = freeze("grpo", seed, phase, source="b" * 40, binding=self.binding)
                auth = {
                    "protocol_hashes": [
                        p["protocol_sha256"] for p in study._paired_conditions(plan, phase)
                    ]
                }
                facts = {
                    "phase_decision": {
                        "phase": phase,
                        "owner_evidence": "fixture",
                        "budget_and_time_evidence": "fixture",
                        "independent_of_scores": True,
                    }
                }
                priors = study._paired_conditions(plan, preceding)
                for prior in priors:
                    directory = self.dir / prior["logical_run_id"]
                    db.execute(
                        "INSERT INTO study_runs VALUES (?,?,?)",
                        (prior["logical_run_id"], prior["protocol_sha256"], str(directory)),
                    )
                prior = priors[-1]
                attempt = f"interrupted-{preceding}-final-evaluation"
                folder = self.dir / prior["logical_run_id"] / "attempts" / attempt
                folder.mkdir(parents=True)
                (folder / "attempt.json").write_text(
                    json.dumps({"plan": prior["protocol_sha256"], "attempt": attempt})
                )
                journal = folder / "events.jsonl"
                journal.write_text('{"event":"evaluation_completed"}\n')
                db.execute(
                    "INSERT INTO study_segments VALUES (?,?,?,?,?)",
                    (attempt, prior["protocol_sha256"], "{}", attempt, "reserved"),
                )
                db.execute(
                    "INSERT INTO batches VALUES (?,?,?,NULL,NULL,NULL,NULL,?)",
                    (attempt, prior["protocol_sha256"], 1234567, 0),
                )
                proof = {
                    "provider_operations_match_journal": True,
                    "no_active_consumers": True,
                    "provider_evidence": "fixture confirms completed evaluation and closed session",
                    "journal_sha256": study.file_hash(journal),
                }
                with patch(
                    "companion.study_execution.status",
                    return_value={"evaluation_complete": True, "reconciliation_required": None},
                ):
                    for interrupted in ({}, {attempt: {**proof, "journal_sha256": "0" * 64}}):
                        with self.assertRaisesRegex(ValueError, "hash-bound provider"):
                            study._phase_gate(db, plan, auth, {**facts, "interrupted_attempts": interrupted})
                        self.assertEqual(
                            db.execute(
                                "SELECT status FROM study_segments WHERE attempt=?", (attempt,)
                            ).fetchone(),
                            ("reserved",),
                        )
                    study._phase_gate(db, plan, auth, {**facts, "interrupted_attempts": {attempt: proof}})
                self.assertEqual(
                    db.execute("SELECT status FROM study_segments WHERE attempt=?", (attempt,)).fetchone(),
                    ("interrupted-reconciled",),
                )
                self.assertEqual(
                    db.execute("SELECT held,gross FROM batches WHERE attempt=?", (attempt,)).fetchone(),
                    (1234567, None),
                )

    def test_settlement_and_coverage(self):
        with self.admit():
            self.receipt("A")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "final provider"), ledger.transaction() as db:
            db.execute("UPDATE batches SET gross=0 WHERE attempt='A'")
        e = {
            "attempt": "A",
            "protocol_sha256": self.plan["protocol_sha256"],
            "gross_usd": ".10",
            "applied_credit_usd": "0",
            "all_operations_billed": True,
            "storage_liability_closed": True,
            "billing_evidence": "posted fixture",
            "applied_credit_evidence": "zero applied fixture",
            "session_closure_evidence": "closed fixture",
        }
        with self.assertRaisesRegex(ValueError, "Require final"):
            study.settle("A", {**e, "storage_liability_closed": False})
        study.settle("A", e)
        with self.assertRaisesRegex(ValueError, "coverage"), self.admit("B"):
            self.fail()

    def test_reservation_requires_prepared_journal_and_current_owner_authority(self):
        admission = self.admit()
        folder = self.directory / "attempts/A"
        (folder / "events.jsonl").unlink()
        with self.assertRaises(FileNotFoundError), admission:
            self.fail()
        (folder / "events.jsonl").touch()
        self.auth["expires_at"] = self.now.isoformat()
        with self.assertRaisesRegex(ValueError, "current separate"), self.admit():
            self.fail()
        self.auth["expires_at"] = (self.now + timedelta(days=2)).isoformat()
        self.auth["owner_approved"] = False
        with self.assertRaisesRegex(ValueError, "current separate"), self.admit():
            self.fail()
        self.assertFalse(study.account_status()["campaign_initialized"])

    def test_unsettled_original_ledger_has_no_posted_bill(self):
        status = study.account_status()
        self.assertEqual(status["account_held_usd"], "12.493639")
        self.assertEqual(status["unsettled_reservations"], 4)
        self.assertIsNone(status["settled_gross_usd"])
        self.assertIsNone(status["posted_credit_applied_usd"])
        with ledger.transaction() as db:
            db.execute(
                "UPDATE batches SET held=CASE WHEN held=1270779 THEN 2716978 ELSE 1270779 END WHERE held IN (1270779,2716978)"
            )
        with self.assertRaisesRegex(ValueError, "qualification reservations"), self.admit():
            self.fail()

    def test_expiry_account_missing_history_and_storage(self):
        original = self.review.copy()
        for changes in (
            {"storage_free_slots": 5},
            {"storage_headroom_bytes": 5 * 10**9},
            {"credit_expiry": self.now.isoformat()},
            {"checked_at": (self.now - timedelta(hours=2)).isoformat()},
            {"no_external_checkpoint_consumers": False},
            {"no_outstanding_provider_work": False},
            {"binding": {**self.binding, "account_id": "other"}},
        ):
            self.review = {**original, **changes}
            with (
                self.subTest(changes=changes),
                self.assertRaises(ValueError),
                self.admit(train_steps=10, eval_cases=0),
            ):
                self.fail()
        self.review = original
        with ledger.transaction() as db:
            db.execute("DELETE FROM batches WHERE attempt='fixture-obligation-1'")
        with self.assertRaisesRegex(ValueError, "qualification reservations"), self.admit():
            self.fail()

    def test_run_path_and_immutable_ledger_evidence(self):
        with self.admit():
            self.receipt("A")
        self.review["reconciled_attempts"]["A"] = "fixture closed"
        with self.assertRaisesRegex(ValueError, "directory"), self.admit("B", run_dir=self.dir / "new"):
            self.fail()
        (self.directory / "attempts/A/events.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "evidence differs"), self.admit("B"):
            self.fail()

    def make_service(self):
        rest = MagicMock()
        holder = NS(get_session_id=lambda: "session")
        service = NS(holder=holder, create_rest_client=lambda: rest)
        session = NS(
            session_id="session",
            project_id=self.binding["project_id"],
            user_metadata={"plan": self.plan["protocol_sha256"], "attempt": "A"},
        )
        rest.search_sessions.return_value = Receipt(NS(sessions=[session]))
        rest.whoami.return_value = Receipt(
            NS(org_urn=self.binding["organization_id"], user_urn=self.binding["account_id"])
        )
        return service, rest, session

    def test_actual_pinned_project_filter_and_account_readback(self):
        service, rest, session = self.make_service()
        with self.admit(), patch.dict(os.environ, TINKER_PROJECT_ID="changed"):
            self.receipt("A")
            self.assertEqual(study.reserved_prices(self.plan, "A")["prices"], PRICES)
            session.project_id = "wrong"
            with self.assertRaisesRegex(ValueError, "project"):
                study.verify_binding(service, self.plan, "A")
            session.project_id = self.binding["project_id"]
            rest.whoami.return_value = Receipt(NS(org_urn="wrong", user_urn=self.binding["account_id"]))
            with self.assertRaisesRegex(ValueError, "organization"):
                study.verify_binding(service, self.plan, "A")
            rest.whoami.return_value = Receipt(
                NS(org_urn=self.binding["organization_id"], user_urn=self.binding["account_id"])
            )
            self.assertEqual(study.verify_binding(service, self.plan, "A"), "session")
            request = rest.search_sessions.call_args.args[0]
            self.assertEqual(request.project_ids, [self.binding["project_id"]])
            self.assertEqual(request.owner.type, "own")

    def test_rotation_missing_foreign_expired_successor_and_delayed_deletion(self):
        from tinker.types import Checkpoint

        service, rest, _ = self.make_service()
        inventory = {}
        rest.get_session.return_value = Receipt(NS(training_run_ids=["session:train:0", "session:train:1"]))
        rest.list_checkpoints.side_effect = lambda run: Receipt(
            NS(
                cursor=None,
                checkpoints=[c for c in inventory.values() if c.tinker_path.startswith(f"tinker://{run}/")],
            )
        )
        # Simulate accepted-but-still-visible asynchronous deletion.
        rest.delete_checkpoint_from_tinker_path.side_effect = lambda path: Receipt(None)

        def boundary(step):
            b = {"step": step, "states": {}}
            for model, role, kind, segment in (
                (0, "actor", "sampler", "sampler_weights"),
                (0, "actor", "training", "weights"),
                (1, "critic", "training", "weights"),
            ):
                path = f"tinker://session:train:{model}/{segment}/{role}-{step}"
                item = Checkpoint(
                    checkpoint_id=f"{segment}/{role}-{step}",
                    checkpoint_type=kind,
                    time=self.now,
                    tinker_path=path,
                    size_bytes=100,
                    expires_at=self.now + timedelta(days=7),
                    user_metadata={"plan": study.digest(self.plan), "role": role, "step": str(step)},
                )
                inventory[path] = item
                if kind == "sampler":
                    b["snapshot"] = item.model_dump(mode="json")
                else:
                    b["states"][role] = item.model_dump(mode="json")
            return b

        one, two = boundary(1), boundary(2)
        with self.admit():
            self.receipt("A")
            study.verify_binding(service, self.plan, "A")
            study.rotate(rest, self.plan, "A", boundary(0), one)
            for broken in (
                {**two, "states": {"actor": two["states"]["actor"]}},
                {**two, "snapshot": {**two["snapshot"], "public": True}},
                {**two, "snapshot": {**two["snapshot"], "expires_at": self.now.isoformat()}},
                {**two, "snapshot": {**two["snapshot"], "user_metadata": {"plan": "different"}}},
            ):
                with self.assertRaises(ValueError):
                    study.rotate(rest, self.plan, "A", one, broken)
            rest.delete_checkpoint_from_tinker_path.assert_not_called()
            with self.assertRaisesRegex(ValueError, "deletion unresolved"):
                study.rotate(rest, self.plan, "A", one, two)
            self.assertEqual(rest.delete_checkpoint_from_tinker_path.call_count, 3)
            with self.assertRaisesRegex(ValueError, "deletion unresolved"):
                study._reconcile_deletions(rest)
            for call in rest.delete_checkpoint_from_tinker_path.call_args_list:
                del inventory[call.args[0]]
            study._reconcile_deletions(rest)
            study._reconcile_deletions(rest)
            self.assertEqual(rest.delete_checkpoint_from_tinker_path.call_count, 3)
            with ledger.transaction() as db:
                self.assertEqual(db.execute("SELECT SUM(confirmed) FROM study_deletions").fetchone(), (3,))
