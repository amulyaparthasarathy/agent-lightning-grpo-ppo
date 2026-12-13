"""Credential-free journal, analysis and delivery tests with synthetic calculator receipts."""

import copy
import json
import sqlite3
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from companion import study_tracking as tracking
from companion.study_analysis import Collection, compare, paired
from companion.study_execution import Journal, _publish
from companion.study_plan import freeze
from experiment.matched_contract import digest


class MockHistory:
    def __init__(self):
        self.rows = None
        self.appends = 0
        self.mode = "ok"
        self.lost = None

    def history(self):
        return self.rows

    def open(self, existing):
        if not existing:
            self.rows = {}

    def append(self, r):
        self.appends += 1
        if self.mode == "ambiguous":
            self.lost = r
            raise OSError("synthetic delayed remote acknowledgement")
        self.rows[r["key"]] = digest(r)
        if self.mode == "lost-response":
            raise OSError("synthetic response lost after remote acceptance")

    def close(self):
        pass


def synthetic_run(directory):
    """A miniature journal on a real frozen schedule. Synthetic samples have two generated tokens."""
    plan = freeze("ppo-mc", 101, "diagnostic")
    directory.mkdir()
    for folder in ("attempts", "boundaries", "evaluations"):
        (directory / folder).mkdir()
    _publish(directory / "plan.json", plan)
    prev = None
    for step in (0, 1):
        attempt = f"fixture{step}"
        out = directory / "attempts" / attempt
        out.mkdir()
        _publish(
            out / "attempt.json",
            dict(
                plan=plan["protocol_sha256"],
                attempt=attempt,
                segment_id=step + 1,
                action="train",
                from_step=0,
                until=step,
                panel=None,
                step=None,
            ),
        )
        _publish(
            out / "pricing.json",
            dict(
                prices=dict(prefill_per_m="0.1", sample_per_m="0.5", train_per_m="0.737"),
                non_token_upper_usd="1.00",
            ),
        )
        journal = Journal(out, plan, step + 1)
        if step:
            for case in plan["groups"][0]:
                for k in range(4):
                    identity = f"training-1/{case}/{k}"
                    sequence = f"sample-{case}-{k}"
                    reward = int(k > 1)
                    journal(
                        "sample_requested",
                        episode=identity,
                        turn=0,
                        prompt=[1],
                        messages=[{"content": "fixture question"}],
                    )
                    journal(
                        "sample_received",
                        episode=identity,
                        turn=0,
                        sample=dict(
                            policy="fixture/sampler0",
                            sequence_id=sequence,
                            prompt=[1],
                            tokens=[2, 3],
                            stop="length" if k == 0 else "stop",
                        ),
                    )
                    if k == 3:
                        journal(
                            "agent_message",
                            episode=identity,
                            message=dict(
                                type="ToolCallRequestEvent",
                                content=[
                                    dict(id="tool-0", name="calculate", arguments='{"expression":"1+1"}')
                                ],
                            ),
                        )
                        journal(
                            "agent_message",
                            episode=identity,
                            message=dict(
                                type="ToolCallExecutionEvent",
                                content=[
                                    dict(call_id="tool-0", name="calculate", is_error=False, content="2")
                                ],
                            ),
                        )
                    journal(
                        "terminal",
                        episode=identity,
                        reward=reward,
                        policy="fixture/sampler0",
                        case_id=case,
                        answer=str(reward),
                    )
                    journal(
                        "training_row",
                        episode=identity,
                        sequence=sequence,
                        collection=1,
                        policy="fixture/sampler0",
                        reward=reward,
                        inputs=[1, 2],
                        start=0,
                        targets=[2, 3],
                        old_logprobs=[-1, -1],
                        weight=1 / 64,
                        old_values=[0.5, 0.5],
                        advantages=[reward - 0.5, reward - 0.5],
                    )
            for role in ("critic", "actor"):
                journal("objective", collection=1, role=role, loss=0.125)
                journal(
                    "optimizer_ack",
                    collection=1,
                    role=role,
                    receipt=dict(metrics={"unclipped_grad_l2:mean": 0.1}),
                )
            journal(
                "policy_ratio",
                collection=1,
                tokens=64,
                ratio_sum=64,
                ratio_min=1,
                ratio_max=1,
                changed_surrogate_tokens=0,
                outside_clip_tokens=0,
            )
        states = {}
        for role, kind in (("actor", "training"), ("critic", "training"), ("actor", "sampler")):
            saved = dict(
                tinker_path=f"fixture/{kind}{step}" if kind == "sampler" else f"fixture/{role}{step}",
                checkpoint_type=kind,
                user_metadata=dict(plan=digest(plan), step=str(step), role=role),
            )
            journal("checkpoint", step=step, role=role, checkpoint=saved)
            if kind == "sampler":
                sampler = saved
            else:
                states[role] = saved
        boundary = dict(
            plan=plan["protocol_sha256"],
            step=step,
            schedule_sha256=plan["schedule_sha256"],
            states=states,
            snapshot=sampler,
            previous=digest(prev) if prev else None,
            process="fixture-train-process",
            **journal.seal(),
        )
        _publish(
            directory / "boundaries" / f"step-{step}.json", dict(data=boundary, digest=digest(boundary))
        )
        _publish(out / "outcome.json", dict(state="paused"))
        prev = boundary
    return plan


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_public_import_provenance_and_idempotency(self):
        with patch.dict(sys.modules, wandb=None, tinker=None):
            args = ["import", "--output", str(self.root)]
            self.assertEqual(tracking.main(args)["imported"], 3)
            before = {f.name: f.read_bytes() for f in self.root.iterdir()}
            self.assertEqual(tracking.main(args)["imported"], 3)
            self.assertEqual(before, {f.name: f.read_bytes() for f in self.root.iterdir()})
            records = tracking.read(self.root / "qualification-workshop-ppo-mc.json")
            original = next(
                r
                for r in tracking.read(tracking.DEFAULT_EVIDENCE)
                if r["kind"] == "workshop" and r["algorithm"] == "ppo-mc"
            )
            self.assertEqual(records["config"]["source_repair"], original["repair"])
            self.assertEqual(records["config"]["original_start"], original["start"])
            self.assertEqual(records["config"]["original_end"], original["end"])
            self.assertTrue(records["config"]["imported"])
            comparison = compare([records], "development")[0]
            self.assertIsNone(comparison["between_seed_sample_sd"])
            self.assertEqual(len(comparison["by_seed"][9001]["paired"]), 64)

    def test_explicit_sync_lost_append_both_outcomes(self):
        p = tracking.import_qualification(tracking.DEFAULT_EVIDENCE)[0]
        # A remote row becomes visible after the caller lost its response.
        remote = MockHistory()
        remote.mode = "ambiguous"
        factory = lambda cfg: remote
        with self.assertRaises(OSError):
            tracking.synchronize(p, self.root, factory)
        self.assertEqual(remote.appends, 1)
        with self.assertRaisesRegex(ValueError, "Unknown append outcome"):
            tracking.synchronize(p, self.root, factory)
        self.assertEqual(remote.appends, 1)
        remote.rows[remote.lost["key"]] = digest(remote.lost)
        remote.mode = "ok"
        self.assertEqual(tracking.synchronize(p, self.root, factory)["appended"], len(p["records"]) - 1)
        self.assertEqual(tracking.synchronize(p, self.root, factory)["appended"], 0)
        other = copy.deepcopy(p)
        other["records"][0]["metrics"]["actor_step"] = 900
        with self.assertRaisesRegex(ValueError, "differ"):
            tracking.synchronize(other, self.root, factory)

    def test_reviewed_definitive_absence_is_specific_to_pending_intent(self):
        p = tracking.import_qualification(tracking.DEFAULT_EVIDENCE)[0]
        remote = MockHistory()
        remote.mode = "ambiguous"
        with self.assertRaises(OSError):
            tracking.synchronize(p, self.root, lambda _: remote)
        with sqlite3.connect(next(self.root.glob("*/delivery.sqlite"))) as db:
            key, nonce = db.execute("SELECT key,nonce FROM intents").fetchone()
        review = dict(
            key=key,
            nonce=nonce,
            record_sha256=digest(remote.lost),
            wandb=p["config"]["wandb"],
            prior_writer_and_queue_closed=True,
            provider_confirmed_non_delivery=True,
            provider_evidence="synthetic definitive rejection",
        )
        with self.assertRaisesRegex(ValueError, "Unknown append outcome"):
            tracking.synchronize(p, self.root, lambda _: remote, resolution=dict(review, nonce="old-nonce"))
        with self.assertRaises(OSError):
            tracking.synchronize(p, self.root, lambda _: remote, resolution=review)
        with self.assertRaisesRegex(ValueError, "Unknown append outcome"):
            tracking.synchronize(p, self.root, lambda _: remote, resolution=review)
        with sqlite3.connect(next(self.root.glob("*/delivery.sqlite"))) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM resolutions").fetchone(), (1,))
        self.assertEqual(remote.appends, 2)

    def test_wandb_client_contract_with_service_double(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        p = tracking.import_qualification(tracking.DEFAULT_EVIDENCE)[0]
        cfg = p["config"]
        sdk = MagicMock()
        with patch.dict(sys.modules, wandb=sdk):
            sink = tracking.WandbSink(cfg)
        run = sdk.init.return_value
        run.id, run.entity, run.project = (cfg["wandb"][k] for k in ("id", "entity", "project"))
        sink.open(existing=False)
        self.assertEqual(sdk.init.call_args.kwargs["resume"], "never")
        self.assertEqual(sdk.init.call_args.kwargs["id"], cfg["wandb"]["id"])
        sink.append(p["records"][0])
        logged = run.log.call_args.args[0]
        self.assertEqual(logged["actor_step"], 1)
        self.assertEqual(logged["journal_sha256"], digest(p["records"][0]))
        self.assertEqual(logged["episodes_seen"], 32)
        self.assertEqual(logged["published/group_rewards"], sdk.Table.return_value)
        api = sdk.Api.return_value
        api.runs.return_value = [
            SimpleNamespace(
                id=run.id, config={"journal_config_sha256": digest(cfg)}, scan_history=lambda: [logged]
            )
        ]
        self.assertEqual(sink.history(), {logged["journal_key"]: logged["journal_sha256"]})
        api.runs.return_value[0].config = {}
        with self.assertRaisesRegex(ValueError, "occupied"):
            sink.history()
        sink.open(existing=True)
        self.assertEqual(sdk.init.call_args.kwargs["resume"], "must")
        sink.close()
        run.finish.assert_called_once()

    def test_client_collision_and_writer(self):
        p = tracking.import_qualification(tracking.DEFAULT_EVIDENCE)[0]
        dest = p["config"]["wandb"]
        d = self.root / digest([dest[k] for k in ("entity", "project", "id")])
        d.mkdir()
        with (
            tracking.writer_lock(d / "writer.lock"),
            self.assertRaisesRegex(ValueError, "Another tracking writer"),
        ):
            tracking.synchronize(p, self.root, lambda _: self.fail("Should not open remote"))
        remote = MockHistory()
        remote.rows = {"stranger": "stranger-sha"}
        with self.assertRaisesRegex(ValueError, "Unknown remote row"):
            tracking.synchronize(p, self.root, lambda _: remote)
        self.assertEqual(remote.appends, 0)

    def test_offline_metrics_and_trajectory_from_frozen_run(self):
        run = self.root / "run"
        plan = synthetic_run(run)
        journals = list(run.glob("attempts/*/events.jsonl"))
        before = [sha256(p.read_bytes()).hexdigest() for p in journals]
        with (
            patch.dict(sys.modules, wandb=None, tinker=None),
            patch(
                "companion.study_execution.execute",
                side_effect=AssertionError("Tracking dispatched training"),
            ),
        ):
            p = tracking.study_package(plan, run)
            m = next(r["metrics"] for r in p["records"] if r["key"] == "training-1")
            self.assertEqual(
                (m["actor_step"], m["critic_step"], m["episodes_seen"], m["sampled_tokens"]), (1, 1, 32, 64)
            )
            self.assertEqual(
                (
                    m["mixed_group_fraction"],
                    m["truncated_per_turn"],
                    m["valid_per_request"],
                    m["successful_per_execution"],
                ),
                (1, 0.25, 1, 1),
            )
            self.assertEqual(
                (m["advantage_generated_token"]["count"], m["critic_mse"], m["explained_variance"]),
                (64, 0.25, 0),
            )
            self.assertIsNone(m["prior_predictor_mse"])
            self.assertEqual(m["policy_ratio"]["outside_clip_tokens"], 0)
            self.assertEqual(m["role_optimizer_calls"], {"actor": 1, "critic": 1})
            self.assertEqual(m["next_sampler"], "fixture/sampler1")
            self.assertEqual(p["attempt_manifest"][-1]["cost"]["training_token_compute_estimate"], 64 * 9)
            tr = tracking.trajectory(plan, run, "early")
            self.assertEqual(tr["optimizer_order"], ["critic", "actor"])
            self.assertEqual(tr["episode_weight"], 1 / 32)
            self.assertEqual(tr["refreshed_sampler"], "fixture/sampler1")
            remote = MockHistory()
            remote.mode = "lost-response"
            with self.assertRaises(OSError):
                tracking.synchronize(p, self.root, lambda _: remote)
            remote.mode = "ok"
            tracking.synchronize(p, self.root, lambda _: remote)
            self.assertEqual(len(remote.rows), len(p["records"]))
            self.assertEqual(tracking.synchronize(p, self.root, lambda _: remote)["appended"], 0)
            self.assertEqual(before, [sha256(f.read_bytes()).hexdigest() for f in journals])

    def test_sealed_receipt_tampering_and_final_isolation(self):
        run = self.root / "run"
        plan = synthetic_run(run)
        final = run / "evaluations/final-0.json"
        final.write_text("secret final outcomes that must never even be parsed during progress")
        tracking.study_package(plan, run)
        final.unlink()
        with self.assertRaisesRegex(ValueError, "Final report"):
            tracking.study_package(plan, run, include_final=True)
        j = run / "attempts/fixture1/events.jsonl"
        j.write_bytes(j.read_bytes().replace(b'"reward":0', b'"reward":1', 1))
        with self.assertRaisesRegex(ValueError, "hash differs"):
            tracking.study_package(plan, run)

    def test_case_uncertainty_vs_seeds_and_conditions(self):
        a = paired({"x": 1, "y": 0}, {"x": 0, "y": 1})
        self.assertEqual((a["gains"], a["regressions"], a["paired_case_se"]), (1, 1, 1))

        def result(seed, backend, delta):
            m = dict(a, mean_change=delta)
            return dict(
                config=dict(
                    seed=seed,
                    target_updates=100,
                    logical_run_id="x",
                    comparison_condition=dict(provider=backend, algorithm="grpo"),
                ),
                records=[tracking.record("final-100", m)],
            )

        packages = [
            result(11, "hosted-tinker", -0.5),
            result(22, "hosted-tinker", 0.5),
            result(11, "modal", 0.0),
        ]
        rows = compare(packages, "final")
        self.assertEqual([r["seed_count"] for r in rows], [2, 1])
        self.assertAlmostEqual(rows[0]["between_seed_sample_sd"], 0.5**0.5)
        self.assertRaisesRegex(
            ValueError, "Duplicate training seed", compare, [*packages, packages[0]], "final"
        )

    def test_zero_and_previous_predictor(self):
        stats = Collection()
        for r in [1, 1]:
            stats.values.add(0.5)
            stats.residual.add(0.5)
            stats.returns.add(r)
        m = stats.summary(0.75, 10)
        self.assertEqual(
            (m["critic_mse"], m["prior_predictor_mse"], m["prior_return_positions"]), (0.25, 0.0625, 10)
        )
        self.assertIsNone(m["explained_variance"])
        self.assertIsNone(m["valid_per_request"])

    def test_ledger_readback_separates_pending_from_observed(self):
        path = self.root / "ledger"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE batches(attempt,plan,held,gross,covered)")
            db.executemany(
                "INSERT INTO batches VALUES(?,?,?,?,?)",
                [("x", "p", 2000000, None, None), ("y", "p", 1000000, 100000, 100000)],
            )
        records = tracking.accounting_rows(
            path, {"protocol_sha256": "p"}, [{"attempt": "x"}, {"attempt": "y"}]
        )
        self.assertEqual([r["key"] for r in records], ["reservation-x", "reservation-y", "settlement-y"])
        self.assertEqual(records[-1]["metrics"]["observed_credits_usd"], "0.100000")
        denied = dict(attempt="never-submitted", state="admission_denied", submitted={}, session_ids=[])
        self.assertEqual(tracking.accounting_rows(path, {"protocol_sha256": "p"}, [denied]), [])
        with self.assertRaisesRegex(ValueError, "No accounting record"):
            tracking.accounting_rows(
                path, {"protocol_sha256": "p"}, [dict(denied, submitted={"asample": 1})]
            )


if __name__ == "__main__":
    unittest.main()
