import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from companion import study
from companion import study_plan as plans
from companion.study_panel import LEGACY, MANIFEST
from experiment.matched_contract import digest
from experiment.matched_holdout import normalized, overlaps


class ProtocolTests(unittest.TestCase):
    def test_full_shuffled_passes_and_declared_workload(self):
        schedules = []
        total = {
            "training_episodes": 0,
            "development_episodes": 0,
            "final_episodes": 0,
            "actor_updates": 0,
            "critic_updates": 0,
        }
        for seed in (11, 22, 33):
            grpo, ppo = [plans.freeze(a, seed) for a in ("grpo", "ppo-mc")]
            self.assertEqual(grpo["groups"], ppo["groups"])
            self.assertEqual((grpo["questions_per_update"], grpo["group_size"]), (8, 4))
            self.assertNotEqual(grpo["seeds"]["actor_sampling"], ppo["seeds"]["actor_sampling"])
            self.assertEqual(len(set(ppo["seeds"].values())), len(ppo["seeds"]))
            ids = set(plans.read(LEGACY)["files"]["train_main.parquet"]["case_ids"])
            for i in range(0, 96, 32):
                self.assertEqual({x for g in grpo["groups"][i : i + 32] for x in g}, ids)
            self.assertTrue(all(len(g) == len(set(g)) == 8 for g in grpo["groups"]))
            self.assertNotEqual(grpo["groups"][:32], grpo["groups"][32:64])
            self.assertEqual(digest(grpo["groups"]), grpo["schedule_sha256"])
            schedules.append(grpo["schedule_sha256"])
            for plan in (grpo, ppo):
                for key in total:
                    total[key] += plans.workload(plan)[key]
        self.assertEqual(len(set(schedules)), 3)
        self.assertEqual(list(total.values()), [19200, 2688, 3072, 600, 300])
        diagnostic = plans.freeze("ppo-mc", 101, "diagnostic")
        self.assertEqual(diagnostic["evaluation_steps"], [0, 10, 20])
        self.assertEqual(plans.workload(diagnostic)["training_episodes"], 640)
        self.assertEqual(plans.workload(diagnostic)["final_episodes"], 0)
        self.assertEqual(plans.freeze("grpo", 11, "fallback")["target_updates"], 50)
        self.assertEqual(plans.freeze("grpo", 44, "extension")["target_updates"], 100)

    def test_explicit_binding_and_immutable_identity(self):
        binding = {
            "organization_id": "org-example",
            "account_id": "account-example",
            "project_id": "pj-example",
        }
        p = plans.freeze("ppo-mc", 22, binding=binding)
        with patch.dict("os.environ", {"TINKER_PROJECT_ID": "a-different-project"}):
            self.assertEqual(plans.validate(p)["binding"]["project_id"], "pj-example")
        self.assertNotEqual(p["wandb"]["id"], plans.freeze("ppo-mc", 22)["wandb"]["id"])
        p["groups"].reverse()
        with self.assertRaises(ValueError):
            plans.validate(p)
        for bad in ({"project_id": "only-one-id"}, {**binding, "project_id": "agentic-rl-lab"}):
            with self.assertRaises(ValueError):
                plans.freeze("grpo", 11, binding=bad)
        for phase, seed in (("main", 44), ("diagnostic", 11), ("extension", 33)):
            with self.assertRaises(ValueError):
                plans.freeze("grpo", seed, phase)

    def test_panel_audit_dispositions(self):
        self.assertEqual(normalized(" TWO  Apples "), "two apples")
        self.assertTrue(overlaps("a bag has 5 apples", "a bag has 12 apples"))
        self.assertTrue(overlaps("the box holds seven oranges", "the box holds seven orange"))
        self.assertFalse(overlaps("how many seats?", "factor the polynomial"))
        self.assertEqual(len(plans.read(MANIFEST)["excluded_before_cutoff"]), 48)

    def test_rehashed_target_change_is_still_rejected(self):
        p = plans.freeze("ppo-mc", 11)
        del p["protocol_sha256"]
        p["target_updates"] = 10
        p["protocol_sha256"] = digest(p)
        with self.assertRaisesRegex(ValueError, "Frozen condition"):
            plans.validate(p)

    def test_split_commitments_and_offline_cli(self):
        manifest = plans.read(MANIFEST)
        self.assertEqual(len(set(manifest["case_ids"])), 256)
        self.assertEqual(manifest["audit"]["near_duplicate_pairs"], [])
        for panel in plans.read(LEGACY)["files"].values():
            self.assertTrue(set(manifest["case_ids"]).isdisjoint(panel["case_ids"]))
        with tempfile.TemporaryDirectory() as dest, patch("builtins.print") as out:
            p = str(Path(dest) / "run.json")
            study.main(["plan", "--algorithm", "grpo", "--seed", "11", "--out", p])
            result = json.loads(out.call_args.args[0])
            study.main(["validate", "--plan", p])
            self.assertEqual(result, json.loads(out.call_args.args[0]))
            self.assertFalse(result["hosted_binding_frozen"])
            with self.assertRaises(SystemExit):
                study.main(["plan", "--algorithm", "grpo", "--seed", "11", "--out", p])
