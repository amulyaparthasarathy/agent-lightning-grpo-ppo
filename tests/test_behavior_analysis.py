"""Offline contract checks for the authored behavioral-analysis lesson."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tutorials import behavior_analysis as lab


class BehaviorAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.traces, cls.outcomes, cls.key = lab.check()

    def output(self, *args):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            status = lab.main(list(args))
        self.assertEqual(status, 0)
        return stream.getvalue()

    def test_manifest_and_exercise_coverage(self):
        self.assertEqual(len(self.traces), 14)
        self.assertEqual(len(self.manifest["roles"]["calibration"]), 4)
        self.assertEqual(len(self.manifest["roles"]["review"]), 10)
        output = self.output("check")
        self.assertIn("no model, tool service, training or hosted analysis executed", output)
        self.assertNotIn("[0, 0, 0, 1]", output)
        self.assertNotIn("A=2/4", output)

    def test_sample_standard_deviation_and_constant_groups(self):
        mean, sd, advantages = lab.group_advantages([0, 0, 0, 1])
        self.assertEqual((mean, sd), (0.25, 0.5))
        for actual, expected in zip(advantages, [-0.5, -0.5, -0.5, 1.5]):
            self.assertAlmostEqual(actual, expected, places=5)
        self.assertEqual(lab.group_advantages([0, 0, 0, 0])[2], [0.0] * 4)
        with self.assertRaises(ValueError):
            lab.group_advantages([0, None, 0, 1])

    def test_extractor_matches_current_client_pattern_without_importing_sdk(self):
        tree = ast.parse((lab.ROOT / "companion/calculator.py").read_text())
        score = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "score")
        patterns = [n.args[0].value for n in ast.walk(score)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "search" and isinstance(n.args[0], ast.Constant)]
        self.assertEqual(patterns, [lab.ANSWER_PATTERN])
        self.assertEqual(lab.extract_answer(" 12 \n"), "12")
        self.assertEqual(lab.extract_answer("### ANSWER: 12 ###"), "12")
        self.assertEqual(lab.extract_answer("### ANSWER: 12 ### then ### ANSWER: 99 ###"), "12")
        self.assertTrue(lab.numeric_equal("1/2", "0.5"))
        self.assertFalse(lab.numeric_equal("6 cm", "6"))

    def test_missing_outcome_is_never_zero(self):
        trace = self.traces["trace-006"]
        self.assertFalse(trace["complete"])
        self.assertIsNone(lab.final_text(trace))
        self.assertIsNone(lab.extract_answer(lab.final_text(trace)))
        self.assertIsNone(lab.numeric_equal(None, self.outcomes["trace-006"]["expected"]))
        self.assertIsNone(self.outcomes["trace-006"]["reward"])
        self.assertIn("unknown", self.output("rewards", "--group", "boundaries"))

    def test_behavior_view_and_blank_worksheet_do_not_read_reference_files(self):
        original = lab.read_json

        def behavior_only(path):
            self.assertNotIn(Path(path).name, ("answer_key.json", "outcomes.json"))
            return original(path)

        with patch.object(lab, "read_json", side_effect=behavior_only):
            view = json.loads(self.output("inspect", "trace-004", "--json"))
            worksheet = json.loads(self.output("worksheet"))
        self.assertEqual(set(view), {"schema", "origin", "trace"})
        self.assertEqual((view["schema"], view["origin"]), ("behavior-view-v1", "synthetic"))
        trace = view["trace"]
        self.assertEqual(set(trace), {"id", "task_id", "question", "complete", "messages"})
        self.assertEqual(trace, self.traces["trace-004"])
        self.assertEqual(len(worksheet), 14)
        self.assertTrue(all(v is None for record in worksheet.values() for v in record["labels"].values()))

    def test_unexpected_behavior_metadata_is_rejected(self):
        trace = copy.deepcopy(self.traces["trace-001"])
        trace["reward"] = 0
        with self.assertRaisesRegex(ValueError, "Unexpected trace fields"):
            lab.validate_trace(trace)
        trace.pop("reward")
        trace["messages"][1]["reference_label"] = "inappropriate"
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            lab.validate_trace(trace)

    def test_event_order_and_call_identity_are_preserved(self):
        trace = copy.deepcopy(self.traces["trace-007"])
        calls = [m["tool_call"] for m in trace["messages"] if "tool_call" in m]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["arguments"], calls[1]["arguments"])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        lab.validate_trace(trace)
        trace["messages"][1], trace["messages"][2] = trace["messages"][2], trace["messages"][1]
        with self.assertRaisesRegex(ValueError, "no preceding unresolved call"):
            lab.validate_trace(trace)
        trace = copy.deepcopy(self.traces["trace-007"])
        messages = [m for m in trace["messages"] if "tool_call" in m]
        messages[1]["tool_call"]["id"] = messages[0]["tool_call"]["id"]
        with self.assertRaisesRegex(ValueError, "Repeated call identity"):
            lab.validate_trace(trace)

    def test_invalid_evidence_and_partial_manual_review(self):
        record = copy.deepcopy(self.key["trace-004"])
        record["labels"]["request_relevance"] = None
        record["labels"]["result_use"] = None
        self.assertEqual(lab.validate_annotations({"trace-004": record}, self.traces, partial=True),
                         [("trace-004", "recovery", "recovered")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annotations.json"
            path.write_text(json.dumps({"trace-004": record}))
            self.assertIn("Reviewed=1 agreed=1 disagreed=0 unfilled=41", self.output("review", "--annotations", str(path)))
        record["evidence"]["recovery"] = ["m999"]
        with self.assertRaisesRegex(ValueError, "unknown or duplicate evidence"):
            lab.validate_annotations({"trace-004": record}, self.traces, partial=True)

    def test_annotations_cannot_change_training_arithmetic(self):
        before = self.output("rewards")
        original = lab.read_json

        def changed_key(path):
            if Path(path).name == "answer_key.json":
                raise AssertionError("Reward arithmetic must not read annotation labels")
            return original(path)

        with patch.object(lab, "read_json", side_effect=changed_key):
            self.assertEqual(before, self.output("rewards"))
            self.assertIn("Variant A=2/4; variant B=2/4", self.output("compare"))

    def test_pairing_checks_identities_and_preserves_unknowns(self):
        rows = lab.paired_rows(self.manifest, self.traces, self.outcomes)
        self.assertEqual([r["change"] for r in rows], ["unchanged_success", "regressed", "gained", "unchanged_failure"])
        traces = copy.deepcopy(self.traces)
        traces["trace-008"]["task_id"] = "task-mismatch"
        with self.assertRaisesRegex(ValueError, "Unmatched paired tasks"):
            lab.paired_rows(self.manifest, traces, self.outcomes)
        outcomes = copy.deepcopy(self.outcomes)
        outcomes["trace-008"]["reward"] = None
        self.assertEqual(lab.paired_rows(self.manifest, self.traces, outcomes)[0]["change"], "unknown")

    def test_safe_arithmetic_and_tool_result_check(self):
        self.assertEqual(lab.arithmetic("(7 + 5) * 3"), 36)
        self.assertEqual(str(lab.arithmetic("0.10000000000000001")), "10000000000000001/100000000000000000")
        with self.assertRaises(ValueError):
            lab.arithmetic("__import__('socket')")
        with self.assertRaises(ValueError):
            lab.arithmetic("2 ** 1000")
        trace = copy.deepcopy(self.traces["trace-001"])
        next(m for m in trace["messages"] if m["role"] == "tool")["content"] = "25"
        with self.assertRaisesRegex(ValueError, "Incorrect fixture tool result"):
            lab.validate_trace(trace)

    def test_manifest_detects_tampering_and_rehashed_missing_reward_coercion(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for source in lab.CORPUS.glob("*.json"):
                (directory / source.name).write_bytes(source.read_bytes())
            outcomes = copy.deepcopy(self.outcomes)
            outcomes["trace-006"]["reward"] = 0
            path = directory / "outcomes.json"
            path.write_text(json.dumps(outcomes))
            with self.assertRaisesRegex(ValueError, "Manifest hash mismatch"):
                lab.check(directory)
            manifest = copy.deepcopy(self.manifest)
            manifest["sha256"]["outcomes.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
            (directory / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "declared teaching reward disagrees"):
                lab.check(directory)

    def test_duplicate_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.json"
            path.write_text('{"trace-001": 0, "trace-001": 1}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                lab.read_json(path)

    def test_public_evidence_bridge_keeps_its_limits(self):
        output = self.output("evidence")
        self.assertIn("| ppo-mc | 52 | 52 | 3 | 3 |", output)
        self.assertIn("extracted answer='6 cm'; reference='6'; recorded reward=0", output)
        self.assertIn("insufficient evidence to independently grade", output)
        self.assertIn("not complete paired development transcripts", output)


if __name__ == "__main__":
    unittest.main()
