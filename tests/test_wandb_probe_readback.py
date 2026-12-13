import signal
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import wandb_probe_readback as check


class ReadbackTests(unittest.TestCase):
    def setUp(self):
        self.run_record = SimpleNamespace(
            entity="team", project="project", id="probe", state="finished",
            summary={"preflight/ping": 1}, scan_history=Mock(return_value=[{"_step": 0, "preflight/ping": 1}]))
        self.api = Mock()
        self.api.run.return_value = self.run_record
        self.record = {}
        self.elapsed = 0
        self.waits = []

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.elapsed += seconds

    def read(self):
        with patch.object(check.time, "monotonic", lambda: self.elapsed), patch.object(check.time, "sleep", self.sleep):
            check.verify_finished_probe(self.api, "team", "project", "probe", self.record)

    def test_delayed_and_transient(self):
        pending = SimpleNamespace(**{**vars(self.run_record), "state": "running"})
        self.api.run.side_effect = [RuntimeError("private response body"), pending, self.run_record]
        self.read()
        self.assertEqual(self.record["state"], "verified_finished")
        self.assertEqual(self.waits, [1, 2])

    def test_history_must_match_at_zero(self):
        self.run_record.scan_history.return_value = [{"_step": 1, "preflight/ping": 1}]
        with self.assertRaises(check.ReadbackFailure):
            self.read()
        self.assertEqual(self.elapsed, 120)
        self.assertEqual(self.record["readback"], "awaiting step-zero history")

    def test_incomplete_summary(self):
        self.run_record.summary.clear()
        with self.assertRaises(check.ReadbackFailure):
            self.read()
        self.run_record.scan_history.assert_not_called()

    def test_error_is_sanitized(self):
        error = RuntimeError("private response body")
        error.response = SimpleNamespace(status_code=503)
        self.api.run.side_effect = error
        with self.assertRaises(check.ReadbackFailure):
            self.read()
        self.assertEqual(self.record["readback"], "HTTP 503")
        self.assertNotIn("private", str(self.record))

    def test_sdk_call_interrupted_at_hard_deadline(self):
        original = signal.getsignal(signal.SIGALRM)
        self.api.run.side_effect = lambda _path: signal.raise_signal(signal.SIGALRM)
        with self.assertRaisesRegex(check.ReadbackFailure, "deadline"):
            self.read()
        self.assertIs(signal.getsignal(signal.SIGALRM), original)
        self.assertEqual(self.record["read_attempts"], 1)

    def test_different_identity_fails_immediately(self):
        self.run_record.project = "other"
        with self.assertRaises(check.ReadbackFailure):
            self.read()
        self.assertFalse(self.waits)

if __name__ == "__main__":
    unittest.main()
