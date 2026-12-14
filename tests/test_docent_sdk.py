"""Pinned Docent data-model and service-double checks; never a hosted pilot."""
import copy
import hashlib
import importlib.util
import inspect
import json
import re
import unittest
from unittest.mock import Mock, patch

from tutorials import behavior_analysis as local
from tutorials import docent_sdk as bridge


def records():
    return [{"source_id": t["id"], "source_sha256": hashlib.sha256(
        json.dumps(t, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), "trace": t}
        for t in local.load_traces().values()]


def specification():
    return {
        "prompt": "Read visible tool errors and subsequent recovery. Cite the observed messages.",
        "schema": {"type": "object", "properties": {"recovery": {"type": "string"},
                   "explanation": {"type": "string", "citations": True},
                   "evidence_message_ids": {"type": "array", "items": {"type": "string"}}}},
        "max_rows": 14, "num_rollouts": 1, "max_new_tokens": 512,
        "context_configs": {"run": {
            "type": "agent_run", "agent_run_metadata": {"include": ["record_complete"]},
            "transcript_group_names": {"exclude": ["*"]},
            "transcript_group_metadata": {"exclude": ["*"]},
            "transcript_names": {"include": ["trajectory"]},
            "transcript_metadata": {"exclude": ["*"]},
            "message_metadata": {"include": ["source_message_id"]},
        }},
    }


def raw_results(mappings):
    return [{"id": f"result-{i}", "arguments_dict": {"run": m["run_id"]},
             "input_tokens": 20, "output_tokens": 10, "cache_key_hash": f"cache-{i}",
             "output": {"recovery": "not_applicable", "evidence_message_ids": ["m01"],
                        "explanation": {"text": "A service-double explanation.", "citations": [{
                            "start_idx": 0, "end_idx": 1, "target": {"item": {
                                "item_type": "block_content", "collection_id": "collection-test",
                                "agent_run_id": m["run_id"], "transcript_id": m["transcript_id"],
                                "block_idx": 0}}}]}}, "error": None}
            for i, m in enumerate(mappings)]


class FakeClient:
    def __init__(self, runs):
        self.runs = {r.id: r for r in runs}
        self.calls = []
        self.auto_flush = True
        self._plan_id = None
        self.failure = False
        self.truncated = False

    def execute_dql(self, collection, dql, **kwargs):
        self.calls.append(("dql", dql, kwargs))
        if "COUNT(*)" in dql:
            if " AS complete " in dql:
                owned = [r for r in self.runs.values() if r.metadata.get("lab_corpus") == bridge.LAB_CORPUS]
                return {"columns": ["records", "complete"], "rows": [[len(owned), sum(r.metadata["record_complete"] for r in owned)]]}
            return {"columns": ["records"], "rows": [[len(self.runs)]]}
        if " AS run FROM " in dql:
            ids = sorted(re.findall(r"'([^']+)'", dql))
            return {"columns": ["run"], "rows": [[rid] for rid in ids if rid in self.runs]}
        cursor = re.search(r"WHERE id > '([^']+)'", dql)
        ids = sorted(r for r in self.runs if cursor is None or r > cursor.group(1))[:bridge.PAGE_SIZE]
        return {"columns": ["run_id"], "rows": [[r] for r in ids], "truncated": self.truncated}

    def dql_result_to_dicts(self, result):
        return [dict(zip(result["columns"], row)) for row in result["rows"]]

    def get_agent_run(self, collection, rid):
        return self.runs.get(rid)

    def add_agent_runs(self, collection, runs, *, wait):
        from docent.sdk._client_util import validate_no_user_set_ids
        validate_no_user_set_ids(runs)
        self.calls.append(("upload", len(runs), wait))
        self.runs.update({r.id: r for r in runs})
        return {"status": "success", "total_runs_added": len(runs), "job_ids": ["job-test"]}

    def query(self, collection, dql, *, name):
        from docent.sdk.reading import QueryResult
        self.calls.append(("query", dql))
        return QueryResult(collection, dql, plan_alias="1")

    def read(self, **kwargs):
        from docent import Docent
        from docent.sdk.reading import Reading
        inspect.signature(Docent.read).bind(self, **kwargs)
        self.calls.append(("reading", kwargs))
        self.reading = Reading(client=self, alias="2")
        return self.reading

    def flush(self, **kwargs):
        from docent.data_models.reading import PlanSubmissionResponse
        self.calls.append(("flush", kwargs))
        self._plan_id = "plan-test"
        self.reading._set_reading_id("reading-test")
        if self.failure:
            raise TimeoutError("Service-double interruption after submission")
        return PlanSubmissionResponse(plan_id=self._plan_id, entry_statuses=[{
            "alias": "2", "entry_type": "reading", "status": "cached", "reading_id": "reading-test"}])

    def get_reading_results(self, collection, rid, *, limit):
        self.calls.append(("results", rid, limit))
        return raw_results([bridge._mapping(r) for r in self.runs.values()])

    def get_reading_plan(self, collection, pid):
        self.calls.append(("plan", pid))
        return {"plan_id": pid, "steps": [{"reading_id": "reading-test", "derived_status": "completed"}]}


@unittest.skipUnless(importlib.util.find_spec("docent"), "Run with the isolated analysis/docent environment")
class PinnedSDK(unittest.TestCase):
    def setUp(self):
        self.records = records()
        self.runs = bridge._runs(self.records)
        self.fake = FakeClient(self.runs)
        self.backend = bridge.DocentBackend(client=self.fake)
        self.mappings = [bridge._mapping(r) for r in self.runs]

    def test_mapping_contract_never_constructs_client(self):
        with patch("docent.sdk._base.DocentBase.__init__", side_effect=AssertionError("Client forbidden")):
            result = bridge.sdk_contract({"records": self.records})
        self.assertEqual((result["records"], result["messages"], result["complete"]), (14, 60, 13))
        self.assertFalse(result["client_created"])
        self.assertFalse(result["hosted_verified"])

    def test_tool_identity_error_and_incomplete_record_survive_mapping(self):
        a = self.runs[1].transcripts[0].messages
        self.assertEqual([a[i].tool_calls[0].id for i in (1, 3)], ["call-01", "call-02"])
        self.assertEqual([a[i].tool_call_id for i in (2, 4)], ["call-01", "call-02"])
        self.assertTrue(a[2].error)
        self.assertEqual(a[1].tool_calls[0].arguments, a[3].tool_calls[0].arguments)
        self.assertFalse(self.runs[5].metadata["record_complete"])
        self.assertEqual(len(self.runs[5].transcripts[0].messages), 2)
        self.assertNotIn("scores", self.runs[5].metadata)
        for run in self.runs:
            self.assertEqual(set(run.metadata), {"lab_corpus", "source_id", "source_sha256", "origin", "record_complete"})
            self.assertNotIn("id", run.model_fields_set)
            self.assertNotIn("id", run.transcripts[0].model_fields_set)

    def test_rendered_context_hides_reference_metadata(self):
        from docent.data_models.agent_run import AgentRunView
        run = self.runs[3].model_copy(deep=True)
        run.metadata.update(reward=1, reference_label="SECRET_REFERENCE_LABEL")
        run.transcripts[0].metadata["answer"] = "SECRET_GOLD_ANSWER"
        run.transcripts[0].messages[0].metadata["label"] = "SECRET_MESSAGE_LABEL"
        text = AgentRunView(run, context_config=bridge._context(specification()["context_configs"])).to_text()
        for hidden in ("SECRET_REFERENCE_LABEL", "SECRET_GOLD_ANSWER", "SECRET_MESSAGE_LABEL"):
            self.assertNotIn(hidden, text)
        self.assertIn("source_message_id", text)
        self.assertIn("record_complete", text)
        unsafe = specification()["context_configs"]
        unsafe["run"]["agent_run_metadata"] = {"include": ["*"]}
        with self.assertRaises(ValueError): bridge._context(unsafe)

    def test_listing_reads_all_pages_and_rejects_truncation(self):
        with patch.object(bridge, "PAGE_SIZE", 5):
            listed = self.backend.list_runs("collection-test")
        pages = [c for c in self.fake.calls if c[0] == "dql" and " AS run_id " in c[1]]
        self.assertEqual(len(pages), 3)
        self.assertEqual({m["run_id"] for m in listed}, set(self.fake.runs))
        self.assertTrue(all(c[2]["ensure_latest_results"] for c in self.fake.calls if c[0] == "dql"))
        self.fake.truncated = True
        with self.assertRaises(ValueError): self.backend.list_runs("collection-test")

    def test_upload_reports_generated_ids_and_exact_count(self):
        fake = FakeClient([])
        uploaded = bridge.DocentBackend(fake).upload_runs("collection-test", self.records)
        self.assertEqual(len(uploaded), 14)
        self.assertEqual({m["run_id"] for m in uploaded}, set(fake.runs))
        self.assertEqual(fake.calls, [("upload", 14, True)])

    def test_remote_content_changes_fail_even_with_matching_declared_source_hash(self):
        listed = self.backend.list_runs("collection-test")
        self.assertTrue(self.backend.validate_uploaded(self.records, listed)["payloads_verified"])
        run = self.runs[0]
        original_hash = run.metadata["source_sha256"]
        run.transcripts[0].messages[-1].content = "### ANSWER: 999 ###"
        listed = self.backend.list_runs("collection-test")
        self.assertEqual(run.metadata["source_sha256"], original_hash)
        with self.assertRaises(ValueError): self.backend.validate_uploaded(self.records, listed)

    def test_single_attempt_post_and_auto_flush_guard(self):
        def init(client, **kwargs):
            client._auto_flush = True
        response = Mock(status_code=503)
        with patch("docent.sdk._base.DocentBase.__init__", init):
            client = bridge._new_client()
        client._session = Mock()
        client._session.post.return_value = response
        self.assertIs(client._post_with_retry("https://invalid.test", max_retries=9), response)
        client._session.post.assert_called_once()
        self.assertFalse(client.auto_flush)

    def test_analysis_one_flush_fixed_bounds_and_raw_evidence(self):
        callbacks = []
        result = self.backend.analyze("collection-test", self.records, self.mappings,
                                      "provider/explicit-model", specification(), callbacks.append)
        self.assertTrue(result["completion_verified"])
        self.assertEqual(len(result["results"]), 14)
        self.assertEqual(len([c for c in self.fake.calls if c[0] == "flush"]), 1)
        reading = next(c[1] for c in self.fake.calls if c[0] == "reading")
        self.assertEqual((reading["max_new_tokens"], reading["num_rollouts"], reading["cache_mode"]), (512, 1, "reading"))
        self.assertEqual([c["state"] for c in callbacks], ["submission_intent", "submitted"])
        self.assertEqual(result["results"][0]["citation_message_ids"], ["m01"])
        self.assertEqual(result["results"][0]["raw_result"], result["raw_results"][0])
        self.assertFalse(self.fake.auto_flush)

    def test_interrupted_submission_retains_ids_and_collect_never_resubmits(self):
        self.fake.failure = True
        callbacks = []
        with self.assertRaises(TimeoutError):
            self.backend.analyze("collection-test", self.records, self.mappings,
                                 "provider/explicit-model", specification(), callbacks.append)
        self.assertEqual(callbacks[-1]["state"], "outcome_unknown")
        self.assertEqual(callbacks[-1]["reading_id"], "reading-test")
        self.fake.calls.clear()
        result = self.backend.collect_analysis("collection-test", self.records, self.mappings,
                                               "provider/explicit-model", specification(), "reading-test", "plan-test")
        self.assertTrue(result["completion_verified"])
        self.assertEqual([c[0] for c in self.fake.calls], ["results", "plan"])

    def test_partial_readback_remains_incomplete(self):
        raw = raw_results(self.mappings)[:-1]
        with patch.object(self.fake, "get_reading_results", return_value=raw):
            result = self.backend.collect_analysis("collection-test", self.records, self.mappings,
                                                   "provider/explicit-model", specification(), "reading-test", "plan-test")
        self.assertFalse(result["completion_verified"])

    def test_bad_citations_and_unknown_identity_keep_raw_and_flag_issues(self):
        raw = raw_results(self.mappings)
        raw[0]["output"]["explanation"]["citations"][0]["target"]["item"]["block_idx"] = 999
        raw[1]["arguments_dict"]["run"] = "unknown"
        raw[2]["output"]["explanation"]["citations"][0]["target"] = "malformed"
        hidden = raw[3]["output"]["explanation"]["citations"][0]["target"]["item"]
        hidden.update(item_type="block_metadata", metadata_key="reference_label")
        normalized = bridge.normalize_results(raw, "collection-test", self.mappings)
        for item in normalized[:4]:
            self.assertTrue(item["citation_issues"])
            self.assertFalse(item["citation_message_ids"])
        self.assertIs(normalized[0]["raw_result"], raw[0])

    def test_hosted_run_references_are_bound_to_collection_and_type(self):
        raw = raw_results(self.mappings)
        for row in raw:
            row["arguments_dict"]["run"] = {"type": "agent_run", "collection_id": "collection-test",
                                            "id": row["arguments_dict"]["run"]}
        with patch.object(self.fake, "get_reading_results", return_value=raw):
            def collect():
                return self.backend.collect_analysis("collection-test", self.records, self.mappings,
                                                     "provider/model", specification(), "reading-test", "plan-test")
            self.assertTrue(collect()["completion_verified"])
            raw[0]["arguments_dict"]["run"]["collection_id"] = "other"
            raw[1]["arguments_dict"]["run"]["type"] = "transcript"
            result = collect()
            self.assertFalse(result["completion_verified"])
            for row in result["results"][:2]:
                self.assertIsNone(row["source_id"])
                self.assertFalse(row["citation_message_ids"])


if __name__ == "__main__":
    unittest.main()
