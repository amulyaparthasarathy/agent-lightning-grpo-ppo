"""Optional, pinned Docent bridge; imports and hosted actions are explicit.

``sdk_contract`` constructs data models only. Creating ``DocentBackend`` does
authenticate to Docent. The standard-library preparation path must never do it.
"""
from __future__ import annotations

import json
import hashlib
import re
import sys
from importlib.metadata import version

from tutorials.behavior_analysis import require, validate_trace

SDK_VERSION = "0.1.88"
LAB_CORPUS = "agent-rl-behavior-synthetic-v1"
MAX_ROWS = 14
PAGE_SIZE = 100


def _version():
    actual = version("docent")
    require(actual == SDK_VERSION, f"Expected docent=={SDK_VERSION}; installed {actual}")
    return actual


def _runs(records):
    """Map the approved neutral behavior records without constructing a client."""
    _version()
    from docent.data_models import AgentRun, Transcript
    from docent.data_models.chat import AssistantMessage, ToolCall, ToolMessage, UserMessage

    require(isinstance(records, list) and 0 < len(records) <= MAX_ROWS, "Expected 1–14 prepared records")
    require(len({r["source_id"] for r in records}) == len(records), "Repeated source identity")
    runs = []
    for record in records:
        require(set(record) == {"source_id", "source_sha256", "trace"}, "Unexpected prepared record fields")
        trace = record["trace"]
        validate_trace(trace)
        require(record["source_id"] == trace["id"], "Source identity differs from trace")
        require(re.fullmatch(r"[0-9a-f]{64}", record["source_sha256"]) is not None, "Invalid source hash")
        messages = []
        for message in trace["messages"]:
            fields = {"content": message.get("content", ""), "metadata": {"source_message_id": message["id"]}}
            if message["role"] == "user":
                converted = UserMessage(**fields)
            elif message["role"] == "assistant":
                if "tool_call" in message:
                    call = message["tool_call"]
                    fields["tool_calls"] = [ToolCall(id=call["id"], function=call["name"], arguments=call["arguments"], type="function")]
                converted = AssistantMessage(**fields)
            else:
                fields.update(tool_call_id=message["tool_call_id"], function="calculate")
                if message["status"] == "error":
                    fields["error"] = {"type": "teaching_tool_error", "message": message["content"]}
                converted = ToolMessage(**fields)
            messages.append(converted)
        transcript = Transcript(name="trajectory", messages=messages)
        runs.append(AgentRun(name=record["source_id"], transcripts=[transcript], metadata={
            "lab_corpus": LAB_CORPUS, "source_id": record["source_id"],
            "source_sha256": record["source_sha256"], "origin": "synthetic",
            "record_complete": trace["complete"],
        }))
    return runs


def _mapping(run):
    metadata = run.metadata
    transcript = run.transcripts[0] if len(run.transcripts) == 1 else None
    return {
        "run_id": run.id,
        "transcript_id": transcript.id if transcript else None,
        "source_id": metadata.get("source_id"),
        "source_sha256": metadata.get("source_sha256"),
        "lab_corpus": metadata.get("lab_corpus"),
        "origin": metadata.get("origin"),
        "record_complete": metadata.get("record_complete"),
        "transcript_count": len(run.transcripts),
        "message_ids": [(m.metadata or {}).get("source_message_id") for m in transcript.messages] if transcript else [],
        "payload_sha256": _payload_hash(run),
    }


def _payload_hash(run):
    """Hash the observed semantic payload, excluding generated object IDs."""
    payload = {
        "name": run.name, "metadata": run.metadata,
        "transcript_groups": len(run.transcript_groups),
        "transcripts": [{"name": t.name, "metadata": t.metadata,
                         "transcript_group_id": t.transcript_group_id,
                         "messages": [m.model_dump(mode="json", exclude={"id"}) for m in t.messages]}
                        for t in run.transcripts],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def sdk_contract(bundle):
    """Validate the installed data-model interface without credentials or I/O."""
    runs = _runs(bundle["records"])
    require(len(runs) == MAX_ROWS, "The prepared lab corpus must contain fourteen records")
    from docent.sdk._client_util import validate_no_user_set_ids
    validate_no_user_set_ids(runs)
    if "specification" in bundle:
        _context(bundle["specification"]["context_configs"])
    for record, run in zip(bundle["records"], runs):
        require(_mapping(run)["message_ids"] == [m["id"] for m in record["trace"]["messages"]], "Message order changed")
    return {
        "sdk": "docent", "sdk_version": SDK_VERSION,
        "records": len(runs), "transcripts": sum(len(r.transcripts) for r in runs),
        "messages": sum(len(t.messages) for r in runs for t in r.transcripts),
        "complete": sum(r.metadata["record_complete"] for r in runs),
        "client_created": False, "hosted_verified": False,
    }


def _quote(value):
    require(isinstance(value, str) and value, "Expected nonempty identifier")
    return "'" + value.replace("'", "''") + "'"


def _context(configs):
    from docent.data_models.context_config import AgentRunContextConfig
    from docent.data_models.metadata_util import GlobFilter

    require(set(configs) == {"run"}, "Expected one run context")
    context = AgentRunContextConfig.model_validate(configs["run"])
    hidden = GlobFilter(exclude=("*",))
    expected = AgentRunContextConfig(
        agent_run_metadata=GlobFilter(include=("record_complete",)),
        transcript_group_names=hidden, transcript_group_metadata=hidden,
        transcript_names=GlobFilter(include=("trajectory",)), transcript_metadata=hidden,
        message_metadata=GlobFilter(include=("source_message_id",)),
    )
    require(context == expected, "Reading context differs from the reviewed behavior-only view")
    return context


def _new_client():
    """This function authenticates. Call only after the explicit hosted gate."""
    _version()
    from docent import Docent

    class SingleAttemptDocent(Docent):
        # Pinned SDK ingestion otherwise retries accepted POSTs after a 5xx.
        # Ambiguous writes belong to the durable controller's reconciliation.
        def _post_with_retry(self, url, max_retries=0, backoff_factor=1.0, **kwargs):
            return super()._post_with_retry(url, max_retries=0, backoff_factor=backoff_factor, **kwargs)

    client = SingleAttemptDocent(log_stream=sys.stderr)
    client.auto_flush = False
    return client


class DocentBackend:
    """Small service adapter. Injecting a fake client supports offline tests."""

    def __init__(self, client=None):
        self.client = client if client is not None else _new_client()
        self.client.auto_flush = False

    def _query(self, collection_id, query, max_rows):
        result = self.client.execute_dql(collection_id, query, max_rows=max_rows, ensure_latest_results=True)
        require(isinstance(result, dict) and isinstance(result.get("rows"), list), "Unexpected DQL response")
        require(not result.get("truncated"), "DQL response was truncated; cannot reconcile a partial read")
        return self.client.dql_result_to_dicts(result)

    def _total(self, collection_id):
        rows = self._query(collection_id, "SELECT COUNT(*) AS records FROM agent_runs", 1)
        require(len(rows) == 1, "Missing collection count")
        total = rows[0]["records"]
        require(type(total) is int and total >= 0, "Invalid collection count")
        return total

    def create_collection(self, name):
        require(isinstance(name, str) and name.strip(), "Collection name is required")
        return self.client.create_collection(name=name, description="Authored calculator behavior lesson; synthetic data.", metadata={"lab_corpus": LAB_CORPUS, "origin": "synthetic"})

    def list_runs(self, collection_id):
        """Read every ID using stable keyset pages, including foreign records."""
        expected, ids, cursor = self._total(collection_id), [], None
        while len(ids) < expected:
            where = "" if cursor is None else f" WHERE id > {_quote(cursor)}"
            query = f"SELECT id AS run_id FROM agent_runs{where} ORDER BY id LIMIT {PAGE_SIZE}"
            page = self._query(collection_id, query, PAGE_SIZE)
            require(page, "Collection changed or listing ended before its recorded count")
            values = [r["run_id"] for r in page]
            require(all(isinstance(rid, str) and rid for rid in values), "Invalid provider run ID")
            require(values == sorted(set(values)) and (cursor is None or values[0] > cursor), "Listing did not advance uniquely")
            ids.extend(values)
            cursor = values[-1]
        require(len(ids) == expected == self._total(collection_id), "Collection changed during listing")
        result = []
        for rid in ids:
            run = self.client.get_agent_run(collection_id, rid)
            require(run is not None and run.id == rid, "Listed run is missing or changed")
            result.append(_mapping(run))
        return result

    def counts(self, collection_id):
        query = ("SELECT COUNT(*) AS records, "
                 "SUM(CASE WHEN metadata_json->>'record_complete' = 'true' THEN 1 ELSE 0 END) AS complete "
                 f"FROM agent_runs WHERE metadata_json->>'lab_corpus' = {_quote(LAB_CORPUS)}")
        rows = self._query(collection_id, query, 1)
        require(len(rows) == 1, "Missing corpus counts")
        return {"records": int(rows[0]["records"]), "complete": int(rows[0]["complete"] or 0)}

    def upload_runs(self, collection_id, records):
        runs = _runs(records)
        response = self.client.add_agent_runs(collection_id, runs, wait=True)
        require(response.get("status") == "success" and response.get("total_runs_added") == len(runs), "Ingestion completion not verified")
        return [{**_mapping(run), "ingestion": response} for run in runs]

    def validate_uploaded(self, records, mappings):
        expected = {r.metadata["source_id"]: _payload_hash(r) for r in _runs(records)}
        require(len(mappings) == len(expected), "Readback count differs from prepared corpus")
        observed = {m["source_id"]: m.get("payload_sha256") for m in mappings}
        require(len(observed) == len(mappings) and observed == expected,
                "Uploaded content differs from the prepared behavior payload")
        return {"records": len(expected), "payloads_verified": True}

    def analyze(self, collection_id, records, mappings, model, specification, on_submitted=None):
        """Register one fixed Reading and explicitly submit it once."""
        require(len(records) == len(mappings) == MAX_ROWS, "The Reading requires exactly fourteen records")
        require(specification["max_rows"] == MAX_ROWS and specification["num_rollouts"] == 1, "Unexpected Reading bound")
        require(specification["max_new_tokens"] == 512, "Unexpected Reading output limit")
        require(isinstance(model, str) and "/" in model, "Use an explicitly approved provider/model identifier")
        require(len({m["run_id"] for m in mappings}) == MAX_ROWS, "Reading run IDs must be unique")
        # The source IDs, hashes and completeness were reconciled by the controller.
        ids = ", ".join(_quote(m["run_id"]) for m in mappings)
        dql = f"SELECT id AS run FROM agent_runs WHERE id IN ({ids}) ORDER BY id LIMIT {MAX_ROWS}"
        selected = self._query(collection_id, dql, MAX_ROWS)
        require({r["run"] for r in selected} == {m["run_id"] for m in mappings}, "Reading selection does not match the frozen import")
        context = _context(specification["context_configs"])
        self.client.auto_flush = False
        self.client.plan_name = "Synthetic calculator recovery"
        query = self.client.query(collection_id, dql, name="Select the fourteen authored traces")
        reading = self.client.read(
            prompt_template=[specification["prompt"], query.run.as_type("agent_run")],
            model=model, output_schema=specification["schema"], context_configs={"run": context},
            max_new_tokens=512, num_rollouts=1, cache_mode="reading",
            name="Recovery after a reported tool error",
        )

        def notify(state, submission=None):
            if on_submitted:
                # Reading.id is an executing property. These pinned fields are
                # inspected only for recovery; never trigger a flush in a callback.
                on_submitted({"state": state, "query_alias": query.plan_alias,
                              "reading_alias": reading.alias,
                              "plan_id": getattr(self.client, "_plan_id", None),
                              "reading_id": getattr(reading, "_reading_id", None),
                              "query": dql, "submission": submission})
        notify("submission_intent")
        try:
            submitted = self.client.flush(open_in_browser=False, auto_approve=True, max_concurrency=1)
            submission = submitted.model_dump(mode="json")
            notify("submitted", submission)
            reading_id = getattr(reading, "_reading_id", None)
            require(isinstance(reading_id, str) and reading_id, "Submitted Reading ID is unavailable; reconcile before proceeding")
            result = self.collect_analysis(collection_id, records, mappings, model, specification,
                                           reading_id, plan_id=submitted.plan_id)
            result.update(query=dql, query_alias=query.plan_alias, plan_submission=submission)
            return result
        except BaseException:
            notify("outcome_unknown")
            raise

    def collect_analysis(self, collection_id, records, mappings, model, specification, reading_id, plan_id=None):
        """Read an already submitted Reading; never register, approve or flush."""
        raw = self.client.get_reading_results(collection_id, reading_id, limit=MAX_ROWS + 1)
        plan = self.client.get_reading_plan(collection_id, plan_id) if plan_id else None
        steps = [s for s in (plan or {}).get("steps", []) if s.get("reading_id") == reading_id]
        complete = len(steps) == 1 and steps[0].get("derived_status") in ("completed", "cached")
        rows = normalize_results(raw, collection_id, mappings)
        complete = (complete and len(rows) == MAX_ROWS
                    and {r["run_id"] for r in rows} == {m["run_id"] for m in mappings}
                    and all(r["output"] is not None and r["error"] is None for r in rows))
        usage = [{k: r[k] for k in ("id", "input_tokens", "output_tokens", "served_provider") if k in r}
                 for r in raw if r.get("input_tokens") is not None or r.get("output_tokens") is not None]
        return {
            "sdk_version": SDK_VERSION, "model": model, "plan_id": plan_id, "reading_id": reading_id,
            "completion_verified": complete, "results": rows, "raw_results": raw,
            "provider_usage": usage or None,
            "cache_information": {"mode": "reading", "plan_state": plan},
        }


def normalize_results(raw, collection_id, mappings):
    """Keep raw evidence, and map only citation targets with verified identities."""
    by_run = {m["run_id"]: m for m in mappings}
    normalized = []
    for result in raw:
        require(isinstance(result, dict), "Unexpected Reading result record")
        arguments = result.get("arguments_dict")
        argument = arguments.get("run") if isinstance(arguments, dict) else None
        if isinstance(argument, dict):
            # Hosted Reading rows carry typed, collection-scoped references.
            if argument.get("type") == "agent_run" and argument.get("collection_id") == collection_id:
                argument = argument.get("id")
        run_id = argument if isinstance(argument, str) else None
        mapping = by_run.get(run_id, {})
        output = result.get("output")
        citations, cited_ids, issues = [], [], []
        if isinstance(output, dict):
            output = dict(output)
            explanation = output.get("explanation")
            if isinstance(explanation, dict) and isinstance(explanation.get("text"), str):
                citations = explanation.get("citations", [])
                output["explanation"] = explanation["text"]
            else:
                issues.append("Explanation has no resolved citation structure")
        if not isinstance(citations, list):
            issues.append("Citation field is not a list")
            citations = []
        for citation in citations:
            target = citation.get("target") if isinstance(citation, dict) else None
            item = target.get("item") if isinstance(target, dict) else None
            item = item if isinstance(item, dict) else {}
            index = item.get("block_idx")
            permitted_item = (item.get("item_type") == "block_content"
                              or item.get("item_type") == "block_metadata" and item.get("metadata_key") == "source_message_id")
            valid = (permitted_item
                     and item.get("collection_id") == collection_id
                     and item.get("agent_run_id") == run_id
                     and item.get("transcript_id") == mapping.get("transcript_id")
                     and type(index) is int and 0 <= index < len(mapping.get("message_ids", []))
                     and isinstance(mapping["message_ids"][index], str))
            if valid:
                cited_ids.append(mapping["message_ids"][index])
            else:
                issues.append("Citation does not resolve to a source message in this run")
        if not mapping:
            issues.append("Reading arguments do not identify an imported run")
        normalized.append({
            "source_id": mapping.get("source_id"), "run_id": run_id,
            "transcript_id": mapping.get("transcript_id"), "output": output,
            "citations": citations, "citation_message_ids": sorted(set(cited_ids)),
            "citation_issues": issues, "error": result.get("error"), "raw_result": result,
        })
    return normalized
