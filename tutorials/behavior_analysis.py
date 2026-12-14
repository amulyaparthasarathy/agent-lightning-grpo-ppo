"""Inspect authored calculator traces using only Python's standard library.

No provider client is imported. The rational comparator is a teaching rule,
not the historical Calc-X symbolic verifier. Annotations never supply rewards.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "examples/behavior_analysis/synthetic_v1"
ANSWER_PATTERN = r"###\s*ANSWER:\s*(.+?)(\s*###|$)"
DIMENSIONS = {
    "request_relevance": {"appropriate", "inappropriate", "uncertain"},
    "recovery": {"recovered", "attempted", "not_recovered", "not_applicable", "insufficient_evidence"},
    "result_use": {"consistent", "inconsistent", "insufficient_evidence"},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    # Reject duplicate JSON keys rather than silently losing an event or label.
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def load_traces(directory=CORPUS):
    rows = read_json(Path(directory) / "traces.json")
    require(isinstance(rows, list), "Expected a list of traces")
    require(len({t["id"] for t in rows}) == len(rows), "Duplicate trace identity")
    return {t["id"]: t for t in rows}


def extract_answer(raw):
    """The first matching marker, otherwise stripped raw text, as in calculator.score."""
    if raw is None:
        return None
    match = re.search(ANSWER_PATTERN, raw)
    return match.group(1).strip() if match else raw.strip()


def numeric_equal(answer, expected):
    """Exact rational equality for this authored corpus; units are not parsed."""
    if answer is None:
        return None
    try:
        return Fraction(answer) == Fraction(expected)
    except (ValueError, ZeroDivisionError):
        return False


def final_text(trace):
    finals = [m["content"] for m in trace["messages"] if m.get("final") is True]
    require(len(finals) <= 1, f"{trace['id']}: multiple final messages")
    return finals[0] if finals else None


def arithmetic(expression):
    """Check the fixture's small +, -, *, / expressions without eval or a tool call."""
    require(isinstance(expression, str) and len(expression) <= 200, "Invalid teaching expression")
    tree = ast.parse(expression, mode="eval")
    require(sum(1 for _ in ast.walk(tree)) <= 80, "Teaching expression is too large")

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            require(not isinstance(node.value, float) or math.isfinite(node.value), "Non-finite number")
            # Preserve the literal's decimal precision rather than round-trip
            # through the float stored by ast.Constant.
            return Fraction(ast.get_source_segment(expression, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = value(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp):
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError("Only numeric +, -, *, / and parentheses are supported")
    return value(tree.body)


def validate_trace(trace):
    require(set(trace) == {"id", "task_id", "question", "complete", "messages"}, "Unexpected trace fields")
    require(all(isinstance(trace[k], str) and trace[k] for k in ("id", "task_id", "question")), "Missing identity/question")
    require(type(trace["complete"]) is bool, "Completeness must be explicit")
    messages = trace["messages"]
    require(bool(messages) and messages[0]["role"] == "user", "Trace must start with the task")
    require(messages[0]["content"] == trace["question"], "Task and user message disagree")
    seen, calls, pending = set(), set(), {}
    for index, message in enumerate(messages):
        mid = message["id"]
        require(isinstance(mid, str) and mid and mid not in seen, "Missing or repeated message ID")
        seen.add(mid)
        role = message["role"]
        allowed = {"id", "role", "content"}
        if role == "assistant":
            allowed |= {"tool_call", "final"}
        elif role == "tool":
            allowed |= {"tool_call_id", "status"}
        else:
            require(role == "user" and index == 0, "Unexpected message role or user turn")
        require(set(message) <= allowed, f"{mid}: unexpected fields in behavior view")
        if "content" in message:
            require(isinstance(message["content"], str), f"{mid}: content must be text")
        if role == "assistant" and "tool_call" in message:
            require(not pending and not message.get("final"), "Unresolved or final tool request")
            call = message["tool_call"]
            require(set(call) == {"id", "name", "arguments"}, "Unexpected tool-call fields")
            require(isinstance(call["id"], str) and call["id"] and call["id"] not in calls, "Repeated call identity")
            require(call["name"] == "calculate" and isinstance(call["arguments"], dict), "Invalid teaching tool schema")
            calls.add(call["id"])
            pending[call["id"]] = call
        elif role == "tool":
            require(message.get("tool_call_id") in pending, "Observation has no preceding unresolved call")
            call = pending.pop(message["tool_call_id"])
            require(message.get("status") in ("ok", "error") and message.get("content"), "Missing tool status/result")
            if message["status"] == "ok":
                require(set(call["arguments"]) == {"expression"}, "Successful request must match teaching schema")
                require(arithmetic(call["arguments"]["expression"]) == Fraction(message["content"]), "Incorrect fixture tool result")
        elif role == "assistant":
            require(not pending and "content" in message, "Missing assistant text or unresolved tool result")
        if "final" in message:
            require(type(message["final"]) is bool, "Final flag must be boolean")
            if message["final"]:
                require(index == len(messages) - 1, "Final output must end the transcript")
    require((final_text(trace) is not None) == trace["complete"], "Complete/final mismatch")
    require(not trace["complete"] or not pending, "Complete trace has an unresolved tool call")


def group_advantages(rewards):
    require(len(rewards) >= 2 and all(type(r) in (int, float) for r in rewards), "A group needs observed numeric rewards")
    mean = statistics.mean(rewards)
    sd = statistics.stdev(rewards)
    return mean, sd, [(r - mean) / (sd + 1e-6) for r in rewards]


def paired_rows(manifest, traces, outcomes):
    rows = []
    seen = set()
    for pair in manifest["paired_tasks"]:
        task, aid, bid = pair["task_id"], pair["variant_a"], pair["variant_b"]
        require(task not in seen and aid != bid, "Repeated task or self-pair")
        seen.add(task)
        a, b = traces[aid], traces[bid]
        require(a["task_id"] == b["task_id"] == task and a["question"] == b["question"], "Unmatched paired tasks")
        require(outcomes[aid]["expected"] == outcomes[bid]["expected"], "Paired references differ")
        before, after = outcomes[aid]["reward"], outcomes[bid]["reward"]
        if before is None or after is None:
            change = "unknown"
        elif after > before:
            change = "gained"
        elif after < before:
            change = "regressed"
        else:
            change = "unchanged_success" if before else "unchanged_failure"
        rows.append({"task": task, "a": before, "b": after, "change": change})
    return rows


def validate_annotations(annotations, traces, *, partial=False):
    require(isinstance(annotations, dict), "Annotations must map trace IDs to annotations")
    require(set(annotations) <= set(traces), "Unknown annotation trace")
    if not partial:
        require(set(annotations) == set(traces), "Reference key must cover every trace")
    checked = []
    for tid, record in annotations.items():
        require(set(record) == {"labels", "evidence", "explanation"}, f"{tid}: expected labels, evidence and explanation")
        for field in ("labels", "evidence", "explanation"):
            require(set(record[field]) == set(DIMENSIONS), f"{tid}: incomplete annotation dimensions")
        valid_ids = {m["id"] for m in traces[tid]["messages"]}
        for dimension, values in DIMENSIONS.items():
            label = record["labels"][dimension]
            refs = record["evidence"][dimension]
            explanation = record["explanation"][dimension]
            require(isinstance(refs, list) and all(isinstance(x, str) for x in refs), "Evidence must be message IDs")
            require(len(refs) == len(set(refs)) and set(refs) <= valid_ids, f"{tid}/{dimension}: unknown or duplicate evidence ID")
            require(isinstance(explanation, str), "Explanation must be text")
            if label is None and partial:
                continue
            require(label in values and refs and explanation.strip(), f"{tid}/{dimension}: label, evidence and explanation required")
            checked.append((tid, dimension, label))
    return checked


def check(directory=CORPUS):
    directory = Path(directory)
    manifest, traces = read_json(directory / "manifest.json"), load_traces(directory)
    outcomes, key = read_json(directory / "outcomes.json"), read_json(directory / "answer_key.json")
    require(manifest["schema"] == "behavior-corpus-v1" and manifest["origin"] == "synthetic", "Incorrect corpus origin/schema")
    files = {"traces": "traces.json", "outcomes": "outcomes.json", "answer_key": "answer_key.json"}
    require(manifest["files"] == files and set(manifest["sha256"]) == set(files.values()), "Unexpected corpus inventory")
    for name, digest in manifest["sha256"].items():
        require(hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest, "Manifest hash mismatch: " + name)
    require(len(traces) == 14 and set(outcomes) == set(traces), "Expected 14 traces and matching outcomes")
    groups = manifest["groups"]
    require(set(groups) == {"anchors", "boundaries", "paired"}, "Unexpected groups")
    require([len(groups[g]) for g in ("anchors", "boundaries", "paired")] == [4, 2, 8], "Expected 4 + 2 + 8 fixtures")
    flat = [tid for ids in groups.values() for tid in ids]
    require(len(set(flat)) == len(flat) and set(flat) == set(traces), "Groups must partition the corpus")
    require(manifest["roles"] == {"calibration": groups["anchors"], "review": groups["boundaries"] + groups["paired"]}, "Incorrect calibration/review roles")
    for tid, trace in traces.items():
        validate_trace(trace)
        outcome = outcomes[tid]
        require(set(outcome) == {"expected", "reward"}, "Unexpected outcome fields")
        require(isinstance(outcome["expected"], str), "Reference must be text")
        Fraction(outcome["expected"])
        reward = outcome["reward"]
        require(reward is None or type(reward) is int and reward in (0, 1), "Reward must be 0, 1 or null")
        measured = numeric_equal(extract_answer(final_text(trace)), outcome["expected"])
        require((reward is None) == (measured is None) and reward == measured, f"{tid}: declared teaching reward disagrees")
    validate_annotations(key, traces)
    anchors = [outcomes[t]["reward"] for t in groups["anchors"]]
    require(anchors == [0, 0, 0, 1], "Anchor reward vector changed")
    anchor_traces = [traces[t] for t in groups["anchors"]]
    require(len({t["question"] for t in anchor_traces}) == len({t["task_id"] for t in anchor_traces}) == 1, "Anchors must share one question")
    pair_ids = [p[k] for p in manifest["paired_tasks"] for k in ("variant_a", "variant_b")]
    require(len(pair_ids) == 8 and len(set(pair_ids)) == 8 and set(pair_ids) == set(groups["paired"]), "Pairs must cover eight distinct traces")
    rows = paired_rows(manifest, traces, outcomes)
    require(Counter(r["change"] for r in rows) == Counter({"gained": 1, "regressed": 1, "unchanged_success": 1, "unchanged_failure": 1}), "Paired teaching outcomes changed")
    return manifest, traces, outcomes, key


def table(headers, rows):
    def cell(value):
        if value is None:
            return "unknown"
        return str(value).replace("|", "\\|").replace("\n", " ")
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(cell(x) for x in row) + " |")


def evidence():
    """Derive selected public facts, without contacting a provider or replaying a scorer."""
    path = ROOT / "evidence/tinker-seed101-20261214/results.json"
    arms = read_json(path)
    print("Published Tinker development outcomes; no new evaluation.")
    rows = []
    for arm in arms:
        middle, final = [next(e for e in arm["development"] if e["actor_step"] == step) for step in (10, 20)]
        require(set(middle["paired"]) == set(final["paired"]), "Development task sets differ")
        require(all(middle["paired"][k][0] == final["paired"][k][0] for k in middle["paired"]), "Baseline identities disagree")
        changes = [(middle["paired"][k][1], final["paired"][k][1]) for k in middle["paired"]]
        rows.append([arm["algorithm"], middle["correct"], final["correct"], sum(b > a for a, b in changes), sum(b < a for a, b in changes)])
    table(["Algorithm", "Update 10 / 64", "Update 20 / 64", "Gained", "Regressed"], rows)
    artifact = read_json(ROOT / "evidence/tinker-calculator-20261213/workshop-ppo-mc-trace.json")
    observations = [m["content"] for m in artifact["fragments"][-1]["history"] if m["role"] == "tool"]
    print(f"\nShort-workshop PPO-MC: tool={observations}; extracted answer={artifact['answer']!r}; reference={artifact['reference_result']!r}; recorded reward={artifact['verified_reward']}.")
    print("Inspect the question and frozen verifier before attributing that score. The teaching comparator does not rescore it.")
    example = next(a for a in arms if a["algorithm"] == "grpo")["tool_example"]
    print(f"\nSeed-101 GRPO excerpt: tool={example['results'][0]['result']!r}; extracted answer={example['answer']!r}; recorded reward={example['reward']}.")
    print("Original question absent from this excerpt: insufficient evidence to independently grade it or label a contradiction.")
    print("These selected artifacts are not complete paired development transcripts or estimates of behavioral prevalence.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "compare", "worksheet", "evidence"):
        sub.add_parser(name)
    for name in ("inspect", "reveal"):
        p = sub.add_parser(name)
        p.add_argument("trace_id")
        if name == "inspect":
            p.add_argument("--json", action="store_true", help="Print only the behavior record")
    p = sub.add_parser("rewards")
    p.add_argument("--group", choices=("anchors", "boundaries", "paired", "all"), default="anchors")
    p = sub.add_parser("review")
    p.add_argument("--annotations", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "evidence":
            evidence()
            return 0
        if args.command == "check":
            check()
            print("PASS: 14 synthetic traces; 4 calibration and 10 review traces")
            print("PASS: event order, tool links, outcomes, annotation references and SHA-256 manifest")
            print("PASS: anchor rewards and sample-standard-deviation calculation")
            print("PASS: paired task identities and outcome accounting")
            print("Scope: authored fixtures only; no model, tool service, training or hosted analysis executed.")
            return 0
        traces = load_traces()
        if args.command in ("inspect", "reveal"):
            require(args.trace_id in traces, "Unknown trace ID")
            trace = traces[args.trace_id]
            validate_trace(trace)
            if args.command == "reveal":
                print(json.dumps(read_json(CORPUS / "answer_key.json")[args.trace_id], indent=2))
            elif args.json:
                print(json.dumps({"schema": "behavior-view-v1", "origin": "synthetic", "trace": trace}, indent=2))
            else:
                print(f"Synthetic teaching trace {trace['id']} ({trace['task_id']}); complete={trace['complete']}")
                for m in trace["messages"]:
                    content = json.dumps(m["tool_call"], ensure_ascii=False) if "tool_call" in m else m["content"]
                    suffix = f" [{m['status']}; {m['tool_call_id']}]" if m["role"] == "tool" else ""
                    print(f"{m['id']} {m['role']}{suffix}: {content}")
                print("Stored outcomes and reference annotations are not shown.")
            return 0
        if args.command == "worksheet":
            records = {tid: {"labels": {d: None for d in DIMENSIONS}, "evidence": {d: [] for d in DIMENSIONS}, "explanation": {d: "" for d in DIMENSIONS}} for tid in traces}
            print(json.dumps(records, indent=2))
            return 0
        if args.command == "review":
            annotations = read_json(args.annotations)
            checked = validate_annotations(annotations, traces, partial=True)
            key = read_json(CORPUS / "answer_key.json")
            rows = [(tid, dim, label, key[tid]["labels"][dim]) for tid, dim, label in checked]
            agreed = sum(actual == expected for _, _, actual, expected in rows)
            print(f"Reviewed={len(rows)} agreed={agreed} disagreed={len(rows)-agreed} unfilled={len(traces)*len(DIMENSIONS)-len(rows)}")
            table(["Trace", "Dimension", "Your label", "Reference label"], rows)
            print("Evidence IDs exist. Review their meaning yourself: a valid citation does not prove that it supports a label.")
            print("This compares authored teaching labels; it does not qualify a judge or measure production accuracy.")
            return 0
        manifest, outcomes = read_json(CORPUS / "manifest.json"), read_json(CORPUS / "outcomes.json")
        if args.command == "rewards":
            ids = list(traces) if args.group == "all" else manifest["groups"][args.group]
            print("Synthetic outcomes under the exact-rational teaching comparator. Missing outcomes stay unknown.")
            table(["Trace", "Raw final", "Extracted", "Expected", "Reward"], [[tid, final_text(traces[tid]), extract_answer(final_text(traces[tid])), outcomes[tid]["expected"], outcomes[tid]["reward"]] for tid in ids])
            if args.group == "anchors":
                mean, sd, advantages = group_advantages([outcomes[tid]["reward"] for tid in ids])
                print(f"\nGroup mean={mean:g}; sample SD={sd:g}; epsilon=1e-6")
                table(["Trace", "Advantage (rounded)"], [[tid, f"{a:.6f}"] for tid, a in zip(ids, advantages)])
        elif args.command == "compare":
            rows = paired_rows(manifest, traces, outcomes)
            table(["Task", "Variant A", "Variant B", "Change"], [[r[k] for k in ("task", "a", "b", "change")] for r in rows])
            print(f"\nVariant A={sum(r['a'] for r in rows)}/{len(rows)}; variant B={sum(r['b'] for r in rows)}/{len(rows)}")
            print("Selected synthetic tasks; no algorithm ranking or population estimate.")
        return 0
    except (ValueError, KeyError, TypeError, OSError, SyntaxError, ZeroDivisionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
