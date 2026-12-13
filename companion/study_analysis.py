"""Measurements reconstructed from calculator receipts. This module has no model client."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from statistics import mean, stdev

from experiment.matched_contract import digest


def fraction(a, b):
    return a / b if b else None


@dataclass
class Moments:
    n: int = 0
    total: float = 0
    squared: float = 0
    low: float = math.inf
    high: float = -math.inf

    def add(self, x):
        if not math.isfinite(x):
            raise ValueError("Nonfinite measurement")
        self.n += 1
        self.total += x
        self.squared += x * x
        self.low = min(self.low, x)
        self.high = max(self.high, x)

    def summary(self):
        return dict(
            count=self.n,
            mean=fraction(self.total, self.n),
            min=self.low if self.n else None,
            max=self.high if self.n else None,
            sd=math.sqrt(self.variance()) if self.n else None,
        )

    def variance(self):
        return max(0, self.squared / self.n - (self.total / self.n) ** 2)


@dataclass
class Episode:
    # Each replay emits the same accepted sequence ID and episode-local AutoGen calls.
    turns: dict = field(default_factory=dict)
    messages: dict = field(default_factory=dict)
    terminal: tuple | None = None

    def consume(self, e):
        kind = e["event"]
        if kind == "sample_received":
            s = e["sample"]
            self._unique(
                self.turns,
                e["turn"],
                (s["sequence_id"], len(s["prompt"]), len(s["tokens"]), s["stop"], s["policy"], digest(s)),
            )
        elif kind == "agent_message":
            m = e["message"]
            if m["type"] in ("ToolCallRequestEvent", "ToolCallExecutionEvent"):
                for call in m["content"]:
                    key = call.get("call_id", call.get("id"))
                    self._unique(self.messages, (m["type"], key), call)
        elif kind == "terminal":
            value = (e["case_id"], e["reward"], e["policy"], e["answer"])
            if value[1] not in (0, 1) or (self.terminal and value != self.terminal):
                raise ValueError("Conflicting terminal receipt")
            self.terminal = value

    @staticmethod
    def _unique(items, key, value):
        if items.setdefault(key, value) != value:
            raise ValueError("Conflicting replayed receipt")

    def summary(self, identity):
        cid, reward, policy, answer = self.terminal
        if not self.turns or any(t[4] != policy for t in self.turns.values()):
            raise ValueError("Terminal and sampled policies differ or turns are missing")
        requested = [v for (kind, _), v in self.messages.items() if kind == "ToolCallRequestEvent"]
        executed = [v for (kind, _), v in self.messages.items() if kind == "ToolCallExecutionEvent"]
        valid = 0
        for call in requested:
            try:
                args = json.loads(call["arguments"])
            except (ValueError, TypeError):
                continue
            valid += int(
                call["name"] == "calculate"
                and isinstance(args, dict)
                and set(args) == {"expression"}
                and isinstance(args["expression"], str)
            )
        return dict(
            episode=identity,
            case_id=cid,
            reward=reward,
            policy=policy,
            answer=answer[:120],
            turns=len(self.turns),
            requests=len(requested),
            valid=valid,
            executions=len(executed),
            successful=sum(c["is_error"] is False for c in executed),
            prompt_tokens=sum(t[1] for t in self.turns.values()),
            output_tokens=sum(t[2] for t in self.turns.values()),
            truncated_turns=sum(t[3] == "length" for t in self.turns.values()),
        )


class Collection:
    """Keep sufficient statistics for one collection; discard large per-token arrays."""

    def __init__(self):
        self.episodes = defaultdict(Episode)
        self.advantages = Moments()
        self.values = Moments()
        self.residual = Moments()
        self.returns = Moments()
        self.role_updates = {}
        self.loss = {}
        self.clipping = {}
        self.row_signatures = {}
        self.first = None
        self.last = None
        self.attempts = set()
        self.segments = set()
        self.rows_by_episode = defaultdict(list)

    def consume(self, e, attempt):
        if e.get("utc"):
            utc = e["utc"]
            self.first = min(utc, self.first or utc)
            self.last = max(utc, self.last or utc)
        self.attempts.add(attempt)
        if e.get("segment_id") is not None:
            self.segments.add(e["segment_id"])
        kind = e["event"]
        if kind in ("sample_received", "agent_message", "terminal"):
            self.episodes[e["episode"]].consume(e)
        elif kind == "training_row":
            key = e["sequence"]
            signature = digest(
                [
                    e[k]
                    for k in (
                        "episode",
                        "policy",
                        "reward",
                        "weight",
                        "targets",
                        "old_logprobs",
                        "advantages",
                        "old_values",
                    )
                ]
            )
            if key in self.row_signatures:
                if self.row_signatures[key] != signature:
                    raise ValueError("Inconsistent repeated training row")
                return
            self.row_signatures[key] = signature
            n = len(e["advantages"])
            if n != len(e["targets"]) - e["start"] or not n:
                raise ValueError("Advantage mask differs from action span")
            for a in e["advantages"]:
                self.advantages.add(a)
            if e["old_values"] is not None:
                if len(e["old_values"]) != n:
                    raise ValueError("Critic values differ from action span")
                for v in e["old_values"]:
                    self.values.add(v)
                    self.returns.add(e["reward"])
                    self.residual.add(e["reward"] - v)
            self.rows_by_episode[e["episode"]].append(
                dict(
                    sequence=key,
                    generated_tokens=n,
                    context_targets=e["start"],
                    token_weight=e["weight"],
                    first_advantage=e["advantages"][0],
                    first_old_logp=e["old_logprobs"][0],
                    first_old_value=None if e["old_values"] is None else e["old_values"][0],
                )
            )
        elif kind == "optimizer_ack":
            if e["role"] in self.role_updates:
                raise ValueError("Repeated optimizer receipt")
            self.role_updates[e["role"]] = e.get("receipt", {}).get("metrics", {})
        elif kind == "objective":
            self.loss[e["role"]] = e["loss"]
        elif kind == "policy_ratio":
            self.clipping = {
                k: e[k]
                for k in (
                    "tokens",
                    "ratio_sum",
                    "ratio_min",
                    "ratio_max",
                    "outside_clip_tokens",
                    "changed_surrogate_tokens",
                )
            }
            self.clipping.update(
                mean=fraction(e["ratio_sum"], e["tokens"]),
                outside_clip_fraction=fraction(e["outside_clip_tokens"], e["tokens"]),
                changed_surrogate_fraction=fraction(e["changed_surrogate_tokens"], e["tokens"]),
            )

    def summary(self, previous_return_mean=None, previous_return_positions=0):
        episodes = [ep.summary(identity) for identity, ep in sorted(self.episodes.items()) if ep.terminal]
        groups = defaultdict(list)
        for ep in episodes:
            groups[ep["case_id"]].append(ep["reward"])
        spread = [max(scores) - min(scores) for scores in groups.values()]
        counts = {
            k: sum(ep[k] for ep in episodes)
            for k in (
                "reward",
                "turns",
                "requests",
                "valid",
                "executions",
                "successful",
                "prompt_tokens",
                "output_tokens",
                "truncated_turns",
            )
        }
        n = len(episodes)
        values = self.values
        # All predictor diagnostics use the same generated positions. The null predictor
        # uses return statistics from earlier collections only, including no current labels.
        prior_mse = None
        if previous_return_mean is not None and values.n:
            prior_mse = (
                self.returns.squared
                - 2 * previous_return_mean * self.returns.total
                + values.n * previous_return_mean**2
            ) / values.n
        success = counts.pop("reward")
        elapsed = (
            None
            if self.first is None
            else (datetime.fromisoformat(self.last) - datetime.fromisoformat(self.first)).total_seconds()
        )
        return dict(
            episodes=n,
            started_without_terminal=len(self.episodes) - n,
            correct=success,
            incorrect=n - success,
            success=fraction(success, n),
            **counts,
            valid_per_request=fraction(counts["valid"], counts["requests"]),
            successful_per_execution=fraction(counts["successful"], counts["executions"]),
            tool_execution_errors=counts["executions"] - counts["successful"],
            invalid_requests=counts["requests"] - counts["valid"],
            turns_per_episode=fraction(counts["turns"], n),
            tokens_per_turn=fraction(counts["output_tokens"], counts["turns"]),
            truncated_per_turn=fraction(counts["truncated_turns"], counts["turns"]),
            groups=len(spread),
            mixed_groups=sum(x > 0 for x in spread),
            mixed_group_fraction=fraction(sum(x > 0 for x in spread), len(spread)),
            mean_group_reward_range=fraction(sum(spread), len(spread)),
            advantage_generated_token=self.advantages.summary(),
            value_generated_token=values.summary(),
            critic_mse=fraction(self.residual.squared, values.n),
            prior_return_mean=previous_return_mean,
            prior_return_positions=previous_return_positions,
            prior_predictor_mse=prior_mse,
            explained_variance=(
                1 - self.residual.variance() / self.returns.variance()
                if values.n and self.returns.variance() > 0
                else None
            ),
            role_optimizer_calls={r: int(r in self.role_updates) for r in ("actor", "critic")},
            optimizer_receipt_metrics=self.role_updates,
            loss=self.loss,
            policy_ratio=self.clipping or None,
            first_utc=self.first,
            last_utc=self.last,
            elapsed_seconds=elapsed,
            attempts=sorted(self.attempts),
            segments=sorted(self.segments),
            case_table=episodes[:4],
        )


def paired(before, after):
    if not before or set(before) != set(after):
        raise ValueError("Paired panels must contain identical, nonempty case IDs")
    if any(x not in (0, 1) for scores in (before, after) for x in scores.values()):
        raise ValueError("Expected binary paired scores")
    changes = [after[c] - before[c] for c in sorted(before)]
    return dict(
        cases=len(changes),
        baseline_correct=sum(before.values()),
        correct=sum(after.values()),
        success=mean(after.values()),
        gains=changes.count(1),
        regressions=changes.count(-1),
        mean_change=mean(changes),
        paired_case_se=stdev(changes) / math.sqrt(len(changes)) if len(changes) > 1 else None,
        paired={cid: [before[cid], after[cid]] for cid in sorted(before)},
    )


def compare(packages, panel):
    """Summarize each homogeneous condition with every seed and each seed's case pairs."""
    groups = defaultdict(dict)
    for package in packages:
        c = package["config"]
        condition = c["comparison_condition"]
        seed = c["seed"]
        row = next((r for r in package["records"] if r["key"] == f"{panel}-{c['target_updates']}"), None)
        if not row or "paired" not in row["metrics"]:
            raise ValueError(f"Missing terminal paired {panel} results for {c['logical_run_id']}")
        seeds = groups[json.dumps(condition, sort_keys=True)]
        if seed in seeds:
            raise ValueError("Duplicate training seed within a condition")
        seeds[seed] = row["metrics"]
    report = []
    for condition, by_seed in groups.items():
        changes = [r["mean_change"] for r in by_seed.values()]
        if len({digest(sorted(r["paired"])) for r in by_seed.values()}) != 1:
            raise ValueError("Terminal panel differs across seeds")
        report.append(
            dict(
                condition=json.loads(condition),
                seed_count=len(changes),
                by_seed=by_seed,
                seed_mean_change=mean(changes),
                between_seed_sample_sd=stdev(changes) if len(changes) > 1 else None,
            )
        )
    return report
