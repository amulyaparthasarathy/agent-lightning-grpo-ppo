"""Whole-collection GRPO and terminal Monte Carlo PPO for the pinned Tinker SDK."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import math

import tinker
import torch

from companion.limits import wait_for_receipt


@dataclass
class Fragment:
    episode: str
    group: str
    policy: str
    sequence: str
    reward: float
    inputs: list[int]
    targets: list[int]
    start: int
    weight: float

    def datum(self, target=None):
        # Targets are labels. Only inputs are consumed by the causal transformer.
        labels = self.targets if target is None else [target] * len(self.inputs)
        return tinker.Datum(
            tinker.ModelInput.from_ints(self.inputs),
            {"target_tokens": labels, "weights": [0.0] * len(labels)},
        )


def fragments(episodes, policy, case_order):
    groups = Counter(e.case_id for e in episodes)
    if (
        len(set(case_order)) != len(case_order)
        or groups != {key: 4 for key in case_order}
        or len({e.episode_id for e in episodes}) != len(episodes)
    ):
        raise ValueError("Expected four distinct attempts for each scheduled case")
    rows, sequences = [], set()
    for e in episodes:
        if e.reward not in (0, 1) or not e.turns:
            raise ValueError("Missing terminal binary reward or model actions")
        total = sum(len(t.tokens) for t in e.turns)
        for turn in e.turns:
            turn.validate(prompt_limit=2048, output_limit=1024, stops=("stop", "length"))
            if turn.policy != policy or turn.sequence_id in sequences:
                raise ValueError("Stale policy or repeated sampled sequence")
            sequences.add(turn.sequence_id)
            ids = turn.prompt + turn.tokens
            rows.append(
                Fragment(
                    e.episode_id,
                    e.case_id,
                    policy,
                    turn.sequence_id,
                    e.reward,
                    ids[:-1],
                    ids[1:],
                    len(turn.prompt) - 1,
                    1 / (len(episodes) * total),
                )
            )
    return rows


def forward(client, data):
    response = wait_for_receipt(client.forward(data, "cross_entropy"))
    arrays = [item["logprobs"].to_torch().detach().float() for item in response.loss_fn_outputs]
    for datum, lp in zip(data, arrays, strict=True):
        if lp.shape != (datum.model_input.length,) or not lp.isfinite().all():
            raise ValueError("Incomplete or nonfinite pre-update forward")
    return arrays


def value_data(rows):
    # Qwen tokenizer at the pinned revision: '1' = 16 and '0' = 15.
    return [row.datum(target) for row in rows for target in (16, 15)]


def values(rows, paired):
    if len(paired) != 2 * len(rows):
        raise ValueError("Missing critic target pair")
    return [
        (a[row.start :] - b[row.start :]) for row, a, b in zip(rows, paired[::2], paired[1::2], strict=True)
    ]


def advantages(rows, old_values):
    if old_values is not None:
        raw = [row.reward - v for row, v in zip(rows, old_values, strict=True)]
        population = torch.cat(raw)
        return [(r - population.mean()) * torch.rsqrt(population.var(unbiased=True) + 1e-8) for r in raw]
    groups = defaultdict(dict)
    for row in rows:
        groups[row.group][row.episode] = row.reward
    scores = {}
    for group in groups.values():
        rewards = torch.tensor(list(group.values()), dtype=torch.float32)
        scores.update(zip(group, (rewards - rewards.mean()) / (rewards.std() + 1e-6), strict=True))
    return [scores[r.episode].expand(len(r.targets) - r.start) for r in rows]


def surrogate(current, old, advantage):
    ratio = (current - old).clamp(-20, 20).exp()
    loss = torch.maximum(-ratio * advantage, -ratio.clamp(0.8, 1.3) * advantage)
    return torch.where(advantage < 0, torch.minimum(loss, -3 * advantage), loss)


def squared_value(current, old, reward):
    clipped = old + (current - old).clamp(-0.5, 0.5)
    return 0.5 * torch.maximum((current - reward).square(), (clipped - reward).square())


def update(actor, critic, rows, emit):
    data = [r.datum() for r in rows]
    old = [lp[r.start :] for lp, r in zip(forward(actor, data), rows, strict=True)]
    critic_data = value_data(rows) if critic is not None else []
    cached = values(rows, forward(critic, critic_data)) if critic is not None else None
    adv = advantages(rows, cached)
    for i, r in enumerate(rows):
        emit(
            "training_row",
            **vars(r),
            old_logprobs=old[i].tolist(),
            advantages=adv[i].tolist(),
            old_values=None if cached is None else cached[i].tolist(),
        )

    def apply(client, datums, loss_fn, role):
        def objective(_, current):
            terms = loss_fn(current)
            loss = torch.stack([r.weight * term.sum() for r, term in zip(rows, terms, strict=True)]).sum()
            if not loss.isfinite():
                raise ValueError(f"Nonfinite {role} loss")
            emit("objective", role=role, loss=loss.item())
            return loss, {"workshop_loss": loss.item()}

        result = wait_for_receipt(client.forward_backward_custom(datums, objective))
        if len(result.loss_fn_outputs) != len(datums) or not all(
            math.isfinite(v) for v in result.metrics.values()
        ):
            raise ValueError("Incomplete or nonfinite backward receipt")
        emit("backward", role=role, metrics=result.metrics)
        params = optimizer(role)
        receipt = wait_for_receipt(client.optim_step(params))
        emit("optimizer_ack", role=role, params=params.model_dump(), receipt=receipt.model_dump())

    if critic is not None:
        apply(
            critic,
            critic_data,
            lambda lp: [
                squared_value(v, before, r.reward)
                for r, v, before in zip(rows, values(rows, lp), cached, strict=True)
            ],
            "critic",
        )
    apply(
        actor,
        data,
        lambda lp: [
            surrogate(v[r.start :], before, a) for r, v, before, a in zip(rows, lp, old, adv, strict=True)
        ],
        "actor",
    )


def optimizer(role):
    return tinker.AdamParams(
        learning_rate={"actor": 1e-4, "critic": 1e-4}[role],
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        grad_clip_norm=1.0,
    )
