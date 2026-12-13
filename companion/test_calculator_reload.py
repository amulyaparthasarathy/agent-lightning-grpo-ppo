"""Run the calculator producer and reload reader in different interpreters against a CPU service double."""

from datetime import UTC, datetime, timedelta
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import tinker
from tinker.lib.public_interfaces.training_client import TrainingClient

from companion import workshop as w
from companion.inspect_episode import inspect
from companion.hosted import tokenizer
from companion.test_calculator import VERIFIER


def done(value):
    return Mock(result=lambda timeout: value)


class TinyRole:
    """The scalar state changes one target logit per causal state. Only CPU fixtures use this model."""

    def __init__(self, role, directory):
        self.role, self.directory = role, directory
        self.parameter = torch.tensor(0.1, requires_grad=True)
        self.optim = torch.optim.AdamW([self.parameter], lr=1e-4)

    def get_info(self):
        return SimpleNamespace(model_id=self.role)

    def logprobs(self, data):
        logits = []
        for d in data:
            history = torch.tensor(d.model_input.to_ints()).cumsum(0).remainder(13).float()
            h = history / 13 + self.parameter
            # log probability of an observed binary event, evaluated at each pre-action history.
            positive = torch.tensor(d.loss_fn_inputs["target_tokens"].tolist()) == 16
            logits.append(torch.nn.functional.logsigmoid(torch.where(positive, h, -h)))
        return logits

    def forward(self, data, loss_fn):
        return done(
            tinker.types.ForwardBackwardOutput(
                "fixture",
                [{"logprobs": tinker.TensorData.from_torch(lp.detach())} for lp in self.logprobs(data)],
                {},
            )
        )

    def forward_backward_custom(self, data, fn):
        f = self.forward(data, "cross_entropy").result(1)
        custom = TrainingClient._compute_custom_loss(data, fn, f)
        sum(
            -(lp * d.loss_fn_inputs["weights"].to_torch()).sum()
            for lp, d in zip(self.logprobs(data), custom.data, strict=True)
        ).backward()
        return done(f)

    def optim_step(self, params):
        self.optim.step()
        self.optim.zero_grad()
        return done(tinker.types.OptimStepResponse(metrics={}))

    def checkpoint(self, name, ttl_seconds, kind, meta=None):
        segment = {"training": "weights", "sampler": "sampler_weights", "external": "external_weights"}[kind]
        path = f"tinker://{self.role}/{segment}/{name}"
        now = datetime.now(UTC)
        item = tinker.types.Checkpoint(
            checkpoint_id=f"{segment}/{name}",
            tinker_path=path,
            time=now,
            expires_at=now + timedelta(seconds=ttl_seconds),
            public=False,
            user_metadata=meta,
            checkpoint_type=kind,
            size_bytes=8,
            base_model=w.MODEL,
        )
        (self.directory / f"{name}-{kind}.json").write_text(item.model_dump_json())
        if kind == "training":
            torch.save(
                dict(parameter=self.parameter.detach(), optimizer=self.optim.state_dict()),
                self.directory / (name + ".pt"),
            )
        return done(SimpleNamespace(path=path))

    def save_state(self, name, ttl_seconds, user_metadata):
        return self.checkpoint(name, ttl_seconds, "training", user_metadata)

    def save_weights_for_sampler(self, name, ttl_seconds, user_metadata):
        return self.checkpoint(name, ttl_seconds, "sampler", user_metadata)

    def save_weights_external(self, name, ttl_seconds):
        return self.checkpoint(name, ttl_seconds, "external")


def run_phase(directory, reload, algorithm, storage=None, two_steps=False, interrupt=False):
    storage = storage or directory
    tok = tokenizer()
    plan = dict(
        groups=[["q"], ["q2"]] if two_steps else [["q"]],
        evaluation=["dev1", "dev2"],
        attempts=4,
        kind="feasibility",
        algorithm=algorithm,
        seeds={"actor_sampling": 42},
        ttl_seconds=21600,
    )
    cases = {k: dict(question="What is 6+6?", result="12", case_id=k) for k in ("q", "q2", "dev1", "dev2")}

    def emit(name, **data):
        w.record(directory, name, **data)

    def restore(path):
        c = TinyRole("reloaded-" + path.removeprefix("tinker://").split("/")[0], directory)
        state = torch.load(storage / (path.split("/")[-1] + ".pt"))
        c.parameter.data.copy_(state["parameter"])
        c.optim.load_state_dict(state["optimizer"])
        return done(c)

    def saved(rest, path):
        run, segment, name = path.removeprefix("tinker://").split("/")
        kind = {"weights": "training", "sampler_weights": "sampler", "external_weights": "external"}[segment]
        filename = f"{name}-{kind}.json"
        path = directory / filename if (directory / filename).exists() else storage / filename
        return tinker.types.Checkpoint.model_validate_json(path.read_text())

    sequence = 0

    async def sample(prompt, num_samples, sampling_params):
        nonlocal sequence
        sequence += 1
        # Exercise a generated tool call followed by a terminal answer.
        if "<tool_response>" in tok.decode(prompt.to_ints()):
            text = "### ANSWER: 12 ###"
        else:
            text = "<tool_call>\n<function=calculate>\n<parameter=expression>\n6+6\n</parameter>\n</function>\n</tool_call>"
        ids = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        return SimpleNamespace(
            sequences=[
                SimpleNamespace(
                    tokens=ids, logprobs=[-0.8] * len(ids), sequence_id=str(sequence), stop_reason="stop"
                )
            ]
        )

    def sampler(service, path, out):
        if interrupt and path.endswith("-actor-1"):
            raise InterruptedError("fixture stopped after first complete role checkpoint")
        return SimpleNamespace(sample=sample)

    with (
        patch.object(w, "metadata", saved),
        patch.object(w, "sampler", sampler),
        patch.object(w, "role_client", lambda _, role, *args: TinyRole(role, directory)),
        patch.object(w, "export"),
    ):
        service = SimpleNamespace(create_training_client_from_state_with_optimizer=restore)
        if not reload:
            w.write(directory / "plan.json", plan)
        (w.evaluate if reload else w.produce)(service, None, plan, cases, tok, VERIFIER, directory, emit)


class IndependentReload(unittest.TestCase):
    def test_calculator_ppo_diagnostic(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            run_phase(directory, False, "ppo-mc")
            child = get_context("spawn").Process(target=run_phase, args=(directory, True, "ppo-mc"))
            child.start()
            child.join(90)
            if child.is_alive():
                child.kill()
                child.join()
            self.assertEqual(child.exitcode, 0)
            result = w.load(directory / "result.json")
            self.assertEqual(result["episodes"], 8)
            self.assertEqual(result["optimizer_calls"], {"actor": 1, "critic": 1})
            summary = inspect(directory)
            self.assertEqual(summary["updates"], ["critic", "actor"])
            self.assertAlmostEqual(summary["total_weight"], 0.25)
            self.assertEqual(len(summary["observations"]), 1)

    def test_resume_cpu_actor_and_critic_moments(self):
        with TemporaryDirectory() as tmp:
            prior, new = Path(tmp) / "prior", Path(tmp) / "new"
            prior.mkdir()
            new.mkdir()
            with self.assertRaises(InterruptedError):
                run_phase(prior, False, "ppo-mc", two_steps=True, interrupt=True)
            plan = w.load(prior / "plan.json")
            self.assertEqual(w.recovery.recover(prior, new, plan), 1)
            run_phase(new, False, "ppo-mc", prior, two_steps=True)
            for role in ("actor", "critic"):
                saved = torch.load(new / f"new-{role}-2.pt")
                (state,) = saved["optimizer"]["state"].values()
                self.assertEqual(state["step"].item(), 2)
            w.record(prior, "http_submit", route="optim_step", fingerprint="ambiguous")
            with self.assertRaisesRegex(ValueError, "Later optimizer"):
                w.recovery.recover(prior, new, plan)

    def test_reconcile_partial_reload_keeps_first_score(self):
        with TemporaryDirectory() as tmp:
            prior, new = Path(tmp) / "prior", Path(tmp) / "replacement"
            prior.mkdir()
            new.mkdir()
            run_phase(prior, False, "grpo")
            plan = w.load(prior / "plan.json")
            snapshot = w.load(prior / "handoff.json")["snapshot"]["tinker_path"]
            w.record(
                prior, "terminal", episode="checkpoint-eval/dev1/0", case_id="dev1", reward=0, policy=snapshot
            )
            self.assertEqual(w.recover_reload(prior, new, plan), 1)
            w.write(new / "plan.json", plan)
            child = get_context("spawn").Process(target=run_phase, args=(new, True, "grpo", prior))
            child.start()
            child.join(90)
            if child.is_alive():
                child.kill()
                child.join()
            self.assertEqual(child.exitcode, 0)
            result = w.load(new / "result.json")
            self.assertEqual(result["reload"], {"dev1": 0, "dev2": 1})
            self.assertEqual(result["episodes"], 8)
            self.assertEqual(result["optimizer_calls"], {"actor": 1, "critic": 0})


if __name__ == "__main__":
    unittest.main()
