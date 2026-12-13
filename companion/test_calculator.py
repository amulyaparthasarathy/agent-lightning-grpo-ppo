"""CPU tests using the actual MCP calculator, Qwen template, verifier and SDK custom VJP."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import tinker
from tinker.lib.public_interfaces.training_client import TrainingClient
from companion import accounting as money
from companion.calculator import calculator_workbench, play
from companion.grpo import Episode, Turn
from companion.hosted import tokenizer
from companion.objectives import advantages, fragments, squared_value, surrogate, update, value_data
from companion.recipe import GROUPS
from experiment import matched_runtime

VERIFIER = Path(__file__).with_name("eval_utils.py").resolve()


class Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()

    def replay(self, script, case=None):
        events, inputs = [], []

        async def sample(prompt, num_samples, sampling_params):
            inputs.append(prompt)
            text = script[len(inputs) - 1]
            ids = self.tok.encode(text, add_special_tokens=False) + [self.tok.eos_token_id]
            self.assertEqual(
                (sampling_params.max_tokens, sampling_params.temperature, num_samples), (1024, 1, 1)
            )
            return SimpleNamespace(
                sequences=[
                    SimpleNamespace(
                        tokens=ids,
                        logprobs=[-0.5] * len(ids),
                        sequence_id=f"sample-{len(inputs)}",
                        stop_reason="stop",
                    )
                ]
            )

        async def run():
            async with calculator_workbench() as bench:
                return await play(
                    self.tok,
                    SimpleNamespace(sample=sample),
                    bench,
                    "v1",
                    case or dict(case_id="practice", question="Compute seven plus five", result="12"),
                    "training-1",
                    0,
                    329,
                    VERIFIER,
                    lambda name, **k: events.append((name, k)),
                )

        episode = asyncio.run(run())
        requests = [e for k, e in events if k == "sample_requested"]
        self.assertEqual(len(requests), len(script))
        self.assertEqual(len(episode.turns), len(requests))
        return episode, requests

    def test_direct_answer(self):
        ep, _ = self.replay(["### ANSWER: 11 ###"])
        self.assertEqual(ep.reward, 0)

    def test_replay_recorded_modal_billet_episode(self):
        # Adapt the recorded function call to the Qwen template. The actual tool
        # result, next model decision, extractor and verifier should agree.
        case = {
            "case_id": "ape210k__00444672",
            "question": "A cylindrical billet with a base radius of 2 cm and a length of 8 cm is forged into a conical part with a base radius of 4 cm. Find the length of this conical part.",
            "result": "6",
            "split": "train",
        }
        call = "<tool_call>\n<function=calculate>\n<parameter=expression>\n8 * (4/2)^(1/3)\n</parameter>\n</function>\n</tool_call>"
        ep, requests = self.replay([call, "### ANSWER: 10.079368399158986 ###"], case)
        self.assertEqual(requests[1]["messages"][-1]["content"], "10.079368399158986")
        self.assertEqual(ep.reward, 0)

    def test_parallel_envelopes_match_modal_single_call_response(self):
        calls = "".join(
            f"<tool_call><function=calculate><parameter=expression>{expr}</parameter></function></tool_call>"
            for expr in ("7+5", "99+99")
        )
        ep, requests = self.replay([calls, "### ANSWER: 12 ###"])
        self.assertEqual(requests[1]["messages"][-1]["content"], "12")
        self.assertEqual(len(requests[1]["messages"][-2]["tool_calls"]), 1)
        self.assertEqual(ep.reward, 1)

    def test_tool_error_then_tool_then_reflection(self):
        def call(expression):
            return f"<tool_call>\n<function=calculate>\n<parameter=expression>\n{expression}\n</parameter>\n</function>\n</tool_call>"

        ep, req = self.replay([call("unknown_reader_symbol + 1"), call("7+5"), "### ANSWER: 12 ###"])
        self.assertIn("Unknown identifier", req[1]["messages"][-1]["content"])
        self.assertEqual(req[2]["messages"][-1]["content"], "12")
        self.assertTrue(req[1]["tools"])
        self.assertEqual(req[2]["tools"], [])
        self.assertEqual(ep.reward, 1)


def episodes(rewards=(0, 0, 0, 1)):
    return [
        Episode(
            str(i),
            "q",
            r,
            [Turn("v", f"{i}-a", [7, 8], [20 + i, 29], [-9.0, -8.0], "stop")]
            + ([Turn("v", f"{i}-b", [70, 80, 90], [33], [-7.0], "stop")] if i % 2 else []),
        )
        for i, r in enumerate(rewards)
    ]


class Method(unittest.TestCase):
    def test_causal_shift_mask_fragments_and_reference_advantages(self):
        rows = fragments(episodes(), "v", ["q"])
        paired = value_data(rows)
        self.assertEqual(paired[0].model_input.to_ints(), [7, 8, 20])
        self.assertEqual(paired[1].model_input.to_ints(), [7, 8, 20])
        self.assertEqual(paired[0].loss_fn_inputs["target_tokens"].tolist(), [16] * 3)
        self.assertEqual(rows[0].targets[rows[0].start :], [20, 29])
        for mode in ("gae", "grpo"):
            mask = torch.zeros(len(rows), 4)
            val = torch.zeros_like(mask)
            reward = torch.zeros_like(mask)
            cache = []
            for i, r in enumerate(rows):
                n = len(r.targets) - r.start
                mask[i, :n] = 1
                val[i, :n] = torch.arange(n) * 0.1 + i * 0.3
                cache.append(val[i, :n])
                reward[i, 0] = r.reward
            batch = SimpleNamespace(
                batch=dict(response_mask=mask, values=val, token_level_rewards=reward),
                non_tensor_batch=dict(
                    rollout_id_list=[r.episode for r in rows], data_id_list=["q"] * len(rows)
                ),
            )
            with (
                patch.object(matched_runtime.audit, "emit"),
                patch.dict(matched_runtime.audit._STATE, step=1),
            ):
                matched_runtime.advantages(batch, adv_estimator=mode)
            expected = batch.batch
            for i, (r, a) in enumerate(
                zip(rows, advantages(rows, cache if mode == "gae" else None), strict=True)
            ):
                torch.testing.assert_close(a, expected["advantages"][i, : len(a)])
                self.assertAlmostEqual(r.weight, expected["matched_weights"][i, 0].item())
        with self.assertRaises(ValueError):
            fragments(episodes() + episodes(), "v", ["q"])
        with self.assertRaises(ValueError):
            fragments(episodes(), "old", ["q"])

    def test_losses_and_derivatives(self):
        # Inside, outside each asymmetric clip and beyond the negative dual cap.
        old = torch.full((6,), -4.0, dtype=torch.float64)
        ratio = torch.tensor([0.6, 1.0, 1.6, 0.6, 2.0, 4.0], dtype=torch.float64)
        current = (old + ratio.log()).requires_grad_()
        adv = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
        loss = surrogate(current, old, adv)
        torch.testing.assert_close(loss, ratio.new_tensor([-0.6, -1.0, -1.3, 0.8, 2.0, 3.0]))
        loss.sum().backward()
        torch.testing.assert_close(current.grad, ratio.new_tensor([-0.6, -1.0, 0.0, 0.0, 2.0, 0.0]))
        pred = torch.tensor([0.8, -1.0, 2.0], requires_grad=True)
        loss = squared_value(pred, torch.zeros(3), 1.0)
        torch.testing.assert_close(loss, torch.tensor([0.125, 2.0, 0.5]))
        loss.sum().backward()
        torch.testing.assert_close(pred.grad, torch.tensor([0.0, -2.0, 1.0]))

    def test_sdk_whole_collection_critic_before_actor(self):
        class Client:
            def __init__(self, role):
                self.role = role
                self.offset = 0.0

            def forward(self, data, loss_fn):
                out = []
                for d in data:
                    target = d.loss_fn_inputs["target_tokens"].tolist()
                    lp = [-4.0 + self.offset + 0.1 * i * (1 if t == 16 else -1) for i, t in enumerate(target)]
                    out.append({"logprobs": tinker.TensorData(lp, "float32")})
                return Mock(result=lambda timeout: tinker.types.ForwardBackwardOutput("test", out, {}))

            def forward_backward_custom(self, data, fn):
                f = self.forward(data, "cross_entropy").result(1)
                result = TrainingClient._compute_custom_loss(data, fn, f)
                weighted[self.role] = [d.loss_fn_inputs["weights"].tolist() for d in result.data]
                return Mock(result=lambda timeout: f)

            def optim_step(self, params):
                called.append(self.role)
                self.offset += 1.0
                return Mock(result=lambda timeout: tinker.types.OptimStepResponse(metrics={}))

        for constant in (False, True):
            called, weighted, logs = [], {}, []
            rows = fragments(episodes((1, 1, 1, 1)) if constant else episodes(), "v", ["q"])
            update(
                Client("actor"),
                None if constant else Client("critic"),
                rows,
                lambda name, **d: logs.append((name, d)),
            )
            self.assertEqual(called, ["actor"] if constant else ["critic", "actor"])
            for r, w in zip(rows, weighted["actor"], strict=True):
                self.assertEqual(w[: r.start], [0.0] * r.start)
            if constant:
                self.assertFalse(any(any(w) for w in weighted["actor"]))
            else:
                for a, b in zip(weighted["critic"][::2], weighted["critic"][1::2], strict=True):
                    self.assertEqual(a, [-x for x in b])
                r = next(d for k, d in logs if k == "training_row")
                self.assertAlmostEqual(r["old_logprobs"][0], -4.1, places=5)
                self.assertNotEqual(r["old_logprobs"][0], -9.0)
                self.assertAlmostEqual(r["old_values"][0], 0.2, places=5)


class Accounting(unittest.TestCase):
    def test_same_day_credit_authority(self):
        checked = "2026-12-13T22:30:00+00:00"
        facts = dict(
            checked_at=checked,
            authorization_date_utc="2026-12-13",
            operator_verified_credit_only_today=True,
            storage_plan="free",
            no_payment_method=True,
        )
        self.assertTrue(money.same_day_credit(facts))
        for change in (
            {"authorization_date_utc": "2026-12-12"},
            {"operator_verified_credit_only_today": False},
            {"no_payment_method": False},
            {"storage_plan": "existing-paid"},
        ):
            self.assertFalse(money.same_day_credit({**facts, **change}))

    def test_hold_across_attempts_ambiguous_submissions_and_settlement(self):
        plan = dict(
            groups=GROUPS,
            attempts=4,
            evaluation=list(range(64)),
            max_turns=3,
            algorithm="ppo-mc",
            ttl_seconds=21600,
        )
        now = datetime.now(UTC)
        facts = dict(
            account_reference="fixture",
            evidence="synthetic",
            storage_plan="free",
            expiry=(now + timedelta(days=3)).isoformat(),
            checked_at=now.isoformat(),
            eligible_usd=10,
            closeout_usd=1,
            other_obligations_usd=0,
            train_per_m=0.737,
            prefill_per_m=0.1,
            sample_per_m=0.5,
            batch_non_token_usd=1,
            no_overage_required=True,
            covered_operations_verified=True,
            storage_headroom_bytes=100 * 10**9,
            storage_free_slots=90,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(money, "STATE", Path(tmp)),
            patch.object(money, "DB", Path(tmp) / "ledger"),
        ):
            money.review(facts)
            cost, _ = money.reserve("first", "v1", plan)
            self.assertGreater(cost, 4_000_000)
            money.begin_phase("first", "v1", "producer")
            with self.assertRaises(sqlite3.IntegrityError):
                money.begin_phase("first", "v1", "producer")
            with self.assertRaises(ValueError):
                money.review(facts)
            money.review({**facts, "reconciled_attempts": {"first": "fixture provider receipt"}})
            with self.assertRaises(ValueError):
                money.reserve("new-source", "v2", plan)


class Transport(unittest.IsolatedAsyncioTestCase):
    async def test_sdk_duplicate_rejection_and_ambiguous_failure(self):
        import httpx
        import time
        from companion.limits import calculator_limits

        calls, events = [], []

        def server(request):
            calls.append(request.url.path)
            if request.content == b"ambiguous":
                raise httpx.ReadTimeout("response lost")
            return httpx.Response(200, json={"request_id": "fixture"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
            with calculator_limits({"optim_step": 5}, time.time() + 60, lambda k, **d: events.append((k, d))):
                url = "https://fixture.invalid/api/v1/optim_step"
                await client.post(url, content=b"one")
                with self.assertRaises(RuntimeError):
                    await client.post(url, content=b"one")
                with self.assertRaises(httpx.ReadTimeout):
                    await client.post(url, content=b"ambiguous")
                with self.assertRaises(RuntimeError):
                    await client.post(url, content=b"three")
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            [k for k, _ in events], ["http_submit", "http_accept", "http_submit", "http_unresolved"]
        )
        self.assertEqual(events[1][1]["operation"], "fixture")


if __name__ == "__main__":
    unittest.main()
