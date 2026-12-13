"""CPU service doubles for study execution, journal replay and independent evaluation."""

import json
import time
import unittest
from contextlib import ExitStack, asynccontextmanager, contextmanager
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import tinker
import torch

from companion import recovery
from companion import study_execution as x
from companion import workshop as w
from companion.grpo import Episode, Turn
from companion.test_calculator_reload import TinyRole, done
from experiment.matched_contract import digest


def fixture(algorithm):
    # Two updates exercise full recovery without claiming that this is a study seed.
    return {
        "algorithm": algorithm,
        "groups": [["question1"], ["question2"]],
        "group_size": 4,
        "questions_per_update": 1,
        "attempts": 4,
        "evaluation": ["dev"],
        "final_evaluation": ["test"],
        "evaluation_steps": [0, 1, 2],
        "final_evaluation_steps": [0, 2],
        "model": w.MODEL,
        "rank": 8,
        "logical_run_id": "synthetic-run",
        "protocol_sha256": "fixture",
        "target_updates": 2,
        "schedule_sha256": "synthetic-schedule",
        "segment_max_updates": 1,
        "max_turns": 3,
        "ttl_seconds": 604800,
        "seeds": {"actor_sampling": 329},
        "binding": {"project_id": "synthetic-project"},
        "source": "fixture-source",
        "run_seed": 9,
        "secondary": "earliest in a development tie",
        "wandb": {"entity": "test", "project": "test", "id": "fixture"},
    }


class Role(TinyRole):
    def get_info(self):
        return SimpleNamespace(
            model_id=self.role,
            model_data=SimpleNamespace(model_name=w.MODEL),
            is_lora=True,
            lora_rank=8,
            optimizer_config=SimpleNamespace(type="adamw"),
        )


def fixture_segment(root, algorithm, action, *, until=None, panel="development", step=None, interrupt=None):
    from companion import hosted, study_accounting, study_plan

    root = Path(root)
    store = root / "store"
    store.mkdir(exist_ok=True)

    def count(route):
        with (root / "calls").open("a") as out:
            out.write(route + "\n")

    @contextmanager
    def admit(*args, **kw):
        count("reservation")
        if interrupt == "deny":
            attempt_dir = kw["run_dir"] / "attempts" / args[1]
            assert (attempt_dir / "attempt.json").is_file()
            assert (attempt_dir / "events.jsonl").read_bytes() == b""
            raise ValueError("synthetic admission denial")
        yield time.time() + 300

    def saved(_, path):
        _, segment, name = path.removeprefix("tinker://").split("/")
        kind = {"weights": "training", "sampler_weights": "sampler"}[segment]
        return tinker.types.Checkpoint.model_validate_json((store / f"{name}-{kind}.json").read_bytes())

    def restore(path):
        c = Role(uuid4().hex, store)
        state = torch.load(store / (path.split("/")[-1] + ".pt"))
        c.parameter.data.copy_(state["parameter"])
        c.optim.load_state_dict(state["optimizer"])
        count("restore")
        return done(c)

    @contextmanager
    def session(*, project_id, **_):
        assert project_id == "synthetic-project"
        count("session")
        models = [SimpleNamespace(model_name=w.MODEL, trainable=True, sampleable=True)]
        rest = SimpleNamespace(get_server_capabilities=lambda: done(SimpleNamespace(supported_models=models)))
        yield SimpleNamespace(
            create_rest_client=lambda: rest, create_training_client_from_state_with_optimizer=restore
        )

    async def sample(prompt, num_samples, sampling_params):
        count("sample")
        return SimpleNamespace(
            sequences=[
                SimpleNamespace(sequence_id=uuid4().hex, tokens=[16], logprobs=[-2.0], stop_reason="stop")
            ]
        )

    async def play(tok, client, bench, policy, case, stage, attempt, stream, verifier, emit):
        cid = case["case_id"]
        name = f"{stage}/{cid}/{attempt}"
        params = tinker.SamplingParams(max_tokens=1, seed=stream)
        prompt = [1, 2]
        emit(
            "sample_requested", episode=name, turn=0, prompt=prompt, policy=policy, params=params.model_dump()
        )
        result = await client.sample(
            tinker.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params
        )
        (s,) = result.sequences
        turn = Turn(policy, s.sequence_id, prompt, s.tokens, s.logprobs, s.stop_reason)
        emit("sample_received", episode=name, turn=0, sample=vars(turn))
        if interrupt == "partial" and attempt == 1:
            raise InterruptedError("fixture interrupt after receipt before terminal")
        reward = int(attempt % 2 == 0)
        emit("terminal", episode=name, policy=policy, case_id=cid, reward=reward, answer=str(reward))
        return Episode(name, cid, reward, [turn])

    @asynccontextmanager
    async def bench():
        yield None

    normal_optim = Role.optim_step

    def optim(client, params):
        count("optimizer")
        receipt = normal_optim(client, params)
        if interrupt == "ambiguous":
            raise InterruptedError("fixture lost optimizer response")
        return receipt

    f = fixture(algorithm)
    cases = {cid: {"case_id": cid} for cid in ["question1", "question2", "dev", "test"]}
    with ExitStack() as stack:
        for owner, name, impl in (
            (study_plan, "validate", Mock()),
            (study_plan, "load_inputs", Mock(return_value=cases)),
            (study_accounting, "segment", admit),
            (study_accounting, "verify_binding", Mock(return_value="test-session")),
            (study_accounting, "reserved_prices", Mock(return_value={})),
            (study_accounting, "rotate", Mock()),
            (hosted, "tokenizer", lambda: Mock(encode=lambda k, **kw: [16 if k == "1" else 15])),
            (hosted, "sampler", lambda *a, **k: SimpleNamespace(sample=sample)),
            (tinker, "ServiceClient", session),
            (w, "metadata", saved),
            (w, "role_client", lambda _, role, *args: Role(role, store)),
            (w, "play", play),
            (w, "calculator_workbench", bench),
            (Role, "optim_step", optim),
        ):
            stack.enter_context(patch.object(owner, name, impl, create=False))
        return x.execute(
            f,
            root / "run",
            data_dir=None,
            final_file=None,
            action=action,
            until=until,
            panel=panel,
            step=step,
            authorization=None,
            review=None,
        )


def independently(root, alg, panel, step):
    child = get_context("spawn").Process(
        target=fixture_segment, args=(root, alg, "evaluate"), kwargs={"panel": panel, "step": step}
    )
    child.start()
    child.join(75)
    if child.is_alive():
        child.kill()
        child.join()
    if child.exitcode != 0:
        raise AssertionError(f"Independent CPU evaluation exit code {child.exitcode}")


class Segments(unittest.TestCase):
    def test_absolute_plan_partial_collection_pause_terminal_and_independent_eval(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            alg = "ppo-mc"
            start = fixture_segment(root, alg, "train", until=0)
            self.assertEqual((start["step"], start["due_development"]), (0, [0]))
            with self.assertRaisesRegex(ValueError, "fresh local process"):
                fixture_segment(root, alg, "evaluate", step=0)
            with self.assertRaisesRegex(ValueError, "development evaluation"):
                fixture_segment(root, alg, "train", until=1)
            independently(root, alg, "development", 0)
            with self.assertRaises(InterruptedError):
                fixture_segment(root, alg, "train", until=1, interrupt="partial")
            partial = x.status(fixture(alg), root / "run")
            self.assertEqual((partial["step"], partial["last_attempt"]), (0, "failed"))
            paused = fixture_segment(root, alg, "train", until=1)
            self.assertEqual((paused["step"], paused["last_attempt"]), (1, "paused"))
            independently(root, alg, "development", 1)
            terminal = fixture_segment(root, alg, "train", until=2)
            self.assertTrue(terminal["training_complete"])
            self.assertFalse(terminal["evaluation_complete"])
            for p, step in [("development", 2), ("final", 0), ("final", 2)]:
                independently(root, alg, p, step)
            run = root / "run"
            before = (root / "calls").read_text()
            self.assertTrue(
                fixture_segment(root, alg, "evaluate", panel="final", step=2)["evaluation_complete"]
            )
            fixture_segment(root, alg, "train", until=2)
            self.assertEqual(before, (root / "calls").read_text())
            self.assertEqual(before.splitlines().count("optimizer"), 4)
            self.assertEqual(before.splitlines().count("sample"), 13)
            from companion import study_tracking

            with patch("companion.study_plan.validate"):
                package = study_tracking.study_package(fixture(alg), run, include_final=True)
            amounts = {r["key"]: r["metrics"] for r in package["records"]}
            self.assertEqual(amounts["training-2"]["policy_ratio"]["tokens"], 4)
            self.assertEqual(amounts["final-2"]["evaluation_updates"], 0)

            history = {}
            sink = SimpleNamespace(
                history=lambda: history,
                open=Mock(),
                close=Mock(),
                append=lambda r: history.update({r["key"]: digest(r)}),
            )
            sync = study_tracking.synchronize(package, root / "sync", lambda _: sink)
            self.assertEqual(sync["appended"], len(package["records"]))
            with self.assertRaises(ConnectionError):
                study_tracking.synchronize(
                    package, root / "failed-sync", Mock(side_effect=ConnectionError("offline fixture"))
                )
            self.assertEqual(before, (root / "calls").read_text())
            for p in (run / "evaluations").glob("*.json"):
                result = x.load(p)
                boundary = x.load(run / "boundaries" / f"step-{result['step']}.json")["data"]
                self.assertEqual(result["policy"], boundary["snapshot"]["tinker_path"])
                self.assertEqual(result["evaluation_updates"], 0)

    def test_local_attempt_exists_before_reservation_without_provider_dispatch(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "synthetic admission denial"):
                fixture_segment(root, "grpo", "train", until=0, interrupt="deny")
            self.assertEqual((root / "calls").read_text().splitlines(), ["reservation"])
            state = x.status(fixture("grpo"), root / "run")
            self.assertEqual((state["step"], state["last_attempt"]), (None, "admission_denied"))
            self.assertIsNone(state["reconciliation_required"])

    def test_ambiguous_optimizer_blocks_all_resubmissions(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            fixture_segment(root, "grpo", "train", until=0)
            independently(root, "grpo", "development", 0)
            with self.assertRaises(InterruptedError):
                fixture_segment(root, "grpo", "train", until=1, interrupt="ambiguous")
            before = (root / "calls").read_text()
            with self.assertRaisesRegex(ValueError, "Optimizer submission"):
                fixture_segment(root, "grpo", "train", until=1)
            self.assertEqual(before, (root / "calls").read_text())
            self.assertEqual(before.splitlines().count("optimizer"), 1)


class NumericBoundaries(unittest.TestCase):
    def test_decimal_order_role_evidence_and_journal(self):
        for low, high in [(1, 2), (9, 10), (99, 100)]:
            with self.subTest(high=high), TemporaryDirectory() as folder:
                root = Path(folder)
                prior = root / "prior"
                prior.mkdir()
                plan = {"groups": [["q"]] * high, "algorithm": "ppo-mc"}
                w.write(prior / "plan.json", plan)
                for n in (low, high):
                    states = {}
                    for role in ("actor", "critic"):
                        states[role] = {
                            "checkpoint_type": "training",
                            "tinker_path": f"{role}/{n}",
                            "user_metadata": {"role": role, "step": str(n), "plan": digest(plan)},
                        }
                        w.record(prior, "checkpoint", role=role, step=n, checkpoint=states[role])
                    recovery.seal(prior, plan, n, {}, states, {})
                for test in ("valid", "missing-role", "modified-journal"):
                    dest = root / test
                    dest.mkdir()
                    path = prior / f"step-{high}.json"
                    original = path.read_bytes()
                    if test == "valid":
                        self.assertEqual(recovery.recover(prior, dest, plan), high)
                    elif test == "missing-role":
                        seal = x.load(path)
                        del seal["data"]["states"]["actor"]
                        seal["digest"] = digest(seal["data"])
                        path.write_text(json.dumps(seal))
                        with self.assertRaisesRegex(ValueError, "Incomplete role-state"):
                            recovery.recover(prior, dest, plan)
                        path.write_bytes(original)
                    else:
                        journal = prior / "events.jsonl"
                        journal.write_bytes(journal.read_bytes().replace(b"critic", b"Critic"))
                        with self.assertRaisesRegex(ValueError, "journal prefix differs"):
                            recovery.recover(prior, dest, plan)


class DeletionTransport(unittest.IsolatedAsyncioTestCase):
    async def test_different_owned_paths_and_ambiguous_sdk_retry(self):
        import httpx

        from companion.limits import calculator_limits

        seen = []

        def server(request):
            seen.append(request.url.path)
            if request.url.path.endswith("two"):
                raise httpx.ReadTimeout("synthetic lost deletion response")
            return httpx.Response(204)

        events = []
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(server), headers={"Content-Type": "application/json"}
        ) as client:
            with calculator_limits(
                {"delete_checkpoint": 3}, time.time() + 10, lambda k, **v: events.append((k, v))
            ):
                await client.delete("https://fixture.invalid/checkpoints/one")
                with self.assertRaisesRegex(RuntimeError, "duplicate"):
                    await client.delete("https://fixture.invalid/checkpoints/one")
                with self.assertRaises(httpx.ReadTimeout):
                    await client.delete("https://fixture.invalid/checkpoints/two")
                with self.assertRaises(RuntimeError):
                    await client.delete("https://fixture.invalid/checkpoints/two")
        self.assertEqual(len(seen), 2)
        self.assertEqual(
            [k for k, _ in events], ["http_submit", "http_accept", "http_submit", "http_unresolved"]
        )
        self.assertNotEqual(events[0][1]["fingerprint"], events[2][1]["fingerprint"])
