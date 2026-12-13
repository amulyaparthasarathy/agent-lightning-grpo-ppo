"""Adapter from the existing AutoGen calculator agent to Qwen's pinned chat template."""

import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from autogen_agentchat.agents import AssistantAgent
from autogen_core import FunctionCall
from autogen_core.models import CreateResult, ModelFamily, RequestUsage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.openai._openai_client import convert_tools, to_oai_type
from autogen_ext.tools.mcp import McpWorkbench, StdioServerParams
import tinker

from companion.grpo import Episode, Turn
from experiment.matched_contract import file_hash, seed

VERIFIER = "3ab2f51ff33f13e38daa0909e3d5e90c6fd72562677559411d229dad456813ff"
CALL = re.compile(r"<tool_call>\s*<function=([^<>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^<>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def decode_call(text, enabled, identity):
    if not enabled or "<tool_call>" not in text:
        return text
    matches = list(CALL.finditer(text))
    if not matches:  # An unfinished tool envelope is ordinary assistant text.
        return text
    if len(matches) > 1:
        raise ValueError("Parallel tool requests exceed the frozen protocol")
    name, body = matches[0].groups()
    args = dict(PARAM.findall(body))
    if PARAM.sub("", body).strip() or len(args) != len(PARAM.findall(body)):
        raise ValueError("Malformed tool argument envelope")
    return [FunctionCall(id=identity, name=name, arguments=json.dumps(args))]


class CalculatorClient(OpenAIChatCompletionClient):
    """Only message conversion is shared with OpenAI. All inference uses the supplied sampler."""

    def __init__(self, tok, sampler, policy, identity, temperature, stream, emit):
        super().__init__(
            model="auto",
            api_key="unused",
            base_url="http://127.0.0.1:1",
            model_info=dict(
                vision=False,
                function_calling=True,
                json_output=False,
                family=ModelFamily.UNKNOWN,
                structured_output=False,
            ),
        )
        self.tok, self.sampler, self.policy = tok, sampler, policy
        self.identity, self.temperature, self.stream, self.emit = identity, temperature, stream, emit
        self.turns = []

    async def create(self, messages, *, tools=(), tool_choice="auto", **kwargs):
        history = [dict(m) for item in messages for m in to_oai_type(item)]
        for message in history:
            for call in message.get("tool_calls", []):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        schemas = convert_tools(tools) if tool_choice != "none" else []
        prompt = self.tok.apply_chat_template(
            history,
            tools=schemas or None,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if not 0 < len(prompt) <= 2048 or len(self.turns) >= 3:
            raise ValueError("Calculator context or tool iteration limit exceeded")
        index = len(self.turns)
        params = tinker.SamplingParams(
            temperature=self.temperature,
            max_tokens=1024,
            top_k=-1,
            top_p=1.0,
            stop=[self.tok.eos_token_id],
            seed=seed(self.stream, index),
        )
        self.emit(
            "sample_requested",
            episode=self.identity,
            turn=index,
            messages=history,
            tools=schemas,
            prompt=prompt,
            policy=self.policy,
            params=params.model_dump(),
        )
        response = await self.sampler.sample(
            tinker.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params
        )
        (seq,) = response.sequences
        turn = Turn(self.policy, seq.sequence_id, prompt, seq.tokens, seq.logprobs or [], seq.stop_reason)
        self.emit("sample_received", episode=self.identity, turn=index, sample=asdict(turn))
        turn.validate(prompt_limit=2048, output_limit=1024, stops=("stop", "length"))
        self.turns.append(turn)
        tokens = turn.tokens[:-1] if turn.tokens[-1] == self.tok.eos_token_id else turn.tokens
        text = self.tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        content = decode_call(text, bool(schemas), f"call-{index}")
        return CreateResult(
            content=content,
            finish_reason="function_calls" if isinstance(content, list) else seq.stop_reason,
            usage=RequestUsage(len(prompt), len(turn.tokens)),
            cached=False,
        )


def score(raw, expected, verifier):
    match = re.search(r"###\s*ANSWER:\s*(.+?)(\s*###|$)", raw)
    answer = match.group(1).strip() if match else raw.strip()
    if file_hash(verifier) != VERIFIER:
        raise ValueError("Calc-X verifier revision differs")
    # The upstream numerical scorer parses model text with SymPy. Give it no
    # credentials, network, host home or writable project files.
    import sympy
    import mpmath

    cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        str(verifier),
        "/score/eval_utils.py",
    ]
    for pkg in (sympy, mpmath):
        cmd.extend(["--ro-bind", str(Path(pkg.__file__).parent), "/score/" + pkg.__name__])
    script = (
        "import json,sys,resource; resource.setrlimit(resource.RLIMIT_CPU,(5,5));"
        "resource.setrlimit(resource.RLIMIT_AS,(536870912,536870912));"
        "sys.path.insert(0,'/score');from eval_utils import scalar_are_results_same;"
        "print(int(scalar_are_results_same(*json.load(sys.stdin),1e-2)))"
    )
    result = subprocess.run(
        [*cmd, "/usr/bin/python3.12", "-IS", "-c", script],
        input=json.dumps([answer, expected]),
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    ).stdout.strip()
    if result not in ("0", "1"):
        raise ValueError("Invalid verifier receipt")
    return answer, int(result)


async def play(tok, sampler, workbench, policy, case, stage, attempt, stream, verifier, emit):
    identity = f"{stage}/{case['case_id']}/{attempt}"
    client = CalculatorClient(tok, sampler, policy, identity, float(stage.startswith("train")), stream, emit)
    prompt = (
        f"{case['question']} Output the answer when you are ready. The answer should be surrounded by "
        "three sharps (`###`), in the form of ### ANSWER: <answer> ###."
    )
    try:
        agent = AssistantAgent(
            name="calc",
            model_client=client,
            workbench=workbench,
            reflect_on_tool_use=True,
            max_tool_iterations=2,
        )
        response = await asyncio.wait_for(agent.run(task=prompt), timeout=300)
        for message in response.messages[1:]:
            emit("agent_message", episode=identity, message=message.model_dump(mode="json"))
        raw = str(response.messages[-1].content)
        answer, reward = score(raw, case["result"], verifier)
        emit(
            "terminal",
            episode=identity,
            case_id=case["case_id"],
            policy=policy,
            raw=raw,
            answer=answer,
            reward=reward,
        )
        return Episode(identity, case["case_id"], reward, client.turns)
    finally:
        await client.close()


def calculator_workbench():
    params = StdioServerParams(
        command=sys.executable,
        args=["-m", "mcp_server_calculator"],
        env={"PATH": os.defpath},
        read_timeout_seconds=120,
    )
    return McpWorkbench(params)
