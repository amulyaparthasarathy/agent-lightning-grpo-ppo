"""Unit 7's self-contained simulation. No session, provider or user files as inputs."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
from experiment import reader_contract as c, reader_integration
from scripts import reader_analysis as analysis


SIMULATED = dict(synthetic_fixture=True, evidence_class='simulated-trace')


def training(folder):
    """Count two batches as in updates. Reproduce the GRPO arithmetic without tensors."""
    lines = []
    for step in (1, 2):
        attempts = [
            dict(group=g, case_id=f'train-{step}-{g}', rollout=f'try-{step}-{g}-{i}',
                 reward=int(step == 2 and g == 0 and i == 1), original_generated_tokens=4)
            for g in range(8) for i in range(4)
        ]
        path = folder/f'batch-{step}.json'
        path.write_text(json.dumps(dict(SIMULATED, trajectories=attempts), indent=2) + '\n')
        data = analysis.read(path)['trajectories']
        same, _ = analysis.batch_counts(data, {f'train-{step}-{g}' for g in range(8)})
        rewards = [row['reward'] for row in data if row['group'] == 0]
        advantages = [round((r - mean(rewards)) / (stdev(rewards) + 1e-6), 2) for r in rewards]
        lines.extend([f'Batch {step} | mixed groups {8 - same}/8',
                      f'  First group {rewards} | advantages {advantages}'])
    return lines


def episode(folder, stage, key, expression, expected, answer, *, tool=False):
    """Write simulated spans in the calculator trace format and follow the observation."""
    trace = f'{stage}-{key}'
    identity = dict(SIMULATED, schema_version=1, trace_id=trace, case_id=key,
                    experiment_id='practice', wandb_run_id=f'practice-{stage}', phase=stage,
                    policy_version='matched-rollout-mean-v2', model_profile='llama3b',
                    eval_split='heldout', route_mode='val', rollout_id=trace, attempt_id=trace,
                    execution_status='ok', exception=None)
    spans = []

    def add(kind, name, start, end, inputs, outputs):
        spans.append(dict(identity, kind=kind, name=name, span_id=name,
                          parent_span_id=None if kind == 'episode' else 'episode',
                          started_at=f'2026-01-01T00:00:0{start}Z', ended_at=f'2026-01-01T00:00:0{end}Z',
                          inputs=inputs, outputs=outputs))

    question = f'Calculate {expression}'
    messages = [dict(type='UserMessage', content=question)]
    if tool:
        args = dict(expression=expression)
        call = dict(id='call-1', name='calculate', arguments=json.dumps(args))
        add('llm', 'request', 1, 2, dict(messages=messages), dict(content=[call], finish_reason='function_calls'))
        add('tool', 'calculate', 3, 4, dict(tool_call_id='call-1', arguments=args),
            dict(name='calculate', is_error=False, result=[dict(type='TextResultContent', content='5')]))
        observation = dict(call_id='call-1', name='calculate', content='5', is_error=False)
        messages = messages + [dict(type='AssistantMessage', content=[call]),
                               dict(type='FunctionExecutionResultMessage', content=[observation])]
    raw = f'### ANSWER: {answer} ###'
    add('llm', 'final', 5, 6, dict(messages=messages), dict(content=raw, finish_reason='stop'))
    add('episode', 'episode', 0, 7, dict(question=question),
        dict(raw_answer=raw, answer=answer, reward_posted=True, reward=int(answer == expected)))
    path = folder/f'{trace}.jsonl'
    path.write_text(''.join(json.dumps(span) + '\n' for span in spans))
    records = analysis.rows(path)
    request = dict(job=dict(job_id='practice'), stage=dict(name=stage, wandb=dict(id=f'practice-{stage}')))
    chains = reader_integration.chains(records, request, evidence_class='simulated-trace')
    analysis.need(len(chains) == int(tool), 'unexpected practice interaction')
    outputs = records[-1]['outputs']
    entry = dict(chains=chains, file=path.name, sha256=c.file_hash(path))
    return analysis.Case(question, outputs['raw_answer'], outputs['answer'], outputs['reward'], entry)


def practice(folder, answer):
    lines = training(folder)
    before, after = {}, {}
    # Separate evaluation questions. Only the later answer to A varies between runs.
    for key, expression, expected, first, last in (
            ('A', '2+3', '5', '-1', answer),
            ('B', '6-2', '4', '4', '3'),
            ('C', '3*3', '9', '9', '9')):
        before[key] = episode(folder, 'baseline', key, expression, expected, first, tool=key == 'A')
        after[key] = episode(folder, 'checkpoint-eval', key, expression, expected, last, tool=key == 'A')
    example = before['A']
    lines.extend(analysis.chain_lines(folder/example.entry['file'], example))
    lines.extend(analysis.pair_lines('Simulation', before, after, list(before)))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--answer', choices=('5', '-1'), default='5',
                        help='final answer to A after the simulated update (default 5)')
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        sys.exit('Run practice from the repository root.')
    local = ROOT/'.local'
    try:
        local.mkdir(mode=0o700, exist_ok=True)
        if local.is_symlink():
            raise ValueError('linked directory')
        folder = Path(tempfile.mkdtemp(prefix='unit7-', dir=local)).relative_to(ROOT)
        lines = practice(folder, args.answer)
    except (OSError, ValueError):
        sys.exit('Practice failed. Check the local files and permissions. Use a regular .local directory.')
    print('Simulated practice only. No model or training ran.')
    print('Practice files:', folder)
    print(*lines, sep='\n')


if __name__ == '__main__':
    main()
