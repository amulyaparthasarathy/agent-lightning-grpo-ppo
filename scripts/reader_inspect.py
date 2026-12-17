"""Read a saved calculator status locally. Never contact the provider."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import matched_supervisor as supervisor, reader_contract as c
from experiment import reader_evidence as evidence, reader_source


def require(ok):
    if not ok:
        raise ValueError('Inconsistent snapshot')


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def read(path):
    require(not path.is_symlink() and path.is_file())
    value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
    require(isinstance(value, dict))
    c.digest(value)  # Reject non-finite numbers, even in unused fields.
    return value


def timestamp(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
    return value


def validate_session(plan, profile):
    require(profile['task'] == 'calculator-v1' and c.digest(profile) == plan['configuration_sha256'])
    # reader_source strips GIT_* overrides. Pass the flag directly so even
    # git status cannot refresh the index. Scope this to the local CLI check.
    git = reader_source.git

    def read_only(root, *args):
        return git(root, '--no-optional-locks', *args)

    try:
        reader_source.git = read_only
        c.validate_current(plan, profile, training=True)
    finally:
        reader_source.git = git


def submission_calls(plan, sha, operations, local):
    c.exact(operations, 'prepare preflight launch', 'operations')
    for op in operations.values():
        c.exact(op, 'submission result', 'operation')
    launch = operations['launch']
    require(launch['result'] is None and c.digest(launch['submission']) == c.digest(local))
    require(local['action'] == 'launch' and local['plan_sha256'] == sha
            and local['status'] == 'submitted' and local['automatic_retry'] is False
            and 'error_type' not in local and re.fullmatch(r'fc-[A-Za-z0-9_-]+', local['call_id']))
    owner, modal = local['ownership'], plan['profile']['modal']
    require(owner['workspace'] == modal['workspace'] and owner['environment'] == modal['environment']
            and re.fullmatch(r'vo-[A-Za-z0-9_-]+', owner['volume_id'])
            and re.fullmatch(r'di-[A-Za-z0-9_-]+', owner['registry_id'])
            and type(owner['volume_backend_version']) is int and owner['volume_backend_version'] in (1, 2))
    require(owner['method'] == 'Workspace.from_context().hydrate()'
            and timestamp(owner['verified_at']) <= timestamp(local['time']))
    # CPU records can be absent. Never reuse a recorded CPU call as a worker.
    calls = {local['call_id']}
    for action in ('prepare', 'preflight'):
        sent, done = operations[action]['submission'], operations[action]['result']
        if sent is None and done is None:
            continue
        expected = sha if action == 'preflight' else c.digest(c.make_plan(plan['profile'], plan['source']))
        require(sent['action'] == action == done['action'] and sent['plan_sha256'] == expected == done['plan_sha256']
                and sent['status'] == 'submitted' and done['status'] == 'completed'
                and sent['call_id'] == done['call_id'] and re.fullmatch(r'fc-[A-Za-z0-9_-]+', sent['call_id'])
                and sent['call_id'] not in calls)
        require(all(sent['ownership'][k] == owner[k] for k in ('workspace', 'environment', 'volume_id', 'registry_id')))
        if action == 'prepare':
            require(c.digest(done['result']) == c.digest(plan['assets']))
        else:
            require(done['result']['status'] == 'passed' and done['result']['plan_sha256'] == sha)
        calls.add(sent['call_id'])
    return calls


def check_stage(row, stage, sha, calls, updated, plan):
    state, call = row['status'], row['call_id']
    require(row['stage'] == stage['name'] and row['output'] == stage['output']
            and c.digest(row['wandb']) == c.digest(stage['wandb']))
    require(state in supervisor.TERMINAL | {'planned', 'submitted', 'started', 'skipped'})
    if state == 'skipped':
        require(call is None and set(row) == {'stage', 'output', 'wandb', 'status', 'call_id', 'reason'})
        return
    start = timestamp(row['submitted_at'])
    require(start <= updated and 'reason' not in row)
    if state == 'planned' or (state == 'unknown' and call is None):
        # Before dispatch, or a lost spawn acknowledgement.
        require(call is None and not {'heartbeat', 'result', 'finished_at', 'cancellation_requested'} & row.keys())
    else:
        require(re.fullmatch(r'fc-[A-Za-z0-9_-]+', call) and call not in calls)
        calls.add(call)
        require(('finished_at' in row) == (state in supervisor.TERMINAL))
        if 'finished_at' in row:
            require(start <= timestamp(row['finished_at']) <= updated)
    if state == 'started' or 'heartbeat' in row:
        beat = row['heartbeat']
        require(state != 'submitted' and beat['call_id'] == call and beat['output'] == stage['output']
                and start <= timestamp(beat['time']) <= updated + 5)
    require(('result' in row) == (state == 'completed'))
    if state in {'unknown', 'cancelled', 'failed'}:
        require(isinstance(row['error'], str) and row['error'])
        if 'cancellation_requested' in row:
            require(row['cancellation_requested'] is True and state != 'unknown')
        if 'cancellation_error' in row:
            require(state == 'unknown' and call is not None)
    else:
        require(not {'error', 'cancellation_requested', 'cancellation_error'} & row.keys())
    if state == 'completed':
        result = row['result']
        proof = result['completion']
        if stage['name'] in ('training', 'checkpoint-eval'):
            require(re.fullmatch(r'[0-9a-f]{64}', proof['checkpoint_sha256']))
        require(result['status'] == 'completed' and result['output'] == stage['output']
                and result['call_id'] == proof['worker']['call_id'] == call
                and evidence.container_identity(proof['worker']['container_id']) == result['container_id']
                and proof['stage'] == stage['name'] and proof['plan_sha256'] == sha
                and proof['wandb_id'] == stage['wandb']['id'] and proof['execution_schema'] == plan['schema']
                and proof['source_sha256'] == c.digest(plan['source'])
                and proof['configuration_sha256'] == plan['configuration_sha256']
                and proof['assets_sha256'] == c.digest(plan['assets'])
                and proof['task_sha256'] == c.digest(plan['task_identity']))


def check_grpo(diagnostics, steps):
    rows = diagnostics['collections']
    require(isinstance(rows, list) and len(rows) == steps)
    mixed = 0
    for row in rows:
        c.exact(row, 'iteration generated_tokens real_rollouts constant_groups', 'GRPO collection')
        require(all(type(value) is int for value in row.values()))
        require(row['generated_tokens'] > 0 and row['real_rollouts'] == 32
                and 0 <= row['constant_groups'] <= 8)
        mixed += 8 - row['constant_groups']
    require({row['iteration'] for row in rows} == set(range(1, steps + 1)))
    total = diagnostics['informative_reward_groups']
    require(type(total) is int and total == mixed)
    require(diagnostics['informative_group_relative_task_advantage']
            == ('observed' if mixed else 'not observed'))


def check_job(plan, job, record, sha, calls, updated, terminal):
    rows, stages = record['stages'], job['stages']
    require(isinstance(rows, list) and len(rows) <= len(stages))
    require(not terminal or len(rows) == len(stages))
    states = []
    for stage, row in zip(stages, rows):
        check_stage(row, stage, sha, calls, updated, plan)
        if job['algorithm'] == c.ALGORITHMS[0] and stage['name'] == 'training' and row['status'] == 'completed':
            check_grpo(row['result']['completion']['learning_diagnostics'], job['steps'])
        states.append(row['status'])
    attempted = [state for state in states if state != 'skipped']
    n = len(attempted)
    require(states == attempted + ['skipped'] * (len(rows) - n))
    require(all(s == 'completed' for s in attempted[:-1]))
    status = record['status']
    denied = False
    if 'dependency_gate' in record or n > 1:
        require(attempted[0] == 'completed')
        admitted = supervisor.baseline_integration_admitted(plan, job, rows[0]['result']['completion'])
        reason = 'baseline_integration_qualified' if admitted else 'baseline_integration_unqualified'
        require(record['dependency_gate'] == dict(stage='baseline', rule='baseline-live-integration-v2',
                                                  admitted=admitted, reason=reason))
        denied = not admitted
        require(admitted or (n == 1 and status == 'failed'))
    if n < len(rows):
        reason = 'baseline_integration_unqualified' if denied else 'dependency_or_supervisor_failed'
        require(terminal and status in {'failed', 'cancelled', 'unknown'})
        require(all(r['reason'] == reason for r in rows[n:]))
    if terminal:
        require(status in supervisor.TERMINAL and all(s in supervisor.TERMINAL for s in attempted))
    # A save immediately before dispatch still carries the preceding job state.
    # A deadline or stop can also close a job between two stages.
    if not n:
        require(status in {'planned', 'failed', 'cancelled'} or (terminal and status == 'unknown'))
    elif attempted[-1] == 'planned':
        require(status == ('planned' if n == 1 else 'completed'))
    elif attempted[-1] == 'completed' and n < len(stages):
        require(status in {'completed', 'failed', 'cancelled'})
    else:
        require(status == attempted[-1])
    if n == len(stages) and attempted[-1] == 'completed':
        train, reload = (r['result']['completion'] for r in rows[1:])
        require(reload['training_worker'] == train['worker']
                and reload['checkpoint_sha256'] == train['checkpoint_sha256']
                and reload['worker']['container_id'] != train['worker']['container_id'])
    return states


def check_index(plan, sha, call, calls, index):
    require(c.digest(index['plan']) == sha and index['study_key'] == supervisor.key(plan)
            and index['owner'] == {'plan_sha256': sha, 'call_id': call})
    jobs, run = index['jobs'], index['status']
    require(set(jobs) == {j['job_id'] for j in plan['jobs']})
    terminal = run in supervisor.TERMINAL
    require((terminal or run == 'started') and ('finished_at' in index) == terminal)
    updated = timestamp(index['updated_at'])
    previous = timestamp(index['started_at'])
    end = timestamp(index['finished_at']) if terminal else updated
    require(previous <= end <= updated)
    lines, ready = [], True
    for job in plan['jobs']:
        record = jobs[job['job_id']]
        states = check_job(plan, job, record, sha, calls, updated, terminal)
        # Only the supervisor's own times share this clock, across both methods.
        for row in record['stages']:
            if row['status'] == 'skipped':
                continue
            require(ready and previous <= row['submitted_at'])
            previous = row.get('finished_at', row['submitted_at'])
            require(previous <= end)
        # A lost dispatch acknowledgement clears pending work. An unknown
        # result for a recorded call can still precede the other method.
        known_call = any(r['status'] == 'unknown' and r['call_id'] is not None for r in record['stages'])
        ready = (states == ['completed'] * len(job['stages']) or record['status'] == 'failed' or known_call)
        label = record['status']
        if label == 'completed' and not ready:
            label = 'between stages'
        lines.append(f"{job['algorithm']} ({label})")
        lines.extend(f"  {row['stage']} -> {row['status']}" for row in record['stages'])
    if terminal:
        outcomes = {j['status'] for j in jobs.values()}
        expected = next((s for s in ('unknown', 'cancelled', 'failed') if s in outcomes), 'completed')
        require(run == expected)
    return lines


def summary(plan, index):
    # Recompute internal consistency only. These are views of the SAME saved
    # snapshot. Unit 7 checks independent durable files after collection.
    embedded = {}
    for job in index['jobs'].values():
        for row in job['stages']:
            prefix = row['output'] + '/'
            embedded[prefix + 'receipt.json'] = row['result']
            embedded[prefix + 'completion.json'] = row['result']['completion']
            embedded[prefix + 'observability.json'] = {'wandb': row['wandb']}
    return evidence.validate_collection(plan, index, embedded.__getitem__)


def progress(session, report, code):
    require(session.is_dir() and not session.is_symlink() and report.parent.resolve() == session.resolve())
    plan, profile = read(session/'training-plan.json'), read(session/'profile.json')
    validate_session(plan, profile)
    sha = c.digest(plan)
    data = read(report)
    complete, index = data['evidence_complete'], data['index']
    require(data['plan_sha256'] == sha and type(complete) is bool and code == (0 if complete else 2))
    local = read(session/'training-submission.json')
    calls = submission_calls(plan, sha, data['operations'], local)
    base = {'plan_sha256', 'index', 'operations', 'evidence_complete'}
    if index is None:
        require(not complete and set(data) == base)
        return ['Submission confirmed. No supervisor index yet. Wait a minute and check again.']
    lines = check_index(plan, sha, local['call_id'], calls, index)
    run = index['status']
    if complete:
        require(run == 'completed')
        expected = summary(plan, index)
        require(set(data) == base | expected.keys()
                and c.digest(expected) == c.digest({k: data[k] for k in expected}))
        groups = expected['algorithms'][c.ALGORITHMS[0]]['informative_grpo_reward_groups']
        require(type(groups) is int and 0 <= groups <= 16)
        lines.extend(['Status evidence checks passed. Collect and verify in Unit 7.',
                      f'GRPO groups with different rewards: {groups}', expected['live_qualification']])
    else:
        require(set(data) == base | {'incomplete_reason'} and isinstance(data['incomplete_reason'], str)
                and data['incomplete_reason'].strip())
        pending = 'ValueError: Incomplete or mismatched supervisor index'
        require((data['incomplete_reason'] == pending) == (run != 'completed'))
        lines.append('Evidence incomplete.')
        if run == 'completed':
            lines.append('Workflow completed. Preserve the report and investigate the gaps in Units 7 and 8.')
        elif any(j['status'] in ('failed', 'cancelled', 'unknown') for j in index['jobs'].values()):
            lines.append('Preserve the files. Check activity in Unit 8. Do not relaunch.')
        else:
            lines.append('Check again manually while work progresses.')
    return [f'Supervisor {run}', *lines]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['progress'])
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--cli-exit', type=int, required=True)
    args = parser.parse_args()
    try:
        lines = progress(args.session, args.report, args.cli_exit)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError):
        sys.exit('Uncertain. Preserve the files and reconcile in Unit 8. Work may be running. Do not relaunch.')
    print(*lines, sep='\n')


if __name__ == '__main__':
    main()
