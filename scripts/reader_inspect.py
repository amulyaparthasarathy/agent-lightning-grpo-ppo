"""Check a calculator run and analyze its training and evaluation records locally. Never contact the provider."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import matched_supervisor as supervisor, reader_contract as c
from experiment import reader_evidence as evidence, reader_source
from validation import compatibility


def require(ok):
    if not ok:
        raise ValueError('Inconsistent snapshot')


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def present(path):
    """Only actual absence is optional. Reject links, directories and unreadable paths."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    require(not path.is_symlink() and path.is_file())
    return True


def read(path, *, allow_empty=False):
    require(not path.is_symlink() and path.is_file())
    text = path.read_text(encoding='utf-8')
    if allow_empty and text == '':
        return None
    value = json.loads(text, object_pairs_hook=unique)
    require(isinstance(value, dict))
    c.digest(value)  # Reject non-finite numbers, even in unused fields.
    return value


def timestamp(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
    return value


@contextmanager
def read_only_git():
    # reader_source strips GIT_* overrides. Pass the flag directly so even
    # git status cannot refresh the index. Scope this to the local CLI check.
    git = reader_source.git

    def read_only(root, *args):
        return git(root, '--no-optional-locks', *args)

    try:
        reader_source.git = read_only
        yield
    finally:
        reader_source.git = git


def validate_session(plan, profile, training=True):
    require(profile['task'] == 'calculator-v1' and c.digest(profile) == plan['configuration_sha256'])
    with read_only_git():
        c.validate_current(plan, profile, training=training)


class CheckoutMismatch(ValueError):
    """A failed check with a safe, specific explanation for the reader."""


def validate_plans(profile, prep, train=None):
    """Share the local checks between Unit 7 and fresh-shell restoration."""
    require(prep['assets'] is None)
    if train is not None:
        require(train['root'] == prep['root'] and train['source'] == prep['source'])
    try:
        validate_session(prep, profile, training=False)
        if train is not None:
            validate_session(train, profile)
    except ValueError:
        # A refusal stays a refusal. Only name a revision if every saved plan
        # is structurally valid and agrees with this profile and source.
        source = prep['source']
        require(profile['task'] == 'calculator-v1' and not profile['fixture'] and not source['dirty'])
        for plan in ([prep] if train is None else [prep, train]):
            c.validate(plan)
            require(c.digest(profile) == plan['configuration_sha256'])
        require(train is None or train['training_admissible'])
        with read_only_git():
            current = c.source_identity()
        if current['repository'] != source['repository']:
            raise
        if current['dirty']:
            raise CheckoutMismatch(
                'Uncommitted changes. Preserve your work. See "Find the original checkout" in Unit 8.'
            ) from None
        if current['commit'] != source['commit']:
            raise CheckoutMismatch(
                f"Checkout changed. Saved commit: {source['commit']}\nCurrent commit: {current['commit']}\n"
                'Keep the session. See "Find the original checkout" in Unit 8. Do not regenerate plans or relaunch.'
            ) from None
        raise


def check_submission(local, action, sha, modal):
    require(local['action'] == action and local['plan_sha256'] == sha
            and local['status'] == 'submitted' and local['automatic_retry'] is False
            and 'error_type' not in local and re.fullmatch(r'fc-[A-Za-z0-9_-]+', local['call_id']))
    owner = local['ownership']
    require(owner['workspace'] == modal['workspace'] and owner['environment'] == modal['environment']
            and re.fullmatch(r'vo-[A-Za-z0-9_-]+', owner['volume_id'])
            and re.fullmatch(r'di-[A-Za-z0-9_-]+', owner['registry_id'])
            and type(owner['volume_backend_version']) is int and owner['volume_backend_version'] in (1, 2))
    require(owner['method'] == 'Workspace.from_context().hydrate()'
            and timestamp(owner['verified_at']) <= timestamp(local['time']))


def submission_calls(plan, sha, operations, local):
    c.exact(operations, 'prepare preflight launch', 'operations')
    for op in operations.values():
        c.exact(op, 'submission result', 'operation')
    launch = operations['launch']
    require(launch['result'] is None and c.digest(launch['submission']) == c.digest(local))
    check_submission(local, 'launch', sha, plan['profile']['modal'])
    owner = local['ownership']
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


def operations(data, plan, *, download=False):
    fields = 'plan_sha256 evidence_complete operations index'
    c.exact(data, fields + (' collected_bytes collection_errors' if download else ''), 'report')
    require(data['plan_sha256'] == c.digest(plan) and data['evidence_complete'] is False)
    ops = data['operations']
    c.exact(ops, 'prepare preflight launch', 'operations')
    for op in ops.values():
        c.exact(op, 'submission result', 'operation')
    require(data['index'] is None and empty(ops['launch']))
    return ops


def empty(op):
    return op['submission'] is None and op['result'] is None


def probe_rows(probe):
    """A deliberate tool error counts as a pass only for the negative control."""
    require(probe['schema'] == 'reader-calculator-preflight-v1' and probe['schema_valid'] is True
            and probe['transport'] == 'stdio')
    expected = [('(2 + 3) * 4', '20', False),
                ('unknown_reader_symbol + 1', 'Error executing tool calculate: Unknown identifier: unknown_reader_symbol', True)]
    for row, (expression, text, error) in zip(probe['checks'], expected, strict=True):
        reply = row['observed']
        require(row['tool'] == reply['name'] == 'calculate' and row['valid'] is True
                and row['request'] == {'expression': expression} and reply['is_error'] is error
                and reply['result'] == [{'type': 'TextResultContent', 'content': text}])
    return probe['checks']


def dependencies(result):
    """Check the saved verdict against the pinned identity and both allowed outcomes."""
    dep = result['dependencies']
    pins = compatibility.EXPECTED_VERSIONS
    require(result['packages'] == pins and dep['identity_matches'] is True and dep['report_parsed'] is True)
    require(dep['environment_identity'] == dict(
        machine=compatibility.EXPECTED_MACHINE, python_minor=compatibility.EXPECTED_PYTHON,
        upstream_commit=compatibility.UPSTREAM_COMMIT, versions_checked=pins, version_drift={}))
    clean = dep['dependency_closure_consistent']
    require(type(clean) is bool and dep['reviewed_exception_qualified'] is (not clean))
    qualification = 'dependency_clean' if clean else 'diagnostic_with_reviewed_dependency_exceptions'
    expected = [] if clean else sorted(compatibility.REVIEWED_CONFLICTS)
    require(dep['qualification'] == qualification and dep['uv_pip_check_returncode'] == int(not clean)
            and dep['unreviewed_or_changed_conflicts'] == dep['missing_reviewed_conflicts'] == []
            and dep['reviewed_dependency_conflicts'] == len(expected))
    require(dep['observed_conflicts'] == [
        dict(package=name, requirement=req, installed=version, package_version=pins[name])
        for name, req, version in expected])


def checked_preflight_result(result, plan):
    """Apply the same calculator and dependency checks to readiness and pre-launch progress."""
    require(result['status'] == 'passed' and result['plan_sha256'] == c.digest(plan))
    dependencies(result)
    return probe_rows(result['task_probe'])


class ReportConflict(ValueError):
    """Prior evidence that a new status query cannot supersede."""


def compare_report(path, data, prep, train, passed):
    """Older reports can lack a result. Every recorded field must agree with the verified calls."""
    if data.get('index') is not None or not empty(data['operations']['launch']):
        raise ReportConflict(f'{path.name} shows possible training. Do not relaunch.')
    # Unit 8 can query either plan. Only a preflight can still be pending on a Unit 6 query.
    use_prep = path.name.startswith('prepare-status-') or (
        path.name.startswith('diagnosis-') and data['plan_sha256'] == c.digest(prep))
    earlier = operations(data, prep if use_prep else train)
    if path.name.startswith('status-'):
        require(all(value is not None for value in earlier['prepare'].values()))
    for action in ('prepare', 'preflight'):
        op = earlier[action]
        require(op['result'] is None or op['submission'] is not None)
        for key, value in op.items():
            if value is not None:
                require(c.digest(value) == c.digest(passed[action][key]))


def check_prior_reports(session, prep, train, passed=None):
    """Fingerprint only gaps before a query. Compare all records again before a first launch."""
    gaps = {}
    for path in sorted(session.iterdir()):
        if not re.fullmatch(r'(?:status|prepare-status|preflight-status|diagnosis)-[A-Za-z0-9]{6}', path.name):
            continue
        if not path.is_symlink() and path.is_dir():  # Unit 4 allows similarly named downloads.
            continue
        try:
            data = read(path, allow_empty=True)
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            if passed is None:
                continue  # Allow a read-only query. Any launch check still rejects this file.
            raise ReportConflict(f'{path.name} cannot be read as a status report.') from None
        if data is None:
            gaps[path.name] = None
            continue
        try:
            if passed is not None:
                compare_report(path, data, prep, train, passed)
            if path.name.startswith('status-') and data['operations']['preflight']['result'] is None:
                gaps[path.name] = c.digest(data)
        except ReportConflict:
            raise
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            if passed is not None:
                raise ReportConflict(f'{path.name} conflicts with the saved plans or receipts.') from None
    return gaps


def before_launch_progress(session, prep, plan, data):
    """A quiet snapshot can describe CPU evidence, never the availability of a reservation."""
    require(not present(session/'launch-attempt.json') and session.resolve() == session.absolute())
    ops = operations(data, plan)
    local = submissions(session, prep, plan, include_launch=False)
    gaps = check_prior_reports(session, prep, plan, ops)
    for action, expected in (('prepare', prep), ('preflight', plan)):
        op = ops[action]
        require(all(local[action][key].strip() for key in ('app_id', 'image_id')))
        require(c.digest(op['submission']) == c.digest(local[action]))
        done = op['result']
        if action == 'preflight' and done is None:
            sys.exit('No CPU preflight result yet. Keep this report. Before a first launch, check the '
                     'original call with preflight_status after in Unit 5. If uncertain, use Unit 8. Do not relaunch.')
        require(done['status'] == 'completed' and done['action'] == action
                and done['call_id'] == local[action]['call_id'] and done['plan_sha256'] == c.digest(expected))
        check_cpu_receipt(expected, action, done)
        if action == 'prepare':
            require(c.digest(done['result']) == c.digest(plan['assets']))
    checked_preflight_result(ops['preflight']['result']['result'], plan)
    lines = ['No training submission appears in these records.',
             'No local launch-attempt.json was found.',
             'Status cannot rule out a reservation.']
    if gaps:
        lines.append('Before a first launch, check readiness. Unit 8 explains how to recheck a failed query.')
    else:
        lines.append('For a known first launch, return to Unit 6 Step 1.')
    return [*lines, 'If a reservation was possible, do not relaunch. Investigate in Unit 8.']


def progress(session, report, code):
    require(session.is_dir() and not session.is_symlink() and report.parent.resolve() == session.resolve())
    plan, profile = read(session/'training-plan.json'), read(session/'profile.json')
    receipt = session/'training-submission.json'
    has_receipt = present(receipt)
    if has_receipt:
        validate_session(plan, profile)
    else:
        prep = read(session/'preparation-plan.json')
        validate_plans(profile, prep, plan)
    sha = c.digest(plan)
    data = read(report, allow_empty=True)
    if data is None:
        sys.exit('Status returned no report. Keep the empty file. Repeat only the read-only query. '
                 'If launch is uncertain, do not relaunch. See Unit 8.')
    complete, index = data['evidence_complete'], data['index']
    require(data['plan_sha256'] == sha and type(complete) is bool and code == (0 if complete else 2))
    if not has_receipt:
        return before_launch_progress(session, prep, plan, data)
    local = read(receipt)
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


def session_files(session, folder):
    require(session.is_dir() and session.resolve() == session.absolute())
    require(folder.parent.absolute() == session.absolute() and not folder.is_symlink()
            and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', folder.name))
    return read(session/'profile.json'), read(session/'preparation-plan.json'), read(session/'training-plan.json')


def submissions(session, prep, plan, *, include_launch=True):
    profile = plan['profile']
    local = {}
    actions = [('prepare', 'preparation'), ('preflight', 'preflight')]
    if include_launch:
        actions.append(('launch', 'training'))
    for action, stem in actions:
        sent = read(session/(stem+'-submission.json'))
        check_submission(sent, action, c.digest(prep if action == 'prepare' else plan), profile['modal'])
        require(all(isinstance(sent[key], str) and sent[key] for key in ('app_id', 'image_id')))
        local[action] = sent
    for key in ('volume_id', 'registry_id', 'volume_backend_version'):
        require(len({row['ownership'][key] for row in local.values()}) == 1)
    require(len({row['call_id'] for row in local.values()}) == len(actions))
    return local


def check_cpu_receipt(plan, action, done):
    """Check the CPU result shared by collection and recovery, before any file comparison."""
    bound = {'prepare': 'preparation_seconds', 'preflight': 'preflight_seconds'}[action]
    c.exact(done, 'action status plan_sha256 call_id output deadline result', 'CPU receipt')
    require(done['output'] == plan['root']+'/'+action)
    deadline = done['deadline']
    limit = plan['profile']['bounds'][bound]
    entered = timestamp(deadline['entered_at'])
    require(deadline['limit_seconds'] == limit and entered < timestamp(deadline['epoch']) <= entered + limit)
    if action == 'preflight':
        result = done['result']
        require(c.digest(result['task']) == c.digest(plan['task_identity'])
                and result['task_probe']['status'] == 'passed'
                and result['dependencies']['accepted'] is True
                and all(result[k] is True for k in ('model_access', 'tokenizer_verified', 'wandb_project_readable'))
                and all(result[k] == 'unqualified' for k in ('model_inference', 'training', 'reload')))


def check_cpu(plan, prep, operations, local, downloaded):
    for action, p, filename in (
        ('prepare', prep, 'assets.json'),
        ('preflight', plan, 'preflight.json'),
    ):
        op = operations[action]
        require(c.digest(op['submission']) == c.digest(local[action]))
        done = op['result']
        check_cpu_receipt(p, action, done)
        for name, expected in [('plan.json', p), ('receipt.json', done), (filename, done['result'])]:
            actual = downloaded(Path(action)/name)
            if actual is not None:
                require(c.digest(actual) == c.digest(expected))


COLLECTION_FIELDS = {'plan_sha256', 'operations', 'index', 'collected_bytes', 'collection_errors'}


def check_report(data, plan, local):
    sha, index = c.digest(plan), data['index']
    ok, errors = data['evidence_complete'], data['collection_errors']
    size = data['collected_bytes']
    require(data['plan_sha256'] == sha and type(ok) is bool and isinstance(errors, list))
    require(type(size) is int and size >= 0)
    if not errors:
        require(size <= plan['profile']['bounds']['collection_gib'] * 1024**3)
    for error in errors:
        c.exact(error, 'path error_type', 'transfer error')
        path = Path(error['path'])
        require(path.is_relative_to(plan['root']) and '..' not in path.parts
                and path.suffix in ('.json', '.jsonl', '.log', '.txt')
                and isinstance(error['error_type'], str) and error['error_type'].strip())
    calls = submission_calls(plan, sha, data['operations'], local['launch'])
    base = COLLECTION_FIELDS | {'evidence_complete'}
    if index is None:
        require(not ok and set(data) == base)
        return
    check_index(plan, sha, local['launch']['call_id'], calls, index)
    if 'incomplete_reason' in data:
        reason = data['incomplete_reason']
        require(not ok and set(data) == base | {'incomplete_reason'} and isinstance(reason, str) and reason.strip())
        require((reason == 'ValueError: Incomplete or mismatched supervisor index') == (index['status'] != 'completed'))
        return
    # collect can retain the entire successful status summary but lower
    # evidence_complete because a subsequent file transfer failed.
    require(index['status'] == 'completed' and ok == (not errors))
    if errors:
        expected = dict(summary(plan, index), evidence_complete=False)
        compare_summary(data, expected)
    else:
        require(size > 0)


def compare_summary(data, expected):
    require(set(data) == COLLECTION_FIELDS | expected.keys()
            and c.digest(expected) == c.digest({key: data[key] for key in expected}))


def check_transfer(folder, data, fresh):
    # The child name is relative to the validated session, even after restore.
    log = folder.with_name('.collect-' + folder.name)
    try:
        log.lstat()  # Only true absence allows an older, disk-only collection.
    except FileNotFoundError:
        if not fresh:
            print('Disk records only. No transfer records to check the original CLI outcome.')
            return
        sys.exit('Local check failed. Missing transfer records. Reconcile in Unit 8.')
    reason = 'Missing or invalid transfer records.'
    try:
        require(not log.is_symlink() and log.is_dir())
        for name, value in [('destination', folder.name), ('exit', '0' if data['evidence_complete'] else '2')]:
            path = log/name
            require(not path.is_symlink() and path.is_file())
            if path.read_bytes() != (value+'\n').encode():
                reason = f'Saved {name} disagrees with the collection.'
                raise ValueError
        if c.digest(read(log/'stdout.json')) != c.digest(data):
            reason = 'Saved stdout disagrees with collection.json.'
            raise ValueError
    except (OSError, ValueError, TypeError, RuntimeError, OverflowError):
        sys.exit(f'Local check failed. {reason} Keep both folders and reconcile in Unit 8.')


def check_partial(plan, local, index, disk_index, downloaded):
    # A snapshot can predate the download. Compare known identities and
    # completed results without requiring stages that may never have run.
    if disk_index is not None and c.digest(disk_index) == c.digest(index):
        disk_index = None  # The report already validated this snapshot.
    if disk_index is not None:
        calls = {sent['call_id'] for sent in local.values()}
        check_index(plan, c.digest(plan), local['launch']['call_id'], calls, disk_index)
        if index is not None and index['status'] in supervisor.TERMINAL:
            require(disk_index['status'] not in supervisor.TERMINAL)
    known_calls = {}
    for snapshot in (index, disk_index):
        if snapshot is None:
            continue
        for job in snapshot['jobs'].values():
            for row in job['stages']:
                prefix = Path(row['output']).relative_to(plan['root'])
                sent = row['call_id']
                if sent:
                    require(known_calls.setdefault(prefix, sent) == sent)
                receipt = downloaded(prefix/'receipt.json')
                proof = downloaded(prefix/'completion.json')
                obs = downloaded(prefix/'observability.json')
                if receipt is not None:
                    require(receipt['output'] == row['output'] and (not sent or receipt['call_id'] == sent))
                    if 'result' in row:
                        require(c.digest(receipt) == c.digest(row['result']))
                if proof is not None:
                    require(proof['plan_sha256'] == c.digest(plan) and proof['stage'] == row['stage']
                            and (not sent or proof['worker']['call_id'] == sent))
                    if 'result' in row:
                        require(c.digest(proof) == c.digest(row['result']['completion']))
                if obs is not None:
                    require(c.digest(obs['wandb']) == c.digest(row['wandb']))


def check_tree(folder):
    # Include paths the later audit and trace exercises may follow. Do not
    # open their contents or silently skip unreadable directories.
    def fail(error):
        raise error

    for parent, dirs, files in folder.walk(on_error=fail):
        for name in dirs + files:
            path = parent/name
            require(not path.is_symlink() and (path.is_dir() or path.is_file()))


def check_download(folder, plan, prep, local, *, fresh):
    """Check the same transfer, CPU and stage records after either source check."""
    require(folder.is_dir())
    check_tree(folder)
    data = read(folder/'collection.json')
    check_transfer(folder, data, fresh)
    check_report(data, plan, local)
    ok = data['evidence_complete']
    errors = {Path(e['path']).relative_to(plan['root']) for e in data['collection_errors']}
    required = set()

    def downloaded(relative):
        path = folder/relative
        if not ok and not path.exists():
            return None
        try:
            record = read(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not ok and relative in errors:
                return None  # A failed stream can leave a truncated file.
            raise
        required.add(path)
        return record

    check_cpu(plan, prep, data['operations'], local, downloaded)
    disk_plan = downloaded(Path('supervisor/plan.json'))
    if disk_plan is not None:
        require(c.digest(disk_plan) == c.digest(plan))
    index = downloaded(Path('supervisor/index.json'))
    if not ok:
        check_partial(plan, local, data['index'], index, downloaded)
        print('Local check incomplete. Keep the files and investigate in Unit 8.')
        return 2
    require(c.digest(index) == c.digest(data['index']))

    def durable(name):
        return downloaded(Path(name).relative_to(plan['root']))

    checked = evidence.validate_collection(plan, index, durable)
    compare_summary(data, checked)
    # Count each required download once. Local reports and logs are excluded.
    require(data['collected_bytes'] >= sum(path.stat().st_size for path in required))
    return 0


def collection(args):
    folder, session = Path(args.folder), args.session
    require(args.plan == session/'training-plan.json' and args.profile == session/'profile.json')
    profile, prep, plan = session_files(session, folder)
    validate_plans(profile, prep, plan)
    local = submissions(session, prep, plan)
    if args.command == 'collection' and args.before:
        require(not folder.exists() and os.environ.get('MODAL_PROFILE') == profile['modal']['profile'])
        return 0
    result = check_download(folder, plan, prep, local, fresh=args.command == 'collection' and args.fresh)
    if result:
        return result
    if args.command == 'collection':
        print('Local check passed. Both plans and all six stages match.')
        return 0

    from scripts import reader_analysis
    analyze = reader_analysis.updates if args.command == 'updates' else reader_analysis.cases
    try:
        lines = analyze(plan, folder)
    except reader_analysis.AnalysisError as exc:
        sys.exit(f'Analysis stopped at {exc} Keep the files and investigate in Unit 8.')
    print(*lines, sep='\n')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    status = commands.add_parser('progress')
    status.add_argument('--session', type=Path, required=True)
    status.add_argument('--report', type=Path, required=True)
    status.add_argument('--cli-exit', type=int, required=True)
    collect = commands.add_parser('collection')
    updates = commands.add_parser('updates', help='check training signals and independent reload')
    cases = commands.add_parser('cases', help='trace one tool result and pair evaluation cases')
    for command in (collect, updates, cases):
        command.add_argument('--folder', required=True)
        for name in ('session', 'plan', 'profile'):
            command.add_argument('--'+name, type=Path, required=True)
    mode = collect.add_mutually_exclusive_group()
    mode.add_argument('--before', action='store_true', help='check an unused destination before transfer')
    mode.add_argument('--fresh', action='store_true', help='require transfer records on the initial check')
    args = parser.parse_args()
    try:
        if args.command != 'progress':
            return collection(args)
        lines = progress(args.session, args.report, args.cli_exit)
    except CheckoutMismatch as exc:
        sys.exit(f'Local check failed. {exc}')
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError):
        if args.command != 'progress':
            sys.exit('Local check failed. Keep the files and investigate in Unit 8.')
        sys.exit('Uncertain. Preserve the files and reconcile in Unit 8. Work may be running. Do not relaunch.')
    print(*lines, sep='\n')


if __name__ == '__main__':
    sys.exit(main())
