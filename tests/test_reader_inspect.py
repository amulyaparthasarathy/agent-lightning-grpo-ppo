"""Synthetic calculator snapshots only. No credentials, assets or provider."""
import copy
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from experiment import matched_supervisor as supervisor, reader_assets as assets, reader_contract as c
from experiment import reader_source
from scripts import reader_inspect, reader_training

ROOT = Path(__file__).resolve().parents[1]
UNIT = ROOT/'docs/workshop/07-launch-and-monitor.md'
BLOCK = UNIT.read_text().split('## Step 3: Check progress')[1].split('```bash\n')[1].split('```')[0]
CALL = 'fc-supervisor'


def calculator(source, project):
    profile = assets.read(ROOT/'examples/reader-profile.synthetic.json')
    profile['fixture'] = False  # Exercise training-plan validation with fictitious metadata.
    profile['wandb']['project'] = project
    files = {}
    for name, count in assets.DATA_FILES.items():
        split = Path(name).stem.replace('train_smoke', 'train_main')
        files[name] = dict(rows=count, sha256='2'*64, case_ids=[split+str(i) for i in range(count)])
    data = dict(schema_version=1, seed=329, files=files,
                sources={k: dict(sha256='0'*64) for k in ('train', 'eval')})
    model = dict(id=c.MODEL, revision=c.BASE_REVISION, parser='llama3_json',
                 files=assets.model_lock(), manifest_sha256='1'*64)
    manifest = dict(schema='reader-assets-v1', fixture=False, model=model, data=data,
                    historical_match=assets.historical_match(data))
    plan = c.make_plan(profile, source, manifest)
    c.validate_current(plan, profile, training=True)
    return plan


def receipt(plan):
    modal = plan['profile']['modal']
    owner = dict(workspace=modal['workspace'], environment=modal['environment'], volume_id='vo-test',
                 registry_id='di-test', volume_backend_version=2, verified_at=42,
                 method='Workspace.from_context().hydrate()')
    return dict(action='launch', status='submitted', call_id=CALL, ownership=owner, time=43,
                automatic_retry=False, plan_sha256=c.digest(plan), app_id='ap-test', image_id='im-test')


def snapshots(plan, mode='complete'):
    """Exercise the real supervisor with in-memory results and a fixed clock."""
    saved, files, workers = [], {}, {}
    sha = c.digest(plan)

    def persist(index):
        # matched_remote.supervise adds this before publishing each snapshot.
        index['owner'] = dict(call_id=CALL, plan_sha256=sha)
        saved.append(index)

    def dispatch(job, stage):
        if mode == 'lost':
            raise TimeoutError()
        call = 'fc-' + stage['wandb']['id']
        if call in workers:
            raise AssertionError('retry')
        workers[call] = job, stage
        return call

    def heartbeat(call):
        return dict(call_id=call, output=workers[call][1]['output'], time=50)

    def result(call):
        job, stage = workers[call]
        if mode == 'unknown':
            return None
        name, path = stage['name'], stage['output']
        qualified = not (mode == 'gate' and job == plan['jobs'][0])
        chain = dict(evidence_class='live-model', task_id='calculator-v1', terminal_reward=0,
                     environment_sha256=c.digest(plan['data_manifest']), synthetic_test_only=True)
        integration = dict(schema='reader-integration-v2', algorithm=job['algorithm'], stage=name,
                           qualified=qualified, episodes_with_valid_chain=int(qualified), trace_files=1,
                           coverage=[dict(chains=[chain] if qualified else [])])
        worker = dict(call_id=call, container_id='ta-'+stage['wandb']['id'])
        proof = dict(execution_schema=c.SCHEMA, plan_sha256=sha, stage=name, worker=worker,
                     configuration_sha256=plan['configuration_sha256'], source_sha256=c.digest(plan['source']),
                     assets_sha256=c.digest(plan['assets']), task_sha256=c.digest(plan['task_identity']),
                     wandb_id=stage['wandb']['id'], model_tool_integration=integration)
        if name != 'baseline':
            proof['checkpoint_sha256'] = 'd'*64
        if name == 'training':
            grpo = job['algorithm'] == c.ALGORITHMS[0]
            proof['learning_diagnostics'] = dict(
                collections=[dict(iteration=i, real_rollouts=32, generated_tokens=128, constant_groups=n)
                             for i, n in enumerate((8, 7) if grpo else (8, 8), 1)],
                informative_reward_groups=1 if grpo else 0,
                informative_group_relative_task_advantage='observed' if grpo else 'not applicable')
        if name == 'checkpoint-eval':
            proof['training_worker'] = files[job['output_root']+'/training/completion.json']['worker']
        row = dict(call_id=call, container_id=worker['container_id'], output=path, status='completed',
                   started_at=50, finished_at=50, completion=proof)
        files[path+'/receipt.json'] = row
        files[path+'/completion.json'] = proof
        files[path+'/observability.json'] = dict(wandb=stage['wandb'])
        return row

    def forbidden(*args):
        raise AssertionError('unexpected cancellation or sleep')

    supervisor.run(plan, dispatch, result, forbidden, heartbeat, lambda: mode == 'cancelled',
                   persist, clock=lambda: 50, sleep=forbidden)
    return saved, files


def status(plan, sent, index=None, files=None):
    registry = {'submission:launch:'+plan['root']: sent, 'index:'+supervisor.key(plan): index}

    def read(path):
        if files is None:
            raise FileNotFoundError('synthetic gap')
        return files[path]

    return reader_training.status(plan, registry, read)


# Record every command. The stub has no provider, submission or stop implementation.
SHELL = r'''
set -eu
reader_dir=$1
train_plan=$reader_dir/training-plan.json
reader_profile=$reader_dir/profile.json
reader() {
    printf '%s\n' "$*" >> "$reader_dir/commands"
    [[ $# == 3 && $1 == status && $2 == --plan && $3 == "$train_plan" ]] || return 99
    cat
    if [[ $missing == yes ]]; then mv -- "$status_file" "$reader_dir/displaced"; fi
    return "$exit_code"
}
'''


class ProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = c.source_identity(clean=True)
        cls.plan = calculator(source, 'demo-a')
        cls.other = calculator(source, 'demo-b')
        cls.sent = receipt(cls.plan)
        cls.saved, cls.files = snapshots(cls.plan)

    def run_block(self, data, expected=None, *, local='matched', code=2, fail=False, missing=False,
                  profile=None, plan=None, no_function=False):
        with tempfile.TemporaryDirectory(prefix='session with spaces ') as tmp:
            d = Path(tmp)
            assets.write_new(d/'profile.json', profile or self.plan['profile'])
            assets.write_new(d/'training-plan.json', plan or self.plan)
            if local is not None:
                assets.write_new(d/'training-submission.json', self.sent if local == 'matched' else local)
            assets.write_new(d/'status-original', {'keep': True})

            def stamp(p):
                return c.file_hash(p), p.stat().st_mtime_ns

            shell = SHELL
            if no_function:
                executable = d/'reader'
                executable.write_text('#!/bin/bash\necho path-reader >> "$HOME/commands"\ncat\nexit 2\n')
                executable.chmod(0o700)
                shell += 'unset -f reader\nexport PATH="$reader_dir:$PATH"\n'
                shell += 'mktemp() { echo mktemp >> "$reader_dir/commands"; command mktemp "$@"; }\n'
            if fail:
                shell += 'mktemp() { return 1; }\n'
            before = {p: stamp(p) for p in d.iterdir()}
            shell += BLOCK
            env = dict(PATH='/usr/bin:/bin', HOME=tmp, MODAL_CONFIG_PATH='/dev/null',
                       PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT/'tests/offline_guard'),
                       exit_code=str(code), missing='yes' if missing else 'no')
            text = data if isinstance(data, str) else json.dumps(data)
            result = subprocess.run(['bash', '--noprofile', '--norc', '-c', shell, 'test', tmp],
                                    input=text, capture_output=True, text=True, cwd=ROOT, env=env, timeout=15)
            self.assertEqual({p: stamp(p) for p in before}, before)
            added = set(d.iterdir()) - before.keys()
            if fail or no_function:
                self.assertFalse(added)
                self.assertEqual(result.stdout, '')
                self.assertIn('Unit 8', result.stderr)
                self.assertIn('No query', result.stderr)
                self.assertNotEqual(result.returncode, 0)
                return
            self.assertEqual((d/'commands').read_text(), f'status --plan {d}/training-plan.json\n')
            header = re.match(r'Report: (.+)\nCLI exit: (\d+)\n', result.stdout)
            self.assertIsNotNone(header, result.stderr)
            self.assertEqual(int(header[2]), code)
            path = Path(header[1])
            self.assertEqual(path.parent, d)
            self.assertRegex(path.name, r'^status-[A-Za-z0-9]{6}$')
            saved = d/'displaced' if missing else path
            self.assertEqual(added, {saved, d/'commands'})
            self.assertEqual(saved.read_text(), text)
            body = result.stdout[header.end():]
            if expected is None:
                self.assertEqual(result.returncode, 1, body)
                self.assertEqual(body, '')
                if text == '' and not missing:
                    self.assertIn('Status returned no report', result.stderr)
                    self.assertIn('do not relaunch', result.stderr)
                else:
                    self.assertEqual(result.stderr, 'Uncertain. Preserve the files and reconcile in Unit 8. '
                                     'Work may be running. Do not relaunch.\n')
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, '')
                for part in expected:
                    self.assertIn(part, body)
                if 'Supervisor' in body:
                    self.assertNotIn('Submission confirmed', body)
                if code == 2:
                    self.assertNotIn('checks passed', body)

    def test_same_keys_different_project(self):
        self.assertEqual(self.plan['root'], self.other['root'])
        self.assertEqual(supervisor.key(self.plan), supervisor.key(self.other))
        self.assertNotEqual(c.digest(self.plan), c.digest(self.other))
        self.run_block(status(self.plan, self.sent), ['Submission confirmed', 'Wait a minute'])
        self.run_block(status(self.plan, receipt(self.other)))
        self.run_block(status(self.plan, self.sent, snapshots(self.other)[0][0]))

    def test_launch_receipts(self):
        report = status(self.plan, self.sent)
        unknown = dict(self.sent, status='unknown', call_id=None)
        for local in (None, unknown, dict(self.sent, call_id='fc-other')):
            self.run_block(report, local=local)
        for remote in (None, unknown, dict(self.sent, call_id='fc-other')):
            self.run_block(status(self.plan, remote))
        self.run_block(status(self.plan, unknown, self.saved[3]), local=unknown)
        self.run_block(status(self.plan, self.sent, self.saved[3]), local=None)
        for change in (dict(call_id='fc-'), dict(action='prepare'), dict(plan_sha256='0'*64),
                       dict(ownership=dict(self.sent['ownership'], workspace='wrong')),
                       dict(ownership=dict(self.sent['ownership'], registry_id=''))):
            bad = dict(self.sent, **change)
            self.run_block(status(self.plan, bad), local=bad)
        self.run_block(report, profile=self.other['profile'])
        stale = dict(self.plan['source'], commit='a'*40)
        plan = c.make_plan(self.plan['profile'], stale, self.plan['assets'])
        self.run_block(status(plan, receipt(plan)), plan=plan, local=receipt(plan))

    def test_prior_calls_and_mismatches(self):
        report = status(self.plan, self.sent, self.saved[3])
        prep = c.make_plan(self.plan['profile'], self.plan['source'])
        for action, plan in [('prepare', prep), ('preflight', self.plan)]:
            sent = dict(receipt(plan), action=action, call_id='fc-'+action)
            result = self.plan['assets'] if action == 'prepare' else dict(status='passed', plan_sha256=c.digest(plan))
            done = dict(action=action, call_id=sent['call_id'], status='completed', result=result,
                        plan_sha256=c.digest(plan), output=plan['root']+'/'+action)
            report['operations'][action] = dict(submission=sent, result=done)
        self.run_block(report, ['baseline -> started'])
        worker = next(iter(report['index']['jobs'].values()))['stages'][0]['call_id']
        sent['call_id'] = done['call_id'] = worker
        self.run_block(report)

    def test_report_and_exit(self):
        report = status(self.plan, self.sent)
        self.run_block(report, fail=True)
        self.run_block(json.dumps(report)[:-1]+', "index": null}')
        self.run_block(dict(report, index={}))
        self.run_block(dict(report, evidence_complete=True), code=0)
        self.run_block(report, missing=True)
        self.run_block(report, code=0)
        self.run_block(report, code=1)
        for bad in ('', '{', '[]', '{"index":null,"index":{}}', dict(report, plan_sha256='0'*64),
                    dict(report, evidence_complete=0), dict(report, incomplete_reason='unexpected'),
                    {k: v for k, v in report.items() if k != 'index'}):
            self.run_block(bad)
        report['operations']['launch']['result'] = {}
        self.run_block(report)

    def test_progress_and_terminal(self):
        for index in self.saved[:8]:
            stage = next(iter(index['jobs'].values()))['stages'][-1]
            self.run_block(status(self.plan, self.sent, index),
                           ['Supervisor started', stage['stage']+' -> '+stage['status'], 'Evidence incomplete'])
        final = self.saved[-1]
        self.run_block(status(self.plan, self.sent, final), ['Workflow completed', 'Evidence incomplete'])
        report = status(self.plan, self.sent, final, self.files)
        self.run_block(report, ['Supervisor completed', 'checks passed', 'different rewards: 1',
                                'learning success not established'], code=0)
        self.run_block(report)
        self.run_block(report, local=None, code=0)
        report['algorithms'][c.ALGORITHMS[0]]['informative_grpo_reward_groups'] = 4
        self.run_block(report, code=0)

    def test_missing_reader_function(self):
        self.run_block(status(self.plan, self.sent), no_function=True)

    def test_dispatch_after_unknown(self):
        first, second = (job['job_id'] for job in self.plan['jobs'])
        lost, _ = snapshots(self.plan, 'lost')
        waiting = next(i for i in lost if i['jobs'][first]['status'] == 'unknown')
        self.run_block(status(self.plan, self.sent, waiting), ['baseline -> unknown', '(planned)'])
        gated, _ = snapshots(self.plan, 'gate')
        both = next(i for i in gated if i['jobs'][second]['status'] == 'started')
        self.assertEqual(both['jobs'][first]['status'], 'failed')
        both['jobs'][first] = waiting['jobs'][first]
        self.run_block(status(self.plan, self.sent, both))
        known, _ = snapshots(self.plan, 'unknown')
        active = next(i for i in known if i['jobs'][second]['status'] == 'started')
        self.run_block(status(self.plan, self.sent, active), ['baseline -> unknown', 'baseline -> started'])

    def test_supervisor_times(self):
        for problem in ('before start', 'within method', 'between methods', 'after finish'):
            with self.subTest(problem=problem):
                index = copy.deepcopy(self.saved[-1])
                a, b = (j['stages'] for j in index['jobs'].values())
                if problem == 'before start':
                    a[0]['submitted_at'] = 49
                else:
                    index['started_at'] = 47
                    if problem == 'within method':
                        a[1]['submitted_at'] = 49
                    elif problem == 'between methods':
                        b[0]['submitted_at'] = 49
                    else:
                        index['finished_at'] = 48
                self.run_block(status(self.plan, self.sent, index, self.files), code=0)
        # Worker clocks are separate. The heartbeat has the supervisor's five-second tolerance.
        active = copy.deepcopy(self.saved[3])
        next(iter(active['jobs'].values()))['stages'][0]['heartbeat']['time'] = 55
        self.run_block(status(self.plan, self.sent, active), ['baseline -> started'])

    def complete_report(self, *, checkpoint='d'*64, change=None):
        index, files = copy.deepcopy((self.saved[-1], self.files))
        rows = next(iter(index['jobs'].values()))['stages']
        for row in rows[1:]:
            proof = row['result']['completion']
            proof['checkpoint_sha256'] = checkpoint
            if row['stage'] == 'training' and change:
                change(proof['learning_diagnostics'])
            prefix = row['output']+'/'
            files[prefix+'receipt.json'] = copy.deepcopy(row['result'])
            files[prefix+'completion.json'] = copy.deepcopy(proof)
        report = status(self.plan, self.sent, index, files)
        self.assertIs(report['evidence_complete'], True)
        return report

    def test_checkpoint_identity(self):
        for value in (None, 'bad'):
            with self.subTest(checkpoint=value):
                self.run_block(self.complete_report(checkpoint=value), code=0)
        # A completed training stage also needs a digest before reload starts.
        index = copy.deepcopy(self.saved[10])
        row = next(iter(index['jobs'].values()))['stages'][1]
        row['result']['completion']['checkpoint_sha256'] = 'bad'
        self.run_block(status(self.plan, self.sent, index))

    def test_grpo_collections(self):
        def constant(diagnostics):
            diagnostics['collections'][1]['constant_groups'] = 8
            diagnostics.update(informative_reward_groups=0,
                               informative_group_relative_task_advantage='not observed')

        self.run_block(self.complete_report(), ['different rewards: 1'], code=0)
        self.run_block(self.complete_report(change=constant), ['different rewards: 0', 'gaps remain'], code=0)
        for problem, change in (
            ('wrong total', lambda d: d['collections'][1].update(constant_groups=8)),
            ('wrong label', lambda d: d.update(informative_group_relative_task_advantage='not observed')),
            ('missing row', lambda d: d['collections'].pop()),
            ('duplicate', lambda d: d['collections'][1].update(iteration=1)),
            ('noninteger', lambda d: d['collections'][1].update(constant_groups=7.0)),
            ('wrong rollouts', lambda d: d['collections'][1].update(real_rollouts=31)),
            ('invalid tokens', lambda d: d['collections'][0].update(generated_tokens=True)),
        ):
            with self.subTest(problem=problem):
                self.run_block(self.complete_report(change=change), code=0)

    def test_git_helper_restored(self):
        git = reader_source.git
        profile = self.plan['profile']
        reader_inspect.validate_session(self.plan, profile)
        self.assertIs(reader_source.git, git)
        stale = c.make_plan(profile, dict(self.plan['source'], commit='a'*40), self.plan['assets'])
        with self.assertRaisesRegex(ValueError, 'Stale source'):
            reader_inspect.validate_session(stale, profile)
        self.assertIs(reader_source.git, git)

    def test_failures(self):
        gated, _ = snapshots(self.plan, 'gate')
        both = next(i for i in gated if [j['status'] for j in i['jobs'].values()] == ['failed', 'started'])
        self.run_block(status(self.plan, self.sent, both), ['(failed)', 'baseline -> started', 'Unit 8'])
        self.run_block(status(self.plan, self.sent, gated[-1]), ['Supervisor failed', 'training -> skipped'])
        failed = copy.deepcopy(both)
        first = next(iter(failed['jobs'].values()))
        first.pop('dependency_gate')
        row = first['stages'][0]
        row.pop('heartbeat')
        row.pop('result')
        row.update(status='failed', error='startup_no_heartbeat', cancellation_requested=True)
        self.run_block(status(self.plan, self.sent, failed), ['baseline -> failed', 'baseline -> started'])
        row['call_id'] = None
        self.run_block(status(self.plan, self.sent, failed))
        for mode, outcome in (('lost', 'unknown'), ('unknown', 'unknown'), ('cancelled', 'cancelled')):
            index = snapshots(self.plan, mode)[0][-1]
            self.run_block(status(self.plan, self.sent, index), ['Supervisor '+outcome, 'Unit 8'])

    def test_conflicts_never_print_partial_progress(self):
        for field in ('owner', 'plan', 'key', 'jobs', 'path', 'order', 'worker', 'call', 'beat',
                      'missing', 'extra', 'status', 'concurrency', 'finished'):
            with self.subTest(field=field):
                index = copy.deepcopy(self.saved[3])
                first, second = index['jobs'].values()
                stage = first['stages'][0]
                if field == 'owner': index['owner']['plan_sha256'] = '0'*64
                if field == 'plan': index['plan'] = self.other
                if field == 'key': index['study_key'] += 'x'
                if field == 'jobs': index['jobs']['extra'] = second
                if field == 'path': stage['output'] += 'x'
                if field == 'order': stage['stage'] = 'training'
                if field == 'worker': stage['call_id'] = CALL
                if field == 'call': index['owner']['call_id'] = 'fc-wrong'
                if field == 'beat': stage['heartbeat']['call_id'] = 'fc-other'
                if field == 'missing': stage.pop('heartbeat')
                if field == 'extra': stage['result'] = {}
                if field == 'status': first['status'] = 'completed'
                if field == 'concurrency':
                    second.update(copy.deepcopy(list(self.saved[20]['jobs'].values())[1]))
                if field == 'finished': stage['finished_at'] = 50
                self.run_block(status(self.plan, self.sent, index))
        for n, bad_id in ((0, 'fc-tooearly'), (1, None), (3, 'bad-id')):
            index = copy.deepcopy(self.saved[n])
            next(iter(index['jobs'].values()))['stages'][0]['call_id'] = bad_id
            self.run_block(status(self.plan, self.sent, index))
        partial = status(self.plan, self.sent, self.saved[3])
        self.run_block(dict(partial, evidence_complete=True), code=0)
        self.run_block(dict(partial, algorithms={}))
        self.run_block(dict(partial, incomplete_reason='wrong'))
        final = copy.deepcopy(self.saved[-1])
        last = list(final['jobs'].values())[-1]['stages'][-1]
        last['result']['completion']['training_worker'] = dict(last['result']['completion']['training_worker'],
                                                                call_id='fc-other')
        self.run_block(status(self.plan, self.sent, final))
        final = copy.deepcopy(self.saved[-1])
        last = list(final['jobs'].values())[-1]['stages'][-1]
        last['result']['completion']['worker']['call_id'] = 'fc-other'
        self.run_block(status(self.plan, self.sent, final))
