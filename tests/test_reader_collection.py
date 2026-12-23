"""Offline calculator collection. Synthetic records only, no provider client."""
import json
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment import matched_supervisor as supervisor, reader_assets as assets, reader_contract as c
from scripts import reader_inspect, reader_training
from test_reader_inspect import calculator, receipt, snapshots

ROOT = Path(__file__).resolve().parents[1]
UNIT = 'docs/workshop/08-collect-and-verify.md'


def blocks(page):
    return re.findall(r'^```bash\n(.*?)^```', page, re.M | re.S)


def put(path, data):
    path.write_text(json.dumps(data) + '\n')


def stamp(folder):
    return {p: (c.file_hash(p), p.stat().st_mtime_ns) for p in folder.rglob('*')
            if p.is_file() and not p.is_symlink()}


class Volume:
    def __init__(self, files, broken):
        self.files = {name: json.dumps(row).encode() for name, row in files.items()}
        self.broken = broken

    def iterdir(self, root, recursive):
        assert recursive
        for name, data in self.files.items():
            yield SimpleNamespace(path=name, size=len(data))

    def read_file(self, name):
        if name == self.broken:
            raise OSError('private transfer detail')
        yield self.files[name]


def fixture(folder, plan, mode='complete'):
    prep = c.make_plan(plan['profile'], plan['source'])
    c.validate_current(prep, plan['profile'])
    return download_fixture(folder, plan, prep, mode)


def download_fixture(folder, plan, prep, mode='complete'):
    """Mirror reader_app.cpu_action, then exercise the real status and collect."""
    profile, root = plan['profile'], plan['root']
    put(folder/'profile.json', profile)
    put(folder/'preparation-plan.json', prep)
    put(folder/'training-plan.json', plan)
    saved, files = snapshots(plan, mode)
    index = None if mode == 'null' else saved[-1]
    registry = {'index:'+supervisor.key(plan): index}
    if index is None:
        files.clear()
    else:
        files[root+'/supervisor/plan.json'] = plan
        files[root+'/supervisor/index.json'] = index
    check = dict(status='passed', plan_sha256=c.digest(plan), task=plan['task_identity'],
                 model_access=True, tokenizer_verified=True, wandb_project_readable=True,
                 backend={'synthetic': True}, dependencies={'accepted': True}, packages={},
                 task_probe=dict(schema='reader-calculator-preflight-v1', status='passed'),
                 model_inference='unqualified', training='unqualified', reload='unqualified')
    for action, stem, p, filename, result in (
        ('prepare', 'preparation', prep, 'assets.json', plan['assets']),
        ('preflight', 'preflight', plan, 'preflight.json', check),
        ('launch', 'training', plan, None, None),
    ):
        sent = receipt(p)
        key = action+':'+root
        if result:
            sent.update(action=action, call_id='fc-'+action, app_id='ap-'+action)
            limit = profile['bounds'][stem+'_seconds']
            deadline = dict(entered_at=45, epoch=c.dispatch_deadline(limit, 43), limit_seconds=limit)
            out = root+'/'+action
            done = dict(action=action, call_id=sent['call_id'], status='completed', result=result,
                        plan_sha256=c.digest(p), output=out, deadline=deadline)
            registry['result:'+key] = done
            files[out+'/plan.json'] = p
            files[out+'/receipt.json'] = done
            files[out+'/'+filename] = result
        registry['submission:'+key] = sent
        put(folder/(stem+'-submission.json'), sent)
    report = reader_training.status(plan, registry, files.__getitem__ if mode != 'gap' else missing)
    broken = root+'/prepare/assets.json' if mode == 'transfer' else None
    reader_training.collect(plan, Volume(files, broken), folder.parent/'copy', report)
    put(folder.parent/'stdout', report)
    return report


def missing(path):
    raise FileNotFoundError('private remote detail')


def plans():
    source = c.source_identity(clean=True)
    plan = calculator(source, 'demo-a')
    profile = dict(plan['profile'], modal=dict(plan['profile']['modal'], profile='synthetic-local'))
    return tuple(c.make_plan(dict(profile, wandb=dict(profile['wandb'], project=name)), source, plan['assets'])
                 for name in ('demo-a', 'demo-b'))


# Record all operations. Only replay one previously synthesized collect response.
SHELL = r'''
reader_dir=$1
train_plan=$1/training-plan.json
reader_profile=$1/profile.json
export MODAL_PROFILE=synthetic-local
reader() {
    printf '%s\n' "$1" >> "$HOME/commands"
    case $1 in
        collect)
            [[ $# == 5 && $2 == --plan && $3 == "$train_plan" && $4 == --out && ! -e $5 ]] || return 99
            cp -R -- "$HOME/copy" "$5" || return 98
            cat "$HOME/stdout"
            echo 'private provider detail' >&2
            return "$code" ;;
        *) return 97 ;;
    esac
}
'''


def bash(folder, body, stdin='', code=0, *, timeout=20):
    env = dict(PATH='/usr/bin:/bin', HOME=str(folder.parent), MODAL_CONFIG_PATH='/dev/null',
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT/'tests/offline_guard'), code=str(code))
    return subprocess.run(['bash', '--noprofile', '--norc', '-c', body, 'test', str(folder)],
                          text=True, input=stdin, capture_output=True, cwd=ROOT, env=env, timeout=timeout)


PUBLIC, PRACTICE, CHANGE_ANSWER, FRESH, REOPEN, ARCHIVE, UPDATES, CASES = blocks((ROOT/UNIT).read_text())
RESTORE = blocks((ROOT/'docs/workshop/09-recover-and-retain.md').read_text())[:2]
FAILED = 'Local check failed.'
PASSED = 'Local check passed.'
PARTIAL = 'Local check incomplete.'


class CollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.other = plans()

    def session(self, mode='complete', *, relative=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        if relative:
            self.home /= '.local'
            self.home.mkdir()
        self.d = self.home/('reader-Ab12Cd' if relative else 'session with spaces')
        self.d.mkdir()
        self.copy = self.home/'copy'
        self.dest = self.d/'results-2'
        self.report = fixture(self.d, self.plan, mode)
        self.code = 0 if self.report['evidence_complete'] else 2
        self.log = self.home/'commands'
        self.log.touch()
        put(self.d/'old-report', {'keep': True})

    def pair(self):
        put(self.home/'stdout', self.report)
        put(self.copy/'collection.json', self.report)

    def exercise(self, block, stdin, expected, *, transfers=0, message=None, setup=SHELL, changed=(), selection=None):
        before = stamp(self.home)
        for path in (self.log, *changed):
            del before[path]
        shell = setup + '\nevidence_dir=stale\n' + block + r'''
rc=$?
printf 'selection=%s\n' "${evidence_dir-unset}"
exit "$rc"
'''
        result = bash(self.d, shell, stdin, self.code)
        text = result.stdout + result.stderr
        self.assertEqual(result.returncode, expected, text)
        expected_path = 'unset' if expected else (selection or str(self.dest))
        self.assertTrue(result.stdout.endswith(f'selection={expected_path}\n'), text)
        self.assertNotIn('private ', text)
        self.assertNotIn('Traceback', text)
        if message:
            self.assertIn(message, text)
        self.assertEqual(self.log.read_text().splitlines(), ['collect'] * transfers)
        self.log.write_text('')
        after = stamp(self.home)
        self.assertEqual({p: after[p] for p in before}, before)
        if not transfers:
            self.assertEqual(after.keys(), before.keys() | {self.log, *changed})
        else:
            self.assertIn(f'Collector exit: {self.code}', text)
            log = self.d/('.collect-'+self.dest.name)
            self.assertEqual(log.stat().st_mode & 0o777, 0o700)
            self.assertEqual((log/'stdout.json').read_bytes(), (self.home/'stdout').read_bytes())
            self.assertEqual((log/'exit').read_text(), f'{self.code}\n')
            self.assertEqual((log/'destination').read_text(), f'{self.dest.name}\n')
            self.assertEqual(set(after)-before.keys(), {self.log, log/'exit', log/'destination', log/'stdout.json'}
                             | {self.dest/p.relative_to(self.copy) for p in before if p.is_relative_to(self.copy)})
        return text

    def both(self, expected):
        message = [PASSED, FAILED, PARTIAL][expected]
        self.exercise(FRESH, 'results-2\n', expected, transfers=1, message=message)
        self.exercise(REOPEN, f'{self.dest}\n', expected, message=message, setup=SHELL+'unset -f reader\n')

    def test_control_and_linked_restore(self):
        self.session()
        self.both(0)
        (self.d/'newer').mkdir()
        self.assertFalse((self.d/'practice-profile.json').exists())
        self.exercise(REOPEN, f'{self.d}\n{self.dest}\n', 0, message=PASSED,
                      setup=RESTORE[0]+RESTORE[1].strip()+' || exit 90\nunset -f reader\n')

    def test_incomplete_shapes(self):
        for mode in ('null', 'transfer', 'gap', 'cancelled', 'gate', 'lost'):
            with self.subTest(mode=mode):
                self.session(mode)
                if mode == 'transfer':
                    self.assertTrue(self.report['collection_errors'])
                    self.assertEqual(self.report['operational_completion'], 'completed')
                    self.assertNotIn('incomplete_reason', self.report)
                self.both(2)

    def test_missing_and_conflicting_downloads(self):
        stage = self.plan['jobs'][0]['algorithm']+'/baseline/'
        for path, change in [
            ('supervisor/index.json', {'status': 'failed'}),
            ('supervisor/plan.json', self.other),
            (stage+'receipt.json', {'call_id': 'fc-other'}),
            (stage+'completion.json', None),
            (stage+'observability.json', {'wandb': {}}),
            ('preflight/receipt.json', None),
            ('preflight/receipt.json', {'call_id': 'fc-other'}),
            ('preflight/plan.json', self.other),
            ('preflight/preflight.json', {'status': 'failed'}),
            ('prepare/plan.json', self.plan),
            ('prepare/receipt.json', {'status': 'failed'}),
            ('prepare/assets.json', {'schema': 'changed'}),
        ]:
            with self.subTest(path=path, change=bool(change)):
                self.session()
                f = self.copy/path
                if change:
                    put(f, dict(assets.read(f), **change))
                else:
                    f.unlink()
                self.both(1)

    def test_untrusted_reports(self):
        for problem in ('owner', 'other plan', 'duplicate call', 'launch', 'missing operation',
                        'volume', 'output', 'result', 'bytes', 'no summary', 'errors', 'no errors',
                        'null complete', 'wrong summary', 'null reason'):
            with self.subTest(problem=problem):
                self.session('transfer' if problem == 'no errors' else 'complete')
                r = self.report
                op = r['operations']['preflight']
                if problem == 'owner':
                    r['index']['owner']['call_id'] = 'fc-other'
                elif problem == 'other plan':
                    r['index']['plan'] = self.other
                elif problem == 'duplicate call':
                    worker = next(iter(r['index']['jobs'].values()))['stages'][0]['call_id']
                    op['submission']['call_id'] = op['result']['call_id'] = worker
                    put(self.d/'preflight-submission.json', op['submission'])
                    put(self.copy/'preflight/receipt.json', op['result'])
                elif problem == 'launch':
                    r['operations']['launch']['submission']['call_id'] = 'fc-other'
                elif problem == 'missing operation':
                    op.update(submission=None, result=None)
                elif problem == 'volume':
                    op['submission']['ownership']['volume_id'] = 'vo-other'
                    put(self.d/'preflight-submission.json', op['submission'])
                elif problem == 'output':
                    op['result']['output'] += '-other'
                elif problem == 'result':
                    op['result']['result']['plan_sha256'] = c.digest(self.other)
                elif problem == 'bytes':
                    r['collected_bytes'] = True
                elif problem == 'no summary':
                    del r['algorithms']
                elif problem == 'errors':
                    r['collection_errors'] = [{'path': '../bad', 'error_type': 'private detail'}]
                elif problem == 'no errors':
                    r['collection_errors'] = []
                elif problem == 'null complete':
                    r['index'] = None
                elif problem == 'wrong summary':
                    r['live_qualification'] = 'private text'
                else:
                    r['incomplete_reason'] = None
                self.pair()
                if problem == 'volume':
                    # The local receipts already disagree before any transfer.
                    self.exercise(FRESH, 'results-2\n', 1, message='No transfer')
                    self.copy.rename(self.dest)
                    self.exercise(REOPEN, f'{self.dest}\n', 1, message=FAILED)
                else:
                    self.both(1)

    def test_pair_and_exit(self):
        for problem in ('mismatch', 'empty', 'duplicate', 'bad exit', 'no collection'):
            with self.subTest(problem=problem):
                self.session()
                stdout = self.home/'stdout'
                if problem == 'mismatch':
                    put(stdout, dict(self.report, collected_bytes=1))
                elif problem == 'empty':
                    self.code = 2
                    stdout.write_text('')
                elif problem == 'duplicate':
                    stdout.write_text('{"index":null,'+stdout.read_text()[1:])
                elif problem == 'bad exit':
                    self.code = 2
                else:
                    (self.copy/'collection.json').unlink()
                self.exercise(FRESH, 'results-2\n', 1, transfers=1, message=FAILED)

    def test_transfer_record_lost_or_changed(self):
        for change in ('echo wrong > "$log/destination"', 'rm "$log/stdout.json"'):
            self.session()
            setup = SHELL.replace('return "$code"', change+'\n            return "$code"')
            result = bash(self.d, setup+FRESH+'rc=$?; test -z "${evidence_dir+x}" || exit 91; exit "$rc"', 'results-2\n')
            self.assertEqual(result.returncode, 1)
            self.assertIn(FAILED, result.stderr)
            self.assertEqual(self.log.read_text().splitlines(), ['collect'])

    def test_guard(self):
        self.session()
        (self.d/'used').mkdir()
        (self.d/'link').symlink_to(self.home/'absent')
        for name in ('', '.', '..', '../escape', 'child/name', 'a/', '/tmp', 'bad name', 'used', 'link', 'old-report'):
            with self.subTest(name=name):
                self.exercise(FRESH, name+'\n', 1, message='No transfer')
        self.exercise(FRESH, '', 1, message='No transfer')
        self.exercise(FRESH, 'partial-input', 1, message='No transfer')
        for problem in ('unset -f reader', 'mkdir() { return 1; }', 'unset reader_dir',
                        'train_plan=other', 'reader_profile=other', 'MODAL_PROFILE=other', 'cd "$HOME"'):
            with self.subTest(problem=problem):
                self.exercise(FRESH, 'results-2\n', 1, message='No transfer', setup=SHELL+problem+'\n')

    def test_local_inputs(self):
        for filename in ('preparation-submission', 'preflight-submission', 'training-submission',
                         'profile', 'preparation-plan', 'training-plan'):
            with self.subTest(filename=filename):
                self.session()
                f = self.d/(filename+'.json')
                if filename.endswith('plan'):
                    p = assets.read(f)
                    put(f, c.make_plan(p['profile'], dict(p['source'], commit='a'*40), p['assets']))
                elif filename == 'profile':
                    put(f, self.other['profile'])
                else:
                    f.unlink()
                self.exercise(FRESH, 'results-2\n', 1, message='No transfer')
                self.copy.rename(self.dest)
                text = self.exercise(REOPEN, f'{self.dest}\n', 1, message=FAILED)
                self.assertNotIn('Saved commit', text)

    def test_checkout_changed(self):
        self.session()
        self.copy.rename(self.dest)
        profile = self.plan['profile']
        source = dict(self.plan['source'], commit='a'*40)
        put(self.d/'preparation-plan.json', c.make_plan(profile, source))
        put(self.d/'training-plan.json', c.make_plan(profile, source, self.plan['assets']))
        message = (f"Checkout changed. Saved commit: {source['commit']}\n"
                   f"Current commit: {self.plan['source']['commit']}")
        for block, stdin in [(FRESH, 'another\n'), (REOPEN, f'{self.dest}\n'), (UPDATES, ''), (CASES, '')]:
            with self.subTest(command=block.splitlines()[0]):
                text = self.exercise('evidence_dir="$1/results-2"\n'+block, stdin, 1, message=message)
                self.assertNotIn('Collector exit', text)
                self.assertNotIn('grpo-matched', text)
                self.assertIn('Do not regenerate plans or relaunch', text)
        for prep_only in (False, True):
            if prep_only:
                for name in ('training-plan', 'preflight-submission', 'training-submission'):
                    (self.d/(name+'.json')).unlink()
            restore = ''.join(RESTORE).strip()+r''' || {
    [[ $MODAL_PROFILE == previous && ! -v restored_dir ]] || exit 97
    false
}
'''
            result = self.exercise(restore, f'{self.d}\n', 1, setup='export MODAL_PROFILE=previous\n', message=message)
            self.assertNotIn('Selected file', result)

    def test_checkout_diagnosis_requires_consistent_inputs(self):
        current, profile = self.plan['source'], self.plan['profile']

        def check(saved, actual=current, p=profile, training=None):
            prep = c.make_plan(p, saved)
            with patch.object(c, 'source_identity', return_value=actual):
                with self.assertRaises(ValueError) as refusal:
                    reader_inspect.validate_plans(p, prep, training)
            return refusal.exception

        stale = dict(current, commit='b'*40)
        invalid = dict(c.make_plan(profile, stale, self.plan['assets']), study_id='other')
        for refusal in (
                check(stale, training=self.plan), check(stale, training=invalid),
                check(stale, p=dict(profile, fixture=True)), check(dict(stale, dirty=True)),
                check(dict(stale, commit='private malformed ID')),
                check(dict(stale, repository='other/repo')),
                check(dict(current, files={**current['files'], 'README.md': '0'*64}))):
            self.assertNotIsInstance(refusal, reader_inspect.CheckoutMismatch)
        dirty = check(stale, actual=dict(current, dirty=True))
        self.assertIsInstance(dirty, reader_inspect.CheckoutMismatch)
        self.assertIn('Uncommitted changes', str(dirty))
        self.assertNotIn('Saved commit', str(dirty))

    def test_restore_profile_selection(self):
        sample = assets.read(ROOT/'examples/reader-profile.synthetic.json')
        profile, source = self.plan['profile'], self.plan['source']
        template = dict(profile, modal=dict(profile['modal'], profile=sample['modal']['profile']))
        for name, config, expected in [('draft', profile, 'previous'), ('template', template, 'previous'),
                                       ('prepared', profile, profile['modal']['profile'])]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                session = Path(tmp)/'session with spaces'
                session.mkdir()
                put(session/'profile.json', config)
                if name == 'draft':
                    put(session/'practice-profile.json', sample)
                else:
                    put(session/'preparation-plan.json', c.make_plan(config, source))
                before = stamp(session)
                shell = 'export MODAL_PROFILE=previous\n'+''.join(RESTORE).strip()+' || exit 90\n'
                result = bash(session, shell+'echo "$MODAL_PROFILE"', f'{session}\n')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines()[-1], expected)
                self.assertEqual(stamp(session), before)

    def test_symlinks(self):
        for part in ('prepare', 'preflight/receipt.json', 'supervisor', self.plan['jobs'][1]['algorithm']):
            with self.subTest(part=part):
                self.session()
                f = self.copy/part
                f.rename(self.home/'outside')
                f.symlink_to(self.home/'outside')
                self.both(1)

    def test_selection_cleared(self):
        self.session()
        self.copy.rename(self.dest)
        (self.d/'alias').symlink_to(self.dest)
        for value in ('', '--help\n', '\n', f'{self.d}/alias\n', f'{self.d}/../{self.d.name}/results-2\n', f'{self.home}\n'):
            self.exercise(REOPEN+REOPEN, f'{self.dest}\n'+value, 1, message=PASSED)

    def test_recheck_before_analysis(self):
        for block in (UPDATES, CASES):
            self.session()
            self.copy.rename(self.dest)
            target = self.dest/'prepare/assets.json'
            body = REOPEN+'echo "{}" > "$evidence_dir/prepare/assets.json"\n'+block
            text = self.exercise(body, f'{self.dest}\n', 1, message=FAILED, changed=[target])
            self.assertIn(PASSED, text)

    def recover(self, expected, message):
        restore = RESTORE[0]+RESTORE[1].strip()+' || exit 90\nunset -f reader\n'
        return self.exercise(REOPEN, f'{self.d}\n{self.dest}\n', expected, message=message, setup=restore)

    def refuse_analysis(self):
        # A manual assignment must fail before either analysis reads the traces.
        setup = SHELL + 'unset -f reader\n'
        for block in (UPDATES, CASES):
            text = self.exercise('evidence_dir="$1/results-2"\n'+block, '', 1, message=FAILED, setup=setup)
            self.assertNotIn(PASSED, text)
            self.assertNotIn('Analysis stopped', text)

    def test_failed_transfer_stays_failed(self):
        for problem in ('stdout', 'exit'):
            with self.subTest(problem=problem):
                self.session()
                if problem == 'stdout':
                    put(self.home/'stdout', dict(self.report, plan_sha256='a'*64))
                else:
                    self.code = 2
                reason = 'Saved '+problem+' disagrees'
                self.exercise(FRESH, 'results-2\n', 1, transfers=1, message=reason)
                self.assertNotIn(PASSED, self.recover(1, reason))
                self.refuse_analysis()

    def test_changed_transfer_records(self):
        for problem in ('missing exit', 'wrong exit', 'malformed', 'symlink', 'wrong folder'):
            with self.subTest(problem=problem):
                self.session()
                self.exercise(FRESH, 'results-2\n', 0, transfers=1, message=PASSED)
                log = self.d/'.collect-results-2'
                if problem == 'missing exit':
                    (log/'exit').rename(self.home/'displaced')
                elif problem == 'wrong exit':
                    (log/'exit').write_text('2\n')
                elif problem == 'malformed':
                    (log/'stdout.json').write_text('{"private detail":')
                elif problem == 'symlink':
                    log.rename(self.home/'displaced')
                    log.symlink_to(self.home/'displaced')
                else:
                    (log/'destination').write_text('another-folder\n')
                self.assertNotIn('Disk records only', self.recover(1, FAILED))
                self.refuse_analysis()

    def test_legacy_and_lost_directory(self):
        self.session()
        self.copy.rename(self.dest)
        self.assertIn('original CLI outcome', self.recover(0, 'Disk records only'))
        self.session()
        self.exercise(FRESH, 'results-2\n', 0, transfers=1, message=PASSED)
        (self.d/'.collect-results-2').rename(self.home/'displaced')
        self.recover(0, 'Disk records only')

    def test_exclusive_records(self):
        for kind in ('directory', 'file', 'dangling link'):
            self.session()
            log = self.d/'.collect-results-2'
            if kind == 'directory':
                log.mkdir()
                (log/'exit').write_text('2\n')
            elif kind == 'file':
                log.write_text('keep')
            else:
                log.symlink_to(self.home/'missing')
            self.exercise(FRESH, 'results-2\n', 1, message='No transfer')
            self.assertFalse(self.dest.exists())
            self.assertTrue(log.exists() or log.is_symlink())

    def test_relative_session_and_two_downloads(self):
        self.session(relative=True)
        # Recreate Unit 1's relative path under the temporary root. The
        # interpreter and scripts still come from the tested checkout.
        for name in ('.venv', 'scripts'):
            (self.home.parent/name).symlink_to(ROOT/name)
        setup = 'cd "$HOME/.." || exit 91\nset -- ".local/reader-Ab12Cd"\n'+SHELL
        for name in ('results-2', 'other_3'):
            self.dest = self.d/name
            self.exercise(FRESH, name+'\n', 0, transfers=1, message=PASSED, setup=setup,
                          selection=f'.local/reader-Ab12Cd/{name}')
            self.assertNotIn('Disk records only', self.recover(0, PASSED))
        (self.d/'.collect-other_3/exit').write_text('2\n')
        self.recover(1, FAILED)
        self.dest = self.d/'results-2'
        self.recover(0, PASSED)

    def test_required_byte_floor(self):
        for short in (None, 1, 'one short'):
            self.session()
            # This control contains exactly the 26 required downloads.
            required = [p for p in self.copy.rglob('*.json') if p.name != 'collection.json']
            self.assertEqual(len(required), 26)
            total = sum(p.stat().st_size for p in required)
            self.assertEqual(total, self.report['collected_bytes'])
            if short:
                self.report['collected_bytes'] = total-1 if short == 'one short' else 1
                self.pair()
            self.both(1 if short else 0)

    def test_partial_files(self):
        for problem in ('missing', 'truncated', 'wrong call', 'wrong worker', 'wrong owner', 'intact conflict'):
            with self.subTest(problem=problem):
                self.session('transfer')
                broken = self.copy/'prepare/assets.json'
                if problem == 'missing':
                    broken.unlink()
                elif problem == 'truncated':
                    broken.write_text('{"schema":')
                elif problem == 'intact conflict':
                    put(broken, {'schema': 'wrong'})
                elif problem == 'wrong owner':
                    index = self.copy/'supervisor/index.json'
                    put(index, dict(assets.read(index), owner={}))
                else:
                    subdir = 'preflight' if problem == 'wrong call' else self.plan['jobs'][0]['algorithm']+'/baseline'
                    receipt_file = self.copy/subdir/'receipt.json'
                    put(receipt_file, dict(assets.read(receipt_file), call_id='fc-other'))
                self.both(2 if problem in ('missing', 'truncated') else 1)

    def test_public_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = bash(Path(tmp)/'unused', PUBLIC)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('27 to 25 gains 0 losses 2 changed 2', result.stdout)
        self.assertIn('27 to 30 gains 5 losses 2 changed 7', result.stdout)
        self.assertIn('With a chain 53 to 54', result.stdout)
        run = assets.read(ROOT/'evidence/reader-qualification-20261213.json')['algorithms']['grpo-matched-v2']
        final = run['stages']['checkpoint-eval']
        lower = final['episodes_with_valid_tool_chain'] - final['correct']
        self.assertIn(f"54 − 25 = {lower}", (ROOT/UNIT).read_text())
