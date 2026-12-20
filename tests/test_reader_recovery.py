"""Unit 8 in fresh Bash. In-memory reports and shell stand-ins for all provider operations."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from experiment import matched_supervisor as supervisor, reader_contract as c
from scripts import reader_training
from scripts.reader_recovery import eligible_call
from test_reader_collection import ROOT, bash, blocks, download_fixture, plans, put, stamp
from test_reader_inspect import CALL, snapshots

LOAD, RESTORE, PRACTICE, SELECT, QUERY, STOP, RETAIN = blocks((ROOT/'docs/workshop/09-recover-and-retain.md').read_text())
STEMS = {'prepare': 'preparation', 'preflight': 'preflight', 'launch': 'training'}

# The log records even unexpected operations. No CLI or provider implementation here.
MOCK = r'''
reader() {
    printf '%s\n' "$*" >> "$HOME/commands"
    case $1 in
        status)
            cat "$HOME/replay"
            if [[ -e $HOME/error ]]; then echo 'private error' >&2; fi
            return "$code" ;;
        stop-owned) return 0 ;;
        *) return 99 ;;
    esac
}
'''
START = LOAD + RESTORE.strip() + ' || exit 90\n' + MOCK + SELECT.strip() + ' || exit 91\n'


def failed_then_active(plan):
    """A prior failed worker can still be targeted while the next method starts."""
    saved, outputs = [], {}

    def dispatch(job, stage):
        call = 'fc-' + job['job_id']
        outputs[call] = stage['output']
        return call

    def fail(call):
        raise ValueError('synthetic failure')

    supervisor.run(plan, dispatch, fail, lambda call: None,
                   lambda call: dict(call_id=call, output=outputs[call], time=50),
                   lambda: False, saved.append, clock=lambda: 50)
    index = next(i for i in saved if [j['status'] for j in i['jobs'].values()] == ['failed', 'started'])
    index['owner'] = dict(plan_sha256=c.digest(plan), call_id=CALL)
    return index


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.other = plans()
        cls.prep = c.make_plan(cls.plan['profile'], cls.plan['source'])
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)/'session'
            session.mkdir()
            cls.complete = download_fixture(session, cls.plan, cls.prep)
        saved, _ = snapshots(cls.plan)
        cls.indices = {s: next(i for i in saved if next(iter(i['jobs'].values()))['status'] == s)
                       for s in ('submitted', 'started')}
        cls.indices['failed'] = failed_then_active(cls.plan)

    def session(self, action='launch', state='started'):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.d = self.home/'my session'
        self.d.mkdir()
        self.action = action
        self.selected = self.prep if action == 'prepare' else self.plan
        put(self.d/'profile.json', self.plan['profile'])
        put(self.d/'preparation-plan.json', self.prep)
        if action != 'prepare':
            put(self.d/'training-plan.json', self.plan)
        registry = {}
        for key, stem in STEMS.items():
            op = self.complete['operations'][key]
            put(self.d/(stem+'-submission.json'), op['submission'])
            registry['submission:'+key+':'+self.plan['root']] = op['submission']
            if action == key:
                self.call = op['submission']['call_id']
                break
            registry['result:'+key+':'+self.plan['root']] = op['result']
        if action == 'launch':
            registry['index:'+supervisor.key(self.plan)] = self.indices[state]
        return deepcopy(reader_training.status(self.selected, registry, {}.__getitem__))

    def run_blocks(self, report, *, code=2, error=False, eligible=False, change='', answer=None, stop=False):
        before = stamp(self.d)
        raw = report if isinstance(report, str) else json.dumps(report)
        (self.home/'replay').write_text(raw)
        if error:
            (self.home/'error').touch()
        expected = 'preparation' if self.action == 'prepare' else 'training'
        suffix = f" --plan {self.d}/{expected}-plan.json"
        ticket = '[[ $? == 0 && -n $stop_ticket ]]' if eligible else '[[ $? == 1 && ! -v stop_ticket ]]'
        shell = START + 'stop_ticket=stale\n' + QUERY + ticket + ' || exit 92\n'
        shell += 'cmp -- "$snapshot" "$HOME/replay" || exit 94\n'
        shell += 'printf "%s" "$snapshot" > "$HOME/saved"\n' + change + '\n' + STOP
        shell += '[[ ! -v stop_ticket ]] || exit 93\n' + STOP + '[[ $? != 0 ]]\n'
        stdin = f"{self.d}\n{self.action}\n{answer or 'STOP '+self.call}\nSTOP {self.call}\n"
        out = bash(self.d, shell, stdin, code)
        self.assertEqual(out.returncode, 0, out)
        calls = ['status'+suffix] + (['stop-owned'+suffix] if stop else [])
        self.assertEqual((self.home/'commands').read_text().splitlines(), calls)
        path = Path((self.home/'saved').read_text())
        self.assertEqual(path.parent, self.d)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        if error:
            log, = self.d.glob('diagnostic-errors-*')
            self.assertEqual(log.read_text(), 'private error\n')
        text = out.stdout + out.stderr
        self.assertIn(str(path), text)
        self.assertRegex(text, rf'(?i)exit:? {code}\b')
        self.assertNotIn('private error', text)
        self.assertEqual('Matching submission '+self.call in text, eligible)
        self.assertEqual({p: (c.file_hash(p), p.stat().st_mtime_ns) for p in before}, before)

    def test_practice_and_retention_without_an_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)/'practice folder'
            session.mkdir()
            profile = session/'practice-profile.json'
            profile.write_bytes((ROOT/'examples/reader-profile.synthetic.json').read_bytes())
            restore = 'export MODAL_PROFILE=previous\n' + LOAD + RESTORE.strip() + ' || exit 90\n'
            restore += '[[ $reader_profile == "$1/practice-profile.json" && $MODAL_PROFILE == previous ]] || exit 91\n'
            out = bash(session, restore + PRACTICE, f'{session}\n')
            self.assertEqual(out.returncode, 0, out)
            plan = json.loads((session/'practice-plan.json').read_text())
            self.assertEqual(out.stdout.count(c.digest(plan)), 2)
            before = stamp(session)
            self.assertEqual(bash(session, restore + PRACTICE, f'{session}\n').returncode, 0)
            cost = bash(session, RETAIN)
            self.assertEqual((cost.returncode, cost.stdout), (0, '1 day: USD 0.37\n7 days: USD 2.58\n'))
            self.assertEqual(stamp(session), before)

    def test_readonly_login_cannot_claim_restoration(self):
        self.session('prepare')
        before = stamp(self.d)
        shell = 'readonly MODAL_PROFILE=previous\n' + LOAD + RESTORE
        shell += '[[ $? == 1 && $MODAL_PROFILE == previous && ! -v reader_dir ]] && ! declare -F reader\n'
        out = bash(self.d, shell, f'{self.d}\n')
        self.assertEqual(out.returncode, 0, out)
        self.assertNotIn('Modal profile:', out.stdout)
        self.assertEqual(stamp(self.d), before)

    def test_draft_template_and_validated_selection(self):
        sample = json.loads((ROOT/'examples/reader-profile.synthetic.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)/'session'
            session.mkdir()
            put(session/'practice-profile.json', sample)
            for state in ('unreadable', 'draft', 'template', 'funded'):
                with self.subTest(state=state):
                    profile = deepcopy(self.plan['profile'])
                    if state == 'template':
                        profile['modal']['profile'] = sample['modal']['profile']
                    if state == 'unreadable':
                        (session/'profile.json').write_text('{')
                    else:
                        put(session/'profile.json', profile)
                    if state in ('template', 'funded'):
                        put(session/'preparation-plan.json', c.make_plan(profile, self.plan['source']))
                    before = stamp(session)
                    shell = 'export MODAL_PROFILE=previous\nreader_dir=stale\n' + LOAD + RESTORE
                    if state == 'unreadable':
                        shell += '[[ $? == 1 && ! -v reader_dir && $MODAL_PROFILE == previous ]]\n'
                    else:
                        name = 'synthetic-local' if state == 'funded' else 'previous'
                        shell += f'[[ $? == 0 && $reader_profile == "$1/profile.json" && $MODAL_PROFILE == {name} ]]\n'
                    out = bash(session, shell, f'{session}\n')
                    self.assertEqual(out.returncode, 0, out)
                    self.assertEqual('Modal profile:' in out.stdout, state == 'funded')
                    self.assertEqual(stamp(session), before)

    def test_verified_operations_and_one_use(self):
        for action, state in [('prepare', None), ('preflight', None), ('launch', 'submitted'),
                              ('launch', 'started'), ('launch', 'failed')]:
            with self.subTest(action=action, state=state):
                report = self.session(action, state)
                self.assertEqual(eligible_call(self.d, action, self.prep, self.selected, report), self.call)
                self.run_blocks(report, eligible=True, stop=True)

    def test_typed_confirmation_and_stale_selection(self):
        for change, answer in [('', 'STOP fc-other'), ('', 'yes'), ('echo >> "$snapshot"', None),
                               ('echo error >> "$diagnostic_errors"', None),
                               ('export MODAL_PROFILE=other', None), ('operation_sha=wrong', None),
                               ('operation_plan=$prep_plan', None), ('operation_action=preflight', None)]:
            with self.subTest(change=change, answer=answer):
                self.run_blocks(self.session(), eligible=True, change=change, answer=answer)

    def test_cannot_reuse_ticket_from_subshell_pipeline_or_readonly_variable(self):
        report = self.session()
        put(self.home/'replay', report)
        guard = '[[ -n $stop_ticket ]] || exit 94\n'
        shell = START + QUERY + guard + '(' + STOP + ')\n' + guard
        shell += STOP.strip() + ' | cat\n' + guard + 'readonly stop_ticket\n' + STOP
        stdin = f'{self.d}\nlaunch\n' + f'STOP {self.call}\n'*3
        out = bash(self.d, shell, stdin, 2)
        self.assertEqual(out.returncode, 1, out)
        self.assertEqual((self.home/'commands').read_text().splitlines(),
                         [f'status --plan {self.d}/training-plan.json'])

    def test_missing_function_never_runs_path_command(self):
        self.session()
        fallback = self.home/'reader'
        fallback.write_text('#!/bin/bash\ntouch "$HOME/unexpected"\n')
        fallback.chmod(0o700)
        shell = START + 'unset -f reader\nexport PATH="$HOME:$PATH"\nstop_ticket=stale\n' + QUERY
        out = bash(self.d, shell+'[[ $? != 0 && ! -v stop_ticket ]]', f'{self.d}\nlaunch\n')
        self.assertEqual(out.returncode, 0, out)
        self.assertFalse((self.home/'unexpected').exists())
        self.assertFalse((self.home/'commands').exists())

    def test_no_selection_after_error_or_completion(self):
        self.session()
        self.run_blocks('{')
        for code, error in [(0, False), (1, False), (2, True)]:
            with self.subTest(code=code, error=error):
                self.run_blocks(self.session(), code=code, error=error)
        self.session()
        self.run_blocks(self.complete, code=0)
        report = self.session()
        report['operations']['launch']['submission'].update(status='unknown', call_id=None)
        put(self.d/'training-submission.json', report['operations']['launch']['submission'])
        self.run_blocks(report)

    def reject(self, report):
        with self.assertRaises((ValueError, OSError, KeyError, TypeError, AttributeError, IndexError)):
            eligible_call(self.d, self.action, self.prep, self.selected, report)

    def test_missing_and_contradictory_ownership(self):
        good = self.session()
        for stem in STEMS.values():
            path = self.d/(stem+'-submission.json')
            original = path.read_bytes()
            path.unlink()
            self.reject(good)
            path.write_bytes(original)
        for key in STEMS:
            bad = deepcopy(good)
            bad['operations'][key]['submission']['call_id'] = 'fc-other'
            self.reject(bad)
        for key, value in [('workspace', 'other'), ('environment', 'other'), ('registry_id', 'di-other'),
                           ('volume_id', 'vo-other')]:
            bad = deepcopy(good)
            sent = bad['operations']['launch']['submission']
            sent['ownership'][key] = value
            put(self.d/'training-submission.json', sent)
            self.reject(bad)

    def test_phase_and_fingerprint_conflicts(self):
        for action in STEMS:
            good = self.session(action)
            self.reject(dict(good, plan_sha256=c.digest(self.other)))
            self.reject(dict(good, evidence_complete=True))
            self.reject(dict(good, operations={}))
            bad = deepcopy(good)
            bad['operations'][action]['result'] = {}
            self.reject(bad)
            if action != 'launch':
                self.reject(dict(good, index=self.indices['started']))
                put(self.d/'training-submission.json', {})
                self.reject(good)
        good = self.session()
        for action in ['prepare', 'preflight']:
            bad = deepcopy(good)
            bad['operations'][action]['result']['result'] = {}
            self.reject(bad)

    def test_cpu_receipts_must_support_the_launch(self):
        good = self.session()
        for action in ['prepare', 'preflight']:
            bad = deepcopy(good)
            del bad['operations'][action]['result']['deadline']
            self.reject(bad)
        for key, change in [('task_probe', dict(status='failed')), ('task', dict(name='other')),
                            ('dependencies', dict(accepted=False))]:
            bad = deepcopy(good)
            bad['operations']['preflight']['result']['result'][key].update(change)
            self.reject(bad)

    def test_worker_identity_and_concurrency(self):
        good = self.session()
        index = good['index']
        self.reject(dict(good, index=None))
        for change in [dict(owner={}), dict(status='failed'), dict(plan=self.other), dict(study_key='other')]:
            self.reject(dict(good, index=dict(index, **change)))
        for state in ['started', 'failed']:
            report = self.session(state=state)
            row = next(iter(report['index']['jobs'].values()))['stages'][0]
            beat = row.pop('heartbeat')
            self.reject(report)
            for change in [dict(time=49), dict(time=56), dict(call_id='fc-other'), dict(output='other')]:
                row['heartbeat'] = dict(beat, **change)
                self.reject(report)
        # Each worker is individually consistent but the single slot is already occupied.
        failed, active = self.indices['failed']['jobs'].values()
        self.assertEqual(failed['status'], 'failed')
        index['jobs'][self.plan['jobs'][1]['job_id']] = active
        self.reject(good)
