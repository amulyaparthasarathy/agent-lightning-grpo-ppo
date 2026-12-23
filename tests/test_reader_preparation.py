"""Units 3 through launch in fresh Bash. Real local plans, synthetic files and no provider client."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest

from experiment import reader_calculator, reader_contract as c
from scripts import reader_training as rt
from test_reader_collection import ROOT, Volume, bash, blocks, download_fixture, plans, put, stamp
import test_reader_evidence
from test_reader_inspect import receipt
from test_dependency_exceptions import classify, compat

PAGES = ROOT/'docs/workshop'
INITIALIZE, PLAN = blocks((PAGES/'04-profile-and-allocation.md').read_text())
FOUR = (PAGES/'05-prepare-assets.md').read_text()
FIVE = (PAGES/'06-bind-and-preflight.md').read_text()
EIGHT = (PAGES/'09-recover-and-retain.md').read_text()
CHECK, SETUP, PREPARE, POLL, COLLECT, SELECT, COUNT = blocks(FOUR)
BIND, SUBMIT, AFTER, PROBE, SAVED = blocks(FIVE)
SIX = (PAGES/'07-launch-and-monitor.md').read_text()
PREVIEW, LAUNCH, PROGRESS = blocks(SIX)[:3]
START = r'''
reader_dir=$1
prep_plan=$reader_dir/preparation-plan.json
reader_profile=$reader_dir/profile.json
export MODAL_PROFILE=synthetic-local
'''

# Only plan and validate may reach the local CLI. Record even unexpected requests.
MOCK = r'''
reader() {
    case $1 in
        plan|validate)
            .venv/bin/python scripts/reader_training.py "$@" --profile "$reader_profile"
            return $? ;;
    esac
    printf '%s\n' "$1" >>"$HOME/commands"
    [[ $2 == --plan ]] || return 90
    case $1 in
        setup) [[ $# == 3 && $3 == "$prep_plan" ]] ;;
        launch)
            [[ $# == 5 && $3 == "$train_plan" && $4 == --out && $5 == "$reader_dir/training-submission.json" &&
               ! -e $5 && ! -e "$reader_dir/launch-attempt.json" ]] || return 97
            [[ -z ${failed_lookup:-} ]] || return 1
            # Mirror the client's exclusive create immediately before the reservation.
            (set -C; printf '{"plan_sha256":"%s"}\n' "$bound_sha" >"$reader_dir/launch-attempt.json") || return 98
            [[ -z ${lost_ack:-} ]] || return 1
            cp -- "$HOME/launch" "$5" && cat "$5" ;;
        prepare|preflight)
            local receipt=preparation-submission.json plan=$prep_plan
            if [[ $1 == preflight ]]; then receipt=preflight-submission.json; plan=$train_plan; fi
            [[ $# == 5 && $3 == "$plan" && $4 == --out && $5 == "$reader_dir/$receipt" && ! -e $5 ]] || return 91
            cp -- "$HOME/$receipt" "$5" && cat "$5" ;;
        status)
            [[ $# == 3 ]] || return 92
            [[ -z ${empty_query:-} ]] || return 1
            if [[ $3 == "$prep_plan" ]]; then cat "$HOME/preparation"
            elif [[ $3 != "$train_plan" ]]; then return 93
            elif [[ -e $reader_dir/preflight-submission.json ]]; then cat "$HOME/after"
            else cat "$HOME/before"; fi
            return "${status_exit:-2}" ;;
        collect)
            [[ $# == 5 && $3 == "$prep_plan" && $4 == --out && ! -e $5 ]] || return 94
            cp -R -- "$HOME/copy" "$5" && cat "$5/collection.json" || return 95
            return 2 ;;
        *) return 96 ;;
    esac
}
'''


def linked_command(label):
    """Follow the published Unit 8 anchor. A helper defined above the target isn't in scope."""
    name, anchor = re.search(r"\[" + re.escape(label) + r"\]\(([^#)]+)#([^)]+)\)", EIGHT).groups()
    sections = re.split(r'^#{2,3} (.+)$', (PAGES/name).read_text(), flags=re.M)
    for heading, body in zip(sections[1::2], sections[2::2]):
        if re.sub(r'[^a-z0-9-]', '', heading.lower().replace(' ', '-')) == anchor:
            return blocks(body)[0]
    raise AssertionError(anchor)


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base, cls.other = plans()
        assets = deepcopy(base['assets'])
        model = assets['model']
        files = model['files']
        model['manifest'] = dict(repo_id=c.MODEL, revision=c.BASE_REVISION, profile='llama3b',
                                 weights_files=sorted(k for k in files if k.endswith('.safetensors')),
                                 prepared_tokenizer_config_sha256=files['tokenizer_config.json']['sha256'],
                                 template_sha256=files['chat_template.jinja']['sha256'])
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp)/'session'
            seed.mkdir()
            put(seed/'model_manifest.json', model['manifest'])
            model['manifest_sha256'] = c.file_hash(seed/'model_manifest.json')
            cls.prep = c.make_plan(base['profile'], base['source'])
            cls.plan = c.make_plan(base['profile'], base['source'], assets)
            op = download_fixture(seed, cls.plan, cls.prep, mode='null')['operations']
        workbench = test_reader_evidence.CalculatorTests().workbench()
        op['preflight']['result']['result'].update(
            task_probe=asyncio.run(reader_calculator.probe(workbench)),
            dependencies=classify(), packages=dict(compat.EXPECTED_VERSIONS))
        registry = {}
        for action in ('prepare', 'preflight'):
            for k, v in op[action].items():
                registry[f"{k}:{action}:{base['root']}"] = v
            if action == 'prepare':
                cls.preparation = rt.status(cls.prep, registry, {}.__getitem__)
                cls.before = rt.status(cls.plan, registry, {}.__getitem__)
        cls.after = rt.status(cls.plan, registry, {}.__getitem__)

    def session(self, state='submitted'):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.d = self.home/'my session'
        self.d.mkdir()
        self.folder = self.d/'prepared alternate'
        put(self.d/'profile.json', self.plan['profile'])
        put(self.d/'preparation-plan.json', self.prep)
        put(self.home/'launch', receipt(self.plan))
        for name in ('preparation', 'before', 'after'):
            put(self.home/name, getattr(self, name))
        for action, stem in [('prepare', 'preparation'), ('preflight', 'preflight')]:
            name = stem+'-submission.json'
            put(self.home/name, self.after['operations'][action]['submission'])
            if state == 'submitted' or (action == 'prepare' and state != 'new'):
                shutil.copy(self.home/name, self.d/name)
        if state in ('bound', 'submitted'):
            put(self.d/'training-plan.json', self.plan)
        files = {'receipt.json': self.preparation['operations']['prepare']['result'],
                 'assets.json': self.plan['assets'], 'plan.json': self.prep}
        volume = Volume({self.prep['root']+'/prepare/'+k: v for k, v in files.items()}, None)
        rt.collect(self.prep, volume, self.home/'copy', deepcopy(self.preparation))
        if state not in ('new', 'prepared'):
            shutil.copytree(self.home/'copy', self.folder)

    def exercise(self, *commands, inputs=(), calls=(), failed=False, initial=START, timeout=20):
        before = stamp(self.d)
        body = '\n'.join(('set -e', initial, MOCK, *commands))
        run = bash(self.d, body, ''.join(str(i)+'\n' for i in inputs), timeout=timeout)
        self.assertEqual(run.returncode, int(failed), run)
        log = self.home/'commands'
        self.assertEqual(log.read_text().splitlines() if log.exists() else [], list(calls), run)
        after = stamp(self.d)
        self.assertEqual({p: after[p] for p in before}, before)
        return run.stdout + run.stderr

    def test_first_submission_to_probe(self):
        self.session('new')
        out = self.exercise(CHECK, SETUP, PREPARE, POLL, COLLECT, SELECT, COUNT, BIND, SUBMIT, AFTER, PROBE,
                            inputs=(self.folder, self.folder, 'create'),
                            calls=('setup', 'prepare', 'status', 'collect', 'status', 'preflight', 'status'))
        self.assertIn('Preparation: completed fc-prepare '+c.digest(self.prep), out)
        for example in re.findall(r'^```text\n(.*?)^```', FOUR + FIVE, re.M | re.S):
            if '<' not in example:
                self.assertIn(example, out)
        self.assertIn('Verified training plan: '+c.digest(self.plan), out)
        self.assertIn('Preflight: completed and passed for '+c.digest(self.plan), out)
        self.assertIn('(2 + 3) * 4 -> 20\nTool error: False Check passed: True', out)
        self.assertIn('Unknown identifier: unknown_reader_symbol\nTool error: True Check passed: True', out)
        self.assertEqual(json.loads((self.d/'training-plan.json').read_text()), self.plan)
        self.assertTrue((self.d/('.collect-'+self.folder.name)/'stdout.json').is_file())

    def test_first_launch_skips_optional_exercises_and_blocks_repeats(self):
        self.session('new')
        (self.d/'preparation-plan.json').unlink()  # Start with only the edited Unit 3 draft.
        # A full session rechecks the source at each step and can exceed the
        # single-exercise deadline on slower checkouts. Only the test waits longer.
        out = self.exercise(INITIALIZE, PLAN, CHECK, SETUP, PREPARE, POLL, COLLECT, SELECT, BIND, SUBMIT,
                            AFTER, PREVIEW, LAUNCH, LAUNCH, initial='reader_dir=$1',
                            inputs=(self.folder, self.folder, 'create'), failed=True, timeout=60,
                            calls=('setup', 'prepare', 'status', 'collect', 'status', 'preflight', 'status', 'launch'))
        self.assertEqual(out.count('| W&B run:'), 6)
        self.assertIn('Existing launch-attempt.json', out)
        self.assertEqual(json.loads((self.d/'training-submission.json').read_text()), receipt(self.plan))
        self.assertEqual(json.loads((self.d/'launch-attempt.json').read_text()), dict(plan_sha256=c.digest(self.plan)))

    def test_fresh_shell_follows_unit_8_links_skipping_cpu_submission(self):
        self.session()
        initial = '\n'.join(blocks(EIGHT)[:2])
        commands = [linked_command(s) for s in ('Run check_inputs', 'Run bind_inputs', 'preflight_status after')]
        out = self.exercise(*commands, '[[ $prepared_dir == "$1/prepared alternate" ]]', PREVIEW, LAUNCH,
                            initial=initial, inputs=(self.d, self.folder, 'resume'), calls=('status', 'launch'))
        self.assertIn('Verified training plan: '+c.digest(self.plan), out)
        self.assertIn('Preflight: completed and passed for '+c.digest(self.plan), out)
        saved, = self.d.glob('preflight-status-*')
        self.assertEqual(json.loads(saved.read_text()), self.after)
        self.assertIn(f'Report: {saved}\nCLI exit: 2', out)

    def launch_state(self):
        """Stand in for a successful Unit 5 check. Permit no additional queries."""
        put(self.d/'preflight-status-123456', self.after)
        return f'''
source scripts/reader_preparation.sh
prepared_dir="$reader_dir/prepared alternate"
train_plan="$reader_dir/training-plan.json"
bound_sha={c.digest(self.plan)}
preflight_sha=$bound_sha
preflight_report="$reader_dir/preflight-status-123456"
'''

    def test_readiness_alone_can_be_repeated_before_the_published_launch(self):
        self.session()
        ready = self.launch_state()
        before = stamp(self.d)
        out = self.exercise(ready, 'check_launch_ready', 'check_launch_ready')
        self.assertEqual(out.count('Local checks passed.'), 2)
        self.assertNotIn('Disk records only', out)
        self.assertEqual(stamp(self.d), before)
        self.exercise(ready, LAUNCH, calls=('launch',))

    def test_first_launch_after_failed_lookup_and_consistent_progress_query(self):
        self.session()
        ready = self.launch_state()
        before = stamp(self.d)
        self.exercise(ready, 'failed_lookup=1', LAUNCH, calls=('launch',), failed=True)
        self.assertEqual(stamp(self.d), before)
        (self.home/'commands').unlink()
        put(self.d/'status-Ab12Cd', self.after)
        self.exercise(SELECT, BIND, AFTER, LAUNCH, initial='\n'.join(blocks(EIGHT)[:2]),
                      inputs=(self.d, self.folder, 'resume'), calls=('status', 'launch'))

    def test_lost_launch_acknowledgment_without_receipt_blocks_retry_across_shells(self):
        self.session()
        ready = self.launch_state()
        self.exercise(ready, 'lost_ack=1', LAUNCH, calls=('launch',), failed=True)
        self.assertFalse((self.d/'training-submission.json').exists())
        self.assertTrue((self.d/'launch-attempt.json').is_file())
        (self.home/'commands').unlink()
        put(self.d/'status-Ab12Cd', self.after)  # A clean query cannot disprove a reservation.
        for command in (LAUNCH, BIND, AFTER):
            out = self.exercise(ready, command, inputs=('resume',), failed=True)
            self.assertIn('Existing launch-attempt.json', out)

    def test_launch_rechecks_shell_and_paths(self):
        self.session()
        ready = self.launch_state()
        for change in ('unset -f reader', 'unset MODAL_PROFILE', 'export MODAL_PROFILE=other',
                       'train_plan=$HOME/other', 'prep_plan=$HOME/other', 'reader_profile=$HOME/other',
                       'prepared_dir=$HOME/copy', 'bound_sha=other', 'unset preflight_report',
                       'preflight_report=$HOME/after', 'preflight_sha=other', BIND):
            with self.subTest(change=change):
                self.exercise(ready, change, LAUNCH, inputs=('resume',), failed=True)
                self.assertFalse((self.d/'launch-attempt.json').exists())

    def test_quiet_progress_agrees_with_first_launch_check(self):
        self.session()
        out = self.exercise(self.launch_state(), PROGRESS, 'check_launch_ready', calls=('status',))
        example = re.search(r'^```text\n(No training submission.*?)^```', SIX, re.M | re.S)[1]
        self.assertIn(example, out)
        self.assertIn('No local launch-attempt.json was found.', out)
        self.assertIn('Status cannot rule out a reservation.', out)
        self.assertIn('Local checks passed.', out)
        self.assertNotIn('Work may be running', out)
        self.assertFalse((self.d/'launch-attempt.json').exists())

    def test_progress_checks_the_actual_probe_and_package_evidence(self):
        for case in ('probe', 'packages'):
            with self.subTest(case=case):
                self.session()
                ready = self.launch_state()
                data = deepcopy(self.after)
                result = data['operations']['preflight']['result']['result']
                if case == 'probe':
                    result['task_probe']['checks'][1]['valid'] = False
                else:
                    result['packages'] = {}
                put(self.home/'after', data)
                put(self.d/'preflight-status-123456', data)
                out = self.exercise(ready, PROGRESS, calls=('status',), failed=True)
                self.assertIn('Uncertain.', out)
                self.assertNotIn('Unit 6 Step 1', out)
                (self.home/'commands').unlink()
                self.exercise(ready, LAUNCH, failed=True)

    def test_pending_cpu_progress_points_to_the_original_call(self):
        self.session()
        pending = deepcopy(self.after)
        pending['operations']['preflight']['result'] = None
        put(self.home/'after', pending)
        out = self.exercise('train_plan="$reader_dir/training-plan.json"', PROGRESS,
                            calls=('status',), failed=True)
        self.assertIn('No CPU preflight result yet.', out)
        self.assertIn('preflight_status after', out)
        self.assertNotIn('Unit 6 Step 1', out)
        (self.home/'commands').unlink()
        put(self.home/'after', self.after)
        self.exercise(self.launch_state(), AFTER, LAUNCH, calls=('status', 'launch'))

    def test_failed_progress_requires_new_matching_preflight_query_in_fresh_shell(self):
        self.session()
        ready = self.launch_state()
        out = self.exercise(ready, 'empty_query=1', PROGRESS, calls=('status',), failed=True)
        self.assertIn('Status returned no report', out)
        empty, = self.d.glob('status-*')
        self.assertEqual(empty.read_bytes(), b'')
        (self.home/'commands').unlink()
        out = self.exercise(ready, LAUNCH, failed=True)
        self.assertIn(f'{empty.name} is empty', out)
        self.assertIn('preflight_status after', out)
        self.assertFalse((self.d/'launch-attempt.json').exists())
        restore = 'preflight_history=stale\n' + '\n'.join(blocks(EIGHT)[:2])
        self.exercise('[[ ! -v preflight_history ]]', SELECT, BIND, AFTER, 'check_launch_ready', LAUNCH, initial=restore,
                      inputs=(self.d, self.folder, 'resume'), calls=('status', 'launch'), timeout=60)

    def test_failed_cpu_query_cannot_reuse_old_pass_and_all_empty_files_survive(self):
        self.session()
        ready = self.launch_state()
        for prefix in ('prepare-status', 'preflight-status', 'diagnosis'):
            (self.d/(prefix+'-Ab12Cd')).touch()
        out = self.exercise(ready, 'empty_query=1', AFTER.strip()+' && exit 96', LAUNCH,
                            calls=('status',), failed=True)
        self.assertIn('Status returned no report', out)
        self.assertIn('No launch.', out)
        (self.home/'commands').unlink()
        self.exercise(ready, AFTER, LAUNCH, calls=('status', 'launch'))
        self.assertEqual(sum(p.stat().st_size == 0 for p in self.d.iterdir() if p.is_file()), 4)

    def test_matching_early_progress_needs_a_recheck_but_new_gaps_invalidate_it(self):
        self.session()
        ready = self.launch_state()
        put(self.d/'status-Ab12Cd', self.before)
        pending = deepcopy(self.after)
        pending['operations']['preflight']['result'] = None
        put(self.d/'status-Xy56Ab', pending)
        out = self.exercise(ready, LAUNCH, failed=True)
        self.assertIn('has no completed preflight', out)
        self.exercise(ready, AFTER, 'check_launch_ready', 'touch "$reader_dir/status-123456"', LAUNCH,
                      calls=('status',), failed=True)
        self.assertFalse((self.d/'launch-attempt.json').exists())
        (self.home/'commands').unlink()
        self.exercise(ready, AFTER, LAUNCH, calls=('status', 'launch'))

    def test_quiet_progress_does_not_clear_possible_reservation_or_conflicting_history(self):
        for case in ('attempt', 'dangling', 'prior', 'receipt', 'mismatch'):
            with self.subTest(case=case):
                self.session()
                ready = self.launch_state()
                if case == 'attempt':
                    (self.d/'launch-attempt.json').touch()
                elif case == 'dangling':
                    (self.d/'launch-attempt.json').symlink_to('missing')
                elif case == 'prior':
                    prior = deepcopy(self.after)
                    prior['operations']['launch']['submission'] = dict(receipt(self.plan), status='unknown')
                    put(self.d/'diagnosis-Ab12Cd', prior)
                elif case == 'receipt':
                    (self.d/'training-submission.json').touch()
                else:
                    sent = self.after['operations']['preflight']['submission']
                    put(self.d/'preflight-submission.json', dict(sent, call_id='fc-other'))
                out = self.exercise(ready, PROGRESS, calls=('status',), failed=True)
                self.assertIn('Work may be running', out)
                self.assertNotIn('known first launch', out)
                (self.home/'commands').unlink()
                self.exercise(ready, LAUNCH, failed=True)

    def test_recheck_cannot_supersede_malformed_or_conflicting_evidence(self):
        for case in ('whitespace', 'truncated', 'duplicate', 'linked', 'wrong-call', 'wrong-plan',
                     'missing-prepare', 'orphan-result', 'index', 'launch'):
            with self.subTest(case=case):
                self.session()
                ready = self.launch_state()
                path = self.d/'status-Ab12Cd'
                prior = deepcopy(self.before)
                if case in ('whitespace', 'truncated', 'duplicate'):
                    path.write_text({'whitespace': ' ', 'truncated': '{', 'duplicate': '{"x":1,"x":2}'}[case])
                elif case == 'linked':
                    path.symlink_to(self.home/'empty')
                    (self.home/'empty').touch()
                else:
                    if case == 'wrong-call':
                        prior['operations']['preflight']['submission'] = dict(
                            self.after['operations']['preflight']['submission'], call_id='fc-other')
                    if case == 'wrong-plan':
                        prior['plan_sha256'] = c.digest(self.other)
                    if case == 'missing-prepare':
                        prior['operations']['prepare']['result'] = None
                    if case == 'orphan-result':
                        prior['operations']['preflight']['result'] = self.after['operations']['preflight']['result']
                    if case == 'index':
                        prior['index'] = {}
                    if case == 'launch':
                        prior['operations']['launch']['result'] = {}
                    put(path, prior)
                out = self.exercise(ready, AFTER, LAUNCH, calls=('status',), failed=True)
                self.assertIn(path.name, out)
                self.assertNotIn('repeat only preflight_status', out)
                self.assertFalse((self.d/'launch-attempt.json').exists())

    def test_similarly_named_download_does_not_block(self):
        self.session()
        folder = self.folder.rename(self.d/'status-Ab12Cd')
        pending = deepcopy(self.preparation)
        pending['operations']['prepare']['result'] = None
        put(self.d/'diagnosis-Ab12Cd', pending)
        put(self.d/'preflight-status-Xy56Ab', self.before)
        self.exercise(SELECT, BIND, AFTER, LAUNCH, inputs=(folder, 'resume'), calls=('status', 'launch'))

    def test_conflicting_earlier_queries_block_even_with_passing_selected_report(self):
        for name, case in (('status', 'unknown'), ('status', 'index'), ('status', 'wrong-call'),
                           ('diagnosis', 'unknown'), ('prepare-status', 'index'),
                           ('preflight-status', 'submitted'), ('diagnosis', 'empty'),
                           ('prepare-status', 'malformed'), ('preflight-status', 'wrong-call')):
            with self.subTest(name=name, case=case):
                self.session()
                ready = self.launch_state()
                path = self.d/(name+'-Xy56Ab')
                prior = deepcopy(self.preparation if name == 'prepare-status' else self.before)
                if case == 'index':
                    prior['index'] = {}
                elif case == 'wrong-call':
                    prior['operations']['prepare']['result']['call_id'] = 'fc-other'
                elif case == 'malformed':
                    del prior['operations']['launch']
                else:
                    prior['operations']['launch']['submission'] = dict(receipt(self.plan), status=case)
                if case == 'empty':
                    path.touch()
                else:
                    put(path, prior)
                out = self.exercise(ready, LAUNCH, failed=True)
                self.assertIn(path.name, out)
                self.assertFalse((self.d/'launch-attempt.json').exists())

    def test_launch_rechecks_disk_evidence_and_existing_attempts(self):
        for case in ('profile', 'source', 'manifest', 'missing', 'pending', 'failed', 'call', 'conflict',
                     'submitted', 'unknown', 'remote', 'broken', 'linked'):
            with self.subTest(case=case):
                self.session()
                ready = self.launch_state()
                path = self.d/'preflight-status-123456'
                report = deepcopy(self.after)
                op = report['operations']['preflight']
                launch = self.d/'training-submission.json'
                if case == 'profile':
                    put(self.d/'profile.json', self.other['profile'])
                elif case == 'source':
                    prior = dict(self.plan['source'], commit='c'*40)
                    for name, assets in [('preparation', None), ('training', self.plan['assets'])]:
                        put(self.d/(name+'-plan.json'), c.make_plan(self.plan['profile'], prior, assets))
                elif case == 'manifest':
                    put(self.folder/'prepare/assets.json', {})
                elif case == 'missing':
                    path.unlink()
                elif case in ('submitted', 'unknown'):
                    put(launch, dict(receipt(self.plan), status=case))
                elif case == 'linked':
                    launch.symlink_to('missing')
                elif case == 'broken':
                    launch.write_text('{')
                elif case == 'conflict':
                    put(self.d/'preflight-submission.json', dict(op['submission'], call_id='fc-other'))
                else:
                    if case == 'remote':
                        report['operations']['launch']['submission'] = receipt(self.plan)
                    elif case == 'pending':
                        op['result'] = None
                    elif case == 'failed':
                        op['result']['result']['status'] = 'failed'
                    else:
                        op['result']['call_id'] = 'fc-other'
                    put(path, report)
                self.exercise(ready, LAUNCH, failed=True)
                self.assertFalse((self.d/'launch-attempt.json').exists())

    def test_revisit_after_launch_from_unit_8_without_querying(self):
        self.session()
        put(self.d/'training-submission.json', receipt(self.plan))
        put(self.d/'launch-attempt.json', {'plan_sha256': c.digest(self.plan)})
        report = self.d/'preflight-status-Ab12Cd'
        put(report, self.after)
        put(self.d/'preflight-status-Z99999', self.before)  # Never guess from the directory.
        before = stamp(self.d)
        select = linked_command('select your preparation download')
        count = linked_command('Count the cases')
        saved = linked_command('reopen the saved calculator check')
        self.assertEqual(saved, SAVED)
        out = self.exercise(select, count, saved, '[[ ! -v bound_sha ]]',
                            initial='\n'.join(blocks(EIGHT)[:2]),
                            inputs=(self.d, self.folder, report, c.digest(self.plan)))
        self.assertIn('Distinct case IDs: 328', out)
        self.assertIn('Unknown identifier: unknown_reader_symbol', out)
        self.assertNotIn('Verified training plan:', out)
        self.assertEqual(before, stamp(self.d))

    def test_same_shell_replay_does_not_restore_binding(self):
        self.session()
        put(self.home/'launch', receipt(self.plan))
        out = self.exercise(SELECT, BIND, AFTER, 'cp "$HOME/launch" "$reader_dir/training-submission.json"',
                            SELECT, COUNT, PROBE, '[[ ! -v bound_sha ]]',
                            inputs=(self.folder, 'resume', self.folder), calls=('status',))
        self.assertIn('Distinct case IDs: 328', out)
        self.assertIn('Unknown identifier: unknown_reader_symbol', out)

    def test_launched_exercises_recheck_receipts_and_bound_inputs(self):
        self.session()
        path = self.d/'training-submission.json'
        report = self.d/'preflight-status-123456'
        put(report, self.after)
        for bad in (receipt(self.other), dict(receipt(self.plan), status='unknown'),
                    dict(receipt(self.plan), call_id='fc-prepare'), dict(receipt(self.plan), app_id=' '),
                    dict(receipt(self.plan), image_id=' '), {}):
            put(path, bad)
            for command, inputs in [(SELECT, (self.folder,)), (COUNT, ()), (SAVED, (report, c.digest(self.plan)))]:
                with self.subTest(launch=bad.get('status'), command=command):
                    out = self.exercise('source scripts/reader_preparation.sh',
                                        'prepared_dir="$1/prepared alternate"', command, inputs=inputs, failed=True)
                    self.assertNotIn('Distinct case IDs:', out)
                    self.assertNotIn('Tool error:', out)
        assets = deepcopy(self.plan['assets'])
        assets['model']['manifest_sha256'] = '3'*64
        other = c.make_plan(self.plan['profile'], self.plan['source'], assets)
        put(self.d/'training-plan.json', other)
        put(path, receipt(other))
        flight = self.after['operations']['preflight']['submission']
        put(self.d/'preflight-submission.json', dict(flight, plan_sha256=c.digest(other)))
        self.exercise(SELECT, inputs=(self.folder,), failed=True)

    def test_reopen_rejects_wrong_report_path_fingerprint_and_result(self):
        self.session()
        put(self.d/'training-submission.json', receipt(self.plan))
        report = self.d/'preflight-status-123456'
        put(report, self.after)
        renamed = self.d/'preflight-status-old-copy.txt'
        put(renamed, self.after)
        link = self.d/'preflight-status-linked'
        link.symlink_to(report)
        bad = deepcopy(self.after)
        bad['operations']['preflight']['result']['result']['status'] = 'failed'
        wrong = self.d/'preflight-status-654321'
        put(wrong, bad)
        sha = c.digest(self.plan)
        for name, fingerprint in ((self.home/'after', sha), (link, sha), (renamed, sha),
                                  (wrong, sha), (report, c.digest(self.other)),
                                  (self.d/'preflight-status-missing', sha), ('', sha), (report, '')):
            with self.subTest(name=name, fingerprint=fingerprint):
                out = self.exercise(SELECT, SAVED, inputs=(self.folder, name, fingerprint), failed=True)
                self.assertNotIn('Tool error:', out)

    def test_confirmed_launch_blocks_all_preparation_operations(self):
        self.session()
        put(self.d/'training-submission.json', receipt(self.plan))
        before = stamp(self.d)
        for command, inputs in [(SETUP, ()), (PREPARE, ()), (POLL, ()), (COLLECT, (self.d/'new',)),
                                (BIND, ('resume',)), (BIND, ('create',)), (SUBMIT, ()), (AFTER, ())]:
            with self.subTest(command=command, inputs=inputs):
                out = self.exercise('source scripts/reader_preparation.sh', 'prepared_dir="$1/prepared alternate"',
                                    'preparation_report="$HOME/preparation"', 'train_plan="$1/training-plan.json"',
                                    'bound_sha='+c.digest(self.plan), command, inputs=inputs, failed=True)
                self.assertIn('Existing training-submission.json', out)
                self.assertEqual(before, stamp(self.d))

    def test_actionable_local_diagnostics(self):
        self.session('new')
        source = 'source scripts/reader_preparation.sh'
        for change, message in [('unset MODAL_PROFILE', 'No Modal profile selected'),
                                ('export MODAL_PROFILE=other', 'differs from this plan')]:
            self.assertIn(message, self.exercise(source, change, SETUP, failed=True))
        self.session()
        for command in (COUNT, PROBE):
            self.assertIn('Run check_inputs', self.exercise(source, command, failed=True))
        self.assertIn('show_probe saved', self.exercise(SELECT, PROBE, inputs=(self.folder,), failed=True))
        link = self.d/'linked'
        link.symlink_to(self.folder)
        for name, hint in (('', 'full path'), ('prepared', 'full path'), (link, 'symbolic links'),
                           (self.d/'typo', 'folder not found')):
            self.assertIn(hint, self.exercise(SELECT, inputs=(name,), failed=True))
        self.session('prepared')
        out = self.exercise(source, 'preparation_report="$HOME/preparation"', COLLECT,
                            inputs=(str(self.folder)+'/',), failed=True)
        self.assertIn('trailing slash', out)
        self.assertFalse(self.folder.exists())

    def test_partial_or_conflicting_download(self):
        for problem in ('partial', 'stdout', 'call', 'template', 'revision'):
            with self.subTest(problem=problem):
                self.session()
                path = self.folder/'collection.json'
                report = json.loads(path.read_text())
                if problem == 'partial':
                    report['collection_errors'] = [{'path': 'worker.log', 'error_type': 'OSError'}]
                    put(path, report)
                elif problem == 'stdout':
                    log = self.folder.with_name('.collect-'+self.folder.name)
                    log.mkdir()
                    (log/'exit').write_text('2\n')
                    (log/'destination').write_text(self.folder.name+'\n')
                    put(log/'stdout.json', dict(report, plan_sha256='0'*64))
                elif problem == 'call':
                    report['operations']['prepare']['result']['call_id'] = 'fc-other'
                    put(path, report)
                else:
                    # Keep all three records in sync. The model must still agree with the lock.
                    done = report['operations']['prepare']['result']
                    manifest = done['result']['model']['manifest']
                    if problem == 'template':
                        manifest['template_sha256'] = '0'*64
                    else:
                        manifest['revision'] = '1'*40
                    put(path, report)
                    for name, content in [('receipt', done), ('assets', done['result'])]:
                        (self.folder/'prepare'/(name+'.json')).write_text(json.dumps(content))
                self.exercise(SELECT, inputs=(self.folder,), failed=True)

    def test_collection_destination_checked_before_transfer(self):
        self.session('prepared')
        self.exercise(POLL, COLLECT, inputs=(str(self.folder)+'/.',), calls=('status',), failed=True)
        self.assertFalse((self.d/'.collect-.').exists())
        (self.home/'commands').unlink()
        self.folder.mkdir()
        link = self.d/'linked'
        link.symlink_to(self.home)
        reserved = ('training-plan.json', 'preflight-submission.json', 'training-submission.json')
        for target in (self.folder, self.home/'other', link/'new', *(self.d/name for name in reserved)):
            with self.subTest(target=target):
                self.exercise(POLL, COLLECT, inputs=(target,), calls=('status',), failed=True)
                (self.home/'commands').unlink()
                self.assertFalse((target.parent/('.collect-'+target.name)).exists())

    def test_setup_and_preparation_require_matching_profile_and_no_attempt(self):
        for command in (SETUP, PREPARE):
            self.session('prepared')
            self.exercise(CHECK, command, failed=True)
            self.session('new')
            self.exercise(CHECK, 'export MODAL_PROFILE=other', command, failed=True)

    def test_unexpected_cli_exit_clears_prior_permission_to_collect(self):
        self.session('prepared')
        self.exercise(POLL, 'status_exit=0', POLL.strip()+' && exit 95', COLLECT,
                      inputs=(self.folder,), calls=('status', 'status'), failed=True)

    def test_pending_failed_and_mismatched_preparation(self):
        for problem in ('pending', 'failed', 'receipt'):
            with self.subTest(problem=problem):
                self.session('prepared')
                report = deepcopy(self.preparation)
                op = report['operations']['prepare']
                if problem == 'pending':
                    op['result'] = None
                elif problem == 'failed':
                    op['result']['status'] = 'failed'
                else:
                    op['submission']['call_id'] = 'fc-other'
                put(self.home/'preparation', report)
                out = self.exercise(POLL, calls=('status',), failed=True)
                self.assertNotIn('Preparation: completed', out)
                if problem != 'receipt':
                    self.assertIn(f'Preparation: {problem} for fc-prepare', out)

    def test_change_after_binding_prevents_submission(self):
        self.session('bound')
        self.exercise(SELECT, BIND, 'bound_sha=wrong', SUBMIT,
                      inputs=(self.folder, 'resume'), failed=True)
        self.exercise(SELECT, BIND, 'prepared_dir=$HOME/copy', SUBMIT,
                      inputs=(self.folder, 'resume'), failed=True)

    def test_create_cannot_fall_through_to_resume(self):
        self.session('bound')
        out = self.exercise(SELECT, BIND, inputs=(self.folder, 'create'), failed=True)
        self.assertNotIn('Verified training plan:', out)

    def test_resume_valid_plan_with_another_manifest(self):
        self.session('bound')
        manifest = deepcopy(self.plan['assets'])
        manifest['model']['manifest_sha256'] = '3'*64
        other = c.make_plan(self.plan['profile'], self.plan['source'], manifest)
        c.validate_current(other, self.plan['profile'], training=True)
        put(self.d/'training-plan.json', other)
        self.exercise(SELECT, BIND, inputs=(self.folder, 'resume'), failed=True)

    def test_preflight_before_existing_receipt_or_launch(self):
        for situation in ('local', 'remote', 'malformed', 'launch', 'index'):
            with self.subTest(situation=situation):
                self.session('submitted' if situation == 'local' else 'bound')
                report = deepcopy(self.before)
                if situation == 'remote':
                    report['operations']['preflight'] = self.after['operations']['preflight']
                elif situation == 'malformed':
                    del report['operations']['launch']
                elif situation == 'launch':
                    report['operations']['launch']['submission'] = {}
                elif situation == 'index':
                    report['index'] = {}
                put(self.home/'before', report)
                self.exercise(SELECT, BIND, SUBMIT, inputs=(self.folder, 'resume'), failed=True,
                              calls=() if situation == 'local' else ('status',))

    def test_conflicting_preparation_receipt_blocks_preflight(self):
        for mode, command in [('before', SUBMIT), ('after', AFTER)]:
            with self.subTest(mode=mode):
                self.session('bound' if mode == 'before' else 'submitted')
                data = deepcopy(getattr(self, mode))
                # Both deadlines pass independently but only one matches the download.
                data['operations']['prepare']['result']['deadline']['entered_at'] += 0.5
                put(self.home/mode, data)
                self.exercise(SELECT, BIND, command, inputs=(self.folder, 'resume'), calls=('status',), failed=True)

    def test_missing_image_in_every_local_and_remote_copy(self):
        self.session('bound')
        report = deepcopy(self.before)
        submission = report['operations']['prepare']['submission']
        del submission['image_id']
        put(self.d/'preparation-submission.json', submission)
        put(self.home/'before', report)
        path = self.folder/'collection.json'
        data = json.loads(path.read_text())
        data['operations']['prepare']['submission'] = submission
        put(path, data)
        self.exercise(SELECT, BIND, SUBMIT, inputs=(self.folder, 'resume'), failed=True)

    def test_dependency_receipt_matches_the_reviewed_environment(self):
        clean = classify('Checked 285 packages in 12ms\nAll installed packages are compatible\n', 0)
        for case in ('clean', 'drift', 'rejected', 'missing'):
            with self.subTest(case=case):
                self.session()
                report = deepcopy(self.after)
                result = report['operations']['preflight']['result']['result']
                if case == 'clean':
                    result['dependencies'] = clean
                elif case == 'drift':
                    result['packages']['tensorboard'] = '2.22.0'
                elif case == 'rejected':
                    result['dependencies']['qualification'] = 'rejected'
                else:
                    result['dependencies']['observed_conflicts'].pop()
                put(self.home/'after', report)
                self.exercise(SELECT, BIND, AFTER, inputs=(self.folder, 'resume'),
                              calls=('status',), failed=case != 'clean')

    def test_local_launch_prevents_both_queries(self):
        for command in (SUBMIT, AFTER):
            self.session('bound' if command == SUBMIT else 'submitted')
            # The receipt appears *after* a successful bind. Only the status guard can catch it.
            self.exercise(SELECT, BIND, 'touch "$reader_dir/training-submission.json"', command,
                          inputs=(self.folder, 'resume'), failed=True)

    def test_preflight_after_pending_failed_or_wrong_identity(self):
        for problem in ('pending', 'failed', 'worker', 'query', 'inner', 'call', 'probe', 'reply'):
            with self.subTest(problem=problem):
                self.session()
                report = deepcopy(self.after)
                op = report['operations']['preflight']
                done = op['result']
                if problem == 'pending':
                    op['result'] = None
                elif problem == 'failed':
                    done['status'] = 'failed'
                elif problem == 'worker':
                    done['plan_sha256'] = c.digest(self.other)
                elif problem == 'query':
                    report['plan_sha256'] = c.digest(self.other)
                elif problem == 'inner':
                    done['result']['plan_sha256'] = c.digest(self.other)
                elif problem == 'call':
                    done['call_id'] = 'fc-other'
                elif problem == 'probe':
                    done['result']['task_probe']['status'] = 'failed'
                else:
                    done['result']['task_probe']['checks'][1]['observed']['is_error'] = False
                put(self.home/'after', report)
                out = self.exercise(SELECT, BIND, AFTER, inputs=(self.folder, 'resume'), failed=True, calls=('status',))
                self.assertNotIn('Preflight: completed and passed', out)
                if problem in ('pending', 'failed'):
                    self.assertIn(f'Preflight: {problem} for fc-preflight', out)
