"""Run the Unit 3 copy blocks offline with a fictitious calculator allocation."""
from copy import deepcopy
import json
from pathlib import Path
import re
import tempfile
import unittest

from experiment import reader_contract as c
from test_reader_collection import ROOT, RESTORE, bash, blocks, put, stamp

PAGES = ROOT/'docs/workshop'
ONE = (PAGES/'01-local-workspace.md').read_text()
THREE = (PAGES/'04-profile-and-allocation.md').read_text()
SESSION, PREVIEW = blocks(ONE.split('## Step 3: Create a session folder')[1])[:2]
INITIALIZE, PLAN = blocks(THREE)
HANDOFF = blocks((PAGES/'05-prepare-assets.md').read_text())[0]
EXAMPLE = json.loads((PAGES/'reader-profile.md').read_text().split('```json\n')[1].split('```')[0])
TEMPLATE = ROOT/'examples/reader-profile.synthetic.json'

# No provider commands. Use the real client for both offline commands.
START = r'''
reader_dir=$1
reader_profile=$1/profile.json
prep_plan=$1/preparation-plan.json
reader() {
    case $1 in
        plan|validate) .venv/bin/python scripts/reader_training.py "$@" --profile "$reader_profile" ;;
        *) echo "$1" >> "$HOME/unexpected"; return 99 ;;
    esac
}
source scripts/reader_profile.sh
'''


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = c.source_identity(clean=True)
        cls.expected = c.make_plan(EXAMPLE, cls.source)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.folder = self.home/'with spaces'
        self.folder.mkdir()
        (self.folder/'practice-profile.json').write_bytes(TEMPLATE.read_bytes())
        self.draft = self.folder/'profile.json'
        self.plan = self.folder/'preparation-plan.json'

    def test_published_route_from_unit_one_to_local_unit_four(self):
        # Keep the exact relative .local path in a temporary directory.
        for name in ('.venv', 'scripts', 'examples'):
            (self.home/name).symlink_to(ROOT/name)
        put(self.home/'example', EXAMPLE)
        shell = '\n'.join((
            'set -e', 'cd "$HOME"', 'export MODAL_PROFILE=previous',
            SESSION, PREVIEW, INITIALIZE,
            'cmp "$reader_profile" "$reader_template"',
            '[[ $MODAL_PROFILE == previous && $reader_profile == "$reader_dir/profile.json" ]]',
            'cp "$HOME/example" "$reader_profile"', PLAN,
            '[[ $(declare -p MODAL_PROFILE) == \'declare -x MODAL_PROFILE="reader-lab"\' ]]',
            HANDOFF, '[[ $reader_env == main ]]'))
        run = bash(self.folder, shell)
        self.assertEqual(run.returncode, 0, run)
        folder, = (self.home/'.local').iterdir()
        self.assertEqual((folder/'practice-profile.json').read_bytes(), TEMPLATE.read_bytes())
        self.assertTrue(json.loads((folder/'practice-plan.json').read_text())['profile']['fixture'])
        self.assertEqual(json.loads((folder/'preparation-plan.json').read_text()), self.expected)
        self.assertEqual(run.stdout.count(c.digest(self.expected)), 3)  # plan, validate, handoff
        example, = re.findall(r'^```text\n(.*?)^```', THREE, re.M | re.S)
        self.assertIn(example, run.stdout + run.stderr)

    def test_fresh_shell_and_repeat_without_optional_practice(self):
        put(self.draft, EXAMPLE)
        shell = '\n'.join(('set -e', *RESTORE, INITIALIZE, PLAN,
                           '[[ $MODAL_PROFILE == reader-lab && $prep_plan == "$1/preparation-plan.json" ]]'))
        for expected in (2, 1):
            before = stamp(self.folder)
            run = bash(self.folder, shell, f'{self.folder}\n')
            self.assertEqual(run.returncode, 0, run)
            self.assertEqual(run.stdout.count(c.digest(self.expected)), expected)
            after = stamp(self.folder)
            self.assertEqual({p: after[p] for p in before}, before)

    def refused(self, command=PLAN, change='', selection='export MODAL_PROFILE=previous'):
        before = stamp(self.folder)
        shell = '\n'.join((START, change, selection, 'previous=$(declare -p MODAL_PROFILE 2>/dev/null)',
                           command, '[[ $? != 0 ]] || exit 91',
                           '[[ $(declare -p MODAL_PROFILE 2>/dev/null) == "$previous" ]]'))
        run = bash(self.folder, shell)
        self.assertEqual(run.returncode, 0, run)
        self.assertNotIn('Traceback', run.stderr)
        self.assertFalse((self.home/'unexpected').exists())
        self.assertEqual(stamp(self.folder), before)
        return run

    def test_invalid_drafts_preserve_files_and_selection(self):
        for group, key, value in (('bounds', 'training_budget_usd', 121.66),
                                  ('bounds', 'total_budget_usd', 147.07),
                                  ('modal', 'volume', EXAMPLE['modal']['app']),
                                  ('paths', 'output', '../outside')):
            with self.subTest(key=key):
                profile = deepcopy(EXAMPLE)
                profile[group][key] = value
                put(self.draft, profile)
                self.refused()
        self.draft.write_bytes(TEMPLATE.read_bytes())
        self.refused()

    def test_json_errors_locate_the_problem_without_showing_private_values(self):
        for path in (self.draft, self.plan):
            put(self.draft, EXAMPLE)
            path.write_text('{\n  "first": 1\n  "private-example": 2\n}')
            for selection in ('export MODAL_PROFILE=previous', 'MODAL_PROFILE=previous', 'unset MODAL_PROFILE'):
                with self.subTest(file=path.name, selection=selection):
                    run = self.refused(selection=selection)
                    self.assertIn(f'Invalid JSON in {path.name} at line 3, column 3.', run.stderr)
                    self.assertNotIn('private-example', run.stdout + run.stderr)

    def test_stale_or_conflicting_plan_preserves_each_shell_selection(self):
        put(self.draft, EXAMPLE)
        other = deepcopy(EXAMPLE)
        other['wandb']['project'] += 's'
        for plan in (c.make_plan(other, self.source),
                     c.make_plan(EXAMPLE, dict(self.source, commit='a'*40)),
                     dict(self.expected, training_admissible=True)):
            put(self.plan, plan)
            for selection in ('export MODAL_PROFILE=previous', 'MODAL_PROFILE=previous', 'unset MODAL_PROFILE'):
                with self.subTest(selection=selection, fingerprint=c.digest(plan)):
                    self.refused(selection=selection)

    def test_incomplete_shell_or_readonly_selection(self):
        put(self.draft, EXAMPLE)
        self.refused(selection='readonly MODAL_PROFILE=previous')
        for change in ('unset -f reader', 'reader_profile=$1/practice-profile.json', 'prep_plan=$1/other'):
            with self.subTest(change=change):
                self.refused(change=change)

    def test_no_regeneration_over_existing_work(self):
        put(self.plan, self.expected)
        self.refused(INITIALIZE)
        self.plan.unlink()
        put(self.draft, EXAMPLE)
        for name in ('training-plan.json', 'preparation-submission.json', 'preflight-submission.json',
                     'training-submission.json', 'launch-attempt.json', 'prepare-status-Ab12Cd',
                     'preflight-status-Ab12Cd', 'diagnosis-Ab12Cd', 'status-Ab12Cd', '.collect-prepared'):
            with self.subTest(name=name):
                path = self.folder/name
                put(path, {'status': 'unknown'})
                self.refused()
                path.unlink()

    def test_partial_recovery_with_only_a_download(self):
        download = self.folder/'my alternate download'
        download.mkdir()
        put(download/'collection.json', {})
        self.refused(INITIALIZE)
        put(self.draft, EXAMPLE)
        self.refused()

    def test_validation_failure_after_the_initial_checks(self):
        put(self.draft, EXAMPLE)
        put(self.plan, self.expected)
        for selection in ('export MODAL_PROFILE=previous', 'MODAL_PROFILE=previous', 'unset MODAL_PROFILE'):
            with self.subTest(selection=selection):
                self.refused(change='reader() { return 1; }', selection=selection)

    def test_broken_links_are_not_available_destinations(self):
        self.draft.hardlink_to(self.folder/'practice-profile.json')
        self.refused(INITIALIZE)
        self.draft.unlink()
        self.draft.symlink_to(self.home/'absent')
        self.refused(INITIALIZE)
        self.assertTrue(self.draft.is_symlink())
        self.draft.unlink()
        put(self.draft, EXAMPLE)
        self.plan.symlink_to(self.home/'absent')
        self.refused()
        self.assertTrue(self.plan.is_symlink())
        self.assertFalse((self.home/'absent').exists())
