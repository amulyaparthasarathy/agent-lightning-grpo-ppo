"""Run both published Unit 7 practice commands offline in a disposable learner checkout."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from experiment import reader_integration
from scripts import reader_analysis as analysis
from test_reader_collection import CHANGE_ANSWER, PRACTICE, ROOT, UNIT, stamp


class PracticeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)/'learner with spaces'
        (self.root/'.venv/bin').mkdir(parents=True)
        (self.root/'.venv/bin/python').symlink_to(sys.executable)
        (self.root/'scripts').mkdir()
        for script in ('reader_practice.py', 'reader_analysis.py'):
            shutil.copyfile(ROOT/'scripts'/script, self.root/'scripts'/script)
        (self.root/'experiment').symlink_to(ROOT/'experiment')
        self.local = self.root/'.local'

    def shell(self, cmd):
        env = dict(PATH=os.defpath, HOME=str(self.root), PYTHONDONTWRITEBYTECODE='1',
                   PYTHONPATH=str(ROOT/'tests/offline_guard'), MODAL_CONFIG_PATH='/dev/null',
                   HF_HUB_OFFLINE='1', reader_dir='.local/reader-original',
                   evidence_dir='.local/reader-original/results', MODAL_PROFILE='already-selected')
        return subprocess.run(['bash', '--noprofile', '--norc', '-c', cmd],
                              cwd=self.root, env=env, text=True, capture_output=True, timeout=30)

    def practice(self, cmd):
        result = self.shell(cmd + '\n' + r'''
rc=$?
[[ $reader_dir == .local/reader-original && $evidence_dir == .local/reader-original/results &&
   $MODAL_PROFILE == already-selected ]] || exit 91
exit "$rc"''')
        self.assertEqual((result.returncode, result.stderr), (0, ''), result)
        self.assertTrue(result.stdout.startswith('Simulated practice only.'))
        folder = self.root/result.stdout.splitlines()[1].removeprefix('Practice files: ')
        self.assertEqual(folder.parent, self.local)
        self.assertTrue(folder.name.startswith('unit7-'))
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        return folder, result.stdout

    def test_lesson_and_repeat_use(self):
        page = (ROOT/UNIT).read_text().split('## Change one answer')[1].split('## 1. Bring')[0]
        groups, first, second = re.findall(r'^\x60{3}text\n(.*?)^\x60{3}', page, re.M | re.S)
        session = self.local/'reader-original'
        session.mkdir(parents=True)
        (session/'profile.json').write_text('keep me')
        earlier = self.local/'practice-original'
        earlier.mkdir()
        (earlier/'profile.json').write_text('keep my practice plan')
        before = stamp(self.local)
        original, report = self.practice(PRACTICE)
        self.assertNotIn(str(self.root), report)
        self.assertIn(groups, report)
        self.assertIn(first, report)
        self.assertIn("Later request 'final' received '5'", report)
        self.assertIn("answer '-1' | posted reward 0", report)
        saved = stamp(original)
        changed, alternate = self.practice(CHANGE_ANSWER)
        self.assertIn(groups, alternate)
        self.assertIn(second, alternate)
        repeat, _ = self.practice(PRACTICE)
        self.assertEqual({session, earlier, original, changed, repeat}, set(self.local.iterdir()))
        self.assertEqual(len({original, changed, repeat}), 3)
        self.assertEqual(before, {**stamp(session), **stamp(earlier)})
        self.assertEqual(saved, stamp(original))
        differences = [p.name for p in saved if p.read_bytes() != (changed/p.name).read_bytes()]
        self.assertEqual(differences, ['checkpoint-eval-A.jsonl'])
        for path in saved:
            self.assertEqual(path.read_bytes(), (repeat/path.name).read_bytes())

    def test_only_synthetic_artifacts(self):
        folder, _ = self.practice(PRACTICE)
        expected = {'batch-1.json', 'batch-2.json'}
        for stage in ('baseline', 'checkpoint-eval'):
            expected.update(f'{stage}-{key}.jsonl' for key in 'ABC')
        self.assertEqual({p.name for p in folder.iterdir()}, expected)
        for path in folder.iterdir():
            data = analysis.rows(path) if path.suffix == '.jsonl' else [analysis.read(path)]
            for row in data:
                self.assertIs(row['synthetic_fixture'], True)
                self.assertEqual(row['evidence_class'], 'simulated-trace')
        for i, mixed in enumerate((0, 1), 1):
            batch = analysis.read(folder/f'batch-{i}.json')['trajectories']
            self.assertEqual(len(batch), 32)
            self.assertEqual(sum(row['reward'] for row in batch), mixed)

    def test_tool_delivery_and_final_answer_are_distinct(self):
        folder, _ = self.practice(PRACTICE)
        for stage, reward in [('baseline', 0), ('checkpoint-eval', 1)]:
            records = analysis.rows(folder/f'{stage}-A.jsonl')
            request = dict(job=dict(job_id='practice'), stage=dict(name=stage, wandb=dict(id=f'practice-{stage}')))
            with self.assertRaisesRegex(ValueError, 'Synthetic'):
                reader_integration.chains(records, request)
            chains = reader_integration.chains(records, request, evidence_class='simulated-trace')
            self.assertEqual([x['terminal_reward'] for x in chains], [reward])
            records[2]['inputs']['messages'][-1]['content'][0]['content'] = '0'
            self.assertFalse(reader_integration.chains(records, request, evidence_class='simulated-trace'))

    def test_no_session_or_destination_arguments(self):
        for option in ('--session', '--folder', '--answer'):
            result = self.shell(PRACTICE.strip() + ' ' + option + ' /tmp/unused')
            self.assertEqual(result.returncode, 2)
            self.assertFalse(self.local.exists())

    def test_linked_local_directory(self):
        target = self.root/'existing'
        target.mkdir()
        self.local.symlink_to(target)
        result = self.shell(PRACTICE)
        self.assertEqual(result.returncode, 1)
        self.assertIn('regular .local directory', result.stderr)
        self.assertFalse(result.stdout)
        self.assertEqual(list(target.iterdir()), [])
