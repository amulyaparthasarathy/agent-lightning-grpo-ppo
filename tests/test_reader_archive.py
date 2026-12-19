"""Synthetic downloads on real Git history. Never run code from that history."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from experiment import reader_contract as c, reader_source
from scripts import reader_archive as archive
from test_reader_analysis import enrich_download
from test_reader_collection import (ARCHIVE, CASES, FRESH, REOPEN, RESTORE, ROOT, SHELL, UNIT, UPDATES,
                                    bash, download_fixture, plans, put, stamp)


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public = json.loads((ROOT/'evidence/reader-qualification-20261213.json').read_text())
        current, _ = plans()
        cls.head = current['source']
        cls.saved = archive.source_at(cls.public['source'], cls.head['repository'])
        cls.plan = c.make_plan(current['profile'], cls.saved, current['assets'])
        cls.prep = c.make_plan(current['profile'], cls.saved)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.template = Path(temp.name)
        session = cls.template/'old session'
        session.mkdir()
        data = download_fixture(session, cls.plan, cls.prep)
        enrich_download(session, cls.plan, data)
        (cls.template/'copy').rename(session/'training-evidence')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        shutil.copytree(self.template, self.home, dirs_exist_ok=True)
        self.session = self.home/'old session'
        self.folder = self.session/'training-evidence'

    def check(self, code=1, *, folder=None, fingerprint=None, command=ARCHIVE):
        before = stamp(self.home)
        setup = 'export MODAL_PROFILE=previous\nunset evidence_dir reader_dir\n'
        after = '\nrc=$?\n[[ $MODAL_PROFILE == previous && ! -v evidence_dir && ! -v reader_dir ]] || exit 95\nexit "$rc"'
        saved = c.digest(self.plan) if fingerprint is None else fingerprint
        result = bash(self.session, setup+command+after, f'{folder or self.folder}\n{saved}\n')
        self.assertEqual(stamp(self.home), before)
        out = result.stdout+result.stderr
        self.assertEqual(result.returncode, code, out)
        self.assertNotIn('Traceback', out)
        if code:
            for fragment in ('Archive analysis only', 'Run commit:', 'Update 1 |', 'correct 2 ->',
                             'Step 2 inventory matches', 'Baseline trace', 'eval_main', 'private detail'):
                self.assertNotIn(fragment, out)
        return out

    def test_public_source_and_current_source(self):
        canonical = dict(self.saved, repository=reader_source.BASELINE['repository'])
        self.assertEqual(c.digest(canonical), '101658cf05bef9e8373a659743fedd9c8dde45a049dd235e2afae3a6cf11daf2')
        self.assertEqual(self.plan['packaged_sha256'], self.public['packaged_sha256'])
        self.assertNotEqual(c.digest(self.plan), self.public['training_plan_sha256'])
        self.assertNotIn('scripts/reader_archive.py', self.saved['files'])
        self.assertEqual(archive.source_at(self.head['commit'], self.head['repository']), self.head)
        old, new = self.saved['runtime_files'], self.head['runtime_files']
        self.assertEqual(old.keys(), new.keys())
        self.assertEqual([k for k in old if old[k] != new[k]], ['experiment/matched_holdout.py'])

    def test_published_archive(self):
        self.assertEqual(len(list(self.folder.rglob('trajectory-*.jsonl'))), 384)
        out = self.check(0)
        title = 'Archive analysis only. No session restored.'
        self.assertIn(title, (ROOT/UNIT).read_text())
        for line in (title, 'Disk records only.', 'Run commit: '+self.saved['commit'],
                     'Analysis commit: '+self.head['commit'], 'Training plan: '+c.digest(self.plan),
                     'Update 2 | mixed groups 1/8', 'Critic MSE 0.25', 'Baseline trace', 'Regressions 1'):
            self.assertIn(line, out)
        self.assertEqual(out.count('Step 2 inventory matches'), 2)
        self.assertEqual(out.count('correct 2 -> 2'), 2)

    def test_transfer_records_and_fingerprint(self):
        log = self.session/'.collect-training-evidence'
        log.mkdir()
        (log/'destination').write_text(self.folder.name+'\n')
        (log/'exit').write_text('0\n')
        shutil.copyfile(self.home/'stdout', log/'stdout.json')
        self.assertNotIn('Disk records only.', self.check(0))
        for wrong in (self.public['training_plan_sha256'], c.digest(self.prep), 'private detail', ''):
            self.check(fingerprint=wrong)
        (log/'exit').unlink()
        self.assertIn('transfer records', self.check())
        (log/'exit').write_text('0\n')
        put(log/'stdout.json', {'wrong': True})
        self.assertIn('Saved stdout', self.check())

    def test_old_session_still_refused_by_regular_paths(self):
        before = stamp(self.home)
        for command, data in [(FRESH, 'unused'), (REOPEN, self.folder), (CASES, ''), (UPDATES, ''),
                              (''.join(RESTORE), self.session)]:
            result = bash(self.session, SHELL+'evidence_dir="$1/training-evidence"\n'+command, f'{data}\n')
            self.assertEqual(result.returncode, 1)
            self.assertIn('Checkout changed', result.stderr)
            self.assertEqual(stamp(self.home), before)
        for flag in ('--before', '--fresh', '--launch', '--stop-owned'):
            self.check(2, command=ARCHIVE.strip()+' '+flag)

    def test_rejects_invalid_history_and_inventory(self):
        for saved in [dict(self.saved, commit='a'*40), dict(self.saved, commit='HEAD'),
                      dict(self.saved, dirty=True), dict(self.saved, repository='different/repo'),
                      dict(self.saved, files={**self.saved['files'], 'README.md': '0'*64}),
                      dict(self.saved, runtime_files={})]:
            with self.assertRaises(ValueError):
                archive.verify_source(saved)
        for key in ('files', 'runtime_files'):
            changed = dict(self.head[key])
            changed.pop('scripts/reader_archive.py' if key == 'files' else 'experiment/reader_contract.py')
            with patch.object(archive, 'source_at', side_effect=[self.saved, dict(self.head, **{key: changed})]):
                with self.assertRaises(ValueError):
                    archive.verify_source(self.saved)

    def test_git_reads_are_offline_and_ignore_inherited_overrides(self):
        with patch.dict(os.environ, GIT_DIR='/wrong', GIT_CONFIG_COUNT='99', MODAL_TOKEN_ID='unused'), \
             patch.object(archive.subprocess, 'run', wraps=subprocess.run) as run:
            self.assertEqual(archive.verify_source(self.saved), self.head['commit'])
        for call in run.call_args_list:
            env = call.kwargs['env']
            self.assertEqual(env['GIT_ALLOW_PROTOCOL'], '')
            self.assertEqual(env['GIT_NO_LAZY_FETCH'], '1')
            self.assertEqual(env['GIT_NO_REPLACE_OBJECTS'], '1')
            self.assertEqual(env['GIT_GRAFT_FILE'], os.devnull)
            self.assertFalse({'GIT_DIR', 'GIT_CONFIG_COUNT', 'MODAL_TOKEN_ID'} & env.keys())
            self.assertIn('--no-optional-locks', call.args[0])

    def test_incomplete_download(self):
        tmp = self.home/'partial'
        tmp.mkdir()
        session = tmp/'old session'
        session.mkdir()
        download_fixture(session, self.plan, self.prep, mode='transfer')
        folder = session/'partial'
        (tmp/'copy').rename(folder)
        self.assertIn('Local check incomplete', self.check(2, folder=folder))

    def test_no_partial_output_even_for_last_trace(self):
        last = self.folder/c.ALGORITHMS[-1]/'checkpoint-eval'
        trace = sorted((last/'traces').glob('trajectory-*.jsonl'))[-1]
        trace.write_text('private detail')
        self.assertIn('evaluation', self.check())

    def test_session_and_durable_records_are_required(self):
        for file in ('profile', 'preparation-plan', 'preparation-submission', 'preflight-submission',
                     'training-submission', 'training-plan'):
            path = self.session/(file+'.json')
            path.rename(self.home/'aside')
            reason = 'Submissions. Check' if file.endswith('submission') else 'Session. Check'
            self.assertIn(reason, self.check())
            (self.home/'aside').rename(path)
        for file in ('supervisor/plan.json', 'preflight/receipt.json', 'prepare/assets.json',
                     'grpo-matched-v2/baseline/receipt.json', 'ppo-mc-matched-v2/training/metrics.jsonl'):
            path = self.folder/file
            prior = path.read_bytes()
            put(path, {'private detail': True})
            self.check()
            path.write_bytes(prior)

    def test_no_symlinks_or_duplicate_keys(self):
        link = self.home/'link'
        link.symlink_to(self.session)
        self.check(folder=link/self.folder.name)
        linked = self.folder/'alias'
        linked.symlink_to(self.home/'stdout')
        self.check()
        linked.unlink()
        path = self.session/'training-plan.json'
        path.write_text('{"source": {},'+path.read_text()[1:])
        self.check()
