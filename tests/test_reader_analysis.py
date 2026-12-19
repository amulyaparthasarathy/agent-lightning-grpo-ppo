"""Synthetic calculator records for offline analysis tests. No models, tensors or services."""
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch

from experiment import reader_contract as c, reader_evidence as evidence, summarize
from experiment import reader_integration
from scripts import reader_analysis as analysis
from test_reader_collection import (CASES, FRESH, REOPEN, RESTORE, ROOT, SHELL, UNIT, UPDATES,
                                    bash, fixture, plans, put, stamp)


def jsonl(path, rows):
    path.parent.mkdir(exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def traces(run, request):
    """Imitate the production record shape in a test-only directory for the real parser."""
    p, job, stage = (request[k] for k in ('plan', 'job', 'stage'))
    training = stage['name'] == 'training'
    split = 'train_main.parquet' if training else 'eval_main.parquet'
    ids = p['data_manifest']['files'][split]['case_ids']
    # The real parser requires the production fields. Mark every generated row as test-only.
    common = dict(schema_version=1, experiment_id=job['job_id'], wandb_run_id=stage['wandb']['id'],
                  policy_version='matched-rollout-mean-v2', model_profile='llama3b', phase=stage['name'],
                  eval_split='train' if training else 'heldout', route_mode='train' if training else 'val',
                  task_id='calculator-v1', task_sha256=c.digest(p['task_identity']),
                  environment_sha256=c.digest(p['data_manifest']), source_sha256=c.digest(p['source']),
                  configuration_sha256=p['configuration_sha256'], execution_status='ok', exception=None,
                  synthetic_test_only=True, synthetic_fixture=False, evidence_class='live-model')
    attempts = []
    for i in range(64):
        n = i // 4 if training else i
        trace = f"synthetic-{common['wandb_run_id']}-{i:02}"
        common.update(trace_id=trace, rollout_id=trace, attempt_id='a-'+trace, case_id=ids[n])
        # Case 0 gains, 1 regresses, 2 stays correct without a tool. GRPO update 2 has one mixed group.
        if training:
            reward = int(job['algorithm'] == c.ALGORITHMS[0] and i == 32)
        else:
            reward = int(i in ((1, 2) if stage['name'] == 'baseline' else (0, 2)))
        expression = f'{n}+5'
        answer = str(n+5) if reward else '-1'
        raw = f'### ANSWER: {answer} ###'

        def span(kind, key, start, end, inputs, outputs):
            return dict(common, span_id=key, parent_span_id=None if kind == 'episode' else 'episode',
                        name='calculate' if kind == 'tool' else kind, kind=kind, inputs=inputs, outputs=outputs,
                        started_at=f'2026-01-01T00:00:0{start}Z', ended_at=f'2026-01-01T00:00:0{end}Z')

        records, messages = [], []
        if i == 0:
            args = dict(expression=expression)
            call = dict(id='call-1', name='calculate', arguments=json.dumps(args))
            value = dict(call_id='call-1', name='calculate', content='5', is_error=False)
            records.append(span('llm', 'request', 1, 2, dict(messages=[]),
                                dict(content=[call], finish_reason='function_calls')))
            records.append(span('tool', 'tool', 3, 4, dict(tool_call_id='call-1', arguments=args),
                                dict(name='calculate', is_error=False,
                                     result=[dict(type='TextResultContent', content='5')])))
            messages.append(dict(type='FunctionExecutionResultMessage', content=[value]))
        records.append(span('llm', 'final', 5, 6, dict(messages=messages), dict(content=raw, finish_reason='stop')))
        records.append(span('episode', 'episode', 0, 7, dict(question=f'Calculate {expression}'),
                            dict(answer=answer, raw_answer=raw, reward_posted=True, reward=reward)))
        jsonl(run/'traces'/f'trajectory-{trace}.jsonl', records)
        attempts.append(dict(rollout=trace, group=n, case_id=ids[n], reward=reward, original_generated_tokens=4))
    return attempts


def training_audit(run, request, attempts, events):
    method = request['job']['algorithm']
    ppo = method == c.ALGORITHMS[1]
    roles = ('critic', 'actor') if ppo else ('actor',)
    put(run/'resolved_config.json', dict(algorithm=method))
    inventory = dict(protocol=c.PROTOCOL, plan_sha256=request['plan_sha256'], algorithm=method, step=2,
                     resolved_config_sha256=c.file_hash(run/'resolved_config.json'), roles={
                         role: {kind+'_world_size_1_rank_0.pt': dict(bytes=4, sha256=c.digest([role, kind]))
                                for kind in ('model', 'optim', 'extra_state')} for role in roles})
    checkpoint = run/'checkpoints/global_step_2'
    checkpoint.mkdir(parents=True)
    put(checkpoint/'matched_identity.json', inventory)
    metrics = []
    for i in (1, 2):
        constant = 7 if not ppo and i == 2 else 8
        row = {'actor/pg_loss': 0.0, 'training/n_groups': 8, 'training/n_zero_adv_groups': constant}
        events.append(dict(event='collection_manifest', iteration=i, trajectories=attempts[32*i-32:32*i]))
        if ppo:
            row['critic/vf_loss'] = 0.125
            events.append(dict(event='critic_preupdate', iteration=i, prediction={
                'value': {'n': 128}, 'return': {'n': 128}, 'mse': 0.25, 'out_of_unit_interval': 0}))
        events.append(dict(event='matched_advantages', iteration=i, real_rollouts=32,
                           generated_tokens=128, constant_groups=constant))
        for role in roles:
            norm = 0.0 if not ppo and i == 1 else 1.5
            row[role+'/grad_norm'] = norm
            events.append(dict(event='optimizer_step', count=i, role=role))
            events.append(dict(event='gradient_step', role=role, preclip_finite=True,
                               preclip_norm=norm, optimizer_called=True))
        events.append(dict(event='weight_refresh', step=i))
        metrics.append(dict(step=i, metrics=row))
    events.append(dict(event='native_checkpoint_saved', step=2))
    jsonl(run/'metrics.jsonl', metrics)
    return c.digest(inventory)


def analysis_fixture(session, plan):
    return enrich_download(session, plan, fixture(session, plan))


def enrich_download(session, plan, report):
    """Enrich the collection fixture with all six stages before the mocked transfer."""
    root = session.parent/'copy'
    index = report['index']
    for job in plan['jobs']:
        stages = index['jobs'][job['job_id']]['stages']
        for stage, entry in zip(job['stages'], stages, strict=True):
            name, result = stage['name'], entry['result']
            run = root/job['algorithm']/name
            request = c.stage_request(plan, job, stage)
            put(run/'request.json', request)
            attempts = traces(run, request)
            events = [dict(event='weight_refresh', step=2 if name == 'checkpoint-eval' else 0)]
            proof = result['completion']
            if name == 'training':
                checkpoint = training_audit(run, request, attempts, events)
                proof['checkpoint_sha256'] = checkpoint
            else:
                proof['evaluation'] = summarize.summarize(run, name, 'val')[0]
                if name == 'checkpoint-eval':
                    proof['checkpoint_sha256'] = checkpoint
            events.append(dict(event='trainer_returned', global_step=0 if name == 'baseline' else 2,
                               validation_only=name != 'training', pid=123))
            events.append(dict(event='wandb_finished', id=proof['wandb_id']))
            jsonl(run/'audit/events-123.jsonl', [dict(e, time=i) for i, e in enumerate(events, 1)])
            with patch.dict(os.environ, AGL_READER_CALL_ID=result['call_id'], MODAL_TASK_ID=result['container_id']):
                result['completion'] = evidence.complete(run, request, proof)
            put(run/'receipt.json', result)
            put(run/'completion.json', result['completion'])
    put(root/'supervisor/index.json', index)
    report.update(evidence.validate_collection(plan, index, evidence.local_reader(plan, root)))
    report['collected_bytes'] = sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and p.name != 'collection.json')
    put(root/'collection.json', report)
    put(session.parent/'stdout', report)
    return report


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.template = Path(temp.name)
        cls.plan, _ = plans()
        session = cls.template/'session with spaces'
        session.mkdir()
        analysis_fixture(session, cls.plan)
        assert len(list((cls.template/'copy').rglob('trajectory-*.jsonl'))) == 384

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        shutil.copytree(self.template, self.home, dirs_exist_ok=True)
        self.session = self.home/'session with spaces'
        self.root = self.session/'results-2'
        (self.home/'copy').rename(self.root)
        self.train = self.root/c.ALGORITHMS[1]/'training'
        self.final = self.train.parent/'checkpoint-eval'

    def test_published_examples_and_recovery(self):
        self.root.rename(self.home/'copy')
        result = bash(self.session, 'set -e\n'+SHELL+FRESH+UPDATES+CASES, 'results-2\n')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.home/'commands').read_text(), 'collect\n')
        text = result.stdout
        lesson = (ROOT/UNIT).read_text().split('## 2. Match the training')[1]
        examples = re.findall(r'^\x60{3}text\n(.*?)^\x60{3}', lesson, re.M | re.S)
        self.assertEqual(len(examples), 3)
        for example in examples:
            self.assertIn(example, text)
        for line in ('Critic MSE 0.25', 'Step 2 inventory matches', 'Gains 1\n',
                     'Regressions 1\n', 'Ties 62\n', 'correct 2 -> 2', "case 'eval_main2'"):
            self.assertEqual(text.count(line), 2, line)
        self.assertIn('training | actor 2 | critic 2', text)
        before = stamp(self.home)
        restore = RESTORE[0] + RESTORE[1].strip() + ' || exit 90\nunset -f reader\n'
        for block, expected in [(CASES, 'Baseline trace'), (UPDATES, 'Update 2 | mixed groups 1/8')]:
            result = bash(self.session, restore+REOPEN.strip()+' || exit 91\n'+block,
                          f'{self.session}\n{self.root}\n')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(expected, result.stdout)
            self.assertEqual(before, stamp(self.home))

    def refused(self, block, reason):
        before = stamp(self.home)
        setup = SHELL+'unset -f reader\nevidence_dir="$1/results-2"\n'
        result = bash(self.session, setup+block+'rc=$?\n[[ ! -v evidence_dir ]] || exit 99\nexit "$rc"')
        self.assertEqual(result.returncode, 1, result.stdout+result.stderr)
        self.assertIn(reason, result.stderr)
        self.assertNotIn('Traceback', result.stderr)
        self.assertNotIn('eval_main', result.stderr)
        self.assertEqual(result.stdout, 'Disk records only. No transfer records to check the original CLI outcome.\n')
        self.assertEqual(before, stamp(self.home))

    def test_last_stage_audit_failure_withholds_both_methods(self):
        (self.final/'audit/events-123.jsonl').write_text('')
        self.refused(UPDATES, 'empty log')

    def test_last_trace_failure_withholds_both_methods(self):
        next((self.final/'traces').glob('trajectory-*.jsonl')).unlink()
        self.refused(CASES, 'trace list, hash or chain')

    def test_bad_audit_events(self):
        path = self.train/'audit/events-123.jsonl'
        original = path.read_text()
        for event, change in (
            ('weight_refresh', {'time': float('inf')}),
            ('matched_advantages', {'time': '12'}),
            ('optimizer_step', {'time': 0}),
            ('gradient_step', {'optimizer_called': False}),
            ('gradient_step', {'preclip_norm': 0}),
            ('gradient_step', {'time': 0}),
            ('critic_preupdate', {'prediction': {'value': {'n': 1}, 'return': {'n': 128},
                                                'mse': 0.25, 'out_of_unit_interval': 0}}),
            ('trainer_returned', {'pid': -1}),
            ('native_checkpoint_saved', {'step': 1}),
            ('collection_manifest', {'trajectories': []}),
        ):
            with self.subTest(event=event, change=change):
                events = [json.loads(line) for line in original.splitlines()]
                next(e for e in reversed(events) if e['event'] == event).update(change)
                jsonl(path, events)
                with self.assertRaises(analysis.AnalysisError):
                    analysis.updates(self.plan, self.root)
        path.write_text(original.replace('"preclip_norm":', '"preclip_norm": 0, "preclip_norm":', 1))
        self.refused(UPDATES, 'duplicate JSON key')

    def test_metrics_and_rewards(self):
        path = self.train/'metrics.jsonl'
        original = analysis.rows(path)
        for field, value in [('critic/vf_loss', 1), ('training/n_zero_adv_groups', 6),
                             ('actor/grad_norm', -1)]:
            with self.subTest(metric=field):
                metrics = deepcopy(original)
                metrics[1]['metrics'][field] = value
                jsonl(path, metrics)
                with self.assertRaises(analysis.AnalysisError):
                    analysis.updates(self.plan, self.root)
        jsonl(path, original)
        path = self.train/'audit/events-123.jsonl'
        events = analysis.rows(path)
        attempts = next(e['trajectories'] for e in events if e['event'] == 'collection_manifest')
        for key, value in [('reward', 1), ('reward', True), ('rollout', attempts[1]['rollout']),
                           ('case_id', 'wrong'), ('original_generated_tokens', 0)]:
            with self.subTest(field=key, value=value):
                old = attempts[0][key]
                attempts[0][key] = value
                jsonl(path, events)
                with self.assertRaises(analysis.AnalysisError):
                    analysis.updates(self.plan, self.root)
                attempts[0][key] = old

    def test_checkpoint_and_reload(self):
        (self.train/'resolved_config.json').write_text('{}')
        self.refused(UPDATES, 'checkpoint identity')
        saved, proof = (analysis.read(run/'completion.json') for run in (self.train, self.final))
        for key in ('container_id', 'call_id'):
            changed = deepcopy(proof)
            changed['worker'][key] = saved['worker'][key]
            with self.assertRaisesRegex(analysis.AnalysisError, 'reload identity'):
                analysis.reload_lines(saved, changed)

    def test_pairing_beyond_hashes(self):
        # Rebuild the synthetic stage report so matching file hashes alone cannot pass.
        path = sorted((self.final/'traces').glob('trajectory-*.jsonl'))[-1]
        original = analysis.rows(path)
        request = analysis.read(self.final/'request.json')
        proof = analysis.read(self.final/'completion.json')
        for change, reason in [('question', 'changed question'), ('duplicate', 'unscored case'),
                               ('not posted', 'unscored case'), ('fractional', 'unscored case')]:
            with self.subTest(change=change):
                records = deepcopy(original)
                if change == 'question':
                    records[-1]['inputs']['question'] = 'An entirely different question'
                elif change == 'duplicate':
                    for record in records:
                        record['case_id'] = 'eval_main0'
                elif change == 'not posted':
                    records[-1]['outputs']['reward_posted'] = False
                else:
                    records[-1]['outputs']['reward'] = 0.5
                jsonl(path, records)
                proof['model_tool_integration'] = reader_integration.report(self.final, request)
                proof['evaluation'] = summarize.summarize(self.final, 'checkpoint-eval', 'val')[0]
                put(self.final/'completion.json', proof)
                with self.assertRaisesRegex(analysis.AnalysisError, reason):
                    analysis.cases(self.plan, self.root)
