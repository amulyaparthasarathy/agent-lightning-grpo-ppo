"""Offline Unit 7 analyses. The caller first binds the collection to the session.

Build the whole answer before displaying it. A gap in the last stage must not
leave an apparently successful result for the first method on the screen.
"""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import json
import re

from experiment import reader_contract as c, reader_integration, summarize
from experiment.reader_evidence import loss_evidence
from experiment.summarize import number


class AnalysisError(ValueError):
    """Only describe the failed check. Trace data and local paths are private."""


def need(condition, reason):
    if not condition:
        raise AnalysisError(reason)


@contextmanager
def checking(where, records):
    try:
        yield
    except AnalysisError as exc:
        raise AnalysisError(f'{where}. Check {records} ({exc}).') from exc
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            OverflowError, StopIteration, RecursionError) as exc:
        raise AnalysisError(f'{where}. Check {records} for missing or invalid records.') from exc


def unique(pairs):
    result = dict(pairs)
    need(len(result) == len(pairs), 'duplicate JSON key')
    return result


def read(path):
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def rows(path):
    data = [json.loads(line, object_pairs_hook=unique) for line in path.read_text(encoding='utf-8').splitlines()]
    need(data, 'empty log')
    return data


def keyed(items, field, expected):
    keys = [row[field] for row in items]
    need(all(type(k) is int for k in keys) and len(set(keys)) == len(keys)
         and set(keys) == set(expected), f'missing, duplicate or unexpected {field}')
    return dict(zip(keys, items, strict=True))


def batch_counts(trajectories, train_ids):
    """Recount complete attempts, not the fragments used for token losses."""
    groups, cases, seen = defaultdict(list), {}, set()
    tokens = 0
    for row in trajectories:
        rid, group, case = row['rollout'], row['group'], row['case_id']
        reward, n = row['reward'], row['original_generated_tokens']
        need(isinstance(rid, str) and rid.strip() and rid not in seen, 'rollout ID')
        need((isinstance(group, str) and group.strip()) or
             (type(group) is int and group >= 0), 'group ID')
        need(case in train_ids and cases.setdefault(group, case) == case, 'group question')
        need(number(reward) and reward in (0, 1) and type(n) is int and n > 0, 'reward or tokens')
        seen.add(rid)
        groups[group].append(reward)
        tokens += n
    need(len(seen) == 32 and len(groups) == len(set(cases.values())) == 8
         and all(len(g) == 4 for g in groups.values()), 'eight groups of four')
    return sum(len(set(g)) == 1 for g in groups.values()), tokens


def checkpoint(plan, run, method, roles, proof):
    inventory = read(run/'checkpoints/global_step_2/matched_identity.json')
    need(c.digest(inventory) == proof['checkpoint_sha256'] and inventory['step'] == 2
         and inventory['protocol'] == c.PROTOCOL and inventory['algorithm'] == method and inventory['plan_sha256'] == c.digest(plan)
         and inventory['resolved_config_sha256'] == c.file_hash(run/'resolved_config.json')
         and set(inventory['roles']) == set(roles), 'checkpoint identity')
    for files in inventory['roles'].values():
        for kind in ('model', 'optim', 'extra_state'):
            item = files[kind + '_world_size_1_rank_0.pt']
            need(type(item['bytes']) is int and item['bytes'] > 0
                 and re.fullmatch('[0-9a-f]{64}', item['sha256']), 'role inventory')


def reload_lines(saved, proof):
    old, new = saved['worker'], proof['worker']
    need(proof['training_worker'] == old and old['call_id'] != new['call_id']
         and old['container_id'] != new['container_id']
         and proof['checkpoint_sha256'] == saved['checkpoint_sha256'], 'reload identity')
    return [f"  Step 2 inventory matches  {saved['checkpoint_sha256']}",
            f"  Training call {old['call_id']}  container {old['container_id']}",
            f"  Reload call   {new['call_id']}  container {new['container_id']}"]


def training_lines(plan, run, roles, proof, events, refresh, calls):
    steps = (1, 2)
    diag = proof['learning_diagnostics']
    logs = rows(run/'metrics.jsonl')
    need(loss_evidence(logs, roles) == diag['losses_by_update'], 'loss mismatch')
    metrics = keyed(logs, 'step', steps)
    batches = keyed(diag['collections'], 'iteration', steps)
    advantages = keyed(events['matched_advantages'], 'iteration', steps)
    manifests = keyed(events['collection_manifest'], 'iteration', steps)
    critics = keyed(events['critic_preupdate'], 'iteration', steps if 'critic' in roles else ())
    mixed, lines = 0, []
    for i in steps:
        g, m = advantages[i], metrics[i]['metrics']
        same, tokens = batch_counts(manifests[i]['trajectories'],
                                    plan['assets']['data']['files']['train_main.parquet']['case_ids'])
        mixed += 8 - same
        expected = dict(iteration=i, generated_tokens=tokens, real_rollouts=32, constant_groups=same)
        need(c.digest(batches[i]) == c.digest(expected)
             and c.digest({k: g[k] for k in expected}) == c.digest(expected)
             and m['training/n_groups'] == 8 and number(m['training/n_zero_adv_groups'])
             and m['training/n_zero_adv_groups'] == same, f'update {i} groups or tokens')
        lines.append(f'  Update {i} | mixed groups {8 - same}/8')
        # Gradient records have no step. Bind them by role inside the refresh window.
        start, stop = g['time'], refresh[i]['time']
        need(refresh[i-1]['time'] < start < stop, 'update boundaries')
        for role, key in roles.items():
            matching = [e for e in events['gradient_step']
                        if e['role'] == role and start < e['time'] < stop]
            need(len(matching) == 1, f'update {i} {role} gradient count')
            grad = matching[0]
            norm = grad['preclip_norm']
            need(start < calls[role][i]['time'] < grad['time']
                 and grad['preclip_finite'] is True and grad['optimizer_called'] is True
                 and number(norm) and norm >= 0 and number(m[role+'/grad_norm'])
                 and norm == m[role+'/grad_norm'], f'update {i} {role} gradient or call order')
            lines.append(f'    {role} loss {m[key]:.5g} | preclip norm {norm:.6g}')
        if critics:
            pred = critics[i]['prediction']
            mse, outside = pred['mse'], pred['out_of_unit_interval']
            need(all(type(n) is int and n == tokens for n in
                     (pred['value']['n'], pred['return']['n']))
                 and number(mse) and mse >= 0 and type(outside) is int
                 and 0 <= outside <= tokens, f'update {i} critic measurements')
            lines.append(f'    Critic MSE {mse:.5g} | outside [0, 1] {outside}/{tokens}')
    label = 'not applicable' if critics else ('observed' if mixed else 'not observed')
    need(type(diag['informative_reward_groups']) is int and diag['informative_reward_groups'] == mixed
         and diag['informative_group_relative_task_advantage'] == label, 'mixed group total')
    return lines


def updates(plan, folder):
    lines = []
    for job in plan['jobs']:
        method = job['algorithm']
        lines.append(method)
        roles = {'actor': 'actor/pg_loss'}
        if method == c.ALGORITHMS[1]:
            roles['critic'] = 'critic/vf_loss'
        saved = None
        for stage in job['stages']:
            name = stage['name']
            run = folder/method/name
            with checking(f'{method}/{name}', 'audit, metrics and checkpoint inventory'):
                proof = read(run/'completion.json')
                events = defaultdict(list)
                for path in (run/'audit').glob('events-*.jsonl'):
                    for event in rows(path):
                        need(number(event['time']) and event['time'] >= 0, 'audit timestamp')
                        events[event['event']].append(event)
                training = name == 'training'
                last = 0 if name == 'baseline' else 2
                steps = [1, 2] if training else []
                expected = [0, 1, 2] if training else [last]
                end, = events['trainer_returned']
                finish, = events['wandb_finished']
                need(end['global_step'] == last and end['validation_only'] is (not training)
                     and end['pid'] == proof['worker']['trainer_pid']
                     and finish['id'] == proof['wandb_id'], 'terminal records')
                refresh = keyed(events['weight_refresh'], 'step', expected)
                calls = {role: keyed([e for e in events['optimizer_step'] if e['role'] == role],
                                     'count', steps) for role in roles}
                need(len(events['gradient_step']) == len(events['optimizer_step']) == len(steps)*len(roles),
                     'optimizer or gradient count')
                need([e['step'] for e in events['native_checkpoint_saved']] ==
                     ([2] if training else []), 'checkpoint saves')
                lines.append(f"  {name} | actor {len(calls['actor'])} | critic {len(calls.get('critic', {}))}"
                             f" | refresh {', '.join(map(str, expected))}")
                if training:
                    saved = proof
                    checkpoint(plan, run, method, roles, proof)
                    lines.extend(training_lines(plan, run, roles, proof, events, refresh, calls))
                else:
                    need(not events['matched_advantages'] and not events['critic_preupdate'],
                         'training evidence in evaluation')
                    ev = proof['evaluation']
                    need(ev['attempts_selected'] == ev['completed'] ==
                         ev['reward_posts_confirmed'] == 64, 'evaluation')
                    if name == 'checkpoint-eval':
                        lines.extend(reload_lines(saved, proof))
    return lines


@dataclass(frozen=True)
class Case:
    question: str
    raw: str
    answer: str
    reward: int
    entry: dict


def panel(plan, folder, job, stage, ids):
    name = stage['name']
    run = folder/job['algorithm']/name
    request = c.stage_request(plan, job, stage)
    need(c.digest(read(run/'request.json')) == c.digest(request), 'stage request')
    proof = read(run/'completion.json')
    actual = reader_integration.report(run, request)
    need(c.digest(actual) == c.digest(proof['model_tool_integration']) and actual['trace_files'] == 64,
         'trace list, hash or chain')
    summary, attempts = summarize.summarize(run, name, 'val')
    need(summary['attempt_files_total'] == len(attempts) == 64
         and not summary['invalid_records'] and not summary['unclassified_attempt_files']
         and all(summary[k] == proof['evaluation'][k] for k in summary if k != 'run_dir'),
         'evaluation totals')
    cases = {}
    for entry, (meta, episode) in zip(actual['coverage'], attempts, strict=True):
        key = episode['case_id']
        out = episode['outputs']
        need('invalid_trace' not in entry and entry['episode_outcome'] == 'historical_complete'
             and entry['file'] == 'trajectory-' + episode['trace_id'] + '.jsonl'
             and key == meta['case_id'] and key in ids and key not in cases
             and episode['eval_split'] == 'heldout' and episode['route_mode'] == 'val'
             and episode['execution_status'] == 'ok' and episode['exception'] is None
             and out['reward_posted'] is True and number(out['reward']) and out['reward'] in (0, 1),
             'invalid, duplicate or unscored case')
        question = episode['inputs']['question']
        need(isinstance(question, str) and question.strip() and isinstance(out['raw_answer'], str)
             and isinstance(out['answer'], str), 'question or answer')
        cases[key] = Case(question, out['raw_answer'], out['answer'], int(out['reward']), entry)
    need(set(cases) == set(ids) and len(cases) == 64, 'case coverage')
    return cases


def chain_lines(path, case):
    """Show the actual request and the observation delivered to the later model call."""
    need(c.file_hash(path) == case.entry['sha256'], 'trace changed')
    chain = case.entry['chains'][0]
    spans = {r['span_id']: r for r in rows(path) if r.get('span_id')}
    model, tool, later, episode = (spans[chain[k]] for k in
                                  ('model_span', 'tool_span', 'continuation_span', 'episode_span'))
    call_id = chain['tool_call_id']
    action, = [a for a in model['outputs']['content'] if a.get('id') == call_id]
    observation, = [o for m in later['inputs']['messages'] if m.get('type') == 'FunctionExecutionResultMessage'
                    for o in m['content'] if o.get('call_id') == call_id]
    result = '\n'.join(item['content'] for item in tool['outputs']['result'])
    return [f'Baseline trace {str(path)!r}', f"  Question {case.question!r} | case {chain['case_id']!r}",
            f"  Episode {episode['span_id']!r} | tool_call_id {call_id!r}",
            f"  Model {model['span_id']!r} requested {action['name']} {action['arguments']!r}",
            f"  Tool {tool['span_id']!r} returned {result!r}",
            f"  Later request {later['span_id']!r} received {observation['content']!r}",
            f'  Raw answer {case.raw!r} | answer {case.answer!r} | posted reward {case.reward}']


def pair_lines(method, before, after, ids):
    def correct(panel):
        return sum(case.reward for case in panel.values())

    def chains(panel):
        return sum(bool(case.entry['chains']) for case in panel.values())

    lines = [f'{method} | correct {correct(before)} -> {correct(after)}'
             f' | episodes with a chain {chains(before)} -> {chains(after)}']
    examples = []
    for label, delta in (('Gains', 1), ('Regressions', -1), ('Ties', 0)):
        matches = [k for k in ids if after[k].reward - before[k].reward == delta]
        lines.append(f'  {label} {len(matches)}')
        if matches:
            k = matches[0]
            examples.append(f'    {label} | case {k!r} | {before[k].question!r}')
            for stage, case in (('baseline', before[k]), ('checkpoint-eval', after[k])):
                examples.append(f"    {stage} {case.entry['file']!r}")
                examples.append(f'    Raw answer {case.raw!r} | answer {case.answer!r} | posted reward {case.reward}')
    return lines + examples


def cases(plan, folder):
    ids = plan['assets']['data']['files']['eval_main.parquet']['case_ids']
    lines, example = [], []
    questions = None
    for job in plan['jobs']:
        method = job['algorithm']
        stages = {s['name']: s for s in job['stages']}
        panels = []
        for name in ('baseline', 'checkpoint-eval'):
            with checking(f'{method}/{name}', 'request, evaluation and trace inventory'):
                data = panel(plan, folder, job, stages[name], ids)
                # One frozen set across both policies and both methods.
                current = [data[k].question for k in ids]
                if questions is None:
                    questions = current
                need(current == questions, 'changed question')
                panels.append(data)
        before, after = panels
        with checking(f'{method}/baseline', 'tool chain'):
            if not example:
                for case in before.values():
                    if case.entry['chains']:
                        path = folder/method/'baseline'/'traces'/case.entry['file']
                        example = chain_lines(path, case)
                        break
        lines.extend(pair_lines(method, before, after, ids))
    return (example or ['No verified baseline chain. Inspect integration gaps.']) + lines
