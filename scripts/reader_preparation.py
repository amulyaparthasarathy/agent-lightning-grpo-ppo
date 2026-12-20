"""Local checks for the calculator preparation and preflight lessons. No provider calls."""
import argparse
from contextlib import redirect_stdout
import os
import re
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment import reader_assets, reader_contract as c
from scripts import reader_inspect as checks
from scripts.reader_inspect import read, require
from scripts.reader_recovery import present
from validation import compatibility


def no_file(path):
    if present(path):
        sys.exit(f'Existing {path.name}. Keep the files and check the original operation in Unit 8.')


def submission(session, action, plan):
    stem = 'preparation' if action == 'prepare' else 'preflight'
    sent = read(session/(stem+'-submission.json'))
    checks.check_submission(sent, action, c.digest(plan), plan['profile']['modal'])
    require(all(isinstance(sent[key], str) and sent[key].strip() for key in ('app_id', 'image_id')))
    return sent


def completed(session, action, plan, op):
    sent = submission(session, action, plan)
    require(c.digest(sent) == c.digest(op['submission']))
    done = op['result']
    label = 'Preparation' if action == 'prepare' else 'Preflight'
    call = sent['call_id']
    if done is None:
        sys.exit(f'{label}: pending for {call}. Confirm call activity before polling.')
    require(done['action'] == action and done['call_id'] == call and done['plan_sha256'] == c.digest(plan))
    if done['status'] == 'failed':
        sys.exit(f'{label}: failed for {call}. Keep the report and investigate in Unit 8.')
    require(done['status'] == 'completed')
    checks.check_cpu_receipt(plan, action, done)
    return done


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


def preparation(session, prep, data, *, download=False):
    ops = operations(data, prep, download=download)
    require(empty(ops['preflight']))
    done = completed(session, 'prepare', prep, ops['prepare'])
    reader_assets.validate_manifest(done['result'])
    model = done['result']['model']
    # Mirror verify_model's manifest comparisons without claiming to have the weight bytes.
    manifest, files = model['manifest'], model['files']
    require(manifest['repo_id'] == c.MODEL and manifest['revision'] == c.BASE_REVISION
            and manifest['profile'] == 'llama3b'
            and manifest['weights_files'] == sorted(k for k in files if k.endswith('.safetensors'))
            and manifest['prepared_tokenizer_config_sha256'] == files['tokenizer_config.json']['sha256']
            and manifest['template_sha256'] == files['chat_template.jinja']['sha256'])
    return done


def child(session, folder):
    """Accept an exact child path, including a path with spaces, without following a link."""
    require(folder and folder.name and not folder.name.startswith('.') and '..' not in folder.parts
            and folder.parent.absolute() == session.absolute() == session.resolve(strict=True)
            and not folder.is_symlink() and folder.name.isprintable())


def selected(session, prep, folder, *, fresh=False):
    child(session, folder)
    require(folder.is_dir())
    checks.check_tree(folder)
    data = read(folder/'collection.json')
    # Reserve stdout for a fingerprint during binding. Older collections have no transfer log.
    with redirect_stdout(sys.stderr):
        checks.check_transfer(folder, data, fresh)
    require(data['collection_errors'] == [])
    size = data['collected_bytes']
    require(type(size) is int and 0 < size <= prep['profile']['bounds']['collection_gib'] * 1024**3)
    require(size == sum(p.stat().st_size for p in folder.rglob('*')
                        if p.is_file() and p != folder/'collection.json'))
    done = preparation(session, prep, data, download=True)
    for name, expected in [('plan', prep), ('receipt', done), ('assets', done['result'])]:
        require(c.digest(read(folder/'prepare'/(name+'.json'))) == c.digest(expected))
    return done


def describe(assets):
    model = assets['model']
    print(model['id'], model['revision'], model['parser'])
    print('Template', model['manifest']['template_sha256'])
    for name, row in sorted(assets['data']['files'].items()):
        print(name, row['rows'])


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


def preflight(session, prep, train, data, mode, saved):
    ops = operations(data, train)
    first = completed(session, 'prepare', prep, ops['prepare'])
    require(c.digest(first) == c.digest(saved))
    if mode == 'before':
        require(empty(ops['preflight']))
        print('Preflight: no submission recorded for this root')
        return
    old = ops['prepare']['submission']
    new = submission(session, 'preflight', train)
    require(old['call_id'] != new['call_id'] and all(
        old['ownership'][key] == new['ownership'][key]
        for key in ('volume_id', 'registry_id', 'volume_backend_version')))
    result = completed(session, 'preflight', train, ops['preflight'])['result']
    require(result['status'] == 'passed' and result['plan_sha256'] == c.digest(train))
    dependencies(result)
    rows = probe_rows(result['task_probe'])
    if mode == 'probe':
        for row in rows:
            reply = row['observed']
            print(row['request']['expression'], '->', reply['result'][0]['content'])
            print('Tool error:', reply['is_error'], 'Check passed:', row['valid'])
    else:
        print('Preflight: completed and passed for', c.digest(train))


def check(args):
    mode = args.mode
    session = Path(args.session)
    require(args.session and session.is_dir() and not session.is_symlink())
    profile = read(session/'profile.json')
    prep = read(session/'preparation-plan.json')
    training = session/'training-plan.json'
    train = read(training) if mode in ('bind', 'before', 'after', 'probe') else None
    checks.validate_plans(profile, prep, train)
    modal = profile['modal']
    if mode == 'environment':
        print(modal['environment'])
        return
    if mode in ('first', 'prepare', 'destination', 'before', 'after'):
        require(os.environ.get('MODAL_PROFILE') == modal['profile'])
    no_file(session/'training-submission.json')
    if mode in ('first', 'prepare', 'destination', 'before', 'create'):
        no_file(session/'preflight-submission.json')
    if mode in ('first', 'create'):
        no_file(training)
    if mode == 'first':
        no_file(session/'preparation-submission.json')
        return
    if mode in ('prepare', 'destination'):
        submission(session, 'prepare', prep)
        if mode == 'prepare' and args.report is None:
            return
        done = preparation(session, prep, read(args.report))
        if mode == 'destination':
            child(session, args.folder)
            # Keep every plan and receipt filename available for its own step.
            require(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9 _-]*', args.folder.name))
            no_file(args.folder)
            no_file(args.folder.with_name('.collect-'+args.folder.name))
        else:
            print('Preparation: completed', done['call_id'], c.digest(prep))
        return

    saved = selected(session, prep, args.folder, fresh=mode == 'fresh')
    assets = saved['result']
    if mode == 'count':
        panels = assets['data']['files'].values()
        print('Distinct case IDs:', len({case for panel in panels for case in panel['case_ids']}))
    elif mode == 'inputs':
        print(args.folder, c.digest(prep))
        describe(assets)
    elif mode == 'fresh':
        print('Local check passed. The preparation plan, receipt and manifest match.')
    elif train is not None:
        require(c.digest(assets) == c.digest(train['assets']))
        sha = c.digest(train)
        if mode == 'bind':
            print(sha)
            return
        require(sha == args.bound)
        if mode != 'before':
            submission(session, 'preflight', train)
        if args.report is not None:
            preflight(session, prep, train, read(args.report), mode, saved)
        else:
            require(mode in ('before', 'after'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('mode', choices=('environment', 'first', 'prepare', 'destination', 'fresh',
                                         'inputs', 'count', 'create', 'bind', 'before', 'after', 'probe'))
    parser.add_argument('--session', required=True)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--bound')
    args = parser.parse_args()
    try:
        check(args)
    except checks.CheckoutMismatch as exc:
        sys.exit(str(exc))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError):
        sys.exit('Local check failed. Keep the plans, receipts and any download. Investigate in Unit 8.')


if __name__ == '__main__':
    main()
