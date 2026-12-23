"""Local checks for calculator preparation, preflight and first launch. No provider calls."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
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


def check_prior_reports(session, prep, train, passed):
    """A launch or supervisor can appear in an earlier query even without a local receipt."""
    for path in session.iterdir():
        if not re.fullmatch(r'(?:status|prepare-status|preflight-status|diagnosis)-[A-Za-z0-9]{6}', path.name):
            continue
        if not path.is_symlink() and path.is_dir():  # Unit 4 allows similarly named downloads.
            continue
        try:
            data = read(path)
            # A diagnostic can query either plan. Earlier CPU operations may still
            # be pending in those snapshots. Require an empty launch and no index.
            if path.name.startswith('prepare-status-'):
                plan = prep
            elif path.name.startswith('diagnosis-') and data['plan_sha256'] == c.digest(prep):
                plan = prep
            else:
                plan = train
            earlier = operations(data, plan)
            if path.name.startswith('status-'):
                # A pre-launch progress query must match both completed CPU
                # operations. No report can establish that a reservation is free.
                require(c.digest(earlier) == c.digest(passed))
            # A pending query may lack a result. Records it does contain must
            # agree with the submission and result verified in Unit 5.
            for action in ('prepare', 'preflight'):
                for key, value in earlier[action].items():
                    if value is not None:
                        require(c.digest(value) == c.digest(passed[action][key]))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            sys.exit(f'No launch. {path.name} is unreadable, conflicts with your plans or shows possible '
                     'training. Preserve the report and reconcile the operation in Unit 8.')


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


def child(session, folder, *, report=False):
    """Accept an exact child path, including a path with spaces, without following a link."""
    if not folder or '..' in folder.parts or folder.parent.absolute() != session.absolute():
        if report:
            sys.exit('Enter the full path to the preflight-status file inside your original session.')
        sys.exit('Enter the full path inside your session, for example .local/reader-Ab12Cd/prepared.')
    if folder.is_symlink():
        sys.exit('Use the original path without symbolic links.')
    require(folder.name and not folder.name.startswith('.') and folder.name.isprintable())


def selected(session, prep, folder, *, fresh=False, launching=False):
    child(session, folder)
    if not folder.is_dir():
        sys.exit('Collection folder not found. Check the path you recorded in Unit 4.')
    checks.check_tree(folder)
    data = read(folder/'collection.json')
    # Reserve stdout for a fingerprint during binding. Older collections have no transfer log.
    with redirect_stdout(StringIO() if launching else sys.stderr) as output:
        checks.check_transfer(folder, data, fresh)
    if launching and output.getvalue():
        print('Checking saved preparation files. The original transfer outcome is unverified.', file=sys.stderr)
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
    elif mode != 'launch':
        print('Preflight: completed and passed for', c.digest(train))


def check(args):
    mode = args.mode
    session = Path(args.session)
    if not args.session or not session.is_dir():
        sys.exit('Session folder not found. Restore the original folder in Unit 8.')
    if session.absolute() != session.resolve(strict=True):
        sys.exit('Restore the original session in Unit 8 using its absolute path without links or "..".')
    profile = read(session/'profile.json')
    prep = read(session/'preparation-plan.json')
    training = session/'training-plan.json'
    launch = session/'training-submission.json'
    # Only local exercises may revisit a launched run. Keep the guard on both
    # binding modes, transfers and every path that can reach a provider.
    replay = mode in ('inputs', 'count', 'probe') and present(launch)
    train = read(training) if replay or mode in ('bind', 'before', 'after', 'probe', 'launch') else None
    checks.validate_plans(profile, prep, train)
    modal = profile['modal']
    if mode == 'environment':
        print(modal['environment'])
        return
    attempt = session/'launch-attempt.json'
    if not replay:
        no_file(attempt)
    if mode in ('first', 'prepare', 'destination', 'before', 'after', 'launch'):
        if not os.environ.get('MODAL_PROFILE'):
            sys.exit('No Modal profile selected. Select your existing login and check the workspace in Unit 2.')
        if os.environ['MODAL_PROFILE'] != modal['profile']:
            sys.exit('The selected Modal profile differs from this plan. Recheck your login in Unit 2.')
    if replay:
        receipts = checks.submissions(session, prep, train)
        require(all(row[key].strip() for row in receipts.values() for key in ('app_id', 'image_id')))
    else:
        no_file(launch)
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
            if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9 _-]*', args.folder.name):
                sys.exit('Use a new folder name as in Unit 4 Step 3, for example prepared-2.')
            log = args.folder.with_name('.collect-'+args.folder.name)
            for path in (args.folder, log):
                try:
                    path.lstat()
                except FileNotFoundError:
                    continue
                sys.exit('The destination or its transfer records already exist. Keep both. See Unit 4 Step 3.')
        else:
            print('Preparation: completed', done['call_id'], c.digest(prep))
        return

    saved = selected(session, prep, args.folder, fresh=mode == 'fresh', launching=mode == 'launch')
    assets = saved['result']
    if train is not None:
        require(c.digest(assets) == c.digest(train['assets']))
    if mode == 'count':
        panels = assets['data']['files'].values()
        print('Distinct case IDs:', len({case for panel in panels for case in panel['case_ids']}))
    elif mode == 'inputs':
        print(args.folder, c.digest(prep))
        describe(assets)
    elif mode == 'fresh':
        print('Local check passed. The preparation plan, receipt and manifest match.')
    elif train is not None:
        sha = c.digest(train)
        if mode == 'bind':
            print(sha)
            return
        if mode in ('probe', 'launch'):
            child(session, args.report, report=True)
            if not re.fullmatch(r'preflight-status-[A-Za-z0-9]{6}', args.report.name) or not args.report.is_file():
                sys.exit('Enter the original preflight-status file path saved in Unit 5.')
        if sha != args.bound:
            sys.exit('Training fingerprint mismatch. Check your saved Unit 5 fingerprint and session.')
        if mode != 'before':
            submission(session, 'preflight', train)
        if args.report is not None:
            report = read(args.report)
            preflight(session, prep, train, report, mode, saved)
        else:
            require(mode in ('before', 'after'))
        if mode == 'launch':
            check_prior_reports(session, prep, train, report['operations'])
            print('Local checks passed. No reservation requested or launch submitted by this check.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('mode', choices=('environment', 'first', 'prepare', 'destination', 'fresh',
                                         'inputs', 'count', 'create', 'bind', 'before', 'after', 'probe', 'launch'))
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
