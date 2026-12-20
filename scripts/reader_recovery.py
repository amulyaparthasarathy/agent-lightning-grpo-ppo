"""Offline checks for the Unit 8 Bash shortcuts. Never contact Modal or stop work."""
import argparse
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import reader_contract as c
from scripts import reader_inspect as checks
from scripts.reader_inspect import read, require


RECEIPTS = {'prepare': 'preparation', 'preflight': 'preflight', 'launch': 'training'}


def present(path):
    """Only actual absence is optional. Reject links, directories and unreadable paths."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    require(not path.is_symlink() and path.is_file())
    return True


def restore(session):
    """Return only a validated profile label to Bash. Send the lesson output to stderr."""
    require(session.is_dir() and not session.is_symlink())
    sample = read(c.ROOT/'examples/reader-profile.synthetic.json')
    profile, prep, train = (session/name for name in
                            ('profile.json', 'preparation-plan.json', 'training-plan.json'))
    active, prepared, bound = map(present, (profile, prep, train))
    require((not bound or prepared) and (not prepared or active))
    for action, stem in RECEIPTS.items():
        if present(session/(stem+'-submission.json')) and not (prepared if action == 'prepare' else bound):
            sys.exit('Submission without its plan. Keep the original files and reconcile with the owner.')
    if active:
        config = read(profile)
        c.validate_profile(config)
        require(config['task'] == 'calculator-v1')
    if not prepared:
        require(read(session/'practice-profile.json') == sample)
        practice = session/'practice-plan.json'
        if present(practice):
            plan = read(practice)
            c.validate(plan)
            with checks.read_only_git():
                require(plan['profile'] == sample and plan['assets'] is None
                        and plan['source'] == c.source_identity(clean=True))
            print(practice.name, c.digest(plan), file=sys.stderr)
        print('Local only. No preparation plan. Modal selection unchanged.', file=sys.stderr)
        return ''

    base, training = read(prep), read(train) if bound else None
    checks.validate_plans(config, base, training)
    print(prep.name, c.digest(base), file=sys.stderr)
    if bound:
        print(train.name, c.digest(training), file=sys.stderr)
    modal = config['modal']
    print('Expected:', modal['workspace'], modal['environment'], file=sys.stderr)
    if modal['profile'] == sample['modal']['profile']:
        print('Template label. No selection. Verify manually in Unit 2.', file=sys.stderr)
        return ''
    return modal['profile']


def check_launch(plan, report, call, calls):
    """Progress can describe uncertain stages. A stop selection must exclude them."""
    index = report['index']
    require(report['incomplete_reason'] == 'ValueError: Incomplete or mismatched supervisor index'
            and index['status'] == 'started')
    checks.check_index(plan, c.digest(plan), call, calls, index)
    active = 0
    for job in plan['jobs']:
        state = index['jobs'][job['job_id']]
        rows = state['stages']
        last = rows[-1]['status'] if rows else 'planned'
        denied = (len(rows) == 1 and last == 'completed' and state['status'] == 'failed'
                  and state['dependency_gate']['admitted'] is False)
        require(state['status'] == last or denied)
        for row in rows:
            require(row['status'] in ('submitted', 'started', 'completed', 'failed')
                    and row['submitted_at'] > 0)
            if row['status'] == 'failed':
                # Even a failed stage can be a cancellation target. Its identity
                # must be corroborated, including when the other method runs.
                require('heartbeat' in row and row['cancellation_requested'] is True)
            if row['status'] in ('submitted', 'started'):
                active += 1
    require(active <= plan['bounds']['concurrency'])


def eligible_call(session, action, prep, plan, report):
    """Bind the selected operation and all its predecessors to their local receipts."""
    sha = c.digest(plan)
    fields = 'plan_sha256 evidence_complete operations index'
    c.exact(report, fields + (' incomplete_reason' if action == 'launch' else ''), 'status')
    require(action in RECEIPTS and report['plan_sha256'] == sha and report['evidence_complete'] is False)
    ops = report['operations']
    c.exact(ops, 'prepare preflight launch', 'operations')
    calls, stores = set(), set()
    selected = None
    for key, stem in RECEIPTS.items():
        op = ops[key]
        c.exact(op, 'submission result', 'operation')
        sent, done = op['submission'], op['result']
        local = session/(stem+'-submission.json')
        if selected is not None:
            require(not present(local) and sent is None and done is None)
            continue
        expected = c.digest(prep) if key == 'prepare' else sha
        require(c.digest(sent) == c.digest(read(local)))
        checks.check_submission(sent, key, expected, plan['profile']['modal'])
        owner = sent['ownership']
        stores.add((owner['volume_id'], owner['registry_id'], owner['volume_backend_version']))
        call = sent['call_id']
        require(len(stores) == 1 and call not in calls)
        calls.add(call)
        if key == action:
            require(done is None)
            selected = call
            continue
        require(done['status'] == 'completed' and done['action'] == key
                and done['call_id'] == call and done['plan_sha256'] == expected)
        checks.check_cpu_receipt(prep if key == 'prepare' else plan, key, done)
        if key == 'prepare':
            require(c.digest(done['result']) == c.digest(plan['assets']))
        else:
            require(done['result']['status'] == 'passed' and done['result']['plan_sha256'] == sha)
    if action == 'launch':
        check_launch(plan, report, selected, calls)
    else:
        require(report['index'] is None)
    return selected


def operation(session, action, expected, snapshot, errors):
    require(session.is_dir() and session.resolve() == session)
    profile = read(session/'profile.json')
    prep = read(session/'preparation-plan.json')
    training = read(session/'training-plan.json') if action != 'prepare' else None
    checks.validate_plans(profile, prep, training)
    plan = prep if training is None else training
    sha = c.digest(plan)
    if expected is None:
        require(snapshot is None and errors is None)
        return sha
    require(sha == expected and os.environ.get('MODAL_PROFILE') == profile['modal']['profile'])
    if snapshot is None:
        require(errors is None)
        return ''
    for path, prefix in ((snapshot, 'diagnosis-'), (errors, 'diagnostic-errors-')):
        require(path.parent == session and path.name.startswith(prefix) and present(path))
    require(errors.stat().st_size == 0)
    fingerprint = c.file_hash(snapshot)
    call = eligible_call(session, action, prep, plan, read(snapshot))
    require(c.file_hash(snapshot) == fingerprint)
    binding = [str(session), session.stat().st_ino, action, sha, str(snapshot), fingerprint, str(errors)]
    return call + ' ' + c.digest(binding)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--session', required=True)
    parser.add_argument('--action', choices=RECEIPTS)
    parser.add_argument('--expected')
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--errors', type=Path)
    args = parser.parse_args()
    try:
        require(args.session)
        session = Path(args.session)
        if args.action is None:
            require(args.expected is None and args.snapshot is None and args.errors is None)
            print(restore(session))
        else:
            print(operation(session, args.action, args.expected, args.snapshot, args.errors))
    except checks.CheckoutMismatch as exc:
        sys.exit(str(exc))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError):
        if args.snapshot is not None:
            sys.exit('No stop selection. Keep the report and reconcile receipts and calls with the owner.')
        sys.exit('Check the original folder, profile, plans, Modal selection and clean checkout. Keep all files.')


if __name__ == '__main__':
    main()
