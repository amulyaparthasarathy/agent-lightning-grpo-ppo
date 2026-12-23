"""Unit 3 calculator profile and preparation plan. Local files only."""
import argparse
from json import JSONDecodeError
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import reader_contract as c
from scripts.reader_inspect import CheckoutMismatch, read, require, validate_plans
from scripts.reader_recovery import present


def read_allocation(path):
    try:
        return read(path)
    except JSONDecodeError as exc:
        sys.exit(f'Invalid JSON in {path.name} at line {exc.lineno}, column {exc.colno}.')


def describe(plan):
    """Bash captures only the validated profile label on stdout."""
    profile, bounds = plan['profile'], plan['bounds']
    lines = ['Selected profile.json and preparation-plan.json', 'profile.fixture false assets null']
    for group in ('modal', 'wandb', 'paths'):
        lines.extend(f'{group}.{key} {value}' for key, value in profile[group].items())
    lines.append('root ' + plan['root'])
    for job in plan['jobs']:
        lines.append(f'{job["algorithm"]} {job["steps"]} updates')
        lines.append(', '.join(stage['name'] for stage in job['stages']))
    lines.extend([f'GPU seconds {bounds["max_gpu_seconds"]}',
                  f'Supervisor seconds {bounds["supervisor_seconds"]}',
                  f'Training ${bounds["budget_usd"]}', f'Total ${profile["bounds"]["total_budget_usd"]}'])
    print(*lines, sep='\n', file=sys.stderr)
    print(profile['modal']['profile'])


def check(session, mode):
    require(session.is_dir() and session.absolute() == session.resolve(strict=True))
    draft = session/'profile.json'
    plan = session/'preparation-plan.json'
    # Even an incomplete record can mean work has already started.
    for entry in session.iterdir():
        if (entry.name in ('training-plan.json', 'launch-attempt.json')
                or entry.name.endswith('-submission.json')
                or entry.name.startswith(('prepare-status-', 'preflight-status-', 'status-', '.collect-',
                                          'diagnosis-', 'diagnostic-errors-'))
                or (not entry.is_symlink() and entry.is_dir() and present(entry/'collection.json'))):
            sys.exit('Possible existing operation. Keep the original files and reconcile in Unit 8.')
    saved = present(plan)
    if saved and not present(draft):
        sys.exit('Recover the original profile for the saved plan in Unit 8.')
    if mode == 'initialize':
        if present(draft):
            require(draft.stat().st_nlink == 1)  # Editing a hard link could change the template.
            print('Keeping', draft)
        else:
            template = c.ROOT/'examples/reader-profile.synthetic.json'
            require(c.digest(read(session/'practice-profile.json')) == c.digest(read(template)))
            with draft.open('xb') as new:
                new.write(template.read_bytes())
            print('Created', draft)
        return

    profile = read_allocation(draft)
    if profile.get('fixture') is not False or profile.get('task') != 'calculator-v1':
        sys.exit('Review the calculator destinations and funding before setting fixture to false.')
    try:
        c.validate_profile(profile)
    except ValueError as exc:
        sys.exit(f'Check profile.json: {exc}')
    if not saved:
        require(mode == 'check')
        print('create')
        return
    prep = read_allocation(plan)
    validate_plans(profile, prep)
    if mode == 'check':
        print('validate')
    else:
        describe(prep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'check', 'review'))
    parser.add_argument('--session', required=True, type=Path)
    args = parser.parse_args()
    try:
        check(args.session, args.mode)
    except CheckoutMismatch as exc:
        sys.exit(str(exc))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError):
        sys.exit('Check the session folder, profile and saved plan. Keep existing files. See Units 3 and 8.')


if __name__ == '__main__':
    main()
