"""Read both Unit 7 analyses from an existing calculator download, offline."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import reader_contract as c, reader_source
from scripts import reader_analysis, reader_inspect as checks


# Match reader_source.identity's tracked file selection. A test compares both
# implementations on HEAD and checks the December 13 public inventory digest.
SOURCE_SUFFIXES = {'.py', '.sh', '.json', '.jinja', '.txt', '.toml', '.lock', '.md', '.yaml', '.yml'}

# The only reviewed difference is matched_holdout.py's separate 256-case audit.
# Pin both entire inventories. Future runtime changes need a new review.
DECEMBER_RUNTIME = '7fee083d58f9875285906c8510479b904f7c458a49db122637c2719e0d8353d3'
REVIEWED_RUNTIME = 'bec87d7db240eeeff9965e6fc49d4ebd284051c42b53a8e32bbf06f8cca8be75'


class ArchiveError(ValueError):
    """Only fixed messages are safe to print on failure."""


def git(*args, data=b''):
    # Read raw bytes without alternate Git views, automatic object downloads,
    # index refreshes or credentials. Never run code from the saved revision.
    env = dict(PATH=os.environ['PATH'], GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1',
               GIT_NO_REPLACE_OBJECTS='1', GIT_GRAFT_FILE=os.devnull, GIT_TERMINAL_PROMPT='0',
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1')
    result = subprocess.run(['git', '--no-optional-locks', '-c', 'core.commitGraph=false',
                             '-c', 'core.fsmonitor=false', '-C', str(c.ROOT), *args],
                            input=data, capture_output=True, env=env)
    if result.returncode:
        raise ArchiveError('Cannot verify the saved revision in local Git history. Use a full clone containing it.')
    return result.stdout


def source_at(commit, origin):
    """Reconstruct the recorded file and package hashes independently of the plan."""
    checks.require(re.fullmatch('[a-f0-9]{40}', commit) and git('cat-file', '-t', commit) == b'commit\n')
    objects = {}
    for row in git('ls-tree', '-rz', '--full-tree', commit).split(b'\0'):
        if row:
            meta, raw = row.split(b'\t', 1)
            mode, kind, oid = meta.split()
            name = reader_source.safe_path(raw.decode())
            checks.require(mode in (b'100644', b'100755') and kind == b'blob')
            if Path(name).suffix in SOURCE_SUFFIXES:
                objects[name] = oid
    stream = io.BytesIO(git('cat-file', '--batch', data=b''.join(oid+b'\n' for oid in objects.values())))
    files, names = {}, []
    for name, expected in objects.items():
        oid, kind, size = stream.readline().split()
        checks.require(oid == expected and kind == b'blob')
        raw = stream.read(int(size))
        checks.require(stream.read(1) == b'\n')
        files[name] = hashlib.sha256(raw).hexdigest()
        if name == reader_source.INVENTORY:
            names = json.loads(raw)
    checks.require(reader_source.INVENTORY in files and names == sorted(set(names))
                   and reader_source.INVENTORY in names)
    return dict(commit=commit, dirty=False, repository=origin, baseline=reader_source.BASELINE,
                files=files, runtime_files={name: files[name] for name in names})


def verify_source(saved):
    origin = reader_source.repository(git('remote', 'get-url', 'origin').decode().strip())
    if origin != saved['repository']:
        raise ArchiveError('Use a checkout with the original Git origin.')
    if git('status', '--porcelain', '--untracked-files=all'):
        raise ArchiveError('Preserve your edits and run the archive check from a clean checkout.')
    head = git('rev-parse', 'HEAD').decode().strip()
    commit = saved['commit']
    checks.require(re.fullmatch('[a-f0-9]{40}', commit))
    git('merge-base', '--is-ancestor', reader_source.BASELINE['commit'], commit)
    git('merge-base', '--is-ancestor', commit, head)
    if source_at(commit, origin) != saved:
        raise ArchiveError('The saved source inventory disagrees with its Git commit.')
    current = source_at(head, origin)
    checks.require({'scripts/reader_archive.py', 'scripts/reader_analysis.py', 'scripts/reader_inspect.py'}
                   <= current['files'].keys())
    for name, digest in current['files'].items():
        path = c.ROOT/name
        checks.require(path.is_file() and path.resolve() == path and c.file_hash(path) == digest)
    runtimes = c.digest(saved['runtime_files']), c.digest(current['runtime_files'])
    if runtimes[0] != runtimes[1] and runtimes != (DECEMBER_RUNTIME, REVIEWED_RUNTIME):
        raise ArchiveError('This runtime difference has not been reviewed.')
    return head


def analyze(folder, fingerprint):
    with reader_analysis.checking('Session', 'original directory, profile and both plans'):
        profile, prep, plan = checks.session_files(folder.parent, folder)
    if c.digest(plan) != fingerprint:
        raise ArchiveError('Training plan differs from the fingerprint you supplied. Check your run notes.')
    with reader_analysis.checking('Plans', 'calculator profile, preparation plan and bound training plan'):
        c.validate(prep)
        c.validate(plan)
        checks.require(profile['task'] == 'calculator-v1' and not profile['fixture'] and plan['training_admissible'])
        checks.require(c.digest(profile) == plan['configuration_sha256'])
        checks.require(c.digest(prep) == c.digest(c.make_plan(profile, plan['source'])))
    head = verify_source(plan['source'])
    with reader_analysis.checking('Submissions', 'the three original local receipts'):
        local = checks.submissions(folder.parent, prep, plan)
    with reader_analysis.checking('Download', 'transfer, worker and supervisor records'):
        result = checks.check_download(folder, plan, prep, local, fresh=False)
    if result:
        return result
    # Hold both reports until even the last evaluation question has passed.
    updates = reader_analysis.updates(plan, folder)
    cases = reader_analysis.cases(plan, folder)
    print('Archive analysis only. No session restored.',
          'Run commit: '+plan['source']['commit'], 'Analysis commit: '+head,
          'Training plan: '+fingerprint, *updates, *cases, sep='\n')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--folder', help='original collection directory')
    parser.add_argument('--plan-sha256', help='training plan fingerprint from your run notes')
    args = parser.parse_args()
    try:
        folder = input('Exact collection directory: ') if args.folder is None else args.folder
        saved = input('Verified training plan: ') if args.plan_sha256 is None else args.plan_sha256
        if not folder or not re.fullmatch('[a-f0-9]{64}', saved):
            raise ArchiveError('Supply the collection directory and the full training plan fingerprint from Unit 5.')
        return analyze(Path(folder), saved)
    except (ArchiveError, reader_analysis.AnalysisError) as exc:
        sys.exit(f'Archive check failed. {exc} Keep the files.')
    except (EOFError, OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError):
        sys.exit('Archive check failed. Keep the original session, receipts and download. See Unit 7.')


if __name__ == '__main__':
    sys.exit(main())
