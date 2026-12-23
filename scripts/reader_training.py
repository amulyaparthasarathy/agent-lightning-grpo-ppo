#!/usr/bin/env python3
"""Reader-owned task workflow. plan/validate are strictly offline."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import reader_contract as c, reader_assets as assets, matched_supervisor as s


def account(modal, profile):
    """A local profile name is never accepted as proof of remote ownership."""
    if os.environ.get('MODAL_PROFILE') != profile['modal']['profile']:
        raise ValueError('Select the explicit Modal profile from this configuration')
    workspace = modal.Workspace.from_context().hydrate()
    if workspace.name != profile['modal']['workspace']:
        raise ValueError('Authenticated workspace differs; no resource operation attempted')
    return {'workspace': workspace.name, 'verified_at': time.time(), 'method': 'Workspace.from_context().hydrate()'}


def handles(modal, profile):
    p = profile['modal']
    volume = modal.Volume.from_name(p['volume'], environment_name=p['environment'], create_if_missing=False).hydrate()
    registry = modal.Dict.from_name(p['registry'], environment_name=p['environment'], create_if_missing=False).hydrate()
    modal.Secret.from_name(p['secret'], environment_name=p['environment'], required_keys=['HF_TOKEN', 'WANDB_API_KEY']).hydrate()
    return registry, volume


def submit(plan, action, registry, spawn, out, ownership):
    """Persist intent before spawn. Lost acknowledgement remains unknown, never retried."""
    if out.exists():
        raise ValueError('Submission receipt exists; inspect it instead of resubmitting')
    key = action+':'+plan['root']
    row = {'status': 'unknown', 'action': action, 'plan_sha256': c.digest(plan), 'ownership': ownership,
           'time': time.time(), 'call_id': None, 'automatic_retry': False}
    if not registry.put('submission:'+key, row, skip_if_exists=True):
        raise ValueError('Durable submission reservation exists; outcome may be unknown')
    assets.write_new(out, row)
    try:
        submission = spawn()
        row.update(status='submitted', **(submission if isinstance(submission, dict) else {'call_id': submission}))
        registry.put('submission:'+key, row)
    except BaseException as exc:
        row['error_type'] = type(exc).__name__  # never copy credential-bearing provider errors
        try:
            registry.put('submission:'+key, row)
        except Exception:
            pass
        raise
    finally:
        # Replace only the receipt just exclusively created by this invocation.
        out.write_text(json.dumps(row, indent=2)+'\n')
    return row


def cancel_owned(plan, registry, cancel, read=None):
    sha = c.digest(plan)
    calls = set()
    # Preparation uses an earlier plan without assets: cancel it with that exact plan.
    for action in ('prepare', 'preflight', 'launch'):
        for prefix in ('submission:', 'entered:'):
            row = registry.get(prefix+action+':'+plan['root']) or {}
            if row.get('plan_sha256') == sha and row.get('call_id'):
                calls.add(row['call_id'])
    index = registry.get('index:'+s.key(plan))
    if index:
        if index['plan'] != plan:
            raise ValueError('Remote supervisor identity differs')
        if index.get('volume_index'):
            index = read(plan['root']+'/supervisor/index.json')
            if index['plan'] != plan:
                raise ValueError('Unowned supervisor journal')
        calls.update(s.owned_calls(index))
        if index.get('owner', {}).get('plan_sha256') == sha:
            calls.add(index['owner']['call_id'])
    for job in plan['jobs']:
        for stage in job['stages']:
            row = registry.get('stage:'+sha+':'+stage['wandb']['id']) or {}
            if row.get('call_id'):
                calls.add(row['call_id'])
    if any(not isinstance(x, str) or not x.startswith('fc-') for x in calls):
        raise ValueError('Invalid owned call ID')
    registry.put('stop:reader:'+sha, {'plan_sha256': sha, 'time': time.time()})
    training = registry.get('submission:launch:'+plan['root']) or {}
    if index or training.get('plan_sha256') == sha:
        registry.put('stop:'+s.key(plan), {'plan_sha256': sha, 'time': time.time()})
    errors = []
    for call in sorted(calls):
        try:
            cancel(call)
        except Exception as exc:
            errors.append({'call_id': call, 'error_type': type(exc).__name__})
    return {'status': 'cancellation_requested', 'owned_calls': sorted(calls), 'errors': errors,
            'unknown_submissions': 'Reservation retained; no call ID is not proof of no work'}


def status(plan, registry, read):
    report = {'plan_sha256': c.digest(plan), 'evidence_complete': False, 'operations': {}}
    for action in ('prepare', 'preflight', 'launch'):
        key = action+':'+plan['root']
        report['operations'][action] = {'submission': registry.get('submission:'+key), 'result': registry.get('result:'+key)}
    index = registry.get('index:'+s.key(plan))
    if index and index.get('volume_index'):
        index = read(plan['root']+'/supervisor/index.json')
    report['index'] = index
    if index:
        try:
            from experiment.reader_evidence import validate_collection
            report.update(validate_collection(plan, index, read))
        except (ValueError, KeyError, OSError, TypeError) as exc:
            report['incomplete_reason'] = type(exc).__name__+': '+str(exc)
    return report


def collect(plan, volume, out, report):
    out.mkdir(parents=True, exist_ok=False)
    size, errors = 0, []
    ceiling = plan['profile']['bounds']['collection_gib']*1024**3
    for entry in volume.iterdir(plan['root'], recursive=True):
        relative = Path(entry.path.lstrip('/'))
        if '..' in relative.parts or not relative.is_relative_to(plan['root']):
            raise ValueError('Volume returned an unowned path')
        if relative.suffix not in ('.json', '.jsonl', '.log', '.txt') or 'temporary' in relative.parts:
            continue
        if size+getattr(entry, 'size', 0) > ceiling:
            raise ValueError('Collection ceiling reached; partial evidence retained')
        dest = out/relative.relative_to(plan['root'])
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with dest.open('xb') as f:
                for chunk in volume.read_file(entry.path):
                    size += len(chunk)
                    if size > ceiling:
                        raise ValueError('Collection ceiling reached')
                    f.write(chunk)
        except Exception as exc:
            errors.append({'path': str(relative), 'error_type': type(exc).__name__})
    if report.get('index') and plan.get('phase') in (c.modes.CALIBRATION, c.modes.RECOVERY_LEARNING, c.modes.STUDY):
        # Calibration admission needs the traces and audit events just collected. Review
        # again from the local copy; this is the same definition `task_local.py report` uses.
        from experiment.reader_evidence import validate_collection, local_reader
        try:
            reviewed = validate_collection(plan, report['index'], local_reader(plan, out), local=out)
            report.pop('incomplete_reason', None)
            report.update(reviewed)
        except Exception as exc:
            # The download and the index are kept; an unreviewable collection is simply not complete.
            report.update(evidence_complete=False, incomplete_reason='Collected evidence could not be reviewed: '
                          + type(exc).__name__ + ': ' + str(exc))
    report.update(collected_bytes=size, collection_errors=errors)
    report['evidence_complete'] = report['evidence_complete'] and not errors
    assets.write_new(out/'collection.json', report)


def require_new_receipt(path, message='Execution requires a new --out submission receipt'):
    if path is not None:
        try:
            path.lstat()  # A dangling link also occupies the receipt path.
        except FileNotFoundError:
            return
    raise ValueError(message)


def online(args, plan, profile):
    if profile['fixture']:
        raise ValueError('Synthetic fixture cannot cross the online boundary')
    if args.command in ('setup', 'prepare', 'preflight', 'launch'):
        c.validate_current(plan, profile, training=args.command in ('preflight', 'launch'))
    attempt = None
    if args.command == 'launch':
        require_new_receipt(args.out)
        # One workshop session per directory. Other callers use custom receipt layouts.
        if args.out.name == 'training-submission.json':
            attempt = args.out.with_name('launch-attempt.json')
            require_new_receipt(attempt, 'Existing launch-attempt.json. Reconcile in Unit 8. Do not relaunch.')
    import modal  # Explicit online boundary; app import happens much later.
    binding = profile['modal']
    if args.command == 'setup':
        ownership = account(modal, profile)
        c.validate_current(plan, profile)
        # No Secret creation or credential reads. The owner configures the named Secret normally.
        modal.Secret.from_name(binding['secret'], environment_name=binding['environment'], required_keys=['HF_TOKEN', 'WANDB_API_KEY']).hydrate()
        modal.Volume.objects.create(binding['volume'], version=2, environment_name=binding['environment'], allow_existing=False)
        modal.Dict.objects.create(binding['registry'], environment_name=binding['environment'], allow_existing=False)
        return {'status': 'resources_created', 'ownership': ownership, 'secret': 'existing handle verified'}
    # Only the read-only checks below can give a confirmed pre-reservation failure.
    check = 'Check your Modal login, profile and workspace'
    try:
        ownership = account(modal, profile)
        check = 'Check access to the Modal Volume, Dict and Secret'
        registry, volume = handles(modal, profile)
        ownership.update(environment=binding['environment'], volume_id=volume.object_id,
                         registry_id=registry.object_id, volume_backend_version=volume._get_metadata().version)
        def read(name):
            return json.loads(b''.join(volume.read_file(name)))
        if args.command in ('prepare', 'preflight', 'launch'):
            check = 'Check your checkout, plan and submission receipt path'
            c.validate_current(plan, profile, training=args.command in ('preflight', 'launch'))
            require_new_receipt(args.out)
        if args.command == 'launch':
            check = 'Check the saved CPU preflight against your training plan'
            preflight = registry.get('result:preflight:'+plan['root']) or {}
            if (preflight.get('status') != 'completed' or preflight.get('plan_sha256') != c.digest(plan)
                    or preflight.get('result', {}).get('status') != 'passed'
                    or read(plan['root']+'/preflight/receipt.json') != preflight):
                raise ValueError('Requires durable same-plan CPU preflight; first qualification needs no prior qualification')
    except Exception as exc:
        if attempt is None:
            raise
        # Modal also defines its own connection and timeout errors. Use their
        # names only for the hint. Raw provider messages can contain private details.
        kind = type(exc).__name__
        if isinstance(exc, (ConnectionError, TimeoutError)) or kind in ('ConnectionError', 'TimeoutError'):
            check = 'Check your network connection and Modal availability'
        raise ValueError(f'{check} ({kind}).\n'
                         'This command stopped before requesting a reservation. See Unit 8.') from None
    if args.command == 'stop-owned':
        return cancel_owned(plan, registry, lambda call: modal.FunctionCall.from_id(call).cancel(terminate_containers=True), read)
    if args.command in ('status', 'collect'):
        report = status(plan, registry, read)
        if args.command == 'collect':
            if args.out is None:
                raise ValueError('collect requires a fresh --out directory')
            if plan['phase'] == c.modes.STUDY:
                from scripts.study_billing import snapshot
                report['billing'] = snapshot(modal.Workspace.from_context(),plan,report['operations'],
                                             volume.object_id,registry.object_id)
            collect(plan, volume, args.out, report)
        return report
    if args.command == 'launch':
        reservation = {'plan_sha256': c.digest(plan)}
        if attempt is not None:
            # Exclusive create immediately before the first remote write. A lost
            # reply can leave a reservation even without a submission receipt.
            assets.write_new(attempt, reservation)
        if not registry.put('qualification-allocation', reservation, skip_if_exists=True):
            raise ValueError('Registry qualification allocation already reserved; no blind retries')
    elif args.command == 'prepare':
        if plan['assets'] is not None:
            raise ValueError('Preparation needs the preparation-only plan, without assets')
        if not registry.put('asset-allocation', {'plan_sha256': c.digest(plan), 'paths': profile['paths']}, skip_if_exists=True):
            raise ValueError('Asset paths already reserved; inspect partial preparation')
    if registry.get('stop:reader:'+c.digest(plan)):
        raise ValueError('Attempt stopped; cannot restart')
    # Full inventory rejects ambiguous preexisting outputs before image resolution/submission.
    existing = [x.path.lstrip('/') for x in volume.iterdir('/', recursive=True)]
    targets = ([profile['paths'][k] for k in ('model', 'data', 'staging')] if args.command == 'prepare'
               else [j['output_root'] for j in plan['jobs']] if args.command == 'launch'
               else [plan['root']+'/preflight'])
    if any(n == t or n.startswith(t+'/') for n in existing for t in targets):
        raise ValueError('Remote path collision; preserve existing evidence and choose a fresh allocation')
    os.environ['AGL_READER_PROFILE'] = json.dumps(profile)
    def spawn():
        import reader_app
        with modal.enable_output(), reader_app.app.run(detach=True, environment_name=binding['environment']):
            image_id = reader_app.image.object_id
            if args.command == 'launch':
                call = reader_app.supervise.with_options(timeout=plan['bounds']['supervisor_seconds']).spawn(plan, image_id=image_id)
            else:
                limit = profile['bounds']['preparation_seconds' if args.command == 'prepare' else 'preflight_seconds']
                call = reader_app.cpu_action.with_options(timeout=limit).spawn(plan, args.command, c.dispatch_deadline(limit, time.time()), image_id=image_id)
            return {'call_id': call.object_id, 'image_id': image_id, 'app_id': reader_app.app.app_id}
    return submit(plan, args.command, registry, spawn, args.out, ownership)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'validate', 'setup', 'prepare', 'preflight', 'launch', 'status', 'collect', 'stop-owned'))
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    profile = assets.read(args.profile)
    c.validate_profile(profile)
    if args.command == 'plan':
        if not args.out or args.plan:
            raise ValueError('plan requires new --out, not --plan')
        plan = c.make_plan(profile, c.source_identity(clean=True), assets.read(args.assets) if args.assets else None)
        output = args.out.resolve()
        if output.is_relative_to(c.ROOT):
            import subprocess
            if subprocess.run(['git', '-C', str(c.ROOT), 'check-ignore', '-q', str(output)], capture_output=True).returncode:
                raise ValueError('Source-bound plans must be written to ignored output paths, e.g. outputs/phase3/plan.json')
        assets.write_new(args.out, plan)
    else:
        if not args.plan or args.assets:
            raise ValueError('Command requires --plan; --assets is only accepted by plan')
        plan = assets.read(args.plan)
    c.validate(plan)
    if profile != plan['profile']:
        raise ValueError('Configuration changed; regenerate plan')
    if args.command in ('plan', 'validate'):
        current = c.source_identity()
        if plan['source'] != current:
            raise ValueError('Stale source; regenerate plan')
        result = {'valid': True, 'offline': True, 'plan_sha256': c.digest(plan),
                  'configuration_sha256': plan['configuration_sha256'], 'source_sha256': c.digest(plan['source']),
                  'training_admissible': plan['training_admissible'], 'source_clean': not current['dirty'],
                  'ownership': 'UNVERIFIED', 'availability': 'UNVERIFIED',
                  'assets': 'manifest-bound; actual bytes must pass remote preflight' if plan['assets'] else 'not acquired/verified'}
    else:
        result = online(args, plan, profile)
    print(json.dumps(result, indent=2))
    return 0 if args.command not in ('status', 'collect') or result['evidence_complete'] else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(2)
