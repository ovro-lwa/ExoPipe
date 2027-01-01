#!/usr/bin/env python3
"""A fake Phase 1 subband (on a CPU or a GPU), plan of the GPU route, wideband step and Phase 2 for tests/test_drive_front.py and
test_drive_front_gpu.py (the driver's front end, core/front.py): records only, no data. Called as the front end's programs
(front.PHASE1_PROGRAM, PLAN_PROGRAM, ENGINE_PROGRAM, WIDEBAND_PROGRAM, PHASE2_PROGRAM):

    python tests/front_fake_phase.py phase1 --subband 18MHz --lst_label 07h --hour_date 2026-01-03 --run_label Run_X ...
    python tests/front_fake_phase.py plan --lst 07h --date 2026-01-03 --run_label Run_X --out <plan root> --subbands 18MHz ...
    python tests/front_fake_phase.py engine --night <night_plan.json> --subband 18MHz --out <Phase 1 root> ...
    python tests/front_fake_phase.py wideband --run_dir <Phase 1 root>/07h/2026-01-03/Run_X --defer_email
    python tests/front_fake_phase.py phase2 --lst 07h --date 2026-01-03 --run_label Science_X --defer_email ...

It reads its roots from the environment the front end sets (EXOPIPE_PHASE1_ROOT, EXOPIPE_PHASE2_ROOT,
EXOPIPE_PHASE2_WORK_ROOT, EXOPIPE_JUPITER_ROOT, EXOPIPE_RAW_ROOT, EXOPIPE_PHASE1_SETTINGS) and does what the plan says for
this call. The plan: env FRONT_FAKE_PLAN, a JSON file {stage: [outcome of attempt 1, of attempt 2, ...]} (stage: plan,
p1.<subband>, wb, p2; the last outcome repeats; absent: 'done'). Outcomes:
  done      phase1: ATTEMPT.json and COMPLETED.json (one attempt id) and an image in the archive subband directory, exit 0;
            wideband: QA/refused_subbands.csv, missing_subbands.csv, wideband_not_formed.csv (the bands with a refused
            member) as post_process_science writes them, and with --defer_email its report QA/wideband_email_deferred.json,
            exit 0; phase2: <Phase 2 work root>/<lst>/<date>/<label>/QA/email_deferred.json naming the hour and a few
            products (a nested file, a link), exit 0
  refuse    phase1: REFUSED.json (step, reason, time, kind 'gate') in the archive subband directory, exit 3; wideband: exit 3
  refuse_error  phase1: REFUSED.json of kind 'error' (an unexpected exception), exit 3
  fail      exit 1 (phase1: ATTEMPT.json written, no COMPLETED.json)
  without   phase2: done, but without the subbands of --imaged_only, which only the real log would say
  hollow    exit 0 and no record of this attempt (phase1: ATTEMPT.json only; wideband: nothing; phase2: nothing)
  missing   wideband: as done, with 82MHz named in missing_subbands.csv
  extraband wideband: as done, with Green named in wideband_not_formed.csv
  wait      engine: exit 75, nothing written (no GPU was free)
  hang      engine: runs until it is stopped
A plan's outcomes: done, partial (18MHz left out), refuse (every subband refused, exit 3), fewer (one subband not named), hollow,
fail, lie (exit 0 with every subband refused), unread (exit 75, the reason in waiting.json). An engine's: those of phase1; a subband that the plan leaves out refuses.
Each call appends one JSON line to calls.jsonl beside the plan: the stage, the attempt, the outcome, argv and the roots.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def _wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.part', 'w') as f:
        json.dump(obj, f)
    os.replace(path + '.part', path)


def main():
    kind = sys.argv[1]
    p = argparse.ArgumentParser()
    for a in ('--subband', '--lst_label', '--hour_date', '--run_label', '--bp_table', '--cal_record', '--xy_table', '--run_dir', '--lst',
              '--date', '--phase1_wait_max', '--night', '--out', '--work_root', '--gpu_wait_s'):
        p.add_argument(a)
    p.add_argument('--subbands', nargs='+')
    p.add_argument('--imaged_only', nargs='+', default=[])
    p.add_argument('--defer_email', action='store_true')
    args, rest = p.parse_known_args(sys.argv[2:])
    plan_path = os.environ['FRONT_FAKE_PLAN']
    plan = json.load(open(plan_path)) if os.path.exists(plan_path) else {}
    stage = {'plan': 'plan', 'wideband': 'wb', 'phase2': 'p2'}.get(kind, f'p1.{args.subband}')
    d = os.path.dirname(plan_path)
    calls = os.path.join(d, 'calls.jsonl')
    n = sum(1 for l in open(calls) if json.loads(l)['stage'] == stage) if os.path.exists(calls) else 0
    seq = plan.get(stage) or ['done']
    outcome = seq[min(n, len(seq) - 1)]
    roots = {k: os.environ.get(f'EXOPIPE_{k.upper()}_ROOT') for k in ('phase1', 'phase2', 'phase2_work', 'jupiter', 'raw')}
    settings = json.loads(os.environ['EXOPIPE_PHASE1_SETTINGS']) if os.environ.get('EXOPIPE_PHASE1_SETTINGS') else None
    with open(calls, 'a') as f:
        f.write(json.dumps({'stage': stage, 'attempt': n + 1, 'outcome': outcome, 'argv': sys.argv[1:], 'roots': roots,
                            'settings': settings,
                            'rest': rest, 'casalog': os.environ.get('CASALOGFILE'),
                            'env': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                                   'FULLBAND_WORKERS', 'CUDA_VISIBLE_DEVICES')},
                            'pythonpath0': (os.environ.get('PYTHONPATH') or '').split(os.pathsep)[0]}) + '\n')
    from exopipe.common import exclusions as ex
    if kind == 'plan':
        if outcome in ('fail', 'hollow'):
            return 1 if outcome == 'fail' else 0
        if outcome == 'unread':
            _wjson(os.path.join(args.out, args.lst, args.date, args.run_label, 'waiting.json'), {'reason': 'the raw data cannot be read (fake)'})
            return os.EX_TEMPFAIL
        out = {'partial': args.subbands[:1], 'refuse': args.subbands, 'lie': args.subbands}.get(outcome, [])
        rows = {sb: {'status': 'refused', 'reason': 'the table has no solutions (fake)'} if sb in out else {'status': 'planned'}
                for sb in args.subbands[outcome == 'fewer':]}
        _wjson(os.path.join(args.out, args.lst, args.date, args.run_label, 'night_plan.json'),
               dict({'subbands': {sb: dict(r, **({'cross_talk': plan['cross_talk'][sb]} if sb in plan.get('cross_talk', ()) else {})) for sb, r in rows.items()}},
                    **({'xy_calibration': plan['xy']} if plan.get('xy') else {})))
        return ex.REFUSED_EXIT_CODE if outcome == 'refuse' else 0
    if kind == 'engine':
        args.lst_label, args.hour_date, args.run_label = args.night.split(os.sep)[-4:-1]
        if outcome == 'hang':
            time.sleep(120)
        if outcome in ('wait', 'wait_memory'):
            if outcome == 'wait_memory':                                         # as engine_step.run_attempt leaves it
                from exopipe.phase1 import engine_step
                att = f'{args.subband}-{time.time():.6f}'
                _wjson(os.path.join(roots['phase1'], args.lst_label, args.hour_date, args.run_label, args.subband, ex.ATTEMPT_RECORD), {'attempt_id': att})
                _wjson(os.path.join(engine_step.attempts_folder(roots['phase1'], args.lst_label, args.hour_date, args.run_label, args.subband), att,
                                    engine_step.RUN_RECORD), {'error': 'NodeBusy: a memory bank had less than 4 GiB free: 100.00, 3.90'})
            return os.EX_TEMPFAIL
        with open(args.night) as f:
            if json.load(f)['subbands'][args.subband]['status'] != 'planned':
                outcome = 'refuse'
    if kind in ('phase1', 'engine'):
        sb_dir = os.path.join(roots['phase1'], args.lst_label, args.hour_date, args.run_label, args.subband)
        att = f'{args.subband}-{time.time():.6f}'
        if outcome in ('refuse', 'refuse_error'):
            k = 'gate' if outcome == 'refuse' else 'error'
            _wjson(os.path.join(sb_dir, ex.REFUSAL_RECORD), {'step': 'setup', 'reason': f'antenna lookup failed (fake {k})',
                                                              'kind': k, 'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ')})
            return ex.REFUSED_EXIT_CODE
        _wjson(os.path.join(sb_dir, ex.ATTEMPT_RECORD), {'attempt_id': att})
        if outcome == 'fail':
            return 1
        if outcome == 'hollow':
            return 0
        img = os.path.join(sb_dir, 'I', 'deep', 'fake.fits')
        os.makedirs(os.path.dirname(img), exist_ok=True)
        open(img, 'w').close()
        _wjson(os.path.join(sb_dir, ex.COMPLETED_RECORD), {'attempt_id': att})
        return 0
    if kind == 'wideband':
        if outcome in ('refuse', 'fail', 'hollow'):
            return {'refuse': ex.REFUSED_EXIT_CODE, 'fail': 1, 'hollow': 0}[outcome]
        dirs = {os.path.basename(x): x for x in glob.glob(os.path.join(args.run_dir, '*MHz'))}
        refused = ex.phase1_refused_subbands(dirs)
        missing = {'82MHz': 'no Phase 1 directory (fake)'} if outcome == 'missing' else {}
        os.makedirs(os.path.join(args.run_dir, 'QA'), exist_ok=True)
        for name, rows in (('refused_subbands.csv', refused), ('missing_subbands.csv', missing)):
            with open(os.path.join(args.run_dir, 'QA', name), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['subband', 'reason', 'bands_not_formed'])
                for sb in sorted(rows):
                    w.writerow([sb, rows[sb], ''])
        bands = sorted(ex.wideband_bands_not_formed(set(refused) | set(missing)) | ({'Green'} if outcome == 'extraband'
                                                                                     else set()))
        ex.write_wideband_not_formed(os.path.join(args.run_dir, 'QA', 'wideband_not_formed.csv'),
                                     [(b, 'all', 'a member refused (fake)') for b in bands])
        if args.defer_email:
            _wjson(os.path.join(args.run_dir, 'QA', 'wideband_email_deferred.json'), {'subject': 'fake', 'html': ''})
        return 0
    # phase2: reads Phase 1 where the root rule puts it (the latest Run_* per subband, as phase2_controller does)
    if outcome in ('fail', 'hollow'):
        return 1 if outcome == 'fail' else 0
    runs = sorted(glob.glob(os.path.join(roots['phase1'], args.lst, args.date, 'Run_*')))
    if not runs:
        print(f'fake phase2: no Phase 1 run under {roots["phase1"]}/{args.lst}/{args.date}', flush=True)
        return 1
    run_dir = os.path.join(roots['phase2_work'], args.lst, args.date, args.run_label)
    _wjson(os.path.join(run_dir, 'QA', 'email_deferred.json'),
           {'run_command': ' '.join(sys.argv), 'run_duration': 1.0, 'lst': args.lst, 'date': args.date,
            'phase1_runs': runs})
    os.makedirs(os.path.join(run_dir, 'Red', 'I'), exist_ok=True)
    with open(os.path.join(run_dir, 'Red', 'I', 'fake.fits'), 'wb') as f:
        f.write(os.urandom(4096))
    os.symlink('fake.fits', os.path.join(run_dir, 'Red', 'I', 'latest.fits'))
    for sb in args.imaged_only:                                             # taken when complete, unless 'without'
        if outcome != 'without' and os.path.isfile(os.path.join(runs[-1], sb, ex.COMPLETED_RECORD)):
            for s in 'IV':
                os.makedirs(os.path.join(run_dir, sb, s, 'deep'))
                with open(os.path.join(run_dir, sb, s, 'deep', f'{sb}-{s}-Taper-3591s-Robust-0-fake-image.fits'), 'wb') as f:
                    f.write(os.urandom(4096))
            open(os.path.join(run_dir, sb, f'photometry_{sb}.csv'), 'w').close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
