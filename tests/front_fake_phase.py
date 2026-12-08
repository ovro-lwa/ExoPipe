#!/usr/bin/env python3
"""A fake Phase 1 subband, wideband step and Phase 2 for tests/test_drive_front.py (the driver's front end, core/front.py):
records only, no data. Called as the front end's programs (front.PHASE1_PROGRAM, WIDEBAND_PROGRAM, PHASE2_PROGRAM):

    python tests/front_fake_phase.py phase1 --subband 18MHz --lst_label 07h --hour_date 2026-01-03 --run_label Run_X ...
    python tests/front_fake_phase.py wideband --run_dir <Phase 1 root>/07h/2026-01-03/Run_X
    python tests/front_fake_phase.py phase2 --lst 07h --date 2026-01-03 --run_label Science_X --defer_email ...

It reads its roots from the environment the front end sets (EXOPIPE_PHASE1_ROOT, EXOPIPE_PHASE2_ROOT, EXOPIPE_RAW_ROOT) and
does what the plan says for this call. The plan: env FRONT_FAKE_PLAN, a JSON file {stage: [outcome of attempt 1, of attempt 2,
...]} (stage: p1.<subband>, wb, p2; the last outcome repeats; absent: 'done'). Outcomes:
  done      phase1: ATTEMPT.json and COMPLETED.json (one attempt id) and an image in the archive subband directory, exit 0;
            wideband: QA/refused_subbands.csv and QA/missing_subbands.csv as post_process_science writes them, exit 0;
            phase2: <Phase 2 root>/<lst>/<date>/<label>/QA/email_deferred.json naming the hour, exit 0
  refuse    phase1: REFUSED.json (step, reason, time) in the archive subband directory, exit 3; wideband: exit 3
  fail      exit 1 (phase1: ATTEMPT.json written, no COMPLETED.json)
  hollow    exit 0 and no record of this attempt (phase1: ATTEMPT.json only; wideband: nothing; phase2: nothing)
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
    for a in ('--subband', '--lst_label', '--hour_date', '--run_label', '--bp_table', '--xy_table', '--run_dir', '--lst',
              '--date', '--phase1_wait_max'):
        p.add_argument(a)
    p.add_argument('--defer_email', action='store_true')
    args, rest = p.parse_known_args(sys.argv[2:])
    plan_path = os.environ['FRONT_FAKE_PLAN']
    plan = json.load(open(plan_path)) if os.path.exists(plan_path) else {}
    stage = {'phase1': f'p1.{args.subband}', 'wideband': 'wb', 'phase2': 'p2'}[kind]
    d = os.path.dirname(plan_path)
    calls = os.path.join(d, 'calls.jsonl')
    n = sum(1 for l in open(calls) if json.loads(l)['stage'] == stage) if os.path.exists(calls) else 0
    seq = plan.get(stage) or ['done']
    outcome = seq[min(n, len(seq) - 1)]
    roots = {k: os.environ.get(f'EXOPIPE_{k.upper()}_ROOT') for k in ('phase1', 'phase2', 'raw')}
    with open(calls, 'a') as f:
        f.write(json.dumps({'stage': stage, 'attempt': n + 1, 'outcome': outcome, 'argv': sys.argv[1:], 'roots': roots,
                            'rest': rest, 'casalog': os.environ.get('CASALOGFILE'),
                            'pythonpath0': (os.environ.get('PYTHONPATH') or '').split(os.pathsep)[0]}) + '\n')
    from exopipe.common import exclusions as ex
    if kind == 'phase1':
        sb_dir = os.path.join(roots['phase1'], args.lst_label, args.hour_date, args.run_label, args.subband)
        att = f'{args.subband}-{time.time():.6f}'
        if outcome == 'refuse':
            _wjson(os.path.join(sb_dir, ex.REFUSAL_RECORD), {'step': 'setup', 'reason': 'antenna lookup failed (fake)',
                                                              'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ')})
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
        os.makedirs(os.path.join(args.run_dir, 'QA'), exist_ok=True)
        for name, rows in (('refused_subbands.csv', refused), ('missing_subbands.csv', {})):
            with open(os.path.join(args.run_dir, 'QA', name), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['subband', 'reason', 'bands_not_formed'])
                for sb in sorted(rows):
                    w.writerow([sb, rows[sb], ''])
        return 0
    # phase2: reads Phase 1 where the root rule puts it (the latest Run_* per subband, as phase2_controller does)
    if outcome in ('fail', 'hollow'):
        return 1 if outcome == 'fail' else 0
    runs = sorted(glob.glob(os.path.join(roots['phase1'], args.lst, args.date, 'Run_*')))
    if not runs:
        print(f'fake phase2: no Phase 1 run under {roots["phase1"]}/{args.lst}/{args.date}', flush=True)
        return 1
    run_dir = os.path.join(roots['phase2'], args.lst, args.date, args.run_label)
    _wjson(os.path.join(run_dir, 'QA', 'email_deferred.json'),
           {'run_command': ' '.join(sys.argv), 'run_duration': 1.0, 'lst': args.lst, 'date': args.date,
            'phase1_runs': runs})
    return 0


if __name__ == '__main__':
    sys.exit(main())
