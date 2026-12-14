"""The 10-minute backfill of the frozen gate populations (lib/search/gate_population.backfill_tenmin_attempt, tier_sublst
gate_backfill; R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)).

Data-free part: an attempt is written by a simulation of the engine's gates (production phase3_deep.run_deep_cell at 10
minutes: data_decisions drops, the 10x sanity gate, the search tier per Stokes at 2.0 x the numpy median, the input-provenance
gate, the beam gate at 1.5 x the upper-middle area, the V sanity gate at 3.0 x the upper-middle V frame rms; their refusal
rows and log lines in the production formats) over windows whose values a stub reader returns. Checks: the backfill accepts
the attempt of each Stokes and returns the rows a whole-cell search writes (search tier I and V, beam, and V sanity for a V
job; basis 'backfill', the attempt's tag, the simulated medians exactly); the rows pass the content test and are read by
frozen_frames; a frame of a night excluded now is reported; a window added after the attempt is ignored; a thin cell is
'below-minimum' only when the job log's skip line counts the same frames. Each of these REFUSES: rows of the rule before
2026-10-30 (no rule column); no search-tier row with a job log without the extraction-refusal clause; a recorded value,
threshold, ratio or median off by its printed precision; a window newer than the first tag; a frame the records do not place;
two attempt tags; the job log's epoch count off; a V master newer than the tag (V job); a record already present; a job log
recording a window whose stage-1 rms the engine could not read.
On small FITS windows (data-free): tenmin_measure returns core.residuals.inner_rms of each window and BMAJ x BMIN, and shares
a cell's values between its I and V jobs. The step (exopipe3 search --tier sublst --stages gate-backfill, paths.SUBLST_ROOT set
to a scratch tree): report only under --out by default; --gate-backfill-write writes into a copy under --out, refuses an
attempt under paths.SUBLST_ROOT (gate G3 while paths.PRODUCTION_WRITES is False), and leaves a complete record as it is;
the stage runs alone, and the switch needs the stage.
Real data (read only; the published 10h_41MHz Stokes I and V attempts' records copied to scratch, the windows and Masters
read where they are): both accepted, every gate's refused frames and recorded values reproduced; the V job takes every value
from the I job's cache (vu_all) and reads no window.
Run: python tests/test_search_gate_population_tenmin_backfill.py
"""
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

import numpy as np                                                   # noqa: E402

from exopipe.phase3.lib.search import gate_population as GP         # noqa: E402

T = '/tmp/exopipe3_tests_gate_population_tenmin_backfill'
FAILS, N = [], [0]
LST, BAND = '02h', '55MHz'
CELL = f'{LST}_{BAND}'
LOG_TAG, TAG = '20261120T115950', '20261120T120000'
OLD = GP._utc(LOG_TAG) - 86400                      # inputs a day older than the attempt
RULES = dict(tier=(2.0, 5), beam=(1.5, 5), v_sanity=(3.0, 5))
CLAUSE = '(source extraction failed, image REFUSED and not searched: I 0, V 0)  '


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({detail})'))
    if not ok:
        FAILS.append(name)


def _keys(nights):
    return [f'{n}T{w:02d}' for n in nights for w in range(6)]


def _values(keys, seed=5):
    rng = np.random.RandomState(seed)
    v = {k: dict(I=0.30 + 0.02 * rng.rand(), V=0.10 + 0.01 * rng.rand(), area=0.050 + 0.004 * rng.rand(),
                 vu=0.100 + 0.004 * rng.rand()) for k in keys}
    return v


def _write_rows(path, rows):
    with open(path, 'a', newline='') as fh:
        csv.writer(fh, lineterminator='\n').writerows(rows)


def simulate(root, stokes, vals, drop=(), sanity10=(), stale=(), no_v=(), clause=True, extra_keys=()):
    """An attempt of CELL / ``stokes`` and its frame tree as the engine leaves them; returns the paths and the medians."""
    keys = sorted(vals)
    tree = os.path.join(root, 'tree', CELL)
    sd = os.path.join(tree, 'subtracted')
    tg = os.path.join(root, 'targets')
    os.makedirs(sd, exist_ok=True)
    os.makedirs(tg, exist_ok=True)
    for k in list(keys) + list(extra_keys):
        for s in 'IV':
            if s == 'V' and k in no_v:
                continue
            t = os.path.join(tg, f'sublst_{k}_{BAND}_{s}_resid_loo.fits')
            ln = os.path.join(sd, f'{k}_{s}_sub_{BAND}.fits')
            if not os.path.exists(t):
                open(t, 'w').close()
                os.symlink(t, ln)
            when = OLD if k not in extra_keys else GP._utc(TAG) + 3600
            os.utime(t, (when, when))
            os.utime(ln, (when, when), follow_symlinks=False)
    os.utime(sd, (OLD, OLD))
    cf = os.path.join(root, 'coadd', CELL, 'coadd_final')
    os.makedirs(cf, exist_ok=True)
    masters = tuple(os.path.join(cf, f'{x}_deep_Taper_R0_{BAND}.fits') for x in 'IV')
    for m in masters:
        open(m, 'w').close()
        os.utime(m, (OLD, OLD))
    att = os.path.join(root, 'att', f'{CELL}_{stokes}')
    rd = os.path.join(att, 'transients', f'Run_SLST{LST[:2]}B')
    ref = os.path.join(rd, 'refusals')
    os.makedirs(ref)
    log = [f'  {LST} {BAND}: STREAMING chain (flows/epochs on demand, residuals spilled to /fast/x/{CELL}_{stokes}_{LOG_TAG}/flow)']
    out = dict(att=att, tree=tree, masters=masters, run_dir=rd)
    if drop:
        log.append(f'  {LST} {BAND}: dropped {len(drop)} data_decisions-excluded epoch(s): {sorted(drop)}')
    D = [k for k in keys if k not in drop and k not in sanity10]
    if sanity10:
        _write_rows(os.path.join(ref, f'{CELL}_sanity_excluded.csv'), [[LST, BAND, k, '999.0', '10.0', TAG] for k in sanity10])
    for s in 'IV':
        rm = {k: vals[k][s] for k in D if not (s == 'V' and k in no_v)}
        v = np.array(sorted(x for x in rm.values() if np.isfinite(x) and x > 0))
        if len(v) < 5:
            log.append(f'  {LST} {BAND}: SEARCH-TIER GATE ({s}) SKIPPED - only {len(v)} frames with a stage-1 rms (needs 5)')
            continue
        med = float(np.median(v))
        thr = 2.0 * med
        out[f'med_{s}'] = med
        _write_rows(os.path.join(ref, f'{CELL}_searchtier_excluded.csv'),
                    [[LST, BAND, k, s, f'{x:.1f}', f'{thr:.1f}', 'ratio2xmedian', TAG] for k, x in rm.items() if x > thr])
    if stale:
        _write_rows(os.path.join(ref, f'{CELL}_stale_input_excluded.csv'), [[LST, BAND, k, 'BMAJ<=0', TAG] for k in stale])
    B = [k for k in D if k not in stale]
    if len(B) >= 5:
        fin = sorted(vals[k]['area'] for k in B)
        bmed = fin[len(fin) // 2]
        out['med_beam'] = bmed
        bad = [k for k in B if vals[k]['area'] > 1.5 * bmed]
        _write_rows(os.path.join(ref, f'{CELL}_beam_excluded.csv'),
                    [[LST, BAND, k, f'{vals[k]["area"] / bmed:.2f}', '1.5', TAG] for k in bad])
    else:
        bad = []
        log.append(f'  {LST} {BAND}: BEAM GATE SKIPPED - only {len(B)} nights with a beam area (needs 5 for the cell median)')
    dates = [k for k in B if k not in bad]
    if stokes == 'V':
        vr = {k: vals[k]['vu'] for k in dates if k not in no_v}
        vf = sorted(vr.values())
        if len(vf) >= 5:
            vmed = vf[len(vf) // 2]
            out['med_v'] = vmed
            _write_rows(os.path.join(ref, f'{CELL}_sanity_V_excluded.csv'),
                        [[LST, BAND, k, f'{x * 1e3:.1f}', f'{vmed * 1e3:.1f}', TAG] for k, x in vr.items() if x > 3.0 * vmed])
    img = [k for k in dates if not (stokes == 'V' and k in no_v)]
    with open(os.path.join(rd, 'v_deep_images.csv'), 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['lst', 'scope', 'date', 'stokes'])
        w.writerows([LST, BAND, k, stokes] for k in img)
    log.append(f'  {LST} {BAND}: {len(dates)} epochs -> 7 candidates  (40 gate-ledger rows, {len(img)} image rows)  '
               + (CLAUSE if clause else '') + '(1.0 min)')
    with open(os.path.join(att, f'{CELL}.log'), 'w') as fh:
        fh.write('\n'.join(log) + '\n')
    return out


def stub(vals, no_v=()):
    calls = []

    def measure(keys, vkeys):
        calls.append((list(keys), list(vkeys)))
        return {k: dict(I=vals[k]['I'], V=None if k in no_v else vals[k]['V'], area=vals[k]['area'],
                        **({'vu': vals[k]['vu']} if k in vkeys else {})) for k in keys}
    measure.calls = calls
    return measure


def run_bf(fx, stokes, vals, no_v=(), excluded=lambda k: False):
    return GP.backfill_tenmin_attempt(fx['att'], CELL, stokes, fx['tree'], fx['masters'], stub(vals, no_v), excluded,
                                      RULES['tier'], RULES['beam'], RULES['v_sanity'])


def _base_values():
    keys = _keys(['2024-12-27', '2024-12-29', '2025-01-02', '2025-01-05'])
    v = _values(keys)
    v[keys[1]]['I'] = 0.93                     # search tier I
    v[keys[7]]['V'] = 0.41                     # search tier V
    v[keys[2]]['area'], v[keys[9]]['area'] = 0.090, 0.081      # beam
    v[keys[13]]['vu'] = 0.47                   # V sanity
    return keys, v


def _edit(path, f):
    rows = list(csv.reader(open(path, newline='')))
    rows = f(rows)
    with open(path, 'w', newline='') as fh:
        csv.writer(fh, lineterminator='\n').writerows(rows)


def test_reconstruction():
    from exopipe.phase3.lib.search import tests as ST
    keys, v = _base_values()
    kw = dict(drop=[keys[20]], sanity10=[keys[21]], stale=[keys[4]], no_v=[keys[17]])
    fx = {s: simulate(os.path.join(T, f'base_{s}'), s, v, **kw) for s in 'IV'}
    ri, repi = run_bf(fx['I'], 'I', v, kw['no_v'])
    rv, repv = run_bf(fx['V'], 'V', v, kw['no_v'])
    want_i = ['search_tier_I', 'search_tier_V', 'beam']
    check('accepted (I and V jobs): the rows of a whole-cell search, basis backfill, the attempt tag, the engine\'s medians '
          'exactly; the V job adds v_sanity',
          ri is not None and rv is not None and [r[2] for r in ri] == want_i and [r[2] for r in rv] == want_i + ['v_sanity']
          and all(r[9] == 'backfill' and r[10] == TAG and r[7] == 'applied' for r in ri + rv)
          and float(ri[0][4]) == fx['I']['med_I'] and float(ri[1][4]) == fx['I']['med_V']
          and float(ri[2][4]) == fx['I']['med_beam'] and float(rv[3][4]) == fx['V']['med_v'], (repi, repv))
    if ri is None or rv is None:
        return
    D = set(keys) - {keys[20], keys[21]}
    check('populations: the search tier over the frames after the drops and the 10x sanity gate (V: those with a V window); '
          'beam without the input-provenance refusal; V sanity over the beam survivors with a V window',
          set(ri[0][8].split(';')) == D and set(ri[1][8].split(';')) == D - {keys[17]}
          and set(ri[2][8].split(';')) == D - {keys[4]}
          and set(rv[3][8].split(';')) == D - {keys[4], keys[2], keys[9], keys[17]}, [r[3] for r in rv])
    d = os.path.join(T, 'read_back')
    os.makedirs(d)
    shutil.copytree(os.path.join(fx['V']['run_dir'], 'refusals'), os.path.join(d, 'refusals'))
    GP.append(d, rv)
    ok_ct = ST.frozen_gate_population(os.path.join(d, GP.FILE), cell=CELL)
    fz = GP.frozen_frames(d, LST, BAND, 'search_tier_I', 2.0, 5, lambda k: False, 'SEARCH-TIER GATE (I)')
    vs = GP.frozen_frames(d, LST, BAND, 'v_sanity', 3.0, 5, lambda k: False, 'V SANITY GATE')
    check('the rows pass the content test and are read by frozen_frames (the medians round-trip exactly)',
          ok_ct[0] and fz['median'] == fx['V']['med_I'] and vs['median'] == fx['V']['med_v'], (ok_ct, fz, vs))
    _, rx = run_bf(fx['I'], 'I', v, kw['no_v'], excluded=lambda k: k.startswith('2024-12-29'))
    check('a frame of a night data_decisions excludes now is reported, not applied (frozen_frames refuses its appends)',
          rx.get('excluded_now_in_population') and all(k.startswith('2024-12-29') for k in rx['excluded_now_in_population'])
          and 'refused' not in rx, rx)

    def variant(name, stokes, edit=None, vals=None, **sim):
        root = os.path.join(T, name)
        f = simulate(root, stokes, vals or v, **dict(kw, **sim))
        if edit:
            edit(f)
        return run_bf(f, stokes, vals or v, dict(kw, **sim)['no_v'])

    ra, repa = variant('added', 'I', extra_keys=['2025-02-01T00'])
    check('a window added after the attempt (entry and target newer, in no record) is ignored',
          ra is not None and repa['added_after'] == 1 and [r[3] for r in ra] == [r[3] for r in ri], repa)
    st = lambda f: os.path.join(f['run_dir'], 'refusals', f'{CELL}_searchtier_excluded.csv')
    refusals = {
        'rows of the rule before 2026-10-30 (7 fields)':
            ('old_rule', 'I', lambda f: _edit(st(f), lambda rr: [r[:6] + r[7:] for r in rr]), 'rule before 2026-10-30'),
        'a search-tier value off by 0.1 (its printed precision)':
            ('value', 'I', lambda f: _edit(st(f), lambda rr: [r[:4] + [f'{float(r[4]) + 0.1:.1f}'] + r[5:] for r in rr]),
             'does not reproduce'),
        'a beam ratio off by 0.01':
            ('ratio', 'I', lambda f: _edit(os.path.join(f['run_dir'], 'refusals', f'{CELL}_beam_excluded.csv'),
                                           lambda rr: [r[:3] + [f'{float(r[3]) + 0.01:.2f}'] + r[4:] for r in rr]),
             'does not reproduce'),
        'a V sanity median off by 0.1 mJy':
            ('vmed', 'V', lambda f: _edit(os.path.join(f['run_dir'], 'refusals', f'{CELL}_sanity_V_excluded.csv'),
                                          lambda rr: [r[:4] + [f'{float(r[4]) + 0.1:.1f}'] + r[5:] for r in rr]),
             'does not reproduce'),
        'a window target newer than the first tag':
            ('newer', 'I', lambda f: os.utime(os.path.realpath(os.path.join(f['tree'], 'subtracted', f'{keys[3]}_V_sub_{BAND}.fits')),
                                              (GP._utc(TAG) + 60,) * 2), 'newer than the attempt'),
        'a frame of the tree the records do not place (its image row gone)':
            ('unplaced', 'I', lambda f: _edit(os.path.join(f['run_dir'], 'v_deep_images.csv'),
                                              lambda rr: [r for r in rr if r[2] != keys[5]]), 'do not place'),
        'two attempt tags':
            ('tags', 'I', lambda f: _edit(st(f), lambda rr: rr[:-1] + [rr[-1][:-1] + ['20261121T000000']]),
             'not one whole-cell search'),
        'the job log\'s epoch count off by one':
            ('summary', 'I', lambda f: open(os.path.join(f['att'], f'{CELL}.log'), 'a').write(
                f'  {LST} {BAND}: 3 epochs -> 0 candidates  (0 gate-ledger rows, 3 image rows)  (1.0 min)\n'), 'summary counts'),
        'a V master newer than the first tag (V job)':
            ('master', 'V', lambda f: os.utime(f['masters'][1], (GP._utc(TAG) + 60,) * 2), 'newer than the attempt'),
        'a record already present':
            ('present', 'I', lambda f: GP.append(f['run_dir'], ri), 'nothing to backfill'),
        'a job log line of a window whose stage-1 rms the engine could not read':
            ('unreadable', 'I', lambda f: open(os.path.join(f['att'], f'{CELL}.log'), 'a').write(
                f'  {LST} {BAND} {keys[6]}: {GP.TENMIN_UNREADABLE} (OSError()) - frame keeps no rms\n'), 'cannot be told'),
    }
    for what, (name, s, edit, want) in refusals.items():
        r, rep = variant(name, s, edit)
        check(f'refused: {what}', r is None and want in rep.get('refused', ''), rep.get('refused'))
    flat = {k: dict(x, I=0.30, V=0.10, area=0.05, vu=0.1) for k, x in v.items()}
    r1, rep1 = variant('no_rows_clause', 'I', vals=flat)
    r2, rep2 = variant('no_rows_no_clause', 'I', vals=flat, clause=False)
    check('no search-tier refusal: accepted with the job log\'s extraction-refusal clause (code of 2026-11-08 on), refused '
          'without it (the rule cannot be told)', r1 is not None and r2 is None and 'cannot be told' in rep2.get('refused', ''),
          (rep1.get('refused'), rep2.get('refused')))
    thin_v = {k: x for k, x in v.items() if k[:10] == '2024-12-27' and k[-2:] in ('00', '01', '03', '04')}
    thin_kw = dict(drop=[], sanity10=[], stale=[], no_v=[])
    ft = simulate(os.path.join(T, 'thin'), 'I', thin_v, **thin_kw)
    rt, rept = run_bf(ft, 'I', thin_v)
    with open(os.path.join(ft['att'], f'{CELL}.log')) as fh:
        lines = [x for x in fh if 'SEARCH-TIER GATE (V) SKIPPED' not in x]
    with open(os.path.join(ft['att'], f'{CELL}.log'), 'w') as fh:
        fh.writelines(lines)
    rt2, rept2 = run_bf(ft, 'I', thin_v)
    check('a thin cell (4 frames): every gate below-minimum, no median, when the job log\'s skip lines count the same frames; '
          'without the skip line it refuses', rt is not None and [r[7] for r in rt] == ['below-minimum'] * 3
          and all(r[4] == '' and r[3] == 4 for r in rt) and rt2 is None and 'skip line' in rept2.get('refused', ''),
          (rept.get('refused'), rept2.get('refused')))


def _fits(path, data, area=None):
    from astropy.io import fits
    h = fits.Header()
    if area:
        h['BMAJ'], h['BMIN'] = area
    fits.PrimaryHDU(data.astype(np.float32), header=h).writeto(path)


def test_measure_and_step():
    from exopipe.phase3.core.residuals import inner_rms
    root = os.path.join(T, 'sublst')
    tree = os.path.join(root, 'tenmin_root_x2', CELL)
    sd = os.path.join(tree, 'subtracted')
    os.makedirs(sd)
    keys = _keys(['2024-12-27', '2024-12-29'])
    rng = np.random.RandomState(11)
    vals = {}
    for i, k in enumerate(keys):
        a = rng.normal(0, 0.3 if i != 3 else 0.9, (64, 64)).astype(np.float32)
        b = rng.normal(0, 0.1, (64, 64)).astype(np.float32)
        area = (0.24, 0.23) if i != 8 else (0.36, 0.34)
        _fits(os.path.join(sd, f'{k}_I_sub_{BAND}.fits'), a, area)
        _fits(os.path.join(sd, f'{k}_V_sub_{BAND}.fits'), b, area)
        vals[k] = dict(I=float(inner_rms(a.astype(float))), V=float(inner_rms(b.astype(float))), area=area[0] * area[1], vu=1.0)
    cache = {}
    m = GP.tenmin_measure(tree, BAND, None, None, 25.0, threads=3, cache=cache)
    got = m(keys, [])
    check('tenmin_measure: core.residuals.inner_rms of each window as read and BMAJ x BMIN of the I window; the values are '
          'kept in the cell\'s cache', all(got[k]['I'] == vals[k]['I'] and got[k]['V'] == vals[k]['V']
                                           and got[k]['area'] == vals[k]['area'] for k in keys) and set(cache) == set(keys), got)
    os.rename(sd, sd + '.away')                               # the windows gone: a re-read would fail; the cache answers
    try:
        again = GP.tenmin_measure(tree, BAND, None, None, 25.0, cache=cache)(keys, [])
    except Exception as e:
        again = e
    finally:
        os.rename(sd + '.away', sd)
    check('the other Stokes job of the cell reads its values from the cache', again == got, again)
    for p in glob.glob(os.path.join(sd, '*')):
        os.utime(p, (OLD, OLD))
    os.utime(sd, (OLD, OLD))
    tier = sorted(vals, key=lambda k: vals[k]['I'])
    fx = simulate(os.path.join(T, 'step_sim'), 'I', vals)            # the records the engine writes for these values
    pub = os.path.join(root, 'search_B', f'{CELL}_I')
    shutil.copytree(fx['att'], pub)
    out = os.path.join(T, 'out')
    env = dict(os.environ, NUMPY_MADVISE_HUGEPAGE='0')

    def cli(*a):
        p = subprocess.run([sys.executable, '-m', 'exopipe.phase3', 'search', '--tier', 'sublst', '--cells', f'{CELL}_I',
                            '--cores', 'none', '--set', f'paths.SUBLST_ROOT={root}', '--out', out] + list(a), cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=600)
        return p.returncode, p.stdout + p.stderr

    def unit():
        p = os.path.join(out, '_records', 'search', f'gate-backfill_sublst-B_{CELL}_I.json')
        return json.load(open(p)) if os.path.exists(p) else {}
    rc, txt = cli('--stages', 'gate-backfill')
    rep_p = os.path.join(out, 'gate_backfill', f'{CELL}_I', GP.FILE)
    u = unit()
    check('the step, report only: exit 0, the rows under --out/gate_backfill/<cell>_<S>/ (content-tested), the published '
          'attempt untouched', rc == 0 and os.path.exists(rep_p) and u.get('status') == 'done'
          and all(t['passed'] for t in u.get('tests', [])) and not os.path.exists(os.path.join(fx['run_dir'].replace(
              fx['att'], pub), GP.FILE)), (rc, txt[-1500:], u.get('reason')))
    rows = list(csv.DictReader(open(rep_p))) if os.path.exists(rep_p) else []
    check('the report\'s rows: search tier I / V and beam, basis backfill, the median of the engine\'s expression over the '
          'windows\' own values', [r['gate'] for r in rows] == ['search_tier_I', 'search_tier_V', 'beam']
          and rows[0]['median'] == repr(float(np.median(sorted(vals[k]['I'] for k in vals))))
          and all(r['basis'] == 'backfill' for r in rows), (rows, tier[-1]))
    rc, txt = cli('--stages', 'gate-backfill', '--gate-backfill-write')
    run_dir = glob.glob(os.path.join(pub, 'transients', 'Run_*'))[0]
    check('--gate-backfill-write on an attempt under paths.SUBLST_ROOT refuses (gate G3) and writes nothing',
          rc == 2 and 'PRODUCTION_WRITES' in txt and not os.path.exists(os.path.join(run_dir, GP.FILE)), (rc, txt[-1500:]))
    cp = os.path.join(out, 'search_B', f'{CELL}_I')
    shutil.copytree(pub, cp)
    rc, txt = cli('--stages', 'gate-backfill', '--gate-backfill-write')
    crd = glob.glob(os.path.join(cp, 'transients', 'Run_*'))[0]
    written = list(csv.DictReader(open(os.path.join(crd, GP.FILE)))) if os.path.exists(os.path.join(crd, GP.FILE)) else []
    check('--gate-backfill-write on a copy under --out: the rows appended to its Run directory, equal to the report\'s',
          rc == 0 and [dict(r) for r in written] == [dict(r) for r in rows], (rc, txt[-1500:]))
    rc, txt = cli('--stages', 'gate-backfill', '--gate-backfill-write')
    again = list(csv.DictReader(open(os.path.join(crd, GP.FILE))))
    check('a second write: the complete record is left as it is (present)',
          rc == 0 and len(again) == len(written) and 'present' in txt, (rc, txt[-800:]))
    rc1, t1 = cli('--stages', 'gate-backfill,preflight')
    rc2, t2 = cli('--stages', 'preflight', '--gate-backfill-write', '--dry-run')
    check('the stage runs alone, and --gate-backfill-write needs it', rc1 == 2 and 'runs alone' in t1
          and rc2 == 2 and 'switch of --stages gate-backfill' in t2, (t1[-600:], t2[-600:]))


REAL = '/lustre/gh/main/phase3/sublst/search_B/10h_41MHz_{}'


def _copy_records(src, dst, cell):
    rd = glob.glob(os.path.join(src, 'transients', 'Run_*'))[0]
    drd = os.path.join(dst, 'transients', os.path.basename(rd))
    os.makedirs(os.path.join(drd, 'refusals'))
    for p in glob.glob(os.path.join(rd, 'refusals', f'{cell}_*_excluded.csv')):
        shutil.copyfile(p, os.path.join(drd, 'refusals', os.path.basename(p)))
    shutil.copyfile(os.path.join(rd, 'v_deep_images.csv'), os.path.join(drd, 'v_deep_images.csv'))
    shutil.copyfile(os.path.join(src, f'{cell}.log'), os.path.join(dst, f'{cell}.log'))


def test_real_attempt():
    from exopipe.phase3.config import CFG
    cell = '10h_41MHz'
    if not all(os.path.isdir(REAL.format(x)) for x in 'IV'):
        check(f'the published attempts {REAL.format("<S>")}', False, 'absent')
        return
    s_ = CFG.search_sublst
    tree = os.path.join(CFG.paths.SUBLST_ROOT, s_.TREE_SUBDIRS['B'], cell)
    cf = os.path.join(CFG.paths.SUBLST_ROOT, s_.COADD_SUBDIR.format(lst='10h'), cell, 'coadd_final')
    mI, mV = (os.path.join(cf, f'{x}_deep_Taper_R0_41MHz.fits') for x in 'IV')
    cache, res = {}, {}
    for s, mtree in (('I', tree), ('V', os.path.join(T, 'no_windows_here'))):
        dst = os.path.join(T, 'real', f'{cell}_{s}')
        _copy_records(REAL.format(s), dst, cell)
        t0 = time.time()
        m = GP.tenmin_measure(mtree, '41MHz', mI, mV, 25.0, threads=4, cache=cache, vu_all=True)
        res[s] = GP.backfill_tenmin_attempt(dst, cell, s, tree, (mI, mV), m, lambda k: False, (2.0, 5), (1.5, 5), (3.0, 5)) \
            + (time.time() - t0,)
    (ri, repi, ti), (rv, repv, tv) = res['I'], res['V']
    n = lambda rep, g: rep.get(g, {}).get('refused')
    check(f'real attempts {cell} I and V (records copied, windows read in place; I {ti:.0f} s): accepted, the refusals of '
          f'the search tier (I {n(repi, "search_tier_I")}, V {n(repi, "search_tier_V")}), beam ({n(repi, "beam")}) and V '
          f'sanity ({n(repv, "v_sanity")}) reproduced; the V job ({tv:.0f} s) read no window again (its reader points at no '
          f'tree: every value came from the I job\'s cache)',
          ri is not None and rv is not None and [x[2] for x in rv] == ['search_tier_I', 'search_tier_V', 'beam', 'v_sanity']
          and [x[3:9] for x in ri] == [x[3:9] for x in rv[:3]], (repi.get('refused'), repv.get('refused')))


def main():
    shutil.rmtree(T, ignore_errors=True)
    os.makedirs(T)
    try:
        test_reconstruction()
        test_measure_and_step()
        test_real_attempt()
    finally:
        shutil.rmtree(T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
