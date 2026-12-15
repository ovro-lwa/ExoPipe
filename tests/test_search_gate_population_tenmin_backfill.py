"""The 10-minute backfill of the frozen gate populations (lib/search/gate_population.backfill_tenmin_attempt, tier_sublst
gate_backfill; R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)).

Data-free part: an attempt is written by a simulation of the engine's gates (production phase3_deep.run_deep_cell at 10
minutes: data_decisions drops, the 10x sanity gate, the search tier per Stokes at 2.0 x the numpy median, the input-provenance
gate, the beam gate at 1.5 x the upper-middle area, the V sanity gate at 3.0 x the upper-middle V frame rms; their refusal
rows, the archived residuals of the beam gate's survivors (iresid/ or vresid/) and the job log's lines in the production
formats) over windows whose values a stub reader returns. Checks: the backfill accepts the attempt of each Stokes and returns
the rows a whole-cell search writes (search tier I and V, beam, and V sanity for a V job; basis 'backfill', the attempt's
tag, the simulated medians exactly), every gate pinned; the rows pass the content test and are read by frozen_frames; a frame
of a night excluded now is reported; a window of a night added after the attempt is ignored; a thin cell is 'below-minimum'
only when the job log's skip line counts the same frames; a transient read error is retried, then raised (never a refusal).
Each of these REFUSES: rows of the rule before 2026-10-30; no search-tier row with a job log without the extraction-refusal
clause; a recorded value, threshold, ratio or median off by its printed precision; a window, Master (I or V, either job) or
the subtracted/ directory changed after the first tag, by mtime or - a copy that keeps the mtime, a link re-pointed to an
old target - by ctime only; a window rebuilt since, of a night the attempt recorded; a frame the records do not place; a
population frame the archived residuals lack while every other record agrees (the refused sets unchanged); an archived
residual older than the attempt, of another Master digest, of two code versions, or (V) whose V frame rms differs; a frame
without a V window in a changed tree; two attempt tags; two Run directories; the job log's epoch count off; an incremental
line; a V sanity gate that did not run; sanity_V rows in an I job; a missing engine-settings line; a record already present;
an unreadable stage-1 rms.
On small FITS files (data-free): tenmin_measure returns core.residuals.inner_rms of each window and BMAJ x BMIN, and shares a
cell's values between its I and V jobs; a new gate_population.csv is written whole or not at all. The step (exopipe3 search
--tier sublst --stages gate-backfill, paths.SUBLST_ROOT set to a scratch tree): report only under --out by default;
--gate-backfill-write writes into a copy under --out, refuses an attempt under paths.SUBLST_ROOT (gate G3; counted refused,
not accepted) in a run without the backfill key, refuses the keyed form that re-points paths.SUBLST_ROOT (exit 2, before the
step), refuses with the gate keys overridden, leaves a complete record as it is and refuses a partial one; a
refusing rerun renames the earlier report .stale-<UTC>; more than 6 readers refuse; the stage runs alone, and the switch
needs the stage.
Real data (read only; the published 10h_41MHz Stokes I and V attempts' records copied to scratch, their archived residuals,
the windows and Masters read where they are): both accepted, every gate's refused frames and recorded values reproduced,
every gate pinned by the archived residuals; the V job takes every window value from the I job's cache.
Scratch: one new directory per run (tempfile.mkdtemp, under TMPDIR), one subdirectory per test.
Run: python tests/test_search_gate_population_tenmin_backfill.py
"""
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

import numpy as np                                                   # noqa: E402

from exopipe.phase3.lib.search import gate_population as GP         # noqa: E402

T = None                                                             # main(): a new directory per run
FAILS, N = [], [0]
LST, BAND = '02h', '55MHz'
CELL = f'{LST}_{BAND}'
OLD = time.time() - 86400                                            # input mtimes a day before the attempt
LATER = time.time() + 7200                                           # an mtime after every attempt of the run
RULES = dict(tier=(2.0, 5), beam=(1.5, 5), v_sanity=(3.0, 5))
CLAUSE = '(source extraction failed, image REFUSED and not searched: I 0, V 0)  '
CONSTDIG = {'I': 'c0ffee' * 5 + 'aa', 'V': 'beef01' * 5 + 'bb'}
GITTAG = '4c7098c'
SETTINGS = [f'  {LST} {BAND}: 10-minute tier elevation floor 25.0 deg (Gregg 2026-09-11)',
            f'  {LST} {BAND}: 10-minute cadence - striation model OFF (ruling 2026-09-09)',
            f'  {LST} {BAND}: P3_REFINE_OFF=1 - per-epoch x2 flow refinement SKIPPED (battery variant; night flow only)']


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


def _fits(path, data, **cards):
    from astropy.io import fits
    h = fits.Header()
    for k, x in cards.items():
        h[k] = x
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), header=h).writeto(path, overwrite=True)


def _tag(t):
    return time.strftime('%Y%m%dT%H%M%S', time.gmtime(t))


def masters_at(cf, band=BAND):
    """The cell's I and V Masters (tiny FITS carrying CONSTDIG), mtimes OLD."""
    os.makedirs(cf, exist_ok=True)
    out = tuple(os.path.join(cf, f'{x}_deep_Taper_R0_{band}.fits') for x in 'IV')
    for x, m in zip('IV', out):
        _fits(m, np.zeros((4, 4)), CONSTDIG=CONSTDIG[x])
        os.utime(m, (OLD, OLD))
    return out


def simulate(root, stokes, vals, drop=(), sanity10=(), stale=(), no_v=(), clause=True, extra_keys=(), settings=True,
             tree_omit=(), image_omit=(), resid_omit=(), resid_extra=(), summary_less=0, masters=True):
    """An attempt of CELL / ``stokes`` and its frame tree as the engine leaves them; returns the paths, the tags and the
    medians. The inputs are written first; the attempt's tags follow them (the log tag the next whole second, the refusal
    tag 10 s later), so every input's ctime precedes the attempt. ``tree_omit`` / ``image_omit`` / ``resid_omit`` /
    ``resid_extra`` / ``summary_less`` alter the records after the engine's gates (the gates saw ``vals`` whole)."""
    keys = sorted(vals)
    tree = os.path.join(root, 'tree', CELL)
    sd = os.path.join(tree, 'subtracted')
    tg = os.path.join(root, 'targets')
    os.makedirs(sd, exist_ok=True)
    os.makedirs(tg, exist_ok=True)
    for k in list(keys) + list(extra_keys):
        if k in tree_omit:
            continue
        for s in 'IV':
            if s == 'V' and k in no_v:
                continue
            t = os.path.join(tg, f'sublst_{k}_{BAND}_{s}_resid_loo.fits')
            ln = os.path.join(sd, f'{k}_{s}_sub_{BAND}.fits')
            if not os.path.exists(t):
                open(t, 'w').close()
                os.symlink(t, ln)
            when = OLD if k not in extra_keys else LATER
            os.utime(t, (when, when))
            os.utime(ln, (when, when), follow_symlinks=False)
    os.utime(sd, (OLD, OLD))
    ms = masters_at(os.path.join(root, 'coadd', CELL, 'coadd_final')) if masters else None
    t0 = math.ceil(time.time()) + 1                     # after every input's ctime
    log_tag, tag = _tag(t0), _tag(t0 + 10)
    while time.time() < t0 + 0.05:
        time.sleep(0.05)
    att = os.path.join(root, 'att', f'{CELL}_{stokes}')
    label = f'Run_SLST{LST[:2]}B'
    rd = os.path.join(att, 'transients', label)
    ref = os.path.join(rd, 'refusals')
    os.makedirs(ref)
    log = [f'  {LST} {BAND}: STREAMING chain (flows/epochs on demand, residuals spilled to /fast/x/{CELL}_{stokes}_{log_tag}/flow)']
    if settings:
        log += [x for x in SETTINGS if settings is True or x not in settings]
    out = dict(att=att, tree=tree, masters=ms, run_dir=rd, tag=tag, log_tag=log_tag, cut=GP._utc(log_tag))
    if drop:
        log.append(f'  {LST} {BAND}: dropped {len(drop)} data_decisions-excluded epoch(s): {sorted(drop)}')
    D = [k for k in keys if k not in drop and k not in sanity10]
    if sanity10:
        _write_rows(os.path.join(ref, f'{CELL}_sanity_excluded.csv'), [[LST, BAND, k, '999.0', '10.0', tag] for k in sanity10])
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
                    [[LST, BAND, k, s, f'{x:.1f}', f'{thr:.1f}', 'ratio2xmedian', tag] for k, x in rm.items() if x > thr])
    if stale:
        _write_rows(os.path.join(ref, f'{CELL}_stale_input_excluded.csv'), [[LST, BAND, k, 'BMAJ<=0', tag] for k in stale])
    B = [k for k in D if k not in stale]
    if len(B) >= 5:
        fin = sorted(vals[k]['area'] for k in B)
        bmed = fin[len(fin) // 2]
        out['med_beam'] = bmed
        bad = [k for k in B if vals[k]['area'] > 1.5 * bmed]
        _write_rows(os.path.join(ref, f'{CELL}_beam_excluded.csv'),
                    [[LST, BAND, k, f'{vals[k]["area"] / bmed:.2f}', '1.5', tag] for k in bad])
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
                        [[LST, BAND, k, f'{x * 1e3:.1f}', f'{vmed * 1e3:.1f}', tag] for k, x in vr.items() if x > 3.0 * vmed])
    built = [k for k in dates if not (stokes == 'V' and k in no_v)]       # the loop's frames: residual built and archived
    rdir = os.path.join(att, label, 'iresid' if stokes == 'I' else 'vresid', CELL)
    os.makedirs(rdir)
    for k in sorted(set(built) - set(resid_omit)) + list(resid_extra):
        for sfx in ('', 'pbcorr_'):
            p = os.path.join(rdir, f'{k}_{stokes}_redo_resid_{sfx}{BAND}.fits')
            _fits(p, np.zeros((4, 4)), MSTRDIG=CONSTDIG[stokes], GITTAG=GITTAG)
            os.utime(p, (out['cut'] + 5,) * 2)
    out['resid_dir'] = rdir
    img = [k for k in built if k not in image_omit]
    with open(os.path.join(rd, 'v_deep_images.csv'), 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['lst', 'scope', 'date', 'stokes'])
        w.writerows([LST, BAND, k, stokes] for k in img)
    log.append(f'  {LST} {BAND}: {len(dates) - summary_less} epochs -> 7 candidates  (40 gate-ledger rows, {len(img)} image '
               f'rows)  ' + (CLAUSE if clause else '') + '(1.0 min)')
    with open(os.path.join(att, f'{CELL}.log'), 'w') as fh:
        fh.write('\n'.join(log) + '\n')
    return out


def stub(vals, no_v=(), fail=0, exc=OSError):
    """measure(keys, vkeys) from ``vals``; raises ``exc`` on its first ``fail`` calls."""
    calls = []

    def measure(keys, vkeys):
        calls.append((list(keys), list(vkeys)))
        if len(calls) <= fail:
            raise exc('transient')
        return {k: dict(I=vals[k]['I'], V=None if k in no_v else vals[k]['V'], area=vals[k]['area'],
                        **({'vu': vals[k]['vu']} if k in vkeys else {})) for k in keys}
    measure.calls = calls
    return measure


def stub_arc(vals, stokes, rel=1.0e-7, dig=None, git=None):
    """archived(paths, vu) from ``vals``: the V frame rms off by ``rel`` (a float32 rounding), MSTRDIG / GITTAG as the
    engine stamps them (``dig`` / ``git``: {key: value} overrides)."""
    def archived(paths, vu):
        return {k: dict(vu=vals[k]['vu'] * (1 + rel) if vu else None,
                        MSTRDIG=(dig or {}).get(k, CONSTDIG[stokes]), GITTAG=(git or {}).get(k, GITTAG)) for k in paths}
    return archived


def run_bf(fx, stokes, vals, no_v=(), excluded=lambda k: False, measure=None, archived=None):
    return GP.backfill_tenmin_attempt(fx['att'], CELL, stokes, fx['tree'], fx['masters'], measure or stub(vals, no_v),
                                      excluded, RULES['tier'], RULES['beam'], RULES['v_sanity'],
                                      archived or stub_arc(vals, stokes), min_elevation=25.0, retry_wait=(0, 0, 0))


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


def _append_log(f, line):
    with open(os.path.join(f['att'], f'{CELL}.log'), 'a') as fh:
        fh.write(line + '\n')


def _replace_keep_mtime(path):
    """A copy that keeps the mtime (rsync -a, cp -p, shutil.copy2): new content and inode, the old mtime; a new ctime."""
    st = os.stat(path)
    tmp = path + '.new'
    with open(path, 'rb') as a, open(tmp, 'wb') as b:
        b.write(a.read() + b' ')
    os.replace(tmp, path)
    os.utime(path, (st.st_atime, st.st_mtime))


def _repoint(link):
    """The link re-pointed to an old target (a sibling made with the old mtime): the link's, the target's and the
    directory's mtimes kept, so only their ctimes show it."""
    t = os.path.realpath(link)
    alt = t + '.alt'
    shutil.copyfile(t, alt)
    os.utime(alt, (OLD, OLD))
    lm, dm = os.lstat(link).st_mtime, os.stat(os.path.dirname(link)).st_mtime
    os.remove(link)
    os.symlink(alt, link)
    os.utime(link, (lm, lm), follow_symlinks=False)
    os.utime(os.path.dirname(link), (dm, dm))


def test_reconstruction(T):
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
          and all(r[9] == 'backfill' and r[7] == 'applied' for r in ri + rv)
          and all(r[10] == fx['I']['tag'] for r in ri) and all(r[10] == fx['V']['tag'] for r in rv)
          and float(ri[0][4]) == fx['I']['med_I'] and float(ri[1][4]) == fx['I']['med_V']
          and float(ri[2][4]) == fx['I']['med_beam'] and float(rv[3][4]) == fx['V']['med_v'], (repi, repv))
    if ri is None or rv is None:
        return
    check('every gate pinned by the archived residuals (and by its refusals where it refused a frame), none unpinned; the '
          'code version and the Master digest recorded',
          repi['pinned'] == {'search_tier_I': ['refusals', 'membership:iresid'], 'search_tier_V': ['refusals', 'membership:iresid'],
                             'beam': ['refusals', 'membership:iresid']}
          and repv['pinned']['v_sanity'] == ['refusals', 'membership:vresid', 'values:vresid'] and not repv['unpinned']
          and repi['gittag'] == [GITTAG] and repv['mstrdig'] == 'equal' and repv['vresid_vu_max_rel_diff'] < 1e-6,
          (repi.get('pinned'), repv.get('pinned'), repv.get('gittag')))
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
    check('the rows pass the content test and are read by frozen_frames (the medians round-trip exactly); the new record '
          'was written whole (no temporary file left)',
          ok_ct[0] and fz['median'] == fx['V']['med_I'] and vs['median'] == fx['V']['med_v']
          and not glob.glob(os.path.join(d, GP.FILE + '.*.tmp')), (ok_ct, fz, vs))

    class Bad:
        def __str__(self):
            raise ValueError('unwritable')
    d2 = os.path.join(T, 'append_fails')
    os.makedirs(d2)
    try:
        GP.append(d2, [rv[0], [Bad()]])
        raised = False
    except ValueError:
        raised = True
    check('a new record that fails while being written leaves no file (written aside, renamed into place)',
          raised and not os.path.exists(os.path.join(d2, GP.FILE)) and not glob.glob(os.path.join(d2, GP.FILE + '.*.tmp')))
    _, rx = run_bf(fx['I'], 'I', v, kw['no_v'], excluded=lambda k: k.startswith('2024-12-29'))
    check('a frame of a night data_decisions excludes now is reported, not applied (frozen_frames refuses its appends)',
          rx.get('excluded_now_in_population') and all(k.startswith('2024-12-29') for k in rx['excluded_now_in_population'])
          and 'refused' not in rx, rx)
    m2 = stub(v, kw['no_v'], fail=2)
    r2, rep2 = run_bf(fx['I'], 'I', v, kw['no_v'], measure=m2)
    m4 = stub(v, kw['no_v'], fail=9)
    try:
        run_bf(fx['I'], 'I', v, kw['no_v'], measure=m4)
        e4 = None
    except OSError as e:
        e4 = e
    r5, rep5 = run_bf(fx['I'], 'I', v, kw['no_v'], measure=stub(v, kw['no_v'], fail=1, exc=ValueError))
    check('a transient read error (OSError) is retried: accepted on the third try; still failing after 3 retries it is raised '
          'naming the read and the attempts (an error of the unit, never a refusal); another reader exception refuses',
          r2 is not None and len(m2.calls) == 3 and e4 is not None and len(m4.calls) == 4 and '4 attempts' in str(e4)
          and r5 is None and 'could not be measured' in rep5.get('refused', ''), (rep2.get('refused'), e4, rep5.get('refused')))

    flat = {k: dict(x, I=0.30, V=0.10, area=0.05, vu=0.1) for k, x in v.items()}
    for k, a in ((keys[1], 0.93), (keys[8], 0.95)):
        flat[k]['I'] = a                           # two search-tier refusals far above the flat median
    flat[keys[2]]['area'] = 0.09                   # one beam refusal

    def fixture(name, stokes, vals=None, **sim):
        root = os.path.join(T, name)
        args = dict(kw, **sim)
        return simulate(root, stokes, vals or v, **args), args['no_v'], vals or v

    def run(f, stokes):
        fx_, nov, vals = f
        return run_bf(fx_, stokes, vals, nov)

    fa = fixture('added', 'I', extra_keys=['2025-02-01T00'])
    ra, repa = run(fa, 'I')
    check('a window of a night added after the attempt (entry and target newer, the night in no record) is ignored',
          ra is not None and repa['added_after'] == 1 and [r[3] for r in ra] == [r[3] for r in ri], repa)
    st = lambda f: os.path.join(f['run_dir'], 'refusals', f'{CELL}_searchtier_excluded.csv')
    sub = lambda f, k, s='I': os.path.join(f['tree'], 'subtracted', f'{k}_{s}_sub_{BAND}.fits')
    # (name, Stokes, the fixture's simulate arguments, its edit (before the ctime pause), its edit after the pause, want)
    cases = {
        'rows of the rule before 2026-10-30 (7 fields)':
            ('I', {}, lambda f: _edit(st(f), lambda rr: [r[:6] + r[7:] for r in rr]), None, 'rule before 2026-10-30'),
        'a search-tier value off by 0.1 (its printed precision)':
            ('I', {}, lambda f: _edit(st(f), lambda rr: [r[:4] + [f'{float(r[4]) + 0.1:.1f}'] + r[5:] for r in rr]), None,
             'does not reproduce'),
        'a beam ratio off by 0.01':
            ('I', {}, lambda f: _edit(os.path.join(f['run_dir'], 'refusals', f'{CELL}_beam_excluded.csv'),
                                      lambda rr: [r[:3] + [f'{float(r[3]) + 0.01:.2f}'] + r[4:] for r in rr]), None,
             'does not reproduce'),
        'a V sanity median off by 0.1 mJy':
            ('V', {}, lambda f: _edit(os.path.join(f['run_dir'], 'refusals', f'{CELL}_sanity_V_excluded.csv'),
                                      lambda rr: [r[:4] + [f'{float(r[4]) + 0.1:.1f}'] + r[5:] for r in rr]), None,
             'does not reproduce'),
        'a window target with an mtime after the first tag':
            ('I', {}, lambda f: os.utime(os.path.realpath(sub(f, keys[3], 'V')), (LATER,) * 2), None, 'changed after'),
        'a window target replaced by a copy that keeps its mtime (ctime newer only)':
            ('I', {}, None, lambda f: _replace_keep_mtime(os.path.realpath(sub(f, keys[5]))), 'changed after'),
        'a window link re-pointed to an old target (the link\'s ctime newer only)':
            ('I', {}, None, lambda f: _repoint(sub(f, keys[6])), 'changed after'),
        'the V Master replaced by a copy that keeps its mtime (I job)':
            ('I', {}, None, lambda f: _replace_keep_mtime(f['masters'][1]), 'changed after'),
        'an I Master with an mtime after the first tag (V job)':
            ('V', {}, lambda f: os.utime(f['masters'][0], (LATER,) * 2), None, 'changed after'),
        'a V Master with an mtime after the first tag (V job)':
            ('V', {}, lambda f: os.utime(f['masters'][1], (LATER,) * 2), None, 'changed after'),
        'the subtracted/ directory changed after the first tag with no night added':
            ('I', {}, None, lambda f: (open(os.path.join(f['tree'], 'subtracted', 'x.tmp'), 'w').close(),
                                       os.remove(os.path.join(f['tree'], 'subtracted', 'x.tmp'))), 'subtracted changed'),
        'a frame without a V window in a tree changed since the attempt':
            ('V', dict(extra_keys=['2025-02-01T00']), None,
             lambda f: (os.remove(sub(f, keys[10], 'V')),), 'without a V window'),
        'a window rebuilt after the attempt, of a night it recorded (an engine residual failure, rebuilt)':
            ('I', dict(image_omit=[keys[12]], resid_omit=[keys[12]], summary_less=1), None,
             lambda f: (os.utime(sub(f, keys[12]), (LATER,) * 2, follow_symlinks=False),
                        os.utime(os.path.realpath(sub(f, keys[12])), (LATER,) * 2)), 'of a night it recorded'),
        'a frame of the tree the records do not place (its image row gone)':
            ('I', {}, lambda f: _edit(os.path.join(f['run_dir'], 'v_deep_images.csv'),
                                      lambda rr: [r for r in rr if r[2] != keys[5]]), None, 'do not place'),
        'two attempt tags':
            ('I', {}, lambda f: _edit(st(f), lambda rr: rr[:-1] + [rr[-1][:-1] + ['20261121T000000']]), None,
             'not one whole-cell search'),
        'two Run directories':
            ('I', {}, lambda f: os.makedirs(f['run_dir'] + 'x'), None, '2 transients/Run_* directories'),
        'the job log\'s epoch count off by one':
            ('I', {}, lambda f: _append_log(f, f'  {LST} {BAND}: 3 epochs -> 0 candidates  (0 gate-ledger rows, 3 image '
                                               f'rows)  (1.0 min)'), None, 'summary counts'),
        'an incremental line in the job log':
            ('I', {}, lambda f: _append_log(f, f'  {LST} {BAND}: INCREMENTAL - 1 listed epoch(s) to build and search'), None,
             'incremental'),
        'a V sanity gate that did not run (V job)':
            ('V', {}, lambda f: _append_log(f, f'  {LST} {BAND}: {GP.TENMIN_V_SANITY_FAILED} (boom)'), None, 'did not run'),
        'sanity_V rows in an I job':
            ('I', {}, lambda f: _write_rows(os.path.join(f['run_dir'], 'refusals', f'{CELL}_sanity_V_excluded.csv'),
                                            [[LST, BAND, keys[0], '500.0', '100.0', f['tag']]]), None, 'sanity_V refusals'),
        'a job log without the line of the refinement setting (P3_REFINE_OFF=1)':
            ('I', dict(settings=[SETTINGS[2]]), None, None, 'engine setting'),
        'a job log without the line of the elevation floor':
            ('V', dict(settings=[SETTINGS[0]]), None, None, 'engine setting'),
        'a record already present':
            ('I', {}, lambda f: GP.append(f['run_dir'], ri), None, 'nothing to backfill'),
        'a job log line of a window whose stage-1 rms the engine could not read':
            ('I', {}, lambda f: _append_log(f, f'  {LST} {BAND} {keys[6]}: {GP.TENMIN_UNREADABLE} (OSError()) - frame keeps '
                                               f'no rms'), None, 'cannot be told'),
        'an archived residual older than the attempt\'s first tag':
            ('I', {}, lambda f: os.utime(glob.glob(os.path.join(f['resid_dir'], f'*_redo_resid_{BAND}.fits'))[0], (OLD, OLD)), None,
             'older than the attempt'),
        'an archived residual beyond the beam gate\'s survivors (a beam-refused frame archived)':
            ('V', dict(resid_extra=[keys[2]]), None, None, 'not the beam gate'),
    }
    built = {what: fixture(f'case{i:02d}', c[0], **c[1]) for i, (what, c) in enumerate(cases.items())}
    for what, (s, _, pre, _, _) in cases.items():
        if pre:
            pre(built[what][0])
    cut = max(f[0]['cut'] for f in built.values())
    while time.time() < cut + 1.5:                     # the ctime edits come after every attempt's first tag
        time.sleep(0.1)
    for what, (s, _, _, post, _) in cases.items():
        if post:
            post(built[what][0])
    for what, (s, _, _, _, want) in cases.items():
        r, rep = run(built[what], s)
        check(f'refused: {what}', r is None and want in rep.get('refused', ''), rep.get('refused'))
    # the archived residuals' own pins
    fv = fixture('arc', 'V')
    k0 = sorted(GP.tenmin_resid_entries(fv[0]['att'], fv[0]['run_dir'], CELL, 'V', BAND)[1])[0]
    arc_cases = {
        'a V frame rms of an archived V residual off by 1e-4 (relative)': (stub_arc(v, 'V', rel=1e-4), 'differs'),
        'an archived residual of another Master digest': (stub_arc(v, 'V', dig={k0: 'other'}), 'MSTRDIG'),
        'archived residuals of two code versions': (stub_arc(v, 'V', git={k0: 'deadbee'}), 'code versions'),
    }
    for what, (arc, want) in arc_cases.items():
        r, rep = run_bf(fv[0], 'V', v, kw['no_v'], archived=arc)
        check(f'refused: {what}', r is None and want in rep.get('refused', ''), rep.get('refused'))
    # a population frame the archived residuals lack while every other record agrees: the tree, the image ledger and the
    # job log's count all without it, the refusals as the engine wrote them over the population that held it
    x = keys[14]
    fd = fixture('dropped', 'I', vals=flat, tree_omit=[x], image_omit=[x], summary_less=1)
    shutil.copyfile(os.path.join(fd[0]['resid_dir'], f'{x}_I_redo_resid_{BAND}.fits'), os.path.join(T, 'held.fits'))
    os.remove(os.path.join(fd[0]['resid_dir'], f'{x}_I_redo_resid_{BAND}.fits'))
    rk, repk = run(fd, 'I')                            # the archived set agrees with the records: accepted
    held = os.path.join(fd[0]['resid_dir'], f'{x}_I_redo_resid_{BAND}.fits')
    shutil.copyfile(os.path.join(T, 'held.fits'), held)
    os.utime(held, (fd[0]['cut'] + 5,) * 2)
    rd_, repd = run(fd, 'I')
    check('a population frame dropped from every record but the archived residuals (the refused sets and their printed values '
          'unchanged: the same frames accepted without it) refuses through the membership of the archived I residuals',
          rk is not None and rd_ is None and 'not the beam gate\'s survivors' in repd.get('refused', '')
          and x in repd.get('refused', ''), (repk.get('refused'), repd.get('refused')))
    flat_kw = dict(stale=[], no_v=[], drop=[], sanity10=[])
    flat0 = {k: dict(x, I=0.30, V=0.10, area=0.05, vu=0.1) for k, x in v.items()}
    r1, rep1 = run(fixture('no_rows_clause', 'I', vals=flat0, **flat_kw), 'I')
    r2, rep2 = run(fixture('no_rows_no_clause', 'I', vals=flat0, clause=False, **flat_kw), 'I')
    check('no search-tier refusal: accepted with the job log\'s extraction-refusal clause (code of 2026-11-08 on), refused '
          'without it (the rule cannot be told); with no refusal anywhere every gate is pinned by the archived residuals alone',
          r1 is not None and r2 is None and 'cannot be told' in rep2.get('refused', '')
          and set(map(tuple, rep1['pinned'].values())) == {('membership:iresid',)},
          (rep1.get('refused'), rep1.get('pinned'), rep2.get('refused')))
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


def test_measure_and_step(T):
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
        _fits(os.path.join(sd, f'{k}_I_sub_{BAND}.fits'), a, BMAJ=area[0], BMIN=area[1])
        _fits(os.path.join(sd, f'{k}_V_sub_{BAND}.fits'), b, BMAJ=area[0], BMIN=area[1])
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
    masters_at(os.path.join(root, f'coadd_{LST}', CELL, 'coadd_final'))
    fx = simulate(os.path.join(T, 'step_sim'), 'I', vals)            # the records the engine writes for these values
    pub = os.path.join(root, 'search_B', f'{CELL}_I')
    shutil.copytree(fx['att'], pub)
    arc = GP.tenmin_archived(None, 25.0)(dict((k, p) for k, (p, _) in GP.tenmin_resid_entries(
        pub, fx['run_dir'], CELL, 'I', BAND)[1].items()), False)
    check('tenmin_archived (header only): each archived residual\'s MSTRDIG and GITTAG',
          len(arc) == len(vals) - 1 and all(x['MSTRDIG'] == CONSTDIG['I'] and x['GITTAG'] == GITTAG and x['vu'] is None
                                 for x in arc.values()), arc)
    out = os.path.join(T, 'out')
    env = dict(os.environ, NUMPY_MADVISE_HUGEPAGE='0')
    # the write runs below re-point paths.SUBLST_ROOT to the scratch tree: an explicit arm makes them another command form
    # than the backfill key's (cli.PERHOUR_BACKFILLS), so they hold no key and gate G3 decides alone
    NOKEY = ('--sublst-arm', 'B')

    def cli(*a, cells=f'{CELL}_I'):
        p = subprocess.run([sys.executable, '-m', 'exopipe.phase3', 'search', '--tier', 'sublst', '--cells', cells,
                            '--cores', 'none', '--set', f'paths.SUBLST_ROOT={root}', '--out', out] + list(a), cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=600)
        return p.returncode, p.stdout + p.stderr

    def unit():
        p = os.path.join(out, '_records', 'search', f'gate-backfill_sublst-B_{CELL}_I.json')
        return json.load(open(p)) if os.path.exists(p) else {}
    rc, txt = cli('--stages', 'gate-backfill')
    rep_p = os.path.join(out, 'gate_backfill', f'{CELL}_I', GP.FILE)
    u = unit()
    check('the step, report only: exit 0, the rows under --out/gate_backfill/<cell>_<S>/ (content-tested), every gate pinned, '
          'the published attempt untouched', rc == 0 and os.path.exists(rep_p) and u.get('status') == 'done'
          and all(t['passed'] for t in u.get('tests', [])) and not u['meta']['gate_backfill']['unpinned']
          and not os.path.exists(os.path.join(fx['run_dir'].replace(fx['att'], pub), GP.FILE)),
          (rc, txt[-1500:], u.get('reason')))
    rows = list(csv.DictReader(open(rep_p))) if os.path.exists(rep_p) else []
    check('the report\'s rows: search tier I / V and beam, basis backfill, the median of the engine\'s expression over the '
          'windows\' own values', [r['gate'] for r in rows] == ['search_tier_I', 'search_tier_V', 'beam']
          and rows[0]['median'] == repr(float(np.median(sorted(vals[k]['I'] for k in vals))))
          and all(r['basis'] == 'backfill' for r in rows), rows)
    log = os.path.join(pub, f'{CELL}.log')
    keep = open(log).read()
    with open(log, 'a') as fh:
        fh.write(f'  {LST} {BAND}: INCREMENTAL - 1 listed epoch(s) to build and search\n')
    rc, txt = cli('--stages', 'gate-backfill')
    stale = glob.glob(rep_p + '.stale-*')
    check('a rerun that refuses the unit renames the earlier accepted report .stale-<UTC> (no accepted report is left)',
          rc == 2 and not os.path.exists(rep_p) and len(stale) == 1, (rc, txt[-800:], stale))
    with open(log, 'w') as fh:
        fh.write(keep)
    run_dir = glob.glob(os.path.join(pub, 'transients', 'Run_*'))[0]
    rc, txt = cli('--stages', 'gate-backfill', '--gate-backfill-write')
    check('the keyed form (the one-time backfill key search:sublst:gate-backfill) with paths.SUBLST_ROOT re-pointed refuses '
          'before the step runs (exit 2) and writes nothing', rc == 2 and 're-point a path' in txt
          and 'search:sublst:gate-backfill' in txt and not os.path.exists(os.path.join(run_dir, GP.FILE)), (rc, txt[-1200:]))
    rc, txt = cli('--stages', 'gate-backfill', '--gate-backfill-write', *NOKEY)
    check('--gate-backfill-write on an attempt under paths.SUBLST_ROOT refuses (gate G3), writes nothing, and counts the unit '
          'refused (not accepted)', rc == 2 and 'PRODUCTION_WRITES' in txt and 'gate-backfill: refused 1' in txt
          and 'accepted' not in txt.split('gate-backfill: ')[-1].split('\n')[0]
          and not os.path.exists(os.path.join(run_dir, GP.FILE)), (rc, txt[-1500:]))
    cp = os.path.join(out, 'search_B', f'{CELL}_I')
    shutil.copytree(pub, cp)
    rc, txt = cli('--stages', 'gate-backfill', '--gate-backfill-write', *NOKEY, '--set', 'search_sublst.BEAM_GATE_MIN_NIGHTS=5')
    crd = glob.glob(os.path.join(cp, 'transients', 'Run_*'))[0]
    check('--gate-backfill-write with a gate key overridden (search_sublst.BEAM_GATE_MIN_NIGHTS) refuses and writes nothing',
          rc == 2 and 'overridden' in txt and not os.path.exists(os.path.join(crd, GP.FILE)), (rc, txt[-1200:]))
    rc, txt = cli('--stages', 'gate-backfill', '--gate-backfill-write', *NOKEY)
    written = list(csv.DictReader(open(os.path.join(crd, GP.FILE)))) if os.path.exists(os.path.join(crd, GP.FILE)) else []
    check('--gate-backfill-write on a copy under --out: the rows appended to its Run directory, equal to the report\'s',
          rc == 0 and [dict(r) for r in written] == [dict(r) for r in rows], (rc, txt[-1500:]))
    rc, txt = cli('--stages', 'gate-backfill', '--gate-backfill-write', *NOKEY)
    again = list(csv.DictReader(open(os.path.join(crd, GP.FILE))))
    check('a second write: the complete record is left as it is (present)',
          rc == 0 and len(again) == len(written) and 'present' in txt, (rc, txt[-800:]))
    with open(os.path.join(crd, GP.FILE), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(GP.COLS)
        w.writerow([written[2][c] for c in GP.COLS])            # the beam row only
    rc, txt = cli('--stages', 'gate-backfill', '--gate-backfill-write', *NOKEY)
    check('a partial record (the beam row only) refuses: a backfill never completes it',
          rc == 2 and 'partial record' in txt and len(list(csv.reader(open(os.path.join(crd, GP.FILE))))) == 2,
          (rc, txt[-800:]))
    shutil.copyfile(stale[0], rep_p)                             # an earlier report of the unit, then a report-only rerun
    n_stale = len(glob.glob(rep_p + '.stale-*'))
    time.sleep(1.1)                                              # a new .stale-<UTC> name
    rc, txt = cli('--stages', 'gate-backfill')
    check('a report-only rerun refused before the reconstruction (the partial record) also renames the earlier report '
          '.stale-<UTC>', rc == 2 and not os.path.exists(rep_p) and len(glob.glob(rep_p + '.stale-*')) == n_stale + 1,
          (rc, txt[-800:]))
    rc, txt = cli('--stages', 'gate-backfill', '--workers', '7')
    check('--workers 7: refused (at most 6 readers)', rc == 2 and 'at most 6' in txt, (rc, txt[-600:]))
    rc1, t1 = cli('--stages', 'gate-backfill,preflight')
    rc2, t2 = cli('--stages', 'preflight', '--gate-backfill-write', '--dry-run')
    check('the stage runs alone, and --gate-backfill-write needs it', rc1 == 2 and 'runs alone' in t1
          and rc2 == 2 and 'switch of --stages gate-backfill' in t2, (t1[-600:], t2[-600:]))


REAL = '/lustre/gh/main/phase3/sublst/search_B/10h_41MHz_{}'


def _copy_records(src, dst, cell, stokes):
    """The attempt's records copied; its archived residuals linked (read in place)."""
    rd = glob.glob(os.path.join(src, 'transients', 'Run_*'))[0]
    drd = os.path.join(dst, 'transients', os.path.basename(rd))
    os.makedirs(os.path.join(drd, 'refusals'))
    for p in glob.glob(os.path.join(rd, 'refusals', f'{cell}_*_excluded.csv')):
        shutil.copyfile(p, os.path.join(drd, 'refusals', os.path.basename(p)))
    shutil.copyfile(os.path.join(rd, 'v_deep_images.csv'), os.path.join(drd, 'v_deep_images.csv'))
    shutil.copyfile(os.path.join(src, f'{cell}.log'), os.path.join(dst, f'{cell}.log'))
    kind = GP.TENMIN_RESID[stokes]
    os.makedirs(os.path.join(dst, os.path.basename(rd)))
    os.symlink(os.path.join(src, os.path.basename(rd), kind), os.path.join(dst, os.path.basename(rd), kind))


def test_real_attempt(T):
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
        _copy_records(REAL.format(s), dst, cell, s)
        t0 = time.time()
        m = GP.tenmin_measure(mtree, '41MHz', mI, mV, 25.0, threads=4, cache=cache, vu_all=True)
        res[s] = GP.backfill_tenmin_attempt(dst, cell, s, tree, (mI, mV), m, lambda k: False, (2.0, 5), (1.5, 5), (3.0, 5),
                                            GP.tenmin_archived(mI, 25.0, threads=4), min_elevation=25.0) \
            + (time.time() - t0,)
    (ri, repi, ti), (rv, repv, tv) = res['I'], res['V']
    n = lambda rep, g: rep.get(g, {}).get('refused')
    check(f'real attempts {cell} I and V (records copied; archived residuals, windows and Masters read in place; I {ti:.0f} s, '
          f'V {tv:.0f} s): accepted, the refusals of the search tier (I {n(repi, "search_tier_I")}, V {n(repi, "search_tier_V")}), '
          f'beam ({n(repi, "beam")}) and V sanity ({n(repv, "v_sanity")}) reproduced; every gate pinned by the archived '
          f'residuals ({repi.get("resid", {}).get("n")} I, {repv.get("resid", {}).get("n")} V; the V frame rms of each archived V '
          f'residual within {repv.get("vresid_vu_max_rel_diff")!r} relative of the reconstruction); MSTRDIG equal, GITTAG '
          f'{repi.get("gittag")}; the V job read no window again (its reader points at no tree)',
          ri is not None and rv is not None and [x[2] for x in rv] == ['search_tier_I', 'search_tier_V', 'beam', 'v_sanity']
          and [x[3:9] for x in ri] == [x[3:9] for x in rv[:3]] and not repi['unpinned'] and not repv['unpinned']
          and repi['mstrdig'] == repv['mstrdig'] == 'equal', (repi.get('refused'), repv.get('refused')))


def main():
    global T
    T = tempfile.mkdtemp(prefix='exopipe3_tests_gate_population_tenmin_backfill_')
    try:
        for t in (test_reconstruction, test_measure_and_step, test_real_attempt):
            d = os.path.join(T, t.__name__)
            os.makedirs(d)
            t(d)
    finally:
        shutil.rmtree(T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
