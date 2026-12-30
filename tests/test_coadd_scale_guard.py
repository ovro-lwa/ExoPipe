#!/usr/bin/env python3
"""STANDING TEST (data-free) - a night's product and a Master of two flux-scale versions are never combined.

The co-adds of 2026-12-29 carry one number per LST hour and band in their pixels and name its version in HRSCVER; the installed
ones carry no such card. lib/masters/loo_link.scale_mix compares the version of every product a step combines with a Master and
names both versions and the files. For every place that calls it: the mix is refused, and the same inputs of one version - all
installed, or all new - pass:
  the rule        scale_mix / refuse_mix: paths and (path, header) pairs, no card = 'installed'
  the search      deep_search.run_deep_cell itself, up to its first use of a residual: each night's I and V residual, the V Master, a
                  10-minute bin Master, an append on stored noise maps (and medians) of another version; the wideband members
  its products    the stored noise map and the archived frame carry the version; a frame of installed Masters is unchanged
  admitted nights lib/search/admitted.nights; admit_stages.admit_gates; the content tests of an admitted night and of an epoch
  the epoch gate  epoch_gate.evaluate_cell, coadd._epoch_content_check, and the install (its staging removed, the cell untouched)
  10-minute       the residual of a night that is not in the window Masters (gate N-9) and the content tests of a window

Run standalone:  python tests/test_coadd_scale_guard.py [name ...]
"""
import ast
import csv
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, 'tests')]
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
SITE = '/lustre/gh/main/exopipe_ops/exopipe3_site.py'           # absent on a data-free machine: no site file ('') is loaded
os.environ.setdefault('EXOPIPE3_SITE', SITE if os.path.isfile(SITE) else '')
TMP = tempfile.mkdtemp(prefix='coadd_scale_guard_')
os.environ['P3_FLOW_ROOT'] = os.path.join(TMP, 'work')          # read when the engine is imported

import numpy as np                                                    # noqa: E402
from astropy.io import fits                                           # noqa: E402

import test_frame_names as FN                                         # noqa: E402
import test_sublst_nonmember as SN                                    # noqa: E402
from exopipe.phase3 import tenmin_frames as TF                        # noqa: E402
from exopipe.phase3.core import validate                              # noqa: E402
from exopipe.phase3.lib.install import install as INS                 # noqa: E402
from exopipe.phase3.lib.masters import (admit as A, admit_stages as AS, coadd as C, deep_stages as DS,       # noqa: E402
                                        epoch_gate as EG, loo_link as LL, night_image_gate as NG, tests as MT)
from exopipe.phase3.lib.search import admitted as ADS, deep_search as E, gate_population as GP, removal_rules as RR   # noqa: E402

NEW = 'hour-numbers-v1'
INSTALLED = "'installed' (no HRSCVER)"
LST, SC = '05h', '55MHz'
NIGHTS = ('2025-01-01', '2025-01-02', '2025-01-03')
RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + ('' if cond else f'  [{str(detail)[:600]}]'), flush=True)


def names_both(msg, *files):
    """The refusal names both versions and every file given."""
    return repr(NEW) in msg and INSTALLED in msg and all(f in msg for f in files)


def write(path, ver=None, seed=0, n=32, data=None, **cards):
    h = FN.wcs_header()
    for k, v in dict(dict(CONSTDIG='c' * 32, COADDOP='ivw-mean-v3', BMAJ=0.4, BMIN=0.3, BPA=10.0), **cards).items():
        h[k] = v
    if ver:
        h['HRSCALE'], h['HRSCERR'], h['HRSCVER'] = 0.93, 0.01, ver
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if data is None:
        data = np.random.default_rng(seed).normal(0, 1, (n, n)).astype(np.float32)
    fits.writeto(path, data, h, overwrite=True)
    return path


def setver(path, ver):
    with fits.open(path, mode='update', memmap=False) as hd:
        if ver:
            hd[0].header['HRSCVER'] = ver
        else:
            hd[0].header.remove('HRSCVER', ignore_missing=True)


def message(fn, *a, **k):
    try:
        fn(*a, **k)
    except (RuntimeError, OSError) as e:
        return str(e)
    return ''


def cell(root, ver, scope=SC):
    """<root>/<LST>_<scope>: the I and V Masters and the I and V residuals of NIGHTS, all of one version. Returns {name: path}."""
    cd = os.path.join(root, f'{LST}_{scope}')
    out = {v: write(f'{cd}/coadd_final/{v}_{scope}.fits', ver, 1) for v in ('I_deep_Taper_R075', 'I_deep_Taper_R0', 'V_deep_Taper_R0')}
    for j, d in enumerate(NIGHTS):
        for st in ('I', 'V'):
            out[f'{d}_{st}'] = write(f'{cd}/subtracted/{d}_{st}_sub_{scope}.fits', ver, 10 + j)
    return dict(out, cell=cd)


def test_rule():
    d = os.path.join(TMP, 'rule')
    m, a, b = (write(f'{d}/{n}.fits', v) for n, v in (('master', NEW), ('new', NEW), ('old', None)))
    m0 = write(f'{d}/master0.fits')
    check('scale_mix: one version passes (new with new, installed with installed)',
          LL.scale_mix(m, None, [a, (a, fits.getheader(a))]) is None and LL.scale_mix(m0, None, [b]) is None)
    w, w0 = LL.scale_mix(m, None, [a, b]) or '', LL.scale_mix(m0, fits.getheader(m0), [(a, fits.getheader(a)), b]) or ''
    check('scale_mix: the two versions, the Master and only the files of the other version are named, both ways',
          names_both(w, m, b) and a not in w and names_both(w0, m0, a) and b not in w0, (w, w0))
    msg = message(LL.refuse_mix, '05h 55MHz', m, None, [b])
    check('refuse_mix raises with the cell named', msg.startswith('05h 55MHz: two flux scales') and msg.endswith('REFUSING'), msg)


class Passed(Exception):
    pass


def engine(root, scope=SC, run_files=None, mod=E, **kw):
    """The search engine itself on the synthetic cell, up to the first step after its flux-scale check: '' when that step is reached,
    else the refusal. ``run_files(run_root)`` puts the base attempt's files of an append in place; ``mod``: the engine's module."""
    def stop(*a, **k):
        raise Passed
    env = dict(P3_ALLOW_OLD_MASTERS='1', P3_COADD_ROOT=root, P3_STAGING_ROOT=os.path.join(root, 'staging'))
    keep = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    rr = os.path.join(root, 'staging', 'transients', 'Run_GUARD')
    shutil.rmtree(rr, ignore_errors=True)
    if run_files:
        run_files(rr)
    try:
        with SN.Patch((mod, 'fit_empirical_beam', lambda *a, **k: (8.0, 6.0, 0.0, 0.0)), (mod, '_mstruct_maps', lambda *a, **k: (None, None)),
                      (mod, '_x2_copy', stop), (mod, '_load', lambda p: np.squeeze(fits.getdata(p)).astype(float)),
                      (mod, 'DEEP_MIN_EPOCHS', 1), (mod, 'MIN_EPOCHS', 1), (mod, 'WORKROOT', os.path.join(root, 'work'))):
            mod.run_deep_cell(LST, scope, label='GUARD', **dict(dict(stokes='V'), **kw))
        return 'the engine returned'
    except Passed:
        return ''
    except RuntimeError as e:
        return str(e)
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_search_engine():
    for tag, ver, other in (('installed', None, NEW), ('new', NEW, None)):
        root = os.path.join(TMP, 'engine_' + tag)
        f = cell(root, ver)
        got = engine(root)
        check(f'search: a cell all of the {tag} version passes the check', got == '', got)
        for what in (f'{NIGHTS[1]}_I', f'{NIGHTS[2]}_V', 'V_deep_Taper_R0'):
            setver(f[what], other)
            got = engine(root)
            check(f'search, {tag} I Master: {what} of the other version is refused', names_both(got, f[what], f['I_deep_Taper_R075']), got)
            setver(f[what], ver)
        # 10 minutes: window residuals in their own tree, a bin Master beside them
        tree = os.path.join(root, 'tenmin', f'{LST}_{SC}')
        w = [write(f'{tree}/subtracted/{NIGHTS[0]}T0{k}_{st}_sub_{SC}.fits', ver, k) for k in range(3) for st in 'IV']
        b = write(f'{tree}/bin_masters/bin_I_w0.fits', ver)
        with SN.Patch((TF, 'tenmin_root', lambda: os.path.join(root, 'tenmin'))):
            got = engine(root, cadence='10min')
            check(f'search at 10 minutes: windows of the {tag} version pass', got == '', got)
            for p in (w[2], b):
                setver(p, other)
                got = engine(root, cadence='10min')
                check(f'search at 10 minutes, {tag} Master: {os.path.basename(p)} of the other version is refused',
                      names_both(got, p, f['I_deep_Taper_R0']), got)
                setver(p, ver)

        # an append: judged and normalised by what its base attempt stored
        def base(map_ver, median=None, vsanmed=None):
            def put(rr):
                if map_ver != 'none':
                    write(f'{rr}/sigstack/{LST}_{SC}_V_sigstack.fits', map_ver)
                if median is not None or map_ver == 'none':
                    os.makedirs(rr, exist_ok=True)
                    GP.append(rr, [GP.row(LST, SC, 'beam', NIGHTS, 30.0, 1.5, 3, 'applied', 'search', 'A'),
                                   GP.row(LST, SC, 'v_sanity', NIGHTS, median, 3.0, 5, 'applied' if median else 'below-minimum', 'search', 'A')])
                if vsanmed:
                    with open(f'{rr}/{RR.FRAME_NOISE}', 'w', newline='') as fh:
                        wr = csv.DictWriter(fh, fieldnames=RR.FRAME_NOISE_COLS, restval='')
                        wr.writeheader()
                        wr.writerow(dict(lst=LST, scope=SC, stokes='V', date=NIGHTS[0], population='1', vsanmed_jy='0.07'))
            return put
        inc = dict(included_dates=[NIGHTS[2]])
        got = engine(root, run_files=base(ver, 0.07), **inc)
        check(f'append: noise maps and medians of the {tag} version pass', got == '', got)
        got = engine(root, run_files=base(other, 0.07), **inc)
        check(f'append, {tag} Master: a stored noise map of the other version is refused', names_both(got, '_V_sigstack.fits'), got)
        got = engine(root, run_files=base(other, 0.07))
        check('a whole-cell search does not read the stored map: passes', got == '', got)
        got = engine(root, run_files=base('none'), **inc)
        check(f'append, {tag} Master, no map and no flux median (a beam area only): passes', got == '', got)
        for kind, put in (('gate_population.csv', base('none', 0.07)), ('frame_noise.csv', base('none', None, 0.07))):
            got = engine(root, run_files=put, **inc)
            check(f'append, {tag} Master, a flux median in {kind} without a map: ' + ('refused' if ver else 'passes, as before'),
                  ('two flux scales' in got and repr(NEW) in got and kind in got) if ver else got == '', got)


def test_frames_only_append():
    """lib/frames/deep_step copies the published attempt's gate populations, not its noise map, into the attempt of a frames-only append."""
    import importlib.util
    from exopipe.phase3.lib.frames import deep_seam
    src = open(E.__file__).read()
    p = os.path.join(TMP, 'frames_only_engine.py')
    with open(p, 'w') as fh:
        fh.write(src if deep_seam.has_keyword(ast.parse(src)) else deep_seam.propose(src))
    spec = importlib.util.spec_from_file_location('frames_only_engine', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = os.path.join(TMP, 'frames_only')
    f = cell(root, NEW)

    def put(rr):
        os.makedirs(rr)
        GP.append(rr, [GP.row(LST, SC, 'v_sanity', NIGHTS, 0.07, 3.0, 5, 'applied', 'search', 'A')])
    kw = dict(run_files=put, mod=mod, included_dates=[NIGHTS[2]])
    got = engine(root, frames_only=True, **kw)
    check('a frames-only append reads no flux median: the copied populations alone do not refuse it', got == '', got)
    check('the same files, a search append: refused', 'two flux scales' in engine(root, frames_only=False, **kw))
    setver(f[f'{NIGHTS[2]}_V'], None)
    got = engine(root, frames_only=True, **kw)
    check('a frames-only append with a night of the other version: refused', names_both(got, f[f'{NIGHTS[2]}_V']), got)


def source_lines(first, n):
    """``n`` lines of the engine's source from the one that starts with ``first``, dedented."""
    import inspect
    import textwrap
    src = inspect.getsource(E.run_deep_cell).split('\n')
    i = [j for j, x in enumerate(src) if x.strip().startswith(first)]
    assert len(i) == 1, (first, i)
    return textwrap.dedent('\n'.join(src[i[0]:i[0] + n]))


def test_wideband_members():
    root = os.path.join(TMP, 'wideband')
    members = ('41MHz', '46MHz')
    code = source_lines('_wbm = [', 2)
    for ver, other in ((None, NEW), (NEW, None)):
        mp = write(f'{root}/{LST}_Green/coadd_final/I_deep_Taper_R075_Green.fits', ver)
        ps = [write(f'{root}/{LST}_{m}/coadd_final/I_deep_Taper_R075_{m}.fits', ver) for m in members]

        def go():
            return message(exec, code, dict(coadd_root=lambda: root, lst=LST, scope='Green', mI=mp, hdr0=fits.getheader(mp), os=os,
                                            _LK=LL, _recs=dict.fromkeys(members + ('50MHz',))))      # 50MHz: no Master (refused elsewhere)
        got = go()
        check(f'wideband: members of its own version ({ver or "installed"}) pass', got == '', got)
        setver(ps[1], other)
        got = go()
        check(f'wideband: a member of another version ({other or "installed"}) is refused', names_both(got, mp, ps[1]) and ps[0] not in got, got)


def test_products_carry_the_version():
    d = os.path.join(TMP, 'carry')
    maps = {}
    for ver in (None, NEW):
        hdr0 = fits.getheader(write(f'{d}/master.fits', ver, NCOADD=3))
        p = E._write_sigstack(np.ones((8, 8)), hdr0, f'{d}/{ver}', LST, SC, 'V')
        maps[ver] = fits.getheader(p)
    check('stored noise map: the version of its Master, and no card with an installed one',
          LL.scale_version(maps[NEW]) == NEW and 'HRSCVER' not in maps[None]
          and [str(c) for c in maps[NEW].cards if c.keyword != 'HRSCVER'] == [str(c) for c in maps[None].cards], repr(maps[NEW]))
    FN.T = os.path.join(d, 'frames')
    hrsc = {'HRSCALE': (0.93, 'number'), 'HRSCERR': (0.01, 'sigma'), 'HRSCVER': (NEW, 'version')}
    old = list(FN.PROV)
    FN.PROV.update(hrsc)
    a, b, t = FN.frame_header('installed', old), FN.frame_header('new', list(FN.PROV)), FN.frame_header('ten', list(FN.PROV), cadence='10min')
    check('deep frame: the residual\'s HRSC* cards, and none of an installed residual\'s; no other card differs; 10 minutes: none',
          all(b.get(k) == v[0] for k, v in hrsc.items()) and not any(k in a or k in t for k in hrsc)
          and {k for k in b if k not in hrsc and b[k] != a.get(k)} <= {'PRODNAME', 'GITTAG', 'HISTORY', 'COMMENT'}, repr(b))
    new = a.copy()
    out, carried, dropped = E.merged_archive_header(new, b, 'old frame')
    check('a superseded frame\'s HRSC* cards are dropped when the new frame has none (never another flux scale\'s)',
          set(hrsc) <= set(dropped) and not set(hrsc) & set(carried) and not any(k in out for k in hrsc), (carried, dropped))
    out, carried, dropped = E.merged_archive_header(b, a, 'old frame')
    check('and written when the new frame has them', out['HRSCVER'] == NEW and not dropped, (carried, dropped))


def test_admitted_nights():
    for tag, ver, other in (('installed', None, NEW), ('new', NEW, None)):
        root = os.path.join(TMP, 'admitted_' + tag)
        f = cell(root, ver)
        for d in NIGHTS[:2]:
            for st in 'IV':
                with fits.open(f[f'{d}_{st}'], mode='update', memmap=False) as hd:
                    hd[0].header['ADMITTED'], hd[0].header['ADMITREF'] = True, 'c' * 32
        cdg, md5 = A.master_identity(f['cell'])
        with open(f['cell'] + '/coadd_final/admissions.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=AS.ADMISSION_COLS, restval='')
            w.writeheader()
            for d in NIGHTS[:2]:
                w.writerow(dict(date=d, verdict='admitted', reference_constdig=cdg, reference_md5=md5, v_products='admitted'))
        setver(f[f'{NIGHTS[1]}_V'], other)
        with SN.Patch((ADS, 'policy', lambda: 'admitted')):
            ok, bad = ADS.nights(f['cell'], SC)
        check(f'admitted nights, {tag} Master: a night of its version is accepted, one with a product of the other is refused',
              set(ok) == {NIGHTS[0]} and set(bad) == {NIGHTS[1]} and names_both(bad[NIGHTS[1]], f[f'{NIGHTS[1]}_V']), (ok, bad))
        r = {d: [MT.admitted_cards(f[f'{d}_{st}']) for st in 'IV'] for d in NIGHTS[:2]}
        check(f'content test of an admitted night, {tag} Master: the same verdicts',
              all(x[0] for x in r[NIGHTS[0]]) and r[NIGHTS[1]][0][0] and not r[NIGHTS[1]][1][0]
              and names_both(r[NIGHTS[1]][1][2], f[f'{NIGHTS[1]}_V']), r)

        # the admission itself: shflux.bake writes no version, so only an installed Master takes a night
        ents = [dict(stokes=v[0], var=v, path=f[v], factor=1.0, constdig=cdg, mdwarp=False, data=None, header=fits.Header())
                for v in ('I_deep_Taper_R075', 'V_deep_Taper_R0')]
        from exopipe.phase3.lib.flow import steps_deep as FSD
        fails = []
        with SN.Patch((AS, 'prep_changed', lambda p: []), (AS, 'guard_median', lambda c: (0.0, 'test')),
                      (A, 'reference_problems', lambda *a: []), (FSD, 'admit_signature', lambda p: 'sig'),
                      (DS, 'bake_factor', lambda *a: (1.0, 'test'))):           # the number is 1: no other gate sees the version
            AS.admit_gates(f'{LST}_{SC}', f['cell'], {}, {'meta': {'admit': {'reference_signature': 'sig'}}}, ents,
                           lambda g, why: fails.append((g, why)), write=False)
        check(f'admission into the {tag} Masters: ' + ('refused for I and V, by the version' if ver else 'passes'),
              ([g for g, _w in fails] == ['admit.flux_version'] * 2 and all(names_both(w, e['path']) for (_g, w), e in zip(fails, ents)))
              if ver else not fails, fails)


def sky(seed):
    """A Master with 100 compact sources (the epoch content test needs 20), Jy/beam."""
    m = np.random.default_rng(seed).normal(0, 0.01, (128, 128))
    m[22:112:9, 22:112:9] += 5.0
    return m


def test_epoch_gate_and_install():
    for tag, ver, other in (('installed', None, NEW), ('new', NEW, None)):
        root = os.path.join(TMP, 'epoch_' + tag, f'{LST}_{SC}')
        m = sky(1).astype(np.float32)
        gen = {}
        for v in ('I_deep_Taper_R075', 'V_deep_Taper_R0'):
            gen[v] = write(f'{root}/coadd_final/{v}_{SC}.fits', ver, data=m)
        for j, d in enumerate(NIGHTS):
            for st in 'IV':
                r = np.random.default_rng(20 + j).normal(0, 0.02, m.shape).astype(np.float32)
                gen[f'{d}_{st}_sub'] = write(f'{root}/subtracted/{d}_{st}_sub_{SC}.fits', ver, data=r)
                gen[f'{d}_{st}_epoch'] = write(f'{root}/subtracted/{d}_{st}_epoch_{SC}.fits', ver, data=(m + r).astype(np.float32))
        with open(f'{root}/coadd_final/weights.csv', 'w') as fh:
            fh.write('date,in_master\n' + ''.join(f'{d},1\n' for d in NIGHTS))
        fd, sd = f'{root}/coadd_final', f'{root}/subtracted'
        rows = EG.evaluate_cell(fd, sd, SC)
        check(f'epoch gate, {tag} version: every night judged, and passes', [r['verdict'] for r in rows.values()] == ['pass'] * 3, rows)

        def content(st):
            return C._epoch_content_check(gen[f'{NIGHTS[0]}_{st}_epoch'], gen['I_deep_Taper_R075' if st == 'I' else 'V_deep_Taper_R0'],
                                          gen[f'{NIGHTS[0]}_{st}_sub'], st)
        check(f'epoch content check and the content test of an epoch, {tag} version: pass',
              content('I')[0] and content('V')[0] and MT.identity_and_ratio(gen[f'{NIGHTS[0]}_I_sub'])[0],
              (content('I'), content('V'), MT.identity_and_ratio(gen[f'{NIGHTS[0]}_I_sub'])))

        def install(tgt):
            """install() of the generation ``root`` into an empty cell, its gates (their own tests) patched; its message."""
            def reached(*a):
                raise Passed
            shutil.rmtree(tgt, ignore_errors=True)
            os.makedirs(f'{tgt}/{LST}_{SC}')
            with SN.Patch((INS, '_gates', lambda *a, **k: None), (INS, 'RECORD', os.path.join(TMP, 'install_record.csv')),
                          (NG, 'failed_dates', lambda *a, **k: set()), (C, '_refuse_excluded_constituents', reached)):
                os.environ['P3_ARCHIVE_RUN'] = 'Run_test'
                try:
                    INS.install(f'{LST}_{SC}', root, 'rebuild', rebuild_root=root, root=tgt)
                except Passed:
                    return ''
                except RuntimeError as e:
                    return str(e)
        tgt = os.path.join(TMP, 'install_' + tag)
        got = install(tgt)
        check(f'install, a generation of the {tag} version: its epochs pass and the next gate is reached', got == '', got)
        for what in ('I_sub', 'I_epoch', 'V_sub', 'V_epoch'):
            p = gen[f'{NIGHTS[0]}_{what}']
            setver(p, other)
            c, t = content(what[0]), MT.identity_and_ratio(gen[f'{NIGHTS[0]}_{what[0]}_sub'])
            check(f'{tag} Master, {what} of the other version: the content check and the content test fail, naming both',
                  not c[0] and names_both(c[1], p) and not t[0] and names_both(t[2], p), (c, t))
            if what[0] == 'I':
                got = message(EG.evaluate_cell, fd, sd, SC)
                check(f'{tag} Master, {what} of the other version: the epoch gate refuses the cell', names_both(got, p), got)
            got = install(tgt)
            check(f'{tag} Master, {what} of the other version: the install is refused, its staging removed, the cell untouched',
                  names_both(got, os.path.basename(p)) and os.listdir(f'{tgt}/{LST}_{SC}') == [], (got, os.listdir(f'{tgt}/{LST}_{SC}')))
            setver(p, ver)


def test_ten_minute_windows():
    from exopipe.phase3.lib.masters import tests_sublst as TST
    for tag, ver, other in (('installed', None, NEW), ('new', NEW, None)):
        with SN.Tree(sbs=('18MHz',), stokes=('I',)) as t:
            for q in [t.window('18MHz', 'I', k) for k in t.windows] + [t.master_paths('18MHz', 'I', k)[0] for k in range(6)]:
                setver(q, ver)
            run, _ = t.run(stokes=('I',))
            u = SN.unit(run, '18MHz')
            check(f'window residual, stack and window Master of the {tag} version: written', u.status == 'done' and len(t.residuals()) == 4,
                  (u.status, u.reason))
            p, mp = t.resid('18MHz', 'I', 1), t.master_paths('18MHz', 'I', 1)[0]
            r0 = validate.run('sublst_nonmember_residual', p)[0]
            w0 = TST.window_header_census(t.window('18MHz', 'I', 1), master=mp)
            l0 = TST.loo_residual_identity(p)
            setver(mp, other)
            r1 = validate.run('sublst_nonmember_residual', p)[0]
            w1 = TST.window_header_census(t.window('18MHz', 'I', 1), master=mp)
            with open(t.master_paths('18MHz', 'I', 1)[1], 'a') as fh:         # listed with weight 0: the member form of the test runs
                fh.write(f'{SN.NEW},0.0\n')
            l1 = TST.loo_residual_identity(p)
            check(f'content tests of a window and its residual, {tag} version: no word of a mix; Master of the other version: both named',
                  r0['passed'] and not r1['passed'] and names_both(r1['detail'], p, mp) and 'two flux scales' not in w0[2] + l0[2]
                  and names_both(w1[2], mp) and names_both(l1[2], mp, p), (r0, r1, w0, w1, l0, l1))
        with SN.Tree(sbs=('18MHz',), stokes=('I',)) as t:           # the same number, two versions
            for q in [t.window('18MHz', 'I', k) for k in t.windows] + [t.master_paths('18MHz', 'I', k)[0] for k in range(6)]:
                setver(q, ver)
            setver(t.window('18MHz', 'I', 3), other)
            run, _ = t.run(stokes=('I',))
            u = SN.unit(run, '18MHz')
            check(f'{tag} window Master, a window of the other version: gate N-9 refuses the night, nothing written',
                  u.status == 'refused' and 'N-9' in u.reason and names_both(u.reason, t.window('18MHz', 'I', 3)) and t.residuals() == [],
                  (u.status, u.reason))


def main(argv):
    try:
        for name, fn in list(globals().items()):
            if name.startswith('test_') and callable(fn) and (not argv or name in argv):
                print(f'--- {name}', flush=True)
                try:
                    fn()
                except Exception as e:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    check(f'{name} ran to its end', False, repr(e))
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    bad = [n for n, ok in RESULTS if not ok]
    print(f'\n{len(RESULTS)} checks, {len(bad)} failed')
    for n in bad:
        print('  FAILED:', n)
    return 1 if bad or not RESULTS else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
