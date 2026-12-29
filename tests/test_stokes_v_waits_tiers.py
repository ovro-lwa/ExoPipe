#!/usr/bin/env python3
"""STANDING TEST - the steps after the 10-minute residuals, and the catalog, for a night whose Stokes V waits (V-WAIT), data-free.

tests/test_stokes_v_waits.py holds the state, the record, the chain and the residuals; here, each time against the same night
without a waiting Stokes V:

  1. x2 refine: Stokes I alone while Stokes V waits; later Stokes V in a unit of its own, the same images, Stokes I not touched
  2. wideband groups: the same, from the members' own units
  3. tree: a window is presented with its Stokes I alone (T-3 pairs the others as before); later its Stokes V rows, and the tree is
     the one the batch builder makes of every night
  4. the 10-minute search: the Stokes V unit waits and touches nothing; released, it needs a Stokes V residual of every window; one
     night through the tree, the search and its catalog, subband and wideband: Stokes I runs, Stokes V is recorded as waiting
  5. the catalog: a waiting search is not a missing one; the short-tier decision on a deep refusal gives no verdict on it (not ABSENT)
  6. the one-hour tier: admissions.csv, the search unit, the wideband members, the later Stokes V columns, the reference copy

Run standalone:  python tests/test_stokes_v_waits_tiers.py [test name ...]
"""
import collections
import contextlib
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

import numpy as np                                                                  # noqa: E402
from astropy.io import fits                                                         # noqa: E402

import test_catalog_audit_sublst as AU                                              # noqa: E402
import test_search_sublst_perhour_rerun as SE                                       # noqa: E402
import test_sublst_refine_nonmember as RF                                           # noqa: E402
import test_sublst_tree_nonmember as TR                                             # noqa: E402
import test_sublst_wideband_perhour as WB                                           # noqa: E402
from exopipe.phase3.config import CFG                                               # noqa: E402
from exopipe.phase3.core import fitsio, record, v_state as VS                      # noqa: E402
from exopipe.phase3.core.record import Refusal                                      # noqa: E402
from exopipe.phase3.lib.flow import sublst_nonmember_refine as RN                   # noqa: E402
from exopipe.phase3.lib.frames import tier_sublst as FT                             # noqa: E402
from exopipe.phase3.lib.masters import sublst_nonmember as NM                       # noqa: E402

CURVE = 'xy_20261215'
NEW = VS.State(CURVE, 'fixed', 'none')
WHY = 'V-WAIT: LST x, y, z: Stokes V waits'


@contextlib.contextmanager
def key(name):
    old = CFG.allow_key
    CFG.allow_key = name
    try:
        yield
    finally:
        CFG.allow_key = old


def note(root, lst, night, state):
    VS.write_note(root, lst, night, state, 'test', {'73MHz': WHY})


def got(units):
    return {u.name: u.status for u in units}


def why(units):
    return [(u.name, u.status, u.reason) for u in units]


# =====================================================================================================================
# 1. the x2 refine
# =====================================================================================================================

def test_the_refine_aligns_stokes_i_and_later_stokes_v():
    with RF.stage(flow=(1.0, 0.0)) as s:                                              # never waited: the images to compare with
        s.run()
        ref = {os.path.relpath(p, s.x2root): RF.read(p)[0] for p in s.on_disk()}
    assert len(ref) == 16
    with RF.stage(flow=(1.0, 0.0)) as s, key(RN.PERHOUR_KEY):
        names = {sb: RN.unit_name(RF.LST, sb, RF.NEW) for sb in s.t.sbs}
        note(s.t.root, RF.LST, RF.NEW, VS.WAITING)
        r = s.run()
        assert got(r.units) == {n: 'done' for n in names.values()}, why(r.units)
        assert all(len(u.outputs) == 4 and all(t['passed'] for t in u.tests) for u in r.units), why(r.units)
        assert len(s.on_disk()) == 8 and all('/I/' in p for p in s.on_disk()), s.on_disk()
        first = {p: (os.stat(p).st_mtime_ns, open(p, 'rb').read()) for p in s.on_disk()}
        note(s.t.root, RF.LST, RF.NEW, VS.RELEASED)
        r = s.run()
        assert got(r.units) == {**{n: 'skipped-valid' for n in names.values()}, **{n + '_V': 'done' for n in names.values()}}, why(r.units)
        assert {p: (os.stat(p).st_mtime_ns, open(p, 'rb').read()) for p in first} == first            # Stokes I not touched
        now = {os.path.relpath(p, s.x2root): RF.read(p)[0] for p in s.on_disk()}
        assert sorted(now) == sorted(ref) and all(np.array_equal(now[p], ref[p], equal_nan=True) for p in ref)
        r = s.run()                                                                   # a retry: every unit stands
        assert set(got(r.units).values()) == {'skipped-valid'} and len(r.units) == 4, why(r.units)


# =====================================================================================================================
# 2. the wideband groups
# =====================================================================================================================

def engine_of(t):
    """A stand-in for clv15/phase3_sublst_wideband.py that builds each Stokes whose members have every product under the roots it is
    GIVEN (--root, --x2-root), from them, with the engine's lines; pixels = the equal-weight member mean (the minimum for _nframes)."""
    def engine(script, args_, python, log, unit=None, env=None, refusal_codes=(2,), refusal_text=None):
        a = dict(zip(args_[::2], args_[1::2]))
        t.calls.append(a)

        def path(b, S, kind):
            d = os.path.join(a['--x2-root'] if kind == 'rB' else a['--root'], f'{WB.LST}_{WB.NIGHT}', b, S)
            return os.path.join(d, f'sublst_{WB.LST}_{WB.NIGHT}_{b}_{S}_w0{WB.KINDS[kind]}')
        lines, built = [], []
        for S in ('I', 'V'):
            lack = [sb for sb in t.members if not all(os.path.exists(path(sb, S, k)) for k in WB.KINDS)
                    or not os.path.exists(path(sb, 'V', 'stack'))]
            if lack:
                lines.append(f'REFUSED-INCOMPLETE {WB.LST} {WB.NIGHT} {WB.G} {S} w0: required member(s) {",".join(lack)} lack a product')
                continue
            built.append(S)
            for k in WB.KINDS:
                h = fits.getheader(path(t.members[0], S, k))
                h['WIDEBAND'], h['WBMEMB'], h['WBWGTS'] = WB.G, ','.join(t.members), ','.join(['0.2'] * len(t.members))
                if k not in ('pb', 'nf'):
                    hs = [fits.getheader(path(sb, S, k)) for sb in t.members]
                    h['RESTFRQ'] = float(np.mean([x['RESTFRQ'] for x in hs]))
                    h['FREQAXIS'] = h['WBFREQ'] = float(np.mean([x['FREQAXIS'] for x in hs]))
                    h['FREQSRC'] = os.path.basename(path(WB.G, S, 'stack'))
                arr = (np.min if k == 'nf' else np.mean)([fits.getdata(path(sb, S, k), memmap=False) for sb in t.members], axis=0)
                os.makedirs(os.path.dirname(path(WB.G, S, k)), exist_ok=True)
                fits.writeto(path(WB.G, S, k), arr.astype(np.float32), h, overwrite=True)
        if built:
            lines.append(f'WIDEBAND {WB.LST} {WB.NIGHT} {WB.G} w0 members={",".join(t.members)} weights={",".join(["0.2"] * 5)}'
                         + ('' if len(built) == 2 else f' (Stokes {built[0]} only)'))
        lines.append(f'SUBLST-WIDEBAND {WB.LST} groups={WB.G} windows={int(bool(built))} skipped=0 refused_band_rule=0 '
                     f'refused_incomplete={2 - len(built)}')
        return types.SimpleNamespace(ok=True, refused=False, rc=0, reason='', tail='\n'.join(lines), fallback_refusals=[]), lines
    return engine


def group_files(t):
    return {(S, k): WB.product(t, WB.G, S, k) for S in ('I', 'V') for k in WB.KINDS if os.path.exists(WB.product(t, WB.G, S, k))}


def test_the_wideband_group_of_stokes_i_and_later_of_stokes_v():
    name = f'{WB.LST}_wideband_{WB.G}_{WB.NIGHT}'
    with WB.Root() as t, WB.Patch((FT, 'engine', engine_of(t))):
        assert len(t.members) == 5
        WB.members_written(t)
        [t.night_record(sb) for sb in t.members]
        u = WB.only(t.run()[0], name)
        assert u.status == 'done', (u.status, u.reason)
        ref = {k: fits.getdata(p, memmap=False) for k, p in group_files(t).items()}
        assert len(ref) == 10 and t.calls[-1]['--root'] == os.path.join(t.root, WB.LST)       # as before: the roots themselves
    with WB.Root() as t, WB.Patch((FT, 'engine', engine_of(t)), (fitsio, 'scratch_root', lambda work=None: os.path.join(t.dir, 'scratch'))):
        WB.members_written(t)
        note(t.root, WB.LST, WB.NIGHT, VS.WAITING)
        v = {WB.product(t, sb, 'V', k): open(WB.product(t, sb, 'V', k), 'rb').read() for sb in t.members for k in ('rA', 'rB')}
        [os.remove(p) for p in v]
        [t.night_record(sb, stokes=('I',)) for sb in t.members]
        u = WB.only(t.run()[0], name)
        assert u.status == 'done' and u.meta['stokes'] == ['I'] and not u.refused_items, (u.status, u.reason, u.refused_items)
        assert sorted(group_files(t)) == sorted(k for k in ref if k[0] == 'I')
        first = {p: open(p, 'rb').read() for p in group_files(t).values()}
        # released: the Stokes V units of the members are asked for, then their group is made beside the Stokes I one
        note(t.root, WB.LST, WB.NIGHT, VS.RELEASED)
        units, _ = t.run(fresh=True)
        assert got(units)[name + '_V'] == 'refused' and 'arm A' in [x.reason for x in units if x.name == name + '_V'][0], why(units)
        for p, b in v.items():
            open(p, 'wb').write(b)
        for sb in t.members:
            t.write_record('frames', NM.unit_name(WB.LST, WB.NIGHT, sb) + '_V', 'done', stokes=['V'])
        later = max(os.stat(p).st_mtime for p in v) + 2
        for sb in t.members:
            os.utime(os.path.join(t.root, f'{WB.LST}_x2', 'logs', f'{WB.LST}_{sb}.log'), (later, later))
        first = {p: open(p, 'rb').read() for p in first}
        with WB.Patch((FT, 'wideband_stands', lambda ctx, n, *a, **k: not n.endswith('_V'))):        # Stokes I stands
            units, _ = t.run()
        assert got(units) == {name + '_V': 'done'}, why(units)
        assert {p: open(p, 'rb').read() for p in first} == first
        now = {k: fits.getdata(p, memmap=False) for k, p in group_files(t).items()}
        assert sorted(now) == sorted(ref) and all(np.array_equal(now[k], ref[k]) for k in ref)
        assert fits.getheader(WB.product(t, WB.G, 'V', 'rB'))['PRODNAME'] != fits.getheader(WB.product(t, 'Red', 'I', 'rB'))['PRODNAME']


# =====================================================================================================================
# 3. the tree
# =====================================================================================================================

def test_the_tree_presents_stokes_i_and_later_stokes_v():
    with TR.Tree() as t:                                                              # not waiting: T-3 as before
        for k in t.new_windows:
            os.remove(t.resid(TR.NEW, 'V', k))
        TR.refused(t, 'T-3')
    with TR.Tree() as t:
        v = {t.resid(TR.NEW, 'V', k): open(t.resid(TR.NEW, 'V', k), 'rb').read() for k in t.new_windows}
        [os.remove(p) for p in v]
        note(t.root, TR.LST, TR.NEW, VS.WAITING)
        TR.refused(t, 'T-3')                                                          # no V stack: nothing to make Stokes V from
        for k in t.new_windows:
            p = os.path.join(t.root, TR.LST, f'{TR.LST}_{TR.NEW}', TR.SB, 'V', f'sublst_{TR.LST}_{TR.NEW}_{TR.SB}_V_w{k}.fits')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, 'w').close()
        t.write_log()                                                                 # (the refine after the stacks: S-G8)
        r, _ = t.run()
        u = TR.unit(r)
        assert u.status == 'done' and u.meta['v_state'] == 'waiting' and all(x['passed'] for x in u.tests), (u.status, u.reason, u.tests)
        rows = [x for x in csv.DictReader(open(t.fcsv, newline='')) if x['date'] == TR.NEW]
        assert [(int(x['bin']), x['stokes']) for x in rows] == [(k, 'I') for k in t.new_windows], rows
        n = sum(len(k) for k in TR.MEMBER_WINDOWS.values())
        assert len(list(csv.DictReader(open(t.fcsv, newline='')))) == 2 * n + len(rows)
        i_tree = t.snapshot()
        for p, b in v.items():
            open(p, 'wb').write(b)
        t.write_log()
        r, _ = t.run()                                                                # still waiting by its note: Stokes V in the tree
        note(t.root, TR.LST, TR.NEW, VS.RELEASED)                                     # only once it is released
        r, _ = t.run()
        assert TR.unit(r).status == 'done', TR.unit(r).reason
        TR.same(t.snapshot(), t.reference()[0])                                       # the batch builder's tree of every night
        assert all(t.snapshot()[k] == b for k, b in i_tree.items() if 'PB_bin' in k)
        r, _ = t.run()
        assert TR.unit(r).status == 'done' and TR.unit(r).meta[TR.TN.STAGE]['action'] == 'already presented'


# =====================================================================================================================
# 4. the 10-minute search
# =====================================================================================================================

def test_the_tenmin_search_of_stokes_v_waits():
    TS = SE.TS
    d = tempfile.mkdtemp(prefix='v_waits_search_')
    try:
        with SE._Cfg(TS.PERHOUR_KEY, d):
            unit, led, tree, _ = SE._cell(d, 'V', ())
            note(d, SE.LST, SE.NIGHT, VS.WAITING)
            files = {os.path.join(dp, f): open(os.path.join(dp, f), 'rb').read() for dp, _, fs in os.walk(d) for f in fs}

            def never(*a, **k):
                raise AssertionError('a waiting search went on')
            r = record.Run('search', ['t'], d, CFG)
            args = types.SimpleNamespace(sublst_arm=None, replay_attempt=None)
            with SE._patched((TS, 'preflight', never), (TS, 'held_cell_lease', never)):
                TS.run_unit(args, r, SE.CELL, SE.LST, SE.BAND, 'V', SE.NIGHT, ['detect', 'publish'], os.path.join(d, 'work'))
                for S, date in (('I', SE.NIGHT), ('V', '2024-12-20')):                # Stokes I, or another night, does not
                    try:
                        TS.run_unit(args, r, SE.CELL, SE.LST, SE.BAND, S, date, ['detect'], os.path.join(d, 'work'))
                    except AssertionError as e:
                        assert 'went on' in str(e)
                    else:
                        raise AssertionError((S, date))
            assert got(r.units) == {unit: 'waiting'} and r.units[0].reason == WHY and r.exit_code() == 3, why(r.units)
            assert {p: open(p, 'rb').read() for p in files} == files
    finally:
        shutil.rmtree(d, ignore_errors=True)

    def released(gone):
        def m(root, tree, coadd, stokes):
            note(root, SE.LST, SE.NIGHT, VS.RELEASED)
            for k in gone:
                os.remove(os.path.join(tree, 'subtracted', f'{SE.WINDOWS[k]}_V_sub_{SE.BAND}.fits'))
        return m
    for S, gone, want in (('V', (), True), ('V', (2,), False), ('I', (2,), None)):         # None: the gate is not Stokes I's
        d = tempfile.mkdtemp(prefix='v_waits_search_')
        try:
            c, md5 = CFG.search_sublst, hashlib.md5(open(__file__, 'rb').read()).hexdigest()       # the V tables are on the cluster only
            with WB.Patch(*((c, n, __file__ if 'MD5' not in n else md5) for n in dir(c) if n.startswith('V110_') and
                            n.split('_MD5')[0] in ('V110_NULL_TRIALS', 'V110_PA_NULL'))):
                plan, _u, _l = SE._preflight(d, S, (), mutate=released(gone))
            gate = {g[0]: g[1] for g in plan['gates']}.get('epoch.stokes_v_made')
            text = f"windows ['{SE.WINDOWS[2]}'] of {SE.NIGHT} have no Stokes V residual"
            assert gate is want and plan['refuse'].startswith(text) == (want is False), (S, gone, plan['refuse'], plan['gates'])
        finally:
            shutil.rmtree(d, ignore_errors=True)


def job(root, lst, band, S, dates):
    """A finished search of one cell and Stokes that holds the windows ``dates``."""
    rs = os.path.join(root, f'{lst}_{band}_{S}', 'transients', 'Run_T')
    os.makedirs(os.path.join(rs, 'candidates'))
    rows = {'v_deep_ledger.csv': dates, 'v_deep_images.csv': dates, 'search_table_record.csv': dates, 'master_catalog.csv': dates}
    for name, ds in rows.items():
        with open(os.path.join(rs, name), 'w') as f:
            f.write('scope,stokes,date\n' + ''.join(f'{band},{S},{x}\n' for x in ds))
    for i, x in enumerate(dates):
        os.makedirs(os.path.join(rs, 'candidates', f'{S}1_{lst}_{x}_{band}_{i:04d}'))


def test_a_night_whose_stokes_v_waits_is_searched_and_cataloged_in_stokes_i():
    from exopipe.phase3.lib.catalog import tier_sublst as CT
    for band in ('55MHz', 'Red'):                                                     # the tree: windows of Stokes I alone
        with WB.Patch((TR, 'SB', band)), TR.Tree() as t:
            [os.remove(t.resid(TR.NEW, 'V', k)) for k in t.new_windows]
            note(t.root, TR.LST, TR.NEW, VS.WAITING)
            for k in t.new_windows if band != 'Red' else ():
                p = os.path.join(t.root, TR.LST, f'{TR.LST}_{TR.NEW}', band, 'V', f'sublst_{TR.LST}_{TR.NEW}_{band}_V_w{k}.fits')
                os.makedirs(os.path.dirname(p), exist_ok=True)
                open(p, 'w').close()
            for sb in CFG.instrument.ALL_SUBBANDS if band == 'Red' else (band,):      # the refine of every member
                with WB.Patch((TR, 'SB', sb)):
                    t.write_log()
            r, _ = t.run()
            u = TR.unit(r)
            assert u.status == 'done' and u.meta['v_state'] == 'waiting' and not u.refused_items, (band, u.status, u.reason)
            rows = [(int(x['bin']), x['stokes']) for x in csv.DictReader(open(t.fcsv, newline='')) if x['date'] == TR.NEW]
            assert rows == [(k, 'I') for k in t.new_windows], (band, rows)

    TS, lst, night, old = SE.TS, '04h', '2026-12-20', '2025-01-02'
    bands = CFG.search_sublst.BANDS
    assert {'Red', 'Green', 'Blue'} < set(bands) and set(bands) == set(CFG.frames_sublst.TREE_BANDS)
    d = tempfile.mkdtemp(prefix='v_waits_night_')
    try:
        with WB.Patch((CFG.paths, 'SUBLST_ROOT', d), (CFG.search_sublst, 'EPOCHS_MODE', 'incremental')):
            note(d, lst, night, VS.WAITING)                                           # the search: every band
            searched = []

            def search(args, run, cell, lst_, band, stokes, date):
                searched.append((band, stokes))
                raise record.NoInput('reached')
            r = record.Run('search', ['t'], os.path.join(d, 'out'), CFG)
            args = types.SimpleNamespace(epochs=f'{lst}_{night}', sublst_arm=None, work=os.path.join(d, 'work'), replay_attempt=None)
            with SE._patched((TS, 'preflight', search), (TS, 'production_guard', lambda *a: None)):
                TS.run(args, r)
            assert sorted(searched) == sorted((b, 'I') for b in bands), searched
            v = [u for u in r.units if '_V_' in u.name]
            assert sorted(u.meta['cell'] for u in v) == sorted(f'{lst}_{b}' for b in bands)
            assert {(u.status, u.reason) for u in v} == {('waiting', WHY)}, why(v)

            for b in ('73MHz', 'Red'):                                                # its catalog: what the searches published
                job(os.path.join(d, 'jobs'), lst, b, 'I', [f'{old}T00', f'{night}T01', f'{night}T02'])
                job(os.path.join(d, 'jobs'), lst, b, 'V', [f'{old}T00'])

            def view(name, state, n):
                if state:
                    note(d, lst, night, state)
                ctx = types.SimpleNamespace(src=os.path.join(d, name), jobs_src=os.path.join(d, 'jobs'), lst=lst, label='T', night=n,
                                            sl=d, recdir=os.path.join(d, 'rec'), log=types.SimpleNamespace(say=lambda m: None))
                r = record.Run('catalog', ['t'], os.path.join(d, 'cat'), CFG)
                with r.unit(name) as u:
                    CT.night_view(ctx, types.SimpleNamespace(u=u))
                return ctx.src, r.units[0]
            src, u = view('waits', VS.WAITING, night)
            held = {(b, S): [x['date'] for x in csv.DictReader(open(os.path.join(src, f'{lst}_{b}_{S}', 'transients', 'Run_T',
                                                                                 'master_catalog.csv')))]
                    for b in ('73MHz', 'Red') for S in ('I', 'V')}
            assert held == {(b, S): [f'{night}T01', f'{night}T02'] if S == 'I' else [] for b in ('73MHz', 'Red') for S in ('I', 'V')}
            assert u.meta['stokes_v'] == 'waiting' and any('V-WAIT' in x and 'not searched' in x for x in u.notes), (u.meta, u.notes)
            for b in ('73MHz', 'Red'):                                                # nothing found in Stokes I either
                shutil.rmtree(os.path.join(d, 'jobs', f'{lst}_{b}_I'))
                job(os.path.join(d, 'jobs'), lst, b, 'I', [f'{old}T00'])
            _, u = view('nothing', None, night)
            assert u.status == 'no-input' and 'V-WAIT' in u.reason and 'not searched' in u.reason, u.reason
            _, u = view('released', VS.RELEASED, night)
            assert u.status == 'no-input' and 'V-WAIT' not in u.reason and 'stokes_v' not in u.meta, u.reason
    finally:
        shutil.rmtree(d, ignore_errors=True)


# =====================================================================================================================
# 5. the catalog
# =====================================================================================================================

def test_a_waiting_search_is_not_a_missing_one():
    with AU.World('v_waits') as w, AU.Patch((CFG.paths, 'SUBLST_ROOT', w.root)):
        AU.stacks(w, AU.H1, AU.D1, 'Red', 'V', AU.W, AU.W + 1)
        AU.refused(w, *AU.NIGHT, says=f'{AU.H1}_{AU.D1}: Red V (1 of 2 windows never searched)')
        note(w.root, AU.H1, AU.D1, VS.WAITING)
        AU.stacks(w, AU.H1, AU.D1, 'Green', 'I', AU.W, AU.W + 1)                       # its Stokes I is still owed
        text = AU.refused(w, *AU.NIGHT, says=f'{AU.H1}_{AU.D1}: Green I (1 of 2 windows never searched)')
        assert 'Red V' not in text, text
        note(w.root, AU.H1, AU.D1, VS.RELEASED)
        AU.refused(w, *AU.NIGHT, says='Red V (1 of 2 windows never searched)')         # made since: its search is owed again


def test_a_deep_refusal_gets_no_verdict_from_a_waiting_search():
    from exopipe.phase3.lib.catalog import deep_omission as DO
    lst, night, other = '04h', '2026-12-20', '2025-01-01'
    refs = {('41MHz', night, S): [('beam', '1', '2', 'att')] for S in ('I', 'V')}
    windows = {S: [(f'{n}T00', n, f'/r/{n}_{S}') for n in (other, '2025-01-02', '2025-01-03')] for S in ('I', 'V')}
    windows['I'].append((f'{night}T00', night, f'/r/{night}_I'))
    recs = types.SimpleNamespace(reader=None, n=collections.Counter(), served=lambda L: ({}, False), load_cache=lambda L: ({}, {}),
                                 windows=lambda L, b: windows, stats=lambda p: None, rms=lambda p, c: 1.0,
                                 write_cache=lambda L, c: None, wideband_windows=lambda L, g: {}, wbmemb=lambda p: set())
    d = tempfile.mkdtemp(prefix='v_waits_omission_')
    try:
        with WB.Patch((DO, 'load_refusals', lambda *a: dict(refs)), (CFG.paths, 'SUBLST_ROOT', d)):
            def verdicts():
                return {r['stokes']: r['verdict'] for r in DO.decide_tenmin(lst, rdir='/r', recs=recs, nights=[night])}
            assert verdicts() == {'I': 'KEEP', 'V': 'ABSENT'}                         # as before: no window of the night in Stokes V
            note(d, lst, night, VS.WAITING)
            assert verdicts() == {'I': 'KEEP'}
            note(d, lst, night, VS.RELEASED)
            assert verdicts() == {'I': 'KEEP', 'V': 'ABSENT'}
    finally:
        shutil.rmtree(d, ignore_errors=True)


# =====================================================================================================================
# 6. the one-hour tier
# =====================================================================================================================

ROW = dict(verdict='admitted', reason='', v_products='V')


@contextlib.contextmanager
def cell(states, rows, master=VS.FIXED, constdig='a' * 16):
    """A cell with a V Master of ``master`` and admissions.csv ``rows`` {night: v_products}, each night's V image of ``states[night]``."""
    from exopipe.phase3.lib.masters import admit as A, admit_stages as AS
    root = tempfile.mkdtemp(prefix='v_waits_cell_')
    cd = os.path.join(root, '04h_41MHz')
    os.makedirs(os.path.join(cd, 'coadd_final'))
    try:
        def image(p, state):
            fits.writeto(p, np.zeros((4, 4), np.float32), fits.Header([('BUNIT', 'Jy/beam')]), overwrite=True)
            VS.stamp(p, state)
            return p
        m_v = image(os.path.join(cd, 'coadd_final', 'V_deep_Taper_R0_41MHz.fits'), master)
        imgs = {d: image(os.path.join(root, f'{d}_V.fits'), s) for d, s in states.items()}
        with open(os.path.join(cd, 'coadd_final', A.ADMISSIONS), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(AS.ADMISSION_COLS))
            w.writeheader()
            for d, v in rows.items():
                w.writerow(dict(ROW, date=d, v_products=v, v_image=imgs[d]))
        with WB.Patch((A, 'admitted_rows', lambda c, *a, **k: {r['date']: r for r in A._rows(os.path.join(c, 'coadd_final', A.ADMISSIONS))
                                                              if r['verdict'] == 'admitted'})):
            yield types.SimpleNamespace(root=root, cd=cd, m_v=m_v, imgs=imgs, image=image)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_admission_of_a_waiting_night():
    from exopipe.phase3.lib.masters import admit_stages as AS
    from exopipe.phase3.lib.search import admitted as ADS, deep_step as DS
    a, b, c = '2026-12-20', '2026-12-21', '2025-10-14'
    with cell({a: NEW, b: NEW, c: VS.FIXED}, {}) as t:
        assert AS.v_wait(t.imgs[c], t.m_v, '04h_41MHz', c) is None
        # a night that a V Master installed on its own holds waits, too: subtracted from it, it would subtract part of itself
        member = AS.v_wait(t.imgs[c], t.m_v, '04h_41MHz', c, {c})
        assert VS.is_waiting(member) and 'a member of the V Master' in member and AS.v_alone(None, t.m_v, None) == set()
        wait = AS.v_wait(t.imgs[a], t.m_v, '04h_41MHz', a)
        assert VS.is_waiting(wait) and all(w in wait for w in ('V-WAIT', '04h', '41MHz', a, CURVE, 'fixed', t.m_v)), wait
    refused = 'refused (B-03 same-state): x'
    with cell({a: NEW, b: NEW, c: VS.FIXED}, {a: wait, b: refused, c: 'V'}) as t:
        rows = {r['date']: r for r in csv.DictReader(open(os.path.join(t.cd, 'coadd_final', 'admissions.csv')))}
        assert set(AS.v_waiting(t.cd)) == {a} and AS.v_owed(t.cd, '41MHz') == []           # the V Master is still the old one
        assert ADS.same_state_v(rows) == {a, b}                                       # Stokes I searched, no Stokes V owed
        assert ADS.waiting_v(t.cd, [a]) == wait and ADS.waiting_v(t.cd, [b]) is None and ADS.waiting_v(t.cd, [a, c]) is None \
            and ADS.waiting_v(t.cd, []) is None

        def item(S, mode='incremental', dates=(a,)):
            return types.SimpleNamespace(cell='04h_41MHz', stokes=S, mode=mode, dates=list(dates))
        ctx = {'roots': {'04h_41MHz': t.root}}
        assert DS.stokes_v_waits(item('V'), ctx) == wait
        assert [DS.stokes_v_waits(x, ctx) for x in (item('I'), item('V', 'full'), item('V', dates=(c,)))] == [None] * 3
        searched = []

        def search(*items):
            run = record.Run('search', ['t'], os.path.join(t.root, 'out'), CFG)
            with WB.Patch((DS, 'run_unit', lambda u, it, *x: searched.append(it.name)), (DS, 'hygiene', lambda *x: None),
                          (DS, 'cell_lock', lambda *x: contextlib.nullcontext())):
                DS.run_cell(run, dict(ctx, out=run.out_root, label='PROD'), list(items), ['detect'], 'out')
            return {u.name: u.status for u in run.units if u.status == 'waiting'}
        v, i = (DS.Item('04h_41MHz', S, 'incremental', dates=[a]) for S in 'VI')
        assert search(v, i) == {v.name: 'waiting'} and searched == [i.name], searched
        # the V Master of the new nights: this night's Stokes V is owed; its row gets the V columns alone
        t.image(t.m_v, NEW)
        assert AS.v_owed(t.cd, '41MHz') == [a] and AS.v_owed(t.cd, '41MHz', [b, c]) == []
        AS.write_admissions(t.cd, [dict(rows[a], v_products='V', v_image='new', reason='x', verdict='x', v_image_sha1='1',
                                        stage2_v_rms_mjy='7', stage2_v='pass')], v_only=True)
        now = {r['date']: r for r in csv.DictReader(open(os.path.join(t.cd, 'coadd_final', 'admissions.csv')))}
        assert list(now) == list(rows) and (now[b], now[c]) == (rows[b], rows[c])
        assert {k: v for k, v in now[a].items() if k not in AS.V_COLS} == {k: v for k, v in rows[a].items() if k not in AS.V_COLS}
        assert (now[a]['v_products'], now[a]['v_image'], now[a]['stage2_v_rms_mjy']) == ('V', 'new', '7')
        assert AS.v_waiting(t.cd) == {} and DS.stokes_v_waits(item('V'), ctx) is None
        assert search(v) == {} and searched == [i.name, v.name], searched
        try:
            AS.write_admissions(t.cd, [dict(rows[a], date='2026-12-31')], v_only=True)
        except RuntimeError as e:
            assert 'no row of' in str(e)
        else:
            raise AssertionError('Stokes V of a night without a row was written')
        # an unreadable image or Master refuses
        t.image(t.imgs[a], NEW)
        with fits.open(t.imgs[a], mode='update') as h:
            h[0].header['XYCURVE'] = 5
        try:
            AS.v_wait(t.imgs[a], t.m_v, '04h_41MHz', a)
        except Refusal as e:
            assert 'V-STATE' in str(e) and t.imgs[a] in str(e)
        else:
            raise AssertionError('an unreadable card was read as a state')


def test_the_v_reference_copy_follows_the_new_master():
    from exopipe.phase3.lib.masters import admit as A
    root = tempfile.mkdtemp(prefix='v_waits_ref_')
    try:
        def ents(vstate, v=1.0, i=1.0, istate=VS.FIXED):                 # (Phase 1 writes the cards on Stokes I images, too)
            out = []
            for S, var, x in (('I', 'I_deep_Taper_R075', i), ('V', 'V_deep_Taper_R0', v)):
                h = fits.Header([('BUNIT', 'Jy/beam')])
                for k, val, com in VS.cards_of(vstate if S == 'V' else istate):
                    h[k] = (val, com)
                out.append(dict(stokes=S, var=var, path=f'/x/{var}.fits', data=np.full((4, 4), x, np.float32), header=h, history='test'))
            return out

        def refuses(e, name):
            assert [os.path.basename(p) for p in A.reference_problems(root, '41MHz', e)] == [name]
            try:
                A.write_reference(root, '41MHz', e)
            except Refusal as x:
                assert name in str(x)
            else:
                raise AssertionError(f'{name} was replaced')
        A.write_reference(root, '41MHz', ents(VS.FIXED))
        ref = os.path.join(root, A.ADMIT_DIR, 'ref')
        refuses(ents(VS.FIXED, v=2.0), 'V_deep_Taper_R0_41MHz.fits')                  # the same calibration: never replaced silently
        refuses(ents(NEW, v=2.0, i=2.0, istate=NEW), 'I_deep_Taper_R075_41MHz.fits')              # Stokes I: never
        assert not os.path.isdir(os.path.join(ref, '_superseded'))                    # a refused write moved nothing
        assert A.reference_problems(root, '41MHz', ents(NEW, v=2.0)) == []
        A.write_reference(root, '41MHz', ents(NEW, v=2.0))
        p = os.path.join(ref, 'V_deep_Taper_R0_41MHz.fits')
        assert VS.of_file(p) == NEW and fits.getdata(p)[0, 0] == 2.0
        old = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(ref, '_superseded')) for f in fs]
        assert [os.path.basename(x) for x in old] == [os.path.basename(p)] and VS.of_file(old[0]) == VS.FIXED, old
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_deep_catalog_of_a_night_without_a_stokes_v_attempt():
    """The night's V table stands on the all-nights pass's size limits when the night has no V attempt; one with an attempt under
    other limits refuses as before."""
    from exopipe.phase3.lib.catalog import delta_build as DB, grouping_stage as GS, incremental_deep as INC, night_view as NV
    from exopipe.phase3.lib.search import size_rule as SZ
    root = tempfile.mkdtemp(prefix='v_waits_delta_')
    try:
        for x in ('F', 'view', 'out/_side'):
            os.makedirs(os.path.join(root, x))
        open(os.path.join(root, 'F', DB.IMAGES), 'w').close()
        st = dict(frozen_from=os.path.join(root, 'F'), frozen_records={'V_sb': os.path.join(root, 'rec')}, masters_changed={},
                  size_rule=dict(rule='new'), night='2026-12-20', lst='04h')

        def delta(stokes):
            with open(os.path.join(root, 'view', NV.MANIFEST), 'w') as f:
                json.dump(dict(attempts={f'04h_41MHz_{S}': dict(stokes=S) for S in stokes}), f)
            d = types.SimpleNamespace(size_rule=lambda: dict(rule='none'), view_root=os.path.join(root, 'view'), grouping_mode='x',
                                      env=lambda e: e, script=lambda n: n, call=lambda *a, **k: (1, ['the builder ran'], []))
            run = record.Run('catalog', ['t'], os.path.join(root, 'out'), CFG)
            with WB.Patch((DB, 'merge', lambda *a: {}), (GS, 'covers', lambda *a: []), (SZ, 'catalog_env', lambda r: {}),
                          (GS, 'builder_env', lambda *a, **k: dict(rule=k['size_rule']['rule'])), (GS, 'builder_runner', lambda: 'b'),
                          (record.UnitRecord, 'add_input', lambda *a, **k: None)):
                return INC._delta(run, d, st, run.out_root, 'PROD', 'V_sb', 'table', 'sha', [], [])[0].reason
        assert 'the builder ran' in delta('I'), delta('I')
        assert "searched under the size rule 'none'" in delta('IV'), delta('IV')
    finally:
        shutil.rmtree(root, ignore_errors=True)


TESTS = [f for n, f in list(globals().items()) if n.startswith('test_') and callable(f)]


def main(argv):
    import traceback
    bad = 0
    unknown = set(argv) - {t.__name__ for t in TESTS}
    if unknown:
        sys.exit(f'no such test: {sorted(unknown)}')
    for t in [t for t in TESTS if not argv or t.__name__ in argv]:
        try:
            t()
            print(f'PASS {t.__name__}')
        except Exception:                                                            # noqa: BLE001
            bad += 1
            traceback.print_exc()
            print(f'FAIL {t.__name__}')
    print(f'{bad} failed')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
