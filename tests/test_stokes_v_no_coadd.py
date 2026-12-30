#!/usr/bin/env python3
"""STANDING TEST - a night whose Stokes V is not of the installed V co-adds' calibration is searched with NOTHING subtracted, data-free.

Gregg 2026-12-30 (RULE-20261230-GREGG-NO-SUBTRACTION-OF-THE-EXISTING-STOKES-V-COADDS-FROM-V2-NIGHTS; core/v_state.py, config
masters_admit.V_OTHER_STATE 'none'). The earlier behavior ('wait') is held by tests/test_stokes_v_waits.py and test_stokes_v_waits_tiers.py.

  1. the setting, the card VCOADD and the words of admissions.csv: an unknown value of any of them refuses
  2. the one-hour admission: another state = V 'epoch' as ever, 'sub' and 'clean' without a co-add, card, words, no stage-2 value, the
     content test reads them against each other; the same state = the files of the 'wait' rule, byte for byte; a night that waited is
     taken by the next admission; later co-adds of the night's state are subtracted from later nights
  3. the 10-minute residuals: the window stacks bit for bit, every subband of the night alike, no note; the same state unchanged; a
     retry and later Masters change nothing; only --fresh --supersede makes them again; a mixture refuses; wrong cards or pixels fail
  4. the x2 refine: aligned by the Stokes I flow, nothing subtracted, its content tests; the wideband group of such members
  5. the one-hour and 10-minute search engine: residual, header, which frames; the gates of the wideband members
  6. the Jupiter track of the catalog (the Masters-to-rebuild list: tests/test_exclusion_window_dates.py)

Run standalone:  python tests/test_stokes_v_no_coadd.py [test name ...]
"""
import contextlib
import csv
import glob
import os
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

import test_stokes_v_waits as W                                                     # noqa: E402
import test_stokes_v_waits_tiers as T                                               # noqa: E402
from test_stokes_v_waits import CURVE, LST, NIGHT, SB1, SB2, install_masters, night_tree, refuses, states   # noqa: E402
from test_sublst_nonmember import Patch                                             # noqa: E402
from exopipe.phase3.config import CFG                                               # noqa: E402
from exopipe.phase3.core import record, v_state as VS, validate                     # noqa: E402
from exopipe.phase3.lib.masters import sublst_nonmember as NM                       # noqa: E402

NEW, RF, WB = W.NEW, T.RF, T.WB
BARE_CARDS = {'VCOADD': 'none', 'SUBTRACT': 'none', 'LOONCOAD': 0, 'LOOMSTR': 'none', 'JUPMASK': 0.0}


def rule(value):
    return Patch((CFG.masters_admit, 'V_OTHER_STATE', value))


def same(a, b):
    """Two images, bit for bit, NaN positions included."""
    a, b = (np.asarray(x, np.float32) for x in (a, b))
    v = np.isfinite(a)
    return a.shape == b.shape and np.array_equal(v, np.isfinite(b)) and np.array_equal(a[v].view(np.uint32), b[v].view(np.uint32))


# =====================================================================================================================
# 1. the setting, the card, the words
# =====================================================================================================================

def test_the_setting_the_card_and_the_words():
    assert CFG.masters_admit.V_OTHER_STATE == 'none' and VS.takes_none() is True          # the ruled behavior is the default
    assert 'NO-SUBTRACTION-OF-THE-EXISTING-STOKES-V-COADDS' in CFG.masters_admit.RULED['V_OTHER_STATE']
    with rule('wait'):
        assert VS.takes_none() is False
    for bad in ('None', '', None, 'subtract'):
        with rule(bad):
            refuses(VS.takes_none, 'V-STATE', 'V_OTHER_STATE')
    assert VS.bare({'VCOADD': 'none'}, 'x') is True and VS.bare({}, 'x') is False
    for bad in ('None', 'V_deep.fits', '', 0, True):
        refuses(lambda: VS.bare({'VCOADD': bad}, 'x.fits'), 'V-STATE', 'x.fits', 'VCOADD')
    refuses(lambda: VS.bare_file('/nowhere/x.fits'), 'V-STATE', '/nowhere/x.fits')
    said = f'{VS.BARE} ({VS.bare_reason("04h", "41MHz", "2026-12-20", NEW, VS.FIXED, "the V Master M.fits")})'
    for word in ('admitted, nothing subtracted', '04h', '41MHz', '2026-12-20', CURVE, 'fixed', 'M.fits'):
        assert word in said, said
    assert VS.is_bare(said) and VS.is_admitted(said) and not VS.is_waiting(said)
    assert not any(w in said.lower() for w in ('wait', 'refus')), said                  # no reader takes it for one of these
    assert VS.is_admitted('admitted') and not VS.is_bare('admitted')
    for other in ('', None, 'no V image', 'waiting (V-WAIT: x)', 'refused (B-03 same-state): x'):
        assert not VS.is_admitted(other) and not VS.is_bare(other), other


# =====================================================================================================================
# 2. the one-hour admission
# =====================================================================================================================

OLDN, A1, A2 = T.OLDN, T.A1, T.A2


def pixels(t, d, kind):
    return fits.getdata(os.path.join(t.cd, 'subtracted', f'{d}_V_{kind}_{t.sc}.fits'), memmap=False)


def card(t, d, kind, S='V'):
    return fits.getheader(os.path.join(t.cd, 'subtracted', f'{d}_{S}_{kind}_{t.sc}.fits')).get('VCOADD')


def test_the_admission_subtracts_nothing_from_a_night_of_another_state():
    from exopipe.phase3.lib.masters import admit_stages as AS
    made = {}
    for value in ('none', 'wait'):
        with rule(value), T.admit_cell({OLDN: VS.FIXED, A1: NEW}) as t:
            refused_, u = t.go(OLDN, A1)
            rows = T.rows_of(t.cd)
            assert u.status == 'done' and not refused_, (value, u.status, u.reason, refused_)
            # the night of the co-add's own state, under both rules: its products and its row
            made[value] = t.products(OLDN), {k: v for k, v in rows[OLDN].items() if '/' not in v and k != 'utc'}, t.products(A1)
            assert rows[OLDN]['v_products'] == 'admitted' and float(rows[OLDN]['stage2_v_rms_mjy']) == 5000.0
            assert [card(t, OLDN, k) for k in ('epoch', 'sub', 'clean')] == [None] * 3
            assert np.array_equal(pixels(t, OLDN, 'sub'), pixels(t, OLDN, 'epoch') - 1.0)          # the V Master of this cell: 1 Jy/beam
            row = rows[A1]
            if value == 'wait':                                                      # the control: no V product
                assert sorted(t.products(A1)) == T.I3 and VS.is_waiting(row['v_products'])
                continue
            assert sorted(t.products(A1)) == T.I3 + T.V3, sorted(t.products(A1))
            assert same(pixels(t, A1, 'sub'), pixels(t, A1, 'epoch')) and np.all(pixels(t, A1, 'epoch') == 8.0)
            assert [card(t, A1, k) for k in ('epoch', 'sub', 'clean')] == [None, 'none', 'none']
            assert [card(t, A1, k, 'I') for k in ('epoch', 'sub', 'clean')] == [None] * 3
            assert row['verdict'] == 'admitted' and VS.is_bare(row['v_products']) and t.m_v in row['v_products'], row
            assert row['v_image'] == t.v[A1] and row['stage2_v_rms_mjy'] == '' and row['stage2_v'] == AS.NO_STAGE2_V, row
            assert 'not measurable' in row['stage2_v'] and row['stage2_i_rms_mjy'] != ''
            assert any('nothing subtracted' in x for x in u.notes) and AS.v_waiting(t.cd) == {} and t.owed() == []
            assert sorted(AS.v_waiting(t.cd)) == []
    assert made['none'][:2] == made['wait'][:2], 'a night of the same state changed'
    assert {k: made['none'][2][k] for k in T.I3} == made['wait'][2]                          # Stokes I of the other night, too


def test_the_admissions_content_test_reads_card_and_words_against_each_other():
    from exopipe.phase3.lib.masters import tests as MT
    with T.admit_cell({OLDN: VS.FIXED, A1: NEW}) as t:
        t.go(OLDN, A1)

        def said():
            _ok, _v, what = MT.admissions_record(os.path.join(t.cd, 'coadd_final', 'admissions.csv'))
            return [x for x in what.split('; ') if 'VCOADD' in x or 'missing' in x]
        assert said() == [], said()
        for d, kind, value in ((A1, 'sub', None), (A1, 'clean', None), (OLDN, 'sub', 'none')):   # a card taken off, a card too many
            p = os.path.join(t.cd, 'subtracted', f'{d}_V_{kind}_{t.sc}.fits')
            raw = open(p, 'rb').read()
            with fits.open(p, mode='update', memmap=False) as h:
                h[0].header.remove('VCOADD', ignore_missing=True)
                if value:
                    h[0].header['VCOADD'] = value
            assert any(os.path.basename(p) in x for x in said()), (d, kind, said())
            open(p, 'wb').write(raw)
        os.rename(p, p + '.away')                                                    # and a V product of such a night is owed
        p1 = os.path.join(t.cd, 'subtracted', f'{A1}_V_clean_{t.sc}.fits')
        os.rename(p1, p1 + '.away')
        assert any(os.path.basename(p1) in x and 'missing' in x for x in said()), said()


def test_the_identity_of_an_admitted_night():
    """epoch - residual = the V Master for a night it is subtracted from; residual = epoch, bit for bit, for one with the card."""
    from exopipe.phase3.lib.masters import tests as MT
    with T.admit_cell({A1: NEW}) as t:
        t.go(A1)
        p = {k: os.path.join(t.cd, 'subtracted', f'{A1}_V_{k}_{t.sc}.fits') for k in ('epoch', 'sub', 'clean')}
        passes = lambda: [MT.admitted_identity(p[k])[0] for k in ('epoch', 'sub', 'clean')]                 # noqa: E731
        assert passes() == [True] * 3, [MT.admitted_identity(x) for x in p.values()]
        raw = {k: open(x, 'rb').read() for k, x in p.items()}
        for kind, fn, want in (
                ('sub', lambda h: h.data.__setitem__((2, 2), np.nextafter(h.data[2, 2], np.float32(99))), [False, False, True]),
                ('sub', lambda h: h.header.remove('VCOADD'), [False, False, True]),                          # it says the V Master was subtracted
                ('clean', lambda h: h.header.remove('VCOADD'), [True, True, False])):
            with fits.open(p[kind], mode='update', memmap=False) as h:
                fn(h[0])
            assert passes() == want, (kind, passes())
            open(p[kind], 'wb').write(raw[kind])
        assert passes() == [True] * 3


def test_a_night_that_waited_and_later_co_adds():
    """Recorded as waiting before the ruling: owed at the next admission, taken with nothing subtracted. Co-adds of its state installed
    afterwards: it stays, the next night has them subtracted."""
    with T.admit_cell({A1: NEW, A2: NEW}) as t:
        with rule('wait'):
            t.go(A1)
            assert VS.is_waiting(T.rows_of(t.cd)[A1]['v_products']) and t.owed() == []
        i_was = t.products(A1)
        assert t.owed() == [A1]
        refused_, u = t.go(A1)
        row = T.rows_of(t.cd)[A1]
        assert u.status == 'done' and not refused_ and VS.is_bare(row['v_products']), (u.reason, refused_, row)
        assert {k: t.products(A1)[k] for k in T.I3} == i_was and card(t, A1, 'sub') == 'none' and t.owed() == []
        v_was = t.products(A1)
        t.image(t.m_v, NEW, 3.0, CONSTDIG='c' * 16)
        t.image(t.prov_v, NEW, 4.0)
        assert t.owed() == []                                                        # no second search
        refused_, u = t.go(A2)
        rows = T.rows_of(t.cd)
        assert u.status == 'done' and not refused_ and rows[A2]['v_products'] == 'admitted', (u.reason, refused_, rows[A2])
        assert np.array_equal(pixels(t, A2, 'sub'), pixels(t, A2, 'epoch') - 3.0) and card(t, A2, 'sub') is None
        assert rows[A2]['stage2_v_rms_mjy'] != '' and t.products(A1) == v_was and rows[A1] == row


def test_an_unreadable_one_hour_state_refuses_stokes_v():
    T.test_an_unreadable_stokes_v_image_or_master_refuses_stokes_v_alone()           # under the ruled setting, not only under 'wait'


# =====================================================================================================================
# 3. the 10-minute residuals
# =====================================================================================================================

def residual(t, sb, S, k):
    with fits.open(t.resid(sb, S, k), memmap=False) as h:
        return np.array(h[0].data), h[0].header.copy()


def stack(t, sb, S, k):
    return t.data[(sb, S, k)]['stack']


def assert_bare(t, sbs):
    for sb in sbs:
        for k in t.windows:
            x, h = residual(t, sb, 'V', k)
            assert same(x, stack(t, sb, 'V', k)), (sb, k)
            assert {c: h.get(c) for c in BARE_CARDS} == BARE_CARDS and NM.bare_card_problems(h) == [], (sb, k)
            xi, hi = residual(t, sb, 'I', k)
            assert 'VCOADD' not in hi and hi['LOONCOAD'] == 3 and not same(xi, stack(t, sb, 'I', k)), (sb, k)


def test_the_tenmin_residuals_of_a_night_of_another_state():
    i_files = {}
    for value in ('wait', 'none'):
        with rule(value), night_tree(XYCURVE=CURVE) as t:
            r, _ = t.run()
            i_files[value] = [residual(t, sb, 'I', k) for sb in t.sbs for k in t.windows]
            if value == 'none':
                assert states(r) == {SB1: 'done', SB2: 'done'}, [(u.name, u.status, u.reason) for u in r.units]
                assert_bare(t, t.sbs)
                assert not os.path.exists(VS.note_path(t.root, LST, NIGHT))              # no V_WAITING.json: nothing waits
                assert NM.v_made_bare(t.root, LST, NIGHT, list(t.sbs)) is True
                for u in r.units:
                    assert len(u.outputs) == 8 and all(x['passed'] for x in u.tests), (u.name, u.tests)
                    assert u.meta['vcoadd'] == 'none' and any('nothing subtracted' in x and CURVE in x for x in u.notes), (u.meta, u.notes)
                    assert not any('_masters' in x and '/V/' in x for x in u.inputs), 'a V Master is named as an input'
                before = W.tree_bytes(t.root)                                        # the hour again, before and after V Masters of
                for later in (False, True):                                          # the night's state are installed: nothing is redone
                    if later:
                        install_masters(t, t.sbs, XYCURVE=CURVE)
                        before = W.tree_bytes(t.root)
                    with Patch((record, 'code_identity_problems', lambda: [])):
                        r, _ = t.run(resume=True)
                    assert set(states(r).values()) == {'skipped-valid'}, (later, [(u.name, u.status, u.reason) for u in r.units])
                    assert {k: v for k, v in W.tree_bytes(t.root).items() if k in before} == before
    for (x, hx), (y, hy) in zip(i_files['wait'], i_files['none']):                   # Stokes I: the same residuals under both rules
        assert same(x, y) and [c for c in hx if c not in ('HISTORY', 'COMMENT', '') and hx[c] != hy.get(c)] == [] and list(hx) == list(hy)


def test_every_subband_of_the_night_is_made_one_way():
    """The V Masters of one subband have the night's calibration already: nothing is subtracted there either (a band averages both)."""
    with night_tree(XYCURVE=CURVE) as t:
        install_masters(t, [SB1], XYCURVE=CURVE)
        r, _ = t.run()
        assert states(r) == {SB1: 'done', SB2: 'done'}
        assert_bare(t, t.sbs)
    with night_tree(XYCURVE=CURVE) as t:                                             # control: both have it, and it is subtracted
        install_masters(t, t.sbs, XYCURVE=CURVE)
        r, _ = t.run()
        x, h = residual(t, SB1, 'V', 0)
        assert states(r) == {SB1: 'done', SB2: 'done'} and 'VCOADD' not in h and h['LOONCOAD'] == 3 and not same(x, stack(t, SB1, 'V', 0))
        assert NM.v_made_bare(t.root, LST, NIGHT, list(t.sbs)) is False


def test_the_same_state_is_subtracted_as_before():
    files = {}
    for value in ('wait', 'none'):
        with rule(value), night_tree() as t:
            t.run()
            files[value] = [residual(t, sb, S, k) for sb in t.sbs for S in 'IV' for k in t.windows]
    assert len(files['none']) == 16
    for (x, hx), (y, hy) in zip(files['wait'], files['none']):
        assert same(x, y) and hx == hy and 'VCOADD' not in hy


def test_the_leakage_states_and_an_unreadable_one():
    for cards in ({'LEAKCOR': True}, {'LEAKVER': 'v3'}):
        with night_tree(**cards) as t:
            t.run()
            assert_bare(t, t.sbs)
    W.test_an_unreadable_state_refuses()                                             # under the ruled setting


def test_a_mixture_refuses_and_a_new_making_follows_the_masters():
    with night_tree(XYCURVE=CURVE) as t:
        t.run()
        p = t.resid(SB2, 'V', 1)
        raw = open(p, 'rb').read()
        with fits.open(p, mode='update', memmap=False) as h:
            h[0].header.remove('VCOADD')
        refuses(lambda: NM.v_made_bare(t.root, LST, NIGHT, [SB1, SB2]), 'V-STATE', 'one way', NIGHT)
        W.set_cards(p, VCOADD='of 2025')
        refuses(lambda: NM.v_made_bare(t.root, LST, NIGHT, [SB1, SB2]), 'V-STATE', 'VCOADD')
        open(p, 'wb').write(raw)
        jobs = [(f'{LST}_{NIGHT}', sb, ['I', 'V'], '') for sb in t.sbs]
        plan = lambda **k: NM.v_plan(t.root, LST, NIGHT, jobs, **k)                                    # noqa: E731
        assert 'already made' in plan()[2] and CURVE in plan(redo=True)[2]
        install_masters(t, t.sbs, XYCURVE=CURVE)
        assert 'already made' in plan()[2] and plan(redo=True) == (None, {}, None)              # made again: the new Masters are subtracted


def test_a_night_that_waited_is_listed_to_run():
    """A night of before the ruling, with its note: waiting:<LST> lists it (no new Masters needed), its run is made with nothing
    subtracted, and it is listed no more."""
    from exopipe.phase3.core import cells
    from exopipe.phase3.lib.masters import v_waiting as VW
    with night_tree(XYCURVE=CURVE) as t, Patch((CFG.paths, 'SUBLST_ROOT', t.root)):
        with rule('wait'):
            t.run()
            assert VW.nights(LST)[0]['state'] == VW.WAITING and os.path.exists(VS.note_path(t.root, LST, NIGHT))
        i_was = {p: open(p, 'rb').read() for p in t.residuals()}
        assert VW.nights(LST)[0]['state'] == VW.READY and cells.expand(f'waiting:{LST}') == [f'{LST}_{NIGHT}']
        r, _ = t.run(stokes=('V',))
        assert set(states(r).values()) == {'done'}, [(u.name, u.status, u.reason) for u in r.units]
        assert_bare(t, t.sbs)
        assert {p: open(p, 'rb').read() for p in i_was} == i_was
        assert VS.night_state(t.root, LST, NIGHT) == VS.RELEASED and VW.nights(LST) == [], VW.nights(LST)


def test_the_content_test_of_a_tenmin_residual():
    from exopipe.phase3.lib.masters import tests_sublst as MTS
    with night_tree(XYCURVE=CURVE) as t:
        t.run()
        p = t.resid(SB1, 'V', 2)
        cls = [u for u in glob.glob(os.path.join(t.root, '_records', '**', f'nonmember_{LST}_{NIGHT}_{SB1}.json'), recursive=True)]
        assert cls, 'no record'

        def passes(path):
            return MTS.nonmember_residual_identity(path, stack=t.window(SB1, 'V', 2), master=t.master_paths(SB1, 'V', 2)[0])[0]
        assert passes(p)
        raw = open(p, 'rb').read()

        def spoiled(fn):
            with fits.open(p, mode='update', memmap=False) as h:
                fn(h[0])
            ok = passes(p)
            open(p, 'wb').write(raw)
            return not ok
        assert spoiled(lambda h: h.data.__setitem__((7, 7), h.data[7, 7] + 0.01))                       # one pixel
        for c, v in (('LOONCOAD', 3), ('LOOMSTR', 'sublst_master.fits'), ('JUPMASK', 30.5), ('SUBTRACT', 'leave-one-out window Master')):
            assert spoiled(lambda h, c=c, v=v: h.header.__setitem__(c, v)), c
        assert spoiled(lambda h: h.header.remove('VCOADD'))                                             # it says a Master was subtracted
        assert passes(p)


# =====================================================================================================================
# 4. the x2 refine and the wideband group
# =====================================================================================================================

def test_the_refine_aligns_and_subtracts_nothing():
    from exopipe.phase3.lib.flow import tests as FLT
    out = {}
    for state in (None, CURVE):
        with RF.stage(flow=(1.0, 0.0)) as s:
            t = s.t
            for sb in t.sbs if state else ():                                        # arm A of such a night, as its stage makes it
                for k in t.windows:
                    h = fits.Header()
                    NM.bare_cards(h)
                    fits.writeto(t.resid(sb, 'V', k), stack(t, sb, 'V', k), h)
            r = s.run()
            assert [u.status for u in r.units] == ['done'] * len(t.sbs), [(u.name, u.status, u.reason) for u in r.units]
            assert all(x['passed'] for u in r.units for x in u.tests)
            if state:                                                                # control: the content tests see a Master in it
                o = next(o for u in r.units for o in u.outputs if '/V/' in o['path'])
                raw = open(o['path'], 'rb').read()
                ok = lambda: all(x['passed'] for x in validate.run('sublst_x2_residual', o['path'], **o['ctx']))      # noqa: E731
                assert ok()
                for c, v in (('VCOADD', None), ('LOONCOAD', 8), ('LOOMSTR', 'sublst_master_x.fits'), ('JUPMASK', 25.0)):
                    with fits.open(o['path'], mode='update', memmap=False) as h:
                        h[0].header[c] = v
                        if v is None:
                            h[0].header.remove(c)
                    assert not ok(), c
                    if c == 'VCOADD':
                        model = FLT.sublst_model(LST, FLT._residual_key(o['path'])[2], stack_root=os.path.join(t.root, LST), refresh=True)
                        assert 'made the other way' in FLT._r1_problems(o['path'], model)
                    open(o['path'], 'wb').write(raw)
            out[state] = {(sb, S, k): RF.read(s.x2(sb, S, k)) for sb in t.sbs for S in 'IV' for k in t.windows}, dict(t.data)
    (a, _), (b, data) = out[None], out[CURVE]
    for (sb, S, k), (x, h) in b.items():
        x0, h0 = a[(sb, S, k)]
        if S == 'I':
            assert same(x, x0) and 'VCOADD' not in h
            continue
        assert {c: h.get(c) for c in BARE_CARDS} == BARE_CARDS and 'VCOADD' not in h0, (sb, k)
        m = data[(sb, 'V', k)]['master'].astype(np.float64)
        v = np.isfinite(x0)
        assert np.all(np.isfinite(x[v])) and np.allclose(x[v] - x0[v], m[v], atol=1e-5), (sb, k)        # the same alignment, plus the Master


def test_the_wideband_group_of_bare_members():
    from exopipe.phase3.lib.frames import tests_sublst as FTS
    msgs = []
    for bare in ('all', 'one'):
        with WB.Root() as t:
            WB.members_written(t)
            for i, sb in enumerate(t.members):
                for kind in ('rA', 'rB'):
                    if bare == 'all' or i == 0:
                        with fits.open(WB.product(t, sb, 'V', kind), mode='update') as h:
                            NM.bare_cards(h[0].header)
            T.engine_of(t)(None, ['--root', os.path.join(t.root, WB.LST), '--x2-root', os.path.join(t.root, f'{WB.LST}_x2')], None, None)
            for kind in ('rA', 'rB'):
                p = WB.product(t, WB.G, 'V', kind)
                assert VS.bare_file(p)                                               # the group's header is the first member's
                msgs.append((bare, FTS.wideband_content(p)[2]))
    assert not any('VCOADD' in m for b, m in msgs if b == 'all') and all('VCOADD none in the members' in m for b, m in msgs if b == 'one'), msgs


# =====================================================================================================================
# 5. the search
# =====================================================================================================================

def test_the_engines_residual_without_a_co_add():
    from exopipe.phase3.lib.search import deep_search as DSE
    x = np.random.RandomState(1).normal(0.0, 1.0, (32, 32))
    x[0, 0], x[1, 1] = 0.0, np.nan
    m = np.full_like(x, 0.5)
    m[2, 2] = 0.0
    with Patch((DSE, '_REFINE_OFF', True), (DSE, '_STRIATION_OFF', True)):
        a, b = DSE._residual(x, None, None, None, None), DSE._residual(x, m, None, None, None)
    assert np.isnan(a[0, 0]) and np.isnan(a[1, 1]) and a[2, 2] == x[2, 2] and np.isnan(b[2, 2])
    v = np.isfinite(b)
    assert v.sum() == x.size - 3 and np.array_equal(a[v], x[v]) and np.allclose(a[v] - b[v], 0.5)


def frame(bare, stokes='V', cadence='deep'):
    """(header of the archive frame the engine writes, {epochs the engine takes as bare}) of a residual with or without the card."""
    import test_frame_names as FN
    from exopipe.phase3.lib.search import deep_search as DSE
    base, d = os.path.join(FN.T, f'vcoadd_{os.getpid()}'), '2024-12-18'
    try:
        p = FN.residual(base, d, stokes, '18MHz', ('SHSCALE',), lstbin=3 if cadence == '10min' else None)
        if bare:
            W.set_cards(p, VCOADD='none')
        mf = os.path.join(base, 'master.fits')
        fits.writeto(mf, np.zeros((4, 4), np.float32), fits.Header([('NSTACK', 9), ('COADDOP', 'ivw-mean-v3'), ('CONSTDIG', 'abc123'),
                                                                    ('HRSCVER', 'h1')]))
        h = DSE._archive_frame_header(FN.wcs_header(), base, d, '18MHz', stokes, 1.0, 0.4, 0.02, 0.03, mf, None, mf, 'T', '08h x', cadence=cadence)
        return h, DSE._bare_v(base, '18MHz', [d, '2024-12-19'])
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_the_archived_search_frame_names_no_co_add():
    from exopipe.phase3.lib.frames import tests as FT
    for cadence in ('deep', '10min'):
        (h, took), (h0, took0) = frame(True, cadence=cadence), frame(False, cadence=cadence)
        assert took == {'2024-12-18'} and took0 == set()
        assert h['VCOADD'] == 'none' and h['MSTRFILE'] == 'none' and h['MSUB'] is False and h['LOOMSTR'] is False, h
        assert not any(c in h for c in ('MSUBFILE', 'MSTRDIG', 'MSTRNSTK', 'MSTRCOOP', 'MSTRMJD', 'MSTRHRV', 'LOOEXCL'))
        said, said0 = (''.join(map(str, y['HISTORY'])) for y in (h, h0))
        assert '(epoch), no co-add subtracted' in said and '(epoch) minus master.fits' in said0 and ' minus master.fits' not in said, said
        assert h0['MSTRFILE'] == 'master.fits' and h0['MSUB'] is True and h0['MSTRHRV'] == 'h1' and 'VCOADD' not in h0
        assert h['PRODNAME'] == h0['PRODNAME'] and h['STRIWIN'] == h0['STRIWIN']

        def used(hdr, **cards):
            for k, v in cards.items():
                hdr[k] = v
            with Patch((FT, '_header_data', lambda p: (hdr, None)), (FT, '_frame_ident', lambda p, q: ('2024-12-18', S, '18MHz', None))):
                return FT.master_used('x.fits')[0]
        S = 'V'
        assert used(h.copy()) and used(h0.copy())
        for cards in (dict(MSUB=True), dict(LOOMSTR=True), dict(MSTRFILE='V_deep.fits'), dict(MSUBFILE='V_deep.fits'), dict(MSTRDIG='a')):
            assert not used(h.copy(), **cards), cards
        nameless = h.copy()
        nameless.remove('VCOADD')
        assert not used(nameless)
        S = 'I'
        assert not used(h.copy())                                                    # Stokes I always has a Master subtracted


def test_the_engine_refuses_a_residual_it_cannot_read():
    from exopipe.phase3.lib.search import deep_search as DSE
    base = tempfile.mkdtemp(prefix='vcoadd_engine_')
    try:
        os.makedirs(os.path.join(base, 'subtracted'))
        p = os.path.join(base, 'subtracted', '2024-12-18_V_sub_18MHz.fits')
        assert DSE._bare_v(base, '18MHz', ['2024-12-18']) == set()                   # no file: the gates that name it
        fits.writeto(p, np.zeros((3, 3), np.float32), fits.Header([('VCOADD', 'none')]))
        assert DSE._bare_v(base, '18MHz', ['2024-12-18']) == {'2024-12-18'}
        with open(p, 'r+b') as f:
            f.truncate(100)
        refuses(lambda: DSE._bare_v(base, '18MHz', ['2024-12-18']), 'cannot be read')
        assert DSE._bare_v(base, '18MHz', ['2024-12-18'], searched=False) == set()   # a Stokes I search does not read it
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_the_search_gates_of_such_a_night():
    from exopipe.phase3.lib.search import admitted as ADS, wideband_admission as WA
    said = f'{VS.BARE} (x)'
    adm = {A1: dict(verdict='admitted', v_products=said, qa3_rms_mjy='1', stage2_i_rms_mjy='5', stage2_v_rms_mjy=''),
           A2: dict(verdict='admitted', v_products='admitted', qa3_rms_mjy='1', stage2_i_rms_mjy='5', stage2_v_rms_mjy='')}
    assert ADS.bare_v(adm) == {A1} and ADS.same_state_v(adm) == set()                 # searched in Stokes V: nothing is left out
    days = [f'2025-01-{x:02d}' for x in range(1, 9)]
    wrows = [dict(date=d, qa3_rms_mjy='1') for d in days]
    prows = [dict(date=d, i_rms_mjy='5', v_rms_mjy='5') for d in days]
    got = WA.unmeasured_nights(wrows, prows, adm, [A1, A2], dict(sanity_min=5, tier_min=5))
    assert A1 not in got and list(got.get(A2, {})) == ['V'], got                      # without the words an empty value stays unmeasured


# =====================================================================================================================
# 6. later readers of the cards
# =====================================================================================================================

def test_the_jupiter_track_reads_no_master_in_such_a_frame():
    from exopipe.phase3.lib.catalog import tests_per_instant as TPI
    d = tempfile.mkdtemp(prefix='v_nocoadd_')
    try:
        cell = os.path.join(d, '04h_82MHz')
        os.makedirs(cell)
        cases = {'2024-12-01': dict(BARE_CARDS), '2024-12-02': dict(JUPMASK=0.0), '2024-12-03': dict(JUPMASK=30.0)}
        with open(os.path.join(cell, 'frames.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['key', 'stokes', 'sub_path'])
            for k, cards in cases.items():
                p = os.path.join(cell, k + '.fits')
                fits.writeto(p, np.zeros((3, 3), np.float32), fits.Header(list(cards.items())))
                w.writerow([k, 'V', p])
        got = {k: TPI.mask_evidence('10min', '04h', '82MHz', 'V', k, None, dict(tenmin_tree=d), {})[0] for k in cases}
        assert got == {'2024-12-01': 'masked', '2024-12-02': 'unmasked', '2024-12-03': 'masked'}, got
    finally:
        shutil.rmtree(d, ignore_errors=True)


TESTS = [f for n, f in list(globals().items()) if n.startswith('test_') and callable(f) and f.__module__ == __name__]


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
