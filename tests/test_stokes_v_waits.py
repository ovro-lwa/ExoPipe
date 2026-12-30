#!/usr/bin/env python3
"""STANDING TEST - the Stokes V searches of a night wait for a co-add of the night's own calibration (core/v_state.py), data-free.

Gregg 2026-12-28 (R-GREGG-20261228-NEW-STOKES-V-COADDS-FROM-10-NIGHTS-20-BETTER): new nights carry another X-Y phase curve, later
leakage tables too; their one-hour and 10-minute Stokes V searches subtract multi-night co-adds and wait until ones of the same
calibration are installed. Everything else of the hour runs. Since 2026-12-30 this is masters_admit.V_OTHER_STATE = 'wait'
(waiting_rule); the ruled value 'none' subtracts nothing instead: tests/test_stokes_v_no_coadd.py.

  1. the state of an image: no cards = the old fixed table; the curve, the tables and the leakage map each make another state; an
     unreadable header or a card of another type refuses; two states in one co-add refuse; a fixed product is not touched by stamp
  2. a waiting unit: status 'waiting', not refused, not failed, not done; the run's exit code; the chain goes on, the item ends
     'done' and its summary, `run status` and the hour's email say that Stokes V waits
  3. the 10-minute residuals: a night of the old state is made as before, with the same units and nothing new on disk; a night of a new
     state has its Stokes I residuals and one waiting unit per subband, named with the LST, subband, date and both states, and the
     note that names the stacks to keep; a retry changes nothing; an unreadable card refuses; one subband still waiting holds the whole
     night; once the V Masters have the state the Stokes V residuals are made, Stokes I stays as it was
     The one-hour wait of the night holds its 10-minute Stokes V; one night has one calibration; the subtraction itself checks it, too
  3b. the batch steps: a stack carries the calibration of its cube; nights of two calibrations refuse the V Masters alone, with what is
     on disk kept, and Stokes I runs; the V Masters of a root of new nights carry their calibration, and release the nights they serve
  4. the chain 'epoch-v': its steps hold the hour's own allowance keys, its 10-minute search takes Stokes V alone
  5. `run waiting` and the item list waiting:<LST>: ready, waiting, member

Run standalone:  python tests/test_stokes_v_waits.py [test name ...]
"""
import contextlib
import functools
import io
import json
import os
import shlex
import shutil
import socket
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

import test_runner_cell_refusal as RB                                               # noqa: E402
import test_sublst_nonmember as NB                                                  # noqa: E402
from exopipe.phase3.config import CFG                                               # noqa: E402
from exopipe.phase3.core import record, v_state as VS                               # noqa: E402
from exopipe.phase3.core.record import Refusal, Waiting                             # noqa: E402
from exopipe.phase3.lib.masters import sublst_nonmember as NM, tier_sublst as TS       # noqa: E402

CURVE = 'xy_20261215'
NEW = VS.State(CURVE, 'fixed', 'none')
LST, NIGHT = NB.LST, NB.NEW


def waiting_rule(test):
    """The test under the rule of 2026-12-28, masters_admit.V_OTHER_STATE = 'wait' (the ruled 'none': tests/test_stokes_v_no_coadd.py)."""
    @functools.wraps(test)
    def run():
        with NB.Patch((CFG.masters_admit, 'V_OTHER_STATE', 'wait')):
            test()
    return run


def refuses(fn, *words):
    try:
        fn()
    except Refusal as e:
        assert all(w in str(e) for w in words), (words, str(e))
        return str(e)
    raise AssertionError(f'nothing refused; expected {words}')


def set_cards(path, **cards):
    with fits.open(path, mode='update', memmap=False) as h:
        for k, v in cards.items():
            h[0].header[k] = v


def tree_bytes(root, skip=('_records',)):
    out = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in skip]
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = os.readlink(p) if os.path.islink(p) else open(p, 'rb').read()
    return out


# =====================================================================================================================
# 1. the state
# =====================================================================================================================

def test_the_state_of_an_image():
    assert VS.of_cards({'BUNIT': 'Jy/beam'}, 'x') == VS.FIXED == ('fixed', 'fixed', 'none')
    assert VS.of_cards({'XYCURVE': 'fixed', 'LEAKCOR': False}, 'x') == VS.FIXED        # as Phase 1 writes them (pull request 387)
    assert VS.of_cards({'XYCURVE': CURVE}, 'x') == NEW
    assert VS.of_cards({'LEAKCOR': True}, 'x').tables == 'corrected' and VS.of_cards({'LEAKCOR': False}, 'x') == VS.FIXED
    assert VS.of_cards({'LEAKVER': 'v3'}, 'x').leakage == 'v3'
    for cards in ({}, None, {'XYCURVE': 5}, {'XYCURVE': ' '}, {'LEAKCOR': 'yes'}, {'LEAKCOR': 1}, {'LEAKVER': None}):
        refuses(lambda c=cards: VS.of_cards(c, 'img.fits'), 'V-STATE', 'img.fits')
    refuses(lambda: VS.of_all({'a': VS.FIXED, 'b': NEW}, 'the co-add'), 'V-STATE', 'the co-add', 'a', 'b', CURVE)
    refuses(lambda: VS.of_all({}, 'the co-add'), 'V-STATE')
    d = tempfile.mkdtemp(prefix='v_state_')
    try:
        p = os.path.join(d, 'a.fits')
        fits.writeto(p, np.zeros((3, 3), np.float32), fits.Header([('BUNIT', 'Jy/beam')]))
        raw = open(p, 'rb').read()
        VS.stamp(p, VS.FIXED)
        assert open(p, 'rb').read() == raw and VS.of_file(p) == VS.FIXED            # a product of today is not touched
        full = VS.State(CURVE, 'corrected', 'v3')
        VS.stamp(p, full)
        assert VS.of_file(p) == full
        VS.stamp(p, VS.FIXED)                                    # its header copied from an image of another state
        assert VS.of_file(p) == VS.FIXED and not any(k in fits.getheader(p) for k in VS.CARDS)
        with fits.open(p, mode='update', memmap=False) as h:                          # a header of three blocks, the cards in the last
            for i in range(80):
                h[0].header[f'CARD{i}'] = i
        VS.stamp(p, full)
        long = open(p, 'rb').read()
        assert VS.of_file(p) == full and b'XYCURVE' not in long[:5760]
        for bad in (b'', b'not a FITS file', bytes(5760), raw[:1000], long[:5760]):   # empty, foreign, zeros, a header cut short
            open(p, 'wb').write(bad)
            refuses(lambda: VS.of_file(p), 'V-STATE', p)
        refuses(lambda: VS.of_file(p + '.absent'), 'V-STATE')
        # the note: absent is no answer 'waits'; a corrupt one refuses
        assert VS.night_state(d, LST, NIGHT) is None and VS.noted_nights(d, LST) == set()
        VS.write_note(d, LST, NIGHT, VS.WAITING, 'r1', {'73MHz': 'why'}, keep=['/k'])
        assert VS.night_state(d, LST, NIGHT) == VS.WAITING and VS.noted_nights(d, LST) == {NIGHT}
        VS.write_note(d, LST, NIGHT, VS.RELEASED, 'r2')
        n = VS.read_note(d, LST, NIGHT)
        assert [x['state'] for x in n['history']] == ['waiting', 'released'] and n['keep'] == ['/k'] and n['reasons'] == {'73MHz': 'why'}
        assert VS.noted_nights(d, LST) == set() and VS.noted_nights(d, LST, waiting_only=False) == {NIGHT}
        open(VS.note_path(d, LST, NIGHT), 'w').write('{')
        refuses(lambda: VS.night_state(d, LST, NIGHT), 'V-STATE', 'V_WAITING.json')
    finally:
        shutil.rmtree(d, ignore_errors=True)


# =====================================================================================================================
# 2. the record, the chain, the email
# =====================================================================================================================

def test_a_waiting_unit_and_the_runs_exit_code():
    d = tempfile.mkdtemp(prefix='v_waits_')
    try:
        why = VS.reason('04h', '41MHz', '2026-12-20', NEW, VS.FIXED, 'the V Master M.fits')
        for word in ('V-WAIT', '04h', '41MHz', '2026-12-20', CURVE, 'fixed', 'M.fits'):
            assert word in why, why

        def run(*ends):
            r = record.Run('search', ['t'], d, CFG)
            for i, e in enumerate(ends):
                with r.unit(f'u{i}', cell='04h_41MHz') as u:
                    if e is not None:
                        raise e
                    p = os.path.join(d, f'o{i}.csv')
                    open(p, 'w').write('a\n1\n')
                    u.plan(p, 'csv_table')
                    u.add_output(p, 'csv_table')
            return r
        r = run(None, Waiting(why))
        assert [u.status for u in r.units] == ['done', 'waiting'] and r.exit_code() == record.EXIT_DONE
        rec = record.load_record(d, 'search', 'u1')
        assert rec['status'] == 'waiting' and rec['reason'] == why and not rec.get('outputs')
        assert run(Waiting(why)).exit_code() == record.EXIT_NO_INPUT
        assert run(Waiting(why), record.NoInput('x')).exit_code() == record.EXIT_NO_INPUT
        assert run(None, Waiting(why), Refusal('G-X: x')).exit_code() == record.EXIT_REFUSED
        run(None)                                                         # u0 done; a later run where it waits keeps that record
        run(Waiting(why))
        assert record.load_record(d, 'search', 'u0')['status'] == 'done'
        # a cell that an earlier step of the hour refused is refused, not waiting
        os.environ[record.UPSTREAM_ENV] = json.dumps([{'cell': '04h_41MHz', 'subband': None, 'step': 'masters', 'code': 'A-X'}])
        try:
            r = record.Run('search', ['t'], d, CFG)
            for band in ('41MHz', '46MHz'):
                r.waits(f'w{band}', why, cell=f'04h_{band}')
        finally:
            os.environ.pop(record.UPSTREAM_ENV)
        assert [u.status for u in r.units] == ['refused', 'waiting'] and 'UPSTREAM-REFUSED' in r.units[0].reason, [u.reason for u in r.units]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_the_chain_goes_on_and_says_that_stokes_v_waits():
    from exopipe.phase3.core import driver, runner
    from exopipe.phase3.lib.notify import block
    from exopipe.phase3.steps import run as RS
    why = VS.reason('04h', '41MHz', '2025-10-14', NEW, VS.FIXED, 'the V Master M.fits')
    with RB.Scratch('vwait') as d:
        repo, sha = RB._fake_repo(d)
        out = RB._outcome(d, [('04h_41MHz_I', '04h_41MHz', 'done', '')], name='search')
        out['units'].append(dict(unit='04h_41MHz_V', cell='04h_41MHz', subband=None, status='waiting', reason=why, upstream=False))
        some, alone = RB._write(d, 'some', out), RB._write(d, 'alone', dict(out, units=out['units'][1:]))
        both = RB._outcome(d, [('04h_41MHz_I', '04h_41MHz', 'done', ''), ('04h_Red_I', '04h_Red', 'refused', 'G-X: x')], name='search')
        ref = RB._write(d, 'ref', dict(both, units=both['units'] + out['units'][1:]))
        hour = '04h_2025-10-14'
        chains = {'tv': [f'search {some} 0 --tier deep --epochs {{item}}', f'masters {alone} 3 --tier deep --epochs {{item}}',
                         'pages - 0 --epochs {item}'],
                  'tr': [f'search {ref} 2 --tier deep --epochs {{item}}', 'pages - 0 --epochs {item}'],
                  'tf': [f'search {some} 0 --tier deep --epochs {{item}}', 'photometry - 1 --epochs {item}'],
                  't0': ['search - 0 --tier deep --epochs {item}', 'pages - 0 --epochs {item}']}
        with RB.runner_cfg(JOBS_ROOT=os.path.join(d, 'jobs'), CODE_REPO=repo, CODE_WORKTREES_ROOT=os.path.join(d, '_code'), POLL_S=1,
                           CHAINS=chains, CHAIN_FINALLY={}, CELL_REFUSAL_CHAINS=('tv', 'tr', 't0')):
            def run(chain):
                job = runner.submit(None, [], [hour], [(socket.gethostname(), 1)], start=False, chain=chain, code=sha)
                runner.worker(job)
                p = os.path.join(runner.job_dir(job), 'items', f'{hour}.json')
                return job, runner.item_state(job, hour), block.chain_summary(p)
            job, st, (t, ok) = run('tv')
            assert st['status'] == 'done' and [s['status'] for s in st['steps']] == ['done', 'no-input', 'done'], st
            assert st['steps'][0]['waiting'] == [{'cell': '04h_41MHz', 'subband': None, 'unit': '04h_41MHz_V', 'reason': why}]
            assert st['steps'][0]['units'] == {'done': 1, 'waiting': 1} and not st.get('refused_cells')
            assert st['summary'].startswith('COMPLETE (3 steps); Stokes V waits for a new co-add (V-WAIT): search --tier deep (1), '
                                            'masters --tier deep (1)'), st['summary']
            assert ok is True and 'Stokes V waits' in t and CURVE in t and 'search --tier deep (1)' in t, t
            assert 'Stokes V waits' in RS._status_line(runner.load_job(job), hour, st)
            _j, st, (t, ok) = run('tr')                                    # beside a refusal: each keeps its own word
            assert st['status'] == 'cells-refused' and [c['cell'] for c in st['refused_cells']] == ['04h_Red'], st
            assert 'COMPLETE with 1 refused cell' in st['summary'] and 'Stokes V waits' in st['summary'], st['summary']
            assert ok is False and 'COMPLETE with 1 refused cell' in t and 'Stokes V waits' in t, t
            _j, st, (t, ok) = run('tf')
            assert st['status'] == 'failed' and ok is False and 'Stokes V waits' in t, (st['status'], t)
            _j, st, (t, ok) = run('t0')                                    # an hour without a waiting unit reads as before
            assert st['summary'] == 'COMPLETE (2 steps)' and t == 'Phase 3 chain: done (2 steps: 2 done).', (st['summary'], t)
            assert not any('waiting' in s for s in st['steps'])
    assert "entry['waiting'] = r.waiting_of(outcome)" in open(driver.__file__).read()       # the Slurm driver records the same


def test_the_raw_data_of_a_waiting_subband_is_not_released():
    """driver.retention_subbands: a subband whose Stokes V waits has not gone through the pipeline."""
    from exopipe.phase3.core import driver
    sbs = tuple(CFG.instrument.ALL_SUBBANDS)
    units = {sb: {'done': 2} for sb in sbs}
    units['41MHz'] = {'done': 1, 'waiting': 1}
    job = {'chain_steps': [['s1', '--epochs', 'E']]}
    with NB.Patch((CFG.driver, 'RETENTION_EVIDENCE_STEPS', ('s1',))):
        keep, why = driver.retention_subbands(job, {'epoch': f'{LST}_{NIGHT}', 'outcome': 'done'},
                                              {'status': 'done', 'steps': [{'status': 'done', 'unit_subbands': units}]})
    assert why is None and [sb for sb in sbs if sb not in keep] == ['41MHz'], (keep, why)


# =====================================================================================================================
# 3. the 10-minute residuals
# =====================================================================================================================

SB1, SB2 = '18MHz', '73MHz'


@contextlib.contextmanager
def night_tree(**cards):
    """A 10-minute root with one new night; ``cards`` on its V stacks. No one-hour admission record (an empty deep root)."""
    with NB.Tree(sbs=(SB1, SB2)) as t:
        with NB.Patch((CFG.paths, 'COADD_SB_ROOT', os.path.join(t.dir, 'deep'))):
            for sb in t.sbs:
                for k in t.windows:
                    if cards:
                        set_cards(t.window(sb, 'V', k), **cards)
            yield t


def states(run):
    return {u.name[len(f'nonmember_{LST}_{NIGHT}_'):]: u.status for u in run.units}


def install_masters(t, sbs, **cards):
    for sb in sbs:
        for k in range(6):
            set_cards(t.master_paths(sb, 'V', k)[0], **cards)


def test_a_night_of_the_old_state_is_made_as_before():
    with night_tree() as t:
        r, _ = t.run()
        assert states(r) == {SB1: 'done', SB2: 'done'}
        assert all(len(u.outputs) == 8 and u.meta['stokes'] == ['I', 'V'] for u in r.units)
        assert not os.path.exists(VS.note_path(t.root, LST, NIGHT))                 # no note, no card
        assert not any(c in fits.getheader(p) for p in t.residuals() for c in VS.CARDS)
        assert NM.night_owed(r, TS.Opts(), LST, NIGHT) == {SB1: ['I', 'V'], SB2: ['I', 'V']}


@waiting_rule
def test_a_new_curve_waits_and_stokes_i_runs():
    with night_tree(XYCURVE=CURVE) as t:
        r, _ = t.run()
        assert states(r) == {SB1: 'done', SB1 + '_V': 'waiting', SB2: 'done', SB2 + '_V': 'waiting'}, [(u.name, u.reason) for u in r.units]
        assert r.exit_code() == record.EXIT_DONE
        assert t.residuals() == sorted(t.resid(sb, 'I', k) for sb in t.sbs for k in t.windows)       # no Stokes V residual
        rec = record.load_record(t.root, 'frames', f'nonmember_{LST}_{NIGHT}_{SB1}_V')
        for word in ('V-WAIT', LST, SB1, NIGHT, CURVE, 'fixed'):
            assert word in rec['reason'], rec['reason']
        note = VS.read_note(t.root, LST, NIGHT)
        assert note['state'] == 'waiting' and set(note['reasons']) == {SB1, SB2}
        assert note['keep'] == [os.path.join(t.root, LST, f'{LST}_{NIGHT}')] and os.path.isdir(note['keep'][0])
        assert NM.night_owed(r, TS.Opts(), LST, NIGHT) == {SB1: ['I'], SB2: ['I']}
        # a dry run says the same and writes nothing
        before = tree_bytes(t.root, skip=())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            t.run(dry=True)
        assert buf.getvalue().count('WOULD WAIT') == 2 and tree_bytes(t.root, skip=()) == before, buf.getvalue()
        # a rerun of the hour: Stokes V waits again, no refusal of Stokes V, no file changed
        before = tree_bytes(t.root)
        r, _ = t.run(stokes=('V',))
        assert states(r) == {SB1 + '_V': 'waiting', SB2 + '_V': 'waiting'} and r.exit_code() == record.EXIT_NO_INPUT
        assert tree_bytes(t.root) == before


@waiting_rule
def test_leakage_states_wait_too():
    for cards in ({'LEAKCOR': True}, {'LEAKVER': 'v3'}):
        with night_tree(**cards) as t:
            r, _ = t.run()
            assert states(r)[SB1 + '_V'] == 'waiting' and states(r)[SB1] == 'done', (cards, states(r))


def test_an_unreadable_state_refuses():
    with night_tree(XYCURVE=5) as t:
        r, _ = t.run()
        assert [u.status for u in r.units] == ['refused'] and 'V-STATE' in r.units[0].reason, [(u.name, u.reason) for u in r.units]
        assert not t.residuals() and not os.path.exists(VS.note_path(t.root, LST, NIGHT))
    with night_tree() as t:                                              # two calibrations in one night's stacks
        set_cards(t.window(SB1, 'V', 2), XYCURVE=CURVE)
        r, _ = t.run()
        assert [u.status for u in r.units] == ['refused'] and 'images of different Stokes V calibration' in r.units[0].reason, r.units[0].reason


@waiting_rule
def test_the_later_run_makes_stokes_v_alone():
    with night_tree(XYCURVE=CURVE) as t:
        t.run()
        i_before = {p: open(p, 'rb').read() for p in t.residuals()}
        install_masters(t, [SB1], XYCURVE=CURVE)                          # the other subband's V Master is still the old one
        r, _ = t.run(stokes=('V',))
        assert states(r) == {SB1 + '_V': 'waiting', SB2 + '_V': 'waiting'} and len(t.residuals()) == 8, states(r)
        install_masters(t, [SB2], XYCURVE=CURVE)
        r, _ = t.run(stokes=('V',))
        assert states(r) == {SB1 + '_V': 'done', SB2 + '_V': 'done'}, [(u.name, u.status, u.reason) for u in r.units]
        assert VS.night_state(t.root, LST, NIGHT) == VS.RELEASED
        assert {p: open(p, 'rb').read() for p in i_before} == i_before                       # Stokes I as it was
        for sb in t.sbs:
            for k in t.windows:
                d = t.data[(sb, 'V', k)]
                want = (d['stack'].astype(np.float64) - d['master'].astype(np.float64)).astype(np.float32)
                got = fits.getdata(t.resid(sb, 'V', k), memmap=False)
                assert np.array_equal(np.isnan(got), np.isnan(want)) and np.array_equal(got[np.isfinite(want)], want[np.isfinite(want)])
        assert NM.night_owed(r, TS.Opts(), LST, NIGHT) == {SB1: ['I', 'V'], SB2: ['I', 'V']}


@waiting_rule
def test_the_later_run_under_the_hours_key_leaves_stokes_i_standing():
    """The chain 'epoch-v' gives no --stokes to this step: under the hour's key the Stokes I units stand, a second run changes nothing."""
    old = CFG.allow_key
    with night_tree(XYCURVE=CURVE) as t:
        try:
            CFG.allow_key = 'frames:sublst:epoch'
            t.run()
            install_masters(t, t.sbs, XYCURVE=CURVE)
            for again in (False, True):
                r, _ = t.run()
                want = 'skipped-valid' if again else 'done'
                assert states(r) == {SB1: 'skipped-valid', SB1 + '_V': want, SB2: 'skipped-valid', SB2 + '_V': want}, \
                    [(u.name, u.status, u.reason) for u in r.units]
                assert r.exit_code() == record.EXIT_DONE
        finally:
            CFG.allow_key = old


def hour_row(t, sb, state, v_products):
    """The night's row in admissions.csv of the one-hour cell <LST>_<sb>, its V image of ``state`` and the cell's I Master."""
    from exopipe.phase3.lib.masters import admit as A, admit_stages as AS
    cd = os.path.join(CFG.paths.COADD_SB_ROOT, f'{LST}_{sb}')
    os.makedirs(os.path.join(cd, 'coadd_final'), exist_ok=True)
    v = os.path.join(cd, 'night_V.fits')
    for p, cards in ((v, []), (A.master_path(cd), [('CONSTDIG', 'a' * 16)])):
        fits.writeto(p, np.ones((4, 4), np.float32), fits.Header([('BUNIT', 'Jy/beam')] + cards), overwrite=True)
    VS.stamp(v, state)
    dig, md5 = A.master_identity(cd)
    AS.write_admissions(cd, [dict(date=NIGHT, verdict='admitted', v_products=v_products, v_image=v, reference_constdig=dig,
                                  reference_md5=md5)])
    return v


def test_a_one_hour_wait_holds_the_tenmin_stokes_v():
    """ONE answer for the night: its one-hour Stokes V waits, its window Masters have its calibration already."""
    with night_tree(XYCURVE=CURVE) as t:
        install_masters(t, t.sbs, XYCURVE=CURVE)
        hour_row(t, SB1, NEW, 'waiting (V-WAIT: the one-hour V Master is the old one)')
        r, _ = t.run()
        assert states(r) == {SB1: 'done', SB1 + '_V': 'waiting', SB2: 'done', SB2 + '_V': 'waiting'}, states(r)
        assert 'the one-hour V Master is the old one' in r.units[1].reason and VS.night_state(t.root, LST, NIGHT) == VS.WAITING
        os.remove(os.path.join(CFG.paths.COADD_SB_ROOT, f'{LST}_{SB1}', 'coadd_final', 'admissions.csv'))
        hour_row(t, SB1, NEW, 'admitted')
        r, _ = t.run(stokes=('V',))
        assert states(r) == {SB1 + '_V': 'done', SB2 + '_V': 'done'}, [(u.name, u.reason) for u in r.units]


def test_one_night_has_one_calibration():
    """The 10-minute stacks against the night's one-hour V image: another set of leakage tables refuses; the I to V map may differ."""
    for state, want in ((VS.FIXED, 'refused'), (VS.State('fixed', 'corrected', 'v3'), 'done')):
        with night_tree(LEAKCOR=True) as t:
            install_masters(t, t.sbs, LEAKCOR=True)
            img = hour_row(t, SB2, state, 'admitted')
            r, _ = t.run()
            assert {u.status for u in r.units} == {want}, (state, [(u.name, u.status, u.reason) for u in r.units])
            if want == 'refused':
                assert all('one night has one calibration' in u.reason and img in u.reason for u in r.units) and not t.residuals()


def test_the_subtraction_itself_checks_the_calibration():
    """sublst_nonmember.assess: also for a caller that did not ask v_night, no V stack against a Master of another state."""
    from exopipe.phase3.core.exclusions import Exclusions
    with night_tree(LEAKCOR=True) as t:
        run = record.Run('frames', ['t'], t.root, CFG)
        ask = lambda S: NM.assess(run, t.root, LST, f'{LST}_{NIGHT}', SB1, S, 'record', Exclusions())['refuse']    # noqa: E731
        assert ask(['I']) is None
        why = ask(['I', 'V'])
        assert why and why.startswith('V-STATE') and 'corrected' in why, why
        install_masters(t, [SB1], LEAKCOR=True)
        assert ask(['I', 'V']) is None


def test_an_unreadable_one_hour_image_does_not_stop_stokes_i():
    """The 10-minute step reads the one-hour V image's calibration, too: one that cannot be read is refused there, by its own step."""
    with night_tree() as t:
        p = os.path.join(t.dir, 'empty_V.fits')
        open(p, 'w').close()
        from exopipe.phase3.core import inputs as CI
        with NB.Patch((CI, 'latest_science_dir', lambda *a, **k: t.dir), (CI, 'stokes_v_image', lambda *a, **k: p)):
            r, _ = t.run()
        assert states(r) == {SB1: 'done', SB2: 'done'} and len(t.residuals()) == 16, [(u.name, u.status, u.reason) for u in r.units]


# =====================================================================================================================
# 3b. the batch steps
# =====================================================================================================================

def test_a_stack_carries_the_calibration_of_its_cube():
    """The stacker copies the header of the I Master's grid or of one frame: the stack unit names the state of the cube's frames."""
    from exopipe.phase3.core import exclusions, validate
    full = VS.State(CURVE, 'corrected', 'v3')
    d = tempfile.mkdtemp(prefix='v_stack_')
    try:
        cell = f'{LST}_{NIGHT}'
        cards = fits.Header([(k, v) for k, v, _c in VS.cards_of(full)]).tostring(sep='\n')
        for S in 'IV':
            t = fits.BinTableHDU.from_columns([fits.Column('source_file', '20A', array=['a.fits', 'b.fits']),
                                               fits.Column('header', '900A', array=[cards, cards]),
                                               fits.Column('blank', 'L', array=[False, False])], name='FRAME_TABLE')
            p = os.path.join(d, 'cubes', cell, f'{cell}_{SB1}_{S}_flowcube.fits')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            fits.HDUList([fits.PrimaryHDU(), t]).writeto(p)
        some = os.path.join(d, 'some')
        open(some, 'w').write('x')

        def engine(u, stage, short, args, log, *a, **k):
            S = args[args.index('--stokes') + 1]
            P = TS.stack_products(d, LST, cell, SB1, S)
            os.makedirs(P['dir'])
            for w in range(2):
                fits.writeto(os.path.join(P['dir'], f'sublst_{cell}_{SB1}_{S}_w{w}.fits'), np.zeros((3, 3), np.float32))
            return 'done', f'SUBLST {cell} {SB1} {S} windows=2', []
        run = record.Run('frames', ['t'], d, CFG)
        no_rule = types.SimpleNamespace(why=lambda *a: None)
        with NB.Patch((TS, 'run_engine', engine), (TS, 'master_path', lambda *a: some), (TS, 'frozen_weights', lambda *a: some),
                      (TS, 'pins_ok', lambda: ([], [])), (TS, 'script', lambda *a: some),
                      (TS, 'solar_audit_path', lambda: some), (exclusions, 'admission', lambda *a, **k: no_rule),
                      (validate, 'run', lambda *a, **k: [])):
            TS._stack_unit(run, TS.Opts(), d, LST, cell, SB1, ['I', 'V'], os.path.join(d, 'cubes'), [])
        assert run.units[-1].status == 'done', run.units[-1].reason
        for S, want in (('I', VS.FIXED), ('V', full)):
            got = {VS.of_file(os.path.join(d, LST, cell, SB1, S, f'sublst_{cell}_{SB1}_{S}_w{w}.fits')) for w in range(2)}
            assert got == {want}, (S, got)
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def loo_root(states):
    """A 10-minute root with one V and one I stack of each night {night: State}; ``go()`` runs the loo stage on it with a stand-in for
    clv15/phase3_sublst_loo.py: one Master per Stokes from every stack under the root, whose header names the curve alone, and the
    residual of every night beside its stack (none of ``lack``)."""
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.flow import tests as FTESTS
    d = tempfile.mkdtemp(prefix='v_loo_')
    calls, lack = [], set()
    try:
        some = os.path.join(d, 'weights.csv')
        open(some, 'w').write('x')
        with open(os.path.join(d, 'decisions.csv'), 'w') as f:
            f.write('lst,subband,date,verdict,reason\n23h,82MHz,2029-12-31,exclude,another cell\n')
        root = os.path.join(d, 'root')

        def stack(n, S):
            return os.path.join(root, LST, f'{LST}_{n}', SB1, S, f'sublst_{LST}_{n}_{SB1}_{S}_w0.fits')
        for n, state in states.items():
            for S in 'IV':
                os.makedirs(os.path.dirname(stack(n, S)))
                fits.writeto(stack(n, S), np.ones((3, 3), np.float32), fits.Header([('BUNIT', 'Jy/beam')]))
                open(os.path.join(os.path.dirname(stack(n, S)), f'admission_{LST}_{n}_{SB1}_{S}.csv'), 'w').close()
            VS.stamp(stack(n, 'V'), state)
        mdir = os.path.join(root, f'{LST}_masters', SB1)

        def engine(u, stage, short, args, log, *a, **k):
            S = args[args.index('--stokes') + 1]
            calls.append(S)
            nights = [n for n in sorted(states) if os.path.exists(stack(n, S))]
            h = fits.Header([(k, v) for k, v, _c in VS.cards_of(VS.of_file(stack(nights[0], S))) if k == 'XYCURVE'])
            os.makedirs(os.path.join(mdir, S))
            fits.writeto(os.path.join(mdir, S, f'sublst_master_{LST}_{SB1}_{S}_w0.fits'), np.ones((3, 3), np.float32), h)
            made = [n for n in nights if n not in lack]
            for n in made:
                fits.writeto(stack(n, S)[:-5] + '_resid_loo.fits', np.zeros((3, 3), np.float32), h)
            return 'done', f'SUBLST-LOO {LST} {SB1} {S} windows=1 residuals={len(made)} refused_night=0', []
        run = record.Run('masters', ['t'], root, CFG)

        def go():
            del calls[:]
            sel = TS.Selection()
            sel.lsts, sel.subbands = [LST], [SB1]
            jobs = [(f'{LST}_{n}', SB1, ['I', 'V'], d) for n in sorted(states)]
            with NB.Patch((TS, 'run_engine', engine), (TS, 'frozen_weights', lambda *a: some), (TS, 'pins_ok', lambda: ([], [])),
                          (TS, 'script', lambda *a: some), (TS, 'load_plan', lambda *a, **k: (jobs, [], 'the test')),
                          (TS, 'stack_gate', lambda *a: ([], [])),
                          (FTESTS, '_weights', lambda *a: ({n: 1.0 for n in states}, some)), (validate, 'run', lambda *a, **k: []),
                          (CFG.paths, 'DATA_DECISIONS', os.path.join(d, 'decisions.csv'))):
                TS.stage_loo(run, TS.Opts(workers=1), sel, root)
            return run.units[-1]
        yield types.SimpleNamespace(root=root, mdir=mdir, calls=calls, lack=lack, go=go, stack=stack)
    finally:
        shutil.rmtree(d, ignore_errors=True)


OLD_NIGHTS = [f'2025-01-{x:02d}' for x in range(1, 5)]
NEW_NIGHTS = [f'2027-01-{x:02d}' for x in range(1, 11)]


def test_nights_of_two_calibrations_refuse_the_v_masters_alone():
    old = {n: VS.FIXED for n in OLD_NIGHTS}
    for other in (NEW, VS.State('fixed', 'corrected', 'none')):                       # the curve, or the leakage tables alone
        with loo_root({**old, NEW_NIGHTS[0]: other}) as t:
            kept = {os.path.join(t.mdir, 'V', f'sublst_master_{LST}_{SB1}_V_w0.fits'): b'the V Master of before',
                    t.stack(OLD_NIGHTS[0], 'V')[:-5] + '_resid_loo.fits': b'its residual'}
            for p, b in kept.items():
                os.makedirs(os.path.dirname(p), exist_ok=True)
                open(p, 'wb').write(b)
            VS.write_note(t.root, LST, NEW_NIGHTS[0], VS.WAITING, 'r', {SB1: 'why'})
            u = t.go()
            assert t.calls == ['I'], (other, t.calls, u.reason)                       # Stokes I is made, no V Master is
            assert [(x['gate'], os.path.basename(x['path'])) for x in u.refused_items] == [('loo.v_xy_curve', 'V')], u.refused_items
            assert u.status == 'refused' and u.reason.startswith(f'G-S06: loo engine refused {LST} {SB1} V: '), u.reason
            assert OLD_NIGHTS[0] in u.reason and NEW_NIGHTS[0] in u.reason, u.reason
            assert {p: open(p, 'rb').read() for p in kept} == kept
            assert os.path.exists(os.path.join(t.mdir, 'I', f'sublst_master_{LST}_{SB1}_I_w0.fits'))
            assert VS.night_state(t.root, LST, NEW_NIGHTS[0]) == VS.WAITING


def test_the_v_masters_of_a_root_of_new_nights():
    """New 10-minute Stokes V Masters (masters/tier_sublst.py): a root that holds the new nights alone. A noted night is released by its
    V residual, not by the run."""
    full = VS.State(CURVE, 'corrected', 'v3')
    with loo_root({n: full for n in NEW_NIGHTS[:9]}) as t:                            # 9 nights: too few for a new calibration
        assert t.go().status == 'refused' and t.calls == ['I']
    with loo_root({n: full for n in NEW_NIGHTS}) as t:
        t.lack.add(NEW_NIGHTS[1])                                                     # the engine refused this night
        for n in NEW_NIGHTS[:2]:
            VS.write_note(t.root, LST, n, VS.WAITING, 'r', {SB1: 'why'})
        u = t.go()
        assert u.status == 'done' and t.calls == ['I', 'V'], (u.status, u.reason)
        assert VS.of_file(os.path.join(t.mdir, 'V', f'sublst_master_{LST}_{SB1}_V_w0.fits')) == full
        assert [VS.night_state(t.root, LST, n) for n in NEW_NIGHTS[:3]] == [VS.RELEASED, VS.WAITING, None]


# =====================================================================================================================
# 4. the later chain
# =====================================================================================================================

def test_the_later_chain_holds_the_hours_own_keys():
    import test_perhour_allowance as PA
    from exopipe.phase3 import cli
    from exopipe.phase3.core import runner
    item = f'{LST}_{NIGHT}'
    lines = [[x.replace('{item}', item) for x in runner._subst_vars(a)] for a in runner.chain_steps('epoch-v')]
    hour = [[x.replace('{item}', item) for x in runner._subst_vars(a)] for a in runner.chain_steps('epoch')]
    keys = [PA.key_of(a) for a in lines]
    assert keys == ['masters:deep:epoch', 'flow:deep:epoch', 'masters:deep:epoch', 'search:deep:epoch', 'photometry:deep:epoch',
                    'frames:sublst:epoch', 'flow:sublst:epoch', 'frames:sublst:epoch', 'search:sublst:epoch'], keys
    # it is the hour's steps in the hour's order: the frames line without the list and the stack, the search with --stokes V alone
    changed = [a for a in lines if a not in hour]
    assert [a[a.index('--stages') + 1] if '--stages' in a else a[a.index('--stokes') + 1] for a in changed] == ['nonmember', 'V'], changed
    assert [hour.index(a) for a in lines if a in hour] == sorted(hour.index(a) for a in lines if a in hour)
    assert not any('snapshot' in a or 'stack' in ' '.join(a) for a in lines)                 # no 10-second product is read
    assert PA.key_of(['search', '--tier', 'sublst', '--stokes', 'I', '--epochs', item]) is None
    assert PA.key_of(['frames', '--tier', 'sublst', '--stages', 'stack', '--epochs', item]) is None
    for name in ('CELL_REFUSAL_CHAINS', 'NOT_ALLOWED_CHAINS', 'CHAIN_REQUIRED_ROOTS'):
        assert 'epoch-v' in getattr(CFG.runner, name), name
    keep, again = set(CFG.runner.RETRY_KEEP_DONE['epoch-v']), set(CFG.runner.RETRY_RERUN_DONE['epoch-v'])
    assert not keep & again and keep | again == {a[0] for a in lines}
    assert not runner.chain_finally('epoch-v') and cli.PERHOUR_CHAIN == 'epoch'


# =====================================================================================================================
# 5. the listing
# =====================================================================================================================

@waiting_rule
def test_the_listing_and_its_item_list():
    from exopipe.phase3.core import cells
    from exopipe.phase3.lib.masters import v_waiting as W
    from exopipe.phase3.steps import run as RS

    def said(items):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = RS.waiting(types.SimpleNamespace(items=items))
        return rc, buf.getvalue()
    with night_tree(XYCURVE=CURVE) as t, NB.Patch((CFG.paths, 'SUBLST_ROOT', t.root)):
        assert W.nights(LST) == [] and said(LST)[1].startswith('0 night(s)')
        t.run()
        (row,) = W.nights(LST)
        assert row['item'] == f'{LST}_{NIGHT}' and row['state'] == W.WAITING and CURVE in row['why'], row
        assert row['waits'] == [f'10-minute {SB1}', f'10-minute {SB2}'] and row['keep'] == [os.path.join(t.root, LST, f'{LST}_{NIGHT}')]
        try:
            cells.expand(f'waiting:{LST}')
            raise AssertionError('a night that still waits was listed to run')
        except ValueError as e:
            assert '1 listed' in str(e), e
        install_masters(t, [SB1], XYCURVE=CURVE)
        assert W.nights(LST)[0]['state'] == W.WAITING
        install_masters(t, [SB2], XYCURVE=CURVE)
        assert W.nights(LST)[0]['state'] == W.READY and cells.expand(f'waiting:{LST}') == [f'{LST}_{NIGHT}']
        rc, text = said(LST)
        assert rc == 0 and f'run submit --chain epoch-v --items waiting:{LST}' in text and 'keep ' + row['keep'][0] in text, text
        t.write_master(SB1, 'V', 0, rows=[('2024-01-01', 1.0), (NIGHT, 0.7)], XYCURVE=CURVE)         # a night of the new co-add
        assert W.nights(LST)[0]['state'] == W.MEMBER and '--items waiting:' not in said(LST)[1], (W.nights(LST), said(LST))
        open(VS.note_path(t.root, LST, NIGHT), 'w').write('{')
        rc, text = said(LST)
        assert rc == 2 and 'V-STATE' in text, (rc, text)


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
