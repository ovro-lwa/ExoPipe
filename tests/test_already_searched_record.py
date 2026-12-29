"""A search refused because its nights are already searched leaves the unit's done record as it was.

A hand-started `search --tier deep --epochs ... --resume` on a finished append found "config changed", ran the unit, was
refused "already searched" and wrote that refusal over the unit's done record (review of PR #306, 2026-12-22). The per-hour
rerun (deep_step.perhour_done) and the removal of superseded attempts then read the night as not done. Such a refusal is
raised before the unit changes anything (record.RefusedUntouched): the done record stays, as for the space gate (PR #304).

    python tests/test_already_searched_record.py          # exit 0 = all pass

No cluster data; no production path is read or written.
"""
import argparse
import contextlib
import importlib
import io
import json
import os
import shlex
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

from exopipe.phase3.config import CFG                        # noqa: E402
from exopipe.phase3.core import record                       # noqa: E402

LST, SCOPE, CELL = '10h', '41MHz', '10h_41MHz'
N1, N2, N3, N4 = '2025-01-10', '2026-12-11', '2026-12-12', '2026-12-13'
KEY = 'search:deep:epoch'


@contextlib.contextmanager
def scratch():
    d = tempfile.mkdtemp(prefix='test_already_searched_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def patched(*triples):
    saved = [(m, a, getattr(m, a)) for m, a, _v in triples]
    for m, a, v in triples:
        setattr(m, a, v)
    try:
        yield
    finally:
        for m, a, v in saved:
            setattr(m, a, v)


def write(p, text):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as fh:
        fh.write(text)
    return p


def put(out, unit, status='done', key=KEY, raw=None, **more):
    """The unit's earlier record. Returns its path and bytes."""
    rec = dict(run_id='search_earlier', step='search', unit=unit, status=status, reason='', commit='abc1234',
               config_hash='of another config', inputs={}, admitted=[N1, N2, N3, N4], outputs=[], **more)
    if key:
        rec['allow_key'] = key
    p = write(record.record_path(out, 'search', unit), json.dumps(rec) if raw is None else raw)
    return p, open(p, 'rb').read()


def read(p):
    with open(p, 'rb') as fh:
        return fh.read()


def refused_over(p, before, words):
    """True when the record at ``p`` is this run's refusal (with ``words``), not the earlier one."""
    r = json.loads(read(p))
    return read(p) != before and r['status'] == 'refused' and words in r['reason']


# ---- the record ------------------------------------------------------------------------------------------------------
def test_an_untouched_refusal_keeps_a_done_record_only():
    dicts = {s: None for s in ('done', 'refused', 'error', 'no-input')}
    raws = {'unreadable': '{"status": "do', 'not a mapping': '["done"]'}
    for name in list(dicts) + list(raws) + ['none']:
        for untouched in (True, False):
            with scratch() as d:
                p, before = (record.record_path(d, 'search', 'u'), b'') if name == 'none' else \
                    put(d, 'u', status=name, raw=raws.get(name))
                run = record.Run('search', ['test'], d, CFG)
                with run.unit('u', cell=CELL) as u:
                    u.refuse('already searched', untouched=untouched)
                if name == 'done' and untouched:
                    assert read(p) == before, 'the done record was written over'
                else:
                    assert refused_over(p, before, 'already searched'), (name, untouched, read(p)[:200])
                assert [(x.name, x.status, x.reason) for x in run.units] == [('u', 'refused', 'already searched')]
                assert run.exit_code() == record.EXIT_REFUSED
                s = json.load(open(run.write_summary()))
                assert [(x['unit'], x['status']) for x in s['units']] == [('u', 'refused')], s['units']


def test_a_record_that_cannot_be_read_stays():
    with scratch() as d:
        p, before = put(d, 'u')
        run = record.Run('search', ['test'], d, CFG)

        def eio(*a):
            raise OSError(5, 'Input/output error')
        with patched((record, 'load_record', eio)):
            with run.unit('u') as u:
                u.refuse('already searched', untouched=True)
        assert read(p) == before and u.status == 'refused'


def test_a_later_unit_outcome_is_written():
    """Only the refusal keeps the earlier record: the same unit that ends done or in an error writes its own."""
    with scratch() as d:
        p, before = put(d, 'u')
        run = record.Run('search', ['test'], d, CFG)
        try:
            with run.unit('u'):
                raise ValueError('stopped')
        except ValueError:
            pass
        assert json.loads(read(p))['status'] == 'error'


def test_the_space_gate_keeps_a_done_record_only():
    """Below a space floor the unit is refused before it is opened: the same rule (test_space_gate.py has the whole gate)."""
    def low():
        raise record.Refusal('SPACE-QUOTA: low')
    for status in ('done', 'refused'):
        with scratch() as d:
            p, before = put(d, 'u', status=status)
            run = record.Run('search', ['test'], d, CFG)
            run.space_gate = types.SimpleNamespace(before_unit=low)
            try:
                run.unit('u')
                raise AssertionError('the unit was opened')
            except record.SpaceRefused:
                pass
            assert run.units[-1].status == 'refused'
            assert read(p) == before if status == 'done' else refused_over(p, before, 'SPACE-QUOTA')


# ---- the deep append ---------------------------------------------------------------------------------------------------
class DeepWorld:
    """One cell with four nights, whose current attempt under ``out`` holds N1 and N2 (N3, N4 admitted, not searched), and what
    preflight asks of the cluster replaced by stand-ins. ``generation``: nights of the master's generation record."""

    def __init__(self, d, generation=(N1,)):
        from astropy.io import fits
        import numpy as np
        self.d, self.out = d, os.path.join(d, 'out')
        self.root = os.path.join(d, 'coadd_sb')
        b = os.path.join(self.root, CELL)
        write(os.path.join(b, 'residuals_provisional.csv'), 'a\n')
        for n in ('night_image_gate.csv', 'epoch_gate.csv'):
            write(os.path.join(b, 'coadd_final', n), 'a\n')
        write(os.path.join(b, 'coadd_final', 'weights.csv'), 'date\n' + ''.join(f'{x}\n' for x in generation))
        h = fits.PrimaryHDU(np.zeros((2, 2), 'f4'))
        h.header['COADDOP'] = CFG.search_inputs.MASTER_GEN
        h.writeto(os.path.join(b, 'coadd_final', f'I_deep_Taper_R075_{SCOPE}.fits'))
        for n in (N1, N2, N3, N4):
            write(os.path.join(b, 'subtracted', f'{n}_I_sub_{SCOPE}.fits'), n)
        self.att = os.path.join(self.out, 'attempts', f'{CELL}_I_20261216T010000')
        write(os.path.join(self.att, 'transients', 'Run_P3S5', 'v_deep_images.csv'),
              'date,stokes,image\n' + ''.join(f'{x},I,x.fits\n' for x in (N1, N2)))
        write(os.path.join(self.out, 'published_I.csv'), f'{CELL},lwacalim07,20261216T010000\n')

    def run(self, nights, resume=True, mode=None, key=None, excluded=()):
        """The unit of ``nights`` through deep_step.run_cell, ``excluded`` of them excluded now. Returns (run, unit name)."""
        from exopipe.phase3.core import exclusions
        from exopipe.phase3.lib.masters import membership
        from exopipe.phase3.lib.search import admitted, deep_step as DS
        ex = types.SimpleNamespace(admitted=lambda lst, band, n: [x for x in n if x not in excluded],
                                   excluded_constituents=lambda lst, band, n: [x for x in n if x in excluded],
                                   fingerprint=lambda: {}, is_excluded=lambda lst, band, n: n in excluded)
        it = DS.Item(CELL, 'I', 'incremental', dates=list(nights), base='published')
        run = record.Run('search', ['test'], self.out, CFG, resume=resume)
        ctx = dict(out=self.out, roots={CELL: self.root}, redo_only=False, label='P3S5', dry_run=False, work_fs=self.d,
                   flow_root=os.path.join(self.d, 'flowroot'), attempts=os.path.join(self.d, 'attempts'), keep_work=False)
        os.makedirs(ctx['flow_root'], exist_ok=True)
        orig = DS._last_register_row

        def later(*a, **k):
            raise record.Refusal('LATER-GATES')            # past the "already searched" gate: the test needs no more
        keep = CFG.allow_key
        with patched((exclusions, 'load', lambda *a, **k: ex), (membership, 'verify_products', lambda b: []),
                     (admitted, 'verify_master', lambda *a, **k: ([], [])),
                     (admitted, 'step_held_18', lambda v: v), (DS, 'pinned_inputs', lambda s, b=None: []),
                     (DS, 'adopt_overlay', later),
                     (DS, '_last_register_row', lambda p, c: orig(p, c) if p.startswith(self.d + os.sep) else None)):
            CFG.allow_key = key
            try:
                DS.run_cell(run, ctx, [it], ['detect', 'publish'], mode)
            finally:
                CFG.allow_key = keep
        return run, it.name


def test_deep_append_already_searched_keeps_its_done_record():
    from exopipe.phase3.lib.search import deep_step as DS
    unit = DS.Item(CELL, 'I', 'incremental', dates=[N2], base='published').name
    for resume in (True, False):
        with scratch() as d:
            w = DeepWorld(d)
            p, before = put(w.out, unit, meta={'attempt': w.att})
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                run, name = w.run([N2], resume=resume)
            assert ('not skipped (config changed)' in said.getvalue()) is resume, said.getvalue()
            u = run.units[-1]
            assert name == unit and len(run.units) == 1 and u.status == 'refused' and 'already searched in' in u.reason, u.reason
            assert read(p) == before, 'the refusal was written over the done record'
            assert run.exit_code() == record.EXIT_REFUSED
            # ... so the hour's own rerun still finds the unit done, and stands
            run, _n = w.run([N2], resume=resume, mode='production', key=KEY)
            u = run.units[-1]
            assert u.status == 'skipped-valid' and 'done by the hour\'s own deep search search_earlier' in u.reason, u.reason
            assert read(p) == before


def test_deep_refusals_that_still_write():
    from exopipe.phase3.lib.search import deep_step as DS

    def name(nights):
        return DS.Item(CELL, 'I', 'incremental', dates=list(nights), base='published').name
    cases = [
        # (nights of the unit, earlier record's status, generation record's nights) -> the refusal written
        ([N2], 'refused', (N1,), 'already searched in'),            # no done record to keep
        ([N2], 'error', (N1,), 'already searched in'),
        ([N2, N3], 'done', (N1,), 'already searched in'),           # N3 is not searched: the done record is not true of it
        ([N2, N3], 'done', (N1, N3), 're-admitted'),
        ([N3], 'done', (N1, N3), 're-admitted'),                    # to be searched again in full
        ([N3], 'done', (N1,), 'LATER-GATES'),                       # not in the attempt: another gate's refusal
    ]
    for nights, status, gen, words in cases:
        with scratch() as d:
            w = DeepWorld(d, generation=gen)
            p, before = put(w.out, name(nights), status=status)
            run, _n = w.run(nights)
            assert run.units[-1].status == 'refused' and refused_over(p, before, words), \
                (nights, status, gen, json.loads(read(p))['reason'])


def test_a_deep_unit_keeps_its_record_only_while_every_night_it_names_stands():
    """A unit of two nights, both searched, and what became of them since: the done record names both."""
    from exopipe.phase3.lib.search import deep_step as DS
    unit = DS.Item(CELL, 'I', 'incremental', dates=[N1, N2], base='published').name
    for excluded, product_gone, status, words in (
            ((), None, 'kept', 'already searched in'),
            ((N1,), None, 'refused', 'already searched in'),            # one night excluded since: the record is not true
            ((N2,), None, 'refused', 'already searched in'),
            ((N1, N2), None, 'no-input', 'excluded by data_decisions.csv'),
            ((), N2, 'refused', 'already searched in')):                # a night whose epoch product is gone
        with scratch() as d:
            w = DeepWorld(d)
            if product_gone:
                os.remove(os.path.join(w.root, CELL, 'subtracted', f'{product_gone}_I_sub_{SCOPE}.fits'))
            p, before = put(w.out, unit, meta={'attempt': w.att})
            run, name = w.run([N1, N2], excluded=excluded)
            u = run.units[-1]
            assert name == unit and words in u.reason, (excluded, product_gone, u.reason)
            if status == 'kept':
                assert u.status == 'refused' and read(p) == before, 'the refusal was written over the done record'
            else:
                r = json.loads(read(p))
                assert (u.status, r['status']) == (status, status) and words in r['reason'], (excluded, product_gone, r)


# ---- the 10-minute search ----------------------------------------------------------------------------------------------
def test_sublst_preflight_marks_only_a_fully_searched_night():
    import test_search_sublst_perhour_rerun as SR
    W = SR.WINDOWS
    key = SR.TS.PERHOUR_KEY
    gone = (SR.NIGHT,)                                              # the night excluded since its search
    for ledger, rec, excluded, change, want, words in (
            (W, None, (), None, True, 'a re-search of a night'),    # every window published
            (W, {'status': 'refused'}, (), None, True, 'a re-search of a night'),    # (kept only when the record is a done one)
            (W, {}, (), SR._night_residual('I'), True, 'the hour\'s own search'),    # the hour's own search, an input rewritten
            (W, {}, gone, None, False, 'is excluded now'),
            (W, None, gone, None, False, 'a re-search of a night'),
            (W[:2], {}, (), None, False, 'a re-search of a night'),  # two of the night's four windows
            ([], {}, (), None, False, 'LATER-GATES')):
        with scratch() as d:
            plan, _u, _l = SR._preflight(d, 'I', ledger, key=key, rec=rec, excluded=excluded, mutate=change)
            assert words in plan['refuse'] and bool(plan.get('untouched')) is want, (len(ledger), rec, excluded, plan['refuse'])


def _sublst_unit(d, date, plan_of, **run_kw):
    from exopipe.phase3.lib.search import tier_sublst as TS
    run = record.Run('search', ['test'], os.path.join(d, 'out'), CFG, **run_kw)
    args = types.SimpleNamespace(sublst_arm='B', replay_attempt=None, sublst_keep_attempt=False)
    with patched((TS, 'preflight', lambda *a, **k: plan_of()), (TS, 'make_lease', lambda *a, **k: None),
                 (TS, 'lease_root', lambda out: os.path.join(out, '_leases')), (TS, 'wait_free', lambda *a, **k: None)):
        TS.run_unit(args, run, CELL, LST, SCOPE, 'I', date, ['detect', 'publish'], os.path.join(d, 'work'))
    return run


def test_sublst_unit_keeps_its_done_record():
    from exopipe.phase3.lib.search import tier_sublst as TS

    def plan(pub, date, **kw):
        return dict(dict(cell=CELL, stokes='I', arm='B', publish=pub, label='SLST10B', date=date, refuse='', noinput='',
                         stand='', gates=[], tree='t', coadd='c', windows=[], excluded_nights=[], phase2_refused={},
                         included_dates=[date], admitted=[date], inputs=[]), **kw)
    for resume in (True, False):
        for untouched in (True, False, None):                       # one night's append, refused by preflight
            with scratch() as d:
                pub = os.path.join(d, 'out', 'search_B', f'{CELL}_I')
                kw = {} if untouched is None else {'untouched': untouched}
                p, before = put(os.path.join(d, 'out'), TS._unit_name('B', CELL, 'I', N2), key=TS.PERHOUR_KEY)
                run = _sublst_unit(d, N2, lambda: plan(pub, N2, refuse='already in the published attempt', **kw), resume=resume)
                assert run.units[-1].status == 'refused' and run.exit_code() == record.EXIT_REFUSED
                assert (read(p) == before) if untouched else refused_over(p, before, 'already in'), (resume, untouched)
        with scratch() as d:                                        # a whole pass over a published cell: starts clean
            pub = os.path.join(d, 'out', 'search_B', f'{CELL}_I')
            os.makedirs(pub)
            p, before = put(os.path.join(d, 'out'), TS._unit_name('B', CELL, 'I'), key=None)
            run = _sublst_unit(d, None, lambda: plan(pub, None), resume=resume)
            u = run.units[-1]
            assert u.status == 'refused' and 'a pass starts clean' in u.reason, (u.status, u.reason)
            assert read(p) == before, 'the refused pass was written over the done record of the published search'


# ---- the snapshot search -----------------------------------------------------------------------------------------------
def test_snapshot_without_staged_frames_keeps_its_done_record():
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.search import tier_snapshot as TN
    cell = f'{LST}_{N2}'
    ex = types.SimpleNamespace(is_excluded=lambda *a: False, admitted=lambda lst, band, n: list(n))
    for resume in (True, False):
        for staged in (False, True):                                # True: the folder is there, without a frame
            with scratch() as d:
                p, before = put(os.path.join(d, 'out'), cell, key=None)
                stage = os.path.join(d, 'stage')
                if staged:
                    os.makedirs(os.path.join(stage, cell))
                args = types.SimpleNamespace(snap_stage_root=stage, work=os.path.join(d, 'work'), snap_bands='all', scopes=None,
                                             snap_pause_1min=False)
                run = record.Run('search', ['test'], os.path.join(d, 'out'), CFG, resume=resume)
                with patched((exclusions, 'for_tier', lambda t: ex), (TN, 'engine_dir', lambda: d)):
                    TN.run_unit(args, run, cell, cell, None, ['subbands', 'ship'])
                u = run.units[-1]
                assert u.status == 'refused', (u.status, u.reason)
                if staged:
                    assert json.loads(read(p))['status'] == 'refused', 'another refusal writes its record'
                else:
                    assert 'no staged frames' in u.reason and read(p) == before, u.reason


# ---- the driver's path -------------------------------------------------------------------------------------------------
def _parsed(argv):
    """The arguments of one chain step's command (``argv`` from the step's name on), as cli.main parses them, and its key."""
    from exopipe.phase3 import cli
    mod = importlib.import_module(f'exopipe.phase3.steps.{argv[0]}')
    sp = argparse.ArgumentParser(prog=argv[0])
    mod.add_arguments(sp)
    cli._common(sp, mod)
    a = sp.parse_args(argv[1:])
    return a, cli._perhour_key(argv[0], sp, a)


def test_the_driver_hands_resume_to_every_search_and_the_record_stays():
    """`exopipe3 drive` forwards --resume to every step of an hour's chain (core/driver.py). The hour's searches keep their
    per-hour keys with it, so a finished append stands; without the stand, --resume finds the config changed, the unit is
    refused, and its done record stays."""
    import test_drive as TD
    chain = list(CFG.runner.CHAINS['epoch'])
    with TD.Scenario('already_searched', chain) as S:
        lines = S.tick([f'{LST}_{N2}'], dry=True)
    argv = [shlex.split(x.split(': ', 1)[1]) for x in lines if x.strip().startswith('step ')]
    assert len(argv) == len(chain) and all('--resume' in a for a in argv), lines
    cfgs = [a for a in argv if a[0] == 'search' or 'search' in a[:4]]
    tiers = {}
    for a in cfgs:
        a = a[a.index('search'):]
        ns, key = _parsed(a)
        assert ns.resume, a
        tiers[ns.tier] = (ns, key)
    got = {t: k for t, (_n, k) in tiers.items()}
    assert got == {'deep': KEY, 'sublst': 'search:sublst:epoch', 'snapshot': None}, got   # (the snapshot tier has no such key)
    ns, key = tiers['deep']
    assert ns.epochs == f'{LST}_{N2}', ns.epochs
    from exopipe.phase3.lib.search import deep_step as DS
    unit = DS.Item(CELL, 'I', 'incremental', dates=[N2], base='published').name
    with scratch() as d:
        w = DeepWorld(d)
        p, before = put(w.out, unit, meta={'attempt': w.att})
        for mode, k, want in (('production', key, 'skipped-valid'),      # the hour's own step
                              ('scratch', key, 'refused')):              # its command by hand, into another --out
            run, _n = w.run([N2], resume=ns.resume, mode=mode, key=k)
            assert run.units[-1].status == want and read(p) == before, (mode, run.units[-1].status, run.units[-1].reason)


TESTS = [v for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'PASS  {t.__name__}', flush=True)
        except Exception as e:                 # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
