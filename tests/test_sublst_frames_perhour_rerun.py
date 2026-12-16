#!/usr/bin/env python3
"""STANDING TEST - the per-hour sub-LST frames step (`frames --tier sublst --stages nonmember-list,stack,nonmember`, chain
step 11) can run again in a retry of the hour without refusing the units the hour's own run finished (data-free).

11h 2026-12-12 (2026-12-16): the hour stopped at step 12; its deep search (step 4) had refused two cells, so `run retry`
re-runs step 4 and every step after it (core/runner.rerun_steps), step 11 included. Its stack and non-member units had all
finished, and on the rerun each would refuse at G-S01 (products of an earlier run, no --fresh --supersede), that refusal
written over its done record.

  1. perhour_done: a unit stands only under the per-hour key (not --fresh) when its last record is this
     step's own 'done' under that key, of the same kind (injected or ordinary), the night is not excluded now, every
     recorded input has its recorded fingerprint (data_decisions.csv aside: the exclusion reader reads it now), the admitted
     set is the same, the unit's products on disk are exactly its recorded outputs and each passes its content tests with
     its recorded context (a dry run's planner gets the same answer); no record, an unreadable record, a refused record,
     another key on the run or the record, --fresh, an injected record, an excluded night (or an exclusion reader that refuses), a changed input, another
     admitted set, a missing or an extra product, a record without outputs and a failed content test all run
  2. stack_on_disk lists exactly the stack unit's products (windows, _nframes, _pb, admission, Stokes I flux record) and
     not the non-member residuals or the log beside them
  3. perhour_stand records the unit skipped-valid without opening it: its done record is byte-identical afterwards, the
     space gate is not consulted and the run exits done; a failed read (on_disk raising) means the unit runs, and a dry
     run never stands a unit
  4. _stack_unit and the non-member _unit, run for real with their engines stubbed: a standing unit is never opened (no
     record, no assessment), the other is opened and decided by its own gates; the call sits after the upstream-refusal
     guard and before the unit is opened in both
"""
import inspect
import json
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
SCRATCH = os.environ.get('EXOPIPE3_TEST_SCRATCH') or None
LST, SB, NIGHT = '11h', '64MHz', '2026-12-12'
CELL = f'{LST}_{NIGHT}'
KEY = 'frames:sublst:epoch'


class _Stubs:
    """The per-hour key on the config (and data_decisions.csv at DD), the exclusion readers (not excluded unless told) and
    the content tests (passing unless told) stubbed - their own tests are theirs."""
    def __init__(self, key=KEY, dd=None, excluded=False, failing=(), raises=False):
        self.key, self.dd, self.excluded, self.failing, self.raises = key, dd, excluded, set(failing), raises
        self.tested = []

    def __enter__(self):
        from exopipe.phase3.core import exclusions, validate
        from exopipe.phase3.core.record import Refusal
        from exopipe.phase3.lib.masters import sublst_nonmember as NM
        from exopipe.phase3.lib.masters import tier_sublst as TS
        self.orig = (TS.cfg, exclusions.for_tier, NM._exclusion_gate, validate.run)
        real, me = TS.cfg(), self

        class _P:
            def __getattr__(self, k):
                return me.dd if k == 'DATA_DECISIONS' and me.dd else getattr(real.paths, k)

        class _C:
            paths = _P()

            def __getattr__(self, k):
                return me.key if k == 'allow_key' else getattr(real, k)
        c = _C()
        TS.cfg = lambda: c

        def is_excluded(lst, sb, night):
            if me.raises:
                raise Refusal('G-M01: the two exclusion readers disagree')
            return bool(me.excluded)
        exclusions.for_tier = lambda tier: types.SimpleNamespace(is_excluded=is_excluded)

        def gate(lst, sb, night):
            return None, (is_excluded(lst, sb, night) and 'N-1: excluded') or None
        NM._exclusion_gate = gate

        def run_tests(cls, path, **ctx):
            me.tested.append((cls, path, ctx))
            return [{'name': 'cards', 'passed': path not in me.failing}]
        validate.run = run_tests
        return self

    def __exit__(self, *a):
        from exopipe.phase3.core import exclusions, validate
        from exopipe.phase3.lib.masters import sublst_nonmember as NM
        from exopipe.phase3.lib.masters import tier_sublst as TS
        TS.cfg, exclusions.for_tier, NM._exclusion_gate, validate.run = self.orig


def _touch(p, text='x'):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as fh:
        fh.write(text)
    return p


def _stack_products(root, sb=SB, ks=(0, 1, 2)):
    from exopipe.phase3.lib.masters import tier_sublst as TS
    out = []
    for S in ('I', 'V'):
        for k in ks:
            P = TS.stack_products(root, LST, CELL, sb, S, k)
            out += [_touch(P['window']), _touch(P['nframes']), _touch(P['pb'])]
        P = TS.stack_products(root, LST, CELL, sb, S)
        out.append(_touch(P['admission']))
        if S == 'I':
            out.append(_touch(P['fluxdc']))
    return sorted(out)


def _record(root, name, status='done', key=KEY, outputs=(), inputs=None, admitted=None, injected=None):
    from exopipe.phase3.core import record
    p = os.path.join(root, '_records', 'frames', f'{name}.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    rec = dict(run_id='frames_test', status=status, reason='', step='frames', unit=name,
               inputs={q: record.fingerprint(q) for q in (inputs or ())},
               admitted=admitted if admitted is not None else [f'{NIGHT}/{SB}'],
               outputs=[{'class': 'sublst_window', 'path': q, 'ctx': {'master': 'm.fits'}} for q in outputs])
    if key:
        rec['allow_key'] = key
    if injected:
        rec['injected'] = injected
    with open(p, 'w') as fh:
        json.dump(rec, fh)
    return p


def test_perhour_done_rules():
    from exopipe.phase3.lib.masters import tier_sublst as TS
    root = tempfile.mkdtemp(dir=SCRATCH)
    try:
        name = TS.stack_unit_name(LST, NIGHT, SB)
        prods = _stack_products(root)
        cube, dd = _touch(os.path.join(root, 'in', 'cube.fits')), _touch(os.path.join(root, 'in', 'data_decisions.csv'))
        run = types.SimpleNamespace(out_root=root, step='frames', dry_run=False)
        opts = types.SimpleNamespace(fresh=False)
        adm = [f'{NIGHT}/{SB}']

        def done(on_disk=None, admitted=adm, excluded=lambda: False):
            return TS.perhour_done(run, opts, name, prods if on_disk is None else on_disk, admitted, excluded)

        with _Stubs(dd=dd) as stubs:
            assert done() is None, 'no record'
            rp = _record(root, name, outputs=prods, inputs=[cube, dd])
            why = done()
            assert why and 'frames_test' in why and f'{len(prods)} product(s)' in why, why
            assert sorted(p for _c, p, _x in stubs.tested) == prods, 'every output content-tested'
            assert all(c == 'sublst_window' and x == {'master': 'm.fits'} for c, _p, x in stubs.tested), 'recorded class+ctx'
            opts.fresh = True
            assert done() is None, '--fresh'
            opts.fresh = False
            run.dry_run = True
            assert done() == why, "a dry run's planner sees what the real run would stand"
            run.dry_run = False
            assert done(on_disk=prods[1:]) is None, 'a product missing on disk'
            assert done(on_disk=prods + [os.path.join(root, 'extra.fits')]) is None, 'an extra product on disk'
            assert done(admitted=[f'{NIGHT}/{SB}', f'2026-12-13/{SB}']) is None, 'another admitted set'
            assert done(excluded=lambda: True) is None, 'the night excluded since'
            _touch(dd, 'x,y\n')
            assert done() == why, 'data_decisions.csv changed: the exclusion reader decides, not its fingerprint'
            _touch(cube, 'changed')
            assert done() is None, 'an input changed'
            _record(root, name, outputs=prods, inputs=[cube, dd])
            assert done() == why
            for status in ('refused', 'error', 'running'):
                _record(root, name, status=status, outputs=prods, inputs=[cube, dd])
                assert done() is None, status
            _record(root, name, key=None, outputs=prods, inputs=[cube, dd])
            assert done() is None, 'a record of no per-hour run'
            _record(root, name, key='flow:sublst:epoch', outputs=prods, inputs=[cube, dd])
            assert done() is None, 'a record under another key'
            _record(root, name, injected='--inject manifest.csv', outputs=prods, inputs=[cube, dd])
            assert done() is None, "an injected run's record"
            _record(root, name, outputs=(), inputs=[cube, dd])
            assert done(on_disk=[]) is None, 'a record without outputs'
            with open(rp, 'w') as fh:
                fh.write('{"status": "done", ')
            assert done() is None, 'a record that cannot be read'
            _record(root, name, outputs=prods, inputs=[cube, dd])
            assert done() == why
        with _Stubs(dd=dd, failing=[prods[4]]):
            assert done() is None, 'a product fails its content test'
        with _Stubs(dd=dd, raises=True):
            from exopipe.phase3.lib.masters import sublst_nonmember as NM
            assert done(excluded=lambda: NM._exclusion_gate(LST, SB, NIGHT)[1]) is None, 'the exclusion readers disagree'
        for key in (None, 'flow:sublst:epoch'):
            with _Stubs(key=key, dd=dd):
                assert done() is None, f'run key {key}'
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_stack_on_disk():
    from exopipe.phase3.lib.masters import tier_sublst as TS
    root = tempfile.mkdtemp(dir=SCRATCH)
    try:
        prods = _stack_products(root)
        assert len(prods) == 2 * (3 * 3 + 1) + 1, len(prods)
        d = TS.stack_products(root, LST, CELL, SB, 'I')['dir']
        _touch(os.path.join(d, f'sublst_{CELL}_{SB}_I_w0_resid_loo.fits'))          # the non-member residual beside them
        _touch(TS.stack_products(root, LST, CELL, SB, 'I')['log'])
        _touch(os.path.join(root, LST, CELL, '69MHz', 'I', f'sublst_{CELL}_69MHz_I_w0.fits'))   # another subband
        assert TS.stack_on_disk(root, LST, CELL, SB, ('I', 'V')) == prods
        assert TS.stack_on_disk(root, LST, CELL, SB, ('V',)) == [p for p in prods if f'{os.sep}V{os.sep}' in p]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_stand_keeps_the_done_record():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.masters import tier_sublst as TS
    root = tempfile.mkdtemp(dir=SCRATCH)
    try:
        name = TS.stack_unit_name(LST, NIGHT, SB)
        prods = _stack_products(root)
        rp = _record(root, name, outputs=prods)
        before = open(rp, 'rb').read()
        run = record.Run('frames', ['test'], root, CFG)

        class _Full:                                                   # a space gate below its floor
            def before_unit(self):
                raise record.Refusal('below the space floor')
        run.space_gate = _Full()
        opts = TS.Opts()
        with _Stubs():
            def boom():
                raise OSError('Lustre read failed')
            assert TS.perhour_stand(run, opts, name, boom, [f'{NIGHT}/{SB}'], lambda: False) is False, 'a failed read'
            run.dry_run = True
            assert TS.perhour_stand(run, opts, name, lambda: prods, [f'{NIGHT}/{SB}'], lambda: False) is False, 'dry run'
            run.dry_run = False
            assert run.units == []
            assert TS.perhour_stand(run, opts, name, lambda: prods, [f'{NIGHT}/{SB}'], lambda: False,
                                    lst=LST, subband=SB, stage='stack') is True
        [u] = run.units
        assert u.status == 'skipped-valid' and 'frames_test' in u.reason, (u.status, u.reason)
        assert u.meta.get('subband') == SB and u.meta.get('stage') == 'stack', u.meta
        assert open(rp, 'rb').read() == before, 'the done record was written over'
        assert run.exit_code() == record.EXIT_DONE
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_stack_unit_never_opens_a_standing_unit():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.masters import tier_sublst as TS
    root = tempfile.mkdtemp(dir=SCRATCH)
    croot = os.path.join(root, 'cubes')
    names = ('script', 'pins_ok', 'solar_audit_path', 'master_path', 'frozen_weights', 'run_engine')
    orig = {n: getattr(TS, n) for n in names}
    try:
        _record(root, TS.stack_unit_name(LST, NIGHT, SB), outputs=_stack_products(root))   # 64 MHz done; 69 MHz no record
        engine = []
        TS.script = lambda n: os.path.join(root, 'no_such', f'{n}.py')
        TS.pins_ok = lambda: ([], [])
        TS.solar_audit_path = lambda: os.path.join(root, 'no_such', 'solar.csv')
        TS.master_path = lambda lst, sb: os.path.join(root, 'no_such', f'master_{sb}.fits')
        TS.frozen_weights = lambda lst, sb: os.path.join(root, 'no_such', f'weights_{sb}.csv')
        TS.run_engine = lambda *a, **k: engine.append(a) or ('refused', 'stub', None)
        run = record.Run('frames', ['test'], root, CFG)
        with _Stubs():
            for sb in (SB, '69MHz'):
                TS._stack_unit(run, TS.Opts(), root, LST, CELL, sb, ['I', 'V'], croot, [])
        st = {u.name: (u.status, u.reason[:8]) for u in run.units}
        assert st == {TS.stack_unit_name(LST, NIGHT, SB): ('skipped-valid', "done by "),
                      TS.stack_unit_name(LST, NIGHT, '69MHz'): ('refused', 'G-S04: R')}, st   # opened: its own gate
        assert engine == [], 'the stacker never ran (69 MHz has no inputs)'
        assert not os.path.exists(os.path.join(root, '_records', 'frames', f'{TS.stack_unit_name(LST, NIGHT, SB)}.json.tmp'))
    finally:
        for n, f in orig.items():
            setattr(TS, n, f)
        shutil.rmtree(root, ignore_errors=True)


def test_nonmember_unit_never_opens_a_standing_unit():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    from exopipe.phase3.lib.masters import tier_sublst as TS
    root = tempfile.mkdtemp(dir=SCRATCH)
    orig = (NM.master_member, NM.assess)
    try:
        res = sorted(_touch(os.path.join(root, LST, CELL, SB, S, f'sublst_{CELL}_{SB}_{S}_w{k}_resid_loo.fits'))
                     for S in ('I', 'V') for k in (0, 1, 2))
        _record(root, NM.unit_name(LST, NIGHT, SB), outputs=res)                     # 64 MHz done; 69 MHz no record
        assessed = []
        NM.master_member = lambda root, lst, sb, night: None
        NM.assess = lambda run, root, lst, cell, sb, stokes, how, ex: assessed.append(sb) or dict(
            inputs=[], notes=[], refuse='N-3: stub', items=[])
        run = record.Run('frames', ['test'], root, CFG)
        with _Stubs():
            for sb in (SB, '69MHz'):
                NM._unit(run, TS.Opts(), root, LST, CELL, sb, ('I', 'V'), [], 'record')
        st = {u.name: (u.status, u.reason[:8]) for u in run.units}
        assert st == {NM.unit_name(LST, NIGHT, SB): ('skipped-valid', 'done by '),
                      NM.unit_name(LST, NIGHT, '69MHz'): ('refused', 'N-3: stu')}, st
        assert assessed == ['69MHz'], assessed
        assert all(os.path.exists(p) for p in res), 'the residuals stay'
    finally:
        NM.master_member, NM.assess = orig
        shutil.rmtree(root, ignore_errors=True)


def test_call_sites():
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    from exopipe.phase3.lib.masters import tier_sublst as TS
    for fn, call in ((TS._stack_unit, 'if perhour_stand(run, opts, name, lambda: stack_on_disk('),
                     (NM._unit, 'if TS.perhour_stand(run, opts, name, lambda: _earlier(')):
        src = inspect.getsource(fn)
        i_up, i_st, i_open = src.index('run.upstream_refused(name'), src.index(call), src.index('with run.unit(name')
        assert i_up < i_st < i_open, (fn.__name__, i_up, i_st, i_open)
        assert src.count('perhour_stand(') == 1, fn.__name__


TESTS = [test_perhour_done_rules, test_stack_on_disk, test_stand_keeps_the_done_record,
         test_stack_unit_never_opens_a_standing_unit, test_nonmember_unit_never_opens_a_standing_unit, test_call_sites]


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
