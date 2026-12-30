#!/usr/bin/env python3
"""STANDING TEST - the per-hour sub-LST frames step (`frames --tier sublst --stages nonmember-list,stack,nonmember`, chain
step 11) can run again in a retry of the hour without refusing the units the hour's own run finished (data-free).

11h 2026-12-12 (2026-12-16): the hour stopped at step 12; its deep search (step 4) had refused two cells, so `run retry`
re-runs step 4 and every step after it (core/runner.rerun_steps), step 11 included. Its stack and non-member units had all
finished, and on the rerun each would refuse at G-S01 (products of an earlier run, no --fresh --supersede), that refusal
written over its done record.

  1. perhour_done: a unit stands only under the per-hour key (not --fresh) when its last record is this
     step's own 'done' under that key, of the same kind (injected or ordinary), with no newer record of it under the
     other step that records these units (a batch `masters` run), its own gates pass now (``now``), the inputs it would
     record now are exactly its recorded inputs and each has its recorded fingerprint (data_decisions.csv aside: ``now``
     reads its rows), the admitted set is the same, the unit's products on disk are exactly its recorded outputs and each
     passes its content tests with its recorded context (a dry run's planner gets the same answer); no record, an
     unreadable record, a refused record, another key on the run or the record, --fresh, an injected record, a newer batch
     record, a gate that refuses now (or raises Refusal: the exclusion readers disagree), an input more or fewer (a Master
     installed since), a changed input, another admitted set, a missing or an extra product, a record without outputs and
     a failed content test all run
  2. stack_on_disk lists exactly the stack unit's products (windows, _nframes, _pb, admission, Stokes I flux record) and
     not the non-member residuals or the log beside them
  3. perhour_stand records the unit skipped-valid without opening it: its done record is byte-identical afterwards, the
     space gate is not consulted and the run exits done; a failed read (on_disk raising) means the unit runs, and a dry
     run never stands a unit
  4. _stack_unit and the non-member _unit, run for real with their engines stubbed: a standing unit is never opened (no
     record), the other is opened and decided by its own gates; the call sits after the upstream-refusal guard and before
     the unit is opened in both, and both dry-run planners ask perhour_done with the same gates as the real run
  5. stack_gates_now and sublst_nonmember.stand_gates: a gate that refuses now (a missing input, the night excluded, a
     weighted constituent of a window Master excluded since: N-8, the night now a Master member) or a Master installed
     since (an input more) keeps a done unit from standing - it is opened and refused by its own gate, as before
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


def _record(root, name, status='done', key=KEY, outputs=(), inputs=None, admitted=None, injected=None, step='frames',
            finished='2026-12-16T05:00:00Z'):
    from exopipe.phase3.core import record
    p = os.path.join(root, '_records', step, f'{name}.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    rec = dict(run_id=f'{step}_test', status=status, reason='', step=step, unit=name, finished=finished,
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
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.masters import tier_sublst as TS
    root = tempfile.mkdtemp(dir=SCRATCH)
    try:
        name = TS.stack_unit_name(LST, NIGHT, SB)
        prods = _stack_products(root)
        cube, dd = _touch(os.path.join(root, 'in', 'cube.fits')), _touch(os.path.join(root, 'in', 'data_decisions.csv'))
        run = types.SimpleNamespace(out_root=root, step='frames', dry_run=False)
        opts = types.SimpleNamespace(fresh=False)
        adm = [f'{NIGHT}/{SB}']

        def done(on_disk=None, admitted=adm, now=lambda: (None, [cube, dd])):
            return TS.perhour_done(run, opts, name, prods if on_disk is None else on_disk, admitted, now)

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
            assert done(now=lambda: ('N-1: excluded', [])) is None, 'the night excluded since'
            assert done(now=lambda: ('N-8: a weighted constituent of the w1 Master is excluded', [cube, dd])) is None, 'N-8'

            def refusal():
                raise Refusal('G-M01: the two exclusion readers disagree')
            assert done(now=refusal) is None, 'a gate raising Refusal'
            master = _touch(os.path.join(root, 'in', 'master_w1.fits'))
            assert done(now=lambda: (None, [cube, dd, master])) is None, 'a Master installed since: an input more'
            assert done(now=lambda: (None, [cube])) is None, 'an input fewer'
            _touch(dd, 'x,y\n')
            now = done()                                  # data_decisions.csv changed: the gates read it now, not its fingerprint
            assert now == why.replace('unchanged', f'unchanged, except {dd} (its rows for this unit are read again by the gates, '
                                      'which pass), edited since and not compared'), now
            _record(root, name, step='masters', finished='2026-12-16T04:00:00Z', outputs=prods)
            assert done() == now, 'an older batch record'
            _record(root, name, step='masters', finished='2026-12-16T06:00:00Z', outputs=prods)
            assert done() is None, 'a newer batch record (a restack): the hour\'s record is not the unit\'s record'
            os.unlink(os.path.join(root, '_records', 'masters', f'{name}.json'))
            _touch(cube, 'changed')
            assert done() is None, 'an input changed'
            _touch(cube)
            code = _touch(os.path.join(root, 'clv15', 'phase3_sublst_stack.py'), 'v1')     # the stack unit's own script
            other = _touch(os.path.join(root, 'clv15', 'phase3_sublst_stack.py.csv'), 'v1')
            _record(root, name, outputs=prods, inputs=[cube, dd, code, other])
            assert done(now=lambda: (None, [cube, dd, code, other])) == why
            _touch(code, 'edited between the hour and its retry')
            said = done(now=lambda: (None, [cube, dd, code, other]))               # code identity is not compared, and it is said
            assert 'its inputs are unchanged - a rerun' in why and said == why.replace(
                'its inputs are unchanged', f'its inputs are unchanged, except {code} (the stacking script, which is code and '
                'not data), edited since and not compared'), (why, said)
            _touch(dd, 'a row added since')
            both = done(now=lambda: (None, [cube, dd, code, other]))
            assert f'except {code} (' in both and f' and {dd} (its rows for this unit are read again by the gates' in both, both
            assert done(now=lambda: (None, [cube, dd, other])) is None, 'the input set still is'
            _touch(cube, 'changed')
            assert done(now=lambda: (None, [cube, dd, code, other])) is None, 'an input changed beside the edited script'
            _touch(cube)
            _touch(other, 'changed')
            assert done(now=lambda: (None, [cube, dd, code, other])) is None, 'only the script itself is code'
            _touch(cube, 'changed')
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
            assert done(now=lambda: (NM._exclusion_gate(LST, SB, NIGHT)[1], [cube, dd])) is None, 'the readers disagree'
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
            assert TS.perhour_stand(run, opts, name, boom, [f'{NIGHT}/{SB}'], lambda: (None, [])) is False, 'a failed read'
            run.dry_run = True
            assert TS.perhour_stand(run, opts, name, lambda: prods, [f'{NIGHT}/{SB}'], lambda: (None, [])) is False, 'dry run'
            run.dry_run = False
            assert run.units == []
            assert TS.perhour_stand(run, opts, name, lambda: prods, [f'{NIGHT}/{SB}'], lambda: (None, []),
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
        engine = []
        TS.script = lambda n: os.path.join(root, 'no_such', f'{n}.py')
        TS.pins_ok = lambda: ([], [])
        TS.solar_audit_path = lambda: os.path.join(root, 'no_such', 'solar.csv')
        TS.master_path = lambda lst, sb: os.path.join(root, 'in', f'master_{sb}.fits')
        TS.frozen_weights = lambda lst, sb: os.path.join(root, 'in', f'weights_{sb}.csv')
        cubes, master, weights = TS.stack_inputs(LST, CELL, SB, croot)
        ins = [_touch(p) for p in cubes + [master, weights]]                              # 64 MHz's inputs only
        _record(root, TS.stack_unit_name(LST, NIGHT, SB), outputs=_stack_products(root), inputs=ins)   # 69 MHz: no record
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
        dd = _touch(os.path.join(root, 'in', 'data_decisions.csv'))
        m1 = _touch(os.path.join(root, 'in', 'master_w1.fits'))
        res = {}
        for sb in (SB, '73MHz', '78MHz'):                                  # done by the hour's own run; 69 MHz: no record
            res[sb] = sorted(_touch(os.path.join(root, LST, CELL, sb, S, f'sublst_{CELL}_{sb}_{S}_w{k}_resid_loo.fits'))
                             for S in ('I', 'V') for k in (0, 1, 2))
            _record(root, NM.unit_name(LST, NIGHT, sb), outputs=res[sb], inputs=[m1, dd], admitted=[f'{NIGHT}/{sb}'])
        m2 = _touch(os.path.join(root, 'in', 'master_w2.fits'))
        assessed = []
        now = {SB: (None, [m1]),                                           # stands
               '69MHz': ('N-3: stub', [m1]),                               # no record: opened, its own gate
               '73MHz': ('N-8: a weighted constituent of the w1 Master is excluded now', [m1]),   # excluded since
               '78MHz': (None, [m1, m2])}                                  # a window Master installed since
        NM.master_member = lambda root, lst, sb, night: None
        NM.assess = lambda run, root, lst, cell, sb, stokes, how, ex, bare=False: assessed.append(sb) or dict(
            inputs=now[sb][1], notes=[], refuse=now[sb][0], items=[{'refuse': None, 'resid': 'x', 'gate': None}])
        run = record.Run('frames', ['test'], root, CFG)
        with _Stubs(dd=dd):
            for sb in (SB, '69MHz', '73MHz', '78MHz'):
                NM._unit(run, TS.Opts(), root, LST, CELL, sb, ('I', 'V'), [], 'record')
        st = {u.name: (u.status, u.reason[:6]) for u in run.units}
        assert st == {NM.unit_name(LST, NIGHT, SB): ('skipped-valid', 'done b'),
                      NM.unit_name(LST, NIGHT, '69MHz'): ('refused', 'N-3: s'),
                      NM.unit_name(LST, NIGHT, '73MHz'): ('refused', 'N-8: a'),
                      NM.unit_name(LST, NIGHT, '78MHz'): ('refused', 'G-S01:')}, st       # its own gates, as before
        assert assessed == [SB, '69MHz', '73MHz', '73MHz', '78MHz', '78MHz'], assessed    # the standing one: gates only
        assert all(os.path.exists(p) for p in res[SB]), 'the standing unit\'s residuals stay'
    finally:
        NM.master_member, NM.assess = orig
        shutil.rmtree(root, ignore_errors=True)


def test_gates_now():
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    from exopipe.phase3.lib.masters import tier_sublst as TS
    root = tempfile.mkdtemp(dir=SCRATCH)
    orig = (NM.master_member, NM.assess)
    try:
        cubes = [os.path.join(root, f'cube_{S}.fits') for S in ('I', 'V')]
        master, weights = os.path.join(root, 'master.fits'), os.path.join(root, 'weights.csv')
        script = os.path.join(root, 'no_such_script.py')
        ins = cubes + [master, weights, script]
        with _Stubs():
            why, _ = TS.stack_gates_now(LST, SB, NIGHT, cubes, master, weights, ins)
            assert why.startswith('G-S04: missing input') and '4 missing' in why, why
            for p in cubes + [master, weights]:
                _touch(p)
            assert TS.stack_gates_now(LST, SB, NIGHT, cubes, master, weights, ins) == (None, cubes + [master, weights])
        with _Stubs(excluded=True):
            why, _ = TS.stack_gates_now(LST, SB, NIGHT, cubes, master, weights, ins)
            assert why.startswith('G-S04') and 'excluded' in why, why
        dd = _touch(os.path.join(root, 'data_decisions.csv'))
        plan = _touch(os.path.join(root, 'plan.txt'))
        a = {'refuse': None, 'items': [{'refuse': None}], 'inputs': [master, os.path.join(root, 'gone.fits')]}
        NM.assess = lambda *args: a
        NM.master_member = lambda root, lst, sb, night: None
        with _Stubs(dd=dd):
            assert NM.stand_gates(None, root, LST, CELL, SB, ('I', 'V'), 'record', [plan]) == (None, sorted([master, plan, dd]))
            NM.master_member = lambda root, lst, sb, night: [('I', 1, 0.5)]
            why, _ = NM.stand_gates(None, root, LST, CELL, SB, ('I', 'V'), 'record', [plan])
            assert why, 'the night a Master member now'
            NM.master_member = lambda root, lst, sb, night: None
            a['refuse'] = 'N-8: a weighted constituent is excluded'
            assert NM.stand_gates(None, root, LST, CELL, SB, ('I', 'V'), 'record', [plan])[0] == a['refuse']
            a['refuse'], a['items'] = None, [{'refuse': 'N-7: no Master'}]
            assert NM.stand_gates(None, root, LST, CELL, SB, ('I', 'V'), 'record', [plan])[0].startswith('N-7')
        with _Stubs(dd=dd, excluded=True):
            assert NM.stand_gates(None, root, LST, CELL, SB, ('I', 'V'), 'record', [plan])[0] == 'N-1: excluded'
    finally:
        NM.master_member, NM.assess = orig
        shutil.rmtree(root, ignore_errors=True)


def test_call_sites():
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    from exopipe.phase3.lib.masters import tier_sublst as TS
    for fn, call, gates in ((TS._stack_unit, 'if perhour_stand(run, opts, name, lambda: stack_on_disk(', 'stack_gates_now('),
                            (NM._unit, 'if TS.perhour_stand(run, opts, name, lambda: _earlier(', 'stand_gates(')):
        src = inspect.getsource(fn)
        i_up, i_st, i_open = src.index('run.upstream_refused(name'), src.index(call), src.index('with run.unit(name')
        assert i_up < i_st < i_open, (fn.__name__, i_up, i_st, i_open)
        assert src.count('perhour_stand(') == 1, fn.__name__
        assert src.index(gates) < i_open, (fn.__name__, 'the stand asks the unit\'s own gates')
    for fn, gates in ((TS.stage_stack, 'lambda: stack_gates_now('), (NM.stage_nonmember, 'lambda: stand_gates(')):
        src = inspect.getsource(fn)                                  # the dry-run planners ask the same gates
        i = src.index('perhour_done(')
        assert gates in src[i:i + 400] and src.count('perhour_done(') == 1, fn.__name__


TESTS = [test_perhour_done_rules, test_stack_on_disk, test_stand_keeps_the_done_record,
         test_stack_unit_never_opens_a_standing_unit, test_nonmember_unit_never_opens_a_standing_unit, test_gates_now,
         test_call_sites]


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
