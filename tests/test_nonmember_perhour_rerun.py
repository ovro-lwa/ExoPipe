#!/usr/bin/env python3
"""STANDING TEST - the per-hour non-member refine (`flow --tier sublst --stages refine-nonmember`, chain step 12) can run
again after one of its units failed, and a GPU out of memory is an error, not the night's refusal (data-free).

11h 2026-12-12 (2026-12-16): the aligner ran out of GPU memory on all three windows of 64-82 MHz (another user's job held
the GPU), exited 0 as it does when a pair fails, and the units were REFUSED at G-C7 (no flow came back) - recorded as cell
refusals of the night; `run retry` of the hour then reruns the whole step, and every unit that had finished would be
refused at G-C5 (its own residuals) with that refusal written over its done record.

  1. resource_errors picks the aligner's out-of-memory ERROR lines (JAX/XLA RESOURCE_EXHAUSTED, CUDA, cuFFT) and no other
     ERROR line; aligner_errors maps each to its window by the '[i/n]' progress lines; oom_windows keeps only the lines of
     windows whose flow did not come back (an unplaced line counts when a flow is missing)
  2. perhour_done: a unit stands only under the per-hour key, not --fresh, when its last record is this stage's own 'done'
     of a per-hour run of the same kind (injected or ordinary), the night is not excluded now, the night's x2 residuals on
     disk are exactly that record's outputs and pass their content tests with the recorded context, the refine log does not
     mark the night incomplete, and no window stack of the night is newer than that log or a residual; no record, an unreadable record, a refused or errored record, another key, an injected
     record, an excluded night (or exclusion readers that disagree), a missing or an extra residual, a failed content test,
     a record without outputs, the night's NONMEMBER-INCOMPLETE marker, no refine log and a newer window stack of either
     Stokes all run; another night's residuals, marker and stacks, another subband's stacks, a window's _pb and _nframes maps
     and a stack of the same time as the log do not matter
  3. stand records the unit skipped-valid without opening it: its done record is byte-identical afterwards, the space gate
     is not consulted and the run exits done
  4. run_stage, run for real with the night's plan and refine_unit stubbed: a standing unit never reaches refine_unit and
     is recorded skipped-valid, the other unit is opened and refined; the call sits after the --resume branch and before
     the unit is opened; refine_unit raises RuntimeError (an error) on oom_windows, after the exit-code check and before the
     write phase (the lease), never Refusal; plan_stage reports a standing unit

Run standalone:  python tests/test_nonmember_perhour_rerun.py
"""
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
NAME = f'refine-nonmember_{LST}_{SB}_{NIGHT}'
KEY = 'flow:sublst:epoch'

# the 64 MHz unit's aligner log of 2026-12-16 06:00Z, shortened (three pairs, each out of GPU memory)
OOM_LOG = """[1/3] ep_2026-12-12_w0_up2.fits -> ref_2026-12-12_w0_up2.fits
2026-12-16 06:00:41.192670: W external/xla/xla/tsl/framework/bfc_allocator.cc:501] Allocator (GPU_0_bfc) ran out of memory trying to allocate 3.49GiB (rounded to 3743293184)requested by op
E1216 06:00:41.193569  483050 pjrt_stream_executor_client.cc:2916] Execution of replica 0 failed: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 3743293040 bytes. [tf-allocator-allocation-error='']
  ERROR: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 3743293040 bytes.
[2/3] ep_2026-12-12_w1_up2.fits -> ref_2026-12-12_w1_up2.fits
  ERROR: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 3743293040 bytes.
[3/3] ep_2026-12-12_w2_up2.fits -> ref_2026-12-12_w2_up2.fits
  ERROR: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 785877272 bytes.
  STATUS: 3 FAILED
"""


def _record(out, status, key=KEY, outputs=(), name=NAME):
    p = os.path.join(out, '_records', 'flow', f'{name}.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    rec = dict(run_id='flow_test', status=status, reason='', step='flow', unit=name,
               outputs=[{'class': 'sublst_x2_residual', 'path': q, 'ctx': {'named': True}} for q in outputs])
    if key:
        rec['allow_key'] = key
    with open(p, 'w') as fh:
        json.dump(rec, fh)
    return p


def _residuals(out, night=NIGHT, ks=(0, 1, 2)):
    from exopipe.phase3.lib.flow import tests as T
    x2 = os.path.join(out, f'{LST}_x2')
    paths = []
    for S in ('I', 'V'):
        for k in ks:
            q = T.residual_path(x2, LST, night, SB, S, k)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            open(q, 'wb').close()
            paths.append(q)
    return paths


def _log(out, lines=(), t=None):
    p = os.path.join(out, f'{LST}_x2', 'logs', f'{LST}_{SB}.log')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as fh:
        fh.write(''.join(ln + '\n' for ln in lines) + f'SUBLST-REFINE {LST} {SB} aligned=3 refused=0\n')
    if t is not None:
        os.utime(p, (t, t))
    return p


def _stack(base, S='I', k=0, night=NIGHT, sb=SB, t=1000, kind=''):
    from exopipe.phase3.lib.masters import tier_sublst as TS
    P = TS.stack_products(base, LST, f'{LST}_{night}', sb, S, k)
    p = P[kind or 'window']
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'wb').close()
    os.utime(p, (t, t))
    return p


class _Stubs:
    """The per-hour key on the config; the exclusion gate (not excluded unless told) and the content tests (passing unless
    told) stubbed - their own tests are theirs."""
    def __init__(self, key=KEY, excluded=None, failing=(), raises=False):
        self.key, self.excluded, self.failing, self.raises = key, excluded, set(failing), raises
        self.tested = []

    def __enter__(self):
        from exopipe.phase3.core import validate
        from exopipe.phase3.core.record import Refusal
        from exopipe.phase3.lib.flow import steps_common as C
        from exopipe.phase3.lib.masters import sublst_nonmember as NM
        self.orig = (C.cfg, NM._exclusion_gate, validate.run)
        C.cfg = lambda: types.SimpleNamespace(allow_key=self.key)

        def gate(lst, sb, night):
            if self.raises:
                raise Refusal('G-M01: the two exclusion readers disagree')
            return None, self.excluded
        NM._exclusion_gate = gate

        def run_tests(cls, path, **ctx):
            self.tested.append((cls, path, ctx))
            return [{'name': 'cards', 'passed': path not in self.failing}]
        validate.run = run_tests
        return self

    def __exit__(self, *a):
        from exopipe.phase3.core import validate
        from exopipe.phase3.lib.flow import steps_common as C
        from exopipe.phase3.lib.masters import sublst_nonmember as NM
        C.cfg, NM._exclusion_gate, validate.run = self.orig


def test_resource_errors_are_the_out_of_memory_lines_only():
    from exopipe.phase3.lib.flow import sublst_nonmember_refine as NMR
    errs = NMR.aligner_errors(OOM_LOG, [0, 1, 2])
    assert [k for k, _ in errs] == [0, 1, 2], errs
    oom = NMR.resource_errors(errs)
    assert [k for k, _ in oom] == [0, 1, 2] and all('RESOURCE_EXHAUSTED' in ln for _, ln in oom), oom
    for ln in ('ERROR: CUDA_ERROR_OUT_OF_MEMORY: out of memory', 'ERROR: cuFFT error CUFFT_ALLOC_FAILED',
               'ERROR: CUDA out of memory. Tried to allocate 2.00 GiB'):
        assert NMR.resource_errors([(4, ln)]) == [(4, ln)], ln
    for ln in ('ERROR: flow did not converge', 'ERROR: reference image all NaN', 'ERROR: shape mismatch (512, 512)'):
        assert NMR.resource_errors([(1, ln)]) == [], ln
    work = tempfile.mkdtemp(dir=SCRATCH)
    try:
        assert NMR.oom_windows(errs, [0, 1, 2], work, NIGHT) == oom, 'no flow came back: every line counts'
        open(NMR.flow_file(work, NIGHT, 0), 'wb').close()          # window 0 saved its flow after all
        assert [k for k, _ in NMR.oom_windows(errs, [0, 1, 2], work, NIGHT)] == [1, 2]
        for k in (1, 2):
            open(NMR.flow_file(work, NIGHT, k), 'wb').close()
        assert NMR.oom_windows(errs, [0, 1, 2], work, NIGHT) == [], 'every flow came back: no failure'
        stray = [(None, 'ERROR: CUDA_ERROR_OUT_OF_MEMORY (pinned host buffer, retried)')]
        assert NMR.oom_windows(stray, [0, 1, 2], work, NIGHT) == [], 'an unplaced line with every flow back'
        os.remove(NMR.flow_file(work, NIGHT, 2))
        assert NMR.oom_windows(stray, [0, 1, 2], work, NIGHT) == stray, 'an unplaced line with a flow missing'
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_perhour_done_stands_only_on_its_own_done_record_and_the_residuals():
    from exopipe.phase3.lib.flow import sublst_nonmember_refine as NMR
    out = tempfile.mkdtemp(dir=SCRATCH)
    try:
        run = types.SimpleNamespace(out_root=out, fresh=False)
        _log(out)
        with _Stubs() as stubs:
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'no record'
            res = _residuals(out)
            for st in ('refused', 'error', 'no-input'):
                _record(out, st, outputs=res)
                assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, st
            _record(out, 'done', key=None, outputs=res)
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'a record of no per-hour key'
            _record(out, 'done', key='flow:sublst:batch', outputs=res)
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'a record of another key'
            _record(out, 'done', outputs=())
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'a done record without outputs'
            _record(out, 'done', outputs=res)
            why = NMR.perhour_done(run, out, LST, SB, NIGHT, NAME)
            assert why and 'flow_test' in why and '6 x2 residual(s)' in why, why
            _residuals(out, night='2026-12-13')                    # another night's residuals do not matter
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) == why
            _record(out, 'done', outputs=res[:-1])                 # a residual on disk the record does not name
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'an extra residual'
            _record(out, 'done', outputs=res)
            os.remove(res[0])                                      # a residual of the record missing
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'a missing residual'
            open(res[0], 'wb').close()
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) == why
            run.fresh = True
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, '--fresh'
            run.fresh = False
            assert sorted(p for _c, p, _x in stubs.tested[-6:]) == sorted(res), 'every output content-tested'
            assert all(c == 'sublst_x2_residual' and x == {'named': True} for c, _p, x in stubs.tested), 'the recorded ' \
                'class and context'
            log = os.path.join(out, f'{LST}_x2', 'logs', f'{LST}_{SB}.log')
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, 'w') as fh:
                fh.write(f'ALIGNED {LST} {SB} w0 2026-12-13 median_flow=0.1 px\n{NMR.INCOMPLETE} {SB} 2026-12-13: moved\n')
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) == why, 'another night\'s marker'
            with open(log, 'a') as fh:
                fh.write(f'{NMR.INCOMPLETE} {SB} {NIGHT}: earlier residuals moved aside\n')
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'the night marked incomplete'
            os.remove(log)
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'no refine log: S-G8 refuses the subband'
            _log(out)
            rp = _record(out, 'done', outputs=res)
            rec = json.load(open(rp))
            rec['injected'] = '--inject manifest.csv'
            json.dump(rec, open(rp, 'w'))
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'an injected run\'s record'
            open(rp, 'w').write('{"status": "done", ')
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'a record that cannot be read'
            _record(out, 'done', outputs=res)
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) == why
        with _Stubs(failing=[res[3]]):
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'a residual fails its content test'
        with _Stubs(excluded='N-1: excluded'):
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'the night excluded since'
        with _Stubs(raises=True):
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'the exclusion readers disagree'
        with _Stubs(key=None):
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'not the per-hour key'
        with _Stubs(key='flow:sublst:batch'):
            assert NMR.perhour_done(run, out, LST, SB, NIGHT, NAME) is None, 'another key'
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_a_unit_older_than_its_window_stacks_does_not_stand():
    """02h 2026-12-07, 2026-12-25: the stacks of 14 subbands were made again after the night was aligned; the units stood and
    the wideband stage's S-G8 refused every one of them."""
    from exopipe.phase3.lib.flow import sublst_nonmember_refine as NMR
    from exopipe.phase3.lib.frames import tier_sublst as TF
    out, base = tempfile.mkdtemp(dir=SCRATCH), tempfile.mkdtemp(dir=SCRATCH)
    try:
        run = types.SimpleNamespace(out_root=out, fresh=False)
        res = _residuals(out)
        _record(out, 'done', outputs=res)

        def at(log, resid):
            for q in res:
                os.utime(q, (resid, resid))
            _log(out, t=log)

        def stands():
            return NMR.perhour_done(run, base, LST, SB, NIGHT, NAME) is not None

        def sg8():
            ctx = types.SimpleNamespace(x2_dir=lambda lst, b=None: os.path.join(out, f'{lst}_x2'),
                                        lst_dir=lambda lst, b=None: os.path.join(base, lst))
            return TF.refine_complete(ctx, LST, SB)[0]
        with _Stubs():
            at(2000, 1990)
            for S in ('I', 'V'):
                for k in range(3):
                    _stack(base, S, k)
            assert stands() and sg8(), 'stacks older than the log and the residuals'
            for S, k in (('I', 2), ('V', 0)):
                _stack(base, S, k, t=2500)
                assert not stands() and not sg8(), f'Stokes {S} w{k} newer than the log: S-G8 refuses, so the unit must run'
                at(2000, 2600)
                assert not stands() and not sg8(), 'the log alone is older: S-G8 reads the log'
                at(2000, 1990)
                _stack(base, S, k)
            assert stands()
            _stack(base, 'I', 0, t=2000)
            at(2000, 2000)
            assert stands() and sg8(), 'the same time is not newer'
            _stack(base, 'I', 0, t=1995)                # another night's merge renewed the log; the residuals are the old ones
            at(3000, 1990)
            assert not stands(), 'a stack newer than the residuals under a renewed log'
            at(3000, 1996)
            os.utime(res[-1], (1990, 1990))
            assert not stands(), 'one residual older than the stack'
            at(3000, 1996)
            assert stands()
            for kw in (dict(night='2026-12-13'), dict(sb='69MHz'), dict(kind='pb'), dict(kind='nframes')):
                q = _stack(base, 'I', 1, t=9000, **kw)
                assert stands(), kw
                os.remove(q)
            _stack(out, 'I', 1, t=9000)                 # the stacks are the input base's, not the run's own root's
            assert stands()
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(base, ignore_errors=True)


def test_stand_keeps_the_done_record():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.flow import sublst_nonmember_refine as NMR
    out = tempfile.mkdtemp(dir=SCRATCH)
    try:
        rp = _record(out, 'done', outputs=_residuals(out))
        before = open(rp, 'rb').read()
        run = record.Run('flow', ['test'], out, CFG)                 # a real run (Run.unit skips the space gate on a dry run)

        class _Full:                                                   # a space gate below its floor
            def before_unit(self):
                raise record.Refusal('below the space floor')
        run.space_gate = _Full()
        u = NMR.stand(run, NAME, 'done by the hour', LST, SB)
        assert u.status == 'skipped-valid' and u.reason == 'done by the hour', (u.status, u.reason)
        assert u.meta.get('subband') == SB and u.meta.get('stage') == NMR.STAGE, u.meta
        assert run.units == [u], run.units
        assert open(rp, 'rb').read() == before, 'the done record was written over'
        assert run.exit_code() == record.EXIT_DONE
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_run_stage_never_refines_a_standing_unit():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.flow import sublst_nonmember_refine as NMR
    out = tempfile.mkdtemp(dir=SCRATCH)
    orig = (NMR.night_units, NMR.refine_unit)
    try:
        _record(out, 'done', outputs=_residuals(out))               # 64 MHz done by the hour; 69 MHz has no record
        _log(out)
        refined = []
        NMR.night_units = lambda run, args, lst, night, sbs, base: (list(sbs), [], 'test plan')
        NMR.refine_unit = lambda u, args, run, lst, sb, night, base, files=(), stokes=(): refined.append(sb)
        run = record.Run('flow', ['test'], out, CFG)
        with _Stubs():
            NMR.run_stage(types.SimpleNamespace(), run, [(LST, SB, [NIGHT]), (LST, '69MHz', [NIGHT])], out)
        assert refined == ['69MHz'], refined
        st = {u.name: u.status for u in run.units}
        assert st == {NAME: 'skipped-valid', f'refine-nonmember_{LST}_69MHz_{NIGHT}': 'no-input'}, st   # opened: the stub
        #                                                                         writes nothing, so its unit ends no-input
    finally:
        NMR.night_units, NMR.refine_unit = orig
        shutil.rmtree(out, ignore_errors=True)


def test_call_sites():
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'flow', 'sublst_nonmember_refine.py')).read()
    body = src[src.index('\ndef run_stage(args, run, its, base):'):src.index('\ndef plan_stage(')]
    i_res = body.index("print(f'flow sublst {name}: skipped (--resume)')")
    i_done = body.index('done = None if run.dry_run else perhour_done(run, base, lst, sb, night, name, stokes)')
    i_open = body.index('with run.unit(name, tier=\'sublst\', lst=lst, subband=sb) as u:')
    assert i_res < i_done < i_open, 'perhour_done after the --resume branch, before the unit is opened'
    blk = body[i_done:body.index('                continue\n', i_done)]
    assert 'stand(run, name, done, lst, sb)' in blk and 'run.unit(' not in blk, blk
    ru = src[src.index('\ndef refine_unit('):src.index('\ndef night_units(')]
    i_rc = ru.index('if res.rc not in tuple(fr.ALIGNER_OK_RC):')
    i_oom = ru.index('oom = oom_windows(errs, ks, work, night)')
    i_lease = ru.index('lease = x2_lease(x2, lst, sb, u.name)')
    assert i_rc < i_oom < i_lease, 'the out-of-memory check after the exit-code check, before the write phase'
    oblk = ru[i_oom:ru.index('timing[\'aligner_and_lock\']', i_oom)]
    assert 'raise RuntimeError(' in oblk and 'Refusal' not in oblk, oblk
    plan = src[src.index('\ndef plan_stage('):]
    assert 'done = perhour_done(run, base, lst, sb, night, name, stokes)' in plan and 'STANDS' in plan


TESTS = [test_resource_errors_are_the_out_of_memory_lines_only,
         test_perhour_done_stands_only_on_its_own_done_record_and_the_residuals,
         test_a_unit_older_than_its_window_stacks_does_not_stand, test_stand_keeps_the_done_record,
         test_run_stage_never_refines_a_standing_unit, test_call_sites]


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
