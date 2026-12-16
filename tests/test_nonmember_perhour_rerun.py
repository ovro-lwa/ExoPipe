#!/usr/bin/env python3
"""STANDING TEST - the per-hour non-member refine (`flow --tier sublst --stages refine-nonmember`, chain step 12) can run
again after one of its units failed, and a GPU out of memory is an error, not the night's refusal (data-free).

11h 2026-12-12 (2026-12-16): the aligner ran out of GPU memory on all three windows of 64-82 MHz (another user's job held
the GPU), exited 0 as it does when a pair fails, and the units were REFUSED at G-C7 (no flow came back) - recorded as cell
refusals of the night; `run retry` of the hour then reruns the whole step, and every unit that had finished would be
refused at G-C5 (its own residuals) with that refusal written over its done record.

  1. resource_errors picks the aligner's out-of-memory ERROR lines (JAX/XLA RESOURCE_EXHAUSTED, CUDA, cuFFT) and no other
     ERROR line; aligner_errors maps each to its window by the '[i/n]' progress lines
  2. perhour_done: a unit stands only under the per-hour key, not --fresh, when its last record is this stage's own 'done'
     of a per-hour run AND the night's x2 residuals on disk are exactly that record's outputs; no record, a refused or
     errored record, another key, a missing or an extra residual, a record without outputs all run; another night's
     residuals do not matter
  3. stand records the unit skipped-valid without opening it: its done record is byte-identical afterwards, the space gate
     is not consulted and the run exits done
  4. run_stage applies perhour_done after the --resume branch and before the unit is opened (stand + continue, no
     run.unit); refine_unit raises RuntimeError (an error) on an out-of-memory line, after the exit-code check and before the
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
               outputs=[{'class': 'sublst_x2_residual', 'path': q} for q in outputs])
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


class _Cfg:
    def __init__(self, key):
        self.key = key

    def __enter__(self):
        from exopipe.phase3.lib.flow import steps_common as C
        self.orig = C.cfg
        C.cfg = lambda: types.SimpleNamespace(allow_key=self.key)
        return self

    def __exit__(self, *a):
        from exopipe.phase3.lib.flow import steps_common as C
        C.cfg = self.orig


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


def test_perhour_done_stands_only_on_its_own_done_record_and_the_residuals():
    from exopipe.phase3.lib.flow import sublst_nonmember_refine as NMR
    out = tempfile.mkdtemp(dir=SCRATCH)
    try:
        run = types.SimpleNamespace(out_root=out, fresh=False)
        with _Cfg(KEY):
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, 'no record'
            res = _residuals(out)
            for st in ('refused', 'error', 'no-input'):
                _record(out, st, outputs=res)
                assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, st
            _record(out, 'done', key=None, outputs=res)
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, 'a record of no per-hour key'
            _record(out, 'done', key='flow:sublst:batch', outputs=res)
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, 'a record of another key'
            _record(out, 'done', outputs=())
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, 'a done record without outputs'
            _record(out, 'done', outputs=res)
            why = NMR.perhour_done(run, LST, SB, NIGHT, NAME)
            assert why and 'flow_test' in why and '6 x2 residual(s)' in why, why
            _residuals(out, night='2026-12-13')                    # another night's residuals do not matter
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) == why
            _record(out, 'done', outputs=res[:-1])                 # a residual on disk the record does not name
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, 'an extra residual'
            _record(out, 'done', outputs=res)
            os.remove(res[0])                                      # a residual of the record missing
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, 'a missing residual'
            open(res[0], 'wb').close()
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) == why
            run.fresh = True
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, '--fresh'
            run.fresh = False
        with _Cfg(None):
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, 'not the per-hour key'
        with _Cfg('flow:sublst:batch'):
            assert NMR.perhour_done(run, LST, SB, NIGHT, NAME) is None, 'another key'
    finally:
        shutil.rmtree(out, ignore_errors=True)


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


def test_call_sites():
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'flow', 'sublst_nonmember_refine.py')).read()
    body = src[src.index('\ndef run_stage(args, run, its, base):'):src.index('\ndef plan_stage(')]
    i_res = body.index("print(f'flow sublst {name}: skipped (--resume)')")
    i_done = body.index('done = None if run.dry_run else perhour_done(run, lst, sb, night, name)')
    i_open = body.index('with run.unit(name, tier=\'sublst\', lst=lst, subband=sb) as u:')
    assert i_res < i_done < i_open, 'perhour_done after the --resume branch, before the unit is opened'
    blk = body[i_done:body.index('                continue\n', i_done)]
    assert 'stand(run, name, done, lst, sb)' in blk and 'run.unit(' not in blk, blk
    ru = src[src.index('\ndef refine_unit('):src.index('\ndef night_units(')]
    i_rc = ru.index('if res.rc not in tuple(fr.ALIGNER_OK_RC):')
    i_oom = ru.index('oom = resource_errors(errs)')
    i_lease = ru.index('lease = x2_lease(x2, lst, sb, u.name)')
    assert i_rc < i_oom < i_lease, 'the out-of-memory check after the exit-code check, before the write phase'
    oblk = ru[i_oom:ru.index('timing[\'aligner_and_lock\']', i_oom)]
    assert 'raise RuntimeError(' in oblk and 'Refusal' not in oblk, oblk
    plan = src[src.index('\ndef plan_stage('):]
    assert 'done = perhour_done(run, lst, sb, night, name)' in plan and 'STANDS' in plan


TESTS = [test_resource_errors_are_the_out_of_memory_lines_only,
         test_perhour_done_stands_only_on_its_own_done_record_and_the_residuals, test_stand_keeps_the_done_record,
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
