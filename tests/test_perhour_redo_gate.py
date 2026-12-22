#!/usr/bin/env python3
"""STANDING TEST - gate PERHOUR-REDO: a narrowed per-hour deep search redoes only the hour's own search refusals (data-free).

`search --tier deep --epochs <item>` with --cells / --scopes / --exclude-cells / --stokes keeps the per-hour key
(cli.PERHOUR_NARROWING_ARGS), so one refused cell of an hour can be redone. A standalone run does not see the chain's
upstream refusals (record.UPSTREAM_ENV), so lib/search/deep_step.preflight admits such a run's unit only when its last
record under the run's --out is the per-hour search's own refusal or error (redo_refusal; review of PR #247):

  1. redo_refusal: no record, done, no-input, another run's record (no per-hour key) and an upstream refusal are refused;
     the per-hour search's own refusal or error is admitted
  2. perhour_redo: True only with the per-hour key AND a unit selection
  3. preflight refuses with gate PERHOUR-REDO before any input is read, and passes an admitted unit on to its next gate;
     run() sets ctx['redo_only'] from perhour_redo for a run into the production roots (a scratch --out is not gated)
  4. perhour_done (a rerun of the chain's own step, `run retry` after an error stopped it): a unit stands only when its last
     record is the per-hour search's own 'done' AND the current published attempt holds image rows of its night; a refused,
     errored, unrecorded or other-key unit, a night missing from the attempt (or only in the other Stokes), no published
     attempt and a bulk unit all run
  5. stand records the unit skipped-valid without opening it: its done record is byte-identical afterwards, the space gate
     is not consulted, ctx['published'] gets its Stokes and the run exits done; run() applies perhour_done to a run into the
     production roots under the per-hour key (the chain's own step and a narrowed redo alike, not --fresh), after the
     upstream check and before the unit is opened, and the cell's hygiene runs on the standing path too

Run standalone:  python tests/test_perhour_redo_gate.py
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
SCRATCH = os.environ.get('EXOPIPE3_TEST_SCRATCH') or None
UNIT = '10h_Full_I_2026-12-12'


def _write(out, status, reason='', key='search:deep:epoch', unit=UNIT, meta=None):
    p = os.path.join(out, '_records', 'search', f'{unit}.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    rec = dict(run_id='search_test', status=status, reason=reason, step='search', unit=unit, meta=meta or {})
    if key:
        rec['allow_key'] = key
    with open(p, 'w') as fh:
        json.dump(rec, fh)


def _item():
    from exopipe.phase3.lib.search import deep_step as DS
    return DS.Item('10h_Full', 'I', 'incremental', dates=['2026-12-12'], base='published')


def test_redo_refusal_admits_only_the_hours_own_search_refusals():
    from exopipe.phase3.lib.search import deep_step as DS
    out = tempfile.mkdtemp(dir=SCRATCH)
    try:
        it = _item()
        assert it.name == UNIT
        assert 'no record' in DS.redo_refusal(it, out)
        for st, why, key, want in (
                ('done', '', 'search:deep:epoch', 'is done: nothing to redo'),
                ('no-input', 'no output', 'search:deep:epoch', 'is no-input: nothing to redo'),
                ('refused', 'verify: x', None, 'not a per-hour deep search'),
                ('refused', 'verify: x', 'search:sublst:epoch', 'not a per-hour deep search'),
                ('refused', 'UPSTREAM-REFUSED: 10h_Full was refused by masters --tier deep --stages admit-prep', 'search:deep:epoch',
                 'earlier step of the hour')):
            _write(out, st, why, key)
            got = DS.redo_refusal(it, out)
            assert got and want in got, (st, key, got)
        for st in ('refused', 'error'):
            _write(out, st, 'verify: search_frame.pbcorr_matches_plain x: 1 pixels with sibling x PB != plain')
            assert DS.redo_refusal(it, out) is None, st
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_perhour_redo_needs_the_key_and_a_selection():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.search import deep_step as DS
    keep = CFG.allow_key
    try:
        def a(**kw):
            d = dict(cells=None, scopes=None, exclude_cells=None, stokes=None)
            d.update(kw)
            return argparse.Namespace(**d)
        CFG.allow_key = 'search:deep:epoch'
        assert not DS.perhour_redo(a())                                 # the chain's own command: not a redo
        for kw in (dict(cells='10h_Full'), dict(stokes='I'), dict(scopes='41MHz'), dict(exclude_cells='10h_Blue')):
            assert DS.perhour_redo(a(**kw)), kw
        for k in (None, 'search:sublst:epoch', 'masters:deep:epoch'):
            CFG.allow_key = k
            assert not DS.perhour_redo(a(cells='10h_Full')), k
    finally:
        CFG.allow_key = keep


def test_preflight_applies_the_gate_first():
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.search import deep_step as DS
    out = tempfile.mkdtemp(dir=SCRATCH)
    try:
        nowhere = os.path.join(out, 'no_root')                          # no cell inputs: the next gate refuses
        ctx = dict(out=out, roots={'10h_Full': nowhere}, redo_only=True)
        _write(out, 'done')
        try:
            DS.preflight(_item(), ctx)
            raise AssertionError('a done unit was admitted')
        except Refusal as e:
            assert '(gate PERHOUR-REDO)' in str(e) and 'nothing to redo' in str(e), str(e)
        _write(out, 'refused', 'verify: x')
        try:
            DS.preflight(_item(), ctx)
            raise AssertionError('no refusal at all')
        except Refusal as e:
            assert 'PERHOUR-REDO' not in str(e), str(e)                 # admitted: refused later, by the cell-input gates
        ctx['redo_only'] = False
        _write(out, 'done')
        try:
            DS.preflight(_item(), ctx)
        except Refusal as e:
            assert 'PERHOUR-REDO' not in str(e), str(e)                 # not a redo: the gate does not apply
        src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_step.py')).read()
        assert src.count("redo_only=roots_mode == 'production' and perhour_redo(args)") == 1, \
            'run() must set ctx redo_only from perhour_redo for a run into the production roots'
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _attempt(out, tag, rows):
    """A published attempt of 10h_Full I under ``out`` (its register line last) with image rows [(date, stokes)]."""
    att = os.path.join(out, 'attempts', f'10h_Full_I_{tag}')
    d = os.path.join(att, 'transients', 'Run_P3S5')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'v_deep_images.csv'), 'w') as fh:
        fh.write('date,stokes,image\n' + ''.join(f'{a},{b},x.fits\n' for a, b in rows))
    with open(os.path.join(out, 'published_I.csv'), 'a') as fh:
        fh.write(f'10h_Full,lwacalim07,{tag}\n')
    return att


def test_perhour_done_stands_only_on_the_record_and_the_content():
    from exopipe.phase3.lib.search import deep_step as DS
    out = tempfile.mkdtemp(dir=SCRATCH)
    orig = DS._last_register_row
    DS._last_register_row = lambda path, cell: orig(path, cell) if path.startswith(out + os.sep) else None   # no production
    try:
        it, night = _item(), '2026-12-12'
        assert DS.perhour_done(it, out, 'P3S5') is None                                   # no record, no attempt
        _write(out, 'done', meta={'attempt': '/x/10h_Full_I_20261216T010000'})
        assert DS.perhour_done(it, out, 'P3S5') is None                                   # no published attempt
        att = _attempt(out, '20261216T010000', [('2025-01-10', 'I'), (night, 'V')])
        assert DS.perhour_done(it, out, 'P3S5') is None                                   # the night only in the other Stokes
        att = _attempt(out, '20261216T020000', [('2025-01-10', 'I'), (night, 'I')])     # the register's last line is current
        _write(out, 'done', meta={'attempt': att})
        got = DS.perhour_done(it, out, 'P3S5')
        assert got and 'done by the hour\'s own deep search search_test' in got and 'the one that run published' in got, got
        _write(out, 'done', meta={'attempt': os.path.join(out, 'attempts', '10h_Full_I_20261216T010000')})
        got = DS.perhour_done(it, out, 'P3S5')
        assert got and 'a later one' in got, got                                          # the night is in a later attempt
        _write(out, 'done', meta={})
        got = DS.perhour_done(it, out, 'P3S5')
        assert got and 'its record names no attempt' in got, got
        for st, key in (('refused', 'search:deep:epoch'), ('error', 'search:deep:epoch'), ('no-input', 'search:deep:epoch'),
                        ('done', None), ('done', 'search:sublst:epoch')):
            _write(out, st, 'x', key, meta={'attempt': att})
            assert DS.perhour_done(it, out, 'P3S5') is None, (st, key)
        _write(out, 'done', meta={'attempt': att})
        assert DS.perhour_done(it, out, 'OTHER') is None                                  # another label's rows: none
        _attempt(out, '20261216T030000', [('2025-01-10', 'I')])
        assert DS.perhour_done(it, out, 'P3S5') is None                                   # the current attempt lacks the night
        bulk = DS.Item('10h_Full', 'I', 'bulk')
        assert DS.perhour_done(bulk, out, 'P3S5') is None
    finally:
        DS._last_register_row = orig
        shutil.rmtree(out, ignore_errors=True)


def test_stand_keeps_the_done_record_and_run_applies_it():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.search import deep_step as DS
    out = tempfile.mkdtemp(dir=SCRATCH)
    try:
        _write(out, 'done', meta={'attempt': 'x'})
        rp = os.path.join(out, '_records', 'search', f'{UNIT}.json')
        before = open(rp, 'rb').read()
        run = record.Run('search', ['test'], out, CFG)              # a real run (Run.unit skips the space gate on a dry run)

        class _Full:                                                   # a space gate below its floor
            def before_unit(self):
                raise record.Refusal('below the space floor')
        run.space_gate = _Full()
        ctx = {}
        u = DS.stand(run, _item(), 'done by the hour', ctx)
        assert u.status == 'skipped-valid' and u.reason == 'done by the hour' and u.meta.get('mode') == 'incremental', u.meta
        assert run.units == [u] and ctx['published'] == {'10h_Full': {'I'}}, (run.units, ctx)
        assert open(rp, 'rb').read() == before, 'the done record was written over'
        assert run.exit_code() == record.EXIT_DONE
    finally:
        shutil.rmtree(out, ignore_errors=True)
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_step.py')).read()
    run_src = src[src.index('\ndef run(args, run):'):src.index('\ndef cell_groups(')]
    assert 'run_cell(run, ctx, g, stages, roots_mode)' in run_src, 'run runs each cell\'s units through run_cell'
    body = src[src.index('\ndef run_cell('):]                  # the units of one cell (serial, or in a cell worker)
    loop = body[body.index('    for it in cell_items:\n'):]
    i_done = loop.index('_done = (perhour_done(it, out, ')
    gate = loop[i_done:loop.index('else None)', i_done)]
    for w in ("roots_mode == 'production'", 'not run.fresh', "getattr(c, 'allow_key', None) == PERHOUR_KEY"):
        assert w in gate, (w, gate)
    assert 'redo_only' not in gate, 'a narrowed redo applies it too (its redo gate would write over a done record)'
    i_open = loop.index('        with run.unit(it.name')
    assert loop.index('run.upstream_refused(it.name') < i_done < i_open, 'perhour_done must run after the upstream check and ' \
        'before the unit is opened'
    blk = loop[i_done:loop.index('            continue\n', i_done)]
    assert 'stand(run, it, _done, ctx)' in blk and '_cell_end(it)' in blk and 'run.unit(' not in blk, blk
    assert loop.count('_cell_end(it)') == 4, 'hygiene at the end of a cell on the standing, pruned (--resume), resume and normal paths'


TESTS = [test_redo_refusal_admits_only_the_hours_own_search_refusals, test_perhour_redo_needs_the_key_and_a_selection,
         test_preflight_applies_the_gate_first, test_perhour_done_stands_only_on_the_record_and_the_content,
         test_stand_keeps_the_done_record_and_run_applies_it]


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
