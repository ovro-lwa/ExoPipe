#!/usr/bin/env python3
"""A rerun of the per-hour chain's own sub-LST search step (`search --tier sublst --epochs <LST>_<date>` under the key
'search:sublst:epoch', not --fresh: `run retry` of an hour) keeps the units the hour's own search finished.

Before this, preflight refused every finished unit ("windows ... are already in the published attempt ... never a second
append") and wrote that refusal over its done record, so a retry of an hour whose search had run - an hour stopped at a
later step, or every hour once a later step's key enters - refused at the search step.

  own_done     perhour_own_done: the run id only when the unit's last record under this --out is the per-hour search's own
               'done' (a run holding the key); a refused or failed record, another key, no record, an unreadable record,
               --fresh or a run without the key give None
  preflight    stands (plan['stand'], gate epoch.searched_by_this_hour, nothing refused) only when EVERY window of the night
               is in the published image ledger for that Stokes AND the unit's own done record exists; some windows there,
               another key, --fresh or no record still refuse "already in the published attempt"; no window there goes on
               to the later gates as before
  run_unit     a standing unit is planned again under the cell's lease, then recorded skipped-valid WITHOUT opening it:
               no record is written, no detect, no publish, the lease released; the dry run prints WOULD STAND

Synthetic files only (a scratch tree, co-add and published ledger; the frames' headers and the exclusion reader are
stand-ins). Run standalone:  python tests/test_search_sublst_perhour_rerun.py
"""
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.lib.search import tier_sublst as TS      # noqa: E402

LST, BAND, CELL, NIGHT = '03h', '73MHz', '03h_73MHz', '2024-12-27'
WINDOWS = [f'{NIGHT}T0{k}' for k in range(4)]
OTHER = [f'2024-12-2{k}T0{j}' for k in range(3) for j in range(2)]       # earlier nights, already published


def _scratch():
    r = os.environ.get('EXOPIPE3_TEST_SCRATCH') or tempfile.gettempdir()
    os.makedirs(r, exist_ok=True)
    return tempfile.mkdtemp(prefix='test_search_sublst_perhour_rerun_', dir=r)


def _touch(p, text='x'):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as fh:
        fh.write(text)
    return p


def _record(out, unit, status='done', key=TS.PERHOUR_KEY, raw=None):
    p = os.path.join(out, '_records', 'search', f'{unit}.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as fh:
        if raw is not None:
            fh.write(raw)
        else:
            rec = dict(run_id='search_hour_run', status=status, reason='', step='search', unit=unit)
            if key:
                rec['allow_key'] = key
            json.dump(rec, fh)
    return p


class _Cfg:
    """TS.cfg() with the allowance key of the run, a production size rule (the chain's --set) and the scratch roots."""

    def __init__(self, key, root):
        self.key, self.root = key, root

    def __enter__(self):
        real, me = TS.cfg(), self

        class _S:
            def __getattr__(self, k):
                return 'production' if k == 'SIZE_RULE' else getattr(real.search_sublst, k)

        class _P:
            def __getattr__(self, k):
                return me.root if k == 'SUBLST_ROOT' else getattr(real.paths, k)

        class _C:
            search_sublst, paths = _S(), _P()

            def __getattr__(self, k):
                return me.key if k == 'allow_key' else getattr(real, k)
        c = _C()
        self.orig = TS.cfg
        TS.cfg = lambda: c
        return c

    def __exit__(self, *a):
        TS.cfg = self.orig


@contextlib.contextmanager
def _patched(*triples):
    """(module, attribute, value) set for the block, restored after."""
    saved = [(m, a, getattr(m, a)) for m, a, _v in triples]
    for m, a, v in triples:
        setattr(m, a, v)
    try:
        yield
    finally:
        for m, a, v in saved:
            setattr(m, a, v)


def _cell(root, stokes, ledger_dates):
    """The tree, co-add and published ledger of one cell under ``root`` (SUBLST_ROOT and --out); the ledger holds image rows
    of ``ledger_dates`` for ``stokes`` and of every window for the other Stokes."""
    c = TS.cfg()
    s = c.search_sublst
    arm = s.ARM
    coadd = os.path.join(TS.coadd_root(LST), CELL)
    _touch(os.path.join(coadd, 'coadd_final', f'I_deep_Taper_R0_{BAND}.fits'))
    _touch(os.path.join(coadd, 'coadd_final', f'V_deep_Taper_R0_{BAND}.fits'))
    _touch(os.path.join(coadd, 'residuals_provisional.csv'))
    pub = os.path.join(root, s.PUBLISH_SUBDIR.format(arm=arm), f'{CELL}_{stokes}')
    led = os.path.join(pub, 'transients', f'Run_{TS._label(LST, arm)}', 'v_deep_images.csv')
    os.makedirs(os.path.dirname(led), exist_ok=True)
    other = 'V' if stokes == 'I' else 'I'
    with open(led, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['date', 'stokes', 'image'])
        w.writeheader()
        for d in OTHER + list(ledger_dates):
            w.writerow(dict(date=d, stokes=stokes, image=f'{d}.fits'))
        for d in OTHER + WINDOWS:
            w.writerow(dict(date=d, stokes=other, image=f'{d}.fits'))
    return TS._unit_name(arm, CELL, stokes, NIGHT), led


def _preflight(root, stokes, ledger_dates, key=TS.PERHOUR_KEY, rec=None, fresh=False):
    """preflight of the per-hour unit of (CELL, stokes, NIGHT) under a run holding ``key``; ``rec``: kwargs of the unit's
    last record (None: no record). The later gates stop at a stand-in base_size_refusal ('LATER-GATES')."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    from exopipe.phase3.lib.search import deep_step
    ex = types.SimpleNamespace(admitted=lambda lst, band, nights: list(nights),
                               excluded_constituents=lambda lst, band, nights: [])
    with _Cfg(key, root):
        unit, led = _cell(root, stokes, ledger_dates)
        if rec is not None:
            _record(root, unit, **rec)
        run = types.SimpleNamespace(out_root=root, fresh=fresh, step='search', dry_run=False)
        with _patched((TS, '_windows', lambda t, b, S: OTHER + WINDOWS),
                      (TS, '_cards', lambda p, *k: {'COADDOP': TS.cfg().search_sublst.MASTER_GEN}),
                      (exclusions, 'for_tier', lambda tier: ex),
                      (NM, 'band_member', lambda *a: None),
                      (deep_step, 'base_size_refusal', lambda *a, **k: 'LATER-GATES')):
            plan = TS.preflight(types.SimpleNamespace(sublst_arm=None), run, CELL, LST, BAND, stokes, NIGHT)
    return plan, unit, led


def test_own_done_rules():
    d = _scratch()
    try:
        unit = TS._unit_name('B', CELL, 'I', NIGHT)
        run = types.SimpleNamespace(out_root=d, fresh=False, step='search')
        with _Cfg(TS.PERHOUR_KEY, d):
            assert TS.perhour_own_done(run, unit) is None                                  # no record
            _record(d, unit)
            assert TS.perhour_own_done(run, unit) == 'search_hour_run'
            assert TS.perhour_own_done(types.SimpleNamespace(out_root=d, fresh=True, step='search'), unit) is None
            for st in ('refused', 'error', 'no-input', 'skipped-valid'):
                _record(d, unit, status=st)
                assert TS.perhour_own_done(run, unit) is None, st
            for key in (None, 'search:deep:epoch', 'search:sublst:gate-backfill'):
                _record(d, unit, key=key)
                assert TS.perhour_own_done(run, unit) is None, key
            _record(d, unit, raw='{not json')
            assert TS.perhour_own_done(run, unit) is None                                  # unreadable: judged as new
            _record(d, unit)
        for key in (None, 'frames:sublst:epoch', 'search:sublst:gate-backfill'):          # the run does not hold the key
            with _Cfg(key, d):
                assert TS.perhour_own_done(run, unit) is None, key
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_preflight_stands_only_with_every_window_and_the_own_record():
    for stokes in ('I', 'V'):
        cases = [
            # (ledger windows of the night for this Stokes, key of the run, the unit's record, --fresh) -> outcome
            (WINDOWS, TS.PERHOUR_KEY, {}, False, 'stand'),
            (WINDOWS, TS.PERHOUR_KEY, None, False, 'dup'),                      # published without a done record
            (WINDOWS, TS.PERHOUR_KEY, {'status': 'refused'}, False, 'dup'),
            (WINDOWS, TS.PERHOUR_KEY, {'key': 'search:deep:epoch'}, False, 'dup'),
            (WINDOWS, TS.PERHOUR_KEY, {}, True, 'dup'),                         # --fresh never stands
            (WINDOWS, 'frames:sublst:epoch', {}, False, 'dup'),                 # a run without the key
            (WINDOWS[:2], TS.PERHOUR_KEY, {}, False, 'dup'),                    # some of the night's windows only
            ([], TS.PERHOUR_KEY, {}, False, 'later'),                           # none: judged as a first search
        ]
        for ledger, key, rec, fresh, want in cases:
            if stokes == 'V':
                from exopipe.phase3.lib.search import tier_sublst as _ts
                s = _ts.cfg().search_sublst
                paths = (s.V110_NULL_TRIALS, s.V110_PA_NULL)
                if not all(os.path.exists(p) for p in paths):    # off the cluster: the V tables are not there
                    continue
            d = _scratch()
            try:
                plan, unit, led = _preflight(d, stokes, ledger, key=key, rec=rec, fresh=fresh)
                tag = (stokes, ledger, key, rec, fresh)
                gates = {g[0]: g for g in plan['gates']}
                if want == 'stand':
                    assert plan['stand'] and not plan['refuse'] and not plan['noinput'], (tag, plan['refuse'])
                    assert 'search_hour_run' in plan['stand'] and f'all {len(WINDOWS)} windows of {NIGHT}' in plan['stand']
                    assert gates['epoch.searched_by_this_hour'][1] and 'epoch.not_yet_searched' not in gates, tag
                elif want == 'dup':
                    assert not plan['stand'] and 'already in the published attempt' in (plan['refuse'] or ''), \
                        (tag, plan['refuse'])
                    assert not gates['epoch.not_yet_searched'][1] and 'epoch.searched_by_this_hour' not in gates, tag
                else:
                    assert not plan['stand'] and plan['refuse'] == 'LATER-GATES', (tag, plan['refuse'])
                    assert gates['epoch.not_yet_searched'][1], tag
            finally:
                shutil.rmtree(d, ignore_errors=True)


def _stand_plan(pub, date=NIGHT):
    return dict(cell=CELL, stokes='I', arm='B', publish=pub, label='SLST03B', date=date, refuse='', noinput='',
                stand=f'done by the hour\'s own sub-LST search search_hour_run: ... {date}', gates=[], tree='t', coadd='c',
                windows=[], excluded_nights=[], included_dates=[date], admitted=[date], inputs=[])


def test_run_unit_stands_without_opening_the_unit():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    d = _scratch()
    try:
        pub = os.path.join(d, 'out', 'search_B', f'{CELL}_I')
        calls, seen = [], {}

        def preflight(args, run, cell, lst, band, stokes, date):
            calls.append('plan')
            if os.path.isdir(os.path.join(d, 'out', '_leases')):         # the second plan: made under the cell's lease
                seen['holders'] = [f for _d, _s, fs in os.walk(os.path.join(d, 'out', '_leases')) for f in fs
                                   if f.endswith('.json')]
            return _stand_plan(pub)
        names = dict(preflight=preflight, detect=lambda *a, **k: calls.append('detect'),
                     publish=lambda *a, **k: calls.append('publish'), seed_changed=lambda *a, **k: calls.append('seed'),
                     lease_root=lambda out_root: os.path.join(out_root, '_leases'), make_lease=lambda *a, **k: None,
                     wait_free=lambda *a, **k: None, products=lambda *a, **k: [])
        saved = {k: getattr(TS, k) for k in names}
        run = record.Run('search', ['test'], os.path.join(d, 'out'), CFG, config_sections=None)
        for k, v in names.items():
            setattr(TS, k, v)
        try:
            args = types.SimpleNamespace(sublst_arm='B', replay_attempt=None, sublst_keep_attempt=False)
            TS.run_unit(args, run, CELL, LST, BAND, 'I', NIGHT, ['detect', 'publish'], os.path.join(d, 'work'))
        finally:
            for k, v in saved.items():
                setattr(TS, k, v)
        unit = TS._unit_name('B', CELL, 'I', NIGHT)
        assert calls == ['plan', 'plan'], calls                                  # planned again under the lease; no work
        assert seen.get('holders'), seen                                          # the lease was held for that plan
        left = [f for _d, _s, fs in os.walk(os.path.join(d, 'out', '_leases')) for f in fs if f.endswith('.json')]
        assert not left, left                                                     # and released
        u = run.units[-1]
        assert u.name == unit and u.status == 'skipped-valid' and 'search_hour_run' in u.reason, (u.name, u.status)
        assert u.meta.get('cell') == CELL and u.meta.get('date') == NIGHT, u.meta
        assert not os.path.exists(record.record_path(os.path.join(d, 'out'), 'search', unit))     # no record written
        assert not os.path.isdir(os.path.join(d, 'work')), 'an attempt directory was made for a standing unit'
        # the dry run: WOULD STAND, recorded skipped-valid in the dry run's own unit
        run = record.Run('search', ['test'], os.path.join(d, 'dry'), CFG, config_sections=None)
        run.dry_run = True
        saved = TS.preflight
        TS.preflight = lambda *a, **k: _stand_plan(pub)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                TS.run_unit(args, run, CELL, LST, BAND, 'I', NIGHT, ['detect', 'publish'], os.path.join(d, 'work'))
        finally:
            TS.preflight = saved
        assert '-> WOULD STAND: done by the hour' in out.getvalue(), out.getvalue()[-800:]
        assert run.units[-1].status == 'skipped-valid', run.units[-1].status
    finally:
        shutil.rmtree(d, ignore_errors=True)


TESTS = [test_own_done_rules, test_preflight_stands_only_with_every_window_and_the_own_record,
         test_run_unit_stands_without_opening_the_unit]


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
