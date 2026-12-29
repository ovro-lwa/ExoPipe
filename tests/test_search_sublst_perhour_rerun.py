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
               is in the published image ledger for that Stokes AND the unit's own done record exists AND the night is
               admitted now, no full search of the cell is newer, and the night's inputs (its residuals - V's and I's for
               V -, the window Masters, the co-add files) are exactly the recorded ones with their fingerprints (PR 254
               review); another night added to the tree, frames.csv or the code do not count. Some windows there, another
               key, --fresh or no record still refuse "already in the published attempt"; the own record with a changed
               night refuses so, saying why; no window there goes on to the later gates as before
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


def _record(out, unit, status='done', key=TS.PERHOUR_KEY, raw=None, inputs=None, finished='2026-12-16T05:00:00Z',
            run_id='search_hour_run'):
    p = os.path.join(out, '_records', 'search', f'{unit}.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as fh:
        if raw is not None:
            fh.write(raw)
        else:
            rec = dict(run_id=run_id, status=status, reason='', step='search', unit=unit, finished=finished,
                       inputs=inputs or {})
            if key:
                rec['allow_key'] = key
            json.dump(rec, fh)
    return p


class _Cfg:
    """TS.cfg() with the allowance key of the run and the scratch roots (the size rule is the LST's in
    search_sublst.SIZE_RULE_BY_LST, read by size_rule.lst_rule: 03h production's as committed)."""

    def __init__(self, key, root, troot=None):
        self.key, self.root, self.troot = key, root, troot        # troot: paths.TRANSIENTS_ROOT (None: production's)

    def __enter__(self):
        real, me = TS.cfg(), self

        class _P:
            def __getattr__(self, k):
                if k == 'TRANSIENTS_ROOT' and me.troot:
                    return me.troot
                return me.root if k == 'SUBLST_ROOT' else getattr(real.paths, k)

        class _C:
            search_sublst, paths = real.search_sublst, _P()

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
    """The tree (every night's I and V residuals, two window Masters, frames.csv), co-add and published ledger of one cell
    under ``root`` (SUBLST_ROOT and --out); the ledger holds image rows of ``ledger_dates`` for ``stokes`` and of every
    window for the other Stokes. Returns (unit, ledger, tree, coadd)."""
    c = TS.cfg()
    s = c.search_sublst
    arm = s.ARM
    tree = os.path.join(TS.tree_root(arm), CELL)
    for k in OTHER + WINDOWS:
        for S in ('I', 'V'):
            _touch(os.path.join(tree, 'subtracted', f'{k}_{S}_sub_{BAND}.fits'), f'{k} {S}')
    for m in ('w0', 'w1'):
        _touch(os.path.join(tree, 'bin_masters', f'{m}_{BAND}.fits'), m)
    _touch(os.path.join(tree, 'frames.csv'), 'frames v1')
    coadd = os.path.join(TS.coadd_root(LST), CELL)
    _touch(os.path.join(coadd, 'coadd_final', f'I_deep_Taper_R0_{BAND}.fits'), 'I master')
    _touch(os.path.join(coadd, 'coadd_final', f'V_deep_Taper_R0_{BAND}.fits'), 'V master')
    _touch(os.path.join(coadd, 'residuals_provisional.csv'), 'table')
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
    return TS._unit_name(arm, CELL, stokes, NIGHT), led, tree, coadd


def _recorded_inputs(tree, coadd, stokes):
    """What the unit's done record lists: every file of the tree (all nights), the co-add files, the V tables for V, and a
    code file of the run's own code tree (gone now: a retry runs other code) - fingerprinted as the run did."""
    from exopipe.phase3.core import record
    s = TS.cfg().search_sublst
    paths = [os.path.join(dp, f) for dp, _d, fs in os.walk(tree) for f in fs]
    paths += [os.path.join(dp, f) for dp, _d, fs in os.walk(coadd) for f in fs]
    if stokes == 'V':
        paths += [s.V110_NULL_TRIALS, s.V110_PA_NULL]
    fps = {os.path.normpath(q): record.fingerprint(q) for q in paths}
    fps['/nonexistent/jobs/_code/0000000/exopipe/phase3/lib/search/deep_search.py'] = {'size': 1, 'mtime_ns': 1}
    return fps


_NOT_GROUPED = (TS, 'grouped_night_refusal', lambda *a: (None, 'not grouped (stand-in)', []))   # hermetic: no production read


def _preflight(root, stokes, ledger_dates, key=TS.PERHOUR_KEY, rec=None, fresh=False, excluded=(), mutate=None,
               grouping=None):
    """preflight of the per-hour unit of (CELL, stokes, NIGHT) under a run holding ``key``; ``rec``: kwargs of the unit's
    last record (None: no record; its inputs are the files as they are when it is written); ``excluded``: nights excluded
    now; ``mutate(root, tree, coadd, stokes)``: a change made after the record; ``grouping(troot)``: builds a 10-minute
    grouping under the scratch paths.TRANSIENTS_ROOT ``troot`` and the real grouped-night gate runs (None: a stand-in gate
    that passes). The later gates stop at a stand-in base_size_refusal ('LATER-GATES')."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    from exopipe.phase3.lib.search import deep_step
    ex = types.SimpleNamespace(is_excluded=lambda lst, band, n: n in excluded,
                               admitted=lambda lst, band, nights: [n for n in nights if n not in excluded],
                               excluded_constituents=lambda lst, band, nights: [n for n in nights if n in excluded])
    troot = os.path.join(root, '_transients') if grouping else None
    with _Cfg(key, root, troot):
        unit, led, tree, coadd = _cell(root, stokes, ledger_dates)
        if grouping:
            grouping(troot)
        if rec is not None:
            _record(root, unit, **dict(dict(inputs=_recorded_inputs(tree, coadd, stokes)), **rec))
        if mutate:
            mutate(root, tree, coadd, stokes)
        run = types.SimpleNamespace(out_root=root, fresh=fresh, step='search', dry_run=False)
        with _patched((TS, '_windows', lambda t, b, S: OTHER + WINDOWS),
                      (TS, '_cards', lambda p, *k: {'COADDOP': TS.cfg().search_sublst.MASTER_GEN}),
                      (exclusions, 'for_tier', lambda tier: ex),
                      (NM, 'band_member', lambda *a: None),
                      (deep_step, 'base_size_refusal', lambda *a, **k: 'LATER-GATES'),
                      *(() if grouping else (_NOT_GROUPED,))):
            plan = TS.preflight(types.SimpleNamespace(sublst_arm=None), run, CELL, LST, BAND, stokes, NIGHT)
    return plan, unit, led


def _rewrite(path, text='rewritten'):
    with open(path, 'w') as fh:
        fh.write(text)


def _night_residual(S, k=1):
    return lambda root, tree, coadd, stokes: _rewrite(os.path.join(tree, 'subtracted', f'{WINDOWS[k]}_{S}_sub_{BAND}.fits'))


def _full_record(finished):
    def m(root, tree, coadd, stokes):
        _record(root, TS._unit_name(TS.cfg().search_sublst.ARM, CELL, stokes), run_id='search_full_run', key=None,
                finished=finished)
    return m


def _unrelated(root, tree, coadd, stokes):
    """Another per-hour item of the LST adds its night to the tree, frames.csv changes, an earlier night's residual and a
    code file of the run are different: none is the night's."""
    for S in ('I', 'V'):
        _touch(os.path.join(tree, 'subtracted', f'2026-12-30T00_{S}_sub_{BAND}.fits'), 'a later night')
    _rewrite(os.path.join(tree, 'frames.csv'), 'frames v2')
    _rewrite(os.path.join(tree, 'subtracted', f'{OTHER[0]}_{stokes}_sub_{BAND}.fits'))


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
        if stokes == 'V':
            s = TS.cfg().search_sublst
            if not all(os.path.exists(p) for p in (s.V110_NULL_TRIALS, s.V110_PA_NULL)):
                continue                        # off the cluster: the V tables are not there
        cases = [
            # (ledger windows of the night for this Stokes, key of the run, the unit's record, --fresh, excluded nights,
            #  a change after the record) -> outcome
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), None, 'stand'),
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), _unrelated, 'stand'),      # other nights, frames.csv, code
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), _full_record('2026-12-15T00:00:00Z'), 'stand'),  # an older full run
            (WINDOWS, TS.PERHOUR_KEY, None, False, (), None, 'dup'),            # published without a done record
            (WINDOWS, TS.PERHOUR_KEY, {'status': 'refused'}, False, (), None, 'dup'),
            (WINDOWS, TS.PERHOUR_KEY, {'key': 'search:deep:epoch'}, False, (), None, 'dup'),
            (WINDOWS, TS.PERHOUR_KEY, {}, True, (), None, 'dup'),               # --fresh never stands
            (WINDOWS, 'frames:sublst:epoch', {}, False, (), None, 'dup'),       # a run without the key
            (WINDOWS[:2], TS.PERHOUR_KEY, {}, False, (), None, 'dup'),          # some of the night's windows only
            ([], TS.PERHOUR_KEY, {}, False, (), None, 'later'),                 # none: judged as a first search
            # the PR 254 review: the published rows are the night's search only while its inputs are as searched
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (NIGHT,), None, f'{NIGHT} is excluded now'),
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), _night_residual(stokes), 'changed since the hour'),
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), _night_residual('I' if stokes == 'V' else 'V', 3),
             'changed since the hour' if stokes == 'V' else 'stand'),           # V reads the night's I residuals; I not V's
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), lambda r, t, c, S: os.remove(
                os.path.join(t, 'subtracted', f'{WINDOWS[0]}_{S}_sub_{BAND}.fits')), 'inputs differ'),
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), lambda r, t, c, S: _touch(
                os.path.join(t, 'bin_masters', f'w2_{BAND}.fits')), 'inputs differ'),     # a window Master installed
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), lambda r, t, c, S: _rewrite(
                os.path.join(c, 'coadd_final', f'V_deep_Taper_R0_{BAND}.fits')), 'changed since the hour'),
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), lambda r, t, c, S: _touch(
                os.path.join(c, 'coadd_final', f'PB_deep_{BAND}.fits')), 'inputs differ'),  # a co-add file appeared
            (WINDOWS, TS.PERHOUR_KEY, {}, False, (), _full_record('2026-12-16T06:00:00Z'), 'is newer than'),
        ]
        for ledger, key, rec, fresh, excluded, mutate, want in cases:
            d = _scratch()
            try:
                plan, unit, led = _preflight(d, stokes, ledger, key=key, rec=rec, fresh=fresh, excluded=excluded,
                                             mutate=mutate)
                tag = (stokes, len(ledger), key, rec, fresh, excluded, getattr(mutate, '__name__', mutate), want)
                gates = {g[0]: g for g in plan['gates']}
                if want == 'stand':
                    assert plan['stand'] and not plan['refuse'] and not plan['noinput'], (tag, plan['refuse'])
                    assert 'search_hour_run' in plan['stand'] and f'all {len(WINDOWS)} windows of {NIGHT}' in plan['stand']
                    assert gates['epoch.searched_by_this_hour'][1] and 'epoch.not_yet_searched' not in gates, tag
                elif want == 'dup':
                    assert not plan['stand'] and 'already in the published attempt' in (plan['refuse'] or ''), \
                        (tag, plan['refuse'])
                    assert not gates['epoch.not_yet_searched'][1] and 'epoch.searched_by_this_hour' not in gates, tag
                elif want == 'later':
                    assert not plan['stand'] and plan['refuse'] == 'LATER-GATES', (tag, plan['refuse'])
                    assert gates['epoch.not_yet_searched'][1], tag
                else:                           # the own done record, but the night no longer stands: refused, saying why
                    r = plan['refuse'] or ''
                    assert not plan['stand'] and 'already in the published attempt' in r and want in r, (tag, r)
                    assert 'search_hour_run' in r and not gates['epoch.searched_by_this_hour'][1], tag
            finally:
                shutil.rmtree(d, ignore_errors=True)


def _stand_plan(pub, date=NIGHT):
    return dict(cell=CELL, stokes='I', arm='B', publish=pub, label='SLST03B', date=date, refuse='', noinput='',
                stand=f'done by the hour\'s own sub-LST search search_hour_run: ... {date}', gates=[], tree='t', coadd='c',
                windows=[], excluded_nights=[], phase2_refused={}, included_dates=[date], admitted=[date], inputs=[])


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


def test_the_unit_records_a_late_search():
    """GROUPED_GATE's late search (the grouping holds the night, its night pass read no window of it from the cell): the
    plan's late_for_grouping is written into the unit's record as meta late_for_grouping (what the audit pass lists); an
    ordinary append's record carries no such key."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    late = [dict(night_dir='/t/sublst_nights/03h_B/2024-12-28', manifest='/t/m.json', manifest_sha256='ab' * 32,
                 view_rows=[10, 0])]
    for with_late in (True, False):
        d = _scratch()
        try:
            pub = os.path.join(d, 'out', 'search_B', f'{CELL}_I')

            def preflight(args, run, cell, lst, band, stokes, date):
                p = dict(_stand_plan(pub), stand='', refuse='STUB: refused by a later gate')
                if with_late:
                    p['late_for_grouping'] = late
                return p
            names = dict(preflight=preflight, lease_root=lambda out_root: os.path.join(out_root, '_leases'),
                         make_lease=lambda *a, **k: None, wait_free=lambda *a, **k: None, products=lambda *a, **k: [])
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
            u = run.units[-1]
            assert u.status == 'refused', (u.status, u.reason)
            p = record.record_path(os.path.join(d, 'out'), 'search', TS._unit_name('B', CELL, 'I', NIGHT))
            with open(p) as fh:
                meta = json.load(fh)['meta']
            if with_late:
                assert u.meta.get('late_for_grouping') == late and meta.get('late_for_grouping') == late, meta
            else:
                assert 'late_for_grouping' not in u.meta and 'late_for_grouping' not in meta, meta
        finally:
            shutil.rmtree(d, ignore_errors=True)


def _append_preflight(root, stokes, rec_rule):
    """preflight of the per-hour append of (CELL, stokes, NIGHT) (no record of the unit, the night not yet in the published
    attempt) with the REAL size gate (deep_step.base_size_refusal): the published attempt searched under ``rec_rule``
    ('envelope': its transients/Run_<label>/size_rule.json, the engine's record of the LST's configured product; 'production':
    none). The later gates stop at a stand-in gate_population_refusal ('LATER-GATES')."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    from exopipe.phase3.lib.search import size_rule as SZ
    ex = types.SimpleNamespace(is_excluded=lambda *a: False, admitted=lambda lst, band, nights: list(nights),
                               excluded_constituents=lambda *a: [])
    with _Cfg(TS.PERHOUR_KEY, root):
        _unit, led, _tree, _coadd = _cell(root, stokes, [])
        if rec_rule == 'envelope':
            with open(os.path.join(os.path.dirname(led), SZ.RUN_RECORD), 'w') as fh:
                json.dump(SZ.configured_record('10min', '13h', stokes), fh)
        run = types.SimpleNamespace(out_root=root, fresh=False, step='search', dry_run=False)
        with _patched((TS, '_windows', lambda t, b, S: OTHER + WINDOWS),
                      (TS, '_cards', lambda p, *k: {'COADDOP': TS.cfg().search_sublst.MASTER_GEN}),
                      (exclusions, 'for_tier', lambda tier: ex), (NM, 'band_member', lambda *a: None),
                      (TS, 'gate_population_refusal', lambda *a, **k: 'LATER-GATES'), _NOT_GROUPED):
            return TS.preflight(types.SimpleNamespace(sublst_arm=None), run, CELL, LST, BAND, stokes, NIGHT)


def test_the_append_takes_the_size_rule_of_its_lst():
    """The append's size gate (epoch.size_rule_of_the_base) judges the published attempt by THE LST'S rule in
    search_sublst.SIZE_RULE_BY_LST (R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-UNDER-ENVELOPE-SIZE-RULE: a cell is judged by one
    rule): at 03h (production's rule as committed) an attempt without a size record appends and one with the envelope's
    record refuses; at 13h (envelope) the reverse; plan['size_rule'] is the LST's rule. A refusal names the LST's entry and
    the remedy (the cell re-searched under its rule, --fresh)."""
    global LST, CELL
    from exopipe.phase3.lib.search import size_rule as SZ
    keep = (LST, CELL)
    try:
        for lst, rule in (('03h', 'production'), ('13h', 'envelope')):
            LST, CELL = lst, f'{lst}_{BAND}'
            assert SZ.lst_rule(lst) == rule, (lst, SZ.lst_rule(lst))
            for rec_rule in ('production', 'envelope'):
                d = _scratch()
                try:
                    plan = _append_preflight(d, 'I', rec_rule)
                    gates = {g[0]: g for g in plan['gates']}
                    assert plan['size_rule'] == rule and gates['G2.size_rule_of_the_lst'][1], (lst, plan.get('size_rule'))
                    g = gates['epoch.size_rule_of_the_base']
                    if rec_rule == rule:
                        assert g[1] and plan['refuse'] == 'LATER-GATES' and g[2] == f'{rule}, as the published attempt', \
                            (lst, rec_rule, plan['refuse'], g)
                    else:
                        r = plan['refuse'] or ''
                        assert not g[1] and SZ.lst_key(lst) in r and repr(rule) in r and '--fresh' in r, (lst, rec_rule, r)
                finally:
                    shutil.rmtree(d, ignore_errors=True)
    finally:
        LST, CELL = keep


_READ = object()                       # _grouping's default view: the night pass read the cell's windows of the night


def _night_dirs(troot):
    """NIGHT_DIR of (LST, night) under the scratch TRANSIENTS_ROOT ``troot``"""
    c = TS.cfg()
    return lambda L, n: c.catalog_sublst.NIGHT_DIR.format(transients_root=troot, lst=L, arm=c.catalog_sublst.ARM, night=n)


SECOND = NIGHT + '.b'                  # _grouping(second=...): the V run's other night directory of NIGHT


def _grouping(nights=(), status='done', stokes=('I', 'V'), raw=None, extra_dirs=(), gate_raw=None, input_nights=None,
              other_lst_nights=(), view=_READ, view_raw=None, listed=True, second=None):
    """A builder (for _preflight's ``grouping``) of a 10-minute grouping under the scratch paths.TRANSIENTS_ROOT: one group
    run record of ``stokes`` (status ``status``) whose input_nights are the night directories (catalog_sublst.NIGHT_DIR) of
    ``nights`` of LST plus ``other_lst_nights`` of 04h, each with its gate record frozen_state.json ({'night': n}; ``gate_raw``:
    that text instead, for NIGHT's) and, for NIGHT of LST, its night view manifest _side/night_view/night_view.json whose
    jobs are ``view`` ({job: [rows, rows of the night]}; default: both Stokes of CELL read with 4 image rows of the night;
    ``view_raw``: that text instead); ``input_nights``: recorded as given instead; ``raw``: a second record file with this
    text; ``extra_dirs``: night directories of LST that exist but no grouping run took; ``listed`` False: the record has no
    input_nights key. ``second`` ({job: [rows, rows of the night]}): the I and V runs are two records, and the V run's
    night directory of NIGHT is another one (NIGHT_DIR of SECOND, frozen_state night NIGHT) whose view is ``second``.
    ``stokes`` empty: no group record and no grouping directory."""
    def build(troot):
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        c = TS.cfg()
        os.makedirs(troot, exist_ok=True)
        nd = lambda L, n: c.catalog_sublst.NIGHT_DIR.format(transients_root=troot, lst=L, arm=c.catalog_sublst.ARM, night=n)
        pairs = []
        for L, n in [(LST, n) for n in nights] + [('04h', n) for n in other_lst_nights] + [(LST, n) for n in extra_dirs]:
            D = nd(L, n)
            _touch(os.path.join(D, 'frozen_state.json'), gate_raw if (gate_raw is not None and n == NIGHT and L == LST)
                   else json.dumps(dict(night=n, lst=L)))
            if n == NIGHT and L == LST and (view is not None or view_raw is not None):     # view=None: no manifest
                jobs = {f'{CELL}_{S}': [10, 4] for S in 'IV'} if view is _READ else view
                _touch(os.path.join(D, '_side', 'night_view', 'night_view.json'), view_raw if view_raw is not None else
                       json.dumps(dict(night=n, mode='night', lst=L, jobs={j: dict(records={'v_deep_images.csv': r})
                                                                            for j, r in jobs.items()})))
            if n not in extra_dirs:
                pairs.append([L, D])
        if not stokes:
            return
        rdir = os.path.join(GS.sublst_dir(c), '_records', 'catalog')

        def rec(name, st, prs):
            meta = dict(stage=GS.STAGE, stokes=list(st))
            if listed:
                meta['input_nights'] = prs if input_nights is None else input_nights
            _touch(os.path.join(rdir, name), json.dumps(dict(status=status, finished='2026-12-20T00:00:00Z',
                                                            unit='group_sublst', meta=meta)))
        if second is None:
            rec('group_sublst.json', stokes, pairs)
        else:
            D2 = nd(LST, SECOND)
            _touch(os.path.join(D2, 'frozen_state.json'), json.dumps(dict(night=NIGHT, lst=LST)))
            _touch(os.path.join(D2, '_side', 'night_view', 'night_view.json'), json.dumps(dict(
                night=NIGHT, mode='night', lst=LST, jobs={j: dict(records={'v_deep_images.csv': r})
                                                          for j, r in second.items()})))
            rec('group_sublst.json', ('I',), pairs)
            rec('group_sublst_v.json', ('V',), [p for p in pairs if p != [LST, nd(LST, NIGHT)]] + [[LST, D2]])
        if raw is not None:
            _touch(os.path.join(rdir, 'zz_other.json'), raw)
    return build


def test_the_append_of_a_grouped_night_refuses():
    """epoch.not_grouped_elsewhere (PR 295): the per-hour append of a night the 10-minute grouping holds from a night
    directory REFUSES when that directory's night pass read windows of the night from the cell while the published image
    ledger holds no window of it - named: the LST, the night, the night directory, its view manifest, the ledger, the audit
    pass. EVERY night directory of the night is judged (the I and V runs' lists may differ). A latest group run that is not
    done does not refuse by itself: the night is judged by its recorded input_nights and the LST's night directory of the
    night on disk. A late search (the night pass read no window from the cell) passes and the plan carries
    late_for_grouping (each night directory, its manifest and sha256); an ordinary append carries none. A grouped night the
    ledger holds is the dup gates' (stand or refuse) and never reaches this gate; every LST alike (no list)."""
    import hashlib
    mp_of = lambda D: os.path.join(D, '_side', 'night_view', 'night_view.json')
    R0 = {f'{CELL}_I': [10, 0], f'{CELL}_V': [10, 4]}
    for name, grp, ledger, rec, want, late_in in [
            ('grouped, not in the ledger', _grouping(nights=(NIGHT, '2024-12-26')), [], None, 'grouped', ()),
            ('grouped, the night pass read no window of the cell', _grouping(nights=(NIGHT,), view=R0), [], None,
             f'read a window of it from {CELL}_I (no image row of the night in', ((NIGHT, [10, 0]),)),
            ('grouped, the cell not in the night view', _grouping(nights=(NIGHT,), view={f'{CELL}_V': [10, 4]}), [], None,
             f'read a window of it from {CELL}_I (absent from', ((NIGHT, None),)),
            ('two directories: the V run\'s read the cell', _grouping(nights=(NIGHT,), view=R0, second={f'{CELL}_I': [8, 3]}),
             [], None, 'grouped:' + SECOND, ()),
            ('two directories: the I run\'s read the cell', _grouping(nights=(NIGHT,), second={f'{CELL}_I': [8, 0]}),
             [], None, 'grouped', ()),
            ('two directories, neither read the cell', _grouping(nights=(NIGHT,), view=R0, second={f'{CELL}_I': [8, 0]}),
             [], None, 'from 2 night director(ies)', ((NIGHT, [10, 0]), (SECOND, [8, 0]))),
            ('not done: its listed night directory read the cell', _grouping(nights=(NIGHT,), status='refused'), [], None,
             'grouped', ()),
            ('not done, unlisted: the night directory on disk read the cell',
             _grouping(status='refused', listed=False, extra_dirs=(NIGHT,)), [], None, 'grouped', ()),
            ('not done: no night directory of the night', _grouping(nights=('2024-12-26',), status='refused'), [], None,
             f'has no night directory of {NIGHT} on disk', ()),
            ('done, unlisted: the record alone decides', _grouping(listed=False, extra_dirs=(NIGHT,)), [], None,
             f'holds no night of {LST}', ()),
            ('grouped, in the ledger, own record', _grouping(nights=(NIGHT,)), WINDOWS, {}, 'stand', ()),
            ('grouped, in the ledger, no own record', _grouping(nights=(NIGHT,)), WINDOWS, None, 'dup', ()),
            ('not grouped: other nights of the LST', _grouping(nights=('2024-12-26',)), [], None,
             f'1 night director(ies) of {LST}, none of them of {NIGHT}', ()),
            ('not grouped: no night of the LST', _grouping(other_lst_nights=(NIGHT,)), [], None, f'holds no night of {LST}',
             ()),
            ('no grouping yet', _grouping(stokes=()), [], None, 'no grouping yet', ())]:
        d = _scratch()
        try:
            plan, _unit, led = _preflight(d, 'I', ledger, rec=rec, grouping=grp)
            gates = {g[0]: g for g in plan['gates']}
            r = plan['refuse'] or ''
            nd = _night_dirs(os.path.join(d, '_transients'))
            if want.startswith('grouped'):
                D = nd(LST, want.split(':', 1)[1] if ':' in want else NIGHT)
                assert not gates[TS.GROUPED_GATE][1] and gates['epoch.not_yet_searched'][1], (name, plan['gates'])
                for part in (TS.GROUPED_GATE, f'{LST} {NIGHT}', f'night directory {D},', led, 'audit pass', 'REFUSING',
                             f'{CELL}_I', 'image row(s) of the night', mp_of(D)):
                    assert part in r, (name, part, r)
                assert ('latest run not done' in r) == ('not done' in name), (name, r)
            elif want == 'stand':
                assert plan['stand'] and not r and TS.GROUPED_GATE not in gates, (name, r)
            elif want == 'dup':
                assert 'already in the published attempt' in r and TS.GROUPED_GATE not in gates, (name, r)
            else:
                assert r == 'LATER-GATES' and gates[TS.GROUPED_GATE][1] and want in gates[TS.GROUPED_GATE][2], \
                    (name, r, gates.get(TS.GROUPED_GATE))
            if late_in:
                exp = []
                for n, rows in late_in:
                    with open(mp_of(nd(LST, n)), 'rb') as fh:
                        exp.append(dict(night_dir=nd(LST, n), manifest=mp_of(nd(LST, n)),
                                        manifest_sha256=hashlib.sha256(fh.read()).hexdigest(), view_rows=rows))
                assert plan.get('late_for_grouping') == exp, (name, plan.get('late_for_grouping'), exp)
                assert 'late_for_grouping' in gates[TS.GROUPED_GATE][2], (name, gates[TS.GROUPED_GATE])
            else:
                assert 'late_for_grouping' not in plan, (name, plan.get('late_for_grouping'))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    with _Cfg(TS.PERHOUR_KEY, '/nonexistent'):                       # another arm: no grouping reads its cells
        why, detail, late = TS.grouped_night_refusal(LST, NIGHT, 'A', '/x/v_deep_images.csv', f'{CELL}_I')
        assert why is None and 'not the catalog' in detail and late == [], detail


def test_an_unreadable_grouping_refuses_the_append():
    """epoch.not_grouped_elsewhere fails closed: whether the grouping holds the night cannot be told -> REFUSED, never
    passed: TRANSIENTS_ROOT not visible; a grouping record that is not JSON (never skipped); input_nights that are present
    but not [LST, directory] pairs; a group run of one Stokes only; night directories of the LST with no
    grouping record; a grouped night directory of the LST whose frozen_state.json cannot be read; for the night, a night
    view manifest that is missing, unreadable, of another night, or whose job entry is malformed."""
    for name, grp, want in [
            ('TRANSIENTS_ROOT not visible', lambda troot: None, 'is not visible'),
            ('a record that is not JSON', _grouping(nights=('2024-12-26',), raw='{not json'), 'cannot be read'),
            ('input_nights malformed', _grouping(input_nights=[[LST]]), 'not a list of'),
            ('input_nights not a list', _grouping(input_nights={'03h': 'x'}), 'not a list of'),
            ('one Stokes only', _grouping(nights=('2024-12-26',), stokes=('I',)), 'Stokes I only'),
            ('night dirs, no grouping', _grouping(stokes=(), extra_dirs=('2024-12-26',)), 'a grouping is expected'),
            ('gate record unreadable', _grouping(nights=(NIGHT,), gate_raw='{x'), 'which night it holds cannot be told'),
            ('night view manifest unreadable', _grouping(nights=(NIGHT,), view_raw='{x'), 'cannot be read'),
            ('night view manifest missing', _grouping(nights=(NIGHT,), view_raw=None, view=None), 'cannot be read'),
            ('night view of another night', _grouping(nights=(NIGHT,), view_raw=json.dumps(dict(
                night='2024-12-26', mode='night', jobs={}))), 'not the night view of'),
            ('night view job malformed', _grouping(nights=(NIGHT,), view={f'{CELL}_I': 'x'}), 'not [rows, rows of'),
            ('night view job without records', _grouping(nights=(NIGHT,), view_raw=json.dumps(dict(
                night=NIGHT, mode='night', jobs={f'{CELL}_I': {}}))), 'KeyError')]:
        d = _scratch()
        try:
            plan, _unit, _led = _preflight(d, 'I', [], grouping=grp)
            g = {x[0]: x for x in plan['gates']}.get(TS.GROUPED_GATE)
            r = plan['refuse'] or ''
            assert g and not g[1] and want in r and TS.GROUPED_GATE in r and 'REFUSING' in r, (name, r)
        finally:
            shutil.rmtree(d, ignore_errors=True)


TESTS = [test_own_done_rules, test_preflight_stands_only_with_every_window_and_the_own_record,
         test_run_unit_stands_without_opening_the_unit, test_the_unit_records_a_late_search,
         test_the_append_takes_the_size_rule_of_its_lst,
         test_the_append_of_a_grouped_night_refuses, test_an_unreadable_grouping_refuses_the_append]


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
