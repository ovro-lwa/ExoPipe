#!/usr/bin/env python3
"""F4 (fitted rows on a pixel centre) at production's scope: the LST pool, not the sub-LST search unit.

Production's sublst_fit_positions.py ran F4 once per pooled LST catalog (S-G14, :247-250; 15h: 6 of 4,007 fitted rows,
passed). v2's sub-LST search fits every unit (tens of rows) and refused 15h 36 MHz V at F4 with 2 chance rows of 42
(RESULT-20261218-TENMIN-RESEARCH-15H-36MHZ-V-F4-FALSE-ALARM-PER-UNIT-SCOPE). Now:

  test_unit_counts_not_refuses  lib/search/tier_sublst.fit_sidecar writes a unit with 2 of 42 fitted rows on a pixel
                                centre and records the two counts; F1-F3 still refuse; the detection_positions content
                                test passes the sub-LST sidecar and still fails the deep tier's
  test_other_tiers_keep_f4      only the sub-LST tier moves F4 to the pool: another tier with fit constants keeps it
                                in its content test
  test_sidecar_carries          per-hour mode (prev_dir + only_dates): the summary's fitted_rows and
                                fitted_on_pixel_centre include the rows carried from the previous fit, and the pool
                                refuses on them
  test_pool_refuses             lib/catalog/tier_sublst.fit_on_centre_pool refuses a pooled LST above 1 per cent
                                (core.fitting.on_centre_excess), naming S-G14 and sublst_fit_positions.py F4
  test_pool_sums                the counts are summed across the units: two units that pass alone refuse together;
                                production's 15h pool (6 of 4,007) passes with the 2-of-42 unit in it
  test_pool_inputs              a job without a summary adds nothing, is listed with its catalog rows and makes the pool
                                partial (uncovered_rows); a summary whose 'rows' is not the job's current catalog row
                                count (stale) refuses; a malformed summary refuses
  test_st_fitpos                the catalog's fitpos stage refuses before the module runs, over the whole LST pool in a
                                night pass (ctx.search_jobs over jobs_src, not the night view), at the catalog's own
                                threshold (catalog_fitpos.ON_CENTRE_MAX_FRAC); a passing pool is recorded (unit meta,
                                note, inputs), a partial one as partial; the dry form only plans

Data-free; scratch under TMPDIR (tempfile): main() or, under pytest, a module fixture makes and removes it; nothing
under a fixed /tmp path.
"""
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.core import record  # noqa: E402
from exopipe.phase3.core import validate  # noqa: E402
from exopipe.phase3.lib.search import tier_sublst as TS  # noqa: E402
from exopipe.phase3.lib.search import tests as _search_tests  # noqa: E402,F401  (registers the content tests)
from exopipe.phase3.lib.catalog import tier_sublst as CS  # noqa: E402

TMP = None              # the scratch directory: made and removed by main() or, under pytest, by _scratch below
LABEL = 'SLST15B'

try:
    import pytest
except ImportError:         # run as a script
    pytest = None
if pytest is not None:
    @pytest.fixture(autouse=True, scope='module')
    def _scratch():
        global TMP
        TMP = tempfile.mkdtemp(prefix='test_f4_lst_pool_')
        try:
            yield
        finally:
            shutil.rmtree(TMP, ignore_errors=True)
CAT = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'snr']


def refuses(fn, *words):
    try:
        fn()
    except record.Refusal as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError(f'no refusal (wanted {words})')


# ---- a sub-LST search attempt whose fit is faked (the frames are placeholders) ------------------------------------
def make_attempt(name, n=42, on=2, bad_stat=None, dates=('2025-01-02T01',)):
    """An attempt with n catalogue rows per date, each date's on its own frame; the faked fit puts the first ``on``
    rows within 0.01 px of a pixel centre."""
    att = os.path.join(TMP, name)
    rr = os.path.join(att, 'transients', f'Run_{LABEL}')
    os.makedirs(rr)
    rows = [dict(cand_id=f'V1_15h_{dt}_36MHz_{i:04d}', lst='15h', date=dt, band='36MHz',
                 stokes='V', ra=f'{200.0 + 0.01 * i:.5f}', dec=f'{40.0 + 0.01 * i:.5f}', snr='-6.50')
            for dt in dates for i in range(n)]
    with open(os.path.join(rr, 'master_catalog.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=CAT)
        wr.writeheader()
        wr.writerows(rows)
    for rel in sorted({TS.frame_rel(LABEL, r) for r in rows}):
        os.makedirs(os.path.dirname(os.path.join(att, rel)), exist_ok=True)
        with open(os.path.join(att, rel), 'wb') as f:
            f.write(b'frame placeholder')
    fake = {'on': on, 'bad_stat': bad_stat}
    return att, rows, fake


def fake_fit_frame(fake):
    from exopipe.phase3.core.fitting import DET_COLS
    s = TS.cfg().search_sublst

    def _fit(job):
        root, rel, _cut, rows, _how = job
        sha = hashlib.sha1(open(os.path.join(root, rel), 'rb').read()).hexdigest()
        out = []
        for i, r in rows:
            o = dict.fromkeys(DET_COLS, '')
            o.update(pos_kind='template', pos_ra=r['ra'], pos_dec=r['dec'], peak_ra=r['ra'], peak_dec=r['dec'],
                     pos_stat_maj_arcsec='0.5', pos_stat_min_arcsec='0.4')
            if fake['bad_stat'] == i:
                o['pos_stat_maj_arcsec'] = 'nan'
            for col in s.FIT_BLANKED:
                o[col] = ''
            fpx = '0.0040' if i < fake['on'] else '0.3000'
            out.append((i, dict(cand_id=r['cand_id'], stokes=r['stokes'], frame=rel, frame_sha1=sha, fit_frac_px=fpx,
                                _cutout='', _check='equal', _in_frac=0.4, _floor='', **o)))
        return out
    return _fit


def run_sidecar(att, fake, out):
    keep = TS._fit_frame
    TS._fit_frame = fake_fit_frame(fake)
    try:
        return TS.fit_sidecar(att, LABEL, out, nproc=1, say=lambda m: None)
    finally:
        TS._fit_frame = keep


def test_unit_counts_not_refuses():
    att, rows, fake = make_attempt('unit_2of42')
    out = os.path.join(TMP, 'unit_2of42_out')
    p, js, summ = run_sidecar(att, fake, out)
    assert os.path.exists(p) and os.path.exists(js)
    assert summ['fitted_rows'] == 42 and summ['fitted_on_pixel_centre'] == 2 and summ['refused'] == [], summ
    with open(js) as f:
        on_disk = json.load(f)
    assert (on_disk['fitted_rows'], on_disk['fitted_on_pixel_centre']) == (42, 2)
    # the unit's content test (lib/search/tests.fitted, tier sublst) does not refuse the unit's on-centre count ...
    res = validate.run('detection_positions', p, tier='sublst', attempt=att)
    assert res and all(r['passed'] for r in res), res
    # ... while the deep tier keeps its own F4 (deep_fit_positions.py:146-150) on the same file
    res = validate.run('detection_positions', p, tier='deep', attempt=att)
    assert not all(r['passed'] for r in res) and any('pixel centre' in str(r['detail']) for r in res), res
    # F1-F3 still refuse at the unit (sidecar not written)
    att3, _r, fake3 = make_attempt('unit_f3', bad_stat=5)
    refuses(lambda: run_sidecar(att3, fake3, os.path.join(TMP, 'unit_f3_out')), 'F3', 'statistical error')
    assert not os.path.exists(os.path.join(TMP, 'unit_f3_out', 'fit_positions_summary.json'))
    print('unit: 2 of 42 on a pixel centre recorded, not refused; deep content test keeps F4; F3 still refuses')


def test_other_tiers_keep_f4():
    from exopipe.phase3.config import CFG
    att, _rows, fake = make_attempt('tier_other')
    p, _js, _summ = run_sidecar(att, fake, os.path.join(TMP, 'tier_other_out'))
    s = CFG.search_sublst
    assert not hasattr(CFG, 'search_testtier')
    # a tier other than deep and sub-LST, with the sub-LST tier's fit constants: its content test keeps F4
    CFG.search_testtier = types.SimpleNamespace(FIT_ON_CENTRE_PX=s.FIT_ON_CENTRE_PX,
                                                FIT_ON_CENTRE_MAX_FRAC=s.FIT_ON_CENTRE_MAX_FRAC,
                                                FIT_BLANKED=tuple(s.FIT_BLANKED))
    try:
        res = validate.run('detection_positions', p, tier='testtier', attempt=att)
    finally:
        delattr(CFG, 'search_testtier')
    assert not all(r['passed'] for r in res) and any('2 of 42 fitted rows' in str(r['detail']) for r in res), res
    res = validate.run('detection_positions', p, tier='sublst', attempt=att)       # the same file, sub-LST: passes
    assert res and all(r['passed'] for r in res), res
    print('content test: a tier other than deep and sub-LST keeps F4 (2 of 42 fails it); sub-LST passes the same file')


def test_sidecar_carries():
    # per-hour mode: night 2025-01-03T01 refitted (12 rows, 1 on a pixel centre), the 30 rows of 2025-01-02T01 carried
    # from the previous fit (2 on a pixel centre)
    from exopipe.phase3.core.fitting import DET_COLS
    new, old = '2025-01-03T01', '2025-01-02T01'
    att, rows, fake = make_attempt('carry_att', n=12, on=1, dates=(new,))
    os.makedirs(os.path.join(TMP, 'carry_prev'))
    carried = [dict(cand_id=f'V1_15h_{old}_36MHz_{i:04d}', lst='15h', date=old, band='36MHz', stokes='V',
                    ra=f'{210.0 + 0.01 * i:.5f}', dec=f'{41.0 + 0.01 * i:.5f}', snr='-6.50') for i in range(30)]
    with open(os.path.join(att, 'transients', f'Run_{LABEL}', 'master_catalog.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=CAT)       # the job's catalog: the night's rows and the earlier ones
        wr.writeheader()
        wr.writerows(rows + carried)
    s = TS.cfg().search_sublst
    prev = []
    for i, r in enumerate(carried):
        o = dict.fromkeys(DET_COLS, '')
        o.update(pos_kind='template', pos_ra=r['ra'], pos_dec=r['dec'], peak_ra=r['ra'], peak_dec=r['dec'],
                 pos_stat_maj_arcsec='0.5', pos_stat_min_arcsec='0.4')
        for col in s.FIT_BLANKED:
            o[col] = ''
        prev.append(dict(o, cand_id=r['cand_id'], frame=TS.frame_rel(LABEL, r), frame_sha1='0' * 40,
                         fit_frac_px='0.0030' if i in (4, 17) else '0.3000'))
    with open(os.path.join(TMP, 'carry_prev', 'fit_positions.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['cand_id'] + DET_COLS + TS.FIT_EXTRA)
        wr.writeheader()
        wr.writerows(prev)
    keep = TS._fit_frame
    TS._fit_frame = fake_fit_frame(fake)
    try:
        p, js, summ = TS.fit_sidecar(att, LABEL, att, prev_dir=os.path.join(TMP, 'carry_prev'), only_dates={new},
                                     nproc=1, say=lambda m: None)
    finally:
        TS._fit_frame = keep
    assert summ['refitted_dates'] == [new] and summ['rows'] == 42, summ
    assert (summ['fitted_rows'], summ['fitted_on_pixel_centre']) == (42, 3), summ      # 12 + 30 fitted, 1 + 2 on
    with open(js) as f:
        assert (json.load(f)['fitted_on_pixel_centre']) == 3
    with open(p, newline='') as f:
        kept = [r for r in csv.DictReader(f) if r['cand_id'].startswith(f'V1_15h_{old}')]
    assert len(kept) == 30 and sum(r['fit_frac_px'] == '0.0030' for r in kept) == 2
    # the unit as a job of the pool: its summary matches its catalog (42 rows), and 3 of 42 refuses
    refuses(lambda: CS.fit_on_centre_pool([att], 0.01, LABEL), '3 of 42 fitted rows of 1 search jobs')
    print('sidecar (per-hour): 30 carried + 12 refitted rows -> 42 fitted, 3 on a pixel centre; the pool refuses '
          '3 of 42')


# ---- the LST pool -------------------------------------------------------------------------------------------------
def set_catalog(d, n):
    """The job's transients/Run_<label>/master_catalog.csv with n rows (None: no catalog)."""
    p = os.path.join(d, 'transients', f'Run_{LABEL}', 'master_catalog.csv')
    if n is None:
        if os.path.exists(p):
            os.remove(p)
        return
    with open(p, 'w', newline='') as f:
        f.write('cand_id,snr\n' + ''.join(f'{os.path.basename(d)}_{i:05d},6.5\n' for i in range(n)))


def make_jobs(name, counts, ledger=True):
    """A search root with one job per (cell, on, fitted): a catalog of ``fitted`` rows and a fit summary counting them
    (rows = fitted_rows = fitted); on None = a job without a fit summary whose catalog holds ``fitted`` rows (None: no
    catalog, a search without a candidate); returns the root."""
    root = os.path.join(TMP, name)
    for cell, on, fitted in counts:
        d = os.path.join(root, cell)
        rr = os.path.join(d, 'transients', f'Run_{LABEL}')
        os.makedirs(rr)
        if ledger:
            with open(os.path.join(rr, 'v_deep_ledger.csv'), 'w') as f:
                f.write('cand_id\n')
        set_catalog(d, fitted)
        if on is not None:
            with open(os.path.join(d, 'fit_positions_summary.json'), 'w') as f:
                json.dump(dict(rows=fitted, fitted_rows=fitted, fitted_on_pixel_centre=on), f)
    return root


def jobs_of(root):
    return sorted(os.path.join(root, x) for x in os.listdir(root))


def test_pool_refuses():
    root = make_jobs('pool_excess', [('15h_36MHz_V', 2, 42), ('15h_41MHz_V', 1, 40), ('15h_46MHz_V', 0, 30)])
    e = refuses(lambda: CS.fit_on_centre_pool(jobs_of(root), 0.01, LABEL), 'S-G14', 'sublst_fit_positions.py F4',
                '3 of 112 fitted rows of 3 search jobs')
    assert 'REFUSED' in e
    # 3 of 112 is 2.7 per cent: refused at 1 per cent, not at 5 (the configured fraction is the one used)
    assert CS.fit_on_centre_pool(jobs_of(root), 0.05, LABEL)['on'] == 3
    print('pool: 3 of 112 refuses at the catalog step (S-G14, sublst_fit_positions.py F4)')


def test_pool_sums():
    one = make_jobs('pool_one', [('15h_36MHz_V', 1, 50)])
    two = make_jobs('pool_two', [('15h_36MHz_V', 1, 50), ('15h_41MHz_V', 1, 50)])
    r = CS.fit_on_centre_pool(jobs_of(one), 0.01, LABEL)            # one chance row never refuses
    assert (r['on'], r['fitted'], r['units']) == (1, 50, 1), r
    refuses(lambda: CS.fit_on_centre_pool(jobs_of(two), 0.01, LABEL), '2 of 100 fitted rows of 2 search jobs')
    # production's 15h pool: 6 of 4,007, with the refused unit (2 of 42) among the jobs
    prod = make_jobs('pool_15h', [('15h_36MHz_V', 2, 42), ('15h_41MHz_I', 3, 2000), ('15h_46MHz_I', 1, 1965)])
    r = CS.fit_on_centre_pool(jobs_of(prod), 0.01, LABEL)
    assert (r['on'], r['fitted'], r['units'], r['without'], r['uncovered_rows'], r['partial']) == (
        6, 4007, 3, {}, 0, False), r
    assert len(r['summaries']) == 3 and all(p.endswith('fit_positions_summary.json') for p in r['summaries'])
    print('pool: counts summed across units (1/50 + 1/50 refuses); 6 of 4,007 passes')


def test_pool_inputs():
    # (b) jobs without a summary: listed with their catalog rows, not in the pool; the pool is partial, not refused
    root = make_jobs('pool_without', [('15h_36MHz_V', 1, 42), ('15h_41MHz_V', None, 12), ('15h_Red_V', None, None)])
    r = CS.fit_on_centre_pool(jobs_of(root), 0.01, LABEL)
    assert (r['on'], r['fitted'], r['units']) == (1, 42, 1), r
    assert (r['without'], r['uncovered_rows'], r['partial']) == ({'15h_41MHz_V': 12, '15h_Red_V': 0}, 12, True), r
    assert ('2 jobs without a fit summary (12 catalog rows not in the pool: a PARTIAL pool): 15h_41MHz_V (12 rows), '
            '15h_Red_V (0 rows)') in r['detail'], r['detail']
    big = make_jobs('pool_without_big', [('15h_36MHz_V', 0, 40), ('15h_36MHz_I', None, 5000)])
    r = CS.fit_on_centre_pool(jobs_of(big), 0.01, LABEL)             # 5,000 rows uncovered: recorded, not refused
    assert (r['uncovered_rows'], r['partial'], r['units']) == (5000, True, 1), r
    empty = make_jobs('pool_without_empty', [('15h_36MHz_V', 0, 40), ('15h_Red_V', None, None)])
    r = CS.fit_on_centre_pool(jobs_of(empty), 0.01, LABEL)           # no rows uncovered: the pool is whole
    assert (r['without'], r['uncovered_rows'], r['partial']) == ({'15h_Red_V': 0}, 0, False), r
    assert '(0 catalog rows not in the pool)' in r['detail'] and 'PARTIAL' not in r['detail'], r['detail']
    # (a) a summary whose 'rows' is not the job's current catalog row count: stale, REFUSED (even a passing pool)
    for i, (now, words) in enumerate(((50, 'holds 50'), (41, 'holds 41'), (None, 'holds 0'))):
        d = make_jobs(f'pool_stale{i}', [('15h_36MHz_V', 0, 42), ('15h_41MHz_V', 0, 30)])
        set_catalog(os.path.join(d, '15h_36MHz_V'), now)
        refuses(lambda: CS.fit_on_centre_pool(jobs_of(d), 0.01, LABEL), 'S-G14 F4 at the LST pool',
                'counts 42 catalog rows (its "rows")', words, 'stale fit summary', 'REFUSED')
    d = make_jobs('pool_fresh', [('15h_36MHz_V', 0, 42)])
    set_catalog(os.path.join(d, '15h_36MHz_V'), 42)                  # rewritten with the same row count: not stale
    assert CS.fit_on_centre_pool(jobs_of(d), 0.01, LABEL)['fitted'] == 42
    # malformed summaries
    nint = 'are not integers'
    for i, (bad, why) in enumerate((({'fitted_rows': 42, 'rows': 42}, 'unreadable (KeyError'),
                                    ({'fitted_rows': 42, 'fitted_on_pixel_centre': 0}, 'unreadable (KeyError'),
                                    ('not a dict', 'unreadable (TypeError'),
                                    ({'fitted_rows': 42, 'fitted_on_pixel_centre': '2', 'rows': 42}, nint),
                                    ({'fitted_rows': 4, 'fitted_on_pixel_centre': 5, 'rows': 42}, nint),
                                    ({'fitted_rows': 43, 'fitted_on_pixel_centre': 0, 'rows': 42}, nint),
                                    ({'fitted_rows': 42, 'fitted_on_pixel_centre': -1, 'rows': 42}, nint),
                                    ({'fitted_rows': 42.0, 'fitted_on_pixel_centre': 0, 'rows': 42}, nint),
                                    ({'fitted_rows': 42, 'fitted_on_pixel_centre': 0, 'rows': 42.0}, nint),
                                    ({'fitted_rows': 42, 'fitted_on_pixel_centre': True, 'rows': 42}, nint))):
        d = make_jobs(f'pool_bad{i}', [('15h_36MHz_V', 0, 42)])
        with open(os.path.join(d, '15h_36MHz_V', 'fit_positions_summary.json'), 'w') as f:
            json.dump(bad, f)
        refuses(lambda: CS.fit_on_centre_pool(jobs_of(d), 0.01, LABEL), 'S-G14 F4 at the LST pool', why)
    d = make_jobs('pool_unreadable', [('15h_36MHz_V', 0, 42)])
    with open(os.path.join(d, '15h_36MHz_V', 'fit_positions_summary.json'), 'w') as f:
        f.write('{not json')
    refuses(lambda: CS.fit_on_centre_pool(jobs_of(d), 0.01, LABEL), 'unreadable')
    print('pool: a job without a summary is listed with its catalog rows (partial pool, not refused); a stale summary '
          '(rows != the catalog) and malformed summaries refuse')


# ---- the catalog's fitpos stage -----------------------------------------------------------------------------------
class _Stop(Exception):
    pass


def _ctx(jobs_src, src, dry=False):
    U = os.path.join(TMP, f'U_{len(os.listdir(TMP))}')
    os.makedirs(U)
    said = []
    # night None: the search jobs' pool runs before the module's call (stubbed) in either pass; the night pass's call
    # (the wrapper, then the pool of fit records) is tests/test_f4_night_pool.py's
    o = types.SimpleNamespace(U=U, src=src, jobs_src=jobs_src, lst='15h', label=LABEL, dry=dry, night=None,
                              py={'default': 'python3'}, c=types.SimpleNamespace(ELEV_FLOOR_DEG=20.0),
                              clv=TMP, ops=TMP, opsc=lambda n: os.path.join(TMP, n), env=lambda: {},
                              log=types.SimpleNamespace(say=said.append, path=os.path.join(U, 'catalogs.log')))
    o.search_jobs = lambda: CS.Ctx.search_jobs(o)
    st = types.SimpleNamespace(inputs=[], notes=[], meta={})
    s = types.SimpleNamespace(inp=st.inputs.append, code=lambda *a: None,
                              u=types.SimpleNamespace(meta=st.meta, note=st.notes.append))
    return o, s, st, said


def run_stage(o, s):
    keep = CS.call
    CS.call = lambda *a, **k: (_ for _ in ()).throw(_Stop())      # the module itself is not run here
    try:
        plan = []
        CS.st_fitpos(o, s, plan)
        return plan
    finally:
        CS.call = keep


def reach(o, s):
    try:
        run_stage(o, s)
    except _Stop:
        return
    raise AssertionError('the stage did not reach the module')


def test_st_fitpos():
    # night pass: the night view holds one clean job; the LST's jobs (jobs_src) hold 3 of 112 -> refused, before the
    # module
    full = make_jobs('stage_full', [('15h_36MHz_V', 2, 42), ('15h_41MHz_V', 1, 40), ('15h_46MHz_V', 0, 30)])
    view = make_jobs('stage_view', [('15h_46MHz_V', 0, 30)])
    o, s, st, _said = _ctx(full, view)
    refuses(lambda: run_stage(o, s), 'S-G14', '3 of 112')
    assert st.meta == {} and st.inputs == []
    # an unledgered directory is not a search job (Ctx.search_jobs), and another LST's jobs are not pooled
    full2 = make_jobs('stage_pass', [('15h_36MHz_V', 2, 42), ('15h_41MHz_I', 3, 2000), ('15h_46MHz_I', 1, 1965),
                                     ('16h_36MHz_V', 9, 40)])
    os.makedirs(os.path.join(full2, '15h_51MHz_V'))                  # no ledger: not a completed job
    with open(os.path.join(full2, '15h_51MHz_V', 'fit_positions_summary.json'), 'w') as f:
        json.dump(dict(rows=10, fitted_rows=10, fitted_on_pixel_centre=10), f)
    o, s, st, said = _ctx(full2, view)
    reach(o, s)
    assert st.meta['f4_lst_pool'] == {'on': 6, 'fitted': 4007, 'units': 3, 'without': {}, 'uncovered_rows': 0,
                                      'partial': False}, st.meta
    assert sorted(x for x in st.inputs if x.endswith('.json')) == sorted(
        os.path.join(full2, c, 'fit_positions_summary.json')
        for c in ('15h_36MHz_V', '15h_41MHz_I', '15h_46MHz_I')), st.inputs
    assert any('6 of 4007 fitted rows of 3 search jobs' in n for n in st.notes), st.notes
    assert any('6 of 4007' in x for x in said), said
    # a job without a fit summary (its catalog: 7 rows): the pool is recorded as partial in the meta and the note
    part = make_jobs('stage_partial', [('15h_36MHz_V', 2, 42), ('15h_41MHz_I', 3, 2000), ('15h_46MHz_I', 1, 1965),
                                       ('15h_Red_V', None, 7)])
    o, s, st, _said = _ctx(part, view)
    reach(o, s)
    assert st.meta['f4_lst_pool'] == {'on': 6, 'fitted': 4007, 'units': 3, 'without': {'15h_Red_V': 7},
                                      'uncovered_rows': 7, 'partial': True}, st.meta
    assert any('(7 catalog rows not in the pool: a PARTIAL pool): 15h_Red_V (7 rows)' in n for n in st.notes), st.notes
    # the threshold is the catalog step's (catalog_fitpos.ON_CENTRE_MAX_FRAC), not the search's
    from exopipe.phase3.config import CFG
    keep = CFG.catalog_fitpos.ON_CENTRE_MAX_FRAC, CFG.search_sublst.FIT_ON_CENTRE_MAX_FRAC
    try:
        CFG.catalog_fitpos.ON_CENTRE_MAX_FRAC, CFG.search_sublst.FIT_ON_CENTRE_MAX_FRAC = 0.05, 0.01
        o, s, st, _said = _ctx(full, view)
        reach(o, s)                                                     # 3 of 112 at 5 per cent: passes
        assert st.meta['f4_lst_pool']['on'] == 3, st.meta
        CFG.catalog_fitpos.ON_CENTRE_MAX_FRAC, CFG.search_sublst.FIT_ON_CENTRE_MAX_FRAC = 0.01, 0.05
        o, s, st, _said = _ctx(full, view)
        refuses(lambda: run_stage(o, s), '3 of 112', 'at most 1 per cent')
    finally:
        CFG.catalog_fitpos.ON_CENTRE_MAX_FRAC, CFG.search_sublst.FIT_ON_CENTRE_MAX_FRAC = keep
    # the dry form plans the pool test and reads nothing
    o, s, st, _said = _ctx(full, view, dry=True)
    plan = run_stage(o, s)
    assert any('F4 at the LST pool' in p and full in p for p in plan), plan
    assert st.meta == {} and st.inputs == []
    print('stage: the LST pool (jobs_src) refuses before the module; a passing pool is recorded; dry plans only')


TESTS = [test_unit_counts_not_refuses, test_other_tiers_keep_f4, test_sidecar_carries, test_pool_refuses,
         test_pool_sums, test_pool_inputs, test_st_fitpos]


def main():
    global TMP
    TMP = tempfile.mkdtemp(prefix='test_f4_lst_pool_')
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f'PASS  {t.__name__}', flush=True)
            except Exception as e:                 # noqa: BLE001
                failed += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
