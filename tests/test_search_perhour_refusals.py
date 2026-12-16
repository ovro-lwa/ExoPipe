"""Per-hour refusals of the deep search with a named reason (a deep append, included_dates; batch unchanged but for (c)).

R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2), "Approved.": frozen statistics from earlier nights judge a new night. A thin
population is the recorded outcome - the skip the whole-cell search made, counted under fallbacks.SEARCH_GATE_SKIP_PERHOUR_FALLBACK
(R-BEAM-GATE-FIVE-NIGHT-FLOOR-WAIVED-THIN-CELLS-SEARCHED, Gregg 2026-09-11 "Waive the floor. I want a complete Masters set."); a
frozen value that is MISSING refuses.

Checks: (a) the skip key, its ruling, default and parity value, and the engine's cell-median gates passing the per-hour flag;
(b) the V sanity gate's recorded population (gate_population 'v_sanity'): written by a whole-cell search, thin told from missing
by frozen_v_sanity (no row, an 'applied' row without a frame_noise.csv median, another factor or minimum, an inconsistent row
refuse; 'below-minimum' is returned), read before the gate's try (a refusal is never caught), the content test; (c) the wideband
member mirror: a searched member night without the value a running gate judges it by is refused in that Stokes, a gate below its
minimum judges nobody, 18 MHz and a member the image does not hold are not judged, a record without unmeasured adds nothing.
(d) the append's carry: the base attempt's current refusal tag is read before the append writes any row; the rows of that tag
in the files an append writes for its own nights only (sanity_V, daytime, extraction_I/V, wbmember) are written again under the
append's tag for the nights the gates admit and the append does not list - before the first return after the gates - every other
field unchanged (a source-extraction row keeps its UTC time); the newest-tag reading (p3s3_merge.py _cur_refusals) then holds the
base's rows of those nights beside the append's own; the engine's block is executed on a synthetic record.
(e) the wideband member verdict (the engine's block, executed): an append judges its own nights only (R-GREGG-20261112-PER-HOUR-
STEPS-SIX-RULINGS (1)), a whole-cell search every night; an admitted night's images are looked for in the Science dir of its
admission's image (admitted_sci_dir), not refused as 'not found' for want of a weights.csv row (10h 2026-12-12, 2026-12-15).
(f) the input-provenance gate (the engine's block, executed): an append judges its own nights only (the same ruling (1)); the
base's stale_input rows of the earlier nights it still lists are written again under the append's tag and those nights leave the
list, an earlier night the base admitted is not judged again (23h Full I/V 2026-12-12: 2025-09-06, searched by the base, refused
by the own-frequency rule of 2026-12-11, refused the cell at verify, 2026-12-16); a whole-cell search judges every night, and
so does an append whose run dir holds no base records (a frame-only rebuild's fresh attempt).
Real data (read only, the production co-add root; skipped without it): on three wideband cells the per-hour record and verdict
(every present night searched) equal the whole-cell ones, unmeasured nights included (one rule on both paths, DECISION-20261114-
PR27-WIDEBAND-UNMEASURED-MEMBER-NIGHT-ONE-RULE-BOTH-PATHS), and the refusals for an unmeasured member night are exactly those
nights; the census of unmeasured present member nights over every subband cell is printed; every admitted night of a wideband
cell has both its images found in the Science dir of its admission's image, the I image the admission's own.
Run: python tests/test_search_perhour_refusals.py
"""
import csv
import glob
import os
import re
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

from exopipe.phase3.core import env as ENV                          # noqa: E402
ENV.legacy()
from exopipe.phase3.config import CFG                               # noqa: E402
from exopipe.phase3.lib.search import gate_population as GP         # noqa: E402
from exopipe.phase3.lib.search import wideband_admission as W       # noqa: E402

T = '/tmp/exopipe3_tests_perhour_refusals'
FAILS, N = [], [0]
P = dict(ratio=2.0, tier_min=5, sanity_x_both=10.0, sanity_x_i=3.0, sanity_min=5, beam_ratio=1.5, beam_min=5)
KP = 'fallbacks.SEARCH_GATE_SKIP_PERHOUR_FALLBACK'


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({detail})'))
    if not ok:
        FAILS.append(name)


def _refuses(f):
    try:
        f()
        return 'no refusal'
    except RuntimeError as e:
        return str(e)


def _src():
    return open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_search.py')).read()


def test_skip_key():
    from exopipe.phase3.core import fallback
    ids = CFG.ruled(KP) or ()
    ids = (ids,) if isinstance(ids, str) else tuple(ids)
    par = open(os.path.join(REPO, 'exopipe', 'phase3', 'parity', 'production_20261013.cfg')).read()
    check('(a) fallbacks.SEARCH_GATE_SKIP_PERHOUR_FALLBACK: a fallback key, default fallback, ruled by the beam-floor waiver, set to '
          'fallback in the parity file', KP in fallback.all_keys() and CFG.get(KP) == 'fallback'
          and 'R-BEAM-GATE-FIVE-NIGHT-FLOOR-WAIVED-THIN-CELLS-SEARCHED' in ids
          and re.search(rf"^{re.escape(KP)} = 'fallback'$", par, re.M) is not None, (CFG.get(KP), ids))
    src = _src()
    check('(a) the per-hour flag is a deep append only; the I sanity, search-tier and V sanity gates pass it, the frozen beam '
          'and V skips count under it; the whole-cell expressions are unchanged',
          "_ph = cadence == 'deep' and bool(included_dates)" in src
          and "Stokes I sanity gate, nights with a qa3 rms', perhour=_ph)" in src
          and "with a stage-1 rms', count=_st in stokes, perhour=_ph)" in src
          and "count=bool(resid_V), perhour=_ph)" in src
          and "f'frozen population', perhour=True)" in src
          and "f'attempt\\'s recorded V population', perhour=True)" in src
          and "_ok_v = _enough(len(_vf), SANITY_MIN_NIGHTS," in src
          and "_vmed = _vb if _vb is not None else _vf[len(_vf) // 2]" in src
          and src.count("fallback.site('fallbacks.SEARCH_GATE_SKIP_PERHOUR_FALLBACK'") == 1
          and 'recorded no V noise-rule median - the gate is skipped' not in src)


def test_v_sanity_record():
    d = os.path.join(T, 'v')
    os.makedirs(d)
    nights = [f'2025-01-{i:02d}' for i in range(1, 8)]
    from exopipe.phase3.lib.search import deep_search as DS
    x, mn = DS.SANITY_I_X, DS.SANITY_MIN_NIGHTS        # what the engine records and reads with
    miss = _refuses(lambda: GP.frozen_v_sanity(d, '10h', 'Blue', x, mn))
    GP.append(d, [GP.row('10h', 'Blue', 'v_sanity', nights[:3], None, x, mn, 'below-minimum', 'search', '20261101T000000')])
    GP.append(d, [GP.row('10h', 'Green', 'v_sanity', nights, 0.012, x, mn, 'applied', 'search', '20261101T000000')])
    GP.append(d, [GP.row('10h', 'Red', 'v_sanity', nights, None, x, mn, 'below-minimum', 'search', '20261101T000000')])
    thin = GP.frozen_v_sanity(d, '10h', 'Blue', x, mn)
    check('(b) the thin outcome is a recorded value: below-minimum with its n is returned; no row refuses (thin cannot be told '
          'from missing)', thin['outcome'] == 'below-minimum' and thin['n'] == 3 and thin['median'] is None
          and 'cannot be told from a missing value' in miss and 'REFUSING' in miss, (thin, miss))
    check('(b) an applied row (the base should carry the frame_noise.csv median), a below-minimum row with n at the minimum, '
          'another factor and another minimum refuse',
          'inconsistent' in _refuses(lambda: GP.frozen_v_sanity(d, '10h', 'Green', x, mn))
          and 'inconsistent' in _refuses(lambda: GP.frozen_v_sanity(d, '10h', 'Red', x, mn))
          and 'REFUSING' in _refuses(lambda: GP.frozen_v_sanity(d, '10h', 'Blue', x + 1, mn))
          and 'REFUSING' in _refuses(lambda: GP.frozen_v_sanity(d, '10h', 'Blue', x, mn + 1)))
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.search import tests as _st      # noqa: F401 (registers the content tests)
    one = os.path.join(T, 'v1')
    os.makedirs(one)
    GP.append(one, [GP.row('10h', 'Blue', 'beam', nights, 0.25, 1.5, 5, 'applied', 'search', 't'),
                    GP.row('10h', 'Blue', 'v_sanity', nights[:3], None, x, mn, 'below-minimum', 'search', 't')])
    bad = os.path.join(T, 'v2')
    os.makedirs(bad)
    GP.append(bad, [GP.row('10h', 'Blue', 'v_sanity', nights[:3], 0.01, x, mn, 'applied', 'search', 't')])
    r1 = validate.run('gate_population', os.path.join(one, GP.FILE), cell='10h_Blue')
    r2 = validate.run('gate_population', os.path.join(bad, GP.FILE), cell='10h_Blue')
    check('(b) content test gate_population: passes a beam and a v_sanity row; fails a v_sanity row applied below its minimum',
          r1 and all(z['passed'] for z in r1) and r2 and not all(z['passed'] for z in r2), (r1, r2))
    src = _src()
    i_b0 = src.find("_vb0 = _RR.base_vsanmed(run_root) if (_b02 and included_dates) else None")
    i_read = src.find('_vfz = _GP.frozen_v_sanity(run_root, lst, scope, SANITY_I_X, SANITY_MIN_NIGHTS)')
    i_try = src.find('    try:\n', i_read)
    i_vr = src.find('        _vr = {}\n', i_read)
    i_row = src.find("_vsrow = _GP.row(lst, scope, 'v_sanity', _vfn, _vf[len(_vf) // 2] if _ok_v else None,", i_vr)
    i_exc = src.find("fallback.site('fallbacks.SEARCH_SANITY_FALLBACK', f'{lst} {scope}: the V sanity gate could not run", i_row)
    i_wr = src.find('    else:', i_exc)
    check('(b) the engine: an append reads its base\'s V median ONCE and, without one, the base\'s V row, both BEFORE the gate\'s '
          'try (a refusal is never caught); a whole-cell deep search with a V search builds the row inside the gate (median '
          '_vf[len // 2] when applied, the recorded below-minimum otherwise) and writes it AFTER the try, only when the gate ran '
          'to its end (a write failure never drops the gate\'s refusals)', 0 < i_b0 < i_read < i_try < i_vr < i_row < i_exc < i_wr
          and "if _b02 and included_dates and resid_V and _vb0 is None:" in src and "_vb = _vb0" in src
          and "if cadence in ('deep', '10min') and not included_dates and resid_V:" in src   # the 10-minute cadence records it too
          and src.find('_GP.append(run_root, [_vsrow])', i_wr) == src.find('_GP.append(run_root, [_vsrow])') > i_wr
          and src.count('_RR.base_vsanmed(run_root)') == 1, (i_b0, i_read, i_try, i_vr, i_row, i_exc, i_wr))


def _rows():
    days = [f'2025-01-{i:02d}' for i in range(1, 8)]
    w = [dict(date=x, qa3_rms_mjy='' if x == days[5] else str(10.0 + i)) for i, x in enumerate(days)]
    p = [dict(date=x, i_rms_mjy=str(5.0 + i), v_rms_mjy='nan' if x == days[4] else str(3.0 + i)) for i, x in enumerate(days)]
    adm = {'2025-02-01': dict(qa3_rms_mjy='12', stage2_i_rms_mjy='6', stage2_v_rms_mjy='')}
    return days, w, p, adm


def test_wideband_synthetic():
    days, w, p, adm = _rows()
    un = W.unmeasured_nights(w, p, adm, [days[0], days[4], days[5], '2025-02-01'], P)
    check('(c) unmeasured: a night without qa3 (both Stokes), without a V stage-1 rms (V), an admitted night without its '
          'admissions.csv stage-2 V rms (V); a measured night none',
          sorted(un) == [days[4], days[5], '2025-02-01'] and sorted(un[days[5]]) == ['I', 'V'] and list(un[days[4]]) == ['V']
          and list(un['2025-02-01']) == ['V'] and 'weights.csv' in un[days[5]]['I'][0]
          and 'residuals_provisional.csv' in un[days[4]]['V'][0] and 'admissions.csv' in un['2025-02-01']['V'][0], un)
    thin = W.unmeasured_nights(w[:4], p[:4], {}, [days[0], days[3]], P)
    check('(c) a gate below its minimum judges nobody: no night is unmeasured by it', thin == {}, thin)
    rec = dict(present=set(days) | {'2025-02-01'}, both={}, i_only={}, v_only={}, tier={'I': {}, 'V': {}})
    recs = {'59MHz': dict(rec, unmeasured=un), '18MHz': dict(rec, unmeasured=un), '64MHz': dict(rec, unmeasured=un),
            '55MHz': dict(rec)}
    img = {n: {'I': ({'59MHz', '18MHz', '55MHz'}, []), 'V': ({'59MHz', '18MHz', '55MHz'}, [])} for n in days + ['2025-02-01']}
    ref = W.refusals('11h', 'Green', days + ['2025-02-01'], recs, img)
    who = {k: sorted({m for m, _ in v}) for k, v in ref.items()}
    check('(c) refusals(): the unmeasured night is refused in that Stokes by its member, with the named reason; 18 MHz and a '
          'member the image does not hold (64 MHz) are not judged; a record without unmeasured (55 MHz) adds nothing',
          who == {(days[4], 'V'): ['59MHz'], (days[5], 'I'): ['59MHz'], (days[5], 'V'): ['59MHz'], ('2025-02-01', 'V'): ['59MHz']}
          and all(r.startswith('member night unmeasured') for v in ref.values() for _, r in v), ref)


CARRIED = ('sanity_V', 'daytime', 'extraction_I', 'extraction_V', 'wbmember')


def _current(rd, cell):
    """{gate: rows} of the record as the merge reads it (p3s3_merge.py _cur_refusals): the newest tag's rows, drop-patch rows kept."""
    t = GP.newest_search_tag(rd, cell)
    out = {}
    for f in sorted(glob.glob(os.path.join(rd, f'{cell}_*_excluded.csv'))):
        g = os.path.basename(f)[len(cell) + 1:-len('_excluded.csv')]
        out[g] = [r for r in csv.reader(open(f, newline='')) if r and (GP.refusal_tag(g, r) == t or GP.refusal_tag(g, r).endswith('stdrop'))]
    return out


def _carry_block(src):
    """The engine's carry block (run_deep_cell), dedented: from its `if included_dates and _base_tag:` to the ZERO-flows check."""
    i = src.index('    if included_dates and _base_tag:')
    j = src.index("    if len(dates) == 0:\n        raise RuntimeError(f'{lst} {scope}: ZERO flows", i)
    return '\n'.join(ln[4:] for ln in src[i:j].splitlines()) + '\n'


def test_append_carry():
    lst, scope = '05h', '78MHz'
    cell = f'{lst}_{scope}'
    rd = os.path.join(T, 'carry', 'refusals')
    os.makedirs(rd)
    old, base, drop, app = '20261020T000000', '20261101T000000', '20261025T000000stdrop', '20261113T090000'
    n1, n2, n3, n4, n5 = '2025-01-01', '2025-01-02', '2025-01-03', '2025-01-04', '2025-01-05'

    def w(g, rows, mode='w'):
        with open(os.path.join(rd, f'{cell}_{g}_excluded.csv'), mode, newline='') as fh:
            csv.writer(fh, lineterminator='\n').writerows(rows)
    w('sanity_V', [[lst, scope, n3, '90.0', '8.0', old], [lst, scope, n1, '95.0', '8.1', base],
                   [lst, scope, n2, '96.0', '8.1', base], [lst, scope, n4, '97.0', '8.1', base],
                   [lst, scope, n5, '98.0', '8.1', base]])
    w('daytime', [[lst, scope, n1, 'V', 'Sun up (elevation 3.1 deg, min -6), twilight', base]])
    w('extraction_I', [[lst, scope, n2, 'I', 'source extraction failed: no beam', base, '2026-11-01T00:00:05Z']])
    w('searchtier', [[lst, scope, n3, 'V', '9.0', '4.0', 'ratio2xmedian', drop]])
    w('beam', [[lst, scope, n5, '1.80', '1.5', base]])
    w('wbmember', [[lst, scope, n1, 'I', '23MHz', 'search tier (I stage-1 rms 9.0 > 4.0 mJy)', base],
                   [lst, scope, n4, 'V', '27MHz', 'beam gate (area 1.60 x the median)', base]])
    before = _current(rd, cell)
    bt = GP.newest_search_tag(rd, cell)
    check('(d) the base tag: the newest over every refusal file of the cell (an older search and a drop patch aside; a source-'
          'extraction row\'s tag is its sixth field)', bt == base, bt)
    w('beam', [[lst, scope, n5, '1.80', '1.5', app]], 'a')          # the append's gates re-list the whole cell first
    w('wbmember', [[lst, scope, n4, 'I', '23MHz', 'search tier (I stage-1 rms 9.9 > 4.0 mJy)', app]], 'a')   # and its own verdict
    late = _refuses(lambda: GP.carried_refusals(rd, cell, 'sanity_V', lambda k: True, app))
    check('(d) read once the append has written a row, the newest tag is its own and the carry refuses (why the engine reads the '
          'base tag first)', 'not older' in late, late)
    src = _src()
    said = []
    ns = dict(included_dates=[n4], _base_tag=bt, dates=[n1, n2, n3, n4], _GP=GP, _refdir=rd, lst=lst, scope=scope,
              _attempt=app, csv=csv, print=lambda *a, **k: said.append(' '.join(map(str, a))))
    exec(_carry_block(src), ns)                                     # n5: refused by the gates now; n4: the append's own night
    w('sanity_V', [[lst, scope, n4, '99.0', '8.1', app]], 'a')      # the append's own verdict on its night, after the narrowing
    cur = _current(rd, cell)
    want = {'sanity_V': [r[:-1] + [app] for r in before['sanity_V'] if r[2] in (n1, n2)] + [[lst, scope, n4, '99.0', '8.1', app]],
            'daytime': [r[:-1] + [app] for r in before['daytime']],
            'extraction_I': [r[:5] + [app] + r[6:] for r in before['extraction_I']],
            'searchtier': before['searchtier'], 'beam': [[lst, scope, n5, '1.80', '1.5', app]],
            'wbmember': [[lst, scope, n4, 'I', '23MHz', 'search tier (I stage-1 rms 9.9 > 4.0 mJy)', app]]
            + [r[:-1] + [app] for r in before['wbmember'] if r[2] == n1]}
    check('(d) after the append the newest-tag reading holds the base\'s sanity_V, daytime, source-extraction and wideband member '
          'rows of the nights it does not list and the gates admit, every field but the tag unchanged (the extraction row keeps '
          'its UTC time), beside its own row; not the night it lists, the night the gates refuse now, the older search\'s row; '
          'the drop patch\'s row stays', cur == want and len(said) == 4, (cur, said))
    shutil.rmtree(os.path.join(T, 'carry'))
    os.makedirs(rd)
    bt0 = GP.newest_search_tag(rd, cell)                            # read as the engine reads it: before the append's first row
    w('beam', [[lst, scope, n5, '1.80', '1.5', app]])
    ns.update(_base_tag=bt0, dates=[n1, n4])
    exec(_carry_block(src), ns)
    check('(d) a base without a refusal row has no base tag and carries nothing',
          bt0 is None and sorted(os.listdir(rd)) == [f'{cell}_beam_excluded.csv'], (bt0, os.listdir(rd)))
    # the engine's order (run_deep_cell): the base tag is read before the first refusal row is written; the carry comes before the
    # first return after the gates; every refusal file written after the carry is one it carries; the 10-minute search-tier carry
    # is given the same base tag
    r0 = src.index('def run_deep_cell(')
    i_bt = src.index("_base_tag = _GP.newest_search_tag(_refdir, f'{lst}_{scope}') if included_dates else None", r0)
    i_w = src.index("_refdir}/", src.index('_refusal_columns(_refdir)', r0) + 30)
    i_c = src.index('    if included_dates and _base_tag:', r0)
    rets = [src.index(t, r0) for t in ("ZERO flows — REFUSING", "P3-POLICY-SKIP only {len(dates)} flows",
                                       "INCREMENTAL - nothing admitted")]
    after = set(re.findall(r"_refdir\}/\{lst\}_\{scope\}_([A-Za-z_{}]+?)_excluded\.csv", src[src.index("ZERO flows — REFUSING", i_c):]))
    after = {g.replace('{st}', s) for g in after for s in ('I', 'V')} if after else set()
    check('(d) the engine: the base tag is read before the first refusal row, the carry before the first return after the '
          'gates, every refusal file written after the carry is a carried one, the 10-minute search-tier carry passes the base tag',
          i_bt < i_w < i_c < min(rets) and after and after <= set(CARRIED)
          and "_attempt, base_tag=_base_tag) if _base_tag else []" in src, (i_bt, i_w, i_c, rets, sorted(after)))


def _wb_block(src):
    """The engine's wideband member verdict (run_deep_cell), dedented: from the admitted nights' Science dirs to the I refusals."""
    i = src.index('        _admr = dict(_adm)')
    j = src.index('        _wbI = {d for d in dates', i)
    return '\n'.join(ln[8:] for ln in src[i:j].splitlines()) + '\n'


def test_wbmember_append():
    """(e) the wideband member verdict of an append judges its own nights only (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (1));
    an admitted night's images are looked for in the Science dir of its admission's image."""
    rows = {'ok': {'image': '/p2/10h/2026-12-12/Science_1/Red/I/deep/Red_I_deep_Taper_Robust-0.75_dewarped_x.fits'},
            'scope': {'image': '/p2/10h/2026-12-12/Science_1/Green/I/deep/Green_I_deep_x.fits'},
            'stokes': {'image': '/p2/10h/2026-12-12/Science_1/Red/V/deep/Red_V_deep_x.fits'},
            'flat': {'image': 'Red_I_deep_x.fits'}, 'blank': {'image': ''}, 'none': {}}
    got = {k: W.admitted_sci_dir(r, 'Red') for k, r in rows.items()}
    check('(e) admitted_sci_dir: <sci_dir>/<scope>/I/deep/<file> gives sci_dir; another scope or Stokes, a bare name, a blank or '
          'missing image give \'\'', got == {'ok': '/p2/10h/2026-12-12/Science_1', 'scope': '', 'stokes': '', 'flat': '',
                                         'blank': '', 'none': ''}, got)
    n1, n2, n3 = '2025-01-10', '2025-04-22', '2026-12-12'
    seen = []

    def img(lst, scope, sci_dir, night, ex18=None):
        seen.append(night)
        if not sci_dir:
            return {st: (None, ['wideband %s image not found' % st]) for st in ('I', 'V')}
        return {st: ({'59MHz'}, []) for st in ('I', 'V')}

    class WB:
        image_findings = staticmethod(img)
        refusals = staticmethod(W.refusals)
        admitted_sci_dir = staticmethod(W.admitted_sci_dir)
    rec = dict(present={n1, n2, n3}, both={n2: ['beam gate (area 1.58 x the median)']}, i_only={}, v_only={},
               tier={'I': {n1: (986.2, 984.0)}, 'V': {}})
    blk = _wb_block(_src())
    out = {}
    for name, ph, inc in (('whole', False, None), ('append', True, [n3])):
        seen.clear()
        ns = dict(_adm={n3: rows['ok']}, _adm_bad={}, base='', _sci={n1: '/p2/a', n2: '/p2/b'}, dates=[n1, n2, n3],
                  included_dates=inc, _ph=ph,
                  _kd=lambda d: d, _WBA=WB, _recs={'59MHz': rec}, lst='10h', scope='Red', _excl=set())
        exec(blk, ns)
        out[name] = (sorted(ns['_wbr']), sorted(seen), ns['_sci'].get(n3))
    check('(e) whole cell: every night judged (the member refuses 2025-01-10 in I, 2025-04-22 in both); the admitted night\'s '
          'Science dir comes from its admission\'s image, its images are found and it passes',
          out['whole'] == ([(n1, 'I'), (n2, 'I'), (n2, 'V')], [n1, n2, n3], '/p2/10h/2026-12-12/Science_1'), out['whole'])
    check('(e) append: only its own night is judged (no verdict on 2025-01-10 or 2025-04-22, their images not read); it passes',
          out['append'] == ([], [n3], '/p2/10h/2026-12-12/Science_1'), out['append'])
    ns = dict(_adm={n3: rows['scope']}, _adm_bad={}, base='', _sci={}, dates=[n3], included_dates=[n3], _ph=True,
              _kd=lambda d: d, _WBA=WB, _recs={'59MHz': rec}, lst='10h', scope='Red', _excl=set())
    exec(blk, ns)
    check('(e) an admitted night whose image path is not the scope\'s alignment image: not found, refused in both Stokes',
          sorted(ns['_wbr']) == [(n3, 'I'), (n3, 'V')], ns['_wbr'])
    from exopipe.phase3.lib.masters import admit as AM
    asked, keep = [], AM.admitted_rows
    AM.admitted_rows = lambda b: asked.append(b) or {n3: rows['ok'], '2026-12-13': rows['ok']}
    try:
        ns = dict(_adm={}, _adm_bad={n3: 'admitted night: I product without the admission\'s cards'}, base='/cells/10h_Red',
                  _sci={}, dates=[n3], included_dates=[n3], _ph=True, _kd=lambda d: d, _WBA=WB, _recs={'59MHz': rec},
                  lst='10h', scope='Red', _excl=set())
        exec(blk, ns)
    finally:
        AM.admitted_rows = keep
    check('(e) an admitted night the search refuses (E15): its Science dir from its admissions.csv row too (its wideband '
          'verdict is its images\', not \'not found\'); an admitted row the search does not name is not taken',
          asked == ['/cells/10h_Red'] and ns['_sci'] == {n3: '/p2/10h/2026-12-12/Science_1'} and ns['_wbr'] == {},
          (asked, ns['_sci'], ns['_wbr']))


def _stale_block(src):
    """The engine's input-provenance gate (run_deep_cell), dedented: from its co-add constituents to the gate's except."""
    i = src.index("        _cons = {str(x).split()[-1] for x in hdr0.get('HISTORY', [])")
    j = src.index("    except Exception as _e:\n        raise RuntimeError(f'{lst} {scope}: input-provenance gate could not run", i)
    return '\n'.join(ln[8:] for ln in src[i:j].splitlines()) + '\n'


def test_stale_input_append():
    """(f) the input-provenance gate of an append judges its own nights only; the base's refusals of earlier nights are carried."""
    from exopipe.phase3.core.products import OwnFrequencyRefused
    lst, scope = '23h', 'Full'
    cell = f'{lst}_{scope}'
    root = os.path.join(T, 'stale')
    rd, base, ebase = os.path.join(root, 'refusals'), os.path.join(root, 'cell'), os.path.join(root, 'tree')
    for d_ in (rd, os.path.join(base, 'coadd_final'), os.path.join(ebase, 'subtracted')):
        os.makedirs(d_)
    bt, app = '20261110T053056', '20261216T010000'
    n1, n2, n3, n4 = '2025-08-09', '2025-09-06', '2025-10-29', '2026-12-12'
    with open(os.path.join(base, 'coadd_final', 'weights.csv'), 'w') as fh:
        fh.write('date,weight\n' + ''.join(f'{d},1\n' for d in (n1, n2, n3)))
    for d in (n1, n2, n4):                                          # n3: its products gone since the base searched it
        for st in ('I', 'V'):
            open(os.path.join(ebase, 'subtracted', f'{d}_{st}_sub_{scope}.fits'), 'w').close()
    why2 = 'I product own frequency: copies of its own Phase-2 source disagree (RESTFRQ)'
    with open(os.path.join(rd, f'{cell}_stale_input_excluded.csv'), 'w') as fh:
        fh.write(f'{lst},{scope},{n2},"{why2}",{bt}\n')

    class F:
        @staticmethod
        def getheader(sp):
            if not os.path.exists(sp):
                raise OSError(sp)
            return {'BMAJ': 0.5, 'BMIN': 0.4}

    def freq(sp, h, eb, d, sc, st, cad, what):
        if d == n2:                                                 # the rule of 2026-12-11 refuses n2's own frequency now
            raise OwnFrequencyRefused(f'{what}: copies of its own Phase-2 source disagree (RESTFRQ)')
        return 5.7e7
    blk = _stale_block(_src())
    run_root = os.path.join(root, 'run')                            # the run dir: a searched attempt's copy holds its ledgers
    os.makedirs(run_root)
    open(os.path.join(run_root, 'v_deep_images.csv'), 'w').close()
    out = {}
    for name, inc in (('whole', None), ('append', [n4]), ('fresh', [n4]), ('no-rows', [n4])):
        if name == 'fresh':                                         # a frame-only rebuild's fresh attempt: no base records
            os.remove(os.path.join(run_root, 'v_deep_images.csv'))
        if name == 'no-rows':                                       # a searched base that refused no night at any gate
            open(os.path.join(run_root, 'v_deep_ledger.csv'), 'w').close()
            os.rename(os.path.join(rd, f'{cell}_stale_input_excluded.csv'), os.path.join(root, 'stale.csv'))
            open(os.path.join(rd, f'{cell}_stale_input_excluded.csv'), 'w').close()
        said = []
        ns = dict(hdr0={'HISTORY': []}, base=base, ebase=ebase, csv=csv, os=os, fits=F, _residual_frequency=freq,
                  _same_state_refused_v=lambda b: set(), _ADS=type('A', (), {'same_state_v': staticmethod(lambda a: set())}),
                  _adm={n4: {}}, _adm_bad={}, _nm10={}, _kd=lambda d: d, cadence='deep', _nofreq=[], _refdir=rd, lst=lst,
                  scope=scope,                                      # n4: the hour's night, admitted (admissions.csv)
                  _attempt=app if inc else '20261216T000000', dates=[n1, n2, n3, n4], included_dates=inc, _GP=GP,
                  _base_tag=GP.newest_search_tag(rd, cell) if inc and name != 'fresh' else None, run_root=run_root,
                  print=lambda *a, **k: said.append(' '.join(map(str, a))))
        before = open(os.path.join(rd, f'{cell}_stale_input_excluded.csv')).read()
        exec(blk, ns)
        after = open(os.path.join(rd, f'{cell}_stale_input_excluded.csv')).read()
        with open(os.path.join(rd, f'{cell}_stale_input_excluded.csv'), 'w') as fh:
            fh.write(before)
        rows = [r for r in csv.reader(after[len(before):].splitlines()) if r]
        out[name] = (ns['dates'], sorted((r[2], r[-1]) for r in rows), rows)
    check('(f) whole cell: every night judged - 2025-09-06 refused by its own frequency now, 2025-10-29 (products gone) refused, '
          'the others searched', out['whole'][0] == [n1, n4]
          and out['whole'][1] == [(n2, '20261216T000000'), (n3, '20261216T000000')], out['whole'][:2])
    check('(f) append: its own night judged and searched; the base\'s refusal of 2025-09-06 carried under the append\'s tag, every '
          'other field unchanged, and that night leaves the list; 2025-10-29 (admitted by the base) not judged again and kept',
          out['append'][0] == [n1, n3, n4] and out['append'][2] == [[lst, scope, n2, why2, app]], out['append'])
    check('(f) an append in a fresh run dir (no base ledgers, no base tag: the frame-only rebuild) judges every night, as '
          'before - nothing is carried, 2025-09-06 and 2025-10-29 refused under its tag', out['fresh'][0] == [n1, n4]
          and out['fresh'][1] == [(n2, app), (n3, app)], out['fresh'][:2])
    check('(f) an append onto a searched base that refused no night (its ledgers, no refusal row: no base tag) judges its '
          'own night only and carries nothing', out['no-rows'][0] == [n1, n2, n3, n4] and out['no-rows'][1] == [],
          out['no-rows'][:2])
    shutil.rmtree(root)


def _real_cells():
    root = CFG.paths.COADD_SB_ROOT
    return root if os.path.isdir(os.path.join(root, '11h_59MHz')) else None


def test_wideband_real():
    root = _real_cells()
    if root is None:
        print('SKIP  real data: no production co-add root')
        return
    from exopipe.common.phase2_config import SUBBAND_BANDS
    from exopipe.phase3.lib.masters import night_image_gate as NG, epoch_gate as EG, coadd as C
    from exopipe.phase3.lib.search import admitted as ADS
    excl = C.load_exclusions()
    rd = dict(night_failed=NG.failed_dates, epoch_failed=EG.failed_dates, same_state_v=lambda c: set(),
              excluded=lambda l, m, n: C.is_excluded(l, m, n, excl), beam_area=W.beam_area)
    tot_un, tot_n = 0, 0
    for lst, scope in (('11h', 'Green'), ('16h', 'Red'), ('10h', 'Blue')):
        recs_b, recs_p = {}, {}
        for m in W.members(scope, SUBBAND_BANDS):
            cd = os.path.join(root, f'{lst}_{m}')
            adm = ADS.nights(cd, m, 'deep')
            recs_b[m] = W.member_record(cd, m, lst, P, rd, admitted=adm)
            recs_p[m] = W.member_record(cd, m, lst, P, rd, admitted=adm, perhour=recs_b[m]['present'])
        same = all(recs_p[m] == recs_b[m] for m in recs_b)   # one rule: the whole-cell record holds the unmeasured nights too
        nights = sorted(set().union(*(r['present'] for r in recs_b.values())))
        img = {n: {st: (set(recs_b), []) for st in ('I', 'V')} for n in nights}   # every member held: the records alone decide
        ref_b = W.refusals(lst, scope, nights, recs_b, img)
        ref_p = W.refusals(lst, scope, nights, recs_p, img)
        added = {(n, st, m) for (n, st), v in ref_b.items() for m, r in v if r.startswith('member night unmeasured')}
        want = {(n, st, m) for m, r in recs_b.items() if m != W.EXCEPTION
                for n, d in (r.get('unmeasured') or {}).items() for st in d}
        tot_un += len({(n, st) for n, st, _ in added})
        tot_n += 2 * len(nights)
        check(f'real {lst} {scope} (read only): the per-hour member records and verdict equal the whole-cell ones, unmeasured '
              f'nights included; the refusals for an unmeasured member night are exactly those nights ({len(added)} of them, '
              f'{len(nights)} nights)', same and ref_p == ref_b and added == want,
              (same, sorted(set(ref_p) ^ set(ref_b))[:4], sorted(added ^ want)[:4]))
    print(f'      real: {tot_un} of {tot_n} night-Stokes of the three cells refused (both paths) for an unmeasured member night')
    # under fallbacks.SEARCH_SANITY_FALLBACK 'fallback' the member's own search searches an unmeasured epoch, counted: the
    # mirror admits it and counts the same site (review of pull request 27, finding 3)
    from exopipe.phase3.core import fallback as FB
    lst, scope = '10h', 'Blue'                     # (before PR 62's F1 fix it named 20 member night-Stokes, all refused anyway)
    pol, counted = FB.policy, []
    site = FB.site
    FB.policy = lambda k: 'fallback'
    FB.site = lambda k, detail, n=1: counted.append((k, n))
    try:
        recs_f = {}
        for m in W.members(scope, SUBBAND_BANDS):
            cd = os.path.join(root, f'{lst}_{m}')
            adm = ADS.nights(cd, m, 'deep')
            b = W.member_record(cd, m, lst, P, rd, admitted=adm)
            recs_f[m] = (b, W.member_record(cd, m, lst, P, rd, admitted=adm, perhour=b['present']))
    finally:
        FB.policy, FB.site = pol, site
    check(f"real {lst} {scope} under SEARCH_SANITY_FALLBACK 'fallback': no member night is refused for being unmeasured on "
          f"either path; the site is counted alike on both paths ({len(counted)} counts; a count's n: test_search_wbmember)",
          len(counted) % 2 == 0 and all(not b_['unmeasured'] and not p_['unmeasured'] for b_, p_ in recs_f.values())
          and all(k == W.UNMEASURED_KEY for k, _n in counted), counted)
    # the engine's own naming (deep_search._unmeasured_searched) on the same gate results: only epochs the member searches in that
    # Stokes (not refused by a gate, with that Stokes' product) - the mirror names exactly those, and under 'fallback' counts the
    # site with the engine's n per Stokes (review of PR 62, F1: before, a night refused anyway was named and counted)
    from exopipe.phase3.lib.search import deep_search as DS
    eng, mir, n_eng = {}, {}, 0
    for m, (b, _p) in recs_f.items():
        cd = os.path.join(root, f'{lst}_{m}')
        rec = W.member_record(cd, m, lst, P, rd, admitted=ADS.nights(cd, m, 'deep'))
        adm = ADS.nights(cd, m, 'deep')[0]
        raw = W.unmeasured_nights(list(csv.DictReader(open(os.path.join(cd, 'coadd_final', 'weights.csv')))),
                                  list(csv.DictReader(open(os.path.join(cd, 'residuals_provisional.csv')))), adm,
                                  sorted(rec['present']), P)
        skip = {st: set(rec['i_only' if st == 'I' else 'v_only']) | set(rec['tier'].get(st, {})) for st in ('I', 'V')}
        resid = {st: {d for d in rec['present'] if os.path.exists(os.path.join(cd, 'subtracted', f'{d}_{st}_sub_{m}.fits'))}
                 for st in ('I', 'V')}
        unm_qa3 = {d for d, by in raw.items() if any('qa3' in r for rs in by.values() for r in rs)}
        unm_tier = {(d, st) for d, by in raw.items() for st, rs in by.items() if any('stage-1' in r for r in rs)}
        e = DS._unmeasured_searched(sorted(set(rec['present']) - set(rec['both'])), skip, resid, unm_qa3, unm_tier)
        eng[m] = {st: ds for st, ds in e.items() if ds}
        mir[m] = {st: sorted(d for d, by in rec['unmeasured'].items() if st in by) for st in ('I', 'V')}
        mir[m] = {st: ds for st, ds in mir[m].items() if ds}
        n_eng += sum(len(ds) for ds in eng[m].values())
    n_mir = sum(n for _k, n in counted) // 2                       # both paths count
    check(f"real {lst} {scope}: the mirror names exactly the epochs the member engine names as searched unmeasured, per member "
          f"and Stokes; under 'fallback' its site counts n = the engine's ({n_mir} = {n_eng} epoch-Stokes)",
          eng == mir and n_mir == n_eng, (n_mir, n_eng, {m: (eng[m], mir[m]) for m in eng if eng[m] != mir[m]}))
    # census over every subband cell: present member nights an append would refuse for a value the member's tables miss
    from exopipe.phase3.core import cells as CC
    subs = sorted({m for g in ('Red', 'Green', 'Blue') for m in SUBBAND_BANDS[g]})
    cnt, cells_with, n_present = {}, [], 0
    for lst in sorted({c.split('_', 1)[0] for c in CC.all_cells()}):
        for m in subs:
            cd = os.path.join(root, f'{lst}_{m}')
            wp, pp = os.path.join(cd, 'coadd_final', 'weights.csv'), os.path.join(cd, 'residuals_provisional.csv')
            if not (os.path.exists(wp) and os.path.exists(pp)):
                continue
            adm = ADS.nights(cd, m, 'deep')[0]
            prod = {os.path.basename(x)[:10] for x in glob.glob(os.path.join(cd, 'subtracted', f'*_I_sub_{m}.fits'))}
            present = sorted(prod | set(adm))
            n_present += len(present)
            un = W.unmeasured_nights(list(csv.DictReader(open(wp))), list(csv.DictReader(open(pp))), adm, present, P)
            for n, d in un.items():
                for st, rs in d.items():
                    for r in rs:
                        k = re.sub(r'no (I|V) stage-1', 'no <S> stage-1', r)
                        cnt[(k, st)] = cnt.get((k, st), 0) + 1
            if un:
                cells_with.append(f'{lst}_{m}')
    print(f'      census: {n_present} present member nights in the subband cells; unmeasured (reason, Stokes): '
          f'{sorted(cnt.items())}; cells: {cells_with[:12]}{" ..." if len(cells_with) > 12 else ""} ({len(cells_with)})')
    check('real census ran over the subband cells', n_present > 0, n_present)
    # the admitted nights of the wideband cells: their Science dirs from their admissions' images, their images found there
    n_adm, n_rows, bad = 0, 0, []
    for cd in sorted(glob.glob(os.path.join(root, '*_Red')) + glob.glob(os.path.join(root, '*_Green'))
                     + glob.glob(os.path.join(root, '*_Blue')) + glob.glob(os.path.join(root, '*_Full'))):
        lst, scope = os.path.basename(cd).split('_', 1)
        ap = os.path.join(cd, 'coadd_final', 'admissions.csv')
        if not os.path.exists(ap):
            continue
        n_rows += sum(1 for r in csv.DictReader(open(ap)) if r.get('verdict') == 'admitted')
        for n, r in ADS.nights(cd, scope, 'deep')[0].items():
            n_adm += 1
            sd = W.admitted_sci_dir(r, scope)
            f = W.image_findings(lst, scope, sd, n)
            if not sd or any(f[st][0] is None for st in ('I', 'V')) or \
                    C.find_wideband_alignment_image(sd, scope, lst, n) != r['image']:
                bad.append((os.path.basename(cd), n, sd, f))
    print(f'      admitted wideband nights: {n_adm} ({n_rows} admissions.csv rows admitted); without their images found: '
          f'{len(bad)}')
    check('real: the wideband cells\' admitted nights are read (some are when admissions.csv admits any)',
          n_adm > 0 or n_rows == 0, (n_adm, n_rows))
    check(f'real: every admitted night of a wideband cell ({n_adm}) has its Science dir from its admission\'s image, both its '
          f'images found there, and the I image found is the admission\'s', not bad, bad[:3])


def main():
    shutil.rmtree(T, ignore_errors=True)
    os.makedirs(T)
    try:
        test_skip_key()
        test_v_sanity_record()
        test_wideband_synthetic()
        test_append_carry()
        test_wbmember_append()
        test_stale_input_append()
        test_wideband_real()
    finally:
        shutil.rmtree(T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
