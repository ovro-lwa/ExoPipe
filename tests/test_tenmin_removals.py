"""The 10-minute swap's served-removals gate (lib/serve/tenmin_removals.py) and the cumulative merge's per-LST re-judging
gate (lib/catalog/wraps/sublst_rejudge_per_lst.py, sublst_build.merge_call / scripts.run_through):

  1. the match: the same detection under the same cand_id, or renamed and moved within the band's radius, is KEPT (its
     source keeps its members); two candidates within the radius REFUSE; a band without a radius REFUSES; the second
     pass over the rows both sides left unmatched (served catalog position within the radius, or within 2 pixels of the
     band's master grid): one to one, never a row the first pass took, two candidates REFUSE (the refactor chat
     2026-12-22); the record lookups admit the same way;
  2. the gate: an unchanged version passes; a lost row, source or queue entry refuses without an approval and passes with
     one; a stale approval refuses; an incomplete served version refuses; an absent U is a first publish;
  3. the removal's reason from the records (elevation, deep omission, conformance, search-tier, envelope, row-line,
     measurement, another search veto, unexplained, not re-detected) and the reason check of a ruling of
     APPROVALS_REASON_CHECKED_TENMIN (row, source, queue); the new search's own horizon mask (search_v.zenith_elevation_deg
     at the frame's search_v.frame_mid_time, the frame the served frame_times.csv names) equal to make_masks' own value
     to 1e-6 deg (synthetic; and the real rows V1_14h_2025-05-07T01_32MHz_0040 24.9317 deg and
     V1_19h_2025-04-14T00_41MHz_0000 24.9986 deg when the files are present), and its refusals;
  4. the switch: serve --tier sublst's switch_stage seals only through the gate (refused: U unchanged, the build back;
     approved: switched), and the dry form (removals_describe) says which;
  5. the committed approvals files (run SLSTB, one ruling each, pinned) and the match radii;
  6. the per-LST runner: its gates, its census of production's drop and merge (synthetic and, when present, the real
     files), a merge run through it (each LST's gate, the module value restored), its refusals; scripts.run_through;
  7. the build's deep-omission record (BuildOmission: the named table, its copy and pin, the verdicts, the dropped
     detections), served_view.tier_rules under it (a deep-refused cell passes only on KEEP; the real 11h Red 2024-12-23
     epochgate and 08h 18 MHz 2025-01-02 searchtier cells), and the gate's approvals by the deep-omission rule (OMIT cell,
     wideband member, the counts per LST, band and Stokes in the report and the switch's record).

Run: python3 tests/test_tenmin_removals.py, or pytest. Scratch under tempfile.gettempdir() (TMPDIR)."""
import contextlib
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TMP = os.path.join(tempfile.gettempdir(), 'exopipe3_tests_tenmin_removals')

from exopipe.phase3.config import CFG                            # noqa: E402
from exopipe.phase3.core.record import Refusal                   # noqa: E402
from exopipe.phase3.lib.serve import served_removals as SR       # noqa: E402
from exopipe.phase3.lib.serve import tenmin_removals as TR       # noqa: E402

RUNNER = os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'catalog', 'wraps', 'sublst_rejudge_per_lst.py')
RAD = {'23MHz': 14.06, '32MHz': 10.6}
R0, RE = 'R-TEST-PLAIN', 'R-TEST-ELEV'      # an unchecked ruling; a ruling checked by 'elevation'
CHECKED = {RE: 'elevation'}
MC_COLS = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'snr', 'peak_ra', 'peak_dec']
A, B2, LOST, IK = ('V1_13h_2025-04-01T01_23MHz_0001', 'V1_13h_2025-04-01T01_23MHz_0002', 'V1_13h_2025-04-01T02_23MHz_0000',
                   'I1_13h_2025-04-01T01_23MHz_0003')


def load_runner():
    import importlib.util
    spec = importlib.util.spec_from_file_location('sublst_rejudge_per_lst_test', RUNNER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def write_csv(path, cols, rows, header=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        if header:
            w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, '') for c in cols] if isinstance(r, dict) else r)


def mc_row(cid, ra, dec, snr='7.0'):
    p = cid.split('_')
    return dict(cand_id=cid, lst=p[1], date=p[2], band=p[3], stokes=p[0][0], ra=ra + 0.001, dec=dec, snr=snr, peak_ra=ra,
                peak_dec=dec)


# the new search's horizon mask in the tests: every window frame's MJD-MID is T_HIGH unless FRAME_MJD names its image
T_HIGH = 60766.104167      # MJD, 2025-04-01T02:30 UTC: every test position (RA 100-125 deg, Dec 10-31 deg) above 60 deg
T_LOW = 60766.375          # MJD, 2025-04-01T09:00 UTC: (110, 20) at 7.1 deg, below the 25 deg floor
FRAME_MJD = {}             # {frame image: MJD-MID}; a test sets and clears its own
FT_COLS = ['stokes', 'lst', 'band', 'date', 'date_obs', 'date_end', 'image']
GRID_PX = 4.0              # the test master grid: 4 pixels per degree of RA and of Dec (15 arcmin pixels)


def frame_image(d, r):
    return f'{d}/frames/{r["date"]}_{r["stokes"]}_sub_{r["band"]}.fits'


FRAME_WCS = dict(NAXIS=2, NAXIS1=36000, NAXIS2=9000, CTYPE1='RA---CAR', CTYPE2='DEC--CAR', CRVAL1=0.0, CRVAL2=0.0,
                 CRPIX1=1.0, CRPIX2=1.0, CDELT1=0.01, CDELT2=0.01, CUNIT1='deg', CUNIT2='deg')   # 0.01 deg pixels, Dec >= 0


def frame_header(image):
    """The test Evidence's frame header: its MJD-MID and a plate carree grid (FRAME_WCS)."""
    from astropy.io import fits
    h = fits.Header(FRAME_WCS)
    h['MJD-MID'] = FRAME_MJD.get(image, T_HIGH)
    return h


def grid(L, band):
    """The test Evidence's master grid: (ras, decs) -> [(x, y)], GRID_PX pixels per degree."""
    return lambda ras, decs: [(float(r) * GRID_PX, float(x) * GRID_PX) for r, x in zip(ras, decs)]


def evidence(d, jobs='jobs', **k):
    """The Evidence of the world ``d``: its LST runs d/lst_<L>, its search jobs d/<jobs>/<L>_<band>_<S>, the test grid and
    frame headers (``k`` overrides)."""
    return TR.Evidence(lambda L: f'{d}/lst_{L}', lambda L, b, S_: f'{d}/{jobs}/{L}_{b}_{S_}',
                       **dict(dict(grid=grid, frame_header=frame_header), **k))


def make_run(d, rows, sources, queues):
    """A 10-minute run: master_catalog.csv / selected_all.csv of ``rows``; frame_times.csv of their windows;
    ``sources`` {(cat dir, band, source_id): [cand_ids]}; ``queues`` {queue file: [page ids]}."""
    write_csv(f'{d}/master_catalog.csv', MC_COLS, rows)
    fr = {(str(r['stokes']), r['lst'], r['band'], r['date']): r for r in rows}
    write_csv(f'{d}/frame_times.csv', FT_COLS, [dict(stokes=k[0], lst=k[1], band=k[2], date=k[3], date_obs='',
                                                     date_end='', image=frame_image(d, r)) for k, r in sorted(fr.items())])
    write_csv(f'{d}/selected_all.csv', ['cand_id'], [{'cand_id': r['cand_id']} for r in rows])
    for sub in ('source_catalogs_V', 'source_catalogs_I'):
        os.makedirs(f'{d}/{sub}', exist_ok=True)
    by = {}
    for (sub, band, sid), mem in sources.items():
        by.setdefault((sub, band), []).append((sid, mem))
    for (sub, band), xs in by.items():
        write_csv(f'{d}/{sub}/{band}_sources_survivors.csv', ['source_id', 'identity_id'],
                  [{'source_id': s, 'identity_id': s} for s, _ in xs])
        write_csv(f'{d}/{sub}/{band}_source_members.csv', ['source_id', 'band', 'cand_id'],
                  [{'source_id': s, 'band': band, 'cand_id': c} for s, m in xs for c in m])
    for q, ids in queues.items():
        write(f'{d}/judgements/{q}', '# selection\n' + ''.join(i + '\n' for i in ids))
    return d


def served_world(d):
    return make_run(d, [mc_row(A, 100.0, 30.0), mc_row(B2, 101.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(IK, 120.0, 10.0)],
                    {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'J0644+3000'): [B2],
                     ('source_catalogs_V', '23MHz', 'J0720+2000'): [LOST],
                     ('source_catalogs_V_multi', '23MHz', 'J0720+2000'): [LOST],      # the multi pages' catalog
                     ('source_catalogs_I', '23MHz', 'J0800+1000'): [IK]},
                    {'queue_p3s3_V.txt': ['J0640+3000_13h_2025-04-01T01_23MHz', 'J0720+2000_13h_2025-04-01T02_23MHz'],
                     'queue_p3s3_V_multi.txt': ['J0720+2000_13h_2025-04-01T02_23MHz'],
                     'queue_p3s3_I.txt': ['J0800+1000_13h_2025-04-01T01_23MHz']})


def new_world(d, keep_lost=False, extra=(), queue_v=None):
    """The new version: A kept, B2 renamed to _0005 and moved 2 arcmin, IK kept; LOST gone unless ``keep_lost``."""
    b5 = 'V1_13h_2025-04-01T01_23MHz_0005'
    rows = [mc_row(A, 100.0, 30.0), mc_row(b5, 101.0 + 2 / 60 / 0.866, 30.0), mc_row(IK, 120.0, 10.0)] + list(extra)
    src = {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'J0644+3000'): [b5],
           ('source_catalogs_I', '23MHz', 'J0800+1000'): [IK]}
    qv, qm = ['J0640+3000_13h_2025-04-01T01_23MHz'], []
    if keep_lost:
        rows.append(mc_row('V1_13h_2025-04-01T02_23MHz_0009', 110.0, 20.0))
        src[('source_catalogs_V', '23MHz', 'J0720+2000')] = ['V1_13h_2025-04-01T02_23MHz_0009']
        src[('source_catalogs_V_multi', '23MHz', 'J0720+2000')] = ['V1_13h_2025-04-01T02_23MHz_0009']
        qv.append('J0720+2000_13h_2025-04-01T02_23MHz')
        qm.append('J0720+2000_13h_2025-04-01T02_23MHz')
    return make_run(d, rows, src, {'queue_p3s3_V.txt': qv if queue_v is None else queue_v, 'queue_p3s3_V_multi.txt': qm,
                                   'queue_p3s3_I.txt': ['J0800+1000_13h_2025-04-01T01_23MHz']})


def refuses(fn, *a, **k):
    try:
        fn(*a, **k)
    except Refusal as e:
        return str(e)
    except SystemExit as e:
        return f'SystemExit {e.code}'
    return None


@contextlib.contextmanager
def patch(*triples):
    old = [(o, n, getattr(o, n)) for o, n, _ in triples]
    try:
        for o, n, v in triples:
            setattr(o, n, v)
        yield
    finally:
        for o, n, v in reversed(old):
            setattr(o, n, v)


def fresh(name):
    d = os.path.join(TMP, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def gate_in(d, entries, served=None, checked=None, ev=None):
    """TR.gate on the world of ``d`` (served at d/Run_SLSTB, a plain legacy directory), the deep root = d."""
    U = f'{d}/Run_SLSTB'
    with patch((SR, 'deep_root', lambda: d)):
        return TR.gate(U, served or U, entries, 'SLSTB', checked=checked if checked is not None else {}, radius=RAD,
                       evidence=ev or evidence(d))


def run_gate(d, entries, new, **k):
    g = gate_in(d, entries, **k)
    with patch((SR, 'deep_root', lambda: d)):
        try:
            return g(new), g.lines
        except Refusal as e:
            return str(e), g.lines


# ---- 1. the match ------------------------------------------------------------------------------------------------------
def test_match():
    d = fresh('match')
    S, N = served_world(f'{d}/Run_SLSTB'), new_world(f'{d}/new')
    m = TR.match(TR.catalog_rows(S), TR.catalog_rows(N), RAD)
    assert m['map'] == {A: A, 'V1_13h_2025-04-01T01_23MHz_0005': B2, IK: IK} and not m['ambiguous'], m
    assert [x[:2] for x in m['renamed']] == [(B2, 'V1_13h_2025-04-01T01_23MHz_0005')] and len(m['moved']) == 1 \
        and 1.9 < m['moved'][0][2] < 2.1, m
    # the renamed detection's source keeps its member (translated), so nothing of it is lost
    st = TR.translate(SR.read_state(N, layout=TR.LAYOUT), m['map'])
    assert st['sources'][('V', '23MHz', 'J0644+3000')]['members'] == frozenset([B2]), st['sources']
    assert all(c in st['rows']['master_catalog.csv'] for c in (A, B2, IK)), st['rows']
    # an unmatched new row keeps its cand_id under 'new:'; a row of another band, window or Stokes never matches
    other = mc_row('V1_13h_2025-04-01T01_32MHz_0000', 100.0, 30.0)
    m2 = TR.match(TR.catalog_rows(S), {**TR.catalog_rows(N), other['cand_id']: TR.catalog_rows(
        make_run(f'{d}/o', [other], {}, {}))[other['cand_id']]}, RAD)
    assert other['cand_id'] not in m2['map'], m2['map']
    assert TR.translate({'rows': {'master_catalog.csv': {'X'}}, 'sources': {}}, {})['rows']['master_catalog.csv'] == {'new:X'}
    # two candidates within the radius of one served row: AMBIGUOUS
    amb = [mc_row(A, 100.0, 30.0), mc_row('V1_13h_2025-04-01T01_23MHz_0007', 101.02, 30.0),
           mc_row('V1_13h_2025-04-01T01_23MHz_0008', 100.98, 30.0), mc_row(IK, 120.0, 10.0)]
    m3 = TR.match(TR.catalog_rows(S), TR.catalog_rows(make_run(f'{d}/amb', amb, {}, {})), RAD)
    assert m3['ambiguous'] and m3['ambiguous'][0][0] == B2, m3
    # the same cand_id beyond the radius is not the same detection
    far = [dict(mc_row(A, 100.0, 30.0), peak_ra=100.0, peak_dec=31.0)]
    m4 = TR.match(TR.catalog_rows(S), TR.catalog_rows(make_run(f'{d}/far', far, {}, {})), RAD)
    assert A not in m4['map'].values(), m4
    # a band without a radius, and a row without a finite position, REFUSE
    assert 'has no match radius' in refuses(TR.match, TR.catalog_rows(S), TR.catalog_rows(N), {'32MHz': 1.0})
    bad = make_run(f'{d}/bad', [dict(mc_row(A, 100.0, 30.0), peak_ra='nan')], {}, {})
    assert 'no finite position' in refuses(TR.catalog_rows, bad)
    write_csv(f'{d}/nocol/master_catalog.csv', ['cand_id', 'lst'], [])
    assert 'has no column' in refuses(TR.catalog_rows, f'{d}/nocol')
    assert TR.radii({'23MHz': '14.06'}) == {'23MHz': 14.06} and 'no match radius' in refuses(TR.radii, {})


# ---- 2. the gate -------------------------------------------------------------------------------------------------------
def test_gate():
    d = fresh('gate')
    served_world(f'{d}/Run_SLSTB')
    same = new_world(f'{d}/same', keep_lost=True)
    ok, lines = run_gate(d, (), same)
    assert ok[0] is True and '0 rows, 0 sources and 0 queue entries no longer served' in ok[1] \
        and '2 rows renamed or moved' in ok[1], ok
    N = new_world(f'{d}/new')
    why, lines = run_gate(d, (), N)
    assert why.startswith('served_removals_approved: the version') and 'without an approved entry' in why \
        and LOST in why and 'V/23MHz:J0720+2000' in why and 'V_multi/23MHz:J0720+2000' in why, why
    # the row alone approved: the source and its queue entry still refuse
    why, _ = run_gate(d, (('SLSTB', LOST, R0),), N)
    assert 'without an approved entry' in why and 'V/23MHz:J0720+2000' in why, why
    why, _ = run_gate(d, (('SLSTB', LOST, R0), ('SLSTB', 'V/23MHz:J0720+2000', R0)), N)
    assert 'without an approved entry' in why and 'V_multi/23MHz:J0720+2000' in why, why     # the multi pages' source
    APP = (('SLSTB', LOST, R0), ('SLSTB', 'V/23MHz:J0720+2000', R0), ('SLSTB', 'V_multi/23MHz:J0720+2000', R0))
    ok, lines = run_gate(d, APP, N)
    assert ok[0] is True and '1 rows, 2 sources and 2 queue entries no longer served, each approved' in ok[1], ok
    assert any('reason ' + LOST in x for x in lines) and any(x.startswith('matched: ') for x in lines), lines
    # a stale approval (names nothing served) refuses; another run's approval is ignored (it must name a run of the root)
    os.makedirs(f'{d}/Run_P3SX')
    why, _ = run_gate(d, APP + (('SLSTB', 'V1_none', R0),), N)
    assert 'approval names nothing served' in why and 'V1_none' in why, why
    ok, _ = run_gate(d, APP + (('P3SX', 'V1_none', R0),), N)
    assert ok[0] is True, ok
    # an ambiguous match refuses even when nothing is lost
    amb = make_run(f'{d}/amb', [mc_row(A, 100.0, 30.0), mc_row('V1_13h_2025-04-01T01_23MHz_0007', 101.02, 30.0),
                                mc_row('V1_13h_2025-04-01T01_23MHz_0008', 100.98, 30.0), mc_row(IK, 120.0, 10.0),
                                mc_row('V1_13h_2025-04-01T02_23MHz_0009', 110.0, 20.0)], {}, {})
    why, _ = run_gate(d, (), amb)
    assert 'ambiguously' in why and 'AMBIGUOUS: served ' + B2 in why, why
    # the served side: incomplete -> refused; U absent -> a first publish (passes, nothing compared)
    os.remove(f'{d}/Run_SLSTB/selected_all.csv')
    why, _ = run_gate(d, (), same)
    assert 'holds no selected_all.csv' in why, why
    e = fresh('gate_absent')
    with patch((SR, 'deep_root', lambda: e)):
        g2 = TR.gate(f'{e}/Run_SLSTB', None, (), 'SLSTB', checked={}, radius=RAD)
        assert g2(same)[0] is True and 'first publish' in g2(same)[1]


# ---- 3. the reasons and the reason check -------------------------------------------------------------------------------
def reasons_world(d):
    """Served rows lost in windows T03..T13, each with one record (T03 also with a ledger veto: the elevation record wins)."""
    W = lambda k: f'V1_13h_2025-04-01T{k:02d}_23MHz_0000'
    rows = [mc_row(W(k), 100.0 + k, 30.0, snr='6.5') for k in range(3, 14)]
    S = make_run(f'{d}/Run_SLSTB', rows + [mc_row(A, 100.0, 30.0)],
                 {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'JX'): [W(3)]}, {})
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0)], {('source_catalogs_V', '23MHz', 'J0640+3000'): [A]}, {})
    L = f'{d}/lst_13h'
    write_csv(f'{L}/master_catalog_elevation_floor_fitted.csv', MC_COLS + ['window_elevation_deg'],
              [dict(mc_row('V1_13h_2025-04-01T03_23MHz_0004', 103.05, 30.0), window_elevation_deg='24.9')])
    write_csv(f'{L}/master_catalog.csv', MC_COLS, [mc_row('V1_13h_2025-04-01T04_23MHz_0002', 104.02, 30.0)])
    write_csv(f'{N}/deep_omission_dropped.csv', ['kind', 'lst', 'stokes', 'view', 'source_id', 'band', 'cand_id', 'night',
                                                'why', 'detail'],
              [dict(kind='member', lst='13h', stokes='V', view='main', source_id='JY', band='23MHz',
                    cand_id='V1_13h_2025-04-01T04_23MHz_0002', night='2025-04-01', why='omitted', detail='')])
    write_csv(f'{L}/rejected.csv', ['veto', 'cell', 'subband', 'stokes', 'tier', 'ts', 'ra_deg', 'dec_deg', 'snr',
                                    'pos_err_arcsec', 'cand_id', 'detail'],
              [dict(veto='per-band table: parent', cell='13h_23MHz', subband='23MHz', stokes='V', ra_deg=105.01,
                    dec_deg=30.0, cand_id='V1_13h_2025-04-01T05_23MHz_0003')])
    J = f'{d}/jobs/13h_23MHz_V'
    write_csv(f'{J}/refusals/13h_23MHz{TR.SEARCHTIER}', None, [['13h', '23MHz', '2025-04-01T06', 'V', '0.9', '0.5',
                                                               'ratio2xmedian', 'utc'],
                                                              ['13h', '23MHz', '2025-04-01T07', 'I', '0.9', '0.5',
                                                               'ratio2xmedian', 'utc']], header=False)
    led = ['date', 'ra', 'dec', 'snr', 'final', 'veto_reason', 'size_role', 'size_verdict']
    write_csv(f'{J}/v_deep_ledger.csv', led, [
        dict(date='2025-04-01T03', ra=103.0, dec=30.0, snr=6.4, final=0, veto_reason='row-line'),
        dict(date='2025-04-01T07', ra=107.03, dec=30.0, snr=6.0, final=0, veto_reason='gaussfit-size',
             size_role='gate:envelope', size_verdict='gaussfit-size'),
        dict(date='2025-04-01T07', ra=107.0, dec=30.0, snr=9.0, final=1, veto_reason=''),   # nearer, but the S/N decides
        dict(date='2025-04-01T08', ra=108.0, dec=30.0, snr=6.6, final=0, veto_reason='row-line'),
        dict(date='2025-04-01T09', ra=109.0, dec=30.0, snr=5.1, final=0, veto_reason='reject_local_snr'),
        dict(date='2025-04-01T10', ra=110.0, dec=30.0, snr=6.5, final=0, veto_reason='sanity'),
        dict(date='2025-04-01T11', ra=111.0, dec=30.0, snr=6.5, final=1, veto_reason=''),
        dict(date='2025-04-01T12', ra=112.0, dec=31.0, snr=6.5, final=0, veto_reason='row-line'),   # 60 arcmin away
        dict(date='2025-04-01T13', ra=113.0, dec=30.0, snr=6.5, final=0, veto_reason='gaussfit-size',
             size_role='flag', size_verdict='gaussfit-size')])
    return S, N, W


def test_reasons():
    d = fresh('reasons')
    S, N, W = reasons_world(d)
    ev = evidence(d)
    lost = [W(k) for k in range(3, 14)]
    why = TR.removal_reasons(lost, TR.catalog_rows(S), N, RAD, ev, served_run=S)
    got = {k: why[W(k)][0] for k in range(3, 14)}
    assert got == {3: 'elevation', 4: 'deep_omission', 5: 'conformance', 6: 'search_tier', 7: 'envelope', 8: 'row_line',
                   9: 'measurement', 10: 'search_veto', 11: 'unexplained', 12: 'not_redetected',
                   13: 'search_veto'}, (got, why)
    assert 'master_catalog_elevation_floor_fitted.csv' in why[W(3)][1] and 'omitted' in why[W(4)][1] \
        and 'per-band table' in why[W(5)][1] and 'ratio2xmedian' in why[W(6)][1], why
    # a missing search job: unexplained (named); a selected_all row the served catalog lacks: unexplained
    ev2 = evidence(d, jobs='nojobs')
    assert TR.removal_reasons([W(12)], TR.catalog_rows(S), N, RAD, ev2, served_run=S)[W(12)][0] == 'unexplained'
    assert TR.removal_reasons(['V1_x'], {}, N, RAD, ev, served_run=S)['V1_x'][0] == 'unexplained'
    # a dropped cand_id the LST run does not hold refuses (no position to match by)
    write_csv(f'{d}/new2/deep_omission_dropped.csv', ['kind', 'lst', 'stokes', 'band', 'cand_id', 'why'],
              [dict(kind='m', lst='13h', stokes='V', band='23MHz', cand_id='V1_13h_2025-04-01T04_23MHz_0099', why='w')])
    assert 'does not hold' in refuses(TR.removal_reasons, [W(4)], TR.catalog_rows(S), f'{d}/new2', RAD, ev,
                                      served_run=S)


def test_reason_check():
    d = fresh('reasoncheck')
    S, N, W = reasons_world(d)
    ev = evidence(d)
    rest = tuple(('SLSTB', W(k), R0) for k in range(4, 14))
    # the row removed by the elevation floor and its source (every member lost by it): pass under the elevation ruling
    ok, _ = run_gate(d, rest + (('SLSTB', W(3), RE), ('SLSTB', 'V/23MHz:JX', RE)), N, checked=CHECKED, ev=ev)
    assert ok[0] is True, ok
    # the source under the checked ruling, its member approved under an unchecked ruling: passes (its member is approved
    # and removed by the rule)
    ok, _ = run_gate(d, rest + (('SLSTB', W(3), R0), ('SLSTB', 'V/23MHz:JX', RE)), N, checked=CHECKED, ev=ev)
    assert ok[0] is True, ok
    # a row approved under the elevation ruling that another rule removed: REASON NOT
    why, _ = run_gate(d, tuple(x for x in rest if x[1] != W(5)) + (('SLSTB', W(5), RE), ('SLSTB', W(3), RE),
                                                                    ('SLSTB', 'V/23MHz:JX', RE)), N, checked=CHECKED, ev=ev)
    assert f"approval {W(5)} ({RE}) REASON NOT 'elevation'" in why and 'conformance' in why, why
    # a source under the elevation ruling whose member is removed by another rule (the ruling checked by 'conformance')
    why, _ = run_gate(d, rest + (('SLSTB', W(3), RE), ('SLSTB', 'V/23MHz:JX', 'R-TEST-CONF')), N,
                      checked=dict(CHECKED, **{'R-TEST-CONF': 'conformance'}), ev=ev)
    assert "approval V/23MHz:JX (R-TEST-CONF) REASON NOT 'conformance'" in why \
        and "no lost member removed by 'conformance'" in why, why
    # a queue entry lost while its source is kept, approved under a checked ruling: REASON NOT
    e = fresh('reasoncheck_q')
    served_world(f'{e}/Run_SLSTB')
    Nq = new_world(f'{e}/new', keep_lost=True, queue_v=['J0640+3000_13h_2025-04-01T01_23MHz'])
    why, _ = run_gate(e, (('SLSTB', 'V/23MHz:J0720+2000', RE),), Nq, checked=CHECKED)
    assert 'lost the source, which the new version still serves' in why, why
    # the configured map: rules of RULES only
    assert 'not among' in refuses(TR.reason_checked, types.SimpleNamespace(APPROVALS_REASON_CHECKED_TENMIN={'R': 'x'}))


# ---- 3b. the match's second pass and the record lookups' widened admission (the refactor chat 2026-12-22) -------------
def test_second_pass():
    import numpy as np
    from astropy.io import fits
    R32 = {'32MHz': 10.6}       # half a beam (arcmin); a test pixel is 15 arcmin, 2 pixels 30 arcmin
    W1 = ('13h', '2025-04-01T01', '32MHz', 'V')

    def row(ra, dec, cra=None, cdec=None):
        return W1 + (ra, dec, '7.0', ra if cra is None else cra, dec if cdec is None else cdec)
    # the served catalog position (search separation 31 arcmin, 2.4 pixels): matched by it; 1.8 pixels (27 arcmin): by
    # pixels; exactly 2 pixels: matched; 2.4 pixels (36 arcmin): not
    served = {'S1': row(100.0, 30.0, 100.6, 30.0), 'S2': row(105.0, 30.0), 'S3': row(108.0, 30.0), 'S4': row(111.0, 30.0)}
    new = {'N1': row(100.6, 30.0), 'N2': row(105.0, 30.45), 'N3': row(108.0, 30.5), 'N4': row(111.0, 30.6)}
    m = TR.match(served, new, R32, grid, 2.0)
    assert m['map'] == {'N1': 'S1', 'N2': 'S2', 'N3': 'S3'} and not m['ambiguous'], m
    how = {(a, b): h for a, b, h in m['widened']}
    assert how == {('S1', 'N1'): 'catalog position 0.00 arcmin', ('S2', 'N2'): '1.80 pixels',
                   ('S3', 'N3'): '2.00 pixels'}, how
    # without the grid, or at 0 pixels, only the catalog position widens; a row without a catalog position admits nothing
    assert TR.match(served, new, R32)['map'] == {'N1': 'S1'} == TR.match(served, new, R32, grid, 0.0)['map']
    nan = dict(served, S1=row(100.0, 30.0, float('nan'), float('nan')))
    assert 'N1' not in TR.match(nan, new, R32, grid, 2.0)['map']
    # one to one, never a row the first pass took: N6 lies within 2 pixels of S5 (the first pass's match of N5) and of S6:
    # it pairs with S6, unambiguously; S7, within 2 pixels of N5 only, stays unmatched (N5 is taken)
    m = TR.match({'S5': row(114.0, 30.0), 'S6': row(114.0, 30.9), 'S7': row(114.0, 29.55)},
                 {'N5': row(114.0, 30.0), 'N6': row(114.0, 30.45)}, R32, grid, 2.0)
    assert m['map'] == {'N5': 'S5', 'N6': 'S6'} and not m['ambiguous'] \
        and [x[:2] for x in m['widened']] == [('S6', 'N6')], m
    # two new rows within 2 pixels of one served row, and one new row within 2 pixels of two served rows: AMBIGUOUS
    m = TR.match({'S8': row(117.0, 30.0)}, {'N8a': row(117.0, 30.45), 'N8b': row(117.0, 29.55)}, R32, grid, 2.0)
    assert m['ambiguous'] == [('S8', ['N8a', 'N8b'])], m
    m = TR.match({'S9a': row(120.0, 30.45), 'S9b': row(120.0, 29.55)}, {'N9': row(120.0, 30.0)}, R32, grid, 2.0)
    assert len(m['ambiguous']) == 1 and m['ambiguous'][0][1] == ['N9'], m
    # the gate (the configured pixels, the Evidence's grid): LOST re-detected 1.8 pixels away (27 arcmin, beyond the 14.06
    # arcmin radius) is kept; two such re-detections refuse as ambiguous; at 0 pixels it is lost (refused)
    d = fresh('second_gate')
    served_world(f'{d}/Run_SLSTB')

    def moved(name, *decs):
        N = new_world(f'{d}/{name}', keep_lost=True)
        rows = [r for r in csv.DictReader(open(f'{N}/master_catalog.csv'))
                if r['cand_id'] != 'V1_13h_2025-04-01T02_23MHz_0009']
        rows += [mc_row(f'V1_13h_2025-04-01T02_23MHz_{9 + k:04d}', 110.0, x) for k, x in enumerate(decs)]
        write_csv(f'{N}/master_catalog.csv', MC_COLS, rows)
        write_csv(f'{N}/selected_all.csv', ['cand_id'], [{'cand_id': r['cand_id']} for r in rows])
        return N
    assert CFG.serve.SUBLST_REMOVALS_MATCH_PIXELS == 2.0 and 'SUBLST_REMOVALS_MATCH_PIXELS' in CFG.serve.PROTECTED_KEYS
    ok, lines = run_gate(d, (), moved('near', 20.45))
    assert ok[0] is True and '0 rows, 0 sources and 0 queue entries no longer served' in ok[1], ok
    assert f'  second pass: served {LOST} = new V1_13h_2025-04-01T02_23MHz_0009 (1.80 pixels)' in lines, lines
    why, _ = run_gate(d, (), moved('two', 20.45, 19.55))
    assert 'ambiguously' in why and 'AMBIGUOUS: served ' + LOST in why, why
    with patch((CFG.serve, 'SUBLST_REMOVALS_MATCH_PIXELS', 0)):
        why, _ = run_gate(d, (), moved('near0', 20.45))
    assert 'without an approved entry' in why and LOST in why, why
    # the record lookups admit as the match does: within the radius of the CATALOG position, or within 2 pixels
    e = fresh('second_records')
    X = lambda k: f'V1_13h_2025-04-01T{k:02d}_23MHz_0000'
    S = make_run(f'{e}/Run_SLSTB', [dict(mc_row(X(1), 100.0, 30.0), ra=100.6), mc_row(X(2), 105.0, 30.0),
                                    mc_row(X(3), 108.0, 30.0), mc_row(X(4), 111.0, 30.0)], {}, {})
    N = make_run(f'{e}/new', [], {}, {})
    write_csv(f'{e}/lst_13h/master_catalog_elevation_floor_fitted.csv', MC_COLS + ['window_elevation_deg'],
              [dict(mc_row('V1_13h_2025-04-01T04_23MHz_0007', 111.0, 30.45), window_elevation_deg='24.9')])
    write_csv(f'{e}/jobs/13h_23MHz_V/v_deep_ledger.csv', ['date', 'ra', 'dec', 'snr', 'final', 'veto_reason'], [
        dict(date='2025-04-01T01', ra=100.6, dec=30.0, snr=7.0, final=0, veto_reason='row-line'),
        dict(date='2025-04-01T02', ra=105.0, dec=30.45, snr=7.0, final=0, veto_reason='row-line'),
        dict(date='2025-04-01T03', ra=108.0, dec=30.6, snr=7.0, final=0, veto_reason='row-line')])
    cr, lost = TR.catalog_rows(S), [X(k) for k in range(1, 5)]
    why = TR.removal_reasons(lost, cr, N, RAD, evidence(e), served_run=S, pixels=2.0)
    assert {k: why[X(k)][0] for k in range(1, 5)} == {1: 'row_line', 2: 'row_line', 3: 'not_redetected',
                                                      4: 'elevation'}, why
    why = TR.removal_reasons(lost, cr, N, RAD, evidence(e), served_run=S)
    assert {k: why[X(k)][0] for k in range(1, 5)} == {1: 'row_line', 2: 'not_redetected', 3: 'not_redetected',
                                                      4: 'not_redetected'}, why
    # the master grid: the celestial WCS of a FITS header; a missing file REFUSES
    fits.PrimaryHDU(np.zeros((8, 8), np.float32), header=fits.Header(dict(FRAME_WCS, NAXIS1=8, NAXIS2=8))).writeto(
        f'{e}/grid.fits')
    (x, y), = TR.wcs_grid(f'{e}/grid.fits')([0.05], [0.03])
    assert abs(x - 5.0) < 1e-9 and abs(y - 3.0) < 1e-9, (x, y)
    assert 'is missing' in refuses(TR.wcs_grid, f'{e}/none.fits') and 'is missing' in refuses(TR._grid, '99h', '32MHz')


# ---- 3c. the new search's horizon mask as the reason (the refactor chat 2026-12-22) ------------------------------------
REAL_MASKED = {'V1_14h_2025-05-07T01_32MHz_0040': 24.9317, 'V1_19h_2025-04-14T00_41MHz_0000': 24.9986}   # deg


def mask_value(hdr, xi, yi):
    """make_masks' own elevation (deg) at pixel (xi, yi) of the frame of header ``hdr``, at its frame_mid_time."""
    from exopipe.phase3.lib.search import search_v as SV
    return float(SV.make_masks(hdr, (yi + 1, xi + 1), zenith_time=SV.frame_mid_time(hdr))[5][yi, xi])


def test_mask_elevation():
    import numpy as np
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.io import fits
    from astropy.time import Time
    from astropy.wcs import WCS
    from exopipe.phase3.lib.search import search_v as SV
    d = fresh('mask')
    # a synthetic SIN frame at (110, 20), MJD-MID 2025-04-01T07:30 UTC: its field spans the 25 deg floor; the
    # DATE-OBS..DATE-END midpoint is 9.6 s earlier; served search positions 0.3 pixel off their pixel centers
    hdr = fits.Header({'NAXIS': 2, 'NAXIS1': 24, 'NAXIS2': 24, 'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN',
                       'CRVAL1': 110.0, 'CRVAL2': 20.0, 'CRPIX1': 12.0, 'CRPIX2': 12.0, 'CDELT1': -0.5, 'CDELT2': 0.5,
                       'CUNIT1': 'deg', 'CUNIT2': 'deg', 'DATE-OBS': '2025-04-01T07:25:00.0',
                       'DATE-END': '2025-04-01T07:34:40.8', 'MJD-MID': 60766.3125})
    el_mask = SV.make_masks(hdr, (24, 24), zenith_time=SV.frame_mid_time(hdr))[5]
    pts = [(3, 4), (12, 12), (20, 18), (7, 21), (0, 23), (23, 0)]
    ras, decs = WCS(hdr).celestial.all_pix2world(np.array([p[0] + 0.3 for p in pts]),
                                                 np.array([p[1] - 0.3 for p in pts]), 0)
    M = lambda k: f'V1_13h_2025-04-01T07_23MHz_{k:04d}'
    src = {('source_catalogs_V', '23MHz', 'J0640+3000'): [A]}           # a kept source (a served version serves one)
    S = make_run(f'{d}/Run_SLSTB', [dict(mc_row(M(k), float(ras[k]), float(decs[k])), ra=float(ras[k]) + 1.0)   # the
                                    for k in range(len(pts))] + [mc_row(A, 100.0, 30.0)], src, {})      # catalog: 2 px off
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0)], src, {})
    ev = evidence(d, frame_header=lambda image: hdr)
    rec, cr = TR._Records(N, ev, S), TR.catalog_rows(S)
    image = frame_image(S, dict(date='2025-04-01T07', stokes='V', band='23MHz'))
    gap = 0.0
    for k, (x, y) in enumerate(pts):
        el, im, pix = rec.mask_elevation(cr[M(k)])
        gap = max(gap, abs(el - el_mask[y, x]))
        assert pix == (x, y) and im == image and abs(el - el_mask[y, x]) <= 1e-9, (k, pix, el, el_mask[y, x])
    # the frame's MJD-MID, not the DATE-OBS..DATE-END midpoint (9.6 s apart); the function is the elevation (AltAz
    # agrees to 0.01 deg)
    el1, _, (x1, y1) = rec.mask_elevation(cr[M(1)])
    ra1, dec1 = WCS(hdr).celestial.all_pix2world(np.array([[x1]]), np.array([[y1]]), 0)
    c1 = SkyCoord(ra1, dec1, unit='deg')
    t_csv = Time('2025-04-01T07:25:00.0', scale='utc') + (Time('2025-04-01T07:34:40.8', scale='utc') -
                                                           Time('2025-04-01T07:25:00.0', scale='utc')) * 0.5
    assert abs(el1 - float(SV.zenith_elevation_deg(c1, t_csv).ravel()[0])) > 1e-3, el1
    alt = float(c1.transform_to(AltAz(obstime=SV.frame_mid_time(hdr), location=SV.OVRO_LOC)).alt.deg.ravel()[0])
    assert abs(el1 - alt) < 0.01, (el1, alt)
    # the reason: below the floor (catalog_sublst.ELEV_FLOOR_DEG) 'elevation' - before a ledger record of its window -
    # above it the rows' other records (here none: unexplained)
    floor = CFG.catalog_sublst.ELEV_FLOOR_DEG
    below = [M(k) for k, (x, y) in enumerate(pts) if el_mask[y, x] < floor]
    above = [M(k) for k, (x, y) in enumerate(pts) if el_mask[y, x] >= floor]
    assert floor == 25.0 and below and above, (below, above)
    write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', ['date', 'ra', 'dec', 'snr', 'final', 'veto_reason'],
              [dict(date='2025-04-01T07', ra=cr[c][4], dec=cr[c][5], snr=7.0, final=0, veto_reason='row-line')
               for c in below + above])
    why = TR.removal_reasons(below + above, cr, N, RAD, ev, served_run=S)
    assert all(why[c][0] == 'elevation' and "hidden by the new search's horizon mask" in why[c][1] and image in why[c][1]
               for c in below) and all(why[c][0] == 'row_line' for c in above), why
    # the floor's edge: a row AT the floor is not hidden
    c0 = below[0]
    el0 = rec.mask_elevation(cr[c0])[0]
    assert TR.removal_reasons([c0], cr, N, RAD, ev, served_run=S, floor=el0)[c0][0] == 'row_line'
    assert TR.removal_reasons([c0], cr, N, RAD, ev, served_run=S, floor=el0 + 1e-9)[c0][0] == 'elevation'
    # before every other record: a hidden row never reached the catalog stages, so a deep-omission drop, a conformance
    # rejection or a search-tier refusal of its window does not take it - each record also placed at a row above the
    # floor, which it does take (the record is live)
    a0, L13 = above[0], f'{d}/lst_13h'
    near = [(c, f'V1_13h_2025-04-01T07_23MHz_09{k:02d}') for k, c in enumerate((c0, a0))]
    write_csv(f'{L13}/master_catalog.csv', MC_COLS, [mc_row(m, cr[c][4], cr[c][5]) for c, m in near])
    for rule, path, put in (
            ('deep_omission', f'{N}/deep_omission_dropped.csv', lambda p: write_csv(
                p, ['kind', 'lst', 'stokes', 'view', 'source_id', 'band', 'cand_id', 'night', 'why', 'detail'],
                [dict(kind='member', lst='13h', stokes='V', view='main', source_id='JZ', band='23MHz', cand_id=m,
                      night='2025-04-01', why='omitted', detail='') for _c, m in near])),
            ('conformance', f'{L13}/rejected.csv', lambda p: write_csv(
                p, ['veto', 'cell', 'subband', 'stokes', 'tier', 'ts', 'ra_deg', 'dec_deg', 'snr', 'pos_err_arcsec',
                    'cand_id', 'detail'],
                [dict(veto='per-band table: parent', cell='13h_23MHz', subband='23MHz', stokes='V', ra_deg=cr[c][4],
                      dec_deg=cr[c][5], cand_id=m) for c, m in near])),
            ('search_tier', f'{d}/jobs/13h_23MHz_V/refusals/13h_23MHz{TR.SEARCHTIER}', lambda p: write_csv(
                p, None, [['13h', '23MHz', '2025-04-01T07', 'V', '0.9', '0.5', 'ratio2xmedian', 'utc']], header=False))):
        put(path)
        why = TR.removal_reasons([c0, a0], cr, N, RAD, ev, served_run=S)
        os.remove(path)
        assert why[c0][0] == 'elevation' and "horizon mask" in why[c0][1] and why[a0][0] == rule, (rule, why)
    os.remove(f'{L13}/master_catalog.csv')
    # the gate: the hidden rows pass under the elevation ruling; a row above it under that ruling: REASON NOT
    ok, _ = run_gate(d, tuple(('SLSTB', c, RE) for c in below) + tuple(('SLSTB', c, R0) for c in above), N,
                     checked=CHECKED, ev=ev)
    assert ok[0] is True, ok
    why, _ = run_gate(d, tuple(('SLSTB', c, RE) for c in below + above), N, checked=CHECKED, ev=ev)
    assert f"approval {above[0]} ({RE}) REASON NOT 'elevation'" in why, why
    # REFUSALS: no served run; no frame_times.csv; no frame of the window; a frame that cannot be read, without a
    # mid-time, without a celestial WCS; a position outside its frame
    assert 'no served run' in refuses(TR.removal_reasons, [c0], cr, N, RAD, ev)
    os.rename(f'{S}/frame_times.csv', f'{d}/ft.csv')
    assert 'frame_times.csv is missing' in refuses(TR.removal_reasons, [c0], cr, N, RAD, ev, served_run=S)
    write_csv(f'{S}/frame_times.csv', FT_COLS, [])
    assert 'has no frame of V 13h 23MHz 2025-04-01T07' in refuses(TR.removal_reasons, [c0], cr, N, RAD, ev,
                                                                    served_run=S)
    why, _ = run_gate(d, tuple(('SLSTB', c, RE) for c in below) + tuple(('SLSTB', c, R0) for c in above), N,
                      checked=CHECKED, ev=ev)
    assert 'has no frame of' in why, why
    os.replace(f'{d}/ft.csv', f'{S}/frame_times.csv')
    assert 'cannot be read' in refuses(TR.removal_reasons, [c0], cr, N, RAD, evidence(d, frame_header=TR._frame_header),
                                       served_run=S)
    nomid = fits.Header(hdr)
    for k in ('MJD-MID', 'DATE-OBS', 'DATE-END'):
        del nomid[k]
    assert 'carries no MJD-MID' in refuses(TR.removal_reasons, [c0], cr, N, RAD,
                                           evidence(d, frame_header=lambda image: nomid), served_run=S)
    assert 'no celestial WCS' in refuses(TR.removal_reasons, [c0], cr, N, RAD,
                                         evidence(d, frame_header=lambda image: fits.Header({'MJD-MID': 60766.3125})),
                                         served_run=S)
    far = make_run(f'{d}/far', [mc_row(M(9), 150.0, 20.0)], {}, {})
    assert 'outside' in refuses(TR.removal_reasons, [M(9)], TR.catalog_rows(far), N, RAD, ev, served_run=far)
    # the frame read from its file (TR._frame_header, never memory-mapped) gives the same value
    os.makedirs(os.path.dirname(image), exist_ok=True)
    fits.PrimaryHDU(np.zeros((24, 24), np.float32), header=hdr).writeto(image)
    assert TR._Records(N, evidence(d, frame_header=TR._frame_header), S).mask_elevation(cr[c0])[0] == el0
    print(f'  synthetic: the gate vs make_masks, largest difference {gap:.3g} deg over {len(pts)} pixels')
    # the real rows (when the served Run_SLSTB and its frames are present): 24.9317 and 24.9986 deg, equal to make_masks'
    # own value at the frame's pixel
    U = os.path.join(CFG.paths.TRANSIENTS_ROOT, CFG.serve.RUN_NAME['sublst'])
    if not (os.path.isfile(f'{U}/frame_times.csv') and os.path.isfile(f'{U}/master_catalog.csv')):
        print(f'  {U} is absent: the real rows are not checked')
        return
    rows, rec = TR.catalog_rows(U), TR._Records(None, TR.Evidence(), U)
    for c, want in sorted(REAL_MASKED.items()):
        el, im, (xi, yi) = rec.mask_elevation(rows[c])
        em = mask_value(TR._frame_header(im), xi, yi)
        assert round(el, 4) == want and abs(el - em) <= 1e-9, (c, el, em, want)
        print(f'  real {c}: the gate {el:.6f} deg at pixel ({xi}, {yi}) of {im}; make_masks {em:.6f} deg; '
              f'difference {abs(el - em):.3g} deg')


# ---- 4. the switch and its dry form ------------------------------------------------------------------------------------
def test_switch():
    from exopipe.phase3.core.record import Run
    from exopipe.phase3.lib.serve import flow, sublst_build as SB, versions
    d = fresh('switch')
    U = f'{d}/Run_SLSTB'
    B = U + CFG.serve.SUBLST_BUILD_SUFFIX
    served_world(U)
    new_world(B)
    J = CFG.serve.SUBLST_JOURNALS[0]
    write(f'{U}/{J}/judgements.jsonl', '{"a": 1}\n')                     # the served journal, carried to the build
    write(f'{B}/{J}/judgements.jsonl', '{"a": 1}\n')
    plan = types.SimpleNamespace(U=U, U_src=U, run_name='Run_SLSTB', parity=False, pages=[], tier='sublst', lsts=['13h'])
    cc = CFG.catalog_conform
    stubs = [(flow, 'build_page_index', lambda u, R, publisher=False: None), (flow, '_index_current', lambda R: ''),
             (SR, 'deep_root', lambda: d), (SB, 'lst_run', lambda L: f'{d}/lst_{L}'), (CFG.paths, 'SUBLST_ROOT', d),
             (cc, 'APPROVED_SERVED_REMOVALS', ()), (cc, 'APPROVED_SERVED_REMOVALS_FILES', ()),
             (cc, 'APPROVALS_REASON_CHECKED_TENMIN', {}), (TR, '_grid', grid), (TR, '_frame_header', frame_header)]
    with patch(*stubs):
        dry = SB.removals_describe(plan)
        assert 'the switch REFUSES (unapproved loss or stale approval)' in dry[0] and LOST in '\n'.join(dry), dry
        run = Run('serve', ['test'], f'{d}/out', CFG, config_sections=None)
        state = flow.new_state()
        state.update(version=versions.place(U, B), carry_src=U, design_b=False, marks={})
        u = SB.switch_stage(run, plan, state)
        assert u.status == 'refused' and (u.reason or '').startswith('served_removals_approved: the version') \
            and os.path.isdir(B) and not os.path.islink(U) and os.path.isfile(f'{U}/master_catalog.csv'), (u.status,
                                                                                                          u.reason)
        with patch((cc, 'APPROVED_SERVED_REMOVALS', (('SLSTB', LOST, R0), ('SLSTB', 'V/23MHz:J0720+2000', R0),
                                                     ('SLSTB', 'V_multi/23MHz:J0720+2000', R0)))):
            dry = SB.removals_describe(plan)
            assert 'the switch passes' in dry[0], dry
            state['version'] = v = versions.place(U, B)
            u = SB.switch_stage(run, plan, state)
        assert u.status == 'done' and os.path.islink(U) and u.meta.get('version') == v.vid \
            and 'each approved' in str(u.meta.get('served_removals')) \
            and any('served removals (served_removals_approved)' in n for n in u.notes), (u.status, u.reason, u.meta)
        # a parity switch has no served-removals check (its source is the parity run)
        assert "if not plan.parity:" in open(SB.__file__).read()


# ---- 5. the committed approvals and radii ------------------------------------------------------------------------------
TENMIN_FILES = {'approvals/tenmin_envelope_20261219.csv': ('envelope', 1230, 61),
                'approvals/tenmin_search_tier_20261219.csv': ('search_tier', 92, 23),
                'approvals/tenmin_row_line_20261219.csv': ('row_line', 52, 10),
                'approvals/tenmin_elevation_exact_20261219.csv': ('elevation', 339, 142)}
NOT_REDETECTED = ('V1_15h_2025-05-01T02_18MHz_0019', 'V1_19h_2025-05-05T05_36MHz_0011', 'V1_23h_2025-09-01T00_73MHz_0041')
MASKED = ('V1_14h_2025-05-07T01_32MHz_0040', 'V1_19h_2025-04-14T00_41MHz_0000')   # hidden by the new search's mask
HELD = ('V1_15h_2025-04-21T02_59MHz_0042', 'V/59MHz:J2054+3339')    # decision 3's WAIT: J2054+3339 (24.99 deg)
UNAPPROVED_MEASUREMENT = ('V/23MHz:J1516+0702', 'V/23MHz:J0219+6541', 'V/32MHz:J2004+3552', 'V/32MHz:J0900+4638',
                          'V1_14h_2025-04-09T03_32MHz_0009', 'V1_14h_2025-05-06T00_32MHz_0036',
                          'V1_19h_2025-08-04T00_23MHz_0011', 'V1_19h_2025-08-08T05_23MHz_0032')


def test_committed():
    cc = CFG.catalog_conform
    files = dict(cc.APPROVED_SERVED_REMOVALS_FILES)
    assert set(TENMIN_FILES) <= set(files), files
    chk = TR.reason_checked()
    assert chk == cc.APPROVALS_REASON_CHECKED_TENMIN and set(chk.values()) == {v[0] for v in TENMIN_FILES.values()}, chk
    for rel, (rule, n_rows, n_keys) in TENMIN_FILES.items():
        es = SR.file_entries(((rel, files[rel]),))
        rulings = {e[2] for e in es}
        assert {e[0] for e in es} == {'SLSTB'} and len(rulings) == 1 and chk[rulings.pop()] == rule, (rel, es[:3])
        keys = [e[1] for e in es]
        assert sum('/' in k and ':' in k for k in keys) == n_keys and len(keys) - n_keys == n_rows, (rel, len(keys))
        assert all(k.split('_')[0] in ('V1', 'I1') for k in keys if '/' not in k), rel
    # the measurement-change removals and J2054+3339 wait for Gregg (R-GREGG-20261219-CUMULATIVE-DROP-PER-LST-SIZE-RULE-
    # APPROVED decision 3): no file, no entry, no ruling checked by 'measurement'
    every = {e[1] for rel in files if rel.startswith('approvals/tenmin_') for e in SR.file_entries(((rel, files[rel]),))}
    assert not any('measurement' in rel for rel in files) and 'measurement' not in chk.values(), (files, chk)
    assert not (set(HELD) | set(UNAPPROVED_MEASUREMENT) | set(NOT_REDETECTED)) & every, \
        set(HELD + UNAPPROVED_MEASUREMENT + NOT_REDETECTED) & every
    # the rows the new search's own horizon mask hid are elevation rows (2026-12-22, the refactor chat's check)
    elev = {e[1] for e in SR.file_entries((('approvals/tenmin_elevation_exact_20261219.csv',
                                            files['approvals/tenmin_elevation_exact_20261219.csv']),))}
    assert set(MASKED) <= elev, set(MASKED) - elev
    # every reader refuses a file changed without its pin; the protected keys
    assert {'APPROVED_SERVED_REMOVALS_FILES', 'APPROVALS_REASON_CHECKED_TENMIN'} <= set(cc.PROTECTED_KEYS)
    assert 'SUBLST_REMOVALS_MATCH_ARCMIN' in CFG.serve.PROTECTED_KEYS
    rad = TR.radii()
    assert set(rad) == {f'{m}MHz' for m in (18, 23, 27, 32, 36, 41, 46, 50, 55, 59, 64, 69, 73, 78, 82)} | {
        'Blue', 'Green', 'Red'} and all(4 < r < 17 for r in rad.values()), rad
    assert rad['18MHz'] > rad['82MHz'] and rad['Red'] > rad['Green'] > rad['Blue'], rad


# ---- 7. the deep-omission record, tier_rules under it, the gate's approvals by rule -----------------------------------
OM_COLS = ['lst', 'band', 'night', 'stokes', 'gates', 'verdict', 'reason']
DROP_COLS = ['kind', 'lst', 'stokes', 'view', 'source_id', 'band', 'cand_id', 'night', 'why', 'detail']


def omission_record(B, cells, dropped=(), table=None, summary=None):
    """B's deep-omission record: the decision table ``cells`` [(lst, band, night, stokes, verdict)] written outside B
    (``table``) and copied into B, the summary naming it, B/deep_omission_dropped.csv of ``dropped`` (dicts). Returns the
    table's path."""
    table = table or os.path.join(os.path.dirname(B), 'decisions', f'deep_omission_{os.path.basename(B)}.csv')
    rows = [dict(lst=l, band=b, night=n, stokes=S_, gates='searchtier', verdict=v, reason='test') for l, b, n, S_, v in cells]
    write_csv(table, OM_COLS, rows)
    shutil.copyfile(table, os.path.join(B, TR.OMISSION_TABLE))
    write(os.path.join(B, TR.OMISSION_SUMMARY), summary if summary is not None else
          f'{len(dropped)} detections omitted by the deep-omission rule (Gregg 2026-10-24)\n'
          f'decision table: {table}; {sum(c[4] == "OMIT" for c in cells)} (lst, band, night, Stokes) omitted\n')
    write_csv(os.path.join(B, TR.DROPPED), DROP_COLS, [dict(kind='detection', view='sb', detail='', **x) for x in dropped])
    return table


def drop(cid, why='searchtier: tier rms above threshold', source_id='JX'):
    p = cid.split('_')
    return dict(lst=p[1], stokes=p[0][0], source_id=source_id, band=p[3], cand_id=cid, night=p[2][:10], why=why)


def test_omission_record():
    d = fresh('omrec')
    B = f'{d}/B'
    os.makedirs(B)
    cells = [('13h', '23MHz', '2025-04-01', 'V', 'KEEP'), ('13h', '27MHz', '2025-04-01', 'V', 'KEEP'),
             ('13h', '27MHz', '2025-04-01', 'V', 'OMIT'), ('13h', '32MHz', '2025-04-01', 'V', 'ABSENT'),
             ('13h', '36MHz', '2025-04-01', 'V', 'OMIT'), ('13h', '41MHz', '2025-04-01', 'V', 'KEEP')]
    wb = 'V1_13h_2025-04-01T01_Blue_0001'
    dropped = [drop('V1_13h_2025-04-01T01_36MHz_0001'), drop('V1_13h_2025-04-01T01_23MHz_0002'),
               drop(wb, why='member 36MHz OMIT: wideband-member: 36MHz OMIT this night, in the WBMEMB of its wideband windows'),
               drop('V1_13h_2025-04-01T02_Blue_0002', why='member 32MHz ABSENT: wideband-member: 32MHz ABSENT this night'),
               drop('V1_13h_2025-04-01T03_Blue_0003', why='member 41MHz OMIT: wideband-member: 41MHz OMIT this night'),
               drop('V1_13h_2025-04-01T04_Blue_0004', why='member 36MHz OMIT, 32MHz ABSENT: wideband-member: ...'),
               drop('V1_13h_2025-04-01T05_27MHz_0005'),
               drop('V1_13h_2025-04-01T07_Blue_0007', why='member 36MHz ABSENT: wideband-member: 36MHz ABSENT this night')]
    table = omission_record(B, cells, dropped)
    with open(os.path.join(B, TR.DROPPED), 'a') as f:     # a page record names a cand_id too: never a dropped detection
        f.write('page dropped,13h,V,sb,JX,36MHz,V1_13h_2025-04-01T06_36MHz_0006,2025-04-01,searchtier,\n')
    om = TR.BuildOmission(B)
    assert om.problem is None and om.path == table and len(om.sha256) == 64, om.problem
    K = lambda b: ('13h', b, '2025-04-01', 'V')
    # KEEP only when every decision row of the cell is KEEP
    assert om.keeps(K('23MHz')) and om.keeps(K('41MHz')) and not om.keeps(K('27MHz')) and not om.keeps(K('32MHz')) \
        and not om.keeps(K('36MHz')) and not om.keeps(K('46MHz')) and not om.keeps(('13h', '23MHz', '2025-04-01', 'I'))
    assert om.verdict(K('27MHz')) == 'KEEP;OMIT' and om.verdict(K('46MHz')) == ''
    # omitted: a whole-night OMIT cell (also KEEP;OMIT, as the merge's drop reads it), a wideband member whose every named
    # member cell is OMIT; never an ABSENT member, a member the table keeps, a KEEP cell or a detection not dropped
    got = {c: om.omitted(c)[0] for c in [x['cand_id'] for x in dropped] + ['V1_none', 'V1_13h_2025-04-01T06_36MHz_0006']}
    assert got == {'V1_13h_2025-04-01T01_36MHz_0001': True, 'V1_13h_2025-04-01T01_23MHz_0002': False, wb: True,
                   'V1_13h_2025-04-01T02_Blue_0002': False, 'V1_13h_2025-04-01T03_Blue_0003': False,
                   'V1_13h_2025-04-01T04_Blue_0004': False, 'V1_13h_2025-04-01T05_27MHz_0005': True,
                   'V1_13h_2025-04-01T07_Blue_0007': False,     # the drop's word ABSENT, the table OMIT: not the rule's
                   'V1_none': False, 'V1_13h_2025-04-01T06_36MHz_0006': False}, got
    assert 'ABSENT' in om.omitted('V1_13h_2025-04-01T02_Blue_0002')[1] and 'verdict KEEP' in om.omitted(
        'V1_13h_2025-04-01T01_23MHz_0002')[1] and '41MHz KEEP' in om.omitted('V1_13h_2025-04-01T03_Blue_0003')[1]
    assert TR.BuildOmission(B, om.sha256).problem is None
    # every defect of the record fails closed: keeps() and omitted() False, the problem named
    def broken(fix, words):
        e = f'{d}/bad_{len(os.listdir(d))}'
        shutil.copytree(B, e)
        fix(e)
        o = TR.BuildOmission(e)
        assert o.problem and words in o.problem and not o.keeps(K('23MHz')) \
            and not o.omitted('V1_13h_2025-04-01T01_36MHz_0001')[0], (words, o.problem)
    broken(lambda e: os.remove(f'{e}/{TR.OMISSION_SUMMARY}'), 'is missing')
    broken(lambda e: os.remove(f'{e}/{TR.DROPPED}'), 'is missing')
    broken(lambda e: os.remove(f'{e}/{TR.OMISSION_TABLE}'), 'is missing')
    broken(lambda e: write(f'{e}/{TR.OMISSION_SUMMARY}', 'no table named\n'), 'names 0 decision tables')
    broken(lambda e: write(f'{e}/{TR.OMISSION_SUMMARY}', f'decision table: {table}; 2\ndecision table: {table}x; 1\n'),
           'names 2 decision tables')
    broken(lambda e: write(f'{e}/{TR.OMISSION_SUMMARY}', f'decision table: {table}.gone; 2\n'), 'is gone')
    broken(lambda e: write(f'{e}/{TR.OMISSION_TABLE}', open(table).read().replace('KEEP', 'OMIT', 1)), 'is not the decision')
    o = TR.BuildOmission(B, '0' * 64)
    assert o.problem and 'the pin' in o.problem and not o.keeps(K('23MHz')), o.problem
    e = f'{d}/nocol'
    shutil.copytree(B, e)
    t2 = f'{d}/decisions/nocol.csv'
    write_csv(t2, ['lst', 'band', 'night', 'verdict'], [dict(lst='13h', band='23MHz', night='2025-04-01', verdict='KEEP')])
    shutil.copyfile(t2, f'{e}/{TR.OMISSION_TABLE}')
    write(f'{e}/{TR.OMISSION_SUMMARY}', f'decision table: {t2}; 0\n')
    assert 'no column stokes' in TR.BuildOmission(e).problem


# the real cells of the 418 tier-rule failures of Run_SLSTB (2026-12-22): KEEP, 'passes both', in the served decision table
# /data07/gh/phase3/transients/deep_omission/deep_omission_20261125T045442Z.csv (sha256 d49c4f3a...)
REAL = {'epochgate': [('11h', 'Red', '2024-12-23', 'I', 'I1_11h_2024-12-23T03_Red_0015'),
                      ('11h', 'Red', '2024-12-23', 'V', 'V1_11h_2024-12-23T03_Red_0015')],
        'searchtier': [('08h', '18MHz', '2025-01-02', 'V', 'V1_08h_2025-01-02T00_18MHz_0019')]}


def tier_view(U, S_, rows):
    """U/source_catalogs_<S_>: survivors (source_id, band, best_cand_id, best_date) and members of ``rows``
    [(source_id, band, cand_id)]."""
    V = f'{U}/source_catalogs_{S_}'
    for band in sorted({r[1] for r in rows}):
        rs = [r for r in rows if r[1] == band]
        write_csv(f'{V}/{band}_sources_survivors.csv', ['source_id', 'band', 'best_cand_id', 'best_date'],
                  [dict(source_id=s, band=b, best_cand_id=c, best_date=c.split('_')[2]) for s, b, c in rs])
        write_csv(f'{V}/{band}_source_members.csv', ['source_id', 'band', 'cand_id', 'det_date'],
                  [dict(source_id=s, band=b, cand_id=c, det_date=c.split('_')[2]) for s, b, c in rs])
    return V


@contextlib.contextmanager
def tier_rules_stub(refused, flux=None):
    """phase3_tier_rules stubbed: deep_search_refused -> ``refused`` {(lst, night, band, S): gate}; flux_scale_failed ->
    ``flux`` {(lst, night, band): why}; env.legacy a no-op."""
    from exopipe.phase3.core import env
    stub = types.ModuleType('phase3_tier_rules')
    stub.deep_search_refused = lambda lst, date, band, S_: refused.get((lst, date, band, S_), '')
    stub.flux_scale_failed = lambda lst, date, band: (flux or {}).get((lst, date, band), '')
    had = sys.modules.get('phase3_tier_rules')
    sys.modules['phase3_tier_rules'] = stub
    try:
        with patch((env, 'legacy', lambda: None)):
            yield
    finally:
        if had is None:
            sys.modules.pop('phase3_tier_rules', None)
        else:
            sys.modules['phase3_tier_rules'] = had


def test_tier_rules_keep():
    from exopipe.phase3.lib.serve import tests as TT
    d = fresh('tierrules')
    U = f'{d}/Run_SLSTB'
    cells = [c for g in REAL.values() for c in g]
    refused = {(l, n, b, S_): g for g, cs in REAL.items() for l, b, n, S_, _c in cs}
    VI = tier_view(U, 'I', [('J1100+3000', 'Red', REAL['epochgate'][0][4]), ('J1101+3000', 'Red',
                                                                            'I1_12h_2025-01-01T00_Red_0001')])
    VV = tier_view(U, 'V', [('J1100+3000', 'Red', REAL['epochgate'][1][4]), ('J0709+1011', '18MHz', REAL['searchtier'][0][4])])

    def run(V, **ctx):
        with tier_rules_stub(refused, ctx.pop('flux', None)):
            return TT.tier_rules(V, tier='sublst', **ctx)
    # no record: the deep-refused detections fail (tier rule 3 alone), the others pass
    r = run(VI)
    assert r[0] is False and r[1] == 1 and 'epochgate; deep omission no deep-omission record' in r[2], r
    # the served record: KEEP ("passes both") - every detection passes, the keeps counted with the record
    omission_record(U, [(l, b, n, S_, 'KEEP') for l, b, n, S_, _c in cells])
    for V, n in ((VI, 1), (VV, 2)):
        r = run(V)
        assert r[0] is True and r[1] == 0 and f'{n} in deep-refused cells the deep omission keeps' in r[2], r
    assert run(VV, omission_sha256=TR.BuildOmission(U).sha256)[0] is True
    # a pin the record does not have, rule 4 on a kept cell, and every verdict but KEEP fail
    r = run(VV, omission_sha256='0' * 64)
    assert r[0] is False and r[1] == 2 and 'the pin' in r[2], r
    r = run(VV, flux={('08h', '2025-01-02', '18MHz'): 'flux scale failed'})
    assert r[0] is False and r[1] == 1 and 'flux scale failed' in r[2], r
    for v, words in (('OMIT', 'verdict OMIT'), ('ABSENT', 'verdict ABSENT')):
        omission_record(U, [(l, b, n, S_, v if S_ == 'V' else 'KEEP') for l, b, n, S_, _c in cells])
        r = run(VV)
        assert r[0] is False and r[1] == 2 and words in r[2] and 'searchtier' in r[2], (v, r)
        assert run(VI)[0] is True
    omission_record(U, [(l, b, n, S_, 'KEEP') for l, b, n, S_, _c in cells] + [('08h', '18MHz', '2025-01-02', 'V', 'OMIT')])
    r = run(VV)
    assert r[0] is False and r[1] == 1 and 'verdict KEEP;OMIT' in r[2], r
    omission_record(U, [(l, b, n, S_, 'KEEP') for l, b, n, S_, _c in cells if S_ == 'I'])
    r = run(VV)
    assert r[0] is False and r[1] == 2 and 'verdict no row' in r[2], r
    omission_record(U, [(l, b, n, S_, 'KEEP') for l, b, n, S_, _c in cells])
    write(f'{U}/{TR.OMISSION_TABLE}', open(f'{U}/{TR.OMISSION_TABLE}').read() + '\n')
    r = run(VV)
    assert r[0] is False and r[1] == 2 and 'is not the decision table' in r[2], r


def omission_world(d, why_lost='searchtier: tier rms above threshold', verdict='OMIT', extra_cells=()):
    """The gate's world where the new version's merge dropped LOST (13h 23MHz 2025-04-01 V) by the deep omission."""
    served_world(f'{d}/Run_SLSTB')
    N = new_world(f'{d}/new')
    write_csv(f'{d}/lst_13h/master_catalog.csv', MC_COLS, [mc_row(LOST, 110.0, 20.0)])
    omission_record(N, [('13h', '23MHz', '2025-04-01', 'V', verdict)] + list(extra_cells),
                    [drop(LOST, why=why_lost, source_id='J0720+2000')])
    return N


def test_omission_by_rule():
    from exopipe.phase3.lib.serve import sublst_build as SB
    d = fresh('byrule')
    N = omission_world(d)
    ev = evidence(d)
    g = gate_in(d, (), ev=ev)
    with patch((SR, 'deep_root', lambda: d)):
        ok = g(N)
    assert ok[0] is True and '(1 rows and 2 sources by the deep-omission rule)' in ok[1] \
        and '1 rows, 2 sources and 2 queue entries no longer served, each approved' in ok[1], ok
    assert g.omission['rows'] == 1 and g.omission['sources'] == 2 \
        and g.omission['per_lst_band_stokes'] == {'13h 23MHz V': [1, 2]} \
        and g.omission['record'].startswith(os.path.join(d, 'decisions')), g.omission
    assert g.lines[0].startswith('removed by the deep-omission rule (BY RULE') and '13h 23MHz V 1 rows / 2 sources' \
        in g.lines[0] and any(f'row {LOST}' in x and 'approved (BY RULE' in x for x in g.lines), g.lines
    # a listed entry keeps its own ruling; the rule's approvals are never stale
    ok, lines = run_gate(d, (('SLSTB', LOST, R0),), N, ev=ev)
    assert ok[0] is True and any(f'row {LOST}' in x and f'approved ({R0})' in x for x in lines), lines
    # the cell KEEP, ABSENT or with no row; the record's copy changed; another reason: NOT by rule - the switch refuses
    for name, kw, words in (('keep', dict(verdict='KEEP'), 'verdict KEEP, not OMIT'),
                            ('absent', dict(verdict='ABSENT'), 'verdict ABSENT, not OMIT'),
                            ('norow', dict(verdict='OMIT', extra_cells=()), None)):
        e = fresh(f'byrule_{name}')
        Ne = omission_world(e, **kw)
        if name == 'norow':
            omission_record(Ne, [('13h', '27MHz', '2025-04-01', 'V', 'OMIT')], [drop(LOST, source_id='J0720+2000')])
            words = 'verdict no row'
        eve = evidence(e)
        why, lines = run_gate(e, (), Ne, ev=eve)
        assert isinstance(why, str) and 'without an approved entry' in why and words in why \
            and 'deep omission NOT approved by rule: ' + LOST in why, (name, why[:600])
    write(f'{N}/{TR.OMISSION_TABLE}', open(f'{N}/{TR.OMISSION_TABLE}').read().replace('test', 'tset'))
    why, _ = run_gate(d, (), N, ev=ev)
    assert isinstance(why, str) and 'UNUSABLE' in why and 'is not the decision table' in why, why[:600]
    # a wideband member's drop: approved when every named member cell is OMIT; an ABSENT member is not
    for name, why_lost, passes in (('wbomit', 'member 27MHz OMIT: wideband-member: 27MHz OMIT this night', True),
                                   ('wbabsent', 'member 27MHz ABSENT: wideband-member: 27MHz ABSENT this night', False)):
        e = fresh(name)
        Ne = omission_world(e, why_lost=why_lost, verdict='KEEP', extra_cells=[('13h', '27MHz', '2025-04-01', 'V', 'OMIT'),
                                                                              ('13h', '27MHz', '2025-04-01', 'V', 'KEEP')]
                            if passes else [('13h', '27MHz', '2025-04-01', 'V', 'ABSENT')])
        eve = evidence(e)
        res, _ = run_gate(e, (), Ne, ev=eve)
        assert (res[0] is True) if passes else ('member verdicts in the table 27MHz ABSENT' in res), (name, res)
    # a source that loses one member by the rule and one by an unapproved removal is not the rule's (nor its queue entry)
    e = fresh('byrule_mixed')
    served_world(f'{e}/Run_SLSTB')
    two = 'V1_13h_2025-04-01T02_23MHz_0007'
    rows = list(csv.DictReader(open(f'{e}/Run_SLSTB/master_catalog.csv')))
    make_run(f'{e}/Run_SLSTB', rows + [mc_row(two, 112.0, 20.0)],
             {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'J0644+3000'): [B2],
              ('source_catalogs_V', '23MHz', 'J0720+2000'): [LOST, two], ('source_catalogs_I', '23MHz', 'J0800+1000'): [IK]},
             {'queue_p3s3_V.txt': ['J0640+3000_13h_2025-04-01T01_23MHz', 'J0720+2000_13h_2025-04-01T02_23MHz'],
              'queue_p3s3_I.txt': ['J0800+1000_13h_2025-04-01T01_23MHz']})
    Ne = new_world(f'{e}/new')
    write_csv(f'{e}/lst_13h/master_catalog.csv', MC_COLS, [mc_row(LOST, 110.0, 20.0)])
    omission_record(Ne, [('13h', '23MHz', '2025-04-01', 'V', 'OMIT')], [drop(LOST, source_id='J0720+2000')])
    eve = evidence(e)
    why, _ = run_gate(e, (('SLSTB', two, R0),), Ne, ev=eve)
    assert isinstance(why, str) and 'V/23MHz:J0720+2000' in why and 'NOT APPROVED' in why \
        and f'row {LOST}' in why and f'NOT approved by rule: {two}' not in why, why[:800]
    # ... nor one whose other member is still in the catalog (the source changed; the rule did not remove it)
    Ne = new_world(f'{e}/new2', extra=[mc_row(two, 112.0, 20.0)])
    omission_record(Ne, [('13h', '23MHz', '2025-04-01', 'V', 'OMIT')], [drop(LOST, source_id='J0720+2000')])
    why, _ = run_gate(e, (), Ne, ev=eve)
    w = why.splitlines() if isinstance(why, str) else []
    assert any('V/23MHz:J0720+2000' in x and 'NOT APPROVED' in x for x in w) \
        and any(f'row {LOST}' in x and 'approved (BY RULE' in x for x in w), why if not w else '\n'.join(w[-12:])
    # the dry form and the switch's record carry the counts per LST, band and Stokes
    U = f'{d}/Run_SLSTB'
    Bd = U + CFG.serve.SUBLST_BUILD_SUFFIX
    shutil.rmtree(Bd, ignore_errors=True)
    Nf = omission_world(fresh('byrule_switch'))
    shutil.copytree(Nf, Bd)                  # the build: the new version with its record (the table it names outside)
    write_csv(f'{d}/lst_13h/master_catalog.csv', MC_COLS, [mc_row(LOST, 110.0, 20.0)])
    plan = types.SimpleNamespace(U=U, U_src=U, run_name='Run_SLSTB', parity=False, pages=[], tier='sublst', lsts=['13h'])
    from exopipe.phase3.core.record import Run
    from exopipe.phase3.lib.serve import flow, versions
    J = CFG.serve.SUBLST_JOURNALS[0]
    write(f'{U}/{J}/judgements.jsonl', '{"a": 1}\n')
    write(f'{Bd}/{J}/judgements.jsonl', '{"a": 1}\n')
    cc = CFG.catalog_conform
    stubs = [(flow, 'build_page_index', lambda u, R, publisher=False: None), (flow, '_index_current', lambda R: ''),
             (SR, 'deep_root', lambda: d), (SB, 'lst_run', lambda L: f'{d}/lst_{L}'), (CFG.paths, 'SUBLST_ROOT', d),
             (cc, 'APPROVED_SERVED_REMOVALS', ()), (cc, 'APPROVED_SERVED_REMOVALS_FILES', ()),
             (cc, 'APPROVALS_REASON_CHECKED_TENMIN', {}), (TR, '_grid', grid), (TR, '_frame_header', frame_header)]
    with patch(*stubs):
        dry = SB.removals_describe(plan)
        assert 'the switch passes' in dry[0] and any('13h 23MHz V 1 rows / 2 sources' in x for x in dry), dry[:3]
        run = Run('serve', ['test'], f'{d}/out', CFG, config_sections=None)
        state = flow.new_state()
        state.update(version=versions.place(U, Bd), carry_src=U, design_b=False, marks={})
        u = SB.switch_stage(run, plan, state)
    assert u.status == 'done' and u.meta['served_removals_by_omission']['rows'] == 1 \
        and u.meta['served_removals_by_omission']['per_lst_band_stokes'] == {'13h 23MHz V': [1, 2]}, (u.status, u.reason,
                                                                                                  u.meta)


# ---- 6. the per-LST runner ---------------------------------------------------------------------------------------------
DROP_OK = '''import os
SIZE_GATE_7_8 = float(os.environ.get('P3_SIZE_GATE_7_8', '1.7'))


def filter_rows(L):
    return _rejudge(L, 1)


def _rejudge(L, x):
    return SIZE_GATE_7_8
'''
MERGE_OK = '''import json
import sys
import sublst_deep_omission_drop as OMIT
out = {L: OMIT.filter_rows(L) for L in sys.argv[2:]}
with open(sys.argv[1] + '/gates.json', 'w') as f:
    json.dump(dict(out=out, after=OMIT.SIZE_GATE_7_8, name=__name__, argv0=sys.argv[0]), f)
'''


def test_runner_gates_and_census():
    R = load_runner()
    assert R.gates('{"13h": "inf", "00h": 1.7}', ['13h', '00h']) == {'13h': float('inf'), '00h': 1.7}
    for raw, lsts, want in (('', ['13h'], 'is not set'), ('x', ['13h'], 'not JSON'), ('[1]', ['13h'], 'not {LST: gate}'),
                            ('{"13h": "a"}', ['13h'], 'not a number'), ('{"13h": "nan"}', ['13h'], 'not a positive'),
                            ('{"13h": 0}', ['13h'], 'not a positive'), ('{"13h": 1}', ['13h', '00h'], 'the merge takes')):
        got = R.gates(raw, lsts)
        assert isinstance(got, str) and want in got, (raw, got)
    assert R.census_drop(DROP_OK) == [] and R.census_merge(MERGE_OK) == []
    bad = {
        'read outside': DROP_OK + '\n\ndef other():\n    return SIZE_GATE_7_8\n',
        'assigned 2 time': DROP_OK + '\nSIZE_GATE_7_8 = 2.0\n',
        'assigned or deleted again': DROP_OK.replace('    return SIZE_GATE_7_8', '    SIZE_GATE_7_8 = 3\n    return 1'),
        'global': DROP_OK.replace('def _rejudge(L, x):\n', 'def _rejudge(L, x):\n    global SIZE_GATE_7_8\n'),
        'other than as the callee': DROP_OK + '\nF = _rejudge\n',
        'decorated': DROP_OK.replace('def _rejudge(L, x):', '@staticmethod\ndef _rejudge(L, x):'),
        'first parameter': DROP_OK.replace('def _rejudge(L, x):', 'def _rejudge(x, L):'),
        'as an attribute': DROP_OK + '\nimport sys\nsys.modules[__name__].SIZE_GATE_7_8\n',
        'bound by an import': DROP_OK + '\nfrom os import path as _rejudge\n',
        'not read from P3_SIZE_GATE_7_8': DROP_OK.replace("'P3_SIZE_GATE_7_8'", "'OTHER'"),
        'defined 0 time': DROP_OK.replace('def _rejudge(L, x):\n    return SIZE_GATE_7_8', 'def _other(L):\n    return 1'),
        'does not parse': DROP_OK + '\ndef (:\n',
    }
    for want, src in bad.items():
        got = R.census_drop(src)
        assert any(want in g for g in got), (want, got)
    assert R.census_merge(MERGE_OK.replace('import sublst_deep_omission_drop as OMIT', 'import x')) \
        and R.census_merge(MERGE_OK + 'import sublst_deep_omission_drop as OMIT\n')
    # production's own files, where this node holds them (the wrap holds on the code that runs)
    ops = '/lustre/gh/main/exopipe_ops'
    drop, merge = f'{ops}/sublst_deep_omission_drop.py', f'{ops}/sublst_cumulative.py'
    if os.path.isfile(drop) and os.path.isfile(merge):
        with open(drop) as f:
            assert R.census_drop(f.read()) == [], 'the census fails on production\'s drop'
        with open(merge) as f:
            assert R.census_merge(f.read()) == [], 'the census fails on production\'s merge'


def run_runner(ops, out, lsts, gates, extra_env=None):
    env = {k: v for k, v in os.environ.items() if k != 'P3_SIZE_GATE_7_8'}
    if gates is not None:
        env['EXOPIPE3_SUBLST_REJUDGE_GATES'] = gates
    env.update(extra_env or {})
    return subprocess.run([sys.executable, RUNNER, f'{ops}/sublst_cumulative.py', out] + lsts, env=env,
                          capture_output=True, text=True, timeout=120)


def test_runner_merge():
    d = fresh('runner')
    ops, out = f'{d}/ops', f'{d}/out'
    write(f'{ops}/sublst_deep_omission_drop.py', DROP_OK)
    write(f'{ops}/sublst_cumulative.py', MERGE_OK)
    os.makedirs(out)
    p = run_runner(ops, out, ['00h', '13h'], '{"13h": "inf", "00h": "1.7"}')     # the module value restored after 13h
    assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
    got = json.load(open(f'{out}/gates.json'))
    assert got['out'] == {'13h': float('inf'), '00h': 1.7} and got['after'] == 1.7 and got['name'] == '__main__' \
        and got['argv0'] == f'{ops}/sublst_cumulative.py', got
    assert 'per-LST re-judging gate of 13h: inf beams' in p.stdout and 'of 00h: 1.7 beams' in p.stdout, p.stdout
    for gates, lsts, env, want in (('{"13h": "inf"}', ['13h'], {'P3_SIZE_GATE_7_8': 'inf'}, 'P3_SIZE_GATE_7_8 is set'),
                                   (None, ['13h'], {}, 'is not set'),
                                   ('{"13h": "inf"}', ['13h', '00h'], {}, 'the merge takes')):
        os.remove(f'{out}/gates.json') if os.path.exists(f'{out}/gates.json') else None
        p = run_runner(ops, out, lsts, gates, env)
        assert p.returncode == 2 and want in p.stderr and not os.path.exists(f'{out}/gates.json'), (want, p.stderr)
    # a production edit that bypasses the per-LST value refuses before the merge writes anything
    write(f'{ops}/sublst_deep_omission_drop.py', DROP_OK + '\n\ndef other():\n    return SIZE_GATE_7_8\n')
    p = run_runner(ops, out, ['13h'], '{"13h": "inf"}')
    assert p.returncode == 2 and 'does not hold on production' in p.stderr and 'read outside' in p.stderr \
        and not os.path.exists(f'{out}/gates.json'), p.stderr
    # an LST the merge re-judges without a gate refuses (the drop called for an LST outside argv)
    write(f'{ops}/sublst_deep_omission_drop.py', DROP_OK)
    write(f'{ops}/sublst_cumulative.py', MERGE_OK.replace("for L in sys.argv[2:]}", "for L in sys.argv[2:] + ['05h']}"))
    p = run_runner(ops, out, ['13h'], '{"13h": "inf"}')
    assert p.returncode == 2 and "re-judging of LST '05h'" in p.stderr, p.stderr


def test_run_through():
    from exopipe.phase3.core import legacy
    from exopipe.phase3.lib.serve import scripts
    d = fresh('run_through')
    script = f'{d}/sublst_cumulative.py'
    write(script, '# stand-in\n')
    calls = []
    with patch((legacy, 'run', lambda *a, **k: calls.append((a, k)) or 'R'), (scripts, 'path', lambda name: script),
               (scripts, 'ops_root', lambda: d)):
        r = scripts.run_through(RUNNER, 'sublst_cumulative', ['B', '13h'], env={'X': '1', 'Y': '', 'Z': None})
    assert r == 'R' and calls[0][0] == (RUNNER, [script, 'B', '13h']) and calls[0][1]['env'] == {'X': '1'} \
        and calls[0][1]['cwd'] == d and calls[0][1]['timeout'] == CFG.serve.LEGACY_TIMEOUT_S, calls


def main():
    tests = [test_match, test_gate, test_reasons, test_reason_check, test_second_pass, test_mask_elevation,
             test_switch, test_committed,
             test_omission_record, test_tier_rules_keep, test_omission_by_rule,
             test_runner_gates_and_census, test_runner_merge, test_run_through]
    tests = [t for t in tests if not sys.argv[1:] or t.__name__ in sys.argv[1:]]    # optional: the named tests only
    fails = 0
    for t in tests:
        try:
            t()
            print(f'PASS {t.__name__}')
        except Exception as e:          # noqa: BLE001 - every test runs; the failures are counted
            fails += 1
            print(f'FAIL {t.__name__}: {type(e).__name__}: {str(e)[:2000]}')
    shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(tests) - fails} of {len(tests)} passed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
