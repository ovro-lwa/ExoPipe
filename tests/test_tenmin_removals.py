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
     entries approved by name, each for its own cause (a file with the columns item, cause): an unlisted loss, a listed row
     lost for another cause and a changed file each refuse; an entry nothing lost matches is named in the report;
  5. the committed approvals files (run SLSTB, one ruling each, pinned) and the match radii; the deep and the 10-minute
     files together: each tier's gate passes on exactly its own entries' losses, one ruling approving in both;
  6. the per-LST runner: its gates, its census of production's drop and merge (synthetic and, when present, the real
     files), a merge run through it (each LST's gate, the module value restored), its refusals; scripts.run_through;
  7. the build's deep-omission record (BuildOmission: the named table, its copy and pin, the verdicts, the dropped
     detections), served_view.tier_rules under it (a deep-refused cell passes only on KEEP; the real 11h Red 2024-12-23
     epochgate and 08h 18 MHz 2025-01-02 searchtier cells), and the gate's approvals by the deep-omission rule (OMIT cell,
     wideband member, the counts per LST, band and Stokes in the report and the switch's record);
  8. the gate's approvals of a multiples source left with one detection (one_left_by_rule): each of its five conditions
     holds and fails, the report and the switch's record; and the eight such sources of 19h, with the values of the served
     run, of the finished 19h rebuild and of the committed approvals (EIGHT);
  9. the below-floor list (deep_omission_floor.csv; the exact elevation of served rows, R-GREGG-20261219-ELEVATION-EXACT-ON-
     SERVED-AND-DOC-UPDATE-APPROVED): the reason 'elevation' of a lost row it lists, approved like any other loss; the listed
     detections nobody serves named in the report; the runner's census of the two wrapped functions, the rows it leaves out,
     its refusals, the copy in the build;
  10. why_left, the reasons in the refusal of a label carry: an excluded night (a window date against a list by night), a
     detection still in the catalog and the builder's test that left it off the pages, a removal with and without an
     approval for its own cause.

Run: python3 tests/test_tenmin_removals.py, or pytest. Scratch under tempfile.gettempdir() (TMPDIR)."""
import contextlib
import csv
import hashlib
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
PLAIN = {R0: None}
CHECKED = {RE: 'elevation', **PLAIN}
MC_COLS = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'snr', 'peak_ra', 'peak_dec', 'peak_jy']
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


def mc_row(cid, ra, dec, snr='7.0', peak=None):
    """A master_catalog row: search position (ra, dec), catalog position 0.001 deg east, peak flux 0.1 x S/N Jy."""
    p = cid.split('_')
    return dict(cand_id=cid, lst=p[1], date=p[2], band=p[3], stokes=p[0][0], ra=ra + 0.001, dec=dec, snr=snr, peak_ra=ra,
                peak_dec=dec, peak_jy=round(0.1 * float(snr), 6) if peak is None else peak)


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
                       **dict(dict(grid=grid, frame_header=frame_header,
                                   search_floor=lambda L, b, S_: (25.0, 'the test search record')), **k))


SURV = ['source_id', 'identity_id', 'band', 'ra', 'dec', 'pos_err_arcsec', 'best_snr', 'best_cand_id']


def surv_row(sid, band, members, at, identity=None):
    """A survivors row at its first detection's place (``at`` {cand_id: catalog row}; the source's name when none is in it)."""
    c = next((m for m in members if m in at), None)
    ra, dec = (at[c]['peak_ra'], at[c]['peak_dec']) if c else (15 * (int(sid[1:3]) + int(sid[3:5]) / 60), int(sid[5:8]))
    return dict(source_id=sid, identity_id=sid if identity is None else identity, band=band, ra=ra, dec=dec, pos_err_arcsec=60.0,
                best_snr=8.0, best_cand_id=c or (list(members) or [''])[0])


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
        write_csv(f'{d}/{sub}/{band}_sources_survivors.csv', SURV,
                  [surv_row(s, band, m, {r['cand_id']: r for r in rows}) for s, m in xs])
        at = {r['cand_id']: r for r in rows}
        write_csv(f'{d}/{sub}/{band}_source_members.csv',
                  ['source_id', 'band', 'cand_id', 'det_lst', 'det_date', 'det_ra', 'det_dec'],
                  [{'source_id': s, 'band': band, 'cand_id': c, **({'det_' + k: at[c][n] for k, n in (
                      ('lst', 'lst'), ('date', 'date'), ('ra', 'peak_ra'), ('dec', 'peak_dec'))} if c in at else {})}
                   for s, m in xs for c in m])
    for q, ids in queues.items():
        write(f'{d}/judgements/{q}', '# selection\n' + ''.join(i + '\n' for i in ids))
    return d


def builder(run, stack=(), size=(), below=(), shown=(), band='23MHz', S='I'):
    """The builder's records of ``run``: detections removed by the sigma-stack limit [(cand_id, S/N, local noise ratio)], single
    sources removed by size [(cand_id, S/N, text)] and below 7 sigma [(cand_id, S/N)], and the ``shown`` cand_ids."""
    d, sel, p = f'{run}/source_catalogs_{S}_sb', list(shown) + [x[0] for x in (*stack, *size, *below)], f'{run}/selected_{S}_sb.csv'
    if os.path.isfile(p):           # another band's
        with open(p, newline='') as f:
            sel += [r['cand_id'] for r in csv.DictReader(f)]
    write_csv(p, ['cand_id', 'lst'], [dict(cand_id=c, lst=c.split('_')[1]) for c in sel])
    write_csv(f'{run}/selected_{S}_wb.csv', ['cand_id', 'lst'], [])
    write_csv(f'{d}/{band}_sigma_stack_singleton_removed.csv', ['cand_id', 'snr', 'sstack', 'thr'],
                [dict(cand_id=c, snr=s, sstack=k, thr=round(7 * k, 2)) for c, s, k in stack])
    one = [(f'S{i:02d}', c, s, t) for i, (c, s, t) in enumerate([(c, s, t) for c, s, t in size] + [(c, s, '') for c, s in below])]
    write_csv(f'{d}/{band}_source_members.csv', ['source_id', 'band', 'cand_id'], [(k, band, c) for k, c, _s, _t in one]
                + [('OK', band, c) for c in shown])
    cols = ['source_id', 'band', 'lst_cells', 'best_snr', 'promotion', 'gate_7_8']
    write_csv(f'{d}/{band}_sources_removed_gate78.csv', cols, [(k, band, c.split('_')[1], s, '', t) for k, c, s, t in one if t])
    # the first row of each name is another LST's, with an S/N above the test: the detection's own LST counts
    write_csv(f'{d}/{band}_sources_master.csv', cols, [(k, band, '05h', '30.0', '', '') for k, _c, _s, _t in one]
                + [(k, band, c.split('_')[1], s, '', '') for k, c, s, _t in one] + [('OK', band, '13h', '9.0', '', '')])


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
        return TR.gate(U, served or U, entries, 'SLSTB', checked=checked if checked is not None else PLAIN, radius=RAD,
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


BF_COLS = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'peak_ra', 'peak_dec', 'elevation_deg',
           'elevation_peak_deg']


def bf_row(cid, ra, dec, el=24.9, peak=24.8):
    """A row of the below-floor list: a master_catalog row with its two exact elevations."""
    return dict(mc_row(cid, ra, dec), elevation_deg=f'{el:.4f}', elevation_peak_deg=f'{peak:.4f}')


def test_below_floor_list():
    d = fresh('below_floor')
    S, N, W = reasons_world(d)
    ev = evidence(d)
    rest = tuple(('SLSTB', W(k), R0) for k in range(4, 14) if k != 9) + (('SLSTB', W(3), RE), ('SLSTB', 'V/23MHz:JX', RE))
    # no list: W(9) is a measurement veto, the report has no line of the list
    why, lines = run_gate(d, rest + (('SLSTB', W(9), RE),), N, checked=CHECKED, ev=ev)
    assert f"approval {W(9)} ({RE}) REASON NOT 'elevation'" in why and not any('below the elevation floor' in x for x in lines), why
    # the list: W(9)'s detection of the LST run (renamed), one 60 arcmin from W(12), one nobody serves of another LST
    far, other = 'V1_13h_2025-04-01T12_23MHz_0044', 'I1_06h_2025-01-02T05_Red_8164'
    listed = [bf_row(W(9)[:-4] + '0031', 109.01, 30.0), bf_row(W(4), 104.0, 30.0), bf_row(far, 112.0, 31.0),
              bf_row(other, 90.0, 5.0, 24.5975, 24.5017)]
    write_csv(f'{N}/deep_omission_floor.csv', BF_COLS, listed)
    why = TR.removal_reasons([W(k) for k in (4, 5, 9, 12)], TR.catalog_rows(S), N, RAD, ev, served_run=S)
    assert {k: why[W(k)][0] for k in (4, 5, 9, 12)} == {4: 'elevation', 5: 'conformance', 9: 'elevation', 12: 'not_redetected'}, why
    assert 'deep_omission_floor.csv ' + W(9)[:-4] + '0031 24.9000 deg (at its peak 24.8000 deg)' in why[W(9)][1], why
    # a listed row served now is a lost row like any other: refused without an approval, passed with one for elevation
    why, lines = run_gate(d, rest, N, checked=CHECKED, ev=ev)
    assert 'without an approved entry' in why and W(9) in why, why
    ok, lines = run_gate(d, rest + (('SLSTB', W(9), RE),), N, checked=CHECKED, ev=ev)
    assert ok[0] is True, ok
    # the report: the counts, and by name with cause and elevations each listed detection that is not served; W(4) is
    text = '\n'.join(lines)
    assert 'below the elevation floor (deep_omission_floor.csv): 4 detections listed, in no table of the version; 1 served now' \
        in text and '3 not served now (nothing to approve)' in text, text
    assert f'  not served, elevation: deep_omission_floor.csv {other} 24.5975 deg (at its peak 24.5017 deg)' in lines \
        and not any('not served, elevation' in x and W(4) in x for x in lines), text
    g = gate_in(d, rest + (('SLSTB', W(9), RE),), checked=CHECKED, ev=ev)
    assert g.floor == {}, g.floor
    with patch((SR, 'deep_root', lambda: d)):
        g(N)
    assert g.floor == dict(listed=4, served=1, not_served=sorted([W(9)[:-4] + '0031', far, other])), g.floor
    # the nights the switch left out: named as absent, nothing refused for them
    assert g.left_out == {} and not any(x.startswith('absent: ') for x in g.lines)
    write_csv(f'{N}/nights_left_out.csv', ['lst', 'night', 'directory', 'cand_id', 'band', 'stokes'],
              [dict(lst='23h', night='2026-12-08', directory='/n', cand_id='V1_23h_2026-12-08T01_82MHz_0001', band='82MHz',
                    stokes='V')])
    with patch((SR, 'deep_root', lambda: d)):
        g(N)
    assert g.left_out == {'23h 2026-12-08': dict(detections=['V1_23h_2026-12-08T01_82MHz_0001'], served=[])}, g.left_out
    assert any(x.startswith('absent: the night 23h 2026-12-08, left out') for x in g.lines), g.lines
    os.remove(f'{N}/nights_left_out.csv')
    # a list without its elevation columns refuses
    write_csv(f'{N}/deep_omission_floor.csv', BF_COLS[:-1], listed)
    why, _ = run_gate(d, rest + (('SLSTB', W(9), RE),), N, checked=CHECKED, ev=ev)
    assert isinstance(why, str) and 'elevation_peak_deg' in why, why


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
    # the configured map: CAUSES only (never the bare 'measurement' or 'unexplained', which no removal is checked by)
    for bad in ('x', 'measurement', 'unexplained'):
        assert 'not among' in refuses(TR.reason_checked, types.SimpleNamespace(APPROVALS_REASON_CHECKED_TENMIN={'R': bad})), bad


def test_named_approvals():
    """One entry = one named detection for one named cause (Gregg's answers 1-4 of 2026-12-22): the gate as the switch calls
    it, the entries and their causes from a pinned file of the configuration."""
    RN, X, cc = 'R-TEST-NAMED', 'V1_13h_2025-04-01T02_23MHz_0007', CFG.catalog_conform
    LOCAL, STRUCT = 'measurement/reject_local_snr', 'measurement/mstruct'

    def named(name, rows, ledger=(), extra=(), cols='run,key,ruling,item,cause', chk=None, change='', new_rows=()):
        d, N = review_world('named_' + name, ledger=ledger, extra=extra, new_rows=new_rows)
        text = cols + '\n' + ''.join(','.join(r) + '\n' for r in rows)
        write(f'{d}/items.csv', text)
        pin = hashlib.sha256(text.encode()).hexdigest()
        if change:
            with open(f'{d}/items.csv', 'a') as f:
                f.write(change)
        with patch((SR, '_config_dir', lambda: d), (cc, 'APPROVED_SERVED_REMOVALS', ()),
                   (cc, 'APPROVED_SERVED_REMOVALS_FILES', (('items.csv', pin),)),
                   (CFG.serve, 'SUBLST_REMOVALS_FILES', ()), (CFG.serve, 'SUBLST_REMOVALS_RECORD', None),
                   (cc, 'APPROVALS_REASON_CHECKED_TENMIN', chk or {RN: SR.PER_ENTRY}), (SR, 'deep_root', lambda: d)):
            try:
                g = TR.gate(f'{d}/Run_SLSTB', f'{d}/Run_SLSTB', SR.entries(), radius=RAD, evidence=evidence(d))
                return g(N), g.lines
            except Refusal as e:
                return str(e), []
    row = ('SLSTB', LOST, RN, '1', LOCAL)
    src = ('SLSTB', SRCX, RN, '1', LOCAL)
    veto = [led_row('reject_local_snr', snr=4.1)]
    ok, _ = named('pass', [row, src], veto)
    assert ok[0] is True, ok
    # a loss outside the file refuses: a detection, a source
    why, _ = named('unlisted_row', [row, src], veto, extra=[mc_row(X, 115.0, 25.0)])
    assert 'without an approved entry' in why and X in why, why
    why, _ = named('unlisted_source', [row], veto)
    assert 'without an approved entry' in why and SRCX in why, why
    # a listed detection lost for another cause refuses: the other veto of the same rule, another rule, no record at all
    for name, led, got in (('mstruct', [led_row('mstruct')], 'measurement (v_deep_ledger.csv row at 0.00 arcmin, S/N 7.0: '
                                                             'mstruct)'),
                           ('rowline', [led_row('row-line')], 'row_line'), ('gone', [], 'not_redetected'),
                           ('passes', [led_row('', final=1)], 'unexplained')):
        why, _ = named('cause_' + name, [row, src], led)
        assert f"approval {LOST} ({RN}) REASON NOT '{LOCAL}': the row's removal is {got}" in why \
            and f"no lost member removed by '{LOCAL}'" in why, (name, why)
    ok, _ = named('cause_other', [('SLSTB', LOST, RN, '1', STRUCT), ('SLSTB', SRCX, RN, '1', STRUCT)], [led_row('mstruct')])
    assert ok[0] is True, ok
    ok, _ = named('cause_not_redetected', [('SLSTB', k, RN, '2', 'not_redetected') for k in (LOST, SRCX)])
    assert ok[0] is True, ok
    # a file changed without its pin refuses, before anything is compared
    why, _ = named('changed', [row, src], veto, change=f'SLSTB,{X},{RN},1,{LOCAL}\n')
    assert 'changed without its pin' in why, why
    # an entry whose detection the new version still serves: the switch passes, and the report names it
    ok, lines = named('unused', [row, src, ('SLSTB', A, RN, '1', LOCAL)], veto)
    assert ok[0] is True and '1 unused approvals' in ok[1] and any(A in x and RN in x and 'unused' in x for x in lines), \
        (ok, lines)
    # an entry that names nothing served refuses
    why, _ = named('stale', [row, src, ('SLSTB', X, RN, '1', LOCAL)], veto)
    assert X in why and 'names nothing served' in why, why
    # an entry whose cause nothing could check refuses: none, not a cause (the bare rule, 'unexplained'), under another ruling
    why, _ = named('nocause', [row[:3], src[:3]], veto, cols='run,key,ruling')
    assert LOST in why and 'records no cause' in why, why
    for bad in ('measurement', 'measurement/row-line', 'unexplained', 'elevation/', 'x'):
        why, _ = named('badcause', [row[:4] + (bad,), src], veto)
        assert LOST in why and f"the cause '{bad}' is not one of" in why, (bad, why)
    for chk in ({RN: 'elevation'}, {RN: None}):
        why, _ = named('unread', [row, src], veto, chk=chk)
        assert 'its ruling does not check' in why, (chk, why)
    # nor may a ruling the 10-minute map does not name (a mistyped ID) approve anything
    why, _ = named('unnamed', [row, src], veto, chk={'R-OTHER': SR.PER_ENTRY})
    assert LOST in why and 'APPROVALS_REASON_CHECKED_TENMIN does not name its ruling' in why, why


# ---- 3b. the match's second pass and the record lookups' widened admission (the refactor chat 2026-12-22) -------------
def test_second_pass():
    import numpy as np
    from astropy.io import fits
    R32 = {'32MHz': 10.6}       # half a beam (arcmin), the pixel route's cap 2 radii = 21.2 arcmin; a test pixel is 0.25
    W1 = ('13h', '2025-04-01T01', '32MHz', 'V')       # deg of RA or Dec: 15 arcmin in Dec, 7.5 arcmin of RA at Dec 60

    def row(ra, dec, cra=None, cdec=None, snr='7.0', peak=0.7):
        return W1 + (ra, dec, snr, ra if cra is None else cra, dec if cdec is None else cdec, peak)
    # the served catalog position (search separation 31 arcmin, 2.4 pixels): matched by it; at Dec 60, 1.8 pixels of RA
    # (13.5 arcmin) and exactly 2 pixels (15.0 arcmin), equal peaks: by pixels; 2.4 pixels (18 arcmin): not
    served = {'S1': row(100.0, 30.0, 100.6, 30.0), 'S2': row(105.0, 60.0), 'S3': row(115.0, 60.0), 'S4': row(125.0, 60.0)}
    new = {'N1': row(100.6, 30.0), 'N2': row(105.45, 60.0), 'N3': row(115.5, 60.0), 'N4': row(125.6, 60.0)}
    m = TR.match(served, new, R32, grid, 2.0)
    assert m['map'] == {'N1': 'S1', 'N2': 'S2', 'N3': 'S3'} and not m['ambiguous'] and not m['refused_pixels'], m
    how = {(a, b): h for a, b, h in m['widened']}
    assert how == {('S1', 'N1'): 'catalog position 0.00 arcmin',
                   ('S2', 'N2'): '1.80 pixels, 13.50 arcmin, peak 0.7 vs 0.7 Jy, 0.00 sigma apart (limit 3)',
                   ('S3', 'N3'): '2.00 pixels, 15.00 arcmin, peak 0.7 vs 0.7 Jy, 0.00 sigma apart (limit 3)'}, how
    # a new row the first pass matched takes no part in the second: served S6's catalog position (170.2, 60) lies 6 arcmin
    # from N5 (matched to S5 in the first pass) and from N6 - S6 pairs with N6 alone, not ambiguously
    m = TR.match({'S5': row(170.0, 60.0), 'S6': row(172.0, 60.0, 170.2, 60.0)},
                 {'N5': row(170.0, 60.0), 'N6': row(170.4, 60.0)}, R32, grid, 2.0)
    assert m['map'] == {'N5': 'S5', 'N6': 'S6'} and not m['ambiguous'], m
    # without the grid, or at 0 pixels, only the catalog position widens; a row without a catalog position admits nothing
    assert TR.match(served, new, R32)['map'] == {'N1': 'S1'} == TR.match(served, new, R32, grid, 0.0)['map']
    nan = dict(served, S1=row(100.0, 30.0, float('nan'), float('nan')))
    assert 'N1' not in TR.match(nan, new, R32, grid, 2.0)['map']
    # THE PIXEL ROUTE'S CAP AND FLUX (the review of PR 295): 1.8 pixels of Dec at Dec 30 is 27 arcmin, beyond 2 radii (21.2):
    # not admitted, equal peaks or not; 1.8 pixels of RA at Dec 60 (13.5 arcmin) with the new peak 4.3 x the served
    # (S/N 30 vs 7: 2.3 Jy apart, 3 sigma = 0.42 Jy): not admitted; a peak 0.1 Jy apart (0.66 sigma): admitted; no peak
    # flux on either side: not admitted; S/N unknown: within 25% of the larger peak (0.7 vs 0.8: 12.5%) admitted, 0.7 vs
    # 1.0 (30%) not
    cases = {'cap': (row(130.0, 30.0), row(130.0, 30.45)), 'flux': (row(135.0, 60.0), row(135.45, 60.0, snr='30.0', peak=3.0)),
             'near_flux': (row(140.0, 60.0), row(140.45, 60.0, peak=0.8)),
             'nan_new': (row(145.0, 60.0), row(145.45, 60.0, peak=float('nan'))),
             'no_peak': (row(150.0, 60.0)[:9], row(150.45, 60.0)),
             'frac_ok': (row(155.0, 60.0, snr=''), row(155.45, 60.0, snr='', peak=0.8)),
             'frac_bad': (row(160.0, 60.0, snr=''), row(160.45, 60.0, snr='', peak=1.0))}
    m = TR.match({'S' + k: v[0] for k, v in cases.items()}, {'N' + k: v[1] for k, v in cases.items()}, R32, grid, 2.0)
    assert m['map'] == {'Nnear_flux': 'Snear_flux', 'Nfrac_ok': 'Sfrac_ok'} and not m['ambiguous'], m
    ref = {a: w for a, _b, w in m['refused_pixels']}
    assert set(ref) == {'Scap', 'Sflux', 'Snan_new', 'Sno_peak', 'Sfrac_bad'}, ref
    assert ref['Scap'] == '1.80 pixels; search positions 27.00 arcmin apart, beyond 2 radii (21.20 arcmin)', ref
    assert ref['Sflux'].startswith('1.80 pixels; peak flux inconsistent: peak 0.7 vs 3 Jy, 16.') and \
        'beyond' not in ref['Sflux'], ref
    assert 'no peak flux to compare' in ref['Snan_new'] and 'no peak flux to compare' in ref['Sno_peak'], ref
    assert '30.0% apart (no S/N; limit 25%)' in ref['Sfrac_bad'], ref
    assert {(a, b): h for a, b, h in m['widened']}[('Snear_flux', 'Nnear_flux')].endswith('0.66 sigma apart (limit 3)'), m
    # either side of the limits: 2.83 sigma admitted, 3.54 not (each error 0.1 Jy); 25% admitted, 26% not
    assert TR.flux_consistent(row(0, 0, snr='10.0', peak=1.0), row(0, 0, snr='14.0', peak=1.4))[0] is True
    assert TR.flux_consistent(row(0, 0, snr='10.0', peak=1.0), row(0, 0, snr='15.0', peak=1.5))[0] is False
    ok3 = TR.flux_consistent(row(0, 0, snr='10.0', peak=1.0), row(0, 0, snr='10.0', peak=1.0))
    assert ok3 == (True, 'peak 1 vs 1 Jy, 0.00 sigma apart (limit 3)'), ok3
    assert TR.flux_consistent(row(0, 0, snr='', peak=0.75), row(0, 0, snr='', peak=1.0))[0] is True
    assert TR.flux_consistent(row(0, 0, snr='', peak=0.74), row(0, 0, snr='', peak=1.0))[0] is False
    assert TR.flux_consistent(row(0, 0, snr='0', peak=0.7), row(0, 0, snr='7', peak=0.7))[1].endswith('(no S/N; limit 25%)')
    # the report names each pixel-route pair not admitted
    lines = TR.describe_match(m)
    assert any(x.startswith('  second pass NOT admitted: served Scap - new Ncap (1.80 pixels; search positions') for x in
               lines), lines
    # one to one, never a row the first pass took (Dec 60, 1.8 pixels of RA = 13.5 arcmin): N6 lies within 2 pixels of S5
    # (the first pass's match of N5) and of S6: it pairs with S6, unambiguously; S7, within 2 pixels of N5 only, stays
    # unmatched (N5 is taken)
    m = TR.match({'S5': row(114.0, 60.0), 'S6': row(114.9, 60.0), 'S7': row(113.55, 60.0)},
                 {'N5': row(114.0, 60.0), 'N6': row(114.45, 60.0)}, R32, grid, 2.0)
    assert m['map'] == {'N5': 'S5', 'N6': 'S6'} and not m['ambiguous'] \
        and [x[:2] for x in m['widened']] == [('S6', 'N6')], m
    # two new rows within 2 pixels of one served row, and one new row within 2 pixels of two served rows: AMBIGUOUS
    m = TR.match({'S8': row(117.0, 60.0)}, {'N8a': row(117.45, 60.0), 'N8b': row(116.55, 60.0)}, R32, grid, 2.0)
    assert m['ambiguous'] == [('S8', ['N8a', 'N8b'])], m
    m = TR.match({'S9a': row(120.45, 60.0), 'S9b': row(119.55, 60.0)}, {'N9': row(120.0, 60.0)}, R32, grid, 2.0)
    assert len(m['ambiguous']) == 1 and m['ambiguous'][0][1] == ['N9'], m
    # the gate (the configured pixels, the Evidence's grid): LOST re-detected 1.8 pixels away (27 arcmin, beyond the 14.06
    # arcmin radius, within 2 radii = 28.12 arcmin) is kept; two such re-detections refuse as ambiguous; at 0 pixels it is
    # lost (refused)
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
    assert f'  second pass: served {LOST} = new V1_13h_2025-04-01T02_23MHz_0009 (1.80 pixels, 27.00 arcmin, peak 0.7 vs ' \
        f'0.7 Jy, 0.00 sigma apart (limit 3))' in lines, lines
    why, _ = run_gate(d, (), moved('two', 20.45, 19.55))
    assert 'ambiguously' in why and 'AMBIGUOUS: served ' + LOST in why, why
    with patch((CFG.serve, 'SUBLST_REMOVALS_MATCH_PIXELS', 0)):
        why, _ = run_gate(d, (), moved('near0', 20.45))
    assert 'without an approved entry' in why and LOST in why, why
    # the record lookups admit as the match does: within the radius of the CATALOG position, or within 2 pixels and 2
    # radii (28.12 arcmin): X(5)'s record 2.0 pixels away is 30 arcmin away - not admitted
    e = fresh('second_records')
    X = lambda k: f'V1_13h_2025-04-01T{k:02d}_23MHz_0000'
    S = make_run(f'{e}/Run_SLSTB', [dict(mc_row(X(1), 100.0, 30.0), ra=100.6), mc_row(X(2), 105.0, 30.0),
                                    mc_row(X(3), 108.0, 30.0), mc_row(X(4), 111.0, 30.0), mc_row(X(5), 113.0, 30.0)], {}, {})
    N = make_run(f'{e}/new', [], {}, {})
    write_csv(f'{e}/lst_13h/master_catalog_elevation_floor_fitted.csv', MC_COLS + ['window_elevation_deg'],
              [dict(mc_row('V1_13h_2025-04-01T04_23MHz_0007', 111.0, 30.45), window_elevation_deg='24.9')])
    write_csv(f'{e}/jobs/13h_23MHz_V/v_deep_ledger.csv', ['date', 'ra', 'dec', 'snr', 'final', 'veto_reason'], [
        dict(date='2025-04-01T01', ra=100.6, dec=30.0, snr=7.0, final=0, veto_reason='row-line'),
        dict(date='2025-04-01T02', ra=105.0, dec=30.45, snr=7.0, final=0, veto_reason='row-line'),
        dict(date='2025-04-01T03', ra=108.0, dec=30.6, snr=7.0, final=0, veto_reason='row-line'),
        dict(date='2025-04-01T05', ra=113.0, dec=30.5, snr=7.0, final=0, veto_reason='row-line')])
    cr, lost = TR.catalog_rows(S), [X(k) for k in range(1, 6)]
    why = TR.removal_reasons(lost, cr, N, RAD, evidence(e), served_run=S, pixels=2.0)
    assert {k: why[X(k)][0] for k in range(1, 6)} == {1: 'row_line', 2: 'row_line', 3: 'not_redetected',
                                                      4: 'elevation', 5: 'not_redetected'}, why
    why = TR.removal_reasons(lost, cr, N, RAD, evidence(e), served_run=S)
    assert {k: why[X(k)][0] for k in range(1, 6)} == {1: 'row_line', 2: 'not_redetected', 3: 'not_redetected',
                                                      4: 'not_redetected', 5: 'not_redetected'}, why
    # the master grid: the celestial WCS of a FITS header; a missing file REFUSES
    fits.PrimaryHDU(np.zeros((8, 8), np.float32), header=fits.Header(dict(FRAME_WCS, NAXIS1=8, NAXIS2=8))).writeto(
        f'{e}/grid.fits')
    (x, y), = TR.wcs_grid(f'{e}/grid.fits')([0.05], [0.03])
    assert abs(x - 5.0) < 1e-9 and abs(y - 3.0) < 1e-9, (x, y)
    assert 'is missing' in refuses(TR.wcs_grid, f'{e}/none.fits') and 'is missing' in refuses(TR._grid, '99h', '32MHz')


# ---- 3d. the review of PR 295 (2026-12-22): its cases - the holes it found now refuse ----------------------------------
ENV_R = 'R-GREGG-20261219-ENVELOPE-SIZE-CUT-BELOW-8SIGMA-AND-ON-STOKES-V-APPROVED'
LED_COLS = ['date', 'ra', 'dec', 'snr', 'final', 'veto_reason', 'size_role', 'size_verdict']
N42 = 'V1_13h_2025-04-01T02_23MHz_0042'
SRCX = 'V/23MHz:JX'


def led_row(veto, snr=7.0, final=0, role='', ra=110.0, dec=20.0):
    return dict(date='2025-04-01T02', ra=ra, dec=dec, snr=snr, final=final, veto_reason=veto, size_role=role,
                size_verdict=veto)


def review_world(name, new_rows=(), ledger=(), x=(110.0, 20.0), in_a=False, new_src=None, extra=()):
    """Served: A and LOST at ``x`` (S/N 7; in source JX, or with A in J0640+3000 when ``in_a``); new: A and ``new_rows``;
    the search job's gate ledger of LOST's window ``ledger``."""
    d = fresh('rev_' + name)
    src = ({('source_catalogs_V', '23MHz', 'J0640+3000'): [A, LOST]} if in_a else
           {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'JX'): [LOST]})
    make_run(f'{d}/Run_SLSTB', [mc_row(A, 100.0, 30.0), mc_row(LOST, *x)] + list(extra), src, {})
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0)] + list(new_rows),
                 new_src if new_src is not None else {('source_catalogs_V', '23MHz', 'J0640+3000'): [A]}, {})
    write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', LED_COLS, list(ledger))
    return d, N


def gate_checked(d, N, entries):
    return run_gate(d, tuple(('SLSTB', k, r) for k, r in entries), N, checked=TR.reason_checked())


def test_pixel_route_hides_nothing():
    """The review's finding: LOST, lost to the local-S/N veto (unapproved), was absorbed by an UNRELATED new row of its
    window 1.9 master-grid pixels away (28.5 arcmin, beyond 2 radii = 28.12 arcmin), S/N 30 against 7. Now the pair is not
    admitted (cap and flux, each alone too), whether the new row is in its own source, in LOST's kept source, or in none."""
    veto = [led_row('reject_local_snr', snr=5.1)]
    for name, dec, snr, in_a, src, want in (
            ('hide', 20.0 + 1.9 / GRID_PX, '30.0', False, {N42: 'J0720+2028'}, ('beyond 2 radii', 'peak flux inconsistent')),
            ('hide2', 20.0 + 1.9 / GRID_PX, '30.0', True, {N42: 'J0640+3000'}, ('beyond 2 radii', 'peak flux inconsistent')),
            ('hide3', 20.0 + 1.9 / GRID_PX, '30.0', True, {}, ('beyond 2 radii', 'peak flux inconsistent')),
            ('cap_only', 20.0 + 1.9 / GRID_PX, '7.0', False, {}, ('beyond 2 radii',)),
            ('flux_only', 20.0 + 1.8 / GRID_PX, '30.0', False, {}, ('peak flux inconsistent',))):
        ns = {('source_catalogs_V', '23MHz', 'J0640+3000'): [A] + ([N42] if src.get(N42) == 'J0640+3000' else [])}
        if src.get(N42) == 'J0720+2028':
            ns[('source_catalogs_V', '23MHz', 'J0720+2028')] = [N42]
        d, N = review_world(name, [mc_row(N42, 110.0, dec, snr=snr)], veto, in_a=in_a, new_src=ns)
        out, _ = gate_checked(d, N, [])
        assert isinstance(out, str) and 'without an approved entry' in out and LOST in out, (name, out)
        lines = out.splitlines()        # a refusal carries the report
        nadm = [x for x in lines if x.startswith(f'  second pass NOT admitted: served {LOST} - new {N42}')]
        assert len(nadm) == 1 and all(w in nadm[0] for w in want) and \
            all(w not in nadm[0] for w in {'beyond 2 radii', 'peak flux inconsistent'} - set(want)), (name, nadm)
        assert any(x.startswith(f'  reason {LOST} (NOT APPROVED): measurement') for x in lines), (name, lines)
    # the same row within the cap and of a consistent flux (1.8 pixels, 27 arcmin, S/N 7): kept, as before
    d, N = review_world('kept', [mc_row(N42, 110.0, 20.0 + 1.8 / GRID_PX)], veto, in_a=True,
                        new_src={('source_catalogs_V', '23MHz', 'J0640+3000'): [A, N42]})
    out, lines = gate_checked(d, N, [])
    assert out[0] is True and '0 rows, 0 sources' in out[1], out


def test_equal_cand_id_ambiguity():
    """The review's finding: equal cand_ids paired before any ambiguity count. Served LOST (_0000) and Y (_0001) 7 arcmin
    apart; the new search numbers Y's re-detection _0000: AMBIGUOUS (the gate refuses), not LOST kept and Y lost. Two
    neighbors within the radius that both keep their numbers are ambiguous too: a swap of the numbers looks the same."""
    d = fresh('rev_eqid')
    Y = 'V1_13h_2025-04-01T02_23MHz_0001'
    S = make_run(f'{d}/Run_SLSTB', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 7 / 60)],
                 {('source_catalogs_V', '23MHz', 'J0640+3000'): [A, LOST, Y]}, {})
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0 + 7 / 60)],
                 {('source_catalogs_V', '23MHz', 'J0640+3000'): [A, LOST]}, {})
    m = TR.match(TR.catalog_rows(S), TR.catalog_rows(N), RAD)
    assert m['ambiguous'] == [(LOST, [LOST])] and m['map'][A] == A, m
    out, _ = run_gate(d, (), N)
    assert 'ambiguously' in out and 'AMBIGUOUS: served ' + LOST in out, out
    for name, rows in (('swap', [mc_row(LOST, 110.0, 20.0 + 7 / 60), mc_row(Y, 110.0, 20.0)]),
                       ('both', [mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 7 / 60)])):
        N2 = make_run(f'{d}/{name}', [mc_row(A, 100.0, 30.0)] + rows, {}, {})
        m = TR.match(TR.catalog_rows(S), TR.catalog_rows(N2), RAD)
        assert sorted(a for a, _ in m['ambiguous']) == [LOST, Y], (name, m)
    # one side only: a new row (a new number) within the radius of served LOST, which keeps its number (another new row
    # could be LOST's re-detection); served LOST alone vs new LOST and Y - each side counts
    N4 = make_run(f'{d}/one_new', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 7 / 60)], {}, {})
    S4 = make_run(f'{d}/one_srv', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0)], {}, {})
    m = TR.match(TR.catalog_rows(S4), TR.catalog_rows(N4), RAD)
    assert m['ambiguous'] == [(LOST, [LOST, Y])], m
    # a neighbor beyond the radius: no ambiguity
    N3 = make_run(f'{d}/far', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 20 / 60)], {}, {})
    S3 = make_run(f'{d}/sfar', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 20 / 60)], {}, {})
    m = TR.match(TR.catalog_rows(S3), TR.catalog_rows(N3), RAD)
    assert not m['ambiguous'] and m['map'] == {A: A, LOST: LOST, Y: Y}, m


def test_row_only_wrong_reason_refuses():
    """The review's case: the source kept (A stays), its member LOST lost to the local-S/N veto and listed under the
    ENVELOPE ruling: the row check alone must refuse (the source check does not apply: the source is not lost)."""
    d, N = review_world('rowonly', ledger=[led_row('reject_local_snr', snr=5.1)], in_a=True)
    out, _ = gate_checked(d, N, [(LOST, ENV_R)])
    assert isinstance(out, str) and f"approval {LOST} ({ENV_R}) REASON NOT 'envelope'" in out and 'measurement' in out, out


def test_source_approval_with_member_still_served_refuses():
    """The review's case: served JX = {LOST, Z}; in the new version LOST is lost to the envelope veto and Z is still in the
    catalog. With Z on no source JX is lost, and the envelope did not remove it: REASON NOT ('members still in the
    catalog'). With Z on a source of another name JX is kept under that name (served_removals.compare): the switch passes,
    the source's entry approves nothing and the report says so."""
    Z = 'V1_13h_2025-04-01T03_23MHz_0000'
    d = fresh('rev_still')
    make_run(f'{d}/Run_SLSTB', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(Z, 112.0, 21.0)],
             {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'JX'): [LOST, Z]}, {})
    write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', LED_COLS, [led_row('gaussfit-size', role='gate:envelope')])
    src = {('source_catalogs_V', '23MHz', 'J0640+3000'): [A]}
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0), mc_row(Z, 112.0, 21.0)], src, {})
    out, _ = gate_checked(d, N, [(LOST, ENV_R), (SRCX, ENV_R)])
    assert isinstance(out, str) and f"approval {SRCX} ({ENV_R}) REASON NOT 'envelope'" in out \
        and f'members still in the catalog: {Z}' in out, out
    N1 = make_run(f'{d}/new1', [mc_row(A, 100.0, 30.0), mc_row(Z, 112.0, 21.0)],
                  {**src, ('source_catalogs_V', '23MHz', 'J0730+2100'): [Z]}, {})
    out, lines = gate_checked(d, N1, [(LOST, ENV_R), (SRCX, ENV_R)])
    assert out[0] is True and '1 rows, 0 sources' in out[1] and '2 sources kept (1 renamed), 1 unused approvals' in out[1] \
        and any(SRCX in x and 'unused' in x for x in lines), (out, lines)
    # the control: Z lost too, by the envelope veto as well, both listed: passes
    N2 = make_run(f'{d}/new2', [mc_row(A, 100.0, 30.0)], {('source_catalogs_V', '23MHz', 'J0640+3000'): [A]}, {})
    write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', LED_COLS, [
        led_row('gaussfit-size', role='gate:envelope'),
        dict(led_row('gaussfit-size', role='gate:envelope', ra=112.0, dec=21.0), date='2025-04-01T03')])
    out, _ = gate_checked(d, N2, [(LOST, ENV_R), (Z, ENV_R), (SRCX, ENV_R)])
    assert out[0] is True, out


def test_multi_pages_are_no_retired_fork():
    """The retirement of the deep multiples pages (lib/serve/retired.py) is a deep run's alone: the 10-minute multi pages,
    whose catalogs and queues have the names of the deep fork's, are judged as every other page of the layout."""
    from exopipe.phase3.lib.serve import retired
    assert retired.applies() and 'V_multi' in retired.CATALOGS and 'V_multi' in SR.FORK_CATALOGS
    lay, V, M, X = TR.LAYOUT, 'source_catalogs_V', 'source_catalogs_V_multi', 'V1_13h_2025-04-01T03_23MHz_0000'
    d = fresh('multi_not_fork')

    def state(name, rows, sources, queues=None):
        return SR.read_state(make_run(f'{d}/{name}', rows, sources, queues or {}), layout=lay)
    rows = [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0)]
    # every multi source gone, its detection still on the Stokes V page: lost from its page, not "retired"
    page = {(V, '23MHz', 'J0640+3000'): [A], (V, '23MHz', 'J0720+2000'): [LOST]}
    was, now = state('s1', rows, {**page, (M, '23MHz', 'J0720+2000'): [LOST]}), state('n1', rows, page)
    res = SR.assess(was, now, {}, layout=lay)
    assert res.get('retired') is None and [x['key'] for x in res['sources']] == ['V_multi/23MHz:J0720+2000'] \
        and res['sources'][0]['unshown'] == [LOST] and SR.refuses(res, {}), res
    # the multi queue names sources of the multi catalog, also while the served version holds none of them
    q = {'queue_p3s3_V_multi.txt': ['J0720+2000_13h_2025-04-01T02_23MHz']}
    was, now = state('s2', rows, page, q), state('n2', rows, page)
    res = SR.assess(was, now, {'V_multi/23MHz:J0720+2000': 'R', 'V/23MHz:J0720+2000': 'R'}, layout=lay)
    assert [x['key'] for x in res['queues']] == ['V_multi/23MHz:J0720+2000'] and not res['stale'] \
        and res['unused'] == ['V/23MHz:J0720+2000'], res
    # a detection only a multi source shows is a lost row like that of any page, whatever a removal record says of it
    was, now = (state(n, rows, {**page, (M, '23MHz', 'J0720+2000'): mem}) for n, mem in (('s3', [LOST, X]), ('n3', [LOST])))
    was['removed'] = {X}
    res = SR.compare(was, now, layout=lay)
    assert res['rows'] == {X: [M]} and not res['removed_before'] and res['n_source_only'] == 1 and not res['sources'], res
    # ... and an approval of one that both versions show and the served removal record names is stale (a deep fork's is not)
    was, now = (state(n, rows, {**page, (M, '23MHz', 'J0720+2000'): [LOST, X]}) for n in ('s4', 'n4'))
    was['removed'] = {X}
    assert SR.assess(was, now, {X: 'R'}, layout=lay)['stale'] == [X]
    was['removed'] = set()
    res = SR.assess(was, now, {X: 'R'}, layout=lay)
    assert not res['stale'] and res['unused'] == [X], res


def test_gate_boundaries():
    """Through gate(): the match radius (23 MHz, 14.06 arcmin) at Dec 70, where an RA offset beyond the radius is more than 2
    pixels (the pixel route cannot take it): 13.9 arcmin kept, 14.3 arcmin lost; the 2-pixel tolerance at Dec 60 (a pixel
    of RA 7.5 arcmin, within 2 radii): 2.0 pixels kept, 2.5 pixels lost; and the record lookups' 2 pixels: an envelope
    gate-ledger row 2.0 pixels from LOST makes it an 'envelope' removal, 2.5 pixels away it is 'not_redetected' (REASON NOT
    under the envelope ruling)."""
    import math
    ra_for = lambda arcmin, dec: 110.0 + arcmin / 60.0 / math.cos(math.radians(dec))
    for name, dec, off, kept in (('r_in', 70.0, 13.9, True), ('r_out', 70.0, 14.3, False),
                                 ('p_in', 60.0, None, True), ('p_out', 60.0, None, False)):
        ra = ra_for(off, dec) if off is not None else 110.0 + (2.0 if kept else 2.5) / GRID_PX
        d, N = review_world(name, [mc_row(N42, ra, dec)], x=(110.0, dec), in_a=True,
                            new_src={('source_catalogs_V', '23MHz', 'J0640+3000'): [A, N42]})
        out, lines = gate_checked(d, N, [])
        if kept:
            assert out[0] is True and '0 rows, 0 sources' in out[1], (name, out)
        else:
            assert isinstance(out, str) and 'without an approved entry' in out and LOST in out, (name, out)
    for name, px, want in (('l_in', 2.0, True), ('l_out', 2.5, False)):
        d, N = review_world(name, x=(110.0, 60.0),
                            ledger=[led_row('gaussfit-size', role='gate:envelope', ra=110.0 + px / GRID_PX, dec=60.0)])
        out, lines = gate_checked(d, N, [(LOST, ENV_R), (SRCX, ENV_R)])
        if want:
            assert out[0] is True, (name, out)
        else:
            assert isinstance(out, str) and f"approval {LOST} ({ENV_R}) REASON NOT 'envelope'" in out \
                and 'not_redetected' in out, (name, out)


def test_ledger_tie_refuses():
    """Two gate-ledger rows tie as LOST's record (same position, same S/N) and give different reasons: REFUSED (a tie never
    picks the reason); tied rows that agree: their reason."""
    d, N = review_world('tie', ledger=[led_row('row-line'), led_row('gaussfit-size', role='gate:envelope')])
    S = f'{d}/Run_SLSTB'
    why = refuses(TR.removal_reasons, [LOST], TR.catalog_rows(S), N, RAD, evidence(d), served_run=S)
    assert why and 'tie as the record' in why and 'row_line' in why and 'envelope' in why, why
    out, _ = gate_checked(d, N, [])
    assert isinstance(out, str) and 'tie as the record' in out, out
    d, N = review_world('tie_same', ledger=[led_row('row-line'), led_row('row-line')])
    S = f'{d}/Run_SLSTB'
    assert TR.removal_reasons([LOST], TR.catalog_rows(S), N, RAD, evidence(d), served_run=S)[LOST][0] == 'row_line'
    # not a tie: the closer S/N decides, then the nearer position
    d, N = review_world('tie_no', ledger=[led_row('row-line', snr=7.2), led_row('gaussfit-size', role='gate:envelope',
                                                                              snr=7.1, dec=20.05)])
    S = f'{d}/Run_SLSTB'
    assert TR.removal_reasons([LOST], TR.catalog_rows(S), N, RAD, evidence(d), served_run=S)[LOST][0] == 'envelope'


def test_search_floor():
    """The horizon mask's reason is judged by the floor the search ran with (its record's P3_TENMIN_MIN_ELEVATION): a
    search masked at another floor than catalog_sublst.ELEV_FLOOR_DEG REFUSES; _search_floor reads the record, or the
    configured search floor when the job has none; an unreadable record REFUSES."""
    d, N = review_world('floor', ledger=[led_row('reject_local_snr', snr=5.1)])
    S = f'{d}/Run_SLSTB'
    why = refuses(TR.removal_reasons, [LOST], TR.catalog_rows(S), N, RAD,
                  evidence(d, search_floor=lambda L, b, S_: (20.0, 'rec.json P3_TENMIN_MIN_ELEVATION')), served_run=S)
    assert why and 'masked the horizon below 20 deg (rec.json P3_TENMIN_MIN_ELEVATION), not the floor 25 deg' in why, why
    assert TR.removal_reasons([LOST], TR.catalog_rows(S), N, RAD, evidence(d), served_run=S)[LOST][0] == 'measurement'
    e = fresh('floor_rec')
    arm = CFG.catalog_sublst.ARM
    with patch((CFG.paths, 'SUBLST_ROOT', e)):
        assert TR._search_floor('13h', '23MHz', 'V') == (float(CFG.search_sublst.MIN_ELEVATION_DEG),
                                                         'search_sublst.MIN_ELEVATION_DEG (no search record)')
        p = f'{e}/_records/search/sublst-{arm}_13h_23MHz_V.json'
        write(p, json.dumps({'meta': {'engine': {'env': {'P3_TENMIN_MIN_ELEVATION': '25.0'}}}}))
        assert TR._search_floor('13h', '23MHz', 'V') == (25.0, f'{p} P3_TENMIN_MIN_ELEVATION')
        write(p, json.dumps({'meta': {'engine': {'env': {}}}}))
        assert 'gives no elevation floor' in refuses(TR._search_floor, '13h', '23MHz', 'V')
        write(p, '{not json')
        assert 'gives no elevation floor' in refuses(TR._search_floor, '13h', '23MHz', 'V')
    assert CFG.search_sublst.MIN_ELEVATION_DEG == CFG.catalog_sublst.ELEV_FLOOR_DEG == 25.0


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
    at = lambda f: evidence(d, frame_header=lambda image: hdr, search_floor=lambda L, b, S_: (f, 'the test record'))
    assert TR.removal_reasons([c0], cr, N, RAD, at(el0), served_run=S, floor=el0)[c0][0] == 'row_line'
    assert TR.removal_reasons([c0], cr, N, RAD, at(el0 + 1e-9), served_run=S, floor=el0 + 1e-9)[c0][0] == 'elevation'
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
             (CFG.serve, 'SUBLST_REMOVALS_FILES', ()),
             (cc, 'APPROVALS_REASON_CHECKED_TENMIN', PLAIN), (TR, '_grid', grid), (TR, '_frame_header', frame_header)]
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
            and u.meta['served_removals_page_losses']['counts']['V']['disappear'] == 1 \
            and any('served removals (served_removals_approved)' in n for n in u.notes), (u.status, u.reason, u.meta)
        # a parity switch has no served-removals check (its source is the parity run)
        assert "if not plan.parity:" in open(SB.__file__).read()


# ---- 5. the committed approvals and radii ------------------------------------------------------------------------------
TENMIN_FILES = {'approvals/tenmin_envelope_20261219.csv': ('envelope', 1230, 61),
                'approvals/tenmin_search_tier_20261219.csv': ('search_tier', 92, 23),
                'approvals/tenmin_row_line_20261219.csv': ('row_line', 52, 10),
                'approvals/tenmin_elevation_exact_20261219.csv': ('elevation', 290, 117)}
ITEMS = 'approvals/tenmin_items_20261222.csv'       # Gregg's answers 1-4 of 2026-12-22: {(item, cause): (rows, source keys)}
ITEM_COUNTS = {('1', 'measurement/reject_local_snr'): (34, 3), ('1', 'measurement/mstruct'): (9, 1),
               ('2', 'not_redetected'): (3, 0), ('3', 'elevation'): (1, 1), ('4', 'elevation'): (49, 25)}
NOT_REDETECTED = ('V1_15h_2025-05-01T02_18MHz_0019', 'V1_19h_2025-05-05T05_36MHz_0011', 'V1_23h_2025-09-01T00_73MHz_0041')
MASKED = ('V1_14h_2025-05-07T01_32MHz_0040', 'I1_15h_2025-05-08T05_Green_3782',   # hidden by the new search's mask
          'I1_18h_2025-04-10T05_Green_2312')
# not covered by the elevation ruling as Gregg approved it (review of PR 295, process finding 5), approved by name as item 4
# - rows at 19h (the RESULT never read 19h; two of them hidden by the mask), rows below 25 deg only at the peak position,
# their source keys and the 4 keys not among the RESULT's sources
ITEM_4 = ('V1_19h_2025-04-14T00_41MHz_0000', 'I1_21h_2025-08-27T04_Red_6760', 'I1_19h_2025-05-01T01_46MHz_0012',
           'I1_19h_2025-05-01T01_41MHz_0021', 'I1_00h_2025-09-02T04_36MHz_0568', 'I1_00h_2025-09-03T04_Red_2172',
           'I/27MHz:J0152+4351', 'I/36MHz:J0655+6938', 'I/23MHz:J1202-1021', 'I/36MHz:J1218-0705',
           'I_multi/36MHz:J1218-0705', 'I/Red:J1143-0022', 'I_multi/Red:J1143-0022')
ITEM_3 = ('V1_15h_2025-04-21T02_59MHz_0042', 'V/59MHz:J2054+3339')    # J2054+3339 (24.99 deg)
ITEM_1 = ('V/23MHz:J1516+0702', 'V/23MHz:J0219+6541', 'V/32MHz:J2004+3552', 'V/32MHz:J0900+4638',
          'V1_14h_2025-04-09T03_32MHz_0009', 'V1_14h_2025-05-06T00_32MHz_0036',
          'V1_19h_2025-08-04T00_23MHz_0011', 'V1_19h_2025-08-08T05_23MHz_0032')
DEEP_FILES = ('approvals/elevation_exact_20261219.csv', 'approvals/deep_table_removals_20261222.csv',      # run P3S5
              'approvals/deep_v_size_limits_20261225.csv', 'approvals/deep_table_removals_20261225.csv',
              'approvals/deep_singles_accepted_20261225.csv')
PREPARED = 'approvals/deep_multiples_rows_20261225.csv'       # run P3S5, once Gregg has answered (test_served_removals.multiples_file)
V_LIMITS = 'approvals/tenmin_v_size_limits_20261225.csv'      # Gregg's answer 6 of 2026-12-25: 353 V rows, 41 source keys, and
V_LIMITS_KEYS = '4d08a7c0c3b75770b4afa74d242438d4a2c71298e2e1d240fc9635b906e47467'     # the sha256 of the sorted keys, one a line


def deep_world(d, causes):
    """The deep run P3S5 that serves every key of ``causes`` {row or source key: cause} (a source's one member: a row of its
    cause) and one more row and source, and the new version that keeps only those two, with the judge-again's report naming
    each row's cause. Returns (served, new)."""
    import test_served_removals as TS
    subs = {cat: sub for cat, sub, _s in SR.SOURCE_DIRS}
    rows = {k: v for k, v in causes.items() if ':' not in k}
    src = []
    for i, (k, v) in enumerate(sorted((k, v) for k, v in causes.items() if ':' in k)):
        (cat, rest), mem = k.split('/', 1), sorted(c for c in rows if rows[c] == v)
        src.append((subs[cat], *rest.split(':', 1), rest, [mem[i % len(mem)]], 'candidates/I/x'))
    own = ('source_catalogs_V', '23MHz', 'J0001+0001', 'J0001+0001', ['VD_KEPT'], 'candidates/I/y')
    S = TS.served_run(f'{d}/Run_P3S5', rows=sorted(rows) + ['VD_KEPT'], sources=src + [own])
    N = TS.served_run(f'{d}/new_deep', rows=['VD_KEPT'], sources=[own])
    os.unlink(f'{N}/source_catalogs/23MHz_pages_index_I_fsb.csv')     # a new version holds no product of the retired fork
    TS.judged_again(N, sorted(rows.items()))
    return S, N


def tenmin_world(d, causes):
    """The same for the 10-minute run SLSTB: every row at its own position (1 deg apart in its window), and for each its record:
    the elevation-floor file of its LST, its search job's search-tier record or gate-ledger row; no record for 'not_redetected'.
    A source approved for a test of the builder (PL.SINGLE_TESTS) has one detection of its own, S/N 6.9, which the new catalog
    holds and the builder's record names under that test. Returns (served, new)."""
    subs = {cat: sub for cat, sub, _s in TR.LAYOUT.source_dirs}
    names, at, rows, floor, jobs = {k: v for k, v in causes.items() if ':' not in k}, {}, [], {}, {}
    rejected = {}
    for c, cause in sorted(names.items()):
        _s, L, w, band = c.split('_')[:4]
        n = at[(L, w, band, c[0])] = at.get((L, w, band, c[0]), -1) + 1
        r = mc_row(c, 100.0 + n, 20.0)
        rows.append(r)
        led, excl = jobs.setdefault((L, band, c[0]), ([], set()))
        g = dict(date=w, ra=100.0 + n, dec=20.0, snr=7.0, final=0, veto_reason=cause.split('/')[-1], size_role='', size_verdict='')
        if cause == 'elevation':
            floor.setdefault(L, []).append(dict(r, window_elevation_deg='24.9'))
        elif cause == 'conformance':
            rejected.setdefault(L, []).append(dict(veto='x', cell=f'{L}_{band}', subband=band, stokes=c[0], ra_deg=r['ra'],
                                                   dec_deg=20.0, snr='7.0', cand_id=c, detail=''))
        elif cause == 'search_tier':
            excl.add(w)
        elif cause == 'envelope':
            led.append(dict(g, veto_reason='axis-ratio', size_role='gate:envelope'))
        elif cause != 'not_redetected':
            led.append(dict(g, veto_reason='row-line' if cause == 'row_line' else g['veto_reason']))
    src = {('source_catalogs_V', '23MHz', 'J0640+3000'): [A]}
    new_src, kept = dict(src), []
    for i, (k, v) in enumerate(sorted((k, v) for k, v in causes.items() if ':' in k)):
        (cat, rest), mem = k.split('/', 1), sorted(c for c in names if names[c] == v)
        if v in TR.PL.SINGLE_TESTS:
            assert v == TR.PL.SINGLE_TESTS[2], v
            mem = [f'{cat[0]}1_13h_2025-04-01T01_{rest.split(":")[0]}_09{i:02d}']
            kept.append(mc_row(mem[0], 100.0 + i, 40.0, snr='6.9'))
        src[(subs[cat], *rest.split(':', 1))] = [mem[i % len(mem)]]
    S = make_run(f'{d}/Run_SLSTB', [mc_row(A, 100.0, 30.0)] + rows + kept, src, {})
    N = make_run(f'{d}/new_10min', [mc_row(A, 100.0, 30.0)] + kept, new_src, {})
    for r in kept:
        builder(N, below=[(r['cand_id'], r['snr'])], band=r['band'], S=r['stokes'])
    for L, rs in rejected.items():
        write_csv(f'{d}/lst_{L}/{TR.REJECTED}', list(rs[0]), rs)
    for L, rs in floor.items():
        write_csv(f'{d}/lst_{L}/{TR.ELEVATION_FILES[1]}', MC_COLS + ['window_elevation_deg'], rs)
    for (L, band, s), (led, excl) in jobs.items():
        J = f'{d}/jobs/{L}_{band}_{s}'
        write_csv(f'{J}/{TR.LEDGER}', LED_COLS, led)
        if excl:
            write_csv(f'{J}/refusals/{L}_{band}{TR.SEARCHTIER}', None,
                      [[L, band, w, s, '0.9', '0.5', 'ratio2xmedian', 'utc'] for w in sorted(excl)], header=False)
    return S, N


def test_both_tiers_approvals_together():
    """The configuration's approvals as committed, the deep files and the 10-minute files together (the coordinator
    2026-12-22): one ruling (R-GREGG-20261222-ELEVEN-ANSWERS-...) approves removals of both tiers by different causes, and
    each tier's gate, as its switch calls it (the configured entries and maps), passes when exactly its own entries' losses
    happen for their causes. An entry of one tier with a cause of the other refuses its own gate, not the other's."""
    cc = CFG.catalog_conform
    d = fresh('both_tiers')
    # the deep entries for detections that the catalog keeps (the lists of 2026-12-25: 'singles', 'detections') are judged by the
    # builder's records, which these worlds do not hold (test_served_removals.test_off_page_causes)
    every = tuple(e for e in SR.entries() if e[3:4] not in [(c,) for c in SR.OFF_PAGE])
    deep, tenmin = SR.causes(every, 'P3S5', SR.reason_checked()), TR.causes(SR.entries())
    assert TR.causes(SR.entries(), 'Run_SLSTB') == tenmin        # a run is named by its label or its directory
    with patch((SR, 'deep_root', lambda: d)):
        for lab in ('P3S5', 'SLSTB'):
            os.makedirs(f'{d}/Run_{lab}')
        ad, at = SR.approvals(every, 'P3S5'), SR.approvals(SR.entries(), 'SLSTB')
        shared = {r for r in ad.values() if r in at.values()}
        assert any(r.startswith('R-GREGG-20261222-ELEVEN-ANSWERS-') for r in shared), shared
        # every entry of both tiers is approved for one cause (the seven of 2026-12-11 for the table)
        assert set(deep) == set(ad) and set(tenmin) == set(at)
        Sd, Nd = deep_world(d, deep)
        St, Nt = tenmin_world(d, tenmin)

        def run(ents):
            out = []
            for g, new in ((SR.gate(Sd, Sd, ents, 'P3S5'), Nd),
                           (TR.gate(St, St, ents, 'SLSTB', evidence=evidence(d)), Nt)):
                try:
                    out.append(g(new)[1])
                except Refusal as e:
                    out.append('REFUSED ' + str(e))
            return out
        # a source of the deep multiples fork has two keys, of its tier catalog and of the pages' view, and is counted once
        # (retired.split); the 10-minute multiples pages are pages of their own
        n = [(sum(':' not in k for k in a), sum(':' in k and not (deep_run and k.split('/')[0].endswith('_multi')) for k in a))
             for a, deep_run in ((ad, True), (at, False))]
        assert n[0][1] < sum(':' in k for k in ad), n
        for got, (rows, sources) in zip(run(every), n):
            assert not got.startswith('REFUSED') and f'{rows} rows, {sources} sources and 0 queue entries no longer served, ' \
                'each approved' in got.replace('\n', ' ') and '0 unused approvals' in got, got[:1500]
        # a deep entry with a cause only the 10-minute tier has, and the reverse: its own tier's switch refuses, only it
        ruling = next(r for r in shared if r.startswith('R-GREGG-20261222-ELEVEN-ANSWERS-'))
        for label, key, cause, i in (('P3S5', 'VD_X', 'measurement/mstruct', 0), ('P3S5', 'VD_X', 'not_redetected', 0),
                                     ('SLSTB', 'V1_X', 'table', 1)):
            got = run(every + ((label, key, ruling, cause),))
            assert got[i].startswith('REFUSED') and f"the cause '{cause}' is not one of" in got[i] \
                and not got[1 - i].startswith('REFUSED'), (label, cause, [g[:600] for g in got])
        # each gate still judges its own entries: one listed row lost for another cause refuses
        k = min(k for k in deep if ':' not in k and deep[k] == 'table')
        judged = {c: v for c, v in {**{c: 'table' for c in ad}, **deep, k: 'noise'}.items() if ':' not in c}
        import test_served_removals as TS
        TS.judged_again(Nd, sorted(judged.items()))
        k2 = min(k for k in tenmin if ':' not in k and tenmin[k] == 'measurement/mstruct')
        _s, L, w, band = k2.split('_')[:4]
        led = f'{d}/jobs/{L}_{band}_{k2[0]}/{TR.LEDGER}'
        with open(led) as f:
            text = f.read()
        assert ',mstruct,' in text, led
        write(led, text.replace(',mstruct,', ',row-line,'))
        got = run(every)
        assert f"approval {k} ({ad[k]}) REASON NOT 'table': the row's removal is noise" in got[0] \
            and f"approval {k2} ({at[k2]}) REASON NOT 'measurement/mstruct': the row's removal is row_line" in got[1], \
            [g[:900] for g in got]
        # the Stokes V size limits' entries (R-GREGG-20261225-THIRTEEN-ANSWERS-...) approve removals by the limits only: every
        # listed row and source of a tier lost for another cause is refused by name (the same ruling approves the 10-minute
        # tier's other causes too, tenmin_answers_20261225.csv: test_tenmin_page_losses.py) - and the same ruling's deep table
        # entries (its answers 3 and 4) pass when the table made them
        LV = {i: sorted(k for k, r in a.items() if r.startswith('R-GREGG-20261225-THIRTEEN-ANSWERS-') and v.get(k) == c)
              for i, (a, v, c) in enumerate(((ad, deep, 'size'), (at, tenmin, 'envelope')))}
        tables = {k for k, r in ad.items() if r.startswith('R-GREGG-20261225-THIRTEEN-ANSWERS-') and deep.get(k) == 'table'}
        assert [len(LV[0]), len(LV[1]), len(tables)] == [148, 394, 833], ({i: len(v) for i, v in LV.items()}, len(tables))
        TS.judged_again(Nd, sorted((c, 'table' if c in LV[0] else v) for c, v in {**{c: 'table' for c in ad}, **deep}.items()
                                   if ':' not in c))
        for k3 in LV[1]:
            if ':' not in k3:
                _s, L, w, band = k3.split('_')[:4]
                led = f'{d}/jobs/{L}_{band}_{k3[0]}/{TR.LEDGER}'
                with open(led) as f:
                    text = f.read()
                write(led, text.replace(',axis-ratio,', ',mstruct,'))
        got = run(every)
        for i, rule in ((0, 'size'), (1, 'envelope')):
            miss = [k for k in LV[i] if f"approval {k} (" not in got[i] or f"REASON NOT '{rule}'" not in
                    got[i].split(f'approval {k} (', 1)[1].split('\n', 1)[0]]
            assert got[i].startswith('REFUSED') and not miss, (rule, len(miss), miss[:5], got[i][:900])
        assert not [k for k in tables if f'approval {k} (' in got[0]], got[0][:900]


def test_committed():
    cc = CFG.catalog_conform
    files = dict(cc.APPROVED_SERVED_REMOVALS_FILES)
    assert set(TENMIN_FILES) <= set(files), files
    chk = TR.reason_checked()
    more = CFG.serve.SUBLST_REMOVALS_REASON_CHECKED              # its files and entries: test_tenmin_page_losses.test_committed
    assert chk == {**cc.APPROVALS_REASON_CHECKED_TENMIN, **more} and set(chk.values()) == {
        v[0] for v in TENMIN_FILES.values()} | {SR.PER_ENTRY}, chk
    for rel, (rule, n_rows, n_keys) in TENMIN_FILES.items():
        es = SR.file_entries(((rel, files[rel]),))
        rulings = {e[2] for e in es}
        assert {e[0] for e in es} == {'SLSTB'} and len(rulings) == 1 and chk[rulings.pop()] == rule, (rel, es[:3])
        keys = [e[1] for e in es]
        assert sum('/' in k and ':' in k for k in keys) == n_keys and len(keys) - n_keys == n_rows, (rel, len(keys))
        assert all(k.split('_')[0] in ('V1', 'I1') for k in keys if '/' not in k), rel
    # the rows approved by name (Gregg's answers 1-4 of 2026-12-22): exactly 96 detections and 30 source keys, each with its
    # item and its own cause; none of them is in the files of the rulings by rule
    assert set(files) - {PREPARED} == set(TENMIN_FILES) | {ITEMS, V_LIMITS} | set(DEEP_FILES), files
    es = SR.file_entries(((V_LIMITS, files[V_LIMITS]),))       # the Stokes V size limits: V rows of the nine LSTs, cause 'envelope'
    keys, nine = [e[1] for e in es], {L for L, r in CFG.search_sublst.SIZE_RULE_BY_LST.items() if r == 'envelope'}
    assert {(e[0], e[3]) for e in es} == {('SLSTB', 'envelope')} and {chk[e[2]] for e in es} == {SR.PER_ENTRY} \
        and all(e[2].startswith('R-GREGG-20261225-THIRTEEN-ANSWERS-') for e in es), es[:3]
    assert sum('/' in k for k in keys) == 41 and len(keys) == 353 + 41 and hashlib.sha256('\n'.join(sorted(keys)).encode()
                                                                                         ).hexdigest() == V_LIMITS_KEYS, len(keys)
    assert all(k.split('/')[0] in ('V', 'V_multi') if '/' in k else k.startswith('V1_') and k.split('_')[1] in nine for k in keys)
    es = SR.file_entries(((ITEMS, files[ITEMS]),))
    with open(os.path.join(SR._config_dir(), ITEMS), newline='') as f:
        cau = {(r['run'], r['key']): (r['item'], r['cause']) for r in csv.DictReader(f)}
    rulings = {e[2] for e in es}
    assert len(rulings) == 1 and chk[next(iter(rulings))] == SR.PER_ENTRY and next(iter(rulings)).startswith(
        'R-GREGG-20261222-ELEVEN-ANSWERS-'), rulings
    assert {('SLSTB', e[1]): e[3] for e in es} == {k: v[1] for k, v in cau.items()} and len(es) == 126 \
        and TR.LABEL == 'SLSTB', (len(es), len(cau))
    cnt = {}
    for (_r, k), v in cau.items():
        n = cnt.setdefault(v, [0, 0])
        n['/' in k] += 1
    assert {k: tuple(v) for k, v in cnt.items()} == ITEM_COUNTS, cnt
    for item, keys in (('1', ITEM_1), ('2', NOT_REDETECTED), ('3', ITEM_3), ('4', ITEM_4)):
        assert {cau[('SLSTB', k)][0] for k in keys} == {item}, (item, [k for k in keys if cau[('SLSTB', k)][0] != item])
    # the run labels are checked against a root that holds exactly the two runs the committed entries may name
    d = fresh('committed_roots')
    for lab in ('P3S5', TR.LABEL):
        os.makedirs(f'{d}/Run_{lab}')
    with patch((SR, 'deep_root', lambda: d)):
        apr = SR.approvals(SR.entries(), TR.LABEL)
    want = TR.causes(SR.entries())
    assert set(want) == set(apr) and {k: want[k] for _r, k in cau} == {k: v[1] for (_r, k), v in cau.items()}
    byrule = {e[1] for rel in TENMIN_FILES for e in SR.file_entries(((rel, files[rel]),))}
    assert not byrule & {k for _r, k in cau}, byrule & {k for _r, k in cau}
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
OM_COLS = ['lst', 'band', 'night', 'stokes', 'gates', 'deep_attempt', 'verdict', 'reason']
PIN_ATTEMPT, TABLE_TAG = '20261201T000000', '20261201T020000'     # the pin's attempt; the table's tag 2 h later (in order)
DROP_COLS = ['kind', 'lst', 'stokes', 'view', 'source_id', 'band', 'cand_id', 'night', 'why', 'detail']


def omission_record(B, cells, dropped=(), table=None, summary=None):
    """B's deep-omission record: the decision table ``cells`` [(lst, band, night, stokes, verdict[, gates[, deep_attempt]])]
    (gates 'searchtier' and tag TABLE_TAG unless given) written outside B (``table``) and copied into B, the summary naming
    it, B/deep_omission_dropped.csv of ``dropped`` (dicts). Returns the table's path."""
    table = table or os.path.join(os.path.dirname(B), 'decisions', f'deep_omission_{os.path.basename(B)}.csv')
    rows = [dict(lst=c[0], band=c[1], night=c[2], stokes=c[3], verdict=c[4], gates=c[5] if len(c) > 5 else 'searchtier',
                 deep_attempt=c[6] if len(c) > 6 else TABLE_TAG, reason='test') for c in cells]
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
    keeps = lambda o, c, gate='searchtier', attempt=PIN_ATTEMPT: o.keeps(c, gate, attempt)[0]
    # KEEP only when every decision row of the cell is KEEP
    assert keeps(om, K('23MHz')) and keeps(om, K('41MHz')) and not keeps(om, K('27MHz')) and not keeps(om, K('32MHz')) \
        and not keeps(om, K('36MHz')) and not keeps(om, K('46MHz')) and not keeps(om, ('13h', '23MHz', '2025-04-01', 'I'))
    # ... of the pin's refusal: its gate judged, the table's tag at or after the pin's attempt and within 24 h
    assert not keeps(om, K('23MHz'), 'epochgate') and not keeps(om, K('23MHz'), attempt='20261201T020001') \
        and not keeps(om, K('23MHz'), attempt='20261130T015959') and keeps(om, K('23MHz'), attempt='20261130T020000')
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
        assert o.problem and words in o.problem and not keeps(o, K('23MHz')) \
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
    assert o.problem and 'the pin' in o.problem and not keeps(o, K('23MHz')), o.problem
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
def gate_inputs_stub(CT):
    """Production's gate_inputs replaced by a stand-in with the elevation floor alone, and tests_sublst._legacy (``CT``) by a
    no-op: the content test's own code runs without production's code roots."""
    stub = types.ModuleType('gate_inputs')
    stub.TENMIN_ELEV_FLOOR_DEG = 25.0
    had = sys.modules.get('gate_inputs')
    sys.modules['gate_inputs'] = stub
    try:
        with patch((CT, '_legacy', lambda name: '')):
            yield
    finally:
        if had is None:
            sys.modules.pop('gate_inputs', None)
        else:
            sys.modules['gate_inputs'] = had


@contextlib.contextmanager
def tier_rules_stub(refused, flux=None, attempt=PIN_ATTEMPT):
    """phase3_tier_rules stubbed: deep_search_refused -> ``refused`` {(lst, night, band, S): gate}; deep_search_published ->
    'node,<attempt>' for each refused (LST_band, S) (``attempt`` a str, or {(lst, band, S): tag}); flux_scale_failed ->
    ``flux`` {(lst, night, band): why}; env.legacy a no-op."""
    from exopipe.phase3.core import env
    stub = types.ModuleType('phase3_tier_rules')
    stub.deep_search_refused = lambda lst, date, band, S_: refused.get((lst, date, band, S_), '')
    stub.deep_search_published = lambda: {(f'{l}_{b}', S_): 'lwacalim07,' + (attempt if isinstance(attempt, str) else
                                                                              attempt.get((l, b, S_), ''))
                                          for l, _n, b, S_ in refused}
    stub.flux_scale_failed = lambda lst, date, band: (flux or {}).get((lst, date, band), '')
    stub.DEEP_REFUSALS = 'stub pin'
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
    cells = [c[:4] + (g,) for g, cs in REAL.items() for c in cs]                  # (lst, band, night, S, the pin's gate)
    refused = {(l, n, b, S_): g for l, b, n, S_, g in cells}
    VI = tier_view(U, 'I', [('J1100+3000', 'Red', REAL['epochgate'][0][4]), ('J1101+3000', 'Red',
                                                                            'I1_12h_2025-01-01T00_Red_0001')])
    VV = tier_view(U, 'V', [('J1100+3000', 'Red', REAL['epochgate'][1][4]), ('J0709+1011', '18MHz', REAL['searchtier'][0][4])])

    def keep(v='KEEP', gate=None, tag=TABLE_TAG, only=None):
        """The record of every cell: verdict ``v`` with the pin's gate (or ``gate``) and ``tag``; ``only``: a Stokes."""
        omission_record(U, [(l, b, n, S_, v if only in (None, S_) else 'KEEP', gate or g if only in (None, S_) else g,
                             tag if only in (None, S_) else TABLE_TAG) for l, b, n, S_, g in cells])

    def run(V, **ctx):
        with tier_rules_stub(refused, ctx.pop('flux', None), ctx.pop('attempt', PIN_ATTEMPT)):
            return TT.tier_rules(V, tier='sublst', **ctx)
    # no record: the deep-refused detections fail (tier rule 3 alone), the others pass
    r = run(VI)
    assert r[0] is False and r[1] == 1 and 'epochgate; deep omission no deep-omission record' in r[2], r
    # the served record: KEEP ("passes both") of the pin's refusal - every detection passes, the keeps counted
    keep()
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
        keep(v, only='V')
        r = run(VV)
        assert r[0] is False and r[1] == 2 and words in r[2] and 'searchtier' in r[2], (v, r)
        assert run(VI)[0] is True
    omission_record(U, [c[:4] + ('KEEP', c[4]) for c in cells] + [('08h', '18MHz', '2025-01-02', 'V', 'OMIT')])
    r = run(VV)
    assert r[0] is False and r[1] == 1 and 'verdict KEEP;OMIT' in r[2], r
    omission_record(U, [c[:4] + ('KEEP', c[4]) for c in cells if c[3] == 'I'])
    r = run(VV)
    assert r[0] is False and r[1] == 2 and 'deep omission: no row' in r[2], r
    # the KEEP judged another gate than the pin's (review of PR 295, item 4): it does not keep the pin's refusal
    keep(gate='rmsgate', only='V')
    r = run(VV)
    assert r[0] is False and r[1] == 2 and "judged gates rmsgate, not the pin's gate" in r[2], r
    assert run(VI)[0] is True
    keep(gate='rmsgate;searchtier;epochgate', only='V')
    assert run(VV)[0] is True
    # the ordering check: the table's tag at or after the pin's attempt and within 24 h (equal and +24 h: kept; 1 s
    # before or 1 s past 24 h, no tag, or a pin with no attempt: removed)
    for tag, ok in ((PIN_ATTEMPT, True), ('20261202T000000', True), ('20261130T235959', False),
                    ('20261202T000001', False), ('', False), ('2026-12-01', False)):
        keep(tag=tag, only='V')
        r = run(VV)
        assert (r[0] is True) is ok and (ok or (r[1] == 2 and 'not at or after' in r[2])), (tag, r)
    keep()
    r = run(VV, attempt='')
    assert r[0] is False and r[1] == 2 and 'the pin names no attempt tag' in r[2], r
    r = run(VV, attempt={('11h', 'Red', 'V'): PIN_ATTEMPT, ('08h', '18MHz', 'V'): '20261201T020001'})
    assert r[0] is False and r[1] == 1 and 'not at or after the pin\'s attempt 20261201T020001' in r[2], r   # per cell
    keep()
    write(f'{U}/{TR.OMISSION_TABLE}', open(f'{U}/{TR.OMISSION_TABLE}').read() + '\n')
    r = run(VV)
    assert r[0] is False and r[1] == 2 and 'is not the decision table' in r[2], r


def test_tier_rule3_keep():
    """The catalog's tier rule 3 (tier_sublst.tier_rule3, the per-LST stage) keeps a refused cell the pinned deep-omission
    table keeps - the pin's gate judged, the tag in order - and removes the others naming why; a table that is not the
    pinned one refuses; the content test recomputes the same rule (review of PR 295, blocker 1)."""
    from exopipe.phase3.core.record import Refusal as Ref
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    from exopipe.phase3.lib.catalog.wraps import omission_keep as OK
    d = fresh('rule3keep')
    U = f'{d}/lst_11h'
    hdr = ['cand_id', 'lst', 'date', 'band', 'stokes']
    cat = [dict(cand_id=f'V{i}', lst='11h', date=f'{n}T03', band=b, stokes='V') for i, (b, n) in enumerate(
        [('Red', '2024-12-23'), ('18MHz', '2025-01-02'), ('23MHz', '2025-01-03'), ('27MHz', '2025-01-04')])]
    write_csv(f'{U}/master_catalog.csv', hdr, cat)
    refused = {('11h', '2024-12-23', 'Red', 'V'): 'epochgate', ('11h', '2025-01-02', '18MHz', 'V'): 'searchtier',
               ('11h', '2025-01-03', '23MHz', 'V'): 'searchtier'}
    table = f'{d}/deep_omission_test.csv'
    write_csv(table, OM_COLS, [dict(lst='11h', band='Red', night='2024-12-23', stokes='V', gates='epochgate',
                                    deep_attempt=TABLE_TAG, verdict='KEEP', reason='t'),
                               dict(lst='11h', band='18MHz', night='2025-01-02', stokes='V', gates='rmsgate',
                                    deep_attempt=TABLE_TAG, verdict='KEEP', reason='t'),
                               dict(lst='11h', band='23MHz', night='2025-01-03', stokes='V', gates='searchtier',
                                    deep_attempt=TABLE_TAG, verdict='OMIT', reason='t')])
    kt = OK.KeepTable(table)
    with tier_rules_stub(refused):
        note = TS.tier_rule3(U, d, kt=kt)
    kept = [r['cand_id'] for r in csv.DictReader(open(f'{U}/master_catalog.csv'))]
    gone = {r['cand_id']: r for r in csv.DictReader(open(f'{U}/master_catalog_deepsearch_refused.csv'))}
    held = list(csv.DictReader(open(f'{U}/{TS.RULE3_KEPT}')))
    assert kept == ['V0', 'V3'] and sorted(gone) == ['V1', 'V2'] and [r['cand_id'] for r in held] == ['V0'], (kept, gone)
    assert held[0]['deep_search_gate'] == 'epochgate' and 'deep omission KEEP (gate epochgate' in held[0]['deep_omission']
    assert gone['V1']['deep_search_gate'] == 'searchtier' and "not the pin's gate searchtier" in gone['V1']['deep_omission']
    assert 'verdict OMIT' in gone['V2']['deep_omission'] and '2 of 4 detections removed' in note \
        and '1 of refused cells kept' in note, (gone, note)
    # the configured pin: the table at TIER_RULE3_KEEP_TABLE with TIER_RULE3_KEEP_SHA256, refused otherwise
    c = CFG.catalog_sublst
    with patch((c, 'TIER_RULE3_KEEP_TABLE', table), (c, 'TIER_RULE3_KEEP_SHA256', kt.sha256)):
        assert TS.keep_table().problem is None
    write_csv(f'{U}/master_catalog.csv', hdr, cat)
    with patch((c, 'TIER_RULE3_KEEP_TABLE', table), (c, 'TIER_RULE3_KEEP_SHA256', '0' * 64)), tier_rules_stub(refused):
        try:
            TS.tier_rule3(U, d)
            raise AssertionError('tier rule 3 ran on a table that is not the pinned one')
        except Ref as e:
            assert 'tier rule 3: the deep-omission table' in str(e) and 'the pin 0000' in str(e), e
    assert len(list(csv.DictReader(open(f'{U}/master_catalog.csv')))) == 4         # nothing written
    # the content test recomputes the rule (production's gate_inputs is a stand-in: the floor alone is read here)
    from exopipe.phase3.lib.catalog import tests_sublst as CT
    with gate_inputs_stub(CT), tier_rules_stub(refused):
        TS.tier_rule3(U, d, kt=kt)
        with patch((c, 'TIER_RULE3_KEEP_TABLE', table), (c, 'TIER_RULE3_KEEP_SHA256', kt.sha256)):
            got = [CT.tier_rules_recomputed(f'{U}/{n}') for n in ('master_catalog_deepsearch_refused.csv', TS.RULE3_KEPT)]
            assert all(g[0] is True for g in got), got
            # master_catalog.csv: the kept row of the KEEP cell (V0) passes; a refused row the table does not keep fails
            write_csv(f'{U}/master_catalog.csv', hdr + ['ra', 'dec'], [dict(r, ra='10', dec='60') for r in cat[:1] + cat[3:]])
            hi = lambda ops, rows, times=None: ([60.0] * len(rows), [])            # noqa: E731 - all above the floor
            with patch((TS, 'window_exact_elevations', hi)):
                mc = CT.tier_rules_recomputed(f'{U}/master_catalog.csv', tier='sublst')
                assert mc[0] is True and '0 deep-search refused' in mc[2], mc
                write_csv(f'{U}/master_catalog.csv', hdr + ['ra', 'dec'], [dict(r, ra='10', dec='60') for r in cat])
                mc = CT.tier_rules_recomputed(f'{U}/master_catalog.csv', tier='sublst')
                assert mc[0] is False and '2 deep-search refused' in mc[2] and "'V1'" in mc[2] and "'V0'" not in mc[2], mc
            # a kept row moved to the removed file, or a refused row the table does not keep back in the kept record: fail
            write_csv(f'{U}/master_catalog_deepsearch_refused.csv', hdr + ['deep_search_gate', 'deep_omission'],
                      list(gone.values()) + [dict(held[0])])
            write_csv(f'{U}/{TS.RULE3_KEPT}', hdr + ['deep_search_gate', 'deep_omission'], held + [gone['V1']])
            bad = [CT.tier_rules_recomputed(f'{U}/{n}') for n in ('master_catalog_deepsearch_refused.csv', TS.RULE3_KEPT)]
            assert bad[0][0] is False and '1 not satisfying it' in bad[0][2] and "'V0'" in bad[0][2] \
                and bad[1][0] is False and "'V1'" in bad[1][2], bad
            # the kept record's accounting (13h staged build, 2026-12-22: 15 kept rows the elevation floor removed): every
            # kept row once in master_catalog.csv or in one removal list of a rule after tier rule 3, never in the refused
            # file - counts per list in the text
            write_csv(f'{U}/master_catalog_deepsearch_refused.csv', hdr + ['deep_search_gate', 'deep_omission'],
                      list(gone.values()))
            write_csv(f'{U}/{TS.RULE3_KEPT}', hdr + ['deep_search_gate', 'deep_omission'], held)
            fl = f'{U}/master_catalog_elevation_floor.csv'

            def kept_case(master, floor, fluxscale=None):
                write_csv(f'{U}/master_catalog.csv', hdr, [r for r in cat if r['cand_id'] in master])
                if fluxscale is not None:
                    write_csv(f'{U}/master_catalog_fluxscale_refused.csv', hdr + ['flux_scale_rule'],
                              [dict(r, flux_scale_rule='t') for r in cat if r['cand_id'] in fluxscale])
                if floor is None:
                    if os.path.exists(fl):
                        os.remove(fl)
                else:
                    write_csv(fl, hdr + ['window_elevation_deg'], [dict(r, window_elevation_deg='24.10') for r in cat
                                                                    if r['cand_id'] in floor])
                return CT.tier_rules_recomputed(f'{U}/{TS.RULE3_KEPT}')
            r = kept_case(['V0', 'V3'], [])
            assert r[0] is True and r[1] == 1 and '1 in master_catalog.csv, 0 in master_catalog_fluxscale_refused.csv, ' \
                '0 in master_catalog_elevation_floor.csv; 0 in none of them, 0 in two or more, 0 also in' in r[2] \
                and 'not written: master_catalog_fluxscale_refused.csv' in r[2], r
            # the conformance removed the kept row later: judged by the catalog as tier rules left it (ctx asrun) it passes
            r = kept_case(['V3'], [])
            assert r[0] is False and '1 in none of them' in r[2], r
            write_csv(f'{U}/master_catalog_asrun.csv', hdr, [r for r in cat if r['cand_id'] in ('V0', 'V3')])
            r = CT.tier_rules_recomputed(f'{U}/{TS.RULE3_KEPT}', asrun=True)
            assert r[0] is True and '1 in master_catalog_asrun.csv, 0 in ' in r[2], r
            os.remove(f'{U}/master_catalog_asrun.csv')
            r = kept_case(['V3'], ['V0'])                          # removed by the elevation floor after tier rule 3: passes
            assert r[0] is True and '0 in master_catalog.csv, 0 in master_catalog_fluxscale_refused.csv, 1 in ' \
                'master_catalog_elevation_floor.csv; 0 in none of them' in r[2], r
            r = kept_case(['V3'], None)                            # in no file: fails
            assert r[0] is False and '1 in none of them e.g. [\'V0\']' in r[2] \
                and 'not written: master_catalog_fluxscale_refused.csv, master_catalog_elevation_floor.csv' in r[2], r
            r = kept_case(['V0', 'V3'], ['V0'])                    # in two files: fails
            assert r[0] is False and '1 in master_catalog.csv' in r[2] and '1 in master_catalog_elevation_floor.csv' \
                in r[2] and '1 in two or more e.g. [\'V0\']' in r[2] and '0 in none of them' in r[2], r
            write_csv(f'{U}/master_catalog_deepsearch_refused.csv', hdr + ['deep_search_gate', 'deep_omission'],
                      list(gone.values()) + [dict(held[0])])
            r = kept_case(['V0', 'V3'], [])                        # kept AND in the refused file: fails
            assert r[0] is False and '0 in none of them, 0 in two or more, 1 also in ' \
                'master_catalog_deepsearch_refused.csv e.g. [\'V0\']' in r[2], r
            write_csv(f'{U}/master_catalog_deepsearch_refused.csv', hdr + ['deep_search_gate', 'deep_omission'],
                      list(gone.values()))
            write_csv(f'{U}/{TS.RULE3_KEPT}', hdr + ['deep_search_gate', 'deep_omission'], held + held)
            r = kept_case(['V0', 'V3'], [])                        # listed twice in the kept record: fails
            assert r[0] is False and '1 listed twice in the kept record e.g. [\'V0\']' in r[2] and '0 in none' in r[2], r
            write_csv(f'{U}/{TS.RULE3_KEPT}', hdr + ['deep_search_gate', 'deep_omission'], held)
            write_csv(f'{U}/{TS.RULE3_KEPT}', hdr + ['deep_search_gate', 'deep_omission'], held + [gone['V1']])
            write_csv(f'{U}/master_catalog_deepsearch_refused.csv', hdr + ['deep_search_gate', 'deep_omission'], [gone['V2']])
            r = kept_case(['V0', 'V1', 'V3'], [])                  # in one place, but of a cell the table does not keep: fails
            assert r[0] is False and '1 not refused or not kept e.g. [\'V1\']' in r[2] and '0 in none of them, 0 in two or ' \
                'more, 0 also in master_catalog_deepsearch_refused.csv, 0 listed twice' in r[2], r
            write_csv(f'{U}/master_catalog_deepsearch_refused.csv', hdr + ['deep_search_gate', 'deep_omission'],
                      list(gone.values()))
            write_csv(f'{U}/{TS.RULE3_KEPT}', hdr + ['deep_search_gate', 'deep_omission'], held)
            r = kept_case(['V3'], [], ['V0'])                      # removed by tier rule 4 after tier rule 3: passes
            assert r[0] is True and '1 in master_catalog_fluxscale_refused.csv' in r[2] and 'not written' not in r[2], r
            r = kept_case(['V3'], ['V0'], ['V0'])                  # in two removal lists: fails
            assert r[0] is False and '1 in two or more' in r[2], r
            kept_case(['V3'], ['V0'], [])
            os.remove(f'{U}/master_catalog.csv')                   # no catalog: an error, never "no row of it"
            try:
                r = CT.tier_rules_recomputed(f'{U}/{TS.RULE3_KEPT}')
            except FileNotFoundError:
                r = None
            assert r is None, r


SERVED_SCRIPT = """import sys
sys.path.insert(0, {lib!r})
from phase3_tier_rules import deep_search_refused, flux_scale_failed
for cell in [('11h', '2024-12-23', 'Red', 'V'), ('08h', '2025-01-02', '18MHz', 'V'), ('12h', '2025-01-01', 'Red', 'V')]:
    print('C', cell, repr(deep_search_refused(*cell) or flux_scale_failed(*cell[:3])))
print('SERVED-TEST PASS')
"""
FAKE_TR = """REFUSED = {('11h', '2024-12-23', 'Red', 'V'): 'epochgate', ('08h', '2025-01-02', '18MHz', 'V'): 'searchtier'}
def deep_search_refused(lst, date, band, S):
    return REFUSED.get((lst, date, band, S), '')
def deep_search_published():
    return {('11h_Red', 'V'): 'lwacalim07,20261201T000000', ('08h_18MHz', 'V'): 'lwacalim07,20261201T000000'}
def flux_scale_failed(lst, date, band):
    return ''
"""


def test_served_test_keep_wrap():
    """Production's served test (check C) through lib/catalog/wraps/sublst_reserve_test_served_keep.py: census, the KEEP of
    the run's record (gate + ordering), fail closed (review of PR 295, blocker 1)."""
    from exopipe.phase3.lib.catalog.wraps import sublst_reserve_test_served_keep as W
    from exopipe.phase3.lib.serve import tests as TT
    d = fresh('servedkeep')
    lib = f'{d}/lib'
    write(f'{lib}/phase3_tier_rules.py', FAKE_TR)
    src = SERVED_SCRIPT.format(lib=lib)
    write(f'{d}/served.py', src)
    bad, paths = W.census(src)
    assert bad == [] and paths == [lib], (bad, paths)
    prod = '/lustre/gh/main/exopipe_ops/sublst_reserve_test_served.py'
    if os.path.isfile(prod):                                    # production's own file holds the census (data-free: n/a)
        with open(prod) as f:
            bad, paths = W.census(f.read())
        assert bad == [] and paths == ['/lustre/gh/main/clv15', '/lustre/gh/main/exopipe_ops'], (bad, paths)
    imp = 'from phase3_tier_rules import deep_search_refused, flux_scale_failed'
    for change, words in (((imp, imp.replace('refused,', 'refused as dsr,')), 'unaliased'),
                          ((imp, imp + '\nimport phase3_tier_rules'), 'imported as a module'),
                          ((imp, imp + '\n' + imp), '2 time(s)'),
                          ((imp, imp + '\nf = deep_search_refused'), 'other than as the callee'),
                          ((imp, imp + '\nimport phase3_tier_rules as T\nT.deep_search_refused'), 'as an attribute'),
                          ((imp, imp + '\ndef deep_search_refused(*a): return ""'), 'defined or declared again'),
                          ((imp, imp + '\nfrom x import y as deep_search_refused'), 'another import'),
                          (("repr(deep_search_refused(*cell) or ", "repr("), 'never called')):
        assert src.count(change[0]) == 1
        bad, _p = W.census(src.replace(*change))
        assert any(words in b for b in bad), (words, bad)

    def run(**env):
        e = {k: v for k, v in os.environ.items() if not k.startswith('EXOPIPE3_SERVED_KEEP')}
        e.update(env)
        p = subprocess.run([sys.executable, W.__file__, f'{d}/served.py', 'RUN', 'LISTING'], env=e,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        return p.returncode, p.stdout
    U = f'{d}/Run_SLSTB'
    os.makedirs(U)
    table = omission_record(U, [('11h', 'Red', '2024-12-23', 'V', 'KEEP', 'epochgate'),
                                ('08h', '18MHz', '2025-01-02', 'V', 'KEEP', 'rmsgate')])       # 08h: not the pin's gate
    env = TT.served_keep_env(U)
    assert env == {'EXOPIPE3_SERVED_KEEP_TABLE': f'{U}/{TR.OMISSION_TABLE}',
                   'EXOPIPE3_SERVED_KEEP_SHA256': TR.BuildOmission(U).sha256}, env
    # the serve step's pin (its build record's sha256) reaches the wrap: another sha256 makes the record unusable (every
    # refusal stands), and served_tests_c_d hands the wrap the ctx's omission_sha256
    bad = TT.served_keep_env(U, '0' * 64)
    assert list(bad) == ['EXOPIPE3_SERVED_KEEP_PROBLEM'] and 'the pin 000000000000' in bad['EXOPIPE3_SERVED_KEEP_PROBLEM'], bad
    from exopipe.phase3.lib.serve import scripts
    seen = []
    with patch((scripts, 'run_through', lambda *a, **k: seen.append(k['env']) or types.SimpleNamespace(
            rc=0, tail='SERVED-TEST PASS')), (TT, 'candidates_listing', lambda path: [])):
        assert TT.served_tests_c_d(U, omission_sha256='0' * 64)[0] is True
        assert TT.served_tests_c_d(U, omission_sha256=env['EXOPIPE3_SERVED_KEEP_SHA256'])[0] is True
    assert seen == [bad, env], seen
    rc, out = run(**env)
    assert rc == 0 and "C ('11h', '2024-12-23', 'Red', 'V') ''" in out \
        and "C ('08h', '2025-01-02', '18MHz', 'V') \"searchtier; deep omission KEEP judged gates rmsgate, not the pin's " \
            "gate searchtier\"" in out and "C ('12h', '2025-01-01', 'Red', 'V') ''" in out and 'SERVED-TEST PASS' in out \
        and 'KEEP-WRAP: 2 deep-refused detection lookups of check C, 1 kept by the deep omission' in out, out
    # the table's tag before the pin's attempt: the refusal stands
    omission_record(U, [('11h', 'Red', '2024-12-23', 'V', 'KEEP', 'epochgate', '20261130T235959')], table=table)
    rc, out = run(**TT.served_keep_env(U))
    assert rc == 0 and "C ('11h', '2024-12-23', 'Red', 'V') \"epochgate; deep omission KEEP of the refusal record tagged " \
        "20261130T235959: not at or after" in out, out
    # fail closed: another sha256 refuses; a record problem keeps no refusal; nothing given refuses
    rc, out = run(EXOPIPE3_SERVED_KEEP_TABLE=f'{U}/{TR.OMISSION_TABLE}', EXOPIPE3_SERVED_KEEP_SHA256='0' * 64)
    assert rc == 2 and 'REFUSING: the deep-omission table' in out and 'C (' not in out, out
    os.remove(f'{U}/{TR.OMISSION_SUMMARY}')
    env = TT.served_keep_env(U)
    assert list(env) == ['EXOPIPE3_SERVED_KEEP_PROBLEM'] and 'is missing' in env['EXOPIPE3_SERVED_KEEP_PROBLEM'], env
    rc, out = run(**env)
    assert rc == 0 and "'epochgate; deep omission no deep-omission record" in out and 'NO record' in out, out
    rc, out = run()
    assert rc == 2 and 'REFUSING: neither' in out, out
    write(f'{d}/served.py', src.replace(imp, imp + '\nimport phase3_tier_rules'))
    rc, out = run(**env)
    assert rc == 2 and 'REFUSING: the KEEP wrap does not hold' in out and 'C (' not in out, out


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
             (CFG.serve, 'SUBLST_REMOVALS_FILES', ()),
             (cc, 'APPROVALS_REASON_CHECKED_TENMIN', PLAIN), (TR, '_grid', grid), (TR, '_frame_header', frame_header)]
    with patch(*stubs):
        dry = SB.removals_describe(plan)
        assert 'the switch passes' in dry[0] and any('13h 23MHz V 1 rows / 2 sources' in x for x in dry), dry[:3]
        run = Run('serve', ['test'], f'{d}/out', CFG, config_sections=None)
        state = flow.new_state()
        state.update(version=versions.place(U, Bd), carry_src=U, design_b=False, marks={})
        u = SB.switch_stage(run, plan, state)
    assert u.meta['served_removals_one_left'] == dict(rule=TR.ONE_LEFT, sources=[], per_lst_stokes={}), u.meta
    assert u.status == 'done' and u.meta['served_removals_by_omission']['rows'] == 1 \
        and u.meta['served_removals_by_omission']['per_lst_band_stokes'] == {'13h 23MHz V': [1, 2]}, (u.status, u.reason,
                                                                                                  u.meta)


TWO, NEW2 = 'V1_14h_2025-05-01T03_23MHz_0002', 'V1_14h_2025-05-01T03_23MHz_0009'      # one detection: served, new version
JO, JN = 'J0720+2000', 'J0720+2003'                                                   # its main-page row: served, new
MULTI = f'V_multi/23MHz:{JO}'


def one_left_world(name, also=(), left=((NEW2, 110.0, 20.05),), page=((JN, 'V', '23MHz', (NEW2,)),), queue=(JN,), multi=(),
                   built=None):
    """The gate's world of a multiples source: served V 23MHz J0720+2000 = {LOST, TWO, *``also``} on the Stokes V page and the
    multiples page; the envelope veto removes LOST and each of ``also`` in the new version, whose catalog keeps ``left``
    [(cand_id, ra, dec)], whose main pages show ``page`` [(source_id, Stokes, band, members)] and the V queue ``queue``, and
    whose multiples page shows ``multi`` [(source_id, members)]. ``built`` {file: (columns, rows)}: the builder's record in
    source_catalogs_V_sb (with its selected_V_{sb,wb}.csv); None: the version holds none. -> (d, the new version)."""
    d = fresh(name)
    gone = [mc_row(LOST, 110.0, 20.0)] + [mc_row(c, 110.0 + (i + 1), 20.0) for i, c in enumerate(also)]
    mem = [LOST, TWO, *also]
    V, M, qv, qm = 'source_catalogs_V', 'source_catalogs_V_multi', 'queue_p3s3_V.txt', 'queue_p3s3_V_multi.txt'
    first = f'{JO}_13h_2025-04-01T02_23MHz'
    make_run(f'{d}/Run_SLSTB', [mc_row(A, 100.0, 30.0), mc_row(TWO, 110.0, 20.05)] + gone,
             {(V, '23MHz', 'J0640+3000'): [A], (V, '23MHz', JO): mem, (M, '23MHz', JO): mem},
             {qv: ['J0640+3000_13h_2025-04-01T01_23MHz', first], qm: [first]})
    write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', LED_COLS,
              [dict(led_row('gaussfit-size', role='gate:envelope', ra=float(r['ra']), dec=float(r['dec'])), date=r['date'])
               for r in gone])
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0)] + [mc_row(*x) for x in left],
                 {(V, '23MHz', 'J0640+3000'): [A], **{(f'source_catalogs_{S}', b, sid): list(m) for sid, S, b, m in page},
                  **{(M, '23MHz', sid): list(m) for sid, m in multi}},
                 {qv: ['J0640+3000_13h_2025-04-01T01_23MHz'] + [f'{q}_14h_2025-05-01T03_23MHz' for q in queue],
                  qm: [f'{sid}_14h_2025-05-01T03_23MHz' for sid, _m in multi]})
    if built is not None:
        write_csv(f'{N}/selected_V_sb.csv', ['cand_id', 'lst'], [dict(cand_id=c, lst=c.split('_')[1]) for c, _r, _d in left])
        write_csv(f'{N}/selected_V_wb.csv', ['cand_id', 'lst'], [])
        for f, (cols, rows) in built.items():
            write_csv(f'{N}/source_catalogs_V_sb/{f}', cols, rows)
    return d, N


def label(run, page, source, verdict, action='classify', at=None):
    """One more line in the label journal judgements_<page> of ``run`` (``at``: its stored position, RA and Dec in deg)."""
    p = f'{run}/judgements_{page}/judgements.jsonl'
    old = open(p).read() if os.path.isfile(p) else ''
    write(p, old + json.dumps(dict(dict(src_ra=str(at[0]), src_dec=str(at[1])) if at else {}, action=action, scope='source',
                                   source_id=source, judge_confidence=verdict)) + '\n')


def one_left_line(out, lines, key=MULTI):
    """The rule's report line of ``key``, from the report of a passing gate or the text of a refusing one."""
    got = [x for x in (out.splitlines() if isinstance(out, str) else lines) if x.startswith(f'  {key}: ')]
    assert len(got) == 1, (got, out if isinstance(out, str) else lines)
    return got[0]


def test_one_left_by_rule():
    """The five conditions of one_left_by_rule (the refactor chat 2026-12-22), each in both directions, through the gate."""
    env, checked = [(LOST, ENV_R)], dict(CHECKED, **{ENV_R: 'envelope'})

    def judge(d, N, entries):
        return run_gate(d, tuple(('SLSTB', k, r) for k, r in entries), N, checked=checked)

    def refused(name, d, N, entries, *words):
        out, lines = judge(d, N, entries)
        assert isinstance(out, str) and f'approved by rule ({TR.ONE_LEFT}): 0 - ' in out, (name, out)
        x = one_left_line(out, lines)
        assert ' - REFUSED: ' in x and all(w in x for w in words), (name, x)
        assert f'source {MULTI} ' in out and 'NOT APPROVED' in out, (name, out)
        return x

    # passes: the lost detection approved for its cause, the other one (renamed) on the main page
    d, N = one_left_world('one_ok')
    g = gate_in(d, (('SLSTB', LOST, ENV_R),), checked=checked)
    with patch((SR, 'deep_root', lambda: d)):
        ok = g(N)
    assert ok[0] is True and '1 rows, 1 sources and 1 queue entries no longer served, each approved' in ok[1] \
        and '1 multiples sources left with one detection, by rule' in ok[1], ok
    assert g.one_left == dict(rule=TR.ONE_LEFT, sources=[MULTI], per_lst_stokes={'14h V': 1}), g.one_left
    assert any(x.endswith(': 1 - Stokes I 0, V 1, 14h V 1') and 'approved by rule' in x for x in g.lines), g.lines
    x = one_left_line(ok, g.lines)
    assert f'2 detections before; lost {LOST} (envelope; {ENV_R}); left {TWO}; main-page row {JN} ({JN}_14h_2025-05-01T03_23MHz)' \
        in x and x.endswith('; label none'), x
    assert any(MULTI in x and f'approved ({TR.ONE_LEFT})' in x for x in g.lines), g.lines

    # 1. every lost detection approved for its own cause: none approved; approved for another cause; one of two approved
    refused('no entry', d, N, [], f'its lost detection {LOST} is not approved for its own cause (envelope - ')
    out, lines = judge(d, N, [(LOST, RE)])
    assert isinstance(out, str) and "REASON NOT 'elevation'" in out \
        and f'its lost detection {LOST} is not approved for its own cause' in one_left_line(out, lines), out
    out, lines = judge(d, N, [(LOST, R0)])        # a ruling without a checked cause does not name one
    assert isinstance(out, str) and f'{LOST} is not approved for its own cause' in one_left_line(out, lines), out
    more = 'V1_13h_2025-04-01T03_23MHz_0005'
    d, N = one_left_world('one_two_lost', also=(more,))
    refused('one of two', d, N, env, f'its lost detection {more} is not approved for its own cause')
    out, lines = judge(d, N, env + [(more, ENV_R)])
    assert out[0] is True and '3 detections before' in one_left_line(out, lines), out
    #    ... or removed by the deep omission, which its own rule approves
    omission_record(N, [('13h', '23MHz', '2025-04-01', 'V', 'OMIT')], [drop(LOST, source_id=JO)])
    write_csv(f'{d}/lst_13h/master_catalog.csv', MC_COLS, [mc_row(LOST, 110.0, 20.0)])
    out, lines = judge(d, N, [(more, ENV_R)])
    assert out[0] is True and f'{LOST} (deep_omission; {TR.BY_RULE})' in one_left_line(out, lines), (out, lines)

    # 2. one is left: a multiples source that lost all its detections needs its own entry
    d, N = one_left_world('one_none_left', left=(), page=(), queue=())
    write_csv(f'{d}/jobs/14h_23MHz_V/v_deep_ledger.csv', LED_COLS, [
        dict(led_row('gaussfit-size', role='gate:envelope', dec=20.05), date='2025-05-01T03')])
    both = env + [(TWO, ENV_R), (f'V/23MHz:{JO}', ENV_R)]
    out, lines = judge(d, N, both)
    assert isinstance(out, str) and f'source {MULTI} ' in out and 'NOT APPROVED' in out and f'  {MULTI}: ' not in out, out
    out, lines = judge(d, N, both + [(MULTI, ENV_R)])
    assert out[0] is True and ' 0 multiples sources left with one detection' in out[1], out

    # 3. the main page shows the one left: else refused with the test for singles that removed it, and its values
    row = dict(source_id=JN, band='23MHz', best_snr='6.4', lst_cells='14h', promotion='')
    mem = (['source_id', 'band', 'cand_id'], [dict(source_id=JN, band='23MHz', cand_id=NEW2)])
    for name, built, words in (
            ('sstack', {'23MHz_sigma_stack_singleton_removed.csv': (['cand_id', 'snr', 'sstack', 'thr'], [
                dict(cand_id='another', snr='7.1', sstack='1.5', thr='10.5'),
                dict(cand_id=NEW2, snr='7.4', sstack='1.2', thr='8.4')])},
             'sigma-stack singleton (S/N 7.4, limit 8.4 = 7 x the local noise ratio 1.2)'),
            ('size', {'23MHz_source_members.csv': mem, '23MHz_sources_removed_gate78.csv': (
                [*row, 'gate_7_8'], [dict(row, best_snr='7.4', gate_7_8='major axis 1.9 beams > 1.7')])},
             '7-8 sigma size/axis (source): major axis 1.9 beams > 1.7 (best S/N 7.4)'),
            ('below7', {'23MHz_source_members.csv': mem, '23MHz_sources_master.csv': ([*row], [row])},
             'source below 7 sigma, unpromoted (best S/N 6.4)'),
            ('unnamed', {'23MHz_source_members.csv': mem, '23MHz_sources_master.csv': ([*row], [dict(row, best_snr='9.0')])},
             'no record of a test for singles (builder outcome: survivor)'),
            ('norecord', None, 'no record of a test for singles (FileNotFoundError')):
        d, N = one_left_world(f'one_{name}', page=(), queue=(), built=built)
        # the entry of the main page's row does not carry the multiples source along
        refused(name, d, N, env + [(f'V/23MHz:{JO}', R0)],
                f'the main page does not show its detection {TWO} (new {NEW2}): {words}')
    d, N = one_left_world('one_other_band', page=((JN, 'V', '32MHz', (NEW2,)),))
    refused('another band', d, N, env, 'the main page does not show its detection')
    d, N = one_left_world('one_no_queue', queue=())
    refused('not queued', d, N, env, f"the main page's queue queue_p3s3_V.txt does not name its source {JN} of 23MHz")

    # 4. two left that no multiples source joins: a grouping loss, whatever else holds; joined: the source is kept
    third, new3 = 'V1_14h_2025-05-01T04_23MHz_0003', 'V1_14h_2025-05-01T04_23MHz_0011'
    split = dict(also=(third,), left=((NEW2, 110.0, 20.05), (new3, 111.0, 20.0)),
                 page=((JN, 'V', '23MHz', (NEW2,)), ('J0724+2000', 'V', '23MHz', (new3,))), queue=(JN, 'J0724+2000'))
    d, N = one_left_world('one_split', **split)
    x = refused('split', d, N, env, f'GROUPING LOSS: 2 of its detections are still in the catalog ({TWO}, {third}) and the '
                                    f'multiples page no longer shows {TWO}, {third}')
    assert 'not approved' not in x and 'does not show' not in x, x
    d, N = one_left_world('one_joined', multi=((JN, (NEW2, new3)),), **split)
    out, lines = judge(d, N, env)
    assert out[0] is True and ' 0 multiples sources left with one detection' in out[1], out
    d, N = one_left_world('one_nothing_lost', left=((NEW2, 110.0, 20.05), ('V1_13h_2025-04-01T02_23MHz_0004', 110.0, 20.0)))
    refused('nothing lost', d, N, [], 'GROUPING LOSS: 2 of its detections', 'it lost no detection')

    # 5. a real-type label goes on: looked up by the page row's id, on the main and on the multiples page
    for name, page, was, now, words in (
            ('real_ok', 'V', 'real', 'real', None), ('lean_ok', 'V', 'lean-real', 'probably-real', None),
            ('multi_ok', 'V_multi', 'probably-real', 'probably-real', None),
            ('real_gone', 'V', 'real', '', f'Gregg\'s label (real on {JO}) is not on the new page row {JN}, which holds no label'),
            ('real_multi', 'V_multi', 'lean-real', 'FP', f'(lean-real on {JO}) is not on the new page row {JN}, which holds FP'),
            ('fp', 'V', 'FP', '', None), ('uncertain', 'V', 'uncertain', '', None)):
        d, N = one_left_world(f'one_{name}')
        label(f'{d}/Run_SLSTB', page, JO, was)
        label(N, 'V', 'J0640+3000', 'FP')               # the version's journal exists
        if now:
            label(N, 'V', JN, now)
        if words:
            refused(name, d, N, env, words, f'label {was} on {JO}')
        else:
            out, lines = judge(d, N, env)
            assert out[0] is True and one_left_line(out, lines).endswith(f'; label {was} on {JO}'), (name, out)
    d, N = one_left_world('one_no_journal')
    label(f'{d}/Run_SLSTB', 'V', JO, 'real')
    refused('no journal', d, N, env, 'holds no label (the version has no label journal yet')
    label(f'{d}/Run_SLSTB', 'V', JO, '', action='retract')
    out, _ = judge(d, N, env)
    assert out[0] is True, out
    #    a label stored under an older name of the row counts at its stored position, in the served journals and in the new one
    older, near = 'J0719+2001', "Gregg's label (real on J0720+2000, stored as J0719+2001) is not on the new page row J0720+2003"
    for page in ('V', 'V_multi'):
        d, N = one_left_world('one_older_name')
        label(f'{d}/Run_SLSTB', page, older, 'real', at=(110.0, 20.0))
        refused('older name', d, N, env, near + ', which holds no label', f'label real on {JO}, stored as {older}')
        label(N, 'V', 'J0721+2002', 'real', at=(110.0, 20.05))
        assert judge(d, N, env)[0][0] is True, page
    label(f'{d}/Run_SLSTB', page, JO, 'FP')                    # given later, on the row itself: the row holds this one
    out, lines = judge(d, N, env)
    assert out[0] is True and one_left_line(out, lines).endswith(f'; label FP on {JO}'), out
    label(f'{d}/Run_SLSTB', 'V', 'J0640+3001', 'real', at=(100.0, 30.0))        # another row's: not this one's
    out, lines = judge(d, N, env)
    assert out[0] is True and one_left_line(out, lines).endswith(f'; label FP on {JO}'), out
    #    ... of two rows it may belong to: each served one holds it, and none of the new ones
    d, N = one_left_world('one_two_rows')
    for run, sid, dec in ((f'{d}/Run_SLSTB', JO, 20.0), (N, JN, 20.05)):
        p = f'{run}/source_catalogs_V/23MHz_sources_survivors.csv'
        rows = [dict(r, ra=110.02, dec=dec) if r['source_id'] == 'J0640+3000' else r for r in csv.DictReader(open(p, newline=''))]
        write_csv(p, SURV, rows)
        label(run, 'V', older, 'real', at=(110.01, dec))
    refused('two rows', d, N, env, f'real on {JO}, stored as {older}, one of several possible rows) is not on the new page row '
                                   f'{JN}, which holds no label')
    label(N, 'V', JN, 'real')
    assert judge(d, N, env)[0][0] is True
    #    the page row is the identity of the served row, not the source's own name
    d, N = one_left_world('one_identity')
    write_csv(f'{d}/Run_SLSTB/source_catalogs_V/23MHz_sources_survivors.csv', SURV,
              [surv_row('J0640+3000', '23MHz', (), {}, ''), surv_row(JO, '23MHz', (), {}, 'J0721+2001')])
    label(f'{d}/Run_SLSTB', 'V', 'J0721+2001', 'real')
    refused('identity', d, N, env, "Gregg's label (real on J0721+2001) is not on the new page row")
    #    and so is the new one: its label counts, a label under the new source's own name does not
    write_csv(f'{N}/source_catalogs_V/23MHz_sources_survivors.csv', SURV,
              [surv_row('J0640+3000', '23MHz', (), {}, ''), surv_row(JN, '23MHz', (), {}, 'J0722+2002')])
    label(N, 'V', JN, 'real')
    refused('new identity', d, N, env, 'is not on the new page row J0722+2002, which holds no label', 'main-page row J0722+2002')
    label(N, 'V', 'J0722+2002', 'real')
    out, lines = judge(d, N, env)
    assert out[0] is True and f'main-page row J0722+2002 ({JN}_14h_2025-05-01T03_23MHz)' in one_left_line(out, lines), out
    #    the report: a source with a real-type label first, the counts per LST and Stokes
    def rec(key, S, lst, real):
        return dict(key=key, stokes=S, lst=lst, before=2, lost=['x'], left=['y'], row='J1', pages=['p'], label='', real=real, why=[])
    a, b, c = (rec('I_multi/23MHz:J1', 'I', '13h', False), rec('I_multi/23MHz:J2', 'I', '13h', True),
               rec('V_multi/23MHz:J0', 'V', '14h', False))
    lines = TR.describe_one_left(dict(passed=[a, b, c], refused=[]))
    assert [x.split()[0] for x in lines[1:4]] == [b['key'] + ':', a['key'] + ':', c['key'] + ':'] \
        and lines[0].endswith(': 3 - Stokes I 2, V 1, 13h I 2, 14h V 1') and lines[4].endswith(': 0 - Stokes I 0, V 0'), lines


# The served multiples sources of 19h that keep one detection, with what became of them in the finished design-B build of the
# 19h rebuild (2026-12-22): (source key, the lost detection, the rule its records gave, the one left, its new cand_id, the new
# main-page source or None, whether the multiples page shows that source too, the stacked-noise test (S/N, ratio, limit))
EIGHT = (
    ('I_multi/23MHz:J1730-2116', 'I1_19h_2025-08-09T01_23MHz_1405', 'search_tier', 'I1_19h_2025-05-06T00_23MHz_0432',
     'I1_19h_2025-05-06T00_23MHz_0449', 'J1730-2125', True, None),
    ('I_multi/32MHz:J1358+3227', 'I1_19h_2025-05-07T00_32MHz_0272', 'envelope', 'I1_19h_2025-10-14T01_32MHz_1249',
     'I1_19h_2025-10-14T01_32MHz_1292', 'J1359+3228', False, None),
    ('I_multi/36MHz:J0431+7228', 'I1_19h_2025-08-06T05_36MHz_0639', 'elevation', 'I1_19h_2025-08-08T05_36MHz_0745',
     'I1_19h_2025-08-08T05_36MHz_0793', None, False, ('10.99', '1.83', '12.81')),
    ('I_multi/36MHz:J1537+1348', 'I1_19h_2025-08-09T01_36MHz_0773', 'search_tier', 'I1_19h_2025-08-09T03_36MHz_0815',
     'I1_19h_2025-08-09T03_36MHz_0853', 'J1537+1343', False, None),
    ('I_multi/46MHz:J0214+6009', 'I1_19h_2025-05-01T01_46MHz_0012', 'elevation', 'I1_19h_2025-05-01T02_46MHz_0014',
     'I1_19h_2025-05-01T02_46MHz_0014', 'J0214+6010', True, None),
    ('I_multi/Red:J2022-2221', 'I1_19h_2025-08-09T01_Red_3159', 'search_tier', 'I1_19h_2025-05-07T00_Red_0879',
     'I1_19h_2025-05-07T00_Red_0920', None, False, ('7.4', '1.39', '9.73')),
    ('V_multi/23MHz:J1935-0020', 'V1_19h_2025-08-08T01_23MHz_0025', 'envelope', 'V1_19h_2025-08-06T00_23MHz_0022',
     'V1_19h_2025-08-06T00_23MHz_0018', 'J1936-0009', False, None),
    ('V_multi/69MHz:J1557+5904', 'V1_19h_2025-05-07T04_69MHz_0041', 'envelope', 'V1_19h_2025-05-07T04_69MHz_0039',
     'V1_19h_2025-05-07T04_69MHz_0037', 'J1557+5901', False, None))


def test_the_eight_of_19h():
    """The rule on EIGHT with the approvals committed at that build (2026-12-21, before the Stokes V size limits): two stay on the
    multiples page (their partners are in other bands), four pass, two refuse with the stacked-noise test; without the committed
    entries none of the six passes. The Stokes V size limits approve J1557+5904's other detection and the source itself."""
    limits = {e[1] for e in SR.file_entries([f for f in CFG.catalog_conform.APPROVED_SERVED_REMOVALS_FILES if f[0] == V_LIMITS])}
    assert {e[0] for e in EIGHT} & limits == {'V_multi/69MHz:J1557+5904'}, {e[0] for e in EIGHT} & limits
    assert {e[3] for e in EIGHT} & limits == {'V1_19h_2025-05-07T04_69MHz_0039'}, {e[3] for e in EIGHT} & limits
    then = tuple(e for e in SR.entries() if e[1] not in limits)
    d = fresh('eight')
    was, now, qw, qn, removed = {}, {}, {}, {}, {}
    for key, lost, _why, left, new, sid, multi, stack in EIGHT:
        cat, (band, old) = key.split('/')[0], key.split('/')[1].split(':')
        S = cat[0]
        page = lambda j, c: f'{j}_19h_{c.split("_")[2]}_{band}'                                        # noqa: E731
        for c in (S, cat):
            was[(f'source_catalogs_{c}', band, old)] = [lost, left]
            qw.setdefault(f'queue_p3s3_{c}.txt', []).append(page(old, left))
            if sid and (c == S or multi):
                now[(f'source_catalogs_{c}', band, sid)] = [new]
                qn.setdefault(f'queue_p3s3_{c}.txt', []).append(page(sid, new))
        if stack:
            removed[f'{band}_sigma_stack_singleton_removed.csv'] = [dict(cand_id=new, snr=stack[0], sstack=stack[1], thr=stack[2])]
    U = make_run(f'{d}/Run_SLSTB', [mc_row(c, 110.0, 20.0) for e in EIGHT for c in (e[1], e[3])], was, qw)
    N = make_run(f'{d}/new', [mc_row(e[4], 110.0, 20.0) for e in EIGHT], now, qn)
    for S in 'IV':
        for t in ('sb', 'wb'):
            write_csv(f'{N}/selected_{S}_{t}.csv', ['cand_id', 'lst'], [dict(cand_id=e[4], lst='19h') for e in EIGHT
                                                                       if e[4][0] == S and (e[4].split('_')[3] == 'Red') == (t == 'wb')])
    for f, rows in removed.items():
        write_csv(f'{N}/source_catalogs_I_{"wb" if f.startswith("Red") else "sb"}/{f}', ['cand_id', 'snr', 'sstack', 'thr'], rows)
    os.mkdir(f'{d}/Run_P3S5')               # the committed entries name the deep run too
    names = {e[4]: e[3] for e in EIGHT}
    st, new = SR.read_state(U, layout=TR.LAYOUT), TR.translate(SR.read_state(N, layout=TR.LAYOUT), names)
    why = {e[1]: (e[2], 'the record of 19h') for e in EIGHT}

    def rule(entries):
        with patch((SR, 'deep_root', lambda: d)):
            ok = SR.approvals(entries, 'SLSTB')
        res = SR.assess(st, new, ok, layout=TR.LAYOUT)
        return ok, res, TR.one_left_by_rule(res, ok, TR.causes(entries), {}, why, st, new, N, {o: n for n, o in names.items()})
    ok, res, (by, got) = rule(then)
    assert all(e[1] in ok and e[0] not in ok for e in EIGHT), sorted(e[0] for e in EIGHT if e[1] not in ok or e[0] in ok)
    lost = {s['key'] for s in res['sources'] if s['catalog'].endswith('_multi')}
    assert lost == {e[0] for e in EIGHT if not e[6]} and len(lost) == 6, lost
    assert set(by) == {e[0] for e in EIGHT if e[5] and not e[6]} and len(by) == 4, by
    assert {r['key']: r['row'] for r in got['passed']} == {e[0]: e[5] for e in EIGHT if e[5] and not e[6]}, got['passed']
    assert {r['key']: r['why'] for r in got['refused']} == {
        e[0]: [f'the main page does not show its detection {e[3]} (new {e[4]}): sigma-stack singleton (S/N {e[7][0]}, limit '
               f'{e[7][2]} = 7 x the local noise ratio {e[7][1]})'] for e in EIGHT if e[7]}, got['refused']
    _ok, _res, (by, got) = rule(())
    assert not by and len(got['refused']) == 6 and all('is not approved for its own cause' in r['why'][0] for r in got['refused']), got


def test_why_left():
    """the reason of each served detection of a label's row that no page of the new version shows"""
    from exopipe.phase3.core import exclusions as E
    from exopipe.phase3.lib.serve import exclusion_gate as EG
    d = fresh('why_left')
    S, N, W = reasons_world(d)
    # two more served detections stay in the new catalog, one of them renamed and moved: a single below its limit, a survivor
    one, new1, shown = ('V1_13h_2025-04-02T01_23MHz_0001', 'V1_13h_2025-04-02T01_23MHz_0007', 'V1_13h_2025-04-02T02_23MHz_0002')
    for run, rows in ((S, [mc_row(one, 120.0, 20.0), mc_row(shown, 121.0, 20.0)]),
                      (N, [mc_row(new1, 120.0, 20.05), mc_row(shown, 121.0, 20.0)])):
        with open(f'{run}/master_catalog.csv', 'a', newline='') as f:
            csv.DictWriter(f, MC_COLS, lineterminator='\n').writerows(rows)
    write_csv(f'{N}/selected_V_sb.csv', ['cand_id', 'lst'], [dict(cand_id=c, lst='13h') for c in (new1, shown)])
    write_csv(f'{N}/selected_V_wb.csv', ['cand_id', 'lst'], [])
    write_csv(f'{N}/source_catalogs_V_sb/23MHz_sigma_stack_singleton_removed.csv', ['cand_id', 'snr', 'thr', 'sstack'],
              [dict(cand_id=new1, snr='7.2', thr='8.4', sstack='1.2')])
    # the exclusion list is by night: windows T05 of 2025-04-01 and of no other night, in 23 MHz only
    write_csv(f'{d}/data_decisions.csv', ['lst', 'subband', 'date', 'verdict', 'reason'],
              [('13h', '23MHz', '2025-04-03', 'exclude', 'a test'), ('13h', '27MHz', '2025-04-01', 'exclude', 'another band'),
               ('12h', '23MHz', '2025-04-01', 'exclude', 'another hour')])
    out_night = 'V1_13h_2025-04-03T05_23MHz_0004'
    with open(f'{S}/master_catalog.csv', 'a', newline='') as f:
        csv.DictWriter(f, MC_COLS, lineterminator='\n').writerow(mc_row(out_night, 122.0, 20.0))
    entries = (('SLSTB', W(7), ENV_R), ('SLSTB', W(9), ENV_R), ('SLSTB', W(8), R0), ('P3S5', W(3), ENV_R),
               ('SLSTB', W(4), 'R-NO-CAUSE'))
    os.mkdir(f'{d}/Run_P3S5')
    asked = [W(3), W(4), W(7), W(8), W(9), one, shown, out_night, 'V1_gone']

    def tier(name, **k):
        assert name == 'sublst', name
        return E.for_tier(name, fresh=True, path=f'{d}/data_decisions.csv')
    with patch((EG, 'fresh_exclusions', tier), (SR, 'entries', lambda cc=None: entries),
               (TR, 'reason_checked', lambda cc=None: {ENV_R: 'envelope', R0: 'row_line', 'R-NO-CAUSE': None}),
               (SR, 'deep_root', lambda: d)):
        got = TR.why_left(S, N, 'V', asked, evidence=evidence(d), radius=RAD)
        again = TR.why_left(S, N, 'V', [W(7)], evidence=evidence(d), radius=RAD)
    assert sorted(got) == sorted(asked) and again == {W(7): got[W(7)]}, (got, again)
    assert got[out_night] == 'its night is excluded: 13h 23MHz 2025-04-03 (data_decisions.csv)', got
    assert got[one] == f'in the new catalog as {new1}, left off the pages: sigma-stack singleton (S/N 7.2, limit 8.4 = 7 x ' \
                       'the local noise ratio 1.2)', got
    assert got[shown].startswith(f'in the new catalog as {shown}, left off the pages: no record of a test for singles'), got
    assert got[W(3)].startswith('removed, elevation - ') and got[W(3)].endswith('(no approval)'), got      # the deep's entry
    assert got[W(4)].startswith('removed, deep_omission - ') and got[W(4)].endswith('(approved: R-NO-CAUSE)'), got
    assert got[W(7)].startswith('removed, envelope - ') and got[W(7)].endswith(f'(approved: {ENV_R})'), got
    assert got[W(8)].startswith('removed, row_line - ') and got[W(8)].endswith(f'(approved: {R0})'), got
    assert got[W(9)].startswith('removed, measurement - ') and got[W(9)].endswith('(no approval)'), got    # another cause's
    assert got['V1_gone'].startswith('removed, unexplained - not in the served master_catalog.csv'), got


def test_singles_of_the_grouping_refuse():
    """Served main-page sources whose detections all stay in the catalog, but which the new version's builder drops as singles
    of its own grouping: no approval of a detection covers them, and the rule for page losses (tenmin_page_losses) approves
    nothing here, as the versions are not those of the pinned record - each needs an entry of its source."""
    c = [f'I1_13h_2025-04-0{n}T01_23MHz_000{n}' for n in (1, 2, 3, 4, 5)]
    v = 'V1_13h_2025-04-06T01_23MHz_0006'
    d = fresh('singles')
    rows = [mc_row(x, 120.0 + 0.1 * i, 10.0) for i, x in enumerate(c)] + [mc_row(v, 110.0, 20.0, snr='5.8')]
    I, V, page = 'source_catalogs_I', 'source_catalogs_V', '{}_13h_2025-04-01T01_23MHz'.format
    queues = {'queue_p3s3_I.txt': [page('J0800+1000'), page('J0812+1000')], 'queue_p3s3_V.txt': [page('J0720+2000')]}
    make_run(f'{d}/Run_SLSTB', rows, {(I, '23MHz', 'J0800+1000'): c[:2], (I, '23MHz', 'J0812+1000'): c[2:],
                                      (V, '23MHz', 'J0720+2000'): [v]}, queues)
    # J0800+1000 disappears (two detections), J0812+1000 keeps one of three, the Stokes V source below 7 sigma disappears
    N = make_run(f'{d}/new', rows, {(I, '23MHz', 'J0812+1001'): c[4:]}, {'queue_p3s3_I.txt': [page('J0812+1001')]})
    gone, part, vkey = 'I/23MHz:J0800+1000', 'I/23MHz:J0812+1000', 'V/23MHz:J0720+2000'
    lost = {gone: c[:2], part: c[2:4], vkey: [v]}

    def judge(entries, checked=None):
        return run_gate(d, tuple(('SLSTB', k, r) for k, r in entries), N, checked=checked)
    out, _ = judge([])
    assert isinstance(out, str) and 'without an approved entry' in out, out
    for k, mem in lost.items():
        x = [y for y in out.splitlines() if y.startswith(f'  source {k} ')]
        assert len(x) == 1 and 'NOT APPROVED' in x[0] and all(m in x[0] for m in mem), (k, x, out)
    assert f'approved by rule ({TR.ONE_LEFT}): 0 - ' in out and f'NOT approved by that rule ({TR.ONE_LEFT}): 0 - ' in out, out
    # the detections' entries are of no use; a ruling checked by a cause does not approve the source: nothing was removed
    out, _ = judge([(x, R0) for x in c + [v]])
    assert isinstance(out, str) and all(f'source {k} ' in out for k in lost) and out.count('NOT APPROVED') >= 3, out
    out, _ = judge([(k, RE) for k in lost], checked=CHECKED)
    assert isinstance(out, str) and out.count("REASON NOT 'elevation'") >= 3 and 'members still in the catalog' in out, out
    # one of the three sources without its entry refuses, all three pass
    for k in lost:
        out, _ = judge([(x, R0) for x in lost if x != k])
        assert isinstance(out, str) and f'source {k} ' in out, (k, out)
    out, _ = judge([(k, R0) for k in lost])
    assert out[0] is True and '0 rows, 3 sources' in out[1], out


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


DROP_FL = '''import os
SIZE_GATE_7_8 = float(os.environ.get('P3_SIZE_GATE_7_8', '1.7'))


def filter_rows(L, R, rel, rows):
    return [dict(r, gate=_rejudge(L, r)) for r in rows]


def _rejudge(L, r):
    return SIZE_GATE_7_8


def finish(B):
    with open(B + '/finished', 'w') as f:
        f.write('drop')
'''
MERGE_FL = '''import csv
import json
import os
import sys
import sublst_deep_omission_drop as OMIT
B, out = sys.argv[1], {}
for L in sys.argv[2:]:
    R = os.environ['TEST_RUNS'] + '/' + L
    for rel in json.loads(os.environ['TEST_TABLES']):
        with open(R + '/' + rel) as f:
            rr = list(csv.DictReader(f))
        rr = OMIT.filter_rows(L, R, rel, rr)
        out.setdefault(rel, []).extend(rr)
OMIT.finish(B)
with open(B + '/out.json', 'w') as f:
    json.dump(out, f)
'''


def test_runner_below_floor():
    R = load_runner()
    assert R.census_drop(DROP_FL) == [] and R.census_merge(MERGE_FL) == [] and R.census_floor(DROP_FL, MERGE_FL) == []
    drops = {
        'filter_rows is defined 0 time': DROP_FL.replace('def filter_rows(', 'def rows_of('),
        'finish is defined 2 time': DROP_FL + '\n\ndef finish(B):\n    return None\n',
        'filter_rows does not take exactly (L, R, rel, rows)': DROP_FL.replace('(L, R, rel, rows)', '(L, R, rows, rel)'),
        'finish does not take exactly (B)': DROP_FL.replace('def finish(B):', 'def finish(B, *more):'),
        'finish does not take exactly (B), or is decorated': DROP_FL.replace('def finish(B):', '@staticmethod\ndef finish(B):'),
        'filter_rows is named again': DROP_FL + '\n\ndef also(rows):\n    return filter_rows(1, 2, 3, rows)\n',
        'finish is named again': DROP_FL + '\nfrom os import path as finish\n',
        'does not parse': DROP_FL + '\ndef (:\n'}
    for want, src in drops.items():
        got = R.census_floor(src, MERGE_FL)
        assert any(want in g for g in got), (want, got)
    merges = {
        'names filter_rows 0 time(s)': MERGE_FL.replace('rr = OMIT.filter_rows(L, R, rel, rr)', 'pass'),
        'names filter_rows 2 time(s)': MERGE_FL + 'OMIT.filter_rows(1, 2, 3, [])\n',
        'names finish 1 time(s), 0 as a call': MERGE_FL.replace('OMIT.finish(B)', 'end = OMIT.finish'),
        'names finish 2 time(s), 1 as a call': MERGE_FL + 'end = OMIT.finish\n',
        'does not parse': MERGE_FL + 'def (:\n'}
    for want, src in merges.items():
        got = R.census_floor(DROP_FL, src)
        assert any(want in g for g in got), (want, got)
    ops_ = '/lustre/gh/main/exopipe_ops'
    if os.path.isfile(f'{ops_}/sublst_deep_omission_drop.py') and os.path.isfile(f'{ops_}/sublst_cumulative.py'):
        with open(f'{ops_}/sublst_deep_omission_drop.py') as f, open(f'{ops_}/sublst_cumulative.py') as g:
            assert R.census_floor(f.read(), g.read()) == [], 'the below-floor census fails on production\'s files'

    d = fresh('runner_floor')
    ops, out = f'{d}/ops', f'{d}/out'
    write(f'{ops}/sublst_deep_omission_drop.py', DROP_FL)
    write(f'{ops}/sublst_cumulative.py', MERGE_FL)
    os.makedirs(out)
    lsts, gate = ['00h', '13h'], '{"13h": "inf", "00h": "1.7"}'
    rows = {'00h': ['a', 'b', 'c'], '13h': ['d', 'e']}
    det = ['pertie_detections.csv', 'master_catalog.csv', 'selected_all.csv']
    src = 'source_catalogs_V/23MHz_source_members.csv'
    for L in lsts:
        for rel in det + [src]:
            keep = [c for c in rows[L] if rel != src or c not in ('b', 'd')]
            write_csv(f'{d}/runs/{L}/{rel}', ['cand_id', 'x'], [dict(cand_id=c, x='1') for c in keep])
    lst = f'{d}/T_floor.csv'
    write_csv(lst, ['cand_id', 'lst'], [dict(cand_id='b', lst='00h'), dict(cand_id='d', lst='13h')])
    data = open(lst, 'rb').read()
    sha = hashlib.sha256(data).hexdigest()

    def run(tables=det + [src], path=lst, pin=sha, more=()):
        for n in ('out.json', 'finished', 'deep_omission_floor.csv'):
            if os.path.exists(f'{out}/{n}'):
                os.remove(f'{out}/{n}')
        env = dict(more, TEST_RUNS=f'{d}/runs', TEST_TABLES=json.dumps(tables))
        env.update({k: v for k, v in (('EXOPIPE3_SUBLST_FLOOR_LIST', path), ('EXOPIPE3_SUBLST_FLOOR_SHA256', pin)) if v})
        p = run_runner(ops, out, lsts, gate, env)
        got = json.load(open(f'{out}/out.json')) if os.path.exists(f'{out}/out.json') else None
        return p, got
    # a list: its detections leave the detection tables, before the drop; the others and each LST's gate as without one
    p, got = run()
    assert p.returncode == 0, (p.stdout, p.stderr)
    assert {k: [r['cand_id'] for r in v] for k, v in got.items()} == dict({k: ['a', 'c', 'e'] for k in det}, **{src: ['a', 'c', 'e']}) \
        and [r['gate'] for r in got['master_catalog.csv']] == [1.7, 1.7, float('inf')], got
    assert open(f'{out}/deep_omission_floor.csv', 'rb').read() == data and os.path.exists(f'{out}/finished') \
        and 'below the elevation floor: master_catalog.csv of 00h: 1 row(s) left out' in p.stdout \
        and 'below the elevation floor: 2 detection(s) listed' in p.stdout, p.stdout
    # no list: every row stays, no copy
    p, got = run(path='', pin='')
    assert p.returncode == 0 and [r['cand_id'] for r in got['master_catalog.csv']] == list('abcde') \
        and not os.path.exists(f'{out}/deep_omission_floor.csv') and 'elevation floor' not in p.stdout, (got, p.stdout, p.stderr)
    # a source-level table that names a listed detection refuses, in any of the three columns
    for col in ('cand_id', 'member_cand_id', 'best_cand_id'):
        for L in lsts:
            write_csv(f'{d}/runs/{L}/V_sources_survivors.csv', ['source_id', col], [{'source_id': 'J', col: 'b' if L == '00h' else 'e'}])
        p, got = run(tables=['V_sources_survivors.csv'])
        assert p.returncode == 2 and got is None and 'holds 1 detection(s) of the below-floor list (e.g. b)' in p.stderr \
            and 'V_sources_survivors.csv of the 00h run' in p.stderr, (col, p.stdout, p.stderr)
    # the list and its sha256: one without the other, other bytes, no file, no cand_id column - before the merge runs
    write_csv(f'{d}/cols.csv', ['cand', 'lst'], [dict(cand='b', lst='00h')])
    cols = hashlib.sha256(open(f'{d}/cols.csv', 'rb').read()).hexdigest()
    for path, pin, want in ((lst, '', 'go together'), ('', sha, 'go together'), (lst, '0' * 64, 'has sha256'),
                            (f'{d}/none.csv', sha, 'cannot be read'), (f'{d}/cols.csv', cols, 'has no columns cand_id and lst')):
        p, got = run(path=path, pin=pin)
        assert p.returncode == 2 and got is None and want in p.stderr, (want, p.stdout, p.stderr)
    # a production edit past the wrap refuses with a list and passes without one
    write(f'{ops}/sublst_deep_omission_drop.py', DROP_FL + '\n\ndef also(rows):\n    return filter_rows(1, 2, 3, rows)\n')
    p, got = run()
    assert p.returncode == 2 and got is None and 'filter_rows is named again' in p.stderr, p.stderr
    p, got = run(path='', pin='')
    assert p.returncode == 0 and got, p.stderr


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
    tests = [test_match, test_gate, test_reasons, test_below_floor_list, test_reason_check, test_named_approvals, test_second_pass,
             test_pixel_route_hides_nothing, test_equal_cand_id_ambiguity, test_row_only_wrong_reason_refuses,
             test_source_approval_with_member_still_served_refuses, test_multi_pages_are_no_retired_fork, test_gate_boundaries,
             test_ledger_tie_refuses, test_search_floor, test_mask_elevation,
             test_switch, test_both_tiers_approvals_together, test_committed,
             test_omission_record, test_tier_rules_keep, test_tier_rule3_keep, test_served_test_keep_wrap, test_omission_by_rule,
             test_one_left_by_rule, test_the_eight_of_19h, test_why_left, test_singles_of_the_grouping_refuse,
             test_runner_gates_and_census, test_runner_merge, test_runner_below_floor, test_run_through]
    assert {t.__name__ for t in tests} == {n for n in globals() if n.startswith('test_')}, 'a test is not listed'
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
