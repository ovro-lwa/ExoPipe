"""The 10-minute switch's served-removals gate (lib/serve/tenmin_removals.py) and the cumulative merge's per-LST re-judging gate
(lib/catalog/wraps/sublst_rejudge_per_lst.py, sublst_build.merge_call / scripts.run_through):

  1. the match: the same detection under the same cand_id, or renamed and moved within the band's radius, is KEPT; two candidates within
     the radius, or a band without one, REFUSE; the second pass over the rows both sides left unmatched (served catalog position within
     the radius, or within 2 pixels of the band's master grid), its cap and its flux test; the record lookups admit the same way;
  2. the gate: each cause of this tier passes by its rule and refuses while that rule has no ruling; a loss without a cause refuses; the
     multiples page against the main page; a page row labeled "real" leaves no page without its entry; an incomplete served version refuses;
     an absent U is a first publish;
  3. the causes from the records (the catalog step's four before the conformance, elevation, deep omission, the conformance's vetoes,
     search-tier, envelope, row-line, measurement), in their order; the new search's own horizon mask (search_v.zenith_elevation_deg at the frame's search_v.frame_mid_time, the frame the
     served frame_times.csv names) equal to make_masks' own value to 1e-6 deg (synthetic; and the real rows V1_14h_2025-05-07T01_32MHz_0040
     24.9317 deg and V1_19h_2025-04-14T00_41MHz_0000 24.9986 deg when the files are present), and its refusals;
  4. the switch: serve --tier sublst's switch_stage seals only through the gate (refused: U unchanged, the build back; passed: switched),
     and the dry form (removals_describe) says which;
  5. the deep-omission record of a build and tier rule 3's KEEP;
  6. the per-LST runner of the merge's re-judging;
  7. why_left, the reasons in the refusal of a label carry.

Run: python3 tests/test_tenmin_removals.py, or pytest. Scratch under tempfile.gettempdir() (TMPDIR)."""
import contextlib
import csv
import filecmp
import hashlib
import inspect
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
RULING = 'R-TEST-20261225'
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


def make_run(d, rows, sources, queues=None):
    """A 10-minute run: master_catalog.csv / selected_all.csv of ``rows``; frame_times.csv of their windows;
    ``sources`` {(cat dir, band, source_id): [cand_ids]}; ``queues`` {queue file: [page ids]} (default: each page names every source of its catalog)."""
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
    if queues is None:
        queues = {f'queue_p3s3_{c}.txt': [f'{sid}_13h_2025-04-01T02_{band}' for (sub, band, sid) in sources if sub == f'source_catalogs_{c}']
                  for c in ('V', 'I', 'V_multi', 'I_multi')}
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


def gate_in(d, entries=(), ev=None):
    """TR.gate on the world of ``d`` (served at d/Run_SLSTB, a plain legacy directory)."""
    return TR.gate(f'{d}/Run_SLSTB', f'{d}/Run_SLSTB', entries, 'SLSTB', radius=RAD, evidence=ev or evidence(d))


def exclusions(rows=()):
    """The patch of the gate's read of the exclusion list: ``rows`` [(LST, band, date)] excluded, nothing else."""
    from exopipe.phase3.core import exclusions as E
    from exopipe.phase3.lib.serve import exclusion_gate as EG
    path = f'{TMP}/data_decisions.csv'
    write_csv(path, ['lst', 'subband', 'date', 'verdict', 'reason'], [(*r, 'exclude', 'a test') for r in rows])
    return EG, 'fresh_exclusions', lambda tier: E.for_tier(tier, fresh=True, path=path)


def run_gate(d, entries, new, ev=None, excluded=()):
    """(the gate's answer or the text of its refusal, the gate)"""
    g = gate_in(d, entries, ev)
    with patch(exclusions(excluded)):
        try:
            return g(new), g
        except Refusal as e:
            return str(e), g


def losses(d):
    """{(page, cand_id): its line} of the list beside the version that passed last."""
    with open(f'{d}/{SR.LIST_FILE}', newline='') as f:
        return {(r['page'], r['cand_id']): r for r in csv.DictReader(f)}


def without_ruling(key):
    """While it holds, the configuration's ``key`` ('section.KEY') stands without its ruling."""
    sec, k = key.split('.')
    return patch((getattr(CFG, sec), 'RULED', {x: v for x, v in getattr(CFG, sec).RULED.items() if x != k}))


def label(run, page, source, verdict, action='classify', at=None):
    """One more line in the label journal judgements_<page> of ``run`` (``at``: its stored position, RA and Dec in deg)."""
    p = f'{run}/judgements_{page}/judgements.jsonl'
    old = open(p).read() if os.path.isfile(p) else ''
    write(p, old + json.dumps(dict(dict(src_ra=str(at[0]), src_dec=str(at[1])) if at else {}, action=action, scope='source',
                                   source_id=source, judge_confidence=verdict)) + '\n')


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
        make_run(f'{d}/o', [other], {}))[other['cand_id']]}, RAD)
    assert other['cand_id'] not in m2['map'], m2['map']
    assert TR.translate({'rows': {'master_catalog.csv': {'X'}}, 'sources': {}}, {})['rows']['master_catalog.csv'] == {'new:X'}
    # two candidates within the radius of one served row: AMBIGUOUS
    amb = [mc_row(A, 100.0, 30.0), mc_row('V1_13h_2025-04-01T01_23MHz_0007', 101.02, 30.0),
           mc_row('V1_13h_2025-04-01T01_23MHz_0008', 100.98, 30.0), mc_row(IK, 120.0, 10.0)]
    m3 = TR.match(TR.catalog_rows(S), TR.catalog_rows(make_run(f'{d}/amb', amb, {})), RAD)
    assert m3['ambiguous'] and m3['ambiguous'][0][0] == B2, m3
    # the same cand_id beyond the radius is not the same detection
    far = [dict(mc_row(A, 100.0, 30.0), peak_ra=100.0, peak_dec=31.0)]
    m4 = TR.match(TR.catalog_rows(S), TR.catalog_rows(make_run(f'{d}/far', far, {})), RAD)
    assert A not in m4['map'].values(), m4
    # a band without a radius, and a row without a finite position, REFUSE
    assert 'has no match radius' in refuses(TR.match, TR.catalog_rows(S), TR.catalog_rows(N), {'32MHz': 1.0})
    bad = make_run(f'{d}/bad', [dict(mc_row(A, 100.0, 30.0), peak_ra='nan')], {})
    assert 'no finite position' in refuses(TR.catalog_rows, bad)
    write_csv(f'{d}/nocol/master_catalog.csv', ['cand_id', 'lst'], [])
    assert 'has no column' in refuses(TR.catalog_rows, f'{d}/nocol')
    assert TR.radii({'23MHz': '14.06'}) == {'23MHz': 14.06} and 'no match radius' in refuses(TR.radii, {})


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
    ok, g = run_gate(d, (), moved('near', 20.45))
    assert ok[0] is True and '0 detections lost' in ok[1] and '1 by the second pass' in g.lines[-1], (ok, g.lines)
    why, _ = run_gate(d, (), moved('two', 20.45, 19.55))
    assert f'  {LOST}: more than one new row within the match radius: V1_13h_2025-04-01T02_23MHz_0009, V1_13h_2025-04-01T02_23MHz_0010' in why, why
    with patch((CFG.serve, 'SUBLST_REMOVALS_MATCH_PIXELS', 0)):
        why, _ = run_gate(d, (), moved('near0', 20.45))
    assert '2 losses without an approved rule' in why and LOST in why, why
    # the record lookups admit as the match does: within the radius of the CATALOG position, or within 2 pixels and 2
    # radii (28.12 arcmin): X(5)'s record 2.0 pixels away is 30 arcmin away - not admitted
    e = fresh('second_records')
    X = lambda k: f'V1_13h_2025-04-01T{k:02d}_23MHz_0000'
    S = make_run(f'{e}/Run_SLSTB', [dict(mc_row(X(1), 100.0, 30.0), ra=100.6), mc_row(X(2), 105.0, 30.0),
                                    mc_row(X(3), 108.0, 30.0), mc_row(X(4), 111.0, 30.0), mc_row(X(5), 113.0, 30.0)], {})
    N = make_run(f'{e}/new', [], {})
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


def review_world(name, new_rows=(), ledger=(), x=(110.0, 20.0), in_a=False, new_src=None):
    """Served: A and LOST at ``x`` (S/N 7; in source JX, or with A in J0640+3000 when ``in_a``); new: A and ``new_rows``;
    the search job's gate ledger of LOST's window ``ledger``."""
    d, V = fresh('rev_' + name), 'source_catalogs_V'
    src = {(V, '23MHz', 'J0640+3000'): [A, LOST]} if in_a else {(V, '23MHz', 'J0640+3000'): [A], (V, '23MHz', 'JX'): [LOST]}
    make_run(f'{d}/Run_SLSTB', [mc_row(A, 100.0, 30.0), mc_row(LOST, *x)], src)
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0)] + list(new_rows),
                 new_src if new_src is not None else {(V, '23MHz', 'J0640+3000'): [A]})
    write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', LED_COLS, list(ledger))
    return d, N


def test_pixel_route_hides_nothing():
    """The review's finding: LOST, lost to a veto that is no rule of the gate, was absorbed by an UNRELATED new row of its
    window 1.9 master-grid pixels away (28.5 arcmin, beyond 2 radii = 28.12 arcmin), S/N 30 against 7. Now the pair is not
    admitted (cap and flux, each alone too), whether the new row is in its own source, in LOST's kept source, or in none."""
    veto = [led_row('sanity', snr=5.1)]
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
        out, _ = run_gate(d, (), N)
        assert isinstance(out, str) and '1 losses without an approved rule' in out and f': {LOST} (23MHz): search_veto - ' in out, (name, out)
        lines = out.splitlines()        # a refusal carries the report
        nadm = [x for x in lines if x.startswith(f'  second pass NOT admitted: served {LOST} - new {N42}')]
        assert len(nadm) == 1 and all(w in nadm[0] for w in want) and \
            all(w not in nadm[0] for w in {'beyond 2 radii', 'peak flux inconsistent'} - set(want)), (name, nadm)
    # the same row within the cap and of a consistent flux (1.8 pixels, 27 arcmin, S/N 7): kept, as before
    d, N = review_world('kept', [mc_row(N42, 110.0, 20.0 + 1.8 / GRID_PX)], veto, in_a=True,
                        new_src={('source_catalogs_V', '23MHz', 'J0640+3000'): [A, N42]})
    out, _ = run_gate(d, (), N)
    assert out[0] is True and '0 detections lost' in out[1], out


def test_equal_cand_id_ambiguity():
    """The review's finding: equal cand_ids paired before any ambiguity count. Served LOST (_0000) and Y (_0001) 7 arcmin
    apart; the new search numbers Y's re-detection _0000: AMBIGUOUS (the gate refuses), not LOST kept and Y lost. Two
    neighbors within the radius that both keep their numbers are ambiguous too: a swap of the numbers looks the same."""
    d = fresh('rev_eqid')
    Y = 'V1_13h_2025-04-01T02_23MHz_0001'
    S = make_run(f'{d}/Run_SLSTB', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 7 / 60)],
                 {('source_catalogs_V', '23MHz', 'J0640+3000'): [A, LOST, Y]})
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0 + 7 / 60)],
                 {('source_catalogs_V', '23MHz', 'J0640+3000'): [A, LOST]})
    m = TR.match(TR.catalog_rows(S), TR.catalog_rows(N), RAD)
    assert m['ambiguous'] == [(LOST, [LOST])] and m['map'][A] == A, m
    out, _ = run_gate(d, (), N)
    assert f'  {LOST}: more than one new row within the match radius: {LOST}' in out, out
    for name, rows in (('swap', [mc_row(LOST, 110.0, 20.0 + 7 / 60), mc_row(Y, 110.0, 20.0)]),
                       ('both', [mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 7 / 60)])):
        N2 = make_run(f'{d}/{name}', [mc_row(A, 100.0, 30.0)] + rows, {})
        m = TR.match(TR.catalog_rows(S), TR.catalog_rows(N2), RAD)
        assert sorted(a for a, _ in m['ambiguous']) == [LOST, Y], (name, m)
    # one side only: a new row (a new number) within the radius of served LOST, which keeps its number (another new row
    # could be LOST's re-detection); served LOST alone vs new LOST and Y - each side counts
    N4 = make_run(f'{d}/one_new', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 7 / 60)], {})
    S4 = make_run(f'{d}/one_srv', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0)], {})
    m = TR.match(TR.catalog_rows(S4), TR.catalog_rows(N4), RAD)
    assert m['ambiguous'] == [(LOST, [LOST, Y])], m
    # a neighbor beyond the radius: no ambiguity
    N3 = make_run(f'{d}/far', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 20 / 60)], {})
    S3 = make_run(f'{d}/sfar', [mc_row(A, 100.0, 30.0), mc_row(LOST, 110.0, 20.0), mc_row(Y, 110.0, 20.0 + 20 / 60)], {})
    m = TR.match(TR.catalog_rows(S3), TR.catalog_rows(N3), RAD)
    assert not m['ambiguous'] and m['map'] == {A: A, LOST: LOST, Y: Y}, m


def test_gate_boundaries():
    """Through gate(): the match radius (23 MHz, 14.06 arcmin) at Dec 70, where an RA offset beyond the radius is more than 2
    pixels (the pixel route cannot take it): 13.9 arcmin kept, 14.3 arcmin lost; the 2-pixel tolerance at Dec 60 (a pixel
    of RA 7.5 arcmin, within 2 radii): 2.0 pixels kept, 2.5 pixels lost; and the record lookups' 2 pixels: an envelope
    gate-ledger row 2.0 pixels from LOST makes it an 'envelope' removal, 2.5 pixels away it is 'not_redetected'."""
    import math
    ra_for = lambda arcmin, dec: 110.0 + arcmin / 60.0 / math.cos(math.radians(dec))
    for name, dec, off, kept in (('r_in', 70.0, 13.9, True), ('r_out', 70.0, 14.3, False),
                                 ('p_in', 60.0, None, True), ('p_out', 60.0, None, False)):
        ra = ra_for(off, dec) if off is not None else 110.0 + (2.0 if kept else 2.5) / GRID_PX
        d, N = review_world(name, [mc_row(N42, ra, dec)], x=(110.0, dec), in_a=True,
                            new_src={('source_catalogs_V', '23MHz', 'J0640+3000'): [A, N42]})
        out, _ = run_gate(d, (), N)
        if kept:
            assert out[0] is True and '0 detections lost' in out[1], (name, out)
        else:
            assert isinstance(out, str) and '1 losses without' in out and LOST in out, (name, out)
    for name, px, want in (('l_in', 2.0, True), ('l_out', 2.5, False)):
        d, N = review_world(name, x=(110.0, 60.0),
                            ledger=[led_row('gaussfit-size', role='gate:envelope', ra=110.0 + px / GRID_PX, dec=60.0)])
        out, _ = run_gate(d, (), N)
        if want:
            assert out[0] is True, (name, out)
        else:
            assert isinstance(out, str) and f'{LOST} (23MHz): not_redetected - ' in out, (name, out)


# ---- 2. the gate -------------------------------------------------------------------------------------------------------
REJ_COLS = ['veto', 'cell', 'subband', 'stokes', 'tier', 'ts', 'ra_deg', 'dec_deg', 'snr', 'pos_err_arcsec', 'cand_id', 'detail']
LED_COLS = ['date', 'ra', 'dec', 'snr', 'final', 'veto_reason', 'size_role', 'size_verdict']
N42 = 'V1_13h_2025-04-01T02_23MHz_0042'
J2 = 'J0720+2000'                        # the page row of LOST
VETO = {                                 # the conformance's words
    'table': 'per-band per-Stokes table: [el25-35] table: parent S=4 at 0.89 bw (image-pixel) < 1.00 (bin 3-5) (Gregg 2026-09-05/06)',
    'daytime': 'daytime: Sun 1.5 to 6.1 deg over the frame (solar gate 2026-09-26/27)',
    'sun limits': 'twilight: Sun -11.1 to -9.3 deg, the whole image above the limits of -12 deg rising and -18 deg setting (Gregg 2026-12-27)',
    'jupiter-track': 'jupiter-track: within 5.0 deg of Jupiter on co-added night 2024-12-18 (Gregg 2026-09-18)'}


def led_row(veto, snr=7.0, final=0, role='', ra=110.0, dec=20.0):
    return dict(date='2025-04-01T02', ra=ra, dec=dec, snr=snr, final=final, veto_reason=veto, size_role=role, size_verdict=veto)


def rejected(d, *rows):
    """The LST run's rejected.csv: ``rows`` [(cand_id, its veto, RA, Dec)]."""
    write_csv(f'{d}/lst_13h/rejected.csv', REJ_COLS, [dict(veto=v, cell='13h_23MHz', subband='23MHz', stokes=c[0], ra_deg=ra, dec_deg=dec,
                                                           cand_id=c) for c, v, ra, dec in rows])


STEP = {                                 # the catalog step's records before the conformance: {cause: (file, the words of its columns)}
    'merge_refused': (TR.MERGE_REFUSED, dict(refusal_reason='no final ledger row')),
    'deep_search': (TR.DEEP_REFUSED, dict(deep_search_gate='searchtier', deep_omission='deep omission verdict OMIT')),
    'deep_search/stale_input': (TR.DEEP_REFUSED, dict(deep_search_gate='stale_input', deep_omission='deep omission: no row')),
    'flux_scale': (TR.FLUX_REFUSED, dict(flux_scale_rule='flux scale 23MHz 0.045 degenerate-flatDC, outside 0.33-3')),
    'ghost_track': (TR.GHOST_REMOVED, dict(parent='HyaA', offset_arcmin='1.51', radius_arcmin='13.35'))}


def step_record(d, cause, *rows, **words):
    """The record of the LST that holds the catalog ``rows`` (mc_row) under ``cause`` (STEP; ``words``: other words, None: without that
    column), with its writer's columns: the ghost gate's are its own (tier_sublst.GHOST_COLS), S/N there without its sign."""
    from exopipe.phase3.lib.catalog.tier_sublst import GHOST_COLS
    f, say = STEP[cause]
    say = {k: v for k, v in {**say, **words}.items() if v is not None}
    if f == TR.GHOST_REMOVED:
        rows = [dict(cand_id=r['cand_id'], cell=f'{r["lst"]}_{r["date"].split("T")[0]}', subband=r['band'], stokes=r['stokes'], tier='10min',
                     ts=r['date'], snr=f'{abs(float(r["snr"])):.2f}', ra_deg=r['ra'], dec_deg=r['dec']) for r in rows]
    write_csv(f'{d}/lst_13h/{f}', [c for c in GHOST_COLS if words.get(c, '') is not None] if f == TR.GHOST_REMOVED else [c for c in MC_COLS if 'peak' not in c] + list(say),
              [dict(r, **say) for r in rows])


def left_behind(cause, d, N, C):
    """The record that a removal of ``C``, served at (110, 20), by the rule ``cause`` leaves in the inputs of the version ``N``."""
    S, job = C[0], f'{d}/jobs/13h_23MHz_{C[0]}'
    if cause == 'elevation':
        write_csv(f'{d}/lst_13h/master_catalog_elevation_floor.csv', MC_COLS + ['window_elevation_deg'],
                  [dict(mc_row(C, 110.0, 20.0), window_elevation_deg='24.9')])
    elif cause == 'deep_omission':
        write_csv(f'{d}/lst_13h/master_catalog.csv', MC_COLS, [mc_row(C, 110.0, 20.0)])
        omission_record(N, [('13h', '23MHz', '2025-04-01', S, 'OMIT')], [drop(C)])
    elif cause in VETO:
        rejected(d, (C, VETO[cause], 110.0, 20.0))
    elif cause in STEP:
        step_record(d, cause, mc_row(C, 110.0, 20.0))
    else:                               # the search job's own; of a refused window, its refusal and a ledger without the row
        if cause == 'search_tier':
            write_csv(f'{job}/refusals/13h_23MHz{TR.SEARCHTIER}', None,
                      [['13h', '23MHz', '2025-04-01T02', S, '0.9', '0.5', 'ratio2xmedian', 'utc']], header=False)
        veto, role = {'envelope': ('gaussfit-size', 'gate:envelope'), 'row_line': ('row-line', '')}.get(cause, (cause.split('/')[-1], ''))
        write_csv(f'{job}/v_deep_ledger.csv', LED_COLS, [led_row(veto, role=role)] if cause != 'search_tier' else [])


def lost_world(name, S='V', back=None, multi=False, cand=None):
    """Served: A and IK as in served_world, and one detection C of Stokes ``S`` on the main page's row J0720+2000 (``multi``: on the
    multiples page's too); the new version holds A and IK, and C in its catalog when ``back`` (a new cand_id) says under which
    name. -> (d, the new version, C)"""
    d, C = fresh(name), cand or LOST.replace('V1', f'{S}1')
    keep = {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_I', '23MHz', 'J0800+1000'): [IK]}
    rows = [mc_row(A, 100.0, 30.0), mc_row(IK, 120.0, 10.0)]
    make_run(f'{d}/Run_SLSTB', rows + [mc_row(C, 110.0, 20.0)], {**keep, **{
        (f'source_catalogs_{S}{x}', '23MHz', J2): [C] for x in ('', '_multi')[:1 + multi]}})
    return d, make_run(f'{d}/new', rows + ([mc_row(back, 110.0, 20.0)] if back else []), keep), C


def test_gate():
    d = fresh('gate')
    served_world(f'{d}/Run_SLSTB')
    same = new_world(f'{d}/same', keep_lost=True)
    ok, g = run_gate(d, (), same)
    assert ok[0] is True and '0 detections lost' in ok[1] and g.lines == [
        'matched: 4 new rows to served rows; 2 renamed, 1 moved more than 0.1 arcmin, 0 by the second pass (catalog position or pixels), '
        '0 ambiguous'] and losses(d) == {}, (ok, g.lines)
    # a detection that left without a record: refused on each page that showed it, a fault and no question; nothing is written
    os.remove(f'{d}/SERVED_REMOVALS.csv')
    N = new_world(f'{d}/new')
    why, _ = run_gate(d, (), N)
    assert why.startswith(f'served_removals_approved: the version {N} against {d}/Run_SLSTB: 2 losses without an approved rule') \
        and all(f'  {p} {J2}: {LOST} (23MHz): unexplained - no search job with a gate ledger at ' in why for p in ('V', 'V_multi')) \
        and 'for us to repair, not a question to Gregg' in why and "Gregg's word" not in why and not os.path.exists(f'{d}/SERVED_REMOVALS.csv'), why
    # its record: passed, counted by page and rule, listed beside the version
    left_behind('row_line', d, N, LOST)
    ok, g = run_gate(d, (), N)
    ids = ', '.join(CFG.ruled('search_sublst.SANITY_I_X'))
    assert ok[0] is True and '2 detections lost, each by an approved rule' in ok[1] and g.lines[:4] == [
        'V: 1 detections lost; 1 page rows disappear, 0 stay with fewer detections',
        f'  row_line: 1 detections of 1 page rows (search_sublst.SANITY_I_X: {ids})',
        'V_multi: 1 detections lost; 1 page rows disappear, 0 stay with fewer detections',
        f'  row_line: 1 detections of 1 page rows (search_sublst.SANITY_I_X: {ids})'], (ok, g.lines)
    assert set(losses(d)) == {('V', LOST), ('V_multi', LOST)} and losses(d)[('V', LOST)]['cause'] == 'row_line', losses(d)
    # an ambiguous match refuses even when nothing is lost; a new version whose queue does not name a source shows none of it
    amb = make_run(f'{d}/amb', [mc_row(A, 100.0, 30.0), mc_row('V1_13h_2025-04-01T01_23MHz_0007', 101.02, 30.0),
                                mc_row('V1_13h_2025-04-01T01_23MHz_0008', 100.98, 30.0), mc_row(IK, 120.0, 10.0),
                                mc_row('V1_13h_2025-04-01T02_23MHz_0009', 110.0, 20.0)], {})
    why, _ = run_gate(d, (), amb)
    assert f'  {B2}: more than one new row within the match radius: V1_13h_2025-04-01T01_23MHz_0007, V1_13h_2025-04-01T01_23MHz_0008' in why, why
    unnamed = new_world(f'{d}/unnamed', keep_lost=True, queue_v=[f'{J2}_13h_2025-04-01T02_23MHz'])
    why, _ = run_gate(d, (), unnamed)
    assert '1 losses without' in why and f'V J0640+3000: {A} (23MHz): unexplained - in the new catalog as {A}, on no page: no record' in why, why
    # the served side: incomplete -> refused; U absent -> a first publish (passes, nothing compared)
    os.remove(f'{d}/Run_SLSTB/selected_all.csv')
    why, _ = run_gate(d, (), same)
    assert 'holds no selected_all.csv' in why, why
    g2 = TR.gate(f'{fresh("gate_absent")}/Run_SLSTB', None, (), 'SLSTB', radius=RAD)
    assert g2(same)[0] is True and 'first publish' in g2(same)[1]


def test_each_cause():
    """Each rule of this tier passes a detection that its record names, and refuses it while the rule stands without its ruling."""
    done = set()
    cases = [(c, S, {}) for c in ('deep_search', 'flux_scale', 'ghost_track', 'elevation', 'deep_omission', *VETO, 'search_tier', 'envelope', 'row_line', 'measurement/reject_local_snr',
                                  'measurement/mstruct', 'measurement/mstruct_I', 'exclusion', 'sun limits') for S in 'VI']
    cases += [(c, S, dict(back=f'{S}1_13h_2025-04-01T02_23MHz_0009')) for c in SR.SINGLE_TESTS for S in 'VI']
    for cause, S, kw in cases:
        d, N, C = lost_world('cause', S, cand=f'{S}1_13h_2024-12-28T02_23MHz_0000' if cause == 'ghost_track' else None, **kw)
        ex = [('13h', '23MHz', '2025-04-01')] if cause == 'exclusion' else ()
        if kw:
            at = dict(zip(SR.SINGLE_TESTS, (dict(stack=[(kw['back'], 7.2, 1.2)]), dict(size=[(kw['back'], 7.5, 'size 1.9 beams')]),
                                            dict(below=[(kw['back'], 6.2)]))))[cause]
            builder(N, S=S, **at)
        elif cause == 'sun limits':
            write_csv(f'{N}/deep_omission_floor.csv', BF_COLS, [bf_row(C, 110.0, 20.0, 40.0, 40.1, DARK)])
        elif cause != 'exclusion':
            left_behind(cause, d, N, C)
        key = TR.RULES[cause]
        key = key[S] if isinstance(key, dict) else key
        ok, g = run_gate(d, (), N, excluded=ex)
        assert ok[0] is True and g.record['pages'] == {S: dict(detections=1, rows_that_disappear=1, rows_that_stay=0, causes={
            cause: [1, 1]})}, (cause, S, ok, g.lines)
        x = losses(d)[(S, C)]
        assert (x['cause'], x['rule'], x['ruling'], x['the_row'], x['page_row']) == (cause, key, ' '.join(CFG.ruled(key)), 'disappears', J2), x
        with without_ruling(key):
            why, _ = run_gate(d, (), N, excluded=ex)
        assert isinstance(why, str) and f'  {S} {J2}: {C} (23MHz): {cause} - ' in why and why.count(' - in ') < 2 \
            and f' - {key} stands in the configuration without a ruling' in why, (cause, S, why)
        done.add(cause)
    assert done == set(TR.RULES) - {'grouping', 'two-window rule'}, set(TR.RULES) ^ done       # (these two: test_multiples_page)


def test_no_cause():
    """A record that is no rule of the pipeline, or none: refused, for us to repair."""
    for name, put, words in (
            ('sanity', lambda d, N: left_behind('sanity', d, N, LOST), 'search_veto - v_deep_ledger.csv row at 0.00 arcmin, S/N 7.0: sanity'),
            ('passes', lambda d, N: write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', LED_COLS, [led_row('', final=1)]), 'unexplained - '),
            ('not_found', lambda d, N: write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', LED_COLS, []), 'not_redetected - no v_deep_ledger'),
            ('words', lambda d, N: rejected(d, (LOST, 'by hand', 110.0, 20.0)), 'unexplained - rejected.csv '),
            ('merge', lambda d, N: left_behind('merge_refused', d, N, LOST),
             f'merge_refused - master_catalog_refused.csv {LOST}: no final ledger row at 0.06 arcmin'),
            ('stale', lambda d, N: left_behind('deep_search/stale_input', d, N, LOST),
             f'deep_search/stale_input - master_catalog_deepsearch_refused.csv {LOST}: stale_input, deep omission: no row at 0.06 arcmin'),
            ('ghost', lambda d, N: left_behind('ghost_track', d, N, LOST),
             f'ghost_track/2025-04-01 - master_catalog_ghost_removed.csv {LOST}: HyaA, 1.51, 13.35 at 0.06 arcmin')):
        d, N, _C = lost_world(f'no_{name}')
        put(d, N)
        why, _ = run_gate(d, (), N)
        assert isinstance(why, str) and f'  V {J2}: {LOST} (23MHz): {words}' in why and '1 losses without an approved rule' in why, (name, why)
        # an entry of an earlier ruling passes it for the very cause it records, for no other; 'unexplained' is the lack of one
        cause = words.split(' - ')[0]
        named = ('SLSTB', LOST, RULING, cause)
        if cause != SR.UNEXPLAINED:
            ok, _ = run_gate(d, (named,), N)
            assert ok[0] is True and (losses(d)[('V', LOST)]['rule'], losses(d)[('V', LOST)]['ruling']) == ('approved by name', RULING), (name, ok)
        for e in (*(named,) * (cause == SR.UNEXPLAINED), ('SLSTB', LOST, RULING, 'envelope'), ('SLSTB', LOST, RULING), ('P3S5', LOST, RULING, cause), ('SLSTB', f'V/23MHz:{J2}', RULING, cause)):
            why, _ = run_gate(d, (e,), N)
            assert isinstance(why, str) and '1 losses without an approved rule' in why, (name, e, why)
    # a builder's record whose values contradict its test
    d, N, C = lost_world('contradicts', back='V1_13h_2025-04-01T02_23MHz_0009')
    builder(N, stack=[('V1_13h_2025-04-01T02_23MHz_0009', 9.2, 1.2)], S='V')
    why, _ = run_gate(d, (), N)
    assert f'unexplained - in the new catalog as V1_13h_2025-04-01T02_23MHz_0009, on no page: {SR.SINGLE_TESTS[0]} (S/N 9.2, limit 8.4' in why, why


def test_deep_omission():
    """The merge's drop counts only when the decision table that the version names omits the cell, or every member cell of a wide band."""
    member = 'member 27MHz {0}: wideband-member: 27MHz {0} this night'
    for name, cells, why_lost, words in (
            ('keep', [('23MHz', 'KEEP')], None, 'verdict KEEP, not OMIT'), ('absent', [('23MHz', 'ABSENT')], None, 'verdict ABSENT, not OMIT'),
            ('norow', [('27MHz', 'OMIT')], None, 'verdict no row'), ('member', [('23MHz', 'KEEP'), ('27MHz', 'OMIT')], member.format('OMIT'), None),
            ('member_absent', [('27MHz', 'ABSENT')], member.format('ABSENT'), 'member verdicts in the table 27MHz ABSENT'),
            ('changed', [('23MHz', 'OMIT')], None, 'is not the decision table')):
        d, N, C = lost_world(f'omission_{name}')
        write_csv(f'{d}/lst_13h/master_catalog.csv', MC_COLS, [mc_row(C, 110.0, 20.0)])
        omission_record(N, [('13h', b, '2025-04-01', 'V', v) for b, v in cells], [drop(C, **(dict(why=why_lost) if why_lost else {}))])
        if name == 'changed':
            write(f'{N}/{TR.OMISSION_TABLE}', open(f'{N}/{TR.OMISSION_TABLE}').read().replace('test', 'tset'))
        out, g = run_gate(d, (), N)
        assert (out[0] is True and g.record['pages']['V']['causes'] == {'deep_omission': [1, 1]}) if words is None else (
            f'  V {J2}: {C} (23MHz): unexplained - deep_omission_dropped.csv ' in out and words in out), (name, out)


def test_multiples_page():
    """A detection that the main page still shows and the multiples page does not: the rule of two windows, or the grouping, or a fault."""
    V, M, X, L3 = 'source_catalogs_V', 'source_catalogs_V_multi', 'V1_13h_2025-04-01T03_23MHz_0000', 'V1_13h_2025-04-01T02_23MHz_0003'
    rows = [mc_row(LOST, 110.0, 20.0), mc_row(L3, 110.0, 21.0), mc_row(X, 110.05, 20.0)]

    def world(name, members, page, flagged=()):
        d = fresh(f'multi_{name}')
        at = [r for r in rows if r['cand_id'] in members]
        make_run(f'{d}/Run_SLSTB', at, {(V, '23MHz', J2): members, (M, '23MHz', J2): members})
        N = make_run(f'{d}/new', at, {(V, '23MHz', sid): mem for sid, mem in page.items()})
        for t in ('sb', 'wb'):                  # the builder's catalogs of the tier, which the multiples rule flags
            write_csv(f'{N}/source_catalogs_V_{t}/23MHz_sources_survivors.csv', ['source_id', 'band', 'multiple', 'multiples_id'],
                      [(sid, '23MHz', sid in flagged, sid) for sid in page] if t == 'sb' else [])
            write_csv(f'{N}/source_catalogs_V_{t}/23MHz_source_members.csv', ['source_id', 'band', 'cand_id'],
                      [(sid, '23MHz', c) for sid, mem in page.items() for c in mem] if t == 'sb' else [])
        return d, N
    for name, members, page, cause, key in (
            ('one', [LOST, L3], {J2: [LOST, L3]}, 'two-window rule', 'catalog_grouping.MULTIPLE_MIN'),      # two fits of one window
            ('apart', [LOST, X], {J2: [LOST], 'J0720+2001': [X]}, 'grouping', 'catalog_grouping.GROUPING')):
        d, N = world(name, members, page)
        ok, g = run_gate(d, (), N)
        assert ok[0] is True and g.record['pages'] == {'V_multi': dict(detections=2, rows_that_disappear=1, rows_that_stay=0, causes={
            cause: [2, 1]})}, (name, ok, g.lines)
        with without_ruling(key):
            why, _ = run_gate(d, (), N)
        assert '2 losses without' in why and f'V_multi {J2}: {LOST} (23MHz): {cause} - ' in why and f'{key} stands in the' in why, why
        # a label "real": it stays on the main page and leaves the multiples page, which Gregg reads too
        label(f'{d}/Run_SLSTB', 'V', J2, 'real')
        why, _ = run_gate(d, (), N)
        assert '1 page rows with the label "real"' in why and f'{J2} on page V_multi disappears (2 detections, lost: 2 {cause})' in why, why
    # one main-page row with two windows, or a source that the multiples rule names: that page is incomplete
    for name, flagged in (('two', ()), ('flagged', (J2,))):
        d, N = world(name, [LOST, X], {J2: [LOST, X]}, flagged)
        why, _ = run_gate(d, (), N)
        assert '2 losses without' in why and 'its source on the main page is a multiple, which the multiples page does not show' in why, why
    # ... and one that the rule names over two bands, each with one window
    d, N = world('bands', [LOST], {J2: [LOST]}, (J2,))
    write_csv(f'{N}/source_catalogs_V_wb/Full_sources_survivors.csv', ['source_id', 'band', 'multiple', 'multiples_id'], [(J2, 'Full', True, J2)])
    write_csv(f'{N}/source_catalogs_V_wb/Full_source_members.csv', ['source_id', 'band', 'cand_id'], [(J2, 'Full', X.replace('23MHz', 'Full'))])
    why, _ = run_gate(d, (), N)
    assert '1 losses without' in why and 'which the multiples page does not show' in why, why


def test_real_labels():
    """A row labeled exactly "real" leaves no page without its entry; the row's other labels stop nothing."""
    def world(name, *labels, rename=False):
        d, N, C = lost_world(f'label_{name}', multi=True)
        left_behind('row_line', d, N, C)
        for a in labels:
            label(f'{d}/Run_SLSTB', *a[:3], **(a[3] if len(a) > 3 else {}))
        return d, N
    d, N = world('real', ('V', J2, 'fp'), ('V', J2, 'real'))
    why, _ = run_gate(d, (), N)
    ask = '  {} on page {} disappears (1 detections, lost: 1 row_line). Its label "real" (judgements_V); the key of an approval: judgements_V:{}'
    assert '2 page rows with the label "real" would disappear' in why and all(ask.format(J2, p, J2) in why for p in ('V', 'V_multi')) \
        and 'without an approved rule' not in why, why
    ok, g = run_gate(d, (('SLSTB', f'judgements_V:{J2}', RULING),), N)
    assert ok[0] is True and f'labeled real, approved to leave: judgements_V:{J2} ({RULING})' in g.lines, (ok, g.lines)
    for e in (('P3S5', f'judgements_V:{J2}', RULING), ('SLSTB', f'judgements_V_multi:{J2}', RULING), ('SLSTB', f'V/23MHz:{J2}', RULING)):
        why, _ = run_gate(d, (e,), N)
        assert isinstance(why, str) and '2 page rows with the label "real"' in why, (e, why)
    for v in ('lean-real', 'probably-real'):
        d, N = world('soft', ('V', J2, v))
        ok, g = run_gate(d, (), N)
        assert ok[0] is True and f'labeled lean-real or probably-real, the page row disappears: {J2} (page V, {v}), {J2} (page V_multi, {v})' \
            in g.lines, (v, ok, g.lines)
    d, N = world('stored', ('V_multi', 'J0719+2001', 'real', dict(at=(110.02, 20.01))))
    why, _ = run_gate(d, (), N)
    assert f'"real" (judgements_V_multi, stored as J0719+2001); the key of an approval: judgements_V_multi:{J2}' in why, why
    d, N = world('other', ('I', J2, 'real', dict(at=(110.0, 20.0))))
    ok, g = run_gate(d, (), N)
    assert ok[0] is True, ok
    # the row stays with fewer detections: passed, named with the numbers
    d = fresh('label_stays')
    rows, V = [mc_row(A, 100.0, 30.0), mc_row(LOST, 100.05, 30.0)], ('source_catalogs_V', '23MHz', 'J0640+3000')
    make_run(f'{d}/Run_SLSTB', rows, {V: [A, LOST]})
    N = make_run(f'{d}/new', rows[:1], {V: [A]})
    write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', LED_COLS, [led_row('row-line', ra=100.05, dec=30.0)])
    label(f'{d}/Run_SLSTB', 'V', 'J0640+3000', 'real')
    ok, g = run_gate(d, (), N)
    assert ok[0] is True and 'labeled real, J0640+3000 on page V stays with fewer detections: 2 detections, lost: 1 row_line' in g.lines \
        and g.record['real_with_fewer'] == {'V J0640+3000': '2 detections, lost: 1 row_line'}, (ok, g.lines)


def test_multi_pages_are_no_retired_fork():
    """The retirement of the deep multiples pages (lib/serve/retired.py) is a deep run's alone: the 10-minute multiples pages, whose
    catalogs have the names of the deep fork's, are pages of their own."""
    from exopipe.phase3.lib.serve import retired
    d = fresh('multi_not_fork')
    st = SR.read_state(served_world(f'{d}/Run_SLSTB'), layout=TR.LAYOUT)
    assert retired.applies() and 'V_multi' in retired.CATALOGS
    assert set(SR.Pages(st, TR.LAYOUT, served=True).rows) == {('V', 'J0640+3000'), ('V', J2), ('V_multi', J2), ('I', 'J0800+1000')}
    assert {k[0] for k in SR.Pages(st, SR.DEEP, served=True).rows} == {'V', 'I'}
    res = SR.compare(st, SR.read_state(new_world(f'{d}/new', keep_lost=True), layout=TR.LAYOUT), layout=TR.LAYOUT)
    assert {x['key'] for x in res['sources']} >= {f'V_multi/23MHz:{J2}'}, res


# ---- 3. the reasons ----------------------------------------------------------------------------------------------------
def reasons_world(d):
    """Served rows lost in windows T03..T13, each with one record (T03 also with a ledger veto: the elevation record wins)."""
    W = lambda k: f'V1_13h_2025-04-01T{k:02d}_23MHz_0000'
    rows = [mc_row(W(k), 100.0 + k, 30.0, snr='6.5') for k in range(3, 14)]
    S = make_run(f'{d}/Run_SLSTB', rows + [mc_row(A, 100.0, 30.0)],
                 {('source_catalogs_V', '23MHz', 'J0640+3000'): [A], ('source_catalogs_V', '23MHz', 'JX'): [W(3)]})
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0)], {('source_catalogs_V', '23MHz', 'J0640+3000'): [A]})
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
              [dict(veto=VETO['table'], cell='13h_23MHz', subband='23MHz', stokes='V', ra_deg=105.01,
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
        dict(date='2025-04-01T07', ra=107.0, dec=30.0, snr=9.0, final=0, veto_reason='row-line'),   # nearer, but the S/N decides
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
    assert got == {3: 'elevation', 4: 'deep_omission', 5: 'table', 6: 'search_tier', 7: 'envelope', 8: 'row_line',
                   9: 'measurement/reject_local_snr', 10: 'search_veto', 11: 'unexplained', 12: 'not_redetected',
                   13: 'search_veto'}, (got, why)
    assert 'master_catalog_elevation_floor_fitted.csv' in why[W(3)][1] and 'omitted' in why[W(4)][1] \
        and 'per-band per-Stokes table' in why[W(5)][1] and 'ratio2xmedian' in why[W(6)][1], why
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
           'elevation_peak_deg', 'floor_deg', 'sun']


DARK = 'twilight: Sun -9.6 to -8.0 deg, the whole image above the limits of -12 deg rising and -18 deg setting (Gregg 2026-12-27)'


def bf_row(cid, ra, dec, el=24.9, peak=24.8, sun=''):
    """A row of the below-floor list: a master_catalog row with its two exact elevations, and why its window is outside the Sun limits."""
    return dict(mc_row(cid, ra, dec), elevation_deg=f'{el:.4f}', elevation_peak_deg=f'{peak:.4f}', floor_deg='25.0', sun=sun)


def test_below_floor_list():
    d = fresh('below_floor')
    S, N, W = reasons_world(d)
    ev = evidence(d)
    # the list: W(9)'s detection of the LST run (renamed), one 60 arcmin from W(12), one nobody serves of another LST
    far, other = 'V1_13h_2025-04-01T12_23MHz_0044', 'I1_06h_2025-01-02T05_Red_8164'
    listed = [bf_row(W(9)[:-4] + '0031', 109.01, 30.0), bf_row(W(4), 104.0, 30.0), bf_row(far, 112.0, 31.0),
              bf_row(other, 90.0, 5.0, 24.5975, 24.5017)]
    write_csv(f'{N}/deep_omission_floor.csv', BF_COLS, listed)
    why = TR.removal_reasons([W(k) for k in (4, 5, 9, 12)], TR.catalog_rows(S), N, RAD, ev, served_run=S)
    assert {k: why[W(k)][0] for k in (4, 5, 9, 12)} == {4: 'elevation', 5: 'table', 9: 'elevation', 12: 'not_redetected'}, why
    assert 'deep_omission_floor.csv ' + W(9)[:-4] + '0031 24.9000 deg (at its peak 24.8000 deg)' in why[W(9)][1], why
    # listed for the Sun alone: that cause and its words; below the floor too: the elevation
    write_csv(f'{N}/deep_omission_floor.csv', BF_COLS, [bf_row(W(9)[:-4] + '0031', 109.01, 30.0, 40.0, 40.1, DARK),
                                                        bf_row(W(4), 104.0, 30.0, sun=DARK)])
    why = TR.removal_reasons([W(k) for k in (4, 5, 9, 12)], TR.catalog_rows(S), N, RAD, ev, served_run=S)
    assert {k: why[W(k)][0] for k in (4, 5, 9, 12)} == {4: 'elevation', 5: 'table', 9: 'sun limits', 12: 'not_redetected'}, why
    assert f'deep_omission_floor.csv {W(9)[:-4]}0031: {DARK} at ' in why[W(9)][1] and 'sun limits' in TR.RULES, why
    # the nights the switch left out: named as absent, the served ones counted
    write_csv(f'{N}/nights_left_out.csv', ['lst', 'night', 'directory', 'cand_id', 'band', 'stokes'],
              [dict(lst=x.split('_')[1], night=x.split('_')[2][:10], directory='/n', cand_id=x, band='23MHz', stokes='V')
               for x in ('V1_23h_2026-12-08T01_82MHz_0001', W(3))])
    out, _ = run_gate(d, (), N)
    assert 'absent: the night 23h 2026-12-08, left out of the grouping by the 10-minute switch until the first audit: 1 detection(s) (V1_23h' \
        in out and f'({W(3)}), 1 served now' in out, out
    # a list without one of its columns refuses
    for col in BF_COLS[-4:]:
        write_csv(f'{N}/deep_omission_floor.csv', [c for c in BF_COLS if c != col], [{k: v for k, v in r.items() if k != col} for r in listed])
        why, _ = run_gate(d, (), N)
        assert isinstance(why, str) and col in why, why


def test_ledger_tie_refuses():
    """Two gate-ledger rows tie as LOST's record (same position, same S/N) and give different reasons: REFUSED (a tie never
    picks the reason); tied rows that agree: their reason."""
    d, N = review_world('tie', ledger=[led_row('row-line'), led_row('gaussfit-size', role='gate:envelope')])
    S = f'{d}/Run_SLSTB'
    why = refuses(TR.removal_reasons, [LOST], TR.catalog_rows(S), N, RAD, evidence(d), served_run=S)
    assert why and 'tie as the record' in why and 'row_line' in why and 'envelope' in why, why
    out, _ = run_gate(d, (), N)
    assert isinstance(out, str) and 'tie as the record' in out, out
    d, N = review_world('tie_same', ledger=[led_row('row-line'), led_row('row-line')])
    S = f'{d}/Run_SLSTB'
    assert TR.removal_reasons([LOST], TR.catalog_rows(S), N, RAD, evidence(d), served_run=S)[LOST][0] == 'row_line'
    # not a tie: the closer S/N decides, then the nearer position
    d, N = review_world('tie_no', ledger=[led_row('row-line', snr=7.2), led_row('gaussfit-size', role='gate:envelope',
                                                                              snr=7.1, dec=20.05)])
    S = f'{d}/Run_SLSTB'
    assert TR.removal_reasons([LOST], TR.catalog_rows(S), N, RAD, evidence(d), served_run=S)[LOST][0] == 'envelope'


def test_neighbor_hides_no_loss():
    """A gate-ledger row that passes the search and is in no later file: the detection may be that one, lost without a rule, and no neighbor's
    record hides it (the review of PR 343: at 55 MHz S/N 9.0 served, S/N 8.2 passing 0.3 arcmin away, S/N 9.05 vetoed 4.7 arcmin away)."""
    d, rad, P, O = fresh('neighbor'), {'55MHz': 6.5}, 'V1_13h_2025-04-01T02_55MHz_0001', 'V1_13h_2025-04-01T02_55MHz_0002'
    at = lambda m: 20.0 + m / 60                                                                            # noqa: E731
    S = make_run(f'{d}/Run_SLSTB', [mc_row(P, 110.0, 20.0, snr='9.0')], {})
    pas, veto = led_row('', final=1, snr='8.20', dec=at(0.3)), led_row('gaussfit-size', role='gate:envelope', snr='9.05', dec=at(-4.7))
    LF = 'lst_13h/master_catalog_elevation_floor.csv'

    def why(ledger, new=(), floor=(), rej=(), drop=(), listed=(), lst=None, excluded=False):
        N = make_run(f'{d}/new', list(new), {})
        write_csv(f'{d}/lst_13h/master_catalog.csv', MC_COLS, drop or listed if lst is None else lst)
        write_csv(f'{N}/deep_omission_floor.csv', BF_COLS, [dict(r, elevation_deg='24.9', elevation_peak_deg='24.8', floor_deg='25.0', sun='') for r in listed])
        write_csv(f'{N}/deep_omission_dropped.csv', ['kind', 'lst', 'stokes', 'band', 'cand_id', 'why'], [
            dict(kind='member', lst='13h', stokes='V', band='55MHz', cand_id=r['cand_id'], why='omitted') for r in drop])
        write_csv(f'{d}/jobs/13h_55MHz_V/v_deep_ledger.csv', LED_COLS, ledger)
        write_csv(f'{d}/jobs/13h_55MHz_V/refusals/13h_55MHz{TR.SEARCHTIER}', None, [
            ['13h', '55MHz', '2025-04-01T02', 'V', '0.9', '0.5', 'ratio2xmedian', 'utc']][:excluded], header=False)
        write_csv(f'{d}/{LF}', MC_COLS + ['window_elevation_deg'], [dict(r, window_elevation_deg='24.9') for r in floor])
        write_csv(f'{d}/lst_13h/rejected.csv', REJ_COLS, [dict(veto=VETO['table'], cell='13h_55MHz', subband='55MHz', stokes='V', cand_id=c, snr=s,
                                                                         ra_deg=110.0, dec_deg=at(m)) for c, s, m in rej])
        return TR.removal_reasons([P], TR.catalog_rows(S), N, rad, evidence(d), served_run=S)[P]
    lost = ('unexplained', 'v_deep_ledger.csv row at 0.30 arcmin, S/N 8.20 passes the search; neither the new catalog nor a record of a later step holds it')
    env = ('envelope', 'v_deep_ledger.csv row at 4.70 arcmin, S/N 9.05: gaussfit-size (size verdict gaussfit-size)')
    other = lambda snr='8.20', m=0.3, **k: mc_row(O, k.pop('ra', 110.0), at(m), snr=snr)                     # noqa: E731
    # the review's case, whichever row comes first; then with a neighbor's record of a later step
    assert why([pas, veto]) == lost and why([veto, pas]) == lost and why([pas]) == lost, why([pas, veto])
    assert why([pas, veto], floor=[other('9.05', -4.7)]) == lost and why([pas, veto], rej=[(O, '9.05', -4.7)]) == lost \
        and why([pas, veto], drop=[other('9.05', -4.7)]) == lost and why([pas, veto], listed=[other('9.05', -4.7)]) == lost
    # its mirror: the passing row is another detection, which the new catalog holds, and the vetoed row the served one
    assert why([pas, veto], [other()]) == env and why([veto]) == env, why([pas, veto], [other()])
    # ... or which a later step removed with a record: the nearest record decides, as before
    assert why([pas, veto], floor=[other()])[0] == 'elevation' and why([pas, veto], rej=[(O, '8.20', 0.3)])[0] == 'table' \
        and why([pas, veto], drop=[other()])[0] == 'deep_omission' and why([pas, veto], listed=[other()])[0] == 'elevation'
    assert why([pas, veto], listed=[other()], lst=()) == lost                   # the below-floor list has no S/N: the LST run's catalog gives it
    # held means: this S/N as written, within the radius, in this window, band and Stokes
    near = [other('8.21'), other(m=7.0), dict(other(), date='2025-04-01T03'), dict(other(), stokes='I'), dict(other(), band='59MHz')]
    assert [why([pas, veto], [r]) for r in near] == [lost] * 5
    assert why([pas, veto], [dict(other(), peak_dec=at(7.0))]) == env          # by its search or its catalog position
    # the edges of the radius, 6.5 arcmin: of the passing row from the served one, and of what holds it from the passing row
    edge = lambda m: led_row('', final=1, snr='8.20', dec=at(m))                                            # noqa: E731
    assert [why([edge(m), veto])[0] for m in (6.4, 6.6, -6.4, -6.6)] == ['unexplained', 'envelope'] * 2, [why([edge(m), veto]) for m in (6.4, 6.6)]
    assert [why([pas, veto], [other(m=m)]) for m in (6.7, 6.9)] == [env, lost] == [why([pas, veto], floor=[other(m=m)]) for m in (6.7, 6.9)]
    # no vetoed row beside the other detection's: not found again, which no rule covers
    got = why([pas], [other()])
    assert got == ('not_redetected', 'no v_deep_ledger.csv row of window 2025-04-01T02 within 6.5 arcmin but 1 of other detections, which the new '
                                     'catalog or a record holds') and 'not_redetected' not in TR.RULES, got
    # a passing row beyond the radius, or in a window that the search tier refused whole: not asked
    assert why([led_row('', final=1, snr='8.20', dec=at(7.0)), veto]) == env and why([pas, veto], excluded=True)[0] == 'search_tier'
    # the whole gate (23 MHz, radius 14.06 arcmin): refused, named; without the passing row, passed; so too when the passing row is in the
    # new catalog and no match for its peak flux (1.8 pixels = 27 arcmin away, S/N 30 against 7)
    led = [led_row('', final=1, snr='8.20', dec=at(0.3)), led_row('gaussfit-size', role='gate:envelope', snr='7.05', dec=at(-4.7))]
    d2, N = review_world('neighbor2', ledger=led)
    out, _ = run_gate(d2, (), N)
    assert isinstance(out, str) and '1 losses without an approved rule' in out and f': {LOST} (23MHz): unexplained - ' in out, out
    far = 20.0 + 1.8 / GRID_PX
    for name, new, more in (('neighbor3', (), []), ('neighbor4', [mc_row(N42, 110.0, far, snr='30.0')], [led_row('', final=1, snr='30.0', dec=far)])):
        d2, N = review_world(name, new, led[1:] + more)
        out, _ = run_gate(d2, (), N)
        assert out[0] is True and losses(d2)[('V', LOST)]['cause'] == 'envelope', (name, out)


def test_catalog_records():
    """The four records of the catalog step before the conformance: a detection that one holds is named with that record's cause, whatever
    other row or record lies there, and its passing ledger row is not lost without a rule."""
    d, rad, w = fresh('steps'), {'23MHz': 14.06}, '2024-12-28T02'
    P, O = f'V1_13h_{w}_23MHz_0001', f'V1_13h_{w}_23MHz_0002'
    at = lambda m: 20.0 + m / 60                                                                            # noqa: E731

    def why(*records, sign='', **words):
        """The reason of P (S/N 9.0): beside it a passing ledger row (S/N 8.20, 0.3 arcmin) and a vetoed one (9.05, 4.7 arcmin); ``records``
        [(cause, rows)]."""
        S = make_run(f'{d}/Run_SLSTB', [mc_row(P, 110.0, 20.0, snr=f'{sign}9.0', peak=0.9)], {})
        write_csv(f'{d}/jobs/13h_23MHz_V/v_deep_ledger.csv', LED_COLS, [dict(led_row(v, role=r, snr=sign + s, final=f, dec=at(m)), date=w) for v, r, s, f, m in (
            ('', '', '8.20', 1, 0.3), ('gaussfit-size', 'gate:envelope', '9.05', 0, -4.7))])
        for c in ('merge_refused', 'deep_search', 'flux_scale', 'ghost_track'):
            step_record(d, c)
        write_csv(f'{d}/lst_13h/master_catalog_elevation_floor.csv', MC_COLS + ['window_elevation_deg'], [
            dict(r, window_elevation_deg='24.9') for c, rows in records if c == 'elevation' for r in rows])
        for c, rows in records:
            if c != 'elevation':
                step_record(d, c, *rows, **words)
        return TR.removal_reasons([P], TR.catalog_rows(S), make_run(f'{d}/new', [], {}), rad, evidence(d), served_run=S)[P]
    row = lambda snr='8.20', m=0.3, **k: dict(mc_row(O, 110.0, at(m), snr=snr, peak=0.8), **k)              # noqa: E731
    assert why()[0] == 'unexplained', why()
    for c, (f, say) in STEP.items():
        for sign in ('', '-'):                                  # Stokes V of either sign, which the ghost gate does not write
            got = why((c, [row(sign + '8.20')]), sign=sign)
            assert got == (c, f'{f} {O}: {", ".join(say.values())} at 0.31 arcmin'), (c, sign, got)
        # held means this S/N, in this window, band and Stokes
        assert why((c, [row('8.21')]))[0] == why((c, [row(stokes='I')]))[0] == 'unexplained', (c, why((c, [row('8.21')])))
        assert c == 'ghost_track' or why((c, [row('-8.20')]))[0] == 'unexplained', c
        assert why((c, [row(band='32MHz')]))[0] == why((c, [dict(row(), cand_id=O.replace('T02', 'T03'), date='2024-12-28T03')]))[0] == 'unexplained', c
    # the ghost gate's S/N stands with both signs in Stokes V, with its own in Stokes I
    step_record(d, 'ghost_track', row(), row(stokes='I'))
    got = TR._Records(d, evidence(d)).catalog_step('13h', TR.GHOST_REMOVED)
    assert {cell: [x[3] for x in rows] for cell, rows in got.items()} == {('13h', w, '23MHz', 'V'): [8.2, -8.2], ('13h', w, '23MHz', 'I'): [8.2]}, got
    # a record without a rule is not hidden: by a nearer row of the elevation floor, or of a later step of the catalog
    for later in ('elevation', 'deep_search', 'flux_scale', 'ghost_track'):
        got = why(('merge_refused', [row(m=3.0)]), (later, [row()]))
        assert got[0] == 'merge_refused', (later, got)
    assert why(('deep_search', [row(m=3.0)]), ('elevation', [row()]))[0] == 'deep_search'
    # tier rule 3: the gates that propagate, each night judged by the deep omission's table; no other gate, no night that it did not judge
    for gate in CFG.catalog_omission.PROPAGATE:
        for verdict in ('OMIT', 'KEEP;OMIT', 'ABSENT', 'ABSENT;OMIT', 'ABSENT;KEEP', 'KEEP', ''):          # ABSENT: nobody judged the night
            got = why(('deep_search', [row()]), deep_search_gate=gate, deep_omission=f'deep omission verdict {verdict}')[0]
            assert got == ('deep_search' if verdict in ('OMIT', 'KEEP;OMIT') else f'deep_search/{gate}'), (gate, verdict, got)
    for gate, note in (('stale_input', 'deep omission verdict OMIT'), ('extraction', 'deep omission: no row'), ('beam', 'deep omission: no row'),
                       ('searchtier', "deep omission KEEP judged gates beam, not the pin's gate searchtier"), ('beam', 'OMIT'),
                       ('beam', 'no deep omission verdict OMIT')):
        assert why(('deep_search', [row()]), deep_search_gate=gate, deep_omission=note)[0] == f'deep_search/{gate}', (gate, note)
    got = why(('deep_search', [row()]), deep_search_gate='beam', deep_omission=None)             # a build before that column
    assert got[0] == 'deep_search/beam' and 'beam, no deep_omission at' in got[1], got
    assert not {f'deep_search/{g}' for g in (*CFG.catalog_omission.PROPAGATE, 'stale_input', 'extraction')} & set(TR.RULES) and 'merge_refused' not in TR.RULES
    # a row that does not say why has no rule, and a file without the column of its reason is not read
    for c, (f, say) in STEP.items():
        for col in (k for k in say if k != 'deep_omission'):
            for blank in ('', ' '):
                got = why((c, [row()]), **{col: blank})
                assert got[0] == f'{c.split("/")[0]}/no {col}' and got[0] not in TR.RULES and f'no {col}' in got[1], (c, col, got)
            said = refuses(why, (c, [row()]), **{col: None})
            assert said and f'{f} has no column {col}' in said, (c, col, said)
    # the nights of the ghost rule: Gregg's word of 2026-11-04 for this tier, nights of the gate
    with patch((CFG.serve, 'SUBLST_GHOST_NIGHTS', ('2024-12-29',))):
        assert why(('ghost_track', [row()]))[0] == 'ghost_track/2024-12-28'
    assert CFG.serve.SUBLST_GHOST_NIGHTS == ('2024-12-28',) == CFG.catalog_snapshot.GHOST_DATES and 'SUBLST_GHOST_NIGHTS' in CFG.serve.PROTECTED_KEYS \
        and CFG.ruled('serve.SUBLST_GHOST_NIGHTS') == ('R-GREGG-20261104-EVERYTHING-AS-RECOMMENDED',)
    # the files as the catalog step writes them (tier rules 3 and 4), and an LST without them
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    from exopipe.phase3.lib.catalog.wraps import omission_keep as OK
    hdr, nights = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'snr'], [f'2025-01-0{i}' for i in range(1, 7)]
    write_csv(f'{d}/lst_14h/master_catalog.csv', hdr, [mc_row(f'V1_14h_{n}T01_23MHz_0000', 110.0, 20.0) for n in nights])
    write_csv(f'{d}/om.csv', OM_COLS, [dict(lst='14h', band='23MHz', night=nights[i], stokes='V', gates='beam', deep_attempt=TABLE_TAG, verdict=v)
                                       for i, v in ((0, 'OMIT'), (4, 'ABSENT'), (5, 'OMIT'), (5, 'ABSENT'))])
    with tier_rules_stub({('14h', nights[1], '23MHz', 'V'): 'stale_input', **{('14h', nights[i], '23MHz', 'V'): 'beam' for i in (0, 4, 5)}},
                         flux={('14h', nights[2], '23MHz'): 'flux scale 23MHz 0.045 degenerate-flatDC, outside 0.33-3'}):
        TS.tier_rule3(f'{d}/lst_14h', d, kt=OK.KeepTable(f'{d}/om.csv'))
        TS.tier_rule4(f'{d}/lst_14h', d)
    rec = TR._Records(d, evidence(d))
    got = {cell[1]: rec.vetoed_by[x[0][2]] for f in STEP.values() for cell, x in rec.catalog_step('14h', f[0]).items()}
    assert got == {f'{nights[i]}T01': c for i, c in ((0, 'deep_search'), (1, 'deep_search/stale_input'), (2, 'flux_scale'), (4, 'deep_search/beam'),
                                                     (5, 'deep_search/beam'))}, got
    assert [rec.catalog_step('15h', name) for name, _why in TR.CATALOG_RECORDS] == [{}] * 4


def published(run, cat):
    """What the catalog's stage build writes last in ``cat`` and the pages step copies into ``run``: rejected.csv, detection_ts.csv."""
    for at in (cat, run):
        write_csv(f'{at}/rejected.csv', REJ_COLS, [])
        write_csv(f'{at}/detection_ts.csv', ['cand_id', 'ts'], [dict(cand_id='c1', ts='2024-12-28T02:03:04')])


def stage_records(cat, unit='13h_B', **times):
    """The unit records of the catalog step's stages in ``cat``, with the fingerprints of the files as they are now; ``times`` {stage: (hour of
    its start, of its end)}, else one after another (hours 1-2, 3-4, 5-6, 7-8). A stage at None has no record."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    for i, (stage, names) in enumerate(TR.LIST_STAGES):
        p, t = record.record_path(cat, 'catalog', f'{unit}.{stage}'), times.get(stage.replace('-', '_'), (2 * i + 1, 2 * i + 2))
        if t is None:
            if os.path.exists(p):
                os.remove(p)
            continue
        write(p, json.dumps(dict(unit=f'{unit}.{stage}', status='done', started=f'2026-12-20T{t[0]:02d}:00:00Z', finished=f'2026-12-20T{t[1]:02d}:00:00Z',
                                 meta=dict(output_fingerprints=TS.output_fingerprints([f'{cat}/{n}' for n in names])))))


def test_catalog_directory():
    """The catalog step's records are read in the LST's catalog directory: the published LST run, which the pages step writes, holds none
    of them. Its rejected.csv and detection_ts.csv are that directory's, byte for byte; with another one, or none, the gate refuses."""
    d, rad, w = fresh('catdir'), {'23MHz': 14.06}, '2024-12-28T02'
    P = f'V1_13h_{w}_23MHz_0001'
    row = mc_row(P, 110.0, 20.0, peak=0.9)
    S, U, run, cat = make_run(f'{d}/Run_SLSTB', [row], {}), make_run(f'{d}/new', [], {}), f'{d}/run_13h', f'{d}/lst_13h'
    ev = TR.Evidence(lambda L: f'{d}/run_{L}', evidence(d).search_job, evidence(d).grid, catalog_dir=lambda L: f'{d}/lst_{L}')
    why = lambda: TR.removal_reasons([P], TR.catalog_rows(S), U, rad, ev, served_run=S)[P]                  # noqa: E731
    for c, (f, _say) in STEP.items():
        for other in STEP:
            step_record(d, other)
        step_record(d, c, row)
        published(run, cat)
        assert not os.path.exists(f'{run}/{f}') and why()[0] == c, (c, why())
    step_record(d, 'ghost_track')
    for f in TR.ELEVATION_FILES:
        for g in TR.ELEVATION_FILES:
            write_csv(f'{cat}/{g}', MC_COLS + ['window_elevation_deg'], [dict(row, window_elevation_deg='24.9')] if g == f else [])
        published(run, cat)
        assert why()[0] == 'elevation' and f in why()[1], (f, why())
    # another build's catalog directory: either file of the same size with another byte, absent there, absent in the run
    for n in ('rejected.csv', 'detection_ts.csv'):
        for at, other in ((cat, True), (cat, False), (run, False)):
            published(run, cat)
            text = open(f'{at}/{n}').read()
            if other:
                write(f'{at}/{n}', text[:-2] + '#' + text[-1:])
                assert os.path.getsize(f'{run}/{n}') == os.path.getsize(f'{cat}/{n}')
                for a in (run, cat):
                    os.utime(f'{a}/{n}', (2e9, 2e9))
            else:
                os.remove(f'{at}/{n}')
            said = refuses(why)
            assert said and f'{cat} is not the build that the run was published from' in said and f'is not the {n} of the LST run' in said, (at, n, said)
    # production's directories; a caller's own LST directories hold both, unless it says where the records are
    c = CFG.catalog_sublst
    assert [TR.Evidence().catalog_dir(L) for L in ('13h', '19h')] == [f'{c.CAT_ROOT}/catalog_13h_{c.ARM}', f'{c.CAT_ROOT}/catalog_{c.ARM}']
    assert evidence(d).catalog_dir('13h') == cat != ev.lst_run('13h') == run


def test_lists_of_one_build():
    """The lists of removals are of the build that wrote rejected.csv: by the stages' records, and by the files' times only where a record
    is missing."""
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    d, w, ARM = fresh('onebuild'), '2024-12-28T02', CFG.catalog_sublst.ARM
    P, run, cat, FLOOR = f'V1_13h_{w}_23MHz_0001', f'{d}/run_13h', f'{d}/lst_13h', TR.ELEVATION_FILES[0]
    row = dict(mc_row(P, 110.0, 20.0, peak=0.9), window_elevation_deg='24.9')
    lists = [n for _stage, names in TR.LIST_STAGES[:-1] for n in names]
    assert sorted(lists) == sorted([*(f for f, _why in TR.CATALOG_RECORDS), *TR.ELEVATION_FILES])
    order = [TS.STAGES.index(stage) for stage, _names in TR.LIST_STAGES]
    assert order == sorted(order), TR.LIST_STAGES
    for stage, names in TR.LIST_STAGES:                                  # the stage whose code names the file, and no other of them
        code = ''.join(inspect.getsource(getattr(TS, f)) for f in ('st_' + stage.replace('-', '_'), *(('_build',) if stage == 'build' else ())))
        assert [n for n in (*lists, 'rejected.csv') if n in code] == list(names), (stage, names)

    def world(**times):
        for c in STEP:
            step_record(d, c)
        for g in TR.ELEVATION_FILES:
            write_csv(f'{cat}/{g}', MC_COLS + ['window_elevation_deg'], [row] if g == FLOOR else [])
        published(run, cat)
        stage_records(cat, f'13h_{ARM}', **times)
    ev = TR.Evidence(lambda L: f'{d}/run_{L}', catalog_dir=lambda L: f'{d}/lst_{L}')
    held = lambda: [x[2] for x in TR._Records(d, ev).floor_records('13h')[('13h', w, '23MHz', 'V')]]        # noqa: E731

    def said(text):
        why = refuses(held)
        assert why and f'the catalog directory {cat} holds more than one build' in why and text in why, (text, why)
    none, later, before = dict(merge=None, tier_rules=None, fitpos=None, build=None), (2e9, 2e9), (1e9, 1e9)
    world()
    assert held() == [f'{FLOOR} {P} 24.9 deg'], held()
    for n in lists:                                                      # the records decide, not the times: a copy may be younger
        os.utime(f'{cat}/{n}', later)
    assert held() == [f'{FLOOR} {P} 24.9 deg'], held()
    # a rebuild from a stage on, before the stage build: its lists match their record, the old rejected.csv is still there
    for stage in ('merge', 'tier-rules', 'fitpos'):
        world(**{stage.replace('-', '_'): (9, 10)})
        assert filecmp.cmp(f'{run}/rejected.csv', f'{cat}/rejected.csv', shallow=False)
        said(f'before 13h_{ARM}.{stage} finished')
    world(merge=(9, 10))                                                 # and with a record in between that has no times
    for stage in ('tier-rules', 'fitpos'):
        p = f'{cat}/_records/catalog/13h_{ARM}.{stage}.json'
        write(p, json.dumps({k: v for k, v in json.load(open(p)).items() if k not in ('started', 'finished')}))
    said(f'before 13h_{ARM}.merge finished')
    world(build=(6, 8))                                                  # began in the second in which the stage before it ended
    assert held(), held()
    # a file that is not the one its stage recorded: each list, rejected.csv; a list that is gone; a list that the record does not name
    for n in (*lists, 'rejected.csv'):
        world()
        for at in (cat, run) if n == 'rejected.csv' else (cat,):
            write(f'{at}/{n}', open(f'{at}/{n}').read() + '\n')
        said(f'{n} is not the file that its stage')
        world()                                                          # another byte, the same size and time
        for at in (cat, run) if n == 'rejected.csv' else (cat,):
            text, t = open(f'{at}/{n}').read(), os.stat(f'{at}/{n}')
            write(f'{at}/{n}', text[:-2] + '#' + text[-1:])
            os.utime(f'{at}/{n}', ns=(t.st_atime_ns, t.st_mtime_ns))
            assert os.stat(f'{at}/{n}')[6:9:2] == t[6:9:2] and open(f'{at}/{n}').read() != text, n
        said(f'{n} is not the file that its stage')
    for n in lists:
        world()
        os.remove(f'{cat}/{n}')
        said(f'{n} is not the file that its stage')
        stage_records(cat, f'13h_{ARM}')                                 # the stage recorded that it wrote none, and one is there
        write_csv(f'{cat}/{n}', MC_COLS, [])
        said(f'{n} is not the file that its stage')
    # a stage that did not end, a record that cannot be read
    for i, (stage, _names) in enumerate(TR.LIST_STAGES):
        p = f'{cat}/_records/catalog/13h_{ARM}.{stage}.json'
        world()
        write(p, open(p).read().replace('"done"', '"running"'))
        said(f'its stage {stage} is running, not done')
        write(p, '{')
        said(f'the record of its stage {stage} cannot be read')
    # no record of the list's stage, or none of the stage build: a list newer than rejected.csv refuses, an older one is read
    for missing in (none, dict(tier_rules=None), dict(build=None)):
        world(**missing)
        assert held() == [f'{FLOOR} {P} 24.9 deg'], (missing, held())
        os.utime(f'{cat}/{FLOOR}', later)
        said(f'{FLOOR} is newer than rejected.csv, and no record of the stages tier-rules and build ties the two')
        os.utime(f'{cat}/{FLOOR}', before)
        assert held() == [f'{FLOOR} {P} 24.9 deg'], (missing, held())
    # a staged build, which is no published run's: no stage build and no rejected.csv yet; its own stages are still judged
    ev = TR.Evidence(lambda L: f'{d}/lst_{L}')
    world(build=None)
    for n in ('rejected.csv', 'detection_ts.csv'):
        os.remove(f'{cat}/{n}')
    assert held() == [f'{FLOOR} {P} 24.9 deg'], held()
    stage_records(cat, f'13h_{ARM}', build=None, tier_rules=(9, 10))
    said(f'before 13h_{ARM}.tier-rules finished')
    # the LST whose directory name has no LST: its records have
    stage_records(f'{d}/lst_19h', f'19h_{ARM}', build=None, tier_rules=(9, 10))
    assert f'before 19h_{ARM}.tier-rules finished' in (TR.lists_problem(f'{d}/lst_19h', '19h', True) or '')


def test_search_floor():
    """The horizon mask's reason is judged by the floor the search ran with (its record's P3_TENMIN_MIN_ELEVATION): a
    search masked at another floor than catalog_sublst.ELEV_FLOOR_DEG REFUSES; _search_floor reads the record, or the
    configured search floor when the job has none; an unreadable record REFUSES."""
    d, N = review_world('floor', ledger=[led_row('reject_local_snr', snr=5.1)])
    S = f'{d}/Run_SLSTB'
    why = refuses(TR.removal_reasons, [LOST], TR.catalog_rows(S), N, RAD,
                  evidence(d, search_floor=lambda L, b, S_: (20.0, 'rec.json P3_TENMIN_MIN_ELEVATION')), served_run=S)
    assert why and 'masked the horizon below 20 deg (rec.json P3_TENMIN_MIN_ELEVATION), not the floor 25 deg' in why, why
    assert TR.removal_reasons([LOST], TR.catalog_rows(S), N, RAD, evidence(d), served_run=S)[LOST][0] == 'measurement/reject_local_snr'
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
                                    for k in range(len(pts))] + [mc_row(A, 100.0, 30.0)], src)          # catalog: 2 px off
    N = make_run(f'{d}/new', [mc_row(A, 100.0, 30.0)], src)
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
            ('table', f'{L13}/rejected.csv', lambda p: write_csv(
                p, ['veto', 'cell', 'subband', 'stokes', 'tier', 'ts', 'ra_deg', 'dec_deg', 'snr', 'pos_err_arcsec',
                    'cand_id', 'detail'],
                [dict(veto=VETO['table'], cell='13h_23MHz', subband='23MHz', stokes='V', ra_deg=cr[c][4],
                      dec_deg=cr[c][5], cand_id=m) for c, m in near])),
            ('search_tier', f'{d}/jobs/13h_23MHz_V/refusals/13h_23MHz{TR.SEARCHTIER}', lambda p: write_csv(
                p, None, [['13h', '23MHz', '2025-04-01T07', 'V', '0.9', '0.5', 'ratio2xmedian', 'utc']], header=False))):
        put(path)
        why = TR.removal_reasons([c0, a0], cr, N, RAD, ev, served_run=S)
        os.remove(path)
        assert why[c0][0] == 'elevation' and "horizon mask" in why[c0][1] and why[a0][0] == rule, (rule, why)
    os.remove(f'{L13}/master_catalog.csv')
    # the gate: each passes by its own rule
    ok, g = run_gate(d, (), N, ev=ev)
    assert ok[0] is True and g.record['pages']['catalog, Stokes V']['causes'] == {'elevation': [len(below), 0], 'row_line': [len(above), 0]}, (ok, g.lines)
    # REFUSALS: no served run; no frame_times.csv; no frame of the window; a frame that cannot be read, without a
    # mid-time, without a celestial WCS; a position outside its frame
    assert 'no served run' in refuses(TR.removal_reasons, [c0], cr, N, RAD, ev)
    os.rename(f'{S}/frame_times.csv', f'{d}/ft.csv')
    assert 'frame_times.csv is missing' in refuses(TR.removal_reasons, [c0], cr, N, RAD, ev, served_run=S)
    write_csv(f'{S}/frame_times.csv', FT_COLS, [])
    assert 'has no frame of V 13h 23MHz 2025-04-01T07' in refuses(TR.removal_reasons, [c0], cr, N, RAD, ev,
                                                                    served_run=S)
    why, _ = run_gate(d, (), N, ev=ev)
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
    far = make_run(f'{d}/far', [mc_row(M(9), 150.0, 20.0)], {})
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
             exclusions(), (SB, 'lst_run', lambda L: f'{d}/lst_{L}'), (CFG.paths, 'SUBLST_ROOT', d),
             (CFG.catalog_sublst, 'CAT_ROOT', f'{d}/catalogs'),
             (cc, 'APPROVED_SERVED_REMOVALS', ()), (cc, 'APPROVED_SERVED_REMOVALS_FILES', ()),
             (CFG.serve, 'SUBLST_REMOVALS_FILES', ()), (CFG.serve, 'SUBLST_REMOVALS_MATCH_ARCMIN', RAD), (TR, '_grid', grid), (TR, '_frame_header', frame_header)]
    cat = f'{d}/catalogs/catalog_13h_{CFG.catalog_sublst.ARM}'           # production's two directories of an LST, with one rejected.csv
    published(f'{d}/lst_13h', cat)
    with patch(*stubs):
        dry = SB.removals_describe(plan)
        assert 'the switch REFUSES: 2 losses without' in dry[0] and LOST in dry[0], dry
        os.rename(f'{B}/source_catalogs_V', f'{B}/V')                    # a build that cannot be compared
        write(f'{B}/source_catalogs_V/23MHz_sources_survivors.csv', 'no_source_id\n')
        dry = SB.removals_describe(plan)
        assert len(dry) == 1 and 'WOULD REFUSE THE SWITCH - ' in dry[0], dry
        shutil.rmtree(f'{B}/source_catalogs_V')
        os.rename(f'{B}/V', f'{B}/source_catalogs_V')
        run = Run('serve', ['test'], f'{d}/out', CFG, config_sections=None)
        state = flow.new_state()
        state.update(version=versions.place(U, B), carry_src=U, design_b=False, marks={})
        u = SB.switch_stage(run, plan, state)
        assert u.status == 'refused' and (u.reason or '').startswith('served_removals_approved: the version') \
            and os.path.isdir(B) and not os.path.islink(U) and os.path.isfile(f'{U}/master_catalog.csv'), (u.status,
                                                                                                          u.reason)
        write_csv(f'{cat}/master_catalog_elevation_floor.csv', MC_COLS + ['window_elevation_deg'],
                  [dict(mc_row(LOST, 110.0, 20.0), window_elevation_deg='24.9')])
        dry = SB.removals_describe(plan)                                 # the list is newer than rejected.csv: of a rebuild since
        assert len(dry) == 1 and 'WOULD REFUSE THE SWITCH - ' in dry[0] and 'holds more than one build' in dry[0], dry
        published(f'{d}/lst_13h', cat)
        os.rename(f'{cat}/rejected.csv', f'{cat}/r.csv')                 # another build's catalog directory
        dry = SB.removals_describe(plan)
        assert len(dry) == 1 and 'WOULD REFUSE THE SWITCH - ' in dry[0] and 'is not the build that the run was published from' in dry[0], dry
        os.rename(f'{cat}/r.csv', f'{cat}/rejected.csv')
        dry = SB.removals_describe(plan)
        assert 'the switch passes this check' in dry[0] and any('  elevation: 1 detections of 1 page rows' in x for x in dry), dry
        state['version'] = v = versions.place(U, B)
        u = SB.switch_stage(run, plan, state)
        assert u.status == 'done' and os.path.islink(U) and u.meta.get('version') == v.vid \
            and u.meta['served_removals']['pages']['V']['rows_that_disappear'] == 1 \
            and os.path.isfile(os.path.join(os.path.dirname(v.run), SR.LIST_FILE)) \
            and any('served removals (served_removals_approved)' in n for n in u.notes), (u.status, u.reason, u.meta)
        # a parity switch has no served-removals check (its source is the parity run)
        assert "if not plan.parity:" in open(SB.__file__).read()


# ---- 5. the deep-omission record ---------------------------------------------------------------------------------------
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


def test_why_left():
    """the reason of each served detection of a label's row that no page of the new version shows"""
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
    # the exclusion list is by night: no other night, band or hour
    out_night = 'V1_13h_2025-04-03T05_23MHz_0004'
    with open(f'{S}/master_catalog.csv', 'a', newline='') as f:
        csv.DictWriter(f, MC_COLS, lineterminator='\n').writerow(mc_row(out_night, 122.0, 20.0))
    asked = [W(3), W(4), W(7), W(9), one, shown, out_night, 'V1_gone']
    with patch(exclusions([('13h', '23MHz', '2025-04-03'), ('13h', '27MHz', '2025-04-01'), ('12h', '23MHz', '2025-04-01')])):
        got = TR.why_left(S, N, 'V', asked, evidence=evidence(d), radius=RAD)
        again = TR.why_left(S, N, 'V', [W(7)], evidence=evidence(d), radius=RAD)
    assert sorted(got) == sorted(asked) and again == {W(7): got[W(7)]}, (got, again)
    assert got[out_night] == 'exclusion - 13h 23MHz 2025-04-03T05 is excluded now', got
    assert got[one] == f'sigma-stack singleton - in the new catalog as {new1}, on no page: sigma-stack singleton (S/N 7.2, limit 8.4 = 7 x ' \
                       'the local noise ratio 1.2)', got
    assert got[shown].startswith(f'unexplained - in the new catalog as {shown}, on no page: no record of a test for singles'), got
    assert [got[W(k)].split(' - ')[0] for k in (3, 4, 7, 9)] == ['elevation', 'unexplained', 'envelope', 'measurement/reject_local_snr'], got
    assert got['V1_gone'].startswith('unexplained - not in the served master_catalog.csv'), got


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
    tests = [test_match, test_second_pass, test_pixel_route_hides_nothing, test_equal_cand_id_ambiguity, test_gate_boundaries, test_gate,
             test_each_cause, test_no_cause, test_deep_omission, test_multiples_page, test_real_labels, test_multi_pages_are_no_retired_fork,
             test_reasons, test_below_floor_list, test_ledger_tie_refuses, test_neighbor_hides_no_loss, test_catalog_records, test_catalog_directory, test_lists_of_one_build, test_search_floor, test_mask_elevation, test_switch,
             test_omission_record, test_tier_rules_keep, test_tier_rule3_keep, test_served_test_keep_wrap, test_why_left,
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
