"""THE 10-MINUTE SWAP'S SERVED-REMOVALS GATE (seal check 'served_removals_approved' of serve --tier sublst's switch, and its
dry form): the cumulative 10-minute version V the switch would serve stops serving nothing of what Run_SLSTB serves now
without an approval - as the deep switch's gate (lib/serve/served_removals.py), whose served-state check, comparison, report,
approvals and approvals files it reuses with the 10-minute layout (LAYOUT).

WHY A MATCH: a 10-minute search job numbers its detections per window, so a search done again (the nine LSTs searched again
under the envelope size rule, R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-UNDER-ENVELOPE-SIZE-RULE) gives a detection that is
still there another cand_id, and its position moves (the fit, the frame). The served and the new master_catalog.csv rows are
matched first (match): same LST, window, band and Stokes; search position (peak_ra, peak_dec) within the band's match radius
(serve.SUBLST_REMOVALS_MATCH_ARCMIN, half the 10-minute beam FWHM), any S/N; equal cand_ids at matching positions first,
then one to one, nearest first; then, a SECOND pass over the rows both sides left unmatched (the refactor chat 2026-12-22:
near the horizon one pixel is more than half a beam), a pair whose served CATALOG position (ra, dec) lies within the radius
of the new search position, or whose two search positions lie within serve.SUBLST_REMOVALS_MATCH_PIXELS pixels on the
band's master grid (the WCS of the LST's I master, serve.SUBLST_REMOVALS_GRID_FILE) - this pixel route only within
PIXEL_CAP_RADII radii of search separation and for consistent peak fluxes (flux_consistent: 3 combined errors, else 25%;
the review of PR 295, 2026-12-22: an unrelated S/N 30 row 28.5 arcmin away absorbed a lost row) - one to one, nearest first
(search separation), its own ambiguity. An equal-cand_id pair is AMBIGUOUS when another row on either side lies within
the radius (a renumbered neighbor; the same review). A matched row is KEPT, renamed or moved - counted and named in the report, never a removal
(the refactor chat 2026-12-19: "a detection still present but renamed or moved counts as KEPT"). The new version's rows,
selections and source members are translated to the served cand_ids (translate) before the comparison: a source keeps its
members across a rename. TWO candidates for one row within the radius (on either side; in the second pass, two admitted by
its tests) REFUSE: the match would be a guess.

THE REMOVAL'S REASON (removal_reasons) - read from the records of the version's own inputs, never recomputed: for each served
row the version no longer serves, in this order, the first record within the match radius of its search position in the
same LST, window, band and Stokes:
  'elevation'      a row of the LST run's master_catalog_elevation_floor(_fitted).csv (the exact-elevation floors,
                   tier_sublst.elevation_floor / elevation_floor_fitted) or of the version's own deep_omission_floor.csv (the
                   below-floor list: the detections of an LST catalog taken in as it was, deep_omission.floor_list); else
                   - a row the new search did not find - the new search's own horizon mask at the served search position:
                   search_v.zenith_elevation_deg (the mask's function) at the center of the pixel of the frame's own WCS that holds the position (the mask is
                   judged per pixel), at search_v.frame_mid_time (MJD-MID) of the frame the served frame_times.csv names,
                   below catalog_sublst.ELEV_FLOOR_DEG (the refactor chat 2026-12-22: "the value that actually hid the
                   row"; a frame that cannot be read REFUSES);
  'deep_omission'  a row of the version's deep_omission_dropped.csv (the cumulative merge's drop; its position from the LST
                   run's master_catalog.csv);
  'conformance'    a row of the LST run's rejected.csv (the conformance's vetoes; the veto named);
  then the LST, band and Stokes's search job (catalog_sublst.SEARCH_DIR/<LST>_<band>_<S>/transients/Run_<label>):
  'search_tier'    its window refused by the search-tier gate (refusals/*_searchtier_excluded.csv, that Stokes);
  'envelope'       the gate-ledger row (v_deep_ledger.csv; of the rows within the radius, the closest S/N) vetoed by the
                   envelope size rule (size_role 'gate'; veto axis-ratio or gaussfit-size);
  'row_line'       vetoed by the row-line veto;
  'measurement'    vetoed by the local S/N or the structure measurement (reject_local_snr, mstruct, mstruct_I) - the S/N or
                   the structure measured again differs;
  'search_veto'    vetoed by another search veto (named); 'unexplained' - the ledger row passes, and no later record
                   removes it;
  'not_redetected' no gate-ledger row within the radius.
Every record lookup admits a record as the match does: within the radius of the served search position or of its catalog
position, or within the pixels of the served search position on the band's master grid and PIXEL_CAP_RADII radii of it.
Gate-ledger rows that tie as the record (same S/N difference, same distance) and give different reasons REFUSE. The mask's
floor is the search's own (its record's P3_TENMIN_MIN_ELEVATION, else search_sublst.MIN_ELEVATION_DEG): a floor other than
catalog_sublst.ELEV_FLOOR_DEG REFUSES.

THE DEEP-OMISSION RULE APPROVES BY RULE (omission_by_rule; R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-HOLD-
RELEASED, R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS: its removals are approved by the rule, "the count of removed
sources shown to Gregg before serving"): a lost served row whose reason is 'deep_omission' is approved without an entry when
the version's own deep-omission record (BuildOmission: the decision table its deep_omission_summary.txt names, the copy
deep_omission.csv with that table's sha256) holds a whole-night OMIT for the dropped detection's (LST, band, night, Stokes)
cell - or, for a wideband detection the drop removed as a wideband member ('member <band> OMIT, ...'), for every member
cell it names - and the detection is a 'detection' row of the version's deep_omission_dropped.csv; a lost source (and its
queue entries) when every member it lost is such a row and none is still in the catalog. Anything else the drop removed
(an ABSENT member, a re-judged source's remaining detection, a record whose table does not match) needs an entry. The
report and the switch's record give the rule's removed rows and sources per LST, band and Stokes (describe_omission).

THE BELOW-FLOOR LIST (describe_floor): a listed detection that is served now is a lost row, cause 'elevation', and needs its
approval like any other; the listed ones not served now lose nothing and need none - the report names each with its cause.

THE NIGHTS LEFT OUT (describe_left_out): the switch's regroup leaves the nights of search_sublst.SWITCH_NIGHTS_LEFT_OUT out of
the grouping until the first audit judges them again; the report names each one and its detections as absent. One of them that
is served now is a lost row like any other and needs its approval.

THE APPROVALS: catalog_conform.APPROVED_SERVED_REMOVALS(_FILES) entries of the run label 'SLSTB' (Run_SLSTB), and those
of serve.SUBLST_REMOVALS_FILES (with serve.SUBLST_REMOVALS_REASON_CHECKED: made after the staged LST builds), keyed by
the SERVED cand_id or source key, as the deep gate's. An entry under a ruling of
catalog_conform.APPROVALS_REASON_CHECKED_TENMIN ({ruling: rule}) approves a loss only when that rule made it
(reason_failures): a row, when its reason is the rule; a source, when it lost a served member, keeps none in the
catalog and the rule is the reason of at least one member it lost (every lost member is a lost row, approved itself -
under a checked ruling, by its own rule); a queue entry, when its source is lost. (A source whose remaining detections
other sources of its catalog and band hold is not lost: served_removals.compare. One whose remaining detection no
source holds is.) A ruling that approves named detections, each for its own cause (the map's value
served_removals.PER_ENTRY), takes the cause from the entry itself (its fourth value; one of CAUSES: a rule, for
'measurement' with the veto), checked the same way. A source's own entry may name a test of the builder as its cause
(PL.SINGLE_TESTS): every detection of it is still in the catalog, and that test left each off the page. The deep tier's
entries are not judged here, nor these by the deep gate (served_removals.causes): one ruling can approve removals of
both tiers.

A MULTIPLES SOURCE LEFT WITH ONE DETECTION IS APPROVED BY RULE (one_left_by_rule; the refactor chat 2026-12-22: "a multiples
sample holds sources with two or more detections, so a source with one left does not belong in it, and no detection goes
beyond those Gregg approved"): a lost source of V_multi / I_multi, and its queue entry, when every detection it lost is
approved for its own cause, exactly one is left, the version's MAIN page shows that one (its survivors file and its queue),
and a page row with one of Gregg's real-type labels (REAL_VERDICTS) still holds such a label. A remaining detection that a
test for singles took off the main page is a new loss: refused, with the test and its values from the builder's records
(SinglesTests). Two or more detections left are a grouping loss, refused under that name. The report and the switch's
record name every such source and count them per Stokes and per LST (describe_one_left).

THE PAGE LOSSES ARE APPROVED BY RULE (tenmin_page_losses; Gregg 2026-12-25, answer 5): a lost source that nothing above
approves, when the builder's record or the removal's reason names a test or limit of the rule for every detection it lost, no
page row with a real-type label disappears, and the versions compared are those of the pinned record of the counts. It covers
the new losses to a test for singles named above, and no grouping loss. The report gives the counts per Stokes and cause against
the record's and names each labeled row that loses a detection.

REFUSES (served_removals.Refusal, before the seal; U unchanged): an incomplete served version (served_state); a band with no
match radius; an ambiguous match; a row, source or queue entry no longer served without an approval; an approval that names
nothing served (stale); an approval under a reason-checked ruling whose loss another rule (or none) made; an entry of a
PER_ENTRY ruling without a cause of CAUSES, or a cause under another ruling (causes); an entry whose ruling
APPROVALS_REASON_CHECKED_TENMIN does not name (a mistyped ruling ID); an approvals file changed without its pin; a reason
record unreadable or lacking its columns.
"""
import collections
import csv
import glob
import hashlib
import math
import os
import re

from exopipe.phase3.core import astrometry as AST
from exopipe.phase3.core.record import Refusal
from exopipe.phase3.lib.catalog.grouping_stage import REAL_VERDICTS
from exopipe.phase3.lib.catalog.wraps import omission_keep as OK
from exopipe.phase3.lib.serve import served_removals as SR
from exopipe.phase3.lib.serve import tenmin_page_losses as PL

LABEL = SR.TENMIN   # 'SLSTB', serve.RUN_NAME['sublst'] = Run_SLSTB: the run label of the 10-minute approvals
LAYOUT = SR.Layout(
    row_files=('master_catalog.csv', 'selected_all.csv'),
    # serve.PAGES of the sublst tier: the V / I pages (source_catalogs_{V,I}) and the multi-integration pages
    # (source_catalogs_{V,I}_multi); a catalog's page indexes <band>_pages_index_<V|I>.csv
    source_dirs=(('V', 'source_catalogs_V', 'V'), ('I', 'source_catalogs_I', 'I'),
                 ('V_multi', 'source_catalogs_V_multi', 'V'), ('I_multi', 'source_catalogs_I_multi', 'I')),
    queues=(('queue_p3s3_V.txt', 'V'), ('queue_p3s3_I.txt', 'I'), ('queue_p3s3_V_multi.txt', 'V_multi'),
            ('queue_p3s3_I_multi.txt', 'I_multi')),
    required_dirs=('source_catalogs_V', 'source_catalogs_I'))
KEY_COLS = ('cand_id', 'lst', 'date', 'band', 'stokes', 'peak_ra', 'peak_dec')
NEW = 'new:'        # a new row no served row matches keeps its own cand_id under this prefix (never a served cand_id)
ELEVATION_FILES = ('master_catalog_elevation_floor.csv', 'master_catalog_elevation_floor_fitted.csv')
LEFT_OUT = 'nights_left_out.csv'                 # the detections of the nights the switch left out (serve/sublst_build.LEFT_OUT)
BELOW_FLOOR = 'deep_omission_floor.csv'          # the version's below-floor list (serve/sublst_build.FLOOR_COPY)
DROPPED = 'deep_omission_dropped.csv'
REJECTED = 'rejected.csv'
LEDGER = 'v_deep_ledger.csv'
SEARCHTIER = '_searchtier_excluded.csv'
SEARCHTIER_COLS = ('lst', 'band', 'date', 'stokes', 'value', 'threshold', 'rule', 'utc')   # no header (refusals/COLUMNS.csv)
ENVELOPE_VETOES = ('axis-ratio', 'gaussfit-size')
MEASUREMENT_VETOES = ('reject_local_snr', 'mstruct', 'mstruct_I')
RULES = ('elevation', 'deep_omission', 'conformance', 'search_tier', 'envelope', 'row_line', 'measurement', 'search_veto',
         'unexplained', 'not_redetected')
# the causes an approval can be checked against: the rules, 'measurement' by its veto, 'unexplained' not (no record says why)
CAUSES = tuple(r for r in RULES if r not in ('measurement', 'unexplained')) + tuple(f'measurement/{v}' for v in
                                                                                    MEASUREMENT_VETOES)
# and those of a source's entry alone: the builder's test that left its detections off the pages, all still in the catalog
CAUSES += PL.SINGLE_TESTS
# the pixel route (the second pass, the record lookups) admits only within PIXEL_CAP_RADII match radii of search separation,
# and the match's pixel route only a pair whose peak fluxes agree (flux_consistent) - the review of PR 295, 2026-12-22: an
# unrelated S/N 30 row 28.5 arcmin away must not absorb a lost row
PIXEL_CAP_RADII = 2.0
FLUX_SIGMA = 3.0                # combined errors (peak / S/N of each, in quadrature)
FLUX_FRACTION = 0.25            # of the larger peak, when an S/N is not finite and positive


def radii(radius=None):
    """{band: match radius, arcmin}: ``radius`` or serve.SUBLST_REMOVALS_MATCH_ARCMIN; Refusal when none."""
    if radius is None:
        from exopipe.phase3.config import CFG
        radius = getattr(CFG.serve, 'SUBLST_REMOVALS_MATCH_ARCMIN', None)
    if not radius:
        raise Refusal('served_removals_approved: serve.SUBLST_REMOVALS_MATCH_ARCMIN names no match radius - the 10-minute '
                      'rows cannot be matched')
    return {str(b): float(r) for b, r in dict(radius).items()}


def sep_arcmin(ra1, dec1, ra2, dec2):
    """Angular separation (arcmin) of two positions in degrees: core.astrometry.sep_arcmin (every position comparison goes
    through the astrometry module)."""
    return AST.sep_arcmin(ra1, dec1, ra2, dec2)


def _float(x, what):
    try:
        v = float(x)
    except (TypeError, ValueError):
        v = float('nan')
    if not math.isfinite(v):
        raise Refusal(f'served_removals_approved: {what} has no finite position ({x!r}) - it cannot be matched')
    return v


def _finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float('nan')
    return v if math.isfinite(v) else float('nan')


def catalog_rows(run):
    """{cand_id: row} of ``run``'s master_catalog.csv, each row (lst, date, band, stokes, peak_ra, peak_dec, snr, ra, dec,
    peak_jy): its search position (peak_ra, peak_dec), its catalog position (ra, dec; NaN when absent - it then admits no
    match) and its peak flux (Jy; NaN when absent - the pixel route then admits no pair); Refusal when a column of KEY_COLS
    is absent or a search position is not finite."""
    p = os.path.join(run, 'master_catalog.csv')
    out = {}
    for r in SR._rows(p, KEY_COLS):
        out[r['cand_id']] = (r['lst'], r['date'], r['band'], r['stokes'], _float(r['peak_ra'], f'{p} {r["cand_id"]}'),
                             _float(r['peak_dec'], f'{p} {r["cand_id"]}'), r.get('snr', ''), _finite(r.get('ra')),
                             _finite(r.get('dec')), _finite(r.get('peak_jy')))
    return out


def _peak(row):
    """The peak flux (Jy) of a catalog_rows row; NaN when it has none."""
    return row[9] if len(row) > 9 else float('nan')


def flux_consistent(a, b):
    """(ok, text): the peak fluxes of the catalog_rows rows ``a`` and ``b`` agree - within FLUX_SIGMA of their combined
    error (each peak / its S/N, in quadrature) when both S/N are finite and positive, else within FLUX_FRACTION of the
    larger; a row without a finite peak flux agrees with nothing (fail closed)."""
    fa, fb = _peak(a), _peak(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return False, f'no peak flux to compare ({fa:g}, {fb:g} Jy)'
    sa, sb, d = _finite(a[6]), _finite(b[6]), abs(fa - fb)
    if math.isfinite(sa) and math.isfinite(sb) and sa > 0 and sb > 0:
        sig = math.hypot(fa / sa, fb / sb)
        n = d / sig if sig > 0 else (0.0 if d == 0 else float('inf'))
        return n <= FLUX_SIGMA, f'peak {fa:.4g} vs {fb:.4g} Jy, {n:.2f} sigma apart (limit {FLUX_SIGMA:g})'
    big = max(abs(fa), abs(fb))
    f = d / big if big > 0 else 0.0
    return f <= FLUX_FRACTION, (f'peak {fa:.4g} vs {fb:.4g} Jy, {100 * f:.1f}% apart (no S/N; limit '
                                f'{100 * FLUX_FRACTION:g}%)')


def match_pixels(pixels=None):
    """The second pass's pixel tolerance: ``pixels`` or serve.SUBLST_REMOVALS_MATCH_PIXELS (0 = none)."""
    if pixels is None:
        from exopipe.phase3.config import CFG
        pixels = getattr(CFG.serve, 'SUBLST_REMOVALS_MATCH_PIXELS', 0)
    return float(pixels or 0)


def _sep_or_inf(ra1, dec1, ra2, dec2):
    if not all(math.isfinite(v) for v in (ra1, dec1, ra2, dec2)):
        return float('inf')
    return sep_arcmin(ra1, dec1, ra2, dec2)


def _one_to_one(pairs, used_s, used_n, out, how=None):
    """Pair ``pairs`` [(arcmin, served, new)] one to one, nearest first (into out['map'], 'renamed', 'moved'); a pair with
    another candidate on either side is AMBIGUOUS. ``how``: {(served, new): the test} of a second pass (out['widened'])."""
    per_s, per_n = collections.Counter(s for _, s, _ in pairs), collections.Counter(n for _, _, n in pairs)
    near = collections.defaultdict(list)
    for _, s, n in pairs:
        near[s].append(n)
    for d, s, n in pairs:
        if s in used_s or n in used_n:
            continue
        used_s.add(s)
        used_n.add(n)
        if per_s[s] > 1 or per_n[n] > 1:
            out['ambiguous'].append((s, sorted(set(near[s]) | {n})))
        out['map'][n] = s
        out['renamed'].append((s, n, round(d, 3)))
        if d > 0.1:
            out['moved'].append((s, n, round(d, 3)))
        if how is not None:
            out['widened'].append((s, n, how[(s, n)]))


def _group(rows):
    g = collections.defaultdict(list)
    for c, r in rows.items():
        g[r[:4]].append(c)
    return g


def match(served, new, radius, grid=None, pixels=0.0):
    """Served rows to new rows ({cand_id: row}, catalog_rows): {'map': {new cand_id: served cand_id}, 'ambiguous':
    [(served cand_id, [new cand_ids admitted])], 'renamed': [(served, new, arcmin)], 'moved': [(served, new, arcmin)]
    (> 0.1 arcmin), 'widened': [(served, new, the test)], 'refused_pixels': [(served, new, why)]}. Same LST, window,
    band, Stokes; search positions within radius[band]: equal cand_ids first - AMBIGUOUS when another row on either side
    lies within the radius of the pair's served or new row (the review of PR 295, 2026-12-22: a renumbered neighbor must
    not be taken for the row) - then one to one, nearest first; then, over the rows both sides left unmatched, the served
    catalog position within the radius of the new search position, or (the pixel route) the two search positions within
    ``pixels`` pixels of ``grid``(lst, band) (a function (ras, decs) -> [(x, y)]) AND within PIXEL_CAP_RADII radii of
    each other AND their peak fluxes consistent (flux_consistent) - a pixel-route pair failing the cap or the flux is
    not admitted (listed in 'refused_pixels') - one to one, nearest first (search separation). A pair with another
    candidate of its pass on either side is AMBIGUOUS (listed; the gate refuses). Refusal for a band without a radius."""
    out = {'map': {}, 'ambiguous': [], 'renamed': [], 'moved': [], 'widened': [], 'refused_pixels': []}
    ng = _group(new)
    for key, scs in sorted(_group(served).items()):
        band = key[2]
        if band not in radius:
            raise Refusal(f'served_removals_approved: band {band} has no match radius (serve.SUBLST_REMOVALS_MATCH_ARCMIN '
                          f'names {", ".join(sorted(radius))})')
        h = radius[band]
        ncs = ng.get(key, [])
        used_s, used_n = set(), set()
        for c in scs:                                   # the same detection under the same cand_id
            if c in new and new[c][:4] == key:
                d = sep_arcmin(served[c][4], served[c][5], new[c][4], new[c][5])
                if d <= h:
                    used_s.add(c)
                    used_n.add(c)
                    out['map'][c] = c
                    if d > 0.1:
                        out['moved'].append((c, c, round(d, 3)))
                    # its ambiguity, as the nearest-first pass counts it: another new row within the radius of the served
                    # row, or another served row within the radius of the new row
                    other_n = [n for n in ncs if n != c and sep_arcmin(served[c][4], served[c][5], new[n][4],
                                                                       new[n][5]) <= h]
                    other_s = [x for x in scs if x != c and sep_arcmin(served[x][4], served[x][5], new[c][4],
                                                                       new[c][5]) <= h]
                    if other_n or other_s:
                        out['ambiguous'].append((c, sorted(set(other_n) | {c})))
        rs = [c for c in scs if c not in used_s]
        rn = [c for c in ncs if c not in used_n]
        pairs = sorted((sep_arcmin(served[s][4], served[s][5], new[n][4], new[n][5]), s, n) for s in rs for n in rn)
        _one_to_one([p for p in pairs if p[0] <= h], used_s, used_n, out)
        rs = [c for c in rs if c not in used_s]         # the second pass: the rows both sides left unmatched
        rn = [c for c in rn if c not in used_n]
        if not (rs and rn):
            continue
        to_pix = grid(key[0], band) if (grid is not None and pixels > 0) else None
        if to_pix is not None:
            ps = dict(zip(rs, to_pix([served[s][4] for s in rs], [served[s][5] for s in rs])))
            pn = dict(zip(rn, to_pix([new[n][4] for n in rn], [new[n][5] for n in rn])))
        second, how = [], {}
        for s in rs:
            for n in rn:
                ds = sep_arcmin(served[s][4], served[s][5], new[n][4], new[n][5])
                dc = _sep_or_inf(served[s][7], served[s][8], new[n][4], new[n][5])
                if dc <= h:
                    second.append((ds, s, n))
                    how[(s, n)] = f'catalog position {dc:.2f} arcmin'
                    continue
                dp = math.hypot(ps[s][0] - pn[n][0], ps[s][1] - pn[n][1]) if to_pix is not None else float('inf')
                if not dp <= pixels:
                    continue
                ok, flux = flux_consistent(served[s], new[n])
                bad = ([f'search positions {ds:.2f} arcmin apart, beyond {PIXEL_CAP_RADII:g} radii '
                        f'({PIXEL_CAP_RADII * h:.2f} arcmin)'] if ds > PIXEL_CAP_RADII * h else []) + \
                    ([f'peak flux inconsistent: {flux}'] if not ok else [])
                if bad:
                    out['refused_pixels'].append((s, n, f'{dp:.2f} pixels; ' + '; '.join(bad)))
                    continue
                second.append((ds, s, n))
                how[(s, n)] = f'{dp:.2f} pixels, {ds:.2f} arcmin, {flux}'
        _one_to_one(sorted(second), used_s, used_n, out, how)
    return out


def translate(state, mapping):
    """read_state ``state`` of the new version with its cand_ids translated to the served ones (``mapping``: {new: served});
    an unmatched new cand_id becomes NEW + its cand_id."""
    def t(c):
        return mapping.get(c, NEW + c)
    return dict(state, rows={n: {t(c) for c in s} for n, s in state['rows'].items()},
                sources={k: dict(v, members=frozenset(t(c) for c in v['members'])) for k, v in state['sources'].items()})


# ---- the removal's reason ---------------------------------------------------------------------------------------------
class Evidence:
    """Where the reason records are: lst_run(lst) - the LST run the merge read (serve.SUBLST_LST_RUN under the sublst runs
    root); search_job(lst, band, S) - the search job (catalog_sublst.SEARCH_DIR/<lst>_<band>_<S>/transients/Run_<label>);
    grid(lst, band) - the band's master grid, a function (ras, decs) -> [(x, y)] (serve.SUBLST_REMOVALS_GRID_FILE under
    catalog_sublst.COADD_DIR); frame_header(image) - the header of a window frame the served frame_times.csv names;
    search_floor(lst, band, S) - (deg, where) the elevation floor of the search job's horizon mask. Tests give their own."""
    def __init__(self, lst_run=None, search_job=None, grid=None, frame_header=None, search_floor=None):
        self.lst_run = lst_run or _lst_run
        self.search_job = search_job or _search_job
        self.grid = grid or _grid
        self.frame_header = frame_header or _frame_header
        self.search_floor = search_floor or _search_floor


def _lst_run(lst):
    from exopipe.phase3.lib.serve import sublst_build as SB
    return SB.lst_run(lst)


def _search_job(lst, band, S):
    from exopipe.phase3.config import CFG
    c = CFG.catalog_sublst
    root = c.SEARCH_DIR.format(root=CFG.paths.SUBLST_ROOT, arm=c.ARM)
    return os.path.join(root, f'{lst}_{band}_{S}', 'transients', 'Run_' + c.LABEL.format(hh=lst.rstrip('h'), arm=c.ARM))


def _search_floor(lst, band, S):
    """(deg, where): the elevation floor of the horizon mask the search job of (lst, band, S) ran with - its record's
    P3_TENMIN_MIN_ELEVATION (<paths.SUBLST_ROOT>/_records/search/sublst-<arm>_<lst>_<band>_<S>.json, meta.engine.env); a
    job without that record (production's searches before v2): search_sublst.MIN_ELEVATION_DEG, the value v2 exports as
    P3_TENMIN_MIN_ELEVATION. Refusal when the record cannot be read or names no floor."""
    import json
    from exopipe.phase3.config import CFG
    c = CFG.catalog_sublst
    p = os.path.join(CFG.paths.SUBLST_ROOT, '_records', 'search', f'sublst-{c.ARM}_{lst}_{band}_{S}.json')
    if not os.path.isfile(p):
        return float(CFG.search_sublst.MIN_ELEVATION_DEG), 'search_sublst.MIN_ELEVATION_DEG (no search record)'
    try:
        with open(p) as f:
            v = ((json.load(f).get('meta') or {}).get('engine') or {}).get('env', {}).get('P3_TENMIN_MIN_ELEVATION')
        return float(v), f'{p} P3_TENMIN_MIN_ELEVATION'
    except (OSError, ValueError, TypeError, AttributeError) as e:
        raise Refusal(f'served_removals_approved: the search record {p} gives no elevation floor ({type(e).__name__}: {e}) '
                      f'- the new search\'s horizon mask cannot be judged at its rows')


_GRIDS = {}


def wcs_grid(path):
    """(ras, decs) -> [(x, y)] (0-based pixels) by the celestial WCS of the FITS header of ``path`` (read once per process,
    never memory-mapped); Refusal when the file is missing."""
    if path not in _GRIDS:
        if not os.path.isfile(path):
            raise Refusal(f'served_removals_approved: the master grid {path} is missing - a served row cannot be matched '
                          f'by pixels on it')
        from astropy.io import fits
        from astropy.wcs import WCS
        import numpy as np
        w = WCS(fits.getheader(path, memmap=False)).celestial

        def to_pix(ras, decs, w=w):
            x, y = w.all_world2pix(np.asarray(ras, float), np.asarray(decs, float), 0)
            return list(zip(np.atleast_1d(x).tolist(), np.atleast_1d(y).tolist()))
        _GRIDS[path] = to_pix
    return _GRIDS[path]


def _grid(lst, band):
    """The band's master grid of LST ``lst`` (wcs_grid of serve.SUBLST_REMOVALS_GRID_FILE under catalog_sublst.COADD_DIR)."""
    from exopipe.phase3.config import CFG
    return wcs_grid(os.path.join(CFG.catalog_sublst.COADD_DIR.format(root=CFG.paths.SUBLST_ROOT, lst=lst),
                                 CFG.serve.SUBLST_REMOVALS_GRID_FILE.format(lst=lst, band=band)))


def _frame_header(image):
    """The header of the window frame ``image`` (never memory-mapped); Refusal when it cannot be read."""
    from astropy.io import fits
    try:
        return fits.getheader(image, memmap=False)
    except (OSError, ValueError) as e:
        raise Refusal(f'served_removals_approved: the window frame {image} the served frame_times.csv names cannot be '
                      f'read ({type(e).__name__}: {e}) - the new search\'s horizon mask cannot be judged at its rows')


def _near(row, ra, dec, h, pix=None, pixels=0.0):
    """The record position (ra, dec) is near the served ``row``: (arcmin, test) when within ``h`` of its search or its
    catalog position, or within ``pixels`` pixels of its search position (``pix``: the grid function) and within
    PIXEL_CAP_RADII radii of it; else None."""
    d = sep_arcmin(row[4], row[5], ra, dec)
    if d <= h:
        return d, 'search position'
    dc = _sep_or_inf(row[7], row[8], ra, dec) if len(row) > 8 else float('inf')
    if dc <= h:
        return d, 'catalog position'
    if pix is not None and pixels > 0 and d <= PIXEL_CAP_RADII * h:
        (a, b), (x, y) = pix([row[4], ra], [row[5], dec])
        if math.hypot(a - x, b - y) <= pixels:
            return d, 'pixels'
    return None


def _nearest(row, cands, h, pix=None, pixels=0.0):
    """The (arcmin, record) of ``cands`` [(ra, dec, record)] nearest ``row`` (search separation) of those _near it; None
    when none."""
    best = None
    for ra, dec, rec in cands:
        t = _near(row, ra, dec, h, pix, pixels)
        if t is not None and (best is None or t[0] < best[0]):
            best = (t[0], rec)
    return best


def _pos(r, path):
    if r.get('peak_ra') not in (None, '') and r.get('peak_dec') not in (None, ''):
        return _float(r['peak_ra'], path), _float(r['peak_dec'], path)
    return _float(r.get('ra'), path), _float(r.get('dec'), path)


def _window(cand_id):
    """The window <night>T<k> of a cand_id '<S>1_<LST>_<night>T<k>_<band>_<nnnn>'."""
    parts = cand_id.split('_')
    return parts[2] if len(parts) >= 5 else ''


def _below(r):
    """The words of a below-floor list row: its exact elevations at its position and at its peak."""
    return (f'{BELOW_FLOOR} {r["cand_id"]} {_float(r["elevation_deg"], BELOW_FLOOR):.4f} deg (at its peak '
            f'{_float(r["elevation_peak_deg"], BELOW_FLOOR):.4f} deg)')


class _Records:
    """The reason records, each file read once (only for the LSTs and jobs a lost row needs)."""
    def __init__(self, run, ev, served_run=None):
        self.run, self.ev, self._c, self.served_run = run, ev, {}, served_run
        self.dropped_cand = {}          # {record label of dropped(): the dropped cand_id}

    def search_floor(self, lst, band, S):
        return self._memo(('floor', lst, band, S), lambda: self.ev.search_floor(lst, band, S))

    def frame_times(self):
        """{(stokes, lst, band, date): image} of the served run's frame_times.csv."""
        def f():
            if self.served_run is None:
                raise Refusal('served_removals_approved: no served run to read frame_times.csv of - the new search\'s '
                              'horizon mask cannot be judged')
            p = os.path.join(self.served_run, 'frame_times.csv')
            if not os.path.isfile(p):
                raise Refusal(f'served_removals_approved: {p} is missing - the new search\'s horizon mask cannot be judged')
            return {(r['stokes'], r['lst'], r['band'], r['date']): r['image']
                    for r in SR._rows(p, ('stokes', 'lst', 'band', 'date', 'image'))}
        return self._memo('frame_times', f)

    def frame(self, image):
        """(mid-time, celestial WCS, (width, height)) of the window frame ``image``: search_v.frame_mid_time of its header
        (MJD-MID, else the DATE-OBS..DATE-END midpoint) and its own WCS; Refusal when it carries no mid-time, no celestial
        WCS or no NAXIS1/NAXIS2."""
        def f():
            from exopipe.phase3.lib.search import search_v as SV
            from astropy.wcs import WCS
            hdr = self.ev.frame_header(image)
            try:
                t = SV.frame_mid_time(hdr)
            except RuntimeError as e:          # the header carries no mid-time (frame_mid_time refuses)
                raise Refusal(f'served_removals_approved: {image}: {e}')
            wcs = WCS(hdr).celestial
            if wcs.naxis != 2 or not (hdr.get('NAXIS1') and hdr.get('NAXIS2')):
                raise Refusal(f'served_removals_approved: {image} carries no celestial WCS or no NAXIS1/NAXIS2 - the new '
                              f'search\'s horizon mask cannot be judged at its rows')
            return t, wcs, (int(hdr['NAXIS1']), int(hdr['NAXIS2']))
        return self._memo(('frame', image), f)

    def mask_elevation(self, row):
        """(deg, frame, (x, y)) - the new search's horizon mask at the served row: the pixel of the frame's own WCS that holds
        its search position (the mask is judged per pixel, at make_masks' pixel centers), search_v.zenith_elevation_deg
        (make_masks' function) at that pixel's center at the frame's mid-time (``frame``) - the value that hid the row; the
        frame the served frame_times.csv names. Refusal when the frame has no row there, cannot be read, or the pixel lies
        outside it."""
        L, w, band, S = row[:4]
        image = self.frame_times().get((S, L, band, w))
        if not image:
            raise Refusal(f'served_removals_approved: the served frame_times.csv has no frame of {S} {L} {band} {w} - '
                          f'the new search\'s horizon mask cannot be judged at its rows')
        import numpy as np
        from astropy.coordinates import SkyCoord
        from exopipe.phase3.lib.search import search_v as SV
        t, wcs, (nx, ny) = self.frame(image)
        x, y = wcs.all_world2pix(np.array([row[4]], float), np.array([row[5]], float), 0)
        if not (np.isfinite(x[0]) and np.isfinite(y[0])):
            raise Refusal(f'served_removals_approved: the search position ({row[4]}, {row[5]}) has no pixel on {image}')
        xi, yi = int(math.floor(x[0] + 0.5)), int(math.floor(y[0] + 0.5))
        if not (0 <= xi < nx and 0 <= yi < ny):
            raise Refusal(f'served_removals_approved: the search position ({row[4]}, {row[5]}) lies at pixel ({xi}, {yi}), '
                          f'outside {image} ({nx} x {ny}) - the new search\'s horizon mask cannot be judged there')
        ra, dec = wcs.all_pix2world(np.array([[xi]]), np.array([[yi]]), 0)      # as make_masks: integer pixel indices
        el = SV.zenith_elevation_deg(SkyCoord(ra, dec, unit='deg'), t)
        return float(np.asarray(el).ravel()[0]), image, (xi, yi)

    def _memo(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def below_floor(self):
        """The rows of the version's below-floor list; [] without one."""
        p = os.path.join(self.run, BELOW_FLOOR)
        return self._memo('below_floor', lambda: list(SR._rows(p, KEY_COLS + ('elevation_deg', 'elevation_peak_deg')))
                          if os.path.isfile(p) else [])

    def floor_records(self, lst):
        def f():
            out = collections.defaultdict(list)
            for name in ELEVATION_FILES:
                p = os.path.join(self.ev.lst_run(lst), name)
                if os.path.isfile(p):
                    for r in SR._rows(p, ('cand_id', 'lst', 'date', 'band', 'stokes')):
                        ra, dec = _pos(r, f'{p} {r["cand_id"]}')
                        out[(r['lst'], r['date'], r['band'], r['stokes'])].append(
                            (ra, dec, f'{name} {r["cand_id"]} {r.get("window_elevation_deg", "")} deg'.strip()))
            for r in self.below_floor():
                if r['lst'] == lst:
                    ra, dec = _pos(r, f'{BELOW_FLOOR} {r["cand_id"]}')
                    out[(r['lst'], r['date'], r['band'], r['stokes'])].append((ra, dec, _below(r)))
            return out
        return self._memo(('elev', lst), f)

    def lst_catalog(self, lst):
        def f():
            p = os.path.join(self.ev.lst_run(lst), 'master_catalog.csv')
            return catalog_rows(os.path.dirname(p)) if os.path.isfile(p) else {}
        return self._memo(('mc', lst), f)

    def dropped(self):
        def f():
            p = os.path.join(self.run, DROPPED)
            out = collections.defaultdict(list)
            if not os.path.isfile(p):
                return out
            for r in SR._rows(p, ('lst', 'stokes', 'band', 'cand_id', 'why')):
                c = r['cand_id']
                if not c:
                    continue
                x = self.lst_catalog(r['lst']).get(c)
                if x is None:
                    raise Refusal(f'served_removals_approved: {p} drops {c}, which the LST run '
                                  f'{self.ev.lst_run(r["lst"])} does not hold - its position is unknown')
                label = f'{DROPPED} {c} ({r["why"]})'
                self.dropped_cand[label] = c
                out[x[:4]].append((x[4], x[5], label))
            return out
        return self._memo('dropped', f)

    def rejected(self, lst):
        def f():
            p = os.path.join(self.ev.lst_run(lst), REJECTED)
            out = collections.defaultdict(list)
            if os.path.isfile(p):
                for r in SR._rows(p, ('veto', 'cell', 'subband', 'stokes', 'ra_deg', 'dec_deg', 'cand_id')):
                    L = r['cell'].split('_')[0]
                    out[(L, _window(r['cand_id']), r['subband'], r['stokes'])].append(
                        (_float(r['ra_deg'], p), _float(r['dec_deg'], p), f'{REJECTED} {r["cand_id"]}: {r["veto"][:120]}'))
            return out
        return self._memo(('rej', lst), f)

    def job(self, lst, band, S):
        def f():
            d = self.ev.search_job(lst, band, S)
            led = os.path.join(d, LEDGER)
            if not os.path.isfile(led):
                return None
            rows = collections.defaultdict(list)
            for r in SR._rows(led, ('date', 'ra', 'dec', 'snr', 'final', 'veto_reason')):
                rows[r['date']].append(r)
            excl = {}
            for q in sorted(glob.glob(os.path.join(d, 'refusals', '*' + SEARCHTIER))):
                with open(q, newline='') as fh:
                    for x in csv.reader(fh):
                        if len(x) >= len(SEARCHTIER_COLS) - 1 and x[0] != 'lst':
                            excl[(x[2], x[3])] = f'{os.path.basename(q)}: {x[6]} {x[4]} > {x[5]}'
            return led, rows, excl
        return self._memo(('job', lst, band, S), f)


def _ledger_reason(row, led, rows, h, pix=None, pixels=0.0):
    near = []
    for g in rows.get(row[1], ()):
        t = _near(row, _float(g['ra'], led), _float(g['dec'], led), h, pix, pixels)
        if t is not None:
            d = t[0]
            try:
                ds = abs(float(g['snr']) - float(row[6]))
            except (TypeError, ValueError):
                ds = float('inf')
            near.append((ds, d, g))
    if not near:
        return 'not_redetected', f'no {LEDGER} row of window {row[1]} within {h:g} arcmin'
    best = min((t[0], t[1]) for t in near)
    tied = [t for t in near if (t[0], t[1]) == best]
    got = [_ledger_class(t[1], t[2]) for t in tied]
    if len({r for r, _ in got}) > 1:       # the review of PR 295, 2026-12-22: a tie never picks the reason
        raise Refusal(f'served_removals_approved: {len(tied)} {LEDGER} rows of window {row[1]} ({led}) tie as the record of '
                      f'the served row at ({row[4]}, {row[5]}) (S/N difference {best[0]:g}, {best[1]:.2f} arcmin) and give '
                      f'different reasons: ' + '; '.join(f'{r} ({w})' for r, w in got) + ' - its reason cannot be read')
    return got[0]


def _ledger_class(d, g):
    """(rule, detail) of the gate-ledger row ``g`` at ``d`` arcmin from the served row."""
    v, role = g.get('veto_reason') or '', (g.get('size_role') or '').split(':')[0]
    what = f'{LEDGER} row at {d:.2f} arcmin, S/N {g["snr"]}'
    if g['final'] == '1':
        return 'unexplained', f'{what} passes the search; no later record removes it'
    if role == 'gate' and v in ENVELOPE_VETOES:
        return 'envelope', f'{what}: {v} (size verdict {g.get("size_verdict", "")})'
    if v == 'row-line':
        return 'row_line', f'{what}: row-line'
    if v in MEASUREMENT_VETOES:
        return 'measurement', f'{what}: {v}'
    return 'search_veto', f'{what}: {v or "(no veto named)"}'


def removal_reasons(lost, served, run, radius, evidence=None, dropped=None, served_run=None, pixels=0.0, floor=None):
    """{served cand_id: (rule of RULES, detail)} of the rows ``lost`` (served cand_ids; ``served``: catalog_rows of the served
    run ``served_run``) - the records of the version ``run`` and of its inputs (Evidence), in the module's order; a record
    is near a row as _near (``pixels`` on the band's grid). ``dropped`` (a dict, when given) receives {served cand_id: the
    cand_id of its deep_omission_dropped.csv row} of the 'deep_omission' reasons. ``floor``: the mask's elevation floor
    (deg; catalog_sublst.ELEV_FLOOR_DEG)."""
    if floor is None:
        from exopipe.phase3.config import CFG
        floor = float(CFG.catalog_sublst.ELEV_FLOOR_DEG)
    rec, out = _Records(run, evidence or Evidence(), served_run), {}
    for c in sorted(lost):
        row = served.get(c)
        if row is None:                 # a selected_all.csv row the served master_catalog.csv lacks: no position
            out[c] = ('unexplained', 'not in the served master_catalog.csv: no position to look a record up by')
            continue
        L, w, band, S = row[:4]
        h = radius[band]
        pix = rec.ev.grid(L, band) if pixels > 0 else None
        hit = _nearest(row, rec.floor_records(L).get(row[:4], ()), h, pix, pixels)
        if hit:
            out[c] = ('elevation', f'{hit[1]} at {hit[0]:.2f} arcmin')
            continue
        el, image, (xi, yi) = rec.mask_elevation(row)
        sf, where = rec.search_floor(L, band, S)
        if sf != floor:                 # the review of PR 295, 2026-12-22: the mask's own floor, never assumed
            raise Refusal(f'served_removals_approved: the search of {L} {band} {S} masked the horizon below {sf:g} deg '
                          f'({where}), not the floor {floor:g} deg (catalog_sublst.ELEV_FLOOR_DEG) the reason is judged by')
        if el < floor:
            out[c] = ('elevation', f'hidden by the new search\'s horizon mask: elevation {el:.4f} deg < {floor:g} at the '
                                   f'search position\'s pixel ({xi}, {yi}), the frame\'s mid-time ({image})')
            continue
        hit = _nearest(row, rec.dropped().get(row[:4], ()), h, pix, pixels)
        if hit:
            out[c] = ('deep_omission', f'{hit[1]} at {hit[0]:.2f} arcmin')
            if dropped is not None:
                dropped[c] = rec.dropped_cand[hit[1]]
            continue
        hit = _nearest(row, rec.rejected(L).get(row[:4], ()), h, pix, pixels)
        if hit:
            out[c] = ('conformance', f'{hit[1]} at {hit[0]:.2f} arcmin')
            continue
        job = rec.job(L, band, S)
        if job is None:
            out[c] = ('unexplained', f'no search job with a gate ledger at {rec.ev.search_job(L, band, S)}')
            continue
        led, rows, excl = job
        if (w, S) in excl:
            out[c] = ('search_tier', excl[(w, S)])
            continue
        out[c] = _ledger_reason(row, led, rows, h, pix, pixels)
    return out


def why_left(served_run, run, S, cands, evidence=None, radius=None):
    """{cand_id: text}: why no page of the version ``run`` shows the served detections ``cands`` of Stokes ``S`` - for a label
    whose detections all left (serve.journals). Its night is excluded now (core.exclusions, read afresh); or the version's
    catalog holds it (match) under the cand_id named, and the builder's test left it off the pages (SinglesTests); or its
    removal reason (removal_reasons), with the ruling of the approval that names it, for that cause if its ruling has one."""
    from exopipe.phase3.core.exclusions import night_of
    from exopipe.phase3.lib.serve.exclusion_gate import fresh_exclusions
    rows, ev, px, rad = catalog_rows(served_run), evidence or Evidence(), match_pixels(), radii(radius)
    ex, tests, entries, out = fresh_exclusions('sublst'), SinglesTests(run), SR.entries(), {}
    for c in cands:
        if c in rows and ex.is_excluded(rows[c][0], rows[c][2], rows[c][1]):
            out[c] = f'its night is excluded: {rows[c][0]} {rows[c][2]} {night_of(rows[c][1])} (data_decisions.csv)'
    rest = [c for c in cands if c not in out]
    cells = {rows[c][:4] for c in rest if c in rows}
    m = match(*({c: r for c, r in x.items() if r[:4] in cells} for x in (rows, catalog_rows(run))), rad, ev.grid, px)
    now = {s: n for n, s in m['map'].items()}
    why = removal_reasons([c for c in rest if c not in now], rows, run, rad, ev, served_run=served_run, pixels=px)
    approved, want = SR.approvals(entries, LABEL), causes(entries)
    for c in rest:
        if c in now:
            out[c] = f'in the new catalog as {now[c]}, left off the pages: {tests.why(S, now[c])}'
        else:
            ok = c in approved and (c not in want or _made_by(why[c], want[c]))       # as reason_failures
            out[c] = f'removed, {why[c][0]} - {why[c][1]} ({"approved: " + approved[c] if ok else "no approval"})'
    return out


def _made_by(reason, cause):
    """True when the removal's ``reason`` (rule, detail) is ``cause``: a rule, or 'measurement/<veto>' (_ledger_class ends the
    detail with the veto)."""
    rule, _, veto = cause.partition('/')
    return reason[0] == rule and (not veto or reason[1].endswith(f': {veto}'))


def causes(entries, label=LABEL, checked=None):
    """served_removals.causes of the 10-minute tier: {key: the cause its loss must have, one of CAUSES} of the entries of
    the run ``label`` under a ruling of ``checked`` (default reason_checked())."""
    return SR.causes(entries, label, reason_checked() if checked is None else checked, CAUSES)


def reason_failures(result, approved, new, why, want, left_off=None):
    """[line] for every loss of ``result`` whose approval has a cause to check (``want``: causes) that this cause did not make
    (``why``: removal_reasons): a row whose reason is another; a source with no served member lost, a member still in the
    new master_catalog.csv, or none of its lost members removed by it (each lost member is a lost row: approved itself, and
    under a checked ruling by its own rule, or refused as a row); a queue entry whose source the result does not list as
    lost. A source approved for a test of the builder (PL.SINGLE_TESTS): one that lost a member from the catalog, or a member
    that the record does not show to be left off by that test (``left_off``(Stokes, cand_id): PL.Losses.cause)."""
    kept = new['rows'].get('master_catalog.csv', set())
    lost_src = {s['key'] for s in result['sources']}
    out = []
    for c in sorted(result['rows']):
        r = why.get(c, ('none', ''))
        if c in want and not _made_by(r, want[c]):
            out.append(f'  approval {c} ({approved[c]}) REASON NOT {want[c]!r}: the row\'s removal is {r[0]} ({r[1]})')
    for s in result['sources']:
        k = s['key']
        if k not in want:
            continue
        rule, gone = want[k], s['members_gone']
        if rule in PL.SINGLE_TESTS:
            got = {m: left_off(s['catalog'][0], m) for m in s['unshown']}
            other = [f'{m}: {c} - {t}' for m, (c, t, ok) in got.items() if c != rule or not ok]
            if gone or other or not got:
                out.append(f'  approval {k} ({approved[k]}) REASON NOT {rule!r}: ' + ('; '.join(
                    other + [f'{m}: no longer in the catalog' for m in gone]) or 'no detection left off the pages'))
            continue
        still = sorted(set(s['members']) & kept)
        made = any(_made_by(why.get(m, ('', '')), rule) for m in gone)
        if not gone or still or not made:
            out.append(f'  approval {k} ({approved[k]}) REASON NOT {rule!r}: ' + '; '.join(w for w in (
                'no served member lost' if not gone else '',
                f'members still in the catalog: {", ".join(still)}' if still else '',
                f'no lost member removed by {rule!r}' if gone and not made else '') if w))
    for q in result['queues']:
        if q['key'] in want and q['key'] not in lost_src:
            out.append(f'  approval {q["key"]} ({approved[q["key"]]}) REASON NOT {want[q["key"]]!r}: queue '
                       f'{q["queue"]} lost the source, which the new version still serves')
    return out


def reason_checked(cc=None):
    """catalog_conform.APPROVALS_REASON_CHECKED_TENMIN and serve.SUBLST_REMOVALS_REASON_CHECKED (``cc`` given: its map alone;
    a ruling that the two check by different causes refuses): {ruling ID: the one cause (of CAUSES) its 10-minute entries approve
    removals by, served_removals.PER_ENTRY: each entry's own cause, or None (no cause checked)}; Refusal for another
    value. Every ruling a 10-minute entry cites must be named (served_removals.causes)."""
    more = {}
    if cc is None:
        from exopipe.phase3.config import CFG
        cc, more = CFG.catalog_conform, dict(getattr(CFG.serve, 'SUBLST_REMOVALS_REASON_CHECKED', {}) or {})
    out = dict(getattr(cc, 'APPROVALS_REASON_CHECKED_TENMIN', {}) or {})
    other = sorted(r for r in more if r in out and out[r] != more[r])
    if other:
        raise Refusal(f'serve.SUBLST_REMOVALS_REASON_CHECKED checks {", ".join(other)} by another cause than '
                      f'catalog_conform.APPROVALS_REASON_CHECKED_TENMIN: one ruling, one check')
    out.update(more)
    bad = {k: v for k, v in out.items() if v not in CAUSES + (SR.PER_ENTRY, None)}
    if bad:
        raise Refusal(f'catalog_conform.APPROVALS_REASON_CHECKED_TENMIN: rule(s) {bad} not among {CAUSES + (SR.PER_ENTRY,)}')
    return out


# ---- the version's deep-omission record: the rule's approvals (here) and the KEEP verdicts of served_view.tier_rules ---
OMISSION_TABLE = 'deep_omission.csv'            # the build's copy of the decision table the merge's drop loaded
OMISSION_SUMMARY = 'deep_omission_summary.txt'  # its line 'decision table: <path>; ...' (sublst_deep_omission_drop.finish)
OMISSION_RULINGS = ('R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-HOLD-RELEASED',
                    'R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS')
BY_RULE = 'BY RULE: the deep omission (' + ', '.join(OMISSION_RULINGS) + ')'
_MEMBERS = re.compile(r'^member ([^:]+):')       # deep_omission_dropped.csv 'why' of a wideband member's drop


class BuildOmission:
    """The deep-omission record of a 10-minute build or version ``B``, from its own files only (never "the newest table"):
    the decision table its deep_omission_summary.txt names (exactly one 'decision table: <path>' line), whose sha256 the
    copy B/deep_omission.csv must have (and ``sha256``, a pin, when given), the cells' verdicts read from that copy, and the
    'detection' rows of B/deep_omission_dropped.csv. ``problem``: None, or why the record cannot be used - a missing file,
    no or two tables named, a sha256 that does not match, a table without its columns; every reader then fails closed
    (keeps() and omitted() are False)."""

    def __init__(self, B, sha256=None):
        self.B, self.path, self.sha256, self.problem = B, None, None, None
        self.cells, self.omit, self.dropped, self.table = {}, set(), {}, None
        try:
            self.problem = self._load(sha256)
        except (OSError, csv.Error, UnicodeDecodeError, KeyError) as e:
            self.problem = f'the deep-omission record of {B} is unreadable ({type(e).__name__}: {e})'

    def _load(self, pin):
        from exopipe.phase3.lib.catalog import deep_omission as DO
        sp, cp = os.path.join(self.B, OMISSION_SUMMARY), os.path.join(self.B, OMISSION_TABLE)
        for f in (sp, cp, os.path.join(self.B, DROPPED)):
            if not os.path.isfile(f):
                return f'no deep-omission record: {f} is missing'
        with open(sp) as f:
            named = sorted({os.path.abspath(x[len('decision table: '):].rsplit(';', 1)[0].strip())
                            for x in f.read().splitlines() if x.startswith('decision table: ')})
        if len(named) != 1:
            return f'{sp} names {len(named)} decision tables ({", ".join(named) or "none"}), not one'
        self.path = named[0]
        if not os.path.isfile(self.path):
            return f'the decision table {self.path} that {sp} names is gone: the copy cannot be checked against it'
        with open(cp, 'rb') as f:
            data = f.read()
        self.sha256 = hashlib.sha256(data).hexdigest()
        with open(self.path, 'rb') as f:
            named_sha = hashlib.sha256(f.read()).hexdigest()
        if named_sha != self.sha256:
            return (f'the copy {cp} (sha256 {self.sha256[:12]}) is not the decision table {self.path} the build names '
                    f'(sha256 {named_sha[:12]})')
        if pin and pin != self.sha256:
            return f'the decision table {self.path} has sha256 {self.sha256[:12]}, the pin {str(pin)[:12]}'
        rows = list(csv.DictReader(data.decode('utf-8').splitlines()))
        miss = [c for c in ('lst', 'band', 'night', 'stokes', 'verdict') if not rows or c not in rows[0]]
        if miss:
            return f'the decision table {self.path} has ' + (f'no column {", ".join(miss)}' if rows else 'no row')
        for r in rows:
            self.cells.setdefault((r['lst'], r['band'], r['night'], r['stokes']), set()).add(r['verdict'])
        self.table = OK.KeepTable(self.path, data=data)        # tier rule 3's KEEP (gate and attempt: omission_keep); its own
                                                               # problem (e.g. no deep_attempt column) fails keeps() only
        self.omit = {k[:4] for k in DO.omitted_keys(rows)}     # whole-night OMIT rows: what the merge's drop omits
        for r in SR._rows(os.path.join(self.B, DROPPED), ('kind', 'lst', 'stokes', 'band', 'cand_id', 'night', 'why')):
            if r['kind'] == 'detection' and r['cand_id']:
                self.dropped[r['cand_id']] = r
        return None

    def verdict(self, cell):
        """The cell's verdicts in the table, sorted and joined by ';' ('' = no row)."""
        return ';'.join(sorted(self.cells.get(tuple(cell), ())))

    def keeps(self, cell, gate, attempt):
        """(True, why) only when the record is usable and its table keeps the refused cell (LST, band, night, Stokes): every
        decision row KEEP, the refusing ``gate`` of the tier-rule-3 pin among a row's gates, that row's tag at or after the
        pin's ``attempt`` and within a day of it (omission_keep.KeepTable.keeps); else (False, why)."""
        if self.problem is not None:
            return False, f'deep omission {self.problem}'
        return self.table.keeps(cell, gate, attempt)

    def omitted(self, cand_id):
        """(True, why) when the drop removed ``cand_id`` (a 'detection' row of the record) under a whole-night OMIT of its
        cell, or as a wideband member whose every named member cell is a whole-night OMIT; else (False, why)."""
        if self.problem is not None:
            return False, self.problem
        d = self.dropped.get(cand_id)
        if d is None:
            return False, f'{cand_id or "(no dropped detection)"} is no detection row of {DROPPED}'
        cell = (d['lst'], d['band'], d['night'], d['stokes'])
        if cell in self.omit:
            return True, f'cell {"/".join(cell)} OMIT'
        m = _MEMBERS.match(d['why'])
        if m:
            named = [x.split() for x in m.group(1).split(',')]
            cells = [(d['lst'], b, d['night'], d['stokes']) for b, _v in (x for x in named if len(x) == 2)]
            if named and all(len(x) == 2 and x[1] == 'OMIT' for x in named) and all(c in self.omit for c in cells):
                return True, 'wideband member cells ' + ', '.join('/'.join(c) for c in cells) + ' OMIT'
            return False, (f'wideband member drop ({m.group(1)}): member verdicts in the table '
                           + ', '.join(f'{b} {self.verdict((d["lst"], b, d["night"], d["stokes"])) or "no row"}'
                                       for b, _v in (x for x in named if len(x) == 2)))
        return False, f'cell {"/".join(cell)} verdict {self.verdict(cell) or "no row"}, not OMIT'

    def ref(self):
        return f'{self.path} (sha256 {str(self.sha256)[:16]})' if self.problem is None else f'UNUSABLE: {self.problem}'


def omission_by_rule(result, why, dropped, om, kept, served):
    """The rule's approvals: ({key: BY_RULE} of the rows and sources (and so of the sources' queue entries), {'rows': {cand_id: why}, 'sources':
    [keys], 'not': [(cand_id, why)], 'cells': {(LST, band, Stokes): [rows, sources]}}). ``why``/``dropped``:
    removal_reasons and its dropped map; ``om``: BuildOmission of the version; ``kept``: the new version's catalog cand_ids
    (translated); ``served``: catalog_rows of the served run."""
    rows, nots = {}, []
    for c in sorted(result['rows']):
        if why.get(c, ('',))[0] != 'deep_omission':
            continue
        ok, w = om.omitted(dropped.get(c))
        if ok:
            rows[c] = w
        else:
            nots.append((c, w))
    srcs = sorted(s['key'] for s in result['sources']
                  if s['members_gone'] and all(m in rows for m in s['members_gone']) and not set(s['members']) & kept)
    cells = collections.defaultdict(lambda: [0, 0])
    for c in rows:
        r = served.get(c)
        cells[(r[0], r[2], r[3]) if r else ('?', '?', '?')][0] += 1
    gone = {s['key']: s['members_gone'] for s in result['sources']}
    for k in srcs:
        S_ = k.split('/')[0][0]
        for L in sorted({m.split('_')[1] for m in gone[k] if len(m.split('_')) > 2}) or ['?']:
            cells[(L, k.split('/')[1].split(':')[0], S_)][1] += 1
    approved = {c: BY_RULE for c in rows}
    approved.update({k: BY_RULE for k in srcs})          # a queue entry is keyed by its source's key: approved with it
    return approved, {'rows': rows, 'sources': srcs, 'not': nots, 'cells': dict(cells)}


def describe_omission(om, rule):
    """Report lines of the rule's approvals: the record, the counts per (LST, band, Stokes) - for Gregg before serving
    (R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS) - and the deep-omission removals the rule does not approve."""
    out = [f'removed by the deep-omission rule ({BY_RULE}; record {om.ref()}): {len(rule["rows"])} rows, '
           f'{len(rule["sources"])} sources (catalog and multi pages) - per LST, band, Stokes: ' + (', '.join(
               f'{L} {b} {S_} {n[0]} rows / {n[1]} sources' for (L, b, S_), n in sorted(rule['cells'].items())) or 'none')]
    out += [f'  deep omission NOT approved by rule: {c} - {w}' for c, w in rule['not']]
    return out


# ---- a multiples source left with one detection: the rule's approvals ---------------------------------------------------
ONE_LEFT = 'BY RULE: a multiples source left with one detection, which the main page shows (the refactor chat 2026-12-22)'


class SinglesTests:
    """Why the builder left a detection of the version ``run`` off its main pages: grouping_stage.builder_outcomes of the
    version's own builder records, read once per Stokes, with the test's values."""

    def __init__(self, run):
        self.run, self.got, self.files = run, {}, {}

    def _test(self, S, cand):
        """(the builder's outcome of the cand_id of the version, the record of its test {column: value}); the outcome is a text
        that names no test when the records cannot be read or name none."""
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        dirs, selected = ([os.path.join(self.run, name.format(S, t)) for t in ('sb', 'wb')]
                          for name in ('source_catalogs_{}_{}', 'selected_{}_{}.csv'))
        if S not in self.got:
            try:
                self.got[S] = GS.builder_outcomes(dirs, selected)
            except (OSError, KeyError, ValueError) as e:
                self.got[S] = f'{type(e).__name__}: {e}'
        if isinstance(self.got[S], str):
            return f'no record of a test for singles ({self.got[S]})', {}
        what, key, _promotion = self.got[S].get(cand, ('unaccounted', None, ''))
        band = key[1] if key else cand.split('_')[3]
        if what == PL.SINGLE_TESTS[0]:
            return what, self._record(dirs, f'{band}_sigma_stack_singleton_removed.csv', cand_id=cand)
        if what in PL.SINGLE_TESTS:         # one row per LST run of the source: that of the detection's own LST
            name = 'sources_removed_gate78' if what == PL.SINGLE_TESTS[1] else 'sources_master'
            return what, self._record(dirs, f'{band}_{name}.csv', key[2], source_id=key[0], band=band)
        return f'no record of a test for singles (builder outcome: {what})', {}

    def why(self, S, cand):
        """'<test> (<its values>)' for the cand_id of the version, or that no record names a test."""
        what, r = self._test(S, cand)
        if what == PL.SINGLE_TESTS[0]:
            return f'{what} (S/N {r.get("snr")}, limit {r.get("thr")} = 7 x the local noise ratio {r.get("sstack")})'
        if what == PL.SINGLE_TESTS[1]:
            return f'{what}: {r.get("gate_7_8")} (best S/N {r.get("best_snr")})'
        return f'{what} (best S/N {r.get("best_snr")})' if what in PL.SINGLE_TESTS else what

    def named(self, S, cand):
        """(the builder's test or the text that none is named, why's text, True when the test's record holds values on the side
        of the test that removes: |S/N| not above the limit 7 x the local noise ratio (the record rounds both); a size or axis
        text at 7 <= |best S/N| < 8; |best S/N| < 7)."""
        what, r = self._test(S, cand)
        try:
            if what == PL.SINGLE_TESTS[0]:
                ok = abs(float(r['snr'])) <= float(r['thr']) and abs(float(r['thr']) - 7 * float(r['sstack'])) < 0.05
            elif what == PL.SINGLE_TESTS[1]:
                ok = bool(r['gate_7_8']) and 7 <= abs(float(r['best_snr'])) < 8
            else:
                ok = what == PL.SINGLE_TESTS[2] and abs(float(r['best_snr'])) < 7
        except (KeyError, TypeError, ValueError):
            ok = False
        return what, self.why(S, cand), ok

    def _record(self, dirs, name, lst=None, **want):
        """The first row of the files ``name`` of ``dirs`` with the values ``want``, and of the LST ``lst`` (lst_cells), or {}."""
        cols = tuple(want)
        for p in (os.path.join(d, name) for d in dirs):
            if (p, cols) not in self.files:
                at = self.files[(p, cols)] = collections.defaultdict(list)
                for r in SR._rows(p, cols) if os.path.isfile(p) else ():
                    at[tuple(r[c] for c in cols)].append(r)
            for r in self.files[(p, cols)].get(tuple(want.values()), ()):
                if lst is None or 'lst_cells' not in r or lst in {x[:3] for x in r['lst_cells'].split('+')}:
                    return r
        return {}


def one_left_by_rule(result, approved, want, by_rule, why, served, new, run, cand_of):
    """The rule's approvals of the lost MULTIPLES sources: ({source key: ONE_LEFT} (its queue entry has the same key),
    {'passed': [record], 'refused': [record]}), a record for every lost multiples source without another approval that
    keeps a detection in the new catalog. It passes when (1) it lost a detection, and each one it lost is approved for its
    own cause (``want``: causes, checked against ``why``; or the deep-omission rule, ``by_rule``); (2) exactly one is left;
    (3) a source of the same Stokes and band holds that one on the new version's main page: its survivors file and its
    queue; (4) two or more left are a GROUPING LOSS, refused under that name; (5) a page row with one of Gregg's labels
    REAL_VERDICTS (the journals of the main and the multiples page, on their page rows as PL.placed finds them: by name, a
    renamed row's by the detections it was given on, else by its stored position; a label that several served rows may own
    counts for each, one that several new rows may own for none) goes on as a main-page row that holds such a label.
    ``served``/``new``: read_state (``new`` translated); ``cand_of``: {served cand_id: the version's own}."""
    in_new, queue = new['rows'].get('master_catalog.csv', set()), {cat: name for name, cat in LAYOUT.queues}
    tests, journals, passed, refused = SinglesTests(run), {}, [], []

    def rows_of(state):
        """{(catalog, band, cand_id): {(source_id, page row id)}} of the state's sources."""
        out = collections.defaultdict(set)
        for (cat, band, sid), s in state['sources'].items():
            for m in s['members']:
                out[(cat, band, m)].add((sid, s['identity'] or sid))
        return out

    def labels_of(root, S):
        """The labels of the main and of the multiples page of ``root``, on their page rows (PL.placed)."""
        if (root, S) not in journals:
            journals[(root, S)] = PL.placed(root, S, [os.path.join(root, name.format(S=S), 'judgements.jsonl')
                                                      for name in PL.JOURNALS[:2]])
        return journals[(root, S)]
    was, now = rows_of(served), rows_of(new)
    for s in result['sources']:
        cat, band, members = s['catalog'], s['band'], s['members']
        left = [m for m in members if m in in_new]
        if not cat.endswith('_multi') or s['key'] in approved or s['key'] in by_rule or not left:
            continue
        S, gone, bad = cat[:-len('_multi')], [m for m in members if m not in in_new], []
        if len(left) > 1:
            bad.append(f'GROUPING LOSS: {len(left)} of its detections are still in the catalog ({", ".join(left)}) and the '
                       f'multiples page no longer shows {", ".join(s["unshown"])}')
        if not gone:
            bad.append('it lost no detection')
        for m in gone:
            r = why.get(m, ('none', ''))
            if m not in by_rule and not (m in approved and m in want and _made_by(r, want[m])):
                bad.append(f'its lost detection {m} is not approved for its own cause ({r[0]} - {r[1]})')
        at = sorted(now[(S, band, left[0])]) if len(left) == 1 else []
        pages = [p for sid, _row in at for p in new['queues'].get(queue[S], {}).get((sid, band), ())]
        if len(left) == 1 and not at:
            c = cand_of.get(left[0], left[0])
            bad.append(f'the main page does not show its detection {left[0]}' + (f' (new {c})' if c != left[0] else '')
                       + f': {tests.why(S, c)}')
        elif at and not pages:
            bad.append(f'the main page\'s queue {queue[S]} does not name its source {at[0][0]} of {band}')
        rows = {s['identity'] or s['source_id']}.union(*({r for _sid, r in was[(S, band, m)]} for m in members))
        labels = sorted({(row, v, PL.stored_as(row, name, sure)) for on, _off in labels_of(served['run'], S)
                         for row, v, name, sure in on if row in rows})
        real = [f'{v} on {row}{stored}' for row, v, stored in labels if v in REAL_VERDICTS]
        if real and at:
            on, off = labels_of(run, S)[0]
            v = next((v for row, v, _name, sure in on if sure and row == at[0][1]), '')
            if v not in REAL_VERDICTS:
                bad.append(f'Gregg\'s label ({", ".join(real)}) is not on the new page row {at[0][1]}, which holds '
                           + (v or 'no label') + ('' if on or off else ' (the version has no label journal yet: '
                                                                                'the swap carries the labels into it)'))
        (refused if bad else passed).append({
            'key': s['key'], 'stokes': S, 'lst': '+'.join(sorted({m.split('_')[1] for m in left})), 'before': len(members),
            'lost': [f'{m} ({why.get(m, ("none", ""))[0]}; {approved.get(m) or by_rule.get(m) or "NOT APPROVED"})'
                     for m in gone], 'left': left, 'row': at[0][1] if at else '', 'pages': pages,
            'label': ', '.join(f'{v} on {row}{stored}' for row, v, stored in labels), 'real': bool(real), 'why': bad})
    return {r['key']: ONE_LEFT for r in passed}, {'passed': passed, 'refused': refused}


def one_left_counts(records):
    """{'<LST> <Stokes>': how many of the ``records`` (one_left_by_rule)}, sorted."""
    return dict(sorted(collections.Counter(f'{r["lst"]} {r["stokes"]}' for r in records).items()))


def describe_one_left(rule):
    """Report lines of one_left_by_rule: the sources it approves (count per Stokes and per LST; one with a real-type label
    first), each with its detections, the lost ones' cause and ruling, the one left, its main-page row and label; then
    those it refuses, with the reasons."""
    out = []
    for what, rs in (('approved by rule', rule['passed']), ('NOT approved by that rule', rule['refused'])):
        n = collections.Counter(r['stokes'] for r in rs)
        out.append(f'multiples sources left with one detection, {what} ({ONE_LEFT}): {len(rs)} - Stokes I {n["I"]}, V '
                   f'{n["V"]}' + ''.join(f', {k} {v}' for k, v in one_left_counts(rs).items()))
        for r in sorted(rs, key=lambda r: (not r['real'], r['key'])):
            out.append(f'  {r["key"]}: {r["before"]} detections before; lost {", ".join(r["lost"]) or "none"}; left '
                       f'{", ".join(r["left"])}; main-page row {r["row"] or "none"}'
                       + (f' ({", ".join(r["pages"])})' if r['pages'] else '') + f'; label {r["label"] or "none"}'
                       + (f' - REFUSED: {"; ".join(r["why"])}' if r['why'] else ''))
    return out


def assess(U, served_run, run, entries, label=LABEL, checked=None, radius=None, evidence=None):
    """The comparison of the version ``run`` with what U serves (``served_run``: its served version, or the legacy directory
    the first switch adopts): None when U does not exist; else {'result' (served_removals.assess on the translated state),
    'approved', 'lines' (the report), 'reasons', 'match', 'failures' (reason_failures), 'served_run'}."""
    approved = SR.approvals(entries, label)
    want = causes(entries, label, checked)
    rad = radii(radius)
    st = SR.served_state(U, served_run, layout=LAYOUT)
    if st is None:
        return None
    srows = catalog_rows(st['run'])
    ev, px, nrows = evidence or Evidence(), match_pixels(), catalog_rows(run)
    m = match(srows, nrows, rad, ev.grid, px)
    new = translate(SR.read_state(run, layout=LAYOUT), m['map'])
    res = SR.assess(st, new, approved, layout=LAYOUT)
    dropped = {}
    why = removal_reasons(res['rows'], srows, run, rad, ev, dropped=dropped, served_run=st['run'], pixels=px)
    om = BuildOmission(run)
    by_rule, rule = omission_by_rule(res, why, dropped, om, new['rows'].get('master_catalog.csv', set()), srows)
    back = {s: n for n, s in m['map'].items()}
    singles, one = one_left_by_rule(res, approved, want, by_rule, why, st, new, run, back)
    every = dict(by_rule, **dict(singles, **approved))      # an entry of the lists keeps its own ruling

    def own(c):             # a detection gone from the catalog, approved for its own cause (as one_left_by_rule)
        return c in by_rule or (c in approved and c in want and _made_by(why.get(c, ('none', '')), want[c]))
    losses = PL.Losses(res, st, new, why, every, own, SinglesTests(run), back)
    pages, page = PL.by_rule(losses, srows, nrows)
    every = dict(pages, **every)
    one['refused'] = [r for r in one['refused'] if r['key'] not in pages]
    below, floor = describe_floor(run, srows)
    absent, left = describe_left_out(run, srows)
    lines = describe_omission(om, rule) + PL.describe(page) + describe_one_left(one) + below + absent
    lines += SR.report(res, every, SR.approvals_elsewhere(entries, label), layout=LAYOUT)
    lines += describe_match(m) + describe_reasons(res, why, every)
    return {'result': res, 'approved': every, 'listed': approved, 'by_rule': rule, 'one_left': one, 'omission': om.ref(),
            'floor': floor, 'left_out': left, 'page_losses': page, 'served_rows': srows, 'new_rows': nrows,
            'lines': lines, 'reasons': why, 'match': m,
            'failures': reason_failures(res, approved, new, why, want, losses.cause), 'served_run': st['run']}


def describe_floor(run, served):
    """(report lines, record) of the version's below-floor list against the served rows (``served``: catalog_rows): the count of
    the listed detections served now - lost rows, judged as such - and by name, cause 'elevation', those not served."""
    rows = _Records(run, None).below_floor()
    if not rows:
        return [], {}
    rest = sorted((r for r in rows if r['cand_id'] not in served), key=lambda r: r['cand_id'])
    return ([f'below the elevation floor ({BELOW_FLOOR}): {len(rows)} detections listed, in no table of the version; '
             f'{len(rows) - len(rest)} served now (lost rows, reason elevation), {len(rest)} not served now (nothing to approve)']
            + [f'  not served, elevation: {_below(r)}' for r in rest],
            dict(listed=len(rows), served=len(rows) - len(rest), not_served=[r['cand_id'] for r in rest]))


def describe_left_out(run, served):
    """(report lines, record) of the nights the 10-minute switch left out of the version's grouping (LEFT_OUT): each by name with
    its detections, absent from the version; those served now (``served``: catalog_rows) are lost rows, judged as such."""
    p = os.path.join(run, LEFT_OUT)
    if not os.path.isfile(p):
        return [], {}
    nights = {}
    for r in SR._rows(p, ('lst', 'night', 'cand_id')):
        nights.setdefault(f'{r["lst"]} {r["night"]}', []).extend([r['cand_id']] if r['cand_id'] else [])
    lines, rec = [], {}
    for k, ids in sorted(nights.items()):
        now = [c for c in ids if c in served]
        rec[k] = dict(detections=ids, served=now)
        lines.append(f'absent: the night {k}, left out of the grouping by the 10-minute switch until the first audit: {len(ids)} '
                     f'detection(s) ({", ".join(ids) or "none"}), {len(now)} served now (lost rows)')
    return lines, rec


def describe_match(m, n=10):
    """Report lines of match's renames, moves and ambiguities (the first ``n`` of each)."""
    out = [f'matched: {len(m["map"])} new rows to served rows; {len(m["renamed"])} renamed, {len(m["moved"])} moved more '
           f'than 0.1 arcmin, {len(m.get("widened", ()))} by the second pass (catalog position or pixels), '
           f'{len(m["ambiguous"])} ambiguous (kept, not removed)']
    for s, nn, how in m.get('widened', ()):
        out.append(f'  second pass: served {s} = new {nn} ({how})')
    for s, nn, why in m.get('refused_pixels', ()):
        out.append(f'  second pass NOT admitted: served {s} - new {nn} ({why})')
    for what, xs in (('renamed', m['renamed']), ('moved', m['moved'])):
        for s, nn, d in xs[:n]:
            out.append(f'  {what}: served {s} = new {nn} ({d} arcmin)')
        if len(xs) > n:
            out.append(f'  ... {len(xs) - n} more {what}')
    for s, ns in m['ambiguous']:
        out.append(f'  AMBIGUOUS: served {s} - new rows within the radius: {", ".join(ns)}')
    return out


def describe_reasons(res, why, approved):
    """Report lines: the lost rows by reason, approved or not; then each lost row's reason."""
    cnt = collections.Counter((why.get(c, ('none',))[0], c in approved) for c in res['rows'])
    out = ['rows no longer served, by reason (approved / not approved): ' + (', '.join(
        f'{r} {cnt[(r, True)]} / {cnt[(r, False)]}' for r in RULES + ('none',) if cnt[(r, True)] or cnt[(r, False)])
        or 'none')]
    for c in sorted(res['rows']):
        out.append(f'  reason {c} ({"approved: " + approved[c] if c in approved else "NOT APPROVED"}): '
                   f'{why.get(c, ("none", ""))[0]} - {why.get(c, ("", ""))[1]}')
    return out


def gate(U, served_run, entries, label=LABEL, checked=None, radius=None, evidence=None):
    """The seal check (name 'served_removals_approved') of the 10-minute switch: callable(run) -> (True, detail) when every
    served row, source and queue entry the version ``run`` no longer serves is approved (and, under a reason-checked
    ruling, removed by its rule), no approval is stale and the match is unambiguous; else Refusal naming each. Its
    report lines are left on the callable (.lines) for the switch's notes."""
    def check(run):
        a = assess(U, served_run, run, entries, label, checked, radius, evidence)
        if a is None:
            return True, f'{U} does not exist: a first publish, nothing served can disappear (not checked)'
        res, approved, lines = a['result'], a['approved'], a['lines']
        if a['match']['ambiguous']:
            raise Refusal(f'served_removals_approved: the rows of {run} match the served rows of {a["served_run"]} '
                          f'ambiguously (two candidates within the radius) - not sealed, not switched:\n' + '\n'.join(lines))
        if a['failures']:
            raise Refusal(f'served_removals_approved: the version {run} loses what {a["served_run"]} serves under an '
                          f'approval that holds for one rule\'s or one cause\'s removals only (catalog_conform.'
                          f'APPROVALS_REASON_CHECKED_TENMIN), and that did not make the loss - not sealed, not '
                          f'switched:\n' + '\n'.join(a['failures'] + lines))
        if SR.refuses(res, approved):
            raise Refusal(f'served_removals_approved: the version {run} stops serving what {a["served_run"]} serves '
                          f'without an approved entry, or an approval names nothing served (catalog_conform.'
                          f'APPROVED_SERVED_REMOVALS(_FILES) of run {SR.run_label(label)}: run label, served cand_id or '
                          f'source key, ruling ID) - not sealed, not switched:\n' + '\n'.join(lines))
        beyond = a['page_losses']['beyond']
        if beyond:
            raise Refusal(f'served_removals_approved: the version {run} takes more off the pages of {a["served_run"]} than the '
                          f'list of losses Gregg accepted (serve.SUBLST_REMOVALS_RECORD), or loses detections beside a label '
                          f'without a page row - not sealed, not switched:\n' + '\n'.join(beyond + lines))
        check.lines = lines
        check.omission = dict(record=a['omission'], rows=len(a['by_rule']['rows']), sources=len(a['by_rule']['sources']),
                              per_lst_band_stokes={' '.join(k): v for k, v in sorted(a['by_rule']['cells'].items())})
        one = a['one_left']['passed']
        check.one_left = dict(rule=ONE_LEFT, sources=[r['key'] for r in one], per_lst_stokes=one_left_counts(one))
        check.floor, check.left_out, check.page_losses = a['floor'], a['left_out'], PL.switch_record(a['page_losses'])
        return True, (f'against {a["served_run"]}: {res["n_rows"]["master_catalog.csv"]} catalog rows, '
                      f'{res["n_sources"]} sources and {res["n_queued"]} queue entries served; {len(res["rows"])} rows, '
                      f'{len(res["sources"])} sources and {len(res["queues"])} queue entries no longer served, each '
                      f'approved ({len(a["by_rule"]["rows"])} rows and {len(a["by_rule"]["sources"])} sources by the '
                      f'deep-omission rule); {len(one)} multiples sources left with one detection, by rule; '
                      f'{sum(a["page_losses"]["approved"].values())} sources by the rule for page losses; '
                      f'{len(a["match"]["renamed"])} rows renamed or moved (matched); {res["kept"]} sources kept '
                      f'({res["renamed"]} renamed), {len(res["unused"])} unused approvals; added {res["added_rows"]} rows, '
                      f'{res["added_sources"]} sources')
    check.lines, check.omission, check.one_left, check.floor, check.left_out, check.page_losses = [], {}, {}, {}, {}, {}
    return check


def describe(U, served_run, run, entries, label=LABEL, checked=None, radius=None, evidence=None):
    """The dry form: the gate's report lines for the built (unplaced) version ``run`` - what the switch would refuse, and
    why - without raising for what it would refuse (a Refusal of the inputs is raised)."""
    a = assess(U, served_run, run, entries, label, checked, radius, evidence)
    if a is None:
        return [f'served removals: {U} does not exist - a first publish, nothing served can disappear']
    res, approved = a['result'], a['approved']
    verdict = ('REFUSES (ambiguous match)' if a['match']['ambiguous'] else
               'REFUSES (reason check)' if a['failures'] else
               'REFUSES (unapproved loss or stale approval)' if SR.refuses(res, approved) else
               'REFUSES (page losses beyond the accepted list)' if a['page_losses']['beyond'] else 'passes')
    return ([f'served removals against {a["served_run"]}: the switch {verdict}; {len(res["rows"])} rows, '
             f'{len(res["sources"])} sources, {len(res["queues"])} queue entries no longer served'] + a['failures']
            + a['lines'])
