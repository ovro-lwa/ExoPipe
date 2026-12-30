"""THE 10-MINUTE SWITCH'S SERVED-REMOVALS GATE (seal check 'served_removals_approved' of serve --tier sublst's switch, and its dry
form): what the cumulative 10-minute version V no longer shows of what Run_SLSTB serves now, judged by the one rule of both tiers
(lib/serve/served_removals.py, module text): each loss needs its cause among the approved rules of the pipeline (RULES), and no page row
with a label "real" disappears without Gregg's word. Here are the causes of this tier (matched) and the match they need.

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
the radius (a renumbered neighbor; the same review). A matched row is KEPT, renamed or moved - counted in the report, never a
removal (the refactor chat 2026-12-19: "a detection still present but renamed or moved counts as KEPT"). The new version's rows,
selections and source members are translated to the served cand_ids (translate) before the comparison: a source keeps its
members across a rename. TWO candidates for one row within the radius (on either side; in the second pass, two admitted by
its tests) REFUSE: the match would be a guess.

THE REMOVAL'S REASON (removal_reasons) - read from the records of the version's own inputs, never recomputed: for each served
row the version no longer serves, in this order, the first record within the match radius of its search position in the
same LST, window, band and Stokes:
  'unexplained'    first of all, whatever other records lie there: the search job's gate ledger (below) has a row that passes the search
                   and that neither the new catalog nor a record of a later step (the catalog step's four below, 'elevation',
                   'deep_omission', rejected.csv) holds (_Records.held: the same S/N as written, within the radius). The served
                   detection may be this one, and then it was lost without a rule: another row's veto must not hide it (the review
                   of PR 343, 2026-12-26). Not where the search-tier gate refused the whole window;
  then a row of the four records that the catalog step writes before the conformance (CATALOG_RECORDS, in the order of its steps; in the
  LST's catalog directory, _Records.step_dir):
  'merge_refused'  master_catalog_refused.csv: refused by the merge (no ledger row that passes backs it, or a second copy). No rule;
  'deep_search'    master_catalog_deepsearch_refused.csv: the deep search refused the night, by a gate of catalog_omission.PROPAGATE, and
                   the deep omission's table judged the night OMIT (_omitted); else 'deep_search/<gate>', which is no rule (the
                   deep search's own processing failures, stale_input and extraction, do not propagate; ABSENT, no row, and a build
                   before the column deep_omission mean that nobody judged the night in this tier);
  'flux_scale'     master_catalog_fluxscale_refused.csv: the night's flux scale failed (catalog_sublst.TIER_RULE4_RANGE);
  'ghost_track'    master_catalog_ghost_removed.csv: on the track of a bright source's ghost, on a night of serve.SUBLST_GHOST_NIGHTS;
                   else 'ghost_track/<night>', which is no rule. A row of any of the four without its reason: '<cause>/no <column>', no rule;
  'elevation'      a row of the LST's master_catalog_elevation_floor(_fitted).csv (also of the catalog step; the exact-elevation floors,
                   tier_sublst.elevation_floor / elevation_floor_fitted) or of the version's own deep_omission_floor.csv (the
                   below-floor list: the detections of an LST catalog taken in as it was, deep_omission.floor_list; a row that this list
                   holds for its window alone has the cause 'sun limits'); else
                   - a row the new search did not find - the new search's own horizon mask at the served search position:
                   search_v.zenith_elevation_deg (the mask's function) at the center of the pixel of the frame's own WCS that
                   holds the position (the mask is judged per pixel), at search_v.frame_mid_time (MJD-MID) of the frame the served frame_times.csv names,
                   below catalog_sublst.ELEV_FLOOR_DEG (the refactor chat 2026-12-22: "the value that actually hid the
                   row"; a frame that cannot be read REFUSES);
  'deep_omission'  a row of the version's deep_omission_dropped.csv (the cumulative merge's drop; its position from the LST
                   run's master_catalog.csv);
  'table', 'daytime', 'sun limits', 'jupiter-track'  a row of the LST run's rejected.csv (the conformance's vetoes), by the veto it
                   names (served_removals.KINDS);
  then the LST, band and Stokes's search job (catalog_sublst.SEARCH_DIR/<LST>_<band>_<S>/transients/Run_<label>):
  'search_tier'    its window refused by the search-tier gate (refusals/*_searchtier_excluded.csv, that Stokes);
  'envelope'       the gate-ledger row (v_deep_ledger.csv; of the vetoed rows within the radius, the closest S/N) vetoed by the
                   envelope size rule (size_role 'gate'; veto axis-ratio or gaussfit-size);
  'row_line'       vetoed by the row-line veto;
  'measurement/<veto>' vetoed by the local S/N or the structure measurement (reject_local_snr, mstruct, mstruct_I) - the S/N or
                   the structure measured again differs;
  'search_veto'    vetoed by another search veto (named);
  'not_redetected' no gate-ledger row within the radius, or only rows of other detections that the new catalog or a record holds.
Every record lookup admits a record as the match does: within the radius of the served search position or of its catalog
position, or within the pixels of the served search position on the band's master grid and PIXEL_CAP_RADII radii of it.
Gate-ledger rows that tie as the record (same S/N difference, same distance) and give different reasons REFUSE. The mask's
floor is the search's own (its record's P3_TENMIN_MIN_ELEVATION, else search_sublst.MIN_ELEVATION_DEG): a floor other than
catalog_sublst.ELEV_FLOOR_DEG REFUSES.

THE CAUSES (matched), in this order. Of a detection that left the catalog: 'exclusion', its night is excluded now (core.exclusions, read
afresh); else its removal's reason, where 'deep_omission' counts only when the version's own deep-omission record (BuildOmission: the
decision table its deep_omission_summary.txt names, the copy deep_omission.csv with that table's sha256) holds a whole-night OMIT for
the cell of the dropped detection, or for every member cell of a wideband member's drop. Of one that the catalog still holds and the
main page does not show: the builder's test for single detections, with values that agree (served_removals.SinglesTests). Of one that
the main page still shows and the multiples page does not: 'grouping' when the detections that its former row still has on the main page
lie in two or more 10-minute windows (the grouping separated them), else 'two-window rule'; neither when the one multiples rule
(queues.sublst_multiples) names its source, or its main-page row holds two windows: that page would be incomplete.
'merge_refused', any cause with a '/' of the catalog step's records, 'search_veto', 'unexplained' and 'not_redetected' are no rules:
such a loss refuses.

THE NIGHTS LEFT OUT (describe_left_out): the switch's regroup leaves the nights of search_sublst.SWITCH_NIGHTS_LEFT_OUT out of
the grouping until the first audit judges them again; the report names each one and its detections as absent. One of them that
is served now is a lost detection like any other.

ALSO REFUSES (served_removals.Refusal, before the seal; U unchanged): an incomplete served version (served_state); a band with no match
radius; an ambiguous match; a reason record unreadable or lacking its columns.
"""
import collections
import csv
import filecmp
import functools
import glob
import hashlib
import math
import os
import re

from exopipe.common import sun_limits
from exopipe.phase3.core import astrometry as AST
from exopipe.phase3.core.record import Refusal
from exopipe.common import sun_limits
from exopipe.phase3.lib.catalog.wraps import omission_keep as OK
from exopipe.phase3.lib.serve import served_removals as SR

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
REJECTED, DETECTION_TS = 'rejected.csv', 'detection_ts.csv'
# the catalog step's removals before the conformance, in the order of its steps (lib/catalog/tier_sublst): (record in the LST's
# catalog directory, the columns that say why)
MERGE_REFUSED, GHOST_REMOVED = 'master_catalog_refused.csv', 'master_catalog_ghost_removed.csv'
DEEP_REFUSED, FLUX_REFUSED = 'master_catalog_deepsearch_refused.csv', 'master_catalog_fluxscale_refused.csv'
CATALOG_RECORDS = ((MERGE_REFUSED, ('refusal_reason',)), (DEEP_REFUSED, ('deep_search_gate', 'deep_omission')),
                   (FLUX_REFUSED, ('flux_scale_rule',)), (GHOST_REMOVED, ('parent', 'offset_arcmin', 'radius_arcmin')))
# the stages of the catalog step that write its lists of removals, in their order, and the one that writes rejected.csv
LIST_STAGES = (('merge', (MERGE_REFUSED,)), ('tier-rules', (DEEP_REFUSED, FLUX_REFUSED, ELEVATION_FILES[0])),
               ('fitpos', (ELEVATION_FILES[1], GHOST_REMOVED)), ('build', (REJECTED,)))
LEDGER = 'v_deep_ledger.csv'
SEARCHTIER = '_searchtier_excluded.csv'
SEARCHTIER_COLS = ('lst', 'band', 'date', 'stokes', 'value', 'threshold', 'rule', 'utc')   # no header (refusals/COLUMNS.csv)
ENVELOPE_VETOES = ('axis-ratio', 'gaussfit-size')
MEASUREMENT_VETOES = ('reject_local_snr', 'mstruct', 'mstruct_I')
# the causes: the configuration key of the rule (by Stokes where they have one each), as served_removals.RULES
RULES = {'exclusion': 'serve.EXCLUSION_GATE_TIERS', 'elevation': 'catalog_sublst.ELEV_FLOOR_DEG',
         'deep_omission': 'catalog_omission.PROPAGATE', 'deep_search': 'catalog_omission.PROPAGATE',
         'flux_scale': 'catalog_sublst.TIER_RULE4_RANGE', 'ghost_track': 'serve.SUBLST_GHOST_NIGHTS',
         'table': 'catalog_sublst.TABLES_REQUIRED_METRIC',
         'daytime': 'catalog_conform.DAYTIME_SAMPLES', sun_limits.RULE: 'catalog_conform.TWILIGHT_RISING_DEG',
         'jupiter-track': 'catalog_conform.JUPITER_TRACK_RADIUS_DEG',
         'search_tier': 'search_sublst.SEARCH_TIER_RATIO',
         'envelope': {'I': 'search_sublst.SIZE_RULE_BY_LST', 'V': 'search_sublst.SIZE_ENVELOPE_V'}, 'row_line': 'search_sublst.SANITY_I_X',
         'measurement/reject_local_snr': 'search_detect.DETECTION_FLOOR_SIGMA', 'measurement/mstruct': 'search_detect.MSTRUCT_K',
         'measurement/mstruct_I': 'search_detect.MSTRUCT_K', 'grouping': 'catalog_grouping.GROUPING',
         'two-window rule': 'catalog_grouping.MULTIPLE_MIN', **SR.SINGLES_RULES}
# the pixel route (the second pass, the record lookups) admits only within PIXEL_CAP_RADII match radii of search separation,
# and the match's pixel route only a pair whose peak fluxes agree (flux_consistent) - the review of PR 295, 2026-12-22: an
# unrelated S/N 30 row 28.5 arcmin away must not absorb a lost row
PIXEL_CAP_RADII = 2.0
FLUX_SIGMA = 3.0                # combined errors (peak / S/N of each, in quadrature)
FLUX_FRACTION = 0.25            # of the larger peak, when an S/N is not finite and positive
SAME_SNR = 0.0051               # sigma: a detection has the S/N of its gate-ledger row in every later file, both written with two decimals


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
    root); catalog_dir(lst) - the LST's catalog directory, which keeps the catalog step's records of what it removed
    (catalog_sublst.CAT_ROOT/catalog_<SFX>; with an lst_run of the caller's, that directory unless it gives this one too);
    search_job(lst, band, S) - the search job (catalog_sublst.SEARCH_DIR/<lst>_<band>_<S>/transients/Run_<label>);
    grid(lst, band) - the band's master grid, a function (ras, decs) -> [(x, y)] (serve.SUBLST_REMOVALS_GRID_FILE under
    catalog_sublst.COADD_DIR); frame_header(image) - the header of a window frame the served frame_times.csv names;
    search_floor(lst, band, S) - (deg, where) the elevation floor of the search job's horizon mask. Tests give their own."""
    def __init__(self, lst_run=None, search_job=None, grid=None, frame_header=None, search_floor=None, catalog_dir=None):
        self.lst_run = lst_run or _lst_run
        self.catalog_dir = catalog_dir or lst_run or _catalog_dir
        self.search_job = search_job or _search_job
        self.grid = grid or _grid
        self.frame_header = frame_header or _frame_header
        self.search_floor = search_floor or _search_floor


def _lst_run(lst):
    from exopipe.phase3.lib.serve import sublst_build as SB
    return SB.lst_run(lst)


def _omitted(note):
    """The deep omission judged the night and did not keep it: ``note`` (tier rule 3's column deep_omission, omission_keep.KeepTable.keeps)
    gives the verdict OMIT, alone or beside KEEP. ABSENT, alone or beside OMIT: this tier had no admitted window that night, so nobody
    judged it (catalog_omission.ABSENT_WITH_SERVED 'refuse')."""
    head, _, said = note.partition('deep omission verdict ')
    return not head and 'OMIT' in said.split(';') and set(said.split(';')) <= {'OMIT', 'KEEP'}


def lists_problem(cat, lst, alone=False):
    """Why the lists of removals in the catalog directory ``cat`` are not those of the build that wrote its rejected.csv; None when they
    are. Each stage of the catalog step records the fingerprint of every file it wrote (LIST_STAGES; <cat>/_records/catalog;
    record.fingerprint: the sha1 up to 16 MiB, above that only size and time - of a larger rejected.csv the bytes are still compared
    with the run's copy, _Records.step_dir): a list, and rejected.csv, must be the file that its stage wrote, and each stage must
    have begun after the ones before it ended. A rebuild from
    an earlier stage leaves the old rejected.csv in place until the stage build, and its lists are of the new build already; its stage
    ended after build began. Only where no record can say it - the list's stage or build has none - the time of the file does: a list
    newer than rejected.csv is of a later build. ``alone``: the directory is no published run's (it may have no rejected.csv yet), so
    a list without a record is compared with nothing."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.catalog import tier_sublst as CT
    recs, at = {}, lambda n: os.path.join(cat, n)
    for stage, names in LIST_STAGES:
        try:
            r = CT.stage_record(cat, f'{lst}_{CFG.catalog_sublst.ARM}.{stage}')
        except (OSError, ValueError) as e:
            return f'the record of its stage {stage} cannot be read ({type(e).__name__}: {e})'
        if r is None:
            continue
        if r.get('status') != 'done':
            return f'its stage {stage} is {r.get("status")}, not done'
        wrote = {os.path.basename(p): fp for p, fp in ((r.get('meta') or {}).get('output_fingerprints') or {}).items()}
        for n in names:
            if (n in wrote or os.path.isfile(at(n))) and not record.same_fingerprint(wrote.get(n, {'missing': True}), record.fingerprint(at(n))):
                return f'{n} is not the file that its stage {stage} recorded'
        late = [w for w in (CT.out_of_order(e, r) for e in recs.values()) if w]
        if late:
            return f'its stage {stage} {late[0]}: that stage ran again since'
        recs[stage] = r
    for stage, names in () if alone else LIST_STAGES[:-1]:
        for n in names:
            if not {stage, 'build'} <= set(recs) and os.path.isfile(at(n)) and os.stat(at(n)).st_mtime_ns > os.stat(at(REJECTED)).st_mtime_ns:
                return f'{n} is newer than {REJECTED}, and no record of the stages {stage} and build ties the two'
    return None


def _catalog_dir(lst):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.catalog import tier_sublst as CT
    return CT.lst_catalog_dir(lst, CFG.catalog_sublst.ARM)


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
    """The (arcmin, record) of ``cands`` [(ra, dec, record, its S/N)] nearest ``row`` (search separation) of those _near it; None
    when none."""
    best = None
    for ra, dec, rec, _snr in cands:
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


def _low(r):
    """Is the row of the below-floor list there for its elevation? Else for its window's Sun."""
    lim = _float(r['floor_deg'], BELOW_FLOOR)
    return _float(r['elevation_deg'], BELOW_FLOOR) < lim or _float(r['elevation_peak_deg'], BELOW_FLOOR) < lim


def _below(r):
    """The words of a below-floor list row: its exact elevations at its position and at its peak, or the Sun's."""
    if not _low(r):
        return f'{BELOW_FLOOR} {r["cand_id"]}: {r["sun"]}'
    return (f'{BELOW_FLOOR} {r["cand_id"]} {_float(r["elevation_deg"], BELOW_FLOOR):.4f} deg (at its peak '
            f'{_float(r["elevation_peak_deg"], BELOW_FLOOR):.4f} deg)')


class _Records:
    """The reason records, each file read once (only for the LSTs and jobs a lost row needs)."""
    def __init__(self, run, ev, served_run=None, new=None):
        self.run, self.ev, self._c, self.served_run, self.new = run, ev, {}, served_run, new
        self.dropped_cand = {}          # {record label of dropped(): the dropped cand_id}
        self.vetoed_by = {}             # {record label of rejected() and catalog_step(): its cause}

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
        return self._memo('below_floor', lambda: list(SR._rows(p, KEY_COLS + ('elevation_deg', 'elevation_peak_deg', 'floor_deg', 'sun')))
                          if os.path.isfile(p) else [])

    def step_dir(self, lst):
        """The directory of the catalog step's records of the LST. The pages step copies none of them into the LST run, but it copies
        rejected.csv and detection_ts.csv byte for byte (sublst_pages_prep.py), which the catalog's stage build writes: a catalog
        directory where one of them is another file, or absent, is of another build than the run. lists_problem ties the lists of
        removals to that build, by the stages' records; only without such a record by the files' times."""
        def f():
            run, cat = self.ev.lst_run(lst), self.ev.catalog_dir(lst)
            alone = os.path.realpath(run) == os.path.realpath(cat)
            for n in () if alone else (REJECTED, DETECTION_TS):
                a, b = (os.path.join(d, n) for d in (run, cat))
                if not (os.path.isfile(a) and os.path.isfile(b) and filecmp.cmp(a, b, shallow=False)):
                    raise Refusal(f'served_removals_approved: {b} is not the {n} of the LST run {run}: the catalog directory {cat} '
                                  f'is not the build that the run was published from, so the removals of {lst} have no record to read')
            why = lists_problem(cat, lst, alone)
            if why:
                raise Refusal(f'served_removals_approved: the catalog directory {cat} holds more than one build ({why}), so the removals '
                              f'of {lst} have no record to read')
            return cat
        return self._memo(('step', lst), f)

    def floor_records(self, lst):
        def f():
            out = collections.defaultdict(list)
            for name in ELEVATION_FILES:
                p = os.path.join(self.step_dir(lst), name)
                if os.path.isfile(p):
                    for r in SR._rows(p, ('cand_id', 'lst', 'date', 'band', 'stokes')):
                        ra, dec = _pos(r, f'{p} {r["cand_id"]}')
                        out[(r['lst'], r['date'], r['band'], r['stokes'])].append(
                            (ra, dec, f'{name} {r["cand_id"]} {r.get("window_elevation_deg", "")} deg'.strip(), r.get('snr')))
            for r in self.below_floor():
                if r['lst'] == lst:
                    ra, dec = _pos(r, f'{BELOW_FLOOR} {r["cand_id"]}')
                    snr = (self.lst_catalog(lst).get(r['cand_id']) or (None,) * 7)[6]       # the list has none
                    out[(r['lst'], r['date'], r['band'], r['stokes'])].append((ra, dec, _below(r), snr))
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
                out[x[:4]].append((x[4], x[5], label, x[6]))
            return out
        return self._memo('dropped', f)

    def rejected(self, lst):
        def f():
            p = os.path.join(self.ev.lst_run(lst), REJECTED)
            out = collections.defaultdict(list)
            if os.path.isfile(p):
                from exopipe.phase3.lib.catalog.tests_per_instant import reason_kind
                for r in SR._rows(p, ('veto', 'cell', 'subband', 'stokes', 'ra_deg', 'dec_deg', 'cand_id')):
                    L, label = r['cell'].split('_')[0], f'{REJECTED} {r["cand_id"]}: {r["veto"][:120]}'
                    out[(L, _window(r['cand_id']), r['subband'], r['stokes'])].append(
                        (_float(r['ra_deg'], p), _float(r['dec_deg'], p), label, r.get('snr')))
                    self.vetoed_by[label] = SR.KINDS.get(reason_kind(r['veto'], 'sublst', truncated=True)[0], SR.UNEXPLAINED)
            return out
        return self._memo(('rej', lst), f)

    def catalog_step(self, lst, name):
        """The rows of the LST's record ``name`` (CATALOG_RECORDS), as rejected(); {} without the file. The ghost gate has columns of
        its own and writes S/N without its sign: a Stokes V row stands with both."""
        def f():
            from exopipe.phase3.config import CFG
            p, why, ghost = os.path.join(self.step_dir(lst), name), dict(CATALOG_RECORDS)[name], name == GHOST_REMOVED
            out = collections.defaultdict(list)
            if not os.path.isfile(p):
                return out
            place = ('cell', 'subband', 'ra_deg', 'dec_deg') if ghost else ('lst', 'date', 'band', 'ra', 'dec')
            for r in SR._rows(p, ('cand_id', 'stokes', 'snr', *place, *(c for c in why if c != 'deep_omission'))):
                said = {c: (r.get(c) or '').strip() for c in why}                       # deep_omission: not in a build before that column
                label = f'{name} {r["cand_id"]}: ' + ', '.join(v or f'no {c}' for c, v in said.items())
                if ghost:
                    cell = (r['cell'].split('_')[0], _window(r['cand_id']), r['subband'], r['stokes'])
                    at, night = (_float(r['ra_deg'], p), _float(r['dec_deg'], p)), cell[1].split('T')[0]
                    cause, no = 'ghost_track', '' if night in CFG.serve.SUBLST_GHOST_NIGHTS else night
                else:
                    cell, at = (r['lst'], r['date'], r['band'], r['stokes']), _pos(r, f'{p} {r["cand_id"]}')
                    cause, no = {MERGE_REFUSED: 'merge_refused', FLUX_REFUSED: 'flux_scale', DEEP_REFUSED: 'deep_search'}[name], ''
                    if name == DEEP_REFUSED and not (said['deep_search_gate'] in CFG.catalog_omission.PROPAGATE and _omitted(said['deep_omission'])):
                        no = said['deep_search_gate']
                no = no or next((f'no {c}' for c, v in said.items() if not v), '')      # a row that does not say why is no rule's
                self.vetoed_by[label] = f'{cause}/{no}' if no else cause
                snr = _finite(r['snr'])
                out[cell] += [(*at, label, s) for s in ((snr, -snr) if ghost and r['stokes'] == 'V' else (snr,))]
            return out
        return self._memo((name, lst), f)

    def held(self, cell):
        """[(ra, dec, S/N)] of the ``cell`` (LST, window, band, Stokes): the rows of the new catalog, at their search and their catalog
        position, and the detections that a later step removed with a record (catalog_step, floor_records, dropped, rejected)."""
        def f():
            out = collections.defaultdict(list)
            for r in (catalog_rows(self.run) if self.new is None else self.new).values():
                out[r[:4]] += [(*p, r[6]) for p in (r[4:6], r[7:9])]
            return out
        return self._memo('new', f).get(cell, []) + [(ra, dec, snr) for records in (
            *(self.catalog_step(cell[0], name) for name, _why in CATALOG_RECORDS), self.floor_records(cell[0]), self.dropped(),
            self.rejected(cell[0])) for ra, dec, _record, snr in records.get(cell, ())]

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


def _ledger_near(row, led, rows, h, pix=None, pixels=0.0):
    """[(S/N difference, arcmin, gate-ledger row)] of the ledger ``led``'s ``rows`` {window: [row]} _near the served ``row``."""
    near = []
    for g in rows.get(row[1], ()):
        t = _near(row, _float(g['ra'], led), _float(g['dec'], led), h, pix, pixels)
        if t is not None:
            ds = abs(_finite(g['snr']) - _finite(row[6]))
            near.append((ds if ds == ds else float('inf'), t[0], g))
    return near


def _lost_pass(near, held, h):
    """(arcmin, row) of the nearest gate-ledger row of ``near`` (_ledger_near) that passes the search and that ``held`` (_Records.held) does
    not have, with its S/N as written, within ``h`` arcmin; None when there is none."""
    lost = [(d, g) for _ds, d, g in near if g['final'] == '1' and not any(
        abs(_finite(snr) - _finite(g['snr'])) < SAME_SNR and _sep_or_inf(ra, dec, float(g['ra']), float(g['dec'])) <= h for ra, dec, snr in held)]
    return min(lost, key=lambda x: x[0]) if lost else None


def _ledger_reason(row, led, near, h):
    """(rule, detail) of the served ``row`` by the vetoed rows of ``near`` (_ledger_near); one that passes is another detection's here
    (_lost_pass has asked)."""
    others, near = len(near), [t for t in near if t[2]['final'] != '1']
    if not near:
        return 'not_redetected', f'no {LEDGER} row of window {row[1]} within {h:g} arcmin' + (
            f' but {others} of other detections, which the new catalog or a record holds' if others else '')
    best = min((t[0], t[1]) for t in near)
    tied = [t for t in near if (t[0], t[1]) == best]
    got = [_ledger_class(t[1], t[2]) for t in tied]
    if len({r for r, _ in got}) > 1:       # the review of PR 295, 2026-12-22: a tie never picks the reason
        raise Refusal(f'served_removals_approved: {len(tied)} {LEDGER} rows of window {row[1]} ({led}) tie as the record of '
                      f'the served row at ({row[4]}, {row[5]}) (S/N difference {best[0]:g}, {best[1]:.2f} arcmin) and give '
                      f'different reasons: ' + '; '.join(f'{r} ({w})' for r, w in got) + ' - its reason cannot be read')
    return got[0]


def _ledger_class(d, g):
    """(rule, detail) of the vetoed gate-ledger row ``g`` at ``d`` arcmin from the served row."""
    v, role = g.get('veto_reason') or '', (g.get('size_role') or '').split(':')[0]
    what = f'{LEDGER} row at {d:.2f} arcmin, S/N {g["snr"]}'
    if role == 'gate' and v in ENVELOPE_VETOES:
        return 'envelope', f'{what}: {v} (size verdict {g.get("size_verdict", "")})'
    if v == 'row-line':
        return 'row_line', f'{what}: row-line'
    if v in MEASUREMENT_VETOES:
        return f'measurement/{v}', f'{what}: {v}'
    return 'search_veto', f'{what}: {v or "(no veto named)"}'


def removal_reasons(lost, served, run, radius, evidence=None, dropped=None, served_run=None, pixels=0.0, floor=None, new=None):
    """{served cand_id: (cause, detail)} of the rows ``lost`` (served cand_ids; ``served``: catalog_rows of the served
    run ``served_run``) - the records of the version ``run`` and of its inputs (Evidence), in the module's order; a record
    is near a row as _near (``pixels`` on the band's grid). ``dropped`` (a dict, when given) receives {served cand_id: the
    cand_id of its deep_omission_dropped.csv row} of the 'deep_omission' reasons. ``floor``: the mask's elevation floor
    (deg; catalog_sublst.ELEV_FLOOR_DEG). ``new``: catalog_rows(run), read when not given."""
    if floor is None:
        from exopipe.phase3.config import CFG
        floor = float(CFG.catalog_sublst.ELEV_FLOOR_DEG)
    rec, out = _Records(run, evidence or Evidence(), served_run, new), {}
    for c in sorted(lost):
        row = served.get(c)
        if row is None:                 # a selected_all.csv row the served master_catalog.csv lacks: no position
            out[c] = ('unexplained', 'not in the served master_catalog.csv: no position to look a record up by')
            continue
        L, w, band, S = row[:4]
        h = radius[band]
        pix = rec.ev.grid(L, band) if pixels > 0 else None
        job = rec.job(L, band, S)
        near = _ledger_near(row, job[0], job[1], h, pix, pixels) if job and (w, S) not in job[2] else []
        passed = _lost_pass(near, rec.held(row[:4]), h) if near else None
        if passed:
            out[c] = ('unexplained', f'{LEDGER} row at {passed[0]:.2f} arcmin, S/N {passed[1]["snr"]} passes the search; neither the new '
                                     'catalog nor a record of a later step holds it')
            continue
        hit = next(filter(None, (_nearest(row, rec.catalog_step(L, name).get(row[:4], ()), h, pix, pixels)
                                 for name, _why in CATALOG_RECORDS)), None)
        if hit:
            out[c] = (rec.vetoed_by[hit[1]], f'{hit[1]} at {hit[0]:.2f} arcmin')
            continue
        hit = _nearest(row, rec.floor_records(L).get(row[:4], ()), h, pix, pixels)
        if hit:
            out[c] = (sun_limits.RULE if ': twilight: Sun ' in hit[1] else 'elevation', f'{hit[1]} at {hit[0]:.2f} arcmin')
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
            out[c] = (rec.vetoed_by[hit[1]], f'{hit[1]} at {hit[0]:.2f} arcmin')
            continue
        if job is None:
            out[c] = ('unexplained', f'no search job with a gate ledger at {rec.ev.search_job(L, band, S)}')
            continue
        if (w, S) in job[2]:
            out[c] = ('search_tier', job[2][(w, S)])
            continue
        out[c] = _ledger_reason(row, job[0], near, h)
    return out


def why_left(served_run, run, S, cands, evidence=None, radius=None):
    """{cand_id: 'cause - its record'}: why no page of the version ``run`` shows the served detections ``cands`` of Stokes ``S`` (causes) -
    for a label "real" whose detections all left (serve.journals)."""
    rows, nrows = catalog_rows(served_run), catalog_rows(run)
    cells = {rows[c][:4] for c in cands if c in rows}
    served, new = (SR.read_state(r, layout=LAYOUT) for r in (served_run, run))
    m, cause = matched(served, new, *({c: r for c, r in x.items() if r[:4] in cells} for x in (rows, nrows)), radius, evidence, cands)
    return {c: '%s - %s' % cause(S, S, rows[c][2] if c in rows else '', c) for c in cands}


def matched(served, new, rows, nrows, radius=None, evidence=None, only=None):
    """(match's answer, the ``cause`` of served_removals.judge) for the version ``new`` against ``served`` (read_state), whose catalogs are
    ``nrows`` and ``rows`` (catalog_rows); the causes are those of the module text. ``only``: the detections that are asked about
    (default: each that leaves the catalog); the records are read when the first is."""
    from exopipe.phase3.lib.serve import queues
    from exopipe.phase3.lib.serve.exclusion_gate import fresh_exclusions
    rad, ev, px, run, once = radii(radius), evidence or Evidence(), match_pixels(), new['run'], functools.lru_cache(None)
    m = match(rows, nrows, rad, ev.grid, px)
    new = translate(new, m['map'])
    name, tests, here = {s: n for n, s in m['map'].items()}, SR.SinglesTests(run), new['rows']['master_catalog.csv']
    ex = once(lambda: fresh_exclusions('sublst'))
    pages = once(lambda: (SR.Pages(served, LAYOUT, served=True), SR.Pages(new, LAYOUT)))
    multiples = once(lambda S: set().union(*(queues.sublst_multiples(run, f'{S}_{t}') for t in ('sb', 'wb'))))

    def excluded(c):
        return c in rows and ex().is_excluded(rows[c][0], rows[c][2], rows[c][1])

    @once
    def gone():
        dropped, om = {}, BuildOmission(run)
        lost = [c for c in (rows if only is None else only) if c not in here and not excluded(c)]
        why = removal_reasons(lost, rows, run, rad, ev, dropped=dropped, served_run=served['run'], pixels=px, new=nrows)
        for c in [c for c in why if why[c][0] == 'deep_omission']:
            ok, w = om.omitted(dropped.get(c))
            why[c] = why[c] if ok else (SR.UNEXPLAINED, f'{why[c][1]}, but {w}')
        return why

    def cause(page, S, band, c):
        if c not in here:
            return ('exclusion', f'{rows[c][0]} {rows[c][2]} {rows[c][1]} is excluded now') if excluded(c) else gone().get(
                c, (SR.UNEXPLAINED, 'not in the served master_catalog.csv: no position to look a record up by'))
        was, now = pages()
        if page == S or (S, band, c) not in now.by:
            what, why, ok = tests.named(S, name[c])
            return what if ok else SR.UNEXPLAINED, f'in the new catalog as {name[c]}, on no page: {why}'

        def windows(dets):
            return len({queues.window_of(d.replace(NEW, '')) for _band, d in dets})
        if (any(windows(now.rows[(S, row)]) > 1 for row in now.by[(S, band, c)])
                or any((sid, band) in multiples(S) for sid in now.names[(S, band, c)])):
            return SR.UNEXPLAINED, 'its source on the main page is a multiple, which the multiples page does not show'
        rest = {d for row in was.by[(page, band, c)] for d in was.rows[(page, row)] if (S, *d) in now.by}
        return ('grouping' if windows(rest) > 1 else 'two-window rule',
                f'on the main page as {name[c]}, whose former row has {windows(rest)} 10-minute windows there')
    return m, cause


# ---- the version's deep-omission record: the cause 'deep_omission' (here) and the KEEP verdicts of served_view.tier_rules ---
OMISSION_TABLE = 'deep_omission.csv'            # the build's copy of the decision table the merge's drop loaded
OMISSION_SUMMARY = 'deep_omission_summary.txt'  # its line 'decision table: <path>; ...' (sublst_deep_omission_drop.finish)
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


def judged(served, run, approved, radius=None, evidence=None):
    """(served_removals.judge's answer on the version ``run`` against ``served``, further lines of the report); an ambiguous match is a
    fault: it would be a guess."""
    from exopipe.phase3.lib.serve import page_labels
    rows, new = catalog_rows(served['run']), SR.read_state(run, layout=LAYOUT)
    m, cause = matched(served, new, rows, catalog_rows(run), radius, evidence)
    got = SR.judge(served, translate(new, m['map']), cause, RULES, approved, page_labels.labels(served['run']), LAYOUT)
    twice = [f'  {s}: more than one new row within the match radius: {", ".join(ns)}' for s, ns in m['ambiguous']]
    return got._replace(faults=twice + got.faults), describe_match(m) + describe_left_out(run, rows)


def describe_left_out(run, served):
    """[report line] of the nights the 10-minute switch left out of the version's grouping (LEFT_OUT): each by name with
    its detections, absent from the version; those served now (``served``: catalog_rows) are lost, judged as such."""
    p = os.path.join(run, LEFT_OUT)
    if not os.path.isfile(p):
        return []
    nights = {}
    for r in SR._rows(p, ('lst', 'night', 'cand_id')):
        nights.setdefault(f'{r["lst"]} {r["night"]}', []).extend([r['cand_id']] if r['cand_id'] else [])
    return [f'absent: the night {k}, left out of the grouping by the 10-minute switch until the first audit: {len(ids)} detection(s) '
            f'({", ".join(ids) or "none"}), {sum(c in served for c in ids)} served now' for k, ids in sorted(nights.items())]


def describe_match(m):
    """[report line] of match: the counts, and each pair that the second pass did not admit."""
    return [f'matched: {len(m["map"])} new rows to served rows; {len(m["renamed"])} renamed, {len(m["moved"])} moved more than 0.1 arcmin, '
            f'{len(m.get("widened", ()))} by the second pass (catalog position or pixels), {len(m["ambiguous"])} ambiguous'] + [
                f'  second pass NOT admitted: served {s} - new {n} ({why})' for s, n, why in m.get('refused_pixels', ())]


def gate(U, served_run, entries, label=LABEL, radius=None, evidence=None):
    """The seal check (name 'served_removals_approved') of the 10-minute switch, as served_removals.gate."""
    def check(run):
        approved, st = SR.approvals(entries, label), SR.served_state(U, served_run, layout=LAYOUT)
        if st is None:
            return True, f'{U} does not exist: a first publish, nothing served can disappear'
        got, more = judged(st, run, approved, radius, evidence)
        check.lines, check.record = got.lines + more, got.record
        return SR.answer(got, run, served_run, more)
    check.lines, check.record = [], {}
    return check


def describe(U, served_run, run, entries, label=LABEL, radius=None, evidence=None):
    """The dry form for the built (unplaced) version ``run``: served_removals.dry_form."""
    st = SR.served_state(U, served_run, layout=LAYOUT)
    if st is None:
        return [f'served removals: {U} does not exist - a first publish, nothing served can disappear']
    return SR.dry_form(*judged(st, run, SR.approvals(entries, label), radius, evidence), served_run)
