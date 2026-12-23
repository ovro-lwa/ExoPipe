"""Content tests of the sub-LST catalogue chain (catalog --tier sublst), registered with core/validate.

Tier-unique classes: catalog_preflight (also the snapshot tier's), tier_rule_removals, window_tie, conform_inputs,
leak_veto_table, rejected_record, compare_copy, staged_rebuild, placed_build, table_filter, detection_record. Sub-LST checks of SHARED classes (whose generic tests are the catalog-deep unit's,
lib/catalog/tests.py) are registered under the shared class name with a 'sublst_' test name and apply only to a sub-LST
product (ctx tier='sublst', or the catalogue's cadence column '10min'); on any other product they pass with value 'n/a':
conformant_catalog (TABLE-NOTES), fitted_catalog (F3 and the blanked deep systematic), selection (split partition, SNR,
subset), source_catalog (one Stokes, unique ids, members, RA range), localization_table (M12, err >= err_raw, S-G19),
merged_record (no row on an excluded epoch), frame_table (keys, DATE-OBS < DATE-END).

Every test reads the file's CONTENT (rows, columns, recomputed rules) and returns (passed, value, detail). Imports are
inside the tests (core/validate imports this module to discover them).
"""
import concurrent.futures
import csv
import glob
import math
import os

from exopipe.phase3.core.validate import content_test

csv.field_size_limit(10 ** 9)
_NA = (True, 'n/a', 'not a sub-LST product')
STATUSES_OK = ('tied', 'untied-few', 'untied-inconsistent')


def _rows(path):
    with open(path, newline='') as f:
        rd = csv.DictReader(f)
        return rd.fieldnames or [], list(rd)


def _list_rows(path):
    """(header, rows as lists): for a CSV that repeats column names (master_catalog.csv after the fit)."""
    with open(path, newline='') as f:
        rd = csv.reader(f)
        return next(rd, []), list(rd)


def _float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _run_dir(path):
    """The catalogue directory holding master_catalog.csv for a product path (the file's dir or an ancestor, 3 levels)."""
    d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    for _ in range(3):
        if os.path.exists(os.path.join(d, 'master_catalog.csv')):
            return d
        d = os.path.dirname(d)
    return None


def _is_sublst(path, ctx):
    t = ctx.get('tier')
    if t:
        return t == 'sublst'
    u = ctx.get('run_dir') or _run_dir(path)
    if not u:
        return False
    try:
        with open(os.path.join(u, 'master_catalog.csv'), newline='') as f:
            r = next(csv.DictReader(f), None)
        return bool(r) and (r.get('cadence') or '') == '10min'
    except OSError:
        return False


def _legacy(name):
    import sys
    from exopipe.phase3.config import CFG
    for r in CFG.site.LEGACY_CODE_ROOTS:
        if os.path.basename(r.rstrip('/')) == name:
            if r not in sys.path:
                sys.path.append(r)
            return r
    raise RuntimeError(f'no legacy code root {name!r} in the site file')


# ---------------------------------------------------------------------------------------------------------------------
# tier-unique classes
# ---------------------------------------------------------------------------------------------------------------------

@content_test('catalog_preflight')
def preflight_report(path, **ctx):
    """The preflight report of a catalog tier run: a plan with lines, and no [lit] binding that differs from config."""
    import json
    rep = json.load(open(path))
    plan = rep.get('plan') or []
    mism = [b['key'] for b in rep.get('binding') or [] if b.get('status') == 'MISMATCH']
    if not plan:
        return False, 0, 'empty plan'
    if mism:
        return False, len(mism), f'binding mismatches: {mism[:5]}'
    nb = len(rep.get('binding') or [])
    return True, len(plan), f'{len(plan)} plan lines, {nb} bindings checked, 0 mismatches'


@content_test('tier_rule_removals')
def tier_rules_recomputed(path, **ctx):
    """Tier rules 3/4 and the 10-minute elevation floor recomputed with the in-place functions: every removed row satisfies
    its rule (and carries it), no kept row of master_catalog.csv satisfies any - tier rule 3 as tier_sublst.rule3 applies
    it: a refused cell the deep omission's pinned table keeps is not removed, and every row of master_catalog_deepsearch_
    kept.csv is such a row, accounted for EXACTLY ONCE in master_catalog.csv or in one removal list of a rule the stage
    applies after tier rule 3 (tier_sublst.RULE3_AFTER: tier rule 4, the elevation floor; a list not written counts as
    empty), and never in master_catalog_deepsearch_refused.csv - the stage's own outputs, as written (kept rows at their
    PEAK position when fitted positions were added later). The floor at the FITTED positions (exopipe_ops 24d2b39): every row of
    master_catalog_elevation_floor_fitted.csv lies below the floor at its fitted position, with that elevation written. The
    2024-12-28 ghost-track gate (exopipe_ops d1616d6): every row of master_catalog_ghost_removed.csv is of a GHOST_DATES night,
    within its gate radius and absent from master_catalog.csv beside it, and the gate run again on that master_catalog.csv
    removes nothing. ctx asrun: the kept list is judged after the conformance, which removes rows of master_catalog.csv: against
    the catalog as tier rules left it, master_catalog_asrun.csv (lib/catalog/place_staged.build_problems)."""
    import numpy as np
    clv, ops = _legacy('clv15'), _legacy('exopipe_ops')
    import phase3_tier_rules as TR
    import gate_inputs as G
    base = os.path.basename(path)
    hdr, rows = _rows(path)
    floor = G.TENMIN_ELEV_FLOOR_DEG
    from exopipe.phase3.lib.catalog.tier_sublst import RULE3_AFTER, RULE3_KEPT, keep_table, rule3   # tier rule 3 with
    kt = None                                                                                       # the deep omission's
                                                                                                    # KEEP (one rule)

    def r3(r):
        nonlocal kt
        kt = kt or keep_table()
        return rule3(TR, kt, r['lst'], r['date'][:10], r['band'], r['stokes'])
    if base == 'master_catalog_deepsearch_refused.csv':
        bad = [r['cand_id'] for r in rows if not r.get('deep_search_gate') or (lambda v: not v[0] or v[1])(r3(r))]
        return not bad, len(rows), f'{len(rows)} removed by tier rule 3, {len(bad)} not satisfying it (refused, not ' \
                                   f'kept by the deep omission)' + (f' e.g. {bad[:3]}' if bad else '') + (
            f'; table {kt.ref()}' if kt else '')
    if base == RULE3_KEPT:
        import collections
        d = os.path.dirname(os.path.abspath(path))
        main = 'master_catalog_asrun.csv' if ctx.get('asrun') else 'master_catalog.csv'
        where = (main,) + tuple(RULE3_AFTER)                          # a kept row is in exactly one of these
        seen, absent = {}, []
        for name in where + ('master_catalog_deepsearch_refused.csv',):
            p = os.path.join(d, name)
            if name != main and not os.path.exists(p):
                absent.append(name)                                    # a rule's list not written: no row of it
                seen[name] = collections.Counter()
                continue
            seen[name] = collections.Counter(r['cand_id'] for r in _rows(p)[1])
        ids = [r['cand_id'] for r in rows]
        per = {name: sum(seen[name][i] for i in ids) for name in where}
        n_at = {i: sum(seen[name][i] for name in where) for i in ids}
        none = [i for i in ids if n_at[i] == 0]
        many = [i for i in ids if n_at[i] > 1]
        refd = [i for i in ids if seen['master_catalog_deepsearch_refused.csv'][i]]
        dup = [i for i, n in collections.Counter(ids).items() if n > 1]
        notk = [r['cand_id'] for r in rows if (lambda v: not (v[0] and v[1]))(r3(r))]
        bad = none + many + refd + dup + notk
        return not bad, len(rows), (
            f'{len(rows)} of refused cells kept by the deep omission: ' + ', '.join(f'{per[n]} in {n}' for n in where) +
            f'; {len(none)} in none of them' + (f' e.g. {none[:3]}' if none else '') +
            f', {len(many)} in two or more' + (f' e.g. {many[:3]}' if many else '') +
            f', {len(refd)} also in master_catalog_deepsearch_refused.csv' + (f' e.g. {refd[:3]}' if refd else '') +
            f', {len(dup)} listed twice in the kept record' + (f' e.g. {dup[:3]}' if dup else '') +
            f', {len(notk)} not refused or not kept' + (f' e.g. {notk[:3]}' if notk else '') +
            (f' (not written: {", ".join(absent)})' if absent else '') + (f'; table {kt.ref()}' if kt else ''))
    if base == 'master_catalog_fluxscale_refused.csv':
        bad = [r['cand_id'] for r in rows if not r.get('flux_scale_rule')
               or not TR.flux_scale_failed(r['lst'], r['date'][:10], r['band'])]
        return not bad, len(rows), f'{len(rows)} removed by tier rule 4, {len(bad)} not satisfying it' + (
            f' e.g. {bad[:3]}' if bad else '')
    from exopipe.phase3.lib.catalog.tier_sublst import window_exact_elevations as WE   # the floor's own elevation (exact,
    if base == 'master_catalog_elevation_floor.csv':                                       # the window's own mid-time)
        bad = []
        els = WE(ops, [(r['lst'], r['date'], r['band'], r['stokes'], r['ra'], r['dec']) for r in rows])[0]
        for r, e in zip(rows, els):
            e = float(e)
            if not (np.isfinite(e) and e < floor) or abs(round(e, 2) - float(r['window_elevation_deg'])) > 0.011:
                bad.append(r['cand_id'])
        return not bad, len(rows), f'{len(rows)} removed below {floor} deg, {len(bad)} not below it / wrong value' + (
            f' e.g. {bad[:3]}' if bad else '')
    if base == 'master_catalog_elevation_floor_fitted.csv':
        lhdr, lrows = _list_rows(path)          # the catalogue repeats column names after the fit: last occurrence, as the stage
        ix = {c: i for i, c in enumerate(lhdr)}
        bad = []
        els = WE(ops, [(r[ix['lst']], r[ix['date']], r[ix['band']], r[ix['stokes']], r[ix['ra']], r[ix['dec']])
                       for r in lrows])[0]
        for r, e in zip(lrows, els):
            e = float(e)
            if not (np.isfinite(e) and e < floor) or r[ix['window_elevation_deg']] != '%.2f' % e:
                bad.append(r[ix['cand_id']])
        return not bad, len(lrows), f'{len(lrows)} removed below {floor} deg at their fitted positions, {len(bad)} not ' \
                                    f'below it / wrong value' + (f' e.g. {bad[:3]}' if bad else '')
    if base == 'master_catalog_ghost_removed.csv':
        _legacy('clv15')
        import phase3_snapshot_chain as CH
        lhdr, lrows = _list_rows(os.path.join(os.path.dirname(os.path.abspath(path)), 'master_catalog.csv'))
        kept = [dict(zip(lhdr, r)) for r in lrows]          # last occurrence of a repeated column, as the stage
        ids = {r['cand_id'] for r in kept}
        bad = [r['cand_id'] for r in rows if r['ts'].partition('T')[0] not in CH.GHOST_DATES or r['cand_id'] in ids
               or not float(r['offset_arcmin']) <= float(r['radius_arcmin'])]
        again = G.ghost_gate_tenmin(kept)[1]
        return not bad and not again, len(rows), (
            f'{len(rows)} removed on a 2024-12-28 ghost track, {len(bad)} not on a ghost night, beyond the radius or still in '
            f'master_catalog.csv' + (f' e.g. {bad[:3]}' if bad else '') + f'; the gate again on master_catalog.csv beside it '
            f'removes {len(again)}' + (f' e.g. {[r["cand_id"] for r in again[:3]]}' if again else ''))
    if base == 'master_catalog.csv':
        if not _is_sublst(path, ctx):
            return _NA
        b3 = b4 = be = 0
        ex = []
        rac, decc = ('peak_ra', 'peak_dec') if 'peak_ra' in hdr else ('ra', 'dec')
        els = WE(ops, [(r['lst'], r['date'], r['band'], r['stokes'], r[rac], r[decc]) for r in rows])[0]
        for r, e in zip(rows, els):
            g, k, _note = r3(r)
            if g and not k:
                b3 += 1
                ex.append(r['cand_id'])
            if TR.flux_scale_failed(r['lst'], r['date'][:10], r['band']):
                b4 += 1
                ex.append(r['cand_id'])
            e = float(e)
            if not (np.isfinite(e) and e >= floor):
                be += 1
                ex.append(r['cand_id'])
        ok = not (b3 or b4 or be)
        return ok, len(rows), (f'{len(rows)} kept rows: {b3} deep-search refused (not kept by the deep omission), {b4} '
                               f'failed flux scale, {be} below '
                               f'{floor} deg at {rac}/{decc}' + (f' e.g. {ex[:3]}' if ex else ''))
    return True, len(rows), f'{base}: not a tier-rule file ({len(rows)} rows)'


@content_test('window_tie')
def window_tie_rows(path, **ctx):
    """pertie_detections.csv: one row per cand_id, every row a finite positive systematic with its source and a known tie
    status; every selected detection (selected_[IV]_[sw]b.csv beside the pertie dir) has its row (coverage, T1)."""
    hdr, rows = _rows(path)
    if os.path.basename(path) != 'pertie_detections.csv':
        return bool(hdr), len(rows), f'{len(rows)} rows, {len(hdr)} columns'
    need = ('cand_id', 'tie_status', 'sys_arcmin', 'sys_source')
    miss = [c for c in need if c not in hdr]
    if miss:
        return False, len(rows), f'missing columns {miss}'
    ids = [r['cand_id'] for r in rows]
    dup = len(ids) - len(set(ids))
    badsys = [r['cand_id'] for r in rows if not ((_float(r['sys_arcmin']) or 0) > 0 and r['sys_source'])]
    badst = sorted({r['tie_status'] for r in rows} - set(STATUSES_OK))
    u = ctx.get('selected_dir') or os.path.dirname(os.path.dirname(os.path.abspath(path)))
    sel = set()
    for f in glob.glob(os.path.join(u, 'selected_[IV]_[sw]b.csv')):
        sel |= {r['cand_id'] for r in _rows(f)[1]}
    nocov = sorted(sel - set(ids))
    ok = not (dup or badsys or badst or nocov)
    return ok, len(rows), (f'{len(rows)} rows, {dup} duplicate cand_ids, {len(badsys)} without a positive systematic, '
                           f'unknown statuses {badst}, {len(nocov)} of {len(sel)} selected without a row'
                           + (f' e.g. {nocov[:3]}' if nocov else ''))


@content_test('conform_inputs')
def conform_inputs_verify(path, **ctx):
    """pertie/conform_inputs/ (lib/catalog/conform_inputs.py): the two window-tie tables the conformance read and their
    SHA256SUMS, each present and non-empty, every listed file with its listed sha256."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    why = CI.verify(path)
    sums = CI.sums(path)
    return not why, len(sums), why or f'{len(sums)} files verify against {CI.SUMS} ({", ".join(sorted(sums))})'


@content_test('table_filter')
def table_filter_rows(path, **ctx):
    """table_filter.csv (make_table_filter_tenmin.py; '#' comment lines skipped): the TABLE-FILTER test of sublst_catalogs.sh
    :333-345 - one row per master_catalog.csv row beside it, same cand_id order, no row 'n/a' in complete_table or
    today_table. Value: the rows today's parents remove (non-zero = the pulsar step read another window tie than the
    conformance did; recorded, not refused, as production)."""
    with open(path, newline='') as f:
        tf = list(csv.DictReader(ln for ln in f if not ln.startswith('#')))
    mc = os.path.join(os.path.dirname(os.path.abspath(path)), 'master_catalog.csv')
    with open(mc, newline='') as f:
        rd = csv.reader(f)
        h = next(rd)
        ids = [r[h.index('cand_id')] for r in rd if r]
    same = [r.get('cand_id') for r in tf] == ids
    na = sum(r.get('complete_table') == 'n/a' or r.get('today_table') == 'n/a' for r in tf)
    rm = sum(r.get('today_table') == 'remove' for r in tf)
    return same and na == 0, rm, (f'{len(tf)} rows for {len(ids)} master_catalog.csv rows (same order: {same}); not evaluated '
                                  f'{na}; today\'s parents remove {rm} conformant rows')


@content_test('detection_record')
def detection_record_summary(path, **ctx):
    """detection_record_10min_summary.json (tenmin_detection_record.py): its own content tests passed (status PASS) and the
    record file beside it exists."""
    import json
    with open(path) as f:
        j = json.load(f)
    gz = os.path.join(os.path.dirname(os.path.abspath(path)), 'detection_record_10min.csv.gz')
    st = j.get('status')
    return st == 'PASS' and os.path.isfile(gz), j.get('rows'), f"status {st}; {gz}{'' if os.path.isfile(gz) else ' MISSING'}"


@content_test('leak_veto_table')
def leak_veto_rows(path, **ctx):
    """leakveto_<L>_<band>_<S>.csv: veto in {'', elevation, leak-envelope}; an elevation veto only on the affected side below
    the elevation floor with the Master at or above the row's Master floor, and every clear case (affected side, elevation <
    floor - 0.1, Master >= the Master floor + 0.001) vetoed; rows = the conformant candidates of that (LST, band, Stokes) in
    master_catalog.csv (when the run dir is beside it).
    THE MASTER FLOOR (exopipe_ops 7119fad, R-REFACTOR-20261104-LEAKVETO-FLOOR-RESTORE-ONLY): the ruled 0.5 Jy (MASTER_MIN_JY) on
    the deep flux scale of the row's own window, restore-only - master_floor_jy = max(MASTER_MIN_JY, MASTER_MIN_JY x
    window_flux_factor), F = B / FLUXDC of the window (1 without FLUXBAKE); a row whose floor is not that, or lies below
    MASTER_MIN_JY, fails. A table written before 7119fad (no such columns) is read with the floor MASTER_MIN_JY."""
    from exopipe.phase3.config import CFG
    v = CFG.catalog_sublst_veto
    hdr, rows = _rows(path)
    if not rows:
        return False, 0, 'empty veto table (the module writes one only for a pair with kept candidates)'
    lst, band, st = rows[0]['lst'], rows[0]['band'], rows[0]['stokes']
    badv = [r['cand_id'] for r in rows if r['veto'] not in ('', 'elevation', 'leak-envelope')]
    scaled = 'master_floor_jy' in hdr or 'window_flux_factor' in hdr
    bade, miss, badf = [], [], []
    for r in rows:
        el, mj, aff = _float(r['elevation_deg']), _float(r['master_jy']), r['affected_side'] in ('1', 'True')
        floor = v.MASTER_MIN_JY
        if scaled:
            fw, fl = _float(r.get('window_flux_factor')), _float(r.get('master_floor_jy'))
            if fw is None or fl is None or not fw > 0 or fl < v.MASTER_MIN_JY - 0.0005 or \
                    abs(fl - max(v.MASTER_MIN_JY, v.MASTER_MIN_JY * fw)) > 0.0015:
                badf.append(r['cand_id'])
                continue
            floor = fl
        if r['veto'] == 'elevation' and not (aff and el is not None and el <= v.ELEV_FLOOR_DEG + 0.05 and mj is not None
                                             and mj >= floor - 0.001):
            bade.append(r['cand_id'])
        if aff and el is not None and el < v.ELEV_FLOOR_DEG - 0.1 and mj is not None and mj >= floor + 0.001 \
                and r['veto'] != 'elevation':
            miss.append(r['cand_id'])
    other = [r['cand_id'] for r in rows if (r['lst'], r['band'], r['stokes']) != (lst, band, st)]
    u = ctx.get('run_dir') or _run_dir(path)
    nset = ''
    if u:
        want = {r['cand_id'] for r in _rows(os.path.join(u, 'master_catalog.csv'))[1]
                if (r['lst'], r['band'], r['stokes']) == (lst, band, st)}
        got = {r['cand_id'] for r in rows}
        if want != got:
            nset = f'; rows {len(got)} != conformant candidates {len(want)} ({len(want - got)} missing, {len(got - want)} extra)'
    ok = not (badv or bade or miss or other or nset or badf)
    return ok, len(rows), (f'{lst} {band} {st}: {len(rows)} rows, {sum(1 for r in rows if r["veto"])} vetoed; '
                           f'{len(badv)} unknown veto, {len(bade)} elevation vetoes off the rule, {len(miss)} clear cases not '
                           f'vetoed, {len(other)} rows of another pair{nset}'
                           + (f'; {len(badf)} rows whose Master floor is not max({v.MASTER_MIN_JY}, {v.MASTER_MIN_JY} x '
                              f'window_flux_factor) (e.g. {badf[:3]})' if badf else '')
                           + ('' if scaled else f' (a table before 7119fad: the floor {v.MASTER_MIN_JY} Jy)'))


@content_test('rejected_record')
def rejected_record_consistent(path, **ctx):
    """rejected.csv (+ rejected_index.npz, detection_ts.csv beside it): every rejected row has a frame time; no served
    cand_id (master_catalog.csv) is rejected; the index has one entry per row and its byte offsets point at each row;
    every served detection has a detection_ts row."""
    import numpy as np
    d = os.path.dirname(os.path.abspath(path))
    hdr, rows = _rows(path)
    nots = [r['cand_id'] for r in rows if not r.get('ts')]
    served = {r['cand_id'] for r in _rows(os.path.join(d, 'master_catalog.csv'))[1]} \
        if os.path.exists(os.path.join(d, 'master_catalog.csv')) else set()
    leak = sorted(served & {r['cand_id'] for r in rows})
    idx = os.path.join(d, 'rejected_index.npz')
    bad_idx = ''
    if not os.path.exists(idx):
        bad_idx = 'no rejected_index.npz'
    else:
        z = np.load(idx)
        if len(z['ra']) != len(rows) or len(z['offset']) != len(rows):
            bad_idx = f'index holds {len(z["ra"])} entries for {len(rows)} rows'
        else:
            with open(path, 'rb') as f:
                step = max(1, len(rows) // 50)
                for i in range(0, len(rows), step):
                    f.seek(int(z['offset'][i]))
                    line = f.readline().decode('utf-8', 'replace')
                    if rows[i]['cand_id'] not in line:
                        bad_idx = f'offset of row {i} does not point at it'
                        break
    dts = os.path.join(d, 'detection_ts.csv')
    nodts = sorted(served - {r['cand_id'] for r in _rows(dts)[1]}) if os.path.exists(dts) else sorted(served)
    ok = not (nots or leak or bad_idx or nodts)
    return ok, len(rows), (f'{len(rows)} rejected rows: {len(nots)} without a frame time, {len(leak)} served cand_ids '
                           f'rejected, index: {bad_idx or "ok"}, {len(nodts)} of {len(served)} served detections without '
                           f'detection_ts')


@content_test('compare_copy')
def compare_copy_equal(path, **ctx):
    """The compare copy (compare_<L>/new_<arm>/catalog): the window-tie tables whole (pertie_detections.csv non-empty); with
    ctx source=<catalogue dir>, every top-level CSV, every file under pertie/ (conform_inputs/ included), the per-detection
    record and the complete-parent verdicts (complete_parent/<LST>/ -> complete_parent/; sublst_catalog_chain.sh:50-57) of
    the source equal their copy (sha1)."""
    import hashlib

    def sha(p):
        h = hashlib.sha1()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        return h.hexdigest()
    pd = os.path.join(path, 'pertie', 'pertie_detections.csv')
    if not (os.path.exists(pd) and os.path.getsize(pd) > 0):
        return False, 0, 'pertie/pertie_detections.csv missing or empty in the copy'
    src = ctx.get('source')
    if not src:
        n = len(glob.glob(os.path.join(path, '*.csv')))
        return n > 0, n, f'{n} top-level CSVs, window-tie tables present (no source given: equality not checked)'
    pairs = [(p, os.path.join(path, os.path.relpath(p, src))) for p in sorted(glob.glob(os.path.join(src, '*.csv')))]
    for dp, _, fs in sorted(os.walk(os.path.join(src, 'pertie'))):
        pairs += [(os.path.join(dp, f), os.path.join(path, os.path.relpath(os.path.join(dp, f), src))) for f in sorted(fs)]
    pairs += [(p, os.path.join(path, os.path.basename(p))) for p in sorted(glob.glob(os.path.join(src, 'detection_record_10min*')))]
    pairs += [(p, os.path.join(path, 'complete_parent', os.path.basename(p)))
              for p in sorted(glob.glob(os.path.join(src, 'complete_parent', '*', '*')))
              if os.path.basename(p) in ('cells.csv', 'complete_parent_rows.csv', 'provenance.json')]
    diff, n = [], 0
    for p, q in pairs:
        n += 1
        if not os.path.exists(q) or sha(p) != sha(q):
            diff.append(os.path.relpath(p, src))
    return not diff, n, f'{n} files compared with {src}: {len(diff)} differ or missing' + (f' e.g. {diff[:3]}' if diff else '')


# The 10-minute switch's staged builds are the EXPECTED RESULT of the production rebuild (docs/specs/tenmin_switch.md).
# What may differ between two builds of one LST from the same inputs and code - {file: {column: rule}}, 'path' (each path's
# last name is compared, the directories above it are where the build ran) or 'time' (not compared):
STAGED_COLS = {'merge_provenance.csv': {'attempt_dir': 'path', 'merged_utc': 'time'},
               'refusals_provenance.csv': {'source_attempts': 'path'},
               'fit_positions_record.csv': {'frame': 'path', 'cutout': 'path'},
               'pertie/pertie_frame_fits.csv': {'image': 'path'}}
# Written cumulatively: production's window-tie script keeps the rows of every earlier run in the directory, keyed by the
# image's path in that run's own scratch directory (sublst_pertie.py), so a stage run twice holds the same fits twice.
# Compared as the SET of its rows, under the rules above. {file: the columns that name a fit}: rows of one file with the same
# names must hold the same values in every other column (coordinator, 2026-12-22), else the comparison fails:
STAGED_SETS = {'pertie/pertie_frame_fits.csv': ('image', 'ref_ra', 'ref_dec')}
STAGED_KEYS = {'fit_positions_summary.json': {'catalogue': 'path', 'out': 'path', 'seconds': 'time'}}
STAGED_LOGS = ('catalogs.log', 'leakveto.err', 'pertie/pertie.log')   # texts with a time or a path on most lines
STAGED_DIRS = ('_records', '_side')                                   # unit records, and a non-production build's side files


def _eight(fn, items):
    """[fn(x) for x in items], eight at a time: tens of thousands of small files, each some 30 ms from a cold local disk."""
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        return list(ex.map(fn, items))


def _staged_tree(root):
    """{relative path: 'link' | 'file'} of a catalog directory, STAGED_LOGS and STAGED_DIRS left out."""
    out = {}
    for dp, ds, fs in os.walk(root):
        rel = os.path.relpath(dp, root)
        if rel == '.':
            ds[:] = [d for d in ds if d not in STAGED_DIRS]
        for n in fs + [d for d in ds if os.path.islink(os.path.join(dp, d))]:
            r = os.path.normpath(os.path.join(rel, n))
            if r not in STAGED_LOGS:
                out[r] = 'link' if os.path.islink(os.path.join(dp, n)) else 'file'
    return out


def _staged_same(rel, a, b):
    """None when the two files agree under the rules of STAGED_COLS / STAGED_KEYS (every other file: byte for byte)."""
    import json
    import re

    def by_rule(rule, v):
        return '' if rule == 'time' else re.sub(r'/(?:[^/\s;|,]+/)*', '', str(v))
    if rel in STAGED_KEYS:
        da, db = (json.load(open(p)) for p in (a, b))
        for d in (da, db):
            d.update({k: by_rule(r, d[k]) for k, r in STAGED_KEYS[rel].items() if k in d})
        bad = sorted(k for k in set(da) | set(db) if k not in da or k not in db or da[k] != db[k])
        return f'key(s) {bad}' if bad else None
    if rel in STAGED_COLS:
        (ha, ra), (hb, rb) = _list_rows(a), _list_rows(b)
        if rel in STAGED_SETS and ha == hb:
            sa, sb = ({tuple(by_rule(STAGED_COLS[rel].get(c), v) if c in STAGED_COLS[rel] else v for c, v in zip(ha, x))
                       + tuple(x[len(ha):]) for x in rows} for rows in (ra, rb))
            if not set(STAGED_SETS[rel]) <= set(ha):
                return f'no column(s) {sorted(set(STAGED_SETS[rel]) - set(ha))}'
            key = [ha.index(c) for c in STAGED_SETS[rel]]
            for side, rows in (('staged', sa), ('rebuilt', sb)):
                seen = {}
                for x in sorted(rows):
                    k = tuple(x[i] for i in key)
                    if seen.setdefault(k, x) != x:
                        return f'the {side} build holds two fits of {k} with different values: {seen[k]} and {x}'
            only = sorted(sa - sb)[:1] + sorted(sb - sa)[:1]
            return (f'{len(sa - sb)} of {len(sa)} distinct rows only in the staged build, {len(sb - sa)} of {len(sb)} only in '
                    f'the rebuilt one, e.g. {only[0]}') if only else None
        if ha != hb or len(ra) != len(rb):
            return f'{len(ra)} rows of {len(ha)} columns against {len(rb)} rows of {len(hb)}'
        for i, (x, y) in enumerate(zip(ra, rb)):
            for c, p, q in zip(ha, x, y):
                r = STAGED_COLS[rel].get(c)
                if (by_rule(r, p) != by_rule(r, q)) if r else p != q:
                    return f'row {i + 1} column {c}: {p!r} against {q!r}'
            if len(x) != len(y):
                return f'row {i + 1}: {len(x)} fields against {len(y)}'
        return None
    with open(a, 'rb') as f, open(b, 'rb') as g:
        while True:
            x, y = f.read(1 << 20), g.read(1 << 20)
            if x != y:
                return f'bytes differ ({os.path.getsize(a)} against {os.path.getsize(b)} bytes)'
            if not x:
                return None


@content_test('staged_rebuild')
def staged_rebuild_equal(path, **ctx):
    """A rebuilt 10-minute catalog directory against the staged build of the same LST (ctx staged=<its directory>), both at
    the end of the stage veto: the same files and links under both, every file byte for byte the same except the columns
    and keys STAGED_COLS / STAGED_KEYS names (paths by their last name, times not compared) and the files of STAGED_SETS (their
    distinct rows, and no two rows of one fit with different values), every link's target the same last name. Not compared:
    STAGED_LOGS and STAGED_DIRS. A file under one directory only fails."""
    staged = ctx.get('staged')
    if not staged or not os.path.isfile(os.path.join(staged, 'master_catalog.csv')):
        return False, 0, f'no staged build to compare with (staged={staged!r} holds no master_catalog.csv)'
    if os.path.realpath(staged) == os.path.realpath(path):
        return False, 0, f'{path} is the staged build itself'
    a, b = _staged_tree(staged), _staged_tree(path)
    bad = [f'{r}: only in the {"staged" if r in a else "rebuilt"} directory' for r in sorted(set(a) ^ set(b))]
    both = sorted(set(a) & set(b))
    whys = _eight(lambda r: _staged_same(r, os.path.join(staged, r), os.path.join(path, r))
                  if a[r] == b[r] != 'link' else None, both)
    for r, why in zip(both, whys):
        p, q = os.path.join(staged, r), os.path.join(path, r)
        if a[r] != b[r]:
            bad.append(f'{r}: a {a[r]} in the staged build, a {b[r]} in the rebuilt one')
        elif a[r] == 'link':
            s, t = (os.path.basename(os.readlink(x).rstrip('/')) for x in (p, q))
            if s != t:
                bad.append(f'{r}: a link to {s} in the staged build, to {t} in the rebuilt one')
        elif why:
            bad.append(f'{r}: {why}')
    n = len(set(a) | set(b))
    return not bad, n, (f'{n} files and links compared with the staged build {staged}: {len(bad)} differ'
                        + (' - ' + '; '.join(bad[:6]) if bad else ''))


@content_test('placed_build')
def placed_build_as_listed(path, **ctx):
    """A staged build at its production place (lib/catalog/place_staged) against the manifest ``path`` of its placing: every
    file listed has the recorded sha256 and every link the recorded target, and the directories ctx ``dirs`` hold no file or
    link that is not listed."""
    from exopipe.phase3.lib.search.sublst_switch import read_csv, sha256_file
    from exopipe.phase3.lib.catalog.place_staged import listing
    rows, dirs = read_csv(path), ctx.get('dirs') or ()
    have = {os.path.join(d, rel) for d in dirs for rel, kind, _t in listing(d) if kind != 'dir'}
    listed = {r['path'] for r in rows}
    bad = [f'{p}: not in the manifest' for p in sorted(have - listed)]

    def as_placed(r):
        p = r['path']
        if r['how'] == 'link':
            return os.path.islink(p) and os.readlink(p) == r['target']
        return os.path.isfile(p) and not os.path.islink(p) and sha256_file(p) == r['sha256']
    bad += [f'{r["path"]}: not as placed' for r, ok in zip(rows, _eight(as_placed, rows)) if not ok]
    return bool(rows) and bool(have) and not bad, len(rows), (
        f'{len(rows)} files and links of the manifest, {len(have)} in the directories: {len(bad)} differ'
        + (' - ' + '; '.join(bad[:4]) if bad else ''))


# ---------------------------------------------------------------------------------------------------------------------
# sub-LST checks of shared classes
# ---------------------------------------------------------------------------------------------------------------------

@content_test('conformant_catalog', name='sublst_table_notes')
def sublst_table_notes(path, **ctx):
    """S-G13 (7042670, D11): every bright-parent table removal in master_catalog_removed.csv names its elevation band and
    the image-pixel metric (old 10min_* tables applied = failure)."""
    if not _is_sublst(path, ctx):
        return _NA
    from exopipe.phase3.lib.catalog.tier_sublst import table_notes
    rem = os.path.join(os.path.dirname(os.path.abspath(path)), 'master_catalog_removed.csv')
    if not os.path.exists(rem):
        return False, None, f'no {rem}'
    line, n, bad = table_notes(rem)
    return bad == 0, bad, line


@content_test('fitted_catalog', name='sublst_fitted_positions')
def sublst_fitted_positions(path, **ctx):
    """F3 on the written rows (sub-LST): pos_kind gaussian|template|peak on every row; ra/dec = pos_ra/pos_dec; the peak
    kept in peak_ra/peak_dec; finite positive statistical errors; the deep systematic blanked (pos_sys_arcsec,
    pos_err_maj/min_arcsec empty: error model A); every row at or above the 10-minute elevation floor at its FITTED position
    (exopipe_ops 24d2b39 - a catalogue fitted before it can fail here, as production's 06h did)."""
    if not _is_sublst(path, ctx):
        return _NA
    hdr, rows = _rows(path)
    if 'pos_kind' not in hdr:
        return False, len(rows), 'no pos_kind column: catalogued before fitted positions (70003ad)'
    kinds, bad = {}, []
    blank = [c for c in ('pos_sys_arcsec', 'pos_err_maj_arcsec', 'pos_err_min_arcsec') if c in hdr]
    for r in rows:
        k = r.get('pos_kind')
        kinds[k] = kinds.get(k, 0) + 1
        if k not in ('gaussian', 'template', 'peak') or r['ra'] != r['pos_ra'] or r['dec'] != r['pos_dec'] \
                or not r.get('peak_ra') or not r.get('peak_dec') \
                or not ((_float(r.get('pos_stat_maj_arcsec')) or 0) > 0 and (_float(r.get('pos_stat_min_arcsec')) or 0) > 0) \
                or any(r.get(c) for c in blank):
            bad.append(r['cand_id'])
    import numpy as np
    ops = _legacy('exopipe_ops')
    import gate_inputs as G
    from exopipe.phase3.lib.catalog.tier_sublst import window_exact_elevations as WE   # the floor's own elevation
    low = []
    els = WE(ops, [(r['lst'], r['date'], r['band'], r['stokes'], r['ra'], r['dec']) for r in rows])[0]
    for r, e in zip(rows, els):
        e = float(e)
        if not (np.isfinite(e) and e >= G.TENMIN_ELEV_FLOOR_DEG):
            low.append(r['cand_id'])
    return not bad and not low, len(rows), f'{len(rows)} rows {kinds}; {len(bad)} failing F3/blank' + (
        f' e.g. {bad[:3]}' if bad else '') + f'; {len(low)} below {G.TENMIN_ELEV_FLOOR_DEG} deg at the fitted position' + (
        f' e.g. {low[:3]}' if low else '')


@content_test('selection', name='sublst_selection')
def sublst_selection(path, **ctx):
    """selected_all.csv: |SNR| >= catalog_select.SNR_MIN, cand_ids a subset of master_catalog.csv, the split files partition
    it exactly ('MHz' in band = sb, the wideband groups = wb); a split file: every row of its Stokes and group."""
    if not _is_sublst(path, ctx):
        return _NA
    from exopipe.phase3.config import CFG
    snr_min = CFG.catalog_select.SNR_MIN
    split = CFG.catalog_select.SPLIT['sublst']
    d = os.path.dirname(os.path.abspath(path))
    base = os.path.basename(path)
    hdr, rows = _rows(path)
    if base.startswith('selected_') and base != 'selected_all.csv':
        st, tag = base[len('selected_'):-4].split('_')
        bad = [r['cand_id'] for r in rows if r['stokes'] != st
               or not ((split['sb'] in r['band']) if tag == 'sb' else (r['band'] in split['wb']))]
        return not bad, len(rows), f'{base}: {len(rows)} rows, {len(bad)} of another Stokes/group'
    lowsnr = [r['cand_id'] for r in rows if abs(_float(r.get('snr')) or 0) < snr_min]
    mc = {r['cand_id'] for r in _rows(os.path.join(d, 'master_catalog.csv'))[1]}
    extra = [r['cand_id'] for r in rows if r['cand_id'] not in mc]
    parts = []
    for st in ('V', 'I'):
        for tag in ('sb', 'wb'):
            p = os.path.join(d, f'selected_{st}_{tag}.csv')
            if os.path.exists(p):
                parts += [r['cand_id'] for r in _rows(p)[1]]
    want = sorted(r['cand_id'] for r in rows if r['stokes'] in ('V', 'I')
                  and (split['sb'] in r['band'] or r['band'] in split['wb']))
    part_ok = sorted(parts) == want
    pend = sum(1 for r in rows if (r.get('fp_prediction') or 'pending') == 'pending')
    ok = not lowsnr and not extra and part_ok
    return ok, len(rows), (f'{len(rows)} selected: {len(lowsnr)} below |SNR| {snr_min}, {len(extra)} not in '
                           f'master_catalog.csv, split partition {"exact" if part_ok else "WRONG"} ({len(parts)} vs '
                           f'{len(want)}); {pend} rows fp_prediction pending (no verdict file, Q7)')


@content_test('source_catalog', name='sublst_source_catalog')
def sublst_source_catalog(path, **ctx):
    """source_catalogs_<build>_<S>_<sb|wb>/: one Stokes per directory (every member's cand_id of that Stokes); source_id
    unique per band file; every survivor has >= 1 member; survivors = |best_snr| >= 7 or promoted; RA in [0, 360)."""
    d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    if not _is_sublst(d, ctx):
        return _NA
    name = os.path.basename(d.rstrip('/'))
    parts = name.split('_')
    st = parts[-2] if len(parts) >= 2 and parts[-2] in ('I', 'V') else None
    surv = sorted(glob.glob(os.path.join(d, '*_sources_survivors.csv')))
    if not surv:
        return False, 0, f'{name}: no survivors file'
    n = 0
    bad = []
    for sp in surv:
        band = os.path.basename(sp)[:-len('_sources_survivors.csv')]
        hdr, rows = _rows(sp)
        n += len(rows)
        ids = [r['source_id'] for r in rows]
        if len(ids) != len(set(ids)):
            bad.append(f'{band}: duplicate source_id')
        mp = os.path.join(d, f'{band}_source_members.csv')
        mem = _rows(mp)[1] if os.path.exists(mp) else []
        have = {m['source_id'] for m in mem}
        nom = [i for i in ids if i not in have]
        if nom:
            bad.append(f'{band}: {len(nom)} survivors without members')
        if st and any(not m.get('cand_id', '').startswith(st) for m in mem):
            bad.append(f'{band}: members of another Stokes')
        for r in rows:
            ra = _float(r.get('ra'))
            if ra is None or not (0.0 <= ra < 360.0):
                bad.append(f'{band}: RA {r.get("ra")} of {r["source_id"]}')
                break
            if 'best_snr' in r and 'promotion' in r and abs(_float(r['best_snr']) or 0) < 7.0 and not r['promotion'] \
                    and not (r.get('multiples_id') and r.get('multiple') == '1'):      # the one multiples rule (item F.3)
                bad.append(f'{band}: {r["source_id"]} below 7 sigma unpromoted')
                break
    return not bad, n, f'{name}: {len(surv)} band files, {n} survivors; ' + ('; '.join(bad[:4]) if bad else 'all checks pass')


@content_test('localization_table', name='sublst_localizations')
def sublst_localizations(path, **ctx):
    """localizations_<build>/: each cand_id at most once per identity (M12, 43db654); err >= err_raw (sqrt chi2 widening,
    0.05 arcsec rounding); every identity of the offsets has a localization; non-empty when the build has survivors
    (S-G19)."""
    if not _is_sublst(path, ctx):
        return _NA
    d = os.path.dirname(os.path.abspath(path))
    hdr, rows = _rows(path)
    low = [r['identity_id'] for r in rows if (_float(r.get('err_arcsec')) is not None and _float(r.get('err_raw_arcsec'))
                                              is not None and _float(r['err_arcsec']) < _float(r['err_raw_arcsec']) - 0.05)]
    off = os.path.join(d, 'localization_offsets.csv')
    dup, orphan = 0, 0
    if os.path.exists(off):
        seen = set()
        ids = {r['identity_id'] for r in rows}
        for r in _rows(off)[1]:
            k = (r['identity_id'], r['cand_id'])
            dup += k in seen
            seen.add(k)
            orphan += r['identity_id'] not in ids
    empty = ''
    cats, u = ctx.get('cats'), ctx.get('run_dir')
    if cats and u and glob.glob(os.path.join(u, cats, '*_sources_survivors.csv')) and not rows:
        empty = '; survivors exist but no localizations (S-G19)'
    ok = not (low or dup or orphan or empty)
    return ok, len(rows), (f'{len(rows)} identities: {len(low)} with err < err_raw, {dup} repeated (identity, cand_id), '
                           f'{orphan} offsets without a localization{empty}')


@content_test('merged_record', name='sublst_no_excluded_epoch')
def sublst_no_excluded_epoch(path, **ctx):
    """The rows of the merged sub-LST catalogue on an (LST, band, night) data_decisions.csv excludes now (core/exclusions),
    counted by LST, band and night: they pass, because the conformance removes them (the content test of its output refuses
    one that remains), unless excluded_since.policy is 'refuse-the-attempt'. > 0 rows."""
    if not _is_sublst(path, ctx):
        return _NA
    from exopipe.phase3.core import exclusions
    ex = exclusions.for_tier('sublst')
    hdr, rows = _rows(path)
    from exopipe.phase3.lib.catalog import excluded_since as ES
    bad = ES.rows_by_night(rows, ex)
    return bool(rows) and (not bad or ES.policy(ES.TIER) == ES.DROP), len(rows), f'{len(rows)} rows; {ES.text(bad)}'


@content_test('frame_table', name='sublst_frame_times')
def sublst_frame_times(path, **ctx):
    """frame_times.csv: one row per (Stokes, LST, band, window), DATE-OBS before DATE-END on every row, and every key of
    master_catalog.csv present."""
    if os.path.basename(path) != 'frame_times.csv' or not _is_sublst(path, ctx):
        return _NA
    hdr, rows = _rows(path)
    keys = [(r['stokes'], r['lst'], r['band'], r['date']) for r in rows]
    dup = len(keys) - len(set(keys))
    bad = [k for k, r in zip(keys, rows) if not (r.get('date_obs') and r.get('date_end') and r['date_obs'] < r['date_end'])]
    mc = os.path.join(os.path.dirname(os.path.abspath(path)), 'master_catalog.csv')
    miss = []
    if os.path.exists(mc):
        have = set(keys)
        miss = sorted({(r['stokes'], r['lst'], r['band'], r['date']) for r in _rows(mc)[1]} - have)
    ok = not (dup or bad or miss)
    return ok, len(rows), (f'{len(rows)} frames: {dup} duplicate keys, {len(bad)} with DATE-OBS >= DATE-END or blank, '
                           f'{len(miss)} catalogue keys without a frame time' + (f' e.g. {miss[:2]}' if miss else ''))
