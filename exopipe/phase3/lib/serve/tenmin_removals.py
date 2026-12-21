"""THE 10-MINUTE SWAP'S SERVED-REMOVALS GATE (seal check 'served_removals_approved' of serve --tier sublst's switch, and its
dry form): the cumulative 10-minute version V the switch would serve stops serving nothing of what Run_SLSTB serves now
without an approval - as the deep switch's gate (lib/serve/served_removals.py), whose served-state check, comparison, report,
approvals and approvals files it reuses with the 10-minute layout (LAYOUT).

WHY A MATCH: a 10-minute search job numbers its detections per window, so a search done again (the nine LSTs searched again
under the envelope size rule, R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-UNDER-ENVELOPE-SIZE-RULE) gives a detection that is
still there another cand_id, and its position moves (the fit, the frame). The served and the new master_catalog.csv rows are
matched first (match): same LST, window, band and Stokes; search position (peak_ra, peak_dec) within the band's match radius
(serve.SUBLST_REMOVALS_MATCH_ARCMIN, half the 10-minute beam FWHM), any S/N; equal cand_ids at matching positions first,
then one to one, nearest first. A matched row is KEPT, renamed or moved - counted and named in the report, never a removal
(the refactor chat 2026-12-19: "a detection still present but renamed or moved counts as KEPT"). The new version's rows,
selections and source members are translated to the served cand_ids (translate) before the comparison: a source keeps its
members across a rename. TWO candidates for one row within the radius (on either side) REFUSE: the match would be a guess.

THE REMOVAL'S REASON (removal_reasons) - read from the records of the version's own inputs, never recomputed: for each served
row the version no longer serves, in this order, the first record within the match radius of its search position in the
same LST, window, band and Stokes:
  'elevation'      a row of the LST run's master_catalog_elevation_floor(_fitted).csv (the exact-elevation floors,
                   tier_sublst.elevation_floor / elevation_floor_fitted);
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

THE APPROVALS: catalog_conform.APPROVED_SERVED_REMOVALS(_FILES) entries of the run label 'SLSTB' (Run_SLSTB), keyed by the
SERVED cand_id or source key, as the deep gate's. An entry under a ruling of catalog_conform.APPROVALS_REASON_CHECKED_TENMIN
({ruling: rule}) approves a loss only when that rule made it (reason_failures): a row, when its reason is the rule; a source,
when it lost a served member, keeps none in the catalog and the rule is the reason of at least one member it lost (every
lost member is a lost row, approved itself - under a checked ruling, by its own rule); a queue entry, when its source is
lost.

REFUSES (served_removals.Refusal, before the seal; U unchanged): an incomplete served version (served_state); a band with no
match radius; an ambiguous match; a row, source or queue entry no longer served without an approval; an approval that names
nothing served (stale); an approval under a reason-checked ruling whose loss another rule (or none) made; an approvals file
changed without its pin; a reason record unreadable or lacking its columns.
"""
import collections
import csv
import glob
import math
import os

from exopipe.phase3.core.record import Refusal
from exopipe.phase3.lib.serve import served_removals as SR

LABEL = 'SLSTB'     # serve.RUN_NAME['sublst'] = Run_SLSTB: the run label of the 10-minute approvals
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
DROPPED = 'deep_omission_dropped.csv'
REJECTED = 'rejected.csv'
LEDGER = 'v_deep_ledger.csv'
SEARCHTIER = '_searchtier_excluded.csv'
SEARCHTIER_COLS = ('lst', 'band', 'date', 'stokes', 'value', 'threshold', 'rule', 'utc')   # no header (refusals/COLUMNS.csv)
ENVELOPE_VETOES = ('axis-ratio', 'gaussfit-size')
MEASUREMENT_VETOES = ('reject_local_snr', 'mstruct', 'mstruct_I')
RULES = ('elevation', 'deep_omission', 'conformance', 'search_tier', 'envelope', 'row_line', 'measurement', 'search_veto',
         'unexplained', 'not_redetected')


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
    """Angular separation (arcmin) of two positions in degrees (haversine)."""
    a1, d1, a2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    h = math.sin((d2 - d1) / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin((a2 - a1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h)))) * 60


def _float(x, what):
    try:
        v = float(x)
    except (TypeError, ValueError):
        v = float('nan')
    if not math.isfinite(v):
        raise Refusal(f'served_removals_approved: {what} has no finite position ({x!r}) - it cannot be matched')
    return v


def catalog_rows(run):
    """{cand_id: row} of ``run``'s master_catalog.csv, each row (lst, date, band, stokes, ra, dec, snr) at its search
    position (peak_ra, peak_dec); Refusal when a column of KEY_COLS is absent or a position is not finite."""
    p = os.path.join(run, 'master_catalog.csv')
    out = {}
    for r in SR._rows(p, KEY_COLS):
        out[r['cand_id']] = (r['lst'], r['date'], r['band'], r['stokes'], _float(r['peak_ra'], f'{p} {r["cand_id"]}'),
                             _float(r['peak_dec'], f'{p} {r["cand_id"]}'), r.get('snr', ''))
    return out


def _group(rows):
    g = collections.defaultdict(list)
    for c, r in rows.items():
        g[r[:4]].append(c)
    return g


def match(served, new, radius):
    """Served rows to new rows ({cand_id: row}, catalog_rows): {'map': {new cand_id: served cand_id}, 'ambiguous':
    [(served cand_id, [new cand_ids within the radius])], 'renamed': [(served, new, arcmin)], 'moved': [(served, new,
    arcmin)] (> 0.1 arcmin)}. Same LST, window, band, Stokes; within radius[band]; equal cand_ids within the radius first,
    then one to one, nearest first. A pair of the second pass with another candidate within the radius on either side is
    AMBIGUOUS (listed; the gate refuses). Refusal for a band without a radius."""
    out = {'map': {}, 'ambiguous': [], 'renamed': [], 'moved': []}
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
        rs = [c for c in scs if c not in used_s]
        rn = [c for c in ncs if c not in used_n]
        pairs = sorted((sep_arcmin(served[s][4], served[s][5], new[n][4], new[n][5]), s, n) for s in rs for n in rn)
        pairs = [p for p in pairs if p[0] <= h]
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
    root); search_job(lst, band, S) - the search job (catalog_sublst.SEARCH_DIR/<lst>_<band>_<S>/transients/Run_<label>).
    Tests give their own."""
    def __init__(self, lst_run=None, search_job=None):
        self.lst_run = lst_run or _lst_run
        self.search_job = search_job or _search_job


def _lst_run(lst):
    from exopipe.phase3.lib.serve import sublst_build as SB
    return SB.lst_run(lst)


def _search_job(lst, band, S):
    from exopipe.phase3.config import CFG
    c = CFG.catalog_sublst
    root = c.SEARCH_DIR.format(root=CFG.paths.SUBLST_ROOT, arm=c.ARM)
    return os.path.join(root, f'{lst}_{band}_{S}', 'transients', 'Run_' + c.LABEL.format(hh=lst.rstrip('h'), arm=c.ARM))


def _nearest(row, cands, h):
    """The (arcmin, record) of ``cands`` [(ra, dec, record)] nearest ``row`` within ``h``; None when none."""
    best = None
    for ra, dec, rec in cands:
        d = sep_arcmin(row[4], row[5], ra, dec)
        if d <= h and (best is None or d < best[0]):
            best = (d, rec)
    return best


def _pos(r, path):
    if r.get('peak_ra') not in (None, '') and r.get('peak_dec') not in (None, ''):
        return _float(r['peak_ra'], path), _float(r['peak_dec'], path)
    return _float(r.get('ra'), path), _float(r.get('dec'), path)


def _window(cand_id):
    """The window <night>T<k> of a cand_id '<S>1_<LST>_<night>T<k>_<band>_<nnnn>'."""
    parts = cand_id.split('_')
    return parts[2] if len(parts) >= 5 else ''


class _Records:
    """The reason records, each file read once (only for the LSTs and jobs a lost row needs)."""
    def __init__(self, run, ev):
        self.run, self.ev, self._c = run, ev, {}

    def _memo(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def elevation(self, lst):
        def f():
            out = collections.defaultdict(list)
            for name in ELEVATION_FILES:
                p = os.path.join(self.ev.lst_run(lst), name)
                if os.path.isfile(p):
                    for r in SR._rows(p, ('cand_id', 'lst', 'date', 'band', 'stokes')):
                        ra, dec = _pos(r, f'{p} {r["cand_id"]}')
                        out[(r['lst'], r['date'], r['band'], r['stokes'])].append(
                            (ra, dec, f'{name} {r["cand_id"]} {r.get("window_elevation_deg", "")} deg'.strip()))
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
                out[x[:4]].append((x[4], x[5], f'{DROPPED} {c} ({r["why"]})'))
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


def _ledger_reason(row, led, rows, h):
    near = []
    for g in rows.get(row[1], ()):
        d = sep_arcmin(row[4], row[5], _float(g['ra'], led), _float(g['dec'], led))
        if d <= h:
            try:
                ds = abs(float(g['snr']) - float(row[6]))
            except (TypeError, ValueError):
                ds = float('inf')
            near.append((ds, d, g))
    if not near:
        return 'not_redetected', f'no {LEDGER} row of window {row[1]} within {h:g} arcmin'
    ds, d, g = min(near, key=lambda t: (t[0], t[1]))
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


def removal_reasons(lost, served, run, radius, evidence=None):
    """{served cand_id: (rule of RULES, detail)} of the rows ``lost`` (served cand_ids; ``served``: catalog_rows of the served
    run) - the records of the version ``run`` and of its inputs (Evidence), in the module's order."""
    rec, out = _Records(run, evidence or Evidence()), {}
    for c in sorted(lost):
        row = served.get(c)
        if row is None:                 # a selected_all.csv row the served master_catalog.csv lacks: no position
            out[c] = ('unexplained', 'not in the served master_catalog.csv: no position to look a record up by')
            continue
        L, w, band, S = row[:4]
        h = radius[band]
        hit = _nearest(row, rec.elevation(L).get(row[:4], ()), h)
        if hit:
            out[c] = ('elevation', f'{hit[1]} at {hit[0]:.2f} arcmin')
            continue
        hit = _nearest(row, rec.dropped().get(row[:4], ()), h)
        if hit:
            out[c] = ('deep_omission', f'{hit[1]} at {hit[0]:.2f} arcmin')
            continue
        hit = _nearest(row, rec.rejected(L).get(row[:4], ()), h)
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
        out[c] = _ledger_reason(row, led, rows, h)
    return out


def reason_failures(result, approved, new, why, checked):
    """[line] for every loss of ``result`` approved under a ruling of ``checked`` ({ruling: rule}) that the rule did not make
    (``why``: removal_reasons): a row whose reason is another rule; a source with no served member lost, a member still in
    the new master_catalog.csv, or none of its lost members removed by the rule (each lost member is a lost row: approved
    itself, and under a checked ruling by its own rule, or refused as a row); a queue entry whose source the result does
    not list as lost."""
    def under(k):
        return approved.get(k) in checked
    kept = new['rows'].get('master_catalog.csv', set())
    lost_src = {s['key'] for s in result['sources']}
    out = []
    for c in sorted(result['rows']):
        if under(c) and why.get(c, ('',))[0] != checked[approved[c]]:
            r = why.get(c, ('none', ''))
            out.append(f'  approval {c} ({approved[c]}) REASON NOT {checked[approved[c]]!r}: the row\'s removal is '
                       f'{r[0]} ({r[1]})')
    for s in result['sources']:
        k = s['key']
        if not under(k):
            continue
        rule, gone = checked[approved[k]], s['members_gone']
        still = sorted(set(s['members']) & kept)
        if not gone or still or rule not in {why.get(m, ('',))[0] for m in gone}:
            out.append(f'  approval {k} ({approved[k]}) REASON NOT {rule!r}: ' + '; '.join(w for w in (
                'no served member lost' if not gone else '',
                f'members still in the catalog: {", ".join(still)}' if still else '',
                f'no lost member removed by {rule!r}' if gone and rule not in {why.get(m, ('',))[0] for m in gone}
                else '') if w))
    for q in result['queues']:
        if under(q['key']) and q['key'] not in lost_src:
            out.append(f'  approval {q["key"]} ({approved[q["key"]]}) REASON NOT {checked[approved[q["key"]]]!r}: queue '
                       f'{q["queue"]} lost the source, which the new version still serves')
    return out


def reason_checked(cc=None):
    """catalog_conform.APPROVALS_REASON_CHECKED_TENMIN: {ruling ID: the one rule (of RULES) its 10-minute entries approve
    removals by}; Refusal for a rule outside RULES."""
    if cc is None:
        from exopipe.phase3.config import CFG
        cc = CFG.catalog_conform
    out = dict(getattr(cc, 'APPROVALS_REASON_CHECKED_TENMIN', {}) or {})
    bad = {k: v for k, v in out.items() if v not in RULES}
    if bad:
        raise Refusal(f'catalog_conform.APPROVALS_REASON_CHECKED_TENMIN: rule(s) {bad} not among {RULES}')
    return out


def assess(U, served_run, run, entries, label=LABEL, checked=None, radius=None, evidence=None):
    """The comparison of the version ``run`` with what U serves (``served_run``: its served version, or the legacy directory
    the first switch adopts): None when U does not exist; else {'result' (served_removals.assess on the translated state),
    'approved', 'lines' (the report), 'reasons', 'match', 'failures' (reason_failures), 'served_run'}."""
    approved = SR.approvals(entries, label)
    chk = reason_checked() if checked is None else checked
    rad = radii(radius)
    st = SR.served_state(U, served_run, layout=LAYOUT)
    if st is None:
        return None
    srows = catalog_rows(st['run'])
    m = match(srows, catalog_rows(run), rad)
    new = translate(SR.read_state(run, layout=LAYOUT), m['map'])
    res = SR.assess(st, new, approved, layout=LAYOUT)
    why = removal_reasons(res['rows'], srows, run, rad, evidence)
    lines = SR.report(res, approved, SR.approvals_elsewhere(entries, label), layout=LAYOUT)
    lines += describe_match(m) + describe_reasons(res, why, approved)
    return {'result': res, 'approved': approved, 'lines': lines, 'reasons': why, 'match': m,
            'failures': reason_failures(res, approved, new, why, chk), 'served_run': st['run']}


def describe_match(m, n=10):
    """Report lines of match's renames, moves and ambiguities (the first ``n`` of each)."""
    out = [f'matched: {len(m["map"])} new rows to served rows; {len(m["renamed"])} renamed, {len(m["moved"])} moved more '
           f'than 0.1 arcmin, {len(m["ambiguous"])} ambiguous (kept, not removed)']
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
                          f'approval whose ruling holds for one rule\'s removals only (catalog_conform.'
                          f'APPROVALS_REASON_CHECKED_TENMIN), and that rule did not make the loss - not sealed, not '
                          f'switched:\n' + '\n'.join(a['failures'] + lines))
        if SR.refuses(res, approved):
            raise Refusal(f'served_removals_approved: the version {run} stops serving what {a["served_run"]} serves '
                          f'without an approved entry, or an approval names nothing served (catalog_conform.'
                          f'APPROVED_SERVED_REMOVALS(_FILES) of run {SR.run_label(label)}: run label, served cand_id or '
                          f'source key, ruling ID) - not sealed, not switched:\n' + '\n'.join(lines))
        check.lines = lines
        return True, (f'against {a["served_run"]}: {res["n_rows"]["master_catalog.csv"]} catalog rows, '
                      f'{res["n_sources"]} sources and {res["n_queued"]} queue entries served; {len(res["rows"])} rows, '
                      f'{len(res["sources"])} sources and {len(res["queues"])} queue entries no longer served, each '
                      f'approved; {len(a["match"]["renamed"])} rows renamed or moved (matched); {res["kept"]} sources '
                      f'kept ({res["renamed"]} renamed), {len(res["unused"])} unused approvals; added '
                      f'{res["added_rows"]} rows, {res["added_sources"]} sources')
    check.lines = []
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
               'REFUSES (unapproved loss or stale approval)' if SR.refuses(res, approved) else 'passes')
    return ([f'served removals against {a["served_run"]}: the switch {verdict}; {len(res["rows"])} rows, '
             f'{len(res["sources"])} sources, {len(res["queues"])} queue entries no longer served'] + a['failures']
            + a['lines'])
