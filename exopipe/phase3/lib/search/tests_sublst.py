"""Content tests of the sub-LST `exopipe3 search` product classes that the deep classes do not cover (core/validate
discovers this module). The catalogue, ledgers, refusal records, stamps, FP-gate verdicts and fit sidecar of a sub-LST unit
are the deep classes (lib/search/tests.py: detections, gate_ledger - including the sub-LST 'no in-search table removal'
rule of sublst_search_pass.sh:49-50 - image_ledger, refusal_record, candidate_stamps, fp_gate_verdicts,
detection_positions), the parent catalogue is masters' master_catalog, frames and sigma stacks are frames' search_frame and
noise_map; tier_sublst passes them tier='sublst'.

Classes registered here:
  sublst_search_log      <cell>.log (or <cell>_<night>.log of a per-hour append): the success criteria of
                         sublst_search_pass.sh:51-52 on the log's CONTENT - the engine's summary line '<lst> <band>: N epochs
                         -> M candidates', the completion sentinel 'SUBLST-SEARCH-DONE <cell> <S>', no Python traceback and
                         no REFUSING line - plus M = the catalogue rows of the searched windows when the catalogue is beside it.
  sublst_verify_report   verify_report.json written by a --replay-attempt or no-publish run: parses, names its root and unit,
                         every test entry has name/passed, every path it names exists.
  switch_promotion_plan  the 10-minute switch's plan.json (lib/search/sublst_switch.plan_stage): its files unchanged,
                         every unit complete by its own ledgers, every census link with a fate, the before-manifests whole.
  switch_promotion       the switch's promotion.json: every unit promoted and quarantined, records copied unchanged, the
                         read-back clean, no old-generation link into a promoted cell.
  switch_promotion_audit the switch's audit.json: the promoted cells, the quarantine and the night copies read back equal.
"""
import csv
import json
import os
import re

from exopipe.phase3.core.validate import content_test

_SUMMARY = re.compile(r'^\s*(\d\dh) (\S+): (\d+) epochs -> (\d+) candidates', re.M)
_DONE = re.compile(r'^SUBLST-SEARCH-DONE (\S+) ([IV])\s*$', re.M)
_LOG = re.compile(r'^(?P<lst>\d\dh)_(?P<band>\d+MHz|Red|Green|Blue)(?:_(?P<night>\d{4}-\d\d-\d\d))?\.log$')


def _read(path, limit=50 * 2 ** 20):
    with open(path, 'rb') as f:
        f.seek(0, 2)
        n = f.tell()
        f.seek(max(0, n - limit))
        return f.read().decode('utf-8', 'replace')


@content_test('sublst_search_log')
def completed(path, **ctx):
    """The search log shows a completed search (SP:51-52): the summary line of this cell, the DONE sentinel of this cell,
    no traceback, no REFUSING line; the summary's candidate count = the catalogue rows of the searched windows when the
    attempt's transients/Run_*/master_catalog.csv is beside the log (published layout)."""
    m = _LOG.match(os.path.basename(path))
    if not m:
        return False, None, f'not a <lst>_<band>[_<night>].log name: {os.path.basename(path)}'
    txt = _read(path)
    probs = []
    summ = [s for s in _SUMMARY.findall(txt) if s[0] == m['lst'] and s[1] == m['band']]
    done = [d for d in _DONE.findall(txt) if d[0] == f"{m['lst']}_{m['band']}"]
    if not summ:
        probs.append('no engine summary line "<lst> <band>: N epochs -> M candidates" of this cell')
    if not done:
        probs.append('no SUBLST-SEARCH-DONE sentinel of this cell')
    if re.search(r'^Traceback \(most recent call last\)', txt, re.M):
        probs.append('a Python traceback')
    if re.search(r'REFUSING', txt):
        probs.append('a REFUSING line')
    n_cand = int(summ[-1][3]) if summ else None
    if summ and done:
        st = done[-1][1]
        d = os.path.dirname(os.path.abspath(path))
        cats = [os.path.join(d, 'transients', x, 'master_catalog.csv') for x in sorted(os.listdir(os.path.join(d, 'transients')))
                ] if os.path.isdir(os.path.join(d, 'transients')) else []
        cats = [c for c in cats if os.path.exists(c)]
        if cats:
            with open(cats[0], newline='') as f:
                rows = [r for r in csv.DictReader(f) if r.get('stokes') == st]
            if m['night']:
                rows = [r for r in rows if r.get('date', '')[:10] == m['night']]
            else:                           # the pass's log: rows of nights appended later (their own logs) excluded
                later = {x[len(m['lst']) + len(m['band']) + 2:-4] for x in os.listdir(d)
                         if re.match(re.escape(f"{m['lst']}_{m['band']}_") + r'\d{4}-\d\d-\d\d\.log$', x)}
                rows = [r for r in rows if r.get('date', '')[:10] not in later]
            if len(rows) != n_cand:
                probs.append(f'summary says {n_cand} candidates, the catalogue holds {len(rows)} rows of Stokes {st}'
                             + (f' on {m["night"]}' if m['night'] else ''))
    if probs:
        return False, n_cand, '; '.join(probs)
    return True, n_cand, f'{summ[-1][2]} epochs -> {n_cand} candidates; DONE sentinel; no traceback'


@content_test('sublst_verify_report')
def well_formed(path, **ctx):
    """verify_report.json: root and unit named, the root exists, a non-empty test list of {name, passed}; every path a test
    names exists. The report RECORDS failures (the unit's own checks refuse it); the file is tested for being a complete
    record, and its value is the number of failed tests it lists."""
    with open(path) as f:
        rep = json.load(f)
    probs = []
    for k in ('root', 'unit', 'tests', 'written'):
        if k not in rep:
            probs.append(f'no {k}')
    if rep.get('root') and not os.path.isdir(rep['root']):
        probs.append(f"root {rep['root']} does not exist")
    tests = rep.get('tests') or []
    if not tests:
        probs.append('no test entries')
    bad = [t for t in tests if 'name' not in t or 'passed' not in t]
    if bad:
        probs.append(f'{len(bad)} entries without name/passed')
    gone = sorted({t['path'] for t in tests if t.get('path') and not os.path.exists(t['path'])})
    if gone:
        probs.append(f'{len(gone)} tested paths no longer exist, e.g. {gone[:2]}')
    nfail = sum(1 for t in tests if t.get('passed') is False)
    if probs:
        return False, nfail, '; '.join(probs)
    return True, nfail, f'{len(tests)} tests recorded ({nfail} failed) on {rep.get("root")}'


# ---- the 10-minute switch's promotion (lib/search/sublst_switch.py; docs/specs/tenmin_switch.md step P) ----------------
def _csv_rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


@content_test('switch_promotion_plan')
def switch_plan_complete(path, **ctx):
    """plan.json of `search --tier sublst --stages promote-plan`: every file it names still has its recorded sha256; the
    completeness table holds one row per unit of the switch (ctx cells), every one ok (O3: complete by its own ledgers),
    with a catalog or shown by its ledgers to have kept no detection (sublst_switch.catalog_state);
    the census has no link without a fate; the before-manifests hold every file of the production and research cells,
    each with an md5. Value: the number of units."""
    with open(path) as f:
        plan = json.load(f)
    probs, n = [], ctx.get('cells', plan.get('cells'))
    files = plan.get('files') or {}
    for k in ('completeness.csv', 'census.csv', 'before_P.csv', 'before_R.csv', 'before_cat.csv'):
        v = files.get(k)
        if not v or not os.path.exists(v.get('path', '')):
            probs.append(f'{k}: not in the plan or gone')
        elif _sha256(v['path']) != v.get('sha256'):
            probs.append(f'{k}: sha256 differs from the plan')
    if probs:
        return False, n, '; '.join(probs)
    comp = _csv_rows(files['completeness.csv']['path'])
    if len(comp) != n or any(r.get('ok') != 'True' for r in comp):
        probs.append(f'completeness: {len(comp)} rows for {n} units, {sum(r.get("ok") != "True" for r in comp)} not ok')
    from exopipe.phase3.lib.search.sublst_switch import CATALOG_PRESENT, CATALOG_ZERO
    zero = [r['cell'] for r in comp if r.get('catalog') == CATALOG_ZERO]
    nocat = [r['cell'] for r in comp if r.get('catalog') not in (CATALOG_PRESENT, CATALOG_ZERO)]
    if nocat:
        probs.append(f'completeness: {len(nocat)} unit(s) neither with a catalog nor a zero result, e.g. {nocat[:3]}')
    cen = _csv_rows(files['census.csv']['path'])
    if any(not r.get('fate') for r in cen):
        probs.append(f'census: {sum(not r.get("fate") for r in cen)} link(s) without a fate')
    for k in ('before_P.csv', 'before_R.csv'):
        rows = _csv_rows(files[k]['path'])
        cells = {os.path.basename(r['root']) for r in rows}
        if len(cells) != n:
            probs.append(f'{k}: {len(cells)} cells, not {n}')
        if any(r['kind'] == 'file' and len(r.get('md5') or '') != 32 for r in rows):
            probs.append(f'{k}: a file without an md5')
    if probs:
        return False, n, '; '.join(probs)
    return True, n, (f'{n} units complete by their own ledgers, {len(zero)} of them with no detection kept {zero}; '
                     f'census {plan.get("census")}; '
                     f'night copies {plan.get("copy_bytes")} bytes')


def _no_catalog(lay, cell):
    """[reasons] why a promoted cell without a master_catalog.csv is not a search that kept nothing ([]: it has one, or
    its ledgers show the zero result)."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.search import sublst_switch
    lst, rest = cell.split('_', 1)
    band, S = rest.rsplit('_', 1)
    try:
        with open(os.path.join(lay['PREC'], f'sublst-{lay["arm"]}_{cell}.json')) as f:
            run = f'Run_{json.load(f)["meta"]["label"]}'
    except (OSError, ValueError, KeyError) as e:
        return [f'its record names no run ({e})']
    ex = exclusions.for_tier('sublst').excluded_constituents
    return sublst_switch.catalog_state(os.path.join(lay['P'], cell, 'transients', run), S,
                                       os.path.join(lay['Q'], cell, 'transients', run),
                                       lambda nights: ex(lst, band, nights))[1]


@content_test('switch_promotion')
def switch_promoted(path, **ctx):
    """promotion.json of `--stages promote`, from the layout it records: each manifest has its recorded sha256; every unit
    of the switch is promoted (production cell a directory, quarantined cell a directory, research cell gone), with a
    'quarantined' and a 'promoted' manifest row; each promoted cell has a master_catalog.csv, or its ledgers show that the
    search kept no detection (sublst_switch.catalog_state, against the quarantined cell); the promoted record in production
    is byte for byte the research record (sha256 and modification time as in the record manifest) and still names the
    research cell it published
    (published.dir never respelled); the summary says that the read-back of the moved files is owed by promote-audit (this
    test claims nothing about their contents); the census after the moves has no link from outside a promoted cell into it
    and none into the research root; every night directory set aside is at its new place only. Value: the number of
    promoted units."""
    from exopipe.phase3.lib.search import sublst_switch
    with open(path) as f:
        summ = json.load(f)
    lay = summ['layout']
    Q = lay['QRUN']
    probs = []
    for m, sha in sorted((summ.get('files') or {}).items()):
        p = os.path.join(Q, m)
        if not os.path.exists(p) or _sha256(p) != sha:
            probs.append(f'{m}: gone or its sha256 differs from the summary')
    if probs:
        return False, None, '; '.join(probs)
    cells = sorted({r['cell'] for r in _csv_rows(os.path.join(Q, 'manifest_cells.csv'))})
    n = ctx.get('cells', summ.get('cells'))
    if len(cells) != n:
        probs.append(f'manifest_cells: {len(cells)} cells, not {n}')
    man = _csv_rows(os.path.join(Q, 'manifest_cells.csv'))
    kinds = {}
    for r in man:
        kinds.setdefault(r['cell'], set()).add(r['reason'].split(':')[0])
    for c in cells:
        p, q, r = (os.path.join(lay[k], c) for k in ('P', 'Q', 'R'))
        if os.path.islink(p) or not os.path.isdir(p) or not os.path.isdir(q) or os.path.lexists(r):
            probs.append(f'{c}: not promoted (production dir {os.path.isdir(p)}, quarantine {os.path.isdir(q)}, '
                         f'research {os.path.lexists(r)})')
        if kinds.get(c) != {'quarantined', 'promoted'}:
            probs.append(f'{c}: manifest rows {sorted(kinds.get(c) or ())}')
        why = _no_catalog(lay, c)
        if why:
            probs.append(f'{c}: no master_catalog.csv, not a zero result: {"; ".join(why)}')
    recs = [r for r in _csv_rows(os.path.join(Q, 'manifest_records.csv')) if r['reason'].startswith('copied')]
    if len(recs) != n:
        probs.append(f'manifest_records: {len(recs)} records copied, not {n}')
    for r in recs:
        dst = r['path_after']
        if not os.path.exists(dst) or _sha256(dst) != r['sha256'] or str(os.stat(dst).st_mtime_ns) != r['mtime_ns']:
            probs.append(f'{dst}: not the copied research record (sha256 or modification time)')
            continue
        with open(dst) as f:
            pub = ((json.load(f).get('meta') or {}).get('published') or {}).get('dir')
        cell = r['record'].split('_', 1)[1][:-len('.json')]
        if pub != os.path.join(lay['R'], cell):
            probs.append(f'{dst}: published.dir {pub!r}, not the research cell')
    if summ.get('reread') != sublst_switch.REREAD_OWED:
        probs.append(f'reread: {summ.get("reread")!r}, not {sublst_switch.REREAD_OWED!r}: the promotion reads no moved file again')
    for x in _csv_rows(os.path.join(Q, 'census_after.csv')):
        if x['into'].startswith('rcell:') or (x['into'].startswith('cell:') and x['own'] != x['into']):
            probs.append(f'census after: {x["link"]} -> {x["resolved"]}')
    for a in _csv_rows(os.path.join(Q, 'manifest_nights_aside.csv')):
        if os.path.lexists(a['path_before']) or not os.path.isdir(a['path_after']):
            probs.append(f'night set aside: {a["path_before"]} still there or {a["path_after"]} missing')
    if probs:
        return False, n, '; '.join(probs[:6]) + (f' (+{len(probs) - 6} more)' if len(probs) > 6 else '')
    return True, n, (f'{n} units promoted; {len(_csv_rows(os.path.join(Q, "manifest_links.csv")))} links re-pointed; the contents '
                     f'of the moved files NOT read again: {sublst_switch.REREAD_OWED}')


@content_test('switch_promotion_audit')
def switch_read_back(path, **ctx):
    """audit.json of `--stages promote-audit`: every file of the promoted cells, the quarantined cells and the catalogue
    directories and every night copy read back equal to the md5 recorded before it moved, no entry without its manifest row
    (rows > 0, no mismatch, every unit of the switch among the promoted cells), of the promotion.json that stands there now
    (its sha256). Value: the number of mismatches."""
    with open(path) as f:
        a = json.load(f)
    if not a.get('finished') or not a.get('rows'):
        return False, None, 'no finished time or no rows read'
    if not os.path.exists(a.get('promotion') or '') or _sha256(a['promotion']) != a.get('promotion_sha256'):
        return False, None, f'{a.get("promotion")}: gone or not the promotion this audit read'
    if not a.get('cells') or a.get('promoted_cells') != a['cells']:
        return False, None, f'{a.get("promoted_cells")} promoted cells read, the promotion has {a.get("cells")}'
    if a.get('n_bad'):
        return False, a['n_bad'], f'{a["n_bad"]} mismatch(es), e.g. {a.get("bad", [])[:3]}'
    return True, 0, (f'{a["rows"]} entries ({a["files"]} files, {a["promoted_files"]} of them in {a["promoted_cells"]} promoted '
                     f'cells) and {a["night_copies"]} night copies read back equal')
