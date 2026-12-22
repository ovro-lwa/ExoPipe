"""Content tests of the 10-minute audit pass's records (catalog --tier sublst --audit <id>, lib/catalog/audit_sublst.py).
Registered with core.validate.content_test; run by UnitRecord.add_output when a unit writes the product.

  audit_plan      <out>/plan.json
  audit_replay    <out>/replay.json
  audit_compare   <out>/staged/<digest>/compare.json, with the verdict_changes.csv it names
  audit_manifest  <out>/superseded_manifest.csv
  audit_commit    <out>/commit.json
  audit_verify    <out>/verify.json: every test of the completion test passed
  verdict_changes <10-minute grouping>/verdict_changes.csv (every committed audit's changed verdicts and source names), and a
                  served run's copy

Each test reads the files again. A record of what a step saw (the served tables at the plan) is tested for its own claims,
never against tables a later grouping run replaces by design.
"""
import collections
import csv
import json
import os

from exopipe.phase3.core.validate import content_test


def _json(p):
    with open(p) as f:
        return json.load(f)


def _csv(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def _done(msgs, n, text):
    return not msgs, n, '; '.join(msgs[:4]) if msgs else text


@content_test('audit_plan')
def audit_plan(path, **ctx):
    """The plan names a ruling, a reason and at least one night; the nights judged again are, for every hour it audits, that
    hour's first audited night and every later one of the sequence; none lies before the state the replay starts from."""
    p, msgs = _json(path), []
    for k in ('audit', 'ruling', 'reason', 'date', 'served_tables', 'hours'):
        if not p.get(k):
            msgs.append(f'no {k}')
    seq = [(L, n) for L, n, _D in p['sequence']]
    want, on = [], set()
    for L, n in seq:
        if p['first'].get(L) == n:
            on.add(L)
        if L in on:
            want.append((L, n))
    got = [(x['lst'], x['night']) for x in p['nights']]
    if not got or got != want:
        msgs.append(f'{len(got)} night(s) judged again, {len(want)} by the plan\'s own rule (each hour from its first audited night on)')
    elif seq.index(got[0]) != p['base']['nights']:
        msgs.append(f'the replay starts after {p["base"]["nights"]} night(s), the first audited one is number {seq.index(got[0]) + 1}')
    miss = [k for k in p['missing_searches'] if k not in {f'{L}_{n}' for L, n in got}]
    if miss:
        msgs.append(f'missing searches of nights not judged: {miss[:3]}')
    if p['missing_searches'] and not p['missing_searches_accepted']:
        msgs.append('searches are missing and were not accepted')
    return _done(msgs, len(got), f'{len(got)} night(s) judged again, {len(seq) - p["base"]["nights"] - len(got)} carried')


@content_test('audit_replay')
def audit_replay(path, **ctx):
    """The replayed grouping holds the nights in the plan's arrival order; every replayed night has its grouping record and its
    deep-omission record where the replay says, and the last one's grouping record names the present tables of the replay."""
    from exopipe.phase3.lib.catalog import deep_omission as DO
    from exopipe.phase3.lib.catalog import incremental_sublst as IS
    r, msgs = _json(path), []
    held = [[L, os.path.realpath(D)] for L, D in r['grouped']]
    tail = [[x['lst'], os.path.realpath(x['dir'])] for x in r['nights']]
    if not tail or held[-len(tail):] != tail:
        msgs.append('the replayed grouping does not end with the replayed nights in order')
    last = None
    for x in r['nights']:
        for p in (os.path.join(x['records'], IS.GROUP_RECORD), os.path.join(x['records'], DO.APPEND_DIR, DO.APPEND_RECORD)):
            if not os.path.isfile(p):
                msgs.append(f'{x["lst"]} {x["night"]}: no {p}')
            elif p.endswith(IS.GROUP_RECORD):
                last = _json(p)
    if last and {S: t['sha1'] for S, t in last['tables'].items()} != {S: t['sha1'] for S, t in r['tables'].items()}:
        msgs.append('the last night\'s grouping record names other tables than the replay')
    return _done(msgs, len(tail), f'{len(tail)} night(s) replayed, {sum(1 for x in r["nights"] if x["audited"])} judged again')


@content_test('audit_compare')
def audit_compare(path, **ctx):
    """The comparison refused nothing; verdict_changes.csv has its sha256, one row per detection, and each detection's counts
    (gone from and new in the grouping) equal its verdict rows; a row per source served under another name; the tables compared
    still have the sha1 it names."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    d = _json(path)
    msgs = [f'{len(d["refused"])} change(s) refused'] if d['refused'] else []
    c = d['changes_csv']
    from exopipe.phase3.lib.catalog.audit_sublst import _sha256
    if _sha256(c['path']) != c['sha256']:
        msgs.append(f'{c["path"]} changed')
    rows = _csv(c['path'])
    n = collections.Counter((r['before'] == 'kept', r['after'] == 'kept') for r in rows if r['change'] == 'verdict')
    if len({r['cand_id'] for r in rows}) != len(rows):
        msgs.append('a detection has two rows')
    if (n[True, False], n[False, True]) != (d['detections']['removed'], d['detections']['added']):
        msgs.append(f'{n[True, False]} removed and {n[False, True]} readmitted by the rows, {d["detections"]["removed"]} and '
                    f'{d["detections"]["added"]} by the groupings')
    names = sum(r['change'] == 'source name' for r in rows)
    if names != d['sources_renamed']:
        msgs.append(f'{names} source name(s) changed by the rows, {d["sources_renamed"]} by the views')
    for S, t in d['tables'].items():
        if GS.table_digest(t['path']) != t['sha1']:
            msgs.append(f'the audited Stokes {S} table changed')
    return _done(msgs, len(rows), f'{len(rows)} change(s): {n[True, False]} detection(s) removed, {n[False, True]} readmitted')


@content_test('audit_manifest')
def audit_manifest(path, **ctx):
    """Every row names a night, a file and where it lies now; every regular file has its size and a sha256; no file twice. (The
    files themselves are read again by the completion test, `--stages verify`.)"""
    rows, msgs = _csv(path), []
    keys = {(r['directory_after'], r['file'], r['kind']) for r in rows}
    if not rows or len(keys) != len(rows):
        msgs.append(f'{len(rows)} row(s), {len(keys)} different')
    bad = [r['file'] for r in rows if not (r['lst'] and r['night'] and r['directory_before'] and r['directory_after'])
           or (len(r['sha256']) != 64 or not r['size'].isdigit() if r['kind'] == 'file' else not r['link_target'])]
    if bad:
        msgs.append(f'{len(bad)} incomplete row(s), e.g. {bad[:2]}')
    return _done(msgs, len(rows), f'{len(rows)} file(s) of {len({(r["lst"], r["night"]) for r in rows})} night(s)')


@content_test('audit_commit')
def audit_commit(path, **ctx):
    """It names every night the replay judged again; each one's path is a link to its audited directory, its old directory
    stands aside, and the manifest is the one named."""
    from exopipe.phase3.lib.catalog.audit_sublst import MANIFEST, _sha256
    d, msgs = _json(path), []
    want = [(x['lst'], x['night']) for x in _json(d['replay'])['nights'] if x['audited']]
    if [(x['lst'], x['night']) for x in d['nights']] != want:
        msgs.append(f'it names {len(d["nights"])} night(s), {len(want)} were judged again')
    for x in d['nights']:
        old = [r['directory_before'] for r in _csv(d['manifest']['path']) if (r['lst'], r['night']) == (x['lst'], x['night'])][:1]
        if not old or not os.path.islink(old[0]) or os.path.realpath(old[0]) != os.path.realpath(x['dir']):
            msgs.append(f'{x["lst"]} {x["night"]}: {old[0] if old else "no path in the manifest"} is not a link to {x["dir"]}')
        if not os.path.lexists(x['superseded']):
            msgs.append(f'{x["superseded"]} is missing')
    if os.path.basename(d['manifest']['path']) != MANIFEST or _sha256(d['manifest']['path']) != d['manifest']['sha256']:
        msgs.append('the manifest is not the one named')
    return _done(msgs, len(d['nights']), f'{len(d["nights"])} night(s) replaced, the old directories kept')


@content_test('verdict_changes')
def verdict_changes(path, **ctx):
    """One row per audit and detection, each from kept to not kept or back, with the audit's date and the identity it left or
    joined; and one per audit and source served under another name, with both names and its identity."""
    from exopipe.phase3.lib.catalog.audit_sublst import CHANGE_COLS
    with open(path, newline='') as f:
        rd = csv.DictReader(f)
        rows, cols = list(rd), tuple(rd.fieldnames or ())
    msgs = [] if cols == CHANGE_COLS else [f'columns {cols[:4]}..., not audit_sublst.CHANGE_COLS']
    if not msgs:
        if len({(r['audit'], r['cand_id']) for r in rows}) != len(rows):
            msgs.append('a detection or source has two rows of one audit')
        name = lambda r: r['change'] == 'source name' and r['before'] and r['after'] and r['before'] != r['after']   # noqa: E731
        verdict = lambda r: r['change'] == 'verdict' and (r['before'] == 'kept') != (r['after'] == 'kept')           # noqa: E731
        bad = [r['cand_id'] for r in rows if not (verdict(r) or name(r)) or not r['audit_date']
               or not r['identity_before' if name(r) or r['before'] == 'kept' else 'identity_after']]
        if bad:
            msgs.append(f'{len(bad)} row(s) without a change of verdict or name, a date or an identity, e.g. {bad[:2]}')
    n = sum(r['change'] == 'verdict' for r in rows)
    return _done(msgs, len(rows), f'{n} changed verdict(s), {len(rows) - n} changed source name(s)')


@content_test('audit_verify')
def audit_verify(path, **ctx):
    """The completion test ran whole - elevation of every audited night, commit, manifest, changes, exclusions, grouping, views -
    and every test passed."""
    d = _json(path)
    names = [t['name'].split('.')[0] for t in d['tests']]
    msgs = [f'no {k} test' for k in ('elevation', 'commit', 'manifest', 'changes', 'exclusions', 'grouping', 'views')
            if k not in names]
    msgs += [f'{t["name"]}: {t["detail"]}' for t in d['tests'] if not t['passed']]
    return _done(msgs, len(names), f'{len(names)} test(s) passed')
