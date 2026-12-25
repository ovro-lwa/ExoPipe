"""Judgement journals: carry to a newly served run, the HOLD rule, and the sub-LST copy / swap / append.

  deep_carry(old, U)          a deep run's labels to a run served anew, by member detections (grouping_stage.carry_judgements, the
                              rule of deep_carry_judgements.py: same LST, band and night, within half a beam); a label under a
                              name that no row has any more goes to its row by position first, as in sublst_carry_journals
  moved_labels, write_moved   the labels of an in-place deep pass, whose journals go whole from version to version while the page
                              rows get new names: a carried copy of each label under the id of the row it belongs to now
  snapshot_carry(old, DST)    snapshot_carry_judgements.py OLD NEW, in place (match by detection key); must print 'CARRY:'
                              (snapshot_rechain_batch.sh:374-375: 'carry produced no report' holds the serve)
  hold_check(old, DST)        the HOLD rule of snapshot_rechain_batch.sh:376-407, IN PROCESS (the ssh heredoc printed
                              nothing once: DEFECT-BATCH-DRIVER-SSH-N-HEREDOC, ledger 1797): an old judged source that
                              reached no new source with a verdict outside HOLD_FP_VERDICTS holds the serve (G19); the
                              missed list <DST>/judgements/carry_missed.csv is written either way
  sublst_copy_journals        sublst_cumulative.sh:98-100 (cp -p of each journal into the build)
  sublst_carry_journals       design B (catalog_grouping.GROUPING 'design-b', item F.3; WAVE2 GROUPING): the page ids are the
                              grouping's identity names, so the journals are CARRIED by member detections, not copied
                              (lib/catalog/grouping_stage.carry_judgements); sublst_carry_between carries the lines journalled
                              on the old servers between the carry and the swap (append_between's design-B counterpart)
  (the swap itself)           sublst_cumulative.sh:101-105 renames U -> U.prev_<utc> and the build -> U; here the build is
                              placed as a new version of U and U switched to it (lib/serve/versions.py, sublst_build)
  append_between              sublst_cumulative.sh:108-120 (lines journalled on the old servers between copy and swap)
  merge_old_first             the same lines put before those the new run's pages wrote since (a catch-up made late)
  place_posted                the way back of the cumulative: where the labels given on a later version's own pages belong
  append_posted               in an earlier version, by their detections, else by position; and those lines appended
Each of the last four takes every file of serve.LABEL_FILES of a labels directory: the journal and merge_conflicts.jsonl.
"""
import calendar
import collections
import csv
import fnmatch
import functools
import glob
import json
import os
import shutil
import time

from exopipe.phase3.core import placement
from exopipe.phase3.core.record import Refusal
from exopipe.phase3.lib.serve import procs, scripts


def _S():
    from exopipe.phase3.config import CFG
    return CFG.serve


def latest_carry(journal):
    """Latest source-level verdict per source as the carry tools read the journal (snapshot_carry_judgements.py:57-69):
    a retract clears; only action 'classify' with scope 'source' counts."""
    last = {}
    with open(journal) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = r['source_id']
            if r.get('action') == 'retract':
                last.pop(key, None)
            elif r.get('scope') == 'source' and r.get('action') == 'classify':
                last[key] = r
    return last


def latest_driver(journal):
    """The batch driver's reader (snapshot_rechain_batch.sh:381-384): last record per source_id of scope 'source'
    (default 'source'), whatever its action."""
    J = {}
    for l in open(journal):
        r = json.loads(l)
        if r.get('scope', 'source') == 'source' and r.get('source_id'):
            J[r['source_id']] = r
    return J


def served_run_of_port(port, d=None):
    """The run served as ``port``: the --run of the two-port registry's entry p<port> (registry directory ``d``, default the
    production one serve.TWO_PORT_DIR, read only; snapshot_forced_gen5_serve_20261026.sh:28-29 cur_run - the review pages are
    registered since 2026-10-22), else of the review server listening on the port (exact pid; snapshot_rechain_batch.sh:369),
    or None."""
    from exopipe.phase3.lib.serve import register
    e = register.registered_entry(d or _S().TWO_PORT_DIR, f'p{port}')
    a = (e or {}).get('argv') or []
    i = a.index('--run') + 1 if '--run' in a else len(a)
    if i < len(a):
        return a[i]
    for pid in procs.listeners(port):
        info = procs.proc_info(pid)
        if procs.is_review_server(info):
            return procs.argv_value(info['argv'], '--run')
    return None


def journal_nonempty(path):
    return os.path.exists(path) and os.path.getsize(path) > 0


def _conflicts_nonempty(run, J):
    """the labels directory J of run holds conflicting verdicts (merge_conflicts.jsonl) - also with an empty journal"""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    return journal_nonempty(os.path.join(run, J, GS.MERGE_CONFLICTS))


def deep_catalogs(run, S):
    """The catalogue directories of a deep run's Stokes ``S`` pages: the main one and those of the multiples pages, retired or not."""
    from exopipe.phase3.lib.serve import retired, served_removals as SR
    return [os.path.join(run, sub) for cat, sub, _ in SR.SOURCE_DIRS if retired.CATALOGS.get(cat, cat) == S]


def deep_positions(run, S, lines, have):
    """The ``lines`` of a journal of the deep run ``run`` with a position for the judgements that store none (made before the page
    wrote it, or carried from an earlier run) under an id that is no page row (``have``): that of the row's band of the largest
    |S/N|, which is what the page writes, in the newest of the run's dated transient lists (catalog_incremental.
    TRANSIENT_LIST_NAME) that has a row of this name and Stokes. The other lines are unchanged."""
    from exopipe.phase3.config import CFG
    recs = [json.loads(x) for x in lines]
    want = {r.get('source_id') for r in recs if r.get('action') == 'classify' and {r.get('src_ra'), r.get('src_dec')} & {None, ''}}
    want, at = want - set(have), {}
    name = CFG.catalog_incremental.TRANSIENT_LIST_NAME.format(label='*', utc='[0-9]*T[0-9]*')
    for p in sorted(glob.glob(os.path.join(glob.escape(run), name)), key=lambda p: p.rsplit('_', 1)[1], reverse=True):
        best = {}
        if want - set(at):
            with open(p, newline='') as f:
                for r in csv.DictReader(x for x in f if not x.startswith('#')):
                    k = r['identity_id'] or r['source_id']
                    if r['stokes'] == S and k in want - set(at) and abs(float(r['best_snr'])) > best.get(k, (-1.0,))[0]:
                        best[k] = abs(float(r['best_snr'])), r['ra_deg'], r['dec_deg']
        at.update({k: dict(src_ra=v[1], src_dec=v[2]) for k, v in best.items()})
    return [json.dumps(dict(r, **at[r['source_id']])) if r.get('source_id') in at and r.get('action') == 'classify' and
            {r.get('src_ra'), r.get('src_dec')} & {None, ''} else x for x, r in zip(lines, recs)]


def deep_carry(old, U):
    """Carry the labels of the main pages of the deep run ``old`` to the run ``U`` (module text). Refusal (G18), nothing written, on
    a journal of U that is not empty, without the new catalogs, and when a label of real type would be dropped (GS.carry_judgements).
    Returns the report's lines, one per Stokes; the labels one by one are in carry_report.csv beside each journal."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    for S_ in ('V', 'I'):
        nj = os.path.join(U, f'judgements_{S_}', 'judgements.jsonl')
        if journal_nonempty(nj):
            raise Refusal(f'G18 carry preconditions: {nj} exists and is not empty - carry-over only seeds a run that has no journal')
    if not os.path.isdir(old):
        raise Refusal(f'G18 carry preconditions: no served run to carry from at {old}')
    out, todo = [], []
    for S_ in ('V', 'I'):
        J = os.path.join(old, f'judgements_{S_}', 'judgements.jsonl')
        lines = _lines(J)
        if not lines and not _conflicts_nonempty(old, f'judgements_{S_}'):
            out.append(f'{S_}: no label at {J} - nothing to carry')
            continue
        dirs, new = deep_catalogs(old, S_), _sublst_new_identities(U, S_)
        if not new:
            raise Refusal(f'G18 deep carry: no source catalogs of Stokes {S_} under {U} - run the pass first')
        members = GS.page_members(dirs)
        todo.append((S_, (J, members, new, os.path.join(U, f'judgements_{S_}'), os.path.basename(U.rstrip('/'))), dict(
            carried_from_run=os.path.basename(old.rstrip('/')), lines=deep_positions(old, S_, lines, members), old_catalogs=dirs,
            given_on=_sublst_given_on(old, S_, deep_catalogs))))
    for check in (True, False):                     # both Stokes pass before one is written
        for S_, args, kw in todo:
            try:
                n = GS.carry_judgements(*args, check=check, **kw)
            except GS.StageRefusal as e:
                raise Refusal(f'G18 deep carry, Stokes {S_}: {e}') from None
            if not check:
                out.append(f'CARRY {S_}: {n["judged_old"]} judged old sources ({n["placed_by_position"]} of them under a name that no '
                           f'row has any more, placed on one); {n["carried"]} new sources carried a judgement; {n["conflicts"]} '
                           f'conflicts left unjudged; {n["unmatched"]} old judgements reached no new detection; '
                           f'{n["real_replaced"]} labels of real type replaced by a newer one of the same row')
    return out


NOT_COPIED = ('carried_from_run', 'carried_by_position', 'new_source_detections', 'group_identity_id', 'note_correction',
              'note_correction_ts')               # fields of a label that tell how its own line came to be, not what it says


def moved_labels(old, new, journal_dirs, at=None, catalogs=deep_catalogs):
    """THE LABELS OF AN IN-PLACE DEEP PASS (read only): which carried copies the journals of the version ``new`` need so that every
    label given on the pages of the served version ``old`` shows on the page row it belongs to now. The journals go from version to
    version whole, a pass gives page rows new names, and a page shows a label only under its row's own id.
    Each label goes from its page row in ``old`` (its own, or for an id that is no row there the one the served-removals gate finds:
    grouping_stage._placed_judgements; of a row's several labels the last given) to the row of ``new`` that holds the most of that
    row's detections (_Matcher: same band, LST and date, within half a beam), on a tie to each of them. One that has no row in
    ``old`` goes by the detections of the earlier version it was given on, else by its position, when that names one row
    (rows_at). Where the row does not show that label under its own id already, a copy is due: the label as the reviewer gave it,
    their time included, with the row's id and position, ``carried_from_source`` (the id it repeats), ``carried_from_line`` (the
    line of this journal, from 1), ``carried_ts`` and ``shared_detections``. Labels of several rows of ``old`` that disagree about
    one row of ``new`` make a record of merge_conflicts.jsonl, as in carry_judgements, and no copy: the page shows them all, marked
    AMBIGUOUS. An unsettled record of the old version goes with its row in the same way.
    ``at``: the run whose journals are read (default ``new``); ``catalogs``: the function giving new's catalogue directories.
    Returns dict(copies={journal: [record]}, conflicts={journal: [record]}, lost=[a label of real type whose row of ``old`` has no row
    in ``new``], off=[any other label without a row]); the last two dict(journal, id, label, row, keys: the row's source keys)."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve import retired, served_removals as SR, tenmin_page_losses as PL
    utc = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out, pages = dict(copies={}, conflicts={}, lost=[], off=[]), {}
    for J in journal_dirs:
        path, theirs = (os.path.join(run, J, 'judgements.jsonl') for run in (at or new, old))
        lines, had = _lines(path), set(_lines(theirs))
        st = GS.read_journal(None, lines=lines)            # what the pages show
        line_of, shows, _had = GS.label_lines(lines)
        lines = [x for x in lines if x in had]             # (not those written for new: they are under its rows' ids)
        open_ = GS._open_conflicts(theirs, GS.read_journal(None, lines=lines))
        if not st and not open_:
            continue
        S = next((S for S in 'IV' for x in PL.JOURNALS if fnmatch.fnmatchcase(J, x.format(S=S))), None)
        if S is None:
            raise Refusal(f'the labels of {path}: the name of the directory gives no Stokes ({", ".join(PL.JOURNALS)}), so the page '
                          f'rows they belong to are not known')
        if S not in pages:
            keys, show = collections.defaultdict(list), {}
            for cat, sub, _ in SR.SOURCE_DIRS:
                for r in GS._survivor_rows(os.path.join(old, sub)).values() if retired.CATALOGS.get(cat, cat) == S else ():
                    keys[GS._page_id(r)].append(SR.source_key(cat, r['band'], r['source_id']))
            for r in (r for d in catalogs(new, S) for r in GS._survivor_rows(d).values()):
                if abs(float(r['best_snr'])) > abs(float(show.get(GS._page_id(r), {'best_snr': -1})['best_snr'])):
                    show[GS._page_id(r)] = r               # the band row whose position the page shows
            pages[S] = (GS.page_members(deep_catalogs(old, S)), keys, show, GS._Matcher(
                [dict(d, page=pg) for pg, dets in GS.page_members(catalogs(new, S)).items() for d in dets]))
        was, keys, show, match = pages[S]
        given_on, lines = _sublst_given_on(old, S, deep_catalogs), deep_positions(old, S, lines, was)
        label, _at, _row, newest = GS._placed_judgements(lines, GS.read_journal(None, lines=lines), was, deep_catalogs(old, S),
                                                         given_on)
        stored = {row: newest.get(row, row) for row in label}       # row -> the id its label is stored under
        says = {row: ([dict({k: label[row].get(k) or '' for k in GS._VERDICT_KEYS + ('judge_note',)}, source=stored[row],
                            identity=label[row].get('group_identity_id', ''), ts=label[row].get('ts', ''))] if row in label else [])
                + list(open_.get(row, {}).get('verdicts', [])) for row in {*label, *open_}}
        says = {row: vs for row, vs in says.items() if vs}              # (a conflict taken back lists no verdict)
        to = {}                                            # row -> {page row of new: 'held/all' detections}
        for row in says:
            n = collections.Counter(pg for d in was.get(row, ()) for pg in {x['page'] for x in match(d)})
            to[row] = {pg: f'{row}:{k}/{len(was[row])}' for pg, k in n.items() if k == max(n.values())}
        far = {row: r for row, r in label.items() if row not in was}
        for row, (found, _near) in (GS.rows_at(far, catalogs(new, S), given=given_on(far)) if far else {}).items():
            if len(found) == 1 or found and found[0]['row_detections']:
                to[row] = {x['position_row']: x['row_detections'] and f'{row}:{x["row_detections"]}' for x in found}
        for row in sorted(says):
            if not to[row] and (row in was or row not in show):
                real = {v.get('judge_confidence') for v in says[row]} & set(GS.REAL_VERDICTS)
                out['lost' if real and row in was else 'off'].append(dict(
                    journal=J, id=stored.get(row, row), row=row if row in was else '', keys=keys.get(row, []),
                    label='|'.join(v.get('judge_confidence') or '' for v in says[row])))
        shown = {shows[s0]: row for row, s0 in stored.items()}      # a label -> the row it belongs to
        rows_of = collections.defaultdict(set)
        for row in to:
            for pg in to[row]:
                rows_of[pg].add(row)
        kept = {GS._conflict_key(json.loads(x)) for x in _lines(os.path.join(at or new, J, GS.MERGE_CONFLICTS))}
        copies, conflicts = [], []
        for pg in sorted(rows_of):
            has = shows.get(pg)                            # the label the row shows under its own id already
            rows = sorted(rows_of[pg] | ({shown[has]} if has in shown else set()))
            gid = show[pg].get('group_identity_id') or ''
            if len({GS._vnorm(v) for row in rows for v in says[row]}) > 1:
                said = {GS._vnorm(v) + (v.get('source', ''), str(v.get('ts', ''))): v for row in rows for v in says[row]}
                rec = dict(ts=utc, origin='carry', source_id=pg, group_identity_id=gid, run_id=os.path.basename(new.rstrip('/')),
                           verdicts=list(said.values()))
                conflicts += [rec] if GS._conflict_key(rec) not in kept else []
            elif has not in shown:
                row = max((row for row in rows if row in label), key=lambda row: line_of[shows[stored[row]]])
                s0 = shows[stored[row]]                    # (of a copy the label it repeats)
                r = {k: v for k, v in st[stored[row]].items() if k not in NOT_COPIED}
                r.update(source_id=pg, presentation_id='p1', judge_note=GS.human_note(r.get('judge_note', '')),
                         src_ra=show[pg]['ra'], src_dec=show[pg]['dec'], carried_from_source=s0, carried_ts=utc,
                         shared_detections=to[row][pg], **{GS.COPIED_LINE: line_of[s0][1] + 1},
                         **({'group_identity_id': gid} if gid else {}))
                copies.append(r)
        out['copies'].update({J: copies} if copies else {})
        out['conflicts'].update({J: conflicts} if conflicts else {})
    return out


def moved_refusals(moved, approved, known=None):
    """[line] for each label of real type in ``moved`` (moved_labels) whose page row has no successor: unless the row's removal is in
    ``approved`` (served_removals.approvals) and, with ``known`` (the ``moved`` that the gate's pass saw), the label was there then:
    one given since was not weighed by it."""
    seen = None if known is None else {(x['journal'], x['id'], x['label']) for x in known['lost']}
    return [f'{x["id"]} ({x["label"]}, {x["journal"]}): no page row of the new version holds a detection of its page row {x["row"]}'
            + ('' if not set(x['keys']) & set(approved) else ', whose removal was approved before this label was given')
            for x in moved['lost'] if not set(x['keys']) & set(approved)
            or seen is not None and (x['journal'], x['id'], x['label']) not in seen]


def moved_text(moved):
    """[line] of what moved_labels found, one or more a journal: how many labels go to a row of another name, and those that have no
    row; the labels of real type and the rows that become AMBIGUOUS by name."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS

    def kinds(xs):
        return ', '.join(f'{n} {k}' for k, n in sorted(collections.Counter(x['label'] for x in xs).items()))
    out = []
    for J in sorted({*moved['copies'], *moved['conflicts'], *(x['journal'] for x in moved['lost'] + moved['off'])}):
        copies = moved['copies'].get(J, [])
        n = {k: len({r['carried_from_source'] for r in copies if (r['judge_confidence'] in GS.REAL_VERDICTS) == k}) for k in (True, False)}
        out.append(f'labels of {J}: {n[True] + n[False]} belong to a page row of another id now, {len(copies)} copies under the ids of '
                   f'those rows; {n[True]} of real type' + ''.join(
                       f'{", " if i else ": "}{r["carried_from_source"]} -> {r["source_id"]} ({r["judge_confidence"]})' for i, r in
                       enumerate(r for r in copies if r['judge_confidence'] in GS.REAL_VERDICTS)))
        out += [f'labels of {J}: {r["source_id"]} is AMBIGUOUS, its labels disagree: ' + ', '.join(
            f'{v.get("source")} {v.get("judge_confidence")}' for v in r['verdicts']) for r in moved['conflicts'].get(J, [])]
        lost, off = ([x for x in moved[k] if x['journal'] == J] for k in ('lost', 'off'))
        gone, none = ([x for x in off if bool(x['row']) == k] for k in (True, False))
        out += [f'labels of {J}: {x["id"]} ({x["label"]}): its page row {x["row"]} is approved to leave, no row shows the label'
                for x in lost]
        out += [f'labels of {J}: {len(gone)} of rows that leave the pages: {kinds(gone)}'] if gone else []
        out += [f'labels of {J}: {len(none)} had no page row before either: {kinds(none)}' + ''.join(
            f'; {x["id"]} ({x["label"]})' for x in none if set(x['label'].split('|')) & set(GS.REAL_VERDICTS))] if none else []
    return out


def write_moved(run, moved):
    """Append the copies and the conflicting verdicts of ``moved`` (moved_labels) to the label files of the version ``run``, one rename
    a file as in _merge; no line that is there changes. The caller holds the journal locks, has asked moved_refusals about every
    journal before, and switches to ``run`` only when all of it is written. Returns {journal: copies written}."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    for name, what in (('judgements.jsonl', 'copies'), (GS.MERGE_CONFLICTS, 'conflicts')):
        for J, recs in moved[what].items():
            _write_lines(os.path.join(run, J, name), _lines(os.path.join(run, J, name)) + [json.dumps(r) for r in recs])
    return {J: len(recs) for J, recs in moved['copies'].items()}


def snapshot_carry(old, DST, log_path=None, unit=None):
    """Run snapshot_carry_judgements.py OLD DST (the new journal must not exist). Returns the 'CARRY:' line."""
    nj = os.path.join(DST, 'judgements', 'judgements.jsonl')
    if journal_nonempty(nj):
        raise Refusal(f'G18 carry preconditions: {DST} already has a journal - not overwritten (snapshot_rechain_batch.sh:373)')
    res = scripts.run('snapshot_carry', [old, DST], log=log_path, unit=unit)
    cr = [l for l in res.tail.splitlines() if l.startswith('CARRY:')]
    if res.rc != 0 or not cr:
        raise Refusal(f'G18 snapshot carry: rc {res.rc}, ' + ('no CARRY report' if not cr else '') + f' - '
                      f'{scripts.last_line(res.tail)} - servers untouched')
    return cr[-1]


def hold_check(old, new, reader=None):
    """Write <new>/judgements/carry_missed.csv and return (not-FP list ['source (verdict)'], n missed rows)."""
    S = _S()
    reader = reader or S.HOLD_JOURNAL_READER
    oj = os.path.join(old, 'judgements', 'judgements.jsonl')
    J = latest_carry(oj) if reader == 'carry' else latest_driver(oj)
    FPV = set(S.HOLD_FP_VERDICTS)
    reached = set()
    for r in csv.DictReader(open(os.path.join(new, 'judgements', 'carry_report.csv'))):
        for x in r['old_sources'].split(';'):
            if x:
                reached.add(x.split(':')[0])
    notfp, n = [], 0
    with open(os.path.join(new, 'judgements', 'carry_missed.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['old_source', 'judge_confidence', 'judge_fp_reason', 'class', 'judge_note'])
        for s, r in sorted(J.items()):
            if s in reached:
                continue
            c = r.get('judge_confidence', '')
            cl = 'FP verdict' if c in FPV else 'NOT an FP verdict'
            if c not in FPV:
                notfp.append('%s (%s)' % (s, c))
            w.writerow([s, c, r.get('judge_fp_reason', ''), cl, (r.get('judge_note') or '')[:S.HOLD_NOTE_CHARS]])
            n += 1
    return notfp, n


def sublst_copy_journals(src_run, B, journals=None):
    """mkdir -p B/J; cp -p src/J/judgements.jsonl B/J/ for every journal (sublst_cumulative.sh:98-100; ``journals``: the
    journal directories, default serve.SUBLST_JOURNALS - the deep run's are versions.journal_dirs), and the conflicts file
    beside it (serve.LABEL_FILES). Returns the copied journals [(source, copy)]."""
    out = []
    for J in (_S().SUBLST_JOURNALS if journals is None else journals):
        os.makedirs(os.path.join(B, J), exist_ok=True)
        for f in _S().LABEL_FILES:
            a, b = os.path.join(src_run, J, f), os.path.join(B, J, f)
            if os.path.isfile(a):
                shutil.copy2(a, b)
                if f == 'judgements.jsonl':
                    out.append((a, b))
    return out


def _sublst_stokes(J):
    """the Stokes of a sub-LST journal directory (judgements_<S>[_multi])"""
    return J.split('_')[1][0]


def _sublst_old_catalogs(src, S):
    """the catalogue directories of the served run's Stokes pages: its views source_catalogs_<S> and source_catalogs_<S>_multi"""
    return [os.path.join(src, f'source_catalogs_{S}'), os.path.join(src, f'source_catalogs_{S}_multi')]


def _sublst_old_members(src, S):
    """{page id: [cand_id]} of the served run's Stokes pages (the membership the judgements were made on)"""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    return GS.page_members(_sublst_old_catalogs(src, S))


@functools.lru_cache(maxsize=16)
def _version_rows(run, S, stamp, catalogs=_sublst_old_catalogs):
    """({page id: {(RA, Dec) in deg of its band rows}}, {page id: [detection]}) of a served version (``stamp``: the times of
    its catalogue directories, so that a replaced directory is read again)"""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    at = collections.defaultdict(set)
    for r in (r for d in catalogs(run, S) for r in GS._survivor_rows(d).values()):
        at[GS._page_id(r)].add((float(r['ra']), float(r['dec'])))
    return dict(at), GS.page_members(catalogs(run, S))


def _sublst_earlier(run):
    """[run directory]: the versions the 10-minute pages showed before the version ``run``, newest first: those switched to
    under the versions root, then those production's swap left beside it (<name>.prev_<UTC>)."""
    from exopipe.phase3.lib.serve import versions
    real = os.path.realpath(run)
    root = os.path.dirname(os.path.dirname(real))
    if root.endswith(_S().RUN_VERSIONS_SUFFIX):
        U, vid = root[:-len(_S().RUN_VERSIONS_SUFFIX)], os.path.basename(os.path.dirname(real))
        out = [v.run for v in versions.all_versions(U) if v.vid < vid and versions.ever_served(v)]
    else:
        U, out = real, []
    return out[::-1] + sorted((p for p in glob.glob(glob.escape(U) + '.prev_*') if os.path.isdir(p)), reverse=True)


def _sublst_given_on(run, S, catalogs=_sublst_old_catalogs):
    """``given_on`` of a carry from the version ``run`` (grouping_stage._placed_judgements): a function {id: label} -> {id: the
    detections of the page row the label was given on}. That row is known when an earlier version still on disk has a page row
    of the label's name with a band row at exactly the label's stored position, which the page copied from it; the newest such
    version counts. ``catalogs``: the function that gives a version's catalogue directories (a deep run's: deep_catalogs)."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS

    def given(labels):
        want, out = {}, {}
        for s0, r in labels.items():
            if not {r.get('src_ra'), r.get('src_dec')} & {None, ''}:
                want[s0] = float(r['src_ra']), float(r['src_dec'])
        for v in _sublst_earlier(run) if want else ():
            at, members = _version_rows(v, S, tuple(os.stat(d).st_mtime_ns for d in catalogs(v, S) if os.path.isdir(d)), catalogs)
            for s0 in sorted(set(want) & set(at)):
                if any(max(abs(ra - want[s0][0]), abs(de - want[s0][1])) <= GS.SAME_DEG for ra, de in at[s0]):
                    out[s0] = members.get(s0, [])
                    del want[s0]
            if not want:
                break
        return out
    return given


def _sublst_new_identities(B, S):
    """{cand_id: (identity name, stable ID)} of the build's design-B catalogues of the Stokes (source_catalogs_<S>_sb, _wb)"""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    return GS.identities_of_catalogs([os.path.join(B, f'source_catalogs_{S}_{t}') for t in ('sb', 'wb')])


def _sublst_why_left(old, new, S):
    """``explain`` of a carry from the served run old to new (grouping_stage.carry_judgements): why each served detection is on
    no page of new (tenmin_removals.why_left). Only a refusal asks it, and nothing it meets may stand in the refusal's place:
    a reason that cannot be read is said to be so, with the error."""
    def why(cands):
        from exopipe.phase3.lib.serve import tenmin_removals as TR
        try:
            return TR.why_left(old, new, S, cands)
        except Exception as e:
            return {c: f'reason not read ({type(e).__name__}: {e})' for c in cands}
    return why


def sublst_journal_snapshot(src_run):
    """{journal: its lines} of every sub-LST journal of src_run that exists - the CUT the seed carry starts from (the caller
    holds the run's journal locks, versions.journal_locks: no label write is half done in it)."""
    out = {}
    for J in _S().SUBLST_JOURNALS:
        a = os.path.join(src_run, J, 'judgements.jsonl')
        if os.path.isfile(a):
            with open(a) as f:
                out[J] = f.read().splitlines()
    return out


def sublst_carry_maps(old_run, new_run):
    """{Stokes: (old page members of old_run, new identities of new_run)} for the Stokes of every non-empty journal or
    conflicts file of old_run - the catalogues and member maps a design-B carry reads, loaded BEFORE the journal locks are
    taken (only the journal read and the append run under them)."""
    out = {}
    for J in _S().SUBLST_JOURNALS:
        S = _sublst_stokes(J)
        a = os.path.join(old_run, J, 'judgements.jsonl')
        if S not in out and (journal_nonempty(a) or _conflicts_nonempty(old_run, J)):
            out[S] = (_sublst_old_members(old_run, S), _sublst_new_identities(new_run, S))
        if S in out and os.path.exists(a):              # the earlier versions a renamed row's label needs: read here, kept
            from exopipe.phase3.lib.catalog import grouping_stage as GS
            with open(a) as f:
                _sublst_given_on(old_run, S)({k: r for k, r in GS.read_journal(None, lines=f).items() if k not in out[S][0]})
    return out


def sublst_carry_journals(src_run, B, snapshot=None, maps=None):
    """Design B: carry each journal of the served run src_run into the build B by member detections (grouping_stage.
    carry_judgements; production's carry report beside each journal: carried, CONFLICT - not carried, reached no new
    detection), with the unsettled conflicts beside it - also when the journal itself is empty. A judgement whose id is no
    page row of src_run is placed on one first, by the detections it was given on (_sublst_given_on) or its stored position, and
    a real-type one that would be dropped refuses (its ``old_catalogs``). ``snapshot``: the journals' lines read under the
    journal locks (sublst_journal_snapshot; default: read here); ``maps``: sublst_carry_maps(src_run, B) (default: loaded
    here). Returns ({journal: counts}, {journal: number of source lines carried}) - the second is where sublst_carry_between
    starts."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    out, marks, cache = {}, {}, dict(maps or {})
    for J in _S().SUBLST_JOURNALS:
        os.makedirs(os.path.join(B, J), exist_ok=True)
        a = os.path.join(src_run, J, 'judgements.jsonl')
        if snapshot is not None:
            lines = snapshot.get(J) or []
        else:
            lines = open(a).read().splitlines() if os.path.exists(a) else []
        if not any(x.strip() for x in lines) and not _conflicts_nonempty(src_run, J):
            continue
        S = _sublst_stokes(J)
        if S not in cache:
            cache[S] = (_sublst_old_members(src_run, S), _sublst_new_identities(B, S))
        try:
            out[J] = GS.carry_judgements(a, cache[S][0], cache[S][1], os.path.join(B, J), os.path.basename(B.rstrip('/')),
                                         carried_from_run=os.path.basename(src_run.rstrip('/')), lines=lines,
                                         old_catalogs=_sublst_old_catalogs(src_run, S),
                                         explain=_sublst_why_left(src_run, B, S), given_on=_sublst_given_on(src_run, S))
        except GS.StageRefusal as e:
            raise Refusal(f'G18 design-B journal carry {J}: {e}') from None
        marks[J] = len(lines)
    return out, marks


def sublst_carry_between(P, U, marks, maps=None, check=False):
    """Design B: the lines journalled on the old servers (journals of P) after the carry point (marks: the number of lines the
    seed carry read) - append_between's design-B counterpart. Every new identity those lines' old pages reach is RE-DERIVED
    from the FULL old journal, in order (review 2026-11-04, F1: classify / retract / classify ends as the last action says; a
    label that now disagrees with a carried one is a CONFLICT row and a retract, never an override); grouping_stage.
    carry_judgements(append=True), which also carries the unsettled conflicts of P's conflicts file: a journal without new
    lines is therefore skipped only when that file is empty too (a conflict U already holds is not written twice). ``maps``:
    sublst_carry_maps(P, U's version) loaded before the journal locks (default: loaded here, only for a journal that is
    carried). ``check``: write nothing; Refusal when one of those lines leaves a real-type label that reaches no page row of
    U (the switch asks this before it switches, under the same locks). Returns {journal: counts}."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    out, maps = {}, dict(maps or {})
    for J in _S().SUBLST_JOURNALS:
        a = os.path.join(P, J, 'judgements.jsonl')
        lines = open(a).read().splitlines() if os.path.exists(a) else []
        since = marks.get(J, 0)
        if not any(l.strip() for l in lines[since:]) and not _conflicts_nonempty(P, J):
            continue
        S = _sublst_stokes(J)
        if S not in maps:
            maps[S] = (_sublst_old_members(P, S), _sublst_new_identities(U, S))
        try:
            out[J] = GS.carry_judgements(a, maps[S][0], maps[S][1], os.path.join(U, J),
                                         os.path.basename(U.rstrip('/')), carried_from_run=os.path.basename(P.rstrip('/')),
                                         lines=lines, append=True, since=since, old_catalogs=_sublst_old_catalogs(P, S),
                                         check=check, explain=_sublst_why_left(P, U, S), given_on=_sublst_given_on(P, S))
        except GS.StageRefusal as e:
            raise Refusal(f'G18 design-B journal carry {J}: {e}') from None
    return out


def append_between(P, U, journals=None):
    """Append to U's journals the lines of P's journals they lack (exact lines, journal order; sublst_cumulative.sh:110-119;
    ``journals`` as sublst_copy_journals), and those of the conflicts file (serve.LABEL_FILES). The carried copies among them
    (moved_labels) are left out: they are under the ids of P's page rows, and U has the labels they repeat. Returns {journal: n
    appended} (journal lines)."""
    return _merge(P, U, journals, lambda old, new, lacks: new + lacks, _own_line)


def _own_line(J, x):
    """The label line ``x``, None for a carried copy (moved_labels). Its text is asked: a line that is no JSON goes on as it is."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    return None if f'"{GS.COPIED_LINE}": ' in x else x


def merge_old_first(P, U, journals=None):
    """As append_between, for a catch-up made after pages of U may have written: P's lines, then U's lines that P lacks - the
    labels in the order they were posted (a page shows a source's last one)."""
    def order(old, new, lacks):
        seen = set(old)
        return old + [x for x in new if x not in seen]
    return _merge(P, U, journals, order, _own_line)


APART_ARCMIN = 5.0              # the way back names each label whose row in the earlier version is farther than this from its page


def _page_positions(cat_dirs):
    """{page id: (RA, Dec) in deg}: the position each page of the catalogue directories shows, its largest-S/N band row's"""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    best = {}
    for r in (r for d in cat_dirs for r in GS._survivor_rows(d).values()):
        snr = abs(float(r['best_snr']))
        if snr > best.get(GS._page_id(r), (-1.0,))[0]:
            best[GS._page_id(r)] = (snr, float(r['ra']), float(r['dec']))
    return {k: v[1:] for k, v in best.items()}


def place_posted(P, R, since, journals):
    """THE WAY BACK of the sub-LST cumulative, read only: where the labels GIVEN ON the pages of version P (served since UTC
    ``since``) belong in the earlier version R. The lines a design-B carry wrote into P (carried_from_run,
    retract_carried_from_run) stay behind: they are R's own labels under P's page ids, and a retract among them, for a conflict
    in P, would take a label of R away.
    A page id may name another source in R. So a label goes where the switch's own carry would put it: to the page row of R
    that holds the detections of its page row in P (grouping_stage._Matcher: same band, LST and date, within half a beam); when
    R holds none of them, to the page row that grouping_stage.rows_at finds (for a label under a name P does not have, by the
    detections of the earlier version it was given on; else at its stored position). A
    line keeps its text when that row has the same id, else it takes the row's id and says where it comes from. A label that
    reaches no row of R, or several, is not placed: its line is kept in R's journal when its id is no page row of R (it shows
    on no page, and the next build's carry looks for its row by position), else only in the report, for there it would show on
    another source. Several page rows of P can be one row of R, which shows one label: verdicts that differ, a real-type one
    among them (carried to P or given there), are not placed for the later to replace the other, they are reported as
    unplaced; and a retraction on one of those pages takes no label of another away.
    Returns ({journal: {line: the line R gets, or None}}, {journal: {page id: dict(label, rows, lines not kept)} of those not
    simply kept}, [the real-type labels among the unplaced ones, in words]). A detection both pages hold can lie far from the
    position either page shows: a label that lands on a row more than APART_ARCMIN from its page is in the report, whatever its
    id, with ``apart``: dict(label_at, row_at: the two positions, RA and Dec in deg; arcmin; detections: those they share, []
    when the row was found by position)."""
    from exopipe.phase3.core import astrometry
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from_ = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(calendar.timegm(time.strptime(since, '%Y-%m-%dT%H:%M:%SZ')) - 600))
    out, report, lost, pages = {}, {}, [], {}
    for J in journals:
        path = os.path.join(P, J, 'judgements.jsonl')
        recs = {x: json.loads(x) for name in _S().LABEL_FILES for x in _lines(os.path.join(P, J, name))}
        recs = {x: r for x, r in recs.items() if not ('carried_from_run' in r or 'retract_carried_from_run' in r
                                                      or str(r.get('ts') or since) < from_)}
        if not recs:                                       # (10 minutes: a label's time is its sending, not its writing)
            continue
        S = _sublst_stokes(J)
        if S not in pages:
            there = _sublst_old_members(R, S)
            pages[S] = (_sublst_old_members(P, S), set(there),
                        GS._Matcher([dict(d, page=pg) for pg, dets in there.items() for d in dets]),
                        _page_positions(_sublst_old_catalogs(P, S)), _page_positions(_sublst_old_catalogs(R, S)))
        old, there, match, at_P, at_R = pages[S]
        final = GS.read_journal(None, lines=_lines(path))
        open_ = GS._open_conflicts(path, final)
        last = {}                                          # page id -> its last label given on P that holds a position
        for r in recs.values():
            if r.get('src_ra') or r.get('source_id') not in last:
                last[r.get('source_id')] = r
        held = {s0: ([final[s0]] if s0 in final else []) + (open_.get(s0) or {}).get('verdicts', [])
                for s0 in (*last, *(s for s in (*final, *open_) if s not in last))}
        given = set(last)                                  # the other judged pages of P: what a row of R shows of them counts
        last.update({s0: final.get(s0) or open_[s0] for s0 in held if s0 not in given})
        rows = {s0: sorted({n['page'] for d in old.get(s0, ()) for n in match(d)}) for s0 in last}
        far = {s0: r for s0, r in last.items() if not rows[s0]}
        known = _sublst_given_on(P, S)({s0: r for s0, r in far.items() if s0 not in old}) if far else {}
        for s0, (found, _near) in (GS.rows_at(far, _sublst_old_catalogs(R, S), given=known) if far else {}).items():
            rows[s0] = [x['position_row'] for x in found]
        beside = {s0: [s for s in held if s != s0 and held[s] and rows[s0][0] in rows[s]] if len(rows[s0]) == 1 else []
                  for s0 in given}                         # the other judged pages of P that are the same row of R
        apart = {}
        for s0 in (s for s in given if len(rows[s]) == 1 and (held[s] or not beside[s])):
            a = at_P.get(s0) or (float(last[s0]['src_ra']), float(last[s0]['src_dec']))
            sep = float(astrometry.sep_arcmin(*a, *at_R[rows[s0][0]]))
            if not sep <= APART_ARCMIN:
                apart[s0] = dict(label_at=list(a), row_at=list(at_R[rows[s0][0]]), arcmin=round(sep, 2), detections=[
                    d['cand_id'] for d in old.get(s0, ()) if any(n['page'] == rows[s0][0] for n in match(d))])
        out[J] = {}
        for x, r in recs.items():
            s0 = r.get('source_id')
            if beside[s0] and not held[s0]:                # retracted: the row keeps the label of the other page
                out[J][x] = None
            elif len(rows[s0]) != 1:
                out[J][x] = None if s0 in there else x
            elif rows[s0] == [s0]:
                out[J][x] = x
            else:                                          # (no time of its own: a repeated way back finds the line there)
                mark = 'retract_carried_from_run' if r.get('action') == 'retract' else 'carried_from_run'
                out[J][x] = json.dumps(dict(r, source_id=rows[s0][0], carried_from_source=s0,
                                            **{mark: os.path.basename(P.rstrip('/'))}))
        label_of = {s0: '|'.join(v.get('judge_confidence') or '' for v in h) or 'retracted' for s0, h in held.items()}
        for s0 in sorted((s for s in given if rows[s] != [s] or beside[s] or s in apart), key=str):
            label = label_of[s0]
            said = {v.get('judge_confidence') for s in (s0, *beside[s0]) for v in held[s]}
            report.setdefault(J, {})[s0] = dict(label=label, rows=rows[s0], lines=[x for x, r in recs.items()
                                                                                  if r.get('source_id') == s0 and not out[J][x]],
                                                 **({'apart': apart[s0]} if s0 in apart else {}))
            if beside[s0] and held[s0] and len(said) > 1 and said & set(GS.REAL_VERDICTS):
                lost.append(f'{s0} ({label}) of {path}: the page row {rows[s0][0]}, with another label than '
                            + ', '.join(f'{s} ({label_of[s]})' for s in beside[s0]))
            if len(rows[s0]) != 1 and any(v.get('judge_confidence') in GS.REAL_VERDICTS for v in held[s0]):
                lost.append(f'{s0} ({label}) of {path}: ' + (f'{len(rows[s0])} page rows ({", ".join(rows[s0])})' if rows[s0]
                                                             else 'no page row'))
    return out, report, lost


def append_posted(P, R, journals, lines):
    """The labels given on version P into the journals of the earlier version R as place_posted placed them (``lines``), the
    newest last. Returns {journal: lines appended}."""
    return _merge(P, R, journals, lambda old, new, lacks: new + lacks, lambda J, x: lines.get(J, {}).get(x))


def _merge(P, U, journals, order, line_of=None):
    """Each label file of U that lacks a line of P's written anew as ``order(P's lines, U's lines, the lines U lacks)``, by
    one rename (placement.atomic): a process killed at any moment leaves the old file or the new one, never part of a line.
    With ``line_of`` P's line counts as line_of(journal, line), and not at all where that is None (a line U has already is kept).
    Returns {journal: journal lines U lacked}."""
    out = {}
    for J in (_S().SUBLST_JOURNALS if journals is None else journals):
        for name in _S().LABEL_FILES:
            a, b = os.path.join(P, J, name), os.path.join(U, J, name)
            if not os.path.exists(a):
                continue
            old, new = _lines(a), _lines(b)
            have = set(new)
            old = old if line_of is None else [y or x for y, x in ((line_of(J, x), x) for x in old) if y or x in have]
            lacks = [x for x in old if x not in have]
            if lacks:
                os.makedirs(os.path.dirname(b), exist_ok=True)
                _write_lines(b, order(old, new, lacks))
            out[J] = out.get(J, 0) + (len(lacks) if name == 'judgements.jsonl' else 0)
    return out


def _write_lines(path, lines):
    """The label file ``path`` written anew with ``lines``, by one rename."""
    with placement.atomic(path, tag='labels') as tmp, open(tmp, 'w') as f:
        f.write('\n'.join(lines) + '\n')
        f.flush()
        os.fsync(f.fileno())


def _lines(path):
    """The lines of a label file, blank ones left out; [] when there is none."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [x for x in f.read().splitlines() if x.strip()]


def resolve_carry_from(plan, spec):
    """The run to carry judgements from. A path is taken as given. 'served' = the run the tier's first page serves: in a
    production plan the last served_page record of that page, else the run of its production registry entry (or of a review
    server on its port; served_run_of_port); in a parity plan the page's PRODUCTION entry, read only (the parity records
    describe parity runs). Refuses (G18) when nothing is served or the source is the run itself."""
    if spec != 'served':
        old = os.path.abspath(spec)
    else:
        first = plan.first_page()
        old = None
        if not plan.parity and os.path.exists(first.record_path()):
            with open(first.record_path()) as f:
                old = json.load(f).get('run')
        if not old:
            old = served_run_of_port(first.port_cfg)
        if not old:
            raise Refusal(f'G18 carry preconditions: no run served on {first.port_cfg} to carry judgements from - servers '
                          f'untouched (snapshot_rechain_batch.sh:370)')
    if not os.path.isdir(old):
        raise Refusal(f'G18 carry preconditions: the carry source {old} is not a directory')
    if plan.U and os.path.realpath(old) == os.path.realpath(plan.U):
        raise Refusal(f'G18 carry preconditions: the carry source is the run being served ({old})')
    return old
