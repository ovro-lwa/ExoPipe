"""Judgement journals: carry to a newly served run, the HOLD rule, and the sub-LST copy / swap / append.

  deep_carry(old, U)          a deep run's labels to a run served anew, by member detections (grouping_stage.carry_judgements, the
                              rule of deep_carry_judgements.py: same LST, band and night, within half a beam); a label under a
                              name that no row has any more goes to its row by position first, as in sublst_carry_journals
  moved_labels, write_moved   the labels of an in-place deep pass, whose journals go whole from version to version while the page
                              rows get new names: lines are added so that each page row shows the label of its source, no other
  returned_labels             the same for the way back from such a pass: the earlier version shows what it showed, and the labels
                              given since on its rows of the same detections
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
              'note_correction_ts', 'shared_detections', 'last_page')      # fields of a label that tell how its own line came to be
TAKEN_BACK, MOVED = 'retracted', 'moved'       # ``carried_as`` of a carried retraction: the reviewer's own, which goes with its row;
#                                                or the end of what an id says that belongs to no row of that id
ON_ROWS = 'labels_on_their_rows'               # the seal's check of a version whose labels a pass has put on its rows
Shown = collections.namedtuple('Shown', 'since line verdicts')       # what a page shows (_states)


def _own_line(J, x):
    """The label line ``x``, None for one that a deep pass or a way back wrote (_corrections: it has ``carried_ts``). Every other line,
    also a repeated label with its note corrected, goes from version to version as it is. The text is asked first: a line that is
    no JSON goes on."""
    return None if '"carried_ts": ' in x and not json.loads(x).get('note_correction_ts') else x


def _numbers(lines):
    """{line: its number, from 1} of the ``lines`` of a journal. Of a line that stands there twice (a label sent twice within a second) the
    last one counts, as in grouping_stage.label_lines."""
    return {x: i for i, x in enumerate(lines, 1)}


def _conflicts(conflicts, place):
    """{id: its last record} of the lines of a conflicts file. As on the page (label_identity.ambiguous_html) a record counts for the page
    row of its id and for that of its identity (``place``, _Pages: group_identity_id); for neither, it stays under its id."""
    out, row_of = {}, {x['group_identity_id']: pg for pg, x in place.items() if x.get('group_identity_id')}
    for r in map(json.loads, conflicts):
        s0, row = r.get('source_id'), row_of.get(r.get('group_identity_id'))
        out.update(dict.fromkeys(({s0} if s0 in place or not row else set()) | ({row} if row else set()), r))
    return out


def _states(lines, conflicts, place):
    """What the page of each id shows, from the lines of a journal and of its conflicts file (_conflicts): {id: Shown}. ``line``: the
    text of the reviewer's line that says it (for a carried line the one it names): a label, or the retraction that took the label
    back, which goes with its row as a label does. ``since``: the number of the line it was given on, from 0. ``verdicts``: None, or
    those of the merge conflict that marks the page AMBIGUOUS (``line`` is None then). An id that says nothing is left out."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve.label_identity import conflict_settled
    out = {}
    for i, r in enumerate(map(json.loads, lines)):
        if r.get('action') == 'retract':
            k = r[GS.COPIED_LINE] - 1 if 'carried_as' in r else i
            out[r.get('source_id')] = None if r.get('carried_as') == MOVED else Shown(k, lines[k], None)
    out.update({s0: Shown(since, lines[k], None) for s0, (since, k) in GS.label_lines(lines).items()})
    label = GS.read_journal(None, lines=lines)
    for s0, r in _conflicts(conflicts, place).items():     # (one taken back lists no verdict)
        if r['verdicts'] and not conflict_settled(r, [label[s0]] if s0 in label else []):
            out[s0] = Shown(-1, None, r['verdicts'])
    return {s0: x for s0, x in out.items() if x}


def _taken_back(x):
    return x.line is not None and json.loads(x.line)['action'] == 'retract'


def _said(verdicts):
    """the verdicts of a merge conflict, comparable"""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    return {GS._vnorm(v) + (v.get('source', ''), str(v.get('ts', ''))): v for v in verdicts}


def _verdicts(x):
    """[verdict of a merge conflict] that ``x`` (Shown) lists or is; [] for a retraction"""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    if x.verdicts or _taken_back(x):
        return list(x.verdicts or ())
    r = json.loads(x.line)
    return [dict({k: r.get(k) or '' for k in GS._VERDICT_KEYS + ('judge_note',)}, source=r['source_id'],
                 identity=r.get('group_identity_id', ''), ts=r.get('ts', ''))]


def _kinds(x):
    """the verdict of the label that ``x`` (Shown) is, or those of its merge conflict, in words; [] for a retraction"""
    return [v.get('judge_confidence') or '' for v in _verdicts(x)]


def _joined(shown):
    """What a page row shows in the place of rows that show ``shown`` ([Shown]): the label they agree on, the last given; all their
    verdicts, AMBIGUOUS, when they disagree or one is so already; the retraction when none has a label; None for []."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    said = _said(v for x in shown for v in _verdicts(x))
    if any(x.verdicts for x in shown) or len({GS._vnorm(v) for v in said.values()}) > 1:
        return Shown(-1, None, list(said.values()))
    return max([x for x in shown if not _taken_back(x)] or shown, key=lambda x: x.since, default=None)


def _own_first(row_of, found, shown):
    """The labels that the served-removals gate puts on page rows (``row_of`` {id: row}, ``found``: rows_at's answer for each), beside what
    the rows show (``shown`` {id: Shown}) of themselves, that is under their own id or by labels found by their detections: ({row: what it
    shows with the labels put on it, the last given}, {id: what its row shows of itself} for each label that stays apart). A label that
    lies at the position of a row alone never replaces a label that the row shows of itself: a later one stays apart. An earlier one was
    replaced by what the row shows (a label or a retraction), but for one of real type where the row shows none of real type: that
    stays apart too."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS

    def last(xs):
        return _joined(xs) if any(x.verdicts for x in xs) else max(xs, key=lambda x: x.since, default=None)
    ids, by = collections.defaultdict(list), {s0 for s0 in row_of if found[s0][0][0]['row_detections']}
    for s0 in sorted(row_of):
        ids[row_of[s0]].append(s0)

    def stays(x, own):
        if x.since < own.since and not x.verdicts:
            return set(_kinds(x)) & set(GS.REAL_VERDICTS) and not set(_kinds(own)) & set(GS.REAL_VERDICTS)
        return not _taken_back(own)
    own = {row: last([shown[s0] for s0 in (row, *xs) if s0 in shown and (s0 == row or s0 in by)]) for row, xs in ids.items()}
    apart = {s0: own[row] for s0, row in row_of.items() if s0 not in by and own[row] and stays(shown[s0], own[row])}
    return {row: last([x for x in (own[row], *(shown[s0] for s0 in xs if s0 not in by and s0 not in apart)) if x])
            for row, xs in ids.items()}, apart


def _corrections(lines, conflicts, want, place, rows, run, settled=False):
    """THE CARRIED LINES that make each id say what ``want`` {id: Shown} gives it, and any other id nothing: ([record] to append to the
    journal ``lines``, [record] to append to its ``conflicts`` file), none for an id that says it already. Every one has ``carried_ts``;
    one of the journal also names its origin, the reviewer's line that it repeats or ends: ``carried_from_source`` (the id of that line)
    and ``carried_from_line`` (its number in this journal, from 1).
    - a copy: the label as the reviewer gave it, their time included, under the id, with ``place`` {id: the position and other fields};
    - a retraction ``carried_as`` 'retracted': the reviewer took the label of this row back, under another id;
    - a retraction ``carried_as`` 'moved': the label (or the retraction) belongs to no row of this id;
    - a record of the conflicts file: the verdicts that disagree, as carry_judgements writes it; with none it ends the one before; also
      one that a label has settled, unless ``settled`` (it is of this row): that label taken back, the page would show them again.
      ``journal_lines``: how many lines the journal has with the copies.
    ``rows``: the ids that are page rows of the version ``run``."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve.label_identity import conflict_settled
    utc, says, label = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), _states(lines, (), {}), GS.read_journal(None, lines=lines)
    number, last = _numbers(lines), _conflicts(conflicts, {s0: place[s0] for s0 in rows})
    base, copies, records = dict(presentation_id='p1', carried_ts=utc), [], []

    def origin(line):
        return {'carried_from_source': json.loads(line)['source_id'], GS.COPIED_LINE: number[line]}
    for s0 in sorted({*says, *last, *want}, key=str):
        to, line = want.get(s0), says[s0].line if s0 in says and (s0 in label or s0 in rows) else None
        if to and to.line and to.line != line:
            if _taken_back(to):
                copies.append(dict(base, action='retract', scope='source', source_id=s0, run_id=run, ts=utc, carried_as=TAKEN_BACK,
                                   **origin(to.line)))
            else:
                r = json.loads(to.line)
                label[s0] = dict({k: v for k, v in r.items() if k not in NOT_COPIED}, **dict(
                    base, source_id=s0, judge_note=GS.human_note(r.get('judge_note', '')), **place.get(s0, {}), **origin(to.line)))
                copies.append(label[s0])
        elif line and (not to or to.verdicts and s0 in label and conflict_settled({'verdicts': to.verdicts}, [label[s0]])):
            copies.append(dict(base, action='retract', scope='source', source_id=s0, run_id=run, ts=utc, carried_as=MOVED,
                               **origin(line)))
        shows = last.get(s0, {'verdicts': []})['verdicts']
        if settled and to and to.line and not _taken_back(to) and conflict_settled({'verdicts': shows}, [label[s0]]):
            continue
        if set(_said(to and to.verdicts or ())) != set(_said(shows)):
            records.append(dict(ts=utc, origin='carry', source_id=s0, run_id=run, carried_ts=utc, verdicts=list(to and to.verdicts or ()),
                                group_identity_id=place.get(s0, {}).get('group_identity_id', '')))
    return copies, [dict(r, journal_lines=len(lines) + len(copies)) for r in records]


def _journal_stokes(J):
    """The Stokes of a deep run's journal directory. Refusal when its name gives none."""
    from exopipe.phase3.lib.serve import tenmin_page_losses as PL
    S = next((S for S in 'IV' for x in PL.JOURNALS if fnmatch.fnmatchcase(J, x.format(S=S))), None)
    if S is None:
        raise Refusal(f'the labels of {J}: the name of the directory gives no Stokes ({", ".join(PL.JOURNALS)}), so the page rows they '
                      f'belong to are not known')
    return S


class _Pages:
    """The page rows of the Stokes ``S`` pages of a deep run: ``rows`` {id: [detection]}, ``place`` {id: the position it shows and
    its group_identity_id}."""

    def __init__(self, run, S, catalogs=deep_catalogs):
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        dirs, best = catalogs(run, S), {}
        for r in (r for d in dirs for r in GS._survivor_rows(d).values()):
            if abs(float(r['best_snr'])) > abs(float(best.get(GS._page_id(r), {'best_snr': -1})['best_snr'])):
                best[GS._page_id(r)] = r                   # the band row whose position the page shows
        self.rows, self._match = {**dict.fromkeys(best, []), **GS.page_members(dirs)}, None
        self.place = {pg: dict({'src_ra': r['ra'], 'src_dec': r['dec']}, **(
            {'group_identity_id': r['group_identity_id']} if r.get('group_identity_id') else {})) for pg, r in best.items()}

    def parts(self, dets):
        """{page row: how many of the detections ``dets`` it holds (GS._Matcher: same band, LST and date, within half a beam)}"""
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        self._match = self._match or GS._Matcher([dict(d, page=pg) for pg, ds in self.rows.items() for d in ds])
        return collections.Counter(pg for d in dets for pg in {x['page'] for x in self._match(d)})

    def holding(self, dets):
        """``parts`` for the rows that hold the most of them, on a tie each"""
        n = self.parts(dets)
        return {pg: k for pg, k in n.items() if k == max(n.values())}

    def known(self, pg, dets):
        """the detections of the page row ``pg`` that are among ``dets``"""
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        among = GS._Matcher(dets)
        return [d for d in self.rows[pg] if among(d)]

    def split(self, J, name, x, dets, want):
        """[] or [the record of the label ``x`` (Shown) of real type, given as ``name``, of a source with the detections ``dets`` that is
        several page rows here]: ``kept`` {row that shows it: how many of them it holds}, ``parts`` [(any other row that holds some, how
        many, its RA and Dec in deg, the label it shows by ``want``)], ``of``: how many there are"""
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        n = self.parts(dets) if set(_kinds(x)) & set(GS.REAL_VERDICTS) else {}
        kept = {pg: k for pg, k in sorted(n.items()) if k == max(n.values())}
        parts = [(pg, k, float(self.place[pg]['src_ra']), float(self.place[pg]['src_dec']), '|'.join(_kinds(want[pg])) if pg in want else '')
                 for pg, k in sorted(n.items()) if pg not in kept]
        return [dict(journal=J, id=json.loads(x.line)['source_id'] if x.line else name, label='|'.join(_kinds(x)), of=len(dets), kept=kept,
                     parts=parts)] if parts else []


def _deep_given_on(run, S, J):
    """``given_on`` for the labels of the journal directory ``J`` of a deep run (_sublst_given_on), among every version that was served,
    also after ``run``, and whose page of that row shows the label: another version may have given that name, at that position, to other
    detections. A parked label was shown last under its ``last_page``."""
    states = functools.lru_cache(None)(lambda v: _states(*_files(v, J), {}))

    def says(v, s0, r):
        x = states(v).get(s0)
        line = json.loads(x.line) if x and x.line else {}
        return (line.get('source_id'), line.get('ts')) == (r.get('carried_from_source') or r['source_id'], r.get('ts'))
    look = _sublst_given_on(run, S, deep_catalogs, later=True, says=says)
    return lambda labels: {s0: d for s0, r in labels.items() for d in look({r.get('last_page') or s0: r}).values()}


def _been_through(run):
    """whether a pass has put the labels of the deep version ``run`` on its rows: the record of its seal says so"""
    p = os.path.join(os.path.dirname(os.path.realpath(run)), 'VERSION.json')
    if not os.path.exists(p):
        return False
    with open(p) as f:
        return any(c.get('name') == ON_ROWS for c in json.load(f).get('checks') or ())


def _files(run, J, whole=True):
    """(the lines of the journal, those of the conflicts file beside it) of the journal directory ``J`` of ``run``; ``whole``: _lines"""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    return tuple(_lines(os.path.join(run, J, name), whole=whole) for name in ('judgements.jsonl', GS.MERGE_CONFLICTS))


def _of_sources(files):
    """whether a line among ``files`` (_files) names a source: only such a line can say something of a page row"""
    return any(json.loads(x).get('source_id') for lines in files for x in lines)


def _brought(files):
    """the lines among ``files`` (_files) that ways back brought from other versions (returned_labels: the field ``brought``)"""
    return {x for r in map(json.loads, files[1]) for k, (a, b) in enumerate(r.get('brought') or ()) for x in files[k][a - 1:b]}


def _lacks(J, theirs, mine):
    """the lines of ``theirs`` that a reviewer's act wrote (_own_line) and ``mine`` lacks, in order"""
    have = set(mine)
    return [x for x in dict.fromkeys(theirs) if x not in have and _own_line(J, x)]


def lacking(P, U, journals):
    """whether a label file of the version ``U`` lacks a line that a reviewer's act wrote into that of ``P``"""
    return any(_lacks(J, theirs, mine) for J in journals
               for theirs, mine in zip(_files(P, J, whole=False), _files(U, J, whole=False)))


def _shown_in(states, x):
    """whether the ``states`` ([Shown]) list every label that ``x`` (Shown) does"""
    return set(_said(_verdicts(x))) <= {k for y in states for k in _said(_verdicts(y))}


def _once(want, rows):
    """``want`` without the ids of no page row whose labels other ids say too: a label whose row was one of several is kept once, by the
    id that comes first, and those that disagree together"""
    want = dict(want)
    for s0 in sorted([s0 for s0 in want if s0 not in rows][::-1], key=lambda s0: len(_verdicts(want[s0]))):
        x = want.pop(s0)
        want.update({} if _shown_in(want.values(), x) else {s0: x})
    return want


def _left(want, place, s0, x, live, lines, rows):
    """What the id ``s0`` says (``x``, Shown) has no page row: it stays under that id, or, when the id is one of the page ``rows`` or says
    something else (``want``), it is parked: a copy under the reviewer's id and the number of their line in ``lines`` (grouping_stage.PARKED;
    labels that disagree: the last one's id, all their numbers) with the page id it had (``last_page``). Its position is that of its record
    ``live``: by the two it can be placed again."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    page = {}
    if s0 in rows or s0 in want:
        given = {(r['source_id'], r.get('ts')): i for i, r in enumerate(map(json.loads, lines), 1)
                 if r['action'] == 'classify' and 'carried_ts' not in r and x.verdicts}
        of = sorted((v['ts'], str(given.get((v['source'], v['ts']), v['ts'])), v['source']) for v in x.verdicts or ())
        page, s0 = {'last_page': s0}, GS.PARKED.format(*((json.loads(x.line)['source_id'], _numbers(lines)[x.line]) if x.line else
                                          (of[-1][2], ', '.join(n for _ts, n, _source in of))))
        if s0 in want:
            return
    want[s0], place[s0] = x, dict({k: live[k] for k in ('src_ra', 'src_dec') if (live or {}).get(k)}, **page)


def moved_labels(old, new, journal_dirs, at=None, catalogs=deep_catalogs):
    """THE LABELS OF AN IN-PLACE DEEP PASS (read only): the lines that the journals of the version ``new`` need so that each of its page
    rows shows what the reviewer's labels say of its source. The journals go from version to version whole, a pass gives page rows new
    names, and a page shows what the journal says of its row's id - also when that was said of another source.
    What each row of the served version ``old`` shows is the truth. It goes to the row of ``new`` that holds the most of its
    detections (_Pages.holding), on a tie to each; rows that become one agree, or the new row is AMBIGUOUS (_joined). Where a row of new
    would show anything else, and where an id that no longer names its row says something, a line is added (_corrections).
    A label under an id that is no row of ``old``: when no pass has been through old's journals (_been_through) it goes with the row that
    the served-removals gate puts it on (grouping_stage._placed_judgements), where the last given counts; not when that is by the
    position alone and the row is several now, or shows a label of its own (_own_first). Without a row there it goes to the row of
    ``new`` that rows_at finds, if that is one: by the detections it was given on, unless the row holds others too, shows a later label
    or retraction, or is AMBIGUOUS; or by its position (at most 4 sigma away, the probability of a chance coincidence at most
    serve.LABEL_CHANCE_MAX), a row that holds no detection of any row of old.
    A label left without a row keeps its line; if its id names a row of new, another source's, it is parked (_left).
    ``at``: the run whose journals are read (default ``new``); ``catalogs``: the function giving new's catalogue directories.
    Returns dict(given={journal: [line of old that new lacks]}, given_conflicts: those of the conflicts file, copies={journal: [record]},
    conflicts={journal: [record]}, lost=[a label of real type that needs an approval to go without a row: its row of ``old`` has none in
    ``new``, or shows a label of its own that is of no real type], off=[any other label without a row], parts=[a label of real type whose
    source is several rows of ``new``, _Pages.split], ids={the key of an approval (served_removals.label_key) of every id that the journals
    name}); lost and off dict(journal, id, label, row, keys: those of an approval, why)."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve import retired, served_removals as SR
    out, pages, through = _nothing(), {}, _been_through(old)
    for J in journal_dirs:
        (theirs, theirs_c), (lines, conflicts) = _files(old, J), _files(at or new, J)
        if not _of_sources((theirs, theirs_c)):
            continue
        S = _journal_stokes(J)
        out['ids'] |= {SR.label_key(J, json.loads(x).get('source_id')) for x in theirs}
        if S not in pages:
            keys = collections.defaultdict(list)
            for cat, sub, _ in SR.SOURCE_DIRS:
                for r in GS._survivor_rows(os.path.join(old, sub)).values() if retired.CATALOGS.get(cat, cat) == S else ():
                    keys[GS._page_id(r)].append(SR.source_key(cat, r['band'], r['source_id']))
            pages[S] = _Pages(old, S), _Pages(new, S, catalogs), keys
        was, now, keys = pages[S]
        given, given_c = _lacks(J, theirs, lines), _lacks(J, theirs_c, conflicts)
        lines, conflicts = lines + given, conflicts + given_c
        shown, placed, given_on = _states(theirs, theirs_c, was.place), deep_positions(old, S, theirs, was.rows), _deep_given_on(old, S, J)
        label, row_of, found = GS.read_journal(None, lines=placed), {}, {}
        if not through:
            _all, found, row_of, _newest = GS._placed_judgements(placed, label, was.rows, deep_catalogs(old, S), given_on, parked=True)
        to = {row: {pg: f'{row}:{n}/{len(was.rows[row])}' for pg, n in now.holding(was.rows[row]).items()}
              for row in {*shown, *row_of.values()} if row in was.rows}
        row_of = {s0: row for s0, row in row_of.items() if s0 in label}
        apart = _own_first({s0: row for s0, row in row_of.items() if to[row]}, found, shown)[1]
        apart = {s0: (row_of.pop(s0), own) for s0, own in apart.items()}
        # not one put by its position alone on a row that is several now, of which each could be its source's
        row_of = {s0: row for s0, row in row_of.items() if (
            len(to[row]) < 2 or found[s0][0][0]['row_detections'] or found[s0][0][0]['position_test'] == 'same coordinate')}
        goes = {s0: row for s0, row in row_of.items() if to[row]}
        put = _own_first(goes, found, shown)[0]
        shown = {**{s0: x for s0, x in shown.items() if s0 not in goes}, **put}
        rows_of = collections.defaultdict(list)
        for row in sorted(set(to) & set(shown)):
            for pg in to[row]:
                rows_of[pg].append(row)
        far, back, why = {s0: label[s0] for s0, x in shown.items() if s0 not in was.rows and x.line and not _taken_back(x)}, {}, {}
        dets = given_on(far) if far else {}
        for s0, (where, _near) in (GS.rows_at(far, catalogs(new, S), given=dets) if far else {}).items():
            if len(where) != 1:                            # nowhere, or rows that could each be its source's: reported
                continue
            pg, held = where[0]['position_row'], where[0]['row_detections']
            more = len(now.rows[pg]) - len(now.known(pg, dets[s0])) if held else 0
            if more:                                       # that row may be another source's as well
                why[s0] = f'the page row {pg} holds {held} of its detections and {more} that it did not have'
            elif where[0]['position_test'] != 'one source' and not was.holding(now.rows[pg]) if not held else not any(
                    shown[row].verdicts or shown[row].since > shown[s0].since for row in rows_of.get(pg, ())):
                back[s0] = pg, held and f'{s0}:{held}'
        for s0, (pg, held) in sorted(back.items()):
            rows_of[pg].append(s0)
            to[s0] = {pg: held}
        want, place = {pg: _joined([shown[s0] for s0 in ids]) for pg, ids in rows_of.items()}, dict(now.place)
        for pg, ids in rows_of.items():
            place[pg] = dict(place[pg], shared_detections=';'.join(to[s0][pg] for s0 in ids if to[s0][pg]))
        for s0 in sorted(to):
            if s0 in shown and to[s0]:
                out['parts'] += now.split(J, s0, shown[s0], was.rows.get(s0) or dets.get(s0, ()), want)
        for s0 in sorted((s0 for s0, x in shown.items() if not to.get(s0) and not _taken_back(x)), key=lambda s0: (s0 in was.rows, s0)):
            said, row = _kinds(shown[s0]), s0 if s0 in was.rows else row_of.get(s0, '')
            x = dict(journal=J, id=json.loads(shown[s0].line)['source_id'] if (row or s0 in apart) and shown[s0].line else s0, row=row,
                     keys=keys.get(row, []), label='|'.join(said), why=why.get(s0, ''))
            asks = row and set(said) & set(GS.REAL_VERDICTS)
            if row:
                x['why'] = f'no page row of the new version holds a detection of its page row {row}'
            elif s0 in apart:
                beside, own = apart[s0][0], _kinds(apart[s0][1])
                x.update(keys=[SR.label_key(J, x['id'])], why=f'it lies at the position of the page row {beside}, which shows '
                         + (f'its own label {"|".join(own)}' if own else 'nothing, its own label was taken back later'))
                asks = set(said) & set(GS.REAL_VERDICTS) and not set(own) & set(GS.REAL_VERDICTS)
            out['lost' if asks else 'off'].append(x)
            _left(want, place, s0, shown[s0], label.get(s0), lines, now.rows)
        copies, records = _corrections(lines, conflicts, _once(want, now.rows), place, now.rows, os.path.basename(new.rstrip('/')))
        for k, x in (('given', given), ('given_conflicts', given_c), ('copies', copies), ('conflicts', records)):
            out[k].update({J: x} if x else {})
    return out


def _nothing():
    return dict(given={}, given_conflicts={}, copies={}, conflicts={}, lost=[], off=[], parts=[], ids=set())


def returned_labels(run, served, journal_dirs):
    """THE WAY BACK of an in-place deep pass (read only): the lines that the journals of the earlier version ``run`` need for what the
    reviewer wrote on the pages of the versions ``served`` since it was left ([run], in order; one served twice stands there twice).
    Those lines come first, each as it is. Then the carried ones (_corrections) make every row of ``run`` show what it showed before,
    but for the sources the reviewer wrote about since: a row with the most of the detections of a page row that was written on shows
    what a pass from that version to this one gives it (moved_labels), the version served last deciding. What the passes since wrote
    stays behind. A label whose source has no row in ``run`` keeps its line or is parked (_left). A record in the conflicts file of no
    page and no verdict gives, as ``brought``, the first and the last number of the lines brought to the journal and to that file: they
    were given on another version. Returns moved_labels' answer, ``lost`` empty; ``parts`` of the labels given since."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    out, pages, through = _nothing(), {}, _been_through(run)
    # by the first switch to it, and by the last from it
    order, leaving = list(dict.fromkeys(served)), list(dict.fromkeys(served[::-1]))[::-1]
    for J in journal_dirs:
        base, base_c = _files(run, J)
        given, given_c = ([x for w in leaving[::-1] for x in _lacks(J, _files(w, J)[k], mine)] for k, mine in enumerate((base, base_c)))
        given, given_c = list(dict.fromkeys(given)), list(dict.fromkeys(given_c))
        if not _of_sources((given, given_c)):              # nothing about a page row; what there is goes as it is
            for k, x in (('given', given), ('given_conflicts', given_c)):
                out[k].update({J: x} if x else {})
            continue
        S = _journal_stokes(J)
        for w in {run, *served}:
            pages[(w, S)] = pages.get((w, S)) or _Pages(w, S)
        now, place = pages[(run, S)], dict(pages[(run, S)].place)
        want = _states(base, base_c, place)
        placed, row_of = deep_positions(run, S, base, now.rows), {}
        label = GS.read_journal(None, lines=placed)
        place.update({s0: {k: r[k] for k in ('src_ra', 'src_dec', 'last_page') if r.get(k)} for s0, r in label.items()
                      if s0 not in now.rows})
        if not through:
            _all, found, row_of, _newest = GS._placed_judgements(placed, label, now.rows, deep_catalogs(run, S),
                                                                 _deep_given_on(run, S, J), parked=True)
            # what each row showed before: a way back that was killed wrote its conflicts, not yet the journal lines they go with
            had = _states(base, [x for x in base_c if json.loads(x).get('journal_lines', 0) <= len(base)], place)
            row_of = {s0: row for s0, row in row_of.items() if s0 in had}
            for s0 in _own_first(row_of, found, had)[1]:   # it stays apart from what that row shows
                del row_of[s0]
        since, rest = {w: [] for w in order}, dict.fromkeys(given + given_c)
        for w, on_a_row in [(w, k) for k in (True, False) for w in order]:       # on which version each line was given
            files = _files(w, J)
            brought = _brought(files)
            since[w] += [x for x in files[0] + files[1] if x in rest and x not in brought
                         and (not on_a_row or json.loads(x).get('source_id') in pages[(w, S)].rows)]
            rest = {x: None for x in rest if x not in since[w]}
        since[leaving[-1]] += rest
        left, lives, split = {}, {}, []
        for w in (w for w in leaving if since[w]):
            was, (theirs, theirs_c) = pages[(w, S)], _files(w, J)
            shown, said = _states(theirs, theirs_c, was.place), {json.loads(x).get('source_id') for x in since[w]}
            at_w = GS.read_journal(None, lines=theirs)
            to = {row: now.holding(was.rows.get(row, ())) for row in {*shown, *said}}
            for pg in {pg for row in said for pg in to[row]}:
                x = _joined([shown[row] for row in sorted(to) if pg in to[row] and row in shown])
                want.update({pg: x} if x else {})
                want = {h: y for h, y in want.items() if h in now.rows or row_of.get(h) != pg}
            split += [(row, shown[row], was.rows.get(row, ()), to[row]) for row in sorted(said, key=str) if row in shown and to[row]]
            for s0 in sorted(said, key=str):
                before = [_states(theirs[:i], [x for x in theirs_c if json.loads(x).get('journal_lines', 0) <= i], was.place).get(s0)
                          for i, x in enumerate(theirs + theirs_c) if x in since[w] and json.loads(x).get('source_id') == s0]
                before = [x for x in before if x]          # what the row showed when the reviewer wrote: replaced by that
                want, left = ({h: y for h, y in xs.items() if h in now.rows or not _shown_in(before, y)} for xs in (want, left))
                if s0 in shown and not to[s0] and not _taken_back(shown[s0]):
                    left[(s0, w)] = shown[s0]
                    lives[(s0, w)] = at_w.get(s0)
        for row, x, dets, at in split:
            if any(pg in want and _shown_in([want[pg]], x) for pg in at):              # not replaced on a version served later
                out['parts'] += now.split(J, row, x, dets, want)
        for (s0, w), x in left.items():
            out['off'].append(dict(journal=J, id=s0, row=s0, keys=[], label='|'.join(_kinds(x)), why=''))
            _left(want, place, s0, x, lives[(s0, w)], base + given, now.rows)
        name, utc = os.path.basename(run.rstrip('/')), time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        copies, records = _corrections(base + given, base_c + given_c, _once(want, now.rows), place, now.rows, name, settled=True)
        records.append(dict(ts=utc, origin='carry', source_id='', run_id=name, carried_ts=utc, verdicts=[],
                            brought=[[len(a) + 1, len(a) + len(b)] for a, b in ((base, given), (base_c, given_c))]))
        for k, x in (('given', given), ('given_conflicts', given_c), ('copies', copies), ('conflicts', records)):
            out[k].update({J: x} if x else {})
    return out


def moved_refusals(moved, approved, known=None):
    """[line] for each label of real type that needs an approval to go without a row (``lost`` of ``moved``, moved_labels) and has none in
    ``approved`` {key: ruling} (served_removals.approvals): the removal of its page row, or for a label beside another the label itself
    (served_removals.label_key). None is an approval whose ruling says that Gregg's answer is awaited, nor, with ``known`` (the
    ``moved`` that the gate's pass saw), one of a label that was not there then: given since, it was not weighed by it. Each such label
    gets the word for its state, ``approval``. Also a line for each approval of a label whose id no journal names."""
    from exopipe.phase3.lib.serve import served_removals as SR
    from exopipe.phase3.lib.serve import tenmin_page_losses as PL
    seen = None if known is None else {(x['journal'], x['id'], x['label']) for x in known['lost']}
    approved, bad = dict(approved or ()), []
    for x in moved['lost']:
        rulings = sorted({approved[k] for k in x['keys'] if k in approved})
        new = seen is not None and (x['journal'], x['id'], x['label']) not in seen
        x['approval'] = ('not approved' if not rulings else "waits for Gregg's answer" if PL.AWAITING in rulings else
                         'approved before this label was given' if new else f'approved to leave ({", ".join(rulings)})')
        if not rulings or PL.AWAITING in rulings or new:
            bad.append(f'{x["id"]} ({x["label"]}, {x["journal"]}): {x["why"]}: {x["approval"]}'
                       + (f' (the key of an approval: {x["keys"][0]})' if not x['row'] and not rulings else ''))
    return bad + [f'{k} ({approved[k]}): an approval of a label that no journal has, mistyped'
                  for k in sorted(approved) if SR.is_label_key(k) and k not in moved['ids']]


def moved_text(moved, back=False):
    """[line] of what moved_labels found (``back``: returned_labels), one or more a journal: how many labels go to a row of another name,
    how many ids say nothing any more, and by name those of real type, every other page row that holds detections of the source of one,
    the labels that have no row and the rows that become AMBIGUOUS. What of the labels of real type without a row is approved it says
    once moved_refusals has asked."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS

    def kinds(xs):
        return ', '.join(f'{n} {k}' for k, n in sorted(collections.Counter(x['label'] for x in xs).items()))
    out = []
    for J in sorted({J for k in ('given', 'given_conflicts', 'copies', 'conflicts') for J in moved[k]}
                    | {x['journal'] for x in moved['lost'] + moved['off'] + moved['parts']}):
        lines = moved['copies'].get(J, [])
        parked, copies = ([r for r in lines if r['action'] == 'classify' and GS.is_parked(r['source_id']) == k] for k in (True, False))
        real = [r for r in copies if r['judge_confidence'] in GS.REAL_VERDICTS]
        n = {k: sum(r.get('carried_as') == k for r in lines) for k in (MOVED, TAKEN_BACK)}
        if back:
            out.append(f'labels of {J}: {len(moved["given"].get(J, []))} lines written since on the pages of later versions, added as '
                       f'they are')
        out.append(f'labels of {J}: {len({r["carried_from_source"] for r in copies})} belong to a page row of another id now, {len(copies)} '
                   f'copies under the ids of those rows; {len({r["carried_from_source"] for r in real})} of real type' + ''.join(
                       f'{", " if i else ": "}{r["carried_from_source"]} -> {r["source_id"]} ({r["judge_confidence"]})'
                       for i, r in enumerate(real)))
        out += [f'labels of {J}: the source of {x["id"]} ({x["label"]}) is {len(x["kept"]) + len(x["parts"])} page rows now. The label shows '
                'on ' + ', '.join(f'{pg} ({k} of its {x["of"]} detections)' for pg, k in x['kept'].items()) + '. Not on ' + ', '.join(
                    f'{pg} ({k} detection{"s" * (k > 1)}, RA {ra:.4f} Dec {dec:+.4f} deg{", shows " + v if v else ""})'
                    for pg, k, ra, dec, v in x['parts']) + ': ' + 'each ' * (len(x['parts']) > 1) + 'was part of a source labeled real'
                for x in moved['parts'] if x['journal'] == J]
        out += [f'labels of {J}: {n[MOVED]} ids say nothing any more: they name no page row, or one of another source'
                ] if n[MOVED] else []
        out += [f'labels of {J}: {n[TAKEN_BACK]} rows of another id keep the retraction of their label'] if n[TAKEN_BACK] else []
        out += [f'labels of {J}: {r["carried_from_source"]} ({r["judge_confidence"]}) has no page row and its id names another '
                f'source\'s row: kept as {r["source_id"]}' for r in parked]
        out += [f'labels of {J}: {r["source_id"]} is AMBIGUOUS, its labels disagree: ' + ', '.join(
            f'{v.get("source")} {v.get("judge_confidence")}' for v in r['verdicts']) for r in moved['conflicts'].get(J, []) if r['verdicts']]
        lost, off = ([x for x in moved[k] if x['journal'] == J] for k in ('lost', 'off'))
        gone, none = ([x for x in off if bool(x['row']) == k] for k in (True, False))
        out += [': '.join(filter(None, (f'labels of {J}', f'{x["id"]} ({x["label"]})', x['why'], x.get('approval')))) for x in lost]
        for k, xs, what in ((True, gone, 'given since on rows that this version does not have' if back else 'of rows that leave the pages'),
                            (False, none, 'shown by no page row before either')):
            out += [f'labels of {J}: {len(xs)} {what}: {kinds(xs)}; ' + ', '.join(
                x['id'] + (f' ({x["label"]}: {x["why"]})' if x['why'] and not k else
                           f' ({x["label"]})' if set(x['label'].split('|')) & set(GS.REAL_VERDICTS) else '') for x in xs)] if xs else []
    return out


def write_moved(run, moved):
    """Append the lines of ``moved`` (moved_labels, returned_labels) to the label files of the version ``run``, those given first, one
    rename a file as in _merge; no line that is there changes. The file that gets the reviewer's lines (the journal, when both do) is written
    last: a way back that is killed between the two finds them lacking when it is run again. The caller holds the journal locks, has
    asked moved_refusals about every journal before, and switches to ``run`` only when all of it is written. Returns {journal: carried
    lines written}."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    files = ((GS.MERGE_CONFLICTS, 'given_conflicts', 'conflicts'), ('judgements.jsonl', 'given', 'copies'))
    for J in sorted({J for _, given, what in files for J in {*moved[given], *moved[what]}}):
        for name, given, what in files if J in moved['given'] else files[::-1]:
            if moved[given].get(J) or moved[what].get(J):
                path = os.path.join(run, J, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                _write_lines(path, _lines(path) + moved[given].get(J, []) + [json.dumps(r) for r in moved[what].get(J, [])])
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


def _sublst_earlier(run, later=False):
    """[run directory]: the versions the 10-minute pages showed before the version ``run`` (``later``: and after it), newest first:
    those switched to under the versions root, then those production's swap left beside it (<name>.prev_<UTC>)."""
    from exopipe.phase3.lib.serve import versions
    real = os.path.realpath(run)
    root = os.path.dirname(os.path.dirname(real))
    if root.endswith(_S().RUN_VERSIONS_SUFFIX):
        U, vid = root[:-len(_S().RUN_VERSIONS_SUFFIX)], os.path.basename(os.path.dirname(real))
        out = [v.run for v in versions.all_versions(U) if (v.vid < vid or later and v.vid != vid) and versions.ever_served(v)]
    else:
        U, out = real, []
    return out[::-1] + sorted((p for p in glob.glob(glob.escape(U) + '.prev_*') if os.path.isdir(p)), reverse=True)


def _sublst_given_on(run, S, catalogs=_sublst_old_catalogs, later=False, says=lambda v, s0, r: True):
    """``given_on`` of a carry from the version ``run`` (grouping_stage._placed_judgements): a function {id: label} -> {id: the
    detections of the page row the label was given on}. That row is known when an earlier version still on disk has a page row
    of the label's name with a band row at exactly the label's stored position, which the page copied from it; the newest such
    version counts. ``catalogs``: the function that gives a version's catalogue directories (a deep run's: deep_catalogs);
    ``later``: versions later than ``run`` count too (the run was served again after them); ``says``(version, id, label): whether that
    version counts for that label."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS

    def given(labels):
        want, out = {}, {}
        for s0, r in labels.items():
            if not {r.get('src_ra'), r.get('src_dec')} & {None, ''}:
                want[s0] = float(r['src_ra']), float(r['src_dec'])
        for v in _sublst_earlier(run, later) if want else ():
            at, members = _version_rows(v, S, tuple(os.stat(d).st_mtime_ns for d in catalogs(v, S) if os.path.isdir(d)), catalogs)
            for s0 in sorted(set(want) & set(at)):
                if any(max(abs(ra - want[s0][0]), abs(de - want[s0][1])) <= GS.SAME_DEG for ra, de in at[s0]) and says(v, s0, labels[s0]):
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


def _lines(path, whole=False):
    """The lines of a label file, blank ones left out; [] when there is none. ``whole``: Refusal, naming the file and the line, when one
    is not a whole record (the last one, when its writer was stopped in the middle); for readers that ask before anything is written."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        lines = f.read().splitlines()
    for i, x in enumerate(lines if whole else (), 1):
        try:
            x.strip() and json.loads(x)
        except ValueError as e:
            raise Refusal(f'{path}, line {i}{" (the last)" if i == len(lines) else ""}: not a whole record ({e}) - nothing was written; the '
                          f'line has to be made whole first') from None
    return [x for x in lines if x.strip()]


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
