"""THE PAGE LOSSES OF THE 10-MINUTE SWITCH: what its served-removals gate (tenmin_removals) approves by Gregg's answer 5 of
2026-12-25 (R-GREGG-20261225-THIRTEEN-ANSWERS-..., "Fine. Again, I don't know why this is changing from our very carefully
designed prior version"; the question: accept the 10-minute rows the new grouping removes, 299 Stokes I and 167 Stokes V beyond
those already approved): the list of losses he accepted, each of which must also meet the conditions below today.

A DETECTION LEAVES THE PAGES when no source of its Stokes and band on the new version's MAIN page holds it: it is gone from the
catalog (its cause: tenmin_removals.removal_reasons), or still in it and the builder left it off (its cause: the test the
builder's own record names, tenmin_removals.SinglesTests.named). A PAGE ROW is one name (identity) of the main page of one
Stokes parameter over all bands; it disappears when every detection of it leaves.

THE RULE (by_rule) approves a lost source, and its queue entry, that no entry and no other rule approves, when
  (a) every detection it lost has a named cause: a single-detection test of the builder (SINGLE_TESTS: the sigma-stack limit,
      S/N below 7 x the local noise ratio; size above 1.7 beams at S/N 7 to 8; S/N below 7 without promotion), with the
      detection's values in the record on the test's side; or REASONS: the exact 25 degree elevation, the envelope size limit,
      the row line, the new search's refusal of that night and band. A detection approved by name (or by the deep-omission
      rule) for its own cause counts as named too: without it a source that lost one detection to such an approval and one to a
      test would have no way to pass. The lost catalog ROWS are not approved here: each needs its own approval, as before;
  (b) its page row does not disappear with a label REAL_VERDICTS (real, probably-real, lean-real) in a journal of the main
      page, of the multiples page or of the false-positive samples (JOURNALS); a multiples page's row, the same for the
      multiples page: it disappears when no source of the new multiples page holds a detection of it. A label belongs to the
      page row of its name; one whose name no page row has any more (its row was renamed) to the row that holds the detections it
      was given on, else to the row at its stored position, and to each of them when several are possible (placed);
  (c) it is ON THE ACCEPTED LIST, the pinned record (serve.SUBLST_REMOVALS_RECORD): the page rows that disappear, by name and
      cause; the detections that every page row loses, each with its cause; the sources of the multiples pages that the rule
      approved, by name, each with its class (LEAVES). The record holds the sha256 of what was served then: when that
      differs, or without a record, the rule approves nothing. The new catalogs' sha256 per LST and Stokes, on the nights
      counted, are compared too and what differs is named: a catalog built again can lose other rows, and those are refused by
      (c), not the listed ones.
WHAT IS NOT ON THE LIST REFUSES (unlisted), by page row, whatever is approved source by source: a page row that disappears
though the list has it stay, and one that stays but loses a detection that the list has not, or by a cause that the list has
not or that is not covered; each is named with the detections and their causes. A source of a multiples page refuses when the
list does not name it, or says that the new multiples page still shows what is left of it and it does not (off_list). A
detection that is approved itself, or whose source is, by an entry or another rule, is not counted. The list is of one served
version: at every switch after this one it no longer applies; every lost catalog row and every lost source needs its own
approval, as before, and a page row that stays with fewer detections is named by itself, not refused: each of these detections
is a lost catalog row or, off the page by a test, makes its source a lost one. At any switch, a label REAL_VERDICTS that finds
no page row refuses too when any page row within one beam (of that row's band) disappears or loses a detection, on the main or
the multiples pages (beside_labels): it may be that row's.
WHAT ANSWER 5 DOES NOT COVER (WAITS; the question named the page rows that disappear): a page row of the main pages that stays
with fewer detections, and a source of the multiples pages of which nothing is left while its row of the main page stays
(WAITING, two classes of LEAVES). Put to Gregg on 2026-12-25 (question 6), waits for the answer. The list has them, under
'waits' with the column ruling AWAITING, and the rule refuses their sources by the kind 'waits' until the ID of his ruling
stands there (answered), with the file's new sha256 in the pin. A detection or source approved by an entry or another rule does
not wait.
A source of a MULTIPLES page that left it is approved when (a) and (b) hold and what is left of it is no longer a multiple: at
least one detection left the pages, and the main page shows at most one of the others, or the new multiples page still names the
one source that holds them, or it shows every one of the others in the source's band, under several names (the refactor chat
2026-12-25: "passes by rule, under the condition you name: every remaining detection of the served multiple is on the new
multiples pages"; without a test's removal such a source is not lost at all: served_removals follows its detections). So is a source of
which one image's fits are left, in one source of the main page: a multiple is "multiple detections along the time axis" (Gregg
2026-09-05, R-ASSOCIATION-RADIUS-QUADRATURE), and two fits of one image are one time. In every case the main page's QUEUE names
the source that holds each remaining detection: the page shows what its queue names. When it lost no detection, this holds only
if its name on the served multiples page has detections of one 10-minute window alone, over all bands.
Otherwise detections that no test removed are no longer joined, which is a loss made by the grouping (the refactor chat
2026-12-22: "Two or more detections left are a grouping loss, refused"). Those are refused by kind (KINDS) and named.

THE COUNTS (describe): page rows that disappear and page rows that stay with fewer detections, per Stokes and cause, compared
with the record's list row by row: each row that differs is named with its cause or with where it is shown now. Every labeled
row that loses a detection is named with each detection and its cause.

A NEW RECORD, when a build was made again (the counts are then compared again, not trusted):
  python3 -m exopipe.phase3.lib.serve.tenmin_page_losses <build or version directory> <out.json>
compares it with what is served, prints this report and the differences from the pinned record, and writes the record; it changes
nothing else. It is used only when committed under config/approvals with its sha256 in serve.SUBLST_REMOVALS_RECORD, and only Gregg's word
makes the list longer: what the gate refuses as not on the list is the question to him.
"""
import collections
import glob
import hashlib
import json
import os

from exopipe.phase3.core.record import Refusal
from exopipe.phase3.lib.catalog.grouping_stage import REAL_VERDICTS
from exopipe.phase3.lib.serve import served_removals as SR
from exopipe.phase3.lib.serve.queues import window_of

RULING = 'R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-MULTIPLES-TABLES-STAND-DIFFRACTIVE-SCALE-FROM-SOURCE-MOTION'
PAGE_LOSS = f'BY RULE: every detection it lost was removed by a named test or limit ({RULING}, answer 5)'
SINGLE_TESTS = SR.SINGLE_TESTS                                              # the builder's
REASONS = ('elevation', 'envelope', 'row_line', 'search_tier')              # of tenmin_removals.RULES
MANY = 'more than one cause'
JOURNALS = ('judgements_{S}', 'judgements_{S}_multi', 'judgements_fpsample_{S}_*')      # directories holding judgements.jsonl
KINDS = {'list': 'not on the list of losses Gregg accepted',
         'cause': 'a detection whose cause the rule does not cover',
         'label': 'a page row with a real-type label would disappear',
         'split': 'GROUPING LOSS: two or more of its detections are on the main page in different sources, no longer joined',
         'count': 'one source of the main page holds its detections of two or more 10-minute windows, and the multiples page does '
                  'not name it',
         'queue': 'the main page\'s queue does not name the source that holds a remaining detection',
         'follows': 'it lost no detection: the main page shows its one detection, whose name is on the multiples page no more',
         'waits': 'put to Gregg on 2026-12-25 (question 6), waits for the answer'}


# how a source of a multiples page leaves it by the rule (Losses.leaves_as; the record gives each its class)
LEAVES = {'row gone': 'no detection of it is left, and its row of the main page is gone too',
          'band gone': 'no detection of it is left; its row of the main page stays, without this band',
          'one window left': 'what is left of it on the main page is of one 10-minute window; tests or limits removed the others',
          'other name': 'the new multiples page shows all that is left of it, under another name',
          'several names': 'the new multiples page shows all that is left of it, under several names',
          'same name': 'the new multiples page shows all that is left of it, under the same name',
          'one image': 'it lost no detection: all are fits of one image, one source of the main page',
          'others in the band': 'no detection of it is left; its row of the main page keeps others in this band'}
SHOWN = ('other name', 'several names', 'same name')
WAITING = ('band gone', 'others in the band')                               # of question 6, not of answer 5 (module text)
AWAITING = 'AWAITING-GREGG-ANSWER'                                          # no ruling, as in deep_multiples_rows_20261225.csv
WAITS = {'question': KINDS['waits'], 'ruling': AWAITING,
         'of': 'the sources in "multiples" of the classes "band gone" and "others in the band", and the page rows in "lost" that '
               'are not in "rows": they stay on the main page with fewer detections'}


def holders(state):
    """{(catalog, band): {cand_id: {source_id}}} of a read_state."""
    out = collections.defaultdict(lambda: collections.defaultdict(set))
    for (cat, band, sid), s in state['sources'].items():
        for m in s['members']:
            out[(cat, band)][m].add(sid)
    return out


def page_rows(state, multiples=False):
    """{(Stokes, page row): {(band, cand_id)}} of the main pages of a read_state, or of its ``multiples`` pages."""
    out = collections.defaultdict(set)
    for (cat, band, sid), s in state['sources'].items():
        if cat.endswith('_multi') == multiples:
            out[(cat[0], s['identity'] or sid)].update((band, m) for m in s['members'])
    return out


def placed(run, S, paths, catalogs=None, positions=None):
    """The present labels of the journal files ``paths`` of ``run``'s Stokes ``S`` pages, each on the page row it belongs to NOW:
    for each file ([(page row, label, stored name, sure)], [(stored name, label, nearest)]). A label under the name of a page
    row is that row's. One under a name that no page row has goes, as when a journal is carried to a new version, to the row
    that grouping_stage.rows_at finds by the detections it was given on or its stored position (_placed_judgements: of several
    that meet on one row the last given), with ``sure`` False on each row when it finds several; the second list holds those it
    finds no row for (``nearest``: the fields of the nearest one, ``at`` True when the label has a position, and as ``beside``
    every row within one beam, for a label REAL_VERDICTS: within_a_beam; [] for any other). The deep gate
    (served_removals.PageRows) gives ``catalogs``, a function (run, S) -> the directories of its pages (default: the 10-minute
    run's), and ``positions``, journals.deep_positions."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve import journals
    catalogs = catalogs or journals._sublst_old_catalogs
    dirs, have, out = catalogs(run, S), None, []
    for p in paths:
        lines, on, off = journals._lines(p, whole=True), [], []
        if GS.read_journal(None, lines=lines):
            if have is None:
                have = {GS._page_id(r) for d in dirs for r in GS._survivor_rows(d).values()}
            lines = positions(run, S, lines, have) if positions else lines
            now, at, row_of, newest = GS._placed_judgements(lines, GS.read_journal(None, lines=lines), have, dirs,
                                                            journals._sublst_given_on(run, S, catalogs))
            for name, r in now.items():                    # (one that a pass has parked has no page row)
                if GS.is_parked(name):
                    continue
                v, (rows, near) = r.get('judge_confidence') or '', at.get(name, ([], {}))
                if v and (name in have or name in newest):
                    on.append((name, v, newest.get(name, name), True))
                elif v:
                    on += [(x['position_row'], v, name, False) for x in rows]
                    off += [] if rows else [(name, v, dict(near, at=not {r.get('src_ra'), r.get('src_dec')} & {None, ''},
                                                           beside=within_a_beam(dirs, r) if v in REAL_VERDICTS else []))]
        out.append((on, off))
    return out


def within_a_beam(dirs, r):
    """[(separation, one beam (arcmin), band, page row)], nearest first: the page rows of the catalogue directories with a band row
    within one beam of its band of the stored position of the judgement ``r`` ([] when it stores none)."""
    from exopipe.phase3.core import astrometry as A
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    out = {}
    if {r.get('src_ra'), r.get('src_dec')} & {None, ''}:
        return []
    for d in dirs:
        for x in GS._survivor_rows(d).values():
            sep = float(A.sep_arcmin(float(r['src_ra']), float(r['src_dec']), float(x['ra']), float(x['dec'])))
            beam, row = 2 * GS.half_beam_arcsec(x['band']) / 60.0, GS._page_id(x)
            if sep <= beam and (row not in out or sep < out[row][0]):
                out[row] = (sep, beam, x['band'], row)
    return sorted(out.values())


def labels(run, catalogs=None, positions=None):
    """({(Stokes, page row): {label: [journal]}}, [(Stokes, stored name, label, journal, nearest)]): the present labels of every
    journal of ``run`` (JOURNALS) on their page rows, and those without one (placed, also for the other arguments)."""
    out, off = collections.defaultdict(dict), []
    for S in 'IV':
        paths = [p for name in JOURNALS for p in sorted(glob.glob(os.path.join(run, name.format(S=S), 'judgements.jsonl')))]
        for p, (on, without) in zip(paths, placed(run, S, paths, catalogs, positions)):
            j = os.path.basename(os.path.dirname(p))
            for row, v, name, sure in on:
                out[(S, row)].setdefault(v, []).append(j + stored_as(row, name, sure))
            off += [(S, name, v, j, near) for name, v, near in without]
    return dict(out), off


def stored_as(row, name, sure):
    """Text: under which name the label of the page row is stored, when it is not the row's own."""
    return '' if name == row else f', stored as {name}' + ('' if sure else ', one of several possible rows')


def beside(unplaced, loses):
    """[line]: the real-type labels of ``unplaced`` (labels) that find no page row, once for every page row within one beam that
    disappears or loses detections: ``loses``, a function (Stokes, page row) -> what the row loses, in words, or ''."""
    return [f'  Stokes {S} label {v} ({j}), stored as {name}, finds no page row; {row}, {sep:.3f} arcmin away '
            f'(one beam at {band}: {beam:.1f} arcmin), loses {loses((S, row))}'
            for S, name, v, j, near in unplaced for sep, beam, band, row in near['beside'] if loses((S, row))]


# ---- (c) the versions compared, and the pinned record ------------------------------------------------------------------
def _sha(lines):
    return hashlib.sha256('\n'.join(sorted(lines)).encode()).hexdigest()


def _row(c, r):         # r: tenmin_removals.catalog_rows
    return f'{c},{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.5f},{r[5]:.5f},{r[6]}'


def versions(served, srows, nrows, nights=None):
    """What the two versions are: {'served': {Stokes: sha256 of its catalog rows and of its main and multiples sources with their
    members}, 'new': {'<LST> <Stokes>': [rows, sha256]} of the new catalog rows (``nrows``: catalog_rows, the version's own
    cand_ids) on ``nights`` ({LST: [night]}; None: all), 'nights': {LST: [night]}, 'appended': {LST: {night: rows}} (the nights
    left out)}."""
    old = collections.defaultdict(list)
    for c, r in srows.items():
        old[r[3]].append(_row(c, r))
    for (cat, band, sid), s in served['sources'].items():
        old[cat[0]].append(f'{SR.source_key(cat, band, sid)},{s["identity"]},{"+".join(sorted(s["members"]))}')
    new, seen, more = collections.defaultdict(list), collections.defaultdict(set), collections.defaultdict(collections.Counter)
    for c, r in nrows.items():
        L, night = r[0], r[1][:10]
        if nights is not None and L in nights and night not in nights[L]:
            more[L][night] += 1
            continue
        seen[L].add(night)
        new[f'{L} {r[3]}'].append(_row(c, r))
    return {'served': {S: _sha(v) for S, v in sorted(old.items())}, 'new': {k: [len(v), _sha(v)] for k, v in sorted(new.items())},
            'nights': {L: sorted(v) for L, v in sorted(seen.items())},
            'appended': {L: dict(sorted(v.items())) for L, v in sorted(more.items())}}


def pinned(base=None):
    """(the pinned record, its name) of serve.SUBLST_REMOVALS_RECORD, (path relative to exopipe/phase3/config, sha256); (None,
    '') when the configuration names none. Refusal when the file is absent or not the pinned one."""
    from exopipe.phase3.config import CFG
    ent = getattr(CFG.serve, 'SUBLST_REMOVALS_RECORD', None)
    if not ent:
        return None, ''
    path = os.path.join(base or SR._config_dir(), ent[0])
    try:
        with open(path, 'rb') as f:
            raw = f.read()
    except OSError as e:
        raise Refusal(f'serve.SUBLST_REMOVALS_RECORD: {path} unreadable ({e}) - the switch refuses')
    if hashlib.sha256(raw).hexdigest() != ent[1]:
        raise Refusal(f'serve.SUBLST_REMOVALS_RECORD: {path} has sha256 {hashlib.sha256(raw).hexdigest()}, pinned {ent[1]} - the '
                      f'record changed without its pin; the switch refuses')
    return json.loads(raw.decode('utf-8')), ent[0]


def differences(record, now):
    """[text]: what of ``now`` (versions) is not what the record was made for; empty: the same two versions."""
    if record is None:
        return ['no record is pinned (serve.SUBLST_REMOVALS_RECORD)']
    out = [f'the served Stokes {S} catalog and sources' for S in sorted(set(record['served']) | set(now['served']))
           if record['served'].get(S) != now['served'].get(S)]
    for k in sorted(set(record['new']) | set(now['new'])):
        a, b = record['new'].get(k), now['new'].get(k)
        if a != b:
            out.append(f'the new catalog of {k} ({a[0] if a else "no"} rows in the record, {b[0] if b else "no"} now)')
    return out


# ---- (a), (b) the losses ------------------------------------------------------------------------------------------------
class Losses:
    """The page losses of the new version (module text). ``result``: served_removals.assess; ``served``/``new``: read_state
    (``new`` translated to the served cand_ids); ``why``: removal_reasons; ``approved``: {key: ruling} of the entries and the
    other rules; ``own``: the function that says whether a gone detection is approved for its own cause; ``tests``:
    SinglesTests of the version; ``back``: {served cand_id: the version's own}."""

    def __init__(self, result, served, new, why, approved, own, tests, back):
        self.result, self.served, self.new, self.why, self.approved = result, served, new, why, approved
        self.own, self.tests, self.back, self.memo = own, tests, back, {}
        self.in_new, self.main, self.was = new['rows'].get('master_catalog.csv', set()), holders(new), holders(served)
        self.labels, self.unplaced = labels(served['run'])
        self.had = page_rows(served)
        self.rows = {k: {(b, m): self.cause(k[0], m) for b, m in v if not self.main[(k[0], b)].get(m)}
                     for k, v in self.had.items()}
        self.rows = {k: v for k, v in self.rows.items() if v}
        self.size = {k: len(v) for k, v in self.had.items()}
        self.times = {k: len({window_of(m) for _b, m in v}) for k, v in page_rows(served, multiples=True).items()}
        multiples = page_rows(served, multiples=True)
        self.off_multiples = {k for k, v in multiples.items() if not any(self.main[(f'{k[0]}_multi', b)].get(m) for b, m in v)}
        self.fewer_multiples = {k for k, v in multiples.items() if not all(self.main[(f'{k[0]}_multi', b)].get(m) for b, m in v)}

    def cause(self, S, m):
        """(cause, its text, True when the rule covers it) of the served detection ``m``, which no main page shows."""
        if (S, m) not in self.memo:
            if m in self.why:
                rule, text = self.why[m]
                got = rule, text, rule in REASONS or self.own(m)
            elif m in self.in_new:
                test, text, shown = self.tests.named(S, self.back.get(m, m))
                got = test, text, shown and test in SINGLE_TESTS
            else:
                got = 'unexplained', 'in no table of the new version, and no record names it', False
            self.memo[(S, m)] = got
        return self.memo[(S, m)]

    def disappears(self, row):
        return len(self.rows.get(row, ())) == self.size.get(row, -1)

    def real(self, row):
        return sorted(v for v in self.labels.get(row, ()) if v in REAL_VERDICTS)

    def judge(self, key):
        """[(kind of KINDS, text)]: why the rule does not approve the lost source or queue entry ``key``; empty: approved."""
        cat, band, sid = SR.key_parts(key)
        S, s = cat[0], self.served['sources'].get((cat, band, sid))
        if s is None:
            return [('cause', f'the served {cat} catalog holds no source of the queue\'s name')]
        on = {m: self.main[(S, band)].get(m, set()) for m in s['members']}
        off, still, srcs = sorted(m for m in on if not on[m]), sorted(m for m in on if on[m]), set().union(*on.values())
        bad = [('cause', f'{m}: {c} - {text}') for m in off for c, text, ok in (self.cause(S, m),) if not ok]
        row = (S, s['identity'] or sid)
        multiples = cat.endswith('_multi')
        queues = {c: self.new['queues'].get(q, {}) for q, c in _layout().queues}
        unseen = [m for m in still if not any((x, band) in queues[S] for x in on[m])]
        if unseen:
            bad.append(('queue', '; '.join(f'{m} of {", ".join(sorted(on[m]))}' for m in unseen)))
        if (row in self.off_multiples if multiples else self.disappears(row)) and self.real(row):
            bad.append(('label', f'{", ".join(self.real(row))} on {row[1]}'))
        if not multiples:
            return bad if off else bad + [('cause', 'the main page shows every detection of it, and the queue does not name it')]
        named = any((x, band) in queues[cat] for x in srcs)
        if len(srcs) > 1:
            multi = self.main[(cat, band)]
            if not all(multi.get(m) for m in still):                      # else: judged under their several names
                bad.append(('split', '; '.join(f'{x} ({", ".join(m for m in still if x in on[m])})' for x in sorted(srcs))))
        elif len({window_of(m) for m in still}) > 1 and not named:
            bad.append(('count', f'{next(iter(srcs))} ({", ".join(still)})'))
        elif not off and not (len(still) > 1 and self.times[row] == 1):              # else: fits of one image
            bad.append(('follows', f'{", ".join(sorted(srcs)) or "none"} ({", ".join(still) or "no detection"})'))
        return bad

    def leaves_as(self, key):
        """The class (LEAVES) of the source ``key`` of a multiples page that the rule approves (judge finds nothing)."""
        cat, band, sid = SR.key_parts(key)
        S, s = cat[0], self.served['sources'][(cat, band, sid)]
        main, multi, new = self.main[(S, band)], self.main[(cat, band)], self.new['sources']
        still = [m for m in s['members'] if main.get(m)]
        if not still:
            rows = {(S, self.served['sources'][(S, band, x)]['identity'] or x)
                    for m in s['members'] for x in self.was[(S, band)][m]}
            if all(self.disappears(r) for r in rows):
                return 'row gone'
            return 'others in the band' if any(main.get(m) for r in rows for _b, m in self.had[r]) else 'band gone'
        if all(multi.get(m) for m in still):
            names = {new[(cat, band, x)]['identity'] or x for m in still for x in multi[m]}
            return 'several names' if len(names) > 1 else 'same name' if names == {s['identity'] or sid} else 'other name'
        return 'one image' if len(still) == len(s['members']) else 'one window left'

    def waits(self, key):
        """[('waits', text)]: the loss ``key``, which meets the rule's conditions, is of question 6 (module text, WHAT ANSWER 5
        DOES NOT COVER); else []."""
        cat, band, sid = SR.key_parts(key)
        if cat.endswith('_multi'):
            c = self.leaves_as(key)
            return [('waits', LEAVES[c])] if c in WAITING else []
        row = (cat[0], self.served['sources'][(cat, band, sid)]['identity'] or sid)
        return [] if self.disappears(row) else [('waits', f'its page row {row[1]} stays, {self.shown_as(*row)}')]

    def staying(self, S):
        """(page rows, detections): the main-page rows that stay with fewer detections, those of these losses that no approval of
        their own covers."""
        n = [sum(not self.named(S, b, m) for b, m in v) for k, v in self.rows.items() if k[0] == S and not self.disappears(k)]
        return sum(x > 0 for x in n), sum(n)

    def named(self, S, b, m):
        """The detection is approved itself, or every served source of its band that holds it is (not by this rule)."""
        return m in self.approved or all(SR.source_key(S, b, x) in self.approved for x in self.was[(S, b)][m])

    def verdicts(self):
        """{key: judge} of every lost source and queue entry without another approval."""
        keys = {x['key'] for x in self.result['sources'] + self.result['queues']
                if not any(k in self.approved for k in SR._keys(x))}
        return {k: self.judge(k) for k in sorted(keys)}

    def row_cause(self, row):
        """The one cause of all detections the page row loses, or MANY."""
        c = {x[0] for x in self.rows[row].values()}
        return c.pop() if len(c) == 1 else MANY

    def off_list(self, key, record):
        """[('list', text)]: what of the loss ``key`` is not on the accepted list of ``record`` (module text, (c))."""
        cat, band, sid = SR.key_parts(key)
        S, s = cat[0], self.served['sources'].get((cat, band, sid))
        if s is None:
            return []                                        # judge names it
        lost, bad = listed(record, S), []
        for m in sorted(s['members']):
            if not self.main[(S, band)].get(m) and lost.get(m) != self.cause(S, m)[0]:
                bad.append(('list', f'{m}: lost by {self.cause(S, m)[0]}, in the list ' + (lost.get(m) or 'it stays')))
        row = (S, s['identity'] or sid)
        if cat.endswith('_multi'):
            was = record['multiples'].get(key)
            if was is None:
                bad.append(('list', 'the list does not have it leave the multiples page'))
            elif was in SHOWN and self.leaves_as(key) not in SHOWN:
                bad.append(('list', f'in the list: {LEAVES[was]}; now: {LEAVES[self.leaves_as(key)]}'))
        elif self.disappears(row) and record['rows'][S].get(row[1]) != self.row_cause(row):
            bad.append(('list', f'its page row {row[1]} disappears by {self.row_cause(row)}, in the list '
                        + (f'by {record["rows"][S][row[1]]}' if row[1] in record['rows'][S] else 'it stays')))
        return bad

    def unlisted(self, record):
        """[line]: the page rows that lose more than the accepted list of ``record`` has (None: every loss without an approval
        of its own; module text, WHAT IS NOT ON THE LIST)."""
        out = []
        for S, row in sorted(self.rows):
            lost = listed(record, S) if record else {}
            more = {(b, m): x for (b, m), x in self.rows[(S, row)].items()
                    if not (x[2] and lost.get(m) == x[0]) and not self.named(S, b, m)}
            if more:
                out.append(f'  Stokes {S} {row}' + (f' [{", ".join(sorted(self.labels[(S, row)]))}]' if (S, row) in self.labels
                                                    else '') + (': DISAPPEARS' if self.disappears((S, row)) else
                                                                f': stays, {self.shown_as(S, row)}')
                           + f'; not on the list: {self.text((S, row), more)}')
        return out

    def beside_labels(self):
        """[line]: the real-type labels that find no page row, once for every page row within one beam that disappears or loses
        detections, on the main or the multiples pages."""
        return beside(self.unplaced, lambda k: self.text(k) if k in self.rows else 'detections or leaves the multiples page'
                      if k in self.fewer_multiples else '')

    def counts(self):
        """{Stokes: {'disappear', 'fewer' (page rows that stay with fewer detections), 'detections' (that left the page),
        'causes' {cause: page rows that disappear}, 'detection_causes'}}, {Stokes: {disappearing page row: its cause}}."""
        out, gone = {}, {S: {} for S in 'IV'}
        for S in 'IV':
            mine = {k: v for k, v in self.rows.items() if k[0] == S}
            for (_S, row), v in mine.items():
                if self.disappears((S, row)):
                    gone[S][row] = self.row_cause((S, row))
            n = collections.Counter(x[0] for v in mine.values() for x in v.values())
            out[S] = {'disappear': len(gone[S]), 'fewer': len(mine) - len(gone[S]), 'detections': sum(n.values()),
                      'causes': _sorted(collections.Counter(gone[S].values())), 'detection_causes': _sorted(n)}
        return out, {S: dict(sorted(v.items())) for S, v in gone.items()}

    def shown_as(self, S, row):
        """Text: the main-page rows of the new version that hold detections of the served page row, or that none does."""
        left = {(b, m) for b, m in self.had.get((S, row), ()) if self.main[(S, b)].get(m)}
        at = sorted({x for b, m in left for x in self.main[(S, b)][m]})
        return f'{len(left)} of its {self.size.get((S, row), 0)} detections on {", ".join(at)}' if at else 'none is shown'

    def text(self, row, only=None):
        return '; '.join(f'{m}: ' + (t if t.startswith(c) else f'{c} - {t}') for (_b, m), (c, t, _ok) in sorted(
            (self.rows[row] if only is None else only).items(), key=lambda x: x[0][1]))


def _sorted(counter):
    return dict(sorted(counter.items(), key=lambda x: (-x[1], x[0])))


def _layout():
    from exopipe.phase3.lib.serve import tenmin_removals as TR
    return TR.LAYOUT


def listed(record, S):
    """{cand_id: cause} of every detection of the Stokes ``S`` main page that the accepted list of ``record`` has lost."""
    return {m: cause for row in record['lost'][S].values() for cause, ms in row.items() for m in ms}


def answered(record):
    """The ID of Gregg's ruling on question 6 in the list's 'waits' ('' while there is none; module text)."""
    r = (record.get('waits') or {}).get('ruling')
    return r if isinstance(r, str) and r.startswith('R-GREGG-') else ''


def by_rule(losses, srows, nrows, base=None):
    """({key: PAGE_LOSS} of the sources and queue entries the rule approves, the record of the comparison): {'pinned' (the
    record's name), 'served_differs', 'differences', 'versions', 'counts', 'rows' {Stokes: {disappearing page row: cause}},
    'pinned_rows' (the record's), 'refused' {key: [(kind, text)]}, 'approved' {catalog: sources and queue entries}, 'beyond'
    (the lines that refuse: Losses.unlisted while the list applies, and Losses.beside_labels), 'unlisted' (Losses.unlisted
    while no list applies: named, not refused), 'waits' (question 6 has no answer: what waits is refused), 'meets' (the keys that
    meet (a) and (b)), 'losses'}."""
    record, name = pinned(base)
    now = versions(losses.served, srows, nrows, (record or {}).get('nights'))
    diff, verdicts, counts = differences(record, now), losses.verdicts(), losses.counts()
    other = record is None or record['served'] != now['served']
    meets = sorted(k for k, bad in verdicts.items() if not bad)
    ruling = '' if other else answered(record)
    refused = {k: v for k, v in ((k, bad or ([] if other else losses.off_list(k, record) or ([] if ruling else losses.waits(k))))
                                 for k, bad in verdicts.items()) if v}
    good = {} if other else {k: PAGE_LOSS + (f'; question 6: {ruling}' if losses.waits(k) else '')
                             for k in meets if k not in refused}
    return good, {'pinned': name, 'served_differs': other, 'differences': diff, 'versions': now, 'counts': counts[0],
                  'rows': counts[1], 'pinned_rows': (record or {}).get('rows'), 'refused': refused,
                  'approved': dict(sorted(collections.Counter(SR.key_parts(k)[0] for k in good).items())),
                  'beyond': ([] if other else losses.unlisted(record)) + losses.beside_labels(),
                  'unlisted': losses.unlisted(None) if other else [], 'waits': not other and not ruling, 'meets': meets,
                  'losses': losses}


def leaving(rec):
    """{key: class of LEAVES} of the sources of the multiples pages that meet (a) and (b)."""
    return {k: rec['losses'].leaves_as(k) for k in rec['meets'] if SR.key_parts(k)[0].endswith('_multi')}


def switch_record(rec):
    """What the switch's unit keeps of the comparison."""
    ls = rec['losses']
    return dict(rule=PAGE_LOSS, record=rec['pinned'], approved=rec['approved'], counts=rec['counts'],
                appended=rec['versions']['appended'], rows_that_differ=_rows_that_differ(rec)[0],
                labeled={f'{S} {row}': dict(labels=sorted(ls.labels[(S, row)]), left=sorted(m for _b, m in ls.rows[(S, row)]),
                                            disappears=ls.disappears((S, row)))
                         for S, row in sorted(ls.rows) if (S, row) in ls.labels},
                labeled_off_multiples=[f'{S} {row}' for S, row in sorted(ls.off_multiples) if (S, row) in ls.labels])


def _rows_that_differ(rec):
    """({Stokes: [page rows that disappear now or in the record, not both, or by another cause]}, report lines)."""
    ls, keys, lines = rec['losses'], {}, []
    for S in 'IV':
        now, was = rec['rows'][S], (rec['pinned_rows'] or {}).get(S, {})
        keys[S] = [k for k in sorted(set(now) | set(was)) if now.get(k) != was.get(k)]
        for k in keys[S]:
            lines.append(f'  Stokes {S} {k}: ' + (f'disappears now ({ls.text((S, k))})' if k in now else
                                                  f'stays now: {ls.shown_as(S, k)}')
                         + f'; in the record: {was.get(k) or "it does not disappear"}')
    return keys, lines


def describe(rec):
    """The report's lines (module text, THE COUNTS)."""
    ls, out = rec['losses'], []
    d = rec['differences']
    out.append(f'page losses ({PAGE_LOSS}): '
               + (f'the rule approves NOTHING: the list is not of what is served ({rec["pinned"] or "none"}): {"; ".join(d)}; '
                  f'{len(rec["meets"])} sources and queue entries meet its other conditions' if rec['served_differs'] else
                  f'{sum(rec["approved"].values())} sources approved (' + (', '.join(f'{k} {v}' for k, v in rec['approved'].items())
                                                                           or 'none')
                  + f') by the list {rec["pinned"]}, ' + ('of the same two versions' if not d else 'made for another new version: '
                                                          + '; '.join(d)))
               + f'; {len(rec["refused"])} refused')
    out.append(f'  BEYOND THE LIST, refused: {len(rec["beyond"])}')
    out += ['  ' + x for x in rec['beyond']]
    if rec['unlisted']:
        out.append(f'  no list is of what is served: {len(rec["unlisted"])} page rows lose detections without an approval of '
                   'their own; a source that is lost needs its own approval, a row that stays is only named here')
        out += ['  ' + x for x in rec['unlisted']]
    for L, v in rec['versions']['appended'].items():
        out.append(f'  not in the counts: {L}, {len(v)} nights appended since ({", ".join(f"{n} {k} rows" for n, k in v.items())})')
    for S in 'IV':
        c = rec['counts'][S]
        stay = '%d of them with %d detections that nothing else approves: %s, the switch refuses' % (*ls.staying(S), KINDS['waits'])
        by = collections.Counter()
        for (S_, row), v in ls.rows.items():
            if S_ == S and ls.disappears((S, row)):
                src = {SR.source_key(S, b, x) for b, m in v for x in ls.was[(S, b)].get(m, ())}
                by['named entries and earlier rules' if all(k in ls.approved for k in src) else
                   'the rule' if not rec['served_differs'] and not any(rec['refused'].get(k) for k in src) else 'NOTHING'] += 1
        out.append(f'  Stokes {S}: {c["disappear"]} page rows disappear, approved by ' + (', '.join(
            f'{k} {v}' for k, v in sorted(by.items())) or 'none') + f'; {c["fewer"]} stay with fewer detections'
            + (f' ({stay})' if rec['waits'] and ls.staying(S)[0] else '') + f'; {c["detections"]} detections leave the main page')
        out.append('    page rows that disappear, by cause: ' + _list(c['causes']))
        out.append('    detections that leave the main page, by cause: ' + _list(c['detection_causes']))
    n = collections.Counter((k[0], c) for k, c in leaving(rec).items())
    out.append('  sources of the multiples pages that leave them and meet the conditions of the rule (Stokes I, V): '
               + ('; '.join(f'{words}' + (f' ({KINDS["waits"]})' if rec['waits'] and c in WAITING else '')
                            + f': {n["I", c]}, {n["V", c]}' for c, words in LEAVES.items() if n['I', c] + n['V', c]) or 'none'))
    keys, lines = _rows_that_differ(rec)
    if rec['pinned_rows'] is not None:
        out.append(f'  against the record\'s list of page rows that disappear (Stokes I {len(rec["pinned_rows"]["I"])}, V '
                   f'{len(rec["pinned_rows"]["V"])}): ' + (f'{sum(map(len, keys.values()))} differ' if lines else 'the same rows, '
                                                           'each by the same cause'))
        out += ['  ' + x for x in lines]
    lab = sorted((k for k in ls.rows if k in ls.labels), key=lambda k: (not ls.real(k), k))
    out.append(f'  labeled page rows that lose detections: {len(lab)}, {sum(bool(ls.real(k)) for k in lab)} of them real, probably-real '
               f'or lean-real; {sum(ls.disappears(k) for k in lab)} disappear')
    for k in lab:
        v = '; '.join(f'{x} ({", ".join(js)})' for x, js in sorted(ls.labels[k].items()))
        out.append(f'    Stokes {k[0]} {k[1]} [{v}]: ' + ('DISAPPEARS' if ls.disappears(k) else f'stays, {ls.shown_as(*k)}')
                   + f'; loses {len(ls.rows[k])}: {ls.text(k)}')
    lab = sorted(k for k in ls.off_multiples if k in ls.labels)
    out.append(f'  labeled rows of the multiples pages that leave them (no source of two or more holds a detection of them now): '
               f'{len(lab)}' + ''.join(f'; Stokes {S} {row} ({", ".join(sorted(ls.labels[(S, row)]))}' + ('' if ls.disappears((S, row))
                                       else ', on the main page') + ')' for S, row in lab))
    real = [x for x in ls.unplaced if x[2] in REAL_VERDICTS]
    out.append(f'  labels whose name no served page row has, and neither their detections nor their stored position name one: '
               f'{len(ls.unplaced)}, {len(real)} of them real, probably-real or lean-real' + ''.join(
                   f'; Stokes {S} {name} ({v}, {j}; ' + (f'nearest page row {near["position_row"]}, {near["sep_arcmin"]} arcmin)'
                                                         if near.get('position_row') else 'no page row near)')
                   for S, name, v, j, near in real))
    kinds = collections.defaultdict(list)
    for key, bad in rec['refused'].items():
        for kind, text in bad:
            kinds[kind].append(f'    {key}: {text}')
    for kind, words in KINDS.items():
        if kinds[kind]:
            n = _sorted(collections.Counter(x.split('/')[0].strip() for x in kinds[kind]))
            out.append(f'  NOT approved by the rule - {words}: {len(kinds[kind])} ({_list(n)})')
            out += kinds[kind]
    return out


def _list(d):
    return ', '.join(f'{k} {v}' for k, v in d.items()) or 'none'


# ---- a new record --------------------------------------------------------------------------------------------------------
def record_text(rec, made):
    """The record's file: what the versions compared are, the counts, the page rows that disappear with their cause, every
    page row's lost detections by cause (one row per line), the sources of the multiples pages that meet the rule's conditions,
    each with its class (LEAVES), and what waits for the answer to question 6 (WAITS: without a ruling, in every new record)."""
    v, ls = rec['versions'], rec['losses']
    head = dict(what='the page losses of the 10-minute switch (lib/serve/tenmin_page_losses): the versions compared, the counts, the '
                     'page rows that disappear with their cause, the detections each page row loses by cause, and the sources '
                     'of the multiples pages that leave them and meet the rule\'s conditions, each with its class; "waits" says '
                     'which of these the ruling does not cover', ruling=RULING, waits=WAITS, made=made,
                served=v['served'], new=v['new'], nights=v['nights'], counts=rec['counts'], rows=rec['rows'],
                multiples=leaving(rec), lost='LOST')
    lost = {S: {} for S in 'IV'}
    for (S, row), ms in sorted(ls.rows.items()):
        for (_b, m), (cause, _t, _ok) in sorted(ms.items(), key=lambda x: x[0][1]):
            lost[S].setdefault(row, {}).setdefault(cause, []).append(m)
    text = ',\n'.join(f'  "{S}": {{\n' + ',\n'.join(f'   {json.dumps(row)}: {json.dumps(x, sort_keys=True)}'
                                                  for row, x in lost[S].items()) + '\n  }' for S in 'IV')
    return json.dumps(head, indent=1, sort_keys=True).replace('"LOST"', '{\n' + text + '\n }') + '\n'


def write_record(a, out, made):
    """Write the record of the assessment ``a`` (tenmin_removals.assess) to ``out`` (never over a file); its sha256. The counts
    hold every night of the new version: a record is made without the pinned one's nights."""
    rec = a['page_losses']
    whole = dict(rec, versions=versions(rec['losses'].served, a['served_rows'], a['new_rows']))
    text = record_text(whole, made)
    with open(out, 'x') as f:
        f.write(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv):
    import datetime
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.serve import tenmin_removals as TR, versions as V
    if len(argv) != 2:
        raise SystemExit(__doc__)
    run, out = argv
    U = os.path.join(getattr(CFG.paths, CFG.serve.RUN_ROOT_KEY['sublst']), CFG.serve.RUN_NAME['sublst'])
    cur = V.served(U)
    a = TR.assess(U, cur.run if cur is not None else os.path.realpath(U), run, SR.entries())
    if a is None or a['match']['ambiguous']:
        raise SystemExit(f'REFUSING: {U} serves nothing, or the rows of {run} match its rows ambiguously')
    print('\n'.join(describe(a['page_losses'])))
    print(f'{out}: sha256 {write_record(a, out, datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ"))}')


if __name__ == '__main__':
    import sys
    main(sys.argv[1:])
