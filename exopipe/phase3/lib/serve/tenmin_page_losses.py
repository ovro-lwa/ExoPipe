"""THE PAGE LOSSES OF THE 10-MINUTE SWITCH: what its served-removals gate (tenmin_removals) approves by Gregg's answer 5 of
2026-12-25 (R-GREGG-20261225-THIRTEEN-ANSWERS-..., "Fine. Again, I don't know why this is changing from our very carefully
designed prior version"; the question: accept the 10-minute rows the new grouping removes, 299 Stokes I and 167 Stokes V beyond
those already approved), as a rule and not as a list of rows.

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
      page row of its name; one whose name no page row has any more (its row was renamed) to the row at its stored position,
      and to each of them when several are possible (placed);
  (c) the two versions compared are those the counts were made for: the pinned record (serve.SUBLST_REMOVALS_RECORD) holds the
      sha256 of what is served, and of the new catalog's rows per LST and Stokes on the nights counted. Nights that are not in
      the record (appended since) are named and left out of the sha256. One sha256 that differs, an LST more or less, or no
      record: the rule approves nothing, and says which.
A source of a MULTIPLES page that left it is approved when (a) and (b) hold and what is left of it is no longer a multiple: at
least one detection left the pages, and the main page shows at most one of the others, or the new multiples page still names the
one source that holds them, or it shows every one of the others in the source's band, under several names (the refactor chat
2026-12-25: "passes by rule, under the condition you name: every remaining detection of the served multiple is on the new
multiples pages"; without a test's removal such a source is not lost at all: served_removals follows its detections). So is a source of
which one image's fits are left, in one source of the main page: a multiple is "multiple detections along the time axis" (Gregg
2026-09-05, R-ASSOCIATION-RADIUS-QUADRATURE), and two fits of one image are one time. When it lost no detection, this holds only
if its name on the served multiples page has detections of one 10-minute window alone, over all bands.
Otherwise detections that no test removed are no longer joined, which is a loss made by the grouping (the refactor chat
2026-12-22: "Two or more detections left are a grouping loss, refused"). Those are refused by kind (KINDS) and named.

THE COUNTS (describe): page rows that disappear and page rows that stay with fewer detections, per Stokes and cause, compared
with the record's list row by row: each row that differs is named with its cause or with where it is shown now. Every labeled
row that loses a detection is named with each detection and its cause.

A NEW RECORD, when a build was made again (the counts are then compared again, not trusted):
  python3 -m exopipe.phase3.lib.serve.tenmin_page_losses <build or version directory> <out.json>
compares it with what is served, prints this report and the differences from the pinned record, and writes the record; it changes
nothing else. It is used only when committed under config/approvals with its sha256 in serve.SUBLST_REMOVALS_RECORD.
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
SINGLE_TESTS = ('sigma-stack singleton', '7-8 sigma size/axis (source)', 'source below 7 sigma, unpromoted')   # the builder's
REASONS = ('elevation', 'envelope', 'row_line', 'search_tier')              # of tenmin_removals.RULES
MANY = 'more than one cause'
JOURNALS = ('judgements_{S}', 'judgements_{S}_multi', 'judgements_fpsample_{S}_*')      # directories holding judgements.jsonl
KINDS = {'cause': 'a detection whose cause the rule does not cover',
         'label': 'a page row with a real-type label would disappear',
         'split': 'GROUPING LOSS: two or more of its detections are on the main page in different sources, no longer joined',
         'count': 'one source of the main page holds its detections of two or more 10-minute windows, and the multiples page does '
                  'not name it',
         'follows': 'it lost no detection: the main page shows its one detection, whose name is on the multiples page no more'}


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


def placed(run, S, paths):
    """The present labels of the journal files ``paths`` of ``run``'s Stokes ``S`` pages, each on the page row it belongs to NOW:
    for each file ([(page row, label, stored name, sure)], [(stored name, label, nearest)]). A label under the name of a page
    row is that row's. One under a name that no page row has goes, as when a journal is carried to a new version, to the row
    that grouping_stage.rows_at finds at its stored position (_placed_judgements: of several that meet on one row the last
    given), with ``sure`` False on each row when it finds several; the second list holds those it finds no row for (``nearest``:
    the fields of the nearest one)."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve import journals
    dirs, have, out = journals._sublst_old_catalogs(run, S), None, []
    for p in paths:
        J, on, off = GS._latest_state(p), [], []
        if J:
            if have is None:
                have = {GS._page_id(r) for d in dirs for r in GS._survivor_rows(d).values()}
            with open(p) as f:
                now, at, row_of, newest = GS._placed_judgements(f.readlines(), J, have, dirs)
            for name, r in now.items():
                v, (rows, near) = r.get('judge_confidence') or '', at.get(name, ([], {}))
                if v and (name in have or name in newest):
                    on.append((name, v, newest.get(name, name), True))
                elif v:
                    on += [(x['position_row'], v, name, False) for x in rows]
                    off += [] if rows else [(name, v, near)]
        out.append((on, off))
    return out


def labels(run):
    """({(Stokes, page row): {label: [journal]}}, [(Stokes, stored name, label, journal, nearest)]): the present labels of every
    journal of ``run`` (JOURNALS) on their page rows, and those without one (placed)."""
    out, off = collections.defaultdict(dict), []
    for S in 'IV':
        paths = [p for name in JOURNALS for p in sorted(glob.glob(os.path.join(run, name.format(S=S), 'judgements.jsonl')))]
        for p, (on, without) in zip(paths, placed(run, S, paths)):
            j = os.path.basename(os.path.dirname(p))
            for row, v, name, sure in on:
                out[(S, row)].setdefault(v, []).append(j + stored_as(row, name, sure))
            off += [(S, name, v, j, near) for name, v, near in without]
    return dict(out), off


def stored_as(row, name, sure):
    """Text: under which name the label of the page row is stored, when it is not the row's own."""
    return '' if name == row else f', stored as {name}' + ('' if sure else ', one of several possible rows')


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
        self.in_new, self.main = new['rows'].get('master_catalog.csv', set()), holders(new)
        self.labels, self.unplaced = labels(served['run'])
        self.rows = {k: {(b, m): self.cause(k[0], m) for b, m in v if not self.main[(k[0], b)].get(m)}
                     for k, v in page_rows(served).items()}
        self.rows = {k: v for k, v in self.rows.items() if v}
        self.size = {k: len(v) for k, v in page_rows(served).items()}
        self.times = {k: len({window_of(m) for _b, m in v}) for k, v in page_rows(served, multiples=True).items()}
        self.off_multiples = {k for k, v in page_rows(served, multiples=True).items()
                              if not any(self.main[(f'{k[0]}_multi', b)].get(m) for b, m in v)}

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
        if (row in self.off_multiples if multiples else self.disappears(row)) and self.real(row):
            bad.append(('label', f'{", ".join(self.real(row))} on {row[1]}'))
        if not multiples:
            return bad if off else bad + [('cause', 'the main page shows every detection of it, and the queue does not name it')]
        queue = next(q for q, c in _layout().queues if c == cat)
        named = any((x, band) in self.new['queues'].get(queue, {}) for x in srcs)
        if len(srcs) > 1:
            multi = self.main[(cat, band)]
            if not all(multi.get(m) for m in still):                      # else: judged under their several names
                bad.append(('split', '; '.join(f'{x} ({", ".join(m for m in still if x in on[m])})' for x in sorted(srcs))))
        elif len({window_of(m) for m in still}) > 1 and not named:
            bad.append(('count', f'{next(iter(srcs))} ({", ".join(still)})'))
        elif not off and not (len(still) > 1 and self.times[row] == 1):              # else: fits of one image
            bad.append(('follows', f'{", ".join(sorted(srcs)) or "none"} ({", ".join(still) or "no detection"})'))
        return bad

    def verdicts(self):
        """{key: judge} of every lost source and queue entry without another approval."""
        keys = {x['key'] for x in self.result['sources'] + self.result['queues']
                if not any(k in self.approved for k in SR._keys(x))}
        return {k: self.judge(k) for k in sorted(keys)}

    def counts(self):
        """{Stokes: {'disappear', 'fewer' (page rows that stay with fewer detections), 'detections' (that left the page),
        'causes' {cause: page rows that disappear}, 'detection_causes'}}, {Stokes: {disappearing page row: its cause}}."""
        out, gone = {}, {S: {} for S in 'IV'}
        for S in 'IV':
            mine = {k: v for k, v in self.rows.items() if k[0] == S}
            for (_S, row), v in mine.items():
                if self.disappears((S, row)):
                    c = {x[0] for x in v.values()}
                    gone[S][row] = c.pop() if len(c) == 1 else MANY
            n = collections.Counter(x[0] for v in mine.values() for x in v.values())
            out[S] = {'disappear': len(gone[S]), 'fewer': len(mine) - len(gone[S]), 'detections': sum(n.values()),
                      'causes': _sorted(collections.Counter(gone[S].values())), 'detection_causes': _sorted(n)}
        return out, {S: dict(sorted(v.items())) for S, v in gone.items()}

    def shown_as(self, S, row):
        """Text: the main-page rows of the new version that hold detections of the served page row, or that none does."""
        left = {(b, m) for b, m in page_rows(self.served).get((S, row), ()) if self.main[(S, b)].get(m)}
        at = sorted({x for b, m in left for x in self.main[(S, b)][m]})
        return f'{len(left)} of its {self.size.get((S, row), 0)} detections on {", ".join(at)}' if at else 'none is shown'

    def text(self, row):
        return '; '.join(f'{m}: ' + (t if t.startswith(c) else f'{c} - {t}')
                         for (_b, m), (c, t, _ok) in sorted(self.rows[row].items(), key=lambda x: x[0][1]))


def _sorted(counter):
    return dict(sorted(counter.items(), key=lambda x: (-x[1], x[0])))


def _layout():
    from exopipe.phase3.lib.serve import tenmin_removals as TR
    return TR.LAYOUT


def by_rule(losses, srows, nrows, base=None):
    """({key: PAGE_LOSS} of the sources and queue entries the rule approves, the record of the comparison): {'pinned' (the
    record's name), 'differences', 'versions', 'counts', 'rows' {Stokes: {disappearing page row: cause}}, 'pinned_rows' (the
    record's), 'refused' {key: [(kind, text)]}, 'approved' {catalog: sources and queue entries}, 'losses'}."""
    record, name = pinned(base)
    now = versions(losses.served, srows, nrows, (record or {}).get('nights'))
    diff, verdicts = differences(record, now), losses.verdicts()
    good = {} if diff else {k: PAGE_LOSS for k, bad in verdicts.items() if not bad}
    counts, rows = losses.counts()
    return good, {'pinned': name, 'differences': diff, 'versions': now, 'counts': counts, 'rows': rows,
                  'pinned_rows': (record or {}).get('rows'), 'refused': {k: v for k, v in verdicts.items() if v},
                  'approved': dict(sorted(collections.Counter(SR.key_parts(k)[0] for k in good).items())),
                  'would': sum(not v for v in verdicts.values()), 'losses': losses}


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
               + (f'the rule approves NOTHING: the versions compared are not those the counts were made for ({rec["pinned"] or "none"}'
                  f'): {"; ".join(d)}; {rec["would"]} sources and queue entries would pass the rule otherwise' if d else
                  f'{sum(rec["approved"].values())} sources approved (' + (', '.join(f'{k} {v}' for k, v in rec['approved'].items())
                                                                           or 'none')
                  + f'), the versions compared are those of {rec["pinned"]}')
               + f'; {len(rec["refused"])} refused')
    for L, v in rec['versions']['appended'].items():
        out.append(f'  not in the counts: {L}, {len(v)} nights appended since ({", ".join(f"{n} {k} rows" for n, k in v.items())})')
    for S in 'IV':
        c = rec['counts'][S]
        by = collections.Counter()
        for (S_, row), v in ls.rows.items():
            if S_ == S and ls.disappears((S, row)):
                src = {SR.source_key(S, b, x) for b, m in v for x in _served_sources(ls, S, b, m)}
                by['named entries and earlier rules' if all(k in ls.approved for k in src) else
                   'the rule' if not d and not any(rec['refused'].get(k) for k in src) else 'NOTHING'] += 1
        out.append(f'  Stokes {S}: {c["disappear"]} page rows disappear, approved by ' + (', '.join(
            f'{k} {v}' for k, v in sorted(by.items())) or 'none') + f'; {c["fewer"]} stay with fewer detections; {c["detections"]} '
            f'detections leave the main page')
        out.append('    page rows that disappear, by cause: ' + _list(c['causes']))
        out.append('    detections that leave the main page, by cause: ' + _list(c['detection_causes']))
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
    out.append(f'  labels whose name no served page row has and whose stored position names none either (not compared): '
               f'{len(ls.unplaced)}, {len(real)} of them real, probably-real or lean-real' + ''.join(
                   f'; Stokes {S} {name} ({v}, {j}; ' + (f'nearest page row {near["position_row"]}, {near["sep_arcmin"]} arcmin)'
                                                         if near else 'no page row near)') for S, name, v, j, near in real))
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


def _served_sources(ls, S, band, m):
    if not hasattr(ls, 'was'):
        ls.was = holders(ls.served)
    return ls.was[(S, band)].get(m, ())


def _list(d):
    return ', '.join(f'{k} {v}' for k, v in d.items()) or 'none'


# ---- a new record --------------------------------------------------------------------------------------------------------
def record_text(rec, made):
    """The record's file: what the versions compared are, the counts and the list of page rows that disappear."""
    v = rec['versions']
    head = dict(what='the page losses of the 10-minute switch (lib/serve/tenmin_page_losses): the versions compared, the counts and '
                     'the page rows that disappear with their cause', ruling=RULING, made=made, served=v['served'], new=v['new'],
                nights=v['nights'], counts=rec['counts'], rows=rec['rows'])
    return json.dumps(head, indent=1, sort_keys=True) + '\n'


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
