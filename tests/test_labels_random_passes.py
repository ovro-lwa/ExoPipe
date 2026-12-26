#!/usr/bin/env python3
"""The labels of the deep pages through random passes and ways back (serve/journals.moved_labels, returned_labels, write_moved), against
a model that follows detections. A label without a row was given on the row of its name at its position, as its line has them, in the
newest version whose page of that row shows it alone.

A run of versions with their pointer log: in each trial the page rows of three to five sources are renamed (few names, so that they are
reused and change places), split, merged, dropped and found again, with the same or with other nights; between the passes a reviewer
labels rows, also with another verdict, and takes labels back, now and then sends a line twice, and before the first pass also labels an
older name, which rows may have later; now and then an earlier version is served again, in part of these cases after a first try that
was killed between the two label files, and later passes start from it. After every step each page row must show what the model says
(Model: the state of a row is that of the rows whose detections it holds), read as the page reads the files (shown); no line of the
reviewer's is changed or missing, a second run adds nothing, and the report names the labels without a row, those of real type that need
an approval, and every other row that holds detections of a source labeled real. Standard library; a scratch directory of its own."""
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_label_carry_position as T                              # noqa: E402

GS, journals, ST = T.GS, T.journals, T.ST
from exopipe.phase3.lib.serve import versions                      # noqa: E402

JV = T.JV
NAMES = [f'J1{k}00+1000' for k in range(6)]
VERDICTS = ('real', 'FP', 'uncertain')


def labels_in(state):
    """{(time, verdict)} that a state lists"""
    return {state[1:]} if state and state[0] == 'label' else set(state[1]) if state and state[0] == 'both' else set()


def joined(states):
    """the state of a page row in the place of rows with ``states``: ('label', time, verdict), ('gone', time: taken back), ('both',
    {(time, verdict)}) or None"""
    said = {x for s in states for x in labels_in(s)}
    if any(s[0] == 'both' for s in states) or len({v for _t, v in said}) > 1:
        return 'both', frozenset(said)
    if said:
        return ('label', *max(said))
    return max(states, default=None)


def most(dets, rows):
    """the rows that hold the most of ``dets``"""
    n = {pg: len(set(dets) & set(ds)) for pg, ds in rows.items()}
    return {pg for pg, k in n.items() if k and k == max(n.values())}


def real(state):
    return any(v == 'real' for _t, v in labels_in(state))


def last(states):
    """what counts of the states of one row: the last, or all when one is of labels that disagree"""
    return joined(states) if any(s[0] == 'both' for s in states) else max(states, key=lambda s: s[1], default=None)


def others(state, dets, rows):
    """[(the rows that show the label, ((any other row that holds some of ``dets``, how many), ...))] for a label of real type"""
    kept = most(dets, rows)
    rest = tuple(sorted((pg, len(set(dets) & set(ds))) for pg, ds in rows.items() if set(dets) & set(ds) and pg not in kept))
    return [(tuple(sorted(kept)), rest)] if rest and real(state) else []


class Model:
    """One version: ``rows`` {name: [detection]}, a detection (source, night), a row's position its first one's source; ``show`` {name:
    state}; ``at`` {name: the source at the position that the line of its label has}; ``apart``: [(state, name of the row that showed it last,
    that source)], the labels without a row; ``first``: no pass has put its labels on its rows, so a label apart belongs to the row
    that the gate finds for it."""

    def __init__(self, rows, first=False):
        self.rows, self.first, self.show, self.apart, self.at = rows, first, {}, [], {}
        self.settled = set()           # rows whose disagreeing labels got one more here (that one taken back, the page shows them again)
        self.older = {}                # {an older name labeled here: its label apart}
        self.asks, self.parts = [], []         # what the report of the step to this version must name: labels of real type, other rows

    @staticmethod
    def find(x, rows, served):
        """(the rows that hold the most of the detections of the row that showed the label ``x`` last, those at its position, these
        detections); ``served``: the other versions that were served, the newest first"""
        dets = next((m.rows[x[1]] for m in served if x[1] in m.rows and m.rows[x[1]][0][0] == x[2]
                     and m.show.get(x[1]) == x[0]), ())
        return most(dets, rows), {pg for pg, ds in rows.items() if ds[0][0] == x[2]}, dets

    def under(self, served):
        """({row: [labels apart that belong to it]}, [(row, a label at its position that stays apart)]), before the first pass: the
        row's own label, or one found by its detections, is never replaced by one of its position; an earlier one of real type stays
        apart when the row shows no other of real type"""
        out, found, beside = collections.defaultdict(list), collections.defaultdict(list), []
        for x in self.apart if self.first else ():
            by, at, _ = self.find(x, self.rows, served)
            if x[0][0] == 'label' and len(by or at) == 1:
                found[min(by or at)].append((bool(by), x))
        for row, xs in found.items():
            own = last([s for s in [self.show.get(row), *(x[0] for by, x in xs if by)] if s])
            for by, x in xs:
                alone = own and real(x[0]) and not real(own)
                if by or not own or not (alone if own[0] != 'both' and x[0][1] < own[1] else own[0] != 'gone'):
                    out[row].append(x)
                else:
                    beside.append((row, x))
        return out, beside

    def keep(self, xs):
        """the labels ``xs`` stay without a row, each once: not one that a row shows, or another of them, or the disagreeing ones list"""
        self.apart = list(xs)
        for x in sorted(xs[::-1], key=lambda x: len(labels_in(x[0]))):
            rest = [y for y in self.apart if y is not x]
            if labels_in(x[0]) <= {k for s in [*self.show.values(), *(y[0] for y in rest)] for k in labels_in(s)}:
                self.apart = rest

    def others_in(self, row, dets, served):
        """the detections of ``row`` that a version showed on a page row with none of ``dets``: another source's"""
        return [d for d in row if d not in dets for m in (self, *served) for ds in m.rows.values() if d in ds and not set(ds) & set(dets)]

    def next(self, rows, served):
        """the version of ``rows`` after this one"""
        new, show = Model(rows), {pg: s for pg, s in self.show.items() if s}
        under, beside = self.under(served)
        on = {pg for pg in self.rows if most(self.rows[pg], rows)}
        asked = [x for pg, xs in [*under.items(), *((pg, [x]) for pg, x in beside)] if pg not in on for x in xs if real(x[0])]
        under = {pg: xs for pg, xs in under.items() if pg in on}
        for pg, more in under.items():
            show[pg] = last(([show[pg]] if pg in show else []) + [x[0] for x in more])
        came, left = collections.defaultdict(list), []
        for pg, s in sorted(show.items()):
            to = most(self.rows[pg], rows)
            for x in to:
                came[x].append(s)
            new.parts += others(s, self.rows[pg], rows)
            if not to and s[0] != 'gone':
                left.append((s, pg, self.at.get(pg)))
                new.asks += [s] if real(s) else []
        back = collections.defaultdict(list)
        for x in self.apart:
            s, (by, at, dets) = x[0], self.find(x, rows, served)
            if any(x in more for more in under.values()):
                continue
            if s[0] == 'label' and len(by) == 1 and not self.others_in(rows[min(by)], dets, served) and all(
                    y[0] != 'both' and y[1] < s[1] for y in came.get(min(by), ())):
                back[min(by)].append(s)
                new.parts += others(s, dets, rows)
            elif s[0] == 'label' and not by and len(at) == 1 and not most(rows[min(at)], self.rows):
                back[min(at)].append(s)
            else:
                left.append(x)
                new.asks += [s] if any(x is y for y in asked) else []
        new.show = {pg: joined(came[pg] + back[pg]) for pg in {*came, *back}}
        new.keep(sorted(left, key=lambda x: not any(x is y for y in self.apart)))
        return new

    def returned(self, since, served):
        """this version served again; ``since``: [(version, {row the reviewer wrote on: {label that it showed before}})]"""
        (under, _beside), late, split = self.under(served), [], []
        for w, wrote in since:
            late += [w.older[row] for row in sorted(set(wrote) - set(w.rows)) if w.older[row] in w.apart]      # (not one replaced since)
            wrote = {row: seen for row, seen in wrote.items() if row in w.rows}
            split += [(w.show[row], w.rows[row]) for row in sorted(wrote)]
            for pg in {x for row in wrote for x in most(w.rows[row], self.rows)}:
                self.settled |= {pg} if (self.show.get(pg) or ' ')[0] == 'both' else set()
                self.show[pg] = joined([s for row, s in w.show.items() if s and pg in most(w.rows[row], self.rows)])
                self.apart = [x for x in self.apart if x not in under[pg]]
            for row, seen in sorted(wrote.items()):
                self.apart, late = ([x for x in xs if not labels_in(x[0]) <= seen] for xs in (self.apart, late))
                if not most(w.rows[row], self.rows) and w.show[row][0] != 'gone':
                    late.append((w.show[row], row, w.at.get(row)))
        self.parts = [x for s, dets in split if any(labels_in(s) <= labels_in(self.show.get(pg)) for pg in most(dets, self.rows))
                      for x in others(s, dets, self.rows)]
        self.keep(self.apart + late)


class Run:
    """the versions of one deep run on disk, the pointer and its log"""

    def __init__(self, rnd):
        self.rnd, self.t, self.n, self.seq = rnd, 0, 0, 0
        self.d = T.tempfile.mkdtemp(dir=T.TOP)
        self.U = f'{self.d}/Run_P3SX'
        self.models, self.left, self.wrote, self.log = {}, {}, collections.defaultdict(list), []
        self.count, self.parked, self.had = collections.Counter(), {}, collections.defaultdict(list)

    def dir(self, vid):
        return f'{self.U}{versions._suffix()}/{vid}/Run_P3SX'

    def make(self, rows, of=None):
        self.n += 1
        vid = f'202612{self.n:02d}T000000Z'
        cat = [T.row(name, *[T.det(100 * s + k, 150.0 + 3 * s, night=f'2025-01-{k + 1:02d}') for s, k in ds])
               for name, ds in rows.items()]
        T.catalogs(self.dir(vid) + '/source_catalogs_V', [r[:7] + ([d for d in r[7]],) for r in cat], 'identity_id')
        p = f'{self.dir(vid)}/source_catalogs_V/23MHz_sources_survivors.csv'
        table = [dict(r, group_identity_id='GDI-%s' % r['best_cand_id']) for r in T.csv.DictReader(open(p))]
        T.table(p, table)
        os.makedirs(f'{self.dir(vid)}/{JV}')
        for name in ('judgements.jsonl', GS.MERGE_CONFLICTS):
            with open(f'{self.dir(vid)}/{JV}/{name}', 'w') as f:
                f.write(self.text(of, name) if of else '')
        if of:
            with open(f'{self.dir(vid)}/../VERSION.json', 'w') as f:
                json.dump({'checks': [{'name': journals.ON_ROWS, 'passed': True}]}, f)
        return vid

    def text(self, vid, name='judgements.jsonl'):
        with open(f'{self.dir(vid)}/{JV}/{name}') as f:
            return f.read()

    def add(self, vid, r):
        with open(f'{self.dir(vid)}/{JV}/judgements.jsonl', 'a') as f:
            f.write(json.dumps(r) + '\n')

    def switch(self, vid):
        now = os.path.basename(os.path.dirname(os.readlink(self.U))) if os.path.islink(self.U) else None
        self.seq += 1
        with open(f'{self.U}{versions._suffix()}/POINTER_LOG.jsonl', 'a') as f:
            f.write(json.dumps({'utc': f'2026-12-01T00:00:{self.seq:02d}Z', 'from': now, 'to': vid}) + '\n')
        if now:
            self.left[now] = self.seq
            os.unlink(self.U)
        os.symlink(self.dir(vid), self.U)

    def rows(self):
        """random page rows: each source's detections in one or two rows, or with another source's, or none; few names"""
        rnd, groups = self.rnd, []
        for s in range(self.sources):
            nights = rnd.choice(([0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2], [2, 3], [4, 5], []))
            ds = [(s, k) for k in nights]
            cut = rnd.randrange(1, len(ds)) if len(ds) > 1 and rnd.random() < 0.3 else len(ds)
            groups += [g for g in (ds[:cut], ds[cut:]) if g]
        while len(groups) > 1 and (len(groups) > len(NAMES) or rnd.random() < 0.25):
            a = groups.pop(rnd.randrange(len(groups)))
            groups[rnd.randrange(len(groups))] += a
        return dict(zip(rnd.sample(NAMES, len(groups)), groups)) or self.rows()

    def older(self, vid):
        """a label under an older name, which no row has, at the position of a source; before the first pass also one that rows have later"""
        m, s, v = self.models[vid], self.rnd.randrange(self.sources), self.rnd.choice(VERDICTS)
        self.t += 1
        name = self.rnd.choice([f'J09{self.t:02d}+1000'] + [x for x in NAMES if len(self.models) == 1 and x not in {*m.rows, *m.older}])
        self.add(vid, T.label(name, v, ra=str(150.0 + 3 * s), dec='10.0', ts=f'2026-11-01T00:{self.t // 60:02d}:{self.t % 60:02d}Z'))
        m.older[name] = ('label', self.t, v), name, s
        m.apart.append(m.older[name])
        self.wrote[vid].append((self.seq, name, None))

    def judge(self, vid):
        """the reviewer on the pages of ``vid``: a label, or the label of a row taken back; the line now and then twice"""
        m = self.models[vid]
        for row in self.rnd.sample(sorted(m.rows), self.rnd.randrange(0, min(3, len(m.rows)) + 1)):
            self.t += 1
            before, ts = m.show.get(row), f'2026-11-01T00:{self.t // 60:02d}:{self.t % 60:02d}Z'
            m.settled |= {row} if before and before[0] == 'both' else set()
            if before and before[0] == 'label' and row not in m.settled and self.rnd.random() < 0.4:
                m.show[row] = ('gone', self.t)
                self.count['taken back'] += 1
                line = dict(T.retract(row), ts=ts)
            else:
                v = self.rnd.choice(VERDICTS)
                line = T.label(row, v, ra=str(150.0 + 3 * m.rows[row][0][0]), dec='10.0', ts=ts)
                m.show[row] = ('label', self.t, v)
            for _ in range(1 + (self.rnd.random() < 0.15)):
                self.add(vid, line)
            self.wrote[vid].append((self.seq, row, before))


def shown(run, names):
    """{name: the state its page shows}: its last label, and the last conflict of its id or its identity while no label settles it"""
    d = f'{run}/{JV}'
    gid = {r['identity_id']: r['group_identity_id']
           for r in T.csv.DictReader(open(f'{run}/source_catalogs_V/23MHz_sources_survivors.csv'))}
    held, last = {}, {}
    for r in map(json.loads, open(f'{d}/judgements.jsonl')):
        held.update({r['source_id']: r if r['action'] == 'classify' else None})
    for r in map(json.loads, open(f'{d}/{GS.MERGE_CONFLICTS}')) if os.path.exists(f'{d}/{GS.MERGE_CONFLICTS}') else ():
        for name in names:
            if name == r['source_id'] or gid.get(name) and gid[name] == r.get('group_identity_id'):
                last[name] = r

    def time_(r):
        return 60 * int(r['ts'][14:16]) + int(r['ts'][17:19]), r['judge_confidence']
    out = {}
    for name in names:
        both, own = {time_(v) for v in last.get(name, {}).get('verdicts', ())}, held.get(name)
        if both and not (own and time_(own) not in both):
            out[name] = 'both', frozenset(both)
        elif own:
            out[name] = ('label', *time_(own))
    return out


def check(run, vid, moved, what):
    """each page row of ``vid`` shows what the model says; the labels without a row are under ids of no row, once each"""
    m, R = run.models[vid], run.dir(vid)
    want = {pg: s for pg, s in m.show.items() if s and s[0] != 'gone'}
    assert shown(R, m.rows) == want, (what, vid, 'shows', shown(R, m.rows), 'want', want, m.rows)
    ids = {r['source_id'] for r in map(json.loads, run.text(vid).splitlines())}
    apart = shown(R, sorted(ids - set(m.rows)))
    assert sorted(s for s in apart.values() if s[0] == 'label') == sorted(x[0] for x in m.apart if x[0][0] == 'label'), (
        what, vid, apart, m.apart)
    assert not any(str(x).count('(no page row') > 1 for x in ids), ids
    ok = ST.copies_repeat_their_line(f'{R}/{JV}/judgements.jsonl')
    assert ok[0], (what, ok)
    asks = sorted(sorted(x['label'].split('|')) for x in moved['lost'])
    assert asks == sorted(sorted(v for _t, v in labels_in(s)) for s in m.asks), (what, moved['lost'], m.asks)
    parts = sorted((tuple(sorted(x['kept'])), tuple(sorted(y[:2] for y in x['parts']))) for x in moved['parts'])
    assert parts == sorted(m.parts), (what, moved['parts'], m.parts)
    run.count['label asked about'] += len(asks)
    run.count['rows beside a label of real type'] += len(parts)


def follow(run, vid, was):
    """counts what the trials must contain: a label parked through three passes, one parked that a row shows again, a name that has a
    third source, a pass from a version served again"""
    m = run.models[vid]
    ids = {r['source_id'] for r in map(json.loads, run.text(vid).splitlines())}
    parked = {x for s in shown(run.dir(vid), {i for i in ids if GS.is_parked(i)}).values() for x in labels_in(s)}
    run.count['parked label returned'] += len(set(run.parked) & {x for s in m.show.values() for x in labels_in(s)})
    run.parked = {x: run.parked.get(x, 0) + 1 for x in parked}
    run.count['parked label in three passes'] += sum(n == 3 for n in run.parked.values())
    for name, ds in m.rows.items():
        if ds[0][0] not in run.had[name]:
            run.had[name].append(ds[0][0])
            run.count['name of a third source'] += len(run.had[name]) == 3
    run.count['pass after a way back'] += was == 'back'


def one_trial(seed):
    rnd = random.Random(seed)
    run = Run(rnd)
    run.sources = rnd.randrange(3, 6)
    vid = run.make(run.rows())
    m = run.models[vid] = Model(run_rows(run, vid), first=True)
    for _ in range(rnd.randrange(0, 3)):                   # labels under names that no row has, before the first pass
        run.older(vid)
    run.switch(vid)
    served, last = [vid], ''

    def others(vid):
        return [run.models[w] for w in sorted(set(served) - {vid}, reverse=True)]
    for step in range(rnd.randrange(3, 8)):
        cur = served[-1]
        run.judge(cur)
        if run.models[cur].first and rnd.random() < 0.4:   # and after labels of the rows
            run.older(cur)
        for w in {*served}:
            run.models[w].at = {r['source_id']: round((float(r['src_ra']) - 150) / 3)
                                for r in map(json.loads, run.text(w).splitlines()) if r['action'] == 'classify'}
        earlier = sorted(set(served) - {cur})
        if earlier and rnd.random() < 0.3:                 # the way back
            v = rnd.choice(earlier)
            own = [[x for x in run.text(w).splitlines() if 'carried_ts' not in x] for w in (v, cur)]
            before = run.text(v)
            since, seen = [], []
            root = os.path.dirname(os.path.dirname(run.dir(v)))
            for w, _utc in versions.served_since(run.U, versions.Version(root, v, 'Run_P3SX')):
                seen.append(w.vid)
            for w in dict.fromkeys(seen[::-1]):
                wrote = {}
                for seq, row, was in run.wrote[w]:
                    if seq >= run.left[v]:
                        wrote.setdefault(row, set()).update(labels_in(was))
                since.insert(0, (run.models[w], wrote))
            run.models[v].returned(since, others(v))
            dirs = [run.dir(w) for w in seen]
            if rnd.random() < 0.3:                         # killed after the first of the two files
                write, n = journals._write_lines, []

                def killed(path, lines):
                    if n:
                        raise KeyboardInterrupt
                    n.append(write(path, lines))
                journals._write_lines = killed
                try:
                    journals.write_moved(run.dir(v), journals.returned_labels(run.dir(v), dirs, (JV,)))
                except KeyboardInterrupt:
                    run.count['killed'] += 1
                finally:
                    journals._write_lines = write
            moved = journals.returned_labels(run.dir(v), dirs, (JV,))
            journals.write_moved(run.dir(v), moved)
            text = run.text(v).splitlines()
            assert run.text(v).startswith(before) and [x for x in text if 'carried_ts' not in x] == own[0] + [
                x for x in dict.fromkeys(own[1]) if x not in own[0]], (seed, step)
            run.models[v].asks = []
            again = journals.returned_labels(run.dir(v), dirs, (JV,))
            assert not any(again[k] for k in ('given', 'given_conflicts', 'copies', 'conflicts')), again
            check(run, v, moved, (seed, step, 'back'))
            run.count['back'] += 1
            last = 'back'
        else:
            v = run.make(run.rows(), of=cur)
            run.models[v] = run.models[cur].next(run_rows(run, v), others(cur))
            before = run.text(v)
            moved = journals.moved_labels(run.dir(cur), run.dir(v), (JV,))
            journals.write_moved(run.dir(v), moved)
            assert run.text(v).startswith(before), (seed, step)
            again = journals.moved_labels(run.dir(cur), run.dir(v), (JV,))
            assert not any(again[k] for k in ('given', 'given_conflicts', 'copies', 'conflicts')), (seed, step, again)
            assert {x for r in moved['lost'] + moved['off'] for x in r['label'].split('|')} >= {
                x for s, _, _ in run.models[v].apart for x in ([y[1] for y in s[1]] if s[0] == 'both' else [s[2]])}, (seed, step, moved)
            check(run, v, moved, (seed, step, 'pass'))
            follow(run, v, last)
            run.count['pass'] += 1
            last = 'pass'
            run.count['both'] += sum(s[0] == 'both' for s in run.models[v].show.values() if s)
        run.switch(v)
        served.append(v)
    return run.count


def run_rows(run, vid):
    """the model's rows of ``vid``, read from the catalog that was written"""
    out = collections.defaultdict(list)
    for r in T.csv.DictReader(open(f'{run.dir(vid)}/source_catalogs_V/23MHz_source_members.csv')):
        k = int(r['cand_id'].rsplit('_', 1)[1])
        out[r['source_id']].append((k // 100, k % 100))
    return dict(out)


def test_random_passes(n=int(os.environ.get('LABEL_TRIALS', '150')), first=0):
    count = collections.Counter()
    for seed in range(first, first + n):
        count += one_trial(seed)
    print(f'{n} trials: ' + ', '.join(f'{v} {k}' for k, v in sorted(count.items())))
    assert min(count[k] for k in ('back', 'pass', 'pass after a way back', 'taken back', 'killed', 'both')) >= n // 15, count
    assert min(count[k] for k in ('parked label in three passes', 'parked label returned', 'name of a third source')) >= n // 30, count


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    for n, f in tests:
        f()
        print('ok', n)
    print(f'ALL {len(tests)} TESTS PASSED (scratch {T.TOP})')


if __name__ == '__main__':
    main()
