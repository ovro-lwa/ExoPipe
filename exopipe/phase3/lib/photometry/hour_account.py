"""The account of a per-hour deep photometry run (`photometry --tier deep --epochs <LST>_<date>`): one row for EVERY
(cell, Stokes, night) the run selected, so that none is left out without a word.

Until 2026-12-22 the per-hour run named a cell only when it had a frame or when the frame-list engine refused it: 10h_Blue
2026-12-12, which the deep search had refused, was absent from a run that ended `done`, exit 0.

<out>/hour_account.csv (class photometry_hour_account, content test H1; unit `hour`), one state per row:
  MEASURED       the night's frame was admitted and measured (rows in out/forced_NNN.csv.gz)
  NIGHT-REFUSED  a verdict on this night: data_decisions.csv, a refusal ledger of the deep search, M-NOISE, or an
                 admission reason of the measuring engine
  NO-FRAME       the deep search's own unit record says there was no input for it
  WAITING        the deep search's own unit record says it waits for a Stokes V co-add of the night's calibration (V-WAIT)
  CELL-REFUSED   a step refused the cell: an earlier step of the chain item, the deep search, the deep co-add's
                 admission, or this step's own gates (F-PARENTS, F-PB)
  MISSING        anything else: nothing on record explains why it was not measured
Every state but MISSING quotes its evidence (column evidence) and names the file it is from (column source).

The first four are complete outcomes: the deep search, too, ends `done` for a night a gate refused and `no-input` for one
it had nothing to search in. A cell with a CELL-REFUSED or MISSING row becomes a refused unit `hour.<cell>` that names its
cell, so the step ends exit 2 and the chain records it as `cells-refused` (core/runner.cell_refusals), the state it gives
the deep search when that refuses a cell: the item goes on with its other cells, and never ends `done`. An hour without a
frame to measure in which every row is explained ends `no-input` (exit 3), not `done`."""
import contextlib
import csv
import fcntl
import glob
import json
import os
import re
import zlib

from exopipe.phase3.core import record, v_state
from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.photometry import steps_common as K

FILE = 'hour_account.csv'
COLUMNS = ('lst', 'band', 'date', 'stokes', 'state', 'n_targets', 'n_controls', 'gate', 'evidence', 'source')
MEASURED, NIGHT_REFUSED, NO_FRAME, WAITING, CELL_REFUSED, MISSING = ('MEASURED', 'NIGHT-REFUSED', 'NO-FRAME', 'WAITING',
                                                                     'CELL-REFUSED', 'MISSING')
INCOMPLETE = (CELL_REFUSED, MISSING)        # the states that keep the step from ending `done`
SHARD_FILES = ('forced_%03d.csv.gz', 'blank_%03d.csv', 'frames_%03d.csv')


# ---------------------------------------------------------------------------------------------------------------------
# what is on record about a night that is not in the frame list
# ---------------------------------------------------------------------------------------------------------------------

def chain_refused(cells):
    """{cell: entry} of the ``cells`` an earlier step of this chain item refused (record.UPSTREAM_ENV)."""
    listed = record.upstream_refusals()
    return {x: hit for x, hit in ((x, record.upstream_hit({'cell': x}, listed)) for x in cells) if hit}


def search_record(cell, S, date):
    """(path, record) of the newest unit record of the deep search for (cell, Stokes, night) over every site root of the
    search (deep_omission.search_roots: no record names the node that searched), or (None, None)."""
    from exopipe.phase3.lib.catalog import deep_omission
    best = (None, None)
    for root in deep_omission.search_roots(None):
        p = record.record_path(root, 'search', '%s_%s_%s' % (cell, S, date))
        if os.path.exists(p):
            with open(p) as f:
                r = json.load(f)
            if best[1] is None or str(r.get('finished') or '') > str(best[1].get('finished') or ''):
                best = (p, r)
    return best


def ledger_verdict(attempt_dir, label, cell, S, date):
    """(path, 'kind: row') of the first refusal the published search attempt recorded for the night in this Stokes
    (transients/Run_<label>/refusals/<cell>_<kind>_excluded.csv; which rows count for which Stokes: lib/search/tests
    REFUSAL_KINDS), or (None, None)."""
    from exopipe.phase3.lib.search import tests as ST
    run_dir = os.path.join(attempt_dir, K.cfg().photometry_frames.SRC_RUN_DIR.format(label=label))
    lst, band = cell.split('_', 1)
    for kind, paths in sorted(ST.refusal_files(run_dir).items()):
        scope = (ST.REFUSAL_KINDS.get(kind) or (0, None))[1]
        for p in paths:
            with open(p, newline='') as f:
                for r in csv.reader(f):
                    if len(r) < 3 or (r[0], r[1], r[2]) != (lst, band, date):
                        continue
                    if scope in ('both', S) or (scope == 'row' and len(r) > 3 and r[3] == S):
                        return p, '%s: %s' % (kind, ','.join(r))
    return None, None


def coadd_admission(root, cell, date):
    """(path, row) of the night in the cell's deep co-add admission record (coadd_final/admissions.csv), or (None, None)."""
    from exopipe.phase3.lib.masters.admit import ADMISSIONS
    p = os.path.join(root, cell, 'coadd_final', ADMISSIONS)
    if os.path.exists(p):
        with open(p, newline='') as f:
            for r in csv.DictReader(f):
                if r.get('date') == date:
                    return p, r
    return None, None


class Facts(object):
    """What this run knows: its frame list and the units and records it wrote."""

    def __init__(self, run, args):
        from exopipe.phase3.lib.photometry import steps_deep as D
        self.run, self.D = run, D
        self.roots = D.roots_cells()
        self.cells, self.eps = D.select_cells(args, self.roots)
        self.stokes = [s for s in ('I', 'V') if not args.stokes or s in {x.strip() for x in args.stokes.split(',')}]
        self.label = D.epoch_label(args, D.src_run(args))
        self.up = chain_refused(self.cells)
        self.outd = os.path.join(run.out_root, 'out')
        self.nsh = args.shards or K.cfg().photometry_measure.SHARDS['deep']
        self.units = {u.name: u for u in run.units}
        self.frames_rec = {} if args.frames else record.load_record(run.out_root, run.step, 'frames') or {}
        fu = self.units.get('frames')
        # no list to read: the frames stage of this run found no frame of the hour, or every cell was refused before it
        self.path = None
        if not (fu is not None and fu.status == 'no-input') and set(self.cells) - set(self.up):
            self.path = D.frame_list_for(run, args, 'measure')[0]
        self.rows = D.read_rows(self.path)[1] if self.path else []
        self.keys = {(r['lst'], r['band'], r['date'], r['stokes']): r for r in self.rows}
        cells = sorted({(r['lst'], r['band']) for r in self.rows})
        self.shard_of = {c: i % self.nsh for i, c in enumerate(cells)}
        self.admission = {}
        for s in sorted(set(self.shard_of.values())):
            p = os.path.join(self.outd, SHARD_FILES[2] % s)
            if os.path.exists(p):
                for r in D.read_rows(p)[1]:
                    self.admission[(r['lst'], r['band'], r['date'], r['stokes'])] = (p, r)
        self.dirs, self.atts, self.unsettled = {}, {}, None
        try:
            self.dirs, atts = D.published_frame_dirs(self.label, self.eps, self.cells) if self.label else ({}, [])
            self.atts = {(a['cell'], a['stokes']): a for a in atts}
        except Refusal as e:
            self.unsettled = str(e)

    def state(self, cell, S, date):
        """(state, n_targets, n_controls, gate, evidence, source) of one (cell, Stokes, night)."""
        k = tuple(cell.split('_', 1)) + (date, S)
        if k in self.keys:
            return self._listed(k)
        state, gate, evidence, source = self._unlisted(cell, S, date)
        return state, 0, 0, gate, evidence, source

    def _listed(self, k):
        s = self.shard_of[k[:2]]
        name = 'measure.shard_%02d' % s
        u = self.units.get(name)
        rec = {'status': u.status, 'reason': u.reason} if u is not None else record.load_record(
            self.run.out_root, self.run.step, name) or {'status': 'not run'}
        st, why = rec.get('status'), rec.get('reason')
        src = record.record_path(self.run.out_root, self.run.step, name)
        if st not in ('done', 'skipped-valid'):
            return MISSING, 0, 0, 'F-MISSING', 'its frame is listed, unit %s is %s: %s' % (name, st, why), src
        p, a = self.admission.get(k, (None, None))
        if a is None:
            return MISSING, 0, 0, 'F-MISSING', 'its frame is listed, %s has no row of it' % (SHARD_FILES[2] % s), src
        if a['admitted'] != '1':
            return NIGHT_REFUSED, 0, 0, 'admission', a['reason'], p
        if not int(a['n_targets']):
            return MISSING, 0, 0, 'F-MISSING', 'its frame was admitted and no target was measured', p
        return MEASURED, int(a['n_targets']), int(a['n_controls']), '', a['path'], p

    def _unlisted(self, cell, S, date):
        """(state, gate, evidence, source) of a (cell, Stokes, night) without a frame in the list."""
        lst, band = cell.split('_', 1)
        fsrc = record.record_path(self.run.out_root, self.run.step, 'frames')
        meta = self.frames_rec.get('meta') or {}
        if cell in self.up:
            return CELL_REFUSED, record.UPSTREAM_CODE, record.upstream_reason(self.up[cell]), record.UPSTREAM_ENV
        for c, s, d, p in meta.get('noise_refused') or ():
            if (c, s, d) == (cell, S, date):
                return NIGHT_REFUSED, 'M-NOISE', 'Stokes V thermal noise over the 3x gate of the cell\'s nights: %s' % p, fsrc
        from exopipe.phase3.core import exclusions
        if exclusions.load().is_excluded(lst, band, date):
            return NIGHT_REFUSED, 'data_decisions', 'excluded epoch (core.exclusions)', K.cfg().paths.DATA_DECISIONS
        why = exclusions.Admission().refusal(lst, band, date)
        if why:
            return NIGHT_REFUSED, 'phase2', why, os.path.join(K.cfg().paths.PHASE2_ROOT, lst, date)
        own = self._own_refusal(cell, S, meta, fsrc)
        d = self.dirs.get((cell, S))
        if d and self.D.night_frames(d, cell, S, {lst: {date}}):
            return own or (MISSING, 'F-MISSING', 'the published search attempt holds its frame, the frame list does not name '
                           'it', d)
        p, r = search_record(cell, S, date)
        if r is not None:
            st = r.get('status')
            said = 'the deep search\'s record of %s is %s: %s' % (r.get('finished') or r.get('started'), st, r.get('reason'))
            if st == 'refused':
                return CELL_REFUSED, 'F-UPSTREAM', said, p
            if st == 'no-input':
                return NO_FRAME, 'search', said, p
            if st == v_state.WAITING:
                return WAITING, v_state.CODE, said, p
            if st == 'done':
                a = self.atts.get((cell, S))
                q, row = ledger_verdict(a['dir'], self.label, cell, S, date) if a else (None, None)
                if q:
                    return NIGHT_REFUSED, 'search', row, q
                said += '; no frame of the night and no refusal of it in %s' % (
                    a['dir'] if a else 'a published attempt (there is none%s)' % (': ' + self.unsettled if self.unsettled else ''))
            return own or (MISSING, 'F-MISSING', said, p)
        p, r = coadd_admission(self.roots[cell], cell, date)
        if r is not None and r.get('verdict') == 'refused':
            return CELL_REFUSED, 'F-UPSTREAM', 'the deep co-add refused the night (%s): %s' % (r.get('utc'), r.get('reason')), p
        return own or (MISSING, 'F-MISSING', 'no frame of the night in a published search attempt%s and no unit record of the '
                       'deep search' % (' (%s)' % self.unsettled if self.unsettled else ''), '')

    def _own_refusal(self, cell, S, meta, fsrc):
        """The frame-list engine's refusal of this cell in this Stokes, except 'no search frames', which explains nothing: the
        account says why there is none. A missing Robust -0.75 beam map refuses the Stokes I frames only (_gate_of)."""
        i_map = 'no %s map' % K.cfg().photometry_frames.PB_NAME['I'].format(band=cell.split('_', 1)[1])
        for c, why in meta.get('refused_cells') or ():
            gate = self.D._gate_of(why)
            if c == cell and gate != 'F-NOFRAMES' and (why != i_map or S == 'I'):
                return CELL_REFUSED, gate, why, fsrc
        return None


# ---------------------------------------------------------------------------------------------------------------------
# what earlier runs left in --out
# ---------------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def out_lock(out):
    """One photometry run at a time in ``out``: a non-blocking exclusive flock on the directory itself (no lock file among the
    products), held until the run ends, else Refusal (M-LOCK). Each run numbers the shards from its own frame list: until
    2026-12-22 a second run with --cells moved a table the first was still writing, and ended `done`. Made for the per-hour
    root, which is node-local; between two nodes, on a Lustre --out, it was not tested."""
    os.makedirs(out, exist_ok=True)
    fd = os.open(out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refusal('M-LOCK: another photometry run is writing --out %s (`fuser %s` names its process): nothing moved or '
                          'overwritten' % (out, out)) from None
        yield
    finally:
        os.close(fd)


def _rows_in(path):
    """The rows of a table that name their (cell, date, Stokes), as far as it reads (an interrupted write leaves a cut table
    with a cut last row)."""
    import gzip
    out = []
    try:
        with (gzip.open(path, 'rt', newline='') if path.endswith('.gz') else open(path, newline='')) as f:
            for r in csv.DictReader(f):
                if None not in r.values() and all(r.get(k) for k in ('lst', 'band', 'date', 'stokes')):
                    out.append(r)
    except (OSError, EOFError, ValueError, csv.Error, zlib.error):
        pass
    return out


def left_in(run):
    """[(path, shard number or None, {(lst, date)}, {(cell, Stokes)})] of what earlier runs left in <out>: the frame lists,
    the account and its record, the shard files and the shard records (which name cells, no Stokes: (cell, None)). The sets
    are empty for a file that cannot be read or has no row."""
    f, recs = K.cfg().photometry_frames, os.path.join(run.out_root, '_records', run.step)
    found = [(p, None) for p in [os.path.join(run.out_root, n) for n in (f.FRAMES_FILE, f.STAGED_FRAMES_FILE, FILE)]
             + [record.record_path(run.out_root, run.step, 'hour')] if os.path.exists(p)]
    for pat, rx in ((os.path.join(run.out_root, 'out', '*'), r'^(?:forced|blank|frames)_(\d+)\.csv(?:\.gz)?$'),
                    (os.path.join(recs, 'measure.shard_*.json'), r'^measure\.shard_(\d+)\.json$')):
        for p in sorted(glob.glob(pat)):
            m = re.match(rx, os.path.basename(p))
            if m:
                found.append((p, int(m.group(1))))
    out = []
    for p, s in found:
        if p.endswith('.json'):
            try:
                with open(p) as fh:
                    r = json.load(fh)
            except (OSError, ValueError):
                r = {}
            meta = r.get('meta') or {}
            nights = {(x.split('_', 1)[0], x.rsplit(':', 1)[1]) for x in r.get('admitted') or ()}      # <cell>:<date>
            nights |= {tuple(x.split('_', 1)) for x in meta.get('epochs') or ()}
            keys = {(x, None) for x in meta.get('cells') or ()}
        else:
            rows = _rows_in(p)
            nights = {(r['lst'], r['date']) for r in rows}
            keys = {('%s_%s' % (r['lst'], r['band']), r['stokes']) for r in rows}
        out.append((p, s, nights, keys))
    return out


def other_hour(run, eps):
    """Why this run must not write into --out (M-STRAY), or None: it holds files with nights that --epochs ``eps`` does not
    name, under whatever shard number, or shard files while nothing there that can be read says which hour they are of (a
    killed run leaves its frame list, which does). Asked before the first stage, while nothing is moved or written."""
    left = left_in(run)
    name = lambda p: os.path.relpath(p, run.out_root)                                                    # noqa: E731
    what = '--epochs %s' % ','.join(sorted('%s_%s' % (l, d) for l in eps for d in eps[l]))
    other = [(name(p), sorted('%s_%s' % n for n in nights if n[1] not in eps.get(n[0], ()))) for p, _s, nights, _k in left]
    other = [(p, n) for p, n in other if n]
    if other:
        return 'M-STRAY: --out %s is not the directory of %s: it holds %d files of other nights: %s; nothing moved or overwritten' % (
            run.out_root, what, len(other), ', '.join('%s (%s%s)' % (p, ', '.join(n[:3]), ', ...' if n[3:] else '')
                                                      for p, n in other))
    shard = [name(p) for p, s, _n, _k in left if s is not None]
    if shard and not any(nights for _p, _s, nights, _k in left):
        return 'M-STRAY: --out %s holds %d shard files and nothing that says which hour they are of (cut short or empty), so it is ' \
               'not known to be the directory of %s: %s; nothing moved or overwritten' % (run.out_root, len(shard), what,
                                                                                         ', '.join(shard))
    return None


def clear_strays(run, owner):
    """Move every shard whose files or record are not this run's to <out>/quarantine_superseded_photometry_<run id>/stray/
    (steps_snapshot.quarantine: with checksums, nothing deleted), before any measure unit writes. ``owner``: {shard number:
    {(cell, Stokes)} of its frames in the list measured now}. A shard is this run's when its files name (cell, Stokes) of
    that shard and no other: a retry of the hour with fewer cells numbers its shards again, and an old table would be left
    beside the new ones, or be overwritten when its number is used again (until 2026-12-22). Files that name none (cut
    short) go too. Returns the names moved."""
    shards = {}
    for p, s, _nights, keys in left_in(run):
        if s is not None:
            shards.setdefault(s, []).append((p, keys))
    found = []
    for s, files in sorted(shards.items()):
        own = owner.get(s, set())
        keys = set().union(*(k for _p, k in files))
        if not keys or keys - own - {(c, None) for c, _S in own}:
            found += [p for p, _k in files]
    if found:
        from exopipe.phase3.lib.photometry.steps_snapshot import quarantine
        quarantine(run, 'stray', found, 'not of the shard the frame list measured now gives this number, or cut short')
        print('photometry deep: %d files of shards that are not those of the frame list measured now, moved to %s: %s' % (
            len(found), os.path.join(run.out_root, 'quarantine_superseded_photometry_%s' % run.run_id, 'stray'),
            ', '.join(os.path.basename(p) for p in found)), flush=True)
    return [os.path.basename(p) for p in found]


# ---------------------------------------------------------------------------------------------------------------------
# the account
# ---------------------------------------------------------------------------------------------------------------------

def account(run, args):
    """Write and test hour_account.csv (unit `hour`), print every row, and refuse one unit `hour.<cell>` per cell with a
    CELL-REFUSED or MISSING row. Never skipped by --resume: what is upstream may have changed. No account when the frame list
    itself was refused or failed: the step has then ended as a whole."""
    from exopipe.phase3.lib.photometry import steps_deep as D
    if any(u.name == 'frames' and u.status in ('refused', 'error') for u in run.units):
        return
    fx = Facts(run, args)
    if not fx.rows:
        clear_strays(run, {})
    out = os.path.join(run.out_root, FILE)
    rows = []
    for cell in fx.cells:
        lst, band = cell.split('_', 1)
        for date in sorted(fx.eps[lst]):
            for S in fx.stokes:
                rows.append(dict(zip(COLUMNS, (lst, band, date, S) + fx.state(cell, S, date))))
    n = {s: sum(r['state'] == s for r in rows) for s in (MEASURED, NIGHT_REFUSED, NO_FRAME, CELL_REFUSED, MISSING)}
    nights = sorted('%s_%s' % (l, d) for l in fx.eps for d in fx.eps[l])
    with run.unit('hour', tier='deep', stage='account', epochs=nights, counts=n,
                  states={'%s_%s %s %s' % (r['lst'], r['band'], r['stokes'], r['date']): r['state'] for r in rows}) as u:
        for p in sorted({r['source'] for r in rows if r['source'].startswith('/')} | ({fx.path} if fx.path else set())):
            if os.path.exists(p):
                u.add_input(p)
        u.plan(out, 'photometry_hour_account')
        D.write_rows(out, COLUMNS, rows)
        u.add_output(out, 'photometry_hour_account', cells=fx.cells, stokes=fx.stokes, epochs=nights, frames_csv=fx.path,
                     nshards=fx.nsh)
        if not fx.rows and not any(n[s] for s in INCOMPLETE) and not u.failed_tests():
            raise NoInput('no frame of %s to measure, each (cell, Stokes) explained in %s: %s' % (
                ', '.join(nights), FILE, ', '.join('%d %s' % (v, s) for s, v in n.items() if v)))
    for r in rows:
        print('ACCOUNT %s_%s %s %s: %s%s' % (r['lst'], r['band'], r['stokes'], r['date'], r['state'], ' (%d targets, %d controls)'
                                             % (r['n_targets'], r['n_controls']) if r['state'] == MEASURED else
                                             ' [%s] %s (%s)' % (r['gate'], r['evidence'], r['source'] or 'no record')), flush=True)
    print('ACCOUNT of %s: %d (cell, Stokes): %s' % (', '.join(nights), len(rows), ', '.join(
        '%d %s' % (v, s) for s, v in n.items())), flush=True)
    for cell in fx.cells:
        mine = [r for r in rows if '%s_%s' % (r['lst'], r['band']) == cell and r['state'] in INCOMPLETE]
        name = 'hour.%s' % cell
        if not mine:
            p = record.record_path(run.out_root, run.step, name)        # refused by an earlier run of the hour, not now
            if os.path.exists(p):
                os.remove(p)
            continue
        if run.upstream_refused(name, tier='deep', stage='account', cell=cell):
            continue
        gate = 'F-MISSING' if any(r['state'] == MISSING for r in mine) else mine[0]['gate']
        with run.unit(name, tier='deep', stage='account', cell=cell, stokes=sorted({r['stokes'] for r in mine})) as u:
            u.refuse('%s: %s not measured: %s' % (gate, cell, '; '.join('Stokes %s %s %s: %s' % (
                r['stokes'], r['date'], r['state'], r['evidence']) for r in mine)))
