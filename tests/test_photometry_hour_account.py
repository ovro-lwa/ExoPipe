#!/usr/bin/env python
"""The account of a per-hour deep photometry run (lib/photometry/hour_account.py, content test H1_account): every (cell, Stokes)
of the hour is named with what became of it, and only an hour in which nothing is missing or refused ends `done`.

Until 2026-12-22 the run ended `done`, exit 0, with a cell of the hour in none of its tables and none of its messages (10h Blue,
2026-12-12, which the deep search had refused; PR #267 review, finding 1), and a retry with fewer cells left the earlier run's
shards beside the new ones, one cell in two tables (finding 6).

A synthetic hour, 10h 2099-01-09: the frame list, shard tables, unit records, published attempts, deep search records, refusal
ledgers and co-add admissions are written here, one cell per case; the account runs as the step calls it. Asserts:
  1. the state of each case, its gate, the record it quotes and names, one printed line each; the refused units are the
     cells with a refused or missing row; the runner judges the step's exit 2 `cells-refused` with those cells and codes (the
     cell an earlier step of the chain refused is not counted again); the newest search record decides, over every site root;
  2. an hour whose every row is explained: exit 0, or exit 3 without a frame to measure; one missing Stokes makes it exit 2;
  3. a rerun: the unit hour.<cell> of a cell explained since then is removed; no account after a refused frames unit;
  4. H1 refuses an account that is not what the tables and records hold (a row left out, another count, a state its record
     contradicts, a cell in two tables, a table of no shard, no context);
  5. shards that are not this frame list's (no such number, another cell or Stokes under the number, cut short) are moved to
     quarantine with their checksums before any shard is measured, also when there is nothing to measure;
  6. files of another hour in --out, whatever their shard number and also when only a record names it, refuse before the first
     stage (M-STRAY), nothing moved or written; a killed run of the same hour does not stop its retry;
  7. a second run on the same --out is refused while the first runs (M-LOCK);
  8. the measure stage holds BLAS to one thread, and the code its units run in threads calls none (it can deadlock with the
     fork that starts another unit's engine).
Data-free. Run: python tests/test_photometry_hour_account.py
"""
import argparse
import ast
import contextlib
import csv
import glob
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

from exopipe.phase3.config import CFG                                # noqa: E402
from exopipe.phase3.core import exclusions, record, runner, validate  # noqa: E402
from exopipe.phase3.lib.catalog import deep_omission                 # noqa: E402
from exopipe.phase3.lib.photometry import hour_account as HA         # noqa: E402
from exopipe.phase3.lib.photometry import steps_common as K          # noqa: E402
from exopipe.phase3.lib.photometry import steps_deep as D            # noqa: E402
from exopipe.phase3.lib.photometry import tests as T                 # noqa: E402

FAILS = []
SCRATCH = tempfile.mkdtemp(prefix='hour_account_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)
LST, DATE = '10h', '2099-01-09'
ATT, SITES, COADD = (os.path.join(SCRATCH, x) for x in ('attempts', 'site', 'coadd'))
NSH = 8
ALL = ['frames', 'measure', 'account']             # what a per-hour run of these two stages calls
COLUMNS = list(T.FORCED_COLUMNS) + list(T.RADIO_COLUMNS) + list(T.ENTRY_COLUMNS)

# {scope: (state in Stokes I, in V, gate in I, in V)}: one case each
M, NR, NF, CR, MI = HA.MEASURED, HA.NIGHT_REFUSED, HA.NO_FRAME, HA.CELL_REFUSED, HA.MISSING
CASES = {
    '46MHz': (M, M, '', ''),
    'Green': (M, NR, '', 'M-NOISE'),                    # the V frame over the noise gate (frames record)
    '59MHz': (NR, M, 'admission', ''),                  # the I frame listed, not admitted by the measuring engine
    'Red': (NR, NR, 'search', 'search'),                # both in the search's epochgate ledger
    '41MHz': (NR, MI, 'search', 'F-MISSING'),           # searchtier ledger: Stokes I only
    '55MHz': (NR, NR, 'data_decisions', 'data_decisions'),
    '64MHz': (NF, HA.WAITING, 'search', 'V-WAIT'),      # the search had no input in I; Stokes V waits for a new co-add
    'Blue': (CR, CR, 'F-UPSTREAM', 'F-UPSTREAM'),       # the search refused the cell
    '69MHz': (CR, CR, 'F-UPSTREAM', 'F-UPSTREAM'),      # the co-add refused the night, no search record
    '73MHz': (CR, CR, 'UPSTREAM-REFUSED', 'UPSTREAM-REFUSED'),     # an earlier step of the chain item
    '78MHz': (CR, CR, 'F-PARENTS', 'F-PARENTS'),        # this step's own gate
    '50MHz': (CR, M, 'F-PB', ''),                       # no Robust -0.75 beam map: the Stokes I frames only
    '82MHz': (MI, MI, 'F-MISSING', 'F-MISSING'),        # an attempt without the night's frame, nothing on record
    '36MHz': (MI, MI, 'F-MISSING', 'F-MISSING'),        # the attempt holds the frames, the list does not name them
    '27MHz': (MI, MI, 'F-MISSING', 'F-MISSING'),        # listed, its shard refused
    '23MHz': (M, MI, '', 'F-MISSING'),                  # listed and admitted in V, no target measured
    '18MHz': (MI, MI, 'F-MISSING', 'F-MISSING'),        # searched; the search's ledger refuses another night only
    'Full': (MI, MI, 'F-MISSING', 'F-MISSING')}         # the search of it ended in an error
LISTED = {'46MHz': 'IV', 'Green': 'I', '59MHz': 'IV', '50MHz': 'V', '27MHz': 'IV', '23MHz': 'IV'}
HOLDS = dict(LISTED, Green='IV', **{'78MHz': 'IV', '36MHz': 'IV', '50MHz': 'IV'})      # the published attempt has the frame
NO_ATTEMPT = ('Blue', '69MHz', '73MHz')
UP = json.dumps([{'cell': '10h_73MHz', 'subband': None, 'step': 'masters --tier deep --stages admit', 'code': 'A-X'}])
WHY_BLUE = 'S-MASTER: 10h_Blue: the deep I master is missing'


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + ('' if ok else '  %s' % (detail,)), flush=True)
    if not ok:
        FAILS.append(name)


class _Excluded:
    @staticmethod
    def is_excluded(lst, band, date):
        return (lst, band, date) == (LST, '55MHz', DATE)


def attempt_dir(band, S):
    return os.path.join(ATT, '%s_%s_%s' % (LST, band, S), 'transients')


def hour_attempts(label, lst):
    return [{'cell': '%s_%s' % (LST, b), 'stokes': S, 'node': 'n', 'att': 'a', 'dir': attempt_dir(b, S)}
            for b in CASES if b not in NO_ATTEMPT for S in 'IV']


D.roots_cells = lambda: {'%s_%s' % (LST, b): COADD for b in CASES}
D.hour_attempts = hour_attempts
deep_omission.search_roots = lambda search_out=None: [os.path.join(SITES, x) for x in ('one', 'two')]
exclusions.load = lambda path=None, scope=None: _Excluded
T._excl = lambda scope=None: _Excluded


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)
    return path


def put_rows(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with (gzip.open(path, 'wt', newline='') if path.endswith('.gz') else open(path, 'w', newline='')) as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    return path


# the file an excluded row names as its source must exist (H1); the site's own list does not on a machine without the site
CFG.paths.DATA_DECISIONS = put(os.path.join(SCRATCH, 'data_decisions.csv'), 'lst,date\r\n')


def frame(band, S):
    return os.path.join(attempt_dir(band, S), 'Run_P3S5', CFG.photometry_frames.FRAME_SUBDIR[S], '%s_%s' % (LST, band),
                        '%s_%s_redo_resid_%s.fits' % (DATE, S, band))


def search_record(site, band, S, status, reason='', finished='2099-01-10T00:00:00Z'):
    return put(os.path.join(SITES, site, '_records', 'search', '%s_%s_%s_%s.json' % (LST, band, S, DATE)),
               json.dumps({'status': status, 'reason': reason, 'finished': finished}))


def ledger(band, S, kind, row):
    put(os.path.join(attempt_dir(band, S), 'Run_P3S5', 'refusals', '%s_%s_%s_excluded.csv' % (LST, band, kind)),
        ','.join(row) + '\r\n')


def make_upstream():
    """The published attempts, the search's records and ledgers and the co-add's admissions of every case."""
    for b in CASES:
        for S in 'IV':
            if S in HOLDS.get(b, ''):
                put(frame(b, S), '')
    for S in 'IV':
        search_record('one', 'Red', S, 'done')
        ledger('Red', S, 'epochgate', [LST, 'Red', DATE, 'Red_a'])
        search_record('one', '41MHz', S, 'done')
        ledger('41MHz', S, 'searchtier', [LST, '41MHz', DATE, 'I', '9.0', '5.0', 'ratio2xmedian', '41_a'])
        search_record('two', '64MHz', S, *(('no-input', 'no frame of the night') if S == 'I' else ('waiting', 'V-WAIT: LST 10h')))
        # an older `done` record on one node, the newest one on another refused
        search_record('one', 'Blue', S, 'done', finished='2099-01-09T00:00:00Z')
        search_record('two', 'Blue', S, 'refused', WHY_BLUE)
        search_record('one', '18MHz', S, 'done')
        ledger('18MHz', S, 'epochgate', [LST, '18MHz', '2099-01-08', '18_a'])
        search_record('one', 'Full', S, 'error', 'OSError: a truncated frame')
    put_rows(os.path.join(COADD, '10h_69MHz', 'coadd_final', 'admissions.csv'), ['date', 'verdict', 'reason', 'utc'],
             [{'date': '2099-01-08', 'verdict': 'admitted', 'reason': '', 'utc': 'u0'},
              {'date': DATE, 'verdict': 'refused', 'reason': 'A-RMS: the night is over the limit', 'utc': 'u1'}])


def table_rows(band, S):
    """Two targets with three controls each, as the engine prints them."""
    out = []
    for t in (0, 1):
        x = dict.fromkeys(COLUMNS, '')
        x.update(sample='HWJ', target='T%d' % t, lst=LST, band=band, date=DATE, stokes=S, kind='target', ra='154.25000',
                 dec='49.8%d000' % t, elev='60.00', value='0.1', rms='0.1', snr='1.000', pb='0.5000', flux_pbcorr='0.2',
                 target_ra='154.25000', target_dec='49.8%d000' % t, pos_kind='none', pos_reason='x')
        out += [x] + [dict(x, kind='control', ctrl=str(k), ra='15%d.00000' % k) for k in range(3)]
    return out


def make_run(name, bands, frames=None):
    """<out> of the hour as its frames and measure stages leave it: the frame list, the shard files and the unit records."""
    out = os.path.join(SCRATCH, name)
    listed = {b: s for b, s in (LISTED if frames is None else frames).items() if b in bands}
    fcols = CFG.photometry_frames.FRAME_LIST_COLUMNS
    fl = put_rows(os.path.join(out, 'frames_07.csv'), fcols, [
        dict(dict.fromkeys(fcols, ''), lst=LST, band=b, date=DATE, stokes=S, path=frame(b, S)) for b in sorted(listed)
        for S in listed[b]])
    refused = [('10h_78MHz', 'parents missing: x'), ('10h_50MHz', 'no PB_deep_R075_50MHz.fits map'),
               ('10h_82MHz', 'no search frames')]
    rec = {'status': 'done' if listed else 'no-input', 'outputs': [{'class': 'photometry_frame_list', 'path': fl}] if listed else [],
           'meta': {'frame_list_sha1': K.sha1_file(fl), 'refused_cells': [r for r in refused if r[0][4:] in bands],
                    'noise_refused': [['10h_Green', 'V', DATE, frame('Green', 'V')]] if 'Green' in bands else []}}
    put(record.record_path(out, 'photometry', 'frames'), json.dumps(rec))
    for i, b in enumerate(sorted(listed)):
        put(record.record_path(out, 'photometry', 'measure.shard_%02d' % i), json.dumps(
            dict({'status': 'refused', 'reason': 'M-X: a gate of the engine'} if b == '27MHz' else {'status': 'done'},
                 meta={'cells': ['%s_%s' % (LST, b)]}, admitted=['%s_%s:%s' % (LST, b, DATE)])))
        if b == '27MHz':
            continue
        adm = []
        for S in listed[b]:
            no = (b, S) == ('59MHz', 'I')
            n = 0 if no or (b, S) == ('23MHz', 'V') else 2
            adm.append(dict(lst=LST, band=b, date=DATE, stokes=S, path=frame(b, S), admitted='0' if no else '1',
                            reason='daytime: Sun 12 deg' if no else '', n_targets=n, n_controls=3 * n))
        put_rows(os.path.join(out, 'out', 'frames_%03d.csv' % i), list(adm[0]), adm)
        put_rows(os.path.join(out, 'out', 'forced_%03d.csv.gz' % i), COLUMNS,
                 [r for a in adm if a['n_targets'] for r in table_rows(b, a['stokes'])])
        put_rows(os.path.join(out, 'out', 'blank_%03d.csv' % i), ['lst', 'band', 'date', 'stokes', 'n'],
                 [dict(lst=LST, band=b, date=DATE, stokes=S, n=9) for S in listed[b]])
    return out


def account(out, bands=None, frames_unit=None, env=None, stokes=None):
    """(exit code, Run, {(scope, Stokes): row}, printed text) of the account as run_tier calls it."""
    args = argparse.Namespace(frames=None, shards=NSH, stokes=stokes, cells=','.join('10h_%s' % b for b in bands) if bands else None,
                              epochs='%s_%s' % (LST, DATE), scopes=None, exclude_cells=None, src_run=SCRATCH, run_label='P3S5')
    T._CACHE.clear()
    old = os.environ.pop(record.UPSTREAM_ENV, None)
    if env:
        os.environ[record.UPSTREAM_ENV] = env
    buf = io.StringIO()
    try:
        run = record.Run('photometry', ['test'], out, CFG)
        if frames_unit:
            u = run.unit('frames')
            u.status, u.reason = frames_unit, 'x'
        with contextlib.redirect_stdout(buf):
            HA.account(run, args)
        rc = run.exit_code()
    finally:
        os.environ.pop(record.UPSTREAM_ENV, None)
        if old is not None:
            os.environ[record.UPSTREAM_ENV] = old
    p = os.path.join(out, HA.FILE)
    rows = T.read_csv(p)[1] if os.path.exists(p) else []
    return rc, run, {(r['band'], r['stokes']): r for r in rows}, buf.getvalue()


def h1(out, bands=CASES, **kw):
    T._CACHE.clear()
    ctx = dict(cells=['10h_%s' % b for b in bands], stokes=['I', 'V'], epochs=['%s_%s' % (LST, DATE)],
               frames_csv=os.path.join(out, 'frames_07.csv'), nshards=NSH)
    ctx.update(kw)
    r, = validate.run('photometry_hour_account', os.path.join(out, HA.FILE), **ctx)
    return r['passed'], str(r['detail'])


def test_states():
    out = make_run('hour', CASES)
    rc, run, rows, txt = account(out, env=UP)
    want = {(b, S): (c[i], c[2 + i]) for b, c in CASES.items() for i, S in enumerate('IV')}
    got = {k: (r['state'], r['gate']) for k, r in rows.items()}
    check('1. each (cell, Stokes) of the hour has the state and gate of its case (%d rows)' % len(rows), got == want,
          {k: (got.get(k), want.get(k)) for k in set(got) | set(want) if got.get(k) != want.get(k)})
    lines = [x for x in txt.splitlines() if x.startswith('ACCOUNT 10h_')]
    check('1. one printed line per (cell, Stokes) with its state, and one of the counts',
          sorted(x.replace(':', '', 1).split()[1:5] for x in lines) == sorted(['10h_' + b, S, DATE, want[(b, S)][0]] for b, S in want)
          and 'ACCOUNT of 10h_%s: %d (cell, Stokes): ' % (DATE, len(want)) in txt, txt)
    quoted = {('Blue', 'I'): (WHY_BLUE, '/two/_records/search/10h_Blue_I_%s.json' % DATE),
              ('64MHz', 'I'): ('no frame of the night', '/two/_records/search/10h_64MHz_I_%s.json' % DATE),
              ('64MHz', 'V'): ('V-WAIT: LST 10h', '/two/_records/search/10h_64MHz_V_%s.json' % DATE),
              ('Red', 'V'): ('epochgate: 10h,Red,%s,Red_a' % DATE, '/refusals/10h_Red_epochgate_excluded.csv'),
              ('69MHz', 'I'): ('A-RMS: the night is over the limit', '/10h_69MHz/coadd_final/admissions.csv'),
              ('73MHz', 'V'): ('masters --tier deep --stages admit [A-X]', record.UPSTREAM_ENV),
              ('78MHz', 'I'): ('parents missing: x', '/_records/photometry/frames.json'),
              ('59MHz', 'I'): ('daytime: Sun 12 deg', '/out/frames_%03d.csv' % sorted(LISTED).index('59MHz')),
              ('55MHz', 'I'): ('excluded epoch', CFG.paths.DATA_DECISIONS),
              ('82MHz', 'V'): ('no unit record of the deep search', ''),
              ('41MHz', 'V'): ('is done: ; no frame of the night and no refusal of it in ' + attempt_dir('41MHz', 'V'),
                               '/one/_records/search/10h_41MHz_V_%s.json' % DATE),
              ('18MHz', 'I'): ('is done: ; no frame of the night and no refusal of it in ' + attempt_dir('18MHz', 'I'),
                               '/one/_records/search/10h_18MHz_I_%s.json' % DATE),
              ('Full', 'V'): ('is error: OSError: a truncated frame', '/one/_records/search/10h_Full_V_%s.json' % DATE),
              ('36MHz', 'I'): ('the frame list does not name it', os.path.dirname(frame('36MHz', 'I'))),
              ('27MHz', 'I'): ('M-X: a gate of the engine', '/_records/photometry/measure.shard_%02d.json' % sorted(LISTED).index('27MHz'))}
    bad = {k: (rows[k]['evidence'], rows[k]['source']) for k, (e, s) in quoted.items()
           if e not in rows[k]['evidence'] or not rows[k]['source'].endswith(s)}
    check('1. the evidence quotes the record it is from and names its file (%d cases; Blue: the newest of two sites)' % len(quoted),
          not bad, bad)
    units = {u.name: u for u in run.units}
    lost = sorted('10h_%s' % b for b, c in CASES.items() if {c[0], c[1]} & set(HA.INCOMPLETE))
    check('1. the refused units are the %d cells with a refused or missing row, each quoting it; exit 2' % len(lost),
          rc == 2 and sorted(n for n in units if n != 'hour') == ['hour.' + c for c in lost]
          and all(units['hour.' + c].status == 'refused' for c in lost) and units['hour'].status == 'done'
          and WHY_BLUE in units['hour.10h_Blue'].reason and 'Stokes I ' in units['hour.10h_Blue'].reason
          and 'Stokes V ' in units['hour.10h_Blue'].reason and 'Stokes I ' not in units['hour.10h_23MHz'].reason,
          (rc, {n: (u.status, u.reason) for n, u in units.items()}))
    ref = runner.cell_refusals(runner.step_outcome('photometry', rc, run), rc)
    code = {r['cell']: r['code'] for r in ref or ()}
    want = {c: 'F-MISSING' for c in lost if c != '10h_73MHz'}
    want.update({'10h_Blue': 'F-UPSTREAM', '10h_69MHz': 'F-UPSTREAM', '10h_78MHz': 'F-PARENTS', '10h_50MHz': 'F-PB'})
    check('1. the runner judges exit 2 cells-refused with those cells and codes, 10h_73MHz (refused by the chain before) not '
          'again', code == want, (code, want))
    check('1. H1 passes on it, and says how many are in each state', h1(out)[0] and '%d MISSING' % sum(
        c[:2].count(MI) for c in CASES.values()) in h1(out)[1], h1(out))
    return out


def test_ends():
    ok = ('46MHz', 'Green', '59MHz', 'Red', '55MHz', '64MHz')
    rc, run, rows, _ = account(make_run('explained', ok), ok)
    check('2. an hour whose every row is measured or explained for the night: done, exit 0, unit `hour` only',
          rc == 0 and [(u.name, u.status) for u in run.units] == [('hour', 'done')] and len(rows) == 12, (rc, run.units))
    none = ('Red', '55MHz', '64MHz')
    out = make_run('nothing', none)
    rc, run, rows, _ = account(out, none, frames_unit='no-input')
    check('2. no frame to measure and every row explained: no input, exit 3, the account written', rc == 3 and len(rows) == 6
          and {u.name: u.status for u in run.units} == {'frames': 'no-input', 'hour': 'no-input'}, (rc, rows))
    out = make_run('nothing_missing', none + ('82MHz',))
    rc, run, rows, _ = account(out, none + ('82MHz',), frames_unit='no-input')
    check('2. the same with one cell nothing explains: exit 2, not 3', rc == 2 and rows[('82MHz', 'I')]['state'] == MI, (rc, rows))
    out = make_run('one_stokes', ('46MHz',), {'46MHz': 'I'})
    os.rename(frame('46MHz', 'V'), frame('46MHz', 'V') + '.away')
    try:
        rc, run, rows, _ = account(out, ('46MHz',))
        rc2, _, rows2, _ = account(out, ('46MHz',), stokes='I')
    finally:
        os.rename(frame('46MHz', 'V') + '.away', frame('46MHz', 'V'))
    check('2. one missing Stokes is MISSING, the other measured: exit 2; under --stokes I the hour is Stokes I alone, exit 0',
          rc == 2 and (rows[('46MHz', 'I')]['state'], rows[('46MHz', 'V')]['state']) == (M, MI) and rc2 == 0
          and list(rows2) == [('46MHz', 'I')], (rc, rows, rc2, rows2))


def test_rerun():
    bands = ('46MHz', '82MHz')
    out = make_run('rerun', bands)
    left = record.record_path(out, 'photometry', 'hour.10h_82MHz')
    rc = account(out, bands)[0]
    had = os.path.exists(left)
    ps = [search_record('one', '82MHz', S, 'no-input', 'no frame of the night') for S in 'IV']
    try:
        rc2 = account(out, bands)[0]
    finally:
        for p in ps:
            os.remove(p)
    check('3. a cell missing at first and explained at the rerun: exit 2, then 0, its refused unit record removed',
          (rc, had, rc2, os.path.exists(left)) == (2, True, 0, False), (rc, had, rc2, os.path.exists(left)))
    out = make_run('no_list', bands)
    rc, run, rows, _ = account(out, bands, frames_unit='refused')
    check('3. no account after a refused frames unit: the step has ended as a whole',
          rc == 2 and not rows and [u.name for u in run.units] == ['frames'], (rc, rows))


def test_h1(good):
    """Each change of the account or of the files under it that H1 must refuse, on a copy."""
    def copy(name, change=None, cell=None, drop=None, **kw):
        out = os.path.join(SCRATCH, 'h1_' + name)
        shutil.copytree(good, out)
        p = os.path.join(out, HA.FILE)
        cols, rows = T.read_csv(p)
        for r in rows:
            if (r['band'], r['stokes']) == cell:
                r.update(change or {})
        put_rows(p, cols, [r for r in rows if (r['band'], r['stokes']) != drop])
        return out

    def refuses(what, out, needle, **kw):
        ok, why = h1(out, **kw)
        check('4. H1 refuses %s' % what, not ok and needle in why, (ok, why))

    check('4. H1 passes on the unchanged copy', h1(copy('same'))[0], h1(os.path.join(SCRATCH, 'h1_same')))
    refuses('a left-out missing row (10h 82 MHz Stokes V)', copy('drop', drop=('82MHz', 'V')), 'missing 10h_82MHz_%s_V' % DATE)
    refuses('another number of targets', copy('count', {'n_targets': '3'}, ('46MHz', 'I')), 'the account says')
    refuses('MEASURED where no table has rows', copy('claim', {'state': M, 'gate': '', 'n_targets': '2', 'n_controls': '6'},
                                                     ('82MHz', 'I')), 'in no table')
    refuses('a measured frame called missing', copy('hide', {'state': MI, 'gate': 'F-MISSING', 'n_targets': '0',
                                                             'n_controls': '0'}, ('46MHz', 'V')), 'not measured')
    refuses('NO-FRAME quoting a search record that is refused', copy('contradict', {'state': NF}, ('Blue', 'I')),
            'the record it quotes is refused')
    refuses('a state without evidence', copy('mute', {'evidence': ''}, ('Red', 'I')), 'without gate, evidence or source')
    refuses('an unknown state', copy('state', {'state': 'fine'}, ('82MHz', 'I')), "state 'fine'")
    refuses('a source that does not exist', copy('gone', {'source': os.path.join(SCRATCH, 'nowhere')}, ('Red', 'I')),
            'does not exist')
    two = copy('two')
    a, b = ('forced_%03d.csv.gz' % sorted(LISTED).index(x) for x in ('46MHz', '50MHz'))
    shutil.copy(os.path.join(two, 'out', a), os.path.join(two, 'out', b))
    refuses('a cell in two tables', two, '10h_46MHz is in 2 tables')
    old = copy('old')
    shutil.copy(os.path.join(old, 'out', a), os.path.join(old, 'out', 'forced_007.csv.gz'))
    refuses('a table that is no shard of the frame list', old, 'forced_007.csv.gz is of no shard')
    refuses('to compare with nothing (no cells given)', copy('ctx'), 'nothing to compare', cells=())


def tree(out):
    """{file under <out>: its bytes}"""
    return {os.path.relpath(os.path.join(d, f), out): open(os.path.join(d, f), 'rb').read()
            for d, _, fs in os.walk(out) for f in fs}


def shard_files(s):
    return ['blank_%03d.csv' % s, 'forced_%03d.csv.gz' % s, 'frames_%03d.csv' % s, 'measure.shard_%02d.json' % s]


def cut(out, s, record_too=False):
    """Shard ``s`` as an interrupted write leaves it: none of its tables can be read."""
    for f in shard_files(s)[:3]:
        with open(os.path.join(out, 'out', f), 'r+b') as fh:
            fh.truncate(20)
    if record_too:
        with open(record.record_path(out, 'photometry', 'measure.shard_%02d' % s), 'r+b') as fh:
            fh.truncate(20)


def test_strays():
    bands = ('46MHz', '59MHz', 'Green')                         # shards 0, 1, 2
    def clear(out, owner):
        run = record.Run('photometry', ['test'], out, CFG)
        with contextlib.redirect_stdout(io.StringIO()):
            moved = HA.clear_strays(run, {s: {('10h_' + b, S) for b, ss in o.items() for S in ss} for s, o in owner.items()})
        return moved, os.path.join(out, 'quarantine_superseded_photometry_%s' % run.run_id)

    out = make_run('strays', bands)
    cut(out, 2)
    before = tree(out)
    same = clear(out, {0: {'46MHz': 'IV'}, 1: {'59MHz': 'IV'}, 2: {'Green': 'I'}})[0] == [] and tree(out) == before
    moved, q = clear(out, {0: {'46MHz': 'IV'}, 1: {'59MHz': 'IV'}})
    after, man = tree(out), T.read_csv(os.path.join(q, 'MANIFEST_sha256.csv'))[1]
    want = shard_files(2)
    check('5. the files and record of a shard the list no longer has (cut short, named by its record) are moved to quarantine '
          'unchanged, each in the manifest; the owned shards stay; with every shard owned nothing moves', same
          and sorted(moved) == want == sorted(os.path.basename(r['moved_to']) for r in man)
          and sorted(x for x in before if x not in after) == sorted(
              os.path.join('out', f) if f.endswith(('csv', 'gz')) else os.path.join('_records', 'photometry', f) for f in want)
          and sorted(before[x] for x in before if x not in after) == sorted(
              v for k, v in after.items() if k not in before and '/stray/' in k)
          and all(after[x] == before[x] for x in after if x in before), (same, moved, man, sorted(after)))
    out = make_run('renumbered', bands)
    moved, _ = clear(out, {0: {'59MHz': 'IV'}, 1: {'Green': 'I'}})
    check('5. a retry without 10h 46 MHz numbers the shards again: 0 and 1 are now other cells, and their old files and '
          'records are moved too, before anything is written over them', sorted(moved) == sorted(
              shard_files(0) + shard_files(1) + shard_files(2)) and not os.listdir(os.path.join(out, 'out')), moved)
    out = make_run('one_fewer_stokes', bands)
    moved, _ = clear(out, {0: {'46MHz': 'I'}, 1: {'59MHz': 'IV'}, 2: {'Green': 'I'}})
    check('5. a shard with rows of a Stokes the list no longer has is moved, the others stay', sorted(moved) == shard_files(0), moved)
    out = make_run('record_only', bands)
    for f in shard_files(0)[:3]:
        os.remove(os.path.join(out, 'out', f))
    moved, _ = clear(out, {0: {'59MHz': 'IV'}, 1: {'59MHz': 'IV'}, 2: {'Green': 'I'}})
    check('5. a record without tables, of another cell than the shard now has, is moved', moved == shard_files(0)[3:], moved)
    out = make_run('nothing_says', bands)
    cut(out, 1, record_too=True)
    moved, _ = clear(out, {0: {'46MHz': 'IV'}, 1: {'59MHz': 'IV'}, 2: {'Green': 'I'}})
    check('5. a shard whose tables and record all are cut short is moved, whatever its number', sorted(moved) == shard_files(1), moved)

    from exopipe.phase3.lib.photometry import steps_snapshot as SS
    out = make_run('bad_move', bands)
    real = os.replace

    def damages(src, dst):
        real(src, dst)
        with open(dst, 'ab') as f:
            f.write(b'x')
    os.replace = damages
    try:
        SS.quarantine(record.Run('photometry', ['test'], out, CFG), 'stray', [os.path.join(out, 'out', 'blank_000.csv')], 'x')
        why = 'no refusal'
    except record.Refusal as e:
        why = str(e)
    finally:
        os.replace = real
    check('5. a moved file whose checksum differs after the move is refused', why.startswith('SM-STALE: quarantine checksum of ')
          and 'blank_000.csv' in why, why)

    none = ('Red', '55MHz')
    out = make_run('no_rows_strays', ('46MHz',))
    os.remove(os.path.join(out, 'frames_07.csv'))
    make_run('no_rows_strays', none)                            # the hour again: an empty list, the earlier shard still there
    rc, run, rows, txt = account(out, none, frames_unit='no-input')
    check('5. an hour without a frame to measure: the shards an earlier run left are moved before the account; exit 3, H1 passes',
          rc == 3 and not os.listdir(os.path.join(out, 'out')) and len(glob.glob(os.path.join(out, 'quarantine_*', 'stray', '*'))) == 4
          and h1(out, none)[0], (rc, txt, h1(out, none)))


def tier_run(out, night=DATE, dry_run=False, stages=('frames', 'measure'), stage=None):
    """(the refusal or None, [stages called, the account], [what a dry run says it would refuse]) of steps_deep.run_tier with
    its stages replaced by ``stage(run, args)`` and the account by none."""
    called = []

    def fake(st):
        def f(run, args):
            called.append(st)
            if stage:
                stage(run, args)
            return [argparse.Namespace(name=st, status='done')]
        return f
    args = argparse.Namespace(frames=None, shards=NSH, stokes=None, cells=None, epochs='%s_%s' % (LST, night), scopes=None,
                              exclude_cells=None, src_run=SCRATCH, run_label='P3S5')
    run = record.Run('photometry', ['test'], out, CFG, dry_run=dry_run)
    old = D.STAGE_FUNCS, HA.account
    D.STAGE_FUNCS, HA.account = {st: fake(st) for st in old[0]}, lambda run, args: called.append('account')
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            D.run_tier(run, args, list(stages))
        why = None
    except record.Refusal as e:
        why = str(e)
    finally:
        D.STAGE_FUNCS, HA.account = old
    return why, called, getattr(run, 'photometry_would_refuse', [])


def test_other_hour():
    """--out holds files of 10h 2099-01-09 and the run is of 10h 2099-01-10, shards 0, 1, 2 its own as well."""
    bands, other = ('46MHz', '59MHz', 'Green'), '2099-01-10'
    lists = ('frames_07.csv',)

    def left(name, drop=(), cuts=(), records_too=False):
        out = make_run(name, bands)
        for s in cuts:
            cut(out, s, records_too)
        for f in drop:
            os.remove(os.path.join(out, f))
        return out
    recs = [os.path.join('_records', 'photometry', 'measure.shard_%02d.json' % s) for s in range(3)]
    tabs = [os.path.join('out', f) for s in range(3) for f in shard_files(s)[:3]]
    cases = {'its tables': (left('o_tables', lists + tuple(recs)), tabs),
             'tables cut short, named by their records': (left('o_records', lists, (0, 1, 2)), recs),
             'one shard cut short with its record, beside two that can be read': (
                 left('o_cut', lists, (1,), True), [x for x in tabs + recs if '01' not in x]),
             'its frame list alone': (left('o_list', tabs + recs), list(lists))}
    out = left('o_account', tabs + recs + list(lists))
    account(make_run('o_full', bands), bands)
    shutil.copy(os.path.join(SCRATCH, 'o_full', HA.FILE), out)
    cases['its account alone'] = (out, [HA.FILE])
    out = left('o_hour_record', tabs + recs + list(lists))
    shutil.copy(record.record_path(os.path.join(SCRATCH, 'o_full'), 'photometry', 'hour'), os.path.join(out, '_records', 'photometry'))
    cases['the record of its account alone'] = (out, [os.path.join('_records', 'photometry', 'hour.json')])
    for what, (out, named) in cases.items():
        before = tree(out)
        why, called, _ = tier_run(out, other)
        check('6. files of another hour refuse before the first stage, each named with its night, nothing moved or written: '
              + what, (why or '').startswith('M-STRAY: ') and 'holds %d files of other nights' % len(named) in why
              and all('%s (10h_%s)' % (f, DATE) in why for f in named) and not called and tree(out) == before, (why, called))
        why, called, _ = tier_run(out)
        check('6. the same files are no obstacle to a run of their own hour: ' + what, (why, called) == (None, ALL), (why, called))
    out = cases['its tables'][0]
    why, called, would = tier_run(out, other, dry_run=True)
    check('6. a dry run says it would refuse, and plans on', why is None and len(would) == 1 and 'M-STRAY: ' in would[0]
          and called == ['frames', 'measure'], (why, called, would))
    out = left('o_unknown', lists, (0, 1, 2), True)
    before = tree(out)
    why, called, _ = tier_run(out)
    check('6. shard files that cannot be read, with nothing beside them that says which hour: refused, all named, nothing moved',
          (why or '').startswith('M-STRAY: ') and 'nothing that says which hour' in why and all(f in why for f in tabs + recs)
          and not called and tree(out) == before, (why, called))
    out = left('o_killed', (), (0, 1, 2), True)
    check('6. the same beside this hour\'s frame list (a run of the hour that was killed): the retry runs',
          tier_run(out)[:2] == (None, ALL), tier_run(out))
    check('6. an empty --out, and one that does not exist yet: the run starts', tier_run(os.path.join(SCRATCH, 'o_new'))[0] is None
          and tier_run(os.path.join(SCRATCH, 'o_new'))[0] is None)


def test_lock():
    out = make_run('locked', ('46MHz',))
    before, inside = tree(out), []
    why, called, _ = tier_run(out, stage=lambda run, args: inside.append(tier_run(out)))
    check('7. a second run on the same --out while the first is in a stage is refused (M-LOCK, --out named), no stage '
          'called, nothing moved or written; the first goes on', (why, called) == (None, ALL) and len(inside) == 2
          and all((w or '').startswith('M-LOCK: ') and out in w and not c for w, c, _ in inside) and tree(out) == before, (why, inside))

    def fails(run, args):
        raise record.Refusal('x')
    check('7. the lock ends with the run, also with one that was refused', tier_run(out, stage=fails)[0] == 'x'
          and tier_run(out)[0] is None)
    child = ('import fcntl, os, sys\nfcntl.flock(os.open(sys.argv[1], os.O_RDONLY), fcntl.LOCK_EX | fcntl.LOCK_NB)\nprint("held", flush=True)\n'
             'sys.stdin.read()\n')
    p = subprocess.Popen([sys.executable, '-c', child, out], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        p.stdout.readline()
        got = tier_run(out)[0], tier_run(out, dry_run=True)[0], tier_run(out, stages=('cutouts', 'cutmeasure'))[0]
    finally:
        p.communicate()
    check('7. held by another process: refused; a dry run and the tier cutouts, which use no shard, do not ask for it; free '
          'when that process ends', (got[0] or '').startswith('M-LOCK: ') and got[1:] == (None, None) and tier_run(out)[0] is None, got)


def test_blas_threads():
    """steps_common.one_blas_thread in a fresh process: numpy's pool is loaded before it, SciPy brings its own inside."""
    child = ('import os, sys\nsys.path.insert(0, sys.argv[1])\nimport numpy\nfrom threadpoolctl import threadpool_info\n'
             'from exopipe.phase3.lib.photometry import steps_common as K\n'
             'n = lambda: sorted(d["num_threads"] for d in threadpool_info())\n'
             'e = lambda: [os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]\n'
             'a, e0 = n(), e()\nwith K.one_blas_thread():\n    b = n()\n    import scipy.linalg\n    c = n()\n'
             'print("@", a, b, c, n()[-1:] == a[-1:], e() == e0 == ["2", None, None], flush=True)\n')
    env = {k: v for k, v in os.environ.items() if k not in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    p = subprocess.run([sys.executable, '-c', child, REPO], env=dict(env, OMP_NUM_THREADS='2'), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    txt = p.stdout.decode()
    check('8. while the shards are measured every BLAS pool of the process has one thread, numpy\'s that was loaded and '
          'SciPy\'s that loads meanwhile; afterwards the threads and the environment are as before',
          p.returncode == 0 and '@ [2] [1] [1, 1] True True' in txt, txt)
    old = sys.modules.get('threadpoolctl')
    sys.modules['threadpoolctl'] = None
    try:
        with K.one_blas_thread():
            why = 'ran'
    except record.Refusal as e:
        why = str(e)
    finally:
        sys.modules.pop('threadpoolctl')
        if old is not None:
            sys.modules['threadpoolctl'] = old
    check('8. without threadpoolctl the measure stage is refused (M-BLAS)', why.startswith('M-BLAS: '), why)


def blas_calls(source):
    """(line, what) of every matrix product or linear-algebra call in ``source`` that numpy hands to BLAS/LAPACK."""
    names = {'dot', 'vdot', 'inner', 'matmul', 'tensordot', 'linalg', 'polyfit', 'cov', 'corrcoef'}
    out = []
    for x in ast.walk(ast.parse(source)):
        if isinstance(x, (ast.BinOp, ast.AugAssign)) and isinstance(x.op, ast.MatMult):
            out.append((x.lineno, '@'))
        elif isinstance(x, ast.Attribute) and x.attr in names:
            out.append((x.lineno, x.attr))
        elif isinstance(x, ast.keyword) and x.arg == 'optimize':        # einsum with it goes through tensordot
            out.append((x.value.lineno, 'optimize'))
        elif isinstance(x, (ast.Import, ast.ImportFrom)):               # from numpy import dot; import scipy.linalg
            what = (getattr(x, 'module', None) or '').split('.') + [w for a in x.names for w in a.name.split('.')]
            out += [(x.lineno, w) for w in what if w in names][:1]
    return sorted(out)


def test_no_blas():
    """The measure units run as threads of one process: one starts its engine (fork) while others run their content tests. OpenBLAS
    stops its thread pool at a fork, so a threaded product in another thread can wait for it for ever, and the step hangs (10h
    2026-12-12 on 2026-12-22, in T8_complete). The code those threads run therefore calls no BLAS; what the modules it calls
    do is not seen here: for them the measure stage holds BLAS to one thread (test_blas_threads)."""
    found = {}
    for mod in (T, HA, D, K, validate, record, runner):
        with open(mod.__file__) as f:
            b = blas_calls(f.read())
        if b:
            found[os.path.basename(mod.__file__)] = b
    check('8. no BLAS product in the code the measure units run in threads', not found, found)
    seen = blas_calls('a @ b\na @= b\nnp.dot(a, b)\na.dot(b)\nnp.linalg.norm(a)\nnp.einsum("ij,jk", a, b, optimize=True)\n'
                      'from numpy import dot\nimport scipy.linalg\nfrom numpy.linalg import norm\nfrom numpy import sum\n'
                      'np.einsum("ij,jk", a, b)\nnp.sum(a * b)\n')
    check('8. the scan sees @, @=, dot, linalg, an optimized einsum and their imports, and passes a plain einsum, a sum and '
          'another import', [x[0] for x in seen] == [1, 2, 3, 4, 5, 6, 7, 8, 9], seen)


def main():
    try:
        make_upstream()
        good = test_states()
        test_ends()
        test_rerun()
        test_h1(good)
        test_strays()
        test_other_hour()
        test_lock()
        test_blas_threads()
        test_no_blas()
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    print('%d checks failed: %s' % (len(FAILS), FAILS) if FAILS else 'all checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
