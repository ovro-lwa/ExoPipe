"""The pre-search frame quarantine's records (the refactor chat's decision of 2026-11-27, cutover row 64 step 2): a NEW round,
Run_SEARCH_QUARANTINE_<launch date>, whose manifest of record lives under archive.RECORDS_ROOT, never under paths.OPS_ROOT;
production's p3s5_state manifests and launch epoch are read only.

Checks, data-free (a scratch archive, ops root and records root; the scratch archive is paths.PHASE3_ARCHIVE_ROOT, so the
production branch of lib/archive/quarantine runs):
  round        round_for: 'launch-date' = the launch epoch's UTC date; a literal passes; a non-name refuses
  launch       launch_epoch reads archive_quarantine.LAUNCH_EPOCH_FILE under the records root; unset refuses
  apply        quarantine_for_search on the production branch moves the earlier frames into the new round, writes the round's
               record and one manifest of record per (cell, Stokes) under the records root (the content test passes on it),
               and leaves the ops root byte for byte as it was (production's manifests and launch epoch untouched, nothing
               added); the helper is never run
  new round    a round production used (its Run in the archive, no v2 record: 20261004, the 11-13 launch's 20261113), a round
               of another launch epoch, and a records root under the ops root each refuse before anything moves
  search       the search's quarantine stage (a scratch run): reads the v2 launch epoch, plans into Run_SEARCH_QUARANTINE_<launch
               date> (the only round the engine then takes a predecessor from), refuses production's launch epoch (an earlier
               round); it never names paths.OPS_ROOT
  begin-launch the operator step that writes the launch file (decision (1)): plan writes nothing; apply writes the epoch
               atomically (no temporary file left), an output of the unit with its content test; an existing file refuses, named; --retire-launch moves it first into its
               own round's records directory beside ROUND.json; a second launch on one UTC date, an occupied retirement
               place, a production records root the allowance does not open (G2) and a records root under paths.OPS_ROOT
               refuse; the narrow allowance key 'archive:search_deep' opens it; the key is protected; through the CLI
  round        archive_quarantine.ROUND_DEFAULT is 'launch-date', as search_run.QUARANTINE_ROUND (decision (3))
  round 2      fix round 2 of 2026-11-27: the run reads its launch once (a rewritten launch file switches no unit); begin-launch
               refuses a non-finite epoch, one later than now plus 60 s or earlier than the newest recorded launch, before
               anything is written (4); a launch file in a round's records directory makes the round taken (5);
               --retire-launch refuses while a deep search holds a cell lock (3); the new file is written before the old is
               retired, and a failure at the last link restores the old (6); a null record epoch is a Refusal (6)
  job-created  search_run.QUARANTINE_EPOCH 'job-created' passes in the window (and in a scratch run beside a configured
               allowance) and refuses, naming 'launch-file', whenever the run's archive root or --out is a production path
               (gate G3's test), whatever the allowance (decision (4), fix round 2 (10))
  own key      a production run of the search under its allowance key moves what it is about to replace before it writes: an
               append the frames a failed try left (its nights only; the next retry into '<round>_r2'), a fresh search the
               whole (cell, Stokes), also frames written since the launch; without the archive or the rounds' records
               directory open it refuses - gate G3, the quarantine (G2), the detect stage - before the first frame
  killed unit  a unit killed at four places between the plan of the moves and the engine's first write, then tried again:
               nothing in quarantine replaced, every file listed once; a record that does not agree with the files refuses;
               killed in the middle of the manifest's header or row or of the round's record: ended by the next try
  the rest     several workers opening one round; an append of two nights, and of an excluded night (its frames stay); a failed
               membership precheck; a frame that changes between the plan and its move; the manifest's content test on joined
               and cut rows; an --out under the archive or the quarantine's records
Run: python tests/test_search_quarantine_records.py
"""
import contextlib
import csv
import glob
import hashlib
import inspect
import io
import json
import os
import shutil
import sys
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
if os.path.isfile('/lustre/gh/main/exopipe_ops/exopipe3_site.py'):       # absent on a data-free machine: no site file is loaded
    os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

import numpy as np                                                      # noqa: E402
from astropy.io import fits                                             # noqa: E402

from exopipe.phase3.config import CFG                                   # noqa: E402
from exopipe.phase3.core import validate                                # noqa: E402
from exopipe.phase3.core.record import Refusal                          # noqa: E402
from exopipe.phase3.lib.archive import quarantine as Q                  # noqa: E402
from exopipe.phase3.lib.archive import tests as Q_tests                 # noqa: E402
from exopipe.phase3.lib.search import deep_step as DS                   # noqa: E402

T = f'/tmp/exopipe3_tests_search_quarantine_records_{os.getpid()}'
ARCH, OPS, REC, OUT = (os.path.join(T, x) for x in ('archive', 'ops', 'records', 'out'))
RUN = 'Run_20260909_000000'
CELL, LST, SC = '12h_27MHz', '12h', '27MHz'
PROD_LAUNCH = 1794570845.0                       # production's p3s5_state/launch_epoch: 2026-11-13T11:54:05Z (round 20261113)
PROD_ROUNDS = ('20261004', '20261113')           # production's rounds: their Runs are in the archive fixture, no v2 record
LAUNCH_SPAN_DAYS = range(-1, 13)                 # the epochs the launch checks use, in days after test_apply's launch: the
                                                 # last is new5 + 1 day = cur + 3 days = launch + 10 (two days of margin)
PROD_ARCH = CFG.paths.PHASE3_ARCHIVE_ROOT         # the configured (production) archive root, before setup points it at scratch
N, FAILS = [0], []


def check(name, ok, detail=None):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name)
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print('      ', str(detail)[:1500])


class Unit:
    def __init__(self):
        self.meta, self.notes, self.outputs = {}, [], []

    def check(self, *a, **k):
        pass

    def note(self, m):
        self.notes.append(m)

    def add_output(self, p, cls, **k):
        self.outputs.append((p, cls))


def frame(st, date, mtime):
    rob = 'Robust-0.75' if st == 'I' else 'Robust+0.0'
    p = os.path.join(ARCH, LST, date, RUN, SC, st, 'deep',
                     f'{SC}_{st}_deep_Taper_{rob}_dewarped_aligned_msub_ssub_LST12h_{date.replace("-", "")}T050000.fits')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fits.writeto(p, np.full((4, 4), 1.0, np.float32), overwrite=True)
    os.utime(p, (mtime, mtime))
    return p


def unit_of(st, dates=None):
    """A search unit of CELL: a fresh search, or the append of ``dates``."""
    return types.SimpleNamespace(cell=CELL, lst=LST, scope=SC, stokes=st, name=f'{CELL}_{st}', dates=list(dates or []),
                                 mode='incremental' if dates else 'fresh')


def in_archive(st, root=None):
    """The search frames of (CELL, st) in the archive's generation Run, sorted."""
    return sorted(glob.glob(os.path.join(root or ARCH, LST, '*', RUN, SC, st, 'deep', '*_msub*.fits')))


def tree(root):
    """{relative path: (size, md5, mtime_ns)} of every file under root (a scratch directory)."""
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            st = os.stat(p)
            out[os.path.relpath(p, root)] = (st.st_size, hashlib.md5(open(p, 'rb').read()).hexdigest(), st.st_mtime_ns)
    return out


def setup():
    shutil.rmtree(T, ignore_errors=True)
    for d in (ARCH, OPS, REC, OUT):
        os.makedirs(d)
    # production's state: its launch epoch and an old round's manifest (read only), its rounds' Runs in the archive
    os.makedirs(os.path.join(OPS, 'p3s5_state', 'frame_quarantine'))
    open(os.path.join(OPS, 'p3s5_state', 'launch_epoch'), 'w').write(f'{int(PROD_LAUNCH)}\n')
    with open(os.path.join(OPS, 'p3s5_state', 'frame_quarantine', f'{CELL}_I.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(CFG.archive.QUARANTINE_COLUMNS)
        w.writerow(['/x/old.fits', '/y/old.fits', 1, 'd41d8cd98f00b204e9800998ecf8427e', CELL, 'I', '2026-10-04T00:00:00Z'])
    for r in PROD_ROUNDS:
        os.makedirs(os.path.join(ARCH, f'Run_SEARCH_QUARANTINE_{r}', LST))
    CFG.paths.PHASE3_ARCHIVE_ROOT = ARCH
    CFG.paths.ARCHIVE_RUN = RUN
    CFG.paths.OPS_ROOT = OPS
    CFG.paths.PRODUCTION_WRITES = False          # the scratch roots are outside every production tree: G2 passes on its own
    CFG.archive.RECORDS_ROOT = REC
    CFG.search_run.PRODUCTION_WORK_ROOT = os.path.join(T, 'prod_work')    # begin-launch's cell-lock probe: never production's


def test_round_and_launch():
    ok_ = (Q.round_for(PROD_LAUNCH, 'launch-date') == '20261113' and Q.round_for(1795737600.0, 'launch-date') == '20261127'
           and Q.round_for(PROD_LAUNCH, 'T1') == 'T1')
    bad = []
    for x in ('../x', 'a/b', ''):
        try:
            Q.round_for(PROD_LAUNCH, x)
            bad.append(x)
        except Refusal:
            pass
    check('round_for: launch-date is the launch epoch\'s UTC date (production\'s 11-13 launch -> 20261113); a literal round '
          'passes; a round that is not a plain name refuses', ok_ and not bad, bad)
    lf = Q.K.expand(CFG.archive_quarantine.LAUNCH_EPOCH_FILE)
    try:
        Q.launch_epoch()
        unset = False
    except Refusal:
        unset = True
    os.makedirs(os.path.dirname(lf), exist_ok=True)
    open(lf, 'w').write('1795737600\n')
    check('launch_epoch: the v2 launch file under archive.RECORDS_ROOT (not production\'s p3s5_state/launch_epoch); unset '
          'refuses', unset and Q.launch_epoch() == 1795737600.0 and lf.startswith(REC + '/') and not Q.under_ops_root(lf), lf)


def past_launch(now=None):
    """test_apply's launch: about 20 days ago, so the later launches below are past too (begin-launch, item (4)), and moved
    a day earlier at a time until no launch of the test (LAUNCH_SPAN_DAYS) falls on a production round's UTC date. Such a
    round's Run is in the archive fixture with no v2 record, so a launch on its date is refused for that reason, not the one
    the check tests: on 2026-11-29 launch + 4 days fell on 2026-11-13 and the retired-already check failed."""
    t = round((time.time() if now is None else now) - 20 * 86400, 3)
    while any(Q.round_for(t + d * 86400, 'launch-date') in PROD_ROUNDS for d in LAUNCH_SPAN_DAYS):
        t -= 86400
    return t


def test_past_launch():
    """past_launch never puts a launch of the test on a production round's date, on any day of a year around them."""
    bad = []
    for k in range(-60, 330):
        now = PROD_LAUNCH + k * 86400
        t = past_launch(now)
        if t + 12 * 86400 > now or any(Q.round_for(t + d * 86400, 'launch-date') in PROD_ROUNDS for d in LAUNCH_SPAN_DAYS):
            bad.append(Q.round_for(now, 'launch-date'))
    check('past_launch: on each of 390 days around the production rounds, every launch of the test is past and none is on '
          'a production round\'s UTC date (the 2026-11-29 failure: launch + 4 days on 20261113)', not bad, bad[:5])


def test_apply():
    launch = past_launch()
    rnd = Q.round_for(launch, 'launch-date')
    old = [frame(st, d, launch - 86400) for st in ('I', 'V') for d in ('2024-12-18', '2024-12-19')]
    new = frame('I', '2024-12-20', launch + 60)
    ops0 = tree(OPS)
    got = {}
    for st in ('I', 'V'):
        u = Unit()
        got[st] = (Q.quarantine_for_search(u, CELL, st, launch, rnd, apply=True, precheck=False, check_writer=False), u)
    rdir = os.path.join(REC, 'frame_quarantine', f'Run_SEARCH_QUARANTINE_{rnd}')
    mans = {st: os.path.join(rdir, f'{CELL}_{st}.csv') for st in ('I', 'V')}
    rows = {st: list(csv.DictReader(open(m))) if os.path.exists(m) else [] for st, m in mans.items()}
    moved = all(not os.path.exists(p) and os.path.exists(os.path.join(ARCH, f'Run_SEARCH_QUARANTINE_{rnd}',
                                                                      os.path.relpath(p, ARCH))) for p in old)
    rec = json.load(open(os.path.join(rdir, 'ROUND.json')))
    check('apply (production branch): the earlier frames moved into Run_SEARCH_QUARANTINE_<launch date>, the frame newer than '
          'the launch kept; the manifest of record per (cell, Stokes) under the records root, the round\'s record naming the '
          'launch epoch', moved and os.path.exists(new) and [len(rows['I']), len(rows['V'])] == [2, 2]
          and rec['round'] == rnd and rec['launch_epoch'] == launch
          and all(got[st][1].outputs == [(mans[st], 'quarantine_manifest')] for st in ('I', 'V')),
          (rnd, {k: len(v) for k, v in rows.items()}, rec, [g[1].outputs for g in got.values()]))
    r = validate.run('quarantine_manifest', mans['I'])
    check('the round\'s manifest of record passes its content test (rows_quarantined)', all(x['passed'] for x in r),
          [x['detail'] for x in r])
    check('paths.OPS_ROOT byte for byte as before the apply: production\'s manifests and launch epoch untouched, nothing added',
          tree(OPS) == ops0, sorted(set(tree(OPS)) ^ set(ops0)))
    src = inspect.getsource(Q)
    check('the production helper (p3s5_quarantine_frames.py, which writes p3s5_state) is never run: no helper call in the '
          'module; every apply takes the port\'s move loop', 'HELPER' not in src.split('def launch_epoch', 1)[1]
          and '_apply_helper' not in src and 'K.quarantine_move(' in inspect.getsource(Q.quarantine_for_search))
    return launch, rnd


def test_refusals(launch, rnd):
    extra = frame('I', '2024-12-21', launch - 86400)
    ops0, arch0 = tree(OPS), tree(ARCH)

    def refused(fn):
        try:
            fn()
            return False, 'not refused'
        except Refusal as e:
            return True, str(e)[:160]
    r = {}
    r['20261004 (production\'s first round)'] = refused(lambda: Q.quarantine_for_search(
        Unit(), CELL, 'I', launch, '20261004', apply=True, precheck=False, check_writer=False))
    r['production\'s launch epoch (round 20261113)'] = refused(lambda: Q.quarantine_for_search(
        Unit(), CELL, 'I', PROD_LAUNCH, Q.round_for(PROD_LAUNCH, 'launch-date'), apply=True, precheck=False,
        check_writer=False))
    r['the plan of round 20261004'] = refused(lambda: Q.quarantine_for_search(
        Unit(), CELL, 'I', launch, '20261004', apply=False, precheck=False, check_writer=False))
    r['this round with another launch epoch'] = refused(lambda: Q.quarantine_for_search(
        Unit(), CELL, 'I', launch + 1.0, rnd, apply=True, precheck=False, check_writer=False))
    CFG.archive.RECORDS_ROOT = os.path.join(OPS, 'records')
    try:
        r['a records root under paths.OPS_ROOT'] = refused(lambda: Q.quarantine_for_search(
            Unit(), CELL, 'I', launch + 7 * 86400, Q.round_for(launch + 7 * 86400, 'launch-date'), apply=True,
            precheck=False, check_writer=False))
    finally:
        CFG.archive.RECORDS_ROOT = REC
    check('a round production used, its plan, another launch\'s round, and a records root under paths.OPS_ROOT each refuse',
          all(v[0] for v in r.values()), r)
    check('... before anything moved or was written: the archive and paths.OPS_ROOT as they were, no records directory for '
          'the refused rounds', tree(ARCH) == arch0 and tree(OPS) == ops0 and os.path.exists(extra)
          and not os.path.exists(os.path.join(REC, 'frame_quarantine', 'Run_SEARCH_QUARANTINE_20261004'))
          and not os.path.exists(os.path.join(REC, 'frame_quarantine', 'Run_SEARCH_QUARANTINE_20261113')),
          sorted(set(tree(ARCH)) ^ set(arch0)))


def test_search_stage():
    lf = Q.K.expand(CFG.archive_quarantine.LAUNCH_EPOCH_FILE)
    launch = time.time() + 3 * 86400            # a later launch: a fresh round, every frame earlier
    open(lf, 'w').write(f'{launch!r}\n')
    rnd = Q.round_for(launch, 'launch-date')
    item = unit_of('I')
    ctx = dict(out=OUT, t0=time.time(), archive_root=os.path.join(OUT, 'archive_mirror'))        # a scratch run
    sr = CFG.search_run
    check('search_run: the round is the launch date, the epoch the v2 launch file (no key of the search names '
          'p3s5_state/launch_epoch)', sr.QUARANTINE_ROUND == 'launch-date' and sr.QUARANTINE_EPOCH == 'launch-file'
          and not hasattr(sr, 'LAUNCH_EPOCH_FILE'))
    ops0 = tree(OPS)
    u, f = Unit(), {}
    DS.stage_quarantine(u, item, ctx, f)
    plan = os.path.join(OUT, 'quarantine_plan', f'{CELL}_I.csv')
    rows = list(csv.DictReader(open(plan)))
    check('the search\'s quarantine stage (a scratch run, a fresh search): plans every archived frame of the (cell, Stokes) into '
          'Run_SEARCH_QUARANTINE_<launch date>, moves none; the manifest of record named under the records root; the round '
          'handed on to the detect stage (the only round the engine takes a predecessor from)',
          sorted(r['path'] for r in rows) == in_archive('I') and all(f'/Run_SEARCH_QUARANTINE_{rnd}/' in r['dest'] for r in rows) and ctx.get('launch') == (launch, rnd)
          and u.meta.get('quarantine_round') == rnd and u.meta.get('launch_epoch') == launch
          and DS.archive_predecessor_roots(dict(ctx, archive_root=ARCH))[1] == Q.quarantine_root(ARCH, rnd)
          and all(float(r['launch_epoch']) == launch for r in rows)
          and any(os.path.join(REC, 'frame_quarantine', f'Run_SEARCH_QUARANTINE_{rnd}', f'{CELL}_I.csv') in n for n in u.notes),
          (rows[:1], u.notes))
    open(lf, 'w').write(f'{int(PROD_LAUNCH)}\n')
    u2 = Unit()
    DS.stage_quarantine(u2, item, ctx, {})           # the same run: its launch read once, at its start
    rows2 = list(csv.DictReader(open(plan)))
    check('fix round 2 (3): the run reads the launch epoch and round ONCE (ctx \'launch\', the run\'s state): a launch file '
          'rewritten while the run goes on switches no unit\'s round - the next unit still plans into this run\'s round',
          ctx['launch'] == (launch, rnd) and u2.meta.get('quarantine_round') == rnd
          and all(f'/Run_SEARCH_QUARANTINE_{rnd}/' in r['dest'] for r in rows2), (ctx.get('launch'), u2.meta))
    try:
        DS.stage_quarantine(Unit(), item, dict(ctx, launch=None), {})               # a new run reads the new file
        r = 'not refused'
    except Refusal as e:
        r = str(e)
    check('a new run\'s quarantine stage refuses production\'s launch epoch (round 20261113: an earlier round)',
          '20261113' in r and 'earlier' in r, r[:200])
    code = [ln.split('#', 1)[0] for ln in inspect.getsource(DS.stage_quarantine).splitlines()]
    check('paths.OPS_ROOT untouched by the stage; the stage\'s code never reads it',
          tree(OPS) == ops0 and not any('OPS_ROOT' in ln for ln in code), [ln for ln in code if 'OPS_ROOT' in ln])


def refused(fn):
    """(refused?, the words). Any other error is not a refusal: it is returned, so that the check that expects one fails."""
    try:
        fn()
        return False, 'not refused'
    except Refusal as e:
        return True, str(e)
    except Exception as e:                        # noqa: BLE001 - reported by the check
        return False, f'no refusal but {type(e).__name__}: {e}'


def test_begin_launch(launch, rnd):
    """decision (1) of 2026-11-27: the launch file is written by an operator step, never by hand."""
    from exopipe.phase3 import cli
    lf = Q.K.expand(CFG.archive_quarantine.LAUNCH_EPOCH_FILE)
    os.remove(lf)                                    # the earlier checks wrote it by hand
    ops0 = tree(OPS)
    plan = Q.begin_launch(Unit(), epoch=launch, apply=False)
    check('begin-launch plan: names the launch file, the epoch and its round; writes nothing',
          plan['launch_file'] == lf and plan['launch_epoch'] == launch and plan['round'] == rnd and not os.path.exists(lf), plan)
    Q.begin_launch(Unit(), epoch=launch, apply=True)
    left = [x for x in os.listdir(os.path.dirname(lf)) if x.endswith('.tmp')]
    check('begin-launch apply: the launch file holds the epoch (launch_epoch reads it back), no temporary file left',
          Q.launch_epoch() == launch and not left, (open(lf).read(), left))
    r = {'an existing launch file, no --retire-launch': refused(lambda: Q.begin_launch(Unit(), epoch=launch + 86400 * 2,
                                                                                         apply=True))}
    same = launch + 1.0
    r['a second launch on the same UTC date'] = refused(lambda: Q.begin_launch(Unit(), epoch=same, retire=True, apply=True))
    check('begin-launch refuses an existing launch file (naming it, pointing to --retire-launch) and a second launch on one '
          'UTC date (one round per launch), the launch file as it was',
          all(v[0] for v in r.values()) and lf in r['an existing launch file, no --retire-launch'][1]
          and '--retire-launch' in r['an existing launch file, no --retire-launch'][1] and Q.launch_epoch() == launch
          and Q.round_for(same, 'launch-date') == rnd, r)
    new2 = launch + 86400 * 2
    rdir = os.path.join(REC, 'frame_quarantine', f'Run_SEARCH_QUARANTINE_{rnd}')
    p2 = Q.begin_launch(Unit(), epoch=new2, retire=True, apply=True)
    ret = os.path.join(rdir, os.path.basename(lf))
    check('begin-launch --retire-launch: the earlier launch file moved into its own round\'s records directory beside its '
          'ROUND.json (that launch\'s epoch), the new epoch written; paths.OPS_ROOT untouched',
          p2['retired_to'] == ret and os.path.exists(os.path.join(rdir, 'ROUND.json')) and float(open(ret).read()) == launch
          and Q.launch_epoch() == new2 and tree(OPS) == ops0, (p2, os.listdir(rdir)))
    open(lf + '.x', 'w').write(f'{launch!r}\n')
    os.replace(lf + '.x', lf)                        # a launch of round rnd again: its retirement place is taken
    r2 = refused(lambda: Q.begin_launch(Unit(), epoch=new2 + 86400 * 2, retire=True, apply=True))
    check('begin-launch --retire-launch refuses when the round\'s retired launch file is there already',
          r2[0] and 'retired already' in r2[1] and Q.launch_epoch() == launch, r2)
    os.remove(lf)
    # G2: a production records root - refused without the narrow allowance, written with 'archive:search_deep'
    pr = os.path.join(T, 'prod_records')
    keep = (CFG.archive.RECORDS_ROOT, CFG.paths.PRODUCTION_ROOTS, CFG.paths.PRODUCTION_WRITES_ALLOWED)
    try:
        CFG.archive.RECORDS_ROOT = pr
        CFG.paths.PRODUCTION_ROOTS = tuple(CFG.paths.PRODUCTION_ROOTS) + (pr,)
        CFG.paths.PRODUCTION_WRITES_ALLOWED = {}
        plf = Q.K.expand(CFG.archive_quarantine.LAUNCH_EPOCH_FILE)
        g2 = refused(lambda: Q.begin_launch(Unit(), epoch=new2, apply=True))
        g2ok = g2[0] and g2[1].startswith('G2') and "'archive:search_deep'" in g2[1] and not os.path.exists(plf)
        CFG.paths.PRODUCTION_WRITES_ALLOWED = {Q.ALLOW_KEY: (pr,)}
        Q.begin_launch(Unit(), epoch=new2, apply=True)
        allowed = Q.launch_epoch() == new2 and plf.startswith(pr + '/')
        CFG.archive.RECORDS_ROOT = os.path.join(OPS, 'records')
        ops = refused(lambda: Q.begin_launch(Unit(), epoch=new2, apply=True))
    finally:
        CFG.archive.RECORDS_ROOT, CFG.paths.PRODUCTION_ROOTS, CFG.paths.PRODUCTION_WRITES_ALLOWED = keep
    check('begin-launch under a production records root: refused (G2) while paths.PRODUCTION_WRITES is False and no '
          'allowance opens it, nothing written; written when the narrow allowance opens it to \'archive:search_deep\'; a '
          'records root under paths.OPS_ROOT refuses', g2ok and allowed and ops[0] and 'OPS_ROOT' in ops[1], (g2, ops))
    check('archive_quarantine.LAUNCH_EPOCH_FILE is a protected key (no --set moves it); ROUND_DEFAULT is \'launch-date\', as '
          'search_run.QUARANTINE_ROUND (decision (3))',
          CFG.protected('archive_quarantine.LAUNCH_EPOCH_FILE') and CFG.archive_quarantine.ROUND_DEFAULT == 'launch-date'
          == CFG.search_run.QUARANTINE_ROUND)
    # the CLI: archive quarantine --begin-launch (no --cells), --retire-launch only with it
    co = os.path.join(T, 'cli_out')
    new4 = new2 + 86400 * 5
    rc = cli.main(['archive', 'quarantine', '--begin-launch', '--launch-epoch', repr(new4), '--apply', '--out', co,
                   '--cores', 'none'])
    rp = os.path.join(co, '_records', 'archive', 'begin_launch.json')
    urec = json.load(open(rp)) if os.path.exists(rp) else {'status': 'no record'}
    rc2 = cli.main(['archive', 'quarantine', '--begin-launch', '--cells', CELL, '--apply', '--out', co, '--cores', 'none'])
    rc3 = cli.main(['archive', 'quarantine', '--retire-launch', '--cells', CELL, '--out', co, '--cores', 'none'])
    rc4 = cli.main(['archive', 'quarantine', '--begin-launch', '--retire-launch', '--launch-epoch', repr(new4 + 86400 * 2),
                    '--apply', '--resume', '--out', co, '--cores', 'none'])
    check('the CLI: `exopipe3 archive quarantine --begin-launch --launch-epoch E --apply` writes the launch file (unit '
          'begin_launch, its content test passed); --begin-launch with --cells, --retire-launch without --begin-launch and '
          '--begin-launch with --resume (a done record would skip the new launch) refuse, the launch file as it was',
          rc == 0 and urec['status'] == 'done' and Q.launch_epoch() == new4 and rc2 != 0 and rc3 != 0 and rc4 != 0
          and Q.launch_epoch() == new4 and any(t['name'] == 'launch_epoch.launch_epoch_file' and t['passed']
                                              for t in urec.get('tests', [])),
          (rc, urec.get('status'), urec.get('reason'), urec.get('tests'), rc2, rc3, rc4))
    from exopipe.phase3.lib.archive import tests as AT
    bad = os.path.join(T, 'bad_launch')
    open(bad, 'w').write('nan\n')
    ct = (AT.launch_epoch_file(lf, epoch=new4), AT.launch_epoch_file(lf, epoch=new4 + 1), AT.launch_epoch_file(bad))
    check('the launch file\'s content test (never waivable): one positive finite epoch line, the epoch the unit wrote; a '
          'NaN and another epoch fail', ct[0][0] and not ct[1][0] and not ct[2][0]
          and 'launch_epoch.launch_epoch_file' in CFG.archive.NEVER_WAIVABLE, ct)
    return new4


def test_begin_launch_round2(cur):
    """The refactor chat's fix round 2 (2026-11-27), items (3)-(6): begin-launch validates the epoch before anything is written,
    a retired launch's round is taken, the retire refuses while a deep search holds a cell lock, and the new file is written
    before the old is retired, with the old restored when the last link fails."""
    lf = Q.K.expand(CFG.archive_quarantine.LAUNCH_EPOCH_FILE)
    rec0 = tree(REC)
    now = time.time()
    r = {'nan': refused(lambda: Q.begin_launch(Unit(), epoch='nan', retire=True, apply=True)),
         'inf': refused(lambda: Q.begin_launch(Unit(), epoch='inf', retire=True, apply=True)),
         'now plus 61 s': refused(lambda: Q.begin_launch(Unit(), epoch=repr(now + 61), retire=True, apply=True)),
         'earlier than the newest recorded launch': refused(lambda: Q.begin_launch(Unit(), epoch=repr(cur - 1.0), retire=True,
                                                                                    apply=True))}
    check('item (4): --launch-epoch refuses unless finite, not later than now plus archive_quarantine.LAUNCH_EPOCH_MAX_AHEAD_S '
          '(60 s), and not earlier than the newest launch v2 recorded (a round record, a retired or the live launch file) - '
          'before anything is written: the records root byte for byte as it was, the launch file as it was (a nan never '
          'linked into place)',
          all(v[0] for v in r.values()) and tree(REC) == rec0 and Q.launch_epoch() == cur
          and CFG.archive_quarantine.LAUNCH_EPOCH_MAX_AHEAD_S == 60.0 and 'finite' in r['nan'][1]
          and 'later than now' in r['now plus 61 s'][1] and 'earlier than the newest' in r['earlier than the newest recorded launch'][1],
          r)
    # item (5): a launch file in a round's records directory makes that round taken, with or without its ROUND.json
    retired = [d for d in sorted(os.listdir(os.path.join(REC, 'frame_quarantine')))
               if os.path.lexists(os.path.join(REC, 'frame_quarantine', d, os.path.basename(lf)))]
    rd = os.path.join(REC, 'frame_quarantine', retired[0]) if retired else None
    rnd0 = retired[0][len('Run_SEARCH_QUARANTINE_'):] if retired else None
    e0 = float(open(os.path.join(rd, os.path.basename(lf))).read()) if rd else None
    g = {'the retired launch\'s own epoch': refused(lambda: Q.round_gate(ARCH, rnd0, e0, rd, create=False)),
         'another epoch': refused(lambda: Q.round_gate(ARCH, rnd0, e0 + 1.0, rd, create=False))}
    bare_r = Q.round_for(cur - 86400, 'launch-date')
    bare = Q.round_records_dir(ARCH, bare_r)
    os.makedirs(bare)
    open(os.path.join(bare, os.path.basename(lf)), 'w').write(f'{cur - 86400!r}\n')      # a launch file, no ROUND.json
    g['a launch file without a ROUND.json'] = refused(lambda: Q.round_gate(ARCH, bare_r, cur - 86400, bare, create=False))
    check('item (5): round_gate treats a retired launch file (or any launch file) in the round\'s records directory as a taken '
          'round - also for the retired launch\'s own epoch and when no ROUND.json is there; the date is not reusable',
          rd is not None and all(v[0] and 'taken' in v[1] for v in g.values())
          and not os.path.exists(os.path.join(bare, CFG.archive_quarantine.ROUND_RECORD)), (retired, g))
    shutil.rmtree(bare)
    # item (3): --retire-launch refuses while a deep search holds a cell lock (a non-blocking flock probe of the work root)
    import fcntl
    wr = CFG.search_run.PRODUCTION_WORK_ROOT
    os.makedirs(wr, exist_ok=True)
    lk = os.path.join(wr, f'.{CELL}.search.lock')
    new5 = round(cur + 2 * 86400, 3)
    fh = None
    try:
        open(os.path.join(wr, '.12h_Red.search.lock'), 'w').close()               # a lock file no process holds
        fh = open(lk, 'w')
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)                           # a live search's cell lock
        held = Q.search_locks_held()
        rl = refused(lambda: Q.begin_launch(Unit(), epoch=repr(new5), retire=True, apply=True))
        plan_held = refused(lambda: Q.begin_launch(Unit(), epoch=repr(new5), retire=True, apply=False))
        untouched = Q.launch_epoch() == cur and tree(REC) == rec0
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()
        free = Q.search_locks_held()
        pl = Q.begin_launch(Unit(), epoch=repr(new5), retire=True, apply=False)
    finally:
        if fh is not None and not fh.closed:
            fh.close()
    check('item (3): --retire-launch refuses (plan and apply) while a deep search holds a cell lock - a non-blocking flock probe '
          'of each <search_run.PRODUCTION_WORK_ROOT>/.<cell>.search.lock (deep_step.cell_lock), released at once; a lock file no '
          'process holds does not count; nothing written; free once the lock is released',
          held == [lk] and rl[0] and plan_held[0] and 'cell lock' in rl[1] and untouched and free == []
          and pl['launch_epoch'] == new5, (held, rl, free))
    # item (6): the new file first, then the retire, then the link; a failure at the link restores the old file
    real_link = os.link
    def failing_link(src, dst, *a, **k):
        if dst == lf and src.endswith('.tmp'):
            raise OSError(5, 'injected failure at the last link')
        return real_link(src, dst, *a, **k)
    order = []
    real_open, real_unlink = os.open, os.unlink
    def spy_open(path, *a, **k):
        order.append(('open', path))
        return real_open(path, *a, **k)
    def spy_unlink(path, *a, **k):
        order.append(('unlink', path))
        return real_unlink(path, *a, **k)
    def spy_link(src, dst, *a, **k):
        order.append(('link', src, dst))
        return failing_link(src, dst, *a, **k)
    try:
        os.link, os.open, os.unlink = spy_link, spy_open, spy_unlink
        f6 = refused(lambda: Q.begin_launch(Unit(), epoch=repr(new5), retire=True, apply=True))
    finally:
        os.link, os.open, os.unlink = real_link, real_open, real_unlink
    rdir_c = Q.round_records_dir(ARCH, Q.round_for(cur, 'launch-date'))
    ret_c = os.path.join(rdir_c, os.path.basename(lf))
    left = [x for x in os.listdir(os.path.dirname(lf)) if x.endswith('.tmp')]
    steps = [o[0] for o in order if (o[0] == 'open' and o[1].endswith('.tmp')) or (o[0] == 'link')
             or (o[0] == 'unlink' and o[1] == lf)]
    check('item (6): a failure injected at the last step (linking the new launch file into place, after the old one was '
          'retired) restores the old launch file in place, the retired copy removed, no temporary file left, a Refusal naming '
          'it; the steps ran in the order new file written, old retired (link, unlink), new linked',
          f6[0] and 'restored in place' in f6[1] and Q.launch_epoch() == cur and not os.path.lexists(ret_c) and not left
          and steps[:4] == ['open', 'link', 'unlink', 'link'], (f6, steps, left))
    p6 = Q.begin_launch(Unit(), epoch=repr(new5), retire=True, apply=True)
    check('... and with no failure the same call retires the old launch and places the new one',
          Q.launch_epoch() == new5 and p6['retired_to'] == ret_c and float(open(ret_c).read()) == cur, p6)
    # item (6): a round record whose launch_epoch is null refuses (a Refusal, never a TypeError)
    rd7 = Q.round_records_dir(ARCH, Q.round_for(new5, 'launch-date'))
    os.makedirs(rd7, exist_ok=True)
    rp7 = os.path.join(rd7, CFG.archive_quarantine.ROUND_RECORD)
    with open(rp7, 'w') as fh:
        json.dump({'round': Q.round_for(new5, 'launch-date'), 'launch_epoch': None}, fh)
    n7 = {}
    for what, fn in (('begin-launch --retire-launch', lambda: Q.begin_launch(Unit(), epoch=repr(new5 + 86400), retire=True,
                                                                             apply=False)),
                     ('round_gate', lambda: Q.round_gate(ARCH, Q.round_for(new5, 'launch-date'), new5, rd7, create=False))):
        try:
            fn()
            n7[what] = 'not refused'
        except Refusal as e:
            n7[what] = 'Refusal: ' + str(e)[:400]
        except Exception as e:                     # noqa: BLE001 - the check is that it is a Refusal
            n7[what] = f'{type(e).__name__}: {e}'
    os.remove(rp7)
    check('item (6): a round record with launch_epoch null refuses as a Refusal (begin-launch, round_gate), not a TypeError',
          all(v.startswith('Refusal: ') and 'not a finite number' in v for v in n7.values()), n7)
    return new5


KEY = 'search:deep:epoch'
NIGHT, OTHER = '2026-12-12', '2024-12-18'


@contextlib.contextmanager
def keyed(name, roots=None, key=KEY, days=30):
    """A production run of the search under its allowance key, on scratch roots of its own: the archive and the records root
    are production roots here, paths.PRODUCTION_WRITES is False, and ``roots`` (default: what the committed key needs of
    them, the archive and the rounds' records directory) are what ``key`` opens. The membership precheck, which runs
    production's code in a child, is stubbed. Yields (the run's ctx, the archive, the rounds' records directory)."""
    p, keep = CFG.paths, (ARCH, REC)
    arch, rec = os.path.join(T, name, 'archive'), os.path.join(T, name, 'records')
    recq = os.path.join(rec, 'frame_quarantine')
    saved = (p.PHASE3_ARCHIVE_ROOT, p.PRODUCTION_ROOTS, p.PRODUCTION_WRITES_ALLOWED, CFG.archive.RECORDS_ROOT, CFG.allow_key,
             Q.membership_precheck)
    for d in (arch, recq):
        os.makedirs(d)
    launch = round(time.time() - days * 86400, 3)
    try:
        p.PHASE3_ARCHIVE_ROOT, CFG.archive.RECORDS_ROOT = arch, rec
        p.PRODUCTION_ROOTS = tuple(p.PRODUCTION_ROOTS) + (arch, rec)
        p.PRODUCTION_WRITES_ALLOWED = {KEY: (arch, recq) if roots is None else tuple(roots(arch, recq))}
        CFG.allow_key = key
        Q.membership_precheck = lambda cell, unit=None, log=None: (True, 'stubbed (data-free test)')
        open(os.path.join(recq, 'launch_epoch'), 'w').write(f'{launch!r}\n')
        yield dict(out=os.path.join(T, name, 'out'), t0=time.time(), archive_root=arch), arch, recq
    finally:
        (p.PHASE3_ARCHIVE_ROOT, p.PRODUCTION_ROOTS, p.PRODUCTION_WRITES_ALLOWED, CFG.archive.RECORDS_ROOT, CFG.allow_key,
         Q.membership_precheck) = saved
        assert (ARCH, REC) == keep


def put(arch, st, date, value, n=1, age_s=0.0):
    """``n`` archived search frames of (CELL, st) of one night, filled with ``value``; their paths."""
    out = []
    for k in range(n):
        rob = 'Robust-0.75' if st == 'I' else 'Robust+0.0'
        p = os.path.join(arch, LST, date, RUN, SC, st, 'deep',
                         f'{SC}_{st}_deep_Taper_{rob}_dewarped_aligned_msub_ssub{"_pbcorr" * k}_LST12h_{date.replace("-", "")}T050000.fits')
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fits.writeto(p, np.full((4, 4), float(value), np.float32), overwrite=False)
        os.utime(p, (time.time() - age_s,) * 2)
        out.append(p)
    return out


def rounds_state(arch, recq):
    """{round: (values of the files in its quarantine Run, its manifest's rows' destinations, unfinished-moves records)}."""
    out = {}
    for d in sorted(glob.glob(os.path.join(recq, 'Run_SEARCH_QUARANTINE_*'))):
        name = os.path.basename(d)
        files = sorted(glob.glob(os.path.join(arch, name, LST, '*', RUN, SC, '*', 'deep', '*.fits')))
        rows = [r for m in sorted(glob.glob(os.path.join(d, f'{CELL}_*.csv'))) for r in csv.DictReader(open(m))]
        ok = sorted(str(r['dest']) for r in rows) == files and all(             # a cut row has no dest
            hashlib.md5(open(r['dest'], 'rb').read()).hexdigest() == r['md5'] for r in rows)
        out[name.replace('Run_SEARCH_QUARANTINE_', '')] = ([float(fits.getdata(f, memmap=False)[0, 0]) for f in files], ok,
                                                          len(glob.glob(os.path.join(d, '*.moving.json'))))
    return out


def content_test(man):
    """rows_quarantined of a manifest: (passed, the words); an error of the test itself is a failure, with its name."""
    try:
        got = Q_tests.rows_quarantined(man)
        return got[0], got[2]
    except Exception as e:                        # noqa: BLE001 - reported by the check
        return False, f'{type(e).__name__}: {e}'


def adm(item, excluded=()):
    """What preflight hands on of the exclusions: the listed nights without the ``excluded`` ones."""
    return dict(admitted=[d for d in item.dates if d not in excluded])


def attempt(item, ctx, value=None, n=1, excluded=()):
    """One try of a unit: the quarantine stage, the detect stage's guard, then (``value``) the engine's write of the frames of
    its admitted nights. Returns the unit's record."""
    u, f = Unit(), adm(item, excluded)
    DS.stage_quarantine(u, item, ctx, f)
    DS.refuse_frames_in_place(item, ctx, f)
    if value is not None:
        for d in f['admitted']:
            put(ctx['archive_root'], item.stokes, d, value, n)
    return u


def test_append_under_key():
    """A per-hour append under its own key: the first try moves nothing; a retry moves the frames the failed try left, and
    only those, into the launch's round before its own are written; the next retry goes beside them, never over them."""
    item = unit_of('I', [NIGHT])
    with keyed('append') as (ctx, arch, recq):
        rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
        old = put(arch, 'I', OTHER, 1.0, age_s=60 * 86400)          # another night, older than the launch: not this unit's
        v = put(arch, 'V', NIGHT, 2.0)                               # the other Stokes of the night
        u1 = attempt(item, ctx, 11.0, n=2)
        first = (rounds_state(arch, recq), any('nothing to quarantine' in x for x in u1.notes), u1.outputs)
        u2 = attempt(item, ctx, 12.0, n=2)                           # the first try did not publish
        second = rounds_state(arch, recq)
        attempt(item, ctx, 13.0, n=2)
        third = rounds_state(arch, recq)
        live = [float(fits.getdata(p, memmap=False)[0, 0]) for p in in_archive('I', arch)]
        roots = DS.archive_predecessor_roots(dict(ctx, launch=None))
        kept = all(os.path.exists(p) for p in old + v)
        u4 = attempt(unit_of('I', ['2026-12-13']), ctx)              # a night with no frame in place
    check('an append under its key, first try: no frame of its nights in place - nothing checked, moved or recorded, said in a '
          'note', first == ({}, True, []), first)
    check('... its retry: the two frames of the failed try, newer than the launch, in the launch\'s round before the new ones are '
          'written, each with one manifest row and its md5; the frames of another night (older than the launch) and of the other '
          'Stokes stay', second == {rnd: ([11.0, 11.0], True, 0)} and kept and len(u2.outputs) == 1, (second, kept, u2.outputs))
    check('... a second retry in the same launch: into <round>_r2; the first round as it was; the archive holds the last try\'s',
          third == {rnd: ([11.0, 11.0], True, 0), f'{rnd}_r2': ([12.0, 12.0], True, 0)} and live == [1.0, 13.0, 13.0],
          (third, live))
    check('... the engine\'s predecessor roots: the archive, then this launch\'s rounds, the newest first',
          roots == [arch, Q.quarantine_root(arch, f'{rnd}_r2'), Q.quarantine_root(arch, rnd)], roots)
    check('... an append of another night afterwards moves nothing', any('nothing to quarantine' in x for x in u4.notes), u4.notes)


def test_key_without_the_roots():
    """The other direction: a keyed run that may replace archived frames but may not quarantine them refuses before the
    first frame - at the start of the run (gate G3), at the quarantine, and at the detect stage; it writes no plan and goes
    on."""
    r, same = {}, {}
    for what, kw in (('the records directory not open', dict(roots=lambda a, q: (a,))),
                     ('the archive not open', dict(roots=lambda a, q: (q,))),
                     ('no key', dict(key=None)), ('another key', dict(key='search:sublst:epoch'))):
        with keyed('shut_' + what.replace(' ', '_'), **kw) as (ctx, arch, recq):
            for item, st in ((unit_of('I', [NIGHT]), 'I'), (unit_of('V'), 'V')):
                put(arch, st, NIGHT, 5.0)
                before = tree(os.path.dirname(arch))
                r[f'{what}, {item.mode}: quarantine'] = refused(lambda: DS.stage_quarantine(Unit(), item, dict(ctx), adm(item)))
                r[f'{what}, {item.mode}: detect'] = refused(lambda: DS.stage_detect(Unit(), item, dict(
                    ctx, label='P3S5', attempts=os.path.join(ctx['out'], 'staged')), adm(item)))
                same[f'{what}, {item.mode}'] = tree(os.path.dirname(arch)) == before
    check('a keyed run whose key does not open the archive or the rounds\' records directory, no key, another key: the '
          'quarantine stage refuses (G2), a fresh search and an append alike', len(r) == 16 and all(
              v[0] and 'G2' in v[1] for k, v in r.items() if k.endswith('quarantine')), r)
    check('... and the detect stage refuses while a frame it would replace is in place, naming it, before it copies or searches',
          all(v[0] and 'in place' in v[1] and NIGHT in v[1] for k, v in r.items() if k.endswith('detect')), r)
    check('... nothing moved, planned or recorded', all(same.values()), same)
    coll = CFG.search_run.COLLECT_ROOT.format(host='node00')
    base = (os.path.dirname(CFG.search_run.COLLECT_ROOT), CFG.search_run.PRODUCTION_WORK_ROOT,
            CFG.search_run.PRODUCTION_ATTEMPT_ROOT)
    prod = CFG.search_run.PRODUCTION_TREES
    try:
        CFG.search_run.PRODUCTION_TREES = tuple(prod) + tuple(base)
        g = {}
        for what, more in (('all', lambda a, q: base + (a, q)), ('no records directory', lambda a, q: base + (a,))):
            with keyed('g3_' + what.replace(' ', '_'), roots=more) as (ctx, arch, recq):
                g[what] = refused(lambda: DS.gate_g3(coll)) + (recq,)
                g[what + ', archive not written'] = refused(lambda: DS.gate_g3(coll, archive=False))
    finally:
        CFG.search_run.PRODUCTION_TREES = prod
    check('gate G3 at the start of the run: a key that opens the archive without the rounds\' records directory refuses and names '
          'it; with both, or for a run that never writes the archive (--rebase-adopted), it passes',
          not g['all'][0] and g['no records directory'][0] and g['no records directory'][2] in g['no records directory'][1]
          and not g['all, archive not written'][0] and not g['no records directory, archive not written'][0], g)


def test_fresh_under_key():
    """A fresh search writes the whole (cell, Stokes) again: every frame of it goes first, also those written since the
    launch, which the launch rule of the `archive quarantine` command leaves."""
    with keyed('fresh') as (ctx, arch, recq):
        rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
        put(arch, 'I', OTHER, 1.0, age_s=60 * 86400)
        put(arch, 'I', NIGHT, 2.0)
        v = put(arch, 'V', NIGHT, 3.0)
        by_rule = Q.select_frames(arch, RUN, CELL, 'I', Q.launch_epoch())
        attempt(unit_of('I'), ctx)
        got, left = rounds_state(arch, recq), in_archive('I', arch)
    check('a fresh search under its key: every archived frame of the (cell, Stokes) in quarantine, the one written after the '
          'launch too (the launch rule alone: 1 of 2); the other Stokes stays', got == {rnd: ([1.0, 2.0], True, 0)}
          and left == [] and len(by_rule) == 1 and all(os.path.dirname(p) in v[0] for p in v), (got, left, by_rule))


def test_the_precheck_makes_its_log_directory():
    """The quarantine is the first stage that logs: the run's log directory does not exist yet."""
    from exopipe.phase3.core import legacy
    log, saved = os.path.join(T, 'first_log', 'logs', 'unit.quarantine.log'), legacy.run

    def child(*_a, log=None, **_k):
        with open(log, 'a') as fh:
            fh.write('PRECHECK-OK\n')
        return types.SimpleNamespace(ok=True, tail='PRECHECK-OK stub')
    try:
        legacy.run = child
        got = Q.membership_precheck(CELL, log=log)
    finally:
        legacy.run = saved
    check('the membership precheck makes the directory of its log (no stage before it has logged)',
          got == (True, 'PRECHECK-OK stub') and os.path.getsize(log) > 0, got)


def test_the_unit_runs_the_quarantine_first():
    """run_unit: the quarantine stage before the detect stage, for a fresh search and for an append."""
    names = ('preflight', 'add_inputs', 'stage_quarantine', 'stage_detect', 'after_detect')
    saved, got = {n: getattr(DS, n) for n in names}, {}
    try:
        for item in (unit_of('I'), unit_of('I', [NIGHT])):
            ran = []
            for n in names:
                setattr(DS, n, lambda *a, _n=n, **k: ran.append(_n) or dict(notes=[], gates=[]))
            DS.run_unit(Unit(), item, ['preflight', 'quarantine', 'detect', 'fit', 'verify', 'publish'], dict(dry_run=False))
            got[item.mode] = ran
    finally:
        for n, fn in saved.items():
            setattr(DS, n, fn)
    check('the unit runs the quarantine stage before the detect stage, a fresh search and an append alike',
          got == {m: list(names) for m in ('fresh', 'incremental')}, got)


def test_runs_that_replace_no_production_frame():
    """A run that never writes the archive (a rebase; search_inputs.ARCHIVE_WRITE False) and a scratch run with a mirror of its
    own go on beside the frames in place: nothing is moved and nothing refuses."""
    item, aw, r = unit_of('I', [NIGHT]), CFG.search_inputs.ARCHIVE_WRITE, {}
    with keyed('no_replace') as (ctx, arch, recq):
        mirror = os.path.join(T, 'no_replace', 'mirror')
        put(arch, 'I', NIGHT, 51.0)
        put(mirror, 'I', NIGHT, 52.0)
        before = tree(os.path.dirname(arch))
        try:
            for what, more, flag in (('rebase', dict(rebase=True), aw), ('archive writes off', {}, False)):
                CFG.search_inputs.ARCHIVE_WRITE = flag
                u, c = Unit(), dict(ctx, **more)
                r[what] = (refused(lambda: DS.stage_quarantine(u, item, c, adm(item)))[0],
                           refused(lambda: DS.refuse_frames_in_place(item, c, adm(item)))[0], any('quarantine skipped' in n for n in u.notes))
        finally:
            CFG.search_inputs.ARCHIVE_WRITE = aw
        scratch = refused(lambda: DS.refuse_frames_in_place(item, dict(ctx, archive_root=mirror), adm(item)))
        same = tree(os.path.dirname(arch)) == before
    check('a rebase and a run with the archive writes off: the quarantine stage says it is skipped, the detect stage does not '
          'refuse, nothing moved', all(v == (False, False, True) for v in r.values()) and same, (r, same))
    check('a scratch run goes on over a frame in its own mirror', not scratch[0], scratch)


def killed_at(item, ctx, where):
    """One try in a child process that dies (os._exit, no cleanup) at ``where``: 'row' - the second file is moved, its
    manifest row not written; 'before' - the record of the moves is on disk, no file moved; 'after' - every file moved and
    listed, the record not yet removed; 'write' - the quarantine done, the engine's first frame not written; 'header', 'line',
    'end' - in the middle of the manifest's header, in the middle of its second row, before the last byte of that row; 'round' -
    in the write of the round's record."""
    pid = os.fork()
    if pid == 0:
        try:
            if where == 'row':
                real, n = Q.K.CsvAppender.write, [0]

                def write(self, row):
                    n[0] += 1
                    if n[0] == 2:
                        os._exit(9)
                    real(self, row)
                Q.K.CsvAppender.write = write
            elif where in ('line', 'end'):
                real, n = Q.K.CsvAppender.write, [0]

                def torn(self, row):
                    n[0] += 1
                    if n[0] < 2:
                        return real(self, row)
                    s = io.StringIO(newline='')
                    csv.DictWriter(s, fieldnames=self.columns).writerow(row)
                    self.f.write(s.getvalue()[:150 if where == 'line' else -1])
                    self.f.flush()
                    os._exit(9)
                Q.K.CsvAppender.write = torn
            elif where == 'header':
                def head(self):
                    self.f.flush()
                    os.truncate(self.path, 7)
                    os._exit(9)
                Q.K.CsvAppender._sync = head
            elif where == 'round':
                os.fsync = lambda fd: os._exit(9)          # the bytes are written, the record is not in place yet
            elif where == 'before':
                Q.K.quarantine_move = lambda *a, **k: os._exit(9)
            elif where == 'after':
                real_unlink = os.unlink
                os.unlink = lambda p, *a, **k: os._exit(9) if str(p).endswith('.moving.json') else real_unlink(p, *a, **k)
            DS.stage_quarantine(Unit(), item, ctx, adm(item))
            os._exit(9 if where == 'write' else 3)
        finally:
            os._exit(4)
    return os.WEXITSTATUS(os.waitpid(pid, 0)[1])


def test_killed_units():
    """A unit killed anywhere between the plan of its moves and the engine's first write, then tried again: no frame in
    quarantine is replaced, each is listed exactly once, no frame is lost."""
    item, got = unit_of('I', [NIGHT]), {}
    for where in ('before', 'row', 'after', 'write'):
        with keyed('kill_' + where) as (ctx, arch, recq):
            rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
            put(arch, 'I', NIGHT, 21.0, n=3)
            rc = killed_at(item, dict(ctx), where)
            mid = rounds_state(arch, recq)
            time.sleep(1.1 if where == 'row' else 0)
            t1 = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            shut = refused(lambda: Q.begin_launch(Unit(), epoch=repr(time.time() - 86400), retire=True, apply=False))
            u = attempt(item, ctx, 22.0, n=3)
            again = rounds_state(arch, recq)
            late = sum(r['moved_at'] >= t1 for r in csv.DictReader(open(glob.glob(os.path.join(recq, 'Run_*', '*_I.csv'))[0])))
            attempt(item, ctx, 23.0, n=3)
            last = rounds_state(arch, recq)
            live = [float(fits.getdata(p, memmap=False)[0, 0]) for p in in_archive('I', arch)]
        ok = rc == 9 and again == {rnd: ([21.0] * 3, True, 0)} and live == [23.0] * 3 \
            and last == {rnd: ([21.0] * 3, True, 0), f'{rnd}_r2': ([22.0] * 3, True, 0)}
        got[where] = (ok, rc, mid, shut, again, last, live, u.notes, late)
    check('a unit killed (1) with the moves recorded and none made, (2) between a move and its manifest row, (3) with every '
          'move listed and the record of the moves still there, (4) between the quarantine and the engine\'s first write; then '
          'tried twice more: every frame of the first try in the launch\'s round and listed once with its md5, the second try\'s '
          'in <round>_r2, the third\'s in the archive', all(v[0] for v in got.values()), got)
    check('... at the kill between a move and its row, the record of the moves is there and the manifest lacks the moved file (the '
          'state the next try ends: its row carries the time of the move; only the file moved now, the time of now)',
          got['row'][8] == 1 and got['row'][2] == {k: ([21.0, 21.0], False, 1) for k in got['row'][2]} and got['row'][2]
          and any('without a manifest row listed now' in n for n in got['row'][7]), got['row'][2])
    check('... begin-launch --retire-launch refuses while such a record is there (kills 1 to 3), naming it',
          all(got[w][3][0] and 'moves not finished' in got[w][3][1] for w in ('before', 'row', 'after'))
          and 'moves not finished' not in got['write'][3][1], {w: g[3] for w, g in got.items()})


def test_killed_in_a_later_round():
    """The second retry of a night, killed before its first move: its round <round>_r2 is a records directory with the record of
    the moves and no quarantine Run yet. It is found by the next try and by begin-launch, as in the first round."""
    item = unit_of('I', [NIGHT])
    with keyed('kill_r2') as (ctx, arch, recq):
        rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
        put(arch, 'I', NIGHT, 41.0, n=2)
        attempt(item, ctx, 42.0, n=2)
        rc = killed_at(item, dict(ctx), 'before')
        mid, no_run = rounds_state(arch, recq), not os.path.lexists(Q.quarantine_root(arch, f'{rnd}_r2'))
        rounds = Q.launch_rounds(arch, rnd)
        shut = refused(lambda: Q.begin_launch(Unit(), epoch=repr(time.time() - 86400), retire=True, apply=False))
        again = refused(lambda: attempt(item, ctx, 43.0, n=2))
        last = rounds_state(arch, recq)
        live = [float(fits.getdata(p, memmap=False)[0, 0]) for p in in_archive('I', arch)]
    check('a second retry killed before its first move: <round>_r2 is known by its records directory alone, and begin-launch '
          '--retire-launch refuses, naming its record', rc == 9 and no_run and rounds == [rnd, f'{rnd}_r2']
          and mid == {rnd: ([41.0] * 2, True, 0), f'{rnd}_r2': ([], True, 1)} and shut[0] and 'moves not finished' in shut[1]
          and f'{rnd}_r2' in shut[1], (rc, no_run, rounds, mid, shut))
    check('... the next try ends it: the frames of the second try in <round>_r2, listed once, the third\'s in the archive',
          not again[0] and last == {rnd: ([41.0] * 2, True, 0), f'{rnd}_r2': ([42.0] * 2, True, 0)} and live == [43.0] * 2,
          (again, last, live))


def test_unfinished_moves_that_do_not_agree():
    """finish_moves lists nothing it cannot prove: a file in quarantine that differs from the record, and a file that is in
    neither place, refuse, and the record stays."""
    item, r = unit_of('I', [NIGHT]), {}
    for what in ('changed', 'gone', 'unreadable'):
        with keyed('odd_' + what) as (ctx, arch, recq):
            put(arch, 'I', NIGHT, 31.0, n=3)
            killed_at(item, dict(ctx), 'row')
            moved = sorted(glob.glob(os.path.join(arch, 'Run_SEARCH_QUARANTINE_*', LST, NIGHT, RUN, SC, 'I', 'deep', '*.fits')))
            rec = glob.glob(os.path.join(recq, '*', '*.moving.json'))
            if what == 'changed':
                for p in moved:
                    fits.writeto(p, np.full((4, 4), 9.0, np.float32), overwrite=True)
            elif what == 'gone':
                os.rename(moved[-1], os.path.join(T, 'odd_gone', 'aside.fits'))
                os.rename(moved[0], os.path.join(T, 'odd_gone', 'aside0.fits'))
            else:
                open(rec[0], 'w').write('{"rows": 3}')
            before = tree(os.path.dirname(arch))
            r[what] = refused(lambda: DS.stage_quarantine(Unit(), item, ctx, adm(item))) + (tree(os.path.dirname(arch)) == before,)
    check('an interrupted unit\'s record that does not agree with the files (a moved file changed since, a file in neither '
          'place, a record that cannot be read) refuses; nothing moved, listed or removed',
          r['changed'][0] and 'its record' in r['changed'][1] and r['gone'][0] and 'neither' in r['gone'][1]
          and r['unreadable'][0] and 'not a readable record' in r['unreadable'][1] and all(v[2] for v in r.values()), r)


def test_killed_in_a_row_or_the_round_record():
    """A unit killed in the middle of a write: of the manifest's header or of a row (the next row must not join it), and of the
    round's record (an empty record stopped every later unit of the launch). Each is ended by the next try."""
    item, got = unit_of('I', [NIGHT]), {}
    for where in ('header', 'line', 'end', 'round'):
        with keyed('torn_' + where) as (ctx, arch, recq):
            rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
            put(arch, 'I', NIGHT, 61.0, n=3)
            rc = killed_at(item, dict(ctx), where)
            man = os.path.join(recq, f'Run_SEARCH_QUARANTINE_{rnd}', f'{CELL}_I.csv')
            cut = open(man, 'rb').read() if os.path.exists(man) else None
            rec = os.path.exists(os.path.join(os.path.dirname(man), 'ROUND.json'))
            append = refused(lambda: Q.K.CsvAppender(man, CFG.archive.QUARANTINE_COLUMNS)) if where in ('line', 'end') else None
            test = content_test(man) if where in ('line', 'end') else None
            again = refused(lambda: attempt(item, ctx, 62.0, n=3))
            state = rounds_state(arch, recq)
            final = content_test(man)
        got[where] = dict(rc=rc, cut=cut, rec=rec, append=append, test=test, again=again,
                          ok=state == {rnd: ([61.0] * 3, True, 0)}, final=final)
    check('a unit killed in the middle of the manifest\'s header, of a row, before a row\'s last byte: the next try lists every '
          'moved file once, with its md5, and the manifest passes its content test',
          all(got[w]['rc'] == 9 and got[w]['cut'] and not got[w]['cut'].endswith(b'\n') and not got[w]['again'][0] and got[w]['ok']
              and got[w]['again'][1] == 'not refused' and got[w]['final'][0] for w in ('header', 'line', 'end')), got)
    check('... until then nothing appends to the manifest (the next row would join the cut one), and its content test fails',
          all(got[w]['append'][0] and 'in the middle of a row' in got[w]['append'][1] for w in ('line', 'end'))
          and not got['line']['test'][0] and 'fields of the header' in got['line']['test'][1], got)
    check('a unit killed in the write of the round\'s record leaves no record there; the next try writes it and goes on',
          got['round']['rc'] == 9 and not got['round']['rec'] and got['round']['ok'] and got['round']['final'][0], got['round'])


def test_round_record_is_whole():
    """The round's record under several workers at once, and one that cannot be read."""
    def calls(k):
        """In a child: round_gate on 60 new rounds, beside the other children; how many calls did not return the record."""
        bad = 0
        for j in range(60):
            while time.time() < t0 + 0.02 * j:
                pass
            try:
                bad += Q.round_gate(ARCH, f'w{j}', 5.0, os.path.join(T, 'rounds', f'w{j}'), create=True)['launch_epoch'] != 5.0
            except BaseException:                 # noqa: BLE001 - counted
                bad += 1
        os._exit(min(bad, 200))
    t0, pids = time.time() + 0.3, []
    for k in range(3):
        pids.append(os.fork())
        if pids[-1] == 0:
            calls(k)
    bad = [os.WEXITSTATUS(os.waitpid(p, 0)[1]) for p in pids]
    left = glob.glob(os.path.join(T, 'rounds', '*', '*.tmp'))
    check('three workers that open the same new round at the same moment, 60 rounds: each gets the round\'s record, none reads a '
          'half-written one, no temporary file left', bad == [0, 0, 0] and not left, (bad, left[:3]))
    with keyed('empty_round') as (ctx, arch, recq):
        rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
        p = os.path.join(recq, f'Run_SEARCH_QUARANTINE_{rnd}', 'ROUND.json')
        os.makedirs(os.path.dirname(p))
        open(p, 'w').close()
        old = put(arch, 'I', NIGHT, 1.0)
        r = {'the search': refused(lambda: attempt(unit_of('I', [NIGHT]), ctx)),
             'begin-launch': refused(lambda: Q.begin_launch(Unit(), epoch=repr(time.time() - 86400), retire=True, apply=False))}
        kept = os.path.exists(old[0])
    check('an empty round record refuses and is named, at the search\'s quarantine and at begin-launch; nothing moved',
          all(v[0] and 'not a readable round record' in v[1] and p in v[1] for v in r.values()) and kept, r)


def test_append_of_two_nights():
    """Every listed night the unit writes is protected, not only the first; a listed night that is excluded is left alone."""
    item = unit_of('I', [NIGHT, OTHER])
    with keyed('two_nights') as (ctx, arch, recq):
        rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
        for d, v in ((NIGHT, 71.0), (OTHER, 72.0)):
            put(arch, 'I', d, v, n=2)
        guard = refused(lambda: DS.refuse_frames_in_place(item, ctx, adm(item)))
        os.rename(os.path.join(arch, LST, NIGHT), os.path.join(T, 'two_nights', 'aside'))
        second = refused(lambda: DS.refuse_frames_in_place(item, ctx, adm(item)))       # only the second night's are in place
        os.rename(os.path.join(T, 'two_nights', 'aside'), os.path.join(arch, LST, NIGHT))
        attempt(item, ctx, 73.0, n=2)
        state = rounds_state(arch, recq)
    check('an append of two nights: the frames of both in quarantine before either is written',
          sorted(state[rnd][0]) == [71.0, 71.0, 72.0, 72.0] and state[rnd][1:] == (True, 0) if rnd in state else False, state)
    check('... and the detect stage refuses while a frame of either is in place', guard[0] and second[0]
          and OTHER in second[1], (guard, second))
    with keyed('one_excluded') as (ctx, arch, recq):
        gone, kept = put(arch, 'I', NIGHT, 74.0), put(arch, 'I', OTHER, 75.0)
        got = refused(lambda: attempt(item, ctx, 76.0, excluded=(OTHER,)))
        state = rounds_state(arch, recq)
        live = {d: [float(fits.getdata(p, memmap=False)[0, 0]) for p in in_archive('I', arch) if f'/{d}/' in p] for d in item.dates}
    check('an append whose list holds an excluded night: the frames of the night it writes go to quarantine, those of the '
          'excluded one, which it does not write, stay where they are', got[1] == 'not refused'
          and state == {rnd: ([74.0], True, 0)} and live == {NIGHT: [76.0], OTHER: [75.0]}, (got, state, live, gone, kept))


def test_membership_refusal_holds():
    """G7: when the cell's master fails the membership rulings, nothing is moved and the unit does not go on."""
    r, same = {}, {}
    for item in (unit_of('I'), unit_of('I', [NIGHT])):
        with keyed('g7_' + item.mode) as (ctx, arch, recq):
            put(arch, 'I', NIGHT, 1.0)
            Q.membership_precheck = lambda cell, unit=None, log=None: (False, 'PRECHECK-FAIL stubbed')
            before = tree(os.path.dirname(arch))
            r[item.mode] = refused(lambda: DS.stage_quarantine(Unit(), item, ctx, adm(item)))
            same[item.mode] = tree(os.path.dirname(arch)) == before
    check('a cell whose master fails the membership rulings (G7): the quarantine refuses, a fresh search and an append alike, '
          'with nothing moved or written', all(v[0] and v[1].startswith('G7: PRECHECK-FAIL') for v in r.values()) and len(r) == 2
          and all(same.values()), (r, same))


def test_a_frame_that_changes_under_the_plan():
    """A frame rewritten between the plan and its move is another file than the plan (or the approved manifest) names."""
    item, real = unit_of('I', [NIGHT]), Q.begin_moves
    with keyed('changed') as (ctx, arch, recq):
        rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
        ps = put(arch, 'I', NIGHT, 81.0, n=3)

        def begin(rdir, cell, stokes, rows):
            p = real(rdir, cell, stokes, rows)
            fits.writeto(ps[1], np.full((4, 4), 82.0, np.float32), overwrite=True)
            return p
        try:
            Q.begin_moves = begin
            r = refused(lambda: DS.stage_quarantine(Unit(), item, ctx, adm(item)))
        finally:
            Q.begin_moves = real
        there = os.path.exists(ps[1]) and float(fits.getdata(ps[1], memmap=False)[0, 0])
        mid = rounds_state(arch, recq)
        again = refused(lambda: attempt(item, ctx, 83.0, n=3))
        last = rounds_state(arch, recq)
    check('a frame that changed between the plan and its move refuses, named, and is not moved',
          r[0] and 'changed between the plan and the move' in r[1] and ps[1] in r[1] and there == 82.0
          and mid[rnd][0].count(82.0) == 0 and mid[rnd][2] == 1, (r, there, mid))
    check('... the next try ends it: the changed frame in quarantine with its own md5, every file listed once',
          again[1] == 'not refused' and last == {rnd: (last[rnd][0], True, 0)} and sorted(last[rnd][0]) == [81.0, 81.0, 82.0],
          (again, last))
    src, dst = os.path.join(T, 'planned.fits'), os.path.join(T, 'planned_moved.fits')
    open(src, 'w').write('1234')
    md5 = hashlib.md5(b'1234').hexdigest()
    r = {'size, no md5 taken': refused(lambda: Q.K.quarantine_move(src, dst, planned=(5, ''))),
         'md5': refused(lambda: Q.K.quarantine_move(src, dst, planned=(4, 'x' * 32)))}
    ok = refused(lambda: Q.K.quarantine_move(src, dst, planned=('4', md5)))
    check('... by its size alone when the plan took no md5, and by its md5; an unchanged one is moved',
          all(v[0] for v in r.values()) and ok[1] == 'not refused' and os.path.exists(dst), (r, ok))


def test_the_plan_and_the_record_of_moves():
    """What the later gates would catch too: the plan itself refuses a taken place, the record of the moves is never replaced, and
    the manifest holds the md5 of the move when the plan took none."""
    with keyed('gates') as (ctx, arch, recq):
        rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
        p = put(arch, 'I', NIGHT, 91.0)[0]
        q = os.path.join(Q.quarantine_root(arch, rnd), os.path.relpath(p, arch))
        os.makedirs(os.path.dirname(q))
        open(q, 'w').write('an earlier copy')
        plan = refused(lambda: Q.plan_frame_quarantine(CELL, 'I', Q.launch_epoch(), rnd, supersedes=[NIGHT]))
        rdir = os.path.join(recq, 'race')
        os.makedirs(rdir)
        rec, lexists = Q.begin_moves(rdir, CELL, 'I', [{'n': 1}]), os.path.lexists
        try:
            os.path.lexists = lambda x: False if x == rec else lexists(x)              # the other unit's record, a moment later
            race = refused(lambda: Q.begin_moves(rdir, CELL, 'I', [{'n': 2}]))
        finally:
            os.path.lexists = lexists
        kept = json.load(open(rec))['rows'] == [{'n': 1}] and os.listdir(rdir) == [os.path.basename(rec)]
    check('the plan refuses a frame whose place in the given round is taken (G4), before anything is recorded', plan[0]
          and plan[1].startswith('G4') and q in plan[1], plan)
    check('a second record of the same (cell, Stokes)\'s moves, made at the same moment, refuses and does not replace the first',
          race[0] and 'just now' in race[1] and kept, (race, kept))
    with keyed('no_md5') as (ctx, arch, recq):
        rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
        put(arch, 'I', NIGHT, 92.0)
        rows = Q.quarantine_for_search(Unit(), CELL, 'I', Q.launch_epoch(), rnd, apply=True, check_writer=False, checksum=False,
                                       supersedes=[NIGHT])
        state = rounds_state(arch, recq)
    check('a plan made without checksums: the manifest row holds the md5 taken at the move', rows[0]['md5'] == ''
          and state == {rnd: ([92.0], True, 0)}, (rows, state))


def test_the_content_test_reads_every_field():
    """quarantine_manifest.rows_quarantined: a joined row and a row of another file's path do not pass on their file names."""
    with keyed('content') as (ctx, arch, recq):
        rnd = Q.round_for(Q.launch_epoch(), 'launch-date')
        put(arch, 'I', NIGHT, 95.0, n=2)
        attempt(unit_of('I', [NIGHT]), ctx)
        man = os.path.join(recq, f'Run_SEARCH_QUARANTINE_{rnd}', f'{CELL}_I.csv')
        good = open(man, newline='').read()
        lines = good.split('\r\n')
        r = {'as written': content_test(man)}
        for what, text in (('joined', '\r\n'.join([lines[0], lines[1][:lines[1].rindex(',')] + lines[2], ''])),
                           ('joined within the first field', '\r\n'.join([lines[0], lines[1][:150] + lines[2], ''])),
                           ('of another path', '\r\n'.join([lines[0], '/x' + lines[1], lines[2], ''])),
                           ('cut short', good[:-30])):
            p = os.path.join(T, 'content', what.replace(' ', '_') + '.csv')
            open(p, 'w', newline='').write(text)
            r[what] = content_test(p)
    check('the manifest\'s content test passes the manifest as written and fails on a row joined to the next, on one whose path '
          'is not its place in the quarantine Run, and on one cut short', r['as written'][0]
          and 'fields of the header' in r['joined'][1] and 'fields of the header' in r['cut short'][1]
          and all('not the place of' in r[k][1] for k in ('joined within the first field', 'of another path'))
          and [v[0] for v in r.values()] == [True] + [False] * 4, r)


def test_out_is_never_the_archive_or_its_records():
    """The key opens the archive and the quarantine's records for the frames, not as a run's output root."""
    base = (os.path.dirname(CFG.search_run.COLLECT_ROOT), CFG.search_run.PRODUCTION_WORK_ROOT,
            CFG.search_run.PRODUCTION_ATTEMPT_ROOT)
    prod, r = CFG.search_run.PRODUCTION_TREES, {}
    try:
        CFG.search_run.PRODUCTION_TREES = tuple(prod) + tuple(base)
        with keyed('g3_out', roots=lambda a, q: base + (a, q)) as (ctx, arch, recq):
            for o in (recq, os.path.join(recq, 'x'), arch, os.path.join(arch, LST, 'x')):
                r[o] = refused(lambda: DS.gate_g3(o)) + refused(lambda: DS.gate_g3(o, archive=False))
            beside = refused(lambda: DS.gate_g3(CFG.search_run.COLLECT_ROOT.format(host='node00')))
    finally:
        CFG.search_run.PRODUCTION_TREES = prod
    check('gate G3: an --out that is or lies under the archive or the quarantine\'s records directory refuses, although the key '
          'opens both; the run\'s own root passes', all(v[0] and v[2] and 'never the output root' in v[1] for v in r.values())
          and len(r) == 4 and beside[1] == 'not refused', (r, beside))


def test_job_created():
    """decision (4) of 2026-11-27 and fix round 2 (10): 'job-created' is for a window or scratch run only - refused whenever the
    run's archive root or output root is a production path (deep_step.production_tree, gate G3's test), whatever any allowance
    says."""
    sr = CFG.search_run
    keep = (sr.QUARANTINE_EPOCH, CFG.paths.PRODUCTION_WRITES, CFG.paths.PRODUCTION_WRITES_ALLOWED)
    t0 = 1795737600.0
    ctx = dict(out=OUT, t0=t0, archive_root=os.path.join(OUT, 'archive_mirror'))
    coll = sr.COLLECT_ROOT.format(host='node00')
    r = {}
    try:
        sr.QUARANTINE_EPOCH = 'job-created'
        window = DS.quarantine_launch_round(dict(ctx))
        CFG.paths.PRODUCTION_WRITES_ALLOWED = {Q.ALLOW_KEY: (PROD_ARCH, CFG.archive.RECORDS_ROOT), 'search:deep': (coll,)}
        beside = DS.quarantine_launch_round(dict(ctx))   # an allowance in config, this run scratch: it writes no production
        r['the production archive root, the narrow allowance opening it'] = refused(
            lambda: DS.quarantine_launch_round(dict(ctx, archive_root=PROD_ARCH)))
        r['--out the collect root, the narrow allowance opening it'] = refused(
            lambda: DS.quarantine_launch_round(dict(ctx, out=coll)))
        CFG.paths.PRODUCTION_WRITES_ALLOWED = {}
        r['the production archive root, no allowance'] = refused(
            lambda: DS.quarantine_launch_round(dict(ctx, archive_root=os.path.join(PROD_ARCH, 'x'))))
        CFG.paths.PRODUCTION_WRITES = True
        r['paths.PRODUCTION_WRITES (its archive root, the production archive)'] = refused(
            lambda: DS.quarantine_launch_round(dict(ctx, archive_root=PROD_ARCH, out=coll)))
    finally:
        sr.QUARANTINE_EPOCH, CFG.paths.PRODUCTION_WRITES, CFG.paths.PRODUCTION_WRITES_ALLOWED = keep
    code = [ln.split('#', 1)[0] for ln in inspect.getsource(DS.quarantine_launch_round).splitlines()]
    check('search_run.QUARANTINE_EPOCH \'job-created\': this run\'s start in the window and in a scratch run beside a configured '
          'allowance; refused, naming \'launch-file\', whenever the run\'s archive root or --out is a production path (the '
          'production archive ' + PROD_ARCH + ', the collect root), whatever the allowance (none, the narrow one, '
          'paths.PRODUCTION_WRITES); one test, deep_step.production_tree (G3\'s), no flag of ctx read',
          window == beside == (t0, '20261127') and all(v[0] and "'launch-file'" in v[1] for v in r.values())
          and DS.production_tree(PROD_ARCH) and any('production_tree(' in ln for ln in code)
          and not any("'production'" in ln or 'PRODUCTION_WRITES' in ln for ln in code), (window, beside, r))


def main():
    try:
        setup()
        test_round_and_launch()
        test_past_launch()
        launch, rnd = test_apply()
        test_refusals(launch, rnd)
        test_search_stage()
        cur = test_begin_launch(launch, rnd)
        test_begin_launch_round2(cur)
        test_job_created()
        for t in (test_append_under_key, test_key_without_the_roots, test_fresh_under_key,
                  test_the_precheck_makes_its_log_directory, test_the_unit_runs_the_quarantine_first,
                  test_runs_that_replace_no_production_frame, test_killed_units, test_killed_in_a_later_round,
                  test_unfinished_moves_that_do_not_agree, test_killed_in_a_row_or_the_round_record, test_round_record_is_whole,
                  test_append_of_two_nights, test_membership_refusal_holds, test_a_frame_that_changes_under_the_plan,
                  test_the_plan_and_the_record_of_moves, test_the_content_test_reads_every_field,
                  test_out_is_never_the_archive_or_its_records):
            try:
                t()
            except Exception as e:                # noqa: BLE001 - reported as a failed check, the others still run
                check(f'{t.__name__} ran to its end', False, f'{type(e).__name__}: {e}')
    finally:
        CFG.reset()
        if not os.environ.get('EXOPIPE3_TEST_KEEP'):
            shutil.rmtree(T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
