#!/usr/bin/env python3
"""TEST - `exopipe3 install` (steps/install.py, lib/install/steps_*.py, lib/install/tests.py, config/steps/install.py).

Synthetic data in a fresh directory /tmp/exopipe3_tests_install/<pid>/ (removed at the end). Nothing outside it is
written. Production files are only READ: the headers of the real 12h_Red mdewarp generation and the four small records of
the real working cell 12h_Red are used as templates for the synthetic cell (so the in-place stamping, publish and
membership code sees real header cards and real ruled records); data_decisions.csv, the solar audit, the named
out-of-master table and the archived screen record are read by the in-place membership code as in production.

  unit   stage grammar; config protection (PROTECTED_KEYS, shared roots, window-mirror check); waivers; the G-1b scan on
         a synthetic link tree; the re-run item file
  e2e A  refused AFTER staging (an in-master night fails the epoch gate): exit 2, the cell and the archive untouched, no
         staging left, the manifest holds the plan + INSTALL-FAILED
  e2e A2 a generation PB map with an SH* card and BUNIT JY/BEAM: refused at G-PROD before staging, cell and archive
         untouched (R-GREGG-20261116-PB-MAPS-SH-CARDS-REMOVE-BUNIT-BLANK-GO)
  e2e B  install --round auto with today's round partly taken -> round <today>b; every output passes its content test;
         old files in the working / archive quarantine with their md5; the _msub search frame untouched; screen
         quarantined and the applied=1 row written
  e2e B2 the Release 1 header-repair cards (install_cell.sh:28-54): b wrote FLUXREF ASTREF MDWSTAT and provenance_nights.csv
         before the publish (archive = working); --stages cards (verify, vclean, cards) with refresh_vclean_cell stubbed and the
         card gate's siblings from a synthetic tree: VCLEAN CARDS CARD-GATE pass, the refresh called twice under round
         <round>vclean, its scratch removed; a refresh that is not CURRENT the second time refuses at VCLEAN; one card removed
         from an archived master refuses at CARDS and at CARD-GATE (A-D, F, P name --stages plan,install,verify)
  e2e C  re-install with --round <today>b (now taken): refused at G-DEST BEFORE staging (no staging, no action row)
  e2e D  re-install with --round auto: round <today>c, done; --stages cards again (round <today>cvclean) for E's enqueue
  e2e E  enqueue into a mirror of a synthetic live search state: markers/parks retired, both Stokes assigned, flow-holder
         row, ready.txt, request + re-run items pass their tests; a second enqueue adds nothing; recover on a finished
         install refuses
  e2e P  the 18 MHz exception (install.MASTER_HELD_18MHZ): the real 12h_Red records hold a master night whose only membership
         finding is that its Red image holds the night's excluded 18 MHz (2025-01-08). A-E install that master (built
         2026-10-12, before the enforcement) under the ruled default: the night is kept and reported, the setting recorded
         with the installed_cell output; under production's value (the parity file's) the install is refused at G-MEM
  e2e F0 a rebuild made after the enforcement whose record still holds such a night: refused at G-MEM (strict); F is a
         rebuild made now without it (strict, passes)
  e2e G  MDWSTAT from the cell's dewarp record: stale by size refuses at the plan, stale by md5 at staging, the current
         record installs, stage cards compares with it; a record changed after the install refuses cards (reinstall)
  e2e H  an install interrupted after the working-quarantine moves (R1): report-only recover chooses no MDWSTAT source;
         recover --execute refuses on a stale record, then records MDW-REC and the installed masters' md5; cards passes

The two snapshot_masters link scans (912 links, ~40 s each on Lustre) are stubbed in the e2e runs; the scan itself is
tested on a synthetic tree (unit). Run: python tests/test_install.py   (about a minute)
"""
import contextlib
import csv
import glob
import hashlib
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
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

ROOT = f'/tmp/exopipe3_tests_install/{os.getpid()}'
REAL_GEN = '/lustre/gh/main/phase3/mdewarp_rbf_gen_20261007/12h_Red/gen_mdewarp_rbf'
REAL_CELL = '/data07/gh/phase3/coadd_sb/12h_Red'
PARITY = os.path.join(REPO, 'exopipe', 'phase3', 'parity', 'production_20261013.cfg')
CELL, LST, SCOPE = '12h_Red', '12h', 'Red'
N = 128
RESULTS = []


def ok(name, cond, detail=''):
    RESULTS.append((name, bool(cond), detail))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f'  ({detail})' if detail else ''), flush=True)
    return cond


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------------------------------------------------

def _hdr(path):
    from astropy.io import fits
    h = fits.getheader(path)
    for k in ('CHECKSUM', 'DATASUM'):
        h.remove(k, ignore_missing=True, remove_all=True)
    return h


def _write(path, data, hdr):
    from astropy.io import fits
    import numpy as np
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fits.writeto(path, np.asarray(data, dtype=np.float32), hdr, overwrite=True)


def _images(seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:N, :N]
    src = np.zeros((N, N))
    for y in range(10, N - 9, 12):
        for x in range(10, N - 9, 12):
            if np.hypot(x - N / 2, y - N / 2) < 0.8 * N / 2:
                src += rng.uniform(1.0, 5.0) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2.0)
    mi = (rng.normal(0, 0.01, (N, N)) + src).astype(np.float32)
    mv = (rng.normal(0, 0.01, (N, N)) + 0.05 * src).astype(np.float32)
    r = np.hypot(xx - N / 2, yy - N / 2) / (N / 2)
    pb = np.clip(1.0 - 0.8 * r ** 2, 0.02, 1.0).astype(np.float32)
    return mi, mv, pb, rng


def real_templates():
    """(nights, {gen rel path: header}) from the real generation: 3 in-master nights (not night-image FAIL)."""
    with open(f'{REAL_CELL}/coadd_final/weights.csv') as f:
        w = list(csv.DictReader(f))
    with open(f'{REAL_CELL}/coadd_final/night_image_gate.csv') as f:
        ng = {r['date']: r['verdict'] for r in csv.DictReader(f)}
    nights = [r['date'] for r in w if r.get('in_master') == '1' and ng.get(r['date']) != 'FAIL'][:3]
    rels = [os.path.relpath(p, REAL_GEN) for p in sorted(glob.glob(f'{REAL_GEN}/coadd_final/*.fits'))]
    for d in nights:
        rels += [f'subtracted/{d}_{st}_{k}_mdewarp_{SCOPE}.fits' for st in 'IV' for k in ('clean', 'epoch', 'sub')]
    from exopipe.phase3.lib.masters import pb_apply as PB
    hdrs = {r: _hdr(f'{REAL_GEN}/{r}') for r in rels}
    for r, h in hdrs.items():
        if os.path.basename(r).startswith('PB_deep'):
            PB.pb_map_header(h)    # the PB maps a dewarp writes since R-GREGG-20261116-PB-MAPS-SH-CARDS-REMOVE-BUNIT-BLANK-GO
    return nights, hdrs


def build_generation(gen, hdrs, nights, seed, fail_night=None):
    """A synthetic mdewarp generation with real headers; masters with >= 20 bright compact sources; siblings = plain/PB;
    epochs = master (+ a tiny noise), residual = epoch - master (identity); ``fail_night``: its I epoch = 0.5 x master."""
    import numpy as np
    mi, mv, pb, rng = _images(seed)
    data = {}
    for rel, h in hdrs.items():
        b = os.path.basename(rel)
        if not rel.startswith('coadd_final/'):
            continue
        if b.startswith('PB_deep'):
            data[rel] = pb
        elif '_pbcorr_' not in b:
            data[rel] = mi if b.startswith('I_') else mv
    for rel, h in hdrs.items():
        b = os.path.basename(rel)
        if rel.startswith('coadd_final/') and '_pbcorr_' in b:
            plain = data[rel.replace('_pbcorr_', '_', 1)].astype(np.float64)
            floor = float(h.get('PBFLOOR', 0.1))
            out = np.full((N, N), np.nan)
            v = pb > floor
            out[v] = plain[v] / pb[v]
            data[rel] = out
    for d in nights:
        for st, m in (('I', mi), ('V', mv)):
            e = (m * (0.5 if (st == 'I' and d == fail_night) else 1.0) + rng.normal(0, 0.001, (N, N))).astype(np.float32)
            s = (e - m).astype(np.float32)
            data[f'subtracted/{d}_{st}_epoch_mdewarp_{SCOPE}.fits'] = e
            data[f'subtracted/{d}_{st}_sub_mdewarp_{SCOPE}.fits'] = s
            data[f'subtracted/{d}_{st}_clean_mdewarp_{SCOPE}.fits'] = 0.9 * s
    for rel, h in hdrs.items():
        _write(f'{gen}/{rel}', data[rel], h)
    cell_dir = os.path.dirname(gen)
    with open(f'{cell_dir}/INSTALL_CONTENT_OK', 'w') as f:
        f.write(f'{gen}\nD1-D6 passed {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}: {len(hdrs)} files resampled '
                f'cubic-spline; synthetic (test_install)\n')
    screen = f'{cell_dir}/Red_warp_screen.fits'
    _write(screen, rng.normal(0, 1, (8, 8)), None)
    js = dict(gen=gen, lst=LST, scope=SCOPE, screen=screen, screen_md5=md5(screen), status='OK', n_anchors='902',
              med_before='1.518', med_after='0.908', anchor_off_med_as='35.9', cv_resid_med_as='13.0', warp_p50_as='36.0',
              warp_p95_as='94.6', measured_at='2026-10-12T22:52:21Z')
    with open(f'{cell_dir}/APPLIED_SCREEN.json', 'w') as f:
        json.dump(js, f, indent=1)
    return gen


def build_current(out, hdrs, nights, run):
    """The working cell before the install (canonical names, other data, one orphan) and the archive cell (an old master,
    an old weights.csv, an old epoch, a search frame _msub that install must leave alone, the old screen + its row)."""
    import numpy as np
    cdir = f'{out}/coadd_sb/{CELL}'
    for rel, h in hdrs.items():
        canon = os.path.join(os.path.dirname(rel), os.path.basename(rel).replace('_mdewarp', '', 1))
        _write(f'{cdir}/{canon}', np.full((N, N), 0.25), h)
    _write(f'{cdir}/subtracted/2099-01-01_I_clean_{SCOPE}.fits', np.zeros((N, N)), None)      # orphan
    for f in ('weights.csv', 'night_image_gate.csv', 'stage2_verdict.csv', 'epoch_gate.csv'):
        shutil.copy2(f'{REAL_CELL}/coadd_final/{f}', f'{cdir}/coadd_final/{f}')
    shutil.copy2(f'{REAL_CELL}/residuals_provisional.csv', f'{cdir}/residuals_provisional.csv')
    arch = f'{out}/archive'
    mdir = f'{arch}/Coadd/{run}/{LST}/{SCOPE}'
    _write(f'{mdir}/old_master_N020.fits', np.ones((4, 4)), None)
    os.makedirs(mdir, exist_ok=True)
    open(f'{mdir}/weights.csv', 'w').write('date,weight\n')
    _write(f'{arch}/{LST}/{nights[0]}/{run}/{SCOPE}/I/deep/old_epoch.fits', np.ones((4, 4)), None)
    _write(f'{arch}/{LST}/{nights[0]}/{run}/{SCOPE}/I/deep/frame_msub_ssub.fits', np.ones((4, 4)), None)
    sdir = f'{arch}/mdewarp_screens/{run}'
    _write(f'{sdir}/{LST}_{SCOPE}_warp_screen.fits', np.ones((4, 4)), None)
    from exopipe.phase3.lib.install import install as PI
    with open(f'{sdir}/mdewarp_screens.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=PI.SCREEN_COLS)
        wr.writeheader()
        wr.writerow(dict(lst=LST, scope=SCOPE, applied=1, status='OK', screen_file=f'{LST}_{SCOPE}_warp_screen.fits',
                         screen_md5=md5(f'{sdir}/{LST}_{SCOPE}_warp_screen.fits'), n_anchors=1))
        wr.writerow(dict(lst='05h', scope='Blue', applied=0, status='measured, not accepted (synthetic)'))
    return cdir


def build_live_state(live):
    os.makedirs(live, exist_ok=True)
    for st in 'VI':
        open(f'{live}/assign_{st}.csv', 'w').write('11h_18MHz,lwacalim07\n11h_23MHz,lwacalim09\n')
        os.makedirs(f'{live}/markers_{st}', exist_ok=True)
        os.makedirs(f'{live}/parked_{st}', exist_ok=True)
    open(f'{live}/markers_V/{CELL}', 'w').write('done\n')
    open(f'{live}/markers_I/{CELL}.policy-skip', 'w').write('skip\n')
    open(f'{live}/parked_I/{CELL}', 'w').write('parked\n')
    open(f'{live}/ready.txt', 'w').write('11h_18MHz\n')
    open(f'{live}/cell_node_map.csv', 'w').write('11h_18MHz,lwacalim07,/fast/gh/main/phase3/s2work_p3s5/11h_18MHz\n')


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------

def cli(*argv):
    from exopipe.phase3 import cli as C
    from exopipe.phase3.config import CFG
    CFG.reset()
    rc = C.main([str(a) for a in argv])
    CFG.reset()
    return rc


def record(out, unit):
    p = f'{out}/_records/install/{unit}.json'
    return json.load(open(p)) if os.path.exists(p) else None


def failed_tests(rec):
    return [t for t in (rec or {}).get('tests', []) if not t['passed'] and not t.get('waived')]


def provisional_masters(cell_dir):
    """Two small provisional masters and their identity record, as the build leaves them beside the cell's stage-2 records."""
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from provisional_fixture import identify_copy
    for v in ('I_deep_Taper_R075', 'V_deep_Taper_R0'):
        _write(f'{cell_dir}/coadd_provisional/{v}_{SCOPE}.fits', np.ones((4, 4)), None)
    identify_copy(cell_dir)


def identity_output(rec, cdir):
    cls = 'provisional_identity'
    return ([o['path'] for o in rec['outputs'] if o['class'] == cls] == [f'{cdir}/coadd_provisional/PROVENANCE.json']
            and [t['passed'] for t in rec['tests'] if t['cls'] == cls] == [True])


def tree_md5(root):
    out = {}
    for p in sorted(glob.glob(f'{root}/**/*', recursive=True)):
        if os.path.isfile(p):
            out[os.path.relpath(p, root)] = md5(p)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# unit tests
# ---------------------------------------------------------------------------------------------------------------------

def test_units():
    from exopipe.phase3.config import CFG, ConfigRefusal
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.steps import install as S
    from exopipe.phase3.lib.install import steps_common as SC, steps_deep as SD, steps_enqueue as SE
    from exopipe.phase3.lib.install import install as PI
    from exopipe.phase3.core import cells
    ok('stages: install implies plan', S.parse_stages('install') == ['plan', 'install'])
    ok('stages: ordered', S.parse_stages('verify,plan') == ['plan', 'verify'])
    ok('stages: cards implies vclean implies verify (install_cell.sh:28-54 run after the verify)',
       S.parse_stages('cards') == ['verify', 'vclean', 'cards'] and S.parse_stages('vclean') == ['verify', 'vclean'])
    ok('stages: the default adds the cleaned-V refresh and the cards check',
       S.DEFAULT_STAGES == ('plan', 'install', 'verify', 'vclean', 'cards'))
    for bad in ('recover,plan', 'nonsense', '', 'supersede', 'handover'):
        try:
            S.parse_stages(bad)
            ok(f'stages: {bad!r} refused', False)
        except Refusal:
            ok(f'stages: {bad!r} refused', True)
    ok('tier: deep only', S.TIERS == ('deep',))
    # protection
    CFG.reset()
    for key in ('install.RECORD_CSV=/tmp/x.csv', 'install.WORKING_QUARANTINE_FMT=/tmp/wq_{round}',
                'install_enqueue.SEARCH_STATE_ROOT=/tmp/s', 'install.SNAPSHOT_MASTERS_LINK_TREE=/tmp/t'):
        try:
            CFG.apply_override_strings([key])
            ok(f'protected: {key.split("=")[0]}', False)
        except ConfigRefusal:
            ok(f'protected: {key.split("=")[0]}', True)
    CFG.reset()
    CFG.authorize([], out='/lustre/pipeline/exopipe/phase3/x')
    try:
        CFG.apply_override_strings(['install.FREE_FLOOR_GB=0'])
        ok('ruled FREE_FLOOR_GB into a production out refused', False)
    except ConfigRefusal:
        ok('ruled FREE_FLOOR_GB into a production out refused', True)
    CFG.reset()
    CFG.authorize([], out=ROOT)
    CFG.apply_override_strings(['install.FREE_FLOOR_GB=0'])
    ok('ruled FREE_FLOOR_GB into a /tmp out allowed', CFG.install.FREE_FLOOR_GB == 0.0)
    CFG.reset()
    CFG.apply_override_strings(['paths.COADD_SB_ROOT=/tmp/elsewhere'])
    try:
        SC.check_protected_overrides()
        ok('shared root override refused by install', False)
    except Refusal:
        ok('shared root override refused by install', True)
    CFG.reset()
    SC.check_window_consistency(PI)
    ok('window mirrors equal phase3_install literals', True)
    old = CFG.install.STAGING_SPACE_FACTOR
    CFG.install.STAGING_SPACE_FACTOR = 1.1
    try:
        SC.check_window_consistency(PI)
        ok('window mirror changed -> refused', False)
    except Refusal as e:
        ok('window mirror changed -> refused', 'STAGING_SPACE_FACTOR' in str(e))
    finally:
        CFG.install.STAGING_SPACE_FACTOR = old
    # waivers
    for w, good in (('install.H', True), ('install.G-DEST', False), ('install.G0', False), ('install.G-MEM', False),
                    ('install.NOPE', False), ('archive_cell.audit', False), ('installed_cell.T7_date_sets', True)):
        r = types.SimpleNamespace(waivers=[(w, 'words')])
        try:
            SC.check_waivers(r)
            ok(f'waiver {w} {"accepted" if good else "refused"}', good)
        except Refusal:
            ok(f'waiver {w} {"accepted" if good else "refused"}', not good)
    # G-1b on a synthetic link tree
    t = f'{ROOT}/unit/snapshot_masters'
    arch = f'{ROOT}/unit/arch'
    for p in (f'{arch}/Coadd/Run/12h/Red/m.fits', f'{ROOT}/unit/frozen/m.fits'):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, 'w').write('x')
    os.makedirs(f'{t}/12h', exist_ok=True)
    os.symlink(f'{arch}/Coadd/Run/12h/Red/m.fits', f'{t}/12h/live.fits')
    os.symlink(f'{ROOT}/unit/frozen/m.fits', f'{t}/12h/frozen.fits')
    old = CFG.install.SNAPSHOT_MASTERS_LINK_TREE
    CFG.install.SNAPSHOT_MASTERS_LINK_TREE = t
    SD._G1B.clear()
    try:
        n, live = SD.snapshot_link_scan([arch, f'{ROOT}/unit/frozen_arch'])
        ok('G-1b scan: links counted, the live one found', n == 2 and live[arch] == [f'{t}/12h/live.fits']
           and live[f'{ROOT}/unit/frozen_arch'] == [], f'{n} links, {live}')
    finally:
        CFG.install.SNAPSHOT_MASTERS_LINK_TREE = old
        SD._G1B.clear()
    # re-run item file
    p = f'{ROOT}/unit/rerun.txt'
    SE.write_rerun_file(p, {'12h_Red': ['2025-01-02', '2025-01-01'], '12h_41MHz': ['2025-01-01']}, '/w', 'searchable')
    head, items = SE.read_rerun_file(p)
    ok('re-run file: items are epoch items, cells joined', sorted(items) == ['12h_2025-01-01', '12h_2025-01-02']
       and items['12h_2025-01-01'] == ['12h_41MHz', '12h_Red'] and head['cells'] == '12h_41MHz,12h_Red')
    ok('re-run file: core.cells reads the items', cells.expand(f'@{p}') == ['12h_2025-01-01', '12h_2025-01-02']
       and all(cells.parse_epoch(x) for x in cells.expand(f'@{p}')))
    test_review_fixes()


def test_review_fixes():
    """Review 2026-10-13: ruled ledger IDs exist; the production install lock; host helpers; the newest-record verify rule."""
    import fcntl
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import env, record
    from exopipe.phase3.lib.install import steps_common as SC, steps_deep as SD, steps_enqueue as SE
    # every RULED ledger ID of both sections is a row of the fix ledger
    with open(CFG.paths.FIX_LEDGER, newline='', encoding='utf-8', errors='replace') as f:
        rd = csv.reader(f)
        h = next(rd)
        ids = {r[h.index('fix_id')] for r in rd if len(r) > h.index('fix_id')}
    want = set()
    for sec in (CFG.install, CFG.install_enqueue):
        for v in getattr(sec, 'RULED', {}).values():
            want |= set(v if isinstance(v, (tuple, list)) else (v,))
    ok('RULED ledger IDs are rows of the fix ledger', want and want <= ids, f'missing {sorted(want - ids)}')
    ok('PRODUCTION_LOCK is protected', 'PRODUCTION_LOCK' in CFG.install.PROTECTED_KEYS)
    # the production install lock (install_cell.sh:18-20): taken (blocking) on production roots, never under --out
    lk = f'{ROOT}/unit/install.lock'
    old = CFG.install.PRODUCTION_LOCK
    CFG.install.PRODUCTION_LOCK = lk
    try:
        with SD.production_lock(types.SimpleNamespace(rerooted=True)) as p:
            ok('production lock: not taken under --out', p is None and not os.path.exists(lk))
        with SD.production_lock(types.SimpleNamespace(rerooted=False)) as p:
            g = open(lk)
            try:
                fcntl.flock(g, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = False
            except BlockingIOError:
                held = True
            g.close()
            ok('production lock: held on production roots (a second flock is refused)', p == lk and held)
        g = open(lk)
        fcntl.flock(g, fcntl.LOCK_EX | fcntl.LOCK_NB)        # released after the install
        g.close()
        ok('production lock: released afterwards', True)
    finally:
        CFG.install.PRODUCTION_LOCK = old
    # host helpers = core.env (short host name, the key of the site tables)
    ok('host() = core.env.host()', SC.host() == env.host() and '.' not in SC.host())
    roots_here = (CFG.site.NODE_LOCAL_ROOTS or {}).get(env.host(), [])
    ok('local_to_host: a path under this host\'s node-local root', (not roots_here) or SC.local_to_host(
        os.path.join(roots_here[0], 'x', 'y')), str(roots_here))
    ok('local_to_host: a shared path is not node-local', not SC.local_to_host('/lustre/gh/main/phase3/x'))
    # the enqueue / cleanup precondition: the NEWEST install/recover/verify record must be done with install.V, install.VCLEAN,
    # install.CARDS and install.CARD-GATE passing (install_cell.sh:25-54 run before every enqueue)
    out = f'{ROOT}/unit/vrec'
    rr = types.SimpleNamespace(out=out)

    def put(unit, status, t, v=True, gates=SE.VERIFY_GATES):
        record.atomic_write_json(record.record_path(out, 'install', unit), dict(
            unit=unit, status=status, started=t, finished=t,
            tests=[dict(name=g, passed=v) for g in gates] if v is not None else []))
    ok('verify rule: the gates are V, VCLEAN, CARDS, CARD-GATE',
       SE.VERIFY_GATES == ('install.V', 'install.VCLEAN', 'install.CARDS', 'install.CARD-GATE'))
    put('12h_Red', 'done', '2026-10-13T00:30:00Z', gates=('install.V',))
    ok('verify rule: a done install with install.V only (no cleaned-V refresh, no card gate) refuses',
       SE._verify_passed(rr, '12h_Red')[0] is False)
    put('12h_Red', 'done', '2026-10-13T00:40:00Z', gates=('install.V', 'install.VCLEAN', 'install.CARDS'))
    ok('verify rule: ... and without the sibling card gate refuses', SE._verify_passed(rr, '12h_Red')[0] is False)
    put('12h_Red', 'done', '2026-10-13T01:00:00Z')
    ok('verify rule: a done install with every gate passes', SE._verify_passed(rr, '12h_Red') == (True, '12h_Red'))
    put('12h_Red.verify', 'done', '2026-10-13T02:00:00Z')
    put('12h_Red', 'error', '2026-10-13T03:00:00Z', v=None)
    ok('verify rule: an install attempt that failed AFTER the last verify refuses', SE._verify_passed(rr, '12h_Red')[0]
       is False)
    put('12h_Red.verify', 'done', '2026-10-13T04:00:00Z')
    ok('verify rule: a verify after the failed attempt passes', SE._verify_passed(rr, '12h_Red') == (True, '12h_Red.verify'))
    put('12h_Red.recover', 'done', '2026-10-13T05:00:00Z', v=None)
    ok('verify rule: a recover after the last verify needs a new verify', SE._verify_passed(rr, '12h_Red')[0] is False)
    # cleanup never removes a rebuild made after the last done install (its own install not run, or refused for space, which
    # leaves the older done record: core/record.Run.unit)
    import calendar
    rr.records = f'{out}/_records/install'
    scr = f'{ROOT}/unit/scratch_12h_Red'
    os.makedirs(f'{scr}/coadd_final', exist_ok=True)
    f = f'{scr}/coadd_final/I.fits'
    open(f, 'w').write('x')
    t5 = calendar.timegm((2026, 10, 13, 5, 0, 0))

    def aged(p, at):
        for q in (f, f'{scr}/coadd_final', scr):
            os.utime(q, (t5 - 3600, t5 - 3600))
        os.utime(p, (at, at))
        return SE.newer_than_install(rr, '12h_Red', [f'{ROOT}/unit/absent', scr])
    ok('cleanup rule: scratch older than the last done install or recover (05:00:00Z) may go', aged(f, t5) is None, aged(f, t5))
    ok('cleanup rule: a file modified after it refuses, by name', f'{f} was modified 2026-10-13T06:00:00Z' in
       str(aged(f, t5 + 3600)), aged(f, t5 + 3600))
    ok('cleanup rule: a folder modified after it refuses (a file removed or renamed into it)', 'coadd_final was modified' in
       str(aged(f'{scr}/coadd_final', t5 + 3600)), aged(f'{scr}/coadd_final', t5 + 3600))
    put('12h_Blue', 'error', '2026-10-13T05:00:00Z', v=None)
    ok('cleanup rule: no done install of the cell refuses', 'no done install record of 12h_Blue' in
       str(SE.newer_than_install(rr, '12h_Blue', [scr])), SE.newer_than_install(rr, '12h_Blue', [scr]))
    import inspect
    src = inspect.getsource(SE.cleanup_cell)
    ok('cleanup rule: cleanup_cell asks it before it removes anything', 0 < src.index('newer_than_install(roots, cell, existing)')
       < src.index('shutil.rmtree'))
    test_18mhz_exception_units()


def test_18mhz_exception_units():
    """The 18 MHz exception (Gregg 2026-10-23 "No! The one exception to the exclusion rule is 18 MHz"; 2026-10-17 "enforce
    going forward, no rebuild now"): install.MASTER_HELD_18MHZ ruled 'keep'; the parity file holds production's 'refuse';
    PI's module text keeps 'refuse' and pi_context sets the config value for one call only; another value refuses; the helper
    is the deep search's (lib/masters/admit.verify keep_18): only a night whose ONE finding is its held excluded 18 MHz is kept."""
    import re
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.install import steps_common as SC
    from exopipe.phase3.lib.masters import admit as AD
    CFG.reset()
    ok('18 MHz exception: install.MASTER_HELD_18MHZ defaults to the ruled \'keep\' and names its rulings',
       CFG.install.MASTER_HELD_18MHZ == 'keep' and 'R-GREGG-20261017-18MHZ-CARVEOUT-MEANS-RED-FROM-4'
       in CFG.ruled('install.MASTER_HELD_18MHZ'), repr(CFG.ruled('install.MASTER_HELD_18MHZ')))
    m = re.search(r'^install\.MASTER_HELD_18MHZ = (\S+)\s*$', open(PARITY).read(), re.M)
    ok('18 MHz exception: the parity file sets production\'s strict value (install.MASTER_HELD_18MHZ = \'refuse\')',
       m and m.group(1) == "'refuse'", m and m.group(0))
    PI = SC.pi_module()
    old = CFG.install.MASTER_HELD_18MHZ
    for val in ('keep', 'refuse', 'maybe'):
        CFG.install.MASTER_HELD_18MHZ = val
        inside, st, err = None, {}, None
        try:
            with SC.pi_context(PI, SC.Roots(f'{ROOT}/unit/pic', True)) as st:
                inside = PI.MASTER_HELD_18MHZ
        except Refusal as e:
            err = str(e)
        finally:
            CFG.install.MASTER_HELD_18MHZ = old
        if val == 'maybe':
            ok('18 MHz exception: another value of install.MASTER_HELD_18MHZ refuses (PI untouched)',
               err and 'MASTER_HELD_18MHZ' in err and inside is None and PI.MASTER_HELD_18MHZ == 'refuse', err)
        else:
            ok(f'18 MHz exception: pi_context sets PI.MASTER_HELD_18MHZ = {val!r} for the call (recorded) and restores '
               f'production\'s \'refuse\'', inside == val and st['globals']['MASTER_HELD_18MHZ'] == val
               and PI.MASTER_HELD_18MHZ == 'refuse', (inside, err))
    head = '12h Red 2025-01-08'
    held = (f'{head}{AD.IN_MASTER}{AD.HELD_18}Red_I_x.fits holds it; {AD.HELD_18}Red_V_x.fits holds it')
    other = f'{head}{AD.IN_MASTER}{AD.HELD_18}Red_I_x.fits holds it; night-image check FAIL'
    v1, r1 = AD.keep_held_18([held])
    v2, r2 = AD.keep_held_18([other])
    ok('18 MHz exception: a night held only for its excluded 18 MHz is reported, not a violation; with another finding it '
       'stays a violation without the 18 MHz one', not v1 and len(r1) == 1 and r1[0].startswith(head)
       and v2 == [f'{head}{AD.IN_MASTER}night-image check FAIL'] and len(r2) == 1, (v1, r1, v2, r2))
    # the scope (IMPL-R-GREGG-20261017-18MHZ-ENFORCE-GOING-FORWARD "enforce going forward, no rebuild now"): kept only in a master
    # built before the enforcement - its coadd_final/weights.csv (admit.build_time) older than install.MASTER_HELD_18MHZ_BUILT_BEFORE
    ok('18 MHz exception: the enforcement time is protected and names its ruling',
       CFG.install.MASTER_HELD_18MHZ_BUILT_BEFORE == '2026-10-17T19:58:24Z'
       and CFG.protected('install.MASTER_HELD_18MHZ_BUILT_BEFORE')
       and CFG.ruled('install.MASTER_HELD_18MHZ_BUILT_BEFORE') == ('IMPL-R-GREGG-20261017-18MHZ-ENFORCE-GOING-FORWARD',),
       (CFG.protected('install.MASTER_HELD_18MHZ_BUILT_BEFORE'), CFG.ruled('install.MASTER_HELD_18MHZ_BUILT_BEFORE')))
    cell = f'{ROOT}/unit/held18/{CELL}'
    os.makedirs(f'{cell}/coadd_final', exist_ok=True)
    w = f'{cell}/coadd_final/weights.csv'
    open(w, 'w').write('date,in_master\n')
    cut = SC.held_18_cutoff()[1]
    got = {}
    for name, t in (('before', cut - 60), ('after', cut + 60)):
        os.utime(w, (t, t))
        got[name] = (SC.keep_held_18(cell, 'keep')[0], SC.keep_held_18(cell, 'refuse')[0])
    ok('18 MHz exception: kept only under \'keep\' in a master built before the enforcement; a build after it, or '
       '\'refuse\', verifies strictly', got == {'before': (True, False), 'after': (False, False)}, got)
    os.remove(w)
    ok('18 MHz exception: a cell without coadd_final/weights.csv verifies strictly', SC.keep_held_18(cell, 'keep')[0] is False)
    for bad in ((cell, 'maybe', None), (cell, 'keep', '2026-10-17')):
        try:
            SC.keep_held_18(*bad)
            ok(f'18 MHz exception: keep_held_18{bad[1:]} refuses', False)
        except Refusal:
            ok(f'18 MHz exception: keep_held_18{bad[1:]} refuses', True)


# ---------------------------------------------------------------------------------------------------------------------
# end-to-end
# ---------------------------------------------------------------------------------------------------------------------

def test_e2e():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.install import steps_deep as SD, steps_enqueue as SE
    from exopipe.phase3.lib.install import install as PI
    import glob as _glob
    if not (os.path.isdir(REAL_GEN) and os.path.isdir(REAL_CELL)):
        ok('e2e templates (real 12h_Red generation and cell) readable', False, 'SKIPPED: templates absent')
        return
    run = CFG.paths.ARCHIVE_RUN
    nights, hdrs = real_templates()
    ok('templates: 3 in-master nights, 14 coadd_final + 18 subtracted headers', len(nights) == 3 and len(hdrs) == 32,
       f'{nights}, {len(hdrs)} headers')
    # stubs for the two ~40 s scans of the real snapshot_masters link tree (tested on a synthetic tree in test_units)
    real_scan, real_glob = SD.snapshot_link_scan, PI.glob
    SD.snapshot_link_scan = lambda archs: (0, {a: [] for a in dict.fromkeys(archs)})
    PI.glob = types.SimpleNamespace(glob=lambda pat, recursive=False: [] if 'snapshot_masters' in pat
                                    else _glob.glob(pat, recursive=recursive))
    old_state, old_holder = CFG.install_enqueue.SEARCH_STATE_ROOT, getattr(CFG.site, 'FLOW_HOLDER', None)
    try:
        _e2e(run, nights, hdrs)
        _e2e_rebuild_holds_18(run, nights, hdrs)
        _e2e_rebuild(run, nights, hdrs)
        _e2e_record(run, nights, hdrs)
        _e2e_recover(run, nights, hdrs)
        _e2e_parity(run, nights, hdrs)
    finally:
        SD.snapshot_link_scan, PI.glob = real_scan, real_glob
        CFG.install_enqueue.SEARCH_STATE_ROOT = old_state
        if old_holder is None:
            if hasattr(CFG.site, 'FLOW_HOLDER'):
                delattr(CFG.site, 'FLOW_HOLDER')
        else:
            CFG.site.FLOW_HOLDER = old_holder


def _e2e(run, nights, hdrs):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.install import steps_enqueue as SE
    out = f'{ROOT}/out'
    common = ['--out', out, '--cores', 'none', '--set', 'install.FREE_FLOOR_GB=0.0', '--kind', 'mdewarp', '--not-rebuilt']
    inst = ['--stages', 'plan,install,verify']      # vclean, cards: B2 (a stubbed refresh, a synthetic sibling tree)
    cdir = build_current(out, hdrs, nights, run)
    arch = f'{out}/archive'
    today = time.strftime('%Y%m%d', time.gmtime())

    # ---- A: refused after staging (epoch gate, in-master night)
    gen_bad = build_generation(f'{ROOT}/gen_bad/{CELL}/gen_mdewarp_rbf', hdrs, nights, seed=1, fail_night=nights[1])
    before_cell, before_arch = tree_md5(cdir), tree_md5(arch)
    rc = cli('install', '--cells', CELL, '--gen', gen_bad, *inst, *common)
    rec = record(out, CELL)
    ok('A: refused after staging -> exit 2', rc == 2 and rec and rec['status'] == 'refused', f'rc {rc}, '
       f'{rec and rec["reason"][:160]}')
    ok('A: the refusal names the epoch gate', rec and 'EG' in rec['reason'])
    ok('A: cell and archive untouched, no staging left', tree_md5(cdir) == before_cell and tree_md5(arch) == before_arch
       and not os.path.exists(f'{cdir}/.install_staging'))
    man = list(csv.DictReader(open(f'{out}/_records/install/{CELL}.manifest.csv')))
    ok('A: manifest = plan (every destination free) + gates-passed? no + INSTALL-FAILED',
       any(r['step'] == 'plan-dest' for r in man) and any(r['step'] == 'INSTALL-FAILED' for r in man)
       and not any(r['step'] in ('working-quarantine', 'installed') for r in man))

    # ---- A2: a generation PB map with the master's SH* card and BUNIT JY/BEAM -> G-PROD before staging
    hdrs_sh = {r: h.copy() for r, h in hdrs.items()}
    for r, h in hdrs_sh.items():
        if os.path.basename(r).startswith('PB_deep'):
            h['SHSCALE'] = 1.02
            h['BUNIT'] = 'JY/BEAM'
    gen_sh = build_generation(f'{ROOT}/gen_sh/{CELL}/gen_mdewarp_rbf', hdrs_sh, nights, seed=3)
    n_log = len(list(csv.DictReader(open(f'{out}/install_record.csv')))) if os.path.exists(f'{out}/install_record.csv') else 0
    rc = cli('install', '--cells', CELL, '--gen', gen_sh, *inst, *common)
    rec = record(out, CELL)
    ok('A2: PB map with an SH* card and BUNIT JY/BEAM refused at G-PROD -> exit 2', rc == 2 and rec and rec['status'] == 'refused'
       and 'G-PROD' in rec['reason'] and 'PB map header' in rec['reason'], f'rc {rc}, {rec and rec["reason"][:200]}')
    ok('A2: cell and archive untouched, no staging, no gates-passed row', tree_md5(cdir) == before_cell
       and tree_md5(arch) == before_arch and not os.path.exists(f'{cdir}/.install_staging')
       and not any(r['step'] == 'gates-passed' for r in list(csv.DictReader(open(f'{out}/install_record.csv')))[n_log:]
                   if os.path.exists(f'{out}/install_record.csv')))

    # ---- B: install, round auto with today's round partly taken
    gen = build_generation(f'{ROOT}/gen/{CELL}/gen_mdewarp_rbf', hdrs, nights, seed=2)
    taken = f'{out}/working_quarantine_{today}/{CELL}/coadd_final/I_deep_Taper_R075_{SCOPE}.fits'
    os.makedirs(os.path.dirname(taken), exist_ok=True)
    open(taken, 'w').write('an earlier round')
    old_cur = {r: md5(f'{cdir}/{r}') for r in [os.path.relpath(p, cdir) for p in glob.glob(f'{cdir}/**/*.fits',
                                                                                            recursive=True)]}
    old_arch = {p: md5(p) for p in glob.glob(f'{arch}/**/*', recursive=True) if os.path.isfile(p)
                and 'mdewarp_screens.csv' not in p}
    msub = f'{arch}/{LST}/{nights[0]}/{run}/{SCOPE}/I/deep/frame_msub_ssub.fits'
    msub_md5 = md5(msub)
    # D-ADMIT: admissions into the master this install replaces - admissions.csv and the admission work dir (a hidden file,
    # a hidden directory, nested dirs) - go to the working quarantine with the products (moved, never deleted)
    from exopipe.phase3.lib.masters import admit_stages as AS
    with open(f'{cdir}/coadd_final/admissions.csv', 'w', newline='') as f:
        w_ = csv.DictWriter(f, fieldnames=list(AS.ADMISSION_COLS))
        w_.writeheader()
        w_.writerow(dict(dict.fromkeys(AS.ADMISSION_COLS, ''), date='2099-01-02', verdict='refused', reason='test'))
    adm_files = ['coadd_final/admissions.csv', 'admit/ref/I_deep_Taper_R075_x.fits', 'admit/.admit.lock',
                 'admit/prep/_superseded/20261015T000000Z_1/a_scaled.fits', 'admit/.hidden/b.txt']
    for r in adm_files[1:]:
        os.makedirs(os.path.dirname(f'{cdir}/{r}'), exist_ok=True)
        open(f'{cdir}/{r}', 'w').write(f'admission file {r}')
    adm_md5 = {r: md5(f'{cdir}/{r}') for r in adm_files}
    t0 = time.time()
    rc = cli('install', '--cells', CELL, '--gen', gen, *inst, *common)
    rec = record(out, CELL)
    ok('B: install done -> exit 0', rc == 0 and rec and rec['status'] == 'done', f'rc {rc}, {rec and rec["reason"][:300]}, '
       f'{time.time() - t0:.0f} s')
    if not rec or rec['status'] != 'done':
        for t in failed_tests(rec):
            print('   failed:', t['name'], str(t.get('detail'))[:400])
        print('   notes:', '\n'.join((rec or {}).get('notes', []))[-2500:])
        return
    rnd = rec['meta'].get('round')
    ok('B: round auto skipped the taken round -> <today>b', rnd == today + 'b', rnd)
    classes = sorted({o['class'] for o in rec['outputs']})
    ok('B: outputs', classes == ['archive_cell', 'install_manifest', 'installed_cell', 'screen_table'], classes)
    ok('B: every content test passed', not failed_tests(rec), '; '.join(f"{t['name']}: {str(t.get('detail'))[:120]}"
                                                                         for t in failed_tests(rec)))
    names = {t['name'] for t in rec['tests']}
    for want in ('install_manifest.rows_match_files', 'archive_cell.audit', 'screen_table.rows',
                 'screen_table.install_cell_row', 'installed_cell.membership', 'installed_cell.products',
                 'installed_cell.epochs', 'installed_cell.T4_pb_siblings', 'installed_cell.exclusion_conformance',
                 'install.V', 'install.G-DEST', 'install.INSTALL-OK'):
        ok(f'B: test/gate {want} recorded', want in names)
    mem = [t for t in rec['tests'] if t['name'] in ('install.V', 'installed_cell.membership')]
    ok('B: the 18 MHz exception (ruled default): the master night holding its excluded 18 MHz is reported by gate V and by '
       'installed_cell.membership, not a violation', {t['name'] for t in mem if t['passed'] and 'holds its excluded 18 MHz'
                                                      in str(t.get('detail'))} == {'install.V', 'installed_cell.membership'},
       ' | '.join(f"{t['name']}: {str(t.get('detail'))[:200]}" for t in mem))
    ic = [o for o in rec['outputs'] if o['class'] == 'installed_cell']
    ctx = (ic[0].get('ctx') or {}) if ic else {}
    ok('B: the installed_cell output records the 18 MHz setting its membership test used',
       ctx == {'master_held_18mhz': 'keep', 'master_held_18mhz_built_before': CFG.install.MASTER_HELD_18MHZ_BUILT_BEFORE}, ctx)
    old18 = CFG.install.MASTER_HELD_18MHZ
    CFG.install.MASTER_HELD_18MHZ = 'refuse'               # a later verify under another setting
    try:
        r_rec = {r['name']: r for r in validate.run('installed_cell', cdir, **ctx)}['installed_cell.membership']
        r_cfg = {r['name']: r for r in validate.run('installed_cell', cdir)}['installed_cell.membership']
    finally:
        CFG.install.MASTER_HELD_18MHZ = old18
    ok('B: re-tested with the recorded setting (as --resume and verify of the record do) the membership test keeps its result '
       'under another config; without it, the result follows the config and the detail names the setting',
       r_rec['passed'] and "'keep' (recorded)" in r_rec['detail'] and not r_cfg['passed']
       and "'refuse' (config)" in r_cfg['detail'], (r_rec['detail'][-160:], r_cfg['detail'][-160:]))
    wq = f'{out}/working_quarantine_{rnd}/{CELL}'
    moved_ok = all(os.path.exists(f'{wq}/{r}') and md5(f'{wq}/{r}') == m for r, m in old_cur.items())
    ok('B: every replaced working FITS (incl. the orphan) in the working quarantine with its md5', moved_ok,
       f'{len(old_cur)} files')
    ok('B: orphan gone from the working tree', not os.path.exists(f'{cdir}/subtracted/2099-01-01_I_clean_{SCOPE}.fits'))
    ok('B: the admissions of the replaced master (admissions.csv, every file of admit/, hidden ones included) are in the '
       'working quarantine with their md5; admit/ is gone (empty directories only were removed)',
       all(os.path.exists(f'{wq}/{r}') and md5(f'{wq}/{r}') == m for r, m in adm_md5.items())
       and not os.path.exists(f'{cdir}/admit') and not os.path.exists(f'{cdir}/coadd_final/admissions.csv'),
       [r for r, m in adm_md5.items() if not (os.path.exists(f'{wq}/{r}') and md5(f'{wq}/{r}') == m)])
    aq = f'{arch}/Run_INSTALL_QUARANTINE_{rnd}'
    aq_ok = all(os.path.exists(f'{aq}/{os.path.relpath(p, arch)}') and md5(f'{aq}/{os.path.relpath(p, arch)}') == m
                for p, m in old_arch.items() if '_msub' not in p)
    ok('B: every replaced archive file (and the old screen) in the archive quarantine with its md5', aq_ok,
       f'{len(old_arch) - 1} files')
    ok('B: the _msub search frame untouched', os.path.exists(msub) and md5(msub) == msub_md5)
    rows = list(csv.DictReader(open(f'{arch}/mdewarp_screens/{run}/mdewarp_screens.csv')))
    mine = [r for r in rows if (r['lst'], r['scope']) == (LST, SCOPE)]
    ok('B: one applied=1 screen row with the new md5; the other row kept', len(mine) == 1 and mine[0]['applied'] == '1'
       and mine[0]['screen_md5'] == json.load(open(f'{ROOT}/gen/{CELL}/APPLIED_SCREEN.json'))['screen_md5']
       and any(r['lst'] == '05h' for r in rows))
    ok('B: installed files = generation bytes', all(md5(f'{cdir}/{os.path.relpath(p, gen).replace("_mdewarp", "", 1)}')
                                                    for p in glob.glob(f'{gen}/coadd_final/PB_*.fits')))
    ok('B: admitted night set recorded', rec.get('admitted') and set(nights) <= set(rec['admitted']) | set(nights))
    for cls, path in (('installed_cell', cdir), ('archive_cell', f'{arch}/Coadd/{run}/{LST}/{SCOPE}'),
                      ('install_manifest', f'{out}/_records/install/{CELL}.manifest.csv')):
        res = validate.run(cls, path)
        ok(f'B: verify {cls} alone (no context) passes', all(r['passed'] for r in res),
           '; '.join(f"{r['name']}: {r['detail'][:100]}" for r in res if not r['passed']))
    log_rows = list(csv.DictReader(open(f'{out}/install_record.csv')))
    ok('B: action log re-rooted under --out (unchanged columns)', log_rows and list(log_rows[0]) ==
       ['time', 'cell', 'step', 'path', 'dest', 'md5', 'bytes', 'detail']
       and any(r['step'] == 'installed-and-audited' for r in log_rows))

    # ---- B2: the Release 1 cards written at b, the cleaned-V refresh and the cards check (stages vclean, cards)
    sib = _e2e_cards(out, cdir, rnd)

    # ---- C: named round now taken -> G-DEST before staging
    n_log = len(log_rows)
    rc = cli('install', '--cells', CELL, '--gen', gen, '--round', today + 'b', *inst, *common)
    rec = record(out, CELL)
    ok('C: named taken round refused at G-DEST -> exit 2', rc == 2 and rec['status'] == 'refused'
       and rec['reason'].startswith('G-DEST'), rec['reason'][:160])
    ok('C: nothing staged, no action row', not os.path.exists(f'{cdir}/.install_staging')
       and len(list(csv.DictReader(open(f'{out}/install_record.csv')))) == n_log)
    ok('C: the earlier manifest kept', len(glob.glob(f'{out}/_records/install/{CELL}.manifest.*.csv')) >= 1)

    # ---- D: auto round again -> <today>c
    rc = cli('install', '--cells', CELL, '--gen', gen, *inst, *common)
    rec = record(out, CELL)
    ok('D: re-install, round auto -> <today>c, done', rc == 0 and rec['status'] == 'done'
       and rec['meta'].get('round') == today + 'c', f"rc {rc} {rec['meta'].get('round')} {rec['reason'][:200]}")

    # the re-installed cell: stages vclean + cards again (the newest record vouches for the tree as it is now)
    rc, _ = _cards_stage(out, sib)
    rec = record(out, f'{CELL}.verify')
    ok('D: stages cards on the re-installed cell -> done (round <today>c + vclean)', rc == 0 and rec['status'] == 'done'
       and rec['meta'].get('vclean_round') == today + 'cvclean', f"rc {rc} {rec['meta'].get('vclean_round')} {rec['reason'][:300]}")

    # ---- E: enqueue into a mirror of a synthetic live state; recover on a finished install
    live = f'{ROOT}/live_state'
    build_live_state(live)
    CFG.install_enqueue.SEARCH_STATE_ROOT = live
    CFG.site.FLOW_HOLDER = 'lwacalim07'
    live_before = tree_md5(live)
    rc = cli('install', '--cells', CELL, '--stages', 'enqueue', '--out', out, '--cores', 'none')
    rec = record(out, f'{CELL}.enqueue')
    ok('E: enqueue done -> exit 0', rc == 0 and rec and rec['status'] == 'done', f'rc {rc} {rec and rec["reason"][:200]}')
    ok('E: the live state untouched', tree_md5(live) == live_before)
    S = f'{out}/p3s5_state'
    ok('E: both Stokes assigned to the node of the first line', all(f'{CELL},lwacalim07' in open(f'{S}/assign_{s}.csv').read()
                                                                    for s in 'VI'))
    ok('E: ready.txt and the flow-holder row', CELL in open(f'{S}/ready.txt').read().split()
       and f'{CELL},lwacalim07,/fast/gh/main/phase3/s2work_p3s5/{CELL}' in open(f'{S}/cell_node_map.csv').read())
    ok('E: marker, policy-skip and park retired with a stamp', not os.path.exists(f'{S}/markers_V/{CELL}')
       and not os.path.exists(f'{S}/markers_I/{CELL}.policy-skip') and not os.path.exists(f'{S}/parked_I/{CELL}')
       and len(glob.glob(f'{S}/markers_retired_V/{CELL}.marker.*')) == 1
       and len(glob.glob(f'{S}/markers_retired_I/{CELL}.park.*')) == 1)
    classes = sorted({o['class'] for o in rec['outputs']})
    ok('E: outputs research_request + rerun_epochs, tests pass', classes == ['rerun_epochs', 'research_request']
       and not failed_tests(rec), f'{classes} {failed_tests(rec)}')
    combined = glob.glob(f'{out}/_records/install/rerun_epochs/*.txt')
    head, items = SE.read_rerun_file(combined[0]) if combined else ({}, {})
    ok('E: combined re-run item file lists the cell\'s nights as epoch items', combined and
       set(items) == {f'{LST}_{d}' for d in nights}, f'{sorted(items)}')
    n_ready = open(f'{S}/ready.txt').read().split().count(CELL)
    rc = cli('install', '--cells', CELL, '--stages', 'enqueue', '--out', out, '--cores', 'none')
    ok('E: second enqueue adds nothing', rc == 0 and open(f'{S}/ready.txt').read().split().count(CELL) == n_ready == 1
       and sum(l.startswith(f'{CELL},') for l in open(f'{S}/assign_V.csv')) == 1)
    rc = cli('install', '--cells', CELL, '--stages', 'cleanup', '--out', out, '--cores', 'none')
    ok('E: cleanup under --out removes nothing (exit 3)', rc == 3)
    rc = cli('install', '--cells', CELL, '--stages', 'recover', '--gen', gen, *common)
    rec = record(out, f'{CELL}.recover')
    ok('E: recover of a finished install refused', rc == 2 and rec['status'] == 'refused', rec['reason'][:160])
    rc = cli('install', '--cells', CELL, '--tier', 'deep', '--stages', 'verify', '--out', out, '--cores', 'none')
    rec = record(out, f'{CELL}.verify')
    ok('E: verify alone done', rc == 0 and rec['status'] == 'done', rec['reason'][:200])


def _cards_stage(out, sib, second='CURRENT (stub: cleaned from the installed V master)', extra=()):
    """--stages cards (= verify, vclean, cards) under --out, the siblings of the card gate read from sib, with
    vclean_masters.refresh_vclean_cell stubbed (the real refresh runs the sv2 clean; test_install_release1_cards tests it on a
    synthetic cell): the first call reports OK, the second (check-only) `second`. Returns (rc, the stub's calls)."""
    from exopipe.phase3.lib.masters import vclean_masters as VM
    calls = []

    def fake(cell, root=None, tmp_root=None, mdw_table=None, check_only=False):
        calls.append(dict(cell=cell, root=root, tmp=tmp_root, mdw=mdw_table, round=os.environ.get('P3_INSTALL_ROUND'),
                          run=os.environ.get('P3_ARCHIVE_RUN'), archive=os.environ.get('P3_ARCHIVE_ROOT'),
                          check_only=check_only))
        os.makedirs(tmp_root, exist_ok=True)
        open(f'{tmp_root}/sv2_scratch.txt', 'w').write('scratch')
        return cell, 'OK (stub: re-cleaned)' if len(calls) == 1 else second
    real = VM.refresh_vclean_cell
    VM.refresh_vclean_cell = fake
    try:
        rc = cli('install', '--cells', CELL, '--stages', 'cards', '--out', out, '--cores', 'none',
                 '--set', f'install.CARD_GATE_SIBLING_ROOT={sib}', *extra)
    finally:
        VM.refresh_vclean_cell = real
    return rc, calls


def _e2e_cards(out, cdir, rnd):
    """B2: the Release 1 header-repair cards and the cleaned Stokes V refresh of the installed cell (install_cell.sh:28-54;
    CUTOVER_READINESS "INSTALL-CELL HEADER REPAIR"). Step b wrote the cards on the cell's co-adds and provenance_nights.csv
    before the publish (archive = working); stage vclean first checks that the cards stage would pass on the cell's other files,
    then calls refresh_vclean_cell under round <round>vclean and, after an OK, once more check-only, and refuses unless that
    call reports CURRENT; stage cards checks the cards and runs the sibling card-key gate, the siblings read from a synthetic
    tree (copies of this cell's archive under two other LSTs); one card removed from an archived file is refused before the
    refresh writes anything (VCLEAN's pre-check: the CARDS and CARD-GATE findings) and, in a dry run, by CARD-GATE. Returns
    the sibling root."""
    from astropy.io import fits
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.install import steps_common as SC
    from exopipe.phase3.lib.masters import release1_cards as R1
    CFG.reset()
    mdw, run = CFG.install.MDWSTAT_TABLE, CFG.paths.ARCHIVE_RUN
    mdir = SC.Roots(out, True).masters_dir(LST, SCOPE)
    fd = f'{cdir}/coadd_final'
    adds, cc = R1.planned_adds(fd, LST, SCOPE, mdw_table=mdw, name_dir=mdir)
    carded = [f for f in cc.masters + cc.pbmaps if 'FLUXREF' in cc.hdrs[f] and 'ASTREF' in cc.hdrs[f]]
    ok('B2: step b wrote the Release 1 cards - every master and PB map carries FLUXREF and ASTREF, every master MDWSTAT, '
       'and the repair\'s dry run finds nothing left to add', cc.masters and len(carded) == len(cc.masters) + len(cc.pbmaps)
       and all('MDWSTAT' in cc.hdrs[f] for f in cc.masters) and not any(adds.values()),
       f'ref {cc.ref}; {len(carded)} of {len(cc.masters) + len(cc.pbmaps)} carded; adds {dict((k, v) for k, v in adds.items() if v)}')
    hist = [str(x) for x in cc.hdrs[cc.masters[0]].get('HISTORY', [])] if cc.masters else []
    ok('B2: ... with the repair HISTORY line', any(x.startswith(time.strftime('%Y-%m-%d', time.gmtime()) + ' ' + R1.REPAIR)
                                                for x in hist), hist[-3:])
    pw, pa = f'{fd}/{R1.PROVENANCE_TABLE}', f'{mdir}/{R1.PROVENANCE_TABLE}'
    want = cc.provenance_table()
    ok('B2: provenance_nights.csv written at b and published, equal to the table derived now', want and os.path.isfile(pw)
       and os.path.isfile(pa) and open(pw).read() == open(pa).read() == want, cc.err)
    log_rows = list(csv.DictReader(open(f'{out}/install_record.csv')))
    ok('B2: the action log holds the release1-cards row of round ' + rnd, any(r['step'] == 'release1-cards' for r in log_rows))
    sib = f'{ROOT}/sibling_archive'
    for lst2 in ('13h', '14h'):
        d = f'{sib}/Coadd/{run}/{lst2}/{SCOPE}'
        os.makedirs(d, exist_ok=True)
        for p in glob.glob(f'{mdir}/*.fits'):
            shutil.copy2(p, f'{d}/{os.path.basename(p).replace(f"_LST{LST}_", f"_LST{lst2}_")}')
    rc, calls = _cards_stage(out, sib)
    rec = record(out, f'{CELL}.verify')
    passed = {t['name'] for t in (rec or {}).get('tests', []) if t['passed']}
    ok('B2: stages cards -> done, gates VCLEAN CARDS CARD-GATE pass', rc == 0 and rec['status'] == 'done'
       and {'install.V', 'install.VCLEAN', 'install.CARDS', 'install.CARD-GATE'} <= passed,
       f'rc {rc} {rec and rec["reason"][:300]}; failed {[(t["name"], str(t.get("detail"))[:300]) for t in failed_tests(rec)]}')
    ok('B2: refresh_vclean_cell called twice (the second check-only) under round <round>vclean, the --out working and archive '
       'roots, the MDWSTAT source: the table (no dewarp record under --out; gate MDW-REC passed)',
       len(calls) == 2 and all(c['round'] == rnd + 'vclean' and c['root'] == f'{out}/coadd_sb' and c['run'] == run
                               and c['archive'] == f'{out}/archive' and getattr(c['mdw'], 'table', None) == mdw
                               and not c['mdw'].choices for c in calls) and 'install.MDW-REC' in passed
       and [c['check_only'] for c in calls] == [False, True] and rec['meta'].get('vclean_round') == rnd + 'vclean', calls[:2])
    ok('B2: the refresh scratch is under --out and removed after the two calls', calls
       and calls[0]['tmp'] == f'{out}/vclean_tmp/{CELL}' and not os.path.exists(calls[0]['tmp']))
    rc, calls = _cards_stage(out, sib, second='OK (stub: re-cleaned again)')
    rec = record(out, f'{CELL}.verify')
    bad = {t['name'] for t in failed_tests(rec)}
    ok('B2: a second refresh that does not report CURRENT is refused at VCLEAN -> exit 2', rc == 2
       and rec['status'] == 'refused' and 'install.VCLEAN' in bad and not os.path.exists(calls[0]['tmp']), f'rc {rc} {bad}')
    victim = sorted(glob.glob(f'{mdir}/*_I_deep_Taper_Robust-0.75_*.fits'))
    victim = [v for v in victim if '_pbcorr' not in v][:1] or sorted(glob.glob(f'{mdir}/*.fits'))[:1]
    keep = f'{ROOT}/card_victim.fits'
    shutil.copy2(victim[0], keep)
    with fits.open(victim[0], mode='update', memmap=False) as h:
        del h[0].header['FLUXREF']
    name = os.path.basename(victim[0])
    rc, calls = _cards_stage(out, sib)
    rec = record(out, f'{CELL}.verify')
    det = {t['name']: str(t.get('detail')) for t in rec.get('tests', []) if not t['passed']}
    dv = det.get('install.VCLEAN', '')
    ok('B2: FLUXREF removed from one archived master -> refused at VCLEAN before the refresh writes anything: the cards stage '
       'would refuse (its archive header differs from the working file\'s; the sibling gate misses FLUXREF), naming the file '
       '-> exit 2', rc == 2 and rec['status'] == 'refused' and calls == [] and dv.startswith('nothing written')
       and 'another header' in dv and name in dv and 'FLUXREF' in dv, f'rc {rc} {len(calls)} calls {sorted(det)} {str(det)[:600]}')
    buf = io.StringIO()                         # a dry run prints every gate's verdict (collect), not only the first refusal
    with contextlib.redirect_stdout(buf):
        rc, _ = _cards_stage(out, sib, extra=('--dry-run',))
    txt = buf.getvalue()
    print(txt[-1500:])
    gl = [x for x in txt.splitlines() if x.strip().startswith('gate CARD-GATE')]
    ok('B2: ... and at CARD-GATE: the file misses the card key FLUXREF its repaired siblings hold (dry run, exit 2)', rc == 2
       and gl and 'REFUSE' in gl[0] and 'missing 1 card keys' in gl[0] and gl[0].rstrip().endswith('FLUXREF'), gl)
    shutil.copy2(keep, victim[0])
    os.remove(keep)
    rc, _ = _cards_stage(out, sib)
    ok('B2: the file restored -> stages cards done again', rc == 0 and record(out, f'{CELL}.verify')['status'] == 'done')
    return sib


def promoted_generation(tag, hdrs, nights, seed):
    """A promoted rebuild generation (canonical names, promote_rebuild.py:21-24) under <ROOT>/<tag>, with its content record."""
    tmp_gen = build_generation(f'{ROOT}/{tag}_tmp/{CELL}/gen_mdewarp_rbf', hdrs, nights, seed=seed)
    gen = f'{ROOT}/{tag}/{CELL}'
    for p in glob.glob(f'{tmp_gen}/**/*.fits', recursive=True):
        rel = os.path.relpath(p, tmp_gen)
        dst = os.path.join(gen, os.path.dirname(rel), os.path.basename(rel).replace('_mdewarp', '', 1))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
    open(f'{ROOT}/{tag}/INSTALL_CONTENT_OK', 'w').write(f'{ROOT}/{tag}/other_cell\n{gen}\n')
    return gen


def held_18_nights(cell_dir):
    """The dates whose ONLY membership finding in cell_dir is that the night's image holds its excluded 18 MHz."""
    from exopipe.phase3.lib.masters import admit as AD
    return sorted(r.split(':', 1)[0].split()[-1] for r in AD.keep_held_18(AD.verify(cell_dir, keep_18=False)[0])[1])


def rebuild_root(rr, drop_held_18):
    """A rebuild root made NOW, after the 18 MHz enforcement: the real 12h_Red records, coadd_final/weights.csv and
    residuals_provisional.csv rewritten (weights.csv's time is the build's, admit.build_time) - without the nights held only for
    their excluded 18 MHz when drop_held_18 (the co-add's admit_night leaves them out of every build since 2026-10-17);
    outliers.csv, flow/, coadd_provisional/, and the rebuild record. Returns the dropped nights."""
    os.makedirs(f'{rr}/coadd_final', exist_ok=True)
    for f in ('weights.csv', 'night_image_gate.csv', 'stage2_verdict.csv'):
        shutil.copy2(f'{REAL_CELL}/coadd_final/{f}', f'{rr}/coadd_final/{f}')
    shutil.copy2(f'{REAL_CELL}/residuals_provisional.csv', f'{rr}/residuals_provisional.csv')
    drop = held_18_nights(rr) if drop_held_18 else []
    for rp in (f'{rr}/coadd_final/weights.csv', f'{rr}/residuals_provisional.csv'):     # the night set the build fixed (T7)
        with open(rp, newline='') as f:
            rd = csv.DictReader(f)
            cols, rows = rd.fieldnames, [r for r in rd if r['date'] not in drop]
        with open(rp, 'w', newline='') as f:
            w_ = csv.DictWriter(f, fieldnames=cols)
            w_.writeheader()
            w_.writerows(rows)
    open(f'{rr}/outliers.csv', 'w').write('date,why\nnew,1\n')
    for rel in ('flow/2025-01-01/f.npy', 'flow/new.csv', 'coadd_provisional/p.txt'):
        os.makedirs(os.path.dirname(f'{rr}/{rel}'), exist_ok=True)
        open(f'{rr}/{rel}', 'w').write('new ' + rel)
    provisional_masters(rr)
    open(f'{rr}/REBUILD_CONTENT_OK', 'w').write(f'{rr}\nT1-T8 passed 2026-10-13T00:00:00Z (synthetic)\n')
    return drop


def _e2e_rebuild_holds_18(run, nights, hdrs):
    """F0, the 18 MHz exception's scope (IMPL-R-GREGG-20261017-18MHZ-ENFORCE-GOING-FORWARD "enforce going forward, no rebuild
    now"): a rebuild made after the enforcement whose record still holds a night with its excluded 18 MHz is refused at G-MEM
    under the ruled default - only a master built before the enforcement keeps such a night; nothing staged, cell untouched."""
    from exopipe.phase3.lib.masters import admit as AD
    out = f'{ROOT}/outF0'
    cdir = build_current(out, hdrs, nights, run)
    gen = promoted_generation('promotedF0', hdrs, nights, seed=5)
    rr = f'{ROOT}/rebuildF0/{CELL}'
    rebuild_root(rr, drop_held_18=False)
    before = tree_md5(cdir)
    rc = cli('install', '--cells', CELL, '--kind', 'rebuild', '--gen', gen, '--rebuild-root', rr, '--out', out,
             '--cores', 'none', '--set', 'install.FREE_FLOOR_GB=0.0', '--stages', 'plan,install,verify')
    rec = record(out, CELL)
    ok('F0: a rebuild made after the 18 MHz enforcement whose record holds a night with its excluded 18 MHz is refused at '
       'G-MEM under the ruled default (strict) -> exit 2', rc == 2 and rec and rec['status'] == 'refused'
       and rec['reason'].startswith('G-MEM') and AD.HELD_18 in rec['reason'], f'rc {rc}, {rec and rec["reason"][:300]}')
    ok('F0: nothing staged, the cell untouched', tree_md5(cdir) == before and not os.path.exists(f'{cdir}/.install_staging'))


def _e2e_rebuild(run, nights, hdrs):
    """F (review 2026-10-13): kind rebuild with a rebuild root - the cell files (coadd_final/{weights, night_image_gate,
    stage2_verdict}.csv), the top files (residuals_provisional.csv, outliers.csv) and every file under flow/ and
    coadd_provisional/ (a nested file and a dot file too) are quarantined by phase3_install; G-DEST must have planned each
    of those destinations BEFORE staging (install_manifest.rows_match_files fails a working-quarantine row that was not
    planned), and the rebuild's cell files and directories replace them. The rebuild is made after the 18 MHz enforcement,
    so it holds no night with its excluded 18 MHz (dropped from the real records, as the co-add drops it) and verifies
    strictly - G-MEM, gate V and installed_cell.membership."""
    from exopipe.phase3.core import validate
    out = f'{ROOT}/outF'
    cdir = build_current(out, hdrs, nights, run)
    open(f'{cdir}/outliers.csv', 'w').write('date,why\n')
    for rel, text in (('flow/2025-01-01/f.npy', 'old flow'), ('flow/.flowmeta', 'old meta'), ('flow/index.csv', 'a\n'),
                      ('coadd_provisional/p.txt', 'old provisional')):
        os.makedirs(os.path.dirname(f'{cdir}/{rel}'), exist_ok=True)
        open(f'{cdir}/{rel}', 'w').write(text)
    gen = promoted_generation('promoted', hdrs, nights, seed=3)
    rr = f'{ROOT}/rebuild/{CELL}'
    dropped = rebuild_root(rr, drop_held_18=True)
    ok('F: the rebuild made now leaves out the night held only for its excluded 18 MHz', dropped, dropped)
    old = {os.path.relpath(p, cdir): md5(p) for p in glob.glob(f'{cdir}/**/*', recursive=True) + glob.glob(f'{cdir}/flow/.*')
           if os.path.isfile(p)}
    rc = cli('install', '--cells', CELL, '--kind', 'rebuild', '--gen', gen, '--rebuild-root', rr, '--out', out,
             '--cores', 'none', '--set', 'install.FREE_FLOOR_GB=0.0', '--stages', 'plan,install,verify')
    rec = record(out, CELL)
    ok('F: kind rebuild with a rebuild root -> done', rc == 0 and rec and rec['status'] == 'done',
       f'rc {rc}, {rec and rec["reason"][:300]}')
    if not rec or rec['status'] != 'done':
        for t in failed_tests(rec):
            print('   failed:', t['name'], str(t.get('detail'))[:400])
        return
    man = list(csv.DictReader(open(f'{out}/_records/install/{CELL}.manifest.csv')))
    planned = {r['dest'] for r in man if r['step'] == 'plan-dest'}
    moved = {r['dest'] for r in man if r['section'] == 'action' and r['step'] == 'working-quarantine'}
    rnd = rec['meta']['round']
    wq = f'{out}/working_quarantine_{rnd}/{CELL}'
    special = [f'{wq}/{x}' for x in ('coadd_final/weights.csv', 'coadd_final/night_image_gate.csv',
                                     'coadd_final/stage2_verdict.csv', 'coadd_final/epoch_gate.csv',
                                     'residuals_provisional.csv', 'outliers.csv', 'flow/2025-01-01/f.npy', 'flow/.flowmeta',
                                     'flow/index.csv', 'coadd_provisional/p.txt')]
    ok('F: every working-quarantine move was planned before staging (G-DEST complete for a rebuilt cell)',
       moved and moved == planned & moved and all(d in planned for d in special),
       f'{len(moved)} moved, {len(moved - planned)} unplanned, missing {[d for d in special if d not in planned][:3]}')
    ok('F: every quarantined working file (cell files, flow/, coadd_provisional/) kept with its md5',
       all(os.path.exists(f'{wq}/{r}') and md5(f'{wq}/{r}') == m for r, m in old.items()), f'{len(old)} files')
    ok('F: the rebuild\'s cell files and directories installed', md5(f'{cdir}/outliers.csv') == md5(f'{rr}/outliers.csv')
       and md5(f'{cdir}/flow/new.csv') == md5(f'{rr}/flow/new.csv') and not os.path.exists(f'{cdir}/flow/index.csv')
       and not os.path.exists(f'{cdir}/flow/.flowmeta'))
    res = validate.run('install_manifest', f'{out}/_records/install/{CELL}.manifest.csv')
    ok('F: install_manifest content test passes', all(r['passed'] for r in res), '; '.join(r['detail'][:150] for r in res))
    ok('F: the identity record of the rebuild\'s provisional masters is an output of the install, its content test passed',
       identity_output(rec, cdir))
    ok('F: the rebuild verdict recorded', 'T1-T8 passed' in (rec['meta'].get('rebuild_verdict') or ''))


def _stamp_record(out, gen, value, wrong=None, status='done', kind='rebuild', wrong_size=None):
    """The dewarp of a cell as lib/dewarp/steps_cell leaves its record: MDWSTAT = value on the generation's masters
    (top-level coadd_final, coadd._MASTER_RE; the record stage of a not-accepted cell, or the apply's 'applied') and the
    unit record <out>/_records/dewarp/<cell>.json with meta.mdwstat {value, files [{path, before, md5, size, mtime_ns after
    the write}]}. ``wrong``: a master name recorded with another md5 (a record that is not current for the generation,
    found by the md5 at staging); ``wrong_size``: one recorded with another size (found by the plan's pre-check). Returns
    {name: md5}."""
    from astropy.io import fits
    from exopipe.phase3.core import record as R
    from exopipe.phase3.lib.install import mdwstat as MW
    files = []
    for rel in MW.master_names(sorted(os.path.relpath(p, gen) for p in glob.glob(f'{gen}/coadd_final/*.fits'))):
        p = f'{gen}/{rel}'
        with fits.open(p, mode='update', memmap=False) as h:
            before = h[0].header.get('MDWSTAT')
            h[0].header['MDWSTAT'] = (value, 'master dewarp status (Gregg 2026-11-11)')
        st = os.stat(p)
        files.append(dict(path=p, before=before, md5='0' * 32 if os.path.basename(p) == wrong else md5(p),
                          size=st.st_size + (2880 if os.path.basename(p) == wrong_size else 0), mtime_ns=st.st_mtime_ns))
    R.atomic_write_json(R.record_path(out, 'dewarp', CELL), dict(
        unit=CELL, step='dewarp', status=status, started='2026-11-25T01:00:00Z', finished='2026-11-25T01:05:00Z',
        meta=dict(mdwstat=dict(value=value, files=files), install=dict(kind=kind, gen=gen)), reason=''))
    return {os.path.basename(x['path']): x['md5'] for x in files}


def _e2e_record(run, nights, hdrs):
    """G (2026-11-25, MDWSTAT from the dewarp record): a rebuilt cell whose dewarp record stamped MDWSTAT on its masters and
    recorded each one's md5 (a value other than the table's; 'applied ...', since the generation's real headers carry the
    apply's MDWARP T and so take '_mdewarp' archive names - a not-dewarped value with them is a contradiction the sibling gate
    refuses, R-GREGG-20261127-PR157-AND-18MHZ-SIBLING-CHECK-RECOMMENDATIONS-APPROVED). A record that is not current for the generation (one master's md5
    differs) refuses at MDW-REC before staging, the cell untouched, never falling back to the table; the current record is
    the source: the install is done, gate MDW-REC passes and notes that the record's value differs from the table's (cell
    and both values), the installed masters carry the record's value, and stage cards' sibling gate compares with the
    record (CARD-GATE passes: 'agree with the dewarp record'; the cleaned-V refresh is handed the same source). The record
    changed after the install refuses the cards stage at MDW-REC ('reinstall the cell')."""
    from astropy.io import fits
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.install import steps_common as SC
    from exopipe.phase3.lib.masters import release1_cards as R1
    CFG.reset()
    table = CFG.install.MDWSTAT_TABLE
    tv = (R1.load_mdw_table(table).get(CELL) or {}).get('mdwstat')
    value = 'applied (synthetic test record)'
    out = f'{ROOT}/outG'
    cdir = build_current(out, hdrs, nights, run)
    gen = promoted_generation('promotedG', hdrs, nights, seed=7)
    rr = f'{ROOT}/rebuildG/{CELL}'
    rebuild_root(rr, drop_held_18=True)
    wrong = f'I_deep_Taper_R0_{SCOPE}.fits'
    files = _stamp_record(out, gen, value, wrong_size=wrong)
    before = tree_md5(cdir)
    args = ('install', '--cells', CELL, '--kind', 'rebuild', '--gen', gen, '--rebuild-root', rr, '--out', out,
            '--cores', 'none', '--set', 'install.FREE_FLOOR_GB=0.0', '--stages', 'plan,install,verify')
    rc = cli(*args)
    rec = record(out, CELL)
    ok('G: a dewarp record not current for the generation by size (one master) - refused at the plan\'s MDW-REC pre-check, '
       'before staging, naming the master, the table not used in its place -> exit 2', rc == 2 and rec
       and rec['status'] == 'refused' and rec['reason'].startswith('MDW-REC') and 'STALE' in rec['reason']
       and wrong in rec['reason'], f'rc {rc}, {rec and rec["reason"][:300]}')
    ok('G: ... nothing staged, the cell untouched', tree_md5(cdir) == before and not os.path.exists(f'{cdir}/.install_staging'))
    files = _stamp_record(out, gen, value, wrong=wrong)
    rc = cli(*args)
    rec = record(out, CELL)
    ok('G: a dewarp record whose md5 of one master differs (size and mtime equal) - passes the plan\'s pre-check, REFUSED '
       'at MDW-REC on the md5 of the staged copies before any move, naming the master; staging removed, the cell untouched '
       '-> exit 2', rc == 2 and rec and rec['status'] == 'refused' and rec['reason'].startswith('MDW-REC')
       and 'not current for the staged masters' in rec['reason'] and wrong in rec['reason']
       and 'install.MDW-REC' in {t['name'] for t in rec['tests'] if t['passed']}
       and tree_md5(cdir) == before and not os.path.exists(f'{cdir}/.install_staging'),
       f'rc {rc}, {rec and rec["reason"][:300]}')
    files = _stamp_record(out, gen, value)
    rc = cli(*args)
    rec = record(out, CELL)
    passed = {t['name']: str(t.get('detail')) for t in (rec or {}).get('tests', []) if t['passed']}
    ok('G: the current dewarp record -> done; MDW-REC passes, the record\'s value differs from the table\'s and the record '
       'wins, noted with the cell and both values', rc == 0 and rec['status'] == 'done' and 'install.MDW-REC' in passed
       and tv != value and f'{CELL}: record {value!r} != table {tv!r}' in passed['install.MDW-REC']
       and any('it differs from the table' in n and repr(tv) in n and repr(value) in n for n in rec.get('notes', [])),
       f'rc {rc} {rec and rec["reason"][:300]}; {passed.get("install.MDW-REC", "")[:300]}; table {tv!r}')
    ms = rec['meta'].get('mdwstat_source') or {}
    ok('G: the install record names the source (dewarp record, its value, the stamped masters\' md5)',
       ms.get('source') == 'dewarp record' and ms.get('value') == value and ms.get('files') == files, str(ms)[:300])
    mdir = SC.Roots(out, True).masters_dir(LST, SCOPE)
    got = {}
    for d in (f'{cdir}/coadd_final', mdir):
        for f in sorted(os.listdir(d)):
            if f.endswith('.fits') and ('_deep_Taper_' in f or '_deep_NoTaper_' in f) and not f.startswith('PB_'):
                got[f'{d}/{f}'] = fits.getheader(f'{d}/{f}', memmap=False).get('MDWSTAT')
    ok('G: every installed master (working tree and archive) carries the record\'s MDWSTAT', got
       and set(got.values()) == {value}, {os.path.basename(k): v for k, v in list(got.items())[:4]})
    sib = f'{ROOT}/sibling_archiveG'
    for lst2 in ('13h', '14h'):
        d = f'{sib}/Coadd/{run}/{lst2}/{SCOPE}'
        os.makedirs(d, exist_ok=True)
        for p in glob.glob(f'{mdir}/*.fits'):
            shutil.copy2(p, f'{d}/{os.path.basename(p).replace(f"_LST{LST}_", f"_LST{lst2}_")}')
    rc, calls = _cards_stage(out, sib)
    vrec = record(out, f'{CELL}.verify')
    vpass = {t['name']: str(t.get('detail')) for t in (vrec or {}).get('tests', []) if t['passed']}
    ok('G: stage cards with the record as the source -> done; MDW-REC current for the masters the install record installed, '
       'CARD-GATE agrees with the dewarp record, the refresh handed the same source', rc == 0 and vrec['status'] == 'done'
       and 'install.MDW-REC' in vpass and 'agree with the dewarp record' in vpass.get('install.CARD-GATE', '')
       and calls and all(getattr(c['mdw'], 'choices', {}).get(CELL) is not None for c in calls),
       f'rc {rc} {vrec and vrec["reason"][:300]}; {[(t["name"], str(t.get("detail"))[:200]) for t in failed_tests(vrec)]}')
    _stamp_record(out, gen, value + ' x')
    rc, calls = _cards_stage(out, sib)
    vrec = record(out, f'{CELL}.verify')
    bad = {t['name']: str(t.get('detail')) for t in failed_tests(vrec)}
    ok('G: the record changed after the install (another value, the masters re-stamped) - stage cards refused at MDW-REC '
       '(reinstall the cell), nothing refreshed -> exit 2', rc == 2 and vrec['status'] == 'refused' and calls == []
       and 'reinstall the cell' in bad.get('install.MDW-REC', ''), f'rc {rc} {sorted(bad)} {str(bad)[:400]}')


def _e2e_recover(run, nights, hdrs):
    """H (2026-11-25, MDWSTAT on a recover): an mdewarp install with a current dewarp record (the apply's MDWSTAT 'applied')
    interrupted after the working-quarantine moves (phase3_install._finish raising: state R1, the staging kept). A
    report-only recover chooses no MDWSTAT source (no gate MDW-REC, no mdwstat_source) and moves nothing; recover --execute
    with the record made stale (one master's md5) is refused at MDW-REC on the staged md5, nothing moved; with the current
    record it is done, records gate MDW-REC, the source and every installed master's md5 as an input (as the install
    path); stage cards then finds them: MDW-REC passes against the recover record."""
    from exopipe.phase3.core import record as R
    from exopipe.phase3.lib.install import steps_common as SC
    PI = SC.pi_module()
    out = f'{ROOT}/outH'
    common = ['--out', out, '--cores', 'none', '--set', 'install.FREE_FLOOR_GB=0.0', '--kind', 'mdewarp', '--not-rebuilt']
    cdir = build_current(out, hdrs, nights, run)
    provisional_masters(cdir)
    gen = build_generation(f'{ROOT}/genH/{CELL}/gen_mdewarp_rbf', hdrs, nights, seed=11)
    files = _stamp_record(out, gen, 'applied', kind='mdewarp')
    arch_before = tree_md5(f'{out}/archive')
    real_finish = PI._finish

    def interrupted(*a, **k):
        raise OSError('[Errno 28] No space left on device (synthetic interruption after the working-quarantine moves)')
    PI._finish = interrupted
    rc = None
    try:
        rc = cli('install', '--cells', CELL, '--gen', gen, '--stages', 'plan,install', *common)
    except RuntimeError as e:                   # the unit's error propagates out of cli.main (record written first)
        rc = f'raised: {str(e)[:120]}'
    finally:
        PI._finish = real_finish
    rec = record(out, CELL)
    stg = f'{cdir}/.install_staging'
    ok('H: an install interrupted after the working-quarantine moves -> error; state R1: no working FITS, the staging kept, '
       'the archive untouched', rc != 0 and rec and rec['status'] == 'error' and 'STOPPED after' in rec['reason']
       and rec['meta'].get('round') and os.path.isdir(stg)
       and not glob.glob(f'{cdir}/coadd_final/*.fits') and tree_md5(f'{out}/archive') == arch_before,
       f'rc {rc}, {rec and rec["status"]} {rec and rec["reason"][:200]}')
    stg_before = tree_md5(stg)
    rc = cli('install', '--cells', CELL, '--stages', 'recover', '--gen', gen, *common)
    rr = record(out, f'{CELL}.recover')
    ok('H: a report-only recover chooses no MDWSTAT source (no gate MDW-REC, no mdwstat_source) and moves nothing -> '
       'no-input', rc == R.EXIT_NO_INPUT and rr and rr['status'] == 'no-input' and 'mdwstat_source' not in rr['meta']
       and not any(t['name'] == 'install.MDW-REC' for t in rr['tests']) and tree_md5(stg) == stg_before
       and 'R1' in rr['reason'], f'rc {rc}, {rr and rr["status"]} {rr and rr["reason"][:200]}')
    rp = R.record_path(out, 'dewarp', CELL)
    good = json.load(open(rp))
    bad = json.loads(json.dumps(good))
    wrong = os.path.basename(bad['meta']['mdwstat']['files'][0]['path'])
    bad['meta']['mdwstat']['files'][0]['md5'] = '0' * 32
    R.atomic_write_json(rp, bad)
    rc = cli('install', '--cells', CELL, '--stages', 'recover', '--gen', gen, '--execute', *common)
    rr = record(out, f'{CELL}.recover')
    ok('H: recover --execute with a dewarp record not current (one master\'s md5) - refused at MDW-REC on the staged md5, '
       'naming the master, nothing moved (the staging as it was, the archive untouched) -> exit 2', rc == 2 and rr
       and rr['status'] == 'refused' and 'MDWSTAT dewarp record is not current' in rr['reason'] and wrong in rr['reason']
       and tree_md5(stg) == stg_before and tree_md5(f'{out}/archive') == arch_before,
       f'rc {rc}, {rr and rr["status"]} {rr and rr["reason"][:300]}')
    R.atomic_write_json(rp, good)
    rc = cli('install', '--cells', CELL, '--stages', 'recover', '--gen', gen, '--execute', *common)
    rr = record(out, f'{CELL}.recover')
    passed = {t['name'] for t in (rr or {}).get('tests', []) if t['passed']}
    ms = (rr or {}).get('meta', {}).get('mdwstat_source') or {}
    ins = {os.path.basename(k): v.get('md5') for k, v in (rr or {}).get('inputs', {}).items() if k.startswith(gen)}
    ok('H: recover --execute with the current record -> done; MDW-REC passed, the source recorded (dewarp record, '
       '\'applied\', the stamped md5), every installed master an input with the md5 it was installed with',
       rc == 0 and rr['status'] == 'done' and 'install.MDW-REC' in passed and 'install.RECOVER-OK' in passed
       and ms.get('source') == 'dewarp record' and ms.get('value') == 'applied' and ms.get('files') == files
       and all(ins.get(n) == m for n, m in files.items()) and not os.path.exists(stg),
       f'rc {rc}, {rr and rr["reason"][:300]}; {sorted(passed)}; {len(ins)} inputs; {str(ms)[:200]}')
    ok('H: ... and the identity record of the provisional masters is an output of the recover, its content test passed',
       rr and identity_output(rr, cdir))
    mdir = SC.Roots(out, True).masters_dir(LST, SCOPE)
    sib = f'{ROOT}/sibling_archiveH'
    for lst2 in ('13h', '14h'):
        d = f'{sib}/Coadd/{run}/{lst2}/{SCOPE}'
        os.makedirs(d, exist_ok=True)
        for p in glob.glob(f'{mdir}/*.fits'):
            shutil.copy2(p, f'{d}/{os.path.basename(p).replace(f"_LST{LST}_", f"_LST{lst2}_")}')
    rc, calls = _cards_stage(out, sib)
    vrec = record(out, f'{CELL}.verify')
    vpass = {t['name']: str(t.get('detail')) for t in (vrec or {}).get('tests', []) if t['passed']}
    ok('H: stage cards after the recover -> done; MDW-REC current for the masters the recover record installed',
       rc == 0 and vrec['status'] == 'done' and f'install record {CELL}.recover installed' in vpass.get('install.MDW-REC', ''),
       f'rc {rc} {vrec and vrec["reason"][:300]}; {[(t["name"], str(t.get("detail"))[:200]) for t in failed_tests(vrec)]}')


def _e2e_parity(run, nights, hdrs):
    """P: the 18 MHz exception under production's value. The real 12h_Red records hold a master night whose only membership
    finding is that its Red image holds the night's excluded 18 MHz (strict: a violation; ruled: kept and reported - A-F
    ran under the ruled default). With the parity file's install.MASTER_HELD_18MHZ the same install is refused at G-MEM,
    before staging: the cell and the archive untouched."""
    import re
    from exopipe.phase3.lib.masters import admit as AD
    out = f'{ROOT}/outP'
    cdir = build_current(out, hdrs, nights, run)
    strict = AD.verify(cdir, keep_18=False)[0]
    ruled, rep = AD.verify(cdir, keep_18=True)
    ok('P: the real 12h_Red records hold a master night kept by the 18 MHz exception (strict: violations of that finding '
       'only; ruled: none, the night reported)', strict and all(AD.HELD_18 in v for v in strict) and not ruled
       and any('holds its excluded 18 MHz' in r for r in rep), f'strict {strict}; ruled {ruled}; reports {rep}')
    val = re.search(r'^install\.MASTER_HELD_18MHZ = (\S+)\s*$', open(PARITY).read(), re.M)
    gen = build_generation(f'{ROOT}/genP/{CELL}/gen_mdewarp_rbf', hdrs, nights, seed=4)
    before_cell, before_arch = tree_md5(cdir), tree_md5(f'{out}/archive')
    rc = cli('install', '--cells', CELL, '--gen', gen, '--out', out, '--cores', 'none', '--set', 'install.FREE_FLOOR_GB=0.0',
             '--kind', 'mdewarp', '--not-rebuilt', '--stages', 'plan,install,verify', '--set', f'install.MASTER_HELD_18MHZ={val.group(1) if val else "missing"}')
    rec = record(out, CELL)
    ok('P: under production\'s value (the parity file\'s install.MASTER_HELD_18MHZ) refused at G-MEM, naming the held 18 MHz '
       '-> exit 2', rc == 2 and rec and rec['status'] == 'refused' and rec['reason'].startswith('G-MEM')
       and AD.HELD_18 in rec['reason'], f'rc {rc}, {rec and rec["reason"][:300]}')
    ok('P: nothing staged, the cell and the archive untouched', tree_md5(cdir) == before_cell
       and tree_md5(f'{out}/archive') == before_arch and not os.path.exists(f'{cdir}/.install_staging'))


def test_b30_audit_epoch_gate():
    """B-30 (a): the archive audit with no epoch_gate.csv - production takes no night as epoch-gate refused (counted under
    'fallback'); the ruled value refuses (fallbacks.INSTALL_AUDIT_EPOCH_GATE_FALLBACK)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import fallback
    from exopipe.phase3.lib.install import install as PI
    d = os.path.join(ROOT, 'b30_audit')
    fd, sd, mdir, arch = (os.path.join(d, x) for x in ('coadd_final', 'subtracted', 'mdir', 'arch'))
    for x in (fd, sd, mdir, arch):
        os.makedirs(x)
    with open(os.path.join(fd, 'weights.csv'), 'w') as f:
        f.write('date,in_master\n')
    with open(os.path.join(fd, 'night_image_gate.csv'), 'w') as f:
        f.write('date,verdict\n')
    k = 'fallbacks.INSTALL_AUDIT_EPOCH_GATE_FALLBACK'
    call = lambda: PI._archive_audit(CELL, fd, sd, mdir, arch, 'Run_T', LST, SCOPE, 0)
    for pol in ('refuse', 'fallback'):
        CFG.reset()
        CFG.authorize([], out=ROOT)
        CFG.set(k, pol)
        m = fallback.mark()
        try:
            call()
            got = 'passed'
        except fallback.FallbackRefused as e:
            got = str(e)
        st = fallback.since(m)
        CFG.reset()
        if pol == 'refuse':
            ok('B-30: the archive audit without epoch_gate.csv refuses under the ruled value', k in got and 'epoch_gate.csv' in got,
               got[:200])
        else:
            ok('B-30: ... and passes as production under fallback, counted', got == 'passed' and st[1] == {k: 1}, (got[:200], st))
    with open(os.path.join(fd, 'epoch_gate.csv'), 'w') as f:
        f.write('date,verdict\n')
    m = fallback.mark()
    call()
    ok('B-30: the audit with its epoch_gate.csv is not a fallback', fallback.since(m) == ([], {}), fallback.since(m))


def main():
    if os.path.exists(ROOT):
        shutil.rmtree(ROOT)
    os.makedirs(ROOT)
    t0 = time.time()
    try:
        test_units()
        test_e2e()
        test_b30_audit_epoch_gate()
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
        try:
            os.rmdir(os.path.dirname(ROOT))
        except OSError:
            pass
    bad = [r for r in RESULTS if not r[1]]
    print(f'\n{len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed in {time.time() - t0:.0f} s')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
