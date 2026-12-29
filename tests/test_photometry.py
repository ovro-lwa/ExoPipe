"""Standing test of `exopipe3 photometry` (plain asserts, no pytest):

    NUMPY_MADVISE_HUGEPAGE=0 EXOPIPE3_SITE=/lustre/gh/main/exopipe_ops/exopipe3_site.py \\
        nice -n 10 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_photometry.py

Synthetic data in a fresh directory under /tmp/exopipe3_tests_photometry/ (removed at the end). Production code and
products are only READ.

- mirrors: every MIRROR value of the config equals the in-place engine's literal (ast / source text of
  deep_forced_phot.py, deep_forced_frames.py, deep_forced_eval.py, deep_forced_radio.py, snapshot_forced_phot.py,
  snapshot_forced_eval.py, gate_inputs.py, phase3_snapshot_cutouts.py, phase3_snapshot_astro.py, phase3_tier_rules.py);
  the product formats the content tests read (forced, radio, entry, blank, admission columns) = the engine's header rows;
  the in-place fitter's GAUSS_SNR / RADIO_SNR_FLOOR / deep K = config fitting.
- ports: the content tests' own measurement code equals the production functions (deep_forced_phot.measure and
  snapshot_forced_phot.measure, extracted from the engine source and run here); the zone recomputation (Z1) equals
  test_snapshot_forced_reserve.zones_cell on real cells (read only).
- gates: PHOT-ENV, PHOT-SUBLST-NO-ENGINE, PHOT-FULL, PHOT-SAMPLE-PIN, protected-key overrides, F-SRCRUN, F-PARENTDIR,
  F-NOFRAMES (exit 3) vs F-PARENTS (exit 2) when the frame-list engine writes no row, stage-name errors.
- deep end to end (FAKE frames and measure engines reached through the step's engine seam - the fake measure engine
  computes values with the production measure function on synthetic frames - and the REAL deep_forced_eval.py in place):
  frames -> stage (not needed) -> measure (2 of 4 shards own cells) -> evaluate in ONE invocation, every content test
  passes; the per-hour form (--epochs: the frames of the hour's PUBLISHED attempts through a replaced resolver, a night
  only the attempts hold, an unsettled attempt refused F-PUBLISHED; Stokes V noise gate over the full night list as an item
  refusal; every (cell, Stokes) of the hour in hour_account.csv with its state, a cell refused upstream or MISSING refused by
  name, exit 2; --resume after the hour changed - a new or superseding attempt, a new parent catalogue, another selection,
  one cell fewer - lists and measures the hour as it is now, no cell in two tables, no old shard overwritten by another
  cell's; another night on the same --out refused, M-STRAY); M-CHAIN (frame
  list changed, a staged list of another frame list ignored, a missing shard record, stray forced / blank files);
  --resume (skipped in a clean tree; a record of a dirty tree is never resumed).
- snapshot end to end (REAL snapshot_forced_phot.py and snapshot_forced_eval.py in place under the site py36 interpreter)
  on synthetic cutouts of real current targets (cell 18h_2025-04-13, which has no search outputs): measure -> evaluate
  sb + wb -> zone flags, every content test passes; SM-NOCUT (exit 3), SM-SUBSET, SM-STALE (--fresh moves the stale file
  to a quarantine directory with a sha256 manifest, nothing deleted), SE-LISTED, SE-DONE, SE-NONE; --resume;
  --refused-cells wb=<the 2026-10-07 production list> passed to the engine as written (refused_cells.csv byte-identical to
  production's) and a list omitting a pinned cell refused; --survey-cells as a recorded config override, refused (RULED)
  into the production root.
- dry runs: the multi-stage dry run plans evaluate from the measure stage of the same invocation (no 'WOULD REFUSE
  M-CHAIN'); evaluate alone refuses (exit 2); nothing written; one dry run on a real deep cell (where /data07 is readable)
  and on the real snapshot cell 18h_2025-04-11 (widebands).
- negative: each content test of each product class fails on a corrupted copy (E4_plot is a display product that never
  gates: no negative).
- real products (read only): the SERVED stage-1 npz and manifest of 18h_2025-04-11 (generation 6 since 2026-11-27), the
  2026-10-07 wideband evaluation (grid, rows, stage 1 on 3 cells; V1 / Z1 reported), the served evaluations
  forced_snapshot.EVAL_SB / EVAL_WB (every test, 3 cells) and zone flags, the pinned refused cells on the served stage 1, the 2026-10-07 zone-flag file, the 2026-10-07 per-kind refused-cell lists (= the step's), the deep run3 frame
  list and stage list where readable (pre-PB-step-2: FL3 fails as expected).
- served generation (read only): every served snapshot forced page was built on photometry.CUTOUT_ROOTS['snapshot'] and
  <OUT_ROOT[snapshot]>/STAGE1_DIR (its FT-START record), forced_snapshot names the same, the served stage 1 and tier forced
  manifests measured those cutouts, the tier / planets pages read photometry.TIER_FORCED_ROOTS; falsified with generation 4.
- cutouts: mirrors of the regeneration engines, the tier tools and the regeneration content test; ports (the writer's
  J-tag naming, one frame per integration, the tool's box, rrms); identity on synthetic cubes (subband: shifted plane and a
  5-sigma source fail; wideband: the weights' '%.6g' rounding passes the exact bound 5e-6 x (A + |S|), fails without it and
  with the stack-magnitude bound); one file per key (stale time stamp, orphan; CM2); the snapshot cutouts stage end to end
  through a FAKE engine running the REAL writer on synthetic consolidated cubes (done, manifest, --resume, in-place re-run,
  C-STALE and --fresh quarantine, C-IDENTITY before placement, C-FLUXSCALE before the engine and again before placement,
  C-GENCHECK before placement, the flux-scale record placed with the cutouts, C-EXCLUDED, C-CELLS, C-ROOT); ad hoc targets on
  a subband through the stamp engine's seam (a FAKE stamp engine running the REAL writer: its arguments, identity, the parity
  reports and reference inputs recorded; its exclusion, its refusal, a missing parity report; no --targets keeps the
  regeneration engine); the deep and 10-minute tier
  cutouts (the REAL tool's cell_job on synthetic residuals) and cutmeasure (the REAL tier forced tool) end to end, a named
  sample subset and an ad-hoc tag (ADHOC, measured since 2026-11-20); ad-hoc
  target lists (the REAL stage 1 on ADHOC cutouts; PHOT-ADHOC gates); stage selection (cutouts only when named; sub-LST).
- the review's findings (refactor_reviews_20261103/P_photometry_review.md): F1 one cutout root for the search, archive and
  photometry (no config key names a retired root); F2 the content tests on the STAGED products (its reproductions: CM1, TN1
  made to fail) and the placement transaction (replaced files quarantined, a failure after placement undone); F3 an engine
  refusal or crash is its unit's, the next unit runs (fake engine and the REAL engine on duplicate-run cubes); F4 the served
  roots only --in-place with the measurement chained, sub-LST stages named; F5 C-HOST / C-CELLS; F7 the served-generation
  check where /data07 is not mounted; F8 a unit that writes nothing and the root's leftovers; F9 one ad-hoc gate entry per
  root; F10 / F11 the ad-hoc gates (a root inside a served one, a row without a name).
- the fix verification's findings (P_photometry_fix_verification.md): N1 an --in-place snapshot regeneration covers whole cells
  (the verifier's band-subset reproduction refused before anything is placed; a whole cell placed and its served stage 1
  re-measured in one run); N2 a SIGTERM sent to a step mid-placement is undone as Ctrl-C is (a child process, signalled from
  this one: the root byte-identical).
"""
import ast
import contextlib
import csv
import glob
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

import numpy as np                                    # noqa: E402
import warnings                                       # noqa: E402
from astropy.wcs import FITSFixedWarning              # noqa: E402

warnings.simplefilter('ignore', FITSFixedWarning)     # synthetic frames carry DATE-OBS only (astropy fills MJD-OBS)

from exopipe.phase3 import cli                        # noqa: E402
from exopipe.phase3.config import CFG                 # noqa: E402
from exopipe.phase3.core import env, record, validate  # noqa: E402

env.legacy()
from exopipe.phase3.lib.catalog import deep_omission             # noqa: E402
from exopipe.phase3.lib.photometry import hour_account as HA     # noqa: E402
from exopipe.phase3.lib.photometry import steps_common as K      # noqa: E402
from exopipe.phase3.lib.photometry import steps_deep as KD       # noqa: E402
from exopipe.phase3.lib.photometry import steps_snapshot as KS   # noqa: E402
from exopipe.phase3.lib.photometry import tests as T             # noqa: E402

BASE = '/tmp/exopipe3_tests_photometry'
os.makedirs(BASE, exist_ok=True)
TMP = tempfile.mkdtemp(prefix='run_', dir=BASE)
OPS = '/lustre/gh/main/exopipe_ops'
CLV = '/lustre/gh/main/clv15'
REAL_SNAP_CELL = '18h_2025-04-11'
SYN_SNAP_CELL = '18h_2025-04-13'           # no search output, no exclusion, no tier-3 pin row (checked below)
REAL_STAGE1 = os.path.join(CFG.photometry.OUT_ROOT['snapshot'], CFG.photometry.STAGE1_DIR)   # the served generation's
S1 = CFG.photometry.STAGE1_DIR
T0 = time.time()
RESULTS = []
for _k in list(os.environ):                 # PHOT-ENV: the caller environment must not carry engine switches
    if _k.startswith(tuple(CFG.photometry.ENV_FORBIDDEN_PREFIXES)):
        del os.environ[_k]


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond)))
    print(f"{'ok  ' if cond else 'FAIL'} {name}" + (f'  [{str(detail)[-1500:]}]' if detail and not cond else ''), flush=True)
    assert cond, f'{name}: {detail}'


def step(argv, quiet=True):
    """`exopipe3 <argv>` in this process; returns (rc, stdout+stderr)."""
    CFG.reset()
    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        rc = cli.main(list(argv))
    txt = buf.getvalue()
    if not quiet:
        print(txt)
    return rc, txt


def records(out):
    d = os.path.join(out, '_records', 'photometry')
    return {f[:-5]: json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith('.json')} \
        if os.path.isdir(d) else {}


@contextlib.contextmanager
def patched(obj, **kw):
    # the raw attribute (a config.Derived key's descriptor, not its value), so the restore puts back what was there
    old = {k: vars(obj)[k] if k in vars(obj) else getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def syn_samples():
    """The configuration the synthetic snapshot cell is measured and evaluated under: photometry.SAMPLES_MEASURED['snapshot']
    = HWJ and 10 pc, the samples of its cutout templates (pick_templates: HWJ and 10 pc only). V2 expects the samples of the
    evaluation's generation (its stage 1 stage1_gen5 in syn_world: HWJ and 10 pc); as gen6 it refuses, naming the four LPT
    classes (test_snapshot_e2e checks both)."""
    return patched(CFG.photometry, SAMPLES_MEASURED=dict(CFG.photometry.SAMPLES_MEASURED, snapshot=('HWJ', '10pc')))


@contextlib.contextmanager
def syn_world():
    """The synthetic snapshot cell's world (test_snapshot_e2e, test_negative): a generation without LPT, so generation 5's stage
    1 name (photometry.STAGE1_DIR and this module's S1 = stage1_gen5) - V2 reads an evaluation's generation from its stage 1's
    name (tests.eval_generation), and as the served generation 6 (stage1_gen6) it expects the four LPT classes the templates
    cannot give. Undone after."""
    global S1
    old = S1
    S1 = 'stage1_gen5'
    try:
        with patched(CFG.photometry, STAGE1_DIR=S1):
            yield
    finally:
        S1 = old


def v2_lpt_only(detail):
    """V2's detail names exactly the four LPT classes as missing and nothing else (an evaluation without LPT read as
    generation 6: the engine records no dropped class)."""
    d = str(detail)
    return d.count('no row of ') == 4 and d.count('no row of LPT/') == 4 and ' rows of ' not in d and 'a row of' not in d


def run_tests(cls, path, **ctx):
    T._CACHE.clear()
    return {r['name'].split('.', 1)[1]: r for r in validate.run(cls, path, **ctx)}


def all_pass(cls, path, **ctx):
    res = run_tests(cls, path, **ctx)
    bad = {k: r['detail'] for k, r in res.items() if not r['passed']}
    return not bad, bad


# ---------------------------------------------------------------------------------------------------------------------
# engine seam: the step resolves each in-place engine through steps_common.engine; the test maps some keys to fakes
# ---------------------------------------------------------------------------------------------------------------------

REAL_ENGINE = K.engine
FAKES = {}
K.engine = lambda key: FAKES.get(key) or REAL_ENGINE(key)
FAKE_DIR = os.path.join(TMP, 'fake_engines')
os.makedirs(FAKE_DIR)
PARAMS = os.path.join(FAKE_DIR, 'fake_params.json')

FAKE_FRAMES = r'''#!/usr/bin/env python3
"""FAKE deep_forced_frames.py for tests/test_photometry.py: the production logic (deep_forced_frames.py:17-61) over the
test's cell roots (fake_params.json) instead of the pinned roots.csv; parents = presence of the catalogue + .gen.json."""
import csv, glob, json, os, re, sys
from astropy.io import fits
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fake_params.json')))
OUT = sys.argv[1]; ONLY = set(sys.argv[2:])
U = os.environ.get('DEEP_FORCED_SRC_RUN') or sys.exit('REFUSED: set DEEP_FORCED_SRC_RUN=<the searched deep run dir>')
PAR = os.environ['P3_PARENT_DIR']
rx = re.compile(r'^(\d{4}-\d\d-\d\d)_([IV])_redo_resid_(\w+)\.fits$')
rows, refused = [], []
for cell in sorted(P['roots']):
    if ONLY and cell not in ONLY:
        continue
    lst, band = cell.split('_', 1)
    cf = '%s/%s/coadd_final' % (P['roots'][cell], cell)
    pb, wt = '%s/PB_deep_%s.fits' % (cf, band), '%s/weights.csv' % cf
    par = '%s/master_R075_%s_%s.gaul.csv' % (PAR, lst, band)
    if not (os.path.exists(par) and os.path.exists(par + '.gen.json')):
        refused.append((cell, 'parents: %s %s: no Robust -0.75 parent catalogue at %s - REFUSING' % (lst, band, par))); continue
    if not os.path.exists(pb):
        refused.append((cell, 'no PB_deep map')); continue
    n0 = len(rows)
    for S, sub in (('I', 'iresid'), ('V', 'vresid')):
        for p in sorted(glob.glob('%s/%s/%s/*_%s_redo_resid_%s.fits' % (U, sub, cell, S, band))):
            m = rx.match(os.path.basename(p))
            if not m:
                continue
            rp = os.path.realpath(p)
            tn = str(fits.getheader(rp).get('THERMNOI') or '') if S == 'V' else ''
            pbS = pb if S == 'V' else pb.replace('PB_deep_%s.fits' % band, 'PB_deep_R075_%s.fits' % band)
            if not os.path.exists(pbS):
                refused.append((cell, 'no %s map' % os.path.basename(pbS))); continue
            rows.append(dict(lst=lst, band=band, date=m.group(1), stokes=S, path=rp, pb_path=pbS, parent_path=par,
                             weights_path=wt if os.path.exists(wt) else '', thermnoi=tn))
    if len(rows) == n0:
        refused.append((cell, 'no search frames'))
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('%d frames -> %s' % (len(rows), OUT))
for c, why in refused:
    print('  REFUSED %s: %s' % (c, why), file=sys.stderr)
'''

FAKE_MEASURE = r'''#!/usr/bin/env python3
"""FAKE deep_forced_phot.py for tests/test_photometry.py: the production file layout (deep_forced_phot.py:197-333) with the
PRODUCTION measure() function (extracted from the engine source) on synthetic frames and the engine's own lines of the elevation
limit and of the twilight refusal (those wraps/deep_phot_elevation.py replaces; no Sun here: the engine itself admits); targets, refusals and exclusions from fake_params.json; flags constant; radio positions 'template' at |S/N| >= 4."""
import ast, csv, gzip, json, math, os, sys
import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fake_params.json')))
ns = {'np': np, 'map_coordinates': map_coordinates}
for node in ast.parse(open(P['deep_phot_engine']).read()).body:
    if isinstance(node, ast.FunctionDef) and node.name == 'measure':
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'deep_forced_phot.measure', 'exec'), ns)
measure = ns['measure']
LATD, LOND = 37.2398, -118.2817; LAT = math.radians(LATD)
MIN_EL = {'I': 20.0, 'V': 19.5}


def elev(ra, dec, lst):
    ha = np.radians(lst - np.asarray(ra)); d = np.radians(np.asarray(dec))
    return np.degrees(np.arcsin(np.sin(d) * math.sin(LAT) + np.cos(d) * math.cos(LAT) * np.cos(ha)))


def day_verdict(h):
    el = np.array([-90.0])
    if el.max() > 0:
        return f'twilight in a solar-audit QUARANTINE band (Sun to {el.max():.1f} deg)'
    return ''


T_ra, T_dec = (np.array([t[i] for t in P['targets']]) for i in (2, 3))
FRAMES, SHARD, NSH, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
os.makedirs(OUT, exist_ok=True)
frames = list(csv.DictReader(open(FRAMES)))
cells = sorted({(r['lst'], r['band']) for r in frames})
mycells = [c for i, c in enumerate(cells) if i % NSH == SHARD]
FO = gzip.open('%s/forced_%03d.csv.gz' % (OUT, SHARD), 'wt', newline=''); W = csv.writer(FO); W.writerow(P['columns'])
BO = open('%s/blank_%03d.csv' % (OUT, SHARD), 'w', newline=''); BW = csv.writer(BO)
BW.writerow(['lst', 'band', 'date', 'stokes', 'n', 'ge3', 'ge4', 'ge5', 'ge6', 'ge7'])
FA = open('%s/frames_%03d.csv' % (OUT, SHARD), 'w', newline=''); FW = csv.writer(FA)
FW.writerow(['lst', 'band', 'date', 'stokes', 'path', 'admitted', 'reason', 'n_targets', 'n_controls'])
rng = np.random.default_rng(20260928 + SHARD)
NR = len(P['radio_columns'])
def load(p):
    with fits.open(p, memmap=False) as h:
        return np.squeeze(h[0].data).astype(np.float64), WCS(h[0].header).celestial, h[0].header
for (lst, band) in mycells:
    cf = [r for r in frames if (r['lst'], r['band']) == (lst, band)]
    PBM = {S: load(next(r['pb_path'] for r in cf if r['stokes'] == S))[:2] for S in sorted({r['stokes'] for r in cf})}
    tn = {r['date']: float(r['thermnoi']) for r in cf if r['stokes'] == 'V' and r['thermnoi'] not in ('', '0', '0.0')}
    badV = {d_ for d_, v in tn.items() if len(tn) >= 5 and v > 3 * float(np.median(list(tn.values())))}
    for r in cf:
        S, date, path = r['stokes'], r['date'], r['path']
        why = ('excluded epoch (data_decisions)' if '%s_%s_%s' % (lst, band, date) in P['excluded'] else
               '3x per-Stokes noise gate' if (S == 'V' and date in badV) else '')
        d, w, h = load(path)
        why = why or ('DATE-OBS' in h and day_verdict(h))
        if why:
            FW.writerow([lst, band, date, S, path, 0, why, 0, 0]); continue
        bmaj = float(h['BMAJ']); mjd = float(h['MJD-MID'])
        lstd = Time(mjd, format='mjd', scale='utc').sidereal_time('apparent', longitude=LOND * u.deg).deg
        nt = nc = 0
        el = elev(T_ra, T_dec, lstd); vis = np.where(el >= MIN_EL[S])[0]
        for ti in vis:
            tag, nm, ra, dec = P['targets'][ti]
            m = measure(d, w, np.array([ra]), np.array([dec]))[0]
            if not (np.isfinite(m[0]) and m[1] > 0):
                continue
            pbv = measure(*PBM[S], np.array([ra]), np.array([dec]))[0, 0]
            snr = m[0] / m[1]
            rp = (['template', '%.5f' % ra, '%.5f' % dec, '60.0', '40.0', '10.0', '50.0', '30.0', '20.0', '%.2f' % snr,
                   '0.10', 'template fit (fake engine)'] if abs(snr) >= 4.0 else [''] * NR)
            W.writerow([tag, nm, lst, band, date, S, 'target', '', '%.5f' % ra, '%.5f' % dec, '%.6f' % mjd, '%.2f' % el[ti],
                        '%.5g' % m[0], '%.5g' % m[1], '%.3f' % snr, '%.4f' % pbv,
                        '%.5g' % (m[0] / pbv) if pbv > 0.1 else '', 0, '', '', '50.00', '90.00', '90.00', '',
                        '', '', '', '', '', '', '', '%.3f' % (snr + 5), '%.3f' % (snr + 10), '0.1', '%.5f' % bmaj, 0]
                       + rp + ['%.5f' % ra, '%.5f' % dec])
            nt += 1
            th = np.radians(np.arange(12) * 30.0); rdeg = 4.0 * bmaj
            cdec = dec + rdeg * np.sin(th); cra = (ra + rdeg * np.cos(th) / max(math.cos(math.radians(dec)), 0.05)) % 360
            keep = np.ones(12, bool) \
                & (elev(cra, cdec, lstd) >= MIN_EL[S])
            for c, (vv, rr) in enumerate(measure(d, w, cra, cdec)):
                if keep[c] and np.isfinite(vv) and rr > 0:
                    W.writerow([tag, nm, lst, band, date, S, 'control', c, '%.5f' % cra[c], '%.5f' % cdec[c],
                                '%.6f' % mjd, '', '%.5g' % vv, '%.5g' % rr, '%.3f' % (vv / rr), '', '', 0, '', '']
                               + [''] * 4 + [''] * 7 + ['', '', '', '', 0] + [''] * NR + ['%.5f' % ra, '%.5f' % dec])
                    nc += 1
        ny, nx = d.shape; ys, xs = rng.integers(30, ny - 30, 800), rng.integers(30, nx - 30, 800)
        sky = w.pixel_to_world_values(xs, ys); bra, bdec = np.asarray(sky[0]) % 360, np.asarray(sky[1])
        good = np.isfinite(bra) & (elev(bra, bdec, lstd) >= MIN_EL[S]) & np.isfinite(bdec)
        sel = np.where(good)[0][:200]
        mb = measure(d, w, bra[sel], bdec[sel]); sn = np.abs(mb[:, 0] / mb[:, 1]); sn = sn[np.isfinite(sn)]
        BW.writerow([lst, band, date, S, len(sn)] + [int((sn >= t).sum()) for t in (3, 4, 5, 6, 7)])
        FW.writerow([lst, band, date, S, path, 1, '', nt, nc])
FO.close(); BO.close(); FA.close()
print('DEEP-FORCED shard %d/%d: %d cells done -> %s' % (SHARD, NSH, len(mycells), OUT), flush=True)
'''


# ---------------------------------------------------------------------------------------------------------------------
# synthetic deep data
# ---------------------------------------------------------------------------------------------------------------------

DEEP = os.path.join(TMP, 'deep')
SRC = os.path.join(DEEP, 'transients', 'Run_T')
COADD = os.path.join(DEEP, 'coadd')
PARENTS = os.path.join(DEEP, 'parents')
RA0, DEC0 = 154.25, 49.8                 # frame centre (LST 10h), between the two real list targets below
NPIX, CD, BMAJ = 200, 0.05, 0.3           # pixels, deg/pixel, deg
MJD0 = 51544.478                          # MJD-MID of the first night: LST 10.4 h at OVRO, both targets above 30 deg
DATES = ['2099-01-0%d' % i for i in range(1, 6)]
# REAL list entries (the 10 pc list prints 9 decimals: T4 must re-measure at the exact list position, not the row's 5)
DEEP_TARGETS = [('HWJ', 'HAT-P-22', 155.6815, 50.1287), ('10pc', 'Gaia DR3 823773494718931968', 152.8271039, 49.45058383)]
# the synthetic list entries are the only targets the fake engine measures: T8 compares each table with the lists
REAL_LIST_POSITIONS = T._list_positions
T._list_positions = lambda: {(tag, nm): [(ra, dec)] for tag, nm, ra, dec in DEEP_TARGETS}
SEARCH_SITE = os.path.join(DEEP, 'search_site')    # the deep search's unit records the hour account reads (never the real ones)
deep_omission.search_roots = lambda *a, **k: [SEARCH_SITE]
NOISY_V_DATE = DATES[4]                   # its THERMNOI is 10x the others: the Stokes V 3x noise gate refuses it
ROOTS = {'10h_46MHz': COADD, '10h_Green': COADD, '10h_Blue': COADD, '10h_82MHz': COADD}


def wcs_header(n=NPIX, cd=CD, ra=RA0, dec=DEC0):
    from astropy.io import fits
    h = fits.Header()
    h['CTYPE1'], h['CTYPE2'] = 'RA---SIN', 'DEC--SIN'
    h['CRVAL1'], h['CRVAL2'] = ra, dec
    h['CRPIX1'], h['CRPIX2'] = n / 2.0 + 0.5, n / 2.0 + 0.5
    h['CDELT1'], h['CDELT2'] = -cd, cd
    h['CUNIT1'], h['CUNIT2'] = 'deg', 'deg'
    return h


def pb_header(band, S, lst='10h', robust=None):
    """The cards by which T7 identifies a deep beam map, as masters writes them: the hour's own center (LST + 0.5 h), the
    robust weighting, the window, the band and LST in PRODNAME."""
    h = wcs_header(ra=(int(lst[:2]) + 0.5) * 15.0)
    h['PBROBUST'], h['PBWINDOW'] = robust or T.PB_MAP_ROBUST[S], T.PB_MAP_WINDOW
    h['PRODNAME'] = '%s_I_deep_Taper_Robust%+.2f_shflux_dewarped_aligned_coadd_LST%s_20990101-20990105_N005.fits' % (
        band, float(h['PBROBUST']), lst)
    return h


def make_deep(excluded):
    """Two cells with 5 nights x I,V; 10h_Blue has frames but no parent catalogue; 10h_82MHz has a parent but no frame;
    the HWJ target carries a 10-sigma source in Stokes I; one excluded (lst, band, date) of data_decisions adds a frame."""
    from astropy.io import fits
    from astropy.wcs import WCS
    rng = np.random.default_rng(7)
    w = WCS(wcs_header()).celestial
    yy, xx = np.mgrid[0:NPIX, 0:NPIX]
    for cell in sorted(ROOTS):
        lst, band = cell.split('_', 1)
        cf = os.path.join(COADD, cell, 'coadd_final')
        os.makedirs(cf)
        # one beam map per Stokes, 0.03 apart as the real ones are (at most 0.029 at the targets of 10h 2026-12-12)
        for S, level in (('V', 0.83), ('I', 0.80)):
            pb = np.full((NPIX, NPIX), level, np.float32)
            pb[:, 142:] = level - 0.75            # the 10 pc target sits where PB <= 0.1: flux_pbcorr blank there
            fits.writeto(os.path.join(cf, CFG.photometry_frames.PB_NAME[S].format(band=band)), pb, pb_header(band, S),
                         overwrite=True)
        master = rng.normal(0, 0.01, (NPIX, NPIX)).astype(np.float32)
        mp = os.path.join(cf, 'I_deep_Taper_R075_%s.fits' % band)
        fits.writeto(mp, master, wcs_header(), overwrite=True)
        with open(os.path.join(cf, 'weights.csv'), 'w') as f:
            f.write('date,qa3_rms_mjy,in_master\n' + ''.join('%s,10.0,0\n' % d for d in DATES))
        if cell != '10h_Blue':
            os.makedirs(PARENTS, exist_ok=True)
            pp = os.path.join(PARENTS, 'master_R075_%s_%s.gaul.csv' % (lst, band))
            with open(pp, 'w') as f:
                f.write('# Gaul_id, Island_id, Source_id, Wave_id, RA, E_RA, DEC, E_DEC, Total_flux, E_Total_flux, Peak_flux\n')
                f.write('0, 0, 0, 0, %.5f, 0.0, %.5f, 0.0, 2.0, 0.1, 1.5\n' % (RA0 + 4.0, DEC0 - 3.0))
            d32 = np.squeeze(fits.getdata(mp)).astype(np.float32)
            json.dump({'master': os.path.basename(mp),
                       'master_md5_data': hashlib.md5(np.ascontiguousarray(d32).tobytes()).hexdigest()},
                      open(pp + '.gen.json', 'w'))
        if cell == '10h_82MHz':
            continue
        dates = list(DATES) + ([excluded[2]] if excluded and cell == '%s_%s' % excluded[:2] else [])
        for S, sub in (('I', 'iresid'), ('V', 'vresid')):
            d_ = os.path.join(SRC, sub, cell)
            os.makedirs(d_, exist_ok=True)
            for k, date in enumerate(dates):
                if S == 'V' and date not in DATES:
                    continue
                img = rng.normal(0, 0.1, (NPIX, NPIX)).astype(np.float32)
                if S == 'I':
                    x, y = w.world_to_pixel_values(DEEP_TARGETS[0][2], DEEP_TARGETS[0][3])
                    img += (1.0 * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / (BMAJ / CD / 2.3548) ** 2)).astype(np.float32)
                h = wcs_header()
                h['BMAJ'], h['BMIN'], h['BPA'] = BMAJ, BMAJ * 0.8, 0.0
                h['DATE-OBS'], h['DATE-END'] = '%sT10:00:00' % date, '%sT11:00:00' % date
                h['MJD-MID'] = MJD0 + k
                if S == 'V':
                    h['THERMNOI'] = 0.010 * (10 if date == NOISY_V_DATE else 1) * (1 + 0.01 * k)
                fits.writeto(os.path.join(d_, '%s_%s_redo_resid_%s.fits' % (date, S, band)), img, h, overwrite=True)


def write_params(excluded):
    json.dump({'roots': ROOTS, 'deep_phot_engine': os.path.join(OPS, 'deep_forced_phot.py'),
               'columns': list(T.FORCED_COLUMNS) + list(T.RADIO_COLUMNS) + list(T.ENTRY_COLUMNS),
               'radio_columns': list(T.RADIO_COLUMNS), 'targets': [list(t) for t in DEEP_TARGETS],
               'excluded': ['%s_%s_%s' % excluded] if excluded else []}, open(PARAMS, 'w'))
    for key, src in (('frames', FAKE_FRAMES), ('measure_deep', FAKE_MEASURE)):
        p = os.path.join(FAKE_DIR, CFG.photometry.ENGINE[key])
        open(p, 'w').write(src)
        FAKES[key] = p


def excluded_frame():
    """One (lst, band, date) that core.exclusions excludes for a test cell (data_decisions.csv read live), or None."""
    from exopipe.phase3.core import exclusions
    ex = exclusions.load()
    for cell in ('10h_46MHz', '10h_Green'):
        lst, band = cell.split('_', 1)
        nights = sorted(ex.excluded_nights(lst, band))
        if nights:
            return lst, band, nights[0]
    return None


DEEP_COMMON = ['--tier', 'deep', '--src-run', SRC, '--parent-dir', PARENTS, '--cores', 'none',
               '--set', 'paths.COADD_SB_ROOT=%s' % COADD]
ATT_ROOT = os.path.join(DEEP, 'collect', 't_collect_testnode', 'attempts')
NEW_NIGHT = '2099-01-09'                  # in the published attempts only: the searched run's links never gain it


def make_attempts():
    """The hour's PUBLISHED search attempts, laid out as lib/search/deep_step publishes them
    (<root>/t_collect_<node>/attempts/<cell>_<S>_<att>/Run_T/<iresid|vresid>/<cell>/): a copy of every searched frame of
    the searched run SRC plus one frame of NEW_NIGHT per (cell, Stokes), which SRC does not hold. 10h_82MHz has none (no
    published attempt). Returns the resolver's records [{cell, stokes, node, att, dir}]."""
    from astropy.io import fits
    out = []
    for cell in ('10h_46MHz', '10h_Blue', '10h_Green'):
        band = cell.split('_', 1)[1]
        for S, sub in (('I', 'iresid'), ('V', 'vresid')):
            d = os.path.join(ATT_ROOT, '%s_%s_20990110T000000' % (cell, S))
            fd = os.path.join(d, 'Run_T', sub, cell)
            os.makedirs(fd)
            for q in sorted(glob.glob(os.path.join(SRC, sub, cell, '*.fits'))):
                shutil.copy(q, fd)
            with fits.open(os.path.join(SRC, sub, cell, '%s_%s_redo_resid_%s.fits' % (DATES[0], S, band)),
                           memmap=False) as h:
                img, hdr = h[0].data.copy(), h[0].header.copy()
            hdr['DATE-OBS'], hdr['DATE-END'], hdr['MJD-MID'] = NEW_NIGHT + 'T10:00:00', NEW_NIGHT + 'T11:00:00', MJD0 + 8
            fits.writeto(os.path.join(fd, '%s_%s_redo_resid_%s.fits' % (NEW_NIGHT, S, band)), img, hdr)
            out.append(dict(cell=cell, stokes=S, node='testnode', att='20990110T000000', dir=d))
    return out


def search_unit(cell, S, date, status, reason=None, finished='2099-01-09T12:00:00Z'):
    """One unit record of the deep search in SEARCH_SITE."""
    p = record.record_path(SEARCH_SITE, 'search', '%s_%s_%s' % (cell, S, date))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump({'unit': '%s_%s_%s' % (cell, S, date), 'status': status, 'reason': reason, 'finished': finished}, open(p, 'w'))
    return p


def account_rows(out):
    """{(cell, Stokes): row} of <out>/hour_account.csv ({} when there is none)."""
    p = os.path.join(out, HA.FILE)
    return {('%s_%s' % (r['lst'], r['band']), r['stokes']): r for r in T.read_csv(p)[1]} if os.path.exists(p) else {}


def fake_hour_attempts(atts):
    """steps_deep.hour_attempts replaced: the synthetic attempts of the LST (label T, the searched run Run_T)."""
    def f(label, lst):
        assert label == 'T', label
        return [a for a in atts if a['cell'].split('_', 1)[0] == lst]
    return f


# ---------------------------------------------------------------------------------------------------------------------
# synthetic snapshot cutouts (templates: real cutouts of the real cell, read only)
# ---------------------------------------------------------------------------------------------------------------------

SNAP = os.path.join(TMP, 'snap')
CUTS = os.path.join(SNAP, 'cutouts')
SNAP_BANDS = ('64MHz', '73MHz', 'Blue')
NF = 24                                     # frames per synthetic cutout (4 one-minute blocks)
CUT_ROOT_REAL = CFG.photometry.CUTOUT_ROOTS['snapshot']   # the served generation's cutouts (templates, read only)
ATEAM = [(350.866, 58.815), (299.868, 40.734), (83.633, 22.014), (187.706, 12.391), (139.524, -12.096), (252.784, 4.993)]


def _elev_lst(ra, dec, lst_deg=277.5, lat=37.2398):
    ha = math.radians(lst_deg - ra)
    d, la = math.radians(dec), math.radians(lat)
    return math.degrees(math.asin(math.sin(d) * math.sin(la) + math.cos(d) * math.cos(la) * math.cos(ha)))


def _sep(a, b):
    ra1, d1, ra2, d2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    return math.degrees(math.acos(min(1.0, math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(ra1 - ra2))))


def pick_templates():
    """{(sample, band): object dir} - one CURRENT target per sample with I and V cutouts in every band of SNAP_BANDS for
    the real cell, high in the sky (>= 45 deg at the cell's LST) and >= 20 deg from every A-team source."""
    from astropy.io import fits
    cur = T.current_safe_names('snapshot')
    out = {}
    for smp in ('HWJ', '10pc'):        # the synthetic cell's templates (no LPT: its world is generation 5's, syn_world)
        objs = None
        for b in SNAP_BANDS:
            have = {os.path.basename(os.path.dirname(p)) for p in
                    glob.glob(os.path.join(CUT_ROOT_REAL, smp, b, '*', '*_18h_20250411T*_I.fits'))}
            objs = have if objs is None else objs & have
        for o in sorted(objs or ()):
            if (smp, o) not in cur:
                continue
            p = sorted(glob.glob(os.path.join(CUT_ROOT_REAL, smp, SNAP_BANDS[0], o, '*_18h_20250411T*_I.fits')))[0]
            H = fits.getheader(p)
            pos = (float(H['TARGRA']), float(H['TARGDEC']))
            if _elev_lst(*pos) >= 45 and all(_sep(pos, a) >= 20 for a in ATEAM):
                out[smp] = o
                break
    return out


def make_snapshot(objs):
    """Synthetic cutouts of SYN_SNAP_CELL: the real cutout's header and TIMES (first NF frames, 2 days later), Gaussian
    noise at the frame's rms, an 8-sigma source at the HWJ target in Stokes I of every band; one HWJ cutout of a target
    no longer in the current list (the engine's 'skipped' row)."""
    from astropy.io import fits
    rng = np.random.default_rng(11)
    lst, date = SYN_SNAP_CELL.split('_', 1)
    for smp, o in sorted(objs.items()):
        for b in SNAP_BANDS:
            for S in ('I', 'V'):
                src = sorted(glob.glob(os.path.join(CUT_ROOT_REAL, smp, b, o, '*_18h_20250411T*_%s.fits' % S)))[0]
                with fits.open(src, memmap=False) as h:
                    H = h[0].header.copy()
                    tab = h['TIMES'].data[:NF]
                    n = h[0].data.shape[1]
                ts = [str(t if isinstance(t, str) else t.decode()) for t in tab['ts']]
                ts2 = [date.replace('-', '') + t[8:] for t in ts]
                do2 = [date + str(t)[10:] for t in tab['date_obs']]
                rms = np.asarray(tab['global_rms_jyb'], np.float32)
                cube = (rng.normal(0, 1, (NF, n, n)) * np.nan_to_num(rms, nan=1.0)[:, None, None]).astype(np.float32)
                if smp == 'HWJ' and S == 'I':
                    tx, ty = float(np.nanmedian(tab['target_x'])), float(np.nanmedian(tab['target_y']))
                    yy, xx = np.mgrid[0:n, 0:n]
                    sig = 2.0
                    cube += (8.0 * np.nan_to_num(rms, nan=1.0)[:, None, None]
                             * np.exp(-0.5 * ((xx - tx) ** 2 + (yy - ty) ** 2) / sig ** 2)[None]).astype(np.float32)
                H['CELL'], H['DATE'] = SYN_SNAP_CELL, date
                H['UTCSTART'] = ts2[0][:8] + 'T' + ts2[0][9:15]
                H['NFRAMES'] = NF
                tcols = [fits.Column(name='ts', format='15A', array=np.array(ts2)),
                         fits.Column(name='date_obs', format='26A', array=np.array(do2)),
                         fits.Column(name='admitted', format='L', array=np.ones(NF, bool)),
                         fits.Column(name='global_rms_jyb', format='E', array=rms),
                         fits.Column(name='ra_deg', format='D', array=np.asarray(tab['ra_deg'], float)),
                         fits.Column(name='dec_deg', format='D', array=np.asarray(tab['dec_deg'], float)),
                         fits.Column(name='target_x', format='E', array=np.asarray(tab['target_x'], np.float32)),
                         fits.Column(name='target_y', format='E', array=np.asarray(tab['target_y'], np.float32))]
                d = os.path.join(CUTS, smp, b, o)
                os.makedirs(d, exist_ok=True)
                fn = os.path.join(d, '%s_%s_%s_%s.fits' % (o, lst, H['UTCSTART'], S))
                fits.HDUList([fits.PrimaryHDU(cube, header=H),
                              fits.BinTableHDU.from_columns(tcols, name='TIMES')]).writeto(fn)
    # a target that is not in the current HWJ list: measured by nobody (manifest 'skipped: not in the current HWJ list')
    o = objs['HWJ']
    for p in glob.glob(os.path.join(CUTS, 'HWJ', SNAP_BANDS[0], o, '*_I.fits')):
        d = os.path.join(CUTS, 'HWJ', SNAP_BANDS[0], 'Not_A_Current_Target')
        os.makedirs(d, exist_ok=True)
        shutil.copy(p, os.path.join(d, os.path.basename(p).replace(o, 'Not_A_Current_Target')))


SNAP_COMMON = ['--tier', 'snapshot', '--cores', 'none', '--cutout-root', CUTS]


# ---------------------------------------------------------------------------------------------------------------------
# 1. config MIRROR values = the in-place engines' literals (read only)
# ---------------------------------------------------------------------------------------------------------------------

def mod_literals(path):
    """{name: value} of the module-level literal assignments of a source file (tuple unpacking included)."""
    out = {}
    for node in ast.parse(open(path).read()).body:
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            try:
                val = ast.literal_eval(node.value)
            except ValueError:
                continue
            if isinstance(tgt, ast.Name):
                out[tgt.id] = val
            elif isinstance(tgt, ast.Tuple) and isinstance(val, tuple) and len(val) == len(tgt.elts):
                for e, v in zip(tgt.elts, val):
                    if isinstance(e, ast.Name):
                        out[e.id] = v
    return out


def test_mirrors():
    m, ev, f, ph, cu = CFG.photometry_measure, CFG.photometry_evaluate, CFG.photometry_frames, CFG.photometry, \
        CFG.photometry_cutouts
    dp = os.path.join(OPS, 'deep_forced_phot.py')
    src = open(dp).read()
    L = mod_literals(dp)
    lat, lon, height = m.SITE['deep']
    want = {'LATD': lat, 'LOND': lon, 'MIN_EL': KD.ENGINE_FLOOR_DEG, 'N_CTRL': m.N_CONTROLS,
            'R_CTRL_BEAMS': m.RING_BEAMS, 'AVOID_BEAMS': m.AVOID_BEAMS, 'AVOID_JY': m.AVOID_JY, 'N_BLANK': m.N_BLANK['deep'],
            'ATEAM_R': m.ATEAM_RADIUS_DEG['deep'], 'MOON_R': m.MOON_RADIUS_DEG['deep'],
            'JUP_R': m.JUPITER_RADIUS_DEG['deep'],
            'STRUCT_R': {k: [tuple(x) for x in v] for k, v in m.STRUCT_RADIUS_BEAMS['deep'].items()},
            'PB_NAME': {S: n.replace('{band}', '{}') for S, n in f.PB_NAME.items()}}
    got = {k: L.get(k) for k in want}
    got['STRUCT_R'] = {k: [tuple(x) for x in v] for k, v in (L.get('STRUCT_R') or {}).items()}
    check('mirror deep_forced_phot.py module literals (site, floors, ring, A-team, Moon, Jupiter, structure radii, beam map '
          'per Stokes)',
          got == want, {k: (got[k], want[k]) for k in want if got[k] != want[k]})
    edge, h = m.EDGE_PX['deep'], m.STAMP_PX // 2
    a = h - m.STAMP_CORE_PX // 2
    lo, hi = m.SIZE_GATE['deep'][0][2], m.SIZE_GATE['deep'][1][2]
    ra_s = [x.split()[0] for x in m.ATEAM_SOURCES['deep']]
    de_s = [x.split()[1] for x in m.ATEAM_SOURCES['deep']]
    texts = ['height=%d * u.m' % int(height), '(x > %d) & (y > %d) & (x < nx - %d) & (y < ny - %d)' % (edge, edge, edge + 1, edge + 1),
             'd[yi - %d:yi + %d, xi - %d:xi + %d]' % (h, h + 1, h, h + 1), 's[%d:%d, %d:%d] = np.nan' % (a, a + 5, a, a + 5),
             's.size > %d' % m.STAMP_MIN_PIXELS['deep'], '%s * np.median' % m.RMS_MAD_FACTOR,
             'if not abs(snr) >= %g:' % m.FIT_SNR['deep'], "'fit-failed' if abs(snr) >= %g" % m.FIT_FAILED_FLAG_SNR['deep'],
             'lim = %s if abs(snr) < %g else %s' % (lo, m.SIZE_GATE['deep'][0][1], hi), 'abs(snr) >= %g and (' % m.SIZE_GATE['deep'][0][0],
             'for amp in %r:' % (m.INJECT_SIGMA['deep'],), 'd[yi - %d:yi + %d' % (m.INJECT_HALF_PX['deep'], m.INJECT_HALF_PX['deep'] + 1),
             "if pbv[i] > %s else ''" % m.PB_FLOOR['deep'], repr(ra_s).replace('"', "'"), repr(de_s).replace('"', "'"),
             'np.array([0, .25, .5, .75, 1.0])', 'thr = %s if el[-1] > el[0] else %s' % (m.TWILIGHT_SUN_DEG['deep']['rising'],
                                                                                         m.TWILIGHT_SUN_DEG['deep']['setting']),
             'len(qa) >= %d and v > %d *' % (m.NOISE_GATE_MIN_NIGHTS['deep'], m.NOISE_GATE_X['deep']),
             'len(tn) >= %d and v > %d *' % (m.NOISE_GATE_MIN_NIGHTS['deep'], m.NOISE_GATE_X['deep']),
             'default_rng(%d + SHARD)' % m.RNG_SEED_BASE['deep'],
             'rng.integers(%d, ny - %d, 4 * N_BLANK)' % (m.BLANK_EDGE_PX['deep'], m.BLANK_EDGE_PX['deep']),
             'for t in %r]' % (m.BLANK_SNR_COUNTS['deep'],), "open('%s')" % m.PARENT_TABLES['deep'],
             "open('%s')" % m.SOLAR_AUDIT['deep'], 'np.arange(0, 24, %s)' % m.JUPITER_TRACK['deep']['step_h'],
             '+ %s) + 12) %% 24) - 12)' % m.JUPITER_TRACK['deep']['lst_centre_offset_h'],
             '.alt.deg >= %d' % m.JUPITER_TRACK['deep']['min_el_deg'],
             repr(tuple((t, ph.SAMPLE_FILES[t]) for t in ph.SAMPLES_MEASURED['deep'])),
             "encoding='%s'" % ph.SAMPLE_ENCODING, "Time(h['DATE-OBS']), Time(h['DATE-END'])",
             'pbv = measure(*PBM[S], ']                          # the frame's own Stokes map (until 2026-12-22: the cell's first)
    miss = [t for t in texts if t not in src]
    check('mirror deep_forced_phot.py in-code literals (edge, stamp, fit / size gate, injections, PB floor, day / twilight, '
          'noise gate, seed, blank sky, tables, samples)', not miss, miss)
    # the product FORMAT the content tests read (T1, B1, A1): the engine's header rows, in order
    hdr = re.search(r"W\.writerow\(\[(.*?)\] \+ DFR\.RADIO_COLS", src, re.S)
    eng = re.findall(r"'([a-zA-Z0-9_]+)'", hdr.group(1)) if hdr else []
    R = mod_literals(os.path.join(OPS, 'deep_forced_radio.py'))
    ok = (eng == list(T.FORCED_COLUMNS) and R.get('RADIO_COLS') == list(T.RADIO_COLUMNS)
          and "+ ['target_ra', 'target_dec'])" in src and 'BW.writerow(%r)' % list(T.BLANK_COLUMNS) in src
          and 'FW.writerow(%r)' % list(T.ADMISSION_COLUMNS) in src)
    check('format deep_forced_phot.py / deep_forced_radio.py: forced, radio, entry, blank and admission columns = '
          'tests.FORCED_COLUMNS / RADIO_COLUMNS / ENTRY_COLUMNS / BLANK_COLUMNS / ADMISSION_COLUMNS', ok,
          ([c for c in eng if c not in T.FORCED_COLUMNS], R.get('RADIO_COLS')))
    fit = CFG.fitting
    ok = (R.get('GAUSS_SNR') == fit.GAUSS_SNR and R.get('RADIO_SNR_FLOOR') == fit.RADIO_SNR_FLOOR
          and {S: tuple(v) for S, v in (R.get('K_TEMPLATE') or {}).items()} == {S: tuple(fit.K_TEMPLATE[('deep', S)])
                                                                                 for S in 'IV'})
    check('mirror deep_forced_radio.py (the in-place fitter of every listed row): GAUSS_SNR, RADIO_SNR_FLOOR, deep '
          'K_TEMPLATE = config fitting (T3 reads RADIO_SNR_FLOOR)', ok,
          (R.get('GAUSS_SNR'), R.get('RADIO_SNR_FLOOR'), R.get('K_TEMPLATE'), fit.K_TEMPLATE))
    fr = open(os.path.join(OPS, 'deep_forced_frames.py')).read()
    gi = open(os.path.join(OPS, 'gate_inputs.py')).read()
    texts = ["open('%s')" % f.ROOTS_CSV, "re.compile(r'%s')" % f.FRAME_NAME_RE, "(('I', '%s'), ('V', '%s'))" % (
        f.FRAME_SUBDIR['I'], f.FRAME_SUBDIR['V']), "f'{cf}/%s'" % f.PB_NAME['V'].replace('{band}', '{band}'),
        "f'%s'" % f.PB_NAME['I'], "f'{cf}/%s'" % f.WEIGHTS_NAME,
        "/%s'" % f.PARENT_NAME, 'list(rows[0])']
    miss = [t for t in texts if t not in fr] + ([f.MASTER_NAME.replace('{band}', '{band}')] if
                                                f.MASTER_NAME.replace('{band}', '{band}') not in gi else [])
    check('mirror deep_forced_frames.py / gate_inputs.py (roots table, frame names, PB by weighting, weights, parents, '
          'master)', not miss, miss)
    de = open(os.path.join(OPS, 'deep_forced_eval.py')).read()
    lo_, hi_, st_ = ev.THRESHOLD_GRID['deep']
    texts = ['np.arange(%s, %s, %s)' % (lo_, round(hi_ + 0.01, 2), st_), "ATEAM = {'I': %s, 'V': %s}; MOON = %s" % (
        m.ATEAM_RADIUS_DEG['deep']['I'], m.ATEAM_RADIUS_DEG['deep']['V'], m.MOON_RADIUS_DEG['deep']),
        'for t in %r:' % (ev.COMPLETENESS_T['deep'],), 'for A in %r]' % (ev.COMPLETENESS_A['deep'],),
        'tt.snr.abs() >= %d' % ev.LIST_SNR, 'dpi=%d' % ev.PNG_DPI['deep'],
        'for smp in %r:' % (tuple(ph.SAMPLES_MEASURED['deep']),)]
    JUP = mod_literals(os.path.join(OPS, 'deep_forced_eval.py')).get('JUP')
    miss = [t for t in texts if t not in de] + (['JUP'] if JUP != m.JUPITER_RADIUS_DEG['deep'] else [])
    check('mirror deep_forced_eval.py (threshold grid, A-team / Moon / Jupiter, completeness, list S/N, plot)', not miss, miss)
    sp = os.path.join(OPS, 'snapshot_forced_phot.py')
    L = mod_literals(sp)
    sps = open(sp).read()
    want = {'ROOT': ph.RETIRED_CUTOUT_ROOTS[0], 'MCAT': CFG.catalog_snapshot.MASTER_CATALOGS,
            'SAMPLES': tuple(ph.SAMPLES_MEASURED['snapshot']), 'STAMP': m.STAMP_PX, 'NCTL': m.N_CONTROLS,
            'RING_BEAMS': m.RING_BEAMS,
            'AVOID_BEAMS': m.AVOID_BEAMS, 'AVOID_JY': m.AVOID_JY, 'MIN_STAMP_FRAC': m.MIN_STAMP_FRAC['snapshot'],
            'EDGE_PX': m.EDGE_PX['snapshot']}
    got = {k: L.get(k) for k in want}
    # ROOT and SAMPLES are environment switches since 2026-10-25 / 10-28 (43eaf17 P3_PHOT_ROOT, c4fa0e3 P3_SNAP_CUTOUT_SAMPLES;
    # the step forbids both in its environment): their DEFAULTS are the mirror - ROOT's default is the RETIRED generation 4,
    # which is why the step always passes --root (the served generation, photometry.CUTOUT_ROOTS[tier])
    if "ROOT = os.environ.get('P3_PHOT_ROOT', %r)" % want['ROOT'] in sps:
        got['ROOT'] = want['ROOT']
    if "if os.environ.get('P3_SNAP_CUTOUT_SAMPLES') else %r)" % (want['SAMPLES'],) in sps:
        got['SAMPLES'] = want['SAMPLES']
    c2 = m.STAMP_CORE_PX // 2
    from exopipe.phase3.lib.photometry.tests import MINUTE_BASIS_INTEGRATION
    miss = [t for t in ('(np.abs(dy) <= %d) & (np.abs(dx) <= %d)' % (c2, c2), 'len(ix) >= %d]' % m.BLOCK_MIN_FRAMES['snapshot'],
                        '%s * np.nanmedian' % m.RMS_MAD_FACTOR, 'AST.beam_fwhm_arcmin(band)',
                        'SS.integration_minute_key(date_obs)', 'minute_key(dobs[i])', "minute_basis=np.array('%s')" % MINUTE_BASIS_INTEGRATION)
            if t not in sps]
    ss_lit = mod_literals(os.path.join(CLV, 'phase3_snapshot_search.py')).get('INTEGRATION_S')
    check('mirror snapshot_forced_phot.py (roots, samples, stamp, ring, avoidance, partial stamps, blocks, beam source, '
          'minute key = the integration-midpoint minute since exopipe_ops 40611cc, npz minute_basis, the integration time the '
          'block test uses = phase3_snapshot_search.INTEGRATION_S)', got == want and not miss and m.BEAM_SOURCE['snapshot'] == 'chain-table'
          and m.MINUTE_KEY['snapshot'] == 'integration-midpoint' and ss_lit == CFG.search_snapshot.INTEGRATION_S,
          ({k: (got[k], want[k]) for k in want if got[k] != want[k]}, miss, ss_lit))
    se = open(os.path.join(OPS, 'snapshot_forced_eval.py')).read()
    L = mod_literals(os.path.join(OPS, 'snapshot_forced_eval.py'))
    lo_, hi_, st_ = ev.THRESHOLD_GRID['snapshot']
    hlo, hhi, hst = ev.HIST_EDGES['snapshot']
    texts = ['TGRID = np.round(np.arange(%s, %s, %s), 2)' % (lo_, round(hi_ + 0.0001, 4), st_),
             'EDGES = np.arange(%s, %s, %s)' % (hlo, round(hhi + 0.0001, 4), hst),
             "'--survey-cells', type=int, default=%d" % ev.SURVEY_CELLS['snapshot'],
             'for t in %r:' % (ev.COMPLETENESS_T['snapshot'],), 'for A in %r' % (ev.COMPLETENESS_A['snapshot'],),
             '(stat[i, 0] >= %s)' % float(ev.LIST_SNR), "choices=['sb', 'wb']"]
    miss = [t for t in texts if t not in se]
    miss += [k for k, v in (('PROTO', CFG.paths.SNAPSHOT_FLEET_OUT), ('MCAT', CFG.catalog_snapshot.MASTER_CATALOGS))
             if L.get(k) != v]
    check('mirror snapshot_forced_eval.py (grid, histogram, survey size, completeness, list S/N, kinds, roots)', not miss, miss)
    L = mod_literals(os.path.join(CLV, 'phase3_snapshot_cutouts.py'))
    cs = open(os.path.join(CLV, 'phase3_snapshot_cutouts.py')).read()
    pl = cu.PLANET_SITE
    ok = (L.get('CUT_DEG') == cu.CUT_DEG and L.get('MIN_EL_DEG') == cu.MIN_EL_DEG and L.get('PLANETS') == cu.PLANETS
          and L.get('ROOT_DEFAULT') == ph.RETIRED_CUTOUT_ROOTS[0] and L.get('MERGE_ARCMIN') == cu.MERGE_ARCMIN
          and 'lat=%s * u.deg, lon=%s * u.deg, height=%s * u.m' % pl in cs and 'key = (body, ts[:8] + ts[9:13])' in cs
          and cu.PLANET_EPHEM_QUANTUM_MIN == 1
          and L.get('SAMPLES') == tuple((t, ph.SAMPLE_FILES[t]) for t in ph.SAMPLES_CUT))
    check('mirror phase3_snapshot_cutouts.py (cutout side, floor, planets, the retired default root, planet site, per-minute '
          'ephemeris (clv15 0cac4e9), the one-object merge radius, the sample lists = photometry.SAMPLES_CUT and their files: the one writer '
          'list, which the tier tool cuts too, photometry_tier_cutouts_20261025.py:123)', ok, (L.get('SAMPLES'), ph.SAMPLES_CUT))
    L = mod_literals(os.path.join(CLV, 'phase3_snapshot_astro.py'))
    rep = {k: v for k, v in (L.get('BAND_REP_FREQ') or {}).items() if k != 'Full'}
    ok = (L.get('FWHM_ARCMIN') == ev.SNAPSHOT_FWHM_ARCMIN and rep == ev.SNAPSHOT_BAND_REP_MHZ
          and L.get('OVRO_LAT_DEG') == ev.SNAPSHOT_SITE_LAT_DEG)
    check('mirror phase3_snapshot_astro.py (beam table, wideband representative frequency, site latitude)', ok)
    L = mod_literals(os.path.join(CLV, 'phase3_tier_rules.py'))
    check('mirror phase3_tier_rules.py DEEP_SEARCH_PIN', L.get('DEEP_SEARCH_PIN') == ev.DEEP_SEARCH_PIN['snapshot'])


# ---------------------------------------------------------------------------------------------------------------------
# 2. ports: the content tests' measurement / zone code = the production functions (read only)
# ---------------------------------------------------------------------------------------------------------------------

def _prod_function(path, name, glb):
    ns = dict(glb)
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            exec(compile(ast.Module(body=[node], type_ignores=[]), '%s:%s' % (os.path.basename(path), name), 'exec'), ns)
            return ns[name]
    raise KeyError(name)


def test_deep_elevation_limit():
    """The deep measurement's elevation limit (Gregg 2026-12-25): 20.0 deg in both Stokes at the exact elevation at the frame's
    MJD-MID, for targets, ring controls and blank sky, by the engine in place with its lines replaced."""
    from astropy import units
    from astropy.io import fits
    from astropy.time import Time
    from astropy.wcs import WCS
    from exopipe.phase3.core import astrometry as A
    from exopipe.phase3.lib.photometry.wraps import deep_phot_elevation as W
    m = CFG.photometry_measure
    check('the ruled limit: 20.0 deg in both Stokes, exact elevation', m.MIN_ELEVATION_DEG['deep'] == {'I': 20.0, 'V': 20.0}
          and m.ELEVATION_FUNCTION['deep'] == 'exact-altaz', (m.MIN_ELEVATION_DEG, m.ELEVATION_FUNCTION))
    src = open(os.path.join(OPS, 'deep_forced_phot.py')).read()
    new = W.patch(src)
    ok = all(b in new and a not in new for a, b in W.REPLACED) and 'MIN_EL[S]' in new
    bad = []
    for what, s in (('another limit', src.replace("'V': 19.5}", "'V': 19.0}")), ('a second use', src + '\nx = elev(1, 2, 3)\n'),
                    ('a use of the limit', src + "\ny = MIN_EL['I']\n"), ('a line gone', src.replace('elev(cra, cdec', 'elev(cda, cdec'))):
        try:
            W.patch(s)
            bad.append(what)
        except W.Refused:
            pass
    check('the engine in place is the one the patch was written for; an engine with another limit, or that names the limit or the '
          'elevation anywhere else, is refused', ok and not bad, (ok, bad))
    # a frame at the limit: targets at exact elevations either side of 20 deg on the setting side, 25 years after J2000, where
    # the formula is off by about 0.1-0.3 deg
    mjd, dec = 61000.3, 50.0
    unix = (mjd - 40587.0) * 86400.0
    lst = float(Time(mjd, format='mjd', scale='utc').sidereal_time('apparent', longitude=-118.2817 * units.deg).deg)

    def at(el):
        """The RA west of the meridian whose exact elevation is el (deg)."""
        lo, hi = lst - 170.0, lst - 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if A.elevation_exact_deg([mid % 360], [dec], unix)[0] < el else (lo, mid)
        return (lo + hi) / 2 % 360
    els = (20.50, 20.03, 19.97, 19.70, 19.40)
    tg = [['HWJ', 'el %.2f' % e, at(e), dec] for e in els]
    formula = {t[1]: A.elevation_formula_deg(t[2], t[3], lst) for t in tg}
    d = os.path.join(TMP, 'elevation_limit')
    os.makedirs(d)
    rng = np.random.default_rng(3)
    rows = []
    for S in 'IV':
        h = wcs_header(ra=at(20.0), dec=dec)
        h['BMAJ'], h['BMIN'], h['BPA'], h['MJD-MID'] = BMAJ, BMAJ, 0.0, mjd
        p, pb = (os.path.join(d, '%s_%s.fits' % (n, S)) for n in ('frame', 'pb'))
        img = rng.normal(0, 0.1, (NPIX, NPIX)).astype(np.float32)
        sky = WCS(h).celestial.pixel_to_world_values(*np.meshgrid(np.arange(NPIX), np.arange(NPIX)))
        img[A.elevation_exact_deg(np.ravel(sky[0]) % 360, np.ravel(sky[1]), unix).reshape(NPIX, NPIX) < 18.5] = np.nan
        fits.writeto(p, img, h)             # (no pixel below 18.5 deg: a blank-sky position there gives no value)
        fits.writeto(pb, np.full((NPIX, NPIX), 0.5, np.float32), h)
        rows.append(['10h', '46MHz', '2025-11-21', S, p, pb, ''])
    fl = os.path.join(d, 'frames.csv')
    with open(fl, 'w', newline='') as f:
        csv.writer(f).writerows([['lst', 'band', 'date', 'stokes', 'path', 'pb_path', 'thermnoi']] + rows)
    json.dump({'deep_phot_engine': os.path.join(OPS, 'deep_forced_phot.py'), 'targets': tg, 'excluded': [],
               'columns': list(T.FORCED_COLUMNS) + list(T.RADIO_COLUMNS) + list(T.ENTRY_COLUMNS),
               'radio_columns': list(T.RADIO_COLUMNS)}, open(os.path.join(d, 'fake_params.json'), 'w'))
    eng = os.path.join(d, 'deep_forced_phot.py')
    open(eng, 'w').write(FAKE_MEASURE)
    with patched(K, engine=lambda key, real=K.engine: eng if key == 'measure_deep' else real(key)):
        key, args = KD.measure_call([fl, 0, 1, os.path.join(d, 'out')])
        r = subprocess.run([sys.executable, K.engine(key)] + [str(a) for a in args], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        with patched(m, ELEVATION_FUNCTION={'deep': 'formula'}):
            try:
                KD.measure_call(['x'])
                why = 'not refused'
            except record.Refusal as e:
                why = str(e)
            with patched(m, MIN_ELEVATION_DEG={'deep': {'I': 20.0, 'V': 19.5}}):
                alone = KD.measure_call(['x'])
    check('ELEVATION_FUNCTION formula (parity): the engine alone, with its own limits only', alone == ('measure_deep', ['x'])
          and 'M-ELEVATION' in why, (alone, why))
    got = []
    if r.returncode == 0:
        with gzip.open(os.path.join(d, 'out', 'forced_000.csv.gz'), 'rt', newline='') as f:
            got = list(csv.DictReader(f))
    seen = {S: [x['target'] for x in got if x['stokes'] == S and x['kind'] == 'target'] for S in 'IV'}
    want = [t[1] for t, e in zip(tg, els) if e >= 20.0]
    check('targets are measured from 20.0 deg of exact elevation in both Stokes, whatever the formula gives (%s), and the column '
          'elev is the exact one' % ', '.join('%s: formula %.2f' % x for x in formula.items()),
          seen == {'I': want, 'V': want} and any((formula[t[1]] >= 20.0) != (e >= 20.0) for t, e in zip(tg, els))
          and all(abs(float(x['elev']) - float(x['target'][3:])) < 0.011 for x in got if x['kind'] == 'target'),
          (seen, r.stdout[-1500:]))
    ctl = [x for x in got if x['kind'] == 'control']
    low = A.elevation_exact_deg([float(x['ra']) for x in ctl], [float(x['dec']) for x in ctl], unix) if ctl else np.zeros(1)
    check('ring controls too: %d measured, the lowest at %.3f deg, fewer than the 12 of every ring' % (len(ctl), low.min()),
          0 < len(ctl) < 12 * sum(map(len, seen.values())) and low.min() >= 20.0 - 1e-4, r.stdout[-500:])
    bl = list(csv.DictReader(open(os.path.join(d, 'out', 'blank_000.csv')))) if r.returncode == 0 else []
    check('blank sky too: each of the 200 positions a frame samples holds a value, in a frame whose pixels below 18.5 deg hold none',
          [(x['stokes'], int(x['n'])) for x in bl] == [('I', 200), ('V', 200)], bl)
    # the Sun limits (Gregg 2026-12-27): on 2025-01-12 the Sun passes -12 deg rising at 14:06 UTC
    rows = []
    for date, h0, h1 in (('2025-01-10', '12:30', '13:30'), ('2025-01-11', '13:30', '14:30'), ('2025-01-12', '14:15', '15:15')):
        p = os.path.join(d, 'sun_%s.fits' % date)
        with fits.open(os.path.join(d, 'frame_I.fits'), memmap=False) as f:
            f[0].header['DATE-OBS'], f[0].header['DATE-END'] = '2025-01-12T%s:00' % h0, '2025-01-12T%s:00' % h1
            f.writeto(p)
        rows.append(['10h', '46MHz', date, 'I', p, os.path.join(d, 'pb_I.fits'), ''])
    with open(fl, 'w', newline='') as f:
        csv.writer(f).writerows([['lst', 'band', 'date', 'stokes', 'path', 'pb_path', 'thermnoi']] + rows)
    got = {}
    with patched(K, engine=lambda key, real=K.engine: eng if key == 'measure_deep' else real(key)):
        for partly in ('refuse', 'admit'):
            with patched(CFG.catalog_conform, SUN_HOUR_PARTLY_OUTSIDE=partly):
                key, args = KD.measure_call([fl, 0, 1, os.path.join(d, 'sun_' + partly)])
            r = subprocess.run([sys.executable, K.engine(key)] + [str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode == 0:
                with open(os.path.join(d, 'sun_' + partly, 'frames_000.csv'), newline='') as f:
                    got[partly] = [(x['admitted'], x['reason']) for x in csv.DictReader(f)]
    whole, part = (('0', 'twilight: Sun %s above the limits of -12 deg rising and -18 deg setting (Gregg 2026-12-27)' % x)
                   for x in ('-10.3 to 0.6 deg, the whole image', '-18.8 to -7.5 deg, a part of the hour'))
    check('an hour outside the Sun limits is refused in a band that no solar audit marks, with a reason the admission test knows; one '
          'partly outside by the key catalog_conform.SUN_HOUR_PARTLY_OUTSIDE',
          got == {'refuse': [('1', ''), part, whole], 'admit': [('1', ''), ('1', ''), whole]}
          and any(re.match(x, whole[1]) for x in m.ADMISSION_REASONS['deep']), (got, r.stdout[-1500:]))


def test_ports():
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates
    m = CFG.photometry_measure
    rng = np.random.default_rng(3)
    d = rng.normal(0, 0.1, (NPIX, NPIX))
    d[60:70, 60:70] = 0.0                           # zero pixels are left out of the stamp (deep rule)
    d[120:125, 30:35] = np.nan
    w = WCS(wcs_header()).celestial
    prod = _prod_function(os.path.join(OPS, 'deep_forced_phot.py'), 'measure', {'np': np, 'map_coordinates': map_coordinates})
    ras = RA0 + np.array([0.0, 1.0, -2.0, 4.4, 4.9, -3.1]) / math.cos(math.radians(DEC0))
    decs = DEC0 + np.array([0.0, -1.5, 2.0, 0.3, -4.6, 1.2])
    pv = prod(d, w, ras, decs)
    mine = np.array([T._measure_one(d, w, a, b, m.EDGE_PX['deep'], m.STAMP_PX, m.STAMP_CORE_PX, m.STAMP_MIN_PIXELS['deep'],
                                    m.RMS_MAD_FACTOR) for a, b in zip(ras, decs)])
    same = np.array_equal(np.isnan(pv), np.isnan(mine)) and np.allclose(np.nan_to_num(pv), np.nan_to_num(mine), rtol=0, atol=0)
    check('port T4: tests._measure_one = deep_forced_phot.measure (value and stamp rms, edge and NaN cases, exact)', same,
          (pv, mine))
    sp = os.path.join(OPS, 'snapshot_forced_phot.py')
    L = mod_literals(sp)
    prod = _prod_function(sp, 'measure', {'np': np, 'STAMP': L['STAMP'], 'MIN_STAMP_FRAC': L['MIN_STAMP_FRAC']})
    cube = rng.normal(0, 1, (5, 65, 65)).astype(np.float32)
    cube[:, :, :3] = np.nan
    xs, ys = np.array([32.3, 5.2, 60.7, 2.0, 40.5]), np.array([30.6, 31.1, 50.2, 2.0, 63.5])
    pv, pr = prod(cube, xs, ys)
    ok = True
    for i in range(len(xs)):
        g = T._snap_measure(cube, xs[i], ys[i], m.STAMP_PX, m.STAMP_CORE_PX, m.MIN_STAMP_FRAC['snapshot'], m.RMS_MAD_FACTOR)
        if g is None:
            ok &= bool(np.isnan(pv[i]).all())
        else:
            ok &= bool(np.allclose(g[0], pv[i], rtol=1e-6, equal_nan=True) and np.allclose(g[1], pr[i], rtol=1e-6, equal_nan=True))
    check('port N4: tests._snap_measure = snapshot_forced_phot.measure (partial stamps, edge cases)', ok)
    ev = '/lustre/gh/main/phase3/snapshot_forced/eval_wb_20261007'
    if not os.path.exists(os.path.join(ev, 'targets_ge4.csv')):
        print('skip  Z1 port on real cells (evaluation not readable here)')
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location('_tsfr', os.path.join(OPS, 'test_snapshot_forced_reserve.py'))
    Pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Pm)
    J = json.load(open(Pm.CURVES))
    Pm._TABLES = {k: v.get('table') for k, v in J['curves'].items()}
    by = {}
    for r in T.read_csv(os.path.join(ev, 'targets_ge4.csv'))[1]:
        by.setdefault(r['cell'], []).append(r)
    cells = sorted(by)[::120][:2]
    # the 2026-10-07 evaluation was built on generation 4's stage 1 (<snapshot_forced>/stage1, the reserve test's own STAGE1
    # default): the port is compared on those inputs
    s1_gen4 = os.path.join(CFG.photometry.OUT_ROOT['snapshot'], 'stage1')
    same = Pm.STAGE1 == s1_gen4 and all(Pm.zones_cell((c, by[c])) == T.zones_cell((c, by[c], s1_gen4)) for c in cells)
    check('port Z1: tests.zones_cell = test_snapshot_forced_reserve.zones_cell on real cells %s' % cells, same)


# ---------------------------------------------------------------------------------------------------------------------
# 3. gates (run level and deep frames)
# ---------------------------------------------------------------------------------------------------------------------

OLD_SNAP_ENGINE = r'''#!/usr/bin/env python3
"""FAKE snapshot_forced_phot.py of before 2026-11-18 for tests/test_photometry.py: its SAMPLES default lacks LPT, so it refuses
--samples HWJ,10pc,LPT in every band. The step must refuse before running it (PHOT-ENGINE-SAMPLES): a run leaves a marker."""
import os, sys
SAMPLES = (tuple(x.split('=', 1)[0] for x in os.environ['P3_SNAP_CUTOUT_SAMPLES'].split(',') if '=' in x)
           if os.environ.get('P3_SNAP_CUTOUT_SAMPLES') else ('HWJ', '10pc'))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'engine_ran'), 'a').write(' '.join(sys.argv) + '\n')
sys.exit('REFUSING: --samples HWJ,10pc,LPT: each must be one of HWJ,10pc,SolarSystem')
'''


def test_engine_samples_gate():
    """PHOT-ENGINE-SAMPLES (review F1 of PR 149): the snapshot measure engine the run executes must name every sample the step
    passes (--samples = photometry.SAMPLES_MEASURED['snapshot']); an engine of before 2026-11-18 refuses the run once, before
    any cell runs, instead of failing every band as a measure failure."""
    real = REAL_ENGINE('measure_snapshot')
    got = KS.engine_samples(real)
    check('PHOT-ENGINE-SAMPLES: the SAMPLES default of the engine the run executes (%s), read from its source, is %s and '
          'holds the snapshot measured list' % (real, got), got == ('HWJ', '10pc', 'LPT') and KS.gate_engine_samples() == got,
          got)
    d = os.path.join(FAKE_DIR, 'old_snap_engine')
    os.makedirs(d, exist_ok=True)
    fp = os.path.join(d, CFG.photometry.ENGINE['measure_snapshot'])
    open(fp, 'w').write(OLD_SNAP_ENGINE)
    marker = os.path.join(d, 'engine_ran')
    out = os.path.join(TMP, 'engine_samples')
    FAKES['measure_snapshot'] = fp
    try:
        base = ['photometry'] + SNAP_COMMON + ['--stages', 'measure', '--cells', SYN_SNAP_CELL, '--out', out,
                                               '--work', os.path.join(TMP, 'work_engine_samples')]
        rc_d, txt_d = step(base + ['--dry-run'])
        rc, txt = step(base)
        recs = records(out)
        check('PHOT-ENGINE-SAMPLES: an engine whose SAMPLES default lacks LPT refuses the snapshot measure before any cell '
              '(exit 2, dry run too; "engine <path> SAMPLES HWJ,10pc lacks LPT"); the engine never ran, no measure unit recorded',
              rc == 2 and rc_d == 2 and all('PHOT-ENGINE-SAMPLES' in t_ and 'engine %s SAMPLES HWJ,10pc lacks LPT' % fp in t_
                                            for t_ in (txt, txt_d))
              and not os.path.exists(marker) and not any(k.startswith('measure.') for k in recs),
              (rc, rc_d, sorted(recs), os.path.exists(marker), txt[-600:], txt_d[-600:]))
        rc, txt = step(base + ['--targets', 'ADHOC=%s' % tier_hwj_list(), '--dry-run'])
        check('PHOT-ENGINE-SAMPLES does not apply to an ad-hoc set (--targets: the engine takes its tags from '
              'P3_SNAP_CUTOUT_SAMPLES; dry run planned, exit 0)', rc == 0 and '[measure]   unit' in txt
              and 'PHOT-ENGINE-SAMPLES' not in txt, (rc, txt[-600:]))
        open(fp, 'w').write('import os\nSAMPLES = tuple(os.environ.get("X", "HWJ").split(","))\n')
        try:
            KS.gate_engine_samples()
            msg = None
        except record.Refusal as e:
            msg = str(e)
        check('PHOT-ENGINE-SAMPLES: an engine without a readable SAMPLES literal refuses', msg is not None
              and 'PHOT-ENGINE-SAMPLES' in msg and 'no readable SAMPLES literal' in msg, msg)
    finally:
        FAKES.pop('measure_snapshot', None)


def test_gates():
    out = os.path.join(TMP, 'gates')
    os.environ['SF_BANDS'] = 'Red'
    try:
        rc, txt = step(['photometry'] + SNAP_COMMON + ['--stages', 'measure', '--cells', SYN_SNAP_CELL, '--out', out,
                                                        '--work', os.path.join(TMP, 'work')])
    finally:
        del os.environ['SF_BANDS']
    check('PHOT-ENV: a caller environment with SF_* refuses (exit 2)', rc == 2 and 'PHOT-ENV' in txt and 'SF_BANDS' in txt, txt)
    rc, txt = step(['photometry', '--tier', 'sublst', '--stages', 'measure', '--out', out, '--cores', 'none'])
    check('PHOT-SUBLST-NO-ENGINE: --tier sublst --stages measure refuses (exit 2; sub-LST has cutouts and cutmeasure only)',
          rc == 2 and 'PHOT-SUBLST-NO-ENGINE' in txt, txt)
    rc, txt = step(['photometry'] + SNAP_COMMON + ['--scopes', 'Full', '--cells', SYN_SNAP_CELL, '--out', out])
    check('PHOT-FULL: snapshot --scopes Full refuses (exit 2)', rc == 2 and 'PHOT-FULL' in txt, txt)
    rc, txt = step(['photometry'] + SNAP_COMMON + ['--cells', SYN_SNAP_CELL + '_Full', '--out', out])
    check('PHOT-FULL: a snapshot cell item with the Full band refuses (exit 2)', rc == 2 and 'PHOT-FULL' in txt, txt)
    rc, txt = step(['photometry'] + SNAP_COMMON + ['--cells', SYN_SNAP_CELL, '--out', out,
                                                    '--set', 'photometry.SAMPLE_SHA1={"HWJ": "0", "10pc": "0"}'])
    check('PHOT-SAMPLE-PIN: the sample pins cannot be overridden (protected key, exit 2)', rc == 2 and 'REFUSED' in txt, txt)
    rc, txt = step(['photometry'] + SNAP_COMMON + ['--cells', SYN_SNAP_CELL, '--out', out,
                                                    '--set', 'photometry_measure.RING_BEAMS=3.0'])
    check('a MIRROR key cannot be overridden (the engine keeps its own literal; exit 2)', rc == 2 and 'REFUSED' in txt, txt)
    CFG.reset()
    got = {t: sorted(K.gate_samples(t)) for t in CFG.photometry.TIERS_WITH_ENGINE}
    gcut = {t: sorted(K.gate_samples(t, cut=True)) for t in CFG.photometry.TIERS_WITH_ENGINE}
    check('PHOT-SAMPLE-PIN: the lists each tier measures (%s; snapshot + LPT, R-GREGG-20261118-GEN6-WITH-LPTS-SAMPLE-WIRED) '
          'and the lists its cutters read (%s) match their pinned sha1 today' % (got, gcut),
          got == {'snapshot': ['10pc', 'HWJ', 'LPT'], 'deep': ['10pc', 'HWJ'], 'sublst': ['10pc', 'HWJ']}
          and gcut == {t: ['10pc', 'HWJ', 'LPT'] for t in got}
          and sorted(CFG.photometry.SAMPLES_MEASURED) == sorted(CFG.photometry.TIERS_WITH_ENGINE), (got, gcut))
    pins = dict(CFG.photometry.SAMPLE_SHA1)
    for tier, bad in (('deep', '10pc'), ('snapshot', '10pc'), ('snapshot', 'LPT')):
        with patched(CFG.photometry, SAMPLE_SHA1=dict(pins, **{bad: 'f' * 40})):
            try:
                K.gate_samples(tier)
                ok = False
            except record.Refusal as e:
                ok = 'PHOT-SAMPLE-PIN' in str(e) and bad in str(e)
        check('PHOT-SAMPLE-PIN: the %s list with a sha1 that differs from its pin refuses the %s tier' % (bad, tier), ok)
    with patched(CFG.photometry, SAMPLE_SHA1=dict(pins, LPT='f' * 40)):
        got = {t: sorted(K.gate_samples(t)) for t in ('deep', 'sublst')}
        gcut = {}
        for t in ('deep', 'sublst'):
            try:
                gcut[t] = sorted(K.gate_samples(t, cut=True))
            except record.Refusal as e:
                gcut[t] = 'PHOT-SAMPLE-PIN' in str(e) and 'LPT' in str(e)
    check('PHOT-SAMPLE-PIN: a mismatched LPT pin leaves the deep and sub-LST measurement alone (they measure no LPT: %s) and '
          'refuses their cutouts (the cutters read LPTs.csv: %s)' % (got, gcut),
          got == {'deep': ['10pc', 'HWJ'], 'sublst': ['10pc', 'HWJ']} and gcut == {'deep': True, 'sublst': True}, (got, gcut))
    hashed = []
    with patched(K, sha1_file=lambda p_, _f=K.sha1_file: hashed.append(os.path.basename(p_)) or _f(p_)):
        K.gate_samples('deep')
        n_m = sorted(hashed)
        del hashed[:]
        K.gate_samples('deep', cut=True)
    check('PHOT-SAMPLE-PIN: the plain gate hashes the measured lists, cut=True the cut lists only, each once (deep: %s; cut: '
          '%s)' % (n_m, sorted(hashed)), n_m == ['10pc.csv', 'Hot_Warm_Jupiters.csv']
          and sorted(hashed) == ['10pc.csv', 'Hot_Warm_Jupiters.csv', 'LPTs.csv'], (n_m, hashed))
    test_engine_samples_gate()
    rc, txt = step(['photometry', '--tier', 'deep', '--stages', 'bogus', '--src-run', SRC, '--out', out, '--cores', 'none'])
    check('an unknown stage name is an error (exit 1)', rc == 1 and 'unknown stage' in txt, txt)
    base = ['photometry', '--tier', 'deep', '--stages', 'frames', '--cells', '10h_46MHz', '--cores', 'none',
            '--set', 'paths.COADD_SB_ROOT=%s' % COADD]
    rc, txt = step(base + ['--parent-dir', PARENTS, '--out', os.path.join(TMP, 'g1')])
    check('F-SRCRUN: no --src-run / --run refuses the frames unit (exit 2)', rc == 2 and 'F-SRCRUN' in txt, txt)
    rc, txt = step(base + ['--src-run', SRC, '--out', os.path.join(TMP, 'g2')])
    check('F-PARENTDIR: no --parent-dir refuses the frames unit (exit 2)', rc == 2 and 'F-PARENTDIR' in txt, txt)
    rc, txt = step(base[:6] + ['10h_82MHz'] + base[7:] + ['--src-run', SRC, '--parent-dir', PARENTS,
                                                           '--out', os.path.join(TMP, 'g3')])
    why = records(os.path.join(TMP, 'g3')).get('frames', {}).get('reason', '')
    check('F-NOFRAMES: a cell without search frames (the engine writes no row) is NO INPUT (exit 3)',
          rc == 3 and 'F-NOFRAMES' in why, (why, txt))
    rc, txt = step(base[:6] + ['10h_Blue'] + base[7:] + ['--src-run', SRC, '--parent-dir', PARENTS,
                                                          '--out', os.path.join(TMP, 'g4')])
    check('F-PARENTS: a cell WITH frames whose parent catalogue is missing (engine wrote no row) is REFUSED (exit 2), '
          'not no-input', rc == 2 and 'F-PARENTS' in txt, txt)
    rc, txt = step(base[:6] + ['10h_46MHz,10h_Blue'] + base[7:] + ['--src-run', SRC, '--parent-dir', PARENTS,
                                                                    '--out', os.path.join(TMP, 'g5')])
    rec = records(os.path.join(TMP, 'g5')).get('frames', {})
    ri = rec.get('refused_items') or []
    check('F-PARENTS per cell: the other cells are listed, the refused cell is an item refusal with its gate (exit 0)',
          rc == 0 and rec.get('status') == 'done' and [r['gate'] for r in ri] == ['F-PARENTS'], (txt, ri))


# ---------------------------------------------------------------------------------------------------------------------
# 4. deep end to end
# ---------------------------------------------------------------------------------------------------------------------

DEEP_OUT = os.path.join(TMP, 'deep_out')


def test_deep_e2e(excluded):
    # dry run first: nothing on disk; evaluate is planned from the measure stage of this invocation
    argv = ['photometry'] + DEEP_COMMON + ['--cells', '10h_46MHz,10h_Green', '--shards', '4', '--out', DEEP_OUT]
    rc, txt = step(argv + ['--dry-run'])
    check('deep multi-stage --dry-run: evaluate planned from the measure stage of this run, no M-CHAIN refusal, exit 0, '
          'nothing written', rc == 0 and 'shard records from the measure stage of this run' in txt
          and 'WOULD REFUSE' not in txt and 'frames stage of this run' in txt and not os.path.exists(DEEP_OUT), txt)
    rc, txt = step(['photometry'] + DEEP_COMMON + ['--stages', 'evaluate', '--out', DEEP_OUT, '--dry-run'])
    check('deep --stages evaluate --dry-run with no measure record: WOULD REFUSE M-CHAIN, exit 2, nothing written',
          rc == 2 and 'WOULD REFUSE M-CHAIN' in txt and not os.path.exists(DEEP_OUT), txt)
    t = time.time()
    rc, txt = step(argv)
    recs = records(DEEP_OUT)
    st = {k: v['status'] for k, v in recs.items()}
    check('deep frames -> stage -> measure -> evaluate in one invocation: exit 0 (%.0f s)' % (time.time() - t),
          rc == 0 and st == {'frames': 'done', 'measure.shard_00': 'done', 'measure.shard_01': 'done', 'evaluate': 'done'},
          (st, txt[-3000:]))
    check('stage not needed (every input readable here): no stage unit, measure read frames_07.csv from the frames record',
          'stage] not needed' in txt and recs['measure.shard_00']['meta']['frame_list'].endswith('frames_07.csv'), txt)
    failed = {k: [t_['name'] for t_ in v['tests'] if not t_['passed']] for k, v in recs.items()}
    ntests = {k: len(v['tests']) for k, v in recs.items()}
    check('every content test of every output passed (%s)' % ntests, not any(failed.values()) and all(ntests.values()), failed)
    ev = os.path.join(DEEP_OUT, 'out', 'eval')
    th = T.read_csv(os.path.join(ev, 'thresholds.csv'))[1]
    g4 = T.read_csv(os.path.join(ev, 'targets_ge4.csv'))[1]
    check('the REAL deep_forced_eval.py wrote 4 threshold rows and lists the injected HWJ source (|S/N| >= 4) with its radio '
          'position', len(th) == 4 and g4 and all(r['target'] == DEEP_TARGETS[0][1] and r['pos_kind'] == 'template' for r in g4),
          (th, g4[:2]))
    code = recs['measure.shard_00']['meta'].get('legacy_code') or {}
    inp = recs['measure.shard_00']['inputs']
    fr = [p for p in inp if p.endswith('_redo_resid_46MHz.fits') or p.endswith('_redo_resid_Green.fits')]
    check('measure records: the engine code fingerprint, the frame list, samples, pinned tables, every frame (size + mtime '
          '+ cards, no full sha1)', any(k.endswith('deep_forced_phot.py') for k in code) and fr
          and all('sha1' not in inp[p] for p in fr) and recs['measure.shard_00'].get('admitted'), (list(code)[:3], fr[:2]))
    adm = T.read_csv(os.path.join(DEEP_OUT, 'out', 'frames_000.csv'))[1] + T.read_csv(os.path.join(DEEP_OUT, 'out',
                                                                                                   'frames_001.csv'))[1]
    noisy = [r for r in adm if r['date'] == NOISY_V_DATE and r['stokes'] == 'V']
    exc = [r for r in adm if excluded and (r['lst'], r['band'], r['date']) == excluded]
    check('admission: the noisy V night refused by the 3x noise gate%s' % (', the data_decisions epoch refused' if excluded
                                                                          else ''),
          noisy and all(r['admitted'] == '0' and r['reason'] == '3x per-Stokes noise gate' for r in noisy)
          and (not excluded or (exc and all(r['reason'] == 'excluded epoch (data_decisions)' for r in exc))), (noisy, exc))
    # --resume: a clean-tree record is skipped; a dirty-tree record never resumes
    with patched(record, git_commit=lambda path: 'abc1234'):
        rc, txt = step(argv)                                    # records written under a clean commit
        rc2, txt2 = step(argv + ['--resume'])
    check('--resume (clean tree): frames, both shards and evaluate skipped (inputs, code, config unchanged; outputs pass)',
          rc == 0 and rc2 == 0 and txt2.count('resume ') == 4 and txt2.count(': skipped (') == 4, txt2[-2000:])
    with patched(record, git_commit=lambda path: 'abc1234-dirty'):
        step(argv)
        rc3, txt3 = step(argv + ['--resume'])
    check('--resume (dirty tree): never resumed - every unit re-runs', rc3 == 0 and 'dirty tree' in txt3
          and ': skipped (' not in txt3, txt3[-1500:])
    # per hour: one night of the hour's PUBLISHED attempts (the shared resolver, replaced by the synthetic attempts);
    # the Stokes V noise gate decided over the attempt's full night list (an item refusal)
    atts = make_attempts()
    out_e = os.path.join(TMP, 'deep_epoch')
    with patched(KD, hour_attempts=fake_hour_attempts(atts)):
        rc, txt = step(['photometry'] + DEEP_COMMON + ['--epochs', '10h_%s' % NOISY_V_DATE, '--shards', '4',
                                                       '--out', out_e])
    re_ = records(out_e)
    fl = T.read_csv(os.path.join(out_e, 'frames_07.csv'))[1]
    ri = re_.get('frames', {}).get('refused_items') or []
    noise = [r for r in ri if r['gate'] == 'M-NOISE']
    check('--epochs: frames + stage + measure of one night (no evaluate) from the published attempts; the noisy V '
          'frames are M-NOISE item refusals (the gate decided over the full night list), the other cells of the LST '
          'refused by their own gates (10h_82MHz: no published attempt, no frame)',
          rc == 2 and sorted(re_) == ['frames', 'hour', 'hour.10h_82MHz', 'hour.10h_Blue', 'measure.shard_00',
                                      'measure.shard_01'] and {r['date'] for r in fl} == {NOISY_V_DATE}
          and len(noise) == 2 and all('_V_' in r['path'] and r['path'].startswith(ATT_ROOT + '/') for r in noise)
          and {r['stokes'] for r in fl} == {'I'} and {r['gate'] for r in ri} == {'M-NOISE', 'F-PARENTS', 'F-NOFRAMES'}
          and all(r['path'].startswith(ATT_ROOT + '/') for r in fl),
          (sorted(re_), ri, txt[-1500:]))
    ac = {k: (r['state'], r['gate']) for k, r in account_rows(out_e).items()}
    want = {(c, 'I'): ('MEASURED', '') for c in ('10h_46MHz', '10h_Green')}
    want.update({(c, 'V'): ('NIGHT-REFUSED', 'M-NOISE') for c in ('10h_46MHz', '10h_Green')})
    want.update({('10h_Blue', S): ('CELL-REFUSED', 'F-PARENTS') for S in 'IV'})
    want.update({('10h_82MHz', S): ('MISSING', 'F-MISSING') for S in 'IV'})
    check('--epochs: every (cell, Stokes) of the hour is in hour_account.csv and printed with its state (I measured, the '
          'noisy V refused for the night, 10h_Blue refused by F-PARENTS, 10h_82MHz MISSING); the refused units are the two '
          'cells, exit 2', ac == want and txt.count('ACCOUNT 10h_') == 8
          and {k: re_[k]['status'] for k in re_ if k.startswith('hour')} == {'hour': 'done', 'hour.10h_82MHz': 'refused',
                                                                               'hour.10h_Blue': 'refused'}
          and re_['hour.10h_82MHz']['reason'].startswith('F-MISSING: ') and
          re_['hour.10h_Blue']['reason'].startswith('F-PARENTS: '), (ac, re_.get('hour'), txt[-2500:]))
    # a NEW night: in the published attempts, not in the searched run (whose links never gain a night)
    out_n = os.path.join(TMP, 'deep_epoch_new')
    assert not glob.glob(os.path.join(SRC, '*', '*', NEW_NIGHT + '_*'))
    with patched(KD, hour_attempts=fake_hour_attempts(atts)):
        rc, txt = step(['photometry'] + DEEP_COMMON + ['--epochs', '10h_' + NEW_NIGHT, '--shards', '4', '--out',
                                                       out_n])
    rn = records(out_n)
    fl7n = os.path.join(out_n, 'frames_07.csv')
    fl = T.read_csv(fl7n)[1] if os.path.exists(fl7n) else []
    meta = rn.get('frames', {}).get('meta') or {}
    adm = [r for s_ in ('000', '001') if os.path.exists(os.path.join(out_n, 'out', 'frames_%s.csv' % s_))
           for r in T.read_csv(os.path.join(out_n, 'out', 'frames_%s.csv' % s_))[1]]
    failed = {k: [t_['name'] for t_ in v['tests'] if not t_['passed']] for k, v in rn.items()}
    check('--epochs of a night only the published attempts hold: its I and V frames of 10h_46MHz and 10h_Green listed '
          'from the attempts and measured (every content test passed); the record names the attempts and the cell '
          'without one; the temporary view of links removed',
          rc == 2 and sorted(rn) == ['frames', 'hour', 'hour.10h_82MHz', 'hour.10h_Blue', 'measure.shard_00',
                                     'measure.shard_01'] and len(fl) == 4
          and {(r['band'], r['stokes'], r['date']) for r in fl} == {(b_, S, NEW_NIGHT) for b_ in ('46MHz', 'Green')
                                                                     for S in 'IV'}
          and all(r['path'].startswith(ATT_ROOT + '/') for r in fl) and not any(failed.values())
          and len(adm) == 4 and all(r['admitted'] == '1' for r in adm)
          and len(meta.get('published_attempts') or []) == 6 and meta.get('cells_without_published_attempt') ==
          ['10h_82MHz'] and not glob.glob(os.path.join(out_n, '.published_frames_view.*')),
          (sorted(rn), fl, adm, failed, meta.get('cells_without_published_attempt'), txt[-1500:]))
    out_x = os.path.join(TMP, 'deep_epoch_none')
    with patched(KD, hour_attempts=lambda label, lst: []):
        rc, txt = step(['photometry'] + DEEP_COMMON + ['--epochs', '10h_' + NEW_NIGHT, '--shards', '4', '--out', out_x])
    fx = records(out_x).get('frames') or {}
    ac = {k: r['state'] for k, r in account_rows(out_x).items()}
    check('--epochs with no published attempt of the hour: no input (F-NOFRAMES), not the searched run\'s frames; with no '
          'record of the search either, every (cell, Stokes) is MISSING: exit 2, not 3',
          rc == 2 and fx.get('status') == 'no-input' and 'F-NOFRAMES' in str(fx.get('reason'))
          and 'published attempts' in str(fx.get('reason')) and ac == {(c, S): 'MISSING' for c in ROOTS for S in 'IV'},
          (rc, ac, fx.get('status'), fx.get('reason'), txt[-1500:]))

    def unsettled(label, lst):
        raise record.Refusal('2 published (cell, Stokes) of %s not settled by the shared resolver' % lst)
    out_u = os.path.join(TMP, 'deep_epoch_unsettled')
    with patched(KD, hour_attempts=unsettled):
        rc, txt = step(['photometry'] + DEEP_COMMON + ['--epochs', '10h_' + NEW_NIGHT, '--out', out_u, '--dry-run'])
        rc2, txt2 = step(['photometry'] + DEEP_COMMON + ['--epochs', '10h_' + NEW_NIGHT, '--out', out_u])
    ru = records(out_u)
    check('--epochs, an attempt the shared resolver does not settle: F-PUBLISHED, WOULD REFUSE in the dry run (exit 2, '
          'nothing written) and the frames unit refused (exit 2, no frame list)',
          rc == 2 and 'WOULD REFUSE' in txt and 'F-PUBLISHED' in txt and rc2 == 2 and 'F-PUBLISHED' in txt2
          and (ru.get('frames') or {}).get('status') == 'refused' and not os.path.exists(os.path.join(out_u,
                                                                                                 'frames_07.csv')),
          (txt[-800:], txt2[-800:], {k: v.get('status') for k, v in ru.items()}))
    # M-CHAIN: a staged list made from ANOTHER frame list is never read
    fsha = recs['frames']['meta']['frame_list_sha1']
    srec = record.record_path(DEEP_OUT, 'photometry', 'stage')
    record.atomic_write_json(srec, {'unit': 'stage', 'status': 'done', 'meta': {'source_list_sha1': 'f' * 40,
                                                                                'frame_list_sha1': 'e' * 40},
                                    'outputs': [{'path': os.path.join(DEEP_OUT, 'frames_09.csv'),
                                                 'class': 'photometry_frame_list'}]})
    rc, txt = step(['photometry'] + DEEP_COMMON + ['--stages', 'measure', '--shards', '4', '--out', DEEP_OUT, '--dry-run'])
    ok1 = rc == 0 and '(frames record;' in txt and 'frames_09' not in txt
    record.atomic_write_json(srec, {'unit': 'stage', 'status': 'done', 'meta': {'source_list_sha1': fsha,
                                                                                'frame_list_sha1': 'e' * 40},
                                    'outputs': [{'path': os.path.join(DEEP_OUT, 'frames_09.csv'),
                                                 'class': 'photometry_frame_list'}]})
    rc, txt2 = step(['photometry'] + DEEP_COMMON + ['--stages', 'measure', '--shards', '4', '--out', DEEP_OUT, '--dry-run'])
    os.remove(srec)
    check('M-CHAIN: a stage record made from another frame list is ignored; one made from the current list is used',
          ok1 and 'frames_09.csv from the stage record' in txt2, (txt[-800:], txt2[-800:]))
    fl7 = os.path.join(DEEP_OUT, 'frames_07.csv')
    keep = open(fl7, 'rb').read()
    open(fl7, 'ab').write(b'\r\n')
    rc, txt = step(['photometry'] + DEEP_COMMON + ['--stages', 'measure', '--shards', '4', '--out', DEEP_OUT])
    open(fl7, 'wb').write(keep)
    check('M-CHAIN: a frame list changed since its record refuses measure (exit 2)', rc == 2 and 'changed since' in txt, txt)
    stray = os.path.join(DEEP_OUT, 'out', 'blank_031.csv')
    shutil.copy(os.path.join(DEEP_OUT, 'out', 'blank_000.csv'), stray)
    rc, txt = step(['photometry'] + DEEP_COMMON + ['--stages', 'evaluate', '--out', DEEP_OUT])
    os.remove(stray)
    check('M-CHAIN: a blank_*.csv no shard record lists refuses evaluate (the engine globs it; exit 2)',
          rc == 2 and 'blank_031.csv' in txt, txt)
    stray = os.path.join(DEEP_OUT, 'out', 'forced_031.csv.gz')
    shutil.copy(os.path.join(DEEP_OUT, 'out', 'forced_000.csv.gz'), stray)
    rc, txt = step(['photometry'] + DEEP_COMMON + ['--stages', 'evaluate', '--out', DEEP_OUT])
    os.remove(stray)
    check('M-CHAIN: a forced_*.csv.gz no shard record lists refuses evaluate (exit 2)', rc == 2 and 'forced_031' in txt, txt)
    r1 = record.record_path(DEEP_OUT, 'photometry', 'measure.shard_01')
    keep = open(r1).read()
    os.remove(r1)
    rc, txt = step(['photometry'] + DEEP_COMMON + ['--stages', 'evaluate', '--out', DEEP_OUT])
    open(r1, 'w').write(keep)
    check('M-CHAIN: a shard without its done record refuses evaluate (exit 2)', rc == 2 and 'missing [1]' in txt, txt)


def test_deep_per_hour_rerun():
    """The per-hour form run again with --resume (the driver always adds it, core/driver.py) after the hour changed: until
    2026-12-22 the frames unit was skipped with its outdated list, an attempt without the night's frame ended `done`, and
    a rerun with fewer cells left the earlier run's shards beside its own (PR #267 review, findings 1, 2 and 6). Also a frame
    the list engine drops without a word, the beam maps' checksums reaching the content test, one BLAS thread while shards
    are measured, and a run of another night on this --out."""
    from astropy.io import fits
    from threadpoolctl import threadpool_info
    out = os.path.join(TMP, 'deep_epoch_rerun')
    att = {}
    for d in sorted(glob.glob(os.path.join(ATT_ROOT, '*'))):
        cell, S, a = os.path.basename(d).rsplit('_', 2)
        att[(cell, S)] = dict(cell=cell, stokes=S, node='testnode', att=a, dir=d)
    argv = ['photometry'] + DEEP_COMMON + ['--epochs', '10h_' + NEW_NIGHT, '--shards', '4', '--out', out]
    blas, real_call = [], K.call

    def call(u, name, *a, **kw):
        if name == 'measure_deep_elevation':
            blas.extend(d['num_threads'] for d in threadpool_info() if d['user_api'] == 'blas')
        return real_call(u, name, *a, **kw)

    def shard_bytes():
        """{file name: bytes} of the shard files and shard records of --out."""
        return {os.path.basename(p): open(p, 'rb').read() for p in glob.glob(os.path.join(out, 'out', '*_00?.csv*'))
                + glob.glob(os.path.join(out, '_records', 'photometry', 'measure.shard_*.json'))}

    def stray():
        """{file name: bytes} of what the last run moved to its quarantine directory (with its manifest)."""
        q = max(glob.glob(os.path.join(out, 'quarantine_superseded_photometry_*')), key=os.path.getmtime)
        assert os.path.exists(os.path.join(q, 'MANIFEST_sha256.csv'))
        return {os.path.basename(p): open(p, 'rb').read() for p in glob.glob(os.path.join(q, 'stray', '*'))}

    def run(*more):
        """(exit code, text, records, {(cell, Stokes): state}, {(cell, Stokes): frame path measured}, {table: its cells})"""
        with patched(KD, hour_attempts=fake_hour_attempts(list(att.values()))), \
                patched(record, git_commit=lambda path: 'abc1234'), patched(K, call=call):
            rc, txt = step(argv + list(more))
        cell_of = lambda r: '%s_%s' % (r['lst'], r['band'])                                               # noqa: E731
        meas = {(cell_of(r), r['stokes']): r['path'] for p in glob.glob(os.path.join(out, 'out', 'frames_*.csv'))
                for r in T.read_csv(p)[1]}
        tabs = {os.path.basename(p): sorted({cell_of(r) for r in csv.DictReader(io.StringIO(gzip.open(p, 'rt').read()))})
                for p in sorted(glob.glob(os.path.join(out, 'out', 'forced_*.csv.gz')))}
        return rc, txt, records(out), {k: r['state'] for k, r in account_rows(out).items()}, meas, tabs

    def newer(cell, S, name):
        """A later attempt of (cell, Stokes) supersedes the published one: a copy of it under another name."""
        old = att[(cell, S)]
        d = os.path.join(ATT_ROOT, '%s_%s_%s' % (cell, S, name))
        shutil.copytree(old['dir'], d)
        made.append(d)
        att[(cell, S)] = dict(old, att=name, dir=d)
        return os.path.join(d, 'Run_T', CFG.photometry_frames.FRAME_SUBDIR[S], cell, '%s_%s_redo_resid_%s.fits' % (
            NEW_NIGHT, S, cell.split('_', 1)[1]))

    made = []
    v46 = newer('10h_46MHz', 'V', '20990110T010000')
    os.rename(v46, v46 + '.away')                               # an attempt without the night's frame
    rc, txt, rec, st, meas, tabs = run()
    unit = rec.get('hour.10h_46MHz') or {}
    check('per hour, an attempt without the night\'s frame: recorded (without_night_frame) and MISSING by name; its cell is '
          'refused (F-MISSING), exit 2, the other Stokes measured',
          rc == 2 and rec['frames']['meta']['without_night_frame'] == ['10h_46MHz_V'] and st[('10h_46MHz', 'V')] == 'MISSING'
          and st[('10h_46MHz', 'I')] == 'MEASURED' and unit.get('status') == 'refused'
          and unit['reason'].startswith('F-MISSING: ') and 'Stokes V' in unit['reason'] and 'Stokes I ' not in unit['reason'],
          (rc, rec['frames']['meta'].get('without_night_frame'), st, unit, txt[-1500:]))
    t7 = [t for n, r in rec.items() if n.startswith('measure.') for t in r['tests'] if 'T7' in t['name']]
    check('per hour, the content test of every shard compares the beam maps with the checksums taken before the engine started',
          len(t7) == len(tabs) == 2 and all(t['passed'] and 'sha1 = the one recorded before the engine started' in t['detail']
                                            for t in t7), t7)
    check('per hour, while the shards are measured the BLAS of this process has one thread', blas and set(blas) == {1}, blas)
    rc, txt, rec, st2, _m, _t = run('--resume')
    check('per hour, --resume with nothing changed: the frame list and both shards skipped, the hour accounted for again, '
          'nothing moved', rc == 2 and txt.count(': skipped (') == 3 and 'not skipped' not in txt and st2 == st
          and not glob.glob(os.path.join(out, 'quarantine_*')), (rc, txt[-2000:]))
    had = {p: open(p, 'rb').read() for p in glob.glob(os.path.join(out, '**'), recursive=True) if os.path.isfile(p)}
    other = argv[:argv.index('10h_' + NEW_NIGHT)] + ['10h_2099-01-11'] + argv[argv.index('10h_' + NEW_NIGHT) + 1:]
    with patched(KD, hour_attempts=fake_hour_attempts(list(att.values()))), patched(record, git_commit=lambda path: 'abc1234'):
        rc, txt = step(other + ['--resume'])
    now = {p: open(p, 'rb').read() for p in glob.glob(os.path.join(out, '**'), recursive=True) if os.path.isfile(p)}
    new = [p for p in set(had) | set(now) if had.get(p) != now.get(p)]       # (two runs within one second share a run id here)
    check('per hour, another night (2099-01-11) with this --out: refused (M-STRAY, exit 2), the files and their night named; every '
          'file as before, only the record of the refused run added', rc == 2 and 'M-STRAY: ' in txt
          and all('%s (10h_%s)' % (f, NEW_NIGHT) in txt for f in ('frames_07.csv', 'hour_account.csv', 'out/forced_000.csv.gz'))
          and [os.path.basename(os.path.dirname(p)) for p in new] == ['_runs'],
          (rc, new, txt[-1500:]))
    os.rename(v46 + '.away', v46)
    rc, txt, rec, st, meas, _t = run('--resume')
    check('per hour, --resume after the night\'s frame appeared in the attempt: the frame list made again and the frame '
          'measured; the cell no longer refused',
          rc == 2 and 'resume frames: not skipped (identity_attempts changed)' in txt and st[('10h_46MHz', 'V')] == 'MEASURED'
          and meas.get(('10h_46MHz', 'V')) == v46 and 'hour.10h_46MHz' not in rec, (rc, st, meas, txt[-2000:]))
    ig = newer('10h_Green', 'I', '20990110T020000')
    rc, txt, rec, st, meas, _t = run('--resume')
    check('per hour, --resume after another attempt was published for a frame already measured: the new attempt\'s frame is '
          'listed and measured, not the superseded one',
          'resume frames: not skipped (identity_attempts changed)' in txt and meas.get(('10h_Green', 'I')) == ig
          and [a['att'] for a in rec['frames']['meta']['published_attempts'] if (a['cell'], a['stokes']) == ('10h_Green', 'I')]
          == ['20990110T020000'], (meas, txt[-2000:]))
    par = os.path.join(PARENTS, 'master_R075_10h_%s.gaul.csv')
    gen = json.load(open(par % 'Green' + '.gen.json'))
    with fits.open(os.path.join(COADD, '10h_Blue', 'coadd_final', 'I_deep_Taper_R075_Blue.fits'), memmap=False) as h:
        gen.update(master='I_deep_Taper_R075_Blue.fits', master_md5_data=hashlib.md5(np.ascontiguousarray(
            np.squeeze(h[0].data).astype(np.float32)).tobytes()).hexdigest())
    try:
        shutil.copy(par % 'Green', par % 'Blue')
        json.dump(gen, open(par % 'Blue' + '.gen.json', 'w'))
        was = shard_bytes()
        rc, txt, rec, st, _m, tabs = run('--resume')
        check('per hour, --resume after the parent catalogue of a refused cell (10h_Blue) appeared: the cell is listed and '
              'measured', 'resume frames: not skipped (identity_files changed)' in txt
              and (st[('10h_Blue', 'I')], st[('10h_Blue', 'V')]) == ('MEASURED', 'MEASURED') and 'hour.10h_Blue' not in rec
              and tabs == {'forced_000.csv.gz': ['10h_46MHz'], 'forced_001.csv.gz': ['10h_Blue'],
                           'forced_002.csv.gz': ['10h_Green']}, (st, tabs, txt[-2000:]))
        check('per hour, shard 1 was 10h_Green and is now 10h_Blue: its old tables and record are in quarantine, not '
              'overwritten; shard 0 (10h_46MHz as before) is not', stray() == {k: v for k, v in was.items() if '1.' in k}
              and len(stray()) == 4, sorted(stray()))
        gone = {k: att.pop(k) for k in list(att) if k[0] == '10h_46MHz'}
        was = shard_bytes()
        rc, txt, rec, st, _m, tabs = run('--resume')
        att.update(gone)
        check('per hour, a rerun with one cell fewer: every cell in one table; all three old shards, whose numbers are now of '
              'other cells or of none, are in quarantine as they were; the cell gone is MISSING, exit 2',
              rc == 2 and tabs == {'forced_000.csv.gz': ['10h_Blue'], 'forced_001.csv.gz': ['10h_Green']}
              and stray() == was and len(was) == 12
              and 'measure.shard_02' not in rec and st[('10h_46MHz', 'I')] == 'MISSING', (rc, tabs, sorted(stray()), st, txt[-2000:]))
        rc, txt, rec, st, meas, _t = run('--resume', '--stokes', 'I')
        check('per hour, --resume with another selection (--stokes I): the frame list made again; the hour is Stokes I alone',
              'resume frames: not skipped (identity_selection changed)' in txt and {S for _c, S in st} == {S for _c, S in meas}
              == {'I'} and st[('10h_46MHz', 'I')] == 'MEASURED', (st, meas, txt[-2000:]))
        # an engine that leaves one frame of the night out and says nothing
        good, bad = FAKES['frames'], os.path.join(FAKE_DIR, 'frames_drops_one.py')
        skip = "            rp = os.path.realpath(p)\n"
        assert FAKE_FRAMES.count(skip) == 1
        with open(bad, 'w') as fh:
            fh.write(FAKE_FRAMES.replace(skip, "            if (cell, S) == ('10h_Green', 'V'):\n                continue\n" + skip))
        shutil.rmtree(out)
        FAKES['frames'] = bad
        try:
            rc, txt, rec, st, meas, _t = run()
        finally:
            FAKES['frames'] = good
        t = [t for t in rec['frames']['tests'] if not t['passed']]
        check('per hour, a frame of the night the list engine neither lists nor refuses: the frame list is refused, naming '
              'it (no cell of its own: the chain item stops), and nothing is measured',
              rc == 2 and rec['frames']['status'] == 'refused' and not rec['frames'].get('cell')
              and [x['name'] for x in t] == ['frames.cells_listed_or_refused']
              and '10h_Green_V_' + NEW_NIGHT in t[0]['detail'] and not meas, (rc, t, meas, txt[-2000:]))
    finally:
        for p in (par % 'Blue', par % 'Blue' + '.gen.json'):
            if os.path.exists(p):
                os.remove(p)
        for d in made:
            shutil.rmtree(d)


def test_t6_printed_pb():
    """T6_arithmetic bounds |flux_pbcorr - value / pb| by the printed precision of value ('%.5g') and pb ('%.4f'): the
    9 real rows of 10h 2026-12-12 (lwacalim07 2026-12-17, pb 0.12-0.18) that the fixed 3e-4 relative bound refused pass,
    and the same rows with flux_pbcorr off by 3 bounds fail; on a forced table, such a row passes T6 and a row off by
    1.2e-3 of the quotient fails it."""
    real = [('-0.11551', '0.1724', '-0.67022'), ('0.010318', '0.1777', '0.058046'), ('-0.65937', '0.1414', '-4.6617'),
            ('-0.2033', '0.1263', '-1.6091'), ('-0.023111', '0.1414', '-0.16339'), ('0.043396', '0.1263', '0.34346'),
            ('0.27466', '0.1461', '1.8806'), ('0.020998', '0.1243', '0.16887'), ('-0.045967', '0.1461', '-0.31473')]
    dev = [abs(float(fp) - float(v) / float(pb)) for v, pb, fp in real]
    tol = [T.pbcorr_tol(fp, v, pb) for v, pb, fp in real]
    old = [T._sigfig_tol(fp) + abs(float(v) / float(pb)) * 3e-4 for v, pb, fp in real]
    off = [abs(float(fp) + 3 * t * (1 if float(fp) > 0 else -1) - float(v) / float(pb))
           for (v, pb, fp), t in zip(real, tol)]
    check('T6 bound: the 9 real rows within the printed-precision bound (the fixed 3e-4 bound refused all 9); each '
          'off by 3 bounds outside it', all(d <= t for d, t in zip(dev, tol)) and all(d > o for d, o in zip(dev, old))
          and all(o_ > t for o_, t in zip(off, tol)), list(zip(dev, tol, old)))
    H = list(T.FORCED_COLUMNS) + list(T.RADIO_COLUMNS) + list(T.ENTRY_COLUMNS)
    ix = {h: i for i, h in enumerate(H)}

    def one(fp):
        def fn(r):
            i = next(k for k, x in enumerate(r) if k and x[ix['kind']] == 'target' and x[ix['flux_pbcorr']])
            x = list(r[i])
            x[ix['value']], x[ix['pb']], x[ix['flux_pbcorr']] = '-0.2033', '0.1263', fp
            x[ix['snr']] = '%.3f' % (-0.2033 / float(x[ix['rms']]))
            r[i] = x
            return r
        return fn
    fl = os.path.join(DEEP_OUT, 'frames_07.csv')
    ctx = dict(frames_csv=fl, shard=0, nshards=4)
    fo = os.path.join(DEEP_OUT, 'out', 'forced_000.csv.gz')
    d = os.path.join(TMP, 't6_pb')
    res_ok = run_tests('photometry_table', _csv_rewrite(fo, os.path.join(d, 'ok', 'forced_000.csv.gz'), one('-1.6091'),
                                                        gz=True), **ctx)
    res_bad = run_tests('photometry_table', _csv_rewrite(fo, os.path.join(d, 'bad', 'forced_000.csv.gz'),
                                                         one('-1.6116'), gz=True), **ctx)
    check('T6 on a forced table: a row at pb 0.1263 printed from the unrounded quotient passes; flux_pbcorr off by '
          '1.2e-3 of the quotient fails', res_ok['T6_arithmetic']['passed'] and not res_bad['T6_arithmetic']['passed'],
          (res_ok['T6_arithmetic']['detail'], res_bad['T6_arithmetic']['detail']))


# ---------------------------------------------------------------------------------------------------------------------
# 5. snapshot end to end (REAL engines in place, py36)
# ---------------------------------------------------------------------------------------------------------------------

SNAP_OUT = os.path.join(SNAP, 'out')
WORK = os.path.join(TMP, 'work')


def test_snapshot_e2e():
    with syn_samples():
        snapshot_e2e()
    tp = os.path.join(SNAP_OUT, 'eval_T1', 'thresholds.csv')
    if os.path.exists(tp):
        cols, th = T.read_csv(tp)
        ok5, n5, det5 = T.threshold_classes_check(th, cols, 'gen5')
        ok, n, det = T.threshold_classes_check(th, cols, 'gen6')
        check('V2: the synthetic evaluation (stage1_gen5, no LPT) passes as generation 5 (8 rows: HWJ and 10 pc) and, read '
              'as generation 6, refuses naming exactly the four LPT classes (the engine records no dropped class)',
              ok5 and n5 == 8 and not ok and v2_lpt_only(det), (det5, det))


def snapshot_e2e():
    argv = ['photometry'] + SNAP_COMMON + ['--cells', SYN_SNAP_CELL, '--out', SNAP_OUT, '--work', WORK, '--eval-tag', 'T1',
                                           '--band-procs', '4']
    rc, txt = step(argv + ['--dry-run'])
    check('snapshot multi-stage --dry-run: evaluate planned from the measure stage of this run, exit 0, nothing written',
          rc == 0 and 'from the measure stage of this run' in txt and 'WOULD REFUSE' not in txt
          and not os.path.exists(SNAP_OUT), txt)
    t = time.time()
    rc, txt = step(argv)
    recs = records(SNAP_OUT)
    st = {k: v['status'] for k, v in recs.items()}
    want = {'measure.%s' % SYN_SNAP_CELL: 'done', 'evaluate.sb.T1': 'done', 'evaluate.wb.T1': 'done',
            'evaluate.zones.T1': 'done'}
    check('snapshot measure -> evaluate sb, wb -> zone flags (REAL snapshot_forced_phot.py / snapshot_forced_eval.py): '
          'exit 0 (%.0f s)' % (time.time() - t), rc == 0 and st == want, (st, txt[-3000:]))
    failed = {k: [t_['name'] for t_ in v['tests'] if not t_['passed']] for k, v in recs.items()}
    ntests = {k: len(v['tests']) for k, v in recs.items()}
    check('every content test of every output passed (%s)' % ntests, not any(failed.values()) and all(ntests.values()), failed)
    s1 = os.path.join(SNAP_OUT, S1, SYN_SNAP_CELL)
    npz = sorted(os.path.basename(p) for p in glob.glob(os.path.join(s1, 'forced_*.npz')))
    man = T.read_csv(os.path.join(s1, 'forced_manifest.csv'))[1]
    check('stage 1: 12 npz (2 samples x 3 bands x I,V), the merged manifest (12 ok cutouts, 1 skipped non-current target)',
          len(npz) == 12 and sum(r['status'] == 'ok' for r in man) == 12
          and sum(r['status'].startswith('skipped') for r in man) == 1, (npz, [r['status'] for r in man]))
    sb = T.read_csv(os.path.join(SNAP_OUT, 'eval_T1', 'thresholds.csv'))[1]
    g4 = T.read_csv(os.path.join(SNAP_OUT, 'eval_T1', 'targets_ge4.csv'))[1]
    wb = T.read_csv(os.path.join(SNAP_OUT, 'eval_wb_T1', 'targets_ge4.csv'))[1]
    rf = T.read_csv(os.path.join(SNAP_OUT, 'refused_cells_wb_T1.csv'))[1]
    pin = [r['cell'] for r in T.read_csv(CFG.photometry_evaluate.REFUSED_CELLS['snapshot'])[1]]
    check('evaluations: 8 threshold rows, the injected HWJ source listed in the sb (64/73 MHz) and wb (Blue) lists; the '
          'refused-cell list keeps the pinned file\'s order (production reserve :140-141)',
          len(sb) == 8 and g4 and wb and {r['band'] for r in wb} == {'Blue'} and [r['cell'] for r in rf] == pin,
          (len(sb), len(g4), len(wb), [r['cell'] for r in rf]))
    code = recs['measure.%s' % SYN_SNAP_CELL]['meta'].get('legacy_code') or {}
    check('the measure record names the in-place engine code (child fingerprint)',
          any(k.endswith('snapshot_forced_phot.py') for k in code) and any(k.endswith('phase3_snapshot_cutouts.py')
                                                                           for k in code), list(code)[:5])
    with patched(record, git_commit=lambda path: 'abc1234'):
        step(argv)
        rc, txt = step(argv + ['--resume'])
    check('--resume (clean tree): measure and both evaluations skipped (zone flags recomputed)',
          rc == 0 and txt.count(': skipped (') == 3, txt[-1500:])
    rc, txt = step(['photometry'] + SNAP_COMMON + ['--stages', 'measure', '--cells', '18h_2025-04-15', '--out', SNAP_OUT,
                                                    '--work', WORK])
    why = records(SNAP_OUT).get('measure.18h_2025-04-15', {}).get('reason', '')
    check('SM-NOCUT: a cell without HWJ / 10 pc cutouts is NO INPUT (exit 3)', rc == 3 and 'SM-NOCUT' in why, (why, txt))
    rc, txt = step(['photometry'] + SNAP_COMMON + ['--stages', 'measure', '--cells', SYN_SNAP_CELL, '--scopes', '64MHz',
                                                    '--out', SNAP_OUT, '--work', WORK])
    check('SM-SUBSET: a band subset over a full-band manifest refuses (exit 2)', rc == 2 and 'SM-SUBSET' in txt, txt)
    stale = os.path.join(s1, 'forced_25pc_64MHz_I.npz')
    shutil.copy(os.path.join(s1, 'forced_HWJ_64MHz_I.npz'), stale)
    meas = ['photometry'] + SNAP_COMMON + ['--stages', 'measure', '--cells', SYN_SNAP_CELL, '--out', SNAP_OUT,
                                           '--work', WORK, '--band-procs', '4']
    rc, txt = step(meas)
    check('SM-STALE: an npz of a measured band this measurement did not write refuses (exit 2)',
          rc == 2 and 'SM-STALE' in txt and os.path.exists(stale), txt)
    h0 = hashlib.sha256(open(stale, 'rb').read()).hexdigest()
    rc, txt = step(meas + ['--fresh'])
    q = glob.glob(os.path.join(SNAP_OUT, 'quarantine_superseded_photometry_*', SYN_SNAP_CELL, 'forced_25pc_64MHz_I.npz'))
    mrow = T.read_csv(glob.glob(os.path.join(SNAP_OUT, 'quarantine_superseded_photometry_*', 'MANIFEST_sha256.csv'))[0])[1] \
        if q else []
    check('SM-STALE --fresh: the stale file moved to a quarantine directory with its sha256 in the manifest (not deleted)',
          rc == 0 and not os.path.exists(stale) and q and mrow and mrow[0]['sha256'] == h0, (txt[-800:], q, mrow))
    ev = ['photometry'] + SNAP_COMMON + ['--stages', 'evaluate', '--out', SNAP_OUT, '--eval-tag', 'T2']
    rc, txt = step(ev + ['--cells', '%s,%s' % (SYN_SNAP_CELL, pin[0])])
    check('SE-LISTED: a selected cell that is listed refused refuses the evaluation (exit 2)', rc == 2 and 'SE-LISTED' in txt,
          txt)
    bare = os.path.join(SNAP_OUT, S1, '18h_2025-04-16')
    os.makedirs(bare)
    rc, txt = step(ev)
    os.rmdir(bare)
    check('SE-DONE: a stage-1 cell without a done measure record or manifest refuses the evaluation (exit 2)',
          rc == 2 and 'SE-DONE' in txt and '18h_2025-04-16' in txt, txt)
    rc, txt = step(['photometry'] + SNAP_COMMON + ['--stages', 'evaluate', '--out', os.path.join(TMP, 'empty')])
    check('SE-NONE: no stage-1 cell refuses (exit 2)', rc == 2 and 'SE-NONE' in txt, txt)
    # --refused-cells KIND=FILE (replay of a production evaluation's per-kind list) and --survey-cells (a RULED key)
    prod = CFG.photometry.OUT_ROOT['snapshot']
    rwb = os.path.join(prod, 'refused_cells_wb_20261007.csv')
    if not os.path.exists(rwb):
        print('skip  --refused-cells replay (%s not readable here)' % rwb)
        return
    short = os.path.join(TMP, 'refused_wb_short.csv')
    open(short, 'w').write('cell,reason\n')
    rc, txt = step(ev + ['--kinds', 'wb', '--cells', '%s,%s' % (SYN_SNAP_CELL, pin[0]), '--refused-cells', 'wb=%s' % short,
                         '--dry-run'])
    check('SE-LISTED: a --refused-cells list that omits a selected pinned refused cell refuses (dry run, exit 2)',
          rc == 2 and 'omits the pinned refused cell' in txt, txt)
    t = time.time()
    rc, txt = step(['photometry'] + SNAP_COMMON + ['--stages', 'evaluate', '--out', SNAP_OUT, '--eval-tag', 'T3', '--kinds',
                                                    'wb', '--refused-cells', 'wb=%s' % rwb, '--survey-cells', '300'])
    r3 = records(SNAP_OUT).get('evaluate.wb.T3', {})
    ov = [o for o in r3.get('config_overrides') or [] if o[0] == 'photometry_evaluate.SURVEY_CELLS[snapshot]']
    th3 = T.read_csv(os.path.join(SNAP_OUT, 'eval_wb_T3', 'thresholds.csv'))[1] if r3 else []
    same = r3 and open(os.path.join(SNAP_OUT, 'eval_wb_T3', 'refused_cells.csv'), 'rb').read() == open(
        os.path.join(prod, 'eval_wb_20261007', 'refused_cells.csv'), 'rb').read()
    check('--refused-cells wb=<the 2026-10-07 list> is passed to the engine as written (refused_cells.csv byte-identical '
          'to production eval_wb_20261007); --survey-cells 300 is a recorded config override (non-production out) that '
          'reaches the engine (%.0f s)' % (time.time() - t),
          rc == 0 and r3.get('status') == 'done' and same and r3['meta'].get('refused_cells_file') == rwb and ov
          and 'non-production out' in str(ov[0][4]) and th3 and all('(300 cells / 1 here)' in r['survey_note'] for r in th3),
          (rc, r3.get('status'), r3.get('reason'), same, ov, [r['survey_note'] for r in th3][:1], txt[-1200:]))
    had = os.path.exists(os.path.join(prod, '_records'))
    rc, txt = step(['photometry'] + SNAP_COMMON + ['--stages', 'evaluate', '--out', prod, '--survey-cells', '300',
                                                    '--dry-run'])
    check('--survey-cells other than the config value refuses into the production root without --ruling-for '
          '(RULED key; dry run, exit 2, nothing written)', rc == 2 and 'SURVEY_CELLS' in txt and 'carries a ruling' in txt
          and os.path.exists(os.path.join(prod, '_records')) == had, txt)


# ---------------------------------------------------------------------------------------------------------------------
# 6. negative: every content test fails on a corrupted copy
# ---------------------------------------------------------------------------------------------------------------------

NEG = os.path.join(TMP, 'neg')


def _csv_rewrite(src, dst, fn, gz=False):
    op = (lambda p, m: gzip.open(p, m + 't', newline='')) if gz else (lambda p, m: open(p, m, newline=''))
    with op(src, 'r') as f:
        rows = list(csv.reader(f))
    rows = fn(rows)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with op(dst, 'w') as f:
        csv.writer(f).writerows(rows)
    return dst


def neg(cls, test, path, **ctx):
    res = run_tests(cls, path, **ctx)
    r = res.get(test)
    return r is not None and not r['passed'], (r or {}).get('detail')


def negative_snapshot_eval(evs, ctx):
    """The synthetic snapshot evaluation passes every test and each corrupted copy fails its test (under syn_samples)."""
    ok, bad = all_pass('photometry_eval', evs, **ctx)
    check('snapshot evaluation original passes G, V1, V2, Z1, S', ok, bad)
    th_h = T.read_csv(os.path.join(evs, 'thresholds.csv'))[0]
    g4_h = T.read_csv(os.path.join(evs, 'targets_ge4.csv'))[0]
    ih = th_h.index('thr_here')

    def one_step_off(v):        # the production grid test's mutant 'a threshold one step off' (nan -> the grid bottom)
        return '3.0' if v == 'nan' else '%.2f' % (float(v) + 0.05)
    scases = [('E1_thresholds_or_G_grid', 'thresholds.csv',
               lambda r: [r[0]] + [x[:ih] + [one_step_off(x[ih])] + x[ih + 1:] for x in r[1:]]),
              ('E2_lists_or_V1_kind_exclusions', 'targets_ge4.csv',
               lambda r: [r[0], r[1][:g4_h.index('band')] + ['Full'] + r[1][g4_h.index('band') + 1:]] + r[2:]),
              ('E3_exceedance_or_V2_rows', 'thresholds.csv', lambda r: r[:-1]),
              ('Z1_zones', 'targets_ge4.csv',
               lambda r: [r[0], r[1][:g4_h.index('screen')] + ['zone' if r[1][g4_h.index('screen')] == 'clean' else 'clean']
                          + r[1][g4_h.index('screen') + 1:]] + r[2:]),
              ('Z1_zones', 'targets_ge4.csv', lambda r: r[:1])]
    for test, fname, fn in scases:
        e2 = os.path.join(NEG, 'eval_T1')
        shutil.rmtree(e2, ignore_errors=True)
        shutil.copytree(evs, e2)
        _csv_rewrite(os.path.join(evs, fname), os.path.join(e2, fname), fn)
        f_, det = neg('photometry_eval', test, e2, **ctx)
        check('negative %s fails on a corrupted snapshot evaluation (%s)' % (test, fname), f_, det)


def test_negative():
    # ---- deep frame list (frames_07.csv), stage list
    fl = os.path.join(DEEP_OUT, 'frames_07.csv')
    ok, bad = all_pass('photometry_frame_list', fl, coadd_root=COADD)
    check('frame list original passes FL1-FL6', ok, bad)
    d = os.path.join(NEG, 'fl')
    hdr = T.read_csv(fl)[0]
    iv = hdr.index('thermnoi')
    cases = [('FL1_header', lambda r: [x[:-1] for x in r], {}),
             ('FL2_frames', lambda r: r + [r[1]], {}),
             ('FL3_pb_by_weighting', lambda r: [r[0]] + [x[:5] + [x[5].replace('PB_deep_R075_', 'PB_deep_')] + x[6:]
                                                         for x in r[1:]], {}),
             ('FL5_thermnoi', lambda r: [r[0]] + [x[:iv] + ['9.99' if x[3] == 'V' else x[iv]] for x in r[1:]], {}),
             ('FL6_refused_cells', lambda r: r, {'refused_cells': ['10h_46MHz']}),
             ('FL6_refused_cells', lambda r: r, {'refused_stokes_i_cells': ['10h_46MHz']})]
    for i, (test, fn, ctx) in enumerate(cases):
        p = _csv_rewrite(fl, os.path.join(d, str(i), 'frames_07.csv'), fn)
        f_, det = neg('photometry_frame_list', test, p, coadd_root=COADD, **ctx)
        check('negative %s fails on a corrupted frame list (%s)' % (test, ctx or 'rewritten rows'), f_, det)
    # deep_forced_frames.py:50-51: without its Robust -0.75 PB map each Stokes I frame of a cell is refused and its V
    # rows stay listed - FL6 accepts exactly that
    p = _csv_rewrite(fl, os.path.join(d, 'vonly', 'frames_07.csv'),
                     lambda r: [r[0]] + [x for x in r[1:] if not (x[0] == '10h' and x[1] == '46MHz' and x[3] == 'I')])
    res = run_tests('photometry_frame_list', p, coadd_root=COADD, refused_stokes_i_cells=['10h_46MHz'])
    check('FL6: a cell whose Stokes I frames were refused (no I PB map) with its V rows listed passes',
          res['FL6_refused_cells']['passed'], res['FL6_refused_cells']['detail'])
    pd_ = os.path.join(d, 'parents')
    shutil.copytree(PARENTS, pd_)
    g = json.load(open(os.path.join(pd_, 'master_R075_10h_46MHz.gaul.csv.gen.json')))
    g['master_md5_data'] = '0' * 32
    json.dump(g, open(os.path.join(pd_, 'master_R075_10h_46MHz.gaul.csv.gen.json'), 'w'))
    ip = hdr.index('parent_path')
    p = _csv_rewrite(fl, os.path.join(d, 'fl4', 'frames_07.csv'),
                     lambda r: [r[0]] + [x[:ip] + [x[ip].replace(PARENTS, pd_)] + x[ip + 1:] for x in r[1:]])
    with patched(CFG.photometry_frames, FL4_DIGEST_CELLS=10):
        f_, det = neg('photometry_frame_list', 'FL4_parents', p, coadd_root=COADD)
    check('negative FL4_parents fails when a parent catalogue was built on another master generation', f_, det)
    sd = os.path.join(d, 'stage')
    os.makedirs(sd)
    rows = [['lst', 'band', 'date', 'stokes', 'path', 'pb_path', 'parent_path', 'weights_path', 'thermnoi'],
            ['10h', '46MHz', '2099-01-01', 'I', '/data07/x/a.fits', '/data07/x/pb.fits', '/data07/x/p.csv', '', '']]
    _csv_rewrite(fl, os.path.join(sd, 'frames_07.csv'), lambda r: rows)
    sl = os.path.join(sd, 'stage_list.txt')
    open(sl, 'w').write('\n'.join(sorted(['/data07/x/a.fits', '/data07/x/pb.fits', '/data07/x/p.csv'])) + '\n')
    ok, bad = all_pass('photometry_stage_list', sl)
    open(sl, 'w').write('\n'.join(['/data07/x/pb.fits', '/data07/x/a.fits', '/data07/x/p.csv', '/data07/y.fits']) + '\n')
    f_, det = neg('photometry_stage_list', 'SL1_paths', sl)
    check('stage list: original passes SL1, an unsorted list with a path the frame list does not name fails', ok and f_,
          (bad, det))
    # ---- deep table, blank null, admission, evaluation
    out = os.path.join(NEG, 'deep_out')
    shutil.copytree(os.path.join(DEEP_OUT, 'out'), out)
    shutil.rmtree(os.path.join(out, 'eval'))
    fo = os.path.join(DEEP_OUT, 'out', 'forced_000.csv.gz')
    ctx = dict(frames_csv=fl, shard=0, nshards=4)
    ok, bad = all_pass('photometry_table', fo, **ctx)
    check('forced table original passes T1-T8', ok, bad)
    H = list(T.FORCED_COLUMNS) + list(T.RADIO_COLUMNS) + list(T.ENTRY_COLUMNS)
    ix = {h: i for i, h in enumerate(H)}

    def first_target(r, fn):
        i = next(k for k, x in enumerate(r) if k and x[ix['kind']] == 'target')
        r[i] = fn(list(r[i]))
        return r

    def ge4(r, fn):
        for k, x in enumerate(r):
            if k and x[ix['kind']] == 'target' and abs(float(x[ix['snr']])) >= 4:
                r[k] = fn(list(x))
                return r
        raise AssertionError('no |S/N| >= 4 row')

    def t4(x):
        x[ix['value']] = '%.5g' % (float(x[ix['value']]) * 1.5)
        x[ix['snr']] = '%.3f' % (float(x[ix['value']]) / float(x[ix['rms']]))
        if x[ix['flux_pbcorr']]:
            x[ix['flux_pbcorr']] = '%.5g' % (float(x[ix['value']]) / float(x[ix['pb']]))
        return x
    tcases = [('T1_header', lambda r: [r[0][:-1] + ['target_decl']] + r[1:]),
              ('T2_entry_join', lambda r: [r[0], r[2], r[1]] + r[3:]),
              ('T3_radio_record', lambda r: ge4(r, lambda x: x[:ix['pos_kind']] + [''] + x[ix['pos_kind'] + 1:])),
              ('T4_remeasure', lambda r: [r[0]] + [t4(list(x)) if x[ix['kind']] == 'target' else x for x in r[1:]]),
              ('T5_floors_exclusions', lambda r: first_target(r, lambda x: x[:ix['elev']] + ['10.00'] + x[ix['elev'] + 1:])),
              ('T6_arithmetic', lambda r: first_target(r, lambda x: x[:ix['snr']] + ['99.000'] + x[ix['snr'] + 1:]))]
    # the engine until 2026-12-22: the Stokes V rows on the Stokes I map (make_deep: 0.80 / 0.83 at the map level), flux_pbcorr
    # consistent with the printed pb, so T6 passes and only T7 fails
    def v_on_i_map(r):
        on = {(x[ix['sample']], x[ix['target_ra']], x[ix['target_dec']], x[ix['date']], x[ix['lst']], x[ix['band']]):
              x[ix['pb']] for x in r[1:] if x[ix['kind']] == 'target' and x[ix['stokes']] == 'I'}
        for x in r[1:]:
            if x[ix['kind']] == 'target' and x[ix['stokes']] == 'V':
                pb = x[ix['pb']] = on[(x[ix['sample']], x[ix['target_ra']], x[ix['target_dec']], x[ix['date']], x[ix['lst']],
                                       x[ix['band']])]
                x[ix['flux_pbcorr']] = '%.5g' % (float(x[ix['value']]) / float(pb)) if float(pb) > 0.1 else ''
        return r
    p = _csv_rewrite(fo, os.path.join(out, 'forced_000.csv.gz'), v_on_i_map, gz=True)
    res = run_tests('photometry_table', p, **ctx)
    check('negative T7_beam_map fails, and T1-T6 and T8 pass, when the Stokes V rows are corrected with the Stokes I map',
          [k for k, v in res.items() if not v['passed']] == ['T7_beam_map'],
          {k: v['detail'] for k, v in res.items() if not v['passed']})
    for test, fn in tcases:
        p = _csv_rewrite(fo, os.path.join(out, 'forced_000.csv.gz'), fn, gz=True)
        f_, det = neg('photometry_table', test, p, **ctx)
        check('negative %s fails on a corrupted forced table' % test, f_, det)

    # truncated tables (the review of 2026-12-22): T1-T7 judge the rows there are, T8 the rows there should be, A1 the counts
    def drop(what):
        def fn(r):
            seen, keep = 0, [r[0]]
            for x in r[1:]:
                hit = what(x)
                seen += hit
                if not hit:
                    keep.append(x)
            assert seen, 'nothing to drop'
            return keep
        return fn
    name2, last_v = DEEP_TARGETS[1][1], ('V', DATES[3])
    truncated = [
        ('one of the two targets, in every frame', lambda x: x[ix['target']] == name2),
        ('one Stokes V target of one night', lambda x: x[ix['target']] == name2 and (x[ix['stokes']], x[ix['date']]) == last_v),
        ('every control row', lambda x: x[ix['kind']] == 'control'),
        ('one control row', lambda x: x[ix['kind']] == 'control' and (x[ix['stokes']], x[ix['date']]) == last_v
         and x[ix['target']] == name2 and x[ix['ctrl']] == '5'),
        ('every row of one admitted Stokes V frame', lambda x: (x[ix['stokes']], x[ix['date']]) == last_v),
        ('every row of the table', lambda x: True)]
    a0 = os.path.join(out, 'frames_000.csv')
    for what, hit in truncated:
        p = _csv_rewrite(fo, os.path.join(out, 'forced_000.csv.gz'), drop(hit), gz=True)
        res = run_tests('photometry_table', p, **ctx)
        ra_ = run_tests('photometry_admission', a0, **ctx)
        check('truncated table (%s missing): T8_complete and A1_admission fail' % what,
              not res['T8_complete']['passed'] and not ra_['A1_admission']['passed'],
              (res['T8_complete']['detail'], ra_['A1_admission']['detail']))
    shutil.copy(fo, os.path.join(out, 'forced_000.csv.gz'))
    bo = os.path.join(DEEP_OUT, 'out', 'blank_000.csv')
    ok, bad = all_pass('photometry_blank_null', bo)
    p = _csv_rewrite(bo, os.path.join(out, 'blank_000.csv'), lambda r: [r[0]] + [x[:5] + [x[5], str(int(x[5]) + 1)] + x[7:]
                                                                                  for x in r[1:]])
    f_, det = neg('photometry_blank_null', 'B1_counts', p)
    check('blank null: original passes B1, counts increasing with |S/N| fail', ok and f_, (bad, det))
    for what, fn in (('header only', lambda r: r[:1]), ('one admitted frame missing', lambda r: r[:-1])):
        p = _csv_rewrite(bo, os.path.join(out, 'blank_000.csv'), fn)
        f_, det = neg('photometry_blank_null', 'B1_counts', p)
        check('blank null: %s fails B1' % what, f_, det)
    shutil.copy(bo, os.path.join(out, 'blank_000.csv'))
    ao = os.path.join(DEEP_OUT, 'out', 'frames_000.csv')
    ok, bad = all_pass('photometry_admission', ao, **ctx)
    p = _csv_rewrite(ao, os.path.join(out, 'frames_000.csv'),
                     lambda r: [r[0]] + [x[:5] + ['0', 'cloudy', '0', '0'] if k == 0 else x for k, x in enumerate(r[1:])])
    f_, det = neg('photometry_admission', 'A1_admission', p, **ctx)
    check('admission: original passes A1, a refusal with an unknown reason fails', ok and f_, (bad, det))
    with open(ao, newline='') as f:
        ia = [k for k, r in enumerate(csv.reader(f)) if r[5] == '1'][0]      # an admitted frame (the first and last are refused)
    for what, fn in (('a target count one too high',
                      lambda r: r[:ia] + [r[ia][:7] + [str(int(r[ia][7]) + 1)] + r[ia][8:]] + r[ia + 1:]),
                     ('a control count one too high', lambda r: r[:ia] + [r[ia][:8] + [str(int(r[ia][8]) + 1)]] + r[ia + 1:]),
                     ('no frame', lambda r: r[:1])):
        p = _csv_rewrite(ao, os.path.join(out, 'frames_000.csv'), fn)
        f_, det = neg('photometry_admission', 'A1_admission', p, **ctx)
        check('admission: %s fails A1' % what, f_, det)
    p = _csv_rewrite(ao, os.path.join(out, 'frames_000.csv'), lambda r: r[:ia] + r[ia + 1:])
    f_, det = neg('photometry_admission', 'A1_admission', p)        # without the frame list, which would name the lost frame
    check('admission: table rows of a frame the admission file does not name fail A1',
          f_ and 'table rows of frames not admitted here' in det, det)
    shutil.copy(ao, os.path.join(out, 'frames_000.csv'))
    evo = os.path.join(DEEP_OUT, 'out', 'eval')
    ok, bad = all_pass('photometry_eval', evo)
    check('deep evaluation original passes E1-E4', ok, bad)
    ecases = [('E1_thresholds_or_G_grid', 'thresholds.csv',
               lambda r: [r[0]] + [x[:5] + ['%.2f' % (float(x[5]) + 0.5)] + x[6:] for x in r[1:]]),
              ('E2_lists_or_V1_kind_exclusions', 'targets_ge4.csv', lambda r: r[:-1]),
              ('E3_exceedance_or_V2_rows', 'exceedance.csv', lambda r: [r[0], r[1][:4] + [str(int(r[1][4]) + 7)] + r[1][5:]]
               + r[2:])]
    for test, fname, fn in ecases:
        e2 = os.path.join(out, 'eval')
        shutil.rmtree(e2, ignore_errors=True)
        shutil.copytree(evo, e2)
        _csv_rewrite(os.path.join(evo, fname), os.path.join(e2, fname), fn)
        f_, det = neg('photometry_eval', test, e2)
        check('negative %s fails on a corrupted deep evaluation (%s)' % (test, fname), f_, det)
    # ---- snapshot npz, manifest, evaluation, cutout, zone flags
    s1 = os.path.join(SNAP_OUT, S1, SYN_SNAP_CELL)
    nz = os.path.join(s1, 'forced_HWJ_64MHz_I.npz')
    ok, bad = all_pass('photometry_snapshot_npz', nz, cutout_root=CUTS)
    check('snapshot npz original passes N1-N5', ok, bad)
    z = dict(np.load(nz, allow_pickle=False))
    nd = os.path.join(NEG, 'stage1', SYN_SNAP_CELL)
    os.makedirs(nd)

    def put(name, **chg):
        zz = dict(z)
        for k, v in chg.items():
            if v is None:
                zz.pop(k)
            else:
                zz[k] = v
        p = os.path.join(nd, name)
        np.savez_compressed(p, **zz)
        return p
    v10 = z['val10'].copy()
    v10[:, 0, :] += 1.0
    # each corruption is written when its case runs (ONE file name: N4 / N5 read sample, band and Stokes from it)
    ncases = [('N1_shapes', lambda: put('forced_HWJ_64MHz_I.npz', bn=None)),
              ('N1_shapes', lambda: put('forced_HWJ_64MHz_I.npz', val1=z['val1'][:, :, :-1])),
              ('N2_blocks', lambda: put('forced_HWJ_64MHz_I.npz', bn=z['bn'] + 1)),
              ('N3_ring', lambda: put('forced_HWJ_64MHz_I.npz', ring_beams=z['ring_beams'] + 4.5)),
              ('N4_remeasure', lambda: put('forced_HWJ_64MHz_I.npz', val10=v10)),
              ('N5_names', lambda: put('forced_HWJ_64MHz_I.npz',
                                       names=np.array(['Nobody_%d' % i for i in range(len(z['names']))])))]
    for test, mk in ncases:
        p = mk()
        f_, det = neg('photometry_snapshot_npz', test, p, cutout_root=CUTS)
        check('negative %s fails on a corrupted stage-1 npz' % test, f_, det)
        if test != 'N5_names':
            np.savez_compressed(p, **z)
    mp = os.path.join(s1, 'forced_manifest.csv')
    ok, bad = all_pass('photometry_manifest', mp)
    check('snapshot manifest original passes M1-M3', ok, bad)
    for name in os.listdir(s1):
        if name.endswith('.npz'):
            shutil.copy(os.path.join(s1, name), os.path.join(nd, name))
    mcases = [('M1_statuses', lambda r: [r[0], r[1][:1] + ['weird'] + r[1][2:]] + r[2:]),
              ('M2_completion', lambda r: r + [[r[1][0], 'REFUSED: header CELL x', '', '']]),
              ('M3_coverage', lambda r: [r[0]] + [x for x in r[1:] if x[1] != 'ok'] + [x for x in r[1:] if x[1] == 'ok'][1:])]
    for test, fn in mcases:
        p = _csv_rewrite(mp, os.path.join(nd, 'forced_manifest.csv'), fn)
        f_, det = neg('photometry_manifest', test, p)
        check('negative %s fails on a corrupted manifest' % test, f_, det)
    evs = os.path.join(SNAP_OUT, 'eval_T1')
    ctx = dict(stage1=os.path.join(SNAP_OUT, S1), procs=1)
    with syn_samples():
        negative_snapshot_eval(evs, ctx)
    proto = os.path.join(NEG, 'proto', SYN_SNAP_CELL)
    os.makedirs(proto)
    for b, st_ in (('64MHz', 'I'), ('82MHz', 'I')):
        json.dump({'photometry_cutout_cubes': 40}, open(os.path.join(proto, 'runinfo_%s_%s_median.json' % (b, st_)), 'w'))
    bad_s = T.stage1_cell((SYN_SNAP_CELL, 'sb', os.path.join(SNAP_OUT, S1), os.path.dirname(proto)))[0]
    check('negative S fails: a searched band (82 MHz, 40 cutout cubes) without stage 1, and stage 1 older than its search '
          'runinfo', any('without stage 1' in b for b in bad_s) and any('older than its search' in b for b in bad_s), bad_s)
    # S over the snapshot tier's measured samples (photometry.SAMPLES_MEASURED['snapshot'], LPT since 2026-11-18): a cell whose
    # manifest lists ok LPT cutouts of 64 MHz I without forced_LPT_64MHz_I.npz fails; with it, the cell passes
    s1c, s1p = os.path.join(NEG, 's1_lpt'), os.path.join(NEG, 'proto_lpt')
    os.makedirs(os.path.join(s1c, SYN_SNAP_CELL))
    os.makedirs(os.path.join(s1p, SYN_SNAP_CELL))
    ri = os.path.join(s1p, SYN_SNAP_CELL, 'runinfo_64MHz_I_median.json')
    json.dump({'photometry_cutout_cubes': 40}, open(ri, 'w'))
    os.utime(ri, (time.time() - 3600, time.time() - 3600))
    with open(os.path.join(s1c, SYN_SNAP_CELL, 'forced_manifest.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['file', 'status'])
        w.writerows([['/c/%s/64MHz/Obj_%s/Obj_%s_64MHz_I.fits' % (s_, s_, s_), 'ok'] for s_ in ('HWJ', '10pc', 'LPT')])
    for s_ in ('HWJ', '10pc'):
        open(os.path.join(s1c, SYN_SNAP_CELL, 'forced_%s_64MHz_I.npz' % s_), 'wb').close()
    bad_l = T.stage1_cell((SYN_SNAP_CELL, 'sb', s1c, s1p))[0]
    open(os.path.join(s1c, SYN_SNAP_CELL, 'forced_LPT_64MHz_I.npz'), 'wb').close()
    good_l = T.stage1_cell((SYN_SNAP_CELL, 'sb', s1c, s1p))[0]
    check('negative S fails: a stage-1 cell whose manifest lists ok LPT cutouts (64 MHz I) without forced_LPT_64MHz_I.npz '
          '(the HWJ and 10 pc files present); with the LPT file it passes',
          bad_l == ['measured sample without its stage-1 file %s LPT 64MHz I' % SYN_SNAP_CELL] and good_l == [], (bad_l, good_l))
    cut = sorted(p for p in glob.glob(os.path.join(CUTS, 'HWJ', '64MHz', '*', '*_I.fits'))
                 if '/Not_A_Current_Target/' not in p)[-1]      # (that copy's OBJECT card names the real target: C3 fails)
    ok, bad = all_pass('photometry_cutout', cut)
    from astropy.io import fits
    cc = os.path.join(NEG, 'cut', 'HWJ', '64MHz', os.path.basename(os.path.dirname(cut)), os.path.basename(cut))
    os.makedirs(os.path.dirname(cc))
    with fits.open(cut) as h:
        h[0].header['CDELT2'] = 0.05
        h.writeto(cc)
    f_, det = neg('photometry_cutout', 'C1_C4_cube', cc)
    check('cutout: a synthetic cutout passes C1-C4; a wrong pixel scale fails', ok and f_, (bad, det))
    zf = os.path.join(SNAP_OUT, CFG.photometry_evaluate.ZONE_FLAGS_FILE.format(tag='T1'))
    ok, bad = all_pass('photometry_zone_flags', zf)
    zh = T.read_csv(zf)[0]
    p = _csv_rewrite(zf, os.path.join(NEG, os.path.basename(zf)),
                     lambda r: [r[0], r[1][:-1] + ['zone' if r[1][-1] == 'clean' else 'clean']] + r[2:])
    f_, det = neg('photometry_zone_flags', 'ZF1_rows', p)
    check('zone flags: original passes ZF1, a row whose recomputed screen differs fails', ok and f_ and zh == list(
        T.ZONE_FLAG_COLUMNS), (bad, det))


# ---------------------------------------------------------------------------------------------------------------------
# 7. real production products (read only) and dry runs on real items
# ---------------------------------------------------------------------------------------------------------------------

def pin_scope_checks(prod, g4):
    """The pinned refused-cell list (corrupt generation-4 cutouts) per cell on the real generation-4 and the served stage 1
    (prod = the snapshot OUT_ROOT, g4 = generation 4's stage 1; served: REAL_STAGE1, generation 6 since 2026-11-27, which
    measured all 4 pinned cells - generation 5 measured 3), plus falsifiers on copies of one manifest."""
    pin = [r['cell'] for r in T.read_csv(CFG.photometry_evaluate.REFUSED_CELLS['snapshot'])[1]]
    g4root = KS.pin_generation_root()
    g4man = [r['file'] for cl in pin for mp in glob.glob(os.path.join(g4, cl, 'forced_manifest*.csv'))
             for r in T.read_csv(mp)[1]]
    check('the pinned list\'s generation (photometry.RETIRED_CUTOUT_ROOTS[0] = %s) is the root of every file the pinned '
          'cells\' generation-4 manifests name (%d files)' % (g4root, len(g4man)),
          g4man and all(f.startswith(g4root.rstrip('/') + '/') for f in g4man), g4man[:2])
    gs = CFG.photometry.GENERATIONS['snapshot']
    have = [cl for cl in pin if os.path.isfile(os.path.join(REAL_STAGE1, cl, 'forced_manifest.csv'))]
    lifted = KS.pin_lifted(REAL_STAGE1, pin)
    check('%s (the served stage 1, %s): the pinned cells it measured (%d of %d: %s) are lifted, as production\'s '
          '%s evaluation evaluated them; a pinned cell without a served stage 1 keeps the pin'
          % (gs, S1, len(have), len(pin), have, gs), have and lifted == set(have), (have, lifted))
    if not have:
        return
    sel = sorted(have + [REAL_SNAP_CELL])
    dflt = {k: [cl for cl in KS.refused_for(k, {}, REAL_STAGE1, sel)[0] if cl in pin] for k in ('sb', 'wb')}
    check('%s, default lists: only the pinned cells without a served stage 1 stay listed (%s)' % (gs, dflt),
          dflt == {k: [cl for cl, _ in KS.refused_list(k) if cl not in have] for k in ('sb', 'wb')}, dflt)
    ref_g5 = {k: os.path.join(prod, 'refused_cells_%s_%s.csv' % (k, gs)) for k in ('sb', 'wb')}
    try:
        ok = all(KS.refused_for(k, ref_g5, REAL_STAGE1, sel)[1] == ref_g5[k] for k in ('sb', 'wb'))
    except KS.Refusal as e:
        ok = str(e)
    check('%s: production\'s own per-kind refused lists (refused_cells_<kind>_%s.csv, which name no pinned cell) are '
          'accepted as given' % (gs, gs), ok is True, ok)
    check('generation 4 (%s): no pinned cell is lifted' % g4, KS.pin_lifted(g4, pin) == set(), KS.pin_lifted(g4, pin))
    work = os.path.join(TMP, 'pin_lift')
    shutil.rmtree(work, ignore_errors=True)
    rows = open(os.path.join(REAL_STAGE1, have[0], 'forced_manifest.csv')).read().splitlines(True)
    cut = CFG.photometry.CUTOUT_ROOTS['snapshot']

    def stage(name, manifests):
        d = os.path.join(work, name, have[0])
        os.makedirs(d)
        for fn, text in manifests.items():
            open(os.path.join(d, fn), 'w').write(text)
        return os.path.dirname(d)

    mixed = stage('mixed', {'forced_manifest.csv': ''.join(rows[:-1] + [rows[-1].replace(cut, g4root, 1)])})
    sub = stage('subset', {'forced_manifest.csv': ''.join(rows),
                           'forced_manifest_wb.csv': rows[0] + rows[-1].replace(cut, g4root, 1)})
    os.symlink(g4root, os.path.join(work, 'link_g4'))
    link = stage('link', {'forced_manifest.csv': rows[0] + rows[-1].replace(cut, os.path.join(work, 'link_g4'), 1)})
    adhoc = stage('adhoc', {'forced_manifest.csv': rows[0] + rows[-1].replace(cut, os.path.join(work, 'adhoc'), 1)})
    empty = os.path.join(work, 'none')
    os.makedirs(os.path.join(empty, have[0]))
    got = {n: KS.pin_lifted(d, [have[0]]) for n, d in (('mixed', mixed), ('subset', sub), ('link', link),
                                                         ('adhoc', adhoc), ('none', empty))}
    check('... falsified: the pin stays when the LAST row names a generation-4 file, when a second manifest '
          '(forced_manifest_wb.csv) does, when the file path reaches generation 4 through a symlink, and when the cell has no '
          'manifest; a cell measured from another (ad-hoc) root is lifted', got == dict(mixed=set(), subset=set(),
          link=set(), adhoc={have[0]}, none=set()), got)
    rs = str(raises(lambda: KS.refused_for('sb', {'sb': ref_g5['sb']}, mixed, [have[0]])))
    check('... falsified: a given list without the kept pinned cell refuses SE-LISTED when the cell is selected, and '
          'not when it is not selected', 'omits the pinned' in rs
          and KS.refused_for('sb', {'sb': ref_g5['sb']}, mixed, [REAL_SNAP_CELL])[1] == ref_g5['sb'], rs)
    pend = {r: KS.pin_lifted(empty, [have[0]], pending={have[0]}, planned_root=r) for r in (cut, g4root)}
    check('... a dry run whose measure stage writes the pinned cell: lifted when that measure reads %s, kept when it reads '
          'generation 4' % cut, pend == {cut: {have[0]}, g4root: set()}, pend)


def test_real():
    s1 = os.path.join(REAL_STAGE1, REAL_SNAP_CELL)
    if not os.path.isdir(s1):
        print('skip  real products: %s not readable here' % s1)
        return
    for name in ('forced_HWJ_18MHz_I.npz', 'forced_10pc_Red_V.npz'):
        # the SERVED stage 1 (photometry.STAGE1_DIR: stage1_gen6 since 2026-11-27, built after exopipe_ops 40611cc): 1-minute
        # blocks on the integration-midpoint minute (its minute_basis), so N2 passes like every other test - N4 re-measures
        # from the served cutouts (photometry.CUTOUT_ROOTS[snapshot]), N5 knows the writer's J-tagged names. (Generation 5's
        # stage 1, built 2026-10-25/26 on the file-name minute, failed N2 for that reason; the synthetic negative N2 test
        # keeps that failure covered)
        res = run_tests('photometry_snapshot_npz', os.path.join(s1, name))
        check('real %s/%s (the served stage 1 %s) passes N1-N5 (N4 re-measured from the served cutouts; N2 on the '
              'integration-midpoint minute)' % (REAL_SNAP_CELL, name, S1),
              res and all(r['passed'] for r in res.values()),
              {k: (r['passed'], str(r['detail'])[:160]) for k, r in res.items()})
    ok, bad = all_pass('photometry_manifest', os.path.join(s1, 'forced_manifest.csv'))
    check('real %s/forced_manifest.csv passes M1-M3' % REAL_SNAP_CELL, ok, bad)
    ev = '/lustre/gh/main/phase3/snapshot_forced/eval_wb_20261007'
    res = run_tests('photometry_eval', ev, max_cells=3, procs=1)
    v2 = res['E3_exceedance_or_V2_rows']
    tcols, th = T.read_csv(os.path.join(ev, 'thresholds.csv'))
    rows8 = sorted((r['sample'], r['stokes'], r['tier']) for r in th)
    check('real eval_wb_20261007: grid G1-G6 and stage 1 of 3 evaluated cells pass; V2 refuses it as an unknown generation '
          '(generation 4: neither its directory nor a recorded stage 1 names a generation of serve.FORCED_GENERATIONS); its '
          '8 rows are one per class of HWJ and 10 pc (V1 / Z1 reported: the exclusions and the gen-4 Master catalogues '
          'changed since 2026-10-07)',
          all(res[k]['passed'] for k in ('E1_thresholds_or_G_grid', 'S_stage1')) and not v2['passed']
          and 'unknown generation' in str(v2['detail']) and rows8 == sorted(T.threshold_classes('gen5')),
          ({k: (r['passed'], str(r['detail'])[:300]) for k, r in res.items()}, rows8))
    print('      (report) V1: %s | Z1: %s' % (str(res['E2_lists_or_V1_kind_exclusions']['detail'])[:160],
                                             str(res['Z1_zones']['detail'])[:160]))
    prod = os.path.dirname(REAL_STAGE1)
    zf = os.path.join(prod, 'zones_recomputed_20261007.csv')
    ok, bad = all_pass('photometry_zone_flags', zf)
    check('real zones_recomputed_20261007.csv (the 2026-10-07 zone-flag product) passes ZF1', ok, bad)
    # the SERVED generation's evaluations (forced_snapshot.EVAL_WB / EVAL_SB: eval_wb_gen6 / eval_gen6 on stage1_gen6 since
    # 2026-11-27 - the S test finds that stage 1 by the evaluation's tag) and their zone flags: every test passes on 3 cells
    # but V1, which names every (cell, band) that data_decisions.csv excludes now. Those must all be exclusions added AFTER the
    # evaluation was written: under the file's last commit before the evaluation's targets_ge4.csv (clv15 git) none of its
    # (cell, band) is excluded. The forced pages drop the later-excluded events at build
    # (snapshot_forced_panels.cell_band_excluded).
    from exopipe.phase3.core import exclusions as EX
    dd = CFG.paths.DATA_DECISIONS
    gs = CFG.photometry.GENERATIONS['snapshot']
    for ev in (os.path.basename(CFG.forced_snapshot.EVAL_WB), os.path.basename(CFG.forced_snapshot.EVAL_SB)):
        res = run_tests('photometry_eval', os.path.join(prod, ev), max_cells=3, procs=1)
        tg = os.path.join(prod, ev, 'targets_ge4.csv')
        built = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.path.getmtime(tg)))
        rev = subprocess.run(['git', '-C', os.path.dirname(dd), 'rev-list', '-1', '--before=' + built, 'HEAD', '--',
                              os.path.basename(dd)], stdout=subprocess.PIPE, universal_newlines=True,
                             timeout=600).stdout.strip()
        then = os.path.join(TMP, 'data_decisions_%s.csv' % rev[:10])
        with open(then, 'w') as f:
            f.write(subprocess.run(['git', '-C', os.path.dirname(dd), 'show', '%s:%s' % (rev, os.path.basename(dd))],
                                   stdout=subprocess.PIPE, universal_newlines=True, timeout=600, check=True).stdout)
        ex_now, ex_then = T._excl('snapshot'), EX.load(path=then, scope='snapshot')
        cb = {(r['cell'], r['band']) for r in csv.DictReader(open(tg))}
        late = sorted(k for k in cb if ex_now.is_excluded(k[0].split('_', 1)[0], k[1], k[0].split('_', 1)[1]))
        early = sorted(k for k in cb if ex_then.is_excluded(k[0].split('_', 1)[0], k[1], k[0].split('_', 1)[1]))
        v1, v2 = res['E2_lists_or_V1_kind_exclusions'], res['E3_exceedance_or_V2_rows']
        n_cls = len(T.threshold_classes(gs))
        check('real %s (served): G1-G6, V2, Z1 and S (stage 1 = %s) pass on 3 cells - V2 as generation %s, whose samples '
              'are %s (serve.FORCED_GENERATIONS): %d rows; V1 names only the %d (cell, band) excluded after the evaluation '
              'was written (%s; data_decisions.csv at %s excluded none of them)'
              % (ev, S1, gs, ', '.join(T.generation_samples(gs) or ()), n_cls, len(late), built, rev[:10]),
              all(r['passed'] for k, r in res.items() if k != 'E2_lists_or_V1_kind_exclusions')
              and 'generation %s' % gs in str(v2['detail']) and v2['value'] == n_cls
              and 'stage-1 files' in str(res['S_stage1']['detail'])
              and rev and not early and (v1['passed'] if not late else v1['value'] == len(late)),
              {'early': early, 'late': late, 'tests': {k: (r['passed'], str(r['detail'])[:300]) for k, r in res.items()}})
    ok, bad = all_pass('photometry_zone_flags', CFG.forced_snapshot.ZONE_FLAGS)
    check('real %s (the served zone flags) passes ZF1' % os.path.basename(CFG.forced_snapshot.ZONE_FLAGS), ok, bad)
    same = {}
    g4 = os.path.join(prod, 'stage1')         # generation 4's stage 1, from which the 2026-10-07 lists were written
    for kind in ('sb', 'wb'):
        ref, _ = KS.refused_for(kind, {}, g4, [])
        same[kind] = KS.refused_text(ref).encode() == open(os.path.join(prod, 'refused_cells_%s_20261007.csv' % kind),
                                                           'rb').read()
    check('the per-kind refused-cell lists the step writes from the pinned file are byte-identical to the 2026-10-07 '
          'production lists (reserve :138-147)', all(same.values()), same)
    pin_scope_checks(prod, g4)
    fl = '/fast/gh/main/phase3/deep_forced/run3/frames_07.csv'
    if os.path.exists(fl):
        a, b = T.fl1_header(fl), T.fl3_pb(fl)
        check('real deep run3 frames_07.csv: FL1 passes (16,697 frames); FL3 fails as expected (built 2026-09-29, before PB '
              'step 2 gave Stokes I its own R075 PB map)', a[0] and a[1] > 16000 and not b[0] and 'PB_deep_R075_' in b[2],
              (a, b[2][:200]))
        sl = os.path.join(os.path.dirname(fl), 'stage_list.txt')
        ok, bad = all_pass('photometry_stage_list', sl)
        check('real deep run3 stage_list.txt passes SL1 (sorted unique /data07 inputs, each named by frames_07.csv, none '
              'missing)', ok, bad)
    else:
        print('skip  real deep run3 frame list (node-local to lwacalim07)')


def test_dry_real():
    out = os.path.join(TMP, 'dry_real')
    t = time.time()
    # the widebands only: a cutout glob of all 18 bands costs ~30 s of Lustre metadata (the deep dry run below covers
    # every stage of the other tier)
    rc, txt = step(['photometry', '--tier', 'snapshot', '--cells', REAL_SNAP_CELL, '--scopes', 'Red,Green,Blue', '--out',
                    out, '--work', os.path.join(TMP, 'w_dry'), '--cores', 'none', '--dry-run'])
    check('dry run on the real snapshot cell %s (widebands): 3 bands with cutouts planned, evaluate from this run\'s '
          'measure, exit 0, nothing written (%.0f s)' % (REAL_SNAP_CELL, time.time() - t),
          rc == 0 and '3 bands, 3 with cutouts' in txt and 'from the measure stage of this run' in txt
          and 'WOULD REFUSE' not in txt and not os.path.exists(out), txt[-1500:])
    par = '/data07/gh/phase3/transients/Run_P3S5/parent_catalogs'
    if not os.path.isdir(par):
        print('skip  dry run on a real deep cell (/data07 not readable here)')
        return
    with patched(KD, roots_cells=REAL_ROOTS):
        rc, txt = step(['photometry', '--tier', 'deep', '--run', 'P3S5', '--parent-dir', par, '--cells', '10h_46MHz',
                        '--out', out, '--cores', 'none', '--dry-run'])
    check('dry run on the real deep cell 10h_46MHz (Run_P3S5): every stage planned, evaluate from the measure stage of this '
          'run (no M-CHAIN refusal), exit 0, nothing written', rc == 0 and 'shard records from the measure stage of this run'
          in txt and 'WOULD REFUSE' not in txt and not os.path.exists(out), txt[-1500:])


REAL_ROOTS = KD.roots_cells


# ---------------------------------------------------------------------------------------------------------------------
# 8. the SERVED generation (the config names the cutout and stage-1 roots production serves; read only)
# ---------------------------------------------------------------------------------------------------------------------

def _served_forced_runs():
    """{(S, cadence): run} of the snapshot forced pages the review hub serves (registry <S> 10-sec-forced / 1-min-forced,
    status.REGISTRY_FILE under serve.HUB_DIR), or (None, why) - as tests/test_forced.py reads them."""
    p = CFG.status.REGISTRY_FILE.format(hub=CFG.serve.HUB_DIR)
    try:
        with open(p) as fh:
            reg = json.load(fh)
        return {(S, cad): reg[S][key]['run'] for S in ('V', 'I') for key, cad in (('10-sec-forced', '10s'),
                                                                                 ('1-min-forced', '1min'))}, None
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, '%s: %s' % (p, e)


def registry_mount():
    """(the review hub registry's path, the top directory it lives under, whether that directory exists on this host): the
    registry is on /data07, lwacalim07's node-local disk."""
    p = CFG.status.REGISTRY_FILE.format(hub=CFG.serve.HUB_DIR)
    top = '/' + p.strip('/').split('/', 1)[0]
    return p, top, os.path.isdir(top)


def served_generation_mismatches(pages=True):
    """[what differs] between the photometry config's generation and what production serves (empty = the config follows it):
    (1) each served snapshot forced page's own record - the FT-START line of snapshot_forced_pages_run_<run>.log - names
    P3_PHOT_ROOT = photometry.CUTOUT_ROOTS['snapshot'] and P3_FORCED_STAGE1 = <OUT_ROOT[snapshot]>/<STAGE1_DIR>; (2) the forced
    step names the same two roots (forced_snapshot.PHOT_ROOT, STAGE1_ROOT); (3) the served stage 1 measured the configured
    cutouts (every manifest row of 3 cells names a file under CUTOUT_ROOTS['snapshot']); (4) the tier forced roots are the ones
    the serving pages read (planets_forced_page_20261026.py FT default for HWJ / 10 pc - tier_forced_page_20261027.py reads it -,
    and planets_page_orbit_build_20261028.sh P3_FORCED_TIERS for the planets), and their manifests name cutouts under the
    tier's CUTOUT_ROOTS (10min = sublst, deep).
    pages=False leaves out (1), which needs the review hub registry (/data07, lwacalim07 only); every other part reads Lustre."""
    ph, fs = CFG.photometry, CFG.forced_snapshot
    out = []
    snap = ph.CUTOUT_ROOTS['snapshot']
    stage1 = os.path.join(ph.OUT_ROOT['snapshot'], ph.STAGE1_DIR)
    runs, why = _served_forced_runs() if pages else ({}, None)
    if pages and not runs:
        out.append('the review hub registry: %s' % why)
    for (S, cad), run in sorted((runs or {}).items()):
        log = os.path.join(CFG.paths.OPS_ROOT, 'snapshot_forced_pages_run_%s.log' % run)
        start = [ln for ln in open(log, errors='replace') if ('FT-START %s ' % run) in ln] if os.path.exists(log) else []
        if not start:
            out.append('%s: no FT-START record in %s' % (run, log))
            continue
        for var, want in (('P3_PHOT_ROOT', snap), ('P3_FORCED_STAGE1', stage1)):
            m = re.search(r' %s=(\S+)' % var, start[-1])
            if not m or m.group(1) != want:
                out.append('%s (Stokes %s %s) was built with %s=%s, the config says %s' % (run, S, cad, var, m and m.group(1),
                                                                                           want))
    if fs.PHOT_ROOT != snap or fs.STAGE1_ROOT != stage1:
        out.append('forced_snapshot.PHOT_ROOT / STAGE1_ROOT %s / %s != photometry %s / %s' % (fs.PHOT_ROOT, fs.STAGE1_ROOT,
                                                                                            snap, stage1))
    pre = snap.rstrip('/') + '/'
    cells = sorted(d for d in os.listdir(stage1) if os.path.isfile(os.path.join(stage1, d, 'forced_manifest.csv')))[::120][:3] \
        if os.path.isdir(stage1) else []
    if not cells:
        out.append('no served stage-1 cell under %s' % stage1)
    for cl in cells:
        rows = T.read_csv(os.path.join(stage1, cl, 'forced_manifest.csv'))[1]
        bad = [r['file'] for r in rows if not r['file'].startswith(pre)]
        if bad or not rows:
            out.append('served stage 1 %s: %d of %d rows measured cutouts outside %s (e.g. %s)' % (cl, len(bad), len(rows),
                                                                                                  snap, bad[:1]))
    src = open(os.path.join(OPS, 'planets_forced_page_20261026.py')).read()
    m = re.search(r"^FT = os\.environ\.get\('P3_FORCED_TIERS', '([^']+)'\)", src, re.M)
    tp = open(os.path.join(OPS, 'tier_forced_page_20261027.py')).read()
    for smp in ('HWJ', '10pc'):
        if not m or m.group(1) != ph.TIER_FORCED_ROOTS[smp] or 'import planets_forced_page_20261026 as PP' not in tp:
            out.append('the HWJ / 10 pc tier pages read %s, TIER_FORCED_ROOTS[%s] = %s' % (m and m.group(1), smp,
                                                                                         ph.TIER_FORCED_ROOTS[smp]))
    drv = open(os.path.join(OPS, 'planets_page_orbit_build_20261028.sh')).read()
    m = re.search(r'P3_FORCED_TIERS=(\S+)', drv)
    if not m or m.group(1) != ph.TIER_FORCED_ROOTS[ph.PLANET_SAMPLE]:
        out.append('the planets page reads %s, TIER_FORCED_ROOTS[%s] = %s' % (m and m.group(1), ph.PLANET_SAMPLE,
                                                                            ph.TIER_FORCED_ROOTS[ph.PLANET_SAMPLE]))
    # the samples the serving pages show (tier_forced_page_20261027.py SAMPLES, the planets page) must have served rows; a
    # configured sample the served page does not show yet (LPT, 2026-11-24: v2's tier pages) is served from the page's root
    # once measured there - its rows, when present, name the configured cutouts
    served = set(mod_literals(os.path.join(OPS, 'tier_forced_page_20261027.py')).get('SAMPLES') or ()) | {ph.PLANET_SAMPLE}
    ft = re.search(r"^FT = os\.environ\.get\('P3_FORCED_TIERS', '([^']+)'\)", src, re.M)
    for smp, root in sorted(ph.TIER_FORCED_ROOTS.items()):
        if smp not in served and (not ft or root != ft.group(1)):
            out.append('TIER_FORCED_ROOTS[%s] = %s is not the root the tier pages read (%s)' % (smp, root, ft and ft.group(1)))
        for tier in ('10min', 'deep'):
            troot = ph.CUTOUT_ROOTS[{v: k for k, v in CFG.photometry_cutouts.TIER_TOKEN.items()}[tier]]
            tpre = troot.rstrip('/') + '/'
            rows, lst = [], None
            for mp in sorted(glob.glob(os.path.join(root, tier, '[0-2][0-9]h', 'forced_manifest.csv'))):
                rows = [r for r in T.read_csv(mp)[1] if r['file'].split('/')[-4] == smp]
                if rows:            # the first LST whose manifest holds rows of the sample (planets cross only some hours)
                    lst = os.path.basename(os.path.dirname(mp))
                    break
            bad = [r['file'] for r in rows if not r['file'].startswith(tpre)]
            if bad or (not rows and smp in served):
                out.append('%s %s %s: %d of %d %s rows measured cutouts outside %s' % (root, tier, lst, len(bad), len(rows),
                                                                                      smp, troot))
    return out


def test_served_generation():
    reg, top, pages = registry_mount()
    if not pages:      # review F7: the suite runs on any node; where /data07 exists the check stays strict (an unreadable
        print('skip  served generation, the served pages\' FT-START records: the review hub registry %s is on %s, which %s '
              'does not mount (lwacalim07 only) - the forced step, the served stage 1 and the tier forced roots are '
              'checked below' % (reg, top, env.host()), flush=True)          # registry there fails)
    bad = served_generation_mismatches(pages)
    check('served generation: the photometry config names the roots production serves - %sforced_snapshot names the same, '
          'the served stage 1 measured those cutouts, the tier forced roots are the ones the tier / planets pages read'
          % ('every served snapshot forced page was built on photometry.CUTOUT_ROOTS[snapshot] and <OUT_ROOT[snapshot]>/STAGE1_DIR '
             '(FT-START), ' if pages else ''), not bad, bad)
    with patched(CFG.photometry, CUTOUT_ROOTS={t: CFG.photometry.RETIRED_CUTOUT_ROOTS[0] for t in CFG.photometry.CUTOUT_ROOTS},
                 STAGE1_DIR='stage1'):
        bad4 = served_generation_mismatches(pages)
    check('served generation falsified: with generation 4\'s roots (PHASE3_ARCHIVE_ROOT/photometry, <out>/stage1 - what the '
          'config named before) the check fails on %sthe forced step and the tier manifests'
          % ('every served page (both roots), ' if pages else ''),
          (not pages or (sum('P3_PHOT_ROOT' in b for b in bad4) == 4 and sum('P3_FORCED_STAGE1' in b for b in bad4) == 4))
          and any('forced_snapshot' in b for b in bad4) and any('rows measured cutouts outside' in b for b in bad4), bad4)
    snap = CFG.photometry.CUTOUT_ROOTS['snapshot']
    with patched(CFG.photometry, CUTOUT_ROOTS={t: snap for t in CFG.photometry.CUTOUT_ROOTS}):
        bad1 = served_generation_mismatches(pages)
    check('served generation falsified: ONE cutout root for every tier (the snapshot one, %s) fails on the deep and 10-minute '
          'tier manifests only (their tier cutouts are another generation) - the roots are per tier' % snap,
          {b.split(' ')[1] for b in bad1 if 'rows measured cutouts outside' in b} == {'10min', 'deep'}
          and not any('P3_PHOT_ROOT' in b or 'forced_snapshot' in b or b.startswith('served stage 1') for b in bad1), bad1)
    with patched(CFG.status, REGISTRY_FILE=os.path.join(TMP, 'no_registry', 'registry.json')):
        mnt = registry_mount()          # its disk (/tmp) exists on every host: the strict path
        badr = served_generation_mismatches(mnt[2])
    check('served generation stays strict where the registry\'s disk exists: an unreadable registry there is a mismatch, '
          'never a skip', mnt[2] and any('review hub registry' in b for b in badr), (mnt, badr))


def raises(fn, *a, **k):
    """The Refusal ``fn(*a, **k)`` raises, else None."""
    try:
        fn(*a, **k)
    except record.Refusal as e:
        return e
    return None


def retired_root_keys(sections):
    """['section.KEY = path'] of every config value naming a path equal to or under photometry.RETIRED_CUTOUT_ROOTS (the key
    that lists them aside); ``sections`` {name: [(key, value)]}."""
    retired = [os.path.realpath(r).rstrip('/') for r in CFG.photometry.RETIRED_CUTOUT_ROOTS]

    def paths_in(v):
        if isinstance(v, str):
            if v.startswith('/'):
                yield v.split('{', 1)[0]
        elif isinstance(v, (list, tuple, set, frozenset)):
            for x in v:
                yield from paths_in(x)
        elif isinstance(v, dict):
            for k, x in v.items():
                yield from paths_in(k)
                yield from paths_in(x)
    hits = []
    for name, items in sections.items():
        for k, v in items:
            if (name, k) == ('photometry', 'RETIRED_CUTOUT_ROOTS'):
                continue
            for p in paths_in(v):
                rp = os.path.realpath(p)
                if any(rp == r or rp.startswith(r + '/') for r in retired):
                    hits.append('%s.%s = %s' % (name, k, p))
    return hits


def test_cutout_root_one_source():
    """Review F1 (2026-11-03): the photometry cutout root of a tier has ONE source of truth, photometry.CUTOUT_ROOTS[tier] -
    the snapshot search writes the snapshot one per hour, archive supersede ships into it, the measure stage and the forced
    pages read it - and no config key names a retired root."""
    from types import SimpleNamespace
    from exopipe.phase3.lib.archive import snapshot as AS
    from exopipe.phase3.lib.search import tier_snapshot as TS
    ph = CFG.photometry
    secs = {n: list(sec.items()) for n, sec in CFG.sections().items()}
    hits = retired_root_keys(secs)
    check('no config key names a path under a retired cutout generation (photometry.RETIRED_CUTOUT_ROOTS) but that list '
          'itself (%d sections scanned)' % len(secs), not hits, hits)
    fals = dict(secs, archive_snapshot=secs['archive_snapshot'] + [('PHOT_ROOT', ph.RETIRED_CUTOUT_ROOTS[0])],
                search_snapshot=secs['search_snapshot'] + [('CUTOUT_ROOT', ph.RETIRED_CUTOUT_ROOTS[0] + '/HWJ')])
    check('... falsified: the keys the branch left behind (archive_snapshot.PHOT_ROOT = generation 4, a search root under it) '
          'are found', sorted(h.split(' ')[0] for h in retired_root_keys(fals))
          == ['archive_snapshot.PHOT_ROOT', 'search_snapshot.CUTOUT_ROOT'], retired_root_keys(fals))
    run = SimpleNamespace(out_root=os.path.join(TMP, 'f1_out'))
    noflag = SimpleNamespace(cutout_root=None, phot_root=None, tier='snapshot')
    snap = ph.CUTOUT_ROOTS['snapshot']
    with patched(CFG.paths, PRODUCTION_WRITES=True):            # in memory only: the post-cutover state
        got = dict(search=TS.cutout_root(run), measure=K.cutout_root(noflag), archive=AS.phot_root(noflag),
                   forced=CFG.forced_snapshot.PHOT_ROOT)
    check('one source: with production writes the search\'s per-hour cutout root (P3_SNAP_CUTOUT_ROOT) = the measure stage\'s '
          'reader = archive supersede\'s default = forced_snapshot.PHOT_ROOT = photometry.CUTOUT_ROOTS[snapshot] (%s)' % snap,
          set(got.values()) == {snap}, got)
    other = os.path.join(TMP, 'f1_generation_x')
    with patched(CFG.paths, PRODUCTION_WRITES=True), patched(ph, CUTOUT_ROOTS=dict(ph.CUTOUT_ROOTS, snapshot=other)):
        follow = (TS.cutout_root(run), K.cutout_root(noflag), AS.phot_root(noflag))
        tiers = {t: K.cutout_root(SimpleNamespace(cutout_root=None, tier=t)) for t in ('deep', 'sublst')}
    check('one source: the search and archive follow photometry.CUTOUT_ROOTS[snapshot] (no copy of their own); the deep and '
          'sub-LST stages keep their own tier\'s root', follow == (other,) * 3
          and tiers == {t: ph.CUTOUT_ROOTS[t] for t in ('deep', 'sublst')}, (follow, tiers))
    e0 = raises(K.cutout_root, SimpleNamespace(cutout_root=None, tier='10s'))
    check('a tier with no served cutout root refuses (C-TIER-ROOT), never another tier\'s root',
          e0 is not None and 'C-TIER-ROOT' in str(e0), e0)
    with patched(CFG.paths, PRODUCTION_WRITES=True), patched(ph, CUTOUT_ROOTS=dict(ph.CUTOUT_ROOTS,
                                                                                    snapshot=ph.RETIRED_CUTOUT_ROOTS[0])):
        e1, e2 = raises(TS.cutout_root, run), raises(AS.phot_root, noflag)
    e3 = raises(AS.phot_root, SimpleNamespace(phot_root=os.path.join(ph.RETIRED_CUTOUT_ROOTS[0], 'HWJ')))
    e4 = raises(K.gate_write_root, ph.RETIRED_CUTOUT_ROOTS[0], '--cutout-root')
    check('a retired root is never written: the search refuses it (S-CUTROOT), archive supersede too (G-PHOTROOT, its default or '
          '--phot-root under it), the photometry stages too (C-ROOT)', e1 is not None and 'S-CUTROOT' in str(e1)
          and e2 is not None and 'G-PHOTROOT' in str(e2) and e3 is not None and 'G-PHOTROOT' in str(e3)
          and e4 is not None and 'C-ROOT' in str(e4), (e1, e2, e3, e4))
    check('without production writes (the refactor window, an injected run) the search writes <out>/%s, scratch'
          % CFG.search_snapshot.CUTOUT_SUBDIR, TS.cutout_root(run) == os.path.join(run.out_root,
                                                                                 CFG.search_snapshot.CUTOUT_SUBDIR))
    from exopipe.phase3.steps import archive as SA, search as SS
    check('the search and archive steps declare the photometry section (its CUTOUT_ROOTS is in their config hash: a generation '
          'switch never resumes a unit written to the old root)', 'photometry' in SS.CONFIG and 'photometry' in SA.CONFIG,
          (SS.CONFIG, SA.CONFIG))


# ---------------------------------------------------------------------------------------------------------------------
# 9. cutouts: mirrors and ports of the in-place engines and the production content tests they port (read only)
# ---------------------------------------------------------------------------------------------------------------------

from exopipe.phase3.lib.photometry import steps_cutouts as SC     # noqa: E402
from exopipe.phase3.lib.photometry import tests_cutouts as TC     # noqa: E402

TIER_TOOL = os.path.join(OPS, 'photometry_tier_cutouts_20261025.py')
TIER_FORCED_TOOL = os.path.join(OPS, 'photometry_tier_forced_20261026.py')


def test_cutout_mirrors():
    cc, ph = CFG.photometry_cutouts, CFG.photometry
    L, src = mod_literals(TIER_TOOL), open(TIER_TOOL).read()
    check('mirror photometry_tier_cutouts_20261025.py: its inputs (DEEP, TROOT, SB), the retired root it refuses (OLD_ROOT), '
          'the planets through the 10-s step\'s selector (e1e24ff), the content test seed',
          L.get('DEEP') == cc.TIER_DEEP_RUN and L.get('TROOT') == cc.TIER_TENMIN_ROOT and L.get('SB') == cc.TIER_TENMIN_SEARCH
          and L.get('OLD_ROOT') == ph.RETIRED_CUTOUT_ROOTS[0] and 'for body in CUT._planets():' in src
          and 'random.Random(%d)' % cc.TIER_RECUT_SEED in src,
          {k: L.get(k) for k in ('DEEP', 'TROOT', 'SB', 'OLD_ROOT')})
    cols = re.findall(r"fits\.Column\(name=(?:'searched' if tier == '10min' else 'deep_refused'|'([a-z_0-9]+)')", src)
    five = "fits.Column(name='searched' if tier == '10min' else 'deep_refused'" in src
    want = {t: list(v) for t, v in cc.TIER_TIMES_COLUMNS.items()}
    got = {t: [c or ('searched' if t == 'sublst' else 'deep_refused') for c in cols] for t in want}
    cards = [k for k in cc.TIER_HEADER_CARDS if "hh['%s']" % k not in src]
    check('format photometry_tier_cutouts_20261025.py: TIMES columns per tier (searched / deep_refused 5th), header cards, '
          'tier tokens = photometry_cutouts.TIER_TIMES_COLUMNS, TIER_HEADER_CARDS, TIER_TOKEN',
          five and got == want and not cards and "choices=('deep', '10min', 'both')" in src
          and set(cc.TIER_TOKEN.values()) == {'deep', '10min'}, (got, want, cards))
    LF, fsrc = mod_literals(TIER_FORCED_TOOL), open(TIER_FORCED_TOOL).read()
    check('mirror photometry_tier_forced_20261026.py: SAMPLES, MOVING, the ad-hoc tags read from photometry.ADHOC_ENV, its '
          'manifest header and completion line',
          tuple(LF.get('SAMPLES') or ()) == tuple(ph.TIER_FORCED_ENGINE_SAMPLES)
          and tuple(LF.get('MOVING') or ()) == (ph.PLANET_SAMPLE,)
          and "ADHOC = tuple(x.split('=', 1)[0] for x in os.environ.get('%s', '')" % ph.ADHOC_ENV in fsrc
          and "fieldnames=%r" % list(TC.TIER_MANIFEST_HEADER) in fsrc
          and 'PHOTOMETRY-TIER-FORCED-DONE %d cutouts measured, %d refused' in fsrc, (LF.get('SAMPLES'), LF.get('MOVING')))
    ss = open(os.path.join(CLV, 'phase3_snapshot_search.py')).read()
    gs = open(os.path.join(CLV, 'phase3_snapshot_group_search.py')).read()
    cs = open(os.path.join(CLV, 'phase3_snapshot_cutouts.py')).read()
    fp = open(os.path.join(OPS, 'snapshot_forced_phot.py')).read()
    ps = open(os.path.join(os.path.dirname(HERE), 'exopipe', 'phase3', CFG.photometry.ENGINE_V2['cutouts_probe'])).read()
    texts = [(ss, 'log.info("%sV %%s I %%s%%s"' % cc.REGEN_DONE_SUBBAND.replace('REGEN ', 'REGEN %s %s %s: ')),
             (ss, 'raise SystemExit(%d)' % cc.REGEN_EXCLUDED_RC),
             (ss, 'CUBE_ROOT = os.environ.get("P3_SNAP_CUBE_ROOT", "%s")' % CFG.paths.SNAPSHOT_CUBES_ROOT),
             (ss, 'SEARCH_OUT_ROOT = os.environ.get("P3_SNAP_SEARCH_OUT_ROOT", "%s")' % CFG.paths.SNAPSHOT_FLEET_OUT),
             (ss, 'raise RuntimeError("REFUSED: regen_cutouts needs P3_SNAP_CUTOUT_ROOT'),
             (gs, 'log.info("%s%%s %%s %%s %%s: %%s cutout cubes"' % cc.REGEN_DONE_WIDEBAND),
             (gs, 'raise SystemExit(%d if r == "excluded" else 0)' % cc.REGEN_EXCLUDED_RC),
             (cs, 'env = os.environ.get("%s", "")' % ph.ADHOC_ENV),
             (cs, 'os.environ.get("%s") == "1"' % ph.ADHOC_PLANETS_ENV),
             (cs, 'jobs.append(("%s", body.capitalize(), pos))' % ph.PLANET_SAMPLE),
             (fp, "os.environ['%s'].split(',')" % ph.ADHOC_ENV),
             (cs, 'fits.HDUList([fits.PrimaryHDU(out, header=h), tab]).writeto(fn, overwrite=True)'),     # CUTOUT_HDUS = 2
             (ss, 'DATA_DECISIONS = "%s"' % CFG.paths.DATA_DECISIONS),
             (ss, 'def excluded_subbands(lst, date, path=DATA_DECISIONS):'),
             (ss, 'if args.subband in excluded_subbands(args.lst, args.date):'),
             (gs, 'excl = excluded_subbands(lst, date)\n    members = [sb for sb in GROUPS[group] if sb not in excl]'),
             # the writer counts list entries, a file per <sample>/<band>/<safe name> (check_counts' multiplicities)
             (cs, 'd = os.path.join(root, tag, band, safe_name(nm)); os.makedirs(d, exist_ok=True)'),
             (cs, '.writeto(fn, overwrite=True)\n        written += 1\n'),
             (cs, 'def _targets():'),
             # the writer's view test, which cutouts_probe.py inview restates (EngineReads.in_view): its mid-time, WCS and grid,
             # the elevation and pixel-range cuts; its header from the frame headers of the flow cube
             (cs, 'from phase3_snapshot_search import lst_deg_at, ts_to_epoch_seconds'),
             (cs, 'w = WCS(hdr).celestial'),
             (cs, 'nt, ny, nx = cube.shape'),
             (cs, 'times = [ts_to_epoch_seconds(m["ts"]) for m in meta]\n    lst_mid = lst_deg_at(0.5 * (min(times) + max(times)))'),
             (cs, 'for tag, nm, ra, dec in _targets():\n        if _elevation(ra, dec, lst_mid) < MIN_EL_DEG:\n            continue\n'
                  '        px, py = w.all_world2pix(ra, dec, 0)\n        if not (np.isfinite(px) and np.isfinite(py)) or not '
                  '(0 <= px < nx and 0 <= py < ny):\n            continue\n        jobs.append((tag, nm, [(ra, dec)] * nt))'),
             (cs, '"ts", format="15A", array=np.array([m["ts"] for m in meta])'),
             (ss, 'hdrs = [fits.Header.fromstring(str(x), sep="\\n") for x in tab["header"]]'),
             (ss, 'cube = np.array(h["FRAMES"].data, dtype=np.float32)'),
             (ss, 'return cube, meta, hdrs[k0]'),
             (ps, 'if CUT._elevation(ra, dec, lst_mid) < CUT.MIN_EL_DEG:\n                            continue\n'
                  '                        px, py = w.all_world2pix(ra, dec, 0)\n                        if not (np.isfinite(px) and '
                  'np.isfinite(py)) or not (0 <= px < nx and 0 <= py < ny):'),
             (ps, 'lst_mid = lst_deg_at(0.5 * (min(t) + max(t)))'),
             # the group search's deep-rule reader (EngineReads: --group-reader-root = photometry_cutouts.GROUP_EXCLUSION_ROOT)
             (gs, 'sys.path.insert(0, "%s")\n    from exopipe.phase3.coadd_full_pipeline import load_exclusions, is_excluded\n'
                  '    if is_excluded(lst, group, date, load_exclusions(scope=_excl_scope(lst, date))):' % cc.GROUP_EXCLUSION_ROOT),
             (ps, 'ex = CF.load_exclusions(scope=scope)'),
             (ps, "'verdicts': {s: bool(CF.is_excluded(lst, s, date, ex)) for s in a.scopes}"),
             (ps, 'scopes.setdefault(GS._excl_scope(lst, date), []).append(cell)'),
             # the group search's member list the probe restates (regen_group_cutouts :494-495)
             (ps, 'excl = GS.excluded_subbands(lst, date)'),
             (ps, 'g: [sb for sb in GS.GROUPS[g] if sb not in excl] if g in GS.GROUPS else None for g in a.groups}')]
    miss = [t for s_, t in texts if t not in s_]
    check('mirror the regeneration engines and the ad-hoc switches: CUTOUTS-REGEN / -WIDEBAND lines, exit 3 on exclusion, the '
          'cube and search-output roots (= paths.SNAPSHOT_CUBES_ROOT / SNAPSHOT_FLEET_OUT, passed explicitly), the required '
          'root, P3_SNAP_CUTOUT_SAMPLES / _PLANETS in the writer and stage 1, the planet sample name; the writer\'s two HDUs '
          '(photometry_cutouts.CUTOUT_HDUS = %d), the engines\' reads cutouts_probe.py takes (excluded_subbands of '
          'paths.DATA_DECISIONS, the subband main\'s exit 3 and the wideband\'s member list; the group search\'s deep-rule reader '
          'under photometry_cutouts.GROUP_EXCLUSION_ROOT; _targets, a file per sample / band / safe name, each entry in view '
          'counted; the writer\'s view test the probe restates, its mid-time from TIMES ts, its WCS from the cube\'s frame '
          'headers and its grid from FRAMES)' % cc.CUTOUT_HDUS,
          not miss and cc.CUTOUT_HDUS == 2, miss)
    rt = open(os.path.join(OPS, 'snapshot_cutout_regen_20261025_test.py')).read()
    Lr = mod_literals(os.path.join(OPS, 'snapshot_cutout_regen_20261025_test.py'))
    check('mirror snapshot_cutout_regen_20261025_test.py (the content test the identity check ports): TOL, 2 x eps32, the '
          'weights\' first-order bound 5e-6 x (A + |S|) (bd8bf26)',
          Lr.get('TOL') == cc.IDENTITY_TOL and '- 2 * EPS32 * (np.abs(box_) + np.abs(Rm)[None])' in rt
          and cc.EPS32_FACTOR == 2.0 and 'R - Rm[None]) - 5e-6 * (A_ + np.abs(S_) + np.nanmedian(A_ + np.abs(S_), axis=0)[None])'
          in rt and cc.WEIGHT_REL_PRECISION == 5e-6, Lr.get('TOL'))
    pys = {}
    for drv, key in (('snapshot_cutout_regen_20261025.sh', 'cutouts_subband'), ('snapshot_cutout_regen_wb_20261025.sh',
                                                                                 'cutouts_wideband')):
        m = re.search(r'PY=(\S+)', open(os.path.join(OPS, drv)).read())
        pys[key] = (m and m.group(1), CFG.site.PYTHON[ph.ENGINE_PYTHON_BY_KEY[key]])
    check('the regeneration engines run under the interpreter their drivers named (photometry.ENGINE_PYTHON_BY_KEY; the tier '
          'tools under py38_orca_nkosogor, measured byte for byte - parity run)', all(a == b for a, b in pys.values())
          and ph.ENGINE_PYTHON_BY_KEY['cutouts_tier'] == 'default', pys)
    for key in ('cutouts_subband', 'cutouts_wideband', 'cutouts_tier', 'cutmeasure_tier'):
        check('engine %s resolves to exactly one in-place file (%s)' % (key, ph.ENGINE[key]), os.path.isfile(K.engine(key)))


def test_cutout_ports():
    import importlib
    os.environ.pop(CFG.photometry.ADHOC_ENV, None)
    CUT = importlib.import_module('phase3_snapshot_cutouts')
    CUT._TARGETS = None
    prod = sorted((t, CUT.safe_name(n), ra, dec) for t, n, ra, dec in CUT._targets())
    mine = sorted((t, T.safe_name(n), ra, dec) for t, n, ra, dec in T.sample_targets('snapshot'))
    tagged = sorted(n for t, n, _, _ in mine if '_J' in n and 'Unknown' in n)
    check('port: tests.sample_targets = phase3_snapshot_cutouts._targets on the real lists, distinct objects of one name '
          'J-tagged (8f2126b; %d entries, %d J-tagged)' % (len(prod), len(tagged)), prod == mine and len(tagged) >= 2,
          (len(prod), len(mine), [x for x in prod if x not in mine][:3]))
    adhoc = os.path.join(TMP, 'adhoc_port.csv')
    with open(adhoc, 'w') as f:
        f.write('name,ra,dec\nStar A,10.0,20.0\nStar A,10.5,20.0\nStar B,30.0,-5.0\nNo Position,x,y\n')
    try:
        os.environ[CFG.photometry.ADHOC_ENV] = 'ADHOC=%s' % adhoc
        CUT._TARGETS = None
        prod = sorted(CUT._targets())
    finally:
        os.environ.pop(CFG.photometry.ADHOC_ENV, None)
        CUT._TARGETS = None
    mine = sorted(T.sample_targets('snapshot', lists={'ADHOC': adhoc}))
    check('port: an ad-hoc list (name / ra / dec columns, a name given to two objects 30 arcmin apart, an unparsable row) is '
          'read as the writer reads it', prod == mine and len(mine) == 3 and mine[0][1].startswith('Star A J'), (prod, mine))
    # one frame per integration (phase3_snapshot_search.flowcube_frame_index), the tool's box, the regen test's rrms
    import logging
    nz = os.path.join(TMP, 'fleet_out', '18h_2025-04-13')
    os.makedirs(nz, exist_ok=True)
    tss = ['20250413_%06d' % (10 * i) for i in range(6)]
    from astropy.io import fits
    hd = [fits.Header({'DATE-OBS': '2025-04-13T00:00:%02d' % (10 * (i % 4))}) for i in range(6)]   # 2 repeated integrations
    with open(os.path.join(nz, 'noise_64MHz_V_median.csv'), 'w') as f:
        f.write('ts,x\n' + ''.join('%s,1\n' % t for t in tss[:4]))
    prod_fi = _prod_function(os.path.join(CLV, 'phase3_snapshot_search.py'), 'flowcube_frame_index',
                             {'os': os, 'csv': csv, 'SEARCH_OUT_ROOT': os.path.join(TMP, 'fleet_out'),
                              'log': logging.getLogger('x')})
    a = prod_fi('18h', '2025-04-13', '64MHz', 'V', tss, hd)
    b = TC.frame_index('18h', '2025-04-13', '64MHz', 'V', tss, hd, os.path.join(TMP, 'fleet_out'))
    whole = TC.frame_index('18h', '2025-04-13', '64MHz', 'V', tss[:4], hd[:4], os.path.join(TMP, 'fleet_out'))
    try:
        TC.frame_index('18h', '2025-04-13', '64MHz', 'I', tss, hd, os.path.join(TMP, 'fleet_out'))
        refused = False
    except ValueError:
        refused = True
    check('port: tests_cutouts.frame_index = phase3_snapshot_search.flowcube_frame_index (a cube repeating integrations '
          'restricted to the search\'s frame list; whole without repeats; refused without that list)',
          a == b == [0, 1, 2, 3] and whole == [0, 1, 2, 3] and refused, (a, b, whole))
    rng = np.random.default_rng(9)
    img = rng.normal(0, 1, (1, 60, 50)).astype(np.float32)
    prod_box = _prod_function(TIER_TOOL, 'box', {'np': np})
    ok = True
    for px, py in ((25.3, 30.7), (2.2, 3.9), (48.6, 58.1), (-5.0, 10.0), (70.0, 70.0)):
        p_, x0, y0 = prod_box(img, 60, 50, px, py, 21, (0,))
        m_ = TC.tier_box(img, 60, 50, px, py, 21, (0,))
        ok &= bool(np.array_equal(np.isnan(p_), np.isnan(m_)) and np.array_equal(p_[np.isfinite(p_)], m_[np.isfinite(m_)]))
    rr = _prod_function(os.path.join(OPS, 'snapshot_cutout_regen_20261025_test.py'), 'rrms', {'np': np})
    a_ = rng.normal(0, 2, 500).astype(np.float32)
    a_[:20] = np.nan
    check('port: tests_cutouts.tier_box = the tier tool\'s box (inside, at and beyond the edges) and rrms = the regeneration '
          'test\'s rrms', ok and rr(a_) == TC.rrms(a_) and np.isnan(TC.rrms(a_[:40])) and np.isnan(rr(a_[:40])))


# ---------------------------------------------------------------------------------------------------------------------
# 10. cutouts: synthetic consolidated flow cubes, the identity tests (subband, the weighted-stack rebuild bound), one file
#     per key, the snapshot / tier stages end to end (FAKE engines that call the REAL writers on the synthetic inputs)
# ---------------------------------------------------------------------------------------------------------------------

CUBES = os.path.join(TMP, 'cubes')
CUT_OPS = os.path.join(TMP, 'cut_ops')   # paths.OPS_ROOT of the cutouts runs: the rescale records of the synthetic cubes
_N_REC = [0]


def record_cube(path, fs=1.0):
    """A rescale RESULTS row of a synthetic flow cube that carries FSAPPLD ``fs`` (the flux-scale gate, lib/photometry/
    fluxscale.py, passes it), each row newer than the last."""
    fx = CFG.photometry_fluxscale
    d = os.path.join(CUT_OPS, fx.RESCALE_RESULTS_DIR)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, 'RESULTS_test.csv')
    new = not os.path.exists(p)
    _N_REC[0] += 1
    with open(p, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['utc', 'cube', 'fsappld', 'md5_new', 'md5_frame_units', 'quarantine', 'worst_pixel_over_noise'])
        w.writerow(['2026-11-23T00:00:00.%06dZ' % _N_REC[0], path, '%.6f' % fs, '', '', '', ''])


CUT_SB = '64MHz'
WB_GROUP, WB_SBS = 'Blue', ('64MHz', '69MHz', '73MHz')
NPX_C, CD_C, NT_C = 300, 0.05, 6                 # cube pixels, deg / pixel, frames
CRA, CDEC = 275.0, 60.0                           # 23 deg from the zenith at LST 18h: HD 163607, HIP 91258, Struve 2398 A


def cube_header(k, ts, cd=CD_C, n=NPX_C):
    from astropy.io import fits
    h = fits.Header()
    h['NAXIS'], h['NAXIS1'], h['NAXIS2'] = 2, n, n
    for kk, v in wcs_header(n=n, cd=cd, ra=CRA, dec=CDEC).items():
        h[kk] = v
    h['BMAJ'], h['BMIN'], h['BPA'] = 0.2, 0.15, 0.0
    h['DATE-OBS'] = '%s-%s-%sT%s:%s:%s.000' % (ts[0:4], ts[4:6], ts[6:8], ts[9:11], ts[11:13], ts[13:15])
    h['MJD-MID'] = 60778.0 + k * 10.031 / 86400.0
    return h


def cube_ts(n=NT_C, ymd='20250413'):
    """Frame times of a synthetic cell 18h <ymd> (LST 18h at OVRO is ~12:27 UTC on 2025-04-13), 10 s apart."""
    return ['%s_12%02d%02d' % (ymd, 27 + (k * 10) // 60, (k * 10) % 60) for k in range(n)]


def make_cube(cell, sb, stokes, seed, scale=1.0, offset=0.0, n=NPX_C, nt=NT_C):
    """A consolidated flow cube of the search's layout (FRAMES [T, Y, X] float32, FRAME_TABLE ts + newline-separated header
    cards): a fixed sky (the hour-median model) plus per-frame noise."""
    from astropy.io import fits
    rng = np.random.default_rng(seed)
    sky = (rng.normal(0, 1, (n, n)) * scale + offset).astype(np.float32)
    frames = (sky[None] + rng.normal(0, 0.3 * abs(scale) + 0.01, (nt, n, n))).astype(np.float32)
    ts = cube_ts(nt, cell.split('_', 1)[1].replace('-', ''))
    hdrs = [cube_header(k, ts[k], n=n).tostring(sep='\n') for k in range(nt)]
    d = os.path.join(CUBES, cell)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, '%s_%s_%s_flowcube.fits' % (cell, sb, stokes))
    tab = fits.BinTableHDU.from_columns([fits.Column(name='ts', format='15A', array=np.array(ts)),
                                         fits.Column(name='header', format='%dA' % max(len(x) for x in hdrs),
                                                     array=np.array(hdrs))], name='FRAME_TABLE')
    fits.HDUList([fits.PrimaryHDU(header=fits.Header([('FSAPPLD', 1.0)])), fits.ImageHDU(frames, name='FRAMES'),
                  tab]).writeto(p, overwrite=True)
    record_cube(p)
    return p, frames, ts


def write_test_cutout(path, cube, model, x0, y0, n, ts, cell, band, stokes, sample, obj, h0):
    """A 10-s cutout of the writer's layout (fixed target): plane k = cube_k - model over the box with corner (x0, y0), the
    WCS of the first frame shifted to the box."""
    from astropy.io import fits
    from astropy.wcs import WCS
    out = (cube[:, y0:y0 + n, x0:x0 + n] - model[None, y0:y0 + n, x0:x0 + n]).astype(np.float32)
    h = WCS(h0).celestial.to_header()
    h['CRPIX1'], h['CRPIX2'] = float(h['CRPIX1']) - x0, float(h['CRPIX2']) - y0
    lst, date = cell.split('_', 1)
    for k, v in (('OBJECT', obj), ('SAMPLE', sample), ('LST', lst), ('DATE', date), ('BAND', band), ('STOKES', stokes),
                 ('CELL', cell), ('UTCSTART', ts[0][:8] + 'T' + ts[0][9:15]), ('TARGRA', 0.0), ('TARGDEC', 0.0),
                 ('CUTDEG', 5.0)):
        h[k] = v
    nt = cube.shape[0]
    cols = [fits.Column(name='ts', format='15A', array=np.array(ts)),
            fits.Column(name='date_obs', format='26A', array=np.array([''] * nt)),
            fits.Column(name='admitted', format='L', array=np.ones(nt, bool)),
            fits.Column(name='global_rms_jyb', format='E', array=np.ones(nt, np.float32)),
            fits.Column(name='ra_deg', format='D', array=np.zeros(nt)), fits.Column(name='dec_deg', format='D', array=np.zeros(nt)),
            fits.Column(name='target_x', format='E', array=np.full(nt, n / 2.0, np.float32)),
            fits.Column(name='target_y', format='E', array=np.full(nt, n / 2.0, np.float32))]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(out, header=h), fits.BinTableHDU.from_columns(cols, name='TIMES')]).writeto(path, overwrite=True)
    return path


def test_identity():
    """The identity tests on synthetic cubes: a subband cutout equals its cube (minus the model) and fails when one plane is
    shifted or a 5-sigma source is added; a wideband cutout equals the stack rebuilt from its member cubes and the job's
    member table, whose '%.6g' weights the EXACT first-order bound covers while the stack-magnitude bound does not."""
    from astropy.io import fits
    cell = '18h_2025-04-13'
    with patched(CFG.paths, SNAPSHOT_CUBES_ROOT=CUBES):
        p, frames, ts = make_cube(cell, '82MHz', 'V', 1)
        model = np.median(frames, axis=0)
        h0 = fits.Header.fromstring(str(fits.getdata(p, 'FRAME_TABLE')['header'][0]), sep='\n')
        root = os.path.join(TMP, 'ident', 'root')
        good = write_test_cutout(os.path.join(root, 'HWJ', '82MHz', 'Obj', 'Obj_18h_20250413T122700_V.fits'), frames, model,
                                 100, 120, 60, ts, cell, '82MHz', 'V', 'HWJ', 'Obj', h0)
        shifted = frames.copy()
        shifted[3] = np.roll(frames[3], 1, axis=1)
        bad1 = write_test_cutout(os.path.join(root, 'HWJ', '82MHz', 'Obj2', 'Obj2_18h_20250413T122700_V.fits'), shifted,
                                 model, 100, 120, 60, ts, cell, '82MHz', 'V', 'HWJ', 'Obj2', h0)
        src = frames.copy()
        src[2, 150, 130] += 5.0 * 0.3
        bad2 = write_test_cutout(os.path.join(root, 'HWJ', '82MHz', 'Obj3', 'Obj3_18h_20250413T122700_V.fits'), src, model,
                                 100, 120, 60, ts, cell, '82MHz', 'V', 'HWJ', 'Obj3', h0)
        res = {os.path.basename(f): (ok, v) for f, ok, v, _ in TC.identity_subband([good, bad1, bad2], cell, '82MHz', 'V')}
    check('identity (subband): a cutout = cube - model passes (%.1e x rms); a plane shifted by one pixel and a 5-sigma '
          'source in one plane fail' % res[os.path.basename(good)][1],
          res[os.path.basename(good)][0] and not res[os.path.basename(bad1)][0] and not res[os.path.basename(bad2)][0], res)
    # ---- wideband: members of +-1000 Jy that cancel, weights stored to 6 significant digits (22h 2025-08-16 Green V,
    #      22h 2025-08-17 Blue V): the rebuilt stack differs from the group frame by up to 5e-6 x (A + |S|)
    rng = np.random.default_rng(4)
    n, nt = 80, NT_C
    with patched(CFG.paths, SNAPSHOT_CUBES_ROOT=CUBES):
        cubes = {}
        for i, (sb, off) in enumerate(zip(WB_SBS, (1000.0, -1000.0, 0.0))):
            cubes[sb] = make_cube(cell, sb, 'V', 10 + i, scale=1.0, offset=off, n=n)[1]
        w = {('64MHz', k): 1.0000049 if k % 2 == 0 else 1.0000001 for k in range(nt)}   # '%.6g' -> 1: errors 4.9e-6 / 1e-7
        w.update({('69MHz', k): 1.0 for k in range(nt)})
        w.update({('73MHz', k): 1e-3 * (1 + 0.1 * k) for k in range(nt)})
        stack = np.zeros((nt, n, n))
        for (sb, k), wt in w.items():
            stack[k] += wt * cubes[sb][k].astype(np.float64)
        stack = (stack / np.array([sum(w[(sb, k)] for sb in WB_SBS) for k in range(nt)])[:, None, None]).astype(np.float32)
        model = np.median(stack, axis=0)
        mem = os.path.join(TMP, 'ident', 'wideband_members_V.csv')
        with open(mem, 'w') as f:
            f.write('group,ts,subband,member_ts,weight\n' + ''.join(
                '%s,%s,%s,%s,%.6g\n' % (WB_GROUP, ts[k], sb, ts[k], w[(sb, k)]) for sb in WB_SBS for k in range(nt)))
        h0 = cube_header(0, ts[0], n=n)
        wgood = write_test_cutout(os.path.join(root, 'HWJ', WB_GROUP, 'W1', 'W1_18h_20250413T122700_V.fits'), stack, model,
                                  10, 12, 50, ts, cell, WB_GROUP, 'V', 'HWJ', 'W1', h0)
        inj = stack.copy()
        rms5 = 5.0 * TC.rrms(stack[:, 12:62, 10:60] - model[None, 12:62, 10:60])
        inj[4, 30, 30] += rms5
        wbad = write_test_cutout(os.path.join(root, 'HWJ', WB_GROUP, 'W2', 'W2_18h_20250413T122700_V.fits'), inj, model,
                                 10, 12, 50, ts, cell, WB_GROUP, 'V', 'HWJ', 'W2', h0)
        res = {os.path.basename(f): (ok, v) for f, ok, v, _ in TC.identity_wideband([wgood, wbad], cell, WB_GROUP, 'V', mem)}
        tss, stacks, boxes, mabs = TC.wideband_stack(cell, 'V', mem, WB_GROUP, [wgood])
        cutg = fits.getdata(wgood).astype(np.float32)
        exact = TC.wideband_identity(cutg, stacks[wgood], mabs[wgood], False)
        none_ = TC.wideband_identity(cutg, stacks[wgood], mabs[wgood], False, rel=0.0)
        R = stacks[wgood] - cutg
        old = float(np.nanmax(np.abs(R - np.nanmedian(R, axis=0)[None]) - 4e-6 * np.abs(stacks[wgood]))) / TC.rrms(cutg)
    tol = CFG.photometry_cutouts.IDENTITY_TOL
    check('identity (wideband, the corrected rebuild bound): members of +-1000 Jy with %%.6g weights - the exact first-order '
          'bound 5e-6 x (A + |S|) passes (%.1e x rms), no allowance fails (%.1e), the first bound 4e-6 x |S| (before '
          '9dea97a: the stack magnitude alone) fails (%.1e), a 5-sigma source in one plane fails' % (exact, none_, old),
          res[os.path.basename(wgood)][0] and exact <= tol < none_ and old > tol and not res[os.path.basename(wbad)][0],
          (res, exact, none_, old))


def make_cutout_file(root, smp, band, obj, lst, stamp, stokes, cell):
    """A minimal cutout of the 10-s naming (header CELL / DATE / LST ...) for the one-file-per-key tests."""
    from astropy.io import fits
    p = os.path.join(root, smp, band, obj, '%s_%s_%s_%s.fits' % (obj, lst, stamp, stokes))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    h = fits.Header()
    h['CELL'], h['LST'], h['DATE'] = cell, lst, cell.split('_', 1)[1]
    fits.PrimaryHDU(np.zeros((1, 2, 2), np.float32), header=h).writeto(p, overwrite=True)
    return p


def test_one_file_per_key():
    root = os.path.join(TMP, 'opk')
    cell = '12h_2024-12-31'
    keep = ['HWJ/46MHz/A/A_12h_20241231T131122_I.fits', 'HWJ/46MHz/A/A_12h_20241231T131122_V.fits',
            'HWJ/46MHz/B/B_12h_20241231T131122_I.fits']
    for rel in keep:
        q = rel.split('/')
        make_cutout_file(root, q[0], q[1], q[2], '12h', q[3].split('_')[2], q[3][-6], cell)
    stale = make_cutout_file(root, 'HWJ', '46MHz', 'A', '12h', '20241231T131121', 'I', cell)       # 12h 2024-12-31's defect
    other_night = make_cutout_file(root, 'HWJ', '46MHz', 'A', '12h', '20241231T235959', 'I', '12h_2025-01-01')
    orphan = make_cutout_file(root, 'HWJ', '46MHz', 'C', '12h', '20241231T131122', 'V', cell)
    other_smp = make_cutout_file(root, 'ADHOC', '46MHz', 'D', '12h', '20241231T131122', 'V', cell)
    st, orph = TC.superseded(root, '10s', cell, '46MHz', ['HWJ', '10pc', 'SolarSystem'], keep)
    rel = lambda p: os.path.relpath(p, root)
    check('one file per key: another time stamp of a written (object, LST, date, Stokes) is stale (T131121 beside T131122), '
          'an object the unit did not write is an orphan; a file of another night (header CELL) or of another sample is '
          'neither', st == [rel(stale)] and orph == [rel(orphan)], (st, orph, rel(other_night), rel(other_smp)))
    man = TC.write_manifest(os.path.join(TC.manifest_dir(root, '10s'), '%s_46MHz.csv' % cell),
                            [dict(file=r, sha256=TC.sha256_file(os.path.join(root, r)), bytes=os.path.getsize(os.path.join(root, r)),
                                  sample='HWJ', object=r.split('/')[2], stokes=r[-6]) for r in keep])
    r1 = run_tests('photometry_cutout_manifest', man, samples=['HWJ', '10pc', 'SolarSystem'])
    for p in (stale, orphan):
        os.remove(p)
    r2 = run_tests('photometry_cutout_manifest', man, samples=['HWJ', '10pc', 'SolarSystem'])
    check('CM2 fails while the stale and the orphan file are in the root and passes once they are gone',
          not r1['CM2_one_per_key']['passed'] and r2['CM2_one_per_key']['passed'],
          (r1['CM2_one_per_key']['detail'], r2['CM2_one_per_key']['detail']))
    check('CM1 fails on the minimal files (no WCS, no TIMES: the structure test C1-C4 is part of CM1, each file named) - the '
          'e2e manifests pass it', not r2['CM1_files']['passed'] and 'structure test raised' in str(r2['CM1_files']['detail']),
          r2['CM1_files']['detail'])


FAKE_REGEN = r'''#!/usr/bin/env python
"""FAKE phase3_snapshot_search.py --cutouts-from-cubes for tests/test_photometry.py: the synthetic consolidated cube of the cell /
subband (P3_SNAP_CUBE_ROOT), the hour-median model, every frame admitted, identity screens - then the REAL writer
(clv15 phase3_snapshot_cutouts.write_cutouts) into P3_SNAP_CUTOUT_ROOT, V then I, and the regeneration's CUTOUTS-REGEN line.
fake_params.json: 'excluded' cells exit 3 (EXCLUDED:), 'corrupt' shifts plane 1 of every written cutout by one pixel, 'touch'
cells move the V cube's mtime 10 s on once cut (a cube changed during the cut), 'refuse'
cells raise the engine's REFUSED (a cube repeating integrations without the search's frame list), 'crash' cells fail without a
refusal, 'night' cells write nothing and exit 0 with the done line of a night-rule refusal of both Stokes. Importable (the step's
probe (cutouts_probe.py) imports it as the engines' reader): DATA_DECISIONS and excluded_subbands read the exclusion list as the real
reader does (fake_params.json 'data_decisions'), so its rows agree with core/exclusions and 'excluded' tests the engine's exit 3;
ts_to_epoch_seconds and lst_deg_at are the real module's (the writer's view test)."""
import argparse, csv, glob, json, os, sys
sys.path.insert(0, '/lustre/gh/main/clv15')
import numpy as np
from astropy.io import fits
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fake_params.json')))
DATA_DECISIONS = P.get('data_decisions')
_CLV15_SS = []


def excluded_subbands(lst, date, path=DATA_DECISIONS):
    with open(path) as f:
        return {r['subband'].strip() for r in csv.DictReader(f) if r['lst'].strip() == lst and r['date'].strip() == date
                and r['verdict'].strip() == 'exclude'}


def _clv15_search():
    # the real clv15 phase3_snapshot_search: the module the real writer imports its times from in this fake's own process
    # (sys.path[0] = clv15 there), loaded under another name for the probe, which imports this file as phase3_snapshot_search
    if not _CLV15_SS:
        import importlib.util
        spec = importlib.util.spec_from_file_location('clv15_phase3_snapshot_search', '/lustre/gh/main/clv15/phase3_snapshot_search.py')
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _CLV15_SS.append(m)
    return _CLV15_SS[0]


def ts_to_epoch_seconds(ts):
    return _clv15_search().ts_to_epoch_seconds(ts)


def lst_deg_at(t):
    return _clv15_search().lst_deg_at(t)


def main():
    ap = argparse.ArgumentParser()
    for k in ('--lst', '--date', '--subband', '--stokes', '--mode', '--out'):
        ap.add_argument(k)
    ap.add_argument('--cutouts-from-cubes', action='store_true')
    a = ap.parse_args()
    cell = '%s_%s' % (a.lst, a.date)
    if cell in P.get('excluded', []):
        print("EXCLUDED: %s %s %s carries verdict 'exclude' - REFUSING to search (no output written)" % (a.lst, a.date, a.subband))
        raise SystemExit(3)
    if cell in P.get('refuse', []):
        raise RuntimeError("REFUSED: the %s %s %s V cube repeats 1 integrations and the search's frame list (fake) is missing"
                           % (a.lst, a.date, a.subband))
    if cell in P.get('crash', []):
        raise ValueError('fake engine crash: no refusal text')
    if cell in P.get('night', []):
        # the REAL engine's done line when the night rule refuses both Stokes (phase3_snapshot_search.regen_cutouts :1419-1420, the
        # NightRuleRefused text :1553-1554; generation 6, e.g. 18h 2025-10-15 32MHz in exopipe_ops/gen6_20261117/
        # gen6_cutout_regen_lwacalim05.log): no cutout written, exit 0
        why = ['REFUSED (night rule): no frame of %s %s %s %s passes (Sun above the horizon, or twilight in a band the solar audit '
               'flags)' % (a.lst, a.date, a.subband, S) for S in ('V', 'I')]
        print('2026-11-21 13:31:59,000 INFO CUTOUTS-REGEN %s %s %s: V None I None; refused: %s'
              % (a.lst, a.date, a.subband, '; '.join(why)), flush=True)
        raise SystemExit(0)
    import phase3_snapshot_cutouts as CUT
    root = os.environ['P3_SNAP_CUTOUT_ROOT']
    os.makedirs(a.out, exist_ok=True)
    n = {}
    for S in ('V', 'I'):
        p = os.path.join(os.environ['P3_SNAP_CUBE_ROOT'], cell, '%s_%s_%s_flowcube.fits' % (cell, a.subband, S))
        with fits.open(p) as h:
            cube = np.array(h['FRAMES'].data, np.float32)
            t = h['FRAME_TABLE'].data
            tss = [str(x) for x in t['ts']]
            hdrs = [fits.Header.fromstring(str(x), sep='\n') for x in t['header']]
        model = np.median(cube, axis=0).astype(np.float32)
        meta = [dict(ts=ts, date_obs=str(hd['DATE-OBS'])) for ts, hd in zip(tss, hdrs)]
        z = np.zeros(cube.shape[1:], np.float32)
        n[S] = CUT.write_cutouts(cube, model, meta, [True] * len(tss), hdrs[0], z, z, a.lst, a.date, a.subband, S, root=root)
        if P.get('corrupt'):
            for f in glob.glob(os.path.join(root, '*', a.subband, '*', '*_%s.fits' % S)):
                with fits.open(f, mode='update') as h:
                    h[0].data[1] = np.roll(h[0].data[1], 1, axis=1)
    if cell in P.get('touch', []):
        p = os.path.join(os.environ['P3_SNAP_CUBE_ROOT'], cell, '%s_%s_V_flowcube.fits' % (cell, a.subband))
        st = os.stat(p)
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 10))
    print('2026-11-02 00:00:00,000 INFO CUTOUTS-REGEN %s %s %s: V %s I %s' % (a.lst, a.date, a.subband, n['V'], n['I']), flush=True)


if __name__ == '__main__':
    main()
'''


def setup_fake_regen(excluded=(), corrupt=False, refuse=(), crash=(), night=(), touch=()):
    p = os.path.join(FAKE_DIR, 'fake_params.json')
    prm = json.load(open(p)) if os.path.exists(p) else {}
    prm.update(excluded=list(excluded), corrupt=corrupt, refuse=list(refuse), crash=list(crash), night=list(night),
               touch=list(touch), data_decisions=CFG.paths.DATA_DECISIONS)
    json.dump(prm, open(p, 'w'))
    fp = os.path.join(FAKE_DIR, CFG.photometry.ENGINE['cutouts_subband'])
    open(fp, 'w').write(FAKE_REGEN)
    FAKES['cutouts_subband'] = fp
    cut = os.path.join(FAKE_DIR, 'phase3_snapshot_cutouts.py')    # the code root's writer module, whose md5 the flux-scale
    if not os.path.lexists(cut):                                   # record carries: the REAL writer the fake imports (clv15
        os.symlink(os.path.join(CFG.paths.CLV15_ROOT, 'phase3_snapshot_cutouts.py'), cut)   # first on its sys.path)


FAKE_STAMP = r'''#!/usr/bin/env python
"""FAKE stamp_engine.py for tests/test_photometry.py (the stamp engine's seam): writes its argv and ad hoc set to stamp_argv.json;
fake_params.json 'stamp_excluded' cells exit 3 (EXCLUDED:), 'stamp_refuse' cells refuse (a failed parity, exit 2),
'stamp_one_parity' cells report one parity check, 'stamp_noref' cells have no current reference (exit 4, NO-REFERENCE:, nothing
written), 'stamp_night' cells cut V only (generation 6 refused I by the night rule); otherwise the REAL writer (clv15 phase3_snapshot_cutouts.write_cutouts) on the
synthetic cube into --out, V then I, a STAMP-PARITY line per Stokes and the STAMP-CUTOUTS line."""
import argparse, json, os, sys
sys.path.insert(0, '/lustre/gh/main/clv15')
import numpy as np
from astropy.io import fits
D = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(D, 'fake_params.json')))
ap = argparse.ArgumentParser()
for k in ('--code-root', '--ref-root', '--cell', '--band', '--out'):
    ap.add_argument(k, required=True)
a = ap.parse_args()
json.dump(dict(vars(a), samples=os.environ.get('P3_SNAP_CUTOUT_SAMPLES')), open(os.path.join(D, 'stamp_argv.json'), 'w'))
lst, date = a.cell.split('_', 1)
if a.cell in P.get('stamp_excluded', []):
    print("EXCLUDED: %s %s %s carries verdict 'exclude' - REFUSING to cut (no output written)" % (lst, date, a.band))
    raise SystemExit(3)
if a.cell in P.get('stamp_refuse', []):
    print('REFUSED: V: PARITY with generation 6 FAILED for (fake): pixels: max |difference| 1')
    raise SystemExit(2)
if a.cell in P.get('stamp_noref', []):
    print('NO-REFERENCE: no generation-6 flux-scale record (fake)')
    raise SystemExit(4)
import phase3_snapshot_cutouts as CUT
n = {'I': None}
night = a.cell in P.get('stamp_night', [])
for S in (('V',) if night else ('V', 'I')):
    p = os.path.join(os.environ['P3_SNAP_CUBE_ROOT'], a.cell, '%s_%s_%s_flowcube.fits' % (a.cell, a.band, S))
    with fits.open(p, memmap=False) as h:
        cube = np.array(h['FRAMES'].data, np.float32)
        t = h['FRAME_TABLE'].data
        tss = [str(x) for x in t['ts']]
        hdrs = [fits.Header.fromstring(str(x), sep='\n') for x in t['header']]
    model = np.median(cube, axis=0).astype(np.float32)
    meta = [dict(ts=ts, date_obs=str(hd['DATE-OBS'])) for ts, hd in zip(tss, hdrs)]
    z = np.zeros(cube.shape[1:], np.float32)
    n[S] = CUT.write_cutouts(cube, model, meta, [True] * len(tss), hdrs[0], z, z, lst, date, a.band, S, root=a.out)
    if not (S == 'I' and a.cell in P.get('stamp_one_parity', [])):
        print('STAMP-PARITY %s %s: equal to generation 6 (%s)' % (
            a.band, S, os.path.join(a.ref_root, 'LPT', a.band, 'REF', 'REF_%s_%s.fits' % (a.cell, S))), flush=True)
print('STAMP-CUTOUTS %s %s %s: V %s I %s' % (lst, date, a.band, n['V'], n['I'])
      + ('; refused: REFUSED (night rule): no frame of I passes (fake)' if night else ''), flush=True)
'''


def setup_fake_stamp(excluded=(), refuse=(), one_parity=(), noref=(), night=()):
    p = os.path.join(FAKE_DIR, 'fake_params.json')
    prm = json.load(open(p)) if os.path.exists(p) else {}
    prm.update(stamp_excluded=list(excluded), stamp_refuse=list(refuse), stamp_one_parity=list(one_parity),
               stamp_noref=list(noref), stamp_night=list(night))
    json.dump(prm, open(p, 'w'))
    fp = os.path.join(FAKE_DIR, os.path.basename(CFG.photometry.ENGINE_V2['cutouts_stamp']))
    open(fp, 'w').write(FAKE_STAMP)
    FAKES['cutouts_stamp'] = fp
    a = os.path.join(FAKE_DIR, 'stamp_argv.json')
    if os.path.exists(a):
        os.remove(a)


CUT_OUT = os.path.join(TMP, 'cut_out')
CUT_ROOT = os.path.join(CUT_OUT, 'photometry_genT')
CUT_CELL = '18h_2025-04-13'
CUT_COMMON = ['--tier', 'snapshot', '--stages', 'cutouts', '--cores', 'none', '--set', 'paths.SNAPSHOT_CUBES_ROOT=%s' % CUBES,
              '--set', 'paths.OPS_ROOT=%s' % CUT_OPS]


def root_state(root):
    """{relative path: sha256} of every file of a generation root, its staging and quarantine directories aside."""
    cc = CFG.photometry_cutouts
    out = {}
    for dp, dn, fn in os.walk(root):
        rel = os.path.relpath(dp, root)
        top = rel.split(os.sep)[0]
        if top == cc.STAGING_SUBDIR or top.startswith((cc.QUARANTINE_PREFIX, cc.FORCED_QUARANTINE_PREFIX)):
            continue
        for f in fn:
            out[os.path.normpath(os.path.join(rel, f))] = TC.sha256_file(os.path.join(dp, f))
    return out


def quarantine_rows(root, prefix=None):
    """{quarantine directory: its MANIFEST_sha256.csv rows} under a root."""
    pre = prefix or CFG.photometry_cutouts.QUARANTINE_PREFIX
    return {d: T.read_csv(os.path.join(d, 'MANIFEST_sha256.csv'))[1] for d in glob.glob(os.path.join(root, pre + '*'))
            if os.path.isfile(os.path.join(d, 'MANIFEST_sha256.csv'))}


def new_rows(before, after):
    """The quarantine manifest rows written between two quarantine_rows() readings (runs of this process that start within
    one second share a run id, hence a quarantine directory: rows are counted per directory)."""
    return [r for d, rs in after.items() for r in rs[len(before.get(d, [])):]]


def test_cutouts_snapshot():
    """The snapshot cutouts stage through its engine seam: a FAKE regeneration engine that runs the REAL writer on synthetic
    consolidated cubes (the default HWJ / 10 pc lists and the planets: what lands in the synthetic image)."""
    make_cube(CUT_CELL, CUT_SB, 'V', 21)
    make_cube(CUT_CELL, CUT_SB, 'I', 22)
    setup_fake_regen()
    unit = 'cutouts.%s.%s' % (CUT_CELL, CUT_SB)
    argv = ['photometry'] + CUT_COMMON + ['--cells', '%s_%s' % (CUT_CELL, CUT_SB), '--cutout-root', CUT_ROOT, '--out', CUT_OUT]
    rc, txt = step(argv + ['--dry-run'])
    check('cutouts --dry-run: one unit planned, nothing written', rc == 0 and 'unit cutouts.%s.%s' % (CUT_CELL, CUT_SB) in txt
          and not os.path.exists(CUT_OUT), txt)
    # PR 195 review item 10: the plan names the served generation by real paths - a link to the served snapshot root is it
    link = os.path.join(TMP, 'served_snapshot_link')
    os.symlink(CUT_ROOT, link)
    try:
        with patched(CFG.photometry, CUTOUT_ROOTS=dict(CFG.photometry.CUTOUT_ROOTS, snapshot=CUT_ROOT)):
            rc_l, txt_l = step(['photometry'] + CUT_COMMON + ['--cells', '%s_%s' % (CUT_CELL, CUT_SB), '--cutout-root', link,
                                                              '--out', CUT_OUT, '--dry-run'])
    finally:
        os.remove(link)
    gs = CFG.photometry.GENERATIONS['snapshot']
    check('cutouts --dry-run, --cutout-root a LINK to the (patched) served snapshot root: the plan says generation %s, not '
          '"not served" (real paths), and C-INPLACE refuses it without --in-place (exit 2); the unpatched dry run above says '
          '"not served" for its own root' % gs, rc_l == 2 and '(generation %s)' % gs in txt_l and 'not served' not in txt_l
          and 'WOULD REFUSE C-INPLACE' in txt_l and '(generation not served)' in txt and not os.path.exists(CUT_OUT),
          (rc_l, txt_l[-600:]))
    rc, txt = step(argv)
    rec = records(CUT_OUT).get(unit, {})
    man = [o['path'] for o in rec.get('outputs', []) if o['class'] == 'photometry_cutout_manifest']
    fsr = [o['path'] for o in rec.get('outputs', []) if o['class'] == 'photometry_fluxscale_record']
    tests = {t['name']: t['passed'] for t in rec.get('tests', [])}
    files = sorted(glob.glob(os.path.join(CUT_ROOT, '*', CUT_SB, '*', '*.fits')))
    check('cutouts (FAKE engine + the REAL writer on synthetic cubes): unit done, %d cutouts placed, the manifest and the '
          'flux-scale record written, the staged files fsynced at their header-implied size and as many as the engine counted '
          '(W1 / W2), identity V / I pass, CM1 / CM2 pass on the STAGED files before placement and again once placed, checks '
          '(a) and (c) and the record\'s FS1 pass, the staging directory removed' % len(files),
          rc == 0 and rec.get('status') == 'done' and len(man) == 1 and len(fsr) == 1 and os.path.isfile(fsr[0]) and files
          and all(tests.values())
          and set(tests) >= {'photometry_cutout_manifest.I1_identity_V', 'photometry_cutout_manifest.I1_identity_I',
                             'photometry_cutout_manifest.CM1_files', 'photometry_cutout_manifest.CM2_one_per_key',
                             'photometry_cutout_manifest.CM1_files_staged', 'photometry_cutout_manifest.CM2_one_per_key_staged',
                             'photometry_cutout_manifest.W1_fsync_size', 'photometry_cutout_manifest.W2_count',
                             'photometry_cutout_manifest.GA_fluxscale_record_V',
                             'photometry_cutout_manifest.GA_fluxscale_record_I',
                             'photometry_cutout_manifest.GC_targets_V', 'photometry_cutout_manifest.GC_targets_I',
                             'photometry_fluxscale_record.fs1_record'}
          and not os.path.exists(os.path.join(CUT_ROOT, CFG.photometry_cutouts.STAGING_SUBDIR)), (rc, rec.get('reason'), tests,
                                                                                                  txt[-1500:]))
    rows = TC.read_manifest(man[0])[1] if man else []
    check('manifest: one row per placed cutout, sha256 of the placed bytes', len(rows) == len(files) and all(
        TC.sha256_file(os.path.join(CUT_ROOT, r['file'])) == r['sha256'] for r in rows), (len(rows), len(files)))
    smp = sorted({r['sample'] for r in rows})
    check('the default target set: HWJ and 10 pc (the pinned lists) in the synthetic image (%s)' % smp,
          set(smp) <= {'HWJ', '10pc', 'SolarSystem'} and 'HWJ' in smp, smp)
    h0 = {r['file']: r['sha256'] for r in rows}
    with patched(record, git_commit=lambda path: 'abc1234'):
        step(argv)
        rc, txt = step(argv + ['--resume'])
    check('--resume (clean tree): the unit is skipped (inputs, cutout root, outputs unchanged)',
          rc == 0 and ': skipped (' in txt, txt[-800:])
    vcube = os.path.join(CUBES, CUT_CELL, '%s_%s_V_flowcube.fits' % (CUT_CELL, CUT_SB))
    results = os.path.join(CUT_OPS, CFG.photometry_fluxscale.RESCALE_RESULTS_DIR, 'RESULTS_test.csv')
    plan = os.path.join(CUT_OPS, 'snapshot_cube_rescale_plan_2026test.csv')

    def vrecord():
        return ((records(CUT_OUT).get(unit, {}).get('inputs') or {}).get(vcube) or {}).get('rescale_record')
    # the unit's resume identity is the RESOLVED record of each cube it reads, never the whole record files (review of
    # PR 153, finding 3, follow-up): (i) a row for another cube, (ii) a newer row of its cube, (iii) its plan row's status
    with patched(record, git_commit=lambda path: 'abc1234'):
        record_cube(os.path.join(CUBES, 'another_cell', 'another_cube_V_flowcube.fits'))
        rc, txt = step(argv + ['--resume'])
    check('--resume after a rescale RESULTS row appended for ANOTHER cube (review of PR 153, finding 3, follow-up): the unit '
          'is skipped (its cubes\' resolved records unchanged; the record files are not its inputs)',
          rc == 0 and ': skipped (' in txt and results not in (records(CUT_OUT).get(unit, {}).get('inputs') or {}), txt[-800:])
    n_res = sum(1 for _ in open(results))
    with patched(record, git_commit=lambda path: 'abc1234'):
        record_cube(vcube)                      # a newer rescale RESULTS row of the V cube (the same factor, same cube bytes)
        rc, txt = step(argv + ['--resume'])
    rec, vr = records(CUT_OUT).get(unit, {}), vrecord()
    check('--resume after a newer rescale RESULTS row of the unit\'s V cube, the cube\'s bytes unchanged (review of PR 153, '
          'finding 3): the unit is not skipped (inputs_listing_sha1 changed), it re-runs through the gate and is done; its '
          'record names the V cube\'s resolved record, the new row (%s:%d)' % (os.path.basename(results), n_res + 1),
          rc == 0 and 'resume %s: not skipped (inputs_listing_sha1 changed)' % unit in txt and ': skipped (' not in txt
          and rec.get('status') == 'done'
          and 'photometry_fluxscale_record.fs1_record' in {t['name'] for t in rec.get('tests', [])}
          and (vr or {}).get('row') == '%s:%d' % (results, n_res + 1) and vr.get('source') == 'rescale-results'
          and abs(vr.get('factor', 0) - 1.0) < 1e-9, (txt[-800:], vr))
    # (iii) the V cube's record from a plan: its RESULTS rows renamed in place (the other rows keep their line numbers)
    shutil.copy2(results, results + '.orig')
    lines = open(results).read().splitlines(True)
    with open(results + '.tmp', 'w') as f:
        f.writelines([lines[0]] + [ln.replace(vcube, vcube + '.elsewhere') for ln in lines[1:]])
    os.replace(results + '.tmp', results)

    def write_plan(status):
        with open(plan + '.tmp', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['cube', 'cell', 'subband', 'stokes', 'status', 'bytes', 'factor'])
            w.writerow([vcube, CUT_CELL, CUT_SB, 'V', status, '0', '1.000000'])
        os.replace(plan + '.tmp', plan)
    with patched(record, git_commit=lambda path: 'abc1234'):
        write_plan('done')
        rc, txt = step(argv + ['--resume'])
        rec, vr = records(CUT_OUT).get(unit, {}), vrecord()
        ok1 = (rc == 0 and 'resume %s: not skipped (inputs_listing_sha1 changed)' % unit in txt and rec.get('status') == 'done'
               and vr == {'source': 'plan-native', 'row': '%s:2' % plan, 'status': 'done', 'factor': 1.0})
        rc, txt0 = step(argv + ['--resume'])
        ok2 = rc == 0 and ': skipped (' in txt0
        write_plan('failed')
        rc, txt = step(argv + ['--resume'])
    rec = records(CUT_OUT).get(unit, {})
    check('--resume after the plan row of the unit\'s V cube changes status (done -> failed; review of PR 153, finding 3, '
          'follow-up): with its record from the plan the unit re-ran (done, its record names the plan row) and a second '
          '--resume skipped it; after the status change it is not skipped, it re-runs and the gate refuses it (C-FLUXSCALE, '
          'no rescale record) before the engine', ok1 and ok2 and rc == 2 and 'resume %s: not skipped' % unit in txt
          and rec.get('status') == 'refused' and 'C-FLUXSCALE' in (rec.get('reason') or '')
          and 'no rescale record' in (rec.get('reason') or ''), (ok1, ok2, rc, rec.get('reason'), txt[-800:]))
    os.replace(results + '.orig', results)
    os.remove(plan)
    s0, q0 = root_state(CUT_ROOT), quarantine_rows(CUT_ROOT)
    rc, txt = step(argv)
    rows2 = TC.read_manifest(man[0])[1]
    qr = new_rows(q0, quarantine_rows(CUT_ROOT))
    check('a re-run replaces the unit\'s files (same names: no stale time stamp), done - each file it replaces (%d cutouts, '
          'the unit manifest and the flux-scale record) moved to the quarantine first with its sha256, never overwritten '
          '(review F2)' % len(h0),
          rc == 0 and sorted(r['file'] for r in rows2) == sorted(h0) and len(qr) == len(h0) + 2
          and all(r['reason'].startswith('replaced by %s' % unit) for r in qr)
          and sorted(r['sha256'] for r in qr) == sorted(s0.values()), (txt[-800:], len(qr)))
    # a stale time stamp of a written key (the 12h 2024-12-31 defect) and an orphan: refused, then quarantined with --fresh
    f0 = os.path.join(CUT_ROOT, rows2[0]['file'])
    stale = f0.replace(f0.split('_')[-2], f0.split('_')[-2][:-1] + ('0' if f0.split('_')[-2][-1] != '0' else '1'))
    shutil.copy(f0, stale)
    orphan_d = os.path.join(CUT_ROOT, rows2[0]['sample'], CUT_SB, 'Not_A_Written_Object')
    os.makedirs(orphan_d)
    orphan = os.path.join(orphan_d, 'Not_A_Written_Object_' + os.path.basename(f0).split('_', len(rows2[0]['object'].split('_')))[-1])
    shutil.copy(f0, orphan)
    rc, txt = step(argv)
    check('C-STALE: another time stamp of a written key and a file of the cell the unit did not write refuse the unit (exit 2), '
          'nothing placed over them', rc == 2 and 'C-STALE' in txt and os.path.exists(stale) and os.path.exists(orphan), txt[-1200:])
    hs = TC.sha256_file(stale)
    q0 = quarantine_rows(CUT_ROOT)
    rc, txt = step(argv + ['--fresh'])
    qr = new_rows(q0, quarantine_rows(CUT_ROOT))
    sup = [r for r in qr if r['reason'].startswith('superseded by')]
    check('C-STALE --fresh: both moved to <root>/quarantine_superseded_cutouts_<run id>/ with their sha256 (never deleted), the '
          'unit done and CM2 passes', rc == 0 and not os.path.exists(stale) and not os.path.exists(orphan) and len(sup) == 2
          and hs in {r['sha256'] for r in sup}, (txt[-800:], qr))
    # an identity failure refuses BEFORE anything reaches the root; staging kept
    before = root_state(CUT_ROOT)
    setup_fake_regen(corrupt=True)
    rc, txt = step(argv)
    rec = records(CUT_OUT).get(unit, {})
    check('C-IDENTITY: a cutout whose plane is shifted refuses the unit (exit 2), the root unchanged, the staging directory '
          'kept and named', rc == 2 and 'C-IDENTITY' in txt and before == root_state(CUT_ROOT)
          and rec.get('meta', {}).get('staging') and os.path.isdir(rec['meta']['staging']), txt[-1200:])
    # review F2: the manifest's content tests run on the STAGED files (the review's reproduction place_before_test.py: CM1
    # made to fail) - refused before anything is placed or quarantined, the root as it was
    setup_fake_regen()
    q0 = quarantine_rows(CUT_ROOT)
    real_structure = TC.structure
    TC.structure = lambda p: (False, None, 'test: forced structure failure')
    try:
        rc, txt = step(argv)
    finally:
        TC.structure = real_structure
    rec = records(CUT_OUT).get(unit, {})
    stg = rec.get('meta', {}).get('staging')
    check('C-CONTENT (review F2): CM1 failing on the STAGED cutouts refuses the unit before placement (exit 2) - the root '
          'byte-identical, nothing quarantined, the staging directory kept with the new files', rc == 2
          and 'C-CONTENT' in rec.get('reason', '') and before == root_state(CUT_ROOT)
          and not new_rows(q0, quarantine_rows(CUT_ROOT))
          and stg and len(glob.glob(os.path.join(stg, '*', CUT_SB, '*', '*.fits'))) == len(h0),
          (rec.get('reason'), txt[-800:]))
    # ... and a failure AFTER placement (the class tests on the placed manifest) undoes every move
    reg = validate.tests_for('photometry_cutout_manifest')
    orig = list(reg)
    cm2 = dict(orig)['CM2_one_per_key']

    def cm2_fails_placed(path, **ctx):
        if '/%s/' % CFG.photometry_cutouts.STAGING_SUBDIR in path:
            return cm2(path, **ctx)
        return False, None, 'test: forced failure on the placed manifest'
    reg[:] = [(n, cm2_fails_placed if n == 'CM2_one_per_key' else f) for n, f in orig]
    try:
        rc, txt = step(argv)
    finally:
        reg[:] = orig
    rec = records(CUT_OUT).get(unit, {})
    stg = rec.get('meta', {}).get('staging')
    qr = new_rows(q0, quarantine_rows(CUT_ROOT))
    moved = [r for r in qr if r['reason'].startswith('replaced by')]
    back = [r for r in qr if r['reason'].startswith('restored:')]
    check('C-PLACE (review F2): a content test failing on the PLACED files undoes the placement (exit 2) - the new files back '
          'in the staging directory, every replaced file back in place (the root byte-identical), each move and its restore in '
          'the quarantine manifest', rc == 2 and 'C-PLACE' in rec.get('reason', '') and before == root_state(CUT_ROOT)
          and len(moved) == len(back) == len(before) and sorted(r['sha256'] for r in back) == sorted(before.values())
          and stg and len(glob.glob(os.path.join(stg, '*', CUT_SB, '*', '*.fits'))) == len(h0)
          and rec.get('meta', {}).get('placement_undone', {}).get('problems') == [], (rec.get('reason'), len(moved), len(back)))
    # C-FLUXSCALE INSIDE the placement transaction (review of PR 153, finding 1): the V cube replaced by a copy of the same
    # size with its mtime copied while the files are placed - the flux-scale record's FS1 (path, size, mtime) cannot see it;
    # the cubes' identity check (inode, ctime) fails and every move is undone
    before = root_state(CUT_ROOT)
    vcube = os.path.join(CUBES, CUT_CELL, '%s_%s_V_flowcube.fits' % (CUT_CELL, CUT_SB))
    real_place = SC.place

    def place_then_copy(root_, pairs, placed, created):
        real_place(root_, pairs, placed, created)
        shutil.copy2(vcube, vcube + '.copy')
        os.replace(vcube + '.copy', vcube)
    SC.place = place_then_copy
    try:
        rc, txt = step(argv)
    finally:
        SC.place = real_place
    rec = records(CUT_OUT).get(unit, {})
    tests = {t['name']: t['passed'] for t in rec.get('tests', [])}
    check('C-PLACE: the V cube replaced by a same-size copy with its mtime copied during the placement - FS1 passes, the cubes\' '
          'identity check inside the transaction (GP_cubes_unchanged: inode, ctime) fails: the placement undone (exit 2), the '
          'root byte-identical', rc == 2 and 'C-PLACE' in rec.get('reason', '') and 'GP_cubes_unchanged' in rec.get('reason', '')
          and 'V cube ino changed' in rec.get('reason', '') and tests.get('photometry_fluxscale_record.fs1_record') is True
          and before == root_state(CUT_ROOT), (rec.get('reason'), tests, txt[-600:]))
    # C-FLUXSCALE BEFORE the engine (lib/photometry/fluxscale.py, gen6_cube_gate_DRAFT.py): the V cube's newest rescale record
    # names another factor than its FSAPPLD card - the dry run names the refusal; the run refuses (exit 2) with the engine not
    # started (no staging directory), the root byte-identical
    before = root_state(CUT_ROOT)
    q0 = quarantine_rows(CUT_ROOT)
    vcube = os.path.join(CUBES, CUT_CELL, '%s_%s_V_flowcube.fits' % (CUT_CELL, CUT_SB))
    record_cube(vcube, fs=1.5)
    try:
        rc_d, txt_d = step(argv + ['--dry-run'])
        rc, txt = step(argv)
    finally:
        record_cube(vcube)
    rec = records(CUT_OUT).get(unit, {})
    check('C-FLUXSCALE before the engine: FSAPPLD 1.0 against a rescale record of 1.5 - the dry run says the unit would '
          'refuse; the run refuses it (exit 2), the engine not started (no staging directory), the root byte-identical, '
          'nothing quarantined', rc_d == 0 and 'would refuse C-FLUXSCALE' in txt_d and '1 of 1 unit(s) would refuse' in txt_d
          and rc == 2 and 'C-FLUXSCALE' in rec.get('reason', '') and 'the engine not started' in rec.get('reason', '')
          and 'FSAPPLD 1.000000 != recorded 1.500000' in rec.get('reason', '') and not rec.get('meta', {}).get('staging')
          and before == root_state(CUT_ROOT) and not new_rows(q0, quarantine_rows(CUT_ROOT)), (rec.get('reason'), txt_d[-600:]))
    # ... and AFTER the cut, before placement: the V cube changes while the engine cuts (its mtime) - refused, nothing placed
    setup_fake_regen(touch=[CUT_CELL])
    try:
        rc, txt = step(argv)
    finally:
        setup_fake_regen()
    rec = records(CUT_OUT).get(unit, {})
    stg = rec.get('meta', {}).get('staging')
    check('C-FLUXSCALE re-check after the cut: a cube changed during the cut (mtime) refuses the unit before placement (exit '
          '2) - the root byte-identical, nothing quarantined, the staging directory kept with the new files',
          rc == 2 and 'C-FLUXSCALE' in rec.get('reason', '') and 'changed' in rec.get('reason', '')
          and before == root_state(CUT_ROOT) and not new_rows(q0, quarantine_rows(CUT_ROOT))
          and stg and len(glob.glob(os.path.join(stg, '*', CUT_SB, '*', '*.fits'))) == len(h0), (rec.get('reason'), txt[-600:]))
    # C-GENCHECK: a content check of the regeneration failing on the STAGED cutouts (check (c), forced) - refused before
    # placement
    from exopipe.phase3.lib.photometry import tests_fluxscale as TF
    real_c = TF.check_c
    TF.check_c = lambda *a, **k: (False, 0, 'test: forced failure of check (c)')
    try:
        rc, txt = step(argv)
    finally:
        TF.check_c = real_c
    rec = records(CUT_OUT).get(unit, {})
    stg = rec.get('meta', {}).get('staging')
    check('C-GENCHECK: check (c) failing on the staged cutouts refuses the unit before placement (exit 2) - the root '
          'byte-identical, nothing quarantined, the staging directory kept', rc == 2 and 'C-GENCHECK' in rec.get('reason', '')
          and 'GC_targets_' in rec.get('reason', '') and before == root_state(CUT_ROOT)
          and not new_rows(q0, quarantine_rows(CUT_ROOT)) and stg and os.path.isdir(stg), (rec.get('reason'), txt[-600:]))
    # review F8: a regeneration that writes nothing for its (cell, band) - here the engine's data_decisions refusal - while the
    # root still holds that (cell, band)'s files: they are not the current regeneration's
    setup_fake_regen(excluded=[CUT_CELL])
    left = sorted(glob.glob(os.path.join(CUT_ROOT, '*', CUT_SB, '*', '*.fits')))
    rc, txt = step(argv)
    why = records(CUT_OUT).get(unit, {}).get('reason', '')
    check('C-EXCLUDED with that (cell, band)\'s %d files still in the root: refused (C-STALE, exit 2), nothing moved (review F8)'
          % len(left), rc == 2 and 'C-STALE' in why and 'C-EXCLUDED' in why and left and all(map(os.path.exists, left)),
          (why, txt[-600:]))
    q0 = quarantine_rows(CUT_ROOT)
    rc, txt = step(argv + ['--fresh'])
    rec = records(CUT_OUT).get(unit, {})
    qr = new_rows(q0, quarantine_rows(CUT_ROOT))
    mfile = os.path.join(CUT_ROOT, CFG.photometry_cutouts.MANIFEST_SUBDIR, '10s', '%s_%s.csv' % (CUT_CELL, CUT_SB))
    sfile = os.path.join(CUT_ROOT, CFG.photometry_fluxscale.SIDECAR_SUBDIR, CUT_SB, '%s_%s_fluxscale.json' % (CUT_CELL, CUT_SB))
    check('C-EXCLUDED --fresh: the files, the unit\'s earlier manifest (which lists them) and its flux-scale record (review of '
          'PR 153, finding 2) move to the quarantine with their sha256 and the unit has no input (exit 3) - the engine\'s '
          'data_decisions refusal is an outcome, never a failure',
          rc == 3 and 'C-EXCLUDED' in rec.get('reason', '') and not any(map(os.path.exists, left))
          and not os.path.exists(mfile) and not os.path.exists(sfile) and len(qr) == len(left) + 2
          and any(r['moved_from'] == sfile for r in qr), (rec.get('reason'), len(qr), txt[-600:]))
    rc, txt = step(argv)
    why = records(CUT_OUT).get(unit, {}).get('reason', '')
    check('C-EXCLUDED with nothing of it left in the root: no input (exit 3)', rc == 3 and 'C-EXCLUDED' in why
          and 'C-STALE' not in why, (why, txt[-600:]))
    setup_fake_regen()
    rc, txt = step(['photometry'] + CUT_COMMON + ['--cutout-root', CUT_ROOT, '--out', CUT_OUT])
    check('C-CELLS: a regeneration without --cells refuses (exit 2)', rc == 2 and 'C-CELLS' in txt, txt)
    for root, what in ((CFG.photometry.RETIRED_CUTOUT_ROOTS[0], 'the retired generation 4'),
                       (os.path.join(CFG.photometry.CUTOUT_ROOTS['snapshot']), 'the served generation (a production root)')):
        rc, txt = step(['photometry'] + CUT_COMMON + ['--cells', '%s_%s' % (CUT_CELL, CUT_SB), '--cutout-root', root,
                                                      '--out', CUT_OUT, '--dry-run'])
        check('C-ROOT: --cutout-root %s refuses (dry run, exit 2, nothing written)' % what,
              rc == 2 and 'C-ROOT' in txt and not os.path.exists(os.path.join(root, CFG.photometry_cutouts.STAGING_SUBDIR)), txt)


def make_dup_cube(cubes, cell, sb, stokes, seed):
    """A consolidated cube whose frame 1 repeats the integration (DATE-OBS) of frame 0 - a duplicate-run cube (the review's
    reproduction, P_photometry_evidence/engine_refusal2.py)."""
    from astropy.io import fits
    rng = np.random.default_rng(seed)
    frames = rng.normal(0, 1, (NT_C, NPX_C, NPX_C)).astype(np.float32)
    ts = cube_ts(NT_C, cell.split('_', 1)[1].replace('-', ''))
    hdrs = []
    for k in range(NT_C):
        h = cube_header(k, ts[k])
        if k == 1:
            h['DATE-OBS'] = cube_header(0, ts[0])['DATE-OBS']
        hdrs.append(h.tostring(sep='\n'))
    d = os.path.join(cubes, cell)
    os.makedirs(d, exist_ok=True)
    tab = fits.BinTableHDU.from_columns([fits.Column(name='ts', format='15A', array=np.array(ts)),
                                         fits.Column(name='header', format='%dA' % max(len(x) for x in hdrs),
                                                     array=np.array(hdrs))], name='FRAME_TABLE')
    p = os.path.join(d, '%s_%s_%s_flowcube.fits' % (cell, sb, stokes))
    fits.HDUList([fits.PrimaryHDU(header=fits.Header([('FSAPPLD', 1.0)])), fits.ImageHDU(frames, name='FRAMES'),
                  tab]).writeto(p, overwrite=True)
    record_cube(p)


def test_engine_refusal_carry_on():
    """Review F3: an engine REFUSAL refuses its unit (C-ENGINE, exit 2) and an engine crash is that unit's error (exit 1); either
    way the stage goes on with the next unit (production's drivers marked the job FAILED and went on). Fake engine (one cell
    refusing or crashing, the next one cut) and the REAL engine on the review's reproduction (two duplicate-run cubes without
    the search's frame list)."""
    cell2 = '18h_2025-04-14'
    make_cube(cell2, CUT_SB, 'V', 23)
    make_cube(cell2, CUT_SB, 'I', 24)
    cells = '%s_%s,%s_%s' % (CUT_CELL, CUT_SB, cell2, CUT_SB)
    for kind, rc_want, st_want, code in (('refuse', 2, 'refused', 'C-ENGINE'), ('crash', 1, 'error', 'fake engine crash')):
        setup_fake_regen(**{kind: [CUT_CELL]})
        out = os.path.join(TMP, 'f3_%s' % kind)
        root = os.path.join(out, 'photometry_genT')
        rc, txt = step(['photometry'] + CUT_COMMON + ['--cells', cells, '--cutout-root', root, '--out', out])
        recs = records(out)
        a, b = recs.get('cutouts.%s.%s' % (CUT_CELL, CUT_SB), {}), recs.get('cutouts.%s.%s' % (cell2, CUT_SB), {})
        placed = glob.glob(os.path.join(root, '*', CUT_SB, '*', '*.fits'))
        check('the engine %s on %s: that unit %s (%s), the next cell %s still cut and placed (done), the run exits %d'
              % ('refusing' if kind == 'refuse' else 'crashing', CUT_CELL, st_want, code, cell2, rc_want),
              rc == rc_want and a.get('status') == st_want and code in str(a.get('reason')) + ' '.join(a.get('notes', []))
              and b.get('status') == 'done' and placed and all(TC._header_cell(p) == cell2 for p in placed),
              (rc, a.get('status'), str(a.get('reason'))[:300], b.get('status'), txt[-800:]))
    # the night rule refusing both Stokes: the engine exits 0 having written nothing, its done line in the production form
    # ('V None I None; refused: REFUSED (night rule): ...; REFUSED (night rule): ...') - a unit with no input (C-NOCUT),
    # never a done record
    setup_fake_regen(night=[CUT_CELL])
    out = os.path.join(TMP, 'f3_night')
    root = os.path.join(out, 'photometry_genT')
    rc, txt = step(['photometry'] + CUT_COMMON + ['--cells', '%s_%s' % (CUT_CELL, CUT_SB), '--cutout-root', root, '--out', out])
    recs = records(out)
    a = recs.get('cutouts.%s.%s' % (CUT_CELL, CUT_SB), {})
    notes = ' '.join(a.get('notes', []))
    check('the night-rule refusal of both Stokes (the engine\'s done line "V None I None; refused: REFUSED (night rule) '
          '..."): the unit has no input (C-NOCUT, exit 3), the refusal kept in its notes, outcome V/I None, nothing placed, '
          'no done record',
          rc == 3 and a.get('status') == 'no-input' and 'C-NOCUT' in str(a.get('reason'))
          and 'the search refused (night rule): REFUSED (night rule)' in notes
          and a.get('meta', {}).get('engine_outcome') == {'V': 'None', 'I': 'None'}
          and not glob.glob(os.path.join(root, '*', CUT_SB, '*', '*.fits'))
          and not [n for n, r in recs.items() if r.get('status') == 'done'],
          (rc, {n: (r.get('status'), str(r.get('reason'))[:200]) for n, r in recs.items()}, notes[:300], txt[-800:]))
    setup_fake_regen()
    cubes = os.path.join(TMP, 'f3_real', 'cubes')
    for cl in (CUT_CELL, cell2):
        for S, seed in (('V', 21), ('I', 22)):
            make_dup_cube(cubes, cl, CUT_SB, S, seed)
    out = os.path.join(TMP, 'f3_real', 'out')
    fake = FAKES.pop('cutouts_subband')
    try:
        rc, txt = step(['photometry', '--tier', 'snapshot', '--stages', 'cutouts', '--cores', 'none', '--set',
                        'paths.SNAPSHOT_CUBES_ROOT=%s' % cubes, '--set', 'paths.OPS_ROOT=%s' % CUT_OPS, '--cells', cells,
                        '--cutout-root', os.path.join(TMP, 'f3_real', 'root'), '--out', out])
    finally:
        FAKES['cutouts_subband'] = fake
    recs = records(out)
    st = {n: (r.get('status'), str(r.get('reason'))[:200]) for n, r in recs.items()}
    check('the REAL engine (the review\'s reproduction engine_refusal2.py): both duplicate-run cells REFUSED by the engine are '
          'refused units (C-ENGINE, exit 2), the second one run after the first - no crash of the run',
          rc == 2 and len(recs) == 2 and all(s == 'refused' and 'C-ENGINE' in why and 'REFUSED' in why
                                             for s, why in st.values()), (rc, st, txt[-600:]))


def test_cutouts_stamp():
    """Ad hoc targets on a subband: the stamp engine (photometry.ENGINE_V2['cutouts_stamp']; Gregg 2026-11-21, R-GREGG-20261121-
    THREE-DECISIONS-APPROVED item 2) through its seam - a FAKE stamp engine that runs the REAL writer on the synthetic cubes - with
    the step's own checks (identity with the cube, manifest, placement); its exclusion (exit 3), its refusal (a failed parity)
    and a missing parity report; no current generation-6 reference (exit 4): the regeneration engine cuts the unit; generation 6
    refused I by the night rule: V cut and placed, I not, one parity report; a run without --targets keeps the regeneration engine;
    STAMP_REFERENCE_ROOT and ENGINE_V2 are protected keys."""
    from exopipe.phase3.lib.photometry import steps_cutouts as SC
    setup_fake_regen()
    setup_fake_stamp()
    ref = os.path.join(TMP, 'stamp_ref')
    rec_path = os.path.join(ref, '_fluxscale', CUT_SB, '%s_%s_fluxscale.json' % (CUT_CELL, CUT_SB))
    os.makedirs(os.path.dirname(rec_path), exist_ok=True)
    with open(rec_path, 'w') as f:
        f.write('{}')
    common = ['photometry'] + CUT_COMMON + ['--cells', '%s_%s' % (CUT_CELL, CUT_SB)]
    for key in ('photometry_cutouts.STAMP_REFERENCE_ROOT=%s' % ref, 'photometry.ENGINE_V2={}'):
        rc, txt = step(common + ['--set', key, '--out', os.path.join(TMP, 'stamp_protected'), '--dry-run'])
        check('stamp: --set %s is refused (a protected key, exit 2)' % key.split('=')[0], rc == 2 and 'REFUSED' in txt, txt[-400:])
    with patched(CFG.photometry_cutouts, STAMP_REFERENCE_ROOT=ref):
        _cutouts_stamp_runs(SC, ref, rec_path, common)
    setup_fake_stamp()


def _cutouts_stamp_runs(SC, ref, rec_path, common):
    # without --targets: the regeneration engine, the stamp engine not run; its HWJ objects give the ad hoc list
    out0 = os.path.join(TMP, 'stamp_default')
    rc, txt = step(common + ['--cutout-root', os.path.join(out0, 'photometry_genT'), '--out', out0])
    objs = sorted(os.listdir(os.path.join(out0, 'photometry_genT', 'HWJ', CUT_SB))) \
        if os.path.isdir(os.path.join(out0, 'photometry_genT', 'HWJ', CUT_SB)) else []
    check('stamp: a run without --targets cuts with the regeneration engine (the stamp engine not run; %d HWJ objects)'
          % len(objs), rc == 0 and objs and not os.path.exists(os.path.join(FAKE_DIR, 'stamp_argv.json')), txt[-800:])
    if not objs:
        return
    ent = [r for r in csv.DictReader(open(os.path.join(CFG.paths.CLV15_ROOT, CFG.photometry.SAMPLE_FILES['HWJ']),
                                          encoding='utf-8-sig')) if T.safe_name(r['common_name']) == objs[0]][0]
    adhoc = os.path.join(TMP, 'stamp_adhoc.csv')
    with open(adhoc, 'w') as f:
        f.write('name,ra,dec\n%s,%s,%s\n' % (ent['common_name'], ent['ra_current'], ent['dec_current']))
    unit = 'cutouts.%s.%s%s' % (CUT_CELL, CUT_SB, SC.tag_suffix([('ADHOC', adhoc)]))

    def run(tag, **fake):
        setup_fake_stamp(**fake)
        out = os.path.join(TMP, 'stamp_%s' % tag)
        root = os.path.join(out, 'photometry_genT')
        rc, txt = step(common + ['--targets', 'ADHOC=%s' % adhoc, '--cutout-root', root, '--out', out])
        argv = os.path.join(FAKE_DIR, 'stamp_argv.json')
        return (rc, txt, records(out).get(unit, {}), json.load(open(argv)) if os.path.exists(argv) else {},
                sorted(glob.glob(os.path.join(root, '*', CUT_SB, '*', '*.fits'))), root)

    rc, txt, rec, argv, files, root = run('ok')
    tests = {t['name']: t['passed'] for t in rec.get('tests', [])}
    par = (rec.get('meta') or {}).get('stamp_parity') or []
    refs = [os.path.join(ref, 'LPT', CUT_SB, 'REF', 'REF_%s_%s.fits' % (CUT_CELL, S)) for S in 'VI']
    inp = rec.get('inputs') or {}
    check('stamp: --targets on a subband runs the stamp engine (--ref-root = STAMP_REFERENCE_ROOT, --code-root = the regeneration '
          'engine\'s root, --out = the unit\'s staging directory, the ad hoc set in its environment): unit done, the V and I '
          'cutouts of the ad hoc target placed, identity V / I with the cube pass, both parity reports kept, the flux-scale record '
          'and the two reference cutouts recorded as inputs',
          rc == 0 and rec.get('status') == 'done' and argv.get('ref_root') == ref
          and argv.get('code_root') == os.path.dirname(FAKES['cutouts_subband']) and argv.get('cell') == CUT_CELL
          and argv.get('band') == CUT_SB and str(argv.get('out', '')).startswith(os.path.join(root, '_staging'))
          and argv.get('samples') == 'ADHOC=%s' % adhoc
          and [os.path.basename(f) for f in files] and all('/ADHOC/' in f for f in files) and len(files) == 2
          and tests.get('photometry_cutout_manifest.I1_identity_V') and tests.get('photometry_cutout_manifest.I1_identity_I')
          and len(par) == 2 and os.path.abspath(rec_path) in inp and all(os.path.abspath(r) in inp for r in refs),
          (rc, rec.get('status'), str(rec.get('reason'))[:300], argv, files, tests, par, txt[-800:]))
    rc, txt, rec, argv, files, root = run('excluded', excluded=[CUT_CELL])
    check('stamp: the engine\'s exclusion (exit 3): the unit has no input (C-EXCLUDED, exit 3), nothing placed',
          rc == 3 and 'C-EXCLUDED' in str(rec.get('reason')) and not files, (rc, rec.get('reason'), txt[-600:]))
    rc, txt, rec, argv, files, root = run('refuse', refuse=[CUT_CELL])
    check('stamp: the engine\'s refusal (a failed parity, exit 2): the unit refused (C-ENGINE, exit 2), nothing placed',
          rc == 2 and rec.get('status') == 'refused' and 'C-ENGINE' in str(rec.get('reason'))
          and 'PARITY' in str(rec.get('reason')) and not files, (rc, rec.get('status'), rec.get('reason'), txt[-600:]))
    rc, txt, rec, argv, files, root = run('oneparity', one_parity=[CUT_CELL])
    check('stamp: one parity report instead of two: the unit refused (C-ENGINE, exit 2), nothing placed',
          rc == 2 and rec.get('status') == 'refused' and '1 parity checks' in str(rec.get('reason')) and not files,
          (rc, rec.get('status'), rec.get('reason'), txt[-600:]))
    rc, txt, rec, argv, files, root = run('noref', noref=[CUT_CELL])
    meta = rec.get('meta') or {}
    check('stamp: no current generation-6 reference (exit 4): the regeneration engine cuts the unit - done, the V and I cutouts of '
          'the ad hoc target placed, identity V / I pass, the fallback noted, no parity report',
          rc == 0 and rec.get('status') == 'done' and argv.get('cell') == CUT_CELL and len(files) == 2
          and all('/ADHOC/' in f for f in files) and 'NO-REFERENCE' in str(meta.get('stamp_fallback'))
          and not meta.get('stamp_parity') and any('no current generation-6 reference' in str(n) for n in rec.get('notes', []))
          and {t['name']: t['passed'] for t in rec.get('tests', [])}.get('photometry_cutout_manifest.I1_identity_I'),
          (rc, rec.get('status'), str(rec.get('reason'))[:300], files, meta.get('stamp_fallback'), rec.get('notes'), txt[-600:]))
    rc, txt, rec, argv, files, root = run('night', night=[CUT_CELL])
    meta = rec.get('meta') or {}
    check('stamp: generation 6 refused I by the night rule: V cut and placed, I not, one parity report (V), the refusal noted',
          rc == 0 and rec.get('status') == 'done' and [os.path.basename(f)[-6:] for f in files] == ['V.fits']
          and len(meta.get('stamp_parity') or []) == 1 and ' V: ' in meta['stamp_parity'][0]
          and (meta.get('engine_outcome') or {}).get('I') == 'None'
          and any('night rule' in str(n) for n in rec.get('notes', [])),
          (rc, rec.get('status'), str(rec.get('reason'))[:300], files, meta.get('stamp_parity'), meta.get('engine_outcome'),
           rec.get('notes'), txt[-600:]))


def test_in_place_whole_cells():
    """Fix verification N1 (2026-11-03): an --in-place snapshot regeneration re-measures what it places in the same run, and
    the chained measure rewrites a cell's served stage 1 only as a whole (its full-band manifest) - so --in-place regenerates
    WHOLE cells. The verifier's reproduction (inplace_band_subset_vrP.py: one band of a cell whose served stage 1 holds the
    full-band manifest; the cutouts were placed, then the measure refused SM-SUBSET) and every other way to a band subset or to
    a cell the measure does not select are refused BEFORE anything is placed; a whole cell is cut, placed and re-measured into
    the served stage 1 in one run (the REAL snapshot_forced_phot.py). Served roots patched to scratch; the FAKE regeneration
    engine with the REAL writer on the synthetic cube."""
    setup_fake_regen()
    base = os.path.join(TMP, 'n1')
    served_cut, served_out, fleet = (os.path.join(base, x) for x in ('photometry_genS', 'served_out', 'fleet_out'))
    s1 = os.path.join(served_out, S1, CUT_CELL)
    os.makedirs(s1)
    man = os.path.join(s1, CFG.photometry_measure.MANIFEST_NAME)
    with open(man, 'w') as f:                       # the cell's served full-band manifest, as in the reproduction
        f.write(CFG.photometry_measure.MANIFEST_HEADER + '\n')
    s1_before = {f: TC.sha256_file(os.path.join(s1, f)) for f in os.listdir(s1)}
    os.makedirs(os.path.join(fleet, '18h_2025-04-14'))      # the measure's universe (search outputs) for the pattern case
    index = os.path.join(base, 'index.txt')
    open(index, 'w').close()
    argv = ['photometry', '--tier', 'snapshot', '--stages', 'cutouts,measure', '--in-place', '--out', served_out, '--work',
            WORK, '--cores', 'none', '--set', 'paths.SNAPSHOT_CUBES_ROOT=%s' % CUBES, '--set', 'paths.OPS_ROOT=%s' % CUT_OPS]

    def placed():
        return sorted(glob.glob(os.path.join(served_cut, '*', '*', '*', '*.fits')))

    def s1_now():
        return {f: TC.sha256_file(os.path.join(s1, f)) for f in os.listdir(s1)}
    with patched(CFG.photometry, CUTOUT_ROOTS=dict(CFG.photometry.CUTOUT_ROOTS, snapshot=served_cut),
                 OUT_ROOT=dict(CFG.photometry.OUT_ROOT, snapshot=served_out)):
        rc, txt = step(argv + ['--cells', '%s_%s' % (CUT_CELL, CUT_SB), '--dry-run'])
        check('N1 dry run of the verifier\'s reproduction (--in-place, one band of the cell): the cutouts stage would refuse '
              'C-INPLACE (whole cells), exit 2', rc == 2 and 'WOULD REFUSE C-INPLACE' in txt and 'whole cells' in txt,
              txt[-800:])
        with patched(CFG.paths, SNAPSHOT_FLEET_OUT=fleet):
            for sel, what, why in ((['--cells', '%s_%s' % (CUT_CELL, CUT_SB)], 'one band of the cell (the verifier\'s '
                                    'reproduction)', 'whole cells'),
                                   (['--cells', CUT_CELL, '--scopes', CUT_SB], 'a whole cell narrowed by --scopes',
                                    'whole cells'),
                                   (['--cells', CUT_CELL, '--manifest-name', 'forced_manifest_64.csv'],
                                    'another --manifest-name', '--manifest-name'),
                                   (['--cells', CUT_CELL, '--index', index], 'an --index listing', '--index'),
                                   (['--cells', '18h_2025-04-1[34]'], 'a --cells pattern whose cell %s the measure does not '
                                    'select (it expands patterns over the search outputs)' % CUT_CELL, 'does not select')):
                rc, txt = step(argv + sel)
                check('C-INPLACE (verification N1): --in-place with %s refuses before anything is placed (exit 2) - no cutout '
                      'in the served cutout root, the served stage 1 unchanged' % what, rc == 2 and 'C-INPLACE' in txt
                      and why in txt and not placed() and s1_now() == s1_before, (rc, txt[-700:], placed()[:3]))
        # a whole cell; its widebands left to the cutouts stage by a band-level --exclude-cells (the synthetic store holds no
        # group-search fake), which the measure does not narrow: it still re-measures every band of the cell
        wbs = ('Red', 'Green', 'Blue')
        rc, txt = step(argv + ['--cells', CUT_CELL, '--exclude-cells', ','.join('%s_%s' % (CUT_CELL, b) for b in wbs)])
    recs = records(served_out)
    cu = {n: r.get('status') for n, r in recs.items() if n.startswith('cutouts.%s.' % CUT_CELL)}
    me = recs.get('measure.%s' % CUT_CELL, {})
    rows = T.read_csv(man)[1] if os.path.exists(man) else []
    npz = sorted(f for f in os.listdir(s1) if f.endswith('.npz'))
    check('--in-place of a WHOLE cell: its cutouts placed in the served cutout root (%s done; %d other subbands without a cube '
          'no input) and its served stage 1 re-measured over every band in the same run - the full-band manifest rewritten, '
          'its rows naming the placed cutouts, %d npz (exit 0)' % (CUT_SB, sum(v == 'no-input' for v in cu.values()), len(npz)),
          rc == 0 and cu.get('cutouts.%s.%s' % (CUT_CELL, CUT_SB)) == 'done'
          and len(cu) == len(CFG.photometry.SNAPSHOT_BANDS) - len(wbs) and me.get('status') == 'done'
          and list(me.get('meta', {}).get('bands') or []) == list(CFG.photometry.SNAPSHOT_BANDS) and placed()
          and s1_now().get(os.path.basename(man)) != s1_before[os.path.basename(man)]
          and rows and all(r['file'].startswith(served_cut + '/') for r in rows) and npz
          and all('_%s_' % CUT_SB in f for f in npz), (rc, cu, me.get('status'), me.get('reason'), len(rows), npz, txt[-900:]))


FAKE_TIER = r'''#!/usr/bin/env python3
"""FAKE photometry_tier_cutouts_20261025.py for tests/test_photometry.py: the REAL tool's code (imported from its file) with its
input roots DEEP / TROOT / SB pointed at the test's synthetic tree and p3s2_frames.master_path at the synthetic master
(fake_params.json), then the tool's own __main__ logic (--root --tier --cells --workers) - its cell_job unchanged. It has
the real tool's one line assigning DEEP a literal, which wraps/tier_cutouts_run.py replaces."""
import argparse, importlib.util, json, os, sys
sys.path.insert(0, '/lustre/gh/main/clv15'); sys.path.insert(0, '/lustre/gh/main/exopipe_ops')
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fake_params.json')))
if P.get('tier_samples'):       # tier_cut_samples: the writer's lists narrowed in this process only (the tool's own switch)
    os.environ['P3_SNAP_CUTOUT_SAMPLES'] = P['tier_samples']
spec = importlib.util.spec_from_file_location('ptc', P['tier_tool'])
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
DEEP = ''
M.DEEP, M.TROOT, M.SB = DEEP or P['deep_run'], P['tenmin_root'], P['tenmin_search']
import p3s2_frames
p3s2_frames.master_path = lambda lst, band, S: P['master'] if S == 'I' else None
ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True); ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--tier', default='both'); ap.add_argument('--cells', nargs='*')
a = ap.parse_args()
tot = 0
for t in (('deep', '10min') if a.tier == 'both' else (a.tier,)):
    for c in a.cells:
        for S in ('I', 'V'):
            (_, lst, band, _, _), nw, msg = M.cell_job((t, c.split('_', 1)[0], c.split('_', 1)[1], S, a.root))
            tot += nw
            print('%s %s_%s %s: %d cutouts (%s)' % (t, lst, band, S, nw, msg), flush=True)
print('PHOTOMETRY-TIER-DONE %d cutouts written under %s' % (tot, a.root))
'''

TIER = os.path.join(TMP, 'tier')
TIER_CELL = '18h_64MHz'
TIER_DATES = ('2025-04-11', '2025-04-12', '2025-04-13')


def make_tier_inputs():
    """Synthetic tier residuals of 18h_64MHz around (275, 60): deep = 3 nights (I, V) in <TIER>/Run_FAKE/{iresid,vresid}/;
    10-minute = 2 windows per night (frames.csv sub_path), the first searched (v_deep_images.csv); a Stokes I master."""
    from astropy.io import fits
    rng = np.random.default_rng(31)
    deep, troot, sbr = os.path.join(TIER, 'Run_FAKE'), os.path.join(TIER, 'tenmin'), os.path.join(TIER, 'search_B')
    rows = []
    for k, date in enumerate(TIER_DATES):
        for S, sub in (('I', 'iresid'), ('V', 'vresid')):
            h = cube_header(k, '%s_123000' % date.replace('-', ''))
            h['MJD-MID'] = 60776.52 + k
            d = os.path.join(deep, sub, TIER_CELL)
            os.makedirs(d, exist_ok=True)
            fits.writeto(os.path.join(d, '%s_%s_redo_resid_64MHz.fits' % (date, S)),
                         rng.normal(0, 0.1, (NPX_C, NPX_C)).astype(np.float32), h, overwrite=True)
            for w_ in range(2):
                key = '%s_%d' % (date.replace('-', ''), w_)
                p = os.path.join(troot, TIER_CELL, 'win', '%s_%s.fits' % (key, S))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                h['MJD-MID'] = 60776.52 + k + w_ * 0.007
                fits.writeto(p, rng.normal(0, 0.2, (NPX_C, NPX_C)).astype(np.float32), h, overwrite=True)
                rows.append(dict(key=key, date=date, stokes=S, sub_path=p))
    os.makedirs(os.path.join(deep, 'refusals'), exist_ok=True)
    with open(os.path.join(troot, TIER_CELL, 'frames.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['key', 'date', 'stokes', 'sub_path'])
        w.writeheader()
        w.writerows(rows)
    for S in 'IV':
        d = os.path.join(sbr, '%s_%s' % (TIER_CELL, S), 'transients', 'Run_SLST18B')
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'v_deep_images.csv'), 'w') as f:
            f.write('date\n' + ''.join('%s_0\n' % d_.replace('-', '') for d_ in TIER_DATES))
    master = os.path.join(TIER, 'I_deep_Taper_R075_64MHz.fits')
    fits.writeto(master, rng.normal(0, 1, (NPX_C, NPX_C)).astype(np.float32), cube_header(0, '20250413_123000'), overwrite=True)
    p = os.path.join(FAKE_DIR, 'fake_params.json')
    prm = json.load(open(p)) if os.path.exists(p) else {}
    prm.update(tier_tool=TIER_TOOL, deep_run=deep, tenmin_root=troot, tenmin_search=sbr, master=master)
    json.dump(prm, open(p, 'w'))
    fp = os.path.join(FAKE_DIR, CFG.photometry.ENGINE['cutouts_tier'])
    open(fp, 'w').write(FAKE_TIER)
    FAKES['cutouts_tier'] = fp
    return deep, troot, sbr


def tier_hwj_list():
    """An ad-hoc HWJ list of the two targets in the synthetic tier image (HD 163607, HIP 91258: the pinned list's rows)."""
    adhoc = os.path.join(TMP, 'tier_hwj.csv')
    src = [r for r in csv.DictReader(open(os.path.join(CFG.paths.CLV15_ROOT, CFG.photometry.SAMPLE_FILES['HWJ']),
                                          encoding='utf-8-sig')) if r['common_name'] in ('HD 163607', 'HIP 91258')]
    with open(adhoc, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(src[0]))
        w.writeheader()
        w.writerows(src)
    return adhoc


def same_planes(p, q):
    """Two tier cutout files with the same pixels in every HDU (NaN equal to NaN) and the same tables, but for the column that
    names each plane's source file."""
    from astropy.io import fits

    def content(h):
        names = getattr(getattr(h.data, 'dtype', None), 'names', None)
        return ({n: np.asarray(h.data[n]).tobytes() for n in names if n != 'source'} if names
                else None if h.data is None else (h.data.shape, h.data.tobytes()))
    with fits.open(p, memmap=False) as a, fits.open(q, memmap=False) as b:
        return len(a) == len(b) and all(content(x) == content(y) for x, y in zip(a, b))


def test_tier_cutouts_run_patch():
    """wraps/tier_cutouts_run.py: the tool's literal line replaced, once; anything else refuses."""
    from exopipe.phase3.lib.photometry.wraps import tier_cutouts_run as TW
    src = "import os\nDEEP = '/a/b'         # links here\nd = '%s/x' % DEEP\n"
    ns = {}
    exec(TW.patch(src, "/w/it's"), ns)
    bad = []
    for s_ in (src.replace('DEEP =', 'DEPP ='), src + "DEEP = '/c'\n", src + "if d:\n    DEEP = 1\n", src.replace("'/a/b'", 'X')):
        try:
            TW.patch(s_, '/w')
            bad.append(s_)
        except TW.Refused:
            pass
    check('tier_cutouts_run: DEEP is the directory given; no literal line, two, or another assignment refuse',
          ns['DEEP'] == "/w/it's" and ns['d'] == "/w/it's/x" and not bad, (ns.get('DEEP'), bad))
    n = len(TW.LINE.findall(open(TIER_TOOL).read()))
    check('... the present production tool has the line once', n == 1 and TW.patch(open(TIER_TOOL).read(), '/w'), n)


def test_cutouts_tiers():
    """The deep and 10-minute tier cutouts through the step (the REAL tool's cell_job on synthetic residuals) and the REAL
    tier forced tool on them (cutmeasure, in place): an ad-hoc HWJ subset, never into the served roots."""
    deep, troot, sbr = make_tier_inputs()
    adhoc = tier_hwj_list()
    out, root, tout = os.path.join(TMP, 'tier_out'), os.path.join(TMP, 'tier_out', 'photometry_genT'), \
        os.path.join(TMP, 'tier_out', 'forced_tiers_genT')
    cc = CFG.photometry_cutouts
    with patched(cc, TIER_DEEP_RUN=deep, TIER_TENMIN_ROOT=troot, TIER_TENMIN_SEARCH=sbr):
        rcs, recs = {}, {}
        for tier, token in (('deep', 'deep'), ('sublst', '10min')):
            argv = ['photometry', '--tier', tier, '--stages', 'cutouts,cutmeasure', '--cells', TIER_CELL, '--targets',
                    'HWJ=%s' % adhoc, '--cutout-root', root, '--tier-out', tout, '--out', out, '--cores', 'none']
            rcs[tier], txt = step(argv)
            recs[tier] = records(out)
            u = recs[tier].get('cutouts.%s.%s.HWJ' % (token, TIER_CELL), {})
            m = recs[tier].get('cutmeasure.%s.18h.HWJ' % token, {})
            files = sorted(glob.glob(os.path.join(root, 'HWJ', '64MHz', '*', '*_18h_%s_[IV].fits' % token)))
            npz = sorted(glob.glob(os.path.join(tout, token, '18h', 'forced_HWJ_64MHz_[IV].npz')))
            ut = {t['name'].split('.', 1)[1]: t['passed'] for t in u.get('tests', [])}
            mt = {t['name'].split('.', 1)[1]: t['passed'] for t in m.get('tests', [])}
            check('tier %s (%s): cutouts (the REAL tool\'s cell_job on synthetic residuals) and cutmeasure (the REAL '
                  'photometry_tier_forced_20261026.py) done; %d cutouts of the 2 HWJ targets, one plane each re-cut from its '
                  'source, CM1 / CM2; npz I and V pass TN1 / TN2, the manifest TM1 / TM2' % (tier, token, len(files)),
                  rcs[tier] == 0 and u.get('status') == 'done' and m.get('status') == 'done' and len(files) == 4
                  and len(npz) == 2 and all(ut.values()) and {'I1_recut_I', 'I1_recut_V', 'CM1_files', 'CM2_one_per_key'} <= set(ut)
                  and all(mt.values()) and {'TN1_shapes', 'TN2_target_remeasure', 'TM1_statuses', 'TM2_coverage'} <= set(mt),
                  (rcs[tier], u.get('reason'), m.get('reason'), ut, mt, files, txt[-1500:]))
        from astropy.io import fits
        f0 = sorted(glob.glob(os.path.join(root, 'HWJ', '64MHz', '*', '*_18h_10min_I.fits')))
        T10 = fits.getdata(f0[0], 'TIMES') if f0 else None
        check('10-minute tier file: one plane per window, the searched flag from v_deep_images.csv (TIMES searched)',
              T10 is not None and len(T10) == 6 and [str(x).strip() for x in T10['searched']] == ['1', '0'] * 3,
              None if T10 is None else list(T10['searched']))
        served_t = dict(CFG.photometry.TIER_FORCED_ROOTS, HWJ=os.path.join(TMP, 'served_tier_tmp'))
        with patched(CFG.photometry, TIER_FORCED_ROOTS=served_t):
            rc, txt = step(['photometry', '--tier', 'deep', '--stages', 'cutmeasure', '--cells', TIER_CELL, '--targets',
                            'HWJ=%s' % adhoc, '--cutout-root', root, '--out', out, '--cores', 'none', '--dry-run'])
        check('PHOT-ADHOC: cutmeasure of an ad-hoc set into the served tier forced root (no --tier-out) refuses (dry run, '
              'exit 2)', rc == 2 and 'PHOT-ADHOC' in txt and 'served generation' in txt, txt[-600:])
        rc, txt = step(['photometry', '--tier', 'deep', '--stages', 'cutmeasure', '--cells', TIER_CELL, '--cutout-root', root,
                        '--out', out, '--cores', 'none', '--dry-run'])
        check('C-ROOT: cutmeasure into the production tier forced roots refuses in the refactor window (dry run, exit 2)',
              rc == 2 and 'C-ROOT' in txt, txt[-600:])
        rc, txt = step(['photometry', '--tier', 'deep', '--stages', 'cutouts', '--cells', TIER_CELL, '--src-run',
                        os.path.join(TMP, 'deep', 'transients', 'Run_T'), '--cutout-root', root, '--out', out, '--cores', 'none',
                        '--dry-run'])
        check('C-RUN: --src-run naming another run than the tier tool reads refuses', rc == 2 and 'C-RUN' in txt, txt[-600:])
        tier_review_fixes(adhoc, root, tout, out)
        tier_cut_samples(adhoc)
        root_ad = os.path.join(TMP, 'tier_out', 'photometry_genT_adhoc')
        # an ad-hoc tag that is no named sample (ADHOC) is cut AND measured by the real tier tools, into its own cutout root
        # (the checks above count the files of `root`) and the shared tier forced root (port queue of
        # FINDING-20261119-ADHOC-FORCED-MEASURE-SNAPSHOT-ONLY-PORT-QUEUE): the step passes the tags in photometry.ADHOC_ENV
        man = os.path.join(tout, 'deep', '18h', 'forced_manifest.csv')
        hwj_rows = [r for r in csv.DictReader(open(man)) if '/HWJ/' in r['file']] if os.path.exists(man) else []
        rc, txt = step(['photometry', '--tier', 'deep', '--stages', 'cutouts,cutmeasure', '--cells', TIER_CELL, '--targets',
                        'ADHOC=%s' % adhoc, '--cutout-root', root_ad, '--tier-out', tout, '--out', out, '--cores', 'none'])
        m = records(out).get('cutmeasure.deep.18h.ADHOC', {})
        mt = {t['name'].split('.', 1)[1]: t['passed'] for t in m.get('tests', [])}
        npz = sorted(glob.glob(os.path.join(tout, 'deep', '18h', 'forced_ADHOC_64MHz_[IV].npz')))
        rows = list(csv.DictReader(open(man))) if os.path.exists(man) else []
        names = set()
        for p in npz:
            with np.load(p, allow_pickle=False) as z:
                names |= {str(n) for n in z['names']}
        check('PHOT-ADHOC lifted for cutmeasure: an ad-hoc tag (ADHOC) is cut and measured by the REAL tier tool; npz I and V '
              'of both targets pass TN1 / TN2, the manifest TM1 / TM2, and the merged manifest keeps the HWJ rows',
              rc == 0 and m.get('status') == 'done' and len(npz) == 2 and all(mt.values())
              and {'TN1_shapes', 'TN2_target_remeasure', 'TM1_statuses', 'TM2_coverage'} <= set(mt) and len(names) == 2
              and len(hwj_rows) > 0 and [r for r in rows if '/HWJ/' in r['file']] == hwj_rows
              and sum('/ADHOC/' in r['file'] and r['status'] == 'ok' for r in rows) == 4,
              (rc, m.get('reason'), mt, npz, names, len(hwj_rows), len(rows), txt[-1500:]))
        # falsifier: without the variable the tool refuses the tag, so the measurement above depended on the step passing it
        ph = CFG.photometry
        pr = subprocess.run([CFG.site.PYTHON[ph.ENGINE_PYTHON_BY_KEY['cutmeasure_tier']], K.engine('cutmeasure_tier'), '--root',
                             root_ad, '--out', os.path.join(TMP, 'adhoc_noenv'), '--tier', 'deep', '--lsts', '18h', '--samples',
                             'ADHOC'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                            env={k: v for k, v in os.environ.items() if k != ph.ADHOC_ENV}, cwd=OPS)
        check('the tier tool without photometry.ADHOC_ENV refuses the ad-hoc tag (REFUSING: --samples ADHOC)',
              pr.returncode != 0 and 'REFUSING: --samples ADHOC' in pr.stdout, pr.stdout[-400:])
        # PR 142 review: (F1) an ad-hoc tag without --tier-out has no served tier forced root - PHOT-ADHOC refuses it, never a
        # crash; (F2) a second ad-hoc tag into the same tier forced root passes TM2 with the first tag's rows kept (their npz read
        # where they are served, not in the staging)
        rc, txt = step(['photometry', '--tier', 'deep', '--stages', 'cutmeasure', '--cells', TIER_CELL, '--targets',
                        'ADHOC=%s' % adhoc, '--cutout-root', root_ad, '--out', out, '--cores', 'none', '--dry-run'])
        check('PHOT-ADHOC: cutmeasure of an ad-hoc tag without --tier-out refuses (dry run, exit 2; no served root, no crash)',
              rc == 2 and 'PHOT-ADHOC' in txt and 'give --tier-out' in txt and 'Traceback' not in txt, (rc, txt[-800:]))
        ad_rows = [r for r in rows if '/ADHOC/' in r['file']]
        rc, txt = step(['photometry', '--tier', 'deep', '--stages', 'cutouts,cutmeasure', '--cells', TIER_CELL, '--targets',
                        'ADHOC2=%s' % adhoc, '--cutout-root', os.path.join(TMP, 'tier_out', 'photometry_genT_adhoc2'),
                        '--tier-out', tout, '--out', out, '--cores', 'none'])
        m2 = records(out).get('cutmeasure.deep.18h.ADHOC2', {})
        mt2 = {t['name'].split('.', 1)[1]: t['passed'] for t in m2.get('tests', [])}
        rows2 = list(csv.DictReader(open(man))) if os.path.exists(man) else []
        check('a second ad-hoc tag (ADHOC2) into the same tier forced root: done, TM2 passes with the first tag\'s rows kept, the '
              'HWJ and ADHOC rows unchanged, 4 ok ADHOC2 rows',
              rc == 0 and m2.get('status') == 'done' and all(mt2.values()) and 'TM2_coverage' in mt2 and len(ad_rows) == 4
              and [r for r in rows2 if '/HWJ/' in r['file']] == hwj_rows and [r for r in rows2 if '/ADHOC/' in r['file']] == ad_rows
              and sum('/ADHOC2/' in r['file'] and r['status'] == 'ok' for r in rows2) == 4,
              (rc, m2.get('reason'), mt2, len(ad_rows), len(rows2), txt[-1500:]))


def tier_cut_samples(adhoc):
    """The samples a tier's cutouts hold (photometry.SAMPLES_CUT: LPT in every tier since 2026-11-18). The tier tool cuts the
    writer's lists (CUT._targets(), photometry_tier_cutouts_20261025.py:123), so a deep / 10-minute cutouts run without
    --targets places LPT files (no C-NAMES), while a sample directory outside the list still refuses. The REAL tool's cell_job
    on the synthetic residuals, the writer's lists narrowed in the tool's process (fake_params.json tier_samples ->
    P3_SNAP_CUTOUT_SAMPLES) to the two HWJ rows of the ad-hoc list and one synthetic LPT entry inside the image; the caller
    patches the tier input roots."""
    lpt = os.path.join(TMP, 'tier_lpt.csv')
    with open(lpt, 'w') as f:
        f.write('common_name,ra_current,dec_current\nTest LPT J1816+59,274.0,59.0\n')
    pj = os.path.join(FAKE_DIR, 'fake_params.json')

    def narrow(v):
        prm = json.load(open(pj))
        prm['tier_samples'] = v
        json.dump(prm, open(pj, 'w'))

    def run(tier, token, label):
        root, o = os.path.join(TMP, 'tier_out', 'photometry_cut_%s' % label), os.path.join(TMP, 'tier_out', 'cut_%s' % label)
        rc, txt = step(['photometry', '--tier', tier, '--stages', 'cutouts', '--cells', TIER_CELL, '--cutout-root', root,
                        '--out', o, '--cores', 'none'])
        u = records(o).get('cutouts.%s.%s' % (token, TIER_CELL), {})
        files = {s: sorted(glob.glob(os.path.join(root, s, '64MHz', '*', '*_18h_%s_[IV].fits' % token)))
                 for s in ('HWJ', 'LPT', 'XYZ')}
        return rc, txt, u, files
    try:
        narrow('HWJ=%s,LPT=%s' % (adhoc, lpt))
        for tier, token in (('deep', 'deep'), ('sublst', '10min')):
            rc, txt, u, files = run(tier, token, token)
            check('tier %s (%s) cutouts without --targets, the tool cutting an LPT target besides HWJ: done, the LPT file '
                  'passes the name check (samples %s = photometry.SAMPLES_CUT + the planets; no C-NAMES) and is placed with '
                  'the HWJ files (I and V: 2 LPT, 4 HWJ)' % (tier, token, ','.join(u.get('meta', {}).get('samples') or [])),
                  rc == 0 and u.get('status') == 'done' and 'C-NAMES' not in txt and len(files['LPT']) == 2
                  and len(files['HWJ']) == 4 and 'LPT' in (u.get('meta', {}).get('samples') or []),
                  (rc, u.get('status'), u.get('reason'), files, txt[-1200:]))
        narrow('HWJ=%s,XYZ=%s' % (adhoc, lpt))
        rc, txt, u, files = run('deep', 'deep', 'xyz')
        check('tier deep cutouts whose tool writes a sample directory outside photometry.SAMPLES_CUT (XYZ) refuse C-NAMES; '
              'nothing placed', rc != 0 and u.get('status') == 'refused' and 'C-NAMES' in str(u.get('reason'))
              and 'XYZ/' in str(u.get('reason')) and not any(files.values()),
              (rc, u.get('status'), u.get('reason'), files, txt[-800:]))
    finally:
        prm = json.load(open(pj))
        prm.pop('tier_samples', None)
        json.dump(prm, open(pj, 'w'))


def tier_review_fixes(adhoc, root, tout, out):
    """The review's findings on the tier stages (2026-11-03), on the synthetic tier inputs (the caller patches
    photometry_cutouts.TIER_DEEP_RUN / TIER_TENMIN_ROOT / TIER_TENMIN_SEARCH): F2 the content tests on the STAGED products and
    the placement transaction, F4 the served roots only --in-place with the measurement chained, F5 the tool's inputs not
    readable here / a cell it does not know, F9 one entry per tier forced root in the ad-hoc gate."""
    cc = CFG.photometry_cutouts
    common = ['--tier', 'deep', '--cells', TIER_CELL, '--targets', 'HWJ=%s' % adhoc, '--cutout-root', root, '--out', out,
              '--cores', 'none']
    # ---- F2, cutouts: a re-run quarantines the files it replaces; CM1 failing on the staged files refuses before placement
    s0 = root_state(root)
    q0 = quarantine_rows(root)
    rc, txt = step(['photometry', '--stages', 'cutouts'] + common)
    qr = new_rows(q0, quarantine_rows(root))
    deep0 = {k: v for k, v in s0.items() if '_deep_' in k or k.startswith(os.path.join(cc.MANIFEST_SUBDIR, 'deep'))}
    check('tier cutouts re-run (deep): done, every file it replaces (the 4 cutouts and the unit manifest) moved to the quarantine '
          'first with its sha256 (review F2)', rc == 0 and len(qr) == len(deep0) == 5
          and sorted(r['sha256'] for r in qr) == sorted(deep0.values()), (rc, len(qr), sorted(deep0), txt[-600:]))
    s1 = root_state(root)
    real_structure = TC.structure
    TC.structure = lambda p: (False, None, 'test: forced structure failure')
    try:
        rc, txt = step(['photometry', '--stages', 'cutouts'] + common)
    finally:
        TC.structure = real_structure
    rec = records(out).get('cutouts.deep.%s.HWJ' % TIER_CELL, {})
    check('C-CONTENT, tier cutouts (the review\'s reproduction place_before_test.py, CM1 made to fail): refused before placement '
          '(exit 2), the root byte-identical, the staging kept', rc == 2 and 'C-CONTENT' in rec.get('reason', '')
          and root_state(root) == s1 and os.path.isdir(rec.get('meta', {}).get('staging') or '/nonexistent'),
          (rec.get('reason'), txt[-600:]))
    # ---- F2, cutmeasure: TN1 failing on the staged npz refuses before placement; a failure after placement is undone; a clean
    #      re-run quarantines the npz and manifest it replaces
    mc = ['photometry', '--stages', 'cutmeasure'] + common + ['--tier-out', tout]
    f0 = root_state(tout)
    f0d = {k: v for k, v in f0.items() if k.startswith('deep' + os.sep)}     # the deep 18h npz and manifest this unit replaces
    keys0 = TC.TIER_NPZ_KEYS
    TC.TIER_NPZ_KEYS = keys0 + ('test_missing_key',)
    try:
        rc, txt = step(mc)
    finally:
        TC.TIER_NPZ_KEYS = keys0
    rec = records(out).get('cutmeasure.deep.18h.HWJ', {})
    check('CM-CONTENT, cutmeasure (the review\'s reproduction, TN1 made to fail): refused before placement (exit 2) - the tier '
          'forced root byte-identical (npz and forced_manifest.csv), nothing quarantined, the staging kept', rc == 2
          and 'CM-CONTENT' in rec.get('reason', '') and root_state(tout) == f0 and f0
          and not quarantine_rows(tout, cc.FORCED_QUARANTINE_PREFIX)
          and os.path.isdir(rec.get('meta', {}).get('staging') or '/nonexistent'), (rec.get('reason'), sorted(f0), txt[-600:]))
    reg = validate.tests_for('photometry_tier_manifest')
    orig = list(reg)
    tm1 = dict(orig)['TM1_statuses']

    def tm1_fails_placed(path, **ctx):
        if '/%s/' % cc.STAGING_SUBDIR in path:
            return tm1(path, **ctx)
        return False, None, 'test: forced failure on the placed manifest'
    reg[:] = [(n, tm1_fails_placed if n == 'TM1_statuses' else f) for n, f in orig]
    try:
        rc, txt = step(mc)
    finally:
        reg[:] = orig
    rec = records(out).get('cutmeasure.deep.18h.HWJ', {})
    qr = new_rows({}, quarantine_rows(tout, cc.FORCED_QUARANTINE_PREFIX))
    check('C-PLACE, cutmeasure: a content test failing on the PLACED manifest undoes the placement (exit 2) - the replaced npz '
          'and manifest back in place (byte-identical), each move and its restore in the quarantine manifest', rc == 2
          and 'C-PLACE' in rec.get('reason', '') and root_state(tout) == f0 and len(f0d) == 3
          and sum(r['reason'].startswith('replaced by') for r in qr) == sum(r['reason'].startswith('restored:') for r in qr)
          == len(f0d), (rec.get('reason'), len(qr), sorted(f0d), txt[-600:]))
    q0 = quarantine_rows(tout, cc.FORCED_QUARANTINE_PREFIX)
    rc, txt = step(mc)
    rec = records(out).get('cutmeasure.deep.18h.HWJ', {})
    qr = new_rows(q0, quarantine_rows(tout, cc.FORCED_QUARANTINE_PREFIX))
    tests = {t['name'].split('.', 1)[1] for t in rec.get('tests', []) if t['passed']}
    check('cutmeasure re-run: done; TN1 / TN2 / TM1 / TM2 passed on the staged files and again once placed; the npz and '
          'manifest it replaced are in <root>/quarantine_superseded_tier_forced_<run id>/ with their sha256 (review F2)',
          rc == 0 and rec.get('status') == 'done' and {'TN1_shapes_staged', 'TN2_target_remeasure_staged', 'TM1_statuses_staged',
                                                         'TM2_coverage_staged', 'TN1_shapes', 'TM2_coverage'} <= tests
          and sorted(r['sha256'] for r in qr) == sorted(f0d.values()), (rc, rec.get('reason'), sorted(tests), len(qr)))
    # ---- F4: the served roots only with --in-place, the measurement chained (served roots patched to scratch here)
    sc, sf, sp = (os.path.join(TMP, 'served_tier', x) for x in ('photometry_genS', 'forced_tiers_genS', 'planets_genS'))
    base = ['photometry', '--tier', 'deep', '--cells', TIER_CELL, '--out', out, '--cores', 'none']
    with patched(CFG.photometry, CUTOUT_ROOTS=dict(CFG.photometry.CUTOUT_ROOTS, deep=sc, sublst=sc),
                 TIER_FORCED_ROOTS={'HWJ': sf, '10pc': sf, 'LPT': sf, 'SolarSystem': sp}):
        for extra, what in ((['--stages', 'cutouts'], 'tier cutouts into the served cutout root without --in-place'),
                            (['--stages', 'cutmeasure'], 'cutmeasure into the served tier forced roots without --in-place'),
                            (['--stages', 'cutouts', '--in-place'], '--in-place tier cutouts without cutmeasure chained'),
                            (['--stages', 'cutouts,cutmeasure', '--in-place', '--tier-out', tout],
                             '--in-place with --tier-out (not the served roots)'),
                            (['--stages', 'cutmeasure', '--in-place', '--cutout-root', root],
                             '--in-place cutmeasure of another generation\'s cutouts'),
                            (['--stages', 'cutouts', '--cutout-root', os.path.join(sc, 'sub')],
                             'a cutout root inside the served one'),
                            (['--stages', 'cutouts,cutmeasure', '--in-place', '--cutout-root', root, '--tier-out', tout],
                             '--in-place with no served root to write'),
                            (['--stages', 'frames', '--in-place', '--src-run', SRC, '--parent-dir', PARENTS],
                             '--in-place without a cutouts / cutmeasure stage')):
            rc, txt = step(base + extra + ['--dry-run'])
            check('C-INPLACE (review F4): %s refuses (dry run, exit 2)' % what, rc == 2 and 'C-INPLACE' in txt, txt[-700:])
        # PR 195 review item 10: the tier stage resolves its cutout root inside its gates - a tier with no served root
        # (C-TIER-ROOT) is a refusal the dry run plans (exit 2), never an exception before the plan
        with patched(CFG.photometry, CUTOUT_ROOTS={k: v for k, v in CFG.photometry.CUTOUT_ROOTS.items() if k != 'deep'}):
            rc, txt = step(base + ['--stages', 'cutouts', '--dry-run'])
        check('tier cutouts --dry-run with no served cutout root for deep: WOULD REFUSE C-TIER-ROOT planned, exit 2, no '
              'traceback', rc == 2 and 'WOULD REFUSE C-TIER-ROOT' in txt and 'Traceback' not in txt, (rc, txt[-600:]))
        rc, txt = step(base + ['--stages', 'cutouts,cutmeasure', '--in-place', '--dry-run'])
        check('C-INPLACE: --in-place --stages cutouts,cutmeasure (into the served roots, cutmeasure chained) is planned (dry run, '
              'exit 0)', rc == 0 and 'WOULD REFUSE' not in txt and '[cutmeasure]' in txt, txt[-700:])
        lpt_env = '%s=LPT=%s' % (CFG.photometry.ADHOC_ENV, os.path.join(CFG.paths.CLV15_ROOT, CFG.photometry.SAMPLE_FILES['LPT']))
        check('cutmeasure measures LPT (photometry.TIER_FORCED_SAMPLES; the tool does not name it): its unit holds LPT with '
              'HWJ / 10 pc, the tool given LPT as an ad-hoc tag (%s)' % lpt_env,
              'cutmeasure.deep.18h.HWJ+10pc+LPT' in txt and ('ad hoc: %s' % lpt_env) in txt, txt[-700:])
        from exopipe.phase3.lib.photometry import steps_cutouts as SC_
        um = {l_.split('[cutmeasure]   unit ', 1)[1].split()[0]: l_ for l_ in txt.splitlines() if '[cutmeasure]   unit ' in l_}
        check('... the ad-hoc environment is each unit\'s own (review F6): the LPT unit has it, a unit without LPT has none '
              '(units %s; a planets-only unit\'s environment %s)' % (sorted(um), SC_.tier_engine_env(['SolarSystem'])),
              any('LPT' in n_ and ('ad hoc: %s' % lpt_env) in l_ for n_, l_ in um.items())
              and all('ad hoc' not in l_ for n_, l_ in um.items() if 'LPT' not in n_)
              and SC_.tier_engine_env(['SolarSystem']) == {} and SC_.tier_engine_env(['HWJ', 'LPT']) == dict(
                  [lpt_env.split('=', 1)]), sorted(um.values()))
        rc, txt = step(base + ['--stages', 'cutouts,cutmeasure', '--in-place'])
        recs = records(out)
        cu = recs.get('cutouts.deep.%s' % TIER_CELL, {})
        cms = {n: r.get('status') for n, r in recs.items() if n.startswith('cutmeasure.deep.18h.') and n.count('.') == 3}
        check('--in-place regeneration of the (patched) served generation: the tier cutouts placed in the served cutout root and '
              'cutmeasure run in the same invocation into each sample\'s served tier forced root (exit 0)',
              rc == 0 and cu.get('status') == 'done' and glob.glob(os.path.join(sc, '*', '64MHz', '*', '*_18h_deep_[IV].fits'))
              and cms.get('cutmeasure.deep.18h.HWJ+10pc+LPT') == 'done'
              and glob.glob(os.path.join(sf, 'deep', '18h', 'forced_*.npz')),
              (rc, cu.get('status'), cu.get('reason'), cms, txt[-900:]))
        lc = sorted({os.path.basename(p_).rsplit('_', 3)[0]
                     for p_ in glob.glob(os.path.join(sc, 'LPT', '*', '*', '*_18h_deep_[IV].fits'))})
        ln = [p_ for p_ in glob.glob(os.path.join(sf, 'deep', '18h', 'forced_LPT_*.npz'))]
        names = sorted({str(x) for p_ in ln for x in np.load(p_, allow_pickle=False)['names']})
        argv = [c_.get('argv') or [] for c_ in ((recs.get('cutmeasure.deep.18h.HWJ+10pc+LPT') or {}).get('meta') or {}).get(
            'legacy_calls') or []]
        check('... the tool ran with --samples HWJ,10pc,LPT, and the LPT objects it measured into the served tier forced root '
              '(forced_LPT_<band>_<S>.npz) are those of the LPT cutouts (%d here: no LPT target is above the floor in the '
              'synthetic 18h cell; the real-data content test of 2026-11-24 measures 4 at 06h)' % len(lc),
              names == lc and argv and all(a_[a_.index('--samples') + 1] == 'HWJ,10pc,LPT' for a_ in argv if '--samples' in a_),
              (lc, names, len(ln), argv))
    # ---- F4 helper: in place, the measurement runs once any cutouts unit placed its files
    U = [type('U', (), {'status': s_}) for s_ in ('done', 'refused')]
    check('stop_after: a stage with a refused unit stops the later stages, except --in-place cutouts once a unit placed its '
          'files (their measurement must follow; a refused unit left its files as they were)',
          K.stop_after(A(), 'cutouts', U) and not K.stop_after(A(in_place=True), 'cutouts', U)
          and K.stop_after(A(in_place=True), 'cutouts', U[1:]) and K.stop_after(A(in_place=True), 'cutmeasure', U)
          and not K.stop_after(A(), 'cutouts', U[:1]))
    # ---- F5: the tier tool's inputs not readable on this host refuse (never 'no input'); a cell the tool does not know refuses
    with patched(cc, TIER_DEEP_RUN=os.path.join(TMP, 'no_such_deep_run')):
        rc, txt = step(['photometry', '--stages', 'cutouts'] + common)
        check('C-HOST (review F5): deep tier cutouts where the deep run is not readable refuse (exit 2, not the exit 3 of no '
              'input)', rc == 2 and 'C-HOST' in txt, txt[-600:])
        rc, txt = step(['photometry', '--stages', 'cutmeasure'] + common + ['--tier-out', tout, '--dry-run'])
        check('... cutmeasure reads only the cutout root: a NAMED cell is planned there (dry run, exit 0)', rc == 0
              and 'WOULD REFUSE' not in txt and 'cutmeasure.deep.18h.HWJ' in txt, txt[-600:])
        rc, txt = step(['photometry', '--stages', 'cutmeasure'] + [x if x != TIER_CELL else '18h_*' for x in common]
                       + ['--tier-out', tout, '--dry-run'])
        check('... a pattern over the tool\'s cells refuses there (C-HOST)', rc == 2 and 'C-HOST' in txt, txt[-600:])
    # ---- C-MOVED: the deep run's pointer (paths.TRANSIENTS_ROOT/<name>) read from another directory than the tool's
    # literal - serve --tier deep --stages convert moved the real directory into R/work/<name> (lib/serve/versions.py)
    T, name = os.path.join(TMP, 'cmoved', 'transients'), os.path.basename(cc.TIER_DEEP_RUN)
    R = os.path.join(TMP, 'cmoved', 'fast', name + CFG.serve.RUN_VERSIONS_SUFFIX)
    for d in (T, os.path.join(R, '20261217T000000Z', name), os.path.join(R, 'work', name)):
        os.makedirs(d, exist_ok=True)
    U, VER, WORK = os.path.join(T, name), os.path.join(R, '20261217T000000Z', name), os.path.join(R, 'work', name)

    def point(target):
        if os.path.lexists(U):
            os.unlink(U)
        os.symlink(target, U)
    with patched(CFG.paths, TRANSIENTS_ROOT=T):
        point(cc.TIER_DEEP_RUN)
        rc, txt = step(['photometry', '--stages', 'cutouts'] + common + ['--dry-run'])
        check('... the pointer a link to the tool\'s directory (the deep run before the conversion): planned '
              '(dry run, exit 0)', rc == 0 and 'C-MOVED' not in txt and 'WOULD REFUSE' not in txt
              and 'cutouts.deep.%s' % TIER_CELL in txt, txt[-600:])
        # after the conversion: the pointer names a version and the literal's directory is gone, as the convert leaves it
        deep, gone = cc.TIER_DEEP_RUN, os.path.join(TMP, 'cmoved', 'gone', name)
        point(VER)
        with patched(cc, TIER_DEEP_RUN=gone):
            check('the converted deep run: read from its work directory, and the tool given that directory',
                  SC.tier_deep_run() == WORK and SC.tier_input_roots('deep') == [WORK] and SC.tier_deep_moved(WORK) is None
                  and SC.tier_call(['--tier', 'deep'], WORK) == ('cutouts_tier_run', [K.engine('cutouts_tier'), WORK, '--tier', 'deep'])
                  and SC.tier_call(['--tier', '10min']) == ('cutouts_tier', ['--tier', '10min']),
                  (SC.tier_deep_run(), SC.tier_call(['--tier', 'deep'], WORK)))
            rc, txt = step(['photometry', '--stages', 'cutouts'] + common + ['--dry-run'])
            check('... its work directory without the cell: refused, naming that directory (dry run, exit 2)',
                  rc == 2 and 'C-CELLS' in txt and WORK in txt, txt[-600:])
            os.rename(WORK, WORK + '.empty')
            os.symlink(deep, WORK)                       # the synthetic residuals, where the convert moved them
            conv = os.path.join(TMP, 'cmoved', 'genT')
            rc, txt = step(['photometry', '--stages', 'cutouts'] + [x if x != root else conv for x in common] + ['--fresh'])
            made = sorted(glob.glob(os.path.join(conv, 'HWJ', '64MHz', '*', '*_18h_deep_[IV].fits')))
            rec = records(out).get('cutouts.deep.%s.HWJ' % TIER_CELL, {})
            same = [os.path.basename(p) for p in made if not same_planes(p, p.replace(conv, root))]
            check('... the tool\'s own cell_job through wraps/tier_cutouts_run.py on the work directory: done, the 4 cutouts '
                  '(2 targets, Stokes I and V) of the plain run, pixel for pixel (%d here)' % len(made),
                  rc == 0 and rec.get('status') == 'done' and len(made) == 4 and not same, (rc, rec.get('reason'), same, txt[-900:]))
            os.unlink(WORK)
            os.rename(WORK + '.empty', WORK)
        with patched(cc, TIER_DEEP_RUN=gone):
            point(deep)
            rc, txt = step(['photometry', '--stages', 'cutouts'] + common + ['--dry-run'])
            check('C-MOVED: the run\'s entry a plain link to another directory than the tool\'s literal refuses, not C-HOST '
                  '(dry run, exit 2)', rc == 2 and 'C-MOVED' in txt and 'C-HOST' not in txt, txt[-600:])
        point(VER)
        rc, txt = step(['photometry', '--tier', 'sublst', '--stages', 'cutouts'] + common[2:] + ['--dry-run'])
        check('... the 10-minute tier cutouts while the deep run is converted: planned (dry run, exit 0)',
              rc == 0 and 'C-MOVED' not in txt and 'WOULD REFUSE' not in txt
              and 'cutouts.10min.%s' % TIER_CELL in txt, txt[-600:])
        # per unit (the stage holds no writer lock of the deep run): a convert between two units, then one while the
        # tool runs - under --fresh, with the cell's served cutouts in the root
        real_unit, real_call, tools, seen = SC.tier_unit, K.call, [], []

        def counted_call(u, key, *a, **k):
            tools.append(u.name)
            return real_call(u, key, *a, **k)

        def convert_before_second(*a):
            seen.append(a[3])
            if len(seen) == 2:
                point(VER)
            return real_unit(*a)
        point(cc.TIER_DEEP_RUN)
        s0, q0 = root_state(root), quarantine_rows(root)
        other = TIER_CELL.split('_')[0] + '_55MHz'          # no input: its unit ends no-input
        with patched(SC, tier_unit=convert_before_second, tier_items=lambda args, tier: [other, TIER_CELL]), \
                patched(K, call=counted_call):
            rc, txt = step(['photometry', '--stages', 'cutouts'] + common + ['--fresh'])
        recs = records(out)
        r1, r2 = (recs.get('cutouts.deep.%s.HWJ' % c, {}) for c in (other, TIER_CELL))
        check('C-MOVED per unit: the deep run converted between two units - the first (its tool run) no input, the '
              'second refused before its tool ran (exit 2); under --fresh nothing quarantined, nothing placed',
              rc == 2 and r1.get('status') == 'no-input' and r2.get('status') == 'refused'
              and 'C-MOVED' in r2.get('reason', '') and 'before the tier tool ran' in r2.get('reason', '')
              and tools == ['cutouts.deep.%s.HWJ' % other] and root_state(root) == s0
              and not new_rows(q0, quarantine_rows(root)),
              (rc, r1.get('status'), r2.get('status'), r2.get('reason'), tools, txt[-600:]))

        def convert_during_tool(u, key, *a, **k):
            res = real_call(u, key, *a, **k)
            point(VER)
            return res
        point(cc.TIER_DEEP_RUN)
        with patched(K, call=convert_during_tool):
            rc, txt = step(['photometry', '--stages', 'cutouts'] + common + ['--fresh'])
        rec = records(out).get('cutouts.deep.%s.HWJ' % TIER_CELL, {})
        check('... converted while the tool ran: refused after it (exit 2), the staging kept; under --fresh nothing '
              'quarantined, nothing placed', rc == 2 and rec.get('status') == 'refused'
              and 'C-MOVED' in rec.get('reason', '') and 'after the tier tool ran' in rec.get('reason', '')
              and os.path.isdir(rec.get('meta', {}).get('staging') or '/nonexistent')
              and root_state(root) == s0 and not new_rows(q0, quarantine_rows(root)),
              (rc, rec.get('reason'), txt[-600:]))
        os.unlink(U)
    with patched(cc, TIER_TENMIN_SEARCH=os.path.join(TMP, 'no_such_search_B')):
        rc, txt = step(['photometry', '--tier', 'sublst', '--stages', 'cutouts'] + common[2:] + ['--dry-run'])
        check('C-HOST: 10-minute tier cutouts where the 10-minute search root is not readable refuse (dry run, exit 2)',
              rc == 2 and 'C-HOST' in txt, txt[-600:])
    rc, txt = step(['photometry', '--stages', 'cutouts'] + [x if x != TIER_CELL else '18h_82MHz' for x in common]
                   + ['--dry-run'])
    check('C-CELLS (review F5): a named cell the tier tool does not know (18h_82MHz) refuses (dry run, exit 2)', rc == 2
          and 'C-CELLS' in txt and '18h_82MHz' in txt, txt[-600:])
    # ---- F9: cutmeasure hands the ad-hoc gate one entry per tier forced root
    seen = []
    real_gate = K.gate_adhoc_roots
    K.gate_adhoc_roots = lambda targets, roots: (seen.append(dict(roots)), real_gate(targets, roots))[1]
    try:
        with patched(CFG.photometry, TIER_FORCED_ROOTS={'HWJ': os.path.join(TMP, 'f9_a'), '10pc': os.path.join(TMP, 'f9_a'),
                                                        'SolarSystem': os.path.join(TMP, 'f9_b')}):
            rc, txt = step(['photometry', '--stages', 'cutmeasure', '--planets'] + common + ['--dry-run'])
    finally:
        K.gate_adhoc_roots = real_gate
    check('F9: the ad-hoc gate of cutmeasure gets one entry per tier forced root (HWJ and the planets: 2), never one collapsed '
          'key - and refuses the served root', seen and len(seen[-1]) == 2 and rc == 2 and 'PHOT-ADHOC' in txt, (seen, txt[-400:]))


def sigterm_child(base):
    """The child process of test_sigterm_rollback (`python <this file> --sigterm-child BASE`, with a TMP of its own): a deep
    tier cutouts unit (the REAL tool's cell_job on the synthetic residuals: 4 cutouts and the unit manifest) is placed cleanly,
    then re-run with steps_cutouts.place pausing after 2 of its 5 files are renamed in - BASE/placed_2 tells the parent, which
    sends SIGTERM. What the interrupted step raised and the SIGTERM disposition after cli.main returned go to BASE/child.json."""
    import signal
    from exopipe.phase3.lib.photometry import steps_cutouts as SC_
    signal.signal(signal.SIGTERM, signal.SIG_DFL)      # the default disposition, whatever the caller's
    deep, troot, sbr = make_tier_inputs()
    adhoc = tier_hwj_list()
    out, root = os.path.join(base, 'out'), os.path.join(base, 'photometry_genT')
    argv = ['photometry', '--tier', 'deep', '--stages', 'cutouts', '--cells', TIER_CELL, '--targets', 'HWJ=%s' % adhoc,
            '--cutout-root', root, '--out', out, '--cores', 'none']
    res = {}
    real_place = SC_.place

    def paused_place(root_, pairs, placed, created):
        for i, pr in enumerate(pairs):
            real_place(root_, [pr], placed, created)
            if i == 1:
                with open(os.path.join(base, 'placed_2'), 'w') as f:
                    json.dump([r for _, r in placed], f)
                time.sleep(600)                       # the parent's SIGTERM ends this
    with patched(CFG.photometry_cutouts, TIER_DEEP_RUN=deep, TIER_TENMIN_ROOT=troot, TIER_TENMIN_SEARCH=sbr):
        res['clean_rc'] = step(argv)[0]
        res['clean_state'] = root_state(root)
        SC_.place = paused_place
        try:
            res['rc'] = step(argv)[0]
        except KeyboardInterrupt as e:
            res['interrupted'] = '%s: %s' % (type(e).__name__, e)
        finally:
            SC_.place = real_place
    res['sigterm_after'] = str(signal.getsignal(signal.SIGTERM))
    with open(os.path.join(base, 'child.json'), 'w') as f:
        json.dump(res, f)


def test_sigterm_rollback():
    """Fix verification N2 (2026-11-03): a SIGTERM to a step process in the middle of a placement (an operator's kill, a node
    shutdown, a scheduler's stop) is undone as Ctrl-C is - cli.main maps SIGTERM to Terminated (a KeyboardInterrupt) while a
    step runs. The verifier's reproduction (kill_mid_placement_vrP.py: a deep tier unit's 5 files, SIGTERM after 2 were renamed
    in; before the fix 2 new cutouts stayed placed, 3 files were missing and the old ones stayed in the quarantine), the signal
    sent here by THIS process to the step's process (sigterm_child): the root ends byte-identical."""
    import signal
    import subprocess
    base = os.path.join(TMP, 'sigterm')
    os.makedirs(base)
    marker, resp, logp = (os.path.join(base, x) for x in ('placed_2', 'child.json', 'child.log'))
    with open(logp, 'w') as log:
        p = subprocess.Popen([sys.executable, os.path.join(HERE, os.path.basename(__file__)), '--sigterm-child', base],
                             stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while p.poll() is None and not os.path.exists(marker) and time.time() - t0 < 900:
            time.sleep(0.2)
        sent = p.poll() is None and os.path.exists(marker)
        if sent:
            os.kill(p.pid, signal.SIGTERM)
        try:
            rc = p.wait(timeout=900)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = 'timeout'
    res = json.load(open(resp)) if os.path.exists(resp) else {}
    tail = open(logp, errors='replace').read()[-1500:]
    root, out = os.path.join(base, 'photometry_genT'), os.path.join(base, 'out')
    intr = str(res.get('interrupted', ''))
    check('SIGTERM from another process to a step mid-placement (2 of a deep tier unit\'s 5 files renamed in): the step unwinds '
          'as for Ctrl-C (Terminated, a KeyboardInterrupt), its process carries on (exit 0 of the harness) and SIGTERM is back '
          'to the default action once cli.main returned', sent and rc == 0 and res.get('clean_rc') == 0
          and intr.startswith('Terminated') and 'SIGTERM' in intr and res.get('sigterm_after') == str(signal.SIG_DFL),
          (sent, rc, res.get('clean_rc'), intr, res.get('sigterm_after'), tail))
    before, now = res.get('clean_state') or {}, root_state(root)
    check('SIGTERM mid-placement: the root ends byte-identical to before (the 2 placed files back in the staging directory, the '
          '3 others never placed, the 5 replaced ones back from the quarantine)', len(before) == 5 and now == before,
          (sorted(before), sorted(now)))
    qr = new_rows({}, quarantine_rows(root))
    staged = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(root, CFG.photometry_cutouts.STAGING_SUBDIR)) for f in fs]
    rec = records(out).get('cutouts.deep.%s.HWJ' % TIER_CELL, {})
    runs = sorted(glob.glob(os.path.join(out, '_records', 'photometry', '_runs', '*.json')))
    last = json.load(open(runs[-1])) if runs else {}
    check('SIGTERM mid-placement: each move and its restore recorded in the quarantine manifest (5 replaced, 5 restored, naming '
          'the SIGTERM), the 5 new files kept in the staging directory, the unit recorded interrupted with its placement undone '
          '(2 placed, 5 restored, no problem) and the run summary written (interrupted)',
          sum(r['reason'].startswith('replaced by') for r in qr) == 5
          and sum(r['reason'].startswith('restored:') and 'Terminated: SIGTERM' in r['reason'] for r in qr) == 5
          and len(staged) == 5 and rec.get('status') == 'error' and rec.get('reason') == 'interrupted'
          and (rec.get('meta') or {}).get('placement_undone') == {'placed': 2, 'restored': 5, 'problems': []}
          and str(last.get('reason', '')).startswith('interrupted: Terminated'),
          ([r['reason'][:80] for r in qr], len(staged), rec.get('status'), rec.get('reason'),
           (rec.get('meta') or {}).get('placement_undone'), last.get('reason')))


def test_adhoc_and_selection(objs):
    """Ad-hoc target lists (the snapshot measure through the REAL snapshot_forced_phot.py with P3_SNAP_CUTOUT_SAMPLES, as
    stage1_when_done_20261028.sh) and the gates; stage selection (cutouts only when named; sub-LST)."""
    from exopipe.phase3.lib.photometry import steps_common as K_
    o = objs['HWJ']
    ent = [r for r in csv.DictReader(open(os.path.join(CFG.paths.CLV15_ROOT, CFG.photometry.SAMPLE_FILES['HWJ']),
                                          encoding='utf-8-sig')) if T.safe_name(r['common_name']) == o][0]
    adhoc = os.path.join(TMP, 'adhoc_list.csv')
    with open(adhoc, 'w') as f:
        f.write('name,ra,dec\n%s,%s,%s\n' % (ent['common_name'], ent['ra_current'], ent['dec_current']))
    ah_root = os.path.join(TMP, 'cuts_adhoc')
    for p in glob.glob(os.path.join(CUTS, 'HWJ', '*', o, '*.fits')):
        rel = os.path.relpath(p, os.path.join(CUTS, 'HWJ'))
        os.makedirs(os.path.dirname(os.path.join(ah_root, 'ADHOC', rel)), exist_ok=True)
        shutil.copy(p, os.path.join(ah_root, 'ADHOC', rel))
    out = os.path.join(TMP, 'adhoc_out')
    rc, txt = step(['photometry', '--tier', 'snapshot', '--stages', 'measure', '--cells', SYN_SNAP_CELL, '--targets',
                    'ADHOC=%s' % adhoc, '--cutout-root', ah_root, '--out', out, '--work', WORK, '--cores', 'none',
                    '--band-procs', '3'])
    rec = records(out).get('measure.%s' % SYN_SNAP_CELL, {})
    npz = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, S1, SYN_SNAP_CELL, 'forced_*.npz')))
    failed = [t['name'] for t in rec.get('tests', []) if not t['passed']]
    check('ad hoc measure (--targets ADHOC=csv): the REAL snapshot_forced_phot.py measures the ADHOC cutouts (6 npz: 3 bands x '
          'I, V), every content test passes with the ad-hoc list (N5 names)', rc == 0 and rec.get('status') == 'done'
          and npz == sorted('forced_ADHOC_%s_%s.npz' % (b, s_) for b in SNAP_BANDS for s_ in 'IV') and not failed
          and any(t['name'].endswith('N5_names') for t in rec.get('tests', [])), (rc, rec.get('reason'), npz, failed, txt[-1200:]))
    base = ['photometry', '--tier', 'snapshot', '--cells', SYN_SNAP_CELL, '--out', os.path.join(TMP, 'sel'), '--cores', 'none']
    rc, txt = step(base + ['--stages', 'evaluate', '--targets', 'ADHOC=%s' % adhoc])
    check('PHOT-ADHOC: --targets with the evaluation refuses (exit 2)', rc == 2 and 'PHOT-ADHOC' in txt, txt[-500:])
    rc, txt = step(base + ['--stages', 'measure', '--planets', '--dry-run'])
    check('PHOT-ADHOC: --planets without --targets refuses', rc == 2 and 'PHOT-ADHOC' in txt, txt[-500:])
    rc, txt = step(['photometry'] + DEEP_COMMON + ['--stages', 'frames', '--targets', 'ADHOC=%s' % adhoc, '--out',
                                                   os.path.join(TMP, 'sel_d'), '--dry-run'])
    check('PHOT-ADHOC: --targets with the deep frame-table chain refuses', rc == 2 and 'PHOT-ADHOC' in txt, txt[-500:])
    bad = os.path.join(TMP, 'adhoc_bad.csv')
    open(bad, 'w').write('name,ra,dec\nX,not,a number\n')
    for spec, what in (('SolarSystem=%s' % adhoc, 'the planet sample as a tag'), ('A=%s' % bad, 'no parsable row'),
                       ('A=/nonexistent.csv', 'a missing file'), ('A=%s,A=%s' % (adhoc, adhoc), 'a tag twice'),
                       ('bad tag=%s' % adhoc, 'a tag that is no directory name')):
        rc, txt = step(base + ['--stages', 'measure', '--targets', spec, '--cutout-root', ah_root, '--dry-run'])
        check('PHOT-ADHOC: --targets %s refuses' % what, rc == 2 and 'PHOT-ADHOC' in txt, txt[-500:])
    served_tmp = os.path.join(TMP, 'served_gen_tmp')
    with patched(CFG.photometry, CUTOUT_ROOTS=dict(CFG.photometry.CUTOUT_ROOTS, snapshot=served_tmp)):
        rc, txt = step(['photometry'] + CUT_COMMON + ['--cells', '%s_%s' % (CUT_CELL, CUT_SB), '--targets', 'ADHOC=%s' % adhoc,
                                                      '--cutout-root', served_tmp, '--out', CUT_OUT, '--dry-run'])
    check('PHOT-ADHOC: an ad-hoc cutout run into the served generation\'s root refuses (dry run, exit 2)',
          rc == 2 and 'PHOT-ADHOC' in txt and 'served generation' in txt, txt[-500:])
    with patched(CFG.photometry, CUTOUT_ROOTS=dict(CFG.photometry.CUTOUT_ROOTS, snapshot=served_tmp)):
        rc, txt = step(['photometry'] + CUT_COMMON + ['--cells', '%s_%s' % (CUT_CELL, CUT_SB), '--targets', 'ADHOC=%s' % adhoc,
                                                      '--cutout-root', os.path.join(served_tmp, 'adhoc'), '--out', CUT_OUT,
                                                      '--dry-run'])
    check('PHOT-ADHOC: an ad-hoc cutout root INSIDE the served generation (a sub-directory of it) refuses too (review F10)',
          rc == 2 and 'PHOT-ADHOC' in txt and 'inside' in txt, txt[-500:])
    for body, what in (('name,ra,dec\nStar A,10.0,20.0\n,11.0,21.0\n', 'a row with a position and no name'),
                       ('name,ra,dec\n***,10.0,20.0\n', 'a name with no character of a directory name')):
        noname = os.path.join(TMP, 'adhoc_noname.csv')
        with open(noname, 'w') as f:
            f.write(body)
        rc, txt = step(base + ['--stages', 'measure', '--targets', 'A=%s' % noname, '--cutout-root', ah_root, '--dry-run'])
        check('PHOT-ADHOC: --targets with %s refuses before any engine runs (review F11: the writer would cut it as an object '
              'without a directory)' % what, rc == 2 and 'PHOT-ADHOC' in txt and 'no usable name' in txt, txt[-500:])
    # review F4: the snapshot cutouts write the served generation only --in-place, the measure stage chained into the served
    # stage 1 (the served roots patched to scratch here)
    served_out = os.path.join(TMP, 'served_snap_out')
    snap = ['photometry', '--tier', 'snapshot', '--cores', 'none', '--set', 'paths.SNAPSHOT_CUBES_ROOT=%s' % CUBES, '--set',
            'paths.OPS_ROOT=%s' % CUT_OPS, '--cells',
            CUT_CELL, '--work', WORK, '--dry-run']        # a whole cell: --in-place regenerates whole cells (N1)
    with patched(CFG.photometry, CUTOUT_ROOTS=dict(CFG.photometry.CUTOUT_ROOTS, snapshot=served_tmp),
                 OUT_ROOT=dict(CFG.photometry.OUT_ROOT, snapshot=served_out)):
        for extra, what in ((['--stages', 'cutouts', '--out', served_out], 'into the served cutout root without --in-place'),
                            (['--stages', 'cutouts', '--in-place', '--out', served_out],
                             '--in-place without the measure stage chained'),
                            (['--stages', 'cutouts,measure', '--in-place', '--out', os.path.join(TMP, 'not_served_out')],
                             '--in-place measuring into another stage 1 than the served one'),
                            (['--stages', 'measure', '--in-place', '--out', served_out],
                             '--in-place without a cutouts / cutmeasure stage')):
            rc, txt = step(snap + extra)
            check('C-INPLACE (review F4, snapshot): %s refuses (dry run, exit 2)' % what, rc == 2 and 'C-INPLACE' in txt,
                  txt[-600:])
        rc, txt = step(snap + ['--stages', 'cutouts,measure', '--in-place', '--out', served_out])
        check('C-INPLACE: --in-place --stages cutouts,measure of a whole cell into the served stage 1 is planned (dry run, '
              'exit 0)', rc == 0 and 'WOULD REFUSE' not in txt and '[measure]' in txt and '[cutouts]' in txt, txt[-800:])
    rc, txt = step(base + ['--stages', 'measure', '--targets', 'ADHOC=%s' % adhoc, '--cutout-root', ah_root, '--out',
                           CFG.photometry.OUT_ROOT['snapshot'], '--dry-run'])
    check('PHOT-ADHOC: an ad-hoc measure into the served stage 1 refuses (dry run, exit 2)', rc == 2 and 'PHOT-ADHOC' in txt,
          txt[-500:])
    rc, txt = step(base + ['--dry-run'])
    check('stage selection: without --stages the snapshot tier plans measure and evaluate, never the cutout regeneration',
          rc == 0 and '[measure]' in txt and '[cutouts]' not in txt and 'stages measure,evaluate' in txt, txt[-800:])
    rc, txt = step(base + ['--from', 'cutouts', '--dry-run'])
    check('stage selection: --from cutouts without --stages is an error (a regeneration is named)', rc == 1
          and 'runs only when named' in txt, txt[-500:])
    rc, txt = step(['photometry', '--tier', 'sublst', '--epochs', '18h_2025-04-13', '--out', os.path.join(TMP, 'sel_s'),
                    '--cores', 'none', '--dry-run'])
    check('stage selection: the sub-LST tier has no per-hour stage (--epochs is an error)', rc == 1
          and 'no per-hour stage' in txt, txt[-500:])
    try:
        K_.resolve_stages(A(tier='sublst'), 'sublst')
        sub_err = ''
    except ValueError as e:
        sub_err = str(e)
    check('stage selection: the configured defaults (deep frames..evaluate, snapshot measure,evaluate); the sub-LST tier has '
          'none - its stages regenerate products, so a run names them (review F4)',
          K_.resolve_stages(A(tier='deep'), 'deep') == ['frames', 'stage', 'measure', 'evaluate']
          and K_.resolve_stages(A(tier='snapshot'), 'snapshot') == ['measure', 'evaluate'] and 'no default stages' in sub_err
          and K_.resolve_stages(A(stages='cutouts,cutmeasure'), 'sublst') == ['cutouts', 'cutmeasure']
          and K_.resolve_stages(A(stages='evaluate,cutouts'), 'snapshot') == ['cutouts', 'evaluate'], sub_err)
    rc, txt = step(['photometry', '--tier', 'sublst', '--cells', TIER_CELL, '--out', os.path.join(TMP, 'sel_s'), '--cores',
                    'none', '--dry-run'])
    check('stage selection: `photometry --tier sublst` without --stages is an error (exit 1), never a regeneration by default',
          rc == 1 and 'no default stages' in txt, txt[-500:])


class A:
    def __init__(self, **kw):
        self.stages = self.stage_from = self.stage_until = self.epochs = None
        self.__dict__.update(kw)


def main():
    excluded = excluded_frame()
    check('synthetic snapshot cell %s has no search output, no exclusion, no tier-3 pin row' % SYN_SNAP_CELL,
          not os.path.exists(os.path.join(CFG.paths.SNAPSHOT_FLEET_OUT, SYN_SNAP_CELL))
          and not any(r['date'] == SYN_SNAP_CELL[4:] and r['lst'] == SYN_SNAP_CELL[:3]
                      for r in csv.DictReader(open(CFG.paths.DATA_DECISIONS)))
          and SYN_SNAP_CELL[4:] not in open(CFG.photometry_evaluate.DEEP_SEARCH_PIN['snapshot']).read())
    test_mirrors()
    test_deep_elevation_limit()
    test_ports()
    make_deep(excluded)
    write_params(excluded)
    KD.roots_cells = lambda: dict(ROOTS)
    objs = pick_templates()
    check('snapshot templates: one current, high, A-team-free target per sample %s' % objs, sorted(objs) == ['10pc', 'HWJ'])
    make_snapshot(objs)
    test_gates()
    test_deep_e2e(excluded)
    test_deep_per_hour_rerun()
    test_t6_printed_pb()
    with syn_world():
        test_snapshot_e2e()
        test_negative()
    test_served_generation()
    test_cutout_root_one_source()
    test_cutout_mirrors()
    test_cutout_ports()
    test_identity()
    test_one_file_per_key()
    test_cutouts_snapshot()
    test_engine_refusal_carry_on()
    test_cutouts_stamp()
    test_in_place_whole_cells()
    test_tier_cutouts_run_patch()
    test_cutouts_tiers()
    test_sigterm_rollback()
    test_adhoc_and_selection(objs)
    test_real()
    test_dry_real()


if __name__ == '__main__':
    CHILD = sys.argv[1:2] == ['--sigterm-child']       # test_sigterm_rollback's child process (its own TMP)
    try:
        if CHILD:
            sigterm_child(sys.argv[2])
        else:
            main()
    finally:
        K.engine = REAL_ENGINE
        KD.roots_cells = REAL_ROOTS
        shutil.rmtree(TMP, ignore_errors=True)
        try:
            os.rmdir(BASE)
        except OSError:
            pass
    if not CHILD:
        n = len(RESULTS)
        print('\n%d of %d checks passed in %.0f s' % (sum(ok for _, ok in RESULTS), n, time.time() - T0))
