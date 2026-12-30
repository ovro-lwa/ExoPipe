#!/usr/bin/env python3
"""The frozen statistics of the per-hour 10-minute catalog build (lib/catalog/wraps/builder_grouping.py, FROZEN STATISTICS;
Gregg 2026-11-13: "the builder runs only on the sources the new night touches, with its statistics frozen from the last
all-nights build, and writes a delta rather than a whole new catalog"), on a stub builder that carries the patch points
(tests/frozen_stub_builder.py), plus the two stage helpers the delta build uses (grouping_stage.builder_env,
grouping_stage.assemble_tenmin_input with night directories).

  patches     the twelve frozen patch texts occur once in the live builder and the patched text compiles; without one the
              runner refuses; the config pins the live builder for the frozen statistics (a protected key)
  modes       on one input: pass-through writes byte-identical files; the record build changes no file and writes
              builder_frozen.json (every input detection it did not serve and why - builder_removed - and the gate inputs,
              pins); a delta build with every identity touched (EXOPIPE3_FROZEN_TOUCH=all: an identity no new detection
              touched holds nothing) equals the all-nights build in every table row except the rank and the review
              directory, runs no footprint test and removes the two population files
  night       a night appended: only the touched identities are built (extended, new); the delta record names what each
              replaces; a source seen again does NOT get back its earlier detection that a gate of the all-nights build had
              removed (the sigma-stack singleton gate: K1; the 7-sigma floor: H1) - ruling (1) of
              R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS, "no for earlier verdicts", FROZEN_PATCHES F12 - while its new
              detection is judged as a repeat's and kept; the delta record names each held detection with its band, night,
              gate, the build that removed it and its identity; the frozen forms give
              the values computed here by hand, which differ from an all-nights build of the same rows where they should
  order       two nights in both orders: a source's row depends only on the all-nights record and its own detections (the
              other night's detections, in the same band or another, never enter); an identity whose multiples-level group
              changed without a detection of its own is built again ("regrouped")
  held_sequence  ruling (1) across per-hour deltas and the order of two nights: a detection new on NT1 and removed there by
              the sigma-stack singleton gate stays held in NT2's cumulative delta (EXOPIPE3_FROZEN_HELD from NT1's delta)
              although its source is now a repeat; without the held file it would be re-admitted; in the other order it was
              never removed and is served - the one difference between the orders, every other source identical
  refusals    no record; a record of another version, tier or repeat rungs, or without builder_removed or pins (F12); a gate
              input that differs from the record's pins (sigma-stack threshold, THR, EFLOOR, the size rule, the 7-8 sigma gate,
              a gate module); the sigma-stack config at another value, without the key, unreadable or unset; a held file of
              another version; a Master changed in content (a byte-identical copy is not); an
              input that lacks a row of the all-nights build; a builder that is not the pinned one; the grouping in
              pass-through; a weighted null density; another image table (before any output); a Master image
              that changed; an unknown mode or touch value; builder_env's two refusals
  unloaded_gate_modules  a gate module the record pins that the delta build did not load (a lazy import no row
              reached): equal when the file on the build's path has the recorded sha1, listed in builder_delta.json
              (modules_resolved_unloaded), refused for another sha1 or no file; None in both equal; a loaded module
              refused when the record holds None or another sha1
  night_dirs  assemble_tenmin_input: a night directory's rows follow its LST's run; the same row twice is kept once; another
              content, an LST outside --lsts and a directory twice refuse
  omission    the deep omission (S-G28): a build whose input holds rows of OMIT cells (absent from the grouping) drops them
              instead of refusing - the same catalogs as the build of the kept rows, the per-detection record gets one row per
              dropped detection, the record names the table; the same input without the table's OMIT keys refuses (stale
              grouping); a missing, unset or changed table refuses; a delta build under another table than its record's
              refuses, under the same table it runs
Run: NUMPY_MADVISE_HUGEPAGE=0 EXOPIPE3_SITE=/lustre/gh/main/exopipe_ops/exopipe3_site.py taskset -c $(bash
     /lustre/gh/main/exopipe_ops/node_free_cores.sh) /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3
     tests/test_catalog_frozen_builder.py [names]
Writes only under /tmp/exopipe3_tests_frozen_builder (removed at the end); reads the live builder read-only.
"""
import collections
import csv
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

from exopipe.phase3.lib.catalog import grouping_stage as GS  # noqa: E402
from frozen_stub_builder import FROZEN_BUILDER  # noqa: E402

T = '/tmp/exopipe3_tests_frozen_builder'
LIVE_BUILDER = '/lustre/gh/main/exopipe_ops/build_source_catalogs_v3.py'
PY = sys.executable
FAILS, N = [], [0]
STUBCAT = r'''
import csv, os
def rcsv(p):
    with open(p, newline='') as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)
def wcsv(p, cols, rows):
    os.makedirs(os.path.dirname(p) or '.', exist_ok=True)
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction='ignore'); w.writeheader(); w.writerows(rows)
'''


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({str(detail)[:900]})'), flush=True)
    if not ok:
        FAILS.append(name)
    return ok


def rcsv(p):
    with open(p, newline='') as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)


def wcsv(p, cols, rows):
    os.makedirs(os.path.dirname(p) or '.', exist_ok=True)
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def _bg():
    import importlib.util
    spec = importlib.util.spec_from_file_location('bg', GS.builder_runner())
    bg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bg)
    return bg


# ---- the synthetic catalog: one LST (05h), two bands, three nights in the all-nights build, two nights appended ----------
D1, D2, D3, NT1, NT2 = '2030-01-01', '2030-01-02', '2030-01-03', '2030-01-04', '2030-01-05'
IDMAP = {}                                  # production-form cand_id -> identity letter
ID = {}                                     # the fixture's short name (letter + number) -> its production-form cand_id


def P(short, band, dt):
    """the production-form cand_id (<Stokes>_<LST>_<night>T<hh>_<band>_<n>, which names its deep-omission cell;
    sublst_deep_omission_drop.py:43) of the fixture detection ``short``; the identity is its letter (IDMAP)"""
    c = f'I_05h_{dt}T03_{band}_{len(ID) + 1}'
    ID[short], IDMAP[c] = c, short[0]
    return c


# (cand_id, band, date, ra, dec, S/N, sigma-stack ratio, matched sample); the identity is the letter in the cand_id
BASE = [(P('A1', '46MHz', D1), '46MHz', D1, 80.0, 30.0, 6.2, '0.5', ''),      # A: two windows, below 7 sigma: a multiple
        (P('A2', '46MHz', D2), '46MHz', D2, 80.001, 30.0, 6.4, '0.5', ''),
        (P('B1', '46MHz', D3), '46MHz', D3, 81.0, 31.0, 9.5, '0.5', 'S1'),    # B: seen once, 9.5 sigma, matched
        (P('C1', '46MHz', D1), '46MHz', D1, 82.0, 32.0, 7.5, '2.0', ''),      # C: seen once, fails the sigma-stack test
        (P('D1', '46MHz', D2), '46MHz', D2, 83.0, 33.0, 9.0, '0.5', 'S1'),    # D: seen once, 9 sigma, matched
        (P('E1', '46MHz', D2), '46MHz', D2, 84.0, 34.0, 8.0, '0.5', ''),      # E: one window, two bands
        (P('E2', '50MHz', D2), '50MHz', D2, 84.0005, 34.0, 6.0, '', ''),
        (P('K1', '46MHz', D1), '46MHz', D1, 89.0, 39.0, 6.8, '0.5', ''),      # K: seen once below 7 sigma: fails the sigma-stack test
        (P('G1', '50MHz', D1), '50MHz', D1, 87.0, 37.0, 10.0, '0.5', 'S1'),   # G: seen once, 10 sigma, matched
        (P('H1', '50MHz', D3), '50MHz', D3, 88.0, 38.0, 6.3, '', '')]         # H: seen once, 6.3 sigma: below the floor
NIGHT1 = [(P('A3', '46MHz', NT1), '46MHz', NT1, 80.0005, 30.0, 6.6, '0.5', ''),    # A seen a third time
          (P('N1', '46MHz', NT1), '46MHz', NT1, 85.0, 35.0, 9.2, '0.5', 'S1'),     # N: new, 9.2 sigma, matched
          (P('K2', '46MHz', NT1), '46MHz', NT1, 89.0004, 39.0, 6.9, '0.5', ''),    # K seen again
          (P('H2', '50MHz', NT1), '50MHz', NT1, 88.0004, 38.0, 6.4, '', '')]       # H seen again
NIGHT2 = [(P('D2', '46MHz', NT2), '46MHz', NT2, 83.0003, 33.0, 7.2, '0.5', ''),    # D seen again
          (P('P1', '50MHz', NT2), '50MHz', NT2, 86.0, 36.0, 8.5, '0.5', 'S1'),     # P: new, matched
          (P('S1', '50MHz', NT2), '50MHz', NT2, 85.01, 35.0, 9.6, '0.5', ''),      # S: new, another band, 36 arcsec from N
          (P('R1', '50MHz', NT2), '50MHz', NT2, 87.02, 37.0, 7.9, '0.5', '')]      # R: new identity in G's multiples-level group
# Q: new on the first appended night, seen once and failing the sigma-stack test (2.0 x 7 > 8.0), seen again the next night
QN1 = [(P('Q1', '46MHz', NT1), '46MHz', NT1, 81.5, 39.5, 8.0, '2.0', '')]
QN2 = [(P('Q2', '46MHz', NT2), '46MHz', NT2, 81.5003, 39.5, 7.5, '0.5', '')]
# V: new on the first appended night, seen once and below the floor there; in VN2 seen again the next night
VN1 = [(P('V1', '50MHz', NT1), '50MHz', NT1, 90.0, 39.8, 6.4, '', '')]
VN2 = [(P('V2', '50MHz', NT2), '50MHz', NT2, 90.0003, 39.8, 8.8, '', '')]
MULT = {'R': 'G'}
XSEP_ARCMIN = 600.0


def L(cand):
    return IDMAP.get(cand) or cand.split('_')[2][0]


def parseable(spec):
    """``spec`` (every fixture cand_id is already in production form, P)"""
    assert all(_bg().cell_of(r[0]) for r in spec)
    return list(spec)


def name(k):
    return f'J05{ord(k) - 65:02d}+0000{k.lower()}'


def write_world(d, tag, spec, image_dates=(D1, D2, D3)):
    """selected_<tag>.csv, table_<tag>.csv (the grouping of exactly these rows) and images_<tag>.csv; returns their names"""
    rows = [dict(cand_id=c, band=b, lst='05h', date=dt, stokes='I', ra=repr(ra), dec=repr(de), snr=repr(s), sstack=ss, xsmp=x,
                 xsep=(repr(XSEP_ARCMIN) if x else ''), sys='') for c, b, dt, ra, de, s, ss, x in spec]
    wcsv(f'{d}/selected_{tag}.csv', list(rows[0]), rows)
    wins = collections.defaultdict(set)
    for r in rows:
        k = L(r['cand_id'])
        wins[MULT.get(k, k)].add((r['lst'], r['date']))
    tab = []
    for r in rows:
        k = L(r['cand_id'])
        m = MULT.get(k, k)
        tab.append(dict(cand_id=r['cand_id'], stokes='I', band=r['band'], lst=r['lst'], date=r['date'],
                        key=f"{r['lst']}|{r['date']}", night=r['date'], ra=r['ra'], dec=r['dec'], snr=r['snr'],
                        identity_id=f'GTI-{ord(k):07d}', identity_name=name(k), multiples_id=f'MTI-{ord(m):07d}',
                        multiples_name=name(m), multiplicity=str(len(wins[m])), multiple=str(int(len(wins[m]) >= 2))))
    wcsv(f'{d}/table_{tag}.csv', GS.DET_COLS, tab)
    wcsv(f'{d}/images_{tag}.csv', ['lst', 'scope', 'stokes', 'date'],
         [dict(lst='05h', scope=b, stokes='I', date=dt) for b in ('46MHz', '50MHz') for dt in image_dates])
    return f'selected_{tag}.csv', f'{d}/table_{tag}.csv', f'images_{tag}.csv'


OMISSION_COLS = ['lst', 'band', 'night', 'stokes', 'gates', 'verdict', 'reason']


# every (LST, band, night, Stokes) cell of the fixture: the cells the omit stage rated (the coverage record)
FIXTURE_CELLS = {('05h', b, n, 'I'): 1 for b in ('46MHz', '50MHz') for n in (D1, D2, D3, NT1, NT2)}


def omission_table(d, rows=None, name='deep_omission.csv', cells=None):
    """a deep-omission decision table (the omit stage's columns that are read; default one KEEP decision of each LST used: no
    OMIT key, the build's input is unchanged) and its coverage record (default every fixture cell; wraps/builder_grouping.
    write_cells). Returns (path, sha256, coverage record's sha256)."""
    p = f'{d}/{name}'
    wcsv(p, OMISSION_COLS, rows if rows is not None else
         [dict(lst=L, band='46MHz', night=D1, stokes='I', gates='beam', verdict='KEEP', reason='test') for L in ('05h', '06h')])
    _cp, csha = _bg().write_cells(p, FIXTURE_CELLS if cells is None else cells)
    return p, hashlib.sha256(open(p, 'rb').read()).hexdigest(), csha


def setup(d):
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    open(f'{d}/_stubcat.py', 'w').write(STUBCAT)
    b = f'{d}/build_source_catalogs_v3.py'
    open(b, 'w').write(FROZEN_BUILDER.lstrip())
    sstack_config(d, 7.0)
    return b, _bg().normalized_sha1(b, open(b).read())


def sstack_config(d, thr, name='search_i_transients.py'):
    """the file the sigma-stack threshold is read from (config catalog_incremental.SSTACK_SOURCE's form; read by AST)"""
    p = f'{d}/{name}'
    with open(p, 'w') as f:
        f.write(f"CONFIG = {{'SIGMA_THRESHOLD': {thr!r}, 'OTHER': 1}}\n")
    return p


def run(d, b, sha, sel, out, table, images, frozen='', record=None, touch='', mode='design-b', frozen_accepted=None, extra=None):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('P3_', 'EXOPIPE3_FROZEN', 'EXOPIPE3_GROUPING', 'EXOPIPE3_REMOVED', 'EXOPIPE3_SSTACK', 'STUB_'))}
    env.update(EXOPIPE3_SSTACK_SOURCE=f'{d}/search_i_transients.py')   # the threshold's source (builder_env sets it)
    env.update(EXOPIPE3_GROUPING_MODE=mode, EXOPIPE3_GROUPING_TIER='10min', EXOPIPE3_GROUPING_RUNGS='multiples-level',
               EXOPIPE3_GROUPING_BUILDER_SHA1=sha, EXOPIPE3_GROUPING_TABLE=table, EXOPIPE3_FROZEN_MODE=frozen,
               EXOPIPE3_FROZEN_RECORD=record or '', EXOPIPE3_FROZEN_TOUCH=touch,
               EXOPIPE3_FROZEN_BUILDER_SHA1=sha if frozen_accepted is None else frozen_accepted)
    if mode == 'design-b':                       # a 10-minute design-B build names its deep-omission table (none OMIT here)
        op, osha, csha = omission_table(d)
        env.update(EXOPIPE3_GROUPING_OMISSION=op, EXOPIPE3_GROUPING_OMISSION_SHA256=osha,
                   EXOPIPE3_GROUPING_OMISSION_CELLS_SHA256=csha)
    env.update(extra or {})
    p = subprocess.run([PY, GS.builder_runner(), b, sel, out, images], cwd=d, env=env, capture_output=True, text=True,
                       timeout=300)
    return p.returncode, p.stdout + p.stderr


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def digest(d, skip=()):
    return {f: hashlib.sha1(open(os.path.join(d, f), 'rb').read()).hexdigest() for f in sorted(os.listdir(d)) if f not in skip}


def sources(d, kind='master'):
    return {(r['band'], r['source_id']): r for p in glob.glob(f'{d}/*_sources_{kind}.csv') for r in rcsv(p)[1]}


FLOOR = 'source below 7 sigma, unpromoted (the floor)'


def held_file(d, name, *deltas, newest=True):
    """the earlier per-hour deltas' unserved detections (EXOPIPE3_FROZEN_HELD; incremental_deep.held_before's form) from the
    builder_delta.json of each delta build directory given, in arrival order (the first that removed one names it), and the
    newest of them"""
    held = {}
    for dd in deltas:
        for c, why in json.load(open(f'{d}/{dd}/builder_delta.json'))['builder_removed'].items():
            held.setdefault(c, [why, f'per-hour delta {dd}'])
    p, q = f'{d}/{name}', f'{d}/{deltas[-1]}/builder_delta.json'
    json.dump(dict(version=1, held=held, newest=dict(path=q, sha1=hashlib.sha1(open(q, 'rb').read()).hexdigest()) if newest
                   else None), open(p, 'w'))
    return p


def sstack_removed(d, band):
    """the cand_ids of a build's sigma-stack singleton removal record of ``band``"""
    p = f'{d}/{band}_sigma_stack_singleton_removed.csv'
    return {r['cand_id'] for r in rcsv(p)[1]} if os.path.exists(p) else set()


def members(d):
    m = collections.defaultdict(set)
    for p in glob.glob(f'{d}/*_source_members.csv'):
        for r in rcsv(p)[1]:
            m[(r['band'], r['source_id'])].add(r['cand_id'])
    return dict(m)


def tables(d, ignore=()):
    """every CSV of a build directory as {file: sorted rows without the ignored columns}"""
    out = {}
    for p in sorted(glob.glob(f'{d}/*.csv')):
        cols, rows = rcsv(p)
        out[os.path.basename(p)] = sorted(tuple((c, r[c]) for c in cols if c not in ignore) for r in rows)
    return out


def base_builds(d):
    """the all-nights build of BASE with its record; returns what a later run needs"""
    b, sha = setup(d)
    sel, tab, img = write_world(d, 'base', BASE)
    rc, txt = run(d, b, sha, sel, 'out_r', tab, img, frozen='record')
    return b, sha, sel, tab, img, rc, txt


# =====================================================================================================================
def test_patches():
    bg = _bg()
    src = open(LIVE_BUILDER).read()
    try:
        out, names = bg.patch(src, frozen=True)
        compile(out, LIVE_BUILDER, 'exec')
        got = names
    except Exception as e:                      # noqa: BLE001 - the failure reported
        got = [f'{type(e).__name__}: {e}']
    check('patches: the twelve frozen patch texts and the twelve grouping ones apply exactly once to the live builder and '
          'the patched text compiles', len(got) == 24 and [n for n in got if n.startswith('F')] == [p[0] for p in bg.FROZEN_PATCHES]
          and len(bg.FROZEN_PATCHES) == 12 and len(bg.patch(src)[1]) == 12, got[-3:])
    for nm, old, _new in bg.FROZEN_PATCHES:
        if old.count('\n') == 0:
            continue
        try:
            bg.patch(src.replace(old, old.replace('\n', ' \n', 1)), frozen=True)
            r = 'patched'
        except bg.Refused as e:
            r = str(e)
        if not ('REFUSING' in r and nm in r and 're-port' in r):
            check(f'patches: the builder without the text of {nm} REFUSES (re-port)', False, r[:300])
            break
    else:
        check('patches: the builder without any one frozen patch text REFUSES, naming the patch (re-port)', True)
    try:
        out, names = bg.patch(FROZEN_BUILDER, frozen=True)
        compile(out, 'stub', 'exec')
        ok = len(names) == 24
    except Exception as e:                      # noqa: BLE001
        ok, names = False, str(e)
    check('patches: the stub builder of these tests carries all 24 patch points and the census', ok, names)
    from exopipe.phase3.config import CFG
    live = bg.normalized_sha1(LIVE_BUILDER, src)
    g = CFG.catalog_grouping
    check('config: catalog_grouping.FROZEN_BUILDER_SHA1 pins the live builder, is among the grouping\'s accepted builders and '
          'is a protected key', live in g.FROZEN_BUILDER_SHA1 and set(g.FROZEN_BUILDER_SHA1) <= set(g.BUILDER_SHA1)
          and 'FROZEN_BUILDER_SHA1' in g.PROTECTED_KEYS, (live, g.FROZEN_BUILDER_SHA1))


def test_modes():
    d = f'{T}/modes'
    b, sha, sel, tab, img, rc_r, txt_r = base_builds(d)
    rc_b, txt_b = run(d, b, sha, sel, 'out_b', tab, img)
    rc_p, txt_p = run(d, b, sha, sel, 'out_p', tab, img, frozen='passthrough')
    check('pass-through (twelve patches, every hook returning the builder\'s own value): byte-identical files to the build '
          'without them', rc_b == 0 and rc_p == 0 and digest(f'{d}/out_b') == digest(f'{d}/out_p') and 'patches 24' in txt_p
          and 'patches 12' in txt_b and 'footprint tests: 88' in txt_p, (rc_b, rc_p, txt_p[-400:]))   # 2 bands x (36 sky + 8 list)
    rec = json.load(open(f'{d}/out_r/builder_frozen.json')) if os.path.exists(f'{d}/out_r/builder_frozen.json') else {}
    check('record: the all-nights build writes the same files plus builder_frozen.json, with no frozen patch applied',
          rc_r == 0 and digest(f'{d}/out_r', skip=('builder_frozen.json',)) == digest(f'{d}/out_b') and 'patches 12' in txt_r
          and 'FROZEN-BUILDER record' in txt_r, (rc_r, txt_r[-400:]))
    want_src = {('46MHz', name('A')), ('46MHz', name('B')), ('46MHz', name('D')), ('46MHz', name('E')), ('50MHz', name('E')),
                ('50MHz', name('G')), ('50MHz', name('H'))}
    area = 41253.0 * 25 / 36
    check('record content: version 5; every input detection with its identity and a digest of its multiples-level group; the '
          'seven sources before the gates (C and K, removed as sources seen once, are not among them) with best detection and '
          'matched sample; every detection the build did not serve, with why (F12: C1 and K1 by the sigma-stack singleton '
          'gate, E2 and H1 below the 7-sigma floor); the gate inputs (pins: thresholds 7, floor 20 deg); the band systematics, '
          'footprint areas, densities and what the footprint stands on',
          rec.get('version') == 5 and set(rec.get('rows', {})) == {c[0] for c in BASE}
          and rec.get('builder_removed') == {ID['C1']: 'sigma-stack singleton', ID['K1']: 'sigma-stack singleton',
                                             ID['E2']: FLOOR, ID['H1']: FLOOR}
          and {k: rec['pins'].get(k) for k in ('sstack_thr', 'thr', 'efloor', 'size_rule')} == dict(
              sstack_thr=7.0, thr=7.0, efloor=20.0, size_rule=None) and len(rec['pins'].get('modules') or ()) == 11
          and all(len(v) == 2 and v[0].startswith('GTI-') and len(v[1]) == 16 for v in rec['rows'].values())
          and {(s[0], s[4]) for s in rec['sources']} == want_src and len(rec['sources']) == 7
          and sorted(s[2] for s in rec['sources'] if s[3] == 'S1') == sorted([ID['B1'], ID['D1'], ID['G1']])
          and rec['sys_as'] == {'46MHz': 52.0, '50MHz': 52.0} and rec['vetoed'] == []
          and all(abs(rec['area'][b_] - area) < 1e-6 and abs(rec['rho'][f'S1|{b_}'] - 8 / area) < 1e-12 for b_ in ('46MHz', '50MHz'))
          and rec['footprint_inputs']['lsts'] == ['05h'] and rec['footprint_inputs']['xcat']['n'] == 8
          and rec['inputs']['selected']['rows'] == 10 and len(rec['inputs']['images']['sha1']) == 40, rec)
    rc_s, txt_s = run(d, b, sha, sel, 'out_s', tab, img, frozen='delta', record=f'{d}/out_r/builder_frozen.json', touch='all')
    ign = ('rank', 'review_dir')
    ta, tb = tables(f'{d}/out_s', ign) if rc_s == 0 else {}, tables(f'{d}/out_r', ign)
    check('delta with every identity touched and no appended night: every row of every table equals the all-nights build\'s '
          'except the rank and the review directory', rc_s == 0 and ta == tb and len(tb) >= 8,
          (rc_s, txt_s[-500:], [k for k in tb if ta.get(k) != tb[k]]))
    sv = sources(f'{d}/out_s', 'survivors') if rc_s == 0 else {}
    dl = json.load(open(f'{d}/out_s/builder_delta.json')) if os.path.exists(f'{d}/out_s/builder_delta.json') else {}
    check('delta: no rank and no review directory; no footprint test ran (areas and densities are the record\'s); the two '
          'population files are removed; builder_delta.json names the eight identities and no new detection',
          bool(sv) and all(r['rank'] == '' and r['review_dir'] == '' for r in sv.values()) and 'footprint tests: 0' in txt_s
          and not os.path.exists(f'{d}/out_s/E_params.json') and not os.path.exists(f'{d}/out_s/README_source_catalogs.txt')
          and os.path.exists(f'{d}/out_r/E_params.json') and dl.get('touch_all') is True and dl.get('new_detections') == 0
          and len(dl.get('touched', [])) == 8 and {t['kind'] for t in dl['touched']} == {'regrouped'}
          and 'FROZEN-BUILDER delta' in txt_s, (txt_s[-400:], dl))
    # the bindings the cumulative's gate certifies a directory from (lib/catalog/delta_build.standing)
    from exopipe.phase3.lib.catalog import delta_build as DB
    rc_q, txt_q = run(d, b, sha, sel, 'out_rp', tab, img, frozen='record', extra={'EXOPIPE3_GROUPING_PROVENANCE': '1'})
    prov = json.load(open(f'{d}/out_rp/grouping_table.json')) if os.path.exists(f'{d}/out_rp/grouping_table.json') else {}
    st = DB.standing(f'{d}/out_rp', DB.read_grouping(tab), tab, '05h', 'I_sb') if rc_q == 0 else {}
    check('record: the provenance names the sha256 of builder_frozen.json; the delta record names its vetoed detections; '
          'the directory stands under its own table (record bound, populations equal)',
          rc_q == 0 and prov.get('frozen_record_sha256') == hashlib.sha256(open(f'{d}/out_rp/builder_frozen.json', 'rb').read()).hexdigest()
          and dl.get('vetoed') == [] and st.get('ok') is True and st['record_detections'] == st['table_detections'] == 10,
          (rc_q, txt_q[-300:], prov, st))


def _night_worlds(d):
    out = {}
    for tag, spec in (('n1', BASE + NIGHT1), ('n2', BASE + NIGHT2), ('n12', BASE + NIGHT1 + NIGHT2), ('n21', BASE + NIGHT2 + NIGHT1)):
        out[tag] = write_world(d, tag, spec)
    return out


def test_removed_before_builder():
    """review of PR 51, F4: a detection of the grouping table the all-nights build never read (removed before the builder by
    the selection or the ephemeris filter) is listed in builder_frozen.json with its reason when the run directory's removal
    table names it; the cumulative's gate (delta_build.standing) then accepts that absence, and refuses an unlisted one"""
    from exopipe.phase3.lib.catalog import delta_build as DB
    d = f'{T}/removed'
    b, sha = setup(d)
    sel, tab, img = write_world(d, 'base', BASE)
    _cols, rows = rcsv(f'{d}/{sel}')
    wcsv(f'{d}/{sel}', _cols, [r for r in rows if r['cand_id'] != ID['H1']])        # the table still holds H1
    ext = {'EXOPIPE3_GROUPING_PROVENANCE': '1'}
    rc0, txt0 = run(d, b, sha, sel, 'out_x', tab, img, frozen='record', extra=ext)
    st0 = DB.standing(f'{d}/out_x', DB.read_grouping(tab), tab, '05h', 'I_sb') if rc0 == 0 else {}
    rec0 = json.load(open(f'{d}/out_x/builder_frozen.json')) if rc0 == 0 else {}
    check('removed before the builder: with no removal table the record lists nothing and the unread table detection '
          'refuses at the gate', rc0 == 0 and rec0.get('removed') == {} and st0.get('ok') is False
          and st0.get('only_in_table_examples') == [ID['H1']], (rc0, txt0[-300:], st0))
    wcsv(f'{d}/selected_all_ephem_removed.csv', ['cand_id', 'stokes', 'removal_reason'],
         [dict(cand_id=ID['H1'], stokes='I', removal_reason='moon 0.120 deg < 0.25 deg'),
          dict(cand_id=ID['B1'], stokes='I', removal_reason='a row the build read is never listed')])
    rc1, txt1 = run(d, b, sha, sel, 'out_y', tab, img, frozen='record', extra=ext)
    st1 = DB.standing(f'{d}/out_y', DB.read_grouping(tab), tab, '05h', 'I_sb') if rc1 == 0 else {}
    rec1 = json.load(open(f'{d}/out_y/builder_frozen.json')) if rc1 == 0 else {}
    check('removed before the builder: the run directory\'s removal table names it, the record lists it with the reason, and '
          'the gate accepts exactly that absence',
          rc1 == 0 and rec1.get('removed') == {ID['H1']: 'selected_all_ephem_removed.csv: moon 0.120 deg < 0.25 deg'}
          and st1.get('ok') is True and st1.get('removed_before_builder') == 1 and st1.get('record_detections') == 9
          and st1.get('table_detections') == 10, (rc1, txt1[-300:], rec1.get('removed'), st1))


def test_night():
    d = f'{T}/night'
    b, sha, sel, tab, img, rc_r, txt_r = base_builds(d)
    rec = f'{d}/out_r/builder_frozen.json'
    w = _night_worlds(d)
    s1, t1, _i = w['n1']
    rc, txt = run(d, b, sha, s1, 'out_d1', t1, img, frozen='delta', record=rec)
    src, mem, sv = sources(f'{d}/out_d1'), members(f'{d}/out_d1'), sources(f'{d}/out_d1', 'survivors')
    A, N_, K, H = ('46MHz', name('A')), ('46MHz', name('N')), ('46MHz', name('K')), ('50MHz', name('H'))
    check('night: the delta builds the four touched identities and no other source (4 new detections of 14)',
          rc_r == 0 and rc == 0 and set(src) == {A, N_, K, H} and set(mem) == {A, N_, K, H}
          and '4 detection(s) the all-nights build did not have, 4 touched identities' in txt and 'footprint tests: 0' in txt,
          (rc, txt[-500:], sorted(src)))
    dl = {t['identity_name']: t for t in json.load(open(f'{d}/out_d1/builder_delta.json'))['touched']} if rc == 0 else {}
    check('night: builder_delta.json - A, K and H extended, N new; A and H replace their all-nights sources, K and N replace '
          'none', {k: (t['kind'], t['new_detections'], t['detections'], t['replaces']) for k, t in dl.items()} ==
          {name('A'): ('extended', 1, 3, [['46MHz', name('A')]]), name('N'): ('new', 1, 1, []),
           name('K'): ('extended', 1, 2, []), name('H'): ('extended', 1, 2, [['50MHz', name('H')]])}, dl)
    dr = json.load(open(f'{d}/out_d1/builder_delta.json')) if rc == 0 else {}
    held = {k: v[:4] for k, v in (dr.get('held') or {}).items()}
    check('night: a source seen again holds its earlier served detections - A three - but never one the all-nights build did '
          'not serve, whatever the gate (ruling (1), F12): K holds its new detection alone (K1: the sigma-stack singleton '
          'gate) and H too (H1: a single below the 7-sigma floor; not re-admitted by the repeat); both are named in the delta '
          'record\'s held list with band, date, gate and where they were removed, and in no removal file; the delta removed '
          'nothing more; all four survive, without rank',
          mem.get(A) == {ID['A1'], ID['A2'], ID['A3']} and mem.get(H) == {ID['H2']} and mem.get(K) == {ID['K2']}
          and held == {ID['K1']: ['46MHz', D1, 'sigma-stack singleton', 'all-nights build'],
                       ID['H1']: ['50MHz', D3, FLOOR, 'all-nights build']}
          and dr.get('builder_removed') == {} and not sstack_removed(f'{d}/out_d1', '46MHz') and set(sv) == {A, N_, K, H}
          and all(r['rank'] == '' for r in sv.values()), (mem, sorted(sv), held, dr.get('builder_removed')))
    rho_pi_r2 = 8 / (41253.0 * 25 / 36) * np.pi * (XSEP_ARCMIN / 60.0) ** 2
    a, n, h = src.get(A, {}), src.get(N_, {}), src.get(H, {})
    check('night, frozen forms by hand: A - 3 searched epochs of the all-nights build + its own new window = 4, and the '
          'repeat term from the 7 all-nights detections of the band + its own new one (8 x 0.01 x 4 = 0.32); H - one member '
          '(H1 held), so no repeat term, 4 covering epochs; served as a repeat by its multiples-level group, which still '
          'counts the held H1 (design ROW64 5.2: the grouping runs before the builder gates)',
          (a.get('n_nights_searched'), a.get('n_cover'), a.get('e_rep'), h.get('n_det'), h.get('e_rep'), h.get('n_cover'),
           h.get('multiple')) == ('4', '4', '0.32', '1', '', '4', '1'), (a, h))
    check('night, frozen forms by hand: N (9.2 sigma, matched) - 2 all-nights sources at or above it + itself = 3; matched '
          'ones 3; chance load from 2 sources in its band and 3 in all bands',
          (n.get('xm_N'), n.get('xm_nobs')) == ('3', '3') and abs(float(n.get('xm_E_at_snr') or 0) - 2 * rho_pi_r2) < 2e-6
          and abs(float(n.get('xm_E_all') or 0) - 3 * rho_pi_r2) < 2e-6 and n.get('other_bands') == '', n)
    # an all-nights build of the same rows (its image table holds the night): same members and survivors, except K and H - the
    # all-nights build (the periodic audit pass) gives K1 and H1 back, the delta holds them out until then (ruling (1), F12);
    # its repeat term counts the night's other detections, the delta's does not
    sf, tf, imf = write_world(d, 'full1', BASE + NIGHT1, image_dates=(D1, D2, D3, NT1))
    rcf, txtf = run(d, b, sha, sf, 'out_f1', tf, imf)
    fsrc, fmem, fsv = sources(f'{d}/out_f1'), members(f'{d}/out_f1'), sources(f'{d}/out_f1', 'survivors')
    check('night: against an all-nights build of the same rows - the four sources survive in both and A and N have the same '
          'members; K and H there hold K1 and H1 again (the audit pass gives back what the delta holds out, ruling (1)); A\'s '
          'repeat term there counts the night\'s other detections (0.4), the delta\'s only A\'s own (0.32)',
          rcf == 0 and all(fmem.get(k) == mem.get(k) for k in (A, N_)) and fmem.get(K) == {ID['K1'], ID['K2']}
          and fmem.get(H) == {ID['H1'], ID['H2']}
          and {A, N_, K, H} <= set(fsv)
          and fsrc[A]['e_rep'] == '0.4' and fsrc[A]['n_cover'] == '4', (rcf, txtf[-300:], fsrc.get(A)))


def test_order():
    d = f'{T}/order'
    b, sha, sel, tab, img, rc_r, txt_r = base_builds(d)
    rec = f'{d}/out_r/builder_frozen.json'
    w = _night_worlds(d)
    rcs, src, mem = {}, {}, {}
    for tag in ('n1', 'n2', 'n12', 'n21'):
        s_, t_, _i = w[tag]
        rcs[tag], txt = run(d, b, sha, s_, f'out_{tag}', t_, img, frozen='delta', record=rec)
        src[tag], mem[tag] = sources(f'{d}/out_{tag}'), members(f'{d}/out_{tag}')
    first = [('46MHz', name('A')), ('46MHz', name('N')), ('46MHz', name('K')), ('50MHz', name('H'))]
    second = [('46MHz', name('D')), ('50MHz', name('P')), ('50MHz', name('S')), ('50MHz', name('R')), ('50MHz', name('G'))]
    check('order: the four delta builds ran; one night alone builds its own sources, both nights build the nine',
          rc_r == 0 and set(rcs.values()) == {0} and set(src['n1']) == set(first) and set(src['n2']) == set(second)
          and set(src['n12']) == set(first + second) == set(src['n21']), (rcs, sorted(src['n12'])))
    bad = [(k, t) for k in first for t in ('n12', 'n21') if src[t].get(k) != src['n1'].get(k) or mem[t].get(k) != mem['n1'].get(k)]
    bad += [(k, t) for k in second for t in ('n12', 'n21') if src[t].get(k) != src['n2'].get(k) or mem[t].get(k) != mem['n2'].get(k)]
    check('order: every column of a source\'s row and its members are the same whether the other night arrived before, after '
          'or not at all', not bad, bad)
    n12 = src['n12'].get(('46MHz', name('N')), {})
    s12 = src['n12'].get(('50MHz', name('S')), {})
    g2 = src['n2'].get(('50MHz', name('G')), {})
    dl = {t['identity_name']: t['kind'] for t in json.load(open(f'{d}/out_n2/builder_delta.json'))['touched']}
    check('order: the second night\'s detection 36 arcsec from N in the other band and above N\'s S/N enters neither N\'s '
          'other-band match nor its count of sources above (3); nor does N enter S\'s',
          n12.get('other_bands') == '' and n12.get('xm_N') == '3' and s12.get('other_bands') == '', (n12, s12))
    check('order: G, whose multiples-level group gained the new identity R without a detection of its own, is built again '
          '(regrouped) with the group\'s two identities', dl.get(name('G')) == 'regrouped' and dl.get(name('R')) == 'new'
          and g2.get('multiples_n_identities') == '2' and g2.get('multiple') == '1', (dl, g2))
    # the all-nights build of both nights: there the two do see each other
    sf, tf, imf = write_world(d, 'full12', BASE + NIGHT1 + NIGHT2, image_dates=(D1, D2, D3, NT1, NT2))
    rcf, txtf = run(d, b, sha, sf, 'out_f12', tf, imf)
    f = sources(f'{d}/out_f12').get(('46MHz', name('N')), {})
    check('order: an all-nights build of the same rows does match N to that detection (other band 9.6) and counts 4 sources '
          'above - the difference the frozen forms are for', rcf == 0 and f.get('other_bands') == '50MHz:9.6'
          and f.get('xm_N') == '4', (rcf, txtf[-300:], f))


def test_held_sequence():
    """ruling (1) across per-hour deltas, and the order in which two nights arrive. Each night's delta is cumulative (the
    all-nights rows, every night registered so far); the second night's delta holds out what the first night's did not serve
    (EXOPIPE3_FROZEN_HELD, incremental_deep.held_before). Q is new on NT1, seen once and removed there by the sigma-stack
    singleton gate; NT2 sees it again."""
    d = f'{T}/held'
    b, sha, sel, tab, img, rc_r, txt_r = base_builds(d)
    rec = f'{d}/out_r/builder_frozen.json'
    w = {tag: write_world(d, tag, spec) for tag, spec in (('q1', BASE + NIGHT1 + QN1), ('q2', BASE + NIGHT2 + QN2),
                                                          ('q12', BASE + NIGHT1 + QN1 + NIGHT2 + QN2))}

    def delta(tag, out, held=None):
        s_, t_, _i = w[tag]
        rc, txt = run(d, b, sha, s_, out, t_, img, frozen='delta', record=rec,
                      extra=dict(EXOPIPE3_FROZEN_HELD=held) if held else None)
        dr = json.load(open(f'{d}/{out}/builder_delta.json')) if rc == 0 else {}
        return rc, txt, dr, members(f'{d}/{out}'), sources(f'{d}/{out}', 'survivors')
    Q = ('46MHz', name('Q'))
    a1 = delta('q1', 'out_a1')                                              # order A: NT1, then NT1 + NT2
    a2 = delta('q12', 'out_a2', held_file(d, 'held_a.json', 'out_a1'))
    b1 = delta('q2', 'out_b1')                                              # order B: NT2, then NT2 + NT1
    b2 = delta('q12', 'out_b2', held_file(d, 'held_b.json', 'out_b1'))
    nh = delta('q12', 'out_nh')                                             # the cumulative without the first delta's removals
    check('held sequence: the five delta builds ran', rc_r == 0 and [x[0] for x in (a1, a2, b1, b2, nh)] == [0] * 5,
          [x[1][-300:] for x in (a1, a2, b1, b2, nh) if x[0]])
    check('held sequence: NT1\'s delta removes Q1 (seen once, the sigma-stack singleton gate) and names it in builder_removed; '
          'Q has no source there',
          a1[2].get('builder_removed') == {ID['Q1']: 'sigma-stack singleton'} and Q not in a1[3], (a1[2].get('builder_removed'),
                                                                                              a1[3].get(Q)))
    held = {k: v[:4] for k, v in (a2[2].get('held') or {}).items()}
    check('held sequence (ruling (1), an earlier delta\'s removal): NT2\'s cumulative delta does not re-admit Q1 although Q is '
          'now a repeat - Q holds Q2 alone and survives as a repeat; Q1 is named held (removed by the sigma-stack singleton '
          'gate in NT1\'s delta), K1 and H1 held from the all-nights build',
          a2[3].get(Q) == {ID['Q2']} and Q in a2[4] and held.get(ID['Q1']) == ['46MHz', NT1, 'sigma-stack singleton',
                                                                               'per-hour delta out_a1']
          and held.get(ID['K1'], [''] * 4)[3] == 'all-nights build' and held.get(ID['H1'], [''] * 4)[3] == 'all-nights build'
          and a2[2].get('held_file', {}).get('detections') == 1, (a2[3].get(Q), held, a2[2].get('held_file')))
    check('held sequence: the same cumulative without the earlier delta\'s removals would re-admit Q1 (Q holds Q1 and Q2) - '
          'what the held file prevents', nh[3].get(Q) == {ID['Q1'], ID['Q2']}, nh[3].get(Q))
    check('held sequence, order B: NT2 alone serves Q2 (7.5 sigma passes the sigma-stack test), removes nothing; NT1 then '
          'joins it as a repeat and Q holds Q1 and Q2 (Q1 was never removed in this order)',
          b1[2].get('builder_removed') == {} and b1[3].get(Q) == {ID['Q2']} and Q in b1[4]
          and b2[3].get(Q) == {ID['Q1'], ID['Q2']} and Q in b2[4], (b1[2].get('builder_removed'), b1[3].get(Q), b2[3].get(Q)))
    bad = sorted(k for k in set(a2[3]) | set(b2[3]) if k != Q and a2[3].get(k) != b2[3].get(k))
    rows_a, rows_b = sources(f'{d}/out_a2'), sources(f'{d}/out_b2')
    bad += sorted(k for k in set(rows_a) | set(rows_b) if k != Q and rows_a.get(k) != rows_b.get(k))
    check('held sequence, the order of arrival (ruling (2)): the two orders give the same identities (one grouping table), the '
          'same served set and, for every source but Q, the same members and the same row; Q differs only by Q1 - held in '
          'order A, served in order B: the order effect on verdicts that ruling (1) accepts until the periodic audit pass',
          not bad and set(a2[4]) == set(b2[4]) and a2[3].get(Q) ^ b2[3].get(Q, set()) == {ID['Q1']}, bad)


def test_held_sequence_unseen():
    """an identity that no night saw since the newest earlier delta stands as that delta built it: the row of a source the first
    night's build removed (V: a master row, no survivor), the members and the held detections of one it extended (H, K). One seen
    again is held as before."""
    d = f'{T}/unseen'
    b, sha, sel, tab, img, rc_r, txt_r = base_builds(d)
    rec = f'{d}/out_r/builder_frozen.json'

    def delta(tag, spec, held=None):
        s_, t_, _i = write_world(d, tag, spec)
        rc, txt = run(d, b, sha, s_, f'out_{tag}', t_, img, frozen='delta', record=rec,
                      extra=dict(EXOPIPE3_FROZEN_HELD=held) if held else None)
        o = f'{d}/out_{tag}'
        return (rc, txt[-400:]) if rc else (0, '', sources(o), sources(o, 'survivors'), members(o),
                                            json.load(open(f'{o}/builder_delta.json')))
    n1, V = BASE + NIGHT1 + VN1, ('50MHz', name('V'))
    a = delta('u1', n1)
    c = delta('u2', n1 + NIGHT2, held_file(d, 'h2.json', 'out_u1'))
    e = delta('u3', n1 + NIGHT2 + QN1, held_file(d, 'h3.json', 'out_u1', 'out_u2'))
    f = delta('u4', n1 + NIGHT2 + VN2, held_file(d, 'h4.json', 'out_u1', 'out_u2'))
    g = delta('u5', n1 + NIGHT2, held_file(d, 'h5.json', 'out_u1', newest=False))
    if not check('unseen: the all-nights and the five delta builds ran', rc_r == 0 and not any(x[0] for x in (a, c, e, f, g)),
                 [x[:2] for x in (a, c, e, f, g) if x[0]]):
        return
    check('unseen: the first night removes V1 (seen once below 7 sigma): V has a master row and no survivor',
          V in a[2] and V not in a[3] and a[5]['builder_removed'].get(ID['V1']) == FLOOR, (a[5]['builder_removed'], a[2].get(V)))
    keep = [k for k in a[2] if k[1] in {name(x) for x in 'VHKAN'}]
    for what, x in (('a second night', c), ('a third night', e)):
        bad = [(k, a[2][k], x[2].get(k)) for k in keep if a[2][k] != x[2].get(k) or a[4][k] != x[4].get(k) or (k in a[3]) != (k in x[3])]
        check(f'unseen: {what} that saw none of V, H, K, A, N leaves the rows, members and verdicts of all five as they were',
              len(keep) >= 5 and not bad, bad)
        check(f'unseen: ... V1 is named removed again, H1 and K1 held, by the all-nights build ({what})',
              x[5]['builder_removed'].get(ID['V1']) == FLOOR and ID['V1'] not in x[5]['held']
              and [x[5]['held'].get(ID[k], [''] * 4)[3] for k in ('H1', 'K1')] == ['all-nights build'] * 2, x[5]['held'])
    check('unseen: V seen again: V1 is held, by the first night\'s delta, and the source holds V2 alone',
          f[4].get(V) == {ID['V2']} and V in f[3] and f[5]['held'].get(ID['V1'], [''] * 4)[3] == 'per-hour delta out_u1',
          (f[4].get(V), f[5]['held']))
    check('unseen: without the newest earlier delta named, V1 is held and its row gone (what naming it prevents)',
          V not in g[2] and ID['V1'] in g[5]['held'], g[2].get(V))
    q = json.load(open(f'{d}/h2.json'))
    q['newest']['sha1'] = '0' * 40
    json.dump(q, open(f'{d}/h6.json', 'w'))
    x = delta('u6', n1 + NIGHT2, f'{d}/h6.json')
    check('unseen: a newest earlier delta record of another content REFUSES', x[0] == 2 and 'does not read' in x[1], x[:2])


def test_refusals():
    d = f'{T}/refusals'
    b, sha, sel, tab, img, rc_r, txt_r = base_builds(d)
    rec = f'{d}/out_r/builder_frozen.json'
    w = _night_worlds(d)
    s1, t1, _i = w['n1']

    def refuses(what, text, **kw):
        a = dict(sel=s1, out='out_x', table=t1, images=img, frozen='delta', record=rec)
        a.update(kw)
        shutil.rmtree(f'{d}/out_x', ignore_errors=True)
        rc, txt = run(d, b, sha, a.pop('sel'), a.pop('out'), a.pop('table'), a.pop('images'), **a)
        check(f'refusal: {what} REFUSES (exit 2)', rc == 2 and 'REFUSING' in txt and text in txt, (rc, txt[-400:]))
    refuses('a delta build without a record', 'no record of the all-nights build', record=None)
    json.dump(dict(json.load(open(rec)), version=1), open(f'{d}/rec_v1.json', 'w'))
    refuses('a record of another version', 'record version 1', record=f'{d}/rec_v1.json')
    sx, tx, _ix = write_world(d, 'lack', [r for r in BASE + NIGHT1 if r[0] != ID['B1']])
    refuses('an input without a detection of the all-nights build', 'are not in this build\'s input', sel=sx, table=tx)
    refuses('a builder that is not the pinned one for the frozen statistics', 'population-wide quantities', frozen_accepted='0' * 40)
    shutil.rmtree(f'{d}/out_rs', ignore_errors=True)
    rc, txt = run(d, b, sha, sel, 'out_rs', tab, img, frozen='record', frozen_accepted='0' * 40)
    check('record mode with a builder not pinned for the frozen statistics (an older tree\'s, accepted for the grouping): the '
          'all-nights build runs and writes no record', rc == 0 and 'FROZEN-BUILDER record skipped' in txt
          and not os.path.exists(f'{d}/out_rs/builder_frozen.json') and 'GROUPING-BUILDER done' in txt, (rc, txt[-400:]))
    refuses('the record mode with the grouping in pass-through', 'needs the design-B grouping', frozen='record', record=None,
            mode='passthrough')
    refuses('a delta build with a weighted null density (P3_REP_DENSITY_CSV)', 'P3_REP_DENSITY_CSV',
            extra=dict(P3_REP_DENSITY_CSV=f'{d}/selected_base.csv'))
    wcsv(f'{d}/images_other.csv', ['lst', 'scope', 'stokes', 'date'],
         [dict(lst='05h', scope=b_, stokes='I', date=dt) for b_ in ('46MHz', '50MHz') for dt in (D1, D2, D3, NT1)])
    refuses('a delta build on another image table than the all-nights build\'s, before any output (the footprint check)',
            'do not stand for this build: the image table', images='images_other.csv')
    json.dump(dict(json.load(open(rec)), tier='deep'), open(f'{d}/rec_tier.json', 'w'))
    refuses('a record of another tier', "ran for tier 'deep'", record=f'{d}/rec_tier.json')
    json.dump(dict(json.load(open(rec)), repeat_rungs='production'), open(f'{d}/rec_rungs.json', 'w'))
    refuses('a record of other repeat rungs', "with repeat rungs 'production'", record=f'{d}/rec_rungs.json')
    for k in ('builder_removed', 'pins'):
        r_ = json.load(open(rec))
        r_.pop(k)
        json.dump(r_, open(f'{d}/rec_no_{k}.json', 'w'))
        refuses(f'a record without {k} (F12, ruling (1))', 'did not serve (builder_removed) or of its gate inputs (pins)',
                record=f'{d}/rec_no_{k}.json')
    # the gate inputs (pins): the delta build shares the record's, and the threshold is the config's, never a fallback
    for k, v in (('sstack_thr', 8.0), ('thr', 6.5), ('efloor', 25.0), ('size_rule', dict(rule='envelope', md5='x')),
                 ('size_gate_7_8', 'inf')):
        r_ = json.load(open(rec))
        r_['pins'][k] = v
        json.dump(r_, open(f'{d}/rec_pin_{k}.json', 'w'))
        refuses(f'a delta build under another {k} than its record\'s', f'gate input {k}: the record holds',
                record=f'{d}/rec_pin_{k}.json')
        if k == 'size_rule':
            refuses('... and its refusal names the order of the builds',
                    'an all-nights build under the present size limits comes before any single-night build',
                    record=f'{d}/rec_pin_{k}.json')
    r_ = json.load(open(rec))
    r_['pins']['modules']['p3s2_frames'] = '0' * 40
    json.dump(r_, open(f'{d}/rec_pin_mod.json', 'w'))
    refuses('a delta build whose builder gate modules are not the record\'s (sha1)', 'gate input modules',
            record=f'{d}/rec_pin_mod.json')
    refuses('a build whose sigma-stack threshold is not the config\'s (the builder\'s 7.0 against 8.0)',
            "is not the config's 8.0", extra=dict(EXOPIPE3_SSTACK_SOURCE=sstack_config(d, 8.0, 'sit8.py')))
    open(f'{d}/sit_none.py', 'w').write("CONFIG = {'OTHER': 1}\n")
    refuses('a build whose threshold source holds no CONFIG[SIGMA_THRESHOLD] (no silent fallback)',
            "holds no CONFIG['SIGMA_THRESHOLD']", extra=dict(EXOPIPE3_SSTACK_SOURCE=f'{d}/sit_none.py'))
    refuses('a build whose threshold source is unset', 'EXOPIPE3_SSTACK_SOURCE unset', extra=dict(EXOPIPE3_SSTACK_SOURCE=''))
    refuses('a record build whose threshold source is missing', 'unreadable', frozen='record', record=None, sel=sel, table=tab,
            extra=dict(EXOPIPE3_SSTACK_SOURCE=f'{d}/nowhere.py'))
    open(f'{d}/held_bad.json', 'w').write('{"version": 2}')
    refuses('a delta build whose earlier deltas\' held file is not version 1', 'EXOPIPE3_FROZEN_HELD',
            extra=dict(EXOPIPE3_FROZEN_HELD=f'{d}/held_bad.json'))
    refuses('an unknown frozen mode', 'EXOPIPE3_FROZEN_MODE', frozen='bogus', record=None)
    refuses('an unknown touch value', 'EXOPIPE3_FROZEN_TOUCH', touch='some')
    # a Master image: the record names it (path, size, modification time); the delta stands only on the same file
    m = f'{d}/master.fits'
    open(m, 'w').write('x' * 100)
    rc0, _t = run(d, b, sha, sel, 'out_rm', tab, img, frozen='record', extra=dict(STUB_MASTER=m))
    recm = f'{d}/out_rm/builder_frozen.json'
    rc1, txt1 = run(d, b, sha, s1, 'out_dm', t1, img, frozen='delta', record=recm, extra=dict(STUB_MASTER=m))
    check('a delta build with the Master images the record names runs', rc0 == 0 and rc1 == 0, (rc0, rc1, txt1[-300:]))
    ent = json.load(open(recm))['footprint_inputs']['masters'] if rc0 == 0 else {}
    time.sleep(0.01)
    shutil.copyfile(m, f'{m}.copy')
    os.replace(f'{m}.copy', m)                              # a byte-identical copy: a new modification time, the same sha1
    rc2, txt2 = run(d, b, sha, s1, 'out_dm2', t1, img, frozen='delta', record=recm, extra=dict(STUB_MASTER=m))
    check('the record names each Master with its sha1; a byte-identical copy of a Master (another modification time) is no '
          'change and the delta build runs (D-I7 compares the sha1 when only the time moved)',
          rc2 == 0 and all(len(e) == 5 and len(e[4]) == 40 for v in ent.values() for e in v) and any(ent.values())
          and os.stat(m).st_mtime_ns != ent['46MHz'][0][3], (rc2, txt2[-300:], ent))
    open(m, 'w').write('y' * 100)
    refuses('a delta build after a Master image changed its content (same size)', 'do not stand for this build', record=recm,
            extra=dict(STUB_MASTER=m))
    open(m, 'w').write('x' * 101)
    refuses('a delta build after a Master image changed', 'do not stand for this build', record=recm, extra=dict(STUB_MASTER=m))
    env = GS.builder_env(t1, 'sublst')
    envd = GS.builder_env(t1, 'sublst', frozen='delta', frozen_record=rec, frozen_touch='all')
    names = ('EXOPIPE3_FROZEN_MODE', 'EXOPIPE3_FROZEN_RECORD', 'EXOPIPE3_FROZEN_TOUCH', 'EXOPIPE3_FROZEN_BUILDER_SHA1')
    check('builder_env: the four frozen names are always set (empty mode and record when not asked for), so an inherited '
          'value never reaches a build', all(k in env for k in names) and env['EXOPIPE3_FROZEN_MODE'] == ''
          and env['EXOPIPE3_FROZEN_RECORD'] == '' and envd['EXOPIPE3_FROZEN_MODE'] == 'delta'
          and envd['EXOPIPE3_FROZEN_RECORD'] == os.path.abspath(rec) and envd['EXOPIPE3_FROZEN_TOUCH'] == 'all'
          and env['EXOPIPE3_FROZEN_BUILDER_SHA1'], (env, envd))
    for what, kw in (('delta without a record', dict(frozen='delta')), ('a record without delta', dict(frozen='record', frozen_record=rec)),
                     ('an unknown mode', dict(frozen='bogus'))):
        try:
            GS.builder_env(t1, 'sublst', **kw)
            got = 'no refusal'
        except GS.StageRefusal as e:
            got = str(e)
        check(f'builder_env: {what} REFUSES', 'REFUSING' in got, got)


def test_unloaded_gate_modules():
    """the sandbox check of 2026-12-17 (10h 2026-12-12, 17h V_sb: a delta build with no row refused 'gate input
    modules'): the builder imports exopipe.phase3.pb_apply inside pb_at, which only a row calls, so the all-nights build
    pinned its sha1 and a delta without rows had None. A gate module the record pins and this build did not load is
    equal when the file the build's own path resolves for it has the recorded sha1 (named in builder_delta.json);
    otherwise it refuses."""
    bg = _bg()
    # module_pins_differ on its own, with a stand-in resolver: the six cases and other module names
    files = {'a': ('1' * 40, '/x/a.py'), 'b': ('2' * 40, '/x/b.py'), 'c': (None, 'no module of that name on its path')}
    asked = []

    def res(n):
        asked.append(n)
        return files[n]
    one, nine = '1' * 40, '9' * 40
    for what, want, got, n_bad, resolved, text in (
            ('None in the record and in the build: equal, nothing resolved', dict(a=None), dict(a=None), 0, {}, ''),
            ('the same sha1 loaded: equal, nothing resolved', dict(a=one), dict(a=one), 0, {}, ''),
            ('unloaded, its file the recorded sha1: equal and listed', dict(a=one), dict(a=None), 0, {'a': one}, ''),
            ('unloaded, its file another sha1: refused', dict(a=nine), dict(a=None), 1, {},
             'resolves /x/a.py with sha1'),
            ('unloaded and unresolvable: refused', dict(c='3' * 40), dict(c=None), 1, {}, 'resolves no file'),
            ('loaded, the record None: refused', dict(a=None), dict(a=one), 1, {}, 'the record holds None, this build'),
            ('loaded, another sha1: refused', dict(a=nine), dict(a=one), 1, {}, "this build '1111"),
            ('other module names: refused', dict(a=None), dict(a=None, b=None), 1, {},
             "the record names ['a'], this build"),
            ('no modules in the record: refused', None, dict(a=None), 1, {}, 'the record names [], this build')):
        del asked[:]
        bad, got_res = bg.module_pins_differ(want, got, resolve=res)
        loaded_case = what.startswith(('None', 'the same', 'loaded', 'other', 'no modules'))
        check(f'module_pins_differ: {what}', len(bad) == n_bad and got_res == resolved and all(text in x for x in bad)
              and all(x.startswith('gate input modules') for x in bad) and (not asked if loaded_case else bool(asked)),
              (bad, got_res, asked))
    # the resolver: the file the present path would load, without importing it (a top-level name and a dotted one)
    d = f'{T}/resolve'
    os.makedirs(f'{d}/pkg_gm', exist_ok=True)
    open(f'{d}/gm_top_x.py', 'w').write('LOADED = 1\n')
    open(f'{d}/pkg_gm/__init__.py', 'w').write('')
    open(f'{d}/pkg_gm/gm_sub_x.py', 'w').write('LOADED = 2\n')
    sys.path.insert(0, d)
    try:
        r_top, r_sub = bg.resolved_module_sha1('gm_top_x'), bg.resolved_module_sha1('pkg_gm.gm_sub_x')
        r_none, r_pkg = bg.resolved_module_sha1('gm_no_such_x'), bg.resolved_module_sha1('pkg_gm.gm_no_such_x')
        r_par = bg.resolved_module_sha1('no_such_pkg_x.gm_sub_x')
    finally:
        sys.path.remove(d)
    check('resolved_module_sha1: a top-level and a dotted name resolve to their file\'s sha1 on the present path, '
          'neither module imported; a missing name, submodule or parent package resolves to no file',
          r_top == (bg._sha1_file(f'{d}/gm_top_x.py'), f'{d}/gm_top_x.py')
          and r_sub == (bg._sha1_file(f'{d}/pkg_gm/gm_sub_x.py'), f'{d}/pkg_gm/gm_sub_x.py')
          and 'gm_top_x' not in sys.modules and 'pkg_gm.gm_sub_x' not in sys.modules
          and r_none[0] is None and r_pkg[0] is None and r_par[0] is None and 'ModuleNotFoundError' in r_par[1],
          (r_top, r_sub, r_none, r_pkg, r_par))

    # end to end: the stub builder loads no gate module; its directory is first on its path
    d = f'{T}/unloaded'
    b, sha, sel, tab, img, rc_r, txt_r = base_builds(d)
    rec = f'{d}/out_r/builder_frozen.json'
    s1, t1, _i = _night_worlds(d)['n1']
    base = json.load(open(rec)) if rc_r == 0 else {}
    check('unloaded: the stub\'s record pins no gate module (each None)',
          rc_r == 0 and len(base['pins']['modules']) == 11 and set(base['pins']['modules'].values()) == {None},
          (rc_r, txt_r[-300:]))
    af = f'{d}/astrom_frame.py'
    open(af, 'w').write('# a gate module the delta build does not load\n')

    def delta(tag, **mods):
        r_ = json.load(open(rec))
        r_['pins']['modules'].update(mods)
        json.dump(r_, open(f'{d}/rec_{tag}.json', 'w'))
        shutil.rmtree(f'{d}/out_{tag}', ignore_errors=True)
        rc, txt = run(d, b, sha, s1, f'out_{tag}', t1, img, frozen='delta', record=f'{d}/rec_{tag}.json')
        p = f'{d}/out_{tag}/builder_delta.json'
        return rc, txt, (json.load(open(p)) if rc == 0 and os.path.exists(p) else {})
    rc, txt, dl = delta('same', astrom_frame=bg._sha1_file(af))
    check('unloaded and the file on the build\'s path has the recorded sha1: the delta build runs; builder_delta.json '
          'lists it in modules_resolved_unloaded and keeps this build\'s pins (None)',
          rc == 0 and dl.get('modules_resolved_unloaded') == {'astrom_frame': bg._sha1_file(af)}
          and dl['pins']['modules']['astrom_frame'] is None and 'resolved on its path' in txt, (rc, txt[-500:], dl))
    rc, txt, dl = delta('plain')
    check('a delta build whose record and build both have None: modules_resolved_unloaded is empty', rc == 0
          and dl.get('modules_resolved_unloaded') == {} and 'resolved on its path' not in txt, (rc, txt[-300:]))
    rc, txt, _dl = delta('other', astrom_frame='0' * 40)
    check('unloaded and its file has another sha1: REFUSES', rc == 2 and 'gate input modules: astrom_frame' in txt
          and f'resolves {af} with sha1' in txt and not os.path.exists(f'{d}/out_other/builder_delta.json'),
          (rc, txt[-400:]))
    rc, txt, _dl = delta('nofile', **{'exopipe.phase3.pb_apply': bg._sha1_file(af)})
    check('unloaded and unresolvable on the build\'s path (no exopipe package there): REFUSES',
          rc == 2 and 'gate input modules: exopipe.phase3.pb_apply' in txt and 'resolves no file' in txt,
          (rc, txt[-400:]))
    rc, txt, _dl = delta('nomod', sublst_pertie=bg._sha1_file(af))
    check('unloaded and no file of that name on the build\'s path: REFUSES', rc == 2
          and 'gate input modules: sublst_pertie' in txt and 'resolves no file' in txt, (rc, txt[-400:]))

    # end to end, a builder that loads a gate module (the stub with one import appended)
    d = f'{T}/loaded'
    b, _sha = setup(d)
    open(b, 'a').write('\nimport astrom_frame as _AF_TEST  # noqa: E402,F401 - a gate module this build loads\n')
    sha = bg.normalized_sha1(b, open(b).read())
    af = f'{d}/astrom_frame.py'
    open(af, 'w').write('# a gate module the build loads\n')
    sel, tab, img = write_world(d, 'base', BASE)
    rc_r, txt_r = run(d, b, sha, sel, 'out_r', tab, img, frozen='record')
    rec = f'{d}/out_r/builder_frozen.json'
    s1, t1, _i = _night_worlds(d)['n1']
    pinned = json.load(open(rec))['pins']['modules'] if rc_r == 0 else {}
    check('loaded: the record pins the loaded module\'s sha1',
          rc_r == 0 and pinned.get('astrom_frame') == bg._sha1_file(af), (rc_r, txt_r[-300:], pinned))
    rc, txt = run(d, b, sha, s1, 'out_d', t1, img, frozen='delta', record=rec)
    dl = json.load(open(f'{d}/out_d/builder_delta.json')) if rc == 0 else {}
    check('loaded and the same sha1: the delta build runs, nothing resolved', rc == 0
          and dl.get('modules_resolved_unloaded') == {} and dl['pins']['modules']['astrom_frame'] == bg._sha1_file(af),
          (rc, txt[-300:]))
    r_ = json.load(open(rec))
    r_['pins']['modules']['astrom_frame'] = None
    json.dump(r_, open(f'{d}/rec_none.json', 'w'))
    rc, txt = run(d, b, sha, s1, 'out_n', t1, img, frozen='delta', record=f'{d}/rec_none.json')
    check('loaded, the record None: REFUSES',
          rc == 2 and 'gate input modules: astrom_frame: the record holds None, this build' in txt, (rc, txt[-400:]))
    open(af, 'a').write('# changed\n')
    rc, txt = run(d, b, sha, s1, 'out_c', t1, img, frozen='delta', record=rec)
    check('loaded and another sha1: REFUSES', rc == 2 and 'gate input modules: astrom_frame: the record holds '
          f'{pinned.get("astrom_frame")!r}, this build {bg._sha1_file(af)!r}' in txt, (rc, txt[-400:]))


def test_night_dirs():
    d = f'{T}/night_dirs'
    shutil.rmtree(d, ignore_errors=True)
    mc = ['cand_id', 'lst', 'stokes', 'snr']
    CA, CB, CN1, CN2 = (f'I_05h_{D1}T03_46MHz_901', f'I_06h_{D1}T03_46MHz_902', f'I_05h_{NT1}T03_46MHz_903',
                        f'I_05h_{NT2}T03_46MHz_904')         # production-form: each names its deep-omission cell
    pc = ['cand_id', 'sys_arcmin']
    wcsv(f'{d}/run05/master_catalog.csv', mc, [dict(cand_id=CA, lst='05h', stokes='I', snr='8')])
    wcsv(f'{d}/run05/pertie_detections.csv', pc, [dict(cand_id=CA, sys_arcmin='0.5')])
    wcsv(f'{d}/run06/master_catalog.csv', mc, [dict(cand_id=CB, lst='06h', stokes='I', snr='9')])
    wcsv(f'{d}/run06/pertie_detections.csv', pc, [dict(cand_id=CB, sys_arcmin='0.4')])
    for i, (cid, extra) in enumerate(((CN1, []), (CN2, [dict(cand_id=CN1, lst='05h', stokes='I', snr='7')]))):
        wcsv(f'{d}/night{i + 1}/master_catalog.csv', mc, extra + [dict(cand_id=cid, lst='05h', stokes='I', snr='7')])
        wcsv(f'{d}/night{i + 1}/pertie/pertie_detections.csv', pc, [dict(cand_id=cid, sys_arcmin='0.3')])
    runs = {'05h': f'{d}/run05', '06h': f'{d}/run06'}
    om = GS.omission_of(omission_table(d, cells={_bg().cell_of(c): 1 for c in (CA, CB, CN1, CN2)})[0])   # no OMIT key: kept
    m, p, _r = GS.assemble_tenmin_input(['05h', '06h'], f'{d}/out', lst_dirs=runs,
                                        night_dirs=[('05h', f'{d}/night1'), ('05h', f'{d}/night2')], omission=om)
    check('night directories: each night\'s rows follow its LST\'s run in the order given, before the next LST; a row a later '
          'night repeats with the same content is kept once',
          [r['cand_id'] for r in rcsv(m)[1]] == [CA, CN1, CN2, CB]
          and [r['cand_id'] for r in rcsv(p)[1]] == [CA, CN1, CN2, CB], (rcsv(m)[1], rcsv(p)[1]))
    wcsv(f'{d}/night3/master_catalog.csv', mc, [dict(cand_id=CA, lst='05h', stokes='I', snr='8.5')])
    wcsv(f'{d}/night3/pertie/pertie_detections.csv', pc, [dict(cand_id=CA, sys_arcmin='0.5')])
    for what, lsts, nd in (('a night row with the cand_id of a run row and another content', ['05h', '06h'], [('05h', f'{d}/night3')]),
                           ('a night directory of an LST outside --lsts', ['06h'], [('05h', f'{d}/night1')]),
                           ('a night directory named twice', ['05h', '06h'], [('05h', f'{d}/night1'), ('05h', f'{d}/night1')]),
                           ('a night directory without a catalog', ['05h', '06h'], [('05h', f'{d}/nowhere')])):
        try:
            GS.assemble_tenmin_input(lsts, f'{d}/out2', lst_dirs={k: v for k, v in runs.items() if k in lsts}, night_dirs=nd,
                                     omission=om)
            got = 'assembled'
        except GS.StageRefusal as e:
            got = str(e)
        check(f'night directories: {what} REFUSES', 'REFUSING' in got or 'night directory' in got, got)


def test_omission():
    bg = _bg()
    d = f'{T}/omission'
    b, sha = setup(d)
    spec = parseable(BASE)
    omit = {('46MHz', D3), ('50MHz', D1)}                       # B1 and G1: the two OMIT cells' detections
    gone = sorted(r[0] for r in spec if (r[1], r[2]) in omit)
    sel_k, tab, img = write_world(d, 'kept', [r for r in spec if (r[1], r[2]) not in omit])   # the grouping holds no OMIT row
    sel_f = write_world(d, 'full', spec)[0]                   # the selection: every row
    orows = [dict(lst='05h', band=bd, night=nt, stokes='I', gates='beam', verdict='OMIT' if (bd, nt) in omit else 'KEEP',
                  reason='test') for bd in ('46MHz', '50MHz') for nt in (D1, D2, D3)]
    op, osha, csha = omission_table(d, orows, 'omit_table.csv')
    dcols = ['cand_id', 'lst', 'band', 'stokes', 'date', 'snr', 'builder_outdir', 'leakveto', 'band_built', 'sstack_gate',
             'sstack', 'sstack_thr_snr', 'sstack_verdict', 'source_id', 'rank', 'builder_outcome']

    def detrec(name):                          # the builder's part as the live builder leaves it (the stub writes none)
        p = f'{d}/{name}'
        wcsv(p, dcols, [dict(cand_id=c, builder_outcome='survivor') for c in ('x1', 'x2')])
        return p

    om = dict(EXOPIPE3_GROUPING_OMISSION=op, EXOPIPE3_GROUPING_OMISSION_SHA256=osha, EXOPIPE3_GROUPING_OMISSION_CELLS_SHA256=csha)
    rc_a, txt_a = run(d, b, sha, sel_k, 'out_a', tab, img, frozen='record')
    part = detrec('detrec_b.csv')
    rc_b, txt_b = run(d, b, sha, sel_f, 'out_b', tab, img, frozen='record', extra=dict(om, P3_DETREC_BUILDER_OUT=part))
    rec = json.load(open(f'{d}/out_b/builder_frozen.json')) if rc_b == 0 else {}
    inp = f'{d}/{bg.OMISSION_INPUTS}/out_b.csv'
    _c, drows = rcsv(part)
    check('omission: a build whose input holds the OMIT cells\' rows drops them instead of refusing - every catalog table '
          'equals the build of the kept rows', rc_a == 0 and rc_b == 0 and tables(f'{d}/out_a') == tables(f'{d}/out_b'),
          (rc_a, txt_a[-300:], rc_b, txt_b[-400:]))
    check('omission: the builder read the kept rows (builder_inputs/<out>.csv, 8 of 10), the frozen record names that file '
          '(the file read, its sha256) and the selection, the table and its coverage record (path, sha256) and the two dropped '
          'detections',
          os.path.exists(inp) and sorted(r['cand_id'] for r in rcsv(inp)[1]) == sorted(r[0] for r in spec if r[0] not in gone)
          and rec['inputs']['selected']['path'] == inp and rec['inputs']['selected']['sha256'] == sha256(inp)
          and rec['inputs']['selection'] == dict(path=f'{d}/{sel_f}', sha256=sha256(f'{d}/{sel_f}'))
          and (rec.get('omission') or {}).get('sha256') == osha and rec['omission'].get('path') == op
          and rec['omission'].get('cells_sha256') == csha
          and rec['omission'].get('dropped') == 2 and rec['omission'].get('dropped_cand_ids') == gone
          and rec.get('version') == bg.FROZEN_VERSION, rec.get('omission'))
    check('omission: the per-detection record gets one row per dropped detection with the omission outcome (after the '
          'builder\'s rows), and the log says so',
          [r['cand_id'] for r in drows[:2]] == ['x1', 'x2'] and sorted(r['cand_id'] for r in drows[2:]) == gone
          and [r['builder_outcome'] for r in drows[2:]] == [bg.OMIT_OUTCOME] * 2
          and all(r['leakveto'] == 'not-reached' and r['builder_outdir'] == 'out_b' for r in drows[2:])
          and 'DETREC-BUILDER deep omission: 2 dropped detection(s)' in txt_b,
          (['|'.join((r['cand_id'], r['builder_outcome'], r['leakveto'], r['builder_outdir'])) for r in drows], txt_b[-300:]))
    rc, txt = run(d, b, sha, sel_f, 'out_c', tab, img, frozen='record')          # a table without these OMIT keys
    check('omission: the same input under a table without those OMIT keys REFUSES (the rows are not in the grouping)',
          rc == 2 and 'REFUSING' in txt and 'not in the grouping table' in txt, (rc, txt[-300:]))
    bad = f'{d}/changed.csv'
    shutil.copy(op, bad)
    with open(bad, 'a') as f:
        f.write('05h,50MHz,2030-01-02,I,beam,OMIT,changed after the grouping recorded it\n')
    for what, text, ext in (('a missing table', 'missing or unreadable', dict(om, EXOPIPE3_GROUPING_OMISSION=f'{d}/nowhere.csv')),
                            ('an unset table', 'unset', dict(EXOPIPE3_GROUPING_OMISSION='', EXOPIPE3_GROUPING_OMISSION_SHA256='')),
                            ('a table changed since the grouping recorded it', 'was recorded - it changed since',
                             dict(om, EXOPIPE3_GROUPING_OMISSION=bad))):
        rc, txt = run(d, b, sha, sel_f, 'out_x', tab, img, frozen='record', extra=ext)
        check(f'omission: {what} REFUSES (exit 2), never "no omission"', rc == 2 and 'REFUSING' in txt and text in txt,
              (rc, txt[-300:]))
    rc, txt = run(d, b, sha, sel_f, 'out_x', tab, img, frozen='record',
                  extra=dict(om, EXOPIPE3_GROUPING_MODE='passthrough'))
    check('omission: a table named outside design B REFUSES', rc == 2 and 'only under design B' in txt, (rc, txt[-300:]))
    recp = f'{d}/out_b/builder_frozen.json'
    nsha = hashlib.sha256(open(bad, 'rb').read()).hexdigest()
    _p, ncsha = bg.write_cells(bad, FIXTURE_CELLS)
    rc, txt = run(d, b, sha, sel_f, 'out_d', tab, img, frozen='delta', record=recp, touch='all',
                  extra=dict(EXOPIPE3_GROUPING_OMISSION=bad, EXOPIPE3_GROUPING_OMISSION_SHA256=nsha,
                             EXOPIPE3_GROUPING_OMISSION_CELLS_SHA256=ncsha))
    check('omission: a delta build under a table whose added row decides a cell of its all-nights record\'s table (an '
          'earlier verdict changed: not an append) REFUSES',
          rc == 2 and 'REFUSING' in txt and 'the all-nights build dropped the OMIT cells' in txt
          and 'missing or changed' in txt and '05h/50MHz/2030-01-02/I' in txt, (rc, txt[-300:]))
    for name, edit, ok in (('appended', lambda t: t, True),                       # a new night's row, the earlier rows kept
                           ('rewritten', lambda t: t.replace(b',test', b',rewritten', 1), False)):  # an earlier row rewritten
        other = f'{d}/{name}.csv'
        with open(op, 'rb') as f, open(other, 'wb') as g:                         # bytes: the table's own line ends kept
            g.write(edit(f.read()) + b'05h,50MHz,2031-01-01,I,beam,OMIT,a night appended\r\n')
        rsha = hashlib.sha256(open(other, 'rb').read()).hexdigest()
        _p, rcsha = bg.write_cells(other, {**FIXTURE_CELLS, ('05h', '46MHz', '2031-01-01', 'V'): 2})
        rc, txt = run(d, b, sha, sel_f, f'out_{name}', tab, img, frozen='delta', record=recp, touch='all',
                      extra=dict(EXOPIPE3_GROUPING_OMISSION=other, EXOPIPE3_GROUPING_OMISSION_SHA256=rsha,
                                 EXOPIPE3_GROUPING_OMISSION_CELLS_SHA256=rcsha))
        if ok:
            check('omission: a delta build under an APPEND to its all-nights record\'s table (an appended night\'s verdicts: '
                  'that table a byte prefix, its cells unchanged, the new rows deciding new cells only) runs and drops the '
                  'same rows (I-G8)', rc == 0 and sorted(sources(f'{d}/out_{name}')) == sorted(sources(f'{d}/out_b')),
                  (rc, txt[-400:]))
        else:
            check('omission: a delta build under a table that neither is its all-nights record\'s nor appends to it (an '
                  'earlier row rewritten) REFUSES', rc == 2 and 'REFUSING' in txt and 'does not begin with the recorded table'
                  in txt, (rc, txt[-300:]))
    rc, txt = run(d, b, sha, sel_f, 'out_e', tab, img, frozen='delta', record=recp, touch='all', extra=om)
    check('omission: the delta build under its record\'s table runs and drops the same rows', rc == 0
          and os.path.exists(f'{d}/{bg.OMISSION_INPUTS}/out_e.csv') and sorted(sources(f'{d}/out_e')) == sorted(sources(f'{d}/out_b')),
          (rc, txt[-400:]))
    # FAIL CLOSED (finding 2): a row of a cell the table does not decide (not in its coverage record) REFUSES, the cell named
    miss = ('05h', '46MHz', D2, 'I')
    up, usha, ucsha = omission_table(d, [r for r in orows if (r['band'], r['night']) != miss[1:3]], 'uncovered.csv',
                                     cells={k: v for k, v in FIXTURE_CELLS.items() if k != miss})
    rc, txt = run(d, b, sha, sel_f, 'out_u', tab, img, frozen='record',
                  extra=dict(EXOPIPE3_GROUPING_OMISSION=up, EXOPIPE3_GROUPING_OMISSION_SHA256=usha,
                             EXOPIPE3_GROUPING_OMISSION_CELLS_SHA256=ucsha))
    check('omission: a selected row of a cell the table does not decide REFUSES (never kept), naming the cell and its night',
          rc == 2 and 'REFUSING' in txt and '05h/46MHz/2030-01-02/I' in txt and 'have no verdict' in txt
          and not os.path.exists(f'{d}/out_u/builder_frozen.json'), (rc, txt[-500:]))
    # a decision row removed from the table after the omit stage: the coverage record names the cell
    cut = f'{d}/cut.csv'
    _h, crows = rcsv(op)
    wcsv(cut, OMISSION_COLS, [r for r in crows if not (r['band'] == '46MHz' and r['night'] == D3)])
    shutil.copy(bg.cells_path(op), bg.cells_path(cut))
    try:
        bg.Omission(cut)
        got = 'read'
    except bg.Refused as e:
        got = str(e)
    check('omission: a table with one cell\'s decision row removed after the omit stage REFUSES, naming that cell',
          'REFUSING' in got and '05h/46MHz/2030-01-03/I: record OMIT, table none' in got, got)
    # the earlier builder_inputs copy goes, and the record names the file actually read (finding 6)
    rc1, txt1 = run(d, b, sha, sel_f, 'out_s', tab, img, frozen='record', extra=om)
    had = os.path.exists(f'{d}/{bg.OMISSION_INPUTS}/out_s.csv')
    rc2, txt2 = run(d, b, sha, sel_k, 'out_s', tab, img, frozen='record', extra=om)       # nothing of sel_k is in an OMIT cell
    rec2 = json.load(open(f'{d}/out_s/builder_frozen.json')) if rc2 == 0 else {}
    check('omission: a build that drops nothing removes the earlier builder_inputs copy of its output and its record names the '
          'selection it read with that file\'s sha256',
          rc1 == 0 and had and rc2 == 0 and not os.path.exists(f'{d}/{bg.OMISSION_INPUTS}/out_s.csv')
          and rec2['inputs']['selected']['path'] == f'{d}/{sel_k}' and rec2['inputs']['selected']['sha256'] == sha256(f'{d}/{sel_k}')
          and rec2['inputs']['selection'] is None and rec2['omission']['dropped'] == 0,
          (rc1, rc2, txt2[-300:], rec2.get('inputs', {}).get('selected')))
    # every selected row in an OMIT cell: the runner refuses (the stage builds nothing for such a key, tier_sublst)
    only = write_world(d, 'only', [r for r in spec if (r[1], r[2]) in omit])[0]
    rc, txt = run(d, b, sha, only, 'out_o', tab, img, frozen='record', extra=om)
    check('omission: a selection whose every row is in an OMIT cell REFUSES in the runner (nothing to build)',
          rc == 2 and 'all 2 selected rows are in OMIT cells' in txt and not os.path.exists(f'{d}/out_o/builder_frozen.json'),
          (rc, txt[-300:]))


ORDER = ['test_patches', 'test_modes', 'test_removed_before_builder', 'test_night', 'test_order', 'test_held_sequence', 'test_held_sequence_unseen',
         'test_refusals', 'test_unloaded_gate_modules', 'test_night_dirs', 'test_omission']


def main(names):
    t0 = time.time()
    shutil.rmtree(T, ignore_errors=True)
    os.makedirs(T)
    try:
        for n in names or ORDER:
            t = time.time()
            try:
                globals()[n]()
            except Exception as e:              # noqa: BLE001 - a crash is a failure of that test
                import traceback
                traceback.print_exc()
                check(f'{n} crashed: {type(e).__name__}: {e}', False)
            print(f'  ({n}: {time.time() - t:.1f} s)', flush=True)
    finally:
        shutil.rmtree(T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed in {time.time() - t0:.0f} s'
          + (f'; FAILED: {FAILS}' if FAILS else ''))
    return 1 if FAILS else 0


if __name__ == '__main__':
    os.chdir(REPO)
    sys.exit(main(sys.argv[1:]))
