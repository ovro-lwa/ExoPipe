"""The complete-parent table filter's elevation BAND KEY clamp and its recorded NOISE values (lib/catalog/wraps/
complete_parent_clamp.py; clv15 fix_ledger AMEND-20261222-ELEVATION-CONVENTIONS-A5-TENMIN-CONFORM-BRIGHT-SOURCE-TABLE-BAND-KEY-
CLAMPED; the noise values: the refactor chat 2026-12-22, one table and one noise value in the conformance and on the filter).

Production's tenmin_complete_parent.py re-judges the conformance's rows by the table step it exec's from p3s2_conform.py, and
takes each row's margin from TI_FN. The runner gives both the conformance's clamp: a formula elevation in [23.5, 25.0) deg
takes the el25-35 table, below 23.5 deg refuses, every other row is unchanged. Its noise per (LST, band, Stokes) is the one the
catalog's conformance was judged by (conform_table_noise.csv), not the median of the rows it reads.

Data-free: a stand-in script holding the five patched texts verbatim, the stand-in conformance module and parent_curve_table of
tests/test_catalog_conform_noise.py.
  test_patch      each text exactly once and the census, or the runner refuses; production's own script (where this node has
                  it) patches, and its table segment holds the 10-minute table call once
  test_segment    the table segment takes the noise patch and the band-key patch, each once, inside a module that passes the
                  conformance runner's census; the margins' key; the done line refuses a run that ended without its clamped
                  calls or its five noise look-ups
  test_noise      the modes: recorded values (every key of the record) or, with no record, the rows' own medians; no mode,
                  another mode, no record, no or another md5, a missing key, a key without a finite value, a value that is no
                  positive number and a look-up over other rows refuse
  test_runner     24.5 deg: verdicts and margins on el25-35, the elevation column stays 24.50; 25.0 / 40 deg and NaN
                  unchanged; without a row below 25 deg the output equals the unpatched script's, byte for byte; 23.49 deg
                  refuses; no clamp env, a malformed one, another cadence or no elevation bands refuse; the files unchanged
  test_runner_noise  with the rows' own medians on record the output equals the unpatched script's, byte for byte; with other
                  recorded values the verdicts, notes and margins are those of the recorded values and only their keys' rows
                  change; the refusals of test_noise end with exit 2 and write no row
  test_stage      tier_sublst's table filter calls the runner with the script first and the clamp env from config, records
                  its hash and its done line; no done line (or the start line alone) refuses; a refusal carries its line
  test_stage_noise  the stage hands the runner the record this catalog's finished conformance left, with its md5, and records
                  both; no record, a record changed since, a conformance not done, another md5 than the unit's pin or than the
                  conformance recorded refuse before any call and before complete_parent/ is cleared; a runner that names no or
                  another record refuses; with the noise record off the rows' own medians, said so
Run: python3 tests/test_complete_parent_clamp.py, or pytest."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

import test_catalog_conform_noise as B                                           # noqa: E402
from exopipe.phase3.core import record                                           # noqa: E402
from exopipe.phase3.lib.catalog import tier_sublst as CS                         # noqa: E402
from exopipe.phase3.lib.catalog.wraps import complete_parent_clamp as W          # noqa: E402
from exopipe.phase3.lib.catalog.wraps import conform_noise as CN                 # noqa: E402

PROD = '/lustre/gh/main/exopipe_ops/tenmin_complete_parent.py'                    # production's script, where this node has it
WRAP = CS.complete_parent_runner()
A5 = 'AMEND-20261222-ELEVATION-CONVENTIONS-A5'
CLAMP = '23.5,25.0'
TMP = tempfile.mkdtemp(prefix='test_complete_parent_clamp_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)

# the script: production's loop structure, its five patched texts verbatim; the parents, Masters and catalog are stand-ins
SCRIPT = '''#!/usr/bin/env python3
import collections, csv, math, os, re, sys
import numpy as np
LST, CD, OUT = sys.argv[1:4]
OPS = os.path.dirname(os.path.abspath(__file__))
import pct_standin as T
from ti_standin import TI_FN
KS = [5.0, 8.0, 10.0]
src = open(f'{OPS}/p3s2_conform.py').read()
a = src.index('# PER-STOKES, PER-BAND TABLE R(S)'); b = src.index('# PULSAR-SOURCE CONSISTENCY'); c = src.index('n_day = n_dayq = n_dayx = 0')
SEG_TABLE, SEG_PSR = compile(src[a:b], 'p3s2_conform.py[table+daytime]', 'exec'), compile(src[b:c], 'p3s2_conform.py[pulsar]', 'exec')
raw = list(csv.DictReader(open(f'{CD}/rows.csv')))
conf = {r['cand_id']: r for r in raw if r['kept'] == '1'}
SH = OUT; SUB = {}; is_excluded = _is_excl = lambda *k: False; _EXCL = None
def f(x):
    try: return float(x)
    except Exception: return np.nan
def _orig_parents(lst, band): return [0]
AUG = {k: collections.defaultdict(lambda: [0, 1]) for k in KS}
def conform_verdicts(override):
    ns = dict(raw=raw, U=SH, f=f, np=np, os=os, sys=sys, csv=csv, collections=collections, math=math, _re=re, TABLE_MODE='singles',
              SUB=SUB, bclass=lambda b: SUB.get(b.replace('MHz', ''), b), is_excluded=is_excluded, _EXCL=_EXCL, _is_excl=_is_excl)
    exec(SEG_TABLE, ns)
    return dict(ns['_TROWS'])
V = {'orig': conform_verdicts({})}
for k in KS:
    V[k] = conform_verdicts(AUG[k])
RMS = collections.defaultdict(list)
for r in raw:
    try: RMS[(r['lst'], r['band'], r['stokes'])].append(abs(f(r['peak_jy'])) / abs(f(r['global_snr'])))
    except Exception: pass
RMS = {k_: float(np.nanmedian(v)) for k_, v in RMS.items()}
grp = collections.defaultdict(list)
for i, r in enumerate(raw):
    if r['cand_id'] in conf: grp[(r['band'], r['stokes'], r['date'])].append(i)
out = open(f'{OUT}/complete_parent_rows.csv', 'w')
for (band, st, key), ii in sorted(grp.items()):
    ra = np.array([f(raw[i]['ra']) for i in ii]); de = np.array([f(raw[i]['dec']) for i in ii])
    el = np.array([f(raw[i]['el']) for i in ii]); frms = RMS.get((LST, band, st), 0.0); bdeg = 0.5; pc = None
    m0 = TI_FN(T, st, band, _orig_parents(LST, band), frms, bdeg, ra, de, elev=el, phase_centre=pc)
    m5 = TI_FN(T, st, band, AUG[5.0][band], frms, bdeg, ra, de, elev=el, phase_centre=pc)
    for j, i in enumerate(ii):
        out.write('|'.join([raw[i]['cand_id'], '%.2f' % el[j]] + [V[k][i][1] + (' cut' if V[k][i][0] else ' kept') for k in V] + [m0[j], m5[j]]) + chr(10))
out.close()
print('DONE', LST, len(conf), 'conformant rows', flush=True)
'''
# TI_FN's stand-in: the elevation chooses the band label and nothing else (production's use)
TI_STANDIN = '''def TI_FN(pct, stokes, band, par, rms, beam, ra, dec, elev=None, phase_centre=None):
    out = []
    for e in elev:
        lab = [f'el{lo:g}-{hi:g}' for lo, hi in pct.ELEV_BANDS if lo <= e < hi]
        out.append(f'{lab[0] if lab else "all-elevation"} margin of {len(par)} noise {rms!r}')
    return out
'''
# the bright-parent table's stand-in, with the noise in the verdict (production's: the parent's flux / noise chooses the row of
# the table, so another noise value is another verdict) and in the note: a 99 Jy parent cuts at 450 times the noise or more
PCT = B.PCT_STANDIN
for _old, _new in (("return np.ones(len(ra), bool), [", "return np.full(len(ra), 99.0 / frame_rms_jy >= 450.0), ["),
                   ("elev {e!r} metric", "elev {e!r} noise {frame_rms_jy!r} metric")):
    assert PCT.count(_old) == 1, (_old, PCT.count(_old))
    PCT = PCT.replace(_old, _new)
# the conformance module: the stand-in of tests/test_catalog_conform_noise.py with production's three section markers
CONFORM = B.STANDIN
for _old, _new in (('_PAR, _BEAM, _RMS = {}, {}, {}\n', '# PER-STOKES, PER-BAND TABLE R(S)\n_PAR, _BEAM, _RMS = {}, {}, {}\n'),
                   ('# the pulsar step, its lines as production', '# PULSAR-SOURCE CONSISTENCY\n# the pulsar step, its lines as production'),
                   ('_out = []\n', 'n_day = n_dayq = n_dayx = 0\n_out = []\n')):
    assert CONFORM.count(_old) == 1, (_old, CONFORM.count(_old))
    CONFORM = CONFORM.replace(_old, _new)
SECTION = CONFORM.index('# PER-STOKES, PER-BAND TABLE R(S)'), CONFORM.index('# PULSAR-SOURCE CONSISTENCY')
SECOND_CALL = "\n_x = _PCT.removals('I')\n"            # another version of the module: a table call the patches do not know

COLS = ['cand_id', 'lst', 'band', 'stokes', 'date', 'peak_jy', 'global_snr', 'ra', 'dec', 'el', 'kept']
HIGH = [('h1', '41MHz', 'I', '2025-01-01T00', '30.0', '1'), ('h2', '41MHz', 'I', '2025-01-01T00', '25.0', '1'),
        ('h3', '41MHz', 'V', '2025-01-02T03', '61.5', '1'), ('h4', '41MHz', 'I', '2025-01-02T03', 'nan', '1'),
        ('h5', '55MHz', 'I', '2025-01-02T03', '40.0', '0')]
LOW = [('low', '41MHz', 'I', '2025-01-01T00', '24.5', '1'), ('cut', '55MHz', 'I', '2025-01-02T03', '23.5', '0')]
TABLES = ';'.join(f'10min_{s}_{b}_{e}' for s in 'IV' for b in ('41MHz', '55MHz') for e in ('el25-35', 'el35-50', 'el50-90'))
MODE = 'EXOPIPE3_CONFORM_NOISE_MODE'
ENV = {CN.CLAMP_ENV: CLAMP, 'P3_CADENCE': '10min', 'P3_TABLE_ELEV': '1', 'STANDIN_TABLES': TABLES, MODE: 'passthrough'}
OWN = {('01h', '41MHz', 'I'): 0.2, ('01h', '41MHz', 'V'): 0.2, ('01h', '55MHz', 'I'): 0.2}        # every row: 2.0 Jy at S/N 10


def sha256(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def refused(fn, *words):
    try:
        fn()
    except W.Refused as e:
        assert all(w in str(e) for w in words), (words, str(e))
        return
    raise AssertionError(f'not refused (wanted {words})')


def ops(name, script=SCRIPT, conform=CONFORM):
    """A stand-in ops directory; returns the script's path."""
    d = os.path.join(TMP, name)
    os.makedirs(d)
    for n, text in (('tenmin_complete_parent.py', script), ('p3s2_conform.py', conform), ('pct_standin.py', PCT),
                    ('ti_standin.py', TI_STANDIN)):
        with open(os.path.join(d, n), 'w') as f:
            f.write(text)
    return os.path.join(d, 'tenmin_complete_parent.py')


def md5(p):
    with open(p, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def noise(name, values, counts=None):
    """(a table-noise record holding ``values``, its md5); the counts: 5 rows of each key."""
    p = os.path.join(TMP, f'noise_{name}.csv')
    CN.write_record(p, values, counts or {k: 5 for k in values}, 'a' * 40)
    return p, md5(p)


def by(rec, md5_):
    """The runner's environment, judged by the record ``rec``."""
    return dict(ENV, **{MODE: 'frozen-lst', 'EXOPIPE3_CONFORM_NOISE_RECORD': rec, 'EXOPIPE3_CONFORM_NOISE_MD5': md5_})


def catalog(name, rows):
    d = os.path.join(TMP, name)
    os.makedirs(d)
    with open(os.path.join(d, 'rows.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i, (cid, band, st, date, el, kept) in enumerate(rows):
            w.writerow([cid, '01h', band, st, date, '2.0', '10', f'{10 + i}.0', '20.0', el, kept])
    return d


def run(script, cd, out, env=None, wrap=True, args=None):
    """(rc, output, the rows file's text or None) of the script, through the runner or plain."""
    od = os.path.join(TMP, out)
    os.makedirs(od)
    e = {k: v for k, v in os.environ.items() if not k.startswith(('EXOPIPE3_CONFORM_NOISE_', 'EXOPIPE3_TABLE_', 'STANDIN_', 'P3_'))}
    e.update(ENV if env is None else env)
    cmd = [sys.executable] + ([WRAP] if wrap else []) + [script] + (['01h', cd, od] if args is None else args)
    r = subprocess.run(cmd, env=e, cwd=TMP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=300)
    text = None
    if os.path.exists(os.path.join(od, 'complete_parent_rows.csv')):
        with open(os.path.join(od, 'complete_parent_rows.csv')) as f:
            text = f.read()
    return r.returncode, r.stdout, text


def by_id(text):
    return {ln.split('|')[0]: ln.split('|')[1:] for ln in text.splitlines()}


def test_patch():
    out = W.patch(SCRIPT)
    for name, old, new in W.PATCHES:
        assert SCRIPT.count(old) == 1 and out.count(new) == 1 and out.count(old) == 0, name
        refused(lambda: W.patch(SCRIPT.replace(old, old.replace(',', ' ,', 1))), name, 'occurs 0 times')
        refused(lambda: W.patch(SCRIPT + '# ' + old), name, 'occurs 2 times')
    # another way to the table step, or a third margin, or another median of the rows, is not covered by the patches: the census refuses
    for extra, tok in (("n2 = float(np.nanmedian([1.0]))\n", 'nanmedian'), ("n3 = RMS.get(('l', 'b', 's'))\n", ' RMS.get('),
                       ("m8 = TI_FN(T, 'I', 'b', [], 0, 0, [], [])\n", 'TI_FN('), ('exec(SEG_TABLE, {})\n', 'exec(SEG_TABLE'),
                       ("V['x'] = conform_verdicts({})\n", 'conform_verdicts('), ("x = T.removals('I', 'b')\n", '.removals'),
                       ('y = dict(elev=el)\n', 'elev=')):
        refused(lambda: W.patch(SCRIPT + extra), 'census', repr(tok))
    assert W.patch(SCRIPT + '# TI_FN( elev= T.removals( SEG_TABLE in a comment\n')
    print(f'patch: each of the {len(W.PATCHES)} texts exactly once, 7 added uses refused by the census, a comment is no use')
    if os.path.isfile(PROD):
        with open(PROD) as f:
            src = f.read()
        compile(W.patch(src), PROD, 'exec')
        with open(os.path.join(os.path.dirname(PROD), 'p3s2_conform.py')) as f:
            m = f.read()
        a, b = m.index('# PER-STOKES, PER-BAND TABLE R(S)'), m.index('# PULSAR-SOURCE CONSISTENCY')
        for name, old, _new in W.SEGMENT:
            assert m[a:b].count(old) == 1 and m.count(old) == 1, name
        print(f'patch: {PROD} patches and compiles; its table segment holds the noise and the 10-minute table call once each')


def test_segment():
    import numpy as np
    keep = {k: os.environ.get(k) for k in ('P3_CADENCE', 'P3_TABLE_ELEV')}
    os.environ.update(P3_CADENCE='10min', P3_TABLE_ELEV='1')
    try:
        a, b = SECTION
        k = W.Keys(CLAMP, 'passthrough')
        seg, want = k.segment(CONFORM, a, b), CONFORM[a:b]
        assert [p[0] for p in W.SEGMENT] == ['P1-table-noise', 'P6-table-elev-key'], W.SEGMENT
        for _name, old, new in W.SEGMENT:
            assert want.count(old) == 1 and want.count(new) == 0
            want = want.replace(old, new)
        assert k.segments == 1 and seg == want and seg.count('__CONFORM_NOISE__.medians(') == 1 and 'np.nanmedian(' not in seg
        assert k.hook.medians == k.medians, 'the segment\'s noise is not the runner\'s'
        refused(lambda: k.segment(CONFORM, a, a + 40), 'holds the text of P1-table-noise 0 times')
        noise_end = CONFORM.index(W.SEGMENT[0][1]) + len(W.SEGMENT[0][1])
        refused(lambda: k.segment(CONFORM, a, noise_end), 'holds the text of P6-table-elev-key 0 times')
        refused(lambda: k.segment(CONFORM, noise_end, b), 'holds the text of P1-table-noise 0 times')
        assert k.segments == 1
        refused(lambda: k.segment(CONFORM + SECOND_CALL, a, b), 'REFUSING')
        # the margins' key
        pct = types.SimpleNamespace(ELEV_BANDS=[(25.0, 35.0), (35.0, 50.0), (50.0, 90.0)])
        k = W.Keys(CLAMP, 'passthrough')
        got = k.key(pct, 'I', 'b', np.array([23.5, 24.999, 25.0, 40.0, np.nan]))
        assert list(got[:4]) == [25.0, 25.0, 25.0, 40.0] and np.isnan(got[4]) and k.clamped == [23.5, 24.999] and k.margins == 1
        refused(lambda: k.key(pct, 'I', 'b', np.array([23.49, 30.0])), '1 row(s) of (I, b)', 'below 23.5 deg', '23.490')
        pct.ELEV_BANDS = [(24.0, 35.0)]
        refused(lambda: k.key(pct, 'I', 'b', np.array([30.0])), 'lowest edge')
        # the done line: refused when the script ended without the calls the clamp sits in
        good, ns = dict(segments=1, runs=4, margins=2, calls=8, noises=5), dict(raw=[1, 2, 3], conf={'a': 1})
        cases = [({}, ns, None), (dict(segments=0), ns, 'compiled 0 times'), (dict(runs=3), ns, '3 verdict runs'),
                 (dict(calls=0), ns, '0 table calls'), (dict(calls=7), ns, '7 table calls'), (dict(margins=0), ns, '0 margin calls'),
                 (dict(margins=3), ns, '3 margin calls'), (dict(noises=0), ns, 'noise values were taken 0 times'),
                 (dict(noises=4), ns, 'noise values were taken 4 times'), (dict(noises=6), ns, 'noise values were taken 6 times'),
                 (dict(margins=0), dict(raw=[1], conf={}), None),
                 (dict(margins=0, calls=0), {}, None), ({}, dict(raw=[], conf={'a': 1}), '8 table calls')]
        for chg, ns_, word in cases:
            k, v = W.Keys(CLAMP, 'passthrough'), dict(good, **chg)
            k.segments, k.runs, k.margins, k.hook.key_calls, k.noises = v['segments'], v['runs'], v['margins'], v['calls'], v['noises']
            if word:
                refused(lambda: k.finish(ns_), word)
            else:
                assert '[23.5, 25) deg' in k.finish(ns_) and A5 in k.finish(ns_), k.finish(ns_)
    finally:
        for n, v in keep.items():
            os.environ.pop(n, None)
            if v is not None:
                os.environ[n] = v
    print('segment: the noise and band-key patches, once each, in a module that passes the runner\'s census; the margins\' key at '
          f'23.49, 23.5, 24.999, 25.0, 40 deg and NaN; {sum(1 for c in cases if c[2])} incomplete runs refused at the done line')


def test_noise():
    import numpy as np
    keep = {k: os.environ.get(k) for k in ('P3_CADENCE', 'P3_TABLE_ELEV')}
    os.environ.update(P3_CADENCE='10min', P3_TABLE_ELEV='1')
    try:
        I, V, extra = ('01h', '41MHz', 'I'), ('01h', '41MHz', 'V'), ('01h', '73MHz', 'I')
        rows = {I: [1.0, 3.0, 5.0], V: [2.0, float('nan'), 4.0]}
        own = {I: 3.0, V: 3.0}
        k = W.Keys(CLAMP, 'passthrough')
        assert k.medians(rows, np) == own and k.medians(rows, np) == own and k.noises == 2
        assert k.noise_summary().startswith('mode passthrough; 2 (LST, band, Stokes)'), k.noise_summary()
        rec, m = noise('unit', {I: 0.25, V: 7.5, extra: 9.0})
        k = W.Keys(CLAMP, 'frozen-lst', rec, m)
        for n in range(1, 6):                               # every recorded key, whatever key the script looks up
            assert k.medians(rows, np) == {I: 0.25, V: 7.5, extra: 9.0} and k.noises == n
        s = k.noise_summary()
        assert s.startswith('mode frozen-lst; 2 (LST, band, Stokes)') and f'read frozen from {rec} (md5 {m}; ' in s and '3 recorded' in s, s
        refused(lambda: k.medians({I: [1.0]}, np), 'do not read the same rows')
        for mode in (None, '', 'record', 'frozen', 'frozen-LST'):
            refused(lambda: W.Keys(CLAMP, mode, rec, m), 'EXOPIPE3_CONFORM_NOISE_MODE', repr(mode))
        refused(lambda: W.Keys(CLAMP, 'passthrough', rec, None), 'in place of the recorded values')
        refused(lambda: W.Keys(CLAMP, 'passthrough', None, m), 'in place of the recorded values')
        for r_ in (None, '', os.path.join(TMP, 'no_such_record.csv')):
            refused(lambda: W.Keys(CLAMP, 'frozen-lst', r_, m), 'REFUSING')
        for m_ in (None, '', '0' * 32):
            refused(lambda: W.Keys(CLAMP, 'frozen-lst', rec, m_), 'not the recorded noise values', m)
        for name, vals, counts, words in (('missing', {I: 0.25}, None, ('no recorded noise for 1', '01h 41MHz V', 'this run\'s own 2 rows')),
                                          ('empty', {I: 0.25, V: float('nan')}, {I: 3, V: 0}, ('no recorded noise for 1', '01h 41MHz V')),
                                          ('zero', {I: 0.0, V: 1.0}, None, ('not a finite positive number', '0.0 Jy'))):
            r_, m_ = noise(f'unit_{name}', vals, counts)
            refused(lambda: W.Keys(CLAMP, 'frozen-lst', r_, m_).medians(rows, np), r_, *words)
    finally:
        for n, v in keep.items():
            os.environ.pop(n, None)
            if v is not None:
                os.environ[n] = v
    print('noise: 5 look-ups by the record, every recorded key; the rows\' own medians only without a record; 5 modes, 3 absent '
          'records, 3 md5s, 3 records that do not hold a usable value and a look-up over other rows refused')


def test_runner():
    p = ops('ops')
    names = ('tenmin_complete_parent.py', 'p3s2_conform.py')
    h = [sha256(os.path.join(os.path.dirname(p), n)) for n in names]
    # no row below 25 deg: byte-identical to the unpatched script
    cd = catalog('cat_high', HIGH)
    rc0, o0, plain = run(p, cd, 'high_plain', wrap=False)
    rc1, o1, got = run(p, cd, 'high_clamp')
    assert rc0 == 0 and rc1 == 0 and plain and got == plain, (rc0, rc1, o0, o1)
    last = o1.splitlines()[-1]
    # 4 runs x 4 (band, Stokes, window) groups; 2 margins x 3 groups with a conformant row
    assert last.startswith('COMPLETE-PARENT-CLAMP done: 0 row(s) of 16 table call(s) in 4 verdict runs and 0 row(s) of 6 margin') \
        and A5 in last, last
    # at-risk rows: the verdicts' and the margins' table, nothing else
    cd = catalog('cat_low', HIGH + LOW)
    rc0, o0, plain = run(p, cd, 'low_plain', wrap=False)
    rc1, o1, got = run(p, cd, 'low_clamp')
    assert rc0 == 0 and rc1 == 0, (rc0, rc1, o0, o1)
    a, b = by_id(plain), by_id(got)
    assert list(a) == list(b) and [k for k in a if a[k] != b[k]] == ['low'], (a, b)
    assert a['low'][0] == b['low'][0] == '24.50', (a['low'], b['low'])                   # the elevation column: the formula's
    assert all(x.startswith('[all-elevation] ') for x in a['low'][1:5]), a['low']
    assert all(x.startswith('[el25-35] ') and 'elev 24.5 ' in x for x in b['low'][1:5]), b['low']    # its own, for the pulsar test
    assert a['low'][5:] == ['all-elevation margin of 1 noise 0.2', 'all-elevation margin of 2 noise 0.2'], a['low']
    assert b['low'][5:] == ['el25-35 margin of 1 noise 0.2', 'el25-35 margin of 2 noise 0.2'], b['low']
    last = o1.splitlines()[-1]
    # 2 at-risk rows in 4 runs (the row the conformance removed is judged too), 1 conformant row in 2 margins
    assert last.startswith('COMPLETE-PARENT-CLAMP done: 8 row(s) of 16 table call(s) in 4 verdict runs and 2 row(s) of 6 margin') \
        and '23.500-24.500 deg' in last, last
    # refusals: exit 2, the refusal's line, no done line
    below = catalog('cat_below', HIGH + [('below', '41MHz', 'I', '2025-01-01T00', '23.49', '1')])
    script = ops('ops_script', script=SCRIPT.replace('    m5 = TI_FN(', '    m5 = TI_FN ('))
    module = ops('ops_module', conform=CONFORM + SECOND_CALL)
    skips = ops('ops_skips', script=SCRIPT.replace("exec(SEG_TABLE, ns)\n    return dict(ns['_TROWS'])",
                                                   "exec(SEG_TABLE and '', ns)\n    return {i: (False, '') for i in range(len(raw))}"))
    cases = [('below', p, below, None, 'below 23.5 deg'),
             ('noenv', p, cd, {k: v for k, v in ENV.items() if k != CN.CLAMP_ENV}, 'the complete-parent verdicts need'),
             ('badenv', p, cd, dict(ENV, **{CN.CLAMP_ENV: '25.0'}), 'not "<min_deg>,<floor_deg>"'),
             ('order', p, cd, dict(ENV, **{CN.CLAMP_ENV: '25,23.5'}), 'below the floor'),
             ('noelev', p, cd, dict(ENV, P3_TABLE_ELEV='0'), "P3_TABLE_ELEV='0'"),
             ('cadence', p, cd, dict(ENV, P3_CADENCE='deep'), "P3_CADENCE='deep'"),
             ('script', script, cd, None, 'C4-margin-k5'), ('module', module, cd, None, '_PCT.removals('),
             ('skips', skips, cd, None, '0 table calls through the clamp for 7 rows')]
    for name, s_, c_, env, word in cases:
        rc, out, _rows = run(s_, c_, f'refuse_{name}', env=env)
        assert rc == 2 and 'COMPLETE-PARENT-CLAMP REFUSING' in out and word in out and 'COMPLETE-PARENT-CLAMP done' not in out, (name, rc, out)
    # a script that ends early passes its status through, with no done line
    early = ops('ops_early', script=SCRIPT.replace("V = {'orig'", "sys.exit('REFUSING: stand-in')\nV = {'orig'"))
    rc, out, _rows = run(early, cd, 'early')
    assert rc == 1 and 'REFUSING: stand-in' in out and 'COMPLETE-PARENT-CLAMP done' not in out, (rc, out)
    rc, out, _rows = run(p, cd, 'usage', args=['01h', cd])
    assert rc == 1 and 'usage:' in out, (rc, out)
    assert [sha256(os.path.join(os.path.dirname(p), n)) for n in names] == h, 'a script changed'
    print('runner: identical without a row below 25 deg; 24.5 deg on el25-35 in 4 verdicts and 2 margins, its elevation column '
          f'and every other row unchanged; {len(cases)} refusals, exit 2; an early end passes its status')


def test_runner_noise():
    p, cd = ops('ops_noise'), catalog('cat_noise', HIGH)
    rc0, o0, plain = run(p, cd, 'noise_plain', wrap=False)
    # the rows' own medians on record (a catalog that recorded them itself): the same bytes, with and without the record
    rec, m = noise('own', OWN)
    for name, env, says in (('own', by(rec, m), f'read frozen from {rec} (md5 {m}; '), ('pass', ENV, 'mode passthrough; ')):
        rc1, o1, got = run(p, cd, f'noise_{name}', env=env)
        assert rc0 == 0 and rc1 == 0 and plain and got == plain, (name, rc0, rc1, o0, o1)
        done = [ln for ln in o1.splitlines() if ln.startswith('COMPLETE-PARENT-NOISE done: ')]
        assert len(done) == 1 and done[0] == o1.splitlines()[-2] and says in done[0] \
            and '3 (LST, band, Stokes) in 4 verdict runs and the margins' in done[0], o1
        assert o1.count('COMPLETE-PARENT-NOISE frozen ') == (3 if name == 'own' else 0), o1
    # another recorded value of one key: its rows' verdicts, notes and margins are those of the recorded value, no other row's
    I = ('01h', '41MHz', 'I')
    rec, m = noise('other', {**OWN, I: 0.25})                      # 99 Jy: 495 times the rows' median, 396 times this
    rc1, o1, got = run(p, cd, 'noise_other', env=by(rec, m))
    assert rc1 == 0, o1
    a, b = by_id(plain), by_id(got)
    moved = [k for k in a if a[k] != b[k]]
    assert list(a) == list(b) and sorted(moved) == ['h1', 'h2', 'h4'], (moved, a, b)
    for k in moved:
        assert a[k][0] == b[k][0] and all(x.endswith(' cut') and ' noise 0.2 ' in x for x in a[k][1:5]), a[k]
        assert all(x.endswith(' kept') and ' noise 0.25 ' in x for x in b[k][1:5]), b[k]
        assert all(x.endswith(' noise 0.2') for x in a[k][5:]) and all(x.endswith(' noise 0.25') for x in b[k][5:]), (a[k], b[k])
    assert ('COMPLETE-PARENT-NOISE frozen 01h 41MHz I: recorded median 0.25 Jy over 5 rows (used); this run\'s own 3 rows give 0.2 Jy '
            '(not used)') in o1, o1
    miss, zero, none = (noise('miss', {k: v for k, v in OWN.items() if k[2] != 'V'}), noise('zero', {**OWN, I: 0.0}),
                        noise('none', {**OWN, I: float('nan')}, {k: 0 if k == I else 5 for k in OWN}))
    cases = [('nomode', {k: v for k, v in ENV.items() if k != MODE}, 'EXOPIPE3_CONFORM_NOISE_MODE=None'),
             ('record', dict(by(rec, m), **{MODE: 'record'}), "EXOPIPE3_CONFORM_NOISE_MODE='record'"),
             ('norecord', by('', m), 'REFUSING'), ('nofile', by(rec + 'x', m), rec + 'x'), ('nomd5', by(rec, ''), 'is not set'),
             ('md5', by(rec, '0' * 32), f'md5 {m}, the stated one is {"0" * 32}'), ('miss', by(*miss), 'no recorded noise for 1'),
             ('zero', by(*zero), 'not a finite positive number'), ('none', by(*none), 'no recorded noise for 1'),
             ('both', dict(by(rec, m), **{MODE: 'passthrough'}), 'in place of the recorded values')]
    for name, env, word in cases:
        rc, out, rows = run(p, cd, f'noise_refuse_{name}', env=env)
        assert rc == 2 and 'COMPLETE-PARENT-CLAMP REFUSING' in out and word in out and ' done: ' not in out and rows is None, (name, rc, out)
    # a version of the script that takes its margins' noise in another way is not the one the patch was written for
    late = ops('ops_noise_late', script=SCRIPT.replace('RMS = {k_: float(np.nanmedian(v)) for k_, v in RMS.items()}',
                                                       'RMS = {k_: float(np.median(v)) for k_, v in RMS.items()}'))
    rc, out, rows = run(late, cd, 'noise_late', env=by(rec, m))
    assert rc == 2 and 'C5-margin-noise' in out and rows is None, (rc, out)
    print('runner, noise: the rows\' own medians on record or no record give the unpatched script\'s bytes; 0.25 Jy recorded in place of '
          f'0.2 Jy turns the verdicts of its 3 rows and no other; {len(cases) + 1} refusals, exit 2, no row written')


# ---- tier_sublst: the table filter through the runner ----
SCRIPT_OPS = '/ops/tenmin_complete_parent.py'
DONE = f'COMPLETE-PARENT-CLAMP done: 76 row(s) of 5784 table call(s); {A5}'


def _noise_done(rec, m):
    if not rec:
        return ('COMPLETE-PARENT-NOISE done: mode passthrough; 3 (LST, band, Stokes) in 4 verdict runs and the margins: the rows\' own '
                'medians (the conformance\'s noise record off)')
    return (f'COMPLETE-PARENT-NOISE done: mode frozen-lst; 3 (LST, band, Stokes) in 4 verdict runs and the margins read frozen from '
            f'{rec} (md5 {m}; sha1 x; 3 recorded), none computed from this run\'s rows')


def _ctx(name, dry=False, conform='done', meta=None):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    U = os.path.join(TMP, name)
    for d in ('source_catalogs_noveto_I', os.path.join('pertie', CI.DIR)):
        os.makedirs(os.path.join(U, d))
    for n in ('source_catalogs_noveto_I/x_sources_survivors.csv', 'master_catalog_asrun.csv', 'master_catalog.csv'):
        with open(os.path.join(U, n), 'w') as f:
            f.write('x\n1\n')
    os.makedirs(os.path.join(U, 'complete_parent'))         # an earlier run's: a refusal before the call leaves it
    rec = CS.conform_noise_record(U)                        # what the conformance left: its noise record, and its stage record
    CN.write_record(rec, {('19h', '41MHz', 'I'): 0.2}, {('19h', '41MHz', 'I'): 5}, 'a' * 40)
    if conform:
        p = record.record_path(U, 'catalog', '19h_B.conform')
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as f:
            json.dump({'unit': '19h_B.conform', 'status': conform, 'finished': '2026-12-22T00:00:00Z',
                       'meta': dict(meta or {}, output_fingerprints={os.path.abspath(rec): record.fingerprint(rec)})}, f)
    st = types.SimpleNamespace(said=[], notes=[], meta={}, code=[], outs=[], inps=[], rec=rec, md5=md5(rec))
    o = types.SimpleNamespace(U=U, c=CFG.catalog_sublst, lst='19h', unit='19h_B', pt=os.path.join(U, 'pertie'), arm='B', dry=dry,
                              py={'default': 'py-default'}, opsc=lambda n: os.path.join('/ops', n), builds=('noveto', 'veto'),
                              log=types.SimpleNamespace(say=st.said.append, raw=st.said.append, path=os.path.join(U, 'catalogs.log')),
                              env=lambda **e: dict(P3_CADENCE='10min', P3_TABLE_ELEV='1', **e))
    s = types.SimpleNamespace(inp=lambda *a: st.inps.extend(a), code=lambda *a: st.code.extend(a), out=lambda p, c_, **k: st.outs.append(p),
                              u=types.SimpleNamespace(note=st.notes.append, meta=st.meta))
    return o, s, st


def _run(o, s, tails, pins=None, on=True):
    """st_tablefilter with tier_sublst.call stubbed: the n-th call returns tails[n] (ok, text); the tie copy and the table's
    content test (their own tests elsewhere) pass. ``pins``: catalog_conform.REBUILD_NOISE_MD5; ``on``: TABLE_NOISE_RECORD."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    from exopipe.phase3.lib.catalog import tests_sublst as TS
    calls = []

    def fake(ctx, s_, target, args, python='default', **k):
        ok, text = tails[len(calls)] if len(calls) < len(tails) else (True, '')
        calls.append((target, list(args), k.get('env')))
        return types.SimpleNamespace(ok=ok, rc=0 if ok else 1, tail=text)
    keep = CS.call, CI.verify, TS.table_filter_rows, CS.shared
    CS.call, CI.verify, TS.table_filter_rows = fake, lambda *a, **k: None, lambda p: (True, [], 'stand-in')
    config = {'REBUILD_NOISE_MD5': pins or {}, 'TABLE_NOISE_RECORD': on}
    CS.shared = lambda sec, name, *a, **k: config[name] if sec == 'catalog_conform' and name in config else keep[3](sec, name, *a, **k)
    plan = []
    try:
        CS.st_tablefilter(o, s, plan)
        return 'returned', calls, plan
    except record.Refusal as e:
        return e, calls, plan
    finally:
        CS.call, CI.verify, TS.table_filter_rows, CS.shared = keep


def test_stage():
    from exopipe.phase3.config import CFG
    assert WRAP == os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'catalog', 'wraps', 'complete_parent_clamp.py') and os.path.isfile(WRAP)
    assert CS.table_key_clamp_env(CFG.catalog_sublst) == {CN.CLAMP_ENV: CLAMP}
    start = f'COMPLETE-PARENT-CLAMP start: {SCRIPT_OPS} sha1 x; {A5}'
    o, s, st = _ctx('stage_ok')
    nd = _noise_done(st.rec, st.md5)
    how, calls, plan = _run(o, s, [(True, f'{start}\nDONE 19h\n{nd}\n{DONE}'), (True, 'x')])
    assert how == 'returned' and len(calls) == 2, (how, calls)
    t, a, e = calls[0]
    assert t == WRAP and a == [SCRIPT_OPS, '19h', o.U, os.path.join(o.U, 'complete_parent', '19h')] and e[CN.CLAMP_ENV] == CLAMP \
        and e['P3_TENMIN_PERTIE'].startswith(o.pt), calls[0]
    assert calls[1][0] == '/ops/make_table_filter_tenmin.py' and CN.CLAMP_ENV not in calls[1][2], calls[1]
    assert st.meta == {'table_key_clamp': DONE, 'table_noise': nd, 'table_noise_frozen_from': st.rec, 'table_noise_md5': st.md5} \
        and st.notes == [DONE, nd] and DONE in st.said and nd in st.said, (st.meta, st.notes)
    assert set(st.code) == {WRAP, CS.conform_noise_runner(), SCRIPT_OPS, '/ops/p3s2_conform.py', '/ops/make_table_filter_tenmin.py'}, st.code
    assert f'{WRAP} {SCRIPT_OPS}' in plan[1] and f'{CN.CLAMP_ENV}={CLAMP}' in plan[1] and st.rec in plan[0], plan
    for k, (ok, tail, word) in enumerate([(True, 'DONE 19h\n', 'no COMPLETE-PARENT-CLAMP done line'),
                                          (True, f'{start}\nDONE 19h\n', 'no COMPLETE-PARENT-CLAMP done line'),
                                          (False, 'COMPLETE-PARENT-CLAMP REFUSING: 1 row(s) below 23.5 deg\n', 'below 23.5 deg')]):
        o, s, st = _ctx(f'stage_{k}')
        how, calls, _plan = _run(o, s, [(ok, tail)])
        assert isinstance(how, record.Refusal) and 'S-G24' in str(how) and word in str(how) and len(calls) == 1 and not st.meta \
            and not st.outs, (tail, how, calls, st.meta)
    o, s, st = _ctx('stage_dry', dry=True)
    how, calls, plan = _run(o, s, [])
    assert how == 'returned' and not calls and WRAP in plan[1] and st.rec in plan[0], (calls, plan)
    print('stage: the table filter runs the runner with 23.5,25.0, records its hash and done line; no done line, the start line '
          'alone and a refusal refuse before table_filter.csv; the dry form names it')


def test_stage_noise():
    n = 0

    def stage(name, tail=None, pins=None, on=True, before=None, **kw):
        o, s, st = _ctx(f'noise_{name}', **kw)
        if before:
            before(st)
        text = tail(st) if tail else _noise_done(st.rec, st.md5)
        how, calls, plan = _run(o, s, [(True, f'{text}\n{DONE}'), (True, 'x')], pins=pins(st) if pins else None, on=on)
        return st, how, calls, plan, os.path.isdir(os.path.join(o.U, 'complete_parent'))
    # what this catalog's conformance was judged by: with the unit's pin, or without
    for name, kw in (('pinned', dict(pins=lambda st: {'19h_B': st.md5})), ('unpinned', {}), ('other_pin', dict(pins=lambda st: {'18h_B': '0' * 32}))):
        st, how, calls, _plan, _d = stage(name, **kw)
        e = calls[0][2]
        assert how == 'returned' and len(calls) == 2 and st.rec in st.inps, (name, how, calls, st.inps)
        assert (e[MODE], e['EXOPIPE3_CONFORM_NOISE_RECORD'], e['EXOPIPE3_CONFORM_NOISE_MD5']) == ('frozen-lst', st.rec, st.md5), e
        assert (st.meta['table_noise_frozen_from'], st.meta['table_noise_md5']) == (st.rec, st.md5), st.meta
    same = st.md5                                           # the stand-in record's content is one, so is its md5
    st, how, calls, _plan, _d = stage('rebuilt', meta={'table_noise_md5': same}, pins=lambda st: {'19h_B': same})
    assert how == 'returned' and calls[0][2]['EXOPIPE3_CONFORM_NOISE_MD5'] == same, (how, calls)

    def add(st):
        with open(st.rec, 'a') as f:
            f.write('19h,46MHz,I,5,0.3\n')
    # refused before any call; the earlier complete_parent/ stays
    for name, word, kw in (
            ('gone', 'no table-noise record', dict(before=lambda st: os.remove(st.rec))),
            ('changed', 'changed since', dict(before=add)), ('refused', 'is refused', dict(conform='refused')),
            ('unjudged', 'holds no record of the conformance stage', dict(conform=None)),
            ('pin', 'have ' + '0' * 32, dict(pins=lambda st: {'19h_B': '0' * 32})),
            ('judged', 'was judged by ' + '1' * 32, dict(meta={'table_noise_md5': '1' * 32}))):
        st, how, calls, _plan, kept = stage(name, **kw)
        assert isinstance(how, record.Refusal) and 'S-G24' in str(how) and word in str(how), (name, how)
        assert not calls and kept and not st.meta and not st.outs and any('REFUSING tablefilter' in x for x in st.said), (name, calls, st)
        n += 1
    # the runner's word: the record and the md5 it was given, or no table_filter.csv
    for name, tail in (('silent', lambda st: 'DONE 19h'), ('own', lambda st: _noise_done('', '')),
                       ('md5', lambda st: _noise_done(st.rec, '0' * 32)), ('record', lambda st: _noise_done('/other/conform_table_noise.csv', st.md5))):
        st, how, calls, _plan, _d = stage(f'said_{name}', tail=tail)
        assert isinstance(how, record.Refusal) and 'does not state the noise values' in str(how) and len(calls) == 1 and not st.meta \
            and not st.outs, (name, how, calls, st.meta)
        n += 1
    # the noise record off (a stand-in module): the rows' own medians, as the conformance; no record needed, none named
    st, how, calls, plan, _d = stage('off', tail=lambda st: _noise_done('', ''), on=False, before=lambda st: os.remove(st.rec))
    e = calls[0][2]
    assert how == 'returned' and e[MODE] == 'passthrough' and not [k for k in e if k.startswith('EXOPIPE3_CONFORM_NOISE_') and k != MODE], e
    assert set(st.meta) == {'table_key_clamp', 'table_noise'} and 'passthrough' in st.meta['table_noise'] and 'record off' in plan[0], (st.meta, plan)
    st, how, calls, _plan, _d = stage('off_frozen', on=False)
    assert isinstance(how, record.Refusal) and 'does not state the noise values' in str(how), how
    print(f'stage, noise: this catalog\'s conformance record with its md5, recorded with the filter; {n + 1} refusals (a record gone, '
          'changed, not of a finished conformance, not of the pin or of the conformance\'s md5; a runner that names another); the record off')


TESTS = [test_patch, test_segment, test_noise, test_runner, test_runner_noise, test_stage, test_stage_noise]


def main():
    for t in TESTS:
        t()
    print(f'ALL {len(TESTS)} PASSED')


if __name__ == '__main__':
    main()
