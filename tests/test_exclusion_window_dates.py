#!/usr/bin/env python3
"""STANDING TEST - the exclusion test on the dates of the 10-minute tables (clv15 fix_ledger
FINDING-20261222-EXCLUSION-TEST-NEVER-MATCHES-10-MINUTE-WINDOW-DATES). data_decisions.csv is by night ('YYYY-MM-DD'); a
10-minute row's date is a window of it ('YYYY-MM-DDTkk'), which matched no row of the list. Asserts:
  (i)    core.exclusions.night_of and its copy in the conformance runner: a night, or a window of it; any other form refuses;
  (ii)   every reader (Exclusions per scope, PerNight, lib/masters/coadd's is_excluded and snapshot_exclusion_test) gives a
         window the verdict of its night, for every subband and band of a list with a whole-band row, an 18 MHz row, a
         [PERBAND] row, a wideband row, a snapshot-only row and a GPU-readmitted row; any other form of date refuses;
  (iii)  a night excluded after its search (config catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH, 'drop-its-rows'): the content
         tests of the merged 10-minute table count its rows by LST, band and night and pass; the content test of the
         conformance's output refuses one row that is left, a subband's or a wideband member's; under 'refuse-the-attempt',
         and for the deep tier whatever the key says, a merged row on an excluded night fails;
  (iv)   lib/catalog/wraps/merge_tenmin.py runs the merge without its staleness gate at the 10-minute cadence only, passes
         its exit status through, and refuses a script that is not the one it was written for; on the cluster: production's
         p3s3_merge.py is the one;
  (v)    production's staleness gate for the deep tier (p3s3_stale_exclusions, on the cluster) still calls a whole attempt
         stale for one night, with v2's co-add port as its reader;
  (vi)   the report of the Masters to rebuild: weights above 0 only, per subband, a wideband attempt through its members,
         what cannot be read named;
         a Master rebuilt without the night whose residuals were not made again: listed from the number of nights the
         residuals record, where the night has a stack; an equal number is not seen, and the report says so.
  (vii)  status --stale: a leave-one-out unit's '<night>/<subband>' is judged by its night; a 10-minute search unit by the
         night it searched (per-hour) or by every admitted night (whole cell), with what the decision makes of it.
  (viii) the content tests of a per-hour append (lib/search/tests: detections, image_ledger, the real ones): an earlier night
         excluded since is counted and named, the appended night refuses; without an appended night (a whole-cell search),
         under 'refuse-the-attempt' and in the deep tier every excluded night refuses.
  (ix)   status exclusion-conformance: a served row whose date names no night is an error of its file, not "not excluded".

Inputs: synthetic; production's two scripts are read (text) when they are on this machine. Scratch: a fresh directory in the
system temp directory, removed at exit.

Run standalone:  python tests/test_exclusion_window_dates.py
Under pytest:    pytest tests/test_exclusion_window_dates.py
"""
import atexit
import csv
import datetime
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

from exopipe.phase3.config import CFG                                       # noqa: E402
from exopipe.phase3.core import exclusions as E                             # noqa: E402
from exopipe.phase3.core.record import Refusal                              # noqa: E402
from exopipe.phase3.lib.catalog import excluded_since as ES                 # noqa: E402
from exopipe.phase3.lib.catalog import tests as CT, tests_sublst as TS      # noqa: E402
from exopipe.phase3.lib.catalog.wraps import conform_noise as CN, merge_tenmin as MT    # noqa: E402
import exopipe.phase3.lib.masters.coadd as CO                               # noqa: E402

OPS = '/lustre/gh/main/exopipe_ops'
SUBBANDS = ('18', '23', '27', '32', '36', '41', '46', '50', '55', '59', '64', '69', '73', '78', '82')
BANDS = ('Red', 'Green', 'Blue', 'Full')
SCOPES = (None, 'snapshot', 'snapshot-gpu')
BAD_DATES = ('', None, 'T02', '2025-09-13T', '2025-09-13T2', '2025-09-13T002', '2025-09-13T02\n', '2025-09-13\n', ' 2025-09-13',
             '2025-09-13T02:10:00', '20250913', '20250913_021000', '2025-9-13', '2025-09-13_00h', '2025-09-13/18MHz',
             '٢٠٢٥-٠٩-١٣', datetime.date(2025, 9, 13), 20250913)
A, B, C, D, G, K = '2025-01-01', '2025-01-02', '2025-01-03', '2025-01-04', '2025-01-05', '2025-01-09'      # K: excluded nowhere
LIST = [('01h', '64MHz', A, 'whole-band row'), ('01h', '18MHz', B, 'an 18 MHz row'), ('01h', '46MHz', C, '[PERBAND] a per-image row'),
        ('01h', 'Green', D, 'a wideband row'), ('01h', '82MHz', D, '[SNAPSHOT-TIERS-ONLY] a snapshot-only row'),
        ('01h', '32MHz', G, '[SNAPSHOT-GPU-READMITTED] a GPU re-admission')]
GPU = [('01h', G)]
_FX = {}


def fx():
    if not _FX:
        d = tempfile.mkdtemp(prefix='excl_window_')
        atexit.register(shutil.rmtree, d, True)
        p, g = os.path.join(d, 'data_decisions.csv'), os.path.join(d, 'gpu_cells.txt')
        with open(p, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['lst', 'subband', 'date', 'verdict', 'reason'])
            w.writerows([(l, s, n, 'exclude', r) for l, s, n, r in LIST])
        with open(g, 'w') as f:
            f.write(''.join(f'{l} {n}\n' for l, n in GPU))
        _FX.update(dir=d, list=p, gpu=g)
    return _FX


class Patch:
    """Attributes set in this process, restored on exit."""

    def __init__(self, *what):
        self.what = what

    def __enter__(self):
        self.was = [(o, n, getattr(o, n)) for o, n, _ in self.what]
        for o, n, v in self.what:
            setattr(o, n, v)

    def __exit__(self, *a):
        for o, n, v in self.was:
            setattr(o, n, v)


def listed():
    """The readers of every tier on the synthetic list."""
    f = fx()

    def for_tier(tier=None, fresh=False, path=None):
        return E.Exclusions(f['list']) if tier in (None, 'deep') else E.PerNight(f['list'], gpu_cells=GPU, fresh=True)
    return Patch((E, 'for_tier', for_tier), (CO, 'DECISIONS_CSV', f['list']), (CO, 'GPU_FRAME_CELLS_FILE', f['gpu']))


def refuses(kind, fn, *a):
    try:
        fn(*a)
    except kind as e:
        return 'an exclusion was asked for the date' in str(e)
    return False


def policy_key(v):
    CFG.set('catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH', v, 'test')


# ---- tests ------------------------------------------------------------------------------------------------------------
def test_night_of():
    for fn, kind in ((E.night_of, Refusal), (CN.night_of, CN.Refused)):
        assert [fn(x) for x in ('2025-09-13', '2025-09-13T02', '2025-09-13T00')] == ['2025-09-13'] * 3, fn.__module__
        for bad in BAD_DATES:
            assert refuses(kind, fn, bad), f'{fn.__module__}: {bad!r} did not refuse'
    assert E._NIGHT_RE.pattern == CN.NIGHT_RE.pattern and E._NIGHT_RE.flags == CN.NIGHT_RE.flags


def test_readers():
    grid = [('01h', s, n) for n in (A, B, C, D, G, K) for s in SUBBANDS + BANDS]
    with listed():
        co = {sc: CO.load_exclusions(scope=sc) for sc in SCOPES}
        readers = {f'core {sc}': E.Exclusions(fx()['list'], scope=sc).is_excluded for sc in SCOPES}
        readers.update({f'co-add port {sc}': (lambda l, s, n, x=co[sc]: bool(CO.is_excluded(l, s, n, x))) for sc in SCOPES})
        readers['core per night'], readers['co-add port per night'] = E.for_tier('sublst').is_excluded, CO.snapshot_exclusion_test()
        got = {}
        for name, f in readers.items():
            by_night = [f(l, s, n) for l, s, n in grid]
            for k in ('T00', 'T05'):
                assert [f(l, s, n + k) for l, s, n in grid] == by_night, f'{name}: a window is not judged as its night'
            for bad in BAD_DATES:
                for s in ('64MHz', 'Blue'):
                    assert refuses(Refusal, f, '01h', s, bad), f'{name} {s}: the date {bad!r} did not refuse'
            got[name] = {(s, n) for (l, s, n), v in zip(grid, by_night) if v}
    for a in ('None', 'snapshot', 'snapshot-gpu', 'per night'):
        assert got[f'core {a}'] == got[f'co-add port {a}'], a
    both = {('64', A), ('Blue', A), ('Full', A), ('18', B), ('46', C), ('Green', D)}
    assert got['core None'] == both | {('32', G), ('Red', G), ('Full', G)}, sorted(got['core None'])
    # the GPU-frame night's re-admission needs the look-up by night too
    assert got['core per night'] == both | {('82', D), ('Blue', D), ('Full', D)}, sorted(got['core per night'])
    ex = E.Exclusions(fx()['list'])
    assert ex.excluded_constituents('01h', 'Blue', [A + 'T01', K + 'T01']) == [A + 'T01']


COLS = ['cand_id', 'lst', 'date', 'band', 'stokes', 'cadence', 'ra', 'dec', 'snr', 'fp_prediction', 'refusal_reason', 'removal_reason']


def table(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, COLS, restval='')
        w.writeheader()
        w.writerows(rows)
    return path


def row(cid, date, band, dec=37.0, **kw):
    return dict(dict(cand_id=cid, lst='01h', date=date, band=band, stokes='V', cadence='10min', ra='20.0', dec=str(dec), snr='6',
                     fp_prediction='inconclusive'), **kw)


KEPT = [row('k1', K + 'T00', '64MHz'), row('k2', K + 'T01', 'Blue'), row('k3', A + 'T01', 'Red'), row('k4', B + 'T02', 'Red')]
GONE = [row('x1', A + 'T01', '64MHz'), row('x2', A + 'T03', '64MHz', 38.0), row('x3', A + 'T01', 'Blue')]


def test_merged_table():
    d = os.path.join(fx()['dir'], 'merged')
    p = table(f'{d}/master_catalog.csv', KEPT + GONE)
    clean = table(f'{d}_clean/master_catalog.csv', KEPT)
    for x in (d, d + '_clean'):
        table(f'{x}/master_catalog_refused.csv', [])
    say = f'3 row(s) on 2 (LST, band, night) excluded now: 01h 64MHz {A}: 2; 01h Blue {A}: 1'

    def verdicts(path):
        return [CT.merge_gate_record(path, tier='sublst'), CT.candidate_catalogue(path, tier='sublst'),
                TS.sublst_no_excluded_epoch(path, tier='sublst')]
    with listed():
        try:
            assert CFG.catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH == ES.DROP == ES.policy('sublst')
            for ok, n, detail in verdicts(p):
                assert ok and n == 7 and say in detail, (ok, n, detail)
            for ok, n, detail in verdicts(clean):
                assert ok and n == 4 and 'row(s) on' not in detail, (ok, n, detail)
            policy_key('refuse-the-attempt')
            for ok, _n, detail in verdicts(p):
                assert not ok and ('excludes now' in detail or say in detail), detail
            assert all(ok for ok, _n, _d in verdicts(clean))
            CFG.reset()
            for t in ('deep', None):                         # the deep tier: refused whatever the key says
                assert ES.policy(t) == ES.REFUSE
                ok, _n, detail = CT.merge_gate_record(table(f'{d}_deep/master_catalog.csv', [
                    row('d1', K, '64MHz'), row('d2', A, '64MHz')]), tier=t, **{'master_catalog_refused.csv': f'{d}/master_catalog_refused.csv'})
                assert not ok and "1 accepted rows on epochs data_decisions excludes now, e.g. ['d2']" in detail, detail
            policy_key('keep')
            try:
                ES.policy('sublst')
            except Refusal as e:
                assert "'keep'" in str(e)
            else:
                raise AssertionError('a policy that is neither value did not refuse')
            assert ES.policy('deep') == ES.REFUSE
        finally:
            CFG.reset()


def test_conformed_table():
    """The conformance's OUTPUT: one row left on an excluded night refuses the catalog, for both values of the key."""
    d = os.path.join(fx()['dir'], 'conformed')

    def judge(rows, removed, tier='sublst'):
        table(f'{d}/master_catalog_asrun.csv', rows + removed)
        table(f'{d}/master_catalog_removed.csv', [dict(r, removal_reason='excluded epoch') for r in removed])
        return CT.conformance_record(table(f'{d}/master_catalog.csv', rows), tier=tier)
    with listed():
        try:
            for v in (ES.DROP, ES.REFUSE):
                policy_key(v)
                ok, n, detail = judge(KEPT, GONE)
                assert ok and n == 4, (v, detail)
                for i, what in ((0, 'a subband'), (2, 'a wideband member')):
                    ok, _n, detail = judge(KEPT + [GONE[i]], GONE[:i] + GONE[i + 1:])
                    assert not ok and '1 conformant rows on excluded epochs' in detail, (v, what, detail)
        finally:
            CFG.reset()


# production's merge in its own words where the runner touches it: the attempts, the staleness gate, the merge of the rest
MERGE = '''import sys
from p3s3_stale_exclusions import stale_attempts, refuse_and_unmark
UNI = sys.argv[1]
atts = ['a', 'b']   # stale_attempts in a comment is no use of it
_stale = stale_attempts(atts)
if _stale:
    refuse_and_unmark(_stale, UNI)
    atts = [a for a in atts if a not in _stale]
print('merge: %d attempt(s) in %s, __main__ %s' % (len(atts), UNI, __name__ == '__main__' and __file__ == sys.argv[0]))
'''


def test_merge_runner():
    d = os.path.join(fx()['dir'], 'ops')
    os.makedirs(d, exist_ok=True)
    with open(f'{d}/p3s3_stale_exclusions.py', 'w') as f:
        f.write("def stale_attempts(atts): return ['a']\ndef refuse_and_unmark(stale, uni): print('markers dropped')\n")

    def go(src, cadence='10min', args=('/run',), runner=True):
        m = f'{d}/p3s3_merge.py'
        with open(m, 'w') as f:
            f.write(src)
        env = {k: v for k, v in os.environ.items() if k != 'P3_CADENCE'}
        if cadence:
            env['P3_CADENCE'] = cadence
        r = subprocess.run([sys.executable] + ([MT.__file__] if runner else []) + [m] + list(args), env=env, cwd=d,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)
        return r.returncode, r.stdout
    rc, out = go(MERGE, runner=False)
    assert rc == 0 and 'markers dropped' in out and 'merge: 1 attempt(s) in /run, __main__ True' in out, out
    rc, out = go(MERGE)
    assert rc == 0 and 'markers dropped' not in out and 'merge: 2 attempt(s) in /run, __main__ True' in out, out
    lines = out.splitlines()
    assert lines[0].startswith('MERGE-10MIN start: ') and lines[-1].startswith('MERGE-10MIN done: '), out
    assert 'merge' not in lines[-1], 'the stage quotes the last line that says merge: production\'s'
    for cad in ('deep', None, '10MIN'):
        rc, out = go(MERGE, cad)
        assert rc == 2 and 'MERGE-10MIN REFUSING: P3_CADENCE is ' in out and 'attempt(s) in' not in out, (cad, rc, out)
    line = MT.OLD
    for what, src in (('the line missing', MERGE.replace(line, '_stale = []\n')), ('the line twice', MERGE.replace(line, line + line)),
                      ('the line spelled otherwise', MERGE.replace(line, '_stale = stale_attempts( atts )\n')),
                      ('a second use of the gate', MERGE + 'print(stale_attempts(atts))\n'),
                      ('a second assignment', MERGE + '_stale = [1]\n'), ('a script that does not tokenize', MERGE + '"""\n')):
        rc, out = go(src)
        assert rc == 2 and 'MERGE-10MIN REFUSING' in out and 'attempt(s) in' not in out, (what, rc, out)
    rc, out = go(MERGE + "sys.exit('merge gate: REFUSED')\n")
    assert rc == 1 and 'MERGE-10MIN done' not in out and 'merge gate: REFUSED' in out, (rc, out)
    rc, out = go(MERGE, args=())
    assert rc == 1 and 'usage' in out, (rc, out)
    live = f'{OPS}/p3s3_merge.py'
    if not os.path.isfile(live):
        print(f'      UNTESTED here: no {live} (cluster only)')
        return
    with open(live) as f:
        src = f.read()
    new = MT.patch(src)
    a, b = src.splitlines(), new.splitlines()
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(a) == len(b) and len(diff) == 1 and diff[0][0] + '\n' == line, diff
    compile(new, live, 'exec')


def test_merge_runner_by_stokes():
    """A catalog with one size product per Stokes: the size rule's runner (wraps/merge_size_rule.py) runs the merge, on the source
    without the staleness gate; each refusal of the two runners holds."""
    d = os.path.join(fx()['dir'], 'ops_by_stokes')
    os.makedirs(d, exist_ok=True)
    with open(f'{d}/p3s3_stale_exclusions.py', 'w') as f:
        f.write("def stale_attempts(atts): return atts[:1]\ndef refuse_and_unmark(stale, uni): print('markers dropped')\n")
    sized = os.path.join(os.path.dirname(MT.__file__), 'merge_size_rule.py')
    md5 = ['1' * 32, '2' * 32]
    src = MERGE.replace("atts = ['a', 'b']",
                        "atts = [dict(cell='01h_64MHz', stokes=s, md5=m) for s, m in zip('IV', ['1' * 32, '2' * 32])]\n"
                        "def _size_rule_of(a):\n    return 'envelope', a['md5']\n") + 'print("rules", len({_size_rule_of(a) for a in atts}))\n'

    def go(text=src, cadence='10min', args=None, runner=True):
        with open(f'{d}/p3s3_merge.py', 'w') as f:
            f.write(text)
        r = subprocess.run([sys.executable] + ([MT.__file__] if runner else []) + [sized]
                           + ([f'{d}/p3s3_merge.py'] + md5 + ['/run'] if args is None else args),
                           env=dict(os.environ, P3_CADENCE=cadence), cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)
        return r.returncode, r.stdout
    rc, out = go(runner=False)
    assert rc == 0 and 'markers dropped' in out and 'merge: 1 attempt(s) in /run, __main__ True' in out, out
    rc, out = go()
    assert rc == 0 and 'markers dropped' not in out and 'merge: 2 attempt(s) in /run, __main__ True' in out, out
    assert 'rules 1' in out and f'Stokes I under the size product {md5[0]}, Stokes V under {md5[1]}' in out, out
    assert out.count('MERGE-10MIN start: ') == 1 and f'MERGE-10MIN start: {d}/p3s3_merge.py' in out, out
    assert out.splitlines()[-1].startswith('MERGE-10MIN done: '), out
    for what, kw, rc_want, words in (
            ('the deep cadence', dict(cadence='deep'), 2, 'MERGE-10MIN REFUSING: P3_CADENCE is '),
            ('the staleness line missing', dict(text=src.replace(MT.OLD, '_stale = []\n')), 2, 'MERGE-10MIN REFUSING: the module'),
            ('no size rule in the module', dict(text=MERGE), 2, 'MERGE-SIZE-RULE REFUSING'),
            ('Stokes V under a third product', dict(text=src.replace("'2' * 32]", "'3' * 32]")), 1,
             'merge gate: REFUSED - 01h_64MHz/V'),
            ('no md5s', dict(args=[f'{d}/p3s3_merge.py', '/run']), 1, 'usage: ')):
        rc, out = go(**kw)
        assert rc == rc_want and words in out and 'MERGE-10MIN done' not in out and 'rules' not in out, (what, rc, out)


def test_deep_staleness_gate():
    """A deep attempt that searched one night excluded now is stale as a whole (2026-09-06), and so would a 10-minute one be
    with v2's reader: that is why the 10-minute merge runs without this gate."""
    src = f'{OPS}/p3s3_stale_exclusions.py'
    if not os.path.isfile(src):
        print(f'      UNTESTED here: no {src} (cluster only)')
        return
    d = os.path.join(fx()['dir'], 'attempts')

    def att(name, band, dates):
        os.makedirs(f'{d}/{name}/transients/Run_T', exist_ok=True)
        with open(f'{d}/{name}/transients/Run_T/v_deep_images.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['lst', 'scope', 'stokes', 'date'])
            w.writerows([('01h', band, 'V', x) for x in dates])
        return dict(cell=f'01h_{band}', stokes='V', dir=f'{d}/{name}', harvested=True, node='n', att=name)
    atts = [att('one', '64MHz', [A, K]), att('wide', 'Blue', [A, K]), att('none', '64MHz', [B, K]), att('tenmin', '64MHz', [A + 'T01', K + 'T01'])]
    code = ('import json, sys, types\nsys.path.insert(0, sys.argv[1])\nimport exopipe.phase3.lib.masters.coadd as CO\n'
            'CO.DECISIONS_CSV = sys.argv[2]\n'
            'sys.modules["exopipe.phase3.coadd_full_pipeline"] = CO\n'          # the live script's reader after the cutover
            'src = open(sys.argv[3]).read()\nns = {"__name__": "gate"}\nexec(compile(src, sys.argv[3], "exec"), ns)\n'
            'print("GOT " + json.dumps([[a["att"], b] for a, b in ns["stale_attempts"](json.loads(sys.argv[4]))]))\n')
    import json
    r = subprocess.run([sys.executable, '-c', code, REPO, fx()['list'], src, json.dumps(atts)], env=dict(os.environ, P3S_LABEL='T'),
                       cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=300)
    got = [json.loads(x[4:]) for x in r.stdout.splitlines() if x.startswith('GOT ')]
    assert got == [[['one', [A]], ['wide', [A]], ['tenmin', [A + 'T01']]]], r.stdout[-600:]


def test_masters_to_rebuild():
    from exopipe.phase3.core import cells
    root = os.path.join(fx()['dir'], 'sl')

    def master(sb, S, k, weights, fits=True):
        d = f'{root}/01h_masters/{sb}/{S}'
        os.makedirs(d, exist_ok=True)
        if fits:
            open(f'{d}/sublst_master_01h_{sb}_{S}_w{k}.fits', 'w').close()
        if weights is not None:
            with open(f'{d}/sublst_master_01h_{sb}_{S}_w{k}_weights.csv', 'w') as f:
                f.write('night,weight\n' + ''.join(f'{n},{w}\n' for n, w in weights))
    blue = cells.band_members('Blue')
    assert '64MHz' in blue and '82MHz' in blue, blue
    for sb in blue:
        master(sb, 'V', 0, [(K, 1.0), (A, 0.2)])             # A is excluded at 64 MHz only: the other subbands' Masters may hold it
    master('64MHz', 'V', 1, [(K, 1.0), (A, 0.0)])            # listed, not a constituent
    master('64MHz', 'V', 2, [(K, 1.0), (A, 0.3)])
    master('64MHz', 'V', 3, [(K, 1.0), (A, 0.3)], fits=False)            # not installed
    master('82MHz', 'V', 1, [(K, 1.0), (D, 0.1)])            # D: the snapshot tiers' own scope
    master('64MHz', 'I', 0, [(K, 1.0)])
    master('64MHz', 'I', 1, None)                            # no weights record
    tree = os.path.join(fx()['dir'], 'tree')
    attempts = [('01h_64MHz', 'V'), ('01h_Blue', 'V'), ('01h_82MHz', 'V'), ('01h_64MHz', 'I'), ('01h_73MHz', 'V'),
                ('01h_18MHz', 'V')]
    with listed():
        ex = E.for_tier('sublst')
        rep, unread = ES.masters_to_rebuild(root, tree, attempts, ex)
    m64, m82 = dict(subband='64MHz', windows=[0, 2], nights=[A]), dict(subband='82MHz', windows=[1], nights=[D])
    held = [dict(cell='01h_64MHz', stokes='V', masters=[m64], residuals=[]),
            dict(cell='01h_Blue', stokes='V', masters=[m64, m82], residuals=[]),
            dict(cell='01h_82MHz', stokes='V', masters=[m82], residuals=[])]
    assert rep == held, rep
    assert len(unread) == 2 and '01h 64MHz I w1: ' in unread[0] and 'cannot be read' in unread[0] \
        and unread[1].startswith('01h 18MHz V: no installed window Master'), unread
    lines = ES.rebuild_lines(rep, unread, 6)
    assert lines[0].startswith('Masters to rebuild: 3 of 6 attempt(s) have') and '; 0 have residuals' in lines[0] \
        and '2 Master(s) or residual(s) could not be read' in lines[0] and 'no new subtraction is not seen' in lines[0] \
        and f'Masters to rebuild: 01h_Blue V: 64MHz window(s) 0,2 hold {A}; 82MHz window(s) 1 hold {D}' in lines \
        and len(lines) == 6, lines

    # the residuals: A is excluded at 64 MHz and in none of the installed Stokes I Masters; an earlier one may have held it
    def residual(sb, night, k, S, n, *more):
        d = f'{tree}/01h_{sb}/subtracted'
        os.makedirs(d, exist_ok=True)
        cards = ['SIMPLE  =                    T', 'BITPIX  =                    8', 'NAXIS   =                    0']
        cards += ([f'LOONCOAD= {n:20d}'] if n is not None else []) + list(more)
        with open(f'{d}/{night}T0{k}_{S}_sub_{sb}.fits', 'w') as f:
            f.write(''.join(c.ljust(80) for c in cards + ['END']).ljust(2880))
    N1, N2, N3 = '2025-02-01', '2025-02-02', '2025-02-03'
    for k in (0, 1):
        master('64MHz', 'I', k, [(N1, 1.0), (N2, 1.0), (N3, 0.0)])
        residual('64MHz', N1, k, 'I', 1)                     # a member's own night is left out
        residual('64MHz', N3, k, 'I', 2)
    with listed():
        def again():
            r, u = ES.masters_to_rebuild(root, tree, [('01h_64MHz', 'I'), ('01h_Blue', 'I')], ex)
            return [(x['cell'], x['masters'], x['residuals']) for x in r], [x for x in u if 'LOONCOAD' in x], (r, u)
        for sub in ('64MHz', '73MHz'):
            os.makedirs(f'{root}/01h/01h_{A}/{sub}', exist_ok=True)              # the excluded night's own stacks
        assert again()[:2] == ([], [])                       # every residual of the installed Masters: nothing listed
        residual('64MHz', N3, 1, 'I', 3)                     # made when the Master of w1 held one night more
        residual('64MHz', N1, 1, 'I', 2)
        residual('64MHz', N3, 0, 'V', 7)                     # the other Stokes: not this attempt's
        master('73MHz', 'I', 0, [(N1, 1.0), (N2, 1.0)])
        residual('73MHz', N3, 0, 'I', 3)                     # no night is excluded at 73 MHz: not compared
        r64 = dict(subband='64MHz', windows=[1], count=2, nights=[A])
        got, bad, (rep, unread) = again()
        assert got == [('01h_64MHz', [], [r64]), ('01h_Blue', [], [r64])] and not bad, (got, bad)
        lines = ES.rebuild_lines(rep, [], 2)
        assert lines[0].startswith('Masters to rebuild: 0 of 2 attempt(s) have') and '; 2 have residuals' in lines[0] \
            and lines[1] == ('Masters to rebuild: 01h_64MHz I: 64MHz window(s) 1: 2 residual(s) of another Master than the '
                             f'installed one (excluded now: {A})'), lines
        residual('64MHz', N3, 0, 'I', None)                  # no number: named, not passed over
        got, bad, _ = again()
        assert got[0][2] == [r64] and len(bad) == 1 and f'{N3}T00_I_sub_64MHz.fits' in bad[0], (got, bad)
        residual('64MHz', N3, 0, 'I', 2)                     # Stokes V made with nothing subtracted (core/v_state.py): no Master in it
        assert ('64MHz', 0) in {(r['subband'], k) for x in ES.masters_to_rebuild(root, tree, [('01h_64MHz', 'V')], ex)[0]
                                for r in x['residuals'] for k in r['windows']}
        residual('64MHz', N3, 0, 'V', 0, "VCOADD  = 'none    '")
        assert not any(x['residuals'] for x in ES.masters_to_rebuild(root, tree, [('01h_64MHz', 'V')], ex)[0])
        os.rename(f'{root}/01h/01h_{A}/64MHz', f'{root}/01h/01h_{A}/none')       # the night has no stack at 64 MHz: it was in
        assert again()[:2] == ([], [])                       # no Master of it, and no residual is read


def test_status_loo_units():
    from exopipe.phase3.lib.status import steps_stale as ST

    def why(unit, adm):
        return [x for x in ST.record_staleness(dict(status='done', unit=unit, admitted=adm, outputs=[]), E.for_tier(None))[0]
                if x.startswith('admitted night')]
    with listed():
        assert why('loo_01h_82MHz', [f'{D}/82MHz', f'{K}/82MHz']) == [f'admitted night(s) excluded now: {D}'], \
            'the 10-minute scope judges a leave-one-out unit'
        assert why('loo_01h_64MHz', [f'{K}/64MHz']) == []
        assert why('build_01h_82MHz', [D, K]) == [] and why('build_01h_64MHz', [A, K]) == [f'admitted night(s) excluded now: {A}']

        def searched(unit, adm):
            return [x for x in ST.record_staleness(dict(status='done', unit=unit, admitted=adm, outputs=[]), E.for_tier(None))[0]
                    if 'excluded now' in x]
        drop = 'searched night(s) excluded now: %s (the catalog drops their rows; the search stands)'
        assert searched(f'sublst-B_01h_82MHz_V_{D}', [A, D, K]) == [drop % D], 'the 10-minute scope, the night it searched'
        assert searched(f'sublst-B_01h_82MHz_V_{K}', [D, K]) == [], 'an earlier night is not this unit\'s'
        assert searched('sublst-B_01h_Blue_I', [A, D, K]) == [drop % f'{A},{D}'], 'a whole-cell unit: every night'
        assert searched('sublst-B_01h_82MHz_V', [A, K]) == []
        policy_key('refuse-the-attempt')
        try:
            assert searched(f'sublst-B_01h_82MHz_V_{D}', [D]) == [
                f'searched night(s) excluded now: {D} (the catalog refuses the search: search the cell again)']
        finally:
            policy_key('drop-its-rows')


def test_append_content_tests():
    """The two real content tests on a synthetic 10-minute cell (01h 64 MHz V, one row per night; A is excluded)."""
    from exopipe.phase3.lib.search import tests as ST
    root = os.path.join(fx()['dir'], 'cell')
    rd = f'{root}/transients/Run_T'
    os.makedirs(rd)
    os.makedirs(os.path.dirname(ST.frame_path(root, 'T', '01h', '64MHz', A, 'V')))
    P = '2025-02-01'
    dates = [A + 'T01', A + 'T03', K + 'T01', P + 'T02']

    def table(name, cols, rows):
        with open(f'{rd}/{name}', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, restval='')
            w.writeheader()
            w.writerows(rows)
        return f'{rd}/{name}'
    at = [dict(ra=10.0 + i, dec=40.0, snr=9.0, date=d, lst='01h', stokes='V') for i, d in enumerate(dates)]
    cat = table('master_catalog.csv', ST.CAT_FIELDS, [dict(r, cand_id=f'VS_01h_{r["date"]}_64MHz_{i:04d}', band='64MHz',
                                                           cadence='sublst') for i, r in enumerate(at)])
    table('v_deep_ledger.csv', ST.GLED_COLS, [dict(r, scope='64MHz', final=1) for r in at])
    img = table('v_deep_images.csv', ST.GIMG_COLS, [
        dict(dict.fromkeys(ST.GIMG_COLS, 0), lst='01h', scope='64MHz', stokes='V', date=d, elev_min_deg=25.0) for d in dates])
    for d in dates:
        open(ST.frame_path(root, 'T', '01h', '64MHz', d, 'V'), 'w').close()

    def both(tier='sublst', **ctx):
        r = [fn(path, stokes='V', cell='01h_64MHz', tier=tier, **ctx)
             for fn, path in ((ST.schema_and_backing, cat), (ST.one_row_per_searched_epoch, img))]
        assert r[0][0] == r[1][0], r                          # the two agree
        return r[0][0], [x[2] for x in r]
    with listed():
        ok, det = both(appended=P)
        told = f'; 2 row(s) on 1 earlier night(s) excluded now, dropped by the catalog, not by this append: {A} (2)'
        assert ok and all(d.endswith(told) for d in det), det
        ok, det = both(appended=A)
        assert not ok and all('excludes now' in d and f"['{A}']" in d for d in det), det
        assert not both()[0], 'a search of the whole cell: every night'
        assert not both(appended=None)[0]
        ok, det = both(tier='deep', appended=P)
        assert not ok and all('excludes now' in d and f"['{A}']" in d for d in det), det     # the deep tier: every night
        policy_key('refuse-the-attempt')
        try:
            assert not both(appended=P)[0]
        finally:
            policy_key('drop-its-rows')
        assert ST._excluded_since('01h', '64MHz', [K + 'T01', P + 'T01'], 'sublst', P) == ([], '')
        two = table('two_stokes.csv', ST.GIMG_COLS, [dict(dict.fromkeys(ST.GIMG_COLS, 0), lst='01h', scope='64MHz', stokes=S, date=d,
                                                          elev_min_deg=25.0) for S, d in (('V', P + 'T02'), ('I', A + 'T01'))])
        other = ST.frame_path(root, 'T', '01h', '64MHz', A + 'T01', 'I')
        os.makedirs(os.path.dirname(other))
        open(other, 'w').close()
        det = ST.one_row_per_searched_epoch(two, cell='01h_64MHz', tier='sublst')[2]
        assert 'STALE: Stokes I searched' in det and 'STALE: Stokes V' not in det, det      # each Stokes by its own rows


def test_status_served_rows_without_a_night():
    from exopipe.phase3.lib.status import steps_exclconf as XC
    p = os.path.join(fx()['dir'], 'served.csv')

    def scan(rows):
        with open(p, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['lst', 'date', 'band', 'cand_id'])
            w.writerows(rows)
        return XC.scan_csv((p, 'Run_T', 'served.csv', 'sublst'))
    with listed(), Patch((XC, '_READS', {'sublst': E.PerNight(fx()['list'], gpu_cells=GPU, fresh=True)}),
                         (XC, '_KEYS_OF', lambda r: [(r['lst'], r['date'], r['band'])] if r['date'] else [])):
        hits, n, nk, err = scan([('01h', A + 'T01', '64MHz', 'x'), ('01h', K, '64MHz', 'y'), ('01h', '', '64MHz', 'z')])
        assert ([h['row_id'] for h in hits], n, nk, err) == (['x'], 3, 2, ''), (hits, n, nk, err)
        hits, n, nk, err = scan([('01h', '20250101', '64MHz', 'x'), ('01h', A, '64MHz', 'y'), ('01h', '20250101', '64MHz', 'z'),
                                 ('01h', '2025-1-1', '64MHz', 'w')])
        assert [h['row_id'] for h in hits] == ['y'] and (n, nk) == (4, 4) and err.startswith(
            'served.csv: 2 key(s) not judged, the first: row 1: ') and "'20250101'" in err, (hits, n, nk, err)


TESTS = [test_night_of, test_readers, test_merged_table, test_conformed_table, test_merge_runner, test_merge_runner_by_stokes,
         test_deep_staleness_gate, test_masters_to_rebuild, test_status_loo_units, test_append_content_tests, test_status_served_rows_without_a_night]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'PASS  {t.__name__}')
        except Exception as e:                                              # noqa: BLE001
            failed += 1
            print(f'FAIL  {t.__name__}: {type(e).__name__}: {str(e)[:900]}')
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
