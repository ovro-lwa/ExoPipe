#!/usr/bin/env python3
"""The 10-minute window tie's fallback-bin clamp (lib/catalog/wraps/sublst_pertie_fallback_clamp.py; clv15 fix_ledger
AMEND-20261222-ELEVATION-CONVENTIONS-A4-TENMIN-PERTIE-FALLBACK-BIN-KEY-STAYS-ON-FORMULA-CLAMPED).

The floor is the exact elevation at the window's mid-time; production's sublst_pertie.py keys its untied-row fallback
tables (bins 25-35, 35-50, 50-90 deg) on the nominal-LST formula elevation the tables were derived with. A row the exact
floor admits with a formula elevation below 25 deg got no bin and refused the chain (19h staging,
I1_19h_2025-08-08T05_Red_3290: exact 25.066 deg, formula 24.860 deg). The clamp: a key-less formula elevation in
[23.5, 25.0) deg takes the 25-35 bin; below 23.5 deg the step refuses as an inconsistency (24.0 deg at first; 23.5 deg
after the review of PR 302: the bound in the config comment of catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG).

  test_limits     the env value '<min_deg>,<floor_deg>': two finite numbers, min below floor; else refused
  test_edges      both sides of the 23.5 and 25.0 edges (23.499 refuses, 23.5 and 24.999 take 25-35 and are counted,
                  25.0 is production's own 25-35 and not counted), the other band edges unchanged (34.999, 35.0, 50.0),
                  NaN and above every band keep production's None; with production's module where this node has it,
                  and the 19h row's formula elevation 24.860 deg resolving to a bin of the installed fallback table
                  with at least FALLBACK_MIN_N tied detections
  test_bands_edge the tables' lowest edge: the first band's lower edge, the smallest, equal to the floor given;
                  else refused
  test_census     a stand-in with production's form passes (and production's module where present); a second def,
                  another signature, a decorator, a rebinding, a global statement, a parameter, an import, a loop
                  target, a non-call reference, an argument of a call, an attribute reference, elev_band named outside
                  fallback_key, ELEV_BANDS bound twice or in a function, no main and a syntax error refuse
  test_runner     the runner on a stand-in script: 24.5 deg takes 25-35 (in the process and in a process-pool worker),
                  23.4 deg refuses with the clamp's line, 25.0 deg is production's; table, calib, errmodel and
                  --no-fallback (and its abbreviations) refuse before the script's main runs; no env, a bad env, a
                  census failure, a lowest edge other than the floor and a key function with no key at that edge
                  refuse before main; the script's exit status passes through; the script file is unchanged;
                  production's script loads through it (measure --help)
  test_stage      tier_sublst's window tie (measure, frames) and PERTIE-TEST run the runner with the script first and
                  the clamp env from config (23.5,25.0), the runner's hash recorded; the dry plan names the runner; a
                  clamp refusal refuses the stage with its line; the config key is protected and ruled by the A4 row

Run: python3 tests/test_pertie_fallback_clamp.py, or pytest. Scratch under tempfile.gettempdir() (TMPDIR)."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.core import record  # noqa: E402
from exopipe.phase3.lib.catalog import tier_sublst as CS  # noqa: E402
from exopipe.phase3.lib.catalog.wraps import sublst_pertie_fallback_clamp as W  # noqa: E402

TMP = None
PROD = '/lustre/gh/main/exopipe_ops/sublst_pertie.py'     # production's script, where this node has it
WRAP = CS.pertie_clamp_runner()
A4 = 'AMEND-20261222-ELEVATION-CONVENTIONS-A4-TENMIN-PERTIE-FALLBACK-BIN-KEY-STAYS-ON-FORMULA-CLAMPED'
ENV = {W.ENV: '23.5,25.0'}

try:
    import pytest
except ImportError:         # run as a script
    pytest = None
if pytest is not None:
    @pytest.fixture(autouse=True, scope='module')
    def _scratch():
        global TMP
        TMP = tempfile.mkdtemp(prefix='test_pertie_fallback_clamp_')
        try:
            yield
        finally:
            shutil.rmtree(TMP, ignore_errors=True)


# ---- a data-free stand-in of sublst_pertie.py: production's bands, elev_band and fallback_key verbatim ----
STANDIN = '''#!/usr/bin/env python3
"""stand-in of exopipe_ops sublst_pertie.py (tests/test_pertie_fallback_clamp.py)"""
import argparse, os, sys

ELEV_BANDS = ((25.0, 35.0), (35.0, 50.0), (50.0, 90.01))   # the sub-LST table bands (Gregg 2026-09-27); floor 25 deg


def elev_band(el):
    for lo, hi in ELEV_BANDS:
        if lo <= el < hi:
            return f'{lo:g}-{min(hi, 90):g}'
    return None


def fallback_key(band, el):
    eb = elev_band(el)
    return f'{band}|{eb}' if eb else None


def _worker(el):
    return fallback_key('B', el)


def measure(a):
    for el in a.el:
        print('KEY', el, fallback_key(a.band, el), flush=True)
    if a.pool:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(2) as ex:
            for el, k in zip(a.el, ex.map(_worker, a.el)):
                print('POOL', el, k, flush=True)
    print('MEASURED', len(a.el), flush=True)
    return 0


def main(argv=None):
    with open(os.environ['STANDIN_MARK'], 'a') as f:
        f.write('main ran\\n')
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    m = sp.add_parser('measure')
    m.add_argument('--el', type=float, action='append', default=[]); m.add_argument('--band', default='B')
    m.add_argument('--no-fallback', action='store_true'); m.add_argument('--near-pulsars', action='store_true')
    m.add_argument('--pool', action='store_true')
    sp.add_parser('frames')
    t = sp.add_parser('test'); t.add_argument('rc', type=int)
    sp.add_parser('table'); sp.add_parser('calib'); sp.add_parser('errmodel')
    a = ap.parse_args(argv)
    if a.cmd == 'measure':
        return measure(a)
    if a.cmd == 'test':
        return a.rc
    return 0


if __name__ == '__main__':
    sys.exit(main())
'''


def standin(name, text=STANDIN):
    d = os.path.join(TMP, name)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, 'sublst_pertie.py')
    with open(p, 'w') as f:
        f.write(text)
    return p


def stand_module(text=STANDIN, name='standin_edges'):
    p = standin(name, text)
    spec = importlib.util.spec_from_file_location('sublst_pertie_' + name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def refused(fn, *words):
    try:
        fn()
    except W.Refused as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError(f'not refused (wanted {words})')


def sha256(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


# =====================================================================================================================
def test_limits():
    assert W.limits('24.0,25.0') == (24.0, 25.0) and W.limits(' 24 , 25 ') == (24.0, 25.0)
    for raw in ('', None, '24', '24,25,26', 'a,25', '25,24', '25,25', 'nan,25', '24,inf'):
        refused(lambda: W.limits(raw), W.ENV)
    print('limits: two finite numbers, min below floor; 9 malformed values refused')


def test_edges():
    mod = stand_module()
    seen = []
    f = W.clamp(mod.fallback_key, 25.0, 23.5, seen)
    assert f.__wrapped__ is mod.fallback_key
    # the 25.0 edge: at it, production's own key and no clamp; just below it, the clamp
    assert f('41MHz', 25.0) == '41MHz|25-35' and seen == [], seen
    assert mod.fallback_key('41MHz', 24.999) is None
    assert f('41MHz', 24.999) == '41MHz|25-35' and len(seen) == 1 and seen[0][2] == '41MHz|25-35', seen
    # the 23.5 edge: at it, the clamp; just below it, the refusal (an inconsistency with the exact floor)
    assert f('Red', 23.5) == 'Red|25-35' and len(seen) == 2, seen
    for el in (23.499, 23.0, -5.0):
        try:
            f('Red', el)
            raise AssertionError(f'{el} deg not refused')
        except RuntimeError as e:
            assert 'PERTIE-CLAMP REFUSING' in str(e) and A4 in str(e) and 'below 23.5 deg' in str(e) and 'at most about 1.4 deg' in str(e), str(e)
    assert len(seen) == 2, seen
    # the other edges and the key-less cases are production's
    assert (f('B', 34.999), f('B', 35.0), f('B', 49.999), f('B', 50.0), f('B', 90.0)) == (
        'B|25-35', 'B|35-50', 'B|35-50', 'B|50-90', 'B|50-90')
    for el in (float('nan'), 90.01, 95.0, float('inf')):
        assert f('B', el) is None, el
    assert len(seen) == 2, seen
    print('edges: 23.499 refuses, 23.5 and 24.999 take 25-35 (counted), 25.0 is production\'s (not counted)')
    if os.path.isfile(PROD):
        prod = load_prod()
        seen = []
        f = W.clamp(prod.fallback_key, W.bands_edge(prod.ELEV_BANDS, 25.0), 23.5, seen)
        assert (f('Red', 24.860), f('Red', 25.0), f('Red', 23.5)) == ('Red|25-35',) * 3 and len(seen) == 2, seen
        try:
            f('Red', 23.499)
            raise AssertionError('production: 23.499 deg not refused')
        except RuntimeError as e:
            assert 'PERTIE-CLAMP REFUSING' in str(e)
        with open(prod.FALLBACK_JSON) as fh:
            fb = json.load(fh)
        b = fb['bins'].get('Red|25-35')
        assert b and int(b['n']) >= prod.FALLBACK_MIN_N, (prod.FALLBACK_JSON, b)
        print(f'production: the 19h row (Red, formula 24.860 deg) -> Red|25-35, a bin of {prod.FALLBACK_JSON} with '
              f'n {b["n"]} >= {prod.FALLBACK_MIN_N}')


def load_prod():
    spec = importlib.util.spec_from_file_location('sublst_pertie_prod_test', PROD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bands_edge():
    assert W.bands_edge(((25.0, 35.0), (35.0, 50.0), (50.0, 90.01)), 25.0) == 25.0
    refused(lambda: W.bands_edge(((25.0, 35.0), (35.0, 50.0)), 24.0), 'not the floor 24')
    refused(lambda: W.bands_edge(((35.0, 50.0), (25.0, 35.0)), 25.0), 'lowest edge')
    refused(lambda: W.bands_edge(((24.0, 35.0), (35.0, 50.0)), 25.0), 'not the floor 25')
    for bad in ((), None, (25.0, 35.0), (('a', 35.0),)):
        refused(lambda: W.bands_edge(bad, 25.0), 'ELEV_BANDS')
    print('bands edge: the first, smallest lower edge equal to the floor; 7 other tables refused')


def test_census():
    assert W.census(STANDIN) == [], W.census(STANDIN)
    bad = {
        'a second def': STANDIN + '\ndef fallback_key(band, el):\n    return None\n',
        'another signature': STANDIN.replace('def fallback_key(band, el):', 'def fallback_key(band, el, x=1):'),
        'a decorator': STANDIN.replace('def fallback_key(band, el):', '@staticmethod\ndef fallback_key(band, el):'),
        'a rebinding': STANDIN + '\nfallback_key = lambda band, el: None\n',
        'a global statement': STANDIN + '\ndef g():\n    global fallback_key\n',
        'a parameter': STANDIN + '\ndef g(fallback_key):\n    return fallback_key(1, 2)\n',
        'an import': STANDIN + '\ndef g():\n    from x import fallback_key\n',
        'a loop target': STANDIN + '\nfor fallback_key in ():\n    pass\n',
        'a non-call reference': STANDIN + '\nKEYS = [fallback_key]\n',
        'an argument of a call': STANDIN + '\nKEYS = list(map(fallback_key, (), ()))\n',
        'an attribute reference': STANDIN + '\ndef g():\n    return sys.modules[__name__].fallback_key(1, 2)\n',
        'elev_band outside': STANDIN.replace("print('KEY', el, fallback_key(a.band, el), flush=True)",
                                             "print('KEY', el, elev_band(el), flush=True)"),
        'ELEV_BANDS twice': STANDIN + '\nELEV_BANDS = ((24.0, 35.0),)\n',
        'ELEV_BANDS in a function': STANDIN + '\ndef g():\n    global ELEV_BANDS\n    ELEV_BANDS = ()\n',
        'no main': STANDIN.replace('def main(argv=None):', 'def main2(argv=None):').replace('sys.exit(main())',
                                                                                           'sys.exit(main2())'),
        'a syntax error': STANDIN + '\ndef (\n',
    }
    for what, src in bad.items():
        assert W.census(src), f'{what}: the census passed'
    print(f'census: production\'s form passes; {len(bad)} other forms refused')
    if os.path.isfile(PROD):
        with open(PROD) as f:
            assert W.census(f.read()) == []
        print(f'census: {PROD} passes')


def run_wrap(script, args, env=ENV, mark=None):
    e = {k: v for k, v in os.environ.items() if k != W.ENV}
    e.update(env or {})
    e['STANDIN_MARK'] = mark or os.path.join(os.path.dirname(script), 'mark')
    r = subprocess.run([sys.executable, WRAP, script] + list(args), env=e, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True, timeout=300)
    return r.returncode, r.stdout


def test_runner():
    p = standin('runner')
    mark = os.path.join(os.path.dirname(p), 'mark')
    h = sha256(p)
    rc, out = run_wrap(p, ['measure', '--el', '24.5', '--el', '30', '--el', '25.0', '--pool'])
    assert rc == 0, (rc, out)
    for ln in ('KEY 24.5 B|25-35', 'KEY 30.0 B|25-35', 'KEY 25.0 B|25-35', 'POOL 24.5 B|25-35', 'MEASURED 3',
               'PERTIE-CLAMP start:', 'PERTIE-CLAMP: band B formula elevation 24.5000 deg',
               'PERTIE-CLAMP done: measure: 1 lookup(s) clamped to the lowest bin (formula elevations '
               '24.5000-24.5000 deg)'):
        assert ln in out, (ln, out)
    assert out.splitlines()[-1].startswith('PERTIE-CLAMP done'), out
    # below 23.5 deg: the clamp's refusal stops the script (production: the measure / frames exception)
    rc, out = run_wrap(p, ['measure', '--el', '23.4'])
    assert rc not in (0, 2) and 'PERTIE-CLAMP REFUSING: band B: formula elevation 23.4000 deg is below 23.5 deg' in out \
        and 'PERTIE-CLAMP done' not in out, (rc, out)
    rc, out = run_wrap(p, ['measure', '--el', '23.4', '--pool'])
    assert rc != 0 and 'PERTIE-CLAMP REFUSING' in out, (rc, out)
    # the exit status passes through
    rc, out = run_wrap(p, ['test', '3'])
    assert rc == 3 and 'PERTIE-CLAMP done: test: 0 lookup(s)' in out, (rc, out)
    # refused before the script's main runs
    if os.path.exists(mark):
        os.remove(mark)
    cases = [(['table'], ENV, 'subcommand \'table\''), (['calib'], ENV, 'subcommand \'calib\''),
             (['errmodel'], ENV, 'subcommand \'errmodel\''), ([], ENV, 'subcommand None'),
             (['measure', '--no-fallback'], ENV, 'a derivation run'), (['measure', '--no-f'], ENV, 'a derivation run'),
             (['frames', '--el', '30', '--no'], ENV, 'a derivation run'),
             (['measure', '--el', '30'], {}, W.ENV), (['measure', '--el', '30'], {W.ENV: '25,24'}, W.ENV),
             (['measure', '--el', '30'], {W.ENV: '24.0,24.0'}, W.ENV)]
    for args, env, word in cases:
        rc, out = run_wrap(p, args, env=env)
        assert rc == 2 and 'PERTIE-CLAMP REFUSING' in out and word in out, (args, env, rc, out)
    assert not os.path.exists(mark), 'the script ran on a refused call'
    rc, out = run_wrap(p, ['measure', '--el', '30', '--near-pulsars'])
    assert rc == 0 and os.path.exists(mark), (rc, out)
    os.remove(mark)
    # a census failure, and a lowest edge other than the floor, refuse before main
    q = standin('runner_census', STANDIN + '\nKEYS = [fallback_key]\n')
    rc, out = run_wrap(q, ['measure', '--el', '24.5'])
    assert rc == 2 and 'the clamp does not hold' in out and 'callee of a call' in out, (rc, out)
    qc = q
    q = standin('runner_edge', STANDIN.replace('ELEV_BANDS = ((25.0, 35.0)', 'ELEV_BANDS = ((24.0, 35.0)'))
    rc, out = run_wrap(q, ['measure', '--el', '24.5'])
    assert rc == 2 and 'lowest edge is 24.0' in out, (rc, out)
    rc, out = run_wrap(p, ['measure', '--el', '24.5'], env={W.ENV: '24.0,26.0'})
    assert rc == 2 and 'not the floor 26' in out, (rc, out)
    # a script whose key function gives no key AT the lowest edge (lower edges exclusive) refuses before main: the clamp
    # would otherwise hand the gap rows production's None
    qn = standin('runner_nokey', STANDIN.replace('        if lo <= el < hi:', '        if lo < el <= hi:'))
    rc, out = run_wrap(qn, ['measure', '--el', '24.5'])
    assert rc == 2 and 'gives no key at the lowest edge 25' in out and 'MEASURED' not in out, (rc, out)
    assert not any(os.path.exists(os.path.join(os.path.dirname(x), 'mark')) for x in (p, qc, q, qn)), 'main ran'
    assert sha256(p) == h, 'the script changed'
    print('runner: 24.5 deg -> 25-35 (process and pool worker), 23.4 deg refuses, 25.0 deg production\'s; 10 calls '
          'refused before main; census, edge and no-key-at-the-edge refusals; exit status passed; script unchanged')
    if os.path.isfile(PROD):
        h = sha256(PROD)
        rc, out = run_wrap(PROD, ['measure', '--help'])
        assert rc == 0 and 'PERTIE-CLAMP start' in out and 'usage: sublst_pertie.py measure' in out, (rc, out[-2000:])
        rc, out = run_wrap(PROD, ['table', 'x', 'y'])
        assert rc == 2 and 'PERTIE-CLAMP REFUSING' in out, (rc, out)
        assert sha256(PROD) == h
        print(f'runner: {PROD} loads through it (measure --help), its table refused')


# ---- tier_sublst: the window tie and PERTIE-TEST through the runner ----
def _ctx(dry=False):
    from exopipe.phase3.config import CFG
    said = []
    U = os.path.join(TMP, 'stage_U')
    os.makedirs(U, exist_ok=True)
    c = types.SimpleNamespace(PERTIE_SHARDS=3, PERTIE_WORKERS=4, PERTIE_TEST_PIXELS=40, PERTIE_TEST_LIGHTCURVES=5,
                              ASTROM_FRAME_TEST_SCREENS=8,
                              PERTIE_FALLBACK_CLAMP_MIN_DEG=CFG.catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG,
                              ELEV_FLOOR_DEG=CFG.catalog_sublst.ELEV_FLOOR_DEG)
    o = types.SimpleNamespace(U=U, c=c, lst='19h', pt=os.path.join(U, 'pertie'), stack_root='/stacks',
                              parents='/parents',
                              scratch=None, dry=dry, py={'default': 'py-default', 'flow': 'py-flow'},
                              opsc=lambda n: os.path.join('/ops', n), roots_csv='/roots.csv', builds=('noveto', 'veto'),
                              cmp_catalog=os.path.join(TMP, 'stage_cmp'), chain_log=os.path.join(U, 'chain.log'),
                              env=lambda **e: dict(SUBLST_LST='19h', **e),
                              chain_env=lambda **e: dict(SUBLST_LST='19h', **{k: str(v) for k, v in e.items()}),
                              log=types.SimpleNamespace(say=said.append, path=os.path.join(U, 'catalogs.log')),
                              chainlog=types.SimpleNamespace(say=said.append))
    st = types.SimpleNamespace(inputs=[], notes=[], code=[], outputs=[], checks=[], meta={})
    s = types.SimpleNamespace(inp=lambda *a: st.inputs.extend(a), code=lambda *a: st.code.append(a),
                              out=lambda p, c_, **k: st.outputs.append((p, c_, k)),
                              u=types.SimpleNamespace(note=st.notes.append, meta=st.meta,
                                                      check=lambda *a, **k: st.checks.append((a, k))))
    return o, s, st, said


def _run(fn, o, s, tails):
    """``fn`` with tier_sublst.call stubbed: the n-th call returns tails[n] (ok, text)."""
    calls = []

    def fake(ctx, s_, target, args, python='default', **k):
        # a call beyond the given tails (a stage that went on where it should have refused) returns a run with no line at
        # all: the caller's check then fails on what it asserts (the refusal, the call count), never on an IndexError here
        ok, text = tails[len(calls)] if len(calls) < len(tails) else (True, '')
        calls.append((target, list(args), python, k.get('env')))
        return types.SimpleNamespace(ok=ok, rc=0 if ok else 1, tail=text)
    keep = CS.call
    CS.call = fake
    plan = []
    try:
        fn(o, s, plan)
        return 'returned', calls, plan
    except record.Refusal as e:
        return e, calls, plan
    finally:
        CS.call = keep


def test_stage():
    from exopipe.phase3.config import CFG, ConfigRefusal
    from exopipe.phase3.core import ledger
    c = CFG.catalog_sublst
    assert c.PERTIE_FALLBACK_CLAMP_MIN_DEG == 23.5 and c.ELEV_FLOOR_DEG == 25.0
    assert CS.pertie_clamp_env(c) == {W.ENV: '23.5,25.0'} == ENV, CS.pertie_clamp_env(c)
    assert 'PERTIE_FALLBACK_CLAMP_MIN_DEG' in c.PROTECTED_KEYS and A4 in c.RULED['PERTIE_FALLBACK_CLAMP_MIN_DEG']
    try:
        CFG.apply_override_strings(['catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG=20.0'])
        raise AssertionError('the clamp limit was overridden')
    except ConfigRefusal:
        pass
    finally:
        CFG.reset()
        CFG.authorize()
    if os.path.isfile(CFG.paths.FIX_LEDGER):
        assert ledger.has_id(A4, CFG.paths.FIX_LEDGER)
    assert WRAP == os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'catalog', 'wraps',
                                'sublst_pertie_fallback_clamp.py') \
        and os.path.isfile(WRAP)
    # the window tie: measure ('default') and frames ('flow') through the runner, the script first, the clamp env
    o, s, st, said = _ctx()
    done_m = ('PERTIE-CLAMP done: measure: 1 lookup(s) clamped to the lowest bin (formula elevations '
              '24.8600-24.8600 deg)')
    done_f = 'PERTIE-CLAMP done: frames: 0 lookup(s) clamped to the lowest bin'
    how, calls, plan = _run(CS.st_tie_pulsars, o, s, [(True, 'x\n2026-12-22T00:00:00Z MEASURED 240 rows\n' + done_m),
                                                       (True, '2026-12-22T00:00:00Z FRAMES-DONE x\n' + done_f)])
    assert how == 'returned', how
    script = '/ops/sublst_pertie.py'
    common = ['--lst', '19h', '--out', o.pt, '--stack-root', '/stacks', '--parents', '/parents']
    m_args = ['measure'] + common + ['--shards', '3', '--rows', 'master_catalog.csv', '--near-pulsars']
    f_args = ['frames'] + common + ['--workers', '4', '--shards', '3', '--rows', 'master_catalog.csv', '--near-pulsars']
    assert [(t, a, p) for t, a, p, _e in calls] == [(WRAP, [script] + m_args, 'default'),
                                                     (WRAP, [script] + f_args, 'flow')], calls
    assert all(e[W.ENV] == '23.5,25.0' and e['SUBLST_LST'] == '19h' for *_x, e in calls), calls
    assert st.code == [(WRAP, script)], st.code
    assert done_m in st.notes and done_f in st.notes and done_m in said, (st.notes, said)
    assert st.meta.get('pertie_clamp') == [done_m, done_f], st.meta
    assert all(WRAP + ' ' + script in ln for ln in plan) and '23.5,25.0' in plan[0], plan
    # a runner that ends without its done line (measure, then frames) refuses the stage: the clamp is not proven applied;
    # its start line alone is no proof
    start = (f'PERTIE-CLAMP start: {script} measure; untied-row fallback bin key on the formula elevation, a key-less elevation '
             f'in [23.5, 25) deg takes the lowest bin, below 23.5 deg refuses ({A4})\n')
    for k, tails in ((1, [(True, 'x\n2026-12-22T00:00:00Z MEASURED 240 rows\n')]),
                     (1, [(True, start + '2026-12-22T00:00:00Z MEASURED 240 rows\n')]),
                     (2, [(True, 'x\n2026-12-22T00:00:00Z MEASURED 240 rows\n' + done_m),
                          (True, start.replace('measure', 'frames') + '2026-12-22T00:00:00Z FRAMES-DONE x\n')]),
                     (2, [(True, 'x\n2026-12-22T00:00:00Z MEASURED 240 rows\n' + done_m),
                          (True, '2026-12-22T00:00:00Z FRAMES-DONE x\n')])):
        o, s, st, said = _ctx()
        how, calls, _plan = _run(CS.st_tie_pulsars, o, s, tails)
        assert isinstance(how, record.Refusal) and 'no PERTIE-CLAMP done line' in str(how) and len(calls) == k \
            and 'pertie_clamp' not in st.meta, (k, how, calls, st.meta)
    # a clamp refusal refuses the stage with its line; frames never runs
    o, s, st, said = _ctx()
    tail = 'Traceback\nRuntimeError: PERTIE-CLAMP REFUSING: band Red: formula elevation 23.4000 deg is below 23.5 deg\n'
    how, calls, _plan = _run(CS.st_tie, o, s, [(False, tail)])
    assert isinstance(how, record.Refusal) and 'S-G11 window tie measure' in str(how) \
        and 'PERTIE-CLAMP REFUSING' in str(how) and len(calls) == 1, (how, calls)
    # the dry form plans the runner and calls nothing
    o, s, st, _said = _ctx(dry=True)
    how, calls, plan = _run(CS.st_tie_pulsars, o, s, [])
    assert how == 'returned' and not calls and len(plan) == 2 and all(WRAP in ln for ln in plan), (calls, plan)
    # PERTIE-TEST (T2 re-derives the fallback key) through the runner, the 'flow' interpreter, the clamp env
    o, s, st, said = _ctx()
    how, calls, plan = _run(CS.st_test, o, s, [(False, 'PERTIE-TEST FAILED T2 x\n')])
    t_args = ['test', o.U, '--pixels', '40', '--lightcurves', '5']
    assert isinstance(how, record.Refusal) and 'S-G21' in str(how) and len(calls) == 1, (how, calls)
    t, a, p, e = calls[0]
    assert (t, a, p) == (WRAP, ['/ops/sublst_pertie.py'] + t_args, 'flow') and e[W.ENV] == '23.5,25.0' \
        and e['P3_TENMIN_PERTIE'] == os.path.join(o.pt, 'pertie_detections.csv'), calls
    assert st.code == [(WRAP, '/ops/sublst_pertie.py', '/ops/astrom_frame.py')], st.code
    assert WRAP + ' /ops/sublst_pertie.py test' in plan[0], plan
    print('stage: measure, frames and PERTIE-TEST through the runner with 23.5,25.0; a missing done line refuses, the '
          'done lines in the step\'s metadata; refusal and dry plan; config '
          'protected and ruled by the A4 row')


TESTS = [test_limits, test_edges, test_bands_edge, test_census, test_runner, test_stage]


def main():
    global TMP
    TMP = tempfile.mkdtemp(prefix='test_pertie_fallback_clamp_')
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f'PASS  {t.__name__}', flush=True)
            except Exception as e:                 # noqa: BLE001
                failed += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
