#!/usr/bin/env python3
"""STANDING TEST - the size / axis rule's product PER STOKES (search_detect / search_sublst SIZE_ENVELOPE_V, SIZE_ENVELOPE_V_MD5;
data-free).

Rulings: R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS (5):
"the cut in size should be data driven! you measure the transient in Stokes V, but it's size is placed in the context of
statistical data on Stokes I sources."; switched on in both tiers by R-GREGG-20261225-THIRTEEN-ANSWERS-... (6), "Yes".
Checks:
  1. the two pulsar products: the bytes the config pins, Stokes V only, both band classes the same limits,
     non-increasing with S/N, where they come from; their script on a small table (which rows count, bins joined, the running
     maximum, the same bytes twice); AS COMMITTED Stokes V names them, Stokes I its own, and the deep tier alone judges the
     attempts of the injections' product again;
  2. ONE PRODUCT FOR BOTH (before the switch): the environment, the record, the refusals and the catalog's record are
     the ones of one product, for either Stokes or both;
  3. SWITCHED ON, the search (nothing judged again): Stokes I unchanged; a Stokes V child gets the new product, its step pins and lists it; a Stokes V
     attempt of the old product refuses an append (both products named) and its run directory another product; both Stokes in one
     run refuse; the 15 LSTs of production's rule are untouched; no step asks for both: every call under exopipe/ names one
     Stokes, and an hour's search and catalog steps, walked, ask for one at a time;
  4. SWITCHED ON, the catalogs (deep merge and check, 10-minute S-G7, the deep omission's G12): one product per Stokes passes;
     two within a Stokes, two rules, the products exchanged or a Stokes V attempt of the old product refuse; a frozen build is
     pinned to its own Stokes' product; production's merge gate runs under wraps/merge_size_rule.py, which lets the md5 differ
     between the Stokes and by nothing else, and only then (its copy here is production's function, compared on the host);
  5. a missing product, another md5, one without Stokes V, a non-finite or non-positive limit refuse;
  6. no --set reaches the keys, with an allowance key or without;
  7. JUDGED AGAIN (as committed, deep Stokes V): an attempt of the superseded product takes an append under its own product and
     no fresh search does; the catalog counts it with the configured product and says so, its merge gate lets it pass, and
     production's conformance or fork, which would not judge it, refuses the merge; the verdict from the recorded values is the
     search's own, a value lacking refuses (the check itself: tests/test_conform_check.py).
Run:  python tests/test_size_limits_stokes.py [test_name ...]
"""
import ast
import contextlib
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tools'))

from exopipe.phase3.config import CFG, ConfigRefusal     # noqa: E402
from exopipe.phase3.lib.search import size_rule as SZ     # noqa: E402

SEC = {'deep': 'search_detect', '10min': 'search_sublst'}
OLD = {'deep': ('exopipe/common/size_envelope_deep.json', 'e184ac13f6eb2606ac966311cf3394a2'),
       '10min': ('exopipe/common/size_envelope_sublst.json', '7e7da6dfcda065d8379e104d74d064fb')}
NEW = {'deep': ('exopipe/common/size_limits_v_deep.json', 'e8d85cd0708f42cb3f3b4cb814a1fa1f'),
       '10min': ('exopipe/common/size_limits_v_sublst.json', 'cc050e30e44a4d568a41195813f030ab')}
FULL = {'deep': 'off', '10min': 'rule'}                       # the size test of the deep Full band (search_detect.FULL_BAND_SIZE)
LST = {'deep': None, '10min': '13h'}                          # 13h: the envelope rule at 10 minutes
FRAMES = {'deep': {'MASTER_GEN': 'ivw-mean-v3', 'REFINE_X2': True},
          '10min': {'ARM': 'B', 'REFINE_X2': False, 'MASTER_GEN': 'ivw-mean-v3'}}
AGAIN = (OLD['deep'],)                                        # search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN
PRODUCTION = ['%02dh' % h for h in range(24) if h not in (13, 14, 15, 16, 18, 19, 20, 21, 23)]


def _scratch():
    r = os.environ.get('EXOPIPE3_TEST_SCRATCH') or tempfile.gettempdir()
    os.makedirs(r, exist_ok=True)
    return tempfile.mkdtemp(prefix='test_size_limits_stokes_', dir=r)


def _refuses(fn, what, *words, exc=Exception):
    try:
        fn()
    except exc as e:
        said = str(getattr(e, 'reason', e))                   # conform_check.Refused exits 2 and holds its words in .reason
        for w in words:
            assert w in said, f'{what}: {w!r} not in the refusal {said}'
        return said
    raise AssertionError(f'{what}: not refused')


@contextlib.contextmanager
def _patched(*triples):
    saved = [(o, a, getattr(o, a)) for o, a, _v in triples]
    for o, a, v in triples:
        setattr(o, a, v)
    try:
        yield
    finally:
        for o, a, v in reversed(saved):
            setattr(o, a, v)


def _switched(v=None, again=()):
    """Stokes V judged by the products from pulsars (or by ``v`` = {cadence: (path, md5)}), as a commit to the config would, and
    the attempts of the superseded products ``again`` judged again by the deep catalog."""
    v = dict(NEW, **(v or {}))
    return _patched((CFG.search_detect, 'SIZE_ENVELOPE_V_JUDGED_AGAIN', again),
                    *[(getattr(CFG, SEC[c]), k, x) for c in SEC for k, x in zip(('SIZE_ENVELOPE_V', 'SIZE_ENVELOPE_V_MD5'), v[c])])


def _one_product():
    """One product for both Stokes: the configuration before the switch."""
    return _switched(OLD)


@contextlib.contextmanager
def _environ(env=None):
    """The process environment without the rule's variables, plus ``env``."""
    keys = (SZ.RULE_ENV, SZ.ENVELOPE_ENV, SZ.ENVELOPE_MD5_ENV, SZ.FULL_BAND_ENV, SZ.MEMBER_ENV)
    keep = {k: os.environ.pop(k, None) for k in keys}
    os.environ.update(env or {})
    try:
        yield
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def _record(c, prod):
    """The record of a run under the envelope rule and one product, written out (as d678854d wrote it)."""
    return dict(rule='envelope', envelope=os.path.basename(prod[0]), md5=prod[1], version='size-rule-3',
                ruling='R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS', full_band_size=FULL[c])


def _run(root, name, rec, label='X'):
    """An attempt <root>/<name> with a searched run directory; ``rec`` its size_rule.json (None: production's, no record)."""
    rd = os.path.join(root, name, 'transients', f'Run_{label}')
    os.makedirs(rd)
    open(os.path.join(rd, 'v_deep_ledger.csv'), 'w').close()
    if rec is not None:
        with open(os.path.join(rd, SZ.RUN_RECORD), 'w') as fh:
            json.dump(rec, fh)
    return rd


# ---- 1. the products and their script -----------------------------------------------------------------------------------------

def test_the_products():
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'config', 'steps', 'search.py')).read()
    for c, bins, rows in (('deep', 7, 909), ('10min', 9, 2485)):
        env = SZ.Envelope.load(SZ.resolve(NEW[c][0]), NEW[c][1]).require('V')
        assert NEW[c][0] in src and NEW[c][1] in src, f'the config names the product and its md5: {NEW[c]}'
        keys = [k for k in env.cal if k != 'provenance']
        assert len(keys) == 2 * bins and all(k.startswith(('V_low_', 'V_high_')) for k in keys), keys
        assert {k[6:]: env.cal[k] for k in keys if k[:6] == 'V_low_'} == {k[7:]: env.cal[k] for k in keys if k[:7] == 'V_high_'}
        for q in SZ.QUANTILE_KEYS:
            v = [x for _, x in env.points('V', 'high', q)]
            assert len(v) == bins and v == sorted(v, reverse=True), (c, q, v)
        _refuses(lambda: env.require(), f'{c}: the pulsar product has no Stokes I', 'I low', exc=SZ.RuleRefusal)
        p = env.cal['provenance']
        assert p['rows'] == rows == sum(b[2] for b in p['bins']) == sum(p['rows_per_pulsar'].values()), p['rows']
        assert 'R-GREGG-20261222-ELEVEN-ANSWERS' in p['ruling'] and len(p['source_sha256']) == 64, p
        # the ends, as fitted from the pulsar tables (S/N, size limit, axis limit, in beams)
        lo, hi = [(s, env.value('V', 'high', s, 'eff_q99'), env.value('V', 'low', s, 'axis_q99'))
                  for s in (env.points('V', 'high', 'eff_q99')[i][0] for i in (0, -1))]
        want = {'deep': ((4.665, 3.824, 4.976), (21.605, 1.293, 1.440)), '10min': ((3.172, 4.688, 6.391), (19.155, 1.236, 1.207))}
        for got, w in zip((lo, hi), want[c]):
            assert all(abs(g - x) < 6e-4 for g, x in zip(got, w)), (c, got, w)


def test_the_script():
    import size_limits_from_pulsars as SL
    d = _scratch()
    try:
        cols = ['stokes', 'band', 'cls', 'veto', 'fit', 'rule_snr', 'rule_eff', 'rule_axis', 'target']
        row = dict(stokes='I', band='46MHz', cls='high', veto='', fit='ok', rule_snr=4.0, rule_eff=2.0, rule_axis=2.0, target='A')
        rows = [dict(row, rule_snr=2.5 + 0.001 * i, rule_eff=1 + 0.01 * i) for i in range(70)]          # 2-3.5: 70 rows
        rows += [dict(row, rule_eff=9.0, cls='low')] * 5                                                # 3.5-4.5: 5 rows ...
        rows += [dict(row, rule_snr=4.6, rule_axis=5.0)] * 60                                           # ... join 4.5-5
        rows += [dict(row, rule_snr=30, rule_eff=1 + 0.002 * i, rule_axis=1 + 0.001 * i, target='B') for i in range(60)]  # last bin
        left = [dict(row, stokes='V'), dict(row, fit='no'), dict(row, band='Full'), dict(row, veto='mstruct_I'),
                dict(row, veto='mstruct_I', fit='no'),                                                  # not fitted because removed
                dict(row, rule_eff=-0.1), dict(row, rule_snr=1.9)]                                      # none of these counts
        p = os.path.join(d, 'rows.csv')
        with open(p, 'w', newline='') as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            w.writerows(left + rows)
        assert SL.main(['deep', '--rows', p, '--out', d]) == 0
        out = os.path.join(d, 'size_limits_v_deep.json')
        first = open(out, 'rb').read()
        cal = json.loads(first)
        pr = cal.pop('provenance')
        assert (pr['rows'], pr['rows_per_pulsar'], pr['rows_per_band_class']) == (195, {'A': 135, 'B': 60}, {'high': 190, 'low': 5})
        assert pr['rows_left_out'] == {'the deep Full band': 1, 'removed by the structure test': 2, 'no fit': 1,
                                       '1 sigma size error above the size': 1, 'S/N below 2': 1}, pr['rows_left_out']
        assert [b[2] for b in pr['bins']] == [70, 65, 60], pr['bins']
        assert set(cal) == {f'V_{c}_{s}' for c in ('low', 'high') for s in ('2.5345', '4.6', '30')}, sorted(cal)
        import numpy as np
        top = float(np.percentile([9.0] * 5 + [2.0] * 60, 99))
        want = {'2.5345': (top, 5.0), '4.6': (top, 5.0), '30': (1.11682, 1.05841)}   # the first bin takes the larger limits above
        for s, (e, a) in want.items():
            for c in ('low', 'high'):
                got = cal[f'V_{c}_{s}']
                assert abs(got['eff_q99'] - e) < 1e-12 and abs(got['axis_q99'] - a) < 1e-12, (c, s, got, e, a)
        SL.main(['deep', '--rows', p, '--out', d])
        assert open(out, 'rb').read() == first, 'the same bytes for the same table'
        SZ.Envelope.load(out).require('V')
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_committed():
    for c, sec in SEC.items():
        s = getattr(CFG, sec)
        assert (s.SIZE_ENVELOPE, s.SIZE_ENVELOPE_MD5) == OLD[c] and (s.SIZE_ENVELOPE_V, s.SIZE_ENVELOPE_V_MD5) == NEW[c], sec
        assert 'R-GREGG-20261225-THIRTEEN-ANSWERS' in s.RULED['SIZE_ENVELOPE_V'][0], s.RULED['SIZE_ENVELOPE_V']
        assert SZ.two_products(c) and SZ.product_envelope(c, 'V').md5 == NEW[c][1], sec
        assert SZ.judged_again(c, 'I') == SZ.judged_again(c, 'IV') == {}, sec
    assert CFG.search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN == AGAIN and SZ.judged_again('deep', 'V') == {AGAIN[0][1]: AGAIN[0][0]}
    assert SZ.judged_again('10min', 'V') == {}, 'the 10-minute cells are searched again'


# ---- 2. one product for both, as before the switch ----------------------------------------------------------------------------

def test_one_product():
    with _one_product():
        _one_product_checks()


def _one_product_checks():
    from exopipe.phase3.lib.search import deep_step
    d = _scratch()
    try:
        for c, sec in SEC.items():
            s = getattr(CFG, sec)
            assert (s.SIZE_ENVELOPE, s.SIZE_ENVELOPE_MD5) == (s.SIZE_ENVELOPE_V, s.SIZE_ENVELOPE_V_MD5) == OLD[c], sec
            assert not SZ.two_products(c)
            env = {SZ.RULE_ENV: 'envelope', SZ.ENVELOPE_ENV: SZ.resolve(OLD[c][0]), SZ.ENVELOPE_MD5_ENV: OLD[c][1]}
            if c == 'deep':
                env.update({SZ.MEMBER_ENV: '5.0,7.0', SZ.FULL_BAND_ENV: 'off'})
            rec = _record(c, OLD[c])
            a, b = _run(d, c + '_a', rec), _run(d, c + '_b', rec)
            other = _run(d, c + '_other', _record(c, NEW[c]))
            for st in ('I', 'V', 'IV'):
                assert SZ.step_env_for(c, FRAMES[c], lst=LST[c], stokes=st) == env, (c, st)
                assert SZ.configured_record(c, LST[c], st) == rec, (c, st)
                for e in ({}, env):
                    with _environ(e):
                        assert SZ.run_record(SZ.engine_rule(c, LST[c], st)) == rec, (c, st, e)
                assert deep_step.base_size_refusal(os.path.join(d, c + '_a'), 'X', c, LST[c], stokes=st) is None
            # the catalog's record and refusals are those of one_rule with the one configured record, whatever the Stokes
            want = SZ.configured_record(c, LST[c])
            assert SZ.one_rule_of(c, [('I', a), ('V', b)], lst=LST[c]) == rec == SZ.record_of(rec, 'V') == SZ.record_of(rec, 'I')
            assert SZ.one_rule_of(c, [], lst=LST[c]) == SZ.one_rule([], want=want)
            assert SZ.one_rule_of(c, [], check=False) == SZ.run_record(None)
            for runs in ([('I', a), ('V', other)], [('I', other), ('V', other)]):
                assert (_refuses(lambda: SZ.one_rule_of(c, runs, lst=LST[c], what='w'), c)
                        == _refuses(lambda: SZ.one_rule([r for _, r in runs], want=want, what='w'), c))
            # one product for both must hold both Stokes, whichever is searched
            with _patched((s, 'SIZE_ENVELOPE', NEW[c][0]), (s, 'SIZE_ENVELOPE_MD5', NEW[c][1])), _switched():
                for st in ('I', 'V'):
                    _refuses(lambda: SZ.step_env_for(c, FRAMES[c], lst=LST[c], stokes=st), f'{c} {st}', 'I low')
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 3. switched on: the search -----------------------------------------------------------------------------------------------

def test_switched_the_search():
    from exopipe.phase3.core import legacy
    from exopipe.phase3.lib.search import deep_step, tier_sublst as TS
    d = _scratch()
    try:
        with _one_product():
            before = {c: SZ.step_env_for(c, FRAMES[c], lst=LST[c], stokes='I') for c in SEC}
        with _switched(), _patched((legacy, 'interpreter', lambda name: name)):     # CI has no site file
            for c in SEC:
                assert SZ.two_products(c)
                assert SZ.step_env_for(c, FRAMES[c], lst=LST[c], stokes='I') == before[c], f'{c}: Stokes I unchanged'
                v = SZ.step_env_for(c, FRAMES[c], lst=LST[c], stokes='V')
                assert v == dict(before[c], **{SZ.ENVELOPE_ENV: SZ.resolve(NEW[c][0]), SZ.ENVELOPE_MD5_ENV: NEW[c][1]}), (c, v)
                for st, prod in (('I', OLD[c]), ('V', NEW[c])):
                    assert SZ.configured_record(c, LST[c], st) == _record(c, prod), (c, st)
                    for e in ({}, SZ.step_env_for(c, FRAMES[c], lst=LST[c], stokes=st)):
                        with _environ(e):
                            env = SZ.engine_rule(c, LST[c], st)
                            assert SZ.run_record(env) == _record(c, prod), (c, st, e)
                            _refuses(lambda: SZ.engine_rule(c, LST[c], 'IV'), f'{c}: both Stokes in one run', OLD[c][0],
                                     NEW[c][0], 'one Stokes per run')
                    # a driver that hands every child one product: the child of the other Stokes refuses, both named
                    hands, wants, other = (OLD[c], NEW[c], 'V') if st == 'I' else (NEW[c], OLD[c], 'I')
                    with _environ(SZ.step_env('envelope', *hands, need=st)):
                        _refuses(lambda: SZ.engine_rule(c, LST[c], other), f'{c}: Stokes {other} handed the other product',
                                 *hands, *wants, f'judges Stokes {other} at the {c} cadence', exc=SZ.RuleRefusal)
                    # an attempt of each product: appended to under its own Stokes' product only, both named otherwise
                    att = os.path.join(d, f'{c}_{st}')
                    rd = _run(d, f'{c}_{st}', _record(c, prod))
                    assert deep_step.base_size_refusal(att, 'X', c, LST[c], stokes=st) is None, (c, st)
                    w = deep_step.base_size_refusal(att, 'X', c, LST[c], stokes='V' if st == 'I' else 'I')
                    assert w and OLD[c][1][:12] in w and NEW[c][1][:12] in w, w
                    assert SZ.write_run_record(rd, env) == _record(c, prod)
                old = os.path.join(d, f'{c}_I', 'transients', 'Run_X')
                _refuses(lambda: SZ.write_run_record(old, env), f'{c}: a V search into a run directory of the old product',
                         OLD[c][1][:12], NEW[c][1][:12], exc=SZ.RuleRefusal)
                # a 46 MHz detection of S/N 7.4 and 1.9 beams (allowed by the pulsars: 1.68 deep, 1.54 at 10 minutes) is
                # removed by the pulsars' limits, not by the injections'
                det = dict(ok=True, snr=7.4, eff=1.9, axis=1.2)
                got = {n: SZ.size_verdict(SZ.Envelope.load(SZ.resolve(p[0]), p[1]), 'V', '46MHz', det)
                       for n, p in (('old', OLD[c]), ('new', NEW[c]))}
                assert (got['old'][0], got['new'][0]) == ('', 'gaussfit-size'), got
            # the steps: the child's environment, the pinned input, the 10-minute step's plan
            for st, prod in (('I', OLD['deep']), ('V', NEW['deep'])):
                assert deep_step.engine_env(d, d, d, 'X', d, d, stokes=st)[SZ.ENVELOPE_MD5_ENV] == prod[1], st
                pin = [x for x in deep_step.pinned_inputs(st) if x[0].startswith('size envelope')]
                assert len(pin) == 1 and pin[0][1] == SZ.resolve(prod[0]) and pin[0][2] and prod[1][:8] in str(pin[0][3]), pin
            for st, prod in (('I', OLD['10min']), ('V', NEW['10min'])):
                env = TS.engine_env(dict(label='SLST13B', arm='B', lst='13h', stokes=st), d, d)
                assert env[SZ.ENVELOPE_MD5_ENV] == prod[1] and env[SZ.ENVELOPE_ENV] == SZ.resolve(prod[0]), (st, env)
            _refuses(lambda: TS.engine_env(dict(label='SLST13B', arm='B', lst='13h'), d, d), 'a plan without its Stokes')
            for fn in (deep_step.size_rule_env, lambda: deep_step.engine_env(d, d, d, 'X', d, d)):
                _refuses(fn, 'a deep child without its Stokes', 'one Stokes per run')
            # the LSTs of production's rule: no product, both Stokes alike, an attempt without a record is their own
            prod_att = os.path.join(d, 'production')
            _run(d, 'production', None)
            assert len(PRODUCTION) == 15
            for L in PRODUCTION:
                for st in ('I', 'V', 'IV'):
                    assert SZ.step_env_for('10min', FRAMES['10min'], lst=L, stokes=st) == {SZ.RULE_ENV: 'production'}, (L, st)
                    assert SZ.configured_record('10min', L, st) == SZ.run_record(None), (L, st)
                    with _environ():
                        assert SZ.engine_rule('10min', L, st) is None, (L, st)
                    assert deep_step.base_size_refusal(prod_att, 'X', '10min', L, stokes=st) is None, (L, st)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# The functions that ask for ONE product and refuse both Stokes once each has its own, and the functions that hand them a Stokes.
ASKS = {'search/size_rule.py': ('product', 'product_envelope', 'append_product', 'covered', 'configured', 'step_env_for', 'engine_rule', 'configured_record'),
        'search/deep_step.py': ('size_rule_env', 'pinned_inputs', 'base_size_refusal', 'engine_env'),
        'search/deep_search.py': ('run_deep_cell',)}
# What their callers pass: the Stokes of one unit, or a parameter that carries it
ONE = {'stokes', 'item.stokes', 'st', 'S', "'I'", "'V'", "plan.get('stokes', 'IV')", "spec['stokes']", "a['stokes']"}
LIB = os.path.join(REPO, 'exopipe', 'phase3', 'lib')


def _calls(path, position):
    """[(function, what it is passed as the Stokes)] of a source file's calls of ASKS; None: nothing is passed."""
    src = open(path).read()
    out = []
    for scope in [n for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.FunctionDef, ast.Module))]:
        inner = {id(x) for f in ast.walk(scope) if isinstance(f, ast.FunctionDef) and f is not scope for x in ast.walk(f)}
        mine = [n for n in ast.walk(scope) if id(n) not in inner]
        kw = {n.targets[0].id: n.value.keywords for n in mine if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
              and isinstance(n.targets[0], ast.Name)}                                      # kw = dict(stokes=...); f(**kw)
        for n in [n for n in mine if isinstance(n, ast.Call)]:
            name = getattr(n.func, 'attr', getattr(n.func, 'id', ''))
            if name not in position or (name == 'engine_env' and not path.endswith('search/deep_step.py')):
                continue                                           # another module's engine_env is its own (10 minutes: by plan)
            named = [k for k in n.keywords if k.arg] + [k for x in n.keywords if not x.arg for k in kw.get(x.value.id, ())]
            got = [k.value for k in named if k.arg == 'stokes'] or n.args[position[name]:position[name] + 1]
            out.append((name, ast.get_source_segment(src, got[0]) if got else None))
    return out


def test_no_step_asks_for_both_stokes():
    """The per-hour chain searches and catalogs both Stokes in one step, one engine process per cell and Stokes. A call that asks
    for the product of both refuses once switched on, so: every call in the package names one Stokes (from the source), and the
    units of the chain's two search steps and the catalogs' checks ask for one at a time (watched, both products configured)."""
    position = {}
    for p, names in ASKS.items():
        defs = {n.name: [a.arg for a in n.args.args] for n in ast.parse(open(os.path.join(LIB, p)).read()).body
                if isinstance(n, ast.FunctionDef)}
        position.update({n: defs[n].index('stokes') for n in names})
    found = []
    for dp, _dn, fn in os.walk(os.path.join(REPO, 'exopipe')):
        for f in sorted(fn):
            p = os.path.join(dp, f)
            if not f.endswith('.py') or p == os.path.join(LIB, 'search', 'size_rule.py'):
                continue                                           # size_rule.one_rule_of asks for both when they share one product
            src = open(p).read()
            if any(n + '(' in src for n in position):
                found += [(os.path.relpath(p, LIB), n, got) for n, got in _calls(p, position)]
            assert p.startswith(os.path.join(REPO, 'exopipe', 'phase3', 'config')) or not re.search(
                r'(search_detect|search_sublst|\bs)\.SIZE_ENVELOPE\b|SZ\.one_rule\(', src), f'{p}: one product for both Stokes'
    bad = [x for x in found if x[2] not in ONE]
    assert not bad, f'calls that do not name their one Stokes: {bad}'
    n = {k: sum(x[1] == k for x in found) for k in position}
    least = dict(product=3, append_product=3, product_envelope=1, step_env_for=3, engine_rule=1, configured_record=2, size_rule_env=2, pinned_inputs=1,
                 base_size_refusal=2, engine_env=1, run_deep_cell=4)
    assert all(n[k] >= v for k, v in least.items()), f'calls not found by this test: {n}'

    from exopipe.phase3.core import legacy
    from exopipe.phase3.lib.search import deep_step, tier_sublst as TS
    lines = {t: [x for x in CFG.runner.CHAINS['epoch'] if x.startswith(f'search --tier {t} ')] for t in ('deep', 'sublst')}
    assert lines == {t: [f'search --tier {t} --epochs {{item}}'] for t in lines}, lines
    asked, real = [], SZ.product

    def watched(cadence, stokes=SZ.STOKES):
        if real(cadence, 'I') != real(cadence, 'V'):
            asked.append((cadence, ''.join(stokes)))
        return real(cadence, stokes)
    args = types.SimpleNamespace(stokes=None, epochs='13h_2025-04-10', nights=None, cells=None, replay_attempt=None)
    d = _scratch()
    try:
        with _patched((SZ, 'product', watched), (legacy, 'interpreter', lambda name: name)):
            with _switched():
                items = deep_step.plan_items(args, ['preflight', 'detect'])
                units = TS.expand_units(args)
                assert {i.stokes for i in items} == {u[3] for u in units} == {'I', 'V'} and len(items) == 2 * len(
                    {i.cell for i in items}) and len(units) == 2 * len({u[0] for u in units}), 'one unit per cell and Stokes'
                for i in items[:4]:                                # what preflight and detect call for a unit
                    deep_step.size_rule_env(i.stokes)
                    deep_step.pinned_inputs(i.stokes)
                    deep_step.base_size_refusal(d, 'X', stokes=i.stokes)
                    with _environ(deep_step.engine_env(d, d, d, 'X', d, d, stokes=i.stokes)):
                        SZ.engine_rule('deep', i.cell[:3], i.stokes)
                for u in units[:2] + units[-2:]:
                    deep_step.base_size_refusal(d, 'X', '10min', u[1], stokes=u[3])
                    with _environ(TS.engine_env(dict(label='SLST13B', arm='B', lst=u[1], stokes=u[3]), d, d)):
                        SZ.engine_rule('10min', u[1], u[3])
            test_switched_the_10_minute_catalog_and_omission()     # the catalogs' checks: S-G7, G12, the deep check
            test_switched_the_deep_catalog()
        assert set(asked) == {(c, s) for c in SEC for s in 'IV'}, f'asked for: {sorted(set(asked))}'
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 4. switched on: the catalogs ---------------------------------------------------------------------------------------------

def test_switched_the_catalog_rule():
    d = _scratch()
    try:
        for c in SEC:
            old, new = _record(c, OLD[c]), _record(c, NEW[c])
            i1, i2 = _run(d, c + '_i1', old), _run(d, c + '_i2', old)
            v1, v2, vo = _run(d, c + '_v1', new), _run(d, c + '_v2', new), _run(d, c + '_vo', old)
            p = _run(d, c + '_p', None)
            full = _run(d, c + '_full', dict(new, full_band_size='rule' if FULL[c] == 'off' else 'off'))
            L = LST[c]
            with _switched():
                for check in (True, False):
                    def of(*runs, **k):
                        return SZ.one_rule_of(c, list(runs), lst=L, check=check, what='w', **k)
                    r = of(('I', i1), ('V', v1), ('I', i2), ('V', v2))
                    assert r == dict(old, V=new) and SZ.record_of(r, 'I') == old and SZ.record_of(r, 'V') == new, r
                    assert OLD[c][1][:12] in SZ._words(r) and NEW[c][1][:12] in SZ._words(r), SZ._words(r)
                    json.dumps(r)
                    assert of(('I', i1)) == old and of(('V', v1), ('V', v2)) == new
                    w = _refuses(lambda: of(('I', i1), ('V', v1), ('V', vo)), f'{c}: two products in Stokes V', 'Stokes V',
                                 OLD[c][1][:12], NEW[c][1][:12], exc=SZ.RuleRefusal)
                    assert 'size rules' in w, w
                    _refuses(lambda: of(('I', i1), ('I', v1), ('V', v2)), f'{c}: two products in Stokes I', 'Stokes I',
                             exc=SZ.RuleRefusal)
                    for two in ((('I', i1), ('V', p)), (('I', p), ('V', v1))):
                        _refuses(lambda: of(*two), f'{c}: two rules', 'production', exc=SZ.RuleRefusal)
                    _refuses(lambda: of(('I', i1), ('V', full)), f'{c}: two tests of the Full band', exc=SZ.RuleRefusal)
                    _refuses(lambda: of(('I', i1), ('', v1)), f'{c}: a run of no Stokes', exc=SZ.RuleRefusal)
                # against the configuration: the old product no longer passes in Stokes V, nor the products exchanged
                _refuses(lambda: SZ.one_rule_of(c, [('I', i1), ('V', vo)], lst=L), f'{c}: the old product in Stokes V', 'Stokes V',
                         OLD[c][1][:12], NEW[c][1][:12], exc=SZ.RuleRefusal)
                _refuses(lambda: SZ.one_rule_of(c, [('I', v1), ('V', i1)], lst=L), f'{c}: products exchanged', exc=SZ.RuleRefusal)
                assert SZ.one_rule_of(c, [('I', i1), ('V', vo)], lst=L, check=False) == old, 'the merge joins one product'
                assert SZ.one_rule_of(c, [], lst=L) == dict(old, V=new)
                assert SZ.one_rule_of(c, [], check=False) == SZ.run_record(None)
        with _switched():
            for L in PRODUCTION:
                assert SZ.one_rule_of('10min', [('I', p), ('V', p)], lst=L) == SZ.run_record(None), L
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_switched_the_10_minute_catalog_and_omission():
    """The 10-minute catalog's S-G7 (Ctx.size_rule) and the deep omission's G12 (tenmin_rule_check) on job directories."""
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.catalog import deep_omission as DO, tier_sublst as CS
    d = _scratch()
    try:
        cs = CFG.catalog_sublst
        root = {}
        for name, v in (('new', NEW), ('old', OLD)):
            root[name] = cs.SEARCH_DIR.format(root=os.path.join(d, name), arm=cs.ARM)
            for L in ('13h', '10h'):
                env_ = L == '13h'
                _run(root[name], f'{L}_46MHz_I', _record('10min', OLD['10min']) if env_ else None, f'SLST{L[:2]}{cs.ARM}')
                _run(root[name], f'{L}_Red_V', _record('10min', v['10min']) if env_ else None, f'SLST{L[:2]}{cs.ARM}')

        def ctx(name, L):
            o = types.SimpleNamespace(jobs_src=root[name], lst=L, label=f'SLST{L[:2]}{cs.ARM}', _size=None)
            o.search_jobs = lambda: CS.Ctx.search_jobs(o)
            assert len(o.search_jobs()) == 2
            return o
        with _switched():
            assert CS.Ctx.size_rule(ctx('new', '13h')) == dict(_record('10min', OLD['10min']), V=_record('10min', NEW['10min']))
            assert CS.Ctx.size_rule(ctx('new', '10h')) == SZ.run_record(None)
            _refuses(lambda: CS.Ctx.size_rule(ctx('old', '13h')), 'S-G7', 'S-G7', 'Stokes V', OLD['10min'][1][:12],
                     NEW['10min'][1][:12], exc=Refusal)
            with _patched((CFG.paths, 'SUBLST_ROOT', os.path.join(d, 'new'))):
                assert DO.tenmin_rule_check(['13h', '10h']) == {'13h': 'envelope', '10h': 'production'}
                _refuses(lambda: DO.tenmin_rule_check(['14h']), 'an envelope LST without a job', 'G12', '14h')
            with _patched((CFG.paths, 'SUBLST_ROOT', os.path.join(d, 'old'))):
                _refuses(lambda: DO.tenmin_rule_check(['13h']), 'G12', 'G12', 'Stokes V')
                assert DO.tenmin_rule_check(['10h']) == {'10h': 'production'}
            with _switched({'10min': (NEW['10min'][0], '0' * 32)}):
                _refuses(lambda: DO.tenmin_rule_check(['13h']), 'G12: the Stokes V product unreadable', 'G12', 'cannot be read')
        with _one_product():                                                                 # before the switch: the reverse
            assert CS.Ctx.size_rule(ctx('old', '13h')) == _record('10min', OLD['10min'])
            _refuses(lambda: CS.Ctx.size_rule(ctx('new', '13h')), 'S-G7', 'S-G7', exc=Refusal)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_switched_the_deep_catalog():
    """The deep check (conform_check.check) judges the attempts per Stokes before any row, and a frozen build is pinned to the
    product of its own Stokes (grouping_stage.builder_env with the record the associate stages pass)."""
    from exopipe.phase3.lib.catalog import conform_check as CC, grouping_stage as GS
    d = _scratch()
    try:
        old, new = _record('deep', OLD['deep']), _record('deep', NEW['deep'])
        rd = {n: _run(d, n, r) for n, r in (('i', old), ('v', new), ('vo', old))}

        def check(*names):
            atts = [dict(cell='06h_46MHz', stokes=n[0].upper(), rd=rd[n], dir=os.path.join(d, n), lst='06h', scope='46MHz')
                    for n in names]
            deps = dict(G=None, PCT=None, LOC=None, excluded=None)                # the rule is judged before any is read
            with _patched((CC, 'attempts', lambda *a, **k: atts), (CC, 'rules_findings', lambda a: []),
                          (CC, '_deps', lambda: deps), (CC, '_rows', lambda p: [])):
                return _refuses(lambda: CC.check('manifest', d, 'X'), str(names), exc=CC.Refused)
        with _switched():
            assert 'master_catalog.csv has no rows' in check('i', 'v')                    # past the rule: the next refusal
            w = check('i', 'vo')
            assert 'Stokes V' in w and OLD['deep'][1][:12] in w and NEW['deep'][1][:12] in w, w
        with _one_product():                                                              # before the switch: the reverse
            assert 'size rules' in check('i', 'v') and 'has no rows' in check('i', 'vo')
        assert 'has no rows' in check('i', 'v') and 'has no rows' in check('i', 'vo')     # as committed: judged again, by the rows
        table = os.path.join(d, 't.csv')
        open(table, 'w').close()
        m = types.SimpleNamespace(rungs='x')
        for merged, want in ((dict(old, V=new), {'I': OLD, 'V': NEW}), (old, {'I': OLD, 'V': OLD})):
            for st in 'IV':
                e = GS.builder_env(table, 'deep', m, sha1='0' * 40, frozen='record', size_rule=SZ.record_of(merged, st))
                assert json.loads(e['EXOPIPE3_FROZEN_SIZE_RULE']) == dict(
                    rule='envelope', md5=want[st]['deep'][1], version='size-rule-3', full_band_size='off'), (st, e)
        src = {n: open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'catalog', f'{n}.py')).read()
               for n in ('deep_chain', 'incremental_deep')}
        assert src['deep_chain'].count('szr = SZ.record_of(self.size_rule(), st)') == 1
        assert src['incremental_deep'].count('szr = SZ.record_of(d.size_rule(), K[0])') == 1
    finally:
        shutil.rmtree(d, ignore_errors=True)


# production's merge gate, the part that reads the records: exopipe_ops/p3s3_merge.py:55-74 word for word (compared with the
# script itself where it is on this host), between a stand-in for its attempts and one for its merge
GATE_HEAD = '''import os, sys, collections, json
LABEL = 'X'
atts = json.load(open(os.environ['ATTS']))
'''
GATE = '''def _size_rule_of(a):
    import json as _json
    p = f"{a['dir']}/transients/Run_{LABEL}/size_rule.json"
    if not os.path.exists(p):
        return ('production',)
    try:
        r = _json.load(open(p))
        return (r['rule'], r['md5'], r['version'], r.get('full_band_size', ''))
    except (OSError, ValueError, KeyError, TypeError) as e:
        sys.exit(f'merge gate: REFUSED - {p} is not a size-rule record ({type(e).__name__}: {e}) - REFUSING')
_size_rules = collections.defaultdict(list)
for a in atts:
    if a['harvested']:
        _size_rules[_size_rule_of(a)].append(f"{a['cell']}/{a['stokes']}")
if len(_size_rules) > 1:
    sys.exit(f'merge gate: REFUSED - the published attempts were searched under {len(_size_rules)} size rules: '
             + '; '.join(f"{' '.join(str(x) for x in k)} - {len(v)} attempt(s), e.g. {v[0]}" for k, v in sorted(_size_rules.items()))
             + ' - one rule per catalog: re-search those cells under one rule - REFUSING')
'''
GATE_TAIL = '''if __name__ == '__main__':
    print(f'merged {len(atts)} under {len(_size_rules)} rule(s) as {__file__} {sys.argv} {sys.path[0]}')
    sys.exit(int(os.environ.get('RC', '0')))
'''
REAL_MERGE = '/lustre/gh/main/exopipe_ops/p3s3_merge.py'


def test_switched_the_merge_gate():
    """wraps/merge_size_rule.py over production's gate, and which command the two merge stages run."""
    from exopipe.phase3.lib.catalog import tier_sublst as CS
    if os.path.exists(REAL_MERGE):
        assert open(REAL_MERGE).read().count(GATE) == 1, f'{REAL_MERGE}: its size-rule gate is not the one tested here'
    d = _scratch()
    try:
        script, wrap = os.path.join(d, 'p3s3_merge.py'), SZ.merge_command({'md5': 'i', 'V': {'md5': 'v'}}, 's', [])[0]
        old, new = _record('deep', OLD['deep']), _record('deep', NEW['deep'])
        md5 = [OLD['deep'][1], NEW['deep'][1]]

        def run(recs, args=None, text=GATE_HEAD + GATE + GATE_TAIL, **env):
            """(exit status, output) of the runner on attempts {name: record}, the Stokes the name's first letter."""
            top = tempfile.mkdtemp(dir=d)
            for n, r in recs.items():
                _run(top, n, r)
            atts = [dict(cell='05h_Full', stokes=n[0].upper(), dir=os.path.join(top, n), harvested='x' not in n) for n in recs]
            with open(os.path.join(top, 'atts.json'), 'w') as f:
                json.dump(atts, f)
            with open(script, 'w') as f:
                f.write(text)
            r = subprocess.run([sys.executable, wrap] + ([script] + md5 + ['/U'] if args is None else args), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, universal_newlines=True, timeout=120,
                               env=dict(os.environ, ATTS=os.path.join(top, 'atts.json'), **env))
            return r.returncode, r.stdout
        rc, out = run({'i1': old, 'i2': old, 'v1': new, 'v2': new, 'vx': old})      # vx: not harvested, the script skips it
        assert rc == 0 and f"merged 5 under 1 rule(s) as {script} ['{script}', '/U'] {d}" in out, (rc, out)
        assert f'Stokes I under the size product {md5[0]}, Stokes V under {md5[1]}' in out, out
        assert run({'i1': old, 'v1': new}, RC='7')[0] == 7, 'the exit status of the script is not passed on'
        assert run({'i1': None, 'v1': None})[0] == 0, "production's rule in both Stokes: one rule"
        for what, recs, words in (
                ('a Stokes V attempt of the product of Stokes I', {'i1': old, 'v1': new, 'v2': old}, ('05h_Full/V', *md5)),
                ('a Stokes I attempt of the product of Stokes V', {'i1': old, 'i2': new, 'v1': new}, ('05h_Full/I', *md5)),
                ('a third product', {'i1': old, 'v1': dict(new, md5='0' * 32)}, ('05h_Full/V', '0' * 32)),
                ('two record versions', {'i1': old, 'v1': dict(new, version='size-rule-2')}, ('2 size rules', 'size-rule-2')),
                ('two Full-band tests', {'i1': old, 'v1': dict(new, full_band_size='rule')}, ('2 size rules',)),
                ("production's rule in one Stokes", {'i1': old, 'v1': None}, ('2 size rules', 'production')),
                ('a record without its md5', {'i1': old, 'v1': {'rule': 'envelope'}}, ('not a size-rule record',))):
            rc, out = run(recs)
            assert rc == 1 and 'merge gate: REFUSED' in out and 'merged' not in out and all(w in out for w in words), (what, rc, out)
        body = GATE_HEAD + GATE + GATE_TAIL
        for what, kw in (
                ('no function', dict(text=GATE_HEAD + GATE_TAIL)),
                ('the function twice', dict(text=body + GATE)),
                ('a second one that a condition can put in its place',
                 dict(text=body.replace('_size_rules =', 'if atts:\n    def _size_rule_of(a):\n        return ()\n_size_rules ='))),
                ('the function not at module level', dict(text='if 1:\n' + ''.join('    ' + x for x in body.splitlines(True)))),
                ('another argument', dict(text=body.replace('_size_rule_of(a)', '_size_rule_of(b)'))),
                ('the function kept under another name', dict(text=body.replace('_size_rules =', 'g = _size_rule_of\n_size_rules ='))),
                ('no md5', dict(args=[script, 'e184', md5[1], '/U'])), ('too few arguments', dict(args=[script, md5[0]])),
                ('no script', dict(args=[script + 'x'] + md5))):
            rc, out = run({'i1': old, 'v1': new}, **kw)
            assert rc == 2 and 'MERGE-SIZE-RULE REFUSING' in out and 'merged' not in out, (what, rc, out)
        # which command runs: the script itself unless the catalog holds two products
        assert SZ.merge_command(old, script, ['/U']) == (script, ['/U']) == SZ.merge_command(SZ.run_record(None), script, ['/U'])
        assert SZ.merge_command(dict(old, V=new), script, ['/U']) == (wrap, [script] + md5 + ['/U']) and os.path.isfile(wrap)

        class Ran(Exception):
            pass

        def ran(ctx, s, cmd, args, *a, **k):
            raise Ran([cmd] + list(args))
        tenmin = CS.merge_runner()                             # the 10-minute tier's own runner around either (merge_tenmin.py)
        for n, v, want in (('new', dict(old, V=new), lambda o, U: [tenmin, wrap, o] + md5 + [U]),
                           ('off', old, lambda o, U: [tenmin, o, U])):
            t = os.path.join(d, n)
            ops = os.path.join(t, 'ops', 'p3s3_merge.py')
            names = ('coll', 'state', 'pt', 'recdir', 'src', 'U')
            ctx = types.SimpleNamespace(low='13h', night=None, lst='13h', label='X', py={'default': 'python'}, dry=False,
                                        opsc=lambda x, t=t: os.path.join(t, 'ops', x), size_rule=lambda v=v: v, env=dict,
                                        log=types.SimpleNamespace(say=lambda *a: None, path=None),
                                        **{k: os.path.join(t, k) for k in names})
            ctx.jobs_src = ctx.src
            code = []
            s = types.SimpleNamespace(code=lambda *a: code.extend(a), u=types.SimpleNamespace(meta={}, note=lambda *a: None))
            with _patched((CS, 'call', ran)):
                try:
                    CS.st_merge(ctx, s, [])
                    raise AssertionError('the 10-minute merge stage ran no command')
                except Ran as e:
                    assert e.args[0] == want(ops, ctx.U), e.args[0]
            assert ops in code and tenmin in code and (wrap in code) == (n == 'new') and s.u.meta['size_rule'] == v, code
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 5. a product that cannot judge -------------------------------------------------------------------------------------------

def test_refused_products():
    d = _scratch()
    try:
        for c in SEC:
            good = json.load(open(SZ.resolve(NEW[c][0])))
            key = [k for k in good if k.startswith('V_low_')][2]
            i_only = {k.replace('V_', 'I_', 1): v for k, v in good.items()}
            cases = [('missing', None, 'does not exist'), ('without Stokes V', i_only, 'V low'), ('empty', {}, 'V low'),
                     ('without the low band class', {k: v for k, v in good.items() if not k.startswith('V_low')}, 'V low')]
            for q in SZ.QUANTILE_KEYS:
                for x in (float('nan'), float('inf'), 0.0, -1.0, 'wide'):
                    cases.append((f'{q} = {x}', dict(good, **{key: dict(good[key], **{q: x})}), q))
            for n, (what, cal, words) in enumerate(cases):
                p = os.path.join(d, f'{c}_{n}.json')
                if cal is not None:
                    with open(p, 'w') as fh:
                        json.dump(cal, fh)
                md5 = SZ.md5_file(p) if cal is not None else '0' * 32
                with _switched({c: (p, md5)}):
                    calls = [lambda: SZ.step_env_for(c, FRAMES[c], lst=LST[c], stokes='V'), lambda: SZ.engine_rule(c, LST[c], 'V'),
                             lambda: SZ.configured_record(c, LST[c], 'V'), lambda: SZ.one_rule_of(c, [('V', d)], lst=LST[c])]
                    with _environ():
                        for fn in calls:
                            _refuses(fn, f'{c}: {what}', words, exc=SZ.RuleRefusal)
                        assert SZ.configured_record(c, LST[c], 'I') == _record(c, OLD[c]), 'Stokes I has its own product'
            for md5, words in (('0' * 32, 'is not the pinned'), ('', 'no md5 pinned')):
                with _switched({c: (NEW[c][0], md5)}), _environ():
                    for fn in (lambda: SZ.step_env_for(c, FRAMES[c], lst=LST[c], stokes='V'),
                               lambda: SZ.engine_rule(c, LST[c], 'V'), lambda: SZ.configured_record(c, LST[c], 'V')):
                        _refuses(fn, f'{c}: md5 {md5!r}', words, exc=SZ.RuleRefusal)
        for st in ('', 'Q', 'IQ', None):
            _refuses(lambda: SZ.product('deep', st), f'Stokes {st!r}', 'is not I, V or both', exc=SZ.RuleRefusal)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 6. the config keys -------------------------------------------------------------------------------------------------------

def test_no_override_reaches_the_products():
    d = _scratch()
    try:
        for key in (None, 'search:sublst:epoch'):
            CFG.authorize([], out=d)
            keep, CFG.allow_key = CFG.allow_key, key
            try:
                for c, sec in SEC.items():
                    for k, v in zip(('SIZE_ENVELOPE_V', 'SIZE_ENVELOPE_V_MD5'), OLD[c]):
                        _refuses(lambda: CFG.set(f'{sec}.{k}', v, source='test'), f'{sec}.{k}', 'PROTECTED', exc=ConfigRefusal)
                _refuses(lambda: CFG.set('search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN', (), source='test'), 'the superseded products',
                         'PROTECTED', exc=ConfigRefusal)
                assert not CFG.overrides and SZ.two_products('deep') and SZ.two_products('10min')
            finally:
                CFG.allow_key = keep
                CFG.reset()
                CFG.authorize([], out=None)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 7. judged again: deep Stokes V attempts of the superseded product ----------------------------------------------------------

def test_judged_again_the_append():
    from exopipe.phase3.core import legacy
    from exopipe.phase3.lib.search import deep_step
    d = _scratch()
    try:
        old, new = _record('deep', OLD['deep']), _record('deep', NEW['deep'])
        rd = {n: _run(d, n, r) for n, r in (('old', old), ('new', new), ('third', dict(new, md5='0' * 32)), ('none', None),
                                            ('v2', dict(old, version='size-rule-2')))}
        empty = os.path.join(d, 'empty', 'transients', 'Run_X')
        os.makedirs(empty)

        def refusal(n, st='V'):
            return deep_step.base_size_refusal(os.path.join(d, n), 'X', stokes=st)
        with _patched((legacy, 'interpreter', lambda name: name)):                  # CI has no site file
            assert refusal('old') is None and refusal('new') is None and refusal('old', 'I') is None
            for n, st in (('third', 'V'), ('none', 'V'), ('v2', 'V'), ('new', 'I')):
                assert refusal(n, st), f'an append of Stokes {st} onto {n}'
            for base, prod in (('old', OLD['deep']), ('new', NEW['deep']), (None, NEW['deep'])):
                b = rd[base] if base else None
                assert SZ.append_product('deep', 'V', b) == prod, base
                e = deep_step.engine_env(d, d, d, 'X', d, d, stokes='V', base_run=b)
                assert (e[SZ.ENVELOPE_ENV], e[SZ.ENVELOPE_MD5_ENV]) == (SZ.resolve(prod[0]), prod[1]), (base, e)
                pin = [x for x in deep_step.pinned_inputs('V', b) if x[0].startswith('size envelope')]
                assert len(pin) == 1 and pin[0][1] == SZ.resolve(prod[0]) and pin[0][2], (base, pin)
                with _environ({k: e[k] for k in e if k.startswith('EXOPIPE3_')}):
                    env = SZ.engine_rule('deep', None, 'V')
                # the engine: into its base's copy, never the other product's, and a fresh search takes the configured one only
                assert SZ.write_run_record(b or rd['new'], env) == _record('deep', prod), base
                _refuses(lambda: SZ.write_run_record(rd['new' if base == 'old' else 'old'], env), f'{base}: the other product',
                         OLD['deep'][1][:12], NEW['deep'][1][:12], exc=SZ.RuleRefusal)
                if base == 'old':
                    _refuses(lambda: SZ.write_run_record(empty, env), 'a fresh search under the superseded product',
                             'holds no search yet', OLD['deep'][1], exc=SZ.RuleRefusal)
                    assert not os.listdir(empty)
            assert SZ.write_run_record(empty, SZ.product_envelope('deep', 'V')) == new
            assert SZ.append_product('deep', 'I', rd['old']) == OLD['deep']
            assert SZ.append_product('10min', 'V', rd['old']) == NEW['10min'], 'the 10-minute tier judges nothing again'
        src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_step.py')).read()
        for call in ("engine_env(os.path.dirname(f['base']), attempt", 'pinned_inputs(item.stokes, ', 'size_rule_env(item.stokes, ',
                     'SZ.append_product("deep", item.stokes, ', "SZ.append_product('deep', item.stokes, "):
            i = src.index(call)
            assert 'f.get(\'base_run\')' in src[i:i + 400].replace('"', "'"), f'{call}: the append\'s base is not handed on'
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_judged_again_the_catalog():
    from exopipe.phase3.lib.catalog import deep_chain
    d = _scratch()
    try:
        old, new = _record('deep', OLD['deep']), _record('deep', NEW['deep'])
        i, v, vo, vo2 = _run(d, 'i', old), _run(d, 'v', new), _run(d, 'vo', old), _run(d, 'vo2', old)
        v2 = _run(d, 'v2', dict(old, version='size-rule-2'))
        want = dict(new, judged_again={OLD['deep'][1]: 2})
        script = '/ops/p3s3_merge.py'
        for check in (True, False):
            def of(*runs):
                return SZ.one_rule_of('deep', list(runs), check=check, what='w')
            r = of(('I', i), ('V', v), ('V', vo), ('V', vo2))
            assert r == dict(old, V=want), r
            assert '2 attempt(s) searched under ' + OLD['deep'][1][:12] in SZ._words(r), SZ._words(r)
            json.dumps(r)
            assert of(('I', i), ('V', v)) == dict(old, V=new) and of(('V', vo), ('V', vo2)) == want
            _refuses(lambda: of(('I', i), ('V', v), ('V', v2)), 'an older record version', 'size-rule-2', exc=SZ.RuleRefusal)
            _refuses(lambda: of(('I', i), ('I', v)), 'the products exchanged', 'Stokes I', exc=SZ.RuleRefusal)
            # the merge gate: Stokes V under either product, Stokes I under its own alone
            both = ','.join((NEW['deep'][1], OLD['deep'][1]))
            for rec in (r, of(('V', vo), ('V', vo2))):
                assert SZ.merge_command(rec, script, ['/U'])[1] == [script, OLD['deep'][1], both, '/U'], rec
        gate = os.path.join(d, 'p3s3_merge.py')
        with open(gate, 'w') as f:
            f.write(GATE_HEAD + GATE + GATE_TAIL)
        for st, name, rc in (('V', 'vo', 0), ('V', 'v', 0), ('I', 'v', 1)):
            atts = [dict(cell='05h_Full', stokes=s, dir=os.path.join(d, n), harvested=True) for s, n in (('I', 'i'), ('V', 'v'), (st, name))]
            with open(os.path.join(d, 'atts.json'), 'w') as f:
                json.dump(atts, f)
            cmd, args = SZ.merge_command(dict(old, V=want), gate, ['/U'])
            p = subprocess.run([sys.executable, cmd] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
                               universal_newlines=True, env=dict(os.environ, ATTS=os.path.join(d, 'atts.json')))
            assert p.returncode == rc and ('merged 3 under 1 rule(s)' in p.stdout) == (not rc), (st, name, p.stdout)
        # the merge stage: production's conformance and its multiples fork judge no size, so either refuses such a merge
        for again, mode, fork, rule, refused in (
                (want, 'check', True, 'one-rule', False), (want, 'check', False, 'production', False),
                (want, 'check', True, 'production', True), (want, 'remove', False, 'one-rule', True), (new, 'remove', True, 'production',
                                                                                                   False)):
            why = deep_chain.judged_again_refusal(dict(old, V=again), mode, fork, rule)
            assert bool(why) == refused, (mode, fork, rule, why)
            assert not refused or ('2 Stokes V attempt(s)' in why and OLD['deep'][1][:12] in why), why
        src = open(deep_chain.__file__).read()
        assert src.count('judged_again_refusal(u.meta[\'size_rule\'], _CC.conform_mode(), self.fork_on, self.grouping_mode.rule)') == 1
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_judge_recorded():
    """The verdict of the configured limits from a ledger row is the search's own verdict on the fit it was written from."""
    env, was = SZ.product_envelope('deep', 'V'), SZ.Envelope.load(SZ.resolve(OLD['deep'][0]), OLD['deep'][1], full_band='off')
    n = {}
    for band in ('46MHz', '18MHz', 'Full'):
        for snr in (4.0, -5.3, 7.4, 9.0, -14.0, 30.0):
            for eff in [0.8 + 0.173 * i for i in range(22)]:
                for axis in [1.0 + 0.231 * i for i in range(20)]:
                    fit = dict(ok=True, snr=snr, eff=eff, axis=axis)
                    row = dict(SZ.judge(was, 'V', band, fit), stokes='V', scope=band, final='1')
                    if row['size_verdict'] != 'point-like':
                        continue
                    row = {k: str(x) for k, x in row.items()}                       # as the CSV gives it back
                    got, want = SZ.judge_recorded(env, row), SZ.size_verdict(env, 'V', band, fit)[0]
                    assert got['verdict'] == want and not got['edge'], (band, fit, got, want)
                    if want:
                        lim = env.thresholds('V', SZ.band_class(band), abs(snr))[want == 'axis-ratio']
                        assert abs(got['value'] - (axis if want == 'axis-ratio' else eff)) < 1e-3 and got['snr'] == abs(snr)
                        assert abs(got['limit'] - lim) < 1e-9 < got['value'] - got['limit'], (got, lim)
                    n[band, want] = n.get((band, want), 0) + 1
    assert n['46MHz', 'gaussfit-size'] > 5 and n['46MHz', 'axis-ratio'] > 5 and n['46MHz', ''] > 5, n
    assert n['Full', 'axis-ratio'] > 5 and ('Full', 'gaussfit-size') not in n, f'the Full band has no size test: {n}'
    lim = env.thresholds('V', 'high', 7.4)[0]
    row = dict(stokes='V', scope='46MHz', size_verdict='point-like', size_snr='7.4', size_thr='2.0', axis_thr='2.0', axis_excess='0.5')
    for ds, edge, verdict in ((-1e-2, False, ''), (-2e-5, True, ''), (2e-5, True, 'gaussfit-size'), (1e-2, False, 'gaussfit-size')):
        got = SZ.judge_recorded(env, dict(row, size_excess=repr((lim + ds) / 2.0)))
        assert (got['verdict'], got['edge']) == (verdict, edge), (ds, got)
    for v in ('fit-failed', 'no-snr'):
        assert SZ.judge_recorded(env, dict(stokes='V', scope='46MHz', size_verdict=v, size_snr=''))['verdict'] == ''
    for k in ('size_snr', 'size_excess', 'axis_excess', 'size_thr', 'axis_thr'):
        for x in ('', 'nan', None):
            _refuses(lambda: SZ.judge_recorded(env, dict(row, **{'size_excess': '0.5', k: x})), f'{k} = {x!r}',
                     'without its recorded size values', exc=SZ.RuleRefusal)


def test_the_search_again():
    """Content test 'v_limits_search' (docs/specs/tenmin_switch.md, step V): a 10-minute Stokes V cell searched again differs
    from the search before by the limits alone, and stands on its own record: its windows, its rows' limits, its catalog."""
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.search import tests as ST
    was, env = (SZ.Envelope.load(SZ.resolve(p), m).require('V') for p, m in (OLD['10min'], NEW['10min']))
    cols = ST.GLED_COLS + ST.GLED_COLS_SIZE

    def row(i, snr, eff, axis, by, veto='', final=None):
        x = dict(dict.fromkeys(cols, ''), lst='13h', scope='46MHz', stokes='V', date='2025-04-05T00', ra='10.5', dec='30.5', pix_x=i,
                 pix_y=7, snr=snr, size_beams=round(eff + 0.1, 2), size_err_beams=0.1, axis_norm=round(axis, 2))
        x.update(SZ.judge(by, 'V', '46MHz', dict(ok=True, snr=snr, eff=eff, axis=axis)), size_rule=by.label(), size_role='gate')
        x['veto_reason'] = (x['size_verdict'] if x['size_verdict'] != 'point-like' else '') or veto
        x['final'] = int(not x['veto_reason'])
        return {k: str(v) for k, v in x.items() if k in cols}
    fits = [(5.0, 1.2, 1.2), (9.0, 1.2, 1.6), (9.5, 1.53, 1.2), (3.6, 1.2, 5.0), (9.0, 3.0, 1.2), (6.0, 1.2, 1.3)]
    before, after = ([row(i, *f, by, veto='mstruct' if i == 5 else '') for i, f in enumerate(fits)] for by in (was, env))
    why = [[r['veto_reason'] for r in rows] for rows in (before, after)]
    assert why == [['', '', '', 'axis-ratio', 'gaussfit-size', 'mstruct'],
                   ['', 'axis-ratio', 'gaussfit-size', '', 'gaussfit-size', 'mstruct']], why
    d = _scratch()
    WINS = {'2025-04-05T00': '6', '2025-04-05T01': '0', '2025-04-05T02': '0'}   # detections counted; T02 refused by its V noise

    def judged(name, new=None, old=None, rn=NEW['10min'], ro=OLD['10min'], drop=(), empty=(), counted=None, wins=None, frames=None,
               cat=None, rec=None):
        """``drop``: rows of the new ledger left out; ``empty``: the sides without a detection; of the new side: ``counted`` and
        ``wins``, the image list's counts and windows, ``frames`` the windows its record holds, ``cat`` changes its catalog's rows
        (None: the finals), ``rec`` its record's fields."""
        c = []
        for side, rows, change, prod in (('before', before, old, ro), ('now', after, new, rn)):
            cell = f'{name}/{side}/search_B/13h_46MHz_V'
            c.append(os.path.join(d, cell))
            rd = _run(d, cell, prod and _record('10min', prod), 'SLST13B')
            rows = [] if side in empty else [dict(r, **(change or {}).get(i, {})) for i, r in enumerate(rows)]
            left = [r for i, r in enumerate(rows) if side != 'now' or i not in drop]
            img = dict(WINS, **({'2025-04-05T00': '0'} if not rows else {}))
            fin, img = [r for r in left if r['final'] == '1'], list(img.items())
            if side == 'now':
                img = [(w, dict(img, **(counted or {})).get(w, '0')) for w in wins or WINS]
                fin = cat(fin) if cat else fin
            for f_, cs, rs in (('v_deep_ledger.csv', cols, left), ('master_catalog.csv', ST.CAT_FIELDS, fin),
                               ('v_deep_images.csv', ST.GIMG_COLS,
                                [dict(dict.fromkeys(ST.GIMG_COLS, '0'), lst='13h', scope='46MHz', stokes='V', date=w, n_ident5=n,
                                      n_raw_floor=n) for w, n in img])):
                if f_ == 'master_catalog.csv' and not rs:
                    continue                    # the search writes no catalog without a final
                with open(os.path.join(rd, f_), 'w', newline='') as f:
                    w = csv.DictWriter(f, cs, extrasaction='ignore')
                    w.writeheader()
                    w.writerows(rs)
            os.makedirs(os.path.join(rd, 'refusals'))
            with open(os.path.join(rd, 'refusals', '13h_46MHz_sanity_V_excluded.csv'), 'w') as f:
                f.write('13h,46MHz,2025-04-05T02,900.0,200.0,20251225T000000\n')
            p = os.path.join(d, name, side, '_records', 'search', 'sublst-B_13h_46MHz_V.json')
            os.makedirs(os.path.dirname(p))
            with open(p, 'w') as f:
                json.dump(dict(dict(status='done', admitted=['2025-04-05'],
                                    inputs={f'/t/subtracted/{w}_{s}_sub_46MHz.fits': {} for w in (frames or WINS) for s in 'IV'},
                                    meta=dict(tree='/t', published=dict(dir=c[-1]))), **(rec or {} if side == 'now' else {})), f)
        t, = validate.run('v_limits_search', c[1], before=c[0])
        return t
    try:
        t = judged('as_searched')
        assert t['passed'] and t['value'] == dict(rows=6, finals_before=3, finals=2, removed=2, entered=1, open=0), t
        assert t['detail'].startswith('2 windows, 6 rows in both'), t
        t = judged('without_a_detection', empty=('before', 'now'))      # 0 rows: every window searched counted 0
        assert t['passed'] and t['value']['rows'] == 0, t
        lim = env.thresholds('V', 'high', 9.5)[0]                # a value within the recorded decimals of its limit: either way
        at = {2: dict(size_excess=repr((lim + 2e-5) / float(before[2]['size_thr'])))}
        kept = dict(final='1', veto_reason='', size_verdict='point-like')
        for name, new in (('open_kept', {2: dict(kept, size_excess='0.99999')}), ('open_removed', None)):
            t = judged(name, new=new, old=at)
            assert t['passed'] and t['value']['open'] == (name == 'open_kept'), (name, t)
        gone, small = dict(final='0', veto_reason='mstruct', size_role='record'), dict(kept, size_excess='0.9', axis_excess='0.9')
        label = after[0]['size_rule']
        for name, words, kw in (
                ('a final over the limits still there', 'gaussfit-size by its recorded values, now final', dict(new={2: small})),
                ('a new final over the limits', "final now, gaussfit-size by its recorded values: 3.00 beams, the limit is",
                 dict(new={4: small})),
                ('a row under the old label', f'not under {label!r}', dict(new={4: dict(size_rule=before[4]['size_rule'])})),
                ('a size limit of the old product', f"size_thr {before[4]['size_thr']} at S/N 9.0, the present limit is",
                 dict(new={4: dict(size_thr=before[4]['size_thr'])})),
                ('an axis limit of the old product', f"axis_thr {before[4]['axis_thr']} at S/N 9.0, the present limit is",
                 dict(new={4: dict(axis_thr=before[4]['axis_thr'])})),
                ('a removed row whose verdict is not its values\'', "size_verdict 'point-like', its recorded values say gaussfit-size",
                 dict(new={4: dict(size_verdict='point-like', veto_reason='mstruct')})),
                ('a final with a removing verdict', 'size rule: a final row the rule removes', dict(new={0: dict(size_verdict='axis-ratio')})),
                ('a ledger cut to nothing', "the search counted '6' detections (n_ident5), its ledger holds 0",
                 dict(drop=range(6), empty=('before',))),
                ('... whose window has no image row', 'admitted window(s) without an image row',
                 dict(empty=('before', 'now'), wins=('2025-04-05T01', '2025-04-05T02'))),
                ('a window listed twice', 'v_deep_images.csv is not one Stokes V row of this cell per window',
                 dict(wins=(*WINS, '2025-04-05T01'))),
                ('... whose record admits no window', 'the search record admits no window',
                 dict(empty=('before', 'now'), rec=dict(admitted=[]))),
                ('a detection lost of a window', "the search counted '7' detections (n_ident5), its ledger holds 6",
                 dict(counted={'2025-04-05T00': '7'})),
                ('a window never searched', "1 admitted window(s) without an image row, never searched: ['2025-04-05T01']",
                 dict(wins=('2025-04-05T00', '2025-04-05T02'))),
                ('a window the record does not hold', "image rows of windows the search did not admit: ['2025-04-05T01']",
                 dict(frames=('2025-04-05T00', '2025-04-05T02'))),
                ('a detection counted in a refused window', '2025-04-05T02: detections in a window the search did not admit',
                 dict(counted=dict(WINS, **{'2025-04-05T02': '1'}))),
                ('a window more than before', "now and not before ['2025-04-05T03']",
                 dict(wins=(*WINS, '2025-04-05T03'), frames=(*WINS, '2025-04-05T03'))),
                ('the record of a search that did not end', "is 'failed' for", dict(rec=dict(status='failed'))),
                ('the record of another cell', "is 'done' for /elsewhere",
                 dict(rec=dict(meta=dict(tree='/t', published=dict(dir='/elsewhere'))))),
                ('a final not in the catalog', '1 final(s) of the ledger not in master_catalog.csv', dict(cat=lambda f: f[1:])),
                ('no catalog', '2 final(s) of the ledger not in master_catalog.csv', dict(cat=lambda f: [])),
                ('a catalog row that is no final', '1 row(s) of master_catalog.csv are no final',
                 dict(cat=lambda f: f + [dict(f[0], snr='5.5')])),
                ('... removed for another reason', 'axis-ratio by its recorded values, now mstruct', dict(new={1: gone})),
                ('a final within the limits lost', 'within the limits by its recorded values, now mstruct', dict(new={0: gone})),
                ('a new final another test had removed', 'removed before by mstruct', dict(new={5: kept})),
                ('a detection missing', 'a detection of one search only', dict(drop=(4,))),
                ('a measurement that moved', "size_beams '3.1' before, '3.2' now", dict(new={4: dict(size_beams='3.2')})),
                ('searched under the old product again', 'not the present one of Stokes V', dict(rn=OLD['10min'])),
                ('the search before under another rule', "not under Stokes I's product", dict(ro=NEW['10min']))):
            t = judged(name.replace(' ', '_'), **kw)
            assert not t['passed'] and words in t['detail'], (name, t)
        t, = validate.run('v_limits_search', os.path.join(d, 'as_searched', 'now', '13h_46MHz_V'))
        assert not t['passed'] and '0 gate ledgers' in t['detail'], t
    finally:
        shutil.rmtree(d)


TESTS = [test_the_products, test_the_script, test_committed, test_one_product, test_switched_the_search,
         test_no_step_asks_for_both_stokes, test_switched_the_catalog_rule, test_switched_the_10_minute_catalog_and_omission,
         test_switched_the_deep_catalog, test_switched_the_merge_gate, test_refused_products, test_no_override_reaches_the_products,
         test_judged_again_the_append, test_judged_again_the_catalog, test_judge_recorded, test_the_search_again]


def main(argv):
    want = set(argv[1:])
    failed = []
    for t in TESTS:
        if want and t.__name__ not in want:
            continue
        try:
            t()
            print(f'PASS  {t.__name__}', flush=True)
        except Exception as e:                 # noqa: BLE001
            failed.append(t.__name__)
            import traceback
            traceback.print_exc()
            print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    n = len([t for t in TESTS if not want or t.__name__ in want])
    print(f'{n - len(failed)}/{n} passed' + (f'; failed: {failed}' if failed else ''))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
