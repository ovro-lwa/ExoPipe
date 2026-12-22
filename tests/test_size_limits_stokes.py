#!/usr/bin/env python3
"""STANDING TEST - the size / axis rule's product PER STOKES (search_detect / search_sublst SIZE_ENVELOPE_V, SIZE_ENVELOPE_V_MD5;
data-free).

Ruling: R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS (5):
"the cut in size should be data driven! you measure the transient in Stokes V, but it's size is placed in the context of
statistical data on Stokes I sources."
Checks:
  1. the two pulsar products: the bytes pinned in the config's comments, Stokes V only, both band classes the same limits,
     non-increasing with S/N, where they come from; their script on a small table (which rows count, bins joined, the running
     maximum, the same bytes twice);
  2. AS COMMITTED Stokes V names Stokes I's product: the environment, the record, the refusals and the catalog's record are
     the ones of one product, for either Stokes or both;
  3. SWITCHED ON, the search: Stokes I unchanged; a Stokes V child gets the new product, its step pins and lists it; a Stokes V
     attempt of the old product refuses an append (both products named) and its run directory another product; both Stokes in one
     run refuse; the 15 LSTs of production's rule are untouched;
  4. SWITCHED ON, the catalogs (deep merge and check, 10-minute S-G7, the deep omission's G12): one product per Stokes passes;
     two within a Stokes, two rules, the products exchanged or a Stokes V attempt of the old product refuse; a frozen build is
     pinned to its own Stokes' product;
  5. a missing product, another md5, one without Stokes V, a non-finite or non-positive limit refuse;
  6. no --set reaches the four keys, with an allowance key or without.
Run:  python tests/test_size_limits_stokes.py [test_name ...]
"""
import contextlib
import csv
import json
import os
import re
import shutil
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
NEW = {'deep': ('exopipe/common/size_limits_v_deep.json', 'a5aa67f80f3694d3de744405438ba22b'),
       '10min': ('exopipe/common/size_limits_v_sublst.json', 'cc050e30e44a4d568a41195813f030ab')}
FULL = {'deep': 'off', '10min': 'rule'}                       # the size test of the deep Full band (search_detect.FULL_BAND_SIZE)
LST = {'deep': None, '10min': '13h'}                          # 13h: the envelope rule at 10 minutes
FRAMES = {'deep': {'MASTER_GEN': 'ivw-mean-v3', 'REFINE_X2': True},
          '10min': {'ARM': 'B', 'REFINE_X2': False, 'MASTER_GEN': 'ivw-mean-v3'}}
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


def _switched(v=None):
    """Stokes V judged by the products from pulsars (or by ``v`` = {cadence: (path, md5)}), as a commit to the config would."""
    v = dict(NEW, **(v or {}))
    return _patched(*[(getattr(CFG, SEC[c]), k, x) for c in SEC for k, x in zip(('SIZE_ENVELOPE_V', 'SIZE_ENVELOPE_V_MD5'), v[c])])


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
    for c, bins, rows in (('deep', 7, 949), ('10min', 9, 2485)):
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
        want = {'deep': ((4.612, 4.305, 4.925), (21.687, 1.298, 1.441)), '10min': ((3.172, 4.688, 6.391), (19.155, 1.236, 1.207))}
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
        assert sum(pr['rows_left_out'].values()) == 5, 'the five Stokes I rows left out, by reason: ' + str(pr['rows_left_out'])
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


# ---- 2. as committed: one product ---------------------------------------------------------------------------------------------

def test_committed_one_product():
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
                # a 46 MHz detection of S/N 7.4 and 1.9 beams (allowed by the pulsars: 1.82 deep, 1.54 at 10 minutes) is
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


def test_every_caller_names_its_stokes():
    """The searches' callers pass the Stokes of the unit (a call without it would refuse every Stokes V unit once switched on)."""
    def src(*p):
        return open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', *p)).read()
    step, sub = src('search', 'deep_step.py'), src('search', 'tier_sublst.py')
    assert step.count('size_rule_env(item.stokes)') == 1 and step.count('env.update(size_rule_env(stokes))') == 1
    assert step.count("base_size_refusal(b, ctx['label'], stokes=item.stokes)") == 1
    assert re.search(r'env = engine_env\([^)]*(\([^)]*\)[^)]*)*stokes=item\.stokes, archive_write=aw\)', step), \
        'the detect stage\'s engine_env'
    assert step.count("SZ.product('deep', item.stokes)[0]") == 1 and step.count("SZ.product('deep', stokes)") == 1
    assert sub.count("lst=lst, stokes=stokes)") == 2 and sub.count("SZ.product('10min', stokes)") == 2
    assert src('search', 'deep_search.py').count('_SZ.engine_rule(cadence, lst, stokes)') == 1
    for p in (('search', 'deep_step.py'), ('search', 'tier_sublst.py'), ('catalog', 'conform_check.py'),
              ('catalog', 'deep_chain.py'), ('catalog', 'tier_sublst.py'), ('catalog', 'deep_omission.py')):
        assert not re.search(r'(search_detect|search_sublst|\bs)\.SIZE_ENVELOPE\b|SZ\.one_rule\(', src(*p)), f'{p}: one product'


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
        assert CS.Ctx.size_rule(ctx('old', '13h')) == _record('10min', OLD['10min'])        # as committed: the reverse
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
        assert 'size rules' in check('i', 'v') and 'has no rows' in check('i', 'vo')      # as committed: the reverse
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
                    for k, v in zip(('SIZE_ENVELOPE_V', 'SIZE_ENVELOPE_V_MD5'), NEW[c]):
                        _refuses(lambda: CFG.set(f'{sec}.{k}', v, source='test'), f'{sec}.{k}', 'PROTECTED', exc=ConfigRefusal)
                assert not CFG.overrides and not SZ.two_products('deep') and not SZ.two_products('10min')
            finally:
                CFG.allow_key = keep
                CFG.reset()
                CFG.authorize([], out=None)
    finally:
        shutil.rmtree(d, ignore_errors=True)


TESTS = [test_the_products, test_the_script, test_committed_one_product, test_switched_the_search,
         test_every_caller_names_its_stokes, test_switched_the_catalog_rule, test_switched_the_10_minute_catalog_and_omission,
         test_switched_the_deep_catalog, test_refused_products, test_no_override_reaches_the_products]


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
