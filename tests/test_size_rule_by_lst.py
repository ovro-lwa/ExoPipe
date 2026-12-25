#!/usr/bin/env python3
"""STANDING TEST - the 10-minute size / axis rule is PER LST: one mapping, search_sublst.SIZE_RULE_BY_LST, read by every consumer
(data-free).

Rulings: R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-UNDER-ENVELOPE-SIZE-RULE (Gregg 2026-12-17, "The newer \"envelope\" rule":
every unit of 13h, 14h, 15h, 16h, 18h, 19h, 20h, 21h and 23h searched again whole under the envelope rule, "so each LST is under
one rule"; the other 15 LSTs stay under production's rule per R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-
APPROVED (1); "The cumulative 10-minute catalog, pages, serve (gate G12) and the per-hour chain take the rule per LST"), and the
rule itself, R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS.
Checks:
  1. the committed mapping names every LST of the tier once: 'envelope' at exactly the 9 LSTs, 'production' at the 15 others;
     the tier-wide key search_sublst.SIZE_RULE is gone; a 10-minute lookup without its LST, or of an LST the mapping does not
     name, refuses (no fallback rule);
  2. VALIDATE: a value naming another rule, a whole-dict override missing an LST, an extra key or a non-dict refuses; one
     entry changes with --set search_sublst.SIZE_RULE_BY_LST[<lst>]=<rule>;
  3. the parity file sets production's rule at every LST (it loads through VALIDATE);
  4. EVERY CONSUMER READS THE ONE MAPPING, for the committed mapping and three others (its reverse, all envelope, all
     production), at every LST: the search step's engine environment and the engine child's own lookup, the per-hour
     append's size gate (deep_step.base_size_refusal: an attempt of the LST's rule appends, one of the other rule refuses,
     naming the LST's entry), the 10-minute catalog's S-G7 (Ctx.size_rule), the deep omission's 7-8 sigma re-judging gate
     and its G12 (tenmin_size_gate, tenmin_rule_check), and the cumulative serve's merge (sublst_build.merge_call: LSTs of
     one rule run production's merge with that rule's gate; LSTs of two rules run it through the per-LST runner, each LST
     with its own gate - R-GREGG-20261219-CUMULATIVE-DROP-PER-LST-SIZE-RULE-APPROVED);
  5. a keyed chain step never overrides the mapping (cli.KEYED_GATE_KEYS, an entry counting as its key), and no chain line
     overrides it.
The preflight of the per-hour append itself (plan['size_rule'], the gate epoch.size_rule_of_the_base on a published attempt)
is tested in tests/test_search_sublst_perhour_rerun.py (test_the_append_takes_the_size_rule_of_its_lst).
Run:  python tests/test_size_rule_by_lst.py [test_name ...]
"""
import contextlib
import json
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.config import CFG, ConfigRefusal     # noqa: E402
from exopipe.phase3.config.steps import search as SEARCH_CFG     # noqa: E402
from exopipe.phase3.lib.search import size_rule as SZ     # noqa: E402

ENVELOPE_LSTS = ('13h', '14h', '15h', '16h', '18h', '19h', '20h', '21h', '23h')   # R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-...
LSTS = tuple('%02dh' % h for h in range(24))
RULINGS = ('R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-UNDER-ENVELOPE-SIZE-RULE',
           'R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED',
           'R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS')
GATE = {'envelope': ('inf', {'P3_SIZE_GATE_7_8': 'inf'}), 'production': ('1.7', {})}   # the 7-8 sigma re-judging gate


def _scratch():
    r = os.environ.get('EXOPIPE3_TEST_SCRATCH') or tempfile.gettempdir()
    os.makedirs(r, exist_ok=True)
    return tempfile.mkdtemp(prefix='test_size_rule_by_lst_', dir=r)


def _refuses(fn, what, exc=Exception):
    try:
        fn()
    except exc as e:
        return str(e)
    raise AssertionError(f'{what}: not refused')


@contextlib.contextmanager
def _mapping(m):
    """search_sublst.SIZE_RULE_BY_LST set to ``m`` for the block (as a ruled --set would), restored after."""
    keep = CFG.search_sublst.SIZE_RULE_BY_LST
    CFG.search_sublst.SIZE_RULE_BY_LST = dict(m)
    try:
        yield
    finally:
        CFG.search_sublst.SIZE_RULE_BY_LST = keep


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


def _mappings():
    """The committed mapping, its reverse, all envelope, all production."""
    c = dict(CFG.search_sublst.SIZE_RULE_BY_LST)
    flip = {'envelope': 'production', 'production': 'envelope'}
    return [('committed', c), ('reversed', {L: flip[r] for L, r in c.items()}),
            ('all envelope', {L: 'envelope' for L in LSTS}), ('all production', {L: 'production' for L in LSTS})]


def _label(L, arm='B'):
    return f'SLST{L[:2]}{arm}'


def _job(root, L, band, S, rule):
    """A completed 10-minute search job <root>/<L>_<band>_<S>/transients/Run_SLST<hh>B searched under ``rule`` (its gate ledger,
    and under 'envelope' the engine's size_rule.json of the configured product). Returns the run directory."""
    from exopipe.phase3.lib.search import deep_search as DS
    rd = os.path.join(root, f'{L}_{band}_{S}', 'transients', f'Run_{_label(L)}')
    os.makedirs(rd, exist_ok=True)
    cols = DS.GLED_COLS + (DS.GLED_COLS_SIZE if rule == 'envelope' else [])
    with open(os.path.join(rd, 'v_deep_ledger.csv'), 'w') as fh:
        fh.write(','.join(cols) + '\n')
    p = os.path.join(rd, SZ.RUN_RECORD)
    if rule == 'envelope':
        with _mapping({x: 'envelope' for x in LSTS}):
            rec = SZ.configured_record('10min', L, S)
        with open(p, 'w') as fh:
            json.dump(rec, fh)
    elif os.path.exists(p):
        os.remove(p)
    return rd


# ---- 1. the committed mapping ---------------------------------------------------------------------------------------------

def test_the_committed_mapping():
    m = CFG.search_sublst.SIZE_RULE_BY_LST
    assert sorted(m) == list(LSTS) and SEARCH_CFG.TENMIN_LSTS == LSTS, sorted(m)
    assert sorted(L for L, r in m.items() if r == 'envelope') == list(ENVELOPE_LSTS), m
    assert all(r == 'production' for L, r in m.items() if L not in ENVELOPE_LSTS), m
    assert SEARCH_CFG.SIZE_RULES == SZ.RULES, (SEARCH_CFG.SIZE_RULES, SZ.RULES)
    assert SZ.lst_rules(LSTS) == m
    assert CFG.ruled('search_sublst.SIZE_RULE_BY_LST') == RULINGS, CFG.ruled('search_sublst.SIZE_RULE_BY_LST')
    assert not hasattr(CFG.search_sublst, 'SIZE_RULE'), 'the tier-wide key is retired: a stale reader fails loudly'
    assert CFG.search_detect.SIZE_RULE == 'envelope', 'the deep rule is unchanged'
    for fn, what in ((lambda: SZ.configured('10min'), 'a 10-minute lookup without its LST'),
                     (lambda: SZ.configured_record('10min'), 'the 10-minute record without its LST'),
                     (lambda: SZ.step_env_for('10min', {}), 'the 10-minute step environment without its LST'),
                     (lambda: SZ.lst_rule('24h'), 'an LST the mapping does not name'),
                     (lambda: SZ.lst_rule(None), 'no LST')):
        w = _refuses(fn, what, SZ.RuleRefusal)
        assert 'REFUSING' in w and 'SIZE_RULE_BY_LST' in w, (what, w)
    with _mapping({L: r for L, r in m.items() if L != '17h'}):
        w = _refuses(lambda: SZ.lst_rule('17h'), 'an LST missing from the mapping', SZ.RuleRefusal)
        assert "'17h'" in w, w
    with _mapping(dict(m, **{'17h': 'fixed'})):
        w = _refuses(lambda: SZ.lst_rule('17h'), 'an unknown rule in the mapping', SZ.RuleRefusal)
        assert 'SIZE_RULE_BY_LST[17h]' in w, w


# ---- 2. VALIDATE --------------------------------------------------------------------------------------------------------------

def test_validate():
    chk = SEARCH_CFG.check_size_rule_by_lst
    chk(dict(CFG.search_sublst.SIZE_RULE_BY_LST))
    c = dict(CFG.search_sublst.SIZE_RULE_BY_LST)
    for bad, words in (([('13h', 'envelope')], 'a dict'), ({L: r for L, r in c.items() if L != '22h'}, 'missing 22h'),
                       (dict(c, **{'24h': 'envelope'}), "not an LST: '24h'"), (dict(c, **{'13h': 'Envelope'}), 'unknown rule'),
                       (dict(c, **{'13h': ''}), 'unknown rule')):
        w = _refuses(lambda: chk(bad), f'the mapping {words}', ValueError)
        assert words in w, (words, w)
    d = _scratch()
    try:
        CFG.authorize([], out=d)                         # a non-production --out: a ruled key may be overridden, VALIDATE acts
        try:
            CFG.set('search_sublst.SIZE_RULE_BY_LST[13h]', 'production', source='test')
            assert CFG.search_sublst.SIZE_RULE_BY_LST['13h'] == 'production' and SZ.lst_rule('13h') == 'production'
            assert CFG.search_sublst.SIZE_RULE_BY_LST['14h'] == 'envelope', 'one entry'
            CFG.reset()
            assert SZ.lst_rule('13h') == 'envelope'
            for k, v in (('search_sublst.SIZE_RULE_BY_LST[13h]', 'enveloppe'),
                         ('search_sublst.SIZE_RULE_BY_LST', repr({L: 'production' for L in LSTS if L != '05h'})),
                         ('search_sublst.SIZE_RULE_BY_LST[24h]', 'production'),
                         ('search_sublst.SIZE_RULE', 'production')):
                _refuses(lambda: CFG.set(k, v, source='test'), f'--set {k}={v}', (ConfigRefusal, KeyError, ValueError))
                assert CFG.search_sublst.SIZE_RULE_BY_LST == c and not CFG.overrides, (k, CFG.overrides)
        finally:
            CFG.reset()
            CFG.authorize([], out=None)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 3. the parity file -------------------------------------------------------------------------------------------------------

def test_the_parity_file_sets_productions_rule_at_every_lst():
    import ast
    par = os.path.join(REPO, 'exopipe', 'phase3', 'parity', 'production_20261013.cfg')
    lines = [ln for ln in open(par) if ln.split('#', 1)[0].strip().startswith('search_sublst.SIZE_RULE')]
    assert len(lines) == 1 and lines[0].startswith('search_sublst.SIZE_RULE_BY_LST = '), lines
    m = ast.literal_eval(lines[0].split('=', 1)[1].strip())
    assert m == {L: 'production' for L in LSTS}, m
    d = _scratch()
    try:
        CFG.authorize([], out=d)
        try:
            CFG.set('search_sublst.SIZE_RULE_BY_LST', lines[0].split('=', 1)[1].strip(), source=par)   # as apply_override_file
            assert SZ.lst_rules(LSTS) == m
        finally:
            CFG.reset()
            CFG.authorize([], out=None)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 4. every consumer reads the one mapping ----------------------------------------------------------------------------------

def test_the_search_reads_the_lsts_rule():
    """The search step's engine environment (tier_sublst.engine_env: EXOPIPE3_SIZE_RULE, with the product under 'envelope')
    and the engine child's lookup without a step environment (size_rule.engine_rule('10min', lst)) follow the mapping."""
    from exopipe.phase3.lib.search import tier_sublst as TS
    d = _scratch()
    keep = {k: os.environ.pop(k, None) for k in (SZ.RULE_ENV, SZ.ENVELOPE_ENV, SZ.ENVELOPE_MD5_ENV, SZ.FULL_BAND_ENV)}
    try:
        for name, m in _mappings():
            with _mapping(m):
                for L in LSTS:
                    env = TS.engine_env(dict(label=_label(L), arm='B', lst=L, stokes='V'), d, d)
                    assert env[SZ.RULE_ENV] == m[L], (name, L, env[SZ.RULE_ENV])
                    assert (SZ.ENVELOPE_ENV in env) == (m[L] == 'envelope'), (name, L)
                    r = SZ.engine_rule('10min', L, 'V')
                    assert (r is None) == (m[L] == 'production'), (name, L, r)
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        shutil.rmtree(d, ignore_errors=True)


def test_the_append_gate_reads_the_lsts_rule():
    """deep_step.base_size_refusal (the append's gate epoch.size_rule_of_the_base): an attempt searched under the LST's rule
    may be extended; under the other rule it refuses, naming the LST's entry and the remedy (--fresh)."""
    from exopipe.phase3.lib.search import deep_step
    d = _scratch()
    try:
        att = {}
        for rule in SZ.RULES:
            att[rule] = os.path.join(d, rule)
            os.makedirs(os.path.join(att[rule], 'transients', 'Run_X'))
            if rule == 'envelope':
                with _mapping({L: 'envelope' for L in LSTS}):
                    rec = SZ.configured_record('10min', '13h', 'V')
                with open(os.path.join(att[rule], 'transients', 'Run_X', SZ.RUN_RECORD), 'w') as fh:
                    json.dump(rec, fh)
        for name, m in _mappings():
            with _mapping(m):
                for L in LSTS:
                    for rule in SZ.RULES:
                        why = deep_step.base_size_refusal(att[rule], 'X', cadence='10min', lst=L, stokes='V')
                        if rule == m[L]:
                            assert why is None, (name, L, rule, why)
                        else:
                            assert why and SZ.lst_key(L) in why and '--fresh' in why, (name, L, rule, why)
        w = deep_step.base_size_refusal(att['production'], 'X', cadence='10min')
        assert w and 'per LST' in w, w                                        # no LST: refused, never a default rule
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_the_catalog_reads_the_lsts_rule():
    """The 10-minute catalog's S-G7 (catalog tier_sublst.Ctx.size_rule): the LST's jobs must be searched under ITS rule."""
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.catalog import tier_sublst as CS
    d = _scratch()
    try:
        for L in LSTS:
            for rule in SZ.RULES:
                _job(os.path.join(d, rule), L, '46MHz', 'I', rule)
                _job(os.path.join(d, rule), L, 'Red', 'V', rule)

        def ctx(L, rule):
            o = types.SimpleNamespace(src=os.path.join(d, rule), jobs_src=os.path.join(d, rule), lst=L, label=_label(L),
                                      _size=None)
            o.search_jobs = lambda: CS.Ctx.search_jobs(o)
            return o
        for name, m in _mappings():
            with _mapping(m):
                for L in LSTS:
                    for rule in SZ.RULES:
                        o = ctx(L, rule)
                        assert len(o.search_jobs()) == 2, o.search_jobs()
                        if rule == m[L]:
                            assert CS.Ctx.size_rule(o)['rule'] == rule, (name, L, rule)
                        else:
                            w = _refuses(lambda: CS.Ctx.size_rule(o), f'{name} {L}: jobs of {rule}', Refusal)
                            assert 'S-G7' in w, w
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_the_deep_omission_reads_the_lsts_rule():
    """The deep omission's 7-8 sigma re-judging gate (tenmin_size_gate(lst): inf under 'envelope', production's 1.7 under
    'production') and its G12 (tenmin_rule_check: each LST's jobs under its own rule; {lst: rule}); the summary of LSTs of
    two rules names both (tenmin_size_gate_summary)."""
    from exopipe.phase3.lib.catalog import deep_omission as DO
    d = _scratch()
    try:
        cs = CFG.catalog_sublst
        for rule in SZ.RULES:
            root = os.path.join(d, rule)
            for L in LSTS:
                _job(cs.SEARCH_DIR.format(root=root, arm=cs.ARM), L, '46MHz', 'I', rule)
        for name, m in _mappings():
            with _mapping(m):
                for L in LSTS:
                    g, env, r = DO.tenmin_size_gate(L)
                    assert (str(g), env, r) == GATE[m[L]] + (m[L],), (name, L, g, env, r)
                    for rule in SZ.RULES:
                        with _patched((CFG.paths, 'SUBLST_ROOT', os.path.join(d, rule))):
                            if rule == m[L]:
                                assert DO.tenmin_rule_check([L]) == {L: rule}, (name, L, rule)
                            else:
                                w = _refuses(lambda: DO.tenmin_rule_check([L]), f'{name} {L}: jobs of {rule}')
                                assert 'G12' in w and L in w, w
            # one call over every LST: each LST's own rule (jobs laid out by the mapping)
            root = os.path.join(d, 'by_' + name.replace(' ', '_'))
            for L in LSTS:
                _job(cs.SEARCH_DIR.format(root=root, arm=cs.ARM), L, '46MHz', 'I', m[L])
            with _mapping(m), _patched((CFG.paths, 'SUBLST_ROOT', root)):
                assert DO.tenmin_rule_check(list(LSTS)) == m, name
                assert DO.tenmin_rule_check(list(reversed(LSTS))) == m, name
        two = ['12h', '13h']                              # committed: production, envelope
        s = DO.tenmin_size_gate_summary(two, {'12h': 'production', '13h': 'envelope'})
        assert s == dict(rule=DO.PER_LST, gate_beams=DO.PER_LST, lst_rules={'12h': 'production', '13h': 'envelope'},
                         lst_gate_beams={'12h': '1.7', '13h': 'inf'}), s
        s = DO.tenmin_size_gate_summary(['13h', '14h'], {'13h': 'envelope', '14h': 'envelope'})
        assert s['rule'] == 'envelope' and s['gate_beams'] == 'inf', s
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_the_serve_merge_reads_the_lsts_rule():
    """The cumulative serve's merge (sublst_build.merge_call, G12; Gregg 2026-12-19,
    R-GREGG-20261219-CUMULATIVE-DROP-PER-LST-SIZE-RULE-APPROVED: the drop uses each LST's own size rule): LSTs of one rule run
    production's script itself with that rule's gate and environment; LSTs of two rules run it through the per-LST runner
    (lib/catalog/wraps/sublst_rejudge_per_lst.py), each LST with its own gate, P3_SIZE_GATE_7_8 never set. A grouping table with a
    below-floor list runs through the runner whatever the rules, with the list and its sha256 (the exact elevation of served rows,
    R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED); one without a list changes nothing."""
    from exopipe.phase3.lib.serve import sublst_build as SB
    for name, m in _mappings():
        with _mapping(m):
            for rule in SZ.RULES:
                ls = [L for L in LSTS if m[L] == rule]
                if not ls:
                    continue
                runner, env, rec = SB.merge_call(ls, 'T.csv')
                g, genv = GATE[rule]
                assert runner is None and env == dict(genv, SUBLST_DEEP_OMISSION='T.csv') \
                    and rec == dict(rule=rule, gate_beams=g, env=genv), (name, rule, runner, env, rec)
            listed = types.SimpleNamespace(floor_sha256='ab12', floor_path='T_floor.csv', floor={'a': {}, 'b': {}})
            none = types.SimpleNamespace(floor_sha256='', floor_path='T_floor.csv', floor={})
            for ls in [[L for L in LSTS if m[L] == rule] for rule in SZ.RULES] + [list(LSTS)]:
                if not ls:
                    continue
                assert SB.merge_call(ls, 'T.csv', floor=none) == SB.merge_call(ls, 'T.csv'), (name, ls)
                runner, env, rec = SB.merge_call(ls, 'T.csv', floor=listed)
                want = {L: GATE[m[L]][0] for L in ls}
                assert runner == SB.rejudge_runner() and json.loads(env.pop('EXOPIPE3_SUBLST_REJUDGE_GATES')) == want \
                    and env == dict(SUBLST_DEEP_OMISSION='T.csv', EXOPIPE3_SUBLST_FLOOR_LIST='T_floor.csv',
                                    EXOPIPE3_SUBLST_FLOOR_SHA256='ab12'), (name, ls, runner, env)
                assert rec == dict(rule='per LST', gate_beams='per LST', lst_rules={L: m[L] for L in ls}, lst_gate_beams=want,
                                   runner='sublst_rejudge_per_lst.py',
                                   floor_list=dict(path='T_floor.csv', sha256='ab12', rows=2)), (name, rec)
            if len(set(m.values())) == 2:
                runner, env, rec = SB.merge_call(list(LSTS), 'T.csv')
                want = {L: GATE[m[L]][0] for L in LSTS}
                assert runner == SB.rejudge_runner() and os.path.isfile(runner) and 'P3_SIZE_GATE_7_8' not in env \
                    and json.loads(env['EXOPIPE3_SUBLST_REJUDGE_GATES']) == want and env['SUBLST_DEEP_OMISSION'] == 'T.csv', \
                    (name, runner, env)
                assert rec == dict(rule='per LST', gate_beams='per LST', lst_rules={L: m[L] for L in LSTS},
                                   lst_gate_beams=want, runner='sublst_rejudge_per_lst.py'), (name, rec)
    with _mapping(dict(CFG.search_sublst.SIZE_RULE_BY_LST)):        # the committed mapping: the whole tier merges per LST
        runner, env, rec = SB.merge_call(list(LSTS), 'T.csv')
        gates = json.loads(env['EXOPIPE3_SUBLST_REJUDGE_GATES'])
        assert runner is not None and sorted(L for L, g in gates.items() if g == 'inf') == sorted(ENVELOPE_LSTS) \
            and all(g == '1.7' for L, g in gates.items() if L not in ENVELOPE_LSTS), gates


def test_the_engine_child_and_the_build_are_wired_to_it():
    """The engine (deep_search.run_deep_cell) asks the rule of its own LST when no step environment names one; the cumulative
    build takes its drop's gates from merge_call (the build itself: tests/test_deep_omission.py test_serve_build)."""
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_search.py')).read()
    assert src.count('_SZ.engine_rule(cadence, lst, stokes)') == 1 and '_SZ.engine_rule(cadence)' not in src
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'serve', 'sublst_build.py')).read()
    assert src.count('= merge_call(plan.lsts, table, floor=om)') == 1 and 'def tenmin_merge_gate(' not in src \
        and 'tenmin_size_gate()' not in src


# ---- 5. keyed runs and the chain ----------------------------------------------------------------------------------------------

def test_no_keyed_run_and_no_chain_line_overrides_the_mapping():
    from exopipe.phase3 import cli
    from exopipe.phase3.core import runner
    assert 'search_sublst.SIZE_RULE_BY_LST' in cli.KEYED_GATE_KEYS
    fake = types.SimpleNamespace(allow_key='search:sublst:epoch',
                                 overrides=[('search_sublst.SIZE_RULE_BY_LST[13h]', 'envelope', 'production', '--set', 'x'),
                                            ('search_sublst.SIZE_RULE_BY_LST', {}, {}, '--set', 'x'),
                                            ('runner.POLL_S', 10, 5, '--set', None)])
    got = [o[0] for o in cli.keyed_gate_overrides(fake)]
    assert got == ['search_sublst.SIZE_RULE_BY_LST[13h]', 'search_sublst.SIZE_RULE_BY_LST'], got
    assert cli.keyed_gate_overrides(types.SimpleNamespace(allow_key=None, overrides=fake.overrides)) == []
    steps = runner.chain_steps('epoch')
    assert not [a for a in steps if any('SIZE_RULE' in x for x in a)], [a for a in steps if any('SIZE_RULE' in x for x in a)]


TESTS = [test_the_committed_mapping, test_validate, test_the_parity_file_sets_productions_rule_at_every_lst,
         test_the_search_reads_the_lsts_rule, test_the_append_gate_reads_the_lsts_rule, test_the_catalog_reads_the_lsts_rule,
         test_the_deep_omission_reads_the_lsts_rule, test_the_serve_merge_reads_the_lsts_rule,
         test_the_engine_child_and_the_build_are_wired_to_it, test_no_keyed_run_and_no_chain_line_overrides_the_mapping]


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
