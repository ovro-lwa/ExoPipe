#!/usr/bin/env python3
"""Data-free tests of the sub-LST cumulative serve's one-time allowance key 'serve:sublst:replace'
(cli.PERHOUR_BACKFILLS) and of its way back 'serve:sublst:switch-to', entered together on 2026-12-29:
  - the key: the two writing commands of the 10-minute switch's step 12 over the free arguments only (--work, --cores,
    --workers, --dry-run); never the plain `serve --tier sublst`, an LST selection, another stage list, an override, --epochs,
    --parity or an injection; the per-hour chain's serve has the planned key 'serve:sublst:epoch';
  - the roots: exactly the paths a production serve writes (sublst_build.planned_writes) plus its records
    <TRANSIENTS_ROOT>/_records/serve - never the transients root, the LST pointers, review_lists, the hub's other files, the
    two-port directory's other files, the grouping;
  - --out (cli._guard_out): the transients root passes for the key through serve.keyed_out_writes (the records
    opened), never for another tier, another key or no key;
  - the guards (G23) of the writes this branch guarded: the build lock, the build directory, the coalescing
    slot, the scintillation cache, the review hub's lock and files - each refuses before writing, and writes when the
    key opens it (a temporary production root);
  - the TESS orbit table: a keyed run reads it with --no-refresh (paths.OPS_ROOT, which no key opens).
Production paths are only ever asked about (guards that refuse); every write goes into temporary directories (TMPDIR).
Run:  python tests/test_serve_sublst_replace.py, or pytest.
"""
import argparse
import contextlib
import importlib
import os
import re
import shutil
import sys
import tempfile
import types

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.phase3 import cli as CLI                     # noqa: E402
from exopipe.phase3.config import CFG, ALLOW_KEY_ENV      # noqa: E402
from exopipe.phase3.core import runner                    # noqa: E402
from exopipe.phase3.core.record import Refusal            # noqa: E402
from exopipe.phase3.lib.serve import hub, scripts, sublst_build as SB, tess   # noqa: E402

KEY = 'serve:sublst:replace'
T = '/data07/gh/phase3/transients'                       # paths.TRANSIENTS_ROOT, the literal path as entered
ITEM = '10h_2026-12-12'


def parser_of(name):
    mod = importlib.import_module(f'exopipe.phase3.steps.{name}')
    sp = argparse.ArgumentParser(prog=f'exopipe3 {name}')
    mod.add_arguments(sp)
    CLI._common(sp, mod)
    return sp


def keys_of(argv):
    """(cli._backfill_key, cli._perhour_key) of one command line, parsed as cli.main parses it."""
    sp = parser_of(argv[0])
    args = sp.parse_args(list(argv[1:]))
    args.step_argv = []
    return CLI._backfill_key(argv[0], sp, args), CLI._perhour_key(argv[0], sp, args)


@contextlib.contextmanager
def keyed(key, roots=None, prod_roots=None, ops_files=None):
    """The run's allowance key ``key``; with ``roots`` the allowance map {key: roots} (else the committed maps), with
    ``prod_roots`` the production roots (else the committed ones). Everything restored after."""
    p, saved_env = CFG.paths, os.environ.get(ALLOW_KEY_ENV)
    saved = (p.PRODUCTION_ROOTS, p.PRODUCTION_WRITES_ALLOWED, p.PRODUCTION_WRITES_ALLOWED_OPS_FILES, CFG.allow_key)
    assert p.PRODUCTION_WRITES is False
    try:
        if prod_roots is not None:
            p.PRODUCTION_ROOTS = tuple(prod_roots)
        if roots is not None:
            p.PRODUCTION_WRITES_ALLOWED = {key: tuple(roots)} if key else {}
            p.PRODUCTION_WRITES_ALLOWED_OPS_FILES = {key: tuple(ops_files or ())} if key else {}
        CLI._set_allow_key(CFG, key)
        yield
    finally:
        p.PRODUCTION_ROOTS, p.PRODUCTION_WRITES_ALLOWED, p.PRODUCTION_WRITES_ALLOWED_OPS_FILES, CFG.allow_key = saved
        if saved_env is None:
            os.environ.pop(ALLOW_KEY_ENV, None)
        else:
            os.environ[ALLOW_KEY_ENV] = saved_env


@contextlib.contextmanager
def patched(*triples):
    saved = [(o, a, getattr(o, a)) for o, a, _v in triples]
    try:
        for o, a, v in triples:
            setattr(o, a, v)
        yield
    finally:
        for o, a, v in reversed(saved):
            setattr(o, a, v)


def prod_plan(root=T, lsts=None):
    """A production plan of `serve --tier sublst` as plan.make makes it (U the served run under the runs root, the hub
    serve.HUB_DIR, no lists directory), without reading the file system."""
    hub_dir = CFG.serve.HUB_DIR if root == T else os.path.join(root, 'review_hub')
    return types.SimpleNamespace(tier='sublst', family='sublst', run_name='Run_SLSTB', out=root, parity=False,
                                 U=os.path.join(root, 'Run_SLSTB'), hub_dir=hub_dir, lists_dir=None,
                                 lsts=list(lsts if lsts is not None else (f'{h:02d}h' for h in range(24))))


def refusal(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except Refusal as e:
        return str(e)
    return None


# ---- the key ---------------------------------------------------------------------------------------------------------

BUILD, SWITCH = (['serve', '--tier', 'sublst', '--stages', s] for s in (
    'build,views,test', 'carry,swap,page-index,start,hub,verify,retire'))
VIEWS = ['serve', '--tier', 'sublst', '--stages', 'views,test']          # after a refusal of one of them, on the finished build
BACK = ['serve', '--tier', 'sublst', '--switch-to', '20261223T000000Z-adopted']
BACK_KEY = 'serve:sublst:switch-to'


def test_the_key_is_the_two_commands_and_the_way_back_its_own():
    """The commands of the runbook's step 12 (docs/specs/tenmin_switch.md), read from it: each writing one has the key, and
    the plain command, which builds and switches in one go, has none."""
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs/specs/tenmin_switch.md')) as f:
        step = f.read().split('### Step 12.')[1].split('### Step 13.')[0]
    cmds = [x.split()[1:] for x in step.splitlines() if x.startswith('    X3 serve ')]
    assert cmds == [BUILD, SWITCH + ['--dry-run'], SWITCH], cmds
    plain = ['serve', '--tier', 'sublst']
    for base, key in ((BUILD, KEY), (VIEWS, KEY), (SWITCH, KEY), (BACK, BACK_KEY)):
        for extra in ([], ['--dry-run'], ['--cores', 'none']):
            assert keys_of(base + extra) == (key, None), (base, extra)
        for extra in (['--lsts', '10h'], ['--stokes', 'I'], ['--from', 'views'], ['--until', 'start'], ['--no-hub'],
                      ['--pages', 'V'], ['--carry-from', 'none'], ['--port-offset', '3'], ['--retire-apply'],
                      ['--retire-plan', '/x/p.csv'], ['--epochs', ITEM], ['--parity', '--out', '/x/y'],
                      ['--injected', '--out', '/x/y'], ['--out', '/x/y'], ['--resume'], ['--config', '/x/c.yaml'],
                      ['--set', 'runner.POLL_S=5'], ['--ruling-for', 'search_sublst.SIZE_RULE=x']):
            assert keys_of(base + extra)[0] is None, (base, extra)
    for argv in (plain, plain + ['--dry-run'], plain + ['--stages', 'build'], plain + ['--stages', 'carry,swap,start'],
                 plain + ['--stages', 'views'], plain + ['--stages', 'test'], plain + ['--stages', 'build,views'],
                 plain + ['--stages', 'build,views,test,carry,swap,page-index,start,hub,verify'],
                 SWITCH + ['--switch-to', '20261223T000000Z']):
        assert keys_of(argv)[0] is None, argv
    assert keys_of(BACK[:-1] + ['20261224T120000Z'])[0] == BACK_KEY
    from exopipe.phase3.config import shared                             # entered together, with exactly these roots
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED[KEY] == shared._SERVE_SUBLST_ROOTS
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED[BACK_KEY] == shared._SERVE_SUBLST_BACK_ROOTS
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES[KEY] == (os.path.join(CFG.paths.OPS_ROOT, 'sublst_cumulative.log'),)
    assert BACK_KEY not in CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES
    assert keys_of(['serve', '--tier', 'deep'])[0] is None
    chain = [[x.replace('{item}', ITEM) for x in runner._subst_vars(a)] for a in runner.chain_steps('epoch')]
    serve = [a for a in chain if a[:3] == ['serve', '--tier', 'sublst']]
    assert len(serve) == 1 and keys_of(serve[0]) == (None, 'serve:sublst:epoch'), serve
    assert 'serve:sublst:epoch' not in CFG.paths.PRODUCTION_WRITES_ALLOWED    # after 'pages:sublst:epoch' (prefix rule)
    for k in ('serve.SUBLST_BUILD_SUFFIX', 'serve.COALESCE_SLOT_DIR', 'serve.SUBLST_LST_RUN',
              'serve.SUBLST_LST_RUN_GLOB',
              'serve.RUN_NAME'):
        assert k in CLI.KEYED_LOCATION_KEYS, k
    assert all(CFG.protected(f'serve.{k}') for k in ('RUN_ROOT_KEY', 'RUN_VERSIONS_SUFFIX', 'HUB_DIR', 'TWO_PORT_DIR',
                                                     'TWO_PORT_LOCK'))


# ---- the roots -------------------------------------------------------------------------------------------------------

def test_views_alone_stand_on_the_finished_build():
    """`--stages views,test` (2026-12-29): the build's record is done, its inputs are as it read them, and the build directory is
    the one it made; any other state refuses before the views stage. The whole command never asks."""
    from exopipe.phase3.core.record import Run
    with tempfile.TemporaryDirectory() as d:
        plan = prod_plan(root=d, lsts=['10h'])
        B, inp = SB.build_dir(plan), os.path.join(d, 'master_catalog.csv')
        fj, name = os.path.join(B, '_records', 'floor.json'), f'sublst_{plan.run_name}_build'
        run = Run('serve', ['test'], d, CFG, config_sections=None)

        def build(refuse=False):
            """What build_stage leaves: the directory, floor.json as its last file, the record."""
            open(inp, 'w').write('cand_id\n')
            shutil.rmtree(B, ignore_errors=True)
            with run.unit(name, stage='build', tier='sublst') as u:
                u.add_input(inp)
                os.makedirs(os.path.dirname(fj))
                open(fj, 'w').write('{}')
                u.add_output(fj, 'any', test=False)
                if refuse:
                    u.refuse('G9 localization figures: 1 failed')

        look = lambda: refusal(SB.require_build, run, plan)                                                      # noqa: E731
        assert 'needs the record ' + name in look()
        build()
        assert look() is None, look()
        open(inp, 'a').write('one row more\n')
        assert f'{inp} changed since' in look()
        build()
        os.remove(fj)                                       # a later build was killed: B begun anew, the record still the old one
        assert 'is absent' in look() and 'not the one it made' in look()
        build()
        t = os.path.getmtime(fj)
        for dt in (3600, -3600):                            # killed after floor.json, before its record; an earlier directory
            os.utime(fj, (t + dt, t + dt))
            assert 'not the one it made' in look(), dt
        build(refuse=True)
        assert 'has status refused' in look()

        def stop(what):
            def f(*a, **k):
                raise Refusal(what)
            return f
        with patched((SB, 'build_lock', lambda p: contextlib.nullcontext()), (SB, 'recover_placed', lambda p: None),
                     (SB, 'catchup_stage', lambda r, p: None), (SB, 'require_build', stop('asked')), (SB.flow, 'halts', lambda *a, **k: False),
                     (SB, 'build_stage', stop('built')), (SB, 'views_stage', stop('views'))):
            for stages, why in ((['views', 'test'], 'asked'), (['build', 'views', 'test'], 'built')):
                assert refusal(SB.build_and_serve, None, run, plan, stages) == why, stages


def mapped(R):
    """The committed production paths the key names, moved under a temporary production root R: the transients root,
    the two-port directory, the scintillation cache's directory and the sub-LST pages' output root (each path names the
    same file below its root); paths under paths.OPS_ROOT stay (an exact OPS file is matched by name, never through a
    pointer); any other path raises."""
    pairs = ((T, f'{R}/transients'), (CFG.serve.TWO_PORT_DIR, f'{R}/serve'),
             (os.path.dirname(CFG.serve.SUBLST_SCINT_CACHE), f'{R}/scint'),
             ('/fast/gh/main/phase3', f'{R}/fast_phase3'), (CFG.paths.OPS_ROOT, CFG.paths.OPS_ROOT))

    def m(p):
        for a, b in pairs:
            if p == a or p.startswith(a + '/'):
                return b + p[len(a):]
        raise AssertionError(f'{p}: no temporary root')
    return m


def test_the_key_opens_exactly_what_the_serve_writes():
    """The key's roots (config.shared._SERVE_SUBLST_ROOTS, as entered) are exactly the serve's planned writes and its
    records (12 paths; the merge log is its OPS file) -
    never the 24 LST runs' versions roots (the build's reader holds on them pass through no guard, versions.hold). The
    allowed and refused paths are checked under a temporary production root holding its own pointers (an LST run
    and the cumulative switched to a version): nothing depends on the live production pointers."""
    from exopipe.phase3.config import shared
    assert CFG.paths.TRANSIENTS_ROOT == T and CFG.serve.HUB_DIR == f'{T}/review_hub'
    ops = CFG.paths.OPS_ROOT
    with patched((scripts, 'ops_root', lambda: ops)):
        planned = SB.planned_writes(prod_plan())               # the committed paths, as strings only
    log = os.path.join(ops, 'sublst_cumulative.log')
    want = {p for p, _ in planned if p != log} | {f'{T}/_records/serve'}
    roots = shared._SERVE_SUBLST_ROOTS
    assert len(roots) == len(set(roots)) == len(want) == 12
    assert set(roots) == want, sorted(set(roots) ^ want)
    assert not [r for r in roots if re.search(r'Run_SLST\d\dB', r)], roots         # no LST run, no versions root
    assert log in {p for p, _ in planned}
    assert CFG.serve.SUBLST_SCINT_CACHE in roots
    tp = CFG.serve.TWO_PORT_DIR
    with tempfile.TemporaryDirectory(prefix='serve_sublst_replace_roots_') as R:
        m = mapped(R)
        TR = m(T)
        for name in ('Run_SLST10B', 'Run_SLSTB'):              # the temporary root's pointers, each to a version
            d = f'{TR}/{name}.versions/20261217T000000Z/{name}'
            os.makedirs(d)
            os.symlink(os.path.relpath(d, TR), f'{TR}/{name}')
        os.makedirs(f'{TR}/Run_SLST11B')                        # and a legacy LST run
        with patched((scripts, 'ops_root', lambda: ops), (CFG.serve, 'TWO_PORT_DIR', m(tp)),
                     (CFG.serve, 'SUBLST_SCINT_CACHE', m(CFG.serve.SUBLST_SCINT_CACHE))):
            mplanned = SB.planned_writes(prod_plan(root=TR))
        assert {p for p, _ in mplanned} == {m(p) for p, _ in planned}, sorted({p for p, _ in mplanned}
                                                                               ^ {m(p) for p, _ in planned})
        with keyed(KEY, roots=[m(r) for r in roots], prod_roots=[R], ops_files=[m(log)]):
            for p, _ in mplanned:
                assert CFG.run_writes_allowed(p), p
            for p in (f'{T}/_records/serve/sublst_Run_SLSTB_build.json', f'{T}/_records/serve/_runs/x.json',
                      f'{T}/Run_SLSTB.versions/20261217T000000Z/Run_SLSTB/x', f'{T}/Run_SLSTB/x',
                      f'{T}/Run_SLSTB.versions/.coalesce/REQUESTED', f'{T}/Run_SLSTB.build/master_catalog.csv',
                      f'{T}/Run_SLSTB.versions/locks/journal_judgements_V.lock'):
                assert CFG.run_writes_allowed(m(p)), p
            for p in (T, f'{T}/_records', f'{T}/_records/pages/x', f'{T}/_records/serve_x', f'{T}/review_hub',
                      f'{T}/review_hub/coverage.json', f'{T}/review_hub/data_processing.html', f'{T}/review_lists/x',
                      f'{T}/Run_SLST10B', f'{T}/Run_SLST10B/x', f'{T}/Run_SLST10B.versions/.lock',
                      f'{T}/Run_SLST10B.versions/20261217T000000Z/holds/h_1_2.json', f'{T}/Run_SLST11B/x',
                      f'{T}/Run_SLST11B.versions', f'{T}/Run_SLSTB_GRPB_PREVIEW_20261026',
                      f'{T}/Run_SLSTB.prev_20261125T215155', f'{T}/grouping_sublst/x', f'{T}/sublst_nights/x',
                      f'{T}/deep_omission/x', f'{T}/Run_SLSTB.build.master_grouping/x', f'{T}/Run_P3S5',
                      f'{T}/Run_SLST24B.versions', tp, os.path.join(tp, 'greenlit_pages.json'),
                      os.path.join(tp, 'pinned_pages.json'), os.path.join(tp, 'page_code', 'x'),
                      os.path.dirname(CFG.serve.SUBLST_SCINT_CACHE), os.path.join(ops, 'tess', 'TESS_orbit_times.csv'),
                      os.path.join(ops, 'sublst_cumulative.log.1'), os.path.join(ops, '__pycache__', 'x.pyc'),
                      '/fast/gh/main/phase3/sublst_pages'):
                assert not CFG.run_writes_allowed(m(p)), p
        committed = CFG.paths.PRODUCTION_WRITES_ALLOWED
        for key in (None, 'pages:sublst:replace', 'serve:sublst:epoch', 'serve'):
            with keyed(key, roots=[m(r) for r in committed.get(key, ())], prod_roots=[R]):
                opened = {p for p, _ in mplanned if CFG.run_writes_allowed(p)}
                assert opened == set(), (key, sorted(opened))


def test_out_passes_through_the_records_only():
    from exopipe.phase3.config import shared
    S = importlib.import_module('exopipe.phase3.steps.serve')
    sub, deep = argparse.Namespace(tier='sublst'), argparse.Namespace(tier='deep')
    assert S.keyed_out_writes(sub, T) == [f'{T}/_records/serve'] and S.keyed_out_writes(deep, T) is None
    for key, roots in ((KEY, shared._SERVE_SUBLST_ROOTS), (BACK_KEY, shared._SERVE_SUBLST_BACK_ROOTS)):
        with keyed(key, roots=()):
            assert CLI._guard_out(T, key, S, sub), 'no root opened'
        with keyed(key):                                                 # as entered
            assert CLI._guard_out(T, key, S, sub) is None
        with keyed(key, roots=roots):
            assert CLI._guard_out(T, key, S, sub) is None
            for k, mod, args in ((key, S, deep), (key, S, None), (key, None, sub), ('pages:sublst:replace', S, sub),
                                 (None, S, sub), ('serve', S, sub)):
                assert CLI._guard_out(T, k, mod, args), (k, args)
            for parts in (lambda a, o: [], lambda a, o: ['/fast/gh/main/phase3/sublst_pages'],
                          lambda a, o: [os.path.join(o, '_records', 'serve'), os.path.join(o, 'review_lists')]):
                assert CLI._guard_out(T, key, types.SimpleNamespace(keyed_out_writes=parts), sub), parts
        with keyed(key, roots=[r for r in roots if not r.endswith('_records/serve')]):
            assert CLI._guard_out(T, key, S, sub)


# ---- the guards ------------------------------------------------------------------------------------------------------

def test_the_guards_refuse_production_without_the_key():
    """Against the committed production paths, under a key that does not open them: every guard refuses before its
    write (nothing below runs: scripts.run is replaced by a failing stub)."""
    def no_script(*a, **k):
        raise AssertionError('a script ran past its guard')
    plan = prod_plan()
    with keyed('pages:sublst:replace'), patched((scripts, 'run', no_script)):
        for fn in (lambda: SB.build_lock(plan).__enter__(), lambda: SB.remove_stale_build(f'{T}/Run_SLSTB.build'),
                   lambda: SB.scint_cache_args(f'{T}/Run_SLSTB.build'),
                   lambda: hub.registry_lock(CFG.serve.HUB_DIR).__enter__(),
                   lambda: hub.update(plan, [('V', '10-min', ['port=8787'])])):
            why = refusal(fn)
            assert why and 'G23' in why, why
    assert SB.scint_cache_args(os.path.join(tempfile.gettempdir(), 'x', 'Run_SLSTB.build')) == []   # scratch: nothing


def test_the_guards_write_only_where_the_key_opens():
    """A temporary production root R: with the key opening R's copies of the paths, each guarded write is made; with a
    key that opens only the pointer, the coalescing slot refuses before anything is created."""
    with tempfile.TemporaryDirectory(prefix='serve_sublst_replace_') as R:
        plan = prod_plan(root=R)
        B = SB.build_dir(plan)
        os.makedirs(os.path.join(B, 'x'))
        cache = os.path.join(R, 'cache', 'table_index_v2.json')
        opened = [os.path.join(R, x) for x in ('.sublst_cumulative_build.lock', 'Run_SLSTB.build',
                                               'review_hub/.registry.lock')] + [cache]
        with keyed(KEY, roots=opened, prod_roots=[R]), patched((CFG.serve, 'SUBLST_SCINT_CACHE', cache)):
            with SB.build_lock(plan):
                assert os.path.isfile(SB.build_lock_path(plan))
            SB.remove_stale_build(B)
            assert not os.path.exists(B)
            assert SB.scint_cache_args(B) == ['--cache', cache]
            with hub.registry_lock(plan.hub_dir):
                assert os.path.isfile(os.path.join(plan.hub_dir, '.registry.lock'))
            assert 'G23' in refusal(hub.update, plan, [('V', '10-min', ['port=8787'])])   # registry.json not opened
        os.makedirs(os.path.join(B, 'x'))
        with keyed(KEY, roots=[os.path.join(R, 'Run_SLSTB')], prod_roots=[R]):
            assert 'G23' in refusal(SB.remove_stale_build, B) and os.path.isdir(B)
            assert 'G23' in refusal(SB.build_lock(plan).__enter__)
            why = refusal(SB.coalesced, argparse.Namespace(), types.SimpleNamespace(run_id='t'), plan, ('build',),
                          lambda *a: 0)
            assert why and 'coalescing slot' in why, why
            assert not os.path.exists(os.path.join(R, 'Run_SLSTB.versions'))


def test_a_keyed_run_reads_the_tess_table_without_refreshing_it():
    from exopipe.phase3.lib.pages import tess_orbits

    class U:
        def __init__(self):
            self.checks = []

        def refuse(self, why):
            raise Refusal(why)

        def check(self, *a, **k):
            self.checks.append(a)
    assert CFG.pages_deep.TESS_REFRESH_IN_READER is True
    for stale in (None, 'ends 2026-12-01T00:00:00, before now'):
        with patched((tess_orbits, 'stale_for_reader', lambda table, now=None, s=stale: s),
                     (tess, 'orbit_table', lambda: '/x/tess/TESS_orbit_times.csv')):
            with keyed(None):
                assert '--no-refresh' not in tess.reader_args(U())               # production's reader refreshes
            with keyed(KEY):
                if stale is None:
                    assert '--no-refresh' in tess.reader_args(U())
                else:
                    why = refusal(tess.reader_args, U())
                    assert why and KEY in why and 'never writes the shared table' in why, why



def test_a_keyed_serve_writes_no_bytecode():
    """steps/serve.keyed_no_bytecode: a keyed run sets PYTHONDONTWRITEBYTECODE=1 for every script it runs (the scripts'
    environment inherits it) and stops this process writing bytecode; a run without a key changes nothing."""
    S = importlib.import_module('exopipe.phase3.steps.serve')
    saved = (os.environ.get('PYTHONDONTWRITEBYTECODE'), sys.dont_write_bytecode)
    try:
        os.environ.pop('PYTHONDONTWRITEBYTECODE', None)
        sys.dont_write_bytecode = False
        with keyed(None):
            assert S.keyed_no_bytecode() is False and 'PYTHONDONTWRITEBYTECODE' not in os.environ
        with keyed(KEY):
            assert S.keyed_no_bytecode() is True and sys.dont_write_bytecode
            assert scripts._base_env().get('PYTHONDONTWRITEBYTECODE') == '1'
    finally:
        if saved[0] is None:
            os.environ.pop('PYTHONDONTWRITEBYTECODE', None)
        else:
            os.environ['PYTHONDONTWRITEBYTECODE'] = saved[0]
        sys.dont_write_bytecode = saved[1]


# ---- the pages pinned to the adopted legacy run (p9413 / p9414) ------------------------------------------------------

def legacy_run(d):
    """A legacy run directory U in ``d``: one journal line in judgements_V and in each FP sample's journal, the
    samples' queues, the catalog views."""
    U = os.path.join(d, 'Run_SLSTB')
    for J in ('judgements_V', 'judgements_fpsample_V_20261022', 'judgements_fpsample_I_20261022'):
        os.makedirs(os.path.join(U, J))
        with open(os.path.join(U, J, 'judgements.jsonl'), 'w') as f:
            f.write('{"id": "a", "label": "real"}\n')
    os.makedirs(os.path.join(U, 'judgements'))
    for x in 'VI':
        with open(os.path.join(U, 'judgements', f'queue_fpsample_{x}_20261022.txt'), 'w') as f:
            f.write('a\n')
        os.makedirs(os.path.join(U, f'source_catalogs_{x}'))
        with open(os.path.join(U, f'source_catalogs_{x}', 'x_survivors.csv'), 'w') as f:
            f.write('rank,source_id\n1,a\n')
    return U


def registry(d, entries):
    """registry.json and registered_pages.json of a temporary two-port directory ``d``."""
    import json
    os.makedirs(d, exist_ok=True)
    for f in (CFG.serve.TWO_PORT_REGISTRY, CFG.serve.TWO_PORT_REGISTERED):
        with open(os.path.join(d, f), 'w') as fh:
            json.dump({'pages': entries}, fh)


def entry(pid, run, labels):
    return {'id': pid, 'kind': 'review', 'code': '/x/classify_transients.py',
            'argv': ['--run', run, '--queue', os.path.join(run, 'judgements', 'q.txt'), '--labels-dir',
                     os.path.join(run, labels), '--catalog-dir', os.path.join(run, 'source_catalogs_V')], 'env': {}}


def test_the_fp_samples_are_pinned_to_the_adopted_version():
    """Config: exactly the 10-minute FP ground-truth samples p9413 / p9414 are pinned to the adopted version of
    Run_SLSTB (serve.PAGES 'version': 'adopted'). plan.Page: before the adoption the page's run is the legacy run, after
    it the adopted version's fixed path (its queue there); a pointer without one adopted version leaves the page
    unpinned, and pinned.check_page refuses it (the entry kept)."""
    from exopipe.phase3.lib.serve import pinned, plan as planmod, versions
    S = CFG.serve
    ad = {(t, k): c for (t, k), c in S.PAGES.items() if c.get('version') == 'adopted'}
    assert set(ad) == {('sublst', 'fp-sample-V'), ('sublst', 'fp-sample-I')}, sorted(ad)
    assert all(c['family'] == 'pinned' and c['run'] == 'Run_SLSTB'
               and (c['port'], k[1][-1]) in ((9413, 'V'), (9414, 'I')) for k, c in ad.items()), ad
    with tempfile.TemporaryDirectory(prefix='serve_sublst_replace_pin_') as d:
        U = legacy_run(os.path.join(d, 'sublst'))
        p = types.SimpleNamespace(tier='sublst', offset=0, run_name='Run_SLSTB', U=None, U_src=None, parity=True, out=d)
        c = S.PAGES[('sublst', 'fp-sample-V')]
        pg = planmod.Page(p, 'fp-sample-V', c)
        assert pg.root == U and not pg.unpinned
        a = versions.adopt(U, note='test')
        pg = planmod.Page(p, 'fp-sample-V', c)
        assert pg.root == a.run and not pg.unpinned and pg.at('queue') == os.path.join(a.run, c['queue'])
        with patched((versions, 'adopted_run', lambda U_: None)):
            pg = planmod.Page(p, 'fp-sample-V', c)
        assert pg.unpinned and pg.root == U
        why = refusal(pinned.check_page, types.SimpleNamespace(note=lambda *a_: None),
                      types.SimpleNamespace(code=lambda pg_: '/x'), pg)
        assert why and 'without one adopted version' in why and 'entry kept' in why, why

def test_adopt_alone_and_the_readers_retention_keeps():
    """versions.adopt: the legacy run moved into its versions root as <mtime>-adopted and U pointed at it, the content
    unchanged (a journal line written through U lands in the file the fixed path names); a second adopt refuses.
    versions.adopted_run names the fixed path. Retention keeps a version a registered page reads at its fixed path
    (versions.registered_readers), also when it is neither served nor among the newest; without that page it would be
    retired; an unreadable registry keeps every version."""
    from exopipe.phase3.lib.serve import versions
    with tempfile.TemporaryDirectory(prefix='serve_sublst_replace_adopt_') as d:
        U = legacy_run(d)
        os.utime(U, (1764114660, 1764114660))                     # the legacy run's mtime, 2025-11-25: its version id
        assert versions.adopted_run(U) == U                       # not a pointer: the legacy run itself
        a = versions.adopt(U, note='test')
        assert os.path.islink(U) and a.vid.endswith('-adopted') and versions.served(U).vid == a.vid
        assert versions.adopted_run(U) == a.run and os.path.isdir(a.run)
        with open(os.path.join(U, 'judgements_fpsample_V_20261022', 'judgements.jsonl'), 'a') as f:
            f.write('{"id": "b", "label": "fp"}\n')
        with open(os.path.join(a.run, 'judgements_fpsample_V_20261022', 'judgements.jsonl')) as f:
            assert len(f.read().splitlines()) == 2
        assert 'already a pointer' in refusal(versions.adopt, U)
        versions.seal_adopted(a, note='test')
        for n in range(2):                                         # two newer sealed versions; U names the last
            B = os.path.join(d, f'B{n}')
            os.makedirs(os.path.join(B, 'judgements_V'))
            for f_ in ('judgements_V/judgements.jsonl', 'master_catalog.csv'):   # a journal is mutable: not sealed
                with open(os.path.join(B, f_), 'w') as f:
                    f.write('{}\n')
            v = versions.place(U, B, note='test')
            versions.switch(U, v, note='test', record=versions.seal(v, note='test'))
        tp = os.path.join(d, 'two_port')
        with patched((CFG.serve, 'TWO_PORT_DIR', tp)):
            why = {x.vid: (k, w) for x, k, w in versions.retention(U, keep=1)}
            assert why[a.vid][0] == 'retire', why                  # no registry: the adopted version is retired
            registry(tp, [entry('p9413', a.run, 'judgements_fpsample_V_20261022'),
                          entry('p8787', U, 'judgements_V')])
            assert versions.registered_readers(versions.root_of(U)) == {a.vid: ['p9413']}
            why = {x.vid: (k, w) for x, k, w in versions.retention(U, keep=1)}
            assert why[a.vid][0] == 'keep' and 'p9413' in why[a.vid][1], why
            with open(os.path.join(tp, CFG.serve.TWO_PORT_REGISTRY), 'w') as f:
                f.write('{not json')
            rows = versions.retention(U, keep=1)
            assert all(k == 'keep' for _x, k, _w in rows), rows


class FakePage:
    def __init__(self, key, port, family, c, run_name='Run_SLSTB', root=None):
        self.key, self.port, self.family, self.c, self.run_name, self.root = key, port, family, c, run_name, root
        self.unpinned = None


def fake_plan(d, U):
    """A production-shaped plan of the sub-LST review family (its four pages and the two pinned FP samples) on U."""
    own = [FakePage(k, p, 'review', {'labels': f'judgements_{k}'})
           for k, p in (('V', 8787), ('I', 8788), ('V_multi', 8789), ('I_multi', 8790))]
    pin = [FakePage(f'fp-sample-{x}', p, 'pinned', {'version': 'adopted', 'labels': f'judgements_fpsample_{x}_20261022',
                                                     'queue': f'judgements/queue_fpsample_{x}_20261022.txt',
                                                     'catalog': f'source_catalogs_{x}'})
           for x, p in (('V', 9413), ('I', 9414))]
    return types.SimpleNamespace(tier='sublst', family='review', run_name='Run_SLSTB', out=d, parity=False, U=U,
                                 U_src=U, pages=own, all_pages=own + pin, hub_dir=os.path.join(d, 'hub'), lsts=[])


def test_the_pointer_readers_gate():
    """sublst_build.pointer_readers: a registered page reading a path under the pointer U that neither the carry
    (serve.SUBLST_JOURNALS) nor the repoint (the pinned pages) covers is listed - another page's run, queue or catalog
    under U, an own page whose labels directory is not carried, an unreadable registry; a sibling run whose name begins
    with U's, a fixed version path and the own pages' carried journals are not. run() refuses on it before any write
    (the coalescing slot is never reached)."""
    with tempfile.TemporaryDirectory(prefix='serve_sublst_replace_readers_') as d:
        U = legacy_run(d)
        plan = fake_plan(d, U)
        tp = os.path.join(d, 'two_port')
        fixed = os.path.join(d, 'Run_SLSTB.versions', '20261125T233100Z-adopted', 'Run_SLSTB')
        ok = [entry('p8787', U, 'judgements_V'), entry('p8788', U, 'judgements_I'),
              entry('p9413', U, 'judgements_fpsample_V_20261022'),
              entry('p9414', fixed, 'judgements_fpsample_I_20261022'),
              entry('p9300', U + '_GRPB_PREVIEW_20261026', 'judgements_I_groupB'),
              {'id': 'p7000', 'kind': 'review', 'argv': ['--run', '/elsewhere', '--labels-dir', U + '/judgements_V/']}]
        with patched((CFG.serve, 'TWO_PORT_DIR', tp)):
            assert SB.pointer_readers(plan) == []                 # no registry
            registry(tp, ok)
            assert SB.pointer_readers(plan) == [], SB.pointer_readers(plan)
            bad = ok + [entry('p9999', U, 'judgements_V'), entry('p8789', U, 'judgements_X'),
                        entry('p8790', U, 'judgements_I_multi')]
            registry(tp, bad)
            got = SB.pointer_readers(plan)
            ids = sorted({pid for pid, _x, _w in got})
            assert ids == ['p8789', 'p9999'], got
            assert any(pid == 'p8789' and 'not carried' in w for pid, _x, w in got), got
            assert {x for pid, x, _w in got if pid == 'p9999'} >= {U, os.path.join(U, 'source_catalogs_V')}, got
            why = refusal(SB.run, argparse.Namespace(), types.SimpleNamespace(run_id='t'), plan, ('build', 'start'))
            assert why and 'R4 pointer readers' in why and 'p9999' in why, why
            assert not os.path.exists(os.path.join(d, 'Run_SLSTB.versions')), 'the gate wrote'
            with open(os.path.join(tp, CFG.serve.TWO_PORT_REGISTERED), 'w') as f:
                f.write('{not json')
            got = SB.pointer_readers(plan)
            assert any(pid is None and 'could not be read' in w for pid, _x, w in got), got


def test_the_repoint_adopts_under_the_journal_locks_then_registers_at_the_fixed_path():
    """sublst_build.repoint_stage on a legacy U with a placed build: U adopted (versions.adopt) while the journal locks
    of serve.SUBLST_JOURNALS and the pinned pages' journals are held (the files the two-port POSTs lock), the adopted
    run given its manifest, then the pinned pages registered at the fixed path (pinned.register_stage, stubbed) - and
    only then is the stage done (the switch follows). A second repoint with the registry naming the fixed path
    registers nothing. A registration that does not serve both pages refuses and moves the placed build back to B."""
    import fcntl
    from exopipe.phase3.core.record import Run
    from exopipe.phase3.lib.serve import pinned, two_port, versions
    with tempfile.TemporaryDirectory(prefix='serve_sublst_replace_repoint_') as d:
        U = legacy_run(d)
        plan = fake_plan(d, U)
        tp = os.path.join(d, 'two_port')
        registry(tp, [entry('p8787', U, 'judgements_V'), entry('p9413', U, 'judgements_fpsample_V_20261022')])
        B = os.path.join(d, 'Run_SLSTB.build')
        os.makedirs(os.path.join(B, 'judgements_V'))
        with open(os.path.join(B, 'judgements_V', 'judgements.jsonl'), 'w') as f:
            f.write('{}\n')
        state = {'version': versions.place(U, B, note='test')}
        R = versions.root_of(U)
        js = list(CFG.serve.SUBLST_JOURNALS) + ['judgements_fpsample_V_20261022', 'judgements_fpsample_I_20261022']
        seen, regs = {}, []
        real_adopt = versions.adopt

        def adopt(U_, note=''):                                  # every journal lock held while U is adopted
            for J in js:
                fd = os.open(two_port.journal_lock_file(R, J), os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    seen[J] = 'free'
                except OSError:
                    seen[J] = 'held'
                finally:
                    os.close(fd)
            return real_adopt(U_, note)

        def pp_of(args, plan_):
            fx = versions.adopted_run(U)
            pages = [FakePage(f'fp-sample-{x}', p, 'pinned', {}, root=fx) for x, p in (('V', 9413), ('I', 9414))]

            def registered_run(pg):
                import json
                with open(os.path.join(tp, CFG.serve.TWO_PORT_REGISTRY)) as f:
                    e = {x['id']: x for x in json.load(f)['pages']}.get(f'p{pg.port}')
                return e['argv'][1] if e else None
            return types.SimpleNamespace(pages=pages, registered_run=registered_run)

        def register_stage(run_, pp, st, utc, serve=('fp-sample-V', 'fp-sample-I')):
            regs.append([pg.root for pg in pp.pages])
            registry(tp, [entry(f'p{pg.port}', pg.root, f'judgements_fpsample_{pg.key[-1]}_20261022')
                          for pg in pp.pages if pg.key in serve])
            st['served'].update({k: (f'/rec/{k}.json', {}) for k in serve})
        with patched((CFG.serve, 'TWO_PORT_DIR', tp), (versions, 'adopt', adopt), (SB, 'pinned_plan', pp_of),
                     (pinned, 'register_stage', register_stage)):
            run = Run('serve', ['test'], os.path.join(d, 'out'), CFG, config_sections=None)
            u = SB.repoint_stage(run, argparse.Namespace(), plan, state)
            fx = versions.adopted_run(U)
            assert u.status == 'done' and u.name == 'sublst_Run_SLSTB_repoint_check', (u.name, u.status, u.reason)
            assert seen == {J: 'held' for J in js}, seen
            assert os.path.islink(U) and fx.endswith('-adopted/Run_SLSTB') and regs == [[fx, fx]], (fx, regs)
            a = versions.served(U)
            assert (a.record() or {}).get('state') == 'sealed' and versions.verify(a)[0]
            assert os.path.isdir(state['version'].run)              # the placed build stays for the switch
            regs.clear()
            u = SB.repoint_stage(Run('serve', ['test'], os.path.join(d, 'out2'), CFG, config_sections=None),
                                 argparse.Namespace(), plan, state)
            assert u.status == 'done' and u.name == 'sublst_Run_SLSTB_repoint' and regs == [], (u.name, regs)
            assert any('already registered there' in n for n in u.notes), u.notes
            registry(tp, [entry('p9413', U, 'judgements_fpsample_V_20261022')])     # back on the pointer
            with patched((pinned, 'register_stage', lambda r_, pp, st, utc: register_stage(r_, pp, st, utc,
                                                                                         ('fp-sample-V',)))):
                u = SB.repoint_stage(Run('serve', ['test'], os.path.join(d, 'out3'), CFG, config_sections=None),
                                     argparse.Namespace(), plan, state)
            assert u.status == 'refused' and 'fp-sample-I' in u.reason and 'moved back' in u.reason, u.reason
            assert os.path.isdir(B) and not os.path.isdir(state['version'].dir), 'not moved back'
            # an ERROR (not a refusal) in the registration or in the check unit moves the placed version back too
            for n, broken in enumerate(('register', 'check')):
                state = {'version': versions.place(U, B, note='test')}

                def failing(r_, pp, st, utc, broken=broken):
                    if broken == 'register':
                        raise OSError(5, 'registry unwritable')
                    st['served'].update({k: None for k in ('fp-sample-V', 'fp-sample-I')})   # unreadable records
                with patched((pinned, 'register_stage', failing)):
                    try:
                        SB.repoint_stage(Run('serve', ['test'], os.path.join(d, f'out_err{n}'), CFG,
                                             config_sections=None), argparse.Namespace(), plan, state)
                    except (OSError, TypeError) as e:
                        assert 'moved back' in str(e), (broken, e)
                    else:
                        raise AssertionError(f'{broken}: no error raised')
                assert os.path.isdir(B) and not os.path.isdir(state['version'].dir), (broken, 'not moved back')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
