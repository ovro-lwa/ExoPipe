#!/usr/bin/env python3
"""Data-free tests of the sub-LST cumulative serve's one-time allowance key 'serve:sublst:replace'
(cli.PERHOUR_BACKFILLS):
  - the key: `serve --tier sublst` over the free arguments only; never with an LST selection (the cumulative is one
    product of every LST), another stage list, --no-hub, --pages, --epochs, --parity or an injection; the per-hour
    chain's serve has the planned key 'serve:sublst:epoch', not entered;
  - the roots: exactly the paths a production serve writes (sublst_build.planned_writes) plus its records
    <TRANSIENTS_ROOT>/_records/serve, and production's merge log as its one OPS file - never the transients root, the
    LST pointers, review_lists, the hub's other files, the two-port directory's other files, the grouping;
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

def test_the_key_is_the_plain_whole_product_form():
    base = ['serve', '--tier', 'sublst']
    rid = 'R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED'
    for extra in ([], ['--dry-run'], ['--cores', 'none', '--out', '/x/y'],
                  ['--set', 'search_sublst.SIZE_RULE=production', '--ruling-for', f'search_sublst.SIZE_RULE={rid}']):
        assert keys_of(base + extra) == (KEY, None), extra
    for extra in (['--lsts', '10h'], ['--lsts', '00h,01h'], ['--stages', 'build'], ['--from', 'views'],
                  ['--until', 'start'], ['--no-hub'], ['--pages', 'V'], ['--carry-from', 'none'],
                  ['--port-offset', '3'], ['--retire-apply'], ['--epochs', ITEM], ['--parity', '--out', '/x/y'],
                  ['--injected', '--out', '/x/y']):
        assert keys_of(base + extra)[0] is None, extra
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

def test_the_key_opens_exactly_what_the_serve_writes():
    from exopipe.phase3.config import shared
    assert CFG.paths.TRANSIENTS_ROOT == T and CFG.serve.HUB_DIR == f'{T}/review_hub'
    ops = CFG.paths.OPS_ROOT
    with patched((scripts, 'ops_root', lambda: ops)):
        planned = SB.planned_writes(prod_plan())
    log = os.path.join(ops, 'sublst_cumulative.log')
    want = {p for p, _ in planned if p != log} | {f'{T}/_records/serve'}
    roots = CFG.paths.PRODUCTION_WRITES_ALLOWED[KEY]
    assert roots == shared._SERVE_SUBLST_ROOTS and len(roots) == len(set(roots)) == len(want) == 12 + 24
    assert set(roots) == want, sorted(set(roots) ^ want)
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES[KEY] == (log,) and log in {p for p, _ in planned}
    assert CFG.serve.SUBLST_SCINT_CACHE in roots
    tp = CFG.serve.TWO_PORT_DIR
    with keyed(KEY):
        for p, _ in planned:
            assert CFG.run_writes_allowed(p), p
        for p in (f'{T}/_records/serve/sublst_Run_SLSTB_build.json', f'{T}/_records/serve/_runs/x.json',
                  f'{T}/Run_SLSTB.versions/20261217T000000Z/Run_SLSTB/x', f'{T}/Run_SLSTB.versions/.coalesce/REQUESTED',
                  f'{T}/Run_SLSTB.build/master_catalog.csv', f'{T}/Run_SLST10B.versions/.lock',
                  f'{T}/Run_SLST10B.versions/20261217T000000Z/holds/h_1_2.json'):
            assert CFG.run_writes_allowed(p), p
        for p in (T, f'{T}/_records', f'{T}/_records/pages/x', f'{T}/_records/serve_x', f'{T}/review_hub',
                  f'{T}/review_hub/coverage.json', f'{T}/review_hub/data_processing.html', f'{T}/review_lists/x',
                  f'{T}/Run_SLST10B', f'{T}/Run_SLST10B/x', f'{T}/Run_SLSTB_GRPB_PREVIEW_20261026',
                  f'{T}/Run_SLSTB.prev_20261125T215155', f'{T}/grouping_sublst/x', f'{T}/sublst_nights/x',
                  f'{T}/Run_P3S5',
                  f'{T}/Run_SLST24B.versions', tp, os.path.join(tp, 'greenlit_pages.json'),
                  os.path.join(tp, 'pinned_pages.json'), os.path.join(tp, 'page_code', 'x'),
                  os.path.dirname(CFG.serve.SUBLST_SCINT_CACHE), os.path.join(ops, 'tess', 'TESS_orbit_times.csv'),
                  os.path.join(ops, 'sublst_cumulative.log.1'), '/fast/gh/main/phase3/sublst_pages',
                  CFG.paths.SUBLST_ROOT):
            assert not CFG.run_writes_allowed(p), p
    lst_versions = {f'{T}/Run_SLST{h:02d}B.versions' for h in range(24)}     # the pages' re-place key opens these too
    for key in (None, 'pages:sublst:replace', 'serve:sublst:epoch', 'serve'):
        with keyed(key):
            opened = {p for p, _ in planned if CFG.run_writes_allowed(p)}
            assert opened == (lst_versions if key == 'pages:sublst:replace' else set()), (key, sorted(opened))


def test_out_passes_through_the_records_only():
    S = importlib.import_module('exopipe.phase3.steps.serve')
    sub, deep = argparse.Namespace(tier='sublst'), argparse.Namespace(tier='deep')
    assert S.keyed_out_writes(sub, T) == [f'{T}/_records/serve'] and S.keyed_out_writes(deep, T) is None
    assert CLI._guard_out(T, KEY, S, sub) is None
    for key, mod, args in ((KEY, S, deep), (KEY, S, None), (KEY, None, sub), ('pages:sublst:replace', S, sub),
                           (None, S, sub), ('serve', S, sub)):
        assert CLI._guard_out(T, key, mod, args), (key, args)
    for parts in (lambda a, o: [], lambda a, o: ['/fast/gh/main/phase3/sublst_pages'],
                  lambda a, o: [os.path.join(o, '_records', 'serve'), os.path.join(o, 'review_lists')]):
        assert CLI._guard_out(T, KEY, types.SimpleNamespace(keyed_out_writes=parts), sub), parts
    with keyed(KEY, roots=[r for r in CFG.paths.PRODUCTION_WRITES_ALLOWED[KEY] if not r.endswith('_records/serve')]):
        assert CLI._guard_out(T, KEY, S, sub)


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


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
