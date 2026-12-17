#!/usr/bin/env python3
"""Data-free tests of the sub-LST pages' place stage and frozen inputs (lib/pages/tier_sublst.py):
  - place_target: on the review host (its short name this host's) the local directory, elsewhere host:path;
  - the place stage's guards: the target (P17) and the cumulative run's coalescing slot (G23), both before any write;
  - pages_sublst.CODE_TREE: the frozen code tree used when no --legacy-root is given, P16 refusing a tree that is not
    one;
  - --sublst-catalog-frozen: each hour's frozen all-nights catalog named as `catalog --tier sublst` names it (10h, and
    19h's catalog_B), the reference tie of that build (the all_nights_tie rule), the refusal before any write when a
    source_catalogs_* directory lacks its grouping record (or prep's required files are missing), and prep reading them.
Every write goes into temporary directories (TMPDIR); production roots are replaced by a temporary one where a test
needs one. Run:  python tests/test_pages_sublst_replace.py, or pytest.
"""
import argparse
import contextlib
import hashlib
import io
import os
import shutil
import sys
import tempfile
import types

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.phase3 import cli as CLI                     # noqa: E402
from exopipe.phase3.config import CFG, ALLOW_KEY_ENV      # noqa: E402
from exopipe.phase3.core import env as ENV                # noqa: E402
from exopipe.phase3.core.record import Refusal            # noqa: E402
from exopipe.phase3.lib.pages import common, tier_sublst as TS   # noqa: E402


@contextlib.contextmanager
def patched(*triples):
    """Set (object, attribute, value) for the block; restore every one after (an attribute that was absent is
    removed)."""
    saved = [(o, a, a in vars(o), getattr(o, a, None)) for o, a, _v in triples]
    try:
        for o, a, v in triples:
            setattr(o, a, v)
        yield
    finally:
        for o, a, had, v in reversed(saved):
            if had:
                setattr(o, a, v)
            elif a in vars(o):
                delattr(o, a)


@contextlib.contextmanager
def keyed(key, roots, prod_roots):
    """The run's allowance key ``key`` opening ``roots``, with ``prod_roots`` as the production roots (restored
    after)."""
    p, saved_env = CFG.paths, os.environ.get(ALLOW_KEY_ENV)
    saved = (p.PRODUCTION_ROOTS, p.PRODUCTION_WRITES_ALLOWED, CFG.allow_key)
    assert p.PRODUCTION_WRITES is False
    try:
        p.PRODUCTION_ROOTS = tuple(prod_roots)
        p.PRODUCTION_WRITES_ALLOWED = {key: tuple(roots)} if key else {}
        CLI._set_allow_key(CFG, key)
        yield
    finally:
        p.PRODUCTION_ROOTS, p.PRODUCTION_WRITES_ALLOWED, CFG.allow_key = saved
        if saved_env is None:
            os.environ.pop(ALLOW_KEY_ENV, None)
        else:
            os.environ[ALLOW_KEY_ENV] = saved_env


class _U:
    def __init__(self, **kw):
        self.meta, self.notes = dict(kw), []

    def note(self, t):
        self.notes.append(t)

    def add_output(self, *a, **k):
        pass

    def add_input(self, *a, **k):
        pass

    def check(self, *a, **k):
        pass


class _Run:
    def __init__(self, out):
        self.out_root, self.units = out, []

    @contextlib.contextmanager
    def unit(self, name, **kw):
        u = _U(name=name, **kw)
        self.units.append(u)
        yield u


def parse(argv):
    """`exopipe3 pages` arguments, parsed as cli.main parses them."""
    import exopipe.phase3.steps.pages as mod
    sp = argparse.ArgumentParser(prog='exopipe3 pages')
    mod.add_arguments(sp)
    CLI._common(sp, mod)
    return sp.parse_args(argv)


def tmpdir(tag):
    return tempfile.mkdtemp(prefix=f'pages_sublst_{tag}_')


def frozen_tree(root):
    """A frozen code tree (FROZEN.ok + a MANIFEST.sha256 that verifies) with the two roots."""
    for d in ('exopipe_ops', 'clv15'):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    with open(os.path.join(root, 'exopipe_ops', 'sublst_pages_prep.py'), 'w') as f:
        f.write('x = 1\n')
    with open(os.path.join(root, 'FROZEN.ok'), 'w') as f:
        f.write('ok\n')
    with open(os.path.join(root, 'MANIFEST.sha256'), 'w') as f:
        f.write(f'{hashlib.sha256(b"x = 1" + bytes([10])).hexdigest()}  exopipe_ops/sublst_pages_prep.py\n')
    return root


def catalog(d, groups=('noveto_I_sb', 'veto_V_wb'), ungrouped=(), skip=()):
    """A frozen catalog directory: source_catalogs_<g> with grouping_table.json (none for ``ungrouped``), prep's
    required files and the localizations (minus ``skip``)."""
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    S = CFG.pages_sublst
    for g in tuple(groups) + tuple(ungrouped):
        os.makedirs(os.path.join(d, f'source_catalogs_{g}'), exist_ok=True)
        if g not in ungrouped:
            open(os.path.join(d, f'source_catalogs_{g}', BG.PROVENANCE), 'w').write('{}\n')
    for f in tuple(S.REQUIRED_FILES) + tuple(S.NIGHT_ALL_NIGHTS_FILES) + ('localizations_noveto/localizations.csv',):
        if f in skip:
            continue
        os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True)
        open(os.path.join(d, f), 'w').write('a,b\n1,2\n')
    return d


# ---- place_target ----------------------------------------------------------------------------------------------------

def test_place_target_local_on_the_review_host():
    """The configured review host is this host (short name, or its full name): the local directory, no 'host:' prefix;
    another host: host:path as before (the place stage refuses it); --sublst-place-target as given; no REVIEW_HOST: the
    reason."""
    c = types.SimpleNamespace(place_target=None)
    P = '/x/Run_SLST14B'
    local = CFG.pages_sublst.PLACE_TARGET.split(':', 1)[1].format(run='Run_SLST14B')
    assert local == '/data07/gh/phase3/transients/Run_SLST14B/', local
    for host in (ENV.host(), ENV.host() + '.example.org'):
        with patched((CFG.site, 'REVIEW_HOST', host)):
            assert TS.place_target(c, P) == (local, None), host
    other = 'not' + ENV.host()
    with patched((CFG.site, 'REVIEW_HOST', other)):
        assert TS.place_target(c, P) == (f'{other}:{local}', None)
        assert TS.place_target(types.SimpleNamespace(place_target='/y/t'), P) == ('/y/t', None)
    with patched((CFG.site, 'REVIEW_HOST', None)):
        tgt, why = TS.place_target(c, P)
        assert tgt is None and 'REVIEW_HOST' in why, (tgt, why)
    # the dry run: the local target and the slot each shown with the allowance check the place stage makes
    with patched((CFG.site, 'REVIEW_HOST', ENV.host())):
        out = io.StringIO()
        c2 = types.SimpleNamespace(lsts=['14h'], stages=['place'], sets=[], roots={}, tree='/t', tree_err=None,
                                   night_dir=None, views={}, catalog_dir=None, frozen=None, base_runs=None, out='/x',
                                   root=CFG.paths.SUBLST_ROOT, shards=None, place_target=None)
        with patched((CFG.pages_sublst, 'CODE_PINNED', False)), contextlib.redirect_stdout(out):
            rc = TS.dry_run(c2, None)
        txt = out.getvalue()
        assert rc == 2 and f'target {local.rstrip("/")}: WOULD REFUSE' in txt and 'coalescing slot ' in txt, txt


# ---- the place stage's guards ----------------------------------------------------------------------------------------

def test_place_stage_guards_target_and_slot_before_any_write():
    """Under a production root: a target the run's key does not open refuses (P17); a target it opens but a coalescing
    slot it does not refuses too (G23, as serve guards it) - both before any write (no versions root, no slot, the
    placement never called); with both open the run is placed and the slot's request written."""
    D, E = tmpdir('prod'), tmpdir('out')
    P = os.path.join(E, 'Run_SLST14B')
    os.makedirs(P)
    U = os.path.join(D, 'Run_SLST14B')
    slot = os.path.join(D, 'Run_SLSTB.versions', '.coalesce')
    c = types.SimpleNamespace(place_target=U + '/', sets=[], out=E)
    calls = []

    def fake_place(u, P_, U_, note):
        calls.append((P_, U_))
        return {'stub': True}
    k = 'pages:sublst:replace'
    try:
        with patched((TS, 'place_version', fake_place), (TS, '_page_run_output', lambda u, U_, sw: None)):
            with keyed(None, (), (D,)):
                try:
                    TS.stage_place(c, _Run(E), {}, '14h')
                    raise AssertionError('no refusal without a key')
                except Refusal as e:
                    assert str(e).startswith('P17 place:') and 'PRODUCTION_WRITES_ALLOWED' in str(e), e
            with keyed(k, (U, U + '.versions'), (D,)):
                try:
                    TS.stage_place(c, _Run(E), {}, '14h')
                    raise AssertionError('no refusal of the slot')
                except Refusal as e:
                    assert str(e).startswith('P17 place: G23') and 'the coalescing slot' in str(e) and slot in str(e), e
            assert not calls and sorted(os.listdir(D)) == [], os.listdir(D)            # nothing written
            with keyed(k, (U, U + '.versions', slot), (D,)):
                done = {}
                TS.stage_place(c, _Run(E), done, '14h')
            assert calls == [(P, U)] and done == {'14h:place': 'done'}, (calls, done)
            assert os.path.isfile(os.path.join(slot, 'REQUESTED')), os.listdir(slot)
    finally:
        shutil.rmtree(D, ignore_errors=True)
        shutil.rmtree(E, ignore_errors=True)


# ---- pages_sublst.CODE_TREE ------------------------------------------------------------------------------------------

def test_code_tree_pins_the_frozen_tree():
    """CODE_TREE set and no --legacy-root: the roots are <tree>/exopipe_ops and <tree>/clv15 and P16 verifies the tree;
    --legacy-root wins over it; None (committed): the site's roots, as before; a CODE_TREE that is no frozen tree
    refuses at P16."""
    assert CFG.pages_sublst.CODE_TREE is None or isinstance(CFG.pages_sublst.CODE_TREE, str)
    W = tmpdir('code')
    try:
        tree = frozen_tree(os.path.join(W, 'frz'))
        args = parse(['--tier', 'sublst', '--lsts', '14h', '--out', W])
        with patched((CFG.pages_sublst, 'CODE_TREE', tree)):
            c = TS.context(args, _Run(W))
            assert c.roots == {'ops': os.path.join(tree, 'exopipe_ops'), 'clv15': os.path.join(tree, 'clv15')}, c.roots
            assert c.tree == tree, (c.tree, c.tree_err)
            TS.gate_code(c, _U())
            other = parse(['--tier', 'sublst', '--lsts', '14h', '--out', W, '--legacy-root', f'ops={W}/a/exopipe_ops',
                           '--legacy-root', f'clv15={W}/a/clv15'])
            c = TS.context(other, _Run(W))
            assert c.roots == {'ops': f'{W}/a/exopipe_ops', 'clv15': f'{W}/a/clv15'} and c.tree is None, c.roots
        with patched((CFG.pages_sublst, 'CODE_TREE', None)):
            c = TS.context(args, _Run(W))
            assert c.roots == common.legacy_roots([]), c.roots
        os.unlink(os.path.join(tree, 'FROZEN.ok'))
        with patched((CFG.pages_sublst, 'CODE_TREE', tree)):
            c = TS.context(args, _Run(W))
            assert c.tree is None
            try:
                TS.gate_code(c, _U())
                raise AssertionError('P16 did not refuse')
            except Refusal as e:
                assert str(e).startswith('P16') and 'pages_sublst.CODE_TREE' in str(e), e
    finally:
        shutil.rmtree(W, ignore_errors=True)


# ---- --sublst-catalog-frozen -----------------------------------------------------------------------------------------

def test_frozen_catalogs_resolve_as_the_catalog_tier_names_them():
    """The committed names: 10h reads catalog_sublst.CAT_ROOT/catalog_10h_B and 19h catalog_B (catalog_sublst
    .SFX_19H_LEGACY); each hour's tie is production's compare_<LST>/new_B/tie/tie_members.csv (the all_nights_tie rule
    for a directory under a production root). Only paths are compared: nothing need exist."""
    from exopipe.phase3.lib.catalog import tier_sublst as CT
    K = CFG.catalog_sublst
    assert (K.CAT_ROOT, K.ARM, K.SFX_19H_LEGACY, CFG.pages_sublst.ARM) == ('/fast/gh/main/phase3/sublst_catalogs', 'B',
                                                                           True, 'B')
    fz = TS.frozen_catalogs(['10h', '19h'])
    sl = CFG.paths.SUBLST_ROOT
    assert fz['10h']['catalog'] == '/fast/gh/main/phase3/sublst_catalogs/catalog_10h_B', fz['10h']
    assert fz['19h']['catalog'] == '/fast/gh/main/phase3/sublst_catalogs/catalog_B', fz['19h']
    assert fz['10h']['tie'] == f'{sl}/compare_10h/new_B/tie/tie_members.csv', fz['10h']['tie']
    assert fz['19h']['tie'] == f'{sl}/compare_19h/new_B/tie/tie_members.csv', fz['19h']['tie']
    assert sl == '/lustre/gh/main/phase3/sublst'
    for L in ('10h', '19h'):
        assert fz[L]['catalog'] == CT.lst_catalog_dir(L, 'B') == CT.default_out(types.SimpleNamespace(lsts=L))
    # another arm in one of the two sections refuses
    with patched((CFG.pages_sublst, 'ARM', 'A')):
        try:
            TS.frozen_catalogs(['10h'])
            raise AssertionError('arm mismatch not refused')
        except Refusal as e:
            assert 'P18' in str(e) and 'catalog_sublst.ARM' in str(e), e


def test_frozen_catalogs_refuse_before_any_write():
    """A complete catalog has no problem (its tie outside a production root: <catalog>/_side/compare_<LST>/new_B/tie);
    a source_catalogs_* directory without grouping_table.json, a missing file prep requires or a missing catalog each
    refuse the WHOLE run before any write (no page run, nothing under --out); the dry run names each; --epochs,
    --sublst-catalog-dir or no --lsts with --sublst-catalog-frozen refuse at once."""
    W = tmpdir('frozen')
    root = os.path.join(W, 'cats')
    out = os.path.join(W, 'out')
    try:
        catalog(os.path.join(root, 'catalog_10h_B'))
        catalog(os.path.join(root, 'catalog_B'), ungrouped=('noveto_V_sb',))             # 19h
        catalog(os.path.join(root, 'catalog_11h_B'), skip=('table_filter.csv',))
        # the code tree is not this test's subject: the default roots, never the committed tree on /lustre
        with patched((CFG.catalog_sublst, 'CAT_ROOT', root), (CFG.pages_sublst, 'CODE_TREE', None)):
            fz = TS.frozen_catalogs(['10h', '19h', '11h', '12h'])
            assert fz['10h']['problems'] == [], fz['10h']
            assert fz['10h']['tie'] == os.path.join(root, 'catalog_10h_B', '_side', 'compare_10h', 'new_B', 'tie',
                                                    'tie_members.csv'), fz['10h']['tie']
            assert len(fz['19h']['problems']) == 1 and 'source_catalogs_noveto_V_sb has no grouping_table.json' in \
                fz['19h']['problems'][0], fz['19h']
            assert fz['11h']['problems'] == [f'{root}/catalog_11h_B lacks table_filter.csv'], fz['11h']
            assert fz['12h']['problems'] == [f'no catalog directory {root}/catalog_12h_B'], fz['12h']
            for lsts in ('10h,19h', '19h'):
                args = parse(['--tier', 'sublst', '--lsts', lsts, '--sublst-catalog-frozen', '--out', out])
                try:
                    TS.run(args, _Run(out))
                    raise AssertionError('no refusal')
                except Refusal as e:
                    assert str(e).startswith('P18 --sublst-catalog-frozen: 1 problem(s)'), e
                    assert 'grouping_table.json' in str(e), e
                assert not os.path.exists(out), os.listdir(out)                       # nothing written
            args = parse(['--tier', 'sublst', '--lsts', '10h,11h', '--sublst-catalog-frozen', '--out', out,
                          '--dry-run'])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = TS.run(args, _Run(out))
            txt = buf.getvalue()
            assert rc == 2 and 'WOULD REFUSE: 11h: P18 frozen catalog' in txt and 'table_filter.csv' in txt, txt
            assert f'catalogue {root}/catalog_10h_B' in txt and 'WOULD REFUSE: 10h: P18' not in txt, txt
            for bad in (['--lsts', '10h', '--epochs', '10h_2026-12-12'], ['--epochs', '10h_2026-12-12'],
                        ['--lsts', '10h', '--sublst-catalog-dir', root], ['--sublst-night-dir', root]):
                try:
                    TS.context(parse(['--tier', 'sublst', '--sublst-catalog-frozen', '--out', out] + bad), _Run(out))
                    raise AssertionError(f'not refused: {bad}')
                except Refusal as e:
                    assert str(e).startswith('P18 --sublst-catalog-frozen'), (bad, e)
    finally:
        shutil.rmtree(W, ignore_errors=True)


def test_prep_reads_the_frozen_catalog_and_its_tie():
    """Prep of a frozen hour runs through the pinned one-line patch (wraps/prep_catalog.py) with the frozen catalog as
    EXOPIPE3_PAGES_CATALOG and the build's tie as EXOPIPE3_PAGES_TIE; the parent link stays production's
    parent_catalogs_<LST> (pages_sublst.PARENT_LINK). The script is stubbed (its run captured, reported failed)."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    W = tmpdir('prep')
    root, out = os.path.join(W, 'cats'), os.path.join(W, 'out')
    try:
        tree = frozen_tree(os.path.join(W, 'frz'))
        catalog(os.path.join(root, 'catalog_B'))
        seen = []

        def fake_lrun(u, script, a, env=None, cwd=None, log=None, **kw):
            seen.append((script, list(a), dict(env or {})))
            return types.SimpleNamespace(ok=False, reason='stub')
        with patched((CFG.catalog_sublst, 'CAT_ROOT', root), (CFG.pages_sublst, 'CODE_TREE', tree),
                     (CI, 'check', lambda *a: (True, 'stub')), (TS.mirror, 'gate', lambda *a: []),
                     (common, 'lrun', fake_lrun)):
            args = parse(['--tier', 'sublst', '--lsts', '19h', '--sublst-catalog-frozen', '--out', out])
            c = TS.context(args, _Run(out))
            try:
                TS.stage_prep(c, _Run(out), {}, '19h')
                raise AssertionError('the stub did not fail')
            except Refusal as e:
                assert 'pages prep failed: stub' in str(e), e
        (script, a, env), = seen
        assert script.endswith(os.path.join('wraps', 'prep_catalog.py')), script
        assert a == [os.path.join(tree, 'exopipe_ops', 'sublst_pages_prep.py'), 'B',
                     os.path.join(out, 'Run_SLST19B')], a
        assert env['EXOPIPE3_PAGES_CATALOG'] == os.path.join(root, 'catalog_B'), env
        assert env['EXOPIPE3_PAGES_TIE'] == os.path.join(root, 'catalog_B', '_side', 'compare_19h', 'new_B', 'tie',
                                                         'tie_members.csv'), env
        assert env['SUBLST_LST'] == '19h' and env['SUBLST_CODE_ROOT'] == tree, env
        assert CFG.pages_sublst.PARENT_LINK == '{root}/parent_catalogs_{lst}'
    finally:
        shutil.rmtree(W, ignore_errors=True)


if __name__ == '__main__':
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith('test_')]
    for n in names:
        globals()[n]()
        print('PASS', n)
