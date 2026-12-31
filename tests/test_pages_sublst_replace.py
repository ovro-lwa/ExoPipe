#!/usr/bin/env python3
"""Data-free tests of the sub-LST pages' place stage and frozen inputs (lib/pages/tier_sublst.py):
  - place_target: on the review host (its short name this host's) the local directory, elsewhere host:path;
  - the place stage's guards: the target (P17), a run of fewer than every set under a production root (P17), and
    the cumulative run's coalescing slot (G23), all before any write;
  - one panel per server key (tier_sublst.same_frame_duplicates): two members of a page detected in the same 10-minute
    frame - the lower rank (higher |S/N|) kept where the server showed the higher rank before, the other dropped and
    recorded, M14 (review_page.newest_is_served) passing; a carried panel counted as the pass's own; a panel older
    than the pass-start marker (pass_start) untouched;
  - the place stage's seal: the page run's own content tests compare its copies with the catalog prep read (the
    frozen one), never production's - a frozen rejected.csv that differs from production's is placed, and refused
    when the check compares with production's (PR-3 review);
  - pages_sublst.CODE_TREE: the frozen code tree used when no --legacy-root is given, P16 refusing a tree that is not
    one;
  - --sublst-catalog-frozen: each hour's frozen all-nights catalog named as `catalog --tier sublst` names it (10h, and
    19h's catalog_B), the reference tie of that build (the all_nights_tie rule), the refusal before any write when a
    served source_catalogs_noveto_* directory is missing or lacks its grouping record or prep's required files are
    missing (the build's own parent catalogs are not checked: not used), and prep reading them, its parent_catalogs
    link naming production's parent_catalogs_<LST> (PR-3 re-review).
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
        self.meta, self.notes, self.outputs = dict(kw), [], []

    def note(self, t):
        self.notes.append(t)

    def add_output(self, path, cls, test=True, **ctx):
        self.outputs.append((path, cls, test, ctx))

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
        u.status = 'done'                     # the block closed without a gate outcome (core.record: done)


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


def catalog(d, groups=('noveto_I_sb', 'noveto_V_sb', 'noveto_V_wb'), ungrouped=(), skip=()):
    """A frozen catalog directory: source_catalogs_<g> with grouping_table.json (none for ``ungrouped``), prep's
    required files, the localizations and the parent catalogs (minus ``skip``)."""
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    S = CFG.pages_sublst
    for g in tuple(groups) + tuple(ungrouped):
        os.makedirs(os.path.join(d, f'source_catalogs_{g}'), exist_ok=True)
        if g not in ungrouped:
            open(os.path.join(d, f'source_catalogs_{g}', BG.PROVENANCE), 'w').write('{}\n')
    extra = ('localizations_noveto/localizations.csv', 'parent_catalogs/master_R075_10h_18MHz.gaul.csv')
    for f in tuple(S.REQUIRED_FILES) + tuple(S.NIGHT_ALL_NIGHTS_FILES) + extra:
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
        assert 'empty hour: not foreseen by the dry run (input writes the selections)' in txt, txt


# ---- the place stage's guards ----------------------------------------------------------------------------------------

def made(lst, **status):
    """The units of hour ``lst`` an invocation completed before its place (unmade's list), each 'done' unless
    ``status`` names it (e.g. index_V_wb='no-input')."""
    units = [f'{lst}:{s}' for s in ('prep', 'input', 'build')] + [f'{lst}:index:{K}' for K in TS.all_sets()]
    return {n: status.get(n.split(':', 1)[1].replace(':', '_'), 'done') for n in units}


def ctx_of(E, U, sets=None, root='/nonexistent/sublst'):
    """A place-stage context: every set (or ``sets``), no night, no frozen or given catalog."""
    return types.SimpleNamespace(place_target=U + '/', sets=list(TS.all_sets() if sets is None else sets), out=E,
                                 night_dir=None, views={}, frozen=None, catalog_dir=None, root=root)


def test_place_stage_guards_target_and_slot_before_any_write():
    """Under a production root: a target the run's key does not open refuses (P17); a target it opens but a coalescing
    slot it does not refuses too (G23, as serve guards it); a run of fewer than every set (--stokes I) refuses with
    both open (P17: the placed version would serve no V pages); a run this invocation did not make whole - prep,
    input, build and the index of every set, an earlier record not enough (P17, PR #264 review) - refuses; in the
    pages of a night a staging that is not the hour's own refuses (guard_staging) - each before any write (no
    versions root, no slot, the placement never called); with both open, every set built and the run made whole (an
    index of a set with no selected source counts, 'no-input') the run is placed, its seal and output compared with
    the catalog prep read (catalog_read), the slot's request written, and then the staging is handed to
    remove_staging (PR-5: it decides; never after a refusal). Outside the production roots neither rule applies."""
    D, E = tmpdir('prod'), tmpdir('out')
    P = os.path.join(E, 'Run_SLST14B')
    os.makedirs(P)
    U = os.path.join(D, 'Run_SLST14B')
    slot = os.path.join(D, 'Run_SLSTB.versions', '.coalesce')
    c = ctx_of(E, U)
    calls, outs, rm = [], [], []

    def fake_place(u, P_, U_, note, cat_dir, guard=None):
        calls.append((P_, U_, cat_dir) + ((guard,) if guard else ()))
        return {'stub': True}
    k = 'pages:sublst:replace'
    assert sorted(TS.all_sets()) == ['I_sb', 'I_wb', 'V_sb', 'V_wb'], TS.all_sets()
    try:
        with patched((TS, 'place_version', fake_place),
                     (TS, '_page_run_output', lambda u, U_, sw, cat: outs.append((U_, cat))),
                     (TS, 'remove_staging', lambda c_, u, lst, P_, U_, sw: rm.append(
                         (lst, P_, U_, sw, os.path.exists(os.path.join(slot, 'REQUESTED')))))):
            with keyed(None, (), (D,)):
                try:
                    TS.stage_place(c, _Run(E), {}, '14h')
                    raise AssertionError('no refusal without a key')
                except Refusal as e:
                    assert str(e).startswith('P17 place:') and 'PRODUCTION_WRITES_ALLOWED' in str(e), e
            whole = made('14h')
            with keyed(k, (U, U + '.versions'), (D,)):
                try:
                    TS.stage_place(c, _Run(E), dict(whole), '14h')
                    raise AssertionError('no refusal of the slot')
                except Refusal as e:
                    assert str(e).startswith('P17 place: G23') and 'the coalescing slot' in str(e) and slot in str(e), e
            with keyed(k, (U, U + '.versions', slot), (D,)):
                for sets in (['I_sb', 'I_wb'], []):                                   # --stokes I; no set
                    try:
                        TS.stage_place(ctx_of(E, U, sets), _Run(E), dict(whole), '14h')
                        raise AssertionError(f'no refusal of the sets {sets}')
                    except Refusal as e:
                        assert str(e).startswith('P17 place:') and 'would serve no pages of' in str(e) \
                            and 'V_sb' in str(e), e
                # PR #264 review: only a page run this invocation made whole (an earlier stage record is not enough)
                for drop in ([], ['14h:build'], ['14h:prep', '14h:index:V_wb'], ['14h:index:I_sb']):
                    try:
                        TS.stage_place(c, _Run(E), {n: v for n, v in whole.items() if n not in drop} if drop else {},
                                       '14h')
                        raise AssertionError(f'no refusal without {drop or "any stage"}')
                    except Refusal as e:
                        assert str(e).startswith(f'P17 place: {U} is under the production root {D}; this invocation '
                                                 f'did not complete {drop or list(whole)} (') \
                            and ': not run' in str(e) and 'an earlier stage record is not enough' in str(e), e
                # a stage that ended no-input where it must end done: prep, input, build
                for n in ('14h:prep', '14h:input'):
                    try:
                        TS.stage_place(c, _Run(E), dict(whole, **{n: 'no-input'}), '14h')
                        raise AssertionError(f'{n} no-input: no refusal')
                    except Refusal as e:
                        assert f"did not complete ['{n}'] ({n}: no-input) - " in str(e), e
                # PR #264 review round 2, THE EMPTY HOUR: no set has a selected source (the build and every index
                # no-input) - its own refusal, the served run standing; with a selection the build's no-input is not
                # an empty hour
                empty = made('14h', build='no-input', **{f'index_{K}': 'no-input' for K in TS.all_sets()})
                try:
                    TS.stage_place(c, _Run(E), dict(empty), '14h')
                    raise AssertionError('the empty hour: no refusal')
                except Refusal as e:
                    assert str(e) == (
                        "P17 place, 14h: no set has a selected source in the hour's catalog "
                        "/nonexistent/sublst/compare_14h/new_B/catalog (I_sb 0, V_sb 0, I_wb 0, V_wb 0 selected rows); "
                        f"nothing is served at {U}, nothing placed; production (sublst_pages_build.sh:13-19, "
                        "sublst_publish_lst.sh) would place an empty run - a departure, flagged"), e
                sel = os.path.join(P, 'source_catalogs', 'tenmin_selection_V_wb.csv')
                put(sel, 'a\n1\n')
                try:
                    TS.stage_place(c, _Run(E), dict(empty, **{'14h:index:V_wb': 'done'}), '14h')
                    raise AssertionError('a build no-input with a selection: no refusal')
                except Refusal as e:
                    assert "did not complete ['14h:build'] (14h:build: no-input) - " in str(e), e
                finally:
                    os.remove(sel)
                # the pages of a night: a staging run that is not the hour's own refuses before the place
                E2 = tmpdir('out2')
                os.symlink(P, os.path.join(E2, 'Run_SLST14B'))
                cn = ctx_of(E2, U)
                cn.night_dir, cn.views = '/nonexistent/night', {'14h': {'kind': 'view'}}
                try:
                    with patched((CFG.pages_sublst, 'NIGHT_OUT', E2)):   # the pages of a night stage under NIGHT_OUT
                        TS.stage_place(cn, _Run(E2), dict(whole), '14h')
                    raise AssertionError('a linked staging run: no refusal')
                except Refusal as e:
                    assert str(e).startswith('P17 place, 14h: the staging this place removes once it passed is not '
                                             'the hour\'s own:') and 'nothing placed' in str(e), e
                finally:
                    shutil.rmtree(E2, ignore_errors=True)
            assert not calls and not rm and sorted(os.listdir(D)) == [], os.listdir(D)            # nothing written
            with keyed(k, (U, U + '.versions', slot), (D,)):
                done = made('14h', index_V_wb='no-input')
                TS.stage_place(c, _Run(E), done, '14h')
            cat = '/nonexistent/sublst/compare_14h/new_B/catalog'
            assert TS.catalog_read(c, '14h') == cat
            assert calls == [(P, U, cat)] and outs == [(U, cat)] \
                and done == dict(made('14h', index_V_wb='no-input'), **{'14h:place': 'done'}), (calls, outs, done)
            assert rm == [('14h', P, U, {'stub': True}, True)], rm                     # after the slot's request
            assert os.path.isfile(os.path.join(slot, 'REQUESTED')), os.listdir(slot)
            with keyed(None, (), ()):                  # outside the production roots (a parity run): fewer sets placed
                done = {}
                TS.stage_place(ctx_of(E, U, ['I_sb', 'I_wb']), _Run(E), done, '14h')
            assert done == {'14h:place': 'done'} and len(calls) == 2, (calls, done)
    finally:
        shutil.rmtree(D, ignore_errors=True)
        shutil.rmtree(E, ignore_errors=True)


def test_settle_records_the_final_status():
    """PR #264 review round 2: a unit enters this invocation's ``done`` with the status core.record gave it when its
    block closed - done, or no-input (none written, or NoInput) - never when it ended refused (a content test that
    failed at the close, or a Refusal) or with an error."""
    from exopipe.phase3.core.record import NoInput, Run
    W = tmpdir('settle')
    try:
        run, done, f = Run('pages', ['test'], W, CFG, config_sections=None), {}, os.path.join(W, 'x.csv')
        put(f, 'a\n1\n')
        for name, how in (('a', 'output'), ('b', 'nothing'), ('c', 'failed test'), ('d', 'Refusal'), ('e', 'NoInput')):
            with run.unit(name) as u:
                if how == 'output':
                    u.add_output(f, 'pages_input', test=False)
                elif how == 'failed test':
                    u.add_output(f, 'pages_input', test=False)
                    u.check('stand-in', False, detail='a content test that fails at the close')
                elif how == 'Refusal':
                    raise Refusal('a gate')
                elif how == 'NoInput':
                    raise NoInput('nothing to do')
            TS.settle(done, name, u)
        assert [u.status for u in run.units] == ['done', 'no-input', 'refused', 'refused', 'no-input'], \
            [(u.name, u.status) for u in run.units]
        assert done == {'a': 'done', 'b': 'no-input', 'e': 'no-input'}, done
    finally:
        shutil.rmtree(W, ignore_errors=True)


def test_staging_space_gate():
    """PR #264 review: under a production root (the out root or the place target) the hour needs its base run - the
    size VERSION.json records of the version the target serves, else pages_sublst.STAGING_EST_BYTES - plus
    pages_sublst.STAGING_MIN_FREE_BYTES (100 GiB) free on the out root's file system: one byte less REFUSES, naming the
    bytes free, the bytes needed and the path; exactly enough passes; outside the production roots nothing is checked;
    the figures go into the unit's meta. free_bytes asks the nearest existing directory."""
    S = CFG.pages_sublst
    D, E = tmpdir('spaceprod'), tmpdir('spaceout')
    P, U = os.path.join(E, 'Run_SLST14B'), os.path.join(D, 'Run_SLST14B')
    c = ctx_of(E, U)
    free = {'n': 0}
    assert S.STAGING_MIN_FREE_BYTES == 100 * 2 ** 30 and S.STAGING_EST_BYTES == 50 * 10 ** 9
    try:
        n, d = TS.free_bytes(os.path.join(E, 'not', 'yet'))
        assert d == E and isinstance(n, int) and n > 0, (n, d)
        with patched((TS, 'free_bytes', lambda p: (free['n'], p))):
            with keyed(None, (), ()):                                       # no production root: not checked
                u = _U()
                TS.gate_staging_space(c, u, '14h', P)
                assert u.meta['staging_space']['checked'] is False, u.meta
            est = S.STAGING_EST_BYTES + S.STAGING_MIN_FREE_BYTES
            vid = '20261217T000000Z'
            for prod, base, how in (
                    ((D,), S.STAGING_EST_BYTES, f'pages_sublst.STAGING_EST_BYTES ({U} serves no version)'),
                    ((E,), S.STAGING_EST_BYTES, f'pages_sublst.STAGING_EST_BYTES ({U} serves no version)'),
                    ((D,), 12345, f'the served version {vid} of {U} (VERSION.json n_bytes)')):
                if base == 12345:                                            # the target serves a sealed version
                    put(os.path.join(U + '.versions', vid, 'VERSION.json'),
                        '{"state": "sealed", "version": "%s", "n_bytes": 12345}' % vid)
                    os.makedirs(os.path.join(U + '.versions', vid, 'Run_SLST14B'))
                    os.symlink(os.path.join('Run_SLST14B.versions', vid, 'Run_SLST14B'), U)
                need = base + S.STAGING_MIN_FREE_BYTES
                assert need == (est if base != 12345 else 12345 + S.STAGING_MIN_FREE_BYTES)
                with keyed(None, (), prod):
                    free['n'] = need - 1
                    u = _U()
                    try:
                        TS.gate_staging_space(c, u, '14h', P)
                        raise AssertionError(f'one byte short: no refusal ({prod})')
                    except Refusal as e:
                        assert str(e) == (
                            f'P17 staging space, 14h: {need - 1} bytes ({(need - 1) / 2 ** 30:.1f} GiB) free on the '
                            f'file system of {E}; {need} bytes ({need / 2 ** 30:.1f} GiB) needed: the base run, {base} '
                            f'bytes ({how}), plus 0 window Masters written anew x {S.STAGING_MASTER_EST_BYTES} bytes '
                            f'({NONE_COUNTED}), plus pages_sublst.STAGING_MIN_FREE_BYTES '
                            f'{S.STAGING_MIN_FREE_BYTES} - nothing of the hour\'s page run written'), e
                    free['n'] = need
                    u = _U()
                    TS.gate_staging_space(c, u, '14h', P)
                    lk = ('nothing served' if base != 12345 else
                          'not the pages of a night: what is carried may be copied')
                    assert u.meta['staging_space'] == dict(path=E, free_bytes=need, need_bytes=need, base_bytes=base,
                                                           linked_bytes=0, linked=lk, base=how,
                                                           margin_bytes=S.STAGING_MIN_FREE_BYTES, new_masters=0,
                                                           master_bytes=S.STAGING_MASTER_EST_BYTES,
                                                           masters=NONE_COUNTED), u.meta
            assert not os.path.exists(P)
    finally:
        shutil.rmtree(D, ignore_errors=True)
        shutil.rmtree(E, ignore_errors=True)


NONE_COUNTED = 'none counted: the base run is no sealed served version with a readable manifest'


def sealed_version(U, vid, n_bytes, entries):
    """``U`` made a pointer to the sealed version ``vid`` (VERSION.json n_bytes ``n_bytes``) whose MANIFEST.tsv lists
    ``entries`` [(kind, relative path, size)]."""
    R = os.path.join(U + '.versions', vid)
    put(os.path.join(R, 'VERSION.json'), '{"state": "sealed", "version": "%s", "n_bytes": %d, "manifest": '
                                         '"MANIFEST.tsv"}' % (vid, n_bytes))
    put(os.path.join(R, 'MANIFEST.tsv'), ''.join(f'{k}\t{rel}\t{n}\t0\t{"x" if k == "l" else ""}\t\n'
                                                 for k, rel, n in entries))
    os.makedirs(os.path.join(R, os.path.basename(U)))
    os.symlink(os.path.join(os.path.basename(U) + '.versions', vid, os.path.basename(U)), U)


def member_tables(cat, S, T, members, survivors):
    """<cat>/source_catalogs_noveto_<S>_<T>/a_source_members.csv (rows (source_id, cand_id, det_date, band)) and, unless
    ``survivors`` is None, a_sources_survivors.csv (its source_ids)."""
    d = os.path.join(cat, f'source_catalogs_noveto_{S}_{T}')
    put(os.path.join(d, 'a_source_members.csv'), 'source_id,cand_id,det_date,band,det_snr\n'
        + ''.join(f'{a},{b},{n},{bd},5\n' for a, b, n, bd in members))
    if survivors is not None:
        put(os.path.join(d, 'a_sources_survivors.csv'), 'source_id,n\n' + ''.join(f'{a},1\n' for a in survivors))


def test_new_masters_and_render_space():
    """The follow-up of #284 (07h's 0.90 GB unlinked write was ~40 new window Masters): prep's staging space adds the
    leave-one-out window Masters sublst_pages_prep.py makes from the catalog directory (masters_prep_makes: a surviving
    source's member of the hour, by its night and window, both Stokes) that the served version's manifest does not hold,
    each at the mean size of the version's Masters; without a catalog directory, or a sealed version with its manifest,
    none are counted. The build's render space gate (gate_render_space) needs the blocks to render times the mean size
    of a block in the version it carries from (the bytes under candidates/ over its rank*.png), else
    pages_sublst.STAGING_BLOCK_EST_BYTES, plus the margin: one byte less REFUSES, naming the figures; exactly enough
    passes; outside the production roots nothing is checked."""
    from exopipe.phase3.lib.serve import versions
    S = CFG.pages_sublst
    assert S.STAGING_BLOCK_EST_BYTES == 258143 and S.STAGING_MASTER_EST_BYTES == 18892011
    D, E = tmpdir('mastprod'), tmpdir('mastout')
    P, U, C = os.path.join(E, 'Run_SLST07B'), os.path.join(D, 'Run_SLST07B'), os.path.join(E, 'cat07')
    c = ctx_of(E, U)
    N1, N2, N3 = '2026-12-01', '2026-12-02', '2026-12-03'
    free = {'n': 0}
    try:
        member_tables(C, 'V', 'sb', [('s1', 'x_07h_1', f'{N1}T3', '32MHz'),       # held, both Stokes: none new
                                     ('s1', 'x_07h_2', f'{N1}T4', '32MHz'),       # new: 2
                                     ('s2', 'x_07h_3', f'{N2}T0', '41MHz'),       # not a survivor
                                     ('s1', 'x_08h_4', f'{N1}T5', '32MHz'),       # another hour
                                     ('s1', 'x_07h_5', N1, '32MHz'),              # no window
                                     ('s1', 'x_07h_6', f'{N1}T4', '32MHz')], ['s1'])   # the same key again
        member_tables(C, 'I', 'wb', [('s3', 'y_07h_1', f'{N3}T1', '32-41MHz')], ['s3'])   # new: 2
        member_tables(C, 'I', 'sb', [('s4', 'z_07h_1', f'{N3}T2', '32MHz')], None)        # no survivors table
        assert TS.masters_prep_makes(C, '07h') == {(N1, 3, '32MHz'), (N1, 4, '32MHz'), (N3, 1, '32-41MHz')}
        assert TS.masters_prep_makes(os.path.join(E, 'absent'), '07h') == set()
        sealed_version(U, '20261218T000000Z', 5000, [
            ('f', f'loo_masters/07h_{N1}/32MHz/I/loo_master_w3.fits', 100),
            ('f', f'loo_masters/07h_{N1}/32MHz/V/loo_master_w3.fits', 300),
            ('f', 'candidates/V/c1/rank00001_07h_x.png', 500), ('f', 'candidates/V/c1/page.json', 100),
            ('f', 'candidates/I/c2/rank00002_07h_x.png', 700), ('l', 'candidates/V/c3/rank00003_07h_x.png', 0),
            ('f', 'source_catalogs/x.csv', 4000)])
        v = versions.served(U)
        with patched((TS, 'free_bytes', lambda p: (free['n'], p))):
            with keyed(None, (), (D,)):
                mhow = (f'6 Masters of {C} (sublst_pages_prep.py:93-127), 2 held by the served version; the mean of '
                        f'the 2 in the served version')
                need = 5000 + 4 * 200 + S.STAGING_MIN_FREE_BYTES
                sp = TS.staging_space(c, P, C, '07h')
                assert (sp['masters'], sp['master_bytes'], sp['masters_how'], sp['need']) == (4, 200, mhow, need), sp
                sp = TS.staging_space(c, P, None, '07h')
                assert (sp['masters'], sp['masters_how'], sp['need']) == (
                    0, 'none counted: no catalog directory', 5000 + S.STAGING_MIN_FREE_BYTES), sp
                free['n'] = need - 1
                try:
                    TS.gate_staging_space(c, _U(), '07h', P, C)
                    raise AssertionError('one byte short of the new Masters: no refusal')
                except Refusal as e:
                    assert f'needed: the base run, 5000 bytes (the served version {v.vid} of {U} (VERSION.json ' \
                           f'n_bytes)), plus 4 window Masters written anew x 200 bytes ({mhow}), plus ' in str(e), e
                free['n'] = need
                u = _U()
                TS.gate_staging_space(c, u, '07h', P, C)
                assert u.meta['staging_space']['new_masters'] == 4 and u.meta['staging_space']['masters'] == mhow
                # the render space gate: 3 blocks to render at the version's mean block, 650 bytes
                bhow = 'the mean of the 2 in the served version'
                for blocks_v, each, how in ((v, 650, bhow), (None, S.STAGING_BLOCK_EST_BYTES,
                                                             'pages_sublst.STAGING_BLOCK_EST_BYTES')):
                    need = 3 * each + S.STAGING_MIN_FREE_BYTES
                    free['n'] = need - 1
                    try:
                        TS.gate_render_space(c, _U(), '07h', P, 3, blocks_v)
                        raise AssertionError('one byte short of the blocks: no refusal')
                    except Refusal as e:
                        assert str(e) == (
                            f'P17 render space, 07h: {need - 1} bytes ({(need - 1) / 2 ** 30:.1f} GiB) free on the '
                            f'file system of {E}; {need} bytes ({need / 2 ** 30:.1f} GiB) needed: 3 blocks to render x '
                            f'{each} bytes ({how}), plus pages_sublst.STAGING_MIN_FREE_BYTES '
                            f'{S.STAGING_MIN_FREE_BYTES} - no block rendered'), e
                    free['n'] = need
                    u = _U()
                    TS.gate_render_space(c, u, '07h', P, 3, blocks_v)
                    assert u.meta['render_space'] == dict(path=E, free_bytes=need, need_bytes=need, blocks=3,
                                                          block_bytes=each, block=how,
                                                          margin_bytes=S.STAGING_MIN_FREE_BYTES), u.meta
            with keyed(None, (), ()):                                       # no production root: not checked
                free['n'] = 0
                u = _U()
                TS.gate_render_space(c, u, '07h', P, 3, v)
                assert u.meta['render_space']['checked'] is False, u.meta
        os.unlink(v.path('MANIFEST.tsv'))                                   # no manifest: the configured estimates
        with patched((TS, 'free_bytes', lambda p: (free['n'], p))), keyed(None, (), (D,)):
            sp = TS.staging_space(c, P, C, '07h')
            assert (sp['masters'], sp['master_bytes'], sp['masters_how']) == (0, S.STAGING_MASTER_EST_BYTES,
                                                                              NONE_COUNTED), sp
            free['n'] = 10 ** 15
            u = _U()
            TS.gate_render_space(c, u, '07h', P, 3, v)
            assert u.meta['render_space']['block_bytes'] == S.STAGING_BLOCK_EST_BYTES, u.meta
        assert not os.path.exists(P)
    finally:
        shutil.rmtree(D, ignore_errors=True)
        shutil.rmtree(E, ignore_errors=True)


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def loom_fits(path):
    """A header-only FITS file whose primary header carries the LOOM card (a leave-one-out window Master's)."""
    cards = ['SIMPLE  =                    T', 'BITPIX  =                    8', 'NAXIS   =                    0',
             "LOOM    = 'stand-in'", 'END']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(''.join(c.ljust(80) for c in cards).ljust(2880).encode('ascii'))


def test_place_seal_compares_with_the_catalog_prep_read():
    """MUST-FIX 1 of the PR-3 review: the frozen catalog's rejected.csv differs from production's (as in 23 of the 24
    hours); the page run's copies are the frozen catalog's. The real place stage (place_version, versions.publish with
    the real sublst_page_run content test as the seal's check) compares the copies with the catalog prep read
    (catalog_read: the frozen one) and places the run; the unit's output carries that catalog as its recorded context
    (for a re-test of the record: core.record.resume_check). The same check compared with production's catalog (the
    name's default, what the seal did before) refuses before the switch, and the served version stays. Under the
    production root only a page run this invocation made whole is placed (PR #264 review)."""
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.serve import versions
    W = tmpdir('seal')
    D, root, E = os.path.join(W, 'prod'), os.path.join(W, 'cats'), os.path.join(W, 'out')
    sl = os.path.join(D, 'sublst')
    U = os.path.join(D, 'transients', 'Run_SLST10B')
    slot = os.path.join(D, 'transients', 'Run_SLSTB.versions', '.coalesce')
    try:
        fzd = catalog(os.path.join(root, 'catalog_10h_B'))
        prod = os.path.join(sl, 'compare_10h', 'new_B', 'catalog')
        P = os.path.join(E, 'Run_SLST10B')
        for src, mine in (('master_catalog.csv', 'master_catalog.csv'), ('v_deep_images.csv', 'v_deep_images.csv'),
                          ('pertie/pertie_detections.csv', 'pertie_detections.csv'), ('rejected.csv', 'rejected.csv'),
                          ('detection_ts.csv', 'detection_ts.csv')):
            txt = f'col\n{mine}\n'
            put(os.path.join(fzd, src), txt + ('frozen\n' if mine == 'rejected.csv' else ''))
            put(os.path.join(prod, src), txt + ('production\n' if mine == 'rejected.csv' else ''))
            put(os.path.join(P, mine), txt + ('frozen\n' if mine == 'rejected.csv' else ''))
        put(os.path.join(P, 'rejected_index.npz'), 'npz stand-in')
        put(os.path.join(P, 'source_catalogs', 'localizations.csv'), 'a\n1\n')
        loom_fits(os.path.join(P, 'loo_masters', 'w', '18MHz', 'I', 'loo_master_w1.fits'))
        with patched((CFG.catalog_sublst, 'CAT_ROOT', root), (CFG.pages_sublst, 'CODE_TREE', None),
                     (CFG.paths, 'SUBLST_ROOT', sl)):
            args = parse(['--tier', 'sublst', '--lsts', '10h', '--sublst-catalog-frozen', '--out', E,
                          '--sublst-place-target', U + '/'])
            c = TS.context(args, _Run(E))
            assert c.frozen['10h']['problems'] == [] and c.root == sl, c.frozen
            assert TS.catalog_read(c, '10h') == fzd and sorted(c.sets) == sorted(TS.all_sets()), c.sets
            # the premise: the copies equal the frozen catalog's, and differ from production's in rejected.csv only
            bad = [r for r in validate.run('sublst_page_run', P) if not r['passed']]
            assert len(bad) == 1 and f"copies differ from {prod}: ['rejected.csv']" in bad[0]['detail'], bad
            assert all(r['passed'] for r in validate.run('sublst_page_run', P, cat_dir=fzd))
            k = 'pages:sublst:replace'
            with keyed(k, (U, U + '.versions', slot), (D,)):
                # PR #264 review: the page run (no candidates/) is placed only as one this invocation made whole -
                # the place stage alone (an earlier record of every other stage) is refused, nothing written
                try:
                    TS.stage_place(c, _Run(E), {}, '10h')
                    raise AssertionError('the place stage alone: no refusal')
                except Refusal as e:
                    assert 'this invocation did not complete' in str(e), e
                assert versions.served(U) is None and not os.path.exists(U + '.versions'), os.listdir(D)
                run, done = _Run(E), made('10h')
                TS.stage_place(c, run, done, '10h')
                v1 = versions.served(U)
                assert done == dict(made('10h'), **{'10h:place': 'done'}) and v1 is not None, done
                with open(os.path.join(U, 'rejected.csv')) as f:
                    assert f.read().endswith('frozen\n')
                u = run.units[-1]
                assert u.meta['catalog_read'] == fzd, u.meta
                # PR-5: a re-place keeps its staging run (its driver deletes it after its own content test)
                assert u.meta['staging'] == {'kept': P, 'why': 'not the pages of a night'} and os.path.isdir(P), u.meta
                outs = [o for o in u.outputs if o[1] == 'sublst_page_run']
                assert outs == [(U, 'sublst_page_run', False, {'cat_dir': fzd})], u.outputs
                # the empty hour (PR #264 review round 2): the served version named, standing
                empty = made('10h', build='no-input', **{f'index_{K}': 'no-input' for K in TS.all_sets()})
                try:
                    TS.stage_place(c, _Run(E), empty, '10h')
                    raise AssertionError('the empty hour: no refusal')
                except Refusal as e:
                    assert str(e).startswith(f"P17 place, 10h: no set has a selected source in the hour's catalog "
                                             f"{fzd} (I_sb 0, V_sb 0, I_wb 0, V_wb 0 selected rows); the served "
                                             f"version {v1.vid} of {U} stands, nothing placed; production ") \
                        and str(e).endswith('would place an empty run - a departure, flagged'), e
                assert versions.served(U).vid == v1.vid and len(versions.all_versions(U)) == 1, versions.all_versions(U)
                # the check as it was (production's catalog, the run name's default): refused before the switch
                put(os.path.join(P, 'candidates', 'V', 'x.txt'), 'a changed page')
                with patched((TS, 'catalog_read', lambda c_, lst: None)):
                    try:
                        TS.stage_place(c, _Run(E), made('10h'), '10h')
                        raise AssertionError('production\'s catalog: no refusal')
                    except Refusal as e:
                        assert str(e).startswith('P17 place:') and 'sublst_page_run' in str(e) \
                            and 'rejected.csv' in str(e), e
                assert versions.served(U).vid == v1.vid and not os.path.exists(os.path.join(U, 'candidates')), \
                    versions.served(U)
                # the catalog prep read gone at the seal: refused, never a compare silently skipped
                with patched((TS, 'catalog_read', lambda c_, lst: os.path.join(W, 'gone'))):
                    try:
                        TS.stage_place(c, _Run(E), made('10h'), '10h')
                        raise AssertionError('an absent catalog: no refusal')
                    except Refusal as e:
                        assert 'is no directory' in str(e), e
                assert versions.served(U).vid == v1.vid
    finally:
        shutil.rmtree(W, ignore_errors=True)


# ---- one panel per server key ----------------------------------------------------------------------------------------

def server_stub(W):
    """Legacy roots whose ops root holds a classify_transients.py with the frozen server's PNG_RE (and nothing else)."""
    ops = os.path.join(W, 'stub_ops')
    os.makedirs(ops, exist_ok=True)
    with open(os.path.join(ops, 'classify_transients.py'), 'w') as f:
        f.write("import re\nPNG_RE = re.compile(r'^rank\\d+_(\\d{2}h)_(\\d{4}-\\d{2}-\\d{2}(?:_bin\\d+)?)_"
                "([A-Za-z0-9]+?)' r'(_blind)?\\.png$')\n")
    return {'ops': ops, 'clv15': os.path.join(W, 'stub_clv15')}


def test_same_frame_duplicates_keep_one_panel_per_server_key():
    """Two members of one page detected in the same 10-minute frame (10h, 2025-01-05 bin 4, 27 MHz, as in the 10h
    sandbox re-place): both panels written by this pass, the higher rank the newer, as the builder writes them (whole
    frames per shard, a frame's rows in rank order: build_tenmin_pages.py:348-349), so the server showed the
    higher-rank (lower |S/N|) member and M14 refuses the other - the sandbox's refusal, reproduced. The lower rank is
    kept (a deliberate change of the member shown), the other deleted and recorded, and M14 passes on the kept one; a
    blind panel and another band are left alone. A panel older than the pass start (the marker's time: pass_start) is
    never touched; with the kept panel newer it is not the one served and M14 refuses it (P holds none under the
    keyed form). A carried panel (the night path; a hard link to the earlier run's file, its old time kept) counts as
    the pass's own: kept when its rank is lower (its time untouched), its name in the run deleted when a rendered
    one's rank is lower (the earlier run's file stays)."""
    from exopipe.phase3.lib.pages import tests as PT
    W = tmpdir('dups')
    try:
        roots = server_stub(W)
        png_re = common.server_png_re(roots)
        P = os.path.join(W, 'Run_SLST10B')
        d = os.path.join(P, 'candidates', 'I', 'J0748+1105_10h_2025-01-05_27MHz')
        os.makedirs(d)
        t0 = TS.pass_start(P)
        mark = os.path.join(P, 'logs', 'build_pass_start')
        assert os.path.isfile(mark) and os.path.getmtime(mark) == t0 and open(mark).read().endswith('Z\n'), mark

        def panel(name, t, where=d):
            p = os.path.join(where, name)
            with open(p, 'wb') as f:
                f.write(b'png stand-in')
            os.utime(p, (t, t))
            return p
        stale = panel('rank00900_10h_2025-01-05_bin4_27MHz.png', t0 - 3600)     # an earlier pass's
        keep = panel('rank01020_10h_2025-01-05_bin4_27MHz.png', t0 + 5)
        drop = panel('rank01022_10h_2025-01-05_bin4_27MHz.png', t0 + 9)        # its shard finished last
        blind = panel('rank01023_10h_2025-01-05_bin4_27MHz_blind.png', t0 + 9)
        other = panel('rank01021_10h_2025-01-05_bin4_32MHz.png', t0 + 2)
        bad = PT.newest_is_served(keep, roots=roots, tier='sublst')
        assert not bad[0] and 'rank01022' in bad[2], bad                      # the sandbox's refusal, reproduced
        dups = TS.same_frame_duplicates(P, png_re, t0)
        rel = os.path.relpath(d, P)
        assert dups == [dict(dir=rel, dropped=os.path.basename(drop), kept=os.path.basename(keep))], dups
        assert not os.path.exists(drop) and all(os.path.isfile(p) for p in (keep, stale, blind, other))
        assert os.path.getmtime(stale) == t0 - 3600                           # untouched
        ok = PT.newest_is_served(keep, roots=roots, tier='sublst')
        assert ok[0], ok
        assert PT.newest_is_served(other, roots=roots, tier='sublst')[0]
        st = PT.newest_is_served(stale, roots=roots, tier='sublst')
        assert not st[0] and 'rank01020' in st[2] and 'not the one served' in st[2], st   # M14 still refuses it
        assert TS.same_frame_duplicates(P, png_re, t0) == []                  # idempotent
        # the night path: carried panels (hard links to the earlier run's files, which keep their old times)
        B = os.path.join(W, 'base', 'Run_SLST10B', 'candidates', 'V', 'J0100+0100_10h_2025-01-06_Red')
        e = os.path.join(P, 'candidates', 'V', 'J0100+0100_10h_2025-01-06_Red')
        os.makedirs(B)
        os.makedirs(e)
        b1 = panel('rank00007_10h_2025-01-06_bin2_Red.png', t0 - 86400, B)
        c1 = os.path.join(e, 'rank00005_10h_2025-01-06_bin2_Red.png')
        os.link(b1, c1)                                                        # carried under its present rank
        r1 = panel('rank00006_10h_2025-01-06_bin2_Red.png', t0 + 4, e)          # rendered again this pass
        b2 = panel('rank00003_10h_2025-01-06_bin3_Red.png', t0 - 86400, B)
        c2 = os.path.join(e, 'rank00009_10h_2025-01-06_bin3_Red.png')
        os.link(b2, c2)
        r2 = panel('rank00008_10h_2025-01-06_bin3_Red.png', t0 + 4, e)          # a lower rank than the carried one
        dups = TS.same_frame_duplicates(P, png_re, t0, carried=[c1, c2])
        rel = os.path.relpath(e, P)
        assert dups == [dict(dir=rel, dropped=os.path.basename(r1), kept=os.path.basename(c1)),
                        dict(dir=rel, dropped=os.path.basename(c2), kept=os.path.basename(r2))], dups
        assert os.path.isfile(c1) and os.path.getmtime(c1) == t0 - 86400 and not os.path.exists(r1)
        assert os.path.isfile(r2) and not os.path.exists(c2)
        assert os.path.isfile(b2) and os.path.getmtime(b2) == t0 - 86400       # the earlier run's file stays
        for p in (c1, r2):
            assert PT.newest_is_served(p, roots=roots, tier='sublst')[0], p
        # the build stage drops them after its shards and before its content tests and outputs
        import inspect
        src = inspect.getsource(TS.stage_build)
        assert src.index('t0 = pass_start(P)') < src.index('ThreadPoolExecutor') < src.index('night.link_blocks') \
            < src.index('same_frame_duplicates(P, png_re, t0, carried)') \
            < src.index("night.test(P, sets, frames, dropped=[os.path.join(d['dir'], d['dropped']) for d in dups])") \
            < src.index("'review_page'"), 'stage_build order'
        # the record keeps the count apart from the rows without an image (page_blocks.json, per set)
        assert "same_frame_duplicates_dropped=counts[K]['same_frame_duplicates_dropped']" in src
    finally:
        shutil.rmtree(W, ignore_errors=True)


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
    """A complete catalog has no problem (its tie outside a production root: <catalog>/_side/compare_<LST>/new_B/tie;
    a source_catalogs_veto_* directory, which prep does not copy, is not checked); a served source_catalogs_noveto_*
    directory without grouping_table.json, a missing served sb directory, a missing file prep requires or a missing
    catalog each refuse the WHOLE run before any write (no page run, nothing under --out); the build's own parent
    catalogs are not checked (the page run links production's: PR-3 re-review), so none or a dangling one is no
    problem; the dry run names each; --epochs, --sublst-catalog-dir or no --lsts with --sublst-catalog-frozen refuse
    at once."""
    W = tmpdir('frozen')
    root = os.path.join(W, 'cats')
    out = os.path.join(W, 'out')
    try:
        catalog(os.path.join(root, 'catalog_10h_B'), ungrouped=('veto_V_wb',))
        catalog(os.path.join(root, 'catalog_B'), ungrouped=('noveto_V_sb',))             # 19h
        catalog(os.path.join(root, 'catalog_11h_B'), skip=('table_filter.csv',))
        catalog(os.path.join(root, 'catalog_13h_B'), groups=('noveto_I_sb',),
                skip=('parent_catalogs/master_R075_10h_18MHz.gaul.csv',))
        g14 = os.path.join(catalog(os.path.join(root, 'catalog_14h_B')), 'parent_catalogs',
                           'master_R075_14h_Red.gaul.csv')
        os.symlink(os.path.join(W, 'collect_14h_B', 'gone.gaul.csv'), g14)
        # the code tree is not this test's subject: the default roots, never the committed tree on /lustre
        with patched((CFG.catalog_sublst, 'CAT_ROOT', root), (CFG.pages_sublst, 'CODE_TREE', None)):
            fz = TS.frozen_catalogs(['10h', '19h', '11h', '12h', '13h', '14h'])
            assert fz['10h']['problems'] == [], fz['10h']
            assert fz['10h']['tie'] == os.path.join(root, 'catalog_10h_B', '_side', 'compare_10h', 'new_B', 'tie',
                                                    'tie_members.csv'), fz['10h']['tie']
            assert len(fz['19h']['problems']) == 1 and 'source_catalogs_noveto_V_sb has no grouping_table.json' in \
                fz['19h']['problems'][0], fz['19h']
            assert fz['11h']['problems'] == [f'{root}/catalog_11h_B lacks table_filter.csv'], fz['11h']
            assert fz['12h']['problems'] == [f'no catalog directory {root}/catalog_12h_B'], fz['12h']
            d13 = f'{root}/catalog_13h_B'
            assert fz['13h']['problems'] == [f'{d13} holds no source_catalogs_noveto_V_sb directory'], fz['13h']
            assert fz['14h']['problems'] == [] and os.path.islink(g14) and not os.path.exists(g14), fz['14h']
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
            buf, real_sp, sp_args = io.StringIO(), TS.staging_space, []

            def spy_sp(c_, P_, cat=None, lst=None):            # the dry run counts Masters from the catalog it reads
                sp_args.append((cat, lst))
                return real_sp(c_, P_, cat, lst)
            with contextlib.redirect_stdout(buf), patched((TS, 'staging_space', spy_sp)):
                rc = TS.run(args, _Run(out))
            txt = buf.getvalue()
            assert sp_args == [(f'{root}/catalog_10h_B', '10h'), (f'{root}/catalog_11h_B', '11h')], sp_args
            assert rc == 2 and 'WOULD REFUSE: 11h: P18 frozen catalog' in txt and 'table_filter.csv' in txt, txt
            assert f'catalogue {root}/catalog_10h_B' in txt and 'WOULD REFUSE: 10h: P18' not in txt, txt
            assert txt.count('gate staging space: not checked (neither the out root nor the place target') == 2, txt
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
    EXOPIPE3_PAGES_CATALOG and the build's tie as EXOPIPE3_PAGES_TIE; the page run's parent_catalogs link names
    production's parent_catalogs_<LST> (pages_sublst.PARENT_LINK), as every other run's does, not the frozen
    catalog's own (PR-3 re-review: durable on Lustre, the one set of the night passes and the cumulative); its
    output's context is the catalog read (catalog_read). The script is stubbed (its run captured; reported failed,
    then passed)."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    W = tmpdir('prep')
    root, out = os.path.join(W, 'cats'), os.path.join(W, 'out')
    try:
        tree = frozen_tree(os.path.join(W, 'frz'))
        catalog(os.path.join(root, 'catalog_B'))
        seen, ok, copies = [], {'ok': False}, []

        def fake_lrun(u, script, a, env=None, cwd=None, log=None, **kw):
            seen.append((script, list(a), dict(env or {})))
            # the wrapper runs from its byte-identical copy (FIX-20261218-V2-PAGES-SUBLST-PREP-WRAPPER-UNDER-FROZEN-
            # GUARD), the records naming the pinned file
            copies.append((script, kw.get('record_as'), os.path.isfile(script) and open(script, 'rb').read()))
            return types.SimpleNamespace(ok=ok['ok'], reason='stub')
        real_sp, sp_args = TS.staging_space, []

        def spy_sp(c_, P_, cat=None, lst=None):                # the follow-up of #284: the catalog read counts Masters
            sp_args.append((cat, lst))
            return real_sp(c_, P_, cat, lst)
        with patched((CFG.catalog_sublst, 'CAT_ROOT', root), (CFG.pages_sublst, 'CODE_TREE', tree),
                     (CI, 'check', lambda *a: (True, 'stub')), (TS.mirror, 'gate', lambda *a: []),
                     (common, 'lrun', fake_lrun), (CFG.site, 'REVIEW_HOST', None), (TS, 'staging_space', spy_sp)):
            args = parse(['--tier', 'sublst', '--lsts', '19h', '--sublst-catalog-frozen', '--out', out])
            c = TS.context(args, _Run(out))
            try:
                TS.stage_prep(c, _Run(out), {}, '19h')
                raise AssertionError('the stub did not fail')
            except Refusal as e:
                assert 'pages prep failed: stub' in str(e), e
            assert not os.path.lexists(os.path.join(out, 'Run_SLST19B', 'parent_catalogs'))
            ok['ok'] = True
            run, done = _Run(out), {}
            TS.stage_prep(c, run, done, '19h')
            u = run.units[-1]
            link = os.path.join(out, 'Run_SLST19B', 'parent_catalogs')
            assert os.readlink(link) == f'{c.root}/parent_catalogs_19h' == u.meta['parent_catalogs'], os.readlink(link)
            assert u.outputs == [(os.path.join(out, 'Run_SLST19B'), 'sublst_page_run', True,
                                  {'cat_dir': os.path.join(root, 'catalog_B')})], u.outputs
            assert TS.catalog_read(c, '19h') == os.path.join(root, 'catalog_B') and done == {'19h:prep': 'done'}
            assert u.meta['staging_space']['checked'] is False, u.meta
            assert u.meta['prep_wrapper']['pinned'] == TS.PREP_WRAPPER and u.meta['prep_wrapper']['copy'] == seen[-1][0]
            # PR #264 review, the staging space gate: under a production root, too little room refuses the hour after
            # its earlier page run is removed and before anything of the new one is written (the script never runs)
            P = os.path.join(out, 'Run_SLST19B')
            need = CFG.pages_sublst.STAGING_EST_BYTES + CFG.pages_sublst.STAGING_MIN_FREE_BYTES
            with keyed(None, (), (W,)):
                for room in (need - 1, need):
                    run, done = _Run(out), {}
                    with patched((TS, 'free_bytes', lambda p: (room, p))):
                        try:
                            TS.stage_prep(c, run, done, '19h')
                            assert room == need, 'one byte short: no refusal'
                        except Refusal as e:
                            assert room == need - 1 and str(e).startswith(
                                f'P17 staging space, 19h: {need - 1} bytes') and f'file system of {out};' in str(e) \
                                and '(pages_sublst.STAGING_EST_BYTES (no local place target))' in str(e), e
                            assert not os.path.lexists(P) and len(seen) == 2 and done == {}, (os.listdir(out), seen)
                    assert run.units[-1].meta['staging_space']['free_bytes'] == room, run.units[-1].meta
            assert done == {'19h:prep': 'done'} and len(seen) == 3 and os.path.isdir(P), (done, seen)
            # a tie table of another build of the hour (2026-12-31: nine hours searched again for the 10-minute switch kept
            # November's, whose identifiers name other detections) refuses before the earlier page run is removed and before
            # the script runs; the build's own table passes; none at all is allowed (an annotation)
            tie = os.path.join(root, 'catalog_B', '_side', 'compare_19h', 'new_B', 'tie', 'tie_members.csv')
            os.makedirs(os.path.dirname(tie))
            with open(os.path.join(root, 'catalog_B', 'selected_all.csv'), 'w') as f:
                f.write('cand_id,stokes,band,snr\nc1,I,46MHz,7.50\nc2,V,46MHz,8.00\n')
            open(os.path.join(P, 'kept'), 'w').close()
            for rows, want in (('c1,I,46MHz,7.10\n', '1 whose stokes/band/snr differ'),
                               ('c1,I,46MHz,7.50\nc9,I,46MHz,7.70\n', '1 not in its selection')):
                with open(tie, 'w') as f:
                    f.write('cand_id,stokes,band,snr\n' + rows)
                run, done = _Run(out), {}
                try:
                    TS.stage_prep(c, run, done, '19h')
                    raise AssertionError(f'a tie table of another build was taken: {rows!r}')
                except Refusal as e:
                    assert str(e).startswith('pages of 19h: ') and want in str(e) and 'reftie' in str(e), e
                assert os.path.exists(os.path.join(P, 'kept')) and len(seen) == 3 and done == {}, (os.listdir(P), done)
            with open(tie, 'w') as f:
                f.write('cand_id,stokes,band,snr\nc2,V,46MHz,8.00\n')
            run, done = _Run(out), {}
            TS.stage_prep(c, run, done, '19h')
            assert done == {'19h:prep': 'done'} and len(seen) == 4 and not os.path.exists(os.path.join(P, 'kept')), done
            assert seen.pop()[2] == seen[0][2] and copies.pop()[1] == TS.PREP_WRAPPER
        (script, a, env) = seen[0]
        assert [x[1:] for x in seen[1:]] == [seen[0][1:]] * 2, seen
        pinned = open(TS.PREP_WRAPPER, 'rb').read()
        assert TS.PREP_WRAPPER.endswith(os.path.join('lib', 'pages', 'wraps', 'prep_catalog.py')), TS.PREP_WRAPPER
        tmp = os.path.realpath(tempfile.gettempdir()) + '/'
        assert len(copies) == 3 and all(
            s != TS.PREP_WRAPPER and os.path.basename(s) == 'prep_catalog.py' and rec == TS.PREP_WRAPPER
            and data == pinned and not os.path.lexists(os.path.dirname(s)) and os.path.realpath(s).startswith(tmp)
            for s, rec, data in copies), copies
        assert len({s for s, _, _ in copies}) == 3, copies          # a private directory per launch
        assert a == [os.path.join(tree, 'exopipe_ops', 'sublst_pages_prep.py'), 'B',
                     os.path.join(out, 'Run_SLST19B')], a
        assert env['EXOPIPE3_PAGES_CATALOG'] == os.path.join(root, 'catalog_B'), env
        assert sp_args and set(sp_args) == {(os.path.join(root, 'catalog_B'), '19h')}, sp_args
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
