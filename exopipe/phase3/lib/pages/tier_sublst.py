"""Sub-LST tier of `exopipe3 pages` (production: the page part of ops/sublst_publish_lst.sh and ops/sublst_pages_build.sh).

Unit of work: one LST hour (item kind `lst`, core.cells.parse_lst). Per hour (the chain's `pages --tier sublst --epochs
<LST>_<date>`, ONE item, no --lsts / --sublst-night-dir / --sublst-catalog-dir): the pages of that night, i.e.
--sublst-night-dir pages_sublst.NIGHT_DIR of the item (the directory `catalog --tier sublst --incremental` wrote) for every
hour its pass viewed, with --sublst-base-runs pages_sublst.NIGHT_BASE_RUNS (the placed page runs); exit 3 (no-input) when that
catalog pass ended no-input. With --lsts or --sublst-night-dir, --epochs only adds its LSTs.
Units <LST>:prep, <LST>:input, <LST>:build, <LST>:index:<K>, <LST>:place. Page run P = <out>/Run_SLST<hh>B (production
/fast/gh/main/phase3/sublst_pages/Run_SLST<hh>B on the publish host, then rsync'ed to the review host). No fingerprint skip in
this tier (every block renders every publish, as today: sublst_pages_build.sh:9 wipes candidates/).

Stages (core.legacy.run, site PYTHON['default'], code from a VERIFIED FROZEN TREE - gate P16, pages_sublst.CODE_PINNED):
  prep   sublst_pages_prep.py <ARM> P (SUBLST_LST=<LST>) after rm -rf P; then P/parent_catalogs -> <root>/parent_catalogs_<LST>
         (production's, under --sublst-catalog-frozen too: PR-3 re-review). Under a production root the hour is refused
         before P is written when the out root's file system lacks room for it (gate_staging_space)
  input  p3t_pages_input.py P
  build  build_tenmin_pages.py P/source_catalogs/tenmin_selection_<K>.csv P <s> <n>, every shard of every set at once
         (SUBLST_SEARCH_ROOT, SUBLST_LOO_MASTER_DIR=P/loo_masters); a set whose selection holds only its header is skipped
         - then one panel per server key in a page directory (same_frame_duplicates: the lowest rank kept)
  index  p3t_pages_index.py P <K> per set, in pages.SUBLST_INDEX_ORDER (a refusal refuses the LST: P15)
  place  P as a new version of <target> (place_version: rsync into the version, its content test against P and the page
         run's own against the catalog prep read (catalog_read), sealed, the pointer switched; production: rsync -a
         --delete P/ <target>/ in place). A LOCAL target only: on the review host the target is its local directory
         (place_target), written only where the run's allowance key opens it; elsewhere the review-host copy is
         refused. Under a production root only a run of every set is placed (missing_sets), and only one this
         invocation made whole: prep, input, build and the index of every set (an earlier stage record is not enough).
         THE EMPTY HOUR, A DEPARTURE FROM PRODUCTION (flagged, PR #264 review round 2): when no set has a selected
         source in the hour's catalog (the build ends no-input), the place under a production root REFUSES and the
         served run stands (empty_hour); production (sublst_pages_build.sh:13-19, sublst_publish_lst.sh) places the
         empty run.
         The pages of a night then remove the hour's staging - P and its staged catalog view - once the place passed
         (remove_staging; its paths are checked before the place: guard_staging)
THE FROZEN CATALOGS (--sublst-catalog-frozen, with --lsts): prep reads each hour's frozen all-nights catalog of
`catalog --tier sublst` and that build's reference tie in place of the production hour's (frozen_catalogs): the
one-time re-place of the page runs (cli.PERHOUR_BACKFILLS 'pages:sublst:replace').
The review_dir merge of the served cumulative union happens at serve time (serve's sub-LST prepare) through lib/pages/merge.run
with pages.REVIEW_DIR_MERGE['sublst'].

THE PAGES OF A NIGHT (design 2.3a of plan/PER_HOUR_GAP_DESIGNS_20261111.md, stage 3; lib/pages/night.py): the same stages
and the same production scripts, with these differences.
  --sublst-night-dir <the catalog directory of a per-hour night pass>: prep reads the hour's catalog VIEW of that pass (the
      index hour_views.json names its root) through a staged directory of links, by the one-line patch of
      lib/pages/wraps/prep_catalog.py (pinned script versions: pages_sublst.PREP_SHA1). An hour the index views as its
      all-nights catalog directory is prepared from that directory, as the frozen catalogs are (its reference tie: the
      all-nights build's; c.frozen); an hour the pass did not view REFUSES.
  PLACE BY INDEX (F1 of DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION): without --lsts,
      every hour of the pass's index is made and placed whose served version is not already that entry's root at its
      state digest: the view roots the pass wrote, those it carried from an earlier pass (written_here False) and the
      hours it views as their all-nights directory alike (a later item's pages so place the hours an earlier,
      superseded item never placed). The page run's record page_blocks.json names the catalog view it was made from
      ('catalog_view': root, state digest, kind, the index and its grouping tables), so the placed version records
      it; an hour whose served version records the entry's root and state digest is skipped (its prep unit ends
      no-input). A served version without that record (the re-place of 2026-12-17; a night's pages before this) is not
      at the state, so the hour is placed once more.
  SUPERSESSION (F2): every later item that groups again replaces the grouping tables the index names (its 'tables'),
      and its views are then stale. Before each hour's prep the index's tables are compared with the grouping's present
      ones (incremental_sublst.index_superseded; while a grouping run is replacing them, again under the items' lock);
      a superseded index ends the step no-input ("superseded by grouping <sha1>") and nothing more is placed. At the
      pointer switch the place re-checks under the items' lock (incremental_sublst.night_lock_read: a read-only flock,
      held for the switch alone; versions.publish switch_guard), so a stale view is never placed last: an item that
      groups again holds that lock while it replaces the tables. Two indexes at the same tables can differ on an hour:
      an hour whose served version records a view of a NEWER index (newest_night's order: written later, the tie by the
      greater path; index_order) is not placed over - its prep ends no-input, and under the same lock at the switch its
      place ends no-input (hour_superseded; S2 of the #284 review), the step going on with its next hour.
  HARD-LINK STAGING (Fix A): the page runs and staged catalog views of a night are written under pages_sublst.NIGHT_OUT,
      on the file system of the placed runs it carries from (the run records stay under --out; the hours' leases lie
      under NIGHT_OUT, so every writer of one page run takes the same lease: lease_root, S1). Every file carried from
      the earlier page run is a hard link there: a carried file that would be a copy REFUSES the hour (night._link
      carry='link'), each carried file's inode, size and modification time must be the earlier run's (the content test
      carried.links) and, at the end of the build and again before the place, the size and modification time the
      sealed manifest of the version it was carried from records (carried.manifest, S3: a write in place changes both
      names of a hard link alike); the staging space gate counts only the bytes the hour writes unlinked.
  THE RECOVERY FORM (`pages --tier sublst --epochs newest`): the pages of the NEWEST night pass whose index is at the
      present grouping (newest_night), for when the item that superseded the others stops before its pages step; the
      same command shape as the chain line, so the same allowance key 'pages:sublst:epoch' and the same roots.
  --sublst-base-runs <the directory of the earlier page runs>: build renders only the blocks the earlier run of the hour
      cannot vouch for (a changed or new selection row, window-tie row or reference-tie row; a frame whose searched,
      predicted or window-Master files changed; anything, when the code, the all-nights catalog build, E_params.json, the
      search root or the linked directories differ) and carries the others as hard links under their present rank; prep
      carries the earlier run's leave-one-out window Masters whose inputs are unchanged.
Every page run of this tier ends its build with the content test of its blocks (night.test) and the record page_blocks.json a
later run reads to carry blocks; a run that carried blocks REFUSES when the test fails.
"""
import contextlib
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from exopipe.phase3.core import placement
from exopipe.phase3.core.record import NoInput as _NoInput
from exopipe.phase3.lib.pages import common, mirror, night

TIER = 'sublst'


def add_arguments(p):
    g = p.add_argument_group('sub-LST tier (--tier sublst)')
    g.add_argument('--sublst-place-target', metavar='DIR',
                   help='place stage destination (default pages_sublst.PLACE_TARGET, the review host - refused in the window); '
                        'a parity run passes a local directory')
    g.add_argument('--sublst-night-dir', metavar='DIR',
                   help='THE PAGES OF A NIGHT: the catalog directory of a per-hour night pass (it holds hour_views.json, '
                        'written by the stage view of `catalog --tier sublst`); each LST hour is prepared from its catalog view '
                        'of that pass. Without --lsts: every hour of its index whose served version is not already at '
                        'the entry\'s root and state digest (--epochs newest: the newest pass at the present grouping)')
    g.add_argument('--sublst-catalog-dir', metavar='DIR',
                   help='parity/scratch, one LST hour: prep reads THIS catalog directory in place of the production hour\'s '
                        '(through the same pinned one-line patch as the pages of a night)')
    g.add_argument('--sublst-catalog-frozen', action='store_true',
                   help='with --lsts only: each hour reads the frozen all-nights catalog of `catalog --tier '
                        'sublst` (catalog_sublst.CAT_ROOT/catalog_<LST>_<arm>, catalog_<arm> for 19h) and that '
                        'build\'s reference tie, through the same pinned one-line patch; REFUSES before any write '
                        'when an hour\'s catalog lacks a grouping record (grouping_table.json) in a source_catalogs_* '
                        'directory or a file prep reads')
    g.add_argument('--sublst-base-runs', metavar='DIR',
                   help='the directory of the EARLIER page runs (Run_SLST<hh>B): a block whose inputs are unchanged since the '
                        'earlier run of its hour is carried from it (a hard link) and not rendered; where the earlier run '
                        'cannot vouch, every block is rendered (lib/pages/night.py)')


class Ctx:
    pass


def frozen_tree(roots):
    """(tree, None) when the ops and clv15 roots are inside ONE verified frozen tree (FROZEN.ok + MANIFEST.sha256 whose every
    line verifies; sublst_code_root.sh:15-31), else (None, reason)."""
    ops, clv = roots.get('ops'), roots.get('clv15')
    if not ops or not clv:
        return None, 'ops and clv15 roots are both needed'
    tree = os.path.dirname(ops)
    if os.path.dirname(clv) != tree:
        return None, f'ops ({ops}) and clv15 ({clv}) are not one tree - one run never mixes code trees'
    if not (os.path.isfile(os.path.join(tree, 'FROZEN.ok')) and os.path.isfile(os.path.join(tree, 'MANIFEST.sha256'))):
        return None, f'{tree} is not a frozen code tree (no FROZEN.ok / MANIFEST.sha256)'
    # as `sha256sum -c --quiet --status MANIFEST.sha256` (sublst_code_root.sh:23): a line is '<64 hex>  <path>' (text mode)
    # or '<64 hex> *<path>' (binary mode); other lines are improperly formatted and skipped (no --strict); every formatted
    # line must verify, and a manifest with NO properly formatted line refuses (sha256sum -c exits 1 on it)
    n = 0
    with open(os.path.join(tree, 'MANIFEST.sha256')) as f:
        for line in f:
            line = line.rstrip('\n')
            esc = line.startswith('\\')                  # GNU escaping of a name holding '\' or a newline
            if esc:
                line = line[1:]
            want, sep, rel = line[:64], line[64:66], line[66:]
            if not (re.fullmatch(r'[0-9a-fA-F]{64}', want) and sep in ('  ', ' *') and rel):
                continue
            if esc:
                rel = rel.replace('\\\\', '\x00').replace('\\n', '\n').replace('\x00', '\\')
            want = want.lower()
            p = os.path.join(tree, rel)
            try:
                h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
            except OSError:
                return None, f'{tree}/MANIFEST.sha256 does not verify: {rel} unreadable'
            if h != want:
                return None, f'{tree}/MANIFEST.sha256 does not verify: {rel} changed after the freeze'
            n += 1
    if not n:
        return None, f'{tree}/MANIFEST.sha256 has no properly formatted checksum line (sha256sum -c refuses it)'
    return tree, None


def context(args, run):
    from exopipe.phase3.core import cells
    C, S = common.CFG().pages, common.CFG().pages_sublst
    c = Ctx()
    lsts = []
    if getattr(args, 'lsts', None):
        lsts = [cells.parse_lst(x) for x in cells.expand(args.lsts, universe=cells.LSTS, kind='LST')]
    nd, c.item = getattr(args, 'sublst_night_dir', None), None
    c.recovery = getattr(args, 'epochs', None) == NEWEST
    eps = [] if c.recovery else common.epochs_of(args)
    c.frozen = None
    if c.recovery:
        # THE RECOVERY FORM: the newest night pass at the present grouping (no item named; the chain line's shape)
        if nd or lsts or getattr(args, 'sublst_catalog_dir', None) or getattr(args, 'sublst_catalog_frozen', False):
            raise common.Refusal(f'P18 --epochs {NEWEST}: the pages of the newest night pass, alone (not with --lsts, '
                                 f'--sublst-night-dir, --sublst-catalog-dir or --sublst-catalog-frozen)')
        same_night_dirs()
        nd, c.item, c.recovery = newest_night()
    if getattr(args, 'sublst_catalog_frozen', False):
        if eps or nd or getattr(args, 'sublst_catalog_dir', None) or not lsts:
            raise common.Refusal('P18 --sublst-catalog-frozen: the frozen all-nights catalogs of --lsts hours only '
                                 '(not with --epochs, --sublst-night-dir or --sublst-catalog-dir)')
        c.frozen = frozen_catalogs(lsts)
    if c.recovery:
        pass
    elif eps and not (nd or lsts or getattr(args, 'sublst_catalog_dir', None)):
        # THE PER-HOUR CHAIN'S ITEM (runner.CHAINS['epoch']): the pages of the night whose `catalog --tier sublst
        # --incremental` pass wrote its own directory (pages_sublst.NIGHT_DIR), for every hour that pass viewed
        if len(eps) != 1:
            raise common.Refusal(f'P18 pages of a night: ONE --epochs item <LST>_<date> per invocation (got {len(eps)}): '
                                 f'each item is one night pass\'s directory')
        c.item = eps[0]
        same_night_dirs()
        nd = night_item_dir(*c.item)
    else:
        for lst, _d in eps:
            if lst not in lsts:
                lsts.append(lst)
    c.night_dir, c.views, c.not_viewed, c.index, c.superseded = None, {}, [], None, None
    c.carried = {}                                # S3: {LST: [(Version or None, its run, rel, this run's file)]}
    c.deferred = {}                               # NIT 1: {LST: the supersession re-check left to the switch}
    c.carry_src = {}                              # NIT 5: {LST: (the earlier run, its Version or None, its directory)}
    if nd:
        c.night_dir = os.path.abspath(nd)
        ixp = os.path.join(c.night_dir, S.NIGHT_INDEX)
        if not os.path.isfile(ixp):
            why = catalog_no_input(c.night_dir, *c.item) if c.item else ''
            if why:
                raise common.NoInput(f'{c.item[0]}_{c.item[1]}: the night pass {c.night_dir} ended no-input ({why}): no page '
                                     f'run to make')
            raise common.Refusal(f'P18 pages of a night: {c.night_dir} holds no {S.NIGHT_INDEX} (the stage view of `catalog '
                                 f'--tier sublst` writes it)')
        with open(ixp, 'rb') as f:
            raw = f.read()
        ix = json.loads(raw.decode())
        c.views, c.not_viewed = ix.get('hours') or {}, list(ix.get('not_viewed') or [])
        c.index = dict(path=ixp, written=ix.get('written'), lst=ix.get('lst'), night=ix.get('night'),
                       tables=ix.get('tables') or {}, sha1=hashlib.sha1(raw).hexdigest())
        if not lsts:                              # PLACE BY INDEX (F1): every hour of the index, whatever its kind
            lsts = sorted(c.views)
            if not lsts:
                raise common.NoInput(f'{c.night_dir}: the night pass\'s index views no hour: no page run to make')
        # an hour the index views as its all-nights catalog directory: prepared from that directory, as the frozen
        # catalogs are (F1: its served version may hold another item's stale view)
        c.frozen = {L: frozen_entry(L, c.views[L].get('all_nights') or c.views[L].get('root') or '')
                    for L in lsts if (c.views.get(L) or {}).get('kind') == 'all-nights'} or None
    base = getattr(args, 'sublst_base_runs', None)
    if not base and c.item:                       # the per-hour item: the placed page runs the cumulative serves (serve's lst_run)
        base = S.NIGHT_BASE_RUNS.format(transients_root=common.CFG().paths.TRANSIENTS_ROOT)
    c.base_runs = os.path.abspath(base) if base else None
    c.catalog_dir = os.path.abspath(args.sublst_catalog_dir) if getattr(args, 'sublst_catalog_dir', None) else None
    if c.catalog_dir and (c.night_dir or len(lsts) != 1 or not os.path.isdir(c.catalog_dir)):
        raise common.Refusal(f'P18: --sublst-catalog-dir names the catalog directory of ONE LST hour ({len(lsts)} given), is not '
                             f'used with --sublst-night-dir, and must exist ({c.catalog_dir})')
    c.ident = None
    if not lsts:
        raise common.Refusal('sub-LST: give --lsts (e.g. 14h) or --epochs (per-hour items <LST>_<date>)')
    c.lsts = lsts
    c.out = run.out_root
    # the frozen code tree the config pins (pages_sublst.CODE_TREE) unless --legacy-root names the roots; P16 checks it
    pin = [f'{k}={os.path.join(S.CODE_TREE, v)}' for k, v in sorted(common.ROOT_NAMES.items())] \
        if S.CODE_TREE and not args.legacy_root else []
    c.roots = common.legacy_roots(args.legacy_root or pin)
    c.stages = common.select_stages(args, TIER)
    c.sets = common.select_sets(args, TIER)
    c.root = common.CFG().paths.SUBLST_ROOT
    c.shards = args.shards
    c.place_target = getattr(args, 'sublst_place_target', None)
    c.tree, c.tree_err = frozen_tree(c.roots)
    return c


def same_night_dirs():
    """REFUSES when pages_sublst.NIGHT_DIR / ARM differ from catalog_sublst's (the night passes' own directories)."""
    S, K = common.CFG().pages_sublst, common.CFG().catalog_sublst
    if (S.NIGHT_DIR, S.ARM) != (K.NIGHT_DIR, K.ARM):
        raise common.Refusal(f'P18 pages of a night: pages_sublst.NIGHT_DIR / ARM ({S.NIGHT_DIR}, {S.ARM}) differ from '
                             f'the catalog\'s catalog_sublst.NIGHT_DIR / ARM ({K.NIGHT_DIR}, {K.ARM}): set both alike')


def night_item_dir(lst, night):
    """The night pass's directory of one per-hour item (pages_sublst.NIGHT_DIR, a copy of catalog_sublst.NIGHT_DIR that
    context() checks: as `catalog --tier sublst --incremental` writes it)."""
    cfg = common.CFG()
    S = cfg.pages_sublst
    return S.NIGHT_DIR.format(transients_root=cfg.paths.TRANSIENTS_ROOT, lst=lst, arm=S.ARM, night=night)


def frozen_catalogs(lsts):
    """--sublst-catalog-frozen: {LST: {'catalog', 'tie', 'problems'}}. The catalog is the hour's frozen all-nights
    catalog as `catalog --tier sublst` names it (lib/catalog/tier_sublst.lst_catalog_dir), the tie the reference-tie
    table that build stood on (its all_nights_tie rule: production's compare_<LST>/new_<arm>/tie/tie_members.csv; it
    may not exist, as in production, and prep then carries none); problems lists what refuses the run before any
    write (run): no served catalog directory source_catalogs_<SERVED_CATALOG_TAG>_<S>_sb (prep copies those, and the
    wideband ones when present: sublst_pages_prep.py:102-107), one of the served directories without its grouping
    record, or a file prep refuses without (REQUIRED_FILES and NIGHT_ALL_NIGHTS_FILES, sublst_pages_prep.py:39-48,
    71-83). The build's own parent_catalogs are not used: the page run links production's parent_catalogs_<LST>
    (stage_prep; PR-3 re-review). REFUSES when the two config sections name other arms."""
    from exopipe.phase3.lib.catalog import tier_sublst as CT
    S = common.CFG().pages_sublst
    return {lst: frozen_entry(lst, CT.lst_catalog_dir(lst, S.ARM), 'P18 --sublst-catalog-frozen') for lst in lsts}


def frozen_entry(lst, d, what='P18 pages of a night'):
    """frozen_catalogs' entry of one hour whose catalog is the all-nights directory ``d`` (--sublst-catalog-frozen: the
    hour's frozen all-nights catalog; the pages of a night: the directory the night pass's index views the hour as,
    kind 'all-nights'): dict(catalog, tie, problems). REFUSES when pages_sublst and catalog_sublst name other arms."""
    from exopipe.phase3.lib.catalog import tier_sublst as CT
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    S, K = common.CFG().pages_sublst, common.CFG().catalog_sublst
    if S.ARM != K.ARM:
        raise common.Refusal(f'{what}: pages_sublst.ARM ({S.ARM}) differs from catalog_sublst.ARM ({K.ARM}): set both '
                             f'alike')
    bad = []
    if not d or not os.path.isdir(d):
        bad.append(f'no catalog directory {d or "(none named)"}')
    else:
        tag = S.SERVED_CATALOG_TAG
        sc = sorted(glob.glob(os.path.join(d, f'source_catalogs_{tag}_*')))
        bad += [f'{d} holds no source_catalogs_{tag}_{k}_sb directory' for k in ('V', 'I')
                if not os.path.isdir(os.path.join(d, f'source_catalogs_{tag}_{k}_sb'))]
        bad += [f'{p} has no {BG.PROVENANCE}' for p in sc if not os.path.isfile(os.path.join(p, BG.PROVENANCE))]
        bad += [f'{d} lacks {f}' for f in dict.fromkeys(tuple(S.REQUIRED_FILES) + tuple(S.NIGHT_ALL_NIGHTS_FILES))
                if not os.path.exists(os.path.join(d, f))]
    return dict(catalog=d, tie=CT.all_nights_tie(lst, d, S.ARM) if d else '', problems=bad)


NEWEST = 'newest'           # `pages --tier sublst --epochs newest`: THE RECOVERY FORM (newest_night)


def newest_night():
    """THE RECOVERY FORM (F2 of DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION): the night
    pass whose index (pages_sublst.NIGHT_INDEX) is at the present grouping and was written last, among every night
    directory pages_sublst.NIGHT_DIR names (any hour, any night): for when the item that grouped last stops before its
    pages step, so that no item would place the hours of the present state. Returns (its directory, (LST, night) of its
    item, dict(index, written, candidates, at_present)). NO-INPUT when no index is at the present grouping (a grouping
    run is replacing the tables: run it again after the item); REFUSES when the present grouping cannot be read."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import incremental_sublst as IS
    cfg = common.CFG()
    S = cfg.pages_sublst
    pat = os.path.join(S.NIGHT_DIR.format(transients_root=cfg.paths.TRANSIENTS_ROOT, lst='*', arm=S.ARM, night='*'),
                       S.NIGHT_INDEX)
    cands, at = sorted(glob.glob(pat)), []
    for ixp in cands:
        try:
            with open(ixp) as f:
                ix = json.load(f)
            r = IS.index_superseded(ix.get('tables') or {}, index_grouping_dir(ix.get('tables') or {}))
        except (OSError, ValueError) as e:
            raise common.Refusal(f'P18 --epochs {NEWEST}: the index {ixp} cannot be read ({e})') from None
        except GS.StageRefusal as e:
            raise common.Refusal(f'P18 --epochs {NEWEST}: the present grouping cannot be read for {ixp}: {e}') from None
        if not r['superseded']:
            at.append((str(ix.get('written') or ''), ixp, ix))
    if not at:
        raise common.NoInput(f'--epochs {NEWEST}: none of the {len(cands)} night pass index(es) ({pat}) is at the '
                             f'present grouping: no page run to make')
    written, ixp, ix = max(at, key=lambda x: index_order(x[0], x[1]))
    item = (str(ix.get('lst') or ''), str(ix.get('night') or ''))
    nd = os.path.dirname(ixp)
    if os.path.realpath(night_item_dir(*item)) != os.path.realpath(nd):
        raise common.Refusal(f'P18 --epochs {NEWEST}: the index {ixp} names the item {item[0]}_{item[1]}, whose night '
                             f'directory is {night_item_dir(*item)}')
    return nd, item, dict(index=ixp, written=written, candidates=len(cands), at_present=[x[1] for x in at])


def index_order(written, path):
    """THE ORDER OF TWO NIGHT PASS INDEXES (newest_night; S2 of the #284 review: hour_superseded): the one written later
    (the index's 'written', compared as text, as the ISO time it is) is the newer, the tie broken by its path (the
    greater, made absolute). The newer index's key is the greater."""
    return str(written or ''), (os.path.abspath(str(path)) if path else '')


def index_grouping_dir(tables):
    """The grouping directory whose tables an index names (<dir>/grouping_<S>/detections.csv: the directory above each
    table's), '' when it names none. REFUSES when its tables lie in two directories."""
    ds = {os.path.dirname(os.path.dirname(os.path.abspath(str((t or {}).get('path') or ''))))
          for t in (tables or {}).values() if (t or {}).get('path')}
    if len(ds) > 1:
        raise common.Refusal(f'P18 pages of a night: the index names grouping tables in {len(ds)} directories '
                             f'({sorted(ds)}): one grouping per pass')
    return ds.pop() if ds else ''


def catalog_no_input(night_dir, lst, night):
    """The reason the item's catalog pass ended no-input ('' = it did not): its gate found the night in the all-nights
    directory, or its merge found no row of the night (lib/catalog/incremental_sublst.py). Read from the pass's unit records."""
    from exopipe.phase3.core import record
    unit = f'{lst}_{common.CFG().pages_sublst.ARM}'
    for st in ('frozen-state', 'merge'):
        p = record.record_path(night_dir, 'catalog', f'{unit}.{st}')
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, ValueError):
            continue
        if r.get('status') == 'no-input':
            return f'{unit}.{st}: {(r.get("reason") or "")[:300]}'
    return ''


def night_root(c=None):
    """pages_sublst.NIGHT_OUT with {transients_root} = paths.TRANSIENTS_ROOT: where the pages of a night write each
    hour's page run and staged catalog view (Fix A: the placed runs' file system, so what a page run carries is a hard
    link)."""
    cfg = common.CFG()
    return os.path.abspath(cfg.pages_sublst.NIGHT_OUT.format(transients_root=cfg.paths.TRANSIENTS_ROOT))


def stage_root(c):
    """The directory an hour's page run P and its staged catalog view lie in: night_root() in the pages of a night,
    else the out root."""
    return night_root(c) if c.night_dir else c.out


def P_of(c, lst):
    return os.path.join(stage_root(c), common.CFG().pages.RUN_DIR['sublst'].format(hh=lst[:2]))


def staged_view(c, lst):
    """<stage root>/NIGHT_STAGING of hour ``lst``: the staged catalog view prep reads in the pages of a night."""
    return os.path.join(stage_root(c), common.CFG().pages_sublst.NIGHT_STAGING.format(lst=lst))


def night_view(c, lst):
    """None outside the pages of a night; else the hour's entry of the night pass's index when its kind is view (root,
    all_nights, state_digest); None for an hour the index views as its all-nights catalog directory (F1: prepared from
    that directory, c.frozen). REFUSES for an hour the pass did not view, or of another kind."""
    if not c.night_dir:
        return None
    e = c.views.get(lst)
    if e is None:
        raise common.Refusal(f'P18 pages of a night: the night pass {c.night_dir} did not view {lst}'
                             + (' (it lists the hour as not viewed)' if lst in c.not_viewed else ''))
    if e.get('kind') == 'all-nights':
        return None
    if e.get('kind') != 'view':
        raise common.Refusal(f'P18 pages of a night: the index of {c.night_dir} names {lst} of kind {e.get("kind")!r}, '
                             f'neither view nor all-nights')
    return e


def frozen_of_hour(c, lst):
    """The frozen all-nights catalog entry hour ``lst`` is prepared from (frozen_entry), or None."""
    return (c.frozen or {}).get(lst)


def catalog_read(c, lst):
    """The catalog directory prep reads for hour ``lst`` (stage_prep) - and so the one the page run's sublst_page_run
    content tests compare its copied files with (lib/pages/tests.sublst_run, ctx cat_dir), at prep and at the place
    stage's seal alike: the pages of a night's staged view (staged_view), else --sublst-catalog-dir, else the frozen
    catalog (--sublst-catalog-frozen; the all-nights directory an index views the hour as), else production's
    compare_<LST>/new_<arm>/catalog (CATALOG_DIR).
    Without it the seal's test defaults to production's directory, whose rejected.csv differs from the frozen build's
    in 23 of the 24 hours (PR-3 review): every re-placed version would be refused."""
    S = common.CFG().pages_sublst
    if night_view(c, lst):
        return staged_view(c, lst)
    fz = frozen_of_hour(c, lst)
    if c.catalog_dir or fz:
        return c.catalog_dir or fz['catalog']
    return S.CATALOG_DIR.format(root=c.root, lst=lst, arm=S.ARM)


def frozen_of(c, lst, P, K):
    """The all-nights catalog build set K's catalogs stand on. A night run takes it from the pass's index entry of the hour
    (DECISION-20261114-PR47-CARRIED-ROOT-READERS-TAKE-TABLE-FROM-INDEX: a carried view root's own catalog_view.json is never
    read for it): the record_sha1 of the served build's key (source_catalogs_<served tag>_<K>, which prep copies as
    source_catalogs_<K>); '' when the entry names none. Otherwise night.frozen_id of the run's copy."""
    e = c.views.get(lst) if c.night_dir else None
    if e is None:
        return night.frozen_id(os.path.join(P, f'source_catalogs_{K}'))
    tag = common.CFG().pages_sublst.SERVED_CATALOG_TAG          # sublst_pages_prep.py:104 copies source_catalogs_<tag>_<K>
    return ((e.get('keys') or {}).get(f'{tag}_{K}') or {}).get('record_sha1') or ''


def carry_of(c):
    """How a page run carries the earlier run's files (night._link): 'link' in the pages of a night (Fix A: a copy
    REFUSES), else 'any'."""
    return 'link' if c.night_dir else 'any'


def catalog_view_record(c, lst):
    """F1: what the page run of hour ``lst`` of a night is made from, written into its record page_blocks.json (and so
    placed with it): the index (its path, the time it was written and its sha1) and its night directory, the hour's
    entry (kind, root, state digest, written here, its all-nights directory) and the index's grouping tables (sha1 per
    Stokes). placed_at_state compares a served version's with the index entry; hour_superseded orders its index with
    this pass's (index_order)."""
    e = c.views.get(lst) or {}
    return dict(night_dir=c.night_dir, index=(c.index or {}).get('path'), index_written=(c.index or {}).get('written'),
                index_sha1=(c.index or {}).get('sha1'), lst=lst, kind=e.get('kind'), root=e.get('root'),
                state_digest=e.get('state_digest'), written_here=e.get('written_here'), all_nights=e.get('all_nights'),
                tables={S: (t or {}).get('sha1') for S, t in ((c.index or {}).get('tables') or {}).items()})


def placed_at_state(c, lst, P):
    """F1: (True, detail) when the version the place target serves for hour ``lst`` (target_run) already records
    (page_blocks.json 'catalog_view') the index entry's root and state digest, and carries the reference-tie table a page
    run made now would carry (tie_now) - the hour is skipped; else (False, detail): no local target, nothing served, a
    version without the record (placed before it existed: placed once more), another root or state, or another tie table."""
    from exopipe.phase3.lib.serve import versions
    e = c.views.get(lst) or {}
    U = target_run(c, P)
    v = versions.served(U) if U else None
    if v is None:
        return False, ('no local place target' if not U else f'{U} serves no version')
    cv = (night.read_record(v.run) or {}).get('catalog_view') or {}
    if not cv:
        return False, f'the served version {v.vid} of {U} records no catalog view (placed before F1)'
    same = (os.path.realpath(str(cv.get('root') or '')) == os.path.realpath(str(e.get('root') or ''))
            and cv.get('state_digest') == e.get('state_digest'))
    if same:
        # the tie is measured again without a new catalog state (`catalog --tier sublst --stages reftie`): the state digest
        # does not see it, and the hour's pages would keep the old notes for good (LST 13h-15h, 2026-12-31)
        now, old = tie_now(c, lst, e), os.path.join(v.run, common.CFG().pages_sublst.NIGHT_TIE)
        if (os.path.isfile(old) != bool(now)) or (now and night._sha1(now) != night._sha1(old)):
            return False, (f'the served version {v.vid} of {U} carries another reference-tie table ({old}) than a page run '
                           f'made now would ({now or "none"})')
    return same, (f'the served version {v.vid} of {U} records the root {cv.get("root")} at state '
                  f'{str(cv.get("state_digest"))[:12]}; the index entry: {e.get("root")} at '
                  f'{str(e.get("state_digest"))[:12]}')


def tie_now(c, lst, e):
    """The reference-tie table a page run of hour ``lst`` (index entry ``e``) made now would carry (stage_prep): the
    all-nights build's (c.frozen) or the view's own copy; '' when there is none."""
    fz = (c.frozen or {}).get(lst)
    p = fz['tie'] if fz else os.path.join(str(e.get('root') or ''), common.CFG().pages_sublst.NIGHT_TIE)
    return p if p and os.path.isfile(p) else ''


def hour_superseded(c, lst, P):
    """S2 of the #284 review: the reason when the version the place target serves for hour ``lst`` (target_run)
    records (page_blocks.json 'catalog_view') a view made from a NEWER night pass index than this pass's (index_order,
    newest_night's order: written later, the tie by the greater path) - placing would put this pass's view over a newer
    one - else None. Two indexes at the same grouping tables (both current, so supersession passes them) can differ on
    an hour (the 07h and 23h passes of 2026-12-10 on hour 23h). None too when nothing is served, or the served version
    records no catalog view (placed before F1) or no index (the same index, or an older one, is placed over)."""
    from exopipe.phase3.lib.serve import versions
    U = target_run(c, P)
    v = versions.served(U) if U else None
    cv = ((night.read_record(v.run) or {}).get('catalog_view') or {}) if v else {}
    if not cv.get('index'):
        return None
    mine = index_order((c.index or {}).get('written'), (c.index or {}).get('path'))
    theirs = index_order(cv.get('index_written'), cv.get('index'))
    if theirs <= mine:
        return None
    return (f'{lst}: the served version {v.vid} of {U} records the view of the newer night pass index {theirs[1]} '
            f'(written {theirs[0] or "(no time)"}); this pass\'s index {mine[1]} (written {mine[0] or "(no time)"}) is '
            f'older (newest_night\'s order: written later, the tie by the greater path): its view is not placed over '
            f'it')


class Superseded(_NoInput):
    """F2: the night pass's index is superseded (incremental_sublst.index_superseded); a unit ends no-input with it, and
    run() then ends the step no-input."""


class HourSuperseded(_NoInput):
    """S2: the hour's served version records a view of a newer index (hour_superseded); its place unit ends no-input
    with it (nothing switched, the version discarded) and the step goes on with its next hour."""


def supersession(c, what, locked=False, lock_wait=True, hour=None):
    """F2 (DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION): None while the night pass's
    index is at the present grouping, else the reason, 'superseded by grouping <sha1> ...' (also kept in
    c.superseded). The grouping is the directory of the index's own tables (index_grouping_dir). When it cannot be
    read - a grouping run is replacing its tables - the comparison is made again under the items' lock
    (incremental_sublst.night_lock_read, waiting up to catalog_sublst.NIGHT_LOCK_WAIT_S); ``locked``: the caller holds
    that lock already. REFUSES when the grouping cannot be read under the lock. ``lock_wait`` False (the check made
    again under hour ``hour``'s lease, N2; NIT 1 of the review of the follow-up of #284): no wait for the items' lock -
    a grouping run may hold it up to NIGHT_LOCK_WAIT_S, and the holder's worst case would then exceed the lease wait of
    the next waiter (P9): when the grouping cannot be read, None (the hour goes on; the check under the items' lock at
    its switch, switch_guard, decides), the reason kept in c.deferred[hour] (recorded by the hour's prep unit)."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import incremental_sublst as IS
    tables = (c.index or {}).get('tables') or {}
    gdir = index_grouping_dir(tables)
    try:
        r = IS.index_superseded(tables, gdir or None)
    except GS.StageRefusal as e:
        if locked:
            raise common.Refusal(f'P18 {what}: the grouping {gdir} cannot be read under the items\' lock: '
                                 f'{e}') from None
        if not lock_wait:
            c.deferred[hour] = (f'{what}: the grouping {gdir or GS.sublst_dir()} cannot be read without the items\' '
                                f'lock ({e}): not waited for under the lease - the check under the items\' lock at '
                                f'the switch decides')
            return None
        try:
            with IS.night_lock_read(gdir or GS.sublst_dir(), common.CFG().catalog_sublst.NIGHT_LOCK_WAIT_S, what):
                r = IS.index_superseded(tables, gdir or None)
        except GS.StageRefusal as e2:
            raise common.Refusal(f'P18 {what}: {e2}') from None
    if not r['superseded']:
        return None
    c.superseded = (f'superseded by grouping {r["sha1"]}: the index {(c.index or {}).get("path")} was made under '
                    f'other grouping tables ({r["detail"]}); a later item grouped again, and its pages place the '
                    f'hours of the present state')
    return c.superseded


def switch_guard(c, lst, u):
    """F2 at the pointer switch: a context-manager factory for versions.publish (switch_guard) that takes the items'
    lock (night_lock_read) and compares the index with the present grouping again, held for the switch alone; a
    superseded index raises Superseded (nothing switched; the version is discarded). Under the same lock the version the
    hour serves now is compared with this pass's index (hour_superseded, S2 of the #284 review): a view of a newer
    index raises HourSuperseded (nothing switched; the version is discarded; the step goes on). The seconds waited and
    held go into the unit's meta ('switch_guard')."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import incremental_sublst as IS

    @contextlib.contextmanager
    def guard():
        gdir = index_grouping_dir((c.index or {}).get('tables') or {}) or GS.sublst_dir()
        what = f'pages of a night {lst}:place (pointer switch)'
        try:
            lock = IS.night_lock_read(gdir, common.CFG().catalog_sublst.NIGHT_LOCK_WAIT_S, what)
            lock.__enter__()
        except GS.StageRefusal as e:
            raise common.Refusal(f'P18 {e}') from None
        t0 = time.time()
        try:
            why = supersession(c, what, locked=True)
            newer = None if why else hour_superseded(c, lst, P_of(c, lst))
            u.meta['switch_guard'] = dict(lock=lock.path, waited_s=round(lock.waited_s, 3), superseded=why,
                                          hour_superseded=newer)
            if why:
                raise Superseded(f'{lst}: {why} - not switched (the version is discarded)')
            if newer:
                raise HourSuperseded(f'{newer} - not switched (the version is discarded)')
            yield
        finally:
            lock.__exit__(None, None, None)
            u.meta.setdefault('switch_guard', {})['held_s'] = round(time.time() - t0, 3)
    return guard


def base_run(c, lst):
    """The earlier page run of the hour (--sublst-base-runs), or None. REFUSES when it is this pass's own page run (prep
    removes the run directory before anything is read from it)."""
    if not c.base_runs:
        return None
    P = P_of(c, lst)
    b = os.path.join(c.base_runs, os.path.basename(P))
    if os.path.realpath(b) == os.path.realpath(P):
        raise common.Refusal(f'P18: --sublst-base-runs names this pass\'s own page run {P}: the earlier run is another directory')
    return b


def ident(c):
    """What every block of this run is rendered with besides its own rows (night.run_vouches): the code (the frozen tree's
    files, the tree's root normalized), the cross-match sample files and the search root. Computed once per run."""
    if c.ident is None:
        C, S = common.CFG().pages, common.CFG().pages_sublst
        c.ident = dict(code=night.code_digest(c.tree),
                       samples=night.samples_id(c.roots.get('clv15') or C.XMATCH_SAMPLE_DIR, C.XMATCH_SAMPLES[TIER]),
                       search_root=S.SEARCH_ROOT.format(root=c.root, arm=S.ARM))
    return c.ident


def code_env(c):
    """The frozen-tree environment (sublst_code_root.sh:28-35): SUBLST_CODE_ROOT and the import guard first on PYTHONPATH."""
    if not c.tree:
        return {}
    return {'SUBLST_CODE_ROOT': c.tree,
            'PYTHONPATH': os.path.join(c.tree, 'exopipe_ops', 'sublst_frozen_guard')}


# THE PREP WRAPPER OF A CATALOG READ IN PLACE OF THE HOUR'S (the pages of a night, --sublst-catalog-dir,
# --sublst-catalog-frozen) RUNS FROM A COPY (FIX-20261218-V2-PAGES-SUBLST-PREP-WRAPPER-UNDER-FROZEN-GUARD).
# code_env puts the frozen-code guard (<frozen tree>/exopipe_ops/sublst_frozen_guard/sitecustomize.py) first on the
# child's PYTHONPATH; it refuses a main script whose real path lies under a live code root (in production the site
# LEGACY_CODE_ROOTS, /lustre/gh/main/{clv15,exopipe_ops,exopipe}/), and a production job's code tree is
# <exopipe_ops>/jobs/_code/<commit>. The 23h 2026-12-10 retry (the first production run of pages:sublst:epoch)
# refused at its prep for that reason. The frozen-code ruling (Gregg 2026-10-11, "run each 10-minute LST from a frozen
# copy of the code taken at its launch") still holds: every production script runs from the frozen tree. The wrapper
# is v2 code by the approved per-hour pages design, pinned by the job's commit and recorded (meta.prep_wrapper; the
# records name the pinned file, core.legacy.run's record_as), so there is no silent code split: a byte-identical copy
# in a private temporary directory on node-local disk runs it.
PREP_WRAPPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wraps', 'prep_catalog.py')
# node-local disk: the copy's filesystem must be one of these, any other (Lustre, NFS, an unknown type) refuses - an
# allow-list, not a list of network filesystems (review of v2 PR 281)
LOCAL_FS = ('xfs', 'ext4', 'tmpfs', 'zfs', 'btrfs')
MOUNTS = '/proc/self/mounts'
_MOUNT_ESCAPE = re.compile(r'\\([0-7]{3})')       # a mount point's \040 (space), \011, \012, \134 (the kernel's)


def fs_type(path, mounts=None):
    """The filesystem type of ``path``: the longest mount point of ``mounts`` (MOUNTS, /proc/self/mounts) above its
    real path ('' when unknown). A mount point's octal escapes (\\040 space, \\011 tab, \\012 newline, \\134 backslash)
    are read back to their characters."""
    real, best, typ = os.path.realpath(path), '', ''
    try:
        with open(mounts or MOUNTS) as f:
            for ln in f:
                parts = ln.split()
                if len(parts) < 3:
                    continue
                mp = _MOUNT_ESCAPE.sub(lambda m: chr(int(m.group(1), 8)), parts[1])
                if (real == mp or real.startswith(mp.rstrip('/') + '/')) and len(mp) >= len(best):
                    best, typ = mp, parts[2]
    except OSError:
        return ''
    return typ


def live_code_roots():
    """The roots a frozen-code run must not run a main script from: the site LEGACY_CODE_ROOTS (the guard's live roots
    in production) and this checkout (the directory holding the exopipe package), each ending in '/'."""
    pkg = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    return tuple(os.path.realpath(r).rstrip('/') + '/' for r in list(common.CFG().site.LEGACY_CODE_ROOTS or ()) + [pkg])


def _write_copy(src, dst):
    """``dst`` written with the bytes of ``src`` (read and write: no sendfile; the sha1 check follows)."""
    with open(src, 'rb') as f:
        data = f.read()
    with open(dst, 'wb') as f:
        f.write(data)


PREP_WRAPPER_PREFIX = 'exopipe3_pages_prep_wrapper_'   # prep_wrapper_copy's temporary directories
PREP_WRAPPER_OWNER = 'owner.json'                     # in each: the pid, start time and host of the process that
                                                      # made it


def _proc_start(pid):
    """The start time of process ``pid`` (/proc/<pid>/stat field 22, clock ticks after boot), or None without one."""
    try:
        with open(f'/proc/{int(pid)}/stat') as f:
            return int(f.read().rsplit(')', 1)[1].split()[19])
    except (OSError, ValueError, IndexError, TypeError):
        return None


def _cmdlines_naming(d):
    """The pids of the processes whose command line names a path under ``d``."""
    out, key = [], (d.rstrip('/') + '/').encode()
    for n in os.listdir('/proc'):
        if n.isdigit():
            try:
                with open(f'/proc/{n}/cmdline', 'rb') as f:
                    if key in f.read():
                        out.append(int(n))
            except OSError:
                pass
    return out


def sweep_prep_wrapper_copies(u):
    """Remove the prep wrapper's temporary directories (prep_wrapper_copy) that a holder killed before its removal left
    on this node (the review of the follow-up of #284): only one whose owner record names this host and a process that
    no longer runs on it (its pid gone, or taken by a process started at another time) and that no running process
    names on its command line (the wrapper launched from it); a directory without a readable record (an older code's,
    or another user's) or whose record names no host or another host (a temporary directory another node shares) is
    left. The ones removed go into meta.prep_wrapper_swept."""
    host = socket.gethostname()
    root, swept = tempfile.gettempdir(), []
    try:
        names = sorted(n for n in os.listdir(root) if n.startswith(PREP_WRAPPER_PREFIX))
    except OSError:
        return
    for n in names:
        d = os.path.join(root, n)
        try:
            with open(os.path.join(d, PREP_WRAPPER_OWNER)) as f:
                own = json.load(f)
            pid, start, at = int(own['pid']), int(own['start']), own['host']
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if at != host:
            continue
        if _proc_start(pid) == start or _cmdlines_naming(d):
            continue
        shutil.rmtree(d, ignore_errors=True)
        if not os.path.lexists(d):
            swept.append(dict(path=d, pid=pid))
    if swept:
        u.meta['prep_wrapper_swept'] = swept
        u.note(f'{len(swept)} prep wrapper cop(ies) left by a process that no longer runs removed: '
               f'{[x["path"] for x in swept]}')


@contextlib.contextmanager
def prep_wrapper_copy(u):
    """Yields the path of a byte-identical copy of PREP_WRAPPER in a private temporary directory (tempfile.mkdtemp:
    mode 0700) on node-local disk, removed on exit whatever the launch did. First sweeps the copies a killed holder
    left (sweep_prep_wrapper_copies), then records this process as the directory's owner (PREP_WRAPPER_OWNER: pid,
    start time and host) before the copy is written. REFUSES before any launch when the copy's
    real path lies under a live code root (live_code_roots), its filesystem is not one of LOCAL_FS (Lustre is not
    node-local; an unknown type refuses too), or its sha1 differs from the pinned file's. Records meta.prep_wrapper:
    the pinned path, its sha1, the copy's path and filesystem. The copy's path names where the launch ran from: it is
    deleted on exit, never a file to read again (so are the argv core.legacy.run records and the ===== header of the
    log, which name the pinned path beside it); the pinned path is the code."""
    sweep_prep_wrapper_copies(u)
    d = tempfile.mkdtemp(prefix=PREP_WRAPPER_PREFIX)
    try:
        with open(os.path.join(d, PREP_WRAPPER_OWNER), 'w') as f:
            json.dump(dict(pid=os.getpid(), start=_proc_start(os.getpid()), host=socket.gethostname()), f)
        copy = os.path.join(d, os.path.basename(PREP_WRAPPER))
        _write_copy(PREP_WRAPPER, copy)
        real, fs = os.path.realpath(copy), fs_type(d)
        live = [r for r in live_code_roots() if real.startswith(r)]
        if live:
            raise common.Refusal(f'the prep wrapper\'s copy {real} lies under the live code root {live[0]}: the '
                                 f'frozen-code guard would refuse it - set TMPDIR to node-local disk - REFUSED')
        if fs not in LOCAL_FS:
            raise common.Refusal(f'the prep wrapper\'s copy {real} is on a {fs or "unknown"} filesystem, not '
                                 f'node-local disk ({", ".join(LOCAL_FS)}) - set TMPDIR to node-local disk - REFUSED')
        pin, got = (common.sha1_file(p, 40) for p in (PREP_WRAPPER, copy))
        if got != pin:
            raise common.Refusal(f'the prep wrapper\'s copy {copy} (sha1 {got}) is not byte-identical to the pinned '
                                 f'{PREP_WRAPPER} (sha1 {pin}) - REFUSED, nothing launched')
        u.meta['prep_wrapper'] = dict(pinned=PREP_WRAPPER, sha1=pin, copy=copy, filesystem=fs)
        u.note(f'prep wrapper {PREP_WRAPPER} (sha1 {pin}) run from its byte-identical copy {copy} ({fs or "unknown"} '
               f'filesystem): outside the frozen-code guard\'s live code roots (FIX-20261218-V2-PAGES-SUBLST-PREP-'
               f'WRAPPER-UNDER-FROZEN-GUARD)')
        yield copy
    finally:
        shutil.rmtree(d, ignore_errors=True)


def launch_prep_wrapper(u, script, args, env, cwd, log):
    """stage_prep's launch of the prep wrapper (production's sublst_pages_prep.py ``script`` with ``args``): from its
    copy (prep_wrapper_copy), the records naming PREP_WRAPPER (common.lrun's record_as). Returns the LegacyResult."""
    with prep_wrapper_copy(u) as wrap:
        return common.lrun(u, wrap, [script] + list(args), env=env, cwd=cwd, log=log, record_as=PREP_WRAPPER)


def gate_code(c, u):
    S = common.CFG().pages_sublst
    if S.CODE_PINNED and not c.tree:
        raise common.Refusal(f'P16 sub-LST code not pinned: {c.tree_err} - set pages_sublst.CODE_TREE or pass '
                             f'--legacy-root ops=<frozen tree>/exopipe_ops --legacy-root clv15=<frozen tree>/clv15 (a '
                             f'tree written by sublst_freeze_code.sh)')
    u.meta['code_tree'] = c.tree


def settle(done, name, u):
    """Record unit ``name`` in ``done`` - this invocation's completed units, read by the later stages' prerequisites
    (common.prerequisite) and the place rule (unmade) - with the status core.record gave it when its block closed,
    content tests included: 'done' or 'no-input'. A unit that ended refused or error is not recorded (PR #264 review
    round 2: set inside the block, a unit whose content test failed at its close would count as done)."""
    if getattr(u, 'status', None) in ('done', 'no-input'):
        done[name] = u.status


def has_sel(P, K):
    return common.n_rows(os.path.join(P, 'source_catalogs', f'tenmin_selection_{K}.csv')) > 0


def stage_prep(c, run, done, lst):
    S = common.CFG().pages_sublst
    name = f'{lst}:prep'
    P = P_of(c, lst)
    cat = S.CATALOG_DIR.format(root=c.root, lst=lst, arm=S.ARM)
    with run.unit(name, tier=TIER, stage='prep', lst=lst) as u:
        gate_code(c, u)
        loc = S.LOC_REQUIRED.format(root=c.root, lst=lst, arm=S.ARM)
        view, base = night_view(c, lst), base_run(c, lst)
        fz = frozen_of_hour(c, lst)
        if fz and fz['problems']:                              # run() refuses first; a second look before rm -rf P
            raise common.Refusal(f'P18 frozen catalog of {lst}: {"; ".join(fz["problems"])[:600]}')
        if c.catalog_dir or fz:
            d = c.catalog_dir or fz['catalog']
            loc, cat = os.path.join(d, os.path.relpath(loc, cat)), d
            u.note(f'catalog directory {cat} in place of the production hour\'s ' + (
                '(--sublst-catalog-dir)' if c.catalog_dir else
                f'(pages of a night: the index {c.index["path"]} views the hour as its all-nights catalog directory)'
                if c.night_dir else
                '(--sublst-catalog-frozen: catalog_sublst\'s frozen all-nights catalog of the hour)'))
        if c.night_dir:
            u.meta['catalog_view'] = catalog_view_record(c, lst)
            if c.deferred.get(lst):
                u.meta['supersession_deferred'] = c.deferred[lst]
                u.note(c.deferred[lst])
        if view:
            # THE PAGES OF A NIGHT: the hour's catalog view of the night pass, staged as the directory the script reads
            staging = staged_view(c, lst)
            try:
                st = night.stage_catalog(staging, view['root'], S.NIGHT_ALL_NIGHTS_FILES, S.NIGHT_CONFORM_FILES)
            except night.NightRefusal as e:
                raise common.Refusal(f'P18 pages of a night, {lst}: {e}')
            loc, cat = os.path.join(staging, os.path.relpath(loc, cat)), staging
            u.meta['night'] = dict(night_dir=c.night_dir, view_root=view['root'], staging=staging, **st)
            u.note(f'pages of a night: catalog view {view["root"]} staged in {staging} ({len(st["view"])} entries of the view, '
                   f'{len(st["carried"])} carried from the all-nights catalog directory {st["all_nights"]}'
                   + (f'; not in the all-nights directory: {st["absent"]}' if st['absent'] else '') + ')')
        if not (os.path.isfile(loc) and os.path.getsize(loc) > 0):
            raise common.Refusal(f'P11: no localizations for {lst} ({loc}; sublst_publish_lst.sh:26)')
        miss = [f for f in S.REQUIRED_FILES if not os.path.exists(os.path.join(cat, f))]
        if miss:
            raise common.Refusal(f'P12/P13: {cat} lacks {miss} (window-tie table / rejected-source record; sublst_pages_prep.py:39-48)')
        # THE TIE TABLES THE CONFORMANCE READ (refactor-chat ruling 2026-10-18, option (a) "record and check"): the recorded
        # copy pertie/conform_inputs verifies and every current read line of catalogs.log names it with its sha256
        # (sublst_catalog_publish.sh:94-110 ci_check, before the publish; lib/catalog/conform_inputs.py)
        from exopipe.phase3.lib.catalog import conform_inputs as CI
        ok, why = CI.check(os.path.join(cat, 'pertie'), os.path.join(cat, 'catalogs.log'))
        u.check('P14.conform-inputs', ok, detail=why, path=os.path.join(cat, 'pertie', CI.DIR))
        if not ok:
            raise common.Refusal(f'P14: {why} - NOT published (sublst_catalog_publish.sh:107-109)')
        # the tie table of the catalog read: the view's own (staged with it), the frozen build's
        # (frozen_entry: --sublst-catalog-frozen, or an hour a night's index views as its all-nights directory), or
        # beside a catalog directory as production lays it out (<...>/new_<arm>/catalog and
        # <...>/new_<arm>/tie/tie_members.csv, the path sublst_pages_prep.py:46 copies)
        tie = (os.path.join(cat, S.NIGHT_TIE) if view else fz['tie'] if fz else
               os.path.join(os.path.dirname(os.path.abspath(cat)), 'tie', S.NIGHT_TIE))
        if not view and tie and os.path.isfile(tie):           # a view's own was tested when it was copied (delta_build.view_tie)
            from exopipe.phase3.lib.catalog import delta_build as DB
            from exopipe.phase3.lib.catalog.tier_sublst import SPLIT_KEYS
            try:
                n_tie = DB.tie_test(tie, cat, SPLIT_KEYS)[1]
            except DB.DeltaRefusal as e:
                u.check('tie-table.same-build', False, detail=str(e), path=tie)
                raise common.Refusal(f'pages of {lst}: {e}; measure the tie again on this catalog (`catalog --tier sublst --stages '
                                     f'reftie`)')
            u.check('tie-table.same-build', True, value=n_tie, detail='every row is a selected detection of this build', path=tie)
        mirror.gate(u, c.roots, TIER, 'prep')
        for f in ('master_catalog.csv', 'v_deep_images.csv') + tuple(S.REQUIRED_FILES):
            p = os.path.join(cat, f)
            if os.path.exists(p):
                u.add_input(p)
        u.add_input(loc)
        if S.FRESH_RUN_DIR and os.path.lexists(P):
            shutil.rmtree(P)                                   # sublst_publish_lst.sh:27
        c.carried[lst] = []                                    # S3: what this hour carries, and from which version
        c.carry_src.pop(lst, None)
        gate_staging_space(c, u, lst, P, cat)                  # before P is written (its earlier run gone: not counted)
        if c.night_dir:
            placement.make_dirs(P)                             # the directory rule of NIGHT_OUT (the placed runs')
        os.makedirs(os.path.join(P, 'logs'), exist_ok=True)
        if base:
            carry = carry_of(c)
            if carry == 'link':                                # Fix A: refused here, before anything is rendered
                why = night.link_probe(base, P)
                if why:
                    raise common.Refusal(f'P18 pages of a night, {lst}: {why} - the pages of a night carry by hard '
                                         f'link only (pages_sublst.NIGHT_OUT {night_root(c)} on the file system of the '
                                         f'earlier page runs {c.base_runs})')
            # the earlier run's leave-one-out window Masters (the script writes only those the run does not hold); NIT 5
            # of the review of the follow-up of #284: the version is resolved once per hour, here, and the build carries
            # its blocks from the same one (carry_source_of)
            bv, brun = carry_source(base)
            c.carry_src[lst] = (base, bv, brun)
            try:
                lm = night.link_masters(brun, P, ident(c), c.root, carry, frame_stat_gate(c))
            except night.NightRefusal as e:
                raise common.Refusal(f'P18 leave-one-out window Masters of {lst}: {e}')
            pairs = lm.pop('pairs')
            record_carried(c, lst, bv, brun, pairs)
            u.meta['loo_masters_carried'] = dict(base=base, carry=carry, **lm)
            ok, detail, n = night.carried_test(pairs, carry)
            u.check('carried.links', ok, value=n, detail=f'leave-one-out window Masters: {detail}', path=P)
            u.note(f'leave-one-out window Masters of the earlier page run {base}: '
                   + (f'none carried ({lm["why"]})' if lm['why'] else
                      f'{lm["carried"]} carried ({lm["linked"]} hard-linked, {lm["copied"]} copied), '
                      f'{lm["not_carried"]} not (their window stack or residual changed)'))
            if not ok:
                raise common.Refusal(f'P18 leave-one-out window Masters of {lst}: {detail}')
        script = common.legacy_script(c.roots, 'ops', 'sublst_pages_prep.py')
        env = dict(code_env(c), SUBLST_LST=lst)
        if view or c.catalog_dir or fz:
            env.update(EXOPIPE3_PAGES_CATALOG=cat, EXOPIPE3_PAGES_TIE=tie, EXOPIPE3_PAGES_PREP_SHA1=','.join(S.PREP_SHA1))
            u.meta['tie_table'] = dict(path=tie, present=os.path.isfile(tie))
            # from a copy: the frozen-code guard refuses the package path (PREP_WRAPPER's comment)
            res = launch_prep_wrapper(u, script, [S.ARM, P], env, P, os.path.join(P, 'logs', 'prep.log'))
            u.meta.setdefault('legacy_code', {})[os.path.abspath(script)] = common.sha1_file(script)
        else:
            res = common.lrun(u, script, [S.ARM, P], env=env, cwd=P, log=os.path.join(P, 'logs', 'prep.log'))
        if not res.ok:
            raise common.Refusal(f'pages prep failed: {res.reason}')
        link = os.path.join(P, 'parent_catalogs')
        if not os.path.lexists(link):
            os.symlink(S.PARENT_LINK.format(root=c.root, lst=lst), link)      # sublst_publish_lst.sh:29
        u.meta['parent_catalogs'] = os.readlink(link)
        u.add_output(P, 'sublst_page_run', cat_dir=cat)
    settle(done, name, u)                                  # its final status, once the unit is closed


def stage_input(c, run, done, lst):
    name = f'{lst}:input'
    P = P_of(c, lst)
    with run.unit(name, tier=TIER, stage='input', lst=lst) as u:
        gate_code(c, u)
        common.prerequisite(run, done, f'{lst}:prep')
        mirror.gate(u, c.roots, TIER, 'input')
        u.add_input(os.path.join(P, 'master_catalog.csv'))
        script = common.legacy_script(c.roots, 'ops', 'p3t_pages_input.py')
        res = common.lrun(u, script, [P], env=code_env(c), cwd=P, log=os.path.join(P, 'logs', 'input.log'))
        if not res.ok:
            raise common.Refusal(f'pages input failed: {res.reason}')
        outs = []
        for K in common.CFG().pages.PAGE_SETS['sublst']:
            for pat in (f'pages_input_{K}.csv', f'tenmin_selection_{K}.csv'):
                p = os.path.join(P, 'source_catalogs', pat)
                if os.path.exists(p) and common.n_rows(p) > 0:
                    u.add_output(p, 'pages_input', tier=TIER)
                    outs.append(p)
        u.meta['output_fp'] = common.output_fps(outs)
    settle(done, name, u)                                  # its final status, once the unit is closed


def stage_build(c, run, done, lst):
    C, S = common.CFG().pages, common.CFG().pages_sublst
    name = f'{lst}:build'
    P = P_of(c, lst)
    with run.unit(name, tier=TIER, stage='build', lst=lst) as u:
        gate_code(c, u)
        u.meta['test_ctx'] = {'roots': c.roots, 'tier': TIER}
        common.prerequisite(run, done, f'{lst}:input')
        mirror.gate(u, c.roots, TIER, 'build')
        sets = [K for K in c.sets if has_sel(P, K)]
        if not sets:
            raise common.NoInput(f'{lst}: no set with a selected source (sublst_pages_build.sh:13)')
        for K in sets:
            u.add_input(os.path.join(P, 'source_catalogs', f'tenmin_selection_{K}.csv'))
        if S.WIPE_CANDIDATES and os.path.isdir(os.path.join(P, 'candidates')):
            shutil.rmtree(os.path.join(P, 'candidates'))       # sublst_pages_build.sh:9
        script = common.legacy_script(c.roots, 'ops', 'build_tenmin_pages.py')
        env = dict(code_env(c), SUBLST_SEARCH_ROOT=S.SEARCH_ROOT.format(root=c.root, arm=S.ARM),
                   SUBLST_LOO_MASTER_DIR=os.path.join(P, 'loo_masters'))
        # THE BLOCKS AN EARLIER PAGE RUN HOLDS (lib/pages/night.py): per set, the rows to render and the images to carry.
        # Without an earlier run, or where it cannot vouch, the set is rendered whole from its selection, as before.
        base = base_run(c, lst) if S.WIPE_CANDIDATES else None
        if c.base_runs and not S.WIPE_CANDIDATES:
            u.note('pages_sublst.WIPE_CANDIDATES is False: no block is carried from the earlier page run (every block is rendered '
                   'over what the run directory holds)')
        idn = ident(c)
        # N4 of the #284 delta review: the version the earlier run names, resolved ONCE - the plan reads its record and
        # the unchanged blocks are linked from its directory, so a switch of the pointer in between cannot mix two;
        # NIT 5: the one prep resolved for this hour's Masters (carry_source_of)
        bv, brun, src = carry_source_of(c, lst, base)
        if base:
            u.meta['carry_source'] = dict(base=base, version=bv.vid if bv else None, run=brun, resolved_by=src)
        if brun and os.path.isfile(os.path.join(brun, night.RECORD)):
            u.add_input(os.path.join(brun, night.RECORD))
        # the files of every frame, read BEFORE the shards (a file that changes while they run is seen by the next run)
        frames = night.run_frames(P, sets, idn['search_root'], c.root, frame_stat_gate(c))
        plans, moves, jobs = {}, {}, []
        for K in sets:
            try:
                pl = plans[K] = night.plan(K, P, brun, idn, frames)
                sel, moves[K] = night.reduced(pl, P)
            except night.NightRefusal as e:
                raise common.Refusal(f'P18 blocks of {lst} {K}: {e}')
            if sel is None:
                continue                                       # every block of the set is carried
            n = c.shards or C.SUBLST_PAGE_SHARDS[K]
            if sel != pl['selection']:                         # a reduced selection: no more processes than it has frames
                n = max(1, min(n, len({(pl['rows'][i]['lst'], pl['rows'][i]['date'], pl['rows'][i]['band'])
                                       for _rank, i, _rel in (pl['blocks'][pos] for pos in pl['render'])})))
            for s in range(n):
                jobs.append((K, s, n, sel))
        gate_render_space(c, u, lst, P, sum(len(pl['render']) for pl in plans.values()), bv)    # before the shards
        res = []
        t0 = pass_start(P)                                     # a panel this pass renders is no older than its marker
        if jobs:
            with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
                futs = [(K, s, ex.submit(common.lrun, u, script, [sel, P, s, n], 'default',
                                         env, P, os.path.join(P, 'logs', f'pages_{K}_{s}.log'))) for K, s, n, sel in jobs]
                res = [(K, s, f.result()) for K, s, f in futs]
        bad = [(K, s, r.reason) for K, s, r in res if not r.ok]
        u.meta.update(sets=sets, shards=len(jobs), failed_shards=bad)
        shard_failures(u, bad)
        blocks, carried_any, carried, pairs = {}, False, [], []
        try:
            for K in sets:
                pl = plans[K]
                moved, none = night.rename(P, moves[K])
                got = night.link_blocks(brun, P, pl, carry_of(c)) if pl['link'] else dict(linked=0, copied=0, pairs=[])
                carried_any = carried_any or bool(pl['link'])
                carried += [os.path.join(P, pl['blocks'][pos][2]) for pos, _brel in pl['link']]
                pairs += got['pairs']
                blocks[K] = dict(rows=len(pl['blocks']), rendered=len(pl['render']), carried=got['linked'] + got['copied'],
                                 carried_linked=got['linked'], carried_as_copies=got['copied'],
                                 rendered_whole=pl['whole'], rendered_why=pl['why'], renamed=moved,
                                 frozen=frozen_of(c, lst, P, K))
        except night.NightRefusal as e:
            raise common.Refusal(f'P18 blocks of {lst}: {e}')
        ok, detail, n = night.carried_test(pairs, carry_of(c))      # before same_frame_duplicates drops any name
        u.check('carried.links', ok, value=n, detail=f'blocks: {detail}', path=P)
        if not ok:
            raise common.Refusal(f'P18 blocks of {lst}: {detail}')
        record_carried(c, lst, bv, brun, pairs)
        png_re = common.server_png_re(c.roots)
        dups = same_frame_duplicates(P, png_re, t0, carried)
        u.meta['same_frame_duplicates'] = dups
        if dups:
            u.note(f'{len(dups)} panel(s) dropped where two or more members of a page were detected in the same '
                   f'10-minute frame: the server shows one panel per (LST, night and bin, band) of a page directory, '
                   f'and the one kept is the lowest rank (highest |S/N|), where the server showed the highest rank '
                   f'(the panel drawn last) before; no catalog row or table changes (same_frame_duplicates)')
        ok, detail, counts = night.test(P, sets, frames, dropped=[os.path.join(d['dir'], d['dropped']) for d in dups])
        for K in sets:
            blocks[K].update(images=counts[K]['images'], without_image=counts[K]['without_image'],
                             same_frame_duplicates_dropped=counts[K]['same_frame_duplicates_dropped'])
        u.check('blocks.content', ok, value=sum(b['images'] for b in blocks.values()), detail=detail)
        u.meta['page_blocks'] = dict(base=base, base_version=bv.vid if bv else None, sets=blocks, test=detail)
        u.note(f'blocks of {lst}: ' + '; '.join(
            f'{K} {b["rendered"]} rendered + {b["carried"]} carried of {b["rows"]}'
            + (f' (whole set: {b["rendered_whole"]})' if b['rendered_whole'] and base else '') for K, b in blocks.items()))
        if not ok and carried_any:
            raise common.Refusal(f'P18 blocks of {lst}: the page run carries blocks of {base} and fails its content test: {detail}')
        if not ok:
            u.note(f'the blocks do not pass the content test of lib/pages/night.py ({detail}): the record says not complete, and '
                   f'no later page run carries blocks of this one')
        rec = dict(version=night.VERSION, complete=bool(ok), lst=lst, base=base, sets=blocks, test=detail,
                   frames=frames, **idn)
        if c.night_dir:                                    # F1: the catalog view the run was made from, placed with it
            rec['catalog_view'] = catalog_view_record(c, lst)
        night.write_record(P, rec)
        pngs = sorted(p for p in glob.glob(os.path.join(P, 'candidates', '*', '*', '*.png')) if png_re.match(os.path.basename(p)))
        for p in pngs:
            u.add_output(p, 'review_page', tier=TIER, roots=c.roots)
        u.meta['blocks'] = {S_: sum(1 for p in pngs if f'/candidates/{S_}/' in p) for S_ in ('I', 'V')}
        gate_carried_manifest(c, u, lst, 'build')              # S3: at the end of the build
    settle(done, name, u)                                  # its final status, once the unit is closed


_RANK = re.compile(r'^rank(\d+)_')
PASS_START = os.path.join('logs', 'build_pass_start')


def pass_start(P):
    """Write the build's pass-start marker <P>/logs/build_pass_start (its text the UTC time) just before the shards
    and return its modification time: the file system's clock, the one that stamps the panels the shards write
    (not the host clock; PR-3 re-review)."""
    mark = os.path.join(P, PASS_START)
    os.makedirs(os.path.dirname(mark), exist_ok=True)
    if os.path.lexists(mark):
        os.unlink(mark)
    with open(mark, 'w') as f:
        f.write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')
    return os.stat(mark).st_mtime


def same_frame_duplicates(P, png_re, t0, carried=()):
    """ONE PANEL PER SERVER KEY (coordinator ruling 2026-12-17, from the 10h sandbox re-place; wording per the PR-3
    re-review). Two or more members of one page's source can be detected in the same 10-minute frame. Each gets a
    panel from build_tenmin_pages.py, in the same page directory candidates/<S>/<page id>/ and under the same server
    key (PNG_RE groups 1-3: LST, night and bin, band). The review server shows only the newest file of a key
    (classify_transients.py:2397-2410 of the frozen tree). Production was not nondeterministic: the builder assigns
    whole frames to shards (ki % NSHARDS, build_tenmin_pages.py:348-349) and draws a frame's rows in rank order, so the
    newest panel, the one shown, was always the highest rank (the lowest |S/N|); the served 10h run has 12 such keys,
    all showing the lower-|S/N| member. The content test review_page.newest_is_served (M14) refuses every panel that is
    not the one served, so it would refuse every hour with such a key. This is a deliberate change of the member shown:
    among the panels of THIS pass sharing a key in a directory, the lowest rank (the builder's page order: the highest
    |S/N|) is kept and the others are deleted, each recorded (dir, dropped, kept).
    The panels of this pass are those rendered by it (modification time at or after ``t0``, the pass-start marker's:
    pass_start) and those carried by it from the earlier page run (``carried``: their names in P; a carried panel
    keeps its earlier time, and deleting its name in P never touches the earlier run's file). A later night pass
    renders the dropped member's block again (its earlier run holds no image of it) while carrying the kept one, so a
    rule on modification time alone would serve the re-rendered member there. Any other panel (older than the pass and
    not carried) is never touched. On this tier M14 runs without a pass start, so such a panel alone for its key
    passes, and one with a newer panel of its key is refused; under the keyed form (pages_sublst.FRESH_RUN_DIR,
    WIPE_CANDIDATES) P holds none. The kept panel is the newest of the pass for its key: the others of the pass are
    gone. A kept panel rendered by this pass is given a later time should another panel of its key still be newer
    (never a carried one: its inode may be the earlier run's). Blind panels (PNG_RE group 4) are not rivals in M14 and
    are left alone. No catalog row, selection or table changes: the other member stays in the catalog and the tables,
    and night.test counts its row as same_frame_duplicates_dropped (``dropped``), not as a row without an image.
    Returns [dict(dir, dropped, kept)]."""
    carried = {os.path.abspath(p) for p in carried}
    groups = {}
    for p in glob.glob(os.path.join(P, 'candidates', '*', '*', '*.png')):
        name = os.path.basename(p)
        m, r = png_re.match(name), _RANK.match(name)
        if not m or not r or m.group(4):
            continue
        if os.path.abspath(p) not in carried and os.path.getmtime(p) < t0:
            continue                                           # a stale panel of an earlier pass: M14's business
        groups.setdefault((os.path.dirname(p), m.groups()[:3]), []).append((int(r.group(1)), name))
    out = []
    for (d, key), panels in sorted(groups.items()):
        if len(panels) < 2:
            continue
        panels.sort()
        keep = panels[0][1]
        for _rank, name in panels[1:]:
            os.unlink(os.path.join(d, name))
            out.append(dict(dir=os.path.relpath(d, P), dropped=name, kept=keep))
        kp = os.path.join(d, keep)
        newest = max([os.path.getmtime(os.path.join(d, fn)) for fn in os.listdir(d) if fn != keep
                      and png_re.match(fn) and png_re.match(fn).groups()[:3] == key and not png_re.match(fn).group(4)]
                     or [0.0])
        if newest >= os.path.getmtime(kp) and os.path.abspath(kp) not in carried:
            os.utime(kp, (os.path.getatime(kp), newest + 1.0))
    return out


def shard_failures(u, bad):
    """B-30 (a): failed page shards [(set, shard, reason)] refuse the build (pages_sublst.SHARD_FAILURE 'refuse', ruled) or
    are recorded on the unit ('record', production: sublst_pages_build.sh:16-19 waits without checking)."""
    if not bad:
        return
    if common.CFG().pages_sublst.SHARD_FAILURE == 'refuse':
        raise common.Refusal(f'{len(bad)} page shard(s) failed, e.g. {bad[0]}')
    u.note(f'{len(bad)} page shard(s) failed (pages_sublst.SHARD_FAILURE record = production, as sublst_pages_build.sh:16-19): '
           f'{bad[:3]}')


def stage_index(c, run, done, lst, K):
    name = f'{lst}:index:{K}'
    P = P_of(c, lst)
    with run.unit(name, tier=TIER, stage='index', lst=lst, set=K) as u:
        gate_code(c, u)
        u.meta['test_ctx'] = {'roots': c.roots, 'tier': TIER}
        if not has_sel(P, K):
            raise common.NoInput(f'{lst} {K}: no selected source')
        common.prerequisite(run, done, f'{lst}:build')
        pin = os.path.join(P, 'source_catalogs', f'pages_input_{K}.csv')
        u.add_input(pin)
        bands = sorted({r['band'] for r in common.read_csv(pin)[1]})
        script = common.legacy_script(c.roots, 'ops', 'p3t_pages_index.py')
        res = common.lrun(u, script, [P, K], env=code_env(c), cwd=P, log=os.path.join(P, 'logs', f'index_{K}.log'))
        if not res.ok:
            raise common.Refusal(f'P15 INDEX REFUSED {K}: {res.reason}')
        for b in bands:
            p = os.path.join(P, 'source_catalogs', f'{b}_pages_index_{K[0]}.csv')
            if os.path.exists(p):
                u.add_output(p, 'page_index', roots=c.roots)
        u.add_output(os.path.join(P, 'judgements', f'queue_p3s3_{K}.txt'), 'review_queue')
        u.add_output(pin, 'pages_input', tier=TIER)
    settle(done, name, u)                                  # its final status, once the unit is closed


def place_target(c, P):
    """(target, None) or (None, reason): --sublst-place-target, else pages_sublst.PLACE_TARGET on the site file's REVIEW_HOST
    (sublst_publish_lst.sh:38; host names live only in the site file - README rule 2). On the review host itself
    (its short name this host's: core/env.host) the target is the local directory, with no 'host:' prefix; it then
    goes through the allowance check of the place stage like any local target. Elsewhere it stays host:path, which
    the place stage refuses."""
    if c.place_target:
        return c.place_target, None
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import env
    host = getattr(CFG.site, 'REVIEW_HOST', None)
    if not host:
        return None, 'the site file names no REVIEW_HOST (the host the sub-LST pages are placed on); pass --sublst-place-target'
    tgt = common.CFG().pages_sublst.PLACE_TARGET.format(review_host=host, run=os.path.basename(P))
    pre, sep, local = tgt.partition(':')
    if sep and pre == host and host.split('.')[0] == env.host():
        return local, None
    return tgt, None


_PAGE_RUN = {}            # realpath of a version's run -> the results of its seal's sublst_page_run tests (page_run_check)


def page_run_check(run, cat_dir):
    """(ok, detail): every content test of class sublst_page_run passes on ``run`` (the placed version before its switch: a
    page run that fails them is never served), its copies compared with ``cat_dir``, the catalog its prep read
    (catalog_read). Its results are kept for the placement's output (_page_run_output)."""
    from exopipe.phase3.core import validate
    res = validate.run('sublst_page_run', run, cat_dir=cat_dir)
    _PAGE_RUN[os.path.realpath(run)] = res
    bad = [r for r in res if not r['passed']]
    return not bad, ('; '.join(f'{r["name"]}: {r["detail"]}' for r in bad)[:600] if bad else
                     'every sublst_page_run content test passes')


def _page_run_output(u, U, sw, cat_dir):
    """The placed run U as the unit's output of class sublst_page_run, with ``cat_dir`` (catalog_read) as its recorded
    context, so a re-test of the recorded output (core.record.resume_check passes the context back) compares with the
    catalog prep read too; this tier calls no resume check - it runs every stage of an hour on every invocation,
    --resume skipping none - so nothing in it re-tests the record. Its content tests are the seal's (page_run_check,
    keyed by the version's manifest sha256 in place_version) when the version still holds that record and its run that
    manifest's files, sizes and modification times (versions.unchanged); else they run again (add_output)."""
    from exopipe.phase3.lib.serve import versions
    v, rec = sw['current'], sw['record']
    key, res = sw.get('page_run') or (None, None)
    if res is None or key != rec.get('manifest_sha256'):
        why = 'no result of the seal keyed by this version\'s manifest'
    else:
        same, why = versions.unchanged(v, rec)
        if same:
            u.add_output(U, 'sublst_page_run', test=False, cat_dir=cat_dir)
            for r in res:
                u.check(r['name'], r['passed'], r.get('value'), f'{r.get("detail", "")} [the seal\'s test of version {v.vid}, '
                        f'manifest sha256 {key[:16]}; unchanged since: {why}]', cls='sublst_page_run', path=U)
            return
    u.note(f'sublst_page_run run again on {U}: {why}')
    u.add_output(U, 'sublst_page_run', cat_dir=cat_dir)


def place_version(u, P, U, note, cat_dir, guard=None):
    """THE PLACEMENT AS A VERSION (lib/serve/versions.py; plan/CUTOVER_READINESS.md:333-344 (a); requirement 11 of
    plan/ORCHESTRATION_DESIGN_20261117.md): the page run P becomes a new version of the placed run U, and U - a pointer - is
    switched to it once it is sealed. Production rsyncs P over the served run in place (rsync -a --delete,
    sublst_publish_lst.sh:38), so a reader - the cumulative build, a page - could read half a placement.
      begin   a new, empty, unsealed version of U (versions.begin);
      copy    rsync -a P/ into it, without the reduced selections (night.REDUCED_DIR: the renderer's input, not a served
              selection), with --link-dest the version U names (held while it is read: retention never deletes it under the
              copy) - a file of the same size, modification time to the nanosecond (--modify-window=-1) and mode is
              hard-linked, not copied (as production's rsync skips it: the carried leave-one-out Masters keep their times,
              night._link); the rest is written new. Production's rsync compares whole seconds: a file rewritten with its
              size kept within the second of the copy it replaces is skipped (shown 2026-11-25 with rsync 3.1.3); a
              hard-linked file of the review state appended in place (serve.RUN_VERSIONS_MUTABLE) then gets its own inode
              (versions.unshare_mutable). No step writes a placed version's other files (versions.writable);
      seal    the content tests as the seal's checks: the version holds exactly P's files, with P's sizes and the same sha256
              for every file not a binary and the stable sample of the binaries (versions.same_content), and the page run's
              own content tests pass on it (page_run_check: production placed first and tested after, so a failing run was
              served; their copies compared with ``cat_dir``, the catalog prep read: catalog_read; their results,
              keyed by the manifest's sha256, are the unit's output tests while the version is unchanged:
              _page_run_output); then the manifest and the completion record (versions.seal);
      switch  U switched to it (versions.switch; the first placement adopts the legacy run as a version and gives it its
              manifest: versions.publish) - with ``guard`` (the pages of a night: switch_guard, F2) entered around the
              switch alone, so a superseded index switches nothing.
    A refusal before the switch discards the version (U unchanged; a discard that fails is added to the refusal). Returns
    versions.publish()'s dict, with 'page_run': (the manifest's sha256, the seal's sublst_page_run results)."""
    from exopipe.phase3.lib.serve import versions
    v = versions.begin(U, note=note)
    switched = False
    try:
        with versions.hold(U, note=note) as cur:
            link = os.path.realpath(cur) if os.path.isdir(cur) else None
            cmd = (['rsync', '-a', '--modify-window=-1', '--exclude', night.REDUCED_DIR + '/']
                   + (['--link-dest', link] if link else [])
                   + [P + '/', v.run + '/'])
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        u.meta['rsync'] = dict(cmd=cmd, rc=r.returncode, tail=r.stdout[-500:])
        if r.returncode != 0:
            raise common.Refusal(f'P17 rsync of {P} into version {v.vid} of {U} failed (rc {r.returncode}): {r.stdout[-200:]}')
        u.meta['unshared'] = versions.unshare_mutable(v.run)       # review state appended in place: never a shared inode
        stats = {}

        def equals_page_run(run):
            return versions.same_content(P, run, exclude=(night.REDUCED_DIR + '/*',), stats=stats)
        sw = versions.publish(U, v, checks=[('equals_page_run', equals_page_run),
                                            ('sublst_page_run', lambda run: page_run_check(run, cat_dir))], note=note,
                              switch_guard=guard)
        switched = True
    except BaseException as e:
        if not switched and os.path.isdir(v.dir):
            try:
                versions.discard(v, note=f'{note}: refused before the switch')
            except Exception as e2:                     # noqa: BLE001 - added to the refusal, which is the one raised
                versions.add_failure(e, f' - AND version {v.vid} could not be discarded ({e2}): retention retires it')
        if isinstance(e, versions.Refusal) and not str(e).startswith('P17'):
            raise common.Refusal(f'P17 place: {e}') from e
        raise
    rec = sw['record']
    sw['page_run'] = (rec.get('manifest_sha256'), _PAGE_RUN.pop(os.path.realpath(v.run), None))
    u.meta['version'] = dict(vid=v.vid, previous=sw['previous'].vid if sw['previous'] else None, linked_from=link,
                             content=stats, record={k: rec[k] for k in ('n_files', 'n_bytes', 'n_hashed', 'hashed_bytes')
                                                    if k in rec})
    u.note(f'placed as version {v.vid} of {U} (hard links from {link or "nothing (first placement)"}); content test: '
           f'{rec["checks"][0]["detail"][:300]}; switched from {sw["previous"].vid if sw["previous"] else "nothing"}'
           + (' (the legacy run adopted as that version)' if sw['adopted'] else ''))
    if sw.get('adopted_error'):                        # U is switched: a refusal of the adopted run's own seal is recorded
        u.note(f'ADOPTED WITHOUT A MANIFEST: {sw["adopted"].vid} ({sw["adopted_error"][:300]}) - kept by retention')
    u.add_output(v.path('VERSION.json'), 'run_version', pointer=U)
    retire_older(u, U, note)
    return sw


def retire_older(u, U, note):
    """Once U names its new version, the versions of U that retention no longer keeps are deleted (versions.retire as `serve
    --retire-apply` runs it: the dry run, then that plan; adopted legacy runs stay). The daily retire of the driver covers the
    cumulative and the deep run only, and each night's pages add a version to up to 24 LST runs. A failure here is a note: the
    placement stands, and the next one retires what is left."""
    from exopipe.phase3.lib.serve import versions
    try:
        if not any(act == 'retire' for _v, act, _why in versions.retention(U, keep_adopted=True)):
            return
        dry = versions.retire(U, note=f'{note}: older versions (dry run)', keep_adopted=True)
        out = versions.retire(U, plan=dry['plan'], note=f'{note}: older versions', keep_adopted=True)
    except Exception as e:                              # noqa: BLE001 - the new version is served
        u.meta['retired'] = dict(error=f'{type(e).__name__}: {e}'[:500])
        u.note(f'older versions of {U} NOT retired: {type(e).__name__}: {str(e)[:300]}')
        return
    u.meta['retired'] = dict(plan=dry['plan'], versions=out['retired'])
    u.note(f'{len(out["retired"])} older version(s) of {U} retired: {", ".join(out["retired"][:5])}')


def all_sets():
    """Every set of a sub-LST page run (pages.PAGE_SETS['sublst']; a keyed run never overrides it:
    cli.KEYED_GATE_KEYS)."""
    return list(common.CFG().pages.PAGE_SETS['sublst'])


def missing_sets(c):
    """The sets of a sub-LST page run this run does not build (--stokes / --sets narrowed c.sets): a placement under a
    production root refuses them (stage_place), since the placed version replaces the served run of every set whole."""
    return [K for K in all_sets() if K not in c.sets]


def unmade(done, lst):
    """The units of hour ``lst`` this invocation did not complete: prep, input and build ending done, and the index of
    every set (all_sets) ending done or no-input (a set with no selected source). ``done`` holds only units that ended
    done or no-input (settle, after the unit's block closed and its content tests ran); the run loop also stops the
    hour at its first refused or error unit (run). A placement under a production root refuses unless the list is
    empty (stage_place; PR #264 review: --stages or pages.STAGES without a stage, pages.SUBLST_INDEX_ORDER without a
    set, or an earlier invocation's done record would place a version with no pages or no index). The empty hour - a
    build that ended no-input with no selected source in any set - has its own refusal first (empty_hour)."""
    want = [(f'{lst}:{s}', ('done',)) for s in ('prep', 'input', 'build')]
    want += [(f'{lst}:index:{K}', ('done', 'no-input')) for K in all_sets()]
    return [n for n, ok in want if done.get(n) not in ok]


def empty_hour(c, lst, P):
    """The refusal text of THE EMPTY HOUR (PR #264 review round 2): no set has a selected source in the hour's catalog
    (the build ended no-input; every index no-input). Under a production root it is not placed and the served run
    stands; production (sublst_pages_build.sh:13-19, sublst_publish_lst.sh) would place an empty run - a departure,
    flagged."""
    from exopipe.phase3.lib.serve import versions
    n = {K: common.n_rows(os.path.join(P, 'source_catalogs', f'tenmin_selection_{K}.csv')) for K in all_sets()}
    U = target_run(c, P)
    v = versions.served(U) if U else None
    served = (f'the served version {v.vid} of {U} stands' if v else
              f'the served run {U} stands (a directory, no version)' if U and os.path.isdir(U) else
              f'nothing is served at {U}')
    return (f'P17 place, {lst}: no set has a selected source in the hour\'s '
            f'{"catalog view" if c.night_dir else "catalog"} {catalog_read(c, lst)} '
            f'({", ".join(f"{K} {k}" for K, k in n.items())} selected rows); {served}, nothing placed; production '
            f'(sublst_pages_build.sh:13-19, sublst_publish_lst.sh) would place an empty run - a departure, flagged')


def target_run(c, P):
    """The local run directory the place stage places P as (place_target, P's run name appended as stage_place appends
    it), or None: no target, or the review host's host:path."""
    target, _why = place_target(c, P)
    if not target or ':' in target.split('/')[0]:
        return None
    t = target.rstrip('/')
    return t if os.path.basename(t) == os.path.basename(P) else os.path.join(t, os.path.basename(P))


def free_bytes(path):
    """(bytes free to this user on the file system of ``path``, the directory asked: ``path`` or its nearest existing
    parent)."""
    d = os.path.abspath(path)
    while not os.path.isdir(d) and os.path.dirname(d) != d:
        d = os.path.dirname(d)
    st = os.statvfs(d)
    return st.f_bavail * st.f_frsize, d


def masters_prep_makes(cat, lst):
    """{(night, window, band)} whose leave-one-out window Masters (both Stokes) sublst_pages_prep.py makes from the
    hour's catalog directory ``cat`` (its lines 93-127, mirrored; tests/test_pages_night.py test_mirror): the members,
    in each set's source_catalogs_noveto_<S>_<T>/*_source_members.csv, of the sources its *_sources_survivors.csv
    lists, whose cand_id names the hour, by their detection's night and window. A set without its directory, and a row
    that names no window, add nothing. An upper bound of what it writes: a Master whose window stack or residual is
    missing is skipped by the script (its lines 150-156), and counted here."""
    need = set()
    for S, T in (('V', 'sb'), ('I', 'sb'), ('V', 'wb'), ('I', 'wb')):
        for mf in sorted(glob.glob(os.path.join(cat, f'source_catalogs_noveto_{S}_{T}', '*_source_members.csv'))):
            sf = mf.replace('_source_members', '_sources_survivors')
            surv = set()
            if os.path.exists(sf):
                with open(sf, newline='') as f:
                    surv = {r.get('source_id') for r in csv.DictReader(f)}
            with open(mf, newline='') as f:
                for r in csv.DictReader(f):
                    if r.get('source_id') in surv and f'_{lst}_' in (r.get('cand_id') or ''):
                        night, _t, k = (r.get('det_date') or '').partition('T')
                        if k.isdigit():
                            need.add((night, int(k), r.get('band')))
    return need


def version_files(v, rec):
    """{'blocks': (bytes under candidates/, the block images rank*.png there), 'masters': (bytes under loo_masters/,
    the files there), 'held': {the relative paths under loo_masters/}} of the served version ``v`` (record ``rec``) by
    its sealed manifest; None when it is no sealed version or its manifest cannot be read."""
    from exopipe.phase3.lib.serve import versions
    if v is None or rec.get('state') != 'sealed':
        return None
    out = dict(blocks=[0, 0], masters=[0, 0], held=set())
    try:
        for k, rel, size, _mt, _tgt, _sha in versions._read_manifest(v.path(rec.get('manifest') or 'MANIFEST.tsv')):
            if k != 'f':
                continue
            if rel.startswith('candidates/'):
                out['blocks'][0] += size
                b = os.path.basename(rel)
                out['blocks'][1] += b.startswith('rank') and b.endswith('.png')
            elif rel.startswith('loo_masters/'):
                out['masters'][0] += size
                out['masters'][1] += 1
                out['held'].add(rel)
    except (OSError, ValueError):
        return None
    return out


def mean_size(files, what, est, key):
    """(bytes each, how): the mean size of a block image (``what`` 'blocks': the bytes under candidates/ over the block
    images) or of a leave-one-out window Master ('masters') of the served version's files (version_files); else the
    configured estimate ``est`` (pages_sublst.<key>)."""
    n_bytes, n = (files or {}).get(what) or (0, 0)
    if n:
        return int(round(n_bytes / n)), f'the mean of the {n} in the served version'
    return est, f'pages_sublst.{key}'


def staging_space(c, P, cat=None, lst=None):
    """None when neither the stage root (stage_root: the out root, or NIGHT_OUT in the pages of a night) nor the place
    target (target_run) is under a production root; else dict(free, path, need, base, linked, how, margin, masters,
    master_bytes, masters_how): the bytes free on the stage root's file system, and those the hour needs - its base run
    (the size VERSION.json records of the version the target serves now: a placed run is P copied; else
    pages_sublst.STAGING_EST_BYTES) less, in the pages of a night, the bytes it carries as hard links (Fix A: only
    unlinked bytes are counted; linked_bytes), plus the leave-one-out window Masters prep writes that the served version
    does not hold (masters_prep_makes of the catalog directory ``cat``, both Stokes) times a Master's mean size
    (mean_size), plus pages_sublst.STAGING_MIN_FREE_BYTES. The blocks the build renders are counted at the build
    (gate_render_space)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.serve import versions
    S = common.CFG().pages_sublst
    U = target_run(c, P)
    if not (CFG.production_root_of(stage_root(c)) or (U and CFG.production_root_of(U))):
        return None
    v = versions.served(U) if U else None
    rec = (v.record() or {}) if v else {}
    n = rec.get('n_bytes')
    sealed = bool(v and rec.get('state') == 'sealed' and isinstance(n, int) and n >= 0)
    if sealed:
        base, how = n, f'the served version {v.vid} of {U} (VERSION.json n_bytes)'
    else:
        why = ('no local place target' if not U else f'{U} serves no version' if not v else
               f'the record of version {v.vid} of {U} is no sealed one with its size')
        base, how = S.STAGING_EST_BYTES, f'pages_sublst.STAGING_EST_BYTES ({why})'
    linked, lhow = linked_bytes(c, P, v, rec) if v else (0, 'nothing served')
    files = version_files(v, rec) if sealed else None
    each, ehow = mean_size(files, 'masters', S.STAGING_MASTER_EST_BYTES, 'STAGING_MASTER_EST_BYTES')
    if files is None:                     # STAGING_EST_BYTES, an hour's whole run, stands for its Masters too
        n_new, mhow = 0, 'none counted: the base run is no sealed served version with a readable manifest'
    elif cat is None:
        n_new, mhow = 0, 'none counted: no catalog directory'
    else:
        want = {night.master_rel(lst, nt, k, band, St) for nt, k, band in masters_prep_makes(cat, lst) for St in 'IV'}
        n_new = len(want - files['held'])
        mhow = (f'{len(want)} Masters of {cat} (sublst_pages_prep.py:93-127), {len(want) - n_new} held by the served '
                f'version; {ehow}')
    free, d = free_bytes(stage_root(c))
    return dict(free=free, path=d, need=max(0, base - linked) + n_new * each + S.STAGING_MIN_FREE_BYTES, base=base,
                linked=linked, how=how + (f', less {linked} bytes carried as hard links ({lhow})' if linked else ''),
                linked_how=lhow, margin=S.STAGING_MIN_FREE_BYTES, masters=n_new, master_bytes=each, masters_how=mhow)


CARRIED_DIRS = ('loo_masters/', 'candidates/')     # what a page run carries from the earlier one (night.link_*)


def carry_source(base):
    """(Version or None, the run directory carried from): the version the earlier page run ``base`` (a served run, a
    pointer) names at this moment - carried from its own directory, so every file of one carry comes from one version
    whose sealed manifest the S3 test reads - or (None, base) when ``base`` is no pointer."""
    from exopipe.phase3.lib.serve import versions
    v = versions.served(base)
    return (v, v.run) if v is not None else (None, base)


def carry_source_of(c, lst, base):
    """(Version or None, the run directory carried from, 'prep' or 'build'): the version prep resolved for hour
    ``lst``'s leave-one-out window Masters when it carried from the same earlier run ``base`` (NIT 5 of the review of
    the follow-up of #284: the Masters and the blocks of one hour come from one version, in the pages of a night and in
    a re-place alike); else resolved now (a build without this invocation's prep). (None, None, None) without
    ``base``."""
    if not base:
        return None, None, None
    src = c.carry_src.get(lst)
    if src and src[0] == base:
        return src[1], src[2], 'prep'
    bv, brun = carry_source(base)
    return bv, brun, 'build'


def record_carried(c, lst, v, brun, pairs):
    """S3: keep what the hour carried (c.carried[lst]): the version, the run carried from, each file's path in it and
    this run's file; in the pages of a night only (link mode: carried_manifest_test)."""
    if c.night_dir:
        c.carried.setdefault(lst, []).extend((v, brun, os.path.relpath(a, brun), b) for a, b in pairs)


def carried_manifest_test(c, lst):
    """S3 of the #284 review, THE CARRIED FILES AGAINST THE SEALED MANIFEST: (ok, detail, n). In the pages of a night a
    carried file is a hard link of the served version's file (one inode), so night.carried_test (inode, size and
    modification time against that file) cannot see a write in place: both names change alike. The version's sealed
    MANIFEST.tsv records each file's size and modification time (ns) at its seal: every file the hour carried
    (c.carried: prep's leave-one-out window Masters, the build's blocks) has those of its path in the manifest of the
    version it was carried from. Fails for a file another size or time, a path the manifest does not hold, a carry
    from a run that is not a sealed version, and an hour whose carried files this invocation does not know (its prep
    did not run here)."""
    from exopipe.phase3.lib.serve import versions
    rows = c.carried.get(lst)
    if rows is None:
        return False, (f'the files hour {lst} carried are not known to this invocation (its prep did not run here): '
                       f'they cannot be compared with the manifest they were carried from'), 0
    bad, man = [], {}
    for v, brun, rel, b in rows:
        key = v.dir if v is not None else brun
        if key not in man:
            rec = (v.record() or {}) if v is not None else {}
            if v is None or rec.get('state') != 'sealed' or rec.get('version') != v.vid:
                man[key] = (None, f'{brun} is not a sealed version (record {rec.get("state")!r}): no manifest to '
                                  f'compare its carried files with')
            else:
                try:
                    man[key] = ({r: (size, mt) for k, r, size, mt, _t, _s in
                                 versions._read_manifest(v.path(rec.get('manifest') or 'MANIFEST.tsv')) if k == 'f'},
                                v.vid)
                except (OSError, ValueError) as e:
                    man[key] = (None, f'the manifest of version {v.vid} cannot be read ({e})')
        m, what = man[key]
        if m is None:
            bad.append(f'{b}: {what}')
            continue
        st = os.stat(b)
        want = m.get(rel)
        if want is None:
            bad.append(f'{b}: {rel} is not in the manifest of version {what}')
        elif (st.st_size, st.st_mtime_ns) != want:
            bad.append(f'{b}: {st.st_size} bytes at {st.st_mtime_ns} ns; the manifest of version {what} records '
                       f'{want[0]} bytes at {want[1]} ns for {rel} (written in place since its seal)')
    n = len(rows)
    return (not bad, f'{n - len(bad)} of {n} carried file(s) have the size and modification time their version\'s '
                     f'sealed manifest records' + (f'; {len(bad)} do not, e.g. {bad[:2]}' if bad else ''), n)


def gate_carried_manifest(c, u, lst, when):
    """S3: the pages of a night run carried_manifest_test at the end of the build and again before the place
    (``when``); recorded as the unit's check carried.manifest; a failure REFUSES (nothing placed). Outside a night a
    carried file is a copy, and night.carried_test compares it with the earlier run's: nothing checked here."""
    if not c.night_dir:
        return
    ok, detail, n = carried_manifest_test(c, lst)
    u.check('carried.manifest', ok, value=n, detail=f'{when}: {detail}', path=P_of(c, lst))
    if not ok:
        raise common.Refusal(f'P18 carried files of {lst} ({when}): {detail} - nothing placed')


def linked_bytes(c, P, v, rec):
    """(bytes, how): in the pages of a night, the bytes of the served version ``v`` (record ``rec``) under CARRIED_DIRS
    by its manifest, when that version is the earlier page run the hour carries from (base_run) and that run vouches
    for this code (night.run_vouches): those are hard links into P (a copy REFUSES), so they take no new space. Else 0
    with the reason. An upper bound of what is linked: a block or window Master the hour renders again (its stack or
    residual changed) is written anew, which the margin STAGING_MIN_FREE_BYTES covers."""
    from exopipe.phase3.lib.serve import versions
    if not c.night_dir:
        return 0, 'not the pages of a night: what is carried may be copied'
    if not c.base_runs:
        return 0, 'no earlier page runs named'
    b = os.path.join(c.base_runs, os.path.basename(P))
    if os.path.realpath(b) != os.path.realpath(v.run):
        return 0, f'the earlier page run {b} is not the served version {v.vid}'
    why = night.run_vouches(b, ident(c))
    if why:
        return 0, why
    try:
        n = sum(size for k, rel, size, _mt, _tgt, _sha in versions._read_manifest(v.path(rec.get('manifest')
                                                                                         or 'MANIFEST.tsv'))
                if k == 'f' and rel.startswith(CARRIED_DIRS))
    except (OSError, ValueError) as e:
        return 0, f'the manifest of version {v.vid} cannot be read ({e})'
    return n, f'the files under {", ".join(CARRIED_DIRS)} of version {v.vid} by its manifest'


def gate_staging_space(c, u, lst, P, cat=None):
    """THE STAGING SPACE GATE (refactor chat 2026-12-17, PR #264 review): a pass that does not place an hour keeps the
    hour's staging run (the diagnosis; remove_staging), ~40 GB, so failing passes would fill the out root's file
    system hour by hour. Under a production root (staging_space) the hour REFUSES before its page run is written when
    that file system has less free than the hour's base run, plus the leave-one-out window Masters prep writes anew
    (from the catalog directory ``cat``), plus pages_sublst.STAGING_MIN_FREE_BYTES; the refusal names the bytes free,
    the bytes needed and the path. stage_prep calls it after removing the hour's own earlier page run (FRESH_RUN_DIR),
    so that run is not counted twice. The figures go into the unit's meta ('staging_space')."""
    sp = staging_space(c, P, cat, lst)
    if sp is None:
        u.meta['staging_space'] = dict(checked=False, why='neither the out root nor the place target is under a '
                                                          'production root')
        return
    u.meta['staging_space'] = dict(path=sp['path'], free_bytes=sp['free'], need_bytes=sp['need'],
                                   base_bytes=sp['base'], linked_bytes=sp['linked'], linked=sp['linked_how'],
                                   base=sp['how'], margin_bytes=sp['margin'], new_masters=sp['masters'],
                                   master_bytes=sp['master_bytes'], masters=sp['masters_how'])
    if sp['free'] < sp['need']:
        raise common.Refusal(f'P17 staging space, {lst}: {sp["free"]} bytes ({sp["free"] / 2 ** 30:.1f} GiB) free on '
                             f'the file system of {sp["path"]}; {sp["need"]} bytes ({sp["need"] / 2 ** 30:.1f} GiB) '
                             f'needed: the base run, {sp["base"]} bytes ({sp["how"]}), plus {sp["masters"]} window '
                             f'Masters written anew x {sp["master_bytes"]} bytes ({sp["masters_how"]}), plus '
                             f'pages_sublst.STAGING_MIN_FREE_BYTES {sp["margin"]} - nothing of the hour\'s page run '
                             f'written')


def gate_render_space(c, u, lst, P, n_render, v):
    """THE RENDER SPACE GATE (the follow-up of #284): the build writes every block it renders anew, so before the
    shards start, under a production root (as staging_space), the hour REFUSES when the stage root's file system has
    less free than the ``n_render`` blocks times a block's mean size (mean_size: the served version ``v`` the build
    carries from, else pages_sublst.STAGING_BLOCK_EST_BYTES) plus pages_sublst.STAGING_MIN_FREE_BYTES. With no
    block to render nothing is written, and nothing is checked. The figures go into the unit's meta ('render_space')."""
    from exopipe.phase3.config import CFG
    S = common.CFG().pages_sublst
    if n_render == 0:
        u.meta['render_space'] = dict(checked=False, why='no block to render: nothing is written')
        return
    U = target_run(c, P)
    if not (CFG.production_root_of(stage_root(c)) or (U and CFG.production_root_of(U))):
        u.meta['render_space'] = dict(checked=False, why='neither the out root nor the place target is under a '
                                                         'production root')
        return
    each, how = mean_size(version_files(v, (v.record() or {})) if v is not None else None, 'blocks',
                          S.STAGING_BLOCK_EST_BYTES, 'STAGING_BLOCK_EST_BYTES')
    free, d = free_bytes(stage_root(c))
    need = n_render * each + S.STAGING_MIN_FREE_BYTES
    u.meta['render_space'] = dict(path=d, free_bytes=free, need_bytes=need, blocks=n_render, block_bytes=each,
                                  block=how, margin_bytes=S.STAGING_MIN_FREE_BYTES)
    if free < need:
        raise common.Refusal(f'P17 render space, {lst}: {free} bytes ({free / 2 ** 30:.1f} GiB) free on the file '
                             f'system of {d}; {need} bytes ({need / 2 ** 30:.1f} GiB) needed: {n_render} blocks to '
                             f'render x {each} bytes ({how}), plus pages_sublst.STAGING_MIN_FREE_BYTES '
                             f'{S.STAGING_MIN_FREE_BYTES} - no block rendered')


def stage_place(c, run, done, lst):
    from exopipe.phase3.config import CFG
    name = f'{lst}:place'
    P = P_of(c, lst)
    run_name = os.path.basename(P)
    target, why = place_target(c, P)
    with run.unit(name, tier=TIER, stage='place', lst=lst, target=target) as u:
        if not target:
            raise common.Refusal(f'P17 place: {why}')
        for K in c.sets:
            if has_sel(P, K):
                common.prerequisite(run, done, f'{lst}:index:{K}')
        if ':' in target.split('/')[0]:
            raise common.Refusal(f'P17 place: {target} is the review host copy (production) - refused in the refactor window '
                                 f'(paths.PRODUCTION_WRITES False); a parity run passes --sublst-place-target <local dir>')
        tgt = target.rstrip('/')
        if CFG.production_root_of(tgt) and not CFG.run_writes_allowed(tgt):    # the flag, or the run's allowance key
            raise common.Refusal(f'P17 place: {tgt} is under the production root {CFG.production_root_of(tgt)} and '
                                 f'paths.PRODUCTION_WRITES_ALLOWED does not open it to {CFG.allow_key!r}')
        missing = missing_sets(c)
        if CFG.production_root_of(tgt) and missing:
            raise common.Refusal(f'P17 place: {tgt} is a served run of every set {all_sets()}; this run built '
                                 f'{list(c.sets)} (--stokes / --sets), so the placed version would serve no pages of '
                                 f'{missing} - a placement under a production root builds every set')
        if (CFG.production_root_of(tgt) and done.get(f'{lst}:build') == 'no-input'
                and not any(has_sel(P, K) for K in all_sets())):
            raise common.Refusal(empty_hour(c, lst, P))
        short = unmade(done, lst)
        if CFG.production_root_of(tgt) and short:
            got = ', '.join(f'{n}: {done.get(n, "not run")}' for n in short)
            raise common.Refusal(f'P17 place: {tgt} is under the production root {CFG.production_root_of(tgt)}; this '
                                 f'invocation did not complete {short} ({got}) - a placement under a production root '
                                 f'places only a page run this invocation made whole (prep, input, build and the index '
                                 f'of every set; an earlier stage record is not enough: --stages, pages.STAGES, '
                                 f'pages.SUBLST_INDEX_ORDER)')
        cat = catalog_read(c, lst)
        u.meta['catalog_read'] = cat
        if os.path.basename(tgt) != run_name:
            tgt = os.path.join(tgt, run_name)
        # a placement requests a build of the cumulative run beside it (requirement 11, 2026-11-17: one coalescing builder -
        # a placement during a build schedules exactly one follow-up; lib/serve/coalesce.py); the build is serve --tier
        # sublst, which takes the request (the per-hour chain's next step), or the running builder's follow-up. Its
        # slot is guarded before any write of the placement (G23, as serve guards it): never a placement whose
        # request would refuse
        from exopipe.phase3.lib.serve import coalesce, versions
        slot = coalesce.slot_for(os.path.join(os.path.dirname(tgt), CFG.serve.RUN_NAME['sublst']))
        try:
            versions._guard(slot.d, 'the coalescing slot')
        except versions.Refusal as e:
            raise common.Refusal(f'P17 place: {e}') from e
        guard_staging(c, lst, P)            # before any write: no refusal of the staging after the switch
        gate_carried_manifest(c, u, lst, 'place')                # S3: again before the place
        # THE FLOOR RECORD the placed run carries (lib/catalog/floor_record.py): <P>/_records/floor.json, the elevation its
        # master_catalog.csv was floored on, derived from the floor stage records of what prep read - the night pass's view
        # root, else the catalog directory - or 'unrecorded' with the reason; placed with the run (equals_page_run)
        from exopipe.phase3.lib.catalog import floor_record
        view = night_view(c, lst)
        frec = floor_record.placed_record(P, lst, view['root'] if view else cat,
                                          'night-view' if view else 'catalog-directory')
        u.meta['floor_record'] = dict(path=floor_record.write(P, frec), source=frec['source'],
                                      **{k: frec[k] for k in ('source_kind', 'elev_function', 'elev_epoch', 'reason')})
        u.note(f'floor record: {frec["elev_function"]} at {frec["elev_epoch"]}'
               + (f' ({frec["reason"][:300]})' if frec['reason'] else f' (from {len(frec["derived_from"])} records)'))
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        sw = place_version(u, P, tgt, f'pages --tier sublst {name}', cat,
                           switch_guard(c, lst, u) if c.night_dir else None)
        _page_run_output(u, tgt, sw, cat)
        slot.request(f'pages --tier sublst {name}: {tgt} placed')
        u.meta['build_requested'] = slot.d
        remove_staging(c, u, lst, P, tgt, sw)
    settle(done, name, u)                                  # its final status, once the unit is closed


STAGING_RUN = re.compile(r'Run_SLST[0-2][0-9]B')               # the hour's page run under the out root (P_of)
STAGING_CATALOG = re.compile(r'_night/[0-2][0-9]h/catalog')     # its staged catalog view (pages_sublst.NIGHT_STAGING)


def _tree_bytes(path):
    """(regular files, their bytes, the bytes their removal frees: the blocks of the files linked nowhere else)."""
    n = size = freed = 0
    for d, _dirs, files in os.walk(path):
        for f in files:
            st = os.lstat(os.path.join(d, f))
            if stat.S_ISREG(st.st_mode):
                n, size = n + 1, size + st.st_size
                freed += st.st_blocks * 512 if st.st_nlink == 1 else 0
    return n, size, freed


def _staging(c, lst, P):
    """[(path, its path under the stage root, problem or None)] of the hour's staging that exists: P and its staged
    catalog view (staged_view). The stage root is stage_root: NIGHT_OUT in the pages of a night (Fix A), else the out
    root. A problem when a path is not that directory directly under the stage root: a link, a link on the way,
    another name, another root."""
    top = stage_root(c)
    out = os.path.realpath(top)
    rows = []
    for p, rx, name in ((P, STAGING_RUN, common.CFG().pages.RUN_DIR['sublst'].format(hh=lst[:2])),
                        (staged_view(c, lst), STAGING_CATALOG, None)):
        if not os.path.lexists(p):
            continue
        rel = os.path.relpath(os.path.abspath(p), os.path.abspath(top))
        ok = (rx.fullmatch(rel) and (not name or rel == name) and not os.path.islink(p) and os.path.isdir(p)
              and os.path.realpath(p) == os.path.join(out, rel))
        rows.append((p, rel, None if ok else (
            f'{p} is not the {"page run" if name else "staged catalog"} directory {rx.pattern} directly under the '
            f'stage root {out} (a link, a link on the way, another name or root)')))
    return rows


def guard_staging(c, lst, P):
    """BEFORE THE PLACE (stage_place; PR #264 review): in the pages of a night, REFUSES - nothing placed - when the
    staging remove_staging removes once the place passed is not the hour's own (_staging), so that no refusal of it can
    come after the switch. Outside the pages of a night the staging is kept: nothing checked."""
    if not c.night_dir:
        return
    bad = [w for _p, _r, w in _staging(c, lst, P) if w]
    if bad:
        raise common.Refusal(f'P17 place, {lst}: the staging this place removes once it passed is not the hour\'s own: '
                             f'{"; ".join(bad)} - nothing placed')


def remove_staging(c, u, lst, P, U, sw):
    """THE STAGING OF A NIGHT'S HOUR AFTER ITS PLACE (refactor chat 2026-12-17, PR-5): one night pass leaves ~40 GB per
    viewed hour under the out root (P: the carried leave-one-out Masters are copied, not linked, across file
    systems), 16 hours of 10h_2026-12-12 ~640 GB on /fast. Once the place switched U to a version sealed with every
    check passed and the unit's own content tests passed, nothing reads P or the staged catalog view
    (<out>/NIGHT_STAGING) again: the tier runs every stage of an hour on every invocation (it calls no resume check, so
    --resume skips no unit of it and no later invocation reads an earlier one's P); the next pass of the hour removes
    both before it reads anything (stage_prep: FRESH_RUN_DIR; night.stage_catalog) and carries from the placed run
    (NIGHT_BASE_RUNS); serve reads the placed runs (serve.RUN_ROOT_KEY). Both are removed here, each path with its file
    count and bytes in the unit's meta ('staging': removed). KEPT, with the reason ('staging': kept, why): outside the
    pages of a night (the re-place driver deletes its staging run itself after its own content test, asserting it is
    there), after a place that did not pass (the diagnosis), and when a path is no longer the hour's own directory
    under the out root (guard_staging checked it before the place); after a removal that failed (OSError) the paths
    left are kept ('staging': kept, why, and what was removed), with a note. Never a refusal or an error: the place
    stands either way."""
    if not c.night_dir:
        u.meta['staging'] = dict(kept=P, why='not the pages of a night')
        return None
    v, rec = sw['current'], sw.get('record') or {}
    chk = rec.get('checks') or []
    why = []
    if rec.get('state') != 'sealed' or rec.get('version') != v.vid:
        why.append(f'the record of version {v.vid} is {rec.get("state")!r} for {rec.get("version")!r}, '
                   f'not sealed for it')
    if not chk or not all(x.get('passed') for x in chk):
        why.append(f'the seal\'s checks {[(x.get("name"), x.get("passed")) for x in chk]}')
    if os.path.realpath(U) != os.path.realpath(v.run):
        why.append(f'{U} does not name version {v.vid}')
    bad = u.failed_tests()
    if bad:
        why.append(f'{len(bad)} content test(s) of the unit failed ({bad[0].get("name")})')
    if why:
        u.meta['staging'] = dict(kept=P, why='; '.join(why))
        u.note(f'staging run {P} kept: the place did not pass ({"; ".join(why)[:600]})')
        return None
    rows = _staging(c, lst, P)
    bad = [w for _p, _r, w in rows if w]
    if bad:                                     # changed since guard_staging passed it, before the place
        u.meta['staging'] = dict(kept=P, why='; '.join(bad), version=v.vid)
        u.note(f'staging kept, changed since its check before the place: {"; ".join(bad)[:600]}; the place of {U} '
               f'stands (version {v.vid})')
        return None
    removed = []
    try:
        for p, rel, _w in rows:
            n, size, freed = _tree_bytes(p)
            shutil.rmtree(p)
            removed.append(dict(path=p, files=n, bytes=size, freed_bytes=freed))
            if rel != os.path.basename(rel):
                try:
                    os.rmdir(os.path.dirname(p))                # <out>/_night/<LST>, when nothing else is in it
                except OSError:
                    pass
    except OSError as e:
        left = [p for p, _r, _w in rows if os.path.lexists(p)]
        u.meta['staging'] = dict(kept=left, why=f'removal failed: {str(e)[:600]}', removed=removed, version=v.vid)
        u.note(f'staging removal failed after the place passed ({str(e)[:300]}); left {left}; the place of {U} stands '
               f'(version {v.vid})')
        return removed
    u.meta['staging'] = dict(removed=removed, version=v.vid)
    u.note('staging removed after the place passed: ' + '; '.join(
        f'{r["path"]} ({r["files"]} files, {r["bytes"] / 1e9:.1f} GB, {r["freed_bytes"] / 1e9:.1f} GB freed)'
        for r in removed) if removed else 'no staging left to remove')
    return removed


def run(args, run_):
    c = context(args, run_)
    if args.dry_run:
        return dry_run(c, run_)
    bad = [f'{lst}: {p}' for lst, e in (c.frozen or {}).items() for p in e['problems']]
    if bad:                                                    # before any write: no hour's page run is made
        what = ('pages of a night, the all-nights catalog directories its index views' if c.night_dir else
                '--sublst-catalog-frozen')
        raise common.Refusal(f'P18 {what}: {len(bad)} problem(s) in the frozen catalogs - {"; ".join(bad)[:1500]}')
    C = common.CFG().pages
    frame_stat_gate(c)                                         # before any write or unit
    if c.night_dir:
        night_root_gate(c)
        night_lease_gate(c)                                    # N3: before any write (the lease root) or unit
    done = {}
    for lst in c.lsts:
        P = P_of(c, lst)
        os.makedirs(c.out, exist_ok=True)
        if c.night_dir:
            # F2: a superseded index places nothing more (the step ends no-input); F1: an hour already placed at the
            # index entry's root and state is skipped, and S2: an hour whose served version records a newer index's
            # view (its prep unit ends no-input)
            if supersession(c, f'pages of a night {lst}:prep'):
                raise common.NoInput(superseded_text(c, done))
            if skip_hour(c, run_, lst, P, 'before the lease'):
                continue
        with common.Lease(lease_root(c), P, lease_wait(c), children=bool(c.night_dir)):
            if c.night_dir:
                # N2 of the #284 delta review: the lease may have been waited for while its holder placed this hour
                # (or a regroup landed): the same checks once more, now that no other writer of P can place it
                c.deferred.pop(lst, None)
                if supersession(c, f'pages of a night {lst}:prep (under the lease)', lock_wait=False, hour=lst):
                    raise common.NoInput(superseded_text(c, done))
                if skip_hour(c, run_, lst, P, 'under the lease'):
                    continue
            for st in c.stages:
                if st == 'prep':
                    stage_prep(c, run_, done, lst)
                elif st == 'input':
                    stage_input(c, run_, done, lst)
                elif st == 'build':
                    stage_build(c, run_, done, lst)
                elif st == 'index':
                    for K in C.SUBLST_INDEX_ORDER:
                        if K in c.sets:
                            stage_index(c, run_, done, lst, K)
                elif st == 'place':
                    stage_place(c, run_, done, lst)
                if c.superseded or any(u.status in ('refused', 'error') and u.meta.get('lst') == lst
                                       for u in run_.units):
                    break
        if c.superseded:                                       # F2 at the pointer switch (switch_guard)
            raise common.NoInput(superseded_text(c, done))
    return None


def hour_skip(c, lst, P):
    """F1 and S2: (kind, reason, detail) when this step makes no page run for hour ``lst`` - 'placed': the place
    target already serves a version at the index entry's root and state (placed_at_state); 'newer': it serves the view
    of a newer night pass index (hour_superseded) - else None (also when the step does not place). ``reason`` is the
    no-input reason of the hour's prep unit; the real run (skip_hour, before the lease and again under it: N2) and the
    dry run (N6) take it from here, so both say the same."""
    if 'place' not in c.stages:
        return None
    at, why = placed_at_state(c, lst, P)
    if at:
        return 'placed', (f'{lst}: already placed at the index entry\'s root and state ({why}): no page run to '
                          f'make'), why
    newer = hour_superseded(c, lst, P)
    if newer:
        return 'newer', f'skipped: superseded by newer index - {newer}: no page run to make', newer
    return None


def skip_hour(c, run_, lst, P, when):
    """In the pages of a night: True when hour_skip skips the hour - its prep unit then ends no-input with the reason
    (meta: the catalog view, ``when`` the decision was made - 'before the lease' or 'under the lease' - and, for a
    newer index's view, hour_superseded); else False."""
    s = hour_skip(c, lst, P)
    if s is None:
        return False
    kind, reason, detail = s
    with run_.unit(f'{lst}:prep', tier=TIER, stage='prep', lst=lst) as u:
        u.meta['catalog_view'] = catalog_view_record(c, lst)
        u.meta['skip_decided'] = when
        if kind == 'newer':
            u.meta['hour_superseded'] = detail
        raise common.NoInput(reason)
    return True


def superseded_text(c, done):
    """The no-input reason of a step that found its index superseded (F2): the hours it placed before, and those of
    the index it did not place."""
    placed = [L for L in c.lsts if done.get(f'{L}:place') == 'done']
    rest = [L for L in c.lsts if L not in placed]
    return (f'{c.night_dir}: {c.superseded}; this step placed {", ".join(placed) or "no hour"} before; nothing more '
            f'is placed ({", ".join(rest) or "none"} not placed by it)')


def lease_root(c):
    """S1 of the #284 review: the root of an hour's lease (gate P9, common.Lease:
    <root>/_records/pages/<P's name>.lease) - the real path of the stage root P lies in (stage_root), so every writer
    of one P takes the same lease whatever its --out: in the pages of a night P lies in the shared NIGHT_OUT (Fix A),
    and two items' steps (or a hand-run recovery form) compute the same P. There the lease's directory is made by the
    stage root's directory rule."""
    R = os.path.realpath(stage_root(c))
    if c.night_dir:
        placement.make_dirs(os.path.join(R, '_records', 'pages'))
    return R


def lease_wait(c):
    """The seconds an hour waits for its lease before it REFUSES (P9): in the pages of a night every item makes every
    hour of its index (F1), so two items' steps meet on one P and the later one waits for the hour of the other
    (pages_sublst.NIGHT_LEASE_WAIT_S, bounded by night_lease_gate); else pages.LEASE_WAIT_S."""
    if not c.night_dir:
        return common.CFG().pages.LEASE_WAIT_S
    return common.CFG().pages_sublst.NIGHT_LEASE_WAIT_S


def night_lease_gate(c, dry=False):
    """N3 of the #284 delta review: the holder of an hour's lease may itself wait up to catalog_sublst.NIGHT_LOCK_WAIT_S
    for the items' lock at its switch, after building its hour (at most pages_sublst.NIGHT_HOUR_WORST_S): a night's
    lease wait shorter than the two together would refuse a waiter behind a live holder. REFUSES (P9) when the
    configuration has them so - at the start of the run, before any write or unit (NIT 3 of the review of the
    follow-up: also when every hour would be skipped), and in the dry run (``dry``: the reason returned, or None)."""
    S, K = common.CFG().pages_sublst, common.CFG().catalog_sublst
    if S.NIGHT_LEASE_WAIT_S < K.NIGHT_LOCK_WAIT_S + S.NIGHT_HOUR_WORST_S:
        why = (f'P9 pages of a night: pages_sublst.NIGHT_LEASE_WAIT_S ({S.NIGHT_LEASE_WAIT_S} s) is less than '
               f'catalog_sublst.NIGHT_LOCK_WAIT_S ({K.NIGHT_LOCK_WAIT_S} s) + pages_sublst.NIGHT_HOUR_WORST_S '
               f'({S.NIGHT_HOUR_WORST_S} s): a waiter would refuse behind a live holder waiting for the items\' lock '
               f'at its switch - set it to at least their sum')
        if dry:
            return why
        raise common.Refusal(why)
    return None


def frame_stat_gate(c, dry=False):
    """pages_sublst.FRAME_STAT_THREADS, the threads that stat the files of the frames (night.stat_all, in the build's
    frame_ids and prep's link_masters): REFUSES unless an integer from 1 to night.STAT_THREADS_MAX - at the start
    of the run, before any write or unit, and in the dry run (``dry``: the reason returned, or None). Returns the
    value."""
    n = common.CFG().pages_sublst.FRAME_STAT_THREADS
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= night.STAT_THREADS_MAX:
        why = (f'pages --tier sublst: pages_sublst.FRAME_STAT_THREADS = {n!r}: the threads that stat the files of '
               f'the frames must be an integer from 1 to {night.STAT_THREADS_MAX} (at most that many metadata RPCs '
               f'in flight on the shared file system)')
        if dry:
            return why
        raise common.Refusal(why)
    return None if dry else n


def night_root_gate(c):
    """The pages of a night write their page runs and staged catalog views under night_root() (pages_sublst.NIGHT_OUT,
    Fix A): REFUSES before any write when it lies under a production root that neither paths.PRODUCTION_WRITES nor the
    run's allowance key opens; then makes it by the directory rule (placement.make_dirs: the placed runs' attributes,
    so a carried file's group and mode are the ones a new file there takes, and the hard link is made)."""
    from exopipe.phase3.config import CFG
    R = night_root(c)
    prod = CFG.production_root_of(R)
    if prod and not CFG.run_writes_allowed(R):
        raise common.Refusal(f'P17 pages of a night: pages_sublst.NIGHT_OUT {R} is under the production root {prod} '
                             f'and paths.PRODUCTION_WRITES_ALLOWED does not open it to {CFG.allow_key!r} - nothing '
                             f'written')
    placement.make_dirs(R)


def dry_run(c, run_):
    S = common.CFG().pages_sublst
    refuse = []
    print(f'exopipe3 pages --tier sublst: DRY RUN (nothing written); LSTs {", ".join(c.lsts)}; stages {",".join(c.stages)}')
    why = frame_stat_gate(c, dry=True)
    if why:
        refuse.append(why)
        print(f'  {why} - WOULD REFUSE')
    if c.night_dir:
        print(f'  PAGES OF A NIGHT {c.night_dir}: page runs and staged views under {night_root(c)} '
              f'(pages_sublst.NIGHT_OUT)'
              + (f'; THE RECOVERY FORM --epochs {NEWEST}: the newest of {c.recovery["candidates"]} index(es) at the '
                 f'present grouping, {c.recovery["index"]} (written {c.recovery["written"]})' if c.recovery else ''))
        why = night_lease_gate(c, dry=True)
        if why:
            refuse.append(why)
            print(f'  {why} - WOULD REFUSE')
        why = supersession(c, 'pages of a night (dry run)')
        print('  F2 supersession: ' + (f'{why} - the step would end NO-INPUT' if why else
                                        'the index is at the present grouping'))
        if why:
            return None
    print(f'  legacy roots ' + ', '.join(f'{k}={v}' for k, v in sorted(c.roots.items())))
    if S.CODE_PINNED and not c.tree:
        refuse.append(f'P16 code not pinned: {c.tree_err}')
        print(f'  gate P16 frozen code: NOT PINNED ({c.tree_err})')
    else:
        print(f'  gate P16 frozen code: {c.tree or "not required (pages_sublst.CODE_PINNED False)"}')
    for lst in c.lsts:
        P = P_of(c, lst)
        cat = S.CATALOG_DIR.format(root=c.root, lst=lst, arm=S.ARM)
        loc = S.LOC_REQUIRED.format(root=c.root, lst=lst, arm=S.ARM)
        e = c.views.get(lst) if c.night_dir else None
        if c.night_dir and (e is None or e.get('kind') not in ('view', 'all-nights')):
            msg = (f'the night pass {c.night_dir} did not view the hour' if e is None else
                   f'the index names the hour of kind {e.get("kind")!r}')
            print(f'  {lst}: {msg}')
            if 'prep' in c.stages:
                refuse.append(f'{lst}: P18 {msg}')
            continue
        if c.night_dir and 'place' in c.stages:
            # F1 and S2 as the real run decides them (hour_skip; N6 of the #284 delta review): its prep unit's reason
            sk = hour_skip(c, lst, P)
            if sk:
                print(f'  {lst}: SKIPPED (NO-INPUT, as its prep unit would end): {sk[1]}')
                continue
            print(f'  {lst}: placed by this step: {placed_at_state(c, lst, P)[1]}')
        if e and e.get('kind') == 'all-nights':
            e = None                              # F1: prepared from its all-nights directory (c.frozen), below
        if e:
            # prep stages the view root's entries and, from the all-nights directory, the records a night does not write
            vroot, an = e['root'], e.get('all_nights') or ''
            loc = os.path.join(vroot, os.path.relpath(loc, cat))
            print(f'  {lst}: page run {P}; PAGES OF A NIGHT: catalog view {vroot} ('
                  f'{"written by this pass" if e.get("written_here") else "carried from an earlier pass"}; all-nights '
                  f'catalog directory {an}), staged in {staged_view(c, lst)}')
        else:
            fz = frozen_of_hour(c, lst)
            if c.catalog_dir or fz:
                d = c.catalog_dir or fz['catalog']
                loc, cat = os.path.join(d, os.path.relpath(loc, cat)), d
            print(f'  {lst}: page run {P}; catalogue {cat}')
            if fz:
                fz_what = 'all-nights catalog directory the index views' if c.night_dir else '--sublst-catalog-frozen'
                print(f'    {fz_what}: '
                      f'reference tie {fz["tie"]} '
                      f'({"present" if os.path.isfile(fz["tie"]) else "absent: prep carries none"}); parent catalogs '
                      f'{S.PARENT_LINK.format(root=c.root, lst=lst)} (production\'s)')
                for p in fz['problems']:
                    refuse.append(f'{lst}: P18 frozen catalog: {p}')
        if c.base_runs:
            b = base_run(c, lst)
            why = night.run_vouches(b, ident(c))
            print(f'    earlier page run {b}: ' + (f'every block is rendered ({why})' if why else
                                                    'its record is complete and of this code: unchanged blocks are carried'))
            if c.night_dir and not why:                      # a dry run writes nothing: prep probes the link
                print(f'    hard links from it into {P}: untested in a dry run (prep probes one before anything is '
                      f'written into the page run, and refuses when none can be made)')
        okloc = os.path.isfile(loc) and os.path.getsize(loc) > 0
        print(f'    gate P11 localizations: {"present" if okloc else "MISSING " + loc}')
        if not okloc and 'prep' in c.stages:
            refuse.append(f'{lst}: P11 {loc}')
        if e:                                     # as night.stage_catalog stages them: the view root's entries; from the
            carried = set(S.NIGHT_ALL_NIGHTS_FILES)   # all-nights directory only the records a night does not write and pertie/
            miss = [f for f in S.REQUIRED_FILES if not os.path.exists(os.path.join(vroot, f))
                    and not (an and (f in carried or f.startswith('pertie' + os.sep) or f.startswith('pertie/'))
                             and os.path.exists(os.path.join(an, f)))]
            if not an:
                miss.append('all_nights (the index entry names no all-nights catalog directory)')
            miss += [f'{f} (the view root\'s own conformance read)' for f in S.NIGHT_CONFORM_FILES
                     if not os.path.isfile(os.path.join(vroot, f))]
        else:
            miss = [f for f in S.REQUIRED_FILES if not os.path.exists(os.path.join(cat, f))]
        print(f'    gate P12/P13 required files: {"present" if not miss else "MISSING " + str(miss)}')
        if miss and 'prep' in c.stages:
            refuse.append(f'{lst}: P12/P13 {miss}')
        sp = staging_space(c, P, vroot if e else cat, lst) if 'prep' in c.stages else None
        if 'prep' in c.stages and sp is None:
            print('    gate staging space: not checked (neither the out root nor the place target is under a '
                  'production root)')
        elif sp:                                 # prep removes the hour's earlier page run first (FRESH_RUN_DIR)
            old = _tree_bytes(P)[2] if S.FRESH_RUN_DIR and os.path.isdir(P) and not os.path.islink(P) else 0
            ok = sp['free'] + old >= sp['need']
            print(f'    gate staging space: {(sp["free"] + old) / 2 ** 30:.1f} GiB free on {sp["path"]} once prep '
                  f'removed the earlier page run ({old / 2 ** 30:.1f} GiB of it); {sp["need"] / 2 ** 30:.1f} GiB '
                  f'needed (the base run, {sp["how"]}, plus {sp["masters"]} window Masters written anew x '
                  f'{sp["master_bytes"]} bytes ({sp["masters_how"]}), plus pages_sublst.STAGING_MIN_FREE_BYTES; the '
                  f'blocks to render are counted at the build)'
                  + ('' if ok else ' - WOULD REFUSE'))
            if not ok:
                refuse.append(f'{lst}: P17 staging space: {sp["free"] + old} bytes free on {sp["path"]}, '
                              f'{sp["need"]} needed')
        for K in c.sets:
            n = common.CFG().pages.SUBLST_PAGE_SHARDS[K]
            print(f'    build {K}: {c.shards or n} shards of build_tenmin_pages.py (tenmin_selection_{K}.csv written by input)')
        if 'build' in c.stages:
            print('    build: then one panel per server key - of members of a page detected in the same 10-minute '
                  'frame, the lowest rank kept (same_frame_duplicates)')
        for st in c.stages:
            for l in mirror.plan_lines(c.roots, TIER, st):
                print(l)
                if 'WOULD REFUSE' in l:
                    refuse.append(f'{lst} {st}: P3 mirror drift')
        if 'place' in c.stages:
            tgt, why = place_target(c, P)
            if not tgt:
                print(f'    place: WOULD REFUSE ({why})')
                refuse.append(f'{lst}: P17 {why}')
            else:
                remote = ':' in tgt.split('/')[0]
                print(f'    place: {P} as a new version of {tgt} (rsync -a --modify-window=-1 --link-dest the served version; '
                      f'content test against {P}, and the page run\'s own (copies compared with '
                      f'{catalog_read(c, lst)}); sealed; switched)'
                      + ('  -> WOULD REFUSE (review host = production)' if remote else ''))
                if remote:
                    refuse.append(f'{lst}: P17 place target {tgt} is production')
                else:                                  # the place stage's allowance checks (stage_place)
                    from exopipe.phase3.config import CFG
                    from exopipe.phase3.lib.serve import coalesce
                    t = tgt.rstrip('/')
                    t = t if os.path.basename(t) == os.path.basename(P) else os.path.join(t, os.path.basename(P))
                    sd = coalesce.slot_for(os.path.join(os.path.dirname(t), CFG.serve.RUN_NAME['sublst'])).d
                    for what, p in (('target', tgt.rstrip('/')), ('coalescing slot', sd)):
                        prod = CFG.production_root_of(p)
                        ok = not prod or CFG.run_writes_allowed(p)
                        print(f'      {what} {p}: ' + ('not under a production root' if not prod else
                                                     f'opened to the run\'s key {CFG.allow_key!r}' if ok else
                                                     f'WOULD REFUSE (not opened to {CFG.allow_key!r})'))
                        if not ok:
                            refuse.append(f'{lst}: P17 {what} {p} not opened to {CFG.allow_key!r}')
                    miss = missing_sets(c)
                    if CFG.production_root_of(t):
                        print(f'      sets built: {list(c.sets)}'
                              + (f' - WOULD REFUSE (no pages of {miss}; a placement under a production root builds '
                                 f'every set)' if miss else ' (every set)'))
                        if miss:
                            refuse.append(f'{lst}: P17 place builds only {list(c.sets)}: no pages of {miss}')
                        order = common.CFG().pages.SUBLST_INDEX_ORDER
                        gap = [st for st in ('prep', 'input', 'build', 'index') if st not in c.stages]
                        gap += [f'index {K}' for K in all_sets() if K not in order]
                        print(f'      stages run: {list(c.stages)}, index order {list(order)}' + (
                            f' - WOULD REFUSE (this invocation would not run {gap}: a placement under a '
                            f'production root places only a page run it made whole)' if gap else
                            ' (the page run is made whole here)'))
                        if gap:
                            refuse.append(f'{lst}: P17 place: this invocation would not run {gap}')
                        print('      empty hour: not foreseen by the dry run (input writes the selections): a build '
                              'that finds no selected source in any set refuses the place, the served run standing '
                              '(empty_hour)')
                    bad = [w for _p, _r, w in _staging(c, lst, P) if w] if c.night_dir else []
                    print(f'      staging: {P} and its staged catalog view ' + (
                        'removed once the place passed (remove_staging)' if c.night_dir else
                        'kept (removed only in the pages of a night: remove_staging)')
                        + (f' - WOULD REFUSE ({bad[0]})' if bad else ''))
                    if bad:
                        refuse.append(f'{lst}: P17 staging not the hour\'s own: {bad[0]}')
    for r in refuse:
        print(f'  WOULD REFUSE: {r}')
    return 2 if refuse else 0
