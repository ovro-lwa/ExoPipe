"""serve --tier sublst: the cumulative 10-minute product Run_SLSTB on 8787/8788 (+ multi-integration 8789/8790).
Port of sublst_cumulative.sh (+ the prepare/start halves of sublst_serve.sh it calls); stages
build -> views -> test -> carry -> swap -> start -> hub -> verify (+ page-index alone). carry, swap and start run only together (the journal
lines written on the old servers between the copy and the swap are appended at the swap, sublst_cumulative.sh:106-120).

build  (unit sublst_<run>_build)  the build lock (G12; sublst_cumulative.sh:23 flock, servers never inherit it); the
       --epochs item's night pass index compared with the present 10-minute grouping first (G8s, item_supersession: a
       superseded item ends the build no-input, before any hold; F2 of DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-
       PLACE-BY-INDEX-SUPERSESSION); the
       version each LST run names held while the build reads it (G31: a placement that switches one during the merge
       refuses the build, whose follow-up reads the new version; lib/serve/versions.pinned); the
       generation-mix gate G8 (every LST run has candidates/, pertie_detections.csv, a verified conform_inputs/ whose
       CONFORM_LOG.txt read lines name it (sublst_cumulative.sh:60, 76-96) and a pos_kind column - else exit 2;
       today the caller skipped the cumulative and exited 0, sublst_catalog_publish.sh:96-100, batch row B-73);
       the DEEP-OMISSION decision table of the LSTs (lib/catalog/deep_omission.tenmin_table; Gregg 2026-10-24,
       sublst_cumulative.sh:37-46, 98-100) written OUTSIDE B, <runs root>/deep_omission/deep_omission_<UTC>.csv (class
       omission_decisions; window-rms cache beside it, production's cache read as a seed in a parity run) - under design B
       instead THE table the 10-minute grouping recorded (G6c, grouping_omission_table: same path and sha256 as the grouping
       and the LST builds dropped by, every detection merged in a cell it decides; after the merge the drop's named table
       and its copy in B are checked against it, check_merge_omission); a table with a below-floor list (the detections of LST
       catalogs taken in as they are whose exact elevation is below the floor; Gregg 2026-12-19, R-GREGG-20261219-ELEVATION-
       EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED): the merge leaves them out of every table (the per-LST runner), copies the list
       to B/deep_omission_floor.csv, and the views unit ends with the floor judged again on every row of B
       (elevation_floor_check);
       rm -rf B; SUBLST_DEEP_OMISSION=<table> sublst_cumulative.py B LSTs (the merge drops the OMIT rows per LST in place,
       sublst_deep_omission_drop.py, and records them: B/deep_omission_dropped.csv, class omission_record, with its
       per-instant test; its re-judging of a partial survivor's remaining single takes the builder's own 7-8 sigma gate under
       the configured 10-minute size rule of the LST - P3_SIZE_GATE_7_8 = inf under 'envelope', production's 1.7 under
       'production', deep_omission.tenmin_size_gate(lst); G12 refuses LSTs whose search jobs were searched under another rule
       than their LST's in search_sublst.SIZE_RULE_BY_LST. The drop reads ONE P3_SIZE_GATE_7_8 for every LST it merges: LSTs
       of one rule get that rule's environment, as before; LSTs of two rules merge through the runner
       lib/catalog/wraps/sublst_rejudge_per_lst.py, which gives each LST's re-judging its own gate (Gregg 2026-12-19,
       R-GREGG-20261219-CUMULATIVE-DROP-PER-LST-SIZE-RULE-APPROVED; tenmin_merge_gates); the MASTER IDENTITY (G13; Gregg 2026-11-17, R-GREGG-20261117-TENMIN-MASTER-
       IDENTITY-BEFORE-RELEASE1; sublst_cumulative.sh:102-108, exopipe_ops fa669f0): under production's grouping (the parity
       file) the design-B grouping of exactly B's detections (batch, into B.master_grouping beside B) and
       sublst_master_identity.py B <it>, which merges every served identity that grouping places together (merge-only;
       its tests M1-M4 refuse); under design B the LST builds already name one identity per design-B identity across LSTs
       (G8: one grouping table); in both, the outcome is tested on B and REFUSES: no two served identities hold detections
       of one design-B identity, every served member detection is in the grouping, no (source_id, band) under two
       identities (served_identity_splits); build_localizations.py with the per-case tie and the common frame (G9);
       the localization figures (md5-keyed reuse from the served run, else drawn, 4 at a time, 600 s each; refuse a
       missing one - port of the PYF heredoc :36-61); p3t_pages_index.py per tier (G10). Output class sublst_cumulative.
views  (unit sublst_<run>_views)  on B: the union with the Stokes key (G5), the review_dir merge with
       pages.REVIEW_DIR_MERGE['sublst'] (the merge's config key is pages'; the call runs here because the union is
       built inside this build), the tier queues sectioned (sb, wb when present), p3s3_stokes_queue.py, the per-Stokes
       views (G6), the multi-integration queues and views (sublst_cumulative.sh:77-95), then the bright-source filter and
       the scintillation index on B (bright_source_filter_precompute.py, scintillation_index.py --tier tenmin; refusing,
       sublst_cumulative.sh:172-181), then the TESS coverage on B (tess/frame_times_tenmin.py, tess/tess_coverage.py;
       refusing, sublst_cumulative.sh:192-200; lib/serve/tess.py). G11: a refusal here leaves the served product and its
       servers untouched.
test   App probes and content tests on B (expected index sources), G17 report.
carry/swap/start  (unit sublst_<run>_swap) journals copied into B, then B PLACED as a new unsealed VERSION V of the served
       run U (lib/serve/versions.py: one rename of B into <U>.versions/<vid>/Run_SLSTB; production renames U to U.prev_<utc>
       and B to U, sublst_cumulative.sh:101-105, a window in which U does not exist); the page context on V (unit
       sublst_<run>_page_context: page_context_tenmin.py V --workers serve.SUBLST_PAGE_CONTEXT_WORKERS, the panels'
       <png>.page.json run-context sidecars; page text, not a gate - a failure is recorded and the serve continues,
       sublst_cumulative.sh:295-300); then (unit sublst_<run>_switch) V's page index (flow.build_page_index, class
       detections_index), V SEALED (its completion record: every page's queue and view present, the page index current, the
       manifest of every file) and U SWITCHED to V by one atomic rename of the pointer, the between lines appended (from the
       version U named before) - the switch and that catch-up under the run's journal locks, which the two-port server's
       POSTs take, and a POST answered only by a page of the version U names (two_port Store.get current): no label is left
       in the old version; a refusal before the switch moves V back to B (nothing served changes, the next attempt finds
       the build). Production does the page context and the index AFTER its swap, on the served run: here every file the
       pages read is in V before any reader can reach it. Then the four pages registered in ONE registration and each one's
       build waited on (flow.start_stage; sublst_cumulative.sh:301-307 -> sublst_register_pages.py: no server of its own since
       2026-10-22; its page-index call finds V's index current). page-index without start: the served run's index alone (unit
       sublst_<run>_page_index; it writes into the served version - the repair of an index that went dirty).
retire (unit sublst_<run>_retire; never in the default stages) RETENTION of the run's versions (versions.retire): without
       --retire-plan a dry run (the plan written, nothing deleted); with --retire-plan <that plan> the planned versions
       deleted, each still older than the newest serve.RUN_VERSIONS_KEEP complete ones, not served, not held, not being built.
hub    10-min / 10-min-multiples set; '10-min-sublst' removed (sublst_cumulative.sh:145-150).
THE COALESCING BUILDER (requirement 11 of plan/ORCHESTRATION_DESIGN_20261117.md, approved 2026-11-17: "Publish immutable
       versions behind an atomic pointer. A build pins its inputs at its start, and one coalescing builder"): an invocation
       with build or start goes through the run's slot (lib/serve/coalesce.py, slot_for(U)): it requests a build, then
       builds while a request is pending - its own, and once more for all requests made while it built (one follow-up
       however many; a follow-up makes the plan again at its start, so it reads the LST runs placed by then). An invocation
       that finds another build of the run running records unit sublst_<run>_coalesced, no-input (COALESCED: that builder
       builds once more after its build, which begins after this request) and exits 3; the per-hour chain goes on. The
       sub-LST placement (pages --tier sublst, stage place) requests a build in the slot of the cumulative run beside the
       LST runs it placed. The build lock (G12) stays: production's sublst_cumulative.sh takes the same file.
verify served_page tests + sublst_cumulative (with tests (c)+(d), sublst_catalog_publish.sh:101-108) on the served run.
Parity: U, B and the lock live under <out>/sublst/; the build hard-links the LST runs' candidates (cp -al), so a parity
--out must be on the same file system as the runs (/data07: spec 10's parity root /data07/gh/refactor_parity/serve).
"""
import collections
import contextlib
import csv
import fcntl
import glob
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

from exopipe.phase3.core import placement
from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.serve import audit_note, common, flow, journals, queues, retired, scripts, tess, versions, views
from exopipe.phase3.lib.serve.plan import ReviewHook

STAGES = ('build', 'views', 'test', 'carry', 'swap', 'page-index', 'start', 'hub', 'verify', 'retire')
DEFAULT_OFF = ('retire',)          # run only when named in --stages (steps/serve.py)
PLAN_HOOK = ReviewHook()      # the sub-LST review pages' words (plan.FAMILY_MODULES)


def _CFG():
    from exopipe.phase3.config import CFG
    return CFG


def build_dir(plan):
    return plan.U + _CFG().serve.SUBLST_BUILD_SUFFIX


def build_lock_path(plan):
    return os.path.join(os.path.dirname(plan.U), '.sublst_cumulative_build.lock')


@contextlib.contextmanager
def build_lock(plan):
    """flock on <runs root>/.sublst_cumulative_build.lock (production path of sublst_cumulative.sh:23); blocking, as the
    production build waits for the other one. G23: the lock file is created and opened for writing only when the run may
    write it (a production serve: its allowance key names the file, paths.PRODUCTION_WRITES_ALLOWED)."""
    d = os.path.dirname(plan.U)
    path = build_lock_path(plan)
    versions._guard(path, 'the build lock')
    os.makedirs(d, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def lst_run(lst):
    from exopipe.phase3.lib.serve.plan import run_root
    return os.path.join(run_root('sublst'), _CFG().serve.SUBLST_LST_RUN.format(hh=lst[:-1]))


def generation_mix(lsts):
    """G8: the LST runs that cannot be merged ([(lst, reason)]) - sublst_cumulative.py:24-26, 79-86."""
    bad = []
    for l in lsts:
        R = lst_run(l)
        if not os.path.isdir(os.path.join(R, 'candidates')):
            bad.append((l, 'no candidates/ (publish it first)'))
            continue
        if not os.path.exists(os.path.join(R, 'pertie_detections.csv')):
            bad.append((l, 'no pertie_detections.csv (catalogued before the window tie)'))
            continue
        # the tie tables the conformance read, recorded and checked (refactor-chat ruling 2026-10-18; sublst_cumulative.sh:60,
        # 76-96): R/conform_inputs verifies and every read line of its CONFORM_LOG.txt names the copy with its sha256
        from exopipe.phase3.lib.catalog import conform_inputs as CI
        ok, why = CI.check(R, os.path.join(R, CI.DIR, CI.LOG_COPY))
        if not ok:
            bad.append((l, f'{why} - re-catalogue {l}'))
            continue
        try:
            with open(os.path.join(R, 'master_catalog.csv'), newline='') as f:
                hdr = next(csv.reader(f), [])
        except OSError:
            hdr = []
        if 'pos_kind' not in hdr:
            bad.append((l, 'master_catalog.csv has no pos_kind column (catalogued before fitted positions)'))
    return bad


def present_grouping(stokes):
    """(table path, delta_build.read_grouping(table)) of the grouping the LST builds read NOW: the grouping state's own
    table of this Stokes (grouping_stage.recorded_table: the latest group run is done and recorded it), read ONCE - rows,
    sha1 and sha256 are the same bytes, and the sha1 must be the recorded one. Raises StageRefusal."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    table, sha = GS.recorded_table(GS.sublst_dir(_CFG()), stokes)
    g = DB.read_grouping(table)
    if g[2] != sha:
        raise GS.StageRefusal(f'{table} changed while the cumulative read it (sha1 {g[2][:12]} vs the recorded {sha[:12]}) - '
                              f'REFUSING')
    return table, g


def grouping_mix(lsts, present=present_grouping):
    """Design B (catalog_grouping.GROUPING 'design-b'; WAVE2 GROUPING; review 2026-11-04, F3): every LST run's catalogs
    must stand on ONE grouping table per Stokes, the PRESENT one (``present``: Stokes -> (path, read_grouping result); the
    grouping state's table, never a majority of the directories). A regroup renames identities (display names follow mean
    positions; 121 I / 15 V renamed between the 10-25 and 11-03 inputs, the 11-04 review), and the cumulative merges the LST
    runs by name: a mix would show one identity under two names or join two under one.
      - EVERY catalog directory, whatever table its grouping_table.json (the builder runner's provenance,
        lib/catalog/wraps/builder_grouping.py, or a view's, lib/catalog/delta_build.view_catalog) names, passes only when
        THIS gate finds, from the directory's own record, that it stands under the present table
        (lib/catalog/delta_build.standing: the record bound to the directory by its sha256, every detection grouped as
        recorded, the populations of the hour and key equal but for the detections the record lists as removed before the
        builder). A directory naming the present sha1 is checked too: the table identity is not taken from the directory's
        own provenance (DECISION-20261114-PR51-F3-POPULATION-CHECK-ON-EVERY-DIRECTORY; the carried-root rule,
        DECISION-20261114-PR47-CARRIED-ROOT-READERS-TAKE-TABLE-FROM-INDEX). No stored certificate is trusted;
      - anything else refuses: no provenance, a table that cannot be read, a directory that does not stand, and a MISSING
        directory: an LST of ``lsts`` whose run holds no catalog directory of a Stokes and key class (sb | wb) of which the
        present table has detections of that hour (judged for each Stokes whose present table was read).
    Returns ([(lst, reason)], {Stokes: {table sha1: [lsts]}}, {'present': {Stokes: path, sha1, sha256}, 'certified': [one
    dict per directory passed by the certificate: LST, key, record name/sha1/sha256, both tables' digests, detections]})."""
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    bad, by, now, certified = [], {}, {}, []
    for l in lsts:
        R = lst_run(l)
        dirs = sorted(d for d in glob.glob(os.path.join(R, 'source_catalogs_[IV]_[sw]b')) if os.path.isdir(d))
        if not dirs:
            continue
        for d in dirs:
            S, kind = os.path.basename(d).split('_')[2:4]
            p = os.path.join(d, BG.PROVENANCE)
            if not os.path.exists(p):
                bad.append((l, f'{os.path.basename(d)} has no {BG.PROVENANCE} (built without the design-B grouping)'))
                continue
            try:
                with open(p) as f:
                    sha = json.load(f)['table_sha1']
            except (OSError, ValueError, KeyError) as e:
                bad.append((l, f'{os.path.basename(d)}/{BG.PROVENANCE} unreadable ({e})'))
                continue
            by.setdefault(S, {}).setdefault(sha, set()).add(l)
            if S not in now:
                try:
                    now[S] = present(S)
                except (GS.StageRefusal, DB.DeltaRefusal, OSError, ValueError, KeyError, csv.Error) as e:
                    now[S] = None
                    bad.append(('*', f'Stokes {S}: the present grouping table cannot be read ({str(e)[:300]})'))
            if now[S] is None:
                continue
            table, g = now[S]
            try:                # EVERY directory, also one naming the present sha1 (its own provenance is not the pass's
                #                 index: DECISION-20261114-PR51-F3-POPULATION-CHECK-ON-EVERY-DIRECTORY)
                st = DB.standing(d, g, table, l, f'{S}_{kind}')
            except (DB.DeltaRefusal, ValueError, KeyError, TypeError) as e:     # a malformed record: a refusal, not a crash
                st = dict(ok=False, why=f'its record could not be certified ({type(e).__name__}: {str(e)[:200]})')
            if st['ok'] is True:
                certified.append(dict(lst=l, key=st['key'], record=st['record'], record_sha1=st['record_sha1'],
                                      record_sha256=st['record_sha256'], table_from=st['table_from'], table_to=st['table_to'],
                                      detections=st['record_detections']))
            else:
                fix = ('make this hour\'s catalog view again in a night pass (catalog --tier sublst; its delta builds), or '
                       'build this LST again from stage build' if st.get('record') == DB.VIEW_ROWS else
                       'build this LST again from stage build')
                named = ('names the present grouping table' if sha == g[2] else
                         f'names the grouping table {sha[:12]}, the present table is')
                bad.append((l, f'{os.path.basename(d)} {named} {g[2][:12]} ({table}), and the directory does not stand under '
                               f'it: {st["why"]} - {fix} (the cumulative joins LST runs by identity name)'))
    for S, v in now.items():            # a key of an hour the present table holds detections of must have its directory
        if not v:
            continue
        cls = {k: DB.key_class(k) for k in ('sb', 'wb')}
        held = {(r.get('lst'), k) for r in v[1][0].values() if r.get('stokes') == S
                for k in ('sb', 'wb') if cls[k](r.get('band') or '')}
        for l in lsts:
            for k in ('sb', 'wb'):
                d = os.path.join(lst_run(l), f'source_catalogs_{S}_{k}')
                if (l, k) in held and not os.path.isdir(d):
                    bad.append((l, f'{os.path.basename(d)} is missing: the present grouping table {v[1][2][:12]} holds '
                                   f'detections of {l} Stokes {S} {k} - build this LST again'))
    return (bad, {S: {sha: sorted(ls) for sha, ls in v.items()} for S, v in by.items()},
            dict(present={S: dict(path=os.path.abspath(v[0]), sha1=v[1][2], sha256=v[1][3]) for S, v in now.items() if v},
                 certified=certified))


def figure_key(loc_row, off_rows):
    """md5 of the identity's localization rows (sublst_cumulative.sh:44, verbatim expression)."""
    return hashlib.md5(repr((sorted(loc_row.items()), sorted(sorted(o.items()) for o in off_rows))).encode()).hexdigest()


def figures(B, served, unit=None, log=None, env=None):
    """Port of the PYF heredoc (sublst_cumulative.sh:36-61); env: extra variables of the figure script (the cross-Stokes
    link's P3_LOC_LINKS: the figure localizes again, as the table did). Returns (n multi, n linked, n drawn, [failures])."""
    S = _CFG().serve
    F, P = f'{B}/localization_figs', f'{served}/localization_figs'
    os.makedirs(F, exist_ok=True)
    loc = {r['identity_id']: r for r in csv.DictReader(open(f'{B}/source_catalogs/localizations.csv'))}
    off = collections.defaultdict(list)
    for r in csv.DictReader(open(f'{B}/source_catalogs/localization_offsets.csv')):
        off[r['identity_id']].append(r)
    multi = sorted(i for i, r in loc.items() if int(r['n_det']) > 1)
    key = {i: figure_key(loc[i], off[i]) for i in multi}
    todo, linked = [], 0
    for i in multi:
        old, ok = f'{P}/{i}.png', f'{P}/{i}.key'
        if os.path.exists(old) and os.path.exists(ok) and open(ok).read().strip() == key[i]:
            try:
                os.link(old, f'{F}/{i}.png')
            except OSError:
                shutil.copy2(old, f'{F}/{i}.png')     # parity --out on another file system: same bytes
            open(f'{F}/{i}.key', 'w').write(key[i])
            linked += 1
        else:
            todo.append(i)
    env = dict({'P3_LOC_CATS': S.SUBLST_LOC_ENV['P3_LOC_CATS']}, **(env or {}))

    def draw(i):
        res = scripts.run('astrometry_panel', [i, f'{F}/{i}.png', B], env=env, timeout=S.SUBLST_FIG_TIMEOUT_S,
                          refusal_codes=())
        if res.rc == 0 and os.path.exists(f'{F}/{i}.png'):
            open(f'{F}/{i}.key', 'w').write(key[i])
            return None
        return f'{i}: {scripts.last_line(res.tail)}'
    with ThreadPoolExecutor(S.SUBLST_FIG_THREADS) as ex:
        bad = [e for e in ex.map(draw, todo) if e]
    return len(multi), linked, len(todo) - len(bad), bad


MASTER_GROUPING = '.master_grouping'      # B + this: the design-B grouping of B's detections (production's grouping only)


def served_identity_splits(B, stokes, gid):
    """The outcome of R-GREGG-20261117-TENMIN-MASTER-IDENTITY-BEFORE-RELEASE1 on a cumulative build B, read-only (the union-find
    of production's sublst_master_identity.py, exopipe_ops fa669f0): the served identities of Stokes ``stokes`` (the
    identity_id of every survivors row of source_catalogs_<S>_sb / _wb, as production's script reads them), linked through the
    design-B identity (``gid``: cand_id -> identity_id) of each served member detection (a members row whose (source_id, band)
    has a survivors row). Returns dict(splits=[sorted served identities of one component, for every component of two or more
    - each is one source shown under several identities], members=n served member detections, unlinked=[cand_ids not in
    gid], twice=[(source_id, band) under two identities], blank=[(source_id, band) of survivors rows without an identity_id:
    production's script keys every row by identity_id, so the gate refuses such a row rather than key it by its J-name],
    identities=n served identities)."""
    surv, twice, blank = {}, [], []
    for t in ('sb', 'wb'):
        for p in sorted(glob.glob(os.path.join(B, f'source_catalogs_{stokes}_{t}', '*_sources_survivors.csv'))):
            with open(p, newline='') as f:
                for r in csv.DictReader(f):
                    k, i = (r['source_id'], r['band']), (r.get('identity_id') or '').strip()
                    if not i:
                        blank.append(k)
                        continue
                    if k in surv and surv[k] != i:
                        twice.append(k)
                    surv[k] = i
    parent = {i: i for i in set(surv.values())}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first, members, unlinked = {}, 0, []
    for t in ('sb', 'wb'):
        for p in sorted(glob.glob(os.path.join(B, f'source_catalogs_{stokes}_{t}', '*_source_members.csv'))):
            with open(p, newline='') as f:
                for r in csv.DictReader(f):
                    k = (r['source_id'], r['band'])
                    if k not in surv:
                        continue                  # a member of a source that did not survive: not served
                    members += 1
                    b = gid.get(r['cand_id'])
                    if b is None:
                        unlinked.append(r['cand_id'])
                        continue
                    if b in first:
                        a, c = find(first[b]), find(surv[k])
                        if a != c:
                            parent[c] = a
                    else:
                        first[b] = surv[k]
    comp = collections.defaultdict(list)
    for i in parent:
        comp[find(i)].append(i)
    return dict(splits=sorted(sorted(m) for m in comp.values() if len(m) > 1), members=members, unlinked=unlinked,
                twice=sorted(set(twice)), blank=sorted(set(blank)), identities=len(parent))


def _served_stokes(B):
    return [S for S in ('I', 'V') if any(os.path.isdir(os.path.join(B, f'source_catalogs_{S}_{t}')) for t in ('sb', 'wb'))]


def batch_grouping(B, G, label, u=None):
    """Design B's grouping (identity level; lib/catalog/grouping.group_catalog, batch: every ID new) of exactly the detections
    of the merged build B (B/master_catalog.csv + B/pertie_detections.csv), each Stokes into G/grouping_<S>/ with its
    content tests (tests_grouping.failures) - the input production's master identity reads (sublst_cumulative.sh:105: 'the
    design-B grouping (exopipe.phase3 catalog --tier sublst --stages group) of the published LST runs', run on exactly the
    build's detections, its test M1). Run under production's grouping too (the parity file), whose catalog step has no group
    stage: the mode is design B's by construction. A Stokes without detections gets a header-only table. Raises
    grouping_stage.StageRefusal. Each table with detections is recorded on ``u`` (class grouping_table: its content test).
    Returns {Stokes: (detections.csv path, counts)}."""
    from exopipe.phase3.lib.catalog import grouping as GR
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import tests_grouping as TG
    m = GS.Mode('design-b', 'one-rule', 'multiples-level')      # design B's own values (recorded in summary.json only)
    mc, pt = os.path.join(B, 'master_catalog.csv'), os.path.join(B, 'pertie_detections.csv')
    if os.path.exists(G):
        shutil.rmtree(G)
    out = {}
    for S in ('I', 'V'):
        d = GS.group_dir(G, S)
        if not GS.stokes_rows(mc, S):
            os.makedirs(d, exist_ok=True)
            out[S] = (GS._write_csv(os.path.join(d, GS.DETECTIONS), GS.DET_COLS, []), dict(detections=0, identities=0))
            continue
        try:
            det = GS.load_det('10min', S, mc, pt)
            st = GR.GroupingState.load(G, '10min', S, new=True)
            res = GR.group_catalog(det, '10min', S, state=st, run_label=label, mode='batch')
        except GR.GroupingRefused as e:
            raise GS.StageRefusal(f'{S}: {e}') from None
        paths, summ = GS.write_products(det, res, '10min', S, G, dict(master_catalog=mc, pertie=pt), m, d=d)
        paths['state_next'] = res.state.save(os.path.join(d, 'state_next'))
        bad = TG.failures(paths, tier='10min', stokes=S, input=mc)
        if bad:
            raise GS.StageRefusal(f'{S}: the grouping of the build failed its content tests: ' + '; '.join(bad[:6]))
        out[S] = (paths['detections'], summ['counts'])
        if u is not None:
            u.add_output(paths['detections'], 'grouping_table', tier='10min', stokes=S, input=mc)
    return out


def stokes_link_stage(B, u):
    """G30, the cross-Stokes link of the build (lib/catalog/stokes_link.py; R-GREGG-20261124-CROSS-STOKES-LINK-TEST-APPROVED):
    under design B with both Stokes served, the link the grouping stage computed from the very tables G8 read (their sha1) is
    copied into B/stokes_link/ - the build's own copy, which its localization and figures (P3_LOC_LINKS) and its pages (the
    link at the top of each source page, lib/serve/stokes_banner.py) read. A missing or stale link REFUSES. Returns the
    localization's extra environment ({} under production's grouping or with one Stokes served)."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import stokes_link as SL
    present = u.meta.get('grouping_present') or {}
    if not GS.mode().design_b or not {'I', 'V'} <= set(_served_stokes(B)):
        u.meta['stokes_link'] = None
        return {}
    if not {'I', 'V'} <= set(present):
        u.refuse(f'G30 cross-Stokes link: both Stokes are served but G8 read the grouping of {sorted(present)} only')
    out = {os.path.dirname(os.path.dirname(present[S]['path'])) for S in ('I', 'V')}
    if len(out) != 1:
        u.refuse(f'G30 cross-Stokes link: the I and V grouping tables are in two directories {sorted(out)}')
    out = out.pop()
    try:
        p = SL.publish(out, B, {S: present[S]['sha1'] for S in ('I', 'V')})
    except SL.LinkRefused as e:
        u.refuse(f'G30 cross-Stokes link: {e}')
    u.add_output(p, 'stokes_link')
    audit_note.copy_table(out, B, u)                       # the verdicts an audit of the grouping changed, for its pages
    counts = SL.read_summary(os.path.dirname(p))['counts']
    u.meta['stokes_link'] = counts
    u.note(f"G30 cross-Stokes link: {counts['linked_pairs']} linked I/V pairs, {counts['ambiguous_components']} ambiguous "
           f"components; the localization merges on it")
    return {SL.LOC_ENV: p}


def master_identity(plan, B, u):
    """G13, the master identity of the 10-minute cumulative (R-GREGG-20261117-TENMIN-MASTER-IDENTITY-BEFORE-RELEASE1, Gregg
    2026-11-17: "Why can't you just merge identities into a new Master identity that supersedes the older ones?"; the cross-LST
    half of R-CROSS-TIER-SINGLE-IDENTITY of 2026-09-05). Production (exopipe_ops fa669f0) runs sublst_master_identity.py right
    after the merge, REQUIRED (sublst_cumulative.sh:102-108).
      production's grouping (catalog_grouping.GROUPING 'production', the parity file): the LST runs are grouped per LST and
        joined by J-name; batch_grouping of B into B.master_grouping, then sublst_master_identity.py B B.master_grouping (its
        tests M1-M4; it rewrites only the identity fields of B's catalogs and pages_input; record
        B/source_catalogs/master_identity_<S>.csv + master_identity_summary.txt).
      design B (the default): every LST build stands on ONE grouping table (G8, grouping_mix), whose identities span the LSTs,
        so the merge already holds one identity per design-B identity: nothing is rewritten.
    Then, in both, the outcome on B (served_identity_splits against the grouping used) REFUSES on any split identity, any
    served member detection the grouping does not hold, or a (source_id, band) under two identities."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    gid = {}
    if GS.mode().design_b:
        present = u.meta.get('grouping_present') or {}
        for S in _served_stokes(B):
            if S not in present:
                u.refuse(f'G13 master identity: Stokes {S} is served but no present design-B grouping table was read (G8)')
            try:
                rows, _mg, sha1, _sha256 = DB.read_grouping(present[S]['path'])
            except (DB.DeltaRefusal, OSError, KeyError, csv.Error) as e:
                u.refuse(f'G13 master identity: the present grouping table of {S} cannot be read ({str(e)[:300]})')
            if sha1 != present[S]['sha1']:
                u.refuse(f'G13 master identity: {present[S]["path"]} changed since G8 read it (sha1 {sha1[:12]} vs '
                         f'{present[S]["sha1"][:12]})')
            gid[S] = {c: r['identity_id'] for c, r in rows.items() if r.get('stokes', S) == S}
        u.meta['master_identity'] = dict(how='design B: one grouping table across the LST builds (G8); nothing rewritten')
    else:
        G = B + MASTER_GROUPING
        try:
            tabs = batch_grouping(B, G, f'{plan.run_name}.master_grouping', u)
        except GS.StageRefusal as e:
            u.refuse(f'G13 master identity: the design-B grouping of the build refused: {str(e)[:1200]}')
        # its own log, fresh with G (batch_grouping removed G): the M-lines and the OK line are read from the log's tail, so a
        # log other runs append to (production's sublst_cumulative.log) could hand this run another run's lines
        res = scripts.run('sublst_master_identity', [B, G], log=os.path.join(G, 'master_identity.log'), unit=u)
        if not res.ok:
            tests = [ln.strip() for ln in (res.tail or '').splitlines() if ln.strip()[:2] in ('M1', 'M2', 'M3', 'M4')]
            u.refuse(f'G13 master identity: sublst_master_identity.py refused (exit {res.rc}; nothing rewritten): '
                     + ('; '.join(tests[:6]) or res.reason or scripts.last_line(res.tail)))
        ok = [ln for ln in (res.tail or '').splitlines() if ln.startswith('MASTER-IDENTITY OK')]
        if not ok:
            u.refuse('G13 master identity: sublst_master_identity.py ended without its MASTER-IDENTITY OK line: '
                     + scripts.last_line(res.tail))
        u.note(ok[-1][:600])
        u.meta['master_identity'] = dict(how='production grouping: sublst_master_identity.py on the design-B grouping of B',
                                         grouping=G, counts={S: c for S, (_p, c) in tabs.items()})
        for S in ('I', 'V'):
            rec = os.path.join(B, 'source_catalogs', f'master_identity_{S}.csv')
            if not os.path.exists(rec):          # the script writes one per Stokes after its OK, header-only when nothing merges
                u.refuse(f'G13 master identity: sublst_master_identity.py printed its OK line but wrote no {rec}')
            u.add_output(rec, 'master_identity_record', tier='sublst', stokes=S, grouping=G)
            with open(tabs[S][0], newline='') as f:
                gid[S] = {r['cand_id']: r['identity_id'] for r in csv.DictReader(f)}
    outcome = {}
    for S in _served_stokes(B):
        r = served_identity_splits(B, S, gid.get(S, {}))
        outcome[S] = dict(identities=r['identities'], members=r['members'], splits=len(r['splits']),
                          unlinked=len(r['unlinked']), twice=len(r['twice']), blank=len(r['blank']))
        why = ([f'{len(r["splits"])} sets of served identities that hold detections of one design-B identity, so one source '
                f'is served under several identities (e.g. {r["splits"][:3]})'] if r['splits'] else []) + \
              ([f'{len(r["unlinked"])} of {r["members"]} served member detections are not in the grouping (e.g. '
                f'{r["unlinked"][:3]})'] if r['unlinked'] else []) + \
              ([f'{len(r["twice"])} (source_id, band) keys under two identities (e.g. {r["twice"][:3]})'] if r['twice'] else []) + \
              ([f'{len(r["blank"])} survivors rows without an identity_id (e.g. {r["blank"][:3]})'] if r['blank'] else [])
        if why:
            u.meta['master_identity']['outcome'] = outcome
            u.refuse(f'G13 master identity, Stokes {S}: ' + '; '.join(why) + ' - the served cumulative stays as it is')
        u.check(f'G13_master_identity_{S}', True, value=outcome[S],
                detail='every design-B identity is one served identity; every served member detection is in the grouping')
    u.meta['master_identity']['outcome'] = outcome
    u.note('master identity: ' + '; '.join(f'{S} {o["identities"]} served identities, {o["members"]} member detections, '
                                           f'0 split' for S, o in outcome.items()))


def omission_table(plan, u):
    """The deep-omission decision table of the build's LSTs (sublst_cumulative.sh:37-46: written outside the build, which the
    merge wipes; the window rms cached beside it - in a parity run production's cache is read as a seed, never written).
    Recorded as an input and as an output of class omission_decisions; G6 of the stage applies. Returns its path."""
    from exopipe.phase3.lib.catalog import deep_omission
    dod = os.path.join(os.path.dirname(plan.U), 'deep_omission')
    os.makedirs(dod, exist_ok=True)
    table = os.path.join(dod, f'deep_omission_{common.stamp()}Z.csv')
    cache = os.path.join(dod, 'cache')
    seed = _CFG().catalog_omission.TENMIN_RMS_CACHE_SEED
    seed = None if (not seed or os.path.realpath(seed) == os.path.realpath(cache)) else seed
    rows, recs = deep_omission.tenmin_table(list(plan.lsts), table, cache_dir=cache, seed_dir=seed)
    # WAVE2 G6: catalog_omission.ABSENT_WITH_SERVED 'refuse' (ruled R-REFACTOR-20261104-ABSENT-WITH-SERVED-REFUSE) refuses the whole
    # build on a served detection in an ABSENT key; production proceeds - a parity build passes parity/production_20261013.cfg
    # ('production': kept and counted). 0 on the 24 served LSTs (Q review F5).
    deep_omission.absent_gate(rows, deep_omission.tenmin_served_of(recs))
    u.add_input(table)
    u.add_output(table, 'omission_decisions', tier='sublst')
    om = deep_omission.omitted_keys(rows)
    u.note(f'deep-omission decision table {table}: {len(rows)} decisions, {len(om)} (LST, band, night, Stokes) omitted; '
           f'window rms {dict(recs.n)}')
    return table


def grouping_omission_table(plan, u, gdir=None):
    """Design B: the deep-omission decision table the cumulative merge's drop applies is THE table the tier-wide 10-minute
    grouping recorded (grouping_stage.grouping_omission: the one table of both Stokes, its path and sha256 and those of its
    coverage record, unchanged since - read once), never one computed again here: the merge drops the OMIT cells the
    grouping and the LST builds dropped, and production's order holds (sublst_cumulative.sh:99-107: one table, then the drop,
    then the master identity). G6c REFUSES: no such table, Stokes groupings on two tables, a table or coverage record changed
    since the grouping, or a detection of the LST runs the merge reads (master_catalog.csv, pertie_detections.csv) in a cell
    the table does not decide (all cells named). G6 (absent_gate) applies to the runs' served counts. Returns the Omission;
    check_merge_omission binds the merge's own copy after it."""
    from exopipe.phase3.lib.catalog import deep_omission
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    gdir = gdir or GS.sublst_dir(_CFG())
    try:
        om = GS.grouping_omission(gdir)
    except GS.StageRefusal as e:
        u.refuse(f'G6c the cumulative drops by the grouping\'s deep-omission decision table: {e}')
    unc, bad = set(), []
    for l in plan.lsts:
        for f in ('master_catalog.csv', 'pertie_detections.csv'):
            p = os.path.join(lst_run(l), f)
            with open(p, newline='') as fh:
                for r in csv.DictReader(fh):
                    try:
                        om.omitted(r.get('cand_id'), r.get('stokes'), l)
                    except GS._bg().Uncovered as e:
                        unc.add(e.cell)
                    except GS._bg().Refused as e:
                        bad.append(str(e))
                        break
    if bad:
        u.refuse(f'G6c {bad[0]}')
    if unc:
        u.refuse(f'G6c {om.uncovered(unc, "the LST runs the cumulative merges")}')
    deep_omission.absent_gate(om.rows, deep_omission.tenmin_served_of(deep_omission.TenminRecords(deep_omission.Reader())))
    for p in om.files():                                 # the table, its coverage record, its below-floor list if it has one
        u.add_input(p)
    u.meta['grouping_omission'] = dict(om.ref(), grouping_dir=gdir)
    u.note(f'deep-omission decision table of the grouping {om.path} (sha256 {om.sha256[:16]}): {om.decisions} decisions, '
           f'{len(om.keys)} (LST, band, night, Stokes) omitted; every detection of the {len(plan.lsts)} LST runs in one of its '
           f'{len(om.cells)} cells')
    return om


def tenmin_merge_gates(lsts):
    """G12, THE MERGE'S RE-JUDGING GATES: {LST: (gate in beams, the drop's environment, the rule)} - deep_omission.
    tenmin_size_gate of each LST of the merge (search_sublst.SIZE_RULE_BY_LST; an LST it does not name refuses there)."""
    from exopipe.phase3.lib.catalog import deep_omission as _DO
    return {L: _DO.tenmin_size_gate(L) for L in lsts}


def rejudge_runner():
    """The runner that merges LSTs of two size rules with each LST's own re-judging gate (self-contained: loaded by path in
    the child, whose `exopipe` can be production's; Gregg 2026-12-19, R-GREGG-20261219-CUMULATIVE-DROP-PER-LST-SIZE-RULE-
    APPROVED)."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'catalog', 'wraps',
                        'sublst_rejudge_per_lst.py')


def merge_call(lsts, table, floor=None):
    """(runner or None, environment, record) of the merge (production's sublst_cumulative.py, in place) for the LSTs
    ``lsts`` and the deep-omission decision table ``table``. The drop's re-judging takes each LST's gate
    (tenmin_merge_gates). LSTs of ONE rule: production's script itself, with that rule's environment (P3_SIZE_GATE_7_8 =
    inf under 'envelope'; nothing set, the drop's 1.7, under 'production'). LSTs of TWO rules: the runner rejudge_runner(),
    which runs the same script with each LST's gate (EXOPIPE3_SUBLST_REJUDGE_GATES, {LST: beams}) and no P3_SIZE_GATE_7_8.
    ``floor`` (the grouping's Omission): when its table has a below-floor list, the runner in either case, with the list and
    its sha256 (EXOPIPE3_SUBLST_FLOOR_LIST, _SHA256) - it leaves the listed detections out.
    The record: {'rule', 'gate_beams', 'env'} for one rule; {'rule': 'per LST', 'gate_beams': 'per LST', 'lst_rules',
    'lst_gate_beams', 'runner'} for the runner (deep_omission.PER_LST, as the stage's prediction records two rules), and
    'floor_list' (path, sha256, rows) with a list."""
    from exopipe.phase3.lib.catalog import deep_omission as _DO
    gates = tenmin_merge_gates(lsts)
    listed = floor is not None and bool(floor.floor_sha256)
    if not listed and len({(str(g[0]), json.dumps(g[1], sort_keys=True), g[2]) for g in gates.values()}) == 1:
        g78, g_env, g_rule = next(iter(gates.values()))     # the build refuses an empty merge before (NoInput)
        return None, dict(g_env, SUBLST_DEEP_OMISSION=table), dict(rule=g_rule, gate_beams=str(g78), env=g_env)
    per = {L: str(g[0]) for L, g in gates.items()}
    env = {'SUBLST_DEEP_OMISSION': table, 'EXOPIPE3_SUBLST_REJUDGE_GATES': json.dumps(per, sort_keys=True)}
    rec = dict(rule=_DO.PER_LST, gate_beams=_DO.PER_LST, lst_rules={L: g[2] for L, g in gates.items()},
               lst_gate_beams=per, runner=os.path.basename(rejudge_runner()))
    if listed:
        env.update(EXOPIPE3_SUBLST_FLOOR_LIST=floor.floor_path, EXOPIPE3_SUBLST_FLOOR_SHA256=floor.floor_sha256)
        rec['floor_list'] = dict(path=floor.floor_path, sha256=floor.floor_sha256, rows=len(floor.floor))
    return rejudge_runner(), env, rec


def check_merge_omission(B, om, u):
    """G6c after the merge: production's drop names the table it loaded (deep_omission_summary.txt 'decision table: <path>',
    sublst_deep_omission_drop.finish) and copies it into the build (deep_omission.csv): the path must be the grouping's
    table and the copy, and the table now, must have its recorded sha256 - else the merge dropped by another table: REFUSES.
    The same of its below-floor list (deep_omission_floor.csv in the build): the grouping's list, unchanged, when it has one,
    none when it has none; and no table of the build names a listed detection (listed_left)."""
    with open(os.path.join(B, 'deep_omission_summary.txt')) as f:
        lines = f.read().splitlines()
    named = [x[len('decision table: '):].rsplit(';', 1)[0] for x in lines if x.startswith('decision table: ')]
    if [os.path.abspath(x) for x in named] != [om.path]:
        u.refuse(f'G6c the merge\'s deep-omission drop names the decision table(s) {named}, not the grouping\'s {om.path}')
    for p in (os.path.join(B, 'deep_omission.csv'), om.path):
        with open(p, 'rb') as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        if sha != om.sha256:
            u.refuse(f'G6c the merge\'s deep-omission drop read another table: {p} has sha256 {sha[:12]}, the grouping recorded '
                     f'{om.sha256[:12]} ({om.path})')
    u.meta['merge_omission'] = dict(path=om.path, sha256=om.sha256, copy=os.path.join(B, 'deep_omission.csv'))
    mine = os.path.join(B, FLOOR_COPY)
    if not om.floor_sha256:
        if os.path.lexists(mine):
            u.refuse(f'G6c {mine} exists though the grouping\'s table {om.path} has no below-floor list')
        return
    for p in (mine, om.floor_path):
        try:
            with open(p, 'rb') as f:
                sha = hashlib.sha256(f.read()).hexdigest()
        except FileNotFoundError:
            u.refuse(f'G6c the below-floor list {p} is missing (the grouping recorded {om.floor_path}, {om.floor_sha256[:12]})')
        if sha != om.floor_sha256:
            u.refuse(f'G6c the below-floor list {p} has sha256 {sha[:12]}, the grouping recorded {om.floor_sha256[:12]}')
    left = listed_left(B, om.floor)
    if left:
        u.refuse(f'G6c detections below the elevation floor are left in the merged build: '
                 + '; '.join(f'{p} {len(c)} ({", ".join(c[:3])})' for p, c in sorted(left.items())[:6]))
    u.meta['merge_omission']['floor_list'] = dict(path=om.floor_path, sha256=om.floor_sha256, copy=mine, rows=len(om.floor))
    u.note(f'elevation floor: {len(om.floor)} detection(s) of the grouping\'s below-floor list, none in a table of the build')


def recount(B, u):
    """THE COUNTS OF A MERGED SOURCE. The merge keeps one survivors row per (source_id, band), that of the LST run with the
    largest |best S/N|, with that LST's n_det and lst_cells, and one pages_input row per LST run; the members files hold every
    detection. A source with detections in several LSTs so carried one LST's count: with one detection there it was sectioned
    as a single and left off the multiples page (19 Stokes I names of the version served on 2026-12-25). Gregg 2026-09-05:
    "multi-epoch just means multiple detections along the time axis - adjacent LST blocks or different nights and everything
    in between". Here n_det and lst_cells of the survivors rows become those of the merged members (one per cand_id); n_det of
    the pages_input rows, which decides the section (production's test D4 of the served pages reads it too), becomes the number
    of their 10-minute windows: two fits in one image are two detections and one window. A file without a difference is not
    written. The row's other values stay that LST's. Refuses a survivor without a member. Not in a parity build (production's
    merge as it is). Returns {file: rows changed}."""
    done = {}
    for K in _CFG().serve.SUBLST_INDEX_TIERS:
        d, mem = f'{B}/source_catalogs_{K}', collections.defaultdict(set)
        for p in glob.glob(f'{d}/*_source_members.csv'):
            with open(p, newline='') as f:
                for r in csv.DictReader(f):
                    mem[(r['source_id'], r['band'])].add(r['cand_id'])
        files = [(p, 'source_id', True) for p in sorted(glob.glob(f'{d}/*_sources_survivors.csv'))]
        for p, name, cells in files + [(f'{B}/source_catalogs/pages_input_{K}.csv', '_sid', False)]:
            if not os.path.exists(p) or not os.path.getsize(p):
                continue
            with open(p, newline='') as f:
                rd = csv.DictReader(f)
                rows, cols, n = list(rd), rd.fieldnames, 0
            for r in rows:
                m = mem.get((r[name], r['band']))
                if not m:
                    u.refuse(f'recount: {r[name]} ({r["band"]}) of {os.path.relpath(p, B)} has no member detection')
                new = {'n_det': str(len(m if cells else {queues.window_of(c) for c in m}))}
                if cells:
                    new['lst_cells'] = '+'.join(sorted({c.split('_')[1] for c in m}))
                if any(r[k] != v for k, v in new.items()):
                    r.update(new)
                    n += 1
            if n:
                with placement.atomic(p) as tmp, open(tmp, 'w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=cols)
                    w.writeheader()
                    w.writerows(rows)
                done[os.path.relpath(p, B)] = n
    u.meta['recount'] = done
    u.note(f'counts of the merged sources: n_det or lst_cells of {sum(done.values())} row(s) of {len(done)} file(s) were one '
           f'LST\'s and are now those of all their detections')
    return done


FLOOR_COPY = 'deep_omission_floor.csv'                    # wraps/sublst_rejudge_per_lst.FLOOR_COPY: the list in the build
DETECTION_IDS = ('cand_id', 'member_cand_id', 'best_cand_id')


def listed_left(B, listed):
    """{table (relative to B): [cand_id]} of the tables of the build ``B`` (its own and its source_catalogs*' .csv files, the
    drop's own records deep_omission*.csv aside) that name a detection of ``listed``."""
    out = {}
    for p in sorted(glob.glob(os.path.join(B, '*.csv')) + glob.glob(os.path.join(B, 'source_catalogs*', '*.csv'))):
        if os.path.basename(p).startswith('deep_omission'):
            continue
        with open(p, newline='') as f:
            rd = csv.DictReader(f)
            cols = [c for c in DETECTION_IDS if c in (rd.fieldnames or ())]
            hit = sorted({r[c] for r in rd for c in cols if r[c] in listed}) if cols else []
        if hit:
            out[os.path.relpath(p, B)] = hit
    return out


LEFT_OUT = 'nights_left_out.csv'                          # in the build: the detections of the nights the switch left out
LEFT_COLS = ('lst', 'night', 'directory', 'cand_id', 'band', 'stokes')


def record_nights_left_out(B, u, gdir=None):
    """G35 THE NIGHTS THE 10-MINUTE SWITCH LEFT OUT of the grouping (grouping_stage.nights_left_out) are absent from the build
    ``B``: a row of its master_catalog.csv of such an (LST, night) REFUSES. Their detections - one row each of
    <B>/nights_left_out.csv, or one row without a cand_id for a night without any - are what the served-removals gate names
    as absent (tenmin_removals.describe_left_out). Nothing without such a night. Returns the number of rows written."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    nights = {(L, os.path.basename(D)): D for L, D in GS.nights_left_out(gdir or GS.sublst_dir())}
    if not nights:
        return 0
    with open(os.path.join(B, 'master_catalog.csv'), newline='') as f:
        here = sorted(r['cand_id'] for r in csv.DictReader(f) if (r['lst'], r['date'][:10]) in nights)
    if here:
        u.refuse(f'G35 {len(here)} detection(s) of the build are of a night the 10-minute switch left out of the grouping '
                 f'({", ".join(f"{L} {n}" for L, n in sorted(nights))}): {", ".join(here[:6])}')
    rows = []
    for (L, n), D in sorted(nights.items()):
        with open(os.path.join(D, 'master_catalog.csv'), newline='') as f:
            mine = [dict(lst=L, night=n, directory=D, cand_id=r['cand_id'], band=r['band'], stokes=r['stokes'])
                    for r in csv.DictReader(f)]
        rows += sorted(mine, key=lambda r: r['cand_id']) or [dict(lst=L, night=n, directory=D, cand_id='', band='', stokes='')]
        u.add_input(os.path.join(D, 'master_catalog.csv'))
    with open(os.path.join(B, LEFT_OUT), 'w', newline='') as f:
        w = csv.DictWriter(f, LEFT_COLS)
        w.writeheader()
        w.writerows(rows)
    u.note('nights the 10-minute switch left out of the grouping, absent from the build: ' + ', '.join(
        f'{L} {n} ({sum(1 for r in rows if (r["lst"], r["night"]) == (L, n) and r["cand_id"])} detections)' for L, n in sorted(nights)))
    return len(rows)


def elevation_floor_check(B, u):
    """G34 THE ELEVATION FLOOR OF WHAT IS SERVED, judged again at the end of the build (Gregg 2026-12-19, R-GREGG-20261219-
    ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED: the exact elevation holds for served rows in every tier): when the build
    has a below-floor list, every row of its master_catalog.csv is at or above catalog_sublst.ELEV_FLOOR_DEG at its position and
    at its peak, at its window's own mid-time by the build's frame_times.csv (deep_omission.floor_list, the function that made
    the list; it REFUSES a row below or one it cannot judge), and every detection of the source tables is such a row. A build
    without a list - the grouping before the 10-minute switch - is not judged. Returns the record, or None."""
    if not os.path.isfile(os.path.join(B, FLOOR_COPY)):
        return None
    from exopipe.phase3.lib.catalog import deep_omission
    rec = deep_omission.floor_list([('the 10-minute cumulative', B, 'build')])[1]
    with open(os.path.join(B, 'master_catalog.csv'), newline='') as f:
        judged = {r['cand_id'] for r in csv.DictReader(f)}
    for p in sorted(glob.glob(os.path.join(B, 'source_catalogs*', '*_source_members.csv'))):
        with open(p, newline='') as f:
            out = sorted({r['cand_id'] for r in csv.DictReader(f)} - judged)
        if out:
            u.refuse(f'G34 {len(out)} member detection(s) of {os.path.relpath(p, B)} are not in the build\'s master_catalog.csv '
                     f'(e.g. {", ".join(out[:3])}): their elevation was not judged')
    u.meta['elevation_floor'] = dict(limit_deg=rec['limit_deg'], rows=rec['directories'][0]['rows'], below=0)
    u.note(f'elevation floor: {rec["directories"][0]["rows"]} rows judged at their window\'s mid-time, none below '
           f'{rec["limit_deg"]:g} deg')
    return rec


def pin_lsts(plan, u, stack):
    """G31 THE LST RUNS READ ARE PINNED (lib/serve/versions.py): the version each LST run names when the build starts is held
    (retention never deletes it under the merge) and stamped; the merge (production's sublst_cumulative.py, in place) reads the
    runs by their names, so after it the build refuses when any was switched meanwhile (versions.moved) - a placement during
    the build requested the one follow-up build that reads the new version (lib/serve/coalesce.py). Holds the versions until
    ``stack`` closes (the build stage's end); records {LST: version run read} as u.meta['lst_versions']. Returns the pins."""
    runs = {lst_run(l): l for l in plan.lsts}
    pins = stack.enter_context(versions.pinned(list(runs), note=f'serve --tier sublst build of {plan.run_name}'))
    u.meta['lst_versions'] = {runs[U]: d for U, (d, _s) in pins.items()}
    return pins


def remove_stale_build(B):
    """A build directory left by an earlier build removed before the merge (sublst_cumulative.sh's fresh build
    directory). G23 first, whether or not one is left: the merge and the build's scripts write B next (in place,
    unguarded), so B is removed or written only where the run may write."""
    versions._guard(B, 'the build directory')
    if os.path.isdir(B):
        shutil.rmtree(B)


def epoch_items(args):
    """The --epochs items of the serve, [(lst, night)] (none without --epochs)."""
    from exopipe.phase3.lib.pages import common as pages_common
    return pages_common.epochs_of(args)


def item_supersession(plan):
    """F2 of DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION for the per-hour chain's serve
    (`serve --tier sublst --epochs <item>`, key 'serve:sublst:epoch'), before G8: the night pass index of each --epochs
    item (incremental_sublst.night_dir, delta_build.INDEX) compared with the present 10-minute grouping as the pages of
    that night compare it (lib/pages/tier_sublst.supersession: read again under the items' lock while a grouping run
    replaces its tables; REFUSES when it cannot be read there). Returns (why, meta): ``why`` is the reason the build
    ends no-input - the index of every item that has one is superseded: a later item grouped again, and its pages and
    serve serve the present state - else None. An item whose catalog pass ended no-input has no index (its pages placed
    nothing) and is recorded as such; an item with neither an index nor that record REFUSES (G8s), as its pages do
    (P18). Nothing is compared, and the meta says why, without --epochs (the one-time serve, a serve of every LST) and
    in a follow-up build of the coalescing slot (made for the requests that arrived while the last build ran: it serves
    what is placed by then, whoever requested it, so a superseded item's request never drops a later item's)."""
    from types import SimpleNamespace
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import incremental_sublst as IS
    from exopipe.phase3.lib.pages import tier_sublst as PT
    items = list(getattr(plan, 'items', None) or [])
    if getattr(plan, 'follow_up', False):
        return None, dict(checked=False, why='a follow-up build of the coalescing slot: it serves what is placed by '
                                              'now')
    if not items:
        return None, dict(checked=False, why='no --epochs item: a serve of every LST, not of one night pass')
    res = []
    for lst, night in items:
        it = f'{lst}_{night}'
        nd = IS.night_dir(lst, night)
        ixp = os.path.join(nd, DB.INDEX)
        if not os.path.isfile(ixp):
            why = PT.catalog_no_input(nd, lst, night)
            if not why:
                raise Refusal(f'G8s {it}: {nd} holds no {DB.INDEX} and its catalog pass did not end no-input: the '
                              f'serve of a night is run after its catalog pass and pages - the served cumulative stays '
                              f'as it is')
            res.append(dict(item=it, index=None, superseded=False, detail=f'no index: the catalog pass ended no-input '
                                                                           f'({why})'))
            continue
        try:
            with open(ixp) as f:
                ix = json.load(f)
        except (OSError, ValueError) as e:
            raise Refusal(f'G8s {it}: {ixp} unreadable ({e}) - the served cumulative stays as it is') from None
        c = SimpleNamespace(index=dict(path=ixp, tables=ix.get('tables') or {}), superseded=None)
        try:
            w = PT.supersession(c, f'serve of {it} (before G8)')
        except Refusal as e:
            raise Refusal(f'G8s {it}: {e} - the served cumulative stays as it is') from None
        res.append(dict(item=it, index=ixp, superseded=bool(w), detail=w or 'at the present grouping'))
    meta = dict(checked=True, items=res)
    indexed = [r for r in res if r['index']]
    if indexed and all(r['superseded'] for r in indexed):
        return ('; '.join(f'{r["item"]}: {r["detail"]}' for r in indexed)
                + ' - nothing served by this item (the served cumulative stays as it is)'), meta
    return None, meta


def build_stage(run, plan):
    S = _CFG().serve
    B = build_dir(plan)
    with run.unit(f'sublst_{plan.run_name}_build', stage='build', tier='sublst', lsts=plan.lsts, parity=plan.parity) as u, \
            contextlib.ExitStack() as held:
        flow.excl_note(u, 'sublst')
        if not plan.lsts:
            raise NoInput('no LST run to merge (no Run_SLST<hh>B under the runs root, or --lsts empty)')
        why, u.meta['supersession'] = item_supersession(plan)      # F2, before G8 and before any reader hold
        if why:
            raise NoInput(why)
        pins = pin_lsts(plan, u, held)
        bad = generation_mix(plan.lsts)
        if bad:
            u.refuse('G8 sub-LST generation mix: ' + '; '.join(f'{l}: {why}' for l, why in bad)
                     + ' - re-catalogue those LSTs first; the served cumulative stays as it is')
        from exopipe.phase3.lib.catalog import grouping_stage as _GS
        if _GS.mode().design_b:           # WAVE2 GROUPING (item F.3): one grouping table across the LST builds (production: none)
            bad, tables, how = grouping_mix(plan.lsts)
            u.meta['grouping_tables'] = tables
            u.meta['grouping_present'] = how['present']
            u.meta['grouping_certified'] = how['certified']
            u.meta['grouping_refusals'] = [dict(lst=l, why=why) for l, why in bad]   # in full: the reason below is cut
            if how['certified']:
                u.note(f'G8 design-B grouping: {len(how["certified"])} catalog directory(ies) built under an earlier grouping '
                       f'table stand under the present one (certified here from their own records)')
            if bad:
                u.refuse('G8 design-B grouping mix: ' + '; '.join(f'{l}: {why}' for l, why in bad)[:1500]
                         + ' - the served cumulative stays as it is')
        for l in plan.lsts:
            for f in ('master_catalog.csv', 'pertie_detections.csv'):
                u.add_input(os.path.join(lst_run(l), f))
        log = os.path.join(scripts.ops_root(), 'sublst_cumulative.log') if not plan.parity else \
            os.path.join(plan.out, 'sublst', 'sublst_cumulative.log')
        # production's merge log is under paths.OPS_ROOT, never a production root of its own: while paths.PRODUCTION_WRITES
        # is False a production build appends to it only when the run's per-hour allowance key names it as an exact file
        # (paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES; R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED)
        if not plan.parity and not _CFG().run_writes_allowed(log):
            u.refuse(f'the merge log {log} is under paths.OPS_ROOT and paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES does not '
                     f'name it for {_CFG().allow_key!r} (refactor window) - the served cumulative stays as it is')
        om = grouping_omission_table(plan, u) if _GS.mode().design_b else None
        table = om.path if om is not None else omission_table(plan, u)
        remove_stale_build(B)
        # the drop's RE-JUDGING judges a partial survivor's remaining single with the builder's own 7-8 sigma gate under the
        # configured 10-minute size rule of its LST (deep_omission.tenmin_size_gate(lst): inf under 'envelope', the drop's
        # 1.7 under 'production'; LSTs of two rules through the per-LST runner, merge_call); the stage's prediction (catalog
        # --stages omit) uses the same value per LST
        from exopipe.phase3.lib.catalog import deep_omission as _DO
        _DO.tenmin_rule_check(list(plan.lsts))           # G12: each LST's search jobs under its configured size rule
        # G12: each LST's re-judging gate; the below-floor list of the grouping's table, when it has one
        runner, m_env, gate_rec = merge_call(plan.lsts, table, floor=om)
        u.meta['rejudge_size_gate'] = gate_rec
        if runner is None:
            u.note(f're-judging 7-8 sigma gate: {gate_rec["gate_beams"]} beams (size rule {gate_rec["rule"]!r}; merge '
                   f'environment {gate_rec["env"] or "none"})')
            res = scripts.run('sublst_cumulative', [B] + list(plan.lsts), env=m_env, log=log, unit=u)
        else:
            u.note(f're-judging 7-8 sigma gates per LST (the merge runs through {gate_rec["runner"]}): '
                   + ', '.join(f'{L} {gate_rec["lst_gate_beams"][L]} beams ({gate_rec["lst_rules"][L]})'
                               for L in plan.lsts))
            u.add_input(runner)
            res = scripts.run_through(runner, 'sublst_cumulative', [B] + list(plan.lsts), env=m_env, log=log, unit=u)
        if not res.ok:
            u.refuse(f'merge failed: {res.reason or scripts.last_line(res.tail)}')
        moved = versions.moved(pins)                     # the merge read each LST run by its name: one version of each?
        if moved:
            u.refuse(f'G31 LST runs placed during the build: {", ".join(moved)} switched to a new version while the merge read '
                     f'them - the build may mix two versions of an LST; the served cumulative stays as it is (the placement '
                     f'requested the follow-up build, lib/serve/coalesce.py)')
        for f in ('deep_omission.csv', 'deep_omission_dropped.csv', 'deep_omission_summary.txt'):
            if not os.path.exists(os.path.join(B, f)):
                u.refuse(f'the merge applied no deep omission: {B}/{f} not written (sublst_deep_omission_drop.finish)')
        if om is not None:
            check_merge_omission(B, om, u)
            record_nights_left_out(B, u)                 # G35
        if retired.applies(plan.parity):
            recount(B, u)
        u.note('deep omission: ' + open(os.path.join(B, 'deep_omission_summary.txt')).readline().strip())
        u.add_output(os.path.join(B, 'deep_omission_dropped.csv'), 'omission_record', tier='sublst',
                     decisions=os.path.join(B, 'deep_omission.csv'))
        master_identity(plan, B, u)                      # G13: right after the merge, before the combined positions
        links = stokes_link_stage(B, u)                  # G30: the cross-Stokes link the localization and the pages merge on
        # SPEED (design 2.3a stage 4): production's own row-index and shard switches - the same tables (serve.SUBLST_LOC_SPEED_ENV)
        env = dict(S.SUBLST_LOC_ENV, **dict(S.SUBLST_LOC_SPEED_ENV or {}), P3_TENMIN_PERTIE=f'{B}/pertie_detections.csv',
                   P3_LOC_OUT=f'{B}/source_catalogs', **links)
        u.meta['localization_speed_env'] = dict(S.SUBLST_LOC_SPEED_ENV or {})
        res = scripts.run('build_localizations', [B], env=env, log=log, unit=u)
        if not res.ok:
            u.refuse(f'G9 localizations failed: {res.reason or scripts.last_line(res.tail)}')
        n, linked, drawn, failed = figures(B, plan.U_src if plan.parity else plan.U, unit=u, log=log, env=links)
        u.note(f'localization figures: {n} multi-detection identities, {linked} carried unchanged, {drawn} drawn, '
               f'{len(failed)} failed')
        if failed:
            u.refuse(f'G9 localization figures: {len(failed)} failed, e.g. {failed[:3]}')
        for K in S.SUBLST_INDEX_TIERS:
            pin = f'{B}/source_catalogs/pages_input_{K}.csv'
            nonempty = os.path.exists(pin) and os.path.getsize(pin) > 0 and sum(1 for _ in open(pin)) > 1
            if not nonempty and K.endswith('_wb'):
                continue
            res = scripts.run('pages_index', [B, K], log=log, unit=u, refusal_codes=(1, 2))
            if not res.ok:
                u.refuse(f'G10 pages index {K}: {res.reason or scripts.last_line(res.tail)}')
        # THE FLOOR RECORD of the cumulative (lib/catalog/floor_record.py): <B>/_records/floor.json, per LST the floor record
        # of the version the merge read (pinned, G31) - 'unrecorded' with the reason for an LST run without one, never a
        # refusal - and the sha256 of B's master_catalog.csv
        from exopipe.phase3.lib.catalog import floor_record
        frec = floor_record.cumulative_record(B, {l: (lst_run(l), pins[lst_run(l)][0]) for l in plan.lsts})
        u.meta['floor_record'] = dict(path=floor_record.write(B, frec), lsts={
            l: (e['elev_function'], e['elev_epoch'], e['reason']) for l, e in frec['lsts'].items()})
        n_un = sum(e['elev_function'] == floor_record.UNRECORDED for e in frec['lsts'].values())
        u.note(f'floor record: {len(frec["lsts"]) - n_un} LST(s) recorded, {n_un} unrecorded')
        u.add_output(B, 'sublst_cumulative', with_served_tests=False, recounted=retired.applies(plan.parity))
    return u


def views_stage(run, plan, state):
    S = _CFG().serve
    B = build_dir(plan)
    with run.unit(f'sublst_{plan.run_name}_views', stage='views', tier='sublst', parity=plan.parity) as u:
        if not os.path.isdir(B):
            u.refuse(f'no build directory {B} (run the build stage)')
        log = os.path.join(B, 'incremental.log')
        nb = views.sublst_union(B)
        u.note(f'union survivors: {nb} bands')
        res = scripts.run('merge_review_dir', [B], env=views.pages_merge_env('sublst'), log=log, unit=u,
                          refusal_codes=(1, 2))
        if not res.ok:
            u.refuse(f'G7 Stokes-keyed review_dir merge refused: {scripts.last_line(res.tail)}')
        for ST in ('V', 'I'):
            if not any(pg.stokes == ST for pg in plan.pages):
                continue
            for t in S.SUBLST_TIERS:
                K = f'{ST}_{t}'
                if t == 'wb' and not os.path.isfile(queues.tier_queue_path(B, K)):
                    continue
                # the first section: the one multiples rule's sources, as the deep main page's chain, of which the main page
                # holds two 10-minute windows (one served detection cannot be judged as a multiple); a parity build and
                # production's grouping: n_det alone
                mult = queues.sublst_multiples(B, K) if retired.applies(plan.parity) else None
                sec = queues.section_tier_queue(B, K, 'sublst', lsts_text=plan.lsts_text, multiples=mult)
                if sec is None:
                    u.refuse(f'no queue {queues.tier_queue_path(B, K)} (pages index not built)')
                u.note(f'{K} multi {sec["multi"]} single {sec["single"]}')
                u.add_output(queues.tier_queue_path(B, K), 'served_queue')
            res = scripts.run('stokes_queue', [B, ST], log=log, unit=u)
            if not res.ok:
                u.refuse(f'p3s3_stokes_queue.py {ST}: {res.reason or scripts.last_line(res.tail)}')
            v = views.sublst_stokes_view(B, ST)
            u.note(f'{ST} catalog view: {v["rows"]} survivors rows in {v["dir"]}')
            Q = f'{B}/judgements/queue_p3s3_{ST}.txt'
            if not common.has_j_line(Q):
                u.refuse(f'G1 empty queue: {Q} - not served (sublst_serve.sh:112)')
            u.add_output(Q, 'served_queue')
            u.add_output(v['dir'], 'served_view', tier='sublst')
            # the multi-integration queue, for every Stokes built (sublst_cumulative.sh:79 writes both): the multiples page's
            # queue and the singles page's multiples chain (--mchain-queue, Gregg 2026-10-27), read after the swap
            QM = f'{B}/judgements/queue_p3s3_{ST}_multi.txt'
            has_multi = queues.sublst_multi_queue(Q, QM)
            if has_multi:
                u.add_output(QM, 'served_queue')
            mp = next((pg for pg in plan.pages if pg.stokes == ST and pg.multi), None)
            if mp is None:
                continue
            if not has_multi:
                state['refused'][mp.key] = f'NO-INPUT: {ST}: no multi-integration sources - multiples page not served'
                u.note(state['refused'][mp.key])
                continue
            mv = views.sublst_multi_view(B, ST, QM)
            u.note(f'{ST} multi view: {mv["sources"]} sources')
            u.add_output(mv['dir'], 'served_view', tier='sublst')
        filters(u, B, log)
        tess_coverage(u, plan, B, log)
        elevation_floor_check(B, u)                       # last: on the finished build, by the window times just written
        u.meta['refused_pages'] = dict(state['refused'])
    return u


FILTER_OUTPUTS = (('bright_source_filter', 'bright_source_filter.npz'), ('scintillation_index', 'scintillation_index.csv'))


def filters(u, B, log):
    """BRIGHT-SOURCE AND SCINTILLATION FILTERS (sublst_cumulative.sh:172-181; Gregg 2026-11-12, R-GREGG-20261112-FILTERS-FINALIZE-
    BRIGHT-AND-SCINTILLATION): bright_source_filter_precompute.py and scintillation_index.py, --tier serve.SUBLST_FILTER_TIER, in
    place on the new build B after its views (the bright file reads the survivors views) and before the swap -
    <B>/bright_source_filter.npz (the 2-D bright-source panel) and <B>/scintillation_index.{csv,json} (the 10-minute pages' slider,
    default off). A failure refuses the views unit, so nothing is swapped in (G11; production: the served product and its pages
    untouched)."""
    S = _CFG().serve
    extra = {'scintillation_index': scint_cache_args(B)}
    for name, fn in FILTER_OUTPUTS:
        res = scripts.run(name, [B, '--tier', S.SUBLST_FILTER_TIER] + extra.get(name, []), log=log, unit=u,
                          env={'NUMPY_MADVISE_HUGEPAGE': '0'})
        if not res.ok:
            u.refuse(f'{scripts.SCRIPTS[name][0]} on the new build: {res.reason or scripts.last_line(res.tail)} - nothing swapped '
                     f'in (sublst_cumulative.sh:177-180)')
        u.note(f'{name}: {scripts.last_line(res.tail)[:200]}')
        u.add_output(os.path.join(B, fn), name, tier=S.SUBLST_FILTER_TIER)


def scint_cache_args(B):
    """scintillation_index.py's --cache for a build ``B``: a production build (B under a production root) passes
    the shared cache serve.SUBLST_SCINT_CACHE, the tool's own default, which it rewrites when a table is new (its
    temporary file beside it, under this guard) - G23 refuses before the tool runs unless the run may write that
    file (its allowance key names it). A parity or scratch build passes nothing, as before."""
    if _CFG().production_root_of(B) is None:
        return []
    cache = _CFG().serve.SUBLST_SCINT_CACHE
    versions._guard(cache, 'the scintillation index cache')
    return ['--cache', cache]


def tess_coverage(u, plan, B, log):
    """TESS COVERAGE (sublst_cumulative.sh:192-200; FIX-20261115-TESS-COVERAGE-PRODUCER-SNAPSHOT-FORCED-10MIN-WIDEBAND), after the
    filters and before the carry and the swap, in place on the new build B (lib/serve/tess.py): tess/frame_times_tenmin.py --run B
    --image-root <the 10-minute tree B> [--reuse <the served run>/frame_times.csv when that file is not empty: a window whose image
    is unchanged keeps its times] - <B>/frame_times.csv, the window times (B has no page_context_frames.csv yet: the page context
    runs after the swap) - then tess/tess_coverage.py --run B - <B>/tess_coverage.csv, which the server reads at page build. A
    failure refuses the views unit, so nothing is swapped in (G11; production: the served product and its pages untouched). A parity
    build reads the orbit table with --no-refresh (never writes the shared table; lib/pages/tess_orbits.reader_args)."""
    cs = _CFG().catalog_sublst
    tree = cs.TENMIN_TREE.format(root=_CFG().paths.SUBLST_ROOT, tree=cs.ARM_TREES['B'])   # sublst_cumulative.sh:197 --image-root
    after = 'nothing swapped in (sublst_cumulative.sh:197-199)'
    tess.tenmin_frame_times(u, B, tree, os.path.join(plan.U, 'frame_times.csv'), log, after=after)
    tess.coverage(u, B, [], log, after=after, parity=bool(getattr(plan, 'parity', False)))


def carry_page_context_cache(src, B, u=None):
    """SPEED (design 2.3a stage 4): the page context's frame-noise table of the served run ``src`` copied into the build ``B``
    before the swap (serve.SUBLST_PAGE_CONTEXT_CACHE), so page_context_tenmin.py - run on the swapped-in run - finds every frame
    it measured before and re-validates it by size and mtime instead of measuring every frame again; a value is stored as
    its repr, so a carried value is the float a new measurement of the unchanged file gives. A table the build already holds is
    left; a served run without one is production's state (every frame measured). Returns a dict for the unit's record."""
    name = _CFG().serve.SUBLST_PAGE_CONTEXT_CACHE
    if not name:
        return dict(carried=False, why='serve.SUBLST_PAGE_CONTEXT_CACHE is not set (as production)')
    a, b = os.path.join(src, name), os.path.join(B, name)
    if os.path.exists(b):
        return dict(carried=False, why=f'the build already holds {name}')
    if not os.path.isfile(a) or os.path.getsize(a) == 0:
        if u is not None:
            u.note(f'page context: no frame-noise table {a} to carry - every frame is measured (as production)')
        return dict(carried=False, why=f'no {a}')
    # only the rows of frames the 10-minute tree still lists (its frames.csv sub_path: the frames page_context_tenmin.py
    # looks up, :111-133): the tool writes back every row it loaded, so a carried table would otherwise keep the rows of
    # frames the rebuild lanes removed or renamed, growing from build to build
    cs = _CFG().catalog_sublst
    tree = cs.TENMIN_TREE.format(root=_CFG().paths.SUBLST_ROOT, tree=cs.ARM_TREES['B'])   # page_context_tenmin.py:48 TROOT
    try:
        keep = set()
        for fl in glob.glob(os.path.join(tree, '*_*', 'frames.csv')):
            with open(fl, newline='') as f:
                keep.update(r['sub_path'] for r in csv.DictReader(f))
        if not keep:
            raise OSError(f'no frames.csv rows under {tree}')
        h, n, dropped = hashlib.sha1(), 0, 0
        with open(a, newline='') as f, open(b + '.part', 'w', newline='') as o:
            head = f.readline()                          # each kept line copied as written (a table with nothing to drop is
            ip = next(csv.reader([head])).index('path')  # carried byte for byte); one row per line (paths hold no newline)
            o.write(head)
            h.update(head.encode())
            for ln in f:
                r = next(csv.reader([ln]), None)
                if r and r[ip] in keep:
                    o.write(ln)
                    h.update(ln.encode())
                    n += 1
                else:
                    dropped += 1
        shutil.copystat(a, b + '.part')
        os.replace(b + '.part', b)
    except (OSError, ValueError, KeyError, StopIteration) as e:   # speed only: never blocks the swap
        with contextlib.suppress(OSError):
            os.remove(b + '.part')
        if u is not None:
            u.note(f'page context: the frame-noise table {a} was not carried ({e}) - every frame is measured (as production)')
        return dict(carried=False, why=f'not carried: {e}')
    if u is not None:
        u.note(f'page context: frame-noise table carried from {a}: {n} frames to re-validate by size and mtime ({dropped} '
               f'rows of frames the 10-minute tree no longer lists dropped)')
    return dict(carried=True, source=a, frames=n, dropped=dropped, sha1=h.hexdigest()[:12])


def carry_swap_stage(run, plan, state):
    """Copy the journals into B, then place B as a new unsealed version of U (versions.place: one rename; nothing is served
    from it before switch_stage). Returns the unit; state['version'] = the Version. G11 (validate before the swap,
    sublst_cumulative.sh:65-74): a page refused on the build by the views or test stage (anything but a multiples page with
    no multi-integration source, sublst_cumulative.sh:80) refuses the swap - nothing placed, the served version and its pages
    untouched."""
    S = _CFG().serve
    B = build_dir(plan)
    with run.unit(f'sublst_{plan.run_name}_swap', stage='carry+swap', tier='sublst', parity=plan.parity) as u:
        if not os.path.isdir(B):
            u.refuse(f'no build directory {B}')
        blocking = {k: why for k, why in state['refused'].items() if not str(why).startswith('NO-INPUT: ')}
        # G17 again just before the swap (review 2026-10-14 M1): after the swap every page's server - refused or not -
        # reads the new run by path, so the whole build is gated here, on the build directory
        from exopipe.phase3.lib.serve import exclusion_gate
        if exclusion_gate.refuses('sublst', plan.family):
            for pg in plan.pages:
                if pg.family == 'review' and pg.program == 'classify' and pg.key not in state['refused']:
                    scan = exclusion_gate.scan_server_page(pg, B, tier='sublst')
                    if scan.hits:
                        blocking[pg.key] = f'G17 serve-time exclusion gate at the swap: {scan.summary()}'
        if blocking:
            u.refuse('G11 validate before the swap: ' + '; '.join(f'{k}: {why}' for k, why in sorted(blocking.items()))[:800]
                     + ' - nothing swapped in, the served product and its servers untouched')
        src = plan.U_src if plan.parity else plan.U
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        design_b = GS.mode().design_b     # WAVE2 GROUPING (item F.3): design-B page ids are the grouping's identity names -
        marks = {}                        # the journals are CARRIED by member detections (production: copied, page ids kept)
        # the seed reads the served journals under the run's JOURNAL LOCKS (the two-port POST lock of these journals): a
        # consistent cut, no label write half done in it; the catalogues and member maps are loaded before the locks
        if design_b and os.path.isdir(src):
            maps = journals.sublst_carry_maps(src, B)
            with versions.journal_locks(plan.U, S.SUBLST_JOURNALS):
                snap = journals.sublst_journal_snapshot(src)
            carried, marks = journals.sublst_carry_journals(src, B, snapshot=snap, maps=maps)
            u.meta['journal_carry'] = carried
            u.note(f'journals carried from {src} by member detections (design B; the cut read under the journal locks): '
                   f'{carried}')
        else:
            with versions.journal_locks(plan.U, S.SUBLST_JOURNALS):
                copied = journals.sublst_copy_journals(src, B)
            u.note(f'journals copied from {src} under the journal locks: {len(copied)}')
        u.meta['page_context_cache'] = carry_page_context_cache(src, B, u)
        v = versions.place(plan.U, B, note=f'serve --tier sublst {u.name}')
        state['version'], state['carry_src'], state['design_b'], state['marks'] = v, src, design_b, marks
        u.meta['version'] = v.vid
        u.note(f'build placed as version {v.vid} of {plan.U} ({v.run}; unsealed, not served): '
               f'{len(os.listdir(os.path.join(v.run, "candidates", "I")))} I pages, '
               f'{len(os.listdir(os.path.join(v.run, "candidates", "V")))} V pages')
        u.add_output(v.path('BUILDING.json'), 'run_version_placed', placed_from=B)
    return u


def seal_required(plan, state, root):
    """The paths the version must hold before it is sealed: the queue and the catalog view of every page to be registered
    (not refused by an earlier stage)."""
    out = []
    for pg in plan.pages:
        if pg.key in state['refused']:
            continue
        out.extend(x for x in (pg.at('queue', root), pg.at('catalog', root)) if x)
    return out


def index_check(R):
    """(ok, detail): R's page index passes every detections_index content test (flow._index_current)."""
    why = flow._index_current(R)
    return not why, why or 'current'


def served_removals_gate(U, served_run):
    """The 10-minute switch's served-removals seal check (lib/serve/tenmin_removals.gate): every served row, source and
    queue entry of ``served_run`` (the version U serves, or the legacy directory the first switch adopts) the new version
    no longer serves has an approval of run SLSTB (catalog_conform.APPROVED_SERVED_REMOVALS(_FILES)), each under a
    reason-checked ruling removed by its rule (catalog_conform.APPROVALS_REASON_CHECKED_TENMIN), or is approved by the
    deep-omission rule (tenmin_removals.omission_by_rule: an OMIT cell of the version's own decision table, a detection of its
    deep_omission_dropped.csv; counted per LST, band and Stokes in the report and the switch's record) or by the rule for a
    multiples source left with one detection (tenmin_removals.one_left_by_rule), or by the rule for page losses
    (tenmin_page_losses: every detection lost to a named test or limit, no real-type label lost, the versions those of the pinned
    record; Gregg 2026-12-25, answer 5); else the seal refuses."""
    from exopipe.phase3.lib.serve import served_removals as SR, tenmin_removals as TR
    return TR.gate(U, served_run, SR.entries(), TR.LABEL)


def removals_describe(plan):
    """THE GATE'S DRY FORM (read-only): the served-removals comparison of the build directory (a build stage's output, not
    yet placed) against what U serves, every line of the gate's report; the gate's words when it would refuse."""
    from exopipe.phase3.lib.serve import served_removals as SR, tenmin_removals as TR
    B = build_dir(plan)
    if not os.path.isdir(B):
        return [f'  served removals: not compared (no build directory {B}: run the build stage first)']
    cur = versions.served(plan.U)
    old = cur.run if cur is not None else (os.path.realpath(plan.U) if os.path.isdir(plan.U) else None)
    try:
        lines = TR.describe(plan.U, old, B, SR.entries(), TR.LABEL)
    except Refusal as e:
        return [f'  served removals: WOULD REFUSE THE SWITCH - {e}']
    return ['  ' + x for x in lines]


def switch_stage(run, plan, state):
    """THE SWITCH (unit sublst_<run>_switch): the placed version V's page index (flow.build_page_index), V sealed
    (versions.seal: the pages' queues and views present, the index current, the manifest) and U switched to V
    (versions.switch with the seal's record: its walk is the switch's; one atomic rename of the pointer; the first switch
    adopts the legacy directory U as a version), then the journal lines recorded on the old pages between the carry and the
    switch carried (design B) or appended from the version U named before. The switch and that catch-up run under the run's
    JOURNAL LOCKS (versions.journal_locks), the locks the two-port server's POSTs to these journals take: a label sent on an
    old page is written before the switch (into the old version, then caught up here) or after the catch-up by a page of V
    (two_port Store.get current) - none is left behind in the old version. Under the same locks, before the switch, a
    design-B catch-up is tried without writing: a real-type label it would drop refuses the switch (the refactor chat,
    2026-12-22: "switch refuses when real_unmatched > 0"). An adopted legacy run then gets its manifest
    (versions.seal_adopted). A refusal before the switch - the seal's, or the switch's after a seal - moves V back to B
    (versions.unplace; a sealed, never served V loses its record first): U unchanged; that refusal is the one raised (a
    failure of the move back is added to its text, never in its place). The catalogues and member maps of a design-B
    catch-up are loaded before the locks: under them run only the reads of the old journals' tails, the switch and the
    append. A catch-up that fails after the switch, or whose process is killed before its end, is OWED (versions.switch
    ``owe``, versions.owe_catchup: the old version and the marks): every later build or switch of U refuses and the old
    version is retained until catchup_stage completes it. Returns the unit."""
    S = _CFG().serve
    v = state.get('version')
    B = build_dir(plan)
    with run.unit(f'sublst_{plan.run_name}_switch', stage='swap', tier='sublst', version=getattr(v, 'vid', None),
                  parity=plan.parity) as u:
        if v is None:
            u.refuse('no placed version (the carry+swap unit did not place the build)')
        switched = False
        src, design_b, marks = state.get('carry_src'), state.get('design_b'), state.get('marks') or {}
        try:
            flow.build_page_index(u, v.run)                # no publish marker on a version nobody reads yet
            # the old run the catch-up reads: the parity source, the version U names, or the legacy directory it adopts
            cur = versions.served(plan.U)
            old = src if plan.parity else (cur.run if cur is not None else
                                           (os.path.realpath(plan.U) if os.path.isdir(plan.U) else None))
            checks = [('page_index_current', index_check)]
            removals = None
            if not plan.parity:     # the served-removals gate: what U serves now (its version, or the legacy directory
                removals = served_removals_gate(plan.U, old)    # the first switch adopts) is lost only when approved
                checks.append(('served_removals_approved', removals))
            rec = versions.seal(v, required=seal_required(plan, state, v.run), checks=checks,
                                note=f'serve --tier sublst {u.name}')
            u.note(f'version {v.vid} sealed: {rec["n_files"]} files, {rec["n_bytes"]} bytes (manifest walk {rec["walk_s"]} s; '
                   f'{rec["n_hashed"]} files, {rec["hashed_bytes"]} bytes hashed in {rec["hash_s"]} s)')
            if removals is not None:
                u.note('served removals (served_removals_approved): ' + '\n'.join(removals.lines))
                u.meta['served_removals'] = [c['detail'] for c in rec['checks'] if c['name'] == 'served_removals_approved']
                # the deep-omission rule's removals, per LST, band and Stokes: for Gregg before serving (R-GREGG-20261104-
                # DEEP-OMISSION-SHORT-TIERS-ANSWERS: "the count of removed sources shown to Gregg before serving")
                u.meta['served_removals_by_omission'] = getattr(removals, 'omission', {})
                # the multiples sources left with one detection, which the main page shows (tenmin_removals.one_left_by_rule)
                u.meta['served_removals_one_left'] = getattr(removals, 'one_left', {})
                # the detections of the below-floor list: how many U serves now, and the others by name (describe_floor)
                u.meta['served_removals_below_floor'] = getattr(removals, 'floor', {})
                u.meta['served_removals_nights_left_out'] = getattr(removals, 'left_out', {})
                # the page rows that disappear or lose detections, by Stokes and cause, the labeled ones by name
                u.meta['served_removals_page_losses'] = getattr(removals, 'page_losses', {})
            maps = journals.sublst_carry_maps(old, v.run) if design_b and old else None      # before the locks
            with versions.journal_locks(plan.U, S.SUBLST_JOURNALS):
                if maps is not None:          # a real-type label given since the carry that reaches no page row: not switched
                    journals.sublst_carry_between(old, v.run, marks, maps=maps, check=True)
                sw = versions.switch(plan.U, v, note=f'serve --tier sublst {u.name}', record=rec,
                                     owe={'design_b': bool(design_b), 'marks': marks, 'journals': None,
                                          'from_run': src if plan.parity else None,
                                          'note': f'serve --tier {plan.tier} {plan.run_name}'})
                switched = True
                prev = sw['previous']
                between_src = src if plan.parity else (prev.run if prev else None)
                same = plan.parity or (prev is not None and (sw['adopted'] is not None if cur is None else prev.vid == cur.vid))
                if between_src:
                    try:
                        app = catch_up(between_src, plan.U, design_b, marks, maps if same else None)
                    except Exception as e:
                        raise Refusal(_owe(plan, v, prev, between_src, design_b, marks, e)) from e
                    versions.settled(plan.U, sw['owed'])
                    u.note(f'journal lines recorded on the old servers between the '
                           f'{"carry" if design_b else "copy"} and the swap, {"carried" if design_b else "appended"}: {app}')
        except Exception as e:
            if not switched and v is not None and os.path.isdir(v.run):
                try:
                    versions.unplace(v, B, sealed=True)
                    u.note(f'not switched: version {v.vid} moved back to {B} - {plan.U} unchanged')
                except Exception as e2:
                    _add_failure(e, f' - AND version {v.vid} could not be moved back to {B} ({e2}): the next serve moves '
                                    f'it back (recover_placed) or it is retired')
            raise
        u.meta.update(version=v.vid, previous=prev.vid if prev else None, adopted=sw['adopted'].vid if sw['adopted'] else None)
        u.note(f'switched: {plan.U} -> version {v.vid} (previous {prev.vid + " " + prev.run if prev else "none"}'
               f'{"; the legacy run adopted as that version" if sw["adopted"] else ""}); {sw["verify"]}')
        if prev and not plan.parity:
            print(f'serve: the way back: exopipe3 serve --tier sublst --switch-to {prev.vid}', flush=True)
        u.add_output(v.path('VERSION.json'), 'run_version', pointer=plan.U)
        if sw['adopted'] is not None:                  # outside the locks: one walk of the old run; U is switched by now, so
            try:                                       # a refusal is recorded, not raised (the version stays 'adopted')
                arec = versions.seal_adopted(sw['adopted'], note=f'serve --tier sublst {u.name}')
            except (Refusal, OSError) as e:
                u.meta['adopted_seal_error'] = str(e)[:400]
                u.note(f'ADOPTED WITHOUT A MANIFEST: {sw["adopted"].vid} ({str(e)[:300]}) - kept by retention, not counted '
                       f'among the newest versions; versions.seal_adopted gives it one')
            else:
                u.note(f'the adopted legacy run {sw["adopted"].vid} given its manifest: {arec["n_files"]} files, '
                       f'{arec["n_bytes"]} bytes (walk {arec["walk_s"]} s; {arec["n_hashed"]} files, '
                       f'{arec["hashed_bytes"]} bytes hashed in {arec["hash_s"]} s) - it can be switched back to')
                u.add_output(sw['adopted'].path('VERSION.json'), 'run_version_adopted')
        for J in S.SUBLST_JOURNALS:
            j = os.path.join(plan.U, J, 'judgements.jsonl')
            if os.path.exists(j):
                ref = os.path.join(between_src or src, J, 'judgements.jsonl')
                # a carried journal (design B) holds re-keyed records, not its source's lines: no prefix test, the carry
                # report's consistency test (judgement_journal carry_consistent) applies
                u.add_output(j, 'judgement_journal', carried_from=(ref if os.path.exists(ref) and not design_b else None))
            else:
                os.makedirs(os.path.dirname(j), exist_ok=True)
        if not any(os.path.exists(os.path.join(plan.U, J, 'judgements.jsonl')) for J in S.SUBLST_JOURNALS):
            u.add_output(plan.U, 'sublst_cumulative', with_served_tests=False)
    return u


def catch_up(P, U, design_b, marks, maps=None, journal_dirs=None, late=False):
    """The journal lines written on the old run P after the seed carry/copy, into U's served version: design B,
    journals.sublst_carry_between from the marks (maps loaded before the locks); else journals.append_between (the exact
    lines U lacks; ``journal_dirs`` its journals, default serve.SUBLST_JOURNALS - the deep run's: versions.journal_dirs), put
    before the lines U's own pages wrote since when ``late`` (journals.merge_old_first). Both are safe to repeat (an owed
    catch-up is retried in full). The caller holds the journal locks."""
    if design_b:
        return journals.sublst_carry_between(P, U, marks, maps=maps)
    return (journals.merge_old_first if late else journals.append_between)(P, U, journal_dirs)


def switch_back(plan, v, served_now, note, record):
    """THE WAY BACK of a cumulative publish (deep.switch_to, `serve --tier sublst --switch-to VERSION`): under the journal
    locks the labels given on the pages of every version served since ``v`` was left (versions.served_since) are placed on the
    page rows of v that show their sources (journals.place_posted) and appended to v's journals, then U is switched to it.
    Nothing is owed: no label can be given between the two. A Refusal before anything is written when a real-type label
    reaches no page row of v, or several, or one that another label reaches too. Returns (the journals, {journal: lines
    appended}, {version: place_posted's report})."""
    J, app = list(_CFG().serve.SUBLST_JOURNALS), {}
    with versions.journal_locks(plan.U, J):
        served_now()
        placed = [(w, *journals.place_posted(w.run, v.run, since, J)) for w, since in versions.served_since(plan.U, v)]
        lost = [x for p in placed for x in p[3]]
        if lost:
            raise Refusal(f'not switched, nothing written: {len(lost)} real-type label(s) given since version {v.vid} was left '
                          f'reach not exactly one of its page rows, or one with different labels: {"; ".join(lost)}. The way '
                          f'out for each, on the reviewer\'s word: append to that journal a line with action "retract", scope '
                          f'"source" and the id as source_id (a merge conflict: to merge_conflicts.jsonl beside it a line with '
                          f'the id and an empty list "verdicts"), run this again, and label the source on the restored pages '
                          f'when they show it')
        for w, lines, _report, _lost in placed:
            for j, n in journals.append_posted(w.run, v.run, J, lines).items():
                app[j] = app.get(j, 0) + n
        versions.switch(plan.U, v, note=note, record=record)
    return J, app, {w.vid: report for w, _lines, report, _lost in placed if report}


def _owe(plan, v, prev, P, design_b, marks, e, journal_dirs=None):
    """Record the owed catch-up after a switch (versions.owe_catchup; ``journal_dirs`` the journals it covers, default
    serve.SUBLST_JOURNALS); the refusal text."""
    head = (f'SWITCHED {plan.U} to version {v.vid}, but the catch-up of the journal lines written on '
            f'{prev.vid if prev else P} failed ({type(e).__name__}: {str(e)[:300]})')
    try:
        p = versions.owe_catchup(plan.U, {'from_version': prev.vid if prev else None, 'from_run': P, 'to_version': v.vid,
                                          'design_b': bool(design_b), 'marks': marks, 'error': f'{type(e).__name__}: {e}'[:600],
                                          'journals': list(journal_dirs) if journal_dirs is not None else None,
                                          'note': f'serve --tier {plan.tier} {plan.run_name}'})
    except Exception as e2:
        return (f'{head} - AND the owed catch-up could not be recorded ({e2}): no build or switch of {plan.U} may run until '
                f'the lines of {P} are caught up by hand')
    return (f'{head} - OWED ({p}): every later build or switch of {plan.U} refuses, and {prev.vid if prev else P} is kept, '
            f'until the catch-up completes (the next serve --tier {plan.tier} retries it first)')


_add_failure = versions.add_failure      # a failure added to the refusal's text, never in its place


def catchup_stage(run, plan):
    """THE OWED CATCH-UP (unit sublst_<run>_catchup), before any build or switch: when U owes the catch-up of an old
    version's journal lines (versions.owed_catchup), it is run again (maps loaded first, then under the journal locks the
    tails read and appended) and its record removed (versions.catchup_done). None when nothing is owed, also when the record
    is of a switch killed before it moved the pointer (versions.drop_unmoved); a refusal leaves the record (every build and
    switch keeps refusing). Returns the unit."""
    S = _CFG().serve
    versions.drop_unmoved(plan.U)
    rec = versions.owed_catchup(plan.U)
    if rec is None:
        return None
    J = rec.get('journals')                    # the deep run's: the journals its switch caught up, and any begun since
    J = S.SUBLST_JOURNALS if J is None else sorted(set(J) | set(versions.journal_dirs(rec.get('from_run'))))
    with run.unit(f'{plan.tier}_{plan.run_name}_catchup', stage='catch-up', tier=plan.tier, parity=plan.parity) as u:
        cur = versions.served(plan.U)
        if cur is None or cur.vid != rec.get('to_version'):
            u.refuse(f'the owed catch-up is into version {rec.get("to_version")}, but {plan.U} names '
                     f'{cur.vid if cur else "no version"} - resolve {versions.OWED_FILE} by hand')
        P = rec.get('from_run')
        if not P or not os.path.isdir(P):
            u.refuse(f'the old run {P} of the owed catch-up is gone - its journal lines cannot be caught up')
        maps = journals.sublst_carry_maps(P, cur.run) if rec.get('design_b') else None
        with versions.journal_locks(plan.U, J):
            app = catch_up(P, plan.U, rec.get('design_b'), rec.get('marks') or {}, maps, journal_dirs=J, late=True)
            versions.catchup_done(plan.U, rec)
        u.meta.update(owed=rec, caught_up=app)
        u.note(f'the owed catch-up of {rec.get("from_version") or P} into {cur.vid} completed: {app}; record removed')
        for jd in J:
            j = os.path.join(plan.U, jd, 'judgements.jsonl')
            if os.path.exists(j):
                u.add_output(j, 'judgement_journal')
    return u


def retire_stage(run, plan, args):
    """RETENTION (unit sublst_<run>_retire): versions.retire on U - a dry run without --retire-plan (the plan written, its
    path in the record; nothing deleted), the planned deletions with it; with --retire-apply the dry run and then the plan it
    wrote applied (versions.retire derives it again under the lock and refuses, deleting nothing, if it went stale): the
    per-hour driver's scheduled retention (driver.PERIODIC: daily since Gregg approved an unattended retire, 2026-12-08). The
    unattended --retire-apply always keeps every adopted legacy run (versions keep_adopted); only a reviewed --retire-plan
    retires one. A leftover R/.retiring_<vid> of a deletion that did not finish is finished and reported. Returns the unit."""
    plan_path = getattr(args, 'retire_plan', None)
    auto = bool(getattr(args, 'retire_apply', False))
    with run.unit(f'{plan.tier}_{plan.run_name}_retire', stage='retire', tier=plan.tier, parity=plan.parity,
                  apply=bool(plan_path) or auto) as u:
        if not versions.all_versions(plan.U):
            raise NoInput(f'{plan.U} has no versions under {versions.root_of(plan.U)}')
        if auto:
            dry = versions.retire(plan.U, note=f'serve --tier {plan.tier} {u.name} (dry run of --retire-apply)',
                                  keep_adopted=True)
            u.meta.update(plan=dry['plan'], planned=[r['version'] for r in dry['retire']])
            u.note(f'dry run: {len(dry["retire"])} version(s) to retire ({sum(r["bytes"] for r in dry["retire"])} bytes); '
                   f'kept: {", ".join(k["version"] + " (" + k["why"] + ")" for k in dry["keep"])}; plan {dry["plan"]}')
            plan_path = dry['plan']
        res = versions.retire(plan.U, plan=plan_path, note=f'serve --tier {plan.tier} {u.name}', keep_adopted=auto)
        if plan_path is None:
            u.meta.update(plan=res['plan'], retire=[r['version'] for r in res['retire']])
            u.note(f'DRY RUN: {len(res["retire"])} version(s) would be retired '
                   f'({sum(r["bytes"] for r in res["retire"])} bytes): {", ".join(r["version"] for r in res["retire"]) or "none"}; '
                   f'kept: {", ".join(k["version"] + " (" + k["why"] + ")" for k in res["keep"])}. Apply: --stages retire '
                   f'--retire-plan {res["plan"]}')
            u.add_output(res['plan'], 'retire_plan')
        else:
            u.meta.update(retired=res['retired'], bytes=res['bytes'], leftovers=res.get('leftovers') or [])
            u.note(f'retired {len(res["retired"])} version(s), {res["bytes"]} bytes: {", ".join(res["retired"]) or "none"}')
            if res.get('leftovers'):
                u.note(f'LEFTOVER: {len(res["leftovers"])} earlier deletion(s) that had not finished, finished now and logged '
                       f'in {os.path.join(versions.root_of(plan.U), "RETIRE_LOG.jsonl")}: {", ".join(res["leftovers"])}')
            u.add_output(plan_path, 'retire_plan', applied=True)
    return u


def page_context_stage(run, plan, root=None):
    """PAGE CONTEXT (sublst_cumulative.sh:295-300; page_context_tenmin.py, 2026-10-23; Gregg 2026-10-22: "Go ahead with both
    fixes, keep it as page text"): the 10-minute panels' run context - global noise V / I, chain survivors, beam epoch/master,
    windows searched, each with its percentile - written as the <png>.page.json sidecars beside the SERVED panels of the
    placed version (``root``; default the served run U), before it is sealed and switched to, so the pages never read it
    without them (the review server prints them under each panel). Page text, not a gate:
    a failure is recorded and the serve continues, as production (whose exit status it does not change; here a missing or
    malformed sidecar refuses this unit, so the serve exits 2 after registering the pages). Returns the unit."""
    S = _CFG().serve
    R = root or plan.U
    log = os.path.join(R, 'page_context_tenmin.log')
    with run.unit(f'sublst_{plan.run_name}_page_context', stage='page-context', tier='sublst', parity=plan.parity) as u:
        res = scripts.run('page_context_tenmin', [R, '--workers', str(S.SUBLST_PAGE_CONTEXT_WORKERS)], log=log, unit=u,
                          env={'NUMPY_MADVISE_HUGEPAGE': '0'})
        line = scripts.last_line(res.tail)
        u.meta['page_context'] = {'ok': bool(res.ok), 'line': line[:400], 'log': log}
        if res.ok:
            u.note(f'page context: {line[:200]}')
        else:
            u.note(f'PAGE-CONTEXT FAILED (see {log}) - the serve continues without the page text: '
                   f'{(res.reason or line)[:300]}')
        u.add_output(R, 'tenmin_page_context')          # its content tests judge the sidecars either way (refused if missing)
    return u


def recover_placed(plan):
    """A swap killed between its place and its switch left the build as a version whose placing process is gone and that was
    never served (unsealed, or sealed and never switched to): move it back to B (versions.unplace, sealed=True), so the next
    carry+swap finds it where production would. Under the build lock."""
    B = build_dir(plan)
    if os.path.lexists(B):
        return None
    v = versions.placed_abandoned(plan.U, B)
    if v is None:
        return None
    versions.unplace(v, B, sealed=True)
    print(f'serve: version {v.vid} of {plan.U} was placed from {B} by a swap that did not finish - moved back to {B}',
          file=sys.stderr)
    return v


# ---- the pages pinned to the adopted legacy run: the 10-minute FP ground-truth samples p9413 / p9414 -----------------
def fixed_pages(plan):
    """The pages of the plan's tier PINNED TO THE ADOPTED VERSION of the served run (config serve.PAGES 'version':
    'adopted' and run plan.run_name: p9413 / p9414, the 10-minute FP ground-truth samples on Run_SLSTB, served by the
    frozen code of 2026-10-22). Their queues, journals and catalogs are the legacy tree's - the cumulative's builds
    carry only serve.SUBLST_JOURNALS, and their regrouped catalogs do not hold the samples' ids - so they read that tree
    at its fixed version path, never through the pointer (repoint_stage)."""
    return [pg for pg in (getattr(plan, 'all_pages', None) or ())
            if pg.c.get('version') == 'adopted' and pg.run_name == plan.run_name]


def _labels_path(entry):
    """The labels directory a registry entry's page writes, as the entry names it (two_port Store.labels_dir before
    realpath): --labels-dir, else <--run>/judgements; None without either."""
    a = entry.get('argv') or []
    if '--labels-dir' in a and a.index('--labels-dir') + 1 < len(a):
        return a[a.index('--labels-dir') + 1]
    if '--run' in a and a.index('--run') + 1 < len(a):
        return os.path.join(a[a.index('--run') + 1], 'judgements')
    return None


def pointer_readers(plan):
    """THE GATE ON THE POINTER'S READERS: [(page id, path, why)] of the registered pages that read a path under the
    pointer U (U itself or below it, as the entry names it: argv, env, code) which the switch would hand to the new
    version without its content - every entry of registry.json and registered_pages.json in register.registry_dir(plan),
    any family, any port. Covered (not listed): a page of this serve's family (the switch serves it the new version, and
    the carry copies its labels directory when that is one of serve.SUBLST_JOURNALS - a labels directory under U that is
    not one is listed); a page pinned to the adopted version (fixed_pages: repoint_stage re-registers it at the fixed
    path before the switch); in any other page, a path inside a carried journal directory. A registry file that exists
    and cannot be read is listed too (page id None). run() refuses on a non-empty list before any write, and
    repoint_stage again right before the switch: a page added later cannot lose its labels or its sources silently."""
    from exopipe.phase3.lib.serve import register
    S = _CFG().serve
    U = os.path.normpath(os.path.abspath(plan.U))
    carried = set(S.SUBLST_JOURNALS)
    own = {f'p{pg.port}' for pg in (getattr(plan, 'all_pages', None) or plan.pages) if pg.family == plan.family}
    fixed = {f'p{pg.port}' for pg in fixed_pages(plan)}

    def under(x):
        n = os.path.normpath(x)
        if n != U and not n.startswith(U + os.sep):
            return None
        return os.path.relpath(n, U).split(os.sep)[0] if n != U else ''
    d = register.registry_dir(plan)
    out, seen = [], set()
    for f in (S.TWO_PORT_REGISTRY, S.TWO_PORT_REGISTERED):
        path = os.path.join(d, f)
        try:
            with open(path) as fh:
                pages = json.load(fh).get('pages') or []
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as e:
            out.append((None, path, f'the registry could not be read ({type(e).__name__}: {str(e)[:200]})'))
            continue
        for e in pages:
            pid = e.get('id')
            if pid in fixed:
                continue
            if pid in own:
                lab = _labels_path(e)
                top = under(lab) if lab else None
                why = f'its labels directory {top or "(the run itself)"} is not carried (serve.SUBLST_JOURNALS)'
                hits = [(lab, why)] if top is not None and top not in carried else []
            else:
                hits = [(x, 'read through the pointer: neither carried by the switch (serve.SUBLST_JOURNALS) nor '
                            'repointed (serve.PAGES version=\'adopted\')')
                        for x in versions.entry_paths(e) + [_labels_path(e) or '']
                        if under(x) is not None and under(x) not in carried]
            for x, why in hits:
                if (pid, os.path.normpath(x)) not in seen:
                    seen.add((pid, os.path.normpath(x)))
                    out.append((pid, x, why))
    return out


def readers_refusal(plan, bad):
    """The refusal text of pointer_readers' list ``bad``."""
    return (f'R4 pointer readers: {len(bad)} registered page path(s) read {plan.U} by the pointer and are neither '
            f'carried nor repointed - the switch would serve them another version\'s content: '
            + '; '.join(f'{pid or "registry"}: {x} ({why})' for pid, x, why in bad[:8])
            + (' ...' if len(bad) > 8 else '') + ' - nothing written')


def pinned_plan(args, plan):
    """The plan of the pinned pages fixed_pages(plan) (family 'pinned', the same --out, port offset and parity), made
    when it is used: after the adoption each Page.root is the adopted version's fixed path (versions.adopted_run)."""
    import argparse
    from exopipe.phase3.lib.serve import plan as planmod
    keys = [pg.key for pg in fixed_pages(plan)]
    a = argparse.Namespace(**{**vars(args), 'family': 'pinned', 'pages': ','.join(keys), 'stokes': None,
                              'run_label': None})
    pp = planmod.make(a, plan.out)
    if pp.gates:
        raise Refusal('the pinned pages\' plan: ' + '; '.join(f'{g}: {m}' for g, m in pp.gates))
    return pp


def describe_repoint(plan):
    """Dry-run lines of the pointer-readers gate and the repoint (read only)."""
    try:
        bad = pointer_readers(plan)
        out = ['  R4 pointer readers: ' + ('ok (every registered page that reads the run by its pointer is carried or '
                                           'repointed)' if not bad else 'WOULD REFUSE - ' + readers_refusal(plan, bad))]
    except Exception as e:                         # noqa: BLE001 - the dry run reports, run() refuses
        out = [f'  R4 pointer readers: WOULD REFUSE - {type(e).__name__}: {str(e)[:300]}']
    fixed = fixed_pages(plan)
    if not fixed or plan.parity:
        why = 'a parity serve: the pinned pages are production\'s' if fixed else 'no page pinned'
        return out + [f'  repoint: {why} - nothing repointed']
    fx = versions.adopted_run(plan.U)
    adopt = versions.served(plan.U) is None and os.path.isdir(plan.U)
    out.append(f'  repoint (before the switch): '
               + (f'{plan.U} ADOPTED alone (versions.adopt, under the journal locks of serve.SUBLST_JOURNALS and the '
                  f'pinned pages\' journals) as {versions.root_of(plan.U)}/<mtime>-adopted/{plan.run_name} and given '
                  f'its manifest; then ' if adopt else '')
               + ', '.join(f'{pg.key} p{pg.port}' for pg in fixed)
               + (' re-registered there' if adopt else f' registered at {fx}' if fx else
                  ' - REFUSED: the pointer has no single adopted version')
               + ' (their own queue, journal, catalogs and frozen code); then the switch')
    return out


def pinned_files(pages):
    """{page id: [queue, labels directory, catalog view]} of pinned pages (their config, relative to the run): what the
    content test pinned_version_pages looks for in the adopted version."""
    return {f'p{pg.port}': [pg.c['queue'], pg.c['labels'], pg.c['catalog']] for pg in pages}


def repoint_stage(run, args, plan, state):
    """THE REPOINT of the pages pinned to the adopted legacy run (fixed_pages: p9413 / p9414), right before the switch.
    Unit sublst_<run>_repoint: the pointer-readers gate again (pointer_readers); then, when U is still the legacy
    directory, U ADOPTED alone (versions.adopt: the run moved into its versions root as <mtime>-adopted, U pointed at
    it; content unchanged) under the journal locks of serve.SUBLST_JOURNALS and of the pinned pages' journals - the
    locks the two-port POSTs take, so no label write is half done across the move - and given its manifest
    (versions.seal_adopted, outside the locks; class run_version_adopted); its output: the adopted run, class
    pinned_version_pages (every pinned page's queue, journal and catalog in it). From then U and the fixed path name the
    same files, so the re-registration has no window: the pinned pages registered at the fixed path
    (pinned.register_stage on pinned_plan: their checks, App probe and ONE registration, each page's build waited on;
    units sublst_pinned_register and one per page), then unit sublst_<run>_repoint_check: each was served, and the
    registry names the fixed path as its run (pinned_version_pages with the registry). Only then the switch
    (build_and_serve): a label posted on a pinned page before it went to the files the fixed path names, and after the
    switch the page reads the same files - its run path is a version's, never moved or replaced by a switch. Nothing is
    registered when the registry names the fixed path already. A refusal or any other failure moves the placed
    version back to B (versions.unplace): U is not switched. Without a pinned page, or in a parity serve (the pinned
    pages are production's), only the gate runs: None when it passes (no unit), else the refused unit. Returns the
    last unit."""
    S = _CFG().serve
    fixed = fixed_pages(plan)
    v = state.get('version')
    name = f'sublst_{plan.run_name}_repoint'

    def move_back(e):                                  # the placed version back to B; its outcome added to e's text
        if v is not None and os.path.isdir(v.run):
            try:
                versions.unplace(v, build_dir(plan), sealed=True)
                _add_failure(e, f' - version {v.vid} moved back to {build_dir(plan)}, {plan.U} not switched')
            except Exception as e2:                    # noqa: BLE001 - added to the failure's text, never in its place
                _add_failure(e, f' - AND version {v.vid} could not be moved back ({e2}): the next serve moves it back '
                                f'(recover_placed) or it is retired')
    bad = pointer_readers(plan)
    if not bad and (plan.parity or not fixed):
        why = 'a parity serve (the pinned pages are production\'s)' if fixed else 'no page pinned'
        print(f'serve: repoint: {why} - nothing repointed', flush=True)
        return None
    need, pp, fx = [], None, None
    with run.unit(name, stage='swap', tier='sublst', parity=plan.parity, pages=[pg.key for pg in fixed]) as u:
        try:
            if bad:
                raise Refusal(readers_refusal(plan, bad))
            if versions.served(plan.U) is None:
                js = list(S.SUBLST_JOURNALS) + [pg.c['labels'] for pg in fixed]
                with versions.journal_locks(plan.U, js):
                    a = versions.adopt(plan.U, note=f'serve --tier sublst {u.name}')
                u.note(f'{plan.U} adopted as version {a.vid} ({a.run}) under the journal locks of {", ".join(js)}: '
                       f'the pointer names it; content unchanged')
                u.meta['adopted'] = a.vid
                try:
                    arec = versions.seal_adopted(a, note=f'serve --tier sublst {u.name}')
                except (Refusal, OSError) as e:        # kept by retention (a registered reader; no manifest)
                    u.meta['adopted_seal_error'] = str(e)[:400]
                    u.note(f'ADOPTED WITHOUT A MANIFEST: {a.vid} ({str(e)[:300]}) - kept by retention; '
                           f'versions.seal_adopted gives it one')
                else:
                    u.note(f'the adopted legacy run {a.vid} given its manifest: {arec["n_files"]} files')
                    u.add_output(a.path('VERSION.json'), 'run_version_adopted')
            pp = pinned_plan(args, plan)
            unp = [pg for pg in pp.pages if getattr(pg, 'unpinned', None)]
            if unp:
                raise Refusal(f'pages {", ".join(pg.key for pg in unp)}: {unp[0].unpinned}')
            fx = versions.adopted_run(plan.U)
            if any(os.path.normpath(pg.root) != os.path.normpath(fx) for pg in pp.pages):
                raise Refusal(f'the pinned pages\' runs {sorted({pg.root for pg in pp.pages})} are not the adopted '
                              f'version {fx}')
            need = [pg for pg in pp.pages if pp.registered_run(pg) != pg.root]
            u.meta['fixed'] = fx
            u.note(f'pinned pages at the fixed path {fx}: {", ".join(pg.key for pg in pp.pages)}'
                   + (f'; to register: {", ".join(pg.key for pg in need)}' if need else '; already registered there'))
            u.add_output(fx, 'pinned_version_pages', pages=pinned_files(fixed),
                         **({} if need else {'registry': _register_dir(plan)}))
            if u.failed_tests():
                raise Refusal('a content test failed before the switch: '
                              + '; '.join(t.get('detail') or '' for t in u.failed_tests())[:600])
        except Exception as e:
            move_back(e)
            raise
    if u.status != 'done' or not need:
        return u
    from exopipe.phase3.lib.serve import common, pinned
    st = flow.new_state()
    try:
        pinned.register_stage(run, pp, st, common.utc_text())
    except Exception as e:                             # any failure: the placed version back to B, as in the units
        move_back(e)
        raise
    with run.unit(f'{name}_check', stage='swap', tier='sublst', parity=plan.parity) as u2:
        try:
            miss = [pg.key for pg in pp.pages if pg.key not in st['served']]
            if miss:
                raise Refusal(f'pinned pages {", ".join(miss)} not registered and built at the fixed path {fx} (unit '
                              f'sublst_pinned_register) - the switch would leave them reading the new version')
            u2.note('pinned pages registered and built at the fixed path: '
                    + ', '.join(f'{k} ({st["served"][k][0]})' for k in sorted(st['served'])))
            u2.add_output(fx, 'pinned_version_pages', pages=pinned_files(fixed), registry=_register_dir(plan))
            if u2.failed_tests():
                raise Refusal('the registry does not name the fixed path for every pinned page: '
                              + '; '.join(t.get('detail') or '' for t in u2.failed_tests())[:600])
        except Exception as e:
            move_back(e)
            raise
    return u2


def _register_dir(plan):
    from exopipe.phase3.lib.serve import register
    return register.registry_dir(plan)


COALESCED_STAGES = ('build', 'start')     # an invocation with either goes through the run's coalescing slot


def _fresh_plan(args, run_):
    """The plan made again (a follow-up build pins its inputs at its own start: the LST runs placed by then)."""
    from exopipe.phase3.lib.serve import plan as planmod
    plan = planmod.make(args, run_.out_root)
    if plan.gates:
        raise Refusal('; '.join(f'{g}: {m}' for g, m in plan.gates))
    plan.items, plan.follow_up = epoch_items(args), True      # item_supersession: a follow-up is not the item's own
    return plan


def run(args, run, plan, stages):
    """THE COALESCING BUILDER around build_and_serve (module text). Without build and start (page-index, retire, hub, verify
    alone) the stages run directly."""
    if 'start' in stages:                              # the pointer-readers gate, before any write (pointer_readers)
        bad = pointer_readers(plan)
        if bad:
            raise Refusal(readers_refusal(plan, bad))
    plan.items, plan.follow_up = epoch_items(args), False    # the build's F2 check (item_supersession)
    if not set(COALESCED_STAGES) & set(stages):
        return build_and_serve(args, run, plan, stages)
    return coalesced(args, run, plan, stages, build_and_serve)


def coalesced(args, run, plan, stages, body):
    """``body(args, run, plan, stages)`` through the coalescing slot of plan.U (lib/serve/coalesce.py): run now, or - when
    another builder of U runs - left to its follow-up (unit <tier>_<run>_coalesced, no-input: exit 3); each follow-up makes
    the plan again (_fresh_plan). The deep tier's versioned publish takes the same slot (lib/serve/deep.py)."""
    from exopipe.phase3.lib.serve import coalesce
    versions._guard(plan.U, 'the coalescing slot of')
    slot = coalesce.slot_for(plan.U)
    versions._guard(slot.d, 'the coalescing slot')       # its request, journal and builder files (G23)
    plans, failed = [plan], []

    def build():
        try:
            body(args, run, plans.pop() if plans else _fresh_plan(args, run), stages)
        except Exception as e:                         # re-raised below once the slot is released (drain records it)
            failed.append(e)
            raise
        return 0
    res = slot.submit(build, note=f'serve --tier {plan.tier} {run.run_id}')
    builds = res.get('builds') or []
    if len(builds) > 1:
        print(f'serve: coalescing builder of {plan.U}: {len(builds)} builds (this invocation\'s and {len(builds) - 1} '
              f'follow-up(s) requested while it built); slot {slot.d}', flush=True)
    if failed:
        raise failed[0]
    if res['status'] in ('coalesced', 'covered'):
        with run.unit(f'{plan.tier}_{plan.run_name}_coalesced', stage='coalesce', tier=plan.tier, slot=slot.d) as u:
            b = res.get('builder') or {}
            u.meta['coalesce'] = {'status': res['status'], 'builder': b}
            raise NoInput(f'COALESCED ({res["status"]}): ' + (
                f'a build of {plan.U} runs (pid {b.get("pid")} on {b.get("host")}, since {b.get("utc")}); it builds once more '
                f'after its build ends, beginning after this request (slot {slot.d})' if res['status'] == 'coalesced' else
                f'another builder\'s build of {plan.U}, begun after this request, served it (slot {slot.d})'))
    return None


def build_and_serve(args, run, plan, stages):
    S = _CFG().serve
    state = flow.new_state()
    together = {'carry', 'swap', 'start'}
    if (together & set(stages)) and not together <= set(stages):
        raise Refusal('sub-LST: carry, swap and start run only together (the journal lines written between the copy and '
                      'the swap are appended at the swap, sublst_cumulative.sh:106-120)')
    with build_lock(plan):
        recover_placed(plan)
        if set(stages) & set(COALESCED_STAGES):        # an owed journal catch-up first: no build or switch before it
            if flow.halts(catchup_stage(run, plan), 'catch-up', need_done=True):
                return
        # each stage runs only after the previous one ended done (flow.halts; G11: a refused build, views or test leaves
        # the served product and its four servers untouched - nothing is swapped in, sublst_cumulative.sh:26-74)
        if 'build' in stages:
            if flow.halts(build_stage(run, plan), 'build', need_done=True):
                return
        if 'views' in stages:
            if flow.halts(views_stage(run, plan, state), 'views', need_done=True):
                return
        elif 'test' in stages or 'start' in stages:
            rec = flow.require_done(run, f'sublst_{plan.run_name}_views', 'the sub-LST views')
            state['refused'].update((rec.get('meta') or {}).get('refused_pages') or {})
        B = build_dir(plan)
        if 'test' in stages:
            if flow.halts(flow.test_stage(run, plan, state, f'sublst_{plan.run_name}_test', root=B), 'test'):
                return
        elif 'start' in stages:
            exp, refused = flow.expected_from_record(run, f'sublst_{plan.run_name}_test', 'start')
            state['expected'].update(exp)
            state['refused'].update(refused)
        if 'start' in stages:
            if flow.halts(carry_swap_stage(run, plan, state), 'carry+swap', need_done=True):
                return
            try:                                       # page text: never halts the serve (sublst_cumulative.sh:295-300)
                page_context_stage(run, plan, root=state['version'].run)
            except Exception as e:                     # the unit is recorded 'error' (the serve exits 1 at the end); the
                print(f'serve: PAGE-CONTEXT FAILED ({type(e).__name__}: {str(e)[:300]}) - the serve continues without the '
                      f'page text', file=sys.stderr)   # pages are still registered, as production's `|| say` does
            if flow.halts(repoint_stage(run, args, plan, state), 'repoint', need_done=True):
                return                                 # the pinned pages first (U adopted, they read its fixed path)
            if flow.halts(switch_stage(run, plan, state), 'switch', need_done=True):
                return
            flow.start_stage(run, plan, state)        # U's page index: the version's, built before the switch (kept)
        elif 'page-index' in stages:
            if flow.halts(flow.page_index_stage(run, plan, 'sublst'), 'page-index'):
                return
        if 'retire' in stages:
            if flow.halts(retire_stage(run, plan, args), 'retire'):
                return
    if 'hub' in stages and not getattr(args, 'no_hub', False):
        flow.hub_stage(run, plan, state, remove=S.HUB_REMOVE_TIERS.get('sublst', ()))
    if 'verify' in stages:
        flow.verify_stage(run, plan)
        with run.unit(f'sublst_{plan.run_name}_verify_product', stage='verify', tier='sublst') as u:
            u.add_output(plan.U, 'sublst_cumulative')


def planned_writes(plan):
    """[(path, what)]: where a serve of ``plan`` writes outside its own records (<out>/_records/serve), each guarded
    where it is written (G23). For a production plan these are the roots of the allowance key 'serve:sublst:replace'
    (paths.PRODUCTION_WRITES_ALLOWED, _OPS_FILES; tests/test_serve_sublst_replace.py); the dry run prints each with
    its verdict. Not listed: the build's reader hold on each LST run's version (versions.pinned -> versions.hold, a
    lease file in that version's holds directory, removed after the merge), which no guard checks - the lease every
    reader of a version takes (the review servers' page backends too); the key does not open the LST runs."""
    from exopipe.phase3.lib.serve import register
    S = _CFG().serve
    out = [(build_lock_path(plan), 'the build lock'),
           (build_dir(plan), 'the build directory (a stale one removed, then the merge, views, filters, TESS)'),
           (plan.U, 'the cumulative\'s pointer (a legacy run adopted before the first switch - repoint_stage - or at '
                    'it; the switch)'),
           (versions.root_of(plan.U), 'its versions root (versions, locks, holds, catch-up record, pointer log, slot)')]
    if plan.parity:
        return out
    out.append((os.path.join(scripts.ops_root(), 'sublst_cumulative.log'), 'the merge log (an exact OPS file)'))
    out.append((S.SUBLST_SCINT_CACHE, 'the scintillation index\'s shared cache'))
    out += [(os.path.join(plan.hub_dir, f), 'the review hub')
            for f in ('registry.json', 'index.html', '.registry.lock')]
    d = register.registry_dir(plan)
    out += [(os.path.join(d, f), 'the two-port registry (the four pages; the pinned pages re-registered at the '
                                 'adopted version, repoint_stage)')
            for f in (S.TWO_PORT_REGISTRY, S.TWO_PORT_REGISTERED, S.TWO_PORT_LOCK)]
    return out


def describe_gates(plan):
    """The read-only gates of the build stage, evaluated now for the dry run: G8 design-B grouping mix and G12."""
    from exopipe.phase3.lib.catalog import grouping_stage as _GS
    if _GS.mode().design_b:
        try:
            bad, tables, how = grouping_mix(plan.lsts)
            print('  G8 design-B grouping mix: ' + (
                f'ok ({len(how["certified"])} directory(ies) certified under the present table)' if not bad else
                'WOULD REFUSE - ' + '; '.join(f'{l}: {w}' for l, w in bad)[:3000]))
        except Exception as e:                     # noqa: BLE001 - the dry run reports, the build stage refuses
            print(f'  G8 design-B grouping mix: WOULD REFUSE - {type(e).__name__}: {str(e)[:500]}')
    from exopipe.phase3.lib.catalog import deep_omission as _DO
    try:
        rules = _DO.tenmin_rule_check(list(plan.lsts))
        print(f'  G12 size rule: ok ({", ".join(sorted(set(rules.values()))) or "no LST"} on every LST\'s search jobs)')
    except Exception as e:                         # noqa: BLE001
        print(f'  G12 size rule: WOULD REFUSE - {str(e)[:800]}')


def describe(plan, stages, args):
    print(f'  LST runs merged: {", ".join(lst_run(l) for l in plan.lsts) or "(none)"}')
    bad = generation_mix(plan.lsts)
    print('  G8 generation mix: ' + ('ok (every LST carries the window tie and fitted positions)' if not bad else
                                     'WOULD REFUSE - ' + '; '.join(f'{l}: {w}' for l, w in bad)))
    if 'build' in stages:
        plan.items, plan.follow_up = epoch_items(args), False
        try:
            why, meta = item_supersession(plan)
            print('  G8s supersession: ' + (f'WOULD END NO-INPUT - {why}' if why else
                                            '; '.join(f'{r["item"]}: {r["detail"]}' for r in meta.get('items') or [])
                                            or f'not compared ({meta["why"]})')[:1500])
        except Exception as e:                     # noqa: BLE001 - the dry run reports, the build stage refuses
            print(f'  G8s supersession: WOULD REFUSE - {str(e)[:800]}')
        describe_gates(plan)
    print(f'  build directory: {build_dir(plan)}; journals copied from {plan.U_src}')
    for line in versions.describe(plan.U):
        print(line)
    if 'start' in stages:
        print(f'  the swap places the build as a new version under {versions.root_of(plan.U)}; then on that version: page '
              f'context {scripts.SCRIPTS["page_context_tenmin"][0]} --workers {_CFG().serve.SUBLST_PAGE_CONTEXT_WORKERS} (page '
              f'text; a failure does not stop the serve), page index build_detections_index.py (a failure refuses the switch), '
              f'the seal; then {plan.U} switched to it (one atomic rename) and the pages registered')
    if 'retire' in stages:
        print(f'  retire: ' + ('the planned versions deleted (--retire-plan ' + args.retire_plan + ')'
                               if getattr(args, 'retire_plan', None) else
                               'a dry run, then its plan applied (--retire-apply)' if getattr(args, 'retire_apply', False)
                               else 'a DRY RUN (the plan written, nothing deleted)'))
    if os.path.isdir(plan.U or '') and ('start' in stages or 'page-index' in stages):
        print(flow.page_index_describe(plan.U))
    if 'start' in stages and not plan.parity:
        for line in removals_describe(plan):
            print(line)
    if 'start' in stages:
        for line in describe_repoint(plan):
            print(line)
    key = getattr(_CFG(), 'allow_key', None)
    print(f'  writes (each guarded where written, G23; allowance key {key!r}):')
    for path, what in planned_writes(plan) + [(os.path.join(plan.out, '_records', 'serve'), 'the run\'s records')]:
        print(f'    {"may write" if write_allowed(path) else "REFUSED  "} {path}  ({what})')
    print(f'  not guarded, outside the roots by design: the reader hold on each LST run\'s version during the build '
          f'(versions.pinned: a hold file in <LST run>.versions/<vid>/holds, removed after the merge - the lease every '
          f'reader of a version takes, the review servers too)')


def write_allowed(path):
    """May this run write ``path``: outside every production root and paths.OPS_ROOT always, else under its allowance
    (CFG.run_writes_allowed: the flag, or the run's key opens it)."""
    C = _CFG()
    ops = os.path.realpath(C.paths.OPS_ROOT).rstrip('/') + '/'
    if C.production_root_of(path) is None and not os.path.realpath(path).startswith(ops):
        return True
    return C.run_writes_allowed(path)
