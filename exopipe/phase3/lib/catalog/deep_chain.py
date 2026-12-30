"""The deep catalogue chain of `exopipe3 catalog --tier deep` (full mode; spec plan/specs/catalog.md).

Stages, in order (CFG.catalog.DEEP_STAGES): preflight (per-pass parent-catalogue snapshot), harvest, merge (merge gate +
staleness gate), pulsars (B-02 step 4: the cross-cell pulsar groups, under catalog_conform.MODE 'check' only), conform
('check': lib/catalog/conform_check.check; 'remove': ops/p3s2_conform.py), fitpos (fitted detection positions), multiples
(the detections the bright-source tables of multiples keep, lib/catalog/multiples_tables.py), select (selection, ephemeris filter, split), associate
(one unit per catalogue key: association, identity merge, E statistic, promotion, unique J-names), fork (multiples, one
unit per Stokes), union, identity, localize, list (the deep transient list). `exopipe3 forced` runs between fork and
union (it writes forced_* columns into the tier survivors in place), so a plain run stops after the fork
(CFG.catalog.DEEP_DEFAULT_UNTIL) and `--from union` finishes the pass.

How it differs from ops/p3s3_pass.sh + ops/fork_serve_p3s5_20261008.sh (which it replaces; their shell logic is ported
here, the modules are called IN PLACE unchanged, DESIGN 11.1):
- every stage is a unit with a run record; a stage reads only the files its predecessors' records list and refuses
  unless those records are current (lib/catalog/deep_records.py) - no glob decides an input (D9); a stage whose
  in-place module globs is preceded by a check that the glob would read exactly the recorded files;
- every stage writes a fresh directory: its stage directory <out>/_records/catalog/<label>/stage_<name>/ (stage.json,
  copies of the files a later stage rewrites in place) and, where the stage builds a product directory wholesale
  (source_catalogs_<K>, fork_<S>, the union files, the localization tables), the previous pass's copy is moved aside to
  <out>/_records/catalog/<label>/_superseded/<run id>/ first, so no previous-pass file survives a stage (D10);
- the chain stops at the first stage that does not end done (exit 2 refused, 1 error); exit codes, never log lines;
- outside the production roots the side effects are redirected: the staleness gate edits a COPY of the search state,
  the parent snapshot goes under --out, the harvest (which writes the production collect root) refuses;
- parent catalogues are built ONLY by `exopipe3 masters --tier deep --stages sources` (refactor decision 2026-10-13):
  preflight assembles the per-pass snapshot of the current ones (ops/p3s5_parent_union.py, read-only on its sources)
  and refuses, naming that command, when an installed cell has none (fork_serve_p3s5_20261008.sh ran ops/p3s5_parents.py);
- every in-place module runs through core.legacy.run (site interpreter catalog.DEEP_PYTHON, inherited P3_* cleared, parity
  guard in the child, child code fingerprint in the unit record) with the stage's environment set explicitly.
"""
import contextlib
import csv
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque

from exopipe.phase3.core import legacy, placement, record
from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.catalog import deep_binding, deep_ported, deep_records

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CHECK_MODULE = 'exopipe.phase3.lib.catalog.conform_check'   # B-02 steps 2 and 4 (catalog_conform.MODE 'check')
CHECK_HOLD_NOTE = 'deep conform check: the served state'     # the note and kind of the check's hold of the served
CHECK_HOLD_KIND = 'deep-conform-check'                       # version (versions.hold; retention names a dead one)
ENV_PREFIXES = ('P3S', 'FORK_', 'BDSF_')   # module switches blanked in the child unless the stage sets them (core.legacy.run
                                           # also clears runner.CHILD_ENV_CLEAR_PREFIXES; BDSF_ is not among those)
CACHES = ('frame_times.csv', 'frame_beam_ratio.csv', 'frame_beam_bmaj.csv', 'fit_positions_cache.csv', 'stale_attempts.csv')
DEEP_SECTIONS = ('catalog', 'catalog_merge', 'catalog_conform', 'catalog_fitpos', 'catalog_select', 'catalog_associate',
                 'catalog_fork', 'catalog_identity', 'catalog_localize', 'astrometry', 'fitting')
# The keys of the catalog sections the deep chain USES: its own orchestration and the values it passes to the in-place
# modules (environment / arguments). Every other key of these sections documents a literal inside an in-place module (or a
# value of another tier): an override of it (or of its 'deep'/'fork' entry) would change nothing in the deep chain while the
# record claimed it did, so the first unit refuses it (spec 1.3 item 5). Overrides of 'sublst'/'snapshot' entries are left
# to the tier modules.
LIVE_KEYS = {
    'catalog': ('DEEP_RUN_LABEL', 'DEEP_LABEL_PREFIX', 'DEEP_FORK_SKIP_PREFIX', 'DEEP_STATE_DIR', 'DEEP_PARENT_SNAPSHOT',
                'DEEP_PARENT_TEST_SAMPLE', 'INSTALL_LOCK', 'DEEP_STAGES', 'DEEP_DEFAULT_UNTIL', 'DEEP_ASSOC_KEYS',
                'DEEP_ASSOC_WORKERS', 'DEEP_MERGE_COPY_WORKERS', 'DEEP_LOG', 'DEEP_PYTHON', 'PARENTS_COMMAND', 'BINDING_CHECK',
                'FORCED_STEP'),
    'catalog_merge': ('HARVEST_STOKES', 'HARVEST_SSH_SLEEP_S', 'HARVEST_DEST_ROOT', 'UNHARVESTED', 'TEST_BACKING_KEYS'),
    'catalog_conform': ('SIZE_STEP', 'TABLE_ELEV', 'MODE', 'DEEP_ELEV_EPOCH',   # MODE, DEEP_ELEV_EPOCH: B-02 steps 2 and 4 (the
                        'DEEP_ELEV_FUNCTION',                                   # (and the floor's function, 2026-12-19)
                        'CONFORM_AXIS_UNDER_RULE'),                             # check judges with the epoch; 'remove' must name
                                                                                # production's, first_unit_gates); the axis step on
                                                                                # attempts under the size / axis rule (size_rule)
    'catalog_fitpos': ('NPROC', 'ZERO_STAT_ERROR'),       # ZERO_STAT_ERROR: read by the fitted_catalog content test of the fitpos stage
    'catalog_select': ('PARENT_EXCLUSION', 'VERDICT_INPUT'),
    'catalog_associate': (),
    'catalog_fork': ('STOKES', 'NPROC', 'N_RANDOM', 'TABLES_SOURCE_DIR'),
    'catalog_identity': ('UNION_TIERS', 'UNION_KINDS'),
    'catalog_localize': ('LIST_NAME',),
}
OTHER_TIER_ENTRIES = ('sublst', 'snapshot')


def dead_overrides(cfg):
    """Overrides of keys of the catalog sections the deep chain does not use (see LIVE_KEYS)."""
    from exopipe.phase3.config import _parse_key
    out = []
    for o in cfg.overrides:
        sec, key, path = _parse_key(o[0])
        if sec not in LIVE_KEYS or key in LIVE_KEYS[sec]:
            continue
        if path and path[0] and path[0][0] in OTHER_TIER_ENTRIES:
            continue
        out.append(o[0])
    return out


# in-place scripts of each stage (their sha1 goes into the record: code identity for --resume, DESIGN 11.5)
SCRIPTS = {
    'preflight': ('p3s5_parent_union.py',),
    'harvest': ('p3s3_sources.py',),
    'merge': ('p3s3_merge.py', 'p3s3_sources.py', 'p3s3_stale_exclusions.py'),
    'pulsars': ('gate_inputs.py', 'p3s3_astrom.py', 'source_localization.py'),      # imported by lib/catalog/conform_check
    'conform': ('p3s2_conform.py', 'gate_inputs.py', 'p3s3_astrom.py', 'source_localization.py'),
    'fitpos': ('deep_fit_positions.py', 'deep_forced_radio.py'),
    'multiples': ('deep_fit_positions.py', 'deep_forced_radio.py'),   # its own rows' fitted positions
    'select': ('select_v3.py', 'p3s2_ephem_filter.py'),
    'group': (),                    # lib/catalog/grouping_stage.py (design B; no in-place module but astrom_frame's mapping)
    'associate': ('build_source_catalogs_v3.py', 'p3s3_astrom.py', 'select_v3.py'),
    'fork': ('multiples_fork.py', 'p3s2_conform.py', 'gate_inputs.py', 'select_v3.py', 'p3s2_ephem_filter.py',
             'build_source_catalogs_v3.py', 'p3s3_repeat_shuffle.py'),
    'union': (),
    'identity': ('p3s3_identity.py',),
    'localize': ('build_localizations.py', 'source_localization.py'),
    'list': ('p3s2_transient_list.py', 'gate_inputs.py'),
}


def utcnow():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def ops_root(cfg):
    """The exopipe_ops root of the in-place modules: the site's legacy code root (core.env.legacy_root)."""
    from exopipe.phase3.core import env as core_env
    try:
        return core_env.legacy_root('exopipe_ops').rstrip('/')
    except KeyError as e:
        raise Refusal(f'{e} (EXOPIPE3_SITE): the deep chain calls the exopipe_ops modules in place')


def python_for(cfg):
    """The interpreter of the in-place calls: the site PYTHON key catalog.DEEP_PYTHON (refuses when absent)."""
    return legacy.interpreter(cfg.catalog.DEEP_PYTHON)


def leftover_check_holds(P):
    """[(hold file, holder)] of the version the deep run's pointer ``P`` serves that a conform check took (its kind
    CHECK_HOLD_KIND) and whose holder no longer runs (versions.alive: its pid with its start time on this host, its
    lease on another): the leftovers of a crashed check (a hold is removed on every other exit: versions.hold's
    finally, SIGTERM a KeyboardInterrupt in the CLI). retire() does not count them and names them in a retire reason;
    the chain names them in the unit and removes them before it holds the version again."""
    from exopipe.phase3.lib.serve import versions as V
    v = V.served(P)
    return [(p, h) for p, h in v.holds() if h.get('kind') == CHECK_HOLD_KIND and not V.alive(h)] if v else []


def _rows_n(path):
    with open(path, newline='') as f:
        return max(0, sum(1 for _ in csv.reader(f)) - 1)


def unconverted_refusal(U, label, night=None):
    """The refusal of the option B all-nights pass on a deep run that is not converted (OPTB_CATALOG_PLAN;
    incremental_deep FIRST_RUN: the convert comes before the pass), else None. The pass under catalog_conform.MODE
    'check' (the judge-again, lib/catalog/conform_check) whose output ``U`` (the run directory cli resolved:
    versions.writer_out) is a run that serve --tier deep converts (versions.convertible: a versions root or writer lock
    beside it, or a run in the deep served-run root) - its pointer was never made, so the pass would rewrite the served
    run in place while its pages read it. Not refused: a night pass (``night``: its own night directory), a pass under
    MODE 'remove' (production's in-place pass, its parity), a run no serve converts (a test or parity --out), and the
    work directory of a converted run (cli's --out of a pointer): no versions root or lock lies beside it, so it is not
    convertible."""
    from exopipe.phase3.lib.catalog import conform_check as CC
    from exopipe.phase3.lib.serve import versions
    if night:
        return None
    try:
        if CC.conform_mode() != 'check':
            return None
    except RuntimeError:
        return None                 # an unknown mode refuses at the first unit (first_unit_gates)
    if not versions.convertible(U):
        return None
    from exopipe.phase3.lib.serve import deep as serve_deep       # its words, the serve's (deep.CONVERT_FIRST)
    return (f'the all-nights deep pass (catalog_conform.MODE \'check\', option B) writes {U}, a deep run that is not '
            f'converted - ' + serve_deep.CONVERT_FIRST.format(label=label))


def judged_again_refusal(rec, mode, fork_on, multiples_rule):
    """Why the merge refuses attempts whose size / axis record is ``rec`` (size_rule.one_rule_of), or None: Stokes V attempts
    searched under a superseded product (size_rule.judged_again) hold detections over the present limits, and only the check
    judges them again. Production's conformance (catalog_conform.MODE ``mode`` 'remove') and its multiples fork (``fork_on``, and
    ``multiples_rule`` not 'one-rule') read the ledgers and the as-run rows themselves and would serve those detections."""
    from exopipe.phase3.lib.search import size_rule as SZ
    old = SZ.record_of(rec, 'V').get('judged_again')
    if not old or not (mode == 'remove' or (fork_on and multiples_rule != 'one-rule')):
        return None
    return (f'{sum(old.values())} Stokes V attempt(s) were searched under a superseded size product '
            f'({", ".join(m[:12] for m in old)}), whose detections only the check judges again: '
            + ("production's p3s2_conform.py (catalog_conform.MODE 'remove')" if mode == 'remove' else
               f"production's multiples_fork.py (catalog_grouping.MULTIPLES_RULE {multiples_rule!r})")
            + ' would serve the ones over the present Stokes V limits')


class DeepRun:
    """One invocation of the deep chain over a selected stage range."""

    def __init__(self, args, run, stages):
        from exopipe.phase3.config import CFG
        self.cfg = CFG
        c = CFG.catalog
        self.args, self.run = args, run
        self.stages = list(stages)
        self.first_stage = self.stages[0]
        self.label = args.run_label
        self.low = self.label.lower()
        self.U = os.path.abspath(run.out_root)
        # THE NIGHT PASS of the per-hour deep catalog (lib/catalog/incremental_deep.py; design ROW64 option A): the stages
        # preflight..select on ONE night's rows, read through a view of the hour's published attempts cut to the night (a
        # collect root of its own, night_view.build_deep), the pulsar stage joined by the all-nights pass's frozen evidence.
        # The three options come together; the run directory is the night's own (never a production pass: no harvest pulls,
        # no install lease, the parents given)
        self.night = getattr(args, 'deep_night', None) or None
        self.frozen_from = getattr(args, 'deep_frozen_from', None) or None
        self.view_root = getattr(args, 'deep_view', None) or None
        if not (bool(self.night) == bool(self.frozen_from) == bool(self.view_root)):
            raise ValueError('the deep night pass takes --deep-night, --deep-frozen-from and --deep-view together '
                             '(lib/catalog/incremental_deep.py passes them)')
        if self.night and args.deep_parents in (None, '', 'snapshot'):
            raise ValueError('the deep night pass reads the parent snapshot of the all-nights pass (--parents DIR); it never '
                             'assembles one')
        self.prod = CFG.production_root_of(self.U) is not None and not self.night
        self.dry = run.dry_run
        from exopipe.phase3.core import env as core_env
        self.host = core_env.host()          # short host name (the harvest compares it with the published node names)
        self.label_dir = os.path.join(self.U, '_records', 'catalog', self.label)
        self.sup_root = os.path.join(self.label_dir, '_superseded', run.run_id)
        self.log = os.path.join(self.U, c.DEEP_LOG)
        st = [s.strip() for s in (args.stokes or 'V,I').split(',') if s.strip()]
        bad = [s for s in st if s not in ('V', 'I')]
        if bad:
            raise ValueError(f'--stokes {args.stokes}: V and/or I')
        self.stokes = tuple(s for s in ('V', 'I') if s in st)
        self.partial_stokes = self.stokes != ('V', 'I')
        self.deep_label = self.label.startswith(c.DEEP_LABEL_PREFIX)
        self.fork_on = not self.label.startswith(c.DEEP_FORK_SKIP_PREFIX)
        self.keys = [K for K in c.DEEP_ASSOC_KEYS if K[0] in self.stokes]
        self.fork_stokes = [S for S in CFG.catalog_fork.STOKES if S in self.stokes]
        self.group_stokes = [S for S in CFG.catalog_fork.STOKES if S in self.stokes]     # V first, as the fork (item F.3);
        # st_group runs them in THE NAMING RULE's order (grouping_stage.naming_order: I first when both are grouped)
        self.grouped_det = {}                   # {S: det} grouped in this invocation (the cross-Stokes link's have=)
        self.ts = time.strftime('%Y%m%dT%H%M', time.gmtime())
        self.lock_fd = None
        self.checked_first = False
        self.binding = None
        self._cell_filter()
        self._build_graph()

    # ---- graph ------------------------------------------------------------------------------------------------------
    def u(self, stage, key=None):
        return f'{self.label}.{stage}' + (f'.{key}' if key else '')

    def _build_graph(self):
        c = self.cfg
        u = self.u
        from exopipe.phase3.lib.catalog import grouping_stage as GS      # item F.3 (WAVE2 GROUPING): the mode decides the graph
        try:
            self.grouping_mode = GS.mode(c)
        except GS.StageRefusal as e:
            raise Refusal(str(e)) from None
        self.design_b = self.grouping_mode.design_b
        keys_all = list(c.catalog.DEEP_ASSOC_KEYS)
        from exopipe.phase3.lib.catalog import multiples_tables as MT
        try:                                           # the multiples' own bright-source tables: the stage 'multiples' writes the
            self.multiples_on = self.deep_label and self.design_b and MT.active(c)       # catalog the selection reads
        except MT.TablesRefused as e:
            raise Refusal(str(e)) from None
        self.sel_pred = u('multiples') if self.multiples_on else u('fitpos') if self.deep_label else u('conform')
        forks = [u('fork', S) for S in c.catalog_fork.STOKES] if self.fork_on else []
        check = c.catalog_conform.MODE == 'check'      # B-02 steps 2 and 4: the check reads the pulsar stage's catalogue
        self.preds = {u('preflight'): [], u('harvest'): [], u('merge'): [u('harvest')],
                      u('pulsars'): [u('merge'), u('preflight'), u('harvest')],
                      u('conform'): ([u('pulsars'), u('merge'), u('preflight'), u('harvest')] if check
                                     else [u('merge'), u('preflight')]), u('fitpos'): [u('conform')],
                      u('multiples'): [u('fitpos'), u('conform')],
                      u('select'): [self.sel_pred],
                      u('union'): [u('associate', K) for K in c.catalog_identity.UNION_TIERS],
                      u('identity'): [u('union')] + [u('associate', K) for K in keys_all] + forks,
                      u('localize'): [u('identity')],
                      u('list'): [u('localize'), u('identity'), self.sel_pred]}
        for S in c.catalog_fork.STOKES:       # item F.3: the grouping of every detection of the Stokes, before the builder
            self.preds[u('group', S)] = [u('select'), self.sel_pred]
        for K in keys_all:
            # WAVE2 GROUPING: under design B the builder reads its Stokes' grouping (production: no group unit is read)
            self.preds[u('associate', K)] = [u('select'), u('merge')] + ([u('group', K[0])] if self.design_b else [])
        for S in c.catalog_fork.STOKES:
            self.preds[u('fork', S)] = [u('conform'), u('merge'), u('preflight')]
        self.units = list(self.preds)
        self.chain = deep_records.Chain(self.U, self.label, self.units, self.preds,
                                        may_be_noinput=[u('associate', K) for K in keys_all]
                                        + [u('fork', S) for S in c.catalog_fork.STOKES] + [u('fitpos'), u('pulsars'), u('multiples')]
                                        + [u('group', S) for S in c.catalog_fork.STOKES],
                                        forced_step=c.catalog.FORCED_STEP)

    def _cell_filter(self):
        """--cells / --exclude-cells / --lsts on the deep tier: a TEST filter of the published lists the merge reads
        (spec 1.1; the rule of ops/multiples_fork.py:61-67 FORK_TEST_CELLS), only with --out outside every production root."""
        from exopipe.phase3.core import cells as C
        a = self.args
        self.cells = set(C.expand_cells(a.cells)) if getattr(a, 'cells', None) else None
        self.xcells = set(C.expand_cells(a.exclude_cells)) if getattr(a, 'exclude_cells', None) else set()
        self.lsts = set(C.expand(a.lsts, universe=C.LSTS, kind='LST')) if getattr(a, 'lsts', None) else None
        self.filtered = bool(self.cells or self.xcells or self.lsts)

    def keep_cell(self, cell):
        if self.cells is not None and cell not in self.cells:
            return False
        if cell in self.xcells:
            return False
        if self.lsts is not None and cell.split('_')[0] not in self.lsts:
            return False
        return True

    # ---- paths and environment ----------------------------------------------------------------------------------------
    @property
    def ops(self):
        return ops_root(self.cfg)

    @property
    def py(self):
        return python_for(self.cfg)

    def script(self, name):
        return os.path.join(self.ops, name)

    def prod_state_dir(self):
        return self.cfg.catalog.DEEP_STATE_DIR.format(ops_root=self.cfg.paths.OPS_ROOT, label_lower=self.low)

    def state_dir(self):
        """The chain's OWN search state (published lists by the shared resolver, markers the staleness gate drops), in
        production too: v2 never writes production's state under paths.OPS_ROOT (prod_state_dir, read only), which no
        production-writes allowance covers (config/shared.py PRODUCTION_WRITES_ALLOWED)."""
        return os.path.join(self.U, '_state', f'{self.low}_state')

    def published_by_resolver(self):
        """({S: {cell: (node, att, dir)}}, [why not settled]): the published attempt of every (cell, Stokes) by THE shared
        resolver (deep_omission.published_attempts over every collect root's register, search_roots, and production's), the
        resolver the deep omission uses, so the merge and the omission take the same attempt. The --cells filter applies.
        Refuses (Refusal) when the resolver's production register is not this chain's search state, or an attempt is not
        <R>/<label>_collect_<node>/attempts/<cell>_<S>_<att> under a catalog.COLLECT_ROOTS root R (production's
        p3s3_sources.py could not name it)."""
        from exopipe.phase3.lib.catalog import deep_omission as DO
        c = self.cfg
        if self.night:                          # the night pass: the attempts of its view (the resolver's, when it was built)
            return self.view_attempts(), []
        roots = DO.search_roots(None)
        coll = [os.path.normpath(r) for r in c.catalog.COLLECT_ROOTS]
        out, bad = {}, []
        for st in c.catalog_merge.HARVEST_STOKES:
            reg, mine = DO.production_register(st), os.path.join(self.prod_state_dir(), f'published_{st}.csv')
            if os.path.normpath(reg) != os.path.normpath(mine):
                raise Refusal(f'the shared resolver reads production\'s register {reg} (paths.OPS_ROOT / search_run.REGISTER) but '
                              f'this chain\'s search state is {mine} (catalog.DEEP_STATE_DIR, label {self.label}): the merge '
                              f'and the omission would not take the same attempts')
            m = out.setdefault(st, {})
            for cell, (d, why) in DO.published_attempts(st, roots).items():
                if self.filtered and not self.keep_cell(cell):
                    continue
                if d is None:
                    bad.append(why)
                    continue
                d = os.path.normpath(d)
                base, coll_node = os.path.basename(d), os.path.basename(os.path.dirname(os.path.dirname(d)))
                pre, cpre = f'{cell}_{st}_', f'{self.low}_collect_'
                if (not base.startswith(pre) or not coll_node.startswith(cpre)
                        or os.path.basename(os.path.dirname(d)) != 'attempts'
                        or os.path.dirname(os.path.dirname(os.path.dirname(d))) not in coll):
                    raise Refusal(f'the published attempt {d} of {cell} Stokes {st} is not <root>/{cpre}<node>/attempts/'
                                  f'{pre}<att> under a catalog.COLLECT_ROOTS root {list(c.catalog.COLLECT_ROOTS)}: '
                                  f'production\'s p3s3_sources.py cannot name it')
                m[cell] = (coll_node[len(cpre):], base[len(pre):], d)
        return out, bad

    def view_attempts(self):
        """{S: {cell: (node, att, view dir)}} of the night pass's view (night_view.build_deep's manifest)."""
        from exopipe.phase3.lib.catalog import night_view as NV
        try:
            with open(os.path.join(self.view_root, NV.MANIFEST)) as f:
                rec = json.load(f)
            out = {}
            for a in rec['attempts'].values():
                out.setdefault(a['stokes'], {})[a['cell']] = (a['node'], a['att'], os.path.normpath(a['view']))
        except (OSError, ValueError, KeyError) as e:
            raise Refusal(f'the night view {self.view_root} has no readable {NV.MANIFEST} ({e})')
        if rec.get('kind') != 'deep' or rec.get('night') != self.night or rec.get('label') != self.label:
            raise Refusal(f'the night view {self.view_root} is not a deep view of night {self.night} under label {self.label}')
        return out

    def left_out_attempts(self):
        """A night pass's CC.LEFT_OUT_ATTEMPTS, written in the run directory from its view's `left_out` (the hour's
        published attempts without a frame of the night, night_view.build_deep): the conform check judges their refusal
        rows of the night too. None in any other pass."""
        if not self.night:
            return None
        from exopipe.phase3.lib.catalog import conform_check as CC
        from exopipe.phase3.lib.catalog import night_view as NV
        try:
            with open(os.path.join(self.view_root, NV.MANIFEST)) as f:
                left = json.load(f)['left_out']
            atts = [dict(cell=a['cell'], stokes=a['stokes'], node=a['node'], att=a['att'], dir=a['dir'])
                    for _k, a in sorted(left.items())]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise Refusal(f'the night view {self.view_root} has no readable left_out in {NV.MANIFEST} ({e})')
        p = os.path.join(self.U, CC.LEFT_OUT_ATTEMPTS)
        CC.write_left_out(p, atts, self.night)
        return p

    def parent_dir(self):
        return self.chain.meta(self.u('preflight'), 'parent_dir')

    def _gate_unions(self, u, dirs):
        """The parent-union digest gate (core/manifest.gate_pinned) on the pinned unions among ``dirs``; refuses the unit."""
        from exopipe.phase3.core import manifest as MF
        try:
            MF.gate_pinned(dirs, cfg=self.cfg)
        except MF.ManifestRefusal as e:
            u.refuse(f'parent union digest gate: {e}')

    def env(self, extra=None, state_dir=None, parent_dir=None):
        """(full environment for a non-legacy child (rsync), the stage's own values for core.legacy.run). The production
        pass exports, for every stage (ops/fork_serve_p3s5_20261008.sh:31-32): P3S_LABEL P3_CADENCE=deep P3_TABLE_ELEV=1
        P3_PARENT_DIR FORK_NPROC (NUMPY_MADVISE_HUGEPAGE=0 comes from core.legacy.run). The values the modules would take
        from their own defaults are set explicitly (each equals the default the binding check verified): the collect
        roots and state dir (ops/p3s3_sources.py), the roots map (ops/p3s2_frames.py), the run dir (ops/p3s2_ephem_filter.py,
        ops/multiples_fork.py), the fork knobs. core.legacy.run clears inherited P3_*; any other inherited P3S*/FORK_*/
        BDSF_* variable is blanked here (every module reads those through `.get(X) or default`, or not at all)."""
        c = self.cfg
        own = {k: '' for k in os.environ if k.startswith(ENV_PREFIXES)}
        own.update({'P3S_LABEL': self.label, 'P3_CADENCE': 'deep',
                    'P3_TABLE_ELEV': '1' if c.catalog_conform.TABLE_ELEV['deep'] else '0',
                    'P3S3_COLLECT_ROOTS': ':'.join(self.collect_roots()),
                    'P3S3_STATE_DIR': state_dir or self.state_dir(),
                    'P3S2_ROOTS_CSV': c.catalog.DEEP_ROOTS_CSV, 'P3S_RUN_DIR': self.U,
                    'FORK_RUN_DIR': self.U, 'FORK_OUT_DIR': self.U, 'FORK_TEST_CELLS': '',
                    'FORK_NPROC': str(c.catalog_fork.NPROC), 'FORK_N_RANDOM': str(c.catalog_fork.N_RANDOM),
                    'FORK_TABLES_DIR': c.catalog_fork.TABLES_SOURCE_DIR})
        par = parent_dir or (self.parent_dir() if hasattr(self, 'chain') else None)
        if par:
            own['P3_PARENT_DIR'] = par
        elif hasattr(self, 'chain'):            # the modules fall back to their default (catalog.DEEP_PARENT_DIR_DEFAULT)
            from exopipe.phase3.core import manifest as MF
            from exopipe.phase3.core.record import Refusal
            try:
                MF.gate_union(c.catalog.DEEP_PARENT_DIR_DEFAULT, cfg=c)
            except MF.ManifestRefusal as e:
                raise Refusal(f'parent union digest gate (catalog.DEEP_PARENT_DIR_DEFAULT): {e}')
        own.update(extra or {})
        full = {k: v for k, v in os.environ.items() if not k.startswith(ENV_PREFIXES + ('P3_',))}
        full.update({k: v for k, v in own.items() if v != ''})
        return full, own

    # ---- small helpers ----------------------------------------------------------------------------------------------
    def say(self, text):
        """A line in <run>/incremental.log, as the pass writes them (people read it; the record is the state)."""
        if self.dry:
            return
        os.makedirs(self.U, exist_ok=True)
        with open(self.log, 'a') as f:
            f.write(f'{time.strftime("%H:%M", time.gmtime())} {text}\n')

    def call(self, u, script, args, env, log, mode='a', cwd=None, keep=(), python=None, module=False):
        """Run one in-place exopipe_ops script (or, with module=True, a module of this package: B-02's conform_check)
        through core.legacy.run (output appended to ``log``, or ``log`` started afresh with mode 'w' as the pass's '>'
        redirects); the command, the stage environment, exit status, last line and the output lines matching ``keep`` go
        into the unit record. Returns (rc, tail, hits)."""
        own = env[1]
        os.makedirs(os.path.dirname(log), exist_ok=True)
        if mode == 'w':
            open(log, 'w').close()
        off = os.path.getsize(log) if os.path.exists(log) else 0
        if module:
            own = self.module_env(own)
        entry = {'script': script, 'args': [str(a) for a in args], 'env': own, 'cwd': cwd or self.U, 'log': log,
                 'started': utcnow()}
        res = legacy.run(script if module else self.script(script), list(args), python=python or self.cfg.catalog.DEEP_PYTHON,
                         env=own, cwd=cwd or self.U, log=log, unit=u, module=module)
        with open(log, 'rb') as f:
            f.seek(off)
            lines = [x for x in f.read().decode('utf-8', 'replace').splitlines() if not x.startswith('===== ')]
        hits = [x for x in lines if any(k in x for k in keep)]
        entry.update(rc=res.rc, finished=utcnow(), argv=res.argv, last=lines[-1] if lines else '', hits=hits[-40:])
        u.meta.setdefault('commands', []).append(entry)
        return res.rc, lines[-60:], hits

    def module_env(self, own):
        """The environment of a module child of this package (B-02's conform_check): the stage's, with the package on the
        child's path (as deep_step's engine child) and the run's config overrides, which the child applies (its CFG is
        built afresh) - one definition for the call and the dry-run plan."""
        from exopipe.phase3.lib.catalog import conform_check as CC
        return dict(own, PYTHONPATH=_PKG_ROOT + (os.pathsep + own['PYTHONPATH'] if own.get('PYTHONPATH') else ''),
                    **{CC.OVERRIDES_ENV: CC.forward_overrides(self.cfg)})

    def shell(self, u, argv, env, log):
        """A non-Python child (rsync of the harvest): plain subprocess, output appended to ``log``."""
        entry = {'argv': list(argv), 'env': env[1], 'log': log, 'started': utcnow()}
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, 'a') as lf:
            rc = subprocess.run(list(argv), env=env[0], stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        entry.update(rc=rc, finished=utcnow())
        u.meta.setdefault('commands', []).append(entry)
        return rc

    def collect_roots(self):
        """The roots the run's published attempts lie under: catalog.COLLECT_ROOTS; of a night pass its view alone, which
        holds each attempt cut to the night under the attempt's own name (night_view.build_deep)."""
        return [self.view_root] if self.night else list(self.cfg.catalog.COLLECT_ROOTS)

    def attempts(self, state, u=None, log=None):
        """ops/p3s3_sources.py <stokes...> run in place (core.legacy.run) with the stage environment: the published
        attempts, parsed from its own output (deep_ported.parse_sources_output). Without a unit (--dry-run) the output
        goes to a temporary file that is removed."""
        import tempfile
        c = self.cfg
        tmpd = None
        if log is None:
            tmpd = tempfile.mkdtemp(prefix='exopipe3_catalog_sources_')
            log = os.path.join(tmpd, 'sources.log')
        try:
            open(log, 'w').close()
            res = legacy.run(self.script('p3s3_sources.py'), list(c.catalog_merge.HARVEST_STOKES),
                             python=c.catalog.DEEP_PYTHON, env=self.env(state_dir=state)[1], cwd=self.U if
                             os.path.isdir(self.U) else None, log=log, unit=u)
            text = open(log, errors='replace').read()
        finally:
            if tmpd:
                shutil.rmtree(tmpd, ignore_errors=True)
        if res.rc != 0:
            raise Refusal(f'ops/p3s3_sources.py exit {res.rc}: {res.tail.splitlines()[-1:] if res.tail else ""}')
        return deep_ported.parse_sources_output(text, self.label, self.collect_roots())

    def move_aside(self, path, u=None):
        """Move a previous-pass product or stage dir out of the way (never deleted): <label>/_superseded/<run id>/<rel>."""
        if not os.path.lexists(path):
            return None
        rel = os.path.relpath(os.path.abspath(path), self.U)
        if rel.startswith('..'):
            raise Refusal(f'{path} is outside the run directory {self.U}: not moved')
        dst = os.path.join(self.sup_root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.rename(path, dst)
        if u is not None:
            u.meta.setdefault('superseded', []).append([os.path.abspath(path), dst])
        return dst

    def stage_dir(self, u, stage, key=None):
        d = os.path.join(self.label_dir, f'stage_{stage}' + (f'_{key}' if key else ''))
        self.move_aside(d, u)
        os.makedirs(d)
        u.meta['stage_dir'] = d
        return d

    def write_stage_json(self, d, **kw):
        record.atomic_write_json(os.path.join(d, 'stage.json'),           # the stage's run record, not a product
                                 dict(kw, run_dir=self.U, label=self.label, run_id=self.run.run_id, written=utcnow()),
                                 place=False)

    def out(self, u, path, cls=None, cache=False, test=True, **ctx):
        """Record an output: its fingerprint (files only - a directory's mtime moves whenever a later stage renames a
        file inside it, so a directory output is identified by the files recorded under it) and, with ``cls``, the
        output with its content tests."""
        p = os.path.abspath(path)
        if not os.path.isdir(p):
            u.meta.setdefault('out_fp', {})[p] = deep_records.out_fingerprint(p)
        if cache:
            u.meta.setdefault('caches', []).append(p)
        if cls:
            u.add_output(p, cls, test=test, **ctx)
        return p

    def copy(self, u, src, d, name=None):
        dst = os.path.join(d, name or os.path.basename(src))
        # copy2 keeps the source's times; the copy ends with the product's group, mode and ACL (the existing file's, or the
        # directory's rule for a new file), never the source's (core/placement.atomic; any exception removes the temporary file)
        with placement.atomic(dst) as tmp:
            shutil.copy2(src, tmp)
        u.meta.setdefault('copies', {})[os.path.basename(src)] = dst
        self.out(u, dst)
        return dst

    def scripts_sha1(self, stage):
        out = {}
        for n in SCRIPTS.get(stage, ()):
            p = self.script(n)
            out[n] = _sha1(p)[:12] if os.path.exists(p) else None
        return out

    # ---- first-unit gates (recorded in the first unit of the invocation) -----------------------------------------------
    def compute_binding(self):
        if self.binding is None:
            if self.cfg.catalog.BINDING_CHECK:
                res = deep_binding.check(self.cfg, self.ops)
            else:
                res = []
            self.binding = res
        return self.binding

    def first_unit_gates(self, u):
        res = self.compute_binding()
        u.meta['binding'] = {'checked': len(res), 'mismatch': [r['detail'] for r in res if not r['ok']],
                             'enabled': bool(self.cfg.catalog.BINDING_CHECK),
                             'bound_keys': len(deep_binding.bound_keys())}
        if self.checked_first:
            return
        self.checked_first = True
        bad = [r for r in res if not r['ok']]
        if bad:
            u.refuse('binding check: config does not match the in-place module(s): ' + '; '.join(r['detail'] for r in bad[:4])
                     + (f' (+{len(bad) - 4} more)' if len(bad) > 4 else ''))
        dead = dead_overrides(self.cfg)
        if dead:
            u.refuse(f'override of key(s) the deep chain does not use (they document literals inside the in-place modules '
                     f'or another tier): {dead} - the run would claim a value that was never used (spec 1.3 item 5)')
        ov = deep_binding.override_refusals(self.cfg)
        if ov:
            u.refuse(f'override of key(s) the in-place modules carry as literals: {ov} - an '
                     f'override would change nothing while the module carries its own value (spec 1.3 item 5); change '
                     f'the module (owning chat) or wait for absorption into lib/catalog')
        if self.filtered and self.prod:
            u.refuse('--cells/--exclude-cells/--lsts on the deep tier are a TEST filter: they need --out outside every '
                     'production root (a production pass never runs on a subset; ops/multiples_fork.py:61-67)')
        from exopipe.phase3.lib.catalog import conform_check as CC
        try:
            mode = CC.conform_mode()
        except RuntimeError as e:
            u.refuse(str(e))
        if mode == 'remove' and self.cfg.catalog_conform.DEEP_ELEV_EPOCH != 'mid-hour':
            u.refuse(f"catalog_conform.MODE='remove' runs production's ops/p3s2_conform.py, which judges the deep floor at the "
                     f"hour's middle; catalog_conform.DEEP_ELEV_EPOCH={self.cfg.catalog_conform.DEEP_ELEV_EPOCH!r} would be "
                     f"recorded but not applied - set it to 'mid-hour' with the mode (as the parity file does), or check")

    # ---- predecessor records ----------------------------------------------------------------------------------------
    def preds_current(self, u, unit):
        self.chain.reload()
        for pu in self.preds.get(unit, ()):
            ok, why = self.chain.check(pu)
            if not ok:
                u.refuse(f'predecessor record not current: {why} - re-run from stage {pu.split(".")[1]}')
            u.note(f'predecessor current: {why}')
        self.parents_unchanged(u)

    def parents_unchanged(self, u):
        """Every unit after the preflight hands the parent snapshot to production (P3_PARENT_DIR): it must still be what the
        preflight checked - the same files, the same sizes (parents_manifest.csv). The snapshot's directory fingerprint does
        not see a file truncated in place."""
        par, sd = self.chain.meta(self.u('preflight'), 'parent_dir'), self.chain.meta(self.u('preflight'), 'stage_dir')
        man = os.path.join(sd, 'parents_manifest.csv') if sd else None
        if not par or not man or not os.path.exists(man):
            return
        bad = deep_ported.parents_changed(par, man)
        if bad:
            u.refuse(f'the parent snapshot {par} changed since the preflight: '
                     + '; '.join(f'{os.path.basename(f)}: {why}' for f, why in bad[:12]) + (' ...' if len(bad) > 12 else '')
                     + ' - re-run from stage preflight')

    def ensure_master(self, u, want, stage):
        """<run>/master_catalog.csv must be the predecessor's recorded output ``want`` (its stage copy). When this stage
        starts the invocation, the copy is restored (the re-pass of ops/p3s3_pass.sh:32-36, P3S3_SKIP_MERGE=1, generalised
        to every stage after a rewrite); otherwise a difference means something outside the chain changed it: refused."""
        cur = os.path.join(self.U, 'master_catalog.csv')
        if os.path.exists(cur) and _sha1(cur) == _sha1(want):
            return
        if stage == self.first_stage:
            with placement.atomic(cur) as tmp:          # the run's table keeps its own group, mode and ACL, not the stage copy's
                shutil.copy2(want, tmp)
            u.note(f'restored master_catalog.csv from the recorded predecessor output {want}')
            self.say(f'{stage}: restored master_catalog.csv from {want} (re-pass)')
            return
        u.refuse(f'{cur} is not the predecessor output recorded in {want} (changed outside this chain)')

    def skip_if_valid(self, unit, stage):
        """--resume: skip a unit whose record is current, written from a clean tree with this config hash and these
        in-place scripts, and whose outputs pass their content tests now."""
        if not self.run.resume or self.dry:
            return False
        self.chain.reload()
        ok, why = self.chain.check(unit)
        rec = self.chain.get(unit)
        if not ok or rec is None or rec.get('status') != 'done':
            return False
        if str(rec.get('commit') or '').endswith('-dirty') or rec.get('config_hash') != self.run.config_hash:
            return False
        if (rec.get('meta') or {}).get('scripts') != self.scripts_sha1(stage):
            return False
        if stage == 'multiples' and rec['meta'].get('earlier') != [list(x) for x in self.earlier()]:
            return False                          # a night pass: another night was appended since
        from exopipe.phase3.core import record, validate
        ok, _why = record.code_current(rec)      # the branch's modules and the in-place children's code, as now (2026-10-15)
        if not ok:
            print(f'{unit}: not resumed ({_why})', file=sys.stderr)
            return False
        for o in rec.get('outputs', []):
            if not os.path.exists(o['path']) or any(not r['passed'] for r in validate.run(o['class'], o['path'],
                                                                                          **(o.get('ctx') or {}))):
                return False
        x = self.run.unit(unit, stage=stage)
        x.status, x.reason = 'skipped-valid', why
        print(f'{unit}: skipped (record current; --resume)', file=sys.stderr)
        return True

    def new_unit(self, stage, key=None):
        name = self.u(stage, key)
        u = self.run.unit(name, stage=stage, key=key, tier='deep', label=self.label, run_dir=self.U)
        u.meta['scripts'] = self.scripts_sha1(stage)
        u.meta['ops_root'] = self.ops
        u.meta['production'] = self.prod
        return u

    # ---- install lease (ops/fork_serve_p3s5_20261008.sh:18-19, 38-39) ---------------------------------------------------
    def take_lock(self):
        if self.lock_fd is not None or self.dry:
            return
        if not self.prod:
            print(f'install lease not taken: run outside the production roots (a master installed meanwhile makes '
                  f'gate_inputs.parents refuse in conform/fork)', file=sys.stderr)
            return
        import fcntl
        p = self.cfg.catalog.INSTALL_LOCK.format(ops_root=self.cfg.paths.OPS_ROOT)
        self.lock_fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o664)
        print(f'waiting for the install lock {p}', file=sys.stderr)
        fcntl.flock(self.lock_fd, fcntl.LOCK_EX)
        self.say('install lock held')

    def release_lock(self):
        if self.lock_fd is None:
            return
        import fcntl
        fcntl.flock(self.lock_fd, fcntl.LOCK_UN)
        os.close(self.lock_fd)
        self.lock_fd = None
        self.say('install lock released')

    # =================================================================================================================
    # stages
    # =================================================================================================================
    def st_preflight(self):
        c = self.cfg.catalog
        root = self.cfg.paths.COADD_SB_ROOT
        u = self.new_unit('preflight')
        with u:
            self.first_unit_gates(u)
            if not os.path.isdir(root):
                u.refuse(f'the deep masters {root} are not on this host ({self.host}); site NODE_LOCAL_ROOTS: '
                         f'{self.cfg.site.NODE_LOCAL_ROOTS} (blocker K5: run where the masters are)')
            d = self.stage_dir(u, 'preflight')
            given = self.args.deep_parents not in (None, '', 'snapshot')
            if given:
                par = os.path.abspath(self.args.deep_parents)
                if not os.path.isdir(par):
                    u.refuse(f'--parents {par}: no such directory')
                self._gate_unions(u, [par])
            else:
                self._gate_unions(u, c.DEEP_PARENT_CANDIDATES)     # the pinned union among the in-place script's sources
                par = (c.DEEP_PARENT_SNAPSHOT.format(utc=self.ts) if self.prod
                       else os.path.join(self.U, '_parents', f'p3s5_parents_union_{self.ts}'))
                rc, tail, _ = self.call(u, 'p3s5_parent_union.py', [par], self.env(), f'{par}.union_1.log', mode='w')
                if rc != 0:
                    u.refuse(f'p3s5_parent_union.py exit {rc}: {tail[-1] if tail else ""}')
                self.say(tail[-1][:400] if tail else 'parent union: no output')
            why = {}
            cells, miss = deep_ported.parents_missing(par, root, why)
            if self.night:                      # the night pass: the cells of its view (the gate left out the others)
                vc = {cell for m in self.view_attempts().values() for cell in m}
                miss = [x for x in miss if x in vc]
                u.meta['night_cells'] = len(vc)
            u.meta['parents_missing'] = {x: why.get(x, '') for x in miss}
            nomaster = [x for x in miss if why.get(x) == 'no master']
            if nomaster:
                # production counts a cell directory without a master as missing and refuses the pass on it
                # (ops/p3s5_parent_union.py:19-20; fork_serve_p3s5_20261008.sh:22-27)
                u.refuse(f'D-G1: {len(nomaster)} cell director(ies) under {root} without a master '
                         f'(I_deep_Taper_R075_<band>.fits): {nomaster[:12]}{" ..." if len(nomaster) > 12 else ""} - '
                         f'install or remove them before the pass (the production pass refuses on them too)')
            if miss:
                # D-G1: parents are built ONLY by masters --stages sources (refactor decision 2026-10-13, group 8)
                u.refuse(f'D-G1: {len(miss)} installed cell(s) without a parent catalogue on the current master in {par}: '
                         f'{miss[:12]}{" ..." if len(miss) > 12 else ""} - build them with '
                         f'`{c.PARENTS_COMMAND.format(cells=",".join(miss))}` and re-run')
            bad = deep_ported.parents_unusable(par)
            if bad:
                # production 2026-10-31 (deep chat, exopipe_ops 9d6a331): 0-byte copies of intact Lustre sources in the pass's
                # snapshot stopped its conformance on a JSONDecodeError; here the preflight names each file and refuses
                u.meta['parents_unusable'] = {f: why for f, why in bad}
                u.refuse(f'{len(bad)} unusable file(s) in the parent snapshot {par}: '
                         + '; '.join(f'{os.path.basename(f)}: {why}' for f, why in bad[:12]) + (' ...' if len(bad) > 12 else '')
                         + (' - repair the given --parents directory' if given else
                            ' - re-run the preflight (a fresh union copies them again)'))
            man = os.path.join(d, 'parents_manifest.csv')
            n = deep_ported.parents_manifest(par, man)
            u.meta['parent_dir'] = par
            self.write_stage_json(d, parent_dir=par, cells=len(cells), catalogues=n, given=given)
            self.out(u, man)
            self.out(u, par, 'parent_snapshot', coadd_root=root)
            u.note(f'parent snapshot {par}: {n} catalogues for {len(cells)} installed cells')
        return u

    def st_harvest(self):
        c = self.cfg
        u = self.new_unit('harvest')
        with u:
            self.first_unit_gates(u)
            d = self.stage_dir(u, 'harvest')
            if self.prod and self.filtered:
                u.refuse('a cell filter is a test run: refused under the production roots')
            # the published attempts by the shared resolver (every collect root's register and production's; newest wins, a
            # tie or a missing attempt refuses), written into the chain's own state, which production's p3s3_sources.py /
            # p3s3_merge.py read (P3S3_STATE_DIR); production's state is only read (state_dir)
            from exopipe.phase3.lib.catalog import deep_omission as DO
            src_state = self.prod_state_dir()
            state = self.state_dir()
            if self.night:                      # the night pass: the view's own state (night_view.build_deep), production's unread
                from exopipe.phase3.lib.catalog import night_view as NV
                src_state = os.path.join(self.view_root, NV.STATE)
                u.add_input(os.path.join(self.view_root, NV.MANIFEST))
            for st in c.catalog_merge.HARVEST_STOKES:
                regs = ([os.path.join(src_state, f'published_{st}.csv')] if self.night else
                        [DO.production_register(st)] + [os.path.join(r, f'published_{st}.csv') for r in DO.search_roots(None)])
                for p in regs:
                    if os.path.exists(p):
                        u.add_input(p)
            try:
                pub, bad = self.published_by_resolver()
            except Refusal as e:
                u.refuse(str(e))
            if bad:
                u.refuse(f'{len(bad)} published (cell, Stokes) not settled by the shared resolver: {bad[:4]}')
            n, added = deep_ported.resolved_state(src_state, state, {st: {cell: v[:2] for cell, v in m.items()}
                                                                     for st, m in pub.items()},
                                                  self.keep_cell if self.filtered else None)
            u.note(f'search state {state} written from {src_state} (read only) and the shared resolver ({n}; rows appended '
                   f'for attempts newer than production\'s current row: {added}); the staleness gate edits this copy only')
            u.meta['resolver_appended'] = added
            env = self.env(state_dir=state)
            slog = os.path.join(d, 'published_attempts.log')
            atts = self.attempts(state, u, slog)
            want = {(cell, st): os.path.realpath(v[2]) for st, m in pub.items() for cell, v in m.items()}
            got = {(a['cell'], a['stokes']): os.path.realpath(a['dir']) for a in atts}
            if got != want:
                diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
                u.refuse(f'production\'s p3s3_sources.py and the shared resolver name different attempts for {len(diff)} '
                         f'(cell, Stokes), e.g. ' + '; '.join(f'{k}: {got.get(k)} vs {want.get(k)}' for k in diff[:3]))
            leftover = [a for a in atts if os.path.isdir(os.path.join(a['dir'], 'parent_catalogs'))]
            if leftover:
                u.refuse(f'{len(leftover)} published attempt(s) hold a parent_catalogs dir inside the attempt (the v3.4 layout '
                         f'the shell migrated with rm -rf, not ported: it contradicts "never deletes"), e.g. '
                         f'{leftover[0]["dir"]}')
            todo = [a for a in atts if not a['harvested']]
            if todo:
                if not self.prod:
                    u.refuse(f'D-G3: {len(todo)} published attempt(s) not harvested (e.g. {todo[0]["cell"]}/{todo[0]["stokes"]}); '
                             f'the harvest writes into the production collect root {c.catalog_merge.HARVEST_DEST_ROOT}')
                # B-02: each attempt's rules record comes with it (option B: an adopted one's adoption records too,
                # deep_ported.harvest_attempt); under catalog_conform.MODE 'check' (the check reads every merged
                # attempt's record, conform_check.rules_findings) one missing at the source refuses the attempt
                from exopipe.phase3.lib.catalog import conform_check as _CC
                try:
                    rules_required = _CC.conform_mode() == 'check'
                except RuntimeError as e:
                    u.refuse(str(e))
                fails = []
                for a in todo:
                    _dest, why = deep_ported.harvest_attempt(
                        a, self.label, self.host, c.catalog_merge.HARVEST_DEST_ROOT, c.catalog.DEEP_STAGING_ATTEMPTS,
                        rules_required, lambda argv, extra: self.shell(u, argv, self.env(extra, state_dir=state), self.log),
                        pause=lambda: time.sleep(c.catalog_merge.HARVEST_SSH_SLEEP_S))
                    if why:
                        fails.append(why)
                self.say(f'harvest: {len(todo)} to pull, {len(todo) - len(fails)} pulled, {len(fails)} failed'
                         + (' (rules records required)' if rules_required else ''))
                if fails:
                    u.refuse(f'D-G3: harvest failed for {len(fails)} attempt(s): {fails[:6]}')
                atts = self.attempts(state, u, slog)
            if not atts:
                raise NoInput('no published attempt in the search state')
            man = os.path.join(d, 'harvest_manifest.csv')
            n_patched = {'V': 0, 'I': 0}
            # the directory's group and ACL, or the replaced file's
            with placement.atomic(man) as tmp, open(tmp, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['cell', 'stokes', 'node', 'att', 'dir', 'harvested', 'label', 'patched',
                                                  'patched_from'])
                w.writeheader()
                for a in sorted(atts, key=lambda a: (a['stokes'], a['cell'])):
                    src = deep_ported.patched_from(a['dir'])      # B-01 (b): a patched Run_P3S4 result, kept until the re-search
                    n_patched[a['stokes']] = n_patched.get(a['stokes'], 0) + (src is not None)
                    w.writerow(dict(cell=a['cell'], stokes=a['stokes'], node=a['node'], att=a['att'], dir=a['dir'],
                                    harvested='1' if a['harvested'] else '0', label=self.label,
                                    patched='1' if src is not None else '0', patched_from=src or ''))
            u.meta['state_dir'] = state
            u.meta['harvest_manifest'] = man
            u.meta['patched_attempts'] = n_patched
            if any(n_patched.values()):
                u.note(f'B-01 (b): {n_patched["V"]} V and {n_patched["I"]} I published attempts are patched Run_P3S4 results '
                       f'(PATCH_RECORD.json; p3s5_patch_cell.py) - kept until the next full re-search (Gregg 2026-10-13); '
                       f'listed in the manifest, `exopipe3 status --patched` lists their cells')
            self.write_stage_json(d, state_dir=state, harvest_manifest=man, filtered=self.filtered,
                                  cells=sorted(self.cells) if self.cells else None)
            self.out(u, man, 'harvest_manifest')
        return u

    def st_merge(self):
        c = self.cfg
        u = self.new_unit('merge')
        with u:
            self.first_unit_gates(u)
            self.preds_current(u, u.name)
            hv = self.u('harvest')
            state, man = self.chain.meta(hv, 'state_dir'), self.chain.meta(hv, 'harvest_manifest')
            d = self.stage_dir(u, 'merge')
            u.add_input(man)
            for st in ('V', 'I'):
                p = os.path.join(state, f'published_{st}.csv')
                if os.path.exists(p):
                    u.add_input(p)
            u.add_input(c.paths.DATA_DECISIONS)
            env = self.env({'P3S3_MERGE_COPY_WORKERS': str(c.catalog.DEEP_MERGE_COPY_WORKERS)}, state_dir=state)
            now = {(a['cell'], a['stokes'], a['node'], a['att'])
                   for a in self.attempts(state, u, os.path.join(d, 'published_attempts.log'))}
            with open(man, newline='') as f:
                rec = {(r['cell'], r['stokes'], r['node'], r['att']) for r in csv.DictReader(f)}
            if now != rec:
                u.refuse(f'the published attempts changed since the harvest ({len(now ^ rec)} differ, e.g. '
                         f'{sorted(now ^ rec)[:3]}): re-run from harvest')
            try:                                    # the registers themselves (the state above is the harvest's copy)
                pub, bad = self.published_by_resolver()
            except Refusal as e:
                u.refuse(str(e))
            live = {(cell, st, v[0], v[1]) for st, m in pub.items() for cell, v in m.items()}
            if bad or live != rec:
                u.refuse(f'the published attempts by the shared resolver changed since the harvest ({len(live ^ rec)} differ, '
                         f'e.g. {sorted(live ^ rec)[:3]}; {len(bad)} not settled {bad[:2]}): re-run from harvest')
            # the size / axis rule (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS): one rule per catalogue, read
            # from each attempt's record before the merge joins their ledgers (a mix would also join two ledger headers)
            from exopipe.phase3.lib.search import size_rule as SZ
            with open(man, newline='') as f:
                rds = [(r['stokes'], os.path.join(r['dir'], 'transients', f'Run_{self.label}')) for r in csv.DictReader(f)]
            try:
                u.meta['size_rule'] = SZ.one_rule_of('deep', rds, check=False)
                u.meta['conform_axis'] = ('production\'s step' if u.meta['size_rule']['rule'] == 'production'
                                          else SZ.conform_axis_mode())
            except RuntimeError as e:
                u.refuse(str(e))
            from exopipe.phase3.lib.catalog import conform_check as _CC     # the attempts' rule known: a pass whose later stages
            if _CC.conform_mode() == 'remove' or self.fork_on:               # run production's p3s2_conform.py (deep 'remove',
                why = SZ.conform_axis_refusal(u.meta['size_rule'], self.script('p3s2_conform.py'),   # the multiples fork) with
                                              'the deep pass (its conformance and multiples fork)')   # its axis step switched
                if why:                                                                              # off needs the switch:
                    u.refuse(why)                                                                    # refused here, early
            why = judged_again_refusal(u.meta['size_rule'], _CC.conform_mode(), self.fork_on, self.grouping_mode.rule)
            if why:
                u.refuse(why)
            merge, margs = SZ.merge_command(u.meta['size_rule'], self.script('p3s3_merge.py'), [self.U])
            rc, tail, hits = self.call(u, merge, margs, env, self.log,
                                       keep=('merge gate:', 'merge: WARNING', 'merge refresh:', 'merge (test/plan run)'))
            if rc != 0:
                self.say('merge gate REFUSED - pass aborted')
                u.refuse(f'merge gate exit {rc}: {tail[-1] if tail else ""}')
            stale = []
            for h in hits:
                if h.startswith('merge gate: REFUSED') and '):' in h:
                    for tok in h.split('):', 1)[1].split():
                        if '/' in tok and ':' in tok:
                            cs = tok.split(':', 1)[0]
                            stale.append(list(cs.rsplit('/', 1)))
                if h.startswith('merge: WARNING'):
                    u.meta['unharvested_warning'] = h       # B-30: today a warning, counted
                    if c.catalog_merge.UNHARVESTED == 'refuse':
                        u.refuse(f'B-30 (catalog_merge.UNHARVESTED=refuse): {h[:300]}')
            for name in ('master_catalog.csv', 'master_catalog_refused.csv', 'v_deep_images.csv'):
                self.copy(u, os.path.join(self.U, name), d)
            for name in ('master_catalog.csv', 'master_catalog_refused.csv', 'selected_all.csv', 'v_deep_ledger.csv',
                         'v_deep_images.csv'):
                self.out(u, os.path.join(self.U, name))
            # the run's Phase 3 QA percentile table beside its per-image table (Gregg 2026-11-14, R-GREGG-20261114-SPEEDUP-ALL-
            # APPROVED-...: the per band and tier table is a product; PHASE3_ARCHITECTURE.md section 3), after every merge
            from exopipe.phase3.lib.qa import percentiles
            qp = percentiles.write_for_chain(self.U, percentiles.DEEP)
            self.copy(u, qp, d)
            self.out(u, qp, 'qa_percentiles', tier=percentiles.DEEP)
            # MERGE REFRESH (production exopipe_ops e668670, the deep chat 2026-10-30): a (cell, Stokes) whose published attempt
            # changed has all its merged entries replaced (candidates, sigma-stack and residual-frame links; the superseded ones in
            # .superseded_<UTC>/) and the refusal record is rebuilt per Stokes - checked by the script's own content test before it
            # writes merge_provenance.csv; the stage records both provenance files and the script's refresh lines
            for name in ('merge_provenance.csv', 'refusals_provenance.csv'):
                if os.path.exists(os.path.join(self.U, name)):
                    self.out(u, os.path.join(self.U, name))
            u.meta['merge_refresh'] = [h for h in hits if h.startswith('merge refresh:')][-8:]
            if os.path.exists(os.path.join(self.U, 'stale_attempts.csv')):
                self.out(u, os.path.join(self.U, 'stale_attempts.csv'), cache=True)
            u.meta['stale_attempts'] = stale
            self.write_stage_json(d, harvest_manifest=man, stale_attempts=stale, state_dir=state)
            from exopipe.phase3.core import exclusions
            u.meta['exclusions'] = exclusions.load().fingerprint()
            with open(os.path.join(self.U, 'v_deep_images.csv'), newline='') as f:
                u.set_admitted({f"{r.get('lst')}_{r.get('scope')}:{r.get('date')}" for r in csv.DictReader(f)})
            self.out(u, os.path.join(d, 'master_catalog.csv'), 'merged_record')
            u.note(next((h for h in reversed(hits) if 'published attempts read' in h), tail[-1] if tail else ''))
        return u

    def size_rule(self):
        """The one size / axis rule of the merged attempts (the merge stage's record; production's when it holds none)."""
        from exopipe.phase3.lib.search import size_rule as SZ
        return self.chain.meta(self.u('merge'), 'size_rule') or SZ.run_record(None)

    def axis_plan(self):
        """The dry run's words for the conformance's axis step on attempts searched under the size / axis rule (the attempts'
        rule is the merge's record; catalog_conform.CONFORM_AXIS_UNDER_RULE, ruled 'replace': size_rule.PULSAR_DECISION)."""
        from exopipe.phase3.lib.search import size_rule as SZ
        mode = SZ.conform_axis_mode()
        if mode == 'second_gate':
            return ('size / axis rule attempts: production\'s axis step (2.0 x beam above 8 sigma) stands as the second gate '
                    '(CONFORM_AXIS_UNDER_RULE=second_gate: production\'s behavior, the parity file\'s value), its removals '
                    'recorded')
        sw = SZ.conform_switch(self.script('p3s2_conform.py')) if os.path.exists(self.script('p3s2_conform.py')) else False
        return (f'size / axis rule attempts: P3_CONFORM_AXIS=0 (CONFORM_AXIS_UNDER_RULE=replace); production\'s '
                f'p3s2_conform.py {"carries" if sw else "LACKS"} the switch' + ('' if sw else f' - the pass would refuse at the '
                                                                                   f'merge ({SZ.CONFORM_AXIS_PATCH})'))

    def size_conform_env(self, u, what):
        """Before a stage runs production's p3s2_conform.py (deep 'remove', the multiples fork) on attempts searched under the
        size / axis rule: its environment for the conformance's axis step - P3_CONFORM_AXIS=0 under catalog_conform.
        CONFORM_AXIS_UNDER_RULE 'replace' (size_rule.conform_env), nothing else; under 'replace' the script must carry the
        switch (size_rule.conform_axis_refusal) - REFUSED before the stage runs, never after it."""
        from exopipe.phase3.lib.search import size_rule as SZ
        rec = self.size_rule()
        why = SZ.conform_axis_refusal(rec, self.script('p3s2_conform.py'), what)
        if why:
            u.refuse(why)
        env = SZ.conform_env(rec)
        if env:
            u.meta['conform_axis_env'] = env
        return env

    def fixed_size_refusal(self, u, paths, what):
        """After a conformance on attempts searched under the size / axis rule (size_rule.conform_removals over its removal
        records, each row once): a removal by production's fixed SIZE step contradicts the rule - REFUSED, naming the rows; its
        fixed AXIS step (2.0 x beam above 8 sigma) is the second gate under catalog_conform.CONFORM_AXIS_UNDER_RULE
        'second_gate' (production's behavior, the parity file's value) - its removals recorded in the unit (meta
        size_rule_second_gate, a note), never refused - and under 'replace', the ruled default (P3_CONFORM_AXIS=0 passed), any
        such removal refuses."""
        from exopipe.phase3.lib.search import size_rule as SZ
        why, sg = SZ.conform_removals(paths, self.size_rule(), what)
        if why:
            u.refuse(why)
        if sg is not None:
            u.meta.setdefault('size_rule_second_gate', {})[what] = sg
            if sg['mode'] == 'second_gate':
                u.note(f'{what}: production\'s axis step (2.0 x beam above 8 sigma) as the second gate on the size / axis '
                       f'rule\'s attempts removed {sg["rows"]} row(s) - {sg["basis"]}'
                       + (f'; e.g. {sg["examples"][0]}' if sg['examples'] else ''))

    def _b02_inputs(self, u, man, left=None):
        """The inputs the pulsar stage and the check read (B-02 steps 2 and 4): the lists, the bright-source tables the check's
        table module reads (lib/search/parent_curve_table.PATH - the search's, not production's catalog.TABLES_DEEP copy),
        and every merged attempt's own records - its rules record, frame noise, pulsar-naming table decisions, gate ledger
        and refusal files; option B: its adoption.json (an appended attempt's carried copy) and, for an archived
        attempt, its adoption overlay's rules record, adoption.json and records (conform_check.attempts). ``left``: a
        night pass's left-out attempts (CC.LEFT_OUT_ATTEMPTS), their records the same."""
        c = self.cfg
        from exopipe.phase3.lib.catalog import conform_check as CC
        from exopipe.phase3.lib.search import parent_curve_table as PCT, removal_rules as RR
        for p, gate in ((c.catalog.SOLAR_AUDIT, 'D-G14 solar audit'), (c.catalog.PULSARS_CSV, 'B-58 pulsar list'),
                        (PCT.PATH, 'bright-parent tables'), (c.catalog.DEEP_ROOTS_CSV, 'roots.csv')):
            if not os.path.exists(p):
                u.refuse(f'{gate} missing: {p}')
            u.add_input(p)
        u.add_input(man)
        import glob as _glob
        if left:
            u.add_input(left)
        for a in CC.attempts(man, self.label) + (CC.attempts(left, self.label) if left else []):
            ov = []
            if a['ov']:                          # option B: the archived attempt's adoption overlay
                top = os.path.dirname(os.path.dirname(a['ov']))
                ov = ([os.path.join(top, n) for n in (RR.RULES_RECORD, RR.ADOPTION_RECORD)]
                      + [os.path.join(a['ov'], n) for n in a['ovnames']])
            for p in ([os.path.join(a['dir'], n) for n in (RR.RULES_RECORD, RR.ADOPTION_RECORD)]
                      + [os.path.join(a['rd'], n) for n in (RR.FRAME_NOISE, RR.TABLE_PULSAR, 'v_deep_ledger.csv')]
                      + sorted(_glob.glob(os.path.join(a['rd'], 'refusals', '*_excluded.csv'))) + ov):
                if os.path.exists(p):
                    u.add_input(p)
        u.add_input(c.paths.DATA_DECISIONS)
        return man

    def _merged_attempts(self, u, d):
        """The attempts the merge merged (B-02 steps 2 and 4 read only those): the harvest manifest less the attempts the
        merge refused as stale (its record: stale_attempts). An attempt the merge skipped as unharvested (B-30 'warn') leaves
        the merged set unknown - REFUSED. Written to <stage dir>/MERGED_ATTEMPTS; returns its path."""
        from exopipe.phase3.lib.catalog import conform_check as CC
        mv = self.u('merge')
        if self.chain.meta(mv, 'unharvested_warning'):
            u.refuse(f"the merge skipped unharvested attempt(s) ({self.chain.meta(mv, 'unharvested_warning')[:200]}): the set it "
                     f"merged is not recorded, so neither the pulsar stage nor the check can read it - harvest them, re-run")
        stale = {tuple(x) for x in (self.chain.meta(mv, 'stale_attempts') or [])}
        man = self.chain.meta(self.u('harvest'), 'harvest_manifest')
        with open(man, newline='') as f:
            rd = csv.DictReader(f)
            cols, keep = rd.fieldnames, [r for r in rd if (r['cell'], r['stokes']) not in stale]
        out = os.path.join(d, CC.MERGED_ATTEMPTS)
        # the directory's group and ACL, or the replaced file's
        with placement.atomic(out) as tmp, open(tmp, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(keep)
        u.meta['merged_attempts'] = {'n': len(keep), 'stale_left_out': sorted(map(list, stale))}
        return out

    def st_pulsars(self):
        """B-02 step 4: the cross-cell pulsar groups as a stage of their own (lib/catalog/conform_check.pulsars), between the
        merge and the check - under catalog_conform.MODE 'check' only; under 'remove' production's conform does them
        (no-input)."""
        c = self.cfg
        u = self.new_unit('pulsars')
        with u:
            self.first_unit_gates(u)
            from exopipe.phase3.lib.catalog import conform_check as CC
            if CC.conform_mode() == 'remove':
                raise NoInput("catalog_conform.MODE='remove': production's ops/p3s2_conform.py judges the pulsar groups")
            self.preds_current(u, u.name)
            merge_copy = self.chain.meta(self.u('merge'), 'copies')['master_catalog.csv']
            par = self.chain.meta(self.u('preflight'), 'parent_dir')
            d = self.stage_dir(u, 'pulsars')
            man = self._b02_inputs(u, self._merged_attempts(u, d))
            u.add_input(merge_copy)
            self.ensure_master(u, merge_copy, 'pulsars')
            night = []
            if self.night:                      # the night pass: the all-nights pass's evidence joins the groups (frozen)
                ev = os.path.join(self.frozen_from, CC.PULSAR_EVIDENCE)
                if not os.path.isfile(ev):
                    u.refuse(f'no pulsar evidence {ev}: the all-nights pass {self.frozen_from} records it at its pulsar stage')
                u.add_input(ev)
                night = [ev, self.night]
                u.meta['frozen_evidence'] = ev
            rc, tail, hits = self.call(u, CHECK_MODULE, ['pulsars', self.U, man, self.label] + night, self.env(parent_dir=par),
                                       self.log, keep=('pulsar stage:', 'REFUSED'), module=True)
            if rc != 0:
                self.say('pulsar stage REFUSED - pass aborted')
                u.refuse(f'pulsar stage exit {rc}: {(hits or tail or [""])[-1]}')
            for name in ('master_catalog.csv', CC.PULSAR_RECORD, CC.PULSAR_REMOVED, CC.PULSAR_GROUPS, CC.PULSAR_EVIDENCE):
                self.copy(u, os.path.join(self.U, name), d)
                self.out(u, os.path.join(self.U, name))
            u.meta.setdefault('copies', {})[CC.MERGED_ATTEMPTS] = man
            self.out(u, man)
            self.write_stage_json(d, merge_copy=merge_copy, parent_dir=par, merged_attempts=man)
            self.out(u, os.path.join(d, 'master_catalog.csv'), 'pulsar_catalog', merge_copy=merge_copy)
            u.note(next((h for h in reversed(hits) if h.startswith('pulsar stage:')), tail[-1] if tail else '')[:600])
        return u

    def st_conform(self):
        c = self.cfg
        u = self.new_unit('conform')
        with u:
            self.first_unit_gates(u)
            self.preds_current(u, u.name)
            merge_copy = self.chain.meta(self.u('merge'), 'copies')['master_catalog.csv']
            par = self.chain.meta(self.u('preflight'), 'parent_dir')
            from exopipe.phase3.lib.catalog import conform_check as CC
            mode = CC.conform_mode()
            if mode == 'check':              # B-02 step 2: the check, on the pulsar stage's catalogue and merged set
                pc = self.chain.meta(self.u('pulsars'), 'copies') or {}
                if not pc.get('master_catalog.csv') or not pc.get(CC.MERGED_ATTEMPTS):
                    u.refuse("catalog_conform.MODE='check' needs the pulsar stage's record under 'check' (the one on record has "
                             "no catalogue: a 'remove' pass's no-input unit) - run the pulsars stage first")
                left = self.left_out_attempts()   # a night pass: every published attempt of the hour is judged
                man = self._b02_inputs(u, pc[CC.MERGED_ATTEMPTS], left)
                pred = pc['master_catalog.csv']
                for name in (CC.PULSAR_RECORD, CC.PULSAR_REMOVED):
                    u.add_input(pc[name])
            else:
                for p, gate in ((c.catalog.SOLAR_AUDIT, 'D-G14 solar audit'), (c.catalog.PULSARS_CSV, 'B-58 pulsar list'),
                                (c.catalog.TABLES_DEEP, 'bright-parent tables'), (c.catalog.DEEP_ROOTS_CSV, 'roots.csv')):
                    if not os.path.exists(p):
                        u.refuse(f'{gate} missing: {p}')
                    u.add_input(p)
                u.add_input(c.paths.DATA_DECISIONS)
                pred = merge_copy
            u.add_input(merge_copy)
            u.add_input(os.path.join(self.U, 'v_deep_ledger.csv'))
            u.add_input(os.path.join(self.chain.meta(self.u('preflight'), 'stage_dir'), 'parents_manifest.csv'))
            self.ensure_master(u, pred, 'conform')
            d = self.stage_dir(u, 'conform')
            if mode == 'check':
                # the served state of each judge-again removal: the version the deep run's pointer names, held for the
                # check (retire() never deletes a held version) when this chain writes that pointer's work directory
                # (CC.served_run); else none, and why - refused once the deep run is a versioned run
                # (CC.unserved_refusal: 'none' is accepted only before the convert)
                served, why = CC.served_run(self.U, self.label, c)
                bad = None if served else CC.unserved_refusal(self.label, why, c)
                if bad:
                    u.refuse(f'{bad} - REFUSING')
                P = os.path.join(c.paths.TRANSIENTS_ROOT, f'Run_{self.label}')
                gone = leftover_check_holds(P) if served else []
                if gone:                     # a crashed check's holds: named in the unit, removed
                    u.meta['leftover_holds'] = [dict(file=p_, pid=h.get('pid'), host=h.get('host'), utc=h.get('utc'))
                                                for p_, h in gone]
                    for p_, _h in gone:
                        with contextlib.suppress(FileNotFoundError):
                            os.unlink(p_)
                    self.say(f'removed {len(gone)} hold(s) of a crashed conform check on {served}: ' + ', '.join(
                        f'pid {h.get("pid")} on {h.get("host")} ({h.get("utc")})' for _p, h in gone[:3]))
                from exopipe.phase3.lib.serve import versions as _versions
                with (_versions.hold(P, note=CHECK_HOLD_NOTE, kind=CHECK_HOLD_KIND) if served
                      else contextlib.nullcontext(f'none: {why}')) as sv:
                    u.meta['served_run'] = sv if served else f'none ({why})'
                    rc, tail, hits = self.call(u, CHECK_MODULE, ['check', self.U, man, self.label, merge_copy,
                                                                 pc[CC.PULSAR_RECORD], pc[CC.PULSAR_REMOVED], sv]
                                               + ([f'--left-out={left}'] if left else [])
                                               + ([f'--night={self.night}'] if self.night else []),
                                               self.env(parent_dir=par), self.log, keep=('conform check:', 'REFUSED'),
                                               module=True)
                rep = os.path.join(self.U, CC.CHECK_REPORT)
                if rc != 0:
                    if os.path.exists(rep):
                        u.meta['check_report'] = self.copy(u, rep, d)
                    self.say('conform check REFUSED - pass aborted')
                    u.refuse(f'conform check exit {rc}: {(hits or tail or [""])[-1]}')
            else:
                env = self.env(dict({'P3_CONFORM_SIZE': '1' if c.catalog_conform.SIZE_STEP['deep'] else '0'},
                                    **self.size_conform_env(u, 'conform')), parent_dir=par)   # P3_CONFORM_AXIS=0 under 'replace'
                rc, tail, hits = self.call(u, 'p3s2_conform.py', [self.U], env, self.log,
                                           keep=('conform:',))
            if rc != 0:
                self.say('conform REFUSED - pass aborted')
                u.refuse(f'conform exit {rc}: {tail[-1] if tail else ""}')
            self.fixed_size_refusal(u, [os.path.join(self.U, 'master_catalog_removed.csv')],   # both modes: the check removes
                                    'conform' if mode != 'check' else 'conform check')        # the second gate's rows itself
            for name in ('master_catalog.csv', 'master_catalog_removed.csv'):
                self.copy(u, os.path.join(self.U, name), d)
            for name in ('master_catalog.csv', 'master_catalog_asrun.csv', 'master_catalog_removed.csv'):
                self.out(u, os.path.join(self.U, name))
            if mode == 'check':              # option B: the judge-again's removals on adopted nights, one line each
                jp = os.path.join(self.U, CC.JUDGE_AGAIN_REPORT)
                if not os.path.exists(jp):
                    u.refuse(f'the conform check passed without its {CC.JUDGE_AGAIN_REPORT} - REFUSING')
                other = CC.served_mismatch(jp, u.meta['served_run'])   # each line's served state: the run held
                if other:
                    u.refuse(f'{other} - REFUSING')
                u.meta['judged_again'] = self.copy(u, jp, d)
                from exopipe.phase3.lib.catalog import multiples_tables as MT
                if MT.active(c):             # the detections the multiples' own table keeps, for the stage 'multiples'
                    self.copy(u, os.path.join(self.U, MT.POOL), d)
            self.write_stage_json(d, merge_copy=merge_copy, parent_dir=par, mode=mode,
                                  elev_epoch=c.catalog_conform.DEEP_ELEV_EPOCH if mode == 'check' else 'mid-hour',
                                  elev_function=c.catalog_conform.DEEP_ELEV_FUNCTION if mode == 'check' else 'formula')
            self.out(u, os.path.join(d, 'master_catalog.csv'), 'conformant_catalog', merge_copy=merge_copy,
                     **({CC.PULSAR_RECORD: pc[CC.PULSAR_RECORD]} if mode == 'check' else {}))   # the copy the check read
            for name in ('frame_times.csv', 'frame_beam_ratio.csv', 'frame_beam_bmaj.csv'):   # bmaj: D8, ops 283a513
                p = os.path.join(self.U, name)
                if os.path.exists(p):
                    self.out(u, p, 'frame_table', cache=True, run_dir=self.U)
            from exopipe.phase3.core import exclusions
            u.meta['exclusions'] = exclusions.load().fingerprint()
            u.note(next((h for h in reversed(hits) if ' raw -> ' in h or h.startswith('conform check:')),
                        tail[-1] if tail else '')[:600])
        return u

    def st_fitpos(self):
        c = self.cfg
        u = self.new_unit('fitpos')
        with u:
            self.first_unit_gates(u)
            if not self.deep_label:
                self.say(f'fitted positions: label {self.label} is not a deep run - its tier fits in its own catalogue stage')
                raise NoInput(f'label {self.label} is not a deep ({c.catalog.DEEP_LABEL_PREFIX}*) run (ops/p3s3_pass.sh:48-52)')
            self.preds_current(u, u.name)
            src = self.chain.meta(self.u('conform'), 'copies')['master_catalog.csv']
            u.add_input(src)
            self.ensure_master(u, src, 'fitpos')
            d = self.stage_dir(u, 'fitpos')
            env = self.env()
            env = self.env({'PYTHONUNBUFFERED': '1'})          # the pass runs it with PY8 -u (p3s3_pass.sh:49)
            rc, tail, hits = self.call(u, 'deep_fit_positions.py', [self.U, '--nproc', str(c.catalog_fitpos.NPROC['deep'])],
                                       env, self.log,
                                       keep=('FIT-POSITIONS', 'REFUSED'))
            if rc != 0:
                self.say('fitted positions REFUSED - pass aborted')
                u.refuse(f'D-G17 fitted positions exit {rc}: {(hits or tail or [""])[-1]}')
            for name in ('master_catalog.csv', 'fit_positions_summary.json'):
                self.copy(u, os.path.join(self.U, name), d)
            self.out(u, os.path.join(self.U, 'master_catalog.csv'))
            self.out(u, os.path.join(self.U, 'fit_positions_summary.json'))
            self.out(u, os.path.join(self.U, 'fit_positions_cache.csv'), cache=True)
            self.write_stage_json(d, input=src)
            self.out(u, os.path.join(d, 'master_catalog.csv'), 'fitted_catalog')
            u.note((hits or tail or [''])[-1])
        return u

    def earlier(self):
        """A night pass's [(catalog, frame beams)] of the all-nights pass and the nights appended before (args.deep_earlier)."""
        return [tuple(x) for x in getattr(self.args, 'deep_earlier', None) or ()]

    def st_multiples(self):
        """The multiples' own bright-source tables (lib/catalog/multiples_tables.py): the pool of the conform check - what only
        the singles' table removes and the multiples' table keeps - joins the fitted catalog where its group holds the
        repeat. The partner first, then the fitted position, then the group, until every row that joined belongs. A night pass
        judges its own night's rows against the all-nights catalog and the nights appended before (args.deep_earlier); the
        rows of those nights take no verdict (ruling (1) of R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS), and the detections those
        passes left out are no partners: such pairs wait for the next all-nights pass, and the log counts them."""
        from exopipe.phase3.lib.catalog import grouping_stage as GS, multiples_tables as MT
        c = self.cfg
        u = self.new_unit('multiples')
        with u:
            self.first_unit_gates(u)
            if not self.multiples_on:
                raise NoInput('no bright-source tables of their own for the multiples here (a deep run under '
                              "catalog_grouping.MULTIPLES_RULE 'one-rule' whose MULTIPLES_TABLES names 'deep')")
            if c.catalog_conform.MODE != 'check':
                u.refuse("catalog_grouping.MULTIPLES_TABLES names 'deep', whose pool only the conform check writes "
                         "(catalog_conform.MODE 'check'): set MULTIPLES_TABLES=() with MODE 'remove' - REFUSING")
            self.preds_current(u, u.name)
            src = self.chain.meta(self.u('fitpos'), 'copies')['master_catalog.csv']
            pool = self.chain.meta(self.u('conform'), 'copies').get(MT.POOL)
            if not pool:
                u.refuse(f'the conform record holds no {MT.POOL}: it was written without the multiples\' tables - re-run from '
                         f'stage conform')
            beam = os.path.join(self.U, 'frame_beam_bmaj.csv')
            earlier = self.earlier()
            for p in [src, pool, beam] + [p for x in earlier for p in x]:
                if not os.path.exists(p):
                    u.refuse(f'the multiples stage\'s input {p} is missing')
                u.add_input(p)
            u.meta['earlier'] = [list(x) for x in earlier]
            self.ensure_master(u, src, 'multiples')
            d = self.stage_dir(u, 'multiples')
            state = os.path.join(self.frozen_from, c.catalog_grouping.STATE_SUBDIR) if self.night else self.grouping_state_dir()

            def fit(inp, out):
                rc, tail, hits = self.call(u, 'deep_fit_positions.py', [self.U, '--in', inp, '--out', out, '--cache',
                                           os.path.join(self.U, 'fit_positions_cache.csv'), '--nproc',
                                           str(c.catalog_fitpos.NPROC['deep'])], self.env({'PYTHONUNBUFFERED': '1'}), self.log,
                                           keep=('FIT-POSITIONS', 'REFUSED'))
                if rc != 0:
                    u.refuse(f'the fitted positions of what the multiples\' tables keep: exit code {rc}: {(hits or tail or [""])[-1]}')
            try:
                counts = MT.run_stage(src, pool, beam, d, state, fit, earlier=earlier, run_label=u.name,
                                      group_mode='incremental' if self.night else getattr(self.args, 'group_mode', None),
                                      new_state=bool(getattr(self.args, 'group_new_state', False)) and not self.night, cfg=c)
            except (MT.TablesRefused, GS.StageRefusal) as e:
                u.refuse(f'the multiples\' bright-source tables: {e}')
            for name in ('master_catalog.csv', MT.RECORD):
                with placement.atomic(os.path.join(self.U, name)) as tmp:
                    shutil.copy2(os.path.join(d, name), tmp)
                u.meta.setdefault('copies', {})[name] = os.path.join(d, name)
                self.out(u, os.path.join(self.U, name))
            if os.path.exists(os.path.join(self.U, 'fit_positions_cache.csv')):
                self.out(u, os.path.join(self.U, 'fit_positions_cache.csv'), cache=True)
            self.write_stage_json(d, input=src, pool=pool, earlier=u.meta['earlier'], counts=counts)
            self.out(u, os.path.join(d, MT.RECORD))
            self.out(u, os.path.join(d, 'master_catalog.csv'), 'multiples_catalog', input=src, pool=pool)
            u.meta['counts'] = counts
            u.note(MT.stage_words(counts))
            self.say(f'multiples: {MT.stage_words(counts)}')
        return u

    def st_select(self):
        c = self.cfg
        u = self.new_unit('select')
        with u:
            self.first_unit_gates(u)
            self.preds_current(u, u.name)
            src = self.chain.meta(self.sel_pred, 'copies')['master_catalog.csv']
            u.add_input(src)
            self.ensure_master(u, src, 'select')
            d = self.stage_dir(u, 'select')
            extra = {} if c.catalog_select.PARENT_EXCLUSION else {'P3_NO_PARENT_EXCL': '1'}
            slog = os.path.join(self.U, 'select_inc.log')
            rc, tail, _ = self.call(u, 'select_v3.py', ['master_catalog.csv', 'selected_all.csv', c.catalog_select.VERDICT_INPUT],
                                    self.env(extra), slog, mode='w')
            if rc != 0:
                self.say('selection (select_v3) FAILED - pass aborted (D10)')
                u.refuse(f'D-G18 select_v3 exit {rc}: {tail[-1] if tail else ""}')
            n_retro = deep_ported.ephem_retro_rows(self.U)       # WAVE2 B-30: pre-check (M4)
            if n_retro:
                from exopipe.phase3.core import fallback      # WAVE2 B-30
                fallback.site('fallbacks.CATALOG_EPHEM_RETRO_FALLBACK', f'{n_retro} I row(s) of selected_all.csv without in-chain '
                              f'Jupiter / Moon separations - p3s2_ephem_filter.py would compute them at the epoch DATE-OBS, not '
                              f'the frame mid-time', n=n_retro)
            rc, tail, _ = self.call(u, 'p3s2_ephem_filter.py', [], self.env(), slog)
            if rc != 0:
                self.say('ephemeris filter FAILED - pass aborted (D10)')
                u.refuse(f'D-G18 ephemeris filter exit {rc}: {tail[-1] if tail else ""}')
            n_lst = deep_ported.ephem_time_fallbacks('\n'.join(tail or []))
            if n_lst:
                from exopipe.phase3.core import fallback      # WAVE2 B-30
                fallback.site('fallbacks.CATALOG_EPHEM_TIME_FALLBACK', f'p3s2_ephem_filter.py timed {n_lst} (cell, date) '
                              f'epoch(s) by date + LST hour as UT (no Phase-2 or frame DATE-OBS)', n=n_lst)
            u.note(tail[-1] if tail else '')
            counts = deep_ported.split_selection(self.U)
            u.meta['split'] = {f'{s}_{t}': n for (s, t), n in counts.items()}
            self.write_stage_json(d, input=src, split=u.meta['split'])
            self.out(u, os.path.join(self.U, 'selected_all.csv'), 'selection')
            for s in ('V', 'I'):
                for t in ('wb', 'sb'):
                    self.out(u, os.path.join(self.U, f'selected_{s}_{t}.csv'), 'selection')
        return u

    # ---- item F.3: the ONE grouping of every detection of a Stokes, before every multiplicity-dependent gate ------------
    def grouping_state_dir(self):
        """The persistent grouping state of the run (stable IDs carried from pass to pass): <run>/<STATE_SUBDIR>/, never moved
        aside by a pass (catalog_grouping.STATE_SUBDIR, protected)."""
        return os.path.join(self.U, self.cfg.catalog_grouping.STATE_SUBDIR)

    def grouping_table(self, S):
        return os.path.join(self.U, f'grouping_{S}', 'detections.csv')

    def _group_one(self, S, reserved=None):
        from exopipe.phase3.lib.catalog import (grouping_stage as GS, known_source_windows as KW, multiples_tables as MT,
                                                tests_grouping as TG)
        u = self.new_unit('group', S)
        with u:
            self.first_unit_gates(u)
            u.meta['mode'] = self.grouping_mode.as_dict()
            if not self.design_b:                       # WAVE2 GROUPING: production groups in the builder (the parity file)
                raise NoInput("catalog_grouping.GROUPING = 'production': production's grouping is the builder's per-band "
                              "association and identity merge (the parity file) - no grouping stage")
            self.preds_current(u, u.name)
            src = self.chain.meta(self.sel_pred, 'copies')['master_catalog.csv']     # the fitted conformant catalogue
            beam = os.path.join(self.U, 'frame_beam_bmaj.csv')                      # the frames' beams (conform's cache)
            for x in (src, beam):
                if not os.path.exists(x):
                    u.refuse(f'grouping input {x} is missing (re-run from stage {"conform" if x == beam else "fitpos"})')
                u.add_input(x)
            d = self.stage_dir(u, 'group', S)
            self.move_aside(os.path.join(self.U, f'grouping_{S}'), u)            # fresh products; the state dir is NOT moved
            state = self.grouping_state_dir()
            det = GS.load_det('deep', S, src, beam)
            try:
                paths, summ, _res = GS.run_group(
                    det, 'deep', S, self.U, state, u.name, dict(master_catalog=src, frame_beam=beam),
                    group_mode=getattr(self.args, 'group_mode', None), new_state=bool(getattr(self.args, 'group_new_state', False)),
                    check=lambda pp: TG.failures(pp, tier='deep', stokes=S, input=src) + MT.failures(pp['detections'], src, S),
                    reserved_names=reserved)
            except GS.StageRefusal as e:
                u.refuse(f'D-G24 grouping {S}: {e}')
            self.grouped_det[S] = det               # the very detections grouped: the link's (st_identity, have=)
            self.write_stage_json(d, input=src, frame_beam=beam, state_dir=state, mode=self.grouping_mode.as_dict(),
                                  counts=summ['counts'], group_mode=summ.get('mode'))
            u.meta['counts'] = summ['counts']
            u.meta['grouping_table'] = paths['detections']
            u.meta['grouping_table_sha1'] = paths['detections_sha1']
            for k in ('identities', 'multiples', 'summary', 'events', 'state_next') + (('state_previous',) if 'state_previous'
                                                                                        in paths else ()):
                self.out(u, paths[k])
            self.out(u, paths['detections'], 'grouping_table', tier='deep', stokes=S, input=src)
            self.out(u, paths['state'], 'grouping_state', cache=True, tier='deep', stokes=S, table=paths['detections'])
            self.say(f"grouping {S}: {summ['counts']['detections']} detections -> {summ['counts']['identities']} identities, "
                     f"{summ['counts']['multiples']} multiples ({summ['counts']['identities_in_multiples']} identities)")
            u.note(f"{summ['counts']['detections']} detections -> {summ['counts']['identities']} identities; "
                   f"{summ['counts']['multiples_groups']} multiples-level groups, {summ['counts']['multiples']} multiples; "
                   f"{KW.words(summ['known_sources'])}")
        return u

    def st_group(self):
        """the group units, in THE NAMING RULE's order (grouping_stage.naming_order: both Stokes - I first, reserving
        nothing; V reserving I's new names)"""
        from exopipe.phase3.lib.catalog import grouping_stage as GS
        out = []
        order, reserved = GS.naming_order(self.group_stokes)
        for S in order:
            x = self._group_one(S, reserved.get(S))
            out.append(x)
            if x.status not in ('done', 'no-input', 'skipped-valid'):
                break
        return out

    def _associate_one(self, K):
        c = self.cfg
        u = self.new_unit('associate', K)
        with u:
            self.first_unit_gates(u)
            self.preds_current(u, u.name)
            st, tier = K.split('_')
            sel = os.path.join(self.U, f'selected_{K}.csv')
            u.add_input(sel)
            u.add_input(os.path.join(self.U, 'v_deep_images.csv'))
            u.add_input(c.paths.DATA_DECISIONS)
            self.stage_dir(u, 'associate', K)
            out_dir = os.path.join(self.U, f'source_catalogs_{K}')
            self.move_aside(out_dir, u)               # fresh: no previous-pass band file survives (D10)
            if _rows_n(sel) < 1:
                self.say(f'{K}: no selected rows yet')
                raise NoInput(f'{K}: no selected rows (ops/p3s3_pass.sh:79-80: its catalogue directory removed)')
            os.makedirs(out_dir)
            if st == 'I':          # WAVE2 B-30 pre-check (M4): the builder's sigma-stack threshold (:613-617) falls back to 7.0
                from exopipe.phase3.lib.catalog import incremental as _inc      # silently when its source cannot be read
                u.meta['sstack_threshold'] = list(_inc.sstack_threshold())
            from exopipe.phase3.lib.search import size_rule as SZ    # under the size / axis rule the builder's 7-8 sigma gate
            szr = SZ.record_of(self.size_rule(), st)                    # for unpromoted singles never acts (replaced by the rule)
            u.meta['size_rule'] = szr['rule']
            bargs = [f'selected_{st}_{tier}.csv', f'source_catalogs_{K}', 'v_deep_images.csv']
            if self.design_b:
                # WAVE2 GROUPING (item F.3): the builder in place, its grouping and multiplicity decisions from the group stage
                # (lib/catalog/wraps/builder_grouping.py); production (the parity file): the builder alone, as below
                from exopipe.phase3.lib.catalog import grouping_stage as GS
                table = self.chain.meta(self.u('group', st), 'grouping_table') or self.grouping_table(st)
                sha = self.chain.meta(self.u('group', st), 'grouping_table_sha1')
                u.add_input(table)
                if not sha or GS.table_digest(table) != sha:
                    u.refuse(f'D-G24 the grouping table {table} is not the one its group record recorded (sha1 '
                             f'{str(sha)[:12]}) - re-run from stage group')
                bad = GS.covers(table, sel)
                if bad:
                    u.refuse(f'D-G24 the grouping of Stokes {st} does not hold the builder input {sel} as selected '
                             f'({len(bad)}+ rows, e.g. {bad[:3]}) - re-run from stage group')
                # FROZEN RECORD (design ROW64 step 3; wraps/builder_grouping.py mode `record`): the all-nights build writes
                # source_catalogs_<K>/builder_frozen.json, which the per-hour deep night's delta build stands on; its removal
                # tables are the run's own (removed_dirs)
                env = self.env(dict(SZ.catalog_env(szr), **GS.builder_env(table, 'deep', self.grouping_mode, sha1=sha,
                                                                         frozen='record', removed_dirs=[self.U],
                                                                         size_rule=szr)))
                rc, tail, hits = self.call(u, GS.builder_runner(), [self.script('build_source_catalogs_v3.py')] + bargs, env,
                                           os.path.join(self.U, f'catalogs_inc_{K}.log'), mode='w', keep=('GROUPING-BUILDER',))
                u.meta['grouping_builder'] = hits[-2:]
                if rc == 0 and not any(h.startswith('GROUPING-BUILDER done') for h in hits):
                    u.refuse(f'D-G24 catalogue build {K}: the grouping runner gave no done line ({tail[-1] if tail else ""})')
                fr = os.path.join(out_dir, 'builder_frozen.json')
                u.meta['frozen_record'] = fr if rc == 0 and os.path.isfile(fr) else None
                if rc == 0 and not os.path.isfile(fr):     # not a refusal of the pass (its catalogues stand): the per-hour
                    u.note(f'{K}: the build wrote no frozen record {fr} (the runner\'s FROZEN-BUILDER line in '   # gate names it
                           f'catalogs_inc_{K}.log): the per-hour deep catalog refuses until an all-nights build writes it')
            else:
                rc, tail, _ = self.call(u, 'build_source_catalogs_v3.py', bargs, self.env(SZ.catalog_env(szr)),
                                        os.path.join(self.U, f'catalogs_inc_{K}.log'), mode='w')
            if rc != 0:
                self.say(f'catalogue build {K} FAILED - pass aborted (D10)')
                u.refuse(f'D-G19 catalogue build {K} exit {rc}: {tail[-1] if tail else ""}')
            for p in deep_records.files_under(out_dir):
                self.out(u, p)
            self.out(u, out_dir, 'source_catalog')
        return u

    def st_associate(self):
        workers = int(self.args.workers or self.cfg.catalog.DEEP_ASSOC_WORKERS or 1)
        if workers <= 1 or len(self.keys) <= 1:
            return [self._associate_one(K) for K in self.keys]
        from exopipe.phase3.core.runner import UnitPool
        with UnitPool(max_workers=workers) as ex:
            return list(ex.map(self._associate_one, self.keys))

    def _fork_one(self, S):
        c = self.cfg
        u = self.new_unit('fork', S)
        with u:
            self.first_unit_gates(u)
            if not self.fork_on:
                raise NoInput(f'label {self.label}: the fork is skipped for {c.catalog.DEEP_FORK_SKIP_PREFIX}* runs '
                              f'(ops/p3s3_pass.sh:89)')
            if self.grouping_mode.rule == 'one-rule':     # WAVE2 GROUPING (item F.3): ONE multiples rule on every tier
                u.meta['mode'] = self.grouping_mode.as_dict()
                for name in (f'fork_{S}', f'source_catalogs_{S}_fwb', f'source_catalogs_{S}_fsb'):
                    self.move_aside(os.path.join(self.U, name), u)   # a previous pass's fork products never linger (D10)
                # ... nor the fork tiers' page products the pages step wrote (review 2026-11-04 F6): serve's multiples queue reads
                # the raw queues (queues.deep_multi_queue) and must refuse (G3), never rebuild a previous pass's multiples page
                import glob as _glob
                stale = [os.path.join(self.U, 'judgements', f'queue_p3s3_{S}_f{t}_raw.txt') for t in ('wb', 'sb')]
                stale += [os.path.join(self.U, 'source_catalogs', f'pages_input_{S}_f{t}.csv') for t in ('wb', 'sb')]
                stale += sorted(_glob.glob(os.path.join(self.U, 'source_catalogs', f'*_pages_index_{S}_f[ws]b.csv')))
                u.meta['fork_page_products_moved'] = [p_ for p_ in stale if self.move_aside(p_, u)]
                raise NoInput("catalog_grouping.MULTIPLES_RULE = 'one-rule': the multiples are the grouping's multiples level "
                              "(Gregg 2026-10-27, 'let's be consistent'); production's multiples fork (multiples_fork.py: its "
                              "multiples tables, the Stokes I 5-7 sigma members) is not run - the catalogues of stage associate "
                              "carry the multiples (multi_integration, multiples_id)")
            self.preds_current(u, u.name)
            if self.first_stage == 'fork':            # D-G23: the resume of ops/p3s3_pass.sh:23-30, on records
                for K in c.catalog.DEEP_ASSOC_KEYS:
                    ok, why = self.chain.check(self.u('associate', K))
                    if not ok:
                        u.refuse(f'D-G23 --from fork: {why}')
            par = self.chain.meta(self.u('preflight'), 'parent_dir')
            u.add_input(os.path.join(self.U, 'master_catalog_asrun.csv'))
            u.add_input(os.path.join(self.U, 'v_deep_ledger.csv'))
            u.add_input(os.path.join(self.chain.meta(self.u('preflight'), 'stage_dir'), 'parents_manifest.csv'))
            u.add_input(c.catalog.TABLES_DEEP)
            u.add_input(c.paths.DATA_DECISIONS)
            self.stage_dir(u, 'fork', S)
            for name in (f'fork_{S}', f'source_catalogs_{S}_fwb', f'source_catalogs_{S}_fsb'):
                self.move_aside(os.path.join(self.U, name), u)
            from exopipe.phase3.lib.search import size_rule as SZ
            env = self.env(dict(SZ.catalog_env(self.size_rule()),                # its builds: the rule replaces the 7-8 sigma gate;
                                **self.size_conform_env(u, f'multiples fork {S}')),   # its conformance runs (validity, table):
                           parent_dir=par)                                        # P3_CONFORM_AXIS=0 under 'replace', checked first
            flog = os.path.join(self.U, f'fork_{S}.log')
            rc, tail, _ = self.call(u, 'multiples_fork.py', ['run', S], env, flog, mode='w')
            if rc != 0:
                self.say(f'multiples fork {S} REFUSED ({flog}) - pass aborted')
                u.refuse(f'D-G20 multiples fork {S} exit {rc}: {tail[-1] if tail else ""}')
            with open(flog, errors='replace') as _fl:              # WAVE2 B-30: the fork's own ephemeris filter run
                n_lst = deep_ported.ephem_time_fallbacks(_fl.read())
            if n_lst:
                from exopipe.phase3.core import fallback      # WAVE2 B-30
                fallback.site('fallbacks.CATALOG_EPHEM_TIME_FALLBACK', f'multiples fork {S}: p3s2_ephem_filter.py timed {n_lst} '
                              f'(cell, date) epoch(s) by date + LST hour as UT (no Phase-2 or frame DATE-OBS)', n=n_lst)
            rc, tail, hits = self.call(u, 'multiples_fork.py', ['check', S], env, flog,
                                       keep=('FORK CONTENT TEST',))
            line = hits[-1] if hits else ''
            if rc != 0:
                self.say(f'multiples fork {S} content test FAILED ({flog}) - pass aborted')
                u.refuse(f'D-G20 FORK CONTENT TEST {S} exit {rc}: {line or (tail[-1] if tail else "")}')
            self.say(f'multiples fork {S}: {line}')
            u.check(f'fork.content_test_{S}', True, value=line, detail='ops/multiples_fork.py check (in place)')
            import glob as _glob
            self.fixed_size_refusal(u, sorted(_glob.glob(os.path.join(self.U, f'fork_{S}', '**', 'master_catalog_removed*.csv'),
                                                         recursive=True)), f'multiples fork {S}')
            for p in deep_records.files_under(os.path.join(self.U, f'fork_{S}')):
                self.out(u, p)
            dirs = [os.path.join(self.U, f'source_catalogs_{S}_f{t}') for t in ('wb', 'sb')]
            dirs = [x for x in dirs if os.path.isdir(x)]
            for x in dirs:
                for p in deep_records.files_under(x):
                    self.out(u, p)
                self.out(u, x, 'fork_catalog')
            if not dirs:
                raise NoInput(f'the fork kept no {S} source ({line})')
        return u

    def st_fork(self):
        out = []
        for S in self.fork_stokes:
            u = self._fork_one(S)
            out.append(u)
            if S == 'I':
                self.release_lock()     # fork_serve releases after the Stokes I fork content test
            if u.status not in ('done', 'no-input', 'skipped-valid'):
                break
        return out

    def _require_both_stokes(self, u, stage):
        if self.partial_stokes:
            u.refuse(f'{stage} is defined over both Stokes: --stokes {",".join(self.stokes)} refused (spec 1.1)')

    def _forced_gate(self, u):
        """D-G22: `exopipe3 forced` has written its columns since the last associate / fork record."""
        last = max([(self.chain.get(x) or {}).get('finished') or '' for x in self.preds[self.u('identity')]
                    if x != self.u('union')] or [''])
        newer = [t for t, _ in self.chain.forced_records() if t >= last]
        if not newer:
            u.refuse(f'D-G22: no done record of `exopipe3 {self.cfg.catalog.FORCED_STEP}` under {self.U}/_records/ newer '
                     f'than the last associate/fork record ({last}); run forced on this run first '
                     f'(ops/p3s3_pass.sh:101 runs it between the fork and the union)')
        u.note(f'forced record {newer[-1]} is newer than the last associate/fork record {last}')

    def st_union(self):
        c = self.cfg
        u = self.new_unit('union')
        with u:
            self.first_unit_gates(u)
            self._require_both_stokes(u, 'union')
            self.preds_current(u, u.name)
            self._forced_gate(u)
            self.stage_dir(u, 'union')
            files = {}
            for K in c.catalog_identity.UNION_TIERS:
                d = os.path.join(self.U, f'source_catalogs_{K}')
                files[K] = [p for p in self.chain.outputs(self.u('associate', K), '.csv', under=d)]
                for p in files[K]:
                    u.add_input(p)
            outd = os.path.join(self.U, 'source_catalogs')
            kinds = c.catalog_identity.UNION_KINDS
            for p in sorted(os.listdir(outd)) if os.path.isdir(outd) else []:
                if any(p.endswith(f'_{k}.csv') for k in kinds):
                    self.move_aside(os.path.join(outd, p), u)      # fresh union files (D9)
            written = deep_ported.union_tiers(self.U, files, c.catalog_identity.UNION_TIERS, kinds, outd)
            if not written:
                raise NoInput('no primary-tier catalogue to union')
            self.say(f'per-(Stokes,tier) catalogs unioned into source_catalogs/ ({len(written)} files)')
            for p in written:
                self.out(u, p, 'union_catalog')
        return u

    def _expected_survivors(self, tiers=None):
        """The survivors files of the catalogue directories (source_catalogs_<K>/) the associate and fork records list
        (optionally only those of ``tiers``). The fork's record lists its own work tree too (fork_<S>/: its tmp_catalogs/ copies
        of the survivors files) - read by no later stage (ops/p3s3_identity.py:22-23 reads source_catalogs_*/ and
        source_catalogs/ only), so not expected (the deep catalogue replay, 2026-10-15: identity refused 19 of them)."""
        c = self.cfg
        exp = set()
        keys = [('associate', K) for K in c.catalog.DEEP_ASSOC_KEYS]
        if self.fork_on:
            keys += [('fork', S) for S in c.catalog_fork.STOKES]
        for stage, k in keys:
            for p in self.chain.outputs(self.u(stage, k), '_sources_survivors.csv'):
                parent = os.path.basename(os.path.dirname(p))
                if not parent.startswith('source_catalogs_'):
                    continue
                K = parent.replace('source_catalogs_', '')
                if 'ALL_' in os.path.basename(p) or (tiers is not None and K not in tiers):
                    continue
                exp.add(p)
        return exp

    def _same_reads(self, u, module, actual, expected):
        extra, missing = sorted(actual - expected), sorted(expected - actual)
        if extra or missing:
            u.refuse(f'{module} would read files that no record of this pass lists ({len(extra)}: {extra[:4]}) or miss '
                     f'recorded ones ({len(missing)}: {missing[:4]}) - a stale directory (D9/D10); move it out of the run '
                     f'directory or re-run the stage that owns it')
        u.note(f'{module} reads exactly the {len(expected)} recorded survivors files')

    def st_identity(self):
        c = self.cfg
        u = self.new_unit('identity')
        with u:
            self.first_unit_gates(u)
            self._require_both_stokes(u, 'identity')
            self.preds_current(u, u.name)
            self.stage_dir(u, 'identity')
            tier_files, union_files = deep_ported.identity_reads(self.U, c.catalog_identity.IDENTITY_SKIP_DIRS)
            exp_union = set(self.chain.outputs(self.u('union'), '_sources_survivors.csv'))
            self._same_reads(u, 'ops/p3s3_identity.py', tier_files | union_files, self._expected_survivors() | exp_union)
            for p in sorted(tier_files | union_files):
                u.add_input(p)
            if self.design_b:
                # WAVE2 GROUPING (item F.3): the identity is design B's - p3s3_identity.py's single linkage across tiers and
                # Stokes would replace the ruled identities (the pages group their rows by identity_id; the serve's deep carry
                # keys the new sources by it); the four columns are written from the grouping (production: p3s3_identity.py)
                from exopipe.phase3.lib.catalog import grouping_stage as GS
                tables = {S: self.chain.meta(self.u('group', S), 'grouping_table') or self.grouping_table(S) for S in ('V', 'I')}
                for t in tables.values():
                    u.add_input(t)
                try:
                    cnt = GS.identity_writeback(tier_files, union_files, tables)
                except GS.StageRefusal as e:
                    u.refuse(f'D-G21 identity (design B): {e}')
                u.meta['identity_design_b'] = cnt
                self.say(f"identity (design B): {cnt['identities']} identities, {cnt['cross_tier']} spanning the wideband and "
                         f"subband tiers; {cnt['tier_rows']} tier rows, {cnt['union_rows']} union rows")
                u.note(f'design B identities written: {cnt}')
                for p in sorted(tier_files | union_files):
                    self.out(u, p, 'identity_table', grouping='design-b', tables=tables)
                # the cross-Stokes link of the two groupings (R-GREGG-20261124-CROSS-STOKES-LINK-TEST-APPROVED): U/stokes_link/,
                # which the localization, the transient list and the pages merge on (lib/catalog/stokes_link.py)
                from exopipe.phase3.lib.catalog import stokes_link as SL
                try:
                    lp, lc = SL.run_link(SL.dets_of_tables(self.U, 'deep', self.grouped_det), self.U, 'deep')
                except SL.LinkRefused as e:
                    u.refuse(f'D-G21 cross-Stokes link: {e}')
                u.meta['stokes_link'] = lc
                self.out(u, lp['links'], 'stokes_link')
                self.say(f"cross-Stokes link: {lc['linked_pairs']} linked I/V pairs, {lc['ambiguous_components']} ambiguous "
                         f"components")
                return u
            noerr, unparsed = deep_ported.identity_row_fallbacks(tier_files)      # WAVE2 B-30: pre-check (M4)
            if noerr:
                from exopipe.phase3.core import fallback      # WAVE2 B-30
                fallback.site('fallbacks.CATALOG_IDENTITY_POS_ERR_FALLBACK', f'{len(noerr)} survivors row(s) without a positive '
                              f'finite pos_err_arcsec, e.g. {noerr[:3]} - p3s3_identity.py would take 60 arcsec (empty / 0), '
                              f'associate no row of the run (one NaN: the search radius is K x sqrt 2 x the largest error), '
                              f'associate everything (inf) or let it name the identity (negative)', n=len(noerr))
            if unparsed:
                from exopipe.phase3.core import fallback      # WAVE2 B-30 (a per-item drop: counted)
                fallback.site('fallbacks.CATALOG_IDENTITY_ROW_FALLBACK', f'{len(unparsed)} survivors row(s) p3s3_identity.py '
                              f'cannot parse, e.g. {unparsed[:3]} - left out of every identity', n=len(unparsed))
            rc, tail, _ = self.call(u, 'p3s3_identity.py', [self.U], self.env(), self.log)
            if rc != 0:
                self.say('identity FAILED - pass aborted (D10)')
                u.refuse(f'D-G21 identity exit {rc}: {tail[-1] if tail else ""}')
            u.note(tail[-1] if tail else '')
            for p in sorted(tier_files | union_files):
                self.out(u, p, 'identity_table')
        return u

    def link_env(self, u):
        """{P3_LOC_LINKS: U/stokes_link/stokes_links.csv} under design B - the cross-Stokes link of the very grouping tables this
        pass recorded (their sha1; stokes_link.current_links refuses a missing or stale link); {} under production's grouping"""
        if not self.design_b:
            return {}
        from exopipe.phase3.lib.catalog import stokes_link as SL
        sha = {S: self.chain.meta(self.u('group', S), 'grouping_table_sha1') for S in ('I', 'V')}
        try:
            p = SL.current_links(self.U, sha if all(sha.values()) else None)
        except SL.LinkRefused as e:
            u.refuse(f'D-G21 {e}')
        u.add_input(p)
        return {SL.LOC_ENV: p}

    def st_localize(self):
        c = self.cfg
        u = self.new_unit('localize')
        with u:
            self.first_unit_gates(u)
            self._require_both_stokes(u, 'localize')
            self.preds_current(u, u.name)
            self.stage_dir(u, 'localize')
            actual = deep_ported.localize_reads(self.U, c.catalog_localize.CATS['deep'])
            exp = {p for p in self._expected_survivors()
                   if fnmatch.fnmatch(os.path.basename(os.path.dirname(p)), c.catalog_localize.CATS['deep'])}
            self._same_reads(u, 'ops/build_localizations.py', actual, exp)
            for p in sorted(actual):
                u.add_input(p)
            outd = os.path.join(self.U, 'source_catalogs')
            for name in ('localizations.csv', 'localization_offsets.csv'):
                self.move_aside(os.path.join(outd, name), u)
            rc, tail, _ = self.call(u, 'build_localizations.py', [self.U], self.env(extra=self.link_env(u)), self.log)
            if rc != 0:
                self.say('localization tables FAILED - pass aborted')
                u.refuse(f'D-G21 localizations exit {rc}: {tail[-1] if tail else ""}')
            u.note(tail[-1] if tail else '')
            for name in ('localizations.csv', 'localization_offsets.csv'):
                p = os.path.join(outd, name)
                if os.path.exists(p):
                    self.out(u, p, 'localization_table')
        return u

    def st_list(self):
        c = self.cfg
        u = self.new_unit('list')
        with u:
            self.first_unit_gates(u)
            self._require_both_stokes(u, 'list')
            self.preds_current(u, u.name)
            self.stage_dir(u, 'list')
            tiers = c.catalog_localize.LIST_TIERS
            self._same_reads(u, 'ops/p3s2_transient_list.py', deep_ported.list_reads(self.U, tiers),
                             self._expected_survivors(tiers))
            u.add_input(os.path.join(self.U, 'master_catalog.csv'))
            out = os.path.join(self.U, c.catalog_localize.LIST_NAME.format(label=self.label, utc=self.ts))
            rc, tail, _ = self.call(u, 'p3s2_transient_list.py', [self.U, out], self.env(), self.log)
            if rc != 0:
                self.say('transient list FAILED - pass aborted (D10)')
                u.refuse(f'D-G21 transient list exit {rc}: {tail[-1] if tail else ""}')
            link = os.path.join(self.U, f'TRANSIENT_LIST_{self.label}_latest.csv')
            tmp = f'{link}.tmp.{os.getpid()}'
            if os.path.lexists(tmp):
                os.unlink(tmp)
            le = self.link_env(u)
            if le:                                       # the list merges on the cross-Stokes link: its own columns
                from exopipe.phase3.lib.catalog import stokes_link as SL
                try:
                    n, nl = SL.add_link_columns(out, self.U, le[SL.LOC_ENV])
                except SL.LinkRefused as e:
                    u.refuse(f'D-G21 transient list: {e}')
                u.note(f'cross-Stokes link columns: {nl} of {n} rows linked')
            # RELATIVE (deliberate deviation from ops/p3s3_pass.sh:136, whose `ln -sf` names the list by its absolute path):
            # the list lies beside the link, and in a versioned run an absolute link written in the work directory would
            # resolve into it from every served version (serve gate G33 refuses that; the coordinator, PR 170)
            os.symlink(os.path.basename(out), tmp)
            os.replace(tmp, link)
            u.note(tail[-1] if tail else '')
            self.out(u, out, 'transient_list')
        return u

    # =================================================================================================================
    # the chain
    # =================================================================================================================
    def execute(self):
        why = unconverted_refusal(self.U, self.label, self.night)
        if why:
            raise Refusal(why + ' - nothing done')
        lock_stages = {'preflight', 'conform', 'fork'}
        if lock_stages & set(self.stages):
            self.take_lock()
        try:
            for stage in self.stages:
                fn = getattr(self, f'st_{stage}')
                if stage in ('associate', 'fork', 'group'):
                    keys = {'associate': self.keys, 'fork': self.fork_stokes, 'group': self.group_stokes}[stage]
                    pending = [k for k in keys if not self.skip_if_valid(self.u(stage, k), stage)]
                    if stage == 'associate':
                        self.keys = pending
                    elif stage == 'fork':
                        self.fork_stokes = pending
                    else:
                        self.group_stokes = pending
                    units = fn() if pending else []
                elif self.skip_if_valid(self.u(stage), stage):
                    continue
                else:
                    units = [fn()]
                bad = [x for x in units if x.status not in ('done', 'no-input', 'skipped-valid')]
                stop_noinput = [x for x in units if x.status == 'no-input'
                                and stage not in ('associate', 'fork', 'fitpos', 'pulsars', 'group', 'multiples')]
                if bad or stop_noinput:
                    x = (bad or stop_noinput)[0]
                    print(f'catalog deep: chain stopped at stage {stage} ({x.name} {x.status}: {x.reason})', file=sys.stderr)
                    return
            last = self.stages[-1]
            if last == 'fork' and 'list' not in self.stages:
                print(f'catalog deep: stages {self.stages[0]}..{last} done. Next: exopipe3 {self.cfg.catalog.FORCED_STEP} '
                      f'--tier deep --run {self.label} ..., then exopipe3 catalog --tier deep --run {self.label} '
                      f'--from union' + (f' --out {self.U}' if not self.prod else ''), file=sys.stderr)
        finally:
            self.release_lock()

    # =================================================================================================================
    # --dry-run: the plan (reads, commands with their environment, writes, gates); nothing is written or run
    # =================================================================================================================
    def plan(self):
        c = self.cfg
        p = print
        p(f'exopipe3 catalog --tier deep --run {self.label}: DRY RUN (nothing written, nothing run)')
        p(f'  run dir (--out) {self.U}  [{"PRODUCTION root: writes refused while paths.PRODUCTION_WRITES is False" if self.prod and not c.paths.PRODUCTION_WRITES else ("production" if self.prod else "non-production: side effects redirected under --out")}]')
        p(f'  stages {",".join(self.stages)}  (default range ends at {c.catalog.DEEP_DEFAULT_UNTIL}; forced runs between fork and union)')
        why = unconverted_refusal(self.U, self.label, self.night)
        if why:
            p(f'  WOULD REFUSE: {why}')
        p(f'  in-place modules {self.ops}  python {self.py}  host {self.host}')
        res = self.compute_binding()
        bad = [r for r in res if not r['ok']]
        p(f'  binding check: {len(res)} literals read, {len(bad)} mismatched' + ('' if c.catalog.BINDING_CHECK else ' (disabled)'))
        for r in bad[:10]:
            p(f'    MISMATCH {r["detail"]}')
        ov = deep_binding.override_refusals(c) + dead_overrides(c)
        if ov:
            p(f'  REFUSED at the first unit: overrides of keys the in-place modules carry as literals or the deep chain '
              f'does not use {ov}')
        if self.filtered:
            p(f'  test filter cells={sorted(self.cells) if self.cells else "-"} exclude={sorted(self.xcells)} '
              f'lsts={sorted(self.lsts) if self.lsts else "-"}' + ('  REFUSED: production out' if self.prod else ''))
        if {'preflight', 'conform', 'fork'} & set(self.stages):
            lock = c.catalog.INSTALL_LOCK.format(ops_root=c.paths.OPS_ROOT)
            p(f'  install lease: {"flock " + lock + " from the first of preflight/conform/fork to the fork I content test" if self.prod else "not taken (non-production run)"}')
        self.chain.reload()
        env_state = self.state_dir()

        def ex(path):
            return 'ok' if os.path.exists(path) else 'MISSING'

        base = self.env()[1]
        p('  stage environment of every in-place call (core.legacy.run; inherited P3_* cleared): '
          + ' '.join(f'{k}={v}' for k, v in sorted(base.items())))

        def cmd(argv, own, log=None, cwd=None):
            e = ' '.join(f'{k}={v}' for k, v in sorted(own.items()) if base.get(k) != v)
            p(f'    run: (cd {cwd or self.U}; {e} {" ".join(argv)}' + (f' >> {log})' if log else ')'))

        def preds(unit):
            for pu in self.preds.get(unit, ()):
                if pu.split('.')[1] in self.stages:
                    p(f'    after: {pu} (this invocation)')
                    continue
                ok, why = self.chain.check(pu)
                p(f'    needs: {pu} record - {"current" if ok else "NOT CURRENT"}: {why}')

        for stage in self.stages:
            p(f'\n  stage {stage}')
            if stage == 'preflight':
                root = c.paths.COADD_SB_ROOT
                p(f'    unit {self.u("preflight")}; masters {root} [{ex(root)}]')
                if self.args.deep_parents not in (None, '', 'snapshot'):
                    par = os.path.abspath(self.args.deep_parents)
                    p(f'    parents given: {par} [{ex(par)}]')
                else:
                    par = (c.catalog.DEEP_PARENT_SNAPSHOT.format(utc=self.ts) if self.prod
                           else os.path.join(self.U, '_parents', f'p3s5_parents_union_{self.ts}'))
                    cmd([self.py, self.script('p3s5_parent_union.py'), par], self.env()[1], f'{par}.union_1.log')
                    p(f'    candidates: ' + ', '.join(f'{x} [{ex(x)}]' for x in c.catalog.DEEP_PARENT_CANDIDATES))
                if os.path.isdir(root):
                    why = {}
                    cells_now, miss = deep_ported.parents_missing(par, root, why)
                    nm = [x for x in miss if why.get(x) == 'no master']
                    if nm:
                        p(f'    cell dirs without a master: {len(nm)} {nm[:8]} - REFUSED (D-G1, as production)')
                    if os.path.isdir(par):
                        p(f'    installed cells {len(cells_now)}; without a catalogue in {par}: {len(miss)}'
                          + (f' - REFUSED: `{c.catalog.PARENTS_COMMAND.format(cells=",".join(miss[:8]))}`' if miss else ''))
                    else:
                        p(f'    installed cells {len(cells_now)} (the snapshot is assembled at run time)')
                p('    missing cells refuse, naming `' + c.catalog.PARENTS_COMMAND.format(cells='<cells>')
                  + '` (parents are built only by masters --stages sources)')
                p('    writes: the snapshot dir, stage_preflight/parents_manifest.csv; class parent_snapshot')
                p('    gates: D-G1 every installed cell has a catalogue on its current master; K5 masters on this host')
            elif stage == 'harvest':
                src_state = self.prod_state_dir()
                p(f'    unit {self.u("harvest")}; production search state {src_state} [{ex(src_state)}] (read only) -> the '
                  f'chain\'s own state {env_state}')
                try:
                    pub, bad = self.published_by_resolver()
                    atts = [dict(cell=cell, stokes=st, dir=v[2]) for st, m in pub.items() for cell, v in m.items()]
                    n_un = sum(1 for a in atts if not os.path.exists(os.path.join(
                        a['dir'], 'transients', f'Run_{self.label}', 'v_deep_ledger.csv')))
                    p(f'    published attempts by the shared resolver (deep_omission.published_attempts: every collect root\'s '
                      f'register and production\'s; newest wins): {len(atts)} ({sum(1 for a in atts if a["stokes"] == "V")} V, '
                      f'{sum(1 for a in atts if a["stokes"] == "I")} I); not settled: {len(bad)}'
                      + (' - REFUSED' if bad else '') + f'; not harvested: {n_un}'
                      + (' - would be pulled by rsync' if n_un and self.prod else (' - REFUSED (D-G3) outside production' if n_un else '')))
                except Exception as e:
                    p(f'    published attempts: not readable here ({e})')
                p('    pulls each attempt\'s rules record (search_rules.json) with it; under catalog_conform.MODE \'check\' a record '
                  'missing at the source refuses (B-02)')
                p('    writes: stage_harvest/harvest_manifest.csv; class harvest_manifest')
            elif stage == 'merge':
                preds(self.u('merge'))
                from exopipe.phase3.lib.search import size_rule as SZ
                merge, margs = SZ.merge_command(SZ.one_rule_of('deep', []) if SZ.two_products('deep') else {},
                                                self.script('p3s3_merge.py'), [self.U])
                cmd([self.py, merge] + margs, self.env(state_dir=env_state)[1], self.log)
                p('    writes: master_catalog.csv, master_catalog_refused.csv, selected_all.csv, v_deep_ledger.csv, '
                  'v_deep_images.csv, stale_attempts.csv (append), candidates/ refusals/ sigstack/ vresid/ iresid/ '
                  'v110_products/ parent_catalogs/; stage copies; class merged_record')
                p('    gates: published attempts = the harvest manifest; D-G4 staleness (markers dropped in '
                  + 'the chain\'s own state, never production\'s); the published attempts by the shared resolver unchanged '
                  'since the harvest; D-G6 backing; D-G7 duplicates; D-G8 zero accepted')
            elif stage == 'pulsars':
                if c.catalog_conform.MODE == 'remove':
                    p("    no-input: catalog_conform.MODE='remove' (production's ops/p3s2_conform.py judges the pulsar groups)")
                    continue
                preds(self.u('pulsars'))
                par = self.chain.meta(self.u('preflight'), 'parent_dir') or '<parent dir from the preflight record>'
                cmd([self.py, '-m', CHECK_MODULE, 'pulsars', self.U, '<stage dir>/merged_attempts.csv', self.label],
                    self.module_env(self.env(parent_dir=par)[1]), self.log)
                p('    reads: master_catalog.csv (the merge record copy), every merged attempt\'s table_pulsar_decisions.csv, '
                  'v_deep_ledger.csv and search frames (merged_attempts.csv: the harvest manifest less the merge\'s stale '
                  'attempts), the pulsar list, the solar audit')
                p('    writes: master_catalog.csv (restored / removed rows), pulsar_stage.csv, master_catalog_pulsar_removed.csv, '
                  'pulsar_groups.csv; class pulsar_catalog')
                p('    gates: every attempt searched under once-in-search at the current rules version')
            elif stage == 'conform' and c.catalog_conform.MODE == 'check':
                preds(self.u('conform'))
                par = self.chain.meta(self.u('preflight'), 'parent_dir') or '<parent dir from the preflight record>'
                cmd([self.py, '-m', CHECK_MODULE, 'check', self.U, '<pulsars stage>/merged_attempts.csv', self.label,
                     '<merge record copy>', '<pulsars stage>/pulsar_stage.csv', '<pulsars stage>/master_catalog_pulsar_removed.csv'],
                    self.module_env(self.env(parent_dir=par)[1]), self.log)
                p('    reads: master_catalog.csv (the pulsar stage record copy), every merged attempt\'s rules record, '
                  'frame_noise.csv, gate ledger, refusals and search frames; the tables, parents, exclusions, solar audit, '
                  'weights.csv of every cell')
                p('    writes (passed): master_catalog.csv (conformant), master_catalog_asrun.csv (the merge output), '
                  'master_catalog_removed.csv (the pulsar stage\'s removals, the judge-again\'s on adopted nights), '
                  'conform_judged_again.csv, the frame caches; refused: conform_check.csv, nothing published')
                p('    gates: B-02 (a) - every removal rule re-evaluated both ways (a: a published row a rule removes; b: a '
                  'removal no rule makes today); any finding refuses, but a rule\'s (a) on an adopted night, which the '
                  'judge-again removes (option B)')
                p(f'    {self.axis_plan()}')
            elif stage == 'conform':
                preds(self.u('conform'))
                par = self.chain.meta(self.u('preflight'), 'parent_dir') or '<parent dir from the preflight record>'
                cmd([self.py, self.script('p3s2_conform.py'), self.U],
                    self.env({'P3_CONFORM_SIZE': '1' if c.catalog_conform.SIZE_STEP['deep'] else '0'}, parent_dir=par)[1], self.log)
                for x in (c.catalog.SOLAR_AUDIT, c.catalog.PULSARS_CSV, c.catalog.TABLES_DEEP, c.catalog.DEEP_ROOTS_CSV):
                    p(f'    reads {x} [{ex(x)}]')
                p('    writes: master_catalog.csv (conformant), master_catalog_asrun.csv, master_catalog_removed.csv, '
                  'frame_beam_ratio.csv + frame_beam_bmaj.csv + frame_times.csv (caches); classes conformant_catalog, frame_table')
                p('    gates: master_catalog.csv = the merge record copy (restored when conform starts the run); D-G9..D-G16')
                p(f'    {self.axis_plan()}')
            elif stage == 'fitpos':
                if not self.deep_label:
                    p(f'    label {self.label} is not a deep run: no fitted-position stage (no-input)')
                    continue
                preds(self.u('fitpos'))
                cmd([self.py, self.script('deep_fit_positions.py'), self.U, '--nproc',
                     str(c.catalog_fitpos.NPROC['deep'])], self.env({'PYTHONUNBUFFERED': '1'})[1], self.log)
                p('    writes: master_catalog.csv (fitted), fit_positions_summary.json, fit_positions_cache.csv; class fitted_catalog')
                p('    gates: D-G17 (input fitted already, frame missing, cand_id set, kind, > 1 per cent on pixel centres)')
            elif stage == 'multiples':
                if not self.multiples_on:
                    p('    no-input: the multiples have no bright-source tables of their own here (catalog_grouping.MULTIPLES_TABLES)')
                    continue
                preds(self.u('multiples'))
                p('    reads: the fitted catalog, the conform check\'s multiples_table_pool.csv, frame_beam_bmaj.csv, the grouping state')
                cmd([self.py, self.script('deep_fit_positions.py'), self.U, '--in', '<stage dir>/candidates.csv', '--out',
                     '<stage dir>/candidates_fitted.csv', '--cache', os.path.join(self.U, 'fit_positions_cache.csv'), '--nproc',
                     str(c.catalog_fitpos.NPROC['deep'])], self.env({'PYTHONUNBUFFERED': '1'})[1], self.log)
                p('    writes: master_catalog.csv (the column bright_table names the table that judged each row), '
                  'multiples_table_record.csv; class multiples_catalog')
                p('    gates: a detection joins only when its group holds two (LST hour, night) cells in its own band')
            elif stage == 'select':
                preds(self.u('select'))
                extra = {} if c.catalog_select.PARENT_EXCLUSION else {'P3_NO_PARENT_EXCL': '1'}
                cmd([self.py, self.script('select_v3.py'), 'master_catalog.csv', 'selected_all.csv',
                     c.catalog_select.VERDICT_INPUT], self.env(extra)[1], os.path.join(self.U, 'select_inc.log'))
                cmd([self.py, self.script('p3s2_ephem_filter.py')], self.env()[1],
                    os.path.join(self.U, 'select_inc.log'))
                p('    then the split (ported PYS): selected_{V,I}_{wb,sb}.csv; class selection')
                p('    not here: TESS coverage (pages; spec Q10)')
            elif stage == 'group':
                from exopipe.phase3.lib.catalog import grouping_stage as GS_
                for S in GS_.naming_order(self.group_stokes)[0]:
                    p(f'    unit {self.u("group", S)}')
                if not self.design_b:
                    p("    no-input: catalog_grouping.GROUPING = 'production' (the builder groups, as production; the parity file)")
                    continue
                preds(self.u('group', self.group_stokes[0])) if self.group_stokes else None
                st_dir = self.grouping_state_dir()
                p(f'    design B (lib/catalog/grouping.py) on every detection of the Stokes in the fitted conformant catalogue '
                  f'(the select stage\'s input copy) + frame_beam_bmaj.csv; mode {self.grouping_mode!r}')
                p(f'    state (stable IDs) {st_dir} [{ex(st_dir)}]'
                  + (' - new (--group-new-state)' if getattr(self.args, 'group_new_state', False) else ''))
                p('    writes: grouping_<S>/ (detections.csv, identities.csv, multiples.csv, summary.json, events.jsonl); '
                  'classes grouping_table, grouping_state; the state is saved only after the content tests pass')
                p('    gates: D-G24 (no state without --group-new-state; a re-searched window in incremental mode; the content tests)')
            elif stage == 'associate':
                for K in self.keys:
                    p(f'    unit {self.u("associate", K)}')
                    st, tier = K.split('_')
                    if self.design_b:
                        from exopipe.phase3.lib.catalog import grouping_stage as GS
                        cmd([self.py, GS.builder_runner(), self.script('build_source_catalogs_v3.py'), f'selected_{st}_{tier}.csv',
                             f'source_catalogs_{K}', 'v_deep_images.csv'],
                            dict(self.env()[1], **GS.builder_env(self.grouping_table(st), 'deep', self.grouping_mode)),
                            os.path.join(self.U, f'catalogs_inc_{K}.log'))
                        continue
                    cmd([self.py, self.script('build_source_catalogs_v3.py'), f'selected_{st}_{tier}.csv',
                         f'source_catalogs_{K}', 'v_deep_images.csv'], self.env()[1],
                        os.path.join(self.U, f'catalogs_inc_{K}.log'))
                preds(self.u('associate', self.keys[0])) if self.keys else None
                p(f'    previous source_catalogs_<K>/ moved aside first (fresh); a key with no row: no-input; '
                  f'{int(self.args.workers or c.catalog.DEEP_ASSOC_WORKERS or 1)} at a time; class source_catalog')
            elif stage == 'fork':
                if not self.fork_on:
                    p(f'    label {self.label}: fork skipped ({c.catalog.DEEP_FORK_SKIP_PREFIX}*)')
                    continue
                if self.grouping_mode.rule == 'one-rule':
                    p("    no-input: catalog_grouping.MULTIPLES_RULE = 'one-rule' - the multiples are the grouping's multiples "
                      "level, carried by the associate catalogues; production's multiples_fork.py is not run")
                    continue
                par = self.chain.meta(self.u('preflight'), 'parent_dir') or '<parent dir from the preflight record>'
                for S in self.fork_stokes:
                    p(f'    unit {self.u("fork", S)}')
                    env = self.env(parent_dir=par)[1]
                    cmd([self.py, self.script('multiples_fork.py'), 'run', S], env, os.path.join(self.U, f'fork_{S}.log'))
                    cmd([self.py, self.script('multiples_fork.py'), 'check', S], env, os.path.join(self.U, f'fork_{S}.log'))
                if self.fork_stokes:
                    preds(self.u('fork', self.fork_stokes[0]))
                p('    writes: fork_<S>/, source_catalogs_<S>_f{wb,sb}/ (previous moved aside); class fork_catalog; '
                  'gates D-G20' + (', D-G23 (associate records current)' if self.first_stage == 'fork' else ''))
                p(f'    {self.axis_plan()} (its validity runs of ops/p3s2_conform.py, in place)')
            elif stage in ('union', 'identity', 'localize', 'list'):
                if self.partial_stokes:
                    p(f'    REFUSED: {stage} needs both Stokes (--stokes {",".join(self.stokes)})')
                preds(self.u(stage))
                if stage == 'union':
                    last = max([(self.chain.get(x) or {}).get('finished') or '' for x in self.preds[self.u('identity')]
                                if x != self.u('union')] or [''])
                    newer = [t for t, _ in self.chain.forced_records() if t >= last]
                    p(f'    D-G22 forced record newer than {last or "(no associate/fork record)"}: '
                      + (f'yes ({newer[-1]})' if newer else 'NO - would refuse'))
                    p('    ported PYU0 over the files the associate records list; writes source_catalogs/<band>_{sources_survivors,'
                      'sources_master,source_members}.csv (previous moved aside); class union_catalog')
                elif stage == 'identity':
                    if self.design_b:
                        p('    design B (WAVE2 GROUPING): identity_id / identity_bands / identity_tiers / identity_n written from the '
                          'grouping of each Stokes into every tier survivors file and the union (grouping_stage.identity_writeback); '
                          'p3s3_identity.py is not run (its single linkage would replace the ruled identities)')
                        p('    gate: the recorded survivors only; every row named by its design-B identity; class identity_table')
                    else:
                        cmd([self.py, self.script('p3s3_identity.py'), self.U], self.env()[1], self.log)
                        p('    gate: the files the module globs = the recorded survivors (stale dirs refuse); class identity_table')
                elif stage == 'localize':
                    cmd([self.py, self.script('build_localizations.py'), self.U], self.env()[1], self.log)
                    p('    gate: the glob = the recorded survivors; writes source_catalogs/localizations.csv, '
                      'localization_offsets.csv; class localization_table')
                else:
                    out = os.path.join(self.U, c.catalog_localize.LIST_NAME.format(label=self.label, utc=self.ts))
                    cmd([self.py, self.script('p3s2_transient_list.py'), self.U, out], self.env()[1], self.log)
                    p(f'    then TRANSIENT_LIST_{self.label}_latest.csv -> it; class transient_list')
        p(f'\n  records: {self.U}/_records/catalog/{self.label}.<stage>.json; stage dirs {self.label_dir}/stage_<stage>/')
        return 0


def run(args, run, stages):
    """Entry point of the deep full path (steps/catalog.py dispatches here)."""
    d = DeepRun(args, run, stages)
    if run.dry_run:
        return d.plan()
    d.execute()
    return None
