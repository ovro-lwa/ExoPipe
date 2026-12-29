"""catalog --tier sublst - the 10-minute (sub-LST) catalogue chain of ONE LST of one search arm.

Ports ops/sublst_catalog_chain.sh, ops/sublst_catalogs.sh (stages prep, veto, build, buildv), the search-complete and
parent CHECKS of ops/sublst_catalog_publish.sh and the reference tie of ops/sublst_resume_from_tie.sh. The in-place modules
(exopipe_ops, clv15; roots = the site file's LEGACY_CODE_ROOTS, which name the frozen tree of the run being shadowed) run
unchanged in children through core/legacy.run with the environment, arguments and working directory production gives them;
the shell logic (gates, heredocs, sequencing, refusals) is Python here.

Unit of work: ONE LST of one arm per invocation (item kind 'lst': `--lsts 05h`; the runner chain 'sublst-lst' fans LSTs
out). Every stage is its own record unit '<LST>_<arm>.<stage>' (e.g. 05h_B.merge) under <out>/_records/catalog/, holding the
files it read (fingerprints), the files it wrote (product class + content tests), the in-place calls (argv, rc, log, child
code sha1) and the module's machine line. The catalogue directory U is --out (production: catalog_sublst.CAT_ROOT/catalog_<SFX>,
SFX = <arm> for 19h, else <LST>_<arm>; a production root, so refused while paths.PRODUCTION_WRITES is False).

Stages (--stages a,b / --from S / --until S; default all, in this order):
  preflight   search of the LST complete on its tree (S-G1: done >= 36 - 2 x NO_WINDOWS, no claim, no failure, search ended
              after the last tree-B build); parent catalogues current (S-G2: gate_inputs.parents on every subband of
              coadd_<LST> - CHECK ONLY: a stale set refuses naming `exopipe3 masters --tier sublst --stages sources`); flux
              bake (S-G5); sub-LST tables installed (S-G12); binding check of every [lit] key; pinned window-tie tables (md5)
  merge       collect layout by symlinks from search_<arm> (sublst_catalogs.sh:94-105) + p3s3_merge.py (S-G7), under
              catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH='drop-its-rows' without its staleness gate (wraps/merge_tenmin.py):
              the rows on nights excluded since their search are counted (excluded_since.py) and removed by conform; the
              attempts whose leave-one-out Masters hold such a night are listed as Masters to rebuild (LST-wide pass)
  tier-rules  tier rule 3 (deep-search refusals), tier rule 4 (failed flux scale), 10-minute elevation floor (S-G8..10)
  tie-pulsars sublst_pertie.py measure + frames on the rows near ATNF pulsars (S-G11)
  conform     p3s2_conform.py with the sub-LST tables, always (S-G6, S-G13, exopipe_ops 7042670) + TABLE-NOTES content test;
              it reads the RECORDED copy of the window-tie tables, pertie/conform_inputs/ (+ SHA256SUMS), and its logged
              checksum line must name that copy (S-G13.conform-inputs; sublst_catalogs.sh:183-196, exopipe_ops 074f96c)
  fitpos      sublst_fit_positions.py, template K per Stokes = fitting.K_TEMPLATE[('sublst', S)] (S-G14, exopipe_ops 70003ad),
              then the 10-minute elevation floor again at the FITTED positions (S-G10; exopipe_ops 24d2b39), then the
              2024-12-28 ghost-track gate there (S-G26; exopipe_ops d1616d6)
  select      select_v3.py (no verdict file, as production: question Q7) + p3s2_ephem_filter.py + split (S-G15)
  tie         sublst_pertie.py measure + frames on every selected row (S-G11: the window tie T1-T14 at the fitted positions)
  veto        leak_veto_sublst.py per (band, Stokes) of master_catalog.csv (S-G16; output unserved, B-24)
  build       source catalogs without the leak veto + localizations + rejected-source record (S-G18..S-G20); under
              design B the builder reads the tier-wide 10-minute grouping and its input loses the rows of the OMIT cells of
              the deep-omission decision table that grouping recorded - the one table of both Stokes, read once per stage
              (S-G28; grouping_stage.grouping_omission, wraps/builder_grouping.py DEEP OMISSION; the per-detection record
              gives them their own outcome). A key whose every selected row is in an OMIT cell is not built: no catalog
              directory, no builder record; its record part holds the omission outcomes and the unit's meta
              'omission_unbuilt' names the key ("all N selected rows in OMIT cells")
  buildv      source catalogs with the leak veto + localizations (S-G17; the same omission)
  tablefilter record only: complete-parent verdicts (tenmin_complete_parent.py on the recorded copy, by the noise values of
              this catalog's conformance, filter_noise) + table_filter.csv (make_table_filter_tenmin.py) + the TABLE-FILTER
              content test (S-G24; sublst_catalogs.sh:320-351, exopipe_ops 6c58469 + 5d98279); no-input when the no-veto
              build is not selected
  record      record only: the per-detection record detection_record_10min.csv.gz (tenmin_detection_record.py, its own content
              tests; the builds write their parts with P3_DETREC_BUILDER_OUT) (S-G25; sublst_catalogs.sh:353-358)
  test        PERTIE-TEST (flow interpreter) + ASTROM-FRAME-TEST (S-G21); copy of the small products to
              compare_<LST>/new_<arm>/catalog and the byte check of pertie_detections.csv (S-G22)
  compare     sublst_compare_19h.py at the levels selected, noveto, veto (non-gating, B-24)
  reftie      sublst_tie.py (reference-tie annotation, output unread; ruling S1 open)
`--from X` needs the record of the stage before X done and its outputs unchanged; master_catalog.csv (rewritten in place by
merge, tier-rules, conform, fitpos) is restored from the stage copy <out>/_records/catalog/<LST>_<arm>/stage_<name>/ when it
changed since. The tests (a) windows and (b) residuals of the sub-LST hand-over are masters / frames content-test classes run
by the chain before `pages` (refactor chat decision 6), not stages of this step.

Inputs:  search outputs paths.SUBLST_ROOT/search_<arm>/<LST>_*_[IV]/, the arm's window tree SUBLST_ROOT/tenmin_root_x2/<LST>_*/
         (frames.csv, NO_WINDOWS.txt), SUBLST_ROOT/coadd_<LST>/ masters, SUBLST_ROOT/parent_catalogs_<LST>/ (built by
         masters --stages sources), SUBLST_ROOT/catalog_inputs/ (roots, footprint catalogues, v1 flux table), the window
         stacks SUBLST_ROOT/<LST>/, the cubes, the search state ops/sublst_search_state_<arm>/{done,claims,failed},
         data_decisions.csv (rows on nights excluded since their search), the sub-LST bright-parent tables of the code tree.
Outputs (product classes): master_catalog.csv (merged_record -> tier_rule_removals -> conformant_catalog -> fitted_catalog),
         master_catalog_{deepsearch_refused,deepsearch_kept,fluxscale_refused,elevation_floor,elevation_floor_fitted,ghost_removed}.csv
         (tier_rule_removals), frame_times.csv
         (frame_table), selected_*.csv (selection), pertie/pertie_detections.csv (window_tie), pertie/conform_inputs/
         (csv_table: the tie tables conformance read + SHA256SUMS), table_filter.csv + table_inputs.csv + complete_parent/
         (csv_table), detection_record_10min.csv.gz + _columns.csv + _summary.json, leakveto/*.csv
         (leak_veto_table), source_catalogs_{noveto,veto}_<K>/ (source_catalog), localizations_{noveto,veto}/localizations.csv
         (localization_table), rejected.csv + rejected_index.npz + detection_ts.csv (rejected_record), the compare copy
         (compare_copy), compare summaries and tie_members.csv (csv_table), the preflight report (catalog_preflight).
         Same names and layout as production (DESIGN 11.1: no renames in the window).
Failure modes (exit 2, gate named in the record): S-G1..S-G22 and S-G24, S-G25 (2026-11-13) of spec section 5.2; S-G26
         (the ghost-track gate); S-G27 (the 10-minute grouping unit's cross-Stokes link, grouping_stage.link_unit); S-G28
         (the deep omission of the design-B grouping and builds: no decision table or coverage record, one missing,
         unreadable, changed since the grouping recorded it, Stokes I and V groupings on different tables, a row of a cell
         the table does not decide - a night newer than the table, named; grouping_stage.omission_of / grouping_omission);
         any
         in-place module exiting non-zero (its last machine line recorded); a [lit] key whose module literal differs from config; a module switch set in this
         process environment that would leak into the children; a missing shared config key (named). Exit 1 = error.
Per-hour vs intermittent: per LST once its search is complete (DESIGN 12.1: the sub-LST per-hour chain runs `catalog` after
         `search`). `--incremental --epochs <LST>_<date>` (the per-hour chain's item) runs this module's night pass, the
         grouping's incremental run with the night and the night's builds and views, behind a gate on the frozen state
         (lib/catalog/incremental_sublst.py).
         PER-HOUR NIGHT PASS (`--sublst-night YYYY-MM-DD --sublst-frozen-from <LST-wide catalog directory> --out <the
         night's own directory>`, never an LST-wide one: night_out_refusal; its side files always under <out>/_side;
         Gregg 2026-11-12, R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (1), (2)): the stages preflight to veto on ONE
         night's rows. The merge reads a night view of the search jobs (lib/catalog/night_view.py:
         the cumulative record files cut to the night's windows), never the jobs themselves; the conformance takes the
         bright-parent table's noise from the LST-wide pass's record (conform_table_noise.csv) and, for its pulsar step,
         the other nights' detections near ATNF pulsars from the LST-wide pass's second record
         (conform_pulsar_evidence.csv; both through the frozen mode of wraps/conform_noise.py), and refuses without
         either. The two records are read only when the LST-wide directory's own record of its conformance stage (same
         LST, same arm) is done and lists both files as they are now (frozen_records_refusal). Every other stage is the
         LST chain's, on the night's rows. No earlier night's row is judged again. (An all-nights REBUILD of an LST whose
         noise values are on record is judged by the same recorded values: `--sublst-noise-from <catalog directory>`,
         required for the units of catalog_conform.REBUILD_NOISE_MD5; noise_source_refusal.) A night pass ends at the leak veto
         unless stages are named. Its builds (`--stages build,buildv`, after the grouping's incremental run with
         `--group-night-dir <LST>=<the night's directory>`) are DELTA builds (_build_delta; Gregg 2026-11-13, answer 3 of
         R-GREGG-20261113-SPEEDUP-CHECKIN-TEN-ANSWERS): the builder on the identities the appended nights touch, its
         population statistics frozen from the all-nights build's record (wraps/builder_grouping.py FROZEN STATISTICS;
         an all-nights build under design B writes that record), the catalogs written to the night's own directory with
         a content test each. The same stages build the delta of every OTHER LST hour the night's grouping run
         touched (<night directory>/other_hours/<LST>), and of a key of this hour that got no row of the night but whose
         identities were regrouped: which build is owed is decided from content (lib/catalog/delta_build.key_state: the
         all-nights build or an earlier delta stands only under a certificate that the present grouping table leaves it
         untouched). The stage `view` (per-hour page append, design 2.3a) then writes, for every hour with a delta, a
         VIEW ROOT in the layout of an all-nights catalog directory (<night directory>/views/<LST>: the all-nights
         tables with the rows of touched identities replaced, each catalog content-tested, the localizations of the
         touched names computed on the view and the others carried) and the pass's index hour_views.json (every
         hour's root, state and certificates under the pass's grouping tables). NOT built for a night: the
         rejected-source record. The table filter, the detection record, the tests and the comparison are LST-wide and
         not offered for a night (NIGHT_STAGES; a night's pages carry the all-nights table_filter.csv,
         pages_sublst.NIGHT_ALL_NIGHTS_FILES).
"""
import ast
import collections
import contextlib
import copy
import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import types

TIER = 'sublst'
STAGES = ('preflight', 'merge', 'tier-rules', 'tie-pulsars', 'conform', 'fitpos', 'select', 'tie', 'veto', 'build',
          'buildv', 'tablefilter', 'record', 'test', 'compare', 'reftie')
# stages whose in-place modules are the heavy part of the chain: they run under the node's heavy-stage lock and memory gate
HEAVY = ('merge', 'tier-rules', 'tie-pulsars', 'conform', 'fitpos', 'select', 'tie', 'veto', 'build', 'buildv', 'tablefilter',
         'record', 'view', 'test', 'compare')
OPTIONAL = ('build', 'buildv', 'tablefilter', 'record', 'compare', 'reftie')   # may end no-input by configuration (not selected / switched off)
# PER-HOUR night pass (--sublst-night): the stages run for one night's rows when none is named (NIGHT_DEFAULT) and the chain
# of stages offered (NIGHT_STAGES: the builds are delta builds and run after the grouping's incremental run with this night;
# `view`, a night pass's own stage, writes the catalog view of every LST hour and the pass's index; the table filter, the
# detection record, the tests and the comparison are LST-wide)
NIGHT_DEFAULT = ('preflight', 'merge', 'tier-rules', 'tie-pulsars', 'conform', 'fitpos', 'select', 'tie', 'veto')
NIGHT_STAGES = NIGHT_DEFAULT + ('build', 'buildv', 'view')
IN_PLACE = ('master_catalog.csv',)                    # rewritten in place by merge, tier-rules, conform, fitpos
# THE RECORD OF THE 10-MINUTE FLOOR (FINDING-20261222-TENMIN-CHAIN-DOES-NOT-RECORD-FLOOR-ELEVATION-FUNCTION): each stage
# that applies the elevation floor (tier-rules: elevation_floor; fitpos: elevation_floor_fitted) writes stage.json beside
# its stage copy of master_catalog.csv, <recdir>/stage_<name>/, in the deep chain's layout and vocabulary (deep_chain
# write_stage_json; search/removal_rules ELEV_EPOCHS, ELEV_FUNCTIONS): the floor's elevation is the exact one
# (window_exact_elevations: astropy AltAz) at the frame's own mid-time - a 10-minute frame is its window, (DATE-OBS +
# DATE-END) / 2, the row of frame_times.csv whose date is <night>T<k>. The served runs carry their own floor record derived
# from these (lib/catalog/floor_record.py: the page placement and the cumulative build), which the hour email reads
# (lib/notify/sources.py floored_as)
FLOOR_STAGES = ('tier-rules', 'fitpos')
FLOOR_ELEV_EPOCH = 'frame-mid'
FLOOR_ELEV_FUNCTION = 'exact-altaz'
SPLIT_KEYS = ('V_sb', 'I_sb', 'V_wb', 'I_wb')         # sublst_catalogs.sh:235, :255 (order of the --rows and of the builds)
# environment variables the in-place sub-LST modules read that core/legacy.run does not clear (it clears P3_* only): a value
# inherited from the caller's shell would change a child's result silently, so the step refuses while one is set
LEAKY_ENV = ('ELEV_FLOOR', 'ENVELOPE_PCT', 'REF_MIN', 'MASTER_MIN_JY', 'K_ASTROM', 'R_ASTROM_DEG', 'SUBLST_TIE_NEED_GB',
             'SUBLST_CODE_ROOT', 'SUBLST_STACK_ROOT', 'SUBLST_CAT_DIR')
# read IN THIS PROCESS by the tier-rule functions (phase3_tier_rules imported here, as the heredocs import it)
INPROC_ENV = ('P3_COADD_RUN', 'P3_DEEP_SEARCH_STATE')


# =====================================================================================================================
# helpers shared by the tier modules (tier_snapshot imports them)
# =====================================================================================================================

def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def _record():
    from exopipe.phase3.core import record
    return record


def _placement():
    """core/placement, imported here (not at the top: the module runs as a stdlib-only child, `tier_sublst.py pcheck`)."""
    from exopipe.phase3.core import placement
    return placement


def refuse(msg):
    raise _record().Refusal(msg)


def utc(fmt='%Y-%m-%dT%H:%M:%SZ'):
    return time.strftime(fmt, time.gmtime())


def arg(args, *names, default=None):
    """The first of ``names`` present on args with a value (the dispatcher owns some dest names)."""
    for n in names:
        v = getattr(args, n, None)
        if v not in (None, '', []):
            return v
    return default


def shared(section, key, entry=None):
    """A value of a SHARED config section (owned by the catalog-deep draft); refuses, naming the key, when missing."""
    sec = _cfg().sections().get(section)
    if sec is None or not hasattr(sec, key):
        refuse(f'config key {section}.{key} is missing (spec catalog.md section 3; the shared catalog sections are the '
               f'catalog-deep draft\'s)')
    v = getattr(sec, key)
    if entry is not None:
        if not isinstance(v, dict) or entry not in v:
            refuse(f'config key {section}.{key}[{entry!r}] is missing (spec catalog.md section 3)')
        v = v[entry]
    return v


def legacy_root(name):
    """core.env.legacy_root, refusing (not KeyError) when the site file lacks the root."""
    from exopipe.phase3.core import env
    try:
        return env.legacy_root(name).rstrip('/')
    except KeyError as e:
        refuse(f'{e} - the in-place modules cannot be found (EXOPIPE3_SITE)')


def interpreter(key, dry=False):
    """The site interpreter PYTHON[key] (key in default, flow, py36); in --dry-run an unset key is shown, not refused."""
    from exopipe.phase3.core import legacy
    try:
        return legacy.interpreter(key)
    except _record().Refusal:
        if dry:
            return f'<site PYTHON[{key!r}] UNSET: would refuse>'
        raise


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def count_lines(path):
    """`wc -l` of a file (newline characters), 0 when it cannot be read."""
    try:
        with open(path, 'rb') as f:
            return sum(blk.count(b'\n') for blk in iter(lambda: f.read(1 << 20), b''))
    except OSError:
        return 0


def select_stages(args, stages, internal=(), label='sub-LST'):
    """Stages to run from --stages / --from / --until (dest names as the dispatcher may spell them). Unknown names exit 1.
    ``internal`` stages (runner items) run only when named in --stages."""
    raw = arg(args, 'stages')
    frm = arg(args, 'from_stage', 'stage_from', 'from_')
    until = arg(args, 'until_stage', 'stage_until', 'until')
    known = tuple(stages) + tuple(internal)
    if raw:
        want = [s.strip() for s in str(raw).split(',') if s.strip()]
        bad = [s for s in want if s not in known]
        if bad:
            raise SystemExit(f'error: unknown {label} stage(s) {bad}; stages: {", ".join(stages)}')
        sel = [s for s in known if s in want]
    else:
        sel = list(stages)
    for name, v in (('--from', frm), ('--until', until)):
        if v and v not in stages:
            raise SystemExit(f'error: {name} {v!r} is not a {label} stage; stages: {", ".join(stages)}')
    if frm:
        sel = [s for s in sel if s in internal or stages.index(s) >= stages.index(frm)]
    if until:
        sel = [s for s in sel if s in internal or stages.index(s) <= stages.index(until)]
    if not sel:
        raise SystemExit('error: no stage selected')
    return sel


class Log:
    """A driver log the way the shell drivers write it: `say` lines '<UTC> msg' appended (and echoed to stderr)."""

    def __init__(self, path, stamp='%Y-%m-%dT%H:%M:%SZ', tag=''):
        self.path, self.stamp, self.tag = path, stamp, tag

    def say(self, msg):
        line = f'{utc(self.stamp)} {self.tag}{msg}'
        print(line, file=sys.stderr, flush=True)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, 'a') as f:
            f.write(line + '\n')

    def raw(self, text):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, 'a') as f:
            f.write(text if text.endswith('\n') else text + '\n')


def last_line(text, pattern):
    """The last line of ``text`` matching the regular expression ``pattern`` ('' when none)."""
    hits = [ln for ln in (text or '').splitlines() if re.search(pattern, ln)]
    return hits[-1] if hits else ''


def call(ctx, s, target, args, python='default', env=None, log=None, cwd=None, timeout=None, nice=None, tail_lines=40):
    """core/legacy.run of one in-place script (the ONE child runner, refactor chat decision 1); the call is recorded on the
    stage's unit. ``timeout`` (s): the call's limit (production's `timeout`), none by default; ``nice``: the child's niceness
    increment (production's `nice -n`), none by default; ``tail_lines``: the lines of the log's end returned in the result's
    tail (legacy.run's). Returns the LegacyResult."""
    from exopipe.phase3.core import legacy
    os.makedirs(os.path.dirname(log), exist_ok=True)
    return legacy.run(target, args, python=python, env=env or {}, cwd=cwd, log=log, unit=s.u, timeout=timeout, nice=nice,
                      tail_lines=tail_lines)


def need_ok(res, what, pattern=None, say=None):
    """Refuse the stage unless the in-place call ended rc 0 (production: any non-zero exit stops the chain)."""
    if res.ok:
        return
    line = last_line(res.tail, pattern) if pattern else ''
    tail = [ln for ln in (res.tail or '').splitlines() if ln.strip()][-1:] or ['(no output)']
    if say:
        say()
    refuse(f'{what}: exit {res.rc}: {(line or tail[0])[:300]}')


def env_leaks(names, prefixes=()):
    """Refuse while the process environment holds a module switch a child would inherit (core/legacy.run clears P3_* only)."""
    hit = sorted(k for k in os.environ if k in names or any(k.startswith(p) for p in prefixes))
    if hit:
        refuse(f'module switch(es) {hit} set in this environment would reach the in-place modules (legacy.run clears only '
               f'P3_*): unset them; every value comes from config')


@contextlib.contextmanager
def stdout_to(path):
    """Send this process's stdout (prints of an in-process legacy function) to a log, as the heredoc's `>> log`."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a') as f, contextlib.redirect_stdout(f):
        yield


# ---- binding check: config value == the in-place module's literal (AST, no import side effects) ----------------------

class _Unresolved(Exception):
    pass


def _ev(node, env):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_ev(e, env) for e in node.elts)
    if isinstance(node, ast.Dict):
        return {_ev(k, env): _ev(v, env) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ev(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else +v
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _ev(node.left, env) + _ev(node.right, env)
    if isinstance(node, ast.Name):
        if node.id in env and env[node.id] is not _Unresolved:
            return env[node.id]
        raise _Unresolved(node.id)
    if isinstance(node, ast.JoinedStr):
        out = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                out.append(str(v.value))
            elif isinstance(v, ast.FormattedValue) and v.format_spec is None and v.conversion in (-1, None):
                out.append(str(_ev(v.value, env)))
            else:
                raise _Unresolved('f-string')
        return ''.join(out)
    if isinstance(node, ast.Call):
        f, name = node.func, ''
        while isinstance(f, ast.Attribute):
            name = '.' + f.attr + name
            f = f.value
        if isinstance(f, ast.Name):
            name = f.id + name
        a = [_ev(x, env) for x in node.args]
        if name == 'os.path.join':
            return os.path.join(*a)
        if name == 'os.environ.get' and len(a) == 2:
            return a[1]                                     # the module's DEFAULT (environment not read)
        if name in ('float', 'int', 'str', 'tuple') and len(a) == 1:
            return {'float': float, 'int': int, 'str': str, 'tuple': tuple}[name](a[0])
        raise _Unresolved(name)
    raise _Unresolved(type(node).__name__)


def module_literals(path):
    """{name: value} of the module-level assignments of a Python file whose value is a literal (or built from earlier
    literals by os.path.join, f-strings, os.environ.get defaults, float/int); other names map to _Unresolved."""
    tree = ast.parse(open(path).read(), path)
    env = {}

    def bind(tgt, val):
        if isinstance(tgt, ast.Name):
            try:
                env[tgt.id] = _ev(val, env)
            except _Unresolved:
                env[tgt.id] = _Unresolved
        elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, (ast.Tuple, ast.List)) \
                and len(tgt.elts) == len(val.elts):
            for t, v in zip(tgt.elts, val.elts):
                bind(t, v)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                bind(tgt, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            bind(node.target, node.value)
    return env


def _norm(v):
    if isinstance(v, (list, tuple)):
        return tuple(_norm(x) for x in v)
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return float(v)
    return v


def _resolve(target, lits):
    if isinstance(target, str):
        if target not in lits:
            raise _Unresolved(f'{target} not defined at module level')
        if lits[target] is _Unresolved:
            raise _Unresolved(f'{target} is not a literal')
        return lits[target]
    if isinstance(target, dict):
        return {k: _resolve(t, lits) for k, t in target.items()}
    if isinstance(target, (list, tuple)):
        return tuple(_resolve(t, lits) for t in target)
    raise _Unresolved(repr(target))


def binding_check(table):
    """Check [lit] bindings: table = {'section.KEY': (root name, file, target)}; target = a module-level name, or a tuple /
    dict of names (composite keys). Returns [(key, status, config value, module value, where)], status 'ok', 'MISMATCH' or
    'unbound' (file missing, or the name is not a literal)."""
    cfg = _cfg()
    cache, out = {}, []
    for key, (root, fname, target) in table.items():
        sec, _, k = key.partition('.')
        want = getattr(cfg.sections()[sec], k)
        path = os.path.join(legacy_root(root), fname)
        tgt = target if isinstance(target, str) else '+'.join(map(str, target.values() if isinstance(target, dict) else target))
        where = f'{root}/{fname}:{tgt}'
        try:
            if path not in cache:
                cache[path] = module_literals(path)
            got = _resolve(target, cache[path])
        except (OSError, SyntaxError, _Unresolved) as e:
            out.append((key, 'unbound', want, None, f'{where} ({e})'))
            continue
        out.append((key, 'ok' if _norm(got) == _norm(want) else 'MISMATCH', want, got, where))
    return out


def binding_gate(u, rows, plan, dry):
    mism = [r for r in rows if r[1] == 'MISMATCH']
    unb = [r for r in rows if r[1] == 'unbound']
    plan.append(f'binding check: {sum(1 for r in rows if r[1] == "ok")} ok, {len(mism)} mismatch, {len(unb)} unbound')
    for r in mism + unb:
        plan.append(f'   {r[1]:8s} {r[0]} config={r[2]!r} module={r[3]!r} ({r[4]})')
    u.meta['binding'] = [{'key': r[0], 'status': r[1], 'where': r[4]} for r in rows]
    u.check('binding.lit-keys', not mism, value=len(mism),
            detail='; '.join(f'{r[0]}: config {r[2]!r} != {r[3]!r} ({r[4]})' for r in mism[:5]))
    if mism and not dry:
        refuse('binding check: config differs from the in-place literal for ' + '; '.join(
            f'{r[0]} (config {r[2]!r}, {r[4]} {r[3]!r})' for r in mism[:5]))


def env_defaults_differ(pairs, lits):
    """{VAR: str(value)} for each (config value, VAR, module name) whose config value differs from the module's own default:
    production passes none of these, so the environment equals production's while they agree."""
    out = {}
    for value, var, name in pairs:
        d = lits.get(name, _Unresolved)
        if d is _Unresolved or _norm(d) != _norm(value):
            out[var] = str(value)
    return out


# ---- stage records ---------------------------------------------------------------------------------------------------

def stage_record(out_root, unit):
    return _record().load_record(out_root, 'catalog', unit)


def output_fingerprints(paths):
    rec = _record()
    return {os.path.abspath(p): rec.fingerprint(p) for p in paths if os.path.isfile(p)}


def out_of_order(earlier, later):
    """Why the record ``later`` cannot stand on the record ``earlier`` of a stage before it, else None: it started before
    the earlier stage finished, so that stage ran again after it (a stage run again rewrites what the later one read; a
    later stage refused for space before it was opened keeps its old done record, core/record.Run.unit). Times are the
    records' UTC stamps to the second; equal is in order. A record without a stamp is not judged."""
    end, start = (earlier or {}).get('finished') or '', (later or {}).get('started') or ''
    if end and start and start < end:
        return f'started {start}, before {earlier.get("unit") or "the earlier stage"} finished ({end})'
    return None


def check_from(out_root, unit_prefix, stages, first, recdir, in_place=(), ok_status=('done', 'no-input'), roots=None):
    """`--from stages[first]`: the record of the stage before must be done (or a recorded no-input of an optional stage) and
    its file outputs unchanged; each file rewritten IN PLACE is checked against the latest earlier stage that wrote it and,
    when it changed since, restored from that stage's copy (<recdir>/stage_<name>/) if the copy matches the record.
    Returns notes; refuses otherwise (DESIGN 11.5: a stage reads only what the previous stage's record lists).
    The record of the stage before must also be newer than the records of the stages before it (out_of_order).
    roots: the directories the run's stages write their outputs in (default: out_root alone); a recorded output outside
    every one of them refuses. tier_snapshot on a production root passes its rechain_<NAME> and tie cache under
    catalog_snapshot.BATCH_DIR as well (review of PR 35, F1)."""
    rec = _record()
    prev = f'{unit_prefix}.{stages[first - 1]}'
    r = stage_record(out_root, prev)
    if r is None:
        refuse(f'--from {stages[first]}: no record of the previous stage {prev} under {out_root}/_records/catalog/')
    if r.get('status') not in ok_status:
        refuse(f'--from {stages[first]}: the previous stage {prev} is {r.get("status")} ({r.get("reason")})')
    for s in stages[:first - 1]:
        why = out_of_order(stage_record(out_root, f'{unit_prefix}.{s}'), r)
        if why:
            refuse(f'--from {stages[first]}: the record of the previous stage {prev} {why}: that stage ran again since; run '
                   f'--from {stages[first - 1]}')
    notes = []
    roots = tuple(os.path.abspath(d) + os.sep for d in (roots or (out_root,)))

    def _inside(p, unit):
        # a record names its outputs by absolute path: a copied run directory keeps its source's paths, and a check or a
        # restore through them would read or rewrite the source (speed-up session finding 2026-11-13)
        if not os.path.abspath(p).startswith(roots):
            where = ', '.join(r.rstrip(os.sep) for r in roots)
            refuse(f'--from {stages[first]}: the record of {unit} names {p}, outside {where} (a copied run directory '
                   f'keeps the paths of the one it was copied from); run the chain in this directory from its first stage')
        return p

    for p, fp in ((r.get('meta') or {}).get('output_fingerprints') or {}).items():
        _inside(p, prev)
        if os.path.basename(p) in in_place:
            continue
        if not rec.same_fingerprint(fp, rec.fingerprint(p)):
            refuse(f'--from {stages[first]}: {p} changed since the stage {prev} recorded it')
    for name in in_place:
        for st in reversed(stages[:first]):
            rr = stage_record(out_root, f'{unit_prefix}.{st}')
            fps = ((rr or {}).get('meta') or {}).get('output_fingerprints') or {}
            hit = [p for p in fps if os.path.basename(p) == name]
            if not hit:
                continue
            p, fp = _inside(hit[0], f'{unit_prefix}.{st}'), fps[hit[0]]
            if rr.get('status') != 'done':
                refuse(f'--from {stages[first]}: {name} was last written by {unit_prefix}.{st}, whose record is '
                       f'{rr.get("status")}')
            if rec.same_fingerprint(fp, rec.fingerprint(p)):
                break
            copy = os.path.join(recdir, f'stage_{st}', name)
            if os.path.exists(copy) and rec.same_fingerprint(fp, rec.fingerprint(copy)):
                shutil.copy2(copy, p)
                notes.append(f'restored {p} from the stage copy {copy} ({unit_prefix}.{st})')
                break
            refuse(f'--from {stages[first]}: {p} changed since {unit_prefix}.{st} wrote it and no matching stage copy')
    return notes


def _exclusions_fp():
    try:
        from exopipe.phase3.core import exclusions
        return exclusions.for_tier('sublst').fingerprint()
    except Exception as e:          # recorded; the merge's staleness gate (in place) is what enforces exclusions
        return {'error': str(e)}


class Stage:
    """One stage run: its unit record, the files it read and wrote, the stage copy of in-place files."""

    def __init__(self, ctx, name, u, tier=TIER, in_place=IN_PLACE):
        self.ctx, self.name, self.u, self.tier, self.in_place = ctx, name, u, tier, in_place
        self.written = []

    def inp(self, *paths):
        for p in paths:
            if p and os.path.exists(p):
                self.u.add_input(p)

    def code(self, *scripts):
        """The in-place scripts this stage runs: their bytes identify the code of the unit (DESIGN 11.5)."""
        self.inp(*scripts)

    def out(self, path, cls, **kw):
        if not os.path.exists(path):
            refuse(f'{self.name}: expected output {path} was not written')
        self.u.add_output(path, cls, tier=self.tier, **kw)
        self.written.append(path)

    def keep_stage_copy(self):
        """The stage copy of the in-place files (<recdir>/stage_<name>/); a stage that applies the elevation floor
        (FLOOR_STAGES) also writes stage.json there, the record of the floor's elevation that copy went through, with the
        sha256 of the copy it describes (master_catalog_sha256) - written only when this call made that copy, an earlier
        run's record removed before the copy is replaced. A copy rewritten later by a tree without this writer (v2
        603a6dcb and older: copies only) no longer has the record's sha256, so the record is not its record
        (lib/catalog/floor_record.py catalog_floor)."""
        d = os.path.join(self.ctx.recdir, f'stage_{self.name}')
        sj = os.path.join(d, 'stage.json')
        floor = self.name in FLOOR_STAGES
        if floor and os.path.lexists(sj):
            os.remove(sj)
        copied = []
        for name in self.in_place:
            p = os.path.join(self.ctx.U, name)
            if os.path.exists(p):
                os.makedirs(d, exist_ok=True)
                shutil.copy2(p, os.path.join(d, name))
                copied.append(name)
        if floor and 'master_catalog.csv' in copied:
            from exopipe.phase3.lib.catalog import floor_record
            _record().atomic_write_json(sj, dict(           # the stage's run record, not a product
                stage=self.name, elev_epoch=FLOOR_ELEV_EPOCH, elev_function=FLOOR_ELEV_FUNCTION,
                master_catalog_sha256=floor_record.sha256_file(os.path.join(d, 'master_catalog.csv')), run_dir=self.ctx.U,
                label=self.ctx.unit, run_id=getattr(getattr(self.ctx, 'run', None), 'run_id', None), written=utc()),
                place=False)

    def close(self):
        self.u.meta['output_fingerprints'] = output_fingerprints(self.written)
        self.u.meta['exclusions'] = _exclusions_fp()


class DryUnit:
    """Stand-in unit for --dry-run planning (records nothing)."""

    def __init__(self):
        self.meta, self.notes = {}, []

    def check(self, *a, **k):
        pass

    def note(self, t):
        self.notes.append(t)

    def add_input(self, *a, **k):
        pass

    def add_output(self, *a, **k):
        pass

    def set_admitted(self, *a):
        pass


def heavy_lock_refusal(path):
    """The heavy-stage lock file may be CREATED under a production root only when paths.PRODUCTION_WRITES or the run's
    own allowance key (CFG.run_writes_allowed; 'catalog:sublst:epoch') opens it; an existing lock is only opened and
    locked. None, or the reason."""
    c = _cfg()
    root = c.production_root_of(path)
    if os.path.exists(path) or root is None or c.run_writes_allowed(path):
        return None
    return (f'the heavy-stage lock {path} does not exist and lies under the production root {root}; neither '
            f'paths.PRODUCTION_WRITES nor this run\'s allowance key opens it, so the run may not create it')


def heavy_lock(path):
    """flock of the node's heavy-stage lock (sublst_catalog_chain.sh:26); held until the returned file is closed."""
    import fcntl
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, 'a')
    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def chain_log_refusal(ctx):
    """A production pass under an allowance key (the frozen state's one-time rebuild, cli.PERHOUR_BACKFILLS
    'catalog:sublst:rebuild', or its table filter 'catalog:sublst:tablefilter') appends to its chain log under
    paths.OPS_ROOT (ctx.chain_log, as sublst_catalog_chain.sh does): the reason it may not, unless its key names that
    exact file (paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES) or paths.PRODUCTION_WRITES is set; None for a
    non-production pass, whose chain log is under <out>/_side."""
    if not ctx.prod or ctx.cfg.run_writes_allowed(ctx.chain_log):
        return None
    return (f'the production chain log {ctx.chain_log} is under paths.OPS_ROOT and neither paths.PRODUCTION_WRITES nor '
            f'this run\'s allowance key ({ctx.cfg.allow_key!r}) names it in paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES')


def pcheck_refusal(ctx, sel):
    """A production pass whose stages include preflight writes the parents check's output under paths.OPS_ROOT
    (ctx.pcheck_txt, sublst_parentcheck_<LST>.txt, as sublst_catalog_chain.sh does): the reason it may not, unless
    paths.PRODUCTION_WRITES is set or the run's allowance key names that exact file (paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES;
    'catalog:sublst:allnights'); None for a run without preflight or a non-production pass (the file under <out>/_side)."""
    if 'preflight' not in sel or not ctx.prod or ctx.cfg.run_writes_allowed(ctx.pcheck_txt):
        return None
    return (f'the parents check\'s output {ctx.pcheck_txt} is under paths.OPS_ROOT and neither paths.PRODUCTION_WRITES nor '
            f'this run\'s allowance key ({ctx.cfg.allow_key!r}) names it in paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES')


# the 10-minute switch's all-nights rebuild (cli.PERHOUR_BACKFILLS; docs/specs/tenmin_switch.md, route R1)
ALLNIGHTS_KEY = 'catalog:sublst:allnights'


def allnights_out_refusal(ctx):
    """The switch's all-nights rebuild (allowance key ALLNIGHTS_KEY) writes the LST's production catalog directory in place
    only from an ABSENT directory: the earlier generation is moved into the switch's quarantine Run first, so no file of it
    is overwritten or mixed into the new one. Allowed: no directory; an empty one; or one whose every unit record
    (_records/catalog/*.json) was written under this key (a keyed run resumed after a refusal; files with no record of
    their own beside them are that run's). The reason otherwise; None for any other key or a non-production pass."""
    if getattr(ctx.cfg, 'allow_key', None) != ALLNIGHTS_KEY or not ctx.prod or not os.path.exists(ctx.U):
        return None
    top = sorted(os.listdir(ctx.U))
    recs = sorted(glob.glob(os.path.join(ctx.U, '_records', 'catalog', '*.json')))
    if not top:
        return None
    other = []
    for p in recs:
        try:
            with open(p) as f:
                r = json.load(f)
            k = 'a staged build, placed' if r.get('placed') else r.get('allow_key')
        except (OSError, ValueError) as e:
            k = f'unreadable ({e})'
        if k != ALLNIGHTS_KEY:
            other.append(f'{os.path.basename(p)} ({k!r})')
    if recs and not other:
        return None
    what = (f'{len(other)} unit record(s) not written under this key: ' + ', '.join(other[:4])) if other else \
        f'{len(top)} entr(ies) and no unit record: ' + ', '.join(top[:6])
    return (f'the all-nights rebuild ({ALLNIGHTS_KEY!r}) writes {ctx.U} only from an absent directory, and it holds an '
            f'earlier generation ({what}): move that generation into the switch\'s quarantine Run first '
            f'(docs/specs/tenmin_switch.md), never build over it')


def allnights_built_refusal(U):
    """None when the catalog directory ``U`` holds the switch's all-nights rebuild, finished: unit records under
    _records/catalog, every one written under ALLNIGHTS_KEY, a done veto unit among them (the last stage of the key's
    form), the band-key clamps on record (clamp_record_refusal), for a unit of catalog_conform.REBUILD_NOISE_MD5 its
    conformance judged by the recorded noise values (noise_record_refusal), and a staged build placed there: its placing
    finished (placed_refusal). Else the reason - what the switch's re-rate
    (lib/catalog/deep_omission.splice_key_refusal) and regroup (lib/catalog/grouping_stage.regroup_key_refusal) refuse on."""
    recs = sorted(glob.glob(os.path.join(U, '_records', 'catalog', '*.json')))
    if not recs:
        return f'{U} holds no unit record: no all-nights rebuild ({ALLNIGHTS_KEY!r}) was run into it'
    other, veto, units = [], False, {}
    for p in recs:
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, ValueError) as e:
            r = {'allow_key': f'unreadable ({e})'}
        units[str(r.get('unit') or '')] = r
        if r.get('allow_key') != ALLNIGHTS_KEY:
            other.append(f'{os.path.basename(p)} ({r.get("allow_key")!r})')
        veto = veto or (str(r.get('unit') or '').endswith('.veto') and r.get('status') == 'done')
    if other:
        return (f'{U} holds {len(other)} unit record(s) not written by the all-nights rebuild ({ALLNIGHTS_KEY!r}): '
                + ', '.join(other[:4]))
    if not veto:
        return f'{U}: the all-nights rebuild ({ALLNIGHTS_KEY!r}) has not finished its veto stage'
    return clamp_record_refusal(U, units) or noise_record_refusal(U, units) or placed_refusal(U, units)


def placed_refusal(U, units):
    """None when no unit record of ``units`` says that it was placed from a staged build (lib/catalog/place_staged), or when the
    placing's own record, in the journal they name, is done: its content tests passed at this path; and when no later run of the
    placing (its records <unit>.place.again_<UTC>; the last one that read the directory counts) found it changed. Else the
    reason."""
    for u, r in sorted(units.items()):
        if r.get('placed'):
            J, unit = str(r['placed'].get('journal')), u.rsplit('.', 1)[0] + '.place'
            st = (stage_record(J, unit) or {}).get('status')
            if st != 'done':
                return (f'{U} was placed from a staged build and its placing is not finished (record {unit} under {J}: {st}): '
                        f'run the placing again (docs/specs/tenmin_switch.md step 5)')
            again = sorted(glob.glob(os.path.join(J, '_records', 'catalog', f'{unit}.again_*.json')))
            for name in (os.path.basename(p)[:-len('.json')] for p in reversed(again)):
                a = stage_record(J, name) or {}
                if (a.get('meta') or {}).get('read_at_production'):      # (a run refused before that says nothing about it)
                    if a.get('status') != 'done':
                        return (f'{U}: the last run of its placing found it other than as placed (record {name} under {J}: '
                                f'{str(a.get("reason"))[:300]}): put that right and run the placing again')
                    break
    return None


# the all-nights stages whose unit record proves the elevation band key was clamped: {stage: (the record's meta key, the done
# line's start, lines wanted)} - the conformance's bright-parent table (A5) and the two window ties' fallback bins (A4:
# measure and frames). The table filter runs under its own key, after the regroup, and refuses without its own done line.
CLAMP_RECORDS = {'conform': ('table_key_clamp', 'CONFORM-KEY-CLAMP done', 1),
                 'tie-pulsars': ('pertie_clamp', 'PERTIE-CLAMP done', 2),
                 'tie': ('pertie_clamp', 'PERTIE-CLAMP done', 2)}


def clamp_record_refusal(U, units):
    """None when the unit records ``units`` ({unit: record}) of the catalog directory ``U`` hold the elevation band-key
    clamps' done lines (CLAMP_RECORDS), else the reason. A catalog built without the clamp judged rows between the exact
    floor and the tables' lowest formula edge by another table (AMEND-20261222-ELEVATION-CONVENTIONS-A4 / -A5): it enters no
    tier-wide product."""
    bad = []
    for stage, (key, start, n) in CLAMP_RECORDS.items():
        rs = [r for u, r in units.items() if u.endswith('.' + stage) and r.get('status') == 'done']
        if not rs:
            bad.append(f'no done {stage} unit')
        for r in rs:
            got = (r.get('meta') or {}).get(key)
            got = [got] if isinstance(got, str) else list(got or ())
            if len(got) != n or not all(str(x).startswith(start) and 'no band-key clamp' not in str(x) for x in got):
                bad.append(f'{r.get("unit")}: meta.{key} is {str(got)[:160]} ({n} {start!r} line(s) expected)')
    if bad:
        return (f'{U}: the elevation band-key clamp is not on record - ' + '; '.join(bad) + ' - rebuild the catalog with the '
                f'clamps (AMEND-20261222-ELEVATION-CONVENTIONS-A4, -A5)')
    return None


def noise_record_refusal(U, units):
    """None when every done conformance among the unit records ``units`` of the catalog directory ``U`` whose noise values are
    pinned (catalog_conform.REBUILD_NOISE_MD5) was judged by those values: its record names the pinned md5 (meta
    table_noise_md5, written by a rebuild with --sublst-noise-from only), and the directory's own record has it. Else the
    reason: a catalog judged by noise values recomputed from its own rows enters no tier-wide product."""
    pins = shared('catalog_conform', 'REBUILD_NOISE_MD5')
    bad = []
    for u, r in sorted(units.items()):
        if not u.endswith('.conform') or r.get('status') != 'done' or u[:-len('.conform')] not in pins:
            continue
        pin, own = pins[u[:-len('.conform')]], conform_noise_record(U)
        got = (r.get('meta') or {}).get('table_noise_md5')
        if got != pin:
            bad.append(f'{u}: meta.table_noise_md5 is {got!r}, the recorded values have {pin}')
        try:
            m = md5_file(own)
        except OSError as e:
            m = f'unreadable ({e})'
        if m != pin:
            bad.append(f'{own} has md5 {m}, the recorded values have {pin}')
    if bad:
        return (f'{U}: the conformance was not judged by the recorded noise values of the bright-parent table - ' + '; '.join(bad)
                + ' - rebuild the catalog with --sublst-noise-from (catalog_conform.REBUILD_NOISE_MD5)')
    return None


def mem_gate(ops, need_gb, wait_s, label, log):
    """ops/node_mem_gate.sh NEED WAIT LABEL (bash, in place; runner admission --mem-gb pending, K7). Returns (ok, line)."""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, 'a') as lf:
        p = subprocess.run(['bash', os.path.join(ops, 'node_mem_gate.sh'), str(need_gb), str(wait_s), label],
                           stdout=subprocess.PIPE, stderr=lf, universal_newlines=True, stdin=subprocess.DEVNULL)
        lf.write(p.stdout)
    return p.returncode == 0, last_line(p.stdout, 'MEM-GATE')


# =====================================================================================================================
# the sub-LST context
# =====================================================================================================================

def parse_lst(args):
    raw = arg(args, 'lsts')
    if not raw:
        raise SystemExit('error: catalog --tier sublst needs --lsts <LST> (one LST per invocation, e.g. --lsts 05h)')
    from exopipe.phase3.core import cells
    lsts = cells.expand(raw, universe=cells.LSTS, kind='LST')
    try:
        lsts = [cells.parse_lst(x) for x in lsts]
    except ValueError as e:
        raise SystemExit(f'error: {e}')
    if len(lsts) != 1:
        raise SystemExit(f'error: catalog --tier sublst runs ONE LST per invocation (the catalogue directory --out is per '
                         f'LST); got {lsts} - submit one item per LST (exopipe3 run, chain sublst-lst)')
    return lsts[0]


def sfx_of(lst, arm):
    return arm if (lst == '19h' and _cfg().catalog_sublst.SFX_19H_LEGACY) else f'{lst}_{arm}'


def lst_catalog_dir(lst, arm):
    """Production catalogue directory of hour ``lst`` and ``arm``: catalog_sublst.CAT_ROOT/catalog_<SFX>
    (sublst_catalogs.sh:27). default_out's rule; `pages --tier sublst --sublst-catalog-frozen` reads the frozen
    catalog of an hour through it."""
    return os.path.join(_cfg().catalog_sublst.CAT_ROOT, f'catalog_{sfx_of(lst, arm)}')


def default_out(args):
    """Production catalogue directory of the LST: catalog_sublst.CAT_ROOT/catalog_<SFX> (sublst_catalogs.sh:27)."""
    c = _cfg().catalog_sublst
    arm = arg(args, 'sublst_arm', default=c.ARM)
    try:
        lst = parse_lst(args)
    except SystemExit:
        return c.CAT_ROOT
    return lst_catalog_dir(lst, arm)


def night_out_refusal(out, lst, arm, unit):
    """Why ``out`` may not be a night pass's directory ('' = it may). A night's pass writes its own directory, never an
    LST-wide one: not under production's LST-wide catalog root catalog_sublst.CAT_ROOT (the catalog, collect and state
    directories of the LST chains), not the hour's published run, and not a directory holding the record of a stage that only
    an LST-wide pass runs (STAGES outside NIGHT_STAGES). A directory under another production root is allowed (the per-hour
    chain's catalog_sublst.NIGHT_DIR); the CLI refuses every production root while paths.PRODUCTION_WRITES is False."""
    cfg = _cfg()
    real = os.path.realpath(out)

    def under(root):
        r = os.path.realpath(root)
        return real == r or real.startswith(r.rstrip('/') + '/')
    if under(cfg.catalog_sublst.CAT_ROOT):
        return f'--out {out} is under catalog_sublst.CAT_ROOT {cfg.catalog_sublst.CAT_ROOT} (the LST chains\' own directories)'
    run = os.path.join(cfg.paths.TRANSIENTS_ROOT, cfg.catalog_omission.TENMIN_RUN.format(hh=lst[:2], arm=arm))
    if real == os.path.realpath(run):
        return f'--out {out} is the published run of {lst}'
    wide = []
    for s in STAGES:                     # a stage record without the night in its meta (night_meta) is an LST-wide pass's
        r = stage_record(out, f'{unit}.{s}')
        if r is not None and (s not in NIGHT_STAGES or not (r.get('meta') or {}).get('night')):
            wide.append(s)
    if wide:
        return f'--out {out} holds records of the LST-wide stage(s) {", ".join(wide)} of {unit}'
    return ''


def night_meta(ctx):
    """The unit meta of a night pass's stage: its night (night_out_refusal tells a night pass's records by it)."""
    return {'night': ctx.night} if ctx.night else {}


class Ctx:
    """Everything one LST's chain needs (paths as sublst_catalogs.sh:20-30 builds them)."""

    def __init__(self, args, run):
        cfg = _cfg()
        c = cfg.catalog_sublst
        self.args, self.run, self.cfg, self.c = args, run, cfg, c
        self.dry = bool(run.dry_run)
        self.lst = parse_lst(args)
        self.arm = arg(args, 'sublst_arm', default=c.ARM)
        if self.arm not in c.ARM_TREES:
            raise SystemExit(f'error: --sublst-arm {self.arm!r}: arms {", ".join(c.ARM_TREES)}')
        self.hh = self.lst.rstrip('h')
        self.label = c.LABEL.format(hh=self.hh, arm=self.arm)
        self.low = self.label.lower()
        self.sfx = sfx_of(self.lst, self.arm)
        self.unit = f'{self.lst}_{self.arm}'
        builds = arg(args, 'sublst_builds')
        self.builds = tuple(b.strip() for b in builds.split(',') if b.strip()) if builds else tuple(c.BUILDS)
        bad = [b for b in self.builds if b not in ('noveto', 'veto')]
        if bad:
            raise SystemExit(f'error: --sublst-builds {bad}: builds are noveto, veto')
        sl = self.sl = cfg.paths.SUBLST_ROOT
        f = dict(root=sl, lst=self.lst, arm=self.arm, tree=c.ARM_TREES[self.arm])
        self.tree = c.TENMIN_TREE.format(**f)
        self.src = c.SEARCH_DIR.format(**f)
        self.coadd = c.COADD_DIR.format(**f)
        self.parents = c.PARENT_DIR.format(**f)
        self.roots_csv = c.ROOTS_CSV.format(**f)
        self.stack_root = c.STACK_ROOT.format(**f)
        self.compare_root = c.COMPARE_ROOT.format(**f)
        self.search_state = c.SEARCH_STATE.format(ops=cfg.paths.OPS_ROOT, arm=self.arm)
        foot = shared('catalog', 'FOOTPRINT_CAT_DIR', 'sublst')
        if self.lst == '19h' and c.SFX_19H_LEGACY:
            foot = foot.replace('_{lst}', '')
        self.foot = foot.format(lst=self.lst)
        self.U = os.path.abspath(run.out_root)
        # a NIGHT pass never uses production's LST-wide side paths (collect_/state_<SFX>, compare_<LST>, the ops logs), also
        # when its own directory is under a production root (the per-hour chain's catalog_sublst.NIGHT_DIR): they belong to
        # the hour's LST-wide pass
        self.prod = cfg.production_root_of(self.U) is not None and not arg(args, 'sublst_night')
        ops_state = cfg.paths.OPS_ROOT
        # node-local and ops-side paths: production's in production; under <out>/_side otherwise (never outside --out: the
        # merge's collect layout and state copy, the compare copy, the lock, the logs production keeps in ops)
        if self.prod:
            self.coll = os.path.join(c.CAT_ROOT, f'collect_{self.sfx}')
            self.state = os.path.join(c.CAT_ROOT, f'state_{self.sfx}')
            self.cmp_new = os.path.join(self.compare_root, f'new_{self.arm}')
            self.lock = os.path.join(os.path.dirname(c.CAT_ROOT), 'sublst_heavy.lock')
            self.scratch = None
            self.chain_log = os.path.join(ops_state, f'sublst_catalog_chain_{self.sfx}.log')
            self.pcheck_txt = os.path.join(ops_state, f'sublst_parentcheck_{self.lst}.txt')
        else:
            side = os.path.join(self.U, '_side')
            self.coll = os.path.join(side, f'collect_{self.sfx}')
            self.state = os.path.join(side, f'state_{self.sfx}')
            self.cmp_new = os.path.join(side, f'compare_{self.lst}', f'new_{self.arm}')
            # a night pass under a production root (the per-hour chain) shares the node's heavy-stage lock with the
            # production LST-wide passes (review of PR 161, finding 1); any other non-production run keeps its own
            self.lock = (os.path.join(os.path.dirname(c.CAT_ROOT), 'sublst_heavy.lock')
                         if cfg.production_root_of(self.U) is not None else os.path.join(side, 'sublst_heavy.lock'))
            self.scratch = os.path.join(arg(args, 'work', default=side), f'catalog_sublst_{self.unit}_scratch')
            self.chain_log = os.path.join(side, f'sublst_catalog_chain_{self.sfx}.log')
            self.pcheck_txt = os.path.join(side, f'sublst_parentcheck_{self.lst}.txt')
        # PER-HOUR night pass: the chain reads a night view of the search jobs (self.src), built by the merge stage from the
        # jobs themselves (self.jobs_src); --out is the night's own directory, never an LST-wide catalog directory
        self.jobs_src = self.src
        self.night = arg(args, 'sublst_night')
        self.frozen_from = arg(args, 'sublst_frozen_from')
        if self.night:
            if not re.match(r'^\d{4}-\d\d-\d\d$', self.night):
                raise SystemExit(f'error: --sublst-night {self.night!r} is not YYYY-MM-DD')
            why = night_out_refusal(self.U, self.lst, self.arm, self.unit)
            if why:
                raise SystemExit(f'error: --sublst-night: {why}; a night\'s pass writes its own directory, never an LST-wide '
                                 f'catalog directory (give --out)')
            if not self.frozen_from:
                raise SystemExit('error: --sublst-night needs --sublst-frozen-from <the LST-wide catalog directory>: its '
                                 'conform_table_noise.csv and conform_pulsar_evidence.csv are the frozen records the '
                                 'night is judged by')
            self.frozen_from = os.path.abspath(self.frozen_from)
            if os.path.realpath(self.frozen_from) == os.path.realpath(self.U):
                raise SystemExit('error: --sublst-frozen-from is the night\'s own --out')
            self.src = os.path.join(self.U, '_side', 'night_view')
        elif self.frozen_from:
            raise SystemExit('error: --sublst-frozen-from is for a night pass (--sublst-night)')
        self.noise_from = arg(args, 'sublst_noise_from')    # an all-nights rebuild: the catalog directory whose noise judges it
        if self.noise_from:
            if self.night:
                raise SystemExit('error: --sublst-noise-from is for an all-nights rebuild; a night pass reads '
                                 '--sublst-frozen-from')
            self.noise_from = os.path.abspath(self.noise_from)
            if os.path.realpath(self.noise_from) == os.path.realpath(self.U):
                raise SystemExit('error: --sublst-noise-from is the rebuild\'s own --out')
        self.view_hours = None
        if arg(args, 'sublst_view_hours'):
            if not self.night:
                raise SystemExit('error: --sublst-view-hours is for a night pass (--sublst-night)')
            from exopipe.phase3.core import cells
            try:
                self.view_hours = sorted({cells.parse_lst(x.strip()) for x in str(arg(args, 'sublst_view_hours')).split(',')
                                          if x.strip()})
            except ValueError as e:
                raise SystemExit(f'error: --sublst-view-hours: {e}')
        self.cmp_catalog = os.path.join(self.cmp_new, 'catalog')
        self.pt = os.path.join(self.U, 'pertie')
        self.recdir = os.path.join(self.U, '_records', 'catalog', self.unit)
        self.log = Log(os.path.join(self.U, 'catalogs.log'))
        self.chainlog = Log(self.chain_log, stamp='%a %b %d %H:%M:%S UTC %Y')
        self.ops = legacy_root('exopipe_ops')
        self.clv = legacy_root('clv15')
        self.xc = os.path.dirname(self.ops)
        self.py = {k: interpreter(k, self.dry) for k in ('default', 'flow', 'py36')}
        # the sub-LST tables OF THE CODE TREE (sublst_catalogs.sh:75: $XC/exopipe/exopipe/common/...)
        tables = shared('catalog', 'TABLES_SUBLST')
        live = '/lustre/gh/main'
        self.tables = (os.path.join(self.xc, tables[len(live) + 1:]) if tables.startswith(live + '/') and self.xc != live
                       else tables)
        self.flux = self.flux_bake()
        self._size = None
        from exopipe.phase3.lib.catalog import grouping_stage as GS        # item F.3 (WAVE2 GROUPING)
        try:
            self.grouping_mode = GS.mode(cfg)
        except GS.StageRefusal as e:
            refuse(str(e))
        self.grouping_dir = os.path.abspath(arg(args, 'sublst_grouping', default=GS.sublst_dir(cfg)))

    def grouping_table(self, stokes):
        """The 10-minute grouping of a Stokes the builds read (design B): <grouping dir>/grouping_<S>/detections.csv."""
        return os.path.join(self.grouping_dir, f'grouping_{stokes}', 'detections.csv')

    # ---- the size / axis rule of the search jobs (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS) --------
    def search_jobs(self):
        """The LST's completed search jobs (a gate ledger in transients/Run_<label>), as the merge reads them."""
        return [d for d in sorted(glob.glob(f'{self.jobs_src}/{self.lst}_*_[IV]'))    # (a night pass: the jobs, not the view)
                if os.path.isfile(f'{d}/transients/Run_{self.label}/v_deep_ledger.csv')]

    def size_rule(self):
        """The one size / axis rule the search jobs were searched under (each job's transients/Run_<label>/size_rule.json;
        none = production), which must be the CONFIGURED one of this LST (search_sublst.SIZE_RULE_BY_LST[lst] and its
        product: size_rule.configured_record('10min', lst), as the deep check's): under 'envelope' the builder's 7-8 sigma
        gate is replaced (P3_SIZE_GATE_7_8 = inf), production's conformance must remove nothing by its fixed size step, and
        its fixed axis step follows catalog_conform.CONFORM_AXIS_UNDER_RULE (second gate / replaced). Two rules among the
        jobs, or jobs of another rule than configured, REFUSE (S-G7)."""
        if self._size is None:
            from exopipe.phase3.lib.search import size_rule as SZ
            try:
                self._size = SZ.one_rule_of('10min', [(d[-1], f'{d}/transients/Run_{self.label}') for d in self.search_jobs()],
                                            lst=self.lst, what=f'the {self.lst} 10-minute search jobs in {self.jobs_src}')
            except RuntimeError as e:
                refuse(f'S-G7: {e}')
        return self._size

    # ---- flux bake (sublst_catalogs.sh:58-70, the PYB heredoc) -----------------------------------------------------
    def flux_bake(self):
        s = set()
        for fp in sorted(glob.glob(f'{self.tree}/{self.lst}_*/frames.csv')):
            with open(fp, newline='') as fh:
                for r in csv.DictReader(fh):
                    s.add(str(r.get('fluxbake', '0')).strip() in ('1', 'True', 'true'))
        return 'mixed' if len(s) > 1 else 'baked' if s == {True} else 'unbaked'

    def flux_table(self):
        """P3_FLUX_CORR_TABLE: None (baked), the v1 table (unbaked); refuses a mixed tree (S-G5) and, under the
        'baked-only' policy (B-72 a), an unbaked one."""
        if self.flux == 'baked':
            return None
        if self.flux == 'unbaked' and self.c.FLUX_BAKE_POLICY == 'branch':
            return self.c.FLUX_V1_TABLE
        refuse(f'S-G5: {self.tree} frames for {self.lst} '
               f'{"mix baked and un-baked flux scales" if self.flux == "mixed" else "are un-baked"} ({self.flux}; '
               f'catalog_sublst.FLUX_BAKE_POLICY={self.c.FLUX_BAKE_POLICY})')

    # ---- environment: sublst_catalogs.sh's exports (lines 28-30, 44, 67-68, 81); legacy.run adds it to the parent's
    # environment with P3_* cleared ----------------------------------------------------------------------------------
    def env(self, **extra):
        e = dict(SUBLST_LST=self.lst,
                 P3S_LABEL=self.label, P3S_RUN_DIR=self.U, P3S3_STATE_DIR=self.state, P3S3_COLLECT_ROOTS=self.coll,
                 P3_CADENCE='10min', P3_TIER=shared('catalog_associate', 'TIER_TAG', 'sublst'),
                 P3_TENMIN_ROOT=self.tree, P3_COADD_ROOT=self.coadd, P3_PARENT_DIR=self.parents,
                 P3S2_ROOTS_CSV=self.roots_csv, P3_FOOTPRINT_CAT_DIR=self.foot,
                 P3_TENMIN_PERTIE=os.path.join(self.pt, 'pertie_detections.csv'),
                 P3_LOC_COMMON_FRAME='1' if shared('catalog_localize', 'COMMON_FRAME', 'sublst') else '0',
                 P3_TABLE_PREFIX=shared('catalog_conform', 'TABLE_PREFIX', 'sublst'), P3_TABLE_EXTRA=self.tables,
                 P3_TABLE_ELEV='1' if shared('catalog_conform', 'TABLE_ELEV', 'sublst') else '0')
        ft = self.flux_table() if not self.dry else (None if self.flux == 'baked' else self.c.FLUX_V1_TABLE)
        if ft:
            e['P3_FLUX_CORR_TABLE'] = ft
        from exopipe.phase3.lib.search import size_rule as SZ      # the size / axis rule replaces the builder's 7-8 sigma gate
        e.update(SZ.catalog_env(self.size_rule()))
        e.update({k: str(v) for k, v in extra.items()})
        return e

    def chain_env(self, **extra):
        """sublst_catalog_chain.sh's own environment for its test / compare / tie commands (not sublst_catalogs.sh's)."""
        e = dict(SUBLST_LST=self.lst)
        e.update({k: str(v) for k, v in extra.items()})
        return e

    def opsc(self, name):
        return os.path.join(self.ops, name)


# =====================================================================================================================
# binding table of this tier's [lit] keys (spec section 3) - module-level names of the in-place files
# =====================================================================================================================

LIT = {
    'catalog_sublst.TIER_RULE3_PIN': ('clv15', 'phase3_tier_rules.py', 'DEEP_SEARCH_PIN'),
    'catalog_sublst.TIER_RULE3_PIN_MD5': ('clv15', 'phase3_tier_rules.py', 'DEEP_SEARCH_PIN_MD5'),
    'catalog_sublst.COADD_RECORDS_FROZEN': ('clv15', 'phase3_tier_rules.py', 'COADD_FROZEN'),
    'catalog_sublst.MEMBERSHIP_VETO_PIN': ('clv15', 'phase3_tier_rules.py', 'MEMBERSHIP_VETO_PIN'),
    'catalog_sublst.MEMBERSHIP_VETO_PIN_MD5': ('clv15', 'phase3_tier_rules.py', 'MEMBERSHIP_VETO_PIN_MD5'),
    'catalog_sublst.TIER_RULE4_RANGE': ('clv15', 'phase3_tier_rules.py', 'FLUX_SCALE_RANGE'),
    'catalog_sublst.ELEV_FLOOR_DEG': ('exopipe_ops', 'gate_inputs.py', 'TENMIN_ELEV_FLOOR_DEG'),
    'catalog_sublst.REJECTED_SYS_ARCSEC': ('exopipe_ops', 'emit_rejected_record.py', 'SYS_ARCSEC'),
    'catalog_sublst.REJECTED_BEAM_ARCSEC': ('exopipe_ops', 'emit_rejected_record.py', 'BEAM'),
    'catalog_sublst_tie.WIDEN_DEG': ('exopipe_ops', 'sublst_pertie.py', 'WIDEN_DEG'),
    'catalog_sublst_tie.REF_TRY': ('exopipe_ops', 'sublst_pertie.py', 'REF_TRY'),
    'catalog_sublst_tie.REF_N': ('exopipe_ops', 'sublst_pertie.py', 'REF_N'),
    'catalog_sublst_tie.TIE_MIN_REFS': ('exopipe_ops', 'sublst_pertie.py', 'TIE_MIN_REFS'),
    'catalog_sublst_tie.TIE_CONSISTENCY_K': ('exopipe_ops', 'sublst_pertie.py', 'TIE_CONSISTENCY_K'),
    'catalog_sublst_tie.TIE_SYS_FLOOR_ARCMIN': ('exopipe_ops', 'sublst_pertie.py', 'TIE_SYS_FLOOR_ARCMIN'),
    'catalog_sublst_tie.ACCEPT_SNR': ('exopipe_ops', 'sublst_pertie.py', 'ACCEPT_SNR'),
    'catalog_sublst_tie.ACCEPT_OFFSET_BEAMS': ('exopipe_ops', 'sublst_pertie.py', 'ACCEPT_OFFSET_BEAMS'),
    'catalog_sublst_tie.ISOL_BEAMS': ('exopipe_ops', 'sublst_pertie.py', 'ISOL_BEAMS'),
    'catalog_sublst_tie.ISOL_FRAC': ('exopipe_ops', 'sublst_pertie.py', 'ISOL_FRAC'),
    'catalog_sublst_tie.ISOL_SEARCH_DEG': ('exopipe_ops', 'sublst_pertie.py', 'ISOL_SEARCH_DEG'),
    'catalog_sublst_tie.STAT_COEFF_SNR_FLOOR': ('exopipe_ops', 'sublst_pertie.py', ('STAT_COEFF', 'SNR_FLOOR')),
    'catalog_sublst_tie.ELEV_BANDS_DEG': ('exopipe_ops', 'sublst_pertie.py', 'ELEV_BANDS'),
    'catalog_sublst_tie.FALLBACK_PCT': ('exopipe_ops', 'sublst_pertie.py', 'FALLBACK_PCT'),
    'catalog_sublst_tie.FALLBACK_MIN_N': ('exopipe_ops', 'sublst_pertie.py', 'FALLBACK_MIN_N'),
    'catalog_sublst_tie.FEW_Z': ('exopipe_ops', 'sublst_pertie.py', 'FEW_Z'),
    'catalog_sublst_tie.FEW_FRAC': ('exopipe_ops', 'sublst_pertie.py', 'FEW_FRAC'),
    'catalog_sublst_tie.MAX_SIGNAL_FRAMES': ('exopipe_ops', 'sublst_pertie.py', 'MAX_SIGNAL_FRAMES'),
    'catalog_sublst_tie.CUBE_ROOTS': ('exopipe_ops', 'sublst_pertie.py', 'CUBE_ROOTS'),
    'catalog_sublst_tie.CALIB_MIN_N': ('exopipe_ops', 'sublst_pertie.py', 'CALIB_MIN_N'),
    'catalog_sublst_tie.PAIR_CAP_PER_REF': ('exopipe_ops', 'sublst_pertie.py', 'PAIR_CAP_PER_REF'),
    'catalog_sublst_tie.RHO_PAIR_CAP': ('exopipe_ops', 'sublst_pertie.py', 'RHO_PAIR_CAP'),
    'catalog_sublst_tie.RADIUS99_EDGES': ('exopipe_ops', 'sublst_pertie.py', 'RADIUS99_EDGES'),
    'catalog_sublst_tie.WINERR_SNR_EDGES': ('exopipe_ops', 'sublst_pertie.py', 'WINERR_SNR_EDGES'),
    'catalog_sublst_tie.ERR_MIN_N': ('exopipe_ops', 'sublst_pertie.py', 'ERR_MIN_N'),
    'catalog_sublst_tie.PINNED_TABLES': ('exopipe_ops', 'sublst_pertie.py', {
        'sublst_pertie_fallback.json': 'FALLBACK_MD5', 'sublst_pertie_frame_fallback.json': 'FRAME_FALLBACK_MD5',
        'sublst_pertie_calib.json': 'CALIB_MD5', 'sublst_pertie_winerr.json': 'WINERR_MD5',
        'sublst_pertie_frame_scale.json': 'FRAME_SCALE_MD5', 'sublst_pertie_rho.json': 'TENMIN_RHO_MD5',
        'sublst_pertie_radius99.json': 'RADIUS99_MD5'}),
    'catalog_sublst_tie.ERRMODEL_FITS': ('exopipe_ops', 'sublst_pertie.py', 'ERRMODEL_FITS'),
    'catalog_sublst_tie.ERRMODEL_FITS_SHA256': ('exopipe_ops', 'sublst_pertie.py', 'ERRMODEL_FITS_SHA256'),
    'catalog_sublst_tie.VLSSR_CAT': ('exopipe_ops', 'sublst_pertie.py', 'VLSSR_CAT'),
    'catalog_sublst_tie.VLSSR_SHA256': ('exopipe_ops', 'sublst_pertie.py', 'VLSSR_SHA256'),
    'catalog_sublst_tie.ASTROM_FRAME_INPUT_DIR': ('exopipe_ops', 'astrom_frame.py', 'INPUT_DIR'),
    'catalog_sublst_tie.ASTROM_FRAME_SCREEN_MANIFEST_MD5': ('exopipe_ops', 'astrom_frame.py', 'SCREEN_MANIFEST_MD5'),
    'catalog_sublst_tie.ASTROM_FRAME_BAND_FALLBACK_PCT': ('exopipe_ops', 'astrom_frame.py', 'BAND_FALLBACK_PCT'),
    'catalog_sublst_veto.ELEV_FLOOR_DEG': ('exopipe_ops', 'leak_veto_sublst.py', 'ELEV_FLOOR'),
    'catalog_sublst_veto.ENVELOPE_PCT': ('exopipe_ops', 'leak_veto_sublst.py', 'ENVELOPE_PCT'),
    'catalog_sublst_veto.REF_MIN': ('exopipe_ops', 'leak_veto_sublst.py', 'REF_MIN'),
    'catalog_sublst_veto.MASTER_MIN_JY': ('exopipe_ops', 'leak_veto_sublst.py', 'MASTER_MIN_JY'),
    'catalog_sublst_veto.EL_BINS_DEG': ('exopipe_ops', 'leak_veto_sublst.py', 'EL_BINS'),
    'catalog_sublst_veto.K_ASTROM': ('exopipe_ops', 'leak_veto_sublst.py', 'K_ASTROM'),
    'catalog_sublst_veto.R_ASTROM_DEG': ('exopipe_ops', 'leak_veto_sublst.py', 'R_ASTROM'),
}
# the veto's [env] keys (overridable): passed only when config differs from the module default (production passes none)
VETO_ENV = (('ELEV_FLOOR_DEG', 'ELEV_FLOOR', 'ELEV_FLOOR'), ('ENVELOPE_PCT', 'ENVELOPE_PCT', 'ENVELOPE_PCT'),
            ('REF_MIN', 'REF_MIN', 'REF_MIN'), ('MASTER_MIN_JY', 'MASTER_MIN_JY', 'MASTER_MIN_JY'),
            ('K_ASTROM', 'K_ASTROM', 'K_ASTROM'), ('R_ASTROM_DEG', 'R_ASTROM_DEG', 'R_ASTROM'))
_FITPOS_K_RE = re.compile(r'^\s*FITPOS_K="([^"]*)"', re.M)


def k_arg():
    """The --k arguments of sublst_fit_positions.py from fitting.K_TEMPLATE[('sublst', S)] (sublst_catalogs.sh:213)."""
    kt = _cfg().fitting.K_TEMPLATE
    out = []
    for s in ('I', 'V'):
        if ('sublst', s) not in kt:
            refuse(f"fitting.K_TEMPLATE[('sublst', '{s}')] missing (R-GREGG-20261013-TENMIN-TEMPLATE-K-MEASURED)")
        a, b = kt[('sublst', s)]
        out += ['--k', f'{s}={a!r},{b!r}']
    return out


def k_binding(ops):
    """FITPOS_K of sublst_catalogs.sh (a shell literal) against fitting.K_TEMPLATE and catalog_fitpos.SUBLST_K_ARG."""
    want = ' '.join(k_arg())
    sh = os.path.join(ops, 'sublst_catalogs.sh')
    try:
        m = _FITPOS_K_RE.search(open(sh).read())
    except OSError as e:
        return [('fitting.K_TEMPLATE[sublst]', 'unbound', want, None, f'{sh} ({e})')]
    got = m.group(1).strip() if m else None
    # compare the NUMBERS per Stokes ('0.450' in the shell literal == 0.45 in config), never the formatted strings
    rows = [('fitting.K_TEMPLATE[sublst]', ('unbound' if got is None else
                                            ('ok' if _k_values(got) == _k_values(want) else 'MISMATCH')), want, got,
             'exopipe_ops/sublst_catalogs.sh:FITPOS_K')]
    ka = shared('catalog_fitpos', 'SUBLST_K_ARG')
    norm = ' '.join(f'--k {t}' for t in str(ka).split())
    rows.append(('catalog_fitpos.SUBLST_K_ARG', 'ok' if _k_values(norm) == _k_values(want) else 'MISMATCH', ka, want,
                 'fitting.K_TEMPLATE[sublst] (two keys must agree)'))
    return rows


def _k_values(arg):
    """{'I': (kmaj, kmin), 'V': (...)} from '--k I=0.464,0.450 --k V=0.599,0.602' (or without the --k)."""
    out = {}
    for tok in str(arg).replace('--k', ' ').split():
        if '=' in tok:
            st, vals = tok.split('=', 1)
            try:
                out[st.strip()] = tuple(round(float(v), 6) for v in vals.split(','))
            except ValueError:
                out[st.strip()] = vals
    return out


# =====================================================================================================================
# ported heredocs (sublst_catalogs.sh, sublst_catalog_publish.sh) - Python, same reads, same writes, same printed lines
# =====================================================================================================================

def pcheck_main(lst, ops):
    """sublst_catalog_publish.sh:52-61 (pcheck), run in a child (`python tier_sublst.py pcheck LST OPS`) with P3_PARENT_DIR /
    P3_COADD_ROOT of the LST: gate_inputs.parents on every subband of the coadd tree. Exit 1 if any refuses."""
    sys.path.insert(0, ops)
    import gate_inputs as G
    bad = []
    sbs = sorted(os.path.basename(d)[len(lst) + 1:] for d in glob.glob(f'{G.COADD}/{lst}_*'))
    for b in sbs:
        try:
            G.parents(lst, b)
        except Exception as e:
            bad.append(b)
            print('PARENT-STALE', e)
    print('PARENT-CHECK %s: %d subbands, %d refused%s' % (lst, len(sbs), len(bad), (' (' + ' '.join(bad) + ')') if bad else ''))
    return 1 if bad or not sbs else 0


def _read_catalog(U):
    with open(f'{U}/master_catalog.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    return rows, (list(rows[0].keys()) if rows else ['cand_id'])


def _write_rule(U, hdr, keep, gone, extra_col, removed_name, also=None):
    """The heredocs' writes: csv.DictWriter, the kept rows to a temporary file, the removed rows, then the kept table placed
    over master_catalog.csv (core/placement.atomic: the replaced table's group and ACL). ``extra_col``: a column name or a
    tuple of them; ``also``: (name, columns, rows) of one more record beside it (tier rule 3's rows kept by the KEEP)."""
    extra = [extra_col] if isinstance(extra_col, str) else list(extra_col)
    with _placement().atomic(f'{U}/master_catalog.csv') as tmp:
        with open(tmp, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=hdr)
            w.writeheader()
            w.writerows(keep)
        with open(f'{U}/{removed_name}', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=hdr + extra)
            w.writeheader()
            w.writerows(gone)
        if also is not None:
            with open(f'{U}/{also[0]}', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=hdr + list(also[1]))
                w.writeheader()
                w.writerows(also[2])


def _imp(root, name):
    if root not in sys.path:
        sys.path.insert(0, root)
    import importlib
    return importlib.import_module(name)


RULE3_KEPT = 'master_catalog_deepsearch_kept.csv'      # tier rule 3's rows of refused cells the deep omission keeps
# the removal lists of the rules the tier-rules stage applies AFTER tier rule 3 (tier rule 4, the elevation floor): a row
# tier rule 3 kept can be removed by either, so a kept row is accounted for in master_catalog.csv OR in one of these
RULE3_AFTER = ('master_catalog_fluxscale_refused.csv', 'master_catalog_elevation_floor.csv')


def keep_table():
    """Tier rule 3's deep-omission decision table: catalog_sublst.TIER_RULE3_KEEP_TABLE read and checked against
    TIER_RULE3_KEEP_SHA256 (omission_keep.KeepTable; its ``problem`` names a mismatch or an unreadable table)."""
    from exopipe.phase3.lib.catalog.wraps import omission_keep as OK
    c = _cfg().catalog_sublst
    return OK.KeepTable(c.TIER_RULE3_KEEP_TABLE, c.TIER_RULE3_KEEP_SHA256)


def rule3(TR, kt, lst, night, band, stokes):
    """Tier rule 3 of one detection: (gate, kept, note). gate '' = the deep search did not refuse the cell; else ``kept``
    True when the deep omission's table ``kt`` keeps the refused cell (the pin's gate and attempt: omission_keep)."""
    g = TR.deep_search_refused(lst, night, band, stokes)
    if not g:
        return '', False, ''
    from exopipe.phase3.lib.catalog.wraps import omission_keep as OK
    kept, note = kt.keeps((lst, band, night, stokes), g, OK.pin_attempt(TR.deep_search_published(), lst, band, stokes))
    return g, kept, note


def tier_rule3(U, clv, kt=None):
    """sublst_catalogs.sh:112-128 (PYR): rows of an (LST, night, band, Stokes) the deep search refused are removed - unless
    the deep omission KEEPS the cell (R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-HOLD-RELEASED "pass both =
    keep"; rule3, keep_table): those stay, each recorded in RULE3_KEPT; each removed row carries its gate and why the
    omission did not keep it. A table that is unreadable or not the pinned one refuses (never a silent removal)."""
    TR = _imp(clv, 'phase3_tier_rules')
    kt = kt or keep_table()
    if kt.problem is not None:
        refuse(f'tier rule 3: {kt.problem}')
    rows, hdr = _read_catalog(U)
    keep, gone, kept = [], [], []
    for r in rows:
        g, k, note = rule3(TR, kt, r["lst"], r["date"][:10], r["band"], r["stokes"])
        if not g:
            keep.append(r)
        elif k:
            keep.append(r)
            kept.append(dict(r, deep_search_gate=g, deep_omission=note))
        else:
            gone.append(dict(r, deep_search_gate=g, deep_omission=note))
    _write_rule(U, hdr, keep, gone, ('deep_search_gate', 'deep_omission'), 'master_catalog_deepsearch_refused.csv',
                also=(RULE3_KEPT, ('deep_search_gate', 'deep_omission'), kept))
    return ("tier rule 3: %d of %d detections removed (deep search refused their night/band/Stokes; records %s); %d of "
            "refused cells kept by the deep omission's KEEP (table %s, sha256 %s)"
            % (len(gone), len(rows), TR.DEEP_REFUSALS, len(kept), kt.path, str(kt.sha256)[:16]))


def tier_rule4(U, clv):
    """sublst_catalogs.sh:134-150 (PYF): rows of an (LST, night, band) with a failed flux scale are removed."""
    TR = _imp(clv, 'phase3_tier_rules')
    rows, hdr = _read_catalog(U)
    keep, gone = [], []
    for r in rows:
        g = TR.flux_scale_failed(r["lst"], r["date"][:10], r["band"])
        (gone if g else keep).append(dict(r, flux_scale_rule=g) if g else r)
    _write_rule(U, hdr, keep, gone, 'flux_scale_rule', 'master_catalog_fluxscale_refused.csv')
    return ("tier rule 4: %d of %d detections removed (failed flux scale: degenerate-flatDC and outside 0.33-3)"
            % (len(gone), len(rows)))


_WINDOW_TIMES = {}       # {(lst, night, band, Stokes, k): (DATE-OBS, DATE-END, path) or None} of the default reader (one process)
_WINDOW_KEY = re.compile(r'(\d{4}-\d\d-\d\d)T(\d+)')


def window_times(ops, lst, night, band, S, k):
    """(DATE-OBS, DATE-END, path) of a 10-minute window, at the header's full precision (milliseconds kept), or None without a
    window image or either card: the stack image exopipe_ops/sublst_frame_times.window_times opens (its SL / GROUPS layout: a
    wideband group's window is its first member subband with that window image), read here because that reader cuts both
    times to whole seconds (sublst_frame_times.py:27), which moves a mid-time by up to 0.87 s. The window's ONE time source
    for both 10-minute floors: frame_times.csv carries the same times to 1 ms (240 of 240 windows of 24 catalogs, 2026-12-19)
    but the conform stage writes it, after the tier-rules floor has run on a night's new windows."""
    from astropy.io import fits
    FT = _imp(ops, 'sublst_frame_times')
    for sb in FT.GROUPS.get(band, [band]):
        p = f'{FT.SL}/{lst}/{lst}_{night}/{sb}/{S}/sublst_{lst}_{night}_{sb}_{S}_w{k}.fits'
        if os.path.exists(p):
            h = fits.getheader(p, memmap=False)
            if h.get('DATE-OBS') and h.get('DATE-END'):
                return str(h['DATE-OBS']).strip(), str(h['DATE-END']).strip(), p
    return None


def window_exact_elevations(ops, rows, times=None):
    """The 10-minute elevation floor's elevations (deg, numpy array, one per row) and the indices of the rows without a window
    time. ``rows``: (lst, date = <night>T<k>, band, Stokes, ra, dec). Exact AltAz (core/astrometry.elevation_exact_deg,
    geometric) at the row's OWN window mid-time, (DATE-OBS + DATE-END) / 2 of its window stack image at the header's full
    precision (window_times) - Gregg 2026-12-19, R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED; before it
    the floor judged gate_inputs.window_elevation (the nominal LST 15(h + (k + 0.5)/6) and the formula). A row with no window
    time is NaN and listed: the floor REFUSES it, never falling back to the nominal LST (the coordinator 2026-12-19: "refuse
    only when there is none"). ``times`` replaces window_times' header read (tests: times(lst, night, band, S, k)); the
    default reader's headers are read once per process."""
    import numpy as np
    from exopipe.phase3.core import astrometry as A
    wt, cache = ((times, {}) if times is not None else
                 (lambda *key: window_times(ops, *key), _WINDOW_TIMES))
    t, miss, mid = np.full(len(rows), np.nan), [], {}         # mid: each window's mid-time, computed once per call
    for i, (lst, date, band, st, _ra, _dec) in enumerate(rows):
        m = _WINDOW_KEY.fullmatch(str(date))
        key = (lst, m.group(1), band, st, int(m.group(2))) if m else None
        if key is not None and key not in cache:
            cache[key] = wt(*key)
        w = cache.get(key) if key is not None else None
        if w and key not in mid:
            try:
                mid[key] = A.frame_mid_utc(w[0], w[1]).unix
            except ValueError:
                mid[key] = np.nan
        t[i] = mid[key] if w else np.nan
        if not np.isfinite(t[i]):
            miss.append(i)
    def _f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return np.nan
    el = A.elevation_exact_deg([_f(r[4]) for r in rows], [_f(r[5]) for r in rows], t) if rows else np.zeros(0)
    return el, miss


def _no_window_time(rows, miss, cid, where=''):
    refuse(f"S-G10: REFUSING: no window time{where} for {len(miss)} of {len(rows)} row(s), e.g. "
           f"{[cid(rows[i]) for i in miss[:5]]} (the floor is judged at the window's own mid-time, its stack image's "
           f"DATE-OBS / DATE-END at full precision, tier_sublst.window_times; there is no fallback to the nominal LST)")


def elevation_floor(U, ops, times=None):
    """sublst_catalogs.sh:155-174 (PYE): rows below catalog_sublst.ELEV_FLOOR_DEG (= gate_inputs.TENMIN_ELEV_FLOOR_DEG, the
    preflight lock) at their window mid-time are removed - the exact elevation at the window's own mid-time
    (window_exact_elevations; Gregg 2026-12-19). A row without a window time, or whose elevation is not finite, REFUSES."""
    import numpy as np
    G = _imp(ops, 'gate_inputs')
    rows, hdr = _read_catalog(U)
    el, miss = window_exact_elevations(ops, [(r["lst"], r["date"], r["band"], r["stokes"], r["ra"], r["dec"]) for r in rows],
                                       times)
    if miss:
        _no_window_time(rows, miss, lambda r: r['cand_id'])
    keep, gone = [], []
    for r, e in zip(rows, el):
        e = float(e)
        if not np.isfinite(e):
            refuse(f"S-G10: REFUSING: no elevation for {r['cand_id']}")
        (keep if e >= G.TENMIN_ELEV_FLOOR_DEG else gone).append(
            r if e >= G.TENMIN_ELEV_FLOOR_DEG else dict(r, window_elevation_deg=round(e, 2)))
    _write_rule(U, hdr, keep, gone, 'window_elevation_deg', 'master_catalog_elevation_floor.csv')
    return ("elevation floor: %d of %d detections removed (below %g deg at their window mid-time, exact; Gregg 2026-10-01, "
            "2026-12-19)" % (len(gone), len(rows), G.TENMIN_ELEV_FLOOR_DEG))


def elevation_floor_fitted(U, ops, times=None):
    """sublst_catalogs.sh:221-247 (PYE2; exopipe_ops 24d2b39, 2026-10-14): the 10-minute elevation floor again, at the
    FITTED position - the fit moves a detection by up to ~100 arcsec, so one just above the floor at its peak can fall below
    it (06h 2025-01-06 59 MHz I_0156: 24.902 deg) and the window tie has no bin there; the ruled floor (Gregg 2026-10-01)
    applies at the detection's best position, judged as elevation_floor (the exact elevation at the window's own mid-time,
    Gregg 2026-12-19). List rows, not dicts: after the fit master_catalog.csv repeats column names (axis_flag, axis_norm,
    fp_prediction, size_beams, size_flag) - a column is read at its LAST occurrence, as the heredoc's index map. A row
    without a window time, or whose elevation is not finite, REFUSES."""
    import numpy as np
    G = _imp(ops, 'gate_inputs')
    with open(f"{U}/master_catalog.csv", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        rows = list(rd)
    ix = {c: i for i, c in enumerate(hdr)}
    el, miss = window_exact_elevations(ops, [(r[ix["lst"]], r[ix["date"]], r[ix["band"]], r[ix["stokes"]], r[ix["ra"]],
                                              r[ix["dec"]]) for r in rows], times)
    if miss:
        _no_window_time(rows, miss, lambda r: r[ix['cand_id']], ' at the fitted positions')
    keep, gone = [], []
    for r, e in zip(rows, el):
        e = float(e)
        if not np.isfinite(e):
            refuse(f"S-G10: REFUSING: no elevation for {r[ix['cand_id']]} at its fitted position")
        (keep if e >= G.TENMIN_ELEV_FLOOR_DEG else gone).append(r if e >= G.TENMIN_ELEV_FLOOR_DEG else r + ["%.2f" % e])
    with _placement().atomic(f"{U}/master_catalog.csv") as tmp:        # the replaced table's group and ACL (core/placement)
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(keep)
        with open(f"{U}/master_catalog_elevation_floor_fitted.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr + ["window_elevation_deg"])
            w.writerows(gone)
    return ("elevation floor (fitted positions): %d of %d detections removed (below %g deg at their window mid-time, exact)"
            % (len(gone), len(rows), G.TENMIN_ELEV_FLOOR_DEG))


GHOST_COLS = ["cand_id", "cell", "subband", "stokes", "tier", "ts", "snr", "ra_deg", "dec_deg", "pos_source", "parent",
              "ghost_ra_deg", "ghost_dec_deg", "offset_arcmin", "radius_arcmin", "offset_percentile", "step_utc", "track_steps"]


def ghost_gate_fitted(U, ops):
    """sublst_catalogs.sh:258-279 (PYGH; exopipe_ops d1616d6, 2026-11-08; Gregg 2026-11-04, R-GREGG-20261104-EVERYTHING-AS-
    RECOMMENDED item 3): the 2024-12-28 GHOST-TRACK GATE at the fitted position, after the floor there - gate_inputs.
    ghost_gate_tenmin, the snapshot chain's ghost_gate along each window's own track (only GHOST_DATES nights are tested).
    Removals, each with its nearest ghost step, go to master_catalog_ghost_removed.csv, written every run (header only when
    none). Rows as dicts of the list rows, as the heredoc: a repeated column is read at its LAST occurrence; the kept rows are
    written back as the list rows."""
    G = _imp(ops, 'gate_inputs')
    with open(f"{U}/master_catalog.csv", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        rows = list(rd)
    keep, recs = G.ghost_gate_tenmin([dict(zip(hdr, r)) for r in rows])
    with _placement().atomic(f"{U}/master_catalog.csv") as tmp:        # the replaced table's group and ACL (core/placement)
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(r for r, k in zip(rows, keep) if k)
        with open(f"{U}/master_catalog_ghost_removed.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=GHOST_COLS)
            w.writeheader()
            w.writerows(recs)
    return ("ghost-track gate (2024-12-28): %d of %d detections removed%s" % (len(recs), len(rows), "".join(
        " | %s %s %s arcmin (radius %s)" % (r["cand_id"], r["parent"], r["offset_arcmin"], r["radius_arcmin"]) for r in recs)))


def table_notes(removed_csv):
    """sublst_catalogs.sh:189-201 (PYT): every bright-parent table removal names its elevation band and the image-pixel
    metric. Returns (line, n, bad)."""
    n = bad = 0
    ex = ''
    with open(removed_csv, newline='') as f:
        for r in csv.DictReader(f):
            t = ' '.join(str(r.get(k) or '') for k in ('removal_reason', 'conform_note'))
            if 'table:' not in t or 'parent S=' not in t:
                continue
            n += 1
            if '[el' not in t or '(image-pixel)' not in t:
                bad += 1
                ex = ex or t[:200]
    return (f'TABLE-NOTES {n} bright-parent table removals, {bad} without an elevation band and the image-pixel metric'
            + (f' (e.g. {ex})' if bad else '')), n, bad


def tables_present(tables_file, metric):
    """sublst_catalogs.sh:182: sublst_ keys exist, some with an elevation band, every one with the image-pixel metric."""
    t = json.load(open(tables_file))['tables']
    s = [k for k in t if k.startswith('sublst_')]
    return bool(s and any('_el' in k for k in s) and all(t[k].get('metric') == metric for k in s)), len(s)


def split(U, wb_bands, sb_token):
    """sublst_catalogs.sh:222-233 (PYS): selected_all.csv split by Stokes into subbands ('MHz' in band) and wideband groups.
    Returns the printed lines."""
    with open(f'{U}/selected_all.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    lines = []
    for st in ('V', 'I'):
        for tag, keep in (('sb', lambda b: sb_token in b), ('wb', lambda b: b in wb_bands)):
            sub = [r for r in rows if r['stokes'] == st and keep(r['band'])]
            with open(f'{U}/selected_{st}_{tag}.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['cand_id'])
                w.writeheader()
                w.writerows(sub)
            lines.append(f'selected {st} {tag} {len(sub)}')
    return lines


def veto_pairs(U):
    """(band, Stokes) pairs of master_catalog.csv (sublst_catalogs.sh:246 reads columns 4 and 5 by position; here by name,
    refusing when those columns are not band, stokes), in the order of `sort -u` of 'band_stokes'."""
    with open(f'{U}/master_catalog.csv', newline='') as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames or []
        if len(cols) < 5 or cols[3] != 'band' or cols[4] != 'stokes':
            refuse(f'master_catalog.csv columns 4-5 are {cols[3:5]}, not band, stokes: the production veto loop reads them by '
                   f'position (sublst_catalogs.sh:246) - refusing rather than vetoing other pairs')
        pairs = sorted({f"{r['band']}_{r['stokes']}" for r in rd})
    return [tuple(p.rsplit('_', 1)) for p in pairs]


def search_complete(ctx):
    """S-G1 (sublst_catalog_chain.sh:17-22; sublst_catalog_publish.sh:38-47): done >= 36 - 2 x NO_WINDOWS, no claim, no
    failure in the arm's search state; and the LST's run log <OPS_ROOT>/sublst_run_<LST>.log with a search end after its last
    '4 tree B built' line (or every done marker newer than it) - no run log or no tree-B line refuses, as the production
    launcher does. Returns (ok, detail). The search run records replace this at cutover."""
    c = ctx.c
    st = ctx.search_state
    nowin = sorted(glob.glob(f'{ctx.tree}/{ctx.lst}_*/NO_WINDOWS.txt'))
    nj = c.EXPECTED_JOBS[0] - c.EXPECTED_JOBS[1] * len(nowin)

    def ls(sub):
        try:
            return sorted(x for x in os.listdir(os.path.join(st, sub)) if x.startswith(f'{ctx.lst}_'))
        except OSError:
            return []
    done, claims, failed = ls('done'), ls('claims'), ls('failed')
    detail = (f'search state {st}: {len(done)} done of {nj} expected (36 - 2 x {len(nowin)} NO_WINDOWS'
              f'{": " + " ".join(os.path.basename(os.path.dirname(p)) for p in nowin) if nowin else ""}), '
              f'{len(claims)} claims, {len(failed)} failed')
    ok = len(done) >= nj and not claims and not failed
    runlog = os.path.join(ctx.cfg.paths.OPS_ROOT, f'sublst_run_{ctx.lst}.log')
    # review 2026-10-13: the production launcher (sublst_catalog_publish.sh, run by sublst_followon / sublst_frozen_run)
    # REFUSES when the run log has no '4 tree B built' line or does not exist: `NTB=$(grep -n ...)` (:39) and
    # `[ -n "$NTB" ] && {...} && ... || REFUSING catpub` (:44-47). The port skipped the condition in that case.
    if ok and not os.path.exists(runlog):
        detail += f'; no run log {runlog}: REFUSED (sublst_catalog_publish.sh:39, :44-47)'
        ok = False
    if ok:
        lines = open(runlog, errors='replace').read().splitlines()
        tb = [i for i, ln in enumerate(lines) if '4 tree B built' in ln]
        if not tb:
            detail += f"; run log {runlog} has no '4 tree B built' line: REFUSED (sublst_catalog_publish.sh:39, :44-47)"
            ok = False
        else:
            ended = any(re.search(r'5 search complete|6 catalogues \+ comparison done', ln) for ln in lines[tb[-1]:])
            if not ended:
                try:
                    import calendar
                    t0 = calendar.timegm(time.strptime(lines[tb[-1]][:28].strip(), '%a %b %d %H:%M:%S UTC %Y'))
                except ValueError:
                    t0 = None
                newer = [d for d in done if t0 is not None and os.path.getmtime(os.path.join(st, 'done', d)) > t0]
                ended = len(newer) >= nj
            detail += f'; run log {runlog}: search ended on the current tree: {ended}'
            ok = ok and ended
    return ok, detail


def _admitted(U):
    p = os.path.join(U, 'master_catalog.csv')
    if not os.path.exists(p):
        return []
    with open(p, newline='') as f:
        return sorted({(r.get('date') or '')[:10] for r in csv.DictReader(f) if r.get('date')})


# =====================================================================================================================
# stages
# =====================================================================================================================

def st_preflight(ctx, s, plan):
    """_preflight. When it refuses, a build directory that it made goes again if it is still empty: the step that places a
    staged build (place_staged.target_state) refuses a production directory that it did not place, an empty one too."""
    absent = not os.path.lexists(ctx.U)
    try:
        return _preflight(ctx, s, plan)
    except BaseException:
        if absent and os.path.isdir(ctx.U):
            try:
                os.rmdir(ctx.U)                                              # an empty directory only
            except OSError:
                pass
        raise


def _preflight(ctx, s, plan):
    c, u = ctx.c, s.u
    ok, detail = search_complete(ctx)
    plan.append(f'S-G1 search complete: {ok} - {detail}')
    u.check('S-G1.search-complete', ok, detail=detail)
    if not ok and not ctx.dry:
        refuse(f'S-G1: no completed search of {ctx.lst} arm {ctx.arm} on its current tree ({detail})')
    plan.append(f'S-G5 flux bake of {ctx.tree}/{ctx.lst}_*/frames.csv: {ctx.flux}'
                f' -> P3_FLUX_CORR_TABLE {"unset" if ctx.flux == "baked" else c.FLUX_V1_TABLE}')
    if not ctx.dry:
        ctx.flux_table()
    try:
        tp, nk = tables_present(ctx.tables, c.TABLES_REQUIRED_METRIC)
    except (OSError, ValueError, KeyError) as e:
        tp, nk = False, f'unreadable ({e})'
    plan.append(f'S-G12 sub-LST tables {ctx.tables}: {nk} sublst_ keys, elevation bands + {c.TABLES_REQUIRED_METRIC}: {tp}')
    u.check('S-G12.sublst-tables', tp, value=nk, detail=ctx.tables)
    s.inp(ctx.tables)
    if not tp and not ctx.dry:
        refuse(f'S-G12: no installed sub-LST bright-parent tables with elevation bands and the {c.TABLES_REQUIRED_METRIC} '
               f'metric in {ctx.tables} (catalog never derives or installs them: exopipe3 calibrate)')
    binding_gate(u, binding_check(LIT) + k_binding(ctx.ops), plan, ctx.dry)
    bad_md5 = []
    for name, md5 in ctx.cfg.catalog_sublst_tie.PINNED_TABLES.items():
        p = os.path.join(ctx.ops, name)
        got = md5_file(p) if os.path.exists(p) else 'missing'
        if got != md5:
            bad_md5.append(f'{name} {got}')
    plan.append(f'pinned window-tie tables beside {ctx.opsc("sublst_pertie.py")}: '
                f'{len(ctx.cfg.catalog_sublst_tie.PINNED_TABLES) - len(bad_md5)} ok' + (f', BAD {bad_md5}' if bad_md5 else ''))
    u.check('pinned-tables.md5', not bad_md5, value=len(bad_md5), detail='; '.join(bad_md5))
    if bad_md5 and not ctx.dry:
        refuse(f'pinned window-tie tables differ from config md5: {bad_md5}')
    # S-G2: CHECK ONLY (refactor chat decision 6: masters --tier sublst --stages sources builds the parents)
    sbs = sorted(os.path.basename(d)[len(ctx.lst) + 1:] for d in glob.glob(f'{ctx.coadd}/{ctx.lst}_*'))
    cats = sorted(glob.glob(f'{ctx.parents}/master_R075_{ctx.lst}_*.gaul.csv'))
    if ctx.dry:
        nside = sum(1 for p in cats if os.path.exists(p + '.gen.json'))
        plan.append(f'S-G2 parents (check only): {len(sbs)} subbands in {ctx.coadd}, {len(cats)} catalogues ({nside} with '
                    f'.gen.json) in {ctx.parents}; md5 against the masters at run: {ctx.py["default"]} {__file__} pcheck '
                    f'{ctx.lst} {ctx.ops} > {ctx.pcheck_txt}')
    else:
        # the child runs in the build's directory, which preflight is the first stage to need: a build that starts from an
        # absent directory (the switch's all-nights rebuild) has none yet, and the launch ended in FileNotFoundError
        os.makedirs(ctx.U, exist_ok=True)
        res = call(ctx, s, os.path.abspath(__file__), ['pcheck', ctx.lst, ctx.ops], 'default',
                   env={'P3_PARENT_DIR': ctx.parents, 'P3_COADD_ROOT': ctx.coadd}, log=ctx.pcheck_txt, cwd=ctx.U)
        line = last_line(res.tail, r'^PARENT-CHECK')
        u.check('S-G2.parents-current', res.ok, detail=line, path=ctx.pcheck_txt)
        if not res.ok:
            refuse(f'S-G2: {line or "parent check failed"} - the parent catalogues of {ctx.lst} are stale or missing: build '
                   f'them with `exopipe3 masters --tier sublst --lsts {ctx.lst} --stages sources` (catalog never builds them)')
        plan.append(f'S-G2 {line}')
        s.code(ctx.opsc('gate_inputs.py'))
    from exopipe.phase3.lib.search import size_rule as SZ
    if ctx.dry:
        try:
            lr = repr(SZ.lst_rule(ctx.lst))
        except SZ.RuleRefusal as e:
            lr = f'(refuses: {e})'
        plan.append(f'S-G7 size / axis rule: the search jobs\' size_rule.json must be the configured '
                    f'{SZ.lst_key(ctx.lst)}={lr}; the conformance\'s axis step on its attempts: '
                    f'catalog_conform.CONFORM_AXIS_UNDER_RULE={SZ.conform_axis_mode()!r}')
    else:
        szr = ctx.size_rule()                                      # S-G7: the jobs' one rule, the configured one (refuses)
        why = SZ.conform_axis_refusal(szr, ctx.opsc('p3s2_conform.py'), 'S-G13 conformance')
        u.check('S-G7.size-rule', why is None, value=szr['rule'],
                detail=why or f"{SZ._words(szr)}; conformance axis step: "
                              f"{'production' if szr['rule'] == 'production' else SZ.conform_axis_mode()}")
        if why:
            refuse(why)
        plan.append(f'S-G7 size / axis rule of the search jobs: {SZ._words(szr)}')
    plan.append(f'S-G3 memory: {c.CHAIN_MEM_GB} GB free in /user.slice within {c.CHAIN_MEM_WAIT_S} s (node_mem_gate.sh, under '
                f'the heavy lock {ctx.lock}) before the first heavy stage')
    plan.append(f'S-G4 code: in-place modules of {ctx.ops} and {ctx.clv} (site LEGACY_CODE_ROOTS); child code sha1 recorded')
    plan.append('S-G6 sub-LST tables only: no switch exists (SUBLST_TABLES gone since exopipe_ops 7042670)')
    if not ctx.dry:
        os.makedirs(ctx.recdir, exist_ok=True)
        rep = os.path.join(ctx.recdir, 'preflight.json')
        with open(rep, 'w') as f:
            json.dump({'unit': ctx.unit, 'plan': plan, 'binding': u.meta.get('binding'), 'flux': ctx.flux,
                       'tables': ctx.tables, 'utc': utc()}, f, indent=1)
        s.out(rep, 'catalog_preflight')


def night_view(ctx, s):
    """PER-HOUR night pass: build the night view the merge reads (ctx.src) from the search jobs (ctx.jobs_src) and run its
    content test. A night without a catalog row in any job ends the stage no-input (nothing to catalog), never a refusal."""
    from exopipe.phase3.lib.catalog import night_view as NV
    if os.path.lexists(ctx.src):                            # a view is built once: an earlier one is moved aside
        dst = os.path.join(ctx.recdir, 'superseded', f'night_view_{utc("%Y%m%dT%H%M%SZ")}')
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(ctx.src, dst)
        s.u.note(f'previous {ctx.src} kept as {dst}')
    try:
        rec = NV.build(ctx.jobs_src, ctx.src, ctx.lst, ctx.label, ctx.night, 'night')
    except NV.ViewRefusal as e:
        refuse(f'night view of {ctx.night}: {e}')
    ok, n, detail = NV.verify(ctx.src)
    s.u.check('night-view.content', ok, value=n, detail=detail, path=ctx.src)
    ctx.log.say(f'night view {ctx.src}: {detail}')
    if not ok:
        refuse(f'night view of {ctx.night}: content test failed: {detail}')
    s.u.meta['night_view'] = {'night': ctx.night, 'jobs': ctx.jobs_src, 'rows': rec['rows'], 'candidates': rec['candidates']}
    from exopipe.phase3.core import v_state as VS
    waits = ''
    if VS.night_state(ctx.sl, ctx.lst, ctx.night) == VS.WAITING:      # no Stokes V row of the night: not searched, not empty
        waits = f'; Stokes V of {ctx.night} waits for a co-add of its own calibration ({VS.CODE}): not searched, Stokes I alone'
        s.u.meta['stokes_v'] = VS.WAITING
        s.u.note(waits[2:])
    if rec['rows']['master_catalog.csv'][1] == 0:
        raise _record().NoInput(f'night {ctx.night}: no catalog row in any of the {len(rec["jobs"])} search jobs of {ctx.lst} '
                                f'({rec["rows"]["v_deep_images.csv"][1]} image-ledger rows of the night): nothing to catalog{waits}')


def merge_runner():
    """Path of the 10-minute merge runner (self-contained: production's p3s3_merge.py in place without its staleness gate;
    excluded_since.py)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wraps', 'merge_tenmin.py')


def excluded_since_report(ctx, s, attempts):
    """After the merge: the merged rows on nights excluded since their search, by LST, band and night, and (the LST-wide pass)
    the attempts whose leave-one-out Masters hold such a night, or whose residuals were made with another Master than the
    installed one, 'Masters to rebuild' - printed in the merge log and kept in the unit's record (meta 'excluded_since').
    A report: it refuses nothing. A night pass lists no Masters: its night was subtracted by the per-hour chain, which
    refuses such a Master (masters/sublst_nonmember.master_problems, N-8)."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.catalog import excluded_since as ES
    ex = exclusions.for_tier(TIER)
    with open(f'{ctx.U}/master_catalog.csv', newline='') as f:
        counts = ES.rows_by_night(csv.DictReader(f), ex)
    meta = s.u.meta['excluded_since'] = dict(policy=ES.policy(TIER), rows=[[*k, n] for k, n in sorted(counts.items())])
    lines = [f'excluded since the search ({meta["policy"]}): {ES.text(counts)}']
    if not ctx.night:
        rep, unread = ES.masters_to_rebuild(ctx.sl, ctx.tree, attempts, ex)
        meta.update(masters_to_rebuild=rep, masters_not_read=unread, attempts=len(attempts))
        lines += ES.rebuild_lines(rep, unread, len(attempts))
    for ln in lines:
        ctx.log.say(ln)
    for ln in lines[:2]:                                    # the counts; every attempt is in the log and in the meta
        s.u.note(ln)


def st_merge(ctx, s, plan):
    from exopipe.phase3.lib.catalog import excluded_since as ES
    U, A = ctx.U, os.path.join(ctx.coll, f'{ctx.low}_collect_sublst')
    script = ctx.opsc('p3s3_merge.py')
    wrap = merge_runner() if ES.policy(TIER) == ES.DROP else None    # its staleness gate off: catalog_sublst.
    cmd = [wrap] if wrap else []                                     # NIGHT_EXCLUDED_AFTER_SEARCH
    if ctx.night:
        plan.append(f'night view of {ctx.night}: the search jobs of {ctx.jobs_src} with their record files cut to the night\'s '
                    f'windows -> {ctx.src} (lib/catalog/night_view.py), then its content test; no catalog row = no-input')
        if not ctx.dry:
            night_view(ctx, s)
    jobs = sorted(glob.glob(f'{ctx.jobs_src if (ctx.night and ctx.dry) else ctx.src}/{ctx.lst}_*_[IV]'))
    usable = [d for d in jobs if os.path.isfile(f'{d}/transients/Run_{ctx.label}/v_deep_ledger.csv')]
    plan.append(f'collect layout {A} by symlinks: {len(usable)} of {len(jobs)} search jobs in {ctx.src} carry '
                f'transients/Run_{ctx.label}/v_deep_ledger.csv; state {ctx.state}')
    plan.append(f'merge: {ctx.py["default"]} {" ".join(cmd + [script])} {U}   (cwd {U}; P3S_LABEL={ctx.label} P3S3_STATE_DIR={ctx.state} '
                f'P3S3_COLLECT_ROOTS={ctx.coll}) >> catalogs.log')
    plan.append(f'nights excluded since their search: {ES.policy(TIER)} (catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH); the merged '
                f'rows on them counted by LST, band and night' + ('' if ctx.night else '; the attempts whose leave-one-out '
                'Masters hold one listed as Masters to rebuild (a report)'))
    if ctx.dry:
        return
    os.makedirs(U, exist_ok=True)
    s.u.meta['size_rule'] = ctx.size_rule()                 # one size / axis rule among the jobs, before their ledgers are joined
    from exopipe.phase3.lib.search import size_rule as SZ
    merge, margs = SZ.merge_command(ctx.size_rule(), script, [U])
    s.code(script, ctx.opsc('p3s3_sources.py'), ctx.opsc('p3s3_stale_exclusions.py'), *cmd, *([merge] if merge != script else []))
    cmd += [merge] + margs                                  # the staleness gate's runner takes the size rule's as its module
    # `rm -rf "$COLL" "$STATE" "$PT"` (sublst_catalogs.sh:96): the previous copies are moved aside, never deleted
    stamp = utc('%Y%m%dT%H%M%SZ')
    for d in (ctx.coll, ctx.state, ctx.pt):
        if os.path.lexists(d):
            dst = os.path.join(ctx.recdir, 'superseded', f'{os.path.basename(d)}_{stamp}')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(d, dst)
            s.u.note(f'previous {d} kept as {dst}')
    for d in (f'{A}/attempts', f'{A}/parent_catalogs', f'{A}/v110_products', ctx.state):
        os.makedirs(d, exist_ok=True)
    for st in ('V', 'I'):
        open(f'{ctx.state}/published_{st}.csv', 'w').close()
    attempts = []
    for d in jobs:
        j = os.path.basename(d)
        if not os.path.isfile(f'{d}/transients/Run_{ctx.label}/v_deep_ledger.csv'):
            ctx.log.say(f'SKIP {j}: no ledger (not a completed search)')
            continue
        cell, st = j.rsplit('_', 1)
        attempts.append((cell, st))
        os.symlink(d, f'{A}/attempts/{cell}_{st}_x')
        with open(f'{ctx.state}/published_{st}.csv', 'a') as f:
            f.write(f'{cell},sublst,x\n')
        if os.path.isdir(f'{d}/catdir'):
            for fn in sorted(os.listdir(f'{d}/catdir')):        # cp -n: never clobber
                dst = f'{A}/parent_catalogs/{fn}'
                if not os.path.lexists(dst) and os.path.isfile(f'{d}/catdir/{fn}'):
                    shutil.copy(f'{d}/catdir/{fn}', dst)
        if os.path.isdir(f'{d}/v110_out'):
            dst = f'{A}/v110_products/{cell}'
            if os.path.islink(dst):
                os.unlink(dst)
            os.symlink(f'{d}/v110_out', dst)
        s.inp(f'{d}/transients/Run_{ctx.label}/v_deep_ledger.csv', f'{d}/transients/Run_{ctx.label}/master_catalog.csv')
    nv, ni = count_lines(f'{ctx.state}/published_V.csv'), count_lines(f'{ctx.state}/published_I.csv')
    ctx.log.say(f'published V={nv} I={ni} cell-Stokes from {ctx.src}')
    ctx.log.say('merge gate')
    res = call(ctx, s, cmd[0], cmd[1:], env=ctx.env(), log=ctx.log.path, cwd=U)
    need_ok(res, 'S-G7 merge gate (p3s3_merge.py)', r'REFUS|merge', say=lambda: ctx.log.say('MERGE GATE REFUSED - stopping'))
    if wrap and not last_line((res.tail or '').rsplit('MERGE-10MIN start', 1)[-1], r'^MERGE-10MIN done'):    # this run's: the
        # log is appended to, and its tail can hold an earlier run's line
        ctx.log.say('REFUSING: no MERGE-10MIN done line')
        refuse('S-G7: the merge runner ended with no MERGE-10MIN done line: whether whole attempts were refused is not known')
    s.u.note(last_line(res.tail, r'merge') or 'merge done')
    s.out(f'{U}/master_catalog.csv', 'merged_record')
    excluded_since_report(ctx, s, attempts)
    for name in ('master_catalog_refused.csv', 'v_deep_images.csv'):
        if os.path.exists(f'{U}/{name}'):
            s.out(f'{U}/{name}', 'csv_table')
    if os.path.exists(f'{U}/v_deep_images.csv') and not ctx.night:
        # the run's Phase 3 QA percentile table beside its per-image table (deep_chain's merge stage; tier = the email's name).
        # Not in a night pass: its per-image table holds one night, and a percentile's population is every image of the run
        from exopipe.phase3.lib.qa import percentiles
        qp = percentiles.write_for_chain(U, percentiles.TENMIN)
        s.u.add_output(qp, 'qa_percentiles', tier=percentiles.TENMIN)
        s.written.append(qp)
    s.u.set_admitted(_admitted(U))
    s.keep_stage_copy()


def st_tier_rules(ctx, s, plan):
    U, c = ctx.U, ctx.c
    plan.append(f'tier rule 3 (in process, as the heredoc): phase3_tier_rules.deep_search_refused of {ctx.clv}; pin '
                f'{c.TIER_RULE3_PIN} md5 {c.TIER_RULE3_PIN_MD5} -> master_catalog_deepsearch_refused.csv; a refused cell '
                f'the deep omission keeps stays ({c.TIER_RULE3_KEEP_TABLE} sha256 {c.TIER_RULE3_KEEP_SHA256[:16]}) -> '
                f'{RULE3_KEPT}')
    plan.append(f'tier rule 4 (in process): phase3_tier_rules.flux_scale_failed (frozen records {c.COADD_RECORDS_FROZEN}) '
                f'-> master_catalog_fluxscale_refused.csv')
    plan.append(f'elevation floor (in process): exact elevation at the window mid-time (window_exact_elevations; the window '
                f'stack header at full precision, window_times) >= {c.ELEV_FLOOR_DEG} deg -> master_catalog_elevation_floor.csv')
    if ctx.dry:
        return
    env_leaks(INPROC_ENV)
    s.inp(f'{U}/master_catalog.csv', c.TIER_RULE3_PIN, c.MEMBERSHIP_VETO_PIN, c.TIER_RULE3_KEEP_TABLE)
    s.code(os.path.join(ctx.clv, 'phase3_tier_rules.py'), ctx.opsc('gate_inputs.py'), ctx.opsc('sublst_frame_times.py'))
    for fn, root, name in ((tier_rule3, ctx.clv, 'tier rule 3 (deep-search refusals)'),
                           (tier_rule4, ctx.clv, 'tier rule 4 (failed flux scales)'),
                           (elevation_floor, ctx.ops, 'elevation floor')):
        try:
            with stdout_to(ctx.log.path):
                line = fn(U, root)
                print(line, flush=True)
        except _record().Refusal:
            raise
        except Exception as e:
            ctx.log.say(f'REFUSING: {name} failed')
            refuse(f'{name} failed: {type(e).__name__}: {e}')
        ctx.log.say(line)
        s.u.note(line)
    for name in ('master_catalog_deepsearch_refused.csv', RULE3_KEPT, 'master_catalog_fluxscale_refused.csv',
                 'master_catalog_elevation_floor.csv', 'master_catalog.csv'):
        s.out(f'{U}/{name}', 'tier_rule_removals')
    s.u.set_admitted(_admitted(U))
    s.keep_stage_copy()


PERTIE_CLAMP_ENV = 'EXOPIPE3_PERTIE_FALLBACK_CLAMP'


def pertie_clamp_runner():
    """Path of the window tie's fallback-bin clamp runner (self-contained: production's sublst_pertie.py in place, its
    fallback_key clamped; clv15 fix_ledger AMEND-20261222-ELEVATION-CONVENTIONS-A4)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wraps', 'sublst_pertie_fallback_clamp.py')


def pertie_clamp_env(c):
    """{env: '<min_deg>,<floor_deg>'} the clamp runner reads (catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG, ELEV_FLOOR_DEG)."""
    return {PERTIE_CLAMP_ENV: f'{float(c.PERTIE_FALLBACK_CLAMP_MIN_DEG)!r},{float(c.ELEV_FLOOR_DEG)!r}'}


def _pertie_clamp_done(ctx, res, what):
    """The runner's 'PERTIE-CLAMP done' line of one window-tie call, or a refusal: without it the fallback-bin clamp is not
    proven applied (AMEND-20261222-ELEVATION-CONVENTIONS-A4; the review of PR 302)."""
    ln = last_line(res.tail, '^PERTIE-CLAMP done')
    if not ln:
        ctx.log.say(f'REFUSING: window tie {what}: no PERTIE-CLAMP done line')
        refuse(f'S-G11 window tie {what}: the clamp runner ended with no PERTIE-CLAMP done line - the fallback-bin clamp is '
               f'not proven applied (AMEND-20261222-ELEVATION-CONVENTIONS-A4)')
    return ln


def _pertie(ctx, s, plan, rows, near_pulsars, what):
    U, c = ctx.U, ctx.c
    script, wrap = ctx.opsc('sublst_pertie.py'), pertie_clamp_runner()
    common = ['--lst', ctx.lst, '--out', ctx.pt, '--stack-root', ctx.stack_root, '--parents', ctx.parents]
    rows_a = [x for r in rows for x in ('--rows', r)] + (['--near-pulsars'] if near_pulsars else [])
    scr = ['--scratch', os.path.join(ctx.scratch, 'sublst_pertie_scratch')] if ctx.scratch else []
    m_args = ['measure'] + common + ['--shards', str(c.PERTIE_SHARDS)] + rows_a + scr
    f_args = ['frames'] + common + ['--workers', str(c.PERTIE_WORKERS), '--shards', str(c.PERTIE_SHARDS)] + rows_a + scr
    # the fallback tables' bin key stays on the formula elevation they were derived with; a key-less formula elevation in
    # [PERTIE_FALLBACK_CLAMP_MIN_DEG, ELEV_FLOOR_DEG) takes the lowest bin, below it the runner refuses (AMEND-20261222-
    # ELEVATION-CONVENTIONS-A4: the exact floor admits rows whose formula elevation is under 25 deg)
    cl = pertie_clamp_env(c)
    plan.append(f'window tie measure: {ctx.py["default"]} {wrap} {script} ' + ' '.join(m_args)
                + f'   (cwd {U}; {PERTIE_CLAMP_ENV}={cl[PERTIE_CLAMP_ENV]}) >> catalogs.log')
    plan.append(f'window tie frames:  {ctx.py["flow"]} {wrap} {script} ' + ' '.join(f_args))
    if ctx.dry:
        return
    s.code(wrap, script)
    s.inp(*[os.path.join(U, r) for r in rows])
    ctx.log.say(f'window tie ({what})')
    # production runs `python -u` (unbuffered); legacy.run takes no interpreter options - output order in the log is the same
    res = call(ctx, s, wrap, [script] + m_args, 'default', env=ctx.env(**cl), log=ctx.log.path, cwd=U)
    need_ok(res, f'S-G11 window tie measure ({what})', r'REFUS|MEASURED|Error',
            say=lambda: ctx.log.say(f'REFUSING: window tie ({what}) failed - see catalogs.log'))
    ml = last_line(res.tail, 'MEASURED')
    ctx.log.say(ml[21:] if len(ml) > 21 else ml)
    clamped = [_pertie_clamp_done(ctx, res, f'measure ({what})')]
    res = call(ctx, s, wrap, [script] + f_args, 'flow', env=ctx.env(**cl), log=ctx.log.path, cwd=U)
    need_ok(res, f'S-G11 few-frame stage ({what})', r'REFUS|FRAMES-DONE|Error',
            say=lambda: ctx.log.say(f'REFUSING: few-frame stage ({what}) failed - see catalogs.log'))
    fl = last_line(res.tail, 'FRAMES-DONE')
    ctx.log.say(fl[21:] if len(fl) > 21 else fl)
    clamped.append(_pertie_clamp_done(ctx, res, f'frames ({what})'))
    s.u.note(ml)
    s.u.note(fl)
    for ln in clamped:
        ctx.log.say(ln)
        s.u.note(ln)
    s.u.meta['pertie_clamp'] = clamped                     # the clamp's counts, measure and frames (AMEND-...-A4)
    s.out(os.path.join(ctx.pt, 'pertie_detections.csv'), 'window_tie', selected_dir=U, near_pulsars=near_pulsars)


def st_tie_pulsars(ctx, s, plan):
    _pertie(ctx, s, plan, ['master_catalog.csv'], True, '1 of 2: detections within one frame beam of an ATNF pulsar')


def st_tie(ctx, s, plan):
    _pertie(ctx, s, plan, [f'selected_{k}.csv' for k in SPLIT_KEYS], False, '2 of 2: every selected detection')


def table_key_clamp_env(c):
    """{env: '<min_deg>,<floor_deg>'} the conformance runner's band-key clamp reads (P6 of wraps/conform_noise.py; clv15
    fix_ledger AMEND-20261222-ELEVATION-CONVENTIONS-A5): the same config value as the window tie's clamp (A4)."""
    from exopipe.phase3.lib.catalog.wraps import conform_noise as CN
    return {CN.CLAMP_ENV: pertie_clamp_env(c)[PERTIE_CLAMP_ENV]}


def record_off_at_risk(master_csv, tables_file, prefix, bands, lat_deg):
    """The rows the band-key clamp would key (AMEND-20261222-ELEVATION-CONVENTIONS-A5; the review of PR 302, decision 2),
    counted where the module runs without it (the noise record off): lib/calibrate/cuts.band_key_at_risk on
    ``master_csv`` and the tables file's keys. Returns (count, up to 5 examples)."""
    from exopipe.phase3.lib.calibrate import cuts as CU
    with open(master_csv, newline='') as f:
        rows = list(csv.DictReader(f))
    with open(tables_file) as f:
        keys = set(json.load(f)['tables'])
    return CU.band_key_at_risk(rows, keys, prefix, bands, lat_deg)


def conform_noise_runner():
    """Path of the table-noise runner (self-contained: loaded by path in the child, whose `exopipe` can be production's)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wraps', 'conform_noise.py')


def conform_noise_record(catalog_dir):
    """The record of the table's noise in a catalog directory (written by the LST-wide conformance; wraps/conform_noise.FILE)."""
    return os.path.join(catalog_dir, _conform_noise().FILE)


def conform_pulsar_evidence(catalog_dir):
    """The record of the detections near ATNF pulsars in a catalog directory (written by the LST-wide conformance after its
    pulsar step; wraps/conform_noise.EVIDENCE_FILE): what a night pass's pulsar step reads of the other nights."""
    return os.path.join(catalog_dir, _conform_noise().EVIDENCE_FILE)


def _conform_noise():
    from exopipe.phase3.lib.catalog.wraps import conform_noise
    return conform_noise


def frozen_records_refusal(catalog_dir, unit, paths):
    """Whether the records ``paths`` of an LST-wide catalog directory may judge a night. The directory's own
    record of its conformance stage (unit <LST>_<arm>.conform: the night's LST and arm) must be done and must list each
    file with the fingerprint the file has now. So: the directory is this LST's and this arm's; the two records are one
    run's (a run that stopped between writing them is not done); and no later conformance of the directory refused or
    failed after them (the runner leaves the records of the last run that ended, so the files alone cannot tell).
    Returns (None, the stage record's finished time) or (reason, None)."""
    rec = _record()
    name = f'{unit}.conform'
    r = stage_record(catalog_dir, name)
    if r is None:
        return (f'{catalog_dir} holds no record of the conformance stage {name} ({rec.record_path(catalog_dir, "catalog", name)}): '
                f'it is not the LST-wide catalog directory of this LST and arm, or its conformance did not run through '
                f'`exopipe3 catalog --tier sublst --stages conform`'), None
    if r.get('status') != 'done':
        return (f'the LST-wide conformance {name} of {catalog_dir} is {r.get("status")} ({str(r.get("reason"))[:200]}): the '
                f'records in the directory are an earlier run\'s - run the LST-wide conformance again'), None
    fps = (r.get('meta') or {}).get('output_fingerprints') or {}
    for p in paths:
        hit = [k for k in fps if os.path.basename(k) == os.path.basename(p)]
        if len(hit) != 1:
            return (f'{p} is not an output of the LST-wide conformance {name} of {catalog_dir} ({len(hit)} entries of that '
                    f'name in its record): written by another run'), None
        if not rec.same_fingerprint(fps[hit[0]], rec.fingerprint(p)):
            return f'{p} changed since the LST-wide conformance {name} of {catalog_dir} recorded it', None
    return None, r.get('finished')


def noise_source_refusal(ctx, sel):
    """Whether an all-nights pass whose stages ``sel`` include the conformance names the noise values it must be judged by.
    An LST whose recorded values are pinned (catalog_conform.REBUILD_NOISE_MD5, by unit <LST>_<arm>) is judged by them, never
    by values recomputed from the rebuild's own rows (the refactor chat 2026-12-22, under ruling (2) of
    R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS): it needs --sublst-noise-from <a catalog directory holding them>, where the
    record has the pinned md5 and passes the night pass's own test (frozen_records_refusal). The option for a unit without a
    pin refuses too: nothing states which values it should be. Returns the reason, or None (also for a night pass, a pass
    without the conformance, and the noise record off without the option: a stand-in module, a ruled key)."""
    if ctx.night or 'conform' not in sel:
        return None
    pin = shared('catalog_conform', 'REBUILD_NOISE_MD5').get(ctx.unit)
    if not shared('catalog_conform', 'TABLE_NOISE_RECORD', 'sublst'):
        return (f'--sublst-noise-from {ctx.noise_from} with the noise record off (catalog_conform.TABLE_NOISE_RECORD[sublst]): '
                f'the module run directly recomputes the noise') if ctx.noise_from else None
    if not ctx.noise_from:
        return (f'the bright-parent table\'s noise values of {ctx.unit} are on record (catalog_conform.REBUILD_NOISE_MD5 {pin}): '
                f'a rebuild is judged by them, never by values recomputed from its own rows - name a catalog directory holding '
                f'them with --sublst-noise-from') if pin else None
    rec, evr = conform_noise_record(ctx.noise_from), conform_pulsar_evidence(ctx.noise_from)
    if not pin:
        return (f'--sublst-noise-from {ctx.noise_from}: catalog_conform.REBUILD_NOISE_MD5 names no record of {ctx.unit}: nothing '
                f'states which noise values judge it')
    if not os.path.isfile(rec):
        return f'no table-noise record {rec} (--sublst-noise-from)'
    m = md5_file(rec)
    if m != pin:
        return (f'{rec} has md5 {m}; the recorded noise values of {ctx.unit} have {pin} (catalog_conform.REBUILD_NOISE_MD5): '
                f'not the values it is judged by')
    return frozen_records_refusal(ctx.noise_from, ctx.unit, (rec, evr))[0]


def st_conform(ctx, s, plan):
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    U, c = ctx.U, ctx.c
    script = ctx.opsc('p3s2_conform.py')
    from exopipe.phase3.lib.search import size_rule as SZ
    env_x = dict(P3_TABLE_RECORD_ONLY='1' if shared('catalog_conform', 'TABLE_RECORD_ONLY') else '0',
                 P3_CONFORM_SIZE='1' if shared('catalog_conform', 'SIZE_STEP', 'sublst') else '0')
    rec_on = bool(shared('catalog_conform', 'TABLE_NOISE_RECORD', 'sublst'))
    frozen = evid = None
    if ctx.night:                                           # PER-HOUR night pass: judged by the LST-wide pass's records
        frozen, evid, rec_on = conform_noise_record(ctx.frozen_from), conform_pulsar_evidence(ctx.frozen_from), False
        plan.append(f'conform: the table\'s noise is FROZEN, read from {frozen}, and the pulsar step reads the other nights\' '
                    f'detections near pulsars from {evid} (the module in place through '
                    f'{os.path.basename(conform_noise_runner())}, eight patched lines, mode frozen; module versions accepted: '
                    f'catalog_conform.NOISE_MODULE_SHA1); a missing record = refusal')
    why = noise_source_refusal(ctx, ('conform',))          # an all-nights REBUILD: judged by the recorded noise values
    if why:
        plan.append(f'conform: REFUSED (S-G13): {why}')
        if ctx.dry:
            return
        ctx.log.say(f'REFUSING: {why[:300]}')
        refuse(f'S-G13: {why}')
    rebuild = conform_noise_record(ctx.noise_from) if ctx.noise_from else None
    if rebuild:
        pin = shared('catalog_conform', 'REBUILD_NOISE_MD5')[ctx.unit]
        plan.append(f'conform: the table\'s noise is FROZEN for every night, read from {rebuild} (md5 {pin}, '
                    f'catalog_conform.REBUILD_NOISE_MD5) and carried byte for byte to {conform_noise_record(U)}; the '
                    f'detections near pulsars are recorded in {conform_pulsar_evidence(U)} (the module in place through '
                    f'{os.path.basename(conform_noise_runner())}, eight patched lines, mode frozen-lst); a (LST, band, Stokes) '
                    f'it does not hold = refusal')
    elif rec_on:
        plan.append(f'conform: the table\'s noise and the detections near pulsars are recorded where they are computed '
                    f'({conform_noise_record(U)}, {conform_pulsar_evidence(U)}; the module in place through '
                    f'{os.path.basename(conform_noise_runner())}, eight patched lines, mode record)')
    kc = table_key_clamp_env(c)                             # the runner's modes: the table's elevation band key clamped (A5)
    if frozen or rec_on:
        plan.append(f'conform: the bright-parent table\'s elevation band key stays on the formula; a formula elevation in '
                    f'[{float(c.PERTIE_FALLBACK_CLAMP_MIN_DEG):g}, {float(c.ELEV_FLOOR_DEG):g}) deg takes the lowest band, '
                    f'below it the runner refuses ({" ".join(f"{k}={v}" for k, v in kc.items())}; AMEND-20261222-ELEVATION-'
                    f'CONVENTIONS-A5)')
    else:
        plan.append('conform: the noise record off (a ruled key: never on a production root; a stand-in module): the module '
                    'directly, no band-key clamp (AMEND-20261222-ELEVATION-CONVENTIONS-A5 is the runner\'s); refused before '
                    'it runs when a row of master_catalog.csv has a formula elevation below the tables\' lowest edge with '
                    'that band\'s table installed (record_off_at_risk)')
    ci = os.path.join(ctx.pt, CI.DIR)
    plan.append(f'conform: record {ci} (pertie_detections.csv, pertie_frames.csv, {CI.SUMS}); P3_TENMIN_PERTIE={ci}/'
                f'pertie_detections.csv {" ".join(f"{k}={v}" for k, v in env_x.items())} {ctx.py["default"]} {script} {U}   >> '
                f'catalogs.log; then TABLE-NOTES on master_catalog_removed.csv (S-G13); on the size / axis rule\'s attempts '
                f'+ P3_CONFORM_AXIS=0 under catalog_conform.CONFORM_AXIS_UNDER_RULE=\'replace\' (now '
                f'{SZ.conform_axis_mode()!r}: its axis step\'s removals recorded as the second gate under \'second_gate\'); '
                f'its logged window-tie read line must name the copy with its sha256 (S-G13.conform-inputs)')
    if ctx.dry:
        return
    szr = ctx.size_rule()                                   # the conformance's axis step on the size / axis rule's attempts:
    why = SZ.conform_axis_refusal(szr, script, 'S-G13 conformance')   # P3_CONFORM_AXIS=0 under 'replace', the switch checked
    if why:                                                 # before the script runs
        ctx.log.say(f'REFUSING: {why[:300]}')
        refuse(why)
    env_x.update(SZ.conform_env(szr))
    tp, nk = tables_present(ctx.tables, c.TABLES_REQUIRED_METRIC)
    if not tp:
        refuse(f'S-G12: no installed sub-LST bright-parent tables with elevation bands and the {c.TABLES_REQUIRED_METRIC} '
               f'metric in {ctx.tables}')
    # the stage header: CI.reads takes the read lines of this stage's current run only (production's per-stage 'CATALOGS'
    # line, sublst_catalogs.sh:55)
    ctx.log.say(f'CATALOGS {ctx.arm} conform {ctx.lst}')
    try:                                                    # THE TIE TABLES CONFORMANCE READS, RECORDED (sublst_catalogs.sh:
        ci, sums = CI.record(ctx.pt)                        # 183-190): tie 2 of 2 rewrites pertie/ after this stage
    except OSError as e:
        ctx.log.say(f'REFUSING: could not record the window-tie tables conformance reads ({os.path.join(ctx.pt, CI.DIR)})')
        refuse(f'S-G13: could not record the window-tie tables conformance reads in {os.path.join(ctx.pt, CI.DIR)} ({e})')
    ctx.log.say(f'conformance inputs recorded: {sums.replace(chr(10), " ")[:200]}')
    ctx.log.say(f'sub-LST tables present in {ctx.tables} (P3_TABLE_PREFIX={shared("catalog_conform", "TABLE_PREFIX", "sublst")}'
                f', elevation bands on) - applied by the conformance stage (never derived here)')
    ctx.log.say('conformance check with the sub-LST tables')
    s.code(script, ctx.opsc('gate_inputs.py'))
    s.inp(f'{U}/master_catalog.csv', ctx.tables, ctx.roots_csv, os.path.join(ci, 'pertie_detections.csv'))
    env_x['P3_TENMIN_PERTIE'] = os.path.join(ci, 'pertie_detections.csv')   # every mode reads the recorded copy
    if frozen or rec_on:
        env_x.update(kc)
    if frozen:                                              # PER-HOUR night pass: the statistic of the LST-wide pass
        if not os.path.isfile(frozen):
            refuse(f'S-G13: no table-noise record {frozen}: the LST-wide conformance of {ctx.frozen_from} writes it (`exopipe3 '
                   f'catalog --tier sublst --stages conform` with catalog_conform.TABLE_NOISE_RECORD[sublst] on)')
        if not os.path.isfile(evid):
            refuse(f'S-G13: no pulsar-evidence record {evid}: the LST-wide conformance of {ctx.frozen_from} writes it with '
                   f'the table-noise record (`exopipe3 catalog --tier sublst --stages conform`); without it a pulsar\'s '
                   f'detection of {ctx.night} that the other nights\' detections keep would be removed')
        why, fin = frozen_records_refusal(ctx.frozen_from, ctx.unit, (frozen, evid))
        if why:
            ctx.log.say(f'REFUSING: {why[:300]}')
            refuse(f'S-G13: {why}')
        s.u.meta['frozen_from_conformance_finished'] = fin
        s.inp(frozen, evid)
        s.code(conform_noise_runner())
        res = call(ctx, s, conform_noise_runner(), [script, U],
                   env=ctx.env(**env_x, EXOPIPE3_CONFORM_NOISE_MODE='frozen', EXOPIPE3_CONFORM_NOISE_RECORD=frozen,
                               EXOPIPE3_CONFORM_NOISE_EVIDENCE=evid, EXOPIPE3_CONFORM_NOISE_NIGHT=ctx.night,
                               EXOPIPE3_CONFORM_NOISE_SHA1=','.join(shared('catalog_conform', 'NOISE_MODULE_SHA1'))),
                   log=ctx.log.path, cwd=U)
    elif rebuild:                                           # an all-nights REBUILD: the recorded noise judges every night
        rec, evr = conform_noise_record(U), conform_pulsar_evidence(U)
        s.inp(rebuild)
        s.code(conform_noise_runner())
        res = call(ctx, s, conform_noise_runner(), [script, U],
                   env=ctx.env(**env_x, EXOPIPE3_CONFORM_NOISE_MODE='frozen-lst', EXOPIPE3_CONFORM_NOISE_RECORD=rebuild,
                               EXOPIPE3_CONFORM_NOISE_MD5=pin, EXOPIPE3_CONFORM_NOISE_COPY=rec,
                               EXOPIPE3_CONFORM_NOISE_EVIDENCE=evr,
                               EXOPIPE3_CONFORM_NOISE_SHA1=','.join(shared('catalog_conform', 'NOISE_MODULE_SHA1'))),
                   log=ctx.log.path, cwd=U)
    elif rec_on:                                            # PER-HOUR: the one statistic of the population of rows and the
        rec = conform_noise_record(U)                       # rows the pulsar step reads across nights are recorded by the
        evr = conform_pulsar_evidence(U)                    # run that computes them (wraps/conform_noise.py)
        s.code(conform_noise_runner())
        res = call(ctx, s, conform_noise_runner(), [script, U],
                   env=ctx.env(**env_x, EXOPIPE3_CONFORM_NOISE_MODE='record', EXOPIPE3_CONFORM_NOISE_RECORD=rec,
                               EXOPIPE3_CONFORM_NOISE_EVIDENCE=evr),
                   log=ctx.log.path, cwd=U)
    else:                                                   # the noise record off: a stand-in module (the key is ruled)
        risk = 'no elevation bands (catalog_conform.TABLE_ELEV off): no band key'
        if shared('catalog_conform', 'TABLE_ELEV', 'sublst'):   # without the clamp: refused while a row needs it (A5)
            n, ex = record_off_at_risk(f'{U}/master_catalog.csv', ctx.tables, shared('catalog_conform', 'TABLE_PREFIX', 'sublst'),
                                       shared('catalog_conform', 'TABLE_ELEV_BANDS'), shared('catalog', 'SITE_LAT_DEG', 'conform'))
            if n:
                ctx.log.say(f'REFUSING: the noise record off, {n} row(s) need the band-key clamp')
                refuse(f'S-G13: the noise record off runs the module without the band-key clamp, and {n} row(s) of '
                       f'master_catalog.csv have a formula elevation below the tables\' lowest edge while that band\'s '
                       f'table is installed (e.g. {"; ".join(ex)}): they would take the all-elevation table, removed with '
                       f'an [all-elevation] note or kept with none (AMEND-20261222-ELEVATION-CONVENTIONS-A5; the noise '
                       f'record on runs the clamp)')
            risk = ('0 row(s) need it (formula elevation below the tables\' lowest edge with that band\'s table installed: '
                    'record_off_at_risk)')
        res = call(ctx, s, script, [U], env=ctx.env(**env_x), log=ctx.log.path, cwd=U)
    need_ok(res, 'S-G13 conformance (p3s2_conform.py)', r'REFUS', say=lambda: ctx.log.say('CONFORM REFUSED - stopping'))
    if frozen or rec_on:                                    # the runner's modes: its band-key clamp line or a refusal
        kd = last_line(res.tail, r'^CONFORM-KEY-CLAMP done')
        if not kd or 'no band-key clamp' in kd:
            refuse(f'S-G13: the conformance runner gave no band-key clamp line ({kd or "none"}): the table\'s elevation band '
                   f'key was not clamped (AMEND-20261222-ELEVATION-CONVENTIONS-A5)')
    else:
        kd = (f'CONFORM-KEY-CLAMP off: the noise record off, the module run directly (no band-key clamp; {risk}; '
              f'TABLE-NOTES refuses an [all-elevation] note)')
    ctx.log.say(kd)
    s.u.note(kd)
    s.u.meta['table_key_clamp'] = kd
    ok, line = CI.check(ctx.pt, ctx.log.path)               # its logged read line names the copy, with the copy's sha256
    s.u.check('S-G13.conform-inputs', ok, detail=line, cls='csv_table', path=os.path.join(ci, CI.SUMS))
    if not ok:
        ctx.log.say(f'REFUSING: {line[:300]}')
        refuse(f'S-G13: {line}')
    if frozen:
        done = last_line(res.tail, r'^CONFORM-NOISE done')
        if not done or 'read frozen from' not in done or 'pulsar evidence:' not in done:
            refuse(f'S-G13: the table-noise runner gave no done line of the frozen mode (the conformance ended rc 0)')
        s.u.meta['table_noise'] = done
        s.u.meta['table_noise_frozen_from'] = frozen
        s.u.meta['pulsar_evidence_from'] = evid
    if rec_on:
        done = last_line(res.tail, r'^CONFORM-NOISE done')
        if not done or not os.path.isfile(rec) or not os.path.isfile(evr):
            refuse(f'S-G13: the table-noise runner gave no done line, no record {rec} or no pulsar-evidence record {evr} '
                   f'(the conformance ended rc 0)')
        if rebuild:
            if 'mode frozen-lst; ' not in done or f'(md5 {pin}; ' not in done or md5_file(rec) != pin:
                refuse(f'S-G13: the conformance was not judged by the recorded noise values {rebuild} (md5 {pin}), or {rec} is '
                       f'not its copy: {done[:300]}')
            s.u.meta['table_noise_frozen_from'] = rebuild
            s.u.meta['table_noise_md5'] = pin
        s.u.meta['table_noise'] = done
        s.out(rec, 'csv_table')
        s.out(evr, 'csv_table')
    why, sg = SZ.conform_removals([f'{U}/master_catalog_removed.csv'], szr, 'S-G13 conformance')   # the size / axis rule:
    if why:                                                 # its fixed size step's removals refused, its axis step's the
        ctx.log.say(f'REFUSING: {why[:300]}')               # second gate (recorded) or, under 'replace', refused
        refuse(why)
    if sg is not None:
        s.u.check('S-G13.size-rule-axis-step', True, value=sg['rows'], cls='conformant_catalog',
                  detail=(f"production's axis step (2.0 x beam above 8 sigma) on the size / axis rule's attempts: "
                          + (f"the second gate, {sg['rows']} row(s) removed" + (f", e.g. {sg['examples'][0]}" if sg['examples'] else '')
                             if sg['mode'] == 'second_gate' else 'replaced (P3_CONFORM_AXIS=0), none removed')
                          + f" ({sg['basis']})"))
    line, n, bad = table_notes(f'{U}/master_catalog_removed.csv')
    ctx.log.raw(line)
    s.u.check('S-G13.table-notes', bad == 0, value=bad, detail=line, cls='conformant_catalog',
              path=f'{U}/master_catalog_removed.csv')
    if bad:
        ctx.log.say(f'REFUSING: {line[:300]}')
        refuse(f'S-G13: {line}')
    ctx.log.say(line)
    s.out(f'{U}/master_catalog.csv', 'conformant_catalog')
    s.out(f'{U}/master_catalog_removed.csv', 'csv_table')
    s.out(f'{U}/master_catalog_asrun.csv', 'csv_table')
    s.out(ci, 'conform_inputs')
    if os.path.exists(f'{U}/frame_times.csv'):
        s.out(f'{U}/frame_times.csv', 'frame_table')
    s.u.set_admitted(_admitted(U))
    s.keep_stage_copy()


def _catalog_rows(path):
    """The data rows of a CSV as fit_sidecar counts them (every record after the header; 0 when the file is missing or
    empty: a search with no candidate writes no master_catalog.csv)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    with open(path, newline='') as f:
        return max(0, sum(1 for _ in csv.reader(f)) - 1)


def fit_on_centre_pool(jobs, max_frac, label):
    """F4 AT THE LST POOL, production's scope: sublst_fit_positions.py ran F4 (fitted rows within 0.01 px of a pixel
    centre, at most 1 per cent of the fitted rows; :247-250) once per pooled LST catalog, in the catalog's S-G14 stage.
    The sub-LST search fits every unit's rows and records the counts in the unit's sidecar summary
    (<job>/fit_positions_summary.json: rows, fitted_rows, fitted_on_pixel_centre; lib/search/tier_sublst.fit_sidecar,
    which no longer refuses a unit at F4: a unit holds tens of rows, and 2 chance rows of 42 refused 15h 36 MHz V on
    2026-12-18). Summed over ``jobs``, the LST's search jobs (a night pass: every job of the LST, never the night's view
    alone), the pool REFUSES when core.fitting.on_centre_excess(on, fitted, max_frac).
    A summary whose counts are not integers 0 <= on <= fitted <= rows REFUSES. A summary whose 'rows' (the row count of
    the catalog it fitted) differs from the job's current transients/Run_<label>/master_catalog.csv REFUSES: it is stale
    (e.g. a per-hour publish without the fit stage), so its counts are not the job's.
    A job without a summary is listed with its catalog row count; those rows are not in the pool (uncovered_rows; the
    pool is partial when they are not 0). Returns {'on', 'fitted', 'units', 'without' ({job: catalog rows}),
    'uncovered_rows', 'partial', 'summaries', 'detail'}."""
    from exopipe.phase3.core import fitting
    on = fitted = uncovered = 0
    used, without = [], {}
    for d in jobs:
        p = os.path.join(d, 'fit_positions_summary.json')
        cat = os.path.join(d, 'transients', f'Run_{label}', 'master_catalog.csv')
        n = _catalog_rows(cat)
        if not os.path.exists(p):
            # no fit summary (a search before the fit stage, a wideband job, a job without a detection): listed with its
            # catalog rows, and the pool is recorded as partial - not refused: in a whole-LST build the module's own F4
            # (sublst_fit_positions.py, run next on the pooled LST catalog: production's F4) covers those rows. In a
            # per-hour night pass the module sees the night's rows only (its F4 at the night's scope: a separate fix)
            without[os.path.basename(d)] = n
            uncovered += n
            continue
        try:
            with open(p) as f:
                sm = json.load(f)
            a, b, r = sm['fitted_on_pixel_centre'], sm['fitted_rows'], sm['rows']
        except (OSError, ValueError, KeyError, TypeError) as e:
            refuse(f'S-G14 F4 at the LST pool: {p} unreadable ({type(e).__name__}: {e})')
        if not all(type(x) is int for x in (a, b, r)) or not 0 <= a <= b <= r:
            refuse(f'S-G14 F4 at the LST pool: {p}: fitted_on_pixel_centre {a!r}, fitted_rows {b!r}, rows {r!r} are '
                   f'not integers 0 <= on <= fitted <= rows')
        if r != n:
            refuse(f'S-G14 F4 at the LST pool: {p} counts {r} catalog rows (its "rows") but {cat} holds {n} - a stale '
                   f'fit summary (a publish without the fit stage?): its counts are not the job\'s - REFUSED')
        on, fitted = on + a, fitted + b
        used.append(p)
    partial = uncovered > 0
    detail = (f'F4 at the LST pool: {on} of {fitted} fitted rows of {len(used)} search jobs within a pixel centre '
              f'(at most {100 * max_frac:g} per cent, or one row: core.fitting.on_centre_excess)'
              + (f'; {len(without)} jobs without a fit summary ({uncovered} catalog rows not in the pool'
                 f'{": a PARTIAL pool" if partial else ""}): '
                 + ', '.join(f'{j} ({k} rows)' for j, k in list(without.items())[:6])
                 + (', ...' if len(without) > 6 else '') if without else ''))
    if fitting.on_centre_excess(on, fitted, max_frac):
        refuse(f'S-G14 {detail} - REFUSED (sublst_fit_positions.py F4, pooled per LST)')
    return {'on': on, 'fitted': fitted, 'units': len(used), 'without': without, 'uncovered_rows': uncovered,
            'partial': partial, 'summaries': used, 'detail': detail}


F4N = "S-G14 F4 at the night's LST pool"                    # the refusals of the night pass's F4 pool name it
# the night pass's fit wrapper refuses a module whose path-normalized sha1 is not one of these (catalog_fitpos.
# NIGHT_MODULE_SHA1, given in this variable: the wrapper is self-contained), as pages_sublst.PREP_SHA1 for the pages
FIT_NIGHT_SHA1_ENV = 'EXOPIPE3_FIT_NIGHT_MODULE_SHA1'


def drop_parts(part):
    """Remove the night pass's ``part`` (<U>/master_catalog.csv.part) and the module's own ``part``.part (it writes
    <out>.part, then replaces <out>): neither is ever taken for a later run's."""
    for p in (part, part + '.part'):
        if os.path.lexists(p):
            with contextlib.suppress(OSError):
                os.remove(p)


def fit_positions_night_runner():
    """Path of the night pass's fit wrapper (self-contained: loaded by path in the child, whose `exopipe` can be
    production's): the module in place with its F4 threshold infinite in that process only
    (wraps/fit_positions_night)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wraps', 'fit_positions_night.py')


def fit_record_counts(path, px):
    """(on, fitted, cand_ids) of a fit record (sublst_fit_positions.py's fit_positions_record.csv, one row per detection
    it fitted): a row with a fit_frac_px is fitted (the module's own count, its `fp`), and on a pixel centre when its
    fit_frac_px < ``px``. REFUSES a missing or unreadable record (OSError, csv.Error, a text that is not UTF-8), one
    without the cand_id or fit_frac_px column, a row with fewer or more fields than the header (a truncated row is
    never counted as unfitted; review of #280), a fit_frac_px that is no finite number, and an empty cand_id."""
    if not os.path.isfile(path):
        refuse(f'{F4N}: no fit record {path} - REFUSED (never a partial pool: in a night pass '
               f'the pool is the only F4)')
    on = fitted = 0
    ids = []
    try:
        with open(path, newline='') as f:
            rd = csv.DictReader(f)
            if not {'cand_id', 'fit_frac_px'} <= set(rd.fieldnames or ()):
                refuse(f'{F4N}: {path} has no cand_id or no fit_frac_px column - REFUSED')
            for r in rd:
                x = r['fit_frac_px']
                if None in r or x is None or not r['cand_id']:
                    refuse(f'{F4N}: {path} line {rd.line_num}: a row with '
                           + ('more' if None in r else 'fewer') + f' fields than the header, or no cand_id '
                           f'({r.get("cand_id")!r}): a truncated or malformed record - REFUSED')
                ids.append(r['cand_id'])
                if x == '':
                    continue
                try:
                    v = float(x)
                except ValueError:
                    v = math.nan
                if not math.isfinite(v):
                    refuse(f'{F4N}: {path}: {r["cand_id"]} has fit_frac_px {x!r}, no number - '
                           f'REFUSED')
                fitted += 1
                on += v < px
    except (OSError, csv.Error, UnicodeDecodeError) as e:
        refuse(f'{F4N}: the fit record {path} cannot be read ({type(e).__name__}: {e}) - REFUSED')
    return on, fitted, ids


def night_pool_sources(ctx):
    """[(kind, fit record)] of a night pass's F4 pool: ('frozen', <--sublst-frozen-from>/fit_positions_record.csv), the
    LST-wide pass's; ('night', <night>/fit_positions_record.csv) for each OTHER night of this LST appended to that pass;
    and ('this night', <U>/fit_positions_record.csv). The appended nights are the ones the item's gate recorded in
    <U>/frozen_state.json (incremental_sublst.GATE_RECORD, nights_before): read from the latest done grouping run of
    each Stokes UNDER THE ITEMS' LOCK (incremental_sublst.night_lock), its I and V runs assembled from the same
    directories (gates I-G2, I-G3). Never the grouping directory itself: a read there, outside the lock, refused a
    valid night while another item's grouping run was replacing its tables (review of #280; grouping_stage.
    recorded_inputs checks the table's sha1). On a first pass every appended night is an earlier one; an item run again
    runs its gate again first, so a pass run again also pools the nights appended after it. REFUSES when the gate
    record is missing or unreadable, or is not this pass's (its hour, night, night directory, all-nights directory or
    grouping directory differ, or its grouping holds another all-nights directory of the hour), or was not written by
    this run's gate (its run_id is not this run's: review of #282, so a night pass run by hand cannot quietly reuse an
    older gate's list of nights): a night pass is run by its item (catalog --tier sublst --incremental), whose gate
    writes the record in the same run."""
    from exopipe.phase3.lib.catalog import incremental_sublst as IS
    U, F = ctx.U, ctx.frozen_from
    real = os.path.realpath
    p = os.path.join(U, IS.GATE_RECORD)
    mine = getattr(getattr(ctx, 'run', None), 'run_id', None)
    if not mine:
        refuse(f'{F4N}: this run has no run id, so the item\'s gate record {p} cannot be tied to it - REFUSED')
    try:
        with open(p) as f:
            st = json.load(f)
        nd = [(str(L), str(D)) for L, D in st['nights_before']]
        hours = {str(k): v for k, v in st['hours'].items()}
        claim = dict(run=(st.get('run_id'), mine), hour=(st['lst'], ctx.lst), night=(st['night'], ctx.night),
                     night_dir=(real(st['night_dir']), real(U)), frozen_from=(real(st['frozen_from']), real(F)),
                     grouping_dir=(real(st['grouping_dir']), real(ctx.grouping_dir)),
                     grouping_hour=(real(hours.get(ctx.lst) or ''), real(F)))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        refuse(f'{F4N}: the item\'s gate record {p} cannot be read ({type(e).__name__}: {e}): the nights appended '
               f'to {ctx.lst} are taken from it (a night pass is run by its item, catalog --tier sublst --incremental, '
               f'whose gate writes it under the items\' lock) - REFUSED')
    bad = [f'{k} {have!r} (this pass: {want!r})' for k, (have, want) in claim.items() if have != want]
    if bad:
        refuse(f'{F4N}: the item\'s gate record {p} is not this night pass\'s: {"; ".join(bad)} - REFUSED (the gate '
               f'of the item\'s own run writes it, catalog --tier sublst --incremental; a night pass run by hand, or a '
               f'record of an earlier run, is not taken)')
    nights = {}
    for L, D in nd:
        if L == ctx.lst and real(D) != real(U):
            nights.setdefault(real(D), D)
    return ([('frozen', os.path.join(F, 'fit_positions_record.csv'))]
            + [('night', os.path.join(nights[k], 'fit_positions_record.csv')) for k in sorted(nights)]
            + [('this night', os.path.join(U, 'fit_positions_record.csv'))])


def _cand_ids(path):
    """The cand_ids of a catalog CSV in order (the first cand_id column: master_catalog.csv repeats some names). REFUSES
    one without a cand_id column or that cannot be read."""
    try:
        with open(path, newline='') as f:
            rd = csv.reader(f)
            hdr = next(rd, [])
            if 'cand_id' not in hdr:
                refuse(f'{F4N}: {path} has no cand_id column - REFUSED')
            j = hdr.index('cand_id')
            return [x[j] for x in rd]
    except (OSError, csv.Error, UnicodeDecodeError, IndexError) as e:
        refuse(f'{F4N}: {path} cannot be read ({type(e).__name__}: {e}) - REFUSED')


# the rows the gates after the fit remove from master_catalog.csv, each written every run (header only when none): the
# elevation floor and the ghost-track gate at the fitted positions (elevation_floor_fitted, ghost_gate_fitted)
FIT_REMOVED = ('master_catalog_elevation_floor_fitted.csv', 'master_catalog_ghost_removed.csv')


def pass_catalog_refusal(rec, ids):
    """Another pass's fit record of the pool (the LST-wide pass's or an appended night's) against its own catalog,
    where that catalog is at hand (review of #280): the rows its fit wrote are the cand_ids of the pass's
    master_catalog.csv beside the record plus those the gates after the fit removed (FIT_REMOVED; production's 24
    all-nights directories and its night directories hold exactly that, 2026-12-18). The record's cand_ids must be that
    set (a record of another catalog, stale or extra, counts rows that are not the pass's). No master_catalog.csv beside
    the record is a reason too (review of #282: nothing could be compared; every pass whose fit record is pooled wrote
    its catalog before its fit, and production's 24 all-nights directories and its night directories hold one beside
    every record, 2026-12-18). None, or the reason (a removal file that is missing beside the catalog counts as no row
    removed, so a mismatch names it)."""
    d = os.path.dirname(rec)
    cat = os.path.join(d, 'master_catalog.csv')
    if not os.path.isfile(cat):
        return (f'{F4N}: no master_catalog.csv beside {rec}: the record cannot be compared with its pass\'s catalog '
                f'(every pass writes its catalog before its fit) - REFUSED')
    want, absent = set(_cand_ids(cat)), []
    for n in FIT_REMOVED:
        q = os.path.join(d, n)
        if os.path.isfile(q):
            want.update(_cand_ids(q))
        else:
            absent.append(n)
    have = set(ids)
    if have == want:
        return None
    extra, miss = sorted(have - want), sorted(want - have)
    return (f'{F4N}: {rec} is not the fit record of its pass\'s catalog {cat}: {len(extra)} of its cand_ids are '
            f'neither in that catalog nor removed after the fit (e.g. {extra[:2]}), {len(miss)} of the catalog\'s are '
            f'not in it (e.g. {miss[:2]})' + (f'; absent beside it: {", ".join(absent)}' if absent else '')
            + ' - REFUSED')


def night_fit_pool(ctx, part, px, max_frac, meta):
    """F4 OF A PER-HOUR NIGHT PASS, AT THE LST POOL. DEPARTURE, named: production had no night pass. Its
    sublst_fit_positions.py ran F4 once on the pooled LST catalog, every night fitted together (:246-250). v2's night
    pass fits one night's rows, and the module's F4 on them would judge a handful of rows, not the LST. So the module
    runs with its F4 threshold infinite (wraps/fit_positions_night.py), and this pool restores production's F4 scope -
    the pooled LST catalog's fit stage input - for the night pass: the fit records of night_pool_sources (the LST-wide
    pass, every other night appended to it, this night). This night's record must list the cand_ids of ``part`` (the
    catalog the module wrote beside master_catalog.csv), in order; another record is stale. Fitted rows and rows on a
    pixel centre are counted by fit_record_counts at ``px``, the module's own ON_CENTRE_PX. REFUSES when
    core.fitting.on_centre_excess( on, fitted, max_frac); when a record is missing, unreadable or malformed (never a
    partial pool here: in a night pass the pool is the only F4; fit_record_counts); when a cand_id repeats in a record
    or is in two records (a night counted twice); and when another pass's record is not the fit record of its own
    catalog (pass_catalog_refusal).
    ``meta`` is filled as the pool is read (on, fitted, sources, missing, detail), so a refusal leaves it recorded.
    Returns ``meta``."""
    from exopipe.phase3.core import fitting
    meta.update(on=0, fitted=0, sources=[], missing=[], px=px, max_frac=max_frac)
    srcs = night_pool_sources(ctx)
    meta['missing'] = [p for _k, p in srcs if not os.path.isfile(p)]
    if meta['missing']:
        refuse(f'{F4N}: {len(meta["missing"])} fit record(s) missing: {", ".join(meta["missing"][:4])} - REFUSED '
               f'(never a partial pool: in a night pass the pool is the only F4)')
    seen = {}
    for kind, p in srcs:
        on, fitted, ids = fit_record_counts(p, px)
        rep = sorted(c for c, k in collections.Counter(ids).items() if k > 1)
        if rep:
            refuse(f'{F4N}: {len(rep)} cand_id(s) repeat in {p} (e.g. {rep[0]}): a row counted twice - REFUSED')
        if kind == 'this night' and ids != _cand_ids(part):
            refuse(f'{F4N}: {p} does not list the cand_ids of {part} in order: a stale fit '
                   f'record - REFUSED')
        why = pass_catalog_refusal(p, ids) if kind != 'this night' else None
        if why:
            refuse(why)
        dup = [c for c in ids if c in seen]
        if dup:
            refuse(f'{F4N}: {len(dup)} cand_id(s) of {p} are also in {seen[dup[0]]} (e.g. '
                   f'{dup[0]}): a night counted twice - REFUSED')
        seen.update((c, p) for c in ids)
        meta['on'] += on
        meta['fitted'] += fitted
        meta['sources'].append(dict(kind=kind, record=p, on=on, fitted=fitted, rows=len(ids)))
    lst_wide, others, mine = meta['sources'][0], meta['sources'][1:-1], meta['sources'][-1]
    meta['detail'] = (f'F4 at the night\'s LST pool: {meta["on"]} of {meta["fitted"]} fitted rows within {px:g} px of '
                      f'a pixel centre (at most {100 * max_frac:g} per cent, or one row: '
                      f'core.fitting.on_centre_excess) - the LST-wide pass {lst_wide["on"]} of {lst_wide["fitted"]}, '
                      f'{len(others)} other appended night(s) {sum(x["on"] for x in others)} of '
                      f'{sum(x["fitted"] for x in others)}, this night {mine["on"]} of {mine["fitted"]}')
    if fitting.on_centre_excess(meta['on'], meta['fitted'], max_frac):
        refuse(f'S-G14 {meta["detail"]} - REFUSED (sublst_fit_positions.py F4, at the pooled LST catalog\'s scope)')
    return meta


def st_fitpos(ctx, s, plan):
    U = ctx.U
    script = ctx.opsc('sublst_fit_positions.py')
    a = ([U, '--search-root', ctx.src, '--label', ctx.label] + k_arg()
         + ['--nproc', str(shared('catalog_fitpos', 'NPROC', 'sublst'))])
    plan.append(f'F4 at the LST pool (S-G14 scope): the search jobs\' fit summaries of {ctx.jobs_src} summed - fitted '
                f'rows on a pixel centre at most catalog_fitpos.ON_CENTRE_MAX_FRAC, or one row (fit_on_centre_pool)')
    # PER-HOUR NIGHT PASS (F4-NIGHT; departure named at night_fit_pool): the module fits the night's rows through
    # wraps/fit_positions_night.py - F1-F3 in the module, its F4 threshold infinite in that process only - into
    # master_catalog.csv.part, and F4 runs on the LST pool of fit records before the .part replaces master_catalog.csv.
    # The LST-wide pass calls the module itself, exactly as before.
    night, wrap, part = bool(ctx.night), fit_positions_night_runner(), f'{U}/master_catalog.csv.part'
    if night:
        plan.append(f'fitted positions (night pass): {ctx.py["default"]} {wrap} {script} '
                    + ' '.join(a + ['--out', part])
                    + '   >> catalogs.log (S-G14: F1-F3 in the module; its F4 threshold infinite in that process only; '
                      f'the module one of catalog_fitpos.NIGHT_MODULE_SHA1, given in {FIT_NIGHT_SHA1_ENV})')
        plan.append(f'F4 at the night\'s LST pool (S-G14 scope): the fit records of {ctx.frozen_from} (the LST-wide '
                    f'pass), of every other night of {ctx.lst} appended to it (as the item\'s gate recorded them in '
                    f'frozen_state.json, under the items\' lock), and of this night - fitted '
                    f'rows within catalog_fitpos.ON_CENTRE_PX of a pixel centre at most '
                    f'catalog_fitpos.ON_CENTRE_MAX_FRAC, or one row (night_fit_pool); a missing record refuses; then '
                    f'{part} replaces master_catalog.csv')
    else:
        plan.append(f'fitted positions: {ctx.py["default"]} {script} ' + ' '.join(a)
                    + '   >> catalogs.log (S-G14: F1-F4 in the module)')
    plan.append(f'elevation floor at the fitted positions (in process): exact elevation at the window mid-time '
                f'(window_exact_elevations) >= {ctx.c.ELEV_FLOOR_DEG} deg -> master_catalog_elevation_floor_fitted.csv '
                f'(S-G10; exopipe_ops 24d2b39)')
    plan.append('2024-12-28 ghost-track gate at the fitted positions (in process): gate_inputs.ghost_gate_tenmin -> '
                'master_catalog_ghost_removed.csv, written every run (S-G26; exopipe_ops d1616d6)')
    if ctx.dry:
        return
    # the catalog step's own threshold (the protected catalog_fitpos.ON_CENTRE_MAX_FRAC): the gate is the catalog's
    pool = fit_on_centre_pool(ctx.search_jobs(), shared('catalog_fitpos', 'ON_CENTRE_MAX_FRAC'), ctx.label)   # refuses
    for p in pool['summaries']:
        s.inp(p)
    s.u.meta['f4_lst_pool'] = {k: pool[k] for k in ('on', 'fitted', 'units', 'without', 'uncovered_rows', 'partial')}
    ctx.log.say(pool['detail'])
    s.u.note(pool['detail'])
    env_leaks(INPROC_ENV)
    s.code(*((wrap,) if night else ()), script, ctx.opsc('deep_forced_radio.py'), ctx.opsc('gate_inputs.py'),
           ctx.opsc('sublst_frame_times.py'), os.path.join(ctx.clv, 'phase3_snapshot_chain.py'))
    s.inp(f'{U}/master_catalog.csv')
    ctx.log.say(f'fitted detection positions on the searched frames (template K: {" ".join(k_arg())})')
    if night:
        drop_parts(part)                                    # a refused pass's: never taken for this run's
        pins = ','.join(shared('catalog_fitpos', 'NIGHT_MODULE_SHA1'))
        res = call(ctx, s, wrap, [script] + a + ['--out', part], env=ctx.env(**{FIT_NIGHT_SHA1_ENV: pins}),
                   log=ctx.log.path, cwd=U)
    else:
        res = call(ctx, s, script, a, env=ctx.env(), log=ctx.log.path, cwd=U)
    if not res.ok:
        if night:
            drop_parts(part)                                # the module's own <out>.part too, when it stopped mid-write
        ln = last_line(res.tail, r'^(REFUSED|FIT-POSITIONS)')
        ctx.log.say(f'REFUSING: fitted positions failed - {ln[:300]}')
        refuse(f'S-G14 fitted positions: sublst_fit_positions.py exit {res.rc}: {ln[:300]}')
    ok = last_line(res.tail, r'^FIT-POSITIONS-OK')
    ctx.log.say(ok[:400])
    s.u.note(ok)
    pool = None
    if night:
        done = last_line(res.tail, r'^FIT-POSITIONS-NIGHT done')
        m = re.search(r' ON_CENTRE_PX (\S+);', done)
        px = shared('catalog_fitpos', 'ON_CENTRE_PX')
        if not ok or not m or not os.path.isfile(part) or float(m.group(1)) != px:
            drop_parts(part)
            refuse(f'S-G14 fitted positions (night pass): no FIT-POSITIONS-OK line, no done line of the wrapper, no '
                   f'{part}, or the module\'s ON_CENTRE_PX ({m.group(1) if m else "not printed"}) is not '
                   f'catalog_fitpos.ON_CENTRE_PX ({px}) - master_catalog.csv untouched, REFUSED')
        pool = s.u.meta.setdefault('f4_night_pool', {})
        try:
            night_fit_pool(ctx, part, px, shared('catalog_fitpos', 'ON_CENTRE_MAX_FRAC'), pool)    # refuses
        except BaseException as e:                          # a refusal, or any error reading the pool: no .part left
            why = str(e) if isinstance(e, _record().Refusal) else f'the pool failed ({type(e).__name__}: {e})'
            ctx.log.say(f'REFUSING: {why[:300]} - master_catalog.csv untouched')
            drop_parts(part)
            raise
        for x in pool['sources'][:-1]:
            s.inp(x['record'])
        # only after the pool (F4 passed at the LST's scope); the replaced table's group and ACL (core/placement)
        _placement().replace(part, f'{U}/master_catalog.csv', drop=True)
        ctx.log.say(pool['detail'])
        s.u.note(pool['detail'])
    try:
        with stdout_to(ctx.log.path):
            line = elevation_floor_fitted(U, ctx.ops)
            print(line, flush=True)
    except _record().Refusal:
        raise
    except Exception as e:
        ctx.log.say('REFUSING: elevation floor (fitted positions) failed')
        refuse(f'S-G10 elevation floor (fitted positions) failed: {type(e).__name__}: {e}')
    ctx.log.say(line)
    s.u.note(line)
    try:
        with stdout_to(ctx.log.path):
            gline = ghost_gate_fitted(U, ctx.ops)
            print(gline, flush=True)
    except _record().Refusal:
        raise
    except Exception as e:
        ctx.log.say('REFUSING: ghost-track gate failed - see catalogs.log')
        refuse(f'S-G26 ghost-track gate failed: {type(e).__name__}: {e}')
    ctx.log.say(gline[:300])
    s.u.note(gline)
    s.out(f'{U}/master_catalog_elevation_floor_fitted.csv', 'tier_rule_removals')
    s.out(f'{U}/master_catalog_ghost_removed.csv', 'tier_rule_removals')
    s.out(f'{U}/master_catalog.csv', 'fitted_catalog',
          **({'f4_pool_records': [x['record'] for x in pool['sources']]} if pool else {}))
    if os.path.exists(f'{U}/fit_positions_record.csv'):
        s.out(f'{U}/fit_positions_record.csv', 'csv_table')
    if os.path.exists(f'{U}/fit_positions_summary.json'):
        s.inp(f'{U}/fit_positions_summary.json')
    s.keep_stage_copy()


def st_select(ctx, s, plan):
    U = ctx.U
    sel, eph = ctx.opsc('select_v3.py'), ctx.opsc('p3s2_ephem_filter.py')
    excl = '0' if shared('catalog_select', 'PARENT_EXCLUSION') else '1'
    split_cfg = shared('catalog_select', 'SPLIT', 'sublst')
    plan.append(f'selection: P3_NO_PARENT_EXCL={excl} {ctx.py["default"]} {sel} master_catalog.csv selected_all.csv   (cwd '
                f'{U}; no verdict file, as production: question Q7)')
    plan.append(f'ephemeris filter: {ctx.py["default"]} {eph}   (P3S_RUN_DIR={U}); split by Stokes: sb = {split_cfg["sb"]!r} '
                f'in band, wb = {split_cfg["wb"]}')
    if ctx.dry:
        return
    s.code(sel, eph)
    s.inp(f'{U}/master_catalog.csv')
    ctx.log.say('selection')
    res = call(ctx, s, sel, ['master_catalog.csv', 'selected_all.csv'], env=ctx.env(P3_NO_PARENT_EXCL=excl),
               log=ctx.log.path, cwd=U)
    need_ok(res, 'S-G15 select_v3.py', say=lambda: ctx.log.say('SELECT FAILED'))
    from exopipe.phase3.lib.catalog import deep_ported as _DP
    n_retro = _DP.ephem_retro_rows(U)                     # WAVE2 B-30: pre-check (M4)
    if n_retro:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.CATALOG_EPHEM_RETRO_FALLBACK', f'{n_retro} I row(s) of {U}/selected_all.csv without in-chain '
                      f'Jupiter / Moon separations - p3s2_ephem_filter.py would compute them at the epoch DATE-OBS, not the '
                      f'frame mid-time', n=n_retro)
    res = call(ctx, s, eph, [], env=ctx.env(), log=ctx.log.path, cwd=U)
    need_ok(res, 'S-G15 p3s2_ephem_filter.py', say=lambda: ctx.log.say('EPHEMERIS FILTER FAILED'))
    n_lst = _DP.ephem_time_fallbacks(res.tail)
    if n_lst:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.CATALOG_EPHEM_TIME_FALLBACK', f'p3s2_ephem_filter.py timed {n_lst} (cell, date) epoch(s) by '
                      f'date + LST hour as UT (no Phase-2 or frame DATE-OBS)', n=n_lst)
    ctx.log.say('split by Stokes: subbands and wideband groups')
    try:
        lines = split(U, tuple(split_cfg['wb']), split_cfg['sb'])
    except Exception as e:           # the production heredoc's failure was unchecked (:222-233); the step refuses
        refuse(f'S-G15 split failed: {type(e).__name__}: {e}')
    ctx.log.raw('\n'.join(lines))
    s.out(f'{U}/selected_all.csv', 'selection')
    for k in SPLIT_KEYS:
        s.out(f'{U}/selected_{k}.csv', 'selection')


def st_veto(ctx, s, plan):
    U = ctx.U
    script = ctx.opsc('leak_veto_sublst.py')
    lits = module_literals(script) if os.path.exists(script) else {}
    v = ctx.cfg.catalog_sublst_veto
    env_x = env_defaults_differ([(getattr(v, k), var, name) for k, var, name in VETO_ENV], lits)
    pairs = veto_pairs(U) if os.path.exists(f'{U}/master_catalog.csv') else []
    plan.append(f'leak veto: for (band, Stokes) of master_catalog.csv ({len(pairs) or "?"} pairs): {ctx.py["default"]} '
                f'{script} {U} {U}/leakveto {ctx.lst} <band> <S> {ctx.arm} >> leakveto.err' + (f'  env {env_x}' if env_x else ''))
    if ctx.dry:
        return
    s.code(script)
    s.inp(f'{U}/master_catalog.csv', f'{U}/master_catalog_asrun.csv')
    os.makedirs(f'{U}/leakveto', exist_ok=True)
    nfail = 0
    for band, st in pairs:
        # production: stderr -> leakveto.err, stdout tee'd into catalogs.log and grepped for 'kept candidates'; legacy.run
        # sends both to one log (leakveto.err) and the machine line is copied into catalogs.log
        res = call(ctx, s, script, [U, f'{U}/leakveto', ctx.lst, band, st, ctx.arm], env=ctx.env(**env_x),
                   log=f'{U}/leakveto.err', cwd=U)
        line = last_line(res.tail, 'kept candidates')
        if line:
            ctx.log.raw(line)
        if not res.ok or not line:
            ctx.log.say(f'VETO FAILED {ctx.lst} {band} {st}')
            nfail += 1
    n = len(os.listdir(f'{U}/leakveto'))
    ctx.log.say(f'veto tables: {n} written, {nfail} failed')
    if nfail:
        refuse(f'S-G16 leak veto: {nfail} of {len(pairs)} (band, Stokes) failed (see {U}/leakveto.err)')
    for band, st in pairs:
        s.out(f'{U}/leakveto/leakveto_{ctx.lst}_{band}_{st}.csv', 'leak_veto_table', run_dir=U)


DELTA_STARTED = '.delta_build_started'   # a night's delta directory of a key, from its creation until its content test passed


def _own_delta(d, k, tag):
    """REFUSES unless the directory ``d`` is empty or this stage's own: a finished delta (builder_delta.json) or one a failed
    pass left (DELTA_STARTED) - anything else is not replaced or removed."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    if os.listdir(d) and not (os.path.exists(f'{d}/{DB.DELTA_RECORD}') or os.path.exists(f'{d}/{DELTA_STARTED}')):
        refuse(f'S-G18 delta build {k} ({tag}): {d} holds files but neither {DB.DELTA_RECORD} nor {DELTA_STARTED}: not a delta '
               f'build of this pass, not replaced')


def hour_ctx(ctx, lst):
    """The context of ANOTHER LST hour, for a delta build or a localization of it inside this hour's night pass: the hour's own
    paths, label, flux scale and size rule (its environment is what an LST-wide build of that hour hands the builder). Its
    --out is <night directory>/other_hours/<LST>."""
    if lst == ctx.lst:
        return ctx
    a = copy.copy(ctx.args)
    a.lsts, a.sublst_night, a.sublst_frozen_from, a.sublst_view_hours = lst, None, None, None
    c = Ctx(a, types.SimpleNamespace(out_root=os.path.join(ctx.U, 'other_hours', lst), dry_run=ctx.run.dry_run))
    c.grouping_dir, c.grouping_mode = ctx.grouping_dir, ctx.grouping_mode
    return c


def _delta_inputs(ctx):
    """What a night's builds and views stand on, from the latest done grouping run of each Stokes: (tables {Stokes: (path,
    sha1)}, hours {LST: (all-nights directory, [night directories])}, [every night directory], hours in scope, hours not in
    scope (--sublst-view-hours)). REFUSES (S-G18) unless both Stokes were assembled from the same directories, this hour from
    --sublst-frozen-from, with this night's directory."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    U, F = ctx.U, ctx.frozen_from
    same = lambda a, b: os.path.realpath(a) == os.path.realpath(b)   # noqa: E731
    tables, first = {}, None
    for st in sorted({k[0] for k in SPLIT_KEYS}):
        try:
            runs, nd, tables[st] = GS.recorded_inputs(ctx.grouping_dir, st, with_table=True)   # one record: table and nights
        except GS.StageRefusal as e:
            refuse(f'S-G18 delta build: {e} (`exopipe3 catalog --tier sublst --stages group --group-mode incremental '
                   f'--group-night-dir {ctx.lst}={U}`, or --sublst-grouping DIR)')
        if not (runs.get(ctx.lst) and same(runs[ctx.lst], F)):
            refuse(f'S-G18 delta build: the Stokes {st} grouping {ctx.grouping_dir} was assembled from {runs.get(ctx.lst)!r} for '
                   f'{ctx.lst}, not from --sublst-frozen-from {F}: the frozen record and the grouping must stand on the same '
                   f'all-nights build')
        mine = sorted(os.path.realpath(D) for L, D in nd if L == ctx.lst)
        if os.path.realpath(U) not in mine:
            refuse(f'S-G18 delta build: the latest Stokes {st} grouping run does not hold this night ({U}; its nights of '
                   f'{ctx.lst}: {mine or "none"}) - group again with --group-mode incremental --group-night-dir {ctx.lst}={U}')
        got = ({L: os.path.realpath(D) for L, D in runs.items() if D}, sorted((L, os.path.realpath(D)) for L, D in nd))
        if first is not None and got != first:
            refuse(f'S-G18 delta build: the Stokes I and V groupings were assembled from different directories (all-nights '
                   f'{sorted(set(first[0].items()) ^ set(got[0].items()))[:4]}; nights {sorted(set(first[1]) ^ set(got[1]))[:4]}) - '
                   f'group again')
        first = got
    runs, nd = first
    hours = {L: (D, sorted(d for l_, d in nd if l_ == L)) for L, D in runs.items()}
    scope, out = sorted(hours), []
    if ctx.view_hours:
        bad = [L for L in ctx.view_hours if L not in hours]
        if bad or ctx.lst not in ctx.view_hours:
            refuse(f'S-G18 --sublst-view-hours {ctx.view_hours}: {bad} are no hours of the grouping, or the night\'s own hour '
                   f'{ctx.lst} is not named')
        scope, out = list(ctx.view_hours), sorted(set(hours) - set(ctx.view_hours))
    return tables, hours, [d for _l, d in nd], scope, out


def _all_nights_tie(ctx, L, FL):
    """The reference-tie table the all-nights build of hour L (catalog directory FL) stood on: where st_reftie of that build
    writes it (production's compare_<L>/new_<arm>/tie/ for a production directory, <FL>/_side/compare_<L>/new_<arm>/tie/
    otherwise; the rule of Ctx.cmp_new). It may not exist (the tie has not run)."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    if _cfg().production_root_of(FL) is not None:
        f = dict(root=ctx.sl, lst=L, arm=ctx.arm, tree=ctx.c.ARM_TREES[ctx.arm])
        return os.path.join(ctx.c.COMPARE_ROOT.format(**f), f'new_{ctx.arm}', 'tie', DB.TIE)
    return os.path.join(FL, '_side', f'compare_{L}', f'new_{ctx.arm}', 'tie', DB.TIE)


def all_nights_tie(L, FL, arm):
    """_all_nights_tie of hour L's all-nights catalog directory FL and ``arm``, with the committed roots
    (paths.SUBLST_ROOT, catalog_sublst): the reference tie `pages --tier sublst --sublst-catalog-frozen` reads with
    that catalog."""
    cfg = _cfg()
    return _all_nights_tie(types.SimpleNamespace(sl=cfg.paths.SUBLST_ROOT, c=cfg.catalog_sublst, arm=arm), L, FL)


def _groupings(tables):
    """{Stokes: read_grouping result} of the recorded tables; refuses a table that changed since its record."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    out = {}
    for st, (table, sha) in tables.items():
        out[st] = DB.read_grouping(table)
        if out[st][2] != sha:
            refuse(f'S-G18: the grouping table {table} changed after its run\'s record (sha1 {out[st][2][:12]}, recorded '
                   f'{sha[:12]}) - group again')
    return out


def _build_delta(ctx, s, plan, tag):
    """PER-HOUR night pass: the DELTA builds of one tag ('noveto' / 'veto') that the night's grouping run leaves owed, for the
    pass's own LST hour and for every other hour of the grouping (--sublst-view-hours restricts them). Per hour and key the
    state is decided from content (lib/catalog/delta_build.key_state); a key in the state `build` is built: the builder runs
    through the grouping runner in its mode `delta` on a build directory (<U>/_side/delta_<tag>[_<LST>],
    delta_build.assemble) that holds the hour's all-nights rows plus the selected rows, window-tie rows and (veto) leak-veto
    tables of every night the grouping was run with for that hour, and writes the identities those nights and the regrouping
    touch only: <U>/source_catalogs_<tag>_<K> for this hour, <U>/other_hours/<LST>/source_catalogs_<tag>_<K> for another. A
    delta is CUMULATIVE since the hour's all-nights build; the newest supersedes the earlier ones. This hour's keys are
    always built anew when a night holds a row of theirs (no earlier pass's delta is taken for them). Refuses unless: the
    grouping is design B; the latest done grouping run of each Stokes was assembled from --sublst-frozen-from for this LST
    and names this night's directory, both Stokes from the same directories; the hour's all-nights build wrote its frozen
    record for the key; the grouping holds every input row as selected (S-G18). Each catalog directory then passes
    delta_build.key_content_test or the stage refuses (both tags; the night's detections in OMIT cells of the deep omission
    the build followed, read over the build's input, count as accounted for when they are in no source and no removed table
    and the delta record names exactly them as dropped under the table the stage read; an undecided cell fails, S-G28), and
    gets the record of what it read (delta_inputs.json). The
    localizations are the stage `view`'s (they are computed on the hour's whole view)."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    U, F = ctx.U, ctx.frozen_from
    script = ctx.opsc('build_source_catalogs_v3.py')
    py = ctx.py['default']
    plan.append(f'delta builds ({tag}) owed after the grouping run with night {ctx.night}: for this hour and every other hour of '
                f'the grouping {ctx.grouping_dir}' + (f' among {ctx.view_hours}' if ctx.view_hours else '') + ', per key K in '
                f'{", ".join(SPLIT_KEYS)}: built when a night holds a selected row of K, or when no build of the present input '
                f'is certified untouched by the grouping table (lib/catalog/delta_build.key_state)')
    plan.append(f'a build: directory <U>/_side/delta_{tag}[_<LST>] = the hour\'s all-nights rows plus the selected rows, '
                f'window-tie rows' + (' and leak-veto tables' if tag == 'veto' else '') + f' of its nights; '
                f'P3_LEAKVETO_DIR=<its leak-veto tables> P3_TENMIN_PERTIE=<its window-tie table> EXOPIPE3_FROZEN_MODE=delta '
                f'(record <all-nights directory>/source_catalogs_{tag}_K/{DB.FROZEN_RECORD}) {py} {GS.builder_runner()} {script} '
                f'selected_K.csv <{U} or {U}/other_hours/<LST>>/source_catalogs_{tag}_K v_deep_images.csv >> '
                f'catalogs_{tag}_K.log; then the content test of each catalog and its {DB.INPUTS_RECORD}')
    plan.append('not built for a night: the rejected-source record; the localizations are the stage view\'s')
    if not ctx.grouping_mode.design_b:
        refuse('S-G18 delta build: a night\'s build needs the design-B grouping (catalog_grouping.MODE): the builder\'s frozen '
               'statistics exist only under it')
    if ctx.dry:
        return
    if tag == 'veto' and not os.path.isdir(f'{U}/leakveto'):
        ctx.log.say('REFUSING buildv: the night has no leak-veto tables')
        refuse(f'S-G17: build (veto) needs the night\'s leak-veto tables {U}/leakveto (run the veto stage)')
    tables, hours, night_dirs, scope, _out = _delta_inputs(ctx)
    groupings = _groupings(tables)
    try:                                 # the deep omission the grouping followed, read once: every delta build drops its OMIT cells
        om = GS.grouping_omission(ctx.grouping_dir, tuple(sorted(tables)))
    except GS.StageRefusal as e:
        refuse(f'S-G28 delta build ({tag}): {e}')
    s.inp(*om.files())
    s.u.meta['grouping_omission'] = om.ref()
    why = om.night_refusal(ctx.lst, ctx.night)      # a night the table predates has no verdict: refused (fail closed)
    if why:
        refuse(f'S-G28 delta build ({tag}): {why}')
    earlier = [x for x in DB.read_indexes(night_dirs, inside=True) if os.path.realpath(x[0]) != os.path.realpath(U)]
    s.code(script)
    for st, (table, sha) in tables.items():
        s.inp(table)
        s.u.meta.setdefault('grouping_tables', {})[st] = dict(path=table, sha1=sha)
    meta = s.u.meta.setdefault('delta', {})[tag] = dict(frozen_from=F, nights=hours[ctx.lst][1], hours={})
    built = []
    for L in [ctx.lst] + [x for x in scope if x != ctx.lst]:
        FL, nights = hours[L]
        own = L == ctx.lst
        try:
            inp = DB.inputs(FL, nights, SPLIT_KEYS, tag)
            states = {k: DB.key_state(L, k, tag, FL, inp[k], [] if own else DB.index_candidates(earlier, L, tag, k),
                                      groupings[k[0]], tables[k[0]][0]) for k in SPLIT_KEYS if k in inp}
        except DB.DeltaRefusal as e:
            refuse(f'S-G18 delta build ({tag}) of {L}: {e}')
        norec = [f'{k}: {st["why"]}' for k, st in states.items() if st['kind'] == 'no-record']
        if norec:
            refuse(f'S-G18 delta build ({tag}) of {L}: {"; ".join(norec)}'
                   + ('' if own else f' (or leave the hour out with --sublst-view-hours; it is then not viewed)'))
        need = [k for k in SPLIT_KEYS if states.get(k, {}).get('kind') == 'build']
        meta['hours'][L] = dict(frozen_from=FL, nights=nights, states={k: st['kind'] for k, st in states.items()}, keys={})
        if not need:
            if own or any(st['kind'] == 'delta' for st in states.values()):
                ctx.log.say(f'{L} ({tag}): no delta build owed (' + ', '.join(f'{k} {st["kind"]}' for k, st in states.items()) + ')')
            continue
        cL = hour_ctx(ctx, L)
        root = cL.U
        B = os.path.join(U, '_side', f'delta_{tag}' + ('' if own else f'_{L}'))
        try:
            asm = DB.assemble(B, FL, nights, SPLIT_KEYS, tag)
        except DB.DeltaRefusal as e:
            refuse(f'S-G18 delta build ({tag}) of {L}: {e}')
        meta['hours'][L]['build_dir'] = B
        pt = os.path.join(B, DB.PERTIE)
        lv = '' if tag == 'noveto' else os.path.join(B, DB.LEAKVETO)
        s.inp(f'{FL}/v_deep_images.csv')
        for k in need:
            d = f'{root}/source_catalogs_{tag}_{k}'
            rec = states[k]['record']
            m = asm['selected'][k]
            if os.path.isdir(d):
                _own_delta(d, f'{L} {k}', tag)
                shutil.rmtree(d)                   # this pass's earlier delta of the key: a delta is built whole
            os.makedirs(d)
            open(f'{d}/{DELTA_STARTED}', 'w').close()   # this stage's own directory from here on, finished or not
            table, sha = tables[k[0]]
            s.inp(f'{FL}/selected_{k}.csv', rec, *[f'{n}/selected_{k}.csv' for n in nights if os.path.exists(f'{n}/selected_{k}.csv')])
            bad = GS.covers(table, f'{B}/selected_{k}.csv', omission=om)
            if bad:
                refuse(f'S-G18 delta build {L} {k} ({tag}): the grouping {table} does not hold the build\'s input as selected '
                       f'({len(bad)}+ rows, e.g. {bad[:3]}) - group again with every appended night of {L}')
            ctx.log.say(f'{L} {k} ({tag}): delta build on {m["base"]} all-nights rows + {len(m["appended"])} rows of {len(nights)} '
                        f'night(s) ({states[k]["why"]})')
            res = call(ctx, s, GS.builder_runner(), [script, f'selected_{k}.csv', d, 'v_deep_images.csv'],
                       env=cL.env(P3_LEAKVETO_DIR=lv, P3_TENMIN_PERTIE=pt,
                                  **GS.builder_env(table, '10min', ctx.grouping_mode, sha1=sha, frozen='delta', frozen_record=rec,
                                                   removed_dirs=[FL] + list(nights), omission=om)),
                       log=f'{root}/catalogs_{tag}_{k}.log', cwd=B)
            name = f'{tag}_{k}' if own else f'{L}_{tag}_{k}'
            s.u.meta.setdefault('grouping_builder', {})[name] = GS.builder_line(res.tail)
            if res.ok and not GS.builder_line(res.tail).startswith('GROUPING-BUILDER done'):
                refuse(f'S-G18 delta build {L} {k} ({tag}): the grouping runner gave no done line')
            need_ok(res, f'S-G18 build_source_catalogs_v3.py {L} {k} ({tag}, delta)', r'REFUS|Error',
                    say=lambda: ctx.log.say(f'{L} {k} ({tag}): delta build FAILED (see {root}/catalogs_{tag}_{k}.log)'))
            mine_c = set(m['appended'])                # every appended row of the hour (each night's, every hour's), and this
            if own and os.path.exists(f'{U}/selected_{k}.csv'):   # night's own rows
                with open(f'{U}/selected_{k}.csv', newline='') as f:
                    mine_c |= {r['cand_id'] for r in csv.DictReader(f)}
            # the night's detections in OMIT cells of om are read by the content test itself over the build's input
            ok, detail, counts = DB.key_content_test(d, f'{B}/selected_{k}.csv', sorted(mine_c), om, vetoed=asm['vetoed'])
            s.u.check(f'delta.content.{name}', ok, value=counts.get('sources'), detail=detail, path=d)
            meta['hours'][L]['keys'][k] = counts
            if own:
                meta.setdefault('keys', {})[k] = counts
            ctx.log.say(f'{L} {k} ({tag}): delta content test {"PASS" if ok else "FAIL"}: {detail}')
            if not ok:
                refuse(f'S-G18 delta build {L} {k} ({tag}): content test failed: {detail}')
            os.remove(f'{d}/{DELTA_STARTED}')
            DB.write_inputs(d, L, k, tag, FL, nights, asm['digest'][k])
            built.append((d, os.path.join(B, DB.SELECTED.format(key=k))))
    if not built:
        raise _record().NoInput(f'night {ctx.night} ({tag}): no delta build owed in any hour or key')
    ctx.log.say(f'delta source catalogs ({tag}) complete: {len(built)} key(s) in '
                f'{len({os.path.dirname(d) for d, _ in built})} hour(s)')
    for d, sel in built:                           # members are rows of the BUILD's selection: a touched identity keeps its
        s.out(d, 'source_catalog', run_dir=U, selection=sel)   # earlier nights' members (not rows of the night's own file)


def st_view(ctx, s, plan):
    """PER-HOUR night pass: the catalog VIEW of every LST hour under the pass's grouping tables, and the pass's index
    (design 2.3a of PER_HOUR_GAP_DESIGNS_20261111.md, stages 1 and 2). For every hour in scope and every build tag the
    state of each key is decided from content; a key whose delta build is owed REFUSES (run the builds of this pass). An hour
    with a delta gets a view root <U>/views/<LST> (delta_build.view_root: every catalog content-tested) unless an earlier
    pass's root of exactly the same states stands; its localizations are the all-nights rows of the names no touched
    identity carries plus the touched names computed on the view (build_localizations.py on a side directory of those
    names). An hour without a delta is viewed as its all-nights directory. The index <U>/hour_views.json lists, per hour, the
    root, the state digest and each key's certificate under the pass's grouping tables: what the pages of a night and the
    cumulative product read."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    U = ctx.U
    loc = ctx.opsc('build_localizations.py')
    plan.append(f'view: for every LST hour of the grouping {ctx.grouping_dir}' + (f' among {ctx.view_hours}' if ctx.view_hours else '')
                + f' and the builds {", ".join(ctx.builds)}: the state of each key (all-nights / delta, each under a certificate '
                  f'of the present grouping table; a build owed REFUSES); an hour with a delta: view root {U}/views/<LST> '
                  f'(catalogs with the rows of touched identities replaced, content-tested; selected rows, window-tie table, '
                  f'detection table, image table of all nights; its own conformance read of the merged window-tie table, '
                  f'standing on the verified reads it merges; the all-nights build\'s reference-tie table), unless an earlier '
                  f'pass\'s root of the same states and inputs stands')
    plan.append(f'localizations of a new view root, per build: P3_LOC_CATS=<catalog glob> P3_LOC_OUT=<root>/_loc/<build>/out '
                f'P3_TENMIN_PERTIE=<root>/pertie/pertie_detections.csv {ctx.py["default"]} {loc} <root>/_loc/<build> (the names of '
                f'touched identities only), merged with the all-nights rows of every other name')
    plan.append(f'index: {U}/{DB.INDEX}')
    if not ctx.grouping_mode.design_b:
        refuse('S-G21 view: a night\'s view needs the design-B grouping (catalog_grouping.MODE)')
    if ctx.dry:
        return
    tables, hours, night_dirs, scope, out_of_scope = _delta_inputs(ctx)
    groupings = _groupings(tables)
    earlier = [x for x in DB.read_indexes(night_dirs, inside=True) if os.path.realpath(x[0]) != os.path.realpath(U)]
    s.code(loc, ctx.opsc('source_localization.py'))
    for st, (table, _sha) in tables.items():
        s.inp(table)
    index = dict(version=1, lst=ctx.lst, night=ctx.night, written=utc(), tags=list(ctx.builds), hours={},
                 tables={st: dict(path=os.path.abspath(tables[st][0]), sha1=g[2], sha256=g[3]) for st, g in groupings.items()},
                 not_viewed=out_of_scope)
    n_root = n_carried = n_all = 0
    for L in scope:
        FL, nights = hours[L]
        own = L == ctx.lst
        states = {}
        for tag in ctx.builds:
            try:
                inp = DB.inputs(FL, nights, SPLIT_KEYS, tag)
            except DB.DeltaRefusal as e:
                refuse(f'S-G21 view ({tag}) of {L}: {e}')
            for k in SPLIT_KEYS:
                if k not in inp:
                    continue
                here = os.path.join(U if own else os.path.join(U, 'other_hours', L), f'source_catalogs_{tag}_{k}')
                st = DB.key_state(L, k, tag, FL, inp[k], [here] + DB.index_candidates(earlier, L, tag, k), groupings[k[0]],
                                  tables[k[0]][0])
                if st['kind'] in ('build', 'no-record'):
                    refuse(f'S-G21 view of {L} {k} ({tag}): {st["why"]} - run this night pass\'s builds first (--stages '
                           f'build,buildv,view)')
                if st['kind'] != 'empty':
                    states[(tag, k)] = st
        digest = DB.state_digest(states)
        entry = dict(all_nights=FL, nights=nights, state_digest=digest,
                     keys={f'{t}_{k}': dict(kind=st['kind'], dir=st.get('dir'), record=st['record'], record_sha1=st['record_sha1'],
                                            digest=st['digest'], appended=st['appended'], certificate=st['certificate'])
                           for (t, k), st in states.items()})
        if not any(st['kind'] == 'delta' for st in states.values()):
            entry.update(kind='all-nights', root=FL, written_here=False)       # certified: the all-nights directory is the view
            n_all += 1
        else:
            tie = _all_nights_tie(ctx, L, FL)
            idg, root = DB.view_inputs_digest(FL, nights, tie), None
            for r in DB.index_roots(earlier, L):               # carried only when it stands and its catalogs pass view_test again
                ok, why = DB.root_carries(r, digest, idg, states, groupings)
                if ok:
                    root = r
                    break
                if DB.root_stands(r, digest):
                    ctx.log.say(f'view of {L}: the earlier root {r} is not carried: {why}')
            if root:
                entry.update(kind='view', root=root, written_here=False)
                n_carried += 1
            else:
                root = os.path.join(U, 'views', L)
                cL = hour_ctx(ctx, L)
                try:
                    rec = DB.view_root(root, L, FL, nights, states, {st: (groupings[st], tables[st][0]) for st in tables},
                                       ctx.builds, SPLIT_KEYS, ctx.arm, tie)
                except DB.DeltaRefusal as e:
                    refuse(f'S-G21 view of {L}: {e}')
                locs = {}
                lenv = _link_env(ctx, root, {st: (tables[st][0], groupings[st][2]) for st in tables}, s)
                partners = {}
                if lenv:
                    from exopipe.phase3.lib.catalog import stokes_link as SL
                    partners = SL.partner_names(lenv[SL.LOC_ENV])
                for tag in ctx.builds:
                    cats = shared('catalog_localize', 'CATS', 'sublst').format(build=tag)
                    try:
                        side, names, n = DB.loc_side(root, tag, cats, partners)
                    except DB.DeltaRefusal as e:
                        refuse(f'S-G21 view of {L} ({tag}): {e}')
                    if n:
                        res = call(ctx, s, loc, [side],
                                   env=cL.env(P3_LEAKVETO_DIR='' if tag == 'noveto' else os.path.join(root, DB.LEAKVETO),
                                              P3_TENMIN_PERTIE=os.path.join(root, DB.PERTIE), P3_LOC_CATS=cats,
                                              P3_LOC_OUT=os.path.join(side, 'out'), **lenv),
                                   log=f'{root}/catalogs_{tag}_loc.log', cwd=side)
                        need_ok(res, f'S-G19 build_localizations.py ({tag}, view of {L})', r'REFUS|Error',
                                say=lambda: ctx.log.say(f'localizations ({tag}) of the view of {L} FAILED (see '
                                                        f'{root}/catalogs_{tag}_loc.log)'))
                        if not os.path.exists(os.path.join(side, 'out', DB.LOC_TABLES[0])):
                            refuse(f'S-G19: {n} survivors row(s) of touched names in the view of {L} ({tag}) but no localizations')
                    try:
                        locs[tag] = dict(names=len(names), survivors_rows=n,
                                         tables=DB.loc_merge(root, tag, names, os.path.join(FL, DB.LOC_DIR.format(tag=tag)),
                                                             os.path.join(side, 'out'), cats))
                    except DB.DeltaRefusal as e:
                        refuse(f'S-G21 view of {L} ({tag}): {e}')
                    lp = os.path.join(root, DB.LOC_DIR.format(tag=tag), DB.LOC_TABLES[0])
                    if glob.glob(f'{root}/{cats}/*_sources_survivors.csv') and not (os.path.exists(lp) and os.path.getsize(lp) > 0):
                        refuse(f'S-G19: the view of {L} holds survivors but no localizations ({tag})')
                DB.finish_root(root, locs)
                for key, c in rec['catalogs'].items():
                    s.u.check(f'view.content.{L}_{key}', True, value=c.get('rows'), detail=c['detail'], path=root)
                ctx.log.say(f'view of {L}: ' + '; '.join(f'{key} {c["kind"]}: {c["detail"]}' for key, c in sorted(rec['catalogs'].items()))
                            + '; localizations ' + ', '.join(f'{t}: {v["names"]} names computed again' for t, v in locs.items()))
                entry.update(kind='view', root=root, written_here=True)
                s.out(root, 'catalog_view', run_dir=U, lst=L)
                n_root += 1
        index['hours'][L] = entry
    DB._dump(os.path.join(U, DB.INDEX), index)
    s.u.check('view.hours', True, value=len(index['hours']),
              detail=f'{n_root} view root(s) written, {n_carried} carried from an earlier pass, {n_all} hour(s) viewed as their '
                     f'all-nights directory; {len(out_of_scope)} hour(s) not viewed ({", ".join(out_of_scope) or "none"})',
              path=os.path.join(U, DB.INDEX))
    s.u.meta['view'] = dict(index=os.path.join(U, DB.INDEX), roots_written=n_root, roots_carried=n_carried, all_nights=n_all,
                            not_viewed=out_of_scope)
    ctx.log.say(f'view: {len(index["hours"])} hour(s): {n_root} view root(s) written, {n_carried} carried, {n_all} all-nights; '
                f'not viewed: {", ".join(out_of_scope) or "none"} -> {U}/{DB.INDEX}')
    s.out(os.path.join(U, DB.INDEX), 'hour_views_index', run_dir=U)


def _link_env(ctx, dest, tables=None, s=None):
    """The cross-Stokes link the localization merges on (design B; lib/catalog/stokes_link.py, R-GREGG-20261124-CROSS-STOKES-
    LINK-TEST-APPROVED): the link of the grouping the build stands on - the present tables of ctx.grouping_dir, or tables
    {S: (path, sha1)} of a view - copied into dest/stokes_link/ (the build's own copy, which the localization reads:
    P3_LOC_LINKS). A missing or stale link REFUSES (S-G19), as do a view's two tables in two grouping directories.
    Production's grouping: {}. Nothing to link - a grouping of one Stokes, or a view standing on one Stokes - is no refusal:
    {}, with a note in the unit's record (s) and the log."""
    if not ctx.grouping_mode.design_b:
        return {}
    from exopipe.phase3.lib.catalog import stokes_link as SL
    out = ctx.grouping_dir
    one = sorted(tables) if tables is not None else sorted(SL.grouped_stokes(out))
    if len(one) < 2:
        msg = (f'cross-Stokes link: {"the view of " + os.path.basename(dest) + " stands" if tables is not None else "the build stands"}'
               f' on Stokes {one} only - nothing to link, the localization is per (Stokes, identity)')
        ctx.log.say(msg)
        if s is not None:
            s.u.note(msg)
        return {}
    if tables is not None:
        dirs = {os.path.dirname(os.path.dirname(os.path.abspath(t[0]))) for t in tables.values()}
        if len(dirs) != 1:
            refuse(f'S-G19 cross-Stokes link: the view stands on grouping tables {sorted(tables)} in {sorted(dirs)} - both '
                   f'Stokes of one grouping are needed')
        out = dirs.pop()
    try:
        return {SL.LOC_ENV: SL.publish(out, dest, None if tables is None else {S: t[1] for S, t in tables.items()})}
    except SL.LinkRefused as e:
        refuse(f'S-G19 {e}')


def _build(ctx, s, plan, tag):
    if ctx.night:                                  # PER-HOUR night pass: the night's delta build
        return _build_delta(ctx, s, plan, tag)
    U = ctx.U
    script, loc, rej = (ctx.opsc('build_source_catalogs_v3.py'), ctx.opsc('build_localizations.py'),
                        ctx.opsc('emit_rejected_record.py'))
    lv = '' if tag == 'noveto' else f'{U}/leakveto'
    cats = shared('catalog_localize', 'CATS', 'sublst').format(build=tag)
    py = ctx.py['default']
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    if ctx.grouping_mode.design_b:      # WAVE2 GROUPING (item F.3): the builder with the 10-minute grouping (production: alone)
        plan.append(f'build ({tag}): for K in {", ".join(SPLIT_KEYS)} with >= 1 selected row: P3_LEAKVETO_DIR={lv!r} {py} '
                    f'{GS.builder_runner()} {script} selected_K.csv source_catalogs_{tag}_K v_deep_images.csv >> '
                    f'catalogs_{tag}_K.log  (design B: the grouping {ctx.grouping_table("<S>")}; repeat rungs '
                    f'{ctx.grouping_mode.rungs}; S-G18 refuses a selected row the grouping does not hold as selected)')
    else:
        plan.append(f'build ({tag}): for K in {", ".join(SPLIT_KEYS)} with >= 1 selected row: P3_LEAKVETO_DIR={lv!r} {py} {script} '
                    f'selected_K.csv source_catalogs_{tag}_K v_deep_images.csv >> catalogs_{tag}_K.log')
    plan.append(f'localizations ({tag}): P3_LOC_CATS={cats!r} P3_LOC_OUT={U}/localizations_{tag} {py} {loc} {U}')
    if tag == 'noveto':
        plan.append(f'rejected-source record: P3_SERVED_CATALOGS={U}/master_catalog.csv {py} {rej} {U} 10min')
    if ctx.dry:
        return
    if tag == 'veto' and not os.path.isdir(lv):
        ctx.log.say('REFUSING buildv: P3_LEAKVETO_DIR unset')
        refuse(f'S-G17: build (veto) needs the leak-veto tables {lv} (run the veto stage)')
    s.code(script, loc, rej, ctx.opsc('source_localization.py'))
    s.inp(f'{U}/v_deep_images.csv', os.path.join(ctx.pt, 'pertie_detections.csv'))
    om = None
    if ctx.grouping_mode.design_b:
        # the deep omission the grouping followed (production's order: decision table, drop, identities), read ONCE for the
        # stage: the one table the latest grouping runs of the Stokes built recorded (S-G28 refuses two); the runner drops the
        # rows of its OMIT cells from the builder input - the grouping holds none of them
        stokes = tuple(sorted({k[0] for k in SPLIT_KEYS if os.path.exists(f'{U}/selected_{k}.csv')
                               and count_lines(f'{U}/selected_{k}.csv') > 1})) or ('I', 'V')
        try:
            om = GS.grouping_omission(ctx.grouping_dir, stokes)
        except GS.StageRefusal as e:
            refuse(f'S-G28 design B: {e}')
        s.inp(*om.files())
        s.u.meta['grouping_omission'] = om.ref()
    built = []
    for k in SPLIT_KEYS:
        n = count_lines(f'{U}/selected_{k}.csv') - 1 if os.path.exists(f'{U}/selected_{k}.csv') else 0
        if n < 1:
            ctx.log.say(f'{k}: no selected rows')
            continue
        d = f'source_catalogs_{tag}_{k}'
        part = f'{U}/detection_record_parts/builder_{tag}_{k}.csv'
        if om is not None:                 # the rows the builder would read: counted AFTER the deep omission
            with open(f'{U}/selected_{k}.csv', newline='') as f:
                try:
                    kept, gone = om.split(list(csv.DictReader(f)), what=f'{U}/selected_{k}.csv')
                except GS._bg().Refused as e:
                    refuse(f'S-G28 build {k} ({tag}): {e}')
            if not kept:
                # nothing to build: no catalog directory (an earlier one goes: it would stand for rows the grouping does not
                # hold), no builder record, no done line; the record part accounts for every selected row (S-G25)
                if os.path.isdir(f'{U}/{d}'):
                    shutil.rmtree(f'{U}/{d}')
                os.makedirs(os.path.dirname(part), exist_ok=True)
                GS._bg().omission_only_part(part, gone, d, om)
                why = (f'{k} ({tag}): all {n} selected rows in OMIT cells of {om.path} (sha256 {om.sha256[:12]}) - not built, '
                       f'no catalog')
                s.u.meta.setdefault('omission_unbuilt', {})[f'{tag}_{k}'] = why
                s.u.note(why)
                ctx.log.say(why)
                continue
            ctx.log.say(f'{k} ({tag}): {n} selected rows, {len(kept)} after the deep omission ({len(gone)} in OMIT cells) '
                        f'-> source catalogs')
        else:
            ctx.log.say(f'{k} ({tag}): {n} selected rows -> source catalogs')
        os.makedirs(f'{U}/{d}', exist_ok=True)
        # P3_DETREC_BUILDER_OUT (sublst_catalogs.sh:367-370, record only): the builder's per-detection outcome for the record
        # stage; no catalog output changes
        os.makedirs(os.path.dirname(part), exist_ok=True)
        if os.path.lexists(part):
            os.remove(part)
        s.inp(f'{U}/selected_{k}.csv')
        if ctx.grouping_mode.design_b:
            # WAVE2 GROUPING (item F.3): the builder in place with the cumulative's grouping (lib/catalog/wraps/builder_grouping.py)
            # - only a table a DONE group-unit record recorded, with the sha1 it has now (review 2026-11-04 F2); the runner
            # refuses a table that changed after this check
            try:
                table, sha = GS.recorded_table(ctx.grouping_dir, k[0])
            except GS.StageRefusal as e:
                refuse(f'S-G18 design B: {e} (`exopipe3 catalog --tier sublst --stages group`, or --sublst-grouping DIR)')
            s.inp(table)
            s.u.meta.setdefault('grouping_tables', {})[k[0]] = dict(path=table, sha1=sha)
            bad = GS.covers(table, f'{U}/selected_{k}.csv', omission=om)
            if bad:
                refuse(f'S-G18 design B: the grouping {table} does not hold selected_{k}.csv as selected ({len(bad)}+ rows, e.g. '
                       f'{bad[:3]}) - group again with this LST (--group-lst-dir {ctx.lst}={U})')
            res = call(ctx, s, GS.builder_runner(), [script, f'selected_{k}.csv', d, 'v_deep_images.csv'],
                       # frozen='record': the all-nights build writes builder_frozen.json, which a night's delta build stands on
                       env=ctx.env(P3_LEAKVETO_DIR=lv, P3_DETREC_BUILDER_OUT=part,
                                   **GS.builder_env(table, '10min', ctx.grouping_mode, sha1=sha, frozen='record',
                                                    omission=om)),
                       log=f'{U}/catalogs_{tag}_{k}.log', cwd=U)
            s.u.meta.setdefault('grouping_builder', {})[f'{tag}_{k}'] = GS.builder_line(res.tail)
            if res.ok and not GS.builder_line(res.tail).startswith('GROUPING-BUILDER done'):
                refuse(f'S-G18 build {k} ({tag}): the grouping runner gave no done line')
        else:
            res = call(ctx, s, script, [f'selected_{k}.csv', d, 'v_deep_images.csv'],
                       env=ctx.env(P3_LEAKVETO_DIR=lv, P3_DETREC_BUILDER_OUT=part),
                       log=f'{U}/catalogs_{tag}_{k}.log', cwd=U)
        need_ok(res, f'S-G18 build_source_catalogs_v3.py {k} ({tag})', r'REFUS|Error',
                say=lambda: ctx.log.say(f'{k} ({tag}): build_source_catalogs_v3 FAILED (see catalogs_{tag}_{k}.log)'))
        built.append(d)
    ctx.log.say(f'source catalogs ({tag}) complete')
    res = call(ctx, s, loc, [U], env=ctx.env(P3_LEAKVETO_DIR=lv, P3_LOC_CATS=cats, P3_LOC_OUT=f'{U}/localizations_{tag}',
                                             **_link_env(ctx, U, s=s)),
               log=f'{U}/catalogs_{tag}_loc.log', cwd=U)
    need_ok(res, f'S-G19 build_localizations.py ({tag})', r'REFUS|Error',
            say=lambda: ctx.log.say(f'localizations ({tag}) FAILED (see catalogs_{tag}_loc.log)'))
    lp = f'{U}/localizations_{tag}/localizations.csv'
    if glob.glob(f'{U}/{cats}/*_sources_survivors.csv') and not (os.path.exists(lp) and os.path.getsize(lp) > 0):
        ctx.log.say(f'REFUSING: survivors exist but no localizations ({tag})')
        refuse(f'S-G19: survivors exist but no localizations ({tag})')
    ctx.log.say(f'localizations ({tag}): {count_lines(lp) - 1} identities -> {U}/localizations_{tag}')
    for d in built:
        s.out(f'{U}/{d}', 'source_catalog', run_dir=U)
    if os.path.exists(lp):
        s.out(lp, 'localization_table', run_dir=U, cats=cats)
    if tag == 'noveto':
        if not (os.path.exists(f'{U}/frame_times.csv') and os.path.getsize(f'{U}/frame_times.csv') > 0):
            ctx.log.say(f'REFUSING: no {U}/frame_times.csv for the rejected-source record')
            refuse(f'S-G20: no {U}/frame_times.csv for the rejected-source record')
        res = call(ctx, s, rej, [U, '10min'], env=ctx.env(P3_LEAKVETO_DIR=lv, P3_SERVED_CATALOGS=f'{U}/master_catalog.csv'),
                   log=ctx.log.path, cwd=U)
        need_ok(res, 'S-G20 emit_rejected_record.py', r'REFUS',
                say=lambda: ctx.log.say('REFUSING: rejected-source record failed (see catalogs.log)'))
        ctx.log.say(f'rejected-source record: {last_line(res.tail, "rejected rows")[:220]}')
        s.out(f'{U}/rejected.csv', 'rejected_record')


def st_build(ctx, s, plan):
    if 'noveto' in ctx.builds:
        return _build(ctx, s, plan, 'noveto')
    plan.append('build (noveto): not selected (--sublst-builds)')
    if not ctx.dry:
        raise _record().NoInput('build noveto not selected (--sublst-builds)')


def st_buildv(ctx, s, plan):
    if 'veto' in ctx.builds:
        return _build(ctx, s, plan, 'veto')
    plan.append('build (veto): not selected (--sublst-builds)')
    if not ctx.dry:
        raise _record().NoInput('build veto not selected (--sublst-builds)')


def complete_parent_runner():
    """Path of the complete-parent verdicts' band-key clamp runner (self-contained: loaded by path in the child)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wraps', 'complete_parent_clamp.py')


def filter_noise(ctx):
    """The noise values the table filter judges by: those this catalog's conformance was judged by, from the record it holds
    (conform_noise_record; one table, one noise value, the refactor chat 2026-12-22). In a rebuild that is the recorded one,
    carried by the conformance (catalog_conform.REBUILD_NOISE_MD5), in a first run the run's own. Returns (record, md5, None);
    (None, None, reason) when the values cannot be stated: no record, not the finished conformance's, another md5 than the
    unit's pin or than the conformance recorded; (None, None, None) with the noise record off (a stand-in module, a ruled key)."""
    if not shared('catalog_conform', 'TABLE_NOISE_RECORD', 'sublst'):
        return None, None, None
    rec = conform_noise_record(ctx.U)
    if not os.path.isfile(rec):
        return None, None, f'no table-noise record {rec}: the noise values this catalog\'s conformance was judged by are unknown'
    why = frozen_records_refusal(ctx.U, ctx.unit, (rec,))[0]
    if why:
        return None, None, why
    m = md5_file(rec)
    pin = shared('catalog_conform', 'REBUILD_NOISE_MD5').get(ctx.unit)
    own = (stage_record(ctx.U, f'{ctx.unit}.conform').get('meta') or {}).get('table_noise_md5')
    for want, what in ((pin, f'the recorded noise values of {ctx.unit} have {pin} (catalog_conform.REBUILD_NOISE_MD5)'),
                       (own, f'its conformance was judged by {own} (its record\'s table_noise_md5)')):
        if want and m != want:
            return None, None, f'{rec} has md5 {m}; {what}'
    return rec, m, None


def st_tablefilter(ctx, s, plan):
    """sublst_catalogs.sh:320-351 (record only): the complete-parent verdicts on the RECORDED tie copy, table_filter.csv, and
    its TABLE-FILTER content test (S-G24). The verdicts and margins run with the conformance's band-key clamp
    (wraps/complete_parent_clamp.py; AMEND-20261222-ELEVATION-CONVENTIONS-A5) and with the noise values of its record
    (filter_noise): both done lines are required and recorded, the noise's with the record and its md5."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    U = ctx.U
    cp, mk = ctx.opsc('tenmin_complete_parent.py'), ctx.opsc('make_table_filter_tenmin.py')
    wrap, kc = complete_parent_runner(), table_key_clamp_env(ctx.c)
    ci = os.path.join(ctx.pt, CI.DIR)
    cpd = os.path.join(U, 'complete_parent', ctx.lst)
    if 'noveto' not in ctx.builds:
        plan.append('tablefilter: no-input (the no-veto build is not selected, --sublst-builds)')
        if not ctx.dry:
            raise _record().NoInput('tablefilter needs the no-veto build (not selected, --sublst-builds)')
        return
    on = bool(shared('catalog_conform', 'TABLE_NOISE_RECORD', 'sublst'))
    plan.append(f'tablefilter: the bright-parent table\'s noise values: '
                + (f'{conform_noise_record(U)}, what this catalog\'s conformance was judged by (mode frozen-lst; its md5 the '
                   f'one of catalog_conform.REBUILD_NOISE_MD5 where that names {ctx.unit}); no record, another md5 or a (LST, '
                   f'band, Stokes) it does not hold = refusal' if on else
                   'the noise record off (a ruled key; a stand-in module): the rows\' own medians, as the module run directly '
                   'takes them (mode passthrough)'))
    plan.append(f'tablefilter: verify {ci}/{CI.SUMS}; P3_TENMIN_PERTIE={ci}/pertie_detections.csv '
                f'{" ".join(f"{k}={v}" for k, v in kc.items())} {ctx.py["default"]} -u {wrap} {cp} {ctx.lst} {U} {cpd}; {ctx.py["default"]} {mk} {U} {U}/complete_parent {U} \'source_catalogs_noveto_*\'; '
                f'TABLE-FILTER test (S-G24)')
    if ctx.dry:
        return
    ctx.log.say(f'CATALOGS {ctx.arm} tablefilter {ctx.lst}')     # this stage's read lines supersede its earlier ones
    if not (glob.glob(f'{U}/source_catalogs_noveto_*/*_sources_survivors.csv')
            and os.path.exists(f'{U}/master_catalog_asrun.csv') and os.path.getsize(f'{U}/master_catalog_asrun.csv') > 0):
        ctx.log.say('REFUSING tablefilter: no conformance input or no no-veto build (run prep and build first)')
        refuse('S-G24: tablefilter needs master_catalog_asrun.csv and the no-veto build\'s survivors')
    why = CI.verify(ci, complete=False)
    if why:
        ctx.log.say(f'REFUSING tablefilter: no verified window-tie copy in {ci} (run conform first)')
        refuse(f'S-G24: {why} (the tie tables the conformance read; run the chain from conform)')
    noise, md5, why = filter_noise(ctx)
    if why:
        ctx.log.say(f'REFUSING tablefilter: {why[:300]}')
        refuse(f'S-G24: {why} (the table filter judges by the noise values of the conformance; run the chain from conform)')
    s.code(wrap, conform_noise_runner(), cp, mk, ctx.opsc('p3s2_conform.py'))
    s.inp(os.path.join(ci, 'pertie_detections.csv'), f'{U}/master_catalog.csv', f'{U}/master_catalog_asrun.csv')
    kn = dict(EXOPIPE3_CONFORM_NOISE_MODE='passthrough')
    if noise:
        s.inp(noise)
        kn = dict(EXOPIPE3_CONFORM_NOISE_MODE='frozen-lst', EXOPIPE3_CONFORM_NOISE_RECORD=noise, EXOPIPE3_CONFORM_NOISE_MD5=md5)
    env = ctx.env(P3_TENMIN_PERTIE=os.path.join(ci, 'pertie_detections.csv'), **kc, **kn)   # its refusals (S-G5, S-G7) before any change
    if os.path.lexists(os.path.join(U, 'complete_parent')):
        shutil.rmtree(os.path.join(U, 'complete_parent'))
    res = call(ctx, s, wrap, [cp, ctx.lst, U, cpd], env=env, log=ctx.log.path, cwd=U)
    need_ok(res, 'S-G24 tenmin_complete_parent.py', r'REFUS',
            say=lambda: ctx.log.say('REFUSING: complete-parent verdicts failed (see catalogs.log)'))
    kd = last_line(res.tail, r'^COMPLETE-PARENT-CLAMP done')
    if not kd:
        ctx.log.say('REFUSING: complete-parent verdicts: no COMPLETE-PARENT-CLAMP done line')
        refuse('S-G24: the complete-parent runner ended with no COMPLETE-PARENT-CLAMP done line - the band-key clamp is not '
               'proven applied (AMEND-20261222-ELEVATION-CONVENTIONS-A5)')
    nd = last_line(res.tail, r'^COMPLETE-PARENT-NOISE done')
    if (f'read frozen from {noise} (md5 {md5}; ' if noise else 'mode passthrough; ') not in nd:
        ctx.log.say('REFUSING: complete-parent verdicts: no COMPLETE-PARENT-NOISE done line of the stated noise values')
        want = f'mode frozen-lst, the noise values of {noise} (md5 {md5})' if noise else 'mode passthrough, the rows\' own medians'
        refuse(f'S-G24: the complete-parent runner does not state the noise values it was given ({want}): {nd[:300] or "no done line"}')
    for x in (kd, nd):
        ctx.log.say(x)
        s.u.note(x)
    s.u.meta['table_key_clamp'] = kd
    s.u.meta['table_noise'] = nd
    if noise:
        s.u.meta['table_noise_frozen_from'] = noise
        s.u.meta['table_noise_md5'] = md5
    res = call(ctx, s, mk, [U, os.path.join(U, 'complete_parent'), U, 'source_catalogs_noveto_*'], env=ctx.env(),
               log=ctx.log.path, cwd=U)
    need_ok(res, 'S-G24 make_table_filter_tenmin.py', r'REFUS',
            say=lambda: ctx.log.say('REFUSING: table_filter.csv failed (see catalogs.log)'))
    from exopipe.phase3.lib.catalog import tests_sublst as TS
    ok, rm, line = TS.table_filter_rows(f'{U}/table_filter.csv')
    line = f'TABLE-FILTER {"PASS" if ok else "FAIL"}: {line}'
    ctx.log.raw(line)
    ctx.log.say(line[:400])
    if not ok:
        refuse(f'S-G24: {line}')
    s.out(f'{U}/table_filter.csv', 'table_filter')
    for n in ('table_inputs.csv',):
        if os.path.exists(f'{U}/{n}'):
            s.out(f'{U}/{n}', 'csv_table')
    for n in ('cells.csv', 'complete_parent_rows.csv'):
        s.out(os.path.join(cpd, n), 'csv_table')


def st_record(ctx, s, plan):
    """sublst_catalogs.sh:353-358 (record only): the per-detection record and its own content tests (S-G25)."""
    U = ctx.U
    script = ctx.opsc('tenmin_detection_record.py')
    if not {'veto', 'noveto'} <= set(ctx.builds):       # the record reads both builders' parts (tenmin_detection_record.py:150)
        plan.append('record: no-input (it needs both builds; --sublst-builds selects only ' + ', '.join(ctx.builds) + ')')
        if not ctx.dry:
            raise _record().NoInput('record needs both builds (--sublst-builds selects only ' + ', '.join(ctx.builds) + ')')
        return
    plan.append(f'record: {ctx.py["default"]} {script} {U}   >> catalogs.log (DETECTION-RECORD-10MIN; its content tests refuse)')
    if ctx.dry:
        return
    s.code(script)
    s.inp(f'{U}/master_catalog.csv', f'{U}/catalogs.log')
    res = call(ctx, s, script, [U], env=ctx.env(), log=ctx.log.path, cwd=U)
    line = last_line(res.tail, r'^DETECTION-RECORD-10MIN')
    ctx.log.say(line[:400])
    s.u.check('S-G25.DETECTION-RECORD-10MIN', res.ok, value=res.rc, detail=line, cls='detection_record',
              path=f'{U}/detection_record_10min_summary.json')
    if not res.ok:
        ctx.log.say('REFUSING: the per-detection record failed its content tests (detection_record_10min_summary.json)')
        refuse(f'S-G25: {line or "tenmin_detection_record.py exit %d" % res.rc}')
    s.out(f'{U}/detection_record_10min_summary.json', 'detection_record')
    s.out(f'{U}/detection_record_10min_columns.csv', 'csv_table')


def record_copy(U, cmp_catalog):
    """sublst_catalog_chain.sh:50-57 (2026-10-18): the per-detection record and the complete-parent verdicts behind
    table_filter.csv to the comparison dir, and table_filter.csv there byte for byte (it went with the *.csv); a failure
    raises OSError (production: REFUSING, 'the per-detection record / table_filter.csv were not copied')."""
    cpd = os.path.join(cmp_catalog, 'complete_parent')
    os.makedirs(cpd, exist_ok=True)
    for n in ('detection_record_10min.csv.gz', 'detection_record_10min_summary.json'):
        shutil.copy2(os.path.join(U, n), cmp_catalog)
    src = glob.glob(os.path.join(U, 'complete_parent', '*', 'provenance.json'))
    if len(src) != 1:
        raise OSError(f'{len(src)} complete_parent/<LST>/provenance.json in {U} (one expected)')
    for n in ('cells.csv', 'complete_parent_rows.csv', 'provenance.json'):
        shutil.copy2(os.path.join(os.path.dirname(src[0]), n), cpd)
    if not files_equal(os.path.join(U, 'table_filter.csv'), os.path.join(cmp_catalog, 'table_filter.csv')):
        raise OSError(f'{cmp_catalog}/table_filter.csv differs from {U}/table_filter.csv')


def compare_copy(U, cmp_catalog, record=True):
    """sublst_catalog_chain.sh:44-52: the small products to the comparison dir (cp -p; errors ignored as production), then
    the window-tie tables whole (rm -rf + cp -rp; the caller compares pertie_detections.csv byte for byte). ``record``
    False (a run with one build, --sublst-builds: no per-detection record was made): record_copy is left out."""
    os.makedirs(cmp_catalog, exist_ok=True)
    done = []
    for p in sorted(glob.glob(f'{U}/*.csv')) + sorted(glob.glob(f'{U}/catalogs*.log')) + [f'{U}/rejected_index.npz']:
        try:
            shutil.copy2(p, cmp_catalog)
            done.append(p)
        except OSError:
            pass
    if record:
        record_copy(U, cmp_catalog)
        done.append(f'{U}/detection_record_10min.csv.gz')
    for p in sorted(glob.glob(f'{U}/source_catalogs_*')) + [f'{U}/leakveto'] + sorted(glob.glob(f'{U}/localizations_*')):
        if os.path.isdir(p):
            try:
                shutil.copytree(p, os.path.join(cmp_catalog, os.path.basename(p)), copy_function=shutil.copy2,
                                dirs_exist_ok=True, symlinks=True)
                done.append(p)
            except (OSError, shutil.Error):
                pass
    dst = os.path.join(cmp_catalog, 'pertie')
    if os.path.lexists(dst):
        shutil.rmtree(dst)
    shutil.copytree(f'{U}/pertie', dst, copy_function=shutil.copy2, symlinks=True)
    done.append(f'{U}/pertie')
    return done


def files_equal(a, b):
    try:
        return os.path.getsize(a) == os.path.getsize(b) and sha1_file(a) == sha1_file(b)
    except OSError:
        return False


def st_test(ctx, s, plan):
    U, c = ctx.U, ctx.c
    pert, af = ctx.opsc('sublst_pertie.py'), ctx.opsc('astrom_frame.py')
    t_args = ['test', U, '--pixels', str(c.PERTIE_TEST_PIXELS), '--lightcurves', str(c.PERTIE_TEST_LIGHTCURVES)]
    a_args = ['test', str(c.ASTROM_FRAME_TEST_SCREENS)]
    pd = os.path.join(ctx.pt, 'pertie_detections.csv')
    wrap = pertie_clamp_runner()            # T2 re-derives the fallback key: the same clamp as measure (AMEND-...-A4)
    plan.append(f'PERTIE-TEST: P3_TENMIN_PERTIE={pd} P3S2_ROOTS_CSV={ctx.roots_csv} {ctx.py["flow"]} {wrap} {pert} '
                + ' '.join(t_args))
    plan.append(f'ASTROM-FRAME-TEST: {ctx.py["default"]} {af} ' + ' '.join(a_args))
    both = {'veto', 'noveto'} <= set(ctx.builds)       # one build: no per-detection record to copy (st_record)
    plan.append(f'copy the small products to {ctx.cmp_catalog}; pertie_detections.csv byte-identical there (S-G22)'
                + ('' if both else '; no per-detection record (one build, --sublst-builds)'))
    if ctx.dry:
        return
    s.code(wrap, pert, af)
    s.inp(pd)
    res = call(ctx, s, wrap, [pert] + t_args, 'flow',
               env=ctx.chain_env(P3_TENMIN_PERTIE=pd, P3S2_ROOTS_CSV=ctx.roots_csv, **pertie_clamp_env(c)),
               log=ctx.chain_log, cwd=U)
    line = last_line(res.tail, r'^PERTIE-TEST')
    s.u.check('S-G21.PERTIE-TEST', res.ok, value=res.rc, detail=line, cls='window_tie', path=pd)
    if not res.ok:
        ctx.chainlog.say(f'REFUSING: {line}')
        refuse(f'S-G21: {line or "PERTIE-TEST exit %d" % res.rc}')
    ctx.chainlog.say(line)
    res = call(ctx, s, af, a_args, 'default', env=ctx.chain_env(), log=ctx.chain_log, cwd=U)
    line = last_line(res.tail, r'^ASTROM-FRAME-TEST')
    s.u.check('S-G21.ASTROM-FRAME-TEST', res.ok, value=res.rc, detail=line)
    if not res.ok:
        ctx.chainlog.say(f'REFUSING: {line}')
        refuse(f'S-G21: {line or "ASTROM-FRAME-TEST exit %d" % res.rc}')
    ctx.chainlog.say(line)
    try:
        compare_copy(U, ctx.cmp_catalog, record=both)
    except (OSError, shutil.Error) as e:
        ctx.chainlog.say(f'REFUSING: the window-tie tables ({ctx.pt}), the per-detection record or table_filter.csv were not '
                         f'copied to the comparison dir')
        refuse(f'S-G22: the window-tie tables, the per-detection record or table_filter.csv were not copied to '
               f'{ctx.cmp_catalog} ({e})')
    b = os.path.join(ctx.cmp_catalog, 'pertie', 'pertie_detections.csv')
    if not files_equal(pd, b):
        ctx.chainlog.say(f'REFUSING: the window-tie tables ({ctx.pt}) were not copied to the comparison dir')
        refuse(f'S-G22: {b} differs from {pd}')
    s.out(ctx.cmp_catalog, 'compare_copy', source=U)


def st_compare(ctx, s, plan):
    script = ctx.opsc('sublst_compare_19h.py')
    old = os.path.join(ctx.compare_root, 'old')
    if not ctx.c.RUN_COMPARE:
        plan.append('compare: off (catalog_sublst.RUN_COMPARE)')
        if not ctx.dry:
            raise _record().NoInput('compare off (catalog_sublst.RUN_COMPARE = False)')
        return
    for lv in ('selected', 'noveto', 'veto'):
        plan.append(f'compare {lv} (non-gating): {ctx.py["default"]} {script} {old} {ctx.U} {ctx.tree} {ctx.cmp_new} {lv}')
    if ctx.dry:
        return
    s.code(script)
    wrote = []
    for lv in ('selected', 'noveto', 'veto'):
        res = call(ctx, s, script, [old, ctx.U, ctx.tree, ctx.cmp_new, lv], env=ctx.chain_env(), log=ctx.chain_log,
                   cwd=ctx.U)
        p = os.path.join(ctx.cmp_new, f'summary_{lv}.csv')
        if not res.ok:
            ctx.chainlog.say(f'compare {lv} failed')
            s.u.meta.setdefault('fallbacks', []).append(f'compare {lv} failed rc {res.rc} (logged only, B-24/B-30)')
        elif os.path.exists(p):
            wrote.append(p)
    for p in wrote:
        s.out(p, 'csv_table')
    if not wrote:
        raise _record().NoInput('no comparison summary written (every level failed; non-gating)')


def _slice_used_gb():
    for f in ('/sys/fs/cgroup/memory/user.slice/memory.usage_in_bytes', '/sys/fs/cgroup/user.slice/memory.current'):
        try:
            return int(int(open(f).read()) / 1e9)
        except (OSError, ValueError):
            continue
    return None


def st_reftie(ctx, s, plan):
    c = ctx.c
    script = ctx.opsc('sublst_tie.py')
    tdir = os.path.join(ctx.cmp_new, 'tie')
    work = ['--work', os.path.join(ctx.scratch, 'sublst_tie_work')] if ctx.scratch else []
    a = [ctx.U, ctx.lst, tdir] + work
    if not c.RUN_REFTIE:
        plan.append('reftie: off (catalog_sublst.RUN_REFTIE)')
        if not ctx.dry:
            raise _record().NoInput('reftie off (catalog_sublst.RUN_REFTIE = False)')
        return
    plan.append(f'reference tie: P3_REFASTRO_SHARDS={c.REFTIE_SHARDS} {ctx.py["py36"]} {script} ' + ' '.join(a)
                + f' > {tdir}/tie.log (starts while /user.slice < {c.REFTIE_MEMCAP_GB} GB)')
    if ctx.dry:
        return
    used = _slice_used_gb()
    if used is not None and used >= c.REFTIE_MEMCAP_GB:
        refuse(f'reftie: /user.slice holds {used} GB >= catalog_sublst.REFTIE_MEMCAP_GB {c.REFTIE_MEMCAP_GB} '
               f'(sublst_resume_from_tie.sh waits; the runner admission that replaces the wait is pending, K7)')
    s.code(script)
    os.makedirs(tdir, exist_ok=True)
    tl = os.path.join(tdir, 'tie.log')
    if os.path.exists(tl):
        os.replace(tl, f'{tl}.failed_{utc("%Y%m%dT%H%M%S")}')
    res = call(ctx, s, script, a, 'py36', env=ctx.chain_env(P3_REFASTRO_SHARDS=c.REFTIE_SHARDS), log=tl, cwd=ctx.U)
    need_ok(res, 'reftie: sublst_tie.py')
    s.u.note('7 tie: ' + last_line(res.tail, r'^registration'))
    s.out(os.path.join(tdir, 'tie_members.csv'), 'csv_table')


FUNCS = {'preflight': st_preflight, 'merge': st_merge, 'tier-rules': st_tier_rules, 'tie-pulsars': st_tie_pulsars,
         'conform': st_conform, 'fitpos': st_fitpos, 'select': st_select, 'tie': st_tie, 'veto': st_veto,
         'build': st_build, 'buildv': st_buildv, 'tablefilter': st_tablefilter, 'record': st_record, 'view': st_view,
         'test': st_test, 'compare': st_compare, 'reftie': st_reftie}


# =====================================================================================================================
# interface for steps/catalog.py
# =====================================================================================================================

def add_arguments(p):
    """Tier-unique flags (prefixed --sublst-)."""
    g = p        # the dispatcher passes its 'tier sublst' argument group (item kind lst: ONE LST per invocation, --lsts 05h)
    g.add_argument('--sublst-arm', choices=('A', 'B', 'BI'), default=None,
                   help='search arm (default catalog_sublst.ARM = B, the served arm; A/BI are comparison arms)')
    g.add_argument('--sublst-builds', default=None, metavar='LIST',
                   help='catalogue builds, comma list of noveto,veto (default catalog_sublst.BUILDS; only noveto is served, '
                        'B-24 open)')
    g.add_argument('--sublst-night', default=None, metavar='YYYY-MM-DD',
                   help='per-hour night pass: the stages preflight to veto on ONE night\'s rows of the LST, read through a '
                        'night view of the search jobs; needs --sublst-frozen-from and an --out of its own')
    g.add_argument('--sublst-frozen-from', default=None, metavar='DIR',
                   help='with --sublst-night: the LST-wide catalog directory of the same LST and arm, whose '
                        'conform_table_noise.csv (the frozen bright-parent table noise) and conform_pulsar_evidence.csv '
                        '(the other nights\' detections near ATNF pulsars) judge the night; the conformance refuses '
                        'without either, and unless that directory\'s own conformance record is done and lists both '
                        'files as they are now')
    g.add_argument('--sublst-noise-from', default=None, metavar='DIR',
                   help='an all-nights rebuild (no --sublst-night): a catalog directory of the same LST and arm whose recorded '
                        'noise values (conform_table_noise.csv, of the md5 catalog_conform.REBUILD_NOISE_MD5 states) judge '
                        'every row at the bright-parent table; required with the conformance for every unit that key names, '
                        'and a (LST, band, Stokes) the record does not hold refuses: nothing is recomputed')
    g.add_argument('--sublst-view-hours', default=None, metavar='LIST',
                   help='with --sublst-night: the LST hours whose delta builds and views the pass makes, comma list holding '
                        'the night\'s own hour (default: every hour of the grouping; an hour left out is listed in the '
                        'index as not viewed and is never certified)')
    g.add_argument('--sublst-grouping', default=None, metavar='DIR',
                   help='item F.3, design B: the 10-minute grouping the builds read (grouping_<S>/detections.csv of `catalog '
                        '--tier sublst --stages group`; default catalog_grouping.SUBLST_DIR)')


def run(args, run):
    """Run the selected stages of one LST, in order; the first stage that does not end done stops the chain (D10)."""
    ctx = Ctx(args, run)
    chain = NIGHT_STAGES if ctx.night else STAGES          # a night pass has its own chain (its last stage, view, is its own)
    if ctx.night:
        named = [x.strip() for x in str(arg(args, 'stages') or '').split(',') if x.strip()]
        named += [v for v in (arg(args, 'from_stage', 'stage_from', 'from_'), arg(args, 'until_stage', 'stage_until', 'until')) if v]
        notn = [x for x in named if x in STAGES and x not in NIGHT_STAGES]
        if notn:
            raise SystemExit(f'error: --sublst-night offers the stages {", ".join(NIGHT_STAGES)}; not {", ".join(notn)} '
                             f'(a night\'s builds are delta builds, named with --stages after the grouping\'s incremental run; '
                             f'the tests and the comparison are LST-wide)')
    sel = select_stages(args, chain)
    if ctx.night and not (arg(args, 'stages') or arg(args, 'until_stage', 'stage_until', 'until')):
        sel = [x for x in sel if x in NIGHT_DEFAULT]        # a night pass ends at the leak veto by default
        if not sel:
            raise SystemExit(f'error: --sublst-night: no stage selected (stages {", ".join(NIGHT_STAGES)})')
    first = chain.index(sel[0])
    where = ('production' if ctx.prod else ('night pass' if ctx.night else 'non-production') + '; side files under '
             + os.path.join(ctx.U, '_side'))
    print(f'catalog --tier sublst {ctx.unit}: U={ctx.U} ({where}); label {ctx.label}; tree {ctx.tree}; code {ctx.ops}, '
          f'{ctx.clv}; stages {",".join(sel)}'
          + (f'; NIGHT PASS {ctx.night}, frozen statistics from {ctx.frozen_from}' if ctx.night else ''), file=sys.stderr)
    if ctx.dry:
        for name in sel:
            plan = []
            FUNCS[name](ctx, Stage(ctx, name, DryUnit()), plan)
            print(f'[{ctx.unit}.{name}]')
            for ln in plan:
                print(f'  {ln}')
        if first > 0:
            prev = f'{ctx.unit}.{chain[first - 1]}'
            r = stage_record(ctx.U, prev)
            print(f'  --from {sel[0]}: needs the record {prev} done (now: {"missing" if r is None else r.get("status")}) '
                  f'and its outputs unchanged')
        return 0
    # before any write of the run (check_from may restore outputs): the ops files a production pass writes, the
    # switch's all-nights rebuild only from an absent directory, and the noise values a rebuild is judged by
    why = (chain_log_refusal(ctx) or pcheck_refusal(ctx, sel) or allnights_out_refusal(ctx)
           or noise_source_refusal(ctx, sel))
    if why:
        with run.unit(f'{ctx.unit}.{sel[0]}', tier=TIER, lst=ctx.lst, arm=ctx.arm, stage=sel[0],
                      **night_meta(ctx)) as u:
            u.refuse(why)
        return None
    env_leaks(LEAKY_ENV)
    restored = check_from(ctx.U, ctx.unit, chain, first, ctx.recdir, IN_PLACE) if first > 0 else []
    lock = None
    if any(st in HEAVY for st in sel):
        why = heavy_lock_refusal(ctx.lock)
        if why:
            with run.unit(f'{ctx.unit}.{sel[0]}', tier=TIER, lst=ctx.lst, arm=ctx.arm, stage=sel[0],
                          **night_meta(ctx)) as u:
                u.refuse(why)
            return None
        lock = heavy_lock(ctx.lock)
        ok, line = mem_gate(ctx.ops, ctx.c.CHAIN_MEM_GB, ctx.c.CHAIN_MEM_WAIT_S, f'catalogue chain {ctx.sfx}', ctx.chain_log)
        if not ok:
            ctx.chainlog.say('REFUSING: no memory headroom (see MEM-GATE)')
            lock.close()
            with run.unit(f'{ctx.unit}.{sel[0]}', tier=TIER, lst=ctx.lst, arm=ctx.arm, stage=sel[0], **night_meta(ctx)) as u:
                u.refuse(f'S-G3 memory: {line or "node_mem_gate.sh refused"}')
            return None
    ctx.chainlog.say(f'CHAIN-START arm {ctx.arm} lst {ctx.lst} (exopipe3 catalog --tier sublst; stages {",".join(sel)})')
    try:
        for name in sel:
            with run.unit(f'{ctx.unit}.{name}', tier=TIER, lst=ctx.lst, arm=ctx.arm, stage=name, **night_meta(ctx)) as u:
                st = Stage(ctx, name, u)
                i_ = chain.index(name)
                if name != sel[0] and chain[i_ - 1] not in sel:
                    # review 2026-10-13: a gap in --stages (e.g. conform,select without fitpos) is checked like a --from:
                    # the skipped stage's record must be done and current, else this stage would read outputs no record
                    # vouches for (DESIGN 11.5)
                    restored = check_from(ctx.U, ctx.unit, chain, i_, ctx.recdir, IN_PLACE)
                for n_ in restored:
                    u.note(n_)
                restored = []
                plan = []
                try:
                    FUNCS[name](ctx, st, plan)
                finally:
                    u.meta['plan'] = plan
                    st.close()
            if ctx.night and name == 'merge' and u.status == 'no-input':
                ctx.chainlog.say(f'CHAIN-END arm {ctx.arm} night {ctx.night}: {u.reason}')
                break
            if u.status != 'done' and not (u.status == 'no-input' and name in OPTIONAL):
                ctx.chainlog.say(f'REFUSING: {name} {u.status}: {u.reason}')
                break
        else:
            ctx.chainlog.say(f'CHAIN-END arm {ctx.arm}')
    finally:
        if lock is not None:
            lock.close()
    return None


if __name__ == '__main__':          # child entry points run through core/legacy.run (stdlib + in-place modules only)
    try:                            # run by path, exopipe/__init__.py does not run: astropy's FITS reads never memory-map
        from astropy.io import fits as _fits_nommap   # (window_times; R-GREGG-20261117-NO-MMAP-OF-LUSTRE-FILES-READ-OR-WRITE)
        _fits_nommap.conf.use_memmap = False
    except ImportError:             # an interpreter without astropy reads no FITS file here
        pass
    if len(sys.argv) >= 4 and sys.argv[1] == 'pcheck':
        sys.exit(pcheck_main(sys.argv[2], sys.argv[3]))
    sys.exit('usage: tier_sublst.py pcheck LST OPS_ROOT')
