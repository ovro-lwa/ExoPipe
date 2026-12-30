"""The production catalogue builder (exopipe_ops build_source_catalogs_v3.py) IN PLACE, with its GROUPING and its MULTIPLICITY
decisions taken from the catalog step's grouping (refactor item F.3; lib/catalog/grouping_stage.py). Design B, ruled 2026-10-26
(R-GREGG-20261026-GROUPING-DESIGN-B-APPROVED-IDENTITY-097-MULTIPLES-085-DEEPV-IDENTITY-ONLY-PREVIEW-THEN-REFACTOR), and ONE
multiples rule on every tier, 2026-10-27 (R-GREGG-20261027-HUB-BOTH-LISTENERS-MULTIPLES-CHAIN-FORCED-EVERY-TIER).

    python builder_grouping.py <builder .py> <selected_K.csv> <out dir> <images csv>      (env EXOPIPE3_GROUPING_*)

SELF-CONTAINED (stdlib only): the child's `exopipe` package can be production's (the builder puts /lustre/gh/main/exopipe first on
sys.path), so this file imports nothing from the branch. It reads the builder's source, applies the PATCHES below - each one
exact text that must occur EXACTLY ONCE (else REFUSING: production changed the builder; re-port) and STRUCTURE (the census of
the names the patches replace: a new use of one would bypass the grouping) - and runs the patched source as the builder's own
__main__ (its file name, its directory first on sys.path, its argv), so every other line of production's builder runs
unchanged: positions, errors, cross-matches, E statistics, promotion rungs, repeat significance, PB fluxes, ranks, review
directories, unique names, the files and their columns.

WHAT THE PATCHES CHANGE (EXOPIPE3_GROUPING_MODE=design-b; the hook object __GROUPING__ = Hook below):
  P1 association     the builder's per-band union-find (assoc_groups) -> the (identity, band) groups of the grouping, in the
                     builder's order (groups by first member, members in input order)
  P2 sigma-stack     the singleton gate's exemption "two or more (LST, date) instants" -> the member of a MULTIPLE (its
                     multiples-level group holds MULTIPLE_MIN windows, on the deep tier (LST hour, night) cells): the one rule
  P3, P4 names       source_id (and the members file's) -> the identity's display name (unique per Stokes: one page per
                     identity; a 10-minute identity's rows of several LSTs share it, and the cumulative joins them by name)
  P5 multi-integration -> the one rule's flag (multi_integration = the multiple flag; the instant / cell / span attributes of
                     the whole multiples group, production's _multi_integration on its detections) + SOURCE_COLS: the stable
                     identity ID, the multiples-level group's ID, name, multiplicity, identities (the multiples link)
  P6-P8 repeat rungs RPT, REP, XREP promote only a member of a multiple (EXOPIPE3_GROUPING_RUNGS 'multiples-level'; 'production':
                     unchanged) - the multiples level decides repeats
  P9 identity merge  the cross-band union-find -> the grouping's identity (identity_id = its display name, identity_bands = its
                     bands in this build)
  P10 7-8 sigma gate for unpromoted singles: a member of a multiple skips it
  P11 the 7-sigma floor: a member of a multiple survives it
  P12 columns        COLS += SOURCE_COLS (every catalogue file the builder writes)
EXOPIPE3_GROUPING_MODE=passthrough: every hook returns production's own value (the original call / condition), so the patched
builder must write byte-identical files - the check that the patching and the __main__ harness change nothing else.
A detection of the builder's input that the grouping table does not hold, or holds with another fingerprint (band, LST,
date, catalogue ra / dec / S/N), REFUSES (a stale grouping: group again). Machine line: 'GROUPING-BUILDER ...' (stdout).
PINS (review 2026-11-04): the builder's PATH-NORMALIZED sha1 (a frozen tree's own root replaced by /lustre/gh/main, the
frozen-code rewrite undone) must be one of EXOPIPE3_GROUPING_BUILDER_SHA1 (config catalog_grouping.BUILDER_SHA1: the builders
the patches were written and checked for) - any other builder REFUSES until the patches are re-ported (F7: a new multiplicity-
dependent decision elsewhere in the file would otherwise run unpatched); with EXOPIPE3_GROUPING_TABLE_SHA1 set, the grouping
table read must have that sha1 (the stage checked the table's record; a regroup in between REFUSES - F2). The table is read
once: its sha1 and its rows come from the same bytes. With EXOPIPE3_GROUPING_PROVENANCE=1 the runner writes
grouping_table.json into the builder's output directory (the table's path and sha1, the builder's sha1) - what the
cumulative build checks (one grouping table for every LST build).

DEEP OMISSION (the 10-minute tier; production's order, sublst_cumulative.sh:99-107: the decision table, then the merge's drop of
its OMIT (LST, band, night, Stokes) rows, then the identities, whose test M1, sublst_master_identity.py:19, requires the
grouping to hold exactly the detections the drop leaves): the 10-minute grouping holds no detection of an OMIT cell, so a
10-minute build under design B DROPS those rows from its input before the builder reads them, instead of refusing them as
detections the grouping lacks. EXOPIPE3_GROUPING_OMISSION names the decision table the grouping run recorded (the 10-minute
omit stage's deep_omission.csv; grouping_stage.recorded_omission), EXOPIPE3_GROUPING_OMISSION_SHA256 its sha256 and
EXOPIPE3_GROUPING_OMISSION_CELLS_SHA256 the sha256 of its coverage record deep_omission_cells.csv (Omission: every (LST, band,
night, Stokes) cell the table decides - the cells of the detections it was computed on and the cells of its decision rows).
Each file is read once (sha256 and content from the same bytes); another sha256, a missing or unreadable file, a coverage
record of another table or whose verdicts differ from the table's, and a 10-minute design-B build without them REFUSE - the
build never falls back to "no omission". A row is in an OMIT cell exactly as production's drop decides it
(sublst_deep_omission_drop.omitted: LST, night and band from the cand_id, Stokes from the row, else the cand_id's first letter);
a cand_id that does not name its cell, and a row of a cell the coverage record does not hold (a night newer than the table, or
detections other than the table's), REFUSE - fail closed, never kept. The rows kept are written to <input
directory>/builder_inputs/<output directory name>.csv (an earlier copy removed first) and the builder reads that file; a key
whose every row is dropped REFUSES here (the stage builds nothing for it and writes its record part, omission_only_part); the
removal tables the records read stay those of the input's own directory. Recorded: grouping_table.json, builder_frozen.json
(with the file the builder read and its sha256) and builder_delta.json name the table and its coverage record (path, sha256)
and the detections dropped; a delta build REFUSES a frozen record made under another table. The per-detection record's part
(P3_DETREC_BUILDER_OUT) gets one row per dropped detection with builder_outcome OMIT_OUTCOME, so the record still accounts for
every selected detection (S-G25).

BELOW-FLOOR LIST (Gregg 2026-12-19, R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED: the exact elevation
holds for served rows in every tier). A table can carry a third file, deep_omission_floor.csv (floor_path; written by the omit
stage, deep_omission.floor_list): the detections of the catalog directories the grouping takes in as they are whose exact
elevation is below the floor. Omission.omitted drops a listed detection as it drops one of an OMIT cell - by its cand_id, so
from the same places: the grouping, the builds, the merge (builder_outcome FLOOR_OUTCOME). The coverage record names the list's
sha256 on every row (column floor_sha256): a list that is missing, changed, or not named REFUSES. A coverage record without the
column has no list. The same list holds the detections of the windows that lie outside the Sun limits as a whole (Gregg
2026-12-27, R-GREGG-20261227-MINUS-12-MINUS-18-ALSO-REMOVES-RESULTS-ALREADY-FOUND-IN-TWILIGHT; one partly outside stays), with
the words of exopipe/common/sun_limits.py in the column 'sun' (builder_outcome SUN_OUTCOME); that column is empty for the others.

FROZEN STATISTICS (EXOPIPE3_FROZEN_MODE; the per-hour 10-minute catalog build: Gregg 2026-11-13, fix ledger
R-GREGG-20261113-SPEEDUP-CHECKIN-TEN-ANSWERS answer 3, "the builder runs only on the sources the new night touches, with its
statistics frozen from the last all-nights build, and writes a delta rather than a whole new catalog"; arrival order:
R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)). Design B only.
  unset        nothing below happens: the runner is the one it was.
  record       the all-nights build. No patch is added and no output changes; after the builder ran, the runner writes
               builder_frozen.json into the output directory from the builder's own namespace: the band systematics (SYS_AS), the
               footprint areas and sample densities with what they were computed from (the LSTs, each Master image's path, size
               and modification time, the beams, the cross-match list, the selection module), every source before the 7-8 sigma
               gate (band, best S/N, best detection, first
               matched sample, name), every input detection that passed the leak veto with the grouping it was built under (its
               identity and a digest of its multiples-level group), the detections the leak veto removed, and the sha1 of each input.
  delta        one LST hour's sources that differ from the all-nights build. The input is the all-nights build's own selected
               rows plus the selected rows of the nights appended since; the grouping table is the present one. A source is built
               only for a TOUCHED identity: one that holds a detection the all-nights build did not have, or whose identity or
               multiples-level group is not the one recorded. Every quantity the builder takes from the whole population is, for
               each touched source, the all-nights build's value plus the source's own detections, never another appended
               night's (FROZEN_PATCHES F1 to F9 below), so the same member detections give the same row whichever night arrived
               first. RULING (1) ("no for earlier verdicts (a detection removed by a gate stays removed until the periodic
               audit pass)"): every input detection the all-nights build did not serve, for whatever reason (the record's
               builder_removed: the sigma-stack singleton gate, the 7-sigma floor, the 7-8 sigma size / axis gate, a band not
               built), and every one an earlier per-hour delta build did not serve (EXOPIPE3_FROZEN_HELD, its builder_delta.json
               builder_removed), stays out of a TOUCHED identity's members (F12): it keeps its identity link and still counts
               toward the identity's multiples-level group (the grouping runs before the builder: a source seen again becomes a
               repeat, design ROW64 5.2), and the delta record names it (held: band, date, the gate, where it was removed); an
               untouched identity is judged exactly as before. An identity that is what the newest earlier per-hour delta
               built (the same detections in the same multiples-level groups: no later night saw it) is judged as that delta
               judged it, on the detections that delta read, so its rows stand. A held detection a delta build would serve
               REFUSES. The
               builder's gate inputs are pinned (the record's `pins`: the sigma-stack threshold, the floor, the 7-8 sigma gate,
               the elevation floor, the size rule and its envelope md5, the sha1 of the builder's gate modules); a delta build
               under other ones REFUSES. The footprint areas and the sample densities, which no detection enters, are the record's and are not
               computed again (F10, F11; they are 85% of a build's time): a delta build REFUSES when what they were computed from
               is no longer what the record names. The runner writes builder_delta.json (the touched identities, what each replaces, the checks) and removes
               E_params.json and the README, which describe a population this directory does not hold. No rank, no review
               directory.
  passthrough  the twelve frozen patches applied with every hook returning production's own value: the builder must write
               byte-identical files (the check that the patching changes nothing else).
The frozen patches are applied to ONE builder version (EXOPIPE3_FROZEN_BUILDER_SHA1, config catalog_grouping.
FROZEN_BUILDER_SHA1): the list of what the builder computes over the whole population was made by reading that version, so any
other REFUSES until the list is made again. EXOPIPE3_FROZEN_TOUCH=all (tests): every identity is touched; with no appended
night the delta must then equal the all-nights build except for the rank and the review directory.
"""
import collections
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import types

csv.field_size_limit(1 << 30)

SOURCE_COLS = ['group_identity_id', 'multiples_id', 'multiples_name', 'multiple', 'multiples_multiplicity',
               'multiples_n_identities', 'multiples_identities']
MODES = ('design-b', 'passthrough')
PROVENANCE = 'grouping_table.json'          # written into the builder's output directory (design B, EXOPIPE3_GROUPING_PROVENANCE=1)
RUNGS = ('multiples-level', 'production')
TIERS = ('10min', 'deep')

# (name, old text, new text): each old text must occur EXACTLY ONCE in the builder
PATCHES = [
    ('P1-association',
     "    groups = assoc_groups(c_all, [_stat_as(r) for r in br],\n"
     "                          [_sys_det(r) for r in br], K=_KP(band))\n",
     "    groups = __GROUPING__.groups(band, br)   # EXOPIPE3 GROUPING P1: the catalog step's identities\n"),
    ('P2-sigma-stack',
     "        if SSTACK_GATE and len({(m['lst'], m['date']) for m in mem}) == 1:\n",
     "        if SSTACK_GATE and not __GROUPING__.multiple(mem):   # EXOPIPE3 GROUPING P2: the one multiples rule\n"),
    ('P3-members-name',
     "        members.append((jname(ra, dec), band,\n",
     "        members.append((__GROUPING__.name(mem, jname(ra, dec)), band,   # EXOPIPE3 GROUPING P3\n"),
    ('P4-source-name',
     "            source_id=jname(ra, dec), identity_id='', identity_bands='',\n",
     "            source_id=__GROUPING__.name(mem, jname(ra, dec)), identity_id='', identity_bands='',   # EXOPIPE3 GROUPING P4\n"),
    ('P5-multi-integration',
     "            **_multi_integration(mem, cells, dec, sig_stat),\n",
     "            **__GROUPING__.multi_integration(mem, cells, dec, sig_stat, _multi_integration),   # EXOPIPE3 GROUPING P5\n"),
    ('P6-RPT',
     "                    and float(s['_rpt_pct']) < RPT_PCT:\n",
     "                    and float(s['_rpt_pct']) < RPT_PCT and __GROUPING__.repeat_rungs(s):   # EXOPIPE3 GROUPING P6\n"),
    ('P7-REP',
     "            if s['n_det'] >= 2 and s.get('e_rep') not in ('', None) and float(s['e_rep']) < 0.5: lab.append('REP')\n",
     "            if s['n_det'] >= 2 and s.get('e_rep') not in ('', None) and float(s['e_rep']) < 0.5 and __GROUPING__.repeat_rungs(s): lab.append('REP')   # EXOPIPE3 GROUPING P7\n"),
    ('P8-XREP',
     "                    and (s['n_det'] >= 3 or a >= THR): lab.append('XREP')\n",
     "                    and (s['n_det'] >= 3 or a >= THR) and __GROUPING__.repeat_rungs(s): lab.append('XREP')   # EXOPIPE3 GROUPING P8\n"),
    ('P9-identity-merge',
     "if pool:\n"
     "    _xf = _PERTIE is not None\n",
     "if pool and __GROUPING__.active:   # EXOPIPE3 GROUPING P9: the identities are the catalog step's\n"
     "    print(f'identity merge: {__GROUPING__.identities(pool)} cross-band identities (the catalog step\\'s grouping)', flush=True)\n"
     "elif pool:\n"
     "    _xf = _PERTIE is not None\n"),
    ('P10-gate-7-8',
     "        if s['n_det'] == 1 and not s['promotion'] and not s.get('xm_best') and 7.0 <= a_ < 8.0:\n",
     "        if s['n_det'] == 1 and not s['promotion'] and not s.get('xm_best') and 7.0 <= a_ < 8.0 and not __GROUPING__.multiple_src(s):   # EXOPIPE3 GROUPING P10\n"),
    ('P11-floor',
     "                 if abs(s['best_snr']) >= THR or s['promotion']),\n",
     "                 if abs(s['best_snr']) >= THR or s['promotion'] or __GROUPING__.multiple_src(s)),   # EXOPIPE3 GROUPING P11\n"),
    ('P12-columns',
     "\nos.makedirs(outdir, exist_ok=True)\nrows = list(csv.DictReader(open(gated_csv)))\n",
     "\nCOLS += __GROUPING__.extra_cols()   # EXOPIPE3 GROUPING P12\nos.makedirs(outdir, exist_ok=True)\nrows = list(csv.DictReader(open(gated_csv)))\n"),
]
# STRUCTURE: how often each name the patches stand in for occurs in the builders the patches were written for (exopipe_ops
# 0d7861e, sha1 44d2763..., and the 95 frozen 10-minute trees under phase3/sublst/code_frozen, 2026-10-11..11-02: every patch
# text once in each) - a new use would bypass the grouping, so a count outside the accepted set REFUSES. SSTACK_GATE and
# identity_id: 4 before the 10-minute per-detection record (exopipe_ops 6c58469, 2026-10-18: record only), 7 since
CENSUS = {'assoc_groups(': {2}, 'SSTACK_GATE': {4, 7}, '_multi_integration(': {2}, "lab.append('RPT')": {1},
          "lab.append('REP')": {1}, "lab.append('XREP')": {1}, 'SIZE_GATE_7_8': {6}, '>= THR or s[': {1}, '\nCOLS = ': {1},
          'source_id=jname(': {1}, 'members.append((jname(': {1}, 'identity_id': {4, 7}}

# ---- FROZEN STATISTICS (see the module text). Line numbers are those of the builder with sha1 44d2763087cd...; the builder
# since 2026-11-14 (exopipe_ops 9e25883, sha1 430f83b31708...) has four more lines before its line 322 (`RHO = {}`): add 4 to
# every number from 318 on. Its one change is how the loop of F11 reads the cross-match positions; no quantity was added. -----
FROZEN_MODES = ('', 'record', 'delta', 'passthrough')
FROZEN_RECORD = 'builder_frozen.json'       # written by the all-nights build (record), read by a delta build
DELTA_RECORD = 'builder_delta.json'         # written by a delta build
HELD_ENV = 'EXOPIPE3_FROZEN_HELD'           # a delta build: JSON {"version": 1, "held": {cand_id: [outcome, where]}} of the earlier
                                            # per-hour deltas' unserved detections (F12; the all-nights build's are in its record),
                                            # with "newest": the newest of those deltas' record {"path", "sha1"}, or null
SIZE_RULE_ENV = 'EXOPIPE3_FROZEN_SIZE_RULE'  # the size / axis rule the build's attempts were searched under (JSON: rule, md5, ...)
SSTACK_SOURCE_ENV = 'EXOPIPE3_SSTACK_SOURCE'  # the file whose CONFIG['SIGMA_THRESHOLD'] is the sigma-stack threshold (config
                                              # catalog.SSTACK_SOURCE): a record or delta build refuses another threshold
# the builder's gate modules (their file's sha1 is pinned in the record; a module the builder did not load is None;
# a delta build without the rows that load one lazily resolves the file its path would load: module_pins_differ)
# (build_source_catalogs_v3.py imports; p3s3_astrom: the offset percentile, gate_inputs: the elevation floor)
GATE_MODULES = ('p3s2_frames', 'p3s3_astrom', 'astrom_frame', 'sublst_pertie', 'select_v3', 'gate_inputs',
                'exopipe.phase3.search_i_transients', 'exopipe.phase3.phase3_final_csv', 'exopipe.phase3.identify',
                'exopipe.phase3.pb_apply', 'exopipe.phase3.flux_correction')
# the tables that name the detections removed before the builder, with their reason (column removal_reason): the selection
# (select_v3.py: <output stem>_removed.csv) and the ephemeris filter (p3s2_ephem_filter.py), in each run directory
REMOVED_TABLES = ('selected_all_removed.csv', 'selected_all_ephem_removed.csv')
REMOVED_DIRS_ENV = 'EXOPIPE3_REMOVED_DIRS'  # os.pathsep-separated run directories of the build's input (default: its own)


def removed_before_builder(dirs, sel, table):
    """{cand_id: reason} of the grouping table's detections (``table``: cand_id -> row) the build did not read (not in
    ``sel``) that a removal table of ``dirs`` (REMOVED_TABLES) names: removed before the builder by the selection or the
    ephemeris filter. A record lists them so the cumulative's gate (lib/catalog/delta_build.standing) accepts exactly these
    absences and refuses any other (DECISION-20261114-PR51-F4-RECORD-REMOVALS-BEFORE-BUILDER). It records removals that
    happened; it removes nothing."""
    out = {}
    for d in dirs:
        for name in REMOVED_TABLES:
            p = os.path.join(d, name)
            if not os.path.exists(p):
                continue
            with open(p, newline='') as f:
                for r in csv.DictReader(f):
                    c = r.get('cand_id') or ''
                    if c and c in table and c not in sel and c not in out:
                        out[c] = f'{name}: {r.get("removal_reason") or "no reason given"}'
    return out


def removed_dirs(gated):
    """The run directories whose removal tables a build's record reads: REMOVED_DIRS_ENV when set (a delta build's input is
    assembled from the all-nights run and its nights' runs), else the directory of the build's input ``gated`` (the
    selection the stage handed the runner, not the omission's builder_inputs/ copy)."""
    v = os.environ.get(REMOVED_DIRS_ENV) or ''
    return [d for d in v.split(os.pathsep) if d] or [os.path.dirname(os.path.abspath(gated))]


# ---- DEEP OMISSION of the 10-minute tier (see the module text) ------------------------------------------------------------
OMISSION_ENV, OMISSION_SHA256_ENV = 'EXOPIPE3_GROUPING_OMISSION', 'EXOPIPE3_GROUPING_OMISSION_SHA256'
OMISSION_CELLS_SHA256_ENV = 'EXOPIPE3_GROUPING_OMISSION_CELLS_SHA256'   # the table's coverage record (Omission)
OMISSION_COLS = ('lst', 'band', 'night', 'stokes', 'verdict')
OMISSION_INPUTS = 'builder_inputs'          # beside the build's input: the rows the omission keeps, one file per output directory
OMIT_OUTCOME = 'deep omission: OMIT cell, dropped before the builder'
FLOOR_OUTCOME = 'below the exact elevation floor, dropped before the builder'
SUN_OUTCOME = 'outside the Sun limits, dropped before the builder'
SUN_WORDS = 'twilight: Sun '                # how the words of sun_limits.refusals begin
# production's cand_id pattern (sublst_deep_omission_drop.py:43): Stokes letter, LST, night, band
OMISSION_CID = re.compile(r'^([IV])\w*?_(\d\dh)_(\d{4}-\d\d-\d\d)T\d\d_([^_]+)_\d+$')


OMISSION_CELLS_SUFFIX = '_cells.csv'        # the coverage record beside the table: deep_omission.csv -> deep_omission_cells.csv
OMISSION_CELLS_COLS = ('lst', 'band', 'night', 'stokes', 'verdict', 'detections', 'table_sha256')
FLOOR_SUFFIX = '_floor.csv'                 # the below-floor list beside the table: deep_omission_floor.csv (module text)
FLOOR_SHA_COL = 'floor_sha256'              # the coverage record's column that names it; no such column: no list
# a listed detection: its two judged positions, their exact elevations (deg), the limit, the window's start and end, its catalog,
# and why its window lies outside the Sun limits ('' within them)
FLOOR_COLS = ('cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'peak_ra', 'peak_dec', 'elevation_deg',
              'elevation_peak_deg', 'floor_deg', 'date_obs', 'date_end', 'directory', 'sun')
# the builder's per-detection record columns (build_source_catalogs_v3.py:1195-1198, the builder of catalog_grouping.BUILDER_SHA1):
# the part of a key whose every selected row is in an OMIT cell, written here because no builder runs for it
DETREC_COLS = ('cand_id', 'lst', 'band', 'stokes', 'date', 'snr', 'builder_outdir', 'leakveto', 'band_built', 'sstack_gate',
               'sstack', 'sstack_thr_snr', 'sstack_verdict', 'source_id', 'source_n_det', 'source_best_cand_id', 'source_best_snr',
               'multi_integration', 'mi_instants', 'identity_id', 'identity_bands', 'promotion', 'xm_best', 'gate_7_8', 'survivor',
               'rank', 'builder_outcome')


def cells_path(table):
    """The coverage record of the decision table ``table``."""
    p = os.path.abspath(table)
    return (p[:-4] if p.endswith('.csv') else p) + OMISSION_CELLS_SUFFIX


def floor_path(table):
    """The below-floor list of the decision table ``table``."""
    p = os.path.abspath(table)
    return (p[:-4] if p.endswith('.csv') else p) + FLOOR_SUFFIX


def cell_of(cand_id, stokes=None):
    """(lst, band, night, stokes) of a detection - production's drop key (sublst_deep_omission_drop.py:43: LST, night and band
    from the cand_id; Stokes from the row, else the cand_id's first letter) - or None when the cand_id does not name its cell."""
    m = OMISSION_CID.match(cand_id or '')
    return (m.group(2), m.group(4), m.group(3), stokes or m.group(1)) if m else None


def _cell_verdicts(rows):
    """{cell: the cell's verdicts, sorted and joined by ';'} of decision rows."""
    v = collections.defaultdict(set)
    for r in rows:
        v[(r['lst'], r['band'], r['night'], r['stokes'])].add(r['verdict'])
    return {k: ';'.join(sorted(s)) for k, s in v.items()}


def write_cells(table, rate_cells, floor=None):
    """The coverage record of ``table`` (written by the 10-minute omit stage right after the table): one row per (lst, band,
    night, Stokes) cell the table decides - every cell of the detections it was computed on (``rate_cells``: {cell: number of
    detections}; verdict '' = no decision row: the deep search did not refuse the cell, so the cell is kept) and every cell with
    a decision row (its verdicts) - each row naming the table's sha256. ``floor`` (the bytes of a below-floor list, FLOOR_COLS)
    is written first (floor_path) and its sha256 named on every row; None: no list, and no column. Returns (path, sha256)."""
    with open(table, 'rb') as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    ver = _cell_verdicts(csv.DictReader(io.StringIO(data.decode('utf-8'), newline='')))
    p, q, extra = cells_path(table), floor_path(table), []
    if floor is not None:
        with open(q + '.tmp', 'wb') as f:
            f.write(floor)
        os.replace(q + '.tmp', q)
        extra = [hashlib.sha256(floor).hexdigest()]
    with open(p + '.tmp', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(OMISSION_CELLS_COLS + ((FLOOR_SHA_COL,) if extra else ()))
        for k in sorted(set(ver) | set(rate_cells)):
            w.writerow(list(k) + [ver.get(k, ''), rate_cells.get(k, 0), sha] + extra)
    os.replace(p + '.tmp', p)
    with open(p, 'rb') as f:
        return p, hashlib.sha256(f.read()).hexdigest()


class Uncovered(RuntimeError):
    """A detection whose (lst, band, night, Stokes) cell the decision table does not decide (not in its coverage record)."""

    def __init__(self, cell):
        super().__init__('/'.join(cell))
        self.cell = cell


_PARSED = collections.OrderedDict()     # Omission: {(path, sha256, cells_sha256): the parsed table}, this process
_PARSED_MAX = 8


def below(row):
    """Is the listed detection below its elevation limit, at its position or at its peak? (nan is below nothing) If not, it is listed
    for the Sun."""
    lim = float(row['floor_deg'])
    return float(row['elevation_deg']) < lim or float(row['elevation_peak_deg']) < lim


def _floor_rows(data, p, cells):
    """{cand_id: row} of the below-floor list ``data`` (the bytes of ``p``). REFUSES: other columns than FLOOR_COLS, a cand_id
    listed twice, one that does not name its cell or whose cell is not in ``cells`` (the coverage record's), and a row whose two
    elevations are not both numbers with one below its limit, without the words of the Sun limits (nothing else is ever dropped by a
    list)."""
    try:
        rd = csv.DictReader(io.StringIO(data.decode('utf-8'), newline=''))
        rows, hdr = list(rd), tuple(rd.fieldnames or ())
    except (UnicodeDecodeError, csv.Error) as e:
        raise Refused(f'the below-floor list {p} is unreadable ({type(e).__name__}: {e}) - REFUSING')
    if hdr != FLOOR_COLS:
        raise Refused(f'the below-floor list {p} has the columns {", ".join(hdr) or "none"}, not {", ".join(FLOOR_COLS)} - '
                      f'REFUSING')
    out, bad = {}, []
    for r in rows:
        c = r['cand_id']
        try:
            low = below(r) or (r['sun'] or '').startswith(SUN_WORDS)
        except (TypeError, ValueError):
            low = False
        cell = cell_of(c, r['stokes'])
        if c in out or not low or cell is None or cell not in cells or cell[0] != r['lst'] or cell[1] != r['band']:
            bad.append(c + (' twice' if c in out else ' not below its limit, nor outside the Sun limits' if not low else ' in no cell of the coverage record'))
        out[c] = r
    if bad:
        raise Refused(f'{len(bad)} row(s) of the below-floor list {p} cannot be used: ' + '; '.join(bad[:8])
                      + (' ...' if len(bad) > 8 else '') + ' - REFUSING')
    return out


def _ndet(v):
    try:
        return int(v or 0)
    except ValueError:
        return 0


class Omission:
    """The 10-minute deep-omission decision table (the omit stage's deep_omission.csv; production's sublst_deep_omission.py
    table) with its coverage record (cells_path: every cell the table decides), each read ONCE (sha256 and content from the same
    bytes). The table lists the deep refusals only; the coverage record says which cells it was computed on, so a detection of
    a cell outside it - a night newer than the table, or detections other than the table's - REFUSES (fail closed) instead of
    being kept. REFUSES (Refused): a missing or unreadable table or coverage record, a table without the columns OMISSION_COLS
    or without a row, a sha256 other than ``sha256`` / ``cells_sha256`` when given, a coverage record of another table, and a
    cell whose verdicts in the table differ from its coverage record (a decision row added, changed or removed since). A
    below-floor list beside the table (floor_path, module text) is read and hashed likewise; the coverage record and the file
    present must name the same one, or both none. The bytes of the files are read and hashed every time (a table changed since
    is never taken for the recorded one); the PARSE of one (path, sha256, cells_sha256, list) is done once per process
    (_PARSED, the last _PARSED_MAX tables)."""

    def __init__(self, path, sha256=None, cells_sha256=None):
        if not path:
            raise Refused('no deep-omission decision table named - REFUSING (never "no omission")')
        self.path = os.path.abspath(path)
        self.cells_path = cells_path(self.path)
        data, self.sha256 = self._read(self.path, 'decision table', sha256)
        cdata, self.cells_sha256 = self._read(self.cells_path, 'coverage record', cells_sha256)
        self.floor_path = floor_path(self.path)
        self.floor_data, self.floor_sha256 = (self._read(self.floor_path, 'table\'s below-floor list', None)
                                              if os.path.lexists(self.floor_path) else (None, ''))
        key = (self.path, self.sha256, self.cells_sha256, self.floor_sha256)
        if key in _PARSED:
            _PARSED.move_to_end(key)                     # each instance its own containers (no caller edits the cache)
            self.__dict__.update({k: copy.copy(v) for k, v in _PARSED[key].items()})
            return
        try:
            rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'), newline='')))
            crows = list(csv.DictReader(io.StringIO(cdata.decode('utf-8'), newline='')))
        except (UnicodeDecodeError, csv.Error) as e:
            raise Refused(f'the deep-omission decision table {self.path} or its coverage record is unreadable '
                          f'({type(e).__name__}: {e}) - REFUSING')
        miss = [c for c in OMISSION_COLS if not rows or c not in rows[0]]
        if not rows or miss:
            raise Refused(f'the deep-omission decision table {self.path} has ' + (f'no column {", ".join(miss)}' if rows else
                                                                                     'no decision row') + ' - REFUSING')
        miss = [c for c in OMISSION_CELLS_COLS if not crows or c not in crows[0]]
        if not crows or miss:
            raise Refused(f'the coverage record {self.cells_path} has ' + (f'no column {", ".join(miss)}' if crows else 'no cell')
                          + ' - REFUSING')
        ver = _cell_verdicts(rows)
        cov = {(r['lst'], r['band'], r['night'], r['stokes']): r['verdict'] for r in crows}
        bad = sorted(k for k in set(ver) | {k for k, v in cov.items() if v} if ver.get(k, '') != cov.get(k, ''))
        if bad:
            raise Refused(f'{len(bad)} (LST, band, night, Stokes) cell(s) whose verdicts in the deep-omission decision table '
                          f'{self.path} differ from its coverage record (a decision row added, changed or removed since the omit '
                          f'stage): ' + '; '.join(f'{"/".join(k)}: record {cov.get(k) or "none"}, table {ver.get(k) or "none"}'
                                                  for k in bad[:8]) + (' ...' if len(bad) > 8 else '') + ' - REFUSING')
        other = {r['table_sha256'] for r in crows} - {self.sha256}
        if other:
            raise Refused(f'the coverage record {self.cells_path} belongs to another decision table (sha256 '
                          f'{sorted(other)[0][:12]}; {self.path} has {self.sha256[:12]}): the table changed after the omit stage '
                          f'wrote both - run the omit stage again - REFUSING')
        named = {r.get(FLOOR_SHA_COL) or '' for r in crows}
        if named != {self.floor_sha256}:
            raise Refused(f'the coverage record {self.cells_path} names '
                          + (' and '.join(sorted(n[:12] or 'none' for n in named))) + ' as the below-floor list, and '
                          f'{self.floor_path} ' + (f'has sha256 {self.floor_sha256[:12]}' if self.floor_sha256 else
                                                   'does not exist') + ': the list is missing, changed or another table\'s - '
                          'REFUSING')
        self.data, self.rows = data, rows
        self.cells = set(cov)
        self.floor = _floor_rows(self.floor_data, self.floor_path, self.cells) if self.floor_sha256 else {}
        self._cov = cov
        self.detections = {(r['lst'], r['band'], r['night'], r['stokes']): r['detections'] for r in crows}
        self.keys = {k for k, v in ver.items() if 'OMIT' in v.split(';')}
        self.lsts = sorted({k[0] for k in self.cells})
        self.decisions = len(rows)
        _PARSED[key] = {k: copy.copy(v) for k, v in self.__dict__.items()}
        while len(_PARSED) > _PARSED_MAX:
            _PARSED.popitem(last=False)

    @staticmethod
    def _read(p, what, want):
        try:
            with open(p, 'rb') as f:
                data = f.read()
        except OSError as e:
            raise Refused(f'the deep-omission {what} {p} is missing or unreadable ({type(e).__name__}: {e})'
                          + (' - a table without its coverage record predates it: run the omit stage again'
                             if what == 'coverage record' else '') + ' - REFUSING')
        sha = hashlib.sha256(data).hexdigest()
        if want and sha != want:
            raise Refused(f'the deep-omission {what} {p} has sha256 {sha[:12]}, {want[:12]} was recorded - it changed since: '
                          f'group again - REFUSING')
        return data, sha

    def files(self):
        """The files read: the table, its coverage record and, when it has one, its below-floor list."""
        return [self.path, self.cells_path] + ([self.floor_path] if self.floor_sha256 else [])

    def ref(self):
        """What a record names: the table and its coverage record (which names the below-floor list), by path and sha256."""
        return dict(path=self.path, sha256=self.sha256, cells_path=self.cells_path, cells_sha256=self.cells_sha256)

    def same(self, rec):
        """True when the record ``rec`` (a ref or summary) names this table and this coverage record."""
        rec = rec or {}
        return (rec.get('sha256'), rec.get('cells_sha256')) == (self.sha256, self.cells_sha256)

    def extends(self, rec):
        """'' when the record ``rec`` names this table and coverage record, or a table this one APPENDS to (the verdicts of
        an appended night, deep_omission.append_night): the recorded table, unchanged (its recorded sha256 and that of its
        coverage record), is a byte-for-byte prefix of this one; every cell of its coverage record is in this one with the same
        verdicts and detections; and the rows after the prefix decide only cells it does not hold - except the cells of a
        night it decided on NO detection (decision rows only, no cell of the night with detections), which rows after the
        prefix may decide (the cell's verdicts then hold its earlier ones) and which take the night's detections. Earlier
        verdicts never change (ruling (1) of R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS), nor does the below-floor list. Else
        the reason it is neither."""
        rec = rec or {}
        if self.same(rec):
            return ''
        if not (rec.get('path') and rec.get('sha256') and rec.get('cells_sha256')):
            return 'the record names no deep-omission decision table with its coverage record'
        try:
            A = Omission(rec['path'], rec['sha256'], rec['cells_sha256'])
        except Refused as e:
            return f'the recorded table cannot be read as it was recorded: {e}'
        if A.floor_sha256 != self.floor_sha256:
            return (f'{self.path} has the below-floor list {self.floor_sha256[:12] or "none"}, the recorded table {A.path} '
                    f'{A.floor_sha256[:12] or "none"}: a listed detection would come back, or another one leave')
        if not (A.data.endswith(b'\n') and self.data.startswith(A.data)):
            return (f'{self.path} (sha256 {self.sha256[:12]}) does not begin with the recorded table {A.path} (sha256 '
                    f'{A.sha256[:12]}) byte for byte: an earlier decision row changed')
        # a night the recorded table decided on NO detection (decision rows only, deep_omission.append_night) may be rated now:
        # its cells' rows stay in the prefix, rows of the night are appended, and its cells take the night's detections
        rated = {(k[0], k[2]) for k, n in A.detections.items() if _ndet(n) > 0}
        later = {k for k in A.cells if (k[0], k[2]) not in rated}
        changed = sorted(k for k in A.cells if (self._cov.get(k), self.detections.get(k)) != (A._cov[k], A.detections[k])
                         and not (k in later and k in self._cov
                                  and set(A._cov[k].split(';')) - {''} <= set((self._cov[k] or '').split(';')) - {''}))
        if changed:
            return (f'{len(changed)} cell(s) of the recorded coverage record {A.cells_path} are missing or changed in '
                    f'{self.cells_path}: ' + ', '.join('/'.join(k) for k in changed[:8]) + (' ...' if len(changed) > 8 else ''))
        late = sorted(k for k in _cell_verdicts(self.rows[A.decisions:]) if k in A.cells and k not in later)
        if late:
            return (f'{len(late)} row(s) appended to the recorded table {A.path} decide cells it already decided (an earlier '
                    f'verdict changed): ' + ', '.join('/'.join(k) for k in late[:8]) + (' ...' if len(late) > 8 else ''))
        return ''

    def omitted(self, cand_id, stokes=None, lst=None):
        """The cell of a detection the table drops (its cell is OMIT, or the below-floor list names it), or None (kept) -
        production's omitted(cand_id, stokes) of the merge's drop, plus the list. A cand_id that does not name its cell REFUSES;
        a cell the coverage record does not hold raises Uncovered (fail closed)."""
        k = cell_of(cand_id, stokes)
        if k is None:
            raise Refused(f'{cand_id!r} ({lst or "-"}) does not name its (LST, night, band): whether the deep omission drops it '
                          f'cannot be told - REFUSING')
        if k not in self.cells:
            raise Uncovered(k)
        return k if k in self.keys or cand_id in self.floor else None

    def outcome(self, cand_id, stokes=None):
        """The builder_outcome of a dropped detection (omitted): its OMIT cell first, else the below-floor list: the elevation, else the
        Sun."""
        if cell_of(cand_id, stokes) in self.keys:
            return OMIT_OUTCOME
        return FLOOR_OUTCOME if below(self.floor[cand_id]) else SUN_OUTCOME

    def uncovered(self, cells, what):
        """The refusal of detections in cells the table does not decide, naming the cells and their nights."""
        cells = sorted(cells)
        nights = sorted({f'{c[0]} {c[2]}' for c in cells})
        return Refused(f'{len(cells)} (LST, band, night, Stokes) cell(s) of {what} have no verdict: the deep-omission decision '
                       f'table {self.path} (sha256 {self.sha256[:12]}) was not computed on their detections (its coverage record '
                       f'{self.cells_path} does not hold them): ' + ', '.join('/'.join(c) for c in cells[:8])
                       + (' ...' if len(cells) > 8 else '') + f'; night(s) {", ".join(nights[:8])}'
                       + (' ...' if len(nights) > 8 else '') + ' - the table predates them or was computed on other detections '
                       '(the omit stage rates the detections grouped: --omit-lst-dir) - REFUSING')

    def rated_cells(self, lst, night):
        """The cells of night ``night`` of ``lst`` the table was computed on WITH detections (coverage record: detections > 0) -
        a cell with a decision row only (the deep search refused it; no detection of it was rated) is not among them."""
        return {k for k in self.cells if k[0] == lst and k[2] == night and _ndet(self.detections.get(k)) > 0}

    def night_refusal(self, lst, night):
        """'' when the table rated detections of night ``night`` of ``lst`` (rated_cells); else the refusal text: the table
        predates the night, or decides it on no detection (decision rows only)."""
        if self.rated_cells(lst, night):
            return ''
        rows = any(k[0] == lst and k[2] == night for k in self.cells)
        cov = 'its coverage record ' + self.cells_path
        return (f'night {night} of {lst} has no verdict on its detections: the deep-omission decision table {self.path} '
                f'(sha256 {self.sha256[:12]}) ' + ('decides it on no detection - ' + cov + ' holds '
                                           'decision rows of the night only, no rated detection' if rows else
                                           'predates it - ' + cov + ' holds no cell of the '
                                           'night') + ' (the per-hour item\'s omit unit appends a night\'s verdicts before its '
                f'grouping, deep_omission.append_night) - REFUSING')

    def split(self, rows, what='the input', lst_of=lambda r: r.get('lst', '')):
        """(kept rows, dropped rows) of ``rows`` (dicts with cand_id; Stokes from the row's 'stokes'). Rows of cells the
        table does not decide REFUSE, all named at once."""
        kept, gone, unc = [], [], set()
        for r in rows:
            try:
                k = self.omitted(r.get('cand_id'), r.get('stokes'), lst_of(r))
            except Uncovered as e:
                unc.add(e.cell)
                continue
            (gone if k else kept).append(r)
        if unc:
            raise self.uncovered(unc, what)
        return kept, gone

    def summary(self, dropped=()):
        return dict(self.ref(), decisions=self.decisions, omit_keys=len(self.keys), cells=len(self.cells), lsts=self.lsts,
                    dropped=len(dropped), dropped_cand_ids=sorted(r['cand_id'] for r in dropped),
                    **(dict(floor_sha256=self.floor_sha256, below_floor=len(self.floor)) if self.floor_sha256 else {}))


def omission_input(selected, out_dir, om):
    """The builder input under the deep omission: (path the builder reads, rows dropped). An earlier copy for ``out_dir`` is
    removed first; no row dropped: ``selected`` itself; else <dir of selected>/OMISSION_INPUTS/<name of out_dir>.csv holding
    the kept rows (same header, same order). Every row dropped REFUSES: a key with nothing left is not built (the stage
    records it, tier_sublst)."""
    d = os.path.join(os.path.dirname(os.path.abspath(selected)), OMISSION_INPUTS)
    p = os.path.join(d, os.path.basename(os.path.normpath(out_dir)) + '.csv')
    if os.path.lexists(p):
        os.remove(p)
    with open(selected, newline='') as f:
        rd = csv.DictReader(f)
        hdr, rows = list(rd.fieldnames or []), list(rd)
    kept, gone = om.split(rows, what=selected)
    if gone and not kept:
        raise Refused(f'{selected}: all {len(gone)} selected rows are in OMIT cells of {om.path} or in its below-floor list: '
                      f'nothing to build for {os.path.basename(os.path.normpath(out_dir))} (the stage builds nothing for such '
                      f'a key) - REFUSING')
    if not gone:
        return selected, gone
    os.makedirs(d, exist_ok=True)
    with open(p + '.tmp', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(kept)
    os.replace(p + '.tmp', p)
    return p, gone


def _omit_row(r, out_name, om):
    return dict(cand_id=r['cand_id'], lst=r.get('lst', ''), band=r.get('band', ''), stokes=r.get('stokes', ''),
                date=r.get('date', ''), snr=r.get('snr', ''), builder_outdir=out_name, leakveto='not-reached',
                sstack_verdict='not-reached', builder_outcome=om.outcome(r['cand_id'], r.get('stokes')))


def omission_outcomes(part, gone, out_dir, om):
    """One per-detection record row (P3_DETREC_BUILDER_OUT ``part``, the builder's columns) per detection the table ``om``
    dropped, its outcome om.outcome, appended after the builder wrote the part. A part the builder did not write is left
    absent (the record stage refuses it)."""
    if not gone or not part or not os.path.exists(part):
        return 0
    with open(part, newline='') as f:
        hdr = next(csv.reader(f), None)
    if not hdr or 'builder_outcome' not in hdr:
        raise Refused(f'{part}: no builder_outcome column - the dropped detections cannot be recorded - REFUSING')
    with open(part, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=hdr, extrasaction='ignore')
        for r in gone:
            w.writerow(_omit_row(r, os.path.basename(os.path.normpath(out_dir)), om))
    return len(gone)


def omission_only_part(part, gone, out_name, om):
    """The per-detection record part of a key whose every selected row the table ``om`` drops (no builder runs): the builder's
    columns DETREC_COLS, one row per detection with its outcome, so the record still accounts for every selected row (S-G25)."""
    with open(part + '.tmp', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=DETREC_COLS, extrasaction='ignore')
        w.writeheader()
        for r in gone:
            w.writerow(_omit_row(r, out_name, om))
    os.replace(part + '.tmp', part)
    return len(gone)


def group_digest_of(rows):
    """A digest of everything a source row takes from its multiples-level group: the group's detections (``rows``: the
    grouping table's rows of one multiples_id) with their identity, identity name, window, multiplicity and group name. Equal
    digests = the same group for every row built from it. One definition: the builder's delta mode, the frozen and delta
    records, and the certificate of an untouched build (lib/catalog/delta_build.certificate) all use this function."""
    lines = sorted('|'.join((g['cand_id'], g['identity_id'], g['identity_name'], g['lst'], g['date'], g['multiple'],
                             g['multiplicity'], g['multiples_name'])) for g in rows)
    return hashlib.sha1('\n'.join(lines).encode()).hexdigest()[:16]


FROZEN_VERSION = 5                          # 5: the record names every input detection the build did not serve and why (builder_removed; F12: a delta build holds them out, ruling (1)), the gate inputs (pins) and each Master's sha1; 4: the record names the file the builder read (sha256) and the table's coverage record; 3: the record names the deep-omission decision table; 2: the record names what the footprint and the densities were computed from
FROZEN_PATCHES = [
    # other bands' detections a source is matched against (allband_positions, 728-745: column other_bands, the MB rung)
    ('F1-other-band-rows',
     "            if b2 == band or b2 not in allband_positions:\n                continue\n"
     "            c2, s2, f2, k2 = allband_positions[b2]\n",
     "            if b2 == band or b2 not in allband_positions:\n                continue\n"
     "            c2, s2, f2, k2 = __FROZEN__.other_band(b2, allband_positions[b2], mem)   # EXOPIPE3 FROZEN F1\n"
     "            if not len(s2):\n                continue\n"),
    # the other band's median systematic in that match (SYS_AS, 580, used at 737)
    ('F2-other-band-systematic',
     "+ SYS_AS.get(b2, 0.0) ** 2 +",
     "+ __FROZEN__.sys_as(b2, SYS_AS.get(b2, 0.0), mem) ** 2 +"),
    # epochs searched for the source's cells (n_nights_searched, 698)
    ('F3-nights-searched',
     "        nsr = len(set().union(*[nsearched.get((c_, band), set())\n"
     "                                for c_ in cells]))\n",
     "        nsr = len(__FROZEN__.nights(set().union(*[nsearched.get((c_, band), set())\n"
     "                                for c_ in cells]), mem, cells, band))   # EXOPIPE3 FROZEN F3\n"),
    # the band's S/N list behind the null density and the anchor trials of the repeat statistic (_snrs, 860-877, 904)
    ('F4-density-snrs',
     "        dets = sorted((abs(float(d[3])) for d in s_['_dets']), reverse=True) if s_.get('_dets') else [abs(float(s_['best_snr']))]\n",
     "        _snrs = __FROZEN__.snrs(_snrs, band, br, s_)   # EXOPIPE3 FROZEN F4\n"
     "        dets = sorted((abs(float(d[3])) for d in s_['_dets']), reverse=True) if s_.get('_dets') else [abs(float(s_['best_snr']))]\n"),
    # covering epochs, the trials of the repeat statistic (M, 881)
    ('F5-covering-epochs',
     "        M = sum(len(v) for (l_, sc_), v in nsearched.items() if sc_ == band and _elev(l_, ra_, dec_) >= EFLOOR)\n",
     "        M = sum(len(v) for (l_, sc_), v in nsearched.items() if sc_ == band and _elev(l_, ra_, dec_) >= EFLOOR)\n"
     "        M = __FROZEN__.cover(M, s_, band, ra_, dec_)   # EXOPIPE3 FROZEN F5\n"),
    # sources at or above a source's S/N: all bands (xm_P_corr, 981), its band and every band (E, 983), matched (984)
    ('F6-sources-above',
     "            N = n_ge(a)\n",
     "            N = __FROZEN__.n_ge(n_ge(a), a, s)   # EXOPIPE3 FROZEN F6\n"),
    ('F7-chance-load',
     "            e_here = E_band(smp, band, a, _r_obs_deg); e_all = E_allbands(smp, a, _r_obs_deg)\n",
     "            e_here = __FROZEN__.E_band(E_band(smp, band, a, _r_obs_deg), smp, band, a, _r_obs_deg, s); "
     "e_all = __FROZEN__.E_allbands(E_allbands(smp, a, _r_obs_deg), smp, a, _r_obs_deg, s)   # EXOPIPE3 FROZEN F7\n"),
    ('F8-matched-above',
     "            nobs = n_obs_ge(smp, a)\n",
     "            nobs = __FROZEN__.n_obs_ge(n_obs_ge(smp, a), smp, a, s)   # EXOPIPE3 FROZEN F8\n"),
    # rank and review directory: places in the whole catalogue's order (1102-1108)
    ('F9-rank',
     "        s['review_dir'] = f\"candidates/{band}/{s['rank']}_{band}_{s['source_id']}\"\n",
     "        s['review_dir'] = f\"candidates/{band}/{s['rank']}_{band}_{s['source_id']}\"\n"
     "        __FROZEN__.unranked(s)   # EXOPIPE3 FROZEN F9\n"),
    # the searchable footprint per band (AREA, 309-315: 4,000 random sky positions through every Master's valid mask and the
    # parent exclusion) and each sample's density on it (RHO, 318-323: every cross-match source through the same test, 85% of a
    # build's time, measured 2026-11-14): neither depends on a detection, so a delta build takes the all-nights build's
    ('F10-footprint-area',
     "AREA = {}\nfor band in BANDS:\n    frac = np.mean([in_footprint(band, r_, d_)\n",
     "AREA = {}\nfor band in __FROZEN__.measure_area(BANDS, AREA):   # EXOPIPE3 FROZEN F10\n"
     "    frac = np.mean([in_footprint(band, r_, d_)\n"),
    # the loop's head only: the line that follows it was rewritten on 2026-11-14 (exopipe_ops 9e25883: the cross-match positions
    # taken once as arrays, the same values) and the patch must stand on both versions
    ('F11-sample-density',
     "RHO = {}\nfor band in BANDS:\n    inb = np.array([in_footprint(band, ",
     "RHO = {}\nfor band in __FROZEN__.measure_rho(BANDS, RHO):   # EXOPIPE3 FROZEN F11\n"
     "    inb = np.array([in_footprint(band, "),
    # RULING (1) (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS, "no for earlier verdicts (a detection removed by a gate stays
    # removed until the periodic audit pass)"; design ROW64 5.2, approved 2026-11-27): a detection an earlier build did not
    # serve (any gate: Frozen.outcomes) stays out of a touched identity's members. Placed after the sigma-stack gate (654-660)
    # and before every quantity computed from the members, so the earlier detection still counts toward the repeat (the
    # grouping's multiples-level group) and the new night's detection is judged as one; Frozen.held records what it held
    ('F12-removed-held',
     "        # INVERSE-VARIANCE POSITION (Gregg 2026-09-24",
     "        mem = __FROZEN__.held(mem)   # EXOPIPE3 FROZEN F12\n"
     "        if not mem:\n            continue\n"
     "        # INVERSE-VARIANCE POSITION (Gregg 2026-09-24"),
]


LIVE_ROOT = '/lustre/gh/main'               # the live code root a frozen tree's rewrites point away from


class Refused(RuntimeError):
    pass


def normalized_sha1(builder, src):
    """sha1 of the builder's source with its own code root (a frozen tree's <root>/, as its rewrites put it) replaced by the
    live root - the same builder version gives the same value in every frozen tree"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(builder)))
    if root != LIVE_ROOT:
        src = src.replace(root + '/', LIVE_ROOT + '/')
    return hashlib.sha1(src.encode()).hexdigest()


def patch(src, frozen=False):
    """(patched source, [names]) - REFUSES unless every patch's text occurs exactly once and the census holds. frozen: the
    twelve FROZEN_PATCHES too (the caller has checked the builder's version)."""
    bad = []
    patches = PATCHES + (FROZEN_PATCHES if frozen else [])
    for name, old, _new in patches:
        n = src.count(old)
        if n != 1:
            bad.append(f'{name}: its text occurs {n} times (1 expected)')
    for tok, want in CENSUS.items():
        n = src.count(tok)
        if n not in want:
            bad.append(f'census {tok!r}: {n} occurrences ({sorted(want)} expected)')
    if bad:
        raise Refused('the builder is not the one the grouping patches were written for - ' + '; '.join(bad)
                      + ' - re-port lib/catalog/wraps/builder_grouping.py - REFUSING')
    out = src
    for name, old, new in patches:
        out = out.replace(old, new)
    return out, [p[0] for p in patches]


def _f(x):
    return float(x)


class Hook:
    """__GROUPING__ in the builder's namespace. mode 'passthrough': production's own value at every hook; 'design-b': the
    grouping's (table: {cand_id: detections.csv row of grouping_stage}). ns: the builder's module namespace (set before it runs)."""

    def __init__(self, mode, table=None, tier=None, rungs='multiples-level', table_sha1=None):
        if mode not in MODES:
            raise Refused(f'EXOPIPE3_GROUPING_MODE={mode!r} is not one of {MODES} - REFUSING')
        if rungs not in RUNGS:
            raise Refused(f'EXOPIPE3_GROUPING_RUNGS={rungs!r} is not one of {RUNGS} - REFUSING')
        self.mode, self.rungs, self.tier = mode, rungs, tier
        self.active = mode == 'design-b'
        self.ns = None
        self.frozen = None                       # the Frozen object of a delta build (run sets it)
        self.T, self.mgroup, self.checked = {}, {}, set()
        self._digest = {}
        self.input_path = ''                     # the selection the stage handed the runner (run sets it)
        self.omission, self.omission_gone = None, []   # the 10-minute deep omission (run sets them)
        if self.active:
            if tier not in TIERS:
                raise Refused(f'EXOPIPE3_GROUPING_TIER={tier!r} is not one of {TIERS} - REFUSING')
            if not table or not os.path.exists(table):
                raise Refused(f'EXOPIPE3_GROUPING_TABLE={table!r}: no grouping table - run the grouping stage first - REFUSING')
            with open(table, 'rb') as f:
                data = f.read()                  # ONE read: the sha1 and the rows are the same bytes
            self.table_sha1 = hashlib.sha1(data).hexdigest()
            if table_sha1 and self.table_sha1 != table_sha1:
                raise Refused(f'{table}: sha1 {self.table_sha1[:12]}, the stage checked {table_sha1[:12]} - the grouping changed '
                              f'after the check (a regroup in between): build again - REFUSING')
            mg = collections.defaultdict(list)
            for r in csv.DictReader(io.StringIO(data.decode('utf-8'), newline='')):
                if r['cand_id'] in self.T:
                    raise Refused(f'{table}: cand_id {r["cand_id"]} twice - REFUSING')
                self.T[r['cand_id']] = r
                mg[r['multiples_id']].append(r)
            self.mgroup = dict(mg)
        else:
            self.table_sha1 = ''

    # ---- the table's entry of a builder row (refuses a stale grouping) ---------------------------------------------------
    def entry(self, r):
        c = r['cand_id']
        e = self.T.get(c)
        if e is None:
            raise Refused(f'{c} ({r.get("band")} {r.get("lst")} {r.get("date")}) is not in the grouping table - the grouping is '
                          f'stale: group again - REFUSING')
        if (e['band'], e['lst'], e['date']) != (r['band'], r['lst'], r['date']) or any(
                _f(e[k]) != _f(r[k]) for k in ('ra', 'dec', 'snr')):
            raise Refused(f'{c}: the grouping holds it as ({e["band"]} {e["lst"]} {e["date"]} {e["ra"]} {e["dec"]} {e["snr"]}), '
                          f'the builder input as ({r["band"]} {r["lst"]} {r["date"]} {r["ra"]} {r["dec"]} {r["snr"]}) - a '
                          f'stale grouping: group again - REFUSING')
        self.checked.add(c)
        return e

    def _one(self, mem, field):
        vals = {self.entry(m)[field] for m in mem}
        if len(vals) != 1:
            raise Refused(f'one builder source spans {len(vals)} values of {field} ({sorted(vals)[:3]}) - REFUSING')
        return vals.pop()

    def _src_entry(self, s):
        return self.T[s['best_cand_id']]

    # ---- the hooks ----------------------------------------------------------------------------------------------------
    def groups(self, band, br):
        if not self.active:
            ns = self.ns
            return ns['assoc_groups'](ns['c_all'], [ns['_stat_as'](r) for r in br], [ns['_sys_det'](r) for r in br],
                                      K=ns['_KP'](band))
        order, out = {}, []
        delta = self.frozen is not None and self.frozen.active
        for i, r in enumerate(br):
            k = self.entry(r)['identity_id']     # every input row is checked against the table, built or not
            if delta and not self.frozen.touched(k):
                continue                         # a delta build: a source only for a touched identity
            if k not in order:
                order[k] = len(out)
                out.append([])
            out[order[k]].append(i)
        return out

    def group_digest(self, multiples_id):
        """A digest of everything a source row takes from its multiples-level group: the group's detections with their
        identity, window and multiplicity. Equal digests = the same group for every row built from it."""
        d = self._digest.get(multiples_id)
        if d is None:
            d = self._digest[multiples_id] = group_digest_of(self.mgroup[multiples_id])
        return d

    def multiple(self, mem):
        if not self.active:
            return len({(m['lst'], m['date']) for m in mem}) != 1
        return self._one(mem, 'multiple') == '1'

    def multiple_src(self, s):
        if not self.active:
            return False
        return self._src_entry(s)['multiple'] == '1'

    def name(self, mem, default):
        if not self.active:
            return default
        return self._one(mem, 'identity_name')

    def multi_integration(self, mem, cells, dec, sig_stat, fn):
        if not self.active:
            return fn(mem, cells, dec, sig_stat)
        m = self._one(mem, 'multiples_id')
        grp = self.mgroup[m]
        e = self.entry(mem[0])
        flag = e['multiple'] == '1'
        dets = [{'lst': g['lst'], 'date': g['date']} for g in grp]
        r = dict(fn(dets, sorted({g['lst'] for g in grp}), dec, sig_stat))
        r['multi_integration'] = int(flag)
        r['mi_tiers'] = self.tier if flag else ''
        ids = sorted({g['identity_name'] for g in grp})
        r.update(group_identity_id=e['identity_id'], multiples_id=m, multiples_name=e['multiples_name'], multiple=int(flag),
                 multiples_multiplicity=int(e['multiplicity']), multiples_n_identities=len(ids),
                 multiples_identities=';'.join(ids))
        return r

    def repeat_rungs(self, s):
        if not self.active or self.rungs == 'production':
            return True
        return self.multiple_src(s)

    def identities(self, pool):
        """identity_id / identity_bands of every source of this build from the grouping; returns the number of identities
        holding two or more bands here (the builder's printed count)."""
        bands = collections.defaultdict(set)
        for s in pool:
            bands[s['source_id']].add(s['band'])
        for s in pool:
            if s['source_id'] != self._src_entry(s)['identity_name']:
                raise Refused(f'{s["source_id"]} {s["band"]}: the source is not named by its identity - REFUSING')
            s['identity_id'] = s['source_id']
            s['identity_bands'] = '+'.join(sorted(bands[s['source_id']]))
        return sum(1 for v in bands.values() if len(v) > 1)

    def extra_cols(self):
        return list(SOURCE_COLS) if self.active else []


def _sha1_file(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def resolved_module_sha1(name):
    """(sha1, file) of the file this process would load for the gate module ``name`` that it has not loaded: importlib's
    find_spec on the present sys.path, which imports a dotted name's parent packages but never the module itself (in the
    builder those packages are already imported, build_source_catalogs_v3.py:64, so the call imports nothing new).
    (None, why) when it resolves to no file."""
    try:
        spec = importlib.util.find_spec(name)
    except Exception as e:                   # noqa: BLE001 - an unresolvable module is a refusal, never a pass
        return None, f'{type(e).__name__}: {e}'
    f = getattr(spec, 'origin', None) if spec is not None else None
    if not f or not os.path.isfile(f):
        return None, f'no file (origin {f!r})' if spec is not None else 'no module of that name on its path'
    return _sha1_file(f), os.path.abspath(f)


def module_pins_differ(want, got, resolve=resolved_module_sha1):
    """The gate modules' test of a delta build (close_delta): ``want`` the record's {name: sha1 or None}, ``got``
    this build's (pins()['modules']). Equal sha1s, or None in both, are equal. The builder imports some gate modules
    lazily, inside a function that only a row calls (pb_at's exopipe.phase3.pb_apply), so a delta build without such
    rows has None where its record has a sha1: that module is equal when the file this process would load for it
    (``resolve``) has the recorded sha1. Everything else differs: another sha1, a module this build loaded that the
    record did not, a module that resolves to another file's sha1 or to none, other module names. Returns (the
    differences, {name: sha1} of the modules resolved unloaded)."""
    if not isinstance(want, dict) or set(want) != set(got):
        return [f'gate input modules: the record names {sorted(want or ())}, this build {sorted(got)}'], {}
    bad, resolved = [], {}
    for name in sorted(got):
        w, g_ = want[name], got[name]
        if w == g_:
            continue
        if w is not None and g_ is None:
            sha, where = resolve(name)
            if sha is not None and sha == w:
                resolved[name] = sha
                continue
            bad.append(f'gate input modules: {name}: the record holds {w!r}; this build did not load it and its path '
                       + (f'resolves {where} with sha1 {sha!r}' if sha else f'resolves no file ({where})'))
            continue
        bad.append(f'gate input modules: {name}: the record holds {w!r}, this build {g_!r}')
    return bad, resolved


def _write_json(path, obj):
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(path + '.tmp', path)


def masters_moved(entries):
    """The recorded Master entries ([lst, path, size, modification time ns, sha1]) whose file changed since: gone, another
    size, or another modification time AND another sha1 (a byte-identical copy is not a change; the sha1 is read only then)."""
    bad = []
    for e in entries:
        path, size, mtime = e[1], e[2], e[3]
        sha = e[4] if len(e) > 4 else ''
        try:
            st = os.stat(path)
        except OSError:
            bad.append(e)
            continue
        if st.st_size != size:
            bad.append(e)
        elif st.st_mtime_ns != mtime and (not sha or _sha1_file(path) != sha):
            bad.append(e)
    return bad


def sstack_config(path):
    """CONFIG['SIGMA_THRESHOLD'] of ``path`` (config catalog.SSTACK_SOURCE), read by AST; REFUSES when the file is unreadable or
    holds no such value (no fallback: the builder's own 7.0 fallback is never taken silently)."""
    import ast
    try:
        with open(path) as f:
            tree = ast.parse(f.read())
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == 'CONFIG' and isinstance(node.value, ast.Dict)):
                for k, v in zip(node.value.keys, node.value.values):
                    if isinstance(k, ast.Constant) and k.value == 'SIGMA_THRESHOLD':
                        return float(ast.literal_eval(v))
    except (OSError, SyntaxError, ValueError, TypeError) as e:
        raise Refused(f'{SSTACK_SOURCE_ENV}={path!r}: unreadable ({type(e).__name__}: {e}) - the sigma-stack threshold is not '
                      f'known - REFUSING')
    raise Refused(f'{SSTACK_SOURCE_ENV}={path!r} holds no CONFIG[\'SIGMA_THRESHOLD\'] - the sigma-stack threshold is not known - '
                  f'REFUSING')


def _ge(sorted_list, thr):
    """how many values of an ascending list are >= thr"""
    import bisect
    return len(sorted_list) - bisect.bisect_left(sorted_list, thr)


class Frozen:
    """__FROZEN__ in the builder's namespace (the module text, FROZEN STATISTICS). mode 'passthrough' (and '', 'record'):
    every hook returns the builder's own value. mode 'delta': the all-nights build's value (record: its builder_frozen.json)
    plus the source's own detections. g: the grouping Hook (design B). ns: the builder's namespace (set before it runs)."""

    def __init__(self, mode, g, record=None, touch=''):
        if mode not in FROZEN_MODES:
            raise Refused(f'EXOPIPE3_FROZEN_MODE={mode!r} is not one of {FROZEN_MODES} - REFUSING')
        if touch not in ('', 'all'):
            raise Refused(f"EXOPIPE3_FROZEN_TOUCH={touch!r} is not '' or 'all' - REFUSING")
        self.mode, self.g, self.ns = mode, g, None
        self.active = mode == 'delta'
        self.touch_all = touch == 'all'
        self.rec, self.rec_path, self.rec_sha1 = None, None, ''
        self.held_from, self.held_seen, self.held_file = {}, {}, None
        self.newest = None
        self._ready = False
        self._fp_checked = False
        if mode and not g.active:
            raise Refused(f'EXOPIPE3_FROZEN_MODE={mode!r} needs the design-B grouping (EXOPIPE3_GROUPING_MODE=design-b) - REFUSING')
        if not self.active:
            return
        for v in ('P3_REP_DENSITY_CSV', 'P3_DETREC_BUILDER_OUT'):
            if os.environ.get(v):
                raise Refused(f'a delta build with {v} set: that input / record is of an all-nights build - REFUSING')
        if not record or not os.path.exists(record):
            raise Refused(f'EXOPIPE3_FROZEN_RECORD={record!r}: no record of the all-nights build ({FROZEN_RECORD}; the all-nights '
                          f'build writes it under EXOPIPE3_FROZEN_MODE=record) - REFUSING')
        with open(record, 'rb') as f:
            data = f.read()
        self.rec_path, self.rec_sha1 = os.path.abspath(record), hashlib.sha1(data).hexdigest()
        self.rec = json.loads(data.decode())
        if self.rec.get('version') != FROZEN_VERSION:
            raise Refused(f'{record}: record version {self.rec.get("version")!r}, this runner reads {FROZEN_VERSION} - REFUSING')
        if (self.rec.get('tier'), self.rec.get('repeat_rungs')) != (g.tier, g.rungs):
            raise Refused(f'{record}: the all-nights build ran for tier {self.rec.get("tier")!r} with repeat rungs '
                          f'{self.rec.get("repeat_rungs")!r}, this delta build for {g.tier!r} with {g.rungs!r} - REFUSING')
        if not isinstance(self.rec.get('builder_removed'), dict) or not isinstance(self.rec.get('pins'), dict):
            raise Refused(f'{record}: no record of the detections the all-nights build did not serve (builder_removed) or of '
                          f'its gate inputs (pins): a delta build could re-admit them (ruling (1)) - REFUSING')
        # F12: what stays out of a touched identity (ruling (1)): the all-nights build's unserved detections, then the earlier
        # per-hour deltas' (the first build that did not serve a detection names it)
        self.held_from = {c: [o, 'all-nights build'] for c, o in self.rec['builder_removed'].items()}
        hp = os.environ.get(HELD_ENV) or ''
        if hp:
            try:
                with open(hp, 'rb') as f:
                    raw = f.read()
                doc = json.loads(raw.decode())
                held = doc['held']
                if doc.get('version') != 1 or not isinstance(held, dict) or not all(
                        isinstance(v, list) and len(v) == 2 for v in held.values()):
                    raise ValueError('not version 1 with held {cand_id: [outcome, where]}')
            except (OSError, ValueError, KeyError) as e:
                raise Refused(f'{HELD_ENV}={hp!r}: unreadable ({type(e).__name__}: {e}) - REFUSING')
            for c, v in held.items():
                self.held_from.setdefault(c, v)
            self.held_file = dict(path=os.path.abspath(hp), sha1=hashlib.sha1(raw).hexdigest(), detections=len(held))
            q = doc.get('newest')
            if q:
                try:
                    with open(q['path'], 'rb') as f:
                        raw = f.read()
                    if hashlib.sha1(raw).hexdigest() != q['sha1']:
                        raise ValueError('its sha1 is not the one named')
                    doc = json.loads(raw.decode())
                    rows = collections.defaultdict(dict)
                    for c, (x, dg) in doc['rows'].items():
                        rows[x][c] = dg
                    self.newest = dict(rows=dict(rows), held=set(doc['held']))
                except (OSError, ValueError, KeyError, TypeError) as e:
                    raise Refused(f'{hp}: the newest earlier delta record {q!r} does not read ({type(e).__name__}: {e}) - REFUSING')
        want = self.rec.get('omission') or {}
        why = (g.omission.extends(want) if g.omission is not None else ('' if not want else 'no table'))
        if why:
            raise Refused(f'{record}: the all-nights build dropped the OMIT cells of the deep-omission decision table with sha256 '
                          f'{str(want.get("sha256") or "none")[:12]} (coverage record {str(want.get("cells_sha256") or "none")[:12]}'
                          f'), this delta build those of '
                          + (f'{g.omission.sha256[:12]} (coverage record {g.omission.cells_sha256[:12]})' if g.omission is not None
                             else 'none') + f' ({why}) - a delta build stands on the table its all-nights build was made under, '
                          f'or an append to it (an appended night\'s verdicts) - REFUSING')

    # ---- what a delta build knows once the builder has read its rows ---------------------------------------------------------
    def _prepare(self):
        if self._ready:
            return
        ns, T, rec = self.ns, self.g.T, self.rec
        np = ns['np']
        rows = ns['rows']                                   # the input rows after the leak veto
        ids = [r['cand_id'] for r in rows]
        have = set(ids)
        frozen = set(rec['rows'])
        gone = sorted(frozen - have)
        if gone:
            raise Refused(f'{len(gone)} detection(s) of the all-nights build are not in this build\'s input after the leak veto '
                          f'(e.g. {gone[:3]}): the input is not that build\'s rows plus appended nights - REFUSING')
        back = sorted(have & set(rec.get('vetoed') or ()))
        if back:
            raise Refused(f'{len(back)} detection(s) the all-nights build\'s leak veto removed are in this build (e.g. {back[:3]}):'
                          f' the leak-veto tables do not hold that build\'s - REFUSING')
        self.new = have - frozen
        miss = [c for c in ids if c not in T]
        if miss:
            raise Refused(f'{len(miss)} input detection(s) are not in the grouping table (e.g. {miss[:3]}) - a stale grouping: '
                          f'group again - REFUSING')
        self.ident = {c: T[c]['identity_id'] for c in ids}
        self.of_ident = collections.defaultdict(list)
        for c in ids:
            self.of_ident[self.ident[c]].append(c)
        touched, changed = {}, set()
        for c in ids:
            e = T[c]
            if c in self.new:
                changed.add(e['identity_id'])
            else:
                was = rec['rows'][c]
                if e['identity_id'] != was[0] or self.g.group_digest(e['multiples_id']) != was[1]:
                    changed.add(e['identity_id'])
            if self.touch_all:
                touched.setdefault(e['identity_id'], 'all (EXOPIPE3_FROZEN_TOUCH)')
            elif c in self.new:
                touched[e['identity_id']] = 'new detection'
            elif e['identity_id'] in changed:
                touched.setdefault(e['identity_id'], 'regrouped')
        self.touched_why = touched
        self.changed = changed      # touched by a new detection or a regrouping (F12 holds only there: an identity touched
                                    # only by EXOPIPE3_FROZEN_TOUCH=all is judged on the record's own members, as before)
        # per band: which input rows are the all-nights build's, and each identity's rows
        self.fmask, self.rows_of, self.fsnr = {}, {}, {}
        for band, br in ns['byband'].items():
            self.fmask[band] = np.array([r['cand_id'] in frozen for r in br], bool)
            by = collections.defaultdict(list)
            for i, r in enumerate(br):
                by[self.ident[r['cand_id']]].append(i)
            self.rows_of[band] = dict(by)
            self.fsnr[band] = np.sort(np.array([abs(r['_snr']) for r in br if r['cand_id'] in frozen], float))
        # the all-nights build's sources before its 7-8 sigma gate, with the identity each belongs to NOW
        self.fb, self.fs, self.fx = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        for band, snr, best, smp, name in rec['sources']:
            if best not in T:
                raise Refused(f'the all-nights build\'s source {name} {band} (best detection {best}) is not in the grouping table '
                              f'- REFUSING')
            v = abs(float(snr))
            self.fb[band].append(v)
            if smp:
                self.fs[smp].append(v)
            self.fx[T[best]['identity_id']].append((band, v, smp, name))
        for d in (self.fb, self.fs):
            for v in d.values():
                v.sort()
        # the bands in the builder's own order of summation (E_allbands sums over its output bands), then any band only the
        # record holds
        self.rec_only_bands = [b for b in rec['bands'] if b not in ns['byband']]
        self._own = {}
        self._ready = True

    def touched(self, identity_id):
        self._prepare()
        return identity_id in self.touched_why

    def _x(self, mem):
        return self.ident[mem[0]['cand_id']]

    def _own_rows(self, band, x, new_only=True):
        br = self.ns['byband'].get(band, [])
        return [br[i] for i in self.rows_of.get(band, {}).get(x, ()) if not new_only or br[i]['cand_id'] in self.new]

    # ---- F1, F2: the other bands a source is matched against ------------------------------------------------------------------
    def other_band(self, b2, pos, mem):
        if not self.active:
            return pos
        self._prepare()
        mask = self.fmask[b2].copy()
        for i in self.rows_of[b2].get(self._x(mem), ()):
            mask[i] = True
        if mask.all():
            return pos
        c2, s2, f2, k2 = pos
        return c2[mask], s2[mask], f2[mask], [k for k, m_ in zip(k2, mask) if m_]

    def sys_as(self, b2, value, mem):
        if not self.active:
            return value
        if b2 in self.rec['sys_as']:
            return self.rec['sys_as'][b2]
        own = self._own_rows(b2, self._x(mem), new_only=False)     # a band the all-nights build had no detection in
        ns = self.ns
        return float(ns['np'].median([ns['_sys_det'](r) for r in own])) if own else value

    # ---- F3, F5: epochs --------------------------------------------------------------------------------------------------------
    def nights(self, base, mem, cells, band):
        if not self.active:
            return base
        return set(base) | {r['date'] for r in self._own_rows(band, self._x(mem)) if r['lst'] in cells}

    def cover(self, M, s_, band, ra_, dec_):
        if not self.active:
            return M
        ns = self.ns
        x = self.g.T[s_['best_cand_id']]['identity_id']
        seen = ns['nsearched']
        wins = {(r['lst'], r['date']) for r in self._own_rows(band, x) if r['date'] not in seen.get((r['lst'], band), ())}
        return M + sum(1 for l_, _d in wins if ns['_elev'](l_, ra_, dec_) >= ns['EFLOOR'])

    # ---- F4: the band's S/N list of the repeat statistic ------------------------------------------------------------------------
    def snrs(self, cur, band, br, s_):
        if not self.active:
            return cur
        if self.ns.get('_wts') is not None:
            raise Refused('a delta build with a weighted null density (P3_REP_DENSITY_CSV) - REFUSING')
        np = self.ns['np']
        x = self.g.T[s_['best_cand_id']]['identity_id']
        own = [abs(r['_snr']) for r in self._own_rows(band, x)]
        return np.sort(np.concatenate([self.fsnr[band], np.array(own, float)])) if own else self.fsnr[band]

    # ---- F6 to F8: how many sources stand at or above a source's S/N -------------------------------------------------------------
    def _own_sources(self, x):
        o = self._own.get(x)
        if o is None:
            T = self.g.T
            o = self._own[x] = [s2 for s2 in self.ns['allsrc'] if T[s2['best_cand_id']]['identity_id'] == x]
        return o

    def _nb(self, band, thr, x):
        """the all-nights build's sources of the band at or above thr, without those that now belong to identity x, plus x's
        sources of this build"""
        return (_ge(self.fb.get(band, []), thr) - sum(1 for b_, v, _s, _n in self.fx.get(x, ()) if b_ == band and v >= thr)
                + sum(1 for s2 in self._own_sources(x) if s2['band'] == band and abs(s2['best_snr']) >= thr))

    def _xs(self, s):
        return self.g.T[s['best_cand_id']]['identity_id']

    def _bands(self):
        return list(self.ns['allout']) + [b for b in self.rec_only_bands if b not in self.ns['allout']]

    def n_ge(self, value, a, s):
        if not self.active:
            return value
        x = self._xs(s)
        return sum(self._nb(b, a, x) for b in self._bands())

    def E_band(self, value, smp, band, a, r_deg, s):
        if not self.active:
            return value
        ns = self.ns
        return self._nb(band, a, self._xs(s)) * ns['RHO'].get((smp, band), 0.0) * ns['np'].pi * r_deg ** 2

    def E_allbands(self, value, smp, a, r_deg, s):
        if not self.active:
            return value
        ns, x = self.ns, self._xs(s)
        return sum(self._nb(b, a, x) * ns['RHO'].get((smp, b), 0.0) for b in self._bands()) * ns['np'].pi * r_deg ** 2

    def n_obs_ge(self, value, smp, a, s):
        if not self.active:
            return value
        x = self._xs(s)
        return (_ge(self.fs.get(smp, []), a) - sum(1 for _b, v, s_, _n in self.fx.get(x, ()) if s_ == smp and v >= a)
                + sum(1 for s2 in self._own_sources(x) if s2['_matches'] and s2['_matches'][0][2] == smp
                      and abs(s2['best_snr']) >= a))

    # ---- F10, F11: the searchable footprint and the samples' densities on it -----------------------------------------------------
    def footprint_inputs(self, sha1=False):
        """What AREA and RHO are computed from, as far as a build can name it without computing them: the LSTs, and per band
        each Master image (path, size, modification time) and the beam; the cross-match list (its length and a digest of its
        positions and samples); the selection module the parent-exclusion test comes from (sha1 of its file)."""
        ns = self.ns
        np = ns['np']
        masters = {}
        for band in ns['BANDS']:
            ms = []
            for lst in ns['LSTS']:
                q = ns['master_path'](lst, band)
                if q and os.path.exists(q):
                    st = os.stat(q)
                    ms.append([lst, os.path.abspath(q), int(st.st_size), int(st.st_mtime_ns)]
                              + ([_sha1_file(q)] if sha1 else []))   # the record: a byte-identical copy is not a change
            masters[band] = ms
        xc = ns['xc']
        try:
            ra, dec = np.asarray(xc.ra.deg, float), np.asarray(xc.dec.deg, float)
        except AttributeError:
            ra, dec = np.array([c.ra.deg for c in xc], float), np.array([c.dec.deg for c in xc], float)
        h = hashlib.sha1()
        h.update(np.ascontiguousarray(ra).tobytes())
        h.update(np.ascontiguousarray(dec).tobytes())
        h.update('\n'.join(str(x) for x in ns['xsamples']).encode())
        sel = sys.modules.get('select_v3')
        return dict(lsts=[str(x) for x in ns['LSTS']], masters=masters,
                    beams={b: float(ns['BEAM_AS'][b]) for b in ns['BANDS'] if b in ns['BEAM_AS']},
                    xcat=dict(n=int(len(ra)), sha1=h.hexdigest()),
                    select_v3=_sha1_file(sel.__file__) if sel is not None and getattr(sel, '__file__', None) else '')

    def _footprint_check(self):
        """a delta build: the recorded footprint and densities stand only on the same LSTs, Masters, beams, cross-match list
        and selection module (bands the all-nights build did not hold are measured by this build)"""
        if self._fp_checked:
            return
        now, was = json.loads(json.dumps(self.footprint_inputs())), self.rec.get('footprint_inputs')
        if not isinstance(was, dict):
            raise Refused(f'{self.rec_path}: the record does not name what its footprint was computed from - REFUSING')
        bad = [k for k in ('lsts', 'xcat', 'select_v3') if now[k] != was.get(k)]
        img = os.path.abspath(self.ns['imgcsv'])          # the image table too, before the builder writes a file (close_delta
        if self.rec['inputs']['images']['sha1'] != (_sha1_file(img) if os.path.exists(img) else ''):   # checks it again)
            bad.append(f'the image table {img} (sha1)')
        for b in self.rec['area']:
            if now['beams'].get(b) != was.get('beams', {}).get(b):
                bad.append(f'beams of {b}')
            w_ = was.get('masters', {}).get(b) or []
            if [e[:2] for e in now['masters'].get(b) or []] != [e[:2] for e in w_] or masters_moved(w_):
                bad.append(f'masters of {b}')
        if bad:
            raise Refused(f'the searchable footprint and the sample densities of the all-nights build ({self.rec_path}) do not '
                          f'stand for this build: {", ".join(bad[:8])} differ(s) - build all nights again - REFUSING')
        self._fp_checked = True

    def measure_area(self, bands, AREA):
        """the bands whose footprint the builder measures itself: every band (not a delta build), or in a delta build only a
        band the all-nights build did not hold - the others' AREA is the record's"""
        if not self.active:
            return bands
        self._footprint_check()
        for b in bands:
            if b in self.rec['area']:
                AREA[b] = self.rec['area'][b]
        todo = [b for b in bands if b not in self.rec['area']]
        print(f'searchable footprint: the all-nights build\'s for {len(bands) - len(todo)} band(s) ({self.rec_path})'
              + (f'; measured here for {todo} (no detection of the all-nights build)' if todo else ''), flush=True)
        return todo

    def measure_rho(self, bands, RHO):
        if not self.active:
            return bands
        self._footprint_check()
        for k, v in self.rec['rho'].items():
            smp, band = k.rsplit('|', 1)
            if band in bands:
                RHO[(smp, band)] = v
        return [b for b in bands if b not in self.rec['area']]

    # ---- F9 ----------------------------------------------------------------------------------------------------------------------
    # ---- F12: an earlier build's unserved detections stay out of a touched identity (ruling (1)) ------------------------------
    def held(self, mem):
        """a delta build: ``mem`` without the detections an earlier build did not serve (held_from), when the identity is
        touched (an untouched identity is judged exactly as the build that removed them; one that stands as the newest earlier
        delta built it, on what that delta held); each held one is recorded (held_seen: band, date, outcome, where, identity).
        Otherwise ``mem`` itself."""
        if not self.active or not self.held_from or not any(m['cand_id'] in self.held_from for m in mem):
            return mem
        self._prepare()
        x = self._x(mem)
        if x not in self.changed:
            return mem
        hold = self.held_from.keys()
        if self.newest and self.newest['rows'].get(x) == {c: self.g.group_digest(self.g.T[c]['multiples_id']) for c in self.of_ident[x]}:
            hold = self.newest['held']
        out = []
        for m in mem:
            c = m['cand_id']
            if c in hold:
                self.held_seen[c] = [m.get('band', ''), m.get('date', '')] + list(self.held_from[c]) + [x]
            else:
                out.append(m)
        return out

    def unranked(self, s):
        if self.active:
            s['rank'] = ''
            s['review_dir'] = ''

    # ---- the two records ---------------------------------------------------------------------------------------------------------
    def outcomes(self):
        """{cand_id: why} of every input detection (after the leak veto) the build did not serve - the builder's own per-detection
        outcomes (its P3_DETREC_BUILDER_OUT logic, read from the same objects after every step): held by F12, band not built,
        the sigma-stack singleton gate, the 7-8 sigma size / axis gate, a source removed after the master catalogue, below the
        floor and unpromoted, unaccounted. Served = a member of a source with a rank and no 7-8 sigma verdict. REFUSES when the
        builder kept no per-band record (_DR_BAND): the removals would be lost and re-admitted by a delta build."""
        ns = self.ns
        dr = ns.get('_DR_BAND')
        if dr is None:
            raise Refused('the builder holds no per-band record of its members and removals (_DR_BAND) - no record of what it '
                          'did not serve - REFUSING')
        src_of, ss = {}, set()
        for _b, (mm, oo, ssr) in dr.items():
            for (_sid, _bb, dd), s_ in zip(mm, oo):
                for d_ in dd:
                    src_of[d_[0]] = s_
            ss |= {m['cand_id'] for m in ssr}
        final = {id(s_) for out in ns['allout'].values() for s_ in out}
        bands, thr = set(ns['BANDS']), float(ns['THR'])
        res = {}
        for r in ns['rows']:
            c = r['cand_id']
            s_ = src_of.get(c)
            if c in self.held_seen:
                why = f'held: {self.held_seen[c][2]} ({self.held_seen[c][3]})'
            elif r.get('band') not in bands:
                why = 'band not built'
            elif c in ss:
                why = 'sigma-stack singleton'
            elif s_ is None:
                why = 'unaccounted'
            elif s_.get('gate_7_8'):
                why = '7-8 sigma size/axis (source)'
            elif id(s_) not in final:
                why = 'source removed after the master catalogue'
            elif 'rank' in s_:
                continue
            else:
                why = f'source below {thr:g} sigma, unpromoted (the floor)'
            res[c] = why
        return res

    def pins(self):
        """The builder's gate inputs a delta build must share with its record: the sigma-stack threshold (the builder's, which
        must be config catalog.SSTACK_SOURCE's CONFIG['SIGMA_THRESHOLD']), the S/N floor THR, the 7-8 sigma gate, the elevation
        floor, the size / axis rule (SIZE_RULE_ENV) and the sha1 of each gate module's file (GATE_MODULES)."""
        ns = self.ns
        src = os.environ.get(SSTACK_SOURCE_ENV) or ''
        if not src:
            raise Refused(f'{SSTACK_SOURCE_ENV} unset: the sigma-stack threshold of the config (catalog.SSTACK_SOURCE) is not '
                          f'named - REFUSING')
        want = sstack_config(src)
        got = ns.get('SSTACK_THR')
        if got is None or float(got) != want:
            raise Refused(f'the builder\'s sigma-stack threshold {got!r} is not the config\'s {want} ({src}): its fallback or '
                          f'another source - REFUSING')
        mods = {}
        for name in GATE_MODULES:
            f = getattr(sys.modules.get(name), '__file__', None)
            mods[name] = _sha1_file(f) if f and os.path.isfile(f) else None
        try:
            size_rule = json.loads(os.environ.get(SIZE_RULE_ENV) or 'null')
        except ValueError as e:
            raise Refused(f'{SIZE_RULE_ENV} is not JSON ({e}) - REFUSING')
        return dict(sstack_thr=want, thr=float(ns['THR']),
                    efloor=float(ns['EFLOOR']) if ns.get('EFLOOR') is not None else None,
                    size_gate_7_8=os.environ.get('P3_SIZE_GATE_7_8', ''), size_rule=size_rule, modules=mods)

    def write_record(self, out_dir, builder_sha1, norm):
        """builder_frozen.json of an all-nights build, from the builder's namespace after it ran."""
        ns, g = self.ns, self.g
        gated, imgcsv = os.path.abspath(ns['gated_csv']), os.path.abspath(ns['imgcsv'])
        with open(gated, newline='') as f:
            sel = [r['cand_id'] for r in csv.DictReader(f)]
        kept = [r['cand_id'] for r in ns['rows']]
        if len(set(sel)) != len(sel) or len(set(kept)) != len(kept):
            raise Refused(f'{gated}: a cand_id twice - no frozen record - REFUSING')
        srcs = [[s['band'], float(s['best_snr']), s['best_cand_id'], (s['_matches'][0][2] if s['_matches'] else ''),
                 s['source_id']] for s in ns['allsrc']]
        ep = os.path.join(out_dir, 'E_params.json')
        try:
            with open(ep) as f:
                e_par = json.load(f)['best_snr']
        except (OSError, ValueError, KeyError) as e:
            raise Refused(f'{ep}: unreadable or without best_snr ({type(e).__name__}: {e}; the builder only prints when it '
                          f'cannot write it) - no frozen record - REFUSING')
        mine = collections.defaultdict(list)
        for band, snr, _b, _s, _n in srcs:
            mine[band].append(abs(snr))
        if {b: sorted(v) for b, v in mine.items() if v} != {b: v for b, v in e_par.items() if v}:
            raise Refused(f'{ep}: its S/N lists are not those of the sources this runner would record - no frozen record - REFUSING')
        lv = ns.get('_LV') or ''
        pt = os.environ.get('P3_TENMIN_PERTIE') or ''
        rec = dict(version=FROZEN_VERSION, builder=os.path.abspath(ns['__file__']), builder_sha1=builder_sha1,
                   builder_normalized_sha1=norm, tier=g.tier, repeat_rungs=g.rungs,
                   grouping_table=dict(path=os.path.abspath(g.table_path), sha1=g.table_sha1),
                   # the file the builder READ (builder_inputs/<out>.csv when the deep omission dropped rows, else the
                   # selection itself) and, when they differ, the selection it was made from
                   inputs=dict(selected=dict(path=gated, sha1=_sha1_file(gated), sha256=_sha256_file(gated), rows=len(sel)),
                               selection=(dict(path=g.input_path, sha256=_sha256_file(g.input_path))
                                          if g.input_path and g.input_path != gated else None),
                               images=dict(path=imgcsv, sha1=_sha1_file(imgcsv) if os.path.exists(imgcsv) else ''),
                               pertie=dict(path=os.path.abspath(pt), sha1=_sha1_file(pt)) if pt else None,
                               leakveto=(dict(dir=os.path.abspath(lv),
                                              tables={os.path.basename(q): _sha1_file(q)
                                                      for q in sorted(ns['_glob'].glob(f'{lv}/leakveto_*.csv'))}) if lv else None)),
                   bands=list(ns['BANDS']), sys_as={b: float(v) for b, v in ns['SYS_AS'].items()},
                   area={b: float(v) for b, v in ns['AREA'].items()}, footprint_inputs=self.footprint_inputs(sha1=True),
                   rho={f'{smp}|{band}': float(v) for (smp, band), v in ns['RHO'].items()},
                   sources=srcs,
                   rows={c: [g.T[c]['identity_id'], g.group_digest(g.T[c]['multiples_id'])] for c in kept},
                   # F12: every input detection the build did not serve, with why (held out of every delta build, ruling (1)),
                   # and the gate inputs a delta build must share
                   builder_removed=self.outcomes(), pins=self.pins(),
                   vetoed=sorted(set(sel) - set(kept)),
                   # the table's detections removed before the builder (selection / ephemeris), with the reason
                   removed=removed_before_builder(removed_dirs(g.input_path or gated), set(sel), g.T),
                   # the deep omission's decision table and the OMIT-cell rows dropped from the input before the builder
                   omission=g.omission.summary(g.omission_gone) if g.omission is not None else None)
        p = os.path.join(out_dir, FROZEN_RECORD)
        _write_json(p, rec)
        return p, len(kept), len(srcs)

    def close_delta(self, out_dir):
        """After a delta build: the checks against the record, builder_delta.json, and the two population files removed."""
        self._prepare()
        ns, rec, g = self.ns, self.rec, self.g
        np = ns['np']
        bad = []
        frozen = set(rec['rows'])
        for band, v in rec['sys_as'].items():           # the all-nights rows give the recorded systematic again
            fr = [r for r in ns['byband'].get(band, []) if r['cand_id'] in frozen]
            now = float(np.median([ns['_sys_det'](r) for r in fr])) if fr else None
            if now != v:
                bad.append(f'{band}: the all-nights rows give a median systematic {now!r}, the record holds {v!r}')
        self._footprint_check()                         # AREA and RHO are the record's (F10, F11): what they stand on is equal
        img = os.path.abspath(ns['imgcsv'])
        if rec['inputs']['images']['sha1'] != (_sha1_file(img) if os.path.exists(img) else ''):
            bad.append(f'{img} is not the all-nights build\'s image table (sha1)')
        pins = self.pins()                               # the gate inputs: the record's (the threshold, floor, rule, modules)
        bad += [f'gate input {k}: the record holds {rec["pins"].get(k)!r}, this build {pins[k]!r}'
                + (': an all-nights build under the present size limits comes before any single-night build'
                   if k == 'size_rule' else '')
                for k in sorted(pins) if k != 'modules' and rec['pins'].get(k) != pins[k]]
        mbad, resolved = module_pins_differ(rec['pins'].get('modules'), pins['modules'])
        bad += mbad
        if bad:
            raise Refused('the delta build does not stand on the all-nights build it names: ' + '; '.join(bad[:6])
                          + (f' (+{len(bad) - 6} more)' if len(bad) > 6 else '') + ' - REFUSING')
        built = collections.defaultdict(list)
        for band, out in ns['allout'].items():
            for s in out:
                built[g.T[s['best_cand_id']]['identity_id']].append(s)
        rows_x = collections.defaultdict(list)
        for r in ns['rows']:
            rows_x[self.ident[r['cand_id']]].append(r['cand_id'])
        # F12 (ruling (1)): what this build did not serve among its touched identities' detections (the next night's delta
        # holds them), and the held ones; a held detection served REFUSES
        out_ = self.outcomes()
        served = {d_[0] for _b, (mm, oo, _r) in ns['_DR_BAND'].items() for (_i, _bb, dd), s_ in zip(mm, oo)
                  if 'rank' in s_ and not s_.get('gate_7_8') for d_ in dd}
        back = sorted(served & set(self.held_from))
        if back:
            raise Refused(f'{len(back)} detection(s) an earlier build did not serve would be served (e.g. {back[:3]}): ruling (1) '
                          f'"no for earlier verdicts" - REFUSING')
        removed_here = {c: w for c, w in out_.items() if self.ident.get(c) in self.changed and c not in self.held_seen}
        touched = []
        for x in sorted(self.touched_why):
            cands = rows_x[x]
            n_new = sum(1 for c in cands if c in self.new)
            touched.append(dict(
                identity_id=x, identity_name=g.T[cands[0]]['identity_name'], why=self.touched_why[x],
                kind='new' if n_new == len(cands) else ('extended' if n_new else 'regrouped'),
                detections=len(cands), new_detections=n_new,
                sources=sorted([s['band'], s['source_id'], int('rank' in s and not s.get('gate_7_8'))] for s in built.get(x, [])),
                replaces=sorted([b_, n_] for b_, _v, _s, n_ in self.fx.get(x, ()))))
        for name in ('E_params.json', 'README_source_catalogs.txt'):
            q = os.path.join(out_dir, name)
            if os.path.exists(q):
                os.remove(q)                 # they describe a population this directory does not hold
        with open(os.path.abspath(ns['gated_csv']), newline='') as f:
            sel = {r['cand_id'] for r in csv.DictReader(f)}
        p = os.path.join(out_dir, DELTA_RECORD)
        _write_json(p, dict(version=FROZEN_VERSION, frozen_record=self.rec_path, frozen_record_sha1=self.rec_sha1,
                            # the selected detections the leak veto removed (as builder_frozen.json): with `rows`, every
                            # detection this build read - the cumulative's gate compares that set with the present table's
                            vetoed=sorted(sel - {r['cand_id'] for r in ns['rows']}),
                            # the table's detections removed before the builder (selection / ephemeris), with the reason
                            removed=removed_before_builder(removed_dirs(g.input_path or ns['gated_csv']), sel, g.T),
                            omission=g.omission.summary(g.omission_gone) if g.omission is not None else None,
                            grouping_table=dict(path=os.path.abspath(g.table_path), sha1=g.table_sha1),
                            touch_all=self.touch_all, input_detections=len(ns['rows']), new_detections=len(self.new),
                            rows={r['cand_id']: [g.T[r['cand_id']]['identity_id'],
                                                 g.group_digest(g.T[r['cand_id']]['multiples_id'])] for r in ns['rows']},
                            touched=touched,
                            # F12: the touched identities' detections this build did not serve, with why (held by the next
                            # night's delta), and those it held: [band, date, why, where removed, identity]
                            builder_removed=removed_here, held=self.held_seen, held_file=self.held_file, pins=pins,
                            # the gate modules this build did not load (None in pins), whose file on its path has the
                            # record's sha1 (module_pins_differ)
                            modules_resolved_unloaded=resolved,
                            checks=dict(sys_as=len(rec['sys_as']),
                                                         footprint='the record\'s; LSTs, Masters, beams, cross-match list '
                                                                   'and selection module equal to the all-nights build\'s',
                                                         images='same sha1 as the all-nights build',
                                                         pins='the gate inputs are the record\'s (a gate '
                                                              'module this build did not load: its file on its '
                                                              'path)')))
        if resolved:
            print(f'FROZEN-BUILDER delta: gate module(s) this build did not load, resolved on its path to the '
                  f'record\'s file (sha1): {resolved}', flush=True)
        return p, len(touched), len(self.new)


def run(builder, args, mode, table=None, tier=None, rungs='multiples-level', accepted=(), table_sha1=None, provenance=False,
        frozen_mode='', frozen_record=None, frozen_touch='', frozen_accepted=(), omission=None, omission_sha256=None,
        omission_cells_sha256=None):
    """Run the patched builder as __main__ (its file name, its directory first on sys.path, sys.argv = [builder] + args).
    accepted: the path-normalized sha1s the patches were written for (any other builder REFUSES). omission / omission_sha256 /
    omission_cells_sha256: the 10-minute deep-omission decision table, its sha256 and its coverage record's sha256 (DEEP
    OMISSION in the module text; required for a 10-minute design-B build, refused otherwise)."""
    builder = os.path.abspath(builder)
    with open(builder) as f:
        src = f.read()
    sha1 = hashlib.sha1(src.encode()).hexdigest()
    norm = normalized_sha1(builder, src)
    accepted = [a for a in accepted if a]
    if not accepted:
        raise Refused('EXOPIPE3_GROUPING_BUILDER_SHA1 is empty: the accepted builders must be named (config '
                      'catalog_grouping.BUILDER_SHA1) - REFUSING')
    if norm not in accepted:
        raise Refused(f'the builder {builder} (path-normalized sha1 {norm}) is not one the grouping patches were written and '
                      f'checked for ({len(accepted)} accepted, config catalog_grouping.BUILDER_SHA1) - re-port '
                      f'lib/catalog/wraps/builder_grouping.py - REFUSING')
    if frozen_mode not in FROZEN_MODES:
        raise Refused(f'EXOPIPE3_FROZEN_MODE={frozen_mode!r} is not one of {FROZEN_MODES} - REFUSING')
    patch_frozen = frozen_mode in ('delta', 'passthrough')
    if frozen_mode == 'record' and norm not in [a for a in frozen_accepted if a]:
        # the record mode patches nothing: a builder accepted for the grouping but not pinned for the frozen statistics (an older
        # frozen tree's) builds all nights as before and writes NO record - a delta build on it then refuses for want of one
        print(f'FROZEN-BUILDER record skipped: the builder {builder} (path-normalized sha1 {norm}) is not one whose population-wide '
              f'quantities were listed (EXOPIPE3_FROZEN_BUILDER_SHA1): no {FROZEN_RECORD} is written', flush=True)
        frozen_mode = ''
    if frozen_mode and norm not in [a for a in frozen_accepted if a]:
        raise Refused(f'EXOPIPE3_FROZEN_MODE={frozen_mode}: the builder {builder} (path-normalized sha1 {norm}) is not the one '
                      f'whose population-wide quantities were listed for the frozen statistics (EXOPIPE3_FROZEN_BUILDER_SHA1, '
                      f'config catalog_grouping.FROZEN_BUILDER_SHA1) - REFUSING')
    patched, names = patch(src, frozen=patch_frozen)
    hook = Hook(mode, table, tier, rungs, table_sha1)
    hook.table_path = table or ''
    args = list(args)
    out_dir = (args[1] if os.path.isabs(args[1]) else os.path.join(os.getcwd(), args[1])) if len(args) >= 2 else None
    if args:
        hook.input_path = os.path.abspath(args[0])
    if omission and not hook.active:
        raise Refused(f'{OMISSION_ENV} names a decision table under EXOPIPE3_GROUPING_MODE={mode!r}: the drop exists only '
                      f'under design B - REFUSING')
    if hook.active and tier == '10min':
        if not omission or not omission_sha256 or not omission_cells_sha256:
            raise Refused(f'{OMISSION_ENV} / {OMISSION_SHA256_ENV} / {OMISSION_CELLS_SHA256_ENV} unset: a 10-minute build under design B drops the deep '
                          f'omission\'s OMIT cells (its grouping holds none of their detections) - name the decision table '
                          f'the grouping run recorded (grouping_stage.recorded_omission) - REFUSING')
        if len(args) < 2:
            raise Refused('a 10-minute build under design B needs its input and output directory - REFUSING')
        hook.omission = Omission(omission, omission_sha256, omission_cells_sha256)
        args[0], hook.omission_gone = omission_input(args[0], out_dir, hook.omission)
    elif omission:
        raise Refused(f'{OMISSION_ENV} names a decision table for tier {tier!r}: the deep omission of the builder input is the '
                      f'10-minute tier\'s - REFUSING')
    frozen = Frozen(frozen_mode, hook, frozen_record, frozen_touch)
    hook.frozen = frozen
    mod = types.ModuleType('__main__')
    mod.__file__ = builder
    mod.__dict__['__GROUPING__'] = hook
    mod.__dict__['__FROZEN__'] = frozen
    mod.__dict__['__builtins__'] = __builtins__
    hook.ns = frozen.ns = mod.__dict__
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.path.dirname(builder)] + [p for p in sys.path if os.path.abspath(p or '.') != here]
    sys.argv = [builder] + list(args)
    sys.modules['__main__'] = mod
    print(f'GROUPING-BUILDER start: builder {builder} sha1 {sha1}; patches {len(names)} ({",".join(names)}); mode {mode}; '
          f'tier {tier}; repeat rungs {rungs}; table {table or "-"} sha1 {hook.table_sha1 or "-"} ({len(hook.T)} detections)'
          + (f'; frozen statistics: {frozen_mode}' + (f', record {frozen.rec_path} sha1 {frozen.rec_sha1}' if frozen.active else '')
             + (', every identity touched' if frozen.active and frozen.touch_all else '') if frozen_mode else '')
          + (f'; deep omission {hook.omission.path} sha256 {hook.omission.sha256[:16]} ({len(hook.omission.keys)} OMIT keys): '
             f'{len(hook.omission_gone)} input row(s) in OMIT cells'
             + (f' or in the below-floor list (sha256 {hook.omission.floor_sha256[:16]})' if hook.omission.floor_sha256 else '')
             + f' dropped, the builder reads {args[0]}'
             if hook.omission is not None else ''),
          flush=True)
    code = compile(patched, builder, 'exec')
    exec(code, mod.__dict__)
    if hook.omission is not None:
        n_out = omission_outcomes(os.environ.get('P3_DETREC_BUILDER_OUT') or '', hook.omission_gone, out_dir, hook.omission)
        if n_out:
            print(f'DETREC-BUILDER deep omission: {n_out} dropped detection(s) recorded with outcome {OMIT_OUTCOME!r}'
                  + (f' or {FLOOR_OUTCOME!r} or {SUN_OUTCOME!r}' if hook.omission.floor else ''), flush=True)
    rec_sha256 = ''
    if frozen_mode == 'record':
        p, n_rows, n_src = frozen.write_record(out_dir, sha1, norm)
        with open(p, 'rb') as f:
            rec_sha256 = hashlib.sha256(f.read()).hexdigest()
        print(f'FROZEN-BUILDER record: {p}: {n_rows} input detections after the leak veto, {n_src} sources', flush=True)
    elif frozen.active:
        p, n_t, n_new = frozen.close_delta(out_dir)
        print(f'FROZEN-BUILDER delta: {p}: {n_new} detection(s) the all-nights build did not have, {n_t} touched identities; '
              f'checks against {frozen.rec_path} passed', flush=True)
    if provenance and hook.active and len(args) >= 2:
        p = os.path.join(out_dir, PROVENANCE)
        with open(p + '.tmp', 'w') as f:
            json.dump(dict(table=os.path.abspath(table), table_sha1=hook.table_sha1, tier=tier, repeat_rungs=rungs,
                           builder=builder, builder_sha1=sha1, builder_normalized_sha1=norm, rows_checked=len(hook.checked),
                           input=hook.input_path, builder_input=os.path.abspath(args[0]),
                           omission=(dict(hook.omission.ref(), dropped=len(hook.omission_gone))
                                     if hook.omission is not None else None),
                           # binds builder_frozen.json to this directory: the cumulative's gate (lib/serve/sublst_build.
                           # grouping_mix) certifies a directory only from the record whose sha256 is named here
                           **({'frozen_record_sha256': rec_sha256} if rec_sha256 else {})),
                      f, indent=1, sort_keys=True)
        os.replace(p + '.tmp', p)
    print(f'GROUPING-BUILDER done: builder sha1 {sha1}; mode {mode}; {len(hook.checked)} input rows checked against the grouping',
          flush=True)


def main(argv):
    if len(argv) < 5:
        sys.exit('usage: builder_grouping.py <builder .py> <selected_K.csv> <out dir> <images csv>  (env EXOPIPE3_GROUPING_*)')
    try:
        run(argv[1], argv[2:], os.environ.get('EXOPIPE3_GROUPING_MODE', ''), os.environ.get('EXOPIPE3_GROUPING_TABLE'),
            os.environ.get('EXOPIPE3_GROUPING_TIER'), os.environ.get('EXOPIPE3_GROUPING_RUNGS', 'multiples-level'),
            accepted=os.environ.get('EXOPIPE3_GROUPING_BUILDER_SHA1', '').split(','),
            table_sha1=os.environ.get('EXOPIPE3_GROUPING_TABLE_SHA1') or None,
            provenance=os.environ.get('EXOPIPE3_GROUPING_PROVENANCE') == '1',
            frozen_mode=os.environ.get('EXOPIPE3_FROZEN_MODE', ''), frozen_record=os.environ.get('EXOPIPE3_FROZEN_RECORD'),
            frozen_touch=os.environ.get('EXOPIPE3_FROZEN_TOUCH', ''),
            frozen_accepted=os.environ.get('EXOPIPE3_FROZEN_BUILDER_SHA1', '').split(','),
            omission=os.environ.get(OMISSION_ENV) or None, omission_sha256=os.environ.get(OMISSION_SHA256_ENV) or None,
            omission_cells_sha256=os.environ.get(OMISSION_CELLS_SHA256_ENV) or None)
    except Refused as e:
        print(f'GROUPING-BUILDER REFUSING: {e}', flush=True)
        sys.exit(2)


if __name__ == '__main__':
    main(sys.argv)
