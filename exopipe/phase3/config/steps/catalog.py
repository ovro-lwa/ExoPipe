"""Configuration of `exopipe3 catalog` - every tunable of the command, one section per stage or tier.

Units folded here: catalog-deep, catalog-incremental, catalog-tiers. A key in its section's PROTECTED_KEYS is locked
(a mirror of in-place code, a pinned input or a ruling-fixed value: it changes only by a commit); RULED names the
ledger ID of the ruling behind a key. Per run: --set SECTION.KEY=VALUE or --config FILE; `exopipe3 config --step catalog` lists the sections.
"""
from exopipe.phase3.config import _Section
from exopipe.phase3.config.shared import paths as _paths


# =====================================================================================================================
# unit catalog-deep (was exopipe/phase3/_cfgdraft_catalog-deep.py)
# Unit catalog-deep: the config sections of `exopipe3 catalog` shared by every tier, and the deep ones.
#
# Source: plan/specs/catalog.md section 3 (values = production values at exopipe_ops 0c1580c / clv15 9b6525d / exopipe
# 03ca797; each line names its source file:line and its ruling). Paths named 'ops' = /lustre/gh/main/exopipe_ops,
# 'clv' = /lustre/gh/main/clv15.
#
# Binding of each key during the refactor window (DESIGN 11.1: the step calls clv15 / exopipe_ops modules IN PLACE):
#   [env:X]   passed to the in-place module as environment variable X (the module reads it today)
#   [arg:--x] passed as that command-line argument
#   [lit:F:N] a literal in the in-place module F at line N. lib/catalog/deep_binding.BINDINGS reads each such literal from
#             the module's source (AST, nothing imported) at the start of every deep run and REFUSES when it differs from the
#             config key (spec 1.3 item 5). The bound keys of these sections are in their PROTECTED_KEYS ("window-bound"): an
#             override would change nothing while the module carries its own literal, and the record would lie. A bound key of
#             a shared section (astrometry, fitting, paths) is refused by the step at its first unit.
#   [step]    used by the step's own (ported) code (steps/catalog.py, lib/catalog/deep_*.py)
# Protection uses the section metas the config machinery honours (refactor decisions 2026-10-13, _CROSSCHECK.md item 4): PROTECTED_KEYS
# (no --set / --config) and RULED (override only with --ruling-for or into a non-production --out).
# Shared roots are NOT repeated here (decision item 3): CFG.paths.TRANSIENTS_ROOT (deep run dirs), COADD_SB_ROOT (masters),
# PHASE3_ARCHIVE_ROOT + ARCHIVE_RUN (searched frames), CLV15_ROOT (sample catalogues), OPS_ROOT (search state); the
# exopipe_ops root of the in-place modules is core.env.legacy_root('exopipe_ops') and the interpreter is the site PYTHON key
# catalog.DEEP_PYTHON. Parent catalogues are built ONLY by `exopipe3 masters --tier deep --stages sources` (decision item 6):
# catalog preflight assembles the per-pass snapshot of the current ones and refuses naming that command.
#
# Sections the TIER modules own (catalog_sublst, catalog_sublst_tie, catalog_sublst_veto, catalog_snapshot) are NOT here:
# they belong to config/steps/catalog.py. Per-tier dicts below carry the sub-LST / snapshot entries of the shared
# sections (spec section 3), so the tier draft must not redefine these sections.
# =====================================================================================================================

class catalog(_Section):
    """exopipe3 catalog - roots, run labels and reference inputs shared by every stage and tier; deep chain orchestration."""
    PROTECTED_KEYS = ('SOLAR_AUDIT', 'PULSARS_CSV', 'XMATCH_FILES', 'TABLES_DEEP', 'TABLES_SUBLST',      # spec 3 (reference inputs)
                      'DEEP_ROOTS_CSV', 'DEEP_PARENT_CANDIDATES', 'DEEP_PARENT_DIR_DEFAULT', 'SITE_LAT_DEG',   # window-bound
                      'SITE_LON_DEG', 'SITE_HEIGHT_M', 'BAND_CLASS', 'COLLECT_ROOTS', 'DEEP_STAGING_ATTEMPTS')
    # ---- deep run (tier B13-B14)
    DEEP_RUN_LABEL = 'P3S5'                               # current deep generation label (default_out only; --run is required); ops/fork_serve_p3s5_20261008.sh:31 [env:P3S_LABEL]
    DEEP_LABEL_PREFIX = 'P3S'                             # labels that are deep runs: fitted-position stage runs only for them; ops/p3s3_pass.sh:48-52 [step]
    DEEP_FORK_SKIP_PREFIX = 'P3T'                         # labels whose fork is skipped (the retired 10-minute generation); ops/p3s3_pass.sh:89 [step]
    COLLECT_ROOTS = ('/lustre/gh/main/phase3_collect', '/data07/gh/phase3/transients')   # newest first; ops/p3s3_sources.py:26 [env:P3S3_COLLECT_ROOTS] (2026-09-14)
    DEEP_STATE_DIR = '{ops_root}/{label_lower}_state'     # published_<S>.csv + markers_<S>/ ({ops_root} = paths.OPS_ROOT); ops/p3s3_sources.py:41, ops/p3s3_stale_exclusions.py:12 [env:P3S3_STATE_DIR]; a non-production --out gets a COPY under <out>/_state/
    DEEP_STAGING_ATTEMPTS = '/fast/gh/main/phase3/p3s3_staging/attempts'  # node-local attempt roots the harvest pulls from; ops/p3s3_sources.py:42, ops/p3s3_harvest_published.sh:11 [step]
    DEEP_ROOTS_CSV = '/lustre/gh/main/exopipe_ops/s2search_state/roots.csv'   # cell -> co-add root; ops/p3s2_frames.py:17 [env:P3S2_ROOTS_CSV]; ops/p3s2_conform.py:130 [lit]
    DEEP_PARENT_SNAPSHOT = '/fast/gh/main/phase3/p3s5_parents_union_{utc}'  # per-pass parent snapshot (production); ops/fork_serve_p3s5_20261008.sh:15 [env:P3_PARENT_DIR]; non-production --out: <out>/_parents/p3s5_parents_union_{utc} (never lwacalim07 /fast)
    DEEP_PARENT_CANDIDATES = ('/lustre/gh/main/phase3_collect/p3s5_collect_lwacalim07/parent_catalogs',
                              '/lustre/gh/main/phase3_collect/p3s5_collect_lwacalim09/parent_catalogs',
                              _paths.PARENT_UNION_20261014)   # ops/p3s5_parent_union.py:13-14 [lit] (production 8176bc3, 2026-10-17: the Lustre copy of the 10-14 union replaced Run_P3S4/parent_catalogs)
    DEEP_PARENT_DIR_DEFAULT = _paths.PARENT_UNION   # ops/gate_inputs.py:22 module default (production da8f20e, 2026-11-18: the 10-14 union was stale on 47 cells after Master rebuilds); the step ALWAYS sets P3_PARENT_DIR (B-59) [lit]
    DEEP_PASS_LOG = 'fork_serve_20261008.log'             # production's pass log in the deep run directory: 'pass start (parents DIR)' opens a pass, 'FORK SERVE DONE' ends it finished; ops/fork_serve_p3s5_20261008.sh:14, 33, 51 [step]
    PARENT_FROM_PASS = 'pass'                             # the value of photometry --parent-dir, catalog --inc-parents and pages --deep-parent-dir that names the parent snapshot of the deep run's latest FINISHED table pass (deep_records.pass_parent_dir: the v2 preflight record or DEEP_PASS_LOG, the newer pass); the per-hour chain (runner.CHAINS['epoch']) passes it; still never a default (B-59) [step] (new: chain)
    DEEP_PARENT_TEST_SAMPLE = 24                          # cells whose parent catalogue digest the parent_snapshot content test re-reads against the master (seeded sample; every cell is checked structurally) [step] (new: content test)
    SEARCH_QUARANTINE_FALLBACK = True                     # target beam read from Run_SEARCH_QUARANTINE_* when the frame moved (2026-10-08); ops/gate_inputs.py:144-153 (B-30, B-59: fallback kept, counted)
    INSTALL_LOCK = '{ops_root}/membership_rebuild_20261007/.install.lock'   # held from the parent snapshot to the fork I content test; ops/fork_serve_p3s5_20261008.sh:18-19, 38-39 [step] -> runner lease 'deep-install' (K7). Taken only by a run that writes a production root
    # ---- reference inputs (versioned paths; a missing enabled input refuses - B-58)
    SOLAR_AUDIT = '/lustre/pipeline/exopipe/phase3/QA/solar_contamination_audit.csv'   # daytime gate quarantine bands; ops/p3s2_conform.py:315 [lit] (R-DAYTIME-GATE-DEEP-CONFORM; B-35 open)
    PULSARS_CSV = '/lustre/gh/main/clv15/pulsars_atnf.csv'   # pulsar-source consistency; ops/p3s2_conform.py:363 (Gregg 2026-09-28, R-PULSAR-TABLE-EXEMPTION-PULSAR-MUST-BE-THE-PARENT)
    XMATCH_FILES = ('pulsars_atnf', '10pc', '25pc', 'Hot_Warm_Jupiters', 'flare_ucd', 'sydney_stars', 'LPTs')   # ops/source_localization.py:64 [lit]; 50 pc omitted by absent file (R-P3S2-PAGE-STANDARDS; contract 48)
    TABLES_DEEP = '/lustre/gh/main/exopipe/exopipe/common/parent_curve_tables.json'          # deep singles + multiples tables; ops/multiples_fork.py:57 [lit]; parent_curve_table.tables()
    TABLES_SUBLST = '/lustre/gh/main/exopipe/exopipe/common/parent_curve_tables_sublst.json' # sub-LST tables (frozen tree copy in production); ops/sublst_catalogs.sh:75 [env:P3_TABLE_EXTRA]
    FOOTPRINT_CAT_DIR = {'deep': '/fast/gh/fp_artifact_investigation/support/bdsf_catalogs_aug',          # lwacalim07 /fast, 345 files, 1.5 GB (2026-10-13); ops/select_v3.py:20 [env:P3_FOOTPRINT_CAT_DIR default] (B-36 open)
                         'sublst': '/lustre/gh/main/phase3/sublst/catalog_inputs/bdsf_catalogs_aug_{lst}'}  # 19h: no suffix; ops/sublst_catalogs.sh:26
    # ---- site copies the in-place modules carry (B-42 open; listed so the binding check sees every copy)
    SITE_LAT_DEG = {'conform': 37.2398, 'gate_inputs': 37.2398, 'builder': 37.2397, 'shuffle': 37.2397, 'localize': 37.2398,
                    'leak_veto': 37.2398, 'snapshot_chain': 37.2398, 'ephem': 37.2398, 'forced_radio': 37.2398, 'conform_mid_el': 37.2398}   # deg; ops/p3s2_conform.py:287 and :211, gate_inputs.py:96, build_source_catalogs_v3.py:131, p3s3_repeat_shuffle.py:15, source_localization.py:61, leak_veto_sublst.py:37, clv/phase3_snapshot_chain.py:394, p3s2_ephem_filter.py:11, deep_forced_radio.py:75 [lit]
    SITE_LON_DEG = -118.2817                              # deg; ops/p3s2_conform.py:287, deep_fit_positions.py:37, sublst_fit_positions.py:54, p3s2_ephem_filter.py:11 [lit]
    SITE_HEIGHT_M = {'conform': 1200.0, 'ephem': 1188.0, 'snapshot_chain': 1183.0}   # m; ops/p3s2_conform.py:287, p3s2_ephem_filter.py:11, clv/phase3_snapshot_chain.py:394 [lit]
    BAND_CLASS = {'Red': ('18MHz', '23MHz', '27MHz', '32MHz', '36MHz'), 'Green': ('41MHz', '46MHz', '50MHz', '55MHz', '59MHz'),
                  'Blue': ('64MHz', '69MHz', '73MHz', '78MHz', '82MHz')}   # ops/p3s2_conform.py:25-26, select_v3.py:21-24, p3s2_ephem_filter.py:13-14 [lit] (Gregg 2026-10-07 Q14)
    # ---- deep chain orchestration (the step's own code; no product value)
    DEEP_STAGES = ('preflight', 'harvest', 'merge', 'pulsars', 'conform', 'fitpos', 'multiples', 'select', 'group', 'associate', 'fork',
                   'union', 'identity', 'localize', 'list')   # pipeline order (spec 1.2); ops/p3s3_pass.sh:38-136 + fork_serve_p3s5_20261008.sh:20-30 [step];
                                                          # 'pulsars' = B-02 step 4 (catalog_conform.MODE 'check' only; no-input under 'remove');
                                                          # 'group' = item F.3, design B before the builder (no-input under catalog_grouping.GROUPING
                                                          # 'production'); 'fork' no-input under MULTIPLES_RULE 'one-rule'
    DEEP_DEFAULT_UNTIL = 'fork'                           # a plain deep run stops after the fork: `exopipe3 forced` writes forced_* into the tier survivors in place (ops/p3s3_forced_phot.py:70-89) before union..list (`--from union`) [step]
    DEEP_ASSOC_KEYS = ('V_wb', 'I_wb', 'V_sb', 'I_sb')    # build order of the four primary catalogues; ops/p3s3_pass.sh:77 [step]
    DEEP_ASSOC_WORKERS = 1                                # associate keys built at a time (1 = today, serial: ops/p3s3_pass.sh:77-83); speed-up 11.1 (pure) allows 4 - memory of one build not measured [step]
    DEEP_LOG = 'incremental.log'                          # the pass log every stage appends to (people read it; the run record is the state); ops/p3s3_pass.sh [step]
    DEEP_PYTHON = 'default'                               # site PYTHON key (default/flow/py36/casa/tess) of every deep in-place call: py38_orca_nkosogor = PY8, ops/p3s3_pass.sh:13 [step; core.legacy.run]
    PARENTS_COMMAND = 'exopipe3 masters --tier deep --stages sources --cells {cells}'   # named by the preflight refusal when a cell has no catalogue on its current master (decision item 6) [step]
    BINDING_CHECK = True                                  # read every bound literal ([lit]) from the in-place modules at start and refuse on a mismatch (spec 1.3 item 5) [step]
    FORCED_STEP = 'forced'                                # the step whose done record (newer than every associate/fork record) `--from union` requires (D-G22) [step]


class catalog_merge(_Section):
    """harvest + merge gate + staleness gate (B13; ops/p3s3_harvest_published.sh, p3s3_merge.py, p3s3_stale_exclusions.py)."""
    HARVEST_STOKES = ('V', 'I')                           # ops/p3s3_pass.sh:38 [step]
    HARVEST_SSH_SLEEP_S = 1                               # s between remote rsyncs (connection-burst rule); ops/p3s3_harvest_published.sh:22 [step]
    HARVEST_DEST_ROOT = '/data07/gh/phase3/transients'    # where a pulled attempt lands (<root>/<label_lower>_collect_<node>/attempts/); ops/p3s3_harvest_published.sh:11 COLL [step]
    BACKING_CAP_DEG = 0.5                                 # deg, one-to-one nearest final-ledger row per (cell, Stokes, date); ops/p3s3_merge.py:21 [lit]; ops/p3s2_conform.py:95 (backing rule 2026-09-05; R-APPROVALS-20260904-2000UT)
    DUPLICATE_ROUND_DEG = 1e-4                            # deg, (cell, Stokes, date, round(ra,4), round(dec,4)) duplicate key; ops/p3s3_merge.py:137, p3s2_conform.py:474 (audit R-07)
    STALENESS_GATE = True                                 # refuse attempts that searched a now-excluded epoch; ops/p3s3_merge.py:24-33 (CORRECTION-ITEM6-...-STALE-ATTEMPTS-AFTER-EXCLUSION-EDITS, 2026-09-07); 10-minute tier: catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH
    UNHARVESTED = 'refuse'                                # B-30 (a): a published attempt the merge finds unharvested (its rows would be left out
                                                          # of the merged catalogue) refuses; 'warn' = production (ops/p3s3_merge.py:34-37, the
                                                          # rows dropped with a printed warning; counted in the record) [step: the harvest stage
                                                          # refuses an unpullable attempt and the merge a changed published list, D-G3]
    CADENCE_LABEL_REPAIR = {'P3T4': '10min'}              # rows of a 10-min generation relabelled; ops/p3s3_merge.py:145 [lit] (Gregg 2026-09-16 "do the second")
    COPY_CANDIDATE_DIRS = True                            # copytree of every attempt's candidates/<id>/; ops/p3s3_merge.py:53-58 (speed-up 62 waits; K10)
    ZERO_ACCEPTED_REFUSES = True                          # ops/p3s3_merge.py:159-160
    TEST_BACKING_KEYS = 40                                # (cell, Stokes, date) keys whose one-to-one backing the merged_record content test re-runs from the ledger (seeded sample) [step] (new: content test)
    PROTECTED_KEYS = ('BACKING_CAP_DEG', 'CADENCE_LABEL_REPAIR')   # window-bound
    RULED = {'BACKING_CAP_DEG': 'R-APPROVALS-20260904-2000UT',
             'STALENESS_GATE': 'CORRECTION-ITEM6-IS-EXCLUDED-CLAIM-WAS-WRONG-STALE-ATTEMPTS-AFTER-EXCLUSION-EDITS',
             'UNHARVESTED': 'R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32'}


_THIRTEEN_ANSWERS = ('R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-MULTIPLES-TABLES-STAND-DIFFRACTIVE-SCALE-FROM-'
                     'SOURCE-MOTION')


class catalog_conform(_Section):
    """publish-side conformance (B13; ops/p3s2_conform.py) - deep, sub-LST and the fork's two calls."""
    PROTECTED_KEYS = ('SIZE_REMOVE_BEAMS', 'SIZE_FLAG_BEAMS', 'SIZE_SNR', 'NOMINAL_BEAM_ARCSEC', 'AXIS_REMOVE', 'AXIS_FLAG',
                      'SANITY_X', 'ROWLINE_MIN', 'DEEP_ELEV_FLOOR_DEG', 'JUPITER_TRACK_RADIUS_DEG',   # window-bound
                      'DEEP_TABLE_CLAMP_MIN_DEG',   # read by the search's engine child and by the check: one value
                      'APPROVED_SERVED_REMOVALS', 'APPROVED_SERVED_REMOVALS_FILES',   # Gregg's go per entry: changed
                      'APPROVALS_REASON_CHECKED', 'APPROVALS_REASON_CHECKED_TENMIN')  # only by a commit
    SIZE_STEP = {'deep': False, 'sublst': False, 'fork': False}   # module default True (ops/p3s2_conform.py:23); the pass passes 0: ops/p3s3_pass.sh:42, sublst_catalogs.sh:186, multiples_fork.py:133 [env:P3_CONFORM_SIZE=0]
    SIZE_REMOVE_BEAMS = 2.5                               # beams (nominal band beam), above SIZE_SNR; ops/p3s2_conform.py:22 [lit] (Gregg 2026-09-04 ~20:00 UT)
    SIZE_FLAG_BEAMS = 2.0                                 # beams; ops/p3s2_conform.py:22 [lit]
    SIZE_SNR = 8.0                                        # sigma, size/axis rules act above it; ops/p3s2_conform.py:22 [lit]
    NOMINAL_BEAM_ARCSEC = {'Red': 787.0, 'Green': 518.0, 'Blue': 374.0, 'Full': 528.0}   # arcsec; ops/p3s2_conform.py:24 [lit] - UNUSED since D8 (Gregg 2026-10-13 'Approved', ops 283a513): conformance keeps the search's own epoch-beam size_beams/axis_norm; a row without them gets FWHM / its searched frame's BMAJ (frame_beam_bmaj.csv); c50_mjy blanked on every conformed row (M6)
    AXIS_REMOVE = 2.0                                     # x epoch-beam axis ratio, above SIZE_SNR; ops/p3s2_conform.py:105 [lit] (Gregg 2026-09-05)
    AXIS_FLAG = 1.5                                       # ops/p3s2_conform.py:105 [lit]
    CONFORM_AXIS_UNDER_RULE = 'replace'                   # RULED (R-REFACTOR-20261104-AXIS-RULE-ALONE-FULLBAND-SIZE-OFF-FROM-PULSARS, the
                                                          # refactor chat on Gregg's delegation R-GREGG-20261104-AXIS-THRESHOLD-DECIDE-FROM-
                                                          # PULSARS: "You should decide, based on the data (e.g. verified pulsars again) what
                                                          # is the correct threshold to use!"). The conformance's axis step above (AXIS_REMOVE
                                                          # 2.0 above SIZE_SNR 8) on attempts searched under the size / axis rule at every
                                                          # S/N (search_detect.SIZE_RULE / search_sublst.SIZE_RULE_BY_LST 'envelope'; size_rule).
                                                          # The step is R-AXIS-RATIO-REMOVAL-ABOVE-8SIGMA (2026-09-05:
                                                          # "Approved - remove above 8 sigma local SNR when the normalized axis ratio exceeds
                                                          # 2.0; flag 1.5 to 2.0; no action below 8 sigma"); R-SIZE-AXIS-GATE-1.5-RATIFIED
                                                          # (2026-09-09: "1.5 and 1.5 is correct and should run from now on!"; ledger:
                                                          # "Supersedes ... the 2.0 axis value of R-AXIS-RATIO-REMOVAL-ABOVE-8SIGMA")
                                                          # superseded its 2.0 value, and the 2026-10-22
                                                          # rule replaced the 1.5 thresholds: the 2.0 step stood only in production's code.
                                                          # On 9 verified isolated pulsars it removes, on top of the rule, 0.3% [0.1, 1.1]
                                                          # (deep) and 0.1% [0.0, 0.6] (10-minute) of the Stokes I detections above 8 sigma,
                                                          # whose 99th-percentile axis ratio lies inside the envelope at every S/N
                                                          # (refactor_analysis/review_items_20261031/axis_pulsars_20261104). 'replace' = the
                                                          # rule alone: P3_CONFORM_AXIS=0 to p3s2_conform.py (a switch production lacks:
                                                          # docs/pending_production_patch_p3s2_conform_axis.diff; every stage running the
                                                          # script on the rule's attempts refuses until it is applied), the deep check keeps
                                                          # and flags; 'second_gate' = production's behavior (the parity file): a second, fixed
                                                          # gate above 8 sigma in every conformance - production's p3s2_conform.py (deep
                                                          # remove, the multiples fork, incremental, 10-minute S-G13) and the deep check, which
                                                          # removes those rows itself - its removals recorded per unit, never refused.
                                                          # Production's attempts: the step always acts. size_rule.conform_axis_mode
    SANITY_X = 3.0                                        # x cell median frame noise (I qa3_rms_mjy, V THERMNOI); ops/p3s2_conform.py:129 [lit] (Gregg 2026-09-05 ratified)
    SANITY_MIN_NIGHTS = 5                                 # nights needed for the median; ops/p3s2_conform.py:139, :157
    ROWLINE_MIN = 5                                       # finals on one pixel row +/-1; ops/p3s2_conform.py:129 [lit] (Gregg 2026-09-05)
    ROWLINE_MATCH_DEG = 0.05                              # deg, row-line member match; ops/p3s2_conform.py:505
    DEEP_ELEV_FLOOR_DEG = 25.0                            # deg, at the time DEEP_ELEV_EPOCH names; ops/p3s2_conform.py:186, gate_inputs.py:95 [lit; env:P3_DEEP_MIN_ELEVATION unset in production] (Gregg 2026-10-06 "3. (c)"; R-DEEP-SERVE-ELEVGATE-FLOOR25-INSEARCH-ELEV)
    MODE = 'check'                                        # B-02 (a) steps 2 and 4: the publish conformance only CHECKS (lib/catalog/
                                                          # conform_check.check: every removal rule re-evaluated both ways, any finding
                                                          # refuses) after the pulsar stage (conform_check.pulsars); 'remove' = production's
                                                          # ops/p3s2_conform.py (Run_P3S5 until its full re-search; the parity file)
    DEEP_ELEV_EPOCH = 'frame-mid'                         # the frame's own mid-time (B-02 step 3b: the search's floor and the check;
                                                          # R-REFACTOR-20261016-B02-CONVENTIONS (2)); production 'mid-hour' = LST + 0.5 h,
                                                          # ops/p3s2_conform.py:187-189 (the parity file)
    DEEP_ELEV_FUNCTION = 'exact-altaz'                    # the floor's elevation at 'frame-mid': astropy AltAz at the frame's mid-time
                                                          # (core/astrometry.elevation_exact_deg); 'formula' = the spherical formula at
                                                          # the apparent LST (the search's floor before 2026-12-19; production, the
                                                          # parity file). The table band key stays on the formula (removal_rules.
                                                          # deep_band_elevation), clamped at the lowest band's edge
                                                          # (DEEP_TABLE_CLAMP_MIN_DEG). Kept as PROVENANCE: the step hands it to the
                                                          # engine (EXOPIPE3_DEEP_ELEV_FUNCTION; unset or unknown refuses there);
                                                          # the unit record (b02_conventions) keeps it as provenance only (no code
                                                          # reads it); the conform stage.json records it and the conformant_catalog
                                                          # content test re-judges at the recorded function ('formula' only
                                                          # re-judges records made under it)
    # The deep bright-source tables' band key is the FORMULA elevation at the frame mid-time (J2000 position, apparent LST,
    # latitude 37.2398 deg), while the floor is exact (DEEP_ELEV_FUNCTION 'exact-altaz'). A row the exact floor keeps whose
    # formula elevation is below the lowest band edge (25 deg) belongs to no band and was judged by the all-elevation table.
    # It takes the lowest band (25-35 deg) when that elevation is at or above this value, and REFUSES below it (an
    # inconsistency): removal_rules.deep_table_key, the one function the engine, the conformance check and the adoption's
    # pulsar decisions use. Under 'mid-hour' or 'formula' floor and key are the same elevation and nothing changes. The
    # 10-minute tier's rule has its own value (catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG): its key is taken at the
    # window's 10-minute bin center, not at its mid-time, so its bound is wider.
    # The bound: at one instant the exact and the formula elevation differ by the change of coordinates from J2000 to date
    # (precession, nutation, aberration); the two site latitudes differ by only 0.08 arcsec. The lowest formula elevation of
    # any position at exact elevation 25.0 deg (every azimuth, sidereal time and season; ERFA apparent place, UT1 = UTC, no
    # refraction or polar motion; over 2024-2026 the difference agrees with core/astrometry's functions to 0.0002 deg):
    # 24.658 deg in 2024, 24.629 in 2026, 24.573 in 2030, 24.499 in 2036 (azimuth 276 deg, late November), about 0.012 deg
    # lower each year (tests/test_deep_table_key_clamp.py computes it). 24.4 deg is below anything a correct row reaches until
    # about 2044; 24.5 deg would refuse correct rows from late 2036. In the 912 current attempts of 2026-12-22, 662 ledger
    # rows are at exact elevation >= 25 deg and formula elevation < 25 deg; the lowest formula elevation is 24.680 deg. [step]
    DEEP_TABLE_CLAMP_MIN_DEG = 24.4                       # deg, formula elevation at the frame mid-time
    DEEP_TABLE_NOISE_SNR_FLOOR = 5.0                      # |S/N| of a gate-ledger row the in-search table noise takes (removal_rules.
                                                          # table_noise_rms); ops/p3s3_curve_derive.py:94 (--floor), the installed deep
                                                          # singles tables' derivations (deep_tables_elev_20261006/derive.sh --floor 5;
                                                          # meta floor 5.0 of 2026-10-01 and 2026-10-06) [arg]
    DEEP_TABLE_NOISE_ELEV_FLOOR_DEG = 20.0                # deg at mid-hour, the same rows; ops/p3s3_curve_derive.py:100-101 (gate_inputs.
                                                          # DEEP_ELEV_FLOOR_DEG when those derivations ran: 20 until exopipe_ops 0b91b6e of
                                                          # 2026-10-07 set 25; meta elevation_floor_deg 20.0 of deep_elev_r3.json and
                                                          # deep_elev_r2V.json) [lit]
    TABLE_MODE = {'deep': 'singles', 'sublst': 'singles', 'fork_validity': 'off', 'fork_table': 'multi'}   # ops/p3s2_conform.py:42 [lit: module default = deep], multiples_fork.py:133 [env:P3_CONFORM_TABLE]
    TABLE_ELEV = {'deep': True, 'sublst': True}           # elevation-band tables; ops/p3s2_conform.py:268 (deep on since 2026-10-07), fork_serve_p3s5_20261008.sh:31 and sublst_catalogs.sh:81 [env:P3_TABLE_ELEV=1] (Gregg 2026-10-04 "Yes on 1"; 2026-09-27 "1. go")
    TABLE_ELEV_BANDS = '25-35,35-50,50-90'                # deg; parent_curve_table.py:117 [env:P3_TABLE_ELEV_BANDS]
    TABLE_PREFIX = {'deep': '', 'sublst': 'sublst'}       # '' = cadence prefix; ops/sublst_catalogs.sh:81 [env:P3_TABLE_PREFIX] (RULINGS-GREGG-20261013-DECISIONS-1-7-AND-TENMIN-TABLES; ops 7042670)
    TABLE_RECORD_ONLY = False                             # ops/sublst_catalogs.sh:186 [env:P3_TABLE_RECORD_ONLY=0]; parent_curve_table.py:49
    TABLE_NOISE_RECORD = {'deep': False, 'sublst': True, 'fork': False}   # the table's noise (per LST, band, Stokes: the median over
                                                          # the catalog rows of |peak / global S/N|, ops/p3s2_conform.py `_RMS`) is
                                                          # RECORDED by the conformance that computes it (conform_table_noise.csv in the
                                                          # catalog directory, with conform_pulsar_evidence.csv: the detections near
                                                          # ATNF pulsars its pulsar step grouped; lib/catalog/wraps/conform_noise.py
                                                          # runs the module in place with seven patched lines). A per-hour 10-minute
                                                          # catalog reads both frozen
                                                          # (Gregg 2026-11-12: a new night is judged by statistics frozen from earlier
                                                          # nights). Not a parity line: production writes no such record; every other
                                                          # file of the stage is byte-identical with the record on or off.
    NOISE_MODULE_SHA1 = ('48f69a39c7f03185676c660f13933399453784c4',    # exopipe_ops p3s2_conform.py until 2026-11-13 10:43 UTC
                         '6b3fe52d842b76e1c687126f992cbd8e437c1b39')    # ... since then (exopipe_ops 5546c51: the 10-minute exclusion
                                                          # test reads the snapshot tiers' scope per night; per row, no new statistic): the
                                                          # PATH-NORMALIZED sha1s of the module versions the FROZEN mode was checked for
                                                          # (one population statistic at 10 minutes: design section 2.2a). Another
                                                          # version REFUSES a frozen run until it is read for a second statistic of the
                                                          # population of rows; the record mode needs the patch text and its census only.
    # The bright-parent table's noise values on record of each 10-minute catalog (unit <LST>_<arm>): the md5 of its
    # conform_table_noise.csv, written between 2026-12-09 and 2026-12-12 by the all-nights conformances, by which every
    # per-hour night is judged (TABLE_NOISE_RECORD). An all-nights REBUILD of such a unit is judged by these values too, never
    # by values recomputed from its own rows: one noise value for one table, for both cases (the refactor chat 2026-12-22,
    # applying ruling (2) of Gregg 2026-11-12). It names a catalog directory holding them (`--sublst-noise-from`), and
    # carries the record byte for byte into the rebuilt catalog, so the md5 stays valid from rebuild to rebuild. They judge
    # until a ruling or the audit pass replaces them: then this table changes by a commit. A unit without an entry records
    # its own. [step]
    REBUILD_NOISE_MD5 = {'00h_B': 'de0cc4faf94f22b98f5a55f163722f7c', '01h_B': '0cdbcf6c0100594a982bcf04f26c7285',
                         '02h_B': 'b7d7f39a693ffd9411640382c306ccc0', '03h_B': 'd8843a3b806680a282a4426188477514',
                         '04h_B': '631de6a29fb62d2623fdb8bfad645543', '05h_B': 'b24376a99eeaf435de282e369b3cac20',
                         '06h_B': '04cf1b499a7be1b73c82afc3b05605b8', '07h_B': '3c14e0bf4a83aa224f01327a670ae18c',
                         '08h_B': '14a0bed647fac6cb44dfa45b9f8410d9', '09h_B': '79da263d8ae855bac1922cc646c94959',
                         '10h_B': '40d82a43aa4f7f17677de57f978b28e1', '11h_B': 'd89ff1aff082755fea496728cdedfb57',
                         '12h_B': '0dcc302b9f918787bea2131a8d6f2bd8', '13h_B': 'c1fbd1c1b63a9c8ef1b352f0078676b9',
                         '14h_B': '5a768e5588830561ff325a8c520238a3', '15h_B': 'bd073c7a99c79d0d85507981b71bb786',
                         '16h_B': '8b1066f1cc42dedf002a1dc05b6d916e', '17h_B': 'c4b038f797be6aac5952710bcc8bc441',
                         '18h_B': '4e4cc53c9221df144ff1a0ca10a3ac37', '19h_B': 'c5a07d9c681a1afa62c13c8fc05abfe3',
                         '20h_B': 'dce04b60aa94c9ed8f451a7a607fb282', '21h_B': 'a2b8096db0616a84a69817317dc7bbd2',
                         '22h_B': '8eb630b4d332a049763fa1b0c8d03077', '23h_B': 'd957b939b4c90bcc76a78e5017dca48f'}
    TABLE_TARGET_BEAM = True                              # gate distance in the searched frame's beam; ops/p3s2_conform.py:234 [env:P3_GATE_TARGET_BEAM] (Gregg 2026-09-24)
    TABLE_XM_EXEMPT = True                                # parent_curve_table.py:90 [env:P3_TABLE_XM_EXEMPT] (R-TABLE-EXEMPTION-PULSARS-ONLY)
    JUPITER_TRACK_RADIUS_DEG = {'Red': 5.0, 'Full': 5.0, 'Green': 0.5, 'Blue': 0.5}   # deg; ops/p3s2_conform.py:288 [lit] (Gregg 2026-09-18, R-JUPITER-TRACK-VETO-IMPLEMENTED-IN-THE-CONFORMANCE-STAGE-BOTH-TIERS)
    JUPITER_TRACK_MIN_ALT_DEG = 20.0                      # deg, Jupiter below this at the cell's mid-hour is ignored; ops/p3s2_conform.py:303
    JUPITER_TRACK_STEP_H = 0.25                           # h, sampling of the night for the mid-hour; ops/p3s2_conform.py:299
    JUPITER_TRACK_NIGHTS = {'deep': 'in_master', 'sublst': 'all weighted'}   # ops/p3s2_conform.py:295-297
    DAYTIME_SAMPLES = (0.0, 0.25, 0.5, 0.75, 1.0)         # fractions of DATE-OBS..DATE-END; ops/p3s2_conform.py:342 (R-DAYTIME-GATE-DEEP-CONFORM, 2026-09-26/27)
    TWILIGHT_RISING_DEG = -12.0                           # deg Sun altitude, quarantined bands only; ops/p3s2_conform.py:346
    TWILIGHT_SETTING_DEG = -18.0                          # deg; ops/p3s2_conform.py:346
    PULSAR_ASSOC_K = 3.034                                # deep pulsar groups (sub-LST: k_pair at 99 per cent); ops/p3s2_conform.py:437 (R-ASSOCIATION-RADIUS-QUADRATURE)
    PULSAR_PRECUT_DEG = 1.5                               # deg pre-selection around each pulsar; ops/p3s2_conform.py:400
    PULSAR_STAT_COEFF = 0.42                              # x beam / max(|SNR|, PULSAR_SNR_FLOOR); ops/p3s2_conform.py:373 (Gregg 2026-09-28)
    PULSAR_SNR_FLOOR = 5.0                                # sigma; ops/p3s2_conform.py:373
    READMIT_V110_MARGINAL = {'deep': True, 'fork': False} # ops/p3s2_conform.py:68, :534-548 (R-V110-MARGINAL-RETAIN-AND-LABEL, Gregg 2026-09-04)
    # THE SERVED-REMOVALS GATE (OPTB_CATALOG_PLAN 2c; lib/serve/served_removals.py, a seal check of the switch of
    # `serve --tier deep`): a catalog row the served deep run serves (its cand_id, in master_catalog.csv or
    # selected_all.csv) or a source it serves ('<catalog>/<band>:<source_id>', e.g. 'I_fsb/18MHz:J2215+5136'; the
    # catalogs: served_removals.SOURCE_DIRS) that a new version no longer serves refuses the switch, unless it is listed
    # here as (deep run label, cand_id or source key, the ID of Gregg's ruling[, its cause: APPROVALS_REASON_CHECKED]). Only
    # the entries of the run being switched are checked ('P3S5' = 'Run_P3S5'); another run's are ignored there. An entry
    # approves the one row or source it names (a source key also its entries in the served queues); an entry that names
    # nothing the served version serves refuses (a stale or mistyped approval). New: production served what the pass wrote.
    # The key '<journal directory>:<label id>' (judgements_V:J1200+1000) approves that a label of real type, which only its
    # position puts on a page row with another label of its own, stays without a row (journals.moved_refusals).
    APPROVED_SERVED_REMOVALS = (
        # Run_P3S5. Gregg 2026-12-11, "B approved." - the ledger row: judging the served sources again under v2 rules
        # removes 7 served sources, and this approval is his go for those 7 removals (OPTB_CATALOG_PLAN item 4 T4: the
        # table rule). The 7 are exactly the 7 rows marked "Table noise population" in
        # plan/designs/ROW64_PARITY_RECORD_20261127.md (its per-row table and "Seven are still cut"), the record he
        # approved from; its pulsar-stage row ID_08h_2025-01-06_18MHz_0418 is not among them
        ('P3S5', 'VD_03h_2025-10-14_18MHz_0046', 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED'),
        ('P3S5', 'ID_03h_2024-12-22_18MHz_0016', 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED'),
        ('P3S5', 'VD_08h_2024-12-20_18MHz_0005', 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED'),
        ('P3S5', 'VD_08h_2025-01-03_18MHz_0013', 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED'),
        ('P3S5', 'VD_08h_2025-01-07_18MHz_0026', 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED'),
        ('P3S5', 'ID_18h_2025-04-22_23MHz_0102', 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED'),
        ('P3S5', 'ID_18h_2025-05-01_23MHz_0119', 'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED'))
    # More entries of the same form, kept in committed CSV files (columns run,key,ruling[,cause] or run,key,ruling,item,cause;
    # the path relative to exopipe/phase3/config), each pinned by its sha256: a file that differs refuses every switch
    # (served_removals.entries).
    # approvals/elevation_exact_20261219.csv - Run_P3S5, R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED
    # (Gregg 2026-12-19: "I approved all your recommendations re the sources removed and added."): the 255 served deep V
    # catalog rows (master_catalog.csv / selected_all.csv) below the 25 deg floor at the exact elevation of their frame's
    # mid-time, and the 8 served V sources every served member of which is among them (4 of the 8 are also among the 180
    # sources the judge-again stopped serving on 2026-12-18; the coordinator's decision 2026-12-19: they are elevation
    # removals). Generated read-only from Run_P3S5 as served on 2026-12-19.
    # approvals/deep_table_removals_20261222.csv - Run_P3S5, R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-
    # PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS, answer 8 (Gregg 2026-12-22: "just remove them"): the other 176
    # of the 180 (153 Stokes I, 23 Stokes V), each shown to him as removed by the bright-source tables (cause 'table'); their
    # served rows; and the multiples fork's sources (I_fsb, I_multi, ...) every member of which is one of those rows, or one
    # the tables had removed from the served catalog before. A served row that is lost while its source stays served, a source
    # that was not shown, and the fork's sources 27MHz:J1049+6547, 27MHz:J1107+3617, 41MHz:J0200+8119 and
    # 46MHz:J0807+7846 (each shows detections of 5 to 7 sigma of other nights, FI5_*, that he was not shown) get no entry:
    # the switch refuses on them until they are ruled on.
    # approvals/deep_v_size_limits_20261225.csv - Run_P3S5, R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-
    # MULTIPLES-TABLES-STAND-DIFFRACTIVE-SCALE-FROM-SOURCE-MOTION, answer 6 (Gregg 2026-12-25: "Yes", to switching on the
    # Stokes V size limits, told that they remove all detections of 122 deep and 349 10-minute sources, 25 and 38 of them on
    # the pages): 124 of the 125 served deep V rows whose recorded size or axis ratio is over the limits (search_detect.
    # SIZE_ENVELOPE_V; size_rule.judge_recorded on the gate ledgers of the 456 published V attempts), the rows counted
    # for him (VD_23h_2025-08-09_69MHz_0000 leaves by the bright-source table first: next file), and the 24 source keys
    # every served member of which is one of them (V 22, V_fsb 1, V_multi 1); each entry's cause 'size' (the check's last
    # rule: lost for another cause, it refuses). Generated read-only 2026-12-25.
    # approvals/deep_table_removals_20261225.csv - Run_P3S5, the same ruling, answers 3 ("Fine I guess": the 701 further rows
    # the bright-source table removes) and 4 ("Fine": J0428+4712 with its five detections near PSR J0427+4723): the 691 of
    # those 706 rows that are still lost with the multiples' tables in force (MULTIPLES_TABLES gives the other 15 back), and
    # the 142 keys of the 72 sources every served member of which is one of them or a table row approved before (I 2: both of
    # J0428+4712; I_multi 70, the same sources in I_fsb 60 and I_fwb 10); each entry's cause 'table'. A source that also holds a
    # detection the catalog keeps has no key there: the lists below hold it. Generated read-only 2026-12-25 against a simulated pass.
    # approvals/deep_singles_accepted_20261225.csv - Run_P3S5, the same ruling, answer 1 ("Accept"): what the one multiples rule
    # takes off the main pages AS HIS PAGE OF 2026-12-22 SHOWED IT (deep_sources_and_new_grouping_20261222.html: 397 Stokes I and
    # 255 Stokes V page rows, 186 and 213 of them marked as going, with each detection that goes). 1,012 detections the catalog
    # keeps and a test for single detections takes off the page (cause 'singles'), on 133 Stokes I and 211 Stokes V rows that
    # disappear and 194 and 35 that stay with fewer detections, and the 738 sources whose lost detections are all among them
    # ('detections'); the column item says which of the two the row was on his page. NOT in it: what he was not shown, whatever test
    # takes it off (the next file); what counting two LST hours of a night as two detections, and the multiples' tables, keep on the
    # page now; a detection that a row of the multiples pages alone holds too; and two rows with a label of his of lean-real,
    # V J1842+4256 and V J1316+1326 (its label, given as J1316+1327, was not on that page): an entry of their own above, if he
    # approves them.
    # The list is closed: what a later pass takes off besides it, a detection of a new night included, refuses the switch and is
    # named with its test (served_removals.page_lines).
    # approvals/deep_multiples_rows_20261225.csv - Run_P3S5, PREPARED AND NOT ENTERED: for the question put to Gregg on 2026-12-25
    # (deep_multiples_that_disappear_20261225.html, the page rows with a detection or a source that nothing above approves), his
    # answer not given. It names each detection that leaves the page with its cause (3,682: 'table', 'singles', 'elevation'; those
    # approved before and those of the former multiples chain below 7 sigma need none) and the 3,251 sources, cause 'detections'
    # (served_removals.OFF_PAGE); its column item is the part of the question: 1 to 3, the rows that only the multiples pages show
    # and that disappear (by the noise test, by a bright-source table, by both); 5, the 38 rows of the main pages that disappear and
    # that his page of 2026-12-22 did not show as disappearing; 4, every other detection he was not shown. Until he answers, its
    # column ruling says AWAITING-GREGG-ANSWER, which no list here names: entered so, it refuses every switch. Generated read-only
    # 2026-12-25 against a simulated pass. That pass lacks three detections which the real pass should keep on the page, so the file
    # does not name them: ID_21h_2025-09-09_32MHz_0424 (J0135+3814), ID_14h_2025-05-05_36MHz_0253 (J1115+3316) and
    # ID_20h_2025-08-17_18MHz_0045 (J2252+4049); if the real pass loses one of them after all, the switch refuses and names it.
    # AFTER THE SWITCH these entries are REMOVED by a commit, and APPROVED_SERVED_REMOVALS' with them: they then name
    # nothing the served version serves, and the gate refuses the next publish on stale approvals (all 3,486 of Run_P3S5, and those
    # of the prepared file).
    # The 10-minute cumulative Run_SLSTB's (run label SLSTB; the switch's gate lib/serve/tenmin_removals.py, which keys an
    # entry by the SERVED cand_id or source key: a searched-again detection still present under another cand_id is matched
    # and kept), generated read-only 2026-12-21 from Run_SLSTB as served since 2026-11-25 (the legacy directory the first
    # switch adopts) against the nine LSTs' staged search again (/lustre/gh/main/tenmin_research_20261217/search_B; same LST,
    # window, band, Stokes; search position within half the band's beam FWHM, any S/N; then, over the rows both sides left
    # unmatched, the served catalog position within half a beam or the search positions within 2 pixels of the band's
    # master grid - regenerated 2026-12-22, the refactor chat's check of the rows not re-detected), one file per cause; a served
    # source key when every served catalog member of it is approved (its catalog V, I, V_multi or I_multi). Reason-checked
    # (APPROVALS_REASON_CHECKED_TENMIN), each by its rule:
    # tenmin_envelope_20261219.csv - R-GREGG-20261219-ENVELOPE-SIZE-CUT-BELOW-8SIGMA-AND-ON-STOKES-V-APPROVED (Gregg
    #   2026-12-19: "I am pretty sure I stated on 12-17 that the data driven approach was to be carried forward. My
    #   understanding is that allowed size constraints below 8-sigma. Sizes measured in Stokes I can be applied to Stokes
    #   V."): 1,230 rows the envelope size rule vetoes in the search again at the nine LSTs, and 61 source keys;
    # tenmin_search_tier_20261219.csv - R-GREGG-20261219-SEARCH-TIER-GATE-EXTENDED-TO-SERVED-10MIN-ROWS ("I don't know what
    #   this refers to, but fine, go with your recommendation."): 92 rows of windows the search-tier gate (2x the cell
    #   median) refuses, and 23 source keys;
    # tenmin_row_line_20261219.csv - R-SANITY-3X-AND-ROWLINE-BOTH-STOKES-INDEPENDENT ("Both gates are approved and ratified
    #   for production"): 52 rows the row-line veto removes, and 10 source keys;
    # tenmin_elevation_exact_20261219.csv - R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED: at all 24
    #   LSTs, 290 rows below the 25 deg floor at the exact elevation of their window's own mid-time (served
    #   frame_times.csv) at the fitted position, the ruling's count (RESULT-20261218-ELEVATION-FORMULA-EXACT-ALTAZ-IMPACT-
    #   COUNT-ALL-TIERS judged the fitted position) - 3 of them rows the search again did not find because its own horizon
    #   mask hid them (the gate's reason: search_v.zenith_elevation_deg at the frame pixel holding the served search
    #   position, the frame's MJD-MID) - and 117 source keys among the RESULT's lost sources;
    # tenmin_items_20261222.csv - R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-
    #   SERVE-PEEL-MEASUREMENTS, answers 1-4: the detections no ruling above covers, each approved by name for its own cause
    #   (columns item, cause; checked entry by entry, 'per entry': lost for another cause, it refuses) -
    #   item 1 ("Approved."): 43 V rows whose S/N or structure measured again differs (the local S/N veto 34, the structure
    #     veto 9) and 4 source keys (J0219+6541, J0900+4638, J1516+0702, J2004+3552; J1950+1537 keeps 1 of 2);
    #   item 2 ("Accepted."): 3 V rows the search again does not re-detect (the edge of the 25 deg mask truncates the
    #     island: no PyBDSF source): J2110+4028, J0106+3619, J0612+6209, none on a page;
    #   item 3 ("Remove."): J2054+3339 (59 MHz, V; its one row at 24.99 deg) and its source key;
    #   item 4 ("Remove"): 49 rows below 25 deg that the elevation ruling's count did not hold - 16 at 19h, whose catalog
    #     the RESULT never read, and 35 below 25 deg only at the search (peak) position (2 in both) - with their 21 source
    #     keys, and 4 source keys not among the RESULT's sources (I and I_multi 36MHz:J1218-0705, Red:J1143-0022; their
    #     rows are in the elevation file).
    # tenmin_v_size_limits_20261225.csv - R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-MULTIPLES-TABLES-
    #   STAND-DIFFRACTIVE-SCALE-FROM-SOURCE-MOTION, answer 6 ("Yes", above): the 353 served V rows of the nine LSTs over the
    #   limits of search_sublst.SIZE_ENVELOPE_V by the sizes recorded in the search of 2026-12-17, exactly the rows counted
    #   for him, and 41 source keys (V 33, V_multi 8; the lost members of 6 of them that are not among the 353 have their own
    #   entries above); each entry's cause 'envelope'. Matched to the staged builds as above. The search the limits need
    #   (docs/specs/tenmin_switch.md, step V) measures every row again: one lost for another cause then refuses.
    #   Six sources of the pages shown to him lose only some of their detections there, and a page's key is entered only when
    #   its source loses all: 10-minute 32MHz:J1027+4812, 46MHz:J1347+2412, 78MHz:J0328+1157 and Red:J1050+2838 keep 1 of 2
    #   (V and V_multi: no key), deep 23MHz:J2215+5134 keeps 3 of 4 (V, V_fsb, V_multi: no key). Deep 32MHz:J0548+4402 has 2
    #   detections on the multiples pages and 1 is within the limits; its V_fsb and V_multi keys are entered, since that one
    #   had left the served catalog before, by the bright-source table.
    # Removals by the DEEP-OMISSION RULE get no entry: the gate approves them by rule (tenmin_removals.omission_by_rule).
    APPROVED_SERVED_REMOVALS_FILES = (
        ('approvals/elevation_exact_20261219.csv', '24291d468cb391cd74e99051b1b198310218f88a27d257d377c99572402037cf'),
        ('approvals/deep_table_removals_20261222.csv', '9a9927f12c6546081d07582feb610b6874366f871bd4312677073349920cb4d3'),
        ('approvals/tenmin_envelope_20261219.csv', '7397b4a5aba5eccf473bc9ddfc2341753c86101d8146118b00c9f543d1c87363'),
        ('approvals/tenmin_search_tier_20261219.csv', 'ae36b2cdea937524b77ab9c6d7b01c3e86a89c2854969efd30d308c0dd05adf1'),
        ('approvals/tenmin_row_line_20261219.csv', '2021499fb0c613bc9b8045ae9784febeb77db0ad19ccbc7b6ad3d119469f12c1'),
        ('approvals/tenmin_elevation_exact_20261219.csv', '53b0a0909014d860564434484198d750f73f9b9a0c016c436704c5bff34150a9'),
        ('approvals/tenmin_items_20261222.csv', '1d2d105ebdd5db9ab4222913eb4331af4ef52aee3b93473e2799bda354d0d823'),
        ('approvals/deep_v_size_limits_20261225.csv', '6f6b5def90a4e1e984eddc470e112c02ab9db1f79aefe5a68d2e5d00684b4460'),
        ('approvals/deep_table_removals_20261225.csv', 'bcce8a72031f2db1964cf646f8805bbc3715034b97a32e7fda1c7c3ae85ad3f7'),
        ('approvals/tenmin_v_size_limits_20261225.csv', '48e67e615f4d6cc6622dbd51f03c683272fb678e64f113dfbc8e284d65093ece'),
        ('approvals/deep_singles_accepted_20261225.csv', '4327ee2780bfe938103f2d4a2323586a40efa7a7f7750fd90abdba15e03f2965'))
    # every ruling an entry may cite, and the ONE rule whose removals its entries approve: {ruling ID: the rule}; an entry
    # under an ID that is not here refuses every switch of its tier (a mistyped ruling; the 10-minute tier's list is
    # APPROVALS_REASON_CHECKED_TENMIN). An entry under a rule passes the gate only when the new version's record gives that
    # rule as the removal's reason (served_removals.reason_failures: the deep
    # judge-again's first rule, conform_check.JUDGE_AGAIN_ORDER) - for a source key, the reason of every served member it
    # lost, none kept - so a removal by another rule (a table removal) never passes under it. 'per entry': each entry of
    # the ruling records the one rule Gregg was shown for it (the column cause) and is checked against that; the causes that
    # are no rule of the judge-again, 'singles' and 'detections': served_removals.OFF_PAGE.
    # None (no ruling now): a ruling that approves its entries whatever removed them, e.g. detections no rule judges.
    APPROVALS_REASON_CHECKED = {
        'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED': 'table',         # the 7 rows' cause in the record he approved from
        'R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED': 'elevation',
        'R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS':
            'per entry',
        'R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-MULTIPLES-TABLES-STAND-DIFFRACTIVE-SCALE-FROM-SOURCE-MOTION':
            'per entry'}
    # the same for the 10-minute switch's entries (run SLSTB): {ruling ID: a cause of lib/serve/tenmin_removals.CAUSES} -
    # an entry under it passes only when the removal's record (tenmin_removals.removal_reasons: the version's and its inputs'
    # records of the removal) gives that rule; a source key, when one lost member is the rule's and every lost member is
    # approved itself. 'per entry': as above, the cause one of tenmin_removals.CAUSES
    APPROVALS_REASON_CHECKED_TENMIN = {
        'R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED': 'elevation',
        'R-GREGG-20261219-ENVELOPE-SIZE-CUT-BELOW-8SIGMA-AND-ON-STOKES-V-APPROVED': 'envelope',
        'R-GREGG-20261219-SEARCH-TIER-GATE-EXTENDED-TO-SERVED-10MIN-ROWS': 'search_tier',
        'R-SANITY-3X-AND-ROWLINE-BOTH-STOKES-INDEPENDENT': 'row_line',
        'R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS':
            'per entry',
        'R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-MULTIPLES-TABLES-STAND-DIFFRACTIVE-SCALE-FROM-SOURCE-MOTION':
            'per entry'}
    RULED = {'MODE': 'R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32',
             'DEEP_ELEV_FLOOR_DEG': 'R-DEEP-SERVE-ELEVGATE-FLOOR25-INSEARCH-ELEV',
             'JUPITER_TRACK_RADIUS_DEG': 'R-JUPITER-TRACK-VETO-IMPLEMENTED-IN-THE-CONFORMANCE-STAGE-BOTH-TIERS',
             'DAYTIME_SAMPLES': 'R-DAYTIME-GATE-DEEP-CONFORM', 'READMIT_V110_MARGINAL': 'R-V110-MARGINAL-RETAIN-AND-LABEL',
             'PULSAR_ASSOC_K': 'R-ASSOCIATION-RADIUS-QUADRATURE', 'TABLE_XM_EXEMPT': 'R-TABLE-EXEMPTION-PULSARS-ONLY',
             'DEEP_ELEV_EPOCH': ('R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32',   # B-02 (a); the convention
                                 'R-REFACTOR-20261016-B02-CONVENTIONS'),                        # under the 2026-10-16 delegation
             'DEEP_ELEV_FUNCTION': 'R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED',
             'DEEP_TABLE_CLAMP_MIN_DEG': 'DECISION-20261222-DEEP-BRIGHT-SOURCE-TABLE-BAND-KEY-CLAMPED-LIKE-TENMIN',
             'DEEP_TABLE_NOISE_SNR_FLOOR': 'R-REFACTOR-20261016-B02-CONVENTIONS',          # decision (3): the table applied with
             'DEEP_TABLE_NOISE_ELEV_FLOOR_DEG': 'R-REFACTOR-20261016-B02-CONVENTIONS',     # the inputs it was derived with
             'CONFORM_AXIS_UNDER_RULE': 'R-REFACTOR-20261104-AXIS-RULE-ALONE-FULLBAND-SIZE-OFF-FROM-PULSARS',   # (its comment)
             'TABLE_NOISE_RECORD': 'R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS',   # ruling (2): frozen statistics
             'REBUILD_NOISE_MD5': 'R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS'}    # the same, for a rebuild


class catalog_fitpos(_Section):
    """fitted detection positions on the searched frame (R-GREGG-20261012-FITTED-DETECTION-POSITIONS-REQUIRED). Window-only stage:
    the target design fits inside `search` (B-31); K per tier/Stokes is fitting.K_TEMPLATE (bound to the in-place literal)."""
    PROTECTED_KEYS = ('ON_CENTRE_MAX_FRAC', 'NIGHT_MODULE_SHA1')   # window-bound; a pin of in-place code
    TIERS = ('deep', 'sublst')                            # ops/p3s3_pass.sh:48-52 (deep labels only), sublst_catalogs.sh:213-217 [step]
    NPROC = {'deep': 16, 'sublst': 16}                    # processes; ops/p3s3_pass.sh:49 (FITPOS_NPROC), sublst_catalogs.sh:215 (SUBLST_FITPOS_NPROC) [arg:--nproc]
    ON_CENTRE_PX = 0.01                                   # px, fitted position this close to a pixel centre counts; ops/deep_fit_positions.py:147, sublst_fit_positions.py:57
    ON_CENTRE_MAX_FRAC = 0.01                             # refuse above 1 per cent of fitted rows and above one row (chance 0.03 per cent;
                                                          # core.fitting.on_centre_excess; the production script's own D-G17 has no
                                                          # one-row allowance); ops/deep_fit_positions.py:149 [lit]
    KEEP_DEEP_SYSTEMATIC = {'deep': True, 'sublst': False}   # sub-LST blanks pos_sys/pos_err (error model A, 2026-10-08/10); ops/sublst_fit_positions.py:56
    # the sub-LST night pass's fit wrapper (lib/catalog/wraps/fit_positions_night.py, its F4 threshold infinite in that
    # process only) runs only these sublst_fit_positions.py (path-normalized sha1: a frozen tree's own root read as the
    # live /lustre/gh/main, as pages_sublst.PREP_SHA1), the versions its census and F4 lines were checked on (review of
    # v2 PR 280). Not the frozen trees' version up to 2026-11-17 (12e7c993): it memory-maps the FITS frames it reads
    NIGHT_MODULE_SHA1 = ('464498121d71fea3a769054c252b7443d68a790b',   # the frozen trees of 2026-11-18 .. 11-24
                         'c3447917580ce458a07857c1fff68f66eb019fcc')   # live since 2026-12-14 (exopipe_ops ed67b812)
    SUBLST_K_ARG = 'I=0.464,0.450 V=0.599,0.602'          # must equal fitting.K_TEMPLATE[('sublst', S)]; ops/sublst_catalogs.sh:216 (ac2d267) [arg:--k] (R-GREGG-20261013-TENMIN-TEMPLATE-K-MEASURED)
    # a fitted row (gaussian / template) whose written statistical error is not positive - e.g. 0.0 for a Gaussian with an absurd
    # fitted S/N (2026-10-14: 2 rows of Run_P3S5, S/N 26,889 and 47,189) - fails the fitted_catalog content test ('refuse': B-32,
    # each detection's fitted error) or is reported only ('report' = production: the builder and source_localization take 0.0)
    ZERO_STAT_ERROR = 'refuse'
    RULED = {'TIERS': 'R-GREGG-20261012-FITTED-DETECTION-POSITIONS-REQUIRED', 'ZERO_STAT_ERROR': 'R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32'}


class catalog_select(_Section):
    """selection (ops/select_v3.py), ephemeris filter (ops/p3s2_ephem_filter.py), split by Stokes and tier (ops/p3s3_pass.sh PYS heredoc)."""
    PROTECTED_KEYS = ('POLICY', 'RADOP_ARCMIN', 'BEAM_DEFAULT_ARCSEC', 'EPHEM_JUPITER_DEG')   # window-bound
    SNR_MIN = 5.0                                         # sigma, |SNR| kept; ops/select_v3.py:142
    COUNTERPART_SNR_MIN = 6.0                             # sigma, multi-band override index; ops/select_v3.py:159
    PARENT_EXCLUSION = False                              # no page-side parent exclusion; ops/p3s3_pass.sh:57, sublst_catalogs.sh:219 [env:P3_NO_PARENT_EXCL=1] (R-P3S2-PAGE-STANDARDS)
    POLICY = {'Red': (10.0, 2.0), 'Green': (5.0, 1.5), 'Blue': (None, None), 'Full': (10.0, 1.5)}   # (Jy floor, beams); still used by the builder's footprint (B-36); ops/select_v3.py:25-26 [lit]
    RADOP_ARCMIN = {'Red': 8.0, 'Green': 6.6, 'Blue': 1.3, 'Full': 7.8}   # arcmin; ops/select_v3.py:33 [lit]
    BEAM_DEFAULT_ARCSEC = 900.0                           # arcsec; ops/select_v3.py:40, build_source_catalogs_v3.py:215 [lit] (B-32: no ruling for deep)
    VERDICT_INPUT = 'master_catalog.csv'                  # gate verdicts joined from the conformant record (M8, ops f15c489); ops/p3s3_pass.sh:57 [arg]
    EPHEM_JUPITER_DEG = {'Red': 5.0, 'Green': 0.5, 'Blue': 0.5, 'Full': 5.0}   # deg; ops/p3s2_ephem_filter.py:12 [lit] (Card 7a)
    EPHEM_MOON_DEG = 0.25                                 # deg; ops/p3s2_ephem_filter.py:57
    EPHEM_STOKES = ('I',)                                 # only I rows without jupiter_deg; ops/p3s2_ephem_filter.py:49
    EPHEM_TIME_FALLBACK = 'lst-approx'                    # counted fallback when no header DATE-OBS; ops/p3s2_ephem_filter.py:38-39 (B-30)
    SPLIT = {'deep': {'wb': ('Red', 'Green', 'Blue', 'Full'), 'sb': 'MHz'}, 'sublst': {'wb': ('Red', 'Green', 'Blue', 'Full'), 'sb': 'MHz'}}   # 'MHz' in band = subband tier; ops/p3s3_pass.sh:72, sublst_catalogs.sh:226-228 [step]
    DROP_EMPTY_TIER_DIR = True                            # a tier with < 1 selected row: its catalogue dir removed (moved aside by the step); ops/p3s3_pass.sh:80 [step]
    RULED = {'PARENT_EXCLUSION': 'R-P3S2-PAGE-STANDARDS'}


class catalog_associate(_Section):
    """per-source catalogues: association, identity merge, E statistic, promotion, unique names (B14; ops/build_source_catalogs_v3.py).
    K_ASSOC, STAT_COEFF and SYS_SCALE are config.astrometry (the binding check asserts the builder's literals equal them)."""
    PROTECTED_KEYS = ('SYS_FLOOR_ARCSEC', 'RPT_PCT', 'SURVIVOR_SNR', 'E_TARGET', 'PRIORITY_SAMPLES', 'SIZE_GATE_7_8')   # window-bound
    STAT_SNR_FLOOR = 5.0                                  # sigma; statistical error 0.42 x beam / max(|SNR|, 5) for unfitted rows; ops/build_source_catalogs_v3.py:504
    SYS_FLOOR_ARCSEC = 0.0                                # arcsec, no floor (Gregg 2026-09-24); ops/build_source_catalogs_v3.py:492 [lit; env:P3_SYS_FLOOR_AS unset]
    SYS_PROVISIONAL_ARCSEC = {'Red': 120.0, 'Green': 60.0, 'Blue': 40.0, 'Full': 65.0}   # arcsec; env override path only, unset in production; ops/build_source_catalogs_v3.py:528
    RPT_PCT = 99.0                                        # percentile, repeat consistency = association; ops/build_source_catalogs_v3.py:493 [lit]
    SURVIVOR_SNR = 7.0                                    # sigma, survivors = |best_snr| >= this or promoted; ops/build_source_catalogs_v3.py:127 [lit] (contract 48)
    MASTER_LIST_SNR = 5.0                                 # sigma, <band>_sources_master.csv; ops/build_source_catalogs_v3.py:1136
    E_TARGET = 20.0                                       # expected chance load defining per-sample floors; ops/build_source_catalogs_v3.py:128 [lit] (contract 47)
    E_FLOOR_SEARCH = (5.0, 9.0, 0.01)                     # sigma start, stop, step; ops/build_source_catalogs_v3.py:925-927
    E_PROMOTE = 0.5                                       # promotion when the source's own E < this; ops/build_source_catalogs_v3.py:977, :995-997 (CARD_XMATCH_STATISTICS_20260906)
    XM_OFFSET_PCT_MAX = 99.0                              # percentile; ops/build_source_catalogs_v3.py:977, :982
    PRIORITY_SAMPLES = ('Hot_Warm_Jupiters', '10pc')      # ops/build_source_catalogs_v3.py:130 [lit] (Gregg 2026-09-06 'All approved')
    RPT_MB_SNR = (6.0, 7.0)                               # sigma band of the retained RPT / MB rungs; ops/build_source_catalogs_v3.py:985 (2026-08-24 'not rescinded'; B-69 open)
    SAMPLE_DEDUP_ARCSEC = 10.0                            # arcsec, nested distance samples; ops/build_source_catalogs_v3.py:243, :250
    FOOTPRINT_NMC = 4000                                  # Monte-Carlo points; ops/build_source_catalogs_v3.py:302
    FOOTPRINT_SEED = 20260828                             # ops/build_source_catalogs_v3.py:301
    SKY_DEG2 = 41253.0                                    # deg^2; ops/build_source_catalogs_v3.py:309
    REPEAT_ELEV_FLOOR_DEG = {'deep': 25.0, 'sublst': 25.0}   # deg, repeat-significance covering-epoch count M, per-epoch cap and shuffle cap = the tier's ruled floor (M13(a), Gregg 2026-10-13 '(a)', ops e46bd45; was 20): ops/build_source_catalogs_v3.py:338 EFLOOR = gate_inputs.DEEP_ELEV_FLOOR_DEG / TENMIN_ELEV_FLOOR_DEG (bound via catalog_conform.DEEP_ELEV_FLOOR_DEG), p3s3_repeat_shuffle.py:19
    REPEAT_EPOCH_AREA_DEG2 = 11909.36                     # deg^2 = SKY_DEG2 x (1 - sin floor) / 2 at the 25-deg floor (13,572 at the old 20 deg); ops/build_source_catalogs_v3.py:339 _CAP_EL (e46bd45); the per-epoch area is still divided by the SUM of caps (finding (b), not ruled, open)
    SIDEREAL_RATE_ARCSEC_S = 15.041                       # arcsec/s; ops/build_source_catalogs_v3.py:333
    MI_CONSTRAIN_K = 3.0                                  # drift > 3 x pair statistical error (Gregg 2026-09-21 item 4); ops/build_source_catalogs_v3.py:379
    SSTACK_THRESHOLD_FALLBACK = 7.0                       # sigma; used only if search_i_transients.CONFIG is not importable; ops/build_source_catalogs_v3.py:615-617 (B-30)
    SIZE_GATE_7_8 = 1.7                                   # beams, unpromoted singles at 7-8 sigma; ops/build_source_catalogs_v3.py:1053 [lit; env:P3_SIZE_GATE_7_8 unset] (Gregg 2026-09-09; R-SIZE-AXIS-GATE-1.7-AT-7-8-SIGMA-UNPROMOTED-SINGLES)
    BEAM_STRICT = {'deep': False, 'sublst': True}         # missing master beam refuses (sub-LST) or 900 arcsec (deep); ops/build_source_catalogs_v3.py:209-213 [env:P3_BEAM_STRICT] (RULING-GREGG-20261010-TENMIN-RADIUS-PERBIN-AND-SIMBAD-BAR item 3)
    TIER_TAG = {'deep': 'deep', 'sublst': '10min'}        # multi-integration tier; ops/build_source_catalogs_v3.py:334 [env:P3_TIER] (deep: unset, inferred from the label)
    FLUX_CORR_TABLE = {'deep': '', 'sublst': 'by-bake'}   # '' = none (deep masters carry FLUXBAKE); sub-LST v1 table only for unbaked frames; ops/build_source_catalogs_v3.py:1090-1125 [env:P3_FLUX_CORR_TABLE]
    PAIR_DIAG = (10.0, 300.0, 1.665)                      # arcmin cluster, arcsec core, median->sigma; diagnostic only; ops/build_source_catalogs_v3.py:560-569
    RULED = {'SIZE_GATE_7_8': 'R-SIZE-AXIS-GATE-1.7-AT-7-8-SIGMA-UNPROMOTED-SINGLES', 'E_PROMOTE': 'R-XMATCH-STATISTICS-AND-PRIORITY-RUNG',
             'REPEAT_EPOCH_AREA_DEG2': 'R-REPEAT-SIGNIFICANCE-CARD-APPROVED'}


class catalog_fork(_Section):
    """the multiples fork (ops/multiples_fork.py; R-FORKED-CHAIN-V1-ON-TODAYS-DATA-CUSTOM-MULTIPLES-TABLES, R-MULTIPLES-FORK-INTO-PRODUCTION-PREAMBLE-APPROVED)."""
    PROTECTED_KEYS = ('TABLES_SOURCE_DIR',                 # spec 3 (calibrate's input)
                      'SNR_MIN', 'MEMBER_SNR', 'MATCH_BEAMS', 'N_RANDOM', 'NPROC', 'SHUFFLE_SEED', 'SHUFFLE_K')   # window-bound
    TIERS = ('deep',)                                     # P3T* labels skip it; ops/p3s3_pass.sh:89 [step]
    STOKES = ('V', 'I')                                   # V first (the install lock is released after the I content test); ops/p3s3_pass.sh:90 [env:P3S3_FORK_STOKES -> --stokes]
    SNR_MIN = {'I': 7.0, 'V': 5.0}                        # sigma, fork-position rows; ops/multiples_fork.py:52 [lit]
    MEMBER_SNR = (5.0, 7.0)                               # sigma, Stokes I members (REPEAT5); ops/multiples_fork.py:53 [lit]
    MATCH_BEAMS = 1.0                                     # beam widths, repeat class partner radius; ops/multiples_fork.py:54 [lit]
    N_RANDOM = 1500                                       # random calibration discs per band; ops/multiples_fork.py:55 [lit; env:FORK_N_RANDOM]
    NPROC = 10                                            # processes; ops/multiples_fork.py:56, fork_serve_p3s5_20261008.sh:32 [lit; env:FORK_NPROC]
    TABLES_SOURCE_DIR = '/fast/gh/main/phase3/multiples_tables_20261008'   # 'tables' subcommand only (lwacalim07 /fast; -> calibrate); ops/multiples_fork.py:58 [lit; env:FORK_TABLES_DIR] (B-66)
    SHUFFLE_SEED = 20260906                               # ops/p3s3_repeat_shuffle.py:15 [lit]
    SHUFFLE_K = 3.034                                     # ops/p3s3_repeat_shuffle.py:15 [lit] (K_ASSOC copy, DUP-1)
    ROWLINE_MIN_FROM = 'phase3_deep.ROWLINE_MIN'          # ops/multiples_fork.py:175
    RULED = {'TIERS': 'R-MULTIPLES-FORK-INTO-PRODUCTION-PREAMBLE-APPROVED',
             'SNR_MIN': 'R-FORKED-CHAIN-V1-ON-TODAYS-DATA-CUSTOM-MULTIPLES-TABLES'}


class catalog_identity(_Section):
    """union of the primary tiers (ops/p3s3_pass.sh PYU0, ported), cross-tier identity (ops/p3s3_identity.py)."""
    PROTECTED_KEYS = ('IDENTITY_K',)                       # window-bound
    UNION_TIERS = ('V_wb', 'V_sb', 'I_wb', 'I_sb')        # four primary tiers only, in this order (D9, ops 09995b5); ops/p3s3_pass.sh:111 [step]
    UNION_KINDS = ('sources_survivors', 'sources_master', 'source_members')   # ops/p3s3_pass.sh:113 [step]
    IDENTITY_K = 3.034                                    # ops/p3s3_identity.py:20 [lit] (R-CROSS-TIER-SINGLE-IDENTITY, R-ASSOCIATION-RADIUS-QUADRATURE)
    IDENTITY_ERR_DEFAULT_ARCSEC = 60.0                    # arcsec, used when pos_err_arcsec is blank or 0; ops/p3s3_identity.py:37 (B-30)
    IDENTITY_SKIP_DIRS = ('source_catalogs_I', 'source_catalogs_V')   # served views never read; ops/p3s3_identity.py:28-30
    RULED = {'IDENTITY_K': 'R-CROSS-TIER-SINGLE-IDENTITY',
             'UNION_TIERS': 'FIX-REFACTOR-DEFECTS-D2-D6-D7-D9-D10-AND-RULINGS-D1-D5-D8-20261013'}


class catalog_localize(_Section):
    """combined positions per identity (ops/build_localizations.py, source_localization.py) and the deep transient list."""
    PROTECTED_KEYS = ('RHO_EPOCH', 'RHO_FAR', 'LIST_TIERS', 'LIST_PORTS')   # window-bound
    RHO_EPOCH = 0.187                                     # same-epoch correlation; ops/source_localization.py:59 [lit; env:P3_RHO_EPOCH] (Gregg 2026-09-27)
    RHO_FAR = 0.017                                       # between epochs; ops/source_localization.py:60 [lit; env:P3_RHO_FAR]
    CATS = {'deep': 'source_catalogs_[IV]_*', 'sublst': 'source_catalogs_{build}_[IV]_[sw]b', 'snapshot': 'source_catalogs_[IV]_locin_{tier}'}   # ops/build_localizations.py:21, sublst_catalogs.sh:268, snapshot_localize_tiers.sh:73 [env:P3_LOC_CATS]
    COMMON_FRAME = {'deep': False, 'sublst': True, 'snapshot': False}   # ops/sublst_catalogs.sh:44 [env:P3_LOC_COMMON_FRAME] (RULING-GREGG-20261008-ASTROMETRY-MEASURE-DONT-MOVE-BOTH-TIERS item 4)
    ERRORS_RAISE = {'deep': False, 'sublst': True, 'snapshot': False}   # deep drops an identity whose localization fails (B-32 open); ops/build_localizations.py:27-34
    SNAPSHOT_TIERS = ('10s', '1min')                      # ops/snapshot_localize_tiers.sh:18 [step]
    SNAPSHOT_ALLOW_MODEL_ERRORS = False                   # ops/snapshot_localize_tiers.sh:61 [env:P3_LOC_ALLOW_MODEL_ERRORS] (Gregg 2026-10-07 item 24)
    LIST_TIERS = ('V_wb', 'V_sb', 'I_wb', 'I_sb', 'V_fwb', 'V_fsb', 'I_fwb', 'I_fsb')   # ops/p3s2_transient_list.py:30 [lit] (M15, ops 0c1580c)
    # the fork tiers' ports are of the pages serve retires (serve.DEEP_RETIRED_PAGES): under the one multiples rule no fork
    # runs, and the content test transient_list_rows refuses a list that holds a row of one
    LIST_PORTS = {('V', False): 8766, ('I', False): 8768, ('V', True): 8772, ('I', True): 8773}   # must equal serve ports; ops/p3s2_transient_list.py:31 [lit]
    LIST_NAME = 'TRANSIENT_LIST_{label}_{utc}.csv'        # utc = %Y%m%dT%H%M; symlink TRANSIENT_LIST_{label}_latest.csv; ops/p3s3_pass.sh:136 [step]


# =====================================================================================================================
# unit catalog-incremental (was exopipe/phase3/_cfgdraft_catalog-incremental.py)
# Unit catalog-incremental: `exopipe3 catalog --tier deep --incremental` (DESIGN 12.1, 12.3).
#
# ONE section, catalog_incremental. It holds
# only what is NEW to the incremental path. Every value the full deep chain also uses is read from the step owner's
# sections, so each value lives in one place (lib/catalog/incremental.py, `_deep()`):
#   label            catalog.DEEP_RUN_LABEL (when --run is not given)
#   run root         paths.TRANSIENTS_ROOT (shared root, _CROSSCHECK decision 3)
#   stage env        P3_CONFORM_SIZE from catalog_conform.SIZE_STEP['deep'], P3_TABLE_ELEV from catalog_conform.TABLE_ELEV['deep'],
#                    P3_NO_PARENT_EXCL from catalog_select.PARENT_EXCLUSION, P3_CADENCE=deep (fork_serve_p3s5_20261008.sh:31-32,
#                    p3s3_pass.sh:42, :57)
#   processes        catalog_fitpos.NPROC['deep'] (p3s3_pass.sh:49), catalog_fork.NPROC (fork_serve_p3s5_20261008.sh:32)
#   fork Stokes      catalog_fork.STOKES (p3s3_pass.sh:90)
#   union            catalog_identity.UNION_TIERS / UNION_KINDS (p3s3_pass.sh:111-113; the port is lib/catalog/deep_ported.py)
# In-place scripts are named relative to the site legacy root 'exopipe_ops' (core.env.legacy_root) and run through
# core.legacy.run with the site interpreter 'default' (_CROSSCHECK decisions 1-2).
# Tags: [step] used by lib/catalog/incremental.py; [ast] read from the live file by AST, never copied; [arg]/[env] passed
# to the in-place module.
# =====================================================================================================================

class catalog_incremental(_Section):
    """exopipe3 catalog --incremental: one epoch (<LST>_<date>, all bands, both Stokes) added to the cumulative deep catalogue
    with results identical to a full rebuild over the same epochs (lib/catalog/incremental.py explains how)."""
    # Keys that name the code which decides the products. An override would make the record lie about what ran (the
    # module is in place; change it by a commit after absorption).
    PROTECTED_KEYS = ('STAGE_SCRIPTS', 'BUILDER', 'BUILDER_FUNCS', 'BUILDER_CONSTS', 'ASTROM_MODULE', 'SSTACK_SOURCE',
                      'SOURCE_FILES', 'FORK_KEYS')
    # ---- scope -------------------------------------------------------------------------------------------------------
    TIERS = ('deep', 'sublst')           # tiers with an incremental path; snapshot refuses (NOT DONE, impl note). sublst: one
                                         # night of one LST hour, lib/catalog/incremental_sublst.py (design 2.2a / 2.3a of
                                         # plan/PER_HOUR_GAP_DESIGNS_20261111.md) [step]
    STATE_DIR = '_incremental'                            # under --out: epoch blocks, association state, deltas (NEW) [step]
    # ---- the deep tier under design B (lib/catalog/incremental_deep.py; design ROW64 option A, Gregg 2026-11-27) --------------
    DEEP_NIGHT_DIR = '{frozen}/_nights/{lst}/{night}'     # one night of one LST hour: its view, night pass, grouping tables and
                                                          # delta builds, under the all-nights pass's run directory {frozen} [step]
    DEEP_NIGHT_LOCK_WAIT_S = 7200                         # an item of another hour waits this long for the items' lock
                                                          # (<frozen>/_per_hour/.deep_night_items.lock), then refuses [step]
    PHASES_DEFAULT = ('epoch', 'associate')               # 'identity' runs after `exopipe3 forced` (full-chain order p3s3_pass.sh:96-136; gate D-G22) [step]
    REQUIRE_FORCED_BEFORE_IDENTITY = True                 # spec catalog.md 5.1 D-G22 (a done `forced` record newer than the associate record) [step]
    FORCED_RECORDS = '{out}/_records/forced'              # where `exopipe3 forced` writes its unit records for this run (core/record layout) [step]
    # ---- where an epoch's detections come from -----------------------------------------------------------------------
    # 'run'    = the epoch's rows of a deep run's MERGE OUTPUT (master_catalog_asrun.csv, written by p3s2_conform.py:49 as a byte
    #            copy of p3s3_merge.py's output) plus its ledger, images, refused rows and frames. The merge gate works per
    #            (lst, band, Stokes, date) key (p3s3_merge.py:113-140), so these rows ARE what an epoch-scoped merge accepts.
    # 'search' = the per-hour search output (`exopipe3 search --epochs`): refuses until that layout exists (impl note NOT DONE).
    EPOCH_SOURCE = 'run'
    SOURCE_RUN = None                                     # None = paths.TRANSIENTS_ROOT/Run_<label>
    SOURCE_FILES = {'merged': 'master_catalog_asrun.csv', 'refused': 'master_catalog_refused.csv',
                    'ledger': 'v_deep_ledger.csv', 'images': 'v_deep_images.csv',
                    'fitcache': 'fit_positions_cache.csv'}   # p3s3_merge.py:100-160, p3s2_conform.py:49, deep_fit_positions.py:118 [step]
    SEED_FIT_CACHE_FROM_SOURCE = True                     # copy the source run's fit-cache rows of the epoch into the epoch's fit cache.
                                                          # deep_fit_positions.py keys the cache by cand_id|frame realpath|mtime|ra|dec|snr
                                                          # (:54-55), so a hit IS the same fit. No product changes; saves the refit [step]
    # ---- order independence ------------------------------------------------------------------------------------------
    # The assembled merge output is ALL epoch blocks' rows sorted by this key (a total order: cand_ids are unique), so the
    # replayed chain sees the same bytes whatever order the epochs were added in. NEW (production: published-attempt order;
    # no ruling yet - the order affects only the order of equal-|SNR| sources, impl note section 3).
    CANONICAL_ROW_ORDER = ('date', 'lst', 'cand_id')
    # ---- the replay of the population-coupled stages (in place, exactly as p3s3_pass.sh runs them) -------------------
    REPLAY_STAGES_ASSOCIATE = ('conform', 'fitpos', 'select', 'ephem', 'split', 'build', 'fork')   # p3s3_pass.sh:42-94 [step]
    REPLAY_STAGES_IDENTITY = ('union', 'identity', 'localize', 'list')                             # p3s3_pass.sh:98-136 [step]
    CATALOG_KEYS = ('V_wb', 'I_wb', 'V_sb', 'I_sb')       # per-(Stokes, tier) builds, this order; p3s3_pass.sh:77 [step]
    FORK_KEYS = {'V_fwb': 'fork_V/selected_V_wb_fork.csv', 'V_fsb': 'fork_V/selected_V_sb_fork.csv',
                 'I_fwb': 'fork_I/selected_I_wb_fork.csv', 'I_fsb': 'fork_I/selected_I_sb_fork.csv'}   # the final fork build inputs; multiples_fork.py:483-484 [step]
    BUILD_WORKERS = 1                                     # concurrent catalogue builds; 1 = today's sequence (spec 11 speed-up 1: no product change) [step]
    PARENT_DIR = None                                     # P3_PARENT_DIR (parent snapshot): REQUIRED, never defaulted (B-59; gate_inputs.py:19
                                                          # would fall back to Run_P3S4); --inc-parents or the step's --parents DIR [env:P3_PARENT_DIR]
    STAGE_SCRIPTS = {'conform': 'p3s2_conform.py', 'fitpos': 'deep_fit_positions.py', 'select': 'select_v3.py',
                     'ephem': 'p3s2_ephem_filter.py', 'build': 'build_source_catalogs_v3.py', 'fork': 'multiples_fork.py',
                     'identity': 'p3s3_identity.py', 'localize': 'build_localizations.py',
                     'list': 'p3s2_transient_list.py'}    # under legacy_root('exopipe_ops'); p3s3_pass.sh:39-136 [step]
    STAGE_TIMEOUT_S = None                                # None = no time stop (Gregg: no time stop on production chains) [step]
    TRANSIENT_LIST_NAME = 'TRANSIENT_LIST_{label}_{utc}.csv'   # + _latest symlink; p3s3_pass.sh:136 [step]
    # ---- the association engine (lib/catalog/incremental.py): the LIVE builder's own functions, loaded by AST --------
    BUILDER = 'build_source_catalogs_v3.py'               # under legacy_root('exopipe_ops'); functions and constants below, read at every run [ast]
    BUILDER_FUNCS = ('_stat_as', '_elev', '_sys_det', '_sys_class', '_sstack_fails', 'jname', 'jname_long', 'unique_names',
                     'assoc_groups')                      # build_source_catalogs_v3.py:398-459, 494-550, 580-600, 620-625 [ast]
    BUILDER_CONSTS = ('K_ASSOC', 'OVRO_LAT', 'SYS_SCALE', 'SYS_PROVISIONAL_AS', 'THR')   # :127, :131, :483, :528-529 [ast]
    ASTROM_MODULE = 'p3s3_astrom.py'                      # under legacy_root('exopipe_ops'): the builder's _astrom (sys_arcmin, band_class) [in place]
    # The builder takes the sigma-stack threshold from the PRODUCTION package checkout (sys.path.insert(0,
    # '/lustre/gh/main/exopipe'), build_source_catalogs_v3.py:59, then search_i_transients.CONFIG, :613-617). That checkout is
    # not a site legacy root and has no paths key, so the file is named here; it is read by AST.
    SSTACK_SOURCE = '/lustre/gh/main/exopipe/exopipe/phase3/search_i_transients.py'   # CONFIG['SIGMA_THRESHOLD'] = 7.0 at :71 [ast]
    SSTACK_FALLBACK = 7.0                                 # the builder's own fallback when that module is not importable (:617; B-30)
    BEAM_DEFAULT_ARCSEC = 900.0                           # band without a master beam (deep; build_source_catalogs_v3.py:215; B-32)
    PAIR_SEARCH_PAD = 1.000001                            # KD-tree candidate radius x this; the exact builder test follows (no effect on results) [step]
    CROSSCHECK = True                                     # after each build: the builder's member partition and names must equal the
                                                          # engine's, else the unit REFUSES and the state is not advanced [step]


# =====================================================================================================================
# unit catalog-tiers (was exopipe/phase3/_cfgdraft_catalog-tiers.py)
# The catalog-tiers unit (exopipe3 catalog --tier sublst | snapshot).
#
# Values are the
# production values at exopipe_ops 0c1580c / clv15 39bdfd3 (spec plan/specs/catalog.md section 3, copied verbatim, plus the
# path templates and interpreter roles the tier modules need, each with its source line).
#
# Binding of each key during the window (the step calls clv15 / exopipe_ops modules IN PLACE, DESIGN 11.1):
#   [env:X]   passed to the in-place module as environment variable X
#   [arg:--x] passed as that command-line argument (passed only when it differs from the module's own default, so the
#             command line equals production's while the values agree)
#   [lit:F:N] a literal in the in-place module F at line N: the tier module reads it at start (AST, no import) and REFUSES on
#             a difference; a --set of a [lit] key REFUSES until the module is absorbed (it would change nothing)
#   [step]    used by the tier module's own (ported) code
# ``PROTECTED_KEYS`` (honoured by the config machinery since 2337938) lists the keys no --set / --config may change: the pinned inputs of the
# spec's lower-case ``protected`` tuples AND every [lit] key (an override of a value the in-place module holds as a literal would
# change nothing and make the record lie, spec section 3). ``RULED`` names the ledger ID of each ruled key (checked IDs).
# Shared roots are config.paths (SUBLST_ROOT, SNAPSHOT_FLEET_OUT, SNAPSHOT_REVIEW_ROOT, OPS_ROOT, CLV15_ROOT, ...; refactor chat
# decision 3) - no key here repeats one. Interpreters are the site file's PYTHON keys default / flow / py36 (decision 2), named in
# the tier modules, not here.
# Ownership (refactor chat decision 6): sub-LST parent catalogues are built by `masters --tier sublst --stages sources` (catalog
# preflight only checks them); snapshot per-tier localization is `serve`'s in the window; the fit-store wideband quarantine is
# `archive quarantine-rows` (catalog's store stage refuses unmarked rows); sub-LST tests (a)/(b) are masters/frames classes.
# Paths: 'ops' = /lustre/gh/main/exopipe_ops, 'clv' = /lustre/gh/main/clv15.
#
# Shared values NOT repeated here (they live in the catalog-deep draft's sections, per spec section 3): catalog.TABLES_SUBLST,
# catalog.FOOTPRINT_CAT_DIR['sublst'], catalog_conform.{TABLE_PREFIX,TABLE_ELEV,TABLE_RECORD_ONLY,SIZE_STEP}['sublst'],
# catalog_fitpos.{NPROC['sublst'],SUBLST_K_ARG}, catalog_select.PARENT_EXCLUSION, catalog_localize.{CATS,COMMON_FRAME,
# SNAPSHOT_TIERS,SNAPSHOT_ALLOW_MODEL_ERRORS}, fitting.K_TEMPLATE[('sublst', S)]. The tier modules read them from there and
# REFUSE, naming the key, when one is missing.
# =====================================================================================================================

class catalog_sublst(_Section):
    """sub-LST catalogue chain (sublst_catalog_chain.sh, sublst_catalogs.sh stages, sublst_catalog_publish.sh part 2)."""
    # pinned inputs (spec 'protected') + every [lit] key (bound to the in-place literal at preflight)
    PROTECTED_KEYS = ('TIER_RULE3_PIN', 'TIER_RULE3_PIN_MD5', 'TIER_RULE3_KEEP_TABLE', 'TIER_RULE3_KEEP_SHA256',
                      'COADD_RECORDS_FROZEN', 'MEMBERSHIP_VETO_PIN',
                      'MEMBERSHIP_VETO_PIN_MD5', 'FLUX_V1_TABLE', 'TIER_RULE4_RANGE', 'ELEV_FLOOR_DEG', 'REJECTED_SYS_ARCSEC',
                      'REJECTED_BEAM_ARCSEC', 'PERTIE_FALLBACK_CLAMP_MIN_DEG', 'AUDIT_RULINGS', 'AUDIT_APPROVED_REMOVALS')
    # the sub-LST root is config.paths.SUBLST_ROOT (/lustre/gh/main/phase3/sublst; sublst_catalogs.sh:22)
    ARM_TREES = {'A': 'tenmin_root', 'B': 'tenmin_root_x2', 'BI': 'tenmin_root_x2_inj'}   # under paths.SUBLST_ROOT; sublst_catalogs.sh:20 [env:P3_TENMIN_ROOT]
    ARM = 'B'                                             # served arm; sublst_catalog_publish.sh:38, sublst_resume_from_catalogs.sh:21 [step]
    CAT_ROOT = '/fast/gh/main/phase3/sublst_catalogs'     # node-local catalogue dirs catalog_/collect_/state_<SFX>; sublst_catalogs.sh:25 [step]
    LABEL = 'SLST{hh}{arm}'                               # sublst_catalogs.sh:24 [env:P3S_LABEL]
    SFX_19H_LEGACY = True                                 # 19h names omit the LST (E3); sublst_catalogs.sh:26, sublst_catalog_chain.sh:9 [step]
    SEARCH_STATE = '{ops}/sublst_search_state_{arm}'      # done/claims/failed under paths.OPS_ROOT; sublst_catalog_chain.sh:10 [step] -> search run records
    EXPECTED_JOBS = (36, 2)                               # 36 jobs less 2 per subband with NO_WINDOWS.txt; sublst_catalog_chain.sh:17-18 [step]
    CHAIN_MEM_GB = 100                                    # GB free in /user.slice; sublst_catalog_chain.sh:27 [step] -> runner admission --mem-gb
    CHAIN_MEM_WAIT_S = 43200                              # s; sublst_catalog_chain.sh:27 [step]
    FLUX_V1_TABLE = '/lustre/gh/main/phase3/sublst/catalog_inputs/shflux/flux_correction_v1_20260911.csv'   # unbaked frames only; sublst_catalogs.sh:68 [env:P3_FLUX_CORR_TABLE] (Gregg 2026-10-07 Q10)
    FLUX_BAKE_POLICY = 'branch'                           # 'branch' = baked/unbaked/mixed-refuses (today; B-72 b) | 'baked-only' (B-72 a); sublst_catalogs.sh:58-70 [step]
    TABLES_REQUIRED_METRIC = 'image-pixel'                # every sublst_ table key, elevation bands present; sublst_catalogs.sh:182-183 [step] (Gregg 2026-09-30/10-01)
    TIER_RULE3_PIN = '/lustre/gh/main/phase3/deep_search_refusals/Run_P3S5_pin_20261213T013826Z/deep_search_pin.csv'   # phase3_tier_rules.py:37 [lit] (RULINGS-GREGG-20261008-TIER3-FREEZE-B2-RECHAIN-LABELS)
    TIER_RULE3_PIN_MD5 = '942b0e5a39ebdf437db691bd544bc07a'   # phase3_tier_rules.py:38 [lit]
    # tier rule 3 honors the deep omission's KEEP (the refactor chat 2026-12-22, review of PR 295, implementing R-GREGG-20261024-
    # DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-HOLD-RELEASED "pass both = keep" and R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-
    # ANSWERS): a row of a refused cell stays when this decision table keeps the cell (lib/catalog/wraps/omission_keep.py: every
    # row KEEP, the pin's gate judged, the table's tag at or after the pin's attempt and within a day). The per-LST stage runs
    # before the cumulative writes its own table, so it reads this PIN: the served build's record (Run_SLSTB 2026-11-25); a cell
    # ABSENT or OMIT here but KEEP in a newer cumulative table stays removed (counted at the staging build, not fixed here).
    # Production's own chain (sublst_catalogs.sh:110-131) still removes every refused row (clv15 fix_ledger FINDING-20261222-
    # PRODUCTION-SUBLST-CATALOGS-TIER-RULE3-REMOVES-DEEP-OMISSION-KEEP-ROWS). [step]
    TIER_RULE3_KEEP_TABLE = '/data07/gh/phase3/transients/deep_omission/deep_omission_20261125T045442Z.csv'
    TIER_RULE3_KEEP_SHA256 = 'd49c4f3a1590fa470c2a0c6d3e3e919735656c7fc8dfa2ac581e11806a1514a9'   # [step] refused when it differs
    COADD_RECORDS_FROZEN = '/lustre/gh/main/phase3/sublst/deep_coadd_records_frozen_20261008'   # phase3_tier_rules.py:45 [env:P3_COADD_RUN unset -> lit]
    MEMBERSHIP_VETO_PIN = '/lustre/gh/main/phase3/sublst/deep_coadd_records_frozen_20261008/membership_vetoes_pinned.csv'   # phase3_tier_rules.py:54 [lit]
    MEMBERSHIP_VETO_PIN_MD5 = '851b16d86fe059c8c8bf43b1afa72344'   # phase3_tier_rules.py:55 [lit]
    TIER_RULE4_RANGE = (0.33, 3.0)                        # qa3_scale outside -> night refused when degenerate-flatDC; phase3_tier_rules.py:151 [lit] (RULING-TIER-RULE-4-FAILED-FLUX-SCALE; B-21 open)
    ELEV_FLOOR_DEG = 25.0                                 # deg at the window mid-time; gate_inputs.py:94 [lit] (IMPLEMENTED-10MIN-ELEVATION-FLOOR-25-DEG; B-25 open)
    # The window tie's untied-row fallback tables (sublst_pertie_fallback.json, sublst_pertie_frame_fallback.json; bins 25-35,
    # 35-50, 50-90 deg) are keyed on the nominal-LST FORMULA elevation they were derived with (sublst_pertie.py:411,
    # gate_inputs.window_elevation), while the floor is exact (ELEV_FLOOR_DEG at window_exact_elevations). A row the exact
    # floor admits whose formula elevation is below the lowest edge takes the lowest bin when that elevation is at or above
    # this, and REFUSES below it (an inconsistency): the window tie runs through
    # lib/catalog/wraps/sublst_pertie_fallback_clamp.py (clv15 fix_ledger AMEND-20261222-ELEVATION-CONVENTIONS-A4). The SAME
    # value clamps the conformance's bright-parent table elevation BAND KEY (formula elevation; band el25-35 in [23.5, 25.0)
    # deg, refused below): P6 of lib/catalog/wraps/conform_noise.py (AMEND-20261222-ELEVATION-CONVENTIONS-A5). [step]
    # The bound (review of PR 302, 2026-12-22): exact minus formula elevation is at most the hour angle between a window's
    # mid-time and the formula's bin center - at most 5 min (4.77 min measured over 4,849 production windows) = 1.25 deg of
    # hour angle, times cos(latitude) = at most 1.00 deg of elevation - plus J2000 to date, which adds at most about 0.38
    # deg in 2026 and grows by about 0.01 deg per year: together below 1.4 deg. A correct row at exact 25.0 deg has a
    # formula elevation of at least 23.634 deg in 2026-12 (worst case: mid-time at the bin edge, every azimuth; 23.592 deg
    # in 2030-01, 23.530 deg in 2035-01), so 23.5 deg is outside anything a correct row reaches; the bound reaches 23.5
    # deg a few years after 2035. (24.0 deg, the first value, refused 20 short production windows: lowest formula
    # elevation at exact 25.0 deg 23.834 deg, 00h 2025-09-02T01.)
    PERTIE_FALLBACK_CLAMP_MIN_DEG = 23.5                  # deg, formula elevation
    # A night that data_decisions.csv excludes AFTER its 10-minute search - THE ONE PLACE of this decision (read by
    # lib/catalog/excluded_since.py; the refactor chat's reading of the exclusion rule, 2026-12-22, reported to Gregg):
    #   'drop-its-rows'       the night's rows leave in the conformance step; the search attempt and the other nights' rows
    #                         stay, but for a row that a later rule kept only for one of those that left (a pulsar group).
    #                         Why: one 10-minute attempt holds every night of an LST and band, a night's residual is its
    #                         own window image minus a Master without it, and the statistics keep a night excluded since
    #                         (clv15 fix_ledger R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT).
    #                         Against: the night is still in the leave-one-out Masters the other nights were searched on;
    #                         the merge stage lists those attempts as "Masters to rebuild".
    #   'refuse-the-attempt'  the deep tier's rule (2026-09-06, catalog_merge.STALENESS_GATE; not changed by this key): every
    #                         row of the attempt refused, the cell searched again.
    # Until 2026-12-22 neither happened: the exclusion test compared the window's date with the list's nights and never
    # matched (FINDING-20261222-EXCLUSION-TEST-NEVER-MATCHES-10-MINUTE-WINDOW-DATES).
    NIGHT_EXCLUDED_AFTER_SEARCH = 'drop-its-rows'
    PERTIE_SHARDS = 16                                    # CASA imfit shards; sublst_catalogs.sh:46-49 [arg:--shards]
    PERTIE_WORKERS = 16                                   # few-frame stage workers; sublst_catalogs.sh:48-49 [arg:--workers]
    PERTIE_TEST_PIXELS = 40                               # reference fits re-measured in the window pixels (T3); sublst_catalog_chain.sh:37 [arg:--pixels]
    PERTIE_TEST_LIGHTCURVES = 5                           # few-frame light curves re-read from the cubes (T7); sublst_catalog_chain.sh:37 [arg:--lightcurves]
    ASTROM_FRAME_TEST_SCREENS = 8                         # screens checked against their pixels; sublst_catalog_chain.sh:39 [arg]
    SERVED_BUILD = 'noveto'                               # pages read source_catalogs_noveto_* and localizations_noveto; sublst_pages_prep.py:69, :104 [step]
    BUILDS = ('noveto', 'veto')                           # today both are built (B-24 open); sublst_catalog_chain.sh:30-31 [step]
    RUN_COMPARE = True                                    # old-vs-new comparison, failures logged only (B-24 open); sublst_catalog_chain.sh:41-43 [step]
    RUN_REFTIE = True                                     # reference tie annotation, output unread (ruling S1 open; speed-up 3); sublst_resume_from_tie.sh:25 [step]
    REFTIE_SHARDS = 16                                    # sublst_resume_from_tie.sh:25 [env:P3_REFASTRO_SHARDS]
    REFTIE_MEMCAP_GB = 250                                # GB: the tie starts only while /user.slice holds less; sublst_resume_from_tie.sh:12 (CAP) [step] (the script waits; the step refuses until runner admission exists, K7)
    COMPARE_DIR = '{root}/compare_{lst}/new_{arm}/catalog'   # small products copied for pages (root = paths.SUBLST_ROOT); sublst_catalog_chain.sh:44-52 [step]
    REJECTED_SYS_ARCSEC = 60.0                            # rejected-record systematic (M32 open, B-39 open); emit_rejected_record.py:23 [lit]
    REJECTED_BEAM_ARCSEC = {'Red': 787.0, 'Green': 518.0, 'Blue': 374.0, 'Full': 528.0}   # emit_rejected_record.py:24 [lit]
    # (PARENT_REBUILD_NPROC dropped: the parent build is masters --tier sublst --stages sources, decision 6 / crosscheck group 9)
    # ---- path templates and interpreters the tier module needs (added by catalog-tiers; values = the launchers' own)
    TENMIN_TREE = '{root}/{tree}'                         # P3_TENMIN_ROOT = SL/tenmin_root[_x2[_inj]]; sublst_catalogs.sh:20 [env:P3_TENMIN_ROOT]
    SEARCH_DIR = '{root}/search_{arm}'                    # SRC, the arm's search outputs <cell>_<S>/; sublst_catalogs.sh:27 [step]
    COADD_DIR = '{root}/coadd_{lst}'                      # sublst_catalogs.sh:29 [env:P3_COADD_ROOT]
    PARENT_DIR = '{root}/parent_catalogs_{lst}'           # sublst_catalogs.sh:29 [env:P3_PARENT_DIR]; sublst_parent_catalogs.py:16 writes here
    ROOTS_CSV = '{root}/catalog_inputs/roots_{lst}.csv'   # sublst_catalogs.sh:30, sublst_catalog_chain.sh:36 [env:P3S2_ROOTS_CSV]
    STACK_ROOT = '{root}/{lst}'                           # window stacks SL/<LST>; sublst_catalogs.sh:46-48 [arg:--stack-root]
    COMPARE_ROOT = '{root}/compare_{lst}'                 # sublst_catalog_chain.sh:42 (old/ and new_<arm>/ under it) [step]
    # ---- the per-hour chain: `catalog --tier sublst --incremental --epochs <LST>_<date>` (lib/catalog/incremental_sublst.py)
    # The night pass's own directory of one night of one LST hour and arm ({transients_root} = paths.TRANSIENTS_ROOT, beside
    # the 10-minute grouping catalog_grouping.SUBLST_DIR). It is kept after the pass: every later night's grouping run reads its
    # master_catalog.csv and window-tie rows (grouping_stage.assemble_tenmin_input) until the next all-nights pass, and the
    # pages of the night read its index hour_views.json (NEW, refactor chat 2026-11-24) [step]
    NIGHT_DIR = '{transients_root}/sublst_nights/{lst}_{arm}/{night}'
    # one per-hour item at a time groups, builds and views on the 10-minute grouping (an flock in the grouping directory held
    # from the grouping run to the last view): a second item waits up to this long, then REFUSES naming the holder (the
    # grouping unit's own lock refuses at once, so two hours' items would otherwise refuse each other) [step]
    NIGHT_LOCK_WAIT_S = 7200
    # THE PERIODIC AUDIT PASS (catalog --tier sublst --audit, lib/catalog/audit_sublst.py; R-GREGG-20261222-ELEVEN-ANSWERS-
    # SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-PEEL-MEASUREMENTS, answer 7). The rulings an audit may apply
    # and the ONE rule whose removals of served detections each approves ('' = none: a routine audit). 'elevation' approves a
    # removal by the 10-minute 25-degree floor whose exact elevation, calculated again, is below it. Any other served
    # detection or source an audit would remove refuses its commit, unless named below. A new ruling enters here with the code
    # that carries it out; a new rule also needs its separate calculation in audit_sublst.
    AUDIT_RULINGS = {'R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED': 'elevation',
                     'R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS': ''}
    # (audit name, cand_id or source key '<LST> <build>_<K>/<band>:<source_id>' as the audit's compare.json lists it, the ledger ID
    # of Gregg's approval): single removals he approved for one audit
    AUDIT_APPROVED_REMOVALS = ()
    RULED = {'AUDIT_RULINGS': ('R-GREGG-20261222-ELEVEN-ANSWERS-SWITCH-ROWS-SIZE-RULE-AUDIT-PASS-DEEP-REMOVALS-SNAPSHOT-SERVE-'
                               'PEEL-MEASUREMENTS', 'R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS'),
             'TIER_RULE4_RANGE': 'RULING-TIER-RULE-4-FAILED-FLUX-SCALE',
             'ELEV_FLOOR_DEG': 'IMPLEMENTED-10MIN-ELEVATION-FLOOR-25-DEG',
             'PERTIE_FALLBACK_CLAMP_MIN_DEG': ('AMEND-20261222-ELEVATION-CONVENTIONS-A4-TENMIN-PERTIE-FALLBACK-BIN-KEY-STAYS-ON-'
                                               'FORMULA-CLAMPED',
                                               'AMEND-20261222-ELEVATION-CONVENTIONS-A5-TENMIN-CONFORM-BRIGHT-SOURCE-TABLE-BAND-'
                                               'KEY-CLAMPED'),
             'FLUX_BAKE_POLICY': 'IMPLEMENTED-Q10-DEEP-FLUX-SCALE-BAKED-AND-Q1-FRAME-TIME-IN-10MIN-STACKS',
             'TABLES_REQUIRED_METRIC': ('R-SUBLST-TABLES-GO-ELEVATION-BANDS',
                                        'RULINGS-GREGG-20261013-DECISIONS-1-7-AND-TENMIN-TABLES'),
             'TIER_RULE3_PIN': 'RULINGS-GREGG-20261008-TIER3-FREEZE-B2-RECHAIN-LABELS',
             'BUILDS': 'RULING-GREGG-20261008-PER-CASE-TIE-EVERYWHERE-SUBBAND-FALLBACK-B2-FINISHES-FIRST'}   # both builds today (B-24 open)


class catalog_sublst_tie(_Section):
    """window tie (sublst_pertie.py) - every constant of the module, and its md5-pinned tables (PROTECTED)."""
    # every key of this section is a [lit] of sublst_pertie.py / astrom_frame.py or a pinned table: none is overridable
    PROTECTED_KEYS = ('WIDEN_DEG', 'REF_TRY', 'REF_N', 'TIE_MIN_REFS', 'TIE_CONSISTENCY_K', 'TIE_SYS_FLOOR_ARCMIN', 'ACCEPT_SNR',
                      'ACCEPT_OFFSET_BEAMS', 'ISOL_BEAMS', 'ISOL_FRAC', 'ISOL_SEARCH_DEG', 'STAT_COEFF_SNR_FLOOR', 'ELEV_BANDS_DEG',
                      'FALLBACK_PCT', 'FALLBACK_MIN_N', 'FEW_Z',
                      'FEW_FRAC', 'MAX_SIGNAL_FRAMES', 'CUBE_ROOTS', 'CALIB_GRID_STEP_PCT', 'CALIB_MIN_N', 'PAIR_CAP_PER_REF',
                      'RHO_PAIR_CAP', 'RADIUS99_EDGES', 'WINERR_SNR_EDGES', 'ERR_MIN_N', 'PINNED_TABLES', 'ERRMODEL_FITS',
                      'ERRMODEL_FITS_SHA256', 'VLSSR_CAT', 'VLSSR_SHA256', 'ASTROM_FRAME_INPUT_DIR', 'ASTROM_FRAME_INPUT_MD5_FILE',
                      'ASTROM_FRAME_SCREEN_MANIFEST_MD5', 'ASTROM_FRAME_BAND_FALLBACK_PCT')
    WIDEN_DEG = (10.0, 15.0, 20.0, 25.0, 30.0)            # deg reference search radii; sublst_pertie.py:77 [lit] (RULING-GREGG-20261008-ASTROMETRY-MEASURE-DONT-MOVE-BOTH-TIERS item 2)
    REF_TRY = (8, 6, 6, 6, 6)                             # candidates fitted per radius; sublst_pertie.py:79 [lit]
    REF_N = 3                                             # references used per detection; sublst_pertie.py:80 [lit]
    TIE_MIN_REFS = 2                                      # fewer accepted -> untied; sublst_pertie.py:81 [lit]
    TIE_CONSISTENCY_K = 3.0                               # x combined statistical sigma x sqrt 2 (or one beam); sublst_pertie.py:82 [lit]
    TIE_SYS_FLOOR_ARCMIN = 0.05                           # arcmin; sublst_pertie.py:83 [lit]
    ACCEPT_SNR = 7.0                                      # sigma, accepted reference fit; sublst_pertie.py:84 [lit]
    ACCEPT_OFFSET_BEAMS = 1.0                             # beams; sublst_pertie.py:85 [lit]
    # reference isolation (R-GREGG-20261120-TENMIN-TIE-REFERENCE-ISOLATION-RULE): a Master reference with another Master Gaussian (any
    # code) of peak >= ISOL_FRAC x its own within ISOL_BEAMS x the window BMAJ is never fitted, in the window and per-frame ties
    ISOL_BEAMS = 2.0                                      # window beams (BMAJ); sublst_pertie.py:90 [lit]
    ISOL_FRAC = 0.25                                      # neighbor peak / reference peak; sublst_pertie.py:91 [lit]
    ISOL_SEARCH_DEG = 3.0                                 # deg neighbor search radius (2 beams <= 1.1 deg at 18 MHz); sublst_pertie.py:92 [lit]
    STAT_COEFF_SNR_FLOOR = (0.42, 5.0)                    # sublst_pertie.py:86 [lit] (Gregg 2026-09-28)
    ELEV_BANDS_DEG = ((25.0, 35.0), (35.0, 50.0), (50.0, 90.01))   # sublst_pertie.py:87 [lit] (Gregg 2026-09-27)
    FALLBACK_PCT = 90.0                                   # untied -> measured 90th percentile (ruling item 3); sublst_pertie.py:88 [lit]
    FALLBACK_MIN_N = 20                                   # tied detections per bin, else refuse; sublst_pertie.py:89 [lit]
    FEW_Z = 5.0                                           # sigma, a signal frame; sublst_pertie.py:536 [lit] (RULINGS-GREGG-20261009-ASTROMETRY-FOLLOWUPS-1-8 item 1)
    FEW_FRAC = 0.5                                        # signal fraction in the signal frames; sublst_pertie.py:537 [lit]
    MAX_SIGNAL_FRAMES = 6                                 # frames (one minute); sublst_pertie.py:538 [lit]
    CUBE_ROOTS = ('/lustre/gh/main/phase3/sublst/cubes_deepflow_18_23', '/lustre/pipeline/exopipe/phase3/snapshot_cubes')   # deep-flow root first (E4); sublst_pertie.py:539 [lit]
    CALIB_GRID_STEP_PCT = 0.5                             # percent; sublst_pertie.py:944 [lit] (list comprehension: not bound by the AST check)
    CALIB_MIN_N = 200                                     # sublst_pertie.py:945 [lit]
    PAIR_CAP_PER_REF = 10                                 # sublst_pertie.py:946 [lit]
    RHO_PAIR_CAP = 60                                     # sublst_pertie.py:1040 [lit]
    RADIUS99_EDGES = (10.0, 20.0)                         # peak |SNR| bins; sublst_pertie.py:1043 [lit] (RULINGS-GREGG-20261010-TENMIN-SANDWICH-AND-NEW-LSTS)
    WINERR_SNR_EDGES = (8.0, 9.0, 10.0, 11.0, 12.5, 15.0, 20.0, 30.0, 50.0)   # sublst_pertie.py:1050 [lit]
    ERR_MIN_N = 100                                       # fits per (class, SNR bin) for the derivation; sublst_pertie.py:1052 [lit]
    PINNED_TABLES = {'sublst_pertie_fallback.json': '915333b506488b3804736c6d6c24046e',          # sublst_pertie.py:90-91
                     'sublst_pertie_frame_fallback.json': 'f3c74d0e89faf50650dde80abfac4065',    # :540-541
                     'sublst_pertie_calib.json': '14cda064493058caf6e23213976523d2',             # :942-943
                     'sublst_pertie_winerr.json': '247999ec443bde8961edd5ac22312e81',            # :1032-1033
                     'sublst_pertie_frame_scale.json': '447c049efc1475e3ffb13a23ffc0a8ce',       # :1034-1035
                     'sublst_pertie_rho.json': '5b3827c09a7692998b573d308b226f4c',               # :1036-1037
                     'sublst_pertie_radius99.json': '10805bc8dcfc59a5256b89b0a827bea2'}          # :1041-1042; read beside the module (_HERE, :76) [lit]
    ERRMODEL_FITS = '/lustre/gh/main/phase3/astrom_frame_inputs_20261008/tenmin_window_fits_20261008.csv.gz'   # sublst_pertie.py:1044 [lit]
    ERRMODEL_FITS_SHA256 = 'ea15c200294c0b0bde0dddcf5727524d85f80aa0cb30080c846c1f027e170153'   # sublst_pertie.py:1045 [lit]
    VLSSR_CAT = '/lustre/gh/main/catalogs/radio_surveys_20261006/FullVLSSCatalog.text'   # sublst_pertie.py:1046 [lit]
    VLSSR_SHA256 = 'c101910cea4d5addee258d8ca4600d9d1f7451a82f171415554ff075780b19fe'   # sublst_pertie.py:1047 [lit]
    ASTROM_FRAME_INPUT_DIR = '/lustre/gh/main/phase3/astrom_frame_inputs_20261008'   # astrom_frame.py:59 [env:P3_ASTROM_FRAME_INPUTS unset -> lit default]
    ASTROM_FRAME_INPUT_MD5_FILE = 'astrom_frame.py:60 INPUT_MD5'   # md5 dict of the frozen inputs, read from the module [lit]
    ASTROM_FRAME_SCREEN_MANIFEST_MD5 = 'f00d29e0d32fc99526f11a88b6e5dc73'   # astrom_frame.py:74 [lit]
    ASTROM_FRAME_BAND_FALLBACK_PCT = 90.0                 # astrom_frame.py:77 [lit]
    RULED = {'WIDEN_DEG': 'RULING-GREGG-20261008-ASTROMETRY-MEASURE-DONT-MOVE-BOTH-TIERS',
             'FALLBACK_PCT': 'RULING-GREGG-20261008-ASTROMETRY-MEASURE-DONT-MOVE-BOTH-TIERS',
             'ISOL_BEAMS': 'R-GREGG-20261120-TENMIN-TIE-REFERENCE-ISOLATION-RULE',
             'ISOL_FRAC': 'R-GREGG-20261120-TENMIN-TIE-REFERENCE-ISOLATION-RULE',
             'ISOL_SEARCH_DEG': 'R-GREGG-20261120-TENMIN-TIE-REFERENCE-ISOLATION-RULE',
             'STAT_COEFF_SNR_FLOOR': 'R-ASSOCIATION-RADIUS-QUADRATURE',
             'ELEV_BANDS_DEG': 'R-SUBLST-TABLES-GO-ELEVATION-BANDS',
             'FEW_Z': 'RULINGS-GREGG-20261009-ASTROMETRY-FOLLOWUPS-1-8',
             'RADIUS99_EDGES': 'RULINGS-GREGG-20261010-TENMIN-SANDWICH-AND-NEW-LSTS'}


class catalog_sublst_veto(_Section):
    """master-leak veto re-derived for windows (leak_veto_sublst.py); its output is not served (B-24 open)."""
    PROTECTED_KEYS = ('REF_PEAK_MIN_JY', 'EL_BINS_DEG', 'DEEP_WEIGHTS_CSV')   # [lit]; the [env] keys are overridable
    ELEV_FLOOR_DEG = 30.0                                 # deg, affected side where the Master has >= MASTER_MIN_JY; leak_veto_sublst.py:33 [env:ELEV_FLOOR] (R-LEAKVETO-IN-GATED-PATH, Gregg 2026-09-22)
    ENVELOPE_PCT = 97.0                                   # percentile of reference (frame - Master)/Master; leak_veto_sublst.py:34 [env:ENVELOPE_PCT]
    REF_MIN = 8                                           # references needed, else refuse; leak_veto_sublst.py:35 [env:REF_MIN]
    MASTER_MIN_JY = 0.5                                   # Jy; leak_veto_sublst.py:36 [env:MASTER_MIN_JY]. The elevation rule's floor
                                                          # is max(MASTER_MIN_JY, MASTER_MIN_JY x F), F = B / FLUXDC of the row's own window
                                                          # (exopipe_ops 7119fad, R-REFACTOR-20261104-LEAKVETO-FLOOR-RESTORE-ONLY: the ruled
                                                          # 0.5 Jy on the deep flux scale, never lower - the veto never removes more;
                                                          # columns window_flux_factor, master_floor_jy). The references' 0.5 Jy (Mref,
                                                          # MIref) and the wander column's bright test stay un-scaled (a units-audit item)
    REF_PEAK_MIN_JY = 1.0                                 # Jy, reference parents; leak_veto_sublst.py:153 [lit] (inline literal: not bound by the AST check)
    EL_BINS_DEG = ((0, 18), (18, 23), (23, 28), (28, 35), (35, 45), (45, 90))   # leak_veto_sublst.py:38 [lit]
    K_ASTROM = 12                                         # references for the local astrometry column; leak_veto_sublst.py:39 [env:K_ASTROM]
    R_ASTROM_DEG = 10.0                                   # deg; leak_veto_sublst.py:39 [env:R_ASTROM_DEG]
    DEEP_WEIGHTS_CSV = '/lustre/pipeline/exopipe/phase3/Coadd/Run_20260909_000000/{lst}/{band}/weights.csv'   # LIVE deep record, not the frozen one (B-20); leak_veto_sublst.py:32 [lit] (f-string of argv: not bound by the AST check)
    RULED = {'ELEV_FLOOR_DEG': 'R-LEAKVETO-IN-GATED-PATH'}


class catalog_snapshot(_Section):
    """snapshot batch chain (snapshot_rechain_batch.sh steps 0-5 + run test; phase3_snapshot_chain.py constants)."""
    # pinned inputs (spec 'protected') + every [lit] constant of phase3_snapshot_chain.py / refastro / the run content test;
    # [arg] and [env] keys stay overridable (passed only when they differ from the module default)
    PROTECTED_KEYS = ('CHECKSOURCES', 'CURVE_CONSTANTS', 'GHOST_DATES', 'GHOST_OFFSET_DEG', 'GHOST_SIGMA_DEG',
                      'MIN_ELEVATION_DEG', 'ATEAM_ANCHOR_DEG', 'ATEAM_MIN_DEG', 'ATEAM_SLOPE', 'ATEAM_FIXED_DEG', 'ATEAM_FLUX_NPZ',
                      'EPHEM_DEG', 'JUPITER_BEAMS', 'GHOST_MATCH_PERCENTILE', 'NEG_LOBE', 'VHF_FLOOR', 'VHF_EVENT_VETO', 'ASYM',
                      'E_MAX', 'VETO_RECORD_SNR', 'E_PROMOTE', 'XM_PERCENTILE', 'INSTANT_BIN_S', 'REPEAT_CONSTRAIN_K',
                      'REPEAT_SKY_RATE_ARCSEC_S', 'CHECKSOURCE_MATCH_ARCMIN', 'ASTROM_FIT_SNR', 'NO_SOURCE_SNR',
                      'REJECT_NO_SOURCE_FIT', 'REJECT_UNCONSTRAINED_FIT', 'CLUSTER', 'GATE3D', 'GATE3D_NTHR', 'LC_CACHE_DEFAULT',
                      'VETO_PROCS_DEFAULT', 'REFASTRO_SHARDS_DEFAULT', 'REF_MAX_SEP_DEG', 'TEST_GATE3D_PCT', 'TEST_MEMBER_ORDER',
                      'TEST_GHOST_LEAK_DEG', 'PRE_BUNDLE_TIE_MODEL', 'CARD2', 'RESTORED_BY', 'RESTORE_TOL_BEAMS',
                      'RESTORE_MARKER_KEY', 'SAMPLES', 'TIERSERVE_TIERS', 'TIERSERVE_OUTCOMES')
    # ---- driver (snapshot_rechain_batch.sh). Shared roots: paths.SNAPSHOT_FLEET_OUT (the chain's --proto-root,
    # snapshot_rechain_batch.sh:280), paths.CLV15_ROOT (--samples-dir, phase3_snapshot_chain.py:3329: of the prefit and tie passes;
    # the full chain reads the run's copies of SAMPLES below, --samples-dir RUN/sample_catalogs), paths.SNAPSHOT_REVIEW_ROOT
    # (the served run, :56), paths.OPS_ROOT
    RUN_PREFIX = 'Run_SNAP'                               # snapshot_rechain_batch.sh:49 [step]
    REVIEW_MIN_FREE_GB = 100      # P-G25: a production chain refuses BEFORE its build when the review disk (site REVIEW_HOST,
                                  # paths.SNAPSHOT_REVIEW_ROOT) has less free; the chain's last step copies its run there (runs of
                                  # 7-54 GB on 11-13/15; the pool also takes the recorder's ~250 GB/day). From the 11-15 /data07
                                  # ENOSPC: seven re-chains built for hours, then refused at the copy (OPS-20261115-RECHAIN-COPY-
                                  # AFTER-DATA07-ENOSPC; requirement (b) in plan/CUTOVER_READINESS.md)
    WORK_ROOT = '/fast/gh/main/phase3'                    # snapshot_rechain_<NAME>/<NAME>; snapshot_rechain_batch.sh:51 [step]
    BATCH_DIR = '/lustre/gh/main/exopipe_ops/snapshot_batch'   # stores, tie cache, claims, rechain_<NAME>; snapshot_rechain_batch.sh:51 [step]
    BATCH1_STORE = '/fast/gh/main/phase3/snapshot_batch1/fits_store_batch1.csv'   # on the chain host only; snapshot_rechain_batch.sh:55 [step] (host in site file)
    MASTER_CATALOGS = '/lustre/gh/main/exopipe_ops/snapshot_master_catalogs'   # snapshot_rechain_batch.sh:280 [arg:--master-catalogs]
    CURVE_CONSTANTS = '/lustre/gh/main/clv15/snapshot_curve_constants.json'   # snapshot_rechain_batch.sh:280 [arg:--curve-constants] (B-19 open)
    LIGHTCURVES_ROOT = '/lustre/gh/main/exopipe_ops/snapshot_lightcurves'   # snapshot_rechain_batch.sh:280 [arg:--lightcurves-root]
    VETO_RECORD_ROOT = '{run}/vetoed'                     # snapshot_rechain_batch.sh:354 [arg:--veto-record-root] (chain default /lustre/pipeline/exopipe/phase3/snapshot_vetoed, phase3_snapshot_chain.py:3356)
    DIRTY_CELLS = '/lustre/gh/main/exopipe_ops/snapshot_fleet_worklist_dirtyI_20260918.txt'   # phase3_snapshot_chain.py:3343 [arg:--dirty-cells] (B-77 open)
    DIRTY_I_FLOOR = 0.0                                   # sigma; 0 = a dirty cell refuses; phase3_snapshot_chain.py:3346 [arg:--dirty-i-floor]
    # THE RUN'S SAMPLE CATALOGS (cutover row 70; FIX-20261125-SNAPCOMB-REJUDGE-PER-RUN-SAMPLE-CATALOGS): the chain stage copies
    # these files of paths.CLV15_ROOT into <run>/sample_catalogs/ with their md5s in its sample_catalogs.json and passes
    # --samples-dir <run>/sample_catalogs; the re-judging reads that record (lib/catalog/run_samples.py). (tag, file) as the
    # chain's load_samples reads them
    SAMPLES = (('Hot_Warm_Jupiters', 'Hot_Warm_Jupiters.csv'), ('10pc', '10pc.csv'), ('25pc', '25pc.csv'), ('LPTs', 'LPTs.csv'),
               ('flare_ucd', 'flare_ucd.csv'), ('sydney_stars', 'sydney_stars.csv'), ('pulsars_atnf', 'pulsars_atnf.csv'))
                                                          # phase3_snapshot_chain.py:485-488 SAMPLES [lit]
    # THE PER-TIER SERVING TABLE (cutover row 71): the tiers phase3_snapshot_tierserve.py writes rows for and the chain outcomes
    # it reads, as the content test served_tiers (lib/catalog/tests_snapshot.py) checks the table; the stage tierserve refuses
    # while they differ from the module's
    TIERSERVE_TIERS = ('10s', '1min')                     # phase3_snapshot_tierserve.py:46 TIERS [lit]
    TIERSERVE_OUTCOMES = ('served', 'no-route', 'not-designated', 'fit-pending')   # phase3_snapshot_tierserve.py:47 OUTCOMES [lit]
    LIMIT_H = 1000                                        # h runaway guard (Gregg: no time stop); snapshot_rechain_batch.sh:68 [step]
    FAST_FREE_MIN_GB = 400                                # GB free on the chain host's /fast; snapshot_rechain_batch.sh:170 [step]
    PRE_BUNDLE_TIE_MODEL = 'stat0.42floor5_refh10'        # refused tie-cache model; snapshot_rechain_batch.sh:65 [step]
    ELIGIBLE_STATUSES = ('TO-PREFIT', 'PREFIT-DONE', 'PREFIT-STALE', 'WRITER-ACTIVE')   # snapshot_rechain_batch.sh:99 [step]
    PREFIT_RELEASE_WAIT = (45, 120)                       # tries x s for the prefit writer to let go (90 min); snapshot_rechain_batch.sh:116-122 [step]
    STORE_QUIET_MIN = 11                                  # min a store must be unwritten; snapshot_rechain_batch.sh:178 [step]
    STORE_QUIET_WAIT = (16, 120)                          # tries x s; snapshot_rechain_batch.sh:177-181 [step]
    LIST_PARALLEL = 12                                    # per-cell repair / prefit lists at a time; snapshot_rechain_batch.sh:248, :286 [step]
    PREFIT_MAX_ITER = 3                                   # snapshot_rechain_batch.sh:283, :306 [step] (Gregg 2026-10-07 Q6)
    FIT_PROCS_RESERVE = 2                                 # fitter processes = free cores - 2 per node; snapshot_rechain_batch.sh:222 [step]
    TIE_SHARDS = (30000, 16, 8)                           # >= 30,000 detections at the fit step -> 16 imfit shards, else 8; snapshot_rechain_batch.sh:322 [env:P3_REFASTRO_SHARDS]
    TIE_CELLS_PER_NODE = 3                                # snapshot_rechain_batch.sh:330 [step]
    CHAIN_REFASTRO_SHARDS = 24                            # snapshot_rechain_batch.sh:338 [env:P3_REFASTRO_SHARDS]
    VETO_PROCS = 24                                       # batch script 24 (byte-identical at any count, chain.py:2723); b2 ran 8 after ENOMEM (exopipe_ops 6a88359) [env:P3_VETO_PROCS] (question Q6 open)
    LC_CACHE_MAX = 4000                                   # tables of ~30.7 MB; snapshot_rechain_batch.sh:338 [env:P3_LC_CACHE_MAX]
    MEM_MODEL = {'base_gb': 60.0, 'gb_per_m_loaded': 2.2, 'gb_per_m_fitstep': 10.0, 'gb_per_table': 0.031, 'tables_per_cell': 30,
                 'min_gb': 250, 'max_gb': 390}         # snapshot_rechain_batch.sh:345-350 [step]
    MEM_WAIT_S = 28800                                    # s; snapshot_rechain_batch.sh:352 [step]
    SERVED_PORT_CHECK = 8779                              # the served run whose cells must be kept; snapshot_rechain_batch.sh:103 [step] (serve config owns the port)
    # ---- chain (phase3_snapshot_chain.py constants, all [lit] unless an argument is named)
    STORE_FLOOR = 7.0                                     # sigma; :98 [arg:--store-floor] (Gregg 2026-09-22 "Use floor 7")
    SEED_FLOOR = 8.0                                      # sigma; :101 [arg:--seed-floor]
    MIN_ELEVATION_DEG = 30.0                              # deg; :106 (Gregg 2026-09-09)
    ASSOC_FLOOR = 7.0                                     # sigma; :107 [arg:--assoc-floor]
    REPEAT_FLOOR = 7.0                                    # sigma; :113 [arg:--repeat-floor]
    SINGLETON_FLOOR = {'I': 10.0, 'V': 8.0}               # sigma; :114-115 [arg:--singleton-floor(-v)] (Gregg 2026-09-09, 2026-09-13)
    ATEAM_ANCHOR_DEG = 3.5                                # deg Tau A anchor; :130 (Gregg 2026-09-05)
    ATEAM_MIN_DEG = 6.0                                   # deg; :131 (Gregg 2026-09-20)
    ATEAM_SLOPE = 0.18                                    # (F / F_TauA)^0.18; :132
    ATEAM_FIXED_DEG = {'HyaA': 2.5, 'HerA': 2.5}          # deg; :133
    ATEAM_FLUX_NPZ = '/lustre/gh/calibration/pipeline/workingv17/primary_calibrator_flux_models.npz'   # :134
    EPHEM_DEG = 2.0                                       # deg Sun (and Jupiter floor) at each frame's time; :137 (Gregg 2026-10-07 item 26)
    JUPITER_BEAMS = 8.0                                   # beam FWHM; :142 (Gregg 2026-09-11)
    GHOST_DATES = ('2024-12-28',)                         # :167 (RULINGS-GREGG-20261007-STATUS-ANSWERS Q9; B-79)
    GHOST_OFFSET_DEG = (-20.745, 6.854)                   # (dl, dm) deg about the zenith; :168
    GHOST_SIGMA_DEG = 0.065                               # :169
    GHOST_MATCH_PERCENTILE = 95.0                         # :170
    NEG_LOBE = (5.0, 0.25, 1.5)                           # rms, ratio (ratified 2026-09-20), beams; :183, :190, :192
    VHF_FLOOR = 10.0                                      # sigma; :198 (Gregg 2026-09-14)
    VHF_EVENT_VETO = False                                # annotation only; :203
    ASYM = {'angle_deg': 45.0, 'half_deg': 45.0, 'r_beams': (0.5, 1.5), 'snap_px': 1e-6, 'd': 0.08, 'z': 3.0}   # :210-223 (Gregg 2026-09-14)
    E_MAX = 0.03                                          # label threshold only; :234
    VETO_RECORD_SNR = 30.0                                # sigma; :238
    E_PROMOTE = 0.5                                       # :239
    XM_PERCENTILE = 95.0                                  # :240
    INSTANT_BIN_S = 10.0                                  # s (instants keyed by file-name ts: D3, parity keeps it); :241
    REPEAT_CONSTRAIN_K = 3.0                              # :245 (Gregg 2026-09-15)
    REPEAT_SKY_RATE_ARCSEC_S = 15.0                       # :246
    CHECKSOURCES = '/lustre/gh/main/exopipe_ops/snapshot_checksources.csv'   # :250 (R-SNAP-CHECKSOURCE-GATE-LPT-AND-PULSAR-IMPLEMENTED; B-78)
    CHECKSOURCE_MATCH_ARCMIN = 15.0                       # :2865, :2871 (no ruling; B-78) (inline literal: not bound by the AST check)
    STRUCT = {'k': 10.0, 'box_fwhm': 2.0, 'box_min_px': 15}   # :263-266 [arg:--struct-k]
    ASTROM_FIT_SNR = 7.0                                  # :756 (CLAUDE.md 5) (inline: not bound)
    NO_SOURCE_SNR = 8.0                                   # :960 (Gregg 2026-09-07) (inline: not bound)
    REJECT_NO_SOURCE_FIT = True                           # :947 (inline: not bound)
    REJECT_UNCONSTRAINED_FIT = True                       # :959 (RATIFIED-AND-IMPLEMENTED-EVERY-UNCONSTRAINED-FRAME-REMOVED-SNAPSHOT-TIER; M29 open) (inline: not bound)
    CLUSTER = (10.0, 15.0)                                # deg, min annotation window; :1495-1496 (inline: not bound)
    GATE3D = {'ratio': 2.0, 'snr': 8.0, 'parent_scale_refs': 10, 'match_percentile': 95.0, 'self_parent_all_bands': False,
              'ratio_high': 5.0, 'alpha': -1.5, 'alpha_min_sb': 4}   # :1792-1829 (Gregg 2026-09-18, 2026-10-04, 2026-10-07 Q15)
    GATE3D_NTHR = ((0.0, 3.0, 1), (3.0, 5.0, 1), (5.0, 10.0, 3), (10.0, 20.0, 23), (20.0, 50.0, 83), (50.0, float('inf'), 135))   # PROVISIONAL; :1795
    LC_CACHE_DEFAULT = 200                                # tables when P3_LC_CACHE_MAX unset; :1851 (inline: not bound)
    VETO_PROCS_DEFAULT = 16                               # :2723 (inline: not bound)
    REFASTRO_SHARDS_DEFAULT = 8                           # phase3_snapshot_refastro.py:354
    REF_MAX_SEP_DEG = 10.0                                # phase3_snapshot_refastro.py:47 ("nearby (within 10 degrees)")
    FLOW_MODE = True                                      # P3_SNAP_FIT_RAW unset -> flow-registered frames; :78 [env:P3_SNAP_FIT_RAW]
    CARD2 = {'ratio': 0.05, 'tiers': ('10s',)}            # CARD 2 PER FRAME in the chain (clv15 1279bd4, Gregg 2026-11-04 "Approved."):
                                                          # a Stokes V detection of these tiers whose own band's Stokes I Master flux
                                                          # under it exceeds |V| / ratio is removed after the per-frame fit, before the
                                                          # tie and the 3-D gate (card2_removed.csv, record stage 'card2', summary
                                                          # card2); CARD2_RATIO, CARD2_TIERS
    # THE RESTORE-ONLY 3-D GATE (clv15 b8d1989 + bf7dce8; exopipe_ops fa90670; Gregg 2026-11-04 "Everything as you recommend.",
    # R-GREGG-20261104-EVERYTHING-AS-RECOMMENDED, for the re-chain wave of the 36 batches): a run whose approval marker holds
    # <RESTORE_MARKER_KEY>=<table> passes --curve-constants-restore <table> to EVERY chain call (prefit lists, the tie items, the
    # chain); the chain removes at the 3-D gate only what both tables' passes remove and tags each detection the installed pass
    # removes and the run keeps with RESTORED_BY (record v5 restored_by; every served detections.csv). A named table that is missing
    # or empty refuses (P-G21); without the line the chain is unchanged (production's default: no restore table)
    RESTORE_MARKER_KEY = 'CURVE_CONSTANTS_RESTORE'        # the marker line's key; snapshot_rechain_batch.sh (fa90670) [step]
    REPLACES_SCHEDULES = ('/lustre/gh/main/exopipe_ops/snapshot_rechain_wave_restore_20261104_schedule.csv',)   # WHICH RUN A NEW
                                                          # RUN REPLACES, for the wave's per-batch test (stage wavediff): a row whose
                                                          # 'new' is the run names the replaced run in 'run' (under
                                                          # paths.SNAPSHOT_REVIEW_ROOT); production's wave schedule (8ff3fc8, the
                                                          # mapping its view driver tests with); --snap-replaces RUN overrides; a
                                                          # 'run' of none = a first version (production 9cfcca4) [step]
    RESTORE_WAVE_REMADE_ROOTS = ('/lustre/pipeline/exopipe/phase3/Run_SNAP_FRAMETIME_QUARANTINE_20261007',)   # the wave test's
                                                          # RECORDED RE-RUNS: <root>/<cell>/<UTC stamp>/MANIFEST.csv lists the
                                                          # candidate tables a re-run replaced (a previously served detection from
                                                          # one replaced between the two records is 'reprocessed', not absent);
                                                          # production snapshot_restore_wave_diff.py REMADE_ROOTS (236ce9e); in
                                                          # v2 the re-runs production's ship script made before cutover (they
                                                          # have no v2 record) [step]
    RESTORE_WAVE_RECORDS_ROOTS = None                     # where the wave test reads v2's RECORDED RE-RUNS: the run records of
                                                          # `exopipe3 archive supersede` under <root>/_records/archive/ (each names
                                                          # its quarantine root, cell and quarantine directory); None = the archive
                                                          # step's default records root, archive.RECORDS_ROOT; () = none read [step]
    RESTORED_BY = 'restore-only 3-D gate 20261104'        # the tag; RESTORED_BY
    RESTORE_TOL_BEAMS = 1e-6                              # beams a restore radius may exceed the installed one (else the chain refuses); RESTORE_TOL_BEAMS
    # ---- run content test (snapshot_rechain_content_test.py R1-R7 operating points)
    TEST_GATE3D_PCT = 95.0                                # snapshot_rechain_content_test.py:71
    TEST_MEMBER_ORDER = 'time, subband, Stokes'           # snapshot_rechain_content_test.py:71 (Gregg 2026-10-07 item 23)
    TEST_GHOST_LEAK_DEG = 1.0                             # snapshot_rechain_content_test.py LEAK_DEG (R3, exopipe_ops 56810b9): a removed
                                                          # ghost leaks when a served row of its cand_id lies within this of its position
    # ---- added by catalog-tiers (values = snapshot_rechain_batch.sh's own; each a [step] key)
    NODE_FAST_ROOT = '/fast/gh/main/phase3'               # NODE_FAST = <root>/rechain_<NAME> on every node (tie outputs, fit shards); snapshot_rechain_batch.sh:58
    APPROVAL_MARKER = '/lustre/gh/main/exopipe_ops/snapshot_rechain_{name}.APPROVED'   # production approval marker (read only; --snap-approval-marker); snapshot_rechain_batch.sh:53
    CODE_SHA256 = '/lustre/gh/main/exopipe_ops/snapshot_rechain_{name}.code_sha256'    # tested-code fingerprint (P-G3, window form); snapshot_rechain_batch.sh:53, :75-76
    # ---- per-hour catalog of the tier (`catalog --tier snapshot --incremental`, lib/catalog/incremental_snapshot.py). Phase
    # 'cell' = the per-cell pre-chain stage of ruling 2026-09-18 (ops/snapshot_cell_prestage.sh): the prefit loop
    # (PREFIT_MAX_ITER, FIT_PROCS_RESERVE above) and the tie pass (TIE_SHARDS above) into BATCH_DIR's fits/, tiecache/, cells/.
    # Phase 'associate' refuses (SI-G9): no ruled per-hour design for the cross-cell association and the combined view.
    INC_PHASES_DEFAULT = ('cell', 'associate')            # --inc-phase default; the associate phase refuses every hour, so the
                                                          # per-hour chain item stops at this step and is never complete [step]
    INC_CHAIN_TIMEOUT_H = 36                              # h for the tie pass; snapshot_cell_prestage.sh:62 PRESTAGE_TIMEOUT 36h [step]
    INC_PREFIT_TIMEOUT_H = 6                              # h per prefit-list pass; snapshot_cell_prefit.sh:153 PREFIT_TIMEOUT 6h [step]
    INC_FORCED_STATE_DIR = '/lustre/gh/main/exopipe_ops/snapshot_forced_state'   # forced photometry stage 1 markers done/<cell>,
                                                          # failed/<cell>, claims/<cell> (read only; gate SI-G8); prestage.sh:55 FST,
                                                          # :61, :83; snapshot_cell_prefit.sh:74, :115-121 (Gregg 2026-10-04). It is
                                                          # NOT a generation's state: production's prestage reads this un-suffixed
                                                          # directory, the per-hour fleet's own (snapshot_forced_fleet.sh, its
                                                          # stage 1 default snapshot_forced/stage1); generation 5's is
                                                          # snapshot_forced_state_gen5, generation 6's snapshot_forced_state_gen6
                                                          # and _gen6_wb (gen6_forced_stages_DRAFT.sh:32). Unchanged at the gen6
                                                          # switch: production's gate did not change [step]
    INC_PREFIT_MAX_FAILS = 3                              # THE ATTEMPT CAP: a cell with this many lines in <out>/cells/<cell>/
                                                          # PREFIT_FAILS is parked (gate SI-G12); on the production root every failed
                                                          # attempt after the claim appends one line, none under a stop file;
                                                          # snapshot_cell_prefit.sh:25-28, :62-63, :71-72 (Gregg 2026-10-10 'Go on all
                                                          # 3' item 2, IMPLEMENTED-SNAP-PREFIT-ATTEMPT-CAP-11-CELLS-PARKED-20261010) [step]
    INC_STOP_FILES = ('PREFIT_STOP', 'PREFIT_STOP_{node}')   # under --out: present = stop before a cell and between fit shards
                                                          # (gate SI-G13); snapshot_cell_prefit.sh:24, :68, :136 (not prestage.sh's
                                                          # retired STOP_<node>) [step]
    INC_FIT_SHARD_REQUESTS = 2000                         # fit-grouped shards: one per this many requests, at most groups / (
    INC_FIT_TASKS_PER_WORKER = 3                          # TASKS_PER_WORKER x workers); snapshot_cell_prefit.sh:124-134 [step]
    INC_FIT_GB_PER_WORKER = 3                             # GB per fit worker and GB kept free: workers = (core.nodemem
    INC_FIT_MEM_MARGIN_GB = 120                           # .cgroup_available_gb, prefit.sh's reading (MemAvailable only when no
                                                          # cgroup limit is read; incremental_snapshot.fit_memory_gb says why
                                                          # not nodemem's min) - MARGIN) // GB_PER_WORKER, at most the free cores
                                                          # less FIT_PROCS_RESERVE; fewer than 2 refuses SI-G15 at once (prefit.sh:122-123
                                                          # waits up to 6 h, then runs 2); snapshot_cell_prefit.sh:20-21, :40-55 [step]
    INC_FIT_NICE = 19                                     # niceness of the fit workers (spare capacity); snapshot_cell_prefit.sh:20, :32 [step]
    INC_HOLD_LISTS = ('/lustre/gh/main/exopipe_ops/snapshot_rechain_b2_cells.txt',
                      '/lustre/gh/main/exopipe_ops/snapshot_batch/prefit_hold_cells.txt')   # cells no per-cell stage takes
                                                          # (with BATCH_DIR/rechain_active/*.cells; gate SI-G4);
                                                          # snapshot_cell_prefit.sh:36 PREFIT_PROTECT default, :77, :112 [step]
    INC_FRAMETIME_CLAIMS = '/lustre/gh/main/exopipe_ops/snapshot_frametime_claims'   # a claim <cell>/ without 'done' holds the
                                                          # cell (frame-time catch-up running; gate SI-G4); snapshot_cell_prefit.sh:81 [step]
    INC_CURVE_CONSTANTS_RESTORE = '/lustre/gh/main/clv15/snapshot_curve_constants_restore_only_linear_20261104.json'   # THE
                                                          # RESTORE-ONLY 3-D GATE table passed to every chain call (as the batch
                                                          # Ctx passes the approval marker's CURVE_CONSTANTS_RESTORE): the table
                                                          # all 70 markers since the 2026-11-04 wave name; None = no table;
                                                          # missing or empty refuses (gate SI-G11, as P-G21) [step]
    INC_STORE_REPAIR_ROUNDS = 2                           # store repair rounds before the prefit loop; snapshot_cell_prefit.sh:144 [step]
    INC_OWNERLESS_CLAIM_STALE_S = 600                     # s: a claim directory without its owner file older than this is stale
                                                          # (its writer died between mkdir and the owner write) and is released [step]
    RULED = {'STORE_FLOOR': 'R-SNAP-STORE-FLOOR-8-SIGMA',          # 8 -> 7 by Gregg 2026-09-22 "Use floor 7" (no own ledger row found)
             'SINGLETON_FLOOR': 'R-SNAP-SINGLETON-FLOOR-10-SIGMA',
             'GHOST_DATES': 'RULINGS-GREGG-20261007-STATUS-ANSWERS',
             'NEG_LOBE': 'RATIFIED-NEG-LOBE-RATIO-0-25-AND-STRUCTURE-GATE-K-10-AND-ENV-OVERRIDES-REMOVED',
             'STRUCT': 'RATIFIED-NEG-LOBE-RATIO-0-25-AND-STRUCTURE-GATE-K-10-AND-ENV-OVERRIDES-REMOVED',
             'PREFIT_MAX_ITER': 'RULINGS-GREGG-20261007-STATUS-ANSWERS',
             'EPHEM_DEG': 'RULINGS-GREGG-20261007-STATUS-ANSWERS',
             'GATE3D': 'RULINGS-GREGG-20261007-STATUS-ANSWERS',
             'CHECKSOURCES': 'R-SNAP-CHECKSOURCE-GATE-LPT-AND-PULSAR-IMPLEMENTED',
             'REJECT_UNCONSTRAINED_FIT': 'RATIFIED-AND-IMPLEMENTED-EVERY-UNCONSTRAINED-FRAME-REMOVED-SNAPSHOT-TIER',
             'CARD2': 'R-GREGG-20261104-CARD2-PER-FRAME-SNAPSHOT-10S-APPROVED',
             'RESTORED_BY': 'R-GREGG-20261104-EVERYTHING-AS-RECOMMENDED'}


# =====================================================================================================================
# unit catalog-grouping (NEW, refactor item F, 2026-11-02): source grouping design B (lib/catalog/grouping.py,
# lib/catalog/grouping_inputs.py), the ONE grouping of every detection of a tier and Stokes that runs before the fork and
# before every multiplicity-dependent gate.
#
# Ruling: Gregg 2026-10-26, R-GREGG-20261026-GROUPING-DESIGN-B-APPROVED-IDENTITY-097-MULTIPLES-085-DEEPV-IDENTITY-ONLY-PREVIEW-
# THEN-REFACTOR ("All three grouping decisions are recommended according to your recommendations."): design B for the
# 10-minute and deep tiers, both Stokes; identities at P >= 0.97 with the 4-sigma cap everywhere; a nested, merge-only
# multiples level at P >= 0.85 for 10-minute I and V and deep I; deep V at the identity level only until the acceptance of
# 3+ groups is calibrated on scrambled skies. Gregg 2026-10-27 (R-GREGG-20261027-HUB-BOTH-LISTENERS-MULTIPLES-CHAIN-FORCED-
# EVERY-TIER): "Which ever approach is taken (e.g. dropping <7-sigma is fine), let's be consistent" - ONE multiples-chain
# rule on every tier (this section's multiples level).
# Source of every value: the research code of that ruling, /lustre/gh/main/phase3/refactor_analysis/grouping_20261026
# ('B' = agent_B/group_B.py round 4, md5 c0b652978ed7b7427946062858e4e8ad; 'geom' = geom.py; 'H' = harness.py v2b;
# 'HD' = harness_deep.py), file:line. The error-model constants were MEASURED there (FINDINGS_20261026.md items 1-13) and the
# operating points RULED, so every key of the section is RULED: a production run changes one only with a ruling.
# [step] every key is read by lib/catalog/grouping*.py at call time (no in-place module holds a copy).
# =====================================================================================================================

_GROUPING_RULING = 'R-GREGG-20261026-GROUPING-DESIGN-B-APPROVED-IDENTITY-097-MULTIPLES-085-DEEPV-IDENTITY-ONLY-PREVIEW-THEN-REFACTOR'


class catalog_grouping(_Section):
    """source grouping design B: identities, the nested multiples level, stable identity IDs (lib/catalog/grouping.py); where
    the catalog step groups and how the multiplicity gates read it (lib/catalog/grouping_stage.py, item F.3)."""
    # ---- the catalog step's wiring (item F.3, 2026-11-03; lib/catalog/grouping_stage.py). WAVE2 GROUPING: production's values
    #      are in parity/production_20261013.cfg, so a parity run reproduces production; the two keys must agree (refused)
    GROUPING = 'design-b'                                 # 'design-b' (RULED 10-26): the catalog step groups every detection of a tier and
                                                          # Stokes ONCE, before every multiplicity-dependent gate - deep: stage 'group'
                                                          # after the selection, on the fitted conformant catalogue; 10-minute: `catalog
                                                          # --tier sublst --stages group --group-omission O` on the LST runs' detections
                                                          # left after the deep omission O (S-G28), read by every LST's build. The builder then forms its sources from the grouping's
                                                          # identities (one row per (identity, band); source_id = the identity's display
                                                          # name; lib/catalog/wraps/builder_grouping.py). 'production' = production's
                                                          # grouping: the builder's per-band association (build_source_catalogs_v3.py
                                                          # assoc_groups) + its cross-band identity merge, per LST on the 10-minute tier
                                                          # and joined across LSTs by J-name string (sublst_cumulative.py) - the parity file
    MULTIPLES_RULE = 'one-rule'                           # 'one-rule' (RULED 10-27 with the 10-26 design): ONE multiples rule on every
                                                          # tier - a detection is a MULTIPLE when its multiples-level group holds
                                                          # MULTIPLE_MIN windows (10-minute) / cells (deep); its members skip the three
                                                          # multiplicity gates of the builder (the sigma-stack singleton gate, the 7-8
                                                          # sigma size gate of unpromoted singles, the 7-sigma floor of unpromoted
                                                          # sources), singles keep every gate; production's deep multiples fork
                                                          # (multiples_fork.py: a second chain; the Stokes I 5-7 sigma members)
                                                          # is not run ("e.g. dropping <7-sigma is fine"); its bright-source tables
                                                          # stay in force on the deep tier (MULTIPLES_TABLES). 'production' = production's
                                                          # two chains: the 10-minute builder's inline exemption (a band's source with
                                                          # detections in two or more (LST, date) frames skips the sigma-stack gate) and
                                                          # the deep fork - the parity file
    MULTIPLES_TABLES = ('deep',)                          # RULED: the tiers whose multiples are judged by their own bright-source tables
                                                          # (parent_curve_tables.json 'deep_<S>-multi_<band>[_el..]', installed 2026-10-08;
                                                          # Gregg 2026-09-06, 2026-10-08 and 2026-12-25: "I don't want them overturned
                                                          # without clear well defined rationale"; withdraws, for the deep tier,
                                                          # R-REFACTOR-20261104-NO-MULTIPLES-TABLES-ANY-TIER). A detection that only the
                                                          # singles' table removes stays in the catalog when its group (the grouping's
                                                          # multiples level) holds MULTIPLE_MIN (LST, night) cells in its own band and the multiples'
                                                          # table of its band, Stokes and elevation band keeps it; a detection the
                                                          # singles' table keeps stays (stage 'multiples', lib/catalog/multiples_tables.py;
                                                          # read under MULTIPLES_RULE 'one-rule' only). A night pass finds the other cell only
                                                          # among detections that a catalog holds; a pair that the singles' table removed on
                                                          # both nights waits for the next all-nights pass (the night's log counts them). The 10-minute tier never had such
                                                          # tables. () = no multiples tables
    REPEAT_RUNGS = 'multiples-level'                      # DECIDED by the refactor chat under Gregg's 2026-10-16 delegation
                                                          # (R-REFACTOR-20261104-REPEAT-RUNGS-MULTIPLES-LEVEL; R-GREGG-20261016-REFACTOR-
                                                          # DECIDES-BY-GOALS): under the one rule, the builder's REPEAT promotion rungs
                                                          # (RPT, REP, XREP: a source row's own n_det >= 2 repeats) promote only a member of
                                                          # a multiple - two detections in one image are not a repeat (the 10-26 decision
                                                          # page: "The multiples level decides which detections count as repeats and skip
                                                          # the singles gates"); a single-window identity keeps the other rungs
                                                          # (E:<sample>, PRIORITY, MB). What it decides is small: a design-B row is
                                                          # (identity, band), so a repeat rung of a single needs two detections of one band
                                                          # in one window - one image; on today's data at most 2 deep V and 32 10-minute V
                                                          # detections (the 11-04 review's a1_repeat_rungs). 'production' = the rungs as the
                                                          # builder computes them on its own sources (not a parity line: under
                                                          # MULTIPLES_RULE 'production' the builder runs unpatched)
    BUILDER_SHA1 = ('de1fa48aec620c310c14d3b740692bba98ed5e35',   # the frozen 10-minute trees 2026-10-13..10-18 (25)
                    '537f779ba70f58d2c1dcf4bec47371a17bae207b',   # 2026-10-19..10-25 (51; the per-detection record, ops 6c58469)
                    '2a12c39a57ff3df502021e4ddcfdac26c801ef02',   # 03h / 05h 2026-10-13 (3)
                    '6e61376611f124ca4183d416d2ce4de378a3771c',   # 05h / 06h / 14h 2026-10-12..13 (3)
                    'ab052310e2eafb0d5c13af7bd94beafd289a3064',   # 09h..19h 2026-10-12 (14)
                    '44d2763087cdde27c5286d33dfcb0f25d18427af',   # exopipe_ops 0d7861e (RA across 0h; 18h / 21h 11-02 trees)
                    '430f83b317080ab5f4b74d8c0785826433a895ab')   # live exopipe_ops 9e25883 (2026-11-14: sample densities' loop)
                                                          # the builders (build_source_catalogs_v3.py) the grouping runner's patches were
                                                          # written and checked for, as PATH-NORMALIZED sha1s (a frozen tree's own root
                                                          # replaced by /lustre/gh/main, its rewrites undone): any other builder REFUSES
                                                          # until lib/catalog/wraps/builder_grouping.py is re-ported (review 2026-11-04 F7:
                                                          # a new multiplicity-dependent decision elsewhere would run unpatched)
    FROZEN_BUILDER_SHA1 = ('44d2763087cdde27c5286d33dfcb0f25d18427af',    # exopipe_ops 0d7861e, and the live 9e25883 (the
                           '430f83b317080ab5f4b74d8c0785826433a895ab')    # same quantities; diff read 2026-11-14): the builders whose
                                                          # population-wide quantities were listed line by line for the per-hour delta
                                                          # build of the 10-minute catalog (the runner's FROZEN_PATCHES; Gregg 2026-11-13
                                                          # "Approved." on its form, R-GREGG-20261113-SPEEDUP-CHECKIN-TEN-ANSWERS answer 3).
                                                          # A run with frozen statistics (EXOPIPE3_FROZEN_MODE record / delta /
                                                          # passthrough) of any other builder REFUSES: a quantity added to the builder
                                                          # since would be computed over a delta's partial population unnoticed
    SUBLST_DIR = '{transients_root}/grouping_sublst'      # the 10-minute tier's grouping (products + the persistent state): written by
                                                          # `catalog --tier sublst --stages group`, read by every LST's build stage and the
                                                          # cumulative build ({transients_root} = paths.TRANSIENTS_ROOT; --out of the stage
                                                          # or --sublst-grouping DIR elsewhere)
    STATE_SUBDIR = '_grouping_state'                      # deep: the persistent grouping state under the run directory (never moved
                                                          # aside by a pass: stable IDs are carried from pass to pass)
    # ---- operating points (ruled 2026-10-26)
    P_IDENTITY = 0.97                                     # posterior an assignment / merge needs at the identity level; B:506, :611
    U_CAP = 4.0                                           # sigma, uniform Mahalanobis cap against the leave-one-out mean (both levels); B:506
    SAME_WINDOW_AFTER = (('10min', 'I'), ('deep', 'I'))   # RULED 2026-12-25 (Gregg: "yes to all"): the (tier, Stokes) pairs whose multiples
                                                          # level ends with the same-window step; () = the design of 2026-10-26 alone.
                                                          # After that level has ended, two of its groups that hold one window may join by
                                                          # the same test (P_MULTIPLES, U_CAP), unless they hold two detections of one
                                                          # image more than half a beam apart (lib/catalog/grouping.py, THE SAME-WINDOW
                                                          # STEP). A change needs a regroup: an incremental run REFUSES a state made with
                                                          # another setting
    P_MULTIPLES = {('10min', 'I'): 0.85, ('10min', 'V'): 0.85, ('deep', 'I'): 0.85,
                   ('deep', 'V'): None}                   # merge-only multiples level per (tier, Stokes); None = identity level only
                                                          # (deep V until the 3+ group acceptance is calibrated on scrambled skies); B:619
    MULTIPLE_MIN = {'10min': ('windows', 2), 'deep': ('cells', 2)}   # a multiples-level group is a MULTIPLE with >= 2 distinct
                                                          # 10-minute windows (Gregg 2026-09-12 "two or more distinct frames") or, deep,
                                                          # >= 2 (LST hour, night) cells: two nights in any bands, or two LST hours of one
                                                          # night in the same band (Gregg 2026-12-25 "Accept"; his words of 2026-09-05:
                                                          # "multi-epoch just means multiple detections along the time axis - adjacent LST
                                                          # blocks or different nights and everything in between"). The bands of one cell are
                                                          # one image each of the same hour: they never count twice
    # ---- the known sources: a content test of the group stage (lib/catalog/known_source_windows.py; Gregg 2026-12-26: "Can't you use
    #      the known sources to get this right?"): in one window, all detections within KNOWN_SOURCE_ERRORS of a listed position
    #      are in one group. Read by the group stage only
    KNOWN_SOURCES = (                                     # (name, right ascension, declination in deg J2000, where the position is from)
        ('J0409+4640', 62.49690528, 46.67334974, 'clv15/LPTs.csv'),                        # long-period transient
        ('J2303+6523', 345.862083, 65.383111, 'radio position given by Gregg, fix ledger 2026-11-19'),   # long-period transient
        ('J0034-0534', 8.590976, -5.576867, 'ATNF'),      # ATNF: clv15/pulsars_atnf.csv, the pulsar catalog's current positions
        ('J0205+6449', 31.408010, 64.828148, 'ATNF'),
        ('J0218+4232', 34.526494, 42.538160, 'ATNF'),
        ('J0814+7429', 123.747917, 74.484917, 'ATNF'),
        ('J0953+0755', 148.288790, 7.926597, 'ATNF'),
        ('J1810+1744', 272.655353, 17.743717, 'ATNF'),
        ('J1816+4510', 274.149726, 45.176073, 'ATNF'),
        ('J1921+2153', 290.436729, 21.883958, 'ATNF'),
        ('J1939+2134', 294.910666, 21.583090, 'ATNF'),
        ('J1959+2048', 299.903208, 20.804201, 'ATNF'),
        ('J2215+5135', 333.886202, 51.593428, 'ATNF'),
        ('J0832+2919', 128.06998, 29.32065, 'own mean position, deep V'),        # sources Gregg labeled "real": the mean of
        ('J1904-0707', 286.20529, -7.12367, 'own mean position, deep I'),        # their own detections, 2026-12-26
        ('J2332+1952', 352.96319, 19.93574, 'own mean position, 10-minute V'))
    KNOWN_SOURCE_NEIGHBORS = {                            # deg J2000: the Master catalogs' sources above 20 Jy/beam that lie 3 to 30 arcmin
                                                          # from a listed source. A detection nearer to one of them, in its own errors,
                                                          # is not the listed source's: residuals of a neighbor must not stop an hour
        'J0218+4232': ((34.78658, 42.54905),),            # 48 Jy at 11.5 arcmin
        'J1816+4510': ((274.01215, 44.70978),),           # 21 Jy at 28.6 arcmin
        'J1939+2134': ((295.16792, 21.66699),),           # 204 Jy at 15.2 arcmin
        'J2303+6523': ((346.35199, 65.64447),)}           # 24 Jy at 19.9 arcmin
    KNOWN_SOURCE_ERRORS = 3.0                             # a detection's own position errors (as the grouping counts them: U_CAP's unit).
                                                          # On all nights (2026-12-26): 0 of 895 windows split at 3, 4 of 949 at 4
    KNOWN_SOURCE_ALL_NIGHTS = 200                         # (LST hour, night) pairs: a grouping of at least so many that is not a night's
                                                          # append must hold a window to test (445 to 455 pairs on 2026-12-26)
    # ---- the algorithm (design B round 4; measured constants)
    STAGE_A_PRIOR_N0 = 1.0                                # Laplace weight n_k + N0 of a component in stage A (one window); B:506 n0
    STAGE_A_RADIUS_DEG = 2.0                              # deg, same-window candidate radius (performance only); B:46 RNB_A
    STAGE_B_RADIUS_DEG = 1.5                              # deg, cross-window candidate radius (performance only); B:506 rnb
    STAGE_B_FLOOR_ARCSEC = 31.0                           # arcsec, error floor added in stage B (window-sources); B:506 floor
    PASSES = 3                                            # re-assignment + merge passes per stage; B:506
    HYSTERESIS = 2.0                                      # a unit moves only to a component this many times more likely; B:45 HYST
    PROFILE_CO = (0.767, 0.252, 0.618, 9.02)              # (t, s1, s2, nu) co-temporal offset profile (stage A), fitted on the CLEAN truth; B:41
    PROFILE_WS = (0.791, 0.756, 0.794, 4.189)             # (t, s1, s2, nu) window-source profile (stage B); B:42
    CHROMATIC_SIGMA_ARCSEC = 75.0                         # arcsec per unit of kappa = (NU0 / nu)^2, stage A (ionospheric refraction ~ nu^-2); B:43 SIGMA_R
    CHROMATIC_NU0_MHZ = 36.0                              # MHz; B:115
    WIDEBAND_NU_MHZ = {'Red': 32.0, 'Green': 50.0, 'Blue': 72.0, 'Full': 45.0}   # MHz, the chromatic term's frequency of a wideband image; B:44
    PROBES_PX = (50.0, -50.0, 80.0, -80.0)                # px along the frame x axis (signed: toward / away from the meridian) of the
                                                          # background probes (Gregg 2026-10-26 "specify offsets/shifts in pixels"); B:47
    PROBE_RADIUS_PX = {'window': 35.0, 'same_lst': 40.0, 'other_lst': 25.0}   # px probe disc radii: stage A same-window density (mean
                                                          # of the probes), stage B same-LST-hour (mean) and other-LST-hour (median) density; B:517, :181, :185
    PROBE_FLOOR_COUNT = 0.5                               # count per probe disc (density floor); B:118, :175
    SEED_PRIOR_CLASSES = ((1, 1), (2, 2), (3, 4), (5, 10 ** 6))   # band-count classes of the measured seed prior; B:202
    SEED_PRIOR_UMAX = 1.0                                 # pairs within u < this make the measured recurrence fraction; B:202
    SEED_PRIOR_NMIN = 100                                 # a class with fewer units pools into the class below; B:202
    SEED_PRIOR_PAIR_DEG = 0.5                             # deg, pair search radius of the seed-prior measurement; B:213
    SEED_PRIOR_R_CLIP = (0.002, 0.99)                     # the measured real fraction r is clipped to this range; B:237
    OUTLIER_TAIL = True                                   # the S/N-dependent outlier component in stage B (FINDINGS item 5); B:506 tail
    TAIL_SNR = (7.5, 9.0, 12.2, 20.0)                     # S/N bin centers of the measured excess beyond u = 3; B:52
    TAIL_BEYOND3 = (0.106, 0.071, 0.042, 0.028)           # its fractions (calib_excess_snr.py; upper bounds: leakage clouds); B:52
    TAIL_SCALE = 2.5                                      # the outlier component N(0, (TAIL_SCALE)^2 S); B:53 S_OUT
    TAIL_PROFILE_BEYOND3 = 0.0355                         # the window-source profile's own mass beyond u = 3; B:53 P_WS_3
    POOLED_PRIOR = True                                   # stage B evidence pooled across pair categories (the other members only); B:506 pooled
    GROUP_SEEDING = True                                  # round 4: seed groups of 3+ by a sequential odds product (both levels); B:506 groups
    GROUP_U_LINK = 3.0                                    # sigma, a group member's offset from the group mean while it grows; B:397
    GROUP_MAX_K = 64                                      # largest seeded group; B:397
    MERGE_RADIUS_DEG = 1.0                                # deg, candidate pairs of components for the merge test; B:461
    MULTIPLES_MAX_ROUNDS = 30                             # merge-only rounds of the multiples level (stops at the first round with no merge); B:619
    # ---- geometry and the error model (positions in the COMMON frame: astrom_frame.to_common_many, the 10-08 ruling item 4)
    FRAME_DEC_DEG = 37.2158492                            # deg, reference declination of every 10-minute and deep frame (header CRVAL2
                                                          # 37.2158491666667) and the latitude of the elevation term (as the research ran it;
                                                          # the site is 37.2398: 1.4 arcmin, negligible in the term); geom:24 LAT
    CDELT_DEG = {'Red': 0.0767, 'Green': 0.049, 'Blue': 0.037, 'Full': 0.037}   # deg per pixel by band class, 10-minute and deep frames
                                                          # (corrected 2026-10-26: 1508 / 2358 / 3122 px); subbands take their class from
                                                          # catalog.BAND_CLASS; geom:38-48
    ELEVATION_GAMMA = 1.0                                 # sigma along the local vertical = sigma / sin(el)^GAMMA (SIN foreshortening; FINDINGS 2); geom cov, H:167
    ELEVATION_FLOOR_DEG = 10.0                            # deg, the elevation used in the term is at least this; geom:84
    DEEP_STAT_SCALE = 1.6                                 # deep sigma = hypot(A x stat, K x pos_sys): A (night-to-night jitter, FINDINGS 10); HD:44 DEEP_A
    DEEP_SYS_SCALE = 0.0                                  # K: the deep table systematic is the scatter against the SKY, ~3x too large for
                                                          # night-to-night pairs (FINDINGS 10); HD:45 DEEP_K
    # (10-minute sigma = hypot(pos_stat_maj_arcsec, the window tie's per-case sys_arcmin x 60): the VALIDATED core, NOT
    #  sublst_pertie.sys_arcsec, which adds the window-position term and is 2.3x too large (FINDINGS 6); H:120-125)
    # ---- stable identity IDs (fixed at creation, never reused) and display names
    ID_FORMAT = '{level}{tier}{stokes}-{seq:07d}'         # e.g. GTI-0000001 (identity, 10-minute I), MDI-0000042 (multiples group, deep I)
    ID_LEVEL_CODE = {'identity': 'G', 'multiples': 'M'}
    ID_TIER_CODE = {'10min': 'T', 'deep': 'D'}
    # ---- which detection of a new run IS a detection of the state (the IDs follow it; the partition never depends on this).
    # Exact: the same cand_id with the same fingerprint (window key, band, catalog ra, dec, S/N at full precision). TOLERANCE (a
    # re-search re-measures, and may re-number, the same detection - coordinator 2026-11-02): the same window key and band, the
    # catalog positions within max(ID_MATCH_POS_ERR_FRACTION x the detections' own fitted position error (pos_stat_maj_arcsec,
    # the larger of the two measurements), ID_MATCH_POS_FWHM_FRACTION x the band's FWHM (the frame beam, the larger of the two)),
    # and the S/N of the same sign within a factor ID_MATCH_SNR_FACTOR. A detection with two or more candidates within
    # tolerance (or a state detection with two) matches none: an 'ambiguous' event. Not part of the ruled design: no ruling.
    ID_MATCH_TOLERANCE = True                             # False = exact fingerprints only
    ID_MATCH_POS_ERR_FRACTION = 0.5                       # x the fitted position error (arcsec)
    ID_MATCH_POS_FWHM_FRACTION = 0.05                     # x the band's FWHM (arcmin -> arcsec)
    ID_MATCH_SNR_FACTOR = 1.3                             # max |S/N| ratio, same sign
    RULED = {k: _GROUPING_RULING for k in (
        'P_IDENTITY', 'U_CAP', 'P_MULTIPLES', 'STAGE_A_PRIOR_N0', 'STAGE_A_RADIUS_DEG', 'STAGE_B_RADIUS_DEG', 'STAGE_B_FLOOR_ARCSEC',
        'PASSES', 'HYSTERESIS', 'PROFILE_CO', 'PROFILE_WS', 'CHROMATIC_SIGMA_ARCSEC', 'CHROMATIC_NU0_MHZ', 'WIDEBAND_NU_MHZ',
        'PROBES_PX', 'PROBE_RADIUS_PX', 'PROBE_FLOOR_COUNT', 'SEED_PRIOR_CLASSES', 'SEED_PRIOR_UMAX', 'SEED_PRIOR_NMIN',
        'SEED_PRIOR_PAIR_DEG', 'SEED_PRIOR_R_CLIP', 'OUTLIER_TAIL', 'TAIL_SNR', 'TAIL_BEYOND3', 'TAIL_SCALE', 'TAIL_PROFILE_BEYOND3',
        'POOLED_PRIOR', 'GROUP_SEEDING', 'GROUP_U_LINK', 'GROUP_MAX_K', 'MERGE_RADIUS_DEG', 'MULTIPLES_MAX_ROUNDS', 'FRAME_DEC_DEG',
        'CDELT_DEG', 'ELEVATION_GAMMA', 'ELEVATION_FLOOR_DEG', 'DEEP_STAT_SCALE', 'DEEP_SYS_SCALE')}
    RULED['MULTIPLE_MIN'] = ('R-GREGG-20261027-HUB-BOTH-LISTENERS-MULTIPLES-CHAIN-FORCED-EVERY-TIER', _GROUPING_RULING,
                             _THIRTEEN_ANSWERS)           # deep: the (LST, night) cell (its answer 1)
    RULED['SAME_WINDOW_AFTER'] = ('R-GREGG-20261225-YES-TO-ALL-AND-ASK-ABOUT-RULES-NOT-SOURCES-ONLY-LABELED-REAL-IS-ASKED',
                                  _GROUPING_RULING)       # "(4) different bands of the same 10-minute window join at P 0.85 / 4 errors
                                                          # after the approved grouping, Stokes I only, both tiers"
    RULED.update({k: 'RESULT-20261226-GROUPING-MEASURED-ON-THE-KNOWN-SOURCES' for k in (     # decided by the refactor chat on
        'KNOWN_SOURCES', 'KNOWN_SOURCE_NEIGHBORS', 'KNOWN_SOURCE_ERRORS', 'KNOWN_SOURCE_ALL_NIGHTS')})   # Gregg's question
    RULED['GROUPING'] = _GROUPING_RULING
    RULED['MULTIPLES_RULE'] = ('R-GREGG-20261027-HUB-BOTH-LISTENERS-MULTIPLES-CHAIN-FORCED-EVERY-TIER', _GROUPING_RULING)
    RULED['MULTIPLES_TABLES'] = ('R-FORKED-CHAIN-V1-ON-TODAYS-DATA-CUSTOM-MULTIPLES-TABLES',
                                 'R-MULTIPLES-FORK-INTO-PRODUCTION-PREAMBLE-APPROVED', _THIRTEEN_ANSWERS)   # its answer 2
    RULED['REPEAT_RUNGS'] = 'R-REFACTOR-20261104-REPEAT-RUNGS-MULTIPLES-LEVEL'       # the refactor chat, 2026-10-16 delegation
    PROTECTED_KEYS = ('STATE_SUBDIR',                     # where the stable IDs live: moving it would restart every ID
                      'BUILDER_SHA1',                     # a pin: changes only by a commit, with the patches re-checked
                      'FROZEN_BUILDER_SHA1')              # a pin: changes only with the builder's population-wide quantities re-read


# =====================================================================================================================
# unit deep-omission (item Q, 2026-11-02): the deep omission of the short tiers (lib/catalog/deep_omission.py).
# Gregg 2026-10-24 ~20:30 UTC, verbatim: "Omission from the deep transient search is sufficient for omission from the
# 10s/1-min/10-min search, assessed on a per hour, per band basis" (R-GREGG-20261024-DEEP-OMISSION-APPLIES-TO-SHORT-TIERS-WITH-
# FRAME-EXCEPTION); the design "All approved. Release." ~23:45 UTC (R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-
# HOLD-RELEASED). Production: exopipe_ops sublst_deep_omission.py (c6d2c9e, 0d4f1a9), snapshot_deep_omission.py (37546f6); each
# key names its production line. [step] every key is read by the ported stage (no in-place module holds a copy, except the
# 10-minute drop, which reads only the decision table this stage writes).
# =====================================================================================================================

_OMISSION_RULING = 'R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-HOLD-RELEASED'


class catalog_omission(_Section):
    """deep omission for the 10-s, 1-minute and 10-minute tiers: decisions per (LST, band, night, Stokes[, tier]) from the deep
    search's refusal record and the tier's own data, and the drop of the omitted detections (lib/catalog/deep_omission.py)."""
    # ---- the deep search's record (read only)
    REFUSALS = '/data07/gh/phase3/transients/Run_P3S5/refusals'   # the merged refusal record of the deep run,
                                                          # one file per cell and gate, each cell's rows under
                                                          # its newest tag (exopipe_ops p3s3_merge.py, 10-30);
                                                          # read through the run's POINTER path (paths.
                                                          # TRANSIENTS_ROOT/Run_P3S5: the served version once
                                                          # the run is versioned - serve --stages convert moves
                                                          # the real directory /fast/gh/main/phase3/Run_P3S5 to
                                                          # its work directory, versions._to_work); production's
                                                          # sublst_deep_omission.py:28 names the real directory
    PROPAGATE = ('nightimage', 'epochgate', 'sanity', 'sanity_I', 'sanity_V', 'searchtier', 'beam')   # the gates that propagate;
                                                          # NOT stale_input, extraction (the deep's own processing failures, Gregg
                                                          # 'Agreed'); sublst_deep_omission.py:32
    # ---- the exception test (one rule for every gate, each in its own Stokes scope: searchtier by its Stokes column, sanity_I
    #      -> I, sanity_V -> V, the others both)
    SIGMA = 5.0                                           # a night passes at <= median + SIGMA x 1.4826 MAD of the cell's nights (noise)
                                                          # and of their served rates (rate); sublst_deep_omission.py:35
    # RULED 2026-11-04, VALUES UNCHANGED (R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS: Gregg delegated - "Fine, again, Im
    # missing some context and will have to rely on you to make the correct informed choice based on my high level goals and
    # priorities." - and the refactor chat decided): the rate floor stays (a low rate never keeps a night omitted: to stay omitted
    # a night must exceed the median by more than five detections) and the ABSENT propagation stays (ABSENT = the tier admitted
    # no data of that subband that night, so its own QA cannot clear it; R-GREGG 10-23 requires every wideband member admitted).
    # Until then production's values pending Gregg (clv15 fix_ledger IMPLEMENTED-DEEP-OMISSION-DROP-IN-THE-10-MINUTE-CUMULATIVE-
    # 20261025 "FOR GREGG", Q review F3). An override needs --ruling-for or a non-production --out (RULED, not PROTECTED).
    RATE_FLOOR_PER_NIGHT = 1.0                            # detections: the rate spread is floored at this many detections per night
                                                          # (/ the median admitted rows or windows per night); ruled 2026-11-04 (above);
                                                          # 0.0 = the card's rule without a floor. sublst_deep_omission.py:167-171
                                                          # ("RATE FLOOR (2026-10-25, for review)"), snapshot_deep_omission.py:129
    WIDEBAND_MEMBER_VERDICTS = ('OMIT', 'ABSENT')         # the verdicts of a deep-refused member subband night that also omit that
                                                          # night's detections of its band group (the subband a member of the group's
                                                          # wideband frames / windows; per image since dde1760); ruled 2026-11-04
                                                          # (above): ABSENT (the tier searched no data of the subband that night)
                                                          # propagates too; ('OMIT',) = only a subband the tier's own test omitted.
                                                          # sublst_deep_omission.py:198, snapshot_deep_omission.py:142
    WIDEBAND_EXCEPT = ('18MHz',)                          # subbands whose omission never omits their band group's detections (the
                                                          # 18 MHz carve-out); sublst_deep_omission.py:198, snapshot_deep_omission.py:110
    # (the band groups are instrument.SUBBAND_BANDS = sublst_deep_omission.py:33 GROUPS; drift-tested)
    # ---- the 10-s and 1-minute tiers (the snapshot search's records under paths.SNAPSHOT_FLEET_OUT/<LST>_<night>/)
    SNAPSHOT_TIERS = ('10s', '1min')                      # snapshot_deep_omission.py:29
    SNAPSHOT_NOISE = {'10s': 'noise_{band}_{stokes}_median.csv', '1min': 'noise_{band}_{stokes}_median_1min.csv'}   # the
                                                          # search's noise table (admitted rows, global_rms_jyb); snapshot_deep_omission.py:48
    SNAPSHOT_MEMBERS = 'wideband_members_{stokes}.csv'    # the cell's wideband frames' member subbands and their ts / date_obs (the
                                                          # per-image application, dde1760); snapshot_deep_omission.py:80
    SNAPSHOT_ADMISSION = 'admission_{band}.csv'           # the cell's per-subband admission table (joint over Stokes): a cell without
                                                          # a member table takes a subband it admitted frames of to be in every image of
                                                          # its group that night (fail closed); snapshot_deep_omission.py:95 (dde1760)
    # ---- CARD 2 PER FRAME in the 10-s tier (Gregg 2026-11-04 "Approved.", R-GREGG-20261104-CARD2-PER-FRAME-SNAPSHOT-10S-APPROVED):
    #      applied by the combined view from each batch's card2_vleak.csv (the batches predate the chain's own Card 2, clv15 1279bd4)
    SNAPSHOT_CARD2 = 'card2_vleak.csv'                    # the batch run's Card 2 back-fill (phase3_snapshot_card2.py); snapshot_rejudge.py:46
    CARD2_RATIO = 0.05                                    # |V| / (Stokes I Master flux under it) at or below this is removed (I > 20 x |V|);
                                                          # snapshot_rejudge.py:36 = clv15 phase3_snapshot_chain.CARD2_RATIO
    # ---- RE-JUDGING (Gregg 2026-11-04, R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS): every batch's served sources re-judged per
    #      tier on the detections they keep (lib/catalog/rejudge.py, one child per batch; snapshot_rejudge.py)
    REJUDGE_PYTHON = 'py36'                               # site PYTHON key of the re-judging child (production's view builder runs it)
    REJUDGE_PROCS = 6                                     # re-judging children at a time (production SNAPCOMB_REJUDGE_PROCS 8 in fork workers
                                                          # on lwacalim07's disk; the Lustre rule: at most 6 readers) [step]
    REJUDGE_TIMEOUT_S = 86400                             # s, one batch's re-judging (production: no limit) [step]
    # the catalogs of the catalog route: each run's OWN record (lib/catalog/run_samples.py, cutover row 70), never a directory
    # set here - production's samples_dir default "/lustre/gh/main/clv15" + its per-run map SNAPCOMB_REJUDGE_SAMPLES (352ef13)
    TENMIN_REJUDGE_APPROVED = '/lustre/gh/main/exopipe_ops/sublst_rejudge_APPROVED'   # Gregg's go on the 10-minute re-judging count:
                                                          # a 10-minute stage whose re-judging removes a source refuses without it
                                                          # (sublst_deep_omission_drop.py:52, exopipe_ops 35aad1a; written 2026-11-04T15:30Z)
    # ---- the 10-minute tier (paths.SUBLST_ROOT; the arm catalog_sublst.ARM, its tree catalog_sublst.ARM_TREES and search dir
    #      catalog_sublst.SEARCH_DIR)
    TENMIN_RUN = 'Run_SLST{hh}{arm}'                      # the published per-LST run under paths.TRANSIENTS_ROOT: served counts from its
                                                          # master_catalog.csv; sublst_deep_omission.py:88, :126
    TENMIN_FRAME_RMS = '/data07/gh/phase3/transients/Run_SLSTB/page_context_frames.csv'   # path,size,mtime,rms of the searched
                                                          # windows (the stack noise gate's own quantity), used while size and mtime
                                                          # match, else recomputed (page_context_tenmin.central_rms_file, in place);
                                                          # sublst_deep_omission.py:30
    TENMIN_RMS_CACHE_SEED = '/data07/gh/phase3/transients/deep_omission/cache'   # production's window-rms cache, READ ONLY as a seed
                                                          # (an entry is used only while its window's size and mtime match); the
                                                          # stage writes its own cache under its output; sublst_cumulative.sh:42-44
    READ_WORKERS = 6                                      # threads reading the served product and listing its page directories
                                                          # (the review host's disk; the Lustre rule: at most 6 readers)
    TENMIN_STAT_THREADS = 6                               # threads reading the STATUS (size, mtime) of the 10-minute table's
                                                          # windows (TenminRecords.stats; no file content is read - a window's value
                                                          # is still measured one at a time): speed only, 1 = one after another as
                                                          # production; 6: the Lustre rule (at most 6 workers on Lustre)
    # ---- gates
    ABSENT_WITH_SERVED = 'refuse'                         # a deep-refused (night, band, Stokes, tier) the tier has no record of
                                                          # (verdict ABSENT) while the served product holds detections of it: the
                                                          # exception test cannot be evaluated. 'refuse' (G6; the rule is never applied
                                                          # as 'nothing to drop') | 'production' (kept and counted, as production does;
                                                          # 0 on B4X+B6H). RULED R-REFACTOR-20261104-ABSENT-WITH-SERVED-REFUSE (the
                                                          # refactor chat under R-GREGG-20261016-REFACTOR-DECIDES-BY-GOALS, 2026-11-04):
                                                          # 'refuse' stands, a data-integrity guard - a served detection on a night the
                                                          # tier never searched is an inconsistency to investigate, never a silent keep
                                                          # or drop (0 of 1,083 ABSENT rows of the 10-minute table, 0 of 798 keys of the
                                                          # 11-02 view); production's 'production' stays in the parity file (parity/
                                                          # production_20261013.cfg; the code sites are marked WAVE2 G6)
    PROTECTED_KEYS = ('PROPAGATE', 'SIGMA', 'WIDEBAND_EXCEPT', 'SNAPSHOT_TIERS', 'SNAPSHOT_NOISE', 'SNAPSHOT_MEMBERS',
                      'SNAPSHOT_ADMISSION', 'SNAPSHOT_CARD2', 'CARD2_RATIO', 'TENMIN_RUN')                       # the ruled rule and the production layout it reads (mirrors, drift-tested);
                                                          # NOT RATE_FLOOR_PER_NIGHT / WIDEBAND_MEMBER_VERDICTS (ruled 2026-11-04 by
                                                          # delegation: RULED, so an override needs --ruling-for or a scratch --out)
    RULED = {'PROPAGATE': _OMISSION_RULING, 'SIGMA': _OMISSION_RULING,
             'WIDEBAND_EXCEPT': (_OMISSION_RULING, 'R-GREGG-20261017-18MHZ-CARVEOUT-MEANS-RED-FROM-4'),
             'CARD2_RATIO': 'R-GREGG-20261104-CARD2-PER-FRAME-SNAPSHOT-10S-APPROVED',
             'RATE_FLOOR_PER_NIGHT': 'R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS',
             'WIDEBAND_MEMBER_VERDICTS': 'R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS',
             'TENMIN_REJUDGE_APPROVED': 'R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS',
             'ABSENT_WITH_SERVED': 'R-REFACTOR-20261104-ABSENT-WITH-SERVED-REFUSE',
             'REFUSALS': ('R-GREGG-20261024-DEEP-OMISSION-APPLIES-TO-SHORT-TIERS-WITH-FRAME-EXCEPTION',
                          'R-GREGG-20261031-SNAPSHOT-RESEARCH-LC-DEEPOMIT-GPU-RELEASE')}   # REFUSALS: the deep record the rulings name;
                                                          # --omit-refusals is an override of it (--ruling-for or a non-production --out)
