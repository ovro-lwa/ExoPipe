"""Configuration of `exopipe3 photometry` - every tunable of the command, one section per stage or tier.

Units folded here: photometry. A key in its section's PROTECTED_KEYS is locked
(a mirror of in-place code, a pinned input or a ruling-fixed value: it changes only by a commit); RULED names the
ledger ID of the ruling behind a key. Per run: --set SECTION.KEY=VALUE or --config FILE; `exopipe3 config --step photometry` lists the sections.
"""
import re

from exopipe.common import sun_limits as _sun_limits
from exopipe.phase3.config import Derived, _Section


def is_generation(v):
    """The ONE validator of a cutout generation tag (photometry_campaign.GENERATION_RE, e.g. 'gen6'): returns ``v``, else
    ValueError. VALIDATE of photometry.GENERATIONS (each entry) and forced_snapshot.GENERATION (at config load and on every
    override); campaign.generation, tier_snapshot.generation_roots and steps_common.planets_roots call it too."""
    rx = photometry_campaign.GENERATION_RE
    if not isinstance(v, str) or not re.match(rx, v):
        raise ValueError('%r does not name a generation (photometry_campaign.GENERATION_RE %s)' % (v, rx))
    return v


# =====================================================================================================================
# unit photometry (was exopipe/phase3/_cfgdraft_photometry.py)
# Configuration of `exopipe3 photometry`. Spec: exopipe_ops/refactor_20261012/plan/specs/photometry.md section 3,
# with the refactor chat's decisions (_CROSSCHECK.md top, 2026-10-13 ~04:30 UTC): photometry owns the deep target photometry
# (frames, stage, measure, evaluate - forced keeps catflux, the deep panels and the snapshot event panels); interpreters are the
# site PYTHON keys 'default' (deep engines) and 'py36' (snapshot engines); shared roots come from config.paths.
#
# Every value: unit in the name or comment, the ruling (ledger ID, clv15/fix_ledger.csv) where one set it, and the production
# file:line it describes (exopipe_ops / clv15 HEAD of 2026-10-13). During the window the engines run IN PLACE
# (core/legacy.run): a value marked MIRROR is a literal of the in-place engine, read here only by the step's gates and content
# tests; the engine keeps its own copy. MIRROR keys and pinned inputs are in PROTECTED_KEYS, so no --set/--config can change
# them (an override would change nothing in the products); tests/test_photometry.py compares each MIRROR value with the
# engine's literal. At absorption the engine reads config and the protection of its MIRROR keys is lifted.
#
# Shared values are referenced, not copied: paths.CLV15_ROOT (sample lists), paths.COADD_SB_ROOT (deep cell roots, the parent
# check's P3_COADD_ROOT), paths.TRANSIENTS_ROOT (searched deep runs), paths.SNAPSHOT_FLEET_OUT (snapshot search outputs: noise
# medians, runinfo), paths.SNAPSHOT_CUBES_ROOT (the consolidated flow cubes the 10-s cutouts are cut from);
# catalog_snapshot.MASTER_CATALOGS and CURVE_CONSTANTS (zone screen); fitting.* (radio positions).
# =====================================================================================================================

class photometry(_Section):
    """exopipe3 photometry - photometry of the input samples at their catalogue positions (deep, snapshot; sub-LST: the 10-minute
    tier cutouts and their forced measurement only): samples, bands, stages, the served generation's roots, output roots, in-place
    engines and their process environments."""
    # ---- stages per tier, pipeline order (spec 1). Per hour (DESIGN 12.1, --epochs) the deep tier measures the epoch and the
    #      evaluation is a campaign step over a whole measurement (DESIGN 12.2 'photometry campaigns').
    #      cutouts (CUTOVER_READINESS 'PHOTOMETRY CUTOUTS REGENERATED FROM THE FLOW CUBES' and 'EVERY TIER', Gregg 2026-10-25 ~02:15 UTC
    #      "I want the photometry done for all tiers btw, including 1 hour (deep)"): snapshot = the 10-s cubes cut from the consolidated
    #      flow cubes by the search's own path (snapshot_cutout_regen_20261025.sh, snapshot_cutout_regen_wb_20261025.sh); deep and
    #      sub-LST = the tier cutouts of the searched residuals (photometry_tier_cutouts_20261025.py, tiers 'deep' and '10min').
    #      cutmeasure = the forced measurement of the tier cutouts (photometry_tier_forced_20261026.py, exopipe_ops 9b0ca31 + fa17f4c;
    #      ad-hoc tags from 4a96529).
    STAGES = {'deep': ('cutouts', 'cutmeasure', 'frames', 'stage', 'measure', 'evaluate'),
              'snapshot': ('cutouts', 'measure', 'evaluate'),
              'sublst': ('cutouts', 'cutmeasure')}
    # without --stages / --epochs: the measurement chains as before; a cutout (re)generation is a campaign named explicitly
    # (production ran it as dated drivers, never per hour). The per-hour 10-s cutouts are the search's: `search --tier snapshot`
    # writes them into CUTOUT_ROOTS['snapshot'] (search_snapshot.CUTOUTS_ON; search/tier_snapshot.cutout_root reads this key -
    # one source of truth, review F1 2026-11-03), and the night's stage 1 is `photometry --tier snapshot --epochs <LST>_<date>` (EPOCH_STAGES),
    # a campaign in production (snapshot_forced_fleet.sh) that the runner's per-hour chain (runner.CHAINS['epoch']) runs
    # after the 10-second light curves and before `catalog --tier snapshot --incremental`, whose gate SI-G8 reads its done
    # measure records. sub-LST: no default - its only stages regenerate products, so they are named (--stages; review F4)
    DEFAULT_STAGES = {'deep': ('frames', 'stage', 'measure', 'evaluate'), 'snapshot': ('measure', 'evaluate'),
                      'sublst': ()}
    EPOCH_STAGES = {'deep': ('frames', 'stage', 'measure'), 'snapshot': ('measure',), 'sublst': ()}   # sub-LST: no per-hour
                                                 # stage (a tier cutout holds every night of its LST hour; --cells <LST>_<band>)
    TIERS_WITH_ENGINE = ('deep', 'snapshot', 'sublst')   # sub-LST: cutouts + cutmeasure; no measure / evaluate engine (ledger
                                                 # 1513/1518 notes; the 19h pilot sublst_forced_phot.py is one-off) - gate
                                                 # PHOT-SUBLST-NO-ENGINE refuses those
    # ---- THE GENERATION PRODUCTION SERVES, PER TIER (2026-11-27). Snapshot (10 s, 1 min): generation 6, the cutouts cut from
    #      the rescaled cubes (Master flux scale) by the gen6 campaign, stage 1 on them; served by the snapshot forced pages
    #      p8775 / p8776 / p8785 / p8786 (serve/registered_pages.json:778-888, Run_SNAPFORCED_{V,I}{1min,10s}_gen6; Gregg
    #      "Approve gen6 with the LPTs included"). Their FT-START records (2026-11-26 20:06 - 2026-11-27 10:01 UT;
    #      snapshot_forced_pages_run_Run_SNAPFORCED_V10s_gen6.log:1, _V1min_gen6.log:1, _I10s_gen6.log:27, _I1min_gen6.log:69)
    #      name P3_PHOT_ROOT=photometry_gen6 and P3_FORCED_STAGE1=stage1_gen6 (gen6_20261117/gen6_forced_stages_DRAFT.sh:28).
    #      Deep and 10 minutes (sub-LST): generation 5's TIER cutouts (<object>_<LST>_deep_ / _10min_ files, 2026-10-25) in
    #      photometry_gen5, which generation 6 does not hold; served by the tier pages p9120-p9123 (registered_pages.json:223-330,
    #      Run_SNAPFORCED_{V,I}{10min,deep}_gen5; site_hwj10pc_tiers_gen5/page_record.json phot = photometry_gen5). The forced
    #      step names the snapshot roots too (forced_snapshot.PHOT_ROOT, STAGE1_ROOT); tests/test_served_generation_roots.py
    #      checks every tier against the served registry (data-free) and tests/test_photometry.py test_served_generation against
    #      the served runs' FT-START records and the served stage-1 manifests, so a generation switch fails until this config
    #      follows it. Generation 4 (PHASE3_ARCHIVE_ROOT/photometry, <snapshot_forced>/stage1) is retired: it held cutouts an
    #      injected run wrote (INCIDENT-INJECTED-SEARCH-WROTE-PRODUCTION-PHOTOMETRY-CUTOUTS-HS-PSC-EVENT-UNREPRODUCIBLE-20261024).
    #      GENERATIONS is the ONE place a tier's generation is named: every root and run name of a tier derives from it
    #      (the Derived keys below, computed when read; forced_snapshot, forced_wide, the email and the tier pages' evaluations
    #      through CADENCE_TIER), so a generation switch is one entry here. It defines the served-root gates (C-INPLACE,
    #      PHOT-ADHOC, CP-GEN), so it is PROTECTED and RULED (Gregg 2026-11-18 "Approve gen6 with the LPTs included"): it changes
    #      by a commit, with the served registry's fixture SERVED_GENERATIONS_FILE (steps_common.gate_served_generations refuses
    #      a disagreement), or in a --parity replay into a non-production --out. Keys that name a generation themselves are the
    #      MIRRORs of in-place scripts and the tables with one row per generation, each justified in
    #      tests/test_served_generation_roots.py (SEPARATE); the planets page follows GENERATIONS since PLANETS-GEN6-DONE
    GENERATIONS = {'snapshot': 'gen6', 'deep': 'gen5', 'sublst': 'gen5'}   # tier -> the served cutout generation
    CADENCE_TIER = {'10s': 'snapshot', '1min': 'snapshot', '10min': 'sublst', 'deep': 'deep'}   # a forced run's cadence ->
                                                 # the photometry tier whose cutouts it measured
    # the served registry's generations as tests/test_served_generation_roots.py --write-fixture records them (the hub's
    # registered_pages.json: each forced page's run, the planets page's record); the served-root gate refuses a GENERATIONS
    # (and so a PLANETS_PAGE_GENERATION) that disagrees with it (steps_common.gate_served_generations). A name in the config package
    # (exopipe/phase3/config/), so the config hash does not depend on where the tree lives
    SERVED_GENERATIONS_FILE = 'served_generations.json'
    # Derived (computed when read, never set): CUTOUT_ROOTS[tier] = photometry_campaign.CUTOUT_ROOT_FMT of GENERATIONS[tier] -
    # snapshot: the per-night cutouts <sample>/<band>/<object>/ (snapshot measure reads, the search and the cutouts stage
    # write); deep / sub-LST: the tier cutouts (cutmeasure, the tier pages read); --cutout-root overrides. STAGE1_DIR =
    # photometry_campaign.STAGE1_DIR_FMT of GENERATIONS['snapshot'] (snapshot stage 1 = <--out>/<this>; production
    # <OUT_ROOT[snapshot]>/stage1_gen6)
    CUTOUT_ROOTS = Derived(('photometry.GENERATIONS', 'photometry_campaign.CUTOUT_ROOT_FMT'),
                           lambda gens, fmt: {t: fmt.format(generation=g) for t, g in gens.items()})
    STAGE1_DIR = Derived(('photometry.GENERATIONS', 'photometry_campaign.STAGE1_DIR_FMT'),
                         lambda gens, fmt: fmt.format(generation=gens['snapshot']))
    # THE PLANETS PAGE (/s/planets/: registered_pages.json:114-116, root site_planets_SUN_gen5 - the directory keeps its gen5
    # name; built by the dated drivers planets_page_orbit_build_20261028.sh, planets_gen6_stage34_20261127.sh - no v2 family
    # builds or reads it). Its 10-s and 1-minute inputs are snapshot-tier products of the SNAPSHOT generation: since
    # PLANETS-GEN6-DONE (2026-11-28 05:29:23Z, DONE-20261127-PLANETS-PAGE-ON-GEN6: planets_gen6_stage34_20261127.sh:64-80
    # swapped a page built on stage1_gen6_planets_orbit / photometry_gen6 into the same root) site_planets_SUN_gen5/
    # page_record.json names inputs.stage1 <OUT_ROOT[snapshot]>/stage1_gen6_planets_orbit and inputs.phot photometry_gen6, as the
    # snapshot pages p8775 / p8776 / p8785 / p8786 serve gen6. So the key is Derived from GENERATIONS['snapshot'] (computed when
    # read, not settable; protected and ruled through GENERATIONS); until 11-28 it was a separate key 'gen5' while the page lagged
    # the snapshot pages. A future snapshot switch the page has not followed refuses SERVED-GEN (the fixture's planets page
    # against GENERATIONS['snapshot']) until the page is rebuilt on it, or that commit separates the key again with the lag as
    # its reason. Its 10-minute and deep inputs stay the TIER generation's (TIER_FORCED_ROOTS['SolarSystem'] and
    # CUTOUT_ROOTS['deep'], GENERATIONS['deep']): the gen6 page reads tiers_gen5_planets_orbit and the gen5 tier cubes (:66-67
    # P3_PHOT_ROOT_TIERS=$G5, P3_FORCED_TIERS; page_record inputs.phot_tiers, inputs.tiers)
    PLANETS_PAGE_GENERATION = Derived(('photometry.GENERATIONS',), lambda gens: gens['snapshot'])
    # the planets page's 10-s / 1-min inputs of a generation (steps_common.planets_roots): its SolarSystem per-night cutouts
    # <photometry_campaign.CUTOUT_ROOT_FMT>/<PLANET_SAMPLE> and stage 1 <OUT_ROOT[snapshot]>/<PLANETS_STAGE1_FMT>
    # (planets_page_orbit_build_20261028.sh:11 P3_FORCED_STAGE1 stage1_gen5_planets_orbit; planets_gen6_stage34_20261127.sh:15
    # stage1_gen6_planets_orbit)
    PLANETS_STAGE1_FMT = 'stage1_{generation}_planets_orbit'
    # cutmeasure: <root>/<10min|deep>/<LST>/forced_<sample>_<band>_<S>.npz + forced_manifest.csv, the root per sample as served:
    # HWJ / 10 pc in forced_tiers_gen5 (the served tier pages read it: tier_forced_page_20261027.py through
    # planets_forced_page_20261026.py:61 FT, the P3_FORCED_TIERS default); the
    # planets' orbit-control re-run (fa17f4c, Gregg 2026-10-28 "all approved") in tiers_gen5_planets_orbit, which the planets page
    # reads (planets_page_orbit_build_20261028.sh:12 P3_FORCED_TIERS) - forced_tiers_gen5 still holds their 9b0ca31 ring files.
    # --tier-out puts every sample under one root instead. LPT (2026-11-24): in forced_tiers_gen5 with HWJ / 10 pc, the root the
    # tier pages read (forced_tier_pages.SAMPLES); the served generation holds LPT once cutouts,cutmeasure --in-place has run.
    # Unchanged by generation 6 (it cut no tier cutouts); SolarSystem stayed at PLANETS-GEN6-DONE (planets_gen6_stage34_20261127.sh
    # :67 P3_FORCED_TIERS=tiers_gen5_planets_orbit). Derived from GENERATIONS['deep'] (the tier cutouts' generation; deep and
    # sub-LST are one root, T-ROOTS): HWJ / 10 pc / LPT = TIER_FORCED_ROOT_FMT, SolarSystem (PLANET_SAMPLE) = PLANETS_TIERS_FMT
    TIER_FORCED_ROOT_FMT = '/lustre/pipeline/exopipe/phase3/forced_tiers_{generation}'
    PLANETS_TIERS_FMT = '/lustre/gh/main/phase3/snapshot_forced/tiers_{generation}_planets_orbit'
    TIER_FORCED_ROOT_SAMPLES = ('HWJ', '10pc', 'LPT')
    TIER_FORCED_ROOTS = Derived(('photometry.GENERATIONS', 'photometry.TIER_FORCED_ROOT_FMT',
                                 'photometry.TIER_FORCED_ROOT_SAMPLES', 'photometry.PLANET_SAMPLE',
                                 'photometry.PLANETS_TIERS_FMT'),
                                lambda gens, fmt, samples, planet, pfmt: dict(
                                    {s: fmt.format(generation=gens['deep']) for s in samples},
                                    **{planet: pfmt.format(generation=gens['deep'])}))
    TIER_FORCED_ENGINE_SAMPLES = ('HWJ', '10pc', 'SolarSystem')   # MIRROR photometry_tier_forced_20261026.py:54 SAMPLES (its
                                                 # --samples; + the ad-hoc tags of ADHOC_ENV, its ADHOC, 2026-11-20)
    # the samples cutmeasure measures (no --targets). One the engine does not name (LPT) is given as an ad-hoc tag
    # (ADHOC_ENV TAG=<paths.CLV15_ROOT>/<SAMPLE_FILES[TAG]>): the engine measures a tag as a fixed target, exactly as HWJ / 10 pc,
    # from its cutouts under <cutout root>/<tag> (photometry_tier_forced_20261026.py:56-60). LPT since 2026-11-24 (the deep and
    # 10-minute LPT sample inside the tier pages, replacing the dated driver
    # phase3/forced_lpt_20261123/lpt_forced_alltiers_20261123.py)
    TIER_FORCED_SAMPLES = TIER_FORCED_ENGINE_SAMPLES + ('LPT',)
    PLANET_SAMPLE = 'SolarSystem'                # the cutout tree's planet sample (phase3_snapshot_cutouts.write_cutouts :165)
    # ---- AD-HOC TARGET LISTS (CUTOVER_READINESS 'DATED DRIVERS TO COVER': regen_adhoc_20261028.sh, stage1_when_done_20261028.sh,
    #      tier_cutouts_adhoc_20261028.sh; Gregg 2026-10-28 ~07:0x UTC "Can you produce forced photometry of UX Ari and FI Cnc
    #      please?"): --targets TAG=CSV[,TAG=CSV] replaces the HWJ / 10 pc lists for the cutouts and measure stages, passed to the
    #      in-place engines as P3_SNAP_CUTOUT_SAMPLES (phase3_snapshot_cutouts._samples, 6057aab; snapshot_forced_phot SAMPLES,
    #      c4fa0e3); the planets only with --planets (P3_SNAP_CUTOUT_PLANETS=1). Never into the served generation: an ad-hoc run
    #      needs its own --cutout-root and --out (production wrote forced_adhoc_20261028/photometry, stage1). Gate PHOT-ADHOC
    ADHOC_TAG_RE = r'^[A-Za-z0-9][A-Za-z0-9_.+-]*$'   # a sample directory name; PLANET_SAMPLE is refused as a tag
    ADHOC_ENV = 'P3_SNAP_CUTOUT_SAMPLES'         # phase3_snapshot_cutouts.py:45, snapshot_forced_phot.py:61,
                                                 # photometry_tier_forced_20261026.py:60 ADHOC (MIRROR)
    ADHOC_PLANETS_ENV = 'P3_SNAP_CUTOUT_PLANETS'   # phase3_snapshot_cutouts.py:52 (MIRROR)
    RETIRED_CUTOUT_ROOTS = ('/lustre/pipeline/exopipe/phase3/photometry',)    # never written by any stage: photometry (C-ROOT),
                                                 # search --tier snapshot (S-CUTROOT) and archive supersede (G-PHOTROOT) refuse it,
                                                 # and no other config key names it (tests/test_photometry.py test_cutout_root_
                                                 # one_source). It is the in-place engines' module default (phase3_snapshot_
                                                 # cutouts.ROOT_DEFAULT, snapshot_forced_phot ROOT, photometry_tier_cutouts_
                                                 # 20261025.OLD_ROOT - the steps always pass their root) and, on 2026-11-03,
                                                 # still the root the LIVE fleet's per-hour search writes (review F1)
    # ---- samples (pinned inputs: Gregg's lists, read only). File names under paths.CLV15_ROOT; the engines read the same files
    #      by literal path (deep_forced_phot.py:87-88; phase3_snapshot_cutouts.py:34-35 via snapshot_forced_phot.py:52-57)
    SAMPLE_FILES = {'HWJ': 'Hot_Warm_Jupiters.csv', '10pc': '10pc.csv', 'LPT': 'LPTs.csv'}
    SAMPLE_SHA1 = {'HWJ': 'ede4fe33ec4e2686dfff9a0c69b54a8113b1a842',      # sha1 read 2026-10-13: 77 rows (list rebuilt 2026-09-26,
                   '10pc': '63b4dcf71b28bdefb2be0b19e7e5591f90ac89ea',     # HWJ-LIST-CUT-TO-THE-ELEVATION-RULING-AND-HD-20782-REMOVED); 292 rows
                   'LPT': 'a02537b1cc587b4c20aa30d5da171d5ede2f9dcb'}      # sha1 read 2026-11-23: 20 rows (long-period transients)
    SAMPLE_COLUMNS = ('common_name', 'ra_current', 'dec_current')         # name, RA deg, Dec deg (current epoch); deep_forced_phot.py:89
    SAMPLE_ENCODING = 'utf-8-sig'                                          # deep_forced_phot.py:88 (10pc.csv carries a BOM)
    # LPT (long-period transients) since 2026-11-18: R-GREGG-20261118-GEN6-WITH-LPTS-SAMPLE-WIRED, "Approve gen6 with the LPTs
    # included". Two lists (sublst = the 10-minute tier cutouts):
    # CUT = the samples every tier's cutouts hold: the one writer list, phase3_snapshot_cutouts.SAMPLES, which every cutter
    # takes through CUT._targets() - the 10-s write_cutouts, its --cutouts-from-cubes regeneration and the deep / 10-minute
    # tier tool (photometry_tier_cutouts_20261025.py:123) - and what the cutout name checks expect (C-NAMES, one file per key,
    # the cutout manifests); LPT in every tier
    SAMPLES_CUT = ('HWJ', '10pc', 'LPT')                                   # MIRROR phase3_snapshot_cutouts.py:34-35 SAMPLES
    # MEASURED = the samples a tier's measure engines are given and its stage 1 must hold. The deep engines name no LPT; the
    # deep and 10-minute LPT forced photometry of 2026-11-18 was a separate dated script
    # (phase3/forced_lpt_20261118/lpt_forced_20261118.py, DONE-20261118-LPT-FORCED-PHOTOMETRY-DEEP-10MIN-STAGE-A). The tier
    # forced photometry (cutmeasure, TIER_FORCED_SAMPLES; the tier pages, forced_tier_pages.SAMPLES) measures LPT since
    # 2026-11-24; these lists are the deep family-A engines' (deep_forced_phot), which stay HWJ / 10 pc
    SAMPLES_MEASURED = {'snapshot': ('HWJ', '10pc', 'LPT'),                # MIRROR snapshot_forced_phot.py:61-62 SAMPLES default
                        'deep': ('HWJ', '10pc'),                           # MIRROR deep_forced_phot.py:87, deep_forced_eval.py:93
                        'sublst': ('HWJ', '10pc')}                         # (R-FORCED-PHOTOMETRY-ELEMENTS-APPROVED-V-FAINT-PARENT-ENTRIES)
    # known lists nothing measures today (B-58): file name under paths.CLV15_ROOT, or None when omitted by ruling
    SAMPLES_NOT_MEASURED = {'25pc': '25pc.csv',                            # 4,277 rows; no engine reads it
                            'flare_ucd': 'flare_ucd.csv',                  # 7,626 rows, 13-star pinned supplement (FIX-FLARE-UCD-DROPPED-ROWS)
                            '50pc': None}                                  # omitted (R-P3S2-PAGE-STANDARDS; file renamed 50pc_omit.csv)
    CURRENT_LIST_ONLY = True        # MIRROR: only targets of the CURRENT lists are measured / evaluated (snapshot_forced_phot.py:52-57,
                                    # 135-143; snapshot_forced_eval.py:169-170; 2026-09-28)
    # ---- snapshot bands measured (one engine process per band; snapshot_forced_fleet.sh:19-21). No Full
    #      (INCIDENT-SNAP-FULL-CUTOUTS-EQUAL-RED-62-CELLS); the widebands added by INCIDENT-SNAPSHOT-FORCED-PHOTOMETRY-RAN-WITHOUT-WIDEBAND
    SNAPSHOT_BANDS = ('18MHz', '23MHz', '27MHz', '32MHz', '36MHz', '41MHz', '46MHz', '50MHz', '55MHz', '59MHz', '64MHz',
                      '69MHz', '73MHz', '78MHz', '82MHz', 'Red', 'Green', 'Blue')
    # ---- product roots of production (refused for writing while paths.PRODUCTION_WRITES is False; both under
    #      paths.PRODUCTION_ROOTS). deep: run directories under it (production run1..run3, run_deep_forced_20260928.sh:10);
    #      snapshot: stage1/<cell>/ (snapshot_forced_fleet.sh:14) and eval_<tag>/, eval_wb_<tag>/ (reserve :151-162)
    OUT_ROOT = {'deep': '/fast/gh/main/phase3/deep_forced', 'snapshot': '/lustre/gh/main/phase3/snapshot_forced'}
    # ---- in-place engines (window): file names resolved in the site LEGACY_CODE_ROOTS (exactly one hit, else refused); each
    #      runs with the site interpreter named here (core/legacy.run; decision 2: default = py38_orca_nkosogor,
    #      run_deep_forced_20260928.sh:9; py36 = the development env, snapshot_forced_fleet.sh:13)
    ENGINE = {'frames': 'deep_forced_frames.py', 'measure_deep': 'deep_forced_phot.py', 'evaluate_deep': 'deep_forced_eval.py',
              'measure_snapshot': 'snapshot_forced_phot.py', 'evaluate_snapshot': 'snapshot_forced_eval.py',
              'cutouts_subband': 'phase3_snapshot_search.py',          # --cutouts-from-cubes (regen_cutouts, clv15 23a26da)
              'cutouts_wideband': 'phase3_snapshot_group_search.py',   # --cutouts-from-cubes GROUP (regen_group_cutouts, 8f2126b)
              'cutouts_tier': 'photometry_tier_cutouts_20261025.py',   # --root --tier --cells (exopipe_ops e1e24ff)
              'cutmeasure_tier': 'photometry_tier_forced_20261026.py'}  # --root --out --tier --lsts --samples (9b0ca31, fa17f4c, 4a96529)
    # ---- engines of the v2 package (a path under exopipe/phase3/, run as a child process like the in-place engines): the ad hoc
    #      10-s subband cutouts by the stamp method (photometry_cutouts.STAMP_REFERENCE_ROOT; Gregg 2026-11-21); the 10-s cutout
    #      engines' own reads (steps_cutouts.EngineReads): before any engine starts, their data_decisions.csv readers (B-38
    #      decision c) and the writer's target list; after a unit's engine, the writer's view of target names shared by entries
    # measure_deep_elevation: ENGINE['measure_deep'] in place with photometry_measure.MIN_ELEVATION_DEG at the exact elevation
    ENGINE_V2 = {'cutouts_stamp': 'lib/photometry/stamp_engine.py', 'cutouts_probe': 'lib/photometry/cutouts_probe.py',
                 'measure_deep_elevation': 'lib/photometry/wraps/deep_phot_elevation.py',
                 # ENGINE['cutouts_tier'] in place on the work directory of a versioned deep run (steps_cutouts.tier_call)
                 'cutouts_tier_run': 'lib/photometry/wraps/tier_cutouts_run.py'}
    ENGINE_PYTHON = {'deep': 'default', 'snapshot': 'py36'}
    # the interpreter of each cutout engine (core/legacy.run), where it is not its tier's: the 10-s regeneration ran under the
    # development env (snapshot_cutout_regen_20261025.sh:12 PY, snapshot_cutout_regen_wb_20261025.sh:13 PY); the generation-5 tier
    # cutouts under py38_orca_nkosogor - measured 2026-11-02 on deep 22h_Green: that interpreter reproduces them byte for byte
    # (DATE-CRE aside), the development env does not (its astropy puts the planets' TARGRA 1e-12 deg elsewhere). The ephemeris and
    # WCS arithmetic are part of the bytes, so the parity of these stages depends on this key
    ENGINE_PYTHON_BY_KEY = {'cutouts_subband': 'py36', 'cutouts_wideband': 'py36', 'cutouts_tier': 'default',
                            'cutouts_tier_run': 'default', 'cutmeasure_tier': 'default',
                            'cutouts_stamp': 'py36',   # the subband engine's interpreter: the stamp calls its write_cutouts
                            'cutouts_probe': 'py36'}   # the engines' interpreter: it imports their reader and writer
    # process environment added to core/legacy.run's (which already clears inherited P3_* and sets runner.ENV_DEFAULTS, i.e.
    # NUMPY_MADVISE_HUGEPAGE=0, snapshot_forced_fleet.sh:10). deep measure: production pinned every shard to ONE core
    # (run_deep_forced_20260928.sh:33 taskset -c <one core>), so each ran one BLAS/OpenMP thread; the thread caps reproduce that
    # without pinning. snapshot evaluate: OMP_NUM_THREADS=1 (snapshot_forced_reserve_20261007.sh:156)
    ENV = {'deep_frames': {}, 'deep_measure': {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
           'deep_evaluate': {}, 'snapshot_measure': {}, 'snapshot_evaluate': {'OMP_NUM_THREADS': '1'},
           # cutouts: the regeneration drivers' exports besides the root (snapshot_cutout_regen_20261025.sh:20 none;
           # snapshot_cutout_regen_wb_20261025.sh:22 P3_SNAP_FLOW=1, read by the group search at import - FLOW_MODE)
           'cutouts_subband': {}, 'cutouts_wideband': {'P3_SNAP_FLOW': '1'}, 'cutouts_tier': {}, 'cutmeasure_tier': {},
           'cutouts_stamp': {}, 'cutouts_probe': {}}
    # caller-environment prefixes refused before any engine starts (gate PHOT-ENV): switches the in-place modules or their
    # launchers read (spec 7.2) that core/legacy.run does not clear (it clears P3_* only)
    ENV_FORBIDDEN_PREFIXES = ('P3S', 'DEEP_FORCED_', 'SF_', 'FORCED_TEST_', 'SUBLST_', 'P3_PHOT_ROOT', 'P3_SNAP_CUTOUT_')
                                    # P3_PHOT_ROOT (snapshot_forced_phot.py ROOT, 2026-10-25, 43eaf17) and P3_SNAP_CUTOUT_SAMPLES /
                                    # _PLANETS (the measured samples, 2026-10-28, c4fa0e3) are the in-place engine's switches: the
                                    # step passes --root itself and measures SAMPLES_MEASURED[tier] only
    LOG_TAIL_LINES = 40             # engine log lines kept in a refused unit's reason / record (orchestration only)
    PROTECTED_KEYS = ('SAMPLE_FILES', 'SAMPLE_SHA1', 'SAMPLE_COLUMNS', 'SAMPLE_ENCODING', 'SAMPLES_MEASURED', 'SAMPLES_CUT',
                      'SAMPLES_NOT_MEASURED', 'CURRENT_LIST_ONLY', 'OUT_ROOT', 'ENGINE', 'ENV_FORBIDDEN_PREFIXES',
                      'TIERS_WITH_ENGINE', 'RETIRED_CUTOUT_ROOTS', 'ENGINE_PYTHON_BY_KEY', 'TIER_FORCED_SAMPLES',
                      'TIER_FORCED_ENGINE_SAMPLES',
                      'PLANET_SAMPLE', 'ADHOC_ENV', 'ADHOC_PLANETS_ENV', 'ENGINE_V2', 'GENERATIONS',
                      'SERVED_GENERATIONS_FILE')
    VALIDATE = {'GENERATIONS': lambda d: [is_generation(g) for g in d.values()]}
    RULED = {'GENERATIONS': 'R-GREGG-20261118-GEN6-WITH-LPTS-SAMPLE-WIRED',
             'SAMPLES_MEASURED': ('R-FORCED-PHOTOMETRY-ELEMENTS-APPROVED-V-FAINT-PARENT-ENTRIES',
                                  'R-GREGG-20261118-GEN6-WITH-LPTS-SAMPLE-WIRED'),
             'SAMPLES_CUT': 'R-GREGG-20261118-GEN6-WITH-LPTS-SAMPLE-WIRED',
             'SAMPLE_FILES': ('HWJ-LIST-CUT-TO-THE-ELEVATION-RULING-AND-HD-20782-REMOVED',
                              'R-GREGG-20261118-GEN6-WITH-LPTS-SAMPLE-WIRED'),
             'SNAPSHOT_BANDS': ('INCIDENT-SNAP-FULL-CUTOUTS-EQUAL-RED-62-CELLS',
                                'INCIDENT-SNAPSHOT-FORCED-PHOTOMETRY-RAN-WITHOUT-WIDEBAND'),
             'SAMPLES_NOT_MEASURED': ('R-P3S2-PAGE-STANDARDS', 'FIX-FLARE-UCD-DROPPED-ROWS')}


class photometry_frames(_Section):
    """Deep stages frames (deep_forced_frames.py in place, on the host that reads the cell roots) and stage (port of
    run_deep_forced_20260928.sh:14-31: node-local copies of the inputs the measuring host cannot read)."""
    SRC_RUN = None                  # the SEARCHED deep run directory: required, no default (DEEP_FORCED_SRC_RUN,
                                    # deep_forced_frames.py:20; D7 fix exopipe_ops a8b8a9c); --src-run DIR or --run LABEL
    SRC_RUN_DIR = 'Run_{label}'     # --run LABEL -> <paths.TRANSIENTS_ROOT>/Run_<LABEL> (the path deep_forced_frames.py:20 names);
                                    # also inside a published attempt. Never overridden under an allowance key
                                    # (cli.KEYED_LOCATION_KEYS)
    PARENT_DIR = None               # the Robust -0.75 parent catalogue directory the deep table pass used: required, no default
                                    # (gate_inputs.py:19 P3_PARENT_DIR falls back to the stale Run_P3S4/parent_catalogs); --parent-dir
    ROOTS_CSV = '/lustre/gh/main/exopipe_ops/s2search_state/roots.csv'   # pinned input, 456 cells; MIRROR deep_forced_frames.py:21
    FRAME_SUBDIR = {'I': 'iresid', 'V': 'vresid'}                        # MIRROR deep_forced_frames.py:38
    FRAME_NAME_RE = r'^(\d{4}-\d\d-\d\d)_([IV])_redo_resid_(\w+)\.fits$'  # MIRROR deep_forced_frames.py:22 (pbcorr siblings are not frames)
    PB_NAME = {'I': 'PB_deep_R075_{band}.fits', 'V': 'PB_deep_{band}.fits'}   # one PB map per weighting (R-FLUX-SCALE-REMEASURE-
                                                                             # REBAKE-AND-PB-STEP2-RUNNING); MIRROR :29, :49, phot :202
    WEIGHTS_NAME = 'weights.csv'                                         # MIRROR deep_forced_frames.py:29
    PARENT_NAME = 'master_R075_{lst}_{band}.gaul.csv'                    # MIRROR deep_forced_frames.py:32; gate_inputs.py:44
    MASTER_NAME = 'I_deep_Taper_R075_{band}.fits'                        # the master the parent's .gen.json must name; gate_inputs.py:45
    FRAME_LIST_COLUMNS = ('lst', 'band', 'date', 'stokes', 'path', 'pb_path', 'parent_path', 'weights_path', 'thermnoi')  # :52-53
    FRAMES_FILE = 'frames_07.csv'                # run_deep_forced_20260928.sh:12 (production name kept in the window)
    STAGED_FRAMES_FILE = 'frames_09.csv'         # run_deep_forced_20260928.sh:23
    STAGE_LIST_FILE = 'stage_list.txt'           # run_deep_forced_20260928.sh:22
    STAGE_COLUMNS = ('path', 'pb_path', 'weights_path', 'parent_path')   # run_deep_forced_20260928.sh:19
    STAGE_PREFIX_ROOTS = ('/data07',)            # inputs under these roots are staged when this host cannot read them (:20)
    STAGE_SUBDIR = 'photometry_deep_stage'       # under --work or the site SCRATCH_ROOT (production /fast/gh/main/phase3/deep_forced/stage)
    RSYNC = ('rsync', '-aL')                     # run_deep_forced_20260928.sh:27 (rsync -aL --files-from=<list> SRC DST)
    REFUSED_RE = r'^\s*REFUSED (\S+): (.*)$'     # the engine's per-cell refusal lines on stderr (deep_forced_frames.py:59-60)
    # content test sampling (photometry_frame_list): frames whose existence FL2 checks, cells whose master digest FL4
    # recomputes, V rows whose THERMNOI FL5 re-reads (never overridden under an allowance key: cli.KEYED_GATE_KEYS)
    FL2_EXISTENCE_ROWS = 500
    FL4_DIGEST_CELLS = 4
    FL5_THERMNOI_ROWS = 50
    PROTECTED_KEYS = ('ROOTS_CSV', 'FRAME_SUBDIR', 'FRAME_NAME_RE', 'PB_NAME', 'WEIGHTS_NAME', 'PARENT_NAME', 'MASTER_NAME',
                      'FRAME_LIST_COLUMNS', 'STAGE_COLUMNS')
    RULED = {'PB_NAME': 'R-FLUX-SCALE-REMEASURE-REBAKE-AND-PB-STEP2-RUNNING',
             'SRC_RUN': 'FIX-REFACTOR-DEFECTS-D2-D6-D7-D9-D10-AND-RULINGS-D1-D5-D8-20261013'}


_ANSWERS_20261225 = ('R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-MULTIPLES-TABLES-STAND-DIFFRACTIVE-SCALE-'
                     'FROM-SOURCE-MOTION')


class photometry_measure(_Section):
    """Measurement at the target and its ring controls (deep_forced_phot.py, snapshot_forced_phot.py in place). MIRROR keys
    describe the engines' literals (PROTECTED); SHARDS, BAND_PROCS and WORK_SUBDIR steer the step. The cutouts measured are
    photometry.CUTOUT_ROOTS[tier]'s (the tier's served generation; --cutout-root overrides); stage 1 is written to
    <out>/photometry.STAGE1_DIR."""
    # ---- both tiers (identical values today; R-FORCED-PHOTOMETRY-ELEMENTS-APPROVED-V-FAINT-PARENT-ENTRIES = ledger 1513)
    N_CONTROLS = 12                 # MIRROR deep_forced_phot.py:58 (N_CTRL), snapshot_forced_phot.py:47 (NCTL)
    RING_BEAMS = 4.0                # beam FWHM; MIRROR deep :58 (R_CTRL_BEAMS), snapshot :48; snapshot falls back to the largest
                                    # radius 5 px inside the cutout (R-SNAPSHOT-STAT-ERROR-0.42-FLOOR-5-AND-OTHER-RULINGS)
    AVOID_BEAMS = 2.0               # beam FWHM; a control this close to a Master source > AVOID_JY is not used; MIRROR deep :58, snap :49
    AVOID_JY = 1.0                  # Jy/beam (Master peak); MIRROR deep :58, snapshot :49
    STAMP_PX = 41                   # pixels, rms stamp side; MIRROR deep :112 (d[yi-20:yi+21]), snapshot :46
    STAMP_CORE_PX = 5               # pixels, central square left out of the rms; MIRROR deep :112, snapshot :86
    RMS_MAD_FACTOR = 1.4826         # robust rms = factor x MAD; MIRROR deep :113, snapshot :103
    # ---- per tier where they differ
    EDGE_PX = {'deep': 25, 'snapshot': 5}          # px: deep target > 25 px inside the frame (:106); snapshot ring >= 5 px inside (:76)
    STAMP_MIN_PIXELS = {'deep': 200}               # deep: > 200 finite non-zero stamp pixels, else rms NaN; MIRROR deep :113
    MIN_STAMP_FRAC = {'snapshot': 0.5}             # snapshot: a partial stamp is used when >= 50 % lies inside the cutout; MIRROR :75
    MIN_ELEVATION_DEG = {'deep': {'I': 20.0, 'V': 20.0}}   # deg, at the frame's MJD-MID, targets, ring controls and blank sky
                                                   # (Gregg 2026-12-25, "Yes": 20.0 in both Stokes, exact elevation; the engine's
                                                   # own literals are I 20.0, V 19.5, deep_forced_phot.py:57)
    ELEVATION_FUNCTION = {'deep': 'exact-altaz'}   # the elevation of that limit and of the column elev: 'exact-altaz' = core/
                                                   # astrometry.elevation_exact_deg (photometry.ENGINE_V2 measure_deep_elevation);
                                                   # 'formula' = the engine alone (parity), refused unless the limits are its own
    SHARDS = {'deep': 32}                          # shards of the deep measurement (run_deep_forced_20260928.sh:33; no ruling - the
                                                   # launcher's choice); another value changes the blank-sky rows (the generator is
                                                   # seeded per shard, below), never a target or control row; --shards overrides
    RNG_SEED_BASE = {'deep': 20260928}             # blank-sky generator seed = base + shard; MIRROR deep :220
    N_BLANK = {'deep': 200}                        # blank-sky positions per admitted frame (4 x drawn, first 200 kept); MIRROR :58, :322-326
    BLANK_EDGE_PX = {'deep': 30}                   # px; MIRROR deep :322
    BLANK_SNR_COUNTS = {'deep': (3, 4, 5, 6, 7)}   # |S/N| levels counted in blank_NNN.csv; MIRROR deep :329
    FIT_SNR = {'deep': 5.0}                        # Gaussian fit (size/axis) only at |S/N| >= 5 (B-01); MIRROR deep :119
    FIT_FAILED_FLAG_SNR = {'deep': 7.0}            # 'fit-failed' written in gate_size at >= 7 sigma; MIRROR deep :124
    SIZE_GATE = {'deep': ((7.0, 8.0, 1.7), (8.0, float('inf'), 1.5))}   # (S/N from, to, limit in beams): flag, never a removal;
                                                   # R-FORCED-PHOTOMETRY-GATE-CALLS-20260926, R-FORCED-SIZEGATE-KEEP-MEASURE-AND-PANEL-
                                                   # JUDGEMENTS; MIRROR deep :127-129
    INJECT_SIGMA = {'deep': (5.0, 10.0)}           # x local rms, beam-shaped source added at the target in a local copy; MIRROR :284
    INJECT_HALF_PX = {'deep': 30}                  # px, half-size of the injection cutout (61 x 61); MIRROR deep :285-287
    PB_FLOOR = {'deep': 0.1}                       # flux_pbcorr written only where PB > 0.1; MIRROR deep :300
    ATEAM_SOURCES = {'deep': ('23h23m24s +58d48m54s', '19h59m28s +40d44m02s', '05h34m31s +22d00m52s',
                              '12h30m49s +12d23m28s', '09h18m05.7s -12d05m44s', '16h51m08.15s +04d59m33.3s')}
                                                   # Cas A, Cyg A, Tau A, Vir A, Hyd A, Her A; MIRROR deep :91-92 (B-42 unanswered)
    ATEAM_RADIUS_DEG = {'deep': {'I': 5.0, 'V': 3.0}}   # deg, flag radius (10.1-ratify, Card 6); MIRROR deep :59, deep_forced_eval.py:40
    MOON_RADIUS_DEG = {'deep': 0.25}               # deg; MIRROR deep :59, deep_forced_eval.py:40
    JUPITER_RADIUS_DEG = {'deep': {'Red': 5.0, 'Full': 5.0, 'Green': 0.5, 'Blue': 0.5}}   # deg by band class
                                                   # (R-JUPITER-TRACK-VETO-IMPLEMENTED-IN-THE-CONFORMANCE-STAGE-BOTH-TIERS); MIRROR :62, eval :43
    JUPITER_TRACK = {'deep': {'step_h': 0.25, 'min_el_deg': 20.0, 'lst_centre_offset_h': 0.5}}   # per co-added night (in_master
                                                   # 1): Jupiter at the cell's mid-LST on a 15-min grid above 20 deg; MIRROR :244-251
    STRUCT_RADIUS_BEAMS = {'deep': {'I': ((3.0, 3.5), (1.0, 3.0)),
                                    'V': ((30.0, 6.0), (10.0, 5.0), (3.0, 4.0), (1.0, 2.5))}}   # (Master peak Jy, radius in frame
                                                   # beams), brightest first; screen radius = max(table zone, this)
                                                   # (R-FORCED-SCREEN-STRUCTURE-RADIUS-IMPLEMENTED-RUN3); MIRROR deep :140
    PARENT_TABLES = {'deep': '/lustre/gh/main/exopipe/exopipe/common/parent_curve_tables.json'}   # pinned input (production copy,
                                                   # sha1 0df0f592 = the worktree copy 2026-10-13); zone tables through
                                                   # parent_curve_table.table_for (R-DEEP-V-FAINT-PARENT-TABLE-ENTRIES-DROPPED); MIRROR :64
    SOLAR_AUDIT = {'deep': '/lustre/pipeline/exopipe/phase3/QA/solar_contamination_audit.csv'}   # pinned input: QUARANTINE
                                                   # band-nights of the twilight refusal (M18 kept); MIRROR deep :66-69
    DAY_SAMPLES = {'deep': 5}                      # Sun tested at 5 instants DATE-OBS..DATE-END (R-DAYTIME-GATE-DEEP-CONFORM); MIRROR :185
    TWILIGHT_SUN_DEG = {'deep': {'rising': _sun_limits.RISING_MAX_DEG, 'setting': _sun_limits.SETTING_MAX_DEG}}   # deg, in every
                                                   # band (Gregg 2026-12-27, wraps/deep_phot_elevation.py; the engine alone: only in
                                                   # a QUARANTINE band); MIRROR deep :187, :192
    NOISE_GATE_X = {'deep': 3.0}                   # frame refused when its I qa3_rms_mjy / V THERMNOI > 3 x the cell median; MIRROR :240, :242
    NOISE_GATE_MIN_NIGHTS = {'deep': 5}            # the noise gate applies only with >= 5 values; MIRROR deep :240, :242
    SITE = {'deep': (37.2398, -118.2817, 1222.0)}  # lat deg, lon deg, height m of the deep engine (B-42 unanswered); MIRROR :55-56
    ADMISSION_REASONS = {'deep': (r'^excluded epoch \(data_decisions\)$', r'^daytime: Sun ',
                                  r'^twilight in a solar-audit QUARANTINE band ', r'^3x per-Stokes noise gate$',
                                  r'^twilight: Sun ')}
                                                   # the refusal texts of frames_NNN.csv; MIRROR deep :260-261, :191, :193, and
                                                   # exopipe/common/sun_limits.refusals
    # ---- snapshot only
    BLOCK_MIN_FRAMES = {'snapshot': 3}             # admitted frames per wall-clock minute for a 1-minute block (IMPLEMENTED-SNAPSHOT-
                                                   # FORCED-PHOTOMETRY-STAGES-1-2-HWJ-10PC); MIRROR snapshot_forced_phot.py:187
    MINUTE_KEY = {'snapshot': 'integration-midpoint'}   # 1-minute blocks keyed by the UTC minute of each admitted frame's
                                                   # INTEGRATION MIDPOINT (TIMES date_obs + instrument.INTEGRATION_S / 2 =
                                                   # phase3_snapshot_search.integration_minute_key); a cutout without date_obs, or an
                                                   # admitted frame without a readable one, is refused; the npz records minute_basis
                                                   # 'integration-midpoint-dateobs-v1'. R-FRAME-TIME-FROM-INTEGRATION-ALL-STAGES item
                                                   # (3), installed 2026-10-28 (exopipe_ops 40611cc; ledger clv15 17922dc) - the
                                                   # file-name minute ts[:13] until then. MIRROR snapshot_forced_phot.minute_key
    BEAM_SOURCE = {'snapshot': 'chain-table'}      # beam = phase3_snapshot_astro.beam_fwhm_arcmin, not the cutout header (finding
                                                   # 2026-09-28; B-29 unanswered); MIRROR snapshot_forced_phot.py:159-163
    BAND_PROCS = {'snapshot': 8}                   # band processes at once inside a cell (snapshot_forced_fleet.sh:12 PAR default;
                                                   # the per-cell prefit passes 4, snapshot_cell_prefit.sh:119); orchestration only
    WORK_SUBDIR = {'snapshot': 'photometry_snapshot_work'}   # under --work or the site SCRATCH_ROOT (production
                                                   # /fast/gh/main/phase3/snapshot_forced_work, snapshot_forced_fleet.sh:15)
    MANIFEST_NAME = 'forced_manifest.csv'          # merged manifest of a cell (snapshot_forced_fleet.sh:22 SF_MANIFEST default)
    MANIFEST_HEADER = 'file,status,ring_beams,n_ctl'   # snapshot_forced_fleet.sh:38 (header LF, body rows as the engine wrote them)
    # ---- content-test sampling (the tests recompute these rows / frames with code of their own; never overridden under an
    #      allowance key: cli.KEYED_GATE_KEYS)
    T4_FRAMES = 3                                  # photometry_table T4: frames per shard file re-measured (split evenly over the
                                                   # Stokes present and rounded up: 2 + 2 of Stokes I and V; at least 1 of each)
    T4_ROWS_PER_FRAME = 7                          # photometry_table T4: target rows per frame re-measured
    N4_TARGETS = 2                                 # photometry_snapshot_npz N4: targets per npz re-measured from the cutout
    N4_FRAMES = 5                                  # photometry_snapshot_npz N4: frames per target
    PROTECTED_KEYS = ('N_CONTROLS', 'RING_BEAMS', 'AVOID_BEAMS', 'AVOID_JY', 'STAMP_PX', 'STAMP_CORE_PX', 'RMS_MAD_FACTOR',
                      'EDGE_PX', 'STAMP_MIN_PIXELS', 'MIN_STAMP_FRAC', 'RNG_SEED_BASE', 'N_BLANK',
                      'BLANK_EDGE_PX', 'BLANK_SNR_COUNTS', 'FIT_SNR', 'FIT_FAILED_FLAG_SNR', 'SIZE_GATE', 'INJECT_SIGMA',
                      'INJECT_HALF_PX', 'PB_FLOOR', 'ATEAM_SOURCES', 'ATEAM_RADIUS_DEG', 'MOON_RADIUS_DEG',
                      'JUPITER_RADIUS_DEG', 'JUPITER_TRACK', 'STRUCT_RADIUS_BEAMS', 'PARENT_TABLES', 'SOLAR_AUDIT',
                      'DAY_SAMPLES', 'TWILIGHT_SUN_DEG', 'NOISE_GATE_X', 'NOISE_GATE_MIN_NIGHTS', 'SITE',
                      'ADMISSION_REASONS', 'BLOCK_MIN_FRAMES', 'MINUTE_KEY', 'BEAM_SOURCE', 'MANIFEST_HEADER')
    RULED = {'N_CONTROLS': 'R-FORCED-PHOTOMETRY-ELEMENTS-APPROVED-V-FAINT-PARENT-ENTRIES',
             'RING_BEAMS': ('R-FORCED-PHOTOMETRY-ELEMENTS-APPROVED-V-FAINT-PARENT-ENTRIES',
                            'R-SNAPSHOT-STAT-ERROR-0.42-FLOOR-5-AND-OTHER-RULINGS'),
             'MIN_ELEVATION_DEG': _ANSWERS_20261225, 'ELEVATION_FUNCTION': _ANSWERS_20261225,        # its answer 10
             'SIZE_GATE': ('R-FORCED-PHOTOMETRY-GATE-CALLS-20260926', 'R-FORCED-SIZEGATE-KEEP-MEASURE-AND-PANEL-JUDGEMENTS'),
             'STRUCT_RADIUS_BEAMS': 'R-FORCED-SCREEN-STRUCTURE-RADIUS-IMPLEMENTED-RUN3',
             'DAY_SAMPLES': 'R-DAYTIME-GATE-DEEP-CONFORM',
             'TWILIGHT_SUN_DEG': 'R-GREGG-20261227-PHASE-3-SUN-LIMITS-BACK-TO-MINUS-12-MINUS-18',
             'BLOCK_MIN_FRAMES': 'IMPLEMENTED-SNAPSHOT-FORCED-PHOTOMETRY-STAGES-1-2-HWJ-10PC',
             'MINUTE_KEY': 'R-FRAME-TIME-FROM-INTEGRATION-ALL-STAGES'}


class photometry_evaluate(_Section):
    """Evaluation of a measurement (deep_forced_eval.py, snapshot_forced_eval.py in place). MIRROR keys describe the engines'
    literals (PROTECTED); SURVEY_CELLS, KINDS, EVAL_PROCS and REFUSED_CELLS steer the step."""
    THRESHOLD_GRID = {'deep': (3.0, 9.0, 0.25),            # S/N from, to, step; MIRROR deep_forced_eval.py:39
                      'snapshot': (3.0, 59.95, 0.05)}      # IMPLEMENTED-FORCED-THRESHOLD-GRID-TO-SN-59.95-AND-NAN-NOTE-Q5; MIRROR :64
    HIST_EDGES = {'snapshot': (-30.0, 60.0, 0.01)}         # S/N histogram, values beyond it in the end bins; MIRROR :60, :74-78
    LIST_SNR = 4.0                                         # targets_ge4: |S/N| (I signed in snapshot) >= 4; MIRROR deep_forced_eval.py:115,
                                                           # snapshot_forced_eval.py:193
    THRESHOLD_METHOD = 'control-one-false-alarm'           # R-DEEP-FORCED-THRESHOLDS-ADOPTED (values re-derived per run;
                                                           # R-GREGG-20261011-KEEP-8767-THRESHOLDS-AT-RERUN)
    COMPLETENESS_T = {'deep': (4.0, 4.5, 5.0, 5.5, 6.0, 7.0), 'snapshot': (4.5, 5.0, 5.5, 6.0)}   # S/N; MIRROR deep :130, snap :288
    COMPLETENESS_A = {'deep': (4, 5, 6, 7, 8, 10), 'snapshot': (5, 6, 7, 8)}                       # sigma; MIRROR deep :132, snap :290
    SURVEY_CELLS = {'snapshot': 402}                       # cells of the snapshot survey (survey factor); snapshot_forced_eval.py:208
    KINDS = {'snapshot': ('sb', 'wb')}                     # subbands and widebands evaluated separately, never pooled
                                                           # (INCIDENT-SNAPSHOT-FORCED-PHOTOMETRY-RAN-WITHOUT-WIDEBAND); --kind :209
    EVAL_PROCS = {'snapshot': 1}                           # --nproc; outputs identical at any value (ledger 1987; production 24 / 12)
    EVAL_DIR = {'sb': 'eval_{tag}', 'wb': 'eval_wb_{tag}'}   # production names (eval_20261007, eval_wb_20261007)
    REFUSED_CELLS = {'snapshot': '/lustre/gh/main/exopipe_ops/snapshot_forced_refused_cells_20261007.csv'}   # pinned input
                                                           # 'cell,kinds,reason', 4 rows (DECISION-FORCED-CORRUPT-CUTOUT-CELLS-REFUSED)
    REFUSED_FILE = 'refused_cells_{kind}_{tag}.csv'        # per-kind 'cell,reason' list passed to the engine (reserve :138-147 names)
    ZONE_FLAGS_FILE = 'zones_recomputed_{tag}.csv'         # the Z1 recomputation of both kinds (reserve :159, --write)
    DEEP_SEARCH_PIN = {'snapshot': '/lustre/gh/main/phase3/deep_search_refusals/Run_P3S5_pin_20261213T013826Z/deep_search_pin.csv'}
                                                           # pinned input of tier rule 3 (RULINGS-GREGG-20261008-TIER3-FREEZE-B2-
                                                           # RECHAIN-LABELS); MIRROR phase3_tier_rules.py:37
    THRESHOLD_ROWS = {'deep': 4, 'snapshot': 8}            # rows of thresholds.csv: sample x Stokes (x tier for snapshot);
                                                           # deep_forced_eval.py:93-94; snapshot_forced_reserve_20261007.sh:161
    THRESHOLD_CLASSES = {'snapshot': (('V', 'I'), ('10s', '1min'))}   # thresholds.csv of a snapshot evaluation: one row per
                                                           # (sample, Stokes, tier) of the samples the evaluation's cutout
                                                           # generation measured (serve.FORCED_GENERATIONS; an unknown generation
                                                           # refuses), restricted to the evaluation's own --samples when its record
                                                           # names them, x these Stokes x tiers; a
                                                           # missing class refuses (the engine records no dropped class). It
                                                           # replaces the fixed 8 rows (THRESHOLD_ROWS['snapshot'], HWJ + 10 pc)
                                                           # since LPT is measured (2026-11-18): 12 rows
    SNAPSHOT_FWHM_ARCMIN = {18: 44.9, 27: 29.9, 36: 22.4, 46: 17.6, 55: 16.3, 64: 13.6, 73: 11.9, 82: 10.6}   # arcmin at MHz,
                                                           # interpolated; MIRROR phase3_snapshot_astro.py:50 (FWHM_ARCMIN)
    SNAPSHOT_BAND_REP_MHZ = {'Red': 27, 'Green': 50, 'Blue': 73}   # MIRROR phase3_snapshot_astro.py:52 (BAND_REP_FREQ)
    SNAPSHOT_SITE_LAT_DEG = 37.2398                        # deg, the zone metric's phase centre; MIRROR phase3_snapshot_astro.py:54
    PNG_DPI = {'deep': 110}                                # exceedance.png (display product); MIRROR deep_forced_eval.py:185
    CONTENT_TEST_PROCS = 8                                 # processes of the Z1 / S content tests of a snapshot evaluation
                                                           # (production 24, reserve :170); orchestration only
    PROTECTED_KEYS = ('THRESHOLD_GRID', 'HIST_EDGES', 'LIST_SNR', 'THRESHOLD_METHOD', 'COMPLETENESS_T', 'COMPLETENESS_A',
                      'REFUSED_CELLS', 'DEEP_SEARCH_PIN', 'THRESHOLD_ROWS', 'THRESHOLD_CLASSES', 'SNAPSHOT_FWHM_ARCMIN',
                      'SNAPSHOT_BAND_REP_MHZ', 'SNAPSHOT_SITE_LAT_DEG', 'PNG_DPI')
    RULED = {'THRESHOLD_GRID': 'IMPLEMENTED-FORCED-THRESHOLD-GRID-TO-SN-59.95-AND-NAN-NOTE-Q5',
             'THRESHOLD_METHOD': ('R-DEEP-FORCED-THRESHOLDS-ADOPTED', 'R-GREGG-20261011-KEEP-8767-THRESHOLDS-AT-RERUN'),
             'KINDS': 'INCIDENT-SNAPSHOT-FORCED-PHOTOMETRY-RAN-WITHOUT-WIDEBAND',
             'REFUSED_CELLS': 'DECISION-FORCED-CORRUPT-CUTOUT-CELLS-REFUSED',
             'DEEP_SEARCH_PIN': 'RULINGS-GREGG-20261008-TIER3-FREEZE-B2-RECHAIN-LABELS',
             'SURVEY_CELLS': 'IMPLEMENTED-SNAPSHOT-FORCED-PHOTOMETRY-STAGES-1-2-HWJ-10PC'}


class photometry_cutouts(_Section):
    """The photometry cutout product of every tier and the stages that write it. Snapshot (10 s): written per hour by
    `search --tier snapshot` into photometry.CUTOUT_ROOTS['snapshot'] (phase3_snapshot_cutouts.write_cutouts in place; search_snapshot.
    CUTOUTS_ON switches it, CUTOUT_SUBDIR names its scratch root under --out in the refactor window) and REGENERATED from the
    consolidated flow cubes by `photometry --tier snapshot --stages cutouts` (the search's own path, in place:
    phase3_snapshot_search.py / phase3_snapshot_group_search.py --cutouts-from-cubes; the production campaign
    snapshot_cutout_regen_20261025.sh, _wb_20261025.sh). Deep and 10-minute: `photometry --tier deep|sublst --stages cutouts`
    (photometry_tier_cutouts_20261025.py in place) and `--stages cutmeasure` (photometry_tier_forced_20261026.py in place).
    Every stage writes into a generation root (--cutout-root / --tier-out), never a retired one, through a staging directory of
    the unit; the SERVED roots (photometry.CUTOUT_ROOTS / TIER_FORCED_ROOTS) only with --in-place, the measurement on the new
    cutouts chained in the same invocation (review F4: production's rule is a new root, never over the existing product).
    Content tests owned here (classes photometry_cutout, photometry_cutout_manifest, photometry_tier_npz,
    photometry_tier_manifest), run on the staged files before anything reaches the root and again once placed. Keys marked
    MIRROR are literals of the in-place code (PROTECTED)."""
    CUT_DEG = 5.0                      # deg, cutout side (R-CUTOUT-5DEG-RERULED); MIRROR phase3_snapshot_cutouts.py:30
    MIN_EL_DEG = 20.0                  # deg at the cell's mid-time (the search domain is 30); MIRROR :31
    MERGE_ARCMIN = 1.0                 # arcmin; list entries of one name within it are one object (one file), entries further
                                       # apart each take the name + their J-tag (clv15 8f2126b); MIRROR :32
    PLANETS = ('jupiter', 'saturn', 'uranus', 'neptune')   # SolarSystem sample at per-frame ephemeris positions; MIRROR :34
    PLANET_EPHEM_QUANTUM_MIN = 1       # minutes; ephemeris at the frame's own UTC minute, cached per (body, minute) (clv15
                                       # 0cac4e9, Gregg 2026-12-11 ruling item 12; was 10: order-dependent); MIRROR :109
    PLANET_SITE = (37.2398, -118.2817, 1183.0)   # lat deg, lon deg, height m of the planets (B-42 unanswered); MIRROR :66
    TIMES_COLUMNS = ('ts', 'date_obs', 'admitted', 'global_rms_jyb', 'ra_deg', 'dec_deg', 'target_x', 'target_y')   # :211-218
    HEADER_CARDS = ('OBJECT', 'SAMPLE', 'LST', 'DATE', 'BAND', 'STOKES', 'CELL', 'UTCSTART', 'TARGRA', 'TARGDEC', 'CUTDEG')  # :205-208
    CUTOUT_HDUS = 2                    # HDUs of one 10-s cutout file, the cube and TIMES (write_cutouts); MIRROR :223
    SETTLE_WORKERS = 4                 # threads settling the staged cutouts (steps_cutouts.settle_staged: fsync, size, holes)
    # the production package the group search imports its deep-rule exclusion reader from (coadd_full_pipeline.load_exclusions /
    # is_excluded; phase3_snapshot_group_search.regen_group_cutouts :488-490, MIRROR); cutouts_probe.py reads it the same way
    GROUP_EXCLUSION_ROOT = '/lustre/gh/main/exopipe'
    # ---- the tier cutouts (photometry_tier_cutouts_20261025.py, MIRROR): file tier token per step tier, the TIMES columns (the
    #      5th is 'searched' for 10min, 'deep_refused' for deep: :189-199), the header cards (:181-188), the REFERENCE extension
    #      of fixed targets (:201-203), and the inputs the tool reads by literal path (:46-48; the step refuses --src-run / --run
    #      naming another deep run: the tool cannot be pointed elsewhere)
    TIER_TOKEN = {'deep': 'deep', 'sublst': '10min'}
    TIER_TIMES_COLUMNS = {'deep': ('night', 'key', 'date_obs', 'mjd_mid', 'deep_refused', 'cut_rms_jyb', 'ra_deg', 'dec_deg',
                                   'target_x', 'target_y', 'source'),
                          'sublst': ('night', 'key', 'date_obs', 'mjd_mid', 'searched', 'cut_rms_jyb', 'ra_deg', 'dec_deg',
                                     'target_x', 'target_y', 'source')}
    TIER_HEADER_CARDS = ('OBJECT', 'SAMPLE', 'LST', 'BAND', 'STOKES', 'TARGRA', 'TARGDEC', 'CUTDEG', 'TIER', 'NPLANES', 'MODEL')
    TIER_DEEP_RUN = '/fast/gh/main/phase3/Run_P3S5'             # MIRROR :46 DEEP: the tool's literal, the deep run's
                                                                # real directory (paths.TRANSIENTS_ROOT/Run_P3S5 links
                                                                # here until serve --stages convert moves it; then the
                                                                # tool is given the run's work directory:
                                                                # lib/photometry/steps_cutouts.tier_deep_run)
    TIER_TENMIN_ROOT = '/lustre/gh/main/phase3/sublst/tenmin_root_x2'   # MIRROR :47 TROOT (<cell>/frames.csv sub_path)
    TIER_TENMIN_SEARCH = '/lustre/gh/main/phase3/sublst/search_B'      # MIRROR :48 SB (searched windows: v_deep_images.csv)
    # ---- regeneration of the 10-s cutouts (snapshot_cutout_regen_20261025.sh :29-32, _wb_20261025.sh :28-41): the engines'
    #      completion and refusal texts (phase3_snapshot_search.regen_cutouts :1414, main :1824-1831; group search
    #      regen_group_cutouts :469-511, main :531); exit 3 = excluded by data_decisions (an outcome, never a failure)
    REGEN_DONE_SUBBAND = 'CUTOUTS-REGEN '
    REGEN_DONE_WIDEBAND = 'CUTOUTS-REGEN-WIDEBAND '
    REGEN_EXCLUDED_RC = 3
    # ---- AD HOC 10-s CUTOUTS BY THE STAMP METHOD (Gregg 2026-11-21, R-GREGG-20261121-THREE-DECISIONS-APPROVED item 2; the snapshot
    #      chat's test RESULT-20261119-10S-STAMP-READ-TEST-*): a --targets run cuts a SUBBAND with photometry.ENGINE_V2
    #      ['cutouts_stamp'] - per target a crop, the hour median over the crop, the production write_cutouts - reading frame
    #      admission and per-frame rms from the generation's own cutout of the (cell, subband) under STAMP_REFERENCE_ROOT, which
    #      the engine re-cuts and must reproduce pixel for pixel before it cuts the targets (refused otherwise). Without a
    #      current reference - no flux-scale record <root>/_fluxscale/<sb>/<cell>_<sb>_fluxscale.json, a cube or a production
    #      module changed since it, no fixed-target cutout - the engine writes nothing (STAMP_NO_REFERENCE_RC) and the unit is
    #      cut by the regeneration engine, as before. Widebands of a --targets run keep the group search's path: generation 6
    #      holds no wideband cutouts (FINDING-20261117-WIDEBAND-REWEIGHTING-ON-RESCALED-CUBES-VS-RULING)
    STAMP_REFERENCE_ROOT = '/lustre/pipeline/exopipe/phase3/photometry_gen6'
    STAMP_DONE = 'STAMP-CUTOUTS '
    STAMP_NO_REFERENCE_RC = 4       # the stamp engine's exit when generation 6 holds no current reference of the (cell, subband)
                                    # (no flux-scale record, a cube or a production module changed since, no fixed-target cutout):
                                    # nothing written, the step cuts the unit with the regeneration engine; MIRROR stamp_engine.py
    # ---- the stage's own layout (orchestration): a unit stages its files in <root>/<STAGING_SUBDIR>/<run id>/<unit>/ (the
    #      same filesystem: placement is os.replace) with its manifest <MANIFEST_SUBDIR>/<tier token>/<unit key>.csv (one row
    #      per file: sha256, bytes), passes the content tests there, then is placed: every file the placement replaces (and,
    #      with --fresh, every stale / orphan file) first moves to <root>/<QUARANTINE_PREFIX><run id>/ with a sha256 manifest
    #      (never deleted); a failure after that moves the placed files back to the staging directory and the quarantined
    #      ones back in place, so a refused unit leaves the root as it was (review F2). cutmeasure: the same for the npz and
    #      forced_manifest.csv it replaces, under <tier forced root>/<FORCED_QUARANTINE_PREFIX><run id>/
    STAGING_SUBDIR = '_staging'
    MANIFEST_SUBDIR = '_manifest'
    MANIFEST_COLUMNS = ('file', 'sha256', 'bytes', 'sample', 'object', 'stokes')
    QUARANTINE_PREFIX = 'quarantine_superseded_cutouts_'
    FORCED_QUARANTINE_PREFIX = 'quarantine_superseded_tier_forced_'
    # ---- content tests (CUTOVER_READINESS 'Content test of the wideband cutouts' and the regeneration's own test,
    #      snapshot_cutout_regen_20261025_test.py): identity of every cutout with its cube at IDENTITY_TOL x the cutout's robust
    #      rms (:30 TOL), float32 rounding allowed at each pixel's own magnitude (:205, 2 x eps32); a wideband plane rebuilt from
    #      the member cubes and the job's member table, whose '%.6g' weights bound the rebuilt stack S by WEIGHT_REL_PRECISION x
    #      (A + |S|), A = sum w |member| / sum w, per pixel (:116-137; bd8bf26 - never by the stack's magnitude alone)
    IDENTITY_TOL = 1e-3
    EPS32_FACTOR = 2.0
    WEIGHT_REL_PRECISION = 5e-6
    MANIFEST_HASH_FILES = 8            # files per manifest whose sha256 the content test recomputes (all sizes are checked)
    TIER_RECUT_SEED = 20261025         # photometry_tier_cutouts_20261025.content_test :214 (one random plane per file)
    PROTECTED_KEYS = ('CUT_DEG', 'MIN_EL_DEG', 'MERGE_ARCMIN', 'PLANETS', 'PLANET_EPHEM_QUANTUM_MIN', 'PLANET_SITE',
                      'STAMP_REFERENCE_ROOT', 'STAMP_DONE', 'STAMP_NO_REFERENCE_RC', 'CUTOUT_HDUS', 'GROUP_EXCLUSION_ROOT',
                      'TIMES_COLUMNS', 'HEADER_CARDS', 'TIER_TOKEN', 'TIER_TIMES_COLUMNS', 'TIER_HEADER_CARDS', 'TIER_DEEP_RUN',
                      'TIER_TENMIN_ROOT', 'TIER_TENMIN_SEARCH', 'REGEN_DONE_SUBBAND', 'REGEN_DONE_WIDEBAND', 'REGEN_EXCLUDED_RC',
                      'IDENTITY_TOL', 'EPS32_FACTOR', 'WEIGHT_REL_PRECISION', 'TIER_RECUT_SEED')
    RULED = {'CUT_DEG': 'R-CUTOUT-5DEG-RERULED', 'PLANETS': 'REQUEST-PHOTOMETRY-CUTOUT-PRODUCT-HWJ-10PC-SOLARSYSTEM',
             'WEIGHT_REL_PRECISION': 'CONTENT-TEST-WIDEBAND-FIRST-ORDER-ROUNDING-BOUND-22H-20250817-BLUE-20261026'}


class photometry_campaign(_Section):
    """A cutout generation run as one campaign: `photometry --tier snapshot --campaign` (lib/photometry/campaign.py; port of the
    generation-6 drivers exopipe_ops/gen6_20261117/: gen6_build_jobs_DRAFT.py, gen6_cutout_regen_DRAFT.sh, gen6_space_ok.sh,
    gen6_forced_stage1*_DRAFT.sh, gen6_stage1_wb_no_wideband_20261122.py, gen6_complete_check_20261122.py; plan
    GEN6_PORT_PLAN_20261123.md pull request 4). The campaign lists its (cell, band) units itself from the flow cubes, pins the
    engine code at its start, checks the space before each unit and yields to the recorders' I/O guard; stage 1 of a cell runs
    per band kind once every cutouts unit of that kind is terminal. The generation written is THIS section's GENERATION, never
    the served one (photometry.GENERATIONS['snapshot']; a campaign writes a new generation, the serve switch is the serve step's)."""
    # ---- the generation written (spec discrepancy 3 of the plan, decided 2026-11-23): both roots derive from one value.
    #      Generation 6 is served since 2026-11-27 (photometry.GENERATIONS['snapshot']), so CP-GEN refuses this value: the
    #      next campaign names its generation (--generation, or this key); none is planned
    GENERATION = 'gen6'
    GENERATION_RE = r'^gen\d+$'
    CUTOUT_ROOT_FMT = '/lustre/pipeline/exopipe/phase3/photometry_{generation}'     # gen6: gen6_cutout_regen_DRAFT.sh ROOT
    STAGE1_DIR_FMT = 'stage1_{generation}'      # <--out>/<this>; gen6: /lustre/gh/main/phase3/snapshot_forced/stage1_gen6
    # stage 1 per band kind (gen6_forced_stage1_DRAFT.sh SF_MANIFEST default, gen6_forced_stage1_wb_DRAFT.sh :14): one merged
    # manifest per kind in <stage1>/<cell>/, so a kind's measurement never rewrites the other kind's rows
    STAGE1_MANIFEST = {'sb': 'forced_manifest.csv', 'wb': 'forced_manifest_wb.csv'}
    RECORD_SUBDIR = '_campaign'                 # <out>/_records/photometry/_campaign/<generation>_<run id>.json: the campaign's
                                                # start record (roots, unit list, exclusions, held, code pin, space)
    # ---- the engine code pinned for the whole campaign (gen6_cutout_regen_DRAFT.sh :40, :51-53: md5 of the engines at the pass
    #      start; a change stops the pass). The engines of these photometry.ENGINE / ENGINE_V2 keys and the files beside the
    #      subband engine named here; the modules each engine child imported (its code fingerprint, core/legacy.run) join the
    #      pin when first seen
    PIN_ENGINES = ('cutouts_subband', 'cutouts_wideband', 'cutouts_probe', 'cutouts_stamp')
    PIN_SIBLINGS = ('phase3_snapshot_cutouts.py',)
    # ---- space before each unit (gen6_space_ok.sh): the run user's Lustre quota headroom (bytes AND files; `lfs quota -q -u`)
    #      and the file system's free space (the filesystem_summary line of `lfs df`). Below a floor, or unreadable: the unit
    #      refuses and every later unit of the campaign too (gen6: gen6_regen_STOP, no new claim)
    SPACE_FILESYSTEM = '/lustre'
    LFS = 'lfs'
    LFS_TIMEOUT_S = 120
    QUOTA_MIN_FREE_BYTES = 2 * 2 ** 40          # 2 TiB of the run user's block quota (gen6 2147483648 KiB)
    QUOTA_MIN_FREE_FILES = 200000               # files of the run user's inode quota
    FS_MIN_FREE_BYTES = 120 * 10 ** 12          # 120 TB free on the file system (gen6 117187500000 KiB)
    RECHECK_S = 0                               # s: the cli's space gate (core/space.Gate, these floors) reads before EVERY
                                                # unit of a campaign, as gen6_space_ok.sh did; the campaign reads none itself
    # ---- the recorders' I/O guard (gen6_cutout_regen_DRAFT.sh, gen6_forced_stage1_DRAFT.sh): before each unit and each stage-1
    #      cell, wait while this host's stop file has a line starting with IO_GUARD_STOP_PREFIX or the alert file exists. A
    #      yield, not a gate: nothing is refused; polled every IO_GUARD_POLL_S ({ops} = paths.OPS_ROOT, {host} = this host)
    IO_GUARD_STOP_FILE = '{ops}/sublst_stack_STOP_{host}'
    IO_GUARD_STOP_PREFIX = 'io_guard'
    IO_GUARD_ALERT_FILE = '{ops}/io_guard_ALERT'
    IO_GUARD_POLL_S = 60
    # ---- the complete-when content test (campaign.check; gen6_complete_check_20261122.py): the checks a done cutouts record
    #      must carry as passed - every unit; per band kind (sb subband, wb wideband); per Stokes the engine counted cutouts for
    #      ({stokes} = V, I); a subband of the generation-5 comparison sample (meta generation5_sample, set only in records
    #      written before check (b) was retired on 2026-11-29) per such Stokes - and the outputs it must hold, exactly one of
    #      each class (steps_cutouts: W1/W2 settle and count, I1 identity, CM1/CM2 the
    #      manifest, GP the cubes unchanged inside the placement, GA/GB/GC/GW the generation checks, fs1 the flux-scale record)
    COMPLETE_CHECKS = ('photometry_cutout_manifest.W1_fsync_size', 'photometry_cutout_manifest.W2_count',
                       'photometry_cutout_manifest.CM1_files', 'photometry_cutout_manifest.CM2_one_per_key',
                       'photometry_cutout_manifest.GP_cubes_unchanged')
    COMPLETE_KIND_CHECKS = {'sb': ('photometry_cutout_manifest.GA_fluxscale_record_V', 'photometry_cutout_manifest.GA_fluxscale_record_I',
                                   'photometry_fluxscale_record.fs1_record'),
                            'wb': ()}
    COMPLETE_STOKES_CHECKS = {'sb': ('photometry_cutout_manifest.I1_identity_{stokes}', 'photometry_cutout_manifest.GC_targets_{stokes}'),
                              'wb': ('photometry_cutout_manifest.I1_identity_{stokes}', 'photometry_cutout_manifest.GW_weights_{stokes}')}
    COMPLETE_GEN5_CHECKS = ('photometry_cutout_manifest.GB_generation5_{stokes}',)
    COMPLETE_OUTPUTS = {'sb': ('photometry_cutout_manifest', 'photometry_fluxscale_record'), 'wb': ('photometry_cutout_manifest',)}
    # ---- GAPS (R-GREGG-20261027-LSRECON-SCALE-BOUND-0P5-2P0-LEVEL-REFUSALS-STAY-GAPS-55MHZ-06H-R0-N-MINUS-1, verbatim
    #      "Refusals by the large-scale level test stay refused, as gaps, never forced"): a unit whose INPUTS a gate refused is a
    #      recorded gap - terminal, listed by the complete-when check (COMPLETE with N gaps), never rerun into a pass. Refused
    #      (status refused) by these codes, the reason holding the text given (None: any): the gap holds its cell's stage 1 of
    #      that band kind (C-FLUXSCALE before the engine: a verdict on the cubes - not rescaled, off its rescale record, V != I,
    #      an ambiguous record, no record; C-FLUXSCALE-READ, records or a header unreadable, is operational and no gap).
    #      No input by these codes: a gap that holds nothing (C-NOCUBE: a flow cube gone since the unit list). Every
    #      other refusal (output and content checks C-WRITE C-COUNT C-NAMES C-IDENTITY C-GENCHECK C-CONTENT C-PLACE C-STALE, the
    #      flux-scale re-checks after the cut, C-ENGINE, PHOT-EXCL-*, CP-*), an error or a missing record is incomplete.
    #      C-EXCLUDED and C-NOCUT whose engine counts promise no file (the night rule) are no gaps: terminal, no cutout
    GAP_REFUSED = {'C-FLUXSCALE': 'the engine not started'}
    GAP_NOINPUT = ('C-NOCUBE',)
    RULED = {'GAP_REFUSED': 'R-GREGG-20261027-LSRECON-SCALE-BOUND-0P5-2P0-LEVEL-REFUSALS-STAY-GAPS-55MHZ-06H-R0-N-MINUS-1',
             'GAP_NOINPUT': 'R-GREGG-20261027-LSRECON-SCALE-BOUND-0P5-2P0-LEVEL-REFUSALS-STAY-GAPS-55MHZ-06H-R0-N-MINUS-1'}


class photometry_phase2(_Section):
    """The DORMANT Phase 2 sample photometry and Phase 2 flux-scale QA (lib/photometry/cutout.py, solar_system_cutout.py,
    flux_check_cutout.py after the pure git mv 4bccd14). Phase 1/2 import them; exopipe3 does not run them in the window
    (B-33 unanswered: today's code kept). MIRROR keys of those modules, PROTECTED until their edit commit."""
    DETECTION_SIGMA = 5.0              # free-peak detection routing (B-03 interim); MIRROR cutout.py:135, solar_system_cutout.py:90
    MIN_ELEVATION_DEG = 30.0           # deg at DATE-OBS + DURATION/2 (no ruling found; B-40); MIRROR cutout.py:136
    FIT_SIGMA_THRESHOLD = 5.0          # imfit only at peak >= 5 sigma (B-01); MIRROR cutout.py:142
    CUTOUT_DEG = 2.0                   # deg; MIRROR cutout.py:141, flux_check_cutout.py:30
    DEFAULT_BEAM_ARCSEC = 300.0        # arcsec when BMAJ is absent; MIRROR cutout.py:140
    SOLAR_SYSTEM_BODIES = ('moon', 'mercury', 'venus', 'mars', 'jupiter', 'saturn', 'uranus', 'neptune')   # MIRROR
                                       # solar_system_cutout.py:84-87
    EPHEMERIS = 'de432s'               # first of the import-time chain de432s -> jpl -> builtin; MIRROR solar_system_cutout.py:43-53
    WIDEBAND_NOMINAL_MHZ = {'Red': 30.0, 'Green': 52.0, 'Blue': 74.0, 'Full': 51.5}   # MHz written for wideband rows; MIRROR
                                       # solar_system_cutout.py:622
    FLUXCHECK_SEARCH_RADIUS_DEG = 0.25 # deg; MIRROR flux_check_cutout.py:31
    FLUXCHECK_MIN_ELEVATION_DEG = 20.0 # deg at DATE-OBS (start); MIRROR flux_check_cutout.py:32
    FLUXCHECK_SITE = (37.2398, -118.2817, 1200.0)   # lat deg, lon deg, height m; MIRROR flux_check_cutout.py:33 (B-42)
    FLUXCHECK_PIVOT_MHZ = 150.0        # MHz; MIRROR flux_check_cutout.py:51
    # The SH calibrator coefficients (flux_check_cutout.py:39-46) stay in the module: they differ from
    # pipeline_config.CALIB_DATA for 5 of 6 calibrators (inventory pkg-misc 4.8); B-33 decides. Not copied here.
    PROTECTED_KEYS = ('DETECTION_SIGMA', 'MIN_ELEVATION_DEG', 'FIT_SIGMA_THRESHOLD', 'CUTOUT_DEG', 'DEFAULT_BEAM_ARCSEC',
                      'SOLAR_SYSTEM_BODIES', 'EPHEMERIS', 'WIDEBAND_NOMINAL_MHZ', 'FLUXCHECK_SEARCH_RADIUS_DEG',
                      'FLUXCHECK_MIN_ELEVATION_DEG', 'FLUXCHECK_SITE', 'FLUXCHECK_PIVOT_MHZ')
    RULED = {'FIT_SIGMA_THRESHOLD': 'B-01', 'DETECTION_SIGMA': 'B-03'}


class photometry_fluxscale(_Section):
    """The FLUX-SCALE GATE of the 10-s cutout regeneration from the rescaled flow cubes and its content checks (lib/photometry/
    fluxscale.py, tests_fluxscale.py; ported from the generation-6 drivers exopipe_ops/gen6_20261117/gen6_cube_gate_DRAFT.py,
    gen6_wb_regen_DRAFT.sh :42-45, gen6_cutout_regen_test_DRAFT.py (a)(c) and gen6_wb_test_DRAFT.py (w), check (b) retired
    2026-11-29; FINDING-20261112-FORCED-SNAPSHOT-PHOTOMETRY-FRAME-UNITS, RESULT-20261117-GEN6-PROBE-CUTOUTS-FROM-RESCALED-CUBES).
    A (cell, subband) is cut only when each Stokes cube carries the HDU-0 card FSAPPLD (the hour-band flux factor divided out of
    its pixels), that FSAPPLD equals the factor RECORDED for the cube within FSAPPLD_TOL, and the V and I factors agree within it:
    the record is the cube's newest row (by utc) in the rescale RESULTS_<host>.csv files of RESCALE_RESULTS_DIR, else its 'done'
    row with a factor in the newest rescale plan (RESCALE_PLAN_RE) that lists it; no record refuses. A wideband group is cut only
    when every member subband it reads passes the same check. After placement the cubes are checked again (same path, size,
    mtime, FSAPPLD) and the flux-scale record <root>/SIDECAR_SUBDIR/<sb>/<cell>_<sb>_fluxscale.json is written (the stamp engine
    reads it, stamp_engine.fluxscale_record). Paths of the ops records are relative to paths.OPS_ROOT."""
    FSAPPLD_TOL = 2e-6                 # |FSAPPLD - recorded| and |V - I| bound (clv15 phase3_snapshot_cube.py:197-199,
                                       # snapshot_cube_rescale.py:125; gen6_cube_gate_DRAFT.py TOL)
    STOKES = ('V', 'I')                # the cubes of one (cell, subband)
    RESCALE_RESULTS_DIR = 'snapshot_cube_rescale_results'     # relative to paths.OPS_ROOT; one directory, listed (never walked)
    RESCALE_RESULTS_RE = r'^RESULTS_.+\.csv$'                 # one file per host that ran snapshot_cube_rescale.py
    RESCALE_PLAN_RE = r'^snapshot_cube_rescale_plan_2026.*\.csv$'   # in paths.OPS_ROOT; names sort by date (a newer plan wins)
    HEADER_CHUNK = 65536               # bytes per positioned header read (INCIDENT-20261117-GEN6-GATE-DRYRUN-LUSTRE-READAHEAD-460GB:
                                       # astropy's sequential header reads let the Lustre client read ahead ~67 MB per cube)
    HEADER_MAX_CHUNKS = 50             # a header longer than this many chunks is unreadable
    SIDECAR_SUBDIR = '_fluxscale'      # MIRROR stamp_engine.fluxscale_record (not a sample name: no reader globs it)
    # ---- check (b), the comparison with generation 5, is retired (2026-11-29, R-GREGG-20261129-GEN5-PER-NIGHT-DELETE-GO-AND-
    #      CHECK-B-RETIRE: the gen5-vs-gen6 validation is done; the generation-5 per-night cutouts it read are deleted)
    CUBE_MANIFEST = 'MANIFEST.txt'     # <cube root>/<cell>/MANIFEST.txt; a generation job needs a line starting COMPLETE_PREFIX
    COMPLETE_PREFIX = 'COMPLETE'
    # ---- check (w): the wideband member weights recomputed independently (gen6_wb_test_DRAFT.py W_SAMPLE, W_TOL): on
    #      WEIGHT_SAMPLE_FRAMES wideband frames spread over the hour, every member row's weight = 1 / (F x central rms^2) of the
    #      member frame (F = the member cube's HDU-0 FSAPPLD; the rms is 1.4826 x MAD over the central RMS_CENTRAL_FRAC of the
    #      frame area, NaN below RMS_MIN_PIXELS finite pixels, after the identity dewarp) within WEIGHT_REL_TOL (the table
    #      carries 6 significant digits)
    WEIGHT_SAMPLE_FRAMES = 12
    WEIGHT_REL_TOL = 2e-5
    RMS_CENTRAL_FRAC = 0.25            # MIRROR phase3_snapshot_search.central_rms frac
    RMS_MIN_PIXELS = 1000              # MIRROR phase3_snapshot_search.central_rms
    PROTECTED_KEYS = ('FSAPPLD_TOL', 'STOKES', 'RESCALE_RESULTS_DIR', 'RESCALE_RESULTS_RE', 'RESCALE_PLAN_RE', 'SIDECAR_SUBDIR',
                      'RMS_CENTRAL_FRAC', 'RMS_MIN_PIXELS')
    RULED = {'WEIGHT_REL_TOL': 'R-GREGG-20261118-WIDEBAND-WEIGHTS-ON-RESCALED-CUBES-KEEP-RULING',
             'WEIGHT_SAMPLE_FRAMES': 'R-GREGG-20261118-WIDEBAND-WEIGHTS-ON-RESCALED-CUBES-KEEP-RULING',
             'FSAPPLD_TOL': 'RESULT-20261117-GEN6-PROBE-CUTOUTS-FROM-RESCALED-CUBES'}
