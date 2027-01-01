"""What v2 asks of the GPU engine of Phase 1 (gsi's band-hour worker with TTCalX), in one place: read by night_plan.py, which
writes it into every plan file, and by the engine step. Design: STEP5B_GPU_PHASE1_DESIGN_20261130.md R3, approved by Gregg
2026-12-27. The commits stay None until Gregg signs the peel and the imaging off; no plan for the real engine is written before.
"""
# The engine's pinned versions: full git commits of the gsi and TTCalX repositories.
# TTCalX: the imager that Gregg signed off (aeca537, 2026-12-29; its corrected large-scale step afb6866, 2026-12-30), with the limit
# on the shortest baseline in every image (MIN_BASELINE_M; 2026-12-30 and 2027-01-01). Its options for weights by count and for exactly
# repeatable gridding stay off.
# The commit also carries peel code that he has not signed off: the final one is a merge with the signed-off peel and calibration.
GSI_COMMIT = None
TTCALX_COMMIT = '51f7f5c0111c41713e492ed4e1f14fd2af6819c0'

# The instant a measurement set's visibilities are taken to belong to, 'start' or 'middle' of each integration: one switch for
# all programs, made at the signed-off versions (Gregg 2026-12-26). A calibration table made with the other one is refused.
TIME_CONVENTION = 'start'

# The peel settings v2 insists on, by the engine's own names (pipeline.yaml, section peel); the others are those of the
# engine's template at the pinned commit. The engine never starts without both guards (Gregg 2026-12-22). peel_fast is the
# template's faster rearrangement of the peel; it has no uv-mask guard, and the engine refuses the two together. The peeling
# solutions are kept for every hour: the diffractive scale is measured from them, and the engine's count of peeled sources, which
# the engine gate requires, comes with them.
# flag_zero: lost packets arrive as exact zeros without a flag; the engine flags them before the peel (its own default is off).
# rfi: the peel's own solution for the emitter on the ground, on in the engine's template. Its free gains per antenna and channel
# take flux from every source in the sky: 0.9 % (82 MHz) to 1.8 % (41 and 73 MHz) in the sets where the guards accept it.
PEEL = {'maxiter': 5, 'residual_guard': True, 'guard_uvmask': True, 'flag_zero': True, 'peel_fast': False, 'rfi': False,
        'save_solutions': 'sky'}
MUST_BE = {'residual_guard': True, 'guard_uvmask': True, 'flag_zero': True, 'rfi': False}      # or no plan is made and no engine started


def not_as_ruled(peel):
    """'<setting> is not on', of every setting of MUST_BE that peel (settings, or a plan's) does not have as it must be"""
    return ', '.join(f'{k} is not {"on" if v else "off"}' for k, v in MUST_BE.items() if peel.get(k) is not v)


# Parts of the engine that stay off until Gregg turns them on.
SWITCHES = {'located_sources': False, 'ground_term': False, 'own_hour_v_mean': False}

# Which of the plan's flags before the peel the pinned engine applies, and records in its provenance.json as flags_before_peel:
# {name: {'list_sha256': the plan's, 'sets': number of sets flagged}}, which engine_gate.py requires. Set together with the
# commits. The step refuses to start the engine for a plan with a flag that it would ignore.
FLAGS_APPLIED = {'line_channels': False, 'known_bad_baselines': False, 'realtime_flags': False}

# Antennas turned about the vertical (wind) stay out of Stokes V, on new and archived nights alike, and out of Stokes I (Gregg
# 2026-12-30): night_plan.py adds them to the hour's bad antennas. Which ones, each night's own calibration says; no list is kept
# (Gregg 2026-12-29). They are named to the engine as well, for the card on Stokes V. Whether the pinned engine can leave antennas out of
# Stokes V (its setting imaging.v_exclude_antennas, card VANTOUT on every Stokes V image). Set together with the commits; until
# then the step refuses to start the engine for a plan that names some.
V_EXCLUDE_APPLIED = False

# The hourly recipe of the imager (second tapered pass, untapered images with a large-scale step, diffuse images; signed off by Gregg
# 2026-12-29) starts from a sky map of the subband, which sky_prior.py makes for the hour from the files in these two folders. The
# plan holds the checksums that the folders' lists (SHA256SUMS) give. 13 MHz has no map and is imaged without the recipe.
SKY_MAPS = '/lustre/gh/main/catalogs/mmode_filled_maps_1p13_20261220'
SKY_MODEL = '/lustre/gh/main/catalogs/lwa1_lfss/lfsm'
# {subband: meters}: baselines shorter than this stay out of every image of the subband (10 s, 10 min, 1 h; tapered or not; Stokes I and
# V): each of them carries a constant signal of its own that is not the sky, and above 55 MHz they alone measure the largest scales. A
# subband that is not named uses every baseline. Calibration, peeling and the kept hour have all baselines. Rulings
# R-GREGG-20261230-SEVEN-METER-PAIR-LIMIT-46-TO-82-MHZ-APPROVED and RULING-20270101-7-M-BASELINE-LIMIT-APPLIES-TO-ALL-IMAGES-....
MIN_BASELINE_M = {'46MHz': 7, '50MHz': 7, '55MHz': 7, '59MHz': 7, '64MHz': 7, '69MHz': 7, '73MHz': 7, '78MHz': 7, '82MHz': 7}
# {subband: degrees}: the size (full width at half maximum) of a smooth structure of which one hour's own data measure 80 percent in the
# recipe's untapered and diffuse images; of a larger one more comes from the starting map. 30 is the largest size tested. Injected into
# the visibilities of LST 04h 2026-12-30 at 23, 46, 64 and 73 MHz, calculated for all (exopipe_ops/imaging_paper_20261230/
# review_answers/measured_scale/measured_scale_by_subband.csv), untapered Robust -0.75, with the limit of MIN_BASELINE_M; measure
# again if that changes. At 46 and 73 MHz untapered Robust 0 and the diffuse images of Robust -0.75 and 0 were measured too, with a
# structure of 10 degrees: the measured share is the same within 4 points. For diffuse Robust +0.75 the size is assumed. The gate writes it on
# these images (card MEASSCL, common/measured_scale.py). None: no card.
MEASURED_SCALE_DEG = {'18MHz': 30, '23MHz': 30, '27MHz': 30, '32MHz': 23, '36MHz': 20, '41MHz': 26, '46MHz': 11, '50MHz': 10, '55MHz': 9,
                      '59MHz': 10, '64MHz': 14, '69MHz': 10, '73MHz': 7, '78MHz': 7, '82MHz': 6}

# The X-Y phase and leakage tables that a calibration record of format 2 names (one pair per bandpass table, from a measured
# curve). True only when the pinned engine applies cal.leakage and Gregg has signed off the calibration; until then every plan
# takes the fixed X-Y table, whatever the record names. Every image says which it was (header card XYCURVE): Stokes V images of
# different curves do not belong in one co-add, nor a night of one on a co-add of another.
XY_CURVE_TABLES = False
XY_CURVES = {  # usable curves: name, sha256 of its files. The calibration uses each file for its own nights only
    'array-frame-6': ('42cc82ce4776889b1cf10a35d5c85d538910516b1e788cd4b6ff50c75042047e',     # from 2026-11-28 on
                      'c8e7ff8e760e4cfd7036a8c29c521896af706f9bd215779276d46f956b276f2d')}    # 2023-11-21 to 2026-11-18
XY_CURVE_FILE = 'xy_leakage_curve_array-frame-6.npz'      # the file, in front.CAL_ROOT, for the program that makes the pairs
FIXED_XY = 'fixed'               # XYCURVE of images made with the fixed X-Y table; an image without the card counts as this, too

# The Sun limits of a set's start (production's Phase 1: ORCA orca/utils/sun_cut.py) are in exopipe/common/sun_limits.py, for
# Phase 3 too.

SETS_PER_HOUR = 358              # 10 s sets in one LST hour (3590.2 s)
MAX_MISSING_FRACTION = 0.40      # more missing sets than this refuse a new hour (rule of 2026-12-26; not for archived sets)

# The engine averages raw sets (192 channels) by 4 after the calibration, archived sets (48) not at all: chanbin per count.
CHANBIN = {192: 4, 48: 1}

# ---- how v2 runs the engine: one job per band-hour in folders of its own, nothing kept from one job to the next -------------
# The engine's configuration comes from this folder of its repository at the pinned commit; the step (engine_step.py) writes the
# plan's values and these over it, by the engine's own names (pipeline.yaml).
TEMPLATE = 'gpu-subband-imaging/deploy/config-lst-v5.1-template'
WORKER = 'gpu-subband-imaging/workers/run_worker.sh'
RUN = {'hours': 'all', 'layout': 'lst', 'sun_cut': True, 'keep_ms_root': None, 'max_retries': 0, 'stream_hour_images': True,
       'wideband_per_hour': False, 'calcache_cleanup': 'none', 'dispatch_band_order': None}
# keep_hour: the hour's calibrated, peeled visibilities, all four correlations, with their final flags, as one Measurement Set in the
# subband's folder (kept_hour/): 37 GB per subband and hour, kept for 14 days (approved by Gregg 2026-12-27). The gate requires it.
RUN_V3 = {'zest_persistent': False, 'prefetch': False, 'retry_on_checkpoint_node': False, 'keep_hour': True,
          'checkpoint': 'local'}     # the engine needs a record file beside the hour in memory: it lies in the attempt's work folder
UNKNOWN_GAINS = 'flag'           # data without a measured bandpass gain (flagged on all antennas, or outside an antenna's first and last
                                 # solution channel: the calibration's own rule) are flagged; the engine's default takes the neighbours' gain
SWITCHED_OFF = {'peel': {'ground_term_store': ''}, 'v3': {'hour_v_own_mean': False}}     # the engine's names of SWITCHES
# A 10 s set stays out of the hour and 10-minute images if the noise of its Stokes V image is above this many times the median of
# the hour's sets (Gregg 2026-12-30), or below half of it. Production's limit is the median plus 3 times the scatter: at LST 04h of
# 2026-12-30 only 2 to 5 % above the median. It left out 10 to 48 of 358 sets, and the noise of the hour was 1.5 to 5 % higher for it.
MAX_NOISE_OVER_MEDIAN = 1.25
TIMEOUT_S = 6600                 # the engine is stopped after this long: three times a subband's 1,870-2,180 s (2026-12-29, two jobs
                                 # side by side), because the imager may repeat a diverged CLEAN
HOUR_TIMEOUT_S = 4500            # of this, the most for the images of the hour: the engine refuses a configuration in which TIMEOUT_S is
                                 # shorter than this, 1,800 s for the 10 s sets and its own margin of 300 s together
# Loading raw data costs a node's recorders far more packets than the GPU work does. Slow visibilities lost on a node: 0.001 % without
# GPU jobs; with both GPUs busy 0.026 % with no job loading, 0.146 % with one, 0.310 % with two (production's run of 2026-12-27). So
# one v2 job of a node loads at a time, and on a node with recorders it starts only with this much memory free in every bank
# (approved by Gregg 2026-12-27). File cache is not free memory: the engine gives back the pages of every raw set it has read.
LOADING_FREE_GIB = 4
LOADING_WAIT_S = 3600            # a job that has had no turn to load after this long ends as a wait
MEMORY_WAIT_S = 600              # and one without the memory; on 2026-12-27 it was short for 328 s at most beside production's jobs,
#                                  for 11 minutes three times on other nodes: such a job comes back later
# The engine's log line when every set has been read, calibrated AND PEELED: the turn includes the peel. As long as that is less than
# half of the job (approved sky peel: about 6 to 8 of 23 minutes) two jobs of a node do not hinder each other. A longer one costs
# rate: look at this again before the peel gets longer, first of all with the horizon sources (ground_term).
LOADED = 'phase=aoflag_pass1 '
GPU_IDLE_MIB = 1000              # a GPU with more memory in use than this is taken, whoever holds its lock
FLAGMETA_BYTES = 62128 * 96      # one flagmeta.bin: 62128 baselines x 192 channels x 4 correlations, one bit each
CASARCFILES = '/opt/devel/pipeline/gsi-v2/casarc'      # casacore's measures for the engine
