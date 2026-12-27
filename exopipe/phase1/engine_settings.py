"""What v2 asks of the GPU engine of Phase 1 (gsi's band-hour worker with TTCalX), in one place: read by night_plan.py, which
writes it into every plan file, and by the engine step. Design: STEP5B_GPU_PHASE1_DESIGN_20261130.md R3, approved by Gregg
2026-12-27. The commits stay None until Gregg signs the peel and the imaging off; no plan for the real engine is written before.
"""
# The engine's pinned versions: full git commits of the gsi and TTCalX repositories.
GSI_COMMIT = None
TTCALX_COMMIT = None

# The instant a measurement set's visibilities are taken to belong to, 'start' or 'middle' of each integration: one switch for
# all programs, made at the signed-off versions (Gregg 2026-12-26). A calibration table made with the other one is refused.
TIME_CONVENTION = 'start'

# The peel settings v2 insists on, by the engine's own names (pipeline.yaml, section peel); the others are those of the
# engine's template at the pinned commit. The engine never starts without both guards (Gregg 2026-12-22).
PEEL = {'maxiter': 5, 'residual_guard': True, 'guard_uvmask': True}

# Parts of the engine that stay off until Gregg turns them on.
SWITCHES = {'located_sources': False, 'ground_term': False, 'own_hour_v_mean': False}

# Production's Phase 1 Sun limits (ORCA orca/utils/sun_cut.py): highest altitude of the Sun at a set's start, in degrees.
SUN_MAX_ALT_RISING_DEG = -12.0
SUN_MAX_ALT_SETTING_DEG = -18.0

SETS_PER_HOUR = 358              # 10 s sets in one LST hour (3590.2 s)
MAX_MISSING_FRACTION = 0.40      # more missing sets than this refuse a new hour (rule of 2026-12-26; not for archived sets)
MAX_ANTENNA_RECORD_GAP_H = 30.0  # an antenna-health record further than this from the hour refuses it

# The engine averages raw sets (192 channels) by 4 after the calibration, archived sets (48) not at all: chanbin per count.
CHANBIN = {192: 4, 48: 1}
