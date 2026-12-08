"""The roots the per-hour driver's front end (exopipe/phase3/core/front.py, the one root rule: the production roots after the
cutover, the test roots in the refactor window) passes to v2 Phase 1, the wideband step and Phase 2, in the environment:

    EXOPIPE_PHASE1_ROOT        Phase 1's archive root (pipeline_config.LUSTRE_ARCHIVE_DIR), where Phase 2 reads Phase 1
                               (phase2_config.CELERY_IMAGE_ROOT)
    EXOPIPE_PHASE2_WORK_ROOT   Phase 2's working and archive directory on node-local /fast (phase2_config.PHASE2_WORKING_DIR,
                               PHASE2_ARCHIVE_DIR; production's are both /fast/gh/main/phase2/); the front end's copy-out
                               stage then copies the run to the Phase 2 root on Lustre
    EXOPIPE_JUPITER_ROOT       where Phase 1 copies the Jupiter-flagged integrations (jupiter_flag_qa.JOVIAN_ROOT); the front
                               end sets it in the refactor window only (under the Phase 1 test root)
    EXOPIPE_RAW_ROOT           Phase 1's raw input: <root>/<subband>/<UT date>/<UT hour>/<set>.ms or .ms.tar
                               (phase2/pipeline_utils.find_archive_files_for_subband)
    EXOPIPE_PHASE2_ROOT        the Phase 2 root on Lustre (read by the front end's copy-out stage only; Phase 2 itself writes
                               only on /fast, as production's)
    EXOPIPE_PHASE1_SETTINGS    JSON {name: value}: Phase 1's models and settings (front.PHASE1_SETTINGS, production's ORCA
                               orca/resources/subband_config.py:87-150), each set as pipeline_config.<name>; only the names
                               of SETTINGS_KEYS (any other: ValueError, the program does not start)

apply() sets the TARGETS attributes at the start of each program (process_subband.py, post_process_science.py,
phase2_controller.py); every reader reads those module attributes when it runs, not at import. pipeline_config.py and
phase2_config.py themselves stay as production's: dewarp gate G-D0b pins their text to production's modules
(phase3/lib/dewarp/steps_common.CHILD_PINS). A variable left unset changes nothing: a run by hand keeps the module values.
"""
import os

PHASE1_ROOT_ENV = 'EXOPIPE_PHASE1_ROOT'
PHASE2_ROOT_ENV = 'EXOPIPE_PHASE2_ROOT'
PHASE2_WORK_ROOT_ENV = 'EXOPIPE_PHASE2_WORK_ROOT'
JUPITER_ROOT_ENV = 'EXOPIPE_JUPITER_ROOT'
RAW_ROOT_ENV = 'EXOPIPE_RAW_ROOT'
DEFAULT_RAW_ROOT = '/lustre/pipeline/night-time/averaged/'

# (environment variable, module, attribute) - each attribute the variable sets
TARGETS = ((PHASE1_ROOT_ENV, 'exopipe.common.pipeline_config', 'LUSTRE_ARCHIVE_DIR'),
           (PHASE1_ROOT_ENV, 'exopipe.common.phase2_config', 'CELERY_IMAGE_ROOT'),
           (PHASE2_WORK_ROOT_ENV, 'exopipe.common.phase2_config', 'PHASE2_WORKING_DIR'),
           (PHASE2_WORK_ROOT_ENV, 'exopipe.common.phase2_config', 'PHASE2_ARCHIVE_DIR'),
           (JUPITER_ROOT_ENV, 'exopipe.phase1.jupiter_flag_qa', 'JOVIAN_ROOT'))


# the pipeline_config names EXOPIPE_PHASE1_SETTINGS may set (production's subband_config.py:87-150 less CALIB_DATA, which
# holds SkyCoord objects and is the same in v2's pipeline_config, and less the AOFlagger strategy: v2's AOFlagger step runs
# only its own ruled strategy file, phase1/aoflagger_step.py, and nothing may read production's strategy key, peel-port
# item 8, tests/test_aoflagger_item8.py)
SETTINGS_ENV = 'EXOPIPE_PHASE1_SETTINGS'
SETTINGS_KEYS = ('PEELING_PARAMS', 'PEEL_SOLUTION_STAGES', 'VLSSR_CATALOG', 'BEAM_MODEL_H5', 'HOT_BASELINE_PARAMS')


def raw_root():
    """Phase 1's raw-input root: EXOPIPE_RAW_ROOT, else the averaged night-time sets."""
    return os.environ.get(RAW_ROOT_ENV) or DEFAULT_RAW_ROOT


def apply():
    """Set each TARGETS attribute whose variable is set (non-empty) to its value; returns {'module.ATTRIBUTE': value} of what
    it set (empty when no variable is set). EXOPIPE_PHASE1_SETTINGS: each of its names as pipeline_config.<name> (a list
    becomes a tuple, as the module's own)."""
    import importlib
    import json
    done = {}
    for var, mod, attr in TARGETS:
        val = os.environ.get(var)
        if val:
            setattr(importlib.import_module(mod), attr, val)
            done[f'{mod.rsplit(".", 1)[1]}.{attr}'] = val
    text = os.environ.get(SETTINGS_ENV)
    if text:
        settings = json.loads(text)
        bad = sorted(set(settings) - set(SETTINGS_KEYS))
        if bad:
            raise ValueError(f'{SETTINGS_ENV}: {bad} not among the Phase 1 settings {SETTINGS_KEYS}')
        pc = importlib.import_module('exopipe.common.pipeline_config')
        for name, val in settings.items():
            val = tuple(val) if isinstance(val, list) else val
            setattr(pc, name, val)
            done[f'pipeline_config.{name}'] = val
    return done
