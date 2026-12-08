"""The roots the per-hour driver's front end (exopipe/phase3/core/front.py, the one root rule: the production roots after the
cutover, the test roots in the refactor window) passes to v2 Phase 1, the wideband step and Phase 2, in the environment:

    EXOPIPE_PHASE1_ROOT   Phase 1's archive root (pipeline_config.LUSTRE_ARCHIVE_DIR), where Phase 2 reads Phase 1
                          (phase2_config.CELERY_IMAGE_ROOT)
    EXOPIPE_PHASE2_ROOT   Phase 2's working and archive root (phase2_config.PHASE2_WORKING_DIR, PHASE2_ARCHIVE_DIR)
    EXOPIPE_RAW_ROOT      Phase 1's raw input: <root>/<subband>/<UT date>/<UT hour>/<set>.ms or .ms.tar
                          (phase2/pipeline_utils.find_archive_files_for_subband)

apply() sets the first two on the config modules at the start of each program (process_subband.py, post_process_science.py,
phase2_controller.py); every reader reads those module attributes when it runs, not at import. pipeline_config.py and
phase2_config.py themselves stay as production's: dewarp gate G-D0b pins their text to production's modules
(phase3/lib/dewarp/steps_common.CHILD_PINS). A variable left unset changes nothing: a run by hand keeps the config values.
"""
import os

PHASE1_ROOT_ENV = 'EXOPIPE_PHASE1_ROOT'
PHASE2_ROOT_ENV = 'EXOPIPE_PHASE2_ROOT'
RAW_ROOT_ENV = 'EXOPIPE_RAW_ROOT'
DEFAULT_RAW_ROOT = '/lustre/pipeline/night-time/averaged/'

# (environment variable, config module, attribute) - each attribute the variable sets
TARGETS = ((PHASE1_ROOT_ENV, 'pipeline_config', 'LUSTRE_ARCHIVE_DIR'),
           (PHASE1_ROOT_ENV, 'phase2_config', 'CELERY_IMAGE_ROOT'),
           (PHASE2_ROOT_ENV, 'phase2_config', 'PHASE2_WORKING_DIR'),
           (PHASE2_ROOT_ENV, 'phase2_config', 'PHASE2_ARCHIVE_DIR'))


def raw_root():
    """Phase 1's raw-input root: EXOPIPE_RAW_ROOT, else the averaged night-time sets."""
    return os.environ.get(RAW_ROOT_ENV) or DEFAULT_RAW_ROOT


def apply():
    """Set each TARGETS attribute whose variable is set (non-empty) to its value; returns {'module.ATTRIBUTE': value} of what
    it set (empty when no variable is set)."""
    import importlib
    done = {}
    for var, mod, attr in TARGETS:
        val = os.environ.get(var)
        if val:
            setattr(importlib.import_module('exopipe.common.' + mod), attr, val)
            done[f'{mod}.{attr}'] = val
    return done
