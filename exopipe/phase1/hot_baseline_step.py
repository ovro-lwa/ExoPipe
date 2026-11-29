"""Step 5 of process_subband, hot-baseline removal (peel-port item 3), kept free of heavy imports so that it is tested
without casacore, casatasks or PyBDSF (tests/test_hot_baselines_item3.py).  A failed step fails the subband (a gap): it is
never imaged without the step it was asked for (Gregg 2026-11-27).  clv15 production keeps its old behavior (log and go on)
until the cutover."""
import os

from exopipe.common import pipeline_config as config

# The step's v2-only rule is kept here, not in exopipe/common/pipeline_config.py: the dewarp content-test child
# imports production's pipeline_config.py, and gate G-D0b (lib/dewarp/steps_common.CHILD_MODULES) requires it to
# equal the branch text byte for byte.
# Listed baselines shorter than this (m) are not flagged and do not count toward an antenna's verdict.
MIN_FLAG_BASELINE_M = 32.0
# Values set by a ruling of Gregg's, 'hot_baseline_step.NAME' -> its ledger ID (/lustre/gh/main/clv15/fix_ledger.csv).
# A ruled value changes only with a new ruling: tests/test_ruled_config.py pins the values.
RULED = {'hot_baseline_step.MIN_FLAG_BASELINE_M': 'PEEL-CHANGES-APPROVED-GREGG-20261127'}


def step_args(concat_ms):
    """The worker's arguments: every value from HOT_BASELINE_PARAMS and MIN_FLAG_BASELINE_M, none defaulted here.
    run_heatmap_analysis False is refused: the worker always runs the heat-map test, so the value would change nothing
    (turning the test off would change which flags are written, which needs a ruling)."""
    P = config.HOT_BASELINE_PARAMS
    if not P['run_heatmap_analysis']:
        raise ValueError("HOT_BASELINE_PARAMS['run_heatmap_analysis'] is False, but this worker always runs the heat-map"
                         " test, so the value would change nothing; set it True")

    class HotArgs:
        ms = concat_ms
        col = "CORRECTED_DATA"
        uv_cut = 0.0
        uv_cut_lambda = P['uv_cut_lambda']
        sigma = P['heatmap_sigma']
        uv_sigma = P['uv_sigma']
        threshold = P['bad_antenna_threshold']
        uv_window_size = P['uv_window_size']
        apply_antenna_flags = P['apply_flags']
        apply_baseline_flags = P['apply_flags']
        run_uv = P['run_uv_analysis']
        run_heatmap = P['run_heatmap_analysis']
        min_flag_baseline_m = MIN_FLAG_BASELINE_M
    return HotArgs


def run_step(run_hot, worker, concat_ms, qa_dir, subband, logger):
    """Run the worker on concat_ms with its outputs in qa_dir when run_hot; returns whether it ran.  worker is the
    hot_baseline_worker module, or None when it could not be imported: refused when the step is on.  Any error of the
    worker raises RuntimeError naming the subband; the working directory is restored either way."""
    if not run_hot:
        return False
    if worker is None:
        raise RuntimeError(f"{subband}: hot_baselines is on but the hot-baseline worker could not be imported")
    cwd = os.getcwd()
    os.chdir(qa_dir)
    try:
        worker.run_diagnostics(step_args(concat_ms), logger)
    except Exception as e:
        raise RuntimeError(f"{subband}: the hot-baseline step failed: {e}") from e
    finally:
        os.chdir(cwd)
    return True
