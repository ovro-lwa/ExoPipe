"""Configuration of `exopipe3 peelqa` - the hour's two measurements from its sky peel solutions: the ionosphere's diffractive
scale and each antenna's response.

Per run: --set peelqa.KEY=VALUE or --config FILE; `exopipe3 config --step peelqa` lists the section. The settings of the two
measurements themselves are constants of exopipe/phase1/diffractive_scale.py and beam_response.py, written into every product.
"""
from exopipe.phase3.config import _Section


class peelqa(_Section):
    """`exopipe3 peelqa` (PEEL_QA_IN_V2_DESIGN_20261217.md section 5, item ii)."""
    # The tree of Phase 1 runs that holds the solution files, <root>/<LST>/<date>/Run_*/<subband>/peeling_solutions/<subband>_
    # <date>_<LST>_sky.npz. None = paths.PHASE1_ROOT, so the step follows the hour's Phase 1 output. The nights since
    # 2026-12-13 are written by the daily GPU loop under paths.SNAPSHOT_GPU_FRAME_ROOT, not under PHASE1_ROOT: naming that tree
    # here points the step at them. The chain's own command takes the committed value only (a run that can write production
    # never re-points a path); a scratch run can --set it.
    SOLUTIONS_ROOT = None
    # Does an hour measured without its highest subbands, because these are below the noise floor, or without its bad ones ("a refit"), count in
    # averages and percentiles? False is the recommendation put to Gregg on 2026-12-22; his answer is open, and this one value
    # carries it. Such an hour is always measured, recorded and shown, labeled as a refit.
    REFITS_IN_AVERAGES_AND_PERCENTILES = False
    # The hours' values the email's percentiles are taken against: one small file under the notify step's output
    # (<notify --out>/notify/<this>), built from the hour records under paths.PEEL_QA_ROOT.
    POPULATION = 'peel_qa_population.json'
    NULLABLE_KEYS = ('SOLUTIONS_ROOT',)
