"""Step 3's AOFlagger run of process_subband (peel-port item 8), kept free of heavy imports so that it is tested without
casacore, casatasks or PyBDSF (tests/test_aoflagger_item8.py).  AOFlagger runs from the command line on the concatenated
hour of peeled snapshots, and every product (snapshot and hour) is imaged from its flags.  The strategy detects RFI on XY
and YX only.  The command line writes one mask to all four correlations, so a sample detected in XY or YX is flagged in
XX, XY, YX and YY alike (node test of 2026-11-29 with AOFlagger 3.2, ledger PEEL-ITEM8-CLI-UNION-20261129-RESULT).
clv15 production keeps today's strategy (pipeline_config.AOFLAGGER_STRATEGY, which v2 no longer reads) until the cutover."""
import hashlib
import os

# The step's v2-only rule is kept here, not in exopipe/common/pipeline_config.py: the dewarp content-test child imports
# production's pipeline_config.py, and gate G-D0b (lib/dewarp/steps_common.CHILD_MODULES) requires it to equal the branch
# text byte for byte.
# The strategy: production's LWA_opt_GH1.lua with detection on XY and YX only (its one changed line), the same file (same
# sha256) as the GPU pipeline's deploy/aoflagger/LWA_opt_GH1_xyyx.lua.
STRATEGY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aoflagger", "LWA_opt_GH1_xyyx.lua")
STRATEGY_SHA256 = "5afdbc6b2c4d26bd175e543c02deee776c0ac1e64fcf9b7764c98246483c5ef1"
# Values set by a ruling of Gregg's, 'aoflagger_step.NAME' -> its ledger ID(s) (/lustre/gh/main/clv15/fix_ledger.csv):
# item 8 was approved on 2026-11-27 and extended to the snapshot products on 2026-11-28.  A ruled value changes only with a
# new ruling: tests/test_ruled_config.py pins the values.
RULED = {'aoflagger_step.STRATEGY_SHA256': ('PEEL-CHANGES-APPROVED-GREGG-20261127', 'PEEL-DECISIONS-3-GREGG-20261128')}


def strategy_file():
    """The strategy's path, after checking that the file exists and that its sha256 is the ruled STRATEGY_SHA256: a
    missing or changed file raises, so AOFlagger never runs another strategy."""
    if not os.path.isfile(STRATEGY_FILE):
        raise FileNotFoundError(f"the AOFlagger strategy {STRATEGY_FILE} is missing")
    with open(STRATEGY_FILE, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != STRATEGY_SHA256:
        raise RuntimeError(f"the AOFlagger strategy {STRATEGY_FILE} has sha256 {sha}, not the ruled {STRATEGY_SHA256}")
    return STRATEGY_FILE


def command(concat_ms):
    """The AOFlagger command line for concat_ms, with the checked strategy."""
    return ['aoflagger', '-strategy', strategy_file(), concat_ms]
