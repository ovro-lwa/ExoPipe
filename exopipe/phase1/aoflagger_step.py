"""Step 3's AOFlagger run of process_subband (peel-port item 8), kept free of heavy imports so that it is tested without
casacore, casatasks or PyBDSF (tests/test_aoflagger_item8.py; the real binary in tests/test_aoflagger_node_item8.py, a node
test outside CI).  AOFlagger runs from the command line on the concatenated hour of peeled snapshots, and every product
(snapshot and hour) is imaged from its flags.  The strategy detects RFI on XY and YX only.  AOFlagger 3.2's command line
writes one mask to all four correlations, so a sample detected in XY or YX is flagged in XX, XY, YX and YY alike (node tests
of 2026-11-29: one 10-s set, ledger PEEL-ITEM8-CLI-UNION-20261129-RESULT, and a multi-snapshot hour,
tests/test_aoflagger_node_item8.py).  That property belongs to the binary, so the step runs only the tested AOFlagger
(AOFLAGGER_VERSION); rerun the node test before changing the pin.  The strategy file's third comment line ("The caller
applies the union ...") is the GPU pipeline's text, kept byte for byte so that both pipelines carry one file (one sha256);
in v2 the command line applies the union.
The MS keeps a record of the run, keyword AOFLAGGER_FLAGS (the strategy, its sha256, the AOFlagger version, UTC); it decides
a resumed run (decide) and the product headers read it.
clv15 production keeps today's strategy (pipeline_config.AOFLAGGER_STRATEGY, which v2 no longer reads) until the cutover."""
import datetime
import hashlib
import os
import subprocess

# The step's v2-only rules are kept here, not in exopipe/common/pipeline_config.py: the dewarp content-test child imports
# production's pipeline_config.py, and gate G-D0b (lib/dewarp/steps_common.CHILD_MODULES) requires it to equal the branch
# text byte for byte.
# The strategy: production's LWA_opt_GH1.lua with detection on XY and YX only (its one changed line), the same file (same
# sha256) as the GPU pipeline's deploy/aoflagger/LWA_opt_GH1_xyyx.lua.  The folder is not a package: its name is not an
# importable module's (process_subband.py runs as a script, so exopipe/phase1 is on the import path).
STRATEGY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aoflagger_strategies", "LWA_opt_GH1_xyyx.lua")
STRATEGY_SHA256 = "5afdbc6b2c4d26bd175e543c02deee776c0ac1e64fcf9b7764c98246483c5ef1"
# The AOFlagger the four-correlation result was tested with: the first line of `aoflagger --version`.
AOFLAGGER_VERSION = "AOFlagger 3.2 (2022-05-19)"
# Values set by a ruling of Gregg's, 'aoflagger_step.NAME' -> its ledger IDs (/lustre/gh/main/clv15/fix_ledger.csv): item 8
# was approved on 2026-11-27 and extended to the snapshot products on 2026-11-28 (the version pin carries the ruling's
# four-correlation flags).  A ruled value changes only with a new ruling: tests/test_ruled_config.py pins the values.
_ITEM8 = ('PEEL-CHANGES-APPROVED-GREGG-20261127', 'PEEL-DECISIONS-3-GREGG-20261128')
RULED = {'aoflagger_step.STRATEGY_SHA256': _ITEM8, 'aoflagger_step.AOFLAGGER_VERSION': _ITEM8}

RECORD_KEYWORD = "AOFLAGGER_FLAGS"
REMAKE = ("re-make it: rerun process_subband's setup and peel stages, then its image stage without --resume_ms (the image"
          " stage deletes the per-snapshot sets right after the concatenation unless --skip-cleanup; with them kept, the"
          " image stage alone concatenates afresh)")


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


def aoflagger_version(run=None):
    """The first line of `aoflagger --version`, from the binary the command runs (the first aoflagger on PATH).  run stands
    in for subprocess.run (tests); None is subprocess.run, looked up at call time."""
    run = subprocess.run if run is None else run
    r = run(["aoflagger", "--version"], capture_output=True, text=True)
    lines = (r.stdout or "").strip().splitlines()
    if r.returncode != 0 or not lines:
        raise RuntimeError(f"aoflagger --version failed (exit code {r.returncode}): {(r.stderr or '').strip()[-200:]}")
    return lines[0].strip()


def check(run=None):
    """(strategy path, AOFlagger version) after checking both: the ruled strategy file and the tested binary, or it
    raises.  process_subband calls it at the start of the image stage too, so that a failure comes before any work (the
    per-snapshot sets are deleted after the concatenation)."""
    path = strategy_file()
    version = aoflagger_version(run)
    if version != AOFLAGGER_VERSION:
        raise RuntimeError(f"aoflagger --version is {version!r}, not the tested {AOFLAGGER_VERSION!r}: the strategy's"
                           " XY/YX flags reach all four correlations only through the tested command line; rerun"
                           " tests/test_aoflagger_node_item8.py with this binary before changing AOFLAGGER_VERSION")
    return path, version


def command(concat_ms):
    """The AOFlagger command line for concat_ms, with the checked strategy."""
    return ['aoflagger', '-strategy', strategy_file(), concat_ms]


def record(version, utc=None):
    """The MS's record of a finished run (keyword RECORD_KEYWORD)."""
    utc = utc or datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    return (f"strategy={os.path.basename(STRATEGY_FILE)}; strategy_sha256={STRATEGY_SHA256}; aoflagger_version={version};"
            f" utc={utc}")


def _fields(rec):
    return dict(f.partition("=")[::2] for f in rec.split("; "))


def decide(held, resumed, version):
    """What a run does with an MS whose record is held (None when it has none): 'run' or 'skip', or RuntimeError.
    A record of this strategy (sha256) and AOFlagger version: 'skip', since the strategy keeps an MS's flags (lua
    exclude_original_flags), so flagging again would add flags.  A record of another strategy or version: refused (the
    MS holds other flags).  No record on a resumed MS (one made before this code, or by a run that stopped in AOFlagger):
    refused.  No record on a fresh concatenation: 'run'."""
    if held is None:
        if resumed:
            raise RuntimeError(f"the resumed MS has no {RECORD_KEYWORD} record, so its AOFlagger flags (if any) are of"
                               f" an unknown strategy; {REMAKE}")
        return "run"
    f = _fields(held)
    if f.get("strategy_sha256") == STRATEGY_SHA256 and f.get("aoflagger_version") == version:
        return "skip"
    raise RuntimeError(f"the MS holds AOFlagger flags made by {held}; this run uses strategy_sha256={STRATEGY_SHA256},"
                       f" aoflagger_version={version}; {REMAKE}")


def run_step(table, concat_ms, resumed, run_command, logger, run=None):
    """AOFlagger on concat_ms with the checked strategy and binary, then the MS's record; returns whether it ran.  table
    opens an MS (casacore's, or a test stand-in); run_command(cmd, label) runs a command and raises on failure
    (process_subband.run_subprocess); resumed is True for --resume_ms; run is check()'s stand-in for subprocess.run."""
    _, version = check(run)
    with table(concat_ms, ack=False) as t:
        held = str(t.getkeyword(RECORD_KEYWORD)) if RECORD_KEYWORD in t.keywordnames() else None
    if decide(held, resumed, version) == "skip":
        logger.warning(f"AOFlagger not rerun: {concat_ms} already holds this step's flags ({held})")
        return False
    run_command(command(concat_ms), "AOFlagger (Post-Concat)")
    rec = record(version)
    with table(concat_ms, ack=False, readonly=False) as t:
        t.putkeyword(RECORD_KEYWORD, rec)
    logger.info(f"AOFlagger record written to {concat_ms}: {rec}")
    return True
