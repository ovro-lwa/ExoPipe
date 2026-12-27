"""Step 3's AOFlagger run of process_subband (peel-port item 8), kept free of heavy imports so that it is tested without
casacore, casatasks or PyBDSF (tests/test_aoflagger_item8.py; the real binary in tests/test_aoflagger_node_item8.py, a node
test outside CI).  AOFlagger runs from the command line on the concatenated hour of peeled snapshots, and every product
(snapshot and hour) is imaged from its flags.  It computes the flags from the calibrated, peeled visibilities, the
concatenation's CORRECTED_DATA column (DATA_COLUMN, passed as -column): without -column, AOFlagger reads DATA, which holds
the raw visibilities (the setup stage's applycal and the peel write only CORRECTED_DATA), and the earlier command (in
production and in v2 before 2026-12-01) did so.  Item 8 puts AOFlagger on the hour after the peel, with no AOFlagger before
the peel; Gregg, 2026-12-01: "we have modified the AOFlagger design substantially together as part of our work, which
supersedes that old design" (ledger RULING-20261201-GSI-PORT-KEEPS-PRE-V2-EXOPIPE-DESIGN-AMEND).  The GPU pipeline's
band-hour AOFlagger flags the same calibrated, peeled data.  The strategy detects RFI on XY and YX only.  AOFlagger 3.2's command line
writes one mask to all four correlations, so a sample detected in XY or YX is flagged in XX, XY, YX and YY alike (node tests
of 2026-11-29: one 10-s set, ledger PEEL-ITEM8-CLI-UNION-20261129-RESULT, and a multi-snapshot hour,
tests/test_aoflagger_node_item8.py).  That property belongs to the binary, so the step runs only the tested AOFlagger
(AOFLAGGER_VERSION); rerun the node test before changing the pin.  The strategy file's third comment line ("The caller
applies the union ...") is the GPU pipeline's text, kept byte for byte so that both pipelines carry one file (one sha256);
in v2 the command line applies the union.
Before AOFlagger runs, every exactly-zero visibility of the hour is flagged (Gregg 2026-11-30, decision f: "Agreed."; a
zero is a lost measurement, not a measured value).  The strategy keeps the flags present on input (lua
exclude_original_flags): those stay flagged, and its statistics leave them out.  The setup stage already flags each
staged set's exact zeros (flag_exact_zeros, Phase 1's first flagging step: Gregg 2026-11-30, "Approved."), before the
bad-antenna flags, the calibration and the peel's solve on each set; the pass here, on the concatenation, counts the zeros
again, and should find none newly.
The MS keeps a record of the run, keyword AOFLAGGER_FLAGS (the strategy, its sha256, the AOFlagger version, the column
flagged from, the counts of exactly-zero visibilities, UTC).  It decides a resumed run (decide), and header_cards makes from it the cards that every
Phase 1 FITS product carries (Gregg 2026-11-30, decision e: nights flagged with this strategy join the Masters "with each
night's strategy recorded in its provenance"; Phase 3's PROVENANCE table reads the cards).
clv15 production keeps today's strategy (pipeline_config.AOFLAGGER_STRATEGY, which v2 no longer reads) until the cutover."""
import contextlib
import datetime
import hashlib
import os
import subprocess

from exopipe.common.exclusions import SubbandRefusal     # a refusal here refuses the subband (process_subband records it)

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
# The column AOFlagger computes its flags from: the calibrated, peeled visibilities (item 8: AOFlagger after the peel;
# Gregg 2026-12-01, the peel study's AOFlagger design supersedes production's, which flagged the raw DATA column).
DATA_COLUMN = "CORRECTED_DATA"
_ITEM8 = ('PEEL-CHANGES-APPROVED-GREGG-20261127', 'PEEL-DECISIONS-3-GREGG-20261128')
RULED = {'aoflagger_step.STRATEGY_SHA256': _ITEM8, 'aoflagger_step.AOFLAGGER_VERSION': _ITEM8,
         'aoflagger_step.DATA_COLUMN': _ITEM8 + ('RULING-20261201-GSI-PORT-KEEPS-PRE-V2-EXOPIPE-DESIGN-AMEND',)}

RECORD_KEYWORD = "AOFLAGGER_FLAGS"
# the gates' names in a refused subband's record (exclusions.SubbandRefusal.step)
CHECK_STEP, RECORD_STEP = "AOFlagger strategy and binary check", "AOFlagger record of the MS"
COLUMN_STEP = "AOFlagger data column check"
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
    raises SubbandRefusal (step CHECK_STEP; a strategy or binary that cannot be checked is refused too).  process_subband
    calls it at the start of the image stage too, so that a failure comes before any work (the per-snapshot sets are
    deleted after the concatenation)."""
    try:
        path = strategy_file()
        version = aoflagger_version(run)
    except Exception as e:
        raise SubbandRefusal(str(e) if type(e) is RuntimeError else f"{type(e).__name__}: {e}", step=CHECK_STEP) from e
    if version != AOFLAGGER_VERSION:
        raise SubbandRefusal(f"aoflagger --version is {version!r}, not the tested {AOFLAGGER_VERSION!r}: the strategy's"
                             " XY/YX flags reach all four correlations only through the tested command line; rerun"
                             " tests/test_aoflagger_node_item8.py with this binary before changing AOFLAGGER_VERSION",
                             step=CHECK_STEP)
    return path, version


# Exactly-zero visibilities are flagged before AOFlagger runs (Gregg 2026-11-30, decision f, "Agreed."; ledger
# PEEL-DECISIONS-7-GREGG-20261130): a zero is a lost measurement, not a measured value.
ZERO_CHUNK_ROWS = 100000   # rows per read of DATA and FLAG (at 48 channels and 4 correlations, 154 MB of DATA)
# The FITS cards of the record (header_cards), on every Phase 1 product; Phase 3's PROVENANCE table reads them by name.
CARD_STRATEGY, CARD_SHA256, CARD_VERSION, CARD_COLUMN = "AOFSTRAT", "AOFSHA", "AOFVER", "AOFCOL"


def zero_flags(data, flags):
    """flags with every exactly-zero visibility of data (real and imaginary parts both 0) flagged, and the counts
    (exactly-zero visibilities, of them newly flagged)."""
    z = data == 0
    return flags | z, int(z.sum()), int((z & ~flags).sum())


def flag_exact_zeros(table, concat_ms, chunk_rows=ZERO_CHUNK_ROWS):
    """Flags every exactly-zero visibility of concat_ms (DATA, per row, channel and correlation) in its FLAG column, in
    chunks of chunk_rows rows; FLAG is written only where a chunk gains flags.  Returns (exactly-zero visibilities, of
    them newly flagged).  Also run on each staged 10-second set by the setup stage (process_subband.stage_and_calibrate)."""
    zeros = new = 0
    with table(concat_ms, ack=False, readonly=False) as t:
        nrow = t.nrows()
        for r0 in range(0, nrow, chunk_rows):
            n = min(chunk_rows, nrow - r0)
            data = t.getcol("DATA", startrow=r0, nrow=n)
            if not (data == 0).any():
                continue
            out, z, k = zero_flags(data, t.getcol("FLAG", startrow=r0, nrow=n))
            zeros, new = zeros + z, new + k
            if k:
                t.putcol("FLAG", out, startrow=r0, nrow=n)
    return zeros, new


# Parallel header writes in stamp: a header that outgrows its 2880-byte blocks makes astropy rewrite the whole file (wsclean's
# 4096 x 4096 images had 2 spare card slots; adding the 3 cards of 2026-11-30 (4 since 2026-12-01) rewrote each 67 MB file
# in 0.2-0.5 s on node-local NVMe, measured 2026-11-30).
STAMP_WORKERS = 8


def held_record(table, concat_ms):
    """concat_ms's record of this step (its RECORD_KEYWORD value); None when it has none."""
    with table(concat_ms, ack=False) as t:
        return str(t.getkeyword(RECORD_KEYWORD)) if RECORD_KEYWORD in t.keywordnames() else None


def qa_fields(rec):
    """The record rec as the subband's QA record holds it (field 'aoflagger_flags'): its fields, the counts as integers."""
    f = _fields(rec)
    for k in ("zero_visibilities", "zero_newly_flagged"):
        f[k] = int(f[k])
    return f


@contextlib.contextmanager
def compressed_as_tables():
    """Around threads that open files with disable_image_compression.  astropy (5.2.2) keeps that option in one variable of
    its module, and every open puts back what it found there: of two threads at once, one can put back the other's value,
    and compressed images are then tables for the rest of the process.  Here it is set once, for all threads."""
    from astropy.io.fits.hdu import compressed
    found, compressed.COMPRESSION_ENABLED = compressed.COMPRESSION_ENABLED, False
    try:
        yield
    finally:
        compressed.COMPRESSION_ENABLED = found


def stamp(paths, cards, workers=STAMP_WORKERS):
    """Writes cards (header_cards) into the image's header in every FITS file in paths, in place (memmap=False), with
    workers threads; returns the number of files.  The image's header is the primary one, in a tile-compressed file
    (.fz, .fs) that of its table.  A file that cannot be stamped raises (it would lack its provenance)."""
    from concurrent.futures import ThreadPoolExecutor
    from astropy.io import fits

    def one(path):
        with fits.open(path, mode="update", memmap=False, disable_image_compression=True) as h:
            for k, v, c in cards:
                h[-1 if path.endswith((".fz", ".fs")) else 0].header[k] = (v, c)

    paths = sorted(paths)
    with compressed_as_tables(), ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, paths))
    return len(paths)


def header_cards(rec):
    """The FITS cards (keyword, value, comment) of an MS's record rec (its RECORD_KEYWORD value): the strategy file, its
    sha256 (no comment: the value fills the card), the AOFlagger version and the column flagged from."""
    f = _fields(rec)
    return [(CARD_STRATEGY, f["strategy"], "AOFlagger strategy file (Phase 1 step 3)"),
            (CARD_SHA256, f["strategy_sha256"], ""),
            (CARD_VERSION, f["aoflagger_version"], "AOFlagger that ran"),
            (CARD_COLUMN, f["data_column"], "MS column AOFlagger flagged from")]


def command(concat_ms):
    """The AOFlagger command line for concat_ms, with the checked strategy, flagging from DATA_COLUMN."""
    return ['aoflagger', '-strategy', strategy_file(), '-column', DATA_COLUMN, concat_ms]


def check_column(table, concat_ms):
    """Refuses (SubbandRefusal, step COLUMN_STEP) a concat_ms without DATA_COLUMN: AOFlagger would have no calibrated,
    peeled visibilities to flag from, and the raw DATA column is never a stand-in."""
    with table(concat_ms, ack=False) as t:
        cols = t.colnames()
    if DATA_COLUMN not in cols:
        raise SubbandRefusal(f"{concat_ms} has no {DATA_COLUMN} column (columns: {', '.join(cols)}): AOFlagger flags the"
                             f" calibrated, peeled visibilities only; {REMAKE}", step=COLUMN_STEP)


def record(version, zeros, utc=None):
    """The MS's record of a finished run (keyword RECORD_KEYWORD); zeros = flag_exact_zeros's (exactly-zero visibilities,
    of them newly flagged)."""
    utc = utc or datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    return (f"strategy={os.path.basename(STRATEGY_FILE)}; strategy_sha256={STRATEGY_SHA256}; aoflagger_version={version};"
            f" data_column={DATA_COLUMN}; zero_visibilities={zeros[0]}; zero_newly_flagged={zeros[1]}; utc={utc}")


def _fields(rec):
    return dict(f.partition("=")[::2] for f in rec.split("; "))


def decide(held, resumed, version):
    """What a run does with an MS whose record is held (None when it has none): 'run' or 'skip', or SubbandRefusal (step
    RECORD_STEP; a RuntimeError).
    A record of this strategy (sha256) and AOFlagger version: 'skip', since the strategy keeps an MS's flags (lua
    exclude_original_flags), so flagging again would add flags.  A record of another strategy or version: refused (the
    MS holds other flags).  A record of this strategy and version without the counts of exactly-zero visibilities (made
    before they were flagged ahead of AOFlagger): refused.  A record of this strategy and version without
    data_column=DATA_COLUMN (flags computed from the raw DATA column, before 2026-12-01): refused.  No record on a resumed
    MS (one made before this code, or by a run that stopped in AOFlagger): refused.  No record on a fresh concatenation:
    'run'."""
    if held is None:
        if resumed:
            raise SubbandRefusal(f"the resumed MS has no {RECORD_KEYWORD} record, so its AOFlagger flags (if any) are of"
                                 f" an unknown strategy; {REMAKE}", step=RECORD_STEP)
        return "run"
    f = _fields(held)
    if f.get("strategy_sha256") == STRATEGY_SHA256 and f.get("aoflagger_version") == version:
        if "zero_visibilities" not in f:
            raise SubbandRefusal(f"the MS holds AOFlagger flags made by {held}, before exactly-zero visibilities were"
                                 f" flagged ahead of AOFlagger; {REMAKE}", step=RECORD_STEP)
        if f.get("data_column") != DATA_COLUMN:
            raise SubbandRefusal(f"the MS holds AOFlagger flags made by {held}, computed from"
                                 f" {f.get('data_column') or 'the raw DATA column'}, not from {DATA_COLUMN}; {REMAKE}",
                                 step=RECORD_STEP)
        return "skip"
    raise SubbandRefusal(f"the MS holds AOFlagger flags made by {held}; this run uses strategy_sha256={STRATEGY_SHA256},"
                         f" aoflagger_version={version}; {REMAKE}", step=RECORD_STEP)


def run_step(table, concat_ms, resumed, run_command, logger, run=None):
    """Every exactly-zero visibility of concat_ms flagged (flag_exact_zeros), then AOFlagger on it with the checked
    strategy and binary, flagging from DATA_COLUMN (check_column first: an MS without it is refused before any flag is
    written), then the MS's record; returns whether it ran.  table
    opens an MS (casacore's, or a test stand-in); run_command(cmd, label) runs a command and raises on failure
    (process_subband.run_subprocess); resumed is True for --resume_ms; run is check()'s stand-in for subprocess.run."""
    _, version = check(run)
    held = held_record(table, concat_ms)
    if decide(held, resumed, version) == "skip":
        logger.warning(f"AOFlagger not rerun: {concat_ms} already holds this step's flags ({held})")
        return False
    check_column(table, concat_ms)
    zeros = flag_exact_zeros(table, concat_ms)
    logger.info(f"{concat_ms}: {zeros[0]} exactly-zero visibilities, {zeros[1]} of them newly flagged before AOFlagger")
    run_command(command(concat_ms), "AOFlagger (Post-Concat)")
    rec = record(version, zeros)
    with table(concat_ms, ack=False, readonly=False) as t:
        t.putkeyword(RECORD_KEYWORD, rec)
    logger.info(f"AOFlagger record written to {concat_ms}: {rec}")
    return True
