"""Part of process_subband's science imaging (step 6): the hour Stokes V product without each baseline's own-hour mean (peel-port item 9), kept
free of heavy imports so that it is tested without casacore, casatasks or PyBDSF (tests/test_hour_v_item9.py).

For every baseline, channel and cross-hand correlation (XY and YX), the plain unweighted mean of the unflagged samples
over the hour's integrations is subtracted from every sample of that baseline, channel and correlation.  A flagged sample
enters neither the mean's sum nor its count.  An entry with fewer unflagged samples than max(2, MIN_FRAC x the hour's
integrations) gets no subtraction.  The result goes into a separate column, COLUMN, which only the hour V step images (pol
V, category deep): image() writes it just before that step's wsclean run and removes it right after, so the MS carries
the extra column (as large as its source column) only during that one run; the MS's record of the step stays.  XX and YY are copied unchanged, so
Stokes I is unchanged; the flags are untouched.  The snapshot and 10-minute steps read the unmodified column: an own-hour
mean cannot be subtracted from data of another time resolution (Gregg 2026-11-29).  The estimator is the peel study's
(scripts/hour_mean_subtract.py --cross-only, its lines 133-137), so v2, the GPU pipeline and the study compute the same
number.  clv15 production keeps today's hour V product until the cutover."""
import numpy as np

# The step's v2-only rules are kept here, not in exopipe/common/pipeline_config.py: the dewarp content-test child imports
# production's pipeline_config.py, and gate G-D0b (lib/dewarp/steps_common.CHILD_MODULES) requires it to equal the branch
# text byte for byte.
HOUR_V_OWN_MEAN_SUBTRACT = True     # the hour V step images COLUMN
MIN_FRAC = 0.5                      # an entry needs at least max(2, MIN_FRAC x integrations) unflagged samples
# Values set by a ruling of Gregg's, 'hour_v_step.NAME' -> its ledger IDs (/lustre/gh/main/clv15/fix_ledger.csv): item 9
# approved on 2026-11-27, and his decision of the same day to subtract the own hour in Stokes V.  A ruled value changes only
# with a new ruling: tests/test_ruled_config.py pins the values.
_ITEM9 = ('PEEL-CHANGES-APPROVED-GREGG-20261127', 'PEEL-DECISIONS-GREGG-20261127')
RULED = {'hour_v_step.HOUR_V_OWN_MEAN_SUBTRACT': _ITEM9, 'hour_v_step.MIN_FRAC': _ITEM9}

STEP_VERSION = "hour_v_own_mean 1.0 (2026-11-29)"
COLUMN = "V_OWN_HOUR_MEAN_SUB_DATA"
RECORD_KEYWORD = "HOUR_V_OWN_MEAN"
CHUNK_ROWS = 100000
XY_YX = slice(1, 3)                 # correlation order XX, XY, YX, YY (checked in run_step)


def selected(step):
    """True for the hour Stokes V imaging step only (pol V, category deep)."""
    return step['pol'] == 'V' and step['category'] == 'deep'


def imaging_args(step):
    """The wsclean arguments of an IMAGING_STEPS entry: the hour V step reads COLUMN when the step is on; every other step
    keeps its arguments (and so wsclean's default column)."""
    args = list(step['args'])
    if not (HOUR_V_OWN_MEAN_SUBTRACT and selected(step)):
        return args
    if '-data-column' in args:
        raise ValueError(f"{step['suffix']}: its arguments already name a data column")
    return args + ['-data-column', COLUMN]


def source_column(colnames):
    """The column wsclean images by default, which the subtraction starts from: CORRECTED_DATA when present, else DATA."""
    return "CORRECTED_DATA" if "CORRECTED_DATA" in colnames else "DATA"


def _sum_by(idx, vals, nb):
    """vals summed over the rows that share a baseline number idx (0..nb-1)."""
    order = np.argsort(idx, kind="stable")
    si = idx[order]
    starts = np.flatnonzero(np.r_[True, si[1:] != si[:-1]])
    out = np.zeros((nb,) + vals.shape[1:], vals.dtype)
    out[si[starts]] = np.add.reduceat(vals[order], starts, axis=0)
    return out


def own_hour_mean(t, col):
    """Pass 1 over the MS table t: (mean, idx, integrations, entries subtracted, entries).  mean[b, chan, corr] is complex64,
    zero in XX and YY and where an entry has too few unflagged samples; idx is each row's baseline number."""
    a1, a2 = np.asarray(t.getcol("ANTENNA1")), np.asarray(t.getcol("ANTENNA2"))
    used = len(np.unique(t.getcol("TIME")))
    _, idx = np.unique(a1.astype(np.int64) * 100000 + a2, return_inverse=True)
    idx = idx.ravel()
    nb = int(idx.max()) + 1 if idx.size else 0
    s = n = None
    for start in range(0, t.nrows(), CHUNK_ROWS):
        m = min(CHUNK_ROWS, t.nrows() - start)
        d = np.asarray(t.getcol(col, startrow=start, nrow=m))[..., XY_YX]
        ok = ~np.asarray(t.getcol("FLAG", startrow=start, nrow=m))[..., XY_YX]
        if s is None:
            s = np.zeros((nb,) + d.shape[1:], np.complex128)
            n = np.zeros((nb,) + d.shape[1:], np.int64)
        s += _sum_by(idx[start:start + m], np.where(ok, d, 0).astype(np.complex128), nb)
        n += _sum_by(idx[start:start + m], ok.astype(np.int64), nb)
    good = n >= max(2, MIN_FRAC * used)
    mean = np.zeros((nb, s.shape[1], 4), np.complex64)
    mean[..., XY_YX] = np.where(good, s / np.maximum(n, 1), 0).astype(np.complex64)
    return mean, idx, used, int(good.sum()), int(good.size)


def subtract(t, col, mean, idx, add_column):
    """Pass 2: COLUMN = col - mean of the row's baseline, row by row (XX and YY minus zero, so bitwise unchanged).
    add_column(t, col, COLUMN) creates COLUMN like col when it is missing."""
    if COLUMN not in t.colnames():
        add_column(t, col, COLUMN)
    for start in range(0, t.nrows(), CHUNK_ROWS):
        m = min(CHUNK_ROWS, t.nrows() - start)
        d = np.asarray(t.getcol(col, startrow=start, nrow=m))
        t.putcol(COLUMN, (d - mean[idx[start:start + m]]).astype(d.dtype), startrow=start, nrow=m)


def casacore_add_column(t, src, name):
    """add_column for a casacore table: name gets src's description and a storage manager of its own like src's."""
    from casacore.tables import makecoldesc    # here, so that importing this module needs no casacore
    dm = t.getdminfo(src)
    dm["NAME"] = f"{name}_DM"
    t.addcols(makecoldesc(name, t.getcoldesc(src)), dm)


def casacore_remove_column(t, name):
    """remove_column for a casacore table: the column goes, and its storage manager's file with it."""
    t.removecols(name)


def drop_column(table, concat_ms, remove_column, subband, logger, when="after the hour V imaging"):
    """Remove COLUMN from the MS when it is there, and return whether it was; the record RECORD_KEYWORD stays.  A failure
    raises RuntimeError."""
    try:
        with table(concat_ms, ack=False, readonly=False) as t:
            had = COLUMN in t.colnames()
            if had:
                remove_column(t, COLUMN)
    except Exception as e:
        raise RuntimeError(f"{subband}: {COLUMN} could not be removed {when}: {e}") from e
    if had:
        logger.info(f"{subband}: {COLUMN} removed {when}")
    return had


def image(step, run_image, table, concat_ms, add_column, remove_column, subband, logger):
    """Run one IMAGING_STEPS entry's wsclean, run_image().  For the hour V step with HOUR_V_OWN_MEAN_SUBTRACT on, COLUMN is
    written first (run_step) and removed right after the run, also when the run fails (that error is the one raised).  A
    COLUMN already in the MS was left by a run stopped between writing and removing it (out of memory, scancel, node loss):
    it is removed first, with a warning."""
    if not (HOUR_V_OWN_MEAN_SUBTRACT and selected(step)):
        return run_image()
    if drop_column(table, concat_ms, remove_column, subband, logger, when="before the hour V step"):
        logger.warning(f"{subband}: {COLUMN} was left in the MS by an earlier run that stopped between writing and removing"
                       " it; removed before the step writes it afresh")
    run_step(True, table, concat_ms, add_column, subband, logger)
    try:
        out = run_image()
    except BaseException:
        try:
            drop_column(table, concat_ms, remove_column, subband, logger)
        except Exception as e:                 # noqa: BLE001 (the imaging error is the one raised)
            logger.error(str(e))
        raise
    drop_column(table, concat_ms, remove_column, subband, logger)
    return out


def run_step(run, table, concat_ms, add_column, subband, logger):
    """Write COLUMN and the MS record RECORD_KEYWORD when run (HOUR_V_OWN_MEAN_SUBTRACT); returns whether it ran.  table
    opens an MS (casacore's, or a test stand-in).  Any error raises RuntimeError naming the subband: the hour V step is
    never imaged from a column the step did not finish."""
    if not run:
        return False
    try:
        with table(concat_ms, ack=False, readonly=False) as t:
            with table(concat_ms + "/POLARIZATION", ack=False) as p:
                corr = [int(c) for c in np.asarray(p.getcol("CORR_TYPE"))[0]]
            if corr != [9, 10, 11, 12]:
                raise ValueError(f"correlations {corr}, not XX, XY, YX, YY (9, 10, 11, 12)")
            col = source_column(t.colnames())
            mean, idx, used, nsub, nent = own_hour_mean(t, col)
            subtract(t, col, mean, idx, add_column)
            rec = (f"step_version={STEP_VERSION}; column={COLUMN}; source_column={col}; min_frac={MIN_FRAC}; "
                   f"integrations={used}; entries_subtracted={nsub} of {nent} (baseline x channel x XY,YX)")
            t.putkeyword(RECORD_KEYWORD, rec)
        logger.info(f"{subband}: hour V own-hour mean subtracted into {COLUMN}: {rec}")
    except Exception as e:
        raise RuntimeError(f"{subband}: the hour V own-hour mean step failed: {e}") from e
    return True
