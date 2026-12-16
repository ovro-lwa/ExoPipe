"""Known-bad baselines flagged before the peel (Gregg 2026-12-15, ledger
R-GREGG-20261215-PEEL-SHELTER-AC-LENNOX-PAIRS-ON-KNOWN-BAD-LIST-FLAGGED-EARLY-LWA128-LWA160-EXEMPLAR: "A source of RFI not
listed that should be included is the pairs directly affected by the shelter AC Lennox system. with LWA-128 & LWA-160 being
the exemplar. Those baselines should be on a bad baseline list that gets flagged early in the pipeline."; Gregg 2026-12-16,
R-GREGG-20261216-PEEL-FLAG-TIER1-AC-HOT-BASELINES-AND-ADJACENT-ARX-LINES-KNOWN-BAD-LIST-V2: "Flag the tier 1 hot baselines and
the adjacent ARX lines. It's good practice.").  Kept free of heavy imports so that it is tested without casacore
(tests/test_known_bad_flag.py).

THE LIST.  The hot-baseline step's known-bad list, exopipe/phase1/known_bad_baselines.json (list_version 2 since 2026-12-16:
the 20 pairs of list_version 1, the shelter air-conditioner tier-1 pairs and the pairs on adjacent ARX input slots), read by
that step's one loader (hot_baseline_step.load_known_bad) and matched to a set's antennas by its one matcher
(hot_baseline_step.known_bad_rows); this module parses nothing itself.  Their refusals are this step's gates: a list that
cannot be read, lacks a top-level field, holds an entry without two antennas, a reason and an evidence, pairs an antenna with
itself or lists a pair twice REFUSES the subband before anything is staged (load_list); a listed antenna that a set's ANTENNA
table does not name, or a table that names an antenna number twice, REFUSES the subband (flag_known_bad).
tests/test_ruled_config.py pins the list (version, rulings, sha256, pairs).

THE STEP.  On each staged 10-second set, after the exact-zero and line-channel flags and before the bad-antenna flags, the
calibration and the peel (process_subband.stage_and_calibrate): every row whose two antennas are a listed pair (in either
order), at any length, is flagged in all channels and all four correlations: FLAG becomes the old flags OR the listed rows;
DATA is not changed and no other row's FLAG changes.  The hot-baseline step flags the same list again after the peel, on the
hour's concatenation (hot_baseline_step, step 5 of the image stage).

THE RECORD.  The list's part (file, path, list_version, rulings, sha256, number of pairs) and each set's result (the pairs
whose antennas the set names, the pairs with rows in the set, the rows flagged, the visibilities newly flagged, the listed
pairs without a row) go into the subband's staging record (process_subband.stage_and_calibrate, field 'known_bad_flags'),
which is archived with the subband's products (QA/)."""
import os

import numpy as np

from exopipe.common.exclusions import SubbandRefusal     # a refusal here refuses the subband (process_subband records it)
from exopipe.phase1 import hot_baseline_step              # the list's one loader and matcher (light imports)

STEP = "known_bad_flag"
FLAG_CHUNK_ROWS = 100000               # rows per read of ANTENNA1, ANTENNA2 and FLAG


def load_list(path=None):
    """The known-bad list of the file at path (default hot_baseline_step.KNOWN_BAD_PATH, the file beside the hot-baseline
    step), as hot_baseline_step.load_known_bad returns it (a KnownBadList, with the sha256 of the file's bytes).  REFUSES
    (SubbandRefusal, step STEP) a file that cannot be read or decoded and every refusal of the loader (a missing top-level
    field, an entry without two antennas, a reason and an evidence, a name of another form, a pair of one antenna with
    itself, a pair listed twice)."""
    path = path or hot_baseline_step.KNOWN_BAD_PATH
    try:
        return hot_baseline_step.load_known_bad(path)
    except (OSError, ValueError) as e:     # a JSON or UTF-8 decoding error is a ValueError
        raise SubbandRefusal(f"known-bad baseline list: {e}", step=STEP) from None


def list_record(known_bad):
    """The list's part of the staging record."""
    return {"list_file": os.path.basename(known_bad.path), "list_path": known_bad.path,
            "list_version": known_bad.list_version, "list_sha256": known_bad.sha256, "ruling": known_bad.ruling,
            "pairs": len(known_bad.entries)}


def flag_known_bad(table, ms, known_bad, chunk_rows=FLAG_CHUNK_ROWS):
    """Flags, in ms's FLAG column, every row of a known-bad pair (known_bad, a KnownBadList; either antenna order), in all
    channels and correlations, in chunks of chunk_rows rows; FLAG is written only where a chunk gains flags.  table is
    casacore's table (passed in, so the module imports no casacore).  Returns the record: pairs listed, pairs whose two
    antennas the set's ANTENNA table names (all of them, else refused), pairs with rows in the set, rows flagged,
    visibilities newly flagged, and the listed pairs without a row in the set (by name).  REFUSES (SubbandRefusal) a listed
    antenna the set's ANTENNA table does not name and a table that names an antenna number twice or a name of another form
    (hot_baseline_step.known_bad_rows); nothing is written then.  A row whose ANTENNA1 or ANTENNA2 is not a row of the
    ANTENNA table raises ValueError."""
    with table(os.path.join(ms, "ANTENNA"), ack=False) as ant:
        names = [str(n) for n in ant.getcol("NAME")]
    try:
        rows = hot_baseline_step.known_bad_rows(known_bad, names)
    except ValueError as e:
        raise SubbandRefusal(f"known-bad baseline flag: {os.path.basename(ms)}: {e}", step=STEP) from None
    listed = np.zeros((len(names), len(names)), dtype=bool)
    for ra, rb in rows:
        listed[ra, rb] = listed[rb, ra] = True
    n_rows = new = 0
    present = set()
    with table(ms, ack=False, readonly=False) as t:
        nrow = t.nrows()
        for r0 in range(0, nrow, chunk_rows):
            k = min(chunk_rows, nrow - r0)
            a1 = np.asarray(t.getcol("ANTENNA1", startrow=r0, nrow=k))
            a2 = np.asarray(t.getcol("ANTENNA2", startrow=r0, nrow=k))
            if min(a1.min(), a2.min()) < 0 or max(a1.max(), a2.max()) >= len(names):
                raise ValueError(f"{os.path.basename(ms)}: rows {r0}..{r0 + k - 1} name antenna rows outside the"
                                 f" ANTENNA table's {len(names)}")
            sel = listed[a1, a2]
            if not sel.any():
                continue
            n_rows += int(sel.sum())
            present.update(zip(np.minimum(a1[sel], a2[sel]).tolist(), np.maximum(a1[sel], a2[sel]).tolist()))
            flags = np.asarray(t.getcol("FLAG", startrow=r0, nrow=k))
            gain = int((~flags[sel]).sum())
            if gain:
                flags[sel] = True
                t.putcol("FLAG", flags, startrow=r0, nrow=k)
                new += gain
    without = sorted(f"{e.name_a}&{e.name_b}" for p, e in rows.items() if p not in present)
    return {"pairs_listed": len(known_bad.entries), "pairs_named_in_set": len(rows), "pairs_with_rows": len(present),
            "rows_flagged": n_rows, "newly_flagged": int(new), "pairs_without_rows": without}
