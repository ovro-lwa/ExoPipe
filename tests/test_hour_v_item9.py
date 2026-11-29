"""Peel-port item 9: process_subband's hour V imaging step images a column with each baseline's own-hour mean subtracted in
XY and YX (exopipe/phase1/hour_v_step.py), written just before that step's wsclean run and removed right after it; no other
step reads it.  Data-free, on a synthetic hour with a
stand-in for casacore's table.  Run: python tests/test_hour_v_item9.py
"""
import logging
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from exopipe.common import pipeline_config as config   # noqa: E402
from exopipe.phase1 import hour_v_step as hv            # noqa: E402

LOG = logging.getLogger("test_hour_v_item9")
NA, NT, NC = 5, 12, 3                                    # antennas (15 baselines with the autocorrelations), integrations, channels


class FakeTable:
    """the parts of casacore's table the step uses; the MS is a dict of columns, POLARIZATION a subtable"""
    store = {}

    def __init__(self, name, ack=False, readonly=True):
        self.name = name
        self.cols = FakeTable.store[name]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def nrows(self):
        return len(next(iter(self.cols.values())))

    def colnames(self):
        return [c for c in self.cols if c != "_keywords"]

    def getcol(self, c, startrow=0, nrow=-1):
        v = self.cols[c]
        return v[startrow:] if nrow < 0 else v[startrow:startrow + nrow]

    def putcol(self, c, v, startrow=0, nrow=-1):
        self.cols[c][startrow:startrow + len(v)] = v

    def putkeyword(self, k, v):
        self.cols.setdefault("_keywords", {})[k] = v


def add_column(t, src, name):
    t.cols[name] = np.zeros_like(t.cols[src])


def make_ms(name="hour.ms", corrected=False, corr=(9, 10, 11, 12), seed=1, nt=NT):
    """an hour of NT integrations, time-major rows; XY and YX carry a constant per baseline and channel (the ground term);
    two entries are flagged too often to be subtracted: 7 of 12 integrations (5 unflagged < 6) and 11 of 12 (1 < 2)"""
    rng = np.random.default_rng(seed)
    bl = [(i, j) for i in range(NA) for j in range(i, NA)]
    a1 = np.array([b[0] for b in bl] * nt, np.int32)
    a2 = np.array([b[1] for b in bl] * nt, np.int32)
    time = np.repeat(5.0e9 + 10.0 * np.arange(nt), len(bl))
    nb, nr = len(bl), len(bl) * nt
    ground = (rng.normal(size=(nb, NC, 4)) + 1j * rng.normal(size=(nb, NC, 4))) * 5
    data = (np.tile(ground, (nt, 1, 1)) + rng.normal(size=(nr, NC, 4)) + 1j * rng.normal(size=(nr, NC, 4))).astype(np.complex64)
    flag = rng.random((nr, NC, 4)) < 0.1
    flag[np.arange(nr) % nb == 3, 1, 1] = False
    flag[(np.arange(nr) % nb == 3) & (np.arange(nr) // nb < 7), 1, 1] = True       # baseline 3, channel 1, XY: 5 unflagged
    flag[(np.arange(nr) % nb == 4) & (np.arange(nr) // nb < 11), 2, 2] = True      # baseline 4, channel 2, YX: at most 1
    cols = {"ANTENNA1": a1, "ANTENNA2": a2, "TIME": time, "DATA": data, "FLAG": flag}
    if corrected:
        cols["CORRECTED_DATA"] = (data * 2).astype(np.complex64)
    FakeTable.store[name] = cols
    FakeTable.store[name + "/POLARIZATION"] = {"CORR_TYPE": np.array([list(corr)])}
    return cols


def remove_column(t, name):
    del t.cols[name]


def run(name="hour.ms", on=True):
    return hv.run_step(on, FakeTable, name, add_column, "50MHz", LOG)


def study_column(d, f, nb):
    """the peel study's estimator (scripts/hour_mean_subtract.py lines 70-90, 116, 135-136 and 105, --cross-only), one
    set per integration: s and n summed over the sets in time order, MEAN cast to complex64, XX and YY of MEAN zeroed"""
    s = np.zeros((nb, NC, 4), np.complex128)
    n = np.zeros((nb, NC, 4), np.uint16)
    for k in range(NT):
        dk, fk = d[k * nb:(k + 1) * nb], f[k * nb:(k + 1) * nb]
        s += np.where(fk, 0, dk)
        n += ~fk
    mean = np.where(n >= max(2, 0.5 * NT), s / np.maximum(n, 1), 0).astype(np.complex64)
    mean[..., 0] = 0
    mean[..., 3] = 0
    return np.concatenate([(d[k * nb:(k + 1) * nb] - mean).astype(d.dtype) for k in range(NT)])


def test_the_mean_of_xy_and_yx_is_zero_where_subtracted():
    c = make_ms()
    assert run() is True
    out, d, f, nb = c[hv.COLUMN], c["DATA"], c["FLAG"], NA * (NA + 1) // 2
    for b in range(nb):
        rows = np.arange(b, len(d), nb)
        for ch in range(NC):
            for k in (1, 2):
                ok = ~f[rows, ch, k]
                if ok.sum() >= max(2, hv.MIN_FRAC * NT):
                    assert abs(out[rows, ch, k][ok].mean()) < 1e-5, (b, ch, k, out[rows, ch, k][ok].mean())
                else:
                    assert np.array_equal(out[rows, ch, k], d[rows, ch, k]), (b, ch, k)
    assert np.array_equal(out[np.arange(3, len(d), nb), 1, 1], d[np.arange(3, len(d), nb), 1, 1])
    assert np.array_equal(out[np.arange(4, len(d), nb), 2, 2], d[np.arange(4, len(d), nb), 2, 2])


def test_xx_yy_flags_and_the_source_column_are_unchanged():
    c = make_ms()
    d0, f0 = c["DATA"].copy(), c["FLAG"].copy()
    run()
    assert np.array_equal(c[hv.COLUMN][..., 0], d0[..., 0]) and np.array_equal(c[hv.COLUMN][..., 3], d0[..., 3])
    assert np.array_equal(c["DATA"], d0) and np.array_equal(c["FLAG"], f0)


def test_the_column_is_the_studys_number():
    c = make_ms()
    want = study_column(c["DATA"], c["FLAG"], NA * (NA + 1) // 2)
    old = hv.CHUNK_ROWS
    try:
        for chunk in (old, 7):                                   # one chunk, and chunks that split integrations
            hv.CHUNK_ROWS = chunk
            run()
            got = c[hv.COLUMN]
            assert got.dtype == want.dtype and np.allclose(got, want, rtol=1e-6, atol=1e-6), np.abs(got - want).max()
    finally:
        hv.CHUNK_ROWS = old


def test_corrected_data_is_the_source_when_present():
    c = make_ms(corrected=True)
    run()
    want = study_column(c["CORRECTED_DATA"], c["FLAG"], NA * (NA + 1) // 2)
    assert np.allclose(c[hv.COLUMN], want, rtol=1e-6, atol=1e-6)
    assert "source_column=CORRECTED_DATA;" in c["_keywords"][hv.RECORD_KEYWORD]


def test_a_rerun_gives_the_same_column_and_the_record():
    c = make_ms()
    run()
    first = c[hv.COLUMN].copy()
    run()
    assert np.array_equal(c[hv.COLUMN], first)
    rec = c["_keywords"][hv.RECORD_KEYWORD]
    assert rec.startswith(f"step_version={hv.STEP_VERSION}; column={hv.COLUMN}; source_column=DATA; min_frac=0.5;"
                          f" integrations={NT}; entries_subtracted="), rec


def test_two_integrations_need_both_unflagged():
    """with 2 integrations an entry needs 2 unflagged samples (the floor of 2), not 1 (half of 2)"""
    c = make_ms(nt=2)
    nb = NA * (NA + 1) // 2
    c["FLAG"][:] = False
    c["FLAG"][5, 0, 1] = True                                    # baseline 5, channel 0, XY: 1 of 2 unflagged
    run()
    rows = np.arange(5, 2 * nb, nb)
    assert np.array_equal(c[hv.COLUMN][rows, 0, 1], c["DATA"][rows, 0, 1])
    assert abs(c[hv.COLUMN][rows, 0, 2].mean()) < 1e-5                  # its YX: both unflagged, subtracted


def test_flagged_samples_never_enter_the_mean():
    """flagged XY/YX values changed to huge numbers leave the mean, so every unflagged sample of the column, unchanged"""
    c = make_ms()
    run()
    first = c[hv.COLUMN].copy()
    f = c["FLAG"]
    huge = np.zeros_like(c["DATA"])
    huge[..., 1:3] = np.where(f[..., 1:3], 1e6 + 1e6j, 0)
    c["DATA"] = (c["DATA"] + huge).astype(np.complex64)
    run()
    assert f[..., 1:3].sum() > 50
    assert np.array_equal(c[hv.COLUMN][~f], first[~f]), "a flagged value entered the mean"


def test_the_column_exists_only_while_the_hour_v_step_images():
    """image() writes the column just before the hour V step's wsclean run and removes it right after, also when the run
    fails; every other step runs without it; the record stays"""
    nb = NA * (NA + 1) // 2
    for step in config.IMAGING_STEPS:
        c = make_ms()
        want = study_column(c["DATA"], c["FLAG"], nb)
        seen = []

        def run_image():
            seen.append(np.allclose(c[hv.COLUMN], want, rtol=1e-6, atol=1e-6) if hv.COLUMN in c else None)
            return "ran"

        assert hv.image(step, run_image, FakeTable, "hour.ms", add_column, remove_column, "50MHz", LOG) == "ran"
        assert hv.COLUMN not in c, step["suffix"]
        if hv.selected(step):
            assert seen == [True] and hv.RECORD_KEYWORD in c["_keywords"], step["suffix"]
        else:
            assert seen == [None] and "_keywords" not in c, step["suffix"]
    vstep = [s for s in config.IMAGING_STEPS if hv.selected(s)][0]
    c = make_ms()

    def failing():
        assert hv.COLUMN in c
        raise RuntimeError("wsclean failed")
    try:
        hv.image(vstep, failing, FakeTable, "hour.ms", add_column, remove_column, "50MHz", LOG)
        raise AssertionError("a failed hour V image did not raise")
    except RuntimeError as e:
        assert str(e) == "wsclean failed", e
    assert hv.COLUMN not in c

    def bad_remove(t, name):
        raise OSError("disk")
    make_ms()
    try:
        hv.image(vstep, lambda: "ran", FakeTable, "hour.ms", add_column, bad_remove, "50MHz", LOG)
        raise AssertionError("a failed removal did not raise")
    except RuntimeError as e:
        assert "could not be removed after the hour V imaging: disk" in str(e), e
    old = hv.HOUR_V_OWN_MEAN_SUBTRACT
    try:
        hv.HOUR_V_OWN_MEAN_SUBTRACT = False
        c = make_ms()
        assert hv.image(vstep, lambda: hv.COLUMN in c, FakeTable, "hour.ms", add_column, remove_column, "50MHz", LOG) is False
    finally:
        hv.HOUR_V_OWN_MEAN_SUBTRACT = old


def test_a_column_left_by_a_killed_run_is_removed_first():
    """a column left by a run stopped between writing and removing it (out of memory, scancel, node loss) is removed before
    the step, with a warning; the step then writes it afresh and removes it after the run"""
    vstep = [s for s in config.IMAGING_STEPS if hv.selected(s)][0]
    c = make_ms()
    want = study_column(c["DATA"], c["FLAG"], NA * (NA + 1) // 2)
    c[hv.COLUMN] = np.full_like(c["DATA"], 7 + 7j)
    removed, seen, warned = [], [], []

    def rm(t, name):
        removed.append(name)
        remove_column(t, name)

    class Log:
        def info(self, m):
            pass

        def warning(self, m):
            warned.append(m)

        def error(self, m):
            pass

    def run_image():
        seen.append(np.allclose(c[hv.COLUMN], want, rtol=1e-6, atol=1e-6))
        return "ran"
    assert hv.image(vstep, run_image, FakeTable, "hour.ms", add_column, rm, "50MHz", Log()) == "ran"
    assert removed == [hv.COLUMN, hv.COLUMN] and seen == [True] and hv.COLUMN not in c, (removed, seen)
    assert len(warned) == 1 and "left in the MS by an earlier run" in warned[0], warned
    make_ms()
    warned.clear()
    assert hv.image(vstep, lambda: "ran", FakeTable, "hour.ms", add_column, remove_column, "50MHz", Log()) == "ran"
    assert not warned, "a warning without a column left behind"


def test_off_wrong_correlations_and_errors():
    c = make_ms()
    assert run(on=False) is False and hv.COLUMN not in c
    make_ms(corr=(5, 6, 7, 8))
    try:
        run()
        raise AssertionError("circular correlations were not refused")
    except RuntimeError as e:
        assert str(e).startswith("50MHz: the hour V own-hour mean step failed: correlations [5, 6, 7, 8]"), e


def test_only_the_hour_v_step_reads_the_column():
    seen = 0
    for step in config.IMAGING_STEPS:
        args = hv.imaging_args(step)
        if step["pol"] == "V" and step["category"] == "deep":
            assert args == list(step["args"]) + ["-data-column", hv.COLUMN]
            seen += 1
        else:
            assert args == list(step["args"]), step["suffix"]
    assert seen == 1, f"{seen} hour V steps"
    old = hv.HOUR_V_OWN_MEAN_SUBTRACT
    try:
        hv.HOUR_V_OWN_MEAN_SUBTRACT = False
        assert all(hv.imaging_args(s) == list(s["args"]) for s in config.IMAGING_STEPS)
    finally:
        hv.HOUR_V_OWN_MEAN_SUBTRACT = old
    try:
        hv.imaging_args({"pol": "V", "category": "deep", "suffix": "x", "args": ["-data-column", "DATA"]})
        raise AssertionError("a step naming its own column was not refused")
    except ValueError:
        pass


def test_process_subband_images_every_step_through_the_step():
    """every IMAGING_STEPS wsclean run goes through hour_v_step.image, after the hot-baseline step"""
    src = open(os.path.join(ROOT, "exopipe", "phase1", "process_subband.py"), encoding="utf-8").read()
    call = ("hour_v_step.image(step, lambda: run_subprocess(cmd, f\"Imaging {step['suffix']}\"), table, concat_ms,\n"
            "                                  hour_v_step.casacore_add_column, hour_v_step.casacore_remove_column, subband_val, logger)")
    assert src.count(call) == 1, "process_subband does not image through hour_v_step.image as expected"
    assert src.count("run_subprocess(cmd, f\"Imaging {step['suffix']}\")") == 1, "a wsclean run outside the step"
    assert "hour_v_step.run_step(" not in src
    assert src.index("hot_baseline_step.run_step(") < src.index("for step in config.IMAGING_STEPS:") < src.index(call)
    assert src.count("+ hour_v_step.imaging_args(step)") == 1 and "+ step['args']" not in src


TESTS = [test_the_mean_of_xy_and_yx_is_zero_where_subtracted, test_xx_yy_flags_and_the_source_column_are_unchanged,
         test_the_column_is_the_studys_number, test_corrected_data_is_the_source_when_present,
         test_a_rerun_gives_the_same_column_and_the_record, test_two_integrations_need_both_unflagged,
         test_flagged_samples_never_enter_the_mean, test_the_column_exists_only_while_the_hour_v_step_images,
         test_a_column_left_by_a_killed_run_is_removed_first,
         test_off_wrong_correlations_and_errors,
         test_only_the_hour_v_step_reads_the_column, test_process_subband_images_every_step_through_the_step]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:                 # noqa: BLE001 (a failing test is reported, the others still run)
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
