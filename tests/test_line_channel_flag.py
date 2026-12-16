"""Line-channel flags (exopipe/phase1/line_channel_flag.py): the pinned list, its placement on raw (24 kHz) and archived
(95.7 kHz, 4 raw channels) channel axes, the refusals, the FLAG write, and the place of the step in process_subband's
setup stage (after the exact-zero flag, before the bad-antenna flags, the calibration and the peel).
Data-free (casacore is replaced by a fake table).  Run: python tests/test_line_channel_flag.py
"""
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from exopipe.common.exclusions import SubbandRefusal   # noqa: E402
from exopipe.phase1 import line_channel_flag as lcf     # noqa: E402

R = lcf.RAW_CHANNEL_HZ
SUB50 = 8     # the 50 MHz subband's index: raw channels 1536-1727 (read 2026-12-11 on 20261114_022023_50MHz_averaged.ms)


def archive_axis(i):
    """subband i's 48 archived channels: 4 raw channels each from the subband's first (chanbin 4)"""
    m = np.arange(48)
    return (560 + 192 * i + 4 * m + 1.5) * R, np.full(48, 4 * R)


def raw_axis(i):
    k = np.arange(192)
    return (560 + 192 * i + k) * R, np.full(192, R)


def refused(fn, *a):
    try:
        fn(*a)
    except SubbandRefusal as e:
        assert e.step == lcf.STEP, e.step
        return str(e)
    raise AssertionError("not refused")


def test_the_pinned_list_holds_38_raw_channels_in_31_coarse_channels():
    raw, path, sha = lcf.load_list()
    assert sha == lcf.LIST_SHA256 and os.path.basename(path) == lcf.LIST_FILE
    assert len(raw) == 38, len(raw)
    coarse = {(g // 192, (g % 192) // 4) for g in raw}
    assert len(coarse) == 31, len(coarse)                  # 28 of the 768 (Gregg's ruling of 2026-12-11) + 3
    assert {1536 + 82, 1536 + 91, 1536 + 117} <= set(raw)  # the three 50 MHz lines of the located emitter (2026-12-11)
    assert {g // 192 for g in raw} == set(range(16))
    assert 109 in raw                                      # 13MHz channel 109, 16.0063 MHz (16 MHz, 6.35 kHz below its center)


def test_a_missing_or_changed_list_is_refused():
    d = tempfile.mkdtemp()
    try:
        assert "missing" in refused(lcf.load_list, d)
        src = os.path.join(lcf.LIST_DIR, lcf.LIST_FILE)
        with open(src, "rb") as f:
            b = f.read()
        with open(os.path.join(d, lcf.LIST_FILE), "wb") as f:
            f.write(b.replace(b",yes,", b",no,", 1))
        assert "not the pinned" in refused(lcf.load_list, d)
    finally:
        shutil.rmtree(d)


HEAD = "subband,channel_0_to_191,channel_center_MHz,line_MHz,class,in_flag_list,nights_on_record,evidence,source_file\n"


def _with_list(text, fn):
    """fn(list_dir, list_file, sha256) on a list file holding ``text``, pinned to its own sha256"""
    import hashlib
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "l.csv")
        with open(p, "w") as f:
            f.write(text)
        with open(p, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        return fn(d, "l.csv", sha)
    finally:
        shutil.rmtree(d)


def _list_refusal(text):
    return _with_list(text, lambda *a: refused(lcf.load_list, *a))


def test_a_row_off_the_grid_or_in_the_wrong_subband_channel_is_refused():
    for row, why in (("13MHz,109,16.0083,16.0,x,yes,,,\n", "not on the raw channel grid"),
                     ("13MHz,108,16.0063,16.0,x,yes,,,\n", "not channel 108"),
                     ("18MHz,109,16.0063,16.0,x,yes,,,\n", "is in 13MHz, not 18MHz"),
                     ("13MHz,109,16.0063,16.0,x,Yes,,,\n", "in_flag_list is 'Yes', not yes or no"),
                     ("13MHz,10x,16.0063,16.0,x,yes,,,\n", "is not a number"),
                     ("13MHz,109,nan,16.0,x,yes,,,\n", "not on the raw channel grid")):
        assert why in _list_refusal(HEAD + row), (row, why)
    assert "has no column in_flag_list" in _list_refusal(HEAD.replace("in_flag_list", "flag") + "13MHz,109,16.0063,16.0,x,yes,,,\n")
    assert _with_list(HEAD + "13MHz,79,15.2886,15.2886,x,no,,,\n", lcf.load_list)[0] == []   # a "no" row: read, not flagged


def test_subband_labels_are_the_configured_bands():
    from exopipe.common import phase2_config as cfg
    assert [lcf.subband_label(i) for i in range(16)] == ["13MHz"] + list(cfg.ALL_SUBBANDS)


def test_the_archive_axis_places_each_listed_raw_channel_in_its_coarse_channel():
    raw, _, _ = lcf.load_list()
    for i in range(16):
        f, w = archive_axis(i)
        g0, n = lcf.raw_extent(f, w)
        assert (n == 4).all() and (g0 == 192 * i + 4 * np.arange(48)).all()
        mask, held = lcf.channel_mask(f, w, raw)
        want = sorted({(g % 192) // 4 for g in raw if g // 192 == i})
        assert list(np.flatnonzero(mask)) == want, (i, list(np.flatnonzero(mask)), want)
        for j, gs in held.items():
            assert all(192 * i + 4 * j <= g < 192 * i + 4 * j + 4 for g in gs)
    # 52 MHz (a multiple of 4 MHz) is 9.3 kHz above raw channel 1613's center, so 1613 and its neighbor 1614 are listed:
    # both lie in coarse channel 19 of the 50 MHz subband
    f, w = archive_axis(SUB50)
    mask, held = lcf.channel_mask(f, w, raw)
    assert mask[19] and held[19] == [1613, 1614], held.get(19)
    # the located emitter's lines (raw 82, 91, 117 of 50 MHz) fall in coarse channels 20, 22 and 29
    assert held[20] == [1618] and held[22] == [1627] and held[29] == [1653], held


def test_the_raw_axis_flags_exactly_the_listed_channels():
    raw, _, _ = lcf.load_list()
    for i in range(16):
        f, w = raw_axis(i)
        mask, held = lcf.channel_mask(f, w, raw)
        assert sorted(192 * i + j for j in np.flatnonzero(mask)) == [g for g in raw if g // 192 == i]
        assert all(v == [192 * i + int(j)] for j, v in ((int(k), v) for k, v in held.items()))


def test_an_axis_off_the_raw_grid_is_refused():
    f, w = archive_axis(SUB50)
    assert "off the raw channel grid" in refused(lcf.raw_extent, f + 7e3, w)
    lcf.raw_extent(f + 5e3, w)                              # within the 6 kHz tolerance
    assert "not whole raw channels" in refused(lcf.raw_extent, f, np.full(48, 50e3))
    assert "channel frequencies" in refused(lcf.raw_extent, f, w[:47])
    for bad in (np.where(np.arange(48) == 5, np.nan, f), np.where(np.arange(48) == 5, np.inf, f)):
        assert "not a finite number" in refused(lcf.raw_extent, bad, w)
    assert "not a finite number" in refused(lcf.raw_extent, f, np.where(np.arange(48) == 5, np.nan, w))
    # an axis written two raw channels low (CHAN_FREQ at the lower channel edge) is on the raw grid but its blocks of 4 do
    # not start at the subband's first raw channel: refused, else a line at offset 2 or 3 would flag the wrong channel
    assert "not a block of 4 counted from its subband's first raw channel" in refused(lcf.raw_extent, f - 2 * R, w)
    # a block that straddles two subbands (5 raw channels, 1534..1538: aligned on its subband's blocks of 5) is refused
    assert "not a block of 5" in refused(lcf.raw_extent, np.array([(560 + 1534 + 2) * R]), np.array([5 * R]))


def test_a_descending_axis_flags_the_same_channels_reversed():
    raw, _, _ = lcf.load_list()
    for f, w in (archive_axis(SUB50), raw_axis(SUB50)):
        up, held_up = lcf.channel_mask(f, w, raw)
        down, held_down = lcf.channel_mask(f[::-1], -w[::-1], raw)
        assert (down == up[::-1]).all() and up.any()
        assert {f.size - 1 - j: v for j, v in held_down.items()} == held_up


class FakeTable:
    """the parts of casacore's table the step uses: an MS is FLAG + DATA columns; its SPECTRAL_WINDOW is CHAN_FREQ +
    CHAN_WIDTH (rows = spectral windows)"""
    cols = {}

    def __init__(self, name, ack=False, readonly=True):
        self.c, self.readonly = FakeTable.cols[name], readonly

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def nrows(self):
        return len(next(iter(self.c.values())))

    def getcol(self, col, startrow=0, nrow=-1):
        return self.c[col][startrow:startrow + nrow if nrow >= 0 else None].copy()

    def putcol(self, col, value, startrow=0, nrow=-1):
        assert not self.readonly, "a column written to a table opened read-only"
        assert col == "FLAG", f"{col} written"
        self.c[col][startrow:startrow + nrow] = value


def _fake_ms(name, f, w, rows=7, nspw=1):
    rng = np.random.default_rng(1)
    data = (rng.normal(size=(rows, f.size, 4)) + 1j * rng.normal(size=(rows, f.size, 4))).astype(np.complex64)
    flags = np.zeros((rows, f.size, 4), dtype=bool)
    flags[0, 19, 0] = True                                  # one visibility already flagged
    FakeTable.cols[name] = {"DATA": data, "FLAG": flags}
    FakeTable.cols[os.path.join(name, "SPECTRAL_WINDOW")] = {"CHAN_FREQ": np.tile(f, (nspw, 1)),
                                                             "CHAN_WIDTH": np.tile(w, (nspw, 1))}
    return data.copy(), flags.copy()


def test_the_step_writes_flag_only_and_records_what_it_did():
    raw, _, _ = lcf.load_list()
    f, w = archive_axis(SUB50)
    data0, flags0 = _fake_ms("a.ms", f, w)
    rec = lcf.flag_line_channels(FakeTable, "a.ms", raw, chunk_rows=3)
    mask, held = lcf.channel_mask(f, w, raw)
    fl = FakeTable.cols["a.ms"]["FLAG"]
    assert (fl == (flags0 | mask[None, :, None])).all()
    assert (FakeTable.cols["a.ms"]["DATA"] == data0).all()
    assert rec["flagged_channels"] == [int(j) for j in np.flatnonzero(mask)] and rec["n_channels"] == 48
    assert rec["newly_flagged"] == 7 * 4 * int(mask.sum()) - 1   # the visibility flagged before is not new
    assert rec["raw_channels_held"]["19"] == [1613, 1614] and rec["resolution_hz"] == 4 * R
    assert lcf.flag_line_channels(FakeTable, "a.ms", raw)["newly_flagged"] == 0   # a second pass adds nothing


def test_a_set_with_two_spectral_windows_is_refused_and_not_written():
    raw, _, _ = lcf.load_list()
    f, w = archive_axis(SUB50)
    _, flags0 = _fake_ms("b.ms", f, w, nspw=2)
    assert "2 spectral windows" in refused(lcf.flag_line_channels, FakeTable, "b.ms", raw)
    assert (FakeTable.cols["b.ms"]["FLAG"] == flags0).all()


def test_process_subband_checks_the_list_first_and_flags_lines_after_zeros_before_antennas_calibration_and_peel():
    with open(os.path.join(ROOT, "exopipe", "phase1", "process_subband.py")) as f:
        src = f.read()
    body = src[src.index("def stage_and_calibrate("):src.index("def concat_and_record(")]
    ld = body.index("line_channel_flag.load_list()")
    cp = body.index("utils.copy_and_prepare_files(")
    z = body.index("aoflagger_step.flag_exact_zeros(table, ms)")
    fl = body.index("line_channel_flag.flag_line_channels(table, ms, raw_lines)")
    a = body.index("utils.run_antenna_flagging(")
    c = body.index("utils.apply_calibration(")
    assert ld < cp < z < fl < a < c                         # the list is checked before anything is staged
    assert body.count("'line_flags': line_flags") == 4     # the line-flag, known-bad-flag and MNC refusals, the final record
    assert "from exopipe.phase1 import line_channel_flag" in src


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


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
