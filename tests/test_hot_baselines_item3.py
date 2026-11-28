"""Hot-baseline flagging, peel-port item 3 and cutover row 30 (exopipe/phase1/hot_baseline_worker.py), data-free.

casacore.tables.table is replaced by an in-memory stand-in (CI has no python-casacore), and the MS helpers that need the
array wiring are stubbed.  What is tested:
- flagged samples are left out of the matrices (row 30); without flags the matrices are the old arithmetic's;
- a baseline whose every sample is flagged is NaN and changes no other baseline's verdict;
- a listed baseline shorter than min_flag_baseline_m stays in the list, is not flagged and does not count toward its
  antennas; a longer one is flagged; the list file holds both, with the evidence and the provenance;
- a read or flag-writing error raises (they used to return dummy matrices / print and go on);
- the amp-vs-uv evidence of a baseline above the envelope.
Run: python tests/test_hot_baselines_item3.py
"""
import csv
import os
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FakeTable:
    """casacore.tables.table over in-memory columns: FakeTable.DB[name] = {column: array}."""
    DB = {}
    FAIL = set()            # names whose getcol / putcol raise

    def __init__(self, name, ack=False, readonly=True):
        self.name, self.readonly = name, readonly
        self.cols = FakeTable.DB[name]

    def nrows(self):
        return len(next(iter(self.cols.values())))

    def colnames(self):
        return list(self.cols)

    def getcol(self, c, startrow=0, nrow=-1):
        if (self.name, "get") in FakeTable.FAIL:
            raise RuntimeError(f"read error in {self.name}")
        v = self.cols[c]
        return np.array(v[startrow:startrow + (nrow if nrow >= 0 else len(v))])

    def putcol(self, c, v, startrow=0, nrow=-1):
        if (self.name, "put") in FakeTable.FAIL:
            raise RuntimeError(f"write error in {self.name}")
        assert not self.readonly
        self.cols[c][startrow:startrow + len(v)] = v

    def close(self):
        pass


try:
    import casacore.tables  # noqa: F401
except ImportError:
    _m, _t = types.ModuleType("casacore"), types.ModuleType("casacore.tables")
    _t.table = FakeTable
    _m.tables = _t
    sys.modules["casacore"], sys.modules["casacore.tables"] = _m, _t

from exopipe.phase1 import hot_baseline_worker as hbw   # noqa: E402

hbw.table = FakeTable


def _ms(name, n_ant, amp_of, flag_of=None, ntime=3, nchan=4, seed=1):
    """A fake MS: every cross baseline (and the autocorrelations) at ntime times; amp_of(a1, a2, t, c, p) and
    flag_of(a1, a2, t, c, p) give each sample."""
    rng = np.random.default_rng(seed)
    a1, a2 = [], []
    for t in range(ntime):
        for i in range(n_ant):
            for j in range(i, n_ant):
                a1.append(i); a2.append(j)
    a1, a2 = np.array(a1), np.array(a2)
    nr = len(a1)
    data = np.zeros((nr, nchan, 4), np.complex64)
    flag = np.zeros((nr, nchan, 4), bool)
    for r in range(nr):
        t = r // (n_ant * (n_ant + 1) // 2)
        for c in range(nchan):
            for p in range(4):
                data[r, c, p] = amp_of(a1[r], a2[r], t, c, p) * np.exp(1j * rng.uniform(0, 2 * np.pi))
                flag[r, c, p] = bool(flag_of(a1[r], a2[r], t, c, p)) if flag_of else False
    FakeTable.DB[name] = {"ANTENNA1": a1, "ANTENNA2": a2, "CORRECTED_DATA": data, "FLAG": flag}
    FakeTable.DB[name + "::ANTENNA"] = {"NAME": np.array([f"LWA{i:03d}" for i in range(n_ant)])}
    return name


def test_flagged_samples_are_left_out():
    ms = _ms("flags.ms", 5, lambda i, j, t, c, p: 1000.0 if 4 in (i, j) or (i, j, t, c) == (0, 1, 1, 2) else 1.0,
             lambda i, j, t, c, p: 4 in (i, j) or (i, j, t, c) == (0, 1, 1, 2))
    mean, std, n = hbw.get_data_matrix(ms)
    assert n == 5
    for pol in ("XX", "XY", "YX", "YY"):
        m = mean[pol]
        assert np.all(np.isnan(m[4, :4])) and np.all(np.isnan(m[:4, 4])), "a baseline with every sample flagged is NaN"
        assert np.allclose(m[0, 1], 1.0, rtol=1e-6) and np.allclose(m[1, 0], 1.0, rtol=1e-6), "flagged junk left out"
        assert np.allclose(m[2, 3], 1.0, rtol=1e-6)


def test_without_flags_the_old_arithmetic():
    ms = _ms("noflags.ms", 6, lambda i, j, t, c, p: 1.0 + 0.1 * i + 0.01 * j + 0.001 * t + 0.0001 * c + p, seed=3)
    mean, std, n = hbw.get_data_matrix(ms)
    d = FakeTable.DB[ms]
    cross = d["ANTENNA1"] != d["ANTENNA2"]
    amp = np.nanmean(np.abs(d["CORRECTED_DATA"][cross]), axis=1)     # the version before: every sample
    a1, a2 = d["ANTENNA1"][cross], d["ANTENNA2"][cross]
    for k, pol in enumerate(("XX", "XY", "YX", "YY")):
        for i in range(n):
            for j in range(i + 1, n):
                sel = (a1 == i) & (a2 == j)
                v = amp[sel, k]
                assert mean[pol][i, j] == np.sum(v.astype(np.float64)) / len(v), (pol, i, j)


def _matrix(n, hot=(), seed=5):
    rng = np.random.default_rng(seed)
    m = 1.0 + 0.01 * rng.standard_normal((n, n))
    m = (m + m.T) / 2
    for i, j in hot:
        m[i, j] = m[j, i] = 50.0
    np.fill_diagonal(m, np.nan)
    return m


def test_a_nan_row_changes_no_other_verdict():
    n = 30
    m = _matrix(n, hot=[(2, 7), (11, 20)])
    m_nan = m.copy()
    m_nan[25, :] = np.nan
    m_nan[:, 25] = np.nan                              # antenna 25: every sample flagged
    sub = np.delete(np.delete(m, 25, axis=0), 25, axis=1)
    hot_nan, bad_nan, _ = hbw.identify_bad_components(m_nan, None, n, sigma_cut=5.0, threshold_percent=0.25)
    keep = [i for i in range(n) if i != 25]
    hot_sub, bad_sub, _ = hbw.identify_bad_components(sub, None, n, sigma_cut=5.0, threshold_percent=0.25)
    as_full = {tuple(sorted((keep[i], keep[j]))) for i, j in hot_sub}
    assert {tuple(sorted(map(int, b))) for b in hot_nan} == as_full == {(2, 7), (11, 20)}
    assert not any(25 in b for b in hot_nan) and 25 not in bad_nan and bad_nan == set()


def test_short_listed_baseline_not_flagged_and_listed(tmpdir=None):
    n = 40
    rng = np.random.default_rng(11)
    pos = np.zeros((n, 3))
    pos[:, 0], pos[:, 1] = rng.uniform(-300, 300, n), rng.uniform(-300, 300, n)
    pos[6] = pos[5] + np.array([28.0, 0.0, 0.0])       # 5-6: 28 m, above the 4-wavelength cut (24 m) and below 32 m
    long_pair, short_pair, dead = (3, 30), (5, 6), 12
    assert np.linalg.norm(pos[3] - pos[30]) > 32.0

    def amp(i, j, t, c, p):
        if dead in (i, j):
            return 1000.0                                # junk on a dead antenna, all flagged: never hot after row 30
        return 50.0 if (i, j) in (long_pair, short_pair) and p in (1, 2) else 1.0 + 0.002 * ((i * 7 + j * 3) % 11)

    ms = _ms("hot.ms", n, amp, lambda i, j, t, c, p: dead in (i, j), ntime=2, nchan=2, seed=13)
    import pandas as pd
    saved = {k: getattr(hbw, k) for k in ("get_ms_id_map", "build_complete_map", "get_antenna_positions",
                                           "get_mean_frequency", "plot_heatmap", "plot_diagnosis_figure")}
    try:
        hbw.get_ms_id_map = lambda ms_name: {}
        hbw.build_complete_map = lambda m: pd.DataFrame({"arx_id": np.arange(n) // 16, "arx_chan": np.arange(n) % 16})
        hbw.get_antenna_positions = lambda ms_name: pos
        hbw.get_mean_frequency = lambda ms_name: 50e6
        hbw.plot_heatmap = hbw.plot_diagnosis_figure = lambda *a, **k: None

        class A:
            col = "CORRECTED_DATA"; run_uv = False; run_heatmap = True; uv_window_size = 100; uv_sigma = 7.0
            uv_cut = 0.0; uv_cut_lambda = 4.0; sigma = 5.0; threshold = 0.25; apply_antenna_flags = True
            apply_baseline_flags = True; min_flag_baseline_m = 32.0
        A.ms = ms
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                hbw.run_diagnostics(A, __import__("logging").getLogger("test"))
                rows = list(csv.DictReader(open(f"{ms}_hot_baselines.csv")))
                report = open(f"{ms}_hot_component_report.txt").read()
            finally:
                os.chdir(cwd)
    finally:
        for k, v in saved.items():
            setattr(hbw, k, v)
    base = {(int(r["ant1"]), int(r["ant2"])): r for r in rows if r["kind"] == "baseline"}
    assert set(base) == {long_pair, short_pair}, base.keys()
    assert base[long_pair]["flagged"] == "true" and base[long_pair]["note"] == ""
    assert base[short_pair]["flagged"] == "false" and "shorter than 32 m" in base[short_pair]["note"]
    assert abs(float(base[short_pair]["length_m"]) - 28.0) < 0.01 and base[short_pair]["tests"] == "heatmap"
    for r in rows:
        assert r["ms"] == ms and r["step_version"] == hbw.STEP_VERSION and float(r["min_flag_baseline_m"]) == 32.0
        assert float(r["heatmap_sigma"]) == 5.0 and float(r["bad_antenna_threshold"]) == 0.25
    assert not [r for r in rows if r["kind"] == "antenna"], "no antenna is bad (the dead one's junk is flagged)"
    assert "shorter than 32 m (not flagged): 1" in report
    lines = report.splitlines()
    assert "\\n" not in report and len(lines) >= 4, "the report holds one entry per line"
    assert "  Listed baselines shorter than 32 m (not flagged): 1" in lines
    d = FakeTable.DB[ms]
    sel = lambda pr: (d["ANTENNA1"] == pr[0]) & (d["ANTENNA2"] == pr[1])
    assert d["FLAG"][sel(long_pair)].all(), "the long hot baseline is flagged"
    assert not d["FLAG"][sel(short_pair)].any(), "the short one is not"


def test_errors_raise():
    ms = _ms("err.ms", 4, lambda i, j, t, c, p: 1.0)
    FakeTable.FAIL = {(ms, "get")}
    try:
        hbw.get_data_matrix(ms)
        raise AssertionError("a read error must raise, not return dummy matrices")
    except RuntimeError as e:
        assert "read error" in str(e)
    FakeTable.FAIL = {(ms, "put")}
    try:
        hbw.apply_flags_to_ms(ms, {1}, [])
        raise AssertionError("a flag-writing error must raise")
    except RuntimeError as e:
        assert "write error" in str(e)
    finally:
        FakeTable.FAIL = set()


def test_amp_vs_uv_evidence():
    n = 60
    rng = np.random.default_rng(17)
    pos = np.zeros((n, 3))
    pos[:, 0], pos[:, 1] = rng.uniform(-400, 400, n), rng.uniform(-400, 400, n)
    m = 1.0 + 0.01 * rng.standard_normal((n, n))
    m = (m + m.T) / 2
    m[4, 9] = m[9, 4] = 9.0
    raw = {p: m.copy() for p in ("XX", "XY", "YX", "YY")}
    ev = {}
    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            bad = hbw.analyze_amp_vs_uv(raw, pos, n, 50e6, 7.0, "uvtest", window_size=50, evidence=ev)
        finally:
            os.chdir(cwd)
    assert (4, 9) in {tuple(sorted(map(int, b))) for b in bad} and (4, 9) in ev
    ratio, pol, a, env = ev[(4, 9)]
    assert pol in ("XX", "XY", "YX", "YY") and a == 9.0 and 1.0 < env < 9.0 and abs(ratio - a / env) < 1e-12


TESTS = [test_flagged_samples_are_left_out, test_without_flags_the_old_arithmetic, test_a_nan_row_changes_no_other_verdict,
         test_short_listed_baseline_not_flagged_and_listed, test_errors_raise, test_amp_vs_uv_evidence]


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
