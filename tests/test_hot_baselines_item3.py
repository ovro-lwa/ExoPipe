"""Hot-baseline flagging, peel-port item 3 and cutover row 30 (exopipe/phase1/hot_baseline_worker.py, and step 5 of
process_subband in exopipe/phase1/hot_baseline_step.py), data-free.

casacore.tables.table is replaced by an in-memory stand-in (CI has no python-casacore), and the MS helpers that need the
array wiring are stubbed.  What is tested:
- flagged samples are left out of the matrices (row 30); without flags the matrices are the old arithmetic's; a dead
  antenna (every sample flagged, junk values) changes no verdict through get_data_matrix and the heat map;
- a baseline whose every sample is flagged is NaN and changes no other baseline's verdict;
- the rule of Gregg's 2026-11-29 ruling (PEEL-DECISIONS-6-GREGG-20261129): both tests and their flags start at 8.5
  wavelengths at the subband's center (48.60 m at 50 MHz), so a hot shorter baseline is not tested, listed or flagged
  and ten of them leave their antenna good; the heat map's threshold is the study's length-local one (a copy of the
  study's arithmetic is the reference); a bad antenna's flags cover its short baselines; the known-bad list
  (exopipe/phase1/known_bad_baselines.json) is flagged at any length, does not count toward the antennas, matches the
  MS's names through one function (LWA128, LWA014 and LWA-128 alike) and refuses a name the MS does not have, a
  duplicate pair, a self-pair and a malformed file; the cutoff's frequency, the mean of the MS's CHAN_FREQ, is refused
  unless it lies within one channel width of the subband's center in cfg.SUBBAND_FREQ_HZ; the list holds every listed
  baseline and bad antenna with the evidence (each value with its local median and threshold), the data column read
  and the provenance (the MS's absolute path, the cutoff in wavelengths, Hz and meters, the known-bad list's version
  and sha256); the QA file <ms>_hot_baseline_tests.csv.gz holds every cross baseline's test values, from which every
  verdict can be recomputed (the heat map by a copy of the study's arithmetic, the amplitude test by its arithmetic
  written out with numpy, whose rolling median is checked against pandas'); the whole-antenna rule is "more than" the
  threshold; no flag set before the step is cleared, and the only new flags are the listed baselines' rows;
- the list is written, as the intended flags, before the flags; the MS's record (keyword HOT_BASELINE_FLAGS) is pending
  while they are written and done after, with the rule (the data column read, DATA on an MS without CORRECTED_DATA,
  among its values), the counts, the list's path and its sha256; the flags, the list and the record come before the
  plots (a plot error raises after them, and the report says so); a flag-writing error leaves the intended list, a
  pending record and a FAILED line in the report; a failure to write the pending record writes no flag;
- a rerun on an MS whose record is done, by this step version and rule (process_subband --resume_ms), reads nothing,
  leaves the FLAG column byte for byte and the first run's list and report as they are, and writes only a short report;
  a done record by another version or rule (a new cutoff or known-bad list, say) is refused, as is a pending one; the
  record's rule names every value that decides the flags (each one, changed alone, changes it); a fresh MS in the
  same folder (a re-made concatenation) is measured and flagged again under <ms>.run<k>_*, the earlier list kept; a
  run with the flags off writes no record;
- an MS, or a correlation, with no unflagged sample is refused before any output, and so is a correlation with fewer
  testable baselines than the window (100) in the amplitude test or the heat map (exactly 100 are tested), or with a
  robust SD of 0 at a tested baseline in either test, naming the correlation and the lengths (with the amplitude test
  on, a heat-map refusal comes after that test's plot); every value of step_args is required, and a cutoff, window or
  heat-map sigma other than the ruled one is refused when flags are written;
- the heat map reads (XY + YX) / 2 (a baseline hot in XY only or in YX only is listed, one hot in XX and YY only is
  not; the QA file's value is the mean of the two) and lists z > 5, not z = 5; the amplitude test leaves out a dead
  antenna's baselines in every correlation, which the heat map still tests;
- a read or flag-writing error raises (they used to return dummy matrices / print and go on);
- the amp-vs-uv evidence of a baseline above the envelope, with its local median (a call of the version before fails);
- process_subband's step 5 (hot_baseline_step.run_step): on without the worker is refused, a worker error fails the
  subband, the arguments are the ruled values, HOT_BASELINE_PARAMS', the subband's center and the shipped known-bad
  list, an unknown subband, run_heatmap_analysis False (the worker always runs the heat-map test) and run_uv_analysis
  False (it would drop the amplitude test) are refused, it
  runs the worker on an MS with the shipped list (its 20 baselines flagged), and process_subband calls it (read from its source: importing
  process_subband needs casatasks and PyBDSF).
Run: python tests/test_hot_baselines_item3.py
"""
import ast
import contextlib
import copy
import csv
import gzip
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


class FakeTable:
    """casacore.tables.table over in-memory columns and keywords: FakeTable.DB[name] = {column: array},
    FakeTable.KW[name] = {keyword: value}."""
    DB = {}
    KW = {}
    FAIL = set()            # (name, "get" | "put" | "kw"): getcol / putcol / putkeyword raise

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

    def keywordnames(self):
        return list(FakeTable.KW.setdefault(self.name, {}))

    def getkeyword(self, k):
        return FakeTable.KW[self.name][k]

    def putkeyword(self, k, v):
        if (self.name, "kw") in FakeTable.FAIL:
            raise RuntimeError(f"keyword write error in {self.name}")
        assert not self.readonly
        FakeTable.KW.setdefault(self.name, {})[k] = v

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
from exopipe.phase1 import hot_baseline_step as hbs     # noqa: E402
from exopipe.common import pipeline_config as config    # noqa: E402
from exopipe.common import phase2_config as cfg         # noqa: E402

hbw.table = FakeTable
F50 = 52433349.609375                  # the mean CHAN_FREQ (Hz) of an archived 50 MHz concatenation (2024-12-28)
CUT50 = 8.5 * hbw.C_LIGHT / F50        # the ruled cutoff there, 48.60 m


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
    FakeTable.KW[name] = {}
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
    pos = _layout(n, 41)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    dist_sub = np.delete(np.delete(dist, 25, axis=0), 25, axis=1)
    hot_nan, bad_nan, _ = hbw.identify_bad_components(m_nan, dist, n, None, 5.0, 0.25, 100)
    keep = [i for i in range(n) if i != 25]
    hot_sub, bad_sub, _ = hbw.identify_bad_components(sub, dist_sub, n, None, 5.0, 0.25, 100)
    as_full = {tuple(sorted((keep[i], keep[j]))) for i, j in hot_sub}
    assert {tuple(sorted(map(int, b))) for b in hot_nan} == as_full == {(2, 7), (11, 20)}
    assert not any(25 in b for b in hot_nan) and 25 not in bad_nan and bad_nan == set()


def _layout(n, seed):
    """n antennas at random in a 600 m square (z = 0)."""
    rng = np.random.default_rng(seed)
    pos = np.zeros((n, 3))
    pos[:, 0], pos[:, 1] = rng.uniform(-300, 300, n), rng.uniform(-300, 300, n)
    return pos


def _quiet(i, j):
    return 1.0 + 0.002 * ((i * 7 + j * 3) % 11)


@contextlib.contextmanager
def _stubs(n, pos, plot=None):
    """The MS helpers that need the array wiring, stubbed (the mean channel frequency of a 50 MHz MS: 8.5 wavelengths =
    48.60 m); the plots do nothing, or plot."""
    import pandas as pd
    names = ("get_ms_id_map", "build_complete_map", "get_antenna_positions", "get_mean_frequency", "plot_heatmap",
             "plot_diagnosis_figure")
    saved = {k: getattr(hbw, k) for k in names}
    try:
        hbw.get_ms_id_map = lambda ms_name: {}
        hbw.build_complete_map = lambda m: pd.DataFrame({"arx_id": np.arange(n) // 16, "arx_chan": np.arange(n) % 16})
        hbw.get_antenna_positions = lambda ms_name: pos
        hbw.get_mean_frequency = lambda ms_name: F50
        hbw.plot_heatmap = hbw.plot_diagnosis_figure = plot or (lambda *a, **k: None)
        yield
    finally:
        for k, v in saved.items():
            setattr(hbw, k, v)


def _kb(*pairs, version=1, sha="0" * 64):
    """A known-bad list of the given name pairs (any accepted name form), as load_known_bad returns one."""
    return hbs.KnownBadList("test_list.json", sha, version, "TEST-RULING", "2026-11-29",
                            tuple(hbs.KnownBadEntry(hbs.antenna_number(a), hbs.antenna_number(b), a, b, "test reason",
                                                    "test evidence") for a, b in pairs))


def _args(ms, **kw):
    """The step's arguments as process_subband passes them for 50 MHz (flags written, the amp-vs-uv test off, an empty
    known-bad list), with kw changed."""
    class A:
        col = "CORRECTED_DATA"; subband = "50MHz"; subband_center_hz = float(cfg.SUBBAND_FREQ_HZ["50MHz"]["center"])
        freq_tol_hz = float(cfg.CHANNEL_BW_HZ); min_baseline_wavelengths = 8.5; local_window = 100; sigma = 5.0
        run_uv = False; run_heatmap = True; uv_sigma = 7.0; threshold = 0.25; apply_antenna_flags = True
        apply_baseline_flags = True; known_bad = _kb()
    A.ms = ms
    for k, v in kw.items():
        setattr(A, k, v)
    return A


def _run_in(d, a, n, pos, plot=None):
    """run_diagnostics with its outputs in directory d; returns the absolute path it records for the MS."""
    cwd = os.getcwd()
    os.chdir(d)
    try:
        with _stubs(n, pos, plot=plot):
            hbw.run_diagnostics(a, logging.getLogger("test"))
        return os.path.abspath(a.ms)
    finally:
        os.chdir(cwd)


def _rows(d, stem):
    with open(os.path.join(d, f"{stem}_hot_baselines.csv"), newline="") as f:
        return list(csv.DictReader(f))


def _lines(d, stem):
    with open(os.path.join(d, f"{stem}_hot_component_report.txt")) as f:
        return f.read().splitlines()


def _tests(d, stem):
    """The QA file of every cross baseline's test values, as {(ant1, ant2): row}."""
    with gzip.open(os.path.join(d, f"{stem}_hot_baseline_tests.csv.gz"), "rt", newline="") as f:
        return {(int(r["ant1"]), int(r["ant2"])): r for r in csv.DictReader(f)}


def _read(d, f):
    with open(os.path.join(d, f), "rb") as fh:
        return fh.read()


def _record(ms):
    """The MS's hot-baseline record as a dict (its "key=value; ..." fields)."""
    return dict(x.split("=", 1) for x in FakeTable.KW[ms][hbw.STEP_RECORD_KEYWORD].split("; "))


def _pairs(rows):
    return {(int(r["ant1"]), int(r["ant2"])): r for r in rows if r["kind"] == "baseline"}


def _flags(ms, pr):
    """The FLAG samples of baseline pr's rows."""
    d = FakeTable.DB[ms]
    return d["FLAG"][(d["ANTENNA1"] == pr[0]) & (d["ANTENNA2"] == pr[1])]


def _hot_scenario(name, n=40, long_pair=(3, 30), short_pair=(5, 6), dead=12):
    """40 antennas (or n); hot in XY and YX: 3-30 (longer than the cutoff, 48.60 m at 50 MHz) and 5-6 (28 m, shorter);
    antenna 12 dead (every sample flagged, junk at 1000); other rows when given.  Returns ms, n, pos, the long and short
    pair."""
    pos = _layout(n, 11)
    pos[short_pair[1]] = pos[short_pair[0]] + np.array([28.0, 0.0, 0.0])
    assert np.linalg.norm(pos[long_pair[0]] - pos[long_pair[1]]) > CUT50

    def amp(i, j, t, c, p):
        if dead in (i, j):
            return 1000.0                                # junk on a dead antenna, all flagged: never hot after row 30
        return 50.0 if (i, j) in (long_pair, short_pair) and p in (1, 2) else _quiet(i, j)

    ms = _ms(name, n, amp, lambda i, j, t, c, p: dead in (i, j), ntime=2, nchan=2, seed=13)
    return ms, n, pos, long_pair, short_pair


def test_a_dead_antenna_changes_no_verdict():
    """Antenna 25's samples are all flagged and hold junk (1000): through get_data_matrix and the heat map it changes no
    verdict (the version before read the junk: antenna 25 came out bad, with all of its baselines listed)."""
    n, dead, hot = 30, 25, {(2, 7), (11, 20)}

    def amp(i, j, t, c, p):
        if dead in (i, j):
            return 1000.0
        return 50.0 if (i, j) in hot and p in (1, 2) else _quiet(i, j)

    ms = _ms("dead.ms", n, amp, lambda i, j, t, c, p: dead in (i, j), ntime=2, nchan=2, seed=29)
    mean, std, n_ant = hbw.get_data_matrix(ms)
    pos = _layout(n, 43)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    hm, bad, _ = hbw.identify_bad_components((mean["XY"] + mean["YX"]) / 2.0, dist, n_ant, None, 5.0, 0.25, 100)
    assert {tuple(sorted(map(int, b))) for b in hm} == hot and bad == set(), (sorted(map(tuple, hm))[:5], bad)


def test_a_short_hot_baseline_is_not_tested():
    """Both tests and their flags start at the cutoff, 8.5 wavelengths at the subband's center (48.60 m at 50 MHz; Gregg
    2026-11-29): the hot 28 m baseline 5-6 is not tested, listed or flagged; the hot long baseline 3-30 is listed by the
    heat map and flagged; its row holds the evidence (the value over its local median and threshold) and every row the
    provenance (the MS's absolute path, the cutoff in wavelengths, Hz and meters, the known-bad list's version and
    sha256)."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("hot.ms")
    with tempfile.TemporaryDirectory() as d:
        ms_abs = _run_in(d, _args(ms), n, pos)
        rows, lines, qa = _rows(d, ms), _lines(d, ms), _tests(d, ms)
    base = _pairs(rows)
    assert set(base) == {long_pair}, base.keys()
    r = base[long_pair]
    assert r["flagged"] == "true" and r["note"] == "" and r["tests"] == "heatmap", r
    assert (r["name1"], r["name2"]) == ("LWA003", "LWA030"), r
    assert float(r["heatmap_value"]) > float(r["heatmap_threshold"]) > float(r["heatmap_local_median"]) > 0, r
    assert abs(float(r["length_wavelengths"]) - float(r["length_m"]) * F50 / hbw.C_LIGHT) < 0.01, r
    for r in rows:
        assert r["ms"] == ms_abs and os.path.isabs(r["ms"]) and r["data_column"] == "CORRECTED_DATA"
        assert r["step_version"] == hbw.STEP_VERSION and r["subband"] == "50MHz"
        assert (float(r["cutoff_wavelengths"]), float(r["cutoff_frequency_hz"])) == (8.5, round(F50, 1)), r
        assert abs(float(r["cutoff_m"]) - CUT50) < 1e-4 and int(r["local_window"]) == 100, r
        assert float(r["heatmap_sigma"]) == 5.0 and float(r["bad_antenna_threshold"]) == 0.25
        assert r["known_bad_version"] == "1" and r["known_bad_sha256"] == "0" * 64
    assert not [r for r in rows if r["kind"] == "antenna"], "no antenna is bad (the dead one's junk is flagged)"
    assert len(lines) >= 4 and not any("\\n" in x for x in lines), "the report holds one entry per line"
    assert any(x.startswith("  Cutoff: 8.5 wavelengths = 48.60 m at 52.433350 MHz") for x in lines), lines
    assert "  Data column read: CORRECTED_DATA" in lines and f"  MS: {ms_abs}" in lines
    q = qa[short_pair]
    assert (q["heatmap_value"], q["listed_by"], q["flagged"]) == ("", "", "false"), q
    assert _flags(ms, long_pair).all(), "the long hot baseline is flagged"
    assert not _flags(ms, short_pair).any(), "the short one is not"


def test_short_baselines_do_not_make_an_antenna_bad():
    """Antenna 0 has ten hot 28 m baselines, more than the antenna rule's count, (40 - 1) x 0.25 = 9.75: they are shorter
    than the cutoff (48.60 m at 50 MHz), so no test lists them, and antenna 0 stays good (counting them would flag it and
    all its baselines); the QA file shows them not tested and not flagged."""
    n, hub, ring = 40, 0, list(range(1, 11))
    pos = _layout(n, 21)
    pos[hub] = 0.0
    for k, a in enumerate(ring):
        th = 2 * np.pi * k / len(ring)
        pos[a] = [28.0 * np.cos(th), 28.0 * np.sin(th), 0.0]
    hot = {(hub, a) for a in ring}
    ms = _ms("ring.ms", n, lambda i, j, t, c, p: 50.0 if (i, j) in hot and p in (1, 2) else _quiet(i, j), ntime=2,
             nchan=2, seed=19)
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms), n, pos)
        rows, qa = _rows(d, ms), _tests(d, ms)
    assert not _pairs(rows), sorted(_pairs(rows))
    assert all((qa[p]["heatmap_value"], qa[p]["listed_by"], qa[p]["flagged"]) == ("", "", "false") for p in hot)
    assert not [r for r in rows if r["kind"] == "antenna"], "antenna 0 is not bad"
    assert not FakeTable.DB[ms]["FLAG"].any(), "nothing is flagged"
    kv = _record(ms)
    assert kv["state"] == "done" and (kv["baselines"], kv["antennas"]) == ("0", "0"), "a run that flags nothing records it"


def test_a_bad_antennas_flags_cover_its_short_baselines():
    """Antenna 20 is bad through 12 hot long baselines (more than 9.75) and also has a hot 28 m baseline to 21, which no
    test lists (shorter than the cutoff): antenna 20's flags cover it, and the QA file says so; the list holds the 12,
    each flagged and also through the antenna, and antenna 20's row its count of listed baselines and the count it
    exceeds."""
    n, bad, near = 40, 20, 21
    pos = _layout(n, 23)
    pos[near] = pos[bad] + np.array([28.0, 0.0, 0.0])
    far = [a for a in range(n) if a not in (bad, near) and np.linalg.norm(pos[a] - pos[bad]) > CUT50][:12]
    assert len(far) == 12
    short = (bad, near)
    hot = {tuple(sorted((bad, a))) for a in far} | {short}
    ms = _ms("cover.ms", n, lambda i, j, t, c, p: 50.0 if (i, j) in hot and p in (1, 2) else _quiet(i, j), ntime=2,
             nchan=2, seed=23)
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms), n, pos)
        rows, qa = _rows(d, ms), _tests(d, ms)
    base = _pairs(rows)
    assert set(base) == hot - {short}, sorted(base)
    for pr in hot - {short}:
        assert base[pr]["flagged"] == "true" and base[pr]["note"] == f"also flagged through bad antenna {bad}", base[pr]
    assert (qa[short]["heatmap_value"], qa[short]["listed_by"], qa[short]["flagged"]) == ("", "", "true"), qa[short]
    ants = [r for r in rows if r["kind"] == "antenna"]
    assert [int(r["ant1"]) for r in ants] == [bad] and ants[0]["flagged"] == "true", ants
    assert int(ants[0]["hot_baselines"]) == 12 and float(ants[0]["antenna_threshold_count"]) == 9.75, ants[0]
    D = FakeTable.DB[ms]
    of_bad = (D["ANTENNA1"] == bad) | (D["ANTENNA2"] == bad)
    assert D["FLAG"][of_bad].all() and _flags(ms, short).all(), "antenna 20's samples are flagged, the 28 m one's too"
    assert not D["FLAG"][~of_bad].any(), "no other sample is flagged"


def test_known_bad_baselines_are_flagged_at_any_length_and_not_counted():
    """The known-bad list is flagged in every subband at any length and does not count toward the antennas (Gregg
    2026-11-29): antenna 0 has fifteen listed known-bad baselines, five of them 28 m long (shorter than the cutoff) and
    ten long, more than the antenna rule's count (9.75) even without the short ones, named in both accepted forms; all
    fifteen get baseline flags, each row with the list's reason, and antenna 0 stays good; nothing else is flagged, and
    the record counts them."""
    n, hub = 40, 0
    pos = _layout(n, 21)
    pos[hub] = 0.0
    ring = list(range(1, 6))
    for k, a in enumerate(ring):
        th = 2 * np.pi * k / len(ring)
        pos[a] = [28.0 * np.cos(th), 28.0 * np.sin(th), 0.0]
    far = [a for a in range(6, n) if np.linalg.norm(pos[a] - pos[hub]) > CUT50][:10]
    assert len(far) == 10
    listed = [(hub, a) for a in ring + far]
    kb = _kb(*[(f"LWA-{a}" if k % 2 else f"LWA{a:03d}", f"LWA{b:03d}") for k, (a, b) in enumerate(listed)])
    ms = _ms("kb.ms", n, lambda i, j, t, c, p: _quiet(i, j), ntime=2, nchan=2, seed=19)
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms, known_bad=kb), n, pos)
        rows, lines, qa = _rows(d, ms), _lines(d, ms), _tests(d, ms)
    base = _pairs(rows)
    assert set(base) == set(listed), sorted(base)
    for p in listed:
        r = base[p]
        assert (r["tests"], r["flagged"], r["known_bad_reason"], r["note"]) == ("known_bad", "true", "test reason", ""), r
        assert (qa[p]["listed_by"], qa[p]["flagged"]) == ("known_bad", "true"), qa[p]
    assert not [r for r in rows if r["kind"] == "antenna"], "antenna 0 is not bad: the list does not count"
    D = FakeTable.DB[ms]
    on_list = np.zeros(len(D["ANTENNA1"]), bool)
    for p in listed:
        on_list |= (D["ANTENNA1"] == p[0]) & (D["ANTENNA2"] == p[1])
    assert D["FLAG"][on_list].all() and not D["FLAG"][~on_list].any(), "exactly the listed baselines are flagged"
    kv = _record(ms)
    assert (kv["state"], kv["baselines"], kv["known_bad"], kv["antennas"]) == ("done", "15", "15", "0"), kv
    assert any(x.startswith("  Known-bad baselines: 15 (list version 1, TEST-RULING, sha256 " + "0" * 64) for x in lines)


def test_the_data_column_read_is_recorded():
    """An MS without CORRECTED_DATA is read from DATA (the fallback); the list and the report say so."""
    n, pr = 20, (3, 8)
    pos = _layout(n, 31)
    assert np.linalg.norm(pos[pr[0]] - pos[pr[1]]) > CUT50
    ms = _ms("datacol.ms", n, lambda i, j, t, c, p: 50.0 if (i, j) == pr and p in (1, 2) else _quiet(i, j), ntime=2,
             nchan=2, seed=31)
    FakeTable.DB[ms]["DATA"] = FakeTable.DB[ms].pop("CORRECTED_DATA")
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms), n, pos)
        rows, lines = _rows(d, ms), _lines(d, ms)
    assert set(_pairs(rows)) == {pr} and all(r["data_column"] == "DATA" for r in rows)
    assert "  Data column read: DATA" in lines


def test_the_record_names_the_data_column_read():
    """The MS's record names the column the step read, not the one asked for: on an MS without CORRECTED_DATA its rule
    says data_column:DATA, and a rerun with the same arguments is a quiet skip that leaves the FLAG column as it is."""
    n, pr = 20, (3, 8)
    pos = _layout(n, 31)
    assert np.linalg.norm(pos[pr[0]] - pos[pr[1]]) > CUT50
    ms = _ms("datacol_record.ms", n, lambda i, j, t, c, p: 50.0 if (i, j) == pr and p in (1, 2) else _quiet(i, j),
             ntime=2, nchan=2, seed=31)
    FakeTable.DB[ms]["DATA"] = FakeTable.DB[ms].pop("CORRECTED_DATA")
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms), n, pos)
        kv = _record(ms)
        assert kv["state"] == "done" and kv["baselines"] == "1", kv
        assert kv["rule"] == hbw._step_rule(_args(ms), "DATA", F50, CUT50) and kv["rule"].startswith("data_column:DATA,")
        rec, flag_bytes = FakeTable.KW[ms][hbw.STEP_RECORD_KEYWORD], FakeTable.DB[ms]["FLAG"].tobytes()
        _run_in(d, _args(ms), n, pos)
        assert FakeTable.DB[ms]["FLAG"].tobytes() == flag_bytes and FakeTable.KW[ms][hbw.STEP_RECORD_KEYWORD] == rec
        assert any(x.startswith("  not rerun: this MS already holds the hot-baseline step's flags")
                   for x in _lines(d, f"{ms}.run2"))


def test_no_unflagged_sample_is_refused_before_any_output():
    """An MS whose every sample is flagged, or whose every XY sample is, is refused (it used to fail in a plot with
    'Invalid vmin or vmax', after the report), before the report, the flags or the list."""
    n = 10
    pos = _layout(n, 37)
    for name, flag_of, says in (("allflag.ms", lambda i, j, t, c, p: True, "CORRECTED_DATA XX/XY/YX/YY:"),
                                ("xyflag.ms", lambda i, j, t, c, p: p == 1, "CORRECTED_DATA XY:")):
        ms = _ms(name, n, lambda i, j, t, c, p: _quiet(i, j), flag_of, ntime=2, nchan=2)
        flags0 = FakeTable.DB[ms]["FLAG"].copy()
        with tempfile.TemporaryDirectory() as d:
            try:
                _run_in(d, _args(ms), n, pos)
                raise AssertionError(f"{name}: must be refused")
            except RuntimeError as e:
                assert "no unflagged cross-correlation sample in " + says in str(e), str(e)
            assert os.listdir(d) == [], os.listdir(d)
        assert (FakeTable.DB[ms]["FLAG"] == flags0).all()


def test_a_plot_error_raises_after_the_flags_and_the_list():
    """The flags, the list and the MS's done record come before the plots: a plotting error still raises (the subband
    fails), saying they were written, and the report records the failure."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("plot.ms")

    def boom(*a, **k):
        raise ValueError("Invalid vmin or vmax")

    with tempfile.TemporaryDirectory() as d:
        try:
            _run_in(d, _args(ms), n, pos, plot=boom)
            raise AssertionError("a plot error must raise")
        except RuntimeError as e:
            assert "FAILED in the plots (ValueError: Invalid vmin or vmax), after the flags, the list" in str(e), str(e)
            assert isinstance(e.__cause__, ValueError)
        base = _pairs(_rows(d, ms))
        assert any(x.startswith("  FAILED in the plots (ValueError: Invalid vmin or vmax)") for x in _lines(d, ms))
        assert not os.path.exists(os.path.join(d, f"{ms}_hot_baselines.pending.csv"))
    assert set(base) == {long_pair} and base[long_pair]["flagged"] == "true"
    assert _flags(ms, long_pair).all() and not _flags(ms, short_pair).any()
    assert _record(ms)["state"] == "done"


def test_a_flag_write_error_leaves_the_intended_list_and_a_pending_record():
    """The list is written, as the intended flags, before the flags: a failure while flagging raises, leaves
    <ms>_hot_baselines.pending.csv and no final list, says so in the report, and leaves the MS's record pending, so a
    rerun on that MS is refused (re-make it)."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("flagfail.ms")
    with tempfile.TemporaryDirectory() as d:
        FakeTable.FAIL.add((ms, "put"))
        try:
            _run_in(d, _args(ms), n, pos)
            raise AssertionError("a flag-writing error must raise")
        except RuntimeError as e:
            assert "FAILED while writing the flags (RuntimeError: write error" in str(e), str(e)
            assert f"the intended list is {ms}_hot_baselines.pending.csv" in str(e), str(e)
        finally:
            FakeTable.FAIL.discard((ms, "put"))
        assert sorted(os.listdir(d)) == [f"{ms}_hot_baseline_tests.csv.gz", f"{ms}_hot_baselines.pending.csv",
                                         f"{ms}_hot_component_report.txt"]
        with open(os.path.join(d, f"{ms}_hot_baselines.pending.csv"), newline="") as f:
            pend = _pairs(list(csv.DictReader(f)))
        assert set(pend) == {long_pair} and pend[long_pair]["flagged"] == "true"
        assert any(x.startswith("  FAILED while writing the flags") for x in _lines(d, ms))
        assert _record(ms)["state"] == "pending"
        try:
            _run_in(d, _args(ms), n, pos)
            raise AssertionError("a rerun on an MS whose record is pending must be refused")
        except RuntimeError as e:
            assert "REFUSED: this MS's hot-baseline record is not done" in str(e), str(e)


def test_a_record_write_error_writes_no_flag():
    """The MS's pending record is written before any flag: when it cannot be written, the run raises, writes no flag,
    leaves the intended list and says so in the report."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("kwfail.ms")
    flag_bytes = FakeTable.DB[ms]["FLAG"].tobytes()
    with tempfile.TemporaryDirectory() as d:
        FakeTable.FAIL.add((ms, "kw"))
        try:
            _run_in(d, _args(ms), n, pos)
            raise AssertionError("a record-writing error must raise")
        except RuntimeError as e:
            assert "FAILED to write the MS's record before the flags (RuntimeError: keyword write error" in str(e), str(e)
            assert "no flag was written" in str(e), str(e)
        finally:
            FakeTable.FAIL.discard((ms, "kw"))
        assert sorted(os.listdir(d)) == [f"{ms}_hot_baseline_tests.csv.gz", f"{ms}_hot_baselines.pending.csv",
                                         f"{ms}_hot_component_report.txt"]
        assert any(x.startswith("  FAILED to write the MS's record before the flags") for x in _lines(d, ms))
    assert FakeTable.DB[ms]["FLAG"].tobytes() == flag_bytes and hbw.STEP_RECORD_KEYWORD not in FakeTable.KW[ms]


def test_a_rerun_on_a_flagged_ms_changes_nothing():
    """process_subband --resume_ms runs the step again on the same MS, whose flags include the first run's: measured
    again, it would leave them out of its statistics and flag more each time.  The first run leaves a done record in the
    MS (the version, the flagged counts, the list's path and sha256), so the rerun reads no data, leaves the FLAG column
    byte for byte and the first run's list and report as they are, and writes only <ms>.run2_hot_component_report.txt
    saying so."""
    import hashlib
    ms, n, pos, long_pair, short_pair = _hot_scenario("rerun.ms")
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms), n, pos)
        first = {f: _read(d, f) for f in os.listdir(d)}
        assert set(first) == {f"{ms}_hot_baselines.csv", f"{ms}_hot_component_report.txt",
                              f"{ms}_hot_baseline_tests.csv.gz"}, sorted(first)
        rec = FakeTable.KW[ms][hbw.STEP_RECORD_KEYWORD]
        kv = _record(ms)
        assert kv["state"] == "done" and kv["step_version"] == hbw.STEP_VERSION, kv
        assert (kv["baselines"], kv["known_bad"], kv["antennas"]) == ("1", "0", "0"), kv
        assert os.path.realpath(kv["list"]) == os.path.realpath(os.path.join(d, f"{ms}_hot_baselines.csv")), kv
        assert kv["sha256"] == hashlib.sha256(first[f"{ms}_hot_baselines.csv"]).hexdigest(), kv
        assert kv["rule"] == hbw._step_rule(_args(ms), "CORRECTED_DATA", F50, CUT50), kv
        assert "cutoff_wavelengths:8.5," in kv["rule"] and f"cutoff_m:{CUT50:.4f}," in kv["rule"], kv
        assert kv["rule"].endswith(",known_bad_version:1,known_bad_sha256:" + "0" * 64), kv
        flag_bytes = FakeTable.DB[ms]["FLAG"].tobytes()
        reads = []
        gdm = hbw.get_data_matrix
        hbw.get_data_matrix = lambda *a, **k: reads.append(a) or gdm(*a, **k)
        try:
            _run_in(d, _args(ms), n, pos)
        finally:
            hbw.get_data_matrix = gdm
        assert not reads, "the rerun reads no data"
        assert FakeTable.DB[ms]["FLAG"].tobytes() == flag_bytes, "the rerun leaves the FLAG column byte for byte"
        now = {f: _read(d, f) for f in os.listdir(d)}
        assert {f: now[f] for f in first} == first, "the first run's list and report are unchanged"
        assert set(now) - set(first) == {f"{ms}.run2_hot_component_report.txt"}, sorted(now)
        assert any(x.startswith("  not rerun: this MS already holds the hot-baseline step's flags") and rec in x
                   for x in _lines(d, f"{ms}.run2"))
        assert FakeTable.KW[ms][hbw.STEP_RECORD_KEYWORD] == rec


def test_a_done_record_from_another_version_or_rule_is_refused():
    """A done record made by another step version or with other values is refused, not skipped: the MS holds another
    rule's flags (say a new ruling moves the cutoff or the sigma, or changes the known-bad list), so re-make it.  Each
    refused run writes only a short report; the FLAG column, the record and the first run's outputs are left as they
    are."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("rule.ms")
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms), n, pos)
        rec = FakeTable.KW[ms][hbw.STEP_RECORD_KEYWORD]
        first = {f: _read(d, f) for f in os.listdir(d)}
        flag_bytes = FakeTable.DB[ms]["FLAG"].tobytes()
        for k, (label, a, version, wl, sig) in enumerate((
                ("another version", _args(ms), "hot_baselines 9.9 (test)", None, None),
                ("another ruled cutoff", _args(ms, min_baseline_wavelengths=9.0), None, 9.0, None),
                ("another ruled heat-map sigma", _args(ms, sigma=6.0), None, None, 6.0),
                ("another known-bad list", _args(ms, known_bad=_kb(version=2, sha="1" * 64)), None, None, None),
                ("baseline flags off", _args(ms, apply_baseline_flags=False), None, None, None)), start=2):
            old_v, old_w, old_s = hbw.STEP_VERSION, hbs.MIN_BASELINE_WAVELENGTHS, hbs.LOCAL_SIGMA
            hbw.STEP_VERSION = version or old_v
            hbs.MIN_BASELINE_WAVELENGTHS = wl or old_w
            hbs.LOCAL_SIGMA = sig or old_s
            try:
                _run_in(d, a, n, pos)
                raise AssertionError(f"{label}: a done record by another version or rule must be refused")
            except RuntimeError as e:
                assert f"REFUSED: this MS holds flags made by {rec}; this run is" in str(e), (label, str(e))
                assert "re-make it" in str(e), (label, str(e))
            finally:
                hbw.STEP_VERSION, hbs.MIN_BASELINE_WAVELENGTHS, hbs.LOCAL_SIGMA = old_v, old_w, old_s
            assert FakeTable.DB[ms]["FLAG"].tobytes() == flag_bytes, label
            assert {f: _read(d, f) for f in first} == first, label
            assert sorted(os.listdir(d)) == sorted(list(first) + [f"{ms}.run{j}_hot_component_report.txt"
                                                                  for j in range(2, k + 1)]), (label, os.listdir(d))
            assert any(x.startswith("  REFUSED: this MS holds flags made by") for x in _lines(d, f"{ms}.run{k}")), label
        assert FakeTable.KW[ms][hbw.STEP_RECORD_KEYWORD] == rec


def test_a_fresh_ms_in_the_same_folder_is_flagged_again():
    """A re-made MS (process_subband's setup and peel stages, then its image stage without --resume_ms) is concatenated
    afresh in the same work dir, and QA/ keeps the earlier run's list: the fresh MS carries no record, so the step measures and flags it as the first time did, under
    <ms>.run2_* (the earlier list and report kept), and says so in every row."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("fresh.ms")
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms), n, pos)
        first = {f: _read(d, f) for f in os.listdir(d)}
        ms, n, pos, long_pair, short_pair = _hot_scenario("fresh.ms")         # made afresh: no flag, no record
        assert not _flags(ms, long_pair).any() and hbw.STEP_RECORD_KEYWORD not in FakeTable.KW[ms]
        _run_in(d, _args(ms), n, pos)
        assert {f: _read(d, f) for f in first} == first
        rows2 = _rows(d, f"{ms}.run2")
        assert set(_pairs(rows2)) == {long_pair}, sorted(_pairs(rows2))
        assert _pairs(rows2)[long_pair]["flagged"] == "true" and _flags(ms, long_pair).all()
        assert all("run 2 in this folder" in r["note"] for r in rows2)
        assert any(x.startswith("  run 2 in this folder") for x in _lines(d, f"{ms}.run2"))
        kv = _record(ms)
        assert kv["state"] == "done" and kv["list"].endswith(f"{ms}.run2_hot_baselines.csv"), kv


def test_a_pending_record_is_refused():
    """An MS whose record is pending (a run stopped while writing its flags) is refused before its data are read, with a
    short report saying to re-make it; nothing else is written and the MS is unchanged."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("pendrec.ms")
    FakeTable.KW[ms][hbw.STEP_RECORD_KEYWORD] = "state=pending; step_version=x; utc=2026-11-29T05:00:00Z"
    flag_bytes = FakeTable.DB[ms]["FLAG"].tobytes()
    with tempfile.TemporaryDirectory() as d:
        try:
            _run_in(d, _args(ms), n, pos)
            raise AssertionError("a pending record must be refused")
        except RuntimeError as e:
            assert "REFUSED: this MS's hot-baseline record is not done" in str(e) and "re-make it" in str(e), str(e)
        assert os.listdir(d) == [f"{ms}_hot_component_report.txt"], os.listdir(d)
        assert any(x.startswith("  REFUSED: this MS's hot-baseline record is not done") for x in _lines(d, ms))
    assert FakeTable.DB[ms]["FLAG"].tobytes() == flag_bytes


def test_a_dry_run_writes_no_record():
    """A run with the flags off writes no flag and no record into the MS, so a later run with the flags on measures and
    flags it."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("dryrec.ms")
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms, apply_antenna_flags=False, apply_baseline_flags=False), n, pos)
        assert hbw.STEP_RECORD_KEYWORD not in FakeTable.KW[ms] and not _flags(ms, long_pair).any()
        _run_in(d, _args(ms), n, pos)
        assert _flags(ms, long_pair).all() and _record(ms)["state"] == "done"
        assert _pairs(_rows(d, f"{ms}.run2"))[long_pair]["flagged"] == "true"


def test_the_rule_is_required_and_ruled():
    """Every value of step_args is required; a cutoff, window or heat-map sigma other than the ruled one
    (hot_baseline_step.MIN_BASELINE_WAVELENGTHS, LOCAL_WINDOW, LOCAL_SIGMA) is refused when any flag is written, before
    any output; a dry run (no flag written) may use another value, and the list records it (at 4 wavelengths, 22.87 m,
    the 28 m baseline is tested and listed)."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("ruled.ms")
    flags0 = FakeTable.DB[ms]["FLAG"].copy()
    gone = _args(ms)
    delattr(gone, "min_baseline_wavelengths")
    ruled = "; another value is allowed only when no flag is written"
    with tempfile.TemporaryDirectory() as d:
        for a, says in ((gone, "min_baseline_wavelengths is required"),
                        (_args(ms, known_bad=None), "known_bad is required"),
                        (_args(ms, subband_center_hz=None), "subband_center_hz is required"),
                        (_args(ms, min_baseline_wavelengths=4.0), "min_baseline_wavelengths 4 is not the ruled 8.5"
                         " (hot_baseline_step.MIN_BASELINE_WAVELENGTHS, PEEL-DECISIONS-6-GREGG-20261129)" + ruled),
                        (_args(ms, local_window=50), "local_window 50 is not the ruled 100"),
                        (_args(ms, sigma=7.0), "sigma 7 is not the ruled 5"),
                        (_args(ms, sigma=7.0, apply_baseline_flags=False), "sigma 7 is not the ruled 5")):
            try:
                _run_in(d, a, n, pos)
                raise AssertionError(f"must be refused: {says}")
            except ValueError as e:
                assert says in str(e), str(e)
        assert os.listdir(d) == [] and (FakeTable.DB[ms]["FLAG"] == flags0).all()
        _run_in(d, _args(ms, min_baseline_wavelengths=4.0, apply_antenna_flags=False, apply_baseline_flags=False), n, pos)
        rows = _rows(d, ms)
    assert (FakeTable.DB[ms]["FLAG"] == flags0).all(), "a dry run writes no flag"
    base = _pairs(rows)
    assert set(base) == {long_pair, short_pair}
    assert all(float(r["cutoff_wavelengths"]) == 4.0 and r["flagged"] == "false" for r in rows)
    assert base[short_pair]["note"] == "not flagged: baseline flags not applied", base[short_pair]["note"]


def test_antenna_names_are_read_in_one_form():
    """antenna_number reads "LWA128", "LWA014" (the MS ANTENNA NAME form) and "LWA-128" alike and refuses another form;
    known_bad_rows matches the list to the MS's rows through it, and refuses a list antenna the MS does not have and an
    MS whose names repeat an antenna number."""
    assert hbs.antenna_number("LWA128") == hbs.antenna_number("LWA-128") == hbs.antenna_number(" LWA128 ") == 128
    assert hbs.antenna_number("LWA014") == hbs.antenna_number("LWA-14") == 14
    for bad in ("LWA", "LWA_128", "lwa128", "128", "LWA12A", "ANT128", "LWA--128"):
        try:
            hbs.antenna_number(bad)
            raise AssertionError(f"{bad!r} must be refused")
        except ValueError as e:
            assert "is not of the form LWA<number> or LWA-<number>" in str(e), str(e)
    ms_names = ["LWA003", "LWA014", "LWA128", "LWA160"]
    rows = hbs.known_bad_rows(_kb(("LWA-160", "LWA-128"), ("LWA14", "LWA003")), ms_names)
    assert {p: (e.name_a, e.name_b) for p, e in rows.items()} == {(2, 3): ("LWA-160", "LWA-128"),
                                                                 (0, 1): ("LWA14", "LWA003")}
    for kb, names, says in ((_kb(("LWA128", "LWA200")), ms_names,
                             "known-bad baseline LWA128 & LWA200 (test_list.json): the MS has no antenna LWA200"),
                            (_kb(), ["LWA128", "LWA-128"], "names antenna number 128 twice ('LWA128' and 'LWA-128')"),
                            (_kb(), ["LWA128", "OUTRIGGER1"], "'OUTRIGGER1' is not of the form")):
        try:
            hbs.known_bad_rows(kb, names)
            raise AssertionError(f"must be refused: {says}")
        except ValueError as e:
            assert says in str(e), str(e)


def test_a_malformed_known_bad_file_is_refused():
    """load_known_bad refuses a missing top-level field, an entry without two antennas, a reason and an evidence, a name
    of another form, a pair of one antenna with itself, and a pair listed twice, in either order or name form; a good
    file loads with the sha256 of its bytes."""
    good = {"list_version": 1, "ruling": "R", "date": "2026-11-29", "baselines": [
        {"antennas": ["LWA128", "LWA160"], "reason": "r", "evidence": "e"},
        {"antennas": ["LWA014", "LWA015"], "reason": "r", "evidence": "e"}]}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "kb.json")

        def load(obj):
            with open(path, "w") as f:
                json.dump(obj, f)
            return hbs.load_known_bad(path)

        kb = load(good)
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        assert (kb.list_version, kb.ruling, kb.date, kb.sha256, kb.path) == (1, "R", "2026-11-29", sha, path)
        assert [(e.number_a, e.number_b) for e in kb.entries] == [(128, 160), (14, 15)]
        cases = []
        for k in ("list_version", "ruling", "date", "baselines"):
            x = copy.deepcopy(good)
            del x[k]
            cases.append((x, f"{path}: no {k}"))
        for ants, says in ((["LWA-160", "LWA128"], "entry 2 (LWA-160 & LWA128) repeats entry 0"),
                           (["LWA128", "LWA160"], "entry 2 (LWA128 & LWA160) repeats entry 0"),
                           (["LWA15", "LWA-014"], "entry 2 (LWA15 & LWA-014) repeats entry 1"),
                           (["LWA128", "LWA-128"], "entry 2 pairs antenna LWA128 with itself"),
                           (["LWA014", "ANT15"], "'ANT15' is not of the form"),
                           (["LWA014"], "entry 2 needs two antennas, a reason and an evidence")):
            x = copy.deepcopy(good)
            x["baselines"].append({"antennas": ants, "reason": "r", "evidence": "e"})
            cases.append((x, says))
        for k in ("reason", "evidence"):
            x = copy.deepcopy(good)
            x["baselines"][1][k] = ""
            cases.append((x, "entry 1 needs two antennas, a reason and an evidence"))
        for obj, says in cases:
            try:
                load(obj)
                raise AssertionError(f"must be refused: {says}")
            except ValueError as e:
                assert says in str(e), (says, str(e))


def test_the_cutoff_is_set_at_the_subbands_center():
    """cutoff_length: 8.5 wavelengths at the MS's mean channel frequency, which must lie within one channel width
    (cfg.CHANNEL_BW_HZ) of the subband's center in cfg.SUBBAND_FREQ_HZ (band labels are nominal): an archived 50 MHz
    concatenation's 52.433350 MHz gives 48.60 m; a frequency one channel width and 1 Hz off, 64 MHz data called 50MHz,
    and a NaN are refused, and run_diagnostics refuses such an MS before any output."""
    c50, bw = float(cfg.SUBBAND_FREQ_HZ["50MHz"]["center"]), float(cfg.CHANNEL_BW_HZ)
    assert abs(hbw.cutoff_length(F50, "50MHz", c50, bw, 8.5) - 48.5995) < 1e-3
    assert hbw.cutoff_length(c50 + bw, "50MHz", c50, bw, 8.5) > 0 and hbw.cutoff_length(c50 - bw, "50MHz", c50, bw, 8.5) > 0
    for f in (c50 + bw + 1.0, float(cfg.SUBBAND_FREQ_HZ["64MHz"]["center"]), float("nan")):
        try:
            hbw.cutoff_length(f, "50MHz", c50, bw, 8.5)
            raise AssertionError(f"{f} Hz must be refused")
        except ValueError as e:
            assert f"is not within {bw:g} Hz of 50MHz's center {c50:.1f} Hz (cfg.SUBBAND_FREQ_HZ)" in str(e), str(e)
    ms, n, pos, long_pair, short_pair = _hot_scenario("freq.ms")
    flag_bytes = FakeTable.DB[ms]["FLAG"].tobytes()
    c64 = float(cfg.SUBBAND_FREQ_HZ["64MHz"]["center"])
    with tempfile.TemporaryDirectory() as d:
        try:
            _run_in(d, _args(ms, subband="64MHz", subband_center_hz=c64), n, pos)
            raise AssertionError("50 MHz data run as 64MHz must be refused")
        except ValueError as e:
            assert "is not within" in str(e) and "64MHz's center" in str(e), str(e)
        assert os.listdir(d) == []
    assert FakeTable.DB[ms]["FLAG"].tobytes() == flag_bytes and hbw.STEP_RECORD_KEYWORD not in FakeTable.KW[ms]


def _study_rule_l_heat(diag, dist, n, sigma, w):
    """The reference: the heat-map lines of rule L in the study Gregg approved (peel chat,
    scripts/hot_xyyx_multinight_summary_20261129.py, rules(), copied unchanged but for the names of its inputs)."""
    import pandas as pd
    iu = np.triu_indices(n, k=1)
    val = diag[iu]; d = dist[iu]
    idx = np.where(np.isfinite(val))[0]
    order = idx[np.argsort(d[idx], kind="stable")]
    s = pd.Series(val[order])
    med = s.rolling(window=w, center=True, min_periods=10).median().bfill().ffill()
    mad = (s - med).abs().rolling(window=w, center=True, min_periods=10).median().bfill().ffill()
    zz = np.full(val.shape, np.nan)
    zz[order] = ((s - med) / (1.4826 * mad)).values
    hot = np.where(np.isfinite(zz) & (zz > sigma))[0]
    heatL = {(int(iu[0][k]), int(iu[1][k])) for k in hot}
    Zm = np.full((n, n), np.nan); Zm[iu] = zz
    # (end of the copy) the local median and threshold at each tested baseline, for the QA file's check
    Mm, Tm = np.full((n, n), np.nan), np.full((n, n), np.nan)
    mz, tz = np.full(val.shape, np.nan), np.full(val.shape, np.nan)
    mz[order] = med.values; tz[order] = (med + sigma * 1.4826 * mad).values
    Mm[iu], Tm[iu] = mz, tz
    return heatL, Zm, Mm, Tm


def test_the_heat_map_is_the_studys_rule():
    """identify_bad_components lists exactly the baselines of the study's rule L (the reference above) and gives its z, on
    an array whose amplitude falls with length (the case a single threshold gets wrong: it lists the short end), with
    NaN entries, ties in length and outliers of several sizes.  Where they differ: a stretch of equal values in length
    order, longer than the window, has a MAD of 0, where the study's rule lists nothing (z = +inf, even for a value
    above the stretch's); the step refuses it (PR #197 review 2), naming its lengths."""
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        n = 80
        pos = np.zeros((n, 3))
        pos[:, 0], pos[:, 1] = rng.uniform(-500, 500, n), rng.uniform(-500, 500, n)
        pos[1] = pos[0] + [60.0, 0.0, 0.0]; pos[3] = pos[2] + [60.0, 0.0, 0.0]          # a tie in length
        dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
        m = 5.0 * np.exp(-dist / 200.0) + 1.0 + 0.05 * rng.standard_normal((n, n))
        m = (m + m.T) / 2
        k = rng.integers(0, n, (40, 2))
        for (i, j), f in zip(k, rng.uniform(1.1, 3.0, 40)):
            if i != j:
                m[i, j] = m[j, i] = m[i, j] * f
        m[rng.random((n, n)) < 0.05] = np.nan
        m[7, :] = m[:, 7] = np.nan
        np.fill_diagonal(m, np.nan)
        m = np.where(np.isfinite(m) & np.isfinite(m.T), m, np.nan)
        flat = m.copy()                                   # a stretch of equal values in length order, longer than the window
        band = np.triu((dist > 140.0) & (dist < 220.0), 1) & np.isfinite(flat)
        flat[band] = 2.0
        flat.T[band] = 2.0
        bl = np.argwhere(band)
        in_band = tuple(int(x) for x in bl[len(bl) // 2])
        flat[in_band] = flat[in_band[::-1]] = 2.5         # inside it: MAD 0, so the study's z = +inf, which lists nothing
        flat_ref, zflat, _, _ = _study_rule_l_heat(flat, dist, n, 5.0, 100)
        assert zflat[in_band] == np.inf and in_band not in flat_ref, (seed, zflat[in_band])
        try:
            hbw.identify_bad_components(flat, dist, n, None, 5.0, 0.25, 100)
            raise AssertionError(f"seed {seed}: a robust SD of 0 must be refused")
        except RuntimeError as e:
            got_span = re.search(r"heat map, \(XY\+YX\)/2: the robust SD is 0 at \d+ of \d+ tested baselines, "
                                 r"([0-9.]+) to ([0-9.]+) m long", str(e))
            assert got_span and 140.0 < float(got_span.group(1)) <= float(got_span.group(2)) < 220.0, str(e)
        ref, zref, _, _ = _study_rule_l_heat(m, dist, n, 5.0, 100)
        ev = {}
        hm, bad, _ = hbw.identify_bad_components(m, dist, n, None, 5.0, 0.25, 100, evidence=ev)
        got = {tuple(sorted((int(u), int(v)))) for u, v in hm}
        assert got == ref and len(ref) > 5, (seed, sorted(got ^ ref), len(ref))
        assert np.array_equal(np.isfinite(ev["z"]), np.isfinite(zref)), seed
        fin = np.isfinite(zref)
        assert np.array_equal(ev["z"][fin], zref[fin]), seed
        iu = np.triu_indices(n, k=1)
        one = np.nanmedian(m[iu]) + 5.0 * 1.4826 * np.nanmedian(np.abs(m[iu] - np.nanmedian(m[iu])))
        single = {(int(i), int(j)) for i, j in zip(*iu) if np.isfinite(m[i, j]) and m[i, j] > one}
        assert single - ref, "the single threshold lists baselines the length-local one does not (the short end)"


def test_the_qa_file_lets_a_reviewer_recompute_every_verdict():
    """<ms>_hot_baseline_tests.csv.gz holds every cross baseline once, with the heat-map value, its local median and
    threshold, and per correlation the amplitude test's value, local median and threshold, blank where not tested
    (shorter than the cutoff, a dead antenna, or listed by the amplitude test, which the heat map leaves out as in the
    study); every listed baseline is above a threshold, every other tested one is not, and the flagged column follows
    the list and the bad antennas; the heat map's local medians and thresholds, recomputed from the file's own values by
    the study's arithmetic, are the file's; and so are the amplitude test's, per correlation, recomputed from the file's
    values by the arithmetic written out in _ref_amplitude_test (the ruled 7 robust standard deviations, 1.4826, a
    centered window of 100), which also gives exactly the baselines the file says the amplitude test listed."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("qa.ms")
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms, run_uv=True), n, pos)
        qa, base = _tests(d, ms), _pairs(_rows(d, ms))
    assert len(qa) == n * (n - 1) // 2 and all(i < j for i, j in qa)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    pols = ("XX", "XY", "YX", "YY")
    for (i, j), q in qa.items():
        assert float(q["length_m"]) == dist[i, j], q      # full precision: sorting the file by it gives the tests' order
        if dist[i, j] < CUT50 or 12 in (i, j):
            assert all(q[c] == "" for c in q if c.startswith(("heatmap", "uv_"))), q
            assert (q["listed_by"], q["flagged"]) == ("", "false"), q
            continue
        by_uv = any(float(q[f"uv_{p}_amp"]) > float(q[f"uv_{p}_threshold"]) for p in pols)
        assert ("uv" in q["listed_by"].split("+")) == by_uv, q
        if by_uv:
            assert q["heatmap_value"] == "", q
        else:
            by_hm = float(q["heatmap_value"]) > float(q["heatmap_threshold"])
            assert ("heatmap" in q["listed_by"].split("+")) == by_hm, q
        assert q["flagged"] == ("true" if q["listed_by"] else "false"), q
    assert qa[long_pair]["listed_by"] == "uv" and set(base) == {long_pair}, (qa[long_pair], sorted(base))
    iu = np.triu_indices(n, k=1)
    hv = np.full((n, n), np.nan)
    hv[iu] = [float(qa[(i, j)]["heatmap_value"]) if qa[(i, j)]["heatmap_value"] else np.nan for i, j in zip(*iu)]
    ref, _, mref, tref = _study_rule_l_heat(hv, dist, n, 5.0, 100)
    tested = [(p, q) for p, q in qa.items() if q["heatmap_value"]]
    assert len(tested) > 500, len(tested)
    for p, q in tested:
        assert abs(float(q["heatmap_local_median"]) - mref[p]) <= 1e-6 * abs(mref[p]), (p, q, mref[p])
        assert abs(float(q["heatmap_threshold"]) - tref[p]) <= 1e-6 * abs(tref[p]), (p, q, tref[p])
    assert ref == {p for p, q in qa.items() if "heatmap" in q["listed_by"].split("+")}
    above_any = set()
    for pol in pols:
        vals = {pr: float(q[f"uv_{pol}_amp"]) for pr, q in qa.items() if q[f"uv_{pol}_amp"]}
        assert len(vals) > 500, (pol, len(vals))
        loc, above = _ref_amplitude_test(vals, dist, 7.0, 100)
        for pr, (m_, e_) in loc.items():
            q = qa[pr]
            assert abs(float(q[f"uv_{pol}_local_median"]) - m_) <= 1e-6 * abs(m_), (pol, pr, q, m_)
            assert abs(float(q[f"uv_{pol}_threshold"]) - e_) <= 1e-6 * abs(e_), (pol, pr, q, e_)
        above_any |= above
    assert above_any == {p for p, q in qa.items() if "uv" in q["listed_by"].split("+")} == {long_pair}, sorted(above_any)


def _ref_rolling_median(x, w, min_periods=10):
    """A centered rolling median written out with numpy, independent of pandas: pandas' centered window of w values
    holds w // 2 values before a value and the rest after it, cut at the two ends of the sequence; NaN where it holds
    fewer than min_periods values, then filled from the nearest computed value (bfill, then ffill)."""
    n = len(x)
    out = np.full(n, np.nan)
    for k in range(n):
        lo = k - w // 2
        win = x[max(0, lo):min(n, lo + w)]
        if len(win) >= min_periods:
            out[k] = np.median(win)
    ok = np.where(np.isfinite(out))[0]
    if len(ok):
        for k in range(n):
            if not np.isfinite(out[k]):
                later = ok[ok > k]
                out[k] = out[later[0]] if len(later) else out[ok[-1]]
    return out


def _ref_amplitude_test(vals, dist, sigma, w):
    """The amplitude test of one correlation written out: over the tested baselines `vals` ({(i, j): value}), sorted by
    length (stable: equal lengths keep the upper triangle's order), the envelope is the centered rolling median of w
    values plus sigma x 1.4826 x the centered rolling median of each value's absolute deviation from its own rolling
    median.  Returns ({(i, j): (local median, envelope)}, the baselines above the envelope)."""
    pairs = sorted(vals)
    d = np.array([dist[pr] for pr in pairs])
    x = np.array([vals[pr] for pr in pairs])
    order = np.argsort(d, kind="stable")
    xs = x[order]
    med = _ref_rolling_median(xs, w)
    env = med + sigma * 1.4826 * _ref_rolling_median(np.abs(xs - med), w)
    loc = {pairs[k]: (med[r], env[r]) for r, k in enumerate(order)}
    return loc, {pairs[k] for r, k in enumerate(order) if xs[r] > env[r]}


def test_the_reference_rolling_median_is_pandas():
    """The written-out rolling median above agrees with pandas' centered rolling median (min_periods 10, bfill then
    ffill), as the worker computes it, on random values: the ends of the sequence included, and too short a sequence."""
    import pandas as pd
    rng = np.random.default_rng(3)
    for n in (5, 60, 237):
        x = rng.normal(size=n)
        ref = pd.Series(x).rolling(window=100, center=True, min_periods=10).median().bfill().ffill().values
        assert np.allclose(_ref_rolling_median(x, 100), ref, equal_nan=True), n


def test_the_amplitude_test_on_equal_lengths_is_the_written_out_arithmetic():
    """On a square grid of 81 antennas 40 m apart (thousands of baselines of exactly equal length) with random amplitudes
    and three outliers, the amplitude test's local median and envelope at every tested baseline are _ref_amplitude_test's,
    equal lengths kept in the upper triangle's order (a stable sort), and it lists exactly the baselines above them."""
    side = 9
    n = side * side
    pos = np.zeros((n, 3))
    pos[:, 0], pos[:, 1] = 40.0 * (np.arange(n) // side), 40.0 * (np.arange(n) % side)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    iu = np.triu_indices(n, k=1)
    long_ = dist[iu] >= CUT50
    assert long_.sum() - len(np.unique(dist[iu][long_])) > 2000, "many equal lengths"
    rng = np.random.default_rng(9)
    raw = {}
    for pol in ("XX", "XY", "YX", "YY"):
        m = np.full((n, n), np.nan)
        m[iu] = 1.0 + 0.1 * rng.random(len(iu[0]))
        m[0, 80] = m[3, 77] = m[10, 70] = 30.0
        raw[pol] = np.where(np.isnan(m), m.T, m)
    local = {}
    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            bad = hbw.analyze_amp_vs_uv({p: v.copy() for p, v in raw.items()}, pos, n, min_dist_m=CUT50, sigma_cut=7.0,
                                        plot_prefix="uvties", window_size=100, local=local)
        finally:
            os.chdir(cwd)
    listed = set()
    for pol in ("XX", "XY", "YX", "YY"):
        vals = {(int(i), int(j)): raw[pol][i, j] for i, j in zip(*iu) if dist[i, j] >= CUT50}
        loc, above = _ref_amplitude_test(vals, dist, 7.0, 100)
        med_m, env_m = local[pol]
        for (i, j), (m_, e_) in loc.items():
            assert np.isclose(med_m[i, j], m_, rtol=1e-12, atol=0) and np.isclose(env_m[i, j], e_, rtol=1e-12, atol=0), (
                pol, (i, j), med_m[i, j], m_, env_m[i, j], e_)
        listed |= above
    assert {tuple(sorted(map(int, b))) for b in bad} == listed and {(0, 80), (3, 77), (10, 70)} <= listed, sorted(listed)


def test_no_earlier_flag_is_cleared():
    """Every sample flagged before the step is still flagged after it, and the only new flags are every sample of the
    listed baselines' rows: on the hot scenario (antenna 12 dead, every sample flagged) with 5% of all the other samples
    flagged at random beforehand, both tests on."""
    ms, n, pos, long_pair, short_pair = _hot_scenario("keep.ms")
    rng = np.random.default_rng(41)
    FakeTable.DB[ms]["FLAG"] |= rng.random(FakeTable.DB[ms]["FLAG"].shape) < 0.05
    before = FakeTable.DB[ms]["FLAG"].copy()
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms, run_uv=True), n, pos)
        rows = _rows(d, ms)
    after = FakeTable.DB[ms]["FLAG"]
    assert after[before].all(), f"{int((before & ~after).sum())} earlier flags cleared"
    assert not [r for r in rows if r["kind"] == "antenna"] and set(_pairs(rows)) == {long_pair}, rows
    a1, a2 = FakeTable.DB[ms]["ANTENNA1"], FakeTable.DB[ms]["ANTENNA2"]
    expected = before.copy()
    expected[(a1 == long_pair[0]) & (a2 == long_pair[1])] = True
    assert np.array_equal(after, expected), int((after != expected).sum())


def _ring(n, radius=300.0):
    """n antennas evenly on a circle (z = 0): every baseline is at least 2 r sin(pi / n) long (125 m for 15 at 300 m)."""
    a = 2 * np.pi * np.arange(n) / n
    return np.stack([radius * np.cos(a), radius * np.sin(a), np.zeros(n)], axis=1)


def test_too_few_testable_baselines_are_refused_before_any_output():
    """A correlation with fewer testable baselines than the window (100) is refused by the amplitude test, and a heat map
    with fewer is refused too (they used to be skipped, listing nothing), before any output and with FLAG unchanged (the
    heat map's case runs with the amplitude test off; with it on, that test's plot is written first):
    14 antennas on a ring give 91 baselines, all longer than the cutoff.  With 15 (105 baselines) the 9x outlier is
    listed and flagged."""
    out = (2, 9)

    def amp(i, j, t, c, p):
        return 9.0 if (i, j) == out else _quiet(i, j)

    for run_uv, says in ((True, "amplitude test, XX: 91 testable baselines"), (False, "heat map: 91 testable baselines")):
        ms = _ms(f"few{int(run_uv)}.ms", 14, amp, ntime=2, nchan=2, seed=7)
        flags0 = FakeTable.DB[ms]["FLAG"].copy()
        with tempfile.TemporaryDirectory() as d:
            try:
                _run_in(d, _args(ms, run_uv=run_uv), 14, _ring(14))
                raise AssertionError(f"run_uv={run_uv}: 91 testable baselines must be refused")
            except RuntimeError as e:
                assert says in str(e) and "fewer than its window of 100: refused, not skipped" in str(e), str(e)
            assert os.listdir(d) == [], os.listdir(d)
        assert (FakeTable.DB[ms]["FLAG"] == flags0).all()
    ms = _ms("enough.ms", 15, amp, ntime=2, nchan=2, seed=7)
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms, run_uv=True), 15, _ring(15))
        base = _pairs(_rows(d, ms))
    assert set(base) == {out} and base[out]["flagged"] == "true", base
    assert _flags(ms, out).all()


def test_an_antenna_is_bad_only_above_the_threshold():
    """The whole-antenna rule is "more than (n_ant - 1) x threshold": with 41 antennas and 0.25 (10 baselines), an antenna
    on exactly 10 listed baselines stays good and one on 11 is bad (the heat map itself lists nothing here: quiet
    values from 1.00 to 1.02)."""
    n = 41
    pos = _layout(n, 47)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    quiet = np.fromfunction(lambda i, j: 1.0 + 0.002 * ((7 * i + 3 * j) % 11), (n, n))
    for k, want in ((10, set()), (11, {0})):
        hm, bad, _ = hbw.identify_bad_components(quiet, dist, n, [(0, j) for j in range(1, k + 1)], 5.0, 0.25, 100)
        assert list(hm) == [] and {int(x) for x in bad} == want, (k, hm, bad)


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
    """A baseline above the amplitude test's envelope is listed with its evidence (ratio, correlation, amplitude,
    envelope, local median), and `local` holds each tested baseline's local median and envelope (NaN where not tested:
    shorter than min_dist_m); a call of the version before (the mean frequency fourth) fails."""
    n = 60
    rng = np.random.default_rng(17)
    pos = np.zeros((n, 3))
    pos[:, 0], pos[:, 1] = rng.uniform(-400, 400, n), rng.uniform(-400, 400, n)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    assert dist[4, 9] > CUT50
    m = 1.0 + 0.01 * rng.standard_normal((n, n))
    m = (m + m.T) / 2
    m[4, 9] = m[9, 4] = 9.0
    raw = {p: m.copy() for p in ("XX", "XY", "YX", "YY")}
    ev, loc = {}, {}
    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            bad = hbw.analyze_amp_vs_uv(raw, pos, n, min_dist_m=CUT50, sigma_cut=7.0, plot_prefix="uvtest", window_size=50,
                                        evidence=ev, local=loc)
            try:
                hbw.analyze_amp_vs_uv(raw, pos, n, 50e6, 7.0, "uvtest", window_size=50)
                raise AssertionError("a call of the version before must fail")
            except TypeError:
                pass
        finally:
            os.chdir(cwd)
    assert (4, 9) in {tuple(sorted(map(int, b))) for b in bad} and (4, 9) in ev
    ratio, pol, a, env, med = ev[(4, 9)]
    assert pol == "XX" and a == 9.0 and abs(med - 1.0) < 0.01 and med < env < 9.0 and abs(ratio - a / env) < 1e-12
    mm, em = loc["XX"]
    assert (mm[4, 9], em[4, 9]) == (med, env)
    iu = np.triu_indices(n, k=1)
    tested = np.isfinite(mm[iu])
    assert np.array_equal(tested, dist[iu] >= CUT50) and set(loc) == {"XX", "XY", "YX", "YY"}


def test_step_refuses_raises_and_passes_the_config():
    """hot_baseline_step.run_step, process_subband's step 5: off, nothing runs; on without the worker, refused; the worker
    runs in the QA directory with every value from HOT_BASELINE_PARAMS, on the MS's absolute path (a relative one names
    it from the working directory, as the other steps do), and the working directory is restored; a worker error fails
    the subband, naming it."""
    log = logging.getLogger("test")
    calls = []

    class Worker:
        @staticmethod
        def run_diagnostics(a, logger):
            calls.append((a, os.getcwd()))

    class Failing:
        @staticmethod
        def run_diagnostics(a, logger):
            raise ValueError("no unflagged cross-correlation sample")

    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        assert hbs.run_step(False, None, "x.ms", d, "50MHz", log) is False and not calls
        try:
            hbs.run_step(True, None, "x.ms", d, "50MHz", log)
            raise AssertionError("the step on without its worker must be refused")
        except RuntimeError as e:
            assert str(e) == "50MHz: hot_baselines is on but the hot-baseline worker could not be imported", str(e)
        assert hbs.run_step(True, Worker, "50MHz_concat.ms", d, "50MHz", log) is True     # a relative --resume_ms
        assert calls[-1][0].ms == os.path.join(cwd, "50MHz_concat.ms") and os.getcwd() == cwd, calls[-1][0].ms
        assert hbs.run_step(True, Worker, "/work/50MHz_concat.ms", d, "50MHz", log) is True
        a, where = calls[-1]
        assert os.path.realpath(where) == os.path.realpath(d) and os.getcwd() == cwd
        P = config.HOT_BASELINE_PARAMS
        assert (a.ms, a.col, a.subband) == ("/work/50MHz_concat.ms", "CORRECTED_DATA", "50MHz")
        assert (a.subband_center_hz, a.freq_tol_hz) == (float(cfg.SUBBAND_FREQ_HZ["50MHz"]["center"]),
                                                       float(cfg.CHANNEL_BW_HZ))
        assert (a.min_baseline_wavelengths, a.local_window, a.sigma) == (
            hbs.MIN_BASELINE_WAVELENGTHS, hbs.LOCAL_WINDOW, hbs.LOCAL_SIGMA) == (8.5, 100, 5.0)
        assert (a.uv_sigma, a.threshold) == (P['uv_sigma'], P['bad_antenna_threshold'])
        assert a.apply_antenna_flags == a.apply_baseline_flags == P['apply_flags']
        assert (a.run_uv, a.run_heatmap) == (P['run_uv_analysis'], P['run_heatmap_analysis'])
        assert a.known_bad == hbs.load_known_bad() and a.known_bad.path == hbs.KNOWN_BAD_PATH
        try:
            hbs.run_step(True, Worker, "/work/51MHz_concat.ms", d, "51MHz", log)
            raise AssertionError("a subband without a center frequency must be refused")
        except RuntimeError as e:
            assert str(e).startswith("51MHz: the hot-baseline step failed: subband '51MHz' is not one of"
                                     " cfg.SUBBAND_FREQ_HZ"), str(e)
        assert len(calls) == 2, "the worker does not run for it"       # the relative and the absolute call above
        try:
            hbs.run_step(True, Failing, "x.ms", d, "50MHz", log)
            raise AssertionError("a failed step must fail the subband")
        except RuntimeError as e:
            assert str(e) == "50MHz: the hot-baseline step failed: no unflagged cross-correlation sample", str(e)
            assert isinstance(e.__cause__, ValueError)
        assert os.getcwd() == cwd


def test_the_step_refuses_a_test_switch_it_cannot_honor():
    """HOT_BASELINE_PARAMS['run_heatmap_analysis'] False is refused (the worker always runs the heat-map test, so the
    value would change nothing), and so is run_uv_analysis False: it would drop the amplitude test, which the ruling
    runs (PR #197 review 2: the heat map alone lists other baselines, and nothing refused it).  The subband fails,
    naming the key, before the worker runs; step_args passes both on as True."""
    log = logging.getLogger("test")
    calls = []

    class Worker:
        @staticmethod
        def run_diagnostics(a, logger):
            calls.append(a)

    P = config.HOT_BASELINE_PARAMS
    for key, says in (("run_heatmap_analysis", "is False, but this worker always runs the heat-map test"),
                      ("run_uv_analysis", "is False, which would drop the amplitude test")):
        old = P[key]
        P[key] = False
        try:
            with tempfile.TemporaryDirectory() as d:
                try:
                    hbs.run_step(True, Worker, "/work/50MHz_concat.ms", d, "50MHz", log)
                    raise AssertionError(f"{key} False must be refused")
                except RuntimeError as e:
                    assert str(e).startswith(f"50MHz: the hot-baseline step failed: HOT_BASELINE_PARAMS['{key}'] {says}"), \
                        str(e)
            assert not calls, "the worker does not run"
        finally:
            P[key] = old
    a = hbs.step_args("x.ms", "50MHz")
    assert (a.run_heatmap, a.run_uv) == (True, True), (a.run_heatmap, a.run_uv)


def test_the_step_runs_the_worker_on_the_ms():
    """run_step with the worker on a fake MS whose antennas are the shipped known-bad list's 352 (list_version 2 names every
    antenna of the array: each is on a pair of adjacent ARX input slots), with every value from the step (the amp-vs-uv
    test on): the list is written in the QA directory; the long hot baseline is flagged and the 28 m one not; each of the
    list's 741 baselines is flagged and listed with its reason, the three with the dead antenna (LWA133, every sample
    flagged before the step) noted as such; every row names the shipped list's sha256 and version 2."""
    kb = hbs.load_known_bad()
    list_ants = sorted({x for e in kb.entries for x in (e.number_a, e.number_b)})
    assert len(kb.entries) == 741 and len(list_ants) == 352
    names = [f"LWA{k:03d}" for k in list_ants]
    row_of = {hbs.antenna_number(x): r for r, x in enumerate(names)}
    kb_pairs = {tuple(sorted((row_of[e.number_a], row_of[e.number_b]))): e for e in kb.entries}
    dead = row_of[133]                                   # the scenario's dead antenna, on three of the list's pairs
    assert sum(dead in p for p in kb_pairs) == 3
    long_pair = (3, 30)                                  # LWA004 & LWA031, not listed
    short_pair = next((a, a + 1) for a in range(5, len(names) - 1)       # the first neighbors in row order not listed
                      if (a, a + 1) not in kb_pairs and not {a, a + 1} & {dead, *long_pair})
    assert long_pair not in kb_pairs and short_pair not in kb_pairs
    ms, n, pos, long_pair, short_pair = _hot_scenario(os.path.abspath("step.ms"), n=len(names), long_pair=long_pair,
                                                      short_pair=short_pair, dead=dead)   # run_step passes the absolute path
    FakeTable.DB[ms + "::ANTENNA"]["NAME"] = np.array(names)
    with tempfile.TemporaryDirectory() as d:
        with _stubs(n, pos):
            assert hbs.run_step(True, hbw, ms, d, "50MHz", logging.getLogger("test")) is True
        rows = _rows(d, os.path.basename(ms))
    base = _pairs(rows)
    assert set(base) == set(kb_pairs) | {long_pair}, sorted(set(base) ^ (set(kb_pairs) | {long_pair}))
    assert base[long_pair]["flagged"] == "true" and "known_bad" not in base[long_pair]["tests"], base[long_pair]
    for p, e in kb_pairs.items():
        r = base[p]
        assert "known_bad" in r["tests"] and r["flagged"] == "true" and r["known_bad_reason"] == e.reason, r
        assert (r["name1"], r["name2"]) == (names[p[0]], names[p[1]]) and _flags(ms, p).all(), r
        assert r["note"] == ("no unflagged sample before this step" if dead in p else ""), r
    assert not _flags(ms, short_pair).any()
    assert all(r["known_bad_sha256"] == kb.sha256 and r["known_bad_version"] == "2" for r in rows)


def test_process_subband_runs_the_step():
    """process_subband's step 5 is hot_baseline_step.run_step (read from its source: importing process_subband needs
    casatasks and PyBDSF): one call, with the step's switch and the guarded worker import, no direct call of the worker,
    and the step module imported at the top level, outside any try (its import error is never swallowed)."""
    with open(os.path.join(REPO, "exopipe", "phase1", "process_subband.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)]
    step = [c for c in calls if c.func.attr == "run_step" and getattr(c.func.value, "id", None) == "hot_baseline_step"]
    assert len(step) == 1, f"{len(step)} calls of hot_baseline_step.run_step"
    assert [getattr(x, "id", None) for x in step[0].args[:2]] == ["run_hot", "hot_baseline_worker"]
    assert not [c for c in calls if c.func.attr == "run_diagnostics"], "the worker is called only through the step"
    top = [s for s in tree.body if isinstance(s, ast.ImportFrom) and s.module == "exopipe.phase1"
           and [x.name for x in s.names] == ["hot_baseline_step"]]
    assert len(top) == 1, "hot_baseline_step is imported at the top level"


def test_the_heat_map_reads_the_mean_of_xy_and_yx():
    """The heat map's input is (XY + YX) / 2 of the unflagged-sample means (PR #197 review 2: `diag_matrix =
    raw_mean['XY']` passed every test).  With the amplitude test off, a baseline hot in XY only and one hot in YX only
    are listed and one hot in XX and YY only is not; the QA file's heatmap_value of every baseline from the cutoff is
    (XY + YX) / 2 of get_data_matrix's means (read before the run, which flags), to 1e-8, and blank below it."""
    n = 30
    pos = _layout(n, 61)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    xy_only, yx_only, xxyy_only = (1, 20), (4, 17), (8, 26)
    for pr in (xy_only, yx_only, xxyy_only):
        assert dist[pr] > CUT50, (pr, dist[pr])

    def amp(i, j, t, c, p):
        hot = ((i, j) == xy_only and p == 1) or ((i, j) == yx_only and p == 2) or ((i, j) == xxyy_only and p in (0, 3))
        return 50.0 if hot else _quiet(i, j)

    ms = _ms("xyyx.ms", n, amp, ntime=2, nchan=2, seed=17)
    mean, _, _ = hbw.get_data_matrix(ms)
    want = (mean["XY"] + mean["YX"]) / 2.0
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms), n, pos)
        listed = set(_pairs(_rows(d, ms)))
        qa = _tests(d, ms)
    assert listed == {xy_only, yx_only}, listed
    n_tested = 0
    for (i, j), r in qa.items():
        if dist[i, j] < CUT50:
            assert r["heatmap_value"] == "", ((i, j), r["heatmap_value"])
            continue
        n_tested += 1
        assert np.isclose(float(r["heatmap_value"]), want[i, j], rtol=1e-8, atol=0), ((i, j), r["heatmap_value"],
                                                                                         want[i, j])
    assert n_tested == int(np.sum(np.triu(dist >= CUT50, k=1))), n_tested


def test_every_value_that_decides_the_flags_is_in_the_record():
    """The record's rule names every value that decides which flags the step writes, so that a rerun with another value
    is refused, not skipped (PR #197 review 2: uv_sigma, bad_antenna_threshold, local_window and uv_test could each be
    dropped from it with no test failing; a --resume_ms on a set done at uv_sigma 7 would then be skipped at 6).  The
    rule's keys in order, and each value changed alone changes its own key and no other."""
    keys = ["data_column", "subband", "cutoff_wavelengths", "cutoff_frequency", "cutoff_frequency_hz", "cutoff_m",
            "local_window", "heatmap_sigma", "mad_to_sd", "uv_test", "uv_sigma", "bad_antenna_threshold", "antenna_flags",
            "baseline_flags", "known_bad_version", "known_bad_sha256"]

    def fields(rule):
        return dict(kv.split(":", 1) for kv in rule.split(","))

    base = hbw._step_rule(_args("x.ms"), "CORRECTED_DATA", F50, CUT50)
    assert [kv.split(":", 1)[0] for kv in base.split(",")] == keys, base
    f0 = fields(base)
    for key, kw, col, freq, cut in (
            ("data_column", {}, "DATA", F50, CUT50),
            ("subband", dict(subband="64MHz"), "CORRECTED_DATA", F50, CUT50),
            ("cutoff_wavelengths", dict(min_baseline_wavelengths=9.0), "CORRECTED_DATA", F50, CUT50),
            ("cutoff_frequency_hz", {}, "CORRECTED_DATA", F50 + 1.0, CUT50),
            ("cutoff_m", {}, "CORRECTED_DATA", F50, CUT50 + 0.001),
            ("local_window", dict(local_window=101), "CORRECTED_DATA", F50, CUT50),
            ("heatmap_sigma", dict(sigma=6.0), "CORRECTED_DATA", F50, CUT50),
            ("uv_test", dict(run_uv=True), "CORRECTED_DATA", F50, CUT50),
            ("uv_sigma", dict(uv_sigma=6.0), "CORRECTED_DATA", F50, CUT50),
            ("bad_antenna_threshold", dict(threshold=0.3), "CORRECTED_DATA", F50, CUT50),
            ("antenna_flags", dict(apply_antenna_flags=False), "CORRECTED_DATA", F50, CUT50),
            ("baseline_flags", dict(apply_baseline_flags=False), "CORRECTED_DATA", F50, CUT50),
            ("known_bad_version", dict(known_bad=_kb(version=2)), "CORRECTED_DATA", F50, CUT50),
            ("known_bad_sha256", dict(known_bad=_kb(sha="1" * 64)), "CORRECTED_DATA", F50, CUT50)):
        f = fields(hbw._step_rule(_args("x.ms", **kw), col, freq, cut))
        assert [k for k in keys if f[k] != f0[k]] == [key], (key, f, f0)
    old = hbs.MAD_TO_SD
    hbs.MAD_TO_SD = 1.5
    try:
        f = fields(hbw._step_rule(_args("x.ms"), "CORRECTED_DATA", F50, CUT50))
    finally:
        hbs.MAD_TO_SD = old
    assert [k for k in keys if f[k] != f0[k]] == ["mad_to_sd"], f


def test_the_amplitude_test_leaves_out_dead_antennas():
    """The amplitude test leaves out every baseline of a dead antenna (its XX median below 0.2 of the global median) in
    all four correlations, and the heat map still tests them (PR #197 review 2: `is_ignored = is_short_baseline` passed
    every test).  Antenna 7 is unflagged with XX at 0.1, the rest about 1: from the cutoff, its baselines are blank in
    every uv_* column of the QA file and have a heatmap_value, and every other baseline has all of them."""
    n, dead = 30, 7
    pos = _layout(n, 67)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)

    def amp(i, j, t, c, p):
        return 0.1 if dead in (i, j) and p == 0 else _quiet(i, j)

    ms = _ms("deadxx.ms", n, amp, ntime=2, nchan=2, seed=19)
    with tempfile.TemporaryDirectory() as d:
        _run_in(d, _args(ms, run_uv=True), n, pos)
        qa = _tests(d, ms)
        listed = set(_pairs(_rows(d, ms)))
    uv_cols = [f"uv_{p}_{k}" for p in ("XX", "XY", "YX", "YY") for k in ("amp", "local_median", "threshold")]
    n_dead = n_other = 0
    for (i, j), r in qa.items():
        if dist[i, j] < CUT50:
            continue
        if dead in (i, j):
            n_dead += 1
            assert all(r[c] == "" for c in uv_cols) and r["heatmap_value"] != "", ((i, j), r)
        else:
            n_other += 1
            assert all(r[c] != "" for c in uv_cols) and r["heatmap_value"] != "", ((i, j), r)
    assert n_dead >= 20 and n_other >= 300 and listed == set(), (n_dead, n_other, listed)


def test_a_robust_sd_of_0_is_refused_in_both_tests():
    """Where more than half of the baselines in a centered window equal their own local medians, the robust SD is 0 and
    the threshold would be the local median itself: the amplitude test listed every baseline above it there and the
    heat map none (PR #197 review 2).  Both tests refuse it, naming the correlation and the lengths, before the report,
    the QA file, the list, the record and any flag.  Here every sample is exactly 1 (real), so every tested baseline,
    from the cutoff, has a robust SD of 0."""
    n = 30
    pos = _layout(n, 71)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    lengths = dist[np.triu_indices(n, k=1)]
    tested = lengths[lengths >= CUT50]
    span = f"{len(tested)} of {len(tested)} tested baselines, {tested.min():.2f} to {tested.max():.2f} m long"
    for run_uv, says in ((True, f"amplitude test, XX: the robust SD is 0 at {span}"),
                         (False, f"heat map, (XY+YX)/2: the robust SD is 0 at {span}")):
        ms = _ms(f"flat{int(run_uv)}.ms", n, lambda i, j, t, c, p: 1.0, ntime=2, nchan=2, seed=23)
        FakeTable.DB[ms]["CORRECTED_DATA"][:] = 1.0
        flags0 = FakeTable.DB[ms]["FLAG"].copy()
        with tempfile.TemporaryDirectory() as d:
            try:
                _run_in(d, _args(ms, run_uv=run_uv), n, pos)
                raise AssertionError(f"run_uv={run_uv}: a robust SD of 0 must be refused")
            except RuntimeError as e:
                assert says in str(e) and str(e).endswith("refused, not decided"), str(e)
            assert os.listdir(d) == [], os.listdir(d)
        assert (FakeTable.DB[ms]["FLAG"] == flags0).all()
        assert hbw.STEP_RECORD_KEYWORD not in FakeTable.KW[ms]
    # where only a stretch of lengths has it, the amplitude test's error names that stretch's lengths (140 to 220 m)
    rng = np.random.default_rng(5)
    n = 80
    pos = np.zeros((n, 3))
    pos[:, 0], pos[:, 1] = rng.uniform(-500, 500, n), rng.uniform(-500, 500, n)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    m = 5.0 * np.exp(-dist / 200.0) + 1.0 + 0.05 * rng.standard_normal((n, n))
    m = (m + m.T) / 2
    m[(dist > 140.0) & (dist < 220.0)] = 2.0
    np.fill_diagonal(m, np.nan)
    with tempfile.TemporaryDirectory() as d:
        try:
            hbw.analyze_amp_vs_uv({p: m.copy() for p in ("XX", "XY", "YX", "YY")}, pos, n, min_dist_m=CUT50,
                                  sigma_cut=7.0, plot_prefix=os.path.join(d, "flat"), window_size=100)
            raise AssertionError("a stretch with a robust SD of 0 must be refused")
        except RuntimeError as e:
            got = re.search(r"amplitude test, XX: the robust SD is 0 at \d+ of \d+ tested baselines, ([0-9.]+) to"
                            r" ([0-9.]+) m long", str(e))
            assert got and 140.0 < float(got.group(1)) <= float(got.group(2)) < 220.0, str(e)
        assert os.listdir(d) == [], os.listdir(d)


def test_exactly_the_window_is_tested_and_one_fewer_refused():
    """Exactly `window` (100) testable baselines are tested and 99 are refused, in the amplitude test and in the heat map
    (PR #197 review 2: refusing at 100, or only below 95, passed every test).  15 antennas on a ring give 105
    baselines, all longer than the cutoff; 5 or 6 of them are fully flagged."""
    n = 15
    pos = _ring(n)
    gone = [(0, 1), (2, 5), (3, 9), (4, 12), (6, 13), (7, 11)]
    for run_uv, col, says in ((True, "uv_XX_amp", "amplitude test, XX: 99 testable baselines"),
                              (False, "heatmap_value", "heat map: 99 testable baselines")):
        for k in (5, 6):
            off = set(gone[:k])
            ms = _ms(f"win{int(run_uv)}{k}.ms", n, lambda i, j, t, c, p: _quiet(i, j),
                     lambda i, j, t, c, p, off=off: (i, j) in off, ntime=2, nchan=2, seed=31)
            with tempfile.TemporaryDirectory() as d:
                if k == 5:
                    _run_in(d, _args(ms, run_uv=run_uv), n, pos)
                    qa = _tests(d, ms)
                    assert sum(1 for r in qa.values() if r[col] != "") == 100, (run_uv, k)
                    continue
                try:
                    _run_in(d, _args(ms, run_uv=run_uv), n, pos)
                    raise AssertionError(f"run_uv={run_uv}: 99 testable baselines must be refused")
                except RuntimeError as e:
                    assert says in str(e), str(e)


def test_a_heat_map_z_of_exactly_sigma_is_not_listed():
    """The heat map lists z > sigma, not z >= sigma, as the study's rule does (PR #197 review 2: >= passed every test):
    with length_local_z replaced so that one baseline has z exactly 5 and another 5.000001, only the second is listed."""
    n = 20
    pos = _layout(n, 73)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)

    def fake(combined, dist_m, window):
        med, mad, z = (np.full((n, n), np.nan) for _ in range(3))
        iu = np.triu_indices(n, k=1)
        med[iu], mad[iu], z[iu] = 1.0, 0.01, 0.0
        z[0, 1], z[0, 2] = 5.0, 5.000001
        return med, mad, z

    old = hbw.length_local_z
    hbw.length_local_z = fake
    try:
        hm, bad, _ = hbw.identify_bad_components(np.ones((n, n)), dist, n, None, 5.0, 0.25, 100)
    finally:
        hbw.length_local_z = old
    assert sorted(tuple(int(x) for x in b) for b in hm) == [(0, 2)] and bad == set(), (hm, bad)


TESTS = [test_flagged_samples_are_left_out, test_without_flags_the_old_arithmetic, test_a_dead_antenna_changes_no_verdict,
         test_a_nan_row_changes_no_other_verdict, test_a_short_hot_baseline_is_not_tested,
         test_short_baselines_do_not_make_an_antenna_bad, test_a_bad_antennas_flags_cover_its_short_baselines,
         test_known_bad_baselines_are_flagged_at_any_length_and_not_counted,
         test_the_data_column_read_is_recorded, test_the_record_names_the_data_column_read,
         test_no_unflagged_sample_is_refused_before_any_output,
         test_a_plot_error_raises_after_the_flags_and_the_list,
         test_a_flag_write_error_leaves_the_intended_list_and_a_pending_record, test_a_record_write_error_writes_no_flag,
         test_a_rerun_on_a_flagged_ms_changes_nothing, test_a_done_record_from_another_version_or_rule_is_refused,
         test_a_fresh_ms_in_the_same_folder_is_flagged_again, test_a_pending_record_is_refused,
         test_a_dry_run_writes_no_record, test_the_rule_is_required_and_ruled, test_antenna_names_are_read_in_one_form,
         test_a_malformed_known_bad_file_is_refused, test_the_cutoff_is_set_at_the_subbands_center,
         test_the_heat_map_is_the_studys_rule, test_the_qa_file_lets_a_reviewer_recompute_every_verdict,
         test_the_reference_rolling_median_is_pandas,
         test_the_amplitude_test_on_equal_lengths_is_the_written_out_arithmetic, test_no_earlier_flag_is_cleared,
         test_too_few_testable_baselines_are_refused_before_any_output, test_an_antenna_is_bad_only_above_the_threshold,
         test_errors_raise, test_amp_vs_uv_evidence,
         test_step_refuses_raises_and_passes_the_config, test_the_step_refuses_a_test_switch_it_cannot_honor,
         test_the_step_runs_the_worker_on_the_ms, test_process_subband_runs_the_step,
         test_the_heat_map_reads_the_mean_of_xy_and_yx, test_every_value_that_decides_the_flags_is_in_the_record,
         test_the_amplitude_test_leaves_out_dead_antennas, test_a_robust_sd_of_0_is_refused_in_both_tests,
         test_exactly_the_window_is_tested_and_one_fewer_refused, test_a_heat_map_z_of_exactly_sigma_is_not_listed]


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
