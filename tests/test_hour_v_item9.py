"""Peel-port item 9: process_subband's hour V imaging step images a column with each baseline's own-hour mean subtracted in
XY and YX (exopipe/phase1/hour_v_step.py), the mean taken in the 10-second sets' own frame (before chgcentre's re-phasing),
written just before that step's wsclean run and removed right after it; no other step reads it; the image stage refuses the
hour before chgcentre, and the step before it writes anything, without a record that the sets' w was fixed per baseline and
that the pinned chgcentre re-phases the hour.  Data-free, on a synthetic hour with a stand-in for casacore's table and for
the chgcentre binary.
Run: python tests/test_hour_v_item9.py
"""
import ast
import atexit
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from exopipe.common import pipeline_config as config   # noqa: E402
from exopipe.phase1 import hour_v_step as hv            # noqa: E402

LOG = logging.getLogger("test_hour_v_item9")
NA, NT, NC = 5, 12, 3                                    # antennas (15 baselines with the autocorrelations), integrations, channels
FREQ = 50.0e6 + 1.0e6 * np.arange(NC)                   # Hz, the synthetic subband's channels
# chgcentre multiplies row r, channel k by exp(-s 2 pi i (w_new - w_old) nu_k / c) with s = +1: measured per sample on 10 real
# archived 50 MHz sets each of 2024-12-28 and 2026-02-15, concatenated, field-fixed and re-phased as the image stage does it
# (max relative residual 6.0e-8 over 1.2e8 samples per night; peel chat, scripts/item9_chgcentre_identity_20261129.py)
CHGCENTRE_MEASURED = 1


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

    def keywordnames(self):
        return list(self.cols.get("_keywords", {}))

    def getkeyword(self, k):
        return self.cols["_keywords"][k]


class FakeStat:
    def __init__(self, free):
        self.f_bavail, self.f_frsize = free, 1


hv._statvfs = lambda path: FakeStat(10 ** 12)            # room for every test column unless a test says otherwise

# the module's pin, checked in test_chgcentre_is_pinned; the other tests run with a stand-in binary pinned in its place
PINNED_CHGCENTRE = (hv.CHGCENTRE_BIN, hv.CHGCENTRE_SHA256)
_BIN_DIR = tempfile.mkdtemp(prefix="test_hour_v_item9_")
atexit.register(shutil.rmtree, _BIN_DIR, True)


def stand_in(name, text):
    path = os.path.join(_BIN_DIR, name)
    with open(path, "wb") as f:
        f.write(text)
    return path, hashlib.sha256(text).hexdigest()


hv.CHGCENTRE_BIN, hv.CHGCENTRE_SHA256 = stand_in("chgcentre", b"a stand-in for the pinned chgcentre\n")


def add_column(t, src, name):
    t.cols[name] = np.zeros_like(t.cols[src])


def make_ms(name="hour.ms", corrected=False, corr=(9, 10, 11, 12), seed=1, nt=NT, frame=True):
    """an hour of NT integrations, time-major rows; XY and YX carry a constant per baseline and channel (the ground term);
    two entries are flagged too often to be subtracted: 7 of 12 integrations (5 unflagged < 6) and 11 of 12 (1 < 2).  UVW is
    zero (the frame phase is 1, as for sets never re-phased); with frame, the image stage's input-frame record is written"""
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
    cols = {"ANTENNA1": a1, "ANTENNA2": a2, "TIME": time, "DATA": data, "FLAG": flag, "UVW": np.zeros((nr, 3)),
            "DATA_DESC_ID": np.zeros(nr, np.int32)}
    if corrected:
        cols["CORRECTED_DATA"] = (data * 2).astype(np.complex64)
    FakeTable.store[name] = cols
    FakeTable.store[name + "/POLARIZATION"] = {"CORR_TYPE": np.array([list(corr)])}
    FakeTable.store[name + "/SPECTRAL_WINDOW"] = {"CHAN_FREQ": FREQ[None, :].copy()}
    if frame:
        hv.record_input_frame(FakeTable, name, False, "50MHz", LOG)
    return cols


def rephase(c, seed=3, turns=7.3, name="hour.ms"):
    """the hour of make_ms as the image stage leaves it: each baseline gets a constant w_old (the sets' frame; recorded as the
    input frame, as the image stage does right before chgcentre), then chgcentre makes w drift by turns x 0.6-1.2 turns over
    the hour at FREQ[0] (zero on autocorrelations) and multiplies every sample by exp(-s 2 pi i (w_new - w_old) nu / c).
    Returns (the sets' DATA, CORRECTED_DATA or None, the rotation (rows, channels, 1), w_new)."""
    rng = np.random.default_rng(seed)
    nb = NA * (NA + 1) // 2
    nr = len(c["TIME"])
    b, k = np.arange(nr) % nb, np.arange(nr) // nb
    cross = c["ANTENNA1"][:nb] != c["ANTENNA2"][:nb]
    c["UVW"][:, 2] = np.where(cross, rng.uniform(-300, 300, nb), 0.0)[b]
    hv.record_input_frame(FakeTable, name, False, "50MHz", LOG)
    rate = np.where(cross, rng.uniform(0.6, 1.2, nb), 0.0) * turns * (hv.C_M_S / FREQ[0]) / (NT - 1)
    dw = rate[b] * (k - (NT - 1) / 2)
    rot = np.exp(-1j * (CHGCENTRE_MEASURED * 2 * np.pi / hv.C_M_S) * dw[:, None] * FREQ[None, :])[:, :, None]
    pre = c["DATA"].copy(), (c["CORRECTED_DATA"].copy() if "CORRECTED_DATA" in c else None)
    for col in ("DATA", "CORRECTED_DATA"):
        if col in c:
            c[col] = (c[col] * rot).astype(np.complex64)
    c["UVW"][:, 2] = c["UVW"][:, 2] + dw
    return pre[0], pre[1], rot, c["UVW"][:, 2].copy()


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
    assert isinstance(run(), dict)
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
    rec = run()
    want = study_column(c["CORRECTED_DATA"], c["FLAG"], NA * (NA + 1) // 2)
    assert np.allclose(c[hv.COLUMN], want, rtol=1e-6, atol=1e-6)
    assert rec["source_column"] == "CORRECTED_DATA", rec


def test_a_rerun_gives_the_same_column_and_the_record():
    c = make_ms()
    first_rec = run()
    first = c[hv.COLUMN].copy()
    rec = run()
    assert np.array_equal(c[hv.COLUMN], first)
    assert {k: rec[k] for k in ("step_version", "column", "source_column", "min_frac", "integrations", "chgcentre_sign")} == {
        "step_version": hv.STEP_VERSION, "column": hv.COLUMN, "source_column": "DATA", "min_frac": 0.5, "integrations": NT,
        "chgcentre_sign": CHGCENTRE_MEASURED}, rec
    assert rec["entries"] == (NA * (NA + 1) // 2) * NC * 2 and rec["entries_subtracted"] == first_rec["entries_subtracted"]
    assert rec["freq_hz"] == [FREQ[0], FREQ[-1], NC] and rec["input_frame"]["passed"], rec
    assert set(c["_keywords"]) == {hv.FRAME_KEYWORD}, "the step left a record of its own in the MS"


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
    fails; every other step runs without it; the MS's keywords are untouched"""
    nb = NA * (NA + 1) // 2
    with tempfile.TemporaryDirectory() as qa:
        for step in config.IMAGING_STEPS:
            c = make_ms()
            kw = dict(c["_keywords"])
            want = study_column(c["DATA"], c["FLAG"], nb)
            seen = []

            def run_image():
                seen.append(np.allclose(c[hv.COLUMN], want, rtol=1e-6, atol=1e-6) if hv.COLUMN in c else None)
                return "ran"

            rec = hv.image(step, run_image, FakeTable, "hour.ms", add_column, remove_column, "50MHz", LOG, qa)
            assert hv.COLUMN not in c and c["_keywords"] == kw, step["suffix"]
            if hv.selected(step):
                assert seen == [True] and rec["image"] == step["suffix"], step["suffix"]
            else:
                assert seen == [None] and rec is None, step["suffix"]
        vstep = [s for s in config.IMAGING_STEPS if hv.selected(s)][0]
        c = make_ms()

        def failing():
            assert hv.COLUMN in c
            raise RuntimeError("wsclean failed")
        try:
            hv.image(vstep, failing, FakeTable, "hour.ms", add_column, remove_column, "50MHz", LOG, qa)
            raise AssertionError("a failed hour V image did not raise")
        except RuntimeError as e:
            assert str(e) == "wsclean failed", e
        assert hv.COLUMN not in c

        def bad_remove(t, name):
            raise OSError("disk")
        make_ms()
        try:
            hv.image(vstep, lambda: "ran", FakeTable, "hour.ms", add_column, bad_remove, "50MHz", LOG, qa)
            raise AssertionError("a failed removal did not raise")
        except RuntimeError as e:
            assert "could not be removed after the hour V imaging: disk" in str(e), e
        old = hv.HOUR_V_OWN_MEAN_SUBTRACT
        try:
            hv.HOUR_V_OWN_MEAN_SUBTRACT = False
            c = make_ms()
            seen = []
            assert hv.image(vstep, lambda: seen.append(hv.COLUMN in c), FakeTable, "hour.ms", add_column, remove_column,
                            "50MHz", LOG, qa) is None and seen == [False]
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
    with tempfile.TemporaryDirectory() as qa:
        assert isinstance(hv.image(vstep, run_image, FakeTable, "hour.ms", add_column, rm, "50MHz", Log(), qa), dict)
        assert removed == [hv.COLUMN, hv.COLUMN] and seen == [True] and hv.COLUMN not in c, (removed, seen)
        assert len(warned) == 1 and "left in the MS by an earlier run" in warned[0], warned
        make_ms()
        warned.clear()
        assert isinstance(hv.image(vstep, lambda: "ran", FakeTable, "hour.ms", add_column, remove_column, "50MHz", Log(), qa),
                          dict)
    assert not warned, "a warning without a column left behind"


def test_off_wrong_correlations_and_errors():
    c = make_ms()
    assert run(on=False) is None and hv.COLUMN not in c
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
    """every IMAGING_STEPS wsclean run goes through hour_v_step.image, after the hot-baseline step; the input frame is
    recorded once, after the field fix and right before chgcentre, which runs as hour_v_step.chgcentre_path(), checked with
    AOFlagger's check before any work.  Read from the syntax tree, so commented-out code does not count (as in
    tests/test_aoflagger_item8.py since PR #199's review 2)"""
    src = open(os.path.join(ROOT, "exopipe", "phase1", "process_subband.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    stage = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_stage_image"]
    assert len(stage) == 1, "process_subband has no one run_stage_image"
    stage = stage[0]

    def expr(text):
        return ast.dump(ast.parse(text, mode="eval").body)

    # the module calls hour_v_step's functions once each, and no step-runner of it
    hv = sorted(n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name) and n.func.value.id == "hour_v_step")
    assert hv == ["check_chgcentre", "chgcentre_path", "image", "imaging_args", "record_input_frame"], hv
    # every wsclean run of IMAGING_STEPS is the step's: one loop, whose body images through hour_v_step.image
    loops = [n for n in ast.walk(stage) if isinstance(n, ast.For) and ast.dump(n.target) == ast.dump(ast.Name(id="step", ctx=ast.Store()))
             and ast.dump(n.iter) == expr("config.IMAGING_STEPS")]
    assert len(loops) == 1, "the image stage has no one loop over config.IMAGING_STEPS"
    image = ast.dump(ast.parse("hour_v_step.image(step, lambda: run_subprocess(cmd, f\"Imaging {step['suffix']}\"), table, concat_ms,"
                               " hour_v_step.casacore_add_column, hour_v_step.casacore_remove_column, subband_val, logger,"
                               " os.path.join(args.work_dir, \"QA\"))").body[0])
    in_loop = [s.lineno for s in loops[0].body if ast.dump(s) == image]
    assert len(in_loop) == 1, "process_subband does not image through hour_v_step.image as expected"
    wsclean = expr("run_subprocess(cmd, f\"Imaging {step['suffix']}\")")
    assert sum(ast.dump(n) == wsclean for n in ast.walk(tree)) == 1, "a wsclean run outside the step"
    hot = [n.lineno for n in ast.walk(stage) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
           and n.func.attr == "run_step" and isinstance(n.func.value, ast.Name) and n.func.value.id == "hot_baseline_step"]
    assert len(hot) == 1 and hot[0] < loops[0].lineno < in_loop[0], (hot, loops[0].lineno, in_loop)
    adds = [n for n in ast.walk(stage) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add)]
    assert sum(ast.dump(n.right) == expr("hour_v_step.imaging_args(step)") for n in adds) == 1
    assert not any(expr("step['args']") in (ast.dump(n.left), ast.dump(n.right)) for n in adds), "step['args'] added to a command"
    # the frame record: one statement, after the field fix and right before chgcentre, in the same block
    guard = expr("not skip_to_science")
    ifs = [n for n in ast.walk(stage) if isinstance(n, ast.If) and ast.dump(n.test) == guard]

    def at(match):
        return [(k, i) for k, n in enumerate(ifs) for i, s in enumerate(n.body) if match(s)]

    frame = ast.dump(ast.parse("hour_v_step.record_input_frame(table, concat_ms, bool(getattr(args, 'resume_ms', None)),"
                               " subband_val, logger)").body[0])
    fix = ast.dump(ast.parse("utils.fix_field_id(concat_ms, logger)").body[0])

    def is_chgcentre(s):
        c = s.value if isinstance(s, ast.Expr) else None
        if not (isinstance(c, ast.Call) and getattr(c.func, "id", None) == "run_subprocess" and c.args
                and isinstance(c.args[0], ast.List) and len(c.args[0].elts) >= 2):
            return False
        return [ast.dump(e) for e in c.args[0].elts[:2]] == [expr("hour_v_step.chgcentre_path()"), expr("concat_ms")]

    f, c, x = at(lambda s: ast.dump(s) == frame), at(is_chgcentre), at(lambda s: ast.dump(s) == fix)
    assert len(f) == 1 and len(c) == 1 and len(x) == 1, ("frame record, chgcentre, field fix", f, c, x)
    assert f[0][0] == c[0][0] == x[0][0] and x[0][1] < f[0][1], "the frame is not recorded after the field fix, in its block"
    assert c[0][1] == f[0][1] + 1, "something runs between the frame record and chgcentre"
    named = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
             and n.value.rstrip().endswith("chgcentre")]
    assert not named, f"chgcentre named by a string, not hour_v_step.chgcentre_path(): {named}"
    # chgcentre is checked first: the block that checks AOFlagger checks it next, before the concatenation or the resume
    first = [n.lineno for n in ifs if [ast.dump(s) for s in n.body[:2]]
             == [ast.dump(ast.parse(t).body[0]) for t in ("aoflagger_step.check()", "hour_v_step.check_chgcentre()")]]
    assert len(first) == 1, "chgcentre is not checked first"
    target = ast.dump(ast.Name(id="concat_ms", ctx=ast.Store()))
    assigns = [n for n in ast.walk(stage) if isinstance(n, ast.Assign) and [ast.dump(t) for t in n.targets] == [target]]
    concat = [n.lineno for n in assigns if isinstance(n.value, ast.Call) and getattr(n.value.func, "id", None) == "concat_and_record"]
    resume = [n.lineno for n in assigns if ast.dump(n.value) == expr("args.resume_ms")]
    assert len(concat) == 1 and len(resume) == 1, ("the concatenation and the resume", concat, resume)
    heal = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and (getattr(n.func, "attr", None) or getattr(n.func, "id", None)) == "concatenate_with_auto_heal"]
    assert len(heal) == 1, "the concatenation is not the one helper call (v2 PR 202 moved the auto-heal call into it)"
    frame_line = ifs[f[0][0]].body[f[0][1]].lineno
    assert first[0] < min(concat[0], resume[0]) < frame_line, "chgcentre is not checked before the concatenation or the resume"


def test_a_ground_fixed_term_is_removed_after_chgcentre():
    """a signal constant per baseline and channel in the sets' frame (the ground term), seen after chgcentre's re-phasing,
    leaves nothing in the column where the entry is subtracted (the mean of ed6b081, taken in the re-phased frame, kept
    most of it); entries with too few unflagged samples, and XX and YY, are left as they are"""
    nb = NA * (NA + 1) // 2
    c = make_ms()
    c["DATA"][..., 1:3] = np.tile(c["DATA"][:nb, :, 1:3], (NT, 1, 1))     # XY and YX: the ground term alone
    ground = np.abs(c["DATA"][:nb, :, 1:3]).max()
    rephase(c)
    v = c["DATA"].copy()
    run()
    out, f = c[hv.COLUMN], c["FLAG"]
    sub = 0
    for b in range(nb):
        rows = np.arange(b, len(v), nb)
        for ch in range(NC):
            for k in (1, 2):
                if (~f[rows, ch, k]).sum() >= max(2, hv.MIN_FRAC * NT):
                    assert np.abs(out[rows, ch, k]).max() < 1e-5 * ground, (b, ch, k, np.abs(out[rows, ch, k]).max())
                    sub += 1
                else:
                    assert np.array_equal(out[rows, ch, k], v[rows, ch, k]), (b, ch, k)
    assert sub == nb * NC * 2 - 2, sub
    assert np.array_equal(out[..., 0], v[..., 0]) and np.array_equal(out[..., 3], v[..., 3])
    old = np.abs(v[..., 1:3] - v[..., 1:3].reshape(NT, nb, NC, 2).mean(axis=0)[np.arange(len(v)) % nb]).max()
    assert old > 0.5 * ground, "the test's re-phasing is too weak to tell the two frames apart"


def test_a_phase_center_term_survives():
    """a signal constant in the re-phased frame (sky emission at the phase center) is not removed: each sample keeps
    1 - mean(p) conj(p) of it, mean(p) being the entry's mean of the frame phase over its unflagged samples"""
    nb = NA * (NA + 1) // 2
    c = make_ms()
    _, _, _, w = rephase(c)
    s = c["DATA"][:nb].copy()
    c["DATA"][..., 1:3] = np.tile(s[..., 1:3], (NT, 1, 1))                 # XY and YX: constant at the phase center
    run()
    out, f = c[hv.COLUMN], c["FLAG"]
    p = np.exp(1j * (CHGCENTRE_MEASURED * 2 * np.pi / hv.C_M_S) * w[:, None] * FREQ[None, :])
    worst = 1.0
    for b in range(nb):
        rows = np.arange(b, len(out), nb)
        if c["ANTENNA1"][b] == c["ANTENNA2"][b]:
            continue
        for ch in range(NC):
            for k in (1, 2):
                ok = ~f[rows, ch, k]
                if ok.sum() < max(2, hv.MIN_FRAC * NT):
                    continue
                mp = p[rows, ch][ok].mean()
                want = s[b, ch, k] * (1 - mp * np.conj(p[rows, ch]))
                assert np.allclose(out[rows, ch, k], want, rtol=1e-5, atol=1e-5), (b, ch, k)
                worst = min(worst, np.abs(out[rows, ch, k]).min() / abs(s[b, ch, k]))
    assert worst > 0.5, f"a phase-center term kept only {worst:.2f} of itself"


def test_the_column_is_the_studys_number_in_the_sets_frame():
    """after chgcentre, the column is the study's column of the sets before chgcentre, rotated as chgcentre rotated the
    data; XX and YY are chgcentre's data unchanged; both DATA and CORRECTED_DATA"""
    nb = NA * (NA + 1) // 2
    for corrected in (False, True):
        c = make_ms(corrected=corrected)
        pre, pre_corr, rot, _ = rephase(c)
        run()
        src = pre_corr if corrected else pre
        post = c["CORRECTED_DATA" if corrected else "DATA"]
        want = (study_column(src, c["FLAG"], nb) * rot).astype(np.complex64)
        got = c[hv.COLUMN]
        assert np.allclose(got[..., 1:3], want[..., 1:3], rtol=1e-5, atol=1e-5), np.abs(got - want)[..., 1:3].max()
        assert np.array_equal(got[..., 0], post[..., 0]) and np.array_equal(got[..., 3], post[..., 3])


def refused_at_record(c, why, resumed=False):
    """the image stage's record refuses the hour (before chgcentre), naming why"""
    try:
        hv.record_input_frame(FakeTable, "hour.ms", resumed, "50MHz", LOG)
    except RuntimeError as e:
        assert str(e).startswith("50MHz: the hour V input-frame check refused the hour: ") and why in str(e), e
        return
    raise AssertionError(f"not refused at the record: {why}")


def refused_at_step(c, why):
    """the step refuses before it writes anything, naming why"""
    try:
        run()
    except RuntimeError as e:
        assert str(e).startswith("50MHz: the hour V own-hour mean step failed: ") and why in str(e), e
        assert hv.COLUMN not in c
        return
    raise AssertionError(f"not refused at the step: {why}")


def test_the_input_frame_gate():
    """the image stage's record of the sets' w before chgcentre, measured in chunks: a w that moves by more than 1 mm on a
    baseline or is not finite, a resumed MS without a record, a record of another MS's rows or of another chgcentre refuses
    the hour at the record (the subband fails before chgcentre), and the step refuses the same records before it writes
    anything; a new concatenation keeps its refused record; a resumed MS keeps its concatenation's record and is not
    measured again; with the step off nothing is recorded"""
    nb = NA * (NA + 1) // 2
    old_chunk = hv.CHUNK_ROWS
    try:
        hv.CHUNK_ROWS = 7                                                  # 180 rows: the measurement in 26 chunks
        c = make_ms()
        rec = json.loads(c["_keywords"][hv.FRAME_KEYWORD])
        assert rec["passed"] and rec["max_spread_m"] == 0 and rec["baselines"] == NA * (NA - 1) // 2 and rec["rows"] == nb * NT
        assert rec["max_spread_baseline"] is None and " on baseline" not in hv._frame_text(rec), rec   # no w moves: none named
        assert rec["version"] == hv.FRAME_VERSION and rec["tolerance_m"] == hv.W_SPREAD_TOL_M == 1e-3, rec
        assert rec["chgcentre"] == {"path": hv.CHGCENTRE_BIN, "sha256": hv.CHGCENTRE_SHA256}, rec
        rows7 = np.arange(7, nb * NT, nb)                                 # baseline 7 = antennas (1, 3)
        c["UVW"][:, 2] = 3.0
        c["UVW"][rows7[-1], 2] = 3.002                                    # row 172, in the 25th chunk: 2 mm
        refused_at_record(c, "not fixed per baseline over the hour before chgcentre")
        rec = json.loads(c["_keywords"][hv.FRAME_KEYWORD])               # the refused hour keeps its record
        assert not rec["passed"] and rec["baselines_over"] == 1 and rec["over"][0][:2] == [1, 3], rec
        assert abs(rec["max_spread_m"] - 0.002) < 1e-12 and rec["max_spread_baseline"] == [1, 3], rec
        refused_at_step(c, "not fixed per baseline over the hour before chgcentre")
        c["UVW"][rows7, 2] = 3.0 + 0.0009 * np.arange(NT) / (NT - 1)     # 0.9 mm: accepted
        assert hv.record_input_frame(FakeTable, "hour.ms", False, "50MHz", LOG)["passed"] and isinstance(run(), dict)
        del c[hv.COLUMN]
        c["UVW"][9, 2] = np.nan
        refused_at_record(c, "1 rows with a non-finite w")
        rec = json.loads(c["_keywords"][hv.FRAME_KEYWORD])
        assert rec["nonfinite_w_rows"] == 1 and not rec["passed"], rec
        refused_at_step(c, "1 rows with a non-finite w")
        del c["_keywords"][hv.FRAME_KEYWORD]
        refused_at_record(c, "re-run from the concatenation", resumed=True)
        refused_at_step(c, "re-run from the concatenation")
        c = make_ms()                                                      # resumed: the concatenation's record is kept
        kept = c["_keywords"][hv.FRAME_KEYWORD]
        c["UVW"][rows7, 2] = 0.5 * np.arange(NT)                           # as after a chgcentre
        assert hv.record_input_frame(FakeTable, "hour.ms", True, "50MHz", LOG) == json.loads(kept)
        assert c["_keywords"][hv.FRAME_KEYWORD] == kept
        for k, v, why in (("rows", nb * NT - 1, "rows and the MS has 180: not this MS's record"),
                          ("chgcentre", {"path": "/usr/bin/chgcentre", "sha256": "0" * 64}, "whose sign (CHGCENTRE_SIGN = 1)"),
                          ("chgcentre", None, "names chgcentre None with sha256 None")):
            c["_keywords"][hv.FRAME_KEYWORD] = json.dumps(dict(json.loads(kept), **{k: v}))
            refused_at_record(c, why, resumed=True)
            refused_at_step(c, why)
        c = make_ms(frame=False)
        refused_at_record(c, "re-run from the concatenation", resumed=True)
        assert "_keywords" not in c
        old = hv.HOUR_V_OWN_MEAN_SUBTRACT
        try:
            hv.HOUR_V_OWN_MEAN_SUBTRACT = False
            assert hv.record_input_frame(FakeTable, "hour.ms", False, "50MHz", LOG) is None and "_keywords" not in c
        finally:
            hv.HOUR_V_OWN_MEAN_SUBTRACT = old
    finally:
        hv.CHUNK_ROWS = old_chunk


def test_chgcentre_is_pinned():
    """with the step on, the image stage runs the chgcentre whose sign was measured, by its path, after checking its sha256
    before any work: a different or missing binary refuses there and at the record of a new concatenation, which then writes
    no record; with the step off, the first chgcentre on PATH as before and no check"""
    assert PINNED_CHGCENTRE == ("/opt/bin/chgcentre", "430bd3c27f0121a82a0821eead01c497ff3c97434aeffab3158742ff68555f5e")
    assert hv.check_chgcentre() == {"path": hv.CHGCENTRE_BIN, "sha256": hv.CHGCENTRE_SHA256}
    assert hv.chgcentre_path() == hv.CHGCENTRE_BIN
    other, other_sha = stand_in("chgcentre_rebuilt", b"another build of chgcentre\n")
    old = hv.CHGCENTRE_BIN
    try:
        for path, why in ((other, f"has sha256 {other_sha}, not {hv.CHGCENTRE_SHA256}, the binary whose sign"),
                          (other + "_missing", "is missing")):
            hv.CHGCENTRE_BIN = path
            try:
                hv.check_chgcentre()
                raise AssertionError(f"not refused: {path}")
            except RuntimeError as e:
                assert why in str(e), e
            c = make_ms(frame=False)
            try:
                hv.record_input_frame(FakeTable, "hour.ms", False, "50MHz", LOG)
                raise AssertionError(f"the record did not refuse: {path}")
            except RuntimeError as e:
                assert str(e).startswith("50MHz: the hour V input-frame check failed: chgcentre") and why in str(e), e
            assert "_keywords" not in c
    finally:
        hv.CHGCENTRE_BIN = old
    on = hv.HOUR_V_OWN_MEAN_SUBTRACT
    try:
        hv.HOUR_V_OWN_MEAN_SUBTRACT = False
        assert hv.check_chgcentre() is None and hv.chgcentre_path() == "chgcentre"
    finally:
        hv.HOUR_V_OWN_MEAN_SUBTRACT = on


def test_an_unflagged_nan_is_left_out_of_the_mean():
    """an unflagged NaN leaves its entry's mean like a flagged sample: the column equals the one made with that sample
    flagged instead, except at the sample itself, which stays NaN"""
    nb = NA * (NA + 1) // 2
    r = 2 * nb + 6                                                         # integration 2, baseline 6, channel 0, XY
    c = make_ms()
    c["FLAG"][np.arange(6, nb * NT, nb), 0, 1] = False
    c["FLAG"][r, 0, 1] = True
    run()
    want = c[hv.COLUMN].copy()
    c["FLAG"][r, 0, 1] = False
    c["DATA"][r, 0, 1] = np.nan
    run()
    got = c[hv.COLUMN]
    assert np.isnan(got[r, 0, 1]) and np.isfinite(got[np.arange(6, nb * NT, nb)[3:], 0, 1]).all()
    m = np.ones(got.shape, bool)
    m[r, 0, 1] = False
    assert np.array_equal(got[m], want[m]), "the NaN entered a mean"


def test_too_little_free_space_refuses():
    """the step needs 1.25 x the column's value bytes plus the hour V imaging's outputs (134,238,208 bytes) free on the MS's
    file system, and refuses before writing anything otherwise"""
    assert hv.FREE_FACTOR == 1.25 and hv.WSCLEAN_OUTPUT_BYTES == 134238208
    c = make_ms()
    size = c["DATA"].nbytes
    need = int(1.25 * size) + 134238208
    old = hv._statvfs
    try:
        hv._statvfs = lambda path: FakeStat(need - 1)
        try:
            run()
            raise AssertionError("too little free space was not refused")
        except RuntimeError as e:
            assert "GB free on the MS's file system" in str(e) and hv.COLUMN not in c, e
        hv._statvfs = lambda path: FakeStat(need)
        rec = run()
        assert rec["needed_bytes"] == need and rec["free_bytes"] == need, rec
    finally:
        hv._statvfs = old


def test_a_failed_step_leaves_no_column():
    """the step failing after it created the column (here: its second chunk's write) leaves no column behind, and the hour
    V image is not made"""
    vstep = [s for s in config.IMAGING_STEPS if hv.selected(s)][0]
    c = make_ms()
    calls = []

    class Failing(FakeTable):
        def putcol(self, col, v, startrow=0, nrow=-1):
            calls.append(startrow)
            if len(calls) == 2:
                raise OSError("disk full")
            FakeTable.putcol(self, col, v, startrow, nrow)
    old = hv.CHUNK_ROWS
    try:
        hv.CHUNK_ROWS = 7
        with tempfile.TemporaryDirectory() as qa:
            try:
                hv.image(vstep, lambda: calls.append("imaged"), Failing, "hour.ms", add_column, remove_column, "50MHz", LOG, qa)
                raise AssertionError("a failed step did not raise")
            except RuntimeError as e:
                assert str(e) == "50MHz: the hour V own-hour mean step failed: disk full", e
            assert hv.COLUMN not in c and "imaged" not in calls and not os.listdir(qa), (calls, os.listdir(qa))
    finally:
        hv.CHUNK_ROWS = old


def test_the_record_goes_to_qa_and_is_returned():
    """the step's record is image()'s return value and the run's QA/hour_v_own_mean_<subband>.json; nothing of it stays in
    the MS"""
    vstep = [s for s in config.IMAGING_STEPS if hv.selected(s)][0]
    c = make_ms(corrected=True)
    kw = dict(c["_keywords"])
    with tempfile.TemporaryDirectory() as qa:
        rec = hv.image(vstep, lambda: None, FakeTable, "hour.ms", add_column, remove_column, "50MHz", LOG, qa)
        with open(os.path.join(qa, "hour_v_own_mean_50MHz.json"), encoding="utf-8") as fh:
            on_disk = json.load(fh)
    assert on_disk == rec and rec["image"] == vstep["suffix"] and rec["step_version"] == hv.STEP_VERSION, rec
    assert rec["source_column"] == "CORRECTED_DATA" and rec["integrations"] == NT and rec["input_frame"] == json.loads(
        kw[hv.FRAME_KEYWORD]), rec
    assert c["_keywords"] == kw and hv.COLUMN not in c


def test_an_interrupted_hour_v_image_still_removes_the_column():
    """an interrupt during the hour V step's wsclean run (KeyboardInterrupt, from a SIGINT such as ctrl-C) still removes
    the column, the interrupt is what image() raises, and no record is written"""
    vstep = [s for s in config.IMAGING_STEPS if hv.selected(s)][0]
    c = make_ms()
    seen = []

    def interrupted():
        seen.append(hv.COLUMN in c)
        raise KeyboardInterrupt("wsclean interrupted")
    with tempfile.TemporaryDirectory() as qa:
        try:
            hv.image(vstep, interrupted, FakeTable, "hour.ms", add_column, remove_column, "50MHz", LOG, qa)
            raise AssertionError("an interrupted hour V image did not raise")
        except KeyboardInterrupt as e:
            assert str(e) == "wsclean interrupted", e
        assert seen == [True] and hv.COLUMN not in c and not os.listdir(qa), (seen, os.listdir(qa))


def test_more_than_one_spectral_window_is_refused():
    """an MS with two spectral windows, or with rows of a second DATA_DESC_ID, is refused before the step writes anything"""
    for case in ("two windows", "a second DATA_DESC_ID"):
        c = make_ms()
        if case == "two windows":
            FakeTable.store["hour.ms/SPECTRAL_WINDOW"] = {"CHAN_FREQ": np.stack([FREQ, FREQ + 10.0e6])}
            want = "2 spectral windows (DATA_DESC_ID [0])"
        else:
            c["DATA_DESC_ID"][::2] = 1
            want = "1 spectral windows (DATA_DESC_ID [0, 1])"
        try:
            run()
            raise AssertionError(f"{case}: not refused")
        except RuntimeError as e:
            assert str(e) == f"50MHz: the hour V own-hour mean step failed: {want}: the step needs one", e
        assert hv.COLUMN not in c, case


def test_the_record_counts_the_entries_left_unsubtracted():
    """the record counts the entries with at least one unflagged sample but fewer than max(2, MIN_FRAC x integrations),
    whose samples stay as they are; a fully flagged entry is not among them"""
    c = make_ms()
    nb = NA * (NA + 1) // 2
    f = c["FLAG"]
    r = np.arange(len(f))
    f[(r % nb == 4) & (r // nb == NT - 1), 2, 2] = False         # baseline 4, channel 2, YX: 1 unflagged sample
    f[r % nb == 6, 0, 1] = True                                  # baseline 6, channel 0, XY: none
    rec = run()
    n = (~f[..., 1:3]).reshape(NT, nb, NC, 2).sum(axis=0)        # unflagged samples per baseline, channel, XY / YX
    low = (n > 0) & (n < max(2, 0.5 * NT))
    assert n[3, 1, 0] == 5 and n[4, 2, 1] == 1 and n[6, 0, 0] == 0 and low[3, 1, 0] and low[4, 2, 1], n
    assert rec["entries_unsubtracted_with_samples"] == int(low.sum()) >= 2, rec
    assert rec["entries_subtracted"] + rec["entries_unsubtracted_with_samples"] + int((n == 0).sum()) == rec["entries"], rec


TESTS = [test_the_mean_of_xy_and_yx_is_zero_where_subtracted, test_xx_yy_flags_and_the_source_column_are_unchanged,
         test_the_column_is_the_studys_number, test_corrected_data_is_the_source_when_present,
         test_a_rerun_gives_the_same_column_and_the_record, test_two_integrations_need_both_unflagged,
         test_flagged_samples_never_enter_the_mean, test_the_column_exists_only_while_the_hour_v_step_images,
         test_a_column_left_by_a_killed_run_is_removed_first,
         test_off_wrong_correlations_and_errors,
         test_only_the_hour_v_step_reads_the_column, test_process_subband_images_every_step_through_the_step,
         test_a_ground_fixed_term_is_removed_after_chgcentre, test_a_phase_center_term_survives,
         test_the_column_is_the_studys_number_in_the_sets_frame, test_the_input_frame_gate, test_chgcentre_is_pinned,
         test_an_unflagged_nan_is_left_out_of_the_mean, test_too_little_free_space_refuses,
         test_a_failed_step_leaves_no_column, test_the_record_goes_to_qa_and_is_returned,
         test_an_interrupted_hour_v_image_still_removes_the_column, test_more_than_one_spectral_window_is_refused,
         test_the_record_counts_the_entries_left_unsubtracted]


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
