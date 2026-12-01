"""Peel-port item 8: process_subband runs AOFlagger (step 3, on the concatenated hour of peeled snapshots) with the strategy
exopipe/phase1/aoflagger_strategies/LWA_opt_GH1_xyyx.lua, production's LWA_opt_GH1.lua with detection on XY and YX only,
and only with the tested AOFlagger, both checked by exopipe/phase1/aoflagger_step.py, which also keeps the MS's record of the
run.  Data-free: AOFlagger itself is not run here (tests/test_aoflagger_node_item8.py runs it on a node).
Run: python tests/test_aoflagger_item8.py
"""
import ast
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from exopipe.common import pipeline_config as config   # noqa: E402
from exopipe.phase1 import aoflagger_step as step      # noqa: E402

# today's strategy, /lustre/ghellbourg/AOFlagger_strat_opt/LWA_opt_GH1.lua, which production reads until the cutover
TODAY_SHA256 = "7ac4deae028fad2c7ab9af1bcfc0921d02119fd241faae86f723d8e6b61b14b4"
NEW_LINE = "  local flag_polarizations = { 'XY', 'YX' }\n"
TODAY_LINE = "  local flag_polarizations = input:get_polarizations()\n"
# the files allowed to name the AOFlagger command or production's strategy file
THIS = "tests/test_aoflagger_item8.py"
NODE_TEST = "tests/test_aoflagger_node_item8.py"
# the one other route to AOFlagger in this repository: the gh-account launcher of Orca's own Phase 1, production's route
# run under gh, outside v2's Phase 1, on today's strategy until the cutover (CUTOVER_READINESS: retire at the cutover)
ORCA_ROUTE = "tools/orca_gh.py"
LOG = logging.getLogger("test_aoflagger_item8")


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _tracked(*suffixes):
    """the repository's tracked files with these suffixes (git ls-files; a walk when git is absent)"""
    try:
        out = subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    except (OSError, subprocess.CalledProcessError):
        out = [os.path.relpath(os.path.join(d, f), ROOT) for d, _, fs in os.walk(ROOT)
               if ".git" not in os.path.relpath(d, ROOT).split(os.sep) for f in fs]
    return sorted(f for f in out if f.endswith(suffixes) and os.path.isfile(os.path.join(ROOT, f)))


def _ast(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return ast.parse(f.read())


class Ran:
    """a stand-in for subprocess.run that answers `aoflagger --version`"""

    def __init__(self, out=step.AOFLAGGER_VERSION + "\n", rc=0):
        self.out, self.rc, self.calls = out, rc, []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        return subprocess.CompletedProcess(cmd, self.rc, self.out, "")


class FakeTable:
    """the parts of casacore's table the step uses: an MS is a dict of table keywords plus, in cols, its DATA and FLAG
    columns (an MS without them has no rows)"""
    store = {}
    cols = {}
    DEFAULT_COLS = ("DATA", "CORRECTED_DATA", "FLAG")   # an MS without cols: a concatenation as the image stage makes it

    def __init__(self, name, ack=False, readonly=True):
        self.kw, self.readonly = FakeTable.store.setdefault(name, {}), readonly
        self.c = FakeTable.cols.get(name)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def keywordnames(self):
        return list(self.kw)

    def getkeyword(self, k):
        return self.kw[k]

    def putkeyword(self, k, v):
        assert not self.readonly, "a keyword written to a table opened read-only"
        self.kw[k] = v

    def nrows(self):
        return 0 if self.c is None else len(self.c["DATA"])

    def colnames(self):
        return list(FakeTable.DEFAULT_COLS) if self.c is None else list(self.c)

    def getcol(self, col, startrow=0, nrow=-1):
        return self.c[col][startrow:startrow + nrow].copy()

    def putcol(self, col, value, startrow=0, nrow=-1):
        assert not self.readonly, "a column written to a table opened read-only"
        self.c[col][startrow:startrow + nrow] = value


def test_the_strategy_file_is_the_ruled_one():
    assert step.STRATEGY_FILE == os.path.join(ROOT, "exopipe", "phase1", "aoflagger_strategies", "LWA_opt_GH1_xyyx.lua")
    assert step.strategy_file() == step.STRATEGY_FILE
    assert _sha256(step.STRATEGY_FILE) == step.STRATEGY_SHA256
    assert not os.path.exists(os.path.join(ROOT, "exopipe", "phase1", "aoflagger")), "a folder named like a module"


def test_the_strategy_is_todays_with_detection_on_xy_and_yx_only():
    """the file is today's strategy with three comment lines on top and one line changed, so nothing else differs"""
    with open(step.STRATEGY_FILE, encoding="utf-8", newline="") as f:
        lines = f.readlines()
    assert all(x.startswith("-- ") for x in lines[:3]), "the first three lines are not the header comment"
    assert [x for x in lines if "local flag_polarizations =" in x] == [NEW_LINE], "detection is not on XY and YX only"
    today = "".join(TODAY_LINE if x == NEW_LINE else x for x in lines[3:])
    assert hashlib.sha256(today.encode("utf-8")).hexdigest() == TODAY_SHA256, "more than the one line differs from today's"


def test_the_command_names_the_checked_strategy_and_the_corrected_column():
    assert step.DATA_COLUMN == "CORRECTED_DATA"
    assert step.command("/fast/x/concat.ms") == ["aoflagger", "-strategy", step.STRATEGY_FILE, "-column", "CORRECTED_DATA",
                                                 "/fast/x/concat.ms"]


def test_an_ms_without_the_corrected_column_is_refused_before_anything_is_written():
    """a concatenation without CORRECTED_DATA (no calibrated, peeled visibilities) is refused at the column check: no
    flag, no AOFlagger run, no record; the raw DATA column is never used in its place"""
    import numpy as np
    data = np.zeros((4, 3, 4), np.complex64)
    FakeTable.store = {}
    FakeTable.cols = {"raw.ms": {"DATA": data.copy(), "FLAG": np.zeros(data.shape, bool)}}
    cmds = []
    try:
        step.run_step(FakeTable, "raw.ms", False, lambda c, label: cmds.append(c), LOG, Ran())
        raise AssertionError("an MS without CORRECTED_DATA was not refused")
    except RuntimeError as e:
        assert getattr(e, "step", None) == step.COLUMN_STEP, e
        assert "has no CORRECTED_DATA column" in str(e) and "re-make it" in str(e), e
    assert cmds == [], "AOFlagger ran"
    assert not FakeTable.cols["raw.ms"]["FLAG"].any(), "flags were written before the refusal"
    assert step.RECORD_KEYWORD not in FakeTable.store.get("raw.ms", {}), "a refused MS got a record"


def test_a_missing_or_changed_strategy_is_refused():
    old = step.STRATEGY_FILE
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "LWA_opt_GH1_xyyx.lua")
        shutil.copyfile(old, bad)
        with open(bad, "ab") as f:
            f.write(b"\n")
        try:
            step.STRATEGY_FILE = bad
            for call in (lambda: step.command("x.ms"), lambda: step.check(Ran())):
                try:
                    call()
                    raise AssertionError("a changed strategy file was not refused")
                except RuntimeError as e:
                    assert f"has sha256 {_sha256(bad)}, not the ruled {step.STRATEGY_SHA256}" in str(e), e
            step.STRATEGY_FILE = os.path.join(d, "missing.lua")
            try:
                step.command("x.ms")
                raise AssertionError("a missing strategy file was not refused")
            except FileNotFoundError as e:
                assert "missing.lua is missing" in str(e), e
        finally:
            step.STRATEGY_FILE = old


def test_only_the_tested_aoflagger_runs():
    ran = Ran()
    assert step.check(ran) == (step.STRATEGY_FILE, "AOFlagger 3.2 (2022-05-19)")
    assert ran.calls == [["aoflagger", "--version"]]
    for bad, rc, want in (("AOFlagger 3.4.0 (2023-10-11)\n", 0, "not the tested 'AOFlagger 3.2 (2022-05-19)'"),
                          ("", 0, "aoflagger --version failed"), (step.AOFLAGGER_VERSION, 1, "exit code 1")):
        try:
            step.check(Ran(bad, rc))
            raise AssertionError(f"{bad!r} rc {rc} was not refused")
        except RuntimeError as e:
            assert want in str(e), e


def test_the_record_decides_a_rerun():
    v = step.AOFLAGGER_VERSION
    same = step.record(v, (5, 3), "2026-11-29T00:00:00Z")
    assert same == (f"strategy=LWA_opt_GH1_xyyx.lua; strategy_sha256={step.STRATEGY_SHA256}; aoflagger_version={v};"
                    " data_column=CORRECTED_DATA; zero_visibilities=5; zero_newly_flagged=3; utc=2026-11-29T00:00:00Z")
    assert step.decide(None, False, v) == "run"
    assert step.decide(same, True, v) == "skip" and step.decide(same, False, v) == "skip"
    other_sha = same.replace(step.STRATEGY_SHA256, TODAY_SHA256)
    before_zeros = same.replace(" data_column=CORRECTED_DATA; zero_visibilities=5; zero_newly_flagged=3;", "")
    from_data = same.replace(" data_column=CORRECTED_DATA;", "")      # v2's record of 2026-11-30: flags from raw DATA
    other_column = same.replace("data_column=CORRECTED_DATA", "data_column=DATA")
    assert len({same, before_zeros, from_data, other_column}) == 4
    for held, resumed, ver, want in ((None, True, v, "has no AOFLAGGER_FLAGS record"),
                                     (other_sha, True, v, "holds AOFlagger flags made by"),
                                     (same, True, "AOFlagger 3.4.0 (2023-10-11)", "holds AOFlagger flags made by"),
                                     (before_zeros, True, v, "before exactly-zero visibilities were flagged"),
                                     (from_data, True, v, "computed from the raw DATA column, not from CORRECTED_DATA"),
                                     (from_data, False, v, "computed from the raw DATA column, not from CORRECTED_DATA"),
                                     (other_column, True, v, "computed from DATA, not from CORRECTED_DATA")):
        try:
            step.decide(held, resumed, ver)
            raise AssertionError(f"{held} resumed={resumed} {ver} was not refused")
        except RuntimeError as e:
            assert want in str(e) and "re-make it" in str(e), e


def test_the_step_runs_records_and_skips():
    """a fresh MS is flagged and gets the record; resumed with that record it is not flagged again; resumed with
    another record, or with none, it is refused before AOFlagger runs"""
    ran = Ran()
    cmds = []
    FakeTable.store = {}
    assert step.run_step(FakeTable, "a.ms", False, lambda c, label: cmds.append((c, label)), LOG, ran) is True
    assert cmds == [(["aoflagger", "-strategy", step.STRATEGY_FILE, "-column", "CORRECTED_DATA", "a.ms"],
                     "AOFlagger (Post-Concat)")]
    rec = FakeTable.store["a.ms"][step.RECORD_KEYWORD]
    assert rec.startswith(f"strategy=LWA_opt_GH1_xyyx.lua; strategy_sha256={step.STRATEGY_SHA256};"
                          f" aoflagger_version={step.AOFLAGGER_VERSION}; data_column=CORRECTED_DATA;"
                          " zero_visibilities=0; zero_newly_flagged=0;"
                          " utc=") and re.search(r"utc=\d{4}-\d\d-\d\dT", rec)
    assert step.run_step(FakeTable, "a.ms", True, lambda c, label: cmds.append(c), LOG, ran) is False and len(cmds) == 1
    FakeTable.store["b.ms"] = {step.RECORD_KEYWORD: rec.replace(step.STRATEGY_SHA256, TODAY_SHA256)}
    for ms in ("b.ms", "c.ms"):
        try:
            step.run_step(FakeTable, ms, True, lambda c, label: cmds.append(c), LOG, ran)
            raise AssertionError(f"{ms} was not refused")
        except RuntimeError as e:
            assert "re-make it" in str(e), e
    assert len(cmds) == 1 and step.RECORD_KEYWORD not in FakeTable.store["c.ms"]
    assert ran.calls == [["aoflagger", "--version"]] * 4, "run_step did not check the binary first"
    try:
        step.run_step(FakeTable, "d.ms", False, lambda c, label: cmds.append(c), LOG, Ran("AOFlagger 3.4.0 (2023-10-11)\n"))
        raise AssertionError("another AOFlagger version was not refused")
    except RuntimeError as e:
        assert "not the tested" in str(e), e
    assert len(cmds) == 1 and "d.ms" not in FakeTable.store, "the MS was opened before the version check"


def test_a_failed_aoflagger_run_leaves_no_record_and_a_resume_is_refused():
    """AOFlagger fails (run_command raises, as process_subband.run_subprocess does on a nonzero exit; a job killed inside
    AOFlagger stops at the same point): the error propagates, the MS gets no record (none before the run either), and a
    resumed run of that MS is then refused before AOFlagger runs again"""
    class AOFlaggerFailed(Exception):
        pass

    cmds = []

    def fails(cmd, label):
        cmds.append(cmd)
        assert step.RECORD_KEYWORD not in FakeTable.store.get("e.ms", {}), "the record was written before AOFlagger ran"
        raise AOFlaggerFailed("AOFlagger (Post-Concat) failed with exit code 1")

    FakeTable.store = {}
    try:
        step.run_step(FakeTable, "e.ms", False, fails, LOG, Ran())
        raise AssertionError("a failed AOFlagger run did not raise")
    except AOFlaggerFailed as e:
        assert "exit code 1" in str(e), e
    assert cmds == [["aoflagger", "-strategy", step.STRATEGY_FILE, "-column", "CORRECTED_DATA", "e.ms"]], cmds
    assert step.RECORD_KEYWORD not in FakeTable.store.get("e.ms", {}), "a failed run left a record"
    try:
        step.run_step(FakeTable, "e.ms", True, lambda c, label: cmds.append(c), LOG, Ran())
        raise AssertionError("a resumed run after a failed one was not refused")
    except RuntimeError as e:
        assert "has no AOFLAGGER_FLAGS record" in str(e) and "re-make it" in str(e), e
    assert len(cmds) == 1 and step.RECORD_KEYWORD not in FakeTable.store["e.ms"], "AOFlagger ran again on the resumed MS"


def test_process_subband_checks_first_and_runs_aoflagger_with_the_step():
    """the image stage checks the strategy and binary before the concatenation, and its one AOFlagger run is the step's,
    read from the syntax tree, so commented-out or never-run code does not count: in run_stage_image the statement
    aoflagger_step.check() of an `if not skip_to_science:` block comes before the stage's one concatenation
    (concat_ms = concat_and_record(...)), which comes before the statement aoflagger_step.run_step(table, concat_ms,
    bool(getattr(args, 'resume_ms', None)), run_subprocess, logger) of an `if not skip_to_science:` block, before
    the pilot snapshot QA; the module calls the step nowhere else, except the zero flag of each staged set in the setup
    stage (stage_and_calibrate)"""
    src = open(os.path.join(ROOT, "exopipe", "phase1", "process_subband.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    stage = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_stage_image"]
    assert len(stage) == 1, "process_subband has no one run_stage_image"
    want = {"check": ast.dump(ast.parse("aoflagger_step.check()").body[0]),
            "run_step": ast.dump(ast.parse("aoflagger_step.run_step(table, concat_ms, bool(getattr(args, 'resume_ms',"
                                           " None)), run_subprocess, logger)").body[0])}
    step_calls = sorted(n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and isinstance(n.func.value, ast.Name) and n.func.value.id == "aoflagger_step")
    assert step_calls == ["check", "flag_exact_zeros", "header_cards", "held_record", "qa_fields", "run_step", "stamp",
                          "stamp"], f"the step is called otherwise: {step_calls}"
    # the zero flag's one direct call is the setup stage's, on each staged set (behavior: tests/test_checked_copy.py)
    setup = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stage_and_calibrate"]
    zcall = ast.dump(ast.parse("aoflagger_step.flag_exact_zeros(table, ms)", mode="eval").body)
    assert len(setup) == 1 and [ast.dump(n) for n in ast.walk(setup[0]) if isinstance(n, ast.Call)].count(zcall) == 1, \
        "the setup stage does not flag each staged set's exact zeros"
    guard = ast.dump(ast.parse("not skip_to_science", mode="eval").body)
    lines = {k: [s.lineno for n in ast.walk(stage[0]) if isinstance(n, ast.If) and ast.dump(n.test) == guard
                 for s in n.body if ast.dump(s) == d] for k, d in want.items()}
    assert len(lines["check"]) == 1, "aoflagger_step.check() is not one statement of an 'if not skip_to_science:' block"
    assert len(lines["run_step"]) == 1, "the step's run is not the expected statement of an 'if not skip_to_science:' block"
    target = ast.dump(ast.Name(id="concat_ms", ctx=ast.Store()))
    concat = [n.lineno for n in ast.walk(stage[0]) if isinstance(n, ast.Assign) and [ast.dump(t) for t in n.targets] == [target]
              and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == "concat_and_record"]
    assert len(concat) == 1, "the image stage's concatenation is not one concat_and_record call"
    heal = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and (getattr(n.func, "attr", None) or getattr(n.func, "id", None)) == "concatenate_with_auto_heal"]
    assert len(heal) == 1, "the concatenation is not the one helper call (v2 PR 202 moved the auto-heal call into it)"
    pilot = [i for i, x in enumerate(src.splitlines(), 1) if x.strip() == "# --- 4. PILOT SNAPSHOT QA ---"]
    assert len(pilot) == 1 and lines["check"][0] < concat[0] < lines["run_step"][0] < pilot[0], (lines, concat, pilot)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "run_subprocess"
             and any(isinstance(a, ast.Constant) and isinstance(a.value, str) and "AOFlagger" in a.value for a in n.args)]
    assert not calls, "process_subband runs AOFlagger itself"


def test_no_module_reads_the_old_strategy_key():
    """no tracked Python file reads pipeline_config.AOFLAGGER_STRATEGY: not as an attribute, an imported name or a string
    (exopipe/common/config.py's star import re-exports the name; reading it from there is an attribute or a name too)"""
    readers = []
    for rel in _tracked(".py"):
        if rel == THIS:
            continue
        for n in ast.walk(_ast(rel)):
            if ((isinstance(n, ast.Attribute) and n.attr == "AOFLAGGER_STRATEGY")
                    or (isinstance(n, ast.ImportFrom) and any(a.name == "AOFLAGGER_STRATEGY" for a in n.names))
                    or (isinstance(n, ast.Constant) and n.value == "AOFLAGGER_STRATEGY")):
                readers.append(f"{rel}:{n.lineno}")
    assert not readers, f"AOFLAGGER_STRATEGY is still read: {readers}"


def test_only_the_step_names_aoflagger_or_the_old_strategy():
    """in every tracked .py and .sh, the AOFlagger command is named only by the step, and production's strategy file only
    by pipeline_config.py's unread text (and by these tests)"""
    names, old = [], []
    for rel in _tracked(".py", ".sh"):
        if rel in (THIS, NODE_TEST):
            continue
        if rel.endswith(".py"):
            strings = [(n.lineno, n.value) for n in ast.walk(_ast(rel)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
            names += [f"{rel}:{i}" for i, v in strings if (v == "aoflagger" or v.startswith("aoflagger "))
                      and rel != "exopipe/phase1/aoflagger_step.py"]
            old += [f"{rel}:{i}" for i, v in strings if "LWA_opt_GH1.lua" in v and rel != "exopipe/common/pipeline_config.py"]
        else:
            with open(os.path.join(ROOT, rel), encoding="utf-8", errors="replace") as f:
                for i, line in enumerate(f, 1):
                    code = line.split("#", 1)[0]
                    if re.search(r"(^|[\s;&|(`'\"/])aoflagger(\s|$|['\"`;)])", code):
                        names.append(f"{rel}:{i}")
                    if "LWA_opt_GH1.lua" in code:
                        old.append(f"{rel}:{i}")
    assert not names, f"AOFlagger run outside aoflagger_step.py: {names}"
    assert not old, f"production's strategy file named outside pipeline_config.py: {old}"


def test_the_one_orca_route_is_tools_orca_gh():
    """the only tracked file that imports Orca's own Phase 1 (its subband tasks, which run AOFlagger with today's strategy)
    is the gh-account launcher, the stated exception"""
    users = set()
    for rel in _tracked(".py"):
        for n in ast.walk(_ast(rel)):
            mods = ([a.name for a in n.names] if isinstance(n, ast.Import)
                    else [n.module or ""] if isinstance(n, ast.ImportFrom) else [])
            if any(m == "orca" or m.startswith("orca.") for m in mods):
                users.add(rel)
    assert users == {ORCA_ROUTE}, f"files importing Orca: {sorted(users)}"


def test_pipeline_config_keeps_production_text():
    """v2 no longer reads the key, and its text stays production's (dewarp gate G-D0b)"""
    assert config.AOFLAGGER_STRATEGY == "/lustre/ghellbourg/AOFlagger_strat_opt/LWA_opt_GH1.lua"


def test_exact_zeros_are_flagged_before_aoflagger():
    """every exactly-zero visibility (real and imaginary parts both 0) is flagged before AOFlagger runs, per row, channel
    and correlation and across chunk boundaries; flags already set stay; the data and every other flag are unchanged; the
    record counts the zeros; flagging again adds nothing"""
    import numpy as np
    rng = np.random.default_rng(1)
    data = (rng.normal(size=(7, 3, 4)) + 1j * rng.normal(size=(7, 3, 4))).astype(np.complex64)
    zeros = [(0, 0, 0), (2, 1, 3), (3, 2, 1), (5, 0, 0), (6, 2, 3)]
    for r, c, p in zeros:
        data[r, c, p] = 0
    data[4, 1, 2] = 1j   # zero real part only: not a zero
    data[1, 2, 0] = 1    # zero imaginary part only: not a zero
    flags = np.zeros(data.shape, bool)
    flags[2, 1, 3] = True   # a zero already flagged
    flags[4, 0, 0] = True   # a flag elsewhere, kept
    want = flags.copy()
    for r, c, p in zeros:
        want[r, c, p] = True
    FakeTable.store = {}
    FakeTable.cols = {"z.ms": {"DATA": data.copy(), "CORRECTED_DATA": data.copy(), "FLAG": flags.copy()},
                      "z2.ms": {"DATA": data.copy(), "FLAG": flags.copy()}}
    seen = []
    assert step.run_step(FakeTable, "z.ms", False, lambda c, label: seen.append(FakeTable.cols["z.ms"]["FLAG"].copy()),
                         LOG, Ran()) is True
    assert len(seen) == 1 and (seen[0] == want).all(), "AOFlagger ran before every exactly-zero visibility was flagged"
    assert (FakeTable.cols["z.ms"]["DATA"] == data).all(), "the data changed"
    assert "; zero_visibilities=5; zero_newly_flagged=4; utc=" in FakeTable.store["z.ms"][step.RECORD_KEYWORD]
    assert step.flag_exact_zeros(FakeTable, "z2.ms", chunk_rows=3) == (5, 4)
    assert (FakeTable.cols["z2.ms"]["FLAG"] == want).all(), "flagging in chunks of 3 rows differs"
    assert step.flag_exact_zeros(FakeTable, "z2.ms", chunk_rows=2) == (5, 0), "flagging again added flags"
    assert (FakeTable.cols["z2.ms"]["FLAG"] == want).all()


def test_the_products_cards_carry_the_record():
    """header_cards gives the strategy file, its sha256, the AOFlagger version and the column flagged from as FITS cards
    whose values survive a write and read of the card (a value or comment too long for one card would warn: an error
    here)"""
    import warnings
    from astropy.io import fits
    rec = step.record(step.AOFLAGGER_VERSION, (5, 3), "2026-11-30T00:00:00Z")
    cards = step.header_cards(rec)
    assert [(k, v) for k, v, _ in cards] == [("AOFSTRAT", "LWA_opt_GH1_xyyx.lua"), ("AOFSHA", step.STRATEGY_SHA256),
                                             ("AOFVER", step.AOFLAGGER_VERSION), ("AOFCOL", "CORRECTED_DATA")], cards
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for k, v, c in cards:
            card = fits.Card(k, v, c)
            back = fits.Card.fromstring(card.image)
            assert back.value == v and back.keyword == k, card.image


def test_stamp_writes_the_cards_and_nothing_else():
    """stamp writes the four cards into each file's primary header, both where the header has room and where it must grow
    (2 spare card slots, as in wsclean's images), keeps every other card and the data, changes no byte on a second stamp,
    and raises for a file it cannot stamp"""
    import hashlib as _h
    import warnings
    import numpy as np
    from astropy.io import fits
    cards = step.header_cards(step.record(step.AOFLAGGER_VERSION, (5, 3), "2026-11-30T00:00:00Z"))
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as d:
        paths, before = [], {}
        for name, ncards in (("room.fits", 10), ("full.fits", 69)):
            data = rng.normal(size=(64, 64)).astype(np.float32)
            hdu = fits.PrimaryHDU(data)
            while len(hdu.header) < ncards:   # cards before END
                hdu.header[f"KEY{len(hdu.header):04d}"] = (len(hdu.header), "filler")
            p = os.path.join(d, name)
            hdu.writeto(p)
            with open(p, "rb") as f:
                raw = f.read()
            end = next(i for i in range(0, len(raw), 80) if raw[i:i + 8] == b"END     ") // 80
            assert name != "full.fits" or (end + 1) == 70, f"the full header has {end + 1} of 72 slots used"
            with fits.open(p, memmap=False) as h:
                before[p] = (h[0].header.copy(), h[0].data.copy())
            paths.append(p)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert step.stamp(paths, cards, workers=2) == 2
        for p in paths:
            with fits.open(p, memmap=False) as h:
                hdr, data = h[0].header, h[0].data
                assert [(k, hdr[k]) for k, _, _ in cards] == [(k, v) for k, v, _ in cards], p
                rest = [(c.keyword, c.value, c.comment) for c in hdr.cards if c.keyword not in ("AOFSTRAT", "AOFSHA", "AOFVER", "AOFCOL")]
                assert rest == [(c.keyword, c.value, c.comment) for c in before[p][0].cards], f"{p}: other cards changed"
                assert np.array_equal(data, before[p][1]), f"{p}: the data changed"
        sums = {p: _h.sha256(open(p, "rb").read()).hexdigest() for p in paths}
        assert step.stamp(paths, cards) == 2
        assert sums == {p: _h.sha256(open(p, "rb").read()).hexdigest() for p in paths}, "a second stamp changed a file"
        try:
            step.stamp(paths + [os.path.join(d, "missing.fits")], cards)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a file that cannot be stamped did not raise")


def test_the_qa_record_holds_the_record():
    """the subband's QA record holds the record's fields, the counts as integers"""
    rec = step.record(step.AOFLAGGER_VERSION, (5, 3), "2026-11-30T00:00:00Z")
    assert step.qa_fields(rec) == {"strategy": "LWA_opt_GH1_xyyx.lua", "strategy_sha256": step.STRATEGY_SHA256,
                                   "aoflagger_version": step.AOFLAGGER_VERSION, "data_column": "CORRECTED_DATA",
                                   "zero_visibilities": 5,
                                   "zero_newly_flagged": 3, "utc": "2026-11-30T00:00:00Z"}


def test_process_subband_stamps_every_imaging_run():
    """read from the syntax tree of run_stage_image: right after the step's run, in the same `if not skip_to_science:`
    block, the record is read from the MS, made into the cards and written into the subband's QA record; every
    add_timestamps_to_images(dir, prefix, ...) call is followed at once by the stamp of every FITS file of that run,
    stamp(glob.glob(os.path.join(<dir's parts>, f"{prefix}-*.fits")), aof_cards); the PB correction comes after it"""
    src = open(os.path.join(ROOT, "exopipe", "phase1", "process_subband.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    stage = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_stage_image"][0]
    run = ast.dump(ast.parse("aoflagger_step.run_step(table, concat_ms, bool(getattr(args, 'resume_ms', None)), "
                             "run_subprocess, logger)").body[0])
    after = [ast.dump(ast.parse(x).body[0]) for x in (
        "aof_record = aoflagger_step.held_record(table, concat_ms)",
        "aof_cards = aoflagger_step.header_cards(aof_record)",
        "utils.update_staging_record(args.work_dir, subband_val, {'aoflagger_flags': aoflagger_step.qa_fields(aof_record)})")]
    guard = ast.dump(ast.parse("not skip_to_science", mode="eval").body)
    found = 0
    for n in ast.walk(stage):
        if isinstance(n, ast.If) and ast.dump(n.test) == guard:
            body = [ast.dump(s) for s in n.body]
            if run in body:
                i = body.index(run)
                assert body[i + 1:i + 4] == after, "the record, cards and QA record do not follow the step's run"
                found += 1
    assert found == 1, f"the step's run is in {found} 'if not skip_to_science:' blocks"
    stamps = 0
    for n in ast.walk(stage):
        for field in ("body", "orelse"):
            seq = getattr(n, field, None)
            if not isinstance(seq, list):
                continue
            for i, s in enumerate(seq):
                if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                        and getattr(s.value.func, "attr", None) == "add_timestamps_to_images"):
                    continue
                d, prefix = s.value.args[0], s.value.args[1]
                parts = d.args if isinstance(d, ast.Call) and getattr(d.func, "attr", None) == "join" else [d]
                assert i + 1 < len(seq), f"line {s.lineno}: nothing follows the run's renaming"
                nxt = seq[i + 1]
                # n_stamped = aoflagger_step.stamp(glob.glob(os.path.join(<parts>, f"{<prefix>}-*.fits")), aof_cards)
                ok = (isinstance(nxt, ast.Assign) and [ast.dump(t) for t in nxt.targets]
                      == [ast.dump(ast.Name(id="n_stamped", ctx=ast.Store()))] and isinstance(nxt.value, ast.Call)
                      and ast.dump(nxt.value.func) == ast.dump(ast.parse("aoflagger_step.stamp", mode="eval").body)
                      and len(nxt.value.args) == 2 and not nxt.value.keywords
                      and ast.dump(nxt.value.args[1]) == ast.dump(ast.parse("aof_cards", mode="eval").body))
                g = nxt.value.args[0] if ok else None
                ok = ok and (isinstance(g, ast.Call) and ast.dump(g.func) == ast.dump(ast.parse("glob.glob", mode="eval").body)
                             and len(g.args) == 1 and isinstance(g.args[0], ast.Call)
                             and ast.dump(g.args[0].func) == ast.dump(ast.parse("os.path.join", mode="eval").body))
                j = g.args[0].args if ok else []
                ok = ok and (len(j) == len(parts) + 1 and all(ast.dump(a) == ast.dump(b) for a, b in zip(j, parts))
                             and isinstance(j[-1], ast.JoinedStr) and len(j[-1].values) == 2
                             and isinstance(j[-1].values[0], ast.FormattedValue)
                             and ast.dump(j[-1].values[0].value) == ast.dump(prefix)
                             and isinstance(j[-1].values[1], ast.Constant) and j[-1].values[1].value == "-*.fits")
                assert ok, f"line {s.lineno}: the run's files are not stamped at once"
                later = [m.lineno for t in seq[i + 1:] for m in ast.walk(t) if isinstance(m, ast.Call)
                         and getattr(m.func, "id", None) == "apply_pb_correction"]
                assert all(x > seq[i + 1].lineno for x in later)
                stamps += 1
    timestamps = [n for n in ast.walk(stage) if isinstance(n, ast.Call)
                  and getattr(n.func, "attr", None) == "add_timestamps_to_images"]
    assert stamps == len(timestamps) == 2, (stamps, len(timestamps))


TESTS = [test_the_strategy_file_is_the_ruled_one, test_the_strategy_is_todays_with_detection_on_xy_and_yx_only,
         test_the_command_names_the_checked_strategy_and_the_corrected_column,
         test_an_ms_without_the_corrected_column_is_refused_before_anything_is_written,
         test_a_missing_or_changed_strategy_is_refused,
         test_only_the_tested_aoflagger_runs, test_the_record_decides_a_rerun, test_the_step_runs_records_and_skips,
         test_a_failed_aoflagger_run_leaves_no_record_and_a_resume_is_refused,
         test_process_subband_checks_first_and_runs_aoflagger_with_the_step, test_no_module_reads_the_old_strategy_key,
         test_only_the_step_names_aoflagger_or_the_old_strategy, test_the_one_orca_route_is_tools_orca_gh,
         test_pipeline_config_keeps_production_text, test_exact_zeros_are_flagged_before_aoflagger,
         test_the_products_cards_carry_the_record, test_stamp_writes_the_cards_and_nothing_else,
         test_the_qa_record_holds_the_record, test_process_subband_stamps_every_imaging_run]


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
