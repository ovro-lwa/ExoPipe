"""Peel-port item 8: process_subband runs AOFlagger (step 3, on the concatenated hour of peeled snapshots) with the strategy
exopipe/phase1/aoflagger/LWA_opt_GH1_xyyx.lua, production's LWA_opt_GH1.lua with detection on XY and YX only, named and
checked by exopipe/phase1/aoflagger_step.py.  Data-free: AOFlagger itself is not run here (its node test is in the pull
request).  Run: python tests/test_aoflagger_item8.py
"""
import ast
import glob
import hashlib
import os
import shutil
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


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_the_strategy_file_is_the_ruled_one():
    assert step.STRATEGY_FILE == os.path.join(ROOT, "exopipe", "phase1", "aoflagger", "LWA_opt_GH1_xyyx.lua")
    assert step.strategy_file() == step.STRATEGY_FILE
    assert _sha256(step.STRATEGY_FILE) == step.STRATEGY_SHA256


def test_the_strategy_is_todays_with_detection_on_xy_and_yx_only():
    """the file is today's strategy with three comment lines on top and one line changed, so nothing else differs"""
    with open(step.STRATEGY_FILE, encoding="utf-8", newline="") as f:
        lines = f.readlines()
    assert all(x.startswith("-- ") for x in lines[:3]), "the first three lines are not the header comment"
    assert [x for x in lines if "local flag_polarizations =" in x] == [NEW_LINE], "detection is not on XY and YX only"
    today = "".join(TODAY_LINE if x == NEW_LINE else x for x in lines[3:])
    assert hashlib.sha256(today.encode("utf-8")).hexdigest() == TODAY_SHA256, "more than the one line differs from today's"


def test_the_command_names_the_checked_strategy():
    assert step.command("/fast/x/concat.ms") == ["aoflagger", "-strategy", step.STRATEGY_FILE, "/fast/x/concat.ms"]


def test_a_missing_or_changed_strategy_is_refused():
    old = step.STRATEGY_FILE
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "LWA_opt_GH1_xyyx.lua")
        shutil.copyfile(old, bad)
        with open(bad, "ab") as f:
            f.write(b"\n")
        try:
            step.STRATEGY_FILE = bad
            try:
                step.command("x.ms")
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


def test_process_subband_runs_aoflagger_with_the_step():
    """the one AOFlagger call of process_subband takes its command from the step; no module reads AOFLAGGER_STRATEGY"""
    path = os.path.join(ROOT, "exopipe", "phase1", "process_subband.py")
    tree = ast.parse(open(path, encoding="utf-8").read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "run_subprocess"
             and any(isinstance(a, ast.Constant) and isinstance(a.value, str) and "AOFlagger" in a.value for a in n.args)]
    assert len(calls) == 1, f"{len(calls)} AOFlagger calls in process_subband.py"
    first = calls[0].args[0]
    assert (isinstance(first, ast.Call) and isinstance(first.func, ast.Attribute) and first.func.attr == "command"
            and getattr(first.func.value, "id", None) == "aoflagger_step"
            and [getattr(a, "id", None) for a in first.args] == ["concat_ms"]), ast.dump(first)
    readers = []
    for f in sorted(glob.glob(os.path.join(ROOT, "exopipe", "**", "*.py"), recursive=True)):
        for n in ast.walk(ast.parse(open(f, encoding="utf-8").read())):
            if isinstance(n, ast.Attribute) and n.attr == "AOFLAGGER_STRATEGY":
                readers.append(f"{os.path.relpath(f, ROOT)}:{n.lineno}")
    assert not readers, f"AOFLAGGER_STRATEGY is still read: {readers}"


def test_pipeline_config_keeps_production_text():
    """v2 no longer reads the key, and its text stays production's (dewarp gate G-D0b)"""
    assert config.AOFLAGGER_STRATEGY == "/lustre/ghellbourg/AOFlagger_strat_opt/LWA_opt_GH1.lua"


TESTS = [test_the_strategy_file_is_the_ruled_one, test_the_strategy_is_todays_with_detection_on_xy_and_yx_only,
         test_the_command_names_the_checked_strategy, test_a_missing_or_changed_strategy_is_refused,
         test_process_subband_runs_aoflagger_with_the_step, test_pipeline_config_keeps_production_text]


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
