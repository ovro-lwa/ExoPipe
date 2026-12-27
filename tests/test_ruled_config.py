"""The ruled values of Phase 1 (the RULED maps of exopipe/phase1/hot_baseline_step.py, aoflagger_step.py,
hour_v_step.py and diffractive_scale.py, kept beside
the steps because
exopipe/common/pipeline_config.py must stay production's text, dewarp gate G-D0b): every RULED key names a value of its
own module, every ruling ID has the ledger's form and, where the ledger is reachable (a local run), is one of its rows, and
every ruled value equals the value pinned here, so a value cannot change without its ruling.  The known-bad baseline
list the step flags (exopipe/phase1/known_bad_baselines.json; flagged before the peel by known_bad_flag and after it by the
hot-baseline step) is pinned the same way: its version, its rulings (each a ledger row where the ledger is reachable), the
sha256 of its file (so exactly its 741 pairs, reasons and evidence), its 741 distinct pairs, and list_version 1's 20 pairs
among them.
Run: python tests/test_ruled_config.py
"""
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.phase1 import aoflagger_step   # noqa: E402
from exopipe.phase1 import diffractive_scale   # noqa: E402
from exopipe.phase1 import hot_baseline_step   # noqa: E402
from exopipe.phase1 import hour_v_step   # noqa: E402

LEDGER = "/lustre/gh/main/clv15/fix_ledger.csv"
# the modules that hold a RULED map ('module.NAME' -> its ledger ID, or a tuple of them)
MODULES = {"hot_baseline_step": hot_baseline_step, "aoflagger_step": aoflagger_step, "hour_v_step": hour_v_step,
           "diffractive_scale": diffractive_scale}
# 'module.NAME' -> the value its ruling set.  Change a value here only together with a new RULED ledger ID.
PINNED = {
    "hot_baseline_step.MIN_BASELINE_WAVELENGTHS": 8.5,
    "hot_baseline_step.LOCAL_WINDOW": 100,
    "hot_baseline_step.LOCAL_SIGMA": 5.0,
    "aoflagger_step.STRATEGY_SHA256": "5afdbc6b2c4d26bd175e543c02deee776c0ac1e64fcf9b7764c98246483c5ef1",
    "aoflagger_step.AOFLAGGER_VERSION": "AOFlagger 3.2 (2022-05-19)",
    "aoflagger_step.DATA_COLUMN": "CORRECTED_DATA",   # the calibrated, peeled visibilities (Gregg 2026-12-01)
    "hour_v_step.HOUR_V_OWN_MEAN_SUBTRACT": False,   # off until v2 subtracts a destriated Stokes V Master (Gregg 2026-11-30)
    "hour_v_step.MIN_FRAC": 0.5,
    # the diffractive-scale design's values (plan/designs/DIFFRACTIVE_SCALE_STEP_DESIGN_20261208.md, approved 2026-12-08)
    "diffractive_scale.K_RAD_HZ_PER_TECU": 8.448e9,
    "diffractive_scale.REFERENCE_FREQ_HZ": 60.0e6,
    "diffractive_scale.QUOTED_FREQS_HZ": (23.0e6, 46.0e6, 73.0e6),
    "diffractive_scale.FIXED_BETA": 1.89,
    "diffractive_scale.LAYER_HEIGHT_M": 300.0e3,
    "diffractive_scale.MIN_SOLVED_FRACTION": 0.9,
    "diffractive_scale.ALPHA_EXPECTED": -2.0,
    "diffractive_scale.ALPHA_TOLERANCE": 0.5,
    "diffractive_scale.THIRD_ORDER_BELOW_HZ": 40.0e6,
    "diffractive_scale.BIN_MIN_M": 10.0,
    "diffractive_scale.BIN_MAX_M": 2400.0,
    "diffractive_scale.D_AT_M": 1000.0,
    # Gregg's rulings of 2026-12-08 on the errors and the 6-hour window: the widening factors of the hourly jackknife, one
    # per quantity (the calibration's result, tests/fixtures/diffractive_scale_jackknife_calibration.json) and the window
    # length
    "diffractive_scale.JACKKNIFE_WIDENING_D1KM": 1.16,
    "diffractive_scale.JACKKNIFE_WIDENING_BETA": 1.11,
    "diffractive_scale.JACKKNIFE_WIDENING_RDIFF_60MHZ": 1.13,
    "diffractive_scale.JACKKNIFE_WIDENING_RDIFF_QUOTED": (1.13, 1.13, 1.13),
    "diffractive_scale.WINDOW_HOURS": 6,
    # Gregg's approval of 2026-12-22 (plan/designs/PEEL_QA_IN_V2_DESIGN_20261217.md 3.1, 3.3, 3.4): the headline fit's lowest
    # frequency; the low-band excess ratio's baseline and subbands
    "diffractive_scale.SECOND_FIT_ABOVE_HZ": 40.0e6,
    "diffractive_scale.LOW_BAND_EXCESS_AT_M": 100.0,
    "diffractive_scale.LOW_BAND_EXCESS_LOW": ("18MHz", "23MHz", "27MHz", "32MHz"),
    "diffractive_scale.LOW_BAND_EXCESS_REFERENCE": ("36MHz", "41MHz", "46MHz", "50MHz"),
    # Gregg 2026-12-25, "yes" to: a measured value for an hour "with one or two bad subbands, or without the outer antennas"
    "diffractive_scale.MAX_BAD_SUBBANDS": 2,
}
# 'module.NAME' -> (its value, the result file of the calibration that set it): values whose origin is a calibration and not a
# ruling (the module's CALIBRATED map).  The fewest subbands of a censored hour's refit: the approved design asks for a minimum
# set on synthetic screens and does not name the number.  The fewest good subbands of an hour with bad ones: Gregg's "yes" of
# 2026-12-25 names no number, it is justified from the archive.
PINNED_CALIBRATED = {
    "diffractive_scale.REFIT_MIN_SUBBANDS": (7, "tests/fixtures/diffractive_scale_censored_calibration.json"),
    "diffractive_scale.REFIT_MIN_SUBBANDS_NO_OUTER": (5, "tests/fixtures/diffractive_scale_good_subbands.json"),
}
# The known-bad list, list_version 2 (Gregg 2026-12-16, R-GREGG-20261216-PEEL-FLAG-TIER1-AC-HOT-BASELINES-AND-ADJACENT-ARX-
# LINES-KNOWN-BAD-LIST-V2: "Flag the tier 1 hot baselines and the adjacent ARX lines. It's good practice."; flagged early,
# R-GREGG-20261215-PEEL-SHELTER-AC-LENNOX-PAIRS-ON-KNOWN-BAD-LIST-FLAGGED-EARLY-LWA128-LWA160-EXEMPLAR): 741 pairs = the 20
# of list_version 1 unchanged + 422 shelter air-conditioner tier-1 pairs + 299 pairs on adjacent ARX input slots (built by
# the peel chat, results/shelter/known_bad_v2_20261216/build_report.txt).  The file's "ruling" names the three rulings,
# separated by "; " (the last with a note on what it covers).  Change it here only together with a new ruling and a new
# list_version.
KNOWN_BAD_VERSION = 2
KNOWN_BAD_RULINGS = ("R-GREGG-20261216-PEEL-FLAG-TIER1-AC-HOT-BASELINES-AND-ADJACENT-ARX-LINES-KNOWN-BAD-LIST-V2",
                     "R-GREGG-20261215-PEEL-SHELTER-AC-LENNOX-PAIRS-ON-KNOWN-BAD-LIST-FLAGGED-EARLY-LWA128-LWA160-EXEMPLAR",
                     "PEEL-DECISIONS-6-GREGG-20261129")
KNOWN_BAD_SHA256 = "5ce503b8a030c2fc48260b8032b10e559c3d16e2d623eb93f00203a9fbb5368b"
KNOWN_BAD_N_PAIRS = 741
# list_version 1 (Gregg's ruling PEEL-DECISIONS-6-GREGG-20261129, decision 3): the seven pairs of the peel tests'
# cfg/known_bad_short_pairs_20241229.json and 13 short baselines with a lasting cross-hand excess, as antenna numbers; all
# kept in list_version 2.
KNOWN_BAD_V1_PAIRS = {(128, 160), (48, 51), (159, 160), (128, 159), (128, 158), (127, 160), (127, 158),
                      (14, 15), (164, 197), (3, 7), (12, 38), (161, 165), (202, 225), (153, 188), (38, 41), (156, 158),
                      (8, 38), (133, 161), (163, 193), (156, 181)}


def _ruled():
    out = {}
    for name, mod in MODULES.items():
        for key, rid in mod.RULED.items():
            assert key.split(".", 1)[0] == name, f"{name}.RULED names {key}, not a value of {name}"
            out[key] = rid
    return out


def _value(key):
    name, attr = key.split(".", 1)
    assert hasattr(MODULES[name], attr), f"RULED key {key}: no {attr} in {name}"
    return getattr(MODULES[name], attr)


def test_keys_exist_and_values_are_pinned():
    ruled = _ruled()
    assert set(ruled) == set(PINNED), f"RULED and PINNED differ: {set(ruled) ^ set(PINNED)}"
    for key in ruled:
        assert _value(key) == PINNED[key], f"{key} = {_value(key)!r}, ruled {PINNED[key]!r}"


def test_calibrated_values_name_their_calibration():
    """A value set by a calibration is pinned, is not in RULED, and is the number its result file gives."""
    found = {k: v for mod in MODULES.values() for k, v in getattr(mod, "CALIBRATED", {}).items()}
    assert found == {k: f for k, (_, f) in PINNED_CALIBRATED.items()}, found
    for key, (value, path) in PINNED_CALIBRATED.items():
        assert key not in _ruled() and _value(key) == value, f"{key} = {_value(key)!r}, calibrated {value!r}"
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path), encoding="utf-8") as f:
            assert json.load(f)["minimum_subbands"] == value, f"{key}: {path} gives another number"


def test_ruling_ids():
    ruled = _ruled()
    ruled = {k: (v if isinstance(v, tuple) else (v,)) for k, v in ruled.items()}
    for key, rids in ruled.items():
        assert rids, f"{key}: no ruling ID"
        for rid in rids:
            assert isinstance(rid, str) and re.fullmatch(r"[A-Z0-9][A-Z0-9-]+[A-Z0-9]", rid), f"{key}: {rid!r} is not a ledger ID"
    if os.path.exists(LEDGER):
        with open(LEDGER, newline="", encoding="utf-8") as f:
            ids = {r["fix_id"] for r in csv.DictReader(f)}
        missing = {k: [v for v in vs if v not in ids] for k, vs in ruled.items() if any(v not in ids for v in vs)}
        assert not missing, f"not rows of {LEDGER}: {missing}"
    else:
        print(f"  ({LEDGER} not reachable: ID format checked only)")


def test_the_known_bad_list_is_pinned():
    kb = hot_baseline_step.load_known_bad()
    rulings = tuple(part.split()[0] for part in kb.ruling.split("; "))
    assert (kb.list_version, rulings) == (KNOWN_BAD_VERSION, KNOWN_BAD_RULINGS), (kb.list_version, kb.ruling)
    assert kb.sha256 == KNOWN_BAD_SHA256, f"{kb.path} has sha256 {kb.sha256}, not the pinned {KNOWN_BAD_SHA256}"
    pairs = [(min(e.number_a, e.number_b), max(e.number_a, e.number_b)) for e in kb.entries]
    assert len(pairs) == len(set(pairs)) == KNOWN_BAD_N_PAIRS, (len(pairs), len(set(pairs)))
    assert KNOWN_BAD_V1_PAIRS <= set(pairs) and len(KNOWN_BAD_V1_PAIRS) == 20, sorted(KNOWN_BAD_V1_PAIRS - set(pairs))
    assert all(e.name_a.startswith("LWA") and e.name_b.startswith("LWA") for e in kb.entries)
    for rid in rulings:
        assert re.fullmatch(r"[A-Z0-9][A-Z0-9-]+[A-Z0-9]", rid), f"{rid!r} is not a ledger ID"
    if os.path.exists(LEDGER):
        with open(LEDGER, newline="", encoding="utf-8") as f:
            ids = {r["fix_id"] for r in csv.DictReader(f)}
        assert set(rulings) <= ids, f"not rows of {LEDGER}: {sorted(set(rulings) - ids)}"


TESTS = [test_keys_exist_and_values_are_pinned, test_calibrated_values_name_their_calibration, test_ruling_ids,
         test_the_known_bad_list_is_pinned]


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
