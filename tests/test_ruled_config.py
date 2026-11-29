"""The ruled values of Phase 1 (the RULED map of exopipe/phase1/hot_baseline_step.py, kept beside the step because
exopipe/common/pipeline_config.py must stay production's text, dewarp gate G-D0b): every RULED key names a value of its
own module, every ruling ID has the ledger's form and, where the ledger is reachable (a local run), is one of its rows, and
every ruled value equals the value pinned here, so a value cannot change without its ruling.
Run: python tests/test_ruled_config.py
"""
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.phase1 import hot_baseline_step   # noqa: E402

LEDGER = "/lustre/gh/main/clv15/fix_ledger.csv"
# the modules that hold a RULED map ('module.NAME' -> its ledger ID)
MODULES = {"hot_baseline_step": hot_baseline_step}
# 'module.NAME' -> the value its ruling set.  Change a value here only together with a new RULED ledger ID.
PINNED = {
    "hot_baseline_step.MIN_FLAG_BASELINE_M": 32.0,
}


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


def test_ruling_ids():
    ruled = _ruled()
    for key, rid in ruled.items():
        assert re.fullmatch(r"[A-Z0-9][A-Z0-9-]+[A-Z0-9]", rid), f"{key}: {rid!r} is not a ledger ID"
    if os.path.exists(LEDGER):
        with open(LEDGER, newline="", encoding="utf-8") as f:
            ids = {r["fix_id"] for r in csv.DictReader(f)}
        missing = {k: v for k, v in ruled.items() if v not in ids}
        assert not missing, f"not rows of {LEDGER}: {missing}"
    else:
        print(f"  ({LEDGER} not reachable: ID format checked only)")


TESTS = [test_keys_exist_and_values_are_pinned, test_ruling_ids]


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
