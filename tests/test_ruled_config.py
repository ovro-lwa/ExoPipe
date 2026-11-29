"""The ruled values of Phase 1's configuration (exopipe/common/pipeline_config.py RULED): every RULED key exists, every
ruling ID has the ledger's form and, where the ledger is reachable (a local run), is one of its rows, and every ruled value
equals the value pinned here, so a value cannot change without its ruling.  Run: python tests/test_ruled_config.py
"""
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.common import pipeline_config as config   # noqa: E402

LEDGER = "/lustre/gh/main/clv15/fix_ledger.csv"
# 'BLOCK.key' -> the value its ruling set.  Change a value here only together with a new RULED ledger ID.
PINNED = {
    "HOT_BASELINE_PARAMS.min_flag_baseline_m": 32.0,
}


def _value(key):
    block, k = key.split(".", 1)
    b = getattr(config, block)
    assert k in b, f"RULED key {key}: no {k} in {block}"
    return b[k]


def test_keys_exist_and_values_are_pinned():
    assert set(config.RULED) == set(PINNED), f"RULED and PINNED differ: {set(config.RULED) ^ set(PINNED)}"
    for key in config.RULED:
        assert _value(key) == PINNED[key], f"{key} = {_value(key)!r}, ruled {PINNED[key]!r}"


def test_ruling_ids():
    for key, rid in config.RULED.items():
        assert re.fullmatch(r"[A-Z0-9][A-Z0-9-]+[A-Z0-9]", rid), f"{key}: {rid!r} is not a ledger ID"
    if os.path.exists(LEDGER):
        with open(LEDGER, newline="", encoding="utf-8") as f:
            ids = {r["fix_id"] for r in csv.DictReader(f)}
        missing = {k: v for k, v in config.RULED.items() if v not in ids}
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
