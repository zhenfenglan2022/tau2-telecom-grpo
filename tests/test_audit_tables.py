"""scripts/audit_tables.py 的单测：README 里多口径表的数，由 results/audit/per-task-counts.json 重算出来要对得上。

只用标准库：
    python -m pytest tests/test_audit_tables.py -q
    python tests/test_audit_tables.py

期望值有两种来源：通过局数是逐题计数的合计；区间和评测报告（results/test/*.txt、results/rerun-20261208/*.txt）
用同一个函数、同一个种子算，所以官方口径的区间要和报告里印的一致。
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import audit_tables as at  # noqa: E402

D, COUNTS = at.load()
OUT = at.build(D, COUNTS)


def close(x, want, tol=0.005):
    return abs(x - want) <= tol


def test_totals_match_the_reports():
    passed = {g: {c: OUT["totals"][g][c]["passed"] for c in at.CALIBERS} for g in at.DISPLAY}
    assert passed["E05"] == {"official": 246, "rule1": 246, "main": 245}
    assert passed["T02-E2"] == {"official": 285, "rule1": 274, "main": 246}
    assert passed["E08"]["official"] == 250 and passed["T02-E4"]["official"] == 284
    assert passed["E06"]["official"] == 254 and passed["E07"]["official"] == 260
    assert passed["A"]["main"] == 221 and passed["B"]["main"] == 259 and passed["A0"]["main"] == 205


def test_official_intervals_equal_the_printed_reports():
    # results/test/test-base-vs-t02-report.txt：差 +0.122，95% 区间 [+0.066, +0.181]
    v = OUT["pairs"]["T02-E2 - E05"]["official"]
    assert close(v["diff_pp"], 12.1875) and close(v["ci95_pp"][0], 6.5625) and close(v["ci95_pp"][1], 18.125)
    # results/rerun-20261208/test-base-vs-t02.txt：差 +0.106，95% 区间 [+0.050, +0.166]
    v = OUT["pairs"]["T02-E4 - E08"]["official"]
    assert close(v["diff_pp"], 10.625) and close(v["ci95_pp"][0], 5.0) and close(v["ci95_pp"][1], 16.5625)


def test_stop_loss_main_comparison():
    v = OUT["pairs"]["B - A"]["main"]
    assert close(v["diff_pp"], 11.875) and close(v["ci95_pp"][0], 3.125) and close(v["ci95_pp"][1], 21.25)
    v = OUT["pairs"]["B - E05"]["main"]
    assert close(v["diff_pp"], 4.375) and v["ci95_pp"][0] < 0 < v["ci95_pp"][1]


def test_gain_on_the_original_run_vanishes_under_the_main_caliber():
    v = OUT["pairs"]["T02-E2 - E05"]["main"]
    assert close(v["diff_pp"], 0.3125) and v["ci95_pp"][0] < 0 < v["ci95_pp"][1]
    by = OUT["strata"]["T02-E2 - E05"]
    assert by["无需转人工 28 题"]["main"]["ci95_pp"][0] > 0
    assert by["需转人工 12 题"]["main"]["ci95_pp"][1] < 0


def test_strata_sizes():
    assert len(D["strata"]["standard_transfer"]) == 12 and len(D["strata"]["contract_expired"]) == 6
    assert set(D["strata"]["contract_expired"]) <= set(D["strata"]["standard_transfer"])


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} 通过")
    sys.exit(1 if failed else 0)
