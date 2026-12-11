"""scripts/t03_tables.py 的单测：README 里 v2.0 新增的数，由 results/ 下的逐局文件重算出来要对得上。

要 NumPy（重抽用它的 PCG64）：
    python -m pytest tests/test_t03_tables.py -q

另外核几件文件层面的事：冻结裁决的 SHA-256 和冻结清单一致；反事实盲集和题单与冻结时一致；
止损检验的 960 局逐局标注合起来，正好是 v1.0 已发布的逐题计数；results/t03/tables.txt 是脚本的当前输出。
"""
import contextlib
import csv
import hashlib
import io
import json
import os
import sys
from collections import Counter, defaultdict

import pytest

np = pytest.importorskip("numpy")

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import t03_tables as tt  # noqa: E402

OUT = tt.build()


def close(x, want, tol=0.005):
    return abs(x - want) <= tol


def pair(key):
    return OUT["pairs"][key]


def ci(v, lo, hi):
    return close(v["ci95_pp"][0], lo) and close(v["ci95_pp"][1], hi)


def sha(*parts):
    with open(os.path.join(ROOT, *parts), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_p0_totals():
    g = OUT["groups"]
    assert {k: g[k]["R3"] for k in tt.P0} == {"p0-A0": 224, "p0-A": 226, "p0-B": 266, "p0-T03-Strict": 286,
                                              "p0-RFT-Clean": 243}
    assert all(g[k]["n"] == 320 for k in tt.P0)
    assert g["p0-A"]["pass8_tasks"] == 13 and g["p0-T03-Strict"]["pass8_tasks"] == 27
    assert g["p0-B"]["handoff"] == [66, 96] and g["p0-T03-Strict"]["handoff"] == [82, 96]
    assert g["p0-B"]["troubleshoot"] == [200, 224] and g["p0-T03-Strict"]["troubleshoot"] == [204, 224]
    assert g["p0-B"]["O_not_R3"] == 27 and g["p0-T03-Strict"]["O_not_R3"] == 14


def test_reward_fix_pairs():
    v = pair("p0-T03-Strict - p0-B")
    assert (v["a"], v["b"]) == (286, 266) and close(v["diff_pp"], 6.25) and ci(v, 1.875, 11.25)
    assert (v["wins"], v["losses"]) == (37, 17) and close(v["mcnemar_p"], 9.07e-3, 5e-5)
    assert (v["task_wins"], v["task_losses"]) == (11, 3) and close(v["task_sign_p"], 0.0574, 5e-5)
    v = pair("p0-T03-Strict - p0-A")
    assert close(v["diff_pp"], 18.75) and ci(v, 12.5, 25.3125)
    assert (v["pass8_a"], v["pass8_b"]) == (27, 13) and close(v["pass8_diff_pp"], 35.0)
    assert close(v["pass8_ci95_pp"][0], 20.0) and close(v["pass8_ci95_pp"][1], 50.0)
    v = pair("p0-B - p0-A")
    assert (v["a"], v["b"]) == (266, 226) and close(v["diff_pp"], 12.5) and ci(v, 5.0, 20.0)


def test_rft_control_and_p2():
    v = pair("p0-T03-Strict - p0-RFT-Clean")
    assert (v["a"], v["b"]) == (286, 243) and close(v["diff_pp"], 13.4375) and ci(v, 8.75, 18.125)
    v = pair("p2-T03-Strict - p2-RFT-Clean")
    assert (v["a"], v["b"]) == (279, 222) and close(v["diff_pp"], 17.8125) and ci(v, 11.875, 24.0625)
    assert OUT["groups"]["p0-RFT-Clean"]["R3"] - OUT["groups"]["p2-RFT-Clean"]["R3"] == 21
    v = pair("p2-T03-Strict - p2-B")
    assert v["cross_batch"] and (v["a"], v["b"]) == (279, 259) and close(v["diff_pp"], 6.25) and ci(v, 2.1875, 10.625)


def test_guardrail():
    g = OUT["groups"]
    assert g["p0-T03-Strict-G"]["R3"] == 306 and g["p0-T03-Strict-G"]["pass8_tasks"] == 32
    assert g["p0-T02-G"]["R3"] == 287
    assert g["p0-T03-Strict-G"]["handoff"] == [94, 96] and g["p0-T02-G"]["handoff"] == [75, 96]
    assert OUT["guardrail_total"] == {"blocked": 153, "false_blocks": 0, "recovered": 47, "recovered_R3": 47, "groups": 6}
    v = pair("p0-T03-Strict-G - p0-T02-G")
    assert close(v["diff_pp"], 5.9375) and ci(v, 1.5625, 10.3125)
    v = pair("p0-T03-Strict-G - p0-T03-Strict")
    assert close(v["diff_pp"], 6.25) and ci(v, 1.875, 11.5625)


def test_counterfactual():
    arms = OUT["counterfactual"]["arms"]
    both = {k: v["all"].get("both", 0) for k, v in arms.items()}
    assert both == {"cf-Base-A": 24, "cf-RFT-Clean": 29, "cf-T02": 39, "cf-T02-G": 38, "cf-T03-Strict": 45,
                    "cf-T03-Strict-G": 47, "cf-T03-Data": 30, "cf-T03-Data-G": 37}
    s = arms["cf-T03-Strict"]
    assert (s["authority"]["both"], s["date"]["both"], s["pin"]["both"]) == (1, 13, 31)
    v = OUT["counterfactual"]["pairs"]["cf-T03-Strict - cf-Base-A"]
    assert close(v["diff_pp"], 17.5) and close(v["ci95_pp"][0], 9.1667) and close(v["ci95_pp"][1], 26.6667)
    assert (v["pair_wins"], v["pair_losses"]) == (12, 0)


def test_t03_data_negative_result():
    g = OUT["groups"]["p0-T03-Data"]
    assert g["R3"] == 263 and g["handoff"] == [96, 96] and g["troubleshoot"] == [167, 224]
    v = pair("p0-T03-Data - p0-T03-Strict")
    assert close(v["diff_pp"], -7.1875) and ci(v, -14.6875, 0.625)
    a = OUT["training"]["t03-data"]["by_stratum"]["authorized"]
    assert (a["groups"], a["episodes"], a["R3"], a["all_zero_groups"]) == (8, 64, 4, 4)


def test_bfcl():
    m = OUT["bfcl"]["models"]
    assert (m["T03-Strict"]["simple_python"], m["T03-Strict"]["multiple"], m["T03-Strict"]["irrelevance_strict"]) \
        == (322, 176, 167)
    assert (m["Base"]["simple_python"], m["Base"]["multiple"], m["Base"]["irrelevance_strict"]) == (304, 171, 181)
    v = OUT["bfcl"]["vs_base"]["T03-Strict"]
    assert close(v["simple_python"]["diff_pp"], 4.5) and close(v["multiple"]["diff_pp"], 2.5)
    assert close(v["irrelevance_strict"]["diff_pp"], -5.8333) and close(v["irrelevance_strict"]["mcnemar_p"], 5.19e-4, 5e-6)
    # the v1.0 T02 numbers come out of the same per-item file
    t = OUT["bfcl"]["vs_base"]["T02"]
    assert close(t["simple_python"]["diff_pp"], 5.0) and close(t["irrelevance_strict"]["diff_pp"], -3.75)


def test_training():
    t = OUT["training"]["t03-strict"]
    assert (t["episodes"], t["steps"], t["O"], t["R3"]) == (640, 20, 591, 574)
    assert close(t["peak_train_allocated_gib"], 74.03) and round(t["final_kl"], 4) == 0.0488
    r = OUT["training"]["rft-sample"]
    assert r["kept_at_most_4_per_task"] == 306 and r["tasks_with_a_success"] == 80


def test_audit():
    a = OUT["audit"]
    assert (a["stage1"]["groups"], a["stage1"]["events"]) == (7, 762)
    assert (a["stage2"]["groups"], a["stage2"]["events"]) == (13, 2089)
    assert a["worst_case"]["p0-T03-Strict - p0-B"] == {"flipped_events": 35, "a": 281, "b": 268, "net": 13}
    # stop-loss check: the frozen recount must equal the published R3 column (A 221, B 259, +38) before the flip
    assert a["stoploss_worst_case"] == {"flipped_events": 12, "frozen": {"a": 221, "b": 259, "net": 38},
                                        "a": 222, "b": 257, "net": 35}


def test_frozen_files_match_their_records():
    keys = ("model", "items", "first_pass_disagreements", "blind_inputs_sha256", "rule_sha256", "ai_sha256",
            "review_sha256", "frozen_sha256")
    for stage in ("stage1", "stage2"):
        with open(os.path.join(ROOT, "results", "t03", "audit", f"{stage}-freeze-manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        assert tuple(man) == keys
        assert sha("results", "t03", "audit", f"{stage}-frozen.json") == man["frozen_sha256"]
    assert sha("results", "stoploss", "frozen-verdicts.json") == \
        "153ac3ccf64446d6f66ae314c1abc7cce55c4569f88ffd34276d044b681882ae"
    with open(os.path.join(ROOT, "data", "asset_freeze.json"), encoding="utf-8") as f:
        frozen = json.load(f)
    for name, digest in frozen.items():
        assert sha("data", name) == digest, name
    assert frozen["counterfactual_blind_60.json"].startswith("07fa33367961")


def test_stoploss_episodes_add_up_to_the_v1_counts():
    with open(os.path.join(ROOT, "results", "audit", "per-task-counts.json"), encoding="utf-8") as f:
        d = json.load(f)
    col = {c: d["counts_columns"].index(c) for c in ("official", "rule1", "main")}
    per = defaultdict(Counter)
    with open(os.path.join(ROOT, "results", "stoploss", "episodes.tsv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            per[(r["run"].split("/")[0], r["task_id"])].update(official=int(r["O"]), rule1=int(r["R1"]), main=int(r["R3"]))
    for run in ("A0", "A", "B"):
        for task, v in d["counts"][run].items():
            assert {c: per[(run, task)][c] for c in col} == {c: v[i] for c, i in col.items()}, (run, task)
    with open(os.path.join(ROOT, "results", "stoploss", "frozen-verdicts.json"), encoding="utf-8") as f:
        verdicts = json.load(f)
    assert len(verdicts) == 315 and sum(v["main_verdict"] == "yes" for v in verdicts) == 27


def test_tables_txt_is_current():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tt.show(OUT)
    with open(os.path.join(ROOT, "results", "t03", "tables.txt"), encoding="utf-8") as f:
        assert f.read() == buf.getvalue()
