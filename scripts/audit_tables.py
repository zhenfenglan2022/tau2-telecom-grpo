"""按三种口径重算测试集上的全部对照，数据只用 results/audit/per-task-counts.json。只用标准库，不用显卡。

    python scripts/audit_tables.py            # 打印全部表
    python scripts/audit_tables.py --json     # 同样的数，JSON 输出

三种口径（定义也写在 JSON 的 calibers 里）：
    official  tau2 判 1 分
    rule1     official，且没有 R1：欠费停机题上，还没成功付款就复机
    main      official，且 R1、R2、R3 都没有。R2：合同已到期的线路被复机；
              R3：转人工的交接摘要声称已经付款，实际没付（R3 的标注先盲审冻结，再解盲）

pass^1 是 320 局里通过的占比；pass^8 是 40 道题里 8 次全过的占比。
差都按题配对：40 道题有放回重抽 10,000 次，种子 0，取百分位区间，
和评测报告用的是同一个函数 scripts/evalstats.py 的 paired_bootstrap_diff_ci。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evalstats import paired_bootstrap_diff_ci  # noqa: E402

DATA = os.path.join(HERE, "..", "results", "audit", "per-task-counts.json")
CALIBERS = ("official", "rule1", "main")
DISPLAY = ("E05", "T02-E2", "E08", "T02-E4", "E06", "E07", "A0", "A", "B")
PAIRS = (
    ("T02-E2", "E05", "T02 − 底座（原评测）"),
    ("T02-E4", "E08", "T02 − 底座（12-08 复跑）"),
    ("T02-E2", "E06", "T02 − Qwen3.5-4B"),
    ("T02-E2", "E07", "T02 − Qwen3.5-9B"),
    ("B", "A", "止损 B − A（同一组解码与提醒）"),
    ("B", "E05", "止损 B − 底座历史最好设置 E05"),
    ("A", "A0", "底座：加提醒 A − 不加 A0"),
    ("A0", "E05", "底座：换解码 A0 − 原评测 E05"),
)
STRATA_PAIRS = (("T02-E2", "E05"), ("B", "A"), ("B", "E05"))


def load(path=DATA):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    n = d["trials_per_task"]
    col = {c: d["counts_columns"].index(c) for c in CALIBERS}
    counts = {g: {t: {c: v[col[c]] for c in CALIBERS} for t, v in per.items()} for g, per in d["counts"].items()}
    for g, per in counts.items():
        if list(per) != d["task_order"]:
            raise SystemExit(f"{g}：题目顺序和 task_order 不一致")
        for t, v in per.items():
            if not n >= v["official"] >= v["rule1"] >= v["main"] >= 0:
                raise SystemExit(f"{g} {t}：应有 {n} ≥ official ≥ rule1 ≥ main ≥ 0，实为 {v}")
    return d, counts


def rates(per, caliber, n, tasks, k=1):
    """题号 → 这道题的 pass^1（k=1）或 8 次全过记 1、否则记 0（k=n）。"""
    if k == 1:
        return {t: per[t][caliber] / n for t in tasks}
    return {t: 1.0 if per[t][caliber] == n else 0.0 for t in tasks}


def diff(counts, b, a, caliber, n, tasks, k=1):
    mean, lo, hi = paired_bootstrap_diff_ci(rates(counts[a], caliber, n, tasks, k), rates(counts[b], caliber, n, tasks, k),
                                            n_boot=10000, seed=0)
    return {"diff_pp": 100 * mean, "ci95_pp": [100 * lo, 100 * hi]}


def build(d, counts):
    n, order = d["trials_per_task"], d["task_order"]
    transfer = set(d["strata"]["standard_transfer"])
    strata = {
        "全部 40 题": order,
        "无需转人工 28 题": [t for t in order if t not in transfer],
        "需转人工 12 题": [t for t in order if t in transfer],
        "其中合同到期 6 题": [t for t in order if t in set(d["strata"]["contract_expired"])],
    }
    out = {"totals": {}, "pairs": {}, "strata": {}, "pass8": {}}
    for g in DISPLAY:
        out["totals"][g] = {c: {"passed": sum(v[c] for v in counts[g].values()),
                                "episodes": n * len(order),
                                "pass8_tasks": sum(1 for v in counts[g].values() if v[c] == n)} for c in CALIBERS}
    for b, a, label in PAIRS:
        out["pairs"][f"{b} - {a}"] = {"label": label, **{c: diff(counts, b, a, c, n, order) for c in CALIBERS}}
    for b, a in STRATA_PAIRS:
        out["strata"][f"{b} - {a}"] = {name: {c: diff(counts, b, a, c, n, tasks) for c in ("official", "main")}
                                       for name, tasks in strata.items()}
    for b, a in (("B", "A"), ("B", "E07"), ("T02-E2", "E05")):
        out["pass8"][f"{b} - {a}"] = {c: diff(counts, b, a, c, n, order, k=n) for c in ("official", "main")}
    return out


def fmt(x):
    return f"{x['diff_pp']:+.2f} [{x['ci95_pp'][0]:+.2f}, {x['ci95_pp'][1]:+.2f}]"


def show(d, out):
    print("== 各次运行：通过局数 / 320（pass^1）；8 次全过的题 / 40 ==")
    print(f"{'运行':8}{'模型':22}{'设置':44}" + "".join(f"{c:>22}" for c in CALIBERS))
    for g in DISPLAY:
        run = d["runs"][g]
        cells = "".join(f"{t['passed']:>5} ({t['passed'] / t['episodes']:.1%}) {t['pass8_tasks']:>3}/40".rjust(22)
                        for t in (out["totals"][g][c] for c in CALIBERS))
        print(f"{g:8}{run['model']:22}{run['setting']:44}{cells}")
    print("\n== 配对差（pass^1，百分点；95% 区间按题配对重抽）==")
    print(f"{'对照':34}" + "".join(f"{c:>28}" for c in CALIBERS))
    for key, v in out["pairs"].items():
        print(f"{v['label']:34}" + "".join(f"{fmt(v[c]):>28}" for c in CALIBERS))
    print("\n== 按题型分层（pass^1，百分点）==")
    for key, by in out["strata"].items():
        for name, v in by.items():
            print(f"{key:14}{name:16} official {fmt(v['official']):>28}   main {fmt(v['main']):>28}")
    print("\n== pass^8 的差（百分点；只有 40 道题，区间很宽，当探索看）==")
    for key, v in out["pass8"].items():
        print(f"{key:14} official {fmt(v['official']):>28}   main {fmt(v['main']):>28}")


def main(argv=None):
    p = argparse.ArgumentParser(description="按三种口径重算测试集上的全部对照")
    p.add_argument("--json", action="store_true", help="输出 JSON")
    p.add_argument("--data", default=DATA, help="per-task-counts.json 的路径")
    args = p.parse_args(argv)
    d, counts = load(args.data)
    out = build(d, counts)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        show(d, out)


if __name__ == "__main__":
    main()
