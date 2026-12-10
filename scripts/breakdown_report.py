#!/usr/bin/env python
"""把「训练前 训练后」两次运行的差拆开报。不用显卡，只用标准库。
    python scripts/breakdown_report.py RUN_A RUN_B   # A 是训练前，B 是训练后，报 B 减 A
    --boot 20000   改重抽次数，默认 10000
    --seed 1       改重抽用的随机种子，默认 0
RUN 是 results.json 的路径，或者它所在的目录。两次运行要是同一批题、同样的协议和采样，
核对的办法和 eval_report.py 配对前的一样，不一致就停下。

打印四块，拆法是评测试集之前写死的：
    1. 三类题各报：每一类一行，A、B 的成功率，差和 95% 区间。区间用 evalstats.py 的 paired_bootstrap_diff_ci，
       只在这一类的题里重抽。
    2. 三类等权平均：三类的成功率各占三分之一，不管每类几道题。区间用 evalstats.py 的
       stratified_paired_bootstrap_diff_ci，每一类里各自重抽。还没写的，这一块只打印点数。
    3. 转人工题和其余的题分开报。转人工题怎么认，见 count_transfer.py 开头。
    4. 按收尾方式拆提升：每种收尾方式里败了几局，A、B 各一列；「贡献」＝（A 败的局 − B 败的局）÷ 总局数。
       各行的贡献加起来，正好是成功率的差，因为每题局数相同时，成功率就是全部局里成的比例。
另打印每局轮数，成的局、败的局分开，A、B 各一列。两次是同一批题，可以直接比。

只列数，不判好坏。达不达标只看 eval_report.py 配对比较里总分的区间下界，这几块不改结论。
"""

import argparse
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from count_transfer import unfixable_faults  # noqa: E402
from eval_report import check_comparable  # noqa: E402
from load_results import ENDINGS, load_run, pad  # noqa: E402

import evalstats as st  # noqa: E402

CATEGORIES = ("mms_issue", "mobile_data_issue", "service_issue")


def category(task_id):
    """题号开头方括号里的类别。"""
    if not task_id or not task_id.startswith("[") or "]" not in task_id:
        raise ValueError(f"认不出的题号：{task_id!r}")
    return task_id[1:task_id.index("]")]


def per_task_rate(episodes):
    """题号 → 成功率。成功怎么判交给 evalstats.py 的 success_counts。"""
    return {t: c / n for t, (n, c) in st.success_counts(episodes).items()}


def check_complete(info, episodes):
    """清单上每道题都该有 num_trials 局，清单外不该有局。不齐就停下。"""
    want, order = info["num_trials"], info["task_order"]
    have = Counter(e["task_id"] for e in episodes)
    if not isinstance(want, int) or want < 1:
        sys.exit(f"停下：{info['path']} 没记每题几次（num_trials={want!r}）")
    wrong = [t for t in order if have.get(t, 0) != want]
    extra = [t for t in have if t not in set(order)]
    if wrong or extra:
        sys.exit(f"停下：{info['path']} 局数不齐：局数不对的 {len(wrong)} 道，清单外有局的 {len(extra)} 道。"
                 "续跑补齐再拆。")


def fmt_row(name, a, b, ci):
    diff, lo, hi = ci
    return f"{pad(name, 22)}{len(a):>4}  {sum(a.values()) / len(a):>6.3f}  {sum(b.values()) / len(b):>6.3f}  {diff:+.3f}  [{lo:+.3f}, {hi:+.3f}]"


def header():
    return f"{pad('', 22)}题数  {'A':>6}  {'B':>6}      差  95% 区间"  # 一个汉字占两格，按显示宽度对齐


def subset(rates, ids):
    return {t: rates[t] for t in ids}


def won(e):
    """这一局算不算成功：交给 evalstats.py 的 success_counts 判。"""
    return st.success_counts([e])[e["task_id"]][1] == 1


def ending_contributions(a_eps, b_eps):
    """第 4 块的数：[(收尾方式, A 败的局, B 败的局, 贡献), ...]。两次的总局数要一样。"""
    n = len(a_eps)
    if len(b_eps) != n or n == 0:
        raise ValueError(f"两次运行的局数要一样、不为 0：A {n} 局，B {len(b_eps)} 局")
    a_fail = Counter(e["ending"] for e in a_eps if not won(e))
    b_fail = Counter(e["ending"] for e in b_eps if not won(e))
    keys = [k for k in ENDINGS if a_fail.get(k) or b_fail.get(k)]
    keys += sorted(k for k in set(a_fail) | set(b_fail) if k not in ENDINGS)
    return [(k, a_fail.get(k, 0), b_fail.get(k, 0), (a_fail.get(k, 0) - b_fail.get(k, 0)) / n) for k in keys]


def main():
    p = argparse.ArgumentParser(description="把训练前后两次运行的差拆开报")
    p.add_argument("run_a", help="训练前：results.json 或它所在的目录")
    p.add_argument("run_b", help="训练后：results.json 或它所在的目录")
    p.add_argument("--boot", type=int, default=10000, help="重抽次数，默认 10000")
    p.add_argument("--seed", type=int, default=0, help="重抽用的随机种子，默认 0")
    args = p.parse_args()
    (a_info, a_eps), (b_info, b_eps) = load_run(args.run_a), load_run(args.run_b)
    for info, eps in ((a_info, a_eps), (b_info, b_eps)):
        check_complete(info, eps)
    check_comparable(a_info, b_info)
    a, b = per_task_rate(a_eps), per_task_rate(b_eps)
    if set(a) != set(b):
        sys.exit(f"停下：两次运行的题不一样，只在 A 的 {len(set(a) - set(b))} 道，只在 B 的 {len(set(b) - set(a))} 道")
    boot = {"n_boot": args.boot, "seed": args.seed}
    print(f"A  {a_info['path']}")
    print(f"B  {b_info['path']}")
    print(f"区间都是按题配对重抽 {args.boot} 次，种子 {args.seed}")

    print()
    print("== 1. 三类题各报 ==")
    by_cat = defaultdict(list)
    for t in a:
        by_cat[category(t)].append(t)
    unknown = sorted(set(by_cat) - set(CATEGORIES))
    if unknown:
        sys.exit(f"停下：有认不出的类别 {unknown}")
    cats = [c for c in CATEGORIES if by_cat.get(c)]
    print(header())
    for c in cats:
        ids = by_cat[c]
        ci = st.paired_bootstrap_diff_ci(subset(a, ids), subset(b, ids), **boot)
        print(fmt_row(c, subset(a, ids), subset(b, ids), ci))

    print()
    print(f"== 2. {len(cats)} 类等权平均 ==")
    a_eq = sum(sum(a[t] for t in by_cat[c]) / len(by_cat[c]) for c in cats) / len(cats)
    b_eq = sum(sum(b[t] for t in by_cat[c]) / len(by_cat[c]) for c in cats) / len(cats)
    print(f"A {a_eq:.3f}    B {b_eq:.3f}    差 {b_eq - a_eq:+.3f}")
    fn = getattr(st, "stratified_paired_bootstrap_diff_ci", None)
    if fn is None:
        print("区间：evalstats.py 里还没有 stratified_paired_bootstrap_diff_ci，这一块先只有点数")
    else:
        strata = {t: category(t) for t in a}
        diff, lo, hi = fn(a, b, strata, **boot)
        print(f"按类分层重抽：差 {diff:+.3f}    95% 区间 [{lo:+.3f}, {hi:+.3f}]")
        if abs(diff - (b_eq - a_eq)) > 1e-9:
            print(f"⚠ 函数给的点数 {diff:+.6f} 和这里算的 {b_eq - a_eq:+.6f} 不一样，先查函数")

    print()
    print("== 3. 转人工题和其余的题 ==")
    tr = [t for t in a if unfixable_faults(t)]
    rest = [t for t in a if not unfixable_faults(t)]
    print(header())
    for name, ids in (("转人工题", tr), ("其余的题", rest)):
        if ids:
            print(fmt_row(name, subset(a, ids), subset(b, ids),
                          st.paired_bootstrap_diff_ci(subset(a, ids), subset(b, ids), **boot)))
        else:
            print(f"{pad(name, 22)}   0")

    print()
    print("== 4. 按收尾方式拆提升 ==")
    n = len(a_eps)
    try:
        rows = ending_contributions(a_eps, b_eps)
    except ValueError as e:
        sys.exit(f"停下：{e}")
    print(f"{pad('收尾方式', 16)}{pad('A 败的局', 10)}{pad('B 败的局', 10)}贡献")
    for k, fa, fb, share in rows:
        print(f"{pad(ENDINGS.get(k, k), 16)}{pad(fa, 10)}{pad(fb, 10)}{share:+.3f}")
    a_rate = sum(won(e) for e in a_eps) / n
    b_rate = sum(won(e) for e in b_eps) / n
    print(f"{pad('合计', 16)}{pad(sum(r[1] for r in rows), 10)}{pad(sum(r[2] for r in rows), 10)}"
          f"{sum(r[3] for r in rows):+.3f}（成功率的差 {b_rate - a_rate:+.3f}，总局数 {n}）")

    print()
    print("== 每局轮数 ==")
    print(f"{pad('', 10)}{pad('A', 16)}B")
    for name, keep in (("全部", lambda e: True), ("成的局", won), ("败的局", lambda e: not won(e))):
        cells = []
        for eps in (a_eps, b_eps):
            sel = [e["turns"] for e in eps if keep(e)]
            cells.append(f"{sum(sel) / len(sel):.1f}（{len(sel)} 局）" if sel else "—")
        print(f"{pad(name, 10)}{pad(cells[0], 16)}{cells[1]}")


if __name__ == "__main__":
    main()
