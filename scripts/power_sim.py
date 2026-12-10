#!/usr/bin/env python
"""训练真让成功率涨了几个点时，配对区间的下界有多大把握 >0。

用来定达标线：门槛要在看到训练结果之前定死，又不能定得连真有效的训练都过不了。

一轮模拟这样走：
  1. 每道题一个训练前的真成功率 p。成功率按 (c + 0.5) / (n + 1) 算，c 是 n 次里成功几次。
     留出集跑过以后：--holdout 给那份分组，每题用自己的实测，题就是那 100 道。
     留出集还没跑时：--holdout-spec 给规格，如 100x4，即 100 道 × 每题 4 次。按留出集的类别配比
             （清单冻结过就照 data/splits/manifest.json，没冻结照 HOLDOUT_MIX 的 mms 60、mobile 34、
             service 6；道数不是 100 就按比例缩放），每道从 --base 分组里
             同类的题随机抽一个 p 来充当。定留出集规格时的规格表和留出集曲线，都是这样算的。
     测试集：测试题训练前没跑过、也不许跑，所以按测试集的类别配比（mms 16、mobile 9、service 15），
             每道从 --base 分组里同类的题随机抽一个 p 来充当。
     抽来的 p 每轮重抽。
  2. 训练后的成功率 q：把 p 换到 logit 上，往上推 delta，再换回来。两种推法：
     均匀  每道题都推 delta；
     一半  随机一半的题推，另一半不动。真实情况多半在两者之间。
     delta 用二分法定，让所有题平均涨的点数，正好等于表头那个数。
  3. 训练前后各按 n 次抛硬币，得每题的成功次数，算配对差的 95% 区间下界：
     平均差 − 1.96 × 标准差 / sqrt(题数)，即正态近似。--check-bootstrap 另用
     evalstats.paired_bootstrap_diff_ci 抽查一处。
  重复很多轮，下界 >0 的比例就是「把握」。

每张表都从 --seed 重新起随机数，互不影响：加不加别的表，测试集那张都一样。
这是粗估：真实的涨法未知，p 也是估出来的。看量级，不看小数点。

用法，在仓库根目录：
    python scripts/power_sim.py --base logs/probe-train74-groups.json --holdout logs/holdout-base-groups.json
    python scripts/power_sim.py --base logs/probe-train74-groups.json --reps 1500 \\
        --holdout-spec 40x4 40x8 80x4 60x8 100x4 100x8 200x4       # 规格表
    python scripts/power_sim.py --base logs/probe-train74-groups.json --holdout-spec 100x4   # 留出集曲线
"""

import argparse
import json
import math
import os
import random
import sys

CATS = ("mms_issue", "mobile_data_issue", "service_issue")
SHORT = {"mms_issue": "mms", "mobile_data_issue": "mobile", "service_issue": "service"}
TEST_MIX = {"mms_issue": 16, "mobile_data_issue": 9, "service_issue": 15}  # 官方测试集 40 道各类几道，照 tau2 的 split_tasks.json 数的
HOLDOUT_MIX = {"mms_issue": 60, "mobile_data_issue": 34, "service_issue": 6}  # 留出集 100 道；冻结以后照 manifest.json
TARGETS = (3, 5, 7, 9, 11, 13)  # 真实平均提升，单位：点（百分点）
Z = 1.96


def sig(x):
    return 1 / (1 + math.exp(-x))


def logit(p):
    return math.log(p / (1 - p))


def smoothed(n, c):
    """(c + 0.5) / (n + 1)：8 次全对记 0.94，不记 1，不然 logit 是无穷大，推不动。"""
    return (c + 0.5) / (n + 1)


def holdout_mix():
    """留出集各类几道：清单冻结过，照 data/splits/manifest.json 记下的；还没冻结，照 HOLDOUT_MIX。
    返回 (各类道数, 照哪里定的那半句话)，后者打在表头的括号里。"""
    path = os.path.join("data", "splits", "manifest.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)["holdout_counts"], f"照 {path}"
    return HOLDOUT_MIX, "照 HOLDOUT_MIX 的默认值，清单还没冻结"


def load_counts(path):
    with open(path, encoding="utf-8") as f:
        return {t: tuple(v) for t, v in json.load(f)["counts"].items()}


def mean_gain(ps, delta):
    """这些题的 logit 都推 delta，平均涨多少（小数）。"""
    return sum(sig(logit(p) + delta) - p for p in ps) / len(ps)


def solve_delta(gain, target):
    """二分法找 delta，让 gain(delta) 等于 target。推到头也涨不了那么多，返回 None。"""
    if gain(30.0) < target:
        return None
    lo, hi = 0.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gain(mid) < target else (lo, mid)
    return (lo + hi) / 2


def binom(rng, n, p):
    if hasattr(rng, "binomialvariate"):  # Python 3.12 起才有，快很多
        return rng.binomialvariate(n, p)
    return sum(rng.random() < p for _ in range(n))


def lower_bound(diffs):
    """正态近似的 95% 下界，和区间的半宽。"""
    m = sum(diffs) / len(diffs)
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (len(diffs) - 1))
    half_width = Z * sd / math.sqrt(len(diffs))
    return m - half_width, half_width


def one_round(rng, ps, n, delta, half):
    """训练前后各跑一遍，返回两列逐题成功率。"""
    before, after = [], []
    for p in ps:
        q = sig(logit(p) + delta) if (not half or rng.random() < 0.5) else p
        before.append(binom(rng, n, p) / n)
        after.append(binom(rng, n, q) / n)
    return before, after


def power(draw_ps, delta, n, half, reps, rng):
    """reps 轮里下界 >0 的比例；顺带记区间半宽的平均，即观测差要超过多少，下界才 >0。"""
    hit, width = 0, 0.0
    for _ in range(reps):
        before, after = one_round(rng, draw_ps(rng), n, delta, half)
        lb, half_width = lower_bound([b - a for a, b in zip(before, after)])
        hit += lb > 0
        width += half_width
    return hit / reps, width / reps


def eighty(powers):
    """在表里线性插值，找把握到 80% 的点数。"""
    pts = [(t, w) for t, w in zip(TARGETS, powers) if w is not None]
    for (t0, w0), (t1, w1) in zip(pts, pts[1:]):
        if w0 < 0.8 <= w1:
            return t0 + (0.8 - w0) / (w1 - w0) * (t1 - t0)
    return None


def table(title, gain, draw_ps, n, reps, rng):
    print(title)
    print(f"  {'真实平均提升（点）':14s}" + "".join(f"{'+' + str(t):>7s}" for t in TARGETS))
    widths = []
    for half, name in ((False, "均匀：每题都推"), (True, "一半：一半题推")):
        row, ws = "", []
        for t in TARGETS:
            # 一半的题不动，要平均涨 t 点，推的那一半就得涨 2t 点
            delta = solve_delta(gain, (2 if half else 1) * t / 100)
            if delta is None:
                row, ws = row + f"{'—':>7s}", ws + [None]
                continue
            w, width = power(draw_ps, delta, n, half, reps, rng)
            row, ws = row + f"{w:7.0%}", ws + [w]
            widths.append(width)
        e = eighty(ws)
        print(f"  {name:12s}{row}    八成把握约在 {'+%.1f 点' % e if e else '表外'}")
    print(f"  下界要 >0，观测到的平均差大约得超过 {100 * sum(widths) / len(widths):.1f} 点")


def scale_mix(mix, size):
    """按配比把 size 道分到各类：先取比例的整数部分，差的几道给小数部分最大的类。"""
    total = sum(mix.values())
    exact = {cat: k * size / total for cat, k in mix.items()}
    out = {cat: int(x) for cat, x in exact.items()}
    for cat in sorted(mix, key=lambda c: out[c] - exact[c])[: size - sum(out.values())]:
        out[cat] += 1
    return out


def mix_text(mix):
    return "、".join(f"{SHORT[cat]} {k}" for cat, k in mix.items())


def mix_sampler(pool, mix):
    """按类别配比 mix，每轮从 pool 里同类的题抽 p。返回 (平均涨幅函数, 抽题函数)。

    p 每轮重抽，所以平均涨幅按「抽到哪些题」求期望：各类的平均涨幅按配比加权。
    """
    total = sum(mix.values())

    def gain(d):
        return sum(k / total * mean_gain(pool[cat], d) for cat, k in mix.items())

    def draw(r):
        return [r.choice(pool[cat]) for cat, k in mix.items() for _ in range(k)]

    return gain, draw


def parse_spec(text):
    """把 100x4 读成 (100, 4)：100 道 × 每题 4 次。"""
    size, sep, n = text.lower().partition("x")
    if not (sep and size.isdigit() and n.isdigit() and int(size) >= 2 and int(n) >= 1):
        raise argparse.ArgumentTypeError(f"要写成 道数x次数，如 100x4，收到的是 {text!r}")
    return int(size), int(n)


def check_bootstrap(ps, n, delta, reps):
    """同一批模拟，下界分别用正态近似和 evalstats 的 paired_bootstrap_diff_ci 算，比两边的把握。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import evalstats

    rng = random.Random(2)
    hit_norm = hit_boot = 0
    for i in range(reps):
        before, after = one_round(rng, ps, n, delta, False)
        a = {str(k): v for k, v in enumerate(before)}
        b = {str(k): v for k, v in enumerate(after)}
        hit_norm += lower_bound([y - x for x, y in zip(before, after)])[0] > 0
        hit_boot += evalstats.paired_bootstrap_diff_ci(a, b, n_boot=1000, seed=i)[1] > 0
    return hit_norm / reps, hit_boot / reps


def main():
    ap = argparse.ArgumentParser(description="达标线的把握有多大")
    ap.add_argument("--base", nargs="+", required=True, help="训练前的分组 JSON；测试集按类别从这里抽成功率")
    ap.add_argument("--holdout", help="留出集跑过以后：基线的分组 JSON，每题用实测")
    ap.add_argument("--holdout-n", type=int, help="配 --holdout：每题跑几次，默认照分组里的；想看加到 8 次会怎样就改")
    ap.add_argument("--holdout-spec", nargs="+", type=parse_spec, metavar="道数x次数",
                    help="留出集还没跑时：按留出集配比从 --base 抽成功率，如 100x4；可写几个，各出一张表")
    ap.add_argument("--test-n", type=int, default=8, help="测试集每题跑几次，默认 8，终评就这样跑")
    ap.add_argument("--reps", type=int, default=2000, help="每一格模拟几轮，默认 2000")
    ap.add_argument("--seed", type=int, default=0, help="每张表都从这个种子起算，默认 0")
    ap.add_argument("--check-bootstrap", action="store_true", help="另用 bootstrap 抽查一处，多花几秒")
    args = ap.parse_args()

    pool = {cat: [] for cat in CATS}
    for path in args.base:
        for t, (n, c) in load_counts(path).items():
            pool[t[1:t.index("]")]].append(smoothed(n, c))
    missing = [cat for cat in CATS if not pool[cat]]
    if missing:
        raise SystemExit(f"--base 里没有这几类的题：{missing}，测试集抽不了")
    print("测试集每题的基线从这些题里抽：" + "，".join(
        f"{cat} {len(v)} 道、平均 {sum(v) / len(v):.3f}" for cat, v in pool.items()))

    hold_n = None
    if args.holdout:
        counts = load_counts(args.holdout)
        hold_n = args.holdout_n or max(n for n, _ in counts.values())
        hold_ps = [smoothed(n, c) for n, c in counts.values()]
        rate = sum(c / n for n, c in counts.values()) / len(counts)
        table(f"\n留出集：{len(hold_ps)} 道 × 每题 {hold_n} 次；实测基线 pass^1 {rate:.3f}（{args.holdout}）",
              lambda d: mean_gain(hold_ps, d), lambda r: hold_ps, hold_n, args.reps, random.Random(args.seed))

    if args.holdout_spec:
        base_mix, mix_from = holdout_mix()
    for size, n in args.holdout_spec or []:
        mix = scale_mix(base_mix, size)
        gain, draw = mix_sampler(pool, mix)
        table(f"\n留出集（还没跑，从 --base 按类别抽）：{size} 道 × 每题 {n} 次，配比 {mix_text(mix)}（{mix_from}）",
              gain, draw, n, args.reps, random.Random(args.seed))

    test_gain, draw_test = mix_sampler(pool, TEST_MIX)
    table(f"\n测试集：40 道 × 每题 {args.test_n} 次，配比 {mix_text(TEST_MIX)}",
          test_gain, draw_test, args.test_n, args.reps, random.Random(args.seed))
    print("\n「均匀」「一半」是两种假设的涨法，真实的多半在中间。看量级，不看个位。")

    if args.check_bootstrap:
        print("\nbootstrap 抽查：真实平均提升 +7 点、均匀推，各 200 轮，每轮重抽 1,000 次")
        cases = [("测试集", draw_test(random.Random(1)), args.test_n)]
        if args.holdout:
            cases.append(("留出集", hold_ps, hold_n))
        for name, ps, n in cases:
            # 这一处的题固定是同一批，delta 按这批题自己定，让它们平均正好涨 7 个点
            delta = solve_delta(lambda d, ps=ps: mean_gain(ps, d), 0.07)
            w_norm, w_boot = check_bootstrap(ps, n, delta, 200)
            print(f"  {name}：正态近似 {w_norm:.0%}，bootstrap {w_boot:.0%}")


if __name__ == "__main__":
    main()
