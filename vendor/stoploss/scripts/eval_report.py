#!/usr/bin/env python
"""评测报告。读一次或两次运行，用 scripts/evalstats.py 算数，按协议打印。

    python scripts/eval_report.py RUN                # 一次运行
    python scripts/eval_report.py RUN_A RUN_B        # 两次运行逐题配对，报 B 减 A
                                                     # 配对前先核对两次的协议、采样、每题次数、步数上限、
                                                     # 报错上限，有一样不同就停下，什么都不打印。种子不同只提一句
    --boot 20000   改重抽次数，默认 10000
    --seed 1       改重抽用的随机种子，默认 0
    --save-groups logs/x-groups.json    只读一次运行时可用：把全错、有成有败、全对三组题号
                                        和每题的 (次数, 成功次数) 存成 JSON，划分训练清单时用
    --allow-incomplete                  局数不齐也出报告，开头标 ⚠；默认停下。不能和 --save-groups 一起用

RUN 是 results.json 的路径，或者它所在的目录。不用显卡，2 GiB 内存够用。
每道题都该有 num_trials 局。跑到一半停了、没续跑，缺的局不在 results.json 里，只数已有的局，
缺局的题就从分母里悄悄少了，所以局数不齐默认不出报告。

分工：这个脚本只管读和打印。数怎么算，全在 scripts/evalstats.py：成功怎么判、
infrastructure_error 怎么算、pass^k、区间、配对。
"""

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from load_results import (  # noqa: E402
    ENDINGS, NO_CALL_ENDINGS, NO_NOTES, RUNS_SUFFIX, SELF_STOP_ENDINGS, load_run, pad, protocol_summary, steps_label,
)

try:
    import evalstats as st  # noqa: E402
except ImportError as e:
    sys.exit(f"找不到 scripts/evalstats.py，或者它 import 出错：{e}")


def fmt(x):
    return f"{x:.3f}"


def per_task_rate(counts):
    """每道题的成功率 c/n：配对、区间都以「题」为单位。"""
    return {t: c / n for t, (n, c) in counts.items()}


def succeeded(e):
    """这一局算不算成功：交给 evalstats.py 的 success_counts 判，成功的规矩只写在那一处。"""
    return st.success_counts([e])[e["task_id"]][1] == 1


def comparable_fields(info):
    """配对前两次运行要一样的五项。协议那句去掉「这个目录跑过几次」那一截：续跑过的和没续跑的照样能比。"""
    return {
        "协议": protocol_summary(info).split(RUNS_SUFFIX)[0],
        "采样": info.get("llm_args"),
        "每题次数": info.get("num_trials"),
        "步数上限": info.get("max_steps"),
        "报错上限": info.get("max_errors"),
    }


def check_comparable(a_info, b_info, expected_differences=None):
    """两次运行的五项有一样不同，或者有一次看不出协议，就停下。

    配对比较量的是「换了模型，成功率变了多少」。要是协议、采样参数、每题次数或两种上限也变了，
    差里就混进了别的东西，所以不出数。种子不同不停：种子只定这一次抽到哪些随机数，
    同样的设置换个种子是另一次抽样，照样能比，打印一句提醒。
    """
    fa, fb = comparable_fields(a_info), comparable_fields(b_info)
    for label, f in (("A", fa), ("B", fb)):
        if f["协议"].startswith((NO_NOTES, "⚠")):
            sys.exit(f"停下：{label} 的协议看不出，或者和协议不符：{f['协议']}\n配对前两次都要是照协议跑的。")
    if expected_differences is not None:
        labels = {"llm_args": "采样", "protocol": "协议", "num_trials": "每题次数",
                  "max_steps": "步数上限", "max_errors": "报错上限"}
        for field in ("agent", "llm", "api_base", "seed", "task_order", "git_commit"):
            labels[field] = field
            fa[field], fb[field] = a_info.get(field), b_info.get(field)
        if not isinstance(expected_differences, dict) or set(expected_differences) - labels.keys():
            raise SystemExit("比较白名单含有未知字段")
        for field, values in expected_differences.items():
            k = labels[field]
            if fa[k] == fb[k] or values != {"from": fa[k], "to": fb[k]}:
                raise SystemExit(f"实际差异与已登记的 {field} 取值不符")
            print(f"已登记差异 {field}  {fa[k]!r} → {fb[k]!r}")
            del fa[k], fb[k]
    diff = [k for k in fa if fa[k] != fb[k]]
    if diff:
        lines = [f"  {k}：A {fa[k]!r}；B {fb[k]!r}" for k in diff]
        sys.exit("停下：两次运行这几项不一样，配对比较的差里会混进它们：\n" + "\n".join(lines)
                 + f"\nA {a_info['path']}\nB {b_info['path']}")
    if a_info.get("seed") != b_info.get("seed"):
        print(f"提醒：两次的种子不同，A {a_info.get('seed')}，B {b_info.get('seed')}。照样能比，是两次各自的抽样。")
        print()


def check_complete(info, episodes, args):
    """核对局数：results.json 里列的每道题，都该有 num_trials 局。

    跑到一半停了、没续跑，缺的局不在 results.json 里。只数已有的局，一局都没跑完的题就从分母里
    悄悄消失了，成功率算的是另一批题。所以默认停下；加 --allow-incomplete 才照已有的局出报告，
    并在开头标 ⚠。返回一句说明，局数齐全时返回 None。
    """
    want = info["num_trials"]
    order = info["task_order"]
    have = Counter(e["task_id"] for e in episodes)
    listed = set(order)
    short = [t for t in order if have.get(t, 0) < (want or 0)]
    empty = [t for t in short if not have.get(t)]
    over = sorted(t for t in have if t not in listed or (want and have[t] > want))
    if not isinstance(want, int) or want < 1:
        problem = f"results.json 没记每题几次（num_trials={want!r}），核对不了局数"
    elif short or over:
        parts = []
        if short:
            parts.append(f"缺局的题 {len(short)} 道（其中一局都没有的 {len(empty)} 道），例如 {short[:2]}")
        if over:
            parts.append(f"局数多出来、或不在题目清单里的题 {len(over)} 道，例如 {over[:2]}")
        problem = (f"局数不齐：{len(order)} 道题 × 每题 {want} 次 = {len(order) * want} 局，实有 {len(episodes)} 局。"
                   + "；".join(parts))
    else:
        return None
    if not args.allow_incomplete:
        sys.exit(f"{problem}。\n跑到一半停了，就重跑同一条命令，问要不要续跑时答 y，补齐再出报告；"
                 "只想先看已有的局，加 --allow-incomplete。")
    if args.save_groups:
        sys.exit(f"{problem}。--save-groups 存的分组要拿去选题，局数不齐时不存。")
    return problem


def report_one(info, episodes, args):
    incomplete = check_complete(info, episodes, args)
    if not episodes:
        sys.exit(f"{info['path']} 里一局都没有，出不了报告")
    counts = st.success_counts(episodes)
    n_values = sorted({n for n, _ in counts.values()})
    n_min = n_values[0]
    rates = per_task_rate(counts)
    mean, lo, hi = st.bootstrap_mean_ci(list(rates.values()), n_boot=args.boot, seed=args.seed)
    curve = st.pass_k_curve(counts, list(range(1, n_min + 1)))
    groups = st.task_groups(counts)
    infra = sum(1 for e in episodes if e["termination"] == "infrastructure_error")

    print("== 运行 ==")
    print(f"结果    {info['path']}")
    print(f"协议    {protocol_summary(info)}")
    print(f"采样    {info['llm_args']}；种子 {info['seed']}")
    trials = "、".join(str(n) for n in n_values)
    print(f"规模    {len(counts)} 道题 × 每题 {trials} 次 = {len(episodes)} 局；"
          f"{steps_label(info['max_steps'])}，报错上限 {info['max_errors']}")
    # tau2 记的 git_commit 是跑的时候所在目录那个仓的 HEAD，不是 tau2 自己的版本
    print(f"提交    {(info['git_commit'] or '未记录')[:12]}（跑的时候所在目录那个仓的 HEAD，不含没提交的改动；"
          "在项目仓里跑，就是项目仓的提交）")
    if incomplete:
        print(f"⚠ {incomplete}。下面只按已有的局算：一局都没有的题不在分母里，各题次数也不一样")
    if len(n_values) > 1:
        print(f"⚠ 各题次数不一样：{n_values}。pass^k 只算到 k={n_min}")

    print()
    print("== 成功率 ==")
    print(f"pass^1  {fmt(mean)}    95% 区间 [{fmt(lo)}, {fmt(hi)}]（按题重抽 {args.boot} 次，种子 {args.seed}）")
    print(f"基础设施故障 {infra} 局，按 evalstats 的规矩计入（协议：算失败，单列）")

    print()
    print("== pass^k ==")
    ks = sorted(curve)
    print("k      " + "".join(f"{k:>7}" for k in ks))
    print("pass^k " + "".join(f"{curve[k]:>7.3f}" for k in ks))

    print()
    print("== 每道题成功几次 ==")
    hist = Counter(c for n, c in counts.values() if n == n_min)
    print("成功次数 " + "".join(f"{c:>5}" for c in range(n_min + 1)))
    print("题数     " + "".join(f"{hist.get(c, 0):>5}" for c in range(n_min + 1)))
    n_tasks = len(counts)
    print(f"全错 {len(groups['all_fail'])} 道 · 有成有败 {len(groups['mixed'])} 道"
          f"（{len(groups['mixed']) / n_tasks:.0%}）· 全对 {len(groups['all_pass'])} 道")

    print()
    print("== 收尾方式 ==")
    by_end = Counter(e["ending"] for e in episodes)
    won = Counter(e["ending"] for e in episodes if succeeded(e))
    print(f"{pad('', 16)}{pad('局数', 8)}{pad('占比', 9)}其中得 1")
    keys = [k for k in ENDINGS if by_end.get(k)] + [k for k in by_end if k not in ENDINGS]
    for k in keys:
        share = f"{by_end[k] / len(episodes):.1%}"
        print(f"{pad(ENDINGS.get(k, k), 16)}{pad(by_end[k], 8)}{pad(share, 9)}{won.get(k, 0)}")
    no_call = sum(by_end.get(k, 0) for k in NO_CALL_ENDINGS)
    if no_call:
        # 「过早收」只说模型自己停的那两种。写满长度、调用写坏，模型没打算停，单数，不并进去
        stopped = sum(by_end.get(k, 0) for k in SELF_STOP_ENDINGS)
        fixed = sum(won.get(k, 0) for k in SELF_STOP_ENDINGS)
        cut_off = no_call - stopped
        cut_won = sum(won.get(k, 0) for k in NO_CALL_ENDINGS if k not in SELF_STOP_ENDINGS)
        print(f"没写调用就收尾的 {no_call} 局，分两种：")
        print(f"  模型自己停了（只写文字、空回复）{stopped} 局：修好之后才收的 {fixed} 局，过早收的 {stopped - fixed} 局")
        print(f"  这一轮没写成调用（调用写坏、写满长度）{cut_off} 局：模型没打算停，整局跟着结束；其中得 1 的 {cut_won} 局")
    cut = sum(1 for e in episodes if e["length_cut"])
    print(f"至少一轮写满 max_tokens 的局：{cut}（最后一轮也算，写满长度收尾的局都在里面）")
    if args.save_groups:
        out = {
            "run": info["path"],
            "protocol": protocol_summary(info),
            "llm_args": info["llm_args"],
            "groups": groups,
            "counts": {t: [n, c] for t, (n, c) in counts.items()},
        }
        with open(args.save_groups, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"三组题号已存：{args.save_groups}")
    return counts


def report_pair(a_info, a_eps, b_info, b_eps, args):
    a_counts = st.success_counts(a_eps)
    b_counts = st.success_counts(b_eps)
    only_a = sorted(set(a_counts) - set(b_counts))
    only_b = sorted(set(b_counts) - set(a_counts))
    print("== 配对比较：B 减 A ==")
    print(f"A  {a_info['path']}")
    print(f"   协议 {protocol_summary(a_info)}；采样 {a_info['llm_args']}")
    print(f"B  {b_info['path']}")
    print(f"   协议 {protocol_summary(b_info)}；采样 {b_info['llm_args']}")
    if only_a or only_b:
        sys.exit(f"两次运行的题不一样：只在 A 的 {len(only_a)} 道，只在 B 的 {len(only_b)} 道。配对必须是同一批题。")
    a_rate, b_rate = per_task_rate(a_counts), per_task_rate(b_counts)
    diff, lo, hi = st.paired_bootstrap_diff_ci(a_rate, b_rate, n_boot=args.boot, seed=args.seed)
    better = sum(1 for t in a_rate if b_rate[t] > a_rate[t])
    worse = sum(1 for t in a_rate if b_rate[t] < a_rate[t])
    same = len(a_rate) - better - worse
    print(f"题数    {len(a_rate)}")
    print(f"pass^1  A {fmt(sum(a_rate.values()) / len(a_rate))}    B {fmt(sum(b_rate.values()) / len(b_rate))}")
    print(f"差      {diff:+.3f}    95% 区间 [{lo:+.3f}, {hi:+.3f}]（按题配对重抽 {args.boot} 次，种子 {args.seed}）")
    print(f"逐题    B 高 {better} 道 · A 高 {worse} 道 · 持平 {same} 道")
    if lo > 0:
        print("区间下界大于 0：B 比 A 高，这批题上分辨得出来")
    elif hi < 0:
        print("区间上界小于 0：B 比 A 低，这批题上分辨得出来")
    else:
        print("区间跨过 0：这批题、这些次数，分辨不出 B 和 A 谁高")


def main():
    p = argparse.ArgumentParser(description="评测报告", add_help=True)
    p.add_argument("runs", nargs="+", help="一个或两个运行：results.json 或它所在的目录")
    p.add_argument("--boot", type=int, default=10000, help="重抽次数，默认 10000")
    p.add_argument("--seed", type=int, default=0, help="重抽用的随机种子，默认 0")
    p.add_argument("--expected-differences", help='JSON 文件，每项写明字段的 from、to 精确取值')
    p.add_argument("--save-groups", help="只读一次运行时可用：三组题号存成 JSON 的路径")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="局数不齐时也出报告，只按已有的局算；默认停下")
    args = p.parse_args()
    if len(args.runs) > 2:
        p.error("最多两个运行")
    if args.save_groups and len(args.runs) != 1:
        p.error("--save-groups 只在读一次运行时用")
    loaded = [load_run(r) for r in args.runs]
    if len(loaded) == 2:
        expected = None
        if args.expected_differences:
            with open(args.expected_differences, encoding="utf-8") as f:
                expected = json.load(f)
        check_comparable(loaded[0][0], loaded[1][0], expected)
    elif args.expected_differences:
        p.error("--expected-differences 需要两份运行")
    for i, (info, eps) in enumerate(loaded):
        if len(loaded) == 2:
            print(f"######## {'AB'[i]} ########")
        report_one(info, eps, args)
        print()
    if len(loaded) == 2:
        report_pair(*loaded[0], *loaded[1], args)


if __name__ == "__main__":
    main()
