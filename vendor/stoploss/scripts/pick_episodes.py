#!/usr/bin/env python
"""按固定的种子抽局，抽出的序号交给 show_run.py --task 逐局读。不用显卡，只用标准库。
    python scripts/pick_episodes.py RUN --won --n 20     # 得 1 分的局里随机抽 20 局
    python scripts/pick_episodes.py RUN --lost           # 列出全部败局，不抽
    --seed 0       抽局用的随机种子，默认 0。读之前定好，抽完不换：换种子重抽，就成了挑着看
    --tasks FILE   只看这份清单上的题，比如 logs/allfail5-task-ids.txt
RUN 是 results.json 的路径，或者它所在的目录。

打印的序号和 show_run.py 总表的序号一样：两边都按清单上的题序排，同一道题再按第几次排。
成功怎么判，交给 evalstats.py 的 success_counts，和 eval_report.py 一样。
末尾打印一条现成的 show_run.py 命令。
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from load_results import ENDINGS, load_run  # noqa: E402

import evalstats as st  # noqa: E402


def won(e):
    return st.success_counts([e])[e["task_id"]][1] == 1


def pick(episodes, keep, n, seed):
    """满足 keep 的局的序号，从小到大。n 为 None 或不少于候选数时全给；否则用 seed 抽 n 个。"""
    idx = [i for i, e in enumerate(episodes) if keep(e)]
    if n is not None and n < len(idx):
        idx = random.Random(seed).sample(idx, n)
    return sorted(idx)


def main():
    p = argparse.ArgumentParser(description="按固定种子抽局")
    p.add_argument("run", help="results.json 或它所在的目录")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--won", action="store_true", help="只看得 1 分的局")
    which.add_argument("--lost", action="store_true", help="只看没得分的局")
    p.add_argument("--n", type=int, help="抽几局；不写就全列")
    p.add_argument("--seed", type=int, default=0, help="抽局用的随机种子，默认 0")
    p.add_argument("--tasks", help="只看这份题号清单上的题，一行一个题号")
    args = p.parse_args()
    if args.n is not None and args.n < 1:
        p.error("--n 至少是 1")
    info, eps = load_run(args.run)
    only = None
    if args.tasks:
        with open(args.tasks, encoding="utf-8") as f:
            only = {line.strip() for line in f if line.strip()}
        missing = only - set(info["task_order"])
        if missing:
            sys.exit(f"停下：清单上有 {len(missing)} 道题这次运行里没有")
    want = won if args.won else (lambda e: not won(e))
    keep = (lambda e: want(e) and e["task_id"] in only) if only is not None else want
    idx = pick(eps, keep, args.n, args.seed)
    pool = sum(1 for e in eps if keep(e))
    label = "得 1 分" if args.won else "没得分"
    how = f"用种子 {args.seed} 抽了 {len(idx)} 局" if len(idx) < pool else f"全列，{len(idx)} 局"
    print(f"{info['path']}：共 {len(eps)} 局，{label}的 {pool} 局，{how}")
    print("序号  题号                                                            第几次  奖励  收尾")
    for i in idx:
        e = eps[i]
        print(f"{i:>4}  {str(e['task_id'])[:62]:<62}  {e['trial']!s:>6}  {e['reward']!s:>4}  {ENDINGS.get(e['ending'], e['ending'])}")
    if idx:
        print()
        print("逐局读：python scripts/show_run.py " + args.run + " " + " ".join(f"--task {i}" for i in idx))


if __name__ == "__main__":
    main()
