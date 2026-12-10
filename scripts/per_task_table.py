#!/usr/bin/env python
"""把几次评测按题列成一张表：每道题、每次评测各成了几局。不用显卡，只用标准库。

    python scripts/per_task_table.py 名字=RUN 名字=RUN ...

RUN 是 results.json 的路径，或者它所在的目录；名字是这一列的列名，如 base、t02。
几次评测要是同一批题、每题局数相同；配对前的核对和 eval_report.py 一样（check_comparable），
不一致就停下。每次评测里，(题号, 第几次) 不许重复，第几次要在 0 到每题局数减 1 之间。

出的是 TSV，打到屏幕上：
    开头几行以 # 起：每次评测的路径、提交、种子。提交取自 results.json 的 git_commit，和 eval_report.py
    报的是同一个：跑的时候所在目录那个仓的 HEAD。照 README 在本仓根目录跑，就是本仓的提交，不是 tau2 的。
    表头一行，然后一题一行：题号、类别、每题局数，再每次评测一列，写成了几局。
    末尾一行以 # 起：每次评测的 pass^1，就是全部局里成的比例。
成没成交给 evalstats.py 的 success_counts 判，和报告里的 pass^1 同一个口径。
报告里的 pass^1、配对差和按题重抽的 bootstrap 区间，都能用这张表重算。
"""

import argparse
import contextlib
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from breakdown_report import category  # noqa: E402
from eval_report import check_comparable  # noqa: E402
from load_results import load_run  # noqa: E402

import evalstats as st  # noqa: E402


def check_run(name, info, episodes):
    """一次评测自己的核对：题单不空、没有重复的题；每道题正好 n 局；(题号, 第几次) 不重复、不越界。不对就停下。"""
    n = info.get("num_trials")
    if not isinstance(n, int) or n < 1:
        sys.exit(f"停下：{name} 记的每题局数不对：{n!r}")
    listed = info.get("task_order") or []
    if not listed or len(set(listed)) != len(listed):
        sys.exit(f"停下：{name} 的题单是空的，或者有重复的题")
    keys = Counter((e["task_id"], e["trial"]) for e in episodes)
    dup = sorted((k for k, c in keys.items() if c > 1), key=repr)
    bad = sorted((k for k in keys if not (isinstance(k[1], int) and 0 <= k[1] < n)), key=repr)
    have = Counter(e["task_id"] for e in episodes)
    listed_set = set(listed)
    wrong = ([t for t in listed if have.get(t, 0) != n]
             + sorted((t for t in have if t not in listed_set), key=repr))
    if dup or bad or wrong:
        sys.exit(f"停下：{name} 的局对不上。重复的 {dup[:3]}，第几次越界的 {bad[:3]}，"
                 f"局数不是 {n} 或不在题单里的题 {wrong[:3]}")


def build_rows(runs):
    """runs 是 [(名字, info, episodes), …]。返回 (每题局数, 题号列表, {名字: {题号: 成的局数}})。

    题的顺序照第一次评测的题单。几次评测的题单要是同一批题，每题局数要相同。
    """
    if not runs:
        sys.exit("停下：至少给一次评测")
    names = [name for name, _, _ in runs]
    if len(set(names)) != len(names):
        sys.exit(f"停下：列名重复：{names}")
    for name, info, episodes in runs:
        check_run(name, info, episodes)
    first, n = runs[0][1]["task_order"], runs[0][1]["num_trials"]
    for name, info, _ in runs[1:]:
        if set(info["task_order"]) != set(first) or info["num_trials"] != n:
            sys.exit(f"停下：{name} 和 {runs[0][0]} 不是同一批题，或每题局数不同")
    wins = {}
    for name, _, episodes in runs:
        counts = st.success_counts(episodes)
        wins[name] = {t: counts[t][1] for t in first}
    return n, list(first), wins


def render(n, tasks, wins, runs):
    """拼出 TSV 的全部行。"""
    names = [name for name, _, _ in runs]
    lines = []
    for name, info, _ in runs:
        lines.append(f"# {name}\t{info['path']}\t提交 {info.get('git_commit')}\t种子 {info.get('seed')}")
    lines.append("\t".join(["task_id", "category", "n"] + names))
    for t in tasks:
        lines.append("\t".join([t, category(t), str(n)] + [str(wins[name][t]) for name in names]))
    total = n * len(tasks)
    lines.append("\t".join(["# pass^1", "", ""] + [f"{sum(wins[name].values()) / total:.3f}" for name in names]))
    return lines


def parse_pair(text):
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"要写成 名字=路径：{text!r}")
    return name, path


def main():
    p = argparse.ArgumentParser(description="几次评测按题列成一张表：每道题各成了几局")
    p.add_argument("runs", nargs="+", type=parse_pair, help="名字=results.json 或它所在的目录")
    args = p.parse_args()
    runs = []
    for name, path in args.runs:
        info, episodes = load_run(path)
        runs.append((name, info, episodes))
    for name, info, _ in runs[1:]:
        # 种子不同时 check_comparable 打一句提醒，挪到 stderr，不混进表里
        with contextlib.redirect_stdout(sys.stderr):
            check_comparable(runs[0][1], info)
    n, tasks, wins = build_rows(runs)
    print("\n".join(render(n, tasks, wins, runs)))


if __name__ == "__main__":
    main()
