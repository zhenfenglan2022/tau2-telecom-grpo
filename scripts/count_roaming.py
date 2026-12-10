#!/usr/bin/env python
"""数顺手改漫游的局。读一次运行，或者和一次参照逐题配对比。

    python scripts/count_roaming.py RUN              # 只数一次运行
    python scripts/count_roaming.py REF RUN          # 和参照比，报 RUN 减 REF
    --boot 20000   改重抽次数，默认 10000
    --seed 1       改重抽用的随机种子，默认 0

RUN、REF 是 results.json 的路径，或者它所在的目录。不用显卡，2 GiB 内存够用。

数法：
- 题号里写着这道题埋了哪几处故障，形如 [mms_issue]故障1|故障2|…[PERSONA:Hard]。
  故障名都不带 roaming 的题，叫漫游没出故障的题。只数这些题。
- 这些题的一局里，模型调过 toggle_roaming 或 enable_roaming，这一局就算顺手改漫游。
  这两个工具都改漫游的设置。一局里调了几次，都只算一局。
- 只认这两个名字。模型写错的名字，比如 enabling_roaming，tau2 没有这个工具，漫游没被改，不算。
- 只看轨迹里留下的调用。和 done 写在同一轮的调用，tau2 不执行，轨迹里也没有，所以数不到。

和参照比时，每道漫游没出故障的题，取「顺手改漫游的局 ÷ 这道题的局数」，两边的题要一样。
区间用 scripts/evalstats.py 里的 paired_bootstrap_diff_ci 算。
它就是 eval_report.py「配对比较」用的那个函数，只是每道题的数从成功率换成了顺手改漫游的比例。
区间的下界大于 0，说明这一次顺手改漫游的比例，明显比参照高。

先核局数，再挑题，和 eval_report.py 一样：清单上每道题都该有 num_trials 局，清单外不该有局。
不齐就停下、不出数。故障带 roaming、本来不数的题缺了局，也停下：这说明评测中途断了，或者结果和清单对不上。
挑完一道漫游没出故障的题都不剩，也停下，没有可数的。
11-28 第二次审查以前，只核挑出来的题：不数的题缺局、清单外多出的局都查不出来；两次运行都挑不出题时，配对比较会除以 0。
"""

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evalstats import paired_bootstrap_diff_ci  # noqa: E402
from load_results import results_path, trial_problems  # noqa: E402

ROAMING_TOOLS = ("toggle_roaming", "enable_roaming")


def fault_names(task_id):
    """从题号里取出故障名。题号形如 [mms_issue]故障1|故障2|…[PERSONA:Hard]。"""
    if not task_id or not task_id.startswith("[") or "]" not in task_id:
        raise ValueError(f"认不出的题号：{task_id!r}")
    body = task_id.split("]", 1)[1]
    body = body.split("[PERSONA:", 1)[0]
    return body.split("|")


def has_roaming_fault(task_id):
    """这道题埋的故障里，有没有带 roaming 的。"""
    return any("roaming" in name for name in fault_names(task_id))


def changed_roaming(sim):
    """这一局里，模型有没有调过改漫游的两个工具。"""
    for m in sim.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        for call in m.get("tool_calls") or []:
            if call.get("name") in ROAMING_TOOLS:
                return True
    return False


def read_run(path):
    """读一次运行。返回 (results.json 的路径, 每题几次, 清单上的题号, 题号 → 每局改没改, 题号 → 每局的 trial)。
    后两项是 results.json 里全部的局，清单外的也在，核局数要用。读完就丢掉原始的 JSON，省内存。"""
    rpath = results_path(path)
    with open(rpath, encoding="utf-8") as f:
        r = json.load(f)
    want = (r.get("info") or {}).get("num_trials")
    listed = [t.get("id") for t in r.get("tasks") or []]
    per_task = defaultdict(list)
    trials = defaultdict(list)
    for sim in r.get("simulations") or []:
        per_task[sim.get("task_id")].append(changed_roaming(sim))
        trials[sim.get("task_id")].append(sim.get("trial"))
    del r
    return rpath, want, listed, per_task, trials


def check_complete(rpath, want, listed, per_task, trials=None):
    """清单上每道题都该有 want 局，清单外不该有局。核全部的题，不只核要数的题。不齐就停下。
    给了 trials 时，再核每道题的 trial 编号：同一局记了两次，局数也可能对得上。"""
    if not isinstance(want, int) or want < 1:
        sys.exit(f"停下：{rpath} 没记每题几次（num_trials={want!r}），核对不了局数")
    on_list = set(listed)
    wrong = {t: len(per_task.get(t, [])) for t in listed if len(per_task.get(t, [])) != want}
    extra = {t: len(v) for t, v in per_task.items() if t not in on_list}
    if wrong or extra:
        lines = [f"  {t}：{n} 局" for t, n in sorted(wrong.items(), key=lambda kv: str(kv[0]))]
        lines += [f"  {t}：{n} 局，不在清单上" for t, n in sorted(extra.items(), key=lambda kv: str(kv[0]))]
        sys.exit(
            f"停下：{rpath} 清单上 {len(listed)} 道题，每题该有 {want} 局。"
            f"局数不对的 {len(wrong)} 道，清单外有局的 {len(extra)} 道：\n" + "\n".join(lines)
            + "\n多半是评测中途断了、没续跑，续跑完再数。清单外有局，是结果和清单对不上。"
        )
    bad = trial_problems(trials or {}, want)
    if bad:
        sys.exit(f"停下：{rpath} 试次编号不对的题 {len(bad)} 道：\n" + "\n".join(f"  {t}：{s}" for t, s in bad)
                 + "\n同一局记了两次，或编号越界；先查清结果文件再数。")


def keep_counted(rpath, listed, per_task):
    """只留漫游没出故障的题。返回 (故障带 roaming 的道数, 题号 → 每局改没改)。一道不剩就停下。"""
    skipped = sum(1 for t in listed if has_roaming_fault(t))
    kept = {t: per_task[t] for t in listed if not has_roaming_fault(t)}
    if not kept:
        sys.exit(f"停下：{rpath} 清单上 {len(listed)} 道题，故障都带 roaming，没有漫游没出故障的题可数")
    return skipped, kept


def report_one(label, rpath, want, n_listed, skipped, kept):
    """打印一次运行的数，返回 题号 → 顺手改漫游的比例。"""
    n_tasks = len(kept)
    n_eps = n_tasks * want
    hits = sum(sum(v) for v in kept.values())
    hit_tasks = sum(1 for v in kept.values() if any(v))
    print(f"== {label} ==")
    print(f"运行：{rpath}")
    print(f"题目 {n_listed} 道，故障带 roaming 的 {skipped} 道不数。"
          f"漫游没出故障的 {n_tasks} 道 × 每题 {want} 局 = {n_eps} 局")
    print(f"顺手改漫游的局：{hits} / {n_eps}，落在 {hit_tasks} 道题上")
    return {t: sum(v) / len(v) for t, v in kept.items()}


def main():
    p = argparse.ArgumentParser(description="数顺手改漫游的局；给两个运行时，和参照逐题配对比")
    p.add_argument("runs", nargs="+", help="一个运行，或者「参照 这一次」两个运行：results.json 或它所在的目录")
    p.add_argument("--boot", type=int, default=10000, help="重抽次数，默认 10000")
    p.add_argument("--seed", type=int, default=0, help="重抽用的随机种子，默认 0")
    args = p.parse_args()
    if len(args.runs) > 2:
        p.error("最多给两个运行：参照、这一次")

    labels = ["A：参照", "B：这一次"] if len(args.runs) == 2 else ["这一次"]
    rates = []
    for label, path in zip(labels, args.runs):
        rpath, want, listed, per_task, trials = read_run(path)
        check_complete(rpath, want, listed, per_task, trials)
        skipped, kept = keep_counted(rpath, listed, per_task)
        rates.append(report_one(label, rpath, want, len(listed), skipped, kept))
        print()

    if len(rates) == 2:
        a, b = rates
        if set(a) != set(b):
            only_a = len(set(a) - set(b))
            only_b = len(set(b) - set(a))
            sys.exit(
                f"停下：两次运行里，漫游没出故障的题不一样：只在参照里的 {only_a} 道，只在这一次里的 {only_b} 道。"
                "两次要用同一份题目清单。"
            )
        diff, lo, hi = paired_bootstrap_diff_ci(a, b, n_boot=args.boot, seed=args.seed)
        print("== 配对比较：B 减 A，按题 ==")
        print(f"每道题顺手改漫游的比例，B 减 A，平均 {diff:+.3f}")
        print(f"95% 区间 [{lo:+.3f}, {hi:+.3f}]，按题重抽 {args.boot} 次，种子 {args.seed}")
        if lo > 0:
            print("区间的下界大于 0：是。这一次顺手改漫游的比例，明显比参照高。")
        else:
            print("区间的下界大于 0：否。分辨不出这一次比参照多。")


if __name__ == "__main__":
    main()
