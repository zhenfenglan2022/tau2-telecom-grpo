#!/usr/bin/env python
"""把一次训练的 steps.jsonl 按若干步合成一段，一段一行。不用显卡，只用标准库。

    python scripts/show_segments.py 训练的输出目录 [--every 10] [--baseline 训练前的计数文件]

show_train.py 是一步一行。一步只有几十局，每一步排到的题也不一样，单看一步读不出模型有没有变。
这个脚本把每 --every 步合成一段，打印三张表：
    第一张  每段的局数、成功率、同一批题训练前的成功率、零方差组占比、全错的组数、全零方差的步数、kl、每局的 token、每局的轮数、每步秒数
    第二张  每段里各种收尾方式各有几局
    第三张  全部步合起来，按类别分开的成功率
只列数，不判好坏，也不替人决定要不要停。训练还在跑时也能看：最后一行只写了一半就跳过；最后一段不满 --every 步时照实际步数算。

--baseline 给一个 JSON 文件，里面是每道题训练前采 n 局成了几局：{"n": 8, "counts": {"题号": 成的局数, ...}}。
「训练前」一列这样算：这一段里每一局各记它那道题训练前的成功率（成的局数 ÷ n），再对全部局取平均。
所以它回答的是：同样这批题、同样的局数，换成训练前的模型大约成几成。不给 --baseline 就没有这一列。

「全零方差的步」：这一步里每一组都是零方差组（frac_reward_zero_std 是 1）。--beta 取 0 时，这种步没有梯度，loss 和 grad_norm 都是 0.0；
--beta 大于 0 时，这种步只剩 KL 那一项的一点梯度，grad_norm 不是 0，所以这一列不拿 grad_norm 数。
「kl」：--beta 大于 0 时才有，这一段各步 kl 的平均；beta 取 0 时是「-」。
"""

import argparse
import json
import statistics
from pathlib import Path

ENDINGS = ["done", "text", "length", "max_steps", "too_many_errors", "malformed", "budget"]  # 表里单列的收尾方式，其余合成「其他」


def read_steps(path):
    """读 steps.jsonl，返回一步一个的记录。最后一行读不出来就跳过（训练正在写它）；中间的行读不出来就报错。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    steps = []
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):
                continue
            raise SystemExit(f"{path} 第 {number} 行读不出来，不是最后一行，文件可能坏了")
        if "episodes" in record:  # TRL 的总结那一行没有每局的记录
            steps.append(record)
    return steps


def category_of(task_id):
    """题号开头方括号里的类别名，如 [mms_issue]…。"""
    return task_id[1 : task_id.index("]")] if task_id.startswith("[") and "]" in task_id else "?"


def before_rate(task_ids, baseline):
    """这些局各记它那道题训练前的成功率，取平均。没给 baseline，或有题不在里面，返回 None。"""
    if baseline is None or any(t not in baseline["counts"] for t in task_ids):
        return None
    return sum(baseline["counts"][t] / baseline["n"] for t in task_ids) / len(task_ids)


def all_failed_groups(record):
    """这一步里有几组是每一局都没成的。一组 = 同一道题的那几局。"""
    by_task = {}
    for task_id, reward in zip(record["episodes"]["task_id"], record["episodes"]["reward"]):
        by_task.setdefault(task_id, []).append(reward)
    return sum(1 for rewards in by_task.values() if all(x < 1.0 for x in rewards))


def show(value, spec):
    return "-" if value is None else format(value, spec)


def width(text):
    """终端里的显示宽度：一个汉字占两格。"""
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in str(text))


def table(header, rows):
    widths = [max(width(header[i]), *(width(row[i]) for row in rows)) for i in range(len(header))]
    for row in [header] + rows:
        print("  ".join(" " * (widths[i] - width(cell)) + str(cell) for i, cell in enumerate(row)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="训练的输出目录，里面有 steps.jsonl")
    ap.add_argument("--every", type=int, default=10, help="每几步合成一段，默认 10")
    ap.add_argument("--baseline", help="每道题训练前成了几局的 JSON 文件，见脚本开头的说明")
    args = ap.parse_args()
    if args.every < 1:
        raise SystemExit("--every 至少是 1")
    run_dir = Path(args.run_dir).expanduser()
    steps = read_steps(run_dir / "steps.jsonl")
    if not steps:
        raise SystemExit(f"{run_dir / 'steps.jsonl'} 里一步都没有")
    baseline = json.loads(Path(args.baseline).expanduser().read_text(encoding="utf-8")) if args.baseline else None

    print(f"运行目录 {run_dir}，已有 {len(steps)} 步，每 {args.every} 步一段")
    if baseline:
        print(f"训练前的计数 {args.baseline}：{len(baseline['counts'])} 道题，每题 {baseline['n']} 局")
        missing = sorted({t for r in steps for t in r["episodes"]["task_id"]} - set(baseline["counts"]))
        if missing:
            print(f"有 {len(missing)} 道题不在计数文件里，含这些题的段「训练前」一列是「-」。第一道：{missing[0]}")
    print()

    segments = [steps[i : i + args.every] for i in range(0, len(steps), args.every)]
    main_rows, ending_rows = [], []
    for seg in segments:
        task_ids = [t for r in seg for t in r["episodes"]["task_id"]]
        rewards = [x for r in seg for x in r["episodes"]["reward"]]
        endings = [e for r in seg for e in r["episodes"]["ending"]]
        tokens = [x for r in seg for x in r["episodes"]["model_tokens"]]
        turns = [x for r in seg for x in r["episodes"]["num_turns"]]
        kls = [r["kl"] for r in seg if "kl" in r]
        won = sum(1 for x in rewards if x >= 1.0)
        name = f"{seg[0]['step']}～{seg[-1]['step']}" + ("" if len(seg) == args.every else "（不满）")
        main_rows.append([
            name,
            len(seg),
            len(rewards),
            won,
            f"{won / len(rewards):.3f}",
            show(before_rate(task_ids, baseline), ".3f"),
            f"{statistics.mean(r['frac_reward_zero_std'] for r in seg):.2f}",
            sum(all_failed_groups(r) for r in seg),
            sum(1 for r in seg if r["frac_reward_zero_std"] == 1.0),
            show(statistics.mean(kls) if kls else None, ".4f"),
            f"{statistics.mean(tokens):.0f}",
            f"{statistics.mean(turns):.1f}",
            f"{statistics.median(r['time/step_seconds'] for r in seg):.0f}",
        ])
        ending_rows.append([name, len(endings)] + [endings.count(e) for e in ENDINGS] + [sum(1 for e in endings if e not in ENDINGS)])
    table(["段（第几步）", "步数", "局数", "成了", "成功率", "训练前", "零方差组", "全错的组", "全零方差的步", "kl", "token/局", "轮/局", "每步秒"], main_rows)
    print()
    print("各种收尾方式各有几局：")
    table(["段（第几步）", "局数"] + ENDINGS + ["其他"], ending_rows)

    by_category = {}
    for r in steps:
        for t, x in zip(r["episodes"]["task_id"], r["episodes"]["reward"]):
            by_category.setdefault(category_of(t), []).append((t, x))
    print()
    print(f"全部 {len(steps)} 步合起来，按类别：")
    rows = []
    for name, pairs in sorted(by_category.items()):
        n_games = len(pairs)
        won = sum(1 for _, x in pairs if x >= 1.0)
        rows.append([name, len({t for t, _ in pairs}), n_games, f"{won / n_games:.3f}", show(before_rate([t for t, _ in pairs], baseline), ".3f")])
    table(["类别", "用到几道不同的题", "局数", "成功率", "训练前"], rows)


if __name__ == "__main__":
    main()
