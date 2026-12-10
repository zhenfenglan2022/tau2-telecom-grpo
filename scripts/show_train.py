#!/usr/bin/env python
"""把一次训练的 steps.jsonl 读成一步一行的表，再列出训练健康检查四项要看的数。不用显卡，只用标准库。

    python scripts/show_train.py 训练的输出目录

只列数，不判过没过。每一列从 steps.jsonl 的哪一项来，见 COLUMNS。训练还在跑时也能看：
最后一行可能只写了一半，读不出来就跳过，并说一声。

11-27 改的：加「学习率」「grad_norm」「超上限」三列；「权重最小、最大」改叫「修正系数最小、最大」；
显存总量改用 PyTorch 能用的 95.0 GiB；末尾多列以 <|im_end|> 以外的停止符收尾的轮，和 TRL 的截断比例怎么读。
同日加「kl」一列：--beta 大于 0 时才有，训练的叫停条件里有「任何一步的 kl」，一步一行的这张表要能看到它。
11-28 改的（第二次代码审查）：表下加一行，写明「超上限」按 token 算。--is-mode 用 sequence_* 时，上限管的是整局一个的系数，
被清零的局数看末尾「被清零的」那一句，和「超上限」不是一回事。
同日又改的（第三次代码审查）：训练健康检查第 3 项原来把「开局提示 + 整局预算」叫「这份配置允许的最长」，旁边列的最长序列却含
最后一段超预算的工具返回，两个数可以一大一小。现在分开写：训练时最长的一条序列、采样时上下文的上限；
另起一行列超出整局预算的局数和最多超出多少。
"""

import json
import math
import statistics
import sys
from pathlib import Path

GPU_TOTAL_GIB = 95.0  # RTX PRO 6000 上 PyTorch 能用的显存。nvidia-smi 报的 97,887 MiB（95.6 GiB）含驱动自己占的


def number(value, spec):
    """一格里的数：没有这一项是「-」，NaN 或无穷照原样写出来，别的按格式写。"""
    if value is None:
        return "-"
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return format(value, spec)


def read_steps(path):
    """读 steps.jsonl，返回一步一个的记录和一句提示。训练还在跑时，最后一行可能只写了一半：读不出来就跳过。
    中间哪一行读不出来，说明文件坏了，直接报错。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    steps, note = [], None
    for number_, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if number_ == len(lines):
                note = f"最后一行（第 {number_} 行）读不出来，多半是训练正在写这一行，跳过了"
                continue
            raise SystemExit(f"{path} 第 {number_} 行读不出来，不是最后一行，文件可能坏了")
        if "episodes" in record:  # TRL 的总结那一行没有每局的记录
            steps.append(record)
    return steps, note


def longest_episode(r):
    """这一步里最长的一条序列：开局提示加提示之后，一局一局算，取最大的。"""
    return max(p + c for p, c in zip(r["episodes"]["prompt_tokens"], r["episodes"]["completion_tokens"]))


# 表头，对应 steps.jsonl 里的项
COLUMNS = [
    ("步", lambda r: r["step"]),
    ("局数", lambda r: len(r["episodes"]["reward"])),
    ("平均奖励", lambda r: f'{r["reward"]:.3f}'),
    ("零方差组", lambda r: f'{r["frac_reward_zero_std"]:.2f}'),
    ("最长一局", longest_episode),
    ("采样秒", lambda r: f'{r["time/rollout_seconds"]:.0f}'),
    ("重算秒", lambda r: f'{r["time/score_seconds"]:.0f}'),
    ("训练秒", lambda r: f'{r["time/train_seconds"]:.0f}'),
    ("合计秒", lambda r: f'{r["time/step_seconds"]:.0f}'),
    ("显存峰值", lambda r: f'{r["memory/train_peak_allocated_gib"]:.1f}'),
    ("学习率", lambda r: number(r.get("learning_rate"), ".2g")),
    # 梯度的长度。训练停在 NaN 之前，这一列会先变成 nan。--beta 取 0 时，恰好是 0 的步是所有组的奖励都没有差别、没有梯度；
    # --beta 大于 0 时，这种步还剩 KL 项的一点梯度，不是 0
    ("grad_norm", lambda r: number(r.get("grad_norm"), ".3f")),
    ("差的平均", lambda r: number(r.get("sampling/sampling_logp_difference/mean"), ".4f")),
    # --beta 大于 0 时才有：这一步模型写的 token 上，训练模型离参考模型（训练前的模型）多远，TRL 算的 k3。beta 取 0 时是「-」
    ("kl", lambda r: number(r.get("kl"), ".4f")),
    # TRL 记的修正系数是截到上限 3.0 以后的，最大值只能到 3.000。「超上限」是截之前超过上限的 token 占几成，单位是 token，见表下那一行
    ("修正系数最小", lambda r: number(r.get("sampling/importance_sampling_ratio/min"), ".3f")),
    ("修正系数最大", lambda r: number(r.get("sampling/importance_sampling_ratio/max"), ".3f")),
    ("超上限", lambda r: number(r.get("sampling/ratio_over_cap_frac"), ".2%")),
]


def width(text):
    """终端里的显示宽度：一个汉字占两格。"""
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in str(text))


def table(header, rows):
    widths = [max(width(header[i]), *(width(row[i]) for row in rows)) for i in range(len(header))]
    for row in [header] + rows:
        print("  ".join(" " * (widths[i] - width(cell)) + str(cell) for i, cell in enumerate(row)))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run_dir = Path(sys.argv[1]).expanduser()
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    steps, note = read_steps(run_dir / "steps.jsonl")
    if not steps:
        raise SystemExit(f"{run_dir / 'steps.jsonl'} 里一步都没有" + (f"；{note}" if note else ""))
    args = config["args"]
    print(f"运行目录 {run_dir}")
    print(f"代码版本 {config['git_commit']}；开始于 {config['started']}")
    print("配置 " + "  ".join(f"{k}={v}" for k, v in args.items() if v is not None and k not in ("tasks_file", "output_dir")))
    for resume in config.get("resumes", []):  # 接着训过的，每接一次一行
        print(f"接着训 从第 {resume['step']} 步的检查点（{resume['kind']}）接着训，开始于 {resume['started']}，代码版本 {resume['git_commit']}")
    if note:
        print(note)
    print()
    table([name for name, _ in COLUMNS], [[get(r) for _, get in COLUMNS] for r in steps])
    print(
        "超上限：截之前系数超过上限 3.0 的 token 占几成，按 token 算。"
        "--is-mode 用 sequence_* 时，上限管的是整局一个的系数，被清零的局数见末尾「被清零的」"
    )

    # 各种收尾方式，全部步合起来数
    endings = {}
    for r in steps:
        for ending in r["episodes"]["ending"]:
            endings[ending] = endings.get(ending, 0) + 1
    total = sum(endings.values())
    print()
    print(f"收尾方式，{len(steps)} 步共 {total} 局：" + "，".join(f"{k} {v}" for k, v in sorted(endings.items(), key=lambda kv: -kv[1])))

    rewards = [x for r in steps for x in r["episodes"]["reward"]]
    longest = max(steps, key=longest_episode)
    longest_tokens = longest_episode(longest)
    # 第 3 项分开写两个长度（11-28 第三次审查）。采样时上下文的上限：collect 每轮开写前查过，提示之后已有的加一整轮不超过整局预算，
    # 所以发给 vLLM 的上文加这一轮写的，最长是 开局提示 + 整局预算。原来这个数叫「这份配置允许的最长」。
    # 训练时的序列还含最后一段工具返回，可以比整局预算长出一截：这段不发给 vLLM、不进损失，但训练时照样过模型、占显存
    budget_tokens = args["max_episode_tokens"]
    longest_prompt = max(max(r["episodes"]["prompt_tokens"]) for r in steps)
    over_budget = [c - budget_tokens for r in steps for c in r["episodes"]["completion_tokens"] if c > budget_tokens]
    peak = max(r["memory/train_peak_allocated_gib"] for r in steps)
    seconds = [r["time/step_seconds"] for r in steps]
    malformed = endings.get("malformed", 0)
    print()
    print("训练健康检查四项要看的数（只列数，不判过没过）：")
    print(f"  1. 奖励：{sum(1 for r in steps if r['reward'] > 0)}/{len(steps)} 步的平均奖励大于 0；全部 {total} 局里得 1 分的 {sum(1 for x in rewards if x >= 1.0)} 局")
    print(f"  2. 解析失败：收尾是 malformed（调用写坏）的 {malformed} 局，占 {malformed / total:.1%}")
    print(
        f"  3. 最长上下文：训练时最长的一条序列 {longest_tokens} 个 token（第 {longest['step']} 步）；"
        f"采样时上下文的上限是 {longest_prompt + budget_tokens}（最长的开局提示 {longest_prompt} + 整局预算 {budget_tokens}）；"
        f"显存峰值最大 {peak:.1f} GiB，PyTorch 能用的共 {GPU_TOTAL_GIB} GiB"
    )
    print(
        f"     超出整局预算的局：{len(over_budget)} 局"
        + (
            f"，最多超出 {max(over_budget)} 个 token。超出的部分在最后一段工具返回里：不发给 vLLM、不进损失，"
            "训练时照样过模型、占显存，所以训练时的序列可以比采样时的上限长"
            if over_budget
            else ""
        )
    )
    print(
        f"  4. 每步秒数：中位 {statistics.median(seconds):.0f}，最短 {min(seconds):.0f}，最长 {max(seconds):.0f}，合计 {sum(seconds) / 60:.1f} 分钟；"
        f"显存峰值见上"
    )
    cap_calls = sum(sum(r["episodes"]["wrote_call_at_cap"]) for r in steps)
    budget = endings.get("budget", 0)
    print()
    print(f"另记：整局预算用完的 {budget} 局（{budget / total:.1%}）；写满每轮上限又解析得出调用的 {cap_calls} 次")
    clipped = [r["completions/clipped_ratio"] for r in steps if "completions/clipped_ratio" in r]
    if clipped:
        # TRL 判「截断」只看一局最后一个 token 是不是结束符，整局预算用完的局也算（审查丙 5）
        length = endings.get("length", 0)
        print(
            f"      TRL 的截断比例（completions/clipped_ratio）各步平均 {statistics.mean(clipped):.1%}。它把末尾不是结束符的局都算截断，"
            f"不只是写满被截：同样这些局里，收尾是 length（写满被截）的占 {length / total:.1%}，budget（整局预算用完）的占 {budget / total:.1%}"
        )
    other_stop = sum(sum(r["episodes"].get("other_stop_turns", [])) for r in steps)
    if any("other_stop_turns" in r["episodes"] for r in steps):
        print(f"      以 <|im_end|> 以外的停止符（如 <|endoftext|>）收尾的轮：{other_stop} 轮。不是 0 就要查，见训练代码审查推测 2")
    if "is_ratio" in steps[0]["episodes"]:
        ratios = [x for r in steps for x in r["episodes"]["is_ratio"]]
        print(f"      采样修正的整局修正系数：最小 {min(ratios):.3f}，中位 {statistics.median(ratios):.3f}，最大 {max(ratios):.3f}；被清零的 {sum(1 for x in ratios if x == 0.0)} 局")
    sums = [x for r in steps for x in r["episodes"].get("logp_diff_sum", [])]
    if sums:
        print(f"      两边 log 概率差的整局之和：最小 {min(sums):.2f}，中位 {statistics.median(sums):.2f}，最大 {max(sums):.2f}")
    micro = [x for r in steps for x in r.get("micro_seconds", [])]
    if micro:
        print(f"      每个小批前向加反向的秒数：中位 {statistics.median(micro):.1f}，最长 {max(micro):.1f}，共 {len(micro)} 个小批")
    before = [r["before_train_allocated_gib"] for r in steps if "before_train_allocated_gib" in r]
    if before:
        print(f"      进前向反向之前已经占着的显存：{min(before):.1f}～{max(before):.1f} GiB（权重、优化器状态、vLLM）")


if __name__ == "__main__":
    main()
