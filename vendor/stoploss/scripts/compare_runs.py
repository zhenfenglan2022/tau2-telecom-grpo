#!/usr/bin/env python
"""两次评测逐局比，数有几局两次一模一样。不用显卡。

同一个模型、同一个种子，把同一批题评两次，看有多少局逐条相同。复跑的线怎么划，要用这个数。

    python scripts/compare_runs.py A B        # A、B 是 results.json 或它所在的目录

怎么配对：按「题号 + 第几局」（tau2 记的 task_id 和 trial）配。配不上的局单列，不进数。
两边同一对的种子不一样，打一行提醒：那就不是同种子重跑，逐条相同的局本来就该很少。

什么算逐条相同：两局模型的每一条回复都一样，条数也一样。一条回复比两样：
    文字 content；
    调用：每个调用的工具名和参数，按先后比。调用的 id 是 vLLM 每次随机起的，不比。
工具返回和判分不比：调用一样，tau2 的工具返回就一样。

不一样的局，再报第一次不一样出在模型的第几条回复，从 1 数。一边回复多、前面都一样的，
算在短的那一边的下一条。

得分只当对照：读 tau2 记的 reward_info.reward，不经 evalstats。正式的成功率和配对比较看 eval_report.py。
"""

import argparse
import json
import os
import statistics
import sys


def load_sims(path):
    if os.path.isdir(path):
        path = os.path.join(path, "results.json")
    with open(path, encoding="utf-8") as f:
        return path, json.load(f)["simulations"]


def replies(sim):
    """模型的每一条回复，变成可以直接比的样子：(文字, ((工具名, 参数), …))。"""
    out = []
    for m in sim.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        calls = tuple((c.get("name"), json.dumps(c.get("arguments"), sort_keys=True, ensure_ascii=False))
                      for c in (m.get("tool_calls") or []))
        out.append((m.get("content") or "", calls))
    return out


def raw_replies(sim):
    """Canonical raw OpenAI choices, with missing or uninterpretable records marked incomparable."""
    output = []
    for m in sim.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        choices = (m.get("raw_data") or {}).get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return None
        choice = choices[0]
        raw = choice.get("message")
        if not isinstance(raw, dict) or not isinstance(choice.get("finish_reason"), str):
            return None
        calls = []
        for call in raw.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    return None
            if not isinstance(args, dict) or not isinstance(fn.get("name"), str):
                return None
            calls.append((fn["name"], json.dumps(args, sort_keys=True, ensure_ascii=False)))
        output.append((raw.get("content"), tuple(calls), choice["finish_reason"]))
    return output or None


def first_difference(a, b):
    """两串回复第一次不一样在第几条，从 1 数；完全一样返回 None。"""
    for i, (x, y) in enumerate(zip(a, b), start=1):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b)) + 1
    return None


def reward(sim):
    return (sim.get("reward_info") or {}).get("reward")


def compare(sims_a, sims_b):
    key = lambda s: (s.get("task_id"), s.get("trial"))
    a = {key(s): s for s in sims_a}
    b = {key(s): s for s in sims_b}
    if len(a) != len(sims_a) or len(b) != len(sims_b):
        sys.exit("有两局的题号和第几局一样，配不了对：先查这两次评测是不是拼过、续跑过")
    both = sorted(set(a) & set(b), key=lambda k: (str(k[0]), k[1] if k[1] is not None else -1))
    res = dict(pairs=len(both), only_a=len(set(a) - set(b)), only_b=len(set(b) - set(a)),
               seed_diff=0, same=0, same_reward_when_same=0, first_diff=[],
               reward_same=0, a1_b0=0, a0_b1=0,
               raw_same=0, raw_incomparable=0, raw_first_diff=[])
    for k in both:
        sa, sb = a[k], b[k]
        left, right = raw_replies(sa), raw_replies(sb)
        if left is None or right is None:
            res["raw_incomparable"] += 1
        else:
            first = first_difference(left, right)
            if first is None:
                res["raw_same"] += 1
            else:
                res["raw_first_diff"].append(first)
        if sa.get("seed") != sb.get("seed"):
            res["seed_diff"] += 1
        d = first_difference(replies(sa), replies(sb))
        ra, rb = reward(sa), reward(sb)
        if d is None:
            res["same"] += 1
            res["same_reward_when_same"] += ra == rb
        else:
            res["first_diff"].append(d)
        if ra == rb:
            res["reward_same"] += 1
        elif ra == 1:
            res["a1_b0"] += 1
        elif rb == 1:
            res["a0_b1"] += 1
    return res


def bucket(values):
    edges = ((1, 2, "1～2 条"), (3, 5, "3～5 条"), (6, 10, "6～10 条"), (11, None, "11 条以后"))
    parts = []
    for lo, hi, name in edges:
        n = sum(1 for v in values if v >= lo and (hi is None or v <= hi))
        parts.append(f"{name} {n} 局")
    return " · ".join(parts)


def report(path_a, n_a, path_b, n_b, res):
    pairs = res["pairs"]
    pct = lambda n: f"{n / pairs:.1%}" if pairs else "—"
    print(f"A：{path_a}（{n_a} 局）")
    print(f"B：{path_b}（{n_b} 局）")
    print(f"配上的局：{pairs}；只在 A 里：{res['only_a']}；只在 B 里：{res['only_b']}（配不上的不进数）")
    if res["seed_diff"]:
        print(f"⚠ {res['seed_diff']} 对的种子不一样：这不是同种子重跑，逐条相同的局本来就该很少")
    else:
        print("种子：配上的每一对都一样")
    print(f"原始 choice 逐条相同 {res['raw_same']} 局，有差异 {len(res['raw_first_diff'])} 局，不可比 {res['raw_incomparable']} 局")
    print(f"原始 choice 首次不同的位置：{bucket(res['raw_first_diff'])}")
    print(f"旧的归一化比较逐条相同 {res['same']} 局，占 {pct(res['same'])}，其中得分一样的 {res['same_reward_when_same']} 局")
    diffs = res["first_diff"]
    if diffs:
        print(f"不一样的 {len(diffs)} 局，第一次不一样出在模型的第几条回复："
              f"中位 {statistics.median(diffs):g}，最早 {min(diffs)}，最晚 {max(diffs)}")
        print("  " + bucket(diffs))
    print(f"得分（tau2 记的 reward，只当对照）：两边一样 {res['reward_same']} 局；"
          f"A 得 1、B 没得 {res['a1_b0']} 局；A 没得、B 得 1 {res['a0_b1']} 局")


def main():
    ap = argparse.ArgumentParser(description="两次评测逐局比，数逐条相同的局")
    ap.add_argument("a", help="results.json 或它所在的目录")
    ap.add_argument("b", help="results.json 或它所在的目录")
    args = ap.parse_args()
    path_a, sims_a = load_sims(args.a)
    path_b, sims_b = load_sims(args.b)
    report(path_a, len(sims_a), path_b, len(sims_b), compare(sims_a, sims_b))


if __name__ == "__main__":
    main()
