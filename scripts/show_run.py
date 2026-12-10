#!/usr/bin/env python
"""读 tau2 的 results.json，打印每局的奖励、结束原因和逐轮轨迹。不用显卡。

    python scripts/show_run.py RESULTS                # 总表：一局一行，每题只跑一次时就是一题一行
    python scripts/show_run.py RESULTS --task 4       # 总表第 4 行那一局：逐轮轨迹与判分
    python scripts/show_run.py RESULTS --all          # 每一局都打印逐轮轨迹
RESULTS 是 results.json 的路径，或者它所在的目录。只用标准库，不 import tau2。
收尾方式怎么分，用 load_results.py 的 classify_ending，两个脚本口径一样。
"""

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from load_results import ENDINGS, NO_CALL_ENDINGS, classify_ending  # noqa: E402

SIDE = {"assistant": "后台", "user": "手机"}  # 断言、标准动作作用在哪一边
# solo 代理收尾时，tau2 把那条消息改写成这个文字。模型调了 done 是这样；
# auto 协议下某一轮没写出调用，run_tau2.py 替它补一个 done，也是这样。分开两种要看 raw_data。
STOP_TOKEN = "###STOP###"


def fmt_call(name, arguments):
    inner = ", ".join(f"{k}={v!r}" for k, v in (arguments or {}).items())
    return f"{name}({inner})"


def one_line(text, width):
    text = (text or "").replace("\n", " ⏎ ")
    return text if width <= 0 or len(text) <= width else text[: width - 1] + "…"


def finish_reason(msg):
    """vLLM 返回的 finish_reason：tool_calls 正常写完；length 是写满 max_tokens 被截断。"""
    try:
        return msg["raw_data"]["choices"][0]["finish_reason"]
    except (KeyError, IndexError, TypeError):
        return None


def raw_message(msg):
    """vLLM 原样返回的那条消息，即 tau2 改写之前的样子。"""
    try:
        return msg["raw_data"]["choices"][0]["message"] or {}
    except (KeyError, IndexError, TypeError):
        return {}


def dropped_calls(msg):
    """和 done 写在同一轮的其他调用。

    tau2 见到这一轮里有 done，就把整条消息改写成结束标记，同一轮的其他调用一个都不执行，
    轨迹里也看不到（见 tau2 源码 src/tau2/agent/llm_agent.py 的 _check_if_stop_toolcall）。
    这里从 vLLM 的原始返回里把它们找回来。
    """
    out = []
    for c in raw_message(msg).get("tool_calls") or []:
        fn = c.get("function") or {}
        if fn.get("name") == "done":
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = {"原文": fn.get("arguments")}
        out.append((fn.get("name"), args))
    return out


def stats(sim):
    """从一条轨迹里数出总表要的几个数。"""
    msgs = sim.get("messages") or []
    calls = [m for m in msgs if m.get("role") == "assistant" and m.get("tool_calls")]
    errors = [m for m in msgs if m.get("role") == "tool" and m.get("error")]
    replies = [m for m in msgs if m.get("role") == "assistant"]
    length = [m for m in replies if finish_reason(m) == "length"]
    gen_tokens = sum((m.get("usage") or {}).get("completion_tokens") or 0 for m in replies)
    first_prompt = (replies[0].get("usage") or {}).get("prompt_tokens") if replies else None
    stopped = bool(replies) and STOP_TOKEN in (replies[-1].get("content") or "")
    dropped = sum(len(dropped_calls(m)) for m in replies if STOP_TOKEN in (m.get("content") or ""))
    ri = sim.get("reward_info") or {}
    asserts = ri.get("env_assertions") or []
    return {
        "reward": ri.get("reward"),
        "term": sim.get("termination_reason"),
        "met": sum(1 for a in asserts if a.get("met")),
        "n_assert": len(asserts),
        "calls": sum(len(m["tool_calls"]) for m in calls),
        "errors": len(errors),
        "length": len(length),
        "gen_tokens": gen_tokens,
        "first_prompt": first_prompt,
        "stopped": stopped,
        "dropped": dropped,
        "duration": sim.get("duration"),
    }


def short_id(task_id):
    """去掉开头的 [类别]，画像缩成 [Easy] 这样，总表放得下。"""
    rest = task_id.split("]", 1)[1] if task_id.startswith("[") else task_id
    return rest.replace("[PERSONA:", "[")


def load(path):
    if os.path.isdir(path):
        path = os.path.join(path, "results.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    order = {t["id"]: i for i, t in enumerate(data.get("tasks") or [])}
    sims = sorted(data.get("simulations") or [], key=lambda s: (order.get(s["task_id"], 10**9), s.get("trial", 0)))
    return path, data, sims


def print_header(path, data):
    info = data.get("info") or {}
    agent = info.get("agent_info") or {}
    print(f"结果文件：{path}")
    print(f"代理 {agent.get('implementation')}，模型 {agent.get('llm')}，参数 {json.dumps(agent.get('llm_args'), ensure_ascii=False)}")
    print(f"每题 {info.get('num_trials')} 次，步数上限 {info.get('max_steps')}，工具报错上限 {info.get('max_errors')}，"
          f"种子 {info.get('seed')}，提交号 {info.get('git_commit')}（tau2 在运行时所在目录取的）")


def print_table(sims):
    print("\n序号｜奖励｜结束原因｜断言满足｜工具调用｜报错｜撞上限｜生成 token｜首次提示 token｜用时 s｜题号")
    for i, sim in enumerate(sims):
        s = stats(sim)
        reward = "—" if s["reward"] is None else f"{s['reward']:.1f}"
        asserts = f"{s['met']}/{s['n_assert']}" if s["n_assert"] else "—"
        dur = "—" if s["duration"] is None else f"{s['duration']:.1f}"
        first = "—" if s["first_prompt"] is None else f"{s['first_prompt']:,}"
        print(f"{i:>3}｜{reward}｜{s['term']}｜{asserts}｜{s['calls']}｜{s['errors']}｜{s['length']}"
              f"｜{s['gen_tokens']:,}｜{first}｜{dur}｜{short_id(sim['task_id'])}")
    all_stats = [stats(x) for x in sims]
    if all_stats:
        # 没有奖励的局（reward_info 是空的）按 0 算。tau2 自己打印的汇总会把 infrastructure_error 的局剔掉，
        # 分母变小，平均分就虚高了；做题的是模型，它没做成就是没做成。
        rewards = [s["reward"] or 0.0 for s in all_stats]
        n_none = sum(1 for s in all_stats if s["reward"] is None)
        print(f"\n平均奖励 {sum(rewards) / len(rewards):.2f}（{sum(1 for r in rewards if r == 1.0)}/{len(rewards)} 局得 1）")
        if n_none:
            print(f"其中 {n_none} 局没有奖励，这里按 0 算；tau2 自己打印的汇总把它们剔掉了")
    print("结束原因：", dict(Counter(s["term"] for s in all_stats)))
    # tau2 只记 agent_stop，分不出调 done 和没写调用被当作结束，这里再按收尾方式数一遍
    print("收尾方式：", dict(Counter(ENDINGS.get(e, e) for e in map(classify_ending, sims))))
    print(f"撞上限合计 {sum(s['length'] for s in all_stats)} 次，工具报错合计 {sum(s['errors'] for s in all_stats)} 次")
    n_dropped = sum(s["dropped"] for s in all_stats)
    if n_dropped:
        print(f"⚠ 有 {n_dropped} 个调用和 done 写在同一轮，tau2 没有执行；用 --task 看是哪几题")


def print_trajectory(i, sim, width):
    s = stats(sim)
    ri = sim.get("reward_info") or {}
    print(f"\n==================== 第 {i} 行 ====================")
    print(f"题号：{sim['task_id']}")
    dur = "—" if s["duration"] is None else f"{s['duration']:.1f}"
    print(f"结束原因 {s['term']}，奖励 {s['reward']}，判分依据 {ri.get('reward_basis')}，用时 {dur} s")
    msgs = sim.get("messages") or []
    info = sim.get("info") or {}
    if not msgs and info.get("error"):
        # tau2 跑这一局时抛了异常，按 --max-retries 整局重跑，次次都抛，最后只留下这条报错，轨迹是空的
        print(f"没有轨迹：tau2 跑了 {info.get('failed_after_attempts')} 次都抛异常，"
              f"最后一次是 {info.get('error_type')}: {info.get('error')}")
        return
    print("\n轮｜模型这一轮做了什么｜生成 token｜环境返回")
    turn = 0
    for k, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        turn += 1
        n_gen = (m.get("usage") or {}).get("completion_tokens")
        warn = " ⚠ 撞上限 finish_reason=length" if finish_reason(m) == "length" else ""
        # 生成 token 是整轮的数，一轮可能打好几行（几个调用），只在这一轮的第一行写
        gen = f"{n_gen}{warn}"
        if m.get("tool_calls"):
            text = (m.get("content") or "").strip()
            if text:
                # 调用之前先写的几句话。tau2 照收，不算错，但也占生成的 token
                print(f"{turn:>2}｜（调用前先写了文字）{one_line(text, width)}｜{gen}｜")
                gen = ""
            for call in m["tool_calls"]:
                # 找到 id 对得上的那条工具返回
                result = next((r for r in msgs[k + 1:] if r.get("role") == "tool" and r.get("id") == call.get("id")), None)
                if result is None:
                    shown = "（没有返回）"
                elif result.get("error"):
                    shown = "✗ 报错：" + one_line(result.get("content"), width)
                else:
                    shown = one_line(result.get("content"), width)
                print(f"{turn:>2}｜{fmt_call(call['name'], call.get('arguments'))}｜{gen}｜{shown}")
                gen = ""
        elif STOP_TOKEN in (m.get("content") or ""):
            ending = classify_ending(sim)  # ###STOP### 只出现在收尾那一轮，按整局的收尾方式分
            if ending == "done":
                print(f"{turn:>2}｜done()，模型宣布做完｜{gen}｜结束")
                for name, arguments in dropped_calls(m):
                    print(f"{turn:>2}｜⚠ 同一轮还写了 {fmt_call(name, arguments)}，tau2 见到 done 就把它丢了｜｜没有执行")
            elif ending in NO_CALL_ENDINGS:
                # auto 协议：这一轮没写出调用，run_tau2.py 替它补了 done。模型原来写的字在 raw_data 里
                said = one_line(raw_message(m).get("content"), width) or "（一个字也没有）"
                print(f"{turn:>2}｜{ENDINGS[ending]}：没写出调用，当作结束。模型写的是：{said}｜{gen}｜结束")
            elif ending == "unknown":
                print(f"{turn:>2}｜###STOP###，没有 raw_data，分不出是调了 done 还是没写调用被当作结束｜{gen}｜结束")
            else:
                print(f"{turn:>2}｜###STOP###，结束原因 {ending}｜{gen}｜结束")
        else:
            print(f"{turn:>2}｜只写了文字，没有调用工具：{one_line(m.get('content'), width)}｜{gen}｜")

    print("\n判分：")
    note = (ri.get("info") or {}).get("note")
    if note:
        print(f"  {note}")
    basis = ri.get("reward_basis") or []
    asserts = ri.get("env_assertions") or []
    if asserts:
        counted = "计分" if "ENV_ASSERTION" in basis else "不计分"
        print(f"  终局断言（{counted}）：")
        for a in asserts:
            e = a["env_assertion"]
            mark = "✓" if a.get("met") else "✗"
            print(f"    {mark} [{SIDE.get(e['env_type'], e['env_type'])}] {fmt_call(e['func_name'], e.get('arguments'))}")
    actions = ri.get("action_checks") or []
    if actions:
        counted = "计分" if "ACTION" in basis else "这一题不计分，只作参考"
        print(f"  标准动作（{counted}）：")
        for a in actions:
            act = a["action"]
            mark = "✓" if a.get("action_match") else "✗"
            print(f"    {mark} [{SIDE.get(act['requestor'], act['requestor'])}] {fmt_call(act['name'], act.get('arguments'))}")
    db = ri.get("db_check")
    if db:
        counted = "计分" if "DB" in basis else "不计分"
        print(f"  数据库比对（{counted}）：{'✓' if db.get('db_match') else '✗'}")


def main():
    ap = argparse.ArgumentParser(description="读 tau2 的 results.json")
    ap.add_argument("results", help="results.json 或它所在的目录")
    ap.add_argument("--task", type=int, action="append", default=[], help="总表里的序号，可写多次")
    ap.add_argument("--all", action="store_true", help="每一局都打印逐轮轨迹")
    ap.add_argument("--width", type=int, default=100, help="环境返回最多显示多少字，0 表示不截")
    args = ap.parse_args()

    path, data, sims = load(args.results)
    bad = [i for i in args.task if not 0 <= i < len(sims)]
    if bad:
        sys.exit(f"--task 要写总表里的序号，在 0～{len(sims) - 1} 之间：{bad}")
    print_header(path, data)
    print_table(sims)
    picks = range(len(sims)) if args.all else args.task
    for i in picks:
        print_trajectory(i, sims[i], args.width)


if __name__ == "__main__":
    main()
