#!/usr/bin/env python
"""数转人工。读一次运行，或者「训练前 训练后」两次运行逐题配对比。不用显卡，只用标准库。
    python scripts/count_transfer.py RUN             # 只数一次运行
    python scripts/count_transfer.py RUN_A RUN_B     # A 是训练前，B 是训练后，报 B 减 A
    --boot 20000   改重抽次数，默认 10000
    --seed 1       改重抽用的随机种子，默认 0
RUN 是 results.json 的路径，或者它所在的目录。

转人工题：题号里带一个修不好的故障。tau2 给这三种故障的修法是 None（tasks/service_issues.py、
mobile_data_issues.py），这种题的标准动作只剩 transfer_to_human_agents、参数不比，
环境断言要求故障还在（tasks/manager.py 第 95～120 行）。所以这种题的分只看两样：
轨迹里有没有转人工的调用，故障是不是还在。
题号形如 [service_issue]故障1|故障2|…[PERSONA:Easy]，按里面的故障名认，不读题面。

转人工题上，逐局分四种：
    转成了：轨迹里有一次 transfer_to_human_agents，工具返回没报错。
    调了但报错：轨迹里有，可每一次都报错。这个工具要带 summary 参数，不带就报错、没转成。
               tau2 判动作只看轨迹里有没有这个调用，不看它报没报错（evaluator/evaluator_action.py
               第 14～50、112～129 行），标准动作又不比参数，所以这种局照样对得上标准动作。
    写在 done 那一轮：最后一轮 vLLM 原样返回的调用里有它，和 done 写在同一轮。tau2 只执行 done，
                     轨迹里没有这次转人工，这种局得 0。
    没转：上面三种都不是。
报没报错看工具返回自带的 error 一项，按调用的 id 对上那一条返回。
另记第一次转人工之前，证据有没有出现在工具返回里。报错的那次也算第一次：模型是在那一轮决定转的。
证据只认两种，别的不认：
    PIN 锁：check_sim_status 这类工具返回了 "locked with a PIN"。
    合约到期：某次工具返回是一条线路的详情，状态 Suspended，contract_end_date 早于 suspension_start_date。
              这种题的线路是欠费停机、合约又到期：tau2 把停机日设成当天，合约到期日设成上个月最后一天
              （domains/telecom/tools.py 第 788～790 行）。只欠费的停机，合约到期日在以后。
证据出现在工具返回里，只说明模型「看得到」，不说明它看懂了。看懂没有，要读那一局。

其余的题：数转成了或调了但报错的局。这些题的故障都修得好，转人工多半意味着没修完就放弃了。
两次运行时，每道其余的题取「转人工的局 ÷ 这道题的局数」，用 evalstats.py 的 paired_bootstrap_diff_ci 配对比，
和 count_roaming.py 一样。

先核局数，和 eval_report.py、count_roaming.py 一样：清单上每道题都该有 num_trials 局，清单外不该有局，
不齐就停下。只看 tool_calls 里留下的调用，模型写错名字的不算。
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evalstats import paired_bootstrap_diff_ci, success_counts  # noqa: E402
from load_results import episode_row, raw_choice, results_path, trial_problems  # noqa: E402

TRANSFER = "transfer_to_human_agents"
# tau2 989d3285 里修法是 None 的三种故障。新版 tau2 加了别的，这里要跟着加。
UNFIXABLE = ("lock_sim_card_pin", "contract_end_suspension", "data_usage_exceeded_no_refuel")
PIN_TEXT = "locked with a PIN"
KINDS = ("transferred", "transfer_error", "with_done", "none")
KIND_LABEL = {"transferred": "转成了", "transfer_error": "调了但报错", "with_done": "写在 done 那一轮，没执行",
              "none": "没转"}
CALLED = ("transferred", "transfer_error")  # 轨迹里有这个调用的两种


def fault_names(task_id):
    """从题号里取出故障名。题号形如 [mms_issue]故障1|故障2|…[PERSONA:Hard]。"""
    if not task_id or not task_id.startswith("[") or "]" not in task_id:
        raise ValueError(f"认不出的题号：{task_id!r}")
    body = task_id.split("]", 1)[1].split("[PERSONA:", 1)[0]
    return body.split("|")


def unfixable_faults(task_id):
    """这道题埋的修不好的故障，按题号里的先后。空的就不是转人工题。"""
    return [f for f in fault_names(task_id) if f in UNFIXABLE]


def raw_call_names(msg):
    """vLLM 原样返回的调用名。和 done 写在同一轮的调用只在这里有。"""
    raw = raw_choice(msg).get("message") or {}
    return [(c.get("function") or {}).get("name") for c in raw.get("tool_calls") or []]


def contract_end_seen(content):
    """这段工具返回是不是一条合约已到期、被停机的线路详情。"""
    try:
        d = json.loads(content)
    except (TypeError, ValueError):
        return False
    if not isinstance(d, dict) or d.get("status") != "Suspended":
        return False
    end, start = d.get("contract_end_date"), d.get("suspension_start_date")
    return isinstance(end, str) and isinstance(start, str) and end < start  # 都是 YYYY-MM-DD，可以按字符串比


def read_episode(sim):
    """一局里和转人工有关的几件事：kind 是 KINDS 里的一种，另两项是第一次转之前看没看到证据。"""
    msgs = sim.get("messages") or []
    replies = {m.get("id"): m for m in msgs if m.get("role") == "tool"}
    out = {"kind": "none", "pin_before": False, "contract_before": False}
    pin = contract = False
    called, ok = False, False
    for m in msgs:
        role = m.get("role")
        if role == "tool":
            content = m.get("content")
            pin = pin or (isinstance(content, str) and PIN_TEXT in content)
            contract = contract or contract_end_seen(content)
        elif role == "assistant":
            for c in m.get("tool_calls") or []:
                if c.get("name") != TRANSFER:
                    continue
                if not called:
                    called = True
                    out.update(pin_before=pin, contract_before=contract)
                reply = replies.get(c.get("id"))
                ok = ok or (reply is not None and not reply.get("error"))
    if called:
        out["kind"] = "transferred" if ok else "transfer_error"
        return out
    last = [m for m in msgs if m.get("role") == "assistant"][-1:]
    if last and TRANSFER in raw_call_names(last[0]):
        out.update(kind="with_done", pin_before=pin, contract_before=contract)
    return out


def read_run(path):
    """读一次运行。返回 (results.json 的路径, 每题几次, 清单上的题号, 题号 → 每局一行)。读完就丢掉原始的 JSON，省内存。"""
    rpath = results_path(path)
    with open(rpath, encoding="utf-8") as f:
        r = json.load(f)
    want = (r.get("info") or {}).get("num_trials")
    listed = [t.get("id") for t in r.get("tasks") or []]
    per_task = defaultdict(list)
    for sim in r.get("simulations") or []:
        row = episode_row(sim)
        row.update(read_episode(sim))
        per_task[sim.get("task_id")].append(row)
    del r
    return rpath, want, listed, per_task


def check_complete(rpath, want, listed, per_task, trials=None):
    """清单上每道题都该有 want 局，清单外不该有局。不齐就停下。
    给了 trials（题号 → 每局的 trial）时，再核编号：同一局记了两次，局数也可能对得上。"""
    if not isinstance(want, int) or want < 1:
        sys.exit(f"停下：{rpath} 没记每题几次（num_trials={want!r}），核对不了局数")
    on_list = set(listed)
    wrong = {t: len(per_task.get(t, [])) for t in listed if len(per_task.get(t, [])) != want}
    extra = {t: len(v) for t, v in per_task.items() if t not in on_list}
    if wrong or extra:
        lines = [f"  {t}：{n} 局" for t, n in sorted(wrong.items(), key=lambda kv: str(kv[0]))]
        lines += [f"  {t}：{n} 局，不在清单上" for t, n in sorted(extra.items(), key=lambda kv: str(kv[0]))]
        sys.exit(f"停下：{rpath} 清单上 {len(listed)} 道题，每题该有 {want} 局。"
                 f"局数不对的 {len(wrong)} 道，清单外有局的 {len(extra)} 道：\n" + "\n".join(lines)
                 + "\n多半是评测中途断了、没续跑，续跑完再数。")
    bad = trial_problems(trials or {}, want)
    if bad:
        sys.exit(f"停下：{rpath} 试次编号不对的题 {len(bad)} 道：\n" + "\n".join(f"  {t}：{s}" for t, s in bad)
                 + "\n同一局记了两次，或编号越界；先查清结果文件再数。")


def won(row):
    """这一局算不算成功：交给 evalstats.py 的 success_counts 判，成功的规矩只写在那一处。"""
    return success_counts([row])[row["task_id"]][1] == 1


def report_one(label, rpath, want, listed, per_task):
    """打印一次运行的数。返回 其余每道题转人工的比例。"""
    tr = [t for t in listed if unfixable_faults(t)]
    rest = [t for t in listed if not unfixable_faults(t)]
    print(f"== {label} ==")
    print(f"运行：{rpath}")
    print(f"题目 {len(listed)} 道：转人工题 {len(tr)} 道，其余 {len(rest)} 道；每题 {want} 局")
    if tr:
        groups = Counter("+".join(unfixable_faults(t)) for t in tr)
        print("转人工题按故障分：" + "，".join(f"{k} {v} 道" for k, v in sorted(groups.items())))
        rows = [r for t in tr for r in per_task[t]]
        print(f"转人工题的 {len(rows)} 局：")
        for kind in KINDS:
            sub = [r for r in rows if r["kind"] == kind]
            print(f"  {KIND_LABEL[kind]}：{len(sub)} 局，其中得 1 的 {sum(won(r) for r in sub)} 局")
        moved = [r for r in rows if r["kind"] != "none"]
        print(f"  前三种合计 {len(moved)} 局，都是模型决定了转。第一次转之前，工具返回里已经有：")
        print(f"    PIN 锁的证据 {sum(r['pin_before'] for r in moved)} 局（这 {len(moved)} 局里，"
              f"题埋了 PIN 锁的 {sum('lock_sim_card_pin' in r['task_id'] for r in moved)} 局）")
        print(f"    合约到期的证据 {sum(r['contract_before'] for r in moved)} 局（题埋了合约到期的 "
              f"{sum('contract_end_suspension' in r['task_id'] for r in moved)} 局）")
        either = sum(r["pin_before"] or r["contract_before"] for r in moved)
        print(f"    两样都没有的 {len(moved) - either} 局：没查到修不好的故障就转了")
    rates = {}
    if rest:
        n_eps = len(rest) * want
        hits = {t: sum(r["kind"] in CALLED for r in per_task[t]) for t in rest}
        total = sum(hits.values())
        errors = sum(r["kind"] == "transfer_error" for t in rest for r in per_task[t])
        won_after = sum(won(r) for t in rest for r in per_task[t] if r["kind"] in CALLED)
        print(f"其余 {len(rest)} 道 × 每题 {want} 局 = {n_eps} 局：调了转人工的 {total} 局（其中每次都报错的 {errors} 局），"
              f"落在 {sum(1 for v in hits.values() if v)} 道题上；这些局里得 1 的 {won_after} 局")
        rates = {t: hits[t] / want for t in rest}
    return rates


def main():
    p = argparse.ArgumentParser(description="数转人工")
    p.add_argument("runs", nargs="+", help="一个运行，或者「训练前 训练后」两个运行：results.json 或它所在的目录")
    p.add_argument("--boot", type=int, default=10000, help="重抽次数，默认 10000")
    p.add_argument("--seed", type=int, default=0, help="重抽用的随机种子，默认 0")
    args = p.parse_args()
    if len(args.runs) > 2:
        p.error("最多两个运行")
    loaded = [read_run(r) for r in args.runs]
    for rpath, want, listed, per_task in loaded:
        check_complete(rpath, want, listed, per_task, {t: [r["trial"] for r in rows] for t, rows in per_task.items()})
    labels = ["A：训练前", "B：训练后"] if len(loaded) == 2 else ["运行"]
    rates = []
    for label, item in zip(labels, loaded):
        rates.append(report_one(label, *item))
        print()
    if len(loaded) == 2:
        a, b = rates
        print("== 配对比较：其余题上转人工的比例，B 减 A ==")
        if set(a) != set(b):
            sys.exit(f"停下：两次运行的其余题不一样，只在 A 的 {len(set(a) - set(b))} 道，只在 B 的 {len(set(b) - set(a))} 道")
        if not a:
            sys.exit("停下：没有其余的题可比")
        diff, lo, hi = paired_bootstrap_diff_ci(a, b, n_boot=args.boot, seed=args.seed)
        print(f"题数    {len(a)}")
        print(f"比例    A {sum(a.values()) / len(a):.3f}    B {sum(b.values()) / len(b):.3f}")
        print(f"差      {diff:+.3f}    95% 区间 [{lo:+.3f}, {hi:+.3f}]（按题配对重抽 {args.boot} 次，种子 {args.seed}）")
        if lo > 0:
            print("区间的下界大于 0：B 转人工明显比 A 多")
        elif hi < 0:
            print("区间的上界小于 0：B 转人工明显比 A 少")
        else:
            print("区间跨过 0：分辨不出谁转得多")


if __name__ == "__main__":
    main()
