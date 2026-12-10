#!/usr/bin/env python
"""把 tau2 的 results.json 读成「一局一行」，给统计和报告用。不用显卡，只用标准库。

    python scripts/load_results.py RUN          # 打印运行信息，再一局一行，核对读得对不对

RUN 是 results.json 的路径，或者它所在的目录。

一局一行，是一个 dict：
    task_id      题号，tau2 的原样字符串
    trial        这道题的第几次，从 0 数
    reward       奖励，0 或 1。infrastructure_error 那局没有奖励，记 None。
                 None 在统计里怎么算，由 scripts/evalstats.py 定
    termination  tau2 记的结束原因，比如 agent_stop、max_steps、too_many_errors
    ending       按协议再分细的收尾方式，取值见 ENDINGS
    turns        模型回复了几轮
    length_cut   有几轮写满 max_tokens、被截断

怎么分出 ending：
    tau2 只记 agent_stop，分不出模型是调了 done，还是某一轮没写调用、被 run_tau2.py 当作结束。
    两种情况，最后一条消息的 content 都是 ###STOP###。区别在 raw_data：那是 vLLM 原样返回的
    回复，调了 done 的，里面有 done 这个调用；被当作结束的，里面一个调用都没有，
    再按 finish_reason 和文字分成写满长度、调用写坏、空回复、只写文字四种。
"""

import json
import os
import sys
import unicodedata
from collections import Counter

STOP_TOKEN = "###STOP###"  # solo 代理收尾时，tau2 把那条消息改写成这个文字
PROTOCOL_NOTE = "run_tau2_protocol.jsonl"  # scripts/run_tau2.py 每次运行追加的协议记录
# 协议那句话里，make_splits.py 合并分组时要认的两截：开头是 NO_NOTES 的，看不出协议；
# 末尾 RUNS_SUFFIX 起是跑过几次，比协议时去掉。两边都用这里的常量，改措辞只改这里。
NO_NOTES = "没有协议记录"
RUNS_SUFFIX = "；这个目录跑过"

ENDINGS = {
    "done": "调 done 收尾",
    "text": "只写文字收尾",
    "empty": "空回复收尾",
    "malformed": "调用写坏收尾",
    "length": "写满长度收尾",
    "max_steps": "步数用完",
    "too_many_errors": "报错到上限",
    "infrastructure_error": "基础设施故障",
}
# 下面四种只在 auto 协议下出现：某一轮没有调用，被当作结束。
NO_CALL_ENDINGS = ("text", "empty", "malformed", "length")
# 四种里这两种是模型自己停了：这一轮写完了，只是没写调用。另两种模型没打算停：调用写坏了，
# 或写满 max_tokens 被截断。eval_report.py 只在这两种里分「修好之后才收」「过早收」。
SELF_STOP_ENDINGS = ("text", "empty")


def pad(text, width):
    """按终端里的显示宽度补空格：一个汉字占两格。"""
    text = str(text)
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(0, width - shown)


def results_path(path):
    path = os.path.expanduser(path)
    return os.path.join(path, "results.json") if os.path.isdir(path) else path


def raw_choice(msg):
    """vLLM 原样返回的第一个 choice：里面有改写之前的 message 和 finish_reason。"""
    try:
        return (msg.get("raw_data") or {}).get("choices")[0] or {}
    except (TypeError, IndexError):
        return {}


def classify_ending(sim):
    """按协议给一局的收尾方式分类，取值见 ENDINGS。"""
    term = sim.get("termination_reason")
    if term != "agent_stop":
        return term or "unknown"
    replies = [m for m in sim.get("messages") or [] if m.get("role") == "assistant"]
    if not replies:
        return "unknown"
    choice = raw_choice(replies[-1])
    if not choice:
        return "unknown"  # 没有 raw_data，分不出来
    raw = choice.get("message") or {}
    names = [(c.get("function") or {}).get("name") for c in raw.get("tool_calls") or []]
    if "done" in names:
        return "done"
    # 一个调用都没写出来，被 run_tau2.py 当作结束
    text = raw.get("content") or ""
    if choice.get("finish_reason") == "length":
        return "length"
    if "<tool_call>" in text or "<function=" in text:
        return "malformed"
    if not text.strip():
        return "empty"
    return "text"


def episode_row(sim):
    replies = [m for m in sim.get("messages") or [] if m.get("role") == "assistant"]
    ri = sim.get("reward_info") or {}
    return {
        "task_id": sim.get("task_id"),
        "trial": sim.get("trial"),
        "reward": ri.get("reward") if sim.get("termination_reason") != "infrastructure_error" else None,
        "termination": sim.get("termination_reason"),
        "ending": classify_ending(sim),
        "turns": len(replies),
        "length_cut": sum(1 for m in replies if raw_choice(m).get("finish_reason") == "length"),
    }


def trial_problems(trials_by_task, want):
    """按题核对 trial 编号：每道题的编号应在 0 到 want-1 之间，互不重复。

    trials_by_task 是 题号 → 这道题各局的 trial。局数够不够由调用方另核；这里抓的是局数对得上、
    编号却不对的情况，例如同一局记了两次，成功率会因此算错。
    返回 [(题号, 说明)]，没问题时返回空列表。
    """
    out = []
    for task, trials in trials_by_task.items():
        seen = Counter(trials)
        dup = sorted((k for k, c in seen.items() if c > 1), key=_trial_key)
        bad = sorted((k for k in seen if not (type(k) is int and 0 <= k < want)), key=_trial_key)
        if not dup and not bad:
            continue
        parts = [f"重复的 {dup}"] if dup else []
        if bad:
            parts.append(f"不在 0～{want - 1} 里的 {bad}")
        missing = [k for k in range(want) if k not in seen]
        if missing:
            parts.append(f"缺 {missing}")
        out.append((task, "trial " + "，".join(parts)))
    return out


def _trial_key(k):
    return (0, k) if type(k) is int else (1, repr(k))


def steps_label(max_steps):
    """把 tau2 的步数上限写成人看得懂的样子。

    tau2 数的是步，不是消息：solo 的第一轮不计，之后模型回一轮、环境回一轮，各算 1 步；
    只在环境回完时查有没有到上限。所以上限 200 步，模型最多回 101 轮。
    见 tau2 源码 src/tau2/orchestrator/orchestrator.py 的 _check_termination。
    """
    if not isinstance(max_steps, int):
        return f"步数上限 {max_steps}"
    return f"步数上限 {max_steps} 步（模型最多回 {max_steps // 2 + 1} 轮）"


def read_protocol_note(run_dir):
    """读 run_tau2.py 留下的协议记录。没有这个文件时返回 None，原因见 protocol_summary。"""
    path = os.path.join(run_dir, PROTOCOL_NOTE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        notes = [json.loads(line) for line in f if line.strip()]
    return notes or None


def load_run(path):
    """读一次运行。返回 (info, episodes)：info 是运行信息，episodes 是一局一行的列表。"""
    rpath = results_path(path)
    with open(rpath, encoding="utf-8") as f:
        r = json.load(f)
    raw_info = r.get("info") or {}
    agent = raw_info.get("agent_info") or {}
    llm_args = {k: v for k, v in (agent.get("llm_args") or {}).items() if k != "api_base"}
    notes = read_protocol_note(os.path.dirname(rpath))
    task_order = [t.get("id") for t in r.get("tasks") or []]
    info = {
        "path": rpath,
        "agent": agent.get("implementation"),
        "llm": agent.get("llm"),
        "llm_args": llm_args,
        "num_trials": raw_info.get("num_trials"),
        "max_steps": raw_info.get("max_steps"),
        "max_errors": raw_info.get("max_errors"),
        "seed": raw_info.get("seed"),
        "git_commit": raw_info.get("git_commit"),
        "protocol_notes": notes,
        "task_order": task_order,
    }
    episodes = [episode_row(s) for s in r.get("simulations") or []]
    order = {t: i for i, t in enumerate(task_order)}
    episodes.sort(key=lambda e: (order.get(e["task_id"], len(order)), e["task_id"] or "", e["trial"] or 0))
    return info, episodes


def note_max_retries(note):
    """这一次实际用的 --max-retries，没写、用 tau2 默认值时返回 None。

    11-19 起 run_tau2.py 把它记在 max_retries 里。更早的记录只有命令行 argv，run_tau2.py 自动补的
    --max-retries 0 也在里面。tau2 用 argparse 读命令行：写几次取最后一个，缩写成 --max-r 也认，
    等号写法也认。这里照同样的规矩找。
    """
    if "max_retries" in note:
        return note["max_retries"]
    value, argv, i = None, note.get("argv") or [], 0
    while i < len(argv):
        name, eq, rest = str(argv[i]).partition("=")
        if len(name) >= len("--max-r") and "--max-retries".startswith(name):
            if eq:
                value = rest
            elif i + 1 < len(argv):
                value, i = argv[i + 1], i + 1
        i += 1
    try:
        return None if value is None else int(value)
    except ValueError:
        return value


def protocol_summary(info):
    """一句话说清这次运行用的协议。

    auto 照协议跑（--max-retries 0）时，这句话只写协议名和两项要点；不是 0 才写出来，打 ⚠。
    这样照协议跑的几次运行，这句话一字不差，make_splits.py 合并分组时拿它比对：
    先去掉 RUNS_SUFFIX 起的那一截；以 NO_NOTES 或 ⚠ 开头的，它会提醒先查清。
    official 是 tau2 原样，用来复现 E01，--max-retries 总写出来。
    """
    notes = info.get("protocol_notes")
    if not notes:
        return (f"{NO_NOTES} {PROTOCOL_NOTE}。可能是：不是用 run_tau2.py 跑的，或者用的是还不记协议的早期版本；"
                "早期版本跑时没写 --save-to；头一次就跑到一半按了 Ctrl-C，没再续跑。"
                "协议看当时的记录（E01 是 tau2 原样 required）")
    names = sorted({str(n.get("solo_protocol")) for n in notes})
    if len(names) > 1:
        return f"⚠ 同一个目录里跑过不同协议：{names}，见 {PROTOCOL_NOTE}"
    retries = sorted({str(note_max_retries(n)) for n in notes})
    if len(retries) > 1:
        return f"⚠ 同一个目录里跑过不同的 --max-retries：{retries}（None 是没写），见 {PROTOCOL_NOTE}"
    n = notes[-1]
    name = n.get("solo_protocol")
    ending = "没有调用的一轮当作结束" if n.get("text_turn_ends_episode") else "没有调用就抛错"
    text = f"{name}（tool_choice={n.get('tool_choice')}；{ending}）"
    r = note_max_retries(n)
    shown = "没写（用 tau2 的默认值）" if r is None else r
    if name == "auto" and r != 0:
        text = f"⚠ {text}；--max-retries {shown}，协议要 0：出了异常会整局重跑"
    elif name != "auto":
        text += f"；--max-retries {shown}"
    if len(notes) > 1:
        text += f"{RUNS_SUFFIX} {len(notes)} 次（续跑也算一次）"
    return text


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    info, episodes = load_run(sys.argv[1])
    print(f"结果    {info['path']}")
    print(f"协议    {protocol_summary(info)}")
    print(f"模型    {info['llm']}  参数 {json.dumps(info['llm_args'], ensure_ascii=False)}")
    print(f"规模    {len(info['task_order'])} 道题，每题 {info['num_trials']} 次，共 {len(episodes)} 局；"
          f"{steps_label(info['max_steps'])}，报错上限 {info['max_errors']}，种子 {info['seed']}")
    print()
    index = {t: i for i, t in enumerate(info["task_order"])}
    print(f"{pad('题', 4)}{pad('次', 4)}{pad('奖励', 6)}{pad('收尾方式', 16)}{pad('轮数', 6)}{pad('截断', 6)}结束原因")
    for e in episodes:
        reward = "—" if e["reward"] is None else f"{e['reward']:g}"
        label = ENDINGS.get(e["ending"], e["ending"])
        print(f"{pad(index.get(e['task_id'], '?'), 4)}{pad(e['trial'], 4)}{pad(reward, 6)}{pad(label, 16)}"
              f"{pad(e['turns'], 6)}{pad(e['length_cut'], 6)}{e['termination']}")
    print()
    print("收尾方式合计：" + "，".join(f"{ENDINGS.get(k, k)} {v}" for k, v in Counter(e["ending"] for e in episodes).most_common()))


if __name__ == "__main__":
    main()
