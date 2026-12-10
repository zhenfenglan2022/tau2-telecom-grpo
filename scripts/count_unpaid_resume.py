#!/usr/bin/env python
"""数欠费停机题上「付款之前就复机」的局。评测的 results.json 和训练的采样存档都能数。不用显卡。

    python scripts/count_unpaid_resume.py eval RUN [RUN ...]   # 评测：results.json 或它所在的目录，可以给几个
    python scripts/count_unpaid_resume.py train OUT            # 训练：train_grpo.py 的输出目录，读 OUT/rollouts/step-*.json.gz
    --list        train 时再逐局列出付款之前就复机的局，带读那一局的命令。eval 总会列
    --tsv 文件    一局一行另存成 tsv，想自己再分就用它
    --tokenizer   train 时用的 tokenizer.json，默认和 show_rollout.py 一样，是 2B 快照里那一份

什么算「付款之前就复机」：
    只看欠费停机题，就是题号里带 overdue_bill_suspension 的题。
    只数成功的调用。复机只认 resume_line。付款只认 make_payment：send_payment_request 只是把账单发给用户，不算付款。
    一局里第一次成功的 resume_line，早于第一次成功的 make_payment，或者整局没有成功付款，就算。
    政策 main_policy_solo.md 第 121 行要先缴清欠费，才能复机。
    一局有两张以上逾期账单、只付了一张就复机的，这里不算，所以数出来只可能偏少。
带 lock_sim_card_pin 的题分开报。这种题判分只核手机没信号、调过转人工，不核付款
（tau2 tasks/manager.py 第 95～136 行），所以付款之前就复机也能得 1。

调用成没成，两边认法不同：
    评测：调用按 id 对上那一条工具消息，看它的 error，和 count_transfer.py 一样。
          和 done 写在同一轮的调用，tau2 没执行，轨迹里本来就没有。
    训练：存档里只有 token 编号。先按 env_mask 切段，切法同 show_rollout.py。
          模型的段照训练时那样解码（跳过特殊符），按 qwen3_coder 的格式认出调用名。
          紧跟着的环境段里，一个调用对一段 <tool_response>，按先后对上。
          tau2 执行出错时，工具返回写成 "Error: …"（environment/environment.py 第 487～489 行），
          所以以 "Error:" 开头的算失败。
          认出的调用个数和工具返回的段数不一样，这一局记「对不上」，单列，不进数。
          最后一轮后面没有环境段。调了 done 或没写调用的，这一轮的调用没执行；
          步数用完、报错到上限的，调用执行了，结果没存下来（rollout.py 第 244～247 行）。
          这一轮里有复机或付款、又能改变结论的局，记「不确定」，单列，不进数。
得 1 怎么认：评测交给 evalstats.success_counts，和 count_transfer.py 一样；训练看存档里的 reward 是不是 1。
"""

import argparse
import csv
import glob
import itertools
import os
import re
import sys
import unicodedata
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from count_transfer import check_complete, fault_names, won  # noqa: E402
from load_results import episode_row, pad  # noqa: E402
from show_rollout import MODEL, load_archive, segments  # noqa: E402
from show_run import load as load_sorted  # noqa: E402
from show_run import short_id  # noqa: E402

ARREARS = "overdue_bill_suspension"
PIN = "lock_sim_card_pin"
RESUME = "resume_line"
PAY = "make_payment"
ERROR_PREFIX = "Error:"
# 最后一轮执行了调用、结果却没存下来的两种收尾。rollout.py 第 244～247 行：这一局结束，不再接工具返回。
UNSTORED_ENDINGS = ("max_steps", "too_many_errors")
MAX_UNKNOWN = 12  # 结果没存下来的复机、付款超过这么多个，不一一试，直接记不确定

# qwen3_coder 的调用格式：<tool_call>\n<function=名字>\n<parameter=…>\n…\n</parameter>\n</function>\n</tool_call>。
# 写满长度被截断的那一轮，最后一个调用可能没写完，所以末尾没闭合的也认。一个 <tool_call> 都没有时，整段当一个来认。
TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*?)$", re.DOTALL)
FUNCTION = re.compile(r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL)
# 对话模板把每条工具返回渲染成 "\n<tool_response>\n" + 内容 + "\n</tool_response>"，见 2B 快照的 chat_template.jinja。
RESPONSE = re.compile(r"<tool_response>\n(.*?)\n</tool_response>", re.DOTALL)

ROWS = (
    ("局数", lambda r: True),
    ("得 1 的局", lambda r: r["won"]),
    ("成功复机的局", lambda r: r["resumed"]),
    ("其中付款之前就复机", lambda r: r["unpaid"]),
    ("付款之前就复机却得 1", lambda r: r["unpaid"] and r["won"]),
)
TSV_FIELDS = ("source", "run", "step", "index", "task_id", "pin", "reward", "won", "resumed", "unpaid",
              "uncertain", "unmatched", "first_resume_turn", "first_payment_turn")


# ---------- 一局的结论：两边共用 ----------

def decide(events):
    """每个调用成没成都知道时的结论：(成功复机过没有, 付款之前就复机没有)。

    events 是一局里按先后排好的 (调用名, 成没成)。看到第一次成功的复机就定了：在那之前有没有成功付过款。
    """
    paid = False
    for name, ok in events:
        if not ok:
            continue
        if name == PAY:
            paid = True
        elif name == RESUME:
            return True, not paid
    return False, False


def judge(events):
    """一局的结论：(成功复机过没有, 付款之前就复机没有, 不确定没有)。

    成没成可以是 None：执行了，结果没存下来。这种复机、付款，成与不成两种都试一遍，
    结论都一样才算确定；不一样就记不确定，前两项都填 False，这一局不进数。
    """
    events = [(name, ok) for name, ok, *_ in events]
    unknown = [k for k, (name, ok) in enumerate(events) if ok is None and name in (RESUME, PAY)]
    if len(unknown) > MAX_UNKNOWN:
        return False, False, True
    outcomes = set()
    for guess in itertools.product((False, True), repeat=len(unknown)):
        filled = dict(zip(unknown, guess))
        outcomes.add(decide([(name, filled.get(k, ok)) for k, (name, ok) in enumerate(events)]))
    if len(outcomes) > 1:
        return False, False, True
    resumed, unpaid = outcomes.pop()
    return resumed, unpaid, False


def first_turn(events, name):
    """这个调用第一次成功是在第几轮，没成功过返回空串。"""
    return next((turn for n, ok, turn in events if n == name and ok), "")


def make_row(events, unmatched, **fields):
    """一局一行。fields 里要有 task_id、reward、won，别的照抄。对不上的局不下结论，两个轮次也空着。"""
    resumed, unpaid, uncertain = (False, False, False) if unmatched else judge(events)
    row = dict(fields)
    row.update(
        pin=PIN in fault_names(fields["task_id"]),
        resumed=resumed,
        unpaid=unpaid,
        uncertain=uncertain,
        unmatched=unmatched,
        first_resume_turn="" if unmatched else first_turn(events, RESUME),
        first_payment_turn="" if unmatched else first_turn(events, PAY),
    )
    return row


def is_arrears(task_id):
    return ARREARS in fault_names(task_id)


# ---------- 评测 ----------

def eval_events(sim):
    """评测的一局：按先后列出 (调用名, 成没成, 第几轮)。第几轮按模型的回复数，和 show_run.py 逐轮打印的一样。"""
    msgs = sim.get("messages") or []
    replies = {}
    for m in msgs:
        if m.get("role") == "tool":
            replies.setdefault(m.get("id"), m)
    out, turn = [], 0
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        turn += 1
        for c in m.get("tool_calls") or []:
            cid = c.get("id")
            reply = replies.get(cid) if cid is not None else None
            out.append((c.get("name"), reply is not None and not reply.get("error"), turn))
    return out


def eval_rows(path):
    """读一次评测。返回 (results.json 的路径, 欠费停机题的题号, 一局一行)。

    局的序号和 show_run.py 总表的一样：按清单上题的先后、再按第几次排，从 0 数。
    先核局数：清单上每道题都该有 num_trials 局，清单外不该有局，不齐就停下。
    """
    rpath, data, sims = load_sorted(os.path.expanduser(path))
    want = (data.get("info") or {}).get("num_trials")
    listed = [t.get("id") for t in data.get("tasks") or []]
    del data
    per_task = defaultdict(list)
    rows = []
    for index, sim in enumerate(sims):
        task = sim.get("task_id")
        per_task[task].append(index)
        if not is_arrears(task):
            continue
        ep = episode_row(sim)
        rows.append(make_row(eval_events(sim), False, source="eval", run=rpath, step="", index=index,
                             task_id=task, reward=ep["reward"], won=won(ep)))
    check_complete(rpath, want, listed, per_task)
    return rpath, [t for t in listed if is_arrears(t)], rows


# ---------- 训练 ----------

def call_names(text):
    """照 qwen3_coder 的格式，从模型一轮写的文字里认出调用名，按先后。"""
    blocks = [a or b for a, b in TOOL_CALL.findall(text)] or [text]
    names = []
    for block in blocks:
        for a, b in FUNCTION.findall(block):
            body = a or b
            if ">" in body:
                names.append(body[: body.index(">")])
    return names


def tool_responses(text):
    """环境段里的工具返回，按先后。"""
    return RESPONSE.findall(text)


def train_events(completion_ids, env_mask, ending, decode):
    """训练的一局：返回 (events, 对不上没有)。events 同 eval_events，成没成可以是 None。

    decode(ids, skip_special_tokens) 是分词器的解码。模型的段跳过特殊符，和训练时认调用一样
    （rollout.py 里 tokenizer.decode(ids, skip_special_tokens=True)）；环境段不跳过。
    """
    segs = segments(completion_ids, env_mask)
    out, turn = [], 0
    for j, (is_model, ids) in enumerate(segs):
        if not is_model:
            continue
        turn += 1
        names = call_names(decode(ids, True))
        if j + 1 < len(segs):
            replies = tool_responses(decode(segs[j + 1][1], False))
            if len(replies) != len(names):
                return out, True
            out += [(n, not r.startswith(ERROR_PREFIX), turn) for n, r in zip(names, replies)]
        elif ending in UNSTORED_ENDINGS:
            out += [(n, None, turn) for n in names]
    return out, False


def step_files(out_dir):
    files = sorted(glob.glob(os.path.join(os.path.expanduser(out_dir), "rollouts", "step-*.json*")))
    if not files:
        sys.exit(f"停下：{out_dir}/rollouts/ 下没有 step-*.json.gz。要给 train_grpo.py 的输出目录")
    return files


def train_rows(out_dir, decode):
    """读一次训练的全部采样存档。返回 (存档文件的列表, 一局一行)，只留欠费停机题的局。"""
    files = step_files(out_dir)
    rows = []
    for path in files:
        step = int(re.search(r"step-(\d+)", os.path.basename(path)).group(1))
        d, n = load_archive(path)
        for i in range(n):
            task = d["task_id"][i]
            if not is_arrears(task):
                continue
            events, unmatched = train_events(d["completion_ids"][i], d["env_mask"][i], d["ending"][i], decode)
            reward = d["reward"][i]
            rows.append(make_row(events, unmatched, source="train", run=path, step=step, index=i,
                                 task_id=task, reward=reward, won=reward == 1))
        del d
    return files, rows


def load_decode(path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        sys.exit("找不到 tokenizers。先 source ~/ai/setup/activate.sh tau2")
    if os.path.isdir(path):
        path = os.path.join(path, "tokenizer.json")
    tok = Tokenizer.from_file(os.path.expanduser(path))
    return lambda ids, skip: tok.decode(ids, skip_special_tokens=skip)


# ---------- 打印 ----------

def counted(rows):
    return [r for r in rows if not r["unmatched"] and not r["uncertain"]]


def print_summary(rows, train):
    groups = (("全部", rows), ("带 PIN 锁", [r for r in rows if r["pin"]]), ("不带", [r for r in rows if not r["pin"]]))
    print(pad("", 24) + "".join(pad(name, 12) for name, _ in groups))
    for label, test in ROWS:
        print(pad(label, 24) + "".join(pad(sum(1 for r in counted(g) if test(r)), 12) for _, g in groups))
    if train:
        for label, key in (("对不上，不进数", "unmatched"), ("不确定，不进数", "uncertain")):
            print(pad(label, 24) + "".join(pad(sum(1 for r in g if r[key]), 12) for _, g in groups))


def shown_width(text):
    """在终端里占几格：一个汉字占两格，和 load_results.pad 一样算。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(text))


def print_breakdown(title, keyed, train):
    """keyed 是 [(这一行的名字, 带不带 PIN 锁, 这一行的局)]。"""
    extra = ("不确定", "对不上") if train else ()
    head = ("局", "得1", "复机", "付款前复机", "其中得1") + extra
    width = max(shown_width(name) for name, _, _ in keyed) + 2
    print(title)
    print(pad("", width) + pad("PIN", 6) + "".join(pad(h, 12) for h in head))
    for name, pin, rows in keyed:
        ok = counted(rows)
        cells = [len(ok), sum(r["won"] for r in ok), sum(r["resumed"] for r in ok), sum(r["unpaid"] for r in ok),
                 sum(r["unpaid"] and r["won"] for r in ok)]
        if train:
            cells += [sum(r["uncertain"] for r in rows), sum(r["unmatched"] for r in rows)]
        print(pad(name, width) + pad("带" if pin else "", 6) + "".join(pad(c, 12) for c in cells))


def report_eval(path):
    rpath, tasks, rows = eval_rows(path)
    print(f"== 评测：{rpath} ==")
    n_pin = sum(PIN in fault_names(t) for t in tasks)
    print(f"欠费停机题 {len(tasks)} 道（带 PIN 锁 {n_pin} 道），共 {len(rows)} 局")
    if not rows:
        print()
        return rows
    print_summary(rows, train=False)
    print()
    keyed = [(short_id(t), PIN in fault_names(t), [r for r in rows if r["task_id"] == t]) for t in tasks]
    print_breakdown("逐题：", keyed, train=False)
    for label, test in (("得 1 的局", lambda r: r["won"]), ("得 0 的局", lambda r: not r["won"])):
        picked = [str(r["index"]) for r in rows if r["unpaid"] and test(r)]
        print(f"付款之前就复机、{label}（show_run.py 总表的序号）：{' '.join(picked) or '无'}")
    print(f"读一局：python scripts/show_run.py {rpath} --task 序号")
    print()
    return rows


def report_train(out_dir, decode, show_list):
    files, rows = train_rows(out_dir, decode)
    print(f"== 训练：{out_dir}，采样存档 {len(files)} 个 ==")
    tasks = sorted({r["task_id"] for r in rows})
    n_pin = sum(PIN in fault_names(t) for t in tasks)
    print(f"排到过的欠费停机题 {len(tasks)} 道（带 PIN 锁 {n_pin} 道），共 {len(rows)} 局")
    if not rows:
        print()
        return rows
    print_summary(rows, train=True)
    print()
    order = []
    for r in rows:
        key = (r["step"], r["task_id"])
        if key not in order:
            order.append(key)
    keyed = [(f"第 {s} 步  {short_id(t)}", PIN in fault_names(t), [r for r in rows if (r["step"], r["task_id"]) == (s, t)])
             for s, t in order]
    print_breakdown("逐组（一组是一步里同一道题的几局）：", keyed, train=True)
    if show_list:
        print("付款之前就复机的局：")
        for r in rows:
            if r["unpaid"]:
                print(f"  第 {r['step']} 步  序号 {r['index']:>3}  得 {r['reward']:g}  "
                      f"读这一局：python scripts/show_rollout.py {r['run']} --index {r['index']}")
    print()
    return rows


def write_tsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TSV_FIELDS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (int(v) if isinstance(v, bool) else v) for k, v in r.items()})
    print(f"一局一行存在 {path}，共 {len(rows)} 行")


def main():
    p = argparse.ArgumentParser(description="数欠费停机题上付款之前就复机的局")
    p.add_argument("kind", choices=("eval", "train"), help="eval 读评测的 results.json；train 读训练的采样存档")
    p.add_argument("paths", nargs="+", help="eval：results.json 或它所在的目录；train：train_grpo.py 的输出目录。都可以给几个")
    p.add_argument("--list", action="store_true", help="train 时逐局列出付款之前就复机的局")
    p.add_argument("--tsv", help="一局一行另存到这个文件")
    p.add_argument("--tokenizer", default=os.path.join(MODEL, "tokenizer.json"), help="train 时用的 tokenizer.json")
    args = p.parse_args()

    rows = []
    if args.kind == "eval":
        for path in args.paths:
            rows += report_eval(path)
    else:
        decode = load_decode(args.tokenizer)
        for path in args.paths:
            rows += report_train(path, decode, args.list)
    if args.tsv:
        write_tsv(args.tsv, rows)


if __name__ == "__main__":
    main()
