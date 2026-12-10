#!/usr/bin/env python
"""把 telecom 的题打印成人能读的样子。不用显卡，无卡模式就能跑。

取题走的是 `tau2 run` 的同一条路：先按 tasks.json 的先后筛出这个划分的题，
再换上英文语言包里审过的版本。tau2 989d3285 上，train 有 27 题被换过，换的是人名和开局数据；
判分条件变没变，脚本每次和原版比，打在换过的题上。所以这里打印的，就是跑的时候模型真正拿到的题；
序号也和跑题顺序一致，train 的前 5 题就是 `--num-tasks 5` 会跑的那 5 道。

    python scripts/show_task.py --list              # 列出 train 划分的全部题，一题一行
    python scripts/show_task.py 0 4                 # 打印 train 的第 0、4 题
    python scripts/show_task.py --id '[service_issue]...[PERSONA:Easy]'
    python scripts/show_task.py 4 --prompt          # 再渲染第一次请求、数 token，演示不补用户消息会怎样
    python scripts/show_task.py 4 --prompt --save-prompt logs/prompt-task4.txt   # 渲染出的整段另存
"""

import argparse
import json
import os
import sys
from collections import Counter

# 和 run_tau2.py 一样：别让 litellm 在 import 时联网拉价格表。
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

MODEL_DIR = os.path.expanduser(
    "~/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"
)
NEUTRAL_USER_MESSAGE = "Please resolve the ticket."  # 和 run_tau2.py 里的一致

# env_type、requestor 表示这个函数作用在哪一边：运营商后台的数据库，还是用户手里的手机。
SIDE = {"assistant": "后台", "user": "手机"}


def side(x):
    """tau2 里这类字段有的是枚举、有的是字符串，统一取出字符串再翻译。"""
    x = getattr(x, "value", x)
    return SIDE.get(x, x)


def parse_id(task_id):
    """'[mobile_data_issue]a|b[PERSONA:Easy]' 拆成 ('mobile_data_issue', ['a', 'b'], 'Easy')。"""
    category, rest = task_id[1:].split("]", 1)
    faults, persona = rest.rsplit("[PERSONA:", 1)
    return category, faults.split("|"), persona.rstrip("]")


def fmt_call(name, arguments):
    inner = ", ".join(f"{k}={v!r}" for k, v in (arguments or {}).items())
    return f"{name}({inner})"


def run_config(split):
    """和 `tau2 run --domain telecom --agent llm_agent_solo --user dummy_user` 等价的运行配置。"""
    from tau2.data_model.simulation import TextRunConfig

    return TextRunConfig(domain="telecom", agent="llm_agent_solo", llm_agent="unused",
                         user="dummy_user", task_split_name=split)


def load_split(split):
    """照 `tau2 run` 取题：tasks.json 里这个划分的题，再换上语言包里审过的版本。"""
    from tau2.multilingual.runtime import load_run_language
    from tau2.runner.helpers import select_run_tasks

    config = run_config(split)
    return select_run_tasks(config, load_run_language(config))


def replaced_ids(split, tasks):
    """哪些题被语言包换过：和 tasks.json 里的原版逐题比工单、开局状态和判分条件。

    返回 {题号: 判分条件变没变}，只含换过的题。判分条件每次照比，不照哪一版 tau2 的结果写死。
    """
    from tau2.domains.telecom.environment import get_tasks

    plain = {t.id: t for t in get_tasks(split)}
    out = {}
    for t in tasks:
        p = plain[t.id]
        rescored = t.evaluation_criteria != p.evaluation_criteria
        if rescored or t.ticket != p.ticket or t.initial_state != p.initial_state:
            out[t.id] = rescored
    return out


def print_list(tasks, split, replaced):
    print(f"{split} 划分共 {len(tasks)} 题，其中 {len(replaced)} 题被语言包换过（标 *），"
          f"换过的题里判分条件也变了的 {sum(replaced.values())} 题（标 !）。")
    print("列：序号｜类别｜故障数｜画像｜判分依据｜标准动作数｜断言数｜故障")
    for i, t in enumerate(tasks):
        category, faults, persona = parse_id(t.id)
        ec = t.evaluation_criteria
        basis = "+".join(getattr(b, "value", b) for b in ec.reward_basis)
        star = "!" if replaced.get(t.id) else "*" if t.id in replaced else " "
        print(
            f"{i:>3}{star}｜{category:<17}｜{len(faults)}｜{persona:<4}｜{basis:<20}"
            f"｜{len(ec.actions or [])}｜{len(ec.env_assertions or [])}｜{', '.join(faults)}"
        )
    cats = Counter(parse_id(t.id)[0] for t in tasks)
    bases = Counter("+".join(getattr(b, "value", b) for b in t.evaluation_criteria.reward_basis) for t in tasks)
    print("\n按类别：", dict(cats))
    print("按判分依据：", dict(bases))


def customer_names(initialization_data):
    """开局数据里后台数据库的客户名。语言包换人名，就换在这里。"""
    agent_data = getattr(initialization_data, "agent_data", None) or {}
    if not isinstance(agent_data, dict):
        agent_data = getattr(agent_data, "model_dump", lambda: {})()
    return [c.get("full_name") for c in agent_data.get("customers", []) if c.get("customer_id") == "C1001"]


def print_task(task, label, replaced):
    category, faults, persona = parse_id(task.id)
    ec = task.evaluation_criteria
    print(f"\n==================== {label} ====================")
    print(f"题号：{task.id}")
    print(f"类别：{category}　故障 {len(faults)} 个：{', '.join(faults)}　用户画像：{persona}（solo 用不到）")
    if task.id in replaced:
        same = "判分条件也变了" if replaced[task.id] else "判分条件相同"
        print(f"这道题被语言包换过：工单或开局状态和 tasks.json 里的原版不同，{same}。下面打印的是换过的版本。")
    print("\n【工单】solo 模式下，模型读到的题面只有这一段：")
    print("  " + task.ticket)
    data = task.initial_state.initialization_data
    if data is not None:
        names = customer_names(data)
        print(f"\n【开局数据】带一整份后台数据库，开跑时先装进去；客户 C1001 的名字：{', '.join(map(str, names)) or '（没找到）'}")
    print("\n【开局状态】开跑前，tau2 先在环境里依次执行这些函数，把故障装进去：")
    for a in task.initial_state.initialization_actions or []:
        print(f"  [{side(a.env_type)}] {fmt_call(a.func_name, a.arguments)}")
    basis = [getattr(b, "value", b) for b in ec.reward_basis]
    print(f"\n【判分依据】reward_basis = {basis}")
    note = "这一题也计分" if "ACTION" in basis else "这一题不计分，只作参考"
    print(f"\n【标准动作】出题人给的一种解法。每题判分时都逐个核对，判分依据含 ACTION 时才计进奖励（{note}）：")
    for a in ec.actions or []:
        if a.compare_args is None:
            how = ""  # 默认：模型写了哪些参数，就逐个比哪些
        elif not a.compare_args:
            how = "　（只比工具名，参数不比）"
        else:
            how = f"　（只比 {', '.join(a.compare_args)}）"
        print(f"  [{side(a.requestor)}] {fmt_call(a.name, a.arguments)}{how}")
    print("\n【终局断言】结束后，在终局状态上逐条检查；判分依据含 ENV_ASSERTION 时，全部满足这一项才得 1：")
    for e in ec.env_assertions or []:
        print(f"  [{side(e.env_type)}] {fmt_call(e.func_name, e.arguments)} 应为 {e.assert_value}")


def render(messages, tools):
    """按模型自带的对话模板渲染成文字，做法和 transformers 的 apply_chat_template 相同。

    不直接用 transformers：无卡模式只有 2 GiB 内存，import transformers 会带上 torch，
    11-11 实测进程被系统杀掉。这里只用 jinja2 渲染模板。
    """
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    with open(os.path.join(MODEL_DIR, "chat_template.jinja"), encoding="utf-8") as f:
        template = env.from_string(f.read())
    return template.render(messages=messages, tools=tools, add_generation_prompt=True, enable_thinking=False)


def build_first_request(task, split):
    """用 tau2 跑题时搭环境、搭代理的同一个函数，取出第一次请求的系统消息、工具说明和政策。

    不自己拼：跑的时候环境按语言包的设置建，政策也会改写。11-11 用假服务器抓过真实请求，
    自己拼的政策少了 600 多字，有一个工具的参数说明也不一样；用 tau2 自己的函数才一字不差。
    """
    from litellm.utils import _remove_additional_properties, _remove_strict_from_schema

    from tau2.runner.build import build_text_orchestrator

    agent = build_text_orchestrator(run_config(split), task).agent
    schemas = [t.openai_schema for t in agent.tools]
    # 模型名写 hosted_vllm/... 时，litellm 发请求前会删掉工具说明里的 additionalProperties 和 strict，
    # 见 litellm/llms/hosted_vllm/chat/transformation.py。这里照做，渲染出的才是 vLLM 收到的那份。
    schemas = _remove_strict_from_schema(_remove_additional_properties(schemas))
    return agent.system_prompt, schemas, agent.domain_policy


def print_prompt(task, split, save_to=None):
    """渲染第一次请求、数 token。"""
    from tokenizers import Tokenizer

    system_text, tool_schemas, policy = build_first_request(task, split)
    zero_arg = [s["function"]["name"] for s in tool_schemas if not s["function"]["parameters"].get("properties")]
    tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))

    def n_tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    system = {"role": "system", "content": system_text}
    user = {"role": "user", "content": NEUTRAL_USER_MESSAGE}
    full = render([system, user], tool_schemas)
    no_tools = render([system, user], None)
    print("\n【第一次请求】系统消息 + 补的那条用户消息 + 全部工具说明，按模型的模板渲染：")
    print(f"  工具 {len(tool_schemas)} 个，其中没有参数的 {len(zero_arg)} 个")
    print(f"  合计约 {n_tokens(full):,} token；其中工具说明约 {n_tokens(full) - n_tokens(no_tools):,}，"
          f"系统消息里的政策约 {n_tokens(policy):,}，工单约 {n_tokens(task.ticket):,}")
    print("  开头 300 字：")
    print("  " + full[:300].replace("\n", "\n  "))
    print("  ……")
    print("  结尾 300 字：")
    print("  " + full[-300:].replace("\n", "\n  "))
    if save_to:
        with open(save_to, "w", encoding="utf-8") as f:
            f.write(full)
        print(f"  整段已存到 {save_to}，用 less 慢慢读")
    print("\n【不补用户消息会怎样】只有系统消息，按同一个模板渲染：")
    try:
        render([system], tool_schemas)
        print("  渲染成功（和预期不符，保存这段输出再排查）")
    except Exception as e:  # 模板里的 raise_exception 抛出来的
        print(f"  报错：{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description="打印 telecom 的题")
    ap.add_argument("index", nargs="*", type=int, help="划分里的序号，从 0 数")
    ap.add_argument("--split", default="train", help="划分名，现在只收 train")
    ap.add_argument("--id", action="append", default=[], help="完整题号，可写多次")
    ap.add_argument("--list", action="store_true", help="列出整个划分，一题一行")
    ap.add_argument("--prompt", action="store_true", help="再渲染第一次请求、数 token")
    ap.add_argument("--save-prompt", metavar="FILE", help="和 --prompt 一起用：把渲染出的整段存进文件")
    args = ap.parse_args()

    if args.split != "train":
        # test、base、full 都含测试集的 40 题，测试集留到终评只用一次；small 这个项目用不到。
        sys.exit("这里只打印 train。test、base、full 都含测试集，测试集留到终评；small 用不到。")
    tasks = load_split(args.split)
    replaced = replaced_ids(args.split, tasks)
    if args.list:
        print_list(tasks, args.split, replaced)
        return
    bad = [i for i in args.index if not 0 <= i < len(tasks)]
    if bad:
        sys.exit(f"序号要在 0～{len(tasks) - 1} 之间：{bad}")
    chosen = [(f"{args.split} 第 {i} 题", tasks[i]) for i in args.index]
    by_id = {t.id: t for t in tasks}
    for tid in args.id:
        if tid not in by_id:
            sys.exit(f"{args.split} 划分里没有这道题：{tid}")
        chosen.append((f"{args.split} 题号 {tid}", by_id[tid]))
    if not chosen:
        ap.error("给出序号或 --id，或者用 --list")
    if args.save_prompt and not args.prompt:
        ap.error("--save-prompt 要和 --prompt 一起用")
    if args.save_prompt and len(chosen) > 1:
        ap.error("--save-prompt 一次只存一道题，不然后一道会盖掉前一道")
    for label, task in chosen:
        print_task(task, label, replaced)
        if args.prompt:
            print_prompt(task, args.split, args.save_prompt)


if __name__ == "__main__":
    main()
