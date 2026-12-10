#!/usr/bin/env python
"""用 tau2 官方命令行跑 solo 题，加两处最小适配。

适配一：solo 代理每次向模型发请求时，在系统消息后面补一条中性的用户消息。

  为什么要补：Qwen3.5 的对话模板要求消息里至少有一条用户消息，没有就直接报错
  「No user query found in messages.」。tau2 的 solo 代理发给模型的只有系统消息、
  模型自己的工具调用和工具返回，一条用户消息也没有，所以不补就跑不起来。

  补在哪：只补在发给模型的那份消息列表里，而且每次请求都补在同一个位置，
  提示的开头就一直不变。tau2 自己记的轨迹、环境、判分都不动，
  所以 results.json 的 messages 里看不到这条消息。

适配二：评测协议开关 --solo-protocol，默认 auto。

  auto      11-12 定的评测协议，训练用同一套：
            · solo 请求的 tool_choice 由 required 改成 auto，不加格式语法；
            · 某一轮没有调用（只写文字、空回复、调用写坏），当作结束，交给 tau2 照常判分；
            · `run` 命令里没写 --max-retries，就补上 --max-retries 0：出了异常不悄悄重跑。
  official  tau2 原样：tool_choice=required，没有调用就抛错，重试照 tau2 默认 3 次。
            E01 就是这样跑的。留着它，是为了能复现 E01。

  为什么改：required 让 vLLM 套上一层格式语法，零参数调用被逼着编参数，E01 的 5 道全部
  报错到上限；上游修复 xgrammar #1004 还没合并。auto 下同样 5 道、温度 0 全对。
  auto 下模型可以只回一段话。tau2 原样会抛错：整局重跑，或者记成 infrastructure_error、
  被剔出分母。这里改成当作结束、照常判分。TRL 的工具循环也是这样：一轮没有调用，循环就停。

  怎么做到「当作结束」：这一轮回复里没有调用，就给它补一个 done 调用，后面交给 tau2
  自己的结束逻辑：把这条消息改写成结束标记 ###STOP###，结束原因记 agent_stop，再判分。
  所以 results.json 里，这条消息的 content 是 ###STOP###；模型原来写的字在 raw_data 里，
  那是 vLLM 原样返回的回复，里面没有调用。scripts/load_results.py 靠这一点，
  分出「调 done 收尾」和「文字收尾」。

后来又加了两样，只管选哪些题，不碰协议：

  --task-ids-file 文件  从文件读题号，一行一个，空行和 # 开头的行跳过，等于把它们都写在
                        --task-ids 后面。有重复题号就停。留出集、补摸的题不在默认的 base 划分里，
                        要同时写 --task-split-name full。
  测试集护栏            tau2 选好这次要跑的题、还没开跑时，逐道查：有官方测试集的题，就停下不跑，
                        除非加 --allow-test。默认的 base 含测试 40 道，所以既不写 --task-split-name、
                        也不写题号的命令会被拦下。测试集只在阶段 E 评一次，到时再加 --allow-test。

  护栏查的是 tau2 自己选出来的题，不自己读命令行。11-18 的第一版是自己从命令行里找参数，
  和 tau2 的读法对不上，有几种写法能绕过去、跑到测试题：同一个参数写两次，第一版看第一个，
  tau2 用最后一个；--dom、-dtelecom 这样缩写或连写，第一版认不出域名，就整个不查；
  run-pass3 子命令和 --benchmark 发布基准，第一版也不查。11-19 改成现在这样。

这个脚本只在本进程里跑 run。下面几种写法，开跑前就停：
  run-pass3               每题多跑几次，用 run 加 --num-trials。
  --workers、--benchmark、--audio-native
                          这几种会另起 python 进程跑题。上面两处协议适配只在本进程里生效，
                          换了进程，就悄悄退回 tau2 原样。本进程里并发用 --max-concurrency。
  不写 --save-to          协议记录要写进结果目录。只打印配置、不跑题的 --dry-run 不用写。

续跑：结果目录已经有了，tau2 会问要不要续跑。续跑时，它把记成 infrastructure_error 的局全部删掉重跑，
  不分原因。连不上模型的局，比如 vLLM 挂了，重起 vLLM 后重跑是应该的；上下文超长这类，是模型自己跑出来的
  局面，协议规定记下、不重跑，重跑就成了悄悄重试。所以 tau2 续跑前先查一遍已有的局：报错都是连不上模型
  这类（SERVER_ERRORS），才让它续跑；有别的报错，就停，不续跑。

另外设了一个环境变量 LITELLM_LOCAL_MODEL_COST_MAP，让 litellm 用自带的价格表，
不联网去拉。它只管算花费，不碰发给模型的请求，不算协议上的改动。

每次运行结束，在结果目录里追加一行 run_tau2_protocol.jsonl，记下这次用的协议、命令行、
实际生效的 --max-retries；用了题号清单，再记清单文件、它的 sha256 和题数，以及加没加 --allow-test。
results.json 里没有 tool_choice 这一项，不记的话，事后分不清一个结果是哪套协议跑的。
没开跑的不记：被护栏拦下、问要不要续跑时答了 n、参数有误，都不记。跑到一半按 Ctrl-C，
tau2 当场退出，这一次记不上；续跑的那一次照记。

用法：参数和 `tau2 run` 完全一样，只是把 `tau2` 换成 `python scripts/run_tau2.py`：
    python scripts/run_tau2.py run --domain telecom --agent llm_agent_solo ...
    python scripts/run_tau2.py --solo-protocol official run ...      # 复现 E01
    python scripts/run_tau2.py run ... --task-split-name full --task-ids-file data/splits/holdout.txt
"""

import argparse
import datetime
import hashlib
import inspect
import json
import os
import sys
from collections import Counter
from pathlib import Path

# litellm 在 import 时会联网拉一份模型价格表，机器上常常超时，白等几秒。用它自带的本地副本。
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import tau2.agent.llm_agent as llm_agent  # noqa: E402
import tau2.runner.batch as tau2_batch  # noqa: E402
import tau2.runner.checkpoint as tau2_checkpoint  # noqa: E402
import tau2.runner.progress as tau2_progress  # noqa: E402
from tau2.cli import add_run_args  # noqa: E402
from tau2.cli import main as tau2_main  # noqa: E402
from tau2.data_model.message import SystemMessage, ToolCall, UserMessage  # noqa: E402
from tau2.data_model.simulation import Results, TerminationReason  # noqa: E402
from tau2.domains.telecom.environment import get_tasks_split  # noqa: E402
from tau2.runner.cli import selected_benchmark  # noqa: E402
from tau2.utils.utils import DATA_DIR  # noqa: E402

# 中性：不带任何题目信息，只是让对话里有一条用户消息。题面仍然只在系统消息的 <ticket> 里。
NEUTRAL_USER_MESSAGE = "Please resolve the ticket."

# solo 代理调模型时传的 call_name，见 tau2 源码 src/tau2/agent/llm_agent.py 的 LLMSoloAgent。
SOLO_CALL_NAME = "agent_solo_response"
STOP_FUNCTION_NAME = llm_agent.LLMSoloAgent.STOP_FUNCTION_NAME  # "done"
# 补上的 done 用这个 id。tau2 改写消息时会把调用清空，这个 id 不会留在 results.json 里。
TEXT_STOP_CALL_ID = "run_tau2-text-turn-ends-episode"

PROTOCOLS = {
    "auto": {"tool_choice": "auto", "text_turn_ends_episode": True, "default_max_retries": 0},
    "official": {"tool_choice": "required", "text_turn_ends_episode": False, "default_max_retries": None},
}
PROTOCOL_NOTE = "run_tau2_protocol.jsonl"
# 连不上模型、模型服务出错时 litellm 抛的几类，tau2 原样记进 error_type。续跑时只许重跑这几类的局。
SERVER_ERRORS = frozenset({"APIConnectionError", "Timeout", "InternalServerError", "ServiceUnavailableError"})

# 被别的脚本 import 时也按默认的 auto 走；从命令行运行时，main() 里按参数改。
protocol_name = "auto"


def check_tau2_source():
    """两处协议适配、测试集护栏和续跑前的检查，都依赖 tau2 989d3285 的写法。

    协议适配依赖 LLMSoloAgent.generate_next_message：它先调 generate 拿到模型的回复，
    再看有没有调用，有 done 就改写成结束标记。护栏依赖 runner/batch.py：run_domain 和
    run_domains 都经 _load_run_tasks 选题，_load_run_tasks 里调 select_run_tasks。
    续跑前的检查依赖：prepare_batch 按名字调 try_resume；try_resume 把 infrastructure_error
    的局全部剔掉重跑；这类局的 info 里记着 error_type。
    tau2 换了写法，下面的包装可能悄悄失效，所以开跑前对一遍，对不上就停。
    """
    expected = [
        (
            llm_agent.LLMSoloAgent.generate_next_message,
            (
                "assistant_message = generate(",
                f'call_name="{SOLO_CALL_NAME}"',
                'tool_choice="required"',
                "if not assistant_message.is_tool_call():",
                "self._check_if_stop_toolcall(assistant_message)",
            ),
        ),
        (tau2_batch._load_run_tasks, ("select_run_tasks(config, pin_language_artifacts(config))",)),
        (tau2_batch.run_domain, ("_load_run_tasks(config)",)),
        (tau2_batch.run_domains, ("_load_run_tasks(config)",)),
        (tau2_batch.prepare_batch, ("= try_resume(",)),
        (tau2_checkpoint.try_resume, ("if sim.termination_reason != TerminationReason.INFRASTRUCTURE_ERROR",)),
        (tau2_progress.run_with_retry, ('"error_type": type(last_exception).__name__',)),
    ]
    for fn, needles in expected:
        src = inspect.getsource(fn)
        for needle in needles:
            if needle not in src:
                raise RuntimeError(
                    f"tau2 的 {fn.__qualname__} 里找不到 {needle!r}。"
                    "tau2 的版本或写法变了，先对一遍源码，再用这个脚本。"
                )


_original_generate = llm_agent.generate


def add_user_message(messages):
    """在开头的系统消息后面插一条用户消息。已经有用户消息，就原样返回。"""
    if any(isinstance(m, UserMessage) for m in messages):
        return messages
    n_system = 0
    while n_system < len(messages) and isinstance(messages[n_system], SystemMessage):
        n_system += 1
    user = UserMessage(role="user", content=NEUTRAL_USER_MESSAGE)
    return messages[:n_system] + [user] + messages[n_system:]


def generate_solo(*args, **kwargs):
    """只改 solo 代理的请求，其他调用原样放行。"""
    if kwargs.get("call_name") != SOLO_CALL_NAME:
        return _original_generate(*args, **kwargs)
    protocol = PROTOCOLS[protocol_name]
    kwargs["messages"] = add_user_message(kwargs["messages"])
    kwargs["tool_choice"] = protocol["tool_choice"]
    message = _original_generate(*args, **kwargs)
    # tau2 把空的调用列表统一记成 None，所以 is_tool_call() 为 False 就是这一轮一个调用都没有。
    # 保留为什么补 done：复用 Tau2 的正常结束和判分流程，而不是把无工具调用当成异常重试。不用再把整个轨迹改写过程重复一遍。
    if protocol["text_turn_ends_episode"] and not message.is_tool_call():
        # 补一个 done，后面照 done 的规矩走：改写成 ###STOP###、记 agent_stop、判分。
        message.tool_calls = [ToolCall(id=TEXT_STOP_CALL_ID, name=STOP_FUNCTION_NAME, arguments={})]
    return message


# ---- 测试集护栏（11-18 加；11-19 改成在 tau2 选完题以后查）----

# main() 每次开跑前按命令行设好。被别的脚本 import 时 allow_test 默认 False，照样拦。
# started 表示 Tau2 已通过检查点准备：首次建档成功，或旧结果恢复成功。
# 它不表示已经发出模型请求，也不表示已有一局完成。
GUARD = {"allow_test": False, "started": False}


def load_test_ids():
    """官方测试集 40 道的题号，从 tau2 自带的划分文件读。读不到就停：护栏宁可错拦，不可漏放。"""
    test = (get_tasks_split() or {}).get("test")
    if not test:
        raise SystemExit("[run_tau2] 读不到 tau2 telecom 划分里的 test，护栏没法查，不跑")
    return frozenset(test)


def tasks_in_test(tasks, metadata, test):
    """要跑的题里，算作测试题的那些题号。

    题号在测试集里，算；换了语言包的题，题号可能变，它在 metadata 里记的原题号
    canonical_task_id 在测试集里，也算。
    """
    hit = set()
    for task in tasks:
        canonical = getattr(metadata.get(task.id), "canonical_task_id", None)
        if task.id in test or canonical in test:
            hit.add(task.id)
    return hit


_original_select_run_tasks = tau2_batch.select_run_tasks


def select_run_tasks_guarded(config, loaded, *args, **kwargs):
    """tau2 选完这次要跑的题、还没开跑时查一遍：有测试集的题就停，除非 --allow-test。"""
    try:
        tasks = _original_select_run_tasks(config, loaded, *args, **kwargs)
    except ValueError as e:
        # tau2 只在所选的划分里找 --task-ids 写的题，找不全就报这句。换成中文提示：最常见的是漏了 full。
        if str(e).startswith("Not all tasks were found"):
            raise SystemExit(
                f"[run_tau2] 有题不在所选的划分 {config.task_split_name} 里，不跑。"
                "留出集和补摸的题不在默认的 base 里，要写 --task-split-name full。"
                f"tau2 原话：{str(e)[:160]}"
            ) from e
        raise
    hit = tasks_in_test(tasks, loaded.metadata, load_test_ids())
    if hit and not GUARD["allow_test"]:
        raise SystemExit(
            f"[run_tau2] 要跑的 {len(tasks)} 道题里有 {len(hit)} 道测试集的题，不跑。测试集只在阶段 E 评一次。"
            "日常用 --task-split-name train，或 --task-split-name full 加 --task-ids-file 清单；"
            "到阶段 E 再加 --allow-test"
        )
    if hit:
        print(
            f"[run_tau2] 加了 --allow-test：要跑的 {len(tasks)} 道题里有 {len(hit)} 道测试集的题，照跑。"
            "测试集只在阶段 E 评一次",
            file=sys.stderr,
        )
    return tasks


# ---- 续跑前的检查（11-19）----


def infra_error_types(simulations):
    """已有的局里，记成 infrastructure_error 的，按报错类型数一数。"""
    return Counter(
        (s.info or {}).get("error_type") or "没记类型"
        for s in simulations
        if s.termination_reason == TerminationReason.INFRASTRUCTURE_ERROR
    )


def load_previous_simulations(save_path):
    """结果目录里已有的局，用 tau2 自己的读法读，和它续跑时读的是同一份。"""
    return Results.load(save_path).simulations


_original_try_resume = tau2_batch.try_resume


def try_resume_guarded(save_path, *args, **kwargs):
    """在保存路径存在时，先检查旧结果，再交给 Tau2 准备检查点。（ tau2 问要不要续跑之前，先查已有的报错局：只有连不上模型这一类，才让 tau2 续跑、删掉重跑。）"""
    if save_path is not None and Path(save_path).exists():
        kinds = infra_error_types(load_previous_simulations(save_path))
        other = {k: v for k, v in kinds.items() if k not in SERVER_ERRORS}
        if other:
            raise SystemExit(
                f"[run_tau2] 这个结果目录里已有 {sum(other.values())} 局报错不是连不上模型：{other}。"
                "续跑时 tau2 会把它们删掉重跑，协议规定出了异常不重跑，所以不续跑。"
                "目录别删也别改，先查清这些报错；要新跑一次，换一个 --save-to"
            )
        if kinds:
            print(
                f"[run_tau2] 已有 {sum(kinds.values())} 局连不上模型或模型服务出错（{dict(kinds)}）。"
                "答 y 续跑，tau2 会删掉这些局重跑，跑完的局不动",
                file=sys.stderr,
            )
    result = _original_try_resume(save_path, *args, **kwargs)
    # 首次建档和续跑都走这里；原函数抛异常时不会置位。
    GUARD["started"] = True  # 答了 n 或者出错，走不到这一行，协议也就不记
    return result


check_tau2_source()
# llm_agent.py 开头写的是 `from tau2.utils.llm_utils import generate`，
# solo 代理每次调用时，都按名字在 llm_agent 这个模块里找 generate。
# 把这个名字换成上面的包装，solo 代理找到的就是包装；别的模块不受影响。
llm_agent.generate = generate_solo
# 护栏同理：runner/batch.py 开头 import 了 select_run_tasks，_load_run_tasks 每次按名字在 batch 里找它。
tau2_batch.select_run_tasks = select_run_tasks_guarded
# 续跑前的检查也一样：prepare_batch 按名字在 batch 里找 try_resume。
tau2_batch.try_resume = try_resume_guarded


# ---- 命令行 ----

# 解析结果里 --max-retries 没写时的占位。不能用字符串：argparse 会把字符串默认值当命令行再解析一遍。
NOT_GIVEN = object()


class _RunArgsParser(argparse.ArgumentParser):
    """出错时不打印整页用法，只报一句，退出。"""

    def error(self, message):
        raise SystemExit(f"[run_tau2] 参数有误：{message}")


def parse_run_args(args):
    """照 tau2 自己的 add_run_args 建一个一样的解析器，读出 tau2 会用到的值。

    **复用 Tau2 规则做预检，不选题；原参数仍会交给 Tau2 正式解析。**

    同一个参数写两次取最后一个，缩写、等号、短参数连写，都和 tau2 一样，因为规则是同一套。
    这里只用来补 --max-retries、挑出不支持的写法、找结果目录；
    跑哪些题由 tau2 自己选，护栏在它选完以后另查，不靠这里。
    返回 (解析结果, tau2 默认的 --max-retries)。没写 --max-retries 时，解析结果里是 NOT_GIVEN。
    """
    parser = _RunArgsParser(prog="tau2 run", add_help=False, exit_on_error=False)
    # tau2 的 run 带 -h/--help。这里也占上这两个名字，缩写的匹配才和 tau2 完全一样。
    parser.add_argument("-h", "--help", action="store_true")
    add_run_args(parser)
    default_retries = parser.get_default("max_retries")
    parser.set_defaults(max_retries=NOT_GIVEN)
    try:
        ns, _ = parser.parse_known_args(args)
    except argparse.ArgumentError as e:
        raise SystemExit(f"[run_tau2] 参数有误：{e}") from e
    return ns, default_retries


def take_protocol_arg(argv):
    """从命令行里取出 --solo-protocol X 或 --solo-protocol=X，其余原样留给 tau2。"""
    name, rest, i = "auto", [], 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--solo-protocol":
            if i + 1 >= len(argv):
                raise SystemExit("--solo-protocol 后面要写 auto 或 official")
            name, i = argv[i + 1], i + 2
            continue
        if arg.startswith("--solo-protocol="):
            name, i = arg.split("=", 1)[1], i + 1
            continue
        rest.append(arg)
        i += 1
    if name not in PROTOCOLS:
        raise SystemExit(f"--solo-protocol 只能是 auto 或 official，收到的是 {name!r}")
    return name, rest


def take_task_args(argv):
    """从命令行里取出 --task-ids-file 文件 与 --allow-test，其余原样留给 tau2。"""
    ids_file, allow_test, rest, i = None, False, [], 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--allow-test":
            allow_test, i = True, i + 1
            continue
        if arg == "--task-ids-file":
            if i + 1 >= len(argv):
                raise SystemExit("--task-ids-file 后面要写清单文件的路径")
            ids_file, i = argv[i + 1], i + 2
            continue
        if arg.startswith("--task-ids-file="):
            ids_file, i = arg.split("=", 1)[1], i + 1
            continue
        rest.append(arg)
        i += 1
    return ids_file, allow_test, rest


def read_task_ids_file(path):
    """读题号清单：一行一个，空行和 # 开头的行跳过。返回 (题号列表, 整个文件的 sha256)。"""
    with open(path, "rb") as f:
        raw = f.read()
    ids = [line.strip() for line in raw.decode("utf-8").splitlines()]
    ids = [t for t in ids if t and not t.startswith("#")]
    if not ids:
        raise SystemExit(f"{path} 里一个题号也没有")
    repeated = sorted(t for t, k in Counter(ids).items() if k > 1)
    if repeated:
        raise SystemExit(f"{path} 里有 {len(repeated)} 个题号重复，例如 {repeated[:2]}")
    return ids, hashlib.sha256(raw).hexdigest()


def write_protocol_note(name, save_dir, argv, started, completed, extra):
    """在结果目录里追加一行：这次用的协议、命令行、起止时间、是否正常跑完，和选题的记录。"""
    if not save_dir.is_dir():
        return
    protocol = PROTOCOLS[name]
    note = {
        "solo_protocol": name,
        "tool_choice": protocol["tool_choice"],
        "text_turn_ends_episode": protocol["text_turn_ends_episode"],
        "neutral_user_message": NEUTRAL_USER_MESSAGE,
        "argv": argv,
        "started": started,
        "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "completed": completed,
        **extra,
    }
    with open(save_dir / PROTOCOL_NOTE, "a", encoding="utf-8") as f:
        f.write(json.dumps(note, ensure_ascii=False) + "\n")


def main(argv):
    """argv 是 run_tau2.py 后面的全部参数。停下不跑时抛 SystemExit；跑完返回 0。"""
    global protocol_name
    # 每次从头算：同一个进程里调过一次带 --allow-test 的，不带到下一次。
    GUARD.update(allow_test=False, started=False)
    protocol_name, tau2_argv = take_protocol_arg(argv)
    ids_file, allow_test, tau2_argv = take_task_args(tau2_argv)
    protocol = PROTOCOLS[protocol_name]
    command = tau2_argv[0] if tau2_argv else None
    if command == "run-pass3":
        raise SystemExit("[run_tau2] 不支持 run-pass3。每题多跑几次，用 run 加 --num-trials")
    if command != "run":
        # 别的子命令（view、domain 这些）不跑题，原样交给 tau2。
        if ids_file or allow_test:
            raise SystemExit("[run_tau2] --task-ids-file、--allow-test 只能和 run 一起用")
        sys.argv = ["tau2", *tau2_argv]
        tau2_main()
        return 0

    ns, default_retries = parse_run_args(tau2_argv[1:])
    if ns.help:
        sys.argv = ["tau2", *tau2_argv]
        tau2_main()  # tau2 打印 run 的用法后退出
        return 0
    if ns.workers or selected_benchmark(ns) is not None:
        raise SystemExit(
            "[run_tau2] 不支持 --workers、--benchmark、--audio-native：这几种会另起 python 进程跑题，"
            "协议适配只在本进程里生效。本进程里并发用 --max-concurrency"
        )
    if not ns.dry_run and not ns.save_to:
        raise SystemExit("[run_tau2] run 要写 --save-to：协议记录要写进结果目录")

    extra = {"allow_test": allow_test}
    if ids_file:
        if ns.task_ids is not None:
            raise SystemExit("[run_tau2] --task-ids 和 --task-ids-file 只能写一个")
        ids, digest = read_task_ids_file(ids_file)
        tau2_argv += ["--task-ids", *ids]
        extra.update(task_ids_file=ids_file, task_ids_sha256=digest, n_task_ids=len(ids))
        print(f"[run_tau2] 题号清单 {ids_file}：{len(ids)} 道，sha256 {digest[:12]}…", file=sys.stderr)

    retries = shown = ns.max_retries
    if retries is NOT_GIVEN:
        if protocol["default_max_retries"] is None:
            retries = default_retries
            shown = f"{retries}（tau2 默认）"
        else:
            retries = shown = protocol["default_max_retries"]
            tau2_argv += ["--max-retries", str(retries)]
    # 实际生效的次数记进协议记录，load_results.py 的协议那句据此标出偏离协议的运行
    extra["max_retries"] = retries
    ending = (
        "没有调用的一轮当作结束、照常判分"
        if protocol["text_turn_ends_episode"]
        else "没有调用就抛错（tau2 原样）"
    )
    print(
        f"[run_tau2] 协议 {protocol_name}：tool_choice={protocol['tool_choice']}；{ending}；"
        f"--max-retries {shown}；solo 请求补一条用户消息 {NEUTRAL_USER_MESSAGE!r}",
        file=sys.stderr,
    )

    GUARD["allow_test"] = allow_test
    sys.argv = ["tau2", *tau2_argv]
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    completed = False
    try:
        tau2_main()
        completed = True
    finally:
        # 通过检查点准备才尝试记日志；即使没有新增局，也可能记一条。结果目录和 tau2 runner/batch.py 的 _run_save_paths 一样算：
        # 保存目录按 Tau2 的规则计算：相对名放在 data/simulations/ 下，绝对路径原样用。
        if GUARD["started"] and ns.save_to:
            save_dir = DATA_DIR / "simulations" / ns.save_to
            write_protocol_note(protocol_name, save_dir, tau2_argv, started, completed, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
