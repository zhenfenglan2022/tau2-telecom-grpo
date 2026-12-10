"""训练时从 tau2 取东西的薄层：取题、给一局备好环境、开局提示和工具说明。

为什么要有这一层：训练不走 tau2 的命令行，但题目、环境、提示必须和基线评测是同一份。
tau2 2.0 取题要经过一层「语言包」（英文包换掉了 50 道题的工单和开局），环境的数据库和政策也从这一层来。
这里不自己拼，全部调 tau2 评测时走的那几个函数：

    pin_language_artifacts → select_run_tasks        取题
    build_text_orchestrator                          建 solo 代理，只为拿它的系统提示和工具表，不让它调模型
    _build_env_kwargs                                建环境要用的参数（数据库、政策），判分时重建环境也用它
    build_environment                                每一局新建一个环境

这里不做的三件事，归 scripts/env_core.py：把新建的环境摆到开局、执行工具并判这一局结束没有、取奖励。

和基线评测对齐的地方（E02、E04 的命令行记在各自结果目录的 run_tau2_protocol.jsonl 里）：
    domain telecom、agent llm_agent_solo、user dummy_user；max_steps 200、max_errors 10 是 tau2 的默认值，
    基线没改，results.json 的 info 里记着同样的数。
    开局提示 = 系统消息 + 一条中性的用户消息，后者与 run_tau2.py 用同一个常量。
    工具说明要过一遍 litellm 的清理（见 wire_tool_schemas）：评测时请求经 litellm 发给 vLLM，
    litellm 会先删掉工具说明里的两种键。不照做，开局提示会比评测时多 6 个 token。

取题的护栏（见 load_tasks）：测试集照 run_tau2.py 查；留出集和隔离题照冻结的清单
data/splits/holdout.txt、quarantine.txt 查。训练从这里取题，这三种题一道都不许进。
"""

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import run_tau2  # noqa: E402  同目录。用它的中性用户消息和测试集护栏，规矩只在一处定
from litellm.utils import _remove_additional_properties, _remove_strict_from_schema  # noqa: E402
from tau2.data_model.simulation import TextRunConfig  # noqa: E402
from tau2.evaluator.evaluator import EvaluationType  # noqa: E402
from tau2.multilingual.runtime import pin_language_artifacts  # noqa: E402
from tau2.runner.build import _build_env_kwargs, build_environment, build_text_orchestrator  # noqa: E402
from tau2.runner.helpers import select_run_tasks  # noqa: E402

DOMAIN = "telecom"
SPLITS_DIR = Path(__file__).resolve().parent.parent / "data" / "splits"
# 训练不许碰的另两份清单：文件名 -> (叫什么, 为什么不许碰)。测试集不在这里，它按 tau2 自带的划分查。
NOT_FOR_TRAINING = {
    "holdout.txt": ("留出集的题", "留出集是开发期做判断用的评测集，训练碰了，它上面的提升就不能信"),
    "quarantine.txt": ("隔离题", "隔离题和测试集里的题故障组合相同（split_core.py 说的双胞胎），训练碰了等于偷看测试集"),
}


def run_config(task_ids=None):
    """和基线评测同一套设置。模型那两项训练时用不上，照基线的写，只为配置齐全。"""
    return TextRunConfig(
        domain=DOMAIN,
        agent="llm_agent_solo",
        user="dummy_user",
        llm_agent="hosted_vllm/qwen3.5-2b",
        llm_args_agent={"temperature": 1.0, "top_p": 1.0, "max_tokens": 1024},
        task_split_name="full",
        task_ids=list(task_ids) if task_ids is not None else None,
    )


def load_split_ids(name):
    """读 data/splits/ 下的一份题号清单。文件不在或是空的就停：护栏宁可错拦，不可漏放。"""
    path = SPLITS_DIR / name
    if not path.is_file():
        raise SystemExit(f"[tau2_bridge] 找不到 {path}，留出集和隔离题的护栏没法查，停。这份清单是划分时冻结的，从仓库里恢复它")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    ids = frozenset(line for line in lines if line and not line.startswith("#"))
    if not ids:
        raise SystemExit(f"[tau2_bridge] {path} 里一个题号都没有，护栏没法查，停")
    return ids


def load_tasks(task_ids, allow_test=False):
    """按题号取题，返回 {题号: tau2 的 Task}。

    走评测同一条路：先由语言包定下这批题的内容，再按题号挑。有题号找不到，tau2 会报错。
    测试集护栏：取到的题里有官方测试集的题就停。训练和调试都不该碰测试题；阶段 E 的终评走 run_tau2.py，不走这里。
    留出集与隔离题护栏：取到的题里有 data/splits/holdout.txt、quarantine.txt 里的题就停，没有放行的开关。
    留出集上的评测走 run_tau2.py，不走这里。两份清单缺了也停。题号的认法和测试集护栏相同：题号本身，
    或换了语言包以后 tau2 记下的原题号，有一个在清单里就算。
    """
    config = run_config(task_ids)
    loaded = pin_language_artifacts(config)
    tasks = select_run_tasks(config, loaded)
    hit = run_tau2.tasks_in_test(tasks, loaded.metadata, run_tau2.load_test_ids())
    if hit and not allow_test:
        raise SystemExit(f"[tau2_bridge] 要取的 {len(tasks)} 道题里有 {len(hit)} 道测试集的题，停")
    for name, (label, why) in NOT_FOR_TRAINING.items():
        hit = run_tau2.tasks_in_test(tasks, loaded.metadata, load_split_ids(name))
        if hit:
            shown = "、".join(sorted(hit)[:3]) + (" 等" if len(hit) > 3 else "")
            raise SystemExit(
                f"[tau2_bridge] 要取的 {len(tasks)} 道题里有 {len(hit)} 道是{label}（data/splits/{name}），停。"
                f"{why}。是：{shown}"
            )
    return {task.id: task for task in tasks}


@dataclass
class TaskKit:
    """一道题要用的 tau2 对象。task_kit() 备好，交给 env_core；同一道题的各局共用一份，里面没有会变的状态。"""

    task: object  # tau2 的 Task
    system_prompt: str  # solo 代理的系统提示：通用说明 + 政策 + 这道题的工单
    tool_schemas: list  # 44 个工具的说明（43 个业务工具加 done），OpenAI 格式，已照评测时的样子清理过
    max_steps: int  # tau2 的步数上限，200
    max_errors: int  # tau2 的报错上限，10
    eval_kwargs: dict = field(repr=False, default_factory=dict)  # 判分函数 evaluate_simulation 除 simulation、task 以外的全部参数

    def new_environment(self):
        """新建一个 telecom 环境（solo 模式），还没摆到这道题的开局。约 0.02 秒。

        环境里有状态（手机开关、套餐、账单），每一局都要新建，不能两局共用。
        建法和 build_text_orchestrator 里那一句相同，判分时 tau2 重放轨迹用的也是这样建出来的环境。
        """
        return build_environment(DOMAIN, solo_mode=True, env_kwargs=self.eval_kwargs["env_kwargs"])


def wire_tool_schemas(tools):
    """工具说明在评测时真正发给 vLLM 的样子。

    tau2 把 tool.openai_schema 交给 litellm；模型名以 hosted_vllm/ 开头时，litellm 发请求前会删掉
    值为 false 的 additionalProperties 键和所有 strict 键（litellm 1.82.6，
    llms/hosted_vllm/chat/transformation.py 的 map_openai_params）。这里调 litellm 的同两个函数，不自己写一遍。
    telecom 的 44 个工具里只有一处用到：set_apn_settings 的参数说明里有一个 additionalProperties: false。
    11-20 拿 15 道题比过：清理以后，这里渲染的开局提示和评测时 vLLM 记下的提示逐 token 相同。
    """
    schemas = copy.deepcopy([tool.openai_schema for tool in tools])
    return _remove_strict_from_schema(_remove_additional_properties(schemas))


_KITS = {}


def task_kit(task):
    """给一道题备好 TaskKit。第一次约 2 秒（tau2 每次都重读语言包、核对校验和），所以按题号存起来，同一道题只备一次。"""
    if task.id in _KITS:
        return _KITS[task.id]
    config = run_config()
    orchestrator = build_text_orchestrator(config, task)
    agent, context = orchestrator.agent, orchestrator.call_context
    env_kwargs = _build_env_kwargs(config, task, language_context=context.language) or None
    kit = TaskKit(
        task=task,
        system_prompt=agent.system_prompt,
        tool_schemas=wire_tool_schemas(agent.tools),
        max_steps=orchestrator.max_steps,
        max_errors=orchestrator.max_errors,
        eval_kwargs={
            "evaluation_type": EvaluationType.ALL,
            "solo_mode": True,
            "domain": DOMAIN,
            "env_kwargs": env_kwargs,
            "communicate_scoring": context.communicate_scoring,
            "customer_language": context.language.provider_language,
        },
    )
    _KITS[task.id] = kit
    return kit


def prompt_messages(kit):
    """开局发给模型的两条消息。第二条是中性的用户消息，为什么要补，见 run_tau2.py 开头的说明。"""
    return [
        {"role": "system", "content": kit.system_prompt},
        {"role": "user", "content": run_tau2.NEUTRAL_USER_MESSAGE},
    ]
