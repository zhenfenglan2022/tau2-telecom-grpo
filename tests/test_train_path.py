"""训练路径的测试：scripts/rollout.py、scripts/train_grpo.py、scripts/show_train.py。只用 CPU。

在仓库根目录跑，用装了 tau2 的环境（先 source ~/ai/setup/activate.sh tau2）：
    python -m pytest tests/test_train_path.py -q
    python -m pytest tests/test_train_path.py -q -k "not tiny"    # 不跑第九组的小模型训练

只用 CPU：文件开头把显卡藏起来（CUDA_VISIBLE_DEVICES 设成空），训练正在跑时也能跑，不和它抢显存。
不碰测试集和留出集：用到的真题只有 tests/fixtures/ 里录下的一局，和 data/splits/train_list.txt 的题号。
两样东西找不到就记跳过：
    Qwen3.5 的分词器  默认用 train_grpo.MODEL 那个目录；别处跑时用环境变量 TAU2_TOKENIZER_DIR 指到有 tokenizer.json 的目录
    vLLM             只有第二组「真的解析器」那一条要它；Mac 上的参照环境没装

分九组，每组开头写着测什么、期望值从哪来：
    一 拼接              tool_suffix_ids
    二 collect 的记账     三列对齐、收尾、轮数、写满又解析出调用；一次工具返回就超预算；别的停止符
    三 判分明细           reward_with_info
    四 排题              build_schedule、parse_category_weights
    五 裁补齐             LoggedGRPOTrainer 改写的 _get_per_token_logps_and_entropies
    六 命令行与启动检查     parse_args；main() 把命令行交给 GRPOConfig，启动检查都过了、进了 trainer.train() 才写记录；
                         vLLM 清前缀缓存不成功就停
    七 接着训用的小函数     check_resume、set_aside_records_after、check_disk_for_checkpoints、nonfinite_fields 等
    八 show_train 读记录
    九 小模型真训几步       LoggedGRPOTrainer 接上 TRL 的 GRPOTrainer：奖励按下标对回、排题与存档、存检查点、接着训、出 NaN 就停、
                         KL 项与参考模型、grpo 的损失平均法、接着训时改存盘间隔、很小的整局修正系数
"""

import gzip
import json
import math
import os
import re
import shutil
import sys
import types
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 只用 CPU，见文件说明
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # 同 test_env_core.py：import tau2 时不联网取价格表
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

import pytest  # noqa: E402

import rollout  # noqa: E402
import show_train  # noqa: E402
import train_grpo  # noqa: E402


def first_diff(a, b):
    """两个列表从第几个（从 0 数）开始不同；一个是另一个的开头时，是短的那个的长度。"""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


@pytest.fixture(scope="module")
def tok():
    """Qwen3.5 的分词器。"""
    from transformers import AutoTokenizer

    path = os.path.expanduser(os.environ.get("TAU2_TOKENIZER_DIR") or train_grpo.MODEL)
    if not os.path.isfile(os.path.join(path, "tokenizer.json")):
        pytest.skip(f"找不到 Qwen3.5 的分词器（{path}），用 TAU2_TOKENIZER_DIR 指过去")
    return AutoTokenizer.from_pretrained(path)


# ======== 一、拼接：tool_suffix_ids ========
# 测什么：训练时上文是一段段接上去的：开局提示 + 模型这一轮的 token + <|im_end|> + tool_suffix_ids(工具返回)，下一轮再接。
# 期望值：对话模板把整段对话一次渲染出来的 token。评测时 vLLM 每一轮就是把全部消息这样重新渲染一遍。
# 模型这一轮的 token 也取模板自己渲染出的那一段，两边要是不同，只能是拼接出了错。改自代码审查时的对照脚本。

SUFFIX_TOOLS = [
    {"type": "function", "function": {"name": "get_status", "description": "d", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}}},
    {"type": "function", "function": {"name": "toggle", "description": "d", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "done", "description": "d", "parameters": {"type": "object", "properties": {}, "required": []}}},
]


def fn_call(name, arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def render(tok, messages, generation_prompt):
    return tok.apply_chat_template(
        messages, tools=SUFFIX_TOOLS, add_generation_prompt=generation_prompt, tokenize=True, return_dict=False, **rollout.CHAT_KWARGS
    )


def model_turn_tokens(tok, history, assistant):
    """模板给这一轮模型消息渲染出的 token：「轮到模型写」的开头标记之后，<|im_end|> 之前。"""
    before = render(tok, history, True)
    after = render(tok, history + [assistant], False)
    assert after[: len(before)] == before, "加上模型这一轮以后，前面的 token 变了"
    body = after[len(before) :]
    return body[: body.index(tok.eos_token_id)]


# 每段对话：模型一轮、这一轮的工具返回，交替排
SUFFIX_CASES = {
    "每轮一个调用": [
        {"role": "assistant", "content": "", "tool_calls": [fn_call("get_status", {"x": "a"})]},
        [{"role": "tool", "name": "get_status", "content": '{"ok": true}'}],
        {"role": "assistant", "content": "", "tool_calls": [fn_call("toggle", {})]},
        [{"role": "tool", "name": "toggle", "content": "done toggling"}],
    ],
    "一轮两个调用，工具返回首尾带空格和换行": [
        {"role": "assistant", "content": "", "tool_calls": [fn_call("get_status", {"x": "a"}), fn_call("toggle", {})]},
        [{"role": "tool", "name": "get_status", "content": "A"}, {"role": "tool", "name": "toggle", "content": "B"}],
        {"role": "assistant", "content": "", "tool_calls": [fn_call("get_status", {"x": "b"})]},
        [{"role": "tool", "name": "get_status", "content": "  leading and trailing spaces  \n"}],
    ],
}


@pytest.mark.parametrize("case", sorted(SUFFIX_CASES))
def test_suffix_concat_equals_one_shot_render(tok, case):
    history = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Please help."}]
    concat = render(tok, history, True)
    turns = SUFFIX_CASES[case]
    for assistant, tool_messages in zip(turns[::2], turns[1::2]):
        concat = concat + model_turn_tokens(tok, history, assistant) + [tok.eos_token_id] + rollout.tool_suffix_ids(tok, tool_messages)
        history = history + [assistant] + tool_messages
    full = render(tok, history, True)
    assert concat == full, f"{case}：一段段拼出来的和整段一次渲染的不一样，从第 {first_diff(concat, full)} 个 token 起"


# ======== 二、collect 的记账 ========
# 测什么：rollout.collect 怎么把一局拼成三列（token、遮罩、log 概率），怎么收尾、数轮数、数「写满又解析出调用」。
# 解析器和环境核心换成桩：这里没有 vLLM 也能跑；环境核心对不对归 test_env_core.py 管。生成函数照剧本吐 token。
#   桩解析器    认文字里的 <function=名字>，有几个算几个调用
#   桩环境核心  一轮里有 done、或一个调用都没有，这一局结束，记 agent_stop（tau2 的规则，见 env_core.py）；
#              执行过调用的轮数到了剧本写的 errors_at，记 too_many_errors。奖励：agent_stop 给 1，too_many_errors 给 0.25
# 期望值分两种：
#   收尾、轮数、写满又解析出调用的次数、奖励：照 collect 的说明手推，写成下面的字面表 COLLECT_EXPECTED；
#   三列：照 collect 说明里的拼法一段段拼出来比。模型写的那段遮罩 1、log 概率取剧本给的；写满了又接着走的那一轮，
#        后面补一个 <|im_end|>，遮罩 0；再接 tool_suffix_ids 给的工具返回，遮罩 0；这一局在哪一轮结束，那一轮后面什么都不接。
# 改自代码审查时的对照脚本，多测了 cap_turn="end" 和 over_budget="judge" 这一组。

CAP = rollout.PER_TURN_MAX_TOKENS
SCRIPT_LOGPROB = -0.5  # 剧本给模型写的每个 token 的采样 log 概率
COLLECT_BUDGET = 6000  # 整局预算

# 局型：(剧本里一轮轮写什么，工具返回的内容，执行过调用的轮数到几就记报错到上限；0 是不记)
SHAPES = {
    "正常": (["call", "call", "done"], "short result", 0),
    "写满带调用，下一轮 done": (["capped_call", "done"], "short result", 0),
    "写满，解析出 done": (["capped_done"], "short result", 0),
    "写满带调用，执行完报错到上限": (["capped_call"], "short result", 1),
    "写满，纯文字": (["capped_text"], "short result", 0),
    "整局预算用完": (["call"] * 50, "x " * 900, 0),
}
# (cap_turn, over_budget) -> 局型 -> (收尾, 轮数, 写满又解析出调用的次数, 奖励)。
# 「整局预算用完」的轮数由工具返回多长定，写 None，另查：收的时候整局没超预算，再写一轮就会超。
COLLECT_EXPECTED = {
    ("continue", "zero"): {
        "正常": ("done", 3, 0, 1.0),
        "写满带调用，下一轮 done": ("done", 2, 1, 1.0),
        "写满，解析出 done": ("done", 1, 1, 1.0),
        "写满带调用，执行完报错到上限": ("too_many_errors", 1, 1, 0.25),
        "写满，纯文字": ("length", 1, 0, 1.0),
        "整局预算用完": ("budget", None, 0, 0.0),  # zero：给 0 分，不问环境核心
    },
    ("end", "judge"): {
        "正常": ("done", 3, 0, 1.0),
        # end：写满的一轮一律当作没有调用，这一局在这一轮结束，收尾记 length；解析出调用照样记一次
        "写满带调用，下一轮 done": ("length", 1, 1, 1.0),
        "写满，解析出 done": ("length", 1, 1, 1.0),
        "写满带调用，执行完报错到上限": ("length", 1, 1, 1.0),
        "写满，纯文字": ("length", 1, 0, 1.0),
        "整局预算用完": ("budget", None, 0, 1.0),  # judge：给环境核心走一步空的调用，记 agent_stop，照常取奖励
    },
}


def turn_tokens(tok, kind):
    """剧本里一轮的 token。call、done 以 <|im_end|> 收尾；capped_* 正好 1,024 个 token、没有结束符，即写满被截。"""
    eos = tok.eos_token_id

    def call_ids(name):
        return tok.encode(f"<tool_call>\n<function={name}>\n</function>\n</tool_call>", add_special_tokens=False)

    if kind == "call":
        return call_ids("toggle") + [eos]
    if kind == "done":
        return call_ids("done") + [eos]
    body = {"capped_call": call_ids("toggle"), "capped_done": call_ids("done"), "capped_text": []}[kind]
    filler = tok.encode(" lorem", add_special_tokens=False)[0]
    return body + [filler] * (CAP - len(body))


class StubParser:
    def __init__(self, tokenizer, tool_schemas):
        pass

    def __call__(self, text):
        return [{"id": f"c{i}", "name": name, "arguments": {}} for i, name in enumerate(re.findall(r"<function=(\w+)>", text))]


class StubCore:
    def __init__(self, kit):
        self.kit, self.termination_reason, self.executed_turns = kit, None, 0

    def reset(self):
        pass

    @property
    def done(self):
        return self.termination_reason is not None

    def step(self, calls):
        if not calls or any(c["name"] == "done" for c in calls):
            self.termination_reason = "agent_stop"
            return []
        self.executed_turns += 1
        if self.kit.errors_at and self.executed_turns >= self.kit.errors_at:
            self.termination_reason = "too_many_errors"
        return [types.SimpleNamespace(content=self.kit.tool_text) for _ in calls]

    def reward(self):
        return {"agent_stop": 1.0, "too_many_errors": 0.25}[self.termination_reason]


@pytest.mark.parametrize("cap_turn, over_budget", sorted(COLLECT_EXPECTED))
def test_collect_bookkeeping(tok, monkeypatch, cap_turn, over_budget):
    monkeypatch.setattr(rollout, "CallParser", StubParser)
    monkeypatch.setattr(rollout.env_core, "EpisodeCore", StubCore)
    names = list(SHAPES)
    kits = [
        types.SimpleNamespace(
            task=types.SimpleNamespace(id=name),
            tool_schemas=[],
            system_prompt=f"You are agent {k}.",  # 每局的开局提示不同，生成函数靠它认出是哪一局
            script=[turn_tokens(tok, kind) for kind in SHAPES[name][0]],
            tool_text=SHAPES[name][1],
            errors_at=SHAPES[name][2],
            used=0,
        )
        for k, name in enumerate(names)
    ]
    prompts = [rollout.render_prompt(tok, kit) for kit in kits]

    def generate(contexts):
        out = []
        for context in contexts:
            kit = next(k for k, p in zip(kits, prompts) if context[: len(p)] == p)
            ids = kit.script[kit.used]
            kit.used += 1
            out.append((ids, [SCRIPT_LOGPROB] * len(ids)))
        return out

    res = rollout.collect(kits, tok, generate, COLLECT_BUDGET, over_budget=over_budget, cap_turn=cap_turn)
    for i, (name, kit) in enumerate(zip(names, kits)):
        ending, turns, at_cap, reward = COLLECT_EXPECTED[(cap_turn, over_budget)][name]
        got = (res["ending"][i], res["num_turns"][i] if turns is not None else None, res["wrote_call_at_cap"][i], res["reward"][i])
        assert got == (ending, turns, at_cap, reward), f"{name}：(收尾, 轮数, 写满又解析出调用, 奖励) 应是 {(ending, turns, at_cap, reward)}，得到 {got}"

        consumed = kit.script[: res["num_turns"][i]]
        want_ids, want_mask, want_lps = [], [], []
        for k, ids in enumerate(consumed):
            want_ids += ids
            want_mask += [1] * len(ids)
            want_lps += [SCRIPT_LOGPROB] * len(ids)
            if ending != "budget" and k == len(consumed) - 1:
                break  # 这一局在这一轮结束，后面什么都不接
            if len(ids) >= CAP and ids[-1] != tok.eos_token_id:  # 写满了又接着走：补一个 <|im_end|>
                want_ids.append(tok.eos_token_id)
                want_mask.append(0)
                want_lps.append(0.0)
            called = re.findall(r"<function=(\w+)>", tok.decode(ids, skip_special_tokens=True))
            suffix = rollout.tool_suffix_ids(tok, [{"role": "tool", "name": n, "content": kit.tool_text} for n in called])
            want_ids += suffix
            want_mask += [0] * len(suffix)
            want_lps += [0.0] * len(suffix)
        assert res["prompt_ids"][i] == prompts[i], f"{name}：开局提示"
        assert res["completion_ids"][i] == want_ids, f"{name}：token 从第 {first_diff(res['completion_ids'][i], want_ids)} 个起不对"
        assert res["env_mask"][i] == want_mask, f"{name}：遮罩从第 {first_diff(res['env_mask'][i], want_mask)} 个起不对"
        assert res["logprobs"][i] == want_lps, f"{name}：log 概率从第 {first_diff(res['logprobs'][i], want_lps)} 个起不对"
        assert res["turn_lengths"][i] == [len(t) for t in consumed], f"{name}：每轮写了几个 token"
        assert res["turn_last_ids"][i] == [t[-1] for t in consumed], f"{name}：每轮最后一个 token"
        assert res["reward_info"][i] is None, f"{name}：桩环境核心不调 tau2 判分，明细应是 None"
        if ending == "budget":
            length = len(res["completion_ids"][i])
            assert length <= COLLECT_BUDGET < length + CAP, f"{name}：收的时候整局 {length} 个 token，应不超预算、再写一轮就超"
            assert res["num_turns"][i] > 1


# 11-28 照第二次审查加的三条：一次工具返回就超预算（P1-2，做法不改，钉住现在的样子）；正好写满时最后一个是别的停止符；
# train_grpo 把 TRL 认的结束符交给 collect。期望值写在各条里。


def collect_one(tok, monkeypatch, script, tool_text, **kwargs):
    """用上面的桩解析器、桩环境核心走一局，整局预算 COLLECT_BUDGET。返回 collect 的结果，和每轮发给生成函数的上文。"""
    monkeypatch.setattr(rollout, "CallParser", StubParser)
    monkeypatch.setattr(rollout.env_core, "EpisodeCore", StubCore)
    kit = types.SimpleNamespace(
        task=types.SimpleNamespace(id="one"), tool_schemas=[], system_prompt="You are agent 0.",
        script=script, tool_text=tool_text, errors_at=0, used=0,
    )
    contexts = []

    def generate(batch):
        contexts.extend(batch)
        ids = kit.script[kit.used]
        kit.used += 1
        return [(ids, [SCRIPT_LOGPROB] * len(ids))]

    return rollout.collect([kit], tok, generate, COLLECT_BUDGET, **kwargs), contexts


def test_collect_tool_return_can_overrun_budget(tok, monkeypatch):
    # 期望值：模型写一轮调用，工具返回比整局预算还长。这段整个接上、不截，整局超出预算；
    #   下一轮开始前查预算，不够写，收成 budget，一共 1 轮。超出的全是整局最末的工具返回，遮罩 0。
    #   发给生成函数的上文只有开局那一次，超出的那段没有发出去。
    #   最后一个 token 是工具返回模板末尾的，不是停止符，TRL 算这一局被截，和别的 budget 局一样。
    call = turn_tokens(tok, "call")
    res, contexts = collect_one(tok, monkeypatch, [call], "x " * 7000)
    ids, mask = res["completion_ids"][0], res["env_mask"][0]
    assert (res["ending"][0], res["num_turns"][0]) == ("budget", 1)
    assert len(ids) > COLLECT_BUDGET, f"整局 {len(ids)} 个 token，应超出预算 {COLLECT_BUDGET}"
    assert mask == [1] * len(call) + [0] * (len(ids) - len(call)), "模型写的一轮之后全是工具返回，遮罩 0"
    assert [len(c) for c in contexts] == [len(res["prompt_ids"][0])], "只在开局发过一次"
    assert ids[-1] not in {tok.eos_token_id, tok.pad_token_id}, "最后一个 token 不该是停止符"


def test_collect_other_stop_token_at_cap_is_not_capped(tok, monkeypatch):
    # 期望值：一轮正好 1,024 个 token，前面写了一个调用，最后一个是 <|endoftext|>（vLLM 碰到它也停）。
    #   传了 stop_ids（含它）：不算写满被截。调用照常执行，下一轮 done；收尾 done，2 轮，写满又解析出调用 0 次。
    #   不传（只认 <|im_end|>，11-28 以前的做法）：当成写满被截，cap_turn=end 下这一局就此结束；收尾 length，1 轮，1 次。
    other = tok.convert_tokens_to_ids("<|endoftext|>")
    assert other != tok.eos_token_id
    turn = turn_tokens(tok, "capped_call")[:-1] + [other]
    assert len(turn) == CAP
    got = {}
    for name, stop_ids in [("传了", [tok.eos_token_id, other]), ("不传", None)]:
        res, _ = collect_one(tok, monkeypatch, [turn, turn_tokens(tok, "done")], "short result", cap_turn="end", stop_ids=stop_ids)
        got[name] = (res["ending"][0], res["num_turns"][0], res["wrote_call_at_cap"][0])
    assert got == {"传了": ("done", 2, 0), "不传": ("length", 1, 1)}


def test_rollout_func_hands_trl_stop_ids_to_collect(monkeypatch):
    # 期望值：make_rollout_func 造的 rollout_func 把 trainer.eos_token_ids 原样交给 collect 的 stop_ids。
    #   Qwen3.5 上 TRL 认的是 [248046, 248044]，即 <|im_end|> 和 <|endoftext|>。
    got = {}

    def spy(kits, tokenizer, generate, max_episode_tokens, **kwargs):
        got.update(kwargs)
        return {"task_id": [kit.task.id for kit in kits]}

    monkeypatch.setattr(train_grpo.rollout, "collect", spy)
    monkeypatch.setattr(train_grpo.tau2_bridge, "task_kit", lambda task: types.SimpleNamespace(task=types.SimpleNamespace(id=task)))
    func = train_grpo.make_rollout_func({"t1": "t1"}, None, 100, None)
    func([[{"role": "user", "content": "t1"}]], types.SimpleNamespace(eos_token_ids=[248046, 248044]))
    assert got["stop_ids"] == [248046, 248044]


def test_real_parser_agrees_with_the_stub(tok):
    """上面的桩解析器只认 <function=名字>。这一条核对：剧本里五种轮，真的解析器（vLLM 的 qwen3_coder）解析出的调用名和桩一样。"""
    pytest.importorskip("vllm", reason="没装 vLLM（Mac 上的参照环境就没装），这一条只在训练机上跑")
    real = rollout.CallParser(tok, SUFFIX_TOOLS)
    stub = StubParser(tok, SUFFIX_TOOLS)
    for kind in ["call", "done", "capped_call", "capped_done", "capped_text"]:
        text = tok.decode(turn_tokens(tok, kind), skip_special_tokens=True)
        assert [c["name"] for c in real(text)] == [c["name"] for c in stub(text)], kind


# ======== 三、判分明细：reward_with_info ========
# 测什么：取奖励时把 tau2 判分的明细一起留下；用完把 env_core 里的 evaluate_simulation 换回原样，判分出错时也换回；
# 同一局第二次取，env_core 不再判分，明细是 None。
# 期望值：tests/fixtures/replay_episodes.json.gz 录下的一局（test_env_core.py 用的同一份），奖励是 tau2 评测时自己记的。
# 照录下的调用一轮轮走真的 env_core，奖励要和录下的一样，明细里的 reward 也一样，明细能整份写成 JSON。

FIXTURE = HERE / "fixtures" / "replay_episodes.json.gz"


def solved_recorded_episode():
    """录下的局里，调 done 收尾、奖励 1.0 的，取轮数最少的；轮数一样取排在前面的。"""
    with gzip.open(FIXTURE) as f:
        episodes = json.loads(f.read())["episodes"]
    good = [e for e in episodes if e["ending"] == "done" and e["reward"] == 1.0]
    return min(good, key=lambda e: len(e["turns"]))


def replayed_core(episode):
    """照录下的调用走一遍 env_core，走到这一局结束。"""
    task = train_grpo.tau2_bridge.load_tasks([episode["task_id"]])[episode["task_id"]]
    core = rollout.env_core.EpisodeCore(train_grpo.tau2_bridge.task_kit(task))
    core.reset()
    for turn in episode["turns"]:
        core.step(turn["calls"])
        if core.done:
            break
    return core


def test_reward_with_info_keeps_tau2_details():
    episode = solved_recorded_episode()
    core = replayed_core(episode)
    assert core.done, "录下的调用走完，这一局应该已经结束"
    original = rollout.env_core.evaluate_simulation
    reward, info = rollout.reward_with_info(core)
    assert rollout.env_core.evaluate_simulation is original, "用完要把 evaluate_simulation 换回原样"
    assert reward == episode["reward"] == 1.0
    assert info["reward"] == 1.0, "明细里的奖励要和交出去的奖励一样"
    json.dumps(info)  # 存档要整份写成 JSON
    assert rollout.reward_with_info(core) == (1.0, None), "同一局第二次取：env_core 记着奖励、不再判分，明细是 None"


def test_reward_with_info_restores_on_error(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("判分出错")

    monkeypatch.setattr(rollout.env_core, "evaluate_simulation", broken)
    core = replayed_core(solved_recorded_episode())
    with pytest.raises(ValueError, match="判分出错"):  # collect 的规矩：判分出错不接住
        rollout.reward_with_info(core)
    assert rollout.env_core.evaluate_simulation is broken, "判分出错时也要把包装撤掉"


# ======== 四、排题 ========
# 测什么：build_schedule 说明里写的几条规则；parse_category_weights、category_of 读权重和类别。
# 期望值：由规则推出来的数，写在各条里；外加一条取自真的运行记录：冒烟训练 T01 的 run_config.json。

SIX = ["[a]a1", "[a]a2", "[a]a3", "[a]a4", "[b]b1", "[b]b2"]  # a 类 4 道，b 类 2 道


def test_schedule_steps_have_distinct_tasks():
    for weights in ({"a": 1, "b": 1}, {"a": 1, "b": 2}, {"a": 3, "b": 0}):
        schedule = train_grpo.build_schedule(SIX, weights, 2, 50, seed=1)
        assert len(schedule) == 50
        for step in schedule:
            assert len(step) == 2 and len(set(step)) == 2, f"权重 {weights}：一步里有重复的题 {step}"


def test_schedule_weight_one_uses_whole_list_before_repeating():
    # 权重都是 1、清单 6 道、每步 2 道：每 3 步恰好把 6 道题各用一遍
    schedule = train_grpo.build_schedule(SIX, {"a": 1, "b": 1}, 2, 12, seed=3)
    for start in range(0, 12, 3):
        assert sorted(t for step in schedule[start : start + 3] for t in step) == sorted(SIX)


def test_schedule_weight_counts_per_task():
    # 丁 3：权重按题算。权重都是 1 时，a 类 4 道、b 类 2 道，300 步共 600 次里 a 类出现 400 次、b 类 200 次，不是各占一半
    schedule = train_grpo.build_schedule(SIX, {"a": 1, "b": 1}, 2, 300, seed=5)
    assert Counter(train_grpo.category_of(t) for step in schedule for t in step) == {"a": 400, "b": 200}
    # b 类权重改成 2：b 类每道题出现的次数，约是 a 类每道题的 2 倍
    schedule = train_grpo.build_schedule(SIX, {"a": 1, "b": 2}, 2, 300, seed=5)
    per_task = Counter(t for step in schedule for t in step)
    ratio = (sum(per_task[t] for t in SIX[4:]) / 2) / (sum(per_task[t] for t in SIX[:4]) / 4)
    assert 1.9 <= ratio <= 2.1, ratio


def test_schedule_weight_zero_never_used():
    schedule = train_grpo.build_schedule(SIX, {"a": 1, "b": 0}, 2, 30, seed=2)
    assert {train_grpo.category_of(t) for step in schedule for t in step} == {"a"}


def test_schedule_prefix_is_stable():
    # 接着训靠这一条对排题：总步数加大，前面那些步排到的题不变。b 类权重 2，好让一步里重复的题被放到后面去的情形也出现
    for weights in ({"a": 1, "b": 1}, {"a": 1, "b": 2}):
        long = train_grpo.build_schedule(SIX, weights, 2, 40, seed=9)
        for steps in (1, 7, 25):
            assert long[:steps] == train_grpo.build_schedule(SIX, weights, 2, steps, seed=9)


def test_schedule_needs_enough_usable_tasks():
    with pytest.raises(SystemExit, match="权重大于 0 的题只有 2 道"):
        train_grpo.build_schedule(SIX, {"a": 0, "b": 1}, 3, 1, seed=0)


def test_schedule_reproduces_t01_record():
    # 冒烟训练 T01 的 run_config.json 记的：--tasks-file data/splits/train_list.txt（105 道题）、--num-tasks 2、
    # --max-steps 20、--seed 42、三类权重 1:1:1，用到 40 道不同的题，三类出现 16、14、10 次。
    # 清单或排题的规则一改，这一条就会不过，那时要说明 T01 的排题复现不出来了。
    ids = train_grpo.read_ids(HERE.parent / "data" / "splits" / "train_list.txt")
    assert len(ids) == 105
    weights = train_grpo.parse_category_weights("mms_issue=1,mobile_data_issue=1,service_issue=1", ids)
    schedule = train_grpo.build_schedule(ids, weights, 2, 20, 42)
    assert len({t for step in schedule for t in step}) == 40
    assert Counter(train_grpo.category_of(t) for step in schedule for t in step) == {"mms_issue": 16, "mobile_data_issue": 14, "service_issue": 10}


def test_parse_category_weights():
    assert train_grpo.parse_category_weights(" a=2 , b=0", SIX) == {"a": 2, "b": 0}
    for bad in ["a=1", "a=1,b=1,c=1", "a=1,b=x", "a=1,b=-1", "a=1,b", "a=1,,b=1"]:
        with pytest.raises(SystemExit):
            train_grpo.parse_category_weights(bad, SIX)


def test_category_of():
    assert train_grpo.category_of("[mms_issue]airplane_mode_on|x") == "mms_issue"
    with pytest.raises(SystemExit):
        train_grpo.category_of("mms_issue_without_brackets")


# ======== 五、裁补齐 ========
# 测什么：LoggedGRPOTrainer 改写的 _get_per_token_logps_and_entropies：过模型前裁掉小批两头全是补齐的列，算完补回原宽度。
# 期望值：每局单独过模型、一个补齐都没有时算出的 log 概率；每个小批过模型的宽度，按下面 TRIM_LENS 手算。
# 小模型照 Qwen3.5-2B 的层排法（3 层门控 DeltaNet 加 1 层全注意力），随机初始化、fp32、CPU。CPU 上线性注意力走 transformers
# 自带的 torch 实现，不是 fla，所以这里只核下标、形状和补齐的语义，不核显卡上的数值（显卡上的数值对照在训练机上另做过）。
# 改自代码审查时的对照：那次真 token 上的最大差，TRL 原路径和裁补齐小批 2 是 4.8e-7，小批 1 是 0。

TRIM_LENS = [(37, 50), (29, 81), (40, 12)]  # 三局的 (开局提示长, 提示之后长)。补齐后一批宽 40 + 81 = 121 列


@pytest.fixture(scope="module")
def trim():
    from transformers.models.qwen3_5 import modeling_qwen3_5

    with pytest.MonkeyPatch.context() as mp:
        # 训练机上装了 fla，线性注意力会走它的 Triton 内核；可这个文件把显卡藏起来了，Triton 跑不了（报 0 active drivers）。
        # 这一组换回 transformers 自带的 torch 实现：函数外面那层包装是 functools.wraps 做的，__wrapped__ 就是它。
        # Mac 上没装 fla，本来走的就是它。
        for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            mp.setattr(modeling_qwen3_5, name, getattr(modeling_qwen3_5, name).__wrapped__)
        yield build_trim_case()


def build_trim_case():
    import torch
    from contextlib import nullcontext

    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from trl.trainer.utils import add_fused_lm_head, pad

    torch.manual_seed(0)
    text = dict(
        vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=64,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "mrope_section": [3, 3, 2], "mrope_interleaved": True, "partial_rotary_factor": 0.25},
        tie_word_embeddings=True, pad_token_id=0, eos_token_id=1,
    )
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    config = Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True, image_token_id=299, video_token_id=298)
    model = Qwen3_5ForConditionalGeneration(config).float().eval()
    add_fused_lm_head(model, temperature=1.0, outputs=("log_probs", "entropy"))

    trainer_class = train_grpo.make_trainer_class()
    fake = trainer_class.__new__(trainer_class)  # 不走 __init__：只用到改写的这一个方法和 TRL 原来的那个
    fake.trim_padding = True
    fake._micro_tokens = []
    fake.state = types.SimpleNamespace(global_step=0)
    fake.args = types.SimpleNamespace(report_to=[])
    fake.accelerator = types.SimpleNamespace(is_main_process=True, autocast=lambda: nullcontext())

    g = torch.Generator().manual_seed(1)
    prompts = [torch.randint(2, 290, (p,), generator=g) for p, _ in TRIM_LENS]
    comps = [torch.randint(2, 290, (c,), generator=g) for _, c in TRIM_LENS]
    ids = torch.cat([pad(prompts, padding_value=0, padding_side="left"), pad(comps, padding_value=0, padding_side="right")], 1)
    mask = torch.cat(
        [pad([torch.ones_like(x) for x in prompts], padding_value=0, padding_side="left"), pad([torch.ones_like(x) for x in comps], padding_value=0, padding_side="right")],
        1,
    )
    keep = max(c for _, c in TRIM_LENS)
    with torch.no_grad():
        alone = []
        for p, c in zip(prompts, comps):
            x = torch.cat([p, c])[None]
            logps, _, _ = trainer_class.__mro__[1]._get_per_token_logps_and_entropies(fake, model, x, torch.ones_like(x), c.numel(), batch_size=1)
            alone.append(logps[0])
    return dict(model=model, fake=fake, ids=ids, mask=mask, keep=keep, alone=alone, parent=trainer_class.__mro__[1])


def test_trim_matches_each_episode_alone(trim):
    import torch

    fake, model, ids, mask, keep = trim["fake"], trim["model"], trim["ids"], trim["mask"], trim["keep"]
    with torch.no_grad():
        results = {
            "TRL 原路径，小批 1": trim["parent"]._get_per_token_logps_and_entropies(fake, model, ids, mask, keep, batch_size=1)[0],
            "裁补齐，小批 1": fake._get_per_token_logps_and_entropies(model, ids, mask, keep, batch_size=1)[0],
            "裁补齐，小批 2": fake._get_per_token_logps_and_entropies(model, ids, mask, keep, batch_size=2)[0],
        }
    for name, got in results.items():
        assert tuple(got.shape) == (3, keep), f"{name}：形状"
        for i, (_, c) in enumerate(TRIM_LENS):
            worst = (got[i, :c] - trim["alone"][i]).abs().max().item()
            assert worst < 1e-5, f"{name}：第 {i} 局真 token 上和单独算的最大差 {worst:.2e}"
    tail = results["裁补齐，小批 1"]
    for i, (_, c) in enumerate(TRIM_LENS):
        assert (tail[i, c:] == 0).all(), "小批 1 时右边的补齐全被裁掉，补回来的位置应是 0"


def test_trim_records_widths_only_when_training(trim):
    # 宽度只在求梯度的那一遍记。小批 1：每局 提示长 + 提示之后长，即 87、110、52。
    # 小批 2：第 1、2 局一起，左边两局都是补齐的有 3 列（40 - 37），右边第 2 局一直写到最后、一列不裁，121 - 3 = 118；第 3 局单独，52。
    import torch

    fake, model, ids, mask, keep = trim["fake"], trim["model"], trim["ids"], trim["mask"], trim["keep"]
    fake._micro_tokens = []
    with torch.no_grad():
        fake._get_per_token_logps_and_entropies(model, ids, mask, keep, batch_size=1)
    assert fake._micro_tokens == []
    for batch_size, widths in [(1, [87, 110, 52]), (2, [118, 52])]:
        fake._micro_tokens = []
        with torch.enable_grad():
            fake._get_per_token_logps_and_entropies(model, ids, mask, keep, batch_size=batch_size)
        assert fake._micro_tokens == widths, f"小批 {batch_size}"


# ======== 六、命令行与启动检查：parse_args ========
# 测什么：训练前不用载入模型就能做的检查；8 个新参数都不写时，和 11-27 以前一样；main() 把它们原样交给 GRPOConfig。
# 11-28 第三次审查加：main() 等启动检查都过了、进了 trainer.train() 才写记录；只存最终模型也看盘。
# 11-28 联网查后加：vLLM 清前缀缓存不成功就停。经 main() 核一次，拿装着的 TRL 推权重的那段代码核一次。
# 期望值：parse_args 里每条检查的规则（见各条匹配的报错文字），训练前定下的参数名与默认值，
# --beta、--loss-type 的默认值等于 TRL 1.17.1 的默认值（11-27 以前不传这两个，用的就是 TRL 的默认值）。


def train_argv(run_dir, *extra, **override):
    """一条齐全的训练命令行。override 的键是参数名去掉 -- 后把 - 换成 _，值是 None 就不写这个参数。"""
    values = {
        "--tasks-file": "data/splits/train_list.txt", "--num-tasks": "2", "--num-generations": "2",
        "--max-episode-tokens": "16384", "--category-weights": "a=1,b=1", "--over-budget": "zero",
        "--cap-turn": "end", "--mask-truncated": "on", "--is-mode": "sequence_mask",
        "--gradient-checkpointing": "on", "--micro-batch": "2", "--learning-rate": "1e-6",
        "--max-steps": "10", "--seed": "42", "--wandb": "off", "--output-dir": str(run_dir),
    }
    for key, value in override.items():
        flag = "--" + key.replace("_", "-")
        if value is None:
            values.pop(flag)
        else:
            values[flag] = str(value)
    return [x for pair in values.items() for x in pair] + list(extra)


def test_old_command_keeps_old_behaviour(tmp_path):
    args = train_grpo.parse_args(train_argv(tmp_path / "run"))
    got = (args.save_steps, args.save_only_model, args.save_total_limit, args.resume_from, args.lr_scheduler, args.warmup_steps)
    assert got == (0, None, None, None, "constant", 0), "6 个新参数都不写：中途不存检查点、学习率全程不变、不预热"
    assert (args.beta, args.loss_type) == (0.0, "dapo"), "不加 KL 项，损失按 dapo 平均"


def test_beta_and_loss_type_defaults_are_trl_defaults():
    import dataclasses

    from trl import GRPOConfig

    defaults = {f.name: f.default for f in dataclasses.fields(GRPOConfig)}
    assert (defaults["beta"], defaults["loss_type"]) == (0.0, "dapo"), "TRL 升版改了默认值，--beta、--loss-type 的默认值要跟着核"


def test_sample_only_defaults_unchanged(tmp_path):
    args = train_grpo.parse_args(["--sample-only", "--tasks-file", "x", "--num-tasks", "2", "--num-generations", "4", "--max-episode-tokens", "16384"])
    assert (args.seed, args.output_dir) == (42, os.path.expanduser("~/ai/artifacts/runs/sample-only"))


def test_missing_training_args_are_listed(tmp_path):
    with pytest.raises(SystemExit, match="没写的有 2 个") as stop:
        train_grpo.parse_args(train_argv(tmp_path / "run", seed=None, wandb=None))
    assert "--seed" in str(stop.value) and "--wandb" in str(stop.value)


REFUSED = {
    "整局预算小于每轮上限": ([], {"max_episode_tokens": 1000}, "小于每轮上限 1024"),
    "一步的局数不能被小批整除": ([], {"micro_batch": 3}, "不能被 --micro-batch 3 整除"),
    "存检查点没说存不存优化器": (["--save-steps", "5"], {}, "要写 --save-only-model on 或 off"),
    "只写存法、没写隔几步存": (["--save-only-model", "on"], {}, "却没写 --save-steps"),
    "只写最多留几个、没写隔几步存": (["--save-total-limit", "2"], {}, "却没写 --save-steps"),
    "最多留 0 个": (["--save-steps", "5", "--save-only-model", "on", "--save-total-limit", "0"], {}, "至少是 1"),
    "负的步数": (["--save-steps", "-1"], {}, "不能是负数"),
    "constant 写了预热": (["--warmup-steps", "2"], {}, "不认预热"),
    "预热不短于总步数": (["--lr-scheduler", "cosine", "--warmup-steps", "10"], {}, "不小于 --max-steps 10"),
    "负的 beta": (["--beta", "-0.01"], {}, "--beta -0.01 要是不小于 0 的数"),
    "beta 不是数": (["--beta", "nan"], {}, "--beta nan 要是不小于 0 的数"),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_startup_checks_refuse(tmp_path, case):
    extra, override, why = REFUSED[case]
    with pytest.raises(SystemExit, match=re.escape(why)):
        train_grpo.parse_args(train_argv(tmp_path / "run", *extra, **override))


def test_startup_checks_accept_new_flags(tmp_path):
    args = train_grpo.parse_args(train_argv(tmp_path / "run", "--lr-scheduler", "constant_with_warmup", "--warmup-steps", "2"))
    assert (args.lr_scheduler, args.warmup_steps) == ("constant_with_warmup", 2)
    args = train_grpo.parse_args(train_argv(tmp_path / "run", "--save-steps", "5", "--save-only-model", "off", "--save-total-limit", "2"))
    assert (args.save_steps, args.save_only_model, args.save_total_limit) == (5, "off", 2)
    args = train_grpo.parse_args(train_argv(tmp_path / "run", "--beta", "0.001", "--loss-type", "grpo"))
    assert (args.beta, args.loss_type) == (0.001, "grpo")


def test_loss_type_is_dapo_or_grpo(tmp_path, capsys):
    with pytest.raises(SystemExit):
        train_grpo.parse_args(train_argv(tmp_path / "run", "--loss-type", "bnpo"))
    assert "--loss-type" in capsys.readouterr().err, "TRL 别的几种平均法这里不开放"


def test_main_hands_new_flags_to_grpo_config(tmp_path, monkeypatch):
    # 测 main() 训练那一段：命令行的参数交到 GRPOConfig 手里时是什么。
    # 在 GRPOConfig 那一下截住；题包、分词器、启动检查换成假的，不载模型、不用卡。
    # 期望值：不写新参数时是原来的样子（beta 0、dapo、constant、不预热、不存检查点）；写了就原样交过去。
    # 11-28 第三次审查以后，记录到 trainer.train() 开头才写：停在 GRPOConfig 的，输出目录是空的。
    # run_config.json 记的是什么，见下面用 run_main 的几条。
    import transformers
    import trl

    class Stop(Exception):
        pass

    got = {}

    def fake_config(**kwargs):
        got.clear()
        got.update(kwargs)
        raise Stop

    monkeypatch.setattr(trl, "GRPOConfig", fake_config)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(train_grpo.tau2_bridge, "load_tasks", lambda ids: {t: t for t in ids})
    monkeypatch.setattr(train_grpo, "check_context_fits", lambda tasks, tokenizer, budget: {t: 100 for t in tasks})
    tasks_file = tmp_path / "tasks.txt"
    tasks_file.write_text("\n".join(SIX) + "\n")
    cases = {
        "old": ((), dict(beta=0.0, loss_type="dapo", lr_scheduler_type="constant", warmup_steps=0, save_strategy="no")),
        "new": (
            ("--beta", "0.001", "--loss-type", "grpo", "--lr-scheduler", "cosine", "--warmup-steps", "2",
             "--save-steps", "5", "--save-only-model", "on", "--save-total-limit", "2"),
            dict(beta=0.001, loss_type="grpo", lr_scheduler_type="cosine", warmup_steps=2, save_strategy="steps",
                 save_steps=5, save_only_model=True, save_total_limit=2),
        ),
    }
    for name, (extra, want) in cases.items():
        run = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["train_grpo.py", *train_argv(run, *extra, tasks_file=tasks_file)])
        with pytest.raises(Stop):
            train_grpo.main()
        assert {k: got.get(k) for k in want} == want, name
        assert list(run.iterdir()) == [], f"{name}：停在 GRPOConfig，run_config.json、schedule.json、代码改动都还没写"


# 输出目录里留下了什么 -> (留下的文件, 有没有检查点, 报错里的话)。
# 只有 run_config.json 那一种是 11-28 第三次审查加的：记录到 trainer.train() 开头才写，有它没有 steps.jsonl，
# 是在记下第 1 步之前停下的，报错说清怎么回事
USED_BEFORE = {
    "有 steps.jsonl": (["steps.jsonl"], False, "是跑过的训练"),
    "两样都有": (["steps.jsonl", "run_config.json"], False, "是跑过的训练"),
    "只有 run_config.json": (["run_config.json"], False, "在记下第 1 步之前就停了"),
    "只有 run_config.json 和检查点": (["run_config.json"], True, "是跑过的训练"),
}


@pytest.mark.parametrize("case", sorted(USED_BEFORE))
def test_output_dir_used_before_needs_resume(tmp_path, case):
    left_behind, has_checkpoint, why = USED_BEFORE[case]
    run = tmp_path / "run"
    run.mkdir()
    for name in left_behind:
        (run / name).write_text("{}\n")
    if has_checkpoint:
        add_checkpoint(run, 2)
    with pytest.raises(SystemExit, match=why):
        train_grpo.parse_args(train_argv(run))
    assert train_grpo.parse_args(train_argv(run, "--resume-from", str(run / "checkpoint-2"))).resume_from


def run_main(monkeypatch, run, *extra, free_gib, tasks_file, fail_before_callbacks=None, reset_ok=True):
    """照 main() 训练那一段走到 trainer.train()，返回各回调的 on_train_begin 调完那一刻输出目录里的样子；
    没走到就抛出 main() 的报错。
    换成假的：模型、vLLM 和 TRL 的训练器（假模型是 20 个参数的 torch.nn.Linear，fp32），GRPOConfig，分词器，题包，
    显存读数，代码改动（固定是一份 code-标签.diff），盘上剩多少（free_gib）。排题、check_resume、看盘、写记录都是真的。
    假的 train() 照 transformers 的顺序：先载检查点（这里只把步数记成检查点的步数），再挨个调回调的 on_train_begin，
    然后开训：照 TRL，第 1 步采样之前把权重推给 vLLM、清前缀缓存（假的 vLLM 清没清掉，答 reset_ok），再记下目录的样子。
    fail_before_callbacks 给一个异常时，train() 在调回调之前就抛出它，模拟载检查点出错、wandb 连不上。"""
    import torch
    import transformers
    import trl

    seen = {}

    class FakeLLM:
        def reset_prefix_cache(self):
            return reset_ok

    class FakeTrainer:
        def __init__(self, args, **kwargs):
            self.args, self.callbacks = args, []
            self.model = torch.nn.Linear(4, 4)
            self.eos_token_ids = [248046, 248044]
            self.vllm_generation = types.SimpleNamespace(llm=FakeLLM())
            self.state = types.SimpleNamespace(global_step=0)

        def add_callback(self, callback):
            self.callbacks.append(callback)

        def train(self, resume_from_checkpoint=None):
            if fail_before_callbacks is not None:
                raise fail_before_callbacks
            if resume_from_checkpoint:
                self.state.global_step = train_grpo.checkpoint_number(resume_from_checkpoint)
            for callback in self.callbacks:
                callback.on_train_begin(self.args, None, None)
            seen["reset"] = self.vllm_generation.llm.reset_prefix_cache()
            run_dir = self.run_dir
            steps = run_dir / "steps.jsonl"
            seen.update(
                resume_from=resume_from_checkpoint,
                files=sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file()),
                run_config=json.loads((run_dir / "run_config.json").read_text(encoding="utf-8")),
                steps=steps.read_text() if steps.exists() else None,
            )

        def save_model(self, path):
            seen["saved_to"] = path

    monkeypatch.setattr(trl, "GRPOConfig", lambda **kwargs: types.SimpleNamespace(to_dict=lambda: dict(kwargs)))
    monkeypatch.setattr(train_grpo, "make_trainer_class", lambda: FakeTrainer)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: types.SimpleNamespace(eos_token_id=248046, pad_token_id=248044)
    )
    monkeypatch.setattr(train_grpo.tau2_bridge, "load_tasks", lambda ids: {t: t for t in ids})
    monkeypatch.setattr(train_grpo, "check_context_fits", lambda tasks, tokenizer, budget: {t: 100 for t in tasks})
    monkeypatch.setattr(train_grpo, "code_state", lambda tag: ({"commit": "abc1234"}, {f"code-{tag}.diff": b"diff\n"}))
    monkeypatch.setattr(train_grpo, "memory_and_kl_lines", lambda *a, **k: [])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: types.SimpleNamespace(total_memory=0))
    monkeypatch.setattr(train_grpo.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=free_gib * train_grpo.GIB))
    monkeypatch.setattr(sys, "argv", ["train_grpo.py", *train_argv(run, *extra, tasks_file=tasks_file)])
    train_grpo.main()
    return seen


def test_main_new_run_writes_nothing_until_startup_checks_pass(tmp_path, monkeypatch):
    # 11-28 第三次审查两处：只存最终模型也看盘；看盘没过、wandb 没起来，输出目录里一样记录都不留，
    # 同一条命令再跑不会被当成跑过的训练。
    # 期望值：假模型 20 个参数，最终模型 80 字节，加 5 GiB 余量，盘上只剩 5 GiB 时放不下、6 GiB 时放得下。
    # 放得下、train() 里调完各回调的 on_train_begin 以后，代码改动、run_config.json、schedule.json 已经写好；
    # run_config.json 里有看盘那句、交给 GRPOConfig 的全部配置、模型的几个数，命令行写的 --beta、--loss-type 原样记下
    tasks_file = tmp_path / "tasks.txt"
    tasks_file.write_text("\n".join(SIX) + "\n")
    run = tmp_path / "new"
    flags = ("--save-final", "--beta", "0.001", "--loss-type", "grpo")
    with pytest.raises(SystemExit, match="中途不存检查点.*放不下"):
        run_main(monkeypatch, run, *flags, free_gib=5, tasks_file=tasks_file)
    assert list(run.iterdir()) == [], "看盘没过：一样记录都不留"
    with pytest.raises(KeyboardInterrupt):  # wandb 卡在初始化，按了 Ctrl-C
        run_main(monkeypatch, run, *flags, free_gib=6, tasks_file=tasks_file, fail_before_callbacks=KeyboardInterrupt())
    assert list(run.iterdir()) == [], "wandb 没起来：一样记录都不留"
    seen = run_main(monkeypatch, run, *flags, free_gib=6, tasks_file=tasks_file)
    assert seen["files"] == ["code-start.diff", "run_config.json", "schedule.json"]
    config = seen["run_config"]
    assert config["disk_check"].startswith("[存盘] 中途不存检查点；训完把模型存进 final/")
    assert (config["args"]["beta"], config["args"]["loss_type"]) == (0.001, "grpo")
    assert (config["grpo_config"]["beta"], config["grpo_config"]["save_strategy"]) == (0.001, "no")
    assert (config["model_facts"]["total_params"], config["model_facts"]["trainable_params"]) == (20, 20)
    assert config["code"] == {"commit": "abc1234"} and config["tasks_in_list"] == 6
    assert json.loads((run / "schedule.json").read_text()) == schedule_for(train_grpo.parse_args(train_argv(tmp_path / "x", tasks_file=tasks_file)))
    assert seen["saved_to"] == str(run / "final")


def test_main_resume_moves_old_records_only_after_startup_checks_pass(tmp_path, monkeypatch, capsys):
    # 11-28 第三次审查：接着训时，看盘没过、载检查点出错，原来第 4 步以后的记录不挪，run_config.json 不登记这次接着训，
    # 一个文件都不动；都过了，train() 里调 on_train_begin 时才挪、才登记。
    # 期望值：原来跑到第 6 步、第 4 步存了检查点；从第 4 步接着训到第 10 步，每 2 步存一个带优化器状态的，
    # 要存第 6、8、10 步 3 个，一个 240 字节（20 × 4 + 20 × 8），加 5 GiB 余量：5 GiB 放不下，6 GiB 放得下。
    # 挪走的是第 5、6 步的 2 行记录和 2 份存档
    tasks_file = tmp_path / "tasks.txt"
    tasks_file.write_text("\n".join(SIX) + "\n")
    run = make_run(tmp_path, tasks_file=tasks_file)
    (run / "rollouts").mkdir()
    for k in range(1, 7):
        (run / "rollouts" / f"step-{k:04d}.json.gz").write_bytes(b"")
    lines = [json.dumps({"step": k, "episodes": {}}) + "\n" for k in range(1, 7)]
    (run / "steps.jsonl").write_text("".join(lines))

    def snapshot():
        return {str(p.relative_to(run)): p.read_bytes() for p in run.rglob("*") if p.is_file()}

    before = snapshot()
    flags = ("--resume-from", str(run / "checkpoint-4"), *SAVE_FLAGS)
    with pytest.raises(SystemExit, match="放不下"):
        run_main(monkeypatch, run, *flags, free_gib=5, tasks_file=tasks_file)
    assert snapshot() == before, "看盘没过：一个文件都不动"
    with pytest.raises(RuntimeError):
        run_main(monkeypatch, run, *flags, free_gib=6, tasks_file=tasks_file, fail_before_callbacks=RuntimeError("检查点载不进来"))
    assert snapshot() == before, "载检查点出错：一个文件都不动"
    assert "挪到了" not in capsys.readouterr().out
    seen = run_main(monkeypatch, run, *flags, free_gib=6, tasks_file=tasks_file)
    assert seen["resume_from"] == str((run / "checkpoint-4").resolve())
    assert seen["steps"] == "".join(lines[:4]), "开训时，第 4 步以后的行已经挪走"
    assert "code-resume-4.diff" in seen["files"]
    assert [f for f in seen["files"] if f.startswith("rollouts/")] == [f"rollouts/step-{k:04d}.json.gz" for k in range(1, 5)]
    (record,) = seen["run_config"]["resumes"]
    assert (record["step"], record["set_aside"]["steps_lines"], record["set_aside"]["rollouts"]) == (4, 2, ["step-0005.json.gz", "step-0006.json.gz"])
    assert record["disk_check"].startswith("[存盘] 每 2 步存一个检查点，最后一步也存，这次一共存 3 个")
    assert "grpo_config" in record and "model_facts" in record
    assert seen["run_config"]["args"] == json.loads(before["run_config.json"])["args"], "原来那次的 args 不动"
    assert "原来第 4 步以后的 2 行记录、2 份存档挪到了 stale-after-step-4-" in capsys.readouterr().out
    with pytest.raises(SystemExit, match=r"第 5 步采样之前.*清前缀缓存却没成功.*最近的检查点：\S*checkpoint-4。"):
        run_main(monkeypatch, run, *flags, free_gib=6, tasks_file=tasks_file, reset_ok=False)


def test_main_stops_when_vllm_cannot_clear_prefix_cache(tmp_path, monkeypatch):
    # 11-28 联网查后加的：TRL 每步把新权重推给 vLLM 以后清前缀缓存，不看清没清掉。main() 建好 trainer 就包上一层，清不掉就停。
    # 期望值：假的 vLLM 答清掉了（True），照常往下走，TRL 拿到的仍是 True；答没清掉（False），停在第 1 步采样之前，
    # 这时输出目录里还没有检查点
    tasks_file = tmp_path / "tasks.txt"
    tasks_file.write_text("\n".join(SIX) + "\n")
    seen = run_main(monkeypatch, tmp_path / "ok", free_gib=6, tasks_file=tasks_file)
    assert seen["reset"] is True
    with pytest.raises(SystemExit, match=r"第 1 步采样之前.*清前缀缓存却没成功.*最近的检查点：没有。"):
        run_main(monkeypatch, tmp_path / "bad", free_gib=6, tasks_file=tasks_file, reset_ok=False)


def test_prefix_cache_guard_catches_trl_weight_sync(tmp_path):
    # 11-28 联网查后加的：包的那一层要拦得住 TRL 自己的调用。这里直接跑装着的 TRL 的 VLLMGeneration.sync_weights，
    # 走 colocate 那条路：逐个参数调 vLLM 模型的 load_weights，再调 self.llm.reset_prefix_cache()。vLLM 换成桩。
    # 期望值：桩依次答 True、None、False。前两次照常推完权重、不停；第三次停，报错里是第 7 步、最近的检查点 checkpoint-6
    from trl.generation.vllm_generation import VLLMGeneration

    answers, loaded = [True, None, False], []

    class StubLLM:
        def reset_prefix_cache(self, *args, **kwargs):
            return answers.pop(0)

    llm = StubLLM()
    runner = types.SimpleNamespace(model=types.SimpleNamespace(load_weights=loaded.extend))
    llm.llm_engine = types.SimpleNamespace(model_executor=types.SimpleNamespace(driver_worker=types.SimpleNamespace(model_runner=runner)))
    generation = types.SimpleNamespace(
        mode="colocate", enable_sleep_mode=False, accelerator=None, llm=llm, _iter_named_params=lambda: iter([("w", 1.0)])
    )
    add_checkpoint(tmp_path, 6)
    trainer = types.SimpleNamespace(vllm_generation=generation, state=types.SimpleNamespace(global_step=6), run_dir=tmp_path)
    train_grpo.guard_prefix_cache_reset(trainer)
    VLLMGeneration.sync_weights(generation)
    VLLMGeneration.sync_weights(generation)
    with pytest.raises(SystemExit, match=r"第 7 步采样之前.*清前缀缓存却没成功.*最近的检查点：\S*checkpoint-6。"):
        VLLMGeneration.sync_weights(generation)
    assert loaded == [("w", 1.0)] * 3 and answers == []


# ======== 七、接着训用的小函数 ========
# 测什么：nonfinite_fields（出 NaN 就停靠它判）、检查点目录的几个小函数、check_resume 的五样检查、
# set_aside_records_after 挪走旧记录、check_disk_for_checkpoints 算要占多少盘。
# 期望值：各函数说明里写的规则，按规则手算的数写在各条里。造的检查点只有 trainer_state.json 和空的 optimizer.pt、scheduler.pt，
# 真的检查点长什么样，第九组用 transformers 真存出来的核。


def test_nonfinite_fields():
    assert train_grpo.nonfinite_fields({"loss": 0.5, "grad_norm": 3.4}) == {}
    assert set(train_grpo.nonfinite_fields({"loss": float("nan"), "grad_norm": 1.0})) == {"loss"}
    assert set(train_grpo.nonfinite_fields({"loss": 0.1, "grad_norm": float("-inf")})) == {"grad_norm"}
    assert train_grpo.nonfinite_fields({"train_runtime": 3.0, "train_loss": float("nan")}) == {}  # TRL 收尾那一行不查


def add_checkpoint(run, step, kind="full"):
    """在输出目录里造一个检查点目录。full 是带优化器状态的。"""
    ckpt = run / f"checkpoint-{step}"
    ckpt.mkdir(parents=True)
    (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    if kind == "full":
        (ckpt / "optimizer.pt").write_text("")
        (ckpt / "scheduler.pt").write_text("")
    return ckpt


def test_checkpoint_helpers(tmp_path):
    for name in ["checkpoint-10", "checkpoint-9", "checkpoint-x", "ckpt-3"]:
        (tmp_path / name).mkdir()
    (tmp_path / "checkpoint-11").write_text("")  # 是文件，不是目录
    assert [p.name for p in train_grpo.list_checkpoints(tmp_path)] == ["checkpoint-9", "checkpoint-10"]  # 按步数，不按字面
    assert train_grpo.latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-10")
    assert train_grpo.latest_checkpoint(tmp_path / "checkpoint-9") is None
    ckpt = tmp_path / "checkpoint-9"
    assert train_grpo.checkpoint_kind(ckpt) == "model_only"
    (ckpt / "optimizer.pt").write_text("")
    assert train_grpo.checkpoint_kind(ckpt) == "model_only", "只有 optimizer.pt 时，transformers 两样都不载入"
    (ckpt / "scheduler.pt").write_text("")
    assert train_grpo.checkpoint_kind(ckpt) == "full"
    (ckpt / "sub").mkdir()
    (ckpt / "sub" / "a.bin").write_bytes(b"x" * 1000)
    assert train_grpo.checkpoint_bytes(ckpt) == 1000, "子目录里的文件也算，空文件算 0"


SAVE_FLAGS = ("--save-steps", "2", "--save-only-model", "off")


def schedule_for(args):
    weights = train_grpo.parse_category_weights(args.category_weights, SIX)
    return train_grpo.build_schedule(SIX, weights, args.num_tasks, args.max_steps, args.seed)


def make_run(tmp_path, *old_extra, kind="full", drop_keys=(), **old_override):
    """造一个跑过 4 步的输出目录：原来那次的 run_config.json、schedule.json，和第 4 步的检查点。"""
    run = tmp_path / "run"
    old = train_grpo.parse_args(train_argv(run, *SAVE_FLAGS, *old_extra, **old_override))
    run.mkdir()
    record = {k: v for k, v in vars(old).items() if k not in drop_keys}
    train_grpo.write_json(run / "run_config.json", {"args": record})
    (run / "schedule.json").write_text(json.dumps(schedule_for(old)))
    add_checkpoint(run, 4, kind)
    return run


def resume(run, step, *extra, **override):
    args = train_grpo.parse_args(train_argv(run, "--resume-from", str(run / f"checkpoint-{step}"), *SAVE_FLAGS, *extra, **override))
    return train_grpo.check_resume(args, run, schedule_for(args))


def test_resume_full_with_more_steps(tmp_path):
    run = make_run(tmp_path)
    got = resume(run, 4, max_steps=12)
    assert (got["step"], got["kind"], got["from"]) == (4, "full", str((run / "checkpoint-4").resolve()))
    assert got["args_changed"]["max_steps"] == (10, 12), "总步数可以改，改了要记下来"


def test_resume_model_only_with_constant_lr(tmp_path):
    assert resume(make_run(tmp_path, kind="model_only"), 4)["kind"] == "model_only"


def test_resume_refuses_model_only_with_lr_schedule(tmp_path):
    flags = ("--lr-scheduler", "constant_with_warmup", "--warmup-steps", "2")
    run = make_run(tmp_path, *flags, kind="model_only")
    with pytest.raises(SystemExit, match="只存了模型"):
        resume(run, 4, *flags)


def test_resume_refuses_new_total_steps_with_decaying_lr(tmp_path):
    run = make_run(tmp_path, "--lr-scheduler", "cosine")
    with pytest.raises(SystemExit, match="--max-steps 不能改"):
        resume(run, 4, "--lr-scheduler", "cosine", max_steps=12)
    assert resume(run, 4, "--lr-scheduler", "cosine")["kind"] == "full"


def test_resume_refuses_changed_training_args(tmp_path):
    run = make_run(tmp_path)
    with pytest.raises(SystemExit, match="--learning-rate：原来是 1e-06，这次是 2e-06"):
        resume(run, 4, learning_rate="2e-6")


def test_resume_refuses_changed_beta_or_loss_type(tmp_path):
    run = make_run(tmp_path, "--beta", "0.001")
    assert resume(run, 4, "--beta", "0.001")["kind"] == "full"
    with pytest.raises(SystemExit, match="--beta：原来是 0.001，这次是 0.0"):
        resume(run, 4)
    with pytest.raises(SystemExit, match="--loss-type：原来是 dapo，这次是 grpo"):
        resume(run, 4, "--beta", "0.001", "--loss-type", "grpo")


def test_resume_from_a_record_before_1127(tmp_path):
    # 11-27 以前的 run_config.json 没有这 8 项。缺的当作原来的样子：学习率全程不变、不预热，不加 KL 项，损失按 dapo 平均
    new_keys = ("save_steps", "save_only_model", "save_total_limit", "resume_from", "lr_scheduler", "warmup_steps", "beta", "loss_type")
    run = make_run(tmp_path, drop_keys=new_keys)
    assert resume(run, 4)["kind"] == "full"
    with pytest.raises(SystemExit, match="--lr-scheduler：原来是 constant，这次是 cosine"):
        resume(run, 4, "--lr-scheduler", "cosine")
    with pytest.raises(SystemExit, match="--beta：原来是 0.0，这次是 0.001"):
        resume(run, 4, "--beta", "0.001")
    with pytest.raises(SystemExit, match="--loss-type：原来是 dapo，这次是 grpo"):
        resume(run, 4, "--loss-type", "grpo")


def test_resume_compares_with_the_latest_resume(tmp_path):
    run = make_run(tmp_path)
    config = json.loads((run / "run_config.json").read_text())
    config["resumes"] = [{"args": dict(config["args"], learning_rate=2e-6)}]
    train_grpo.write_json(run / "run_config.json", config)
    assert resume(run, 4, learning_rate="2e-6")["step"] == 4
    with pytest.raises(SystemExit, match="--learning-rate"):
        resume(run, 4)


def test_resume_refuses_other_schedule(tmp_path):
    run = make_run(tmp_path)
    schedule = json.loads((run / "schedule.json").read_text())
    schedule[1] = schedule[1][::-1]  # 第 2 步两道题换个先后，数据也接不上
    (run / "schedule.json").write_text(json.dumps(schedule))
    with pytest.raises(SystemExit, match="第 2 步的题"):
        resume(run, 4)


def test_resume_refuses_when_newer_checkpoints_exist(tmp_path):
    run = make_run(tmp_path)
    add_checkpoint(run, 6)
    with pytest.raises(SystemExit, match="checkpoint-6"):
        resume(run, 4)


def test_resume_only_in_place(tmp_path):
    run = make_run(tmp_path)
    ckpt = add_checkpoint(tmp_path / "other", 4)
    args = train_grpo.parse_args(train_argv(run, "--resume-from", str(ckpt), *SAVE_FLAGS))
    with pytest.raises(SystemExit, match="只接在原来的输出目录里"):
        train_grpo.check_resume(args, run, schedule_for(args))


def test_resume_refuses_broken_or_used_up_checkpoint(tmp_path):
    run = make_run(tmp_path)
    with pytest.raises(SystemExit, match="要大于它"):
        resume(run, 4, max_steps=4)
    (run / "checkpoint-4" / "trainer_state.json").write_text(json.dumps({"global_step": 5}))
    with pytest.raises(SystemExit, match="记的却是第 5 步"):
        resume(run, 4)
    (run / "checkpoint-4" / "trainer_state.json").unlink()
    with pytest.raises(SystemExit, match="没有 trainer_state.json"):
        resume(run, 4)


def test_resume_needs_old_records(tmp_path):
    run = make_run(tmp_path)
    (run / "schedule.json").unlink()
    with pytest.raises(SystemExit, match="缺原来那次的"):
        resume(run, 4)


def test_set_aside_records_after(tmp_path):
    run = tmp_path / "run"
    (run / "rollouts").mkdir(parents=True)
    lines = [json.dumps({"step": k, "episodes": {}}) + "\n" for k in range(1, 7)]
    lines.append(json.dumps({"train_runtime": 1.0, "step": 6}) + "\n")  # TRL 收尾那一行
    lines.append('{"step": 7, "lo')  # 写了一半就断了
    (run / "steps.jsonl").write_text("".join(lines))
    for k in range(1, 7):
        (run / "rollouts" / f"step-{k:04d}.json.gz").write_bytes(b"")
    moved = train_grpo.set_aside_records_after(run, 4, "t")
    assert moved == {"dir": "stale-after-step-4-t", "steps_lines": 4, "rollouts": ["step-0005.json.gz", "step-0006.json.gz"]}
    assert (run / "steps.jsonl").read_text() == "".join(lines[:4]), "第 4 步及以前的行原样留下"
    assert (run / "stale-after-step-4-t" / "steps.jsonl").read_text() == "".join(lines[4:]), "挪走的行不删，原样存到一边"
    assert sorted(p.name for p in (run / "rollouts").iterdir()) == [f"step-{k:04d}.json.gz" for k in range(1, 5)]
    assert sorted(p.name for p in (run / "stale-after-step-4-t" / "rollouts").iterdir()) == ["step-0005.json.gz", "step-0006.json.gz"]
    again = train_grpo.set_aside_records_after(run, 4, "u")
    assert (again["steps_lines"], again["rollouts"]) == (0, []) and not (run / "stale-after-step-4-u").exists()


# 一个检查点多大：参数数取 GIB // 4，即一份 fp32 权重正好 1 GiB；要训练的参数也取这么多，优化器状态 2 GiB。
# 带优化器状态 3 GiB 一个，只存模型 1 GiB 一个。都是每 4 步存一次。输出目录里已有的检查点按种类给大小（换掉 checkpoint_bytes）。
# 要的空间：transformers 先写完新的、再删旧的。逐次存的过程中，盘上比开训前多占得最多的那一下 + 训完另存的最终模型 + 5 GiB 余量。
# 名字 -> (参数, 已有的检查点 [(步数, 种类)], 从第几步接着训（0 是新训练）, --max-steps, 要的 GiB)
DISK_CASES = {
    "带优化器状态，全留": (["--save-only-model", "off"], [], 0, 10, 3 * 3 + 5),  # 存第 4、8、10 步，3 个
    "带优化器状态，最多留 1 个": (["--save-only-model", "off", "--save-total-limit", "1"], [], 0, 10, 2 * 3 + 5),  # 存新的那一下旧的还在，同时 2 个
    "只存模型，训完另存最终模型": (["--save-only-model", "on", "--save-final"], [], 0, 10, 3 * 1 + 1 + 5),
    "从第 4 步接着训，最多留 1 个": (["--save-only-model", "off", "--save-total-limit", "1"], [(4, "full")], 4, 10, 1 * 3 + 5),  # 还要存第 8、10 步
    # 下面两种是 11-28 第二次审查（P1-3）补的，原来的算法分别算成 0 + 5、3 + 5。
    # 已有第 2、4、6 步 3 个，接着训改成最多留 1 个。存第 8 步那一下，旧的 3 个都还在，要多占 3 GiB
    "已有 3 个，接着训改成最多留 1 个": (
        ["--save-only-model", "off", "--save-total-limit", "1"], [(2, "full"), (4, "full"), (6, "full")], 6, 10, 3 + 5,
    ),
    # 已有只存模型的第 4、8 步，接着训改成带优化器状态、最多留 2 个，要存第 12、16、20 步。
    # 每存一个先多 3 GiB，再删掉最早的一个：先删掉的是两个 1 GiB 的，盘上比开训前多占 3、5、7 GiB
    "已有 2 个只存模型的，改成带优化器状态、最多留 2 个": (
        ["--save-only-model", "off", "--save-total-limit", "2"], [(4, "model_only"), (8, "model_only")], 8, 20, 7 + 5,
    ),
}


@pytest.mark.parametrize("case", sorted(DISK_CASES))
def test_disk_check(tmp_path, monkeypatch, case):
    flags, have, first_step, max_steps, need_gib = DISK_CASES[case]
    run = tmp_path / "run"
    run.mkdir()
    for step, kind in have:
        add_checkpoint(run, step, kind)
    if first_step:
        flags = [*flags, "--resume-from", str(run / f"checkpoint-{first_step}")]
    args = train_grpo.parse_args(train_argv(run, "--save-steps", "4", *flags, max_steps=max_steps))
    params = train_grpo.GIB // 4
    sizes = {"full": 3 * train_grpo.GIB, "model_only": train_grpo.GIB}
    monkeypatch.setattr(train_grpo, "checkpoint_bytes", lambda ckpt: sizes[train_grpo.checkpoint_kind(ckpt)])
    for free, fits in [(need_gib * train_grpo.GIB, True), (need_gib * train_grpo.GIB - 1, False)]:
        monkeypatch.setattr(train_grpo.shutil, "disk_usage", lambda path, free=free: types.SimpleNamespace(free=free))
        if fits:
            assert "盘上要多占约" in train_grpo.check_disk_for_checkpoints(args, run, params, params, first_step)
        else:
            with pytest.raises(SystemExit, match="放不下"):
                train_grpo.check_disk_for_checkpoints(args, run, params, params, first_step)


def test_disk_check_final_model_only(tmp_path, monkeypatch):
    # 11-28 第三次审查：只存最终模型（--save-final，--save-steps 0）原来不看盘。现在也看，只算最终模型这一份：
    # 参数数取 GIB // 4，一份 fp32 权重 1 GiB，加 5 GiB 余量，要 6 GiB。
    # 接着训时输出目录里已有的检查点不算：中途不存，不写新的，也不删旧的
    params = train_grpo.GIB // 4
    new_run, old_run = tmp_path / "new", tmp_path / "old"
    new_run.mkdir()
    add_checkpoint(old_run, 4)
    monkeypatch.setattr(train_grpo, "checkpoint_bytes", lambda ckpt: 3 * train_grpo.GIB)
    for run, first_step, extra in [(new_run, 0, ()), (old_run, 4, ("--resume-from", str(old_run / "checkpoint-4")))]:
        args = train_grpo.parse_args(train_argv(run, "--save-final", *extra))
        for free, fits in [(6 * train_grpo.GIB, True), (6 * train_grpo.GIB - 1, False)]:
            monkeypatch.setattr(train_grpo.shutil, "disk_usage", lambda path, free=free: types.SimpleNamespace(free=free))
            if fits:
                message = train_grpo.check_disk_for_checkpoints(args, run, params, params, first_step)
                assert message.startswith("[存盘] 中途不存检查点；训完把模型存进 final/，约 1.0 GiB。盘上要多占约 6 GiB"), run.name
            else:
                with pytest.raises(SystemExit, match="放不下：先腾出盘上的空间再训"):
                    train_grpo.check_disk_for_checkpoints(args, run, params, params, first_step)


# ======== 八、show_train 读记录 ========
# 测什么：训练还在跑时最后一行可能只写了一半，跳过并说一声；中间哪一行坏了就报错；新加的几列和接着训的记录印得出来。
# 期望值：show_train 说明里写的读法；表里的数就是造的记录里的数。


def step_record(step, grad_norm=1.5):
    return {
        "step": step, "loss": 0.01, "grad_norm": grad_norm, "learning_rate": 1e-6, "reward": 0.5,
        "frac_reward_zero_std": 0.0, "completions/clipped_ratio": 0.5,
        "time/rollout_seconds": 30.0, "time/score_seconds": 5.0, "time/train_seconds": 20.0, "time/step_seconds": 55.0,
        "memory/train_peak_allocated_gib": 60.0,
        "sampling/sampling_logp_difference/mean": 0.01, "sampling/importance_sampling_ratio/min": 0.9,
        "sampling/importance_sampling_ratio/max": 3.0, "sampling/ratio_over_cap_frac": 0.002,
        "episodes": {
            "reward": [1.0, 0.0], "ending": ["done", "length"], "prompt_tokens": [3000, 3000],
            "completion_tokens": [2000, 5000], "wrote_call_at_cap": [0, 1], "other_stop_turns": [0, 1],
        },
    }


def test_show_train_skips_half_written_last_line(tmp_path):
    path = tmp_path / "steps.jsonl"
    path.write_text(json.dumps(step_record(1)) + "\n" + json.dumps({"train_runtime": 3.0}) + "\n" + json.dumps(step_record(2)) + "\n" + '{"step": 3, "lo')
    steps, note = show_train.read_steps(path)
    assert [r["step"] for r in steps] == [1, 2], "TRL 收尾那一行没有 episodes，不算一步"
    assert "第 4 行" in note


def test_show_train_stops_on_broken_middle_line(tmp_path):
    path = tmp_path / "steps.jsonl"
    path.write_text(json.dumps(step_record(1)) + "\n" + "{broken\n" + json.dumps(step_record(2)) + "\n")
    with pytest.raises(SystemExit, match="第 2 行读不出来"):
        show_train.read_steps(path)


def test_show_train_prints_new_columns_and_resumes(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    run.mkdir()
    config = {
        "args": {"max_episode_tokens": 16384, "num_tasks": 1, "tasks_file": "x", "output_dir": str(run)},
        "git_commit": "abc1234", "started": "2026-11-27 10:00:00 +0800",
        "resumes": [{"step": 1, "kind": "full", "started": "2026-11-27 11:00:00 +0800", "git_commit": "def5678"}],
    }
    (run / "run_config.json").write_text(json.dumps(config))
    (run / "steps.jsonl").write_text(json.dumps(step_record(1)) + "\n" + json.dumps(step_record(2, grad_norm=float("nan"))) + "\n")
    monkeypatch.setattr(sys, "argv", ["show_train.py", str(run)])
    show_train.main()
    out = capsys.readouterr().out
    assert "接着训 从第 1 步的检查点（full）接着训" in out
    header = next(line for line in out.splitlines() if line.strip().startswith("步"))
    for column in ("学习率", "grad_norm", "修正系数最小", "修正系数最大", "超上限"):
        assert column in header
    assert "nan" in out.splitlines()[out.splitlines().index(header) + 2], "第 2 步的 grad_norm 是 NaN，表里要照样写出来"
    assert "0.20%" in out
    assert "收尾方式，2 步共 4 局" in out
    assert "停止符（如 <|endoftext|>）收尾的轮：2 轮" in out
    assert "超出整局预算的局：0 局\n" in out


def test_show_train_separates_training_and_sampling_lengths(tmp_path, monkeypatch, capsys):
    # 11-28 第三次审查：训练健康检查第 3 项原来把「开局提示 + 整局预算」叫「这份配置允许的最长」，旁边的最长序列却含超出预算的工具返回。
    # 现在分开写。造两步，整局预算 4,000，开局提示都是 3,000：第 1 步两局提示之后 2,000、5,000，第 2 步 2,000、4,300。
    # 期望值：训练时最长的一条 3,000 + 5,000 = 8,000（第 1 步）；采样时上下文的上限 3,000 + 4,000 = 7,000；
    # 超出预算的 2 局，分别超出 1,000、300，最多超出 1,000
    run = tmp_path / "run"
    run.mkdir()
    config = {"args": {"max_episode_tokens": 4000}, "git_commit": "abc1234", "started": "2026-11-28 10:00:00 +0800"}
    (run / "run_config.json").write_text(json.dumps(config))
    steps = [step_record(1), step_record(2)]
    steps[0]["episodes"]["completion_tokens"] = [2000, 5000]
    steps[1]["episodes"]["completion_tokens"] = [2000, 4300]
    (run / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in steps))
    monkeypatch.setattr(sys, "argv", ["show_train.py", str(run)])
    show_train.main()
    out = capsys.readouterr().out
    assert "训练时最长的一条序列 8000 个 token（第 1 步）" in out
    assert "采样时上下文的上限是 7000（最长的开局提示 3000 + 整局预算 4000）" in out
    assert "超出整局预算的局：2 局，最多超出 1000 个 token。" in out
    assert "这份配置允许的最长" not in out


# ======== 九、小模型真训几步 ========
# 测什么：LoggedGRPOTrainer 接上 TRL 1.17.1 的 GRPOTrainer 以后，整条训练路径对不对。在 CPU 上用随机初始化的小 Qwen3 训 4 步。
# 换掉的只有四样：模型（小的）、分词器（48 个词）、collect（假的，见 fake_collect）、显存计数（CPU 上没有，记 0）。
# make_rollout_func、reward_from_rollout、LoggedGRPOTrainer、TRL 的 GRPOTrainer、transformers 存检查点和接着训，都是真的。
# GRPOConfig 照 main() 训练那一段设：每更新一次就重采一批、题按 schedule 的顺序、每步记一次、出 NaN 不替换。
# 不同的是不开 vLLM、不开 bf16、用 CPU，学习率开大到 1e-2，4 步里权重看得出变化。
# 期望值写在各条里。

TINY_TASKS = ["[a]t0", "[a]t1", "[a]t2", "[b]t3", "[b]t4", "[b]t5"]
TINY_GENERATIONS = 2  # 每道题采 2 局；每步 2 道题，一步 4 局，小批 2，分 2 次过模型
TINY_SEED = 7
EOS_ID = 1


def tiny_schedule(max_steps):
    return train_grpo.build_schedule(TINY_TASKS, {"a": 1, "b": 1}, 2, max_steps, TINY_SEED)


def tiny_reward(task_id, g):
    """同一道题的两局一个 1 一个 0：题号末位是偶数的第 1 局得 1，奇数的第 2 局得 1。"""
    return 1.0 if (int(task_id[-1]) + g) % 2 == 0 else 0.0


def fake_collect(kits, tokenizer, generate, max_episode_tokens, over_budget="zero", cap_turn="end", stop_ids=None):
    """假的 collect：不用模型、不碰 tau2，token 和奖励只由题号和「这是同一道题的第几局」定。所以同一批题什么时候采，结果都一样。

    每局两轮：模型写一段，工具返回 2 个 token，模型再写一段、以结束符收尾。第一段的长度随第几局变。
    采样 log 概率：每局第一个模型 token 记 -20，其余模型 token 记 -1，工具返回记 0。
    """
    out = {key: [] for key in ("prompt_ids", "completion_ids", "logprobs", "env_mask", "reward", "ending", "num_turns", "task_id",
                               "turn_lengths", "turn_last_ids", "wrote_call_at_cap", "reward_info")}
    seen = Counter()
    for kit in kits:
        task_id = kit.task.id
        t, g = int(task_id[-1]), seen[task_id]
        seen[task_id] += 1
        first, env, second = [10 + t, 20 + g] + [30 + t] * (g + 1), [40, 41], [11 + t, EOS_ID]
        out["prompt_ids"].append([2] * (3 + t % 3) + [3 + t])
        out["completion_ids"].append(first + env + second)
        out["logprobs"].append([-20.0] + [-1.0] * (len(first) - 1) + [0.0] * len(env) + [-1.0] * len(second))
        out["env_mask"].append([1] * len(first) + [0] * len(env) + [1] * len(second))
        out["reward"].append(tiny_reward(task_id, g))
        out["ending"].append("done")
        out["num_turns"].append(2)
        out["task_id"].append(task_id)
        out["turn_lengths"].append([len(first), len(second)])
        out["turn_last_ids"].append([first[-1], second[-1]])
        out["wrote_call_at_cap"].append(0)
        out["reward_info"].append({"reward": out["reward"][-1]})
    return out


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": EOS_ID, **{f"w{i}": i for i in range(2, 48)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>")


def tiny_model():
    """随机初始化的小 Qwen3。种子固定，每次建出来的初始权重相同。"""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, pad_token_id=0, eos_token_id=EOS_ID, tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(config)


def tiny_train(
    run_dir, max_steps=4, save_steps=2, save_only_model=False, callbacks=(), resume_from=None, vllm_is=False, beta=0.0, loss_type="dapo",
    collect=None,
):
    """建一个 LoggedGRPOTrainer 训 max_steps 步，返回它。run_dir 就是 main() 里的输出目录。collect 不写就用 fake_collect。"""
    import torch
    from datasets import Dataset
    from trl import GRPOConfig

    model = tiny_model()
    if beta:
        # TRL 按训练模型 config 里记的路径另载一份当参考模型（grpo_trainer.py 第 1029～1050 行）。
        # 内存里建的模型没有路径，先存盘再从盘上载，权重不变
        base = Path(run_dir).parent / "tiny-base"
        model.save_pretrained(base)
        model = type(model).from_pretrained(base)

    schedule = tiny_schedule(max_steps)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train_grpo.rollout, "collect", collect or fake_collect)
        mp.setattr(train_grpo.tau2_bridge, "task_kit", lambda task: types.SimpleNamespace(task=types.SimpleNamespace(id=task)))
        mp.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
        for name in ("max_memory_allocated", "max_memory_reserved", "memory_allocated"):
            mp.setattr(torch.cuda, name, lambda *a, **k: 0)
        save = dict(save_strategy="steps", save_steps=save_steps, save_only_model=save_only_model) if save_steps else dict(save_strategy="no")
        config = GRPOConfig(
            output_dir=str(run_dir), use_cpu=True, bf16=False, use_vllm=False,
            per_device_train_batch_size=2, gradient_accumulation_steps=2, steps_per_generation=2,
            num_generations=TINY_GENERATIONS, max_completion_length=64, max_steps=max_steps, learning_rate=1e-2,
            lr_scheduler_type="constant", warmup_steps=0, gradient_checkpointing=False, mask_truncated_completions=False,
            shuffle_dataset=False, logging_steps=1, logging_nan_inf_filter=False, report_to="none", seed=TINY_SEED,
            log_completions=False, disable_tqdm=True, beta=beta, loss_type=loss_type, **save,
        )
        tokenizer = tiny_tokenizer()
        kept = []
        dataset = Dataset.from_list([{"prompt": [{"role": "user", "content": t}]} for step in schedule for t in step])
        trainer = train_grpo.make_trainer_class()(
            model=model, args=config, train_dataset=dataset, processing_class=tokenizer,
            reward_funcs=train_grpo.reward_from_rollout,
            rollout_func=train_grpo.make_rollout_func({t: t for t in TINY_TASKS}, tokenizer, 64, kept),
            callbacks=list(callbacks),
        )
        trainer.kept, trainer.prompt_lengths, trainer.run_dir = kept, {}, Path(run_dir)
        if vllm_is:
            # TRL 只在开了 vLLM 时算训练模型的旧 log 概率和修正系数（grpo_trainer.py 第 2759～2762、2777 行）。CPU 上没有 vLLM：
            # 建好以后把开关拨到「开了 vLLM、采样修正用 sequence_mask」，同步权重换成什么都不做。采样用的是假的 collect，碰不到 vLLM
            trainer.use_vllm = True
            trainer.vllm_importance_sampling_correction = True
            trainer.vllm_importance_sampling_mode = "sequence_mask"
            trainer.vllm_generation = types.SimpleNamespace(sync_weights=lambda: None)
            trainer._last_loaded_step = -1
        trainer.train(resume_from_checkpoint=resume_from)
    return trainer


def read_lines(run):
    return [json.loads(line) for line in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines()]


def step_lines(run):
    return [line for line in read_lines(run) if "episodes" in line]


def archive(run, step):
    with gzip.open(run / "rollouts" / f"step-{step:04d}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def weights_of(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def max_weight_diff(a, b):
    return max((a[k] - b[k]).abs().max().item() for k in a)


def tiny_argv(run, *extra):
    """和小模型训练对得上的命令行，给 check_resume 用：它只比参数和排题，不看模型。"""
    return train_argv(
        run, *extra, category_weights="a=1,b=1", num_tasks=2, num_generations=TINY_GENERATIONS, micro_batch=2,
        seed=TINY_SEED, max_steps=4, learning_rate="1e-2", max_episode_tokens=2048,
    )


def write_run_files(run, save_only_model):
    """照 main() 写 run_config.json 和 schedule.json，接着训时 check_resume 要读。"""
    args = train_grpo.parse_args(tiny_argv(run, "--save-steps", "2", "--save-only-model", save_only_model))
    run.mkdir(parents=True)
    train_grpo.write_json(run / "run_config.json", {"args": vars(args)})
    (run / "schedule.json").write_text(json.dumps(tiny_schedule(4)))


class Crash(Exception):
    """模拟训练中途断掉。"""


def callback(before_step, action):
    """第 before_step 步开始前做 action(模型)。"""
    from transformers import TrainerCallback

    class AtStep(TrainerCallback):
        def on_step_begin(self, args, state, control, model=None, **kwargs):
            if state.global_step + 1 == before_step:
                action(model)

    return AtStep()


def crash(model):
    raise Crash()


def poison(model):
    import torch

    with torch.no_grad():
        model.lm_head.weight[0, 0] = float("nan")


@pytest.fixture(scope="module")
def tiny_reference(tmp_path_factory):
    """不中断跑完 4 步，每 2 步存一个带优化器状态的检查点。几条接着训的测试拿它当对照。"""
    run = tmp_path_factory.mktemp("tiny") / "reference"
    trainer = tiny_train(run)
    return {"run": run, "lines": step_lines(run), "weights": weights_of(trainer.model)}


def test_tiny_rewards_schedule_archive_and_checkpoints(tiny_reference):
    run, lines = tiny_reference["run"], tiny_reference["lines"]
    assert [line["step"] for line in lines] == [1, 2, 3, 4], "每步一行"
    assert any("train_runtime" in line for line in read_lines(run)), "TRL 收尾那一行也记"
    schedule = tiny_schedule(4)
    for k, line in enumerate(lines, 1):
        eps = line["episodes"]
        # 排题与存档：第 k 步的局 = schedule 第 k 步的题，每道题连着 2 局（TRL 的 RepeatSampler 一道题连着出 num_generations 次）
        want_ids = [t for t in schedule[k - 1] for _ in range(TINY_GENERATIONS)]
        assert eps["task_id"] == want_ids, f"第 {k} 步的题"
        saved = archive(run, k)
        assert saved["task_id"] == want_ids and saved["reward_info"] == [{"reward": r} for r in eps["reward"]]
        assert "old_logprobs" not in saved, "没开采样修正时 TRL 不算训练侧的旧 log 概率，存档里就没有这一项"
        # 奖励按下标对回：假 collect 按题号和同题第几局给奖励；TRL 算的优势，同一道题里奖励高的那局为正、低的为负
        assert eps["reward"] == [tiny_reward(t, g % TINY_GENERATIONS) for g, t in enumerate(want_ids)], f"第 {k} 步的奖励"
        for reward, advantage in zip(eps["reward"], eps["advantage"]):
            assert (advantage > 0) == (reward == 1.0) and advantage != 0, f"第 {k} 步：奖励 {reward} 的局优势是 {advantage}"
        assert math.isfinite(line["loss"]) and line["learning_rate"] == pytest.approx(1e-2)
        assert eps["other_stop_turns"] == [0] * 4
        # 每步秒数 = 采样 + 重算 + 写存档 + 前向反向（11-28 第二次审查加了写存档一项）
        parts = ("time/rollout_seconds", "time/score_seconds", "time/archive_seconds", "time/train_seconds")
        assert line["time/archive_seconds"] >= 0
        assert line["time/step_seconds"] == pytest.approx(sum(line[p] for p in parts), abs=1e-6)
    # 存检查点：每 2 步一个，最后一步也存；带优化器状态
    assert [p.name for p in train_grpo.list_checkpoints(run)] == ["checkpoint-2", "checkpoint-4"]
    assert {train_grpo.checkpoint_kind(p) for p in train_grpo.list_checkpoints(run)} == {"full"}


def test_tiny_resume_full_checkpoint_matches_uninterrupted(tiny_reference, tmp_path):
    # 期望值：带优化器状态的检查点接着训，第 3、4 步的 loss 和最后的权重，与不中断跑完的那次相同。
    # CPU 上这个小模型的算子结果是确定的；随机数状态存在检查点里，接着训时 transformers 会恢复它。
    run = tmp_path / "run"
    write_run_files(run, "off")
    with pytest.raises(Crash):
        tiny_train(run, callbacks=[callback(4, crash)])
    # 第 3 步跑完、第 4 步开始前断了：steps.jsonl 有 1～3 步，检查点只有第 2 步的
    assert [line["step"] for line in step_lines(run)] == [1, 2, 3]
    assert [p.name for p in train_grpo.list_checkpoints(run)] == ["checkpoint-2"]
    args = train_grpo.parse_args(tiny_argv(run, "--save-steps", "2", "--save-only-model", "off", "--resume-from", str(run / "checkpoint-2")))
    resumed = train_grpo.check_resume(args, run, tiny_schedule(4))
    assert (resumed["step"], resumed["kind"]) == (2, "full"), "transformers 真存出来的检查点，认得出是带优化器状态的"
    # 挪走旧记录、登记接着训，照 main() 交给 launch_records_callback，由真的 transformers 在 on_train_begin 里调（11-28 第三次审查）。
    # 挪在重跑第 3 步之前，steps.jsonl 才不会有两个第 3 步
    records = train_grpo.launch_records_callback(run, tiny_schedule(4), resumed, {"args": vars(args)}, {})
    trainer = tiny_train(run, resume_from=resumed["from"], callbacks=[records])
    (record,) = json.loads((run / "run_config.json").read_text())["resumes"]
    assert (record["set_aside"]["steps_lines"], record["set_aside"]["rollouts"]) == (1, ["step-0003.json.gz"])
    lines = step_lines(run)
    assert [line["step"] for line in lines] == [1, 2, 3, 4], "接着原来的 steps.jsonl 往下写，第 3 步不重复"
    for got, want in zip(lines, tiny_reference["lines"]):
        assert got["loss"] == pytest.approx(want["loss"], abs=1e-6), f"第 {got['step']} 步的 loss"
        assert got["episodes"]["task_id"] == want["episodes"]["task_id"], f"第 {got['step']} 步的题"
    stale = json.loads((run / record["set_aside"]["dir"] / "steps.jsonl").read_text())
    assert stale["loss"] == pytest.approx(lines[2]["loss"], abs=1e-6), "断之前跑的第 3 步和接着训重跑的第 3 步一样"
    assert max_weight_diff(weights_of(trainer.model), tiny_reference["weights"]) < 1e-6, "最后的权重和不中断的那次一样"
    assert archive(run, 3)["task_id"] == lines[2]["episodes"]["task_id"]


def test_tiny_resume_model_only_restarts_optimizer(tiny_reference, tmp_path):
    # 期望值：只存模型的检查点接着训，第 3 步的 loss 和不中断的那次相同（更新前的权重相同；小批的先后可能不同，只差在末位），
    # 第 3 步更新时优化器从头攒，所以之后的权重不同。
    run = tmp_path / "run"
    write_run_files(run, "on")
    with pytest.raises(Crash):
        tiny_train(run, save_only_model=True, callbacks=[callback(4, crash)])
    ckpt = run / "checkpoint-2"
    assert not (ckpt / "optimizer.pt").exists() and train_grpo.checkpoint_kind(ckpt) == "model_only"
    args = train_grpo.parse_args(tiny_argv(run, "--save-steps", "2", "--save-only-model", "on", "--resume-from", str(ckpt)))
    resumed = train_grpo.check_resume(args, run, tiny_schedule(4))
    assert resumed["kind"] == "model_only"
    train_grpo.set_aside_records_after(run, 2, "t")
    trainer = tiny_train(run, save_only_model=True, resume_from=resumed["from"])
    lines = step_lines(run)
    assert [line["step"] for line in lines] == [1, 2, 3, 4]
    assert lines[2]["loss"] == pytest.approx(tiny_reference["lines"][2]["loss"], abs=1e-5), "第 3 步的 loss"
    assert lines[3]["episodes"]["task_id"] == tiny_reference["lines"][3]["episodes"]["task_id"], "第 4 步的题"
    assert max_weight_diff(weights_of(trainer.model), tiny_reference["weights"]) > 1e-4, "优化器从头攒，最后的权重应和不中断的那次不同"


def test_tiny_resume_with_new_save_steps(tiny_reference, tmp_path):
    # 期望值（11-28 第二次审查 P1-1）：拿不中断那次第 2 步的检查点接着训，--save-steps 从 2 改成 1，第 3、4 步都存，
    #   新检查点里记的间隔是 1。transformers 载入检查点时会把原来的间隔 2 一起载回来，不改的话只存第 4 步（最后一步照存）。
    #   查的是真存出来的目录。另开一个目录，直接交给 transformers，不过 check_resume。
    run = tmp_path / "run"
    run.mkdir()
    shutil.copytree(tiny_reference["run"] / "checkpoint-2", run / "checkpoint-2")
    tiny_train(run, save_steps=1, resume_from=str(run / "checkpoint-2"))
    assert [p.name for p in train_grpo.list_checkpoints(run)] == ["checkpoint-2", "checkpoint-3", "checkpoint-4"]
    assert json.loads((run / "checkpoint-4" / "trainer_state.json").read_text())["save_steps"] == 1


def test_tiny_nan_stops_before_saving(tmp_path):
    # 期望值：第 3 步开始前把输出层的一个权重改成 NaN，这一步算出的 loss 是 NaN。
    # 训练记下第 3 步，然后停；每步都存检查点，但第 3 步的不存，报错里指着第 2 步的检查点。
    run = tmp_path / "run"
    with pytest.raises(SystemExit) as stop:
        tiny_train(run, save_steps=1, callbacks=[callback(3, poison)])
    message = str(stop.value)
    assert "第 3 步" in message and str(run / "checkpoint-2") in message
    lines = step_lines(run)
    assert [line["step"] for line in lines] == [1, 2, 3]
    assert math.isfinite(lines[1]["loss"]) and math.isnan(lines[2]["loss"]), "NaN 照实记下，不换成别的数"
    assert [p.name for p in train_grpo.list_checkpoints(run)] == ["checkpoint-1", "checkpoint-2"]


def test_tiny_archive_has_training_logprobs(tmp_path):
    # 期望值：
    #   old_logprobs  另建一个同样初始化的小模型，把每局单独、不补齐地过一遍算出的 log 概率（第 1 步还没更新，权重就是初始的）；
    #                 工具返回的位置是 0.0
    #   超上限的 token  每局第一个模型 token 的采样 log 概率是 -20，训练模型给的不会低到 -20 + ln 3，这一个超上限 3.0；
    #                 其余模型 token 采样记 -1，要超上限得训练模型给出大于 0 的 log 概率，不可能。所以每局恰好 1 个
    import torch

    run = tmp_path / "run"
    tiny_train(run, max_steps=1, save_steps=0, vllm_is=True)
    saved = archive(run, 1)
    line = step_lines(run)[0]
    model = tiny_model().eval()
    total_model_tokens = 0
    for i, (prompt, completion, mask) in enumerate(zip(saved["prompt_ids"], saved["completion_ids"], saved["env_mask"])):
        with torch.no_grad():
            logits = model(torch.tensor([prompt + completion])).logits[0].float()
        want = torch.log_softmax(logits[len(prompt) - 1 : -1], -1).gather(1, torch.tensor(completion)[:, None])[:, 0].tolist()
        got = saved["old_logprobs"][i]
        assert len(got) == len(completion), f"第 {i} 局：长度要和 completion_ids 一样"
        for j, (g, w, m) in enumerate(zip(got, want, mask)):
            if m:
                assert abs(g - w) < 1e-4, f"第 {i} 局第 {j} 个 token：存的 {g}，单独算的 {w}"
            else:
                assert g == 0.0, f"第 {i} 局第 {j} 个 token 是工具返回，应记 0.0"
        total_model_tokens += sum(mask)
    assert line["episodes"]["ratio_over_cap_tokens"] == [1, 1, 1, 1]
    assert line["ratio_over_cap_frac"] == pytest.approx(4 / total_model_tokens, abs=1e-6)
    assert len(line["episodes"]["is_ratio"]) == 4 and len(line["episodes"]["logp_diff_sum"]) == 4


def test_tiny_small_is_ratio_is_not_counted_as_masked(tmp_path):
    # 期望值（11-28 第二次审查）：采样 log 概率全记 0，训练模型给的都小于 0（48 个词的随机小模型，每个 token 约 -3.9），
    #   每局整局差之和是负十几到二十几，整局系数是 e 的负十几次方：很小，没超上限 3.0，没被清零。
    #   存下来的系数约等于 exp(整局差之和)，不是 0；被清零的局数是 0。原来按小数点后 4 位舍，存成 0.0、数成被清零。
    def sampled_with_logprob_zero(*args, **kwargs):
        out = fake_collect(*args, **kwargs)
        out["logprobs"] = [[0.0] * len(lps) for lps in out["logprobs"]]
        return out

    run = tmp_path / "run"
    tiny_train(run, max_steps=1, save_steps=0, vllm_is=True, collect=sampled_with_logprob_zero)
    line = step_lines(run)[0]
    sums, ratios = line["episodes"]["logp_diff_sum"], line["episodes"]["is_ratio"]
    assert max(sums) < -9, f"整局差之和 {sums}"
    for s, r in zip(sums, ratios):
        assert r > 0 and r == pytest.approx(math.exp(s), rel=1e-3), f"整局差之和 {s}，存的系数 {r}"
    assert line["sampling/episodes_masked_by_is"] == 0


def test_tiny_loss_type_dapo_vs_grpo(tiny_reference, tmp_path):
    # 期望值：没开采样修正时，修正系数 coef_1 = exp(log 概率 - 它自己) 恒等于 1，每个模型 token 的损失就是 -这局的优势。所以
    #   dapo（默认）：一步的 loss = -Σ(每局的优势 × 这局模型写的 token 数) / 这一步模型写的 token 总数。长的局分量大。
    #   grpo：先在每局里平均，得 -这局的优势；再在局之间平均。同一道题两局的优势一正一负、加起来是 0，所以每步都是 0。
    #   假 collect 里同一道题的两局长度不同（5 和 6 个模型 token），dapo 那边不是 0 的步，两种平均法就分得开。
    nonzero = 0
    for line in tiny_reference["lines"]:
        eps = line["episodes"]
        want = -sum(a * n for a, n in zip(eps["advantage"], eps["model_tokens"])) / sum(eps["model_tokens"])
        assert line["loss"] == pytest.approx(want, abs=1e-3), f"dapo 第 {line['step']} 步"
        nonzero += abs(want) > 1e-2
    assert nonzero, "4 步里 dapo 的 loss 全是 0，这条测试分不出两种平均法"
    run = tmp_path / "run"
    tiny_train(run, save_steps=0, loss_type="grpo")
    for line in step_lines(run):
        assert abs(line["loss"]) < 1e-6, f"grpo 第 {line['step']} 步"


@pytest.fixture(scope="module")
def tiny_beta(tmp_path_factory):
    """beta 0.04 不中断跑完 4 步，每 2 步存一个带优化器状态的检查点。"""
    run = tmp_path_factory.mktemp("tiny-beta") / "run"
    trainer = tiny_train(run, beta=0.04)
    return {"run": run, "lines": step_lines(run), "trainer": trainer}


def test_tiny_beta_logs_kl_against_the_starting_model(tiny_beta):
    # 期望值：
    #   每步记 kl。第 1 步还没更新，训练模型就是参考模型，两边的 log 概率相同，k3 = exp(0) - 0 - 1 = 0；之后权重变了，kl 大于 0。
    #   参考模型训完还是训练前的权重；训练模型变了。
    #   [显存] 一行把参考模型的权重单列，vLLM 占的那一份不含它；[KL] 一行写出 beta 和参考模型的精度。
    #   卡上的数：两份权重各 8.24 GiB（2,213,241,664 个参数 × 4 字节），开训前已分配 43.2 GiB（正式训练前预演时印的），
    #   vLLM 占的是 43.2 - 8.24 - 8.24 = 26.72 GiB。小模型的权重不到 0.001 GiB，减不减都印成 0.0，核不出这一处，所以另造两份。
    lines, trainer = tiny_beta["lines"], tiny_beta["trainer"]
    kl = [line["kl"] for line in lines]
    assert abs(kl[0]) < 1e-6 and min(kl[1:]) > 1e-5, f"各步的 kl：{kl}"
    start = weights_of(tiny_model())
    assert max_weight_diff(weights_of(trainer.ref_model), start) == 0.0, "参考模型不跟着训"
    assert max_weight_diff(weights_of(trainer.model), start) > 1e-4
    memory, kl_line = train_grpo.memory_and_kl_lines(trainer, 0.04, 0.3, 30.0, 95.0, False)
    assert "参考模型的权重 0.0 GiB" in memory, "TRL 建的参考模型在 trainer.ref_model 上"
    assert kl_line.startswith("[KL] beta 0.04。参考模型：训练前的权重，torch.float32；接着训时也不换。")

    def fake_model(gib):
        param = types.SimpleNamespace(numel=lambda: round(gib * 1024**3 / 4), element_size=lambda: 4, dtype="torch.float32")
        return types.SimpleNamespace(parameters=lambda: iter([param]))

    both = types.SimpleNamespace(model=fake_model(8.24), ref_model=fake_model(8.24))
    assert train_grpo.memory_and_kl_lines(both, 0.001, 0.3, 43.2, 95.0, False)[0] == (
        "[显存] 开训前已分配 43.2 GiB：训练模型的权重 8.2 GiB，参考模型的权重 8.2 GiB，其余 26.7 GiB 是 vLLM 占的"
        "（它的上限是显存的 30%，即 28.5 GiB）"
    )
    no_ref = types.SimpleNamespace(model=fake_model(8.24), ref_model=None)
    assert train_grpo.memory_and_kl_lines(no_ref, 0.0, 0.3, 35.0, 95.0, False) == [
        "[显存] 开训前已分配 35.0 GiB：训练模型的权重 8.2 GiB，其余 26.8 GiB 是 vLLM 占的（它的上限是显存的 30%，即 28.5 GiB）"
    ], "beta 是 0 时和原来一样，只有一行"


def test_tiny_beta_resume_keeps_the_starting_model_as_reference(tiny_beta, tmp_path):
    # 期望值：从带优化器状态的第 2 步检查点接着训（另开一个目录，直接交给 transformers，不过 check_resume），
    #   参考模型仍是训练前的权重，第 3、4 步的 kl 和 loss 与不中断的那次相同。
    #   要是参考模型换成了检查点里的权重，第 3 步开始时两边权重相同，第 3 步的 kl 会是 0，和不中断的那次对不上。
    run = tmp_path / "run"
    trainer = tiny_train(run, beta=0.04, resume_from=str(tiny_beta["run"] / "checkpoint-2"))
    lines = step_lines(run)
    assert [line["step"] for line in lines] == [3, 4]
    for got, want in zip(lines, tiny_beta["lines"][2:]):
        assert want["kl"] > 1e-5 and got["kl"] == pytest.approx(want["kl"], abs=1e-7), f"第 {got['step']} 步的 kl"
        assert got["loss"] == pytest.approx(want["loss"], abs=1e-6), f"第 {got['step']} 步的 loss"
    assert max_weight_diff(weights_of(trainer.ref_model), weights_of(tiny_model())) == 0.0
    assert "这次是接着训，参考模型仍是训练前的" in train_grpo.memory_and_kl_lines(trainer, 0.04, 0.3, 30.0, 95.0, True)[1]
