"""多轮采样的循环：一批局同时走，一轮一轮地让模型写、让环境执行，直到每一局结束。

这是「训练时自己管一局」那条路（TRL 的 rollout_func）的外壳。它只管三件事：
    1. 拼 token：开局提示 + 模型第 1 轮写的 + 工具返回 + 模型第 2 轮写的 + ……
    2. 记遮罩：模型写的 token 记 1，工具返回和模板里的轮次标记记 0。TRL 算损失只看 1 的位置。
    3. 记采样时的 log 概率：模型写的 token 记 vLLM 给的数，其余填 0.0。
环境怎么执行工具、这一局结束没有、得几分，全部问 scripts/env_core.py。

和评测对齐的地方：
    开局提示    和评测时发给 vLLM 的是同一份消息、同一份工具说明，用同一个对话模板渲染，非思考模式。
    每轮上限    1,024 个 token（评测协议，11-18 定）。上限由调用方在 generate 里设，这里只负责认出「写满了」。
    解析调用    用 vLLM 的 qwen3_coder 解析器，评测时 vLLM 服务用的就是它（--tool-call-parser qwen3_coder）。
    结束规则    在 env_core 里：一轮里有 done 或没有调用就结束；步数、报错到上限也结束。

和评测不一样、躲不开的两处：
    上文怎么接  评测时 vLLM 每一轮把全部消息重新渲染一遍；这里把 token 原样接上去。11-20 拿 30 局 606 轮比过，
                589 轮两种接法逐 token 相同。
    整局预算    评测只受 vLLM 的 32,768 上限管。训练要给整局一个更小的预算（显存和时间都跟着整局长度走），
                剩下的预算不够再写一轮时，这一局记「整局预算用完」。
                每轮开始前才查，上一轮的工具返回已经整段接上，所以存下来的一局可以比预算长出最后这一段。
                这一段不发给 vLLM、遮罩 0，见 train_grpo.check_context_fits 的说明。
                预算设多大、超了给几分，是训练配置；给几分由 collect 的 over_budget 管。
另有一处由 collect 的 cap_turn 管：写满 1,024 的一轮要是解析得出调用，评测会接着走。
这种轮通常是调用写到一半被截断，解析器照样认出函数名，参数是空的或不全。
两份摸底共 27,256 轮，写满的 97 轮，其中 6 轮解析出了调用、接着走了（11-25 按每轮的 token 数数的）。
11-20 这里写过「基线 91 个写满的轮里一次都没出现」，那是按 finish_reason=length 数的：
解析出调用的轮，vLLM 报的 finish_reason 是 tool_calls，本来就不在那 91 个里。这里数着（wrote_call_at_cap）。
"""

import json

import env_core
import tau2_bridge
from load_results import ENDINGS

PER_TURN_MAX_TOKENS = 1024
CHAT_KWARGS = {"enable_thinking": False}

# 收尾方式：评测报告的 8 种（scripts/load_results.py），加训练才有的一种。
BUDGET = "budget"
ALL_ENDINGS = dict(ENDINGS, **{BUDGET: "整局预算用完"})


def render_prompt(tokenizer, kit):
    """开局提示的 token。"""
    return tokenizer.apply_chat_template(
        tau2_bridge.prompt_messages(kit),
        tools=kit.tool_schemas,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        **CHAT_KWARGS,
    )


def tool_suffix_ids(tokenizer, tool_messages):
    """模型写完一轮调用以后，要接在后面的 token：工具返回，加上「轮到模型写」的开头标记。

    做法和 TRL 的 _get_tool_suffix_ids 相同：造一段只有「用户一句、模型一个调用」的对话，渲染两遍，
    一遍不带工具返回，一遍带上工具返回和下一轮的开头，取多出来的那一段。
    不带工具返回的那一遍，要截到模型那一轮的结束符为止：模板在结束符后面还会补一个换行，那个换行属于后缀。
    """
    dummy = [
        {"role": "user", "content": "dummy"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": tool_messages[0]["name"], "arguments": {}}}],
        },
    ]
    prefix = tokenizer.apply_chat_template(dummy, add_generation_prompt=False, tokenize=True, return_dict=False, **CHAT_KWARGS)
    full = tokenizer.apply_chat_template(
        dummy + tool_messages, add_generation_prompt=True, tokenize=True, return_dict=False, **CHAT_KWARGS
    )
    eos = [i for i, t in enumerate(prefix) if t == tokenizer.eos_token_id]
    if eos:
        prefix = prefix[: eos[-1] + 1]
    if full[: len(prefix)] != prefix:
        raise ValueError("渲染出来的两遍对不上，没法取工具返回那一段")
    return full[len(prefix) :]


class CallParser:
    """把模型一轮写的文字解析成调用。用 vLLM 的 qwen3_coder 解析器，和评测时的 vLLM 服务同一个。"""

    def __init__(self, tokenizer, tool_schemas):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.tokenizers.hf import get_cached_tokenizer
        from vllm.tool_parsers import ToolParserManager

        # 下面每解析一轮都新建一个解析器，它一建就要取一遍词表。Qwen3.5 的词表约 25 万项，取一遍约 0.1 秒。
        # vLLM 服务给自己的分词器包了一层缓存，词表只取一次；这里用同一个包装。
        # 11-25 加：加之前，8 局 15 轮的采样里这一项占 13 秒，约四成。解析结果不变。
        self.tokenizer = get_cached_tokenizer(tokenizer)
        self.parser_class = ToolParserManager.get_tool_parser("qwen3_coder")
        self.request = ChatCompletionRequest(
            model="unused",
            messages=[{"role": "user", "content": "unused"}],
            tools=tool_schemas,
            tool_choice="auto",
            chat_template_kwargs=CHAT_KWARGS,
        )

    def __call__(self, text):
        """返回 [{"id", "name", "arguments"}]，一个调用都解析不出就是 []。"""
        parser = self.parser_class(self.tokenizer, tools=self.request.tools, chat_template_kwargs=CHAT_KWARGS)
        out = parser.extract_tool_calls(text, self.request)
        return [
            {"id": c.id, "name": c.function.name, "arguments": json.loads(c.function.arguments)}
            for c in (out.tool_calls or [])
        ]


def reward_with_info(core):
    """取这一局的奖励，同时留下 tau2 判分的明细。返回 (奖励, 明细)。

    明细是 tau2 的 evaluate_simulation 返回的整份结果，含每一条检查过没过，奖励只是其中一项。
    env_core.reward() 只留下奖励这一个数，明细用完就丢了。这里不改 env_core.py：
    调用期间把 env_core 用的 evaluate_simulation 换成一层只转手的包装，结果原样交回，顺手记一份。
    所以不多判一次分，也不多花时间。同一局之前已经取过奖励的，env_core 不再判分，明细就是 None。
    """
    captured = []
    original = env_core.evaluate_simulation

    def keep_result(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.append(result)
        return result

    env_core.evaluate_simulation = keep_result
    try:
        reward = float(core.reward())
    finally:
        env_core.evaluate_simulation = original
    return reward, (captured[-1].model_dump(mode="json") if captured else None)


def ending_of(core, calls, text, hit_cap):
    """这一局结束了，按评测报告的分法给收尾方式起名。分法照 load_results.classify_ending。"""
    reason = getattr(core.termination_reason, "value", core.termination_reason)
    if reason != "agent_stop":
        return reason  # max_steps、too_many_errors
    if calls:
        return "done"
    if hit_cap:
        return "length"
    if "<tool_call>" in text or "<function=" in text:
        return "malformed"
    if not text.strip():
        return "empty"
    return "text"


def collect(
    kits, tokenizer, generate, max_episode_tokens, per_turn_max_tokens=PER_TURN_MAX_TOKENS, over_budget="zero", cap_turn="end",
    stop_ids=None,
):
    """走完一批局。

    kits        每一局一个 tau2_bridge.TaskKit；同一道题采几局，就把它的 kit 放几次
    generate    函数：给一批上文（每个是 token 列表），返回同样多个 (这一轮写的 token, 每个 token 的 log 概率)。
                每轮上限由它负责，这里把 per_turn_max_tokens 告诉它只为核对
    max_episode_tokens  提示之后整局最多多少 token（模型写的加工具返回）
    over_budget 超了整局预算的局给几分（训练配置）。
                "zero"   0 分，不问 env_core。只采样的试跑用的就是它
                "judge"  当作模型在这里停下：给 env_core 走一步空的调用，再照常取奖励
    cap_turn    写满每轮上限、没写到结束符的那一轮怎么收（训练配置）。
                "end"       一律当作没有调用，这一局结束。只采样的试跑用的就是它
                "continue"  解析得出调用就接着走，和评测一样。这一轮后面补一个结束符，遮罩记 0
    stop_ids    vLLM 碰到哪些 token 会停（train_grpo 传 TRL 认的 eos_token_ids）。一轮写满 per_turn_max_tokens、
                最后一个 token 又是其中之一，是碰到停止符停的，不算写满被截。不传就只认分词器的结束符 <|im_end|>。
                11-28 第二次审查补的：原来只认 <|im_end|>，正好第 1,024 个是 <|endoftext|> 的一轮会被当成写满被截

    返回一个字典，前四项是 TRL 要的，后面是给奖励函数、日志和核对用的；每项都是一局一个：
        prompt_ids、completion_ids、logprobs、env_mask
        reward、ending、num_turns、task_id、turn_lengths（每一轮模型写了几个 token）、
        turn_last_ids（每一轮模型写的最后一个 token 的编号）、
        wrote_call_at_cap（写满的一轮却解析得出调用，出现过几次）、
        reward_info（tau2 判分的明细，见 reward_with_info；超了整局预算、给 0 分不判的局是 None）

    判分出错不接住，直接抛出、训练停下（11-21 审核定的）：早先的写法是记成基础设施故障、给 0 分接着走，
    那样环境核心要是记错了轨迹，会被当成故障一直训下去。
    """
    if over_budget not in ("zero", "judge") or cap_turn not in ("end", "continue"):
        raise ValueError(f"over_budget={over_budget!r}、cap_turn={cap_turn!r} 不认识")
    n = len(kits)
    # 整批共用第一局的工具说明建解析器：telecom 各题的工具说明相同，11-27 审查时抽 18 道题核过。换领域或混领域时要改。
    parser = CallParser(tokenizer, kits[0].tool_schemas)
    eos = tokenizer.eos_token_id
    stop_ids = {eos} | set(stop_ids or ())
    cores = [env_core.EpisodeCore(kit) for kit in kits]
    for core in cores:
        core.reset()
    out = {
        "prompt_ids": [render_prompt(tokenizer, kit) for kit in kits],
        "completion_ids": [[] for _ in range(n)],
        "logprobs": [[] for _ in range(n)],
        "env_mask": [[] for _ in range(n)],
        "reward": [0.0] * n,
        "ending": [None] * n,
        "num_turns": [0] * n,
        "task_id": [kit.task.id for kit in kits],
        "turn_lengths": [[] for _ in range(n)],
        "turn_last_ids": [[] for _ in range(n)],
        "wrote_call_at_cap": [0] * n,
        "reward_info": [None] * n,
    }
    active = list(range(n))
    while active:
        # 剩下的预算不够再写一轮的，先收掉
        still = []
        for i in active:
            if len(out["completion_ids"][i]) + per_turn_max_tokens > max_episode_tokens:
                out["ending"][i] = BUDGET
                if over_budget == "judge":
                    cores[i].step([])  # 空的调用：env_core 记一条「模型停下」，这一局结束
                    out["reward"][i], out["reward_info"][i] = reward_with_info(cores[i])
            else:
                still.append(i)
        active = still
        if not active:
            break
        contexts = [out["prompt_ids"][i] + out["completion_ids"][i] for i in active]
        turns = generate(contexts)
        still = []
        for i, (ids, lps) in zip(active, turns):
            ids, lps = list(ids), list(lps)
            out["completion_ids"][i] += ids
            out["logprobs"][i] += lps
            out["env_mask"][i] += [1] * len(ids)
            out["turn_lengths"][i].append(len(ids))
            out["turn_last_ids"][i].append(ids[-1] if ids else None)
            out["num_turns"][i] += 1
            hit_cap = len(ids) >= per_turn_max_tokens and (not ids or ids[-1] not in stop_ids)
            text = tokenizer.decode(ids, skip_special_tokens=True)
            calls = parser(text)
            if hit_cap and calls:
                out["wrote_call_at_cap"][i] += 1
                if cap_turn == "end":
                    calls = []
            results = cores[i].step(calls)
            if cores[i].done:
                out["ending"][i] = ending_of(cores[i], calls, text, hit_cap)
                out["reward"][i], out["reward_info"][i] = reward_with_info(cores[i])  # 判分出错就让它抛出去，见本函数说明
                continue
            if hit_cap:
                # 只有 cap_turn="continue" 且解析得出调用才会走到这里。这一轮没写结束符，评测重排上文时会补上，这里也补。
                out["completion_ids"][i] += [eos]
                out["logprobs"][i] += [0.0]
                out["env_mask"][i] += [0]
            suffix = tool_suffix_ids(
                tokenizer, [{"role": "tool", "name": c["name"], "content": m.content} for c, m in zip(calls, results)]
            )
            out["completion_ids"][i] += suffix
            out["logprobs"][i] += [0.0] * len(suffix)
            out["env_mask"][i] += [0] * len(suffix)
            still.append(i)
        active = still
    return out
