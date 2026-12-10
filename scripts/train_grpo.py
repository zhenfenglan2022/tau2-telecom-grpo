#!/usr/bin/env python
"""训练脚本的外壳：把 scripts/rollout.py 的多轮循环接到 TRL 的 GRPOTrainer(rollout_func=...) 上。

两种用法。

一、只采样、不训练。看采出来的一批局长什么样、核对遮罩：
    python scripts/train_grpo.py --sample-only --tasks-file 题号清单 --skip-tasks 2 --num-tasks 2 --num-generations 4 \
        --max-episode-tokens 16384 --dump ~/ai/artifacts/runs/sample-only/rollouts.json

二、训练。不带 --sample-only 就是训练。训练配置要显式给出，这里一律不设默认值，漏写一个就停，
并把漏的列出来。要定的参数分三组，各是什么、有哪几档，见 main() 里每个参数的说明。

它做的事：
    1. 起 TRL 的 GRPOTrainer，vLLM 用 colocate 模式（和训练模型同一个进程、同一张卡）。这台机器只有一张卡，
       server 模式跑不了：TRL 往 vLLM 服务推权重要用两个不同的显卡编号，11-20 实测报 Duplicate GPU detected。
    2. TRL 每要一批局，就调下面的 rollout_func：按题号取 TaskKit，交给 rollout.collect 走完，结果原样交回。
    3. 奖励函数不算分，只把 collect 已经从 env_core 拿到的奖励交给 TRL，顺手把各收尾方式的比例记进日志。
    4. 训练时另做五件（都在本文件里，TRL 的损失一行没改）：
       裁补齐  过模型之前裁掉每个小批两头全是补齐的列，结果不变、只省时间。--trim-padding off 可关。
       排题    每一步用哪几道题，开训前按 --category-weights 和 --seed 排好，存进 schedule.json。
               不用 TRL 自带的打乱，是为了能按类别加权，也为了一眼看得见每一步是哪几道题。
       启动检查  最长的开局提示 + 整局预算 超过 vLLM 的上下文上限 32,768 就不启动。
       记账    每一步记：采样、算旧 log 概率、前向反向各花几秒，两段各自的显存峰值，
               每一局采样与训练两边 log 概率差的整局之和。写进 steps.jsonl，标量同时进 wandb。
       存局    每一步采到的局存成 rollouts/step-0001.json.gz，训练完能回头读。

11-27 补的（照第一次代码审查）：
    出 NaN 就停    某一步的 loss 或 grad_norm 不是有限数（NaN、Inf），这一步记进 steps.jsonl 后就停训，不存检查点。
                   原来 transformers 只在日志里把 NaN 换掉（loss 显示 0），训练照跑，坏权重还会同步给 vLLM。
    运行记录记全    run_config.json 多记：代码有没提交的改动时，改动存成 code-*.diff；最终生效的全部训练配置；
                   题号清单与 data/splits/ 各清单的 sha256；tau2 的提交号；影响数值的各个包的版本。
    启动检查加两处  整局预算小于每轮上限 1,024 就不启动；输出目录里有 run_config.json 也算跑过。
    存检查点、接着训  --save-steps、--save-only-model、--save-total-limit、--resume-from，见各参数的说明和 check_resume。
    学习率调法      --lr-scheduler、--warmup-steps。不写就是原来的样子：学习率全程不变、不预热。
    KL 项与损失平均法  --beta、--loss-type（T02 要用）。不写就是原来的样子：不加 KL 项、不载参考模型，损失按 dapo 平均。
    存档多两项      每局 tau2 判分的明细（reward_info）；训练模型重算的每个 token 的 log 概率（old_logprobs）。
    多记两个数      修正系数在截到上限之前超过上限 3.0 的 token 占几成；以 <|im_end|> 以外的停止符收尾的轮有几轮。

11-28 改的（照第二次代码审查）：
    接着训改存盘间隔  接着训时写了新的 --save-steps，现在按新的存。原来 transformers 把检查点里记的旧间隔一起载回来，
                     新写的不起作用。见 make_trainer_class 里的 UseThisRunsIntervals。
    存盘空间预检      照 transformers「先写完新检查点、再删旧的」逐次算，已有的检查点按实际大小算。原来接着训时
                     调低 --save-total-limit、或从只存模型改成带优化器状态，会少算。见 check_disk_for_checkpoints。
    记账            写存档那一段的秒数单记 archive_seconds，算进每步秒数，不再混进第一个小批的秒数。
                     整局修正系数 is_ratio 存 4 位有效数字：很小的系数原来存成 0.0，会被数成「被清零的局」。
    写满的判断        一轮正好写满 1,024 个 token、最后一个又是别的停止符（如 <|endoftext|>）时，不再当成写满被截。
    说明更正         check_context_fits 的说明原来写「collect 保证整局不超预算」，不对：最后一段工具返回可以超出，见那里。

11-28 又改的（照第三次代码审查）：
    只存最终模型也看盘  --save-final 而 --save-steps 0 时，原来开训前不看盘，训完才发现放不下。见 check_disk_for_checkpoints。
    启动记录晚些写      写 run_config.json、schedule.json、代码改动，接着训时挪走旧记录，原来一开头就做：
                       载模型、起 vLLM、看盘时停下的，模型一步没训，记录却已经改了。现在等这些都过了、进了 trainer.train()、
                       载完检查点、wandb 也起来以后才写，见 launch_records_callback。
                       只有 run_config.json、没有 steps.jsonl 的目录，再拿来用时停下，说清是怎么回事。

11-28 联网查后加的（查了 TRL、transformers、vLLM 在这几个版本上的已知问题）：
    清前缀缓存不成功就停  TRL 每步把新权重推给 vLLM 以后清前缀缓存，却不看清没清掉；vLLM 清不掉只打一行警告，
                       TRL 又把 vLLM 的日志压到只剩报错，这行也看不到。没清掉，下一步就可能接着用旧权重算的缓存采样，
                       不报错。现在清不掉就停，见 guard_prefix_cache_reset。

同一条命令重跑，第 1 步采到的局逐 token 相同：TRL 的 colocate 模式把 vLLM 的随机种子写死了
（trl/generation/vllm_generation.py 第 365～366 行，单进程时是 0）。冒烟预演里，第 1 步配置相同的 6 对训练都逐 token 相同。
第 2 步起不同（11-27 卡上验过）：反向传播每次的结果差在末位，五次重跑第 1 步的 grad_norm 相对差到 2e-4，
更新完的权重就不同，第 2 步采到的 8 局全部分岔。要复现某次训练的后半段，只能从它存的带优化器状态的检查点接着训：
接上的那一步，权重、随机数状态都和原来一样，采到的局逐 token 相同。只存模型的检查点没存随机数状态，接上的那一步就不同。
--seed 只管排题的顺序。TRL 按它设过一次 torch 的种子，可随后建 vLLM 时，vLLM 把 torch 的随机数重设成了 0
（vllm/v1/worker/gpu_worker.py 第 522 行），所以 TRL 打乱小批的顺序也不随 --seed 变。预演里种子 42 和 1 前 3 步的顺序相同。

采样参数照评测协议：温度 1.0、top_p 1.0、每轮最多 1,024 个 token、非思考模式。

权重的精度：只采样时按 bf16 载入，省显存。训练时按 fp32 载入、前向用 bf16 混合精度。
bf16 只有约 3 位有效数字，学习率 1e-6 量级的更新加到 bf16 的权重上会被舍掉，等于没训。
"""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")  # rollout_func 在 TRL 1.17.1 里标着 experimental，每次启动提示一遍
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rollout  # noqa: E402
import tau2_bridge  # noqa: E402

MODEL = os.path.expanduser(
    "~/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"
)
VLLM_MAX_MODEL_LEN = 32768  # 和评测时 vLLM 服务的 --max-model-len 一样
GIB = 1024**3

# 训练时必须写明的参数：参数名 -> 一句话说明。漏了哪个，报错时照这里列。
TRAINING_REQUIRED = {
    "category_weights": "各类题怎么抽，如 mms_issue=1,mobile_data_issue=1,service_issue=1",
    "over_budget": "超了整局预算的局给几分：zero 或 judge",
    "cap_turn": "写满每轮上限的那一轮怎么收：end 或 continue",
    "mask_truncated": "末尾没有结束符的局进不进损失：on 是不进，off 是进",
    "is_mode": "采样修正用哪种做法：sequence_mask、sequence_truncate、token_mask、token_truncate 或 off",
    "gradient_checkpointing": "开不开梯度检查点：on 或 off",
    "micro_batch": "一次过模型几局",
    "learning_rate": "学习率",
    "max_steps": "训练几步",
    "seed": "随机种子",
    "wandb": "曲线记到哪：online、offline 或 off",
    "output_dir": "这次训练的输出目录",
}

LR_SCHEDULERS = ["constant", "constant_with_warmup", "linear", "cosine"]  # TRL 的 lr_scheduler_type 里，这里用的四种
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PREFIX = "checkpoint-"  # transformers 存检查点的子目录名，后面接步数

# 接着训时必须和原来那次一样的参数。值是「原来那次的记录里没有这一项时，当它是多少」：
# 11-27 以前的 run_config.json 没有 lr_scheduler、warmup_steps、beta、loss_type，
# 那时学习率全程不变、不预热，不加 KL 项，损失按 dapo 平均（TRL 的默认值）。
# 不在这里的参数管的是存盘、显存、记录和总步数，可以不一样，不一样的记进 run_config.json。
RESUME_MUST_MATCH = {
    "skip_tasks": 0,
    "limit_tasks": None,
    "num_tasks": None,
    "num_generations": None,
    "category_weights": None,
    "seed": None,
    "max_episode_tokens": None,
    "over_budget": None,
    "cap_turn": None,
    "mask_truncated": None,
    "is_mode": None,
    "learning_rate": None,
    "lr_scheduler": "constant",
    "warmup_steps": 0,
    "beta": 0.0,
    "loss_type": "dapo",
}


def read_ids(path):
    lines = [line.strip() for line in Path(path).expanduser().read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def category_of(task_id):
    """题号开头方括号里的类别，如 [mms_issue]airplane_mode_on|... 是 mms_issue。"""
    if not task_id.startswith("[") or "]" not in task_id:
        raise SystemExit(f"题号 {task_id[:60]} 开头没有 [类别]，没法按类别抽题")
    return task_id[1 : task_id.index("]")]


def parse_category_weights(text, task_ids):
    """把 'mms_issue=1,mobile_data_issue=1,service_issue=2' 读成 {类别: 整数}。清单里有的类别必须都写。"""
    weights = {}
    for part in text.split(","):
        name, _, value = part.strip().partition("=")
        if not name or not value.isdigit():
            raise SystemExit(f"--category-weights 里的 {part!r} 读不懂，要写成 类别=非负整数")
        weights[name] = int(value)
    present = sorted({category_of(t) for t in task_ids})
    if sorted(weights) != present:
        raise SystemExit(f"--category-weights 写的类别是 {sorted(weights)}，清单里的类别是 {present}，要一一对上")
    return weights


def build_schedule(task_ids, weights, num_tasks, max_steps, seed):
    """排出每一步用哪几道题，返回 max_steps 个列表，每个 num_tasks 道题。

    规则：把清单里每道题按它那一类的权重放进一个队列，权重是几就放几次，打乱；每一步从队列里依次取，
    取到这一步已经有的题就先放一边、这一步结束再放回；队列空了就照同样的办法重新装一遍。
    所以权重都是 1 时，每道题在清单被过完一遍之前只出现一次。权重是按题算的：某一类权重是 2，
    这一类里每道题出现的次数是权重 1 的题的 2 倍；一类题整体出现几次，还要乘上这一类在清单里有几道题。
    同一步里不会有重复的题。只用 Python 的 random.Random(seed)，和 torch、vLLM 的随机数无关。
    一步一步往后排，所以 max_steps 加大时，前面那些步排到的题不变：接着训时 check_resume 靠这一点对排题。
    """
    usable = [t for t in task_ids if weights[category_of(t)] > 0]
    if len(usable) < num_tasks:
        raise SystemExit(f"权重大于 0 的题只有 {len(usable)} 道，不够一步 {num_tasks} 道")
    rng = random.Random(seed)
    queue, schedule = [], []
    for _ in range(max_steps):
        step, deferred = [], []
        while len(step) < num_tasks:
            if not queue:
                queue = [t for t in usable for _ in range(weights[category_of(t)])]
                rng.shuffle(queue)
            task_id = queue.pop()
            (deferred if task_id in step else step).append(task_id)
        queue.extend(deferred)
        schedule.append(step)
    return schedule


def check_context_fits(tasks, tokenizer, max_episode_tokens):
    """启动检查：最长的开局提示 + 整局预算 不能超过 vLLM 的上下文上限。返回 {题号: 开局提示的 token 数}。

    rollout.collect 每一轮发给 vLLM 之前查一次：提示之后已有的 token，再加一整轮 1,024，不超过预算。
    这里保证「提示 + 预算」不超过 32,768。两条合起来，发给 vLLM 的上文加上这一轮要写的，不会超长。
    整局本身可以超出预算（11-28 第二次审查 P1-2 指出，这里原来写成 collect 保证整局不超）：模型写完一轮，
    工具返回整段接上，下一轮开始前才查预算、收成 budget。超出的只是整局最末的这段工具返回：遮罩 0，
    不发给 vLLM，模型从左往右看，它也影响不到任何进损失的 token。代价是这一步补齐得更宽、存档更大。
    budget 收的局最后一个 token 是工具返回的，不是停止符，TRL 都算它被截（--mask-truncated on 时整局不进损失），
    超不超预算都一样。11-27 凌晨核过这一点，做法不改，见 进度与决策 那一条；测试 test_collect_tool_return_can_overrun_budget 钉住现在的做法。
    备一个题包约 2 秒，题包会留着给后面的采样用。
    """
    started = time.time()
    lengths = {task_id: len(rollout.render_prompt(tokenizer, tau2_bridge.task_kit(task))) for task_id, task in tasks.items()}
    longest = max(lengths.values())
    print(f"[启动检查] 备了 {len(lengths)} 道题，用时 {time.time() - started:.0f} 秒；开局提示 {min(lengths.values())}～{longest} 个 token")
    if longest + max_episode_tokens > VLLM_MAX_MODEL_LEN:
        raise SystemExit(
            f"[启动检查] 最长的开局提示 {longest} + 整局预算 {max_episode_tokens} = {longest + max_episode_tokens}，"
            f"超过 vLLM 的上下文上限 {VLLM_MAX_MODEL_LEN}。整局预算最多设 {VLLM_MAX_MODEL_LEN - longest}"
        )
    print(f"[启动检查] 最长的开局提示 {longest} + 整局预算 {max_episode_tokens} = {longest + max_episode_tokens}，不超过 {VLLM_MAX_MODEL_LEN}")
    return lengths


def make_rollout_func(tasks, tokenizer, max_episode_tokens, keep, over_budget="zero", cap_turn="end"):
    """造一个 TRL 要的 rollout_func(prompts, trainer)。keep 是一个列表，每采一批就把结果追加进去，存盘用。"""

    def rollout_func(prompts, trainer):
        # 数据集里每条 prompt 只有一条用户消息，内容就是题号；真正的开局提示在 collect 里按题号渲染。
        task_ids = [prompt[-1]["content"] for prompt in prompts]
        kits = [tau2_bridge.task_kit(tasks[task_id]) for task_id in task_ids]

        def generate(contexts):
            _, ids, logprobs, _, _ = trainer.vllm_generation.generate(prompts=contexts, images=None, num_generations=1)
            return [(list(i), [top[0] for top in lp]) for i, lp in zip(ids, logprobs)]

        started = time.time()
        # stop_ids：vLLM 碰到哪些 token 会停，就是 TRL 认的这几个结束符。collect 判一轮是不是写满被截要用（11-28 第二次审查）
        out = rollout.collect(
            kits, tokenizer, generate, max_episode_tokens, over_budget=over_budget, cap_turn=cap_turn, stop_ids=trainer.eos_token_ids
        )
        out["seconds"] = [round(time.time() - started, 1)] * len(kits)
        if keep is not None:
            keep.append(out)
        return out

    return rollout_func


def reward_from_rollout(prompts, completions, reward=None, ending=None, num_turns=None, log_metric=None, **kwargs):
    """奖励在 collect 里已经从 env_core 拿到了，这里原样交给 TRL，并记各收尾方式的比例。"""
    if log_metric is not None:
        n = len(ending)
        for kind in rollout.ALL_ENDINGS:
            log_metric(f"ending/{kind}", sum(e == kind for e in ending) / n)
        log_metric("episode/num_turns", sum(num_turns) / n)
    return [float(r) for r in reward]


def make_trainer_class():
    """在 GRPOTrainer 外面包一层记账。只加计时、量显存、写文件，不改采样、优势和损失。
    另挂一个回调 UseThisRunsIntervals：接着训时，存盘间隔按这次写的算。"""
    import torch
    from transformers import TrainerCallback
    from trl import GRPOTrainer

    class UseThisRunsIntervals(TrainerCallback):
        """接着训时，存盘间隔按这次命令行写的 --save-steps 算（11-28 第二次审查 P1-1）。

        transformers 接着训时，先按这次的参数算好间隔，再拿检查点里的 trainer_state.json 把整个训练状态换掉，
        原来的间隔也跟着载回来（trainer.py 第 1675～1690 行）。判哪一步存盘只看载回来的这个（trainer_callback.py
        第 584～588 行），这次写的只换来一条 save_steps 对不上的警告。上游报过（transformers#28867），想改它的 PR #36303 没合。
        on_train_begin 在载完检查点以后才调（trainer.py 第 1639 行），这时按这次的参数重算一遍间隔。
        不是接着训时，重算出来的和原来一样。记日志的间隔也一起重算，它写死为 1。
        """

        def on_train_begin(self, args, state, control, **kwargs):
            state.compute_steps(args, state.max_steps)

    class LoggedGRPOTrainer(GRPOTrainer):
        """几处约定（11-27 审查丁 2 要求写明），改相邻代码时要留意：
          kept   main() 里的 kept 列表同时交给 make_rollout_func 和本类。TRL 每一步只调一次 rollout_func，
                 所以 _generate_and_score_completions 里取 kept[-1] 就是这一步采的那一批，存盘后清空。
          log    每次 log 记一步，靠的是 logging_steps=1；改了它，各步的记账会串。
          顺序    out 里各局的顺序是打乱小批之前的：TRL 先在 _generate_and_score_completions 里算完，
                 再在 _prepare_inputs 里打乱（grpo_trainer.py 第 1610～1612 行）。所以 out 和 batch 一局对一局。
        """

        kept = None  # make_rollout_func 的 keep 列表
        prompt_lengths = None  # {题号: 开局提示的 token 数}
        run_dir = None
        trim_padding = True  # 见 _get_per_token_logps_and_entropies

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(UseThisRunsIntervals())
            # 每一步的记账放在实例上。原来定义在类上，第一次 log 之前的 append 改的是类的属性（审查丁 2）。
            self._micro_seconds = []  # 这一步每个小批用了几秒，见 training_step
            self._micro_peaks = []  # 这一步每个小批的显存峰值（已分配、已预留），单位字节
            self._micro_tokens = []  # 这一步每个小批过模型的宽度（裁掉补齐以后一条序列多少 token）

        def _generate_and_score_completions(self, inputs):
            """TRL 的这一步先采样、再不带梯度把整批过一遍模型算旧 log 概率。这里只在它前后计时、量显存、存档。"""
            torch.cuda.reset_peak_memory_stats()
            started = time.time()
            out = super()._generate_and_score_completions(inputs)
            took = time.time() - started
            batch = self.kept[-1]  # 这一步采的那一批，见类的说明
            record = {
                "rollout_seconds": batch["seconds"][0],
                "score_seconds": round(took - batch["seconds"][0], 1),  # 含把新权重同步给 vLLM 的时间
                "score_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 2),
                "score_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 2),
                "padded_prompt_tokens": int(out["prompt_ids"].size(1)),
                "padded_completion_tokens": int(out["completion_ids"].size(1)),
                "episodes": {
                    "task_id": batch["task_id"],
                    "reward": batch["reward"],
                    "ending": batch["ending"],
                    "num_turns": batch["num_turns"],
                    "prompt_tokens": [len(ids) for ids in batch["prompt_ids"]],
                    "completion_tokens": [len(ids) for ids in batch["completion_ids"]],
                    "model_tokens": [sum(mask) for mask in batch["env_mask"]],
                    "wrote_call_at_cap": batch["wrote_call_at_cap"],
                    "advantage": [round(a, 4) for a in out["advantages"].tolist()],
                },
            }
            # 报警器：以 <|im_end|> 以外的停止符收尾的轮。模型目录没有 generation_config.json，vLLM 从 config.json
            # 补出的结束符是 248044 即 <|endoftext|>，碰到它也停。这样的轮要是解析出调用，后面直接接工具返回，
            # 上文里少一个 <|im_end|>，和评测不一致。冒烟预演只在训坏的模型上见过 1 次。
            other_stop = set(self.eos_token_ids) - {self.processing_class.eos_token_id}
            record["episodes"]["other_stop_turns"] = [sum(t in other_stop for t in turns) for turns in batch["turn_last_ids"]]
            if "old_per_token_logps" in out and "sampling_per_token_logps" in out:
                # 采样修正要用的量：训练模型重算的 log 概率 减 vLLM 采样时给的 log 概率，只看模型写的 token。
                mask = out["completion_mask"] * out["tool_mask"]
                diff = torch.nan_to_num((out["old_per_token_logps"] - out["sampling_per_token_logps"]) * mask, nan=0.0).float()
                count = mask.sum(-1).clamp(min=1)
                record["episodes"]["logp_diff_sum"] = [round(x, 4) for x in diff.sum(-1).tolist()]
                record["episodes"]["logp_diff_abs_mean"] = [round(x, 5) for x in (diff.abs().sum(-1) / count).tolist()]
                record["episodes"]["logp_diff_abs_max"] = [round(x, 4) for x in diff.abs().max(-1).values.tolist()]
                # TRL 记的修正系数最大值是截过的，最大只能是上限 3.0，看不出截了多少。这里数截之前超过上限的 token。
                # 单位是 token：每个 token 自己的系数超没超。--is-mode 用 sequence_* 时，上限管的是整局一个的系数，
                # 被清零的局数另看 sampling/episodes_masked_by_is，两个数不是一回事（11-28 第二次审查）。
                cap = self.vllm_importance_sampling_clip_max
                if cap is not None:
                    over = (diff.exp() > cap) & mask.bool()
                    record["episodes"]["ratio_over_cap_tokens"] = over.sum(-1).tolist()
                    record["ratio_over_cap_frac"] = round(over.sum().item() / max(1, int(mask.sum().item())), 6)
                # 存档加一项：训练模型重算的每个 token 的 log 概率，和 vLLM 给的 logprobs 一一对齐，不进损失的位置记 0.0。
                # 冒烟第 14 步有一个 token 两边差 2.2，当时存档里只有 vLLM 那一边，查不出是哪一个。
                old = (out["old_per_token_logps"] * mask).float().tolist()
                batch["old_logprobs"] = [[round(x, 5) for x in row[: len(ids)]] for row, ids in zip(old, batch["completion_ids"])]
                if "importance_sampling_ratio" in out:
                    ratio = out["importance_sampling_ratio"]
                    if ratio.size(1) == 1:  # 整局一个权重
                        # 存 4 位有效数字，不按小数点后 4 位舍。整局系数是 exp(整局 log 概率差之和)，可以很小：原来 0.00004
                        # 存成 0.0，会被当成被清零的局，数进 sampling/episodes_masked_by_is（11-28 第二次审查）
                        record["episodes"]["is_ratio"] = [float(f"{x:.4g}") for x in ratio.squeeze(1).tolist()]
            self._step_record = record
            path = self.run_dir / "rollouts" / f"step-{self.state.global_step + 1:04d}.json.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(path, "wt", encoding="utf-8") as f:
                json.dump(batch, f, ensure_ascii=False)
            self.kept.clear()  # 已经存盘，不在内存里攒着
            torch.cuda.reset_peak_memory_stats()  # 下面量的是前向、反向那一段
            record["before_train_allocated_gib"] = round(torch.cuda.memory_allocated() / GIB, 2)  # 这时还没有中间结果
            done = time.time()
            record["generate_seconds"] = round(took, 1)
            # 采样、重算之后到这里的一段：算上面这些记账的数、写存档（转成列表、json 编码、gzip 压缩）。原来没有单记，
            # 每步秒数漏了它，第一个小批的秒数又多算了它（11-28 第二次审查）。存档里有了 old_logprobs，这一段更长
            record["archive_seconds"] = round(done - started - took, 1)
            self._score_done_at = done
            return out

        def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, compute_entropy=False, **kwargs):
            """过模型之前，把每个小批两头全是补齐的那几列裁掉；算完再把结果补回原来的宽度，补 0。

            TRL 把一步里所有的局补成一样长，再切成小批过模型：提示短的在左边补，提示之后短的在右边补。
            于是一个小批里常有几列，这个小批的每一局在那里都是补齐。裁掉它们有两个好处：
              右边那一截不用白算；
              一次只过 1 局时，裁完一个补齐都不剩，注意力不用带遮罩，走的是快的那条路。
              11-25 实测，1.3 万 token 上下的序列，前向加反向从约 1.7 秒降到约 1.0 秒。
            为什么结果不变：模型从左往右看，右边的补齐影响不到左边真 token 的结果；左边的补齐本来就被遮罩挡着，
            裁掉它只让每个 token 的位置编号整体往前挪几格，而这个模型的位置编码只看两个 token 相隔多远。
            补齐位置上的结果本来也被遮罩乘成 0。
            「不变」说的是算式。两条路的数值实现不同，每个 token 的 log 概率在小数点后第二、三位上会有出入，
            和训练模型对 vLLM 的出入一样大。在卡上实测对照过。
            --trim-padding off 关掉它，回到 TRL 原样。
            两处约定：带图像之类的额外输入（kwargs 里有不是 True/False、也不是 None 的值）时，不裁，走 TRL 原路；
            第三个返回值固定是 None，TRL 给 MoE 模型的辅助损失留的位置用不上。换 MoE 或多模态模型时要回头看。
            """
            if not self.trim_padding or any(v is not None for v in kwargs.values() if not isinstance(v, bool)):
                return super()._get_per_token_logps_and_entropies(
                    model, input_ids, attention_mask, logits_to_keep, batch_size=batch_size, compute_entropy=compute_entropy, **kwargs
                )
            batch_size = batch_size or input_ids.size(0)
            total = input_ids.size(1)
            all_logps, all_entropies = [], []
            for start in range(0, input_ids.size(0), batch_size):
                ids = input_ids[start : start + batch_size]
                mask = attention_mask[start : start + batch_size]
                real = mask.any(dim=0).nonzero()  # 这个小批里，至少有一局是真 token 的列
                left = min(int(real.min()), total - logits_to_keep)  # 左边能裁的列数；只裁提示那一段
                cut = min(total - int(real.max()) - 1, logits_to_keep - 1)  # 右边能裁的列数；提示之后至少留 1 列
                if torch.is_grad_enabled():  # 求梯度的那一遍才记：这个小批过模型的宽度，记账用
                    self._micro_tokens.append(total - left - cut)
                logps, entropies, _ = super()._get_per_token_logps_and_entropies(
                    model, ids[:, left : total - cut], mask[:, left : total - cut], logits_to_keep - cut, compute_entropy=compute_entropy, **kwargs
                )
                all_logps.append(torch.nn.functional.pad(logps, (0, cut)))
                if compute_entropy:
                    all_entropies.append(torch.nn.functional.pad(entropies, (0, cut)))
            return torch.cat(all_logps, dim=0), (torch.cat(all_entropies, dim=0) if compute_entropy else None), None

        def training_step(self, model, inputs, num_items_in_batch):
            """只记账：每个小批前向加反向用了几秒、显存峰值到过多少。一步的第一个小批里含采样和重算，记秒数时减掉。"""
            started = time.time()
            out = super().training_step(model, inputs, num_items_in_batch)
            self._micro_seconds.append(time.time() - started)
            self._micro_peaks.append((torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
            torch.cuda.reset_peak_memory_stats()  # 下一个小批从头量；最后一个小批之后量到的是更新参数那一下
            return out

        def log(self, logs, start_time=None):
            record = getattr(self, "_step_record", None)
            if record is not None and "train_runtime" not in logs:
                eps = record["episodes"]
                train_seconds = round(time.time() - self._score_done_at, 1)  # 分小批前向、反向，加更新参数
                # 前向反向那一段的显存峰值：各个小批的峰值，和更新参数那一下的峰值，取最大的
                peaks = self._micro_peaks + [(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())]
                extra = {
                    "time/rollout_seconds": record["rollout_seconds"],
                    "time/score_seconds": record["score_seconds"],
                    "time/archive_seconds": record["archive_seconds"],
                    "time/train_seconds": train_seconds,
                    "time/step_seconds": round(record["rollout_seconds"] + record["score_seconds"] + record["archive_seconds"] + train_seconds, 1),
                    "memory/score_peak_allocated_gib": record["score_peak_allocated_gib"],
                    "memory/train_peak_allocated_gib": round(max(p[0] for p in peaks) / GIB, 2),
                    "memory/train_peak_reserved_gib": round(max(p[1] for p in peaks) / GIB, 2),
                    "episode/completion_tokens_max": max(eps["completion_tokens"]),
                    "episode/completion_tokens_mean": sum(eps["completion_tokens"]) / len(eps["completion_tokens"]),
                    "episode/wrote_call_at_cap": sum(eps["wrote_call_at_cap"]),
                    "episode/other_stop_turns": sum(eps["other_stop_turns"]),
                }
                if "ratio_over_cap_frac" in record:
                    extra["sampling/ratio_over_cap_frac"] = record["ratio_over_cap_frac"]
                if "is_ratio" in eps:
                    extra["sampling/episodes_masked_by_is"] = sum(r == 0.0 for r in eps["is_ratio"]) / len(eps["is_ratio"])
                logs = {**logs, **extra}
            super().log(logs, start_time)
            line = dict(self.state.log_history[-1])
            if record is not None and "train_runtime" not in logs:
                line.update({k: v for k, v in record.items()})
                micro = list(self._micro_seconds)
                if micro:
                    micro[0] = max(0.0, micro[0] - record["generate_seconds"] - record["archive_seconds"])  # 第一个小批里含采样、重算、写存档
                line["micro_seconds"] = [round(x, 2) for x in micro]
                line["micro_peak_allocated_gib"] = [round(p[0] / GIB, 2) for p in self._micro_peaks]
                line["micro_tokens"] = list(self._micro_tokens)  # 关掉裁补齐时不记，是空的
                line["update_peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 2)  # 更新参数那一下
                self._micro_seconds, self._micro_peaks, self._micro_tokens = [], [], []
                self._step_record = None
            with open(self.run_dir / "steps.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            # 出 NaN 就停。transformers 先记日志、后存检查点（trainer.py 第 2249、2260 行），在这里停，坏了的这一步不会存盘。
            bad = nonfinite_fields(line)
            if bad:
                raise SystemExit(
                    f"[停训] 第 {line.get('step')} 步的 {bad} 不是有限数，训练停在这里。这一步的记录已写进 steps.jsonl；"
                    f"这一步更新以后的权重没有存。输出目录里最近的检查点：{latest_checkpoint(self.run_dir) or '没有'}"
                )

    return LoggedGRPOTrainer


def git_commit():
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        head = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return head + ("+改动未提交" if dirty else "")
    except OSError:
        return "未知"


# ---- 11-27 加：运行记录记全、出 NaN 就停、存检查点与接着训 ----


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def git_output(*args, cwd=PROJECT_ROOT):
    """跑一条 git 命令，返回输出的原始字节。git 报错就抛 CalledProcessError。"""
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=True).stdout


def sha256_file(path):
    """文件的 sha256 和字节数；文件不在就是 None。"""
    path = Path(path).expanduser()
    if not path.is_file():
        return None
    data = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def code_state(tag):
    """这一次启动跑的是哪份代码。返回两样：写进 run_config.json 的一段；要存进输出目录的文件 {相对路径: 内容}。

    记提交号、git status 的每一行、scripts/ 下每个 .py 的 md5。有没提交的改动时另存两样，
    免得像冒烟训练那样，事后只能靠另取的快照认代码：
        code-{tag}.diff              已进仓的文件相对提交的改动（git diff HEAD）
        code-{tag}-untracked/        scripts/ 下还没进仓的文件，原样存一份
    这两样在启动时读好，等启动检查都过了，由 write_launch_records 一起写（11-28 第三次审查）。原来在这里当场写。
    """
    state, files = {"commit": git_commit()}, {}
    try:
        status = git_output("status", "--porcelain", "--untracked-files=all").decode("utf-8", "replace").splitlines()
        diff = git_output("diff", "HEAD", "--binary") if status else b""
    except (OSError, subprocess.CalledProcessError) as error:
        state["error"] = f"git 跑不了：{error}"
        status, diff = [], b""
    state["status"] = status
    if diff:
        files[f"code-{tag}.diff"] = diff
        state["diff_file"] = f"code-{tag}.diff"
    untracked = [line[3:] for line in status if line.startswith("?? ") and line[3:].startswith("scripts/")]
    for name in untracked:
        files[f"code-{tag}-untracked/{name}"] = (PROJECT_ROOT / name).read_bytes()
    if untracked:
        state["untracked_copied"] = untracked
    state["scripts_md5"] = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted((PROJECT_ROOT / "scripts").glob("*.py"))}
    return state, files


def tau2_source():
    """tau2 的源码在哪、是哪个提交。机器上的 tau2 是从 git 拷下来、可编辑安装的。"""
    import tau2

    package = Path(tau2.__file__).resolve().parent
    root = next((folder for folder in package.parents if (folder / "pyproject.toml").is_file()), package)
    if not (root / ".git").exists():
        return {"path": str(root), "commit": None, "note": "这份源码不在 git 里；机器上的目录名带着提交号"}
    try:
        commit = git_output("rev-parse", "HEAD", cwd=root).decode().strip()
        dirty = bool(git_output("status", "--porcelain", cwd=root).strip())
    except (OSError, subprocess.CalledProcessError) as error:
        return {"path": str(root), "commit": None, "error": str(error)}
    return {"path": str(root), "commit": commit, "dirty": dirty}


VERSION_PACKAGES = [
    "trl", "transformers", "vllm", "torch", "flash-linear-attention", "accelerate", "datasets",
    "tokenizers", "safetensors", "numpy", "tau2", "wandb",
]


def package_versions():
    """影响数值或行为的各个包的版本，外加 Python、CUDA、显卡型号和驱动。"""
    import torch

    out = {"python": sys.version.split()[0]}
    for name in VERSION_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    out["cuda"] = torch.version.cuda
    out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    try:
        query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        out["driver"] = subprocess.run(query, capture_output=True, text=True, timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        out["driver"] = None
    return out


def data_fingerprints(tasks_file):
    """题号清单和 data/splits/ 下各清单的 sha256。护栏读的是后几份，哪一份改过，从记录上就看得出来。"""
    out = {"tasks_file": sha256_file(tasks_file)}
    for name in ["train_list.txt", "holdout.txt", "quarantine.txt", "test.txt", "manifest.json"]:
        out[name] = sha256_file(tau2_bridge.SPLITS_DIR / name)
    return out


def env_snapshot():
    """会改变 vLLM、torch、TRL 行为的环境变量。名字里像密钥的一律不记。"""
    prefixes = ("VLLM_", "PYTORCH_", "TORCH_", "CUDA_", "NCCL_", "TRL_", "TOKENIZERS_", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "WANDB_MODE", "WANDB_DIR", "WANDB_PROJECT")
    secret = ("KEY", "SECRET", "PASSWORD", "_TOKEN")
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(prefixes) and not any(s in k for s in secret)}


def nonfinite_fields(line, keys=("loss", "grad_norm")):
    """一步的记录里，哪几项不是有限数（NaN 或正负无穷）。返回 {项名: 值}，都正常就是空的。"""
    return {k: line[k] for k in keys if isinstance(line.get(k), (int, float)) and not math.isfinite(line[k])}


def checkpoint_number(path):
    """checkpoint-12 这样的目录名里的步数；名字不是这个样子就是 None。"""
    name = Path(path).name
    tail = name[len(CHECKPOINT_PREFIX) :]
    return int(tail) if name.startswith(CHECKPOINT_PREFIX) and tail.isdigit() else None


def list_checkpoints(run_dir):
    """输出目录下的检查点，按步数从小到大。"""
    found = [p for p in Path(run_dir).glob(f"{CHECKPOINT_PREFIX}*") if p.is_dir() and checkpoint_number(p) is not None]
    return sorted(found, key=checkpoint_number)


def latest_checkpoint(run_dir):
    found = list_checkpoints(run_dir)
    return str(found[-1]) if found else None


def checkpoint_kind(ckpt):
    """检查点带不带优化器状态。transformers 要 optimizer.pt 和 scheduler.pt 都在才载入（trainer.py 第 3885 行），缺一个就都不载入。"""
    has_optimizer = (ckpt / "optimizer.pt").is_file() or (ckpt / "optimizer.bin").is_file()
    return "full" if has_optimizer and (ckpt / "scheduler.pt").is_file() else "model_only"


def check_resume(args, run_dir, schedule):
    """接着训之前的检查。都过了，返回写进 run_config.json 的一段；有一样不对就停。

    接着训只接在原来的输出目录里：--resume-from 必须是 --output-dir 下的 checkpoint-步数。
    这样 steps.jsonl、rollouts/、新的检查点都接着原来那份写，一次训练只有一个目录。查五样：
      1. 检查点在，读得到它是第几步（记作 N）；--max-steps 大于 N。
      2. RESUME_MUST_MATCH 里的参数和原来那次一样；这次排出来的前 N 步，和原来 schedule.json 的前 N 步逐道相同。
         transformers 接着训时，把前 N 步的数据跳过去（trainer.py 第 1829～1833 行），排题对不上，接上的就是别的题。
      3. 输出目录里没有比 N 新的检查点：从旧的接着训，会把它们一个个盖掉。
      4. 学习率随步数降的两种（linear、cosine），--max-steps 不能改：降的曲线跟着总步数变，接上去的那一步学习率会跳。
      5. 只存模型的检查点里没有学习率调到哪一步的记录（scheduler.pt），接着训时调法从第 0 步重来，
         预热会再来一遍、降的会从头降。所以只存模型的检查点，只许在学习率全程不变、不预热时接。
    带优化器状态的检查点，接着训时学习率的设定值取检查点里存的，命令行写的不起作用；所以第 2 样连学习率也查。
    """
    ckpt = Path(args.resume_from).expanduser().resolve()
    state_file = ckpt / "trainer_state.json"
    if not state_file.is_file():
        raise SystemExit(f"[接着训] {ckpt} 里没有 trainer_state.json，不是 transformers 存的检查点")
    if ckpt.parent != run_dir.resolve():
        raise SystemExit(f"[接着训] 检查点在 {ckpt.parent} 下，--output-dir 是 {run_dir}。接着训只接在原来的输出目录里，两处要是同一个目录")
    step = int(json.loads(state_file.read_text(encoding="utf-8"))["global_step"])
    if checkpoint_number(ckpt) != step:
        raise SystemExit(f"[接着训] 检查点目录叫 {ckpt.name}，里面记的却是第 {step} 步，对不上")
    if args.max_steps <= step:
        raise SystemExit(f"[接着训] 检查点已经是第 {step} 步，--max-steps {args.max_steps} 要大于它")
    if not (run_dir / "run_config.json").is_file() or not (run_dir / "schedule.json").is_file():
        raise SystemExit("[接着训] 输出目录里缺原来那次的 run_config.json 或 schedule.json，对不了参数和排题")
    old_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    old_args = (old_config.get("resumes") or [old_config])[-1]["args"]  # 接着训过的，以最近一次的参数为准

    changed = {k: (old_args.get(k, default), getattr(args, k)) for k, default in RESUME_MUST_MATCH.items() if old_args.get(k, default) != getattr(args, k)}
    if changed:
        lines = "\n".join(f"  --{k.replace('_', '-')}：原来是 {old}，这次是 {new}" for k, (old, new) in changed.items())
        raise SystemExit(f"[接着训] 下面的参数和原来那次不一样。接着训就是同一次训练接着跑，这几个不能改：\n{lines}")
    old_schedule = json.loads((run_dir / "schedule.json").read_text(encoding="utf-8"))
    if schedule[:step] != old_schedule[:step]:
        first = next(i for i in range(step) if i >= len(old_schedule) or schedule[i] != old_schedule[i])
        raise SystemExit(f"[接着训] 这次排出来的第 {first + 1} 步的题和原来那次不一样，数据接不上。题号清单的内容改过吗？")
    later = [p.name for p in list_checkpoints(run_dir) if checkpoint_number(p) > step]
    if later:
        raise SystemExit(
            f"[接着训] 输出目录里还有比第 {step} 步新的检查点：{'、'.join(later)}。从第 {step} 步接着训会把它们一个个盖掉。"
            f"要接最新的，--resume-from 换成 {later[-1]}；真要从第 {step} 步重来，先把它们挪出输出目录"
        )
    if args.lr_scheduler in ("linear", "cosine") and args.max_steps != old_args.get("max_steps"):
        raise SystemExit(
            f"[接着训] 学习率用 {args.lr_scheduler} 时，--max-steps 不能改（原来 {old_args.get('max_steps')}，这次 {args.max_steps}）："
            "降的曲线跟着总步数变，接上去的那一步学习率会跳"
        )
    kind = checkpoint_kind(ckpt)
    if kind == "model_only" and (args.lr_scheduler != "constant" or args.warmup_steps):
        raise SystemExit(
            f"[接着训] {ckpt.name} 只存了模型，没有学习率调到哪一步的记录。学习率用 {args.lr_scheduler}、预热 {args.warmup_steps} 步时，"
            "接着训会从第 0 步重新调。要用这种调法又要能接着训，存检查点时加 --save-only-model off"
        )
    differ = {k: (old_args.get(k), v) for k, v in vars(args).items() if k not in RESUME_MUST_MATCH and old_args.get(k) != v}
    return {"from": str(ckpt), "step": step, "kind": kind, "args_changed": differ}


def set_aside_records_after(run_dir, step, stamp):
    """把原来那次第 N 步以后留下的记录挪到一边，返回挪了什么。

    接着训会把第 N 步以后重跑一遍，不挪的话 steps.jsonl 里同一步会有两行、rollouts/ 里的存档会被盖掉。
    不删：挪进输出目录下的 stale-after-step-N-时间/。写了一半、读不出来的行也挪过去。
    """
    aside = run_dir / f"stale-after-step-{step}-{stamp}"
    moved = {"dir": aside.name, "steps_lines": 0, "rollouts": []}
    path = run_dir / "steps.jsonl"
    if path.exists():
        keep, stale = [], []
        for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
            try:
                stale_line = int(json.loads(raw).get("step", 0)) > step
            except (json.JSONDecodeError, TypeError, ValueError):
                stale_line = True
            (stale if stale_line else keep).append(raw)
        if stale:
            aside.mkdir(parents=True, exist_ok=True)
            (aside / "steps.jsonl").write_text("".join(stale), encoding="utf-8")  # 先存好挪走的几行，再改原文件
            path.write_text("".join(keep), encoding="utf-8")
            moved["steps_lines"] = len(stale)
    for file in sorted((run_dir / "rollouts").glob("step-*.json.gz")):
        number = file.name[len("step-") :].split(".")[0]
        if number.isdigit() and int(number) > step:
            target = aside / "rollouts" / file.name
            target.parent.mkdir(parents=True, exist_ok=True)
            file.rename(target)
            moved["rollouts"].append(file.name)
    return moved


def write_launch_records(run_dir, schedule, resume, launch, code_files):
    """把这一次启动写进输出目录，返回写进 run_config.json 的那一段。由 launch_records_callback 在 trainer.train() 开头调。

    11-28 第三次审查：原来一开头就写。接着训的，先挪走原来第 N 步以后的记录、往 run_config.json 里登记一次接着训；
    新训练的，先写 run_config.json。之后载模型、起 vLLM、看盘，哪一样停下，模型一步没训，记录却已经改了：
    接着训的少了原来后几步、多了一次接着训；新训练的留下 run_config.json，原目录重试会被当成跑过的训练。
    现在等启动检查都过了、进了 trainer.train()、载完检查点、wandb 也起来以后才写。在这之前停下的，输出目录里不留记录，
    终端里的输出就是痕迹。写完以后、第 1 步记下之前停的（如第 1 步采样时爆显存），记录照样留着，
    见 parse_args 里只有 run_config.json 的那一条。

    launch 是这一次启动的那一段。新训练的，它就是整份 run_config.json。接着训的，先挪走旧记录，
    把 check_resume 的结果和挪了什么放在它前面，追加进原来那份 run_config.json 的 resumes 里。
    code_files 是 code_state 读好的代码改动，{相对路径: 内容}。
    """
    for name, data in code_files.items():
        path = run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if resume is None:
        record = run_config = launch
    else:
        moved = set_aside_records_after(run_dir, resume["step"], time.strftime("%m%d-%H%M%S"))
        record = {**resume, "set_aside": moved, **launch}
        run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        run_config.setdefault("resumes", []).append(record)
    (run_dir / "schedule.json").write_text(json.dumps(schedule, ensure_ascii=False, indent=1), encoding="utf-8")
    write_json(run_dir / "run_config.json", run_config)
    return record


def launch_records_callback(run_dir, schedule, resume, launch, code_files):
    """返回一个 transformers 的回调，在 trainer.train() 开头、第 1 步之前调 write_launch_records（11-28 第三次审查）。

    为什么挂在 on_train_begin 上：接着训时，transformers 先载检查点里的权重、训练状态、优化器状态
    （trainer.py 第 1550、1683、1795 行），再挨个调各回调的 on_train_begin（第 1639 行）；
    wandb 就在它自己的 on_train_begin 里起（integration_utils.py 第 826～835 行）。main() 最后才挂这个回调，排在它们后面。
    所以载检查点出错、wandb 连不上或卡住按了 Ctrl-C，输出目录里的记录都还没动，同一条命令可以直接重跑。
    """
    from transformers import TrainerCallback

    class WriteLaunchRecords(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            record = write_launch_records(run_dir, schedule, resume, launch, code_files)
            moved = record.get("set_aside")
            if moved and (moved["steps_lines"] or moved["rollouts"]):
                print(f"[接着训] 原来第 {resume['step']} 步以后的 {moved['steps_lines']} 行记录、{len(moved['rollouts'])} 份存档挪到了 {moved['dir']}/")

    return WriteLaunchRecords()


def checkpoint_bytes(ckpt):
    """一个检查点目录在盘上占多少字节：里面所有文件的大小加起来。"""
    return sum(p.stat().st_size for p in Path(ckpt).rglob("*") if p.is_file())


def check_disk_for_checkpoints(args, run_dir, total_params, trainable_params, first_step):
    """开训前看磁盘放不放得下要存的检查点和最终模型，放不下就停，免得训到一半、或者训完才发现存不下。返回打印用的一句话。

    一个新检查点：全部参数各 4 字节（权重是 fp32）；带优化器状态时，要训练的参数各再加 8 字节（AdamW 给每个参数记 2 个数）。
    最后一步也会存一个（transformers 的 trainer_callback.py 第 602～604 行）。
    transformers 存检查点时先把新的整个写完，再删到只剩 --save-total-limit 个，删的是最早写的（trainer.py 第 3321～3388 行）。
    这里照这个顺序逐次算：每存一个，先加上新的，记下这时盘上比开训前多占多少，再删掉最早的几个。
    整个过程里多占得最多的那一下，就是要留的空间。输出目录里已有的检查点（接着训时）按实际大小算，轮到时也一起删。
    11-28 第二次审查（P1-3）以前按个数估，有两处少算：接着训时调低 --save-total-limit，会算成一个新的都不用多占；
    从只存模型改成带优化器状态，会把删掉的小检查点当成和新的一样大。
    --save-final 训完另存的最终模型只有权重，全部参数各 4 字节，存在 final/ 下，不会被删。
    11-28 第三次审查：只存最终模型（--save-final，--save-steps 0）时，main() 原来不调这里，训完才发现放不下，
    又没有中途的检查点可接。现在也调，只算最终模型这一份。
    """
    final = total_params * 4 if args.save_final else 0
    if args.save_steps:
        per = total_params * 4 + (0 if args.save_only_model == "on" else trainable_params * 8)
        saves = [s for s in range(first_step + 1, args.max_steps + 1) if s % args.save_steps == 0 or s == args.max_steps]
        existing = [checkpoint_bytes(p) for p in list_checkpoints(run_dir)]  # 按步数从小到大，也就是写的先后
    else:
        per, saves, existing = 0, [], []  # 中途不存：已有的检查点不动，也不用多占
    disk, peak = list(existing), 0
    for _ in saves:
        disk.append(per)
        peak = max(peak, sum(disk) - sum(existing))
        if args.save_total_limit is not None:
            disk = disk[-args.save_total_limit :]
    need = peak + final + 5 * GIB
    free = shutil.disk_usage(run_dir).free
    tail = f"。盘上要多占约 {need / GIB:.0f} GiB（含 5 GiB 余量），盘上还剩 {free / GIB:.0f} GiB"
    if args.save_steps:
        have = ""
        if existing:
            have = f"；输出目录里已有 {len(existing)} 个，共 {sum(existing) / GIB:.1f} GiB"
            if args.save_total_limit is not None:
                have += "，存了新的以后也照这个数删"
        message = (
            f"[存盘] 每 {args.save_steps} 步存一个检查点，最后一步也存，这次一共存 {len(saves)} 个；"
            f"一个约 {per / GIB:.1f} GiB（{'只存模型' if args.save_only_model == 'on' else '带优化器状态'}），"
            f"最多留 {args.save_total_limit or '不限'} 个{have}"
            + (f"；训完另存最终模型，约 {final / GIB:.1f} GiB" if final else "")
            + tail
        )
        advice = "。放不下：调小 --save-total-limit、改成只存模型，或者调大 --save-steps" + (
            "；旧检查点在头一个新检查点写完之前都还占着盘，也可以先把接着训用不着的挪出输出目录" if existing else ""
        )
    else:
        message = f"[存盘] 中途不存检查点；训完把模型存进 final/，约 {final / GIB:.1f} GiB" + tail
        advice = "。放不下：先腾出盘上的空间再训"
    if need > free:
        raise SystemExit(message + advice)
    return message


def memory_and_kl_lines(trainer, beta, vllm_fraction, allocated_gib, gpu_total_gib, resuming):
    """开训前打印的 [显存] 一行，和 --beta 大于 0 时的 [KL] 一行。拆成函数，是为了测试能在 CPU 上直接核。

    --beta 大于 0 时，TRL 建 trainer 时按模型路径另载一份训练前的模型当参考（grpo_trainer.py 第 1029～1050 行），
    精度跟训练模型一样（fp32），也放在卡上。原来 [显存] 这一行没单列它，它的 8.2 GiB 被算进了「vLLM 占的」。
    参考模型只在建 trainer 时载这一次。接着训时，transformers 只把检查点载进训练模型（trainer.py 第 1550、3568～3571 行），
    参考模型不动，所以仍是训练前的权重。
    kl 是 TRL 算、TRL 记的（grpo_trainer.py 第 3219～3226、3381～3390、3433～3434 行）：每个 token 算 exp(r) - r - 1，
    r 是参考模型减训练模型的 log 概率（k3 估计），再乘上修正系数 coef_1；在一个小批里只对模型写的 token 平均
    （遮罩是 completion_mask × tool_mask，第 3148 行），一步里的各个小批再取平均。
    """
    weights_gib = sum(p.numel() * p.element_size() for p in trainer.model.parameters()) / GIB
    ref_model = getattr(trainer, "ref_model", None)
    ref_gib = sum(p.numel() * p.element_size() for p in ref_model.parameters()) / GIB if ref_model is not None else 0.0
    lines = [
        f"[显存] 开训前已分配 {allocated_gib:.1f} GiB：训练模型的权重 {weights_gib:.1f} GiB，"
        + (f"参考模型的权重 {ref_gib:.1f} GiB，" if ref_model is not None else "")
        + f"其余 {allocated_gib - weights_gib - ref_gib:.1f} GiB 是 vLLM 占的"
        f"（它的上限是显存的 {vllm_fraction:.0%}，即 {vllm_fraction * gpu_total_gib:.1f} GiB）"
    ]
    if beta:
        ref = f"训练前的权重，{next(ref_model.parameters()).dtype}" if ref_model is not None else "TRL 没建，查一下"
        lines.append(
            f"[KL] beta {beta:g}。参考模型：{ref}；" + ("这次是接着训，参考模型仍是训练前的，不是检查点里的。" if resuming else "接着训时也不换。")
            + "每步重算旧 log 概率时多过一遍参考模型，多花的时间记在 score_seconds 里。"
            "steps.jsonl 和 wandb 多一项 kl：k3 估计，只对模型写的 token 平均"
        )
    return lines


def guard_prefix_cache_reset(trainer):
    """vLLM 清前缀缓存不成功时停下（11-28 联网查上游问题后加的）。在建好 trainer 以后、trainer.train() 之前调。

    前缀缓存：开头相同的请求，vLLM 复用已经算好的 KV 和线性注意力层的状态，不再重算。所有局的开局提示开头都一样，
    一局里后一轮的上文又包着前一轮，所以命中很多。权重一换，这些缓存就作废了。
    TRL 每步把新权重推给 vLLM 以后，调 llm.reset_prefix_cache() 清掉它，却不看返回值
    （trl/generation/vllm_generation.py 第 524～528 行）。vLLM 0.32 发现还有块没放回去时不清、返回 False，
    只打一行警告（vllm/v1/core/block_pool.py 第 837～844 行）；TRL 一载入就把 vLLM 的日志压到只剩 ERROR
    （trl/_compat.py 第 87、135 行），这行警告也看不到。没清掉，下一步采样就可能接着用旧权重算的缓存，
    采样和采样修正用的 log 概率都偏，训练照跑、不报错。
    正常清得掉：推权重时，上一步的采样都已采完，块都已放回去。所以清不掉就停，不重试。
    做法：把 trainer.vllm_generation.llm 这个对象自己的 reset_prefix_cache 换成先调原来的、再看返回值的一层。
    TRL 调 self.llm.reset_prefix_cache() 时，调到的就是这一层。返回 False 才停；返回 True 或别的，原样交回。
    """
    llm = trainer.vllm_generation.llm
    reset = llm.reset_prefix_cache

    def reset_or_stop(*args, **kwargs):
        ok = reset(*args, **kwargs)
        if ok is False:
            raise SystemExit(
                f"[停训] 第 {trainer.state.global_step + 1} 步采样之前，新权重推给了 vLLM，清前缀缓存却没成功"
                "（vLLM 说还有块没放回去）。再采下去会用旧权重算的缓存，训练停在这里，这一步还没采样、没更新。"
                f"输出目录里最近的检查点：{latest_checkpoint(trainer.run_dir) or '没有'}。保存这几行再排查"
            )
        return ok

    llm.reset_prefix_cache = reset_or_stop


def parse_args(argv=None):
    """读命令行，再做不用载入模型就能做的检查，有一样不对就停。argv 不给就读本次运行的命令行；测试时传一个列表。

    11-27 从 main() 里挪出来，为的是测试能直接用真的命令行解析和这些检查。挪过来的检查一条没改；
    原来在训练那一段开头的「输出目录跑过没有」也挪了进来，不用等分词器和题包备好才报。
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks-file", required=True, help="题号清单，一行一个")
    ap.add_argument("--skip-tasks", type=int, default=0, help="跳过清单开头的几道题，从下一道取起")
    ap.add_argument("--limit-tasks", type=int, help="只用清单里（跳过以后）前几道题；不写就全用。调试用")
    ap.add_argument("--num-tasks", type=int, required=True, help="一批里有几道不同的题；训练时就是每一步用几道题")
    ap.add_argument("--num-generations", type=int, required=True, help="每道题采几局")
    ap.add_argument("--max-episode-tokens", type=int, required=True, help="整局预算：提示之后整局最多多少 token")
    ap.add_argument("--vllm-gpu-fraction", type=float, default=0.3, help="分给 vLLM 的显存占比")
    ap.add_argument("--sample-only", action="store_true", help="只采一批、不训练")
    ap.add_argument("--dump", help="只采样时：把采到的局存成 JSON")
    ap.add_argument("--output-dir", help="输出目录。只采样时默认 ~/ai/artifacts/runs/sample-only；训练时必须写")
    ap.add_argument("--seed", type=int, help="随机种子。只采样时默认 42（TRL 的默认值）；训练时必须写")
    # 以下是训练配置，训练时都必须写。
    ap.add_argument("--category-weights", help=TRAINING_REQUIRED["category_weights"])
    ap.add_argument("--over-budget", choices=["zero", "judge"], help="超了整局预算的局给几分。zero：0 分；judge：当作模型在这里停下，交给 tau2 照常判分")
    ap.add_argument("--cap-turn", choices=["end", "continue"], help="写满每轮上限的那一轮怎么收。end：一律当作没有调用、这一局结束；continue：解析得出调用就接着走（评测是这样）")
    ap.add_argument("--mask-truncated", choices=["on", "off"], help="末尾没有结束符的局进不进损失。on：整局不进损失（TRL 的 mask_truncated_completions）；off：照常进")
    ap.add_argument("--is-mode", choices=["sequence_mask", "sequence_truncate", "token_mask", "token_truncate", "off"], help="采样修正的做法（TRL 的 vllm_importance_sampling_mode）；off 是不修正")
    ap.add_argument("--gradient-checkpointing", choices=["on", "off"], help="梯度检查点：拿时间换显存")
    ap.add_argument("--micro-batch", type=int, help="一次过模型几局（TRL 的 per_device_train_batch_size）。一步的局数要能被它整除")
    ap.add_argument("--learning-rate", type=float, help="学习率的设定值。随步数怎么变见 --lr-scheduler，默认全程不变")
    ap.add_argument("--max-steps", type=int, help="训练几步。一步 = 采一批局 + 更新一次参数")
    ap.add_argument("--wandb", choices=["online", "offline", "off"], help="曲线记到 wandb：online 边跑边传；offline 先存在本机（$WANDB_DIR/wandb/ 下）、以后用 wandb sync 传；off 不记")
    ap.add_argument("--run-name", help="这次训练在 wandb 里的名字；不写就用输出目录的名字")
    ap.add_argument("--save-final", action="store_true", help="训练完把模型存进输出目录（fp32，约 8.9 GB）。冒烟不用存")
    ap.add_argument("--trim-padding", choices=["on", "off"], default="on", help="过模型前裁掉每个小批两头全是补齐的列，结果不变、只省时间。off 回到 TRL 原样，对照用")
    # 以下 8 个是 11-27 加的。都不写就和原来一样：中途不存检查点、学习率全程不变、不预热，
    # 不加 KL 项，损失按 dapo 平均。
    ap.add_argument("--save-steps", type=int, default=0, help="隔几步存一个检查点，存在输出目录的 checkpoint-步数/ 下，最后一步也存。默认 0：中途不存")
    ap.add_argument("--save-only-model", choices=["on", "off"], help="检查点只存模型（约 8.2 GiB），还是连优化器状态一起存（约 22.3 GiB）。只存模型的，接着训时优化器从头攒，学习率调到哪一步、随机数状态也都没存。--save-steps 大于 0 时必须写")
    ap.add_argument("--save-total-limit", type=int, help="最多留几个检查点，更早的自动删掉。不写就全留")
    ap.add_argument("--resume-from", help="从这个检查点接着训，如 输出目录/checkpoint-10。--output-dir 写原来那个目录，训练配置和原来一样，见 check_resume")
    ap.add_argument("--lr-scheduler", choices=LR_SCHEDULERS, default="constant", help="学习率怎么随步数变（TRL 的 lr_scheduler_type）。constant（默认）全程不变；constant_with_warmup 预热完不变；linear、cosine 预热完一路降到 0")
    ap.add_argument("--warmup-steps", type=int, default=0, help="预热几步：第 1 步学习率是 0，第 N+1 步升到设定值。默认 0。constant 不认预热")
    ap.add_argument(
        "--beta", type=float, default=0.0,
        help="KL 项的系数（TRL 的 beta）。默认 0：不加 KL 项，也不载参考模型。大于 0 时，TRL 另载一份训练前的模型当参考"
        "（fp32，约 8.2 GiB 显存），每步多过一遍参考模型，steps.jsonl 多一项 kl。接着训时参考模型仍是训练前的权重，不是检查点里的",
    )
    ap.add_argument(
        "--loss-type", choices=["dapo", "grpo"], default="dapo",
        help="损失怎么在 token 之间平均（TRL 的 loss_type）。dapo（默认，也是 TRL 的默认值）：一步里模型写的 token 全放在一起平均，"
        "长的局分量大；grpo：先在每一局里平均，再在局之间平均，每局分量一样",
    )
    args = ap.parse_args(argv)

    if args.sample_only:
        args.seed = 42 if args.seed is None else args.seed
        args.output_dir = args.output_dir or os.path.expanduser("~/ai/artifacts/runs/sample-only")
    else:
        missing = [name for name in TRAINING_REQUIRED if getattr(args, name) is None]
        if missing:
            lines = "\n".join(f"  --{name.replace('_', '-')}  {TRAINING_REQUIRED[name]}" for name in missing)
            raise SystemExit(f"训练配置要显式给出，不设默认值。这次没写的有 {len(missing)} 个：\n{lines}")
        if (args.num_tasks * args.num_generations) % args.micro_batch:
            raise SystemExit(f"一步 {args.num_tasks} 道题 × {args.num_generations} 局 = {args.num_tasks * args.num_generations} 局，不能被 --micro-batch {args.micro_batch} 整除")
        if args.max_episode_tokens < rollout.PER_TURN_MAX_TOKENS:
            raise SystemExit(
                f"--max-episode-tokens {args.max_episode_tokens} 小于每轮上限 {rollout.PER_TURN_MAX_TOKENS}：每一局一开始就记「整局预算用完」、"
                "一个 token 都不写，TRL 读每局最后一个 token 时会报错，要等模型和 vLLM 都载入、采完第一批才报"
            )
        if args.save_steps < 0 or args.warmup_steps < 0 or (args.save_total_limit is not None and args.save_total_limit < 1):
            raise SystemExit("--save-steps、--warmup-steps 不能是负数，--save-total-limit 至少是 1")
        if not args.save_steps and (args.save_only_model is not None or args.save_total_limit is not None):
            raise SystemExit("写了 --save-only-model 或 --save-total-limit，却没写 --save-steps：中途不存检查点，这两个不起作用")
        if args.save_steps and args.save_only_model is None:
            raise SystemExit(
                "存检查点（--save-steps 大于 0）时要写 --save-only-model on 或 off：只存模型约 8.2 GiB 一个，"
                "接着训时优化器要从头攒；带优化器状态约 22.3 GiB 一个"
            )
        if args.lr_scheduler == "constant" and args.warmup_steps:
            raise SystemExit("--lr-scheduler constant 不认预热，写了 --warmup-steps 也不起作用。要预热，用 constant_with_warmup")
        if args.warmup_steps >= args.max_steps:
            raise SystemExit(f"--warmup-steps {args.warmup_steps} 不小于 --max-steps {args.max_steps}：学习率到训完都升不到设定值")
        if not math.isfinite(args.beta) or args.beta < 0:
            raise SystemExit(f"--beta {args.beta} 要是不小于 0 的数。0 是不加 KL 项")
        run_dir = Path(args.output_dir).expanduser()
        if args.resume_from is None:
            used_before = [name for name in ("steps.jsonl", "run_config.json") if (run_dir / name).exists()]
            if used_before == ["run_config.json"] and not list_checkpoints(run_dir):
                # 11-28 第三次审查：记录现在到 trainer.train() 开头、载完检查点、wandb 起来以后才写。只有 run_config.json、
                # 没有 steps.jsonl，是写完记录以后、第 1 步记下之前停了，比如第 1 步采样时爆显存、判分报错；
                # 11-28 以前的代码一开头就写 run_config.json，载模型时停下也会留下它
                raise SystemExit(
                    f"{run_dir} 里有 run_config.json，没有 steps.jsonl，也没有检查点：上次启动在记下第 1 步之前就停了。"
                    f"先看终端里报的错；之后要用原来的命令重跑，先把这个目录改个名挪开，如 mv {run_dir} {run_dir}-failed-1"
                )
            if used_before:
                raise SystemExit(
                    f"{run_dir} 里已经有 {'、'.join(used_before)}，是跑过的训练。换一个 --output-dir，不往旧目录里接着写；"
                    "要从它存的检查点接着训，加 --resume-from"
                )
    return args


def main():
    args = parse_args()

    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig

    task_ids = read_ids(args.tasks_file)[args.skip_tasks :]
    if args.sample_only:
        task_ids = task_ids[: args.num_tasks]
    elif args.limit_tasks:
        task_ids = task_ids[: args.limit_tasks]
    if len(task_ids) < args.num_tasks:
        raise SystemExit(f"清单里跳过 {args.skip_tasks} 道以后只剩 {len(task_ids)} 道题，不够 --num-tasks {args.num_tasks}")
    tasks = tau2_bridge.load_tasks(task_ids)  # 这里过测试集、留出集、隔离题三道护栏
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    batch = args.num_tasks * args.num_generations
    kept = []
    common = dict(
        output_dir=args.output_dir,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_gpu_fraction,
        vllm_max_model_length=VLLM_MAX_MODEL_LEN,
        max_completion_length=args.max_episode_tokens,
        generation_kwargs={"max_tokens": rollout.PER_TURN_MAX_TOKENS},
        temperature=1.0,
        top_p=1.0,
        chat_template_kwargs=rollout.CHAT_KWARGS,
        num_generations=args.num_generations,
        bf16=True,
        seed=args.seed,
        log_completions=False,
    )

    if args.sample_only:
        from trl import GRPOTrainer

        config = GRPOConfig(
            per_device_train_batch_size=batch,
            model_init_kwargs={"dtype": "bfloat16"},
            save_strategy="no",
            report_to="none",
            **common,
        )
        dataset = Dataset.from_list([{"prompt": [{"role": "user", "content": task_id}]} for task_id in task_ids])
        trainer = GRPOTrainer(
            model=MODEL,
            args=config,
            train_dataset=dataset,
            processing_class=tokenizer,
            reward_funcs=reward_from_rollout,
            rollout_func=make_rollout_func(
                tasks, tokenizer, args.max_episode_tokens, kept, args.over_budget or "zero", args.cap_turn or "end"
            ),
        )
        prompts = [[{"role": "user", "content": task_id}] for task_id in task_ids for _ in range(args.num_generations)]
        out = trainer.rollout_func(prompts, trainer)
        n = len(prompts)
        print(f"采了 {n} 局：{args.num_tasks} 道题，每题 {args.num_generations} 局，用时 {out['seconds'][0]} 秒")
        for i in range(n):
            print(
                f"  第 {i} 局  轮数 {out['num_turns'][i]:>3}  提示 {len(out['prompt_ids'][i]):>6}  "
                f"提示之后 {len(out['completion_ids'][i]):>6}  其中模型写的 {sum(out['env_mask'][i]):>5}  "
                f"收尾 {out['ending'][i]:<16} 奖励 {out['reward'][i]}"
            )
        if args.dump:
            path = Path(args.dump).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            print(f"存到 {path}")
        return

    # ---- 训练 ----
    import torch

    run_dir = Path(args.output_dir).expanduser()  # 跑过没有，parse_args 已经查过
    run_dir.mkdir(parents=True, exist_ok=True)
    weights = parse_category_weights(args.category_weights, task_ids)
    schedule = build_schedule(task_ids, weights, args.num_tasks, args.max_steps, args.seed)
    resume = check_resume(args, run_dir, schedule) if args.resume_from else None  # 备题要一两分钟，先查，不对就停
    used = sorted({task_id for step in schedule for task_id in step})
    prompt_lengths = check_context_fits({task_id: tasks[task_id] for task_id in used}, tokenizer, args.max_episode_tokens)
    by_category = {c: sum(category_of(t) == c for step in schedule for t in step) for c in sorted(weights)}
    # 这一次启动的记录，先在内存里备好；启动检查都过了，进了 trainer.train() 才写进输出目录，见 launch_records_callback。
    # 新训练的写成 run_config.json；接着训的，追加进原来那份 run_config.json 的 resumes 里。
    code, code_files = code_state(f"resume-{resume['step']}" if resume else "start")
    launch = {
        "args": vars(args),
        "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "git_commit": git_commit(),
        "code": code,
        "versions": package_versions(),
        "tau2": tau2_source(),
        "data": data_fingerprints(args.tasks_file),
        "env": env_snapshot(),
    }
    if resume is None:
        launch.update(model=MODEL, tasks_in_list=len(task_ids), tasks_scheduled=len(used), scheduled_by_category=by_category)
    print(f"[排题] {args.max_steps} 步 × {args.num_tasks} 道，用到 {len(used)} 道不同的题；各类出现次数 {by_category}")
    if resume:
        print(
            f"[接着训] 从 {Path(resume['from']).name} 接着训（{'带优化器状态' if resume['kind'] == 'full' else '只存了模型，优化器从头攒'}），"
            f"第 {resume['step'] + 1} 步起，到第 {args.max_steps} 步。前 {resume['step']} 步排的题和原来一样。"
        )
        if resume["args_changed"]:
            print(f"[接着训] 这几个参数和原来不一样：{resume['args_changed']}")
            if "save_steps" in resume["args_changed"]:
                print("[接着训] 存盘间隔按这次写的算。开训时 transformers 会警告 save_steps 和检查点里记的对不上，说的就是这个，不用管")
    print(
        f"[学习率] 设定值 {args.learning_rate:g}，调法 {args.lr_scheduler}"
        + (f"，预热 {args.warmup_steps} 步：第 1 步是 0，第 {args.warmup_steps + 1} 步升到设定值" if args.warmup_steps else "，不预热")
    )

    if args.wandb == "off":
        report_to = "none"
    else:
        report_to = "wandb"
        os.environ["WANDB_MODE"] = args.wandb
        os.environ.setdefault("WANDB_PROJECT", "tau2-telecom-grpo")
        os.environ.setdefault("WANDB_DIR", str(run_dir))  # 这台机器的 env.sh 已经设成 ~/ai/artifacts/runs，以它为准
    accumulation = batch // args.micro_batch
    if args.save_steps:
        save_kwargs = dict(
            save_strategy="steps",
            save_steps=args.save_steps,
            save_only_model=args.save_only_model == "on",
            save_total_limit=args.save_total_limit,
        )
    else:
        save_kwargs = dict(save_strategy="no")
    config = GRPOConfig(
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=accumulation,  # 一批局分 accumulation 次过模型，梯度攒齐了更新一次
        steps_per_generation=accumulation,  # 每更新一次参数就重新采一批
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler,  # 不写就是 constant，和 11-27 以前写死的一样
        warmup_steps=args.warmup_steps,
        beta=args.beta,  # 不写是 0：不加 KL 项、不载参考模型。11-27 以前没传，用的是 TRL 的默认值 0
        loss_type=args.loss_type,  # 不写是 dapo。11-27 以前没传，用的是 TRL 的默认值 dapo
        gradient_checkpointing=args.gradient_checkpointing == "on",
        mask_truncated_completions=args.mask_truncated == "on",
        vllm_importance_sampling_correction=args.is_mode != "off",
        vllm_importance_sampling_mode="sequence_mask" if args.is_mode == "off" else args.is_mode,
        shuffle_dataset=False,  # 题的顺序已经在 schedule 里排好了
        logging_steps=1,
        logging_nan_inf_filter=False,  # 出 NaN 时日志如实记 NaN，不换成前几步的平均；出了就停，见 LoggedGRPOTrainer.log
        **save_kwargs,
        report_to=report_to,
        run_name=args.run_name or run_dir.name,
        **common,
    )
    dataset = Dataset.from_list(
        [{"prompt": [{"role": "user", "content": task_id}]} for step in schedule for task_id in step]
    )
    trainer = make_trainer_class()(
        model=MODEL,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        reward_funcs=reward_from_rollout,
        rollout_func=make_rollout_func(tasks, tokenizer, args.max_episode_tokens, kept, args.over_budget, args.cap_turn),
    )
    trainer.kept, trainer.prompt_lengths, trainer.run_dir = kept, prompt_lengths, run_dir
    trainer.trim_padding = args.trim_padding == "on"
    guard_prefix_cache_reset(trainer)  # 每步推完新权重，vLLM 清前缀缓存不成功就停，见函数说明（11-28 联网查后加的）
    # 这个模型带视觉塔，telecom 没有图片，这一块参数不会有梯度。冻结它，优化器就不为它存状态（trl#6617）。
    frozen = 0
    for name, param in trainer.model.named_parameters():
        if ".visual." in name or name.startswith("visual."):
            param.requires_grad_(False)
            frozen += param.numel()
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"[模型] 要训练的参数 {trainable / 1e9:.3f} B，冻结的视觉塔 {frozen / 1e9:.3f} B；权重精度 {next(trainer.model.parameters()).dtype}")
    print(f"[模型] 结束符：TRL 认的 eos_token_ids = {trainer.eos_token_ids}，分词器的 eos = {tokenizer.eos_token_id}，pad = {tokenizer.pad_token_id}")
    for line in memory_and_kl_lines(
        trainer, args.beta, args.vllm_gpu_fraction, torch.cuda.memory_allocated() / GIB,
        torch.cuda.get_device_properties(0).total_memory / GIB, resume is not None,
    ):
        print(line)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    if args.save_steps or args.save_final:  # 11-28 第三次审查：只存最终模型的也查，见 check_disk_for_checkpoints
        launch["disk_check"] = check_disk_for_checkpoints(args, run_dir, total_params, trainable, resume["step"] if resume else 0)
        print(launch["disk_check"])
    # 最终生效的全部训练配置：命令行没写、取 TRL 默认值的那些也在里面，TRL 升版改了默认值也看得出来
    launch["grpo_config"] = trainer.args.to_dict()
    launch["model_facts"] = {
        "trainable_params": trainable,
        "frozen_params": frozen,
        "total_params": total_params,
        "dtype": str(next(trainer.model.parameters()).dtype),
        "eos_token_ids": list(trainer.eos_token_ids),
        "tokenizer_eos": tokenizer.eos_token_id,
        "tokenizer_pad": tokenizer.pad_token_id,
    }
    # 启动检查都过了，模型和 vLLM 也起来了。输出目录里的记录，等 trainer.train() 载完检查点、wandb 也起来以后才写，
    # 见 launch_records_callback（11-28 第三次审查）。这个回调要最后挂
    trainer.add_callback(launch_records_callback(run_dir, schedule, resume, launch, code_files))
    started = time.time()
    trainer.train(resume_from_checkpoint=resume["from"] if resume else None)
    first = resume["step"] + 1 if resume else 1
    print(f"训练完，第 {first}～{args.max_steps} 步，用时 {time.time() - started:.0f} 秒。每一步的记录在 {run_dir / 'steps.jsonl'}")
    if args.save_final:
        trainer.save_model(str(run_dir / "final"))
        print(f"模型存到 {run_dir / 'final'}")


if __name__ == "__main__":
    main()
