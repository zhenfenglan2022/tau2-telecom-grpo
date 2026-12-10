"""学习率、温度、top_p、每轮上限，从命令行一层一层交到 vLLM 采样，中间没被换掉。只用 CPU，不载模型，不导入 vLLM。

在仓库根目录跑，用装了 tau2 的环境（先 source ~/ai/setup/activate.sh tau2）：
    python -m pytest tests/test_train_sampling.py -q

分三组：
    一 main() 交给 GRPOConfig 的    学习率照 --learning-rate；温度 1.0、top_p 1.0、每轮最多 1,024 个 token、非思考模式。
                                    训练和只采样两条路都核。
    二 我们的 rollout 交给 TRL 的    make_rollout_func 里的 generate 只交上文，不另给温度、top_p、每轮上限。
    三 装着的 TRL 往下交的          GRPOTrainer 把 GRPOConfig 的温度、top_p、generation_kwargs 交给 VLLMGeneration；
                                    VLLMGeneration 在同置（colocate）模式下用它们造 SamplingParams，
                                    generation_kwargs 里的 max_tokens 盖掉 max_completion_length。
                                    这一组读 TRL 1.17.1 的源码文本，不导入：无卡模式下导入 vLLM 会因内存不够被杀掉。
                                    TRL 换了版本，第一条先停下，要人重核这一组。
期望值从哪来：温度、top_p、每轮上限、非思考模式是评测协议（11-18 定），训练采样照它；学习率是命令行写的那个数。
学习率从 GRPOConfig 到优化器那一层，test_train_path.py 第九组的小模型训练核过：steps.jsonl 记的学习率等于设的值。
"""

import importlib.metadata
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 只用 CPU，和 test_train_path.py 一样

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

import train_grpo  # noqa: E402

PROTOCOL = {
    "temperature": 1.0,
    "top_p": 1.0,
    "generation_kwargs": {"max_tokens": 1024},
    "chat_template_kwargs": {"enable_thinking": False},
}
TASKS = ["[a]a1", "[a]a2", "[a]a3", "[a]a4", "[b]b1", "[b]b2"]  # 和 test_train_path.py 的 SIX 一样：a 类 4 道，b 类 2 道


# ======== 一、main() 交给 GRPOConfig 的 ========
# 在 GRPOConfig 那一下截住；题包、分词器、启动检查换成假的。做法照 test_train_path.py 的 test_main_hands_new_flags_to_grpo_config。


class Stop(Exception):
    pass


def capture_config(monkeypatch, tmp_path):
    import transformers
    import trl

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
    tasks_file.write_text("\n".join(TASKS) + "\n")
    return got, tasks_file


def train_argv(run_dir, tasks_file, learning_rate):
    return [
        "--tasks-file", str(tasks_file), "--num-tasks", "2", "--num-generations", "2",
        "--max-episode-tokens", "16384", "--category-weights", "a=1,b=1", "--over-budget", "zero",
        "--cap-turn", "end", "--mask-truncated", "on", "--is-mode", "sequence_mask",
        "--gradient-checkpointing", "on", "--micro-batch", "2", "--learning-rate", learning_rate,
        "--max-steps", "10", "--seed", "42", "--wandb", "off", "--output-dir", str(run_dir),
    ]


@pytest.mark.parametrize("learning_rate", ["1e-6", "3e-6"])
def test_main_training_hands_learning_rate_and_sampling_to_grpo_config(tmp_path, monkeypatch, learning_rate):
    # 两个学习率都试：要是写死了其中一个，另一个就对不上
    got, tasks_file = capture_config(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_grpo.py", *train_argv(tmp_path / "run", tasks_file, learning_rate)])
    with pytest.raises(Stop):
        train_grpo.main()
    assert got["learning_rate"] == float(learning_rate), "学习率照 --learning-rate 原样交过去"
    assert {k: got.get(k) for k in PROTOCOL} == PROTOCOL, "训练时的采样照评测协议"


def test_main_sample_only_uses_the_same_sampling(tmp_path, monkeypatch):
    got, tasks_file = capture_config(monkeypatch, tmp_path)
    argv = [
        "--sample-only", "--tasks-file", str(tasks_file), "--num-tasks", "2", "--num-generations", "4",
        "--max-episode-tokens", "16384", "--output-dir", str(tmp_path / "sample"),
    ]
    monkeypatch.setattr(sys, "argv", ["train_grpo.py", *argv])
    with pytest.raises(Stop):
        train_grpo.main()
    assert {k: got.get(k) for k in PROTOCOL} == PROTOCOL, "只采样时的采样也照评测协议"


# ======== 二、我们的 rollout 交给 TRL 的 ========
# rollout_func 里的 generate 调 trainer.vllm_generation.generate。只交上文，温度、top_p、每轮上限都用 TRL 那边设好的。


def test_rollout_generate_passes_no_sampling_overrides(monkeypatch):
    calls = []

    class FakeGeneration:
        def generate(self, **kwargs):
            calls.append(kwargs)
            n = len(kwargs["prompts"])
            return None, [[1, 2]] * n, [[[-0.1], [-0.2]]] * n, None, None

    def fake_collect(kits, tokenizer, generate, max_episode_tokens, **kwargs):
        assert generate([[5, 6, 7]]) == [([1, 2], [-0.1, -0.2])], "每个 token 取 vLLM 给的那一个 log 概率"
        return {"reward": [0.0] * len(kits)}

    monkeypatch.setattr(train_grpo.rollout, "collect", fake_collect)
    monkeypatch.setattr(train_grpo.tau2_bridge, "task_kit", lambda task: task)
    trainer = types.SimpleNamespace(vllm_generation=FakeGeneration(), eos_token_ids=[0])
    rollout_func = train_grpo.make_rollout_func({"[a]a1": "[a]a1"}, None, 16384, None)
    rollout_func([[{"role": "user", "content": "[a]a1"}]], trainer)
    assert calls == [{"prompts": [[5, 6, 7]], "images": None, "num_generations": 1}], "只交上文，不另给采样参数"


# ======== 三、装着的 TRL 往下交的 ========
# 读源码文本，不导入。每一条找的都是 TRL 1.17.1 里原样有的一行。


def trl_source(relpath):
    spec = importlib.util.find_spec("trl")  # 只找位置，不执行 trl 的代码
    return (Path(spec.origin).parent / relpath).read_text(encoding="utf-8")


def call_block(src, opener):
    """从 opener（以左括号结尾）起，取到和它配对的右括号为止。"""
    start = src.index(opener)
    depth = 0
    for j in range(start + len(opener) - 1, len(src)):
        if src[j] == "(":
            depth += 1
        elif src[j] == ")":
            depth -= 1
            if depth == 0:
                return src[start : j + 1]
    raise AssertionError(f"{opener} 没有配对的右括号")


def test_trl_version_is_the_one_checked():
    assert importlib.metadata.version("trl") == "1.17.1", "第三组照 TRL 1.17.1 的源码核过；换了版本，先重核这一组，再改这一行"


def test_grpo_trainer_hands_config_sampling_to_vllm_generation():
    src = trl_source("trainer/grpo_trainer.py")
    for line in ("self.temperature = args.temperature", "self.top_p = args.top_p"):
        assert line in src, f"grpo_trainer.py 里找不到「{line}」"
    block = call_block(src, "self.vllm_generation = VLLMGeneration(")
    for kwarg in ("temperature=self.temperature,", "top_p=self.top_p,", "generation_kwargs=args.generation_kwargs,"):
        assert kwarg in block, f"VLLMGeneration(...) 里找不到「{kwarg}」"


def test_vllm_generation_builds_sampling_params_from_them():
    src = trl_source("generation/vllm_generation.py")
    for line in ("self.temperature = temperature", "self.top_p = top_p", "self.generation_kwargs.update(generation_kwargs or {})"):
        assert line in src, f"vllm_generation.py 的 __init__ 里找不到「{line}」"
    generate = src[src.index("    def generate(") :]
    for line in ("temperature = self.temperature", "top_p = self.top_p"):
        assert line in generate, f"generate 开头找不到「{line}」"
    colocate = generate[generate.index('elif self.mode == "colocate":') :]
    want = ['"temperature": temperature,', '"top_p": top_p,', '"max_tokens": max_completion_length,',
            "generation_kwargs.update(self.generation_kwargs)", "SamplingParams(**generation_kwargs)"]
    at = [colocate.find(line) for line in want]
    assert min(at) >= 0, f"同置模式那一段缺：{[w for w, i in zip(want, at) if i < 0]}"
    assert at[2] < at[3] < at[4], "先写 max_tokens，再用 generation_kwargs 盖，最后造 SamplingParams：每轮上限才是 1,024"
