#!/usr/bin/env python
"""环境自检：版本、GPU、bf16 矩阵乘、训练侧前向加反向。

用法（在项目根目录、tau2 环境里）：
    python scripts/check_env.py 2>&1 | tee logs/check_env.txt

无卡模式也能跑：第 1 段照常；第 2 段报没有 GPU；第 3 段跳过；
第 4 段只看内核选择，不加载模型。
"""

import argparse
import importlib.metadata as md
import json
import logging
import os
import platform
import subprocess
import time

import torch

DEFAULT_MODEL_DIR = os.path.expanduser(
    "~/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"
)

# 第 0 步定下的版本。tau2 不按版本号核对，核对的是本地克隆的 commit。
EXPECTED = {
    "torch": "2.13.0",
    "vllm": "0.32.0",
    "trl": "1.17.1",
    "transformers": "5.19.0",
    "flash-linear-attention": "0.6.0",
}
TAU2_COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"

GIB = 1024**3


def header(n, title):
    print(f"\n===== {n}. {title} =====")


# ---------- 1. 版本 ----------


def tau2_source():
    """tau2 是从本地克隆以可编辑方式装的：读出克隆目录，再查它的 commit。"""
    try:
        dist = md.distribution("tau2")
    except md.PackageNotFoundError:
        return None, None, None
    info = json.loads(dist.read_text("direct_url.json") or "{}")
    path = info.get("url", "").removeprefix("file://")
    if not path:
        return dist.version, None, None
    out = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True)
    return dist.version, path, out.stdout.strip()


def check_versions():
    header(1, "版本")
    print(f"{'python':24}{platform.python_version()}")
    for name, want in EXPECTED.items():
        try:
            got = md.version(name)
        except md.PackageNotFoundError:
            got = "未安装"
        mark = "✅" if got == want else f"❌ 应为 {want}"
        print(f"{name:24}{got:12}{mark}")
    print(f"{'torch.version.cuda':24}{torch.version.cuda}")
    print(f"{'openai':24}{md.version('openai')}")

    version, path, commit = tau2_source()
    if version is None:
        print(f"{'tau2':24}未安装  ❌")
    else:
        mark = "✅" if commit == TAU2_COMMIT else f"❌ 应为 {TAU2_COMMIT[:8]}"
        print(f"{'tau2':24}{version:12}{mark}  克隆在 {path}，commit {str(commit)[:8]}")


# ---------- 2. GPU ----------


def check_gpu():
    header(2, "GPU")
    if not torch.cuda.is_available():
        print("没有可用的 GPU。无卡模式就是这样，有卡开机后再跑一遍。")
        return False
    props = torch.cuda.get_device_properties(0)
    print(f"型号        {props.name}")
    print(f"计算能力    {torch.cuda.get_device_capability(0)}")
    print(f"总显存      {props.total_memory / GIB:.1f} GiB")
    return True


# ---------- 3. bf16 矩阵乘 ----------


def check_matmul(n=8192, warmup=3, iters=20):
    header(3, f"bf16 矩阵乘（{n}×{n}）")
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(n, n, device="cuda", dtype=torch.bfloat16)

    # 热身：头几次调用要挑矩阵乘的算法、备好工作区，比稳定后慢，不计入。
    for _ in range(warmup):
        torch.matmul(a, b, out=c)
    torch.cuda.synchronize()

    # GPU 异步执行：Python 发完命令就往下走，所以用 CUDA 事件在 GPU 上打点计时。
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        torch.matmul(a, b, out=c)
    end.record()
    torch.cuda.synchronize()
    seconds = start.elapsed_time(end) / 1000  # elapsed_time 的单位是毫秒

    # 结果有 n² 个元素，每个要做 n 次乘法加 n 次加法，一次矩阵乘共 2n³ 次浮点运算。
    flops = 2 * n**3 * iters
    print(f"热身 {warmup} 次，计时 {iters} 次，共 {seconds * 1000:.1f} ms")
    print(f"约 {flops / seconds / 1e12:.0f} TFLOPS")

    del a, b, c
    torch.cuda.empty_cache()


# ---------- 4. 训练侧前向加反向 ----------

# transformers 5.19 给 Qwen3.5 的线性注意力层留了四个可替换的函数。
# import 模型文件时，它逐个试着导入快内核所在的包；导不进来，就退回 PyTorch 参考写法。
# 每项：模型文件里的函数名、快内核所在的包、训练时用不用、说明。
KERNEL_FUNCS = [
    ("torch_chunk_gated_delta_rule", "fla", True, "线性注意力的主体计算，必须走 fla"),
    ("causal_conv1d_fn", "causal_conv1d", True, "核长 4 的短卷积；没装 causal-conv1d，走 PyTorch 卷积，预期如此"),
    ("torch_recurrent_gated_delta_rule", "fla", False, "逐个 token 解码时用"),
    ("causal_conv1d_update", "causal_conv1d", False, "逐个 token 解码时用"),
]


def bound_implementation(fn):
    """读出 import 时为 fn 选定的实现。

    装饰器 use_kernel_func_from_hub_with_fallback 把选中的函数存在闭包变量 implementation 里，
    这里直接取出来。transformers 改了写法就读不出，返回 None。
    """
    code = getattr(fn, "__code__", None)
    if code is None or not fn.__closure__ or "implementation" not in code.co_freevars:
        return None
    return fn.__closure__[code.co_freevars.index("implementation")].cell_contents


def check_kernels():
    from transformers.models.qwen3_5 import modeling_qwen3_5

    print("内核选择（import 模型文件时定下）：")
    main_ok = False
    for name, package, in_training, note in KERNEL_FUNCS:
        impl = bound_implementation(getattr(modeling_qwen3_5, name))
        if impl is None:
            where = "读不出"
        elif impl.__module__.startswith("transformers."):
            where = "PyTorch 参考写法"
        else:
            where = impl.__module__
        if name == "torch_chunk_gated_delta_rule":
            main_ok = where.startswith("fla.")
        stage = "训练用" if in_training else "训练不用"
        print(f"  {name}  →  {where}")
        print(f"      {stage}。{note}")
    if main_ok:
        print("线性注意力主体走 fla ✅")
    else:
        print("❌ 线性注意力主体没走 fla。先查 `python -c 'import fla'` 报什么错。")
    return main_ok


class FallbackWarnings(logging.Handler):
    """收集 transformers 打出的 falling back 警告。

    这类警告在函数第一次被调用时才打，所以要在前向之前挂上。
    """

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        message = record.getMessage()
        if "falling back" in message:
            self.messages.append(message)


def check_train_step(model_dir, seq_len, rounds):
    from transformers import Qwen3_5ForConditionalGeneration

    t0 = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,  # transformers 5 的写法；旧教程里的 torch_dtype 已改名
        device_map="cuda",
        local_files_only=True,  # 只读本地快照，不联网
    )
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型类      {type(model).__name__}")
    print(f"参数量      {n_params / 1e9:.2f} B（含视觉塔）")
    print(f"加载用时    {time.perf_counter() - t0:.1f} s")
    print(f"权重占显存  {torch.cuda.memory_allocated() / GIB:.1f} GiB")

    # 随机 token 只取 [1000, 100000)：避开开头的特殊标记，也避开词表末尾的图像、视频占位符。
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(1000, 100_000, (1, seq_len), generator=generator).to("cuda")
    print(f"输入        随机 token，长 {seq_len}，以自己为标签")

    collector = FallbackWarnings()
    library_logger = logging.getLogger("transformers")
    library_logger.addHandler(collector)
    try:
        for r in range(1, rounds + 1):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            # labels 传输入本身：模型内部会错开一位，用前 i 个 token 预测第 i+1 个。
            out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
            out.loss.backward()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t
            peak = torch.cuda.max_memory_allocated() / GIB
            note = "（含内核现场编译）" if r == 1 else ""
            print(f"第 {r} 轮      loss {out.loss.item():.3f}   用时 {seconds:.2f} s{note}   显存峰值 {peak:.1f} GiB")
    finally:
        library_logger.removeHandler(collector)

    if not collector.messages:
        print("没有 falling back 警告")
    for message in collector.messages:
        func = message.split("`")[1]
        verdict = "预期之内" if func.startswith("causal_conv1d") else "❌ 要查"
        print(f"falling back：{func}  {verdict}")


def main():
    parser = argparse.ArgumentParser(description="环境自检")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    check_versions()
    has_gpu = check_gpu()
    if has_gpu:
        check_matmul()
    else:
        header(3, "bf16 矩阵乘")
        print("跳过：没有 GPU")

    header(4, "训练侧前向加反向")
    check_kernels()
    if has_gpu:
        check_train_step(args.model_dir, args.seq_len, args.rounds)
    else:
        print("跳过前向加反向：没有 GPU")


if __name__ == "__main__":
    main()
