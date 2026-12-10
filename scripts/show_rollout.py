#!/usr/bin/env python
"""把训练时存下的采样存档读成人能看的样子。不用显卡；只要分词器，不载 transformers。
    python scripts/show_rollout.py 存档                     # 一局一行：序号、奖励、收尾、轮数、写了几个 token、题号
    python scripts/show_rollout.py 存档 --ending max_steps  # 只列这种收尾的局
    python scripts/show_rollout.py 存档 --index 13          # 第 13 局逐段打印
    python scripts/show_rollout.py 存档 --index 13 --prompt # 先把开局提示的最后一段也打出来
存档是 train_grpo.py 每一步存的 rollouts/step-00NN.json.gz，也可以是没压缩的 .json。

存档里没有文字，只有 token 编号。一局拆成两段：
    prompt_ids      开局的提示，系统提示、工具说明和第一条用户消息
    completion_ids  之后的全部：模型写的，加上外壳替环境接上的工具返回
env_mask 和 completion_ids 一样长：1 是模型写的 token，0 是外壳接上的（rollout.py 第 232、252、258 行）。
这个脚本按 env_mask 把 completion_ids 切成一段一段，模型的段标「模型 第 k 轮」，外壳接上的段标「环境」，
各自用分词器解码。解码不跳过特殊符，所以 <|im_end|>、<|im_start|> 都照原样印出来。
「第 k 轮」按 env_mask 从 0 变 1 的次数数；存档里的 num_turns 是外壳记的轮数，两个对不上会提醒。
"""

import argparse
import gzip
import json
import os
import signal
import sys

signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # 接 head、less 时提前关管道，直接退出，不印 BrokenPipeError

MODEL = os.path.expanduser(  # 和 train_grpo.py 的 MODEL 同一个
    "~/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"
)


def load_archive(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    n = len(d.get("task_id") or [])
    for key in ("completion_ids", "env_mask", "reward", "ending", "num_turns"):
        if len(d.get(key) or []) != n:
            sys.exit(f"停下：{path} 里 {key} 有 {len(d.get(key) or [])} 项，题号有 {n} 项，对不上")
    return d, n


def segments(ids, mask):
    """按 env_mask 切段，返回 [(是不是模型写的, 这一段的 token 编号), ...]。"""
    if len(ids) != len(mask):
        sys.exit(f"停下：completion_ids {len(ids)} 个，env_mask {len(mask)} 个，对不上")
    out = []
    for tok, m in zip(ids, mask):
        if out and out[-1][0] == bool(m):
            out[-1][1].append(tok)
        else:
            out.append((bool(m), [tok]))
    return out


def clip(text, width):
    if width and len(text) > width:
        return text[:width] + f"……（共 {len(text)} 字，--width 0 不截）"
    return text


def main():
    p = argparse.ArgumentParser(description="读训练的采样存档")
    p.add_argument("archive", help="rollouts/step-00NN.json.gz")
    p.add_argument("--index", type=int, help="逐段打印第几局，从 0 数")
    p.add_argument("--ending", help="列表里只列这种收尾的局，名字照存档里的 ending，如 max_steps、budget、text")
    p.add_argument("--prompt", action="store_true", help="和 --index 一起用：先打印开局提示的最后一段")
    p.add_argument("--width", type=int, default=600, help="每段最多显示多少字，0 表示不截")
    p.add_argument("--tokenizer", default=os.path.join(MODEL, "tokenizer.json"), help="tokenizer.json 的路径")
    args = p.parse_args()

    d, n = load_archive(args.archive)
    if args.index is None:
        print(f"{args.archive}：{n} 局")
        print("序号  奖励  收尾             轮数  写的 token  题号")
        for i in range(n):
            if args.ending and d["ending"][i] != args.ending:
                continue
            wrote = sum(d["env_mask"][i])
            print(f"{i:>4}  {d['reward'][i]:>4}  {str(d['ending'][i]):<15}  {d['num_turns'][i]:>4}  {wrote:>9}  {d['task_id'][i]}")
        return
    if not 0 <= args.index < n:
        sys.exit(f"停下：--index 要在 0 到 {n - 1} 之间")

    try:
        from tokenizers import Tokenizer
    except ImportError:
        sys.exit("找不到 tokenizers。先 source ~/ai/setup/activate.sh tau2")
    path = args.tokenizer
    if os.path.isdir(path):
        path = os.path.join(path, "tokenizer.json")
    tok = Tokenizer.from_file(path)
    decode = lambda ids: tok.decode(ids, skip_special_tokens=False)  # noqa: E731

    i = args.index
    print(f"第 {i} 局：{d['task_id'][i]}")
    print(f"奖励 {d['reward'][i]}，收尾 {d['ending'][i]}，外壳记的轮数 {d['num_turns'][i]}")
    if args.prompt:
        text = decode(d["prompt_ids"][i])
        tail = text[-args.width:] if args.width else text
        print(f"\n[开局提示，共 {len(d['prompt_ids'][i])} 个 token，下面是最后一段]\n{tail}")
    k = 0
    for is_model, ids in segments(d["completion_ids"][i], d["env_mask"][i]):
        if is_model:
            k += 1
            print(f"\n[模型 第 {k} 轮，{len(ids)} 个 token]")
        else:
            print(f"\n[环境，{len(ids)} 个 token]")
        print(clip(decode(ids), args.width))
    if k != d["num_turns"][i]:
        print(f"\n提醒：按 env_mask 数出 {k} 轮，外壳记的是 {d['num_turns'][i]} 轮。")


if __name__ == "__main__":
    main()
