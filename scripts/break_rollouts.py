#!/usr/bin/env python
"""给遮罩核对脚本做盲测样本：把一份采样文件里的 3 局各改坏一处，另存一份。

盲测时先别读这个文件的源码：改法就写在下面的函数里，读了就不算盲测。

用法，在仓库根目录：
    python scripts/break_rollouts.py 采样文件.json --out 盲测样本.json 生成盲测样本
    python scripts/break_rollouts.py 采样文件.json --reveal            揭晓：改了哪 3 局、各改在哪

采样文件是 scripts/train_grpo.py --sample-only --dump 存下的那一份。
改哪 3 局、怎么改，由采样文件内容的 sha256 定：同一份文件，每次生成的盲测样本都一样，所以改动位置不用另存，
--reveal 现算。换一份采样文件，盲测样本就换。
要用分词器查 <|im_start|> 的编号，默认读 train_grpo.py 那个模型快照里的 tokenizer.json，别处的用 --tokenizer 指。
读分词器用 tokenizers 库，不用 transformers：无卡模式只有 2 GiB 内存，transformers 会连带载入 torch。

盲测样本里只留七样：TRL 算损失要的四样 prompt_ids、completion_ids、logprobs、env_mask，加 task_id、ending、reward。
外壳自己记的账（每一轮写了几个 token、一共几轮）不留。核对脚本应该只靠那四样加 ending 下结论：
拿外壳记的账去核外壳拼的 token，外壳记错的时候两边会错成一样。
"""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

KEEP = ("prompt_ids", "completion_ids", "logprobs", "env_mask", "task_id", "ending", "reward")
NUM_BROKEN = 3
MODEL = os.path.expanduser(  # 和 train_grpo.py 的 MODEL 同一个
    "~/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"
)


def im_start_id(tokenizer_path):
    """<|im_start|> 的编号，从分词器取，不从采样文件里猜。tokenizer_path 是 tokenizer.json，或它所在的目录。"""
    from tokenizers import Tokenizer  # 只在这里用到；约 0.15 GiB，不到 1 秒

    path = Path(tokenizer_path).expanduser()
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.is_file():
        raise SystemExit(f"找不到分词器 {path}，用 --tokenizer 指给我")
    token_id = Tokenizer.from_file(str(path)).token_to_id("<|im_start|>")
    if token_id is None:
        raise SystemExit(f"{path} 里没有 <|im_start|>，这不是 Qwen 的分词器")
    return token_id


def runs_of(mask):
    """把遮罩切成一段一段：[(值, 起, 止)]，含起不含止。"""
    out, start = [], 0
    for k in range(1, len(mask) + 1):
        if k == len(mask) or mask[k] != mask[start]:
            out.append((mask[start], start, k))
            start = k
    return out


def fake_logprobs(rng, logprobs, mask, n):
    """造 n 个像模像样的 log 概率：从这一局模型自己写的 token 里随机抄，只抄小于 0 的。

    vLLM 给出 NaN 时 TRL 换成 None，存进文件是 null，抄的时候跳过它，不拿 None 比大小。
    """
    pool = [lp for lp, m in zip(logprobs, mask) if m == 1 and lp is not None and lp < 0]
    if not pool:  # 这一局模型写的 token 没有一个小于 0，几乎不会出现；退到一个固定的负数
        pool = [-1.0]
    return [rng.choice(pool) for _ in range(n)]


# 四种改法。每个函数只改一局里的一处，返回 (起, 止, 给人看的说明)；位置从 0 数，含起不含止。
# site 是这一局里可以下手的段，由 sites() 给出。


def drop_stop_token(ep, site, rng, im_start):
    value, a, b = site
    ep["env_mask"][b - 1] = 0
    ep["logprobs"][b - 1] = 0.0
    return b - 1, b, "模型这一轮写的最后一个 token，也就是结束符，被遮成了 0，采样时的 log 概率也清成了 0.0。" \
        "后果：这一轮「写到这里就停」不进损失。"


def train_turn_marker(ep, site, rng, im_start):
    value, a, b = site
    marks = [k for k in range(a, b) if ep["completion_ids"][k] == im_start]
    if not marks:
        raise SystemExit(f"这一段工具返回里没有 <|im_start|>（编号 {im_start}）：分词器和采样文件对不上？")
    p = marks[-1]
    fake = fake_logprobs(rng, ep["logprobs"], ep["env_mask"], b - p)
    ep["env_mask"][p:b] = [1] * (b - p)
    ep["logprobs"][p:b] = fake
    return p, b, "工具返回后面那段「轮到模型写」的开头标记，被标成了 1，还填上了像模像样的 log 概率。" \
        "后果：模板里固定的字被当成模型写的去训。"


def train_tool_return(ep, site, rng, im_start):
    value, a, b = site
    fake = fake_logprobs(rng, ep["logprobs"], ep["env_mask"], b - a)
    ep["env_mask"][a:b] = [1] * (b - a)
    ep["logprobs"][a:b] = fake
    return a, b, "一整段工具返回连同前后的模板标记被标成了 1，还填上了像模像样的 log 概率。" \
        "后果：环境给的字被当成模型写的去训。"


def mask_model_turn(ep, site, rng, im_start):
    value, a, b = site
    ep["env_mask"][a:b] = [0] * (b - a)
    ep["logprobs"][a:b] = [0.0] * (b - a)
    return a, b, "模型写的一整轮被遮成了 0，采样时的 log 概率也清成了 0.0。后果：这一轮不进损失。"


KINDS = (  # (名字, 函数, 对哪种段下手：1 是模型写的，0 是工具返回)
    ("结束符被遮掉", drop_stop_token, 1),
    ("轮次标记被标成模型写的", train_turn_marker, 0),
    ("工具返回被标成模型写的", train_tool_return, 0),
    ("模型写的一轮被遮掉", mask_model_turn, 1),
)
# 每份盲测样本都出这两种，另两种里随机抽一种。
ALWAYS = ("工具返回被标成模型写的", "模型写的一轮被遮掉")


def sites(mask, value):
    """可以下手的段：不要第一段和最后两段，免得改出来的样子和正常的收尾分不清。"""
    runs = runs_of(mask)
    return [r for r in runs[1:-2] if r[0] == value]


def break_it(data, seed, im_start):
    """改坏 data（原地改），返回改动清单：[(第几局, 改法名, 起, 止, 说明)]。im_start 是 <|im_start|> 的编号。

    3 处改法：ALWAYS 那两种必出，另两种里随机抽一种；哪一局挨哪一种也随机。随机全由 seed 定。
    """
    rng = random.Random(seed)
    n = len(data["completion_ids"])
    ok = [i for i in range(n) if len(sites(data["env_mask"][i], 1)) >= 2 and len(sites(data["env_mask"][i], 0)) >= 2]
    if len(ok) < NUM_BROKEN:
        raise SystemExit(f"够长的局只有 {len(ok)} 局，做不出改 {NUM_BROKEN} 处的盲测样本：至少要 {NUM_BROKEN} 局各走满 4 轮")
    picked = sorted(rng.sample(ok, NUM_BROKEN))
    kinds = [k for k in KINDS if k[0] in ALWAYS]
    kinds += rng.sample([k for k in KINDS if k[0] not in ALWAYS], NUM_BROKEN - len(kinds))
    rng.shuffle(kinds)
    answer = []
    for i, (name, fn, value) in zip(picked, kinds):
        ep = {key: data[key][i] for key in ("completion_ids", "logprobs", "env_mask")}
        a, b, note = fn(ep, rng.choice(sites(ep["env_mask"], value)), rng, im_start)
        answer.append((i, name, a, b, note))
    return answer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rollouts", help="train_grpo.py --dump 存下的采样文件")
    ap.add_argument("--out", help="盲测样本存到哪")
    ap.add_argument("--reveal", action="store_true", help="揭晓改了哪几处")
    ap.add_argument("--tokenizer", default=os.path.join(MODEL, "tokenizer.json"), help="tokenizer.json 或它所在的目录，默认用 train_grpo.py 那个模型快照里的")
    args = ap.parse_args()
    if bool(args.out) == args.reveal:
        raise SystemExit("--out 和 --reveal 二选一")
    src = Path(args.rollouts).expanduser()
    raw = src.read_bytes()
    data = json.loads(raw)
    missing = [key for key in KEEP if key not in data]
    if missing:
        raise SystemExit(f"这不是 train_grpo.py --dump 存的采样文件，缺 {missing}；盲测样本不能再拿来做盲测样本")
    if "turn_lengths" not in data:
        raise SystemExit("这份文件里没有外壳记的账，像是一份盲测样本；盲测样本不能再拿来做盲测样本")
    data = {key: data[key] for key in KEEP}
    answer = break_it(data, int(hashlib.sha256(raw).hexdigest()[:16], 16), im_start_id(args.tokenizer))
    if args.reveal:
        print(f"采样文件 {src}（sha256 开头 {hashlib.sha256(raw).hexdigest()[:12]}）生成的盲测样本，改了这 {NUM_BROKEN} 处：")
        for i, name, a, b, note in answer:
            where = f"第 {a} 个位置（从 0 数），1 个 token" if b - a == 1 else f"第 {a}～{b - 1} 个位置（从 0 数），共 {b - a} 个 token"
            print(f"  第 {i} 局，completion_ids 的{where}：{name}")
            print(f"      {note}")
        return
    out = Path(args.out).expanduser()
    if out.resolve() == src.resolve():
        raise SystemExit("盲测样本不能盖掉采样文件，换个名字")
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"{len(data['completion_ids'])} 局里有 {NUM_BROKEN} 局各改坏了一处，存到 {out}")
    print("改了哪几局、怎么改的，不在这里说。遮罩核对脚本对这份文件应该报出 3 局、每局 1 处；")
    print(f"报完再揭晓：python scripts/break_rollouts.py {args.rollouts} --reveal")


if __name__ == "__main__":
    main()
