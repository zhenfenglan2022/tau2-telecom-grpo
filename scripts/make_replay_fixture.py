#!/usr/bin/env python
"""从基线评测的结果里抽一批录下来的局，存成环境核心的重放测试用的夹具。

夹具是测试要用的一份固定数据。这里存的是 tau2 自己跑评测时录下的东西：模型每一轮写了哪些调用、
tau2 的环境返回了什么、这一局怎么结束、得几分。tests/test_env_core.py 把同样的调用喂给
scripts/env_core.py，核对工具返回、结束原因和奖励是不是和录下的一样。期望值都出自 tau2 的评测结果，
不出自任何人写的环境核心。

抽哪些局（规则固定，不看结果挑）：
  1. 每份结果里的题号排好序，每 8 道取 1 道（第 1、9、17……道），取到的题 8 局全要；
  2. 再加上所有「有一轮写了不止一个调用」的局。这种局少，只靠第 1 条可能一局都抽不到。
  只抽结束原因是 agent_stop 的局：基础设施故障的局 tau2 没存轨迹，没法重放。
  为什么不每道题都抽：测试里每道题要让 tau2 备一次环境，约 2 秒；题少一些，测试跑得快。
  两份结果都只含训练池的题（E02 是官方 train 的 74 道，E04 是训练池里补摸的 90 道），没有测试集和留出集。
  脚本仍会对着 data/splits/test.txt、holdout.txt 查一遍，查到就停。

每一轮存的调用取自 vLLM 原样返回的回复（消息的 raw_data），不取 tau2 改写过的 tool_calls：
收尾那一轮 tau2 会把消息改写成 ###STOP###、把调用清空，原样返回里才看得到模型写的是 done 还是别的。

用法（在项目仓根目录，只用 CPU）：
    python scripts/make_replay_fixture.py \
        --run E02=~/ai/artifacts/runs/probe-train74-base-n8 \
        --run E04=~/ai/artifacts/runs/probe-pool90-base-n8 \
        --out tests/fixtures/replay_episodes.json.gz
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from load_results import classify_ending, raw_choice, results_path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_SPLITS = ("test.txt", "holdout.txt")
EVERY = 8  # 每 8 道题取 1 道


def read_ids(path):
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return {line for line in lines if line and not line.startswith("#")}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def episode_turns(sim):
    """把一局的消息拆成一轮一轮：模型写的调用，和紧跟着的工具返回。"""
    turns = []
    for msg in sim["messages"]:
        if msg["role"] == "assistant":
            choice = raw_choice(msg)
            raw_calls = (choice.get("message") or {}).get("tool_calls") or []
            calls = [
                {"id": c["id"], "name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}
                for c in raw_calls
            ]
            turns.append({"calls": calls, "finish_reason": choice.get("finish_reason"), "results": []})
        elif msg["role"] == "tool":
            turns[-1]["results"].append({"id": msg["id"], "content": msg["content"], "error": bool(msg["error"])})
        else:
            raise SystemExit(f"没见过的消息角色：{msg['role']}")
    return turns


def pick(sims):
    task_ids = sorted({sim["task_id"] for sim in sims})
    every_eighth = set(task_ids[::EVERY])
    picked = []
    for sim in sims:
        if sim.get("termination_reason") != "agent_stop":
            continue
        turns = episode_turns(sim)
        multi = any(len(t["calls"]) > 1 for t in turns)
        if sim["task_id"] in every_eighth or multi:
            picked.append((sim, turns, multi))
    return picked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="名字=结果目录", help="可以写多次")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    forbidden = set()
    for name in FORBIDDEN_SPLITS:
        forbidden |= read_ids(ROOT / "data" / "splits" / name)

    sources, episodes = {}, []
    for item in args.run:
        label, _, run_dir = item.partition("=")
        path = results_path(run_dir)
        data = json.load(open(path, encoding="utf-8"))
        sources[label] = {
            "results_sha256": sha256_of(path),
            "num_simulations": len(data["simulations"]),
            "max_steps": data["info"]["max_steps"],
            "max_errors": data["info"]["max_errors"],
        }
        for sim, turns, multi in pick(data["simulations"]):
            if sim["task_id"] in forbidden:
                raise SystemExit(f"{label} 里有测试集或留出集的题，停：{sim['task_id']}")
            reward_info = sim.get("reward_info") or {}
            episodes.append(
                {
                    "run": label,
                    "task_id": sim["task_id"],
                    "trial": sim["trial"],
                    "turns": turns,
                    "ending": classify_ending(sim),
                    "termination_reason": sim["termination_reason"],
                    "reward": reward_info.get("reward"),
                    "reward_basis": reward_info.get("reward_basis"),
                    "has_multi_call_turn": multi,
                }
            )

    fixture = {
        "note": "由 scripts/make_replay_fixture.py 生成，不手改。抽法见该脚本开头。",
        "sources": sources,
        "episodes": episodes,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(fixture, ensure_ascii=False, sort_keys=True).encode("utf-8")
    with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:  # mtime=0：同样的内容，文件逐字节相同
        f.write(blob)

    n_turns = sum(len(e["turns"]) for e in episodes)
    n_err = sum(r["error"] for e in episodes for t in e["turns"] for r in t["results"])
    print(f"写出 {out}：{len(episodes)} 局，{n_turns} 轮，压缩后 {out.stat().st_size / 1024:.0f} KB")
    print("各份结果抽到的局数：", dict(Counter(e["run"] for e in episodes)))
    print("收尾方式：", dict(Counter(e["ending"] for e in episodes)))
    print("奖励：", dict(Counter(e["reward"] for e in episodes)))
    print("奖励依据：", dict(Counter(json.dumps(e["reward_basis"]) for e in episodes)))
    print("有一轮写了多个调用的局：", sum(e["has_multi_call_turn"] for e in episodes))
    print("工具报错的条数：", n_err, "；有报错的局：", sum(any(r["error"] for t in e["turns"] for r in t["results"]) for e in episodes))
    print("一局最多几轮：", max(len(e["turns"]) for e in episodes))
    print("涉及几道题：", len({e["task_id"] for e in episodes}))


if __name__ == "__main__":
    main()
