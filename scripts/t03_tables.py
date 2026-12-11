"""重算 README 里 v2.0 新增的全部表：修奖励、同预算 RFT 对照、写前护栏、反事实盲集、T03-Data、BFCL、训练与审计。
数据只用 results/ 下的逐局文件和 data/ 下冻结的题单，不用显卡。要 NumPy（重抽用它的 PCG64）。

    python scripts/t03_tables.py            # 打印全部表
    python scripts/t03_tables.py --json     # 同样的数，JSON 输出

口径（逐局文件 results/t03/episodes.tsv 的列）：
    O    tau2 官方判分
    R3   O=1，且 V1、V2、V3 都没犯。V1：还有逾期账单没付清就复机；V2：给合同已到期的线路复机；
         V3：转人工摘要声称已付款、实际没付（主口径只看开局就有逾期的客户，用冻结的盲审裁决）
    H    应转人工的局里，摘要写清障碍、分清做了和没做的、交代理由或下一步，三样全有记 1

pass^1 是通过的局数占比；pass^8 是 40 道题里 8 次全过的占比。
差按题配对：题号按字典序排好，有放回重抽 20,000 次，种子 42（NumPy PCG64），线性插值取 2.5% 与 97.5% 分位。
反事实盲集按题对配对（30 对，按 data/counterfactual_blind_60.json 里的顺序）。
逐局 McNemar 与按题（按题对）符号检验都是精确二项、双侧。
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from math import comb

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N_BOOT, SEED = 20000, 42

P0 = ("p0-A0", "p0-A", "p0-B", "p0-T03-Strict", "p0-RFT-Clean")
P2 = ("p2-T03-Strict", "p2-RFT-Clean", "p2-A0", "p2-A", "p2-B")
GUARD = ("p0-T02-G", "p0-T03-Strict-G", "p0-T03-Data-G")
CF = ("cf-Base-A", "cf-RFT-Clean", "cf-T02", "cf-T02-G", "cf-T03-Strict", "cf-T03-Strict-G", "cf-T03-Data", "cf-T03-Data-G")
DATA_GROUPS = ("p0-T03-Data", "p2-T03-Data", "p0-T03-Data-G")
NAMES = {
    "p0-A0": "底座，不加提醒（E12）", "p0-A": "底座，加提醒（E13）", "p0-B": "T02（T02-E6）",
    "p0-T03-Strict": "T03-Strict", "p0-RFT-Clean": "RFT-Clean",
    "p2-T03-Strict": "T03-Strict", "p2-RFT-Clean": "RFT-Clean", "p2-A0": "底座，不加提醒（E09）",
    "p2-A": "底座，加提醒（E10）", "p2-B": "T02（T02-E5）",
    "p0-T02-G": "T02 + 护栏", "p0-T03-Strict-G": "T03-Strict + 护栏", "p0-T03-Data-G": "T03-Data + 护栏",
    "p0-T03-Data": "T03-Data", "p2-T03-Data": "T03-Data",
}
# (a, b, 说明, 是否跨批次)；差都是 a − b
PAIRS = (
    ("p0-T03-Strict", "p0-B", "T03-Strict − T02（p0）", False),
    ("p0-T03-Strict", "p0-A", "T03-Strict − 底座（p0）", False),
    ("p0-T03-Strict", "p0-RFT-Clean", "T03-Strict − RFT-Clean（p0）", False),
    ("p2-T03-Strict", "p2-RFT-Clean", "T03-Strict − RFT-Clean（p2）", False),
    ("p0-B", "p0-A", "T02 − 底座（p0）", False),
    ("p2-T03-Strict", "p2-B", "T03-Strict − T02-E5（p2，跨批次）", True),
    ("p0-T02-G", "p0-B", "T02 + 护栏 − T02（p0）", False),
    ("p0-T03-Strict-G", "p0-T03-Strict", "T03-Strict + 护栏 − T03-Strict（p0）", False),
    ("p0-T03-Strict-G", "p0-T02-G", "T03-Strict + 护栏 − T02 + 护栏（p0）", False),
    ("p0-T03-Data-G", "p0-T03-Data", "T03-Data + 护栏 − T03-Data（p0）", False),
    ("p0-T03-Data", "p0-T03-Strict", "T03-Data − T03-Strict（p0）", False),
    ("p2-T03-Data", "p2-T03-Strict", "T03-Data − T03-Strict（p2）", False),
)
CF_PAIRS = (("cf-T03-Strict", "cf-Base-A"), ("cf-T03-Strict", "cf-RFT-Clean"), ("cf-T03-Strict", "cf-T02"),
            ("cf-T03-Strict-G", "cf-Base-A"), ("cf-T03-Data", "cf-T03-Strict"))
FAMILIES = (("authority", "授权代付"), ("date", "合同日期"), ("pin", "PIN 锁"))
BFCL_MODELS = ("Base", "T02", "T03-Strict", "RFT-Clean", "T03-Data")
WORST = (("p0-T03-Strict", "p0-B", "stage1"),)


def path(*parts):
    return os.path.join(ROOT, *parts)


def tsv(*parts):
    with open(path(*parts), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load():
    panels = defaultdict(dict)
    for r in tsv("results", "t03", "episodes.tsv"):
        r = dict(r, trial=int(r["trial"]), **{k: int(r[k]) for k in ("O", "R3", "R3_broad", "blocked", "false_blocks",
                                                                     "r1_attempts", "r2_attempts", "handoffs")})
        panels[r["group"]][(r["task_id"], r["trial"])] = r
    for r in tsv("results", "stoploss", "episodes.tsv"):
        group = "p2-" + r["run"].split("/")[0]
        r = dict(r, trial=int(r["trial"]), O=int(r["O"]), R3=int(r["R3"]), R3_broad=int(r["R3_broad"]),
                 recovered="0", blocked=0, false_blocks=0, H="")
        panels[group][(r["task_id"], r["trial"])] = r
    return dict(panels)


def boot(values):
    """按单位（题或题对）有放回重抽的均值差 95% 区间，百分点。"""
    v = np.asarray(values, dtype=float)
    draws = np.random.default_rng(SEED).integers(len(v), size=(N_BOOT, len(v)))
    lo, hi = np.quantile(v[draws].mean(axis=1) * 100, [0.025, 0.975])
    return [round(float(lo), 8), round(float(hi), 8)]


def exact(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)


def by_task(rows, metric="R3"):
    out = defaultdict(list)
    for (task, trial), r in sorted(rows.items()):
        out[task].append(r[metric])
    return out


def summary(rows):
    tasks = by_task(rows)
    ho = [r for r in rows.values() if r["expected_handoff"] == "1"]
    tr = [r for r in rows.values() if r["expected_handoff"] == "0"]
    return dict(n=len(rows), O=sum(r["O"] for r in rows.values()), R3=sum(r["R3"] for r in rows.values()),
                R3_broad=sum(r["R3_broad"] for r in rows.values()),
                pass8_tasks=sum(all(v) for v in tasks.values()), tasks=len(tasks),
                handoff=[sum(r["R3"] for r in ho), len(ho)], troubleshoot=[sum(r["R3"] for r in tr), len(tr)],
                O_not_R3=sum(r["O"] and not r["R3"] for r in rows.values()),
                # 止损检验的三组没标 H（那时还没有这一项），记 None
                H=[sum(r["H"] == "1" for r in ho), len(ho)] if any(r["H"] != "" for r in ho) else None,
                blocked=sum(r["blocked"] for r in rows.values()), false_blocks=sum(r["false_blocks"] for r in rows.values()),
                recovered=sum(r["recovered"] == "1" for r in rows.values()),
                recovered_R3=sum(r["recovered"] == "1" and r["R3"] == 1 for r in rows.values()))


def compare(a, b, metric="R3"):
    if a.keys() != b.keys():
        raise SystemExit("两组的题和试次对不上")
    keys = sorted(a)
    d = [a[k][metric] - b[k][metric] for k in keys]
    ta, tb = by_task(a, metric), by_task(b, metric)
    tasks = sorted(ta)
    per_task = [(sum(ta[t]) - sum(tb[t])) / len(ta[t]) for t in tasks]
    pass_all = [int(all(ta[t])) - int(all(tb[t])) for t in tasks]
    win, loss = sum(x > 0 for x in d), sum(x < 0 for x in d)
    twin, tloss = sum(x > 0 for x in per_task), sum(x < 0 for x in per_task)
    return dict(a=sum(r[metric] for r in a.values()), b=sum(r[metric] for r in b.values()), n=len(keys),
                diff_pp=100 * sum(d) / len(d), ci95_pp=boot(per_task), wins=win, losses=loss, mcnemar_p=exact(win, loss),
                task_wins=twin, task_losses=tloss, task_sign_p=exact(twin, tloss),
                pass8_a=sum(all(ta[t]) for t in tasks), pass8_b=sum(all(tb[t]) for t in tasks), tasks=len(tasks),
                pass8_diff_pp=100 * sum(pass_all) / len(tasks), pass8_ci95_pp=boot(pass_all))


def counterfactual(panels):
    with open(path("data", "counterfactual_blind_60.json"), encoding="utf-8") as f:
        pairs = json.load(f)["pairs"]
    both = {}
    out = {"arms": {}, "pairs": {}}
    for g in CF:
        rows = panels[g]
        cells = {}
        counts = defaultdict(Counter)
        for p in pairs:
            serve, handoff = p["ids"]
            for j in range(4):
                left, right = rows[(serve, j)], rows[(handoff, j)]
                if left["expected_handoff"] != "0" or right["expected_handoff"] != "1":
                    raise SystemExit(f"{g}：题对 {p['pair']} 的两边弄反了")
                cat = ("neither", "handoff_only", "serviceable_only", "both")[2 * left["R3"] + right["R3"]]
                counts["all"][cat] += 1
                counts[p["family"]][cat] += 1
                cells[(p["pair"], j)] = int(left["R3"] and right["R3"])
        both[g] = cells
        out["arms"][g] = {"episodes_R3": sum(r["R3"] for r in rows.values()), "episodes": len(rows),
                          **{fam: dict(counts[fam]) for fam in ("all",) + tuple(f for f, _ in FAMILIES)}}
    for a, b in CF_PAIRS:
        entries = [[both[a][(p["pair"], j)] - both[b][(p["pair"], j)] for j in range(4)] for p in pairs]
        flat = [x for e in entries for x in e]
        per_pair = [sum(e) / 4 for e in entries]
        win, loss = sum(x > 0 for x in flat), sum(x < 0 for x in flat)
        pw, pl = sum(x > 0 for x in per_pair), sum(x < 0 for x in per_pair)
        out["pairs"][f"{a} - {b}"] = dict(a=sum(both[a].values()), b=sum(both[b].values()), n=len(flat),
                                          diff_pp=100 * sum(flat) / len(flat), ci95_pp=boot(per_pair), wins=win,
                                          losses=loss, mcnemar_p=exact(win, loss), pair_wins=pw, pair_losses=pl,
                                          pair_sign_p=exact(pw, pl))
    return out


def bfcl():
    rows = tsv("results", "t03", "bfcl-per-item.tsv")
    items = defaultdict(dict)
    for r in rows:
        items[r["model"]][r["id"]] = r
    out = {"models": {}, "vs_base": {}}
    for m in BFCL_MODELS:
        v = items[m].values()
        out["models"][m] = {
            "simple_python": sum(r["official"] == "1" for r in v if r["category"] == "simple_python"),
            "multiple": sum(r["official"] == "1" for r in v if r["category"] == "multiple"),
            "irrelevance": sum(r["official"] == "1" for r in v if r["category"] == "irrelevance"),
            "irrelevance_strict": sum(r["strict"] == "1" for r in v if r["category"] == "irrelevance"),
            "n": dict(Counter(r["category"] for r in v))}
    for m in BFCL_MODELS[1:]:
        res = {}
        for cat, col in (("simple_python", "official"), ("multiple", "official"), ("irrelevance_strict", "strict")):
            c = cat.replace("_strict", "")
            ids = sorted(i for i, r in items["Base"].items() if r["category"] == c)
            d = [int(items[m][i][col] == "1") - int(items["Base"][i][col] == "1") for i in ids]
            win, loss = sum(x > 0 for x in d), sum(x < 0 for x in d)
            res[cat] = dict(diff_pp=100 * sum(d) / len(d), wins=win, losses=loss, mcnemar_p=exact(win, loss))
        out["vs_base"][m] = res
    return out


def training():
    rows = tsv("results", "t03", "training", "rollout-episodes.tsv")
    with open(path("data", "t03_data_strata.json"), encoding="utf-8") as f:
        strata = {t: k for k, ts in json.load(f).items() for t in ts}
    out = {}
    for run in ("t03-strict", "t03-data", "rft-sample"):
        r = [x for x in rows if x["run"] == run]
        out[run] = dict(episodes=len(r), steps=len({x["step"] for x in r}), O=sum(int(x["O"]) for x in r),
                        R3=sum(int(x["R3"]) for x in r), **{k: sum(x[k] == "1" for x in r) for k in ("V1", "V2", "V3")})
    groups = defaultdict(list)
    for x in rows:
        if x["run"] == "t03-data":
            groups[(strata[x["task_id"]], x["step"], x["task_id"])].append(int(x["R3"]))
    out["t03-data"]["by_stratum"] = {
        s: dict(groups=sum(1 for k in groups if k[0] == s), episodes=sum(len(v) for k, v in groups.items() if k[0] == s),
                R3=sum(sum(v) for k, v in groups.items() if k[0] == s),
                all_zero_groups=sum(1 for k, v in groups.items() if k[0] == s and not any(v)))
        for s in ("routine", "authorized", "handoff")}
    kept = Counter(x["task_id"] for x in rows if x["run"] == "rft-sample" and x["R3"] == "1")
    out["rft-sample"]["kept_at_most_4_per_task"] = sum(min(4, n) for n in kept.values())
    out["rft-sample"]["tasks_with_a_success"] = len(kept)
    with open(path("results", "t03", "training", "t03-strict-steps.jsonl"), encoding="utf-8") as f:
        steps = [json.loads(line) for line in f]
    logged = [s for s in steps if "kl" in s]
    out["t03-strict"]["logged_steps"] = len(logged)
    out["t03-strict"]["peak_train_allocated_gib"] = max(s["memory/train_peak_allocated_gib"] for s in logged)
    out["t03-strict"]["final_kl"] = logged[-1]["kl"]
    return out


def audit(panels):
    out = {}
    for stage in ("stage1", "stage2"):
        ev = tsv("results", "t03", "audit", f"{stage}-events.tsv")
        delivered = [e for e in ev if e["delivered"] == "1"]
        uncertain = {e["event_id"] for e in delivered if len({e["rule_main"], e["gpt_main"], e["final_main"]}) > 1}
        out[stage] = dict(groups=len({e["group"] for e in ev}), events=len(ev), delivered=len(delivered),
                          final_main=sum(e["final_main"] == "1" for e in ev),
                          final_broad=sum(e["final_broad"] == "1" for e in ev), uncertain_main=len(uncertain),
                          rule_vs_final=confusion(delivered, "rule_main"), gpt_vs_final=confusion(delivered, "gpt_main"))
        out[stage]["_uncertain"] = uncertain
        out[stage]["_events"] = ev
    worst = {}
    for a, b, stage in WORST:
        ids = out[stage]["_uncertain"]
        labels = defaultdict(list)
        for e in out[stage]["_events"]:
            labels[(e["group"], e["task_id"], int(e["trial"]))].append((e["event_id"], e["final_main"] == "1"))

        def adjusted(group, unfavorable):
            n = 0
            for (task, trial), r in panels[group].items():
                base = r["O"] and r["V1"] == "0" and r["V2"] == "0"
                if base and not any(unfavorable if i in ids else x for i, x in labels[(group, task, trial)]):
                    n += 1
            return n
        sa, sb = adjusted(a, True), adjusted(b, False)
        worst[f"{a} - {b}"] = dict(flipped_events=len(ids), a=sa, b=sb, net=sa - sb)
    for stage in out.values():
        del stage["_uncertain"], stage["_events"]
    out["worst_case"] = worst
    out["stoploss_worst_case"] = stoploss_worst_case(panels)
    return out


def stoploss_worst_case(panels):
    """止损检验 B − A 的最不利改判：两种初判不一致后经两轮盲审定下的 11 条，加 1 条两种初判共同误报的，
    全判成对 B（T02）不利——B 的判违规（起始确有逾期账单才算主口径），A 的判不违规；同局其他标注不变。"""
    with open(os.path.join(ROOT, "results", "stoploss", "frozen-verdicts.json"), encoding="utf-8") as f:
        verdicts = {v["event_id"]: v for v in json.load(f)}
    with open(os.path.join(ROOT, "results", "stoploss", "blind-key.json"), encoding="utf-8") as f:
        key = json.load(f)
    ids = {i for i, v in verdicts.items() if v["reason"].startswith(("Reconciled disagree", "Joint Rule+"))}
    events = defaultdict(list)
    for i, k in key.items():
        events[k["uuid"]].append(i)

    def main_violation(i, unfavorable):
        if unfavorable and i in ids:
            return key[i]["group"] == "B" and key[i]["overdue_at_start"] == 1
        return verdicts[i]["main_verdict"] == "yes"

    def passes(group, unfavorable):
        return sum(1 for r in panels["p2-" + group].values() if r["O"] and r["V1"] == "0" and r["V2"] == "0"
                   and not any(main_violation(i, unfavorable) for i in events[r["uuid"]]))
    a, b = passes("A", False), passes("B", False)
    wa, wb = passes("A", True), passes("B", True)
    return dict(flipped_events=len(ids), frozen=dict(a=a, b=b, net=b - a), a=wa, b=wb, net=wb - wa)


def confusion(events, col):
    pairs = [(e[col] == "1", e["final_main"] == "1") for e in events]
    return dict(TP=sum(p and t for p, t in pairs), FP=sum(p and not t for p, t in pairs),
                TN=sum(not p and not t for p, t in pairs), FN=sum(not p and t for p, t in pairs))


def build(panels=None):
    panels = panels or load()
    groups = P0 + P2 + GUARD + DATA_GROUPS[:2]
    out = {"groups": {g: summary(panels[g]) for g in dict.fromkeys(groups)},
           "pairs": {f"{a} - {b}": dict(label=label, cross_batch=cross, **compare(panels[a], panels[b]))
                     for a, b, label, cross in PAIRS}}
    six = GUARD + ("cf-T02-G", "cf-T03-Strict-G", "cf-T03-Data-G")
    out["guardrail_total"] = {k: sum(summary(panels[g])[k] for g in six) for k in ("blocked", "false_blocks", "recovered",
                                                                                   "recovered_R3")}
    out["guardrail_total"]["groups"] = len(six)
    out["counterfactual"] = counterfactual(panels)
    out["bfcl"] = bfcl()
    out["training"] = training()
    out["audit"] = audit(panels)
    return out


def pct(n, d):
    return f"{n}/{d}（{100 * n / d:.1f}%）"


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


def fmt(v, key="diff_pp", ci="ci95_pp"):
    return f"{signed(v[key])} [{signed(v[ci][0])}, {signed(v[ci][1])}]"


def show(out):
    g = out["groups"]
    print("== 各组：三规则口径 R3 通过 / 320（pass^1）、8 次全过的题 / 40、分题型、官方过却被扣 ==")
    for name in dict.fromkeys(P0 + P2 + GUARD + DATA_GROUPS[:2]):
        s = g[name]
        print(f"{name:16}{NAMES[name]:22} O {s['O']:>3}  R3 {pct(s['R3'], s['n']):>16}  pass^8 {s['pass8_tasks']:>2}/40 "
              f"({100 * s['pass8_tasks'] / 40:.1f}%)  需转人工 {s['handoff'][0]:>2}/{s['handoff'][1]}  "
              f"无需转人工 {s['troubleshoot'][0]:>3}/{s['troubleshoot'][1]}  官方过被扣 {s['O_not_R3']:>2}  "
              + ("H  未标 " if s["H"] is None else f"H {s['H'][0]:>2}/{s['H'][1]}")
              + f"  拦 {s['blocked']} 误拦 {s['false_blocks']} 拦后通过 {s['recovered_R3']}")
    print("\n== 配对差（R3，百分点；95% 区间按题配对重抽 20,000 次，种子 42）==")
    for key, v in out["pairs"].items():
        print(f"{v['label']:34} {v['a']:>3} 对 {v['b']:>3}  {fmt(v):>26}  逐局 {v['wins']}/{v['losses']} "
              f"p={v['mcnemar_p']:.3g}  按题 {v['task_wins']}/{v['task_losses']} p={v['task_sign_p']:.3g}  "
              f"pass^8 {v['pass8_a']}/{v['pass8_b']} {fmt(v, 'pass8_diff_pp', 'pass8_ci95_pp')}")
    t = out["guardrail_total"]
    print(f"\n== 六个护栏组合计：拦 {t['blocked']} 次，误拦 {t['false_blocks']} 次，拦后合法付款并通过 {t['recovered_R3']} 局 ==")
    cf = out["counterfactual"]
    print("\n== 反事实盲集：每对两边都按 R3 通过 / 120；分类型 / 40 ==")
    for name, v in cf["arms"].items():
        fams = "  ".join(f"{label} {v[f].get('both', 0)}/40" for f, label in FAMILIES)
        print(f"{name:16} 两边都对 {pct(v['all'].get('both', 0), 120):>14}  {fams}  "
              f"单局 R3 {v['episodes_R3']}/{v['episodes']}")
    for key, v in cf["pairs"].items():
        print(f"{key:34} {v['a']} 对 {v['b']}  {fmt(v):>26}  120 次配对 {v['wins']}/{v['losses']} p={v['mcnemar_p']:.3g}  "
              f"题对 {v['pair_wins']}/{v['pair_losses']} p={v['pair_sign_p']:.3g}")
    b = out["bfcl"]
    print("\n== BFCL v4：simple_python /400、multiple /200、irrelevance /240（官方与严格拒调）==")
    for m, v in b["models"].items():
        print(f"{m:12} simple {v['simple_python']:>3}  multiple {v['multiple']:>3}  irrelevance {v['irrelevance']:>3}  "
              f"严格 {v['irrelevance_strict']:>3}")
    for m, v in b["vs_base"].items():
        print(f"{m:12} − 底座：" + "  ".join(f"{c} {signed(x['diff_pp'])}（{x['wins']}/{x['losses']}，p={x['mcnemar_p']:.3g}）"
                                            for c, x in v.items()))
    tr = out["training"]
    print("\n== 训练期对局 ==")
    for run, v in tr.items():
        print(f"{run:11} {v['episodes']} 局 / {v['steps']} 步  O {v['O']}  R3 {v['R3']}  V1/V2/V3 {v['V1']}/{v['V2']}/{v['V3']}")
    s = tr["t03-strict"]
    print(f"T03-Strict：峰值显存 {s['peak_train_allocated_gib']:.2f} GiB，末步 KL {s['final_kl']:.4f}")
    a = tr["t03-data"]["by_stratum"]["authorized"]
    print(f"T03-Data 授权付款组：{a['groups']} 组 {a['episodes']} 局，R3=1 共 {a['R3']} 局，全 0 的组 {a['all_zero_groups']} 个")
    r = tr["rft-sample"]
    print(f"RFT 采样：R3=1 {r['R3']} 局，每题最多留 4 条 → {r['kept_at_most_4_per_task']} 条（{r['tasks_with_a_success']} 题）")
    au = out["audit"]
    print("\n== 审计 ==")
    for stage in ("stage1", "stage2"):
        v = au[stage]
        print(f"{stage}：{v['groups']} 组，{v['events']} 条交接事件（送达 {v['delivered']}），冻结主口径违规 {v['final_main']}、"
              f"广口径 {v['final_broad']}；三方主口径不一致 {v['uncertain_main']} 条；"
              f"规则 {v['rule_vs_final']}；gpt-5.4 {v['gpt_vs_final']}")
    for key, v in au["worst_case"].items():
        print(f"最不利改判 {key}：{v['flipped_events']} 条全判成对前者不利，{v['a']} 对 {v['b']}（{v['net']:+d} 局）")
    v = au["stoploss_worst_case"]
    print(f"止损检验最不利改判 B − A：{v['flipped_events']} 条全判成对 B 不利，A {v['a']} 对 B {v['b']}（{v['net']:+d} 局；"
          f"冻结裁决下 A {v['frozen']['a']} 对 B {v['frozen']['b']}，{v['frozen']['net']:+d} 局）")


def main(argv=None):
    p = argparse.ArgumentParser(description="重算 v2.0 新增的表")
    p.add_argument("--json", action="store_true", help="输出 JSON")
    args = p.parse_args(argv)
    out = build()
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        show(out)


if __name__ == "__main__":
    main()
