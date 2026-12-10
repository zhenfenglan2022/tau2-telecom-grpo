#!/usr/bin/env python
"""分出留出集、训练池和补摸清单，冻结成文件；补摸跑完后合成训练清单。

谁进哪个集合，规矩全在 scripts/split_core.py 里。这个脚本只管读、打印、写文件，
和 eval_report.py 之于 evalstats.py 一样。

两个子命令，都在仓库根目录跑：

  split  读 tau2 的官方划分，调 split_core.make_split，打印核对报告，
         把五份清单和 manifest.json 写进 data/splits/。
             python scripts/make_splits.py split
             python scripts/make_splits.py split --check   # 不写文件，核对三项，见下
  train  读 eval_report.py --save-groups 存的 JSON，一份或几份，取有成有败的题，
         合成训练清单 data/splits/train_list.txt。
             python scripts/make_splits.py train logs/probe-train74-groups.json logs/probe-pool90-groups.json

清单一行一个题号，按字符串排序，没有注释行，可以直接交给 run_tau2.py --task-ids-file。
manifest.json 记下种子、抽多少、tau2 两个数据文件、split_core.py 和每份清单的 sha256。
split --check 拿它核对三项：重算得出同样的五份清单；清单文件的 sha256 和记的一样；
tau2 数据和划分时是同一份。三项都过，也只说明文件和这份 manifest.json 对得上；
manifest.json 自己是不是冻结时那份，要看 git，见 check_split 的说明。
清单一旦提交就算冻结，脚本不覆盖已有的文件；没提交前想重分，加 --force。
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import split_core as sc  # noqa: E402
from load_results import NO_NOTES, RUNS_SUFFIX  # noqa: E402  协议那句话的措辞只在 load_results.py 定

CATS = ("mms_issue", "mobile_data_issue", "service_issue")
SHORT = {"mms_issue": "mms", "mobile_data_issue": "mobile", "service_issue": "service"}
# 划分前定的数。留出集 100 道 × 每题 4 次，补摸 90 道 × 每题 8 次。
HOLDOUT = {"mms_issue": 60, "mobile_data_issue": 34, "service_issue": 6}
PROBE = {"mms_issue": 48, "mobile_data_issue": 30, "service_issue": 12}
SEED = 20261118
LISTS = ("test", "quarantine", "holdout", "train_pool", "probe")
OUT_DIR = "data/splits"
BEIJING = datetime.timezone(datetime.timedelta(hours=8))


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def list_text(ids):
    return "".join(t + "\n" for t in ids)


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_counts(text):
    """把 mms_issue=60,mobile_data_issue=34,service_issue=6 读成字典。"""
    out = {}
    for part in text.split(","):
        cat, _, n = part.partition("=")
        if cat not in CATS or not n.isdigit():
            raise SystemExit(f"读不懂 {part!r}：要写成 类别=道数，类别只能是 {', '.join(CATS)}")
        out[cat] = int(n)
    return out


def default_data_dir():
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # 同 run_tau2.py：import tau2 时不联网拉价格表
    try:
        from tau2.domains.telecom.utils import TELECOM_DATA_DIR
    except ImportError:
        raise SystemExit("没装 tau2：先 source ~/ai/setup/activate.sh tau2，或用 --data-dir 指定数据目录")
    return str(TELECOM_DATA_DIR)


def by_cat(ids):
    c = Counter(sc.parse_task_id(t)[0] for t in ids)
    unknown = sorted(set(c) - set(CATS))
    if unknown:
        # CATS 是 tau2 989d3285 telecom 的三类；多出一类，按类数的表和 manifest 都会悄悄漏掉它
        raise SystemExit(f"有不认识的类别 {unknown}，脚本只认 {list(CATS)}：tau2 的题变了，先停下查")
    return {cat: c.get(cat, 0) for cat in CATS}


def print_cat_table(rows):
    print(f"  {'':14s}" + "".join(f"{SHORT[c]:>9s}" for c in CATS) + f"{'合计':>8s}")
    for name, ids in rows:
        c = by_cat(ids)
        print(f"  {name:14s}" + "".join(f"{c[cat]:9d}" for cat in CATS) + f"{len(ids):9d}")


def dist_line(d):
    """{题号: 最近距离} 汇总成「距离 1：x 道，2：y 道 …」。"""
    c = Counter(d.values())
    keys = sorted(c, key=lambda k: (k is None, k))
    return "，".join(f"{'无' if k is None else k}：{c[k]}" for k in keys)


def near_report(off, s):
    test, train = sorted(off["test"]), sorted(off["train"])
    pool_fc = [t for t in off["full"] if t not in set(test)]  # 事实核查的口径：全集去掉测试 40 道
    print("\n近邻核对。距离＝两道题的故障集合里，只在一边出现的故障有几个")
    near = sc.min_distances(pool_fc, test, same_category=True)
    n1 = sum(1 for v in near.values() if v == 1)
    n2 = sum(1 for v in near.values() if v == 2)
    svc = [t for t in pool_fc if sc.parse_task_id(t)[0] == "service_issue"]
    svc1 = sum(1 for t in svc if near[t] == 1)
    print(f"  全集去掉测试的 {len(pool_fc)} 道里，离某道测试题同类、只差 1 个故障的 {n1} 道，差 2 个的 {n2} 道；"
          f"服务类 {len(svc)} 道里差 1 个的 {svc1} 道")
    for label, pool in (("训练池", s["train_pool"]), ("官方 train 74 道", train)):
        for same in (True, False):
            tag = "同类" if same else "不分类别"
            print(f"  测试 40 道 → {label}，{tag}，最近距离  {dist_line(sc.min_distances(test, pool, same))}")
            print(f"  留出 {len(s['holdout'])} 道 → {label}，{tag}，最近距离  "
                  f"{dist_line(sc.min_distances(s['holdout'], pool, same))}")


def check_split(out, frozen, s, sources):
    """split --check 的核对：不写文件，查三项，有一项没过就停。

    ① 重算：照同样的规则、用 manifest.json 记下的种子和道数重算，五份清单的题号和文件一个个对上，
       顺序也一样。读文件时去掉每行首尾的空白、跳过空行，所以多一个空行，这一项看不出。
    ② 文件：每份清单文件的 sha256 和 manifest.json 记的一样，训练清单有记录也比。差一个字节就对不上，
       多一个空行也算。run_tau2.py 记的 task_ids_sha256 也是整个文件的 sha256，和这里同一种算法。
    ③ 数据：tau2 的 split_tasks.json、tasks.json 和划分时是同一份。题号没变、题目内容变了，① 看不出，
       可前后的评测就不可比了。
    三项都过，只说明磁盘上的文件和这份 manifest.json 对得上。清单和 manifest.json 要是一起重写过，
    三项照样过；manifest.json 是不是冻结时那份，只有 git 看得出，最后打印的两条命令就是查这个的。
    """
    failed = []

    diff = [n for n in LISTS if not os.path.exists(os.path.join(out, f"{n}.txt"))
            or read_list(os.path.join(out, f"{n}.txt")) != s[n]]
    if diff:
        failed.append("①")
        print(f"① 重算：没过。{'、'.join(diff)} 和重算的不一样，或者文件不存在")
    else:
        print("① 重算：过。五份清单的题号和重算的一个个对上，顺序也一样")

    if not frozen:
        print("② 文件、③ 数据：没有 manifest.json，没得比，跳过")
    else:
        recorded = frozen.get("lists", {})
        wrong = []
        for name, rec in recorded.items():
            path = os.path.join(out, f"{name}.txt")
            now = sha256_of(path) if os.path.exists(path) else None
            if now != rec.get("sha256"):
                wrong.append(f"{name}.txt（现在 {now[:12] if now else '没有这个文件'}，记的 {rec.get('sha256', '')[:12]}）")
        if not recorded:
            failed.append("②")
            print("② 文件：没过。manifest.json 里没有各清单的 sha256，比不了")
        elif wrong:
            failed.append("②")
            print(f"② 文件：没过。{'；'.join(wrong)}。文件和记下时不是同一份字节；① 过了的话，题号没变，是别处动过，"
                  "比如多了空行、换行符变了。这样跑评测时记下的 sha256 会和 manifest.json 对不上。用 git diff 看")
        else:
            print(f"② 文件：过。{'、'.join(n + '.txt' for n in recorded)} 的 sha256 和 manifest.json 记的一样")

        changed = []
        for name, path in sources.items():
            now, rec = sha256_of(path), frozen.get("sources", {}).get(name, "")
            if now != rec:
                changed.append(f"{name}（现在 {now[:12]}，记的 {rec[:12] or '没记'}）")
        if changed:
            failed.append("③")
            print(f"③ 数据：没过。{'；'.join(changed)}和划分时不是同一份。清单也许照样重算得出，"
                  "可题目内容可能变了，评测前后就不可比。先查装的 tau2 是不是划分时那个版本")
        else:
            print("③ 数据：过。tau2 的 split_tasks.json、tasks.json 和划分时是同一份")

        if sha256_of(sc.__file__) != frozen.get("split_core_sha256"):
            print("   注：split_core.py 和划分时不是同一份。这条不算没过；① 没过时，先看是不是改它改出来的")

    print("\n还有一问 --check 答不了：manifest.json 自己是不是冻结时那份。看 git：\n"
          f"  git status --short {out}/     冻结以后应该没有输出\n"
          f"  git log --oneline -- {out}/   应该只有冻结那次提交，合成训练清单以后再多一次")
    if failed:
        raise SystemExit(f"\n核对没过：{'、'.join(failed)}。先查原因，别改文件")
    print("核对通过：" + ("三项都过" if frozen else "① 过；没有 manifest.json，② ③ 没查"))


def cmd_split(args):
    data_dir = args.data_dir or default_data_dir()
    split_path = os.path.join(data_dir, "split_tasks.json")
    tasks_path = os.path.join(data_dir, "tasks.json")
    with open(split_path, encoding="utf-8") as f:
        off = json.load(f)
    full, base, test, train = (set(off[k]) for k in ("full", "base", "test", "train"))
    if not (test <= base <= full and train <= base and len(off["full"]) == len(full)):
        raise SystemExit("官方划分对不上：要求 test、train 都在 base 里，base 在 full 里，full 没有重复题号")
    out = args.out
    frozen = {}
    manifest_path = os.path.join(out, "manifest.json")
    if args.check and os.path.exists(manifest_path):
        # 核对：没在命令行另写的，用冻结时 manifest 记下的种子和道数，不用脚本里的默认值
        with open(manifest_path, encoding="utf-8") as f:
            frozen = json.load(f)
    seed = args.seed if args.seed is not None else frozen.get("seed", SEED)
    holdout_counts = parse_counts(args.holdout) if args.holdout else frozen.get("holdout_counts", HOLDOUT)
    probe_counts = parse_counts(args.probe) if args.probe else frozen.get("probe_counts", PROBE)

    s = sc.make_split(off, holdout_counts, probe_counts, seed)

    print(f"tau2 数据：{data_dir}")
    print(f"官方划分：full {len(full)}、base {len(base)}、train {len(train)}、test {len(test)}")
    groups = sc.twin_groups(off["full"])
    where = Counter(
        " + ".join(sorted("test" if t in test else "train" if t in train else "其余" for t in g)) for g in groups
    )
    print(f"\n双胞胎：故障集合相同的题 {len(groups)} 组，按所在位置  "
          + "，".join(f"{k} {v} 组" for k, v in sorted(where.items())))
    print(f"隔离 {len(s['quarantine'])} 道（测试题的双胞胎，不训也不评）：")
    for t in s["quarantine"]:
        print(f"  {t}")
    print(f"\n各清单按类别（种子 {seed}；留出集用种子，补摸用种子 + 1）：")
    print_cat_table([("官方 train", sorted(train))] + [(name, s[name]) for name in LISTS])
    near_report(off, s)

    paths = {name: os.path.join(out, f"{name}.txt") for name in LISTS}
    if args.check:
        src = "命令行没另写的，取自 manifest.json" if frozen else "没有 manifest.json，用脚本默认值"
        print(f"\n核对用的设置：种子 {seed}，留出 {holdout_counts}，补摸 {probe_counts}（{src}）")
        check_split(out, frozen, s, {"split_tasks.json": split_path, "tasks.json": tasks_path})
        return
    existing = [p for p in paths.values() if os.path.exists(p)]
    if existing and not args.force:
        raise SystemExit(f"\n{out}/ 下已有清单，不覆盖：{', '.join(existing)}。"
                         "已经提交的清单算冻结，不要重分；还没提交、确实要重分，加 --force")
    os.makedirs(out, exist_ok=True)
    manifest = {
        "created": datetime.datetime.now(BEIJING).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "seed": seed,
        "holdout_counts": holdout_counts,
        "probe_counts": probe_counts,
        "python": platform.python_version(),
        "tau2_data_dir": data_dir,
        "sources": {"split_tasks.json": sha256_of(split_path), "tasks.json": sha256_of(tasks_path)},
        "split_core_sha256": sha256_of(sc.__file__),
        "lists": {},
    }
    for name in LISTS:
        with open(paths[name], "w", encoding="utf-8") as f:
            f.write(list_text(s[name]))
        manifest["lists"][name] = {"n": len(s[name]), "sha256": sha256_of(paths[name]), "by_category": by_cat(s[name])}
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"\n写好了：{out}/ 下 {', '.join(n + '.txt' for n in LISTS)} 和 manifest.json")
    print("下一步：读一遍报告；没问题就提交 data/splits/，提交以后清单不再改。")


def cmd_train(args):
    out = args.out
    pool = set(read_list(os.path.join(out, "train_pool.txt")))
    held = set()
    for name in ("test", "quarantine", "holdout"):
        held |= set(read_list(os.path.join(out, f"{name}.txt")))
    manifest_path = os.path.join(out, "manifest.json")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    mixed, counts, sources, settings = set(), {}, [], None
    print("读到的分组：")
    for path in args.groups:
        with open(path, encoding="utf-8") as f:
            g = json.load(f)
        n_tasks = sum(len(v) for v in g["groups"].values())
        print(f"  {path}：{n_tasks} 道，全错 {len(g['groups']['all_fail'])}、有成有败 {len(g['groups']['mixed'])}、"
              f"全对 {len(g['groups']['all_pass'])}")
        print(f"    协议 {g.get('protocol')}；采样 {g.get('llm_args')}")
        # 续跑过的目录，协议那句话末尾多一句「这个目录跑过 N 次」，协议本身没变，比的时候去掉
        here = ((g.get("protocol") or "").split(RUNS_SUFFIX)[0], g.get("llm_args"))
        if not here[0] or here[0].startswith((NO_NOTES, "⚠")):
            # 两份都这样时，两句话一字不差，下面的比对会当成一样；所以单独提醒
            print("    注意：这份分组看不出协议，或者没照协议跑，见上面那句；先查清再用")
        if settings is None:
            settings = here
        elif settings != here:
            print("    注意：协议或采样和第一份不一样，「有成有败」的口径就不一样，先查清再用")
        again = mixed & set(g["groups"]["mixed"])
        if again:
            print(f"    注意：{len(again)} 道在前面的文件里已经出现过，只算一次")
        mixed |= set(g["groups"]["mixed"])
        counts.update({t: tuple(v) for t, v in g["counts"].items()})
        sources.append({"path": path, "sha256": sha256_of(path), "run": g.get("run"),
                        "n_mixed": len(g["groups"]["mixed"])})
    leaked = sorted(mixed & held)
    outside = sorted(mixed - pool)
    if leaked or outside:
        raise SystemExit(f"有 {len(outside)} 道不在训练池里，其中 {len(leaked)} 道是测试、隔离或留出的题，"
                         f"例如 {(leaked or outside)[:3]}。停下来查是哪份分组读错了")
    train_list = sorted(mixed)

    test_list = read_list(os.path.join(out, "test.txt"))
    print(f"\n训练清单 {len(train_list)} 道，按类别：")
    print_cat_table([("训练清单", train_list), ("测试集", test_list)])
    tc, xc = by_cat(train_list), by_cat(test_list)
    print("  训练清单的占比  " + "，".join(f"{SHORT[c]} {tc[c] / len(train_list):.1%}" for c in CATS)
          + "；测试集是 " + "、".join(f"{SHORT[c]} {xc[c] / len(test_list):.1%}" for c in CATS))
    near_top = sum(1 for t in train_list if counts[t][1] == counts[t][0] - 1)
    near_bottom = sum(1 for t in train_list if counts[t][1] == 1)
    print(f"  只错 1 次的 {near_top} 道，只对 1 次的 {near_bottom} 道")

    path = os.path.join(out, "train_list.txt")
    if os.path.exists(path) and not args.force:
        raise SystemExit(f"{path} 已存在，不覆盖。还没提交、确实要重做，加 --force")
    with open(path, "w", encoding="utf-8") as f:
        f.write(list_text(train_list))
    manifest["lists"]["train_list"] = {"n": len(train_list), "sha256": sha256_of(path), "by_category": tc}
    manifest["train_sources"] = sources
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"\n写好了：{path}，manifest.json 里补了 train_list 和它的来源")


def main():
    p = argparse.ArgumentParser(description="划分与训练清单")
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("split", help="分集合、打印核对报告、写清单")
    ps.add_argument("--data-dir", help="放 split_tasks.json 和 tasks.json 的目录，两个都要；默认从装好的 tau2 里找")
    ps.add_argument("--seed", type=int, help=f"默认 {SEED}；--check 时默认用 manifest.json 记下的")
    ps.add_argument("--holdout", help="留出集各类道数，如 mms_issue=60,mobile_data_issue=34,service_issue=6")
    ps.add_argument("--probe", help="补摸各类道数，写法同上")
    ps.add_argument("--out", default=OUT_DIR, help=f"默认 {OUT_DIR}")
    ps.add_argument("--check", action="store_true",
                    help="不写文件，核对三项：重算对得上；清单文件、tau2 数据的 sha256 和 manifest.json 记的一样")
    ps.add_argument("--force", action="store_true", help="覆盖已有清单。只在还没提交时用")
    ps.set_defaults(fn=cmd_split)
    pt = sub.add_parser("train", help="合成训练清单")
    pt.add_argument("groups", nargs="+", help="eval_report.py --save-groups 存的 JSON")
    pt.add_argument("--out", default=OUT_DIR, help=f"默认 {OUT_DIR}")
    pt.add_argument("--force", action="store_true", help="覆盖已有的 train_list.txt。只在还没提交时用")
    pt.set_defaults(fn=cmd_train)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
