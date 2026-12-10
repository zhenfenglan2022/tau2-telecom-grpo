"""scripts/split_core.py 的单测。

在仓库根目录跑：
    python -m pytest tests/test_split_core.py -q
没装 pytest 的机器，比如 Mac，也能跑：
    python3 tests/test_split_core.py

前一半用手造的小题号，管规矩；后一半用 tau2 的真数据，管结果。
真数据从哪读：先看环境变量 TAU2_TELECOM_DATA（放 split_tasks.json 的目录），
没设就从装好的 tau2 里找；都找不到，这几条记「跳过」，不算失败。
"""

import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import split_core as sc  # noqa: E402

MMS, MOBILE, SERVICE = "mms_issue", "mobile_data_issue", "service_issue"


class Skip(Exception):
    """找不到真数据时抛它，下面的运行器记「跳过」。"""


def raises(exc, fn, *args, **kwargs):
    """fn 抛出 exc 就返回 True。不依赖 pytest，Mac 上没装也能跑。"""
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def tid(cat, faults, persona="None"):
    """手造一个题号，格式和 telecom 的一样：[类别]故障|故障[PERSONA:人设]。"""
    return f"[{cat}]{'|'.join(faults)}[PERSONA:{persona}]"


# ---------- parse_task_id ----------


def test_parse_splits_category_faults_persona():
    cat, faults, persona = sc.parse_task_id("[mms_issue]airplane_mode_on|data_mode_off[PERSONA:Easy]")
    assert cat == MMS
    assert faults == frozenset({"airplane_mode_on", "data_mode_off"})
    assert persona == "Easy"


def test_parse_fault_order_does_not_matter():
    a = sc.parse_task_id(tid(MMS, ["x", "y", "z"]))[1]
    b = sc.parse_task_id(tid(MMS, ["z", "x", "y"]))[1]
    assert a == b


def test_parse_rejects_malformed_ids():
    for bad in ("", "mms_issue]x[PERSONA:Easy]", "[mms_issue]x", "[mms_issue][PERSONA:Easy]"):
        assert raises(ValueError, sc.parse_task_id, bad), bad


# ---------- fault_distance ----------


def test_fault_distance_counts_faults_in_exactly_one_side():
    assert sc.fault_distance(frozenset({"a", "b"}), frozenset({"a", "b"})) == 0
    assert sc.fault_distance(frozenset({"a"}), frozenset({"a", "b"})) == 1  # 多一个
    assert sc.fault_distance(frozenset({"a", "b"}), frozenset({"a", "c"})) == 2  # 换一个
    assert sc.fault_distance(frozenset({"a", "b"}), frozenset({"c"})) == 3


# ---------- min_distances ----------


def test_min_distances_skips_the_task_itself():
    a = tid(MMS, ["f1", "f2"])
    b = tid(MMS, ["f1", "f2", "f3"])
    assert sc.min_distances([a], [a, b]) == {a: 1}


def test_min_distances_same_category_ignores_other_categories():
    a = tid(MMS, ["f1", "f2"])
    twin = tid(MOBILE, ["f1", "f2"])  # 故障一样、类别不同
    near = tid(MMS, ["f1"])
    assert sc.min_distances([a], [twin, near], same_category=False) == {a: 0}
    assert sc.min_distances([a], [twin, near], same_category=True) == {a: 1}


def test_min_distances_none_when_no_candidate():
    s = tid(SERVICE, ["s1"])
    pool = [tid(MMS, ["f1"]), tid(MMS, ["f2"])]
    assert sc.min_distances([s], pool, same_category=True) == {s: None}
    assert sc.min_distances([s], pool, same_category=False) == {s: 2}


# ---------- twin_groups ----------


def test_twin_groups_match_fault_sets_across_category_and_persona():
    a = tid(MMS, ["f1", "f2"], "Easy")
    b = tid(MOBILE, ["f2", "f1"], "Hard")  # 同一组故障，写的顺序、类别、人设都不同
    lone = tid(MMS, ["f1"])
    assert sc.twin_groups([lone, b, a]) == [sorted([a, b])]


def test_twin_groups_sorted_inside_and_between_groups():
    g1 = [tid(MOBILE, ["x"]), tid(MMS, ["x"])]
    g2 = [tid(MMS, ["y", "z"]), tid(SERVICE, ["z", "y"])]
    ids = g2 + [tid(MMS, ["w"])] + g1
    groups = sc.twin_groups(ids)
    assert groups == sorted([sorted(g1), sorted(g2)], key=lambda g: g[0])


# ---------- stratified_sample ----------


def _pool(per_cat):
    """每类 per_cat 道不同的题。"""
    out = []
    for cat in (MMS, MOBILE, SERVICE):
        out += [tid(cat, [f"{cat[:3]}{i}"]) for i in range(per_cat)]
    return out


def test_stratified_sample_takes_exact_counts_sorted_without_repeats():
    cands = _pool(10)
    counts = {MMS: 4, MOBILE: 3, SERVICE: 1}
    got = sc.stratified_sample(cands, counts, seed=1)
    assert got == sorted(got)
    assert len(set(got)) == len(got) == 8
    assert set(got) <= set(cands)
    for cat, k in counts.items():
        assert sum(1 for t in got if sc.parse_task_id(t)[0] == cat) == k


def test_stratified_sample_same_seed_same_list_whatever_the_input_order():
    cands = _pool(30)
    counts = {MMS: 5, MOBILE: 5, SERVICE: 5}
    a = sc.stratified_sample(cands, counts, seed=3)
    shuffled = cands[:]
    random.Random(99).shuffle(shuffled)
    assert sc.stratified_sample(shuffled, counts, seed=3) == a
    assert sc.stratified_sample(cands + cands[:7], counts, seed=3) == a  # 重复的候选只算一次
    assert sc.stratified_sample(cands, counts, seed=4) != a


def test_stratified_sample_follows_the_documented_steps():
    """划分的四步：候选去重、排序；一个 random.Random(seed)；类别按名字排序依次 sample。

    照步骤写，任何人都能重算出同一份清单。这条钉住结果，第 2～4 步换了写法就对不上；
    第 1 步候选怎么排，这套题号里看不出来，归下一条管。
    下面这份清单，用两份各自照这四步独立写的实现算过，两边一致。
    """
    cands = _pool(6)
    got = sc.stratified_sample(cands, {SERVICE: 2, MMS: 2, MOBILE: 1}, seed=7)
    assert got == [
        "[mms_issue]mms1[PERSONA:None]",
        "[mms_issue]mms2[PERSONA:None]",
        "[mobile_data_issue]mob3[PERSONA:None]",
        "[service_issue]ser0[PERSONA:None]",
        "[service_issue]ser5[PERSONA:None]",
    ]


def test_stratified_sample_sorts_candidates_as_strings():
    """2.4 第 1 步：候选按整个题号的字符串排，不按（类别, 故障）排，也不照传进来的先后。

    两道题的故障名一个是另一个的前缀时，两种排法次序相反：按字符串，a_b 在 a|c 前面（_ 比 | 小）；
    按故障，(a, c) 在 (a_b,) 前面（a 是 a_b 的前缀）。只抽 1 道，排法不同就抽中另一道。
    上一条的题号里没有这种前缀，两种排法抽出来一样，管不到这一步。
    期望值这样来：两道按字符串排好，random.Random(0).sample(排好的两道, 1) 抽中第 2 道 a|c。
    """
    cands = [tid(MMS, ["a", "c"]), tid(MMS, ["a_b"])]
    assert sc.stratified_sample(cands, {MMS: 1}, seed=0) == ["[mms_issue]a|c[PERSONA:None]"]


def test_stratified_sample_refuses_when_a_category_is_short():
    assert raises(ValueError, sc.stratified_sample, _pool(3), {SERVICE: 4}, 0)


# ---------- make_split ----------


def _toy_official():
    """一套小题库：2 道测试题、3 道官方训练题，两对双胞胎，其余散题。"""
    t1, t2 = tid(MMS, ["a", "b"]), tid(SERVICE, ["s1"])
    t1_twin = tid(MOBILE, ["b", "a"], "Easy")  # 测试题的双胞胎
    b1, b2, b3 = tid(MMS, ["a", "c"]), tid(MOBILE, ["g1"]), tid(SERVICE, ["s2"])
    b1_twin = tid(MOBILE, ["a", "c"])  # 训练题的双胞胎
    x1, x2 = tid(MMS, ["e", "f"]), tid(MOBILE, ["e", "f"])  # 一对都不在 base 的双胞胎
    singles = [tid(MMS, [c]) for c in "abcdefgh"] + [tid(MMS, ["a", c]) for c in "defgh"]
    singles += [tid(MOBILE, [g]) for g in ("g2", "g3", "g4", "g5")] + [tid(MOBILE, ["g1", "g2"])]
    singles += [tid(SERVICE, [s]) for s in ("s3", "s4", "s5")]
    test, base = [t1, t2], [t1, t2, b1, b2, b3]
    full = base + [t1_twin, b1_twin, x1, x2] + singles
    return {"full": full, "base": base, "test": test, "train": [b1, b2, b3]}, t1_twin, {b1_twin, x1, x2}


HOLD = {MMS: 3, MOBILE: 2, SERVICE: 1}
PROBE = {MMS: 2, MOBILE: 1, SERVICE: 1}


def test_make_split_partitions_full_into_four_disjoint_lists():
    off, _, _ = _toy_official()
    s = sc.make_split(off, HOLD, PROBE, seed=5)
    parts = [s["test"], s["quarantine"], s["holdout"], s["train_pool"]]
    assert sum(len(p) for p in parts) == len(off["full"])
    assert set().union(*map(set, parts)) == set(off["full"])
    for name in ("test", "quarantine", "holdout", "train_pool", "probe"):
        assert s[name] == sorted(s[name]), name


def test_make_split_quarantines_the_twin_of_a_test_task():
    off, t1_twin, _ = _toy_official()
    s = sc.make_split(off, HOLD, PROBE, seed=5)
    assert s["test"] == sorted(off["test"])
    assert s["quarantine"] == [t1_twin]


SEEDS = range(20)  # 一个种子可能碰巧没抽到不该抽的题，换 20 个，漏了哪条规则总会露出来


def test_make_split_holdout_avoids_base_and_every_twin():
    off, t1_twin, other_twins = _toy_official()
    for seed in SEEDS:
        s = sc.make_split(off, HOLD, PROBE, seed=seed)
        h = set(s["holdout"])
        assert not h & set(off["base"]), seed
        assert not h & (other_twins | {t1_twin}), seed
        assert other_twins <= set(s["train_pool"]), seed  # 不是测试题的双胞胎，留在训练池
        for cat, k in HOLD.items():
            assert sum(1 for t in h if sc.parse_task_id(t)[0] == cat) == k, seed


def test_make_split_probe_comes_from_train_pool_outside_base():
    off, _, _ = _toy_official()
    for seed in SEEDS:
        s = sc.make_split(off, HOLD, PROBE, seed=seed)
        p = set(s["probe"])
        assert p <= set(s["train_pool"]) - set(off["base"]), seed
        for cat, k in PROBE.items():
            assert sum(1 for t in p if sc.parse_task_id(t)[0] == cat) == k, seed


def test_make_split_uses_seed_for_holdout_and_seed_plus_one_for_probe():
    """种子 5 时这套小题库该分出的留出与补摸。照配比表和四步算出来的，只给结果。

    用两份各自独立写的实现算过，两边一致。
    """
    off, _, _ = _toy_official()
    s = sc.make_split(off, HOLD, PROBE, seed=5)
    assert s["holdout"] == [
        "[mms_issue]a|g[PERSONA:None]",
        "[mms_issue]a|h[PERSONA:None]",
        "[mms_issue]e[PERSONA:None]",
        "[mobile_data_issue]g1|g2[PERSONA:None]",
        "[mobile_data_issue]g5[PERSONA:None]",
        "[service_issue]s4[PERSONA:None]",
    ]
    assert s["probe"] == [
        "[mms_issue]a|d[PERSONA:None]",
        "[mms_issue]g[PERSONA:None]",
        "[mobile_data_issue]g3[PERSONA:None]",
        "[service_issue]s5[PERSONA:None]",
    ]


def test_make_split_refuses_a_holdout_larger_than_its_candidates():
    off, _, _ = _toy_official()
    assert raises(ValueError, sc.make_split, off, {SERVICE: 4}, PROBE, 5)


# ---------- 真数据：tau2 989d3285 的 telecom ----------


def _data_dir():
    env = os.environ.get("TAU2_TELECOM_DATA")
    if env:
        return env
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # import tau2 时不联网拉价格表
    try:
        from tau2.domains.telecom.utils import TELECOM_DATA_DIR
    except ImportError:
        return None
    return str(TELECOM_DATA_DIR)


def real_split():
    d = _data_dir()
    path = d and os.path.join(d, "split_tasks.json")
    if not path or not os.path.exists(path):
        msg = "找不到 tau2 的 telecom 数据：设环境变量 TAU2_TELECOM_DATA，或在装了 tau2 的环境里跑"
        if "pytest" in sys.modules:
            import pytest

            pytest.skip(msg)
        raise Skip(msg)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


REAL_HOLD = {MMS: 60, MOBILE: 34, SERVICE: 6}
REAL_PROBE = {MMS: 48, MOBILE: 30, SERVICE: 12}
QUARANTINED = "[mobile_data_issue]bad_network_preference|data_mode_off|user_abroad_roaming_disabled_on[PERSONA:Easy]"
# 照冻结时的设置、按四步分出的两份清单，文件的 sha256。用两份各自独立写的实现算过，两边一致。
HOLDOUT_SHA256 = "145c39bffdef649d71b7fc2b568f539a49c6cd159c721c487e37de218564bc40"
PROBE_SHA256 = "25d286d665fe4a31c461bd5fb376f62e8f480f3f7763cd093108283dd1f5467f"


def list_sha256(ids):
    """清单写成文件时的 sha256：一行一个题号，和 make_splits.py 写的文件一样，可以和 manifest.json 里记的对。"""
    return hashlib.sha256("".join(t + "\n" for t in ids).encode("utf-8")).hexdigest()


def test_real_official_split_sizes():
    off = real_split()
    assert (len(off["full"]), len(off["base"]), len(off["train"]), len(off["test"])) == (2285, 114, 74, 40)
    assert set(off["test"]) <= set(off["base"])


def test_real_twins_are_32_mms_mobile_pairs():
    groups = sc.twin_groups(real_split()["full"])
    assert len(groups) == 32
    for g in groups:
        assert sorted(sc.parse_task_id(t)[0] for t in g) == [MMS, MOBILE], g


def test_real_every_test_task_has_a_same_category_neighbor_one_fault_away():
    off = real_split()
    pool = [t for t in off["full"] if t not in set(off["test"])]
    d = sc.min_distances(off["test"], pool, same_category=True)
    assert set(d.values()) == {1}
    near = sc.min_distances(pool, off["test"], same_category=True)
    assert sum(1 for v in near.values() if v == 1) == 230  # 划分前核对过的数


def test_real_split_with_the_lesson_settings():
    off = real_split()
    s = sc.make_split(off, REAL_HOLD, REAL_PROBE, seed=20261118)
    assert s["quarantine"] == [QUARANTINED]
    sizes = {k: len(v) for k, v in s.items()}
    assert sizes == {"test": 40, "quarantine": 1, "holdout": 100, "train_pool": 2144, "probe": 90}
    assert not set(s["holdout"]) & set(off["base"])
    assert not set(s["holdout"]) & {t for g in sc.twin_groups(off["full"]) for t in g}
    assert set(s["probe"]) <= set(s["train_pool"]) - set(off["base"])
    assert set(off["train"]) <= set(s["train_pool"])  # 官方 train 74 道都还能训
    # 道数、规则都对，抽出来的题却不同，说明有一步和约定的四步不一样，换一份实现就重算不出同一份
    assert list_sha256(s["holdout"]) == HOLDOUT_SHA256, "留出集和照四步抽的不是同一份"
    assert list_sha256(s["probe"]) == PROBE_SHA256, "补摸清单和照四步抽的不是同一份"


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Skip as e:
            skipped += 1
            print(f"skip  {name}: {e}")
        except Exception as e:  # noqa: BLE001  逐个报，不在第一个失败处停下
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed - skipped}/{len(tests)} 通过，{skipped} 跳过")
    sys.exit(1 if failed else 0)
