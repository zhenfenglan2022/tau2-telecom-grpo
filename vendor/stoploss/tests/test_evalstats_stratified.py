"""scripts/evalstats.py 里 stratified_paired_bootstrap_diff_ci 的单测。

在仓库根目录跑：
    python -m pytest tests/test_evalstats_stratified.py -q
没装 pytest 的机器，比如 Mac，也能跑：
    python3 tests/test_evalstats_stratified.py

每个测试管一条规矩，测试名就是那条规矩。要点：每一类里各自重抽；三类的平均各占三分之一。
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import evalstats as st  # noqa: E402


def raises(exc, fn, *args, **kwargs):
    """fn 抛出 exc 就返回 True。不依赖 pytest，Mac 上没装也能跑。"""
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def strat(a, b, strata, **kwargs):
    return st.stratified_paired_bootstrap_diff_ci(a, b, strata, **kwargs)


def three_strata_example():
    """40 道题分三层，大小照测试集的三类：16、9、15。

    每道题训练前后各是 8 次里成几次的成功率。三层涨法不一样，逐题的差有大有小。
    """
    rng = random.Random(6)
    sizes = {"m": 16, "d": 9, "s": 15}
    moves = {"m": [-1, 0, 0, 1, 1, 2, 3], "d": [-2, 0, 1, 2], "s": [0, 0, 1, 4, 5]}
    a, b, strata = {}, {}, {}
    for name, size in sizes.items():
        for i in range(size):
            t = f"{name}{i}"
            before = rng.randint(0, 8)
            after = min(8, max(0, before + rng.choice(moves[name])))
            a[t], b[t], strata[t] = before / 8, after / 8, name
    return a, b, strata


def normal_half_width(a, b, strata, z):
    """正态近似的区间半宽：z × 等权平均的标准误。

    每层「层内平均差」的方差是 层内逐题差的方差 ÷ 层里的题数，层内方差按这一层的题本身算，
    除以题数，不除以题数减 1。三层各占三分之一，所以等权平均的方差是三层的方差之和 ÷ 层数²。
    """
    groups = {}
    for t in a:
        groups.setdefault(strata[t], []).append(b[t] - a[t])
    total = 0.0
    for d in groups.values():
        m = sum(d) / len(d)
        total += sum((x - m) ** 2 for x in d) / len(d) / len(d)
    return z * math.sqrt(total) / len(groups)


# ---------- stratified_paired_bootstrap_diff_ci(a, b, strata, n_boot, alpha, seed) ----------


def test_stratified_point_is_equal_weight_mean_of_strata():
    # x 层三道题，逐题的差 0.5、1、0，层内平均 0.5；y 层一道题，差 0。
    # 两层各占一半：(0.5 + 0) / 2 = 0.25。把四道题混在一起平均是 1.5 / 4 = 0.375，不对
    a = {"x1": 0.0, "x2": 0.0, "x3": 0.5, "y1": 1.0}
    b = {"x1": 0.5, "x2": 1.0, "x3": 0.5, "y1": 1.0}
    strata = {"x1": "x", "x2": "x", "x3": "x", "y1": "y"}
    d, lo, hi = strat(a, b, strata, n_boot=2000, seed=0)
    assert math.isclose(d, 0.25)
    assert lo <= d <= hi


def test_stratified_constant_within_strata_gives_zero_width():
    # 每一层里逐题的差都一样：x 层都是 0.5，y 层都是 0。只在层里重抽，怎么抽都是 0.25。
    # 不分层、四道题混着抽，有时抽不到 y 层的题，区间就有宽度了；
    # 重抽时按层的题数加权，每次都是 0.375，区间也对不上点数
    a = {"x1": 0.0, "x2": 0.25, "x3": 0.5, "y1": 0.75}
    b = {"x1": 0.5, "x2": 0.75, "x3": 1.0, "y1": 0.75}
    strata = {"x1": "x", "x2": "x", "x3": "x", "y1": "y"}
    d, lo, hi = strat(a, b, strata, n_boot=2000, seed=0)
    for v in (d, lo, hi):
        assert math.isclose(v, 0.25, abs_tol=1e-9)


def test_stratified_ci_width_matches_normal_approximation():
    # 95% 区间的半宽，要和正态近似 1.96 × 标准误对得上，差在 8% 以内。8% 的来历和 test_evalstats.py 的配对测试一样。
    # 每层抽的题数不对（比如每层都抽 40 道），区间会窄一半左右；两头各切 alpha，窄约 16%，都过不了
    a, b, strata = three_strata_example()
    d, lo, hi = strat(a, b, strata, n_boot=20000, seed=0)
    assert lo < d < hi
    expect = normal_half_width(a, b, strata, 1.96)
    assert abs((hi - lo) / 2 - expect) < 0.08 * expect


def test_stratified_smaller_confidence_is_narrower_by_the_right_amount():
    # 95% 区间比 80% 区间宽多少：正态近似下是 1.96 ÷ 1.28 ≈ 1.53 倍。
    # 不管 alpha 是 1 倍；两头各切 alpha，就成了 90% 比 60%，约 1.95 倍
    a, b, strata = three_strata_example()
    _, lo95, hi95 = strat(a, b, strata, n_boot=20000, alpha=0.05, seed=0)
    _, lo80, hi80 = strat(a, b, strata, n_boot=20000, alpha=0.20, seed=0)
    assert 1.35 < (hi95 - lo95) / (hi80 - lo80) < 1.75


def test_stratified_same_seed_same_answer():
    a, b, strata = three_strata_example()
    assert strat(a, b, strata, n_boot=3000, seed=7) == strat(a, b, strata, n_boot=3000, seed=7)


def test_stratified_requires_the_same_tasks_in_all_three():
    a = {"x1": 1.0, "y1": 0.0}
    strata = {"x1": "x", "y1": "y"}
    assert raises(ValueError, strat, a, {"x1": 1.0, "z1": 0.0}, strata)  # a、b 的题不一样
    assert raises(ValueError, strat, a, dict(a), {"x1": "x"})  # 有题没标层
    assert raises(ValueError, strat, a, dict(a), {**strata, "z1": "z"})  # 标了层的题 a 里没有


def test_stratified_one_stratum_is_the_paired_ci():
    # 只有一层时，就是普通的配对重抽：点数一样，区间宽度差在 5% 以内
    a, b, _ = three_strata_example()
    one = {t: "all" for t in a}
    d1, lo1, hi1 = strat(a, b, one, n_boot=20000, seed=0)
    d2, lo2, hi2 = st.paired_bootstrap_diff_ci(a, b, n_boot=20000, seed=0)
    assert math.isclose(d1, d2)
    assert abs((hi1 - lo1) - (hi2 - lo2)) < 0.05 * (hi2 - lo2)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Exception as e:  # noqa: BLE001  逐个报，不在第一个失败处停下
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} 通过")
    sys.exit(1 if failed else 0)
