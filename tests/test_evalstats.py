"""scripts/evalstats.py 的单测。

在仓库根目录跑：
    python -m pytest tests/test_evalstats.py -q
没装 pytest 的机器，比如 Mac，也能跑：
    python3 tests/test_evalstats.py

每个测试管一条规矩，测试名就是那条规矩。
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


def ep(task, reward):
    """一局的最小样子：load_results.py 读出来的每一行都有这两项。"""
    return {"task_id": task, "reward": reward}


# ---------- pass_hat_k(n, c, k) ----------


def test_pass_hat_k_all_success_is_one():
    assert st.pass_hat_k(8, 8, 1) == 1.0
    assert st.pass_hat_k(8, 8, 8) == 1.0


def test_pass_hat_k_one_failure_makes_pass8_zero():
    assert st.pass_hat_k(8, 7, 8) == 0.0
    assert math.isclose(st.pass_hat_k(8, 7, 1), 7 / 8)


def test_pass_hat_k_counts_combinations_not_power():
    # 8 次成 4 次：从 8 次里挑 2 次都成的概率是 C(4,2)/C(8,2) = 6/28，不是 (4/8)^2 = 0.25
    assert math.isclose(st.pass_hat_k(8, 4, 2), 6 / 28)
    assert math.isclose(st.pass_hat_k(8, 4, 4), 1 / 70)


def test_pass_hat_k_rejects_impossible_input():
    assert raises(ValueError, st.pass_hat_k, 8, 4, 9)  # k 比 n 大：挑不出 9 次
    assert raises(ValueError, st.pass_hat_k, 8, 9, 1)  # 成功次数比总次数多
    assert raises(ValueError, st.pass_hat_k, 8, 4, 0)  # k 至少是 1


# ---------- success_counts(episodes) ----------


def test_success_counts_per_task_n_and_c():
    eps = [ep("a", 1.0), ep("a", 0.0), ep("b", 1.0), ep("b", 1.0)]
    assert st.success_counts(eps) == {"a": (2, 1), "b": (2, 2)}


def test_success_counts_infrastructure_error_is_a_failure_that_stays_in_n():
    # 协议：infrastructure_error（reward 为 None）算失败，不从分母里拿掉
    eps = [ep("a", 1.0), ep("a", None), ep("a", 0.0)]
    assert st.success_counts(eps) == {"a": (3, 1)}


def test_success_counts_uses_tau2_tolerance():
    # tau2 判成功：reward 在 1 ± 1e-6 以内，见 tau2 源码 src/tau2/metrics/agent_metrics.py 的 is_successful。
    # 1 的上下两边，各放一个刚好在容差里面的、一个刚好在外面的：容差写大了、写小了、只管一边，都过不了
    inside = [1 - 5e-7, 1 + 5e-7, 1.0]
    outside = [1 - 2e-6, 1 + 2e-6, 0.999, 0.5]
    eps = [ep("a", r) for r in inside + outside]
    assert st.success_counts(eps) == {"a": (7, 3)}


# ---------- pass_k_curve(counts, ks) ----------


def test_pass_k_curve_averages_over_tasks():
    counts = {"a": (8, 8), "b": (8, 4), "c": (8, 0)}
    curve = st.pass_k_curve(counts, [1, 2, 8])
    assert set(curve) == {1, 2, 8}
    assert math.isclose(curve[1], (1 + 0.5 + 0) / 3)
    assert math.isclose(curve[2], (1 + 6 / 28 + 0) / 3)
    assert math.isclose(curve[8], 1 / 3)


def test_pass_k_curve_refuses_k_above_a_task_n():
    assert raises(ValueError, st.pass_k_curve, {"a": (8, 8), "b": (4, 4)}, [8])


def test_pass_k_curve_never_goes_up():
    rng = random.Random(1)
    counts = {f"t{i}": (8, rng.randint(0, 8)) for i in range(30)}
    curve = st.pass_k_curve(counts, list(range(1, 9)))
    assert all(curve[k] >= curve[k + 1] - 1e-12 for k in range(1, 8))


# ---------- task_groups(counts) ----------


def test_task_groups_split_by_success_count_in_input_order():
    counts = {"a": (8, 0), "b": (8, 3), "c": (8, 8), "d": (8, 1)}
    assert st.task_groups(counts) == {"all_fail": ["a"], "mixed": ["b", "d"], "all_pass": ["c"]}


# ---------- bootstrap_mean_ci(values, n_boot, alpha, seed) ----------


def test_bootstrap_mean_ci_point_is_the_plain_mean():
    m, lo, hi = st.bootstrap_mean_ci([0, 1, 1, 0.5], n_boot=2000, seed=0)
    assert math.isclose(m, 0.625)
    assert lo <= m <= hi


def test_bootstrap_mean_ci_constant_values_give_zero_width():
    m, lo, hi = st.bootstrap_mean_ci([0.75] * 20, n_boot=2000, seed=0)
    assert math.isclose(m, 0.75) and math.isclose(lo, 0.75) and math.isclose(hi, 0.75)


def test_bootstrap_mean_ci_same_seed_same_answer():
    rng = random.Random(2)
    v = [rng.random() for _ in range(40)]
    assert st.bootstrap_mean_ci(v, n_boot=3000, seed=7) == st.bootstrap_mean_ci(v, n_boot=3000, seed=7)


def test_bootstrap_mean_ci_width_matches_normal_approximation():
    # 40 道题，20 道 0、20 道 1：标准误 0.5/√40 ≈ 0.079，95% 区间半宽约 1.96 × 0.079 ≈ 0.155
    m, lo, hi = st.bootstrap_mean_ci([0] * 20 + [1] * 20, n_boot=20000, seed=0)
    assert abs((hi - lo) / 2 - 0.155) < 0.02


def test_bootstrap_mean_ci_smaller_confidence_is_narrower():
    v = [0] * 20 + [1] * 20
    _, lo95, hi95 = st.bootstrap_mean_ci(v, n_boot=20000, alpha=0.05, seed=0)
    _, lo80, hi80 = st.bootstrap_mean_ci(v, n_boot=20000, alpha=0.20, seed=0)
    assert hi80 - lo80 < hi95 - lo95


def test_bootstrap_mean_ci_more_tasks_is_narrower():
    _, lo10, hi10 = st.bootstrap_mean_ci([0] * 5 + [1] * 5, n_boot=20000, seed=0)
    _, lo40, hi40 = st.bootstrap_mean_ci([0] * 20 + [1] * 20, n_boot=20000, seed=0)
    assert hi40 - lo40 < 0.7 * (hi10 - lo10)


# ---------- paired_bootstrap_diff_ci(a, b, n_boot, alpha, seed) ----------


def test_paired_diff_is_b_minus_a():
    a = {"x": 0.25, "y": 0.5, "z": 1.0}
    b = {"x": 0.5, "y": 0.5, "z": 1.0}
    d, lo, hi = st.paired_bootstrap_diff_ci(a, b, n_boot=2000, seed=0)
    assert math.isclose(d, 0.25 / 3)
    assert lo <= d <= hi


def test_paired_swap_flips_the_sign():
    a = {"x": 0.0, "y": 0.5, "z": 1.0, "w": 0.25}
    b = {"x": 0.5, "y": 0.5, "z": 0.75, "w": 1.0}
    d1, _, _ = st.paired_bootstrap_diff_ci(a, b, n_boot=2000, seed=5)
    d2, _, _ = st.paired_bootstrap_diff_ci(b, a, n_boot=2000, seed=5)
    assert math.isclose(d1, -d2)


def paired_example():
    """40 道题，训练前后各是 8 次里成几次的成功率；各题涨跌不一，逐题的差有大有小。"""
    rng = random.Random(6)
    a, b = {}, {}
    for i in range(40):
        before = rng.randint(0, 8)
        after = min(8, max(0, before + rng.choice([-1, 0, 0, 1, 1, 2, 3])))
        a[f"t{i}"], b[f"t{i}"] = before / 8, after / 8
    return a, b


def normal_half_width(a, b, z):
    """正态近似的区间半宽：z × 逐题差的标准差 / √题数。

    重抽是从这批题本身里抽，标准差按这批题算，除以题数，不除以题数减 1。
    """
    d = [b[t] - a[t] for t in a]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / len(d))
    return z * sd / math.sqrt(len(d))


def test_paired_ci_width_matches_normal_approximation():
    # 95% 区间的半宽，要和正态近似 1.96 × 标准误对得上，差在 8% 以内。
    # 8% 的来历：重抽 20,000 次，随机误差约 1%；40 道题的百分位区间和正态近似差几个百分点。
    # 不重抽（宽度是 0）、两边各抽各的（宽一倍多）、两头各切 alpha（成了 90% 区间，窄约 16%），都过不了
    a, b = paired_example()
    d, lo, hi = st.paired_bootstrap_diff_ci(a, b, n_boot=20000, seed=0)
    assert lo < d < hi
    expect = normal_half_width(a, b, 1.96)
    assert abs((hi - lo) / 2 - expect) < 0.08 * expect


def test_paired_smaller_confidence_is_narrower_by_the_right_amount():
    # 95% 区间比 80% 区间宽多少：正态近似下是 1.96 ÷ 1.28 ≈ 1.53 倍。
    # 不管 alpha 是 1 倍；两头各切 alpha，就成了 90% 比 60%，约 1.95 倍
    a, b = paired_example()
    _, lo95, hi95 = st.paired_bootstrap_diff_ci(a, b, n_boot=20000, alpha=0.05, seed=0)
    _, lo80, hi80 = st.paired_bootstrap_diff_ci(a, b, n_boot=20000, alpha=0.20, seed=0)
    assert 1.35 < (hi95 - lo95) / (hi80 - lo80) < 1.75


def test_paired_requires_the_same_tasks():
    assert raises(ValueError, st.paired_bootstrap_diff_ci, {"x": 1.0, "y": 0.0}, {"x": 1.0, "z": 0.0})


def test_paired_constant_shift_gives_zero_width():
    # 每道题都恰好高 0.125：逐题的差处处相同，配对重抽怎么抽都是 0.125
    rng = random.Random(3)
    a = {f"t{i}": rng.choice([0.0, 0.125, 0.25, 0.5, 0.75]) for i in range(40)}
    b = {t: v + 0.125 for t, v in a.items()}
    d, lo, hi = st.paired_bootstrap_diff_ci(a, b, n_boot=2000, seed=0)
    for x in (d, lo, hi):
        assert math.isclose(x, 0.125, abs_tol=1e-9)


def test_paired_is_much_narrower_than_unpaired_when_tasks_differ():
    # 题和题差得远（有的总是 0、有的总是 1），训练前后同一道题却很像：配对把题的难易抵消掉
    rng = random.Random(4)
    a = {f"t{i}": rng.choice([0.0, 0.0, 0.25, 0.75, 1.0, 1.0]) for i in range(40)}
    b = {t: min(1.0, v + 0.125) for t, v in a.items()}
    _, lo, hi = st.paired_bootstrap_diff_ci(a, b, n_boot=4000, seed=0)
    # 不配对：两边各抽各的题，这里在测试里自己算
    keys = list(a)
    r = random.Random(0)
    diffs = sorted(
        sum(b[r.choice(keys)] for _ in keys) / len(keys) - sum(a[r.choice(keys)] for _ in keys) / len(keys)
        for _ in range(4000)
    )
    unpaired_width = diffs[3899] - diffs[100]
    assert hi - lo < 0.5 * unpaired_width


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
