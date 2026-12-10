"""from_scratch/grpo_loss.py 与 from_scratch/kl_estimators.py 的单测：从零写的 GRPO 损失与 KL 估计器，和手算的数逐个对。

在仓库根目录跑：
    python -m pytest tests/test_grpo_loss.py -q
不用 pytest 也能跑，逐条打印：
    python tests/test_grpo_loss.py
只用 CPU，要装了 PyTorch 的环境（训练机上先 source ~/ai/setup/activate.sh tau2）。

测试把 from_scratch/ 加进 sys.path，按顶层模块 import grpo_loss 与 kl_estimators；
grpo_loss.py 引 KL 估计器时也按顶层模块引（import kl_estimators）。

每个测试管一条规矩，测试名就是那条规矩。期望值都写成字面数，旁边注明出自哪个能手算的小例子。
造数据守三条：全用 float64，梯度核到 1e-6；比率不取在 1 ± ε 的边界上；零方差组的奖励用 0、1。
token_logps 是可选的：grpo_loss.py 里没有这个函数时，那几条记「跳过」，不算失败。
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "from_scratch"))

import grpo_loss as gl  # noqa: E402
import kl_estimators as kl  # noqa: E402

TOL = 1e-6  # 梯度、损失、统计、KL 的容差
TOL_ADV = 1e-3  # 优势的容差。期望值照接口的口径出：组内标准差除以 n − 1，分母加 0.0001


class Skip(Exception):
    """可选的函数没写时抛它，下面的运行器记「跳过」。"""


def raises(exc, fn, *args, **kwargs):
    """fn 抛出 exc 就返回 True。不依赖 pytest，没装 pytest 也能跑。"""
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def f64(x):
    return torch.tensor(x, dtype=torch.float64)


def leaf(x):
    """带梯度的 float64 叶子张量：反传以后从 .grad 读梯度。"""
    return torch.tensor(x, dtype=torch.float64, requires_grad=True)


def spread(B, T):
    """一批量级正常、各不相同的 log 概率，每局的平均也不一样；4 局以内都在 −0.05 到 −0.84 之间。"""
    return [[-0.05 - 0.01 * ((7 * t + 3 * i) % 50) - 0.1 * i for t in range(T)] for i in range(B)]


def mask_of(lengths, T):
    """每局前 lengths[i] 个位置是模型写的（为 1），其余是补齐（为 0）。"""
    return f64([[1.0 if t < n else 0.0 for t in range(T)] for n in lengths])


def logps_from(old, ratios):
    """想要比率 r 时，logps 取 old_logps + ln r。"""
    return leaf([[o + math.log(r) for o, r in zip(ro, rr)] for ro, rr in zip(old, ratios)])


def run(logps, old_logps, advantages, mask, **kw):
    """调一次 grpo_loss 再反传，返回 (损失, 统计, 损失对 logps 的梯度)。"""
    loss, stats = gl.grpo_loss(logps, old_logps, f64(advantages), mask, **kw)
    loss.backward()
    grad = logps.grad if logps.grad is not None else torch.zeros_like(logps)
    return loss.item(), stats, grad


def _shape(x):
    return (len(x),) + _shape(x[0]) if isinstance(x, (list, tuple)) else ()


def _cells(x, idx=()):
    if isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _cells(v, idx + (i,))
    else:
        yield idx, x


def check_close(got, want, tol, rule):
    """逐个比 got（张量或数）和 want（同形状的嵌套元组或数），对不上就报哪条规矩没守、在哪个位置。"""
    if torch.is_tensor(got):
        got = got.detach().tolist()
    assert _shape(got) == _shape(want), f"{rule}：形状是 {_shape(got)}，应为 {_shape(want)}"
    for (idx, g), (_, w) in zip(_cells(got), _cells(want)):
        where = f"位置 {list(idx)} " if idx else ""
        assert math.isfinite(g) and abs(g - w) <= tol, f"{rule}：{where}得到 {g:.8g}，应为 {w:.8g}"


def expand(per_episode, lengths, T):
    """每局一个数，铺到这一局模型写的位置上；补齐的位置是 0。"""
    return [[v if t < n else 0.0 for t in range(T)] for v, n in zip(per_episode, lengths)]


# ---------- group_advantages ----------

# 手算表：一批放两组，num_generations = 8
REWARDS_TWO_GROUPS = (1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # 前 8 局：7 对 1 错
                      0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0)  # 后 8 局：4 对 4 错
# 再除以组内标准差。表里四舍五入是 +0.35、−2.47 与 ±0.94，这里多写两三位
ADV_TWO_GROUPS_SCALED = (0.35345, 0.35345, -2.47417, 0.35345, 0.35345, 0.35345, 0.35345, 0.35345,
                         -0.93524, 0.93524, 0.93524, -0.93524, 0.93524, -0.93524, -0.93524, 0.93524)
# 只减组内平均：表里的 +0.125、−0.875 与 ±0.5
ADV_TWO_GROUPS_UNSCALED = (0.125, 0.125, -0.875, 0.125, 0.125, 0.125, 0.125, 0.125,
                           -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, -0.5, 0.5)
# num_generations = 4：全对一组、全错一组、2 对 2 错一组。前两组奖励全同，是零方差组
REWARDS_ZERO_VARIANCE = (1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
ADV_ZERO_VARIANCE_GROUPS = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # 「零方差组」：组内奖励全同，优势全 0


def test_advantages_divide_by_group_std_n_minus_1_plus_0001():
    rule = "优势 =（奖励 − 组内平均）÷（组内标准差 + 0.0001），标准差除以 n − 1，相邻 8 局一组、各算各的"
    check_close(gl.group_advantages(f64(REWARDS_TWO_GROUPS), 8), ADV_TWO_GROUPS_SCALED, TOL_ADV, rule)
    check_close(gl.group_advantages(f64(REWARDS_TWO_GROUPS), 8, scale=True), ADV_TWO_GROUPS_SCALED, TOL_ADV, rule)


def test_advantages_without_scale_only_subtract_group_mean():
    got = gl.group_advantages(f64(REWARDS_TWO_GROUPS), 8, scale=False)
    check_close(got, ADV_TWO_GROUPS_UNSCALED, TOL_ADV, "scale=False 时优势 = 奖励 − 组内平均，相邻 8 局一组、各算各的")


def test_zero_variance_group_advantages_are_zero_not_nan():
    for scale in (True, False):
        adv = gl.group_advantages(f64(REWARDS_ZERO_VARIANCE), 4, scale=scale)
        assert all(math.isfinite(a) for a in adv.tolist()), f"优势里不能出 NaN 或无穷（scale={scale}）：{adv.tolist()}"
        check_close(adv[:8], ADV_ZERO_VARIANCE_GROUPS, TOL, f"零方差组（奖励全同）的优势全是 0（scale={scale}）")


def test_advantages_reject_bad_group_size():
    assert raises(ValueError, gl.group_advantages, f64([1.0, 0.0, 1.0]), 2), "局数不是 num_generations 的整数倍时要抛 ValueError"
    assert raises(ValueError, gl.group_advantages, f64([1.0, 0.0, 1.0, 0.0]), 1), "num_generations < 2 时要抛 ValueError"


# ---------- grpo_loss：返回值与参数 ----------


def small_batch():
    """两局、各 3 个位置，第 1 局最后一个位置 mask 为 0；比率都在 [0.8, 1.2] 里面。返回 (logps, old_logps, mask)。"""
    old = ((-0.6, -1.2, -0.3), (-0.9, -0.4, -2.0))
    logps = logps_from(old, ((1.1, 0.9, 1.05), (0.95, 1.15, 1.0)))
    return logps, f64(old), f64([[1, 1, 1], [1, 1, 0]])


def test_grpo_loss_returns_scalar_loss_and_float_stats():
    logps, old, mask = small_batch()
    loss, stats = gl.grpo_loss(logps, old, f64([1.0, -1.0]), mask)
    assert torch.is_tensor(loss) and loss.dim() == 0, "loss 要是标量张量"
    assert loss.requires_grad, "loss 要带梯度"
    keys = {"low_mean", "high_mean", "region_mean"}
    assert keys <= set(stats), f"stats 要有 low_mean、high_mean、region_mean，现在是 {sorted(stats)}"
    ref = f64([[-0.5, -1.0, -0.6], [-1.1, -0.2, -1.5]])
    _, stats_kl = gl.grpo_loss(logps, old, f64([1.0, -1.0]), mask, beta=0.04, ref_logps=ref)
    assert keys | {"kl"} <= set(stats_kl), f"beta > 0 时 stats 还要有 kl，现在是 {sorted(stats_kl)}"
    for k, v in list(stats.items()) + list(stats_kl.items()):
        assert isinstance(v, float), f"stats 的值要是不带梯度的 Python float：{k} 是 {type(v).__name__}"


def test_options_after_mask_are_keyword_only():
    logps, old, mask = small_batch()
    assert raises(TypeError, gl.grpo_loss, logps, old, f64([1.0, -1.0]), mask, 0.2), "grpo_loss 在 mask 之后的参数只许按名字传"
    assert raises(TypeError, gl.group_advantages, f64([1.0, 0.0]), 2, False), "group_advantages 的 scale 只许按名字传"
    if hasattr(gl, "token_logps"):  # 可选，写了才查
        logits, ids = torch.zeros(1, 2, 3, dtype=torch.float64), torch.tensor([[0, 1]])
        assert raises(TypeError, gl.token_logps, logits, ids, 2.0), "token_logps 的 temperature 只许按名字传"


def test_unknown_loss_type_is_rejected():
    logps, old, mask = small_batch()
    for bad in ("bnpo", "dr_grpo"):
        assert raises(ValueError, gl.grpo_loss, logps, old, f64([1.0, -1.0]), mask, loss_type=bad), (
            f'loss_type 只认 "grpo"、"dapo"，{bad!r} 要抛 ValueError'
        )


def test_positive_beta_requires_ref_logps():
    logps, old, mask = small_batch()
    assert raises(ValueError, gl.grpo_loss, logps, old, f64([1.0, -1.0]), mask, beta=0.1), (
        "beta > 0 却没给 ref_logps 时要抛 ValueError"
    )


def test_zero_beta_ignores_ref_logps():
    results = []
    for kw in ({}, {"ref_logps": f64([[-3.0, 0.5, -1.0], [0.2, -2.5, -0.7]])}):
        logps, old, mask = small_batch()
        loss, stats, grad = run(logps, old, (1.0, -1.0), mask, **kw)
        assert "kl" not in stats, f"beta = 0 时 stats 里不该有 kl（{'给了' if kw else '没给'} ref_logps）"
        results.append((loss, grad))
    check_close(results[1][0], results[0][0], TOL, "beta = 0 时不看 ref_logps：给不给，损失都一样")
    check_close(results[1][1], results[0][1].tolist(), TOL, "beta = 0 时不看 ref_logps：给不给，梯度都一样")


# ---------- grpo_loss：两种汇总的系数（比率为 1） ----------

# 两局的小例子：成功局写了 200 个 token、优势 +1；失败局 50 个、优势 −1。补齐到 T = 200
LENGTHS_200_50 = (200, 50)
ADV_200_50 = (1.0, -1.0)
# 比率为 1 时，模型写的每个 token 的梯度 = −系数 × 优势；补齐的位置是 0。
# 系数："dapo" 两局都是 1/250；"grpo" 是 1/400、1/100
GRAD_200_50 = {"dapo": (-0.004, 0.004), "grpo": (-0.0025, 0.01)}
LOSS_200_50 = {"dapo": -0.6, "grpo": 0.0}  # 两种汇总方式各自手算
# 手算例 3：三局写了 300、100、100 个 token，优势 +1、+1、−2。补齐到 T = 300
LENGTHS_EX3 = (300, 100, 100)
ADV_EX3 = (1.0, 1.0, -2.0)
# 系数手算："dapo" 1/500；"grpo" 1/900、1/300、1/300
GRAD_EX3 = {"dapo": (-0.002, -0.002, 0.004), "grpo": (-0.00111111, -0.00333333, 0.00666667)}
LOSS_EX3 = {"dapo": -0.4, "grpo": 0.0}  # 算法同上面那两局


def coef_case(lengths, adv, loss_type, old_mode):
    """old_mode 为 "same" 时把 logps 本身当 old_logps 传，为 "none" 时传 None。两种都表示比率是 1。"""
    T = max(lengths)
    logps = leaf(spread(len(lengths), T))
    old = logps if old_mode == "same" else None
    return run(logps, old, adv, mask_of(lengths, T), loss_type=loss_type)


def coef_cases():
    """两局的例子与手算例 3：(局长, 优势, 每局的梯度, 损失)。"""
    return ((LENGTHS_200_50, ADV_200_50, GRAD_200_50, LOSS_200_50),
            (LENGTHS_EX3, ADV_EX3, GRAD_EX3, LOSS_EX3))


def test_dapo_gradient_is_minus_advantage_over_batch_token_count():
    for lengths, adv, grads, losses in coef_cases():
        loss, stats, grad = coef_case(lengths, adv, "dapo", "same")
        rule = f'"dapo"：模型写的每个 token 系数都是 1/这一批 mask 为 1 的 token 总数（局长 {lengths}）'
        check_close(grad, expand(grads["dapo"], lengths, max(lengths)), TOL, rule)
        check_close(loss, losses["dapo"], TOL, rule + "，损失值")
        check_close(stats["region_mean"], 0.0, TOL, "比率都是 1 时没有 token 被裁")


def test_grpo_gradient_is_minus_advantage_over_episodes_times_own_length():
    for lengths, adv, grads, losses in coef_cases():
        loss, stats, grad = coef_case(lengths, adv, "grpo", "same")
        rule = f'"grpo"：每局先除以自己的 token 数、再对局平均，系数是 1/(局数 × 本局 token 数)（局长 {lengths}）'
        check_close(grad, expand(grads["grpo"], lengths, max(lengths)), TOL, rule)
        check_close(loss, losses["grpo"], TOL, rule + "，损失值")
        check_close(stats["region_mean"], 0.0, TOL, "比率都是 1 时没有 token 被裁")


def test_old_logps_none_means_current_logps_as_constant():
    for loss_type in ("dapo", "grpo"):
        loss, stats, grad = coef_case(LENGTHS_200_50, ADV_200_50, loss_type, "none")
        rule = f'old_logps=None 表示与 logps 相同、不带梯度（loss_type="{loss_type}"）'
        check_close(grad, expand(GRAD_200_50[loss_type], LENGTHS_200_50, 200), TOL, rule)
        check_close(loss, LOSS_200_50[loss_type], TOL, rule + "，损失值")
        check_close(stats["region_mean"], 0.0, TOL, rule + "，比率都是 1、没有 token 被裁")


def test_old_logps_never_receives_gradient():
    logps, _, mask = small_batch()
    old = leaf([[-0.6, -1.2, -0.3], [-0.9, -0.4, -2.0]])  # 故意让它带梯度
    loss, _ = gl.grpo_loss(logps, old, f64([1.0, -1.0]), mask)
    loss.backward()
    assert old.grad is None or float(old.grad.abs().max()) == 0.0, "old_logps 一律当常数，梯度不能传回它"


def test_two_aggregations_agree_on_equal_lengths_and_differ_otherwise():
    """各局一样长时，两种汇总给出同一个损失；长短不一时不同。具体的数归上面几条管。"""
    old = ((-0.5, -1.0, -0.8), (-1.2, -0.3, -0.6))
    ratios = ((1.05, 0.95, 1.1), (0.9, 1.08, 0.97))

    def both(mask_rows):
        return {lt: run(logps_from(old, ratios), f64(old), (0.5, -1.5), f64(mask_rows), loss_type=lt)[0]
                for lt in ("grpo", "dapo")}

    same = both([[1, 1, 1], [1, 1, 1]])
    assert abs(same["grpo"] - same["dapo"]) <= TOL, f"各局一样长时两种汇总该相同：{same}"
    diff = both([[1, 1, 1], [1, 0, 0]])
    assert abs(diff["grpo"] - diff["dapo"]) > 1e-3, f"各局长短不一时两种汇总该不同：{diff}"


# ---------- grpo_loss：裁剪只拦做过头的 ----------

ADV_PLUS_MINUS = (1.0, -1.0)  # 第 0 局优势 +1，第 1 局优势 −1
# 四种情形的表，ε = 0.2：每种优势符号各三个 token，比率低于、落在、高于 [0.8, 1.2]
OLD_FOUR_CASES = ((-1.0, -0.5, -2.0), (-0.8, -1.5, -0.3))
RATIO_FOUR_CASES = ((0.7, 1.0, 1.5), (0.6, 1.0, 1.3))
# 6 个 token 都是模型写的，"dapo" 下系数 1/6。梯度和损失照上表手算
GRAD_FOUR_CASES = ((-0.11666667, -0.16666667, 0.0), (0.0, 0.16666667, 0.21666667))
LOSS_FOUR_CASES = 0.03333333
# epsilon = 0.1，范围 [0.9, 1.1]：每局一个比率在范围里、一个在范围外。系数 1/4，算法同上
OLD_EPS_01 = ((-0.4, -1.2), (-0.9, -0.6))
RATIO_EPS_01 = ((1.05, 1.15), (0.95, 0.85))
GRAD_EPS_01 = ((-0.2625, 0.0), (0.2375, 0.0))
LOSS_EPS_01 = -0.075
# epsilon = 0.2、epsilon_high = 0.28，范围 [0.8, 1.28]：两局各有一个比率 1.25，落在放宽出来的 (1.2, 1.28] 里。
# 系数 1/6，算法同上
OLD_EPS_HIGH = ((-0.7, -1.1, -0.2), (-1.3, -0.6, -0.9))
RATIO_EPS_HIGH = ((1.25, 1.35, 0.75), (0.75, 1.25, 0.85))
GRAD_EPS_HIGH = ((-0.20833333, 0.0, -0.125), (0.0, 0.20833333, 0.14166667))
LOSS_EPS_HIGH = -0.06333333


def test_clip_stops_gradient_only_for_tokens_that_overshot():
    loss, _, grad = run(logps_from(OLD_FOUR_CASES, RATIO_FOUR_CASES), f64(OLD_FOUR_CASES), ADV_PLUS_MINUS, f64([[1] * 3] * 2))
    check_close(grad, GRAD_FOUR_CASES, TOL, "裁剪只拦做过头的 token：四种情形里，该拦的梯度是 0，不该拦的照常")
    check_close(loss, LOSS_FOUR_CASES, TOL, "裁剪只拦做过头的 token：四种情形里，按 \"dapo\" 汇总的损失值")


def test_clip_range_follows_epsilon():
    loss, _, grad = run(logps_from(OLD_EPS_01, RATIO_EPS_01), f64(OLD_EPS_01), ADV_PLUS_MINUS, f64([[1] * 2] * 2),
                        epsilon=0.1)
    check_close(grad, GRAD_EPS_01, TOL, "裁剪范围随 epsilon 变：epsilon=0.1 时是 [0.9, 1.1]")
    check_close(loss, LOSS_EPS_01, TOL, "裁剪范围随 epsilon 变，损失值")


def test_epsilon_high_widens_only_the_upper_bound():
    loss, _, grad = run(logps_from(OLD_EPS_HIGH, RATIO_EPS_HIGH), f64(OLD_EPS_HIGH), ADV_PLUS_MINUS, f64([[1] * 3] * 2),
                        epsilon_high=0.28)
    check_close(grad, GRAD_EPS_HIGH, TOL, "epsilon_high 只放宽上界：范围是 [1 − epsilon, 1 + epsilon_high] = [0.8, 1.28]")
    check_close(loss, LOSS_EPS_HIGH, TOL, "epsilon_high 只放宽上界，损失值")


# ---------- grpo_loss：遮罩 ----------


def test_masked_positions_get_no_gradient_and_do_not_change_loss():
    """mask 为 0 的位置（补齐、工具返回）：梯度是 0；把那里的 log 概率改成别的有限数，损失和别处的梯度都不变。

    改成的数取量级正常的：太大会让比率溢出成无穷，乘 0 得 NaN。beta > 0 时再查一遍。
    """
    mask = f64([[1, 1, 0, 1], [1, 0, 0, 0]])  # 第 0 局中间一个位置是工具返回的，第 1 局后面是补齐
    base = {"logps": [[-0.5, -1.0, -0.2, -0.7], [-0.9, -3.0, -0.1, -1.4]],
            "old": [[-0.55, -0.95, -0.6, -0.75], [-0.8, -2.0, -0.4, -0.3]],
            "ref": [[-0.6, -0.8, -1.0, -0.9], [-1.1, -0.5, -2.2, -0.6]]}
    changed = {"logps": [[-0.5, -1.0, 0.3, -0.7], [-0.9, -5.0, 0.8, -0.2]],  # 只改 mask 为 0 的位置
               "old": [[-0.55, -0.95, -2.2, -0.75], [-0.8, -1.0, -1.5, 1.1]],
               "ref": [[-0.6, -0.8, 1.5, -0.9], [-1.1, -4.0, 0.0, -2.5]]}
    masked = [(0, 2), (1, 1), (1, 2), (1, 3)]
    for lt in ("dapo", "grpo"):
        for beta in (0.0, 0.2):
            rule = f'mask 为 0 的位置不进损失（loss_type="{lt}"，beta={beta}）'
            res = []
            for v in (base, changed):
                kw = {"loss_type": lt, "beta": beta, **({"ref_logps": f64(v["ref"])} if beta > 0 else {})}
                res.append(run(leaf(v["logps"]), f64(v["old"]), (0.5, -1.5), mask, **kw))
            for _, _, grad in res:
                for i, t in masked:
                    check_close(grad[i][t].item(), 0.0, TOL, rule + f"：位置 [{i}, {t}] 的梯度是 0")
            check_close(res[1][0], res[0][0], TOL, rule + "：改那里的 log 概率，损失不变")
            check_close(res[1][2], res[0][2].tolist(), TOL, rule + "：改那里的 log 概率，别处的梯度不变")


# ---------- grpo_loss：KL 进损失 ----------

KL_BETA = 0.1
KL_D = 0.5  # d = logps − ref_logps
MASK_KL = ((1, 1, 1), (1, 0, 0))  # 两局各写了 3、1 个 token
# 比率为 1，优势 +1、−1；每个位置上参考的 log 概率都比当前的低 0.5。系数 "dapo" 1/4；"grpo" 1/6、1/2。
# 梯度和损失照 k3 的定义与两种汇总方式手算
GRAD_KL = {"dapo": ((-0.24016327, -0.24016327, -0.24016327), (0.25983673, 0.0, 0.0)),
           "grpo": ((-0.16010884, -0.16010884, -0.16010884), (0.51967347, 0.0, 0.0))}
LOSS_KL = {"dapo": -0.48934693, "grpo": 0.01065307}


def test_kl_term_vanishes_when_ref_equals_current():
    logps0, old0, mask = small_batch()
    loss0, _, grad0 = run(logps0, old0, (1.0, -1.0), mask)
    logps, old, mask = small_batch()
    loss, stats, grad = run(logps, old, (1.0, -1.0), mask, beta=KL_BETA, ref_logps=logps.detach().clone())
    rule = "参考值等于当前值时，KL 项与它的梯度都是 0"
    check_close(loss, loss0, TOL, rule + "：损失和 beta = 0 时一样")
    check_close(grad, grad0.tolist(), TOL, rule + "：梯度和 beta = 0 时一样")
    check_close(stats["kl"], 0.0, TOL, rule + "：stats 里的 kl 是 0")


def test_kl_adds_beta_times_k3_per_token_before_aggregation():
    for lt in ("dapo", "grpo"):
        logps = leaf(spread(2, 3))
        ref = f64([[v - KL_D for v in row] for row in spread(2, 3)])
        loss, _, grad = run(logps, logps, ADV_PLUS_MINUS, f64(MASK_KL), loss_type=lt, beta=KL_BETA, ref_logps=ref)
        rule = f'每个 token 的损失加 beta × k3（k3 不乘比率），再按 loss_type="{lt}" 汇总'
        check_close(grad, GRAD_KL[lt], TOL, rule)
        check_close(loss, LOSS_KL[lt], TOL, rule + "，损失值")


# ---------- grpo_loss：零方差组不出梯度，却占着分母 ----------

# B = T = 4。前两局是零方差组（优势 0），各写了 4、2 个 token；后两局优势 +1、−1，各写了 3、1 个。比率为 1
MASK_ZERO_VAR = ((1, 1, 1, 1), (1, 1, 0, 0), (1, 1, 1, 0), (1, 0, 0, 0))
ADV_ZERO_VAR = (0.0, 0.0, 1.0, -1.0)
# "dapo"：token 总数 10 算上零方差组的 6 个，系数 1/10；"grpo"：局数 4 算上零方差组，系数 1/(4×3)、1/(4×1)
GRAD_ZERO_VAR = {
    "dapo": ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (-0.1, -0.1, -0.1, 0.0), (0.1, 0.0, 0.0, 0.0)),
    "grpo": ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (-0.08333333, -0.08333333, -0.08333333, 0.0), (0.25, 0.0, 0.0, 0.0)),
}
LOSS_ZERO_VAR = {"dapo": -0.2, "grpo": 0.0}  # 比率为 1，照两种汇总方式手算
# "dapo"、beta = 0.1，参考的 log 概率比当前的低 0.5（同上面 KL 那几条）：零方差组只剩 KL 的梯度，算法同上
GRAD_ZERO_VAR_KL = ((0.00393469, 0.00393469, 0.00393469, 0.00393469), (0.00393469, 0.00393469, 0.0, 0.0),
                    (-0.09606531, -0.09606531, -0.09606531, 0.0), (0.10393469, 0.0, 0.0, 0.0))


def test_zero_variance_episodes_get_no_gradient_but_count_in_denominator():
    """零方差组的优势全是 0（上面 group_advantages 那条管），这里查它在损失里的样子：

    不出梯度，却占着分母——"dapo" 下它的 token 算进总数，"grpo" 下它算进局数。这正是 DAPO 动态采样的动机。
    beta > 0 时它只剩 KL 的梯度。
    """
    for lt in ("dapo", "grpo"):
        logps = leaf(spread(4, 4))
        loss, _, grad = run(logps, logps, ADV_ZERO_VAR, f64(MASK_ZERO_VAR), loss_type=lt)
        rule = f'零方差组不出梯度，却算在分母里（loss_type="{lt}"）'
        check_close(grad, GRAD_ZERO_VAR[lt], TOL, rule)
        check_close(loss, LOSS_ZERO_VAR[lt], TOL, rule + "，损失值")
    logps = leaf(spread(4, 4))
    ref = f64([[v - KL_D for v in row] for row in spread(4, 4)])
    _, _, grad = run(logps, logps, ADV_ZERO_VAR, f64(MASK_ZERO_VAR), beta=KL_BETA, ref_logps=ref)
    check_close(grad, GRAD_ZERO_VAR_KL, TOL, "beta > 0 时零方差组只剩 KL 的梯度")


# ---------- grpo_loss：统计 ----------

# 手算例 2 的四个 token：①② 优势 +1、比率 1.5、0.7；③④ 优势 −1、比率 0.6、1.1。
# 每局再加一个比率越界、mask 为 0 的 token（每行第 3 个），它不进分子也不进分母
RATIO_EX2 = ((1.5, 0.7, 1.5), (0.6, 1.1, 0.6))
MASK_EX2 = ((1, 1, 0), (1, 1, 0))
STATS_EX2 = {"high_mean": 0.25, "low_mean": 0.25, "region_mean": 0.5}  # 手算值
# epsilon = 0.1、epsilon_high = 0.3，范围 [0.9, 1.3]；6 个 token 都是模型写的
RATIO_STATS_EPS = ((1.25, 1.4, 0.85), (0.85, 0.95, 1.4))
STATS_EPS = {"high_mean": 0.16666667, "low_mean": 0.16666667, "region_mean": 0.33333333}  # 6 个 token：1/6、1/6、2/6
# 第 0 局是 KL 小例子里的甲乙丙三个 token；第 1 局一个两边相同的 token（d = 0），后两个位置 mask 为 0、d 很大
P_STATS_NOW = ((0.6, 0.25, 0.15), (0.4, 0.9, 0.05))
P_STATS_REF = ((0.5, 0.3, 0.2), (0.4, 0.02, 0.8))
MASK_STATS_KL = ((1, 1, 1), (1, 0, 0))
STATS_KL = 0.01974615  # mask 为 1 的 4 个 token 上 k3 的平均：(0.0156549 + 0.0176784 + 0.0456513 + 0)/4


def test_stats_count_only_tokens_blocked_by_the_clip():
    old = ((-0.4, -0.9, -1.3), (-0.2, -1.6, -0.7))
    for lt in ("dapo", "grpo"):
        _, stats, _ = run(logps_from(old, RATIO_EX2), f64(old), ADV_PLUS_MINUS, f64(MASK_EX2), loss_type=lt)
        for k, want in STATS_EX2.items():
            check_close(stats[k], want, TOL, f"{k} 是 mask 为 1 的 token 里被裁剪拦住的占比（手算例 2）")


def test_stats_follow_epsilon_and_epsilon_high():
    old = ((-0.3, -1.0, -0.6), (-1.4, -0.5, -0.8))
    _, stats, _ = run(logps_from(old, RATIO_STATS_EPS), f64(old), ADV_PLUS_MINUS, f64([[1] * 3] * 2),
                      epsilon=0.1, epsilon_high=0.3)
    for k, want in STATS_EPS.items():
        check_close(stats[k], want, TOL, f"{k}：下界用 1 − epsilon，上界用 1 + epsilon_high")


def test_stats_kl_is_k3_mean_over_mask_only_when_beta_positive():
    lp = [[math.log(p) for p in row] for row in P_STATS_NOW]
    ref = f64([[math.log(p) for p in row] for row in P_STATS_REF])
    logps = leaf(lp)
    _, stats, _ = run(logps, logps, ADV_PLUS_MINUS, f64(MASK_STATS_KL), beta=0.04, ref_logps=ref)
    assert "kl" in stats, "beta > 0 时 stats 里要有 kl"
    check_close(stats["kl"], STATS_KL, TOL, "stats 的 kl 是 mask 为 1 的 token 上 k3 的平均")
    logps = leaf(lp)
    _, stats, _ = run(logps, logps, ADV_PLUS_MINUS, f64(MASK_STATS_KL))
    assert "kl" not in stats, "beta = 0 时 stats 里不该有 kl"


# ---------- kl_estimators ----------

# 第 0 行是 KL 小例子：现在的概率 0.6、0.25、0.15，参考的 0.5、0.3、0.2。
# 第 1 行是差得远的一对（0.9 对 0.5、0.1 对 0.5），再加一个两边相同的（0.4 对 0.4）。
P_NOW = ((0.6, 0.25, 0.15), (0.9, 0.1, 0.4))
P_REF = ((0.5, 0.3, 0.2), (0.5, 0.5, 0.4))
# 第 0 行对得上手算的表，表里四舍五入是：k1 +0.182、−0.182、−0.288；k2 0.0166、0.0166、0.0414；
# k3 0.0157、0.0177、0.0457
K1 = ((0.18232156, -0.18232156, -0.28768207), (0.58778666, -1.60943791, 0.0))
K2 = ((0.01662058, 0.01662058, 0.04138049), (0.17274658, 1.2951452, 0.0))
K3 = ((0.01565489, 0.01767844, 0.04565126), (0.14334222, 2.39056209, 0.0))
# 按现在的概率加权平均，是精确期望，不抽样。真 KL：小例子那对 ≈ 0.0207；差得远的一对照 KL 的定义手算
DIST_LESSON = ((0.6, 0.25, 0.15), (0.5, 0.3, 0.2))  # (现在的, 参考的)
DIST_FAR = ((0.9, 0.1), (0.5, 0.5))
EXPECT_TABLE = {"k1": 0.02066023, "k2": 0.02033456, "k3": 0.02066023}  # 小例子表里「按现在的概率平均」一行：0.0207、0.0203、0.0207
EXPECT_FAR = {"k1": 0.36806421, "k2": 0.28498644, "k3": 0.36806421}  # k1、k3 等于真 KL 0.3681；k2 偏低约 23%
D_GRID = (-5.0, -2.0, -0.5, -0.01, 0.0, 0.01, 0.5, 2.0, 5.0)  # 当 logps 传进去，ref_logps 取 0，d 就是这些数


def test_kl_estimators_match_lesson_table_elementwise():
    lp = f64([[math.log(p) for p in row] for row in P_NOW])
    lr = f64([[math.log(p) for p in row] for row in P_REF])
    for name, fn, want in (("k1", kl.kl_k1, K1), ("k2", kl.kl_k2, K2), ("k3", kl.kl_k3, K3)):
        check_close(fn(lp, lr), want, TOL, f"{name} 逐元素算、形状不变，第 0 行和小例子的表对得上")


def test_kl_estimators_exact_expectations():
    """按现在的概率加权求精确期望，不抽样：每个 token 的 d 喂进去，按现在的概率加权求和，结果是确定的。"""
    for (now, ref), want in ((DIST_LESSON, EXPECT_TABLE), (DIST_FAR, EXPECT_FAR)):
        p = f64(now)
        for name, fn in (("k1", kl.kl_k1), ("k2", kl.kl_k2), ("k3", kl.kl_k3)):
            got = float((p * fn(p.log(), f64(ref).log())).sum())
            check_close(got, want[name], TOL, f"{name} 按现在的概率加权的期望（现在的 {now}，参考的 {ref}）")


def test_k2_k3_never_negative_and_zero_at_d_zero():
    d = f64(D_GRID)
    for name, fn in (("k2", kl.kl_k2), ("k3", kl.kl_k3)):
        vals = fn(d, torch.zeros_like(d)).tolist()
        assert all(math.isfinite(v) and v >= 0 for v in vals), f"{name} 逐个都不小于 0：d = {D_GRID} 时得到 {vals}"
        check_close(vals[D_GRID.index(0.0)], 0.0, TOL, f"{name}：两边相同（d = 0）时是 0")


# ---------- token_logps（可选） ----------


def need_token_logps():
    """可选的 token_logps 没写时，这几条记「跳过」。"""
    if not hasattr(gl, "token_logps"):
        msg = "grpo_loss.py 里没有 token_logps（可选）"
        if "pytest" in sys.modules:
            import pytest

            pytest.skip(msg)
        raise Skip(msg)
    return gl.token_logps


def logits_of(weights):
    """logits 取权重的对数，算出来的概率就是 权重 ÷ 权重和。"""
    return f64(weights).log()


# 两局，各 3 个位置，词表 3 个 token。最后一个位置的 logits 用不上
WEIGHTS_SHIFT = (((1, 3, 1), (2, 1, 2), (7, 1, 5)),
                 ((2, 2, 6), (1, 1, 2), (1, 7, 5)))
IDS_SHIFT = ((2, 1, 0), (1, 2, 0))
LOGPS_SHIFT = ((-0.51082562, -0.91629073), (-0.51082562, -1.38629436))  # ln(3/5)、ln(2/5)；ln(6/10)、ln(1/4)
# logits = ln(1, 9, 1)：温度 1 时概率 9/11；除以温度 2 等于权重开平方 (1, 3, 1)，概率 3/5
WEIGHTS_TEMP = (((1, 9, 1), (1, 1, 1)),)
IDS_TEMP = ((0, 1),)
LOGPS_TEMP = {1.0: ((-0.2006707,),), 2.0: ((-0.51082562,),)}  # ln(9/11)；ln(3/5)


def test_token_logps_scores_the_next_token():
    got = need_token_logps()(logits_of(WEIGHTS_SHIFT), torch.tensor(IDS_SHIFT))
    check_close(got, LOGPS_SHIFT, TOL, "第 t 个位置的 logits 给第 t + 1 个 token 打分")


def test_token_logps_divides_logits_by_temperature():
    tl = need_token_logps()
    for temperature, want in LOGPS_TEMP.items():
        got = tl(logits_of(WEIGHTS_TEMP), torch.tensor(IDS_TEMP), temperature=temperature)
        check_close(got, want, TOL, f"logits 先除以 temperature 再算 log 概率（temperature={temperature}）")


def test_token_logps_is_one_position_shorter():
    tl = need_token_logps()
    logits = torch.linspace(-2.0, 2.0, 3 * 5 * 7, dtype=torch.float64).reshape(3, 5, 7)
    ids = torch.tensor([[(3 * i + 2 * t) % 7 for t in range(5)] for i in range(3)])
    got = tl(logits, ids)
    assert tuple(got.shape) == (3, 4), f"输入 (B, L) = (3, 5) 时输出要是 (B, L − 1) = (3, 4)，现在是 {tuple(got.shape)}"
    assert all(v <= 0 for v in got.flatten().tolist()), "log 概率不会大于 0"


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
