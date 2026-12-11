import math
import random


def pass_hat_k(n: int, c: int, k: int) -> float:
    """
    从同一道题的 n 次尝试中无放回地挑 k 次，计算全对概率 C(c, k) / C(n, k)。
    :param n: 这道题的总尝试次数
    :param c: 其中成功的次数
    :param k: 挑选的次数，不要求在原记录中连续
    :return: k 次全对的概率
    """
    if k < 1 or k > n:
        raise ValueError("k 必须在 1 到 n 之间")
    if c < 0 or c > n:
        raise ValueError("c 必须在 0 到 n 之间")
    return math.comb(c, k) / math.comb(n, k)


def success_counts(episodes: list[dict]) -> dict[str, tuple[int, int]]:
    """
    按题统计总尝试次数和成功次数。
    :param episodes: 一局一行，每行至少有 task_id、reward
    :return: 字典，题号 → (总尝试次数, 成功次数)
    """
    counts = {}
    for episode in episodes:
        task_id = episode["task_id"]
        reward = episode["reward"]
        # None 表示没有有效奖励，算失败，但仍计入总尝试次数。
        is_success = reward is not None and abs(reward - 1.0) <= 1e-6
        total, success = counts.get(task_id, (0, 0))
        counts[task_id] = (total + 1, success + int(is_success))

    return counts


def pass_k_curve(counts: dict[str, tuple[int, int]], ks: list[int]) -> dict[int, float]:
    """
    对每个 k，先逐题计算 pass^k，再取各题的算术平均。
    :param counts: 字典，题号 → (总尝试次数, 成功次数)
    :param ks: 需要计算的 k 值列表；任意一题次数不足时，由 pass_hat_k 抛出 ValueError
    :return: 字典，k → 各题 pass^k 的平均值
    """
    probabilities = {}
    for k in ks:
        task_probabilities = [pass_hat_k(n, c, k) for n, c in counts.values()]
        probabilities[k] = sum(task_probabilities) / len(task_probabilities)

    return probabilities


def task_groups(counts: dict[str, tuple[int, int]]) -> dict[str, list[str]]:
    """
    按成功次数将题目分为全错、有成有败、全对三组，组内保持输入顺序。
    :param counts: 字典，题号 → (总尝试次数, 成功次数)
    :return: 字典，三个键 all_fail、mixed、all_pass，值为题号列表
    """
    groups = {"all_fail": [], "mixed": [], "all_pass": []}
    for task_id, (total, success) in counts.items():
        if success == 0:
            groups["all_fail"].append(task_id)
        elif success == total:
            groups["all_pass"].append(task_id)
        else:
            groups["mixed"].append(task_id)

    return groups


def bootstrap_mean_ci(
    values: list[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """
    按题有放回地重抽，每次抽取与原题数相同的成功率，计算平均值。
    将重抽平均值排序，取两端各 alpha / 2 处的值作为区间端点。
    :param values: 成功率列表，每道题一个数
    :param n_boot: 重抽次数
    :param alpha: 显著性水平，0.05 对应 95% 区间
    :param seed: 随机种子，相同输入和种子得到相同结果
    :return: (原始成功率的算术平均, 区间下界, 区间上界)
    """
    rng = random.Random(seed)
    mean = sum(values) / len(values)
    means = []
    for _ in range(n_boot):
        sample = rng.choices(values, k=len(values))
        means.append(sum(sample) / len(sample))

    means.sort()
    lower_idx = int((alpha / 2) * n_boot)
    upper_idx = int((1 - alpha / 2) * n_boot)
    return mean, means[lower_idx], means[upper_idx]


def paired_bootstrap_diff_ci(
    a: dict[str, float],
    b: dict[str, float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """
    按题配对重抽，计算 B 减 A 的平均差及百分位区间。
    每次有放回地抽取原题数个题号，两边使用相同的题号及重复次数。
    :param a: 训练前的结果，题号 → 成功率
    :param b: 训练后的结果，题号 → 成功率；题号集合必须与 a 相同
    :param n_boot: 重抽次数
    :param alpha: 显著性水平，0.05 对应 95% 区间
    :param seed: 随机种子，相同输入和种子得到相同结果
    :return: (原始逐题平均差 b − a, 区间下界, 区间上界)
    """
    only_a = set(a) - set(b)
    only_b = set(b) - set(a)
    if only_a or only_b:
        raise ValueError(f"题号不匹配：仅在 a 中的题号 {only_a}，仅在 b 中的题号 {only_b}")

    rng = random.Random(seed)
    task_ids = list(a)
    mean_diff = sum(b[t] - a[t] for t in task_ids) / len(task_ids)
    diffs = []
    for _ in range(n_boot):
        sample_keys = rng.choices(task_ids, k=len(task_ids))
        mean_a = sum(a[t] for t in sample_keys) / len(sample_keys)
        mean_b = sum(b[t] for t in sample_keys) / len(sample_keys)
        diffs.append(mean_b - mean_a)

    diffs.sort()
    lower_idx = int((alpha / 2) * n_boot)
    upper_idx = int((1 - alpha / 2) * n_boot)
    return mean_diff, diffs[lower_idx], diffs[upper_idx]


def stratified_paired_bootstrap_diff_ci(
    a: dict[str, float],
    b: dict[str, float],
    strata: dict[str, str],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """
    先在每层里计算逐题差 b − a 的平均值，再对各层的平均值取算术平均。
    每次只在层内有放回地重抽，抽取的题数与该层原题数相同。
    :param a: 训练前的结果，题号 → 成功率
    :param b: 训练后的结果，题号 → 成功率
    :param strata: 题号 → 层名；三个字典的题号必须完全相同
    :param n_boot: 重抽次数
    :param alpha: 显著性水平，0.05 对应 95% 区间
    :param seed: 随机种子，相同输入和种子得到相同结果
    :return: (各层等权的平均差, 区间下界, 区间上界)
    """
    if a.keys() != b.keys() or a.keys() != strata.keys():
        raise ValueError("题号不匹配：a、b 和 strata 的题号必须完全相同")
    if not a:
        raise ValueError("至少需要一道题才能计算平均差")

    # 先按题号配对算差，之后抽一个差值就等于同时抽中这道题的前后两次结果。
    diffs_by_stratum: dict[str, list[float]] = {}
    for task_id in sorted(a):
        stratum = strata[task_id]
        diffs_by_stratum.setdefault(stratum, []).append(b[task_id] - a[task_id])

    layer_means = [sum(diffs) / len(diffs) for diffs in diffs_by_stratum.values()]
    mean_diff = sum(layer_means) / len(layer_means)

    rng = random.Random(seed)
    boot_diffs = []
    for _ in range(n_boot):
        sample_means = []
        for diffs in diffs_by_stratum.values():
            sample = rng.choices(diffs, k=len(diffs))
            sample_means.append(sum(sample) / len(sample))
        boot_diffs.append(sum(sample_means) / len(sample_means))

    boot_diffs.sort()
    lower_idx = int((alpha / 2) * n_boot)
    upper_idx = int((1 - alpha / 2) * n_boot)
    return mean_diff, boot_diffs[lower_idx], boot_diffs[upper_idx]
