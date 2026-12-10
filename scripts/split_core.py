import random
import re
from collections.abc import Iterable


_TASK_ID = re.compile(
    r"\[([^\[\]|\s]+)\]"
    r"([^\[\]|\s]+(?:\|[^\[\]|\s]+)*)"
    r"\[PERSONA:([^\[\]|\s]+)\]"
)


def parse_task_id(task_id: str) -> tuple[str, frozenset[str], str]:
    """
    拆开形如 [类别]故障|故障[PERSONA:画像] 的题号。
    :param task_id: 完整题号；格式不对时抛出 ValueError
    :return: (类别, 故障集合, 画像)，其中画像是原字符串，例如 "None"
    """
    match = _TASK_ID.fullmatch(task_id)
    if match is None:
        raise ValueError(f"题号格式不对：{task_id!r}")

    category, faults, persona = match.groups()
    return category, frozenset(faults.split("|")), persona


def fault_distance(faults_a: frozenset[str], faults_b: frozenset[str]) -> int:
    """
    计算只在一边出现的故障数。把一个故障换成另一个，距离是 2。
    :param faults_a: 第一道题的故障集合
    :param faults_b: 第二道题的故障集合
    :return: 两个集合的对称差大小
    """
    return len(faults_a ^ faults_b)


def min_distances(
    targets: Iterable[str],
    pool: Iterable[str],
    same_category: bool = False,
) -> dict[str, int | None]:
    """
    逐题找候选池中的最近邻，跳过题号完全相同的候选。
    :param targets: 要查最近距离的题号
    :param pool: 候选题号
    :param same_category: 为 True 时只比较同类题
    :return: 字典，题号 → 最近距离；没有候选时为 None
    """
    parsed_pool = [(task_id, parse_task_id(task_id)) for task_id in pool]
    distances = {}
    for target in targets:
        category, faults, _ = parse_task_id(target)
        distances[target] = min(
            (
                fault_distance(faults, other_faults)
                for other, (other_category, other_faults, _) in parsed_pool
                if other != target and (not same_category or category == other_category)
            ),
            default=None,
        )

    return distances


def twin_groups(task_ids: Iterable[str]) -> list[list[str]]:
    """
    按故障集合分组，不区分类别或画像。
    :param task_ids: 待分组的题号
    :return: 至少有两道不同题的组，组内按题号排序，组间按首题排序
    """
    by_faults = {}
    for task_id in sorted(set(task_ids)):
        _, faults, _ = parse_task_id(task_id)
        by_faults.setdefault(faults, []).append(task_id)

    groups = [group for group in by_faults.values() if len(group) >= 2]
    return sorted(groups, key=lambda group: group[0])


def stratified_sample(
    candidates: Iterable[str],
    counts: dict[str, int],
    seed: int,
) -> list[str]:
    """
    按类别无放回地抽题。候选先去重并按完整题号排序，
    各类按类名顺序共用同一个随机数生成器。
    :param candidates: 候选题号
    :param counts: 字典，类别 → 要抽的题数；候选不足时抛出 ValueError
    :param seed: 随机种子
    :return: 按题号排序的抽样结果
    """
    by_category = {}
    for task_id in sorted(set(candidates)):
        category, _, _ = parse_task_id(task_id)
        by_category.setdefault(category, []).append(task_id)

    rng = random.Random(seed)
    selected = []
    for category in sorted(counts):
        count = counts[category]
        available = by_category.get(category, [])
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"{category} 的抽样道数必须是非负整数：{count!r}")
        if count > len(available):
            raise ValueError(
                f"{category} 要抽 {count} 道，但只有 {len(available)} 道候选"
            )
        selected.extend(rng.sample(available, count))

    return sorted(selected)


def make_split(
    official: dict[str, list[str]],
    holdout_counts: dict[str, int],
    probe_counts: dict[str, int],
    seed: int,
) -> dict[str, list[str]]:
    """
    保留官方测试集、隔离测试题的双胞胎，再划出留出集和补摸清单。
    :param official: 从官方 split_tasks.json 读出的字典
    :param holdout_counts: 留出集各类别的题数
    :param probe_counts: 补摸清单各类别的题数
    :param seed: 留出集用这个种子，补摸清单用 seed + 1
    :return: test、quarantine、holdout、train_pool、probe 五份有序题号列表
    """
    full = set(official["full"])
    base = set(official["base"])
    test = set(official["test"])

    twins = set()
    quarantine = set()
    for group in twin_groups(full):
        twins.update(group)
        if test.intersection(group):
            quarantine.update(set(group) - test)

    # 留出题不能来自官方 base，也不能与全集中的任何题构成双胞胎。
    holdout = stratified_sample(
        full - base - test - twins, holdout_counts, seed
    )
    train_pool = full - test - quarantine - set(holdout)

    # 补摸是在训练池内选题，不把补摸题从训练池中移除。
    probe = stratified_sample(train_pool - base, probe_counts, seed + 1)
    return {
        "test": sorted(test),
        "quarantine": sorted(quarantine),
        "holdout": holdout,
        "train_pool": sorted(train_pool),
        "probe": probe,
    }
