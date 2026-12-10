import torch

from kl_estimators import kl_k3


def group_advantages(
    rewards: torch.Tensor,
    num_generations: int,
    *,
    scale: bool = True,
) -> torch.Tensor:
    """
    相邻 num_generations 局为一组，把每局奖励减去本组平均。
    :param rewards: 每局一个浮点奖励，形状 (B,)
    :param num_generations: 每组局数，至少为 2，且必须能整除 B
    :param scale: 为 True 时，再除以组内样本标准差加 0.0001
    :return: 每局一个优势，顺序不变，形状 (B,)
    """
    if rewards.ndim != 1:
        raise ValueError("rewards 必须是一维张量")
    if num_generations < 2:
        raise ValueError("每组至少要有 2 局")
    if rewards.numel() % num_generations != 0:
        raise ValueError("总局数必须是 num_generations 的整数倍")

    groups = rewards.reshape(-1, num_generations)
    advantages = groups - groups.mean(dim=1, keepdim=True)
    if scale:
        std = groups.std(dim=1, correction=1, keepdim=True)
        advantages = advantages / (std + 0.0001)

    return advantages.reshape_as(rewards)


def token_logps(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    用第 t 个位置的 logits，给实际出现的第 t + 1 个 token 打分。
    :param logits: 模型输出，形状 (B, L, V)
    :param input_ids: 整局的 token 编号，形状 (B, L)
    :param temperature: 算 log 概率前，先把 logits 除以这个温度
    :return: 每个后继 token 的 log 概率，形状 (B, L - 1)
    """
    if logits.ndim != 3 or input_ids.shape != logits.shape[:2]:
        raise ValueError("logits 应为 (B, L, V)，input_ids 应为 (B, L)")
    if temperature <= 0:
        raise ValueError("temperature 必须大于 0")

    log_probs = (logits[:, :-1, :] / temperature).log_softmax(dim=-1)
    next_ids = input_ids[:, 1:].unsqueeze(-1)
    return log_probs.gather(dim=-1, index=next_ids).squeeze(-1)


def grpo_loss(
    logps: torch.Tensor,
    old_logps: torch.Tensor | None,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    epsilon: float = 0.2,
    epsilon_high: float | None = None,
    loss_type: str = "dapo",
    beta: float = 0.0,
    ref_logps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    逐 token 算裁剪损失，再按有效 token 或按局平均。
    :param logps: 当前模型的逐 token log 概率，形状 (B, T)，带梯度
    :param old_logps: 更新前的 log 概率；None 表示用 logps 的值，但不传梯度
    :param advantages: 每局一个优势，形状 (B,)
    :param mask: 形状 (B, T)，模型写的位置为 1，其余为 0；每局至少有一个 1
    :param epsilon: 裁剪下界为 1 - epsilon
    :param epsilon_high: 裁剪上界为 1 + epsilon_high；None 表示上界也用 epsilon
    :param loss_type: "dapo" 按整批有效 token 平均，"grpo" 先局内平均再按局平均
    :param beta: 每个 token 的 KL 惩罚系数，为 0 时不看参考模型
    :param ref_logps: 参考模型的逐 token log 概率；beta > 0 时必须提供
    :return: (带梯度的标量损失, 统计字典)，统计值均为 Python float
    """
    if loss_type not in ("dapo", "grpo"):
        raise ValueError(f"不认识的损失汇总方式：{loss_type!r}")
    if beta < 0:
        raise ValueError("beta 不能为负")
    if logps.ndim != 2 or mask.shape != logps.shape:
        raise ValueError("logps 和 mask 的形状都应为 (B, T)")
    if advantages.shape != (logps.shape[0],):
        raise ValueError("advantages 应为每局一个值，形状 (B,)")

    old = logps if old_logps is None else old_logps
    if old.shape != logps.shape:
        raise ValueError("old_logps 的形状必须与 logps 相同")

    valid = mask.bool()
    lengths = valid.sum(dim=1)
    token_count = lengths.sum()

    # 遮住的位置不参与训练。先清零再取指数，避免最后才乘 0 时遇到 0 * inf。
    current = logps.masked_fill(~valid, 0.0)
    previous = old.detach().masked_fill(~valid, 0.0)
    ratio = (current - previous).exp()

    lower = 1.0 - epsilon
    upper = 1.0 + (epsilon if epsilon_high is None else epsilon_high)
    clipped_ratio = ratio.clamp(min=lower, max=upper)
    adv = advantages.detach().unsqueeze(1)
    token_loss = -torch.minimum(ratio * adv, clipped_ratio * adv)

    # 比率越界不一定被拦住，还要看优势的方向。
    low = valid & (ratio < lower) & (adv < 0)
    high = valid & (ratio > upper) & (adv > 0)
    stats = {
        "low_mean": (low.sum() / token_count).item(),
        "high_mean": (high.sum() / token_count).item(),
        "region_mean": ((low | high).sum() / token_count).item(),
    }

    if beta > 0:
        if ref_logps is None or ref_logps.shape != logps.shape:
            raise ValueError("beta > 0 时必须给出与 logps 同形状的 ref_logps")
        ref = ref_logps.detach().masked_fill(~valid, 0.0)
        token_kl = kl_k3(current, ref)
        token_loss = token_loss + beta * token_kl
        stats["kl"] = token_kl.detach()[valid].mean().item()

    episode_sums = (token_loss * valid).sum(dim=1)
    if loss_type == "dapo":
        loss = episode_sums.sum() / token_count
    else:
        loss = (episode_sums / lengths).mean()

    return loss, stats
