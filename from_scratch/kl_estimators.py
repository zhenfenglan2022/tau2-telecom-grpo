import torch


def kl_k1(logps: torch.Tensor, ref_logps: torch.Tensor) -> torch.Tensor:
    """
    逐 token 计算 k1。单个 token 的值可以为负。
    :param logps: 当前模型给出的 log 概率
    :param ref_logps: 参考模型给出的 log 概率，形状与 logps 相同
    :return: 与输入同形状的 k1 估计
    """
    if logps.shape != ref_logps.shape:
        raise ValueError("logps 和 ref_logps 的形状必须相同")
    return logps - ref_logps


def kl_k2(logps: torch.Tensor, ref_logps: torch.Tensor) -> torch.Tensor:
    """
    逐 token 计算 k2。它非负，但按当前模型的概率取平均，一般不等于真 KL。
    :param logps: 当前模型给出的 log 概率
    :param ref_logps: 参考模型给出的 log 概率，形状与 logps 相同
    :return: 与输入同形状的 k2 估计
    """
    log_ratio = kl_k1(logps, ref_logps)
    return 0.5 * log_ratio.square()


def kl_k3(logps: torch.Tensor, ref_logps: torch.Tensor) -> torch.Tensor:
    """
    逐 token 计算 k3。它非负，按当前分布取期望得到 KL(当前 || 参考)。
    :param logps: 当前模型给出的 log 概率
    :param ref_logps: 参考模型给出的 log 概率，形状与 logps 相同
    :return: 与输入同形状的 k3 估计
    """
    log_ratio = kl_k1(logps, ref_logps)
    # expm1(x) 算 exp(x) - 1；两边概率接近时，比先 exp 再减 1 更准。
    return torch.expm1(-log_ratio) + log_ratio
