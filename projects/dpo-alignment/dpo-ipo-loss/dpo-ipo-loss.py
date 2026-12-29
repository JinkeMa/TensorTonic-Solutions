import torch
import torch.nn.functional as F


def ipo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, tau: float) -> torch.Tensor:
    """
    Returns the IPO loss as a 0-dimensional tensor.
    """
    chosen = policy_chosen - ref_chosen
    rejected = policy_rejected - ref_rejected
    h = chosen - rejected
    loss = ((h - 1/(2*tau))**2).mean()
    return loss