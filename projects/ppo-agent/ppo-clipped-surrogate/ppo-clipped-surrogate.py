import torch


def clipped_surrogate_loss(new_log_probs: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor,
                           clip_eps: float) -> torch.Tensor:
    """
    Returns the PPO clipped policy loss as a 0-dimensional tensor that keeps its gradient.
    """
    r1 = torch.exp(new_log_probs - old_log_probs)
    r2 = torch.clamp(r1,min=1-clip_eps,max=1+clip_eps)
    o1 = r1 * advantages
    o2 = r2 * advantages
    L = torch.where(o1 < o2, o1, o2)
    return -L.mean()
