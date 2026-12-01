import math
import torch


def safe_softmax(scores: torch.Tensor) -> torch.Tensor:
    """
    Returns the softmax of each row of scores without overflowing.
    """
    # (N,D) -> (N,)
    max_ = scores.max(dim=-1,keepdim=True)[0]
    # avoid nan
    max_ = torch.where(torch.isinf(max_), torch.zeros_like(max_),max_)
    ls_ = torch.exp(scores - max_) #(N,D)
    scores = ls_.sum(dim=-1,keepdim=True)
    scores = torch.where(scores > 0, ls_ / scores.clamp(min = 1e-300), torch.zeros_like(scores))
    return scores
    
