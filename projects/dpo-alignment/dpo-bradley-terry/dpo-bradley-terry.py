import torch
import torch.nn.functional as F


def bradley_terry(score_a: torch.Tensor, score_b: torch.Tensor) -> torch.Tensor:
    """
    Returns P(a is preferred over b) for every pair.
    """
    diff = (score_a-score_b)
    return torch.sigmoid(diff)
