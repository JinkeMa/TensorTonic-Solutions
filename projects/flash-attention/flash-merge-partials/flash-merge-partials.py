import math
import torch


def merge_partials(m1: torch.Tensor, l1: torch.Tensor, acc1: torch.Tensor,
                   m2: torch.Tensor, l2: torch.Tensor, acc2: torch.Tensor) -> dict:
    """
    Returns the merged running max, running sum and unnormalized output.
    """
    
    m = torch.maximum(m1,m2)
    scale1 = torch.exp(m1 - m)
    scale2 = torch.exp(m2 - m)
    l = l1 * scale1 + l2 * scale2
    acc = scale1[:,None] * acc1 + scale2[:,None] * acc2

    return {
        'm':m,
        'l':l,
        'acc':acc
    }