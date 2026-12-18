import math
import torch


def sliding_window_mask(seq_len: int, window: int) -> torch.Tensor:
    """
    Returns a seq_len by seq_len boolean mask: True where query i may see key j.
    """
    R = torch.arange(seq_len)[:,None]
    C = torch.arange(seq_len)[None,:]
    mask = (R < (C+window)) & (R>=C)
    return mask
