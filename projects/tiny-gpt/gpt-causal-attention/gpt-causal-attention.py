import math
import torch


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Returns (output, weights) where each position attends only to itself and earlier positions.
    """
    T,d = q.size()[-2],q.size()[-1]
    R = torch.arange(T)[:,None]
    C = torch.arange(T)[None,:]
    casual_mask = R >= C
    scale = torch.rsqrt(torch.tensor([d],dtype=q.dtype))
    mask = torch.where(casual_mask,0,-torch.inf)
    scores = q@k.transpose(-2,-1)*scale + mask
    attn = torch.softmax(scores,dim=-1)
    output = attn@v
    return output,attn
