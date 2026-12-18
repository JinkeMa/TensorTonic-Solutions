import math
import torch


def grouped_query_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns causal attention where groups of query heads share one key and value head.
    """
    hq,seq_len,d = q.size()
    hk,_,_ = k.size()
    g = hq // hk

    scale = torch.rsqrt(torch.tensor([d],dtype = q.dtype))
    # mask
    mask = torch.tril(torch.ones((seq_len,seq_len)))
    mask = torch.where(mask > 0, 0, -torch.inf)

    k_ = torch.repeat_interleave(k,repeats=g,dim=0)
    scores = torch.einsum('hsd,hld -> hsl',q,k_)*scale + mask
    attn = torch.softmax(scores,dim=-1)
    v_ = torch.repeat_interleave(v,repeats=g,dim=0)
    output = torch.einsum('hsl,hld -> hsd',attn,v_)
    return output
