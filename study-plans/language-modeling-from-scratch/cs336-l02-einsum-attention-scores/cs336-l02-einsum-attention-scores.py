import torch

def attention_scores(q: torch.Tensor, k: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns scores of shape (batch, heads, query_length, key_length).
    """
    b,sq,d = q.size()
    b,sk,d = k.size()
    scale = torch.rsqrt(torch.tensor(d/num_heads,dtype = q.dtype))
    q_ = q.view((b,sq,num_heads,-1))
    k_ = k.view((b,sk,num_heads,-1))
    o = torch.einsum('bqhd,bkhd -> bhqk',q_,k_)*scale
    # o = o.permute(0,3,1,2) #
    return o