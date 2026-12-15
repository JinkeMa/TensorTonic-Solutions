import torch

def causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns the attention tensor with the same shape and dtype as q.
    """
    b,hq,sl,d = q.size()
    b,hk,sl,d = k.size()
    scale = torch.rsqrt(torch.tensor(d,dtype=q.dtype))
    
    g = hq // hk
    q_s = torch.arange(0,sl).view((-1,1))
    k_s = torch.arange(0,sl).view((1,-1))
    mask = torch.zeros((sl,sl),dtype=q.dtype)
    mask = torch.where(q_s < k_s,-torch.inf,mask) # (sl,sl)

    k_ = torch.repeat_interleave(k,repeats=g,dim=1) # 
    v_ = torch.repeat_interleave(v,repeats=g,dim=1) # (b,h,l,d)
    score = torch.einsum('bhqd,bhkd -> bhqk',q,k_)*scale + mask # (b,h,q,k)
    attn = torch.softmax(score,dim=-1)
    o = torch.einsum('bhqk,bhkd -> bhqd',attn,v_) # 
    return o