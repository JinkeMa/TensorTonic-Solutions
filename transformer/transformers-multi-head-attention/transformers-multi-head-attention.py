import torch

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    q = torch.einsum('bsd,dm -> bsm',Q,W_q)
    k = torch.einsum('bsd,dm -> bsm',K,W_k)
    v = torch.einsum('bsd,dm -> bsm',V,W_v)
    b,l,d = q.size()
    scale = torch.rsqrt(torch.tensor(d/num_heads,dtype=Q.dtype))
    q_ = q.view((b,l,num_heads,-1))
    k_ = k.view((b,l,num_heads,-1))
    v_ = v.view((b,l,num_heads,-1))
    score = torch.einsum('blhd,bshd -> blsh',q_,k_) * scale #
    attn = torch.softmax(score,dim=-2,dtype=Q.dtype)
    o = torch.einsum('blsh,bshd -> blhd',attn,v_).reshape((b,l,-1)) # （b,l,h,d）
    o_ = torch.einsum('bld,dm -> blm',o,W_o)
    return o_
    
