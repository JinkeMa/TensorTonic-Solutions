import torch

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns the scaled dot-product attention output.
    """
    b,s,d = Q.size()
    scale = torch.rsqrt(torch.tensor([d],dtype=torch.float32))
    scores = torch.einsum('bqd,bkd -> bqk',Q,K) * scale
    attn = torch.softmax(scores,dim=-1)
    o = torch.einsum('bqk,bkd -> bqd',attn,V)
    return o