import torch

def rotary_embed(
    q: torch.Tensor, k: torch.Tensor,
    positions: torch.Tensor, inv_freq: torch.Tensor,
) -> dict:
    """
    Returns q_rotated and k_rotated tensors in a dictionary.
    """
    # inv_freq: 1 / 10000^(torch.arange(0,d,2,dtype=q.dtype)/d) # (d/2,)
    # positions,(S) or (B,S)
    sl = positions.size()[-1] # seq_len
    D = q.size()[-1]
    # freqs (B,S,d/2)
    freqs = positions[...,None] * inv_freq[None,...] # (S,d/2) or (B,S,d/2)
    freqs = torch.repeat_interleave(freqs,repeats=2,dim=-1)
    #freqs = torch.cat([freqs,freqs],dim=-1) # (...,d)
    
    cos,sin = torch.cos(freqs),torch.sin(freqs) # (S,d) or (B,S,d)

    #rotate half
    #q1,q2 = torch.split(q,[D//2,D//2],-1) # 
    #q_ = torch.cat([-q2,q1],dim=-1)
    #k1,k2 = torch.split(k,[D//2,D//2],-1) # 
    #k_ = torch.cat([-k2,k1],dim=-1)

    # interleave
    q1,q2 = q[...,:-1:2],q[...,1::2]
    q_ = torch.stack([-q2,q1],dim=-1).flatten(-2,-1)
    k1,k2 = k[...,:-1:2],k[...,1::2]
    k_ = torch.stack([-k2,k1],dim=-1).flatten(-2,-1)
    
    
    cos = cos[None,None,...] if len(cos.size()) == 2 else cos[:,None,...]
    sin = sin[None,None,...] if len(sin.size()) == 2 else sin[:,None,...]
    
    q_ro = q.to(torch.float32) * cos + q_.to(torch.float32)*sin # (B,H,S,D) * (1,1,S,D) or (B,1,S,D)
    k_ro = k.to(torch.float32) * cos + k_.to(torch.float32)*sin
    return {
        "q_rotated":q_ro.to(device=q.device,dtype=q.dtype),
        "k_rotated":k_ro.to(device=k.device,dtype=k.dtype)
    }
