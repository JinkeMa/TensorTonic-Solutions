import torch

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    # (B,Hq,D)
    B,Hq,D = query.size()
    g = num_query_heads // num_kv_heads
    scale = torch.rsqrt(torch.tensor([D],dtype=query.dtype))

    #kc_float = key_cache.float()
    #vc_float = value_cache.float()
    
    # (B,Hkv,S+1,D)
    new_key_cache = torch.cat([key_cache,new_key.unsqueeze(dim=-2)],dim=-2)
    new_value_cache = torch.cat([value_cache,new_value.unsqueeze(dim=-2)],dim=-2)

    # (Hq,1,S+1)
    key = torch.repeat_interleave(new_key_cache,repeats=g,dim=1)
    value = torch.repeat_interleave(new_value_cache,repeats=g,dim=1)
    score = torch.einsum('bqd,bqsd -> bqs',query,key) * scale
    attn = torch.softmax(score,dim=-1) # (B,Hq,S+1)
    output = torch.einsum('bqs,bqsd -> bqd',attn,value)

    return {"output":output,
            "new_key_cache":new_key_cache,
            "new_value_cache":new_value_cache
           }