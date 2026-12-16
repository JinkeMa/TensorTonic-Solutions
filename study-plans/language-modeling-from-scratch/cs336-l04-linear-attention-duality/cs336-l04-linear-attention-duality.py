import torch

def linear_attention_duality(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict:
    """
    Returns a dict of tensors: parallel_output, recurrent_output, final_state.
    """
    B,seq_len,Dk = k.size() # q,k
    _,_,Dv = v.size()
    q_float = q.float()
    k_float = k.float()
    v_float = v.float()

    kv = torch.einsum('bsk,bsv -> bskv',k_float,v_float)
    parallel_S  = torch.cumsum(kv,dim=1) # (b,s,k,v)
    parallel_output = torch.einsum('bsk,bskv -> bsv',q_float,parallel_S)
    
    state = torch.zeros((B,Dk,Dv),dtype=torch.float32,device=q.device)
    recurrent_steps = []
    for position in range(seq_len):
        state = state + kv[:,position]
        recurrent_steps.append(
            torch.einsum('bd,bdv -> bv',q_float[:,position],state)
        )
        recurrent_output = torch.stack(recurrent_steps,dim=1)
    return {
        "parallel_output": parallel_output.to(q.dtype),
        "recurrent_output": recurrent_output.to(q.dtype),
        "final_state": state.to(q.dtype),
    }