import torch

def mamba2_gated_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gamma: torch.Tensor) -> dict:
    """
    Returns a dict of tensors: outputs and final_state.
    """
    q_float = q.float()
    k_float = k.float()
    v_float = v.float()
    B,Dk,Dv = q.size()[0],q.size()[-1],v.size()[-1]
    writes = torch.einsum('bsk,bsv -> bskv',k_float,v_float) # (b,s,k,v)
    state = torch.zeros((B,Dk,Dv),dtype=torch.float32,device=q.device) # (b,k,v)
    recurrent_output = []
    # gamma(B,S)
    for position in range(gamma.size()[-1]):
        state = writes[:,position] + gamma[:,position][:,None,None] * state # (b,k,v) 
        output = torch.einsum('bk,bkv -> bv',q_float[:,position],state)
        recurrent_output.append(output)
    output = torch.stack(recurrent_output,dim=1)
    return {
        "outputs":output.to(q.dtype),
        "final_state":state.to(q.dtype)
    }