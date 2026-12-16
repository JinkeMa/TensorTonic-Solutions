import torch

def gated_deltanet_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> dict:
    """
    Returns a dict of tensors: outputs and final_state.
    """
    
    B,S,Dk = q.size()
    _,_,Dv = v.size()

    q_float = q.float()
    k_float = k.float()
    v_float = v.float()
    gamma_float = gamma.float()
    beta_float = beta.float()
    writes_kv = torch.einsum('bsk,bsv -> bskv',k_float,v_float) # (b,s,k,v)
    writes_kk = torch.einsum('bsk,bsv -> bskv',k_float,k_float) # (b,s,k,k)
    I = torch.eye(Dk,dtype=torch.float32) # (k,k)

    state = torch.zeros((B,Dk,Dv),dtype=torch.float32,device=q.device)
    # state_kk = torch.zeros((B,Dk,Dk),dtype=torch.float32,device=q.device)
    recurrent_output = []

    for position in range(S):
        # (b,k,k)
        beta_ = beta_float[:,position][:,None,None]
        state_a = gamma_float[:,position][:,None,None] * (I[None,...] - beta_*writes_kk[:,position]) # (b,k,k)
        # don't use ('bkk,bkv'), use ('bkd,bkv') instead
        state = torch.einsum('bkd,bkv -> bdv',state_a,state) + beta_ * writes_kv[:,position]
        output = torch.einsum('bk,bkv -> bv',q_float[:,position],state)
        recurrent_output.append(output)
    output = torch.stack(recurrent_output,dim=1)
    return {
        "outputs":output.to(q.dtype),
        "final_state":state.to(q.dtype)
    }