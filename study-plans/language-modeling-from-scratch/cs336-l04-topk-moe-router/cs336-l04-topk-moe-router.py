import torch

def topk_moe_router(x: torch.Tensor, w_router: torch.Tensor, expert_outputs: torch.Tensor, shared_output: torch.Tensor, k: int) -> dict:
    """
    Returns tensors in a dict: output, selected_experts, selected_weights, token_fraction, probability_mass.
    """
    # x(T,D), w_router(D,E), expert_outputs(T,E,Dout), shared_output(T,Dout)    
    # f_e, token fraction selecting expert e, t_e / T
    # m_e, softmax along E dim, (T,E)

    T,D = x.size()
    _,E = w_router.size()
    x_float = x.float()
    w_router_float = w_router.float()
    shared_output_float = shared_output.float()
    
    s = torch.einsum('td,de -> te',x_float,w_router_float)  # (T,E)
    select_v,select_e = torch.topk(s,k=k,dim=1) # (T,k)

    mask = torch.zeros((T,E),device=x.device)
    mask = torch.scatter(mask,dim=1,index=select_e,value=1)
    s_ = torch.where(mask > 0, s, -torch.inf)
    fe = torch.sum(mask,dim=0) / float(T) # (E,)

    prob = torch.softmax(s_,dim=1,dtype=torch.float32)

    prob2 = torch.softmax(s,dim=1,dtype=torch.float32)
    me = prob2.sum(dim=0) / float(T) # (E,)

    # select weights
    select_w = prob[torch.arange(T)[:,None],select_e] # (T,k)
    # output(T,Dout), expert_outputs(T,E,Dout)
    select_outputs = expert_outputs[torch.arange(T)[:,None],select_e] # (T,k,Dout)
    output = shared_output_float + (select_w[...,None] * select_outputs).sum(dim=1) # (T,Dout)

    return {
        "output":output.to(x.dtype),
        "selected_experts":select_e,
        "selected_weights":select_w.to(x.dtype),
        "token_fraction":fe.to(x.dtype),
        "probability_mass":me.to(x.dtype)
    }