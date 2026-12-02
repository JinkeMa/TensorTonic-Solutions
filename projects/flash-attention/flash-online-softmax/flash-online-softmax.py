import math
import torch


def online_softmax(scores: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """
    Returns the running max and running sum after each chunk, one row per chunk.
    """
    output = []
    for i in range(0, len(scores), chunk_size):
        chunk = scores[i:i+chunk_size]
        chunk = torch.where(torch.isinf(chunk), torch.zeros_like(chunk), chunk)
        
        m_this = chunk.max(dim=-1,keepdim=True)[0]                
        exp_ = torch.exp(chunk - m_this)
        l_this = exp_.sum(dim=-1,keepdim=True) #
        # normally: sum > 0 
        # scores = torch.where(l_this > 0,exp_ / torch.clamp(l_this,1e-300),torch.zeros_like(chunk))
        if(len(output)):
            m_old, l_old = output[-1]
            m_new = max(m_old, m_this)
            l_new = l_old * torch.exp(m_old - m_new) + l_this * torch.exp(m_this - m_new)
            m_this = m_new.view_as(m_this)
            l_this = l_new.view_as(l_this)
        o = torch.concat([m_this,l_this],dim=-1)
        output.append(o)
    output = torch.stack(output,dim=0)
    return output
