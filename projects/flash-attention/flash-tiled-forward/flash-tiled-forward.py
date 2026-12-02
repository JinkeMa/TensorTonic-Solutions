import math
import torch


def tiled_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_q: int, block_k: int) -> dict:
    """
    Returns the attention output and the log-sum-exp of each query's scores, computed tile by tile.
    """
    d = q.size()[-1]
    scale = 1 / math.sqrt(d)
    # k_block_num == v_block_num
    m = torch.full((len(q),1),-torch.inf, dtype = torch.float64)
    l = torch.zeros((len(q),1),dtype = torch.float64)
    acc = torch.zeros((len(q),v.size()[-1]), dtype = torch.float64)
    # outer loop k
    for ki in range(0,len(k),block_k):
        # inner loop q
        chunk_k = k[ki:ki+block_k] # (bk,d)
        chunk_v = v[ki:ki+block_k] # (bk,d_) # d is not equal to d_
        for qi in range(0,len(q),block_q):
            # chunk q
            chunk_q = q[qi:qi+block_q] # (bq,d)
            chunk_prod = torch.einsum('qd,kd->qk',chunk_q,chunk_k) * scale # (bq,bk)
            m_this = torch.max(chunk_prod,dim=-1,keepdim=True).values # (bq,1)
            # chunk m_old
            m_old = m[qi:qi+block_q] # (bq,1)
            l_old = l[qi:qi+block_q] # (bq,1)
            m_new = torch.maximum(m_this,m_old) # (bq,1)
            l_this = torch.exp(chunk_prod - m_new) # (bq,bk)
            alpha = torch.exp(m_old - m_new)
            
            l_new = l_old * alpha + l_this.sum(dim=-1,keepdim=True)
            # acc
            acc_old = acc[qi:qi+block_q]
            acc_new = acc_old * alpha + torch.einsum('qk,kd->qd',l_this,chunk_v)
            # update
            m[qi:qi+block_q] = m_new
            l[qi:qi+block_q] = l_new
            acc[qi:qi+block_q] = acc_new
    output = acc / l
    lse = m + torch.log(l)
    return {'output':output,'logsumexp':lse.squeeze(-1)}
        
