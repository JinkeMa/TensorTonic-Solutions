import torch
import torch.nn.functional as F


def sequence_logprob(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the total log-probability of the masked tokens of every sequence.
    """
    log_prob = torch.log_softmax(logits,dim=-1) # (B,T,V)
    return (log_prob[:,:-1].gather(dim=-1,index=tokens[:,1:,None]) * mask[:,1:,None]).sum(dim=1).squeeze(-1)