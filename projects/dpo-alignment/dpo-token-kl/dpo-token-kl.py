import torch
import torch.nn.functional as F


def token_kl(policy_logits: torch.Tensor, ref_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the average per-token KL divergence from the reference to the policy.
    """
    policy_logits_float = policy_logits.to(torch.float32)
    ref_logits_float = ref_logits.to(torch.float32)
    mask_float = mask.to(torch.float32)
    logp = torch.log_softmax(policy_logits_float,dim=-1)
    logr = torch.log_softmax(ref_logits_float,dim=-1)
    p = torch.exp(logp)
    kl = (p * (logp - logr)).sum(dim=-1)
    dom = mask_float.sum()
    result = torch.tensor(0.0) if dom.item() == 0.0 else (kl * mask_float).sum() / dom
    return result