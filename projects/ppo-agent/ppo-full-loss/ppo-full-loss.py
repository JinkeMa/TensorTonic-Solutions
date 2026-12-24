import torch


def ppo_loss(logits: torch.Tensor, actions: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor,
             returns: torch.Tensor, old_values: torch.Tensor, new_values: torch.Tensor,
             clip_eps: float, vf_coef: float, ent_coef: float) -> dict:
    """
    Returns {"policy_loss", "value_loss", "entropy", "total"}, each a 0-dimensional tensor.
    """
    B,K = logits.size()
    new_log_probs = torch.log_softmax(logits,dim=-1)[torch.arange(B),actions] # (B,)
    r = torch.exp(new_log_probs - old_log_probs)
    std = torch.std(advantages)
    m = torch.mean(advantages)
    adv = (advantages - m) / (std + 1e-8)
    # policy loss
    r_clip = torch.clamp(r,min=1-clip_eps,max=1+clip_eps)
    loss_policy = -torch.minimum(r * adv, r_clip * adv).mean()
    # value loss
    v_clip = old_values + torch.clamp(new_values - old_values,min=-clip_eps,max=clip_eps)
    loss_value = torch.maximum((new_values-returns)**2,(v_clip - returns)**2).mean()*0.5
    # entropy
    logp = torch.log_softmax(logits,dim=-1)
    entropy = -(logp.exp() * logp).sum(dim=-1).mean()

    total = loss_policy + vf_coef * loss_value - ent_coef * entropy

    return {"policy_loss": loss_policy, "value_loss": loss_value, "entropy": entropy, "total": total}
    