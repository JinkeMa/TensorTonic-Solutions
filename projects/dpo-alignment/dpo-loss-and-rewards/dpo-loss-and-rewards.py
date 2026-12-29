import torch
import torch.nn.functional as F


def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float) -> tuple:
    """
    Returns (loss, chosen_rewards, rejected_rewards).
    """
    chosen_rewards = (policy_chosen - ref_chosen)*beta
    rejected_rewards = (policy_rejected - ref_rejected)*beta
    loss = -torch.nn.functional.logsigmoid(chosen_rewards - rejected_rewards).mean()
    return loss, chosen_rewards, rejected_rewards
