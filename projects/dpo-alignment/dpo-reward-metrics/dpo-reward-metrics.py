import torch
import torch.nn.functional as F


def reward_metrics(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float) -> dict:
    """
    Returns the average rewards, the margin, and the reward accuracy.
    """
    chosen = beta * (policy_chosen - ref_chosen)
    rejected = beta * (policy_rejected - ref_rejected)
    margin = (chosen - rejected).mean()
    acc = (chosen > rejected).to(torch.float32).mean()
    return {"chosen_reward": chosen.mean().item(), "rejected_reward": rejected.mean().item(), "margin": margin.item(), "accuracy": acc.item()} 