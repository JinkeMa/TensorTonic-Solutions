import torch


def gae_advantages(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, last_value: torch.Tensor,
                   gamma: float, lam: float) -> tuple:
    """
    Returns (advantages, returns), two (T, N) tensors.
    """
    T,N = rewards.size()
    adv = torch.empty(rewards.size(),dtype=rewards.dtype)
    for t in range(T-1,-1,-1):
        s = last_value if t == T -1 else values[t+1]
        ad = 0 if t == T-1 else adv[t+1]
        r = rewards[t]
        v = values[t]
        d = dones[t]
        sig = r + gamma * (1-d)*s - v
        a = sig + gamma*lam*(1-d)*ad
        adv[t] = a
    return (adv,adv+values)