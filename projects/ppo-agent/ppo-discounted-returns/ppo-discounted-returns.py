import torch


def discounted_returns(rewards: torch.Tensor, dones: torch.Tensor, last_value: torch.Tensor, gamma: float) -> torch.Tensor:
    """
    Returns a (T, N) tensor: the discounted return from every step of every environment.
    """
    T,N = rewards.size()
    out = torch.empty(rewards.size(),dtype=rewards.dtype)
    for t in range(T-1,-1,-1):
        s = last_value if t == T-1 else out[t+1]
        r = rewards[t]
        d = dones[t]
        out[t] = r + gamma * s * (1-d)
    return out