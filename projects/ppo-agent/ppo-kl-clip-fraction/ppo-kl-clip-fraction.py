import torch


def kl_and_clip_fraction(new_log_probs: torch.Tensor, old_log_probs: torch.Tensor, clip_eps: float) -> dict:
    """
    Returns {"approx_kl": float, "clip_fraction": float}.
    """
    l = new_log_probs - old_log_probs
    r = torch.exp(l)
    apkl = (r-1 - l).mean().item()
    frac = (torch.abs(r - 1) > clip_eps).to(torch.float32).sum() / len(new_log_probs)
    return  {"approx_kl": apkl, "clip_fraction": frac.item()}
    
