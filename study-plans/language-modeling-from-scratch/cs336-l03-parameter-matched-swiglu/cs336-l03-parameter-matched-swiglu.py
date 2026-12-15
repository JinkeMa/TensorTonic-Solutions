import torch
import math

def parameter_matched_swiglu(
    x: torch.Tensor, w_g: torch.Tensor, w_v: torch.Tensor,
    w_o: torch.Tensor, base_params: int,
) -> dict:
    """
    Returns output, hidden_width, and parameter_count in a dictionary.
    """
    d,H = w_g.size()
    h = min(H,max(1, math.floor(base_params / (3*d) + 0.5)))

    xg = x@w_g[:,:h] # (...,h)
    xv = x@w_v[:,:h] # (...,h)    
    o_ = torch.nn.functional.silu(xg) * xv
    o = o_ @ w_o[:h,:]

    return {
        "output":o,
        "hidden_width":h,
        "parameter_count":3*h*d
    }