import numpy as np

def adadelta_step(w: list, grad: list, E_grad_sq: list, E_update_sq: list, rho: float = 0.9, eps: float = 1e-6) -> dict:
    """
    Returns a dictionary with new_w, new_E_grad_sq, and new_E_update_sq.
    """
    # Write code here
    w_array = np.asarray(w,dtype=np.float32)
    g_array = np.asarray(grad,dtype=np.float32)
    E_grad = np.asarray(E_grad_sq,dtype=np.float32)
    E_update = np.asarray(E_update_sq,dtype=np.float32)

    E_grad_t = rho * E_grad + (1-rho) * g_array**2
    delta_update = -np.sqrt(E_update+eps)/np.sqrt(E_grad_t+eps)*g_array
    
    E_update_t = rho * E_update + (1-rho) * delta_update**2
    w_t = w + delta_update

    return {
        "new_w": w_t, 
        "new_E_grad_sq": E_grad_t, 
        "new_E_update_sq": E_update_t
    }