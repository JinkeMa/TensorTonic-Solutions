import torch

def patch_embed(image: torch.Tensor, patch_size: int,
                W_proj: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Returns patch embeddings with shape (B, N, D) and the dtype of image.
    """
    B,H,W,C = image.size()
    nh,nw = H // patch_size, W // patch_size
    N = nh * nw
    
    patches = torch.zeros((B,N,patch_size*patch_size*C),dtype = image.dtype)
    for i in range(nh):
        for j in range(nw):            
            patches[:,i*nw + j] = torch.flatten(image[:,i*patch_size:(i+1)*patch_size,j*patch_size:(j+1)*patch_size],start_dim=1) # (B,pxpxc),(B,p,p,c)
    patch_embed = torch.einsum('bns,sd -> bnd',patches,W_proj) + bias[None,None,:]
    return patch_embed