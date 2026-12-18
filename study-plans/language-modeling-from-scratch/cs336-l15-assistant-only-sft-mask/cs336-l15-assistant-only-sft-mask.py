import torch

def assistant_only_sft_mask(
    input_ids: torch.Tensor, role_ids: torch.Tensor,
    attention_mask: torch.Tensor, assistant_role: int = 1,
) -> dict:
    """
    Returns a dict: labels (input token dtype), loss_mask (Boolean tensor).
    """
    role_mask = role_ids == assistant_role # (B,L)
    loss_mask = torch.full_like(attention_mask,fill_value=False)
    # both t and t+1 are attended
    loss_mask[:,:-1] = role_mask[:,1:] & attention_mask[:,1:] & attention_mask[:,:-1]

    tail_ids = torch.full((input_ids.size()[0],1),fill_value=-100,dtype=input_ids.dtype,device=input_ids.device)
    ids = torch.cat([input_ids,tail_ids],dim=-1)
    labels = torch.where(loss_mask,ids[:,1:],-100)

    return {
        "labels":labels,
        "loss_mask":loss_mask
    }