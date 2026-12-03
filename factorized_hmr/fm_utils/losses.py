from __future__ import annotations

import torch


def expand_mask(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    while mask.dim() < target.dim():
        mask = mask.unsqueeze(-1)
    return mask.to(dtype=target.dtype, device=target.device)


def masked_mean_square(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = (prediction - target) ** 2
    if mask is None:
        return loss.reshape(loss.shape[0], -1).mean(dim=1)

    expanded_mask = expand_mask(mask, loss)
    masked_loss = loss * expanded_mask
    full_mask = expanded_mask.expand_as(loss)
    denom = full_mask.reshape(full_mask.shape[0], -1).sum(dim=1).clamp_min(1.0)
    return masked_loss.reshape(masked_loss.shape[0], -1).sum(dim=1) / denom
