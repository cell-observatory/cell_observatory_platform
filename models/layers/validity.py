"""Boolean observation validity, separate from integer SSL token indices.

True means observed/usable. Token validity is [B, N] on the full patch grid
at the backbone boundary, and on the current sequence inside a block.
Channel presence is [B, C], with [C] accepted for a shared channel panel.
"""

import torch


def token_validity(mask, batch_size, num_tokens, device):
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise TypeError("valid_tokens must be a bool tensor")
    if tuple(mask.shape) != (batch_size, num_tokens):
        raise ValueError(f"valid_tokens shape must be {(batch_size, num_tokens)}, got {tuple(mask.shape)}")
    return mask.to(device=device)


def channel_presence(mask, batch_size, num_channels, device):
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise TypeError("channel_present must be a bool tensor")
    if tuple(mask.shape) == (num_channels,):
        mask = mask.unsqueeze(0).expand(batch_size, -1)
    if tuple(mask.shape) != (batch_size, num_channels):
        raise ValueError(f"channel_present shape must be {(batch_size, num_channels)} or {(num_channels,)}, got {tuple(mask.shape)}")
    return mask.to(device=device)


def input_validity(inputs, num_patches, valid_tokens=None, channel_present=None):
    valid = token_validity(valid_tokens, inputs.shape[0], num_patches, inputs.device)
    present = channel_presence(channel_present, inputs.shape[0], inputs.shape[-1], inputs.device)
    if present is not None:
        observed = present.any(dim=-1, keepdim=True).expand(-1, num_patches)
        valid = observed if valid is None else valid & observed
    return valid, present


def zero_invalid_tokens(tokens, valid):
    return tokens if valid is None else tokens.masked_fill(~valid.unsqueeze(-1), 0)


def gather_validity(valid, indices, concat=True):
    if valid is None or indices is None:
        return valid
    if isinstance(indices, list):
        selected = [gather_validity(valid, i) for i in indices]
        return torch.cat(selected, dim=0) if concat else selected
    return valid.gather(1, indices.to(device=valid.device))


def attention_validity_mask(valid):
    if valid is None:
        return None
    # A harmless dummy key avoids an all-masked softmax on backends that
    # produce NaNs. All queries in such samples are zeroed after projection.
    first = torch.arange(valid.shape[1], device=valid.device) == 0
    safe_keys = valid | (~valid.any(dim=-1, keepdim=True) & first)
    return safe_keys[:, None, None, :]
