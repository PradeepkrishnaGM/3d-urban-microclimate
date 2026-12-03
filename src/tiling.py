"""Cuts areas into pieces and predicts whole areas piece by piece."""
import torch


def random_crop(inputs, targets, size):
    """Cuts the same random square, full height, from inputs and targets (C, X, Y, Z)."""
    nx, ny = inputs.shape[1:3]
    if size > min(nx, ny):
        raise ValueError(f"crop_size {size} is larger than the area ({nx} x {ny})")
    i = int(torch.randint(nx - size + 1, (1,)))
    j = int(torch.randint(ny - size + 1, (1,)))
    cut = (slice(None), slice(i, i + size), slice(j, j + size))
    return inputs[cut].clone(), targets[cut].clone()


def tile_starts(length, size, overlap):
    """Start positions that cover the whole length; the last piece ends exactly at the edge."""
    if size >= length:
        return [0]
    step = max(1, int(size * (1 - overlap)))
    return sorted({*range(0, length - size, step), length - size})


def predict_area(model, inputs, size=0, overlap=0.25):
    """
    Predicts (B, 3, X, Y, Z) wind. With size > 0, predicts same-size pieces and blends them,
    giving the middle of each piece more weight than its edges.
    """
    nx, ny = inputs.shape[2:4]
    if not size:
        return model(inputs)
    if size > min(nx, ny):
        raise ValueError(f"crop_size {size} is larger than the area ({nx} x {ny})")
    ramp = torch.minimum(torch.arange(1, size + 1), torch.arange(size, 0, -1)).float()
    weight = (ramp[:, None] * ramp[None, :]).to(inputs.device)[None, None, :, :, None]
    total, weights = 0, torch.zeros(1, 1, nx, ny, 1, device=inputs.device)
    for i in tile_starts(nx, size, overlap):
        for j in tile_starts(ny, size, overlap):
            cut = (slice(None), slice(None), slice(i, i + size), slice(j, j + size))
            piece = model(inputs[cut]) * weight
            if not torch.is_tensor(total):
                total = piece.new_zeros(inputs.shape[0], piece.shape[1], nx, ny, inputs.shape[4])
            total[cut] += piece
            weights[cut] += weight
    return total / weights
