"""Vectorise independent, single-origin evaluations of upstream TimesNet."""

import torch
import torch.nn.functional as F


def independent_block(block, x, n):
    # The same top-k, integer period, zero padding and Inception modules as upstream.
    # Group convolutions with equal periods across origins AFTER selecting their periods.
    m, t, c = x.shape
    b = m // n
    spectra = torch.fft.rfft(x, dim=1).abs().reshape(b, n, t // 2 + 1, c)
    freqs = spectra.mean(1).mean(-1)
    freqs[:, 0] = 0
    top = torch.topk(freqs, block.k, dim=-1).indices
    if top.min().item() == 0:
        raise ValueError("zero frequency selected")
    weights = spectra.mean(-1).gather(2, top[:, None, :].expand(-1, n, -1)).softmax(-1)
    keys = (t // top).flatten()
    sorted_keys, perm = torch.sort(keys)
    periods, numbers = torch.unique_consecutive(sorted_keys, return_counts=True)
    arr = x.reshape(b, n, t, c)
    pieces = []
    for p, sel in zip(periods.tolist(), perm.split(numbers.tolist())):
        rows = arr.index_select(0, sel // block.k).reshape(-1, t, c)
        length = ((t + p - 1) // p) * p
        padded = F.pad(rows, (0, 0, 0, length - t)) if length != t else rows
        view = padded.reshape(-1, length // p, p, c).permute(0, 3, 1, 2).contiguous()
        out = block.conv(view).permute(0, 2, 3, 1).reshape(len(sel), n, length, c)
        pieces.append(out[:, :, :t, :])
    out = (
        torch.cat(pieces, 0)
        .index_select(0, torch.argsort(perm))
        .reshape(b, block.k, n, t, c)
    )
    mixed = (out.permute(0, 2, 3, 4, 1) * weights[:, :, None, None, :]).sum(-1)
    return x + mixed.reshape(m, t, c)


def by_origin(core, x, n):
    if core.training:
        raise RuntimeError("Per-origin evaluation requires model.eval()")
    means = x.mean(1, keepdim=True)
    centered = x - means
    std = torch.sqrt(torch.var(centered, dim=1, keepdim=True, unbiased=False) + 1e-5)
    a = core.enc_embedding(centered / std, None)
    a = core.predict_linear(a.permute(0, 2, 1)).permute(0, 2, 1)
    for block in core.model:
        a = core.layer_norm(independent_block(block, a, n))
    return core.projection(a[:, -1:, :]) * std + means
