"""Chunk-vectorized PyTorch fallback for QSA indexer head_dim != 128.

Matches the native LightningIndexerV2 compact contract:
  columns [0, block_topk)      -> selected compressed-group IDs (-1 padded)
  columns [block_topk, +ratio) -> causal tail original-token IDs (-1 padded)
The remaining columns of the caller-provided buffer stay -1.
"""

import torch

_ROW_CHUNK = 256


def _visible_groups(pos_plus1, seq, compress_ratio):
    return torch.minimum(
        pos_plus1 // compress_ratio,
        torch.full_like(pos_plus1, seq // compress_ratio),
    ).clamp_min(0)


def _pack_row_chunk(
    out,
    query,
    row_idx,
    pos,
    visible,
    keys,
    seq,
    block_topk,
    compress_ratio,
    divisor,
    tail_off,
):
    q = query[row_idx].float()
    dots = torch.matmul(q.reshape(-1, q.shape[-1]), keys.t())
    dots = dots.reshape(q.shape[0], q.shape[1], keys.shape[0])
    scores = dots.clamp_min_(0).sum(dim=1) / divisor

    vmax = keys.shape[0]
    key_ids = torch.arange(vmax, device=query.device)
    valid = key_ids.unsqueeze(0) < visible.unsqueeze(1)
    scores = scores.masked_fill(~valid, float("-inf"))
    if vmax < block_topk:
        pad = torch.full(
            (scores.shape[0], block_topk - vmax),
            float("-inf"),
            device=query.device,
            dtype=scores.dtype,
        )
        scores = torch.cat([scores, pad], dim=1)

    idx = torch.topk(scores, block_topk, dim=1).indices
    idx = torch.where(
        idx < visible.unsqueeze(1),
        idx,
        torch.full_like(idx, -1),
    )

    pos_plus1 = pos + 1
    tail_start = (pos_plus1 // compress_ratio) * compress_ratio
    tail_count = pos_plus1 - tail_start
    tail_count = torch.clamp(tail_count, max=compress_ratio - 1)
    tail_count = torch.minimum(tail_count, (seq - tail_start).clamp_min(0))
    tail = tail_start.unsqueeze(1) + tail_off.unsqueeze(0)
    tail = torch.where(
        tail_off.unsqueeze(0) < tail_count.unsqueeze(1),
        tail,
        torch.full_like(tail, -1),
    )

    packed = torch.cat([idx, tail], dim=1)
    out[row_idx, :packed.shape[1]] = packed.to(torch.int32)


def qsa_select_paged_tokens_reference(
    query,
    compressed_key_cache,
    attn_metadata,
    token_topk,
    compress_ratio,
    out=None,
):
    rows = query.shape[0]
    requests = attn_metadata.seq_lens.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty(
            (rows, output_width), dtype=torch.int32, device=query.device
        )
    out.fill_(-1)
    if not rows:
        return out

    block_topk = token_topk // compress_ratio
    packed_width = block_topk + compress_ratio - 1
    page_size = int(compressed_key_cache.shape[1])
    head_dim = int(query.shape[2])
    divisor = float(head_dim) ** 0.5
    device = query.device

    token_to_req = attn_metadata.token_to_req[:rows].to(torch.long)
    pos_all = attn_metadata.logical_positions[:rows].to(torch.long)
    seq_lens = attn_metadata.seq_lens[:requests]
    block_table = attn_metadata.block_table[:requests]
    tail_off = torch.arange(
        compress_ratio - 1, device=device, dtype=torch.long
    )

    for req_t in torch.unique(token_to_req):
        req = int(req_t.item())
        if req < 0 or req >= requests:
            continue
        sel_all = (token_to_req == req_t).nonzero(as_tuple=False).squeeze(1)
        pos = pos_all[sel_all]
        seq = int(seq_lens[req].item())
        visible_all = _visible_groups(pos + 1, seq, compress_ratio)
        vmax = int(visible_all.max().item())
        if vmax <= 0:
            continue

        n_pages = (vmax + page_size - 1) // page_size
        pages = block_table[req, :n_pages].to(torch.long)
        keys = (
            compressed_key_cache[pages]
            .reshape(-1, head_dim)[:vmax]
            .float()
        )

        for start in range(0, sel_all.numel(), _ROW_CHUNK):
            end = min(start + _ROW_CHUNK, sel_all.numel())
            _pack_row_chunk(
                out,
                query,
                sel_all[start:end],
                pos[start:end],
                visible_all[start:end],
                keys,
                seq,
                block_topk,
                compress_ratio,
                divisor,
                tail_off,
            )

    return out
