# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Graph-safe QSA indexer selection for head_dim != 128 (e.g. dense Qwen4 256).

The CANN LightningIndexerV2 arch22 kernels hardcode HEAD_DIM=128, so a
256-dim indexer cannot use them.  The previous PyTorch reference is correct
but performs ``.item()`` / ``.tolist()`` / per-request host loops, which
forces a device sync per QSA layer and prevents ACL graph capture.

This module keeps the exact compact contract used by ``qsa_select_vec.py``:

    columns [0, block_topk)      -> selected compressed-group IDs (-1 padded)
    columns [block_topk, +ratio) -> causal tail original-token IDs (-1 padded)

Decode (one live token row per request, ``rows <= requests``) is executed
fully on device:

1. a Triton kernel writes ``sum_h ReLU(q_h . k_g) / sqrt(D)`` for every
   compressed group of every row into a fixed-size ``[rows, max_groups]``
   fp32 buffer (no host sync);
2. ``torch.topk`` selects ``block_topk`` groups;
3. a vectorized pack step writes group IDs + causal tail into ``out``.

No Python loop depends on a device value, and all shapes are static, so the
path is capturable by ACL graph.  Prefill (``rows > requests``) still uses
the existing chunk-vectorized reference: it shares compressed keys across
the many rows of a request, which the per-row gather below would duplicate.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from vllm.logger import init_logger

from .qsa_select_vec import qsa_select_paged_tokens_reference

logger = init_logger(__name__)

__all__ = ["qsa_select_paged_tokens_256"]

_NEG_INF = -1.0e30
_BLOCK_G = 128


@triton.jit
def _qsa_score_256_kernel(
    q_ptr,
    cache_ptr,
    bt_ptr,
    t2r_ptr,
    pos_ptr,
    seq_ptr,
    out_ptr,
    requests,
    max_groups,
    q_stride_row,
    cache_stride_page,
    cache_stride_off,
    bt_stride_req,
    num_cache_pages,
    page_size,
    SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    row = tl.program_id(0)
    gb = tl.program_id(1)

    req_raw = tl.load(t2r_ptr + row).to(tl.int32)
    valid_req = (req_raw >= 0) & (req_raw < requests)
    req = tl.where(valid_req, req_raw, 0)

    seq = tl.load(seq_ptr + req).to(tl.int32)
    pos = tl.load(pos_ptr + row).to(tl.int32)
    pos1 = pos + 1
    visible = tl.minimum(pos1 // RATIO, seq // RATIO)
    visible = tl.where(valid_req, visible, 0)
    visible = tl.maximum(visible, 0)

    g = gb * BLOCK_G + tl.arange(0, BLOCK_G)
    g_mask = (g < visible) & (g < max_groups)

    page = g // page_size
    off = g % page_size
    # Clamp everything that is only read under a false mask, so a masked
    # load can never form an out-of-range address on CANN.
    page_c = tl.minimum(page, tl.maximum(num_cache_pages - 1, 0))
    phys = tl.load(
        bt_ptr + req.to(tl.int64) * bt_stride_req + page_c.to(tl.int64),
        mask=g_mask,
        other=0,
    ).to(tl.int64)
    phys = tl.minimum(
        tl.maximum(phys, 0), tl.maximum(num_cache_pages - 1, 0)
    )

    d = tl.arange(0, DIM)
    k = tl.load(
        cache_ptr
        + phys[:, None] * cache_stride_page
        + off[:, None].to(tl.int64) * cache_stride_off
        + d[None, :].to(tl.int64),
        mask=g_mask[:, None],
        other=0.0,
    )

    h = tl.arange(0, HEADS)
    q = tl.load(
        q_ptr + row * q_stride_row + h[:, None] * DIM + d[None, :]
    )

    dots = tl.dot(q, tl.trans(k))
    scores = tl.sum(tl.maximum(dots, 0.0), axis=0) * SCALE

    tl.store(
        out_ptr + row * max_groups + g,
        tl.where(g_mask, scores, -1.0e30),
        mask=g < max_groups,
    )


def _decode_select_256(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None,
) -> torch.Tensor:
    rows, heads, dim = query.shape
    requests = attn_metadata.seq_lens.shape[0]
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    packed_width = block_topk + compress_ratio - 1
    page_size = int(compressed_key_cache.shape[1])
    num_cache_pages = int(compressed_key_cache.shape[0])

    if out is None:
        out = torch.empty(
            (rows, output_width), dtype=torch.int32, device=query.device
        )
    out.fill_(-1)
    if rows == 0:
        return out

    # Static upper bound on compressed groups per request.  block_table is
    # [requests, ceil(max_seq/ratio/page_size)], so width * page_size is
    # max_seq/ratio.
    max_groups = int(attn_metadata.block_table.shape[1]) * page_size
    if max_groups <= 0:
        return out
    max_groups = max(max_groups, block_topk)

    token_to_req = attn_metadata.token_to_req[:rows]
    positions = attn_metadata.logical_positions[:rows]
    seq_lens = attn_metadata.seq_lens[:requests]
    block_table = attn_metadata.block_table[:requests]

    scores = torch.empty(
        (rows, max_groups), dtype=torch.float32, device=query.device
    )
    _qsa_score_256_kernel[(rows, triton.cdiv(max_groups, _BLOCK_G))](
        query,
        compressed_key_cache,
        block_table,
        token_to_req,
        positions,
        seq_lens,
        scores,
        requests,
        max_groups,
        query.stride(0),
        compressed_key_cache.stride(0),
        compressed_key_cache.stride(1),
        block_table.stride(0),
        num_cache_pages,
        page_size,
        SCALE=float(dim) ** -0.5,
        HEADS=heads,
        DIM=dim,
        RATIO=compress_ratio,
        BLOCK_G=_BLOCK_G,
    )

    k = min(block_topk, max_groups)
    topk_idx = torch.topk(scores, k, dim=1, largest=True, sorted=True).indices
    if k < block_topk:
        pad = torch.full(
            (rows, block_topk - k),
            -1,
            dtype=topk_idx.dtype,
            device=topk_idx.device,
        )
        topk_idx = torch.cat([topk_idx, pad], dim=1)

    # Recompute the same visibility bound in the pack step (cheap, keeps the
    # kernel interface small).  Invalid request rows have zero visibility.
    valid_req = (token_to_req >= 0) & (token_to_req < requests)
    req_c = torch.where(valid_req, token_to_req, torch.zeros_like(token_to_req))
    seq = seq_lens[req_c]
    seq = torch.where(valid_req, seq, torch.zeros_like(seq))
    pos1 = positions + 1
    visible = torch.minimum(pos1 // compress_ratio, seq // compress_ratio)
    visible = torch.where(valid_req, visible, torch.zeros_like(visible))
    visible = visible.clamp_min(0)

    topk_idx = torch.where(
        topk_idx < visible.unsqueeze(1),
        topk_idx,
        torch.full_like(topk_idx, -1),
    )

    tail_start = (pos1 // compress_ratio) * compress_ratio
    tail_count = (pos1 - tail_start).clamp(max=compress_ratio - 1)
    tail_count = torch.minimum(
        tail_count, (seq - tail_start).clamp_min(0)
    )
    tail_off = torch.arange(compress_ratio - 1, device=query.device)
    tail = tail_start.unsqueeze(1) + tail_off.unsqueeze(0)
    tail = torch.where(
        tail_off.unsqueeze(0) < tail_count.unsqueeze(1),
        tail,
        torch.full_like(tail, -1),
    )

    packed = torch.cat([topk_idx, tail], dim=1).to(torch.int32)
    out[:, :packed_width] = packed[:, :packed_width]
    return out


def qsa_select_paged_tokens_256(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select QSA groups for a non-128 indexer head dimension.

    Decode uses the graph-safe Triton path.  Prefill keeps the existing
    chunk-vectorized reference, which shares keys across a request's rows.
    """
    rows = query.shape[0]
    requests = attn_metadata.seq_lens.shape[0]
    if rows == 0 or rows > requests:
        logger.info_once(
            "QSA 256 selection: using chunk-vectorized reference for prefill "
            "(rows=%d > requests=%d).",
            rows,
            requests,
        )
        return qsa_select_paged_tokens_reference(
            query,
            compressed_key_cache,
            attn_metadata,
            token_topk,
            compress_ratio,
            out,
        )
    logger.info_once(
        "QSA 256 selection: using graph-safe Triton decode path."
    )
    return _decode_select_256(
        query,
        compressed_key_cache,
        attn_metadata,
        token_topk,
        compress_ratio,
        out,
    )
