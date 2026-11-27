# Copyright (c) 2026 BAAI. All rights reserved.
"""GQA-packed causal prefill attention over a paged KV cache (gfx1151: 2.9-3.3x
flash_attn_varlen_func at head_dim 256, 8 query heads per KV head)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_causal_attn_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    tile_start_ptr, tile_rows_ptr, tile_req_ptr, tile_pos_ptr, block_table_ptr,
    stride_qm, stride_qh, stride_om, stride_oh,
    stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh,
    stride_bt, sm_scale_log2,
    GROUP: tl.constexpr, R: tl.constexpr, HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr, BN: tl.constexpr,
):
    """Causal prefill attention over a paged cache, GQA-packed: one program is
    R query rows x GROUP heads (M = R * GROUP) of one KV head, so every K/V
    tile is read once per GROUP heads instead of once per head."""
    BM: tl.constexpr = R * GROUP
    t = tl.program_id(0)
    h = tl.program_id(1)
    rs = tl.load(tile_start_ptr + t)
    nr = tl.load(tile_rows_ptr + t)
    req = tl.load(tile_req_ptr + t)
    pos0 = tl.load(tile_pos_ptr + t)
    m = tl.arange(0, BM)
    j = m // GROUP
    head = h * GROUP + (m % GROUP)
    rowv = j < nr
    qrow = (rs + j).to(tl.int64)
    d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + qrow[:, None] * stride_qm + head[:, None] * stride_qh + d[None, :],
                mask=rowv[:, None], other=0.0)
    pos = pos0 + j
    n = tl.arange(0, BN)
    m_i = tl.full((BM,), -1.0e20, tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), tl.float32)
    bt_base = block_table_ptr + req.to(tl.int64) * stride_bt
    kv_end = pos0 + nr  # keys [0, kv_end)
    for s0 in range(0, kv_end, BN):
        tok = s0 + n
        vn = tok < kv_end
        page = tl.load(bt_base + tok // PAGE, mask=vn, other=0).to(tl.int64)
        off = tok % PAGE
        kk = tl.load(k_ptr + page[None, :] * stride_kb + off[None, :] * stride_kt
                     + h * stride_kh + d[:, None], mask=vn[None, :], other=0.0)
        vv = tl.load(v_ptr + page[:, None] * stride_vb + off[:, None] * stride_vt
                     + h * stride_vh + d[None, :], mask=vn[:, None], other=0.0)
        s = tl.dot(q, kk) * sm_scale_log2
        vis = tok[None, :] <= pos[:, None]
        s = tl.where(vis, s, -1.0e20)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.where(vis, tl.math.exp2(s - m_new[:, None]), 0.0)
        acc = tl.dot(p.to(vv.dtype), vv, acc=acc * alpha[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
    o = acc / tl.maximum(l_i, 1.0e-20)[:, None]
    tl.store(out_ptr + qrow[:, None] * stride_om + head[:, None] * stride_oh + d[None, :],
             o.to(out_ptr.dtype.element_ty), mask=rowv[:, None])


def gqa_paged_causal_attention(q, k_cache, v_cache, block_table, row_ranges, range_reqs,
                               range_pos0, out=None, scale=None, R=16, BN=64, warps=8,
                               stages=1):
    """Causal attention for prefill rows. q [n, H, D]; k/v caches
    [blocks, page, KVH, D]; ``row_ranges`` [(a, b)] rows of one request each,
    ``range_reqs`` its block-table row, ``range_pos0`` the position of row a."""
    n, H, D = q.shape
    KVH = k_cache.shape[2]
    G = H // KVH
    ts, tr, tq, tp = [], [], [], []
    for (a, b), r, p0 in zip(row_ranges, range_reqs, range_pos0):
        for s in range(a, b, R):
            ts.append(s)
            tr.append(min(R, b - s))
            tq.append(r)
            tp.append(p0 + (s - a))
    if out is None:
        out = torch.empty_like(q)
    if not ts:
        return out
    meta = torch.tensor([ts, tr, tq, tp], dtype=torch.int32).to(q.device, non_blocking=True)
    scale = D ** -0.5 if scale is None else scale
    _gqa_causal_attn_kernel[(len(ts), KVH)](
        q, k_cache, v_cache, out, meta[0], meta[1], meta[2], meta[3], block_table,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_table.stride(0), scale * 1.4426950408889634,
        GROUP=G, R=R, HEAD_DIM=D, PAGE=k_cache.shape[1], BN=BN,
        num_warps=warps, num_stages=stages)
    return out

__all__ = ["gqa_paged_causal_attention"]
