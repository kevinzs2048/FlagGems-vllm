# Copyright (c) 2026 BAAI. All rights reserved.
"""QSA sparse prefill attention over per-tile unions of selected blocks.

vLLM's ``qsa_sparse_paged_attention`` runs one program per (query row, KV
head): every row gathers its own 2051 selected K/V rows, so K/V traffic is
rows x 2051 x 2 x 256 x 2 B per KV head and ``tl.dot`` has M = 8 (the GQA
group).  Consecutive query rows of one request select largely the same
4-token blocks, so here a tile of R consecutive rows shares one pass over
the *union* of their selected blocks:

  1. ``_qsa_union_bits_kernel``: bitmap[tile, block] |= 1 << (row - tile_start)
     for every selected token, and lim[row] = max selected token.
  2. ``_qsa_union_compact_kernel``: per tile, the nonzero blocks in ascending
     order (ids + row bitmasks).
  3. ``_qsa_union_attn_kernel``: M = R x GROUP query rows x heads against the
     union keys; key n is visible to row j iff bit j of its block is set and
     token(n) <= lim[j].

Exactness: row j's selection S_j is (complete selected blocks) U (the causal
tail of its open block, tokens up to its position p).  The bit of every block
touching S_j is set; the only extra tokens of those blocks lie in the tail
block after p, and p = max(S_j) whenever the tail is non-empty (otherwise
every set block is complete and lies below max(S_j)).  So the mask selects
exactly S_j and the result is the same softmax-weighted sum over S_j
(summation order differs).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _build_tile_metadata(requests, starts, sizes, req_ids, N: tl.constexpr,
                         REQUESTS: tl.constexpr, R: tl.constexpr, WIDTH: tl.constexpr):
    # vLLM packs each request contiguously, including mixed decode/prefill.
    tile = tl.program_id(0)
    row = tl.arange(0, WIDTH)
    owner = tl.load(requests + row, mask=row < N, other=-1)
    start = 0
    size = 0
    req_id = 0
    first_tile = 0
    for req in tl.static_range(REQUESTS):
        length = tl.sum((owner == req).to(tl.int32), 0)
        first_row = tl.min(tl.where(owner == req, row, N), 0)
        tiles = tl.cdiv(length, R)
        offset = (tile - first_tile) * R
        selected = (tile >= first_tile) & (tile < first_tile + tiles)
        start = tl.where(selected, first_row + offset, start)
        size = tl.where(selected, tl.minimum(R, length - offset), size)
        req_id = tl.where(selected, req, req_id)
        first_tile += tiles
    tl.store(starts + tile, start)
    tl.store(sizes + tile, size)
    tl.store(req_ids + tile, req_id)


@triton.jit
def _qsa_union_bits_kernel(
    idx_ptr, tile_start_ptr, tile_rows_ptr, bitmap_ptr, lim_ptr,
    stride_idx, NBLK,
    W: tl.constexpr, CR: tl.constexpr, CHUNK: tl.constexpr,
):
    t = tl.program_id(0)
    j = tl.program_id(1)
    nr = tl.load(tile_rows_ptr + t)
    if j < nr:
        row = tl.load(tile_start_ptr + t) + j
        mx = tl.full((CHUNK,), -1, tl.int32)
        bit = (1 << j).to(tl.int32)
        for c in tl.static_range(0, W, CHUNK):
            cols = c + tl.arange(0, CHUNK)
            idx = tl.load(idx_ptr + row.to(tl.int64) * stride_idx + cols, mask=cols < W, other=-1)
            # one atomic per block: first token of an expanded block, or any tail token
            take = (idx >= 0) & (idx // CR < NBLK) & (((idx % CR) == 0) | (cols >= W - (CR - 1)) | (cols == 0))
            blk = tl.where(idx >= 0, idx // CR, 0)
            tl.atomic_or(bitmap_ptr + t.to(tl.int64) * NBLK + blk, bit, mask=take, sem="relaxed")
            mx = tl.maximum(mx, idx)
        tl.store(lim_ptr + row, tl.max(mx, axis=0))


@triton.jit
def _qsa_union_compact_kernel(
    bitmap_ptr, tile_start_ptr, tile_rows_ptr, lim_ptr, ublk_ptr, ubits_ptr, count_ptr,
    NBLK, UMAX, CR: tl.constexpr, CHUNK: tl.constexpr, RMAX: tl.constexpr,
):
    t = tl.program_id(0)
    nr = tl.load(tile_rows_ptr + t)
    rr = tl.arange(0, RMAX)
    lims = tl.load(lim_ptr + tl.load(tile_start_ptr + t) + rr, mask=rr < nr, other=-1)
    nb = tl.minimum(tl.max(lims, axis=0) // CR + 1, NBLK)
    base = 0
    for c in range(0, nb, CHUNK):
        offs = c + tl.arange(0, CHUNK)
        bits = tl.load(bitmap_ptr + t.to(tl.int64) * NBLK + offs, mask=offs < nb, other=0)
        nz = bits != 0
        pos = base + tl.cumsum(nz.to(tl.int32), axis=0) - 1
        tl.store(ublk_ptr + t.to(tl.int64) * UMAX + pos, offs, mask=nz)
        tl.store(ubits_ptr + t.to(tl.int64) * UMAX + pos, bits, mask=nz)
        base += tl.sum(nz.to(tl.int32), axis=0)
    tl.store(count_ptr + t, base)


@triton.jit
def _qsa_union_attn_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr, gate_ptr,
    tile_start_ptr, tile_rows_ptr, tile_req_ptr, lim_ptr,
    ublk_ptr, ubits_ptr, count_ptr, block_table_ptr,
    stride_qm, stride_qh, stride_om, stride_oh,
    stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh,
    stride_bt, TABLE_WIDTH, NBLOCKS, UMAX, sm_scale_log2,
    GROUP: tl.constexpr, R: tl.constexpr, HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr, CR: tl.constexpr, BB: tl.constexpr,
):
    BM: tl.constexpr = R * GROUP
    BN: tl.constexpr = BB * CR
    t = tl.program_id(0)
    h = tl.program_id(1)
    rs = tl.load(tile_start_ptr + t)
    nr = tl.load(tile_rows_ptr + t)
    req = tl.load(tile_req_ptr + t)
    cnt = tl.load(count_ptr + t)

    m = tl.arange(0, BM)
    j = m // GROUP
    head = h * GROUP + (m % GROUP)
    rowv = j < nr
    qrow = (rs + j).to(tl.int64)
    d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + qrow[:, None] * stride_qm + head[:, None] * stride_qh + d[None, :],
                mask=rowv[:, None], other=0.0)
    lim = tl.load(lim_ptr + qrow, mask=rowv, other=-1)

    n = tl.arange(0, BN)
    m_i = tl.full((BM,), -1.0e20, tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), tl.float32)
    ub_base = ublk_ptr + t.to(tl.int64) * UMAX
    bits_base = ubits_ptr + t.to(tl.int64) * UMAX
    bt_base = block_table_ptr + req.to(tl.int64) * stride_bt
    for u0 in range(0, cnt, BB):
        ui = u0 + n // CR
        vn = ui < cnt
        blk = tl.load(ub_base + ui, mask=vn, other=0)
        bits = tl.load(bits_base + ui, mask=vn, other=0)
        tok = blk * CR + (n % CR)
        vn = vn & (tok // PAGE < TABLE_WIDTH)
        page = tl.load(bt_base + tok // PAGE, mask=vn, other=-1).to(tl.int64)
        vn = vn & (page >= 0) & (page < NBLOCKS)
        page = tl.maximum(page, 0)
        off = tok % PAGE
        kk = tl.load(k_ptr + page[None, :] * stride_kb + off[None, :] * stride_kt
                     + h * stride_kh + d[:, None], mask=vn[None, :], other=0.0)
        vv = tl.load(v_ptr + page[:, None] * stride_vb + off[:, None] * stride_vt
                     + h * stride_vh + d[None, :], mask=vn[:, None], other=0.0)
        s = tl.dot(q, kk) * sm_scale_log2
        vis = vn[None, :] & (((bits[None, :] >> j[:, None]) & 1) != 0) & (tok[None, :] <= lim[:, None])
        s = tl.where(vis, s, -1.0e20)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.where(vis, tl.math.exp2(s - m_new[:, None]), 0.0)
        acc = tl.dot(p.to(vv.dtype), vv, acc=acc * alpha[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
    o = tl.where((l_i > 0)[:, None], acc / tl.maximum(l_i, 1.0e-20)[:, None], 0.0)
    gate = tl.load(gate_ptr + (qrow[:, None] * (GROUP * tl.num_programs(1)) + head[:, None]) * HEAD_DIM + d[None, :],
                   mask=rowv[:, None], other=0).to(tl.float32)
    o = o.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(gate)
    tl.store(out_ptr + qrow[:, None] * stride_om + head[:, None] * stride_oh + d[None, :],
             o.to(out_ptr.dtype.element_ty), mask=rowv[:, None])


def qsa_union_attention(q, k_cache, v_cache, indices, block_table, token_to_req,
                        output_gate, out=None):
    """MR-V100 BF16 prefill with four-token compressed blocks and a packed count column."""
    n, H, D = q.shape
    KVH = k_cache.shape[2]
    G = H // KVH
    W = indices.shape[1] - 1
    R, BB, compress_ratio = 16, 8, 4
    dev = q.device
    requests = block_table.shape[0]
    T = triton.cdiv(n, R) + requests - 1
    meta = torch.empty((3, T), device=dev, dtype=torch.int32)
    tile_start, tile_rows, tile_req = meta.unbind(0)
    _build_tile_metadata[(T,)](
        token_to_req, tile_start, tile_rows, tile_req, n, requests, R,
        triton.next_power_of_2(n), num_warps=4)
    page = k_cache.shape[1]
    nblk = block_table.shape[1] * page // compress_ratio + 1
    bitmap = torch.zeros((T, nblk), dtype=torch.int32, device=dev)
    lim = torch.empty(n, dtype=torch.int32, device=dev)
    _qsa_union_bits_kernel[(T, R)](
        indices, tile_start, tile_rows, bitmap, lim, indices.stride(0), nblk,
        W=W, CR=compress_ratio, CHUNK=1024, num_warps=4)
    umax = min(nblk, R * W)
    ublk = torch.empty((T, umax), dtype=torch.int32, device=dev)
    ubits = torch.empty((T, umax), dtype=torch.int32, device=dev)
    count = torch.empty(T, dtype=torch.int32, device=dev)
    _qsa_union_compact_kernel[(T,)](
        bitmap, tile_start, tile_rows, lim, ublk, ubits, count, nblk, umax,
        CR=compress_ratio, CHUNK=1024, RMAX=triton.next_power_of_2(R), num_warps=4)
    if out is None:
        out = torch.empty_like(q)
    scale = D ** -0.5
    _qsa_union_attn_kernel[(T, KVH)](
        q, k_cache, v_cache, out, output_gate, tile_start, tile_rows, tile_req, lim,
        ublk, ubits, count, block_table,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_table.stride(0), block_table.shape[1], k_cache.shape[0], umax, scale * 1.4426950408889634,
        GROUP=G, R=R, HEAD_DIM=D, PAGE=page, CR=compress_ratio, BB=BB,
        num_warps=8, num_stages=1)
    return out
