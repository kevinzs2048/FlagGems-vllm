# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Split-KV (flash-decoding) paged attention for decode batches.

``flash_attn_varlen_func`` / ``triton_unified_attention`` launch one program
per (query block, head) for a decode step, so a single long sequence is
walked serially by 16 (or 2, with GQA packing) programs.  Here every program
owns one KV head (all of its GQA query heads, padded to BLOCK_M rows) and one
contiguous slice of the context; partial (max, sum, acc) are merged by a
second kernel.

Layout: q ``[num_seqs, Hq, D]`` (one query token per sequence), paged
``k_cache``/``v_cache`` ``[num_blocks, block_size, Hkv, D]``, ``block_table``
``[num_seqs, max_blocks]``, ``seqused_k`` ``[num_seqs]``.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _decode_split_kernel(
    q_ptr, k_ptr, v_ptr, bt_ptr, seqlen_ptr,
    po_ptr, pm_ptr, pl_ptr,
    scale,
    stride_qs, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_bts,
    stride_po_split, stride_po_s, stride_po_h,
    stride_pm_split, stride_pm_s,
    QPK: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    split = tl.program_id(0)
    kvh = tl.program_id(1)
    seq = tl.program_id(2)
    num_splits = tl.num_programs(0)
    L = tl.load(seqlen_ptr + seq)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    qh = kvh * QPK + offs_m
    mrow = offs_m < QPK
    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    # Chunks are dealt round-robin, so a fixed grid (CUDA/HIP-graph safe)
    # covers any runtime length L; idle splits exit without writing (the
    # reduce kernel only merges the first min(num_splits, n_chunks) splits).
    n_chunks = tl.cdiv(L, CHUNK)
    if split >= n_chunks:
        return
    q = tl.load(q_ptr + seq * stride_qs + qh[:, None] * stride_qh + offs_d[None, :],
                mask=mrow[:, None], other=0.0)
    for c in range(split, n_chunks, num_splits):
        start = c * CHUNK
        end = tl.minimum(start + CHUNK, L)
        for t0 in range(start, end, TILE):
            pos = t0 + tl.arange(0, TILE)
            pmask = pos < end
            blk = tl.load(bt_ptr + seq * stride_bts + pos // BLOCK_SIZE, mask=pmask, other=0)
            off = pos % BLOCK_SIZE
            kp = k_ptr + blk[:, None].to(tl.int64) * stride_kb + off[:, None] * stride_ks \
                + kvh * stride_kh + offs_d[None, :]
            vp = v_ptr + blk[:, None].to(tl.int64) * stride_vb + off[:, None] * stride_vs \
                + kvh * stride_vh + offs_d[None, :]
            kt = tl.load(kp, mask=pmask[:, None], other=0.0)
            s = tl.dot(q, tl.trans(kt)) * scale
            s = tl.where(pmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            vt = tl.load(vp, mask=pmask[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
            m_i = m_new
    tl.store(po_ptr + split * stride_po_split + seq * stride_po_s + qh[:, None] * stride_po_h
             + offs_d[None, :], acc, mask=mrow[:, None])
    tl.store(pm_ptr + split * stride_pm_split + seq * stride_pm_s + qh, m_i, mask=mrow)
    tl.store(pl_ptr + split * stride_pm_split + seq * stride_pm_s + qh, l_i, mask=mrow)


@triton.jit
def _decode_reduce_kernel(
    po_ptr, pm_ptr, pl_ptr, out_ptr, seqlen_ptr,
    num_splits,
    stride_po_split, stride_po_s, stride_po_h,
    stride_pm_split, stride_pm_s,
    stride_os, stride_oh,
    D: tl.constexpr,
    SPLIT_P2: tl.constexpr,
    CHUNK: tl.constexpr,
):
    h = tl.program_id(0)
    seq = tl.program_id(1)
    L = tl.load(seqlen_ptr + seq)
    n_active = tl.minimum(num_splits, tl.cdiv(L, CHUNK))
    sp = tl.arange(0, SPLIT_P2)
    smask = sp < n_active
    m = tl.load(pm_ptr + sp * stride_pm_split + seq * stride_pm_s + h, mask=smask,
                other=float("-inf"))
    l = tl.load(pl_ptr + sp * stride_pm_split + seq * stride_pm_s + h, mask=smask, other=0.0)
    m_max = tl.max(m, axis=0)
    w = tl.where(smask & (m > float("-inf")), tl.exp(m - m_max), 0.0)
    denom = tl.sum(l * w, axis=0)
    # L == 0 (e.g. graph-padded slots): no split ran, output 0 like
    # flash_attn instead of 0/0 = NaN
    denom = tl.where(denom > 0, denom, 1.0)
    offs_d = tl.arange(0, D)
    po = tl.load(po_ptr + sp[:, None] * stride_po_split + seq * stride_po_s + h * stride_po_h
                 + offs_d[None, :], mask=smask[:, None], other=0.0)
    o = tl.sum(po * w[:, None], axis=0) / denom
    tl.store(out_ptr + seq * stride_os + h * stride_oh + offs_d, o.to(out_ptr.dtype.element_ty))


def paged_decode_splitkv(q, k_cache, v_cache, out, block_table, seqused_k,
                         max_seqlen_k, softmax_scale, chunk=None, tile=None, warps=None):
    """out[s, h, :] = softmax(q[s, h] K_s^T * scale) V_s for one query/sequence."""
    logger.debug("GEMS PAGED DECODE SPLITKV")
    S, HQ, D = q.shape
    HK = k_cache.shape[2]
    QPK = HQ // HK
    BLOCK_SIZE = k_cache.shape[1]
    assert D == triton.next_power_of_2(D), "head_size must be a power of 2"
    # gfx1150 sweep (Hq=16, Hkv=2, D=256, 1 seq): tile 16 + chunk 128/256
    # -> 3000 tok 89 us (69 GB/s) vs 313 us for flash_attn_varlen_func.
    if chunk is None:
        chunk = 128 if max_seqlen_k <= 1536 else 256
    # Grid size only affects speed: chunks are distributed round-robin, so a
    # graph captured with a short max_seqlen_k stays correct for longer L.
    num_splits = min(64, max(16, triton.cdiv(max_seqlen_k, chunk)))
    BLOCK_M = max(16, triton.next_power_of_2(QPK))
    TILE = tile or 16
    if warps is None:
        warps = 8 if max_seqlen_k <= 1536 else 4
    po = torch.empty((num_splits, S, HQ, D), device=q.device, dtype=torch.float32)
    pm = torch.empty((num_splits, S, HQ), device=q.device, dtype=torch.float32)
    pl = torch.empty((num_splits, S, HQ), device=q.device, dtype=torch.float32)
    with torch.cuda.device(q.device):
        _decode_split_kernel[(num_splits, HK, S)](
            q, k_cache, v_cache, block_table, seqused_k, po, pm, pl, softmax_scale,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            block_table.stride(0),
            po.stride(0), po.stride(1), po.stride(2),
            pm.stride(0), pm.stride(1),
            QPK=QPK, D=D, BLOCK_SIZE=BLOCK_SIZE, BLOCK_M=BLOCK_M, TILE=TILE, CHUNK=chunk,
            num_warps=warps, num_stages=1,
        )
        _decode_reduce_kernel[(HQ, S)](
            po, pm, pl, out, seqused_k, num_splits,
            po.stride(0), po.stride(1), po.stride(2),
            pm.stride(0), pm.stride(1),
            out.stride(0), out.stride(1),
            D=D, SPLIT_P2=triton.next_power_of_2(num_splits), CHUNK=chunk,
            num_warps=4,
        )
    return out
