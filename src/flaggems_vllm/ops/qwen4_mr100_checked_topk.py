"""Qwen4 decode Top-K: exact score/index keys and one-CTA TLE tie repair."""

import logging
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from flag_gems.fused.qwen4_qsa_decode_topk import _ordered_score
from flaggems_vllm.ops.top_k_per_row_decode import HAS_TLE, top_k_per_row_decode


@triton.jit
def _emit_top(Scores, Out, length, WIDTH: tl.constexpr, K: tl.constexpr):
    col = tl.arange(0, WIDTH)
    score = tl.load(Scores + col, mask=col < length, other=0.0)
    key = (_ordered_score(score).to(tl.uint64) << 32) | (
        0xFFFFFFFF - col.to(tl.uint32)
    ).to(tl.uint64)
    selected = tl.topk(tl.where(col < length, key, 0), K)
    indices = (0xFFFFFFFF - selected.to(tl.uint32)).to(tl.int32)
    tl.store(Out + tl.arange(0, K), indices)


@triton.jit
def piecewise_top(
    Scores,
    Lens,
    Out,
    S_ROW: tl.constexpr,
    O_ROW: tl.constexpr,
    COLS: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    scores = Scores + row * S_ROW
    out = Out + row * O_ROW
    length = tl.minimum(tl.load(Lens + row), COLS).to(tl.int32)
    if length <= 1024:
        _emit_top(scores, out, length, 1024, K)
    elif length <= 2048:
        _emit_top(scores, out, length, 2048, K)
    elif length <= 4096:
        _emit_top(scores, out, length, 4096, K)
    elif length <= 8192:
        _emit_top(scores, out, length, 8192, K)
    else:
        _emit_top(scores, out, length, 16384, K)


@triton.jit
def fused_finish(
    Scores,
    Lens,
    Raw,
    Out,
    S_ROW: tl.constexpr,
    O_ROW: tl.constexpr,
    COLS: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    scores = Scores + row * S_ROW
    slots = tl.arange(0, K)
    length = tl.minimum(tl.load(Lens + row), COLS).to(tl.int32)
    if length <= K:
        idx = tl.where(slots < length, slots, -1)
    else:
        raw = tl.load(Raw + row * K + slots)
        in_range = (raw >= 0) & (raw < length)
        shortlist = tl.load(scores + raw, mask=in_range, other=0.0)
        cutoff = tl.min(tl.where(in_range, _ordered_score(shortlist), 0xFFFFFFFF), 0)
        col = tl.arange(0, WIDTH)
        valid = col < length
        value = tl.load(scores + col, mask=valid, other=0.0)
        score_key = _ordered_score(value)
        gt = valid & (score_key > cutoff)
        eq = valid & (score_key == cutoff)
        count_gt = tl.sum(gt.to(tl.int32), 0)
        ranks = tl.cumsum(eq.to(tl.int32), 0)
        keep = gt | (eq & (ranks <= K - count_gt))
        dest = tl.cumsum(keep.to(tl.int32), 0) - 1
        if (count_gt < K) & (tl.max(dest, 0) == K - 1):
            tmp = tle.gpu.alloc(
                [K],
                dtype=tl.int32,
                layout=None,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            )
            tl.store(tle.gpu.local_ptr(tmp, (tl.maximum(0, dest),)), col, mask=keep)
            tl.debug_barrier()
            idx = tl.load(tle.gpu.local_ptr(tmp, (slots,)))
        else:
            # A coarse radix shortlist can miss the cutoff for exceptional values.
            # The reference packs ordered FP32 bits and the inverse index.
            all_keys = (score_key.to(tl.uint64) << 32) | (
                0xFFFFFFFF - col.to(tl.uint32)
            ).to(tl.uint64)
            top = tl.topk(tl.where(valid, all_keys, 0), K)
            idx = (0xFFFFFFFF - top.to(tl.uint32)).to(tl.int32)
    value = tl.load(scores + idx, mask=idx >= 0, other=0.0)
    keys = (_ordered_score(value).to(tl.uint64) << 32) | (
        0xFFFFFFFF - idx.to(tl.uint32)
    ).to(tl.uint64)
    keys = tl.sort(tl.where(idx >= 0, keys, 0), descending=True)
    tl.store(Out + row * O_ROW + slots, (0xFFFFFFFF - keys.to(tl.uint32)).to(tl.int32))


_observed_shapes = set()


def select(scores, lens, out, mode="fused", warps=8):
    if mode == "fused" and not HAS_TLE:
        raise RuntimeError(
            "The MR-V100 fused selector needs the TLE radix implementation"
        )
    rows, cols = scores.shape
    if (rows, cols, mode) not in _observed_shapes:
        _observed_shapes.add((rows, cols, mode))
        logging.getLogger(__name__).warning(
            "MR-V100 QSA Top-K dispatch rows=%s cols=%s mode=%s", rows, cols, mode
        )
    if mode == "piece":
        piecewise_top[(rows,)](
            scores,
            lens,
            out,
            scores.stride(0),
            out.stride(0),
            cols,
            512,
            num_warps=warps,
        )
    else:
        raw = torch.empty((rows, 512), device=scores.device, dtype=torch.int32)
        top_k_per_row_decode(scores, 1, lens, raw, rows, scores.stride(0), 1, 512)
        fused_finish[(rows,)](
            scores,
            lens,
            raw,
            out,
            scores.stride(0),
            out.stride(0),
            cols,
            triton.next_power_of_2(cols),
            512,
            num_warps=warps,
        )
