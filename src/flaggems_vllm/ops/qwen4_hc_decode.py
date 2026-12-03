"""Qwen4 hyper-connection mix for decode-sized batches (M <= 4) in two launches.

Unfused path per mix (5 launches): hc_combine_norm -> down|inject GEMV -> hc_silu ->
up GEMV -> hc_gate_mix. Here:
  A: [combine] + grouped Gemma RMSNorm + down|inject GEMV  (every program recomputes the
     tiny norm statistics; program 0 writes the new residual streams and xn)
  B: silu(lora / HC) + up GEMV + sigmoid-gated mean over the HC streams (the [M, HC*D]
     gate never reaches memory)
Rounding points match the unfused kernels (combine result, lora, silu output, gate and the
mixed output are bf16)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _hc_down_kernel(res_ptr, blk_ptr, inj_ptr, nw_ptr, wd_ptr, out_res_ptr, xn_ptr, down_ptr,
                    M, N_DOWN, stride_res, stride_blk, stride_inj, stride_down,
                    HC_DIM: tl.constexpr, HC: tl.constexpr, EPS: tl.constexpr, COMBINE: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    D: tl.constexpr = HC * HC_DIM
    offs_m = tl.arange(0, BLOCK_M); mask_m = offs_m < M
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N); mask_n = offs_n < N_DOWN
    offs_hc = tl.arange(0, HC)
    if COMBINE:
        injl = tl.load(inj_ptr + offs_m[:, None] * stride_inj + offs_hc[None, :], mask=mask_m[:, None], other=0.0)
        injs = 2.0 * tl.sigmoid(injl.to(tl.float32) / HC)          # [BM, HC]
    # pass 1: per-stream sum of squares of the (rounded) combined residual
    rrms = tl.zeros((BLOCK_M, HC), dtype=tl.float32)
    for s in tl.static_range(HC):
        ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
        if COMBINE:
            inj_s = tl.sum(tl.where(offs_hc[None, :] == s, injs, 0.0), axis=1)   # [BM]
        for k0 in range(0, HC_DIM, BLOCK_K):
            k = k0 + offs_k
            r = tl.load(res_ptr + offs_m[:, None] * stride_res + s * HC_DIM + k[None, :], mask=mask_m[:, None], other=0.0)
            if COMBINE:
                b = tl.load(blk_ptr + offs_m[:, None] * stride_blk + k[None, :], mask=mask_m[:, None], other=0.0)
                o = (r.to(tl.float32) + b.to(tl.float32) * inj_s[:, None]).to(r.dtype).to(tl.float32)
            else:
                o = r.to(tl.float32)
            ss += tl.sum(o * o, axis=1)
        rr = tl.rsqrt(ss / HC_DIM + EPS)
        rrms += tl.where(offs_hc[None, :] == s, rr[:, None], 0.0)
    # pass 2: recompute xn chunk by chunk and stream the down|inject weights once
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in tl.static_range(HC):
        rr = tl.sum(tl.where(offs_hc[None, :] == s, rrms, 0.0), axis=1)
        if COMBINE:
            inj_s = tl.sum(tl.where(offs_hc[None, :] == s, injs, 0.0), axis=1)
        for k0 in range(0, HC_DIM, BLOCK_K):
            k = k0 + offs_k
            r = tl.load(res_ptr + offs_m[:, None] * stride_res + s * HC_DIM + k[None, :], mask=mask_m[:, None], other=0.0)
            if COMBINE:
                b = tl.load(blk_ptr + offs_m[:, None] * stride_blk + k[None, :], mask=mask_m[:, None], other=0.0)
                o = (r.to(tl.float32) + b.to(tl.float32) * inj_s[:, None]).to(r.dtype)
            else:
                o = r
            w = tl.load(nw_ptr + s * HC_DIM + k).to(tl.float32)
            y = o.to(tl.float32) * rr[:, None]
            y = (y + y * w[None, :]).to(r.dtype)                     # xn (bf16)
            if pid == 0:
                if COMBINE:
                    tl.store(out_res_ptr + offs_m[:, None] * D + s * HC_DIM + k[None, :], o, mask=mask_m[:, None])
                tl.store(xn_ptr + offs_m[:, None] * D + s * HC_DIM + k[None, :], y, mask=mask_m[:, None])
            wd = tl.load(wd_ptr + offs_n.to(tl.int64)[:, None] * D + s * HC_DIM + k[None, :],
                         mask=mask_n[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(y.to(tl.float32)[:, None, :] * wd[None, :, :], axis=2)
    tl.store(down_ptr + offs_m[:, None] * stride_down + offs_n[None, :], acc.to(down_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _hc_up_mix_kernel(down_ptr, wu_ptr, xn_ptr, out_ptr, M, stride_down,
                      HC_DIM: tl.constexpr, HC: tl.constexpr, LORA: tl.constexpr,
                      BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    D: tl.constexpr = HC * HC_DIM
    offs_m = tl.arange(0, BLOCK_M); mask_m = offs_m < M
    offs_l = tl.arange(0, LORA)
    offs_h = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    lo = tl.load(down_ptr + offs_m[:, None] * stride_down + offs_l[None, :], mask=mask_m[:, None], other=0.0)
    x = lo.to(tl.float32) / HC
    sl = (x * tl.sigmoid(x)).to(lo.dtype).to(tl.float32)            # [BM, LORA] (bf16-rounded silu)
    acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
    for s in tl.static_range(HC):
        rows = s * HC_DIM + offs_h
        wu = tl.load(wu_ptr + rows.to(tl.int64)[:, None] * LORA + offs_l[None, :]).to(tl.float32)   # [BH, LORA]
        g = tl.sum(sl[:, None, :] * wu[None, :, :], axis=2)                                      # [BM, BH]
        g = g.to(lo.dtype).to(tl.float32)
        xn = tl.load(xn_ptr + offs_m[:, None] * D + rows[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        acc += tl.sigmoid(g) * xn
    acc /= HC
    tl.store(out_ptr + offs_m[:, None] * HC_DIM + offs_h[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])


def hc_mix_decode(residual, norm_weight, w_down, w_up, eps, hc_count, lora_rank,
                  block_output=None, injection_logits=None, cfg=None):
    """Returns (new_residual, block_input, down_out[M, N_down]); injection = down_out[:, lora:lora+hc]."""
    M, D = residual.shape
    HC_DIM = D // hc_count
    N_down = w_down.shape[0]
    combine = block_output is not None
    BM = triton.next_power_of_2(M)
    # gfx1151 cold-weight sweep (opt/test_hc_split.txt): M=1 A 24.7 -> 23.6 us, B 30.3 -> 20.7 us;
    # M=2 A 30.7 -> 25.5 us, B 30.3 -> 20.9 us (vs hc_combine_norm + linear / hc_silu + linear + gate_mix)
    bn, bk, wa, bh, wb = cfg or ((4, 2048, 4, 4, 2) if M == 1 else (8, 2048, 8, 4, 2))
    new_res = torch.empty_like(residual) if combine else residual
    xn = torch.empty_like(residual)
    down = torch.empty((M, N_down), dtype=residual.dtype, device=residual.device)
    _hc_down_kernel[(triton.cdiv(N_down, bn),)](
        residual, block_output if combine else residual, injection_logits if combine else residual,
        norm_weight, w_down, new_res, xn, down, M, N_down,
        residual.stride(0), block_output.stride(0) if combine else 0,
        injection_logits.stride(0) if combine else 0, down.stride(0),
        HC_DIM=HC_DIM, HC=hc_count, EPS=eps, COMBINE=combine, BLOCK_M=BM, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=wa, num_stages=1)
    out = torch.empty((M, HC_DIM), dtype=residual.dtype, device=residual.device)
    _hc_up_mix_kernel[(triton.cdiv(HC_DIM, bh),)](
        down, w_up, xn, out, M, down.stride(0), HC_DIM=HC_DIM, HC=hc_count, LORA=lora_rank,
        BLOCK_M=BM, BLOCK_H=bh, num_warps=wb, num_stages=1)
    return new_res, out, down
