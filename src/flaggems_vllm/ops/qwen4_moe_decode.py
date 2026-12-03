# Copyright (c) 2026 BAAI. All rights reserved.
"""Qwen4/Qwen3-Next W8A8 MoE block for decode (M <= 2 tokens) in two launches.

Replaces quant(x) -> [shared gate_up GEMV, silu_and_mul, quant, down GEMV, gate GEMV, sigmoid, mul]
and [routed gate_up GEMV, silu_and_mul, quant, routed down GEMV (x topk weight), moe_sum, add]
(~14 launches per layer) with:

  kernel A  per (token, slot) pair, slot = 0..top_k-1 routed expert, slot top_k = shared expert:
            x -> int8 (per-token dynamic, two-pass absmax) -> gate/up int8 GEMV (BLOCK_I rows each)
            -> bf16 gate, bf16 up -> bf16(silu(gate) * up) -> act[pair, I]
            programs of the shared slot with pid_i == 0 also compute the shared expert gate logit
            bf16(x . w_gate) (BF16 weight, fp32 accumulate)
  kernel B  per (token, BLOCK_N output columns): for each slot, act row -> int8 (dynamic, in registers,
            I = 512 fits) -> down int8 GEMV -> bf16 y; routed: bf16(y * topk_w) summed in fp32;
            shared: bf16(sigmoid(logit) * y); out = bf16(bf16(routed_sum) + shared)

Rounding points follow the unfused path (GEMM outputs bf16, silu_and_mul bf16, per-row int8 quant
scale = absmax / 127 with nearbyint), so results match it up to fp32 summation order.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice


@triton.jit
def _x_quant_scale(x_row, K: tl.constexpr, BK: tl.constexpr):
    offs = tl.arange(0, BK)
    amax = tl.zeros((BK,), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BK):
        amax = tl.maximum(amax, tl.abs(tl.load(x_row + k0 + offs).to(tl.float32)))
    a = tl.max(amax, axis=0)
    scale = a / 127.0
    inv = tl.where(a == 0.0, 0.0, 127.0 / a)
    return scale, inv


@triton.jit
def _moe_dec_gate_up_kernel(
    x_ptr, topk_ids_ptr, w13_ptr, s13_ptr, ws_ptr, ss_ptr, wg_ptr, act_ptr, logit_ptr,
    stride_xm, stride_e, stride_se, stride_am,
    TOP_K: tl.constexpr, H: tl.constexpr, I: tl.constexpr, IS: tl.constexpr, E: tl.constexpr,
    BLOCK_I: tl.constexpr, BK: tl.constexpr,
):
    pair = tl.program_id(0)            # token * (TOP_K + 1) + slot
    pid_i = tl.program_id(1)
    tok = pair // (TOP_K + 1)
    slot = pair % (TOP_K + 1)
    x_row = x_ptr + tok * stride_xm
    scale, inv = _x_quant_scale(x_row, H, BK)
    offs_k = tl.arange(0, BK)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    is_shared = slot == TOP_K
    n_inter = tl.where(is_shared, IS, I)
    mask_i = offs_i < n_inter
    if is_shared:
        w_base = ws_ptr
        s_base = ss_ptr
    else:
        # clamp: CUDA-graph capture dummy runs route garbage (NaN logits -> invalid ids)
        e = tl.minimum(tl.maximum(tl.load(topk_ids_ptr + tok * TOP_K + slot), 0), E - 1).to(tl.int64)
        w_base = w13_ptr + e * stride_e
        s_base = s13_ptr + e * stride_se
    g_rows = w_base + offs_i[:, None].to(tl.int64) * H
    u_rows = w_base + (n_inter + offs_i)[:, None].to(tl.int64) * H
    acc_g = tl.zeros((BLOCK_I,), dtype=tl.int32)
    acc_u = tl.zeros((BLOCK_I,), dtype=tl.int32)
    for k0 in tl.static_range(0, H, BK):
        xv = tl.load(x_row + k0 + offs_k).to(tl.float32)
        xq = tl.clamp(tldevice.nearbyint(xv * inv), -128.0, 127.0).to(tl.int32)
        wg = tl.load(g_rows + k0 + offs_k[None, :], mask=mask_i[:, None], other=0).to(tl.int32)
        wu = tl.load(u_rows + k0 + offs_k[None, :], mask=mask_i[:, None], other=0).to(tl.int32)
        acc_g += tl.sum(wg * xq[None, :], axis=1)
        acc_u += tl.sum(wu * xq[None, :], axis=1)
    sg = tl.load(s_base + offs_i, mask=mask_i, other=0.0)
    su = tl.load(s_base + n_inter + offs_i, mask=mask_i, other=0.0)
    g = (acc_g.to(tl.float32) * scale * sg).to(tl.bfloat16).to(tl.float32)
    u = (acc_u.to(tl.float32) * scale * su).to(tl.bfloat16).to(tl.float32)
    a = (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16)
    tl.store(act_ptr + pair * stride_am + offs_i, a, mask=mask_i)
    if is_shared and pid_i == 0:
        lg = tl.zeros((BK,), dtype=tl.float32)
        for k0 in tl.static_range(0, H, BK):
            lg += tl.load(x_row + k0 + offs_k).to(tl.float32) * tl.load(wg_ptr + k0 + offs_k).to(tl.float32)
        tl.store(logit_ptr + tok, tl.sum(lg, axis=0).to(tl.bfloat16).to(tl.float32))


@triton.jit
def _moe_dec_down_kernel(
    act_ptr, topk_w_ptr, topk_ids_ptr, w2_ptr, s2_ptr, wsd_ptr, ssd_ptr, logit_ptr, out_ptr,
    stride_am, stride_e, stride_se, stride_om,
    TOP_K: tl.constexpr, H: tl.constexpr, I: tl.constexpr, IS: tl.constexpr, E: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    tok = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < H
    offs_k = tl.arange(0, I)
    routed = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for slot in tl.static_range(TOP_K):
        pair = tok * (TOP_K + 1) + slot
        a = tl.load(act_ptr + pair * stride_am + offs_k).to(tl.float32)
        amax = tl.max(tl.abs(a), axis=0)
        inv = tl.where(amax == 0.0, 0.0, 127.0 / amax)
        aq = tl.clamp(tldevice.nearbyint(a * inv), -128.0, 127.0).to(tl.int32)
        e = tl.minimum(tl.maximum(tl.load(topk_ids_ptr + tok * TOP_K + slot), 0), E - 1).to(tl.int64)
        w = tl.load(w2_ptr + e * stride_e + offs_n[:, None].to(tl.int64) * I + offs_k[None, :],
                    mask=mask_n[:, None], other=0).to(tl.int32)
        acc = tl.sum(w * aq[None, :], axis=1)
        sw = tl.load(s2_ptr + e * stride_se + offs_n, mask=mask_n, other=0.0)
        y = acc.to(tl.float32) * (amax / 127.0) * sw
        tw = tl.load(topk_w_ptr + tok * TOP_K + slot).to(tl.float32)
        routed += (y * tw).to(tl.bfloat16).to(tl.float32)
    # shared expert
    offs_ks = tl.arange(0, IS)
    pair = tok * (TOP_K + 1) + TOP_K
    a = tl.load(act_ptr + pair * stride_am + offs_ks).to(tl.float32)
    amax = tl.max(tl.abs(a), axis=0)
    inv = tl.where(amax == 0.0, 0.0, 127.0 / amax)
    aq = tl.clamp(tldevice.nearbyint(a * inv), -128.0, 127.0).to(tl.int32)
    w = tl.load(wsd_ptr + offs_n[:, None].to(tl.int64) * IS + offs_ks[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
    acc = tl.sum(w * aq[None, :], axis=1)
    ys = (acc.to(tl.float32) * (amax / 127.0) * tl.load(ssd_ptr + offs_n, mask=mask_n, other=0.0)).to(tl.bfloat16)
    lg = tl.load(logit_ptr + tok)
    gate = (1.0 / (1.0 + tl.exp(-lg))).to(tl.bfloat16).to(tl.float32)
    shared = (gate * ys.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    out = routed.to(tl.bfloat16).to(tl.float32) + shared
    tl.store(out_ptr + tok * stride_om + offs_n, out.to(tl.bfloat16), mask=mask_n)


def qwen4_moe_decode_w8a8(x, topk_weights, topk_ids, w13, s13, w2, s2, ws_gu, ss_gu, ws_dn, ss_dn, w_gate,
                          block_i=4, bk=1024, warps_a=8, block_n=16, warps_b=8):
    """x [M, H] bf16; topk_* [M, top_k]; w13 int8 [E, 2I, H], s13 fp32 [E, 2I, 1]; w2 int8 [E, H, I],
    s2 [E, H, 1]; shared: ws_gu int8 [2IS, H], ss_gu fp32 [2IS], ws_dn int8 [H, IS], ss_dn [H];
    w_gate bf16 [1, H]. Returns bf16 [M, H] = routed (weighted sum) + sigmoid(x.w_gate) * shared."""
    M, H = x.shape
    top_k = topk_ids.shape[1]
    E, I2, H2 = w13.shape
    I = I2 // 2
    IS = ws_gu.shape[0] // 2
    assert H2 == H and w2.shape == (E, H, I) and ws_dn.shape == (H, IS)
    assert x.stride(1) == 1 and w13.is_contiguous() and w2.is_contiguous()
    assert ws_gu.is_contiguous() and ws_dn.is_contiguous() and H % bk == 0
    assert triton.next_power_of_2(I) == I and triton.next_power_of_2(IS) == IS
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    act = torch.empty((M * (top_k + 1), max(I, IS)), dtype=torch.bfloat16, device=x.device)
    logit = torch.empty((M,), dtype=torch.float32, device=x.device)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    _moe_dec_gate_up_kernel[(M * (top_k + 1), triton.cdiv(max(I, IS), block_i))](
        x, topk_ids, w13, s13, ws_gu, ss_gu.reshape(-1), w_gate.reshape(-1), act, logit,
        x.stride(0), w13.stride(0), s13.stride(0), act.stride(0),
        TOP_K=top_k, H=H, I=I, IS=IS, E=E, BLOCK_I=block_i, BK=bk, num_warps=warps_a, num_stages=1)
    _moe_dec_down_kernel[(triton.cdiv(H, block_n), M)](
        act, topk_weights, topk_ids, w2, s2, ws_dn, ss_dn.reshape(-1), logit, out,
        act.stride(0), w2.stride(0), s2.stride(0), out.stride(0),
        TOP_K=top_k, H=H, I=I, IS=IS, E=E, BLOCK_N=block_n, num_warps=warps_b, num_stages=1)
    return out


__all__ = ["qwen4_moe_decode_w8a8"]
