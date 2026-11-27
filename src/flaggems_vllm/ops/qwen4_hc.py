# Copyright (c) 2026 BAAI. All rights reserved.
"""Fused HyperConnection up-projection + gate mix (prefill).

y[m, n] = (1/HC) * sum_s sigmoid(bf16(lora[m, :] . W[s*D + n, :])) * xn[m, s*D + n]

Replaces ``gate = lora @ W.T`` ([M, HC*D] written + re-read) followed by
``hc_gate_mix(xn, gate)``.  The gate is rounded to the activation dtype before
the sigmoid, exactly like the unfused path (linear output is BF16).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _hc_upmix_kernel(
    lora_ptr, w_ptr, xn_ptr, y_ptr,
    M,
    stride_lm, stride_wn, stride_xm, stride_ym,
    D: tl.constexpr, K: tl.constexpr, HC: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n: tl.constexpr = D // BN
    # grouped ordering keeps a band of lora rows / W columns hot in L2
    group = pid // (GROUP_M * num_pid_n)
    first_m = group * GROUP_M
    gsize = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsize)
    pid_n = (pid % (GROUP_M * num_pid_n)) // gsize

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m_mask = rm < M
    out = tl.zeros((BM, BN), dtype=tl.float32)
    for s in tl.static_range(HC):
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in tl.static_range(0, K, BK):
            a = tl.load(lora_ptr + rm[:, None] * stride_lm + (k0 + rk)[None, :],
                        mask=m_mask[:, None], other=0.0)
            b = tl.load(w_ptr + (s * D + rn)[None, :] * stride_wn + (k0 + rk)[:, None])
            acc = tl.dot(a, b, acc)
        g = acc.to(y_ptr.dtype.element_ty).to(tl.float32)
        x = tl.load(xn_ptr + rm[:, None] * stride_xm + (s * D + rn)[None, :],
                    mask=m_mask[:, None], other=0.0).to(tl.float32)
        out += tl.sigmoid(g) * x
    out = out / HC
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :],
             out.to(y_ptr.dtype.element_ty), mask=m_mask[:, None])


@triton.jit
def _hc_upmix_kernel_p(
    lora_ptr, w_ptr, xn_ptr, y_ptr,
    M,
    stride_lm, stride_wn, stride_xm, stride_ym,
    D: tl.constexpr, K: tl.constexpr, HC: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n: tl.constexpr = D // BN
    # grouped ordering keeps a band of lora rows / W columns hot in L2
    group = pid // (GROUP_M * num_pid_n)
    first_m = group * GROUP_M
    gsize = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsize)
    pid_n = (pid % (GROUP_M * num_pid_n)) // gsize

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    m_mask = rm < M
    out = tl.zeros((BM, BN), dtype=tl.float32)
    for s in tl.static_range(HC):
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in tl.range(0, K, BK):
            a = tl.load(lora_ptr + rm[:, None] * stride_lm + (k0 + rk)[None, :],
                        mask=m_mask[:, None], other=0.0)
            b = tl.load(w_ptr + (s * D + rn)[None, :] * stride_wn + (k0 + rk)[:, None])
            acc = tl.dot(a, b, acc)
        g = acc.to(y_ptr.dtype.element_ty).to(tl.float32)
        x = tl.load(xn_ptr + rm[:, None] * stride_xm + (s * D + rn)[None, :],
                    mask=m_mask[:, None], other=0.0).to(tl.float32)
        out += tl.sigmoid(g) * x
    out = out / HC
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :],
             out.to(y_ptr.dtype.element_ty), mask=m_mask[:, None])


@triton.jit
def _hc_upmix_kernel_a(
    lora_ptr, w_ptr, xn_ptr, y_ptr,
    M,
    stride_lm, stride_wn, stride_xm, stride_ym,
    D: tl.constexpr, K: tl.constexpr, HC: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # variant: the [BM, K] lora tile is loaded once and reused for all streams
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n: tl.constexpr = D // BN
    group = pid // (GROUP_M * num_pid_n)
    first_m = group * GROUP_M
    gsize = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gsize)
    pid_n = (pid % (GROUP_M * num_pid_n)) // gsize
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, K)
    m_mask = rm < M
    a = tl.load(lora_ptr + rm[:, None] * stride_lm + rk[None, :], mask=m_mask[:, None], other=0.0)
    out = tl.zeros((BM, BN), dtype=tl.float32)
    for s in tl.static_range(HC):
        b = tl.load(w_ptr + (s * D + rn)[None, :] * stride_wn + rk[:, None])
        g = tl.dot(a, b).to(y_ptr.dtype.element_ty).to(tl.float32)
        x = tl.load(xn_ptr + rm[:, None] * stride_xm + (s * D + rn)[None, :],
                    mask=m_mask[:, None], other=0.0).to(tl.float32)
        out += tl.sigmoid(g) * x
    out = out / HC
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :],
             out.to(y_ptr.dtype.element_ty), mask=m_mask[:, None])


def hc_up_gate_mix(lora, weight, xn, hc_count, BM=64, BN=64, BK=32, warps=4, stages=2, group_m=1):
    kern = _hc_upmix_kernel_a if BK == 0 else (_hc_upmix_kernel_p if stages > 1 else _hc_upmix_kernel)
    BK = BK or lora.shape[1]
    M, K = lora.shape
    N, K2 = weight.shape
    assert K == K2 and N % hc_count == 0 and xn.shape == (M, N)
    D = N // hc_count
    assert D % BN == 0 and K % BK == 0
    assert lora.stride(1) == 1 and weight.stride(1) == 1 and xn.stride(1) == 1
    y = xn.new_empty((M, D))
    grid = (triton.cdiv(M, BM) * (D // BN),)
    kern[grid](
        lora, weight, xn, y, M,
        lora.stride(0), weight.stride(0), xn.stride(0), y.stride(0),
        D=D, K=K, HC=hc_count, BM=BM, BN=BN, BK=BK, GROUP_M=group_m,
        num_warps=warps, num_stages=stages)
    return y

__all__ = ["hc_up_gate_mix"]
