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

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def topk_gating_softmax_kernel(
    input_ptr,
    finished_ptr,  # interface reserved, not yet used
    output_ptr,
    indices_ptr,
    source_rows_ptr,
    num_rows,
    k,
    num_experts,
    start_expert,
    end_expert,
    renormalize: tl.constexpr,
    INDEX_TY: tl.constexpr,
    padding_ptr,
    HAS_PADDING: tl.constexpr,
    BLOCK_SIZE_ROWS: tl.constexpr,
    BLOCK_SIZE_EXPERTS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_SIZE_ROWS) + pid * BLOCK_SIZE_ROWS
    valid_rows = rows < num_rows

    cols = start_expert + tl.arange(0, BLOCK_SIZE_EXPERTS)
    valid_cols = cols < end_expert

    logits = tl.load(
        input_ptr + rows[:, None] * num_experts + cols[None, :],
        mask=valid_rows[:, None] & valid_cols[None, :],
        other=-float("inf"),
    ).to(tl.float32)

    row_max = tl.max(logits, axis=1)[:, None]
    exp_vals = tl.exp(logits - row_max)
    probs = exp_vals / (tl.sum(exp_vals, axis=1)[:, None] + 1e-8)

    if HAS_PADDING:
        # native contract: padded rows route to expert -1 (skipped by
        # moe_align); their weight is 0 as in the grouped-topk router
        pad = tl.load(padding_ptr + rows, mask=valid_rows, other=0) != 0
    selected_sum = tl.zeros([BLOCK_SIZE_ROWS], dtype=tl.float32)
    for ki in range(k):
        curr_max, curr_arg = tl.max(probs, axis=1, return_indices=True)
        out_w = curr_max
        out_i = curr_arg.to(INDEX_TY)
        if HAS_PADDING:
            out_w = tl.where(pad, 0.0, out_w)
            out_i = tl.where(pad, -1, out_i).to(INDEX_TY)

        tl.store(output_ptr + rows * k + ki, out_w, mask=valid_rows)
        tl.store(indices_ptr + rows * k + ki, out_i, mask=valid_rows)
        tl.store(
            source_rows_ptr + rows * k + ki,
            (ki * num_rows + rows).to(tl.int32),
            mask=valid_rows,
        )
        if renormalize:
            selected_sum += out_w  # 0 on padded rows -> 0 / 1e-8 = 0

        probs = tl.where(
            cols[None, :] == (curr_arg[:, None] - start_expert), -float("inf"), probs
        )

    if renormalize:
        norm = selected_sum + 1e-8
        for ki in range(k):
            idx = rows * k + ki
            val = tl.load(output_ptr + idx, mask=valid_rows)
            tl.store(output_ptr + idx, val / norm, mask=valid_rows)


# Single-row variant (num_experts > 128): the k winners stay in registers; one
# store per output, renormalize without a global reload. Same math and order
# as topk_gating_softmax_kernel (bit-identical); 6.6 -> 3.4 us at M=1, k=8,
# 256 experts on gfx1151 (79 -> 49 us at 8K tokens). FLAGGEMS_VLLM_TOPK_V2=0: old.
@triton.jit
def topk_gating_softmax_v2_kernel(input_ptr, output_ptr, indices_ptr, source_rows_ptr, num_rows, num_experts,
                           renormalize: tl.constexpr, INDEX_TY: tl.constexpr, padding_ptr, HAS_PADDING: tl.constexpr,
                           K: tl.constexpr, BK: tl.constexpr, BLOCK_SIZE_EXPERTS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE_EXPERTS)
    logits = tl.load(input_ptr + row * num_experts + cols, mask=cols < num_experts, other=-float("inf")).to(tl.float32)
    row_max = tl.max(logits, axis=0)
    exp_vals = tl.exp(logits - row_max)
    probs = exp_vals / (tl.sum(exp_vals, axis=0) + 1e-8)
    ko = tl.arange(0, BK)
    w_vec = tl.zeros([BK], dtype=tl.float32)
    i_vec = tl.zeros([BK], dtype=tl.int32)
    selected_sum = 0.0
    for ki in tl.static_range(K):
        curr_max, curr_arg = tl.max(probs, axis=0, return_indices=True)
        w_vec = tl.where(ko == ki, curr_max, w_vec)
        i_vec = tl.where(ko == ki, curr_arg, i_vec)
        if renormalize:
            selected_sum += curr_max
        probs = tl.where(cols == curr_arg, -float("inf"), probs)
    if HAS_PADDING:
        pad = tl.load(padding_ptr + row) != 0
        w_vec = tl.where(pad, 0.0, w_vec)
        i_vec = tl.where(pad, -1, i_vec)
        if renormalize:
            selected_sum = tl.where(pad, 0.0, selected_sum)
    if renormalize:
        w_vec = w_vec / (selected_sum + 1e-8)
    km = ko < K
    tl.store(output_ptr + row * K + ko, w_vec, mask=km)
    tl.store(indices_ptr + row * K + ko, i_vec.to(INDEX_TY), mask=km)
    tl.store(source_rows_ptr + row * K + ko, (ko * num_rows + row).to(tl.int32), mask=km)


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    is_padding: "torch.Tensor | None" = None,
) -> None:
    logger.debug("GEMS TOPK SOFTMAX")
    num_tokens, num_experts = gating_output.shape
    topk = topk_weights.size(-1)
    assert topk <= 32

    if topk_indices.dtype == torch.int32:
        index_ty = tl.int32
    elif topk_indices.dtype == torch.uint32:
        index_ty = tl.uint32
    elif topk_indices.dtype == torch.int64:
        index_ty = tl.int64
    else:
        raise TypeError("topk_indices must be int32/int64/uint32")

    max_total_threads = 1024
    BLOCK_SIZE_EXPERTS = ((triton.next_power_of_2(num_experts) + 31) // 32) * 32
    BLOCK_SIZE_EXPERTS = min(BLOCK_SIZE_EXPERTS, 1024)
    BLOCK_SIZE_ROWS = max_total_threads // BLOCK_SIZE_EXPERTS
    BLOCK_SIZE_ROWS = max(BLOCK_SIZE_ROWS, 1)

    # If num_experts > 128, intra-warp shuffling is forced for reduction,
    # which requires the warp layout to be confined to a single row.
    # Consequently, in the TTGIR, the second dimension of warpsPerCTA is fixed to 1.
    if num_experts > 128:
        BLOCK_SIZE_ROWS = 1
        num_warps = 1
    else:
        num_warps = 4

    if is_padding is not None:
        is_padding = is_padding[:num_tokens]
        assert is_padding.dtype == torch.bool and is_padding.is_contiguous()
        is_padding = is_padding.view(torch.uint8)

    if num_experts > 128 and os.environ.get("FLAGGEMS_VLLM_TOPK_V2", "1") == "1":
        topk_gating_softmax_v2_kernel[(num_tokens,)](
            gating_output, topk_weights, topk_indices, token_expert_indices,
            num_tokens, num_experts, renormalize=renormalize, INDEX_TY=index_ty,
            padding_ptr=is_padding, HAS_PADDING=is_padding is not None, K=topk,
            BK=triton.next_power_of_2(topk), BLOCK_SIZE_EXPERTS=BLOCK_SIZE_EXPERTS,
            num_warps=1)
        return
    grid = (triton.cdiv(num_tokens, BLOCK_SIZE_ROWS),)
    topk_gating_softmax_kernel[grid](
        input_ptr=gating_output,
        finished_ptr=None,
        output_ptr=topk_weights,
        indices_ptr=topk_indices,
        source_rows_ptr=token_expert_indices,
        num_rows=num_tokens,
        k=topk,
        num_experts=num_experts,
        start_expert=0,
        end_expert=num_experts,
        renormalize=renormalize,
        INDEX_TY=index_ty,
        padding_ptr=is_padding,
        HAS_PADDING=is_padding is not None,
        BLOCK_SIZE_ROWS=BLOCK_SIZE_ROWS,
        BLOCK_SIZE_EXPERTS=BLOCK_SIZE_EXPERTS,
        num_warps=num_warps,
    )
