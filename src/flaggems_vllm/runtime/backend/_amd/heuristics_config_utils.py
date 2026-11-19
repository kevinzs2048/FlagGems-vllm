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

import functools


@functools.lru_cache(maxsize=1)
def _head_dim_idx():
    from flaggems_vllm.ops.flash_api import fwd_params

    return fwd_params.__slots__.index("d")


def _head_dim(args):
    try:
        return int(args[_head_dim_idx()])
    except Exception:
        return 128


# RDNA (gfx11xx) has 64 KB LDS per workgroup.  The NVIDIA defaults
# (BLOCK_N=64, num_stages=3) need ~68 KB for head_dim=256 and fail with
# OutOfResources, so shrink the K/V tile and pipeline depth for large heads.
def _mha_block_n(args):
    return 32 if _head_dim(args) >= 256 else 64


def _mha_stages(args):
    return 1 if _head_dim(args) >= 256 else 2


def _mha(block_m):
    return {
        "BLOCK_M": lambda args: block_m,
        "BLOCK_N": _mha_block_n,
        "num_warps": lambda args: 4,
        "num_stages": _mha_stages,
    }


def _mha_prefill():
    """Prefill tiles.  gfx1150 sweep (Qwen3.6 full-attn: 16 q / 2 kv heads,
    d=256, 1024-token causal, paged KV): 64x16 / 8 warps / 1 stage runs at
    3.1 TFLOPs vs 1.0 for 64x32 / 4 warps."""
    return {
        "BLOCK_M": lambda args: 64,
        "BLOCK_N": lambda args: 16 if _head_dim(args) >= 256 else 64,
        "num_warps": lambda args: 8 if _head_dim(args) >= 256 else 4,
        "num_stages": lambda args: 1 if _head_dim(args) >= 256 else 2,
    }


HEURISTICS_CONFIGS = {
    "mha_block_128": _mha_prefill(),  # a 128x256 bf16 Q tile alone is 64 KB
    "mha_block_64": _mha_prefill(),
    "mha_block_32": _mha(32),
    "mha_block_16": _mha(16),
}
