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

import torch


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
# head_dim=192 with BLOCK_N=64 / 2 stages needs 69632 B (OutOfResources on
# gfx1151, whose 40 CUs push small decode batches into mha_block_16), so any
# head_dim > 128 takes the 32-wide K/V tile.
def _mha_block_n(args):
    return 32 if _head_dim(args) > 128 else 64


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


@functools.lru_cache(maxsize=1)
def _is_rdna():
    """The tiles above were sized for RDNA's 64 KB LDS and swept on gfx1150;
    CDNA (gfx9xx, 64 KB LDS but MFMA / wave64) keeps the shared defaults.
    If the arch cannot be read, keep the RDNA tiles: they are the smaller
    ones and fit every AMD part."""
    try:
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    except Exception:
        return True
    return not arch.startswith("gfx9")


# shared (NVIDIA-file) defaults: BLOCK_M, BLOCK_N, num_warps, num_stages
_DEFAULT_MHA = {
    "mha_block_128": (128, 32, 4, 3),
    "mha_block_64": (64, 64, 4, 3),
    "mha_block_32": (32, 64, 4, 3),
    "mha_block_16": (16, 64, 4, 3),
}


def _rdna_only(name, rdna_cfg):
    out = {}
    for i, key in enumerate(("BLOCK_M", "BLOCK_N", "num_warps", "num_stages")):
        default = _DEFAULT_MHA[name][i]
        out[key] = (
            lambda args, f=rdna_cfg[key], d=default: f(args) if _is_rdna() else d
        )
    return out


HEURISTICS_CONFIGS = {
    "mha_block_128": _rdna_only("mha_block_128", _mha_prefill()),  # 128x256 bf16 Q = 64 KB
    "mha_block_64": _rdna_only("mha_block_64", _mha_prefill()),
    "mha_block_32": _rdna_only("mha_block_32", _mha(32)),
    "mha_block_16": _rdna_only("mha_block_16", _mha(16)),
}
