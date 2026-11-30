import pytest
import torch

ref_mod = pytest.importorskip("vllm.third_party.flash_linear_attention.ops.fused_recurrent")

from flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule_packed_decode import (  # noqa: E402
    fused_recurrent_gated_delta_rule_packed_decode as gems_dec,
)

device = "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("warps", ["1", "2"])
def test_packed_decode_matches_vllm(B, warps, monkeypatch):
    monkeypatch.setenv("FLAGGEMS_GDN_DEC_WARPS", warps)
    torch.manual_seed(0)
    H, HV, K, V, pool_rows = 16, 32, 128, 128, 9
    qkv = (torch.randn(B, 2 * H * K + HV * V, device=device) * 0.1).to(torch.bfloat16)
    a = torch.randn(B, HV, device=device).to(torch.bfloat16)
    b = torch.randn(B, HV, device=device).to(torch.bfloat16)
    A_log = torch.randn(HV, device=device)
    dt = torch.randn(HV, device=device)
    pool = torch.randn(pool_rows, HV, V, K, device=device) * 0.01
    idx = torch.tensor([3, 0, 5, 7][:B], device=device, dtype=torch.int32)  # 0 = padding slot

    p1, p2 = pool.clone(), pool.clone()
    o1 = torch.empty(B, 1, HV, V, device=device, dtype=torch.bfloat16)
    o2 = torch.empty_like(o1)
    gems_dec(qkv, a, b, A_log, dt, K ** -0.5, p1, o1, idx, True)
    ref_mod.fused_recurrent_gated_delta_rule_packed_decode(qkv, a, b, A_log, dt, K ** -0.5, p2, o2, idx, True)
    torch.testing.assert_close(o1.float(), o2.float(), atol=2e-3, rtol=2e-2)
    # FlagTree vs Triton 3.8 builds of the same kernel differ by up to ~2e-4 on
    # a few state elements (FMA contraction order), with either warp count.
    torch.testing.assert_close(p1, p2, atol=5e-4, rtol=1e-2)
