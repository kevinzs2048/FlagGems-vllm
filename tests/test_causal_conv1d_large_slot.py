"""causal_conv1d_fn with a state pool whose slot offset exceeds int32.

vLLM's hybrid models keep the conv state inside the shared KV block pool:
conv_state is a transposed view with a huge slot stride (11,151,360 elements
for Qwen4 GDN on a 96 GB pool), so slot * stride passes 2**31 at slot ~193.
The kernel used to compute that product in int32 and faulted
(hipErrorIllegalAddress) on long, concurrent prefills.
"""
import pytest
import torch

ref_mod = pytest.importorskip("vllm.model_executor.layers.mamba.ops.causal_conv1d")

from flaggems_vllm.ops.causal_conv1d import causal_conv1d_fn  # noqa: E402

device = "cuda"
D, WIDTH, HIST = 256, 4, 3
SLOT_STRIDE = 11_151_360  # elements, as in the model
HIGH_SLOT = 200  # 200 * SLOT_STRIDE > 2**31


def _state_view(buf, slots):
    # [slots, D, HIST] view with the model layout: (slot_stride, 1, D)
    return buf.as_strided((slots, D, HIST), (SLOT_STRIDE, 1, D))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("lens", [(5, 700), (1300, 3)])  # 700/1300 > 512: time-chunked path
def test_causal_conv1d_fn_high_slot_matches_vllm(lens):
    torch.manual_seed(0)
    slots = HIGH_SLOT + 1
    need = (slots - 1) * SLOT_STRIDE + D * HIST
    assert need > 2**31
    buf_a = torch.zeros(need, device=device, dtype=torch.bfloat16)
    st_a = _state_view(buf_a, slots)
    idx = torch.tensor([HIGH_SLOT, 7], device=device, dtype=torch.int32)
    for s in idx.tolist():
        st_a[s] = (torch.randn(D, HIST, device=device) * 0.1).to(torch.bfloat16)
    buf_b = buf_a.clone()
    st_b = _state_view(buf_b, slots)

    T = sum(lens)
    x = (torch.randn(T, D, device=device) * 0.1).to(torch.bfloat16)
    w = (torch.randn(D, WIDTH, device=device) * 0.3).to(torch.bfloat16)
    bias = (torch.randn(D, device=device) * 0.1).to(torch.bfloat16)
    qsl = torch.tensor([0, lens[0], T], device=device, dtype=torch.int32)
    init = torch.tensor([True, True], device=device)

    out = causal_conv1d_fn(x.t(), w, bias, st_a, qsl, cache_indices=idx,
                           has_initial_state=init, activation="silu").t()
    ref = ref_mod.causal_conv1d_fn(x.t(), w, bias, st_b, qsl, cache_indices=idx,
                                   has_initial_state=init, activation="silu").t()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    for s in idx.tolist():
        torch.testing.assert_close(st_a[s].float(), st_b[s].float(), atol=1e-2, rtol=1e-2)
    del buf_a, buf_b
    torch.cuda.empty_cache()
