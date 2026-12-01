"""causal_conv1d_update / causal_conv1d_fn must not touch state outside the view.

vLLM's own causal_conv1d masks state access with ``slot < num_cache_lines``;
the FlagGems-vllm kernel only checked ``slot >= 0`` and pad/null ids, so an id
at or past the end of the conv-state view read and wrote memory behind it
(here: a guard region of the same allocation).
"""
import pytest
import torch

from flaggems_vllm.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update

device = "cuda"
D, WIDTH, HIST, ROWS = 256, 4, 3, 4
PAGE = D * HIST + 64  # padded slot stride, like a view into the hybrid KV pool


def _setup():
    torch.manual_seed(0)
    # ROWS slots in the view + 2 guard slots behind it in the same buffer
    buf = torch.randn((ROWS + 2) * PAGE, device=device, dtype=torch.bfloat16)
    st = buf.as_strided((ROWS, HIST, D), (PAGE, D, 1)).transpose(-1, -2)
    w = torch.randn(D, WIDTH, device=device, dtype=torch.bfloat16)
    return buf, st, w


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("bad_slot", [ROWS, ROWS + 1])
def test_update_ignores_slot_past_view(bad_slot):
    buf, st, w = _setup()
    guard = buf[ROWS * PAGE:].clone()
    x = torch.randn(3, D, device=device, dtype=torch.bfloat16)
    idx = torch.tensor([1, bad_slot, 2], device=device, dtype=torch.int32)
    out = causal_conv1d_update(x, st, w, None, "silu", conv_state_indices=idx,
                               null_block_id=0)
    torch.cuda.synchronize()
    assert torch.equal(buf[ROWS * PAGE:], guard), "state written past the view"
    assert torch.count_nonzero(out[1]) == 0, "invalid slot must produce zeros"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("tokens", [5, 700])  # 700 > 512: time-chunked path
def test_fn_ignores_slot_past_view(tokens):
    buf, st, w = _setup()
    guard = buf[ROWS * PAGE:].clone()
    x = torch.randn(tokens + 4, D, device=device, dtype=torch.bfloat16).t()
    qsl = torch.tensor([0, tokens, tokens + 4], device=device, dtype=torch.int32)
    idx = torch.tensor([ROWS, 1], device=device, dtype=torch.int32)
    init = torch.tensor([True, True], device=device)
    causal_conv1d_fn(x, w, None, st, qsl, cache_indices=idx,
                     has_initial_state=init, activation="silu",
                     pad_slot_id=-1, null_block_id=0)
    torch.cuda.synchronize()
    assert torch.equal(buf[ROWS * PAGE:], guard), "state written past the view"
