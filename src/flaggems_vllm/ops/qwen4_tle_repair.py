"""Experimental exact tie repair after the TLE radix selector."""
import triton
import triton.language as tl

@triton.jit
def repair(Scores, Lengths, Picks, Out, STRIDE:tl.constexpr, OUT_STRIDE:tl.constexpr, COLUMNS:tl.constexpr, WIDTH:tl.constexpr, K:tl.constexpr):
    row=tl.program_id(0)
    scores=Scores+row*STRIDE
    slot=tl.arange(0,K)
    length=tl.minimum(tl.load(Lengths+row),COLUMNS)
    if length <= K:
        tl.store(Out+row*OUT_STRIDE+slot,tl.where(slot<length,slot,-1))
    else:
        pick=tl.load(Picks+row*K+slot)
        cutoff=tl.min(tl.load(scores+pick,mask=(pick>=0)&(pick<length),other=float('inf')),0)
        col=tl.arange(0,WIDTH)
        valid=col<length
        value=tl.load(scores+col,mask=valid,other=0.)
        above=valid & (value>cutoff)
        equal=valid & (value==cutoff)
        keep=above | (equal & (tl.cumsum(equal.to(tl.int32),0)<=K-tl.sum(above.to(tl.int32),0)))
        dst=tl.cumsum(keep.to(tl.int32),0)-1
        tl.store(Out+row*OUT_STRIDE+dst,col,mask=keep & (dst<K))

from .top_k_per_row_decode import HAS_TLE,top_k_per_row_decode
from flag_gems.fused.qwen4_qsa_decode_topk import _order_qsa_indices
import torch

_seen=set()
def select(scores,lengths,out):
    assert HAS_TLE
    rows,cols=scores.shape
    raw=torch.empty((rows,512),dtype=torch.int32,device=scores.device)
    top_k_per_row_decode(scores,1,lengths,raw,rows,scores.stride(0),1,512)
    repair[(rows,)](scores,lengths,raw,out,scores.stride(0),out.stride(0),cols,triton.next_power_of_2(cols),512,num_warps=8)
    _order_qsa_indices[(rows,)](scores,out,scores.stride(0),out.stride(0),K=512,num_warps=4)
    key=rows,cols,torch.cuda.is_current_stream_capturing()
    if key not in _seen:
        print('MR100_TLE_QSA',key,flush=True);_seen.add(key)
