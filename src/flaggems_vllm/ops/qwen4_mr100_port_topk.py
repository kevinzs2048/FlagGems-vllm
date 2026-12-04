"""Qwen4 decode Top-K: exact score/index keys and one-CTA TLE tie repair."""
import logging
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from flag_gems.fused.qwen4_qsa_decode_topk import _ordered_score
from flaggems_vllm.ops.top_k_per_row_decode import top_k_per_row_decode

@triton.jit
def _emit_top(Scores,Out,length,WIDTH:tl.constexpr,K:tl.constexpr):
    col=tl.arange(0,WIDTH)
    score=tl.load(Scores+col,mask=col<length,other=0.)
    key=(_ordered_score(score).to(tl.uint64)<<32)|(0xffffffff-col.to(tl.uint32)).to(tl.uint64)
    selected=tl.topk(tl.where(col<length,key,0),K)
    indices=(0xffffffff-selected.to(tl.uint32)).to(tl.int32)
    tl.store(Out+tl.arange(0,K),indices)

@triton.jit
def piecewise_top(Scores,Lens,Out,S_ROW:tl.constexpr,O_ROW:tl.constexpr,COLS:tl.constexpr,K:tl.constexpr):
    row=tl.program_id(0)
    scores=Scores+row*S_ROW
    out=Out+row*O_ROW
    length=tl.minimum(tl.load(Lens+row),COLS).to(tl.int32)
    if length<=1024:
        _emit_top(scores,out,length,1024,K)
    elif length<=2048:
        _emit_top(scores,out,length,2048,K)
    elif length<=4096:
        _emit_top(scores,out,length,4096,K)
    elif length<=8192:
        _emit_top(scores,out,length,8192,K)
    else:
        _emit_top(scores,out,length,16384,K)

@triton.jit
def fused_finish(Scores,Lens,Raw,Out,S_ROW:tl.constexpr,O_ROW:tl.constexpr,COLS:tl.constexpr,WIDTH:tl.constexpr,K:tl.constexpr):
    row=tl.program_id(0)
    scores=Scores+row*S_ROW
    slots=tl.arange(0,K)
    length=tl.minimum(tl.load(Lens+row),COLS).to(tl.int32)
    if length<=K:
        idx=tl.where(slots<length,slots,-1)
    else:
        raw=tl.load(Raw+row*K+slots)
        cutoff=tl.min(tl.load(scores+raw,mask=(raw>=0)&(raw<length),other=float('inf')),0)
        col=tl.arange(0,WIDTH)
        valid=col<length
        value=tl.load(scores+col,mask=valid,other=0.)
        gt=valid&(value>cutoff)
        eq=valid&(value==cutoff)
        keep=gt | (eq&(tl.cumsum(eq.to(tl.int32),0)<=K-tl.sum(gt.to(tl.int32),0)))
        dest=tl.cumsum(keep.to(tl.int32),0)-1
        tmp=tle.gpu.alloc([K],dtype=tl.int32,layout=None,scope=tle.gpu.smem,nv_mma_shared_layout=False)
        tl.store(tle.gpu.local_ptr(tmp,(tl.maximum(0,tl.minimum(K-1,dest)),)),col,mask=keep&(dest<K))
        tl.debug_barrier()
        idx=tl.load(tle.gpu.local_ptr(tmp,(slots,)))
    value=tl.load(scores+idx,mask=idx>=0,other=0.)
    keys=(_ordered_score(value).to(tl.uint64)<<32)|(0xffffffff-idx.to(tl.uint32)).to(tl.uint64)
    keys=tl.sort(tl.where(idx>=0,keys,0),descending=True)
    tl.store(Out+row*O_ROW+slots,(0xffffffff-keys.to(tl.uint32)).to(tl.int32))

_observed_shapes = set()

def select(scores,lens,out,mode='fused',warps=8):
    rows,cols=scores.shape
    if (rows, cols, mode) not in _observed_shapes:
        _observed_shapes.add((rows, cols, mode))
        logging.getLogger(__name__).warning('MR-V100 QSA Top-K dispatch rows=%s cols=%s mode=%s', rows, cols, mode)
    if mode=='piece':
        piecewise_top[(rows,)](scores,lens,out,scores.stride(0),out.stride(0),cols,512,num_warps=warps)
    else:
        raw=torch.empty((rows,512),device=scores.device,dtype=torch.int32)
        top_k_per_row_decode(scores,1,lens,raw,rows,scores.stride(0),1,512)
        fused_finish[(rows,)](scores,lens,raw,out,scores.stride(0),out.stride(0),cols,triton.next_power_of_2(cols),512,num_warps=warps)
