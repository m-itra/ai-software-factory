"""Scaled Dot-Product Attention from lab 2, variant 11.
Inputs: contiguous float32 tensors of shape (batch, 256, 128).
Triton runs on CUDA normally, or on CPU with TRITON_INTERPRET=1.
"""

import math
import os

import torch
import triton
import triton.language as tl

BATCH = 16
SEQ_LEN = 256
HEAD_DIM = 128
SCALE = 1.0 / math.sqrt(HEAD_DIM)


def pytorch_attention(q, k, v):
    scores = torch.matmul(q, k.transpose(-2, -1)) * SCALE
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


@triton.jit
def attention_kernel(
    Q, K, V, OUT,
    SEQ_LEN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr
):
    batch = tl.program_id(0)
    row = tl.program_id(1)

    n = tl.arange(0, SEQ_LEN)
    d = tl.arange(0, HEAD_DIM)
    base = batch * SEQ_LEN * HEAD_DIM

    q = tl.load(Q + base + row * HEAD_DIM + d)
    k = tl.load(K + base + n[:, None] * HEAD_DIM + d[None, :])

    scores = tl.sum(q[None, :] * k, axis=1) * SCALE

    exp_scores = tl.exp(scores - tl.max(scores, axis=0))
    weights = exp_scores / tl.sum(exp_scores, axis=0)

    v = tl.load(V + base + n[:, None] * HEAD_DIM + d[None, :])
    result = tl.sum(weights[:, None] * v, axis=0)

    tl.store(OUT + base + row * HEAD_DIM + d, result)


def triton_attention(q, k, v):
    if q.ndim != 3 or q.shape[0] < 1 or q.shape[1:] != (SEQ_LEN, HEAD_DIM):
        raise ValueError("Expected shape (batch, 256, 128) with batch >= 1")
    if any(t.shape != q.shape for t in (k, v)):
        raise ValueError("Q, K and V must have the same shape")
    device_type = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    if any(t.device != q.device or t.device.type != device_type or not t.is_contiguous()
           or t.dtype != torch.float32 for t in (q, k, v)):
        raise ValueError(f"Expected contiguous {device_type} float32 tensors on the same device")
    out = torch.empty_like(q)

    grid = (q.shape[0], SEQ_LEN)

    attention_kernel[grid](
        q, k, v, out,
        SEQ_LEN=SEQ_LEN,
        HEAD_DIM=HEAD_DIM,
        SCALE=SCALE,
        num_warps=8
    )

    return out
