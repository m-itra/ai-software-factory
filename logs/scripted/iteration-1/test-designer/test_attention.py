import math
import os

os.environ["TRITON_INTERPRET"] = "1"

import pytest
import torch

from src.attention import pytorch_attention, triton_attention


@pytest.fixture(params=[pytorch_attention, triton_attention], ids=["pytorch", "triton"])
def implementation(request):
    return request.param


@pytest.fixture(params=[1, 2], ids=lambda batch: f"batch={batch}")
def inputs(request):
    generator = torch.Generator(device="cpu").manual_seed(1729)
    shape = (request.param, 256, 128)
    return tuple(torch.randn(shape, generator=generator, dtype=torch.float32) for _ in range(3))


def reference_attention(q, k, v):
    scores = torch.einsum("bqd,bkd->bqk", q, k) / math.sqrt(128)
    return torch.einsum("bqk,bkd->bqd", torch.softmax(scores, dim=-1), v)


@pytest.mark.parametrize("case", ["random", "zeros", "large"])
def test_attention_against_reference(implementation, inputs, case):
    q, k, v = inputs
    if case == "zeros":
        q, k, v = (torch.zeros_like(t) for t in (q, k, v))
    elif case == "large":
        q, k = q * 20, k * 20

    actual = implementation(q, k, v)
    expected = reference_attention(q, k, v)
    assert actual.shape == q.shape
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual).all(), f"{implementation.__name__} returned NaN or Inf"
    torch.testing.assert_close(
        actual, expected, rtol=1e-2, atol=1e-3,
        msg=lambda message: f"{implementation.__name__}: {message}",
    )


@pytest.mark.parametrize("bad_q", [
    torch.empty(256, 128),
    torch.empty(0, 256, 128),
    torch.empty(1, 255, 128),
    torch.empty(1, 256, 127),
])
def test_triton_rejects_invalid_q_shape(bad_q):
    with pytest.raises(ValueError, match="Expected shape"):
        triton_attention(bad_q, bad_q, bad_q)


@pytest.mark.parametrize("operand", [1, 2], ids=["k", "v"])
def test_triton_rejects_mismatched_shapes(operand):
    tensors = [torch.zeros(1, 256, 128) for _ in range(3)]
    tensors[operand] = torch.zeros(2, 256, 128)
    with pytest.raises(ValueError, match="same shape"):
        triton_attention(*tensors)


@pytest.mark.parametrize("operand", [0, 1, 2], ids=["q", "k", "v"])
@pytest.mark.parametrize("invalid", ["dtype", "noncontiguous", "device"])
def test_triton_rejects_invalid_tensor_properties(operand, invalid):
    tensors = [torch.zeros(1, 256, 128) for _ in range(3)]
    if invalid == "dtype":
        tensors[operand] = tensors[operand].to(torch.float64)
    elif invalid == "noncontiguous":
        tensors[operand] = torch.zeros(1, 128, 256).transpose(1, 2)
    else:
        tensors[operand] = torch.empty(1, 256, 128, device="meta")
    with pytest.raises(ValueError, match="contiguous cpu float32"):
        triton_attention(*tensors)


def test_pytorch_rejects_incompatible_dimensions():
    q = torch.zeros(1, 256, 128)
    k = torch.zeros(1, 256, 127)
    v = torch.zeros(1, 256, 128)
    with pytest.raises(RuntimeError):
        pytorch_attention(q, k, v)
