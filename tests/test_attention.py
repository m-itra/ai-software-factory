import math
import os

os.environ["TRITON_INTERPRET"] = "1"

import pytest
import torch

from src.attention import pytorch_attention, triton_attention


@pytest.fixture(params=[1, 2], ids=lambda batch: f"batch-{batch}")
def inputs(request):
    generator = torch.Generator(device="cpu").manual_seed(1729)
    shape = (request.param, 256, 128)
    return tuple(torch.randn(shape, generator=generator, dtype=torch.float32) for _ in range(3))


@pytest.fixture(params=[pytorch_attention, triton_attention], ids=lambda fn: fn.__name__)
def implementation(request):
    return request.param


def reference_attention(q, k, v):
    q64, k64, v64 = (tensor.to(torch.float64) for tensor in (q, k, v))
    scores = (q64 @ k64.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    probabilities = torch.softmax(scores, dim=-1)
    return (probabilities @ v64).to(torch.float32)


def assert_matches_reference(implementation, q, k, v):
    actual = implementation(q, k, v)
    expected = reference_attention(q, k, v)
    assert actual.shape == q.shape, f"{implementation.__name__}: unexpected shape"
    assert actual.dtype == torch.float32, f"{implementation.__name__}: unexpected dtype"
    assert torch.isfinite(actual).all(), f"{implementation.__name__}: NaN or Inf"
    try:
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
    except AssertionError as error:
        raise AssertionError(f"{implementation.__name__}: numerical mismatch\n{error}") from error
    return actual


def test_random_inputs(inputs, implementation):
    assert_matches_reference(implementation, *inputs)


def test_zero_inputs(inputs, implementation):
    zeros = tuple(torch.zeros_like(tensor) for tensor in inputs)
    actual = assert_matches_reference(implementation, *zeros)
    assert torch.count_nonzero(actual) == 0, f"{implementation.__name__}: nonzero output"


def test_large_finite_scores(inputs, implementation):
    q, k, v = inputs
    assert_matches_reference(implementation, q * 20, k * 20, v)


@pytest.mark.parametrize("bad_q", [
    torch.empty(256, 128),
    torch.empty(0, 256, 128),
    torch.empty(1, 255, 128),
    torch.empty(1, 256, 127),
], ids=["rank", "empty-batch", "sequence", "head-dimension"])
def test_triton_rejects_invalid_q_shape(bad_q):
    with pytest.raises(ValueError, match="Expected shape"):
        triton_attention(bad_q, bad_q, bad_q)


@pytest.mark.parametrize("position", [1, 2], ids=["k", "v"])
def test_triton_rejects_mismatched_shapes(position):
    tensors = [torch.zeros(1, 256, 128) for _ in range(3)]
    tensors[position] = torch.zeros(2, 256, 128)
    with pytest.raises(ValueError, match="same shape"):
        triton_attention(*tensors)


@pytest.mark.parametrize("position", [0, 1, 2], ids=["q", "k", "v"])
@pytest.mark.parametrize("invalid_kind", ["dtype", "noncontiguous", "device"])
def test_triton_rejects_invalid_tensor_properties(position, invalid_kind):
    tensors = [torch.zeros(1, 256, 128) for _ in range(3)]
    if invalid_kind == "dtype":
        tensors[position] = tensors[position].to(torch.float64)
    elif invalid_kind == "noncontiguous":
        tensors[position] = torch.zeros(1, 128, 256).transpose(1, 2)
    else:
        tensors[position] = torch.empty(1, 256, 128, device="meta")
    with pytest.raises(ValueError, match="contiguous cpu float32"):
        triton_attention(*tensors)


@pytest.mark.parametrize("implementation", [pytorch_attention, triton_attention],
                         ids=lambda fn: fn.__name__)
def test_incompatible_matrix_dimensions_are_rejected(implementation):
    q = torch.zeros(1, 256, 128)
    k = torch.zeros(1, 256, 127)
    v = torch.zeros_like(q)
    expected_error = RuntimeError if implementation is pytorch_attention else ValueError
    with pytest.raises(expected_error):
        implementation(q, k, v)
