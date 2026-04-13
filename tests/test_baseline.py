import pytest
import torch

from gpu_kernel.baseline import (
    rms_norm_naive,
    rms_norm_reference_fp32,
    rms_norm_torch_api,
)


@pytest.fixture(scope="module")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize(
    "shape,hidden",
    [
        ((128, 64), 64),
        ((4, 512, 768), 768),
        ((1, 1, 32), 32),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_naive_matches_fp32_reference(device, shape, hidden, dtype):
    if device.type == "cpu" and dtype in (torch.float16, torch.bfloat16):
        pytest.skip("optional dtypes on CPU")
    torch.manual_seed(0)
    x = torch.randn(shape, device=device, dtype=dtype) * 0.02
    w = torch.ones(hidden, device=device, dtype=dtype)

    out_naive = rms_norm_naive(x, w)
    out_ref = rms_norm_reference_fp32(x, w)

    # Relaxed tolerances for reduced precision tensors
    if dtype == torch.float32:
        assert torch.allclose(out_naive, out_ref, rtol=1e-5, atol=1e-6)
    else:
        assert torch.allclose(out_naive, out_ref, rtol=5e-2, atol=5e-3)


def test_matches_torch_rms_norm_if_available(device):
    if not hasattr(torch.nn.functional, "rms_norm"):
        pytest.skip("F.rms_norm not in this PyTorch")
    torch.manual_seed(1)
    b, t, h = 2, 16, 128
    x = torch.randn(b, t, h, device=device)
    w = torch.randn(h, device=device)

    y1 = rms_norm_naive(x, w)
    y2 = rms_norm_torch_api(x, w)
    assert torch.allclose(y1, y2, rtol=1e-5, atol=1e-6)


def test_wrong_weight_size_raises(device):
    x = torch.randn(2, 8, device=device)
    w = torch.randn(7, device=device)
    with pytest.raises(ValueError, match="last dim"):
        rms_norm_naive(x, w)
