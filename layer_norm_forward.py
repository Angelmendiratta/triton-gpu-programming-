import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def layer_norm_forward_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    mean_ptr,
    rstd_ptr,
    stride_x_row,
    stride_y_row,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    valid = cols < n_cols

    x_row_ptr = x_ptr + row_id * stride_x_row
    x_raw = tl.load(x_row_ptr + cols, mask=valid, other=0.0)
    x = x_raw.to(tl.float32)

    mean = tl.sum(x, axis=0) / n_cols

    centered = tl.where(valid, x - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / n_cols

    inverse_std = tl.rsqrt(variance + eps)

    tl.store(mean_ptr + row_id, mean)
    tl.store(rstd_ptr + row_id, inverse_std)

    normalized = centered * inverse_std
    weight = tl.load(weight_ptr + cols, mask=valid, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=valid, other=0.0).to(tl.float32)
    output = normalized * weight + bias

    y_row_ptr = output_ptr + row_id * stride_y_row
    tl.store(y_row_ptr + cols, output.to(x_raw.dtype), mask=valid)


def layer_norm_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
):
    assert x.is_cuda, "Input must be on a CUDA GPU"
    assert x.ndim >= 2, "Input must have at least 2 dimensions"
    assert x.is_contiguous(), "Input must be contiguous"
    assert x.dtype in (torch.float32, torch.float16, torch.bfloat16), (
        "Input must be float32, float16, or bfloat16"
    )
    assert eps > 0, "eps must be positive"

    x_2d = x.reshape(-1, x.shape[-1])
    n_rows, n_cols = x_2d.shape
    assert n_rows > 0 and n_cols > 0, "Input dimensions must be non-empty"

    assert weight.shape == (n_cols,) and bias.shape == (n_cols,)
    assert weight.device == x.device and bias.device == x.device
    assert weight.dtype == bias.dtype == x.dtype
    assert weight.is_contiguous() and bias.is_contiguous()

    block_size = triton.next_power_of_2(n_cols)
    assert block_size <= 16384, "Single-pass kernel supports n_cols up to 16384"

    output = torch.empty_like(x_2d)
    mean = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)

    grid = (n_rows,)

    layer_norm_forward_kernel[grid](
        x_2d,
        weight,
        bias,
        output,
        mean,
        rstd,
        x_2d.stride(0),
        output.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
    )

    return output.reshape_as(x), mean, rstd


def test_layer_norm():

    x_small = torch.tensor(
        [
            [1.0, 1.0, 3.0, 3.0, 2.0],
            [10.0, 10.0, 30.0, 30.0, 20.0],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    w_ones = torch.ones(5, device="cuda", dtype=torch.float32)
    b_zeros = torch.zeros(5, device="cuda", dtype=torch.float32)

    y_tri, mean_tri, rstd_tri = layer_norm_forward(x_small, w_ones, b_zeros)
    y_ref = F.layer_norm(x_small, (5,), w_ones, b_zeros, eps=1e-5)

    torch.testing.assert_close(y_tri, y_ref, atol=1e-5, rtol=1e-5)
    print("Scale-invariance input:\n", x_small)
    print("Triton output:\n", y_tri)
    print("PyTorch output:\n", y_ref)

    torch.manual_seed(0)
    B, S, N = 8, 16, 769
    x = torch.randn((B, S, N), device="cuda", dtype=torch.float32)
    w = torch.randn((N,), device="cuda", dtype=torch.float32)
    b = torch.randn((N,), device="cuda", dtype=torch.float32)

    y_tri, mean_tri, rstd_tri = layer_norm_forward(x, w, b, eps=1e-5)
    y_ref = F.layer_norm(x, (N,), w, b, eps=1e-5)

    x_flat = x.reshape(-1, N)
    mean_ref = x_flat.mean(dim=-1)
    rstd_ref = torch.rsqrt(x_flat.var(dim=-1, unbiased=False) + 1e-5)

    torch.testing.assert_close(y_tri, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mean_tri, mean_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rstd_tri, rstd_ref, atol=1e-5, rtol=1e-5)

    x_fp16 = torch.randn((64, 1024), device="cuda", dtype=torch.float16)
    w_fp16 = torch.randn((1024,), device="cuda", dtype=torch.float16)
    b_fp16 = torch.randn((1024,), device="cuda", dtype=torch.float16)

    y_tri_16, _, _ = layer_norm_forward(x_fp16, w_fp16, b_fp16, eps=1e-5)
    y_ref_16 = F.layer_norm(x_fp16, (1024,), w_fp16, b_fp16, eps=1e-5)

    torch.testing.assert_close(y_tri_16, y_ref_16, atol=1e-2, rtol=1e-2)
    print("\nAll LayerNorm forward tests passed!")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU")
    test_layer_norm()