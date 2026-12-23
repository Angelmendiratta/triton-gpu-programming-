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

    # upcast to fp32 so reductions don't overflow in fp16/bf16
    x_row_ptr = x_ptr + row_id * stride_x_row
    x_raw = tl.load(x_row_ptr + cols, mask=valid, other=0.0)
    x = x_raw.to(tl.float32)

    mean = tl.sum(x, axis=0) / n_cols

    # zero out padded lanes before squaring, otherwise (0 - mean)^2 skews variance
    centered = tl.where(valid, x - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / n_cols
    inverse_std = tl.rsqrt(variance + eps)

    # stash per-row stats for backward
    tl.store(mean_ptr + row_id, mean)
    tl.store(rstd_ptr + row_id, inverse_std)

    normalized = centered * inverse_std
    weight = tl.load(weight_ptr + cols, mask=valid, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=valid, other=0.0).to(tl.float32)
    output = normalized * weight + bias

    y_row_ptr = output_ptr + row_id * stride_y_row
    tl.store(y_row_ptr + cols, output.to(x_raw.dtype), mask=valid)


@triton.jit
def layer_norm_backward_dx_fused_kernel(
    dx_ptr,
    dy_ptr,
    partial_dw_ptr,
    partial_db_ptr,
    x_ptr,
    weight_ptr,
    mean_ptr,
    rstd_ptr,
    locks_ptr,
    stride_row,
    n_cols,
    GROUP_SIZE_M: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    valid = cols < n_cols

    row_offset = row_id * stride_row
    x_raw = tl.load(x_ptr + row_offset + cols, mask=valid, other=0.0)
    dy_raw = tl.load(dy_ptr + row_offset + cols, mask=valid, other=0.0)

    x = x_raw.to(tl.float32)
    dy = dy_raw.to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=valid, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row_id)
    rstd = tl.load(rstd_ptr + row_id)

    x_hat = tl.where(valid, (x - mean) * rstd, 0.0)
    wdy = tl.where(valid, weight * dy, 0.0)

    c1 = tl.sum(x_hat * wdy, axis=0) / n_cols
    c2 = tl.sum(wdy, axis=0) / n_cols
    dx = (wdy - (x_hat * c1 + c2)) * rstd

    tl.store(dx_ptr + row_offset + cols, dx.to(x_raw.dtype), mask=valid)

    partial_dw = tl.where(valid, dy * x_hat, 0.0)
    partial_db = tl.where(valid, dy, 0.0)

    # hash rows into GROUP_SIZE_M buckets to keep lock contention low
    lock_id = row_id % GROUP_SIZE_M
    lock_ptr = locks_ptr + lock_id
    dw_row_ptr = partial_dw_ptr + lock_id * n_cols
    db_row_ptr = partial_db_ptr + lock_id * n_cols

    while tl.atomic_cas(lock_ptr, 0, 1) == 1:
        pass

    partial_dw += tl.load(dw_row_ptr + cols, mask=valid, other=0.0)
    partial_db += tl.load(db_row_ptr + cols, mask=valid, other=0.0)
    tl.store(dw_row_ptr + cols, partial_dw, mask=valid)
    tl.store(db_row_ptr + cols, partial_db, mask=valid)

    # flush stores before dropping the lock
    tl.debug_barrier()
    tl.atomic_xchg(lock_ptr, 0)


@triton.jit
def layer_norm_backward_dwdb_kernel(
    partial_dw_ptr,
    partial_db_ptr,
    dw_ptr,
    db_ptr,
    group_size_m,
    n_cols,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    # reduce the partial rows down each column tile
    pid = tl.program_id(axis=0)
    cols = pid * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    col_mask = cols < n_cols

    acc_dw = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc_db = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for off_m in range(0, group_size_m, BLOCK_SIZE_M):
        rows = off_m + tl.arange(0, BLOCK_SIZE_M)
        mask = (rows[:, None] < group_size_m) & col_mask[None, :]
        offs = rows[:, None] * n_cols + cols[None, :]
        acc_dw += tl.load(partial_dw_ptr + offs, mask=mask, other=0.0)
        acc_db += tl.load(partial_db_ptr + offs, mask=mask, other=0.0)

    dw = tl.sum(acc_dw, axis=0)
    db = tl.sum(acc_db, axis=0)

    tl.store(dw_ptr + cols, dw.to(dw_ptr.dtype.element_ty), mask=col_mask)
    tl.store(db_ptr + cols, db.to(db_ptr.dtype.element_ty), mask=col_mask)


class TritonLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5):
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

        layer_norm_forward_kernel[(n_rows,)](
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

        ctx.save_for_backward(x_2d, weight, mean, rstd)
        ctx.block_size = block_size
        ctx.input_shape = x.shape

        return output.reshape_as(x)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, mean, rstd = ctx.saved_tensors
        dy_2d = dy.contiguous().reshape(-1, dy.shape[-1])
        n_rows, n_cols = x_2d.shape

        group_size_m = 64
        dx = torch.empty_like(x_2d)
        partial_dw = torch.zeros((group_size_m, n_cols), device=x_2d.device, dtype=torch.float32)
        partial_db = torch.zeros((group_size_m, n_cols), device=x_2d.device, dtype=torch.float32)
        locks = torch.zeros((group_size_m,), device=x_2d.device, dtype=torch.int32)

        layer_norm_backward_dx_fused_kernel[(n_rows,)](
            dx,
            dy_2d,
            partial_dw,
            partial_db,
            x_2d,
            weight,
            mean,
            rstd,
            locks,
            x_2d.stride(0),
            n_cols,
            GROUP_SIZE_M=group_size_m,
            BLOCK_SIZE=ctx.block_size,
        )

        dw = torch.empty((n_cols,), device=x_2d.device, dtype=weight.dtype)
        db = torch.empty((n_cols,), device=x_2d.device, dtype=weight.dtype)

        grid_dwdb = lambda meta: (triton.cdiv(n_cols, meta["BLOCK_SIZE_N"]),)
        layer_norm_backward_dwdb_kernel[grid_dwdb](
            partial_dw,
            partial_db,
            dw,
            db,
            group_size_m,
            n_cols,
            BLOCK_SIZE_M=32,
            BLOCK_SIZE_N=128,
        )

        # eps is a plain float, so its grad is None
        return dx.reshape(ctx.input_shape), dw, db, None


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5):
    return TritonLayerNorm.apply(x, weight, bias, eps)


def test_layer_norm():
    def run_case(name, shape, dtype, atol, rtol):
        torch.manual_seed(0)
        n_cols = shape[-1]

        x_tri = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
        w_tri = torch.randn((n_cols,), device="cuda", dtype=dtype, requires_grad=True)
        b_tri = torch.randn((n_cols,), device="cuda", dtype=dtype, requires_grad=True)

        x_ref = x_tri.detach().clone().requires_grad_(True)
        w_ref = w_tri.detach().clone().requires_grad_(True)
        b_ref = b_tri.detach().clone().requires_grad_(True)

        dy = torch.randn(shape, device="cuda", dtype=dtype)

        y_tri = layer_norm(x_tri, w_tri, b_tri, eps=1e-5)
        y_tri.backward(dy)

        y_ref = F.layer_norm(x_ref, (n_cols,), w_ref, b_ref, eps=1e-5)
        y_ref.backward(dy)

        torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
        torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=atol, rtol=rtol)
        torch.testing.assert_close(b_tri.grad, b_ref.grad, atol=atol, rtol=rtol)
        print(f"[PASS] {name}: y, dx, dw, db all match PyTorch")

    # fewer rows than group_size_m + non-pow2 width
    run_case("Small 2D (2x5, fp32)", (2, 5), torch.float32, atol=1e-5, rtol=1e-5)
    run_case("3D Transformer (8x16x769, fp32)", (8, 16, 769), torch.float32, atol=1e-4, rtol=1e-4)
    run_case("Half Precision (64x1024, fp16)", (64, 1024), torch.float16, atol=2e-2, rtol=2e-2)

    print("\nAll LayerNorm forward + backward tests passed!")


configs = [
    triton.testing.Benchmark(
        x_names=["N"],
        x_vals=[512 * i for i in range(1, 17)],  # 512 to 8192
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "PyTorch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name=f"layer-norm-{mode}",
        args={"M": 4096, "dtype": torch.float16, "mode": mode},
    )
    for mode in ["forward", "backward"]
]


@triton.testing.perf_report(configs)
def bench_layer_norm(M, N, dtype, provider, mode, eps=1e-5):
    need_grad = mode == "backward"
    x = torch.randn((M, N), device="cuda", dtype=dtype, requires_grad=need_grad)
    w = torch.randn((N,), device="cuda", dtype=dtype, requires_grad=need_grad)
    b = torch.randn((N,), device="cuda", dtype=dtype, requires_grad=need_grad)
    dy = torch.randn_like(x)

    if provider == "triton":
        y_fwd = lambda: layer_norm(x, w, b, eps)
    else:
        y_fwd = lambda: F.layer_norm(x, (N,), w, b, eps)

    quantiles = [0.5, 0.2, 0.8]

    if mode == "forward":
        gbps = lambda ms: 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
        ms, min_ms, max_ms = triton.testing.do_bench(y_fwd, quantiles=quantiles, rep=200)
    else:
        y = y_fwd()
        gbps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: y.backward(dy, retain_graph=True),
            quantiles=quantiles,
            grad_to_none=[x, w, b],
            rep=200,
        )

    # slower time (max_ms) = lower GB/s, faster time (min_ms) = higher GB/s
    return gbps(ms), gbps(max_ms), gbps(min_ms)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU")
    test_layer_norm()
    bench_layer_norm.run(save_path=".", print_data=True)