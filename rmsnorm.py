import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _rms_norm_fwd_fused(
    X,
    Y,
    W,
    Rrms,
    stride,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    X += row * stride
    Y += row * stride

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N
    rrms = tl.rsqrt(mean_sq + eps)
    tl.store(Rrms + row, rrms)

    y = (x * rrms) * w
    tl.store(Y + cols, y, mask=mask)


@triton.jit
def _rms_norm_bwd_dx_fused(
    DX,
    DY,
    DW,
    X,
    W,
    Rrms,
    Lock,
    stride,
    N,
    GROUP_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask = cols < N

    X += row * stride
    DY += row * stride
    DX += row * stride

    lock_id = row % GROUP_SIZE_M
    Lock += lock_id
    Count = Lock + GROUP_SIZE_M
    DW = DW + lock_id * N + cols

    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    rrms = tl.load(Rrms + row)

    xhat = x * rrms
    wdy = w * dy
    xhat = tl.where(mask, xhat, 0.0)
    wdy = tl.where(mask, wdy, 0.0)

    c1 = tl.sum(xhat * wdy, axis=0) / N
    dx = (wdy - xhat * c1) * rrms
    tl.store(DX + cols, dx, mask=mask)

    partial_dw = (dy * xhat).to(w.dtype)
    while tl.atomic_cas(Lock, 0, 1) == 1:
        pass
    count = tl.load(Count)
    if count == 0:
        tl.atomic_xchg(Count, 1)
    else:
        partial_dw += tl.load(DW, mask=mask)
    tl.store(DW, partial_dw, mask=mask)
    tl.debug_barrier()
    tl.atomic_xchg(Lock, 0)


@triton.jit
def _rms_norm_bwd_dw(
    DW,
    FINAL_DW,
    M,
    N,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    dw = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for i in range(0, M, BLOCK_SIZE_M):
        rows = i + tl.arange(0, BLOCK_SIZE_M)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        offs = rows[:, None] * N + cols[None, :]
        dw += tl.load(DW + offs, mask=mask, other=0.0)

    sum_dw = tl.sum(dw, axis=0)
    tl.store(FINAL_DW + cols, sum_dw, mask=cols < N)


class RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        y = torch.empty_like(x)
        x_arg = x.reshape(-1, x.shape[-1])
        M, N = x_arg.shape
        rrms = torch.empty((M,), dtype=torch.float32, device=x.device)

        MAX_FUSED_SIZE = 65536 // x.element_size()
        BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
        if N > BLOCK_SIZE:
            raise RuntimeError("This RMSNorm doesn't support feature dim >= 64KB.")
        num_warps = min(max(BLOCK_SIZE // 256, 1), 8)

        _rms_norm_fwd_fused[(M,)](
            x_arg, y, weight, rrms, x_arg.stride(0), N, eps,
            BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps,
        )
        ctx.save_for_backward(x, weight, rrms)
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, rrms = ctx.saved_tensors
        N = w.shape[0]
        GROUP_SIZE_M = 64
        if N <= 8192:
            GROUP_SIZE_M = 96
        if N <= 4096:
            GROUP_SIZE_M = 128
        if N <= 1024:
            GROUP_SIZE_M = 256

        locks = torch.zeros(2 * GROUP_SIZE_M, dtype=torch.int32, device=w.device)
        _dw = torch.zeros((GROUP_SIZE_M, N), dtype=x.dtype, device=w.device)
        dw = torch.empty((N,), dtype=w.dtype, device=w.device)
        dx = torch.empty_like(dy)

        x_arg = x.reshape(-1, x.shape[-1])
        dy_arg = dy.contiguous().reshape(-1, dy.shape[-1])
        M, N = x_arg.shape

        _rms_norm_bwd_dx_fused[(M,)](
            dx, dy_arg, _dw, x_arg, w, rrms, locks,
            x_arg.stride(0), N,
            BLOCK_SIZE_N=ctx.BLOCK_SIZE,
            GROUP_SIZE_M=GROUP_SIZE_M,
            num_warps=ctx.num_warps,
        )

        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE_N"]),)
        _rms_norm_bwd_dw[grid](
            _dw, dw, min(GROUP_SIZE_M, M), N,
            BLOCK_SIZE_M=32, BLOCK_SIZE_N=128,
        )
        return dx, dw, None


def rms_norm(x, weight, eps=1e-6):
    return RMSNorm.apply(x, weight, eps)


def torch_rms_norm(x, weight, eps=1e-6):
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), weight, eps)
    x_fp32 = x.float()
    rrms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * rrms).to(x.dtype) * weight


def test_rms_norm():
    cases = [
        ("Small 2D (2x5, fp32)", (2, 5), torch.float32, 1e-4, 1e-4),
        ("3D Transformer (8x16x769, fp32)", (8, 16, 769), torch.float32, 1e-4, 1e-4),
        ("Half Precision (64x1024, fp16)", (64, 1024), torch.float16, 1e-2, 1e-2),
    ]
    for name, shape, dtype, atol, rtol in cases:
        N = shape[-1]
        x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
        w = torch.randn((N,), device="cuda", dtype=dtype, requires_grad=True)
        dy = torch.randn_like(x)

        y_tri = rms_norm(x, w, 1e-6)
        y_tri.backward(dy, retain_graph=True)
        dx_tri, dw_tri = x.grad.clone(), w.grad.clone()

        x.grad, w.grad = None, None
        y_ref = torch_rms_norm(x, w, 1e-6)
        y_ref.backward(dy, retain_graph=True)
        dx_ref, dw_ref = x.grad.clone(), w.grad.clone()

        assert torch.allclose(y_tri, y_ref, atol=atol, rtol=rtol), f"{name}: y mismatch"
        assert torch.allclose(dx_tri, dx_ref, atol=atol, rtol=rtol), f"{name}: dx mismatch"
        assert torch.allclose(dw_tri, dw_ref, atol=atol, rtol=rtol), f"{name}: dw mismatch"
        print(f"[PASS] {name}: y, dx, dw all match PyTorch")

    print("\nAll RMSNorm forward + backward tests passed!")


configs = [
    triton.testing.Benchmark(
        x_names=["N"],
        x_vals=[512 * i for i in range(1, 17)],
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "PyTorch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name=f"rms-norm-{mode}",
        args={"M": 4096, "dtype": torch.float16, "mode": mode},
    )
    for mode in ["forward", "backward"]
]


@triton.testing.perf_report(configs)
def bench_rms_norm(M, N, dtype, provider, mode, eps=1e-6):
    need_grad = mode == "backward"
    x = torch.randn((M, N), device="cuda", dtype=dtype, requires_grad=need_grad)
    w = torch.randn((N,), device="cuda", dtype=dtype, requires_grad=need_grad)
    dy = torch.randn_like(x)

    if provider == "triton":
        y_fwd = lambda: rms_norm(x, w, eps)
    else:
        y_fwd = lambda: torch_rms_norm(x, w, eps)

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
            grad_to_none=[x, w],
            rep=200,
        )
    return gbps(ms), gbps(max_ms), gbps(min_ms)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU")
    test_rms_norm()
    bench_rms_norm.run(save_path=".", print_data=True)