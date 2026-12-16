import torch
import triton
import triton.language as tl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# triton tries these configurations for each new M, N, K
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32},
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32},
            num_warps=4,
            num_stages=3,
        ),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + (
        offs_m[:, None] * stride_am
        + offs_k[None, :] * stride_ak
    )
    b_ptrs = b_ptr + (
        offs_k[:, None] * stride_bk
        + offs_n[None, :] * stride_bn
    )

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K - k)
        b_mask = (offs_k[:, None] < K - k) & (offs_n[None, :] < N)

        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        accumulator = tl.dot(a, b, accumulator)

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = accumulator.to(tl.float16)
    c_ptrs = c_ptr + (
        offs_m[:, None] * stride_cm
        + offs_n[None, :] * stride_cn
    )
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    tl.store(c_ptrs, c, mask=c_mask)


def matmul_triton(a: torch.Tensor, b: torch.Tensor):
    assert a.ndim == 2 and b.ndim == 2, "Inputs must be 2D matrices"
    assert a.is_cuda and b.is_cuda, "Inputs must be on a GPU"
    assert a.device == b.device, "Inputs must be on the same GPU"
    assert a.dtype == b.dtype == torch.float16, "Inputs must be float16"
    assert a.shape[1] == b.shape[0], "Incompatible matrix dimensions"

    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), dtype=torch.float16, device=a.device)

    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(N, meta["BLOCK_N"]),
    )

    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
    )
    return c


def test_matmul():
    torch.manual_seed(0)

    a = torch.randn((513, 259), device=DEVICE, dtype=torch.float16)
    b = torch.randn((259, 517), device=DEVICE, dtype=torch.float16)

    tri_out = matmul_triton(a, b)
    torch_out = torch.matmul(a, b)

    torch.testing.assert_close(
        tri_out, torch_out, atol=1e-2, rtol=1e-2
    )
    print("passed!")
    print("Configuration chosen for test shape:", matmul_kernel.best_config)


def inspect_ptx():
    print("\n--- Environment & PTX Inspection ---")
    print("GPU:", torch.cuda.get_device_name())
    print("Compute capability:", torch.cuda.get_device_capability())
    print("PyTorch:", torch.__version__)
    print("Triton:", triton.__version__)

    M = N = K = 1024
    a = torch.randn((M, K), device=DEVICE, dtype=torch.float16)
    b = torch.randn((K, N), device=DEVICE, dtype=torch.float16)
    c = torch.empty((M, N), device=DEVICE, dtype=torch.float16)
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(N, meta["BLOCK_N"]),
    )

    # inspect the compiled kernel returned by this exact launch
    compiled = matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
    )

    print("Configuration chosen for 1024x1024x1024:", matmul_kernel.best_config)

    ptx = compiled.asm["ptx"]
    has_mma = any(
        op in ptx for op in ("wmma", "mma.sync", "wgmma", "tcgen05.mma")
    )
    has_fma = "fma.rn.f32" in ptx
    print("PTX contains matrix MMA instructions:", has_mma)
    print("PTX contains FP32 FMA instructions:", has_fma)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["M", "N", "K"],
        x_vals=[512 * i for i in range(2, 12)],
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton (Autotuned)", "PyTorch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="TFLOPS",
        plot_name="matmul-autotuned-performance",
        args={},
    )
)
def benchmark(M, N, K, provider):
    a = torch.randn((M, K), device=DEVICE, dtype=torch.float16)
    b = torch.randn((K, N), device=DEVICE, dtype=torch.float16)
    quantiles = [0.5, 0.2, 0.8]

    if provider == "torch":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: torch.matmul(a, b),
            quantiles=quantiles,
        )
    elif provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: matmul_triton(a, b),
            quantiles=quantiles,
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    tflops = lambda time_ms: (
        2 * M * N * K * 1e-12 / (time_ms * 1e-3)
    )
    return tflops(ms), tflops(max_ms), tflops(min_ms)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("This script requires a CUDA GPU")
    test_matmul()
    inspect_ptx()
    benchmark.run(show_plots=True, print_data=True)
