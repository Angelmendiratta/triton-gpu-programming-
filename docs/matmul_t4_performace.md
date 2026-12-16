# FP16 MatMul Benchmark on a Tesla T4

`matmul_autotuned.py` implements a 2D tiled `float16` matrix multiplication kernel in Triton using `tl.dot`, accumulates products in `float32`, and writes the output back as `float16`. The script checks numerical accuracy against `torch.matmul`, inspects the compiled PTX for a `1024 × 1024 × 1024` launch, and benchmarks the autotuned kernel against PyTorch.

## Why Triton Stayed Near 1.2 TFLOPS

In the benchmark (`M = N = K` from `1024` to `5632`), Triton stayed around **1.2 TFLOPS**, while PyTorch reached roughly **19–38 TFLOPS** (and **15–35 TFLOPS** in the earlier fixed `64 × 64 × 32` run). Adding `@triton.autotune` across four tile and stage combinations did not raise throughput for two reasons:

1. **Turing (`sm_75`) falls back to scalar FMA in Triton:** The Tesla T4 has compute capability `7.5`. Upstream Triton targets compute capability `8.0+` (Ampere and newer) for Tensor Core `tl.dot` lowering. On GPUs below `8.0`, Triton compiles `tl.dot` into scalar `fma.rn.f32` instructions on standard CUDA cores instead of matrix MMA instructions (`wmma` or `mma.sync`).
2. **Tile tuning cannot change the underlying math instructions:** All four `@triton.autotune` configurations (`64×64`, `64×128`, `128×64`, and `128×128` with `BLOCK_K=32`, `num_warps=4`, and `num_stages` of `2` or `3`) still lower to scalar `fma.rn.f32` loops on the T4. Changing tile shapes and pipeline stages only adjusts data reuse, which cannot match Tensor Core throughput.

PyTorch's `torch.matmul` calls NVIDIA's cuBLAS library, which uses Turing Tensor Core instructions (`wmma` / `mma.sync`) on a T4. The low Triton curve comes from hardware target support in Triton's compiler, not a bug in the kernel math.

## Correctness and PTX Check

- **Correctness test:** Multiplies `(513, 259)` by `(259, 517)` (`M=513, N=517, K=259`) to test edge masking along all three dimensions. Passes `torch.testing.assert_close` with `atol=1e-2` and `rtol=1e-2`.
- **PTX inspection (`1024 × 1024 × 1024`):** `inspect_ptx()` reads `compiled.asm["ptx"]` from the winning launch (`BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=2`) and prints:
  - `PTX contains matrix MMA instructions: False`
  - `PTX contains FP32 FMA instructions: True`

## Benchmark Plot

![Autotuned FP16 MatMul on Tesla T4](../results/matmul_autotuned_perf.png)

## How to Run

```bash
python matmul_autotuned.py