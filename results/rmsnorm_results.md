# Fused RMSNorm (Forward & Backward)

`rmsnorm.py` implements fused RMSNorm (used in Llama, Gemma, Mistral, and Qwen) in Triton and integrates it with PyTorch via `torch.autograd.Function`:

- **Forward pass:** One GPU program per row with `fp32` internal accumulation; drops mean subtraction and bias, saving only per-row `rrms`.
- **Backward pass (Stage 1):** Fused `dx` kernel that accumulates per-row `dw` into spin-locked partial buffer rows (`GROUP_SIZE_M` scaled by `N`).
- **Backward pass (Stage 2):** 2D tiled reduction that sums the partial rows into the final 1D `dw` gradient.

## Verification Output

Run with `python rmsnorm.py` on an NVIDIA Tesla T4 (`sm_75`):

```text
[PASS] Small 2D (2x5, fp32): y, dx, dw all match PyTorch
[PASS] 3D Transformer (8x16x769, fp32): y, dx, dw all match PyTorch
[PASS] Half Precision (64x1024, fp16): y, dx, dw all match PyTorch

All RMSNorm forward + backward tests passed!
```

## Benchmarks (Tesla T4, `M = 4096`, `fp16`)

### Forward Pass (`2 * bytes / time`)

![RMSNorm Forward Benchmark](rms-norm-forward.png)

| `N` | Triton (GB/s) | PyTorch (GB/s) | Speedup |
| ---: | ---: | ---: | ---: |
| 512 | 214.70 | 212.09 | 1.01x |
| 1024 | 221.55 | 226.08 | 0.98x |
| 1536 | 231.92 | 227.62 | 1.02x |
| 2048 | 229.57 | 230.96 | 0.99x |
| 3072 | 229.68 | 201.44 | 1.14x |
| 4096 | 229.33 | 179.06 | 1.28x |
| 5120 | 229.33 | 167.13 | 1.37x |
| 7680 | 229.25 | 160.29 | **1.43x** |
| 8192 | 229.84 | 164.28 | 1.40x |

### Backward Pass (`3 * bytes / time`)

![RMSNorm Backward Benchmark](rms-norm-backward.png)

| `N` | Triton (GB/s) | PyTorch (GB/s) | Speedup |
| ---: | ---: | ---: | ---: |
| 512 | 185.52 | 122.88 | 1.51x |
| 1024 | 217.01 | 135.03 | 1.61x |
| 2048 | 237.70 | 122.27 | 1.94x |
| 2560 | 240.00 | 116.01 | 2.07x |
| 3072 | 239.44 | 107.39 | 2.23x |
| 4096 | 206.14 | 104.97 | 1.96x |
| 4608 | 242.06 | 101.35 | **2.39x** |
| 6144 | 200.89 | 100.22 | 2.00x |
| 8192 | 158.33 | 101.46 | 1.56x |

## Key Takeaways

- **Forward:** Keeping each row in SRAM holds Triton flat at **~229–232 GB/s** up to `N = 8192`, beating PyTorch by up to **1.43x**.
- **Backward:** Dropping `mean`, `bias`, and the `partial_db` buffer cuts live register pressure compared to LayerNorm—eliminating the severe `N > 4096` register-spill cliff. Triton peaks at **242.1 GB/s** (**2.39x** faster than PyTorch at `N = 4608`) and stays **1.56x** faster even at `N = 8192` (`158.3` vs `101.5 GB/s`).