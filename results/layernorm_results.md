# Fused LayerNorm (Forward & Backward)

`layernorm.py` implements fused LayerNorm in Triton and integrates it with PyTorch via `torch.autograd.Function`:

- **Forward pass:** One GPU program per row with `fp32` internal accumulation; saves per-row `mean` and `rstd`.
- **Backward pass (Stage 1):** Fused `dx` kernel that accumulates per-row `dw` and `db` into 64 spin-locked partial buffer rows.
- **Backward pass (Stage 2):** 2D tiled reduction that sums the partial rows into the final 1D `dw` and `db` gradients.

## Verification Output

Run with `python layernorm.py` on an NVIDIA Tesla T4 (`sm_75`):

```text
[PASS] Small 2D (2x5, fp32): y, dx, dw, db all match PyTorch
[PASS] 3D Transformer (8x16x769, fp32): y, dx, dw, db all match PyTorch
[PASS] Half Precision (64x1024, fp16): y, dx, dw, db all match PyTorch

All LayerNorm forward + backward tests passed!
```

## Benchmarks (Tesla T4, `M = 4096`, `fp16`)

### Forward Pass (`2 * bytes / time`)

![LayerNorm Forward Benchmark](layer-norm-forward.png)

| `N` | Triton (GB/s) | PyTorch (GB/s) | Speedup |
| ---: | ---: | ---: | ---: |
| 512 | 157.54 | 181.16 | 0.87x |
| 1024 | 221.41 | 221.41 | 1.00x |
| 2048 | 225.04 | 227.24 | 0.99x |
| 3072 | 225.50 | 193.51 | 1.17x |
| 4096 | 225.99 | 175.48 | 1.29x |
| 5120 | 228.71 | 166.18 | 1.38x |
| 7680 | 227.56 | 157.96 | **1.44x** |
| 8192 | 226.79 | 162.81 | 1.39x |

### Backward Pass (`3 * bytes / time`)

![LayerNorm Backward Benchmark](layer-norm-backward.png)

| `N` | Triton (GB/s) | PyTorch (GB/s) | Speedup |
| ---: | ---: | ---: | ---: |
| 512 | 123.96 | 121.06 | 1.02x |
| 1024 | 171.77 | 133.66 | 1.29x |
| 2048 | 213.70 | 121.01 | 1.77x |
| 2560 | 217.53 | 113.78 | 1.91x |
| 3072 | 204.91 | 105.54 | **1.94x** |
| 4096 | 149.26 | 103.66 | 1.44x |
| 4608 | 82.40 | 99.90 | 0.82x |
| 8192 | 59.53 | 101.03 | 0.59x |

## Key Takeaways

- **Forward:** Holding each row in SRAM keeps Triton steady at **~226–229 GB/s** all the way to `N = 8192`, beating PyTorch by up to **1.44x**.
- **Backward (`N <= 4096`):** Fusing `dx` with spin-locked partial `dw`/`db` accumulation peaks at **217.5 GB/s** (up to **1.94x** faster than PyTorch).
- **Backward cliff (`N > 4096`):** Once `N` crosses `4096`, `next_power_of_2(N)` jumps `BLOCK_SIZE` to `8192`. Keeping `x`, `dy`, `x_hat`, `wdy`, `partial_dw`, and `partial_db` live in `fp32` overflows the T4 register file, causing register spilling to local memory and longer lock hold times.