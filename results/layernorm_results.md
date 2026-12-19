# Fused LayerNorm (Forward & Backward)

`layernorm.py` implements fused LayerNorm in Triton and integrates it with PyTorch via `torch.autograd.Function`:

- **Forward pass:** One GPU program per row with `fp32` internal accumulation; saves per-row `mean` and `rstd`.
- **Backward pass (Stage 1):** Fused `dx` kernel that accumulates per-row `dw` and `db` into 64 spin-locked partial buffer rows.
- **Backward pass (Stage 2):** 2D tiled reduction that sums the partial rows into the final 1D `dw` and `db` gradients.

## Verification Output

Run with `python layernorm.py` on a CUDA GPU:

```text
[PASS] Small 2D (2x5, fp32): y, dx, dw, db all match PyTorch
[PASS] 3D Transformer (8x16x769, fp32): y, dx, dw, db all match PyTorch
[PASS] Half Precision (64x1024, fp16): y, dx, dw, db all match PyTorch

All LayerNorm forward + backward tests passed!
```

## Covered Edge Cases

- **2x5 (`fp32`):** Fewer rows than `GROUP_SIZE_M` (64) and tail masking (`5` cols padded to `BLOCK_SIZE=8`).
- **8x16x769 (`fp32`):** 3D tensor flattening/reshaping and non-power-of-2 width (`769` padded to `1024`).
- **64x1024 (`fp16`):** Half-precision inputs/outputs with `fp32` internal reductions.