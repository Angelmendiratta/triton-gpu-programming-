import torch
import triton
import triton.language as tl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@triton.jit
def dropout_kernel(x_ptr, output_ptr, n_elements, p, seed, BLOCK_SIZE: tl.constexpr, ):
  pid = tl.program_id(axis=0)
  offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
  valid = offsets<n_elements
  x = tl.load(x_ptr + offsets, mask=valid, other=0.0)
  random_values = tl.rand(seed, offsets)
  keep = random_values >= p
  output = tl.where(keep, x / (1.0 - p), 0.0)
  tl.store(output_ptr + offsets, output, mask=valid)

def dropout_triton(
    x: torch.Tensor,
    p: float,
    seed: int,
    block_size: int = 1024,):
  assert x.is_cuda, "Input must be on a CUDA GPU"
  assert x.ndim == 1, "This example expects a 1D tensor"
  assert x.is_contiguous(), "Input must be contiguous"
  assert x.dtype == torch.float32, "This example expects float32"
  assert 0.0 <= p < 1.0, "p must be at least 0 and less than 1"
  assert block_size > 0 and (block_size & (block_size - 1)) == 0, (
        "block_size must be a power of 2"
    )
  output = torch.empty_like(x)
  n_elements = x.numel()

  if n_elements == 0:
    return output

  grid = lambda meta: (
        triton.cdiv(n_elements, meta["BLOCK_SIZE"]),
    )
  dropout_kernel[grid](
        x,
        output,
        n_elements,
        p,
        seed,
        BLOCK_SIZE=block_size,
    )
  return output
        
def test_dropout():
  x = torch.arange(1, 18, device="cuda", dtype = torch.float32)
  p = 0.5
  
  first = dropout_triton(x, p=p, seed=123, block_size=8)
  again = dropout_triton(x, p=p, seed=123, block_size=8)
  different_seed = dropout_triton(x, p=p, seed=564, block_size=8)

  assert torch.equal(first, again), "Same seed must produce identical output"
  assert not torch.equal(first, different_seed), "Different seeds should differ"

  scaled_x = x/(1.0-p)
  valid_vals = (first == 0.0) | torch.isclose(first, scaled_x, rtol=1e-6, atol=1e-6)
  assert torch.all(valid_vals).item(), "Outputs must be 0 or x / (1 - p)"

  print("Input:         ", x)
  print("Seed 123:      ", first)
  print("Seed 123 again:", again)
  print("Seed 456:      ", different_seed)

  no_drop = dropout_triton(x, p=0.0, seed=123, block_size=8)
  assert torch.equal(no_drop, x), "p=0.0 must leave input unchanged"

  empty = torch.empty(0, device="cuda", dtype=torch.float32)
  assert dropout_triton(empty, p=0.5, seed=123).numel() == 0

  #Statistical check at scale: verify ~20% drop rate, unbiased mean (~10.0), and default block_size=1024
  x_large = torch.full((100_000,), 10.0, device="cuda", dtype=torch.float32 )
  out_large = dropout_triton(x_large, p=0.2, seed=42)

  drop_rate = (out_large == 0.0).float().mean().item()
  avg_val = out_large.mean().item()
  expected_scaled = torch.full_like(x_large, 10.0 / (1.0 - 0.2))

  assert torch.all(
        (out_large == 0.0) | torch.isclose(out_large, expected_scaled, rtol=1e-6, atol=1e-6)).item()
  assert abs(drop_rate - 0.2) < 0.01, f"Unexpected drop rate: {drop_rate}"
  assert abs(avg_val - 10.0) < 0.2, f"Unexpected mean: {avg_val}"

  print(f"\nDrop rate at p=0.2 (target ~0.20): {drop_rate:.4f}")
  print(f"Output mean (target ~10.00):       {avg_val:.4f}")
  print("passed!")

if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("This script requires a CUDA GPU")
    test_dropout()

