import torch
import triton
import triton.language as tl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@triton.jit
def softmax_kernel(output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,):
  row_idx = tl.program_id(axis=0)
  row_start_ptr = input_ptr + row_idx*input_row_stride
  col_offsets = tl.arange(0, BLOCK_SIZE)
  mask = col_offsets < n_cols

  #load row in SRAM
  row = tl.load(row_start_ptr+col_offsets, mask=mask, other=-float('inf'))

  #all math
  row_minus_max = row - tl.max(row, axis=0)
  numerator = tl.exp(row_minus_max)
  denominator = tl.sum(numerator, axis=0)
  softmax_output = numerator / denominator

  # write the finished row back to VRAM, ignoring padded slots
  output_row_start_ptr = output_ptr + row_idx * output_row_stride
  tl.store(output_row_start_ptr + col_offsets, softmax_output, mask=mask)
  
def fused_softmax(x:torch.tensor):
  n_rows, n_cols = x.shape
  BLOCK_SIZE = triton.next_power_of_2(n_cols)
  y = torch.empty_like(x)
  grid = (n_rows, )

  softmax_kernel[grid](
      y, x, x.stride(0), y.stride(0), n_cols, BLOCK_SIZE=BLOCK_SIZE
  )
  return y

def test_softmax():
  torch.manual_seed(0)
  x = torch.randn(1823, 781, device=DEVICE)
  y_triton = fused_softmax(x)
  y_torch = torch.softmax(x, axis=1)
  torch.testing.assert_close(y_triton, y_torch, atol=1e-3, rtol=1e-3)
  print("passed")

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["N"],
        x_vals=[128 * i for i in range(2, 50)],
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "PyTorch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="softmax-performance",
        args={"M": 4096},
    )
)
def benchmark(M, N, provider):
    x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]

    if provider == "torch":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: torch.softmax(x, axis=-1), quantiles=quantiles
        )
    if provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: fused_softmax(x), quantiles=quantiles
        )

    gbps = lambda ms: 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms), gbps(max_ms), gbps(min_ms)


if __name__ == "__main__":
    test_softmax()
    benchmark.run(show_plots=True, print_data=True)

