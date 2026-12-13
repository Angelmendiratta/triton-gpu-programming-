import sys
import torch
import triton
import triton.language as tl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=None)
    y = tl.load(y_ptr + offsets, mask=mask, other=None)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


def add(x, y):
  #pre allocate the output
  output = torch.empty_like(x)

  #check that tensors are on same device
  assert x.is_cuda and y.is_cuda, "Both inputs must be on a GPU"
  assert x.device == y.device, "Both inputs must be on the same GPU"

  #defining our launch grid
  n_elements = output.numel()
  #ceiling division 
  grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE'] ),)

  add_kernel[grid](
        x, y, output, n_elements,
        BLOCK_SIZE=1024
    )

  return output

def test_add_kernel(size, atol=1e-3, rtol=1e-3, device=DEVICE):
  #create test data
  torch.manual_seed(0)
  x = torch.randn(size, device=DEVICE)
  y = torch.randn(size, device=DEVICE)
  #run triton kernel and pytorch equivalent
  z_tri = add(x,y)
  z_ref = x+y
  #compare
  torch.testing.assert_close(z_tri, z_ref, atol=atol, rtol=rtol)
  print("passed")

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=[2**i for i in range(12, 28, 1)],
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "Torch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="vector-add-performance",
        args={},
    )
)
def benchmark(size, provider):
    x = torch.randn(size, device=DEVICE, dtype=torch.float32)
    y = torch.randn(size, device=DEVICE, dtype=torch.float32)
    quantiles = [0.5, 0.05, 0.95]

    if provider == "torch":
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles)
    if provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles)

    gbps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms), gbps(max_ms), gbps(min_ms)



test_add_kernel(size=4096)
test_add_kernel(size=4097)

benchmark.run(print_data=True, show_plots=True)