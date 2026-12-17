# Low-Memory Seeded Dropout

`dropout.py` implements 1D inverted dropout in Triton using `tl.rand(seed, offsets)` so the dropout mask is regenerated in registers instead of stored in GPU memory.

## Verification Output

Run with `python dropout.py` on a CUDA GPU:

```text
Input:          tensor([ 1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10., 11., 12., 13., 14.,
        15., 16., 17.], device='cuda:0')
Seed 123:       tensor([ 0.,  4.,  0.,  0.,  0., 12.,  0.,  0., 18., 20.,  0., 24.,  0., 28.,
        30., 32.,  0.], device='cuda:0')
Seed 123 again: tensor([ 0.,  4.,  0.,  0.,  0., 12.,  0.,  0., 18., 20.,  0., 24.,  0., 28.,
        30., 32.,  0.], device='cuda:0')
Seed 456:       tensor([ 2.,  0.,  0.,  8.,  0., 12., 14.,  0., 18., 20.,  0.,  0.,  0., 28.,
         0.,  0.,  0.], device='cuda:0')

Drop rate at p=0.2 (target ~0.20): 0.1986
Output mean (target ~10.00):       10.0179
passed!
```