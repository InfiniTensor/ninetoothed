"""Correctness of prepared-launch reuse across fresh and strided outputs."""

import torch

import ninetoothed
from ninetoothed import Tensor, block_size


def _copy_kernel():
    block = block_size()

    def arrangement(x, out):
        return x.flatten().tile((block,)), out.flatten().tile((block,))

    def application(x, out):
        out = x

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(1), Tensor(1)),
        kernel_name="test_runtime_static_cache_copy",
        max_num_configs=1,
    )


def test_fresh_output_allocations_are_reused():
    kernel = _copy_kernel()
    x = torch.randn((4096,), device="cuda")

    for _ in range(8):
        out = torch.empty_like(x)
        kernel(x, out)
        torch.testing.assert_close(out, x)


def test_changed_strides_are_not_reused():
    kernel = _copy_kernel()
    x = torch.randn((4096,), device="cuda")
    storage = torch.empty((8192,), device="cuda")

    out = storage[:4096]
    kernel(x, out)
    torch.testing.assert_close(out, x)

    out = storage[1:4097]
    kernel(x, out)
    torch.testing.assert_close(out, x)
