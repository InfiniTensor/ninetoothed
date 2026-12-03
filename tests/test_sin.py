import torch

import ninetoothed
from ninetoothed import Tensor, block_size
from ninetoothed.language import libdevice

def arrangement(input, output, BLOCK_SIZE=block_size()):
    return (input.tile((BLOCK_SIZE,)), output.tile((BLOCK_SIZE,)))

def application(input, output):
    output = libdevice.sin(input)  # noqa: F841

def sin(input):
    output = torch.empty_like(input)

    sin_kernel = ninetoothed.make(
        arrangement, application, (Tensor(1), Tensor(1))
    )

    sin_kernel(input, output)

    return output

size = 51252
device = "cuda"

input = torch.randn(size, device=device)

assert torch.allclose(sin(input), torch.sin(input))
