import functools
from dataclasses import replace

import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from tests.utils import get_available_devices

BLOCK_SIZE_M = Symbol("BLOCK_SIZE_M", meta=True)
BLOCK_SIZE_N = Symbol("BLOCK_SIZE_N", meta=True)
BLOCK_SIZE_K = Symbol("BLOCK_SIZE_K", meta=True)


def arrangement(
    lhs,
    rhs,
    output,
    BLOCK_SIZE_M=BLOCK_SIZE_M,
    BLOCK_SIZE_N=BLOCK_SIZE_N,
    BLOCK_SIZE_K=BLOCK_SIZE_K,
):
    output_tiled = output.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))

    lhs_tiled = (
        lhs.tile((BLOCK_SIZE_M, BLOCK_SIZE_K))
        .tile((1, -1))
        .expand((-1, output_tiled.shape[1]))
    )
    lhs_tiled.dtype = lhs_tiled.dtype.squeeze(0)

    rhs_tiled = (
        rhs.tile((BLOCK_SIZE_K, BLOCK_SIZE_N))
        .tile((-1, 1))
        .expand((output_tiled.shape[0], -1))
    )
    rhs_tiled.dtype = rhs_tiled.dtype.squeeze(1)

    return lhs_tiled, rhs_tiled, output_tiled


def application(lhs, rhs, output):
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)

    for k in range(lhs.shape[0]):
        accumulator += ntl.dot(lhs[k], rhs[k])

    output = accumulator.to(ntl.float16)


def matmul(lhs, rhs):
    output = torch.empty(
        (lhs.shape[0], rhs.shape[1]), device=lhs.device, dtype=torch.float16
    )

    matmul_kernel = ninetoothed.make(
        arrangement, application, (Tensor(2), Tensor(2), Tensor(2))
    )

    matmul_kernel(lhs, rhs, output)

    return output


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_jit_matrix_constants_do_not_freeze_layout_or_change_aot_source():
    compilation = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=(Tensor(2), Tensor(2), Tensor(2)),
            backend="triton",
            num_warps=4,
            max_num_configs=1,
        )
    )
    params = {
        binding.name
        for binding in compilation.launch_abi.kernel_args
        if binding.kind in {"shape", "stride"}
    }.intersection(compilation.kernel.metadata["runtime_shape_params"])
    assert params
    assert all(
        f"\n    {name}," in compilation.artifact.primary_source for name in params
    )
    kernel = DEFAULT_COMPILER.materialize(compilation)
    assert params <= {p.name for p in kernel._kernel.params if p.is_constexpr}
    assert kernel._compilation.launch_abi == compilation.launch_abi

    for m, k, n, stride in (
        (32, 32, 32, 1),
        (48, 32, 64, 2),
        (32, 32, 32, 1),
        (32, 0, 32, 1),
    ):
        a = torch.randint(-2, 3, (m, k * stride), device="cuda").half()[:, ::stride]
        b = torch.randint(-2, 3, (k, n), device="cuda").half()
        out = torch.empty((m, n), device="cuda", dtype=torch.float16)
        kernel(a, b, out)
        torch.testing.assert_close(out, a @ b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_jit_layout_constants_for_single_schedule_high_rank_dot():
    def high_rank_arrangement(a, b, out):
        return arrangement(
            a.squeeze(0).squeeze(0), b.squeeze(0).squeeze(0), out.squeeze(0).squeeze(0)
        )

    request = CompileRequest(
        arrangement=high_rank_arrangement,
        application=application,
        tensors=tuple(Tensor(shape=(1, 1, 32, 32)) for _ in range(3)),
        backend="triton",
        num_warps=4,
        max_num_configs=1,
    )
    comp = DEFAULT_COMPILER.compile(request)
    kernel = DEFAULT_COMPILER.materialize(comp)
    strides = {
        binding.name
        for binding in comp.launch_abi.kernel_args
        if binding.kind == "stride"
    }
    assert strides
    assert strides <= {
        param.name for param in kernel._kernel.params if param.is_constexpr
    }
    tuned = DEFAULT_COMPILER.compile(
        replace(request, num_warps=(4, 8), max_num_configs=2)
    )
    assert len(tuned.launch_plan.tuning_candidates) == 2
    tuned_kernel = DEFAULT_COMPILER.materialize(tuned)
    assert not strides.intersection(
        param.name for param in tuned_kernel._kernel.params if param.is_constexpr
    )

    a, b = (
        torch.randint(-2, 3, (1, 1, 32, 32), device="cuda").half() for _ in range(2)
    )
    out = torch.empty_like(a)

    for lhs in (a, a.transpose(-1, -2), a):
        kernel(lhs, b, out)
        torch.testing.assert_close(out, lhs @ b, rtol=0, atol=0)

    from ninetoothed.backends.materializers.triton import _MAX_EXACT_DOT_LAYOUTS

    for pad in range(1, _MAX_EXACT_DOT_LAYOUTS + 3):
        lhs = torch.empty(1, 1, 32, 32 + pad, device="cuda", dtype=a.dtype)[..., :32]
        lhs.copy_(a)
        kernel(lhs, b, out)
        torch.testing.assert_close(out, a @ b, rtol=0, atol=0)

    exact_cache = kernel._kernel.device_caches[torch.cuda.current_device()][0]
    assert len(exact_cache) == _MAX_EXACT_DOT_LAYOUTS


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shape_churn_stops_creating_exact_dot_variants(monkeypatch):
    from triton.runtime.jit import JITFunction

    handle = ninetoothed.make(
        functools.partial(
            arrangement, BLOCK_SIZE_M=16, BLOCK_SIZE_N=16, BLOCK_SIZE_K=16
        ),
        application,
        (Tensor(2), Tensor(2), Tensor(2)),
        num_warps=4,
        num_stages=1,
        kernel_name="bounded_matrix_layout",
    )
    compiled = []
    original = JITFunction._do_compile

    def count(self, *args, **kwargs):
        if self.__name__ == handle._kernel.__name__:
            compiled.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(JITFunction, "_do_compile", count)
    b = torch.eye(16, device="cuda", dtype=torch.float16)
    counts = []

    for m in range(16, 16 * 15, 16):
        a = torch.randn(m, 16, device="cuda", dtype=torch.float16)
        out = torch.empty_like(a)
        handle(a, b, out)
        torch.testing.assert_close(out, a, rtol=0, atol=0)
        counts.append(len(compiled))

    assert compiled and compiled[0] is handle._kernel
    assert len(set(compiled)) == 2
    assert compiled.count(handle._kernel) == 8 and counts[-1] == 9
    assert counts[:2] == [1, 2]
    assert counts[-3:] == [counts[-3]] * 3

    # Empty output skips compilation; empty contraction still writes zeros.
    count = len(compiled)
    empty_out = torch.empty(0, 16, device="cuda", dtype=torch.float16)
    handle(empty_out, b, empty_out)
    assert len(compiled) == count

    with pytest.raises(TypeError, match="rank 0"):
        handle(b[0, 0], b, empty_out)

    out = torch.full_like(b, 7)
    handle(b[:, :0], b[:0], out)
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dynamic_dot_fallback_has_separate_tuning_timings(tmp_path, monkeypatch):
    import ninetoothed.auto_tuner as tuning
    import ninetoothed.backends.materializers.triton as materializer

    monkeypatch.setattr(materializer, "_MAX_EXACT_DOT_LAYOUTS", 1)
    monkeypatch.setattr(tuning, "_AUTO_TUNING_CACHE_DIR", tmp_path)
    benchmarks = []

    def benchmark(func, args, kwargs):
        benchmarks.append(tuple(args[0].shape))

        return 1.0

    monkeypatch.setattr(tuning, "_default_benchmark", benchmark)
    b = torch.eye(16, device="cuda", dtype=torch.float16)
    comp = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=functools.partial(
                arrangement, BLOCK_SIZE_M=16, BLOCK_SIZE_N=16, BLOCK_SIZE_K=16
            ),
            application=application,
            tensors=(Tensor(2), Tensor(2), Tensor(2)),
            backend="triton",
            num_warps=(4, 8),
            num_stages=1,
            max_num_configs=2,
        )
    )

    for sizes in ((16, 32), (32, 16)):
        handle = DEFAULT_COMPILER.materialize(comp)
        assert len(handle._tuner._funcs) == 2

        for m in sizes:
            a = torch.randn(m, 16, device="cuda", dtype=torch.float16)
            out = torch.empty_like(a)
            handle(a, b, out)
            torch.testing.assert_close(out, a, rtol=0, atol=0)
    # Each shape is timed once for each candidate in BOTH source namespaces.

    assert benchmarks.count((16, 16)) == benchmarks.count((32, 16)) == 4
    assert len(list(tmp_path.glob("*/selection.json"))) == 2


_FLOAT8_E5M2_CONFIG = (
    ((torch.float8_e5m2, 0.125),) if hasattr(torch, "float8_e5m2") else ()
)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype, atol", ((torch.float16, 1e-8),) + _FLOAT8_E5M2_CONFIG)
@pytest.mark.parametrize("k", (512,))
@pytest.mark.parametrize("n", (512,))
@pytest.mark.parametrize("m", (512,))
def test(m, n, k, dtype, device, atol):
    randn_dtype = dtype if dtype != torch.float8_e5m2 else torch.float16

    input = torch.randn((m, k), dtype=randn_dtype, device=device)
    other = torch.randn((k, n), dtype=randn_dtype, device=device)

    if dtype == torch.float8_e5m2:
        input = input.to(dtype)
        other = other.T.to(dtype)

        output = matmul(input, other)
        expected = torch.matmul(input.to(torch.float16), other.to(torch.float16))
    else:
        output = matmul(input, other)
        expected = torch.matmul(input, other)

    assert torch.allclose(output, expected, atol=atol)
