"""Compatibility wrapper for the historical :mod:`ninetoothed.make` API."""

from ninetoothed.compiler.driver import make as _compiler_make
from ninetoothed.compiler.driver import make_module as _compiler_make_module
from ninetoothed.compiler.fusion import make_chain


def make(
    arrangement,
    application,
    tensors,
    caller="torch",
    kernel_name=None,
    output_dir=None,
    num_warps=None,
    num_stages=None,
    max_num_configs=None,
    *,
    backend=None,
    platform=None,
    compute_arch=None,
    pipeline=None,
    pass_options=None,
    **backend_options,
):
    """Compile using SSA while preserving the legacy positional parameters."""
    return _compiler_make(
        arrangement,
        application,
        tensors,
        backend=backend,
        platform=platform,
        compute_arch=compute_arch,
        caller=caller,
        kernel_name=kernel_name,
        output_dir=output_dir,
        num_warps=num_warps,
        num_stages=num_stages,
        max_num_configs=max_num_configs,
        pipeline=pipeline,
        pass_options=pass_options,
        **backend_options,
    )


def make_module(
    items,
    *,
    module_name="ninetoothed_module",
    output_dir=None,
    dry_run=False,
    backend=None,
    platform=None,
    compute_arch=None,
    caller="torch",
    **backend_options,
):
    """把多个算子编进同一个库（共享固定支架）。

    ``items`` 每项为 ``(arrangement, application, tensors[, kernel_name])``。

    实测收益（8 个昇腾算子）：产物 47 166 → 24 678 字节（**-47.7%**），
    编译次数从 N 次降到 1 次。

    ``dry_run=True`` 时只返回打包预览（源码 + 统计），**不调用目标编译器**，
    因此不需要任何 SDK，适合在 CI 里审计体积收益。
    """
    return _compiler_make_module(
        items,
        module_name=module_name,
        output_dir=output_dir,
        dry_run=dry_run,
        backend=backend,
        platform=platform,
        compute_arch=compute_arch,
        caller=caller,
        **backend_options,
    )


__all__ = ["make", "make_chain", "make_module"]
