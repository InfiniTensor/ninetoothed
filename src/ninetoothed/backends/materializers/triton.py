"""Triton artifact materialization."""

import ast
import ctypes
import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from dataclasses import dataclass, replace
from pathlib import Path

from ninetoothed.backends.core import BuiltArtifact, Target
from ninetoothed.backends.emitters.expressions import replace_symbols
from ninetoothed.backends.materializers.base import Materializer
from ninetoothed.backends.toolchain import find_nvcc
from ninetoothed.compiler.cache import (
    TRITON_CACHE_DIR,
    artifact_directory,
    atomic_write_bytes,
    cache_lock,
    compilation_cache_key,
    read_manifest,
    write_manifest,
    write_source,
)
from ninetoothed.compiler.layout_runtime import (
    build_layout_transfer_validator,
    memory_spans_overlap,
    tensor_memory_span,
)
from ninetoothed.dtype import normalize_dtype
from ninetoothed.targets import runtime_device_types

_TRITON_AOT_LAUNCHER_SCHEMA = 2
_MAX_EXACT_DOT_LAYOUTS = 8
_TRITON_MODULE_PATTERN = re.compile(
    r"^CUmodule ([A-Za-z_][A-Za-z0-9_]*)_mod = NULL;$", re.MULTILINE
)
_TRITON_FUNCTION_PATTERN = re.compile(
    r"^CUfunction ([A-Za-z_][A-Za-z0-9_]*)_func = NULL;$", re.MULTILINE
)
_TRITON_LOADER_PATTERN = re.compile(
    r"^void load_([A-Za-z_][A-Za-z0-9_]*)\(\) \{$", re.MULTILINE
)


class TritonMaterializer(Materializer):
    target = Target.TRITON

    def jit_materialize(self, compilation, *, output_dir=None):
        del output_dir

        return _materialize(compilation)

    def aot_build(self, compilation, *, output_dir: str | Path):
        return _aot_materialize(compilation, output_dir=output_dir)

    def load_built_artifact(self, built: BuiltArtifact):
        if built.binary_path is None and built.abi.get("named_layout") is not None:
            from ninetoothed.compiler.runtime import (
                _launch_abi_from_dict,
                _runtime_specs,
                _runtime_wrapper,
                _verified_runtime_launch,
                import_python_module,
            )

            source = write_source(
                built.source.kernel_name,
                built.source.primary_source,
                "triton.py",
                cache_key=built.cache_key,
            )
            module = import_python_module(source)

            return _verified_runtime_launch(
                _runtime_wrapper(
                    getattr(module, built.source.entrypoint),
                    _launch_abi_from_dict(built.abi),
                    specs=_runtime_specs(built.source),
                )
            )

        if built.binary_path is None:
            raise ValueError("Triton built artifact does not contain an AOT binary.")

        from ninetoothed.compiler.runtime import (
            _launch_abi_from_dict,
            _runtime_specs,
        )

        _, function, enter, leave = _load_aot_exports(
            built.binary_path,
            built.source.kernel_name,
        )
        specs = _runtime_specs(built.source)

        abi = _launch_abi_from_dict(built.abi)

        return _aot_wrapper(
            function,
            enter,
            leave,
            abi,
            specs,
            validate_bindings=build_layout_transfer_validator(
                built.source.metadata,
                abi,
            ),
        )


def _ensure_c_compiler() -> None:
    if os.environ.get("CC"):
        return

    candidates = (
        shutil.which("cc"),
        shutil.which("gcc"),
        "/usr/bin/cc",
        "/usr/bin/gcc",
    )

    for candidate in candidates:
        if candidate is not None and Path(candidate).is_file():
            os.environ["CC"] = candidate

            return


def _jit_matrix_layout(compilation):
    """Specialize tiled matrix products on exact JIT-bound shapes and strides."""
    artifact = compilation.artifact
    kernel = compilation.kernel

    if not artifact.metadata.get("program_mode", {}).get("block") or any(
        spec.jagged_dim is not None for spec in kernel.tensors
    ):
        return compilation

    # Higher-rank index expressions benefit from folding, but specializing
    # every layout for every tuning candidate multiplies compilation work.
    if len(compilation.launch_plan.tuning_candidates) > 1 and any(
        int(spec.attrs.get("source_ndim", spec.ndim)) > 2 for spec in kernel.tensors
    ):
        return compilation

    params = frozenset(
        binding.name
        for binding in compilation.launch_abi.kernel_args
        if binding.kind in {"shape", "stride"}
    ).intersection(kernel.metadata.get("runtime_shape_params", ()))

    if not params:
        return compilation

    # Inspect and change only the emitted signature. Re-emitting the frontend
    # SSA here would drop backend passes such as singleton-dot decomposition.
    source = artifact.primary_source
    name = f"{artifact.kernel_name}_kernel"
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )

    if not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr == "dot"
        for node in ast.walk(function)
    ):
        return compilation

    lines = source.splitlines(keepends=True)

    for arg in reversed(function.args.args):
        if arg.arg in params and arg.annotation is None:
            lineno = arg.end_lineno - 1
            line = lines[lineno].encode("utf-8")
            end = arg.end_col_offset
            lines[lineno] = (line[:end] + b": tl.constexpr" + line[end:]).decode(
                "utf-8"
            )

    # The canonical dynamic AOT source is untouched; JIT keys include the new
    # source bytes and keep these autotuning results separate.
    artifact = replace(
        artifact,
        sources=dict(artifact.sources) | {artifact.primary_source_name: "".join(lines)},
    )

    return replace(compilation, artifact=artifact)


def _materialize(compilation):
    from ninetoothed.compiler.runtime import (
        _binding_value,
        _empty_launch,
        _public_values,
    )

    _ensure_c_compiler()
    # Reloadable named artifacts must work from their source alone, without
    # the in-memory admission state below.
    exact = (
        compilation
        if compilation.launch_abi.named_layout is not None
        else _jit_matrix_layout(compilation)
    )
    handle = _materialize_jit_source(exact)

    if exact is compilation:
        return handle

    abi = compilation.launch_abi
    bindings = tuple(
        binding
        for binding in abi.kernel_args
        if binding.kind in {"shape", "stride"}
        and binding.name in compilation.kernel.metadata["runtime_shape_params"]
    )
    devices = runtime_device_types(compilation)
    primary = handle._launch
    layouts = set()
    lock = threading.Lock()
    dynamic = None

    def launch(*args, **kwargs):
        nonlocal dynamic
        public = _public_values(
            abi, args, kwargs, specs=compilation.kernel.tensors, device_types=devices
        )

        if _empty_launch(abi, public):
            return primary(*args, **kwargs)

        layout = tuple(_binding_value(binding, public) for binding in bindings)

        with lock:
            # Never evict: replacing an admission would create another permanent
            # Triton binary. Both sources retain independent tuning namespaces.
            if len(layouts) < _MAX_EXACT_DOT_LAYOUTS:
                layouts.add(layout)

            use_exact = layout in layouts

            if not use_exact and dynamic is None:
                dynamic = _materialize_jit_source(compilation)

        if use_exact:
            return primary(*args, **kwargs)

        result = dynamic(*args, **kwargs)
        handle._selected_tuning_candidate = dynamic._selected_tuning_candidate

        return result

    handle._launch = launch

    return handle


def _materialize_jit_source(compilation):
    from ninetoothed.compiler.runtime import (
        Handle,
        _runtime_wrapper,
        _verified_runtime_launch,
        import_python_module,
    )

    artifact = compilation.artifact
    cache_key = compilation_cache_key(compilation)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        "triton.py",
        cache_key=cache_key,
    )
    TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(TRITON_CACHE_DIR))
    module = import_python_module(source)
    launch = getattr(module, artifact.entrypoint)
    kernel = getattr(module, f"{artifact.kernel_name}_kernel", None)
    candidates = tuple(compilation.launch_plan.tuning_candidates)
    validate_bindings = _runtime_binding_validator(compilation)
    candidate_launches = tuple(
        _candidate_launch(compilation, launch, kernel, candidate, validate_bindings)
        for candidate in candidates
    )
    tuner = None

    if len(candidate_launches) > 1:
        from ninetoothed.auto_tuner import AutoTuner

        class TritonAutoTuner(AutoTuner):
            @staticmethod
            def _make_arg_key(args, kwargs):
                return _triton_specialization_key(compilation, args, kwargs)

        tuner = TritonAutoTuner(
            candidate_launches,
            tuple((cache_key, candidate["id"]) for candidate in candidates),
            cache_namespace=f"jit_{cache_key}",
            validator=_runtime_validator(compilation, validate_bindings),
        )
        wrapped = tuner
    elif candidate_launches:
        wrapped = _verified_runtime_launch(candidate_launches[0])
    else:
        wrapped = _verified_runtime_launch(
            _runtime_wrapper(
                launch,
                compilation.launch_abi,
                specs=compilation.kernel.tensors,
                device_types=runtime_device_types(compilation),
                prepare_invocation=_triton_prepare_invocation(launch, kernel),
                validate_bindings=validate_bindings,
            )
        )

    handle = Handle(compilation, kernel, wrapped, source)
    handle._tuner = tuner
    handle._selected_tuning_candidate = candidates[0] if len(candidates) == 1 else None

    if tuner is not None:
        by_launch = dict(zip(candidate_launches, candidates))
        handle._launch = _tuned_runtime_launch(
            tuner,
            by_launch,
            handle,
            compilation,
            validate_bindings,
            select_for_layout=_single_warp_row_selector(
                compilation, by_launch, validate_bindings
            ),
        )

    if _requires_checked_row_vector(artifact):
        handle._launch = _scalar_fallback_launch(compilation, handle._launch)

    return handle


def _single_warp_row_selector(compilation, candidates, validate_bindings):
    from ninetoothed.backends.triton import (
        CUDA_WARP_SIZE,
        default_cuda_row_vector_extent,
    )

    extent = default_cuda_row_vector_extent(
        compilation.artifact.metadata, compilation.request.num_warps
    )

    if extent is None or extent.isdecimal():
        return None

    # Keep tuning whenever the candidates would differ in more than warp count.
    # In particular, a meta binding can change the extent itself.
    if (
        any(c.get("meta_parameters") for c in candidates.values())
        or len({c["num_stages"] for c in candidates.values()}) != 1
    ):
        return None

    single_warp = next(
        (launch for launch, c in candidates.items() if c["num_warps"] == 1), None
    )

    if single_warp is None:
        return None

    def select(public):
        if 0 < validate_bindings(public) <= CUDA_WARP_SIZE:
            return single_warp
        return None

    return select


def _candidate_launch(compilation, launch, kernel, candidate, validate_bindings):
    from ninetoothed.compiler.runtime import _runtime_wrapper

    bindings = {binding.name: binding for binding in compilation.launch_abi.kernel_args}
    meta_values = {
        str(bindings[name].source): value
        for name, value in dict(candidate.get("meta_parameters", {})).items()
    }
    private_meta = {
        f"_ninetoothed_{name.lower()}": value
        for name, value in dict(candidate.get("private_meta_parameters", {})).items()
    }
    function = functools.partial(
        launch,
        **private_meta,
        _ninetoothed_num_warps=int(candidate["num_warps"]),
        _ninetoothed_num_stages=int(candidate["num_stages"]),
    )

    return _runtime_wrapper(
        function,
        compilation.launch_abi,
        specs=compilation.kernel.tensors,
        device_types=runtime_device_types(compilation),
        binding_overrides=meta_values,
        prepare_invocation=_triton_prepare_invocation(function, kernel),
        validate_bindings=validate_bindings,
    )


def _bind_compiled_triton_launcher(compiled, grid):
    from triton import knobs
    from triton.backends.nvidia.driver import CudaLauncher

    launcher = compiled.run
    dims = (grid + (1, 1, 1))[:3]

    if (
        type(launcher) is CudaLauncher
        and not launcher.global_scratch_size
        and not launcher.profile_scratch_size
    ):
        launch = launcher.launch
        prefix = (launcher.launch_cooperative_grid, launcher.launch_pdl, None, None)
    else:
        launch = launcher
        prefix = ()

    def run(*args, stream):
        metadata = compiled.launch_metadata(grid, stream, *args)
        launch(
            *dims,
            stream,
            compiled.function,
            *prefix,
            compiled.packed_metadata,
            metadata,
            knobs.runtime.launch_enter_hook,
            knobs.runtime.launch_exit_hook,
            *args,
        )

    return run


def _cached_triton_runner(kernel, grid, kwargs):
    """Replay a concrete Triton 3.5.1 CUDA specialization on its current stream."""
    from triton import knobs
    from triton.runtime import driver
    from triton.runtime.jit import compute_cache_key

    cuda = driver.active
    knobs = knobs.runtime
    bind_launcher = functools.lru_cache(maxsize=8)(
        lambda compiled: _bind_compiled_triton_launcher(compiled, grid)
    )

    def run_jit(args):
        return kernel.run(*args, grid=grid, warmup=False, **kwargs)

    def run(*args):
        if (
            driver.active is not cuda
            or kernel.pre_run_hooks
            or kernel.debug
            or knobs.debug
        ):
            return run_jit(args)

        # Only Triton's current per-device cache can authorize a replay.
        # Cache the binding of a launcher, never the selection of a binary.
        device = cuda.get_current_device()
        stream = cuda.get_current_stream(device)
        cache, keys, _, _, binder = kernel.device_caches[device]
        bound, specialization, options = binder(
            *args,
            **(kwargs | {"debug": kwargs.get("debug", kernel.debug) or knobs.debug}),
        )
        compiled = cache.get(compute_cache_key(keys, specialization, options))

        if compiled is None or hasattr(compiled, "result"):
            return run_jit(args)

        for (name, _), (value, namespace) in kernel.used_global_vals.items():
            if namespace.get(name, _MISSING_TRITON_GLOBAL) != value:
                return run_jit(args)
        return bind_launcher(compiled)(*bound.values(), stream=stream)

    return run


_MISSING_TRITON_GLOBAL = object()


def _prepare_cached_triton_runner(kernel, grid, args, kwargs, tensor_indices):
    # Only Triton 3.5.1 CUDA uses the specialization and compiled-runner
    # contracts below; other backends/releases use their ordinary JIT binder.
    triton = sys.modules.get("triton")
    torch = sys.modules.get("torch")

    if (
        triton is None
        or triton.__version__ != "3.5.1"
        or torch is None
        or not isinstance(grid, tuple)
        or kwargs.get("debug")
        or not tensor_indices
    ):
        return None

    from triton.backends.nvidia.driver import CudaDriver
    from triton.runtime import driver
    from triton.runtime.jit import JITFunction

    if type(kernel) is not JITFunction or type(driver.active) is not CudaDriver:
        return None

    for index in tensor_indices:
        value = args[index]

        if type(value) is not torch.Tensor or kernel.params[index].is_constexpr:
            return None
    return _cached_triton_runner(kernel, grid, kwargs)


def _triton_prepare_invocation(function, kernel):
    from ninetoothed.compiler.runtime import _is_cacheable_runtime_literal

    if kernel is None:
        return None

    target = getattr(function, "func", function)

    if not isinstance(target, types.FunctionType):
        return None

    kernel_names = tuple(
        name
        for name in target.__code__.co_names
        if target.__globals__.get(name) is kernel
    )

    if len(kernel_names) != 1:
        return None

    kernel_name = kernel_names[0]
    partial_args = getattr(function, "args", ())
    partial_keywords = getattr(function, "keywords", None) or {}

    @dataclass(frozen=True)
    class ValueRef:
        index: int

        def resolve(self, values, _args, _kwargs):
            return values[self.index]

    @dataclass(frozen=True)
    class CallRef:
        kind: str
        key: object

        def resolve(self, _values, args, kwargs):
            return args[self.key] if self.kind == "positional" else kwargs[self.key]

    @dataclass(frozen=True)
    class Literal:
        value: object

        def resolve(self, _values, _args, _kwargs):
            return self.value

    @dataclass(frozen=True)
    class BoundCall:
        function: object
        args: tuple
        kwargs: tuple

        def invoke(self, values, args, kwargs):
            self.function(
                *(value.resolve(values, args, kwargs) for value in self.args),
                **{
                    name: value.resolve(values, args, kwargs)
                    for name, value in self.kwargs
                },
            )

    @dataclass(frozen=True)
    class InvocationPlan:
        call: object
        requires_values: bool

        @property
        def reusable_by_layout(self):
            return not self.requires_values

        def __call__(self, values, args, kwargs):
            if self.requires_values:
                self.call.invoke(values, args, kwargs)
            else:
                self.call(args, kwargs)

    def plan_value(value, values, static_values, call_sources):
        for index, candidate in enumerate(values):
            if value is candidate:
                if call_sources is not None and call_sources[index] is not None:
                    return CallRef(*call_sources[index])

                return (
                    Literal(static_values[index])
                    if static_values is not None
                    else ValueRef(index)
                )

        if hasattr(value, "data_ptr") or (
            hasattr(value, "shape") and hasattr(value, "dtype")
        ):
            return None

        if _is_cacheable_runtime_literal(value):
            return Literal(value)

        return None

    def build_direct_invocation(function, args, kwargs):
        namespace = {"_function": function}
        expressions = []

        def expression(value):
            if isinstance(value, CallRef):
                container = "_args" if value.kind == "positional" else "_kwargs"

                return f"{container}[{value.key!r}]"

            name = f"_value_{len(namespace)}"
            namespace[name] = value.value

            return name

        expressions.extend(expression(value) for value in args)
        expressions.extend(f"{name}={expression(value)}" for name, value in kwargs)
        source = (
            "def invoke(_args, _kwargs):\n    _function(" + ", ".join(expressions) + ")"
        )
        code = _INVOCATION_CODE.get(source)

        if code is None:
            if len(_INVOCATION_CODE) >= 1024:
                _INVOCATION_CODE.clear()

            code = _INVOCATION_CODE[source] = compile(
                source, "<ninetoothed-triton-invocation>", "exec"
            )

        exec(code, namespace)

        return namespace["invoke"]

    def prepare(values, static_values=None, call_sources=None):
        calls = []

        class KernelProxy:
            def __getitem__(self, grid):
                bound_kernel = kernel[grid]

                def capture(*args, **kwargs):
                    calls.append((grid, bound_kernel, args, kwargs))

                return capture

        globals_copy = dict(target.__globals__)
        globals_copy[kernel_name] = KernelProxy()
        dry_launch = types.FunctionType(
            target.__code__,
            globals_copy,
            target.__name__,
            target.__defaults__,
            target.__closure__,
        )
        dry_launch.__kwdefaults__ = target.__kwdefaults__
        functools.partial(
            dry_launch,
            *partial_args,
            **partial_keywords,
        )(*values)

        if len(calls) != 1:
            return None

        grid, bound_kernel, args, kwargs = calls[0]
        planned_args = tuple(
            plan_value(value, values, static_values, call_sources) for value in args
        )
        planned_kwargs = tuple(
            (
                name,
                plan_value(value, values, static_values, call_sources),
            )
            for name, value in kwargs.items()
        )

        if any(value is None for value in planned_args) or any(
            value is None for _name, value in planned_kwargs
        ):
            return None

        planned_call = BoundCall(bound_kernel, planned_args, planned_kwargs)

        requires_values = any(
            isinstance(value, ValueRef) for value in planned_args
        ) or any(isinstance(value, ValueRef) for _name, value in planned_kwargs)

        if requires_values:
            return InvocationPlan(planned_call, True)

        cached_runner = None

        if all(isinstance(value, Literal) for _, value in planned_kwargs):
            cached_runner = _prepare_cached_triton_runner(
                kernel,
                grid,
                args,
                kwargs,
                tuple(
                    index
                    for index, value in enumerate(planned_args)
                    if isinstance(value, CallRef)
                ),
            )

        direct_call = build_direct_invocation(
            cached_runner if cached_runner is not None else bound_kernel,
            planned_args,
            () if cached_runner is not None else planned_kwargs,
        )

        return InvocationPlan(direct_call, False)

    return prepare


def _runtime_alias_signature(abi, public):
    from ninetoothed.compiler.runtime import _binding_value

    output_names = set(abi.outputs)
    physical_tensors = {}
    aliases = []

    for binding in abi.kernel_args:
        if binding.source not in public or binding.kind not in {
            "tensor",
            "scalar",
            "constexpr",
            "jagged_values",
            "jagged_offsets",
        }:
            continue

        value = _binding_value(binding, public)

        if binding.kind in {"scalar", "constexpr"} and not all(
            hasattr(value, attribute) for attribute in ("data_ptr", "shape", "stride")
        ):
            continue

        identity = (binding.source, binding.kind)
        access = binding.access or (
            "read"
            if binding.kind in {"scalar", "constexpr", "jagged_offsets"}
            else "read_write"
            if binding.source in output_names
            else "read"
        )
        previous = physical_tensors.get(identity)

        if previous is not None and previous[2] != access:
            access = "read_write"

        physical_tensors[identity] = (
            *identity,
            access,
            value,
            tensor_memory_span(value),
        )

    writers = tuple(
        tensor
        for tensor in physical_tensors.values()
        if tensor[2] in {"write", "read_write"}
    )
    readers = tuple(
        tensor
        for tensor in physical_tensors.values()
        if tensor[2] in {"read", "read_write"}
    )

    for writer_name, writer_kind, _access, writer, writer_span in writers:
        for reader_name, reader_kind, _access, reader, reader_span in readers:
            overlaps = writer is reader

            if not overlaps:
                overlaps = memory_spans_overlap(writer_span, reader_span)

            if overlaps:
                aliases.append((writer_name, writer_kind, reader_name, reader_kind))

    return tuple(aliases)


def _tuned_runtime_launch(
    tuner,
    candidates_by_launch,
    handle,
    compilation,
    validate_bindings=None,
    *,
    select_for_layout=None,
):
    from ninetoothed.compiler.runtime import (
        _arm_prepared_runtime_launch,
        _empty_launch,
        _first_output,
        _layout_replay_guard,
        _public_values,
        _remember_verified_runtime_call,
        _reusable_layout_launch,
        _runtime_call_identity,
        _runtime_layout_key,
    )

    lock = threading.RLock()
    active_identity = None
    active = None
    prepared_calls = {}
    # Prepared launches are evicted as soon as an argument tensor dies, which
    # happens on every call when the caller allocates its output or passes a
    # temporary view.  Keep the tuning selection itself independently so that
    # such calls prepare once instead of re-entering the tuner and preparing
    # a second time.
    selections = {}
    layouts = {}
    active_layout = None

    def remember_layout(layout, selected, prepared, args, kwargs):
        nonlocal active_layout

        if layout is None:
            return

        reusable = _reusable_layout_launch(prepared)

        if reusable is None:
            return

        guard = _layout_replay_guard(layout, args, kwargs)

        with lock:
            _remember_verified_runtime_call(layouts, layout, (selected, reusable))

            if guard is not None:
                active_layout = (guard, selected, reusable)

    def evict(identity, token):
        nonlocal active, active_identity

        with lock:
            cached = prepared_calls.get(identity)

            if cached is not None and cached[2].cache_token is token:
                prepared_calls.pop(identity, None)

            if active is not None and active[2].cache_token is token:
                active = None
                active_identity = None

    def activate(identity, entry):
        nonlocal active, active_identity
        active_identity = identity
        active = entry
        record(entry[1])

    def record(selected):
        handle._selected_tuning_candidate = candidates_by_launch[selected]

    def select(selection_key, selected):
        with lock:
            _remember_verified_runtime_call(selections, selection_key, selected)

    def remember(identity, selection_key, selected, prepared):
        token = object()

        def collected(_reference):
            evict(identity, token)

        prepared = _arm_prepared_runtime_launch(prepared, collected, token)

        if prepared is None:
            return None

        entry = (selection_key, selected, prepared)

        with lock:
            _remember_verified_runtime_call(prepared_calls, identity, entry)
            activate(identity, entry)

        return prepared

    def remember_best_effort(identity, selection_key, selected, prepared):
        try:
            return remember(identity, selection_key, selected, prepared)
        except TypeError:
            return None

    def launch(*args, **kwargs):
        recent = active_layout

        if recent is not None and recent[0](args, kwargs):
            record(recent[1])

            return recent[2].invoker(recent[2], args, kwargs)

        with lock:
            active_snapshot = active
            active_identity_snapshot = active_identity

        identity = _runtime_call_identity(args, kwargs)

        if (
            active_snapshot is not None
            and identity == active_identity_snapshot
            and active_snapshot[2].matches(
                args,
                kwargs,
                identity_verified=True,
            )
        ):
            return active_snapshot[1]._ninetoothed_invoke_prepared(
                active_snapshot[2],
                args,
                kwargs,
            )

        with lock:
            cached = prepared_calls.pop(identity, None)

        if cached is not None and cached[2].matches(
            args,
            kwargs,
            identity_verified=True,
        ):
            with lock:
                _remember_verified_runtime_call(prepared_calls, identity, cached)
                activate(identity, cached)

            return cached[1]._ninetoothed_invoke_prepared(cached[2], args, kwargs)

        layout = _runtime_layout_key(args, kwargs)

        with lock:
            reuse = layouts.get(layout) if layout is not None else None

        if reuse is not None:
            # Same shapes, strides, dtypes, devices, scalars and aliasing as
            # an earlier call: validation and launch planning would produce
            # the same result, so replay the prepared static invocation with
            # the current tensors.
            record(reuse[0])

            return reuse[0]._ninetoothed_invoke_prepared(reuse[1], args, kwargs)

        public = _public_values(
            compilation.launch_abi,
            args,
            kwargs,
            specs=compilation.kernel.tensors,
            device_types=runtime_device_types(compilation),
        )

        if _empty_launch(compilation.launch_abi, public):
            if validate_bindings is not None:
                validate_bindings(public)

            return _first_output(compilation.launch_abi, public)

        key = tuner._make_arg_key(args, kwargs)
        alias_signature = _runtime_alias_signature(compilation.launch_abi, public)
        selection_key = (key, alias_signature)

        with lock:
            selected = next(
                (
                    entry[1]
                    for entry in reversed(tuple(prepared_calls.values()))
                    if entry[0] == selection_key
                ),
                None,
            )

            if selected is None and cached is not None and cached[0] == selection_key:
                selected = cached[1]

            if selected is None:
                selected = selections.get(selection_key)

        if selected is None and select_for_layout is not None:
            selected = select_for_layout(public)

            if selected is not None:
                select(selection_key, selected)

        if selected is None and alias_signature:
            selected = tuner._funcs[0]

            try:
                prepared = selected._ninetoothed_prepare(
                    args,
                    kwargs,
                    public=public,
                )
            except Exception:  # noqa: BLE001
                result = selected(*args, **kwargs)
            else:
                result = selected._ninetoothed_invoke_prepared(
                    prepared,
                    args,
                    kwargs,
                )
                remember_best_effort(
                    identity,
                    selection_key,
                    selected,
                    prepared,
                )
                remember_layout(layout, selected, prepared, args, kwargs)

            record(selected)

            return result

        if selected is None:
            result = tuner(*args, **kwargs)
            selected = tuner._best_func[key]
            select(selection_key, selected)
            record(selected)

            try:
                prepared = selected._ninetoothed_prepare(args, kwargs, public=public)
            except Exception:  # noqa: BLE001
                return result

            remember_best_effort(identity, selection_key, selected, prepared)
            remember_layout(layout, selected, prepared, args, kwargs)

            return result

        try:
            prepared = selected._ninetoothed_prepare(args, kwargs, public=public)
        except Exception:  # noqa: BLE001
            result = selected(*args, **kwargs)
            record(selected)

            return result

        result = selected._ninetoothed_invoke_prepared(
            prepared,
            args,
            kwargs,
        )
        record(selected)
        remember_best_effort(identity, selection_key, selected, prepared)
        remember_layout(layout, selected, prepared, args, kwargs)

        return result

    return launch


def _triton_specialization_key(compilation, args, kwargs):
    from ninetoothed.auto_tuner import AutoTuner

    public = dict(zip(compilation.launch_abi.public_args, args))
    public.update(kwargs)
    scalar_values = []

    for binding in compilation.launch_abi.kernel_args:
        if (
            binding.kind not in {"scalar", "constexpr", "meta"}
            or binding.source not in public
        ):
            continue

        value = public[binding.source]

        if hasattr(value, "item"):
            value = value.item()

        scalar_values.append((binding.source, type(value).__name__, repr(value)))

    base = AutoTuner._make_arg_key(args, kwargs)

    return f"{base}, specialization={tuple(scalar_values)!r}"


def _runtime_validator(compilation, validate_bindings):
    from ninetoothed.compiler.runtime import _public_values

    def validate(args, kwargs):
        public = _public_values(
            compilation.launch_abi,
            args,
            kwargs,
            specs=compilation.kernel.tensors,
            device_types=runtime_device_types(compilation),
        )

        if validate_bindings is not None:
            validate_bindings(public)

    return validate


def _runtime_binding_validator(compilation):
    validate_vector = _runtime_vector_validator(compilation)
    validate_transfer = build_layout_transfer_validator(
        getattr(compilation.artifact, "metadata", {}), compilation.launch_abi
    )

    if validate_vector is None or validate_transfer is None:
        return validate_vector or validate_transfer

    def validate(public):
        extent = validate_vector(public)
        validate_transfer(public)

        return extent

    return validate


# Compiled direct-invocation stubs keyed by their source; the source only
# names namespace slots, so the same code object serves every launch.
_INVOCATION_CODE = {}


class RowVectorExtentError(ValueError):
    """A row-vector reduction extent exceeds the backend vector limit."""


def _requires_checked_row_vector(artifact):
    schedule = getattr(artifact, "metadata", {}).get("ssa_schedule", {})
    reduction = schedule.get("reduction", {})

    return reduction.get("mode") == "row-vector" and reduction.get("shape_constraints")


def _scalar_fallback_request(compilation):
    request = compilation.request
    options = {
        name: dict(value) for name, value in (request.pass_options or {}).items()
    }
    options.setdefault("ssa.analyze_effects", {})["symbolic_store_row_vector"] = False

    return replace(request, pass_options=options)


def _scalar_fallback_launch(compilation, primary):
    """Dispatch rows too wide for a relaxed row-vector schedule to a fallback.

    Row-vector schedules accepted only because their store shapes are checked
    at launch (``shape_constraints``) replaced a scalar-fallback schedule that
    had no width limit, so keep that behavior for very wide rows by compiling
    the scalar-fallback variant on first use.
    """
    fallback = None

    def launch(*args, **kwargs):
        nonlocal fallback

        try:
            return primary(*args, **kwargs)
        except RowVectorExtentError:
            if fallback is None:
                from ninetoothed.compiler.driver import DEFAULT_COMPILER

                fallback = DEFAULT_COMPILER.materialize(
                    _scalar_fallback_request(compilation), mode="jit"
                )

            return fallback(*args, **kwargs)

    return launch


def _runtime_vector_validator(compilation):
    metadata = getattr(compilation.artifact, "metadata", {})
    limit = metadata.get("vector_numel_limit")
    schedule = metadata.get("ssa_schedule", {})
    reduction = schedule.get("reduction", {})

    if reduction.get("mode") != "row-vector":
        return None

    import sympy

    extent_expression = sympy.sympify(str(reduction["extent"]))
    program_constraints = tuple(
        (
            tuple(sympy.sympify(str(value)) for value in actual),
            tuple(sympy.sympify(str(value)) for value in expected),
        )
        for actual, expected in reduction.get("program_constraints", ())
    )
    shape_constraints = tuple(
        (
            tuple(sympy.sympify(str(value)) for value in actual),
            tuple(sympy.sympify(str(value)) for value in expected),
        )
        for actual, expected in reduction.get("shape_constraints", ())
    )
    expressions = (
        extent_expression,
        *(
            expression
            for constraint in program_constraints + shape_constraints
            for shape in constraint
            for expression in shape
        ),
    )
    bindings = {binding.name: binding for binding in compilation.launch_abi.kernel_args}

    try:
        symbols = tuple(
            (symbol, bindings[str(symbol)])
            for symbol in sorted(
                set().union(*(expression.free_symbols for expression in expressions)),
                key=str,
            )
        )
    except KeyError as exc:
        raise ValueError(
            f"Triton reduction extent references unknown symbol `{exc.args[0]}`."
        ) from exc

    from ninetoothed.compiler.runtime import _binding_value

    # Auto-tuning candidates bind different meta values (for example block
    # sizes), so remember every validated binding instead of only the last
    # one; re-running the symbolic checks on each launch dominated the host
    # time of small kernels.
    validated = {}

    def validate(public):
        bound = (_binding_value(binding, public) for _symbol, binding in symbols)
        values = tuple(
            value.item() if hasattr(value, "item") else value for value in bound
        )

        if values in validated:
            return validated[values]

        substitutions = {
            symbol: value for (symbol, _binding), value in zip(symbols, values)
        }

        def resolve(expression):
            resolved = expression.subs(substitutions)

            if resolved.free_symbols:
                names = ", ".join(sorted(map(str, resolved.free_symbols)))
                raise ValueError(f"Unresolved Triton row-vector symbols: {names}.")
            return int(resolved)

        for actual, expected in program_constraints:
            actual_total = 1
            expected_total = 1

            for expression in actual:
                actual_total *= resolve(expression)

            for expression in expected:
                expected_total *= resolve(expression)

            if actual_total != expected_total:
                raise ValueError(
                    "Triton row-vector reduction operand and output program "
                    "domains do not match; separate kernels are required."
                )

        for stored, target in shape_constraints:
            stored_dims = tuple(resolve(expression) for expression in stored)
            target_dims = tuple(resolve(expression) for expression in target)

            if stored_dims != target_dims:
                raise ValueError(
                    "Triton row-vector reduction stores a value of shape "
                    f"{stored_dims} into an output tile of shape {target_dims}; "
                    "the value and output tiles do not match."
                )

        extent = resolve(extent_expression)

        if limit is not None and extent > limit:
            block = 1 << (extent - 1).bit_length()
            raise RowVectorExtentError(
                f"Triton row-vector reduction extent {extent} requires "
                f"BLOCK={block}, exceeding the backend tensor numel limit "
                f"{limit}; hierarchical reduction is not implemented."
            )

        if len(validated) >= 64:
            validated.clear()

        validated[values] = extent

        return extent

    return validate


def _aot_materialize(compilation, *, output_dir):
    from ninetoothed.compiler.runtime import Handle, _publish_library

    if _requires_checked_row_vector(compilation.artifact):
        # A binary launcher cannot rely on the Torch JIT validation wrapper.
        from ninetoothed.compiler.driver import DEFAULT_COMPILER

        compilation = DEFAULT_COMPILER.compile(_scalar_fallback_request(compilation))

    compilation = _select_aot_candidate(compilation)
    artifact = compilation.artifact
    cache_key = compilation_cache_key(compilation)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        "triton.py",
        cache_key=cache_key,
    )
    cache_library = artifact_directory(cache_key) / f"{artifact.kernel_name}.triton.so"

    with cache_lock(cache_library):
        _ensure_aot_library(compilation, source, cache_library)

        write_manifest(
            cache_library.with_suffix(".manifest.json"),
            _triton_aot_manifest(compilation, cache_key, source, cache_library),
        )

    library_path = _publish_library(
        cache_library,
        output_dir,
        f"{artifact.kernel_name}.triton.so",
    )
    _, function, enter, leave = _load_aot_exports(
        library_path,
        artifact.kernel_name,
    )
    wrapped = _aot_wrapper(
        function,
        enter,
        leave,
        compilation.launch_abi,
        compilation.kernel.tensors,
        validate_bindings=build_layout_transfer_validator(
            getattr(artifact, "metadata", {}),
            compilation.launch_abi,
        ),
    )
    handle = Handle(compilation, function, wrapped, source, library_path)
    write_manifest(
        handle._built_artifact.manifest_path,
        _triton_aot_manifest(compilation, cache_key, source, library_path),
    )

    return handle


def _select_aot_candidate(compilation):
    launch_plan = getattr(compilation, "launch_plan", None)

    if launch_plan is None:
        return compilation

    candidates = tuple(launch_plan.tuning_candidates)

    if len(candidates) <= 1:
        return compilation

    metadata = getattr(compilation.artifact, "metadata", {})

    if not metadata.get("layout_transfer"):
        raise ValueError(
            "Triton AOT accepts one launch configuration; use build() to "
            "benchmark and package multiple explicit configurations."
        )

    return replace(
        compilation,
        launch_plan=replace(
            compilation.launch_plan,
            tuning_candidates=(candidates[0],),
        ),
    )


def _ensure_aot_library(compilation, source: Path, library: Path) -> None:
    manifest = read_manifest(library.with_suffix(".manifest.json"))
    schema = None if manifest is None else manifest.get("triton_aot_launcher_schema")

    if (
        not library.is_file()
        or schema != _TRITON_AOT_LAUNCHER_SCHEMA
        or _cpp_source_bundle(library) is None
    ):
        _compile_aot_library(compilation, source, library)


def _triton_aot_manifest(compilation, cache_key, source, library):
    from ninetoothed.compiler.runtime import _built_manifest

    return dict(_built_manifest(compilation, cache_key, source, library)) | {
        "triton_aot_launcher_schema": _TRITON_AOT_LAUNCHER_SCHEMA,
    }


def _load_aot_exports(library_path, kernel_name):
    library = ctypes.CDLL(str(library_path))
    function = getattr(library, f"{kernel_name}_kernel_default")

    try:
        enter = library.ninetoothed_triton_enter
        leave = library.ninetoothed_triton_leave
    except AttributeError as exc:
        raise RuntimeError(
            "Triton AOT artifact is missing the CUDA context guard exports; "
            "rebuild the artifact with the current NineToothed version."
        ) from exc

    function.restype = ctypes.c_int
    enter.argtypes = []
    enter.restype = ctypes.c_int
    leave.argtypes = []
    leave.restype = None

    return library, function, enter, leave


def _compile_aot_library(compilation, source: Path, library: Path) -> None:
    _ensure_c_compiler()
    artifact = compilation.artifact
    kernel_name = f"{artifact.kernel_name}_kernel"
    signature = _compile_signature(compilation)
    grid = _compile_grid(compilation)
    num_warps, num_stages = _compile_schedule(compilation)
    library.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    environment["TRITON_CACHE_DIR"] = str(TRITON_CACHE_DIR)

    with tempfile.TemporaryDirectory(dir=library.parent) as temporary_dir:
        temporary = Path(temporary_dir)
        compiled = temporary / "compiled"
        linked = temporary / "linked"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "triton.tools.compile",
                str(source),
                "--kernel-name",
                kernel_name,
                "--signature",
                signature,
                "--grid",
                grid,
                "--num-warps",
                str(num_warps),
                "--num-stages",
                str(num_stages),
                "--out-name",
                kernel_name,
                "--out-path",
                str(compiled),
            ],
            check=True,
            env=environment,
        )
        headers = tuple(temporary.glob("compiled.*.h"))
        sources = tuple(temporary.glob("compiled.*.c"))

        if not headers or not sources:
            raise RuntimeError("Triton AOT compiler did not produce C artifacts.")

        kernel_names = _triton_aot_kernel_names(sources)
        context_guard = temporary / "ninetoothed_triton_context_guard.cu"
        context_guard.write_text(
            _triton_context_guard_source(kernel_names),
            encoding="utf-8",
        )

        subprocess.run(
            [
                sys.executable,
                "-m",
                "triton.tools.link",
                *(str(path) for path in headers),
                "--out",
                str(linked),
            ],
            check=True,
            env=environment,
        )
        output = temporary / library.name
        subprocess.run(
            [
                find_nvcc(),
                "-shared",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-Xcompiler",
                "-pthread",
                "-O3",
                *(str(path) for path in sources),
                str(linked.with_suffix(".c")),
                str(context_guard),
                "-lcuda",
                "-Xlinker",
                "-z",
                "-Xlinker",
                "defs",
                "-o",
                str(output),
            ],
            check=True,
        )
        os.replace(output, library)
        _write_cpp_sources(compilation, sources, linked, context_guard, library)


def _write_cpp_sources(compilation, sources, linked, context_guard, library):
    name = compilation.artifact.kernel_name
    enter = f"{name}_triton_enter"
    leave = f"{name}_triton_leave"
    files = {
        f"{name}.triton.{path.stem}.cpp": (
            '#include <cstdlib>\n#include <cuda.h>\nextern "C" {\n'
            + path.read_text(encoding="utf-8")
            + "\n}\n"
        )
        for path in (*sources, linked.with_suffix(".c"))
    }
    guard = context_guard.read_text(encoding="utf-8")
    guard = guard.replace("ninetoothed_triton_enter", enter)
    guard = guard.replace("ninetoothed_triton_leave", leave)
    files[f"{name}.triton.launch.cpp"] = guard
    write_manifest(library.with_suffix(".sources.json"), files)


def _cpp_source_bundle(library):
    sources = read_manifest(library.with_suffix(".sources.json"))

    if not sources or not all(
        Path(name).name == name and isinstance(source, str)
        for name, source in sources.items()
    ):
        return None

    if not all(
        any(name.endswith(suffix) for name in sources)
        for suffix in (".triton.launch.cpp", ".triton.linked.cpp")
    ):
        return None
    return sources


def publish_cpp_sources(compilation, output_dir):
    """Publish standalone sources for a concrete Triton build variant."""
    from ninetoothed.backends.materializers.cpp import wrapper_source, write_header

    name = compilation.artifact.kernel_name
    library = (
        artifact_directory(compilation_cache_key(compilation)) / f"{name}.triton.so"
    )
    output_dir = Path(output_dir)
    sources = _cpp_source_bundle(library)

    if sources is None:
        raise RuntimeError("Triton AOT artifact is missing its C++ sources.")

    sources = dict(sources)
    sources[f"{name}.triton.launch.cpp"] += wrapper_source(
        compilation, f"{name}_triton_enter", f"{name}_triton_leave"
    )
    write_header(output_dir)

    for filename, source in sources.items():
        atomic_write_bytes(output_dir / filename, source.encode("utf-8"))


def _triton_aot_kernel_names(sources: tuple[Path, ...]) -> tuple[str, ...]:
    """Return low-level kernels with matching module, function, and loader symbols."""
    if not sources:
        raise ValueError("Unsupported Triton AOT source format: no C sources found.")

    kernel_names = []

    for source in sources:
        text = source.read_text(encoding="utf-8")
        modules = _TRITON_MODULE_PATTERN.findall(text)
        functions = _TRITON_FUNCTION_PATTERN.findall(text)
        loaders = _TRITON_LOADER_PATTERN.findall(text)
        module_names = set(modules)

        if (
            not modules
            or len(modules) != len(module_names)
            or len(functions) != len(set(functions))
            or len(loaders) != len(set(loaders))
            or module_names != set(functions)
            or module_names != set(loaders)
        ):
            raise ValueError(
                f"Unsupported Triton AOT source format in `{source}`: expected "
                "one matching `CUmodule`, `CUfunction`, and `load_*` symbol per "
                "low-level kernel."
            )

        kernel_names.extend(modules)

    if len(kernel_names) != len(set(kernel_names)):
        raise ValueError(
            "Unsupported Triton AOT source format: duplicate low-level kernel symbols."
        )
    return tuple(kernel_names)


def _triton_context_guard_source(kernel_names: tuple[str, ...]) -> str:
    """Generate the CUDA-context guard linked beside Triton's AOT launchers."""
    declarations = "\n".join(
        (
            f'extern "C" CUmodule {name}_mod;\n'
            f'extern "C" CUfunction {name}_func;\n'
            f'extern "C" void load_{name}(void);'
        )
        for name in kernel_names
    )
    resets_and_loads = "\n".join(
        (
            f"        {name}_mod = nullptr;\n"
            f"        {name}_func = nullptr;\n"
            f"        load_{name}();\n"
            f"        if ({name}_mod == nullptr || {name}_func == nullptr) {{\n"
            "            launch_mutex.unlock();\n"
            "            return CUDA_ERROR_INVALID_HANDLE;\n"
            "        }"
        )
        for name in kernel_names
    )
    stores = "\n".join(
        (
            f"        state.modules[{index}] = {name}_mod;\n"
            f"        state.functions[{index}] = {name}_func;"
        )
        for index, name in enumerate(kernel_names)
    )
    restores = "\n".join(
        (
            f"        {name}_mod = found->second.modules[{index}];\n"
            f"        {name}_func = found->second.functions[{index}];"
        )
        for index, name in enumerate(kernel_names)
    )

    return f"""#include <array>
#include <cuda.h>
#include <mutex>
#include <unordered_map>

{declarations}

namespace {{
struct State {{
    std::array<CUmodule, {len(kernel_names)}> modules{{}};
    std::array<CUfunction, {len(kernel_names)}> functions{{}};
}};

std::mutex launch_mutex;
std::unordered_map<CUcontext, State> context_states;
}}

extern "C" CUresult ninetoothed_triton_enter(void) {{
    launch_mutex.lock();

    CUcontext context = nullptr;
    CUresult result = cuCtxGetCurrent(&context);

    if (result != CUDA_SUCCESS) {{
        launch_mutex.unlock();
        return result;
    }}

    if (context == nullptr) {{
        launch_mutex.unlock();
        return CUDA_ERROR_INVALID_CONTEXT;
    }}

    try {{
        auto found = context_states.find(context);

        if (found == context_states.end()) {{
{resets_and_loads}

            State state{{}};
{stores}
            context_states.emplace(context, state);
        }} else {{
{restores}
        }}
    }} catch (...) {{
        launch_mutex.unlock();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }}

    return CUDA_SUCCESS;
}}

extern "C" void ninetoothed_triton_leave(void) {{
    launch_mutex.unlock();
}}
"""


def _compile_signature(compilation) -> str:
    specs = {spec.name: spec for spec in compilation.kernel.tensors}
    values = []

    for binding in compilation.launch_abi.kernel_args:
        if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
            values.append(f"*{_triton_dtype(specs[binding.source].dtype)}")
        elif binding.kind == "scalar":
            values.append(_triton_scalar_dtype(specs[binding.source].dtype))
        elif binding.kind in {"constexpr", "meta"}:
            if binding.value is None:
                raise ValueError(f"Triton AOT requires a value for `{binding.name}`.")

            values.append(str(binding.value))
        else:
            values.append("i64")

    private_meta = _private_meta_values(compilation)
    values.extend(
        str(private_meta[name])
        for name in dict(compilation.artifact.metadata.get("layout_transfer", {})).get(
            "private_meta_parameters", ()
        )
    )
    values.append(str(_compile_block(compilation)))

    return ",".join(values)


def _triton_dtype(dtype) -> str:
    name = normalize_dtype(str(dtype))
    aliases = {
        "float16": "fp16",
        "bfloat16": "bf16",
        "float32": "fp32",
        "float64": "fp64",
        "bool": "i1",
    }

    if name in aliases:
        return aliases[name]

    if name.startswith(("int", "uint")):
        prefix = "i" if name.startswith("int") else "u"

        return prefix + "".join(character for character in name if character.isdigit())

    raise TypeError(f"Unsupported Triton AOT dtype: {dtype!r}.")


def _triton_scalar_dtype(dtype) -> str:
    name = normalize_dtype(str(dtype))

    if name in {
        "float16",
        "bfloat16",
        "float32",
        "float64",
    }:
        return "fp64"
    return _triton_dtype(dtype)


def _compile_block(compilation) -> int:
    mode = dict(compilation.artifact.metadata.get("program_mode", {}))
    reduction = dict(
        compilation.artifact.metadata.get("ssa_schedule", {}).get("reduction", {})
    )

    if mode.get("block") or mode.get("scalar"):
        return 1

    if mode.get("vector"):
        total = (
            _constant_reduction_extent(compilation, reduction)
            if reduction.get("mode") == "row-vector"
            else _constant_grid_total(compilation)
        )
        block = 1 << max(0, (total - 1).bit_length())
        limit = compilation.artifact.metadata.get("vector_numel_limit")

        if limit is not None and block > limit:
            raise ValueError(
                f"Triton row-vector reduction extent {total} requires "
                f"BLOCK={block}, exceeding the backend tensor numel limit "
                f"{limit}; hierarchical reduction is not implemented."
            )
        return block
    return 256


def _constant_reduction_extent(compilation, reduction) -> int:
    expression = replace_symbols(
        str(reduction["extent"]),
        {
            binding.name: str(binding.value)
            for binding in compilation.launch_abi.kernel_args
            if binding.kind in {"meta", "constexpr"} and binding.value is not None
        },
    )

    try:
        import sympy

        value = sympy.sympify(expression)

        if value.free_symbols:
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Triton AOT row-vector reductions require a statically "
            "specialized reduction extent."
        ) from exc


def _constant_grid_total(compilation) -> int:
    expression = _specialized_grid_total(compilation)

    try:
        import sympy

        value = sympy.sympify(expression)

        if value.free_symbols:
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Triton AOT vector programs require a statically specialized domain."
        ) from exc


def _compile_grid(compilation) -> str:
    total = _specialized_grid_total(compilation).replace("//", "/")
    mode = dict(compilation.artifact.metadata.get("program_mode", {}))

    if not any(mode.get(name) for name in ("block", "scalar", "vector")):
        block = _compile_block(compilation)
        total = f"((({total}) + {block - 1}) / {block})"
    return f"{total},1,1"


def _specialized_grid_total(compilation) -> str:
    expression = compilation.launch_plan.grid[0].render()
    replacements = {
        binding.name: str(binding.value)
        for binding in compilation.launch_abi.kernel_args
        if binding.kind in {"meta", "constexpr"} and binding.value is not None
    }
    replacements.update(
        {
            f"_ninetoothed_{name.lower()}": str(value)
            for name, value in _private_meta_values(compilation).items()
        }
    )

    return replace_symbols(expression, replacements)


def _private_meta_values(compilation) -> dict[str, int]:
    candidates = tuple(compilation.launch_plan.tuning_candidates)

    if not candidates:
        return {}

    return {
        str(name): int(value)
        for name, value in dict(
            candidates[0].get("private_meta_parameters", {})
        ).items()
    }


def _compile_schedule(compilation) -> tuple[int, int]:
    schedule = dict(compilation.artifact.metadata.get("ssa_schedule", {}))
    candidates = tuple(compilation.launch_plan.tuning_candidates)
    selected = dict(candidates[0]) if candidates else {}
    warps = (
        compilation.request.num_warps
        or selected.get("num_warps")
        or schedule.get("num_warps")
        or 4
    )
    stages = (
        compilation.request.num_stages
        or selected.get("num_stages")
        or schedule.get("num_stages")
        or 3
    )

    if isinstance(warps, tuple):
        warps = warps[0]

    if isinstance(stages, tuple):
        stages = stages[0]
    return int(warps), int(stages)


def _aot_wrapper(
    function,
    enter,
    leave,
    abi,
    tensor_specs,
    *,
    validate_bindings=None,
):
    from ninetoothed.compiler.runtime import (
        KernelLaunchError,
        _bound_values,
        _empty_launch,
        _first_output,
        _public_values,
    )

    specs = {spec.name: spec for spec in tensor_specs}
    runtime_bindings = tuple(
        binding
        for binding in abi.kernel_args
        if binding.kind not in {"constexpr", "meta"}
    )
    function.argtypes = [
        ctypes.c_void_p,
        *(_triton_aot_ctype(binding, specs) for binding in runtime_bindings),
    ]

    def launch(*args, **kwargs):
        import torch

        public = _public_values(abi, args, kwargs, specs=tensor_specs)
        _validate_aot_constants(abi, public)

        if validate_bindings is not None:
            validate_bindings(public)

        if _empty_launch(abi, public):
            return _first_output(abi, public)

        runtime_abi = replace(
            abi,
            kernel_args=runtime_bindings,
        )
        values, keepalive = _bound_values(
            runtime_abi,
            public,
            scalar_mode="cuda",
            specs=specs,
            cuda_scalar=_triton_aot_scalar,
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        enter_result = enter()

        if enter_result != 0:
            raise KernelLaunchError(enter_result)

        try:
            result = function(stream, *values)
        finally:
            leave()

        del keepalive

        if result != 0:
            raise KernelLaunchError(result)
        return _first_output(abi, public)

    return launch


def _triton_aot_scalar(value, dtype):
    name = normalize_dtype(str(dtype))

    if hasattr(value, "item"):
        value = value.item()

    if name in {"float16", "bfloat16", "float32", "float64"}:
        return ctypes.c_double(float(value))

    ctype = {
        "bool": ctypes.c_int8,
        "int8": ctypes.c_int8,
        "uint8": ctypes.c_uint8,
        "int16": ctypes.c_int16,
        "uint16": ctypes.c_uint16,
        "int32": ctypes.c_int32,
        "uint32": ctypes.c_uint32,
        "int64": ctypes.c_int64,
        "uint64": ctypes.c_uint64,
    }.get(name)

    if ctype is None:
        raise TypeError(f"Unsupported Triton AOT scalar dtype: {dtype!r}.")
    return ctype(value)


def _triton_aot_ctype(binding, specs):
    if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
        return ctypes.c_void_p

    if binding.kind == "scalar":
        name = normalize_dtype(str(specs[binding.source].dtype))

        if name in {"float16", "bfloat16", "float32", "float64"}:
            return ctypes.c_double

        ctype = {
            "bool": ctypes.c_int8,
            "int8": ctypes.c_int8,
            "uint8": ctypes.c_uint8,
            "int16": ctypes.c_int16,
            "uint16": ctypes.c_uint16,
            "int32": ctypes.c_int32,
            "uint32": ctypes.c_uint32,
            "int64": ctypes.c_int64,
            "uint64": ctypes.c_uint64,
        }.get(name)

        if ctype is None:
            raise TypeError(f"Unsupported Triton AOT scalar dtype: {name!r}.")
        return ctype
    return ctypes.c_int64


def _validate_aot_constants(abi, public) -> None:
    for binding in abi.kernel_args:
        if binding.kind not in {"constexpr", "meta"} or binding.value is None:
            continue

        if binding.source not in public:
            continue

        actual = public[binding.source]

        if hasattr(actual, "item"):
            actual = actual.item()

        if actual != binding.value:
            raise ValueError(
                f"Kernel argument `{binding.source}` is specialized to "
                f"{binding.value!r}, but received {actual!r}."
            )


__all__ = ["TritonMaterializer"]
