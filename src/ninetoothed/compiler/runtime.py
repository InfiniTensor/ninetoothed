"""Materialize backend artifacts into callable runtime handles."""

import ctypes
import importlib.util
import os
import shutil
import struct
import sys
import tempfile
import weakref
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from ninetoothed.backends.core import BuiltArtifact, Target
from ninetoothed.compiler.cache import (
    atomic_write_bytes,
    compilation_cache_key,
    write_manifest,
    write_source,
)
from ninetoothed.dtype import normalize_dtype
from ninetoothed.ir import LaunchABI, LaunchBinding, ir_to_dict
from ninetoothed.ir.frozen import freeze
from ninetoothed.targets import (
    runtime_device_types,
    validate_artifact_materialization,
)


class KernelLaunchError(RuntimeError):
    """Raised when a materialized backend launcher reports an error."""

    def __init__(self, error_code):
        super().__init__(f"Kernel launch failed with error code: {error_code}.")


def overflow_terms(argument_names, tensor_ndims):
    """Return C launcher guards for shape and stride values outside int32."""
    int32_min = -(2**31)
    int32_max = 2**31 - 1

    return tuple(
        term
        for name, ndim in zip(argument_names, tensor_ndims)
        for dim in range(ndim)
        for term in (
            f"{name}.shape[{dim}] > {int32_max}ULL",
            f"{name}.strides[{dim}] > {int32_max}LL",
            f"{name}.strides[{dim}] < {int32_min}LL",
        )
    )


class Handle:
    def __init__(
        self,
        compilation,
        kernel,
        launch,
        source,
        library=None,
        *,
        cache_key=None,
        toolchain=None,
    ):
        self._compilation = compilation
        self._artifact = compilation.artifact
        self._backend = compilation.artifact.backend.value
        assert compilation.target is not None
        self._platform = compilation.target.platform.name
        self._kernel = kernel
        self._launch = launch
        self._source = str(source)
        self._library = None if library is None else str(library)
        self._ssa = compilation.kernel.ssa
        self._pass_trace = compilation.pass_trace
        self._launch_plan = compilation.launch_plan
        cache_key = cache_key or compilation_cache_key(compilation, toolchain=toolchain)
        manifest = (
            Path(self._library).with_suffix(".manifest.json")
            if self._library is not None
            else Path(self._source).with_suffix(".manifest.json")
        )
        write_manifest(
            manifest,
            _built_manifest(
                compilation,
                cache_key,
                Path(self._source),
                None if self._library is None else Path(self._library),
                toolchain=toolchain,
            ),
        )
        self._built_artifact = BuiltArtifact(
            source=compilation.artifact,
            cache_key=cache_key,
            source_path=self._source,
            binary_path=self._library,
            manifest_path=str(manifest),
            abi=compilation.artifact.metadata.get("launch_abi", {}),
        )

    def __call__(self, *args, **kwargs):
        return self._launch(*args, **kwargs)


def materialize(
    compilation,
    *,
    output_dir: str | Path | None = None,
    mode: str = "jit",
) -> Handle:
    target = compilation.artifact.backend

    if compilation.launch_abi.named_layout is not None and (
        mode != "jit"
        or compilation.request.caller != "torch"
        or target != Target.TRITON
    ):
        raise ValueError(
            "Named S1 execution requires the checked Triton Torch JIT caller."
        )

    assert compilation.target is not None
    validate_artifact_materialization(compilation.artifact, mode=mode)
    compilation.target.validate_materialization(mode)

    if target != Target.TRITON and _requires_runtime_specialization(compilation):
        return _materialize_lazy(compilation, output_dir=output_dir, mode=mode)

    from ninetoothed.backends.materializers import materializer_for

    materializer = materializer_for(target)

    if mode == "jit":
        return materializer.jit_materialize(compilation, output_dir=output_dir)

    if mode == "aot":
        if output_dir is None:
            raise ValueError("AOT materialization requires an output directory.")
        return materializer.aot_build(compilation, output_dir=output_dir)

    raise ValueError(f"Unknown materialization mode `{mode}`.")


def load_built_artifact(built: BuiltArtifact):
    """Load a materialized binary and restore its public Launch ABI callable."""
    from ninetoothed.backends.materializers import materializer_for

    named = built.abi.get("named_layout")

    if named is not None:
        if built.binary_path is not None or built.source.backend != Target.TRITON:
            raise ValueError("Named S1 reload requires a checked Triton JIT artifact.")

        if named != built.source.metadata.get("launch_abi", {}).get("named_layout"):
            raise ValueError("Named artifact ABI and source contracts differ.")

    validate_artifact_materialization(
        built.source, mode="jit" if named is not None else "aot"
    )

    return materializer_for(built.source.backend).load_built_artifact(built)


def _launch_abi_from_dict(value) -> LaunchABI:
    return LaunchABI(
        public_args=tuple(value.get("public_args", ())),
        kernel_args=tuple(
            LaunchBinding(**dict(binding)) for binding in value.get("kernel_args", ())
        ),
        outputs=tuple(value.get("outputs", ())),
        shape_params=tuple(value.get("shape_params", ())),
        symbol_constraints=tuple(value.get("symbol_constraints", ())),
        named_layout=value.get("named_layout"),
    )


def _runtime_specs(artifact):
    return tuple(
        SimpleNamespace(
            name=str(value["name"]),
            ndim=int(value.get("ndim", 0)),
            dtype=value.get("dtype"),
            attrs=dict(value.get("attrs", {})),
        )
        for value in artifact.metadata.get("tensors", ())
    )


def _requires_runtime_specialization(compilation) -> bool:
    if any(tensor.dtype is None for tensor in compilation.kernel.tensors):
        return True

    bound = dict(compilation.kernel.metadata.get("specialization_values", {}))

    return compilation.artifact.backend == Target.TILELANG and any(
        binding.name not in bound
        and binding.kind
        in {
            "shape",
            "stride",
            "meta",
            "jagged_values_numel",
            "jagged_offsets_numel",
        }
        for binding in compilation.launch_abi.kernel_args
    )


def _materialize_lazy(compilation, *, output_dir=None, mode="jit") -> Handle:
    artifact = compilation.artifact
    suffix = {
        Target.CUDA: "cu",
        Target.ASCENDC: "ascendc",
        Target.BANGC: "mlu",
        Target.TILELANG: "tilelang.py",
    }[artifact.backend]
    cache_key = compilation_cache_key(compilation)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        suffix,
        cache_key=cache_key,
    )
    specializations: dict[tuple[tuple[str, str], ...], Handle] = {}
    # A specialization depends only on static tensor metadata and literal
    # scalar values, not on tensor identity.  Caching the resolved handle by
    # that signature avoids re-running the expensive `_public_values` + dtype
    # + specialization-key computation on every launch (this dominated NPU
    # host latency, where CUDA-graph replay is unavailable).
    specialization_by_signature: dict[tuple, Handle] = {}
    handle = None
    # Repeat-invocation slot: identical argument objects with unchanged
    # tensor state dispatch straight to the resolved handle.  Dynamic
    # specialization only depends on static metadata, so this is safe as long
    # as the cheap per-call signature still matches.
    repeat = {"objects": None, "signature": None, "specialized": None}

    def update_handle(source_handle) -> None:
        if handle is not None:
            handle._artifact = source_handle._artifact
            handle._kernel = source_handle._kernel
            handle._source = source_handle._source
            handle._library = source_handle._library
            handle._ssa = source_handle._ssa
            handle._pass_trace = source_handle._pass_trace
            handle._launch_plan = source_handle._launch_plan
            handle._built_artifact = source_handle._built_artifact

    def launch(*args, **kwargs):
        nonlocal handle

        fast_signature = _fast_call_signature(args) if not kwargs else None
        repeated = repeat["specialized"] if fast_signature is not None else None

        if repeated is not None:
            if _repeat_objects_match(args, repeat["objects"]) and (
                fast_signature == repeat["signature"]
            ):
                return getattr(repeated, "_launch", repeated)(*args, **kwargs)

        # A specialization depends only on static tensor metadata and literal
        # scalar values, not on tensor identity.  Cache the resolved handle by
        # that signature so repeated launches skip the expensive
        # `_public_values` + dtype + specialization-key work on every call.
        # The signature is best-effort: unusual callables fall back to the
        # uncached path rather than changing launch behaviour.
        try:
            signature = _runtime_static_identity(args, kwargs)
        except Exception:
            signature = None
        specialized = (
            specialization_by_signature.get(signature)
            if signature is not None
            else None
        )

        if specialized is None:
            public = _public_values(
                compilation.launch_abi,
                args,
                kwargs,
                specs=compilation.kernel.tensors,
                device_types=runtime_device_types(compilation),
            )
            dtypes = _runtime_dtypes(compilation, public)
            specialization_values = _runtime_specialization_values(compilation, public)
            key = (
                *(f"dtype:{name}={value}" for name, value in sorted(dtypes.items())),
                *(
                    f"symbol:{name}={value!r}"
                    for name, value in sorted(specialization_values.items())
                ),
            )

            if key not in specializations:
                from ninetoothed.compiler import compile_kernel

                request = replace(
                    compilation.request,
                    tensor_dtypes=dict(compilation.request.tensor_dtypes or {}) | dtypes,
                    specialization_values=dict(
                        compilation.request.specialization_values or {}
                    )
                    | specialization_values,
                )
                specialized = compile_kernel(request)

                if _requires_runtime_specialization(specialized):
                    raise TypeError(
                        "Runtime specialization left unresolved types or layout parameters."
                    )

                specializations[key] = materialize(
                    specialized, output_dir=output_dir, mode=mode
                )

            specialized = specializations[key]

            if signature is not None:
                if len(specialization_by_signature) >= 64:
                    specialization_by_signature.pop(
                        next(iter(specialization_by_signature))
                    )
                specialization_by_signature[signature] = specialized
            update_handle(specialized)

        if fast_signature is not None:
            repeat["objects"] = _repeat_objects(args)
            repeat["signature"] = fast_signature
            repeat["specialized"] = specialized

        return specialized(
            *args,
            **_filter_runtime_kwargs(specialized._compilation.launch_abi, kwargs),
        )

    handle = Handle(compilation, None, launch, source)

    return handle


def _runtime_specialization_values(compilation, public) -> dict[str, Any]:
    values = {}
    dynamic_parameters = set(compilation.launch_plan.dynamic_parameters)

    for binding in compilation.launch_abi.kernel_args:
        if binding.name not in dynamic_parameters:
            continue

        value = _binding_value(binding, public)

        if hasattr(value, "item"):
            value = value.item()

        values[binding.name] = value
    return values


def _runtime_dtypes(compilation, public) -> dict[str, str]:
    result = {}

    for tensor in compilation.kernel.tensors:
        if tensor.dtype is not None or tensor.name not in public:
            continue

        value = public[tensor.name]
        dtype = getattr(value, "dtype", None)

        if dtype is not None:
            result[tensor.name] = str(dtype).split(".")[-1]
        elif isinstance(value, bool):
            result[tensor.name] = "bool"
        elif isinstance(value, int):
            result[tensor.name] = "int64"
        elif isinstance(value, float):
            result[tensor.name] = "float32"
    return result


def _is_cacheable_runtime_literal(value) -> bool:
    return (
        value is None
        or type(value) in (bool, int, float, complex, str, bytes)
        or (
            isinstance(value, tuple)
            and all(_is_cacheable_runtime_literal(item) for item in value)
        )
    )


def _runtime_literal_key(value):
    """Compare floating values by representation, including signed zero."""
    if type(value) is float:
        return struct.pack("!d", value)

    if type(value) is complex:
        return struct.pack("!dd", value.real, value.imag)

    if isinstance(value, tuple):
        return tuple((type(item), _runtime_literal_key(item)) for item in value)
    return value


@dataclass(frozen=True, kw_only=True)
class _RuntimeValueContract:
    is_tensor: bool
    identity: int
    value_type: type
    value: Any = None
    shape: tuple | None = None
    stride: tuple | None = None
    dtype: Any = None
    device: Any = None
    data_ptr: int | None = None
    storage_offset: int | None = None
    scalar_value: tuple[type, Any] | None = None
    stride_callable: bool = False
    data_ptr_callable: bool = False
    storage_offset_callable: bool = False
    tensor_state: tuple | None = None
    relaxed: bool = False

    @property
    def cacheable(self) -> bool:
        return self.is_tensor or _is_cacheable_runtime_literal(self.value)

    @classmethod
    def from_value(cls, value, *, compare_scalar_tensor=False):
        shape = getattr(value, "shape", None)

        if shape is None or not hasattr(value, "dtype"):
            return cls(
                is_tensor=False,
                identity=0,
                value_type=type(value),
                value=value,
            )

        stride = getattr(value, "stride", None)
        data_ptr = getattr(value, "data_ptr", None)
        storage_offset = getattr(value, "storage_offset", None)
        shape = tuple(shape)
        stride_callable = callable(stride)
        data_ptr_callable = callable(data_ptr)
        storage_offset_callable = callable(storage_offset)
        stride_value = tuple(stride()) if stride_callable else None
        device = getattr(value, "device", None)
        data_ptr_value = data_ptr() if data_ptr_callable else None
        storage_offset_value = storage_offset() if storage_offset_callable else None
        scalar_value = None

        if compare_scalar_tensor and not shape:
            item = value.item()
            scalar_value = (type(item), item)

        return cls(
            is_tensor=True,
            identity=id(value),
            value_type=type(value),
            shape=shape,
            stride=stride_value,
            dtype=value.dtype,
            device=device,
            data_ptr=data_ptr_value,
            storage_offset=storage_offset_value,
            scalar_value=scalar_value,
            stride_callable=stride_callable,
            data_ptr_callable=data_ptr_callable,
            storage_offset_callable=storage_offset_callable,
            tensor_state=(
                shape,
                stride_value,
                value.dtype,
                device,
                data_ptr_value,
                storage_offset_value,
            ),
        )

    def matches(self, value, *, identity_verified=False) -> bool:
        if not self.is_tensor:
            return type(value) is self.value_type and _runtime_literal_key(
                value
            ) == _runtime_literal_key(self.value)

        if not identity_verified and (
            id(value) != self.identity or type(value) is not self.value_type
        ):
            return False

        current_state = (
            getattr(value, "shape", None),
            value.stride() if self.stride_callable else None,
            getattr(value, "dtype", None),
            getattr(value, "device", None),
            value.data_ptr() if self.data_ptr_callable else None,
            value.storage_offset() if self.storage_offset_callable else None,
        )

        expected = self.tensor_state

        if self.relaxed and expected is not None:
            current_state = current_state[:4]
            expected = expected[:4]

        if current_state != expected:
            return False

        if self.scalar_value is None:
            return True

        item = value.item()

        return type(item) is self.scalar_value[0] and _runtime_literal_key(
            item
        ) == _runtime_literal_key(self.scalar_value[1])


@dataclass(frozen=True, kw_only=True)
class _VerifiedRuntimeCall:
    positional: tuple[_RuntimeValueContract, ...]
    keywords: tuple[tuple[str, _RuntimeValueContract], ...]
    two_tensor_state: tuple | None = None
    relaxed: bool = False

    def without_tensor_identity(self):
        """Drop pointer/identity terms from the two-tensor cache key.

        A static invocation plan reads tensors from the current call, so it
        does not capture their pointers.  Ignoring identity and storage
        location lets one prepared launch serve repeated calls that allocate
        a fresh output buffer each time.
        """
        def relax(contract):
            return (
                replace(contract, relaxed=True) if contract.is_tensor else contract
            )

        positional = tuple(relax(contract) for contract in self.positional)
        keywords = tuple(
            (name, relax(contract)) for name, contract in self.keywords
        )
        state = self.two_tensor_state

        if state is not None:
            indices = {3, 9, 10, 11, 17, 18}
            state = tuple(
                0 if index in indices else value
                for index, value in enumerate(state)
            )

        return replace(
            self,
            positional=positional,
            keywords=keywords,
            two_tensor_state=state,
            relaxed=True,
        )

    @property
    def cacheable(self) -> bool:
        return all(contract.cacheable for contract in self.positional) and all(
            contract.cacheable for _name, contract in self.keywords
        )

    @classmethod
    def from_call(cls, abi, args, kwargs):
        scalar_sources = {
            binding.source
            for binding in abi.kernel_args
            if binding.kind in {"scalar", "constexpr", "meta"}
        }
        positional_names = abi.public_args[: len(args)]
        positional = tuple(
            _RuntimeValueContract.from_value(
                value,
                compare_scalar_tensor=name in scalar_sources,
            )
            for name, value in zip(positional_names, args)
        )
        keywords = tuple(
            (
                name,
                _RuntimeValueContract.from_value(
                    value,
                    compare_scalar_tensor=name in scalar_sources,
                ),
            )
            for name, value in kwargs.items()
        )
        two_tensor_state = None

        if (
            len(positional) == 2
            and all(
                contract.is_tensor
                and contract.stride_callable
                and contract.data_ptr_callable
                and contract.storage_offset_callable
                and contract.scalar_value is None
                for contract in positional
            )
            and len(keywords) == 1
            and not keywords[0][1].is_tensor
        ):
            scalar = keywords[0][1]

            try:
                hash(scalar.value)
            except TypeError:
                pass
            else:
                two_tensor_state = (
                    keywords[0][0],
                    scalar.value_type,
                    _runtime_literal_key(scalar.value),
                    positional[0].identity,
                    positional[0].value_type,
                    *positional[0].tensor_state,
                    positional[1].identity,
                    positional[1].value_type,
                    *positional[1].tensor_state,
                )
        return cls(
            positional=positional,
            keywords=keywords,
            two_tensor_state=two_tensor_state,
        )

    def call_key(self, args, kwargs):
        if self.two_tensor_state is None or len(args) != 2 or len(kwargs) != 1:
            return None

        expected_name = self.keywords[0][0]

        try:
            scalar = kwargs[expected_name]
        except KeyError:
            return None

        if type(scalar) is not self.keywords[0][1].value_type:
            return None

        first, second = args

        try:
            key = (
                expected_name,
                type(scalar),
                _runtime_literal_key(scalar),
                id(first),
                type(first),
                first.shape,
                first.stride(),
                first.dtype,
                first.device,
                first.data_ptr(),
                first.storage_offset(),
                id(second),
                type(second),
                second.shape,
                second.stride(),
                second.dtype,
                second.device,
                second.data_ptr(),
                second.storage_offset(),
            )
        except (AttributeError, RuntimeError, TypeError):
            return None

        if self.relaxed:
            indices = {3, 9, 10, 11, 17, 18}
            key = tuple(0 if i in indices else value for i, value in enumerate(key))
        return key

    def matches(
        self,
        args,
        kwargs,
        *,
        identity_verified=False,
        call_key=None,
    ) -> bool:
        if len(args) != len(self.positional) or len(kwargs) != len(self.keywords):
            return False

        if self.two_tensor_state is not None:
            if call_key is None:
                call_key = self.call_key(args, kwargs)
            return call_key == self.two_tensor_state

        for contract, value in zip(self.positional, args):
            if not contract.matches(value, identity_verified=identity_verified):
                return False

        for (name, value), (expected_name, contract) in zip(
            kwargs.items(), self.keywords
        ):
            if name != expected_name or not contract.matches(
                value,
                identity_verified=identity_verified,
            ):
                return False
        return True


def _jagged_tensor_state(value):
    try:
        return (
            type(value),
            value.shape,
            value.stride(),
            value.dtype,
            value.device,
            value.data_ptr(),
            value.storage_offset(),
            getattr(value, "_version", None),
        )
    except (AttributeError, RuntimeError, TypeError):
        return None


@dataclass(frozen=True, kw_only=True)
class _JaggedOwnerContract:
    owner: weakref.ReferenceType
    values_state: tuple
    offsets_state: tuple

    @classmethod
    def from_owner(cls, owner):
        try:
            reference = weakref.ref(owner)
            values_state = _jagged_tensor_state(owner.values())
            offsets_state = _jagged_tensor_state(owner.offsets())
        except (AttributeError, RuntimeError, TypeError):
            return None

        if values_state is None or offsets_state is None:
            return None

        return cls(
            owner=reference,
            values_state=values_state,
            offsets_state=offsets_state,
        )

    def matches(self):
        owner = self.owner()

        if owner is None:
            return False

        try:
            state = (
                _jagged_tensor_state(owner.values()),
                _jagged_tensor_state(owner.offsets()),
            )
        except (AttributeError, RuntimeError, TypeError):
            return False

        return state == (self.values_state, self.offsets_state)


@dataclass(frozen=True, kw_only=True)
class _PreparedBoundValue:
    value: Any = None
    tensor: weakref.ReferenceType | None = None
    owner: weakref.ReferenceType | None = None
    binding: LaunchBinding | None = None
    flatten_tensor: bool = False

    @classmethod
    def from_value(cls, binding, value, public, *, flatten_tensors):
        if binding.kind.startswith("jagged_"):
            try:
                owner = weakref.ref(public[binding.source])
            except (KeyError, TypeError):
                return None

            return cls(
                owner=owner,
                binding=binding,
                flatten_tensor=flatten_tensors
                and binding.kind in {"jagged_values", "jagged_offsets"},
            )

        is_tensor = hasattr(value, "shape") and hasattr(value, "dtype")

        if binding.kind != "tensor":
            return cls(value=value) if _is_cacheable_runtime_literal(value) else None

        if not is_tensor:
            return None

        try:
            tensor = weakref.ref(value)
        except TypeError:
            return None

        return cls(tensor=tensor, flatten_tensor=flatten_tensors)

    def resolve(self, *, flatten_tensor=False):
        if self.binding is not None:
            owner = self.owner()

            if owner is None:
                return None, None

            value = _jagged_binding_value(self.binding, owner)
        elif self.tensor is not None:
            value = self.tensor()
        else:
            return self.value, None

        if value is None:
            return None, None

        if (
            not self.flatten_tensor
            or not flatten_tensor
            or not hasattr(value, "as_strided")
        ):
            return value, None

        is_contiguous = value.is_contiguous()

        # A contiguous buffer's extent is just its element count; a strided
        # view's extent is its elements' storage span, matching the access
        # template's strided indexing.
        if is_contiguous:
            extent = value.numel()
        elif value.numel() > 0:
            extent = 1 + sum(
                (dim - 1) * stride for dim, stride in zip(value.shape, value.stride())
            )
        else:
            extent = 0

        flattened = value.as_strided(
            (extent,),
            (1,),
            storage_offset=value.storage_offset(),
        )

        return flattened, flattened


@dataclass(frozen=True, kw_only=True)
class _RuntimeBindingPlan:
    values: tuple[_PreparedBoundValue, ...]
    jagged_owners: tuple[_JaggedOwnerContract, ...]

    @classmethod
    def from_values(cls, bindings, values, public, *, flatten_tensors):
        planned = tuple(
            _PreparedBoundValue.from_value(
                binding,
                value,
                public,
                flatten_tensors=flatten_tensors,
            )
            for binding, value in zip(bindings, values)
        )

        if any(value is None for value in planned):
            return None

        jagged_owners = []
        owner_ids = set()

        for value in planned:
            if value.owner is None:
                continue

            owner = value.owner()

            if owner is None:
                return None

            identity = id(owner)

            if identity in owner_ids:
                continue

            contract = _JaggedOwnerContract.from_owner(owner)

            if contract is None:
                return None

            owner_ids.add(identity)
            jagged_owners.append(contract)

        return cls(values=planned, jagged_owners=tuple(jagged_owners))

    @property
    def owner_refs(self):
        return tuple(
            owner
            for value in self.values
            for owner in (value.tensor, value.owner)
            if owner is not None
        )

    def static_values(self):
        values = []

        for planned in self.values:
            if planned.binding is not None:
                return None

            if planned.tensor is None:
                values.append(planned.value)
                continue

            value = planned.tensor()

            if value is None:
                return None

            values.append(None)

        return tuple(values)

    def call_sources(self, bindings, args, kwargs, public_args):
        positions = {name: index for index, name in enumerate(public_args[: len(args)])}
        sources = []

        for binding, planned in zip(bindings, self.values):
            if planned.tensor is None:
                sources.append(None)
            elif binding.source in positions:
                sources.append(("positional", positions[binding.source]))
            elif binding.source in kwargs:
                sources.append(("keyword", binding.source))
            else:
                return None

        return tuple(sources)

    def resolve(self, *, flatten_tensors=False):
        values = []
        keepalive = []

        for planned in self.values:
            value, temporary = planned.resolve(flatten_tensor=flatten_tensors)

            if (
                planned.tensor is not None or planned.owner is not None
            ) and value is None:
                return None

            values.append(value)

            if temporary is not None:
                keepalive.append(temporary)

        return tuple(values), tuple(keepalive)


@dataclass(frozen=True, kw_only=True)
class _PreparedRuntimeLaunch:
    guard: _VerifiedRuntimeCall
    binding_plan: _RuntimeBindingPlan | None
    owner_refs: tuple[weakref.ReferenceType, ...] | None
    empty: bool
    invoker: Callable[[Any, tuple, dict], Any]
    invocation_plan: Callable[[tuple, tuple, dict], Any] | None = None
    fast: Callable[[tuple, dict], Any] | None = None
    cache_token: object | None = None

    @property
    def cacheable(self) -> bool:
        return (
            self.guard.cacheable
            and self.owner_refs is not None
            and (self.empty or self.binding_plan is not None)
        )

    def matches(self, args, kwargs, *, identity_verified=False, call_key=None):
        if not self.guard.matches(
            args,
            kwargs,
            identity_verified=identity_verified,
            call_key=call_key,
        ):
            return False

        return (
            self.binding_plan is None
            or not self.binding_plan.jagged_owners
            or all(contract.matches() for contract in self.binding_plan.jagged_owners)
        )


_VERIFIED_RUNTIME_CALL_CACHE_SIZE = 8


def _runtime_call_identity(args, kwargs):
    return (len(args), *map(id, args), *map(id, kwargs.values()))


def _runtime_static_identity(args, kwargs):
    """Cache key based on static tensor metadata rather than object identity.

    Static invocation plans pass the tensors from the current call to the
    kernel, so a fresh output allocation with the same shape, strides, dtype
    and device can reuse the prepared launch.
    """

    def describe(value):
        if getattr(value, "shape", None) is not None and hasattr(value, "dtype"):
            stride = getattr(value, "stride", None)

            try:
                strides = tuple(stride()) if callable(stride) else None
            except TypeError:
                # Some tensor-like stand-ins expose `stride(dim)`.
                strides = None
            return (
                type(value),
                tuple(value.shape),
                strides,
                value.dtype,
                getattr(value, "device", None),
            )
        return (type(value), _runtime_literal_key(value))

    return (
        len(args),
        tuple(describe(value) for value in args),
        tuple((name, describe(value)) for name, value in kwargs.items()),
    )


def _fast_meta_signature(args):
    """Per-call signature that ignores tensor data pointers.

    A prepared launch whose device pointers can be rebound is reusable for any
    call with the same static tensor metadata, so freshly allocated outputs do
    not force a full re-preparation.
    """

    parts = []

    for value in args:
        shape = getattr(value, "shape", None)

        if shape is None or not hasattr(value, "dtype"):
            if not _is_cacheable_runtime_literal(value):
                return None
            parts.append((type(value), _runtime_literal_key(value)))
            continue

        stride = getattr(value, "stride", None)

        try:
            parts.append(
                (
                    type(value),
                    tuple(shape),
                    tuple(stride()) if callable(stride) else None,
                    value.dtype,
                    getattr(value, "device", None),
                )
            )
        except Exception:  # noqa: BLE001 - unknown stand-ins bypass the fast path
            return None

    return tuple(parts)


_FAST_DEBUG = bool(os.environ.get("NINETOOTHED_FAST_DEBUG"))



def _repeat_objects(args):
    """Remember call arguments without pinning the previous output allocation.

    Holding a strong reference to the last call's output forces the caching
    allocator to hand out a fresh block on every call, which costs far more
    than the launch itself.
    """

    return tuple(
        weakref.ref(value) if hasattr(value, "data_ptr") else value
        for value in args
    )


def _repeat_objects_match(args, stored):
    if stored is None or len(args) != len(stored):
        return False

    for current, previous in zip(args, stored):
        if isinstance(previous, weakref.ReferenceType):
            if previous() is not current:
                return False
        elif current is not previous:
            return False

    return True


def _repeat_fast_match(args, stored, meta):
    """Cheap check for the steady-state launch slot.

    Identity is checked first, because it also implies that the shape, strides
    and dtype are unchanged; only tensors that are *new objects* (a freshly
    allocated output, typically) need their metadata compared.
    """
    if meta is None or len(args) != len(meta):
        return False

    if stored is None or len(stored) != len(args):
        stored = ()

    for index, value in enumerate(args):
        if index < len(stored):
            previous = stored[index]

            if type(previous) is weakref.ReferenceType:
                if previous() is value:
                    continue
            elif value is previous:
                continue

        expected = meta[index]

        if type(value) is not expected[0]:
            return False

        if len(expected) == 2:
            # Non-tensor call argument: only the literal value matters.
            if _runtime_literal_key(value) != expected[1]:
                return False

            continue

        if getattr(value, "dtype", None) is not expected[3]:
            return False

        if tuple(value.shape) != expected[1]:
            return False

        stride = getattr(value, "stride", None)

        if (tuple(stride()) if stride is not None else None) != expected[2]:
            return False

        if getattr(value, "device", None) != expected[4]:
            return False

    return True



def _fast_call_signature(args):
    """Cheap per-call signature for the repeat-invocation fast path.

    Identity of the argument objects is checked separately; this captures the
    mutable tensor state that can change without replacing the object (shape,
    pointer, strides, dtype, device) plus the literal value of scalar arguments.
    """

    parts = []

    for value in args:
        pointer = getattr(value, "data_ptr", None)

        if pointer is None:
            parts.append(value)
            continue

        stride = getattr(value, "stride", None)

        try:
            parts.append(
                (
                    pointer(),
                    tuple(value.shape),
                    tuple(stride()) if callable(stride) else None,
                    value.dtype,
                    value.device,
                )
            )
        except Exception:  # noqa: BLE001 - unknown stand-ins bypass the fast path
            return None

    return tuple(parts)


def _two_tensor_call_identity(call_key):
    return (call_key[3], call_key[11], call_key[1], call_key[2])


def _remember_verified_runtime_call(prepared_calls, identity, prepared):
    prepared_calls.pop(identity, None)

    if len(prepared_calls) >= _VERIFIED_RUNTIME_CALL_CACHE_SIZE:
        prepared_calls.pop(next(iter(prepared_calls)))

    prepared_calls[identity] = prepared


def _runtime_owner_refs(args, kwargs, binding_plan=None):
    refs = []
    identities = set()

    def append(owner, reference=None):
        identity = id(owner)

        if identity in identities:
            return True

        try:
            reference = reference or weakref.ref(owner)
        except TypeError:
            return False

        identities.add(identity)
        refs.append(reference)

        return True

    for value in (*args, *kwargs.values()):
        if getattr(value, "shape", None) is None or not hasattr(value, "dtype"):
            continue

        if not append(value):
            return None

    if binding_plan is not None:
        for reference in binding_plan.owner_refs:
            owner = reference()

            if owner is None or not append(owner, reference):
                return None

    return tuple(refs)


def _arm_prepared_runtime_launch(prepared, callback, token):
    if not prepared.cacheable:
        return None

    owners = tuple(owner() for owner in prepared.owner_refs)

    if any(owner is None for owner in owners):
        return None

    return replace(
        prepared,
        owner_refs=tuple(weakref.ref(owner, callback) for owner in owners),
        cache_token=token,
    )


def _verified_runtime_launch(launch, *, on_fast_plan=None):
    active_identity = None
    active = None
    prepared_calls = {}
    repeat = {
        "objects": None,
        "prepared": None,
        "meta": None,
        "rebind": None,
        "fast": None,
    }

    def publish_fast_plan(prepared):
        if on_fast_plan is None:
            return
        plan = (
            getattr(
                getattr(getattr(prepared, "invocation_plan", None), "fast", None),
                "fast_plan",
                None,
            )
            if prepared is not None
            else None
        )
        on_fast_plan(plan)

    def evict(identity, token):
        nonlocal active, active_identity
        cached = prepared_calls.get(identity)

        if cached is not None and cached.cache_token is token:
            prepared_calls.pop(identity, None)

        if active is not None and active.cache_token is token:
            active = None
            active_identity = None
            publish_fast_plan(None)

    def activate(identity, prepared):
        nonlocal active, active_identity
        active_identity = identity
        active = prepared

    def remember(identity, prepared):
        token = object()

        def collected(_reference):
            evict(identity, token)

        prepared = _arm_prepared_runtime_launch(prepared, collected, token)

        if prepared is not None:
            _remember_verified_runtime_call(prepared_calls, identity, prepared)
            activate(identity, prepared)

        return prepared

    def remember_repeat(args, kwargs, prepared):
        if kwargs or prepared is None:
            repeat["objects"] = None
            repeat["prepared"] = None
            repeat["meta"] = None
            repeat["rebind"] = None
            repeat["fast"] = None
            publish_fast_plan(None)

            return

        if not prepared.cacheable:
            repeat["objects"] = None
            repeat["prepared"] = None
            repeat["meta"] = None
            repeat["rebind"] = None
            repeat["fast"] = None
            publish_fast_plan(None)

            return

        repeat["objects"] = _repeat_objects(args)
        repeat["prepared"] = prepared
        # Freshly allocated tensors (a new output every call) keep the same
        # static metadata but a new device address.  When the invocation plan
        # can rebind pointers, such calls reuse the prepared launch as well.
        repeat["meta"] = _fast_meta_signature(args)
        repeat["fast"] = prepared.fast if repeat["meta"] is not None else None
        repeat["rebind"] = None
        if (
            repeat["meta"] is not None
            and prepared.binding_plan is not None
            and not prepared.binding_plan.jagged_owners
            and all(contract.scalar_value is None for contract in prepared.guard.positional)
        ):
            repeat["rebind"] = getattr(prepared.invocation_plan, "rebind", None)
        publish_fast_plan(prepared if repeat["fast"] is not None else None)

    def verified(*args, **kwargs):
        prepared = repeat["prepared"]
        fast = repeat["fast"]

        if (
            fast is not None
            and not kwargs
            and _repeat_fast_match(args, repeat["objects"], repeat["meta"])
        ):
            result = fast(args, kwargs)
            publish_fast_plan(prepared)
            return result

        if _FAST_DEBUG:
            print(
                "dbg verified",
                "rebind=", repeat["rebind"] is not None,
                "prepared=", prepared is not None,
                "meta_match=",
                repeat["rebind"] is not None
                and _fast_meta_signature(args) == repeat["meta"],
                "nargs=", len(args),
            )

        if not kwargs and prepared is not None:
            if _repeat_objects_match(args, repeat["objects"]) and prepared.matches(
                args, kwargs, identity_verified=True
            ):
                return prepared.invoker(prepared, args, kwargs)

        if not kwargs and repeat["rebind"] is not None:
            # Same static metadata, new device addresses: only the pointers
            # have to be rebound before the launch.
            if _fast_meta_signature(args) == repeat["meta"]:
                return repeat["rebind"](args)

            if _FAST_DEBUG:
                print(
                    "ninetoothed: meta miss",
                    _fast_meta_signature(args),
                    repeat["meta"],
                )

        active_snapshot = active
        active_identity_snapshot = active_identity
        call_key = (
            active_snapshot.guard.call_key(args, kwargs)
            if active_snapshot is not None
            and active_snapshot.guard.two_tensor_state is not None
            else None
        )
        identity = (
            _two_tensor_call_identity(call_key)
            if call_key is not None
            else _runtime_static_identity(args, kwargs)
        )

        if (
            active_snapshot is not None
            and identity == active_identity_snapshot
            and active_snapshot.matches(
                args,
                kwargs,
                identity_verified=True,
                call_key=call_key,
            )
        ):
            result = active_snapshot.invoker(
                active_snapshot,
                args,
                kwargs,
            )
            remember_repeat(args, kwargs, active_snapshot)

            return result

        cached = prepared_calls.pop(identity, None)

        if cached is not None and cached.matches(
            args,
            kwargs,
            identity_verified=True,
            call_key=call_key,
        ):
            prepared_calls[identity] = cached
            activate(identity, cached)
            remember_repeat(args, kwargs, cached)

            return cached.invoker(cached, args, kwargs)

        prepared = launch._ninetoothed_prepare(args, kwargs)
        cached_prepared = remember(
            _two_tensor_call_identity(prepared.guard.two_tensor_state)
            if prepared.guard.two_tensor_state is not None
            else identity,
            prepared,
        )

        resolved_prepared = cached_prepared or prepared
        remember_repeat(args, kwargs, resolved_prepared)

        return resolved_prepared.invoker(
            resolved_prepared,
            args,
            kwargs,
        )

    verified._ninetoothed_prepare = launch._ninetoothed_prepare
    verified._ninetoothed_invoke_prepared = launch._ninetoothed_invoke_prepared

    return verified


def dispatch_handles(resolve):
    """Select a Handle when its call contract changes, sharing runtime guards.

    ``resolve(args, kwargs)`` returns a Handle without invoking it. Tensor
    shape, stride, dtype, device, pointer and storage offset remain checked
    on every call by the same bounded, weak-reference cache as ordinary Handles.
    """

    def prepare(args, kwargs):
        handle = resolve(args, kwargs)
        launch = handle._launch

        if not hasattr(launch, "_ninetoothed_prepare"):
            launch = _runtime_wrapper(
                handle,
                handle._compilation.launch_abi,
                low_level=False,
                specs=handle._compilation.kernel.tensors,
                device_types=runtime_device_types(handle._compilation),
            )

        return launch._ninetoothed_prepare(args, kwargs)

    return _verified_runtime_launch(
        SimpleNamespace(
            _ninetoothed_prepare=prepare,
            _ninetoothed_invoke_prepared=lambda prepared, args, kwargs: (
                prepared.invoker(prepared, args, kwargs)
            ),
        )
    )


def _runtime_wrapper(
    function,
    abi: LaunchABI,
    *,
    low_level: bool = True,
    specs=(),
    device_types=("cuda",),
    binding_overrides=None,
    prepare_invocation=None,
    validate_bindings=None,
):
    overrides = dict(binding_overrides or {})

    def prepare(args, kwargs, *, public=None):
        if public is None:
            public = _public_values(
                abi,
                args,
                kwargs,
                specs=specs,
                device_types=device_types,
            )

        bound_public = dict(public) | overrides

        if validate_bindings is not None:
            validate_bindings(bound_public)

        if _empty_launch(abi, public):
            return _PreparedRuntimeLaunch(
                guard=_VerifiedRuntimeCall.from_call(abi, args, kwargs),
                binding_plan=None,
                owner_refs=_runtime_owner_refs(args, kwargs),
                empty=True,
                invoker=invoke,
            )

        values, _keepalive = _bound_values(abi, bound_public, scalar_mode="value")
        bindings = abi.kernel_args

        binding_plan = _RuntimeBindingPlan.from_values(
            bindings,
            values,
            bound_public,
            flatten_tensors=low_level,
        )
        resolved = (
            binding_plan.resolve(flatten_tensors=low_level)
            if binding_plan is not None
            else None
        )
        resolved_values = resolved[0] if resolved is not None else ()
        static_values = (
            binding_plan.static_values() if binding_plan is not None else None
        )
        call_sources = (
            binding_plan.call_sources(
                bindings,
                args,
                kwargs,
                abi.public_args,
            )
            if binding_plan is not None and static_values is not None
            else None
        )

        if static_values is not None and call_sources is None:
            static_values = None

        invocation_plan = (
            prepare_invocation(resolved_values, static_values, call_sources)
            if prepare_invocation is not None and resolved is not None
            else None
        )
        owner_refs = _runtime_owner_refs(args, kwargs, binding_plan)
        guard = _VerifiedRuntimeCall.from_call(abi, args, kwargs)

        if (
            invocation_plan is not None
            and not getattr(invocation_plan, "requires_values", True)
            and binding_plan is not None
            and not binding_plan.jagged_owners
        ):
            # The plan reads tensors from the call itself, so a new output
            # object with the same static metadata is safe to reuse.
            guard = guard.without_tensor_identity()
            owner_refs = ()

        fast = None
        fast_launch = getattr(invocation_plan, "fast", None)

        if fast_launch is not None:
            # The backend primed a launch that only needs the tensors from the
            # current call; finishing the call means returning the output the
            # caller passed (or the value the launch produced).
            def fast(args, kwargs):
                result = fast_launch(args, kwargs)

                if result is not None and not abi.outputs:
                    return result
                return _first_output_from_call(abi, args, kwargs)

        return _PreparedRuntimeLaunch(
            guard=guard,
            binding_plan=binding_plan,
            owner_refs=owner_refs,
            empty=False,
            invocation_plan=invocation_plan,
            invoker=invoke,
            fast=fast,
        )

    def invoke(prepared, args, kwargs):
        if prepared.empty:
            return _first_output_from_call(abi, args, kwargs)

        fast = prepared.fast

        if fast is not None:
            return fast(args, kwargs)

        invocation_plan = prepared.invocation_plan
        static_invocation = invocation_plan is not None and not getattr(
            invocation_plan,
            "requires_values",
            True,
        )
        # Invocation plans that capture the concrete argument values at
        # preparation time keep their own identity guards, so rebinding the
        # call values on every launch is redundant work.
        captures_values = invocation_plan is not None and getattr(
            invocation_plan,
            "captures_values",
            False,
        )
        resolved = (
            ((), ())
            if static_invocation or captures_values
            else (
                prepared.binding_plan.resolve(flatten_tensors=low_level)
                if prepared.binding_plan is not None
                else None
            )
        )

        if resolved is None:
            return launch(*args, **kwargs)

        values, keepalive = resolved

        if invocation_plan is not None:
            result = invocation_plan(values, args, kwargs)
        else:
            result = function(*values) if low_level else function(*args, **kwargs)

        del keepalive

        if result is not None and not abi.outputs:
            return result
        return _first_output_from_call(abi, args, kwargs)

    def launch(*args, **kwargs):
        public = _public_values(
            abi,
            args,
            kwargs,
            specs=specs,
            device_types=device_types,
        )
        bound_public = dict(public) | overrides

        if validate_bindings is not None:
            validate_bindings(bound_public)

        if _empty_launch(abi, public):
            return _first_output(abi, public)

        values, keepalive = _bound_values(
            abi,
            bound_public,
            scalar_mode="value",
        )

        if low_level:
            values, flattened = _flatten_ffi_tensor_args(abi.kernel_args, values)
            keepalive.extend(flattened)

        result = function(*values) if low_level else function(*args, **kwargs)

        del keepalive

        if result is not None and not abi.outputs:
            return result
        return _first_output(abi, public)

    launch._ninetoothed_prepare = prepare
    launch._ninetoothed_invoke_prepared = invoke

    return launch


def _public_values(
    abi: LaunchABI,
    args,
    kwargs,
    *,
    specs=(),
    device_types=("cuda",),
) -> dict[str, Any]:
    if len(args) > len(abi.public_args):
        raise TypeError(f"Expected at most {len(abi.public_args)} arguments.")

    positional_names = abi.public_args[: len(args)]
    duplicates = tuple(name for name in positional_names if name in kwargs)

    if duplicates:
        raise TypeError(
            f"Kernel arguments passed twice: {', '.join(sorted(duplicates))}."
        )

    accepted = set(abi.public_args) | {
        binding.source
        for binding in abi.kernel_args
        if binding.kind == "meta" and binding.source is not None
    }
    unknown = tuple(name for name in kwargs if name not in accepted)

    if unknown:
        raise TypeError(f"Unknown kernel arguments: {', '.join(sorted(unknown))}.")

    values = dict(zip(abi.public_args, args))
    values.update(kwargs)
    missing = tuple(name for name in abi.public_args if name not in values)

    if missing:
        raise TypeError(f"Missing kernel arguments: {', '.join(missing)}.")

    marked = {
        spec.name: spec.attrs["named_layout"]
        for spec in specs or ()
        if "named_layout" in spec.attrs
    }

    if marked and (
        abi.named_layout is None or freeze(marked) != abi.named_layout["parameters"]
    ):
        raise ValueError("Named runtime ABI cannot discard or change layout contracts.")

    _validate_runtime_values(
        values,
        specs,
        device_types=device_types,
        memory_sources={
            binding.source
            for binding in abi.kernel_args
            if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}
        },
    )

    if abi.named_layout is not None:
        from ninetoothed.compiler.named_runtime import validate_named_call

        validate_named_call(values, abi)

    if abi.symbol_constraints:
        symbols = {
            binding.name: _binding_value(binding, values)
            for binding in abi.kernel_args
            if binding.kind == "meta"
            and (binding.source in values or binding.value is not None)
        }
        _validate_symbol_constraints(values, abi.symbol_constraints, symbols=symbols)

    return values


def _validate_symbol_constraints(values, constraints, *, symbols=None):
    import operator

    from ninetoothed.ir import IndexExpr
    from ninetoothed.ir.module import evaluate_index_expression

    try:
        symbols = {
            name: operator.index(value) for name, value in (symbols or {}).items()
        }
    except TypeError as exc:
        raise TypeError("Physical layout meta-parameters must be integers.") from exc

    for constraint in constraints:
        if "expression" in constraint:
            continue

        observations = []

        for binding in constraint["bindings"]:
            value = values[binding["tensor"]]
            dim = binding["dim"]
            actual = int(
                value.shape[dim] if binding["kind"] == "shape" else value.stride(dim)
            )
            observations.append((binding, actual))

        expected = (
            constraint["value"]
            if constraint["value"] is not None
            else observations[0][1]
        )

        if (
            constraint["symbol"] in symbols
            and symbols[constraint["symbol"]] != expected
        ) or any(actual != expected for _binding, actual in observations):
            rendered = ", ".join(
                f"{item['tensor']}.{item['kind']}[{item['dim']}]={actual}"
                for item, actual in observations
            )
            raise TypeError(
                f"Symbol {constraint['symbol']!r} requires {expected}; {rendered}."
            )

        symbols[constraint["symbol"]] = expected

    for constraint in constraints:
        if "expression" not in constraint:
            continue

        try:
            expected = evaluate_index_expression(
                IndexExpr.parse(constraint["expression"]),
                symbols | dict(constraint["values"]),
            )
        except (KeyError, ValueError, ZeroDivisionError) as exc:
            raise TypeError(
                f"Cannot bind physical layout expression {constraint['expression']!r}."
            ) from exc

        for binding in constraint["bindings"]:
            value = values[binding["tensor"]]
            dim = binding["dim"]
            actual = int(
                value.shape[dim] if binding["kind"] == "shape" else value.stride(dim)
            )

            if actual != expected:
                raise TypeError(
                    f"Physical layout {binding['tensor']}.{binding['kind']}[{dim}]={actual} differs from {constraint['expression']!r}={expected}."
                )


def _filter_runtime_kwargs(abi: LaunchABI, kwargs) -> dict[str, Any]:
    accepted = set(abi.public_args) | {
        binding.source
        for binding in abi.kernel_args
        if binding.kind == "meta" and binding.source is not None
    }

    return {name: value for name, value in kwargs.items() if name in accepted}


def _validate_runtime_values(
    values, specs, *, device_types=("cuda",), memory_sources=()
) -> None:
    expected_device = None
    device_types = tuple(
        dict.fromkeys(str(device_type).lower() for device_type in device_types)
    )

    for spec in specs:
        if spec.name not in values:
            continue

        value = values[spec.name]
        expected_device = _validate_tensor_contract(
            spec,
            value,
            expected_device,
            device_types=device_types,
            memory=spec.name in memory_sources,
        )
        _validate_dtype_contract(spec, value)


def _validate_tensor_contract(
    spec, value, expected_device, *, device_types, memory=False
):
    source_ndim = int(spec.attrs.get("source_ndim", spec.ndim))

    if source_ndim == 0 and not memory:
        return expected_device

    shape = getattr(value, "shape", None)

    if shape is None:
        raise TypeError(f"Kernel argument `{spec.name}` must be a tensor.")

    if len(shape) != source_ndim:
        raise TypeError(
            f"Kernel argument `{spec.name}` has rank {len(shape)}; "
            f"expected {source_ndim}."
        )

    for axis, (actual, expected) in enumerate(
        zip(shape, spec.attrs.get("source_shape", ()), strict=False)
    ):
        try:
            expected = int(expected)
        except (TypeError, ValueError):
            continue

        if actual != expected:
            raise TypeError(
                f"Kernel argument `{spec.name}` has shape {tuple(shape)}; "
                f"expected dimension {axis} to be {expected}."
            )

    device = getattr(value, "device", None)

    if device is None:
        return expected_device

    device_type = getattr(device, "type", str(device).split(":")[0])

    if device_type not in device_types:
        expected = _device_type_description(device_types)
        raise TypeError(f"Kernel argument `{spec.name}` must be on {expected}.")

    if expected_device is not None and device != expected_device:
        labels = _device_type_labels(device_types)
        expected = f"{labels[0]} device" if len(labels) == 1 else "target device"
        raise TypeError(f"All tensor arguments must use the same {expected}.")
    return device if expected_device is None else expected_device


def _device_type_description(device_types) -> str:
    labels = _device_type_labels(device_types)

    if len(labels) == 1:
        return f"a {labels[0]} device"
    return f"one of these devices: {', '.join(labels)}"


def _device_type_labels(device_types) -> tuple[str, ...]:
    return tuple(
        "CUDA" if device_type == "cuda" else device_type.upper()
        for device_type in device_types
    )


def _validate_dtype_contract(spec, value) -> None:
    source_dtype = spec.attrs.get("source_dtype", spec.dtype)

    if source_dtype is None or not hasattr(value, "dtype"):
        return

    actual = str(value.dtype).split(".")[-1]
    expected = _canonical_dtype(source_dtype)

    if actual != expected:
        raise TypeError(
            f"Kernel argument `{spec.name}` has dtype {actual}; expected {expected}."
        )


def _canonical_dtype(dtype) -> str:
    return normalize_dtype(str(dtype))


def _bound_values(abi, public, *, scalar_mode, specs=None, cuda_scalar=None):
    values = []
    keepalive = []

    for binding in abi.kernel_args:
        value = _binding_value(binding, public)

        if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
            if scalar_mode == "cuda":
                value = ctypes.c_void_p(value.data_ptr())
        elif binding.kind in {"scalar", "constexpr"}:
            if hasattr(value, "item"):
                value = value.item()

            if scalar_mode == "cuda":
                spec = specs.get(binding.source) if specs is not None else None

                if spec is not None and cuda_scalar is None:
                    raise RuntimeError(
                        "CUDA scalar binding requires a dtype converter."
                    )

                value = (
                    cuda_scalar(value, spec.dtype)
                    if spec is not None
                    else ctypes.c_int64(int(value))
                )
        elif scalar_mode == "cuda":
            value = ctypes.c_int64(int(value))

        values.append(value)
    return values, keepalive


def _flatten_ffi_tensor_args(bindings, values):
    flattened = []
    result = []

    for binding, value in zip(bindings, values):
        if binding.kind in {
            "tensor",
            "jagged_values",
            "jagged_offsets",
        } and hasattr(value, "as_strided"):
            is_contiguous = value.is_contiguous()

            # A contiguous buffer's extent is just its element count; a strided
            # view's extent is its elements' storage span, matching the access
            # template's strided indexing.
            if is_contiguous:
                extent = value.numel()
            elif value.numel() > 0:
                extent = 1 + sum(
                    (dim - 1) * stride
                    for dim, stride in zip(value.shape, value.stride())
                )
            else:
                extent = 0

            value = value.as_strided(
                (extent,),
                (1,),
                storage_offset=value.storage_offset(),
            )

            flattened.append(value)

        result.append(value)
    return result, flattened


def _binding_value(binding: LaunchBinding, public):
    if binding.kind in {"tensor", "scalar", "constexpr"}:
        return public[binding.source]

    if binding.kind.startswith("jagged_"):
        return _jagged_binding_value(binding, public[binding.source])

    if binding.kind == "shape":
        return public[binding.source].shape[binding.dim]

    if binding.kind == "stride":
        return public[binding.source].stride(binding.dim)

    if binding.kind == "meta":
        if binding.source in public:
            return public[binding.source]

        if binding.value is not None:
            return binding.value

        raise TypeError(f"Missing launch meta-parameter `{binding.name}`.")
    return binding.value


def _jagged_binding_value(binding: LaunchBinding, value):
    accessors = {
        "jagged_values": lambda: value.values(),
        "jagged_offsets": lambda: value.offsets(),
        "jagged_values_numel": lambda: value.values().numel(),
        "jagged_offsets_numel": lambda: value.offsets().numel(),
        "jagged_max_seq_len": lambda: value.offsets().diff().max().item(),
    }

    try:
        return accessors[binding.kind]()
    except KeyError:
        return binding.value


def _first_output(abi, public):
    return public[abi.outputs[0]] if abi.outputs else None


def _first_output_from_call(abi, args, kwargs):
    if not abi.outputs:
        return None

    name = abi.outputs[0]
    index = abi.public_args.index(name)

    return args[index] if index < len(args) else kwargs[name]


def _empty_launch(abi, public) -> bool:
    names = abi.outputs or tuple(
        binding.source
        for binding in abi.kernel_args
        if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}
        and binding.source is not None
    )

    return any(
        name in public and hasattr(public[name], "numel") and public[name].numel() == 0
        for name in names
    )


def import_python_module(path: str | Path, module_name: str | None = None):
    """Import a generated Python module from an artifact path."""
    path = Path(path)
    module_name = module_name or f"_ninetoothed_{path.stem}_{abs(hash(path))}"
    spec = importlib.util.spec_from_file_location(module_name, path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import generated artifact `{path}`.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def _export_library_atomic(module, library: Path) -> None:
    temporary = _temporary_output(library)

    try:
        module.export_library(str(temporary))
        os.replace(temporary, library)
    finally:
        temporary.unlink(missing_ok=True)


def _temporary_output(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=path.suffix,
    )
    os.close(descriptor)
    temporary = Path(name)
    temporary.unlink()

    return temporary


def _replace_file(source: Path, destination: Path) -> None:
    temporary = _temporary_output(destination)

    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _publish_library(cache_library: Path, output_dir, filename: str) -> Path:
    if output_dir is None:
        return cache_library

    destination = Path(output_dir) / filename
    atomic_write_bytes(destination, cache_library.read_bytes())

    return destination


def _built_manifest(compilation, cache_key, source, library, *, toolchain=None):
    from ninetoothed.compiler.cache import compilation_toolchain_identity

    assert compilation.target is not None

    return {
        "schema": 3,
        "cache_key": cache_key,
        "backend": compilation.artifact.backend.value,
        "target": compilation.target.as_metadata(),
        "kernel_name": compilation.artifact.kernel_name,
        "entrypoint": compilation.artifact.entrypoint,
        "source": str(source),
        "library": None if library is None else str(library),
        "launch_abi": compilation.artifact.metadata.get("launch_abi", {}),
        "launch_plan": ir_to_dict(compilation.launch_plan),
        "pass_trace": compilation.pass_trace,
        "toolchain": compilation_toolchain_identity(compilation)
        if toolchain is None
        else toolchain,
    }


__all__ = [
    "Handle",
    "KernelLaunchError",
    "import_python_module",
    "dispatch_handles",
    "load_built_artifact",
    "materialize",
    "overflow_terms",
]
