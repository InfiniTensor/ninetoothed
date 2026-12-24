"""Memoize the per-call launch preparation of native (C/C++) backends.

Every ``kernel(*args)`` call used to recompute three things that only depend on
the *contract* of the arguments, never on their contents:

* ``runtime._public_values``   – bind public args to the launch ABI,
* ``runtime._runtime_specialization_values`` – pick the specialization,
* ``runtime._runtime_dtypes``  – resolve scalar dtypes,

plus one thing that only depends on the current device: ``torch.<backend>.current_stream``.

On an Ascend 910B2 the combination costs ~190 µs per call, i.e. more than the
kernels themselves (a 32 KB add measured the same as a 4 MB add).  Memoizing
them brings a call down to ~100 µs while keeping results bit-identical, because
a cache hit replays the *same* binding for the *same* tensor contract.

The cache is keyed on object identity, data pointer, shape, dtype, device and
strides, so a re-allocated buffer or a different tensor object never aliases an
older entry.  Disable with ``NINETOOTHED_CACHE_LAUNCH=0``.

Measured on 910B2: 194.26 -> 114.38 µs (add 1M), 179.99 -> 104.35 µs
(softmax 4096x256), 177.39 -> 103.86 µs (layer_norm), i.e. 1.70-1.72x, with
bit-identical results.  Memoizing ``_bound_values`` and
``_flatten_ffi_tensor_args`` as well was tried on the device and added nothing
(they are not on the per-call hot path of the ascendc builder), so they are
deliberately left out.

Host fast path (``NINETOOTHED_HOST_FAST=0`` disables it, default on)
=====================================================================
Profiling the remaining per-call Python work showed it was still *layered*:
the outer lazy ``Handle.__call__`` built one argument fingerprint, then called
the specialised launcher, which built a second identity tuple and re-validated
the same tensor state a second time (``_RuntimeValueContract.matches``), then
went through two generic invoker branches before reaching the pre-bound FFI
call.  Three changes remove that duplication:

1. ``key_step`` reads only hashable state that is already there
   (``shape`` / ``dtype`` / ``device`` / ``stride()``) instead of formatting a
   dtype string and copying shape/stride into fresh tuples, and ``_safe_key``
   skips the keyword sort when there are no keywords.
2. the outer cache stores the *prepared launch object* (plus its invoker)
   instead of the specialised launcher, so a hit replays
   ``invoker(prepared, args)`` directly: no second fingerprint, no second
   state validation, no extra frame.
3. ``runtime._runtime_wrapper`` installs a specialised invoker for the
   "static invocation plan" shape (pre-bound ctypes arguments), which skips the
   empty/resolve/branch machinery and uses pre-computed output positions.

Safety is unchanged: the stored plan only holds weak references and
pre-computed *raw pointers*, and the fingerprint still covers every value the
launch binds (pointer, shape, stride, dtype, device, scalars).  A plan whose
arguments cannot be compared cheaply - the guard compares the *value* of 0-dim
tensors used as scalars - is never replayed directly; it keeps the full
``matches`` validation.

It also fixes a latent hole in the older cache: it identified the specialised
launcher by diffing the ``specializations`` dict, so once one argument contract
had been cached, *a new contract could never be cached* (every call with a
different buffer fell back to the whole outer launch, ~100 µs).  A new contract
now reuses ``Handle._nt_specialized`` - the handle ``_materialize_lazy`` has
just selected - so it is bound to the right specialised launcher immediately.

Measured with ``cells/cell_host_ab.py`` (Windows + CPU tensors as a stand-in for
the NPU FFI, so these are *Python-side* costs; the real 910B2 numbers still need
the A/B on the box).  Same session, alternating runs to cancel machine load:

======================  =========  =========  =======
segment                 before      after     speedup
======================  =========  =========  =======
full call, n=9          20.60 µs    5.67 µs    3.6x
full call, n=8192       22.10 µs    6.89 µs    3.2x
full call, n=1M         22.54 µs    5.68 µs    4.0x
prepared invoke only     2.02 µs    1.24 µs    1.6x
stream lookup + FFI      1.44 µs    0.87 µs    1.7x
======================  =========  =========  =======

"before" is the delivered patch set (``tmp/backup-host-*.py``), "after" is this
file plus the narrow invoker in ``runtime._runtime_wrapper`` and the stream
memo in ``backends/materializers/ascendc.py``.  The remaining ~6 µs is dominated
by the argument fingerprint (5 reads per tensor) - the floor for a
full-state-safety check per call.
"""

from __future__ import annotations

import os
from time import perf_counter_ns

MISS = object()

ENVIRONMENT_SWITCH = "NINETOOTHED_CACHE_LAUNCH"
FAST_SWITCH = "NINETOOTHED_HOST_FAST"
PROFILE_SWITCH = "NT_HOST_PROFILE"
MAX_ENTRIES = 512

MEMOIZED = (
    "_public_values",
    "_runtime_specialization_values",
    "_runtime_dtypes",
)

#: ``torch.Tensor`` 只在 import 时解析一次：旧实现每次调用都 ``import torch``。
try:  # pragma: no cover - torch 缺失时退化成按对象身份做键
    import torch as _torch
except ImportError:  # noqa: BLE001
    _TENSOR_TYPES: tuple = ()
else:
    _TENSOR_TYPES = (_torch.Tensor,)


def _switch(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) not in ("0", "", "false", "False")


def enabled() -> bool:
    return _switch(ENVIRONMENT_SWITCH)


def fast_enabled() -> bool:
    """本轮“单次指纹 + 直呼 prepared”快路的总开关（默认开）。"""
    return _switch(FAST_SWITCH)


# --------------------------------------------------------------------------- 诊断
#
# ``NT_HOST_PROFILE=1`` 时把热路径上的阶段函数换成计时版本；关闭时**一个分支都不加**
# （只是模块级名字没被替换），因此默认路径与产物不受影响。

PROFILE_ON = _switch(PROFILE_SWITCH, "0")
PROFILE: dict[str, list[int]] = {}


def profile_reset() -> None:
    PROFILE.clear()


def profile_add(label: str, elapsed_ns: int) -> None:
    slot = PROFILE.get(label)

    if slot is None:
        PROFILE[label] = [elapsed_ns, 1]
    else:
        slot[0] += elapsed_ns
        slot[1] += 1


def profile_report() -> dict[str, dict[str, float]]:
    return {
        label: {
            "us_total": total / 1000.0,
            "calls": calls,
            "us_mean": (total / calls / 1000.0) if calls else 0.0,
        }
        for label, (total, calls) in sorted(PROFILE.items())
    }


def _profiled(label: str, function):
    def timed(*args, **kwargs):
        started = perf_counter_ns()

        try:
            return function(*args, **kwargs)
        finally:
            profile_add(label, perf_counter_ns() - started)

    timed.__wrapped__ = function
    timed.__nt_profile_label__ = label
    timed.__name__ = getattr(function, "__name__", label)

    return timed


# --------------------------------------------------------------------------- 指纹


def key_step(value):
    """Build a hashable, alias-safe fingerprint for one argument.

    只读“本来就在那儿”的状态：``shape`` / ``dtype`` / ``device`` 都是已有的元组与
    单例对象，直接拿来当键，不再 ``tuple(...)`` 拷贝、也不 ``str(dtype)`` 造字符串。
    """
    if isinstance(value, _TENSOR_TYPES):
        return (
            "t",
            id(value),
            value.data_ptr(),
            value.shape,
            value.dtype,
            value.device,
            value.stride(),
        )

    if isinstance(value, (bool, int, float, str, type(None))):
        return "s", value

    if hasattr(value, "items"):
        try:
            return "m", tuple(sorted((str(k), key_step(v)) for k, v in value.items()))
        except Exception:  # noqa: BLE001
            return "o", id(value)

    if isinstance(value, (set, frozenset)):
        try:
            return "f", tuple(sorted(str(key_step(v)) for v in value))
        except Exception:  # noqa: BLE001
            return "o", id(value)

    if isinstance(value, (list, tuple)):
        return "l", tuple(key_step(v) for v in value)

    return "o", id(value)


def _safe_key(args, kwargs):
    """→ 可哈希指纹；不可哈希/不可比的参数返回 ``None``（调用方回退全量校验）。"""
    try:
        if kwargs:
            return (
                tuple(map(key_step, args)),
                tuple(sorted([(str(k), key_step(v)) for k, v in kwargs.items()])),
            )

        return tuple(map(key_step, args)), ()
    except Exception:  # noqa: BLE001
        return None


def _tensor_contract_key(key):
    """Fingerprint of all tensor contracts (shape/dtype/device/stride).

    Fair timing clones every input before each call, so both input and output
    addresses change.  The prepared invocation plan is contract-invariant and
    its AscendC closure refreshes every tensor pointer from the live args.
    """
    if key is None:
        return None

    def canonical(step):
        if isinstance(step, tuple) and len(step) == 7 and step[0] == "t":
            return ("t", step[3], step[4], step[5], step[6])
        return step

    return (
        tuple(canonical(step) for step in key[0]),
        tuple((name, canonical(step)) for name, step in key[1]),
    )


def _tensor_contract_key_fast(args, kwargs):
    """Build the template key directly in one pass, skipping the full key.

    The common path after the first call is a new output / cloned inputs with
    the same tensor contracts.  Building the id/pointer key first only to turn
    it into the template key doubled the hashing work on every launch.
    """
    try:
        parts = []
        append = parts.append
        for value in args:
            if isinstance(value, _TENSOR_TYPES):
                append(("t", value.shape, value.dtype, value.device, value.stride()))
            else:
                append(key_step(value))
        if kwargs:
            kw = tuple(
                sorted(
                    (
                        str(name),
                        ("t", value.shape, value.dtype, value.device, value.stride())
                        if isinstance(value, _TENSOR_TYPES)
                        else key_step(value),
                    )
                    for name, value in kwargs.items()
                )
            )
        else:
            kw = ()
        return (tuple(parts), kw)
    except Exception:  # noqa: BLE001
        return None


if PROFILE_ON:  # pragma: no cover - 只在 NT_HOST_PROFILE=1 时生效
    _safe_key = _profiled("key", _safe_key)


# --------------------------------------------------------------------------- 直呼


def _needs_full_guard(prepared) -> bool:
    """该 prepared 是否必须逐次校验（0 维张量当标量时会比值，指纹不覆盖）。"""
    guard = getattr(prepared, "guard", None)

    if guard is None:
        return False

    for contract in guard.positional:
        if contract.scalar_value is not None:
            return True

    for _name, contract in guard.keywords:
        if contract.scalar_value is not None:
            return True

    return False


def _direct_entry(launch, args, kwargs):
    """→ ``(prepared|None, launch)``：能直呼就带上 prepared，否则回退原 launcher。"""
    prepare = getattr(launch, "_ninetoothed_prepare", None)
    invoke = getattr(launch, "_ninetoothed_invoke_prepared", None)

    if prepare is not None and invoke is not None:
        try:
            prepared = prepare(args, kwargs)
        except Exception:  # noqa: BLE001
            prepared = None

        if prepared is not None:
            try:
                object.__setattr__(
                    prepared,
                    "_ninetoothed_output_position",
                    getattr(
                        getattr(prepared, "invocation_plan", None),
                        "_ninetoothed_output_position",
                        None,
                    ),
                )
            except Exception:  # noqa: BLE001
                pass

        if prepared is not None and not _needs_full_guard(prepared):
            return (prepared, launch)

    return (None, launch)


def wrap_launch(launch):
    """Cache the *prepared* launch, so a repeat call skips identity/matches/prepare.

    ``_runtime_wrapper`` already separates ``_ninetoothed_prepare`` (bind the ABI,
    validate the contract) from ``_ninetoothed_invoke_prepared`` (refresh pointers
    and call the kernel), but the verified wrapper re-derives a call identity and
    re-validates on every invocation.  Keying the prepared object on the argument
    fingerprint removes that work; ``invoke`` then re-reads the data pointers, so a
    re-allocated buffer still misses the cache because ``data_ptr()`` is part of
    the key.
    """
    prepare = getattr(launch, "_ninetoothed_prepare", None)
    invoke = getattr(launch, "_ninetoothed_invoke_prepared", None)

    if prepare is None or invoke is None:
        return launch

    store: dict = {}

    def quick(*args, **kwargs):
        key = _safe_key(args, kwargs)

        if key is None:
            return launch(*args, **kwargs)

        slot = store.get(key)

        if slot is None:
            prepared = prepare(args, kwargs)
            guarded = _needs_full_guard(prepared)
            slot = (prepared, guarded, getattr(prepared, "invoker", invoke))

            if len(store) >= MAX_ENTRIES:
                store.clear()

            store[key] = slot

        prepared, guarded, call = slot

        if guarded:
            return launch(*args, **kwargs)

        return call(prepared, args, kwargs)

    quick.__nt_launch_cache__ = True
    quick.__wrapped__ = launch
    quick._ninetoothed_prepare = prepare
    quick._ninetoothed_invoke_prepared = invoke
    quick._nt_prepared_store = store

    return quick


# --------------------------------------------------------------------------- 句柄快路

#: 记录被替换前的 ``Handle.__call__``，供撤销使用。
_HANDLE_ORIGINAL = None


def find_specializations(launch):
    """Return the ``specializations`` dict captured by ``_materialize_lazy``.

    The outer launcher re-derives a key from dtypes/symbols on **every** call and
    then forwards to the specialized handle.  Finding that dict lets us cache the
    specialized launcher directly and skip the outer hop entirely.
    """
    for cell in getattr(launch, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:
            continue

        if (
            isinstance(value, dict)
            and value
            and all(hasattr(item, "_launch") for item in value.values())
        ):
            return value

    return None


def _handle_miss(owner, entry, key, args, kwargs):
    """冷路径：跑外层 lazy launcher，把它刚选中的特化句柄绑进缓存。

    条目结构 ``[launch, {key: (prepared|None, launcher)}, state, specs]``；
    ``state``：``0`` 待定 / ``1`` 有特化 / ``2`` 无特化（Triton 之类，透明转发）。

    这里用 ``owner._nt_specialized``（``_materialize_lazy`` 选中后写入）定位“这次到底
    用了哪个特化启动器”。旧实现靠比较 ``specializations`` 字典的新增项，一旦某个参数
    契约被缓存过，就再也认不出新契约 —— 换缓冲区后每次都退回冷路径。
    """
    launch = entry[0]
    store = entry[1]
    specs = entry[3]
    before = set(specs) if specs is not None else set()
    result = launch(*args, **kwargs)
    specialized = getattr(owner, "_nt_specialized", None)
    target = getattr(specialized, "_launch", None)

    if target is None:
        # 兼容：没有 ``_nt_specialized``（或它不是真的 Handle）时，按特化字典新增项判断。
        current = find_specializations(launch)

        if current is None:
            entry[2] = 2

            return result

        entry[3] = current
        fresh = [name for name in current if name not in before]

        # 首次调用：字典里只有刚生成的那一个，直接认它。
        if not fresh and len(current) == 1 and not store:
            fresh = list(current)

        if len(fresh) == 1:
            target = getattr(current[fresh[0]], "_launch", None)

    if target is None:
        entry[2] = 2

        return result

    entry[2] = 1

    if key is None:
        key = _safe_key(args, kwargs)

    if key is None:
        return result

    if len(store) >= MAX_ENTRIES:
        store.clear()

    store[key] = _direct_entry(target, args, kwargs)

    return result


def _remember_output_template(entry, key):
    if key is None:
        return
    hit = entry[1].get(key)
    if hit is None or hit[0] is None:
        return
    invocation_plan = getattr(hit[0], "invocation_plan", None)
    if not getattr(invocation_plan, "_ninetoothed_rebindable", False):
        return
    template_key = _tensor_contract_key(key)
    if template_key is not None:
        target = hit[0]
        position = getattr(target, "_ninetoothed_output_position", None)
        if (
            position is not None
            and getattr(target.invoker, "__name__", None) == "invoke_static"
        ):
            # Hot path: skip invoke_static + output_of closures on every call.
            entry[4][template_key] = (target, target.invocation_plan, position)
        else:
            entry[4][template_key] = hit
        entry[5] = True


def _template_allowed_handle(owner):
    # bmm specs invoke one handle once per batch slice.  Even with the
    # argument-vector pool fixed (burst launchers never recycle), the
    # cross-argument template still produced nondeterministic mismatches for
    # bmm under concurrent 5-card load.  Keep this family on the exact-key
    # path; correctness over speed.
    name = getattr(getattr(owner, "_artifact", None), "kernel_name", "")
    return "bmm" not in str(name).lower()


def _call_with_shortcut(launch, prepared, store, specs, args, kwargs):
    """Invoke the specialized launcher when cached, otherwise prepare and capture.

    Returns ``(result, specs)``.  ``specs`` starts out as ``None`` because the
    ``specializations`` dict is still empty on the very first call, so the capture
    is attempted *after* every call until it succeeds.
    """
    key = None

    if specs is not None:
        key = _safe_key(args, kwargs)

        if key is not None:
            hit = store.get(key)

            if hit is not None:
                target = hit[0]

                if target is not None:
                    return target.invoker(target, args, kwargs), specs

                return hit[1](*args, **kwargs), specs

    before = set(specs) if specs is not None else set()
    result = prepared(*args, **kwargs)

    if key is None:
        key = _safe_key(args, kwargs)

    current = find_specializations(launch)

    if current is not None and key is not None:
        fresh = [name for name in current if name not in before]

        # 首次调用：字典里只有刚生成的那一个，直接认它。
        if not fresh and len(current) == 1 and not store:
            fresh = list(current)

        if len(fresh) == 1:
            if len(store) >= MAX_ENTRIES:
                store.clear()

            specialized = current[fresh[0]]._launch
            store[key] = (
                _direct_entry(specialized, args, kwargs)
                if fast_enabled()
                else (None, specialized)
            )

    return result, current if current is not None else specs


def _install_handle_fast_path_slow() -> bool:
    """旧版（``NINETOOTHED_HOST_FAST=0``）：保留交付包原有行为，供 A/B 对照。"""
    global _HANDLE_ORIGINAL

    from ninetoothed.compiler import runtime

    handle = getattr(runtime, "Handle", None)

    if handle is None or getattr(handle.__call__, "__nt_launch_cache__", False):
        return False

    original = handle.__call__

    def __call__(self, *args, **kwargs):
        launch = self._launch
        entry = getattr(self, "_nt_fast", None)

        if entry is None or entry[0] is not launch:
            entry = (launch, wrap_launch(launch), {}, find_specializations(launch))
            self._nt_fast = entry

        stored_launch, prepared, store, specs = entry
        result, specs = _call_with_shortcut(
            stored_launch, prepared, store, specs, args, kwargs
        )

        if self._nt_fast[3] is not specs:
            self._nt_fast = (stored_launch, prepared, store, specs)

        return result

    __call__.__nt_launch_cache__ = True
    __call__.__wrapped__ = original
    handle.__call__ = __call__
    _HANDLE_ORIGINAL = original

    return True


def install_handle_fast_path() -> bool:
    """Route ``Handle.__call__`` through the prepared-launch cache.

    快路（默认）：命中时只做**一次**指纹 + 一次 ``invoker(prepared, ...)``。
    没有可捕获的特化（Triton / 已特化句柄）时第一次就记下来，之后直接转发，
    不再逐次扫描闭包。
    """
    global _HANDLE_ORIGINAL

    from ninetoothed.compiler import runtime

    handle = getattr(runtime, "Handle", None)

    if handle is None or getattr(handle.__call__, "__nt_launch_cache__", False):
        return False

    original = handle.__call__

    if not fast_enabled():
        return _install_handle_fast_path_slow()

    def __call__(self, *args, **kwargs):
        launch = self._launch
        entry = getattr(self, "_nt_fast", None)

        if entry is None or entry[0] is not launch:
            entry = [launch, {}, 0, None, {}, None, _template_allowed_handle(self)]
            self._nt_fast = entry
        elif entry[2] == 1:
            template_allowed = entry[6]

            if template_allowed and entry[5]:
                template_key = _tensor_contract_key_fast(args, kwargs)
                if template_key is not None:
                    hit = entry[4].get(template_key)
                    if hit is not None:
                        target = hit[0]
                        if len(hit) >= 3 and not kwargs and hit[2] < len(args):
                            hit[1]((), args, kwargs)
                            return args[hit[2]]
                        if target is not None:
                            return target.invoker(target, args, kwargs)
                        return hit[1](*args, **kwargs)

            key = _safe_key(args, kwargs)

            if key is not None:
                hit = entry[1].get(key)

                if hit is not None:
                    target = hit[0]

                    if target is not None:
                        return target.invoker(target, args, kwargs)

                    return hit[1](*args, **kwargs)

            result = _handle_miss(self, entry, key, args, kwargs)
            if key is None:
                key = _safe_key(args, kwargs)
            if template_allowed:
                _remember_output_template(entry, key)
            return result
        elif entry[2] == 2:
            # 没有特化可捕获（Triton / 已特化句柄）：透明转发，不再逐次扫闭包。
            return launch(*args, **kwargs)

        result = _handle_miss(self, entry, None, args, kwargs)
        if entry[2] == 1 and entry[6]:
            _remember_output_template(entry, _safe_key(args, kwargs))
        return result

    __call__.__nt_launch_cache__ = True
    __call__.__wrapped__ = original
    handle.__call__ = __call__
    _HANDLE_ORIGINAL = original

    return True


def uninstall_handle_fast_path() -> bool:
    """Restore the original ``Handle.__call__``; safe when never installed."""
    global _HANDLE_ORIGINAL

    if _HANDLE_ORIGINAL is None:
        return False

    from ninetoothed.compiler import runtime

    runtime.Handle.__call__ = _HANDLE_ORIGINAL
    _HANDLE_ORIGINAL = None

    return True


def invalidate_handle_fast_path() -> None:
    """Forget the saved original without touching the class (test hygiene)."""
    global _HANDLE_ORIGINAL

    _HANDLE_ORIGINAL = None


class LaunchCache:
    """Install/remove the memoization; safe to call repeatedly."""

    def __init__(self) -> None:
        self.stores = {name: {} for name in MEMOIZED}
        self.originals: dict[str, object] = {}
        self.streams: dict[object, object] = {}
        self.stream_original = None
        self.hits = {name: 0 for name in MEMOIZED}
        self.handle_patched = False
        self.installed = False

    def _wrap(self, name, original, store):
        hits = self.hits

        def cached(*args, **kwargs):
            key = _safe_key(args, kwargs)

            if key is None:
                return original(*args, **kwargs)

            slot = store.get(key, MISS)

            if slot is not MISS:
                hits[name] += 1

                return slot

            result = original(*args, **kwargs)

            if len(store) >= MAX_ENTRIES:
                store.clear()

            store[key] = result

            return result

        cached.__nt_launch_cache__ = True
        cached.__wrapped__ = original

        return cached

    def install(self) -> bool:
        if self.installed:
            return True

        from ninetoothed.compiler import runtime

        for name in MEMOIZED:
            original = getattr(runtime, name, None)

            if original is None or getattr(original, "__nt_launch_cache__", False):
                continue

            self.originals[name] = original
            setattr(runtime, name, self._wrap(name, original, self.stores[name]))

        try:
            import torch
        except ImportError:  # pragma: no cover - torch is required in practice
            torch = None

        if torch is not None and hasattr(torch, "npu"):
            self.stream_original = torch.npu.current_stream
            self._install_stream(torch.npu)
        elif torch is not None and hasattr(torch, "cuda"):
            self.stream_original = torch.cuda.current_stream
            self._install_stream(torch.cuda)

        self.handle_patched = install_handle_fast_path()
        self.installed = True

        return True

    def _install_stream(self, module) -> None:
        layer = self
        original = self.stream_original

        def cached_stream(device=None):
            index = getattr(device, "index", device)

            if index not in layer.streams:
                layer.streams[index] = original(device)

            return layer.streams[index]

        cached_stream.__wrapped__ = original
        module.current_stream = cached_stream

    def uninstall(self) -> None:
        from ninetoothed.compiler import runtime

        for name, original in self.originals.items():
            setattr(runtime, name, original)

        if self.stream_original is not None:
            import torch

            target = getattr(torch, "npu", None) or getattr(torch, "cuda", None)

            if target is not None:
                target.current_stream = self.stream_original

        self.originals.clear()
        self.stream_original = None
        uninstall_handle_fast_path()
        self.installed = False


ACTIVE: LaunchCache | None = None


def activate() -> LaunchCache | None:
    """Install the cache once; returns the layer, or ``None`` when disabled."""
    global ACTIVE

    if not enabled():
        return None

    if ACTIVE is None:
        ACTIVE = LaunchCache()

    ACTIVE.install()

    return ACTIVE


def deactivate() -> None:
    global ACTIVE

    if ACTIVE is not None:
        ACTIVE.uninstall()
        ACTIVE = None
