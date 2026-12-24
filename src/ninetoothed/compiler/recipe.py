"""配方层：对重算子"不生成"，而是检索厂商内核并只生成适配层。

## 为什么需要

实测（见 `ARCHITECTURE-V2.md`）：

* AscendC 产物是**逐元素一次 DMA**（每个元素一次 ``DataCopyPad``），
  与硬件能力差 1~2 个数量级；
* `linear`（98 个算子）与 `reduction`（177 个算子）这类重算子，
  厂商已经提供了高度优化的内核（cuBLAS / ACL / cnnl）。

对一个 matmul 生成标量循环，不是"实现得不好"，而是**架构上选错了配方**。

## 另一条被实测否定的路线

"按骨架复用产物"不成立：809 份真实产物 → **809 个骨架（去重 0%）**。
所以本模块不追求产物复用，只做**配方选择**：能检索就检索，检索不到才生成。

## 设计

* `VendorKernel`：一条厂商内核的声明（名字、后端、骨架类别、参数顺序、前置条件）；
* `REGISTRY`：内置声明表（**故意留空真实厂商条目**，需要逐平台确认可用性/许可证）；
* `select()`：给定骨架类别 + 后端 + dtype，返回可用的内核或 `None`（→ 走生成配方）；
* `emit_call()`：按声明顺序生成调用粘合代码，缺参数直接报错（不猜）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

#: 只有这些"重"骨架才值得检索厂商内核；逐元素算子生成更快也更省依赖。
HEAVY_SKELETONS = frozenset({"linear", "reduction", "normalization"})


@dataclass(frozen=True)
class VendorKernel:
    """一条厂商内核的声明。"""

    name: str
    backend: str
    skeleton: str
    arguments: tuple[str, ...]
    dtypes: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    notes: str = ""

    def supports(self, *, skeleton: str, dtype: str | None) -> bool:
        """是否适用于该骨架与 dtype。

        **保守语义**：内核声明了 dtype 约束而调用方没给 dtype 时，判定为不适用——
        "不知道 dtype"不等于"任意 dtype 都行"。
        """
        if self.skeleton != skeleton:
            return False

        if self.dtypes and (dtype is None or dtype not in self.dtypes):
            return False

        return True


@dataclass
class Registry:
    """厂商内核登记表（默认为空，由平台适配层填充）。"""

    kernels: list[VendorKernel] = field(default_factory=list)

    def add(self, kernel: VendorKernel) -> None:
        self.kernels.append(kernel)

    def candidates(
        self, *, skeleton: str, backend: str, dtype: str | None = None
    ) -> tuple[VendorKernel, ...]:
        return tuple(
            kernel
            for kernel in self.kernels
            if kernel.backend == backend and kernel.supports(skeleton=skeleton, dtype=dtype)
        )


#: 进程级登记表。真实条目需要逐平台确认后再注册（见 ARCHITECTURE-V2 第二期）。
REGISTRY = Registry()


def select(
    *,
    skeleton: str,
    backend: str,
    dtype: str | None = None,
    allow_generate_only: bool = True,
    registry: Registry | None = None,
) -> VendorKernel | None:
    """为骨架选一个厂商内核；没有可用条目时返回 ``None``（走生成配方）。

    ``allow_generate_only=False`` 时，重骨架若检索不到内核就直接报错——
    这用于**审计**：确认哪些重算子仍在走标量生成。
    """
    table = registry if registry is not None else REGISTRY
    matches = table.candidates(skeleton=skeleton, backend=backend, dtype=dtype)

    if matches:
        return matches[0]

    if skeleton in HEAVY_SKELETONS and not allow_generate_only:
        raise LookupError(
            f"骨架 {skeleton!r} 在 {backend!r} 上没有可用的厂商内核，"
            "当前会退化为标量生成"
        )

    return None


def emit_call(kernel: VendorKernel, binding: Mapping[str, str]) -> str:
    """按声明顺序生成调用粘合代码；缺参数直接报错（不猜顺序、不猜名字）。"""
    missing = [name for name in kernel.arguments if name not in binding]

    if missing:
        raise ValueError(f"厂商内核 {kernel.name} 缺少参数: {missing}")

    arguments = ", ".join(binding[name] for name in kernel.arguments)

    return f"{kernel.name}({arguments});"


def is_heavy(skeleton: str) -> bool:
    return skeleton in HEAVY_SKELETONS
