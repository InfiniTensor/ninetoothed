"""向量化布局计算：把"每线程处理 4 个元素"变成可测试的算术。

## 为什么单独成模块

访存发射（``buffer[index]``）目前是共享发射器内联拼的，改动它需要 CUDA 工具链验证；
但**布局算术**（网格、线程、满向量数、尾部元素数、对齐要求）是纯函数，
可以先用单元测试把正确性钉死，等有工具链时再接到发射层。

## 约定

* ``width``：每线程一次搬运的元素数（``float4`` → 4），必须是 2 的幂；
* ``tile``：一个程序处理的元素数，必须是 ``width`` 的整数倍；
* **尾部**：元素总数不是 ``width`` 整数倍时的余数，必须由标量路径处理；
* **对齐**：向量访存要求起始地址按 ``width * dtype_size`` 对齐，
  这个条件在运行时才能确认，因此本模块只**报告**它，不做假设。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VectorPlan:
    """一次向量化发射的布局。"""

    width: int
    tile: int
    threads: int
    total_elements: int
    full_vectors: int
    tail_elements: int
    blocks: int

    @property
    def needs_tail_path(self) -> bool:
        """是否需要标量尾部路径（元素总数不是 ``width`` 的整数倍）。"""
        return self.tail_elements > 0

    @property
    def aligned(self) -> bool:
        """元素总数是否被 ``width`` 整除（决定能否只发向量路径）。"""
        return self.tail_elements == 0

    @property
    def vector_bytes_per_thread(self) -> int:
        return self.width

    def as_dict(self) -> dict[str, int | bool]:
        return {
            "width": self.width,
            "tile": self.tile,
            "threads": self.threads,
            "total_elements": self.total_elements,
            "full_vectors": self.full_vectors,
            "tail_elements": self.tail_elements,
            "blocks": self.blocks,
            "needs_tail_path": self.needs_tail_path,
            "aligned": self.aligned,
        }


def validate_width(width: int) -> int:
    """宽度必须是 2 的幂且 ≥ 1（``float4`` 用 4，``float2`` 用 2）。"""
    if width < 1 or width & (width - 1):
        raise ValueError(f"向量宽度必须是 2 的幂，收到 {width}")

    return width


def vectorized_tile(tile: int, width: int) -> int:
    """把 tile 规整成 ``width`` 的整数倍（向下取整，至少一个向量）。"""
    validate_width(width)

    if tile < width:
        raise ValueError(f"tile={tile} 小于向量宽度 {width}")

    return (tile // width) * width


def plan(
    total_elements: int,
    *,
    width: int = 4,
    tile: int = 256,
    threads: int = 256,
) -> VectorPlan:
    """计算向量化布局。

    ``blocks`` 按"每个线程处理一个向量"来算：``ceil(full_vectors / threads)``。
    尾部元素不参与向量化，由调用方决定用标量路径处理。
    """
    if total_elements < 0:
        raise ValueError("元素总数不能为负")

    validate_width(width)
    tile = vectorized_tile(tile, width)

    if threads < 1:
        raise ValueError("线程数必须为正")

    full_vectors = total_elements // width
    tail_elements = total_elements - full_vectors * width
    blocks = (full_vectors + threads - 1) // threads

    return VectorPlan(
        width=width,
        tile=tile,
        threads=threads,
        total_elements=total_elements,
        full_vectors=full_vectors,
        tail_elements=tail_elements,
        blocks=blocks,
    )


def alignment_ok(address: int, *, width: int, dtype_size: int) -> bool:
    """运行时对齐检查：起始地址是否满足向量访存要求。"""
    validate_width(width)

    if dtype_size < 1:
        raise ValueError("dtype 字节数必须为正")

    return address % (width * dtype_size) == 0


def tensor_plan(shape, *, width: int = 4, tile: int = 256, threads: int = 256) -> VectorPlan:
    """按形状（可多维）计算布局：最后一维最内层，其余维合并。"""
    total = 1

    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            raise ValueError(f"形状里出现非法维度: {dim!r}")

        total *= dim

    return plan(total, width=width, tile=tile, threads=threads)
