"""上机口径：把"全开 / 已验证 / 默认"固定成可复现的 profile。

2026-12-11 真机数据暴露的两个问题：
- 交接文档引用的 ``allon.py`` 不在仓库里，事后无法复核当时到底开了哪些开关；
- ``runner.py`` 只记录 6 个开关，``ROWNORM_GENERIC`` / ``MATMUL_DTYPE_WIDE`` / ``HOST_FAST``
  是否打开没有证据。

用法（在 ``%run start_full.py`` 之前）：

    import os
    os.environ["NT_PROFILE"] = "all-on"     # 或 "validated" / "default"

``start_full.py`` 会调用 :func:`apply`。profile 对**它管理的每个开关**都显式赋值
（不是 setdefault），所以同一个 Jupyter kernel 里切换口径不会残留上一轮的开关。
要单变量 A/B，用 ``NT_PROFILE=default`` 再自己设那一个变量。
"""

from __future__ import annotations

import os

#: 空环境下的契约默认值（与各 emitter 的 ``os.environ.get(SWITCH, 默认)`` 对齐）。
DEFAULTS = {
    "NINETOOTHED_ASCENDC_VECTOR": "1",
    "NINETOOTHED_ASCENDC_VECTOR_MATH": "0",
    # 注意：代码与 `tests/test_ascendc_vector.py::test_select_is_on_by_default`
    # 的契约是默认 **开**（覆盖 606 也是在无 env 下测的），不是 0。
    "NINETOOTHED_ASCENDC_SELECT": "1",
    "NINETOOTHED_ASCENDC_BULK": "0",
    "NINETOOTHED_ASCENDC_SCALAR_PARALLEL": "1",
    "NINETOOTHED_ASCENDC_ROWREDUCE": "1",
    "NINETOOTHED_ASCENDC_ROWREDUCE_SIGMOID": "0",
    "NINETOOTHED_ASCENDC_ROWREDUCE_BOOL": "0",
    "NINETOOTHED_ASCENDC_ROWREDUCE_LOGSUMEXP": "0",
    "NINETOOTHED_ASCENDC_ROWREDUCE_EXTRA": "0",
    "NINETOOTHED_ASCENDC_ROWREDUCE_TWOPASS": "0",
    "NINETOOTHED_ASCENDC_ROWREDUCE_OUTROW": "0",
    "NINETOOTHED_ASCENDC_ROWREDUCE_MULTI": "0",
    "NINETOOTHED_ASCENDC_ROWREDUCE_DOT": "0",
    "NINETOOTHED_ASCENDC_ROWNORM": "1",
    "NINETOOTHED_ASCENDC_ROWNORM_GENERIC": "0",
    "NINETOOTHED_ASCENDC_ROWNORM_ERF": "0",
    "NINETOOTHED_ASCENDC_MATMUL": "0",
    "NINETOOTHED_ASCENDC_MATMUL_DTYPE_WIDE": "0",
    # 2026-12-21: recipes implemented after the original 21-key all-on profile.
    # They were never part of the old profile, so previous "all-on" numbers did
    # not actually exercise these paths.
    "NINETOOTHED_ASCENDC_BITWISE": "0",
    "NINETOOTHED_ASCENDC_LAYOUT": "0",
    "NINETOOTHED_ASCENDC_MATMUL_EPI_VEC": "0",
    "NINETOOTHED_ASCENDC_ROWREDUCE_VECSTORE": "0",
    # Numeric tuning knobs are kept explicit so switching profiles in one
    # process cannot inherit a value from the previous run.
    "NINETOOTHED_ASCENDC_VECTOR_GRID_ELEMENTS": "0",
    "NINETOOTHED_ASCENDC_ROWREDUCE_MIN_ROWS": "0",
    "NINETOOTHED_HOST_FAST": "1",
    "NINETOOTHED_FUSION": "0",
}

#: 2026-12-11 真机跑的那套"全开"（按交接文档 §4.1 + 失败面反推补齐子开关）。
ALL_ON = {key: "1" for key in DEFAULTS}
ALL_ON["NINETOOTHED_FUSION"] = "chain"
# Numeric knobs must not be blindly turned into "1".
ALL_ON["NINETOOTHED_ASCENDC_VECTOR_GRID_ELEMENTS"] = "0"
ALL_ON["NINETOOTHED_ASCENDC_ROWREDUCE_MIN_ROWS"] = "0"

#: 2026-12-21 "everything implemented" profile:
#: - every existing boolean AscendC recipe switch is on (including BITWISE,
#:   LAYOUT, MATMUL_EPI_VEC and ROWREDUCE_VECSTORE which the old all-on missed);
#: - small pointwise tiles are spread over more cores (512 elements per block);
#: - row-reduce only runs for rows >= 512; S row-reduce falls back to the
#:   correct generic path (10/10 S mismatches were measured fixed by this).
ALL_RECIPES = dict(ALL_ON)
ALL_RECIPES["NINETOOTHED_ASCENDC_VECTOR_GRID_ELEMENTS"] = "512"
# 2026-12-23: 实测把 rows<512 也从标量回退切到向量归约，10/11 个 S 小行
# 代表 cell 变为 8.3–10.0µs，全部 ok；保持 0 让 small-row reductions 进向量路径。
ALL_RECIPES["NINETOOTHED_ASCENDC_ROWREDUCE_MIN_ROWS"] = "0"

#: 只开“已在真机上有 bad=0 证据”的通道。注意：`SELECT` 代码默认已开，
#: 所以本 profile 与 `default` **相同**；保留它只是让报告口径显式。
VALIDATED = dict(DEFAULTS)

PROFILES = {
    "default": DEFAULTS,
    "validated": VALIDATED,
    "all-on": ALL_ON,
    "all-recipes": ALL_RECIPES,
}


def apply(name: str) -> dict[str, str]:
    """把 profile 显式写进 ``os.environ``，返回最终生效的 ``NINETOOTHED_*`` 集合。"""
    profile = PROFILES.get(name)

    if profile is None:
        raise ValueError(f"未知 NT_PROFILE={name!r}；可用：{', '.join(PROFILES)}")

    os.environ.update(profile)

    return {key: os.environ[key] for key in sorted(os.environ) if key.startswith("NINETOOTHED_")}
