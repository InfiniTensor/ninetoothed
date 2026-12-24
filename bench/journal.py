"""journal：逐测点追加落盘的证据日志（JSONL），让一次崩盘最多丢一个 cell。

为什么有它（2026-12-12 910B2C 真机事故的复盘）：
- 旧 ``runner.run`` 把整批记录攒在内存里，跑完才写 ``<out>/<platform>.json``；
  某个 kernel 把设备打挂、进程被 kill 后，整批记录**全部丢失**；
- 重启脚本看不出哪些 cell 已经算过，只能整片重来；
- 同一批里一个 cell 崩掉后，后面 300+ 个 cell 都以同一条
  ``AclrtSynchronizeDeviceWithTimeout`` 记成失败——错误被记成了"独立失败"。

本模块提供一份**只追加**的证据日志：

- 每个 cell 一行 ``{"kind": "record", "record": {...}}``，``flush + fsync``；
- 文件第一行是 ``{"kind": "header", "meta": {...}}``：代码树 / 清单哈希、profile 全量开关、
  机器指纹（python/torch/torch_npu/设备），让"这个数来自哪份代码"可复核；
- 读的时候把 journal（``.jsonl``）和旧版 ``<out>/<platform>.json`` 一起合并，
  同一 id 取排名最高的结果（ok > mismatch > compiled > error）；
- 解析失败的行（崩溃时写了半行）直接跳过，不抛异常；
- 多卡时**每卡一份文件**（``journal/cardN.jsonl``），避免多进程写同一文件交错；
  ``load()`` 负责合并。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform as host_platform
import sys
import time
from pathlib import Path
from typing import Any, Iterable

#: 同一 id 多次出现时，用排名最高的那条（"最成功"的证据）。
#: 语义：ok=数值对；mismatch=跑通但数值不符；compiled=只编译模式通过；
#: compiled_mismatch=只编译模式跑通但数值不符；error=异常。
STATUS_RANK: dict[str, int] = {
    "ok": 5,
    "mismatch": 4,
    "compiled": 4,
    "compiled_mismatch": 3,
    "error": 1,
}

#: 已经"有结论"、重跑时应当跳过的状态。``error`` 不算（要重试）。
SETTLED_KINDS: tuple[str, ...] = ("ok", "mismatch", "compiled", "compiled_mismatch")


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def append(path: str | Path, record: dict[str, Any], *, fsync: bool = True) -> None:
    """把一条 cell 记录追加到 journal。一行写完再返回；默认落盘（fsync）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = _dumps({"kind": "record", "record": record}) + "\n"
    # O_APPEND 让并发追加的每一行都能完整落地（双保险：驱动层也按卡分文件）
    with open(target, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())


def append_header(path: str | Path, meta: dict[str, Any], *, fsync: bool = True) -> None:
    """写 run 级 provenance 头（同一文件只写一次）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        return
    line = _dumps({"kind": "header", "meta": meta}) + "\n"
    with open(target, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except Exception:  # noqa: BLE001 - 半行/损坏行直接跳过
            continue
        if isinstance(item, dict):
            yield item


def _rank(record: dict[str, Any]) -> int:
    return STATUS_RANK.get(str(record.get("status") or ""), 0)


def _best(current: dict[str, Any] | None, incoming: dict[str, Any]) -> dict[str, Any]:
    if current is None:
        return incoming
    if _rank(incoming) >= _rank(current):
        return incoming
    return current


def _load_runner_json(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """兼容旧版 runner 的 ``<out>/<platform>.json``；``env`` 当成一条 header。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return [], {}
    if not isinstance(data, dict) or "records" not in data:
        return [], {}
    meta = dict(data.get("env") or {})
    meta.setdefault("source", str(path))
    records: dict[str, dict[str, Any]] = {}
    for record in data.get("records") or []:
        if isinstance(record, dict) and record.get("id"):
            records[record["id"]] = _best(records.get(record["id"]), record)
    return [meta], records


def load(paths: Iterable[str | Path]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """合并多份 journal / 旧版结果 JSON。

    返回 ``(headers, records)``：``headers`` 按出现顺序；``records`` 以 id 为键，
    同一 id 取排名最高的一条。损坏行、坏文件跳过。
    """
    headers: list[dict[str, Any]] = []
    records: dict[str, dict[str, Any]] = {}
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        if path.suffix == ".jsonl":
            for item in _iter_jsonl(path):
                kind = item.get("kind")
                if kind == "header":
                    meta = item.get("meta")
                    if isinstance(meta, dict):
                        headers.append(meta)
                elif kind == "record":
                    record = item.get("record")
                    if isinstance(record, dict) and record.get("id"):
                        ident = record["id"]
                        records[ident] = _best(records.get(ident), record)
        elif path.suffix == ".json":
            more_headers, more_records = _load_runner_json(path)
            headers.extend(more_headers)
            for ident, record in more_records.items():
                records[ident] = _best(records.get(ident), record)
    return headers, records


def find(paths: Iterable[str | Path], patterns: tuple[str, ...] = ("*.jsonl", "*.json")) -> list[Path]:
    """把目录展开成文件（递归），按文件名排序，结果确定。"""
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for pattern in patterns:
                files.extend(sorted(path.rglob(pattern)))
        elif path.is_file():
            files.append(path)
    return files


def settled(records: dict[str, dict[str, Any]], kinds: tuple[str, ...] = SETTLED_KINDS) -> set[str]:
    """已经有结论、无需重试的 id 集合。"""
    wanted = set(kinds)
    return {ident for ident, record in records.items() if str(record.get("status") or "") in wanted}


def pending(ids: Iterable[str], records: dict[str, dict[str, Any]], kinds: tuple[str, ...] = SETTLED_KINDS) -> list[str]:
    """按给定顺序返回还没"有结论"的 id。"""
    done = settled(records, kinds)
    return [ident for ident in ids if ident not in done]


# ----------------------------------------------------------------- provenance


def tree_hash(root: str | Path, suffix: str = ".py") -> str:
    """源码树的确定性哈希：按相对路径排序后逐文件内容哈希，取前 16 位。"""
    base = Path(root)
    if not base.exists():
        return ""
    digest = hashlib.sha256()
    for path in sorted(base.rglob(f"*{suffix}")):
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(base).as_posix().encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(path.read_bytes())
        except OSError:
            continue
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def file_sha256(path: str | Path) -> str:
    target = Path(path)
    if not target.is_file():
        return ""
    digest = hashlib.sha256()
    digest.update(target.read_bytes())
    return digest.hexdigest()[:16]


def _module_version(name: str) -> str:
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:  # noqa: BLE001
        return ""


def provenance(pack_root: str | Path | None, *, profile: str = "", switches: dict[str, str] | None = None) -> dict[str, Any]:
    """run 级 provenance：代码、清单、口径、机器。重跑时对得上才可比较。"""
    pack = Path(pack_root) if pack_root else Path(__file__).resolve().parents[1]
    manifest = pack / "bench" / "manifest.json"
    meta: dict[str, Any] = {
        "schema": "ntbench-journal/1",
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "profile": profile,
        "python": sys.version.split()[0],
        "host": host_platform.node(),
        "machine": host_platform.machine(),
        "src_hash": tree_hash(pack / "src", ".py"),
        "pack_hash": tree_hash(pack, ".py"),
        "manifest_hash": file_sha256(manifest),
        "torch": _module_version("torch"),
        "torch_npu": _module_version("torch_npu"),
        "cuda": _module_version("cuda") or None,
    }
    try:
        import torch

        meta["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch_npu

        meta["torch_npu"] = getattr(torch_npu, "__version__", "installed")
    except Exception:  # noqa: BLE001
        pass
    for key in ("NTOPS_REPO", "NINETOOTHED_BACKEND", "NINETOOTHED_PLATFORM", "ASCEND_RT_VISIBLE_DEVICES"):
        if key in os.environ:
            meta[key] = os.environ[key]
    if switches is not None:
        meta["switches"] = dict(switches)
    return meta


def write_json(path: str | Path, payload: Any) -> None:
    """原子写 JSON（先写临时文件再 replace），供 driver 的 state 用。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(target)
