"""bench 离线自测（不碰设备、不 import torch）：journal / driver / rollup / codegen gate。

用法：

    python bench/selftest.py

退出码 0 = 全部通过。它锁住的是 2026-12-12 事故之后加的几条可证伪契约：

- journal：逐条追加、损坏行跳过、同 id 取排名最高的结果、残留半行不炸；
- driver.Scheduler：毒点被孤立到单 cell、连坐 id 回队、失败后块长减半、毒点隔离；
- driver.worker：健康探针失败时该卡退出，剩余 id 由别的卡吃掉；
- rollup：失败按签名归并、mismatch 归簇、性能 clean 口径剔除 CPU 兜底/慢回退/采样不足；
- gate：launch 与定义不一致、形参与局部同名、占位符未替换、花括号不配平能被抓到。
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve()
PACK = HERE.parents[1]
sys.path.insert(0, str(PACK))
sys.path.insert(0, str(PACK / "src"))

from bench import driver, journal, rollup  # noqa: E402
from ninetoothed.backends.emitters import ascendc_gate  # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"[ok] {name}")
    else:
        FAILURES.append(name)
        print(f"[FAIL] {name} {detail}")


def test_journal(root: Path) -> None:
    path = root / "j.jsonl"
    journal.append_header(path, {"profile": "all-on", "src_hash": "abc"})
    journal.append(path, {"id": "a@S", "status": "error", "error": "boom"})
    journal.append(path, {"id": "a@S", "status": "ok", "max_abs": 0.0})
    journal.append(path, {"id": "b@M", "status": "mismatch", "max_abs": 0.5})
    journal.append(path, {"id": "c@L", "status": "error", "error": "x"})
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"kind":"record","record":{"id":"half')  # 崩溃写了一半
    headers, records = journal.load([path])
    check("journal: header 读回", headers and headers[0].get("profile") == "all-on")
    check("journal: 同 id 取排名最高（ok > error）", records["a@S"]["status"] == "ok")
    check("journal: 残缺行跳过", records["c@L"]["status"] == "error")
    check("journal: settled 只含有结论的", journal.settled(records) == {"a@S", "b@M"})
    check("journal: pending 按原序", journal.pending(["b@M", "c@L", "a@S"], records) == ["c@L"])

    legacy = root / "ascend-910b2c.json"
    legacy.write_text(
        json.dumps({"env": {"profile": "default"}, "records": [{"id": "d@S", "status": "ok"}]}),
        encoding="utf-8",
    )
    more_headers, more_records = journal.load([legacy])
    check("journal: 兼容旧版结果 JSON", more_records["d@S"]["status"] == "ok" and more_headers)


def _simulate(cards: int, ids: list[str], poison: str, *, chunk: int = 5, max_attempts: int = 2):
    scheduler = driver.Scheduler(ids, chunk=chunk, max_attempts=max_attempts)
    written: dict[str, dict] = {}

    def run_job(card, block, seq):
        if poison in block:
            cut = block.index(poison)
            for ident in block[:cut]:
                written[ident] = {"id": ident, "status": "ok"}
            return 1
        for ident in block:
            written[ident] = {"id": ident, "status": "ok"}
        return 0

    def worker_thread(card: int):
        while True:
            block = scheduler.take(card)
            if block is None:
                return
            rc = run_job(card, block, 0)
            failing = [] if rc == 0 else [ident for ident in block if ident not in written]
            scheduler.finish(card, block, failing)

    import threading

    threads = [threading.Thread(target=worker_thread, args=(card,)) for card in range(cards)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return scheduler, written


def test_scheduler(root: Path) -> None:
    ids = [f"cell{i}" for i in range(12)]
    scheduler, written = _simulate(2, ids, "cell7")
    check("driver: 除毒点外全部结算", set(written) == set(ids) - {"cell7"}, f"missing={set(ids) - set(written)}")
    check("driver: 毒点被隔离", scheduler.quarantined == ["cell7"], str(scheduler.quarantined))
    check("driver: 队列已清空", not scheduler.pending)

    scheduler2, written2 = _simulate(1, ids, "cell0", chunk=4, max_attempts=3)
    check("driver: 首 cell 毒点也能被隔离", scheduler2.quarantined == ["cell0"] and len(written2) == 11)


def test_worker_probe_exit(root: Path) -> None:
    ids = [f"cell{i}" for i in range(6)]
    scheduler = driver.Scheduler(ids, chunk=2, max_attempts=2)
    seen: dict[str, dict] = {}

    def run_job(card, block, seq):
        for ident in block:
            seen[ident] = {"id": ident, "status": "ok"}
        return 0

    cfg = SimpleNamespace(probe_every=1, probe_retries=1, probe_wait=0.0, max_seconds=0.0)
    result = driver.worker(
        0, scheduler, run_job=run_job, records_of=lambda: {}, probe=lambda: False,
        cfg=cfg, print_lock=None,
    )
    check("driver: 探针失败 → 该卡退出（不消耗 id）", result["unhealthy"] and not seen and len(scheduler.pending) == 6)

    class Reader:
        def __call__(self):
            return dict(seen)

    result2 = driver.worker(
        1, scheduler, run_job=run_job, records_of=Reader(), probe=None, cfg=None,
    )
    check("driver: 另一张卡吃掉剩余 id", result2["chunks"] == 3 and len(seen) == 6)


def test_driver_ids_file(root: Path) -> None:
    path = root / "ids.txt"
    path.write_text("cell-a@S\ncell-b@M,cell-c@L\n", encoding="utf-8")
    cfg = driver.build_config([
        "--profile", "default", "--out", str(root / "driver-out"),
        "--manifest", str(PACK / "bench" / "manifest.json"),
        "--ids-file", str(path), "--dry-run",
    ])
    check("driver: --ids-file 读入并去重",
          cfg.ids.split(",") == ["cell-a@S", "cell-b@M", "cell-c@L"], cfg.ids)


def test_rollup(root: Path) -> None:
    ids = [f"op{i}@S" for i in range(8)]
    ids += ["hardshrink_fused@M", "gate_gelu_mul@L", "amax_width8@S", "pad2d_border@D"]
    records = {
        "op0@S": {"id": "op0@S", "status": "ok", "t_nt_p50_us": 10.0, "t_torch_p50_us": 30.0,
                  "t_nt_samples": [1, 2, 3, 4, 5], "t_torch_samples": [1, 2, 3, 4, 5]},
        "op1@S": {"id": "op1@S", "status": "ok", "t_nt_p50_us": 10.0, "t_torch_p50_us": 100.0,
                  "t_nt_samples": [1, 2, 3, 4, 5], "t_torch_samples": [1, 2, 3, 4, 5],
                  "torch_fallback": True},
        "op2@S": {"id": "op2@S", "status": "ok", "t_nt_p50_us": 10.0, "t_torch_p50_us": 50.0,
                  "t_nt_samples": [1], "t_torch_samples": [1]},
        "op3@S": {"id": "op3@S", "status": "error", "error": "RuntimeError: npuSynchronizeDevice: AclrtSynchronizeDeviceWithTimeout"},
        "op4@S": {"id": "op4@S", "status": "error", "error": "RuntimeError: ACL stream synchronize failed, error code:507015"},
        "op5@S": {"id": "op5@S", "status": "error", "error": "RuntimeError: AscendC compiler failed (exit 1):"},
        "hardshrink_fused@M": {"id": "hardshrink_fused@M", "status": "mismatch", "max_abs": 0.5001, "category": "fused/general"},
        "gate_gelu_mul@L": {"id": "gate_gelu_mul@L", "status": "mismatch", "max_abs": 0.001, "category": "fused/general"},
        "amax_width8@S": {"id": "amax_width8@S", "status": "mismatch", "max_abs": 1.5, "category": "reduction"},
        "pad2d_border@D": {"id": "pad2d_border@D", "status": "mismatch", "max_abs": 2.485, "category": "layout"},
    }
    summary = rollup.analyze(ids, records, [{"profile": "all-on", "src_hash": "abc"}])
    check("rollup: 状态计数", summary["status"].get("ok") == 3 and summary["status"].get("mismatch") == 4)
    check("rollup: 失败按签名归并", summary["errors"].get("device_sync_timeout") == 1
          and summary["errors"].get("aicore_507015") == 1 and summary["errors"].get("ascendc_compile") == 1)
    clusters = summary["mismatch_clusters"]
    check("rollup: mismatch 四簇", set(clusters) == {"hardshrink边界", "gelu/tanh近似", "归约宽度@S", "pad边界"},
          str(set(clusters)))
    check("rollup: all 与 clean 拉开差距", summary["perf_all"]["n"] == 3 and summary["perf_clean"]["n"] == 1,
          json.dumps({"all": summary["perf_all"].get("n"), "clean": summary["perf_clean"].get("n")}))
    markdown = rollup.render_markdown(summary)
    check("rollup: markdown 含关键节", "## 2 失败分类" in markdown and "torch" in markdown)
    check("rollup: 空记录不炸", rollup.analyze([], {}, [])["total"] == 0)


def test_gate() -> None:
    good = (
        'extern "C" __global__ __vector__ void my_kernel(GM_ADDR x, int n) {\n'
        "  LocalTensor<float> buf;\n"
        "  int i = 0;\n"
        "  for (int j = 0; j < n; ++j) { i += j; }\n"
        "}\n"
        'extern "C" int launch_my() { my_kernel<<<1, 1>>>(x, n); return 0; }\n'
    )
    check("gate: 正常产物通过", [f for f in ascendc_gate.check_source(good) if f.severity == "error"] == [])

    bad_launch = good.replace("my_kernel<<<", "other_kernel<<<")
    rules = {f.rule for f in ascendc_gate.check_source(bad_launch) if f.severity == "error"}
    check("gate: launch/定义名不一致被抓起", "launch_without_definition" in rules)

    shadow = good.replace("LocalTensor<float> buf;", "LocalTensor<float> n;")
    rules = {f.rule for f in ascendc_gate.check_source(shadow) if f.severity == "error"}
    check("gate: 形参与顶层局部同名被抓起", "param_shadow" in rules)

    placeholder = good.replace("int i = 0;", "int i = @GAMMA_SCALE@;")
    rules = {f.rule for f in ascendc_gate.check_source(placeholder) if f.severity == "error"}
    check("gate: 占位符未替换被抓起", "unresolved_placeholder" in rules)

    unbalanced = good.replace("}\n", "", 1)
    rules = {f.rule for f in ascendc_gate.check_source(unbalanced) if f.severity == "error"}
    check("gate: 花括号不配平被抓起", "unbalanced_braces" in rules or "unterminated_kernel" in rules)

    host = good.replace("int i = 0;", "int i = std::numeric_limits<int>::max();")
    findings = ascendc_gate.check_source(host)
    check("gate: 宿主机符号只是 warning", any(f.rule == "host_symbol_in_kernel" and f.severity == "warning" for f in findings)
          and not [f for f in findings if f.severity == "error"])

    comments = good.replace("int i = 0;", "// @NOT_A_PLACEHOLDER@\n  int i = 0;")
    check("gate: 注释里的 @...@ 不算", [f for f in ascendc_gate.check_source(comments) if f.rule == "unresolved_placeholder"] == [])


def test_fallback_capture() -> None:
    import os

    from bench import runner

    old_stderr = sys.stderr
    sys.stderr = io.StringIO()
    try:
        with runner._stderr_capture() as captured:
            os.write(2, b"CAUTION: The operator 'aten::fmin.out' is not currently supported on the NPU backend and will fall back to run on the CPU.\n")
        hint = runner._fallback_hint(captured.get("text", ""))
    finally:
        sys.stderr = old_stderr
    check("runner: 兜底告警能被 fd 2 捕获到", "fall back to run on the CPU" in hint)


def test_forms() -> None:
    from bench import forms

    cells = forms.load_manifest(PACK / "bench" / "manifest.json")
    payload = forms.analyze(cells)
    check("forms: 1124 个算子全部归类", payload["unknown"] == [] and payload["operators"] == 1124,
          f"unknown={payload['unknown'][:5]} ops={payload['operators']}")
    check("forms: 形态数 8–25", 8 <= len(payload["forms"]) <= 25, str(len(payload["forms"])))
    check("forms: 激活变体被去重", len(forms.ACTIVATIONS) == len(set(forms.ACTIVATIONS)))
    check("forms: hardshrink 后缀被解析成变体",
          forms.classify("add_layer_norm_hardshrink", "fused/general")[0] == "fused_norm"
          and forms.classify("add_layer_norm_hardshrink", "fused/general")[2] == "hardshrink")
    check("forms: mm_relu 归 fused_contraction、mm 归 contraction",
          forms.classify("mm_relu", "linear")[0] == "fused_contraction"
          and forms.classify("mm", "linear")[0] == "contraction")
    check("forms: gate 的三组合被区分",
          {forms.classify(f"gate_relu_{c}", "fused/general")[1] for c in ("mul", "add_mul", "mul_add")}
          == {"gate×mul", "gate×add_mul", "gate×mul_add"})


def test_contracts() -> None:
    from bench import contracts, forms

    cells = forms.load_manifest(PACK / "bench" / "manifest.json")
    data = contracts.analyze(cells)
    check("contracts: 16 个形态都有基础契约",
          len(data["forms"]) == 16 and set(data["forms"]) <= set(contracts.FORM_CONTRACTS))
    check("contracts: 每个算子都有契约",
          sum(entry["ops"] for entry in data["forms"].values()) == 1124)
    hardshrink = contracts.contract_for("add_layer_norm_hardshrink", "fused/general")
    check("contracts: hardshrink = 不连续 + 边界精确 + 禁近似",
          hardshrink["flags"].get("discontinuous") is True
          and hardshrink["flags"].get("boundary_exact") is True
          and hardshrink["flags"].get("approx_allowed") is False)
    gelu = contracts.contract_for("add_layer_norm_gelu", "fused/general")
    check("contracts: gelu = 允许近似且带误差界",
          gelu["flags"].get("approx_allowed") is True and bool(gelu["approx_bound"]))
    width = contracts.contract_for("amax_width8", "reduction")
    check("contracts: width 变体带 width_contract", width["flags"].get("width_contract") is True)
    pad = contracts.contract_for("pad2d_border", "layout")
    check("contracts: pad 边界精确", pad["flags"].get("boundary_exact") is True)
    dropout = contracts.contract_for("dropout", "pointwise")
    check("contracts: dropout 是随机语义",
          dropout["flags"].get("stochastic") is True and dropout["flags"].get("deterministic") is False)
    check("contracts: 分解条款可按族取到",
          "layer_norm" in contracts.contract_for("add_layer_norm_relu", "fused/general")["decomposition"]
          and "bias" in contracts.contract_for("fused_gemm_bias_relu", "fused/general")["decomposition"])
    markdown = contracts.render_markdown(data)
    check("contracts: markdown 含旗标表", "accumulation_order_sensitive" in markdown)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        test_journal(root)
        test_scheduler(root)
        test_worker_probe_exit(root)
        test_driver_ids_file(root)
        test_rollup(root)
        test_gate()
        test_fallback_capture()
        test_forms()
        test_contracts()
    if FAILURES:
        print(f"\n{len(FAILURES)} 项失败：{FAILURES}")
        return 1
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
