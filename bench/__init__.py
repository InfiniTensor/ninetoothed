"""ntbench —— 九齿中期冲刺的测量仪表（manifest / runner / roofline / report）。

设计约束：
1. 只依赖 `ntops.lab` 的 spec（`make_inputs` / `run_pytorch`）与 `ninetoothed` 的产物；
2. 同一个 manifest 在 6+ 个平台上跑，禁止"每个平台一套形状"；
3. 无 GPU 也能用：`build-manifest` 在 CPU 上跑（导入 spec 时把 `make` 打桩，不编译）。

子命令见 `python -m bench.cli --help`。
"""

__version__ = "1.0.0"
