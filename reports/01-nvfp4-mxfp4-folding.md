# 实验报告 01：NVFP4 权重 Scale 分布分析与无损折叠为原生 MXFP4

## 1. 背景与问题

在 `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` 的初版 `sm_121a` `mxf4nvf4` 移植中，9 组 MoE 单元测试与参考实现均满足 `cos=1.000000`，但端到端实测呈现两项可量化开销：
- 单节点 `.dsw` 权重文件为 76.34 GiB（相比原生 MXFP4 的 72.38 GiB 多出 3.96 GiB）；
- 单行 `k=1` Decode（解码）步耗时为 19.56 ms（相比原仓 MXFP4 基线 18.0 ms 多出约 1.5 ms）。

原因在于 NVFP4 每 16 个权重存储 1 字节 `ue4m3` 缩放因子（0.5625 B/weight），而原仓 MXFP4 每 32 个权重存储 1 字节 `ue8m0` 且加载时经 1-bit `scale_code` 压缩至等效约 0.504 B/weight。

## 2. 全量穷举验证

对 checkpoint 全部 40 层 × 384 专家 × 3 矩阵（46,080 个张量、16,986,931,200 个 32-element 块）执行多线程 C++ 全量扫描：

| 检查项 | 异常计数 | 说明 |
|---|---:|---|
| 非零尾数 `m != 0` | 0 | 所有 `ue4m3` 均为纯 2 的幂次 |
| 相邻 16-element scale 不等 `s[2i] != s[2i+1]` | 0 | 实际缩放粒度为 32 元素 |
| 非 2 的幂次 `weight_scale_2` | 0 | 全部为精确 $2^{e_2}$ |
| 折叠后 `ue8m0` 越界 `[0, 254]` | 0 | 99.906% 落在 `{120, 121}` |

## 3. 无损等价证明

对任意 32 元素块，设其 `ue4m3` 字节为 $a = (e \ll 3) \mid 0$（$a \neq 0$），张量级标量 `weight_scale_2` 为 $s_2 = 2^{e_2}$，则反量化有效缩放因子满足恒等式：

$$s_{\mathrm{eff}} = \mathrm{ue4m3}(e, 0) \times s_2 = 2^{e - 7} \times 2^{e_2} = 2^{e - 7 + e_2} \equiv \mathrm{ue8m0}(e - 7 + e_2 + 127)$$

权重 nibble（`e2m1x2`）与分块布局 `L3` 保持逐字节不变，故反量化后的每个浮点权重值与折叠前在数学上完全相同，不存在任何舍入或近似误差。

## 4. 工程实现与实测结果

- 工具实现：[`dsw_fold_mxfp4`](../ds41f-4xgx10-switchless/engine/weights/fold_mxfp4.cpp)，在四节点本地 NVMe 上以 `O_DIRECT` 并行执行原位折叠，四节点总耗时 44 s（含 GPU 侧 `dsw_load --verify-crc` 校验）。
- 显存与编码：单节点权重由 76.34 GiB 降至 72.38 GiB，自动启用 1-bit `scale_code`（579.4 MiB，97.97% 覆盖率）。
- 性能对照（结合 v2.8 参数组，`tools/bench/bench.py`，4× DGX Spark 无交换机双轨 200G 环）：
  - 单用户 Chat / Code：`84.5 / 112.0` → **`86.6 / 153.0 tok/s`**
  - 4 / 8 / 16 路并发（`distinct`）：4 路 `141.1` → **`237.1 tok/s`**；8 路 **`335.5 tok/s`**；16 路 **`404.3 tok/s`**（`copies 16`: **`460.9 tok/s`**）
  - 6-row DSpark 验证步：`34.8–35.9 ms` → **`32.85–33.70 ms`**
- 回退保证：完整保留 `Layout::L4` 与 `sm_121a` `mxf4nvf4` 核函数，若未来遇到非 2 幂 NVFP4 权重，`dsw_fold_mxfp4` 会中止折叠，引擎自动走原生 NVFP4 路径。
