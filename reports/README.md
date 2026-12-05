# 实验报告索引

本目录记录本分支在 4× NVIDIA DGX Spark（GB10, `sm_121a`）无交换机双轨 200G RoCE 环上的架构分析、理论推导、无损等价证明与实测数据。

<p align="center"><img src="../assets/progress-decode.svg" alt="Commit-by-commit decode performance progression" width="100%"></p>
<p align="center"><img src="../assets/progress-prefill.svg" alt="Commit-by-commit prefill performance progression" width="100%"></p>

| 编号 | 报告 | 类型 | 状态 | 核心结论 |
|---|---|---|---|---|
| 01 | [NVFP4 权重 Scale 分布分析与无损折叠为原生 MXFP4](01-nvfp4-mxfp4-folding.md) | 权重格式 / 带宽优化 | 已验证并合入 | 全量 46,080 张量（169.87 亿块）0 例外折叠，每节点省 3.96 GiB 显存并激活 97.97% 1-bit `scale_code` |
| 02 | [Prefill FFN `moe_down` 片上原子累加与 `combine-RS` 融合（`DSGB10_PF_ACOMB`）](02-prefill-fused-acomb.md) | 无损系统架构优化 | 已验证并合入（默认关闭，可选开启） | 单机 `M=8192` 降耗 31.6%（`rel_L2=3.04e-10`），4 节点端到端 12K 贪心 100% 一致、80K 冷预填充达 10,989 tok/s |
| 03 | [基于 `nsys` 单层剖面的 Prefill 无损通信-计算重叠流水（`DSGB10_PF_OVERLAP`）](03-prefill-comm-overlap.md) | 无损系统架构优化 | 已验证并合入（默认关闭，可选开启） | 消除 `allgather/alltoall` 25% 自拷贝并三段重叠计算，单机 4,194 万元素 0 比特差异，80K 冷预填充达 11,303 tok/s（累计 +4.1% ~ +4.9%） |
| 04 | [多用户并发解码无损扩容与 `Wide128` 宽步执行架构（`--slots <= 64` / `DSGB10_WIDE=128`）](04-wide128-slots64-decode.md) | 无损系统架构优化 | 已验证并合入（默认关闭，可选开启） | 扩容至 64 槽位与 128 行宽步并剥离有损 `OEA`，超 2,050 万项断言 0 失败，纯无损并发升至 `471.1 / 565.2 tok/s`（开有损 `OEA` 达 `537.5 / 637.5 tok/s`） |

## 跨 Commit 实测演进台账

| Commit | 里程碑说明 | 单用户 Chat (`c1`) | 单用户 Code (`c1`) | 无损并发峰值 `OEA=0` (`distinct / copies`) | 可选有损 `OEA=4,12,9` (`distinct / copies`) | 冷 Prefill (48K–56K / 80K–87K) |
|---|---|---:|---:|---:|---:|---:|
| `b5ae43e` | NVFP4 `Layout::L4` + `sm_121a` 原生内核（4 槽位） | 84.5 tok/s | 112.0 tok/s | 141.1 / — tok/s | — | 10,313 / 10,528 tok/s |
| `8ed6cbf` | `dsw_fold_mxfp4` 无损折叠 + 16 槽位 / `Wide64` | 86.6 tok/s | 153.0 tok/s | 348.9 / 412.3 tok/s | 404.3 / 460.9 tok/s | 10,797 / 10,861 tok/s |
| `889f693` | Prefill FFN 无损 `DSGB10_PF_ACOMB=10` 原子累加融合 | 86.6 tok/s | 153.0 tok/s | 348.9 / 412.3 tok/s | 404.3 / 460.9 tok/s | 10,957 / 10,989 tok/s |
| `6c5a9ab` | Prefill 无损双流通信-计算重叠 `DSGB10_PF_OVERLAP=7` | 86.6 tok/s | 153.0 tok/s | 348.9 / 412.3 tok/s | 404.3 / 460.9 tok/s | **11,227 / 11,303 tok/s** |
| `07bb74e` | 多用户并发无损扩容 `--slots <= 64` + `DSGB10_WIDE=128` | 86.6 tok/s | 153.0 tok/s | **471.1 / 565.2 tok/s** | **537.5 / 637.5 tok/s** | **11,227 / 11,303 tok/s** |
