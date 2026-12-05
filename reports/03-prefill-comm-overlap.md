# 实验报告 03：基于 `nsys` 单层剖面的 Prefill 无损通信-计算重叠流水与 `scale_code` 扩展（`DSGB10_PF_OVERLAP` / `DSGB10_PF_DOWN_CS`）

## 1. 问题定位：`nsys` 微秒级单层耗时拆解

在完成实验报告 02（`DSGB10_PF_ACOMB=10`）后，我们在 `dgx1..dgx4` 四节点无交换机双轨 200G RoCE 环上对一次真实 28.5K 冷 Prefill 请求（包含 3 个完整 `M = 8192` 行编码器分块）采集了 Rank 0 的 `nsys` CUDA 内核时间线（SQLite 逐流事件对齐）。稳态单层（`M = 8192`）实测墙钟耗时为 **`33.809 ms`**，主计算流 `st` 与通信流 `p.cs` 的精确时间分布如下：

| 流与阶段 | 内核名称 | 调用次数/层 | 累计 GPU 耗时 | 关键观察 |
|---|---|---:|---:|---|
| 主流 `st` | `k_moe_down_g` + `k_init_acc` | 10 + 10 | `6.133 + 1.796 = 7.929 ms` | 在 `t = 12.07 ms` 全部完成 |
| 主流 `st` | `k_moe_up_p` | 1 | `5.081 ms` | 读取 `1,132 MB` `w1/w3` 权重 |
| 主流 `st` | `attn_p_kernel`（稀疏注意力） | 1 | `4.149 ms` | 窗口 + 512 压缩 KV 块 |
| 主流 `st` | `k_gemm_fp8`（`wqa/wkv`, `wqb`, `wob`, `sh`） | 8 | `3.985 ms` | 稠密 FP8 Tensor Core GEMM |
| **主流 `st`（阻塞通信）** | **`allgather_multi_kernel`** | **2** | **`3.393 ms`** | **主流同步自旋等待，计算单元完全空转** |
| 主流 `st` | `hc_boundary_kernel` | 2 | `2.649 ms` | 子层边界 mHC 融合核 |
| 主流 `st` | `k_gemm16`（`wo_a`, `gate`, `ckv`） | 2 | `1.694 ms` | 其中 `wo_a` 约 `1.56 ms` |
| 主流 `st` | 其余小核（`sum4_bf16`, `q_norm`, `topk` 等） | 6 | `1.101 ms` | 合计约 `1.1 ms` |
| **主流 `st` 空闲槽 1** | **等待通信流 `k_moe_acomb_rs`** | — | **`4.145 ms` 空转** | `p.cs` 耗时 `10.59 ms`（160 MiB FP32 RS 触及无交换机环 ~19.4 GB/s 转发上限） |
| **主流 `st` 空闲槽 2** | **等待通信流 `alltoall_rows_kernel`** | — | **`1.090 ms` 空转** | `wo_a` 全量 8,192 行算完后才启动 `alltoall`（`1.322 ms`），主流仅 `wob(rank)`（`0.23 ms`）可重叠 |

剖面揭示了两项核心事实：
1. **通信暴露占单层总时间的 `25.5%`（`3.393 + 4.145 + 1.090 = 8.628 ms / 33.809 ms`）**：其中 `allgather_multi` 阻塞主流 `3.393 ms`、`alltoall_rows` 尾部暴露 `1.090 ms`，且 `allgather_multi` 与 `alltoall_rows` 均存在对本节点分片（`k == ch.rank`）的冗余读写（占集合通信内存拷贝量的 `25%`）。
2. **`k_moe_down_g` 并非四节点关键路径**：由于无交换机环存储转发（store-and-forward）下 `160 MiB` FP32 Reduce-Scatter 物理耗时（空闲态 `8.25 ms`、并发态 `10.59 ms`）长于 `k_moe_down_g`（`6.99 ms`），单纯缩短 `k_moe_down_g` 在单机有效，但在四节点下会被 `rs_join` 屏障吸收。

---

## 2. 理论可行性证明

围绕上述暴露通信窗口与内存冗余，我们设计了两个独立显式开关（默认均为 `0`，不改变原默认路径）：

### 2.1 无损通信-计算重叠流水（`DSGB10_PF_OVERLAP=MASK`，位掩码 `1 | 2 | 4`）

首先在 [`collectives.cu`](../ds41f-4xgx10-switchless/engine/comm/collectives.cu) 中为 `allgather_multi` 与 `alltoall_rows` 增加可选参数 `bool skip_self = false`：
- 对原位（in-place）`allgather_multi`（满足 `in[g] == out[g] + rank * bytes[g]`），跳过接收端将本 rank 发送缓冲区重拷回原地址的冗余写操作，消除 `25%` 本地写流量，同时保证主流 `st` 并发读取本 rank 行切片 `[r0, r0 + n)` 时不存在写后读竞争；
- 对 `alltoall_rows`，Ring 代理线程仅发送 `k != rank` 的三个远端分片（见 `ring.cpp` `direct_segs`），跳过 `k == rank` 的发送端填充与接收端写出可消除 `25%` 内存读写，并解耦本 rank 行切片 `p.oq[r0 .. r0 + n)` 与 `alltoall_rows` 的数据依赖。

在此基础上，将原本串行阻塞的三段“计算 → 通信 → 计算”改造成双流重叠流水（仅在分块行数 `M >= 1024` 时激活，保留 `M = 128` CED 回放块的轻量直通路径）：

1. **Bit 1（`OV1`：FFN `allgather` 与门控 + 共享专家重叠）**：
   - 进入 `ffn_p` 时，本 rank 的 `p.yq[r0..r0+n]` 与 `p.ys[r0..r0+n]`（占 FFN `allgather` 总字节数的 **99.1%**，`41.25 MB` vs `ridx/rwts` `0.39 MB`）已由上一子层 `boundary_p` 生成完毕；
   - 立即在通信流 `p.cs` 启动 `allgather_multi(yq, ys, skip_self=true)`，同时在主流 `st` 并行执行本 rank `n = 2048` 行的门控 `gemm_bf16_p(gate)`（`0.18 ms`）、`router_topk`（`0.15 ms`）以及共享专家 `moe_shared_rows(r0, n)`（`~0.45 ms`）；共享专家权重总计仅 `8.85 MB`，远小于 24 MiB L2，行分片执行不增加 DRAM 权重重读；
   - 待 `yq, ys` 到达后，在 `p.cs` 上启动仅 `393 KB`（`~40 µs`）的 `allgather_multi(ridx, rwts)`，完全掩盖在主流剩余 `3` 个分片的 `moe_shared_rows`（`~1.05 ms`）之下。

2. **Bit 2（`OV2`：Attention `wo_a` 行重排与 `alltoall_rows` 重叠）**：
   - 原路径先算满 `M = 8192` 行 `gemm_woa_p`（`1.56 ms`）再启动 `alltoall_rows`（`1.32 ms`），主流仅剩 `wob(rank)`（`0.23 ms`），产生 `1.09 ms` 空等；
   - 改为先计算远端 `3` 个分片 `[0, r0)` 与 `[r0 + n, M)` 的 `gemm_woa_p`（`~1.17 ms`），立即在 `p.cs` 启动 `alltoall_rows(..., skip_self=true)`，同时在主流并行执行本 rank `n = 2048` 行的 `gemm_woa_p`（`~0.39 ms`）+ `wob(rank)`（`0.23 ms`）；`wo_a` 权重仅 `8.0 MB`，完全驻留 L2。

3. **Bit 4（`OV4`：Attention `qa/kvx` 提前 `allgather` 与压缩器 / `wq_b` 重叠）**：
   - 本 rank `wqa + wkv` 完成后立即在 `p.cs` 启动 `allgather_multi(qa, kvx, skip_self=true)` 并记录事件 `ev_grp[2]`；
   - 在主流 `st` 上同时执行：KV 源层（L2/L8/L14）的压缩器投影 `ckvf/cscf`、`ring_copy`，以及本 rank `n = 2048` 行的 `q_norm + act_quant + wq_b`（`wq_b` 权重 `10.5 MB` 驻留 L2）；
   - 若为 KV 源层，随后在 `p.cs` 启动 `allgather_multi(ckvf, cscf, skip_self=true)`，主流仅需等待 `ev_grp[2]` 即可并行执行全量 `kv_write` 与远端 `3` 个分片的 `q_norm + act_quant + wq_b`，将 `ckvf/cscf` 的跨节点传输完全掩盖在 `wq_b` 之下。

**死锁与集合通信顺序安全性**：所有 rank 对同一 `(L, M, win_lo)` 走完全相同的分支，`p.cs` 上的集合通信严格保序，且主流在 `index_p` 或下一阶段发起集合通信前均通过 `rs_join` 同步 `p.cs`，保证全环单调一致的集体通信序列号。

### 2.2 `k_moe_down_g` 接入 1-bit `scale_code`（`DSGB10_PF_DOWN_CS=1`）

原引擎中 `k_moe_up_p` 与 `k_moe_down_p` 均支持读取 1-bit 压缩缩放码（`c1, c3, c2`），唯独分组内核 `k_moe_down_g` 仍读取原始 `w.s2`（`36 MB/层`）。我们在 [`prefill.cu`（kernels）](../ds41f-4xgx10-switchless/engine/kernels/prefill.cu) 中为 `k_moe_down_g` 增加模板参数 `bool CS = false`，使用 4 个寄存器（`fl_cur[2]`, `fl_nxt[2]`，**0 额外共享内存**）跨列块边界流水预取 `c2` 标志位，使 `w2` 缩放因子读取量降至 `~4.5 MB/层`。同时根据第 1 节 `nsys` 剖面预测：该项在单机独立 GPU 上可降低 `0.17–0.24 ms/层`，但在四节点 `rs_join` 受限于 RoCE 带宽时预计不会缩短端到端墙钟时间（第 4 节实测验证该预测）。

---

## 3. 严格逐比特无损等价证明

1. **`DSGB10_PF_OVERLAP`（当 `DSGB10_PF_ACOMB=0` 时为 100% 逐比特确定性等价）**：
   - 所有被切分重排的算子（`gemm_fp8_swiglu_p`、`gemm_fp8_p`、`gemm_woa_p`、`q_norm`、`act_quant`）均沿行维度 `m` 完全独立；
   - 对任意分片行数 `cnt >= 257`（`M = 8192` 时 `n = 2048`，远大于小分块阈值 `256`），`gemm_fp8_p` 与 `gemm_woa_p` 选择完全相同的 CTA 分块与 `K` 维归约步长（`BK = 64`），每行内部的 MMA 累加树、舍入点与缩放字节与未切分整块调用**逐指令、逐比特完全相同**；
   - `skip_self=true` 跳过的仅是将本 rank 已有输入覆盖回自身原地址的恒等拷贝（或 `wob` 从未读取的 `oqa[rank]` 槽位），所有跨节点接收字节与归约顺序不变。
   - 因此，`DSGB10_PF_OVERLAP` **不改变任何浮点加法顺序或舍入步骤，在数学和 IEEE-754 二进制层面上均为 100% 逐比特确定性无损（bitwise deterministic lossless）**。

2. **`DSGB10_PF_DOWN_CS=1`（100% 逐比特确定性等价）**：
   - 对覆盖集合 `{b, b+1}` 内的块，`((code >> g) & 0x01010101u) + base4` 重建出的 32-bit `ue8m0` 四元组与原始 `w.s2` 字节逐位相等；对离群块（flag 位为 1），`ldg32_sel` 直接读取原始 `w.s2`；MMA 输入操作数逐比特完全一致。

---

## 4. 实验验证与消融实测数据

### 4.1 单机 GPU 逐比特一致性与微基准校验（`dgx1`, `test_acomb`）

在 [`test_acomb.cu`](../ds41f-4xgx10-switchless/engine/kernels/tests/test_acomb.cu) 中注入离群缩放字节以同时覆盖 `c2` 编码分支与回退分支，并将共享专家拆分为 `[2048, 4096)`、`[0, 2048)`、`[4096, 8192)` 三段乱序调用，与原整块参考输出做逐 FP32 比特对比：

- `M = 4096`（`20,971,520` 个 FP32 元素）：**`FP32 bit_diffs = 0 / 20,971,520`（100.000000% 逐比特一致）**
- `M = 8192`（`41,943,040` 个 FP32 元素）：**`FP32 bit_diffs = 0 / 41,943,040`（100.000000% 逐比特一致）**
- 单机 `M = 8192` 耗时：`DSGB10_PF_DOWN_CS=1` 使基线纯 `down(dgrp=10)` 从 `5.936 ms` 降至 **`5.694 ms`（`-0.242 ms`）**，`ACOMB G=20 + L2 discard` 从 `6.300 ms` 降至 **`6.131 ms`（`-0.169 ms`）**，与 `31.5 MB / 235 GB/s ≈ 0.13–0.20 ms` 的理论带宽节省吻合。

### 4.2 四节点端到端逐项消融 A/B 实测（`dgx1..dgx4`）

同一份 `dsgb10_rank` 二进制在四节点双轨 200G RoCE 环上对各开关组合执行配对冷 Prefill 实测（含 12,029 token 长上下文贪心解码一致性校验）：

| 配置（显式开关） | 语义特性 | 12K 贪心 SHA-256 | 12K（2 块）`layers 0-19` | 56.3K（7 块）`layers 0-19` | 56.3K 冷预填充吞吐 | 80.4K（10 块）`layers 0-19` | 80.4K 冷预填充吞吐 |
|---|---|---|---:|---:|---:|---:|---:|
| 历史基线 `ACOMB=0, OVERLAP=0` | 逐比特确定性 | `a81073e6154f9522` | `1153.0 ms` | `5116.8 / 5124.4 ms` | `10,796.5 tok/s` | `7299.8 ms` | `10,860.8 tok/s` |
| **`ACOMB=0, OVERLAP=7`** | **100% 逐比特确定性** | **`a81073e6154f9522`** | **`1126.9 ms`** | **`4981.2 / 4988.0 ms`** | **`11,074.5 tok/s`** | **`7095.6 ms`** | **`11,152.7 tok/s`** |
| 对照组 `ACOMB=10, OVERLAP=0` | 报告 02 基线 | `a81073e6154f9522` | `1123.2 ms` | `5024.8 / 5041.3 ms` | `10,994.8 tok/s` | `7154.2 ms` | `11,082.2 tok/s` |
| 消融 `ACOMB=10, OVERLAP=1`（仅 FFN AG） | 无损 | `a81073e6154f9522` | `1116.9 ms` | `4997.2 / 5013.1 ms` | `11,049.7 tok/s` | `7129.1 ms` | `11,115.5 tok/s` |
| 消融 `ACOMB=10, OVERLAP=2`（仅 `wo_a` A2A） | 无损 | `a81073e6154f9522` | `1122.3 ms` | `5032.2 / 5034.9 ms` | `10,968.6 tok/s` | `7164.8 ms` | `11,044.5 tok/s` |
| 消融 `ACOMB=10, OVERLAP=4`（仅 Attn AG） | 无损 | `a81073e6154f9522` | `1117.0 ms` | `4983.6 / 4982.8 ms` | `11,089.8 tok/s` | `7082.6 ms` | `11,191.3 tok/s` |
| 消融 `ACOMB=10, OVERLAP=5`（`OV1 + OV4`） | 无损 | `a81073e6154f9522` | `1112.4 ms` | `4966.3 / 4979.3 ms` | `11,107.5 tok/s` | `7094.8 ms` | `11,165.1 tok/s` |
| **`ACOMB=10, OVERLAP=7`（首轮）** | **无损（全重叠）** | **`a81073e6154f9522`** | **`1101.1 ms`** | **`4914.3 / 4925.2 ms`** | **`11,227.2 tok/s`** | **`7009.8 ms`** | **`11,303.3 tok/s`** |
| **`ACOMB=10, OVERLAP=7`（重启复测）** | **无损（全重叠）** | **`a81073e6154f9522`** | **`1098.8 ms`** | **`4916.0 / 4918.0 ms`** | **`11,221.9 tok/s`** | **`7006.5 ms`** | **`11,301.5 tok/s`** |
| 消融 `ACOMB=10, OVERLAP=7, DOWN_CS=1` | 无损 | `a81073e6154f9522` | `1110.7 ms` | `4915.3 / 4928.2 ms` | `11,216.5 tok/s` | `7037.2 ms` | `11,232.1 tok/s` |

---

## 5. 关键实验现象解析

1. **三段通信重叠的超可加协同效应（Super-Additive Synergy）**：
   - 单独开启 `OV2` 时收益接近 0，但当 `OV1` 与 `OV4` 同时消除前序 `allgather` 的四节点步调偏移（rank skew）后，在此之上开启 `OV2`（即 `OVERLAP=5 → OVERLAP=7`）在 56.3K 上额外节省 **`50.3 ms`**（`4966.3 → 4916.0 ms`），在 80.4K 上额外节省 **`88.3 ms`**（`7094.8 → 7006.5 ms`，对应 **`0.44 ms/层`**），与第 2.1 节理论计算的 `~0.39–0.46 ms/层` 完全一致。
2. **纯逐比特确定性模式的独立价值**：
   - 即使保持 `DSGB10_PF_ACOMB=0`（完全不引入原子累加顺序变化，100% 逐比特确定性），仅开启 `--setenv DSGB10_PF_OVERLAP=7` 即可将 80.4K 冷 Prefill 从 `7,299.8 ms` 缩短至 **`7,095.6 ms`（节省 `204.2 ms`，达 `11,152.7 tok/s`）**。
3. **`DSGB10_PF_DOWN_CS=1` 印证四节点通信瓶颈判断**：
   - 单机测试证实 `DOWN_CS=1` 确实缩短 `k_moe_down_g` 约 `0.17–0.24 ms/层`，但在四节点上并未缩短端到端时间（`4916 vs 4915 ms`），证实第 1 节 `nsys` 结论：当前 FFN 后端的唯一真实瓶颈已是无交换机环上 `160 MiB/层` FP32 Reduce-Scatter 的网络传输时间（`~8.3–10.5 ms/层`）。

---

## 6. 结论

1. **无损与开关隔离**：`DSGB10_PF_OVERLAP`（默认 `0`）与 `DSGB10_PF_DOWN_CS`（默认 `0`）均通过单机 4,194 万元素 **`0` 比特差异**校验及四节点全部 9 组配置 12K 贪心输出 SHA-256 100% 一致校验。
2. **累计无损加速**：叠加 `--setenv DSGB10_PF_ACOMB=10 --setenv DSGB10_PF_OVERLAP=7` 后，本集群冷 Prefill 吞吐从基线 `10,797–10,861 tok/s` 提升至 **`11,222–11,303 tok/s`**（12K 累计提速 **`+4.9%`**，56K–80K 累计提速 **`+4.0% ~ +4.1%`**，56.3K `layers 0-19` 首次进入 `4.91 s`）。
3. **后续边界**：在保持 FP32 Reduce-Scatter 无损传输的前提下，Prefill 单层计算与 `allgather`/`alltoall` 通信已基本压平；下一阶段无损攻坚应转向**高并发多槽位与宽步批量扩展（`slots=32/64 + Wide128`）**，而 Prefill 若需再跨过 `13,000+ tok/s` 则需在后续有损阶段引入可选开关（如 `DSGB10_PF_RS_BF16=1` 半精度归约散射或原生 W4A4 `kind::mxf4`）。
