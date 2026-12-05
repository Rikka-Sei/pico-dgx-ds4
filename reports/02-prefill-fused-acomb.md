# 实验报告 02：Prefill FFN `moe_down` 片上原子累加与 `combine-RS` 融合（`DSGB10_PF_ACOMB`）

## 1. 问题定位

在 8,192 行 CED（因果编码-解码）编码器分块（`M = 8192`, `kDim = 5120`, `kTopK = 6`）的冷 Prefill（预填充）路径中，原引擎在 `M > ~2500` 时关闭 L2 融合归约（`moe_prefill_fuses(M) == false`），采用以下两阶段流水线：

1. `k_moe_down_g`（在 `DSGB10_PF_TUNE=down` 下启用 `dgrp = 10`）将每个被选中专家的输出（共 `8192 × 6 = 49,152` 行，每行 5,120 个 BF16 元素）全量写入 DRAM 缓冲区 `w.dout`，产生 **`503.3 MB` 写流量**；
2. 随后高优先级通信流 `p.cs` 上的 `k_moe_combine_rs` 按 `pos_srt[m][0..5]` 间接索引，从 DRAM 中离散读回 6 份专家输出（**`503.3 MB` 读流量**）与共享专家输出 `w.shout`（`83.9 MB`），在寄存器内累加为 FP32 后拷入 Ring 发送缓冲区执行 Reduce-Scatter（归约散射）。

仅 `w.dout` 的中间落盘与回读就产生 **1,006.6 MB/层** 的 DRAM 流量。本实验设计、实现并验证了无损替代路径 `DSGB10_PF_ACOMB`：将 6 路专家输出与共享专家输出直接在 L2 缓存内以 FP32 原子累加合并，消除 `w.dout` 往返，并在 4× NVIDIA DGX Spark（GB10, `sm_121a`）集群上给出完整的数值等价性证明、单机微基准剖析与 4 节点端到端配对 A/B 实测。

---

## 2. 理论可行性证明

### 2.1 核心架构设计

将输出维度 `kDim = 5120` 划分为 $G$ 个列组（每组列数 $C_g = 5120 / G$，要求 $128 \mid C_g$，支持 $G \in \{4, 5, 8, 10, 20, 40\}$），并在已分配的 `w.dout`（`503.3 MiB`）工作区内零额外显存地复用 $G$ 个互不重叠的连续 FP32 累加切片 `acc[c]`，每片形状为 $[M, C_g]$：

1. **共享专家初始化与 L2 预热（`k_init_acc`）**：将当前列组的共享专家输出 `w.shout[0..M, col0..col0+C_g)` 转为 FP32 写入连续缓冲区 `acc[c]`；对 `w.shout` 使用 `L2::evict_first`，对 `acc[c]` 使用 `L2::evict_last`，以整行 128-byte 写分配直接预热 L2，避免后续原子加触发 DRAM 读所有权（Read-For-Ownership）拉取；
2. **合并原子写回（`k_moe_down_g<D, false, H, ACOMB=true>` / `k_moe_down_p<..., ACOMB=true>`）**：每个 CTA 仍沿用原内核的 MMA 计算与共享内存 `sO` BF16 舍入流程（复用已有 `__shared__ int sgrp[64]` 存放 `perm_tok`，增加 **0 字节** 共享内存，保持 2 CTA/SM 占用率不变）；在写回阶段，128 线程沿连续 128 列对 `acc[c][tok * C_g + col_off]` 执行 `atomicAdd`（经 SASS 校验编译为非阻塞 `ATOMG.E.ADD.STRONG.GPU PT, ...`），每个 warp 的 32 条 lane 恰好命中同一条 128-byte 对齐 L2 缓存行，实现 100% 合并访存；
3. **单流连续归约散射与 L2 丢弃（`k_moe_acomb_rs`）**：在通信流 `p.cs` 上直接从 `acc[c]` 按 `uint4`（16 字节）连续读入 Ring 发送缓冲区，每读完一条 128-byte 缓存行后执行 `discard.global.L2`，阻止已失效的脏 `acc[c]` 行回写 DRAM；随后按原固定 rank 顺序执行 `comm::sum4_f32` 并舍入为 BF16。

### 2.2 GB10 硬件参数与内存流量定量分析（`M = 8192`）

在 `dgx1` 上通过 `cudaDeviceGetAttribute` 实测 GB10（`sm_121a`）硬件参数如下：
- SM 数量：**48**
- L2 缓存总容量（`l2CacheSize`）：**24.00 MiB**
- 硬件持久 L2 上限（`maxPersistingL2CacheSize`）：**18.00 MiB**
- 单 SM 最大共享内存（`maxSharedMemoryPerMultiprocessor`）：**101,376 B（~99 KiB）**

当 `M = 8192` 时，各部分单层内存访问量随列组数 $G$ 的变化如下：
- `w2` 权重读取：每列块仅读一次，固定为 **570 MB/层**（多 tile 专家使用 `evict_normal`，单 tile 专家使用 `evict_first`）；
- `w.shout` 读取：固定为 **83.9 MB/层**；
- `w.dout` 读写：由 **1,006.6 MB/层** 降至 **0 MB/层**；
- 中间激活 `a.hq + a.hs`（`49,152 × 594 B = 29.2 MB`）：跨 $G$ 个列组启动共读取 $G \times 29.2\text{ MB}$（相对基准 $G = 4$ 增量为 $(G - 4) \times 29.2\text{ MB}$）；
- 单组累加切片 `acc[c]` 体积：$8192 \times (5120 / G) \times 4\text{ B} = 160 / G\text{ MiB}$；全部 $G$ 片总计固定为 `160 MiB < 503.3 MiB`，零额外显存且无流水竞争。

| 列组数 $G$ | 每组列数 $C_g$ | 单组 `acc[c]` 大小 | 相对 24 MiB L2 的驻留预期 | `a.hq + a.hs` 跨组读量 | 相对基线 `G=4` 的 `hq` 增量 |
|---:|---:|---:|---|---:|---:|
| 4 | 1280 | 40.0 MiB | 显著超出 L2，大量 DRAM 原子 RMW 溢出 | 117 MB | +0 MB |
| 5 | 1024 | 32.0 MiB | 超出 L2，明显溢出 | 146 MB | +29 MB |
| 8 | 640 | 20.0 MiB | 接近 24 MiB 上限，与多 tile `w2` 竞争 | 234 MB | +117 MB |
| **10** | **512** | **16.0 MiB** | **可驻留 L2（余 8 MiB 供 `w2` 复用）** | **292 MB** | **+175 MB** |
| **20** | **256** | **8.0 MiB** | **稳定驻留 L2（余 16 MiB 供 `w2` 复用）** | **584 MB** | **+467 MB** |
| 40 | 128 | 4.0 MiB | 稳定驻留 L2，但 `hq` 重读抵消全部收益 | 1,168 MB | +1,051 MB |

> **关键设计修正（L2 驱逐策略冲突）**：原 `k_moe_down_g` 对 `a.hq` 施加了 `pol_h = L2::evict_last`。在 `M = 8192` 下，`a.hq` 体积高达 `28.3 MiB`，强行钉入 24 MiB L2 会直接驱逐 `acc[c]`；而当 `ACOMB` 且单 CTA 覆盖整个列组（`gcb >= ncb`）时，每个 tile 的 `a.hq` 在本次 kernel 启动内仅读取一次。将 `pol_h` 改为 `L2::evict_first` 后，实测单机 `G = 10 / 20` 立刻提速 ~1.7–2.2 ms/层。

---

## 3. 无损与数值等价证明

### 3.1 算术定义对照

设第 $m$ 个 token 的第 $k \in \{0,\dots,5\}$ 个路由专家在当前 rank 上的 FP32 矩阵乘累加结果为 $y_{m,k}$，共享专家结果为 $y_{m,\mathrm{sh}}$，定义 $\mathrm{bf16}(\cdot)$ 为向 IEEE-754 BF16 最近偶数舍入。

- **原路径（`k_moe_down_g` + `k_moe_combine_rs`）**：
  $$S_m^{\mathrm{ref}} = \Big(\big(\dots(\mathrm{bf16}(y_{m,0}) \oplus \mathrm{bf16}(y_{m,1})) \oplus \dots \oplus \mathrm{bf16}(y_{m,5})\big) \oplus \mathrm{bf16}(y_{m,\mathrm{sh}})\Big)$$
  专家按 ID 升序在 FP32 中求和，随后四节点按固定 rank 顺序执行 `sum4_f32` 并舍入至 BF16。

- **本方案（`k_init_acc` + `k_moe_down_g<ACOMB>` + `k_moe_acomb_rs`）**：
  $$S_m^{\mathrm{new}} = \mathrm{bf16}(y_{m,\mathrm{sh}}) \oplus \bigoplus_{k \in \pi(0..5)} \mathrm{bf16}(y_{m,k})$$
  其中 $\pi$ 为 6 个路由专家完成原子加的任意排列，每个专家输出在累加前**同样先经过完全相同的 $\mathrm{bf16}(\cdot)$ 舍入**（`__bfloat162float(sO[r * LDO + tid])`），随后四节点按固定 rank 顺序执行 `sum4_f32` 并舍入至 BF16。

### 3.2 误差上界推导

参与求和的 7 个加数 $x_0, \dots, x_6$（均由精确 BF16 值提升至 FP32）逐比特完全相同，两条路径的唯一差异仅来源于 IEEE-754 FP32 加法的结合顺序。由 Higham 浮点求和经典误差界（unit roundoff $u_{\mathrm{fp32}} = 2^{-24} \approx 5.96 \times 10^{-8}$，$n = 7$ 项）：

$$\big|S_m^{\mathrm{new}} - S_m^{\mathrm{ref}}\big| \le 2 \gamma_6 \sum_{i=0}^{6} |x_i|, \qquad \gamma_6 = \frac{6 u_{\mathrm{fp32}}}{1 - 6 u_{\mathrm{fp32}}} \approx 3.58 \times 10^{-7}$$

而最终写入残差流前结果经 `pack_bf16x2` 舍入为 BF16（7 位尾数，单位舍入误差 $u_{\mathrm{bf16}} = 2^{-8} = 3.91 \times 10^{-3}$）。FP32 具有 23 位尾数，比 BF16 多出 16 位保护位（$65,536\times$ 精度裕度）。因此两条路径在 FP32 层的差异（$\sim 10^{-10}\text{–}10^{-7}$）比 BF16 量化步长小 4 至 7 个数量级，仅当真值恰好落在相邻 BF16 刻度的精确中点（half-ULP tie boundary）$\pm 10^{-7}$ 邻域内时，才可能产生 1 个 BF16 ULP 翻转。该方案不引入任何量化截断、近似或系统偏差，属于**算术等价（无损）系统优化**（默认关闭 `DSGB10_PF_ACOMB=0`，需要逐比特确定性时可保持默认路径）。

---

## 4. 实验验证与实测数据

测试代码见 [`ds41f-4xgx10-switchless/engine/kernels/tests/test_acomb.cu`](../ds41f-4xgx10-switchless/engine/kernels/tests/test_acomb.cu)，内核与流水线实现见 [`prefill.cu`（kernels）](../ds41f-4xgx10-switchless/engine/kernels/prefill.cu) 与 [`prefill.cu`（model）](../ds41f-4xgx10-switchless/engine/model/prefill.cu)。

### 4.1 单机 GPU 数值等价性校验（`dgx1`, E = 384, Zipfian 偏斜路由）

对比参考路径（`k_moe_down_g + k_moe_combine`）与 `ACOMB` 路径在全量输出元素上的误差统计（0 NaN）：

| 规模 $M$（总元素数） | 配置 | FP32 余弦相似度 (`cos_sim`) | FP32 相对 L2 误差 (`rel_L2`) | FP32 最大绝对误差 (`max_abs`) | 转 BF16 后逐比特一致率 | 差异元素数 / 最大 BF16 ULP |
|---|---|---:|---:|---:|---:|---:|
| `M = 4096`（20,971,520） | `G=4 / 5 / 8 / 10 / 20, dgrp=10` | **1.0000000000** | `2.88e-10 ~ 2.96e-10` | `1.192e-07`（1 FP32 ULP） | **100.000000%** | **0 / 0** |
| `M = 4096`（20,971,520） | `G=8, dgrp=0`（`k_moe_down_p`） | **1.0000000000** | `2.946e-10` | `1.192e-07` | **100.000000%** | **0 / 0** |
| `M = 8192`（41,943,040） | `G=4 / 5 / 8 / 10 / 20, dgrp=10` | **1.0000000000** | `3.02e-10 ~ 3.06e-10` | `1.192e-07`（1 FP32 ULP） | **99.999998%** | **1 / 1** |
| `M = 8192`（41,943,040） | `G=8, dgrp=0`（`k_moe_down_p`） | **1.0000000000** | `3.050e-10` | `1.192e-07` | **99.999998%** | **1 / 1** |

实测完全吻合第 3.2 节的理论预测：FP32 相对 L2 误差在 $3 \times 10^{-10}$ 量级，4,194 万个元素转 BF16 后仅 1 个恰好处于中点边界的元素相差 1 ULP。

### 4.2 单机 GPU 微基准耗时剖析（`dgx1`, 10 次运行中位数）

在独立单流 GPU 上对比 `moe_down` 与 `moe_down + combine` 耗时，同时定量隔离 `pol_h` 策略、`discard.global.L2` 以及 GB10 硬件持久 L2 窗口（`cudaAccessPolicyWindow`）的影响：

#### （a）`M = 4096`（`P = 24,576`）

| 方案 | 单层耗时（ms） | 相对 `down + combine` 基线 |
|---|---:|---:|
| 基线：`4× down(dgrp=10)` 仅算写 `w.dout` | `4.251` | — |
| **基线：`4× down(dgrp=10) + combine`** | **`5.954`** | **基准** |
| `ACOMB G=4`（`acc=20 MiB`）+ `L2 discard` | `5.051` | `-0.903 ms (+15.2%)` |
| `ACOMB G=5`（`acc=16 MiB`）+ `L2 discard` | `4.524` | `-1.429 ms (+24.0%)` |
| `ACOMB G=8`（`acc=10 MiB`）+ `L2 discard` | `3.817` | `-2.137 ms (+35.9%)` |
| **`ACOMB G=10`（`acc=8 MiB`）+ `L2 discard`** | **`3.689`** | **`-2.265 ms (+38.0%)`**（快于纯 `down` 0.56 ms） |
| `ACOMB G=20`（`acc=4 MiB`）+ `L2 discard` | `4.167` | `-1.787 ms (+30.0%)` |
| `ACOMB G=40`（`acc=2 MiB`）+ `L2 discard` | `5.484` | `-0.470 ms (+7.9%)` |

#### （b）`M = 8192`（`P = 49,152`，实际 CED 编码器块尺寸）

| 方案 | 单层耗时（ms） | 相对 `down + combine` 基线 | 关键观察 |
|---|---:|---:|---|
| 基线：`4× down(dgrp=10)` 仅算写 `w.dout` | `5.726 ~ 5.936` | — | 写入 `503 MB w.dout` |
| **基线：`4× down(dgrp=10) + combine`** | **`9.087 ~ 9.260`** | **基准** | 单流 `combine` 增加 ~3.34 ms |
| 基线：`4× down(dgrp=0, CS) + combine` | `9.552 ~ 9.907` | `-5.1%` | 1-bit scale code 但 `hq` 读 40 次 |
| `ACOMB G=4`（`acc=40 MiB`）+ `L2 discard` | `10.766` | `+1.678 ms (-18.5%)` | `acc` 超出 24 MiB L2，DRAM 原子 RMW 严重 |
| `ACOMB G=5`（`acc=32 MiB`）+ `L2 discard` | `10.047` | `+0.959 ms (-10.6%)` | 仍超出 24 MiB L2 |
| `ACOMB G=8`（`acc=20 MiB`）+ `L2 discard` | `8.080` | `-1.007 ms (+11.1%)` | 接近 24 MiB L2 上限 |
| `ACOMB G=10`（`acc=16 MiB`）无 `L2 discard` | `7.689` | `-1.398 ms (+15.4%)` | 跨组脏行回写 DRAM |
| **`ACOMB G=10`（`acc=16 MiB`）+ `L2 discard`** | **`7.151`** | **`-1.936 ms (+21.3%)`** | `discard` 省 0.54 ms/层 |
| `ACOMB G=20`（`acc=8 MiB`）无 `L2 discard` | `6.900` | `-2.187 ms (+24.1%)` | 留出 16 MiB L2 给多 tile `w2` |
| **`ACOMB G=20`（`acc=8 MiB`）+ `L2 discard`** | **`6.211`** | **`-2.876 ms (+31.6%)`** | 距纯 `down` 仅差 0.48 ms |
| `ACOMB G=40`（`acc=4 MiB`）+ `L2 discard` | `8.195` | `-0.893 ms (+9.8%)` | `hq` 读 40 次（1,168 MB）主导 |
| 负向对照：`ACOMB G=20` + 硬件 `PersistL2 (18 MiB)` | `9.166` | `+2.87 ms` 退化 | 静态划走 18 MiB 致多 tile `w2` 仅剩 6 MiB L2 |
| 负向对照：未改 `pol_h`（`hq` 仍 `evict_last`）`G=10 / 20` | `9.433 / 8.063` | 退化 `1.75 ~ 1.85 ms` | 28.3 MiB `hq` 将 `acc` 挤出 L2 |

### 4.3 四节点端到端配对 A/B 实测（`dgx1..dgx4` 双轨 200G RoCE 环）

全部配置使用同一份编译产物 `dsgb10_rank` 与完全一致的 v2.8 参数（1M 上下文、16 slots、折叠 MXFP4 权重、`DSGB10_PF_TUNE=hc,small,down`），每次请求带唯一随机前缀 nonce 确保 100% 冷 Prefill（跳过前缀缓存），同时运行 12,029 token 长上下文（经过完整 8,192 行编码器分块）的贪心解码（`temperature=0`, `max_tokens=96`）校验端到端输出一致性：

| 配置 | 12K 贪心输出 SHA-256（51 tok） | 12K（2 块）`layers 0-19` | 56.3K（7 块）`layers 0-19` | 56.3K 冷预填充吞吐 | 80.4K（10 块）`layers 0-19` | 80.4K 冷预填充吞吐 |
|---|---|---:|---:|---:|---:|---:|
| **基线 `ACOMB=0`（`G=4, RS=32`）** | `a81073e6154f9522` | `1153.0 ms` | `5116.8 / 5124.4 ms` | `10,796.5 / 10,781.6 tok/s` | `7299.8 ms` | `10,860.8 tok/s` |
| 基线对照 `ACOMB=0`（`G=4, RS=48`） | `a81073e6154f9522` | `1159.4 ms` | `5138.0 / 5149.9 ms` | `10,748.7 / 10,732.3 tok/s` | `7313.1 ms` | `10,833.9 tok/s` |
| `ACOMB=8, RS=8` | `a81073e6154f9522` | `1183.3 ms` | `5296.6 / 5307.3 ms` | `10,430.6 / 10,417.3 tok/s` | `7555.0 ms` | `10,490.5 tok/s` |
| `ACOMB=10, RS=8` | `a81073e6154f9522` | `1166.3 ms` | `5190.4 / 5201.1 ms` | `10,635.0 / 10,615.6 tok/s` | `7420.9 ms` | `10,671.5 tok/s` |
| `ACOMB=20, RS=8` | `a81073e6154f9522` | `1169.5 ms` | `5185.3 / 5193.2 ms` | `10,672.0 / 10,649.7 tok/s` | `7418.4 ms` | `10,693.7 tok/s` |
| `ACOMB=20, RS=16` | `a81073e6154f9522` | `1143.4 ms` | `5090.8 / 5106.5 ms` | `10,851.4 / 10,822.2 tok/s` | `7293.7 ms` | `10,866.6 tok/s` |
| `ACOMB=20, RS=48` | `a81073e6154f9522` | `1125.3 ms` | `5077.5 / 5078.8 ms` | `10,863.2 / 10,871.1 tok/s` | `7265.4 ms` | `10,888.8 tok/s` |
| `ACOMB=10, RS=48` | `a81073e6154f9522` | `1132.7 ms` | `5063.6 / 5073.7 ms` | `10,890.5 / 10,873.5 tok/s` | `7246.8 ms` | `10,933.5 tok/s` |
| **`ACOMB=20, RS=32`** | **`a81073e6154f9522`** | **`1128.0 ms`** | **`5039.0 / 5053.2 ms`** | **`10,957.4 / 10,936.7 tok/s`** | `7221.6 ms` | `10,977.2 tok/s` |
| **`ACOMB=10, RS=32`（最终默认 32 块复测）** | **`a81073e6154f9522`** | **`1128.3 ms`** | **`5043.6 / 5055.6 ms`** | **`10,956.7 / 10,931.1 tok/s`** | **`7211.8 ms`** | **`10,989.4 tok/s`** |

四节点 10 组运行中，12K 长上下文贪心解码输出全部为同一 SHA-256（`a81073e6154f9522`），逐字符完全一致；各节点空闲内存仍保持 `14–15 GiB`，首步解码延迟（`26.5–26.9 ms`）无任何退化。

---

## 5. 架构剖析：为什么单机 `-2.88 ms/层` 在 4 节点端到端收敛为 `-0.44 ~ -0.62 ms/层`

实测清楚揭示了单机离线剖析与 4 节点流水线之间的物理差异：

1. **基线通信流重叠已掩盖约 75% 的 `combine` 耗时**：在 4 节点端到端 `ffn_p` 中，基线 `k_moe_combine_rs` 运行在高优先级通信流 `p.cs` 上，与主计算流 `st` 的下一列组 `k_moe_down_g` 并发执行。单机串行测得的 `combine` 耗时（`3.34 ms/层`）在 4 节点实测中大部分已被 `k_moe_down_g`（`5.8 ms/层`）掩盖，真正暴露在关键路径上的仅是通信竞争与末尾 1 组 `combine-RS`。
2. **`M = 8192` 下 L2 容量与 `a.hq` 重读的物理守恒**：
   - 消除 `w.dout` 写流量固定节省 $6 \times M \times 5120 \times 2 = 61{,}440 M$ 字节（`503 MB`）；
   - 将 `a.hq + a.hs` 多读 $(G - 4)$ 次代价为 $(G - 4) \times 6 \times M \times 594 = (G - 4) \times 3{,}564 M$ 字节；
   - 在 `M = 8192` 时，为将 `acc` 压进 GB10 24 MiB L2，必须取 $G = 10$（`16 MiB`，额外读 `hq` `175 MB`）或 $G = 20$（`8 MiB`，额外读 `hq` `467 MB`），导致 `G = 20` 在主计算流上的绝对时间（`6.21 ms`）仍略高于纯 `down`（`5.80 ms`），收益主要来自释放了原本与主计算流争抢 503 MB DRAM 读带宽的 `k_moe_combine_rs` 以及更早启动 RoCE 归约流水。
   - 相比之下，在 `M = 4096` 分块（如 12K 请求的第 2 块）中，`G = 10` 即可使 `acc = 8 MiB` 且 `hq` 增量仅 `88 MB`，因此 12K 端到端收益比例更高（`+2.2%`）。
3. **通信流块数拐点**：`k_moe_acomb_rs` 需 `32 blocks` 才能打满 L2 至 RDMA 发送缓冲区的拷贝吞吐（`8 -> 32 blocks` 在 56K 上提速 `146 ms`；`48 blocks` 则因挤占主计算流 SM 反向变慢 `24 ms`），因此最终将 `moe_acomb_rs` 的默认块数设为 `32`（沿用 `pf_rsb()[1]`）。

---

## 6. 结论

1. **正确性与无损性**：数学上误差严格受限于 Higham FP32 求和结合律界（$\le 2\gamma_6 \sum |x_i|$），单机 4,194 万元素实测 `cos_sim = 1.0000000000`、`rel_L2 = 3.04e-10`、转 BF16 后 99.999998% 逐比特一致（最大差 1 ULP）；4 节点 12K 长上下文贪心解码输出逐字符 100% 一致。
2. **性能收益**：在零额外显存占用下，`--setenv DSGB10_PF_ACOMB=10`（默认 32 RS blocks）在 4 节点集群上取得稳定可复现的端到端冷 Prefill 加速：**12K `+2.2%`**（`1153.0 -> 1128.3 ms`）、**56K `+1.5%`**（`10,797 -> 10,957 tok/s`）、**80K `+1.2%`**（`10,861 -> 10,989 tok/s`）。
3. **系统边界认知**：本次实验同时证实，在 8,192 行块与 24 MiB L2 约束下，原引擎的 4 组重叠 `k_moe_down_g + k_moe_combine_rs` 已接近 GB10 硬件内存墙；后续更大尺度的无损或微有损 prefill 加速应转向计算密度方向（如 P1：原生 `kind::mxf4` W4A4 双倍 Tensor Core 算力）或高并发吞吐方向（如 P2：多槽位扩展）。
