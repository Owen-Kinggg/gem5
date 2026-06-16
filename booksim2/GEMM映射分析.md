# 4x4 PEA 上的 GEMM 映射分析

## 1. 结论

在本文采用的硬件和重叠假设下：

- `A: M=1, N=K=2048`：Helios 的 `P_M=1, P_N=4, P_K=4` 是搜索空间内最优映射，端到端延时为 **1162.672 cycles**。
- `B: M=1024, N=K=2048`：Helios 映射延时为 **139302 cycles**；最优映射改为 `P_M=16, P_N=P_K=1`，延时为 **65536 cycles**，加速 **2.13x**。
- `C: M=4096, N=K=2048`：Helios 映射延时为 **557094 cycles**；最优映射同样为 `P_M=16, P_N=P_K=1`，延时为 **262144 cycles**，加速 **2.13x**。

直观原因是：decode 的 `M=1` 不能沿 `M` 并行，必须切分 `K/N`，Helios 的 4×4 均衡切分在输入广播和输出归约之间取得了最小通信量。`M` 足够大时，直接把 batch/token 行分给 16 个 PE，并在每个 PE 的 2GB bank 中复制完整的 8MiB 权重，可消除运行时 NoC 通信，同时仍让 16 个 PE 全部工作。

## 2. Helios 映射复现

论文在 FC operator 上保持 batch 维 `B` 不切分，只将 `H_in` 和 `H_out` 映射到 PE 阵列的两个方向。对应本任务的矩阵乘 `C[M,N] = A[M,K] * W[K,N]`：

- `P_M=1, P_N=4, P_K=4`。
- 每个 PE 保存 `W[K/4,N/4] = W[512,512]`。
- 输入 `A[M,K]` 沿 `K` 切成 4 份，每份在 4 个 `N` 分片之间广播。
- 每个 PE 产生 `C[M,N/4]` partial sum，随后在 4 个 `K` 分片间 all-reduce。

这与 Helios 论文 Sec. IV-B 的描述一致：decode batch 保持完整，只切分两个 hidden dimensions；FC partial sums 根据后继算子的布局需求进行归约。论文采用 TidalMesh collective；本仓库当前 BookSim 模型使用逐目的节点 unicast 广播，以及集中式 reduce+broadcast，因此下表通信时间是该具体实现的结果，也是相对保守的估计。

## 3. 建模假设

- 数据类型为 BF16/FP16，每元素 2 bytes。
- PE 和 NoC 均为 1GHz，即 `1 cycle = 1ns`。需求没有单独给出计算频率；1GHz 与论文以及仓库当前 NoC 配置一致。
- 每个 PE 有 4096 MAC，因此每周期执行 4096 次 MAC；不把一次 MAC 重复计为 2 FLOPs。
- 每个 PE 的本地 bank 带宽为 500GB/s，容量为 2GB。
- 访存量包括一次本地 `A` tile 读取、一次本地 `W` tile 读取和一次本地 `C` tile 写回。
- 按论文的 double buffering，计算和 bank 访问完全重叠，二者的关键路径是 `max(T_compute, T_memory)`。
- NoC collective 与 GEMM 关键路径串行。通信链路为 1024 bit/cycle，即 128GB/s 单向带宽。
- BookSim 的 `Maximum batch duration` 作为 collective 端到端通信时间。

“暴露计算/访存”表示计算与访存重叠后占据关键路径的一项；另一项完全隐藏。原始时间也一并列出，避免把隐藏时间误认为零工作量。

## 4. Helios 仿真结果

| Workload | 原始计算 | 原始访存 | 暴露计算 | 暴露访存 | 输入广播 | 输出 reduce | 输出广播 | 总通信 | 端到端 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A, `M=1` | 64 cycles | 1052.672 cycles | 0 | 1052.672 cycles | 38 cycles | 34 cycles | 38 cycles | 110 cycles | **1162.672 cycles** |
| B, `M=1024` | 65536 cycles | 5242.880 cycles | 65536 cycles | 0 | 24590 cycles | 24586 cycles | 24590 cycles | 73766 cycles | **139302 cycles** |
| C, `M=4096` | 262144 cycles | 17825.792 cycles | 262144 cycles | 0 | 98318 cycles | 98314 cycles | 98318 cycles | 294950 cycles | **557094 cycles** |

例如 A 的每 PE 访存量为：

```text
A tile: 1 * 512 * 2 B       =   1,024 B
W tile: 512 * 512 * 2 B     = 524,288 B
C tile: 1 * 512 * 2 B       =   1,024 B
total                         = 526,336 B
1GHz 下 bank 带宽 = 500GB/s = 500B/cycle
T_memory = 526,336 / 500 = 1052.672 cycles
```

## 5. 最优映射搜索

搜索空间是 `P_M * P_N * P_K <= 16`，各切分因子取 `{1,2,4,8,16}`，并检查每 PE 数据不超过 2GB。候选映射使用与当前 BookSim collective 对齐的通信量模型；最终选择的 A 映射又由 BookSim 实测，B/C 最优映射没有运行时通信。

| Workload | 最优映射 | 原始计算 | 原始访存 | 暴露计算 | 暴露访存 | 通信 | 端到端 |
|---|---|---:|---:|---:|---:|---:|---:|
| A | `P_M=1, P_N=4, P_K=4` | 64 cycles | 1052.672 cycles | 0 | 1052.672 cycles | 110 cycles | **1162.672 cycles** |
| B | `P_M=16, P_N=1, P_K=1` | 65536 cycles | 17825.792 cycles | 65536 cycles | 0 | 0 | **65536 cycles** |
| C | `P_M=16, P_N=1, P_K=1` | 262144 cycles | 20971.520 cycles | 262144 cycles | 0 | 0 | **262144 cycles** |

对于 B/C，每个 PE 保存完整 `W[2048,2048]`，占 8MiB，远小于 2GB；PE 分别处理 `M/16=64` 或 `256` 行。权重复制会增加总存储和模型装载流量，但在题设只优化单次 GEMM 端到端延时、且权重已驻留 bank 的前提下，它消除了每次算子的输入广播和 partial-sum all-reduce。

## 6. 如何复现

```bash
make -C src
python3 utils/gemm_mapping_analysis.py
```

脚本会重新生成三个 workload 的 BookSim 配置并打印 Helios 与最优 mapping 的时间。可用 `--skip-booksim` 只运行映射搜索的解析模型。

论文来源：Cong Li et al., *Hardware-Software Co-design for 3D-DRAM-based LLM Serving Accelerator*, [arXiv:2603.04797](https://arxiv.org/abs/2603.04797), 2026-03-05。
