# Llama2-70B Decode QKV Generation 建模结果

## 配置

- 模型：Llama2-70B，hidden size 8192，64 个 query head，8 个 KV head，head dimension 128。配置来源：[Hugging Face](https://huggingface.co/meta-llama/Llama-2-70b-hf/blob/main/config.json)。
- Decode batch=16，TP=8，数据类型 BF16。
- 每个 TP device 使用 4x4 PE 阵列；每 PE 有 16384 个 MAC，计算频率 1 GHz，有效利用率 80%。
- 每 PE 3DDRAM：8 channels，16 banks/channel，**每 bank 256-bit Column I/O**，2 KiB row，500 MHz core clock；理论峰值为 2.048 TB/s/PE，4x4 阵列聚合为 32.768 TB/s。
- 4x4 PE 阵列 NoC 单向链路带宽：**128.000 GB/s**，由 1024-bit/cycle、1 GHz 实现。BookSim 将正反方向建模为独立有向链路，128 GB/s 不乘以 PE 数作为单条通信流的可用带宽。

## HeLioS 映射

按照 [HeLioS.pdf](../HeLioS.pdf) Fig. 11，batch 维保持完整，`H_in` 沿 PE 行切分，`H_out` 沿 PE 列切分。每 PE 的融合 GEMM 为：

`X[16, 2048] x W_QKV[2048, 320] -> partial Y[16, 320]`

Q 先沿**垂直方向** reduce 得到 4 个 feature chunk，再按 request/batch 重排：`PE(row,column)` 最终持有 request `R(4*row+column)` 的完整 `Q_b[1,1024]`，供下一步 Attention 直接使用。K/V 打包后按 Fig. 12(b) 通过两个中心 root 完成**垂直/水平**两级 reduce/gather/scatter，请求 `R(4*row+column)` 最终送到 `PE(row,column)` 并写入本地 KV cache。

## 延时结果

| 范围 | TP device 矩阵 | 每 PE 矩阵 | 计算 (us) | 通信 (us) | DRAM load (us) | DRAM store (us) |
|---|---|---|---:|---:|---:|---:|
| Input broadcast | [16,8192] | left PE owns [16,2048] | 0.000000 | 1.554000 | 0.164000 | 0.000000 |
| Q | [16,8192]x[8192,1024] | [16,2048]x[2048,256] | 0.640000 | 0.299000 | 0.854000 | 0.000000 |
| K | [16,8192]x[8192,128] | [16,2048]x[2048,32] | 0.080000 | 0.080000 | 0.196000 | 0.026000 |
| V | [16,8192]x[8192,128] | [16,2048]x[2048,32] | 0.080000 | 0.080000 | 0.196000 | 0.026000 |
| Fused QKV | [16,8192]x[8192,1280] | [16,2048]x[2048,320] | 0.800000 | 1.953000 | 1.154000 | 0.030000 |


## Overlap 与端到端

- 融合计算：**0.800000 us**。
- 最左列 4 个 PE 分别从本地 3DDRAM load 一个 `[16,2048]` input chunk，延时为 **0.164000 us**；随后沿各自 PE 行广播，延时为 **1.554000 us**。
- 每个 PE load 融合 QKV weights，延时为 **1.052000 us**。最左列 PE 同时承担 input 与 weights，合计 DRAM 流量的独立 Ramulator2 延时为 **1.154000 us**。
- 保守 projection 时序令左侧 PE 优先取回完整 input，再让广播与 weight load 并行，数据与权重就绪时间为 `input load + max(input broadcast, weight load)` = **1.718000 us**；完整 GEMM 随后执行，projection 主体为 **2.518000 us**。
- 完全流式下界允许 input load、广播、weight load 和 GEMM 以 tile 流水，projection 主体下界为 `max(left PE combined DRAM load, input broadcast, compute)` = **1.554000 us**。
- Q 通信：**0.299000 us**；打包 K/V 通信：**0.100000 us**。
- K/V cache store：**0.030000 us**。这里保留 Ramulator 小写入的固定 DRAM 访问开销，而不是用理想带宽下界。
- 保守结果：Q 与 K/V 在共享 NoC 上串行，端到端为 **2.917000 us = 2.518 + 0.299 + 0.1 + 0.03**。
- 乐观上界：Q 与 K/V 无拥塞 overlap，端到端为 **1.853000 us = 1.554 + 0.299**。

默认采用保守值；当前没有额外假设 tile 尚未全部完成时就提前启动通信。

## 校验与建模说明

- 最左列 PE 的 input+weight load 等效带宽为 **1192.596 GB/s**，单 PE 理论峰值为 **2.048 TB/s**，利用率 **58.23%**；4x4 PE 阵列聚合峰值为 **32.768 TB/s**。
- QKV input 已按 `H_in` 分成 4 个 `[16,2048]` chunk，初始位于 `PE(0,0)`、`PE(1,0)`、`PE(2,0)`、`PE(3,0)` 的本地 3DDRAM。每个 chunk 先 load 到左侧 PE，再通过 3 次 row-unicast 近似一次行广播；每行其余 3 个 PE 不再从 DRAM 重复读取 input。
- QKV input 只 load 一次并供三个 projection 复用。Q 留在片上供 Attention 使用，只有新生成的 K/V vector 写入 3DDRAM。
- K/V cache append 是单 token 小写入；为尽量反映真实 3DDRAM 访问，本报告保留 Ramulator 对小 trace 给出的 ACT/CAS/写入等固定时序开销。
- Ramulator2 使用需求指定的 `tRCD=14 ns`、`tRP=14 ns`、`tCCD=2 ns`、`tFAW=30 ns`。未指定的 `tCL/tRAS/tRC/tWR/refresh/capacity` 使用 `3DDRAM.cpp` 中记录的基线；容量设为每 PE 2 GiB，但本用例延时不依赖容量大小。
- BookSim 的 Q 通信用集中式**垂直方向** reduce、batch row-group scatter、**水平方向** request gather 近似，使每个 PE 最终只保留自己的 `Q_b[1,1024]`；K/V 则按 Fig. 12(b) 的 minimum-depth central-root 路径建模。
- QKV 是 column-parallel projection，八个 TP device 保持输出分片，因此该阶段没有额外的 inter-device TP collective。

复现命令：`python3 qkv_simulator.py`。
