# Llama2-70B Decode MHA + Output Projection 建模结果

## 配置

- 模型：Llama2-70B，hidden size 8192，64 个 query head，8 个 KV head，head dimension 128。
- Decode batch=16，TP=8，input length/history KV cache=1024，数据类型 BF16。
- 每个 TP device 使用 4x4 PE 阵列；每 PE 有 16384 个 MAC，计算频率 1 GHz，有效利用率 80%。
- GQA：每个 TP device 有 8 个 Q head 和 1 个 KV head，因此本地 8 个 Q head 共享 1 个 KV head。
- Attention 采用 tile-attention，tile size=128 tokens；KV cache 已按 Step1 的 request/batch 映射放在对应 PE 的本地 3DDRAM 上，本步骤只建模 load。

## 映射

- Step1 的 K/V scatter 使 16 个 decode request 分别落在 16 个 PE；本模型令每个 PE 负责一个 batch item 的本地 TP attention。
- 每个 PE 从本地 3DDRAM 流式读取自己的 K/V cache：`K[1024,128]` 和 `V[1024,128]`。Q 保持在片上，不额外从 DRAM 读取。
- QK、softmax、AV 在每个 PE 内以 tile 流水执行。softmax 以每个 score 5 个 MAC-equivalent ops 计入计算时间；score/probability 不写回 DRAM。
- Attention 输出初始为 batch-sharded 的 `[1,1024]`；随后按 Fig. 11 的 GEMM 输入布局转置为 4 个 `[16,256]` feature chunk，并沿 PE 行广播给 output projection。
- Output projection 是 TP row-parallel 的本地 GEMM：`[16,1024] x [1024,8192] -> partial [16,8192]`，每 PE 计算 `[16,256] x [256,2048]`。
- Output projection GEMM 后，每个 hidden chunk 沿**垂直方向** reduce 到第一行 PE；LayerNorm 按 Fig. 13(c) 在第一行 PE 之间沿**水平方向**做 stats reduce/broadcast；LayerNorm 后的 normalized hidden chunk 再沿**垂直方向** broadcast 到所有 PE，作为 FFN Gate/Up 的输入。
- 本报告只统计单 TP device 内 4x4 PE 阵列延时，不包含 TP device 之间的最终 all-reduce。

## 延时结果

| 范围 | TP/local 矩阵 | 每 PE 矩阵/数据 | 计算 (us) | 通信 (us) | DRAM load (us) | DRAM store (us) |
|---|---|---|---:|---:|---:|---:|
| GQA QK^T | Q[16,8,1,128] x K_cache[16,1,1024,128] | 8 heads x 1024 dot(128) | 0.080000 | 0.000000 | 0.260000 | 0.000000 |
| Softmax | scores[16,8,1024] | 8 heads x 8 tiles x 128 tokens | 0.003125 | 0.000000 | 0.000000 | 0.000000 |
| GQA AV | P[16,8,1,1024] x V_cache[16,1,1024,128] | 8 heads x 1024 weighted values(128) | 0.080000 | 0.000000 | 0.260000 | 0.000000 |
| Tile Attention | [16,8] heads, history 1024 | batch item local K/V cache [1024,128] | 0.163125 | 0.000000 | 0.458000 | 0.000000 |
| Attention output redistribution | [16,1024] batch-sharded -> 4 chunks [16,256] | send 4 chunks of [256] then row-broadcast [16,256] | 0.000000 | 0.490000 | 0.000000 | 0.000000 |
| Output projection compute | [16,1024]x[1024,8192] | [16,256]x[256,2048] | 0.640000 | 0.000000 | 0.854000 | 0.000000 |
| Output projection reduce | partial hidden[16,8192] -> first row chunks | vertical reduce per output chunk [16,2048] | 0.000000 | 1.546000 | 0.000000 | 0.000000 |
| LayerNorm | hidden[16,8192] on first row | chunk [16,2048] + gamma/beta [2048] | 0.020000 | 0.040000 | 0.136000 | 0.000000 |
| Output projection broadcast | norm hidden[16,8192] first row -> all rows | vertical broadcast chunk [16,2048] | 0.000000 | 1.554000 | 0.000000 | 0.000000 |
| MHA + OProj + LN | history 1024, local heads 8/1 | single batch item attention + output GEMM + first-row LN | 0.823125 | 3.630000 | 1.448000 | 0.000000 |

## Overlap 与端到端

- Attention 每 PE KV cache load：**0.458000 us**；QK+softmax+AV 计算：**0.163125 us**。
- tile-attention 保守结果按 KV load 与计算串行：**0.621125 us**。
- tile-attention 流水下界按 `max(KV load, compute)`：**0.458000 us**。
- Attention 输出到 output projection 输入布局的 NoC 重排与 row broadcast：**0.490000 us**。
- Output projection 数据/权重就绪时间为 `attention output redistribution + max(input row broadcast included, weight load)`，本模型中的 output projection 权重 load 为 **0.854000 us**，计算为 **0.640000 us**。
- Output projection 垂直 reduce 到第一行 PE：**1.546000 us**。
- LayerNorm：gamma/beta load **0.136000 us**，stats 通信 **0.040000 us**，计算 **0.020000 us**。
- Output projection/LayerNorm 后 normalized hidden 垂直 broadcast：**1.554000 us**。
- 保守端到端：**5.901125 us**。
- 流水/overlap 下界：**5.248000 us**。

默认建议使用保守端到端作为当前 Step2 数字；流水下界用于观察 tile-attention 与权重/NoC overlap 的潜力。

## 建模说明

- KV cache 容量限制按需求暂不考虑；每 PE 本轮只读取一个 batch item 的本地 TP KV cache，共 **524288 bytes/PE**。
- 由于 Llama2-70B 在 TP=8 下每 TP 只有 1 个 KV head，GQA 不需要在本 TP device 内复制 8 份 K/V cache；8 个 Q head 复用同一条 K/V stream。
- Output projection 后，Megatron/Llama 常规 TP row-parallel 还需要跨 8 个 TP device all-reduce；当前需求将其视为已完成，因此本模型从片内 output projection reduce 继续建模 LayerNorm 和 FFN 输入 broadcast，不计入跨 device collective。
- Ramulator2 与 BookSim2 参数沿用 Step1：每 PE 8 channels、16 banks/channel、256-bit Column I/O、2 KiB row、500 MHz；NoC 为 1024-bit/cycle、1 GHz mesh。

复现命令：`python3 mha_simulator.py`。
