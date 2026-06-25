# Step 6: Prefill 每 PE SRAM 大小与 Overlap 评估

## 结论

- 在每 PE SRAM 不超过 **2.5 MiB**（2621440 bytes）的约束下，prefill batch=1、S=4096 可以支持 QKV、MHA、output projection 和 FFN 的分块流水。
- 推荐仍按 **2.5 MiB/PE** 配置；容量最紧的是 **FFN gate/up projection**，峰值约 **2.367 MiB/PE**。
- Prefill 的大 activation 不应整段常驻 SRAM：QKV/FFN/output projection 沿 token 维 `Mtile` 流水，MHA 沿 `query_tile x KV_tile` 流水，score/prob 只在 tile 内保留。
- 在该 SRAM 约束下，单层 prefill 端到端延时从 Step 5 保守串行的 **4532.756781 us** 降到 **3132.793807 us**。主要剩余瓶颈是 QKV/output projection 的片上通信和 FFN 计算。

## 容量拆分

| 环节 | 建议 tile | SRAM/PE (MiB) | 流式数据 (MiB) | 计算 (us) | DRAM load (us) | tile 流水主体 (us) | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| QKV fused projection | M=512, K=512 | 2.250 | 17.250 | 204.800000 | 14.204000 | 205.243875 | weight tile resident，token input 双缓冲，Q/K/V output staging |
| MHA causal attention | M=192, K=1024 | 2.266 | 2.000 | 83.560781 | 0.458000 | 83.571190 | query/KV 分块；scores/probs/on-chip softmax 状态不落 DRAM |
| Output projection | M=96, K=256 | 2.219 | 1.000 | 163.840000 | 0.990000 | 163.863203 | output projection weight resident，attention output 按 token tile 流入 |
| FFN gate/up projection | M=96, K=192 | 2.367 | 7.000 | 1146.880000 | 5.606000 | 1146.892318 | gate/up 两套权重按 K tile 双缓冲，SwiGLU input/output tile staged |
| FFN down projection | M=96, K=128 | 2.172 | 3.500 | 573.440000 | 2.834000 | 573.449489 | down weight 按 K tile 双缓冲，输出 tile staged |

## 可以 Overlap 的环节

| 环节 | 可 overlap 的内容 | SRAM 结论 | 延时贡献 (us) |
|---|---|---|---:|
| QKV | input token tile load、QKV weight resident/stream、GEMM compute 与 row-broadcast/reduce 尽量流水 | 峰值 2.250 MiB/PE，低于 2.5 MiB | 455.154000 |
| MHA causal attention | K/V tile load 与 QK/softmax/AV compute overlap；score/prob 不落 DRAM | 峰值 2.266 MiB/PE，KV cache 不常驻 | 112.744000 |
| Output Projection + LN | attention output token tile、oproj weight load/resident 与 GEMM overlap；LN 参数可预取 | 峰值 2.219 MiB/PE | 842.314000 |
| FFN Gate/Up | gate/up weight K tile load 藏在 GEMM tile compute 内 | 峰值 2.367 MiB/PE | 1146.892318 |
| FFN Down | down weight K tile load 与 down GEMM compute 流水 | 峰值 2.172 MiB/PE | 573.449489 |
| FFN output store | down output store 可藏在片内 reduce/output movement 后台 | 输出 staging 已计入 down tile；不需要整段 [S, hidden_chunk] 常驻 | 0.000000 |

## 端到端延时

| 口径 | QKV (us) | MHA + OProj + LN (us) | FFN (us) | 单层 prefill 总计 (us) |
|---|---:|---:|---:|---:|
| Step5 保守串行 | 674.158000 | 1203.906781 | 2654.692000 | 4532.756781 |
| Step5 理想 overlap 下界 | 455.154000 | 955.058000 | 1736.902000 | 3147.114000 |
| 2.5 MiB SRAM tile 流水 | 455.154000 | 955.058000 | 1722.581807 | 3132.793807 |

## 建模说明

- SRAM 容量按 BF16 activation/weight、FP32 accumulator 估算；双缓冲计入 input/weight/KV stream，accumulator/output staging 为单份。
- QKV 的每 PE 权重块约 1.25 MiB，大于单个 512-wide K tile；prefill input activation 和 QKV weight 均按 tile 流入，不整段缓存。
- MHA 采用 `query_tile x KV_tile`，K/V cache tile 双缓冲，score/prob tile 和 running softmax 状态在 SRAM 内完成。由于 Step5 的 MHA 通信为 112.744 us，大于 attention compute/load 流水主体，MHA 仍由 NoC distribution/gather 限制。
- FFN gate/up 和 down 的权重均大于 SRAM，必须按 K 维分块；但计算远大于 3DDRAM load，权重访存可以藏在 GEMM tile 计算内。最后 down output store 小于片内 FFN 通信，可与 reduce/output movement overlap。
- 跨 TP device 的 all-reduce 仍按 Step5 假设不计入。

复现命令：`python3 prefill_sram_evaluator.py --sram-mib 2.5`。
