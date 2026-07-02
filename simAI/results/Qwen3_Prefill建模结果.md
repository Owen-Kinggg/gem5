# Qwen3-235B-A22B Step 7 Prefill + MoE 建模结果

对应数据流图：`Qwen3_Prefill数据流图.md`。

## 配置

- 模型：Qwen/Qwen3-235B-A22B，hidden size 4096，Q heads 64，KV heads 4，head dim 128。
- 并行：TP=4，EP=4，global batch=4，sequence length=4096。
- 报告口径：单个物理 device = 一个 `(ep_rank, tp_rank)` 的 4x4 PE 阵列；EP ranks 处理不同 batch item，因此不把 4 个 EP rank 串行相加。
- Attention：每个 EP rank 负责一个 batch；TP4 后每 device 有 `16Q + 1KV`。
- MoE：EP-local experts `32`；每 EP rank routed assignments `4096 * 8 / 4 = 8192`；每专家 `256` tokens。
- 起始 LayerNorm 在第一列 4 个 PE 上完成，normalized hidden chunk 保留在第一列，直接接 QKV row broadcast。
- Output projection 后的 LayerNorm 已从 output projection 阶段拆出；给 MoE gate/up 的 normalized hidden column broadcast 计入 MoE 阶段。
- MoE output 后补一次 LayerNorm；当前只计 first-row stats reduce/broadcast 和本地 norm，不额外计后续 hidden broadcast。

## Mapping

- QKV projection：TP-local GEMM 为 `[4096,4096] x [4096,2304]`，每 PE 为 `[4096,1024] x [1024,576]`。
- MHA：16 个 TP-local Q heads 映射到 16 个 PE，每 PE 处理 1 个 Q head 的完整 causal prefill token 序列；K/V head 先在第一行 all-gather，再按列广播到 16 个 PE。
- Output projection：TP-local GEMM 为 `[4096,2048] x [2048,4096]`，每 PE 为 `[4096,512] x [512,1024]`。
- MoE 单专家 TP shard：gate/up 为 `2 x [256,4096] x [4096,384]`，down 为 `[256,384] x [384,4096]`。
- MoE 每 PE：gate/up `2 x [256,1024] x [1024,96]`；down `[256,96] x [96,1024]`。
- MoE gate/up 计算口径：使用同一套 PE/MAC 资源，按两个 projection 的计算量相加建模，即单个 projection 时间 `* 2`；不假设 gate 和 up 在硬件上并行完成。
- MoE SwiGLU 数据流口径：Gate 和 Up 都先完成 row reduce，随后在第一列 PE 计算 `SiLU(Gate) * Up`；不采用把 `SiLU(Gate)` 广播出去再与 Up partial 相乘的延后 reduce 方案。

## 延时结果

| stage | matrix | per_pe | compute_us | communication_us | dram_load_us | dram_store_us | e2e_conservative_us | e2e_overlap_us |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Initial LayerNorm | hidden[4096,4096] first-column chunks | [4096,1024] on first-column PE | 2.560000 | 1.564000 | 0.134000 | 0.000000 | 4.258000 | 4.124000 |
| QKV generation | [4096,4096]x[4096,2304] | [4096,1024]x[1024,576] | 184.320000 | 307.228000 | 0.988000 | 0.470000 | 493.006000 | 307.698000 |
| MHA causal attention | TP-local 16 Q heads, 1 KV head, causal S=4096 | 1 Q head x full sequence tokens | 167.080781 | 147.628000 | 0.458000 | 0.000000 | 315.166781 | 167.080781 |
| Output projection | [4096,2048]x[2048,4096] | [4096,512]x[512,1024] | 163.840000 | 294.940000 | 0.854000 | 0.000000 | 459.634000 | 294.940000 |
| Post-attention LayerNorm | hidden[4096,4096] first-row chunks | [4096,1024] on first-row PE | 2.560000 | 1.564000 | 0.134000 | 0.000000 | 4.258000 | 4.124000 |
| MoE gate/up/down serial | 32 experts x (2x[256,4096]x[4096,384] + [256,384]x[384,4096]) | gate/up 2x[256,1024]x[1024,96], down [256,96]x[96,1024], includes LN output column broadcast | 184.800000 | 701.650000 | 19.904000 | 15.040000 | 906.354000 | 882.610000 |
| MoE output LayerNorm | hidden[4096,4096] first-row chunks | [4096,1024] on first-row PE | 2.560000 | 1.564000 | 0.134000 | 0.000000 | 4.258000 | 4.124000 |

## MoE 32 专家串行

| scope | experts | tokens | compute_us | communication_us | dram_load_us | dram_store_us | e2e_conservative_us | e2e_overlap_us |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single expert | 1 | 256 | 5.775000 | 15.782000 | 0.622000 | 0.470000 | 22.179000 | 21.557000 |
| 32 experts serial | 32 | 8192 | 184.800000 | 505.024000 | 19.904000 | 15.040000 | 709.728000 | 689.824000 |

本模型不探索多专家分组调度。MoE 延时先建模单个本地 expert 的 gate/up/down，再乘以 EP-local 的 32 个 experts；post-attention LN output column broadcast 是整层一次的输入准备，计入 MoE 阶段但不随 expert 数重复。

## 端到端

| metric | initial_ln_us | qkv_us | mha_us | oproj_us | post_attn_ln_us | moe_us | moe_ln_us | e2e_us |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Conservative serial MoE | 4.258000 | 493.006000 | 315.166781 | 459.634000 | 4.258000 | 906.354000 | 4.258000 | 2186.934781 |
| Serial MoE overlap lower bound | 4.124000 | 307.698000 | 167.080781 | 294.940000 | 4.124000 | 882.610000 | 4.124000 | 1664.700781 |

## 建模说明

- 使用 BF16 activation/weight；计算时间为每 PE MAC 数除以 `16384 * 1GHz * 80%`。
- 3DDRAM 与 BookSim2 参数沿用前序步骤；Ramulator/BookSim 的详细结果保存在 `qwen3_prefill_latency.json`。
- MoE 的 gate 指 expert `gate_proj`，不是 router logits；router softmax/topk 不建模。
- 跨 device 的 TP all-reduce / EP all-to-all 不计入，和前序 Step3/Step5 的跨 TP 假设保持一致。

复现命令：`python3 gem5/simAI/prefill_qwen.py --model-config gem5/simAI/config/qwen3.json --batch 4 --seq-len 4096 --tp 4 --ep 4 --sram`。
