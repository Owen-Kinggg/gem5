x`# Step 5: Llama2-70B Prefill 建模结果

全流程 PE mapping、TP-local GQA 切分和通信路径见：[Prefill全流程数据流图.md](Prefill全流程数据流图.md)。

## 配置

- Prefill batch=1，sequence length=4096，TP=8，数据类型 BF16。
- 模型全局维度：hidden size 8192，query heads 64，KV heads 8，GQA group size 8，head dim 128。
- 每个 TP device 继续使用 4x4 PE 阵列，每 PE 16384 MAC，计算频率 1 GHz，有效利用率 80%。
- GEMM 阶段沿用 Fig. 11 / Fig. 13：把 prefill 的 token 维合并为 GEMM 的 `M=S`。
- TP=8 后，每个 TP device 只有 8 个 Q heads 和 1 个 KV head。MHA 将每个 Q head 映射到 2 个 PE，两个 PE 按偶/奇 query token 分工；同一 QKV column 产出的两个 Q head 放在同一 PE column，从而降低 Q scatter 路径开销。

## Mapping

- QKV projection 在单 TP device 内的矩阵为 `[S,8192] x [8192,1280]`，每 PE 为 `[S,2048] x [2048,320]`。
- 全局 `64Q + 8KV` 先经过 TP=8 切分；本报告的单个 4x4 PE array 只建模 TP-local `8Q + 1KV`。
- 每个 PE 负责 1 个 Q head 的一半 query token。PE pair 使用偶/奇 token 交错切分，使 causal score 数近似相等；每个 query 的完整 KV prefix 始终在同一 PE 内计算，因此无需跨 PE 合并 softmax。
- TP-local K/V 的四个 `[S,32]` feature slice 从第一行四个 PE 的本地 3DDRAM 并行读入；先在第一行 all-gather 成 `[S,128]`，再沿四列广播到 16 个 PE。MHA 输出随后 gather/re-layout 为 4 个 `[S,256]` output-projection 输入 chunk。
- Output projection、LayerNorm、FFN gate/up/down 沿用 Step2/Step3 的 GEMM 数据流，只把矩阵 token 维从 decode 的 16 改为 `4096`。
- 跨 TP device all-reduce 仍未计入，和 Step2/Step3 口径一致。

> Note: 曾比较过 row-major 的 `8 heads x even/odd` 摆放、只用 8 PE、以及集中 K/V ownership。当前采用 column-local 摆放，因为它不改变 QKV 负载均衡和 MHA 计算切分，只通过让同一 QKV column 的 Q shards 沿同列下发来降低片内通信。

## 延时结果

| 阶段 | 矩阵/数据 | 每 PE 工作集 | 计算 (us) | 通信 (us) | DRAM load (us) | DRAM store (us) | E2E 保守 (us) | Overlap 下界 (us) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| QKV generation | [4096,8192]x[8192,1280] | [4096,2048]x[2048,320] | 204.800000 | 454.684000 | 14.204000 | 0.470000 | 674.158000 | 455.154000 |
| MHA causal attention | TP-local 8 Q heads, 1 KV head, causal S=4096 | 1 Q head x interleaved query shard <= 2048 tokens | 83.560781 | 112.744000 | 0.458000 | 0.000000 | 196.762781 | 112.744000 |
| Output projection + LN | [4096,1024]x[1024,8192] | [4096,256]x[256,2048] | 168.960000 | 837.194000 | 0.990000 | 0.000000 | 1007.144000 | 842.314000 |
| FFN gate/up/down | [4096,8192] -> [4096,3584] -> [4096,8192] | gate/up [4096,2048]x[2048,896], down [4096,896]x[896,2048] | 1722.560000 | 909.350000 | 8.440000 | 14.342000 | 2654.692000 | 1736.902000 |

## MHA 通信拆分

| 项目 | 含义 | 数据量/消息 | 延时 (us) |
|---|---|---:|---:|
| Q scatter | 4 个 QKV column roots 将 8 个 local Q heads 的偶/奇 query-token shard 发往 16 个 PE | 524288 bytes | 16.432000 |
| K/V row all-gather | 第一行四个 root 交换各自的 K/V feature slice，得到完整 local K/V | 524288 bytes/root | 24.588000 |
| K/V column broadcast | 第一行四个 PE 将完整 local K/V 沿各列广播到其余 12 个 PE | 2097152 bytes/root | 49.170000 |
| Attention output gather | 16 个 `(Q head, query shard)` 输出 gather 回 4 个 Fig.11 output-projection 输入 root | 524288 bytes | 22.554000 |

## 端到端

| 口径 | QKV (us) | MHA + OProj + LN (us) | FFN (us) | 单层 prefill 总计 (us) |
|---|---:|---:|---:|---:|
| 保守串行 | 674.158000 | 1203.906781 | 2654.692000 | 4532.756781 |
| Overlap 下界 | 455.154000 | 955.058000 | 1736.902000 | 3147.114000 |

## 建模说明

- QKV/FFN 的 DRAM load 仍按每 PE 权重 tile 和左侧 PE input tile 的最大压力建模。
- Prefill MHA 的 K/V 是本轮 QKV 生成并写入 3DDRAM 的 TP-local K/V；四个 QKV column root 各存一个 `head_dim=32` slice。QKV 阶段计一次并行 store，MHA 阶段计一次并行 load，不再重复计第二次 store。
- 3DDRAM 中只保存一份按 feature 分片的 TP-local K/V；本报告显式计入 row all-gather 和 column broadcast。
- Causal attention 的 score 数按 `S*(S+1)/2` 计算，softmax 以每个 score 5 个 MAC-equivalent ops 计入。
- 由于本步骤暂不做 SRAM 大小评估，overlap 下界只表示访存/通信/计算能理想流水时的粗下界，不代表容量一定满足。

复现命令：`python3 prefill_simulator.py --seq-len 4096`。
