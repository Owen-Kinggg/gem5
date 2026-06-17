# Llama2-70B Decode FFN 建模结果

## 配置

- 模型：Llama2-70B，hidden size 8192，intermediate size 28672，TP=8。
- Decode batch=16，数据类型 BF16。
- 每个 TP device 使用 4x4 PE 阵列；每 PE 有 16384 个 MAC，计算频率 1 GHz，有效利用率 80%。
- FFN 从 MHA/output projection 末尾已经完成的 LayerNorm + normalized hidden broadcast 之后开始。

## 映射

- 输入已经是 MHA 末尾 LayerNorm 后并广播到全阵列的 normalized hidden：每个 PE column 持有一个 `[16,2048]` hidden chunk，每个 PE row 负责一个 local-intermediate chunk。
- FFN gate/up projection 按 Fig. 13(b) 的 column-parallel SwiGLU 建模：每个 TP device 的本地 intermediate width 是 `3584`，gate 和 up 两个 GEMM 都为 `[16,8192] x [8192,3584]`。
- 每个 PE 的 gate/up 权重 tile 是 `[2048,896]`，两个 projection 融合加载；partial gate/up 结果在每一行内沿**水平方向** reduce 到第一列 PE，得到 4 个 `[16,896]` chunk。
- `SiLU(gate) * up` 在第一列 PE 上执行，随后沿**水平方向** row-broadcast，作为 down projection 的 Fig. 11 输入。
- Down projection 是 TP row-parallel 的本地 GEMM：`[16,3584] x [3584,8192] -> partial hidden[16,8192]`，每 PE 计算 `[16,896] x [896,2048]`。跨 TP 的 final all-reduce 仍未计入。

## 延时结果

| 范围 | TP/local 矩阵 | 每 PE 矩阵/数据 | 计算 (us) | 通信 (us) | DRAM load (us) | DRAM store (us) |
|---|---|---|---:|---:|---:|---:|
| Gate + Up projection | 2 x [16,8192]x[8192,3584] | 2 x [16,2048]x[2048,896] | 4.480000 | 2.044000 | 5.606000 | 0.000000 |
| SwiGLU | gate/up [16,3584] | chunk [16,896] | 0.008750 | 0.000000 | 0.000000 | 0.000000 |
| Down projection | [16,3584]x[3584,8192] | [16,896]x[896,2048] | 2.240000 | 6.180000 | 2.834000 | 0.158000 |
| FFN total | hidden 8192, local intermediate 3584 | fused gate/up tile + down tile | 6.728750 | 8.224000 | 8.440000 | 0.158000 |

## Overlap 与端到端

- FFN gate+up：权重 load **5.606000 us**，GEMM 计算 **4.480000 us**。
- SwiGLU 与 down 输入重排通信：**2.044000 us**；SwiGLU 计算 **0.008750 us**。
- Down projection：权重 load **2.834000 us**，计算 **2.240000 us**，片内 reduce/all-gather 通信 **6.180000 us**，输出 store **0.158000 us**。
- 保守端到端：**23.392750 us**。
- 权重/输入准备 overlap 下界：**21.348750 us**。

默认建议使用保守端到端作为当前 Step3 数字；overlap 下界用于观察 DRAM weight load 与 NoC/input 准备重叠后的潜力。

## 建模说明

- Llama2 使用 SwiGLU MLP，因此本模型包含 gate projection、up projection、SiLU 和逐元素乘法。
- LayerNorm 已合并到 MHA/output projection 结尾，FFN 不再重复计算该阶段。
- Down projection 后的跨 8 个 TP device all-reduce 未建模，和 Step3 开头的 all-reduce 假设保持一致。
- Ramulator2 与 BookSim2 参数沿用 Step1/Step2：每 PE 8 channels、16 banks/channel、256-bit Column I/O、2 KiB row、500 MHz；NoC 为 1024-bit/cycle、1 GHz mesh。

复现命令：`python3 ffn_simulator.py`。
