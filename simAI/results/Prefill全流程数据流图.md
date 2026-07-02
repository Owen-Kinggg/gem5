# Llama2-70B Prefill 全流程数据流图

本文解释当前 `Prefill建模结果.md` 中 batch=1、S=4096、TP=8、BF16 的 prefill 仿真结果。这里不新增 latency 仿真，只把已有模型中的算子 mapping、PE 切分和通信路径画清楚。

4x4 PE 阵列坐标如下：

```text
        col0        col1        col2        col3
row0    PE(0,0)     PE(0,1)     PE(0,2)     PE(0,3)
row1    PE(1,0)     PE(1,1)     PE(1,2)     PE(1,3)
row2    PE(2,0)     PE(2,1)     PE(2,2)     PE(2,3)
row3    PE(3,0)     PE(3,1)     PE(3,2)     PE(3,3)
```

关键维度：

```text
S = 4096
H = 8192
head_dim = 128
global Q heads = 64
global KV heads = 8
TP-local Q heads = 64 / 8 = 8
TP-local KV heads = 8 / 8 = 1
GQA group = 8 Q heads / KV head
TP-local QKV output width = 1280
TP-local attention input to output projection = 1024
TP-local FFN intermediate = 3584
```

当前 prefill 建模口径：

- GEMM 类算子沿用 HeLioS Fig. 11 / Fig. 13：token 维 `S` 保持完整，feature 维在 4x4 PE 上切分。
- 起始 LayerNorm 在第一列 4 个 PE 上完成，normalized hidden chunk 仍留在第一列，随后直接作为 QKV row broadcast 的输入。
- MHA 先按 TP=8 切成单 device 的 `8Q + 1KV`，再采用 `8 Q heads x 2 个交错 query-token shard` 映射到 16 个 PE。
- Output projection 后的 LayerNorm 已从 output projection 阶段拆出；给 FFN gate/up 的 normalized hidden column broadcast 计入 FFN gate/up。
- FFN down output 后再建模一次 LayerNorm；当前只计第一行 hidden chunks 上的 stats reduce/broadcast 和本地 norm，不再额外计后续 hidden broadcast。
- 跨 TP device 的 all-reduce 没有计入，本文只画单个 4x4 PE array 内部的数据流。

## 统一画图记号

下面各算子沿用 `数据流图.md` 的表达方式：先定义输入/输出 chunk，再给出 PE mapping，最后单独画通信后的数据 ownership。

对普通 GEMM：

```text
A[S,K] x W[K,N] -> C[S,N]

PE row r    负责 K 维输入 chunk Ar
PE column c 负责 N 维输出 chunk Cc
PE(r,c)     计算 Prc = Ar x Wrc，得到 Cc 的一个 K-partial
column c    对 P0c/P1c/P2c/P3c 做垂直 reduce，得到最终 Cc
```

记号统一如下：

| 记号 | 含义 |
|---|---|
| `Xr` / `Ar` | 分配给 PE row `r` 的输入 feature chunk |
| `Yc` / `Hc` | 分配给 PE column `c` 的输出 feature chunk |
| `Wrc` | `PE(r,c)` 持有的权重 tile |
| `Prc` 或后缀 `p` | 尚未完成 reduce 的 partial output |
| `-> PE(r,0)` / `-> PE(0,c)` | reduce 后结果所在的 root PE |

因此，阅读每张算子图时只需抓住两件事：**哪一维沿 row 切，哪一维沿 column 切**。`S=4096` 在所有 GEMM 中保持完整，不沿 PE 切分。

## 总览

| 阶段 | PE row 表示 | PE column 表示 | Reduce / 重排后的 ownership |
|---|---|---|---|
| Initial LayerNorm | 第一列 hidden chunk `Xr[4096,2048]` | 不使用 column 并行 | 第一列保持 `NormX0..NormX3` |
| QKV projection | hidden input chunk `Xr[4096,2048]` | QKV output chunk `Yc[4096,320]` | 每列得到一个 `Yc` |
| Causal MHA | column-local QKV roots | 同一 root 的 2 个 Q heads x 偶/奇 query-token shard | 每个 PE 持有 `O[2048,1,128]` |
| Output projection | attention input chunk `Or[4096,256]` | hidden output chunk `Hc[4096,2048]` | 第一行持有 `H0..H3` |
| Post-attention LayerNorm | 第一行 hidden chunk `Hc[4096,2048]` | 不使用 GEMM column 并行 | 第一行保持 `NH0..NH3` |
| FFN gate/up | intermediate output chunk `Ir[4096,896]` | hidden input chunk `NHc[4096,2048]` | 先做 `NH0..NH3` column broadcast，再由第一列持有 `Act0..Act3` |
| FFN down | intermediate input chunk `Actr[4096,896]` | hidden output chunk `Hc[4096,2048]` | 第一行持有 `H0..H3` |
| FFN output LayerNorm | 第一行 hidden chunk `Hc[4096,2048]` | 不使用 GEMM column 并行 | 第一行保持 normalized layer output chunks |

```text
Input X[S,8192]
  |
  | 0. Initial LayerNorm
  |    input/output: first-column Xr[S,2048]
  |    comm : first-column stats reduce + broadcast
  v
NormX[S,8192] first-column chunks
  |
  | 1. QKV projection, Fig.11 GEMM
  |    per PE: X[S,2048] x Wqkv[2048,320]
  |    comm : row input broadcast + column partial reduce
  v
TP-local Q[S,8,128], K[S,1,128], V[S,1,128]
  |
  | 2. Causal MHA, TP-local GQA mapping
  |    per TP : 8 Q heads + 1 KV head
  |    per PE : 1 Q head x 2048 interleaved query tokens
  |    comm   : Q scatter + KV all-gather/broadcast + O gather
  v
Attention O[S,1024] in Fig.11 input layout
  |
  | 3a. Output projection
  |    per PE: O[S,256] x Wo[256,2048]
  |    comm : row input broadcast + column reduce
  v
Hidden[S,8192] first-row chunks
  |
  | 3b. Post-attention LayerNorm
  |    comm : stats reduce/broadcast
  v
NormHidden[S,8192] first-row chunks
  |
  | 4. FFN gate/up/down, Fig.13(b) + Fig.11
  |    gate/up per PE: X[S,2048] x W[2048,896]
  |    down    per PE: A[S,896]  x W[896,2048]
  |    comm : normalized hidden column broadcast + row reduce + row broadcast + column reduce
  v
Layer output[S,8192] first-row chunks
  |
  | 5. FFN output LayerNorm
  |    comm : first-row stats reduce + broadcast
  v
NormLayerOutput[S,8192]
```

## 0. Initial LayerNorm

起始 LayerNorm 的输入已经按 hidden feature 切成 4 份，放在第一列：

```text
PE(0,0): X0 [4096,2048]
PE(1,0): X1 [4096,2048]
PE(2,0): X2 [4096,2048]
PE(3,0): X3 [4096,2048]
```

LayerNorm 统计通信：

```text
1. 每个第一列 PE 计算 local sum/sumsq，shape [4096]
2. 第一列垂直方向 reduce 到 PE(0,0)，得到全 hidden 统计
3. PE(0,0) 沿第一列 broadcast stats
4. 第一列 PE 本地完成 norm/gamma/beta
```

完成后，normalized hidden chunk 仍留在第一列，直接接 QKV projection 的 row broadcast：

```text
PE(0,0): NormX0 [4096,2048]
PE(1,0): NormX1 [4096,2048]
PE(2,0): NormX2 [4096,2048]
PE(3,0): NormX3 [4096,2048]
```

通信量级：

| 通信 | 延时 |
|---|---:|
| initial LayerNorm stats reduce | 0.778 us |
| initial LayerNorm stats broadcast | 0.786 us |

LayerNorm 本地 compute 为 5.120 us；参数 load 为 0.136 us。

## 1. QKV Projection

### PE 切分

QKV projection 在单个 TP device 内建模为：

```text
X[S,8192] x Wqkv[8192,1280] -> QKV[S,1280]
```

其中 `H_in=8192` 沿 PE row 切成 4 份，QKV output width `1280` 沿 PE column 切成 4 份：

```text
X0 = X[:,    0:2048]  shape [4096,2048]
X1 = X[:, 2048:4096]  shape [4096,2048]
X2 = X[:, 4096:6144]  shape [4096,2048]
X3 = X[:, 6144:8192]  shape [4096,2048]

Y0 = QKV[:,   0:320]
Y1 = QKV[:, 320:640]
Y2 = QKV[:, 640:960]
Y3 = QKV[:, 960:1280]
```

切分轴与 tile shape：

| 维度 | 切分方式 | 每份 shape | PE ownership |
|---|---|---|---|
| token `S` | 不切分 | `4096` | 所有 PE 均处理完整 token 序列 |
| input hidden `8192` | 按 row 切 4 份 | `Xr[4096,2048]` | row `r` |
| output QKV `1280` | 按 column 切 4 份 | `Yc[4096,320]` | column `c` |
| weight | `4 x 4` tiles | `Wrc[2048,320]` | `PE(r,c)` |

每个 `Yc` 内仍保持相同的 Q/K/V 比例：

```text
Yc[4096,320] = Qc[4096,256] + Kc[4096,32] + Vc[4096,32]
```

每个 PE 的 GEMM tile：

```text
PE(row r, col c):
  input  Xr [4096,2048]
  weight Wqkv[r,c] [2048,320]
  output partial_Yc_from_Xr [4096,320]
```

PE 图：

```text
row0  PE(0,0): X0[4096,2048] * W00[2048,320] -> Y0p[4096,320]
      PE(0,1): X0[4096,2048] * W01[2048,320] -> Y1p[4096,320]
      PE(0,2): X0[4096,2048] * W02[2048,320] -> Y2p[4096,320]
      PE(0,3): X0[4096,2048] * W03[2048,320] -> Y3p[4096,320]

row1  PE(1,0): X1[4096,2048] * W10[2048,320] -> Y0p[4096,320]
      PE(1,1): X1[4096,2048] * W11[2048,320] -> Y1p[4096,320]
      PE(1,2): X1[4096,2048] * W12[2048,320] -> Y2p[4096,320]
      PE(1,3): X1[4096,2048] * W13[2048,320] -> Y3p[4096,320]

row2  PE(2,0): X2[4096,2048] * W20[2048,320] -> Y0p[4096,320]
      PE(2,1): X2[4096,2048] * W21[2048,320] -> Y1p[4096,320]
      PE(2,2): X2[4096,2048] * W22[2048,320] -> Y2p[4096,320]
      PE(2,3): X2[4096,2048] * W23[2048,320] -> Y3p[4096,320]

row3  PE(3,0): X3[4096,2048] * W30[2048,320] -> Y0p[4096,320]
      PE(3,1): X3[4096,2048] * W31[2048,320] -> Y1p[4096,320]
      PE(3,2): X3[4096,2048] * W32[2048,320] -> Y2p[4096,320]
      PE(3,3): X3[4096,2048] * W33[2048,320] -> Y3p[4096,320]
```

### 通信

QKV 需要两类片内通信：

```text
1. row broadcast input

   PE(r,0) loads Xr from local 3DDRAM
      -> PE(r,1), PE(r,2), PE(r,3)

2. column reduce partial output

   Yc = PE(0,c).partial + PE(1,c).partial + PE(2,c).partial + PE(3,c).partial
```

当前仿真中的通信量级：

| 通信 | 数据/源 | 延时 |
|---|---:|---:|
| QKV input row broadcast | `Xr [4096,2048]` | 393.234 us |
| QKV column reduce | partial `Yc [4096,320]` | 61.450 us |

QKV 结束后：

```text
Q TP-local: [4096,8,128]
K TP-local: [4096,1,128]
V TP-local: [4096,1,128]
```

K/V 会写入本地 3DDRAM，作为后续 decode 的 KV cache；同一轮 prefill 的 MHA 直接消费这轮生成的 K/V stream。

## 2. Prefill Causal MHA

### PE 切分

TP=8 先作用在 head 维：

```text
global:   Q[S,64,128], K/V[S,8,128]
                         |
                         | tensor parallel / 8
                         v
TP-local: Q[S, 8,128], K/V[S,1,128]
```

因此单个 4x4 PE array 只处理一个完整 GQA group。为用满 16 个 PE，采用二维切分：

```text
8 个 local Q heads x 每个 head 的 2 个 query-token shard = 16 PE
```

同一 Q head 的两个 PE 不按连续前后半段切 query token，而是交错切分：

```text
even shard: query token 0,2,4,...,4094
odd  shard: query token 1,3,5,...,4095
```

这样 causal score 数分别为：

```text
even PE: 1 + 3 + ... + 4095 = 4,194,304
odd  PE: 2 + 4 + ... + 4096 = 4,196,352
```

两侧负载几乎相等；若切成连续的前后 2048 token，则工作量会接近 1:3。

4x4 PE mapping：

| PE | TP-local Q head | Query tokens | Q/O shape | Shared K/V |
|---|---:|---|---|---|
| PE(0,0) | h0 | even | `[2048,1,128]` | `[4096,1,128]` |
| PE(1,0) | h0 | odd  | `[2048,1,128]` | `[4096,1,128]` |
| PE(2,0) | h1 | even | `[2048,1,128]` | `[4096,1,128]` |
| PE(3,0) | h1 | odd  | `[2048,1,128]` | `[4096,1,128]` |
| PE(0,1) | h2 | even | `[2048,1,128]` | `[4096,1,128]` |
| PE(1,1) | h2 | odd  | `[2048,1,128]` | `[4096,1,128]` |
| PE(2,1) | h3 | even | `[2048,1,128]` | `[4096,1,128]` |
| PE(3,1) | h3 | odd  | `[2048,1,128]` | `[4096,1,128]` |
| PE(0,2) | h4 | even | `[2048,1,128]` | `[4096,1,128]` |
| PE(1,2) | h4 | odd  | `[2048,1,128]` | `[4096,1,128]` |
| PE(2,2) | h5 | even | `[2048,1,128]` | `[4096,1,128]` |
| PE(3,2) | h5 | odd  | `[2048,1,128]` | `[4096,1,128]` |
| PE(0,3) | h6 | even | `[2048,1,128]` | `[4096,1,128]` |
| PE(1,3) | h6 | odd  | `[2048,1,128]` | `[4096,1,128]` |
| PE(2,3) | h7 | even | `[2048,1,128]` | `[4096,1,128]` |
| PE(3,3) | h7 | odd  | `[2048,1,128]` | `[4096,1,128]` |

每个 query token 的完整 KV prefix 都由同一个 PE 处理：

```text
scores_pe = causal(Q_pe[2048,1,128] x K^T[128,4096])
P_pe      = softmax(scores_pe)            # local complete softmax
O_pe      = P_pe x V[4096,1,128] -> [2048,1,128]
```

因为没有沿 KV sequence 切分，同一个 query 的 score、softmax 和 output 不跨 PE，所以不需要 online-softmax partial reduce。

### Q scatter 与 K/V 分发

QKV column reduce 后，每列 root 持有两个完整 local Q heads 和 K/V 的 32-d feature slice：

```text
PE(0,0): Q h0-h1 + K/V dim   0:32
PE(0,1): Q h2-h3 + K/V dim  32:64
PE(0,2): Q h4-h5 + K/V dim  64:96
PE(0,3): Q h6-h7 + K/V dim 96:128
```

Q scatter 将每个 head 再按偶/奇 query token 发给对应 PE；同一 QKV column root 产出的两个 Q head 保持在同一 PE column 内，每条消息为 `[2048,1,128] = 524,288 bytes`，BookSim 延时为 `16.432 us`。

K/V 保持按 feature 分片存放在第一行四个 PE 的本地 3DDRAM，MHA 开始时：

```text
1. 四个 root 并行 load K/V slice [4096,2,32]，每 root 524,288 bytes
2. 第一行水平 all-gather，四个 PE 均得到完整 K/V [4096,2,128]
3. 第一行四个 PE 各自沿 column broadcast，最终 16 PE 都得到完整 K/V stream
```

| 通信 | 消息大小 | 延时 |
|---|---:|---:|
| Q scatter | 524,288 bytes / target PE | 16.432 us |
| K/V row all-gather | 524,288 bytes / root | 24.588 us |
| K/V column broadcast | 2,097,152 bytes / root | 49.170 us |

### Attention output gather

MHA 结束时，每个 PE 持有一个 `(head, query parity)` output shard：

```text
16 PE x [2048,1,128] = TP-local O[4096,8,128] = O[4096,1024]
```

后续 output projection 使用 Fig.11 GEMM layout，需要把 head-sharded output 重排成 TP-local feature chunks：

```text
O_chunk0 = O[:,    0:256]    shape [4096,256]
O_chunk1 = O[:,  256:512]    shape [4096,256]
O_chunk2 = O[:,  512:768]    shape [4096,256]
O_chunk3 = O[:, 768:1024]    shape [4096,256]
```

每个 PE column 恢复两个完整 heads，并 transpose/gather 到 Fig.11 output projection 所需的每行左侧 PE：

```text
PE(0,0) gathers output chunk for O_chunk0
PE(1,0) gathers output chunk for O_chunk1
PE(2,0) gathers output chunk for O_chunk2
PE(3,0) gathers output chunk for O_chunk3
```

MHA 通信量级：

| 通信 | 数据/PE | 延时 |
|---|---:|---:|
| Q scatter | 524,288 bytes | 16.432 us |
| K/V row all-gather + column broadcast | 524,288 / 2,097,152 bytes | 73.758 us |
| Attention output gather | 524,288 bytes | 20.589 us |
| MHA communication total | - | 110.779 us |

## 3. Output Projection 和 Post-attention LayerNorm

### Output projection PE 切分

Output projection 在单 TP device 内为：

```text
O[S,1024] x Wo[1024,8192] -> Hidden[S,8192]
```

`O` 的 feature 维沿 row 切成 4 个 `[4096,256]`，hidden output 沿 column 切成 4 个 `[4096,2048]`。

```text
row0 uses O_chunk0 [4096,256]
row1 uses O_chunk1 [4096,256]
row2 uses O_chunk2 [4096,256]
row3 uses O_chunk3 [4096,256]
```

| 维度 | 切分方式 | 每份 shape | PE ownership |
|---|---|---|---|
| token `S` | 不切分 | `4096` | 所有 PE |
| attention input `1024` | 按 row 切 4 份 | `Or[4096,256]` | row `r` |
| hidden output `8192` | 按 column 切 4 份 | `Hc[4096,2048]` | column `c` |
| weight | `4 x 4` tiles | `Worc[256,2048]` | `PE(r,c)` |

因此 `PE(r,c)` 只产生 `Hc` 的第 `r` 个 partial，必须沿 column 做垂直 reduce。

PE 图：

```text
row0  PE(0,0): O0[4096,256] * Wo00[256,2048] -> H0p[4096,2048]
      PE(0,1): O0[4096,256] * Wo01[256,2048] -> H1p[4096,2048]
      PE(0,2): O0[4096,256] * Wo02[256,2048] -> H2p[4096,2048]
      PE(0,3): O0[4096,256] * Wo03[256,2048] -> H3p[4096,2048]

row1  PE(1,0): O1[4096,256] * Wo10[256,2048] -> H0p[4096,2048]
      PE(1,1): O1[4096,256] * Wo11[256,2048] -> H1p[4096,2048]
      PE(1,2): O1[4096,256] * Wo12[256,2048] -> H2p[4096,2048]
      PE(1,3): O1[4096,256] * Wo13[256,2048] -> H3p[4096,2048]

row2  PE(2,0): O2[4096,256] * Wo20[256,2048] -> H0p[4096,2048]
      PE(2,1): O2[4096,256] * Wo21[256,2048] -> H1p[4096,2048]
      PE(2,2): O2[4096,256] * Wo22[256,2048] -> H2p[4096,2048]
      PE(2,3): O2[4096,256] * Wo23[256,2048] -> H3p[4096,2048]

row3  PE(3,0): O3[4096,256] * Wo30[256,2048] -> H0p[4096,2048]
      PE(3,1): O3[4096,256] * Wo31[256,2048] -> H1p[4096,2048]
      PE(3,2): O3[4096,256] * Wo32[256,2048] -> H2p[4096,2048]
      PE(3,3): O3[4096,256] * Wo33[256,2048] -> H3p[4096,2048]
```

通信：

```text
1. O_chunk row broadcast:
   PE(r,0) -> PE(r,1), PE(r,2), PE(r,3)

2. output projection column reduce:
   Hc = PE(0,c).partial + PE(1,c).partial + PE(2,c).partial + PE(3,c).partial
```

### Post-attention LayerNorm 数据流

Column reduce 后，4 个 hidden chunk 位于第一行：

```text
PE(0,0): H0 [4096,2048]
PE(0,1): H1 [4096,2048]
PE(0,2): H2 [4096,2048]
PE(0,3): H3 [4096,2048]
```

LayerNorm 统计通信：

```text
1. 每个第一行 PE 计算 local sum/sumsq，shape [4096]
2. 第一行水平方向 reduce 到 root，得到全 hidden 统计
3. root 水平方向 broadcast stats 给第一行 4 个 PE
4. 第一行 PE 本地完成 norm/gamma/beta
```

完成后阵列状态：

```text
row0  NH0[4096,2048]  NH1[4096,2048]  NH2[4096,2048]  NH3[4096,2048]
```

Output projection 通信量级：

| 通信 | 延时 |
|---|---:|
| output projection input row broadcast | 49.170 us |
| output projection output column reduce | 393.226 us |

Post-attention LayerNorm 通信量级：

| 通信 | 延时 |
|---|---:|
| LayerNorm stats reduce | 0.778 us |
| LayerNorm stats broadcast | 0.786 us |

LayerNorm 本地 compute 为 5.120 us；参数 load 为 0.136 us。此处只把 stats exchange 和本地 norm 算在 Post-attention LayerNorm；`NormHidden[4096,2048]` hidden chunk 的 column broadcast 作为 FFN gate/up 的输入准备计入下一节。

## 4. FFN Gate/Up/Down

### Gate + Up projection

FFN gate/up 为 column-parallel projection：

```text
NormHidden[S,8192] x W_gate[8192,3584] -> Gate[S,3584]
NormHidden[S,8192] x W_up  [8192,3584] -> Up  [S,3584]
```

本地 intermediate `3584` 沿 PE row 切成 4 份，每份 `896`：

```text
I0 = [:,    0:896]
I1 = [:,  896:1792]
I2 = [:, 1792:2688]
I3 = [:, 2688:3584]
```

Gate/Up 使用 Fig.13(b) 的“转置式”切分：输入 hidden chunk 在 column 上，输出 intermediate chunk 在 row 上。

Post-attention LayerNorm 后，`NH0..NH3` 仍在第一行。进入 gate/up 前，先把这 4 个 normalized hidden chunk 沿 column broadcast 到所有 PE row：

```text
column0: NH0 from PE(0,0) -> PE(1,0), PE(2,0), PE(3,0)
column1: NH1 from PE(0,1) -> PE(1,1), PE(2,1), PE(3,1)
column2: NH2 from PE(0,2) -> PE(1,2), PE(2,2), PE(3,2)
column3: NH3 from PE(0,3) -> PE(1,3), PE(2,3), PE(3,3)
```

| 维度 | 切分方式 | 每份 shape | PE ownership |
|---|---|---|---|
| token `S` | 不切分 | `4096` | 所有 PE |
| hidden input `8192` | 按 column 切 4 份 | `NHc[4096,2048]` | column `c` |
| intermediate output `3584` | 按 row 切 4 份 | `Ir[4096,896]` | row `r` |
| gate/up weight | 各 `4 x 4` tiles | `Wg/urc[2048,896]` | `PE(r,c)` |

所以 `PE(r,c)` 产生 `Ir` 的第 `c` 个 hidden-input partial；最终沿 row 水平 reduce，而不是沿 column reduce。这是 FFN gate/up 与 QKV、output/down projection 最容易混淆的地方。

每个 PE 的 gate/up fused GEMM：

```text
PE(row r, col c):
  input  NHc [4096,2048]
  weight W_gate[r,c] [2048,896]
  weight W_up  [r,c] [2048,896]
  output partial Gate/Up Ir
```

PE 图：

```text
row0  PE(0,0): NH0[4096,2048] * Wg/u00[2048,896] -> I0p[4096,896]
      PE(0,1): NH1[4096,2048] * Wg/u01[2048,896] -> I0p[4096,896]
      PE(0,2): NH2[4096,2048] * Wg/u02[2048,896] -> I0p[4096,896]
      PE(0,3): NH3[4096,2048] * Wg/u03[2048,896] -> I0p[4096,896]

row1  PE(1,0): NH0[4096,2048] * Wg/u10[2048,896] -> I1p[4096,896]
      PE(1,1): NH1[4096,2048] * Wg/u11[2048,896] -> I1p[4096,896]
      PE(1,2): NH2[4096,2048] * Wg/u12[2048,896] -> I1p[4096,896]
      PE(1,3): NH3[4096,2048] * Wg/u13[2048,896] -> I1p[4096,896]

row2  PE(2,0): NH0[4096,2048] * Wg/u20[2048,896] -> I2p[4096,896]
      PE(2,1): NH1[4096,2048] * Wg/u21[2048,896] -> I2p[4096,896]
      PE(2,2): NH2[4096,2048] * Wg/u22[2048,896] -> I2p[4096,896]
      PE(2,3): NH3[4096,2048] * Wg/u23[2048,896] -> I2p[4096,896]

row3  PE(3,0): NH0[4096,2048] * Wg/u30[2048,896] -> I3p[4096,896]
      PE(3,1): NH1[4096,2048] * Wg/u31[2048,896] -> I3p[4096,896]
      PE(3,2): NH2[4096,2048] * Wg/u32[2048,896] -> I3p[4096,896]
      PE(3,3): NH3[4096,2048] * Wg/u33[2048,896] -> I3p[4096,896]
```

通信：

```text
row horizontal reduce:
  Gate/Up I0 = PE(0,0) + PE(0,1) + PE(0,2) + PE(0,3) -> PE(0,0)
  Gate/Up I1 = PE(1,0) + PE(1,1) + PE(1,2) + PE(1,3) -> PE(1,0)
  Gate/Up I2 = PE(2,0) + PE(2,1) + PE(2,2) + PE(2,3) -> PE(2,0)
  Gate/Up I3 = PE(3,0) + PE(3,1) + PE(3,2) + PE(3,3) -> PE(3,0)
```

第一列 PE 本地执行 SwiGLU：

```text
Act0 [4096,896] = SiLU(Gate0) * Up0 at PE(0,0)
Act1 [4096,896] = SiLU(Gate1) * Up1 at PE(1,0)
Act2 [4096,896] = SiLU(Gate2) * Up2 at PE(2,0)
Act3 [4096,896] = SiLU(Gate3) * Up3 at PE(3,0)
```

### Down projection

Down projection 需要回到 Fig.11 输入布局，因此先把每个 row 的 activation chunk 广播到本行所有 PE：

```text
row0  Act0 -> PE(0,0), PE(0,1), PE(0,2), PE(0,3)
row1  Act1 -> PE(1,0), PE(1,1), PE(1,2), PE(1,3)
row2  Act2 -> PE(2,0), PE(2,1), PE(2,2), PE(2,3)
row3  Act3 -> PE(3,0), PE(3,1), PE(3,2), PE(3,3)
```

然后计算：

```text
Act[S,3584] x W_down[3584,8192] -> FFNHidden[S,8192]
```

Down projection 又回到普通 Fig.11 GEMM 切分：

| 维度 | 切分方式 | 每份 shape | PE ownership |
|---|---|---|---|
| intermediate input `3584` | 按 row 切 4 份 | `Actr[4096,896]` | row `r` |
| hidden output `8192` | 按 column 切 4 份 | `Hc[4096,2048]` | column `c` |
| down weight | `4 x 4` tiles | `Wdrc[896,2048]` | `PE(r,c)` |

因此每行先广播 `Actr`，计算完成后每列再垂直 reduce 得到 `FFNHidden_c`。

每个 PE：

```text
PE(row r, col c):
  input  Actr [4096,896]
  weight W_down[r,c] [896,2048]
  output partial hidden chunk c [4096,2048]
```

PE 图：

```text
row0  PE(0,0): Act0[4096,896] * Wd00[896,2048] -> H0p[4096,2048]
      PE(0,1): Act0[4096,896] * Wd01[896,2048] -> H1p[4096,2048]
      PE(0,2): Act0[4096,896] * Wd02[896,2048] -> H2p[4096,2048]
      PE(0,3): Act0[4096,896] * Wd03[896,2048] -> H3p[4096,2048]

row1  PE(1,0): Act1[4096,896] * Wd10[896,2048] -> H0p[4096,2048]
      PE(1,1): Act1[4096,896] * Wd11[896,2048] -> H1p[4096,2048]
      PE(1,2): Act1[4096,896] * Wd12[896,2048] -> H2p[4096,2048]
      PE(1,3): Act1[4096,896] * Wd13[896,2048] -> H3p[4096,2048]

row2  PE(2,0): Act2[4096,896] * Wd20[896,2048] -> H0p[4096,2048]
      PE(2,1): Act2[4096,896] * Wd21[896,2048] -> H1p[4096,2048]
      PE(2,2): Act2[4096,896] * Wd22[896,2048] -> H2p[4096,2048]
      PE(2,3): Act2[4096,896] * Wd23[896,2048] -> H3p[4096,2048]

row3  PE(3,0): Act3[4096,896] * Wd30[896,2048] -> H0p[4096,2048]
      PE(3,1): Act3[4096,896] * Wd31[896,2048] -> H1p[4096,2048]
      PE(3,2): Act3[4096,896] * Wd32[896,2048] -> H2p[4096,2048]
      PE(3,3): Act3[4096,896] * Wd33[896,2048] -> H3p[4096,2048]
```

最后每列做垂直 reduce：

```text
FFNHidden0 = PE(0,0) + PE(1,0) + PE(2,0) + PE(3,0)
FFNHidden1 = PE(0,1) + PE(1,1) + PE(2,1) + PE(3,1)
FFNHidden2 = PE(0,2) + PE(1,2) + PE(2,2) + PE(3,2)
FFNHidden3 = PE(0,3) + PE(1,3) + PE(2,3) + PE(3,3)
```

FFN 通信量级：

| 通信 | 延时 |
|---|---:|
| LN output column broadcast | 393.234 us |
| gate/up horizontal reduce | 344.074 us |
| down input row broadcast | 172.050 us |
| down output column reduce | 393.226 us |

## 5. FFN output LayerNorm

Down projection 的 column reduce 后，4 个 layer output hidden chunk 位于第一行：

```text
PE(0,0): H0 [4096,2048]
PE(0,1): H1 [4096,2048]
PE(0,2): H2 [4096,2048]
PE(0,3): H3 [4096,2048]
```

当前模型在这里补一次 FFN output LayerNorm：

```text
1. 每个第一行 PE 计算 local sum/sumsq，shape [4096]
2. 第一行水平方向 reduce 到 PE(0,0)，得到全 hidden 统计
3. PE(0,0) 沿第一行 broadcast stats
4. 第一行 PE 本地完成 norm/gamma/beta
```

完成后，normalized layer output chunks 保留在第一行：

```text
PE(0,0): NormH0 [4096,2048]
PE(0,1): NormH1 [4096,2048]
PE(0,2): NormH2 [4096,2048]
PE(0,3): NormH3 [4096,2048]
```

通信量级：

| 通信 | 延时 |
|---|---:|
| FFN output LayerNorm stats reduce | 0.778 us |
| FFN output LayerNorm stats broadcast | 0.786 us |

LayerNorm 本地 compute 为 5.120 us；参数 load 为 0.136 us。当前不额外计 normalized output 的 hidden broadcast。

## 通信路径汇总

| 阶段 | PE mapping | 必要通信 | 当前通信延时 |
|---|---|---|---:|
| Initial LayerNorm | first-column hidden chunks | first-column stats reduce + broadcast | 1.564 us |
| QKV projection | row 切 `H_in=8192`，col 切 `QKV_out=1280` | input row broadcast + output column reduce | 454.684 us |
| MHA causal attention | TP-local 8Q+1KV；每 Q head 占 2 PE，交错切 query token，column-local 摆放 | Q scatter + K/V all-gather/broadcast + O gather | 110.779 us |
| Output projection | row 切 attention dim，col 切 hidden dim | input row broadcast + output column reduce | 442.396 us |
| Post-attention LayerNorm | first-row hidden chunks | stats reduce/broadcast | 1.564 us |
| FFN gate/up/down | gate/up row 切 intermediate，down row 切 intermediate、col 切 hidden | LN output column broadcast + gate/up row reduce + down row broadcast + down column reduce | 1302.584 us |
| FFN output LayerNorm | first-row hidden chunks | first-row stats reduce + broadcast | 1.564 us |

## 端到端数据 layout 变化

```text
X[S,8192]
  |
  | Initial LayerNorm:
  |   first-column hidden chunks [2048]
  v
NormX:
  4 hidden chunks [S,2048] on first column
  |
  | QKV Fig.11:
  |   row = hidden input chunk [2048]
  |   col = QKV output chunk [320]
  v
Q/K/V:
  global Q[S,64,128], K/V[S,8,128]
  |
  | TP=8
  v
TP-local Q/K/V:
  Q[S,8,128], K/V[S,1,128]
  |
  | MHA:
  |   PE pair = 1 Q head
  |   pair 内按 even/odd query token 交错切分
  v
O_query_head_shards:
  16 x O[S/2,1,128]
  |
  | gather/re-layout
  v
O_for_oproj:
  4 x O_chunk[S,256]
  |
  | output projection Fig.11
  v
Hidden:
  4 hidden chunks [S,2048] on first row
  |
  | post-attention LayerNorm Fig.13(c)
  v
NormHidden:
  4 hidden chunks [S,2048] on first row
  |
  | column broadcast to all rows
  |
  | FFN gate/up Fig.13(b)
  v
Act:
  4 intermediate chunks [S,896]
  |
  | down projection Fig.11
  v
Layer output:
  4 hidden chunks [S,2048] on first row
  |
  | FFN output LayerNorm
  v
NormLayerOutput:
  4 hidden chunks [S,2048] on first row
```

## 为什么采用 Q-head × 交错 query-token mapping

纯 prefill 的 attention 是 causal triangular：

```text
score_count_per_head = S * (S + 1) / 2
```

TP=8 后单个 array 只有 8 个 Q heads；若只按 head 切分，会有 8 个 PE 空闲。因此每个 Q head 再分给两个 PE。

这里切的是 **query token**，且采用偶/奇交错分配。每个 PE 对自己负责的 query 读取完整 KV prefix，因此无需合并 online softmax。它不同于沿 KV sequence 切分：后者才需要跨 PE 合并 `max/sum` 和 partial output。

当前 mapping 的代价主要是：

```text
1. 将 Q 按 `(head, query parity)` scatter 到 16 个 PE
2. 将同一份 TP-local K/V all-gather 并广播到 16 个 PE
3. attention 输出 gather 回 Fig.11 GEMM layout
```

在 `S=4096` 的当前结果里，这三项通信合计 `110.779 us`，高于单 PE causal attention 计算时间 `83.561 us`，所以修正后的 MHA overlap 下界主要是片内通信受限。
