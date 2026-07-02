# Qwen3-235B-A22B Prefill + MoE 数据流图

本文对应 `Qwen3_Prefill建模结果.md` 中的 Step 7 配置，只画单个物理 device 的 4x4 PE 阵列内数据流：

```text
single device = one (ep_rank, tp_rank)
global batch = 4
EP = 4, so each EP rank owns one batch item
TP = 4, so each device owns one TP shard inside that EP rank
S = 4096
H = 4096
head_dim = 128
global Q heads = 64
global KV heads = 4
TP-local Q heads = 64 / 4 = 16
TP-local KV heads = 4 / 4 = 1
TP-local attention dim = 16 * 128 = 2048
TP-local QKV output width = 2048 + 2 * 128 = 2304
EP-local experts = 128 / 4 = 32
routed assignments per EP rank = 4096 * 8 / 4 = 8192
tokens per local expert = 8192 / 32 = 256
TP-local MoE intermediate = 1536 / 4 = 384
```

4x4 PE 坐标：

```text
        col0        col1        col2        col3
row0    PE(0,0)     PE(0,1)     PE(0,2)     PE(0,3)
row1    PE(1,0)     PE(1,1)     PE(1,2)     PE(1,3)
row2    PE(2,0)     PE(2,1)     PE(2,2)     PE(2,3)
row3    PE(3,0)     PE(3,1)     PE(3,2)     PE(3,3)
```

## 总览

```mermaid
flowchart TD
    X["EP-local input X<br/>[S=4096, H=4096]"]
    InitLN["0. Initial LayerNorm<br/>first-column chunks<br/>[4096,1024] per PE"]
    QKV["1. QKV projection<br/>[4096,4096] x [4096,2304]<br/>per PE [4096,1024] x [1024,576]"]
    Q["TP-local Q<br/>[4096,16,128]"]
    KV["TP-local K/V<br/>K [4096,1,128]<br/>V [4096,1,128]"]
    MHA["2. Causal MHA<br/>16 Q heads on 16 PE<br/>per PE 1 Q head x full sequence"]
    O["Attention output O<br/>[4096,2048]"]
    OProj["3a. Output projection<br/>[4096,2048] x [2048,4096]<br/>per PE [4096,512] x [512,1024]"]
    PostLN["3b. Post-attention LayerNorm<br/>first-row chunks"]
    NH["NormHidden<br/>[4096,4096] first-row chunks"]
    Router["Router/topk result assumed<br/>not modeled as compute"]
    MoE["4. EP-local MoE<br/>includes NH column broadcast<br/>32 experts serial"]
    MoeLN["5. MoE output LayerNorm<br/>first-row chunks"]
    Y["Layer output shard<br/>[tokens,4096] per expert output"]

    X --> InitLN
    InitLN --> QKV
    QKV --> Q
    QKV --> KV
    Q --> MHA
    KV --> MHA
    MHA --> O
    O --> OProj
    OProj --> PostLN
    PostLN --> NH
    NH --> Router
    Router --> MoE
    MoE --> MoeLN
    MoeLN --> Y
```

| 阶段 | PE row 表示 | PE column 表示 | 主要通信 | 当前通信延时 |
|---|---|---|---|---:|
| Initial LayerNorm | first-column hidden chunks `Xr[4096,1024]` | 不使用 column 并行 | first-column stats reduce + broadcast | 1.564 us |
| QKV projection | hidden input chunk `Xr[4096,1024]` | QKV output chunk `Yc[4096,576]` | input row broadcast + output column reduce | 307.228 us |
| MHA causal attention | Q head offset inside each QKV column | QKV column group / 4 Q heads | Q scatter + K/V all-gather/broadcast + O gather | 147.628 us |
| Output projection | attention input chunk `Or[4096,512]` | hidden output chunk `Hc[4096,1024]` | O row broadcast + hidden column reduce | 294.940 us |
| Post-attention LayerNorm | first-row hidden chunks `Hc[4096,1024]` | 不使用 column 并行 | stats reduce/broadcast | 1.564 us |
| MoE gate/up/down | local intermediate chunk `Ir[256,96]` | hidden chunk `Xc[256,1024]` | LN output column broadcast + gate/up row reduce + down row broadcast + down column reduce | 701.650 us |
| MoE output LayerNorm | first-row hidden chunks `Hc[4096,1024]` | 不使用 column 并行 | first-row stats reduce + broadcast | 1.564 us |

## 1. QKV Projection

单 device 内 QKV GEMM：

```text
X[4096,4096] x Wqkv[4096,2304] -> QKV[4096,2304]
```

切分：

```text
X0 = X[:,    0:1024]  shape [4096,1024]
X1 = X[:, 1024:2048]  shape [4096,1024]
X2 = X[:, 2048:3072]  shape [4096,1024]
X3 = X[:, 3072:4096]  shape [4096,1024]

Y0 = QKV[:,    0: 576]  = Q h0-h3    + K dim   0:32  + V dim   0:32
Y1 = QKV[:,  576:1152]  = Q h4-h7    + K dim  32:64  + V dim  32:64
Y2 = QKV[:, 1152:1728]  = Q h8-h11   + K dim  64:96  + V dim  64:96
Y3 = QKV[:, 1728:2304]  = Q h12-h15  + K dim  96:128 + V dim  96:128
```

PE mapping：

```text
row0  PE(0,0): X0 * W00[1024,576] -> Y0p[4096,576]
      PE(0,1): X0 * W01[1024,576] -> Y1p[4096,576]
      PE(0,2): X0 * W02[1024,576] -> Y2p[4096,576]
      PE(0,3): X0 * W03[1024,576] -> Y3p[4096,576]

row1  PE(1,0): X1 * W10[1024,576] -> Y0p[4096,576]
      PE(1,1): X1 * W11[1024,576] -> Y1p[4096,576]
      PE(1,2): X1 * W12[1024,576] -> Y2p[4096,576]
      PE(1,3): X1 * W13[1024,576] -> Y3p[4096,576]

row2  PE(2,0): X2 * W20[1024,576] -> Y0p[4096,576]
      PE(2,1): X2 * W21[1024,576] -> Y1p[4096,576]
      PE(2,2): X2 * W22[1024,576] -> Y2p[4096,576]
      PE(2,3): X2 * W23[1024,576] -> Y3p[4096,576]

row3  PE(3,0): X3 * W30[1024,576] -> Y0p[4096,576]
      PE(3,1): X3 * W31[1024,576] -> Y1p[4096,576]
      PE(3,2): X3 * W32[1024,576] -> Y2p[4096,576]
      PE(3,3): X3 * W33[1024,576] -> Y3p[4096,576]
```

数据流：

```mermaid
flowchart LR
    X0["X0 [4096,1024]<br/>loaded by PE(0,0)"]
    X1["X1 [4096,1024]<br/>loaded by PE(1,0)"]
    X2["X2 [4096,1024]<br/>loaded by PE(2,0)"]
    X3["X3 [4096,1024]<br/>loaded by PE(3,0)"]

    RB["row broadcast<br/>Xr -> PE(r,0..3)"]
    GEMM["16 PE local GEMMs<br/>Xr x Wrc -> Ycp"]
    CR["column reduce<br/>Yc = sum_r Ycp"]
    Roots["first row roots<br/>PE(0,c) owns Yc"]

    X0 --> RB
    X1 --> RB
    X2 --> RB
    X3 --> RB
    RB --> GEMM --> CR --> Roots
```

QKV 结束后的 first-row ownership：

```text
PE(0,0): Q h0-h3    + K/V dim   0:32
PE(0,1): Q h4-h7    + K/V dim  32:64
PE(0,2): Q h8-h11   + K/V dim  64:96
PE(0,3): Q h12-h15  + K/V dim  96:128
```

通信量：

| 通信 | 数据粒度 | 延时 |
|---|---:|---:|
| QKV input row broadcast | `Xr[4096,1024]` | 196.626 us |
| QKV output column reduce | `Yc[4096,576]` partial | 110.602 us |

## 2. Causal MHA

TP4 后单 device 有 `16 Q heads + 1 KV head`。因此这次不需要再切 query token；16 个 PE 刚好一 PE 一个完整 Q head。

Q scatter mapping：

```text
        col0             col1             col2             col3
row0    Q h0             Q h4             Q h8             Q h12
row1    Q h1             Q h5             Q h9             Q h13
row2    Q h2             Q h6             Q h10            Q h14
row3    Q h3             Q h7             Q h11            Q h15
```

每个 PE 的 attention：

```text
Q_pe [4096,1,128]
K    [4096,1,128]
V    [4096,1,128]

scores = causal(Q_pe x K^T)       # [4096,4096] lower-triangular
prob   = softmax(scores)
O_pe   = prob x V -> [4096,1,128]
```

K/V 分发数据流：

```mermaid
flowchart TD
    C0["PE(0,0)<br/>K/V dim 0:32"]
    C1["PE(0,1)<br/>K/V dim 32:64"]
    C2["PE(0,2)<br/>K/V dim 64:96"]
    C3["PE(0,3)<br/>K/V dim 96:128"]
    AG["first-row all-gather<br/>each first-row PE gets full K/V [4096,1,128]"]
    CB["column broadcast<br/>full K/V -> all rows"]
    ALL["all 16 PE<br/>share full K/V stream"]

    C0 --> AG
    C1 --> AG
    C2 --> AG
    C3 --> AG
    AG --> CB --> ALL
```

完整 MHA 数据流：

```mermaid
flowchart LR
    Qroots["Q at first row roots<br/>4 heads per root"]
    Qscat["Q scatter in 4 waves<br/>1 head per PE"]
    KVdist["K/V all-gather + broadcast<br/>full K/V to all PE"]
    Attn["16 independent causal heads<br/>one Q head per PE"]
    Ogather["O gather to left edge<br/>one O chunk per PE row"]
    OprojLayout["O chunks for output projection<br/>O0..O3 [4096,512]"]

    Qroots --> Qscat --> Attn
    KVdist --> Attn
    Attn --> Ogather --> OprojLayout
```

MHA 输出 gather 后，转成 Fig. 11 output-projection 输入布局：

```text
PE(0,0): O0 = O[:,    0: 512] = heads h0-h3
PE(1,0): O1 = O[:,  512:1024] = heads h4-h7
PE(2,0): O2 = O[:, 1024:1536] = heads h8-h11
PE(3,0): O3 = O[:, 1536:2048] = heads h12-h15
```

通信量：

| 通信 | 数据粒度 | 延时 |
|---|---:|---:|
| Q scatter, 4 waves | `Q_head[4096,128]` per message | 32.816 us |
| K/V first-row all-gather | `K/V_slice[4096,2,32]` | 24.588 us |
| K/V column broadcast | full `K/V[4096,2,128]` | 49.170 us |
| O gather to output projection layout | `O_head[4096,128]` per PE | 45.082 us |

## 3. Output Projection 和 Post-attention LayerNorm

Output projection：

```text
O[4096,2048] x Wo[2048,4096] -> Hidden[4096,4096]
```

切分：

```text
O0 = O[:,    0: 512]  shape [4096,512]
O1 = O[:,  512:1024]  shape [4096,512]
O2 = O[:, 1024:1536]  shape [4096,512]
O3 = O[:, 1536:2048]  shape [4096,512]

H0 = Hidden[:,    0:1024]
H1 = Hidden[:, 1024:2048]
H2 = Hidden[:, 2048:3072]
H3 = Hidden[:, 3072:4096]
```

PE mapping：

```text
row0  PE(0,0): O0 * Wo00[512,1024] -> H0p[4096,1024]
      PE(0,1): O0 * Wo01[512,1024] -> H1p[4096,1024]
      PE(0,2): O0 * Wo02[512,1024] -> H2p[4096,1024]
      PE(0,3): O0 * Wo03[512,1024] -> H3p[4096,1024]

row1  PE(1,0): O1 * Wo10[512,1024] -> H0p[4096,1024]
      PE(1,1): O1 * Wo11[512,1024] -> H1p[4096,1024]
      PE(1,2): O1 * Wo12[512,1024] -> H2p[4096,1024]
      PE(1,3): O1 * Wo13[512,1024] -> H3p[4096,1024]

row2  PE(2,0): O2 * Wo20[512,1024] -> H0p[4096,1024]
      PE(2,1): O2 * Wo21[512,1024] -> H1p[4096,1024]
      PE(2,2): O2 * Wo22[512,1024] -> H2p[4096,1024]
      PE(2,3): O2 * Wo23[512,1024] -> H3p[4096,1024]

row3  PE(3,0): O3 * Wo30[512,1024] -> H0p[4096,1024]
      PE(3,1): O3 * Wo31[512,1024] -> H1p[4096,1024]
      PE(3,2): O3 * Wo32[512,1024] -> H2p[4096,1024]
      PE(3,3): O3 * Wo33[512,1024] -> H3p[4096,1024]
```

数据流：

```mermaid
flowchart LR
    Oleft["left-edge O chunks<br/>PE(r,0) owns Or"]
    ORB["row broadcast<br/>Or -> PE(r,0..3)"]
    GEMM["output projection GEMM<br/>Or x Worc -> Hcp"]
    Hred["column reduce<br/>Hc = sum_r Hcp"]
    LNstats["LayerNorm stats<br/>first-row horizontal reduce/broadcast"]
    LNlocal["local norm + gamma/beta<br/>on first row"]
    NHrow["first row owns NH0..NH3<br/>broadcast counted in MoE"]

    Oleft --> ORB --> GEMM --> Hred --> LNstats --> LNlocal --> NHrow
```

LayerNorm 之后的阵列状态：

```text
row0  NH0[4096,1024]  NH1[4096,1024]  NH2[4096,1024]  NH3[4096,1024]
```

通信量：

| 通信 | 数据粒度 | 延时 |
|---|---:|---:|
| O input row broadcast | `Or[4096,512]` | 98.322 us |
| output projection column reduce | `Hc[4096,1024]` partial | 196.618 us |
| LayerNorm stats reduce | `sum/sumsq[4096]` | 0.778 us |
| LayerNorm stats broadcast | `stats[4096]` | 0.786 us |

LayerNorm 本地 compute 为 2.560 us；参数 load 为 0.134 us。`NHc[4096,1024]` 的 column broadcast 不计在 Post-attention LayerNorm，作为 MoE gate/up 的输入准备计入下一节。

## 4. MoE Gate/Up/Down

Router softmax/topk 和跨 device EP all-to-all 不在当前模型中计入。这里假设路由结果已经形成，并且每个 EP rank 内 32 个 local experts 均匀处理：

```text
local experts = 32
tokens per expert = 256
```

下面画一个 expert 的数据流；`group_size=1` 时这张图串行重复 32 次。

### 4.1 Gate + Up

Post-attention LayerNorm 后，`NH0..NH3` 仍在第一行。进入 MoE gate/up 前，先把这 4 个 normalized hidden chunk 沿 column broadcast 到所有 PE row。该 full-sequence broadcast 是每层一次，不随 32 个 local experts 重复计数：

```text
column0: NH0 from PE(0,0) -> PE(1,0), PE(2,0), PE(3,0)
column1: NH1 from PE(0,1) -> PE(1,1), PE(2,1), PE(3,1)
column2: NH2 from PE(0,2) -> PE(1,2), PE(2,2), PE(3,2)
column3: NH3 from PE(0,3) -> PE(1,3), PE(2,3), PE(3,3)
```

单 expert 的 gate/up：

```text
X_e[256,4096] x W_gate[4096,384] -> Gate[256,384]
X_e[256,4096] x W_up  [4096,384] -> Up  [256,384]
```

当前建模口径是：gate 和 up 共用同一套 PE/MAC 资源，计算时间按单个 projection 的 2 倍计入。也就是说，这里可以理解为调度上连续执行两个 GEMM，或者拼成 `[4096,768]` 的大权重矩阵但仍消耗 2 倍 MAC 数；不假设硬件有两套独立 MAC 让两支完全并行。

切分：

```text
X0 = X_e[:,    0:1024]  shape [256,1024]
X1 = X_e[:, 1024:2048]  shape [256,1024]
X2 = X_e[:, 2048:3072]  shape [256,1024]
X3 = X_e[:, 3072:4096]  shape [256,1024]

I0 = intermediate[:,   0: 96]
I1 = intermediate[:,  96:192]
I2 = intermediate[:, 192:288]
I3 = intermediate[:, 288:384]
```

Gate/up 使用 Fig. 13(b) 的转置式 layout：

```text
row r    owns intermediate output chunk Ir[256,96]
column c owns hidden input chunk Xc[256,1024]
PE(r,c)  computes partial Ir from Xc
```

PE mapping：

```text
row0  PE(0,0): X0 * Wg/u00[1024,96] -> I0p[256,96]
      PE(0,1): X1 * Wg/u01[1024,96] -> I0p[256,96]
      PE(0,2): X2 * Wg/u02[1024,96] -> I0p[256,96]
      PE(0,3): X3 * Wg/u03[1024,96] -> I0p[256,96]

row1  PE(1,0): X0 * Wg/u10[1024,96] -> I1p[256,96]
      PE(1,1): X1 * Wg/u11[1024,96] -> I1p[256,96]
      PE(1,2): X2 * Wg/u12[1024,96] -> I1p[256,96]
      PE(1,3): X3 * Wg/u13[1024,96] -> I1p[256,96]

row2  PE(2,0): X0 * Wg/u20[1024,96] -> I2p[256,96]
      PE(2,1): X1 * Wg/u21[1024,96] -> I2p[256,96]
      PE(2,2): X2 * Wg/u22[1024,96] -> I2p[256,96]
      PE(2,3): X3 * Wg/u23[1024,96] -> I2p[256,96]

row3  PE(3,0): X0 * Wg/u30[1024,96] -> I3p[256,96]
      PE(3,1): X1 * Wg/u31[1024,96] -> I3p[256,96]
      PE(3,2): X2 * Wg/u32[1024,96] -> I3p[256,96]
      PE(3,3): X3 * Wg/u33[1024,96] -> I3p[256,96]
```

Gate/up partial 沿 row 做水平 reduce：

```text
Gate0/Up0 -> PE(0,0)
Gate1/Up1 -> PE(1,0)
Gate2/Up2 -> PE(2,0)
Gate3/Up3 -> PE(3,0)
```

这里明确采用方案 A：Gate 和 Up 都在 SwiGLU 之前完成 row reduce。也就是先得到完整的 `Gate_r` 和 `Up_r`，再做激活和逐元素乘法；不把 `SiLU(Gate_r)` 广播到各 column 去和 Up partial 相乘。

第一列 PE 本地做 SwiGLU：

```text
Act0[256,96] = SiLU(Gate0) * Up0 at PE(0,0)
Act1[256,96] = SiLU(Gate1) * Up1 at PE(1,0)
Act2[256,96] = SiLU(Gate2) * Up2 at PE(2,0)
Act3[256,96] = SiLU(Gate3) * Up3 at PE(3,0)
```

### 4.2 Down Projection

Down projection：

```text
Act[256,384] x W_down[384,4096] -> Y_e[256,4096]
```

先把左侧 PE 上的 activation chunk 沿 row broadcast：

```text
row0  Act0 -> PE(0,0), PE(0,1), PE(0,2), PE(0,3)
row1  Act1 -> PE(1,0), PE(1,1), PE(1,2), PE(1,3)
row2  Act2 -> PE(2,0), PE(2,1), PE(2,2), PE(2,3)
row3  Act3 -> PE(3,0), PE(3,1), PE(3,2), PE(3,3)
```

然后回到 Fig. 11 普通 GEMM layout：

```text
row r    owns Actr[256,96]
column c owns hidden output chunk Hc[256,1024]
PE(r,c)  computes Hc partial from Actr
```

PE mapping：

```text
row0  PE(0,0): Act0 * Wd00[96,1024] -> H0p[256,1024]
      PE(0,1): Act0 * Wd01[96,1024] -> H1p[256,1024]
      PE(0,2): Act0 * Wd02[96,1024] -> H2p[256,1024]
      PE(0,3): Act0 * Wd03[96,1024] -> H3p[256,1024]

row1  PE(1,0): Act1 * Wd10[96,1024] -> H0p[256,1024]
      PE(1,1): Act1 * Wd11[96,1024] -> H1p[256,1024]
      PE(1,2): Act1 * Wd12[96,1024] -> H2p[256,1024]
      PE(1,3): Act1 * Wd13[96,1024] -> H3p[256,1024]

row2  PE(2,0): Act2 * Wd20[96,1024] -> H0p[256,1024]
      PE(2,1): Act2 * Wd21[96,1024] -> H1p[256,1024]
      PE(2,2): Act2 * Wd22[96,1024] -> H2p[256,1024]
      PE(2,3): Act2 * Wd23[96,1024] -> H3p[256,1024]

row3  PE(3,0): Act3 * Wd30[96,1024] -> H0p[256,1024]
      PE(3,1): Act3 * Wd31[96,1024] -> H1p[256,1024]
      PE(3,2): Act3 * Wd32[96,1024] -> H2p[256,1024]
      PE(3,3): Act3 * Wd33[96,1024] -> H3p[256,1024]
```

最后每列垂直 reduce：

```text
Y_e0 = PE(0,0) + PE(1,0) + PE(2,0) + PE(3,0) -> PE(0,0)
Y_e1 = PE(0,1) + PE(1,1) + PE(2,1) + PE(3,1) -> PE(0,1)
Y_e2 = PE(0,2) + PE(1,2) + PE(2,2) + PE(3,2) -> PE(0,2)
Y_e3 = PE(0,3) + PE(1,3) + PE(2,3) + PE(3,3) -> PE(0,3)
```

MoE 单 expert 数据流：

```mermaid
flowchart LR
    Xe["routed tokens for expert e<br/>Xe [256,4096]"]
    Split["split hidden into X0..X3<br/>each [256,1024]"]
    GU["gate/up GEMM<br/>same PE/MAC, time = 2x single proj<br/>2 x [256,1024] x [1024,96] per PE"]
    Rred["row reduce<br/>Gate/Up chunks to first column"]
    SwiGLU["SwiGLU<br/>Act0..Act3 [256,96]"]
    RB["row broadcast<br/>Actr to PE(r,0..3)"]
    Down["down GEMM<br/>[256,96] x [96,1024] per PE"]
    Cred["column reduce<br/>Y_e chunks [256,1024]"]
    Store["store / hand off expert output<br/>Y_e [256,4096]"]

    Xe --> Split --> GU --> Rred --> SwiGLU --> RB --> Down --> Cred --> Store
```

MoE serial baseline 的通信量：

| 通信 | 单 expert 延时 | 32 experts 总延时 |
|---|---:|---:|
| LN output column broadcast | 196.626 us | 196.626 us |
| gate/up horizontal reduce | 2.314 us | 74.048 us |
| down input row broadcast | 1.170 us | 37.440 us |
| down output column reduce | 12.298 us | 393.536 us |
| MoE communication total | 15.782 us | 701.650 us |

## 5. MoE output LayerNorm

MoE down/recombine 后，layer output hidden chunks 位于第一行。当前模型在这里补一次 MoE output LayerNorm，口径与 Post-attention LayerNorm 相同：只计 first-row stats reduce/broadcast、本地 norm/gamma/beta，不额外计后续 hidden broadcast。

| 通信 | 延时 |
|---|---:|
| MoE output LayerNorm stats reduce | 0.778 us |
| MoE output LayerNorm stats broadcast | 0.786 us |

LayerNorm 本地 compute 为 2.560 us；参数 load 为 0.134 us。

## 端到端 Layout 变化

```text
X[S,4096]
  |
  | initial LayerNorm on first-column chunks
  v
NormX:
  4 hidden chunks [S,1024] on first column
  |
  | QKV Fig. 11:
  |   row = hidden input chunk [1024]
  |   col = QKV output chunk [576]
  v
Q/K/V:
  Q[S,16,128], K/V[S,1,128]
  |
  | MHA:
  |   16 PE = 16 Q heads
  |   every PE receives full K/V stream
  v
O_head_shards:
  16 x O[S,1,128]
  |
  | gather/re-layout
  v
O_for_oproj:
  4 x O_chunk[S,512]
  |
  | output projection Fig. 11
  v
Hidden:
  4 hidden chunks [S,1024] on first row
  |
  | post-attention LayerNorm Fig.13(c)
  v
NormHidden:
  4 hidden chunks [S,1024] on first row
  |
  | column broadcast to all rows, counted in MoE gate/up
  |
  | route to 32 local experts, balanced assumption
  v
Expert input:
  32 waves x X_e[256,4096]
  |
  | MoE gate/up Fig. 13(b):
  |   row = intermediate chunk [96]
  |   col = hidden chunk [1024]
  v
Act:
  4 intermediate chunks [256,96]
  |
  | MoE down Fig. 11:
  |   row = intermediate chunk [96]
  |   col = hidden output chunk [1024]
  v
Expert output:
  32 waves x Y_e[256,4096]
  |
  | MoE output LayerNorm Fig.13(c)
  v
Layer output:
  4 normalized hidden chunks [S,1024] on first row
```

## 与 Llama2 Prefill 图的关键差异

- Qwen3 hidden size 是 `4096`，所以所有 GEMM 的 hidden chunk 是 `1024`，不是 Llama2-70B 的 `2048`。
- Qwen3 在 TP4 后每个 device 有 `16` 个 Q head 和 `1` 个 KV head；16 个 PE 正好一 PE 一个 Q head，因此 MHA 不再需要偶/奇 query-token 交错切分。
- K/V 仍然先在第一行按 feature slice 形成 `32+32+32+32`，MHA 前 all-gather 成完整 `K/V[4096,1,128]`，再沿列广播给全部 PE。
- FFN 被 MoE 替代：单 device 只建模 EP-local 的 32 个专家，且按均匀路由假设每个专家处理 256 个 token-expert assignments。
- 本图不包含跨 TP all-reduce、跨 EP all-to-all、router softmax/topk，也不把 4 个 EP ranks 串行相加。
