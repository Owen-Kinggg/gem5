# Attention 三种场景的数据流与 PE 切分

本文只讨论单个 4x4 PE 阵列里的 MHA/GQA attention 切分。Llama2-70B 参数为：

- Q heads = 64
- KV heads = 8
- GQA group size = 8，也就是每个 KV head 被 8 个 Q head 共享
- head_dim = 128

下面图中一个 4x4 PE 阵列写成：

```text
        col0        col1        col2        col3
row0    PE0         PE1         PE2         PE3
row1    PE4         PE5         PE6         PE7
row2    PE8         PE9         PE10        PE11
row3    PE12        PE13        PE14        PE15
```

## 场景 1：纯 Prefill，大块 S=4096

### 推荐切法：按 Q head shard 切

这是当前 `Prefill建模结果.md` 使用的方案。8 个 KV group 映射到 16 个 PE，每个 KV group 占 2 个 PE；每个 PE 做 4 个 Q head。

```text
KV group 0: K/V h0 shared by Q h0-h7
  PE0: Q h0-h3  x K/V h0 full causal S
  PE1: Q h4-h7  x K/V h0 full causal S

KV group 1: K/V h1 shared by Q h8-h15
  PE2: Q h8-h11  x K/V h1 full causal S
  PE3: Q h12-h15 x K/V h1 full causal S

...

KV group 7: K/V h7 shared by Q h56-h63
  PE14: Q h56-h59 x K/V h7 full causal S
  PE15: Q h60-h63 x K/V h7 full causal S
```

PE 图：

```text
row0    PE0: h0-h3/KV0      PE1: h4-h7/KV0      PE2: h8-h11/KV1     PE3: h12-h15/KV1
row1    PE4: h16-h19/KV2    PE5: h20-h23/KV2    PE6: h24-h27/KV3    PE7: h28-h31/KV3
row2    PE8: h32-h35/KV4    PE9: h36-h39/KV4    PE10:h40-h43/KV5    PE11:h44-h47/KV5
row3    PE12:h48-h51/KV6    PE13:h52-h55/KV6    PE14:h56-h59/KV7    PE15:h60-h63/KV7
```

数据流：

```text
Q shard per PE:
  Q[S,4,128]

K/V per KV group:
  K[S,1,128], V[S,1,128]

For each KV group pair:
  one PE/local 3DDRAM streams K/V tiles
      -> tile pair exchange to sibling PE
      -> both PEs compute independent Q-head shards

PE0/PE1 example:
  K/V h0 tile stream
      +--> PE0: Q h0-h3  -> scores/probs -> O h0-h3
      +--> PE1: Q h4-h7  -> scores/probs -> O h4-h7

Then:
  16 PE head-sharded O[S,4,128]
      -> gather/re-layout
      -> O[S,1024] for output projection
```

为什么这个场景不建议按 sequence 对半切：纯 prefill 是 causal triangular attention。若简单按 KV sequence 前后对半切，前半 KV block 被更多 query token 访问，负载明显大于后半；同时还要做 online softmax stats 和 partial O reduce。当前 `S=4096` 模型里，按 Q head 切的 K/V tile pair exchange 是 16.394 us，小于 sequence split 带来的额外规约和不均衡风险。

## 场景 2：Decode，S_new=1，batch=1，history L 很长

### 推荐切法：按 KV/history sequence 切

Decode 只有 1 个新 token，所以没有 prefill 的三角不均衡。每个 query 都看完整历史 KV cache。此时若是 memory-bound，应优先把 KV cache 在 sequence 维对半切，减少每 PE 的 KV 读取量。

以一个 KV group 为例：

```text
Q h0-h7 for one new token
K/V h0 cache length L

PE0: K/V h0 [0 : L/2]     with Q h0-h7
PE1: K/V h0 [L/2 : L]     with Q h0-h7
```

PE 图：

```text
row0    PE0: KV0 left half   PE1: KV0 right half   PE2: KV1 left half   PE3: KV1 right half
row1    PE4: KV2 left half   PE5: KV2 right half   PE6: KV3 left half   PE7: KV3 right half
row2    PE8: KV4 left half   PE9: KV4 right half   PE10:KV5 left half   PE11:KV5 right half
row3    PE12:KV6 left half   PE13:KV6 right half   PE14:KV7 left half   PE15:KV7 right half
```

数据流：

```text
For each KV group pair:
  broadcast Q[1,8,128] to both PEs

  PE even:
    scores_left = Q[1,8,128] x K_left[L/2,128]^T
    local softmax stats: max_left, sum_left
    partial O_left = P_left x V_left

  PE odd:
    scores_right = Q[1,8,128] x K_right[L/2,128]^T
    local softmax stats: max_right, sum_right
    partial O_right = P_right x V_right

  pair reduce:
    global max/sum = combine(max_left/sum_left, max_right/sum_right)
    O = rescale(O_left) + rescale(O_right)
```

为什么这个场景 sequence split 更好：

- 按 Q head 切时，PE0/PE1 都要读完整 K/V cache，或者一侧读完后 tile 复制给另一侧。
- 按 KV sequence 切时，每个 PE 只读一半 K/V。
- Decode `S_new=1` 的 softmax stats 和 O partial reduce 很小，当前 BookSim 量级只有几十 ns：
  - softmax stats pair exchange: 0.011 us
  - O partial BF16 exchange: 0.026 us
  - O partial FP32 exchange: 0.042 us

所以 memory-bound decode 下，用几十 ns 的规约换每 PE KV load 减半，是划算的。

## 场景 3：多轮多话/增量 Prefill，history L_hist=16k，新增 L_new=1k

### 问题拆分

新增 1k token 的 attention 可以拆成两块：

```text
Q_new[1024] attends to:

1. History block:
   K/V_hist[16384]
   shape = [L_new, L_hist]
   这是 dense rectangular attention，没有 causal 三角不均衡。

2. New block:
   K/V_new[1024]
   shape = [L_new, L_new]
   这是新增 token 内部的 causal triangular attention。
```

总 score 数量级：

```text
history scores per head = 1024 * 16384 = 16,777,216
new causal scores/head  = 1024 * 1025 / 2 = 524,800
```

history block 约占 attention scores 的 96.97%。因此这类场景应主要按 history KV 访存优化。

### 推荐切法：history 按 KV sequence 切，new block 使用同一 PE pair 合并

每个 KV group 仍占两个 PE，但 PE0/PE1 不再切 Q head，而是切 KV sequence：

```text
PE0: K/V_hist h0 [0 : 8k]      + K/V_new h0 causal-left tiles
PE1: K/V_hist h0 [8k : 16k]    + K/V_new h0 causal-right tiles

Both PEs receive Q_new h0-h7 [1024,8,128]
```

PE 图：

```text
row0    PE0: KV0 hist[0:8k]     PE1: KV0 hist[8k:16k]    PE2: KV1 hist[0:8k]     PE3: KV1 hist[8k:16k]
row1    PE4: KV2 hist[0:8k]     PE5: KV2 hist[8k:16k]    PE6: KV3 hist[0:8k]     PE7: KV3 hist[8k:16k]
row2    PE8: KV4 hist[0:8k]     PE9: KV4 hist[8k:16k]    PE10:KV5 hist[0:8k]     PE11:KV5 hist[8k:16k]
row3    PE12:KV6 hist[0:8k]     PE13:KV6 hist[8k:16k]    PE14:KV7 hist[0:8k]     PE15:KV7 hist[8k:16k]
```

数据流：

```text
For each KV group pair:

  Input:
    Q_new[1024,8,128] is available to both PEs in the pair
    K/V_hist[16384,1,128] is split by sequence
    K/V_new[1024,1,128] is produced by QKV projection for current chunk

  History attention:
    PE even:
      scores_hist_left = Q_new x K_hist_left^T
      stats_left, O_hist_left

    PE odd:
      scores_hist_right = Q_new x K_hist_right^T
      stats_right, O_hist_right

  New-token causal attention:
    Use the same online-softmax accumulator.
    K/V_new can be tiled; because this block is only 1k causal, it is much smaller
    than the 16k history rectangle.

  Pair combine:
    reduce max/sum across:
      history-left, history-right, new-causal local tiles
    rescale partial O
    O_new = O_hist_left + O_hist_right + O_new_causal

  Output:
    O_new[1024,8,128] for this KV group
      -> gather/re-layout
      -> O_new[1024,8192] / TP-local output-projection input
```

### Online softmax 合并公式

这个场景不能先分别 softmax 再直接相加，必须用 online softmax 的 max/sum 规约。

对两个 KV partition：

```text
m = max(m0, m1)
l = exp(m0 - m) * l0 + exp(m1 - m) * l1
O = (exp(m0 - m) * l0 * O0 + exp(m1 - m) * l1 * O1) / l
```

如果再加新 token causal block，就继续把 `(m2, l2, O2)` 合并进去即可。

### 为什么这个场景推荐 sequence split

- history=16k 是主成本，占约 97% score。
- history block 是 rectangular dense attention，不存在 prefill 全序列对半切时的 3:1 causal 不均衡。
- sequence split 让每 PE 的 history K/V 读取近似减半。
- 额外 softmax stats 和 O partial reduce 的通信规模是 `L_new x heads x head_dim`，远小于读取 16k history KV 的持续流量。

因此，对于 `history=16k, new=1k` 的多轮多话增量 prefill，推荐使用：

```text
KV group 内 pair-wise sequence split
而不是 pair-wise Q head split
```

也就是说，新增 chunk 长度已经不是 1，但只要历史 KV 很长、history attention 占主导，就应该更接近 decode 的 memory-bound 策略，而不是纯 prefill 的 head-shard 策略。

## 多轮对话 Prefill 的 S:L 分界

令：

```text
S = 本轮新增 token 数
L = 已有 history KV 长度
```

比较两个方案：

```text
方案 A：pair 内按 Q head 切
  PE0: Q h0-h3 attend full K/V [L + S]
  PE1: Q h4-h7 attend full K/V [L + S]

方案 B：pair 内按 KV sequence 切
  PE0: Q h0-h7 attend K/V left partition
  PE1: Q h0-h7 attend K/V right partition
  然后 pair 内合并 online softmax stats 和 partial O
```

### 计算量比较

新增 chunk 的 attention 可以拆成：

```text
history rectangle: S * L
new causal block : S * (S + 1) / 2
```

方案 A 的每 PE score 工作量近似：

```text
A_per_PE ~= 4 * (S*L + S^2/2)
         = 4SL + 2S^2
```

方案 B 若简单把 `K_new` 前后对半切，history 部分均衡，但 new causal block 左半更重。较重 PE 的 score 工作量近似：

```text
B_per_PE_max ~= 8 * (S*L/2 + 3S^2/8)
             = 4SL + 3S^2
```

所以 B 相比 A 的计算侧额外开销约为：

```text
(B - A) / A ~= S / (4L + 2S)
```

一些例子：

| S:L | B 的计算瓶颈相对 A 增加 |
|---:|---:|
| 1:32 | ~0.8% |
| 1:16 | ~1.5% |
| 1:8 | ~2.9% |
| 1:4 | ~5.6% |
| 1:2 | ~10.0% |
| 1:1 | ~16.7% |

因此从计算负载看，`S << L` 时 B 的 causal 不均衡可以忽略；`S` 接近 `L` 时，B 的额外计算瓶颈开始明显。

### 通信和访存比较

方案 A 如果不在 3DDRAM 中长期存两份 KV cache，就需要 tile 级 sibling PE 复制：

```text
A_KV_copy_bytes ~= 2 tensors(K,V) * (L+S) * head_dim * BF16
                = 512 * (L+S) bytes / KV group pair
```

方案 B 不复制完整 KV stream，但需要合并 online softmax stats 和 partial O：

```text
B_reduce_bytes ~= stats + O_partial
```

若 O partial 用 BF16 合并：

```text
B_reduce_bytes ~= 64S + 2048S = 2112S bytes
```

若 O partial 用 FP32 合并：

```text
B_reduce_bytes ~= 64S + 4096S = 4160S bytes
```

仅从通信字节数看：

```text
BF16 O reduce: B 通信小于 A，大约要求 S/L < 0.32
FP32 O reduce: B 通信小于 A，大约要求 S/L < 0.14
```

但在 memory-bound decode / 增量 prefill 里，更关键的是 B 还能把每 PE 的 history K/V 读取近似减半；这通常比几十到几百 KB 的 softmax stats 通信更重要。

### 经验规则

在当前 4x4 PE + 3DDRAM + NoC 口径下，可以用下面的粗分界：

```text
S/L <= 1/8:
  优先方案 B，按 KV/history sequence split。
  history attention 占主导，B 的计算不均衡很小，KV 读取减半更划算。

1/8 < S/L < 1/4:
  灰区，需要看 O partial 是 BF16 还是 FP32、NoC 是否拥塞、KV 是否支持 multicast。
  如果明确 memory-bound，仍偏向 B；如果 NoC/reduce 已经拥塞，偏向 A。

S/L >= 1/4:
  更偏向方案 A，按 Q head shard。
  新增 causal block 的占比上升，B 的 sequence split 不均衡和 partial O reduce 开销会越来越明显。
```

这不是一个数学上“必然”的硬阈值。真正决策还取决于：

- KV cache 读取是否是瓶颈；
- O partial 合并用 BF16 还是 FP32 accumulator；
- sibling PE 之间是否有低成本 multicast/reduce；
- new causal block 是否做更细粒度的 balanced tiling，而不是简单前后对半切。

对于前面讨论的 `L=16k, S=1k`：

```text
S/L = 1/16 = 0.0625
```

落在 `<= 1/8` 区间，因此推荐方案 B：pair 内按 history KV sequence split。
