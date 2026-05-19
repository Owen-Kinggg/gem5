# BookSim 通信延时测量

本仓库使用 BookSim 在 4x4 mesh NoC 上估计两个 collective 通信模式的延时：
`X` 的行方向广播，以及 `Y` 的列方向 all-reduce。

## 编译

```bash
make -C src
```

下面所有延时单位都是 BookSim cycle。

## 参数化脚本

推荐使用 `utils/collective_latency.py` 自动生成 BookSim 配置并运行测量。

示例：4x4 阵列、16-bit 数据、`X=[1,2048]`、`W=[2048,2048]`：

```bash
python3 utils/collective_latency.py \
  --array-size 4 \
  --bitwidth 16 \
  --x-size 1 2048 \
  --w-size 2048 2048
```

示例：16x16 阵列：

```bash
python3 utils/collective_latency.py \
  --array-size 16 \
  --bitwidth 16 \
  --x-size 1 2048 \
  --w-size 2048 2048
```

支持的主要参数：

- `--array-size`：PE 阵列边长，例如 `4` 表示 4x4，`16` 表示 16x16。
- `--bitwidth`：数据位宽，只支持 `8` 或 `16`。
- `--x-size M N`：输入矩阵 X 的形状 `[M,N]`。
- `--w-size K K`：权重矩阵 W 的形状 `[K,K]`。当前脚本假设 W 是方阵，并要求 `N == K`。
- `--flit-width`：flit 宽度，默认 `128` bit。

脚本固定使用从行中间向两边的 X 广播；Y all-reduce 的 root row 固定为中间偏上的行，即 `(array_size - 1) // 2`。

脚本会自动计算：

```text
X chunk flits = ceil((X_rows * ceil(X_cols / array_size) * bitwidth) / flit_width)
Y chunk flits = ceil((X_rows * ceil(W_cols / array_size) * bitwidth) / flit_width)
```


## X 广播

将 `X[1,2048]` 切成 4 份 `X[1,512]`，每一份沿一行 PE 广播。
如果数据类型是 BF16，flit 宽度是 128 bit，那么一份 `X[1,512]` 的包大小(package size)是：

```text
512 * 16 / 128 = 64 flits
```

从行首 PE 向本行广播：

```bash
src/booksim runfiles/row_bcast4
```

从行中间 PE 向两边广播：

```bash
src/booksim runfiles/row_mid_bcast4
```

结果中使用 `Maximum batch duration` 作为端到端广播通信延时。
`Network latency maximum` 只表示 packet 进入网络之后的最大网络延时，不包含源端注入和排队时间。

## Y All-Reduce

`Y` 的 all-reduce 建模为每一列 4 个 PE 在垂直方向做 all-reduce。
每个 PE 持有一份 `Y[1,512]`，在 FP16 和 128-bit flit 假设下也是 64 flits。

这里使用集中式两阶段 all-reduce 建模：

1. Reduce：非 root PE 将自己的 `Y[1,512]` 发给本列 root PE。
2. Broadcast：root PE 将累加后的结果发回本列其它 PE。

当前配置选择每列的 `PE(1,j)` 作为 root，也就是节点 `4,5,6,7`。

运行 reduce 阶段：

```bash
src/booksim runfiles/col_reduce4
```

运行 broadcast 阶段：

```bash
src/booksim runfiles/col_bcast4
```

all-reduce 的通信延时为两个阶段的 `Maximum batch duration` 之和：

```text
all_reduce_latency = reduce Maximum batch duration
                   + broadcast Maximum batch duration
```

这里 BookSim 只测通信延时，不包含 PE 本地执行累加的计算时间。如果需要端到端算子延时，需要额外加上本地累加计算时间。
