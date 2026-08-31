# Simualate with simAI

Llama 2 70B 128卡（TP8-DP2-PP8）训练 global batch size 64，micro batch=1，seq length=4096

```sh
cd gem5/simAI
python prefill_llama.py
```

Llama prefill 默认对 QKV、MHA 和 output projection 使用 16 路 token-sharded mapping,即切分token维度到许多片上
可用 `--prefill-mapping legacy` 恢复原来的 feature-sharded row-broadcast/column-reduce mapping。

Qwen3-235B MoE 256卡 （TP4-DP2-PP8-EP4）训练 global batch size 64，micro batch=4，seq length=4096
```sh
python prefill_qwen.py --mode o1 --sram 2
python prefill_qwen.py --mode baseline --sram 2
python prefill_qwen.py --mode o2 --sram 2
```

Qwen prefill 默认对 QKV、MHA、output projection 和 MoE expert 使用 16 路 token-sharded mapping；
可用 `--prefill-mapping legacy` 恢复原来的 feature/K-sharded mapping。

以上两个程序可接受`--sram`作为参数，默认值2.5MB。Qwen 的 `o1` 模式兼容原有融合算子，`baseline` 模式会拆分并物化 attention 与 MoE 子算子边界；`o2` 将 LayerNorm1、QKV、attention、Output Projection 和 LayerNorm2 融合为 `QKV_ATTN_PROJ`，但 MoE Gate/Up 与 Down 仍为独立算子。SRAM 容量不足引起的重复 DRAM 读取，以及算子边界的 DRAM 写回/重载，都会计入延迟。

# Hardware config

有4*4的PE，其中每个PE有16384个MAC。按照1GHz运行。一共512T的算力

每个PE上面：8 channels, 16 banks/channel Column I/O 256b, row size 2KB Core frequency 500 MHz。Timing ：tRCD = 14ns, tRP = 14ns parameters tCCD = 2ns, tF AW = 30ns。

即每个PE配有2TB/s的带宽，一共2*16 = 32TB/s的带宽

NOC单向带宽128GB/s；每个router有80KB input VC buffer，4x4阵列全体router共计1.25MB buffer。
