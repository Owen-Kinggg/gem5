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
python prefill_qwen.py
```

Qwen prefill 默认对 QKV、MHA、output projection 和 MoE expert 使用 16 路 token-sharded mapping；
可用 `--prefill-mapping legacy` 恢复原来的 feature/K-sharded mapping。

以上两个程序可接受`--sram`作为参数，默认值2.5MB。添加后对单个PE的SRAM最大容量进行限制，并进行粗粒度的仿真看计算通信访存是否能够overlap。

# Hardware config

有4*4的PE，其中每个PE有16384个MAC。按照1GHz运行。一共512T的算力

每个PE上面：8 channels, 16 banks/channel Column I/O 256b, row size 2KB Core frequency 500 MHz。Timing ：tRCD = 14ns, tRP = 14ns parameters tCCD = 2ns, tF AW = 30ns。

即每个PE配有2TB/s的带宽，一共2*16 = 32TB/s的带宽

NOC单向带宽128GB/s；每个router有80KB input VC buffer，4x4阵列全体router共计1.25MB buffer。
