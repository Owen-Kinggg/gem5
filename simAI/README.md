# 3DDRAM Decode Performance Simulator

This directory models the requested Llama2-70B decode-stage workloads with
batch 16 and TP=8 on one 4x4 HeLioS-style PE array.
It also includes a Step 5 prefill model with batch 1 and configurable sequence
length.

## Run

Build the two backends once:

```bash
cmake --build ../ext/ramulator2/ramulator2/build -j4
make -C ../booksim2/src -j4
```

Then run the end-to-end models:

```bash
python3 qkv_simulator.py
python3 mha_simulator.py
python3 ffn_simulator.py
python3 prefill_simulator.py --seq-len 4096
python3 prefill_qwen3.py --model-config config/qwen3.json --batch 4 --seq-len 4096 --tp 4 --ep 4
```

Outputs are written to `results/`:

- `QKV建模结果.md`: mapping, assumptions, latency table, and overlap result.
- `qkv_latency.csv`: compact table for plotting or spreadsheets.
- `qkv_latency.json`: detailed Ramulator and BookSim stage results.
- `MHA建模结果.md`: GQA tile-attention, output projection mapping, and overlap result.
- `mha_latency.csv`: compact MHA/output-projection table.
- `mha_latency.json`: detailed MHA Ramulator and BookSim stage results.
- `FFN建模结果.md`: layer norm, FFN gate/up, SwiGLU, and down projection result.
- `ffn_latency.csv`: compact FFN table.
- `ffn_latency.json`: detailed FFN Ramulator and BookSim stage results.
- `Prefill建模结果.md`: batch-1 prefill QKV, GQA MHA, output projection, and FFN result.
- `prefill_latency.csv`: compact prefill table.
- `prefill_latency.json`: detailed prefill Ramulator and BookSim stage results.
- `Qwen3_Prefill建模结果.md`: Qwen3 TP4+EP4 prefill and MoE single-device result.
- `qwen3_prefill_latency.csv`: compact Qwen3 Step 7 latency table.
- `qwen3_prefill_latency.json`: detailed Qwen3 Step 7 Ramulator, BookSim, and MoE grouping results.

Generated traces and BookSim configurations are placed in `generated/`.
The PE compute frequency, NoC frequency/width, and all model dimensions are
command-line parameters; run `python3 qkv_simulator.py --help` or
`python3 mha_simulator.py --help`, `python3 ffn_simulator.py --help`, or
`python3 prefill_simulator.py --help` for details.

## DRAM Bandwidth Utilization

The per-PE 3DDRAM peak bandwidth is modeled as
`8 channels * 16 banks/channel * 32 B / 2 ns = 2048 GB/s`.
Effective bandwidth is computed as `DRAM bytes / Ramulator latency`.

| Stage | DRAM load item | Bytes/PE | Latency (us) | Effective BW (GB/s) | Utilization |
|---|---:|---:|---:|---:|---:|
| QKV | left PE input + fused QKV weights | 1,376,256 | 1.154 | 1,192.6 | 58.2% |
| MHA | KV cache | 524,288 | 0.458 | 1,144.7 | 55.9% |
| MHA | output projection weight | 1,048,576 | 0.854 | 1,227.8 | 60.0% |
| MHA | LayerNorm gamma/beta | 8,192 | 0.136 | 60.2 | 2.9% |
| FFN | gate + up weights | 7,340,032 | 5.606 | 1,309.3 | 63.9% |
| FFN | down weight | 3,670,016 | 2.834 | 1,295.0 | 63.2% |

Small loads such as LayerNorm gamma/beta are dominated by fixed DRAM timing and
row-buffer startup effects, so their effective bandwidth is not representative
of sustained streaming bandwidth.
