# 3DDRAM Decode Performance Simulator

This directory models the requested Llama2-70B decode-stage workloads with
batch 16 and TP=8 on one 4x4 HeLioS-style PE array.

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
```

Outputs are written to `results/`:

- `QKV建模结果.md`: mapping, assumptions, latency table, and overlap result.
- `qkv_latency.csv`: compact table for plotting or spreadsheets.
- `qkv_latency.json`: detailed Ramulator and BookSim stage results.
- `MHA建模结果.md`: GQA tile-attention, output projection mapping, and overlap result.
- `mha_latency.csv`: compact MHA/output-projection table.
- `mha_latency.json`: detailed MHA Ramulator and BookSim stage results.

Generated traces and BookSim configurations are placed in `generated/`.
The PE compute frequency, NoC frequency/width, and all model dimensions are
command-line parameters; run `python3 qkv_simulator.py --help` or
`python3 mha_simulator.py --help` for details.
