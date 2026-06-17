#!/usr/bin/env python3

"""Model Llama2-70B decode MHA and output projection on a 4x4 PE array."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from qkv_simulator import (
    BOOKSIM_ROOT,
    DEFAULT_MODEL_CONFIG,
    HERE,
    RAMULATOR_ROOT,
    apply_model_config,
    ceil_div,
    format_us,
    run_booksim_stage,
    run_dram,
    sum_latency,
)


def identity_destinations():
    return list(range(16))


def measure_oproj_reduce(chunk_bytes, args, work_dir):
    root_row = 0
    reduce_sources = [node for node in range(16) if node // 4 != root_row]
    return [
        run_booksim_stage(
            "oproj_output_reduce_to_first_row",
            reduce_sources,
            f"col_reduce({{4,{root_row}}})",
            chunk_bytes,
            args,
            work_dir,
        )
    ]


def measure_layernorm_stats(stat_bytes, args, work_dir):
    destinations = identity_destinations()
    for source in (1, 2, 3):
        destinations[source] = 0
    reduce = run_booksim_stage(
        "oproj_layernorm_stats_reduce",
        [1, 2, 3],
        destinations,
        stat_bytes,
        args,
        work_dir,
    )
    broadcast = run_booksim_stage(
        "oproj_layernorm_stats_broadcast",
        [0],
        "row_bcast(4)",
        stat_bytes,
        args,
        work_dir,
        batch_size=3,
    )
    return [reduce, broadcast]


def measure_oproj_broadcast(chunk_bytes, args, work_dir):
    return [
        run_booksim_stage(
            "oproj_layernorm_output_broadcast",
            [0, 1, 2, 3],
            "col_bcast({4,0})",
            chunk_bytes,
            args,
            work_dir,
            batch_size=3,
        )
    ]


def measure_attention_to_projection(local_attn_dim, elem_bytes, args, work_dir):
    stages = []
    chunk_dim = local_attn_dim // 4
    packet_bytes = chunk_dim * elem_bytes
    leftmost_nodes = [0, 4, 8, 12]

    # The tile-attention result is naturally batch-sharded: request b lives on
    # PE b.  Fig. 11 output projection wants feature chunks with the full batch
    # at the left edge of each PE row, followed by a row broadcast.
    for chunk, target in enumerate(leftmost_nodes):
        destinations = identity_destinations()
        for source in range(16):
            destinations[source] = target
        stages.append(
            run_booksim_stage(
                f"attn_to_oproj_chunk{chunk}",
                list(range(16)),
                destinations,
                packet_bytes,
                args,
                work_dir,
            )
        )

    row_chunk_bytes = args.batch * chunk_dim * elem_bytes
    stages.append(
        run_booksim_stage(
            "oproj_input_row_broadcast",
            leftmost_nodes,
            "row_bcast(4)",
            row_chunk_bytes,
            args,
            work_dir,
            batch_size=3,
        )
    )
    return stages


def write_outputs(args, dimensions, rows, dram_results, comm, summary):
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.output_dir / "mha_latency.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = args.output_dir / "mha_latency.json"
    json_path.write_text(
        json.dumps(
            {
                "dimensions": dimensions,
                "assumptions": {
                    "datatype": "BF16",
                    "pe_array": "4x4",
                    "macs_per_pe": args.macs_per_pe,
                    "compute_frequency_ghz": args.compute_frequency_ghz,
                    "compute_utilization": args.compute_utilization,
                    "noc_frequency_ghz": args.noc_frequency_ghz,
                    "noc_flit_width_bits": args.flit_width_bits,
                    "dram_tck_ns": args.dram_tck_ns,
                    "dram_burst_bytes": args.dram_burst_bytes,
                    "attention_tile_tokens": args.tile_tokens,
                    "softmax_mac_equivalent_ops_per_score": args.softmax_ops_per_score,
                    "layernorm_ops_per_element": args.layernorm_ops_per_element,
                },
                "table": rows,
                "dram": [asdict(item) for item in dram_results],
                "communication": {
                    name: [asdict(stage) for stage in stages]
                    for name, stages in comm.items()
                },
                "summary": summary,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    md_path = args.output_dir / "MHA建模结果.md"
    md_path.write_text(render_markdown(args, dimensions, rows, summary), encoding="utf-8")
    return csv_path, json_path, md_path


def render_markdown(args, dimensions, rows, summary):
    table_lines = [
        "| 范围 | TP/local 矩阵 | 每 PE 矩阵/数据 | 计算 (us) | 通信 (us) | DRAM load (us) | DRAM store (us) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        table_lines.append(
            "| {scope} | {tp_local_matrix} | {per_pe_matrix} | "
            "{compute_us:.6f} | {communication_us:.6f} | "
            "{dram_load_us:.6f} | {dram_store_us:.6f} |".format(**row)
        )

    return f"""# Llama2-70B Decode MHA + Output Projection 建模结果

## 配置

- 模型：Llama2-70B，hidden size {args.hidden_size}，{args.num_attention_heads} 个 query head，{args.num_kv_heads} 个 KV head，head dimension {args.head_dim}。
- Decode batch={args.batch}，TP={args.tp}，input length/history KV cache={args.input_length}，数据类型 BF16。
- 每个 TP device 使用 4x4 PE 阵列；每 PE 有 {args.macs_per_pe} 个 MAC，计算频率 {args.compute_frequency_ghz:g} GHz，有效利用率 {args.compute_utilization:.0%}。
- GQA：每个 TP device 有 {dimensions["q_heads_per_tp"]} 个 Q head 和 {dimensions["kv_heads_per_tp"]} 个 KV head，因此本地 8 个 Q head 共享 1 个 KV head。
- Attention 采用 tile-attention，tile size={args.tile_tokens} tokens；KV cache 已按 Step1 的 request/batch 映射放在对应 PE 的本地 3DDRAM 上，本步骤只建模 load。

## 映射

- Step1 的 K/V scatter 使 16 个 decode request 分别落在 16 个 PE；本模型令每个 PE 负责一个 batch item 的本地 TP attention。
- 每个 PE 从本地 3DDRAM 流式读取自己的 K/V cache：`K[{args.input_length},{args.head_dim}]` 和 `V[{args.input_length},{args.head_dim}]`。Q 保持在片上，不额外从 DRAM 读取。
- QK、softmax、AV 在每个 PE 内以 tile 流水执行。softmax 以每个 score {args.softmax_ops_per_score:g} 个 MAC-equivalent ops 计入计算时间；score/probability 不写回 DRAM。
- Attention 输出初始为 batch-sharded 的 `[1,{dimensions["local_attention_dim"]}]`；随后按 Fig. 11 的 GEMM 输入布局转置为 4 个 `[16,{dimensions["local_hidden_chunk"]}]` feature chunk，并沿 PE 行广播给 output projection。
- Output projection 是 TP row-parallel 的本地 GEMM：`[16,{dimensions["local_attention_dim"]}] x [{dimensions["local_attention_dim"]},{args.hidden_size}] -> partial [16,{args.hidden_size}]`，每 PE 计算 `[16,{dimensions["local_hidden_chunk"]}] x [{dimensions["local_hidden_chunk"]},{dimensions["global_hidden_chunk"]}]`。
- Output projection GEMM 后，每个 hidden chunk 沿**垂直方向** reduce 到第一行 PE；LayerNorm 按 Fig. 13(c) 在第一行 PE 之间沿**水平方向**做 stats reduce/broadcast；LayerNorm 后的 normalized hidden chunk 再沿**垂直方向** broadcast 到所有 PE，作为 FFN Gate/Up 的输入。
- 本报告只统计单 TP device 内 4x4 PE 阵列延时，不包含 TP device 之间的最终 all-reduce。

## 延时结果

{chr(10).join(table_lines)}

## Overlap 与端到端

- Attention 每 PE KV cache load：**{summary["attention_kv_dram_load_us"]:.6f} us**；QK+softmax+AV 计算：**{summary["attention_compute_us"]:.6f} us**。
- tile-attention 保守结果按 KV load 与计算串行：**{summary["attention_conservative_us"]:.6f} us**。
- tile-attention 流水下界按 `max(KV load, compute)`：**{summary["attention_streaming_us"]:.6f} us**。
- Attention 输出到 output projection 输入布局的 NoC 重排与 row broadcast：**{summary["attention_to_oproj_communication_us"]:.6f} us**。
- Output projection 数据/权重就绪时间为 `attention output redistribution + max(input row broadcast included, weight load)`，本模型中的 output projection 权重 load 为 **{summary["oproj_weight_dram_load_us"]:.6f} us**，计算为 **{summary["oproj_compute_us"]:.6f} us**。
- Output projection 垂直 reduce 到第一行 PE：**{summary["oproj_reduce_communication_us"]:.6f} us**。
- LayerNorm：gamma/beta load **{summary["oproj_layernorm_param_load_us"]:.6f} us**，stats 通信 **{summary["oproj_layernorm_communication_us"]:.6f} us**，计算 **{summary["oproj_layernorm_compute_us"]:.6f} us**。
- Output projection/LayerNorm 后 normalized hidden 垂直 broadcast：**{summary["oproj_broadcast_communication_us"]:.6f} us**。
- 保守端到端：**{summary["e2e_conservative_us"]:.6f} us**。
- 流水/overlap 下界：**{summary["e2e_streaming_us"]:.6f} us**。

默认建议使用保守端到端作为当前 Step2 数字；流水下界用于观察 tile-attention 与权重/NoC overlap 的潜力。

## 建模说明

- KV cache 容量限制按需求暂不考虑；每 PE 本轮只读取一个 batch item 的本地 TP KV cache，共 **{summary["attention_kv_cache_bytes_per_pe"]} bytes/PE**。
- 由于 Llama2-70B 在 TP=8 下每 TP 只有 1 个 KV head，GQA 不需要在本 TP device 内复制 8 份 K/V cache；8 个 Q head 复用同一条 K/V stream。
- Output projection 后，Megatron/Llama 常规 TP row-parallel 还需要跨 8 个 TP device all-reduce；当前需求将其视为已完成，因此本模型从片内 output projection reduce 继续建模 LayerNorm 和 FFN 输入 broadcast，不计入跨 device collective。
- Ramulator2 与 BookSim2 参数沿用 Step1：每 PE 8 channels、16 banks/channel、256-bit Column I/O、2 KiB row、500 MHz；NoC 为 1024-bit/cycle、1 GHz mesh。

复现命令：`python3 mha_simulator.py`。
"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--input-length", type=int, default=1024)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--num-attention-heads", type=int, default=None)
    parser.add_argument("--num-kv-heads", type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument("--tile-tokens", type=int, default=128)
    parser.add_argument("--softmax-ops-per-score", type=float, default=5.0)
    parser.add_argument("--layernorm-ops-per-element", type=float, default=8.0)
    parser.add_argument("--macs-per-pe", type=int, default=16384)
    parser.add_argument("--compute-frequency-ghz", type=float, default=1.0)
    parser.add_argument("--compute-utilization", type=float, default=0.8)
    parser.add_argument("--noc-frequency-ghz", type=float, default=1.0)
    parser.add_argument("--flit-width-bits", type=int, default=1024)
    parser.add_argument("--vc-buffer-size", type=int, default=128)
    parser.add_argument("--dram-tck-ns", type=float, default=2.0)
    parser.add_argument("--dram-burst-bytes", type=int, default=32)
    parser.add_argument("--ramulator", type=Path, default=RAMULATOR_ROOT / "build" / "ramulator2")
    parser.add_argument("--ramulator-config", type=Path, default=RAMULATOR_ROOT / "3ddram_ramulator2.yaml")
    parser.add_argument("--booksim", type=Path, default=BOOKSIM_ROOT / "src" / "booksim")
    parser.add_argument("--work-dir", type=Path, default=HERE / "generated")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    return parser.parse_args()


def main():
    args = parse_args()
    for path_name in (
        "model_config", "ramulator", "ramulator_config", "booksim", "work_dir", "output_dir"
    ):
        path = getattr(args, path_name)
        if not path.is_absolute():
            setattr(args, path_name, (HERE / path).resolve())
    apply_model_config(args)
    if min(
        args.batch,
        args.tp,
        args.input_length,
        args.hidden_size,
        args.num_attention_heads,
        args.num_kv_heads,
        args.head_dim,
        args.tile_tokens,
        args.layernorm_ops_per_element,
        args.macs_per_pe,
        args.compute_frequency_ghz,
        args.compute_utilization,
        args.noc_frequency_ghz,
        args.flit_width_bits,
        args.vc_buffer_size,
        args.dram_tck_ns,
        args.dram_burst_bytes,
    ) <= 0:
        raise ValueError("All dimensions and hardware parameters must be positive")
    if args.batch != 16:
        raise ValueError("The Step1 request-to-PE mapping currently assumes batch=16")
    if args.hidden_size % args.tp or args.num_attention_heads % args.tp or args.num_kv_heads % args.tp:
        raise ValueError("TP must evenly divide hidden, query-head, and KV-head dimensions")
    if (args.num_attention_heads // args.tp) % (args.num_kv_heads // args.tp):
        raise ValueError("Local Q heads must be divisible by local KV heads for GQA")
    if (args.hidden_size // args.tp) % 4 or args.hidden_size % 4:
        raise ValueError("The 4x4 PE mapping requires local and global hidden chunks divisible by 4")
    if not args.ramulator.exists() or not args.booksim.exists():
        raise FileNotFoundError("Build Ramulator2 and BookSim2 before running the simulator")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    elem_bytes = 2
    q_heads_per_tp = args.num_attention_heads // args.tp
    kv_heads_per_tp = args.num_kv_heads // args.tp
    local_attn_dim = q_heads_per_tp * args.head_dim
    local_hidden_chunk = local_attn_dim // 4
    global_hidden_chunk = args.hidden_size // 4
    tiles = ceil_div(args.input_length, args.tile_tokens)

    k_cache_bytes = args.input_length * kv_heads_per_tp * args.head_dim * elem_bytes
    v_cache_bytes = k_cache_bytes
    kv_cache_bytes = k_cache_bytes + v_cache_bytes
    oproj_weight_bytes = local_hidden_chunk * global_hidden_chunk * elem_bytes
    oproj_layernorm_param_bytes = 2 * global_hidden_chunk * elem_bytes
    oproj_hidden_chunk_bytes = args.batch * global_hidden_chunk * elem_bytes
    stat_bytes = args.batch * 2 * 4

    dram_results = [
        run_dram("mha_k_cache", "load", k_cache_bytes, args, args.work_dir),
        run_dram("mha_v_cache", "load", v_cache_bytes, args, args.work_dir),
        run_dram("mha_kv_cache", "load", kv_cache_bytes, args, args.work_dir),
        run_dram("oproj_weight", "load", oproj_weight_bytes, args, args.work_dir),
        run_dram(
            "oproj_layernorm_gamma_beta",
            "load",
            oproj_layernorm_param_bytes,
            args,
            args.work_dir,
        ),
    ]
    dram_by_key = {(item.label, item.operation): item for item in dram_results}

    attn_to_oproj_comm = measure_attention_to_projection(
        local_attn_dim, elem_bytes, args, args.work_dir
    )
    oproj_reduce_comm = measure_oproj_reduce(oproj_hidden_chunk_bytes, args, args.work_dir)
    oproj_layernorm_comm = measure_layernorm_stats(stat_bytes, args, args.work_dir)
    oproj_broadcast_comm = measure_oproj_broadcast(
        oproj_hidden_chunk_bytes, args, args.work_dir
    )
    comm = {
        "attention_to_output_projection": attn_to_oproj_comm,
        "output_projection_reduce": oproj_reduce_comm,
        "output_projection_layernorm": oproj_layernorm_comm,
        "output_projection_broadcast": oproj_broadcast_comm,
    }

    compute_capacity = (
        args.macs_per_pe * args.compute_frequency_ghz * 1e9 * args.compute_utilization
    )
    qk_macs = q_heads_per_tp * args.input_length * args.head_dim
    av_macs = qk_macs
    softmax_ops = q_heads_per_tp * args.input_length * args.softmax_ops_per_score
    attention_ops = qk_macs + av_macs + softmax_ops
    oproj_macs = args.batch * local_hidden_chunk * global_hidden_chunk
    oproj_layernorm_ops = args.batch * global_hidden_chunk * args.layernorm_ops_per_element
    to_us = lambda ops: ops / compute_capacity * 1e6

    qk_us = to_us(qk_macs)
    softmax_us = to_us(softmax_ops)
    av_us = to_us(av_macs)
    attention_compute_us = to_us(attention_ops)
    attention_kv_load_us = format_us(dram_by_key[("mha_kv_cache", "load")].latency_ns)
    attention_conservative_us = attention_kv_load_us + attention_compute_us
    attention_streaming_us = max(attention_kv_load_us, attention_compute_us)
    attn_to_oproj_comm_us = format_us(sum_latency(attn_to_oproj_comm))

    oproj_weight_load_us = format_us(dram_by_key[("oproj_weight", "load")].latency_ns)
    oproj_compute_us = to_us(oproj_macs)
    oproj_reduce_us = format_us(sum_latency(oproj_reduce_comm))
    oproj_layernorm_param_load_us = format_us(
        dram_by_key[("oproj_layernorm_gamma_beta", "load")].latency_ns
    )
    oproj_layernorm_compute_us = to_us(oproj_layernorm_ops)
    oproj_layernorm_comm_us = format_us(sum_latency(oproj_layernorm_comm))
    oproj_layernorm_us = (
        oproj_layernorm_param_load_us
        + oproj_layernorm_compute_us
        + oproj_layernorm_comm_us
    )
    oproj_broadcast_us = format_us(sum_latency(oproj_broadcast_comm))
    oproj_conservative_us = (
        attn_to_oproj_comm_us
        + oproj_weight_load_us
        + oproj_compute_us
        + oproj_reduce_us
        + oproj_layernorm_us
        + oproj_broadcast_us
    )
    oproj_streaming_us = (
        max(attn_to_oproj_comm_us, oproj_weight_load_us)
        + oproj_compute_us
        + oproj_reduce_us
        + oproj_layernorm_us
        + oproj_broadcast_us
    )

    e2e_conservative_us = attention_conservative_us + oproj_conservative_us
    e2e_streaming_us = attention_streaming_us + oproj_streaming_us

    rows = [
        {
            "scope": "GQA QK^T",
            "tp_local_matrix": f"Q[16,{q_heads_per_tp},1,{args.head_dim}] x K_cache[16,{kv_heads_per_tp},{args.input_length},{args.head_dim}]",
            "per_pe_matrix": f"{q_heads_per_tp} heads x {args.input_length} dot({args.head_dim})",
            "compute_us": qk_us,
            "communication_us": 0.0,
            "dram_load_us": format_us(dram_by_key[("mha_k_cache", "load")].latency_ns),
            "dram_store_us": 0.0,
        },
        {
            "scope": "Softmax",
            "tp_local_matrix": f"scores[16,{q_heads_per_tp},{args.input_length}]",
            "per_pe_matrix": f"{q_heads_per_tp} heads x {tiles} tiles x {args.tile_tokens} tokens",
            "compute_us": softmax_us,
            "communication_us": 0.0,
            "dram_load_us": 0.0,
            "dram_store_us": 0.0,
        },
        {
            "scope": "GQA AV",
            "tp_local_matrix": f"P[16,{q_heads_per_tp},1,{args.input_length}] x V_cache[16,{kv_heads_per_tp},{args.input_length},{args.head_dim}]",
            "per_pe_matrix": f"{q_heads_per_tp} heads x {args.input_length} weighted values({args.head_dim})",
            "compute_us": av_us,
            "communication_us": 0.0,
            "dram_load_us": format_us(dram_by_key[("mha_v_cache", "load")].latency_ns),
            "dram_store_us": 0.0,
        },
        {
            "scope": "Tile Attention",
            "tp_local_matrix": f"[16,{q_heads_per_tp}] heads, history {args.input_length}",
            "per_pe_matrix": f"batch item local K/V cache [{args.input_length},{args.head_dim}]",
            "compute_us": attention_compute_us,
            "communication_us": 0.0,
            "dram_load_us": attention_kv_load_us,
            "dram_store_us": 0.0,
        },
        {
            "scope": "Attention output redistribution",
            "tp_local_matrix": f"[16,{local_attn_dim}] batch-sharded -> 4 chunks [16,{local_hidden_chunk}]",
            "per_pe_matrix": f"send 4 chunks of [{local_hidden_chunk}] then row-broadcast [16,{local_hidden_chunk}]",
            "compute_us": 0.0,
            "communication_us": attn_to_oproj_comm_us,
            "dram_load_us": 0.0,
            "dram_store_us": 0.0,
        },
        {
            "scope": "Output projection compute",
            "tp_local_matrix": f"[16,{local_attn_dim}]x[{local_attn_dim},{args.hidden_size}]",
            "per_pe_matrix": f"[16,{local_hidden_chunk}]x[{local_hidden_chunk},{global_hidden_chunk}]",
            "compute_us": oproj_compute_us,
            "communication_us": 0.0,
            "dram_load_us": oproj_weight_load_us,
            "dram_store_us": 0.0,
        },
        {
            "scope": "Output projection reduce",
            "tp_local_matrix": f"partial hidden[16,{args.hidden_size}] -> first row chunks",
            "per_pe_matrix": f"vertical reduce per output chunk [16,{global_hidden_chunk}]",
            "compute_us": 0.0,
            "communication_us": oproj_reduce_us,
            "dram_load_us": 0.0,
            "dram_store_us": 0.0,
        },
        {
            "scope": "LayerNorm",
            "tp_local_matrix": f"hidden[16,{args.hidden_size}] on first row",
            "per_pe_matrix": f"chunk [16,{global_hidden_chunk}] + gamma/beta [{global_hidden_chunk}]",
            "compute_us": oproj_layernorm_compute_us,
            "communication_us": oproj_layernorm_comm_us,
            "dram_load_us": oproj_layernorm_param_load_us,
            "dram_store_us": 0.0,
        },
        {
            "scope": "Output projection broadcast",
            "tp_local_matrix": f"norm hidden[16,{args.hidden_size}] first row -> all rows",
            "per_pe_matrix": f"vertical broadcast chunk [16,{global_hidden_chunk}]",
            "compute_us": 0.0,
            "communication_us": oproj_broadcast_us,
            "dram_load_us": 0.0,
            "dram_store_us": 0.0,
        },
        {
            "scope": "MHA + OProj + LN",
            "tp_local_matrix": f"history {args.input_length}, local heads {q_heads_per_tp}/{kv_heads_per_tp}",
            "per_pe_matrix": "single batch item attention + output GEMM + first-row LN",
            "compute_us": attention_compute_us + oproj_compute_us + oproj_layernorm_compute_us,
            "communication_us": (
                attn_to_oproj_comm_us
                + oproj_reduce_us
                + oproj_layernorm_comm_us
                + oproj_broadcast_us
            ),
            "dram_load_us": (
                attention_kv_load_us
                + oproj_weight_load_us
                + oproj_layernorm_param_load_us
            ),
            "dram_store_us": 0.0,
        },
    ]

    dimensions = {
        "batch": args.batch,
        "input_length": args.input_length,
        "hidden_size": args.hidden_size,
        "q_heads_per_tp": q_heads_per_tp,
        "kv_heads_per_tp": kv_heads_per_tp,
        "local_attention_dim": local_attn_dim,
        "local_hidden_chunk": local_hidden_chunk,
        "global_hidden_chunk": global_hidden_chunk,
        "output_projection_weight_tp": [local_attn_dim, args.hidden_size],
        "output_projection_per_pe": [args.batch, local_hidden_chunk, global_hidden_chunk],
    }
    summary = {
        "qk_compute_us": qk_us,
        "softmax_compute_us": softmax_us,
        "av_compute_us": av_us,
        "attention_compute_us": attention_compute_us,
        "attention_kv_dram_load_us": attention_kv_load_us,
        "attention_conservative_us": attention_conservative_us,
        "attention_streaming_us": attention_streaming_us,
        "attention_kv_cache_bytes_per_pe": kv_cache_bytes,
        "attention_tiles": tiles,
        "attention_to_oproj_communication_us": attn_to_oproj_comm_us,
        "oproj_weight_dram_load_us": oproj_weight_load_us,
        "oproj_compute_us": oproj_compute_us,
        "oproj_reduce_communication_us": oproj_reduce_us,
        "oproj_layernorm_param_load_us": oproj_layernorm_param_load_us,
        "oproj_layernorm_compute_us": oproj_layernorm_compute_us,
        "oproj_layernorm_communication_us": oproj_layernorm_comm_us,
        "oproj_layernorm_us": oproj_layernorm_us,
        "oproj_broadcast_communication_us": oproj_broadcast_us,
        "oproj_conservative_us": oproj_conservative_us,
        "oproj_streaming_us": oproj_streaming_us,
        "e2e_conservative_us": e2e_conservative_us,
        "e2e_streaming_us": e2e_streaming_us,
    }

    outputs = write_outputs(args, dimensions, rows, dram_results, comm, summary)

    print("Llama2-70B decode MHA simulation complete")
    print(f"  per-PE KV cache load       : {attention_kv_load_us:.6f} us")
    print(f"  attention compute          : {attention_compute_us:.6f} us")
    print(f"  attention conservative     : {attention_conservative_us:.6f} us")
    print(f"  attention streaming        : {attention_streaming_us:.6f} us")
    print(f"  attn->oproj communication  : {attn_to_oproj_comm_us:.6f} us")
    print(f"  output projection compute  : {oproj_compute_us:.6f} us")
    print(f"  output projection reduce   : {oproj_reduce_us:.6f} us")
    print(f"  output projection layernorm: {oproj_layernorm_us:.6f} us")
    print(f"  output projection bcast    : {oproj_broadcast_us:.6f} us")
    print(f"  E2E conservative           : {e2e_conservative_us:.6f} us")
    print(f"  E2E streaming overlap      : {e2e_streaming_us:.6f} us")
    for output in outputs:
        print(f"  output                     : {output}")


if __name__ == "__main__":
    main()
