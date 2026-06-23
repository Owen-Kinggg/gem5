#!/usr/bin/env python3

"""Model Llama2-70B prefill on a 4x4 PE array."""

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


def measure_row_broadcast(label, chunk_bytes, args, work_dir):
    return run_booksim_stage(
        label,
        [0, 4, 8, 12],
        "row_bcast(4)",
        chunk_bytes,
        args,
        work_dir,
        batch_size=3,
    )


def measure_column_reduce(label, chunk_bytes, args, work_dir, root_row=0):
    sources = [node for node in range(16) if node // 4 != root_row]
    return run_booksim_stage(
        label,
        sources,
        f"col_reduce({{4,{root_row}}})",
        chunk_bytes,
        args,
        work_dir,
    )


def measure_column_broadcast(label, chunk_bytes, args, work_dir, root_row=0):
    sources = [root_row * 4 + column for column in range(4)]
    return run_booksim_stage(
        label,
        sources,
        f"col_bcast({{4,{root_row}}})",
        chunk_bytes,
        args,
        work_dir,
        batch_size=3,
    )


def measure_kv_allgather_broadcast(label, slice_bytes, full_bytes, args, work_dir):
    """Assemble four K/V feature slices on row 0, then broadcast by column."""
    row_allgather = run_booksim_stage(
        f"{label}_row_allgather",
        [0, 1, 2, 3],
        "row_bcast(4)",
        slice_bytes,
        args,
        work_dir,
        batch_size=3,
    )
    columns = run_booksim_stage(
        f"{label}_columns",
        [0, 1, 2, 3],
        "col_bcast({4,0})",
        full_bytes,
        args,
        work_dir,
        batch_size=3,
    )
    return [row_allgather, columns]


def measure_q_scatter(label, packet_bytes, args, work_dir):
    """Scatter 8 TP-local Q heads; each head has two query-token shards."""
    stages = []
    # QKV column c owns heads 2c and 2c+1 at PE(0,c).  Head h is sent to
    # the same physical column to reduce Q scatter distance.  The four rows
    # hold h(2c) even/odd and h(2c+1) even/odd.
    for wave in range(4):
        destinations = identity_destinations()
        for column in range(4):
            destinations[column] = wave * 4 + column
        stages.append(
            run_booksim_stage(
                f"{label}_wave{wave}",
                [0, 1, 2, 3],
                destinations,
                packet_bytes,
                args,
                work_dir,
            )
        )
    return stages


def measure_all_to_left_edge(label, packet_bytes, args, work_dir):
    # Gather column-local MHA outputs back to the Fig. 11 GEMM left edge.
    destinations = identity_destinations()
    for node in range(16):
        destinations[node] = (node % 4) * 4
    return run_booksim_stage(label, list(range(16)), destinations, packet_bytes, args, work_dir)


def write_outputs(args, dimensions, rows, dram_results, comm, summary):
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.output_dir / "prefill_latency.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = args.output_dir / "prefill_latency.json"
    json_path.write_text(
        json.dumps(
            {
                "dimensions": dimensions,
                "assumptions": {
                    "datatype": "BF16 activations/weights",
                    "pe_array": "4x4",
                    "macs_per_pe": args.macs_per_pe,
                    "compute_frequency_ghz": args.compute_frequency_ghz,
                    "compute_utilization": args.compute_utilization,
                    "noc_frequency_ghz": args.noc_frequency_ghz,
                    "noc_flit_width_bits": args.flit_width_bits,
                    "dram_tck_ns": args.dram_tck_ns,
                    "dram_burst_bytes": args.dram_burst_bytes,
                    "attention_mapping": (
                        "TP-local 8 Q heads + 1 KV head: 2 PEs per Q head; "
                        "each PE processes one interleaved half of the query tokens; "
                        "Q heads from the same QKV column are placed in the same PE column"
                    ),
                    "softmax_mac_equivalent_ops_per_score": args.softmax_ops_per_score,
                    "layernorm_ops_per_element": args.layernorm_ops_per_element,
                    "swiglu_ops_per_element": args.swiglu_ops_per_element,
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

    return csv_path, json_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--num-attention-heads", type=int, default=None)
    parser.add_argument("--num-kv-heads", type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument("--intermediate-size", type=int, default=None)
    parser.add_argument("--macs-per-pe", type=int, default=16384)
    parser.add_argument("--compute-frequency-ghz", type=float, default=1.0)
    parser.add_argument("--compute-utilization", type=float, default=0.8)
    parser.add_argument("--softmax-ops-per-score", type=float, default=5.0)
    parser.add_argument("--layernorm-ops-per-element", type=float, default=8.0)
    parser.add_argument("--swiglu-ops-per-element", type=float, default=8.0)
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
    apply_model_config(args, include_attention=True, include_intermediate=True)
    if min(
        args.batch,
        args.seq_len,
        args.tp,
        args.hidden_size,
        args.num_attention_heads,
        args.num_kv_heads,
        args.head_dim,
        args.intermediate_size,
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
    if args.batch != 1:
        raise ValueError("Step 5 prefill model currently requires batch=1")
    if args.hidden_size % 4 or args.intermediate_size % args.tp:
        raise ValueError("Hidden must divide by 4 and intermediate must divide by TP")
    if args.num_attention_heads % args.num_kv_heads:
        raise ValueError("Q heads must be divisible by KV heads for GQA")
    if args.num_attention_heads != 64 or args.num_kv_heads != 8:
        raise ValueError("Step 5 mapping currently expects Llama2-70B 64 Q heads and 8 KV heads")
    if args.num_attention_heads % args.tp or args.num_kv_heads % args.tp:
        raise ValueError("Q heads and KV heads must divide evenly across TP devices")
    if not args.ramulator.exists() or not args.booksim.exists():
        raise FileNotFoundError("Build Ramulator2 and BookSim2 before running the simulator")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    elem_bytes = 2
    s = args.seq_len
    gqa_group_size = args.num_attention_heads // args.num_kv_heads
    q_heads_tp = args.num_attention_heads // args.tp
    kv_heads_tp = args.num_kv_heads // args.tp
    if q_heads_tp != 8 or kv_heads_tp != 1:
        raise ValueError("The 4x4 prefill mapping requires TP-local 8 Q heads and 1 KV head")
    pes_per_q_head = 16 // q_heads_tp
    if q_heads_tp * pes_per_q_head != 16 or pes_per_q_head != 2:
        raise ValueError("The current mapping requires exactly 2 PEs per TP-local Q head")

    q_out_tp = args.num_attention_heads * args.head_dim // args.tp
    kv_out_tp = args.num_kv_heads * args.head_dim // args.tp
    qkv_out_tp = q_out_tp + 2 * kv_out_tp
    hidden_chunk = args.hidden_size // 4
    qkv_chunk = qkv_out_tp // 4
    local_intermediate = args.intermediate_size // args.tp
    intermediate_chunk = local_intermediate // 4
    local_attn_dim = q_out_tp
    attn_chunk = local_attn_dim // 4

    qkv_input_bytes = s * hidden_chunk * elem_bytes
    qkv_weight_bytes = hidden_chunk * qkv_chunk * elem_bytes
    qkv_left_load_bytes = qkv_input_bytes + qkv_weight_bytes
    qkv_kv_store_bytes = s * 2 * (kv_out_tp // 4) * elem_bytes

    # PE(2h) handles even query indices for local Q head h; PE(2h+1)
    # handles odd indices.  This interleaving balances the causal triangle.
    even_query_count = ceil_div(s, 2)
    odd_query_count = s // 2
    max_query_count_per_pe = max(even_query_count, odd_query_count)
    even_causal_scores = even_query_count * even_query_count
    odd_causal_scores = odd_query_count * (odd_query_count + 1)
    max_causal_scores_per_pe = max(even_causal_scores, odd_causal_scores)
    mha_q_bytes_per_pe = max_query_count_per_pe * args.head_dim * elem_bytes
    mha_kv_bytes_tp = s * 2 * kv_heads_tp * args.head_dim * elem_bytes
    mha_kv_slice_bytes = mha_kv_bytes_tp // 4
    mha_output_bytes_per_pe = mha_q_bytes_per_pe

    oproj_weight_bytes = attn_chunk * hidden_chunk * elem_bytes
    oproj_ln_param_bytes = 2 * hidden_chunk * elem_bytes
    hidden_chunk_bytes = s * hidden_chunk * elem_bytes

    gate_up_weight_bytes = 2 * hidden_chunk * intermediate_chunk * elem_bytes
    gate_up_intermediate_bytes = s * intermediate_chunk * elem_bytes
    down_weight_bytes = intermediate_chunk * hidden_chunk * elem_bytes
    down_output_store_bytes = hidden_chunk_bytes

    dram_results = [
        run_dram("prefill_qkv_input_and_weight", "load", qkv_left_load_bytes, args, args.work_dir),
        run_dram("prefill_qkv_kv_cache", "store", qkv_kv_store_bytes, args, args.work_dir),
        run_dram("prefill_mha_kv_slice", "load", mha_kv_slice_bytes, args, args.work_dir),
        run_dram("prefill_oproj_weight", "load", oproj_weight_bytes, args, args.work_dir),
        run_dram("prefill_oproj_ln_param", "load", oproj_ln_param_bytes, args, args.work_dir),
        run_dram("prefill_ffn_gate_up_weight", "load", gate_up_weight_bytes, args, args.work_dir),
        run_dram("prefill_ffn_down_weight", "load", down_weight_bytes, args, args.work_dir),
        run_dram("prefill_ffn_down_output", "store", down_output_store_bytes, args, args.work_dir),
    ]
    dram = {(item.label, item.operation): item for item in dram_results}

    qkv_input_bcast = measure_row_broadcast("prefill_qkv_input_row_broadcast", qkv_input_bytes, args, args.work_dir)
    qkv_col_reduce = measure_column_reduce("prefill_qkv_column_reduce", s * qkv_chunk * elem_bytes, args, args.work_dir)
    mha_q_scatter = measure_q_scatter("prefill_mha_q_scatter", mha_q_bytes_per_pe, args, args.work_dir)
    mha_kv_broadcast = measure_kv_allgather_broadcast(
        "prefill_mha_kv_distribution",
        mha_kv_slice_bytes,
        mha_kv_bytes_tp,
        args,
        args.work_dir,
    )
    mha_output_gather = measure_all_to_left_edge("prefill_mha_output_to_oproj", mha_output_bytes_per_pe, args, args.work_dir)
    mha_output_bcast = measure_row_broadcast("prefill_oproj_input_row_broadcast", s * attn_chunk * elem_bytes, args, args.work_dir)
    oproj_reduce = measure_column_reduce("prefill_oproj_output_reduce", hidden_chunk_bytes, args, args.work_dir)
    ln_stats = run_booksim_stage(
        "prefill_layernorm_stats",
        [1, 2, 3],
        [0, 0, 0, 0] + list(range(4, 16)),
        s * 2 * 4,
        args,
        args.work_dir,
    )
    ln_bcast = run_booksim_stage(
        "prefill_layernorm_broadcast",
        [0],
        "row_bcast(4)",
        s * 2 * 4,
        args,
        args.work_dir,
        batch_size=3,
    )
    ln_col_bcast = measure_column_broadcast("prefill_layernorm_output_col_broadcast", hidden_chunk_bytes, args, args.work_dir)
    gate_reduce = run_booksim_stage(
        "prefill_gate_up_horizontal_reduce",
        [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15],
        [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12],
        2 * gate_up_intermediate_bytes,
        args,
        args.work_dir,
    )
    down_input_bcast = measure_row_broadcast("prefill_down_input_row_broadcast", gate_up_intermediate_bytes, args, args.work_dir)
    down_reduce = measure_column_reduce("prefill_down_output_reduce", hidden_chunk_bytes, args, args.work_dir)

    comm = {
        "qkv": [qkv_input_bcast, qkv_col_reduce],
        "mha": mha_q_scatter + mha_kv_broadcast + [mha_output_gather],
        "oproj_ln": [mha_output_bcast, oproj_reduce, ln_stats, ln_bcast, ln_col_bcast],
        "ffn": [gate_reduce, down_input_bcast, down_reduce],
    }

    compute_capacity = args.macs_per_pe * args.compute_frequency_ghz * 1e9 * args.compute_utilization
    to_us = lambda ops: ops / compute_capacity * 1e6

    qkv_compute_us = to_us(s * hidden_chunk * qkv_chunk)
    qkv_comm_us = format_us(sum_latency(comm["qkv"]))
    qkv_load_us = format_us(dram[("prefill_qkv_input_and_weight", "load")].latency_ns)
    qkv_store_us = format_us(dram[("prefill_qkv_kv_cache", "store")].latency_ns)
    qkv_conservative_us = qkv_load_us + qkv_comm_us + qkv_compute_us + qkv_store_us
    qkv_overlap_us = max(qkv_load_us, qkv_comm_us, qkv_compute_us) + qkv_store_us

    causal_scores = s * (s + 1) // 2
    qk_macs = max_causal_scores_per_pe * args.head_dim
    av_macs = qk_macs
    softmax_ops = max_causal_scores_per_pe * args.softmax_ops_per_score
    mha_compute_us = to_us(qk_macs + av_macs + softmax_ops)
    mha_comm_us = format_us(sum_latency(comm["mha"]))
    mha_load_us = format_us(dram[("prefill_mha_kv_slice", "load")].latency_ns)
    mha_store_us = 0.0
    mha_conservative_us = mha_load_us + mha_comm_us + mha_compute_us
    mha_overlap_us = max(mha_load_us, mha_comm_us, mha_compute_us)

    oproj_compute_us = to_us(s * attn_chunk * hidden_chunk)
    ln_compute_us = to_us(s * hidden_chunk * args.layernorm_ops_per_element)
    oproj_ln_comm_us = format_us(sum_latency(comm["oproj_ln"]))
    oproj_load_us = format_us(
        dram[("prefill_oproj_weight", "load")].latency_ns
        + dram[("prefill_oproj_ln_param", "load")].latency_ns
    )
    oproj_ln_conservative_us = oproj_load_us + oproj_ln_comm_us + oproj_compute_us + ln_compute_us
    oproj_ln_overlap_us = max(oproj_load_us, oproj_ln_comm_us, oproj_compute_us) + ln_compute_us

    gate_up_compute_us = to_us(2 * s * hidden_chunk * intermediate_chunk)
    swiglu_compute_us = to_us(s * intermediate_chunk * args.swiglu_ops_per_element)
    down_compute_us = to_us(s * intermediate_chunk * hidden_chunk)
    ffn_compute_us = gate_up_compute_us + swiglu_compute_us + down_compute_us
    ffn_comm_us = format_us(sum_latency(comm["ffn"]))
    ffn_load_us = format_us(
        dram[("prefill_ffn_gate_up_weight", "load")].latency_ns
        + dram[("prefill_ffn_down_weight", "load")].latency_ns
    )
    ffn_store_us = format_us(dram[("prefill_ffn_down_output", "store")].latency_ns)
    ffn_conservative_us = ffn_load_us + ffn_comm_us + ffn_compute_us + ffn_store_us
    ffn_overlap_us = max(ffn_load_us, ffn_comm_us, ffn_compute_us) + ffn_store_us

    mha_oproj_ln_conservative_us = mha_conservative_us + oproj_ln_conservative_us
    mha_oproj_ln_overlap_us = mha_overlap_us + oproj_ln_overlap_us

    rows = [
        {
            "stage": "QKV generation",
            "matrix": f"[{s},8192]x[8192,{qkv_out_tp}]",
            "per_pe": f"[{s},{hidden_chunk}]x[{hidden_chunk},{qkv_chunk}]",
            "compute_us": qkv_compute_us,
            "communication_us": qkv_comm_us,
            "dram_load_us": qkv_load_us,
            "dram_store_us": qkv_store_us,
            "e2e_conservative_us": qkv_conservative_us,
            "e2e_overlap_us": qkv_overlap_us,
        },
        {
            "stage": "MHA causal attention",
            "matrix": f"TP-local {q_heads_tp} Q heads, {kv_heads_tp} KV head, causal S={s}",
            "per_pe": f"1 Q head x interleaved query shard <= {max_query_count_per_pe} tokens",
            "compute_us": mha_compute_us,
            "communication_us": mha_comm_us,
            "dram_load_us": mha_load_us,
            "dram_store_us": mha_store_us,
            "e2e_conservative_us": mha_conservative_us,
            "e2e_overlap_us": mha_overlap_us,
        },
        {
            "stage": "Output projection + LN",
            "matrix": f"[{s},{local_attn_dim}]x[{local_attn_dim},8192]",
            "per_pe": f"[{s},{attn_chunk}]x[{attn_chunk},{hidden_chunk}]",
            "compute_us": oproj_compute_us + ln_compute_us,
            "communication_us": oproj_ln_comm_us,
            "dram_load_us": oproj_load_us,
            "dram_store_us": 0.0,
            "e2e_conservative_us": oproj_ln_conservative_us,
            "e2e_overlap_us": oproj_ln_overlap_us,
        },
        {
            "stage": "FFN gate/up/down",
            "matrix": f"[{s},8192] -> [{s},{local_intermediate}] -> [{s},8192]",
            "per_pe": (
                f"gate/up [{s},{hidden_chunk}]x[{hidden_chunk},{intermediate_chunk}], "
                f"down [{s},{intermediate_chunk}]x[{intermediate_chunk},{hidden_chunk}]"
            ),
            "compute_us": ffn_compute_us,
            "communication_us": ffn_comm_us,
            "dram_load_us": ffn_load_us,
            "dram_store_us": ffn_store_us,
            "e2e_conservative_us": ffn_conservative_us,
            "e2e_overlap_us": ffn_overlap_us,
        },
    ]

    dimensions = {
        "batch": args.batch,
        "seq_len": s,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "tp": args.tp,
        "q_heads": args.num_attention_heads,
        "kv_heads": args.num_kv_heads,
        "q_heads_tp": q_heads_tp,
        "kv_heads_tp": kv_heads_tp,
        "gqa_group_size": gqa_group_size,
        "pes_per_q_head": pes_per_q_head,
        "q_heads_per_pe": 1,
        "query_tokens_per_pe_max": max_query_count_per_pe,
        "head_dim": args.head_dim,
        "qkv_tp_out": qkv_out_tp,
        "local_attention_dim": local_attn_dim,
        "local_intermediate": local_intermediate,
    }
    summary = {
        "qkv_conservative_us": qkv_conservative_us,
        "qkv_overlap_us": qkv_overlap_us,
        "mha_conservative_us": mha_conservative_us,
        "mha_overlap_us": mha_overlap_us,
        "oproj_ln_conservative_us": oproj_ln_conservative_us,
        "oproj_ln_overlap_us": oproj_ln_overlap_us,
        "mha_oproj_ln_conservative_us": mha_oproj_ln_conservative_us,
        "mha_oproj_ln_overlap_us": mha_oproj_ln_overlap_us,
        "ffn_conservative_us": ffn_conservative_us,
        "ffn_overlap_us": ffn_overlap_us,
        "e2e_conservative_us": qkv_conservative_us + mha_oproj_ln_conservative_us + ffn_conservative_us,
        "e2e_overlap_us": qkv_overlap_us + mha_oproj_ln_overlap_us + ffn_overlap_us,
        "qkv_compute_us": qkv_compute_us,
        "mha_compute_us": mha_compute_us,
        "oproj_compute_us": oproj_compute_us,
        "layernorm_compute_us": ln_compute_us,
        "ffn_compute_us": ffn_compute_us,
        "mha_causal_scores_per_head": causal_scores,
        "mha_causal_scores_per_pe_max": max_causal_scores_per_pe,
        "mha_q_scatter_us": format_us(sum_latency(mha_q_scatter)),
        "mha_q_scatter_bytes": mha_q_bytes_per_pe,
        "mha_kv_broadcast_us": format_us(sum_latency(mha_kv_broadcast)),
        "mha_kv_broadcast_bytes": mha_kv_bytes_tp,
        "mha_kv_slice_bytes": mha_kv_slice_bytes,
        "mha_kv_row_allgather_us": format_us(mha_kv_broadcast[0].latency_ns),
        "mha_kv_column_broadcast_us": format_us(mha_kv_broadcast[1].latency_ns),
        "mha_output_gather_us": format_us(mha_output_gather.latency_ns),
        "mha_output_gather_bytes": mha_output_bytes_per_pe,
    }

    outputs = write_outputs(args, dimensions, rows, dram_results, comm, summary)
    print("Llama2-70B prefill simulation complete")
    print(f"  seq_len                  : {s}")
    print(f"  QKV conservative         : {qkv_conservative_us:.6f} us")
    print(f"  MHA+OProj+LN conservative: {mha_oproj_ln_conservative_us:.6f} us")
    print(f"  FFN conservative         : {ffn_conservative_us:.6f} us")
    print(f"  E2E conservative         : {summary['e2e_conservative_us']:.6f} us")
    print(f"  E2E overlap lower bound  : {summary['e2e_overlap_us']:.6f} us")
    for output in outputs:
        print(f"  output                   : {output}")


if __name__ == "__main__":
    main()
