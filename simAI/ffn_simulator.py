#!/usr/bin/env python3

"""Model Llama2-70B decode FFN on a 4x4 HeLioS-style PE array."""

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


def measure_input_row_broadcast(label, chunk_bytes, args, work_dir):
    return run_booksim_stage(
        label,
        [0, 4, 8, 12],
        "row_bcast(4)",
        chunk_bytes,
        args,
        work_dir,
        batch_size=3,
    )


def measure_gate_up_to_down(intermediate_chunk_bytes, args, work_dir):
    stages = []

    # After the LayerNorm column broadcast, PE columns hold hidden chunks and
    # PE rows hold local-intermediate chunks.  Reduce gate/up partial sums
    # horizontally to the left edge of each row.
    destinations = identity_destinations()
    sources = []
    for row in range(4):
        root = row * 4
        for column in range(1, 4):
            node = row * 4 + column
            sources.append(node)
            destinations[node] = root
    stages.append(
        run_booksim_stage(
            "ffn_gate_up_horizontal_reduce",
            sources,
            destinations,
            2 * intermediate_chunk_bytes,
            args,
            work_dir,
        )
    )

    # Apply SwiGLU at the left edge, then row-broadcast each activated chunk
    # for the Fig. 11-style down projection.
    stages.append(
        measure_input_row_broadcast(
            "down_input_row_broadcast",
            intermediate_chunk_bytes,
            args,
            work_dir,
        )
    )
    return stages


def q_style_reduce_gather(label, chunk_bytes, args, work_dir):
    root_row = 1
    reduce_sources = [node for node in range(16) if node // 4 != root_row]
    root_sources = [root_row * 4 + column for column in range(4)]
    all_sources = list(range(16))
    return [
        run_booksim_stage(
            f"{label}_x_reduce",
            reduce_sources,
            f"col_reduce({{4,{root_row}}})",
            chunk_bytes,
            args,
            work_dir,
        ),
        run_booksim_stage(
            f"{label}_x_broadcast",
            root_sources,
            f"col_bcast({{4,{root_row}}})",
            chunk_bytes,
            args,
            work_dir,
            batch_size=3,
        ),
        run_booksim_stage(
            f"{label}_y_all_gather",
            all_sources,
            "row_bcast(4)",
            chunk_bytes,
            args,
            work_dir,
            batch_size=3,
        ),
    ]


def write_outputs(args, dimensions, rows, dram_results, comm, summary):
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.output_dir / "ffn_latency.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = args.output_dir / "ffn_latency.json"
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

    md_path = args.output_dir / "FFN建模结果.md"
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

    return f"""# Llama2-70B Decode FFN 建模结果

## 配置

- 模型：Llama2-70B，hidden size {args.hidden_size}，intermediate size {args.intermediate_size}，TP={args.tp}。
- Decode batch={args.batch}，数据类型 BF16。
- 每个 TP device 使用 4x4 PE 阵列；每 PE 有 {args.macs_per_pe} 个 MAC，计算频率 {args.compute_frequency_ghz:g} GHz，有效利用率 {args.compute_utilization:.0%}。
- FFN 从 MHA/output projection 末尾已经完成的 LayerNorm + normalized hidden broadcast 之后开始。

## 映射

- 输入已经是 MHA 末尾 LayerNorm 后并广播到全阵列的 normalized hidden：每个 PE column 持有一个 `[16,{dimensions["hidden_chunk"]}]` hidden chunk，每个 PE row 负责一个 local-intermediate chunk。
- FFN gate/up projection 按 Fig. 13(b) 的 column-parallel SwiGLU 建模：每个 TP device 的本地 intermediate width 是 `{dimensions["local_intermediate"]}`，gate 和 up 两个 GEMM 都为 `[16,{args.hidden_size}] x [{args.hidden_size},{dimensions["local_intermediate"]}]`。
- 每个 PE 的 gate/up 权重 tile 是 `[{dimensions["hidden_chunk"]},{dimensions["intermediate_chunk"]}]`，两个 projection 融合加载；partial gate/up 结果在每一行内沿**水平方向** reduce 到第一列 PE，得到 4 个 `[16,{dimensions["intermediate_chunk"]}]` chunk。
- `SiLU(gate) * up` 在第一列 PE 上执行，随后沿**水平方向** row-broadcast，作为 down projection 的 Fig. 11 输入。
- Down projection 是 TP row-parallel 的本地 GEMM：`[16,{dimensions["local_intermediate"]}] x [{dimensions["local_intermediate"]},{args.hidden_size}] -> partial hidden[16,{args.hidden_size}]`，每 PE 计算 `[16,{dimensions["intermediate_chunk"]}] x [{dimensions["intermediate_chunk"]},{dimensions["hidden_chunk"]}]`。跨 TP 的 final all-reduce 仍未计入。

## 延时结果

{chr(10).join(table_lines)}

## Overlap 与端到端

- FFN gate+up：权重 load **{summary["gate_up_weight_dram_load_us"]:.6f} us**，GEMM 计算 **{summary["gate_up_compute_us"]:.6f} us**。
- SwiGLU 与 down 输入重排通信：**{summary["gate_up_to_down_communication_us"]:.6f} us**；SwiGLU 计算 **{summary["swiglu_compute_us"]:.6f} us**。
- Down projection：权重 load **{summary["down_weight_dram_load_us"]:.6f} us**，计算 **{summary["down_compute_us"]:.6f} us**，片内 reduce/all-gather 通信 **{summary["down_output_communication_us"]:.6f} us**，输出 store **{summary["down_output_store_us"]:.6f} us**。
- 保守端到端：**{summary["e2e_conservative_us"]:.6f} us**。
- 权重/输入准备 overlap 下界：**{summary["e2e_overlap_us"]:.6f} us**。

默认建议使用保守端到端作为当前 Step3 数字；overlap 下界用于观察 DRAM weight load 与 NoC/input 准备重叠后的潜力。

## 建模说明

- Llama2 使用 SwiGLU MLP，因此本模型包含 gate projection、up projection、SiLU 和逐元素乘法。
- LayerNorm 已合并到 MHA/output projection 结尾，FFN 不再重复计算该阶段。
- Down projection 后的跨 8 个 TP device all-reduce 未建模，和 Step3 开头的 all-reduce 假设保持一致。
- Ramulator2 与 BookSim2 参数沿用 Step1/Step2：每 PE 8 channels、16 banks/channel、256-bit Column I/O、2 KiB row、500 MHz；NoC 为 1024-bit/cycle、1 GHz mesh。

复现命令：`python3 ffn_simulator.py`。
"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--intermediate-size", type=int, default=None)
    parser.add_argument("--macs-per-pe", type=int, default=16384)
    parser.add_argument("--compute-frequency-ghz", type=float, default=1.0)
    parser.add_argument("--compute-utilization", type=float, default=0.8)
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
    apply_model_config(args, include_attention=False, include_intermediate=True)
    if min(
        args.batch,
        args.tp,
        args.hidden_size,
        args.intermediate_size,
        args.macs_per_pe,
        args.compute_frequency_ghz,
        args.compute_utilization,
        args.swiglu_ops_per_element,
        args.noc_frequency_ghz,
        args.flit_width_bits,
        args.vc_buffer_size,
        args.dram_tck_ns,
        args.dram_burst_bytes,
    ) <= 0:
        raise ValueError("All dimensions and hardware parameters must be positive")
    if args.batch != 16:
        raise ValueError("The current 4x4 PE request mapping assumes batch=16")
    if args.hidden_size % 4 or args.intermediate_size % args.tp:
        raise ValueError("Hidden must divide by 4 and intermediate must divide by TP")
    local_intermediate = args.intermediate_size // args.tp
    if local_intermediate % 4:
        raise ValueError("The 4x4 PE mapping requires local intermediate divisible by 4")
    if not args.ramulator.exists() or not args.booksim.exists():
        raise FileNotFoundError("Build Ramulator2 and BookSim2 before running the simulator")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    elem_bytes = 2
    hidden_chunk = args.hidden_size // 4
    intermediate_chunk = local_intermediate // 4

    gate_up_weight_bytes = 2 * hidden_chunk * intermediate_chunk * elem_bytes
    down_weight_bytes = intermediate_chunk * hidden_chunk * elem_bytes
    down_output_store_bytes = args.batch * hidden_chunk * elem_bytes
    intermediate_chunk_bytes = args.batch * intermediate_chunk * elem_bytes
    hidden_chunk_bytes = args.batch * hidden_chunk * elem_bytes

    dram_results = [
        run_dram("ffn_gate_up_weights", "load", gate_up_weight_bytes, args, args.work_dir),
        run_dram("ffn_down_weight", "load", down_weight_bytes, args, args.work_dir),
        run_dram("ffn_down_output", "store", down_output_store_bytes, args, args.work_dir),
    ]
    dram_by_key = {(item.label, item.operation): item for item in dram_results}

    gate_up_to_down_comm = measure_gate_up_to_down(
        intermediate_chunk_bytes,
        args,
        args.work_dir,
    )
    down_output_comm = q_style_reduce_gather(
        "ffn_down_output",
        hidden_chunk_bytes,
        args,
        args.work_dir,
    )
    comm = {
        "gate_up_to_down": gate_up_to_down_comm,
        "down_output": down_output_comm,
    }

    compute_capacity = (
        args.macs_per_pe * args.compute_frequency_ghz * 1e9 * args.compute_utilization
    )
    to_us = lambda ops: ops / compute_capacity * 1e6

    gate_up_macs = 2 * args.batch * hidden_chunk * intermediate_chunk
    swiglu_ops = args.batch * intermediate_chunk * args.swiglu_ops_per_element
    down_macs = args.batch * intermediate_chunk * hidden_chunk

    gate_up_compute_us = to_us(gate_up_macs)
    swiglu_compute_us = to_us(swiglu_ops)
    down_compute_us = to_us(down_macs)

    gate_up_weight_load_us = format_us(
        dram_by_key[("ffn_gate_up_weights", "load")].latency_ns
    )
    down_weight_load_us = format_us(dram_by_key[("ffn_down_weight", "load")].latency_ns)
    down_store_us = format_us(dram_by_key[("ffn_down_output", "store")].latency_ns)
    gate_up_to_down_comm_us = format_us(sum_latency(gate_up_to_down_comm))
    down_comm_us = format_us(sum_latency(down_output_comm))

    gate_up_ready_conservative_us = gate_up_weight_load_us
    gate_up_ready_overlap_us = gate_up_weight_load_us
    gate_up_total_conservative_us = (
        gate_up_ready_conservative_us
        + gate_up_compute_us
        + gate_up_to_down_comm_us
        + swiglu_compute_us
    )
    gate_up_total_overlap_us = (
        gate_up_ready_overlap_us
        + gate_up_compute_us
        + gate_up_to_down_comm_us
        + swiglu_compute_us
    )
    down_total_conservative_us = (
        down_weight_load_us
        + down_compute_us
        + max(down_comm_us, down_store_us)
    )
    down_total_overlap_us = (
        max(down_weight_load_us, gate_up_to_down_comm_us)
        + down_compute_us
        + max(down_comm_us, down_store_us)
    )
    e2e_conservative_us = gate_up_total_conservative_us + down_total_conservative_us
    e2e_overlap_us = (
        gate_up_ready_overlap_us
        + gate_up_compute_us
        + swiglu_compute_us
        + max(gate_up_to_down_comm_us, down_weight_load_us)
        + down_compute_us
        + max(down_comm_us, down_store_us)
    )

    rows = [
        {
            "scope": "Gate + Up projection",
            "tp_local_matrix": f"2 x [16,{args.hidden_size}]x[{args.hidden_size},{local_intermediate}]",
            "per_pe_matrix": f"2 x [16,{hidden_chunk}]x[{hidden_chunk},{intermediate_chunk}]",
            "compute_us": gate_up_compute_us,
            "communication_us": gate_up_to_down_comm_us,
            "dram_load_us": gate_up_weight_load_us,
            "dram_store_us": 0.0,
        },
        {
            "scope": "SwiGLU",
            "tp_local_matrix": f"gate/up [16,{local_intermediate}]",
            "per_pe_matrix": f"chunk [16,{intermediate_chunk}]",
            "compute_us": swiglu_compute_us,
            "communication_us": 0.0,
            "dram_load_us": 0.0,
            "dram_store_us": 0.0,
        },
        {
            "scope": "Down projection",
            "tp_local_matrix": f"[16,{local_intermediate}]x[{local_intermediate},{args.hidden_size}]",
            "per_pe_matrix": f"[16,{intermediate_chunk}]x[{intermediate_chunk},{hidden_chunk}]",
            "compute_us": down_compute_us,
            "communication_us": down_comm_us,
            "dram_load_us": down_weight_load_us,
            "dram_store_us": down_store_us,
        },
        {
            "scope": "FFN total",
            "tp_local_matrix": f"hidden {args.hidden_size}, local intermediate {local_intermediate}",
            "per_pe_matrix": "fused gate/up tile + down tile",
            "compute_us": gate_up_compute_us + swiglu_compute_us + down_compute_us,
            "communication_us": gate_up_to_down_comm_us + down_comm_us,
            "dram_load_us": gate_up_weight_load_us + down_weight_load_us,
            "dram_store_us": down_store_us,
        },
    ]

    dimensions = {
        "batch": args.batch,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "tp": args.tp,
        "local_intermediate": local_intermediate,
        "hidden_chunk": hidden_chunk,
        "intermediate_chunk": intermediate_chunk,
        "gate_up_weight_tp": [args.hidden_size, local_intermediate],
        "down_weight_tp": [local_intermediate, args.hidden_size],
        "gate_up_per_pe": [args.batch, hidden_chunk, intermediate_chunk],
        "down_per_pe": [args.batch, intermediate_chunk, hidden_chunk],
    }
    summary = {
        "gate_up_weight_dram_load_us": gate_up_weight_load_us,
        "gate_up_compute_us": gate_up_compute_us,
        "gate_up_to_down_communication_us": gate_up_to_down_comm_us,
        "swiglu_compute_us": swiglu_compute_us,
        "gate_up_total_conservative_us": gate_up_total_conservative_us,
        "gate_up_total_overlap_us": gate_up_total_overlap_us,
        "down_weight_dram_load_us": down_weight_load_us,
        "down_compute_us": down_compute_us,
        "down_output_communication_us": down_comm_us,
        "down_output_store_us": down_store_us,
        "down_total_conservative_us": down_total_conservative_us,
        "down_total_overlap_us": down_total_overlap_us,
        "e2e_conservative_us": e2e_conservative_us,
        "e2e_overlap_us": e2e_overlap_us,
    }

    outputs = write_outputs(args, dimensions, rows, dram_results, comm, summary)

    print("Llama2-70B decode FFN simulation complete")
    print(f"  gate/up projection compute: {gate_up_compute_us:.6f} us")
    print(f"  gate/up weight load       : {gate_up_weight_load_us:.6f} us")
    print(f"  gate/up -> down comm      : {gate_up_to_down_comm_us:.6f} us")
    print(f"  down projection compute   : {down_compute_us:.6f} us")
    print(f"  down projection comm      : {down_comm_us:.6f} us")
    print(f"  E2E conservative          : {e2e_conservative_us:.6f} us")
    print(f"  E2E overlap lower bound   : {e2e_overlap_us:.6f} us")
    for output in outputs:
        print(f"  output                    : {output}")


if __name__ == "__main__":
    main()
