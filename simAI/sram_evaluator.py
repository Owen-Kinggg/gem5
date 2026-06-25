#!/usr/bin/env python3

"""Evaluate per-PE SRAM capacity for Step4 overlap opportunities."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ELEM_BYTES = 2
ACC_BYTES = 4


@dataclass(frozen=True)
class TileChoice:
    stage: str
    tile_k: int
    tiles: int
    sram_bytes: int
    weight_bytes: int
    compute_us: float
    dram_load_us: float
    pipelined_us: float
    note: str


def ceil_div(a, b):
    return (a + b - 1) // b


def load_json(path):
    with path.open("r", encoding="utf-8") as input_file:
        return json.load(input_file)


def mib(value):
    return value / (1024 * 1024)


def fmt_us(value):
    return round(value, 6)


def pipeline_time(loads, computes, *, compute_ready_us=0.0):
    if len(loads) != len(computes):
        raise ValueError("loads and computes must have the same length")
    load_done = 0.0
    compute_done = compute_ready_us
    for load_us, compute_us in zip(loads, computes):
        load_done += load_us
        compute_done = max(compute_done, load_done) + compute_us
    return compute_done


def split_by_k(total_k, tile_k, total_compute_us, total_load_us):
    loads = []
    computes = []
    remaining = total_k
    while remaining > 0:
        current = min(tile_k, remaining)
        fraction = current / total_k
        loads.append(total_load_us * fraction)
        computes.append(total_compute_us * fraction)
        remaining -= current
    return loads, computes


def qkv_sram_bytes(tile_k, out_chunk):
    input_buffer = 16 * tile_k * ELEM_BYTES
    weight_buffer = tile_k * out_chunk * ELEM_BYTES
    accumulator = 16 * out_chunk * ACC_BYTES
    q_resident = 1024 * ELEM_BYTES
    kv_store_buffer = 2 * 128 * ELEM_BYTES
    return 2 * (input_buffer + weight_buffer) + accumulator + q_resident + kv_store_buffer


def gate_up_sram_bytes(tile_k, intermediate_chunk):
    input_buffer = 16 * tile_k * ELEM_BYTES
    weight_buffer = 2 * tile_k * intermediate_chunk * ELEM_BYTES
    accumulator = 2 * 16 * intermediate_chunk * ACC_BYTES
    activation_buffer = 16 * intermediate_chunk * ELEM_BYTES
    return 2 * (input_buffer + weight_buffer) + accumulator + activation_buffer


def down_sram_bytes(tile_k, hidden_chunk):
    input_buffer = 16 * tile_k * ELEM_BYTES
    weight_buffer = tile_k * hidden_chunk * ELEM_BYTES
    accumulator = 16 * hidden_chunk * ACC_BYTES
    output_store_buffer = 16 * hidden_chunk * ELEM_BYTES
    return 2 * (input_buffer + weight_buffer) + accumulator + output_store_buffer


def oproj_sram_bytes(tile_k, hidden_chunk):
    input_buffer = 16 * tile_k * ELEM_BYTES
    weight_buffer = tile_k * hidden_chunk * ELEM_BYTES
    accumulator = 16 * hidden_chunk * ACC_BYTES
    norm_buffer = 16 * hidden_chunk * ELEM_BYTES
    return 2 * (input_buffer + weight_buffer) + accumulator + norm_buffer


def attention_sram_bytes(tile_tokens, q_heads_per_tp, head_dim):
    q = q_heads_per_tp * head_dim * ELEM_BYTES
    k_tile = tile_tokens * head_dim * ELEM_BYTES
    v_tile = tile_tokens * head_dim * ELEM_BYTES
    scores = q_heads_per_tp * tile_tokens * ACC_BYTES
    probs = q_heads_per_tp * tile_tokens * ELEM_BYTES
    output = q_heads_per_tp * head_dim * ACC_BYTES
    return q + 2 * (k_tile + v_tile) + scores + probs + output


def choose_tile(stage, total_k, weight_bytes, compute_us, load_us, sram_fn, limit_bytes, note):
    candidates = [64, 128, 192, 224, 256, 320, 384, 448, 512, 768, 896, 1024, 1536, 2048]
    valid = []
    for tile_k in candidates:
        if tile_k > total_k:
            continue
        sram = sram_fn(tile_k)
        if sram <= limit_bytes:
            loads, computes = split_by_k(total_k, tile_k, compute_us, load_us)
            valid.append(
                TileChoice(
                    stage=stage,
                    tile_k=tile_k,
                    tiles=ceil_div(total_k, tile_k),
                    sram_bytes=sram,
                    weight_bytes=weight_bytes,
                    compute_us=fmt_us(compute_us),
                    dram_load_us=fmt_us(load_us),
                    pipelined_us=fmt_us(pipeline_time(loads, computes)),
                    note=note,
                )
            )
    if not valid:
        raise ValueError(f"No SRAM-feasible tile found for {stage}")
    return min(valid, key=lambda item: (item.pipelined_us, -item.tile_k))


def render_markdown(limit_bytes, rows, choices, timing):
    capacity_lines = [
        "| 环节 | 建议 tile | SRAM/PE (MiB) | 原始权重/数据 (MiB) | 计算 (us) | DRAM load (us) | 流水后主体 (us) | 说明 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for choice in choices:
        capacity_lines.append(
            "| {stage} | {tile_k} | {sram:.3f} | {weight:.3f} | {compute:.6f} | {load:.6f} | {pipe:.6f} | {note} |".format(
                stage=choice.stage,
                tile_k=choice.tile_k,
                sram=mib(choice.sram_bytes),
                weight=mib(choice.weight_bytes),
                compute=choice.compute_us,
                load=choice.dram_load_us,
                pipe=choice.pipelined_us,
                note=choice.note,
            )
        )

    overlap_lines = [
        "| 环节 | 可 overlap 的内容 | SRAM 结论 | 延时贡献 (us) |",
        "|---|---|---|---:|",
    ]
    for row in rows:
        overlap_lines.append(
            "| {stage} | {overlap} | {sram} | {latency_us:.6f} |".format(**row)
        )

    return f"""# Step 4: 每 PE SRAM 大小与 Overlap 评估

## 结论

- 在每 PE SRAM 不超过 **2.5 MiB**（{limit_bytes} bytes）的约束下，可以支持 QKV、MHA/output projection 和 FFN 的双缓冲流式执行。
- 推荐按 **2.5 MiB/PE** 配置；其中 FFN gate/up 是容量最紧的环节，采用 `Ktile=320` 时峰值约 **2.260 MiB/PE**，留给 DMA descriptor、地址队列和控制状态约 **0.240 MiB/PE**。
- 权重不能全部常驻 SRAM：FFN gate/up 每 PE 权重约 **7.000 MiB**，down projection 每 PE 权重约 **3.500 MiB**，必须从 3DDRAM 分块流式读取。
- 在该 SRAM 约束下，单层 decode 的端到端延时从 step1-3 保守串行的 **{timing["baseline_conservative_us"]:.6f} us** 降到 **{timing["sram_overlap_e2e_us"]:.6f} us**。如果沿用 step1-3 已给出的乐观 overlap 下界，则是 **{timing["existing_lower_bound_us"]:.6f} us**；本评估把 FFN 大权重 tile 化后进一步得到 **{timing["sram_overlap_e2e_us"]:.6f} us**。

## 容量拆分

{chr(10).join(capacity_lines)}

## 可以 Overlap 的环节

{chr(10).join(overlap_lines)}

## 端到端延时

| 口径 | QKV (us) | MHA + OProj + LN (us) | FFN (us) | 单层总计 (us) |
|---|---:|---:|---:|---:|
| Step1-3 保守串行 | {timing["qkv_conservative_us"]:.6f} | {timing["mha_conservative_us"]:.6f} | {timing["ffn_conservative_us"]:.6f} | {timing["baseline_conservative_us"]:.6f} |
| Step1-3 已有 overlap 下界 | {timing["qkv_optimistic_us"]:.6f} | {timing["mha_streaming_us"]:.6f} | {timing["ffn_existing_overlap_us"]:.6f} | {timing["existing_lower_bound_us"]:.6f} |
| 2.5 MiB SRAM tile 流水 | {timing["qkv_sram_us"]:.6f} | {timing["mha_sram_us"]:.6f} | {timing["ffn_sram_us"]:.6f} | {timing["sram_overlap_e2e_us"]:.6f} |

## 建模说明

- SRAM 容量按 BF16 activation/weight、FP32 accumulator 估算；双缓冲只对流式 input/weight/KV tile 计入，accumulator 和输出 staging 为单份。
- FFN 的 tile 流水按 sequential 3DDRAM stream 建模：第一个 weight tile 先 load，后续 tile load 与当前 tile compute overlap；由于 gate/up 与 down 权重都大于 SRAM，不假设全权重常驻。
- QKV 和 MHA 的 2.5 MiB SRAM 足以达到 step1/step2 报告里的 streaming/optimistic 下界；剩余主要瓶颈是 NoC 上的 reduce/broadcast，而不是 SRAM 容量。
- 跨 TP device 的 all-reduce 仍按 step2/step3 假设不计入。

复现命令：`python3 sram_evaluator.py`。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--sram-mib", type=float, default=2.5)
    args = parser.parse_args()

    results_dir = args.results_dir if args.results_dir.is_absolute() else HERE / args.results_dir
    limit_bytes = int(args.sram_mib * 1024 * 1024)

    qkv = load_json(results_dir / "qkv_latency.json")
    mha = load_json(results_dir / "mha_latency.json")
    ffn = load_json(results_dir / "ffn_latency.json")

    qkv_summary = qkv["summary"]
    mha_summary = mha["summary"]
    ffn_summary = ffn["summary"]
    ffn_dim = ffn["dimensions"]
    mha_dim = mha["dimensions"]
    mha_local_hidden_chunk = mha_dim.get(
        "local_hidden_chunk",
        mha_dim["output_projection_per_pe"][1],
    )
    mha_global_hidden_chunk = mha_dim.get(
        "global_hidden_chunk",
        mha_dim["output_projection_per_pe"][2],
    )
    attention_kv_cache_bytes = mha_summary.get(
        "attention_kv_cache_bytes_per_pe",
        next(item["bytes"] for item in mha["dram"] if item["label"] == "mha_kv_cache"),
    )

    qkv_out_chunk = 320
    qkv_choice = choose_tile(
        "QKV fused projection",
        2048,
        2048 * qkv_out_chunk * ELEM_BYTES,
        qkv_summary["compute_us"],
        qkv_summary["left_pe_combined_dram_load_us"],
        lambda tile: qkv_sram_bytes(tile, qkv_out_chunk),
        limit_bytes,
        "input/weight 双缓冲，Q resident，K/V 小写入 buffer",
    )

    attention_sram = attention_sram_bytes(
        mha["assumptions"]["attention_tile_tokens"],
        mha_dim["q_heads_per_tp"],
        128,
    )
    attention_choice = TileChoice(
        stage="Tile attention KV stream",
        tile_k=mha["assumptions"]["attention_tile_tokens"],
        tiles=ceil_div(mha_dim["input_length"], mha["assumptions"]["attention_tile_tokens"]),
        sram_bytes=attention_sram,
        weight_bytes=attention_kv_cache_bytes,
        compute_us=fmt_us(mha_summary["attention_compute_us"]),
        dram_load_us=fmt_us(mha_summary["attention_kv_dram_load_us"]),
        pipelined_us=fmt_us(mha_summary["attention_streaming_us"]),
        note="K/V cache 双缓冲，scores/probs 不落 DRAM",
    )

    oproj_choice = choose_tile(
        "Output projection",
        mha_local_hidden_chunk,
        mha_local_hidden_chunk * mha_global_hidden_chunk * ELEM_BYTES,
        mha_summary["oproj_compute_us"],
        mha_summary["oproj_weight_dram_load_us"],
        lambda tile: oproj_sram_bytes(tile, mha_global_hidden_chunk),
        limit_bytes,
        "权重可按 K 维双缓冲，full tile 也低于 2.5 MiB",
    )

    gate_choice = choose_tile(
        "FFN gate/up projection",
        ffn_dim["hidden_chunk"],
        2 * ffn_dim["hidden_chunk"] * ffn_dim["intermediate_chunk"] * ELEM_BYTES,
        ffn_summary["gate_up_compute_us"],
        ffn_summary["gate_up_weight_dram_load_us"],
        lambda tile: gate_up_sram_bytes(tile, ffn_dim["intermediate_chunk"]),
        limit_bytes,
        "容量最紧；gate/up 两套权重融合流式读取",
    )

    down_choice = choose_tile(
        "FFN down projection",
        ffn_dim["intermediate_chunk"],
        ffn_dim["intermediate_chunk"] * ffn_dim["hidden_chunk"] * ELEM_BYTES,
        ffn_summary["down_compute_us"],
        ffn_summary["down_weight_dram_load_us"],
        lambda tile: down_sram_bytes(tile, ffn_dim["hidden_chunk"]),
        limit_bytes,
        "down 权重流式读取，输出 accumulator 常驻",
    )

    down_loads, down_computes = split_by_k(
        ffn_dim["intermediate_chunk"],
        down_choice.tile_k,
        ffn_summary["down_compute_us"],
        ffn_summary["down_weight_dram_load_us"],
    )
    down_with_prefetch_us = pipeline_time(
        down_loads,
        down_computes,
        compute_ready_us=ffn_summary["gate_up_to_down_communication_us"],
    )
    ffn_sram_us = (
        gate_choice.pipelined_us
        + ffn_summary["swiglu_compute_us"]
        + down_with_prefetch_us
        + max(
            ffn_summary["down_output_communication_us"],
            ffn_summary["down_output_store_us"],
        )
    )

    timing = {
        "qkv_conservative_us": qkv_summary["e2e_conservative_us"],
        "mha_conservative_us": mha_summary["e2e_conservative_us"],
        "ffn_conservative_us": ffn_summary["e2e_conservative_us"],
        "baseline_conservative_us": (
            qkv_summary["e2e_conservative_us"]
            + mha_summary["e2e_conservative_us"]
            + ffn_summary["e2e_conservative_us"]
        ),
        "qkv_optimistic_us": qkv_summary["e2e_optimistic_us"],
        "mha_streaming_us": mha_summary["e2e_streaming_us"],
        "ffn_existing_overlap_us": ffn_summary["e2e_overlap_us"],
        "existing_lower_bound_us": (
            qkv_summary["e2e_optimistic_us"]
            + mha_summary["e2e_streaming_us"]
            + ffn_summary["e2e_overlap_us"]
        ),
        "qkv_sram_us": qkv_summary["e2e_optimistic_us"],
        "mha_sram_us": mha_summary["e2e_streaming_us"],
        "ffn_sram_us": fmt_us(ffn_sram_us),
    }
    timing["sram_overlap_e2e_us"] = fmt_us(
        timing["qkv_sram_us"] + timing["mha_sram_us"] + timing["ffn_sram_us"]
    )

    rows = [
        {
            "stage": "QKV",
            "overlap": "input load、row broadcast、QKV weight load、GEMM tile 流水；Q 与 K/V 通信可按无拥塞上界 overlap",
            "sram": f"峰值 {mib(qkv_choice.sram_bytes):.3f} MiB/PE，低于 2.5 MiB",
            "latency_us": timing["qkv_sram_us"],
        },
        {
            "stage": "Tile Attention",
            "overlap": "K/V cache tile load 与 QK/softmax/AV compute 流水",
            "sram": f"峰值 {mib(attention_choice.sram_bytes):.3f} MiB/PE，KV cache 不常驻",
            "latency_us": mha_summary["attention_streaming_us"],
        },
        {
            "stage": "Output Projection + LN",
            "overlap": "attention output redistribution 与 output projection weight load overlap；LN 参数 load 可与前序 reduce 尽量预取",
            "sram": f"output projection 峰值 {mib(oproj_choice.sram_bytes):.3f} MiB/PE",
            "latency_us": timing["mha_sram_us"] - mha_summary["attention_streaming_us"],
        },
        {
            "stage": "FFN Gate/Up",
            "overlap": "gate/up weight tile load 与 GEMM tile compute overlap",
            "sram": f"峰值 {mib(gate_choice.sram_bytes):.3f} MiB/PE，是全链路最大",
            "latency_us": gate_choice.pipelined_us,
        },
        {
            "stage": "FFN Down",
            "overlap": "down weight tile 可在 gate/up->down 通信期间预取，随后与 down GEMM 流水",
            "sram": f"峰值 {mib(down_choice.sram_bytes):.3f} MiB/PE",
            "latency_us": fmt_us(down_with_prefetch_us),
        },
        {
            "stage": "FFN output",
            "overlap": "down output store 可藏在片内 reduce/all-gather 通信后面",
            "sram": "输出 staging 只需 64 KiB/PE",
            "latency_us": max(
                ffn_summary["down_output_communication_us"],
                ffn_summary["down_output_store_us"],
            ),
        },
    ]

    choices = [qkv_choice, attention_choice, oproj_choice, gate_choice, down_choice]

    csv_path = results_dir / "sram_overlap.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = results_dir / "sram_overlap.json"
    json_path.write_text(
        json.dumps(
            {
                "sram_limit_bytes_per_pe": limit_bytes,
                "sram_limit_mib_per_pe": args.sram_mib,
                "tile_choices": [asdict(choice) for choice in choices],
                "overlap_rows": rows,
                "timing": timing,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    md_path = results_dir / "SRAM大小评估.md"
    md_path.write_text(render_markdown(limit_bytes, rows, choices, timing), encoding="utf-8")

    print("Step4 SRAM evaluation complete")
    print(f"  SRAM limit per PE      : {args.sram_mib:.3f} MiB")
    print(f"  peak selected SRAM     : {max(mib(choice.sram_bytes) for choice in choices):.3f} MiB")
    print(f"  conservative baseline  : {timing['baseline_conservative_us']:.6f} us")
    print(f"  SRAM overlap E2E       : {timing['sram_overlap_e2e_us']:.6f} us")
    print(f"  output                 : {md_path}")
    print(f"  output                 : {json_path}")
    print(f"  output                 : {csv_path}")


if __name__ == "__main__":
    main()
