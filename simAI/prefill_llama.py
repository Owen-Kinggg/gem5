#!/usr/bin/env python3

"""Model Llama prefill and optional per-PE SRAM overlap search on a 4x4 PE array."""

import argparse
import unicodedata
from dataclasses import dataclass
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
    run_embedding_dram,
    sum_latency,
)


ELEM_BYTES = 2
ACC_BYTES = 4


@dataclass(frozen=True)
class TileChoice:
    stage: str
    tile_m: int
    tile_k: int
    tiles: int
    sram_bytes: int
    streamed_bytes: int
    compute_us: float
    dram_load_us: float
    pipelined_us: float
    dram_read_passes: float
    reuse_mode: str
    note: str
    tile_n: int | None = None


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
    stages = []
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
    destinations = identity_destinations()
    for node in range(16):
        destinations[node] = (node % 4) * 4
    return run_booksim_stage(label, list(range(16)), destinations, packet_bytes, args, work_dir)


def measure_feature_to_token_transpose(label, packet_bytes, args, work_dir):
    """Transpose four feature shards into 16 interleaved token shards."""
    sources = [0, 4, 8, 12]
    stages = []
    for wave in range(1, 16):
        destinations = identity_destinations()
        for source in sources:
            destinations[source] = (source + wave) % 16
        stages.append(
            run_booksim_stage(
                f"{label}_wave{wave}",
                sources,
                destinations,
                packet_bytes,
                args,
                work_dir,
            )
        )
    return stages


def measure_token_kv_allgather(label, slice_bytes, args, work_dir):
    """Recursive-doubling all-gather over the 4x4 mesh."""
    stages = []
    exchanges = [
        ("row_pair", lambda node: (node // 4) * 4 + ((node % 4) ^ 1), slice_bytes),
        ("row_group", lambda node: (node // 4) * 4 + ((node % 4) ^ 2), 2 * slice_bytes),
        ("column_pair", lambda node: ((node // 4) ^ 1) * 4 + (node % 4), 4 * slice_bytes),
        ("column_group", lambda node: ((node // 4) ^ 2) * 4 + (node % 4), 8 * slice_bytes),
    ]
    for suffix, destination, packet_bytes in exchanges:
        destinations = [destination(node) for node in range(16)]
        stages.append(
            run_booksim_stage(
                f"{label}_{suffix}",
                list(range(16)),
                destinations,
                packet_bytes,
                args,
                work_dir,
            )
        )
    return stages


def measure_token_to_feature_transpose(label, packet_bytes, args, work_dir):
    """Gather 16 token shards into four first-row feature shards."""
    stages = []
    for wave in range(4):
        destinations = [(node + wave) % 4 for node in range(16)]
        sources = [node for node in range(16) if destinations[node] != node]
        stages.append(
            run_booksim_stage(
                f"{label}_wave{wave}",
                sources,
                destinations,
                packet_bytes,
                args,
                work_dir,
            )
        )
    return stages


def display_width(value):
    text = str(value)
    width = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        width += 2 if unicodedata.east_asian_width(char) in ("F", "W") else 1
    return width


def pad_display(value, width, align="left"):
    text = str(value)
    padding = " " * max(0, width - display_width(text))
    return padding + text if align == "right" else text + padding


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fmt_value(value):
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def render_table(rows, columns, headers=None, right_align=None):
    if not rows:
        return ""
    headers = headers or {column: column for column in columns}
    right_align = set(right_align or [])
    table_rows = []
    for row in rows:
        table_rows.append({column: fmt_value(row.get(column, "")) for column in columns})
    widths = {}
    for column in columns:
        widths[column] = display_width(headers.get(column, column))
        for row in table_rows:
            widths[column] = max(widths[column], display_width(row[column]))

    def border(char="-"):
        return "+" + "+".join(char * (widths[column] + 2) for column in columns) + "+"

    header = (
        "| "
        + " | ".join(pad_display(headers.get(column, column), widths[column]) for column in columns)
        + " |"
    )
    lines = [border("-"), header, border("=")]
    for source, row in zip(rows, table_rows):
        cells = []
        for column in columns:
            align = "right" if column in right_align or is_number(source.get(column)) else "left"
            cells.append(pad_display(row[column], widths[column], align))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append(border("-"))
    return "\n".join(lines)


def mib(value):
    return value / (1024 * 1024)


def hardware_config_rows(args):
    num_vcs = 8
    router_input_ports = 5
    flit_bytes = args.flit_width_bits / 8
    vc_buffer_kib = args.vc_buffer_size * flit_bytes / 1024
    router_buffer_kib = router_input_ports * num_vcs * vc_buffer_kib
    array_router_buffer_mib = 16 * router_buffer_kib / 1024
    noc_bandwidth_gbs = args.flit_width_bits * args.noc_frequency_ghz / 8
    if args.sram_mib is None:
        sram = "not constrained in this run"
    else:
        physical_bytes = int(args.sram_mib * 1024 * 1024)
        usable_bytes = int(physical_bytes * args.sram_usable_ratio) - int(args.sram_reserve_kib * 1024)
        sram = f"{args.sram_mib:g} MiB/PE physical; {mib(usable_bytes):.3f} MiB/PE usable"
    return [
        {"name": "pe_array", "value": "4 x 4"},
        {"name": "macs_per_pe", "value": args.macs_per_pe},
        {"name": "sram_capacity", "value": sram},
        {
            "name": "3ddram_per_pe",
            "value": "8 channels x 16 banks/channel, 256-bit Column I/O, 2 KiB row, 500 MHz",
        },
        {"name": "3ddram_timing", "value": "tRCD=14 ns, tRP=14 ns, tCCD=2 ns, tFAW=30 ns"},
        {"name": "noc_unidirectional_bandwidth", "value": f"{noc_bandwidth_gbs:.3f} GB/s"},
        {
            "name": "noc_router_buffer",
            "value": (
                f"{router_buffer_kib:.3f} KiB/router "
                f"({router_input_ports} input ports x {num_vcs} VCs x "
                f"{args.vc_buffer_size} flits x {int(flit_bytes)} B)"
            ),
        },
        {"name": "noc_total_router_buffer", "value": f"{array_router_buffer_mib:.3f} MiB across 16 routers"},
    ]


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


def tile_compute_efficiency(tile_m, tile_k, *, bank_efficiency, attention=False):
    if attention:
        m_ref = 128
        k_ref = 512
        floor = 0.68
    else:
        m_ref = 128
        k_ref = 256
        floor = 0.65
    m_factor = 0.85 + 0.15 * min(1.0, tile_m / m_ref)
    k_factor = 0.85 + 0.15 * min(1.0, tile_k / k_ref)
    return max(floor, bank_efficiency * m_factor * k_factor)


def split_evenly(total, tile):
    values = []
    remaining = total
    while remaining > 0:
        current = min(tile, remaining)
        values.append(current)
        remaining -= current
    return values


def gemm_tile_sram(tile_m, tile_k, out_cols, *, projections=1, keep_full_weight=False, output_stage=True):
    input_buffer = tile_m * tile_k * ELEM_BYTES
    weight_buffer = projections * tile_k * out_cols * ELEM_BYTES
    weight_part = weight_buffer if keep_full_weight else 2 * weight_buffer
    accumulator = projections * tile_m * out_cols * ACC_BYTES
    output = projections * tile_m * out_cols * ELEM_BYTES if output_stage else 0
    return 2 * input_buffer + weight_part + accumulator + output


def attention_tile_sram(query_tile, kv_tile, head_dim):
    q = query_tile * head_dim * ELEM_BYTES
    kv_double_buffer = 2 * (2 * kv_tile * head_dim * ELEM_BYTES)
    scores = query_tile * kv_tile * ACC_BYTES
    probs = query_tile * kv_tile * ELEM_BYTES
    output = query_tile * head_dim * ACC_BYTES
    return q + kv_double_buffer + scores + probs + output


def choose_gemm_tile(
    stage,
    total_m,
    total_k,
    out_cols,
    streamed_bytes,
    compute_us,
    load_us,
    limit_bytes,
    note,
    *,
    tile_overhead_us=0.0,
    bank_efficiency=1.0,
    projections=1,
    keep_full_weight=False,
    output_stage=True,
):
    m_candidates = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    k_candidates = [32, 64, 96, 128, 192, 224, 256, 320, 384, 512, 768, 1024, 1536, 2048]
    valid = []
    for tile_m in m_candidates:
        if tile_m > total_m:
            continue
        for tile_k in k_candidates:
            if tile_k > total_k:
                continue
            sram = gemm_tile_sram(
                tile_m,
                tile_k,
                out_cols,
                projections=projections,
                keep_full_weight=keep_full_weight,
                output_stage=output_stage,
            )
            if sram > limit_bytes:
                continue

            # Output-stationary GEMM keeps one M-tile's FP32 accumulators until
            # every K-tile has been consumed.  A complete weight matrix is read
            # once only when it fits beside that working set; otherwise every
            # M-tile has to stream the weights again from its local 3D DRAM.
            weight_tile = projections * tile_k * out_cols * ELEM_BYTES
            buffered_weight = weight_tile if keep_full_weight else 2 * weight_tile
            resident_sram = sram - buffered_weight + streamed_bytes
            weight_resident = resident_sram <= limit_bytes
            if weight_resident:
                sram = resident_sram
                dram_read_passes = 1
                reuse_mode = "full weight resident"
            else:
                dram_read_passes = ceil_div(total_m, tile_m)
                reuse_mode = "weight reload per M tile"

            loads = []
            computes = []
            efficiency = tile_compute_efficiency(
                tile_m,
                tile_k,
                bank_efficiency=bank_efficiency,
            )
            for m_index, current_m in enumerate(split_evenly(total_m, tile_m)):
                for current_k in split_evenly(total_k, tile_k):
                    fraction = (current_m * current_k) / (total_m * total_k)
                    if weight_resident and m_index > 0:
                        loads.append(0.0)
                    else:
                        loads.append(load_us * current_k / total_k)
                    computes.append(compute_us * fraction / efficiency + tile_overhead_us)
            valid.append(
                TileChoice(
                    stage=stage,
                    tile_m=tile_m,
                    tile_k=tile_k,
                    tiles=ceil_div(total_m, tile_m) * ceil_div(total_k, tile_k),
                    sram_bytes=sram,
                    streamed_bytes=streamed_bytes * dram_read_passes,
                    compute_us=fmt_us(compute_us),
                    dram_load_us=fmt_us(load_us * dram_read_passes),
                    pipelined_us=fmt_us(pipeline_time(loads, computes)),
                    dram_read_passes=dram_read_passes,
                    reuse_mode=reuse_mode,
                    note=note,
                )
            )
    if not valid:
        raise ValueError(f"No SRAM-feasible tile found for {stage}")
    return min(valid, key=lambda item: (item.pipelined_us, item.tiles, -item.tile_m, -item.tile_k))


def choose_gemm_mkn_tile(
    stage,
    total_m,
    total_k,
    total_n,
    weight_bytes,
    input_bytes,
    compute_us,
    weight_load_us,
    input_load_us,
    limit_bytes,
    note,
    *,
    tile_overhead_us=0.0,
    bank_efficiency=1.0,
):
    """Search an output-stationary M/K/N tile for a token-sharded GEMM."""
    m_candidates = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    k_candidates = [8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    n_candidates = [128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
    valid = []
    for tile_m in m_candidates:
        if tile_m > total_m:
            continue
        for tile_k in k_candidates:
            if tile_k > total_k:
                continue
            for tile_n in n_candidates:
                if tile_n > total_n:
                    continue
                # Double-buffer input and weight tiles; retain FP32 partial sums
                # and a BF16 output tile until all K tiles complete.
                sram = (
                    2 * tile_m * tile_k * ELEM_BYTES
                    + 2 * tile_k * tile_n * ELEM_BYTES
                    + tile_m * tile_n * (ACC_BYTES + ELEM_BYTES)
                )
                if sram > limit_bytes:
                    continue

                m_chunks = split_evenly(total_m, tile_m)
                k_chunks = split_evenly(total_k, tile_k)
                n_chunks = split_evenly(total_n, tile_n)
                efficiency = tile_compute_efficiency(
                    tile_m,
                    tile_k,
                    bank_efficiency=bank_efficiency,
                )
                loads = []
                computes = []
                for current_m in m_chunks:
                    for n_index, current_n in enumerate(n_chunks):
                        for current_k in k_chunks:
                            weight_fraction = (current_k * current_n) / (total_k * total_n)
                            # The materialized boundary load supplies the first N
                            # tile. Later N tiles reread the local input shard.
                            input_fraction = (current_m * current_k) / (total_m * total_k)
                            repeated_input_us = 0.0 if n_index == 0 else input_load_us * input_fraction
                            loads.append(weight_load_us * weight_fraction + repeated_input_us)
                            computes.append(
                                compute_us
                                * (current_m * current_k * current_n)
                                / (total_m * total_k * total_n)
                                / efficiency
                                + tile_overhead_us
                            )

                weight_passes = len(m_chunks)
                input_passes = len(n_chunks)
                valid.append(
                    TileChoice(
                        stage=stage,
                        tile_m=tile_m,
                        tile_k=tile_k,
                        tile_n=tile_n,
                        tiles=len(m_chunks) * len(k_chunks) * len(n_chunks),
                        sram_bytes=sram,
                        streamed_bytes=(
                            weight_bytes * weight_passes
                            + input_bytes * max(0, input_passes - 1)
                        ),
                        compute_us=fmt_us(compute_us),
                        dram_load_us=fmt_us(
                            weight_load_us * weight_passes
                            + input_load_us * max(0, input_passes - 1)
                        ),
                        pipelined_us=fmt_us(pipeline_time(loads, computes)),
                        dram_read_passes=weight_passes,
                        reuse_mode=(
                            f"weight {weight_passes} pass(es), input {input_passes} pass(es)"
                        ),
                        note=note,
                    )
                )
    if not valid:
        raise ValueError(f"No SRAM-feasible M/K/N tile found for {stage}")
    return min(
        valid,
        key=lambda item: (
            item.pipelined_us,
            item.tiles,
            -item.tile_m,
            -(item.tile_n or 0),
            -item.tile_k,
        ),
    )


def choose_attention_tile(
    total_q,
    total_kv,
    head_dim,
    compute_us,
    load_us,
    dram_slice_bytes,
    limit_bytes,
    *,
    tile_overhead_us=0.0,
    bank_efficiency=1.0,
):
    valid = []
    for query_tile in [16, 32, 48, 64, 96, 128, 192, 256]:
        if query_tile > total_q:
            continue
        for kv_tile in [64, 128, 256, 384, 512, 768, 1024, 1536, 2048]:
            if kv_tile > total_kv:
                continue
            sram = attention_tile_sram(query_tile, kv_tile, head_dim)
            if sram > limit_bytes:
                continue

            # This is prefill-only attention: total_kv is the current sequence,
            # not a historical decode KV cache.  With Q-major causal attention,
            # each query tile scans its required K/V prefix again unless the
            # complete current-sequence K/V tensor can remain in SRAM.
            full_kv_bytes = total_kv * 2 * head_dim * ELEM_BYTES
            kv_tile_double_buffer = 2 * (2 * kv_tile * head_dim * ELEM_BYTES)
            resident_sram = sram - kv_tile_double_buffer + full_kv_bytes
            kv_resident = resident_sram <= limit_bytes
            if kv_resident:
                sram = resident_sram

            q_chunks = split_evenly(total_q, query_tile)
            required_kv_tokens = []
            completed_q = 0
            for current_q in q_chunks:
                completed_q += current_q
                required_kv_tokens.append(ceil_div(completed_q * total_kv, total_q))
            causal_scan_tokens = sum(required_kv_tokens)
            dram_read_passes = 1.0 if kv_resident else causal_scan_tokens / total_kv
            reuse_mode = "current-sequence K/V resident" if kv_resident else "causal K/V prefix rescan"

            efficiency = tile_compute_efficiency(
                query_tile,
                kv_tile,
                bank_efficiency=bank_efficiency,
                attention=True,
            )
            loads = []
            computes = []
            work_items = []
            for current_q, kv_tokens in zip(q_chunks, required_kv_tokens):
                for current_kv in split_evenly(kv_tokens, kv_tile):
                    work_items.append((current_q, current_kv))
            total_tiled_work = sum(current_q * current_kv for current_q, current_kv in work_items)
            resident_loaded_tokens = 0
            for current_q, kv_tokens in zip(q_chunks, required_kv_tokens):
                kv_offset = 0
                for current_kv in split_evenly(kv_tokens, kv_tile):
                    if kv_resident:
                        new_tokens = max(0, min(kv_offset + current_kv, kv_tokens) - resident_loaded_tokens)
                        loads.append(load_us * new_tokens / total_kv)
                        resident_loaded_tokens = max(resident_loaded_tokens, kv_offset + current_kv)
                    else:
                        loads.append(load_us * current_kv / total_kv)
                    computes.append(
                        compute_us
                        * (current_q * current_kv)
                        / total_tiled_work
                        / efficiency
                        + tile_overhead_us
                    )
                    kv_offset += current_kv
            valid.append(
                TileChoice(
                    stage="MHA causal attention",
                    tile_m=query_tile,
                    tile_k=kv_tile,
                    tiles=len(work_items),
                    sram_bytes=sram,
                    streamed_bytes=int(round(dram_slice_bytes * dram_read_passes)),
                    compute_us=fmt_us(compute_us),
                    dram_load_us=fmt_us(load_us * dram_read_passes),
                    pipelined_us=fmt_us(pipeline_time(loads, computes)),
                    dram_read_passes=dram_read_passes,
                    reuse_mode=reuse_mode,
                    note="query/KV 分块；scores/probs/on-chip softmax 状态不落 DRAM；无历史 KV cache",
                )
            )
    if not valid:
        raise ValueError("No SRAM-feasible tile found for MHA causal attention")
    return min(valid, key=lambda item: (item.pipelined_us, item.tiles, -item.tile_m, -item.tile_k))


def find_stage(table, name):
    for row in table:
        if row["stage"] == name:
            return row
    raise KeyError(name)


def validate_args(args):
    if min(
        args.batch,
        args.seq_len,
        args.tp,
        args.vocab_size,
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
    if args.sram_mib is not None and args.sram_mib <= 0:
        raise ValueError("--sram must be positive when provided")
    if not 0 < args.sram_usable_ratio <= 1:
        raise ValueError("--sram-usable-ratio must be in (0, 1]")
    if args.sram_reserve_kib < 0:
        raise ValueError("--sram-reserve-kib must be non-negative")
    if args.tile_control_overhead_us < 0:
        raise ValueError("--tile-control-overhead-us must be non-negative")
    if not 0 < args.sram_bank_efficiency <= 1:
        raise ValueError("--sram-bank-efficiency must be in (0, 1]")
    if args.batch != 1:
        raise ValueError("Prefill model currently requires batch=1")
    if args.prefill_mapping == "token" and args.seq_len % 16:
        raise ValueError("Token prefill mapping requires seq_len divisible by 16")
    if args.hidden_size % 4 or args.intermediate_size % args.tp:
        raise ValueError("Hidden must divide by 4 and intermediate must divide by TP")
    if args.vocab_size % args.tp:
        raise ValueError("vocab_size must divide evenly across TP")
    if args.num_attention_heads % args.num_kv_heads:
        raise ValueError("Q heads must be divisible by KV heads for GQA")
    if args.num_attention_heads != 64 or args.num_kv_heads != 8:
        raise ValueError("The 4x4 mapping currently expects Llama2-70B 64 Q heads and 8 KV heads")
    if args.num_attention_heads % args.tp or args.num_kv_heads % args.tp:
        raise ValueError("Q heads and KV heads must divide evenly across TP devices")
    lm_vocab_tp = args.vocab_size // args.tp
    if lm_vocab_tp % 4:
        raise ValueError("TP-local LM head vocab width must divide evenly across 4 PE rows")
    if not args.ramulator.exists() or not args.booksim.exists():
        raise FileNotFoundError("Build Ramulator2 and BookSim2 before running the simulator")


def build_prefill_model(args):
    args.work_dir.mkdir(parents=True, exist_ok=True)

    s = args.seq_len
    token_mapping = args.prefill_mapping == "token"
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
    lm_vocab_tp = args.vocab_size // args.tp
    lm_vocab_chunk = lm_vocab_tp // 4

    qkv_input_bytes = s * hidden_chunk * ELEM_BYTES
    embedding_chunk_bytes = hidden_chunk * ELEM_BYTES
    initial_ln_param_bytes = 2 * hidden_chunk * ELEM_BYTES
    mha_kv_bytes_tp = s * 2 * kv_heads_tp * args.head_dim * ELEM_BYTES

    if token_mapping:
        tokens_per_pe = s // 16
        qkv_weight_bytes = args.hidden_size * qkv_out_tp * ELEM_BYTES
        qkv_output_chunk_bytes = tokens_per_pe * qkv_out_tp * ELEM_BYTES
        qkv_q_chunk_bytes = tokens_per_pe * q_out_tp * ELEM_BYTES
        max_query_count_per_pe = tokens_per_pe * q_heads_tp
        max_causal_scores_per_pe = max(
            q_heads_tp * sum(range(pe + 1, s + 1, 16))
            for pe in range(16)
        )
        mha_q_bytes_per_pe = qkv_q_chunk_bytes
        mha_kv_slice_bytes = tokens_per_pe * 2 * kv_heads_tp * args.head_dim * ELEM_BYTES
        mha_output_bytes_per_pe = tokens_per_pe * local_attn_dim * ELEM_BYTES
        oproj_input_bytes = mha_output_bytes_per_pe
        oproj_weight_bytes = local_attn_dim * args.hidden_size * ELEM_BYTES
    else:
        tokens_per_pe = None
        qkv_weight_bytes = hidden_chunk * qkv_chunk * ELEM_BYTES
        qkv_output_chunk_bytes = s * qkv_chunk * ELEM_BYTES
        qkv_q_chunk_bytes = s * (q_out_tp // 4) * ELEM_BYTES
        even_query_count = ceil_div(s, 2)
        odd_query_count = s // 2
        max_query_count_per_pe = max(even_query_count, odd_query_count)
        even_causal_scores = even_query_count * even_query_count
        odd_causal_scores = odd_query_count * (odd_query_count + 1)
        max_causal_scores_per_pe = max(even_causal_scores, odd_causal_scores)
        mha_q_bytes_per_pe = max_query_count_per_pe * args.head_dim * ELEM_BYTES
        mha_kv_slice_bytes = mha_kv_bytes_tp // 4
        mha_output_bytes_per_pe = mha_q_bytes_per_pe
        oproj_input_bytes = s * attn_chunk * ELEM_BYTES
        oproj_weight_bytes = attn_chunk * hidden_chunk * ELEM_BYTES

    oproj_ln_param_bytes = 2 * hidden_chunk * ELEM_BYTES
    hidden_chunk_bytes = s * hidden_chunk * ELEM_BYTES

    gate_up_weight_bytes = 2 * hidden_chunk * intermediate_chunk * ELEM_BYTES
    gate_up_intermediate_bytes = s * intermediate_chunk * ELEM_BYTES
    gate_up_output_bytes = 2 * gate_up_intermediate_bytes
    down_weight_bytes = intermediate_chunk * hidden_chunk * ELEM_BYTES
    ffn_ln_param_bytes = 2 * hidden_chunk * ELEM_BYTES
    down_output_store_bytes = hidden_chunk_bytes
    lm_head_weight_bytes = hidden_chunk * lm_vocab_chunk * ELEM_BYTES
    lm_head_input_bytes = hidden_chunk_bytes
    lm_head_output_bytes = s * lm_vocab_chunk * ELEM_BYTES

    dram_results = [
        run_embedding_dram(
            "prefill_token_embedding",
            s,
            args.vocab_size,
            embedding_chunk_bytes,
            args,
            args.work_dir,
        ),
        run_dram("prefill_embedding_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("prefill_initial_ln_input", "load", hidden_chunk_bytes, args, args.work_dir),
        run_dram("prefill_initial_ln_param", "load", initial_ln_param_bytes, args, args.work_dir),
        run_dram("prefill_initial_ln_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("prefill_qkv_input", "load", qkv_input_bytes, args, args.work_dir),
        run_dram("prefill_qkv_weight", "load", qkv_weight_bytes, args, args.work_dir),
        run_dram("prefill_qkv_output", "store", qkv_output_chunk_bytes, args, args.work_dir),
        run_dram("prefill_mha_q_input", "load", qkv_q_chunk_bytes, args, args.work_dir),
        run_dram("prefill_mha_kv_slice", "load", mha_kv_slice_bytes, args, args.work_dir),
        run_dram("prefill_mha_output", "store", oproj_input_bytes, args, args.work_dir),
        run_dram("prefill_oproj_input", "load", oproj_input_bytes, args, args.work_dir),
        run_dram("prefill_oproj_weight", "load", oproj_weight_bytes, args, args.work_dir),
        run_dram("prefill_oproj_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("prefill_oproj_ln_input", "load", hidden_chunk_bytes, args, args.work_dir),
        run_dram("prefill_oproj_ln_param", "load", oproj_ln_param_bytes, args, args.work_dir),
        run_dram("prefill_oproj_ln_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("prefill_ffn_gate_up_input", "load", hidden_chunk_bytes, args, args.work_dir),
        run_dram("prefill_ffn_gate_up_weight", "load", gate_up_weight_bytes, args, args.work_dir),
        run_dram("prefill_ffn_gate_up_output", "store", gate_up_output_bytes, args, args.work_dir),
        run_dram("prefill_swiglu_input", "load", gate_up_output_bytes, args, args.work_dir),
        run_dram("prefill_swiglu_output", "store", gate_up_intermediate_bytes, args, args.work_dir),
        run_dram("prefill_ffn_down_input", "load", gate_up_intermediate_bytes, args, args.work_dir),
        run_dram("prefill_ffn_down_weight", "load", down_weight_bytes, args, args.work_dir),
        run_dram("prefill_ffn_down_output", "store", down_output_store_bytes, args, args.work_dir),
        run_dram("prefill_ffn_ln_input", "load", hidden_chunk_bytes, args, args.work_dir),
        run_dram("prefill_ffn_ln_param", "load", ffn_ln_param_bytes, args, args.work_dir),
        run_dram("prefill_ffn_ln_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("prefill_lm_head_input", "load", lm_head_input_bytes, args, args.work_dir),
        run_dram("prefill_lm_head_weight", "load", lm_head_weight_bytes, args, args.work_dir),
        run_dram("prefill_lm_head_output", "store", lm_head_output_bytes, args, args.work_dir),
    ]
    if token_mapping:
        dram_results.extend(
            [
                run_dram(
                    "prefill_mha_kv_full",
                    "load",
                    mha_kv_bytes_tp,
                    args,
                    args.work_dir,
                ),
                run_dram(
                    "prefill_mha_kv_remote",
                    "store",
                    mha_kv_bytes_tp - mha_kv_slice_bytes,
                    args,
                    args.work_dir,
                ),
            ]
        )
    dram = {(item.label, item.operation): item for item in dram_results}

    def boundary_row(producer, store_label, consumer, load_labels):
        store = dram[(store_label, "store")]
        loads = [dram[(label, "load")] for label in load_labels]
        load_bytes = sum(item.bytes for item in loads)
        if store.bytes != load_bytes:
            raise RuntimeError(
                f"{producer} -> {consumer}: stored {store.bytes} bytes but reloads {load_bytes} bytes"
            )
        return {
            "producer": producer,
            "output_mib": mib(store.bytes),
            "store_us": format_us(store.latency_ns),
            "consumer": consumer,
            "reload_us": format_us(sum(item.latency_ns for item in loads)),
        }

    dram_boundaries = [
        boundary_row("Token embedding", "prefill_embedding_output", "Initial LayerNorm", ["prefill_initial_ln_input"]),
        boundary_row("Initial LayerNorm", "prefill_initial_ln_output", "QKV", ["prefill_qkv_input"]),
        boundary_row(
            "QKV",
            "prefill_qkv_output",
            "MHA",
            ["prefill_mha_q_input", "prefill_mha_kv_slice"],
        ),
        boundary_row("MHA", "prefill_mha_output", "Output Projection", ["prefill_oproj_input"]),
        boundary_row("Output Projection", "prefill_oproj_output", "Post-attention LayerNorm", ["prefill_oproj_ln_input"]),
        boundary_row("Post-attention LayerNorm", "prefill_oproj_ln_output", "FFN Gate/Up", ["prefill_ffn_gate_up_input"]),
        boundary_row("FFN Gate/Up", "prefill_ffn_gate_up_output", "SwiGLU", ["prefill_swiglu_input"]),
        boundary_row("SwiGLU", "prefill_swiglu_output", "FFN Down", ["prefill_ffn_down_input"]),
        boundary_row("FFN Down", "prefill_ffn_down_output", "FFN output LayerNorm", ["prefill_ffn_ln_input"]),
        boundary_row("FFN output LayerNorm", "prefill_ffn_ln_output", "LM Head", ["prefill_lm_head_input"]),
    ]
    lm_head_store = dram[("prefill_lm_head_output", "store")]
    dram_boundaries.append(
        {
            "producer": "LM Head",
            "output_mib": mib(lm_head_store.bytes),
            "store_us": format_us(lm_head_store.latency_ns),
            "consumer": "Final logits",
            "reload_us": 0.0,
        }
    )

    initial_ln_stats = run_booksim_stage(
        "prefill_initial_layernorm_stats",
        [4, 8, 12],
        [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15],
        s * 2 * 4,
        args,
        args.work_dir,
    )
    initial_ln_bcast = run_booksim_stage(
        "prefill_initial_layernorm_broadcast",
        [0],
        "col_bcast({4,0})",
        s * 2 * 4,
        args,
        args.work_dir,
        batch_size=3,
    )
    if token_mapping:
        transpose_packet_bytes = tokens_per_pe * hidden_chunk * ELEM_BYTES
        qkv_input_comm = measure_feature_to_token_transpose(
            "prefill_qkv_feature_to_token",
            transpose_packet_bytes,
            args,
            args.work_dir,
        )
        qkv_output_comm = []
        mha_q_comm = []
        mha_kv_comm = measure_token_kv_allgather(
            "prefill_mha_token_kv_allgather",
            mha_kv_slice_bytes,
            args,
            args.work_dir,
        )
        mha_output_comm = []
        oproj_input_comm = []
        oproj_output_comm = measure_token_to_feature_transpose(
            "prefill_oproj_token_to_feature",
            transpose_packet_bytes,
            args,
            args.work_dir,
        )
    else:
        qkv_input_comm = [
            measure_row_broadcast(
                "prefill_qkv_input_row_broadcast",
                qkv_input_bytes,
                args,
                args.work_dir,
            )
        ]
        qkv_output_comm = [
            measure_column_reduce(
                "prefill_qkv_column_reduce",
                s * qkv_chunk * ELEM_BYTES,
                args,
                args.work_dir,
            )
        ]
        mha_q_comm = measure_q_scatter(
            "prefill_mha_q_scatter",
            mha_q_bytes_per_pe,
            args,
            args.work_dir,
        )
        mha_kv_comm = measure_kv_allgather_broadcast(
            "prefill_mha_kv_distribution",
            mha_kv_slice_bytes,
            mha_kv_bytes_tp,
            args,
            args.work_dir,
        )
        mha_output_comm = [
            measure_all_to_left_edge(
                "prefill_mha_output_to_oproj",
                mha_output_bytes_per_pe,
                args,
                args.work_dir,
            )
        ]
        oproj_input_comm = [
            measure_row_broadcast(
                "prefill_oproj_input_row_broadcast",
                s * attn_chunk * ELEM_BYTES,
                args,
                args.work_dir,
            )
        ]
        oproj_output_comm = [
            measure_column_reduce(
                "prefill_oproj_output_reduce",
                hidden_chunk_bytes,
                args,
                args.work_dir,
            )
        ]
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
    ffn_ln_stats = run_booksim_stage(
        "prefill_ffn_layernorm_stats",
        [1, 2, 3],
        [0, 0, 0, 0] + list(range(4, 16)),
        s * 2 * 4,
        args,
        args.work_dir,
    )
    ffn_ln_bcast = run_booksim_stage(
        "prefill_ffn_layernorm_broadcast",
        [0],
        "row_bcast(4)",
        s * 2 * 4,
        args,
        args.work_dir,
        batch_size=3,
    )
    lm_head_input_bcast = measure_column_broadcast(
        "prefill_lm_head_input_column_broadcast",
        lm_head_input_bytes,
        args,
        args.work_dir,
    )
    lm_head_row_reduce = run_booksim_stage(
        "prefill_lm_head_horizontal_reduce",
        [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15],
        [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12],
        lm_head_output_bytes,
        args,
        args.work_dir,
    )

    comm = {
        "initial_ln": [initial_ln_stats, initial_ln_bcast],
        "qkv": qkv_input_comm + qkv_output_comm,
        "mha": mha_q_comm + mha_kv_comm + mha_output_comm,
        "oproj": oproj_input_comm + oproj_output_comm,
        "oproj_ln": [ln_stats, ln_bcast],
        "ffn": [ln_col_bcast, gate_reduce, down_input_bcast, down_reduce],
        "ffn_ln": [ffn_ln_stats, ffn_ln_bcast],
        "lm_head": [lm_head_input_bcast, lm_head_row_reduce],
    }

    compute_capacity = args.macs_per_pe * args.compute_frequency_ghz * 1e9 * args.compute_utilization
    to_us = lambda ops: ops / compute_capacity * 1e6
    dram_us = lambda label, operation: format_us(dram[(label, operation)].latency_ns)

    embedding_dram = dram[("prefill_token_embedding", "embedding")]
    embedding_load_us = format_us(embedding_dram.latency_ns)
    embedding_store_us = dram_us("prefill_embedding_output", "store")
    embedding_conservative_us = embedding_load_us + embedding_store_us
    embedding_overlap_us = embedding_conservative_us

    initial_ln_compute_us = to_us(s * hidden_chunk * args.layernorm_ops_per_element)
    initial_ln_comm_us = format_us(sum_latency(comm["initial_ln"]))
    initial_ln_input_us = dram_us("prefill_initial_ln_input", "load")
    initial_ln_param_us = dram_us("prefill_initial_ln_param", "load")
    initial_ln_store_us = dram_us("prefill_initial_ln_output", "store")
    initial_ln_load_us = initial_ln_input_us + initial_ln_param_us
    initial_ln_conservative_us = initial_ln_load_us + initial_ln_comm_us + initial_ln_compute_us + initial_ln_store_us
    initial_ln_overlap_us = initial_ln_input_us + max(initial_ln_param_us, initial_ln_comm_us) + initial_ln_compute_us + initial_ln_store_us

    qkv_compute_us = to_us(s * hidden_chunk * qkv_chunk)
    qkv_comm_us = format_us(sum_latency(comm["qkv"]))
    qkv_input_us = dram_us("prefill_qkv_input", "load")
    qkv_weight_us = dram_us("prefill_qkv_weight", "load")
    qkv_store_us = dram_us("prefill_qkv_output", "store")
    qkv_load_us = qkv_input_us + qkv_weight_us
    qkv_conservative_us = qkv_load_us + qkv_comm_us + qkv_compute_us + qkv_store_us
    qkv_overlap_us = qkv_input_us + max(qkv_weight_us, qkv_comm_us, qkv_compute_us) + qkv_store_us

    causal_scores = s * (s + 1) // 2
    qk_macs = max_causal_scores_per_pe * args.head_dim
    av_macs = qk_macs
    softmax_ops = max_causal_scores_per_pe * args.softmax_ops_per_score
    mha_compute_us = to_us(qk_macs + av_macs + softmax_ops)
    mha_comm_us = format_us(sum_latency(comm["mha"]))
    mha_q_load_us = dram_us("prefill_mha_q_input", "load")
    mha_kv_boundary_load_us = dram_us("prefill_mha_kv_slice", "load")
    mha_kv_load_us = (
        dram_us("prefill_mha_kv_full", "load")
        if token_mapping
        else mha_kv_boundary_load_us
    )
    mha_kv_remote_store_us = (
        dram_us("prefill_mha_kv_remote", "store") if token_mapping else 0.0
    )
    mha_load_us = mha_q_load_us + mha_kv_boundary_load_us
    mha_store_us = dram_us("prefill_mha_output", "store")
    mha_conservative_us = mha_load_us + mha_comm_us + mha_compute_us + mha_store_us
    if token_mapping:
        mha_overlap_us = (
            mha_q_load_us
            + mha_kv_boundary_load_us
            + mha_comm_us
            + mha_kv_remote_store_us
            + mha_compute_us
            + mha_store_us
        )
    else:
        mha_overlap_us = (
            mha_q_load_us
            + max(mha_kv_load_us, mha_comm_us, mha_compute_us)
            + mha_store_us
        )

    oproj_compute_us = to_us(s * attn_chunk * hidden_chunk)
    ln_compute_us = to_us(s * hidden_chunk * args.layernorm_ops_per_element)
    oproj_comm_us = format_us(sum_latency(comm["oproj"]))
    oproj_input_us = dram_us("prefill_oproj_input", "load")
    oproj_weight_us = dram_us("prefill_oproj_weight", "load")
    oproj_store_us = dram_us("prefill_oproj_output", "store")
    oproj_load_us = oproj_input_us + oproj_weight_us
    oproj_conservative_us = oproj_load_us + oproj_comm_us + oproj_compute_us + oproj_store_us
    oproj_overlap_us = oproj_input_us + max(oproj_weight_us, oproj_comm_us, oproj_compute_us) + oproj_store_us

    oproj_ln_stats_comm_us = format_us(sum_latency([ln_stats, ln_bcast]))
    oproj_ln_output_bcast_us = format_us(ln_col_bcast.latency_ns)
    oproj_ln_comm_us = oproj_ln_stats_comm_us
    oproj_ln_input_us = dram_us("prefill_oproj_ln_input", "load")
    oproj_ln_param_us = dram_us("prefill_oproj_ln_param", "load")
    oproj_ln_store_us = dram_us("prefill_oproj_ln_output", "store")
    oproj_ln_load_us = oproj_ln_input_us + oproj_ln_param_us
    oproj_ln_conservative_us = oproj_ln_load_us + oproj_ln_comm_us + ln_compute_us + oproj_ln_store_us
    oproj_ln_overlap_us = oproj_ln_input_us + max(oproj_ln_param_us, oproj_ln_stats_comm_us) + ln_compute_us + oproj_ln_store_us

    gate_up_compute_us = to_us(2 * s * hidden_chunk * intermediate_chunk)
    swiglu_compute_us = to_us(s * intermediate_chunk * args.swiglu_ops_per_element)
    down_compute_us = to_us(s * intermediate_chunk * hidden_chunk)
    ffn_compute_us = gate_up_compute_us + swiglu_compute_us + down_compute_us
    gate_comm_us = format_us(sum_latency([ln_col_bcast, gate_reduce]))
    down_comm_us = format_us(sum_latency([down_input_bcast, down_reduce]))
    gate_input_us = dram_us("prefill_ffn_gate_up_input", "load")
    gate_weight_us = dram_us("prefill_ffn_gate_up_weight", "load")
    gate_store_us = dram_us("prefill_ffn_gate_up_output", "store")
    gate_conservative_us = gate_input_us + gate_weight_us + gate_comm_us + gate_up_compute_us + gate_store_us
    gate_overlap_us = gate_input_us + max(gate_weight_us, gate_comm_us, gate_up_compute_us) + gate_store_us
    swiglu_input_us = dram_us("prefill_swiglu_input", "load")
    swiglu_store_us = dram_us("prefill_swiglu_output", "store")
    swiglu_conservative_us = swiglu_input_us + swiglu_compute_us + swiglu_store_us
    swiglu_overlap_us = swiglu_conservative_us
    down_input_us = dram_us("prefill_ffn_down_input", "load")
    down_weight_us = dram_us("prefill_ffn_down_weight", "load")
    down_store_us = dram_us("prefill_ffn_down_output", "store")
    down_conservative_us = down_input_us + down_weight_us + down_comm_us + down_compute_us + down_store_us
    down_overlap_us = down_input_us + max(down_weight_us, down_comm_us, down_compute_us) + down_store_us
    ffn_conservative_us = gate_conservative_us + swiglu_conservative_us + down_conservative_us
    ffn_overlap_us = gate_overlap_us + swiglu_overlap_us + down_overlap_us

    ffn_ln_compute_us = ln_compute_us
    ffn_ln_comm_us = format_us(sum_latency(comm["ffn_ln"]))
    ffn_ln_input_us = dram_us("prefill_ffn_ln_input", "load")
    ffn_ln_param_us = dram_us("prefill_ffn_ln_param", "load")
    ffn_ln_store_us = dram_us("prefill_ffn_ln_output", "store")
    ffn_ln_load_us = ffn_ln_input_us + ffn_ln_param_us
    ffn_ln_conservative_us = ffn_ln_load_us + ffn_ln_comm_us + ffn_ln_compute_us + ffn_ln_store_us
    ffn_ln_overlap_us = ffn_ln_input_us + max(ffn_ln_param_us, ffn_ln_comm_us) + ffn_ln_compute_us + ffn_ln_store_us

    lm_head_compute_us = to_us(s * hidden_chunk * lm_vocab_chunk)
    lm_head_comm_us = format_us(sum_latency(comm["lm_head"]))
    lm_head_input_us = dram_us("prefill_lm_head_input", "load")
    lm_head_weight_us = dram_us("prefill_lm_head_weight", "load")
    lm_head_store_us = dram_us("prefill_lm_head_output", "store")
    lm_head_load_us = lm_head_input_us + lm_head_weight_us
    lm_head_conservative_us = lm_head_load_us + lm_head_comm_us + lm_head_compute_us + lm_head_store_us
    lm_head_overlap_us = lm_head_input_us + max(lm_head_weight_us, lm_head_comm_us, lm_head_compute_us) + lm_head_store_us

    mha_oproj_ln_conservative_us = mha_conservative_us + oproj_conservative_us + oproj_ln_conservative_us
    mha_oproj_ln_overlap_us = mha_overlap_us + oproj_overlap_us + oproj_ln_overlap_us

    if token_mapping:
        qkv_per_pe = f"[{tokens_per_pe},{args.hidden_size}]x[{args.hidden_size},{qkv_out_tp}]"
        mha_per_pe = (
            f"{q_heads_tp} Q heads x {tokens_per_pe} interleaved tokens; "
            f"K/V all-gathered once"
        )
        oproj_per_pe = (
            f"[{tokens_per_pe},{local_attn_dim}]x[{local_attn_dim},{args.hidden_size}]"
        )
    else:
        qkv_per_pe = f"[{s},{hidden_chunk}]x[{hidden_chunk},{qkv_chunk}]"
        mha_per_pe = f"1 Q head x interleaved query shard <= {max_query_count_per_pe} tokens"
        oproj_per_pe = f"[{s},{attn_chunk}]x[{attn_chunk},{hidden_chunk}]"

    rows = [
        {
            "stage": "Token embedding",
            "matrix": f"token_ids[{s}] gather embedding[{args.vocab_size},{args.hidden_size}]",
            "per_pe": f"first-column PE local shard [{args.vocab_size},{hidden_chunk}], output [{s},{hidden_chunk}]",
            "compute_us": 0.0,
            "communication_us": 0.0,
            "dram_load_us": embedding_load_us,
            "dram_store_us": embedding_store_us,
            "e2e_conservative_us": embedding_conservative_us,
            "e2e_overlap_us": embedding_overlap_us,
        },
        {
            "stage": "Initial LayerNorm",
            "matrix": f"hidden[{s},{args.hidden_size}] first-column chunks",
            "per_pe": f"[{s},{hidden_chunk}] on first-column PE",
            "compute_us": initial_ln_compute_us,
            "communication_us": initial_ln_comm_us,
            "dram_load_us": initial_ln_load_us,
            "dram_store_us": initial_ln_store_us,
            "e2e_conservative_us": initial_ln_conservative_us,
            "e2e_overlap_us": initial_ln_overlap_us,
        },
        {
            "stage": "QKV generation",
            "matrix": f"[{s},{args.hidden_size}]x[{args.hidden_size},{qkv_out_tp}]",
            "per_pe": qkv_per_pe,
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
            "per_pe": mha_per_pe,
            "compute_us": mha_compute_us,
            "communication_us": mha_comm_us,
            "dram_load_us": mha_load_us,
            "dram_store_us": mha_store_us,
            "e2e_conservative_us": mha_conservative_us,
            "e2e_overlap_us": mha_overlap_us,
        },
        {
            "stage": "Output projection",
            "matrix": f"[{s},{local_attn_dim}]x[{local_attn_dim},{args.hidden_size}]",
            "per_pe": oproj_per_pe,
            "compute_us": oproj_compute_us,
            "communication_us": oproj_comm_us,
            "dram_load_us": oproj_load_us,
            "dram_store_us": oproj_store_us,
            "e2e_conservative_us": oproj_conservative_us,
            "e2e_overlap_us": oproj_overlap_us,
        },
        {
            "stage": "Post-attention LayerNorm",
            "matrix": f"hidden[{s},{args.hidden_size}] first-row chunks",
            "per_pe": f"[{s},{hidden_chunk}] on first-row PE",
            "compute_us": ln_compute_us,
            "communication_us": oproj_ln_comm_us,
            "dram_load_us": oproj_ln_load_us,
            "dram_store_us": oproj_ln_store_us,
            "e2e_conservative_us": oproj_ln_conservative_us,
            "e2e_overlap_us": oproj_ln_overlap_us,
        },
        {
            "stage": "FFN gate/up projection",
            "matrix": f"2 x [{s},{args.hidden_size}]x[{args.hidden_size},{local_intermediate}]",
            "per_pe": f"2 x [{s},{hidden_chunk}]x[{hidden_chunk},{intermediate_chunk}]",
            "compute_us": gate_up_compute_us,
            "communication_us": gate_comm_us,
            "dram_load_us": gate_input_us + gate_weight_us,
            "dram_store_us": gate_store_us,
            "e2e_conservative_us": gate_conservative_us,
            "e2e_overlap_us": gate_overlap_us,
        },
        {
            "stage": "SwiGLU",
            "matrix": f"2 x [{s},{local_intermediate}] -> [{s},{local_intermediate}]",
            "per_pe": f"2 x [{s},{intermediate_chunk}] -> [{s},{intermediate_chunk}]",
            "compute_us": swiglu_compute_us,
            "communication_us": 0.0,
            "dram_load_us": swiglu_input_us,
            "dram_store_us": swiglu_store_us,
            "e2e_conservative_us": swiglu_conservative_us,
            "e2e_overlap_us": swiglu_overlap_us,
        },
        {
            "stage": "FFN down projection",
            "matrix": f"[{s},{local_intermediate}]x[{local_intermediate},{args.hidden_size}]",
            "per_pe": f"[{s},{intermediate_chunk}]x[{intermediate_chunk},{hidden_chunk}]",
            "compute_us": down_compute_us,
            "communication_us": down_comm_us,
            "dram_load_us": down_input_us + down_weight_us,
            "dram_store_us": down_store_us,
            "e2e_conservative_us": down_conservative_us,
            "e2e_overlap_us": down_overlap_us,
        },
        {
            "stage": "FFN output LayerNorm",
            "matrix": f"hidden[{s},{args.hidden_size}] first-row chunks",
            "per_pe": f"[{s},{hidden_chunk}] on first-row PE",
            "compute_us": ffn_ln_compute_us,
            "communication_us": ffn_ln_comm_us,
            "dram_load_us": ffn_ln_load_us,
            "dram_store_us": ffn_ln_store_us,
            "e2e_conservative_us": ffn_ln_conservative_us,
            "e2e_overlap_us": ffn_ln_overlap_us,
        },
        {
            "stage": "LM head",
            "matrix": f"[{s},{args.hidden_size}]x[{args.hidden_size},{lm_vocab_tp}]",
            "per_pe": f"[{s},{hidden_chunk}]x[{hidden_chunk},{lm_vocab_chunk}]",
            "compute_us": lm_head_compute_us,
            "communication_us": lm_head_comm_us,
            "dram_load_us": lm_head_load_us,
            "dram_store_us": lm_head_store_us,
            "e2e_conservative_us": lm_head_conservative_us,
            "e2e_overlap_us": lm_head_overlap_us,
        },
    ]

    dimensions = {
        "prefill_mapping": args.prefill_mapping,
        "batch": args.batch,
        "seq_len": s,
        "vocab_size": args.vocab_size,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "tp": args.tp,
        "q_heads": args.num_attention_heads,
        "kv_heads": args.num_kv_heads,
        "q_heads_tp": q_heads_tp,
        "kv_heads_tp": kv_heads_tp,
        "gqa_group_size": gqa_group_size,
        "pes_per_q_head": pes_per_q_head,
        "q_heads_per_pe": q_heads_tp if token_mapping else 1,
        "tokens_per_pe": tokens_per_pe,
        "query_tokens_per_pe_max": max_query_count_per_pe,
        "head_dim": args.head_dim,
        "qkv_tp_out": qkv_out_tp,
        "local_attention_dim": local_attn_dim,
        "local_intermediate": local_intermediate,
        "lm_vocab_tp": lm_vocab_tp,
        "lm_vocab_chunk": lm_vocab_chunk,
    }
    summary = {
        "embedding_conservative_us": embedding_conservative_us,
        "embedding_overlap_us": embedding_overlap_us,
        "embedding_dram_load_us": embedding_load_us,
        "embedding_dram_store_us": embedding_store_us,
        "embedding_bytes_per_first_column_pe": embedding_dram.bytes,
        "embedding_requests_per_first_column_pe": embedding_dram.requests,
        "embedding_row_hits": embedding_dram.row_hits,
        "embedding_row_misses": embedding_dram.row_misses,
        "embedding_row_conflicts": embedding_dram.row_conflicts,
        "initial_ln_conservative_us": initial_ln_conservative_us,
        "initial_ln_overlap_us": initial_ln_overlap_us,
        "qkv_conservative_us": qkv_conservative_us,
        "qkv_overlap_us": qkv_overlap_us,
        "mha_conservative_us": mha_conservative_us,
        "mha_overlap_us": mha_overlap_us,
        "oproj_conservative_us": oproj_conservative_us,
        "oproj_overlap_us": oproj_overlap_us,
        "oproj_ln_conservative_us": oproj_ln_conservative_us,
        "oproj_ln_overlap_us": oproj_ln_overlap_us,
        "mha_oproj_ln_conservative_us": mha_oproj_ln_conservative_us,
        "mha_oproj_ln_overlap_us": mha_oproj_ln_overlap_us,
        "ffn_conservative_us": ffn_conservative_us,
        "ffn_overlap_us": ffn_overlap_us,
        "ffn_ln_conservative_us": ffn_ln_conservative_us,
        "ffn_ln_overlap_us": ffn_ln_overlap_us,
        "lm_head_conservative_us": lm_head_conservative_us,
        "lm_head_overlap_us": lm_head_overlap_us,
        "e2e_conservative_us": (
            embedding_conservative_us
            + initial_ln_conservative_us
            + qkv_conservative_us
            + mha_oproj_ln_conservative_us
            + ffn_conservative_us
            + ffn_ln_conservative_us
            + lm_head_conservative_us
        ),
        "e2e_overlap_us": (
            embedding_overlap_us
            + initial_ln_overlap_us
            + qkv_overlap_us
            + mha_oproj_ln_overlap_us
            + ffn_overlap_us
            + ffn_ln_overlap_us
            + lm_head_overlap_us
        ),
        "initial_layernorm_compute_us": initial_ln_compute_us,
        "initial_layernorm_comm_us": initial_ln_comm_us,
        "initial_layernorm_input_load_us": initial_ln_input_us,
        "initial_layernorm_param_load_us": initial_ln_param_us,
        "initial_layernorm_output_store_us": initial_ln_store_us,
        "qkv_compute_us": qkv_compute_us,
        "qkv_input_load_us": qkv_input_us,
        "qkv_weight_load_us": qkv_weight_us,
        "qkv_output_store_us": qkv_store_us,
        "qkv_input_bcast_us": format_us(sum_latency(qkv_input_comm)),
        "qkv_col_reduce_us": format_us(sum_latency(qkv_output_comm)),
        "qkv_comm_us": qkv_comm_us,
        "mha_compute_us": mha_compute_us,
        "mha_q_input_load_us": mha_q_load_us,
        "mha_kv_input_load_us": mha_kv_load_us,
        "mha_kv_boundary_load_us": mha_kv_boundary_load_us,
        "mha_kv_remote_store_us": mha_kv_remote_store_us,
        "mha_output_store_us": mha_store_us,
        "mha_comm_us": mha_comm_us,
        "oproj_compute_us": oproj_compute_us,
        "oproj_input_load_us": oproj_input_us,
        "oproj_weight_load_us": oproj_weight_us,
        "oproj_output_store_us": oproj_store_us,
        "oproj_input_bcast_us": format_us(sum_latency(oproj_input_comm)),
        "oproj_reduce_us": format_us(sum_latency(oproj_output_comm)),
        "oproj_comm_us": oproj_comm_us,
        "layernorm_compute_us": ln_compute_us,
        "post_attention_layernorm_comm_us": oproj_ln_comm_us,
        "post_attention_layernorm_stats_comm_us": oproj_ln_stats_comm_us,
        "post_attention_layernorm_output_bcast_us": oproj_ln_output_bcast_us,
        "post_attention_layernorm_input_load_us": oproj_ln_input_us,
        "post_attention_layernorm_param_load_us": oproj_ln_param_us,
        "post_attention_layernorm_output_store_us": oproj_ln_store_us,
        "ffn_compute_us": ffn_compute_us,
        "ffn_gate_compute_us": gate_up_compute_us,
        "ffn_gate_input_load_us": gate_input_us,
        "ffn_gate_weight_load_us": gate_weight_us,
        "ffn_gate_output_store_us": gate_store_us,
        "ffn_gate_input_bcast_us": format_us(ln_col_bcast.latency_ns),
        "ffn_gate_reduce_us": format_us(gate_reduce.latency_ns),
        "ffn_down_input_bcast_us": format_us(down_input_bcast.latency_ns),
        "ffn_down_reduce_us": format_us(down_reduce.latency_ns),
        "swiglu_compute_us": swiglu_compute_us,
        "swiglu_input_load_us": swiglu_input_us,
        "swiglu_output_store_us": swiglu_store_us,
        "ffn_down_compute_us": down_compute_us,
        "ffn_down_input_load_us": down_input_us,
        "ffn_down_weight_load_us": down_weight_us,
        "ffn_down_output_store_us": down_store_us,
        "ffn_layernorm_compute_us": ffn_ln_compute_us,
        "ffn_layernorm_comm_us": ffn_ln_comm_us,
        "ffn_layernorm_input_load_us": ffn_ln_input_us,
        "ffn_layernorm_param_load_us": ffn_ln_param_us,
        "ffn_layernorm_output_store_us": ffn_ln_store_us,
        "lm_head_compute_us": lm_head_compute_us,
        "lm_head_input_load_us": lm_head_input_us,
        "lm_head_input_bcast_us": format_us(lm_head_input_bcast.latency_ns),
        "lm_head_row_reduce_us": format_us(lm_head_row_reduce.latency_ns),
        "lm_head_comm_us": lm_head_comm_us,
        "lm_head_weight_load_us": lm_head_weight_us,
        "lm_head_output_store_us": lm_head_store_us,
        "mha_causal_scores_per_head": causal_scores,
        "mha_causal_scores_per_pe_max": max_causal_scores_per_pe,
        "mha_q_scatter_us": format_us(sum_latency(mha_q_comm)),
        "mha_q_scatter_bytes": mha_q_bytes_per_pe,
        "mha_kv_broadcast_us": format_us(sum_latency(mha_kv_comm)),
        "mha_kv_broadcast_bytes": mha_kv_bytes_tp,
        "mha_kv_slice_bytes": mha_kv_slice_bytes,
        "mha_kv_row_allgather_us": format_us(sum_latency(mha_kv_comm[:2])),
        "mha_kv_column_broadcast_us": format_us(sum_latency(mha_kv_comm[2:])),
        "mha_output_gather_us": format_us(sum_latency(mha_output_comm)),
        "mha_output_gather_bytes": mha_output_bytes_per_pe,
    }
    dram_dict = {(item.label, item.operation): item for item in dram_results}
    return {
        "dimensions": dimensions,
        "table": rows,
        "dram": dram_dict,
        "dram_boundaries": dram_boundaries,
        "summary": summary,
        "prefill_mapping": args.prefill_mapping,
        "model_name": getattr(args, "model_name", args.model_config.stem),
    }


def evaluate_sram(prefill, args):
    sram_mib = args.sram_mib
    physical_limit_bytes = int(sram_mib * 1024 * 1024)
    reserve_bytes = int(args.sram_reserve_kib * 1024)
    limit_bytes = int(physical_limit_bytes * args.sram_usable_ratio) - reserve_bytes
    if limit_bytes <= 0:
        raise ValueError("Effective usable SRAM is not positive; lower reserve or increase --sram")
    dim = prefill["dimensions"]
    summary = prefill["summary"]
    table = prefill["table"]
    dram = prefill["dram"]
    token_mapping = prefill["prefill_mapping"] == "token"

    qkv_out_chunk = dim["qkv_tp_out"] // 4
    hidden_chunk = dim["hidden_size"] // 4
    attn_chunk = dim["local_attention_dim"] // 4
    intermediate_chunk = dim["local_intermediate"] // 4
    lm_vocab_chunk = dim["lm_vocab_chunk"]

    qkv_load_us = summary["qkv_weight_load_us"]
    if token_mapping:
        qkv_choice = choose_gemm_tile(
            "QKV fused projection",
            dim["tokens_per_pe"],
            dim["hidden_size"],
            dim["qkv_tp_out"],
            dram[("prefill_qkv_weight", "load")].bytes,
            summary["qkv_compute_us"],
            qkv_load_us,
            limit_bytes,
            "feature-to-token transpose; each PE computes complete TP-local Q/K/V columns",
            tile_overhead_us=args.tile_control_overhead_us,
            bank_efficiency=args.sram_bank_efficiency,
            keep_full_weight=True,
        )
    else:
        qkv_choice = choose_gemm_tile(
            "QKV fused projection",
            dim["seq_len"],
            hidden_chunk,
            qkv_out_chunk,
            dram[("prefill_qkv_weight", "load")].bytes,
            summary["qkv_compute_us"],
            qkv_load_us,
            limit_bytes,
            "LN output from first column，weight tile resident/stream，Q/K/V output staging",
            tile_overhead_us=args.tile_control_overhead_us,
            bank_efficiency=args.sram_bank_efficiency,
            keep_full_weight=True,
        )

    attention_choice = choose_attention_tile(
        dim["query_tokens_per_pe_max"],
        dim["seq_len"],
        dim["head_dim"],
        summary["mha_compute_us"],
        summary["mha_kv_input_load_us"],
        dram[("prefill_mha_kv_full" if token_mapping else "prefill_mha_kv_slice", "load")].bytes,
        limit_bytes,
        tile_overhead_us=args.tile_control_overhead_us,
        bank_efficiency=args.sram_bank_efficiency,
    )

    oproj_load_us = summary["oproj_weight_load_us"]
    if token_mapping:
        oproj_choice = choose_gemm_mkn_tile(
            "Output projection",
            dim["tokens_per_pe"],
            dim["local_attention_dim"],
            dim["hidden_size"],
            dram[("prefill_oproj_weight", "load")].bytes,
            dram[("prefill_oproj_input", "load")].bytes,
            summary["oproj_compute_us"],
            oproj_load_us,
            summary["oproj_input_load_us"],
            limit_bytes,
            "token-local projection; output is transposed back to four feature shards",
            tile_overhead_us=args.tile_control_overhead_us,
            bank_efficiency=args.sram_bank_efficiency,
        )
    else:
        oproj_choice = choose_gemm_tile(
            "Output projection",
            dim["seq_len"],
            attn_chunk,
            hidden_chunk,
            dram[("prefill_oproj_weight", "load")].bytes,
            summary["oproj_compute_us"],
            oproj_load_us,
            limit_bytes,
            "output projection weight resident，attention output 按 token tile 流入",
            tile_overhead_us=args.tile_control_overhead_us,
            bank_efficiency=args.sram_bank_efficiency,
            keep_full_weight=True,
        )

    ffn_weighted_ops = (
        2 * hidden_chunk * intermediate_chunk
        + intermediate_chunk * 8
        + intermediate_chunk * hidden_chunk
    )
    gate_up_compute_us = summary["ffn_compute_us"] * (
        (2 * hidden_chunk * intermediate_chunk) / ffn_weighted_ops
    )
    swiglu_compute_us = summary["ffn_compute_us"] * ((intermediate_chunk * 8) / ffn_weighted_ops)
    down_compute_us = summary["ffn_compute_us"] - gate_up_compute_us - swiglu_compute_us

    gate_choice = choose_gemm_tile(
        "FFN gate/up projection",
        dim["seq_len"],
        hidden_chunk,
        intermediate_chunk,
        dram[("prefill_ffn_gate_up_weight", "load")].bytes,
        gate_up_compute_us,
        dram[("prefill_ffn_gate_up_weight", "load")].latency_ns / 1000.0,
        limit_bytes,
        "gate/up 两套权重按 K tile 双缓冲，SwiGLU input/output tile staged",
        tile_overhead_us=args.tile_control_overhead_us,
        bank_efficiency=args.sram_bank_efficiency,
        projections=2,
    )

    down_choice = choose_gemm_tile(
        "FFN down projection",
        dim["seq_len"],
        intermediate_chunk,
        hidden_chunk,
        dram[("prefill_ffn_down_weight", "load")].bytes,
        down_compute_us,
        dram[("prefill_ffn_down_weight", "load")].latency_ns / 1000.0,
        limit_bytes,
        "down weight 按 K tile 双缓冲，输出 tile staged",
        tile_overhead_us=args.tile_control_overhead_us,
        bank_efficiency=args.sram_bank_efficiency,
    )
    lm_head_choice = choose_gemm_tile(
        "LM head",
        dim["seq_len"],
        hidden_chunk,
        lm_vocab_chunk,
        dram[("prefill_lm_head_weight", "load")].bytes,
        summary["lm_head_compute_us"],
        summary["lm_head_weight_load_us"],
        limit_bytes,
        "final norm first-row chunks column-broadcast like FFN gate/up; TP-local vocab weight tile resident/stream",
        tile_overhead_us=args.tile_control_overhead_us,
        bank_efficiency=args.sram_bank_efficiency,
        keep_full_weight=True,
    )

    embedding_sram_us = summary["embedding_overlap_us"]
    initial_ln_sram_us = summary["initial_ln_overlap_us"]
    gate_comm_us = summary["ffn_gate_input_bcast_us"] + summary["ffn_gate_reduce_us"]
    down_comm_us = summary["ffn_down_input_bcast_us"] + summary["ffn_down_reduce_us"]
    qkv_sram_us = (
        summary["qkv_input_load_us"]
        + max(
            find_stage(table, "QKV generation")["communication_us"],
            qkv_choice.pipelined_us,
        )
        + summary["qkv_output_store_us"]
    )
    mha_fixed_comm_us = summary["mha_q_scatter_us"] + summary["mha_output_gather_us"]
    if token_mapping:
        # K/V is all-gathered once, persisted in each PE's local 3D DRAM,
        # then capacity-induced prefix rescans are local rather than NoC traffic.
        mha_capacity_comm_us = mha_fixed_comm_us + summary["mha_kv_broadcast_us"]
        mha_sram_us = (
            summary["mha_q_input_load_us"]
            + summary["mha_kv_boundary_load_us"]
            + mha_capacity_comm_us
            + summary["mha_kv_remote_store_us"]
            + attention_choice.pipelined_us
            + summary["mha_output_store_us"]
        )
    else:
        mha_capacity_comm_us = (
            mha_fixed_comm_us
            + summary["mha_kv_broadcast_us"] * attention_choice.dram_read_passes
        )
        mha_sram_us = (
            summary["mha_q_input_load_us"]
            + max(mha_capacity_comm_us, attention_choice.pipelined_us)
            + summary["mha_output_store_us"]
        )
    oproj_sram_us = (
        summary["oproj_input_load_us"]
        + max(find_stage(table, "Output projection")["communication_us"], oproj_choice.pipelined_us)
        + summary["oproj_output_store_us"]
    )
    post_attn_ln_sram_us = summary["oproj_ln_overlap_us"]
    gate_up_sram_us = (
        summary["ffn_gate_input_load_us"]
        + max(gate_comm_us, gate_choice.pipelined_us)
        + summary["ffn_gate_output_store_us"]
    )
    swiglu_sram_us = (
        summary["swiglu_input_load_us"]
        + swiglu_compute_us
        + summary["swiglu_output_store_us"]
    )
    down_sram_us = (
        summary["ffn_down_input_load_us"]
        + max(down_comm_us, down_choice.pipelined_us)
        + summary["ffn_down_output_store_us"]
    )
    ffn_sram_us = gate_up_sram_us + swiglu_sram_us + down_sram_us
    ffn_ln_sram_us = summary["ffn_ln_overlap_us"]
    lm_head_sram_us = (
        summary["lm_head_input_load_us"]
        + max(find_stage(table, "LM head")["communication_us"], lm_head_choice.pipelined_us)
        + summary["lm_head_output_store_us"]
    )

    def make_choice_metric(
        choice,
        communication_us,
        communication_detail,
        *,
        input_load_us,
        output_store_us,
    ):
        components = {
            "tile pipeline": choice.pipelined_us,
            "communication": communication_us,
        }
        bottleneck = max(components, key=components.get)
        return {
            "input_load_us": fmt_us(input_load_us),
            "communication_us": fmt_us(communication_us),
            "communication_detail": communication_detail,
            "output_store_us": fmt_us(output_store_us),
            "overlap_us": fmt_us(input_load_us + max(components.values()) + output_store_us),
            "bottleneck": bottleneck,
        }

    qkv_comm_detail = (
        f'feature-to-token transpose {summary["qkv_input_bcast_us"]:.6f}'
        if token_mapping
        else (
            f'input row broadcast {summary["qkv_input_bcast_us"]:.6f} + '
            f'output column reduce {summary["qkv_col_reduce_us"]:.6f}'
        )
    )
    mha_comm_detail = (
        f'one-time 16-PE K/V all-gather {summary["mha_kv_broadcast_us"]:.6f}'
        if token_mapping
        else (
            f'Q scatter {summary["mha_q_scatter_us"]:.6f} + '
            f'K/V distribution {summary["mha_kv_broadcast_us"]:.6f} x '
            f'{attention_choice.dram_read_passes:.3f} + '
            f'output gather {summary["mha_output_gather_us"]:.6f}'
        )
    )
    oproj_comm_detail = (
        f'token-to-feature output transpose {summary["oproj_reduce_us"]:.6f}'
        if token_mapping
        else (
            f'input row broadcast {summary["oproj_input_bcast_us"]:.6f} + '
            f'output column reduce {summary["oproj_reduce_us"]:.6f}'
        )
    )

    choice_metrics = {
        qkv_choice.stage: make_choice_metric(
            qkv_choice,
            find_stage(table, "QKV generation")["communication_us"],
            qkv_comm_detail,
            input_load_us=summary["qkv_input_load_us"],
            output_store_us=summary["qkv_output_store_us"],
        ),
        attention_choice.stage: make_choice_metric(
            attention_choice,
            mha_capacity_comm_us,
            mha_comm_detail,
            input_load_us=summary["mha_q_input_load_us"],
            output_store_us=summary["mha_output_store_us"],
        ),
        oproj_choice.stage: make_choice_metric(
            oproj_choice,
            summary["oproj_comm_us"],
            oproj_comm_detail,
            input_load_us=summary["oproj_input_load_us"],
            output_store_us=summary["oproj_output_store_us"],
        ),
        gate_choice.stage: make_choice_metric(
            gate_choice,
            gate_comm_us,
            (
                f'LN output column broadcast {summary["ffn_gate_input_bcast_us"]:.6f} + '
                f'gate/up reduce {summary["ffn_gate_reduce_us"]:.6f}'
            ),
            input_load_us=summary["ffn_gate_input_load_us"],
            output_store_us=summary["ffn_gate_output_store_us"],
        ),
        down_choice.stage: make_choice_metric(
            down_choice,
            down_comm_us,
            (
                f'gate/up output broadcast {summary["ffn_down_input_bcast_us"]:.6f} + '
                f'down output reduce {summary["ffn_down_reduce_us"]:.6f}'
            ),
            input_load_us=summary["ffn_down_input_load_us"],
            output_store_us=summary["ffn_down_output_store_us"],
        ),
        lm_head_choice.stage: make_choice_metric(
            lm_head_choice,
            summary["lm_head_comm_us"],
            (
                f'input column broadcast {summary["lm_head_input_bcast_us"]:.6f} + '
                f'vocab row reduce {summary["lm_head_row_reduce_us"]:.6f}'
            ),
            input_load_us=summary["lm_head_input_load_us"],
            output_store_us=summary["lm_head_output_store_us"],
        ),
    }
    if token_mapping:
        choice_metrics[attention_choice.stage]["overlap_us"] = fmt_us(mha_sram_us)
        choice_metrics[attention_choice.stage]["bottleneck"] = "local K/V rescan pipeline"

    timing = {
        "embedding_conservative_us": summary["embedding_conservative_us"],
        "initial_ln_conservative_us": summary["initial_ln_conservative_us"],
        "qkv_conservative_us": summary["qkv_conservative_us"],
        "mha_conservative_us": summary["mha_conservative_us"],
        "oproj_conservative_us": summary["oproj_conservative_us"],
        "post_attn_ln_conservative_us": summary["oproj_ln_conservative_us"],
        "ffn_conservative_us": summary["ffn_conservative_us"],
        "ffn_ln_conservative_us": summary["ffn_ln_conservative_us"],
        "lm_head_conservative_us": summary["lm_head_conservative_us"],
        "baseline_conservative_us": summary["e2e_conservative_us"],
        "embedding_step5_overlap_us": summary["embedding_overlap_us"],
        "initial_ln_step5_overlap_us": summary["initial_ln_overlap_us"],
        "qkv_step5_overlap_us": summary["qkv_overlap_us"],
        "mha_step5_overlap_us": summary["mha_overlap_us"],
        "oproj_step5_overlap_us": summary["oproj_overlap_us"],
        "post_attn_ln_step5_overlap_us": summary["oproj_ln_overlap_us"],
        "ffn_step5_overlap_us": summary["ffn_overlap_us"],
        "ffn_ln_step5_overlap_us": summary["ffn_ln_overlap_us"],
        "lm_head_step5_overlap_us": summary["lm_head_overlap_us"],
        "step5_overlap_e2e_us": summary["e2e_overlap_us"],
        "embedding_sram_us": fmt_us(embedding_sram_us),
        "qkv_sram_us": fmt_us(qkv_sram_us),
        "mha_sram_us": fmt_us(mha_sram_us),
        "oproj_sram_us": fmt_us(oproj_sram_us),
        "post_attn_ln_sram_us": fmt_us(post_attn_ln_sram_us),
        "ffn_sram_us": fmt_us(ffn_sram_us),
        "ffn_ln_sram_us": fmt_us(ffn_ln_sram_us),
        "lm_head_sram_us": fmt_us(lm_head_sram_us),
    }
    timing["sram_overlap_e2e_us"] = fmt_us(
        embedding_sram_us
        + initial_ln_sram_us
        + timing["qkv_sram_us"]
        + timing["mha_sram_us"]
        + timing["oproj_sram_us"]
        + timing["post_attn_ln_sram_us"]
        + timing["ffn_sram_us"]
        + timing["ffn_ln_sram_us"]
        + timing["lm_head_sram_us"]
    )

    if token_mapping:
        qkv_overlap_note = (
            "从 first-column feature shards 转置成 16 路 token shards；"
            "每 PE 独立生成完整 TP-local Q/K/V columns"
        )
        mha_overlap_note = (
            "K/V 仅做一次 16-PE all-gather 并落本地 3DDRAM；"
            "容量导致的 prefix rescan 不再重复占用 NoC"
        )
        oproj_overlap_note = (
            "每 PE 对本地 token shard 计算完整 hidden output；"
            "随后转置回 first-row feature shards"
        )
    else:
        qkv_overlap_note = (
            "从 3DDRAM 读 LN output；内部 row-broadcast/权重流/GEMM/reduce overlap；"
            "完整 QKV output 写回"
        )
        mha_overlap_note = (
            "从 3DDRAM 读本轮 Q/K/V；K/V 分发与 attention overlap；"
            "MHA output gather 后写回 3DDRAM"
        )
        oproj_overlap_note = (
            "从 3DDRAM 读 MHA output；片内重排/权重/GEMM overlap；projection output 写回"
        )

    rows = [
        {
            "stage": "Token embedding",
            "overlap": "first-column PEs 完成 embedding gather 后，将 [S, hidden_chunk] 完整写回本地 3DDRAM",
            "sram": "算子边界强制写回；Initial LayerNorm 不直接消费 SRAM 输出",
            "latency_us": embedding_sram_us,
        },
        {
            "stage": "Initial LayerNorm",
            "overlap": "先从 3DDRAM 读 embedding output，再做 stats reduce/broadcast 和 LN，最后写回 normalized hidden",
            "sram": "输入读回和输出写回位于算子边界，不能与相邻算子 overlap",
            "latency_us": initial_ln_sram_us,
        },
        {
            "stage": "QKV",
            "overlap": qkv_overlap_note,
            "sram": f"峰值 {mib(qkv_choice.sram_bytes):.3f} MiB/PE；{qkv_choice.reuse_mode}",
            "latency_us": timing["qkv_sram_us"],
        },
        {
            "stage": "MHA causal attention",
            "overlap": mha_overlap_note,
            "sram": f"峰值 {mib(attention_choice.sram_bytes):.3f} MiB/PE；{attention_choice.reuse_mode}",
            "latency_us": mha_sram_us,
        },
        {
            "stage": "Output Projection",
            "overlap": oproj_overlap_note,
            "sram": f"峰值 {mib(oproj_choice.sram_bytes):.3f} MiB/PE；{oproj_choice.reuse_mode}",
            "latency_us": oproj_sram_us,
        },
        {
            "stage": "Post-attention LayerNorm",
            "overlap": "从 3DDRAM 读 projection output，完成 stats/LN 后将 normalized hidden 写回",
            "sram": "FFN Gate/Up 必须从 3DDRAM 重新读入，不再片上直传",
            "latency_us": post_attn_ln_sram_us,
        },
        {
            "stage": "FFN Gate/Up",
            "overlap": "从 3DDRAM 读 LN output；column broadcast、权重和 GEMM/reduce overlap；gate/up output 写回",
            "sram": f"峰值 {mib(gate_choice.sram_bytes):.3f} MiB/PE；{gate_choice.reuse_mode}",
            "latency_us": gate_up_sram_us,
        },
        {
            "stage": "SwiGLU",
            "overlap": "从 3DDRAM 读 gate/up output，完成 SwiGLU 后将 intermediate activation 写回 3DDRAM",
            "sram": "严格算子边界，无 Gate/Up 到 Down 的 SRAM 直传",
            "latency_us": swiglu_sram_us,
        },
        {
            "stage": "FFN Down",
            "overlap": "从 3DDRAM 读 SwiGLU output；broadcast、down weight 和 GEMM/reduce overlap；结果写回",
            "sram": f"峰值 {mib(down_choice.sram_bytes):.3f} MiB/PE；{down_choice.reuse_mode}",
            "latency_us": down_sram_us,
        },
        {
            "stage": "FFN output LayerNorm",
            "overlap": "从 3DDRAM 读 Down output，完成 stats/LN 后写回 final normalized hidden",
            "sram": "LM Head 必须重新从 3DDRAM 读取",
            "latency_us": ffn_ln_sram_us,
        },
        {
            "stage": "LM Head",
            "overlap": "从 3DDRAM 读 final norm output；broadcast、权重、GEMM/reduce overlap；最终 logits 写回 3DDRAM",
            "sram": f"峰值 {mib(lm_head_choice.sram_bytes):.3f} MiB/PE；{lm_head_choice.reuse_mode}",
            "latency_us": lm_head_sram_us,
        },
    ]
    choices = [qkv_choice, attention_choice, oproj_choice, gate_choice, down_choice, lm_head_choice]
    return {
        "sram_limit_bytes_per_pe": physical_limit_bytes,
        "sram_effective_bytes_per_pe": limit_bytes,
        "sram_limit_mib_per_pe": sram_mib,
        "sram_effective_mib_per_pe": mib(limit_bytes),
        "sram_usable_ratio": args.sram_usable_ratio,
        "sram_reserve_kib": args.sram_reserve_kib,
        "tile_control_overhead_us": args.tile_control_overhead_us,
        "sram_bank_efficiency": args.sram_bank_efficiency,
        "tile_choices": choices,
        "choice_metrics": choice_metrics,
        "overlap_rows": rows,
        "timing": timing,
    }


def render_prefill_txt(args, prefill):
    dim = prefill["dimensions"]
    summary = prefill["summary"]
    vc_buffer_kib = args.vc_buffer_size * args.flit_width_bits / 8 / 1024
    table_columns = [
        "stage",
        "matrix",
        "per_pe",
        "compute_us",
        "communication_us",
        "dram_load_us",
        "dram_store_us",
        "e2e_conservative_us",
        "e2e_overlap_us",
    ]
    table_headers = {
        "stage": "stage",
        "matrix": "matrix",
        "per_pe": "per_pe",
        "compute_us": "compute_us",
        "communication_us": "communication_us",
        "dram_load_us": "dram_load_us",
        "dram_store_us": "dram_store_us",
        "e2e_conservative_us": "e2e_conservative_us",
        "e2e_overlap_us": "e2e_overlap_us",
    }
    summary_rows = [
        {"item": "Token embedding", "latency_us": summary["embedding_conservative_us"]},
        {"item": "Initial LayerNorm conservative", "latency_us": summary["initial_ln_conservative_us"]},
        {"item": "QKV conservative", "latency_us": summary["qkv_conservative_us"]},
        {"item": "MHA conservative", "latency_us": summary["mha_conservative_us"]},
        {"item": "Output Projection conservative", "latency_us": summary["oproj_conservative_us"]},
        {"item": "Post-attention LayerNorm conservative", "latency_us": summary["oproj_ln_conservative_us"]},
        {"item": "FFN conservative", "latency_us": summary["ffn_conservative_us"]},
        {"item": "FFN output LayerNorm conservative", "latency_us": summary["ffn_ln_conservative_us"]},
        {"item": "LM head conservative", "latency_us": summary["lm_head_conservative_us"]},
        {"item": "E2E conservative", "latency_us": summary["e2e_conservative_us"]},
        {"item": "E2E overlap lower bound", "latency_us": summary["e2e_overlap_us"]},
    ]
    dim_rows = [
        {"name": "model", "value": prefill["model_name"]},
        {"name": "prefill_mapping", "value": prefill["prefill_mapping"]},
        {"name": "batch", "value": dim["batch"]},
        {"name": "seq_len", "value": dim["seq_len"]},
        {"name": "vocab_size", "value": dim["vocab_size"]},
        {"name": "lm_vocab_tp / chunk", "value": f'{dim["lm_vocab_tp"]} / {dim["lm_vocab_chunk"]}'},
        {"name": "hidden_size", "value": dim["hidden_size"]},
        {"name": "intermediate_size", "value": dim["intermediate_size"]},
        {"name": "tp", "value": dim["tp"]},
        {"name": "q_heads / kv_heads", "value": f'{dim["q_heads"]} / {dim["kv_heads"]}'},
        {"name": "head_dim", "value": dim["head_dim"]},
        {"name": "noc_frequency_ghz", "value": args.noc_frequency_ghz},
        {"name": "noc_flit_width_bits", "value": args.flit_width_bits},
        {"name": "noc_vc_buffer_flits", "value": args.vc_buffer_size},
        {"name": "noc_vc_buffer_kib_per_vc", "value": f"{vc_buffer_kib:.3f}"},
    ]
    return "\n".join(
        [
            "Llama Prefill Latency",
            "=" * 21,
            "",
            "Dimensions",
            render_table(dim_rows, ["name", "value"], right_align=["value"]),
            "",
            "Hardware Config",
            render_table(hardware_config_rows(args), ["name", "value"], right_align=["value"]),
            "",
            "Latency Table",
            render_table(prefill["table"], table_columns, table_headers),
            "",
            "Materialized DRAM Boundaries",
            render_table(
                prefill["dram_boundaries"],
                ["producer", "output_mib", "store_us", "consumer", "reload_us"],
                right_align=["output_mib", "store_us", "reload_us"],
            ),
            "",
            "Summary",
            render_table(summary_rows, ["item", "latency_us"], right_align=["latency_us"]),
            "",
            "Notes",
            "- Times are in microseconds.",
            "- BookSim vc_buf_size is fixed to the NoC VC buffer depth; packet_size still represents the payload flit count.",
            "- Conservative E2E serializes DRAM, NoC, compute, and store within each stage.",
            "- Token embedding uses a deterministic synthetic random token-id trace over each first-column PE's compact local embedding shard.",
            "- Every modeled operator writes its output to local 3D DRAM; the consumer reloads that tensor before its NoC/compute phase.",
            "- Boundary input loads and output stores are serialized around each operator and are not hidden by adjacent operators.",
            "- Gate/Up, SwiGLU, and Down use separate DRAM boundaries; their intermediate tensors are written and reloaded explicitly.",
            "- LM head reuses the FFN gate/up-style mapping: final normalized first-row hidden chunks column-broadcast to PE rows, and TP-local vocab shards are reduced horizontally.",
            "- Overlap timing is boundary input load + max(internal DRAM/NoC/compute pipelines) + boundary output store.",
            "",
        ]
    )


def render_sram_txt(args, prefill, sram):
    choices = sram["tile_choices"]
    choice_metrics = sram["choice_metrics"]
    timing = sram["timing"]
    peak = max(choices, key=lambda choice: choice.sram_bytes)
    tile_rows = [
        {
            "stage": choice.stage,
            "tile": (
                f"M={choice.tile_m}, K={choice.tile_k}, N={choice.tile_n}"
                if choice.tile_n is not None
                else f"M={choice.tile_m}, K={choice.tile_k}"
            ),
            "tiles": choice.tiles,
            "sram_mib": mib(choice.sram_bytes),
            "dram_read_mib": mib(choice.streamed_bytes),
            "read_passes": f"{choice.dram_read_passes:.3f}",
            "reuse": choice.reuse_mode,
            "compute_us": choice.compute_us,
            "weight_or_kv_load_us": choice.dram_load_us,
            "input_load_us": choice_metrics[choice.stage]["input_load_us"],
            "tile_pipeline_us": choice.pipelined_us,
            "communication_us": choice_metrics[choice.stage]["communication_us"],
            "output_store_us": choice_metrics[choice.stage]["output_store_us"],
            "stage_overlap_us": choice_metrics[choice.stage]["overlap_us"],
            "bottleneck": choice_metrics[choice.stage]["bottleneck"],
            "communication_detail": choice_metrics[choice.stage]["communication_detail"],
            "note": choice.note,
        }
        for choice in choices
    ]
    timing_rows = [
        {
            "metric": "Conservative",
            "embedding_us": timing["embedding_conservative_us"],
            "initial_ln_us": timing["initial_ln_conservative_us"],
            "qkv_us": timing["qkv_conservative_us"],
            "mha_us": timing["mha_conservative_us"],
            "oproj_us": timing["oproj_conservative_us"],
            "post_attn_ln_us": timing["post_attn_ln_conservative_us"],
            "ffn_us": timing["ffn_conservative_us"],
            "ffn_ln_us": timing["ffn_ln_conservative_us"],
            "lm_head_us": timing["lm_head_conservative_us"],
            "e2e_us": timing["baseline_conservative_us"],
        },
        {
            "metric": "Overlap lower bound",
            "embedding_us": timing["embedding_step5_overlap_us"],
            "initial_ln_us": timing["initial_ln_step5_overlap_us"],
            "qkv_us": timing["qkv_step5_overlap_us"],
            "mha_us": timing["mha_step5_overlap_us"],
            "oproj_us": timing["oproj_step5_overlap_us"],
            "post_attn_ln_us": timing["post_attn_ln_step5_overlap_us"],
            "ffn_us": timing["ffn_step5_overlap_us"],
            "ffn_ln_us": timing["ffn_ln_step5_overlap_us"],
            "lm_head_us": timing["lm_head_step5_overlap_us"],
            "e2e_us": timing["step5_overlap_e2e_us"],
        },
        {
            "metric": f'{sram["sram_limit_mib_per_pe"]:g} MiB SRAM tile pipeline',
            "embedding_us": timing["embedding_sram_us"],
            "initial_ln_us": timing["initial_ln_step5_overlap_us"],
            "qkv_us": timing["qkv_sram_us"],
            "mha_us": timing["mha_sram_us"],
            "oproj_us": timing["oproj_sram_us"],
            "post_attn_ln_us": timing["post_attn_ln_sram_us"],
            "ffn_us": timing["ffn_sram_us"],
            "ffn_ln_us": timing["ffn_ln_sram_us"],
            "lm_head_us": timing["lm_head_sram_us"],
            "e2e_us": timing["sram_overlap_e2e_us"],
        },
    ]
    dim = prefill["dimensions"]
    if prefill["prefill_mapping"] == "token":
        mha_scan_note = (
            "- MHA K/V is all-gathered once and persisted in local 3D DRAM; "
            "capacity-induced prefix rescans are local DRAM reads, not repeated NoC transfers."
        )
        stage_formula_note = (
            "- Token QKV/output-projection stages use boundary load + max(tile pipeline, transpose) + store; "
            "token MHA conservatively serializes one-time K/V materialization before its local tile pipeline."
        )
    else:
        mha_scan_note = (
            "- Repeated MHA K/V scans also repeat the corresponding K/V NoC distribution; "
            "Q scatter and output gather remain one-time transfers."
        )
        stage_formula_note = (
            "- tile_pipeline_us covers tiled weight/KV loads plus compute. "
            "stage_overlap_us is input load + max(tile pipeline, communication) + output store."
        )
    return "\n".join(
        [
            f'Llama Prefill SRAM Overlap Search ({prefill["prefill_mapping"]} mapping)',
            "=" * 33,
            "",
            f'Physical SRAM/PE  : {sram["sram_limit_mib_per_pe"]:g} MiB ({sram["sram_limit_bytes_per_pe"]} bytes)',
            f'Usable SRAM/PE    : {sram["sram_effective_mib_per_pe"]:.3f} MiB ({sram["sram_effective_bytes_per_pe"]} bytes)',
            f'Usable model      : {sram["sram_usable_ratio"]:.2f} ratio, {sram["sram_reserve_kib"]:.1f} KiB reserved',
            f'Tile overhead     : {sram["tile_control_overhead_us"]:.6f} us/tile, bank efficiency {sram["sram_bank_efficiency"]:.2f}',
            f'Peak selected SRAM: {mib(peak.sram_bytes):.3f} MiB/PE ({peak.stage})',
            f'Seq length        : {dim["seq_len"]}',
            f'SRAM overlap E2E  : {timing["sram_overlap_e2e_us"]:.6f} us',
            "",
            "Hardware Config",
            render_table(hardware_config_rows(args), ["name", "value"], right_align=["value"]),
            "",
            "Materialized DRAM Boundaries",
            render_table(
                prefill["dram_boundaries"],
                ["producer", "output_mib", "store_us", "consumer", "reload_us"],
                right_align=["output_mib", "store_us", "reload_us"],
            ),
            "",
            "Tile Choices",
            render_table(
                tile_rows,
                [
                    "stage",
                    "tile",
                    "tiles",
                    "sram_mib",
                    "dram_read_mib",
                    "read_passes",
                    "reuse",
                    "compute_us",
                    "weight_or_kv_load_us",
                    "input_load_us",
                    "tile_pipeline_us",
                    "communication_us",
                    "output_store_us",
                    "stage_overlap_us",
                    "bottleneck",
                    "communication_detail",
                    "note",
                ],
                right_align=[
                    "tiles",
                    "sram_mib",
                    "dram_read_mib",
                    "read_passes",
                    "compute_us",
                    "weight_or_kv_load_us",
                    "input_load_us",
                    "tile_pipeline_us",
                    "communication_us",
                    "output_store_us",
                    "stage_overlap_us",
                ],
            ),
            "",
            "Overlap Stages",
            render_table(
                sram["overlap_rows"],
                ["stage", "overlap", "sram", "latency_us"],
                right_align=["latency_us"],
            ),
            "",
            "End-to-End Latency",
            render_table(
                timing_rows,
                [
                    "metric",
                    "embedding_us",
                    "initial_ln_us",
                    "qkv_us",
                    "mha_us",
                    "oproj_us",
                    "post_attn_ln_us",
                    "ffn_us",
                    "ffn_ln_us",
                    "lm_head_us",
                    "e2e_us",
                ],
                right_align=[
                    "embedding_us",
                    "initial_ln_us",
                    "qkv_us",
                    "mha_us",
                    "oproj_us",
                    "post_attn_ln_us",
                    "ffn_us",
                    "ffn_ln_us",
                    "lm_head_us",
                    "e2e_us",
                ],
            ),
            "",
            "Modeling Notes",
            "- BF16 activation/weight and FP32 accumulator are used for SRAM estimates.",
            "- Physical SRAM is derated before tile selection to reserve space for code, DMA descriptors, FIFOs, metadata, and scratch.",
            "- Tile pipeline time includes per-tile control/barrier overhead and a small-tile efficiency penalty.",
            "- Token embedding uses one random-gather Ramulator trace per first-column PE; four first-column PE shards run in parallel.",
            "- Every operator boundary is materialized in local 3D DRAM, including Gate/Up -> SwiGLU -> Down; no activation is passed directly through SRAM to the next operator.",
            "- input_load_us and output_store_us are serialized around the internal tile/communication overlap.",
            "- LM head reuses the FFN gate/up-style column-broadcast plus horizontal-reduce mapping over TP-local vocab shards.",
            "- GEMM is output-stationary: an M tile keeps its FP32 accumulators across K; a non-resident weight matrix is reread once per M tile.",
            "- A complete GEMM weight is read once only when it fits beside input buffers, accumulators, and output staging in effective SRAM.",
            "- The selected output-stationary GEMM tiles keep partial sums on chip, so capacity-induced partial-sum DRAM spills are not added; a tile that cannot hold its accumulator/output is infeasible.",
            "- MHA has no historical KV cache. It uses only current-prefill K/V; when full current-sequence K/V is not resident, each query tile rereads its causal K/V prefix.",
            mha_scan_note,
            "- Reported dram_read_mib and weight_or_kv_load_us include capacity-induced rereads; repeated latency scales the measured one-pass Ramulator result.",
            stage_formula_note,
            "",
        ]
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument(
        "--prefill-mapping",
        choices=("token", "legacy"),
        default="token",
        help="4x4 mapping for QKV/MHA/output projection (default: token).",
    )
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--embedding-seed", type=int, default=1)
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
    parser.add_argument("--vc-buffer-size", type=int, default=16)
    parser.add_argument("--dram-tck-ns", type=float, default=2.0)
    parser.add_argument("--dram-burst-bytes", type=int, default=32)
    parser.add_argument("--ramulator", type=Path, default=RAMULATOR_ROOT / "build" / "ramulator2")
    parser.add_argument("--ramulator-config", type=Path, default=RAMULATOR_ROOT / "3ddram_ramulator2.yaml")
    parser.add_argument("--booksim", type=Path, default=BOOKSIM_ROOT / "src" / "booksim")
    parser.add_argument("--work-dir", type=Path, default=HERE / "generated")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    parser.add_argument(
        "--sram",
        "--sram-mib",
        dest="sram_mib",
        nargs="?",
        const=2.5,
        default=None,
        type=float,
        help="Explore SRAM overlap using this MiB/PE limit. Use --sram alone for 2.5 MiB/PE.",
    )
    parser.add_argument(
        "--sram-usable-ratio",
        type=float,
        default=0.90,
        help="Fraction of physical SRAM usable by tensor tiles after system reservations.",
    )
    parser.add_argument(
        "--sram-reserve-kib",
        type=float,
        default=128.0,
        help="Per-PE SRAM reserved for code, descriptors, FIFOs, metadata, and scratch.",
    )
    parser.add_argument(
        "--tile-control-overhead-us",
        type=float,
        default=0.015,
        help="Per-tile DMA/control/barrier overhead added to SRAM tile pipelines.",
    )
    parser.add_argument(
        "--sram-bank-efficiency",
        type=float,
        default=0.97,
        help="Extra compute efficiency factor for SRAM bank conflicts and local scheduling.",
    )
    return parser.parse_args()


def resolve_paths(args):
    for path_name in (
        "model_config",
        "ramulator",
        "ramulator_config",
        "booksim",
        "work_dir",
        "output_dir",
    ):
        path = getattr(args, path_name)
        if not path.is_absolute():
            setattr(args, path_name, (HERE / path).resolve())


def main():
    args = parse_args()
    resolve_paths(args)
    apply_model_config(args, include_attention=True, include_intermediate=True)
    validate_args(args)

    prefill = build_prefill_model(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = "prefill" if args.prefill_mapping == "legacy" else "prefill_token"
    prefill_txt = args.output_dir / f"{output_stem}_latency.txt"
    prefill_txt.write_text(render_prefill_txt(args, prefill), encoding="utf-8")

    sram_txt = None
    sram = None
    if args.sram_mib is not None:
        sram = evaluate_sram(prefill, args)
        sram_txt = args.output_dir / f"{output_stem}_sram_overlap.txt"
        sram_txt.write_text(render_sram_txt(args, prefill, sram), encoding="utf-8")

    summary = prefill["summary"]
    print("Llama prefill simulation complete")
    print(f"  mapping                  : {args.prefill_mapping}")
    print(f"  seq_len                  : {args.seq_len}")
    print(f"  Token embedding          : {summary['embedding_conservative_us']:.6f} us")
    print(f"  Initial LN conservative  : {summary['initial_ln_conservative_us']:.6f} us")
    print(f"  QKV conservative         : {summary['qkv_conservative_us']:.6f} us")
    print(f"  MHA conservative         : {summary['mha_conservative_us']:.6f} us")
    print(f"  OProj conservative       : {summary['oproj_conservative_us']:.6f} us")
    print(f"  Post-attn LN conservative: {summary['oproj_ln_conservative_us']:.6f} us")
    print(f"  FFN conservative         : {summary['ffn_conservative_us']:.6f} us")
    print(f"  FFN output LN conservative: {summary['ffn_ln_conservative_us']:.6f} us")
    print(f"  LM head conservative     : {summary['lm_head_conservative_us']:.6f} us")
    print(f"  E2E conservative         : {summary['e2e_conservative_us']:.6f} us")
    print(f"  E2E overlap lower bound  : {summary['e2e_overlap_us']:.6f} us")
    print(f"  output                   : {prefill_txt}")
    if sram is not None:
        print(f"  SRAM limit per PE        : {args.sram_mib:.3f} MiB")
        print(f"  Effective SRAM per PE    : {sram['sram_effective_mib_per_pe']:.3f} MiB")
        print(f"  SRAM overlap E2E         : {sram['timing']['sram_overlap_e2e_us']:.6f} us")
        print(f"  output                   : {sram_txt}")


if __name__ == "__main__":
    main()
