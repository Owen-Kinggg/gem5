#!/usr/bin/env python3

"""Model Qwen3-235B-A22B prefill with TP4 + EP4 on one 4x4 PE device."""

import argparse
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from qkv_simulator import (
    BOOKSIM_ROOT,
    HERE,
    RAMULATOR_ROOT,
    ceil_div,
    format_us,
    load_model_config,
    run_booksim_stage,
    run_dram,
    run_embedding_dram,
    sum_latency,
)


DEFAULT_QWEN3_CONFIG = HERE / "config" / "qwen3.json"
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
    note: str
    dram_read_passes: float = 1.0
    reuse_mode: str = "single streamed pass"
    tile_n: int | None = None


def identity_destinations():
    return list(range(16))


def resolve_path(path, fallback_base=HERE):
    path = Path(path)
    if path.is_absolute():
        return path
    cwd_path = (Path.cwd() / path).resolve()
    if cwd_path.exists():
        return cwd_path
    return (fallback_base / path).resolve()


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


def measure_feature_to_token_transpose(label, packet_bytes, args, work_dir, *, sources=None):
    """Transpose four feature shards into 16 interleaved token shards."""
    sources = [0, 4, 8, 12] if sources is None else sources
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
    """Recursive-doubling K/V all-gather over the 4x4 mesh."""
    stages = []
    exchanges = [
        ("row_pair", lambda node: (node // 4) * 4 + ((node % 4) ^ 1), slice_bytes),
        ("row_group", lambda node: (node // 4) * 4 + ((node % 4) ^ 2), 2 * slice_bytes),
        ("column_pair", lambda node: ((node // 4) ^ 1) * 4 + (node % 4), 4 * slice_bytes),
        ("column_group", lambda node: ((node // 4) ^ 2) * 4 + (node % 4), 8 * slice_bytes),
    ]
    for suffix, destination, packet_bytes in exchanges:
        stages.append(
            run_booksim_stage(
                f"{label}_{suffix}",
                list(range(16)),
                [destination(node) for node in range(16)],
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


def measure_moe_gate_up_to_down(label, intermediate_chunk_bytes, args, work_dir):
    destinations = identity_destinations()
    sources = []
    for row in range(4):
        root = row * 4
        for column in range(1, 4):
            node = row * 4 + column
            sources.append(node)
            destinations[node] = root
    reduce_stage = run_booksim_stage(
        f"{label}_gate_up_horizontal_reduce",
        sources,
        destinations,
        2 * intermediate_chunk_bytes,
        args,
        work_dir,
    )
    broadcast_stage = measure_row_broadcast(
        f"{label}_down_input_row_broadcast",
        intermediate_chunk_bytes,
        args,
        work_dir,
    )
    return [reduce_stage, broadcast_stage]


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


def fmt_float(value):
    return f"{value:.6f}"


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


def attention_subop_tile_sram(query_tile, kv_tile, head_dim, subop):
    """SRAM working set for a materialized baseline attention sub-operator."""
    operand_double_buffer = 2 * kv_tile * head_dim * ELEM_BYTES
    if subop == "qk":
        q = query_tile * head_dim * ELEM_BYTES
        scores = query_tile * kv_tile * ACC_BYTES
        return q + operand_double_buffer + scores
    if subop == "sv":
        probs = query_tile * kv_tile * ELEM_BYTES
        output = query_tile * head_dim * ACC_BYTES
        return probs + operand_double_buffer + output
    raise ValueError(f"Unsupported attention sub-operator: {subop}")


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
    m_candidates = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512]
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
                reuse_mode = (
                    "single streamed pass"
                    if dram_read_passes == 1
                    else "weight reload per M tile"
                )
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
                    note=note,
                    dram_read_passes=dram_read_passes,
                    reuse_mode=reuse_mode,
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
    """Search output-stationary M/K/N tiles for a token-sharded GEMM."""
    m_candidates = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    k_candidates = [8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    n_candidates = [128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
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
                        reuse_mode=f"weight {weight_passes} pass(es), input {input_passes} pass(es)",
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

            # Prefill only has the current-sequence K/V.  Unless it fits beside
            # the attention tile, every query tile rereads its causal prefix.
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
                    note="query/KV 分块；scores/probs/on-chip softmax 状态不落 DRAM；无历史 KV cache",
                    dram_read_passes=dram_read_passes,
                    reuse_mode=reuse_mode,
                )
            )
    if not valid:
        raise ValueError("No SRAM-feasible tile found for MHA causal attention")
    return min(valid, key=lambda item: (item.pipelined_us, item.tiles, -item.tile_m, -item.tile_k))


def choose_attention_subop_tile(
    stage,
    subop,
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
    """Search QxK^T or SxV tiles when baseline materializes attention state."""
    valid = []
    for query_tile in [16, 32, 48, 64, 96, 128, 192, 256]:
        if query_tile > total_q:
            continue
        for kv_tile in [64, 128, 256, 384, 512, 768, 1024, 1536, 2048]:
            if kv_tile > total_kv:
                continue
            sram = attention_subop_tile_sram(query_tile, kv_tile, head_dim, subop)
            if sram > limit_bytes:
                continue

            operand_tile_double_buffer = 2 * kv_tile * head_dim * ELEM_BYTES
            full_operand_bytes = total_kv * head_dim * ELEM_BYTES
            resident_sram = sram - operand_tile_double_buffer + full_operand_bytes
            operand_resident = resident_sram <= limit_bytes
            if operand_resident:
                sram = resident_sram

            q_chunks = split_evenly(total_q, query_tile)
            required_kv_tokens = []
            completed_q = 0
            for current_q in q_chunks:
                completed_q += current_q
                required_kv_tokens.append(ceil_div(completed_q * total_kv, total_q))
            causal_scan_tokens = sum(required_kv_tokens)
            dram_read_passes = 1.0 if operand_resident else causal_scan_tokens / total_kv
            operand = "K" if subop == "qk" else "V"
            reuse_mode = (
                f"full {operand} resident"
                if operand_resident
                else f"causal {operand} prefix rescan"
            )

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
                    if operand_resident:
                        new_tokens = max(
                            0,
                            min(kv_offset + current_kv, kv_tokens) - resident_loaded_tokens,
                        )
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
                    stage=stage,
                    tile_m=query_tile,
                    tile_k=kv_tile,
                    tiles=len(work_items),
                    sram_bytes=sram,
                    streamed_bytes=int(round(dram_slice_bytes * dram_read_passes)),
                    compute_us=fmt_us(compute_us),
                    dram_load_us=fmt_us(load_us * dram_read_passes),
                    pipelined_us=fmt_us(pipeline_time(loads, computes)),
                    note=(
                        f"baseline {stage}; {operand} tiles stream from 3DDRAM and "
                        "the operator output is materialized"
                    ),
                    dram_read_passes=dram_read_passes,
                    reuse_mode=reuse_mode,
                )
            )
    if not valid:
        raise ValueError(f"No SRAM-feasible tile found for {stage}")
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
        args.ep,
        args.vocab_size,
        args.hidden_size,
        args.num_attention_heads,
        args.num_kv_heads,
        args.head_dim,
        args.num_experts,
        args.num_experts_per_tok,
        args.moe_intermediate_size,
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
    if args.batch != args.ep:
        raise ValueError("Step 7 mapping requires global batch == EP so each EP rank owns one batch")
    if args.prefill_mapping == "token" and args.seq_len % 16:
        raise ValueError("Token prefill mapping requires seq_len divisible by 16")
    if args.num_kv_heads != args.tp:
        raise ValueError("Step 7 mapping requires num_key_value_heads == TP")
    if args.num_attention_heads % args.tp:
        raise ValueError("num_attention_heads must divide evenly across TP")
    if args.num_experts % args.ep:
        raise ValueError("num_experts must divide evenly across EP")
    if args.moe_intermediate_size % args.tp:
        raise ValueError("moe_intermediate_size must divide evenly across TP")
    if args.hidden_size % 4:
        raise ValueError("hidden_size must divide evenly across the 4 PE rows")
    if args.vocab_size % args.tp:
        raise ValueError("vocab_size must divide evenly across TP")
    q_out_tp = args.num_attention_heads * args.head_dim // args.tp
    kv_out_tp = args.num_kv_heads * args.head_dim // args.tp
    qkv_out_tp = q_out_tp + 2 * kv_out_tp
    if qkv_out_tp % 4:
        raise ValueError("TP-local QKV output width must divide evenly across 4 PE columns")
    if q_out_tp % 4:
        raise ValueError("TP-local attention output width must divide evenly across 4 PE columns")
    lm_vocab_tp = args.vocab_size // args.tp
    if lm_vocab_tp % 4:
        raise ValueError("TP-local LM head vocab width must divide evenly across 4 PE rows")
    local_moe_intermediate = args.moe_intermediate_size // args.tp
    if local_moe_intermediate % 4:
        raise ValueError("TP-local MoE intermediate must divide evenly across 4 PE rows")
    ep_local_experts = args.num_experts // args.ep
    routed_assignments = args.seq_len * args.num_experts_per_tok // args.ep
    if args.seq_len * args.num_experts_per_tok % args.ep:
        raise ValueError("Routed token-expert assignments must divide evenly across EP")
    if routed_assignments % ep_local_experts:
        raise ValueError("EP-local routed assignments must divide evenly across local experts")
    if not args.ramulator.exists() or not args.booksim.exists():
        raise FileNotFoundError("Build Ramulator2 and BookSim2 before running the simulator")


def apply_qwen3_config(args):
    config = load_model_config(args.model_config)
    args.hidden_size = args.hidden_size or int(config["hidden_size"])
    args.num_attention_heads = args.num_attention_heads or int(config["num_attention_heads"])
    args.num_kv_heads = args.num_kv_heads or int(config["num_key_value_heads"])
    args.head_dim = args.head_dim or int(config.get("head_dim", args.hidden_size // args.num_attention_heads))
    args.num_experts = args.num_experts or int(config["num_experts"])
    args.num_experts_per_tok = args.num_experts_per_tok or int(config["num_experts_per_tok"])
    args.moe_intermediate_size = args.moe_intermediate_size or int(config["moe_intermediate_size"])
    args.vocab_size = args.vocab_size or int(config["vocab_size"])
    args.model_name = config.get("_name_or_path", "Qwen/Qwen3-235B-A22B")
    args.model_type = config.get("model_type", args.model_config.stem)


def run_moe_serial(dims, args):
    waves = dims["ep_local_experts"]
    label = "qwen3_moe_serial"
    token_mapping = args.prefill_mapping == "token"
    tokens = (
        dims["tokens_per_expert_per_pe"] if token_mapping else dims["tokens_per_expert"]
    )
    hidden_chunk = dims["hidden_size"] if token_mapping else dims["hidden_chunk"]
    expert_intermediate_chunk = (
        dims["local_moe_intermediate"]
        if token_mapping
        else dims["expert_intermediate_chunk"]
    )

    gate_up_weight_bytes = 2 * hidden_chunk * expert_intermediate_chunk * ELEM_BYTES
    down_weight_bytes = expert_intermediate_chunk * hidden_chunk * ELEM_BYTES
    intermediate_chunk_bytes = tokens * expert_intermediate_chunk * ELEM_BYTES
    hidden_chunk_bytes = tokens * hidden_chunk * ELEM_BYTES

    dram_results = [
        run_dram(f"{label}_gate_up_weight", "load", gate_up_weight_bytes, args, args.work_dir),
        run_dram(f"{label}_down_weight", "load", down_weight_bytes, args, args.work_dir),
        run_dram(f"{label}_down_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram(f"{label}_down_output", "load", hidden_chunk_bytes, args, args.work_dir),
    ]
    moe_split = args.mode in ("baseline", "o2")
    if moe_split:
        dram_results.extend(
            [
                run_dram(
                    f"{label}_gate_up_output",
                    "store",
                    intermediate_chunk_bytes,
                    args,
                    args.work_dir,
                ),
                run_dram(
                    f"{label}_gate_up_output",
                    "load",
                    intermediate_chunk_bytes,
                    args,
                    args.work_dir,
                ),
            ]
        )
    dram = {(item.label, item.operation): item for item in dram_results}
    if token_mapping:
        gate_up_to_down = []
        down_reduce = []
    else:
        gate_up_to_down = measure_moe_gate_up_to_down(
            label,
            intermediate_chunk_bytes,
            args,
            args.work_dir,
        )
        down_reduce = [
            measure_column_reduce(
                f"{label}_down_output_reduce",
                hidden_chunk_bytes,
                args,
                args.work_dir,
            )
        ]

    compute_capacity = args.macs_per_pe * args.compute_frequency_ghz * 1e9 * args.compute_utilization
    to_us = lambda ops: ops / compute_capacity * 1e6
    gate_up_compute_us = to_us(2 * tokens * hidden_chunk * expert_intermediate_chunk)
    swiglu_compute_us = to_us(tokens * expert_intermediate_chunk * args.swiglu_ops_per_element)
    down_compute_us = to_us(tokens * expert_intermediate_chunk * hidden_chunk)
    gate_up_load_us = format_us(dram[(f"{label}_gate_up_weight", "load")].latency_ns)
    down_load_us = format_us(dram[(f"{label}_down_weight", "load")].latency_ns)
    down_store_us = format_us(dram[(f"{label}_down_output", "store")].latency_ns)
    down_output_load_us = format_us(dram[(f"{label}_down_output", "load")].latency_ns)
    gate_output_store_us = (
        format_us(dram[(f"{label}_gate_up_output", "store")].latency_ns)
        if moe_split
        else 0.0
    )
    gate_output_load_us = (
        format_us(dram[(f"{label}_gate_up_output", "load")].latency_ns)
        if moe_split
        else 0.0
    )
    gate_comm_us = format_us(sum_latency(gate_up_to_down))
    down_comm_us = format_us(sum_latency(down_reduce))

    gate_up_conservative_us = (
        gate_up_load_us
        + gate_up_compute_us
        + gate_comm_us
        + swiglu_compute_us
        + gate_output_store_us
    )
    gate_up_overlap_us = (
        max(gate_up_load_us, gate_up_compute_us)
        + gate_comm_us
        + swiglu_compute_us
        + gate_output_store_us
    )
    down_conservative_us = (
        gate_output_load_us
        + down_load_us
        + down_compute_us
        + max(down_comm_us, down_store_us)
    )
    down_overlap_us = (
        gate_output_load_us
        + max(down_load_us, down_compute_us)
        + max(down_comm_us, down_store_us)
    )
    if moe_split:
        per_expert_conservative_us = gate_up_conservative_us + down_conservative_us
        per_expert_overlap_us = gate_up_overlap_us + down_overlap_us
    elif token_mapping:
        per_expert_conservative_us = (
            gate_up_load_us
            + gate_up_compute_us
            + swiglu_compute_us
            + down_load_us
            + down_compute_us
            + down_store_us
        )
        per_expert_overlap_us = (
            max(gate_up_load_us, gate_up_compute_us)
            + swiglu_compute_us
            + max(down_load_us, down_compute_us)
            + down_store_us
        )
    else:
        per_expert_conservative_us = (
            gate_up_load_us
            + gate_up_compute_us
            + gate_comm_us
            + swiglu_compute_us
            + down_load_us
            + down_compute_us
            + max(down_comm_us, down_store_us)
        )
        per_expert_overlap_us = (
            max(gate_up_load_us, gate_up_compute_us)
            + swiglu_compute_us
            + max(gate_comm_us, down_load_us)
            + down_compute_us
            + max(down_comm_us, down_store_us)
        )
    return {
        "waves": waves,
        "tokens_per_expert": tokens,
        "gate_up_compute_us": gate_up_compute_us,
        "swiglu_compute_us": swiglu_compute_us,
        "down_compute_us": down_compute_us,
        "compute_us": gate_up_compute_us + swiglu_compute_us + down_compute_us,
        "communication_us": gate_comm_us + down_comm_us,
        "gate_up_to_down_comm_us": gate_comm_us,
        "down_reduce_comm_us": down_comm_us,
        "dram_load_us": gate_up_load_us + gate_output_load_us + down_load_us,
        "gate_up_load_us": gate_up_load_us,
        "gate_up_output_store_us": gate_output_store_us,
        "gate_up_output_load_us": gate_output_load_us,
        "down_load_us": down_load_us,
        "down_output_store_us": down_store_us,
        "down_output_load_us": down_output_load_us,
        "dram_store_us": gate_output_store_us + down_store_us,
        "gate_up_conservative_us": gate_up_conservative_us,
        "gate_up_overlap_us": gate_up_overlap_us,
        "down_conservative_us": down_conservative_us,
        "down_overlap_us": down_overlap_us,
        "per_expert_conservative_us": per_expert_conservative_us,
        "per_expert_overlap_us": per_expert_overlap_us,
        "total_conservative_us": waves * per_expert_conservative_us,
        "total_overlap_us": waves * per_expert_overlap_us,
        "dram": dram_results,
        "communication": gate_up_to_down + down_reduce,
        "bytes": {
            "gate_up_weight": gate_up_weight_bytes,
            "down_weight": down_weight_bytes,
            "intermediate_chunk": intermediate_chunk_bytes,
            "hidden_chunk": hidden_chunk_bytes,
            "gate_up_output": intermediate_chunk_bytes,
            "down_output": hidden_chunk_bytes,
        },
    }


def build_qwen3_prefill(args):
    args.work_dir.mkdir(parents=True, exist_ok=True)

    s = args.seq_len
    token_mapping = args.prefill_mapping == "token"
    baseline = args.mode == "baseline"
    o2 = args.mode == "o2"
    moe_split = baseline or o2
    q_heads_tp = args.num_attention_heads // args.tp
    kv_heads_tp = args.num_kv_heads // args.tp
    ep_local_experts = args.num_experts // args.ep
    routed_assignments = s * args.num_experts_per_tok // args.ep
    tokens_per_expert = routed_assignments // ep_local_experts
    hidden_chunk = args.hidden_size // 4
    q_out_tp = args.num_attention_heads * args.head_dim // args.tp
    kv_out_tp = args.num_kv_heads * args.head_dim // args.tp
    qkv_out_tp = q_out_tp + 2 * kv_out_tp
    qkv_chunk = qkv_out_tp // 4
    local_attn_dim = q_out_tp
    attn_chunk = local_attn_dim // 4
    local_moe_intermediate = args.moe_intermediate_size // args.tp
    expert_intermediate_chunk = local_moe_intermediate // 4
    lm_vocab_tp = args.vocab_size // args.tp
    lm_vocab_chunk = lm_vocab_tp // 4
    tokens_per_pe = s // 16 if token_mapping else None
    tokens_per_expert_per_pe = tokens_per_expert // 16 if token_mapping else None

    dims = {
        "prefill_mapping": args.prefill_mapping,
        "global_batch": args.batch,
        "ep_local_batch": 1,
        "seq_len": s,
        "vocab_size": args.vocab_size,
        "tp": args.tp,
        "ep": args.ep,
        "hidden_size": args.hidden_size,
        "q_heads": args.num_attention_heads,
        "kv_heads": args.num_kv_heads,
        "q_heads_tp": q_heads_tp,
        "kv_heads_tp": kv_heads_tp,
        "head_dim": args.head_dim,
        "qkv_tp_out": qkv_out_tp,
        "local_attention_dim": local_attn_dim,
        "num_experts": args.num_experts,
        "ep_local_experts": ep_local_experts,
        "num_experts_per_tok": args.num_experts_per_tok,
        "routed_assignments_per_ep": routed_assignments,
        "tokens_per_expert": tokens_per_expert,
        "tokens_per_pe": tokens_per_pe,
        "tokens_per_expert_per_pe": tokens_per_expert_per_pe,
        "moe_intermediate_size": args.moe_intermediate_size,
        "local_moe_intermediate": local_moe_intermediate,
        "lm_vocab_tp": lm_vocab_tp,
        "lm_vocab_chunk": lm_vocab_chunk,
        "hidden_chunk": hidden_chunk,
        "qkv_chunk": qkv_chunk,
        "attn_chunk": attn_chunk,
        "expert_intermediate_chunk": expert_intermediate_chunk,
    }

    qkv_input_bytes = s * hidden_chunk * ELEM_BYTES
    embedding_chunk_bytes = hidden_chunk * ELEM_BYTES
    initial_ln_param_bytes = 2 * hidden_chunk * ELEM_BYTES
    mha_kv_bytes_tp = s * 2 * kv_heads_tp * args.head_dim * ELEM_BYTES
    if token_mapping:
        qkv_weight_bytes = args.hidden_size * qkv_out_tp * ELEM_BYTES
        qkv_output_bytes = tokens_per_pe * qkv_out_tp * ELEM_BYTES
        qkv_q_output_bytes = tokens_per_pe * q_out_tp * ELEM_BYTES
        qkv_k_output_bytes = tokens_per_pe * kv_out_tp * ELEM_BYTES
        qkv_v_output_bytes = qkv_k_output_bytes
        qkv_kv_store_bytes = qkv_k_output_bytes + qkv_v_output_bytes
        mha_q_bytes_per_pe = tokens_per_pe * q_out_tp * ELEM_BYTES
        mha_kv_slice_bytes = tokens_per_pe * 2 * kv_heads_tp * args.head_dim * ELEM_BYTES
        max_query_count_per_pe = tokens_per_pe * q_heads_tp
        max_causal_scores_per_pe = max(
            q_heads_tp * sum(range(pe + 1, s + 1, 16))
            for pe in range(16)
        )
        mha_output_bytes_per_pe = tokens_per_pe * local_attn_dim * ELEM_BYTES
        oproj_weight_bytes = local_attn_dim * args.hidden_size * ELEM_BYTES
        oproj_input_bytes = mha_output_bytes_per_pe
    else:
        qkv_weight_bytes = hidden_chunk * qkv_chunk * ELEM_BYTES
        qkv_output_bytes = s * qkv_chunk * ELEM_BYTES
        qkv_q_output_bytes = s * (q_out_tp // 4) * ELEM_BYTES
        qkv_k_output_bytes = s * (kv_out_tp // 4) * ELEM_BYTES
        qkv_v_output_bytes = qkv_k_output_bytes
        qkv_kv_store_bytes = qkv_k_output_bytes + qkv_v_output_bytes
        mha_q_bytes_per_pe = s * args.head_dim * ELEM_BYTES
        mha_kv_slice_bytes = mha_kv_bytes_tp // 4
        even_query_count = ceil_div(s, 2)
        odd_query_count = s // 2
        max_query_count_per_pe = max(even_query_count, odd_query_count)
        even_causal_scores = even_query_count * even_query_count
        odd_causal_scores = odd_query_count * (odd_query_count + 1)
        max_causal_scores_per_pe = max(even_causal_scores, odd_causal_scores)
        mha_output_bytes_per_pe = mha_q_bytes_per_pe
        oproj_weight_bytes = attn_chunk * hidden_chunk * ELEM_BYTES
        oproj_input_bytes = s * attn_chunk * ELEM_BYTES
    if qkv_q_output_bytes + qkv_k_output_bytes + qkv_v_output_bytes != qkv_output_bytes:
        raise RuntimeError("Q/K/V output bytes do not match fused QKV output bytes")
    score_output_bytes = max_causal_scores_per_pe * ACC_BYTES
    probability_output_bytes = max_causal_scores_per_pe * ELEM_BYTES
    k_full_bytes_per_pe = s * kv_heads_tp * args.head_dim * ELEM_BYTES
    v_full_bytes_per_pe = k_full_bytes_per_pe
    remote_k_bytes_per_pe = k_full_bytes_per_pe - qkv_k_output_bytes if token_mapping else 0
    remote_v_bytes_per_pe = v_full_bytes_per_pe - qkv_v_output_bytes if token_mapping else 0
    dims.update(
        {
            "query_tokens_per_pe_max": max_query_count_per_pe,
            "causal_scores_per_pe_max": max_causal_scores_per_pe,
            "score_output_bytes_per_pe": score_output_bytes,
            "probability_output_bytes_per_pe": probability_output_bytes,
        }
    )
    oproj_ln_param_bytes = 2 * hidden_chunk * ELEM_BYTES
    moe_ln_param_bytes = 2 * hidden_chunk * ELEM_BYTES
    hidden_chunk_bytes = s * hidden_chunk * ELEM_BYTES
    lm_head_weight_bytes = hidden_chunk * lm_vocab_chunk * ELEM_BYTES
    lm_head_input_bytes = hidden_chunk_bytes
    lm_head_output_bytes = s * lm_vocab_chunk * ELEM_BYTES

    dram_results = [
        run_embedding_dram(
            "qwen3_token_embedding",
            s,
            args.vocab_size,
            embedding_chunk_bytes,
            args,
            args.work_dir,
        ),
        run_dram("qwen3_embedding_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_initial_ln_input", "load", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_initial_ln_param", "load", initial_ln_param_bytes, args, args.work_dir),
        run_dram("qwen3_initial_ln_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_qkv_input", "load", qkv_input_bytes, args, args.work_dir),
        run_dram("qwen3_qkv_weight", "load", qkv_weight_bytes, args, args.work_dir),
        run_dram("qwen3_qkv_output", "store", qkv_output_bytes, args, args.work_dir),
        run_dram("qwen3_mha_q_input", "load", qkv_q_output_bytes, args, args.work_dir),
        run_dram("qwen3_mha_kv_slice", "load", mha_kv_slice_bytes, args, args.work_dir),
        run_dram("qwen3_mha_output", "store", oproj_input_bytes, args, args.work_dir),
        run_dram("qwen3_oproj_input", "load", oproj_input_bytes, args, args.work_dir),
        run_dram("qwen3_oproj_weight", "load", oproj_weight_bytes, args, args.work_dir),
        run_dram("qwen3_oproj_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_oproj_ln_input", "load", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_oproj_ln_param", "load", oproj_ln_param_bytes, args, args.work_dir),
        run_dram("qwen3_oproj_ln_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_moe_input", "load", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_moe_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_moe_ln_input", "load", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_moe_ln_param", "load", moe_ln_param_bytes, args, args.work_dir),
        run_dram("qwen3_moe_ln_output", "store", hidden_chunk_bytes, args, args.work_dir),
        run_dram("qwen3_lm_head_input", "load", lm_head_input_bytes, args, args.work_dir),
        run_dram("qwen3_lm_head_weight", "load", lm_head_weight_bytes, args, args.work_dir),
        run_dram("qwen3_lm_head_output", "store", lm_head_output_bytes, args, args.work_dir),
    ]
    if args.mode == "baseline":
        dram_results.extend(
            [
                run_dram("qwen3_baseline_qk_q_input", "load", qkv_q_output_bytes, args, args.work_dir),
                run_dram("qwen3_baseline_qk_k_input", "load", qkv_k_output_bytes, args, args.work_dir),
                run_dram("qwen3_baseline_qk_k_full", "load", k_full_bytes_per_pe, args, args.work_dir),
                run_dram("qwen3_baseline_qk_scores", "store", score_output_bytes, args, args.work_dir),
                run_dram("qwen3_baseline_softmax_scores", "load", score_output_bytes, args, args.work_dir),
                run_dram("qwen3_baseline_softmax_probs", "store", probability_output_bytes, args, args.work_dir),
                run_dram("qwen3_baseline_sv_probs", "load", probability_output_bytes, args, args.work_dir),
                run_dram("qwen3_baseline_sv_v_input", "load", qkv_v_output_bytes, args, args.work_dir),
                run_dram("qwen3_baseline_sv_v_full", "load", v_full_bytes_per_pe, args, args.work_dir),
            ]
        )
    if o2:
        dram_results.append(
            run_dram(
                "qwen3_o2_mha_local_kv_spill",
                "store",
                mha_kv_slice_bytes,
                args,
                args.work_dir,
            )
        )
    if token_mapping:
        dram_results.extend(
            [
                run_dram("qwen3_mha_kv_full", "load", mha_kv_bytes_tp, args, args.work_dir),
                run_dram(
                    "qwen3_mha_kv_remote",
                    "store",
                    mha_kv_bytes_tp - mha_kv_slice_bytes,
                    args,
                    args.work_dir,
                ),
            ]
        )
        if args.mode == "baseline":
            dram_results.extend(
                [
                    run_dram("qwen3_baseline_qk_k_remote", "store", remote_k_bytes_per_pe, args, args.work_dir),
                    run_dram("qwen3_baseline_sv_v_remote", "store", remote_v_bytes_per_pe, args, args.work_dir),
                ]
            )
    dram = {(item.label, item.operation): item for item in dram_results}
    baseline_softmax_precision = None
    if baseline:
        score_store = dram[("qwen3_baseline_qk_scores", "store")]
        score_reload = dram[("qwen3_baseline_softmax_scores", "load")]
        expected_score_bytes = max_causal_scores_per_pe * ACC_BYTES
        if score_store.bytes != expected_score_bytes or score_reload.bytes != expected_score_bytes:
            raise RuntimeError(
                "Baseline Softmax must store and reload every QK score as FP32 "
                f"({expected_score_bytes} bytes expected)"
            )
        baseline_softmax_precision = {
            "elements_per_pe": max_causal_scores_per_pe,
            "precision": "FP32",
            "bytes_per_element": ACC_BYTES,
            "score_mib_per_pe": mib(expected_score_bytes),
            "read_passes": 1,
            "dram_read_us": format_us(score_reload.latency_ns),
        }

    initial_ln_stats = run_booksim_stage(
        "qwen3_initial_layernorm_stats",
        [4, 8, 12],
        [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15],
        s * 2 * 4,
        args,
        args.work_dir,
    )
    initial_ln_bcast = run_booksim_stage(
        "qwen3_initial_layernorm_broadcast",
        [0],
        "col_bcast({4,0})",
        s * 2 * 4,
        args,
        args.work_dir,
        batch_size=3,
    )
    baseline_qk_comm = []
    baseline_sv_comm = []
    if token_mapping:
        transpose_packet_bytes = tokens_per_pe * hidden_chunk * ELEM_BYTES
        qkv_input_comm = measure_feature_to_token_transpose(
            "qwen3_qkv_feature_to_token",
            transpose_packet_bytes,
            args,
            args.work_dir,
        )
        qkv_output_comm = []
        mha_q_comm = []
        if args.mode == "baseline":
            mha_kv_comm = []
            baseline_qk_comm = measure_token_kv_allgather(
                "qwen3_baseline_qk_k_allgather",
                qkv_k_output_bytes,
                args,
                args.work_dir,
            )
            baseline_sv_comm = measure_token_kv_allgather(
                "qwen3_baseline_sv_v_allgather",
                qkv_v_output_bytes,
                args,
                args.work_dir,
            )
        else:
            mha_kv_comm = measure_token_kv_allgather(
                "qwen3_mha_token_kv_allgather",
                mha_kv_slice_bytes,
                args,
                args.work_dir,
            )
        mha_output_comm = []
        oproj_input_comm = []
        oproj_output_comm = measure_token_to_feature_transpose(
            "qwen3_oproj_token_to_feature",
            transpose_packet_bytes,
            args,
            args.work_dir,
        )
    else:
        qkv_input_comm = [
            measure_row_broadcast(
                "qwen3_qkv_input_row_broadcast",
                qkv_input_bytes,
                args,
                args.work_dir,
            )
        ]
        qkv_output_comm = [
            measure_column_reduce(
                "qwen3_qkv_column_reduce",
                s * qkv_chunk * ELEM_BYTES,
                args,
                args.work_dir,
            )
        ]
        mha_q_comm = measure_q_scatter(
            "qwen3_mha_q_scatter",
            mha_q_bytes_per_pe,
            args,
            args.work_dir,
        )
        if args.mode == "baseline":
            mha_kv_comm = []
            baseline_qk_comm = mha_q_comm + measure_kv_allgather_broadcast(
                "qwen3_baseline_qk_k_distribution",
                qkv_k_output_bytes,
                k_full_bytes_per_pe,
                args,
                args.work_dir,
            )
            baseline_sv_comm = measure_kv_allgather_broadcast(
                "qwen3_baseline_sv_v_distribution",
                qkv_v_output_bytes,
                v_full_bytes_per_pe,
                args,
                args.work_dir,
            )
        else:
            mha_kv_comm = measure_kv_allgather_broadcast(
                "qwen3_mha_kv_distribution",
                mha_kv_slice_bytes,
                mha_kv_bytes_tp,
                args,
                args.work_dir,
            )
        mha_output_comm = [
            measure_all_to_left_edge(
                "qwen3_mha_output_to_oproj",
                mha_q_bytes_per_pe,
                args,
                args.work_dir,
            )
        ]
        if args.mode == "baseline":
            baseline_sv_comm += mha_output_comm
        oproj_input_comm = [
            measure_row_broadcast(
                "qwen3_oproj_input_row_broadcast",
                s * attn_chunk * ELEM_BYTES,
                args,
                args.work_dir,
            )
        ]
        oproj_output_comm = [
            measure_column_reduce(
                "qwen3_oproj_output_reduce",
                hidden_chunk_bytes,
                args,
                args.work_dir,
            )
        ]
    ln_stats = run_booksim_stage(
        "qwen3_layernorm_stats",
        [1, 2, 3],
        [0, 0, 0, 0] + list(range(4, 16)),
        s * 2 * 4,
        args,
        args.work_dir,
    )
    ln_bcast = run_booksim_stage(
        "qwen3_layernorm_broadcast",
        [0],
        "row_bcast(4)",
        s * 2 * 4,
        args,
        args.work_dir,
        batch_size=3,
    )
    ln_col_bcast = measure_column_broadcast("qwen3_layernorm_output_col_broadcast", hidden_chunk_bytes, args, args.work_dir)
    if token_mapping:
        moe_assignment_packet_bytes = (
            routed_assignments // 16 * hidden_chunk * ELEM_BYTES
        )
        moe_input_comm = measure_feature_to_token_transpose(
            "qwen3_moe_feature_to_token",
            moe_assignment_packet_bytes,
            args,
            args.work_dir,
            sources=[0, 1, 2, 3],
        )
        moe_output_comm = measure_token_to_feature_transpose(
            "qwen3_moe_token_to_feature",
            moe_assignment_packet_bytes,
            args,
            args.work_dir,
        )
    else:
        moe_input_comm = [ln_col_bcast]
        moe_output_comm = []
    moe_ln_stats = run_booksim_stage(
        "qwen3_moe_layernorm_stats",
        [1, 2, 3],
        [0, 0, 0, 0] + list(range(4, 16)),
        s * 2 * 4,
        args,
        args.work_dir,
    )
    moe_ln_bcast = run_booksim_stage(
        "qwen3_moe_layernorm_broadcast",
        [0],
        "row_bcast(4)",
        s * 2 * 4,
        args,
        args.work_dir,
        batch_size=3,
    )
    lm_head_input_bcast = measure_column_broadcast(
        "qwen3_lm_head_input_column_broadcast",
        lm_head_input_bytes,
        args,
        args.work_dir,
    )
    lm_head_row_reduce = run_booksim_stage(
        "qwen3_lm_head_horizontal_reduce",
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
        "baseline_qk": baseline_qk_comm,
        "baseline_sv": baseline_sv_comm,
        "oproj": oproj_input_comm + oproj_output_comm,
        "oproj_ln": [ln_stats, ln_bcast],
        "moe_input": moe_input_comm,
        "moe_output": moe_output_comm,
        "moe_ln": [moe_ln_stats, moe_ln_bcast],
        "lm_head": [lm_head_input_bcast, lm_head_row_reduce],
    }

    compute_capacity = args.macs_per_pe * args.compute_frequency_ghz * 1e9 * args.compute_utilization
    to_us = lambda ops: ops / compute_capacity * 1e6
    dram_us = lambda label, operation: format_us(dram[(label, operation)].latency_ns)

    embedding_dram = dram[("qwen3_token_embedding", "embedding")]
    embedding_load_us = format_us(embedding_dram.latency_ns)
    embedding_store_us = dram_us("qwen3_embedding_output", "store")
    embedding_conservative_us = embedding_load_us + embedding_store_us
    embedding_overlap_us = embedding_load_us
    embedding_overlap_us += embedding_store_us

    initial_ln_compute_us = to_us(s * hidden_chunk * args.layernorm_ops_per_element)
    initial_ln_comm_us = format_us(sum_latency(comm["initial_ln"]))
    initial_ln_input_us = dram_us("qwen3_initial_ln_input", "load")
    initial_ln_param_us = dram_us("qwen3_initial_ln_param", "load")
    initial_ln_store_us = dram_us("qwen3_initial_ln_output", "store")
    initial_ln_load_us = initial_ln_input_us + initial_ln_param_us
    initial_ln_conservative_us = (
        initial_ln_load_us + initial_ln_comm_us + initial_ln_compute_us + initial_ln_store_us
    )
    initial_ln_overlap_us = (
        initial_ln_input_us
        + max(initial_ln_param_us, initial_ln_comm_us)
        + initial_ln_compute_us
        + initial_ln_store_us
    )

    qkv_compute_us = to_us(s * hidden_chunk * qkv_chunk)
    qkv_comm_us = format_us(sum_latency(comm["qkv"]))
    qkv_input_us = dram_us("qwen3_qkv_input", "load")
    qkv_weight_us = dram_us("qwen3_qkv_weight", "load")
    qkv_load_us = qkv_input_us + qkv_weight_us
    qkv_store_us = dram_us("qwen3_qkv_output", "store")
    qkv_conservative_us = qkv_load_us + qkv_comm_us + qkv_compute_us + qkv_store_us
    qkv_overlap_us = qkv_input_us + max(qkv_weight_us, qkv_comm_us, qkv_compute_us) + qkv_store_us

    causal_scores = max_causal_scores_per_pe
    qk_macs = causal_scores * args.head_dim
    av_macs = qk_macs
    softmax_ops = causal_scores * args.softmax_ops_per_score
    qk_compute_us = to_us(qk_macs)
    softmax_compute_us = to_us(softmax_ops)
    sv_compute_us = to_us(av_macs)
    mha_compute_us = qk_compute_us + softmax_compute_us + sv_compute_us
    mha_q_input_us = dram_us("qwen3_mha_q_input", "load")
    mha_boundary_load_us = dram_us("qwen3_mha_kv_slice", "load")
    mha_load_us = (
        dram_us("qwen3_mha_kv_full", "load")
        if token_mapping
        else mha_boundary_load_us
    )
    mha_remote_store_us = (
        dram_us("qwen3_mha_kv_remote", "store")
        if token_mapping
        else 0.0
    )
    mha_output_store_us = dram_us("qwen3_mha_output", "store")
    split_attention = None
    if args.mode == "baseline":
        qk_q_input_us = dram_us("qwen3_baseline_qk_q_input", "load")
        qk_k_input_us = dram_us("qwen3_baseline_qk_k_input", "load")
        qk_k_full_load_us = dram_us("qwen3_baseline_qk_k_full", "load")
        qk_remote_store_us = (
            dram_us("qwen3_baseline_qk_k_remote", "store") if token_mapping else 0.0
        )
        qk_store_us = dram_us("qwen3_baseline_qk_scores", "store")
        qk_comm_us = format_us(sum_latency(comm["baseline_qk"]))
        qk_conservative_us = (
            qk_q_input_us + qk_k_input_us + qk_comm_us + qk_remote_store_us
            + qk_k_full_load_us + qk_compute_us + qk_store_us
        )
        qk_overlap_us = (
            qk_q_input_us + qk_k_input_us + qk_comm_us + qk_remote_store_us
            + max(qk_k_full_load_us, qk_compute_us) + qk_store_us
        )
        softmax_input_us = dram_us("qwen3_baseline_softmax_scores", "load")
        softmax_store_us = dram_us("qwen3_baseline_softmax_probs", "store")
        softmax_conservative_us = softmax_input_us + softmax_compute_us + softmax_store_us
        softmax_overlap_us = softmax_conservative_us
        sv_probability_input_us = dram_us("qwen3_baseline_sv_probs", "load")
        sv_v_input_us = dram_us("qwen3_baseline_sv_v_input", "load")
        sv_v_full_load_us = dram_us("qwen3_baseline_sv_v_full", "load")
        sv_remote_store_us = (
            dram_us("qwen3_baseline_sv_v_remote", "store") if token_mapping else 0.0
        )
        sv_store_us = mha_output_store_us
        sv_comm_us = format_us(sum_latency(comm["baseline_sv"]))
        sv_conservative_us = (
            sv_probability_input_us + sv_v_input_us + sv_comm_us + sv_remote_store_us
            + sv_v_full_load_us + sv_compute_us + sv_store_us
        )
        sv_overlap_us = (
            sv_probability_input_us + sv_v_input_us + sv_comm_us + sv_remote_store_us
            + max(sv_v_full_load_us, sv_compute_us) + sv_store_us
        )
        mha_comm_us = qk_comm_us + sv_comm_us
        mha_conservative_us = qk_conservative_us + softmax_conservative_us + sv_conservative_us
        mha_overlap_us = qk_overlap_us + softmax_overlap_us + sv_overlap_us
        split_attention = {
            "qk": {
                "compute_us": qk_compute_us,
                "communication_us": qk_comm_us,
                "dram_load_us": qk_q_input_us + qk_k_input_us + qk_k_full_load_us,
                "dram_store_us": qk_remote_store_us + qk_store_us,
                "conservative_us": qk_conservative_us,
                "overlap_us": qk_overlap_us,
            },
            "softmax": {
                "compute_us": softmax_compute_us,
                "communication_us": 0.0,
                "dram_load_us": softmax_input_us,
                "dram_store_us": softmax_store_us,
                "conservative_us": softmax_conservative_us,
                "overlap_us": softmax_overlap_us,
            },
            "sv": {
                "compute_us": sv_compute_us,
                "communication_us": sv_comm_us,
                "dram_load_us": sv_probability_input_us + sv_v_input_us + sv_v_full_load_us,
                "dram_store_us": sv_remote_store_us + sv_store_us,
                "conservative_us": sv_conservative_us,
                "overlap_us": sv_overlap_us,
            },
        }
    else:
        mha_comm_us = format_us(sum_latency(comm["mha"]))
        mha_conservative_us = (
            mha_q_input_us + mha_boundary_load_us + mha_comm_us + mha_remote_store_us
            + mha_load_us + mha_compute_us + mha_output_store_us
        )
        if token_mapping:
            mha_overlap_us = (
                mha_q_input_us + mha_boundary_load_us + mha_comm_us + mha_remote_store_us
                + max(mha_load_us, mha_compute_us) + mha_output_store_us
            )
        else:
            mha_overlap_us = (
                mha_q_input_us + mha_boundary_load_us
                + max(mha_load_us, mha_comm_us, mha_compute_us) + mha_output_store_us
            )

    oproj_compute_us = to_us(s * attn_chunk * hidden_chunk)
    ln_compute_us = to_us(s * hidden_chunk * args.layernorm_ops_per_element)
    oproj_comm_us = format_us(sum_latency(comm["oproj"]))
    oproj_weight_load_us = dram_us("qwen3_oproj_weight", "load")
    oproj_input_load_us = dram_us("qwen3_oproj_input", "load")
    oproj_store_us = dram_us("qwen3_oproj_output", "store")
    oproj_load_us = oproj_input_load_us + oproj_weight_load_us
    oproj_conservative_us = oproj_load_us + oproj_comm_us + oproj_compute_us + oproj_store_us
    oproj_overlap_us = (
        oproj_input_load_us
        + max(oproj_weight_load_us, oproj_comm_us, oproj_compute_us)
        + oproj_store_us
    )

    oproj_ln_comm_us = format_us(sum_latency(comm["oproj_ln"]))
    oproj_ln_output_bcast_us = format_us(ln_col_bcast.latency_ns)
    oproj_ln_input_us = dram_us("qwen3_oproj_ln_input", "load")
    oproj_ln_param_us = dram_us("qwen3_oproj_ln_param", "load")
    oproj_ln_store_us = dram_us("qwen3_oproj_ln_output", "store")
    oproj_ln_load_us = oproj_ln_input_us + oproj_ln_param_us
    oproj_ln_conservative_us = (
        oproj_ln_load_us + oproj_ln_comm_us + ln_compute_us + oproj_ln_store_us
    )
    oproj_ln_overlap_us = (
        oproj_ln_input_us + max(oproj_ln_param_us, oproj_ln_comm_us)
        + ln_compute_us + oproj_ln_store_us
    )

    o2_local_kv_spill_us = (
        dram_us("qwen3_o2_mha_local_kv_spill", "store") if o2 else 0.0
    )
    qkv_attn_proj_removed_boundary_us = (
        initial_ln_store_us
        + qkv_input_us
        + qkv_store_us
        + mha_q_input_us
        + mha_boundary_load_us
        + mha_output_store_us
        + oproj_input_load_us
        + oproj_store_us
        + oproj_ln_input_us
    )
    qkv_attn_proj_conservative_us = (
        initial_ln_conservative_us
        + qkv_conservative_us
        + mha_conservative_us
        + oproj_conservative_us
        + oproj_ln_conservative_us
        - qkv_attn_proj_removed_boundary_us
        + o2_local_kv_spill_us
    )
    qkv_attn_proj_overlap_us = (
        initial_ln_overlap_us
        + qkv_overlap_us
        + mha_overlap_us
        + oproj_overlap_us
        + oproj_ln_overlap_us
        - qkv_attn_proj_removed_boundary_us
        + o2_local_kv_spill_us
    )

    serial_moe = run_moe_serial(dims, args)
    moe_input_bcast_us = format_us(sum_latency(comm["moe_input"]))
    moe_output_comm_us = format_us(sum_latency(comm["moe_output"]))
    moe_input_load_us = dram_us("qwen3_moe_input", "load")
    moe_output_store_us = dram_us("qwen3_moe_output", "store")
    moe_down_output_reload_us = serial_moe["down_output_load_us"] * serial_moe["waves"]
    moe_first_gate_phase_us = max(serial_moe["gate_up_load_us"], serial_moe["gate_up_compute_us"])
    moe_input_overlap_extra_us = max(0.0, moe_input_bcast_us - moe_first_gate_phase_us)
    moe_conservative_us = (
        serial_moe["total_conservative_us"]
        + moe_input_load_us
        + moe_input_bcast_us
        + moe_down_output_reload_us
        + moe_output_comm_us
        + moe_output_store_us
    )
    moe_overlap_us = (
        moe_input_load_us
        + serial_moe["total_overlap_us"]
        + moe_input_overlap_extra_us
        + max(moe_down_output_reload_us, moe_output_comm_us)
        + moe_output_store_us
    )
    moe_comm_us = (
        serial_moe["communication_us"] * serial_moe["waves"]
        + moe_input_bcast_us
        + moe_output_comm_us
    )

    moe_ln_compute_us = ln_compute_us
    moe_ln_comm_us = format_us(sum_latency(comm["moe_ln"]))
    moe_ln_input_us = dram_us("qwen3_moe_ln_input", "load")
    moe_ln_param_us = dram_us("qwen3_moe_ln_param", "load")
    moe_ln_store_us = dram_us("qwen3_moe_ln_output", "store")
    moe_ln_load_us = moe_ln_input_us + moe_ln_param_us
    moe_ln_conservative_us = moe_ln_load_us + moe_ln_comm_us + moe_ln_compute_us + moe_ln_store_us
    moe_ln_overlap_us = (
        moe_ln_input_us + max(moe_ln_param_us, moe_ln_comm_us)
        + moe_ln_compute_us + moe_ln_store_us
    )

    lm_head_compute_us = to_us(s * hidden_chunk * lm_vocab_chunk)
    lm_head_comm_us = format_us(sum_latency(comm["lm_head"]))
    lm_head_input_us = dram_us("qwen3_lm_head_input", "load")
    lm_head_weight_us = dram_us("qwen3_lm_head_weight", "load")
    lm_head_store_us = dram_us("qwen3_lm_head_output", "store")
    lm_head_load_us = lm_head_input_us + lm_head_weight_us
    lm_head_conservative_us = lm_head_load_us + lm_head_comm_us + lm_head_compute_us + lm_head_store_us
    lm_head_overlap_us = (
        lm_head_input_us + max(lm_head_weight_us, lm_head_comm_us, lm_head_compute_us)
        + lm_head_store_us
    )

    if token_mapping:
        qkv_per_pe = f"[{tokens_per_pe},{args.hidden_size}]x[{args.hidden_size},{qkv_out_tp}]"
        mha_per_pe = f"{q_heads_tp} Q heads x {tokens_per_pe} interleaved tokens"
        oproj_per_pe = f"[{tokens_per_pe},{local_attn_dim}]x[{local_attn_dim},{args.hidden_size}]"
        moe_per_pe = (
            f"{tokens_per_expert_per_pe} routed tokens/expert; complete local expert weights; "
            "no intra-PE-array gate/down collectives"
        )
    else:
        qkv_per_pe = f"[{s},{hidden_chunk}]x[{hidden_chunk},{qkv_chunk}]"
        mha_per_pe = "1 Q head x full sequence tokens"
        oproj_per_pe = f"[{s},{attn_chunk}]x[{attn_chunk},{hidden_chunk}]"
        moe_per_pe = (
            f"gate/up 2x[{tokens_per_expert},{hidden_chunk}]x[{hidden_chunk},{expert_intermediate_chunk}], "
            f"down [{tokens_per_expert},{expert_intermediate_chunk}]x[{expert_intermediate_chunk},{hidden_chunk}], "
            "includes LN output column broadcast"
        )

    if o2:
        attention_rows = [
            {
                "stage": "QKV_ATTN_PROJ",
                "matrix": (
                    f"LayerNorm1; QKV [{s},{args.hidden_size}]x[{args.hidden_size},{qkv_out_tp}]; "
                    f"causal attention S={s}; "
                    f"[{s},{local_attn_dim}]x[{local_attn_dim},{args.hidden_size}]; LayerNorm2"
                ),
                "per_pe": f"LN1 -> {qkv_per_pe} -> {mha_per_pe} -> {oproj_per_pe} -> LN2",
                "compute_us": (
                    initial_ln_compute_us + qkv_compute_us + mha_compute_us
                    + oproj_compute_us + ln_compute_us
                ),
                "communication_us": (
                    initial_ln_comm_us + qkv_comm_us + mha_comm_us
                    + oproj_comm_us + oproj_ln_comm_us
                ),
                "dram_load_us": (
                    initial_ln_input_us + initial_ln_param_us + qkv_weight_us
                    + mha_load_us + oproj_weight_load_us + oproj_ln_param_us
                ),
                "dram_store_us": (
                    o2_local_kv_spill_us + mha_remote_store_us + oproj_ln_store_us
                ),
                "e2e_conservative_us": qkv_attn_proj_conservative_us,
                "e2e_overlap_us": qkv_attn_proj_overlap_us,
            }
        ]
    elif baseline:
        attention_rows = [
            {
                "stage": "Q x K^T",
                "matrix": f"Q[{max_query_count_per_pe},{args.head_dim}] x K^T[{args.head_dim},{s}]",
                "per_pe": f"causal scores <= {max_causal_scores_per_pe} (FP32 output)",
                "compute_us": split_attention["qk"]["compute_us"],
                "communication_us": split_attention["qk"]["communication_us"],
                "dram_load_us": split_attention["qk"]["dram_load_us"],
                "dram_store_us": split_attention["qk"]["dram_store_us"],
                "e2e_conservative_us": split_attention["qk"]["conservative_us"],
                "e2e_overlap_us": split_attention["qk"]["overlap_us"],
            },
            {
                "stage": "Softmax",
                "matrix": f"causal scores[{max_causal_scores_per_pe}]",
                "per_pe": "FP32 scores read; BF16 probabilities written",
                "compute_us": split_attention["softmax"]["compute_us"],
                "communication_us": 0.0,
                "dram_load_us": split_attention["softmax"]["dram_load_us"],
                "dram_store_us": split_attention["softmax"]["dram_store_us"],
                "e2e_conservative_us": split_attention["softmax"]["conservative_us"],
                "e2e_overlap_us": split_attention["softmax"]["overlap_us"],
            },
            {
                "stage": "S x V",
                "matrix": f"P[{max_query_count_per_pe},{s}] x V[{s},{args.head_dim}]",
                "per_pe": f"causal probabilities <= {max_causal_scores_per_pe}",
                "compute_us": split_attention["sv"]["compute_us"],
                "communication_us": split_attention["sv"]["communication_us"],
                "dram_load_us": split_attention["sv"]["dram_load_us"],
                "dram_store_us": split_attention["sv"]["dram_store_us"],
                "e2e_conservative_us": split_attention["sv"]["conservative_us"],
                "e2e_overlap_us": split_attention["sv"]["overlap_us"],
            },
        ]
    else:
        attention_rows = [
            {
                "stage": "MHA causal attention",
                "matrix": f"TP-local {q_heads_tp} Q heads, {kv_heads_tp} KV head, causal S={s}",
                "per_pe": mha_per_pe,
                "compute_us": mha_compute_us,
                "communication_us": mha_comm_us,
                "dram_load_us": mha_q_input_us + mha_boundary_load_us + mha_load_us,
                "dram_store_us": mha_remote_store_us + mha_output_store_us,
                "e2e_conservative_us": mha_conservative_us,
                "e2e_overlap_us": mha_overlap_us,
            }
        ]

    moe_gate_conservative_us = (
        moe_input_load_us + moe_input_bcast_us
        + serial_moe["waves"] * serial_moe["gate_up_conservative_us"]
    )
    moe_gate_overlap_us = (
        moe_input_load_us + moe_input_bcast_us
        + serial_moe["waves"] * serial_moe["gate_up_overlap_us"]
    )
    moe_down_conservative_us = (
        serial_moe["waves"] * serial_moe["down_conservative_us"]
        + moe_down_output_reload_us + moe_output_comm_us + moe_output_store_us
    )
    moe_down_overlap_us = (
        serial_moe["waves"] * serial_moe["down_overlap_us"]
        + max(moe_down_output_reload_us, moe_output_comm_us) + moe_output_store_us
    )
    if moe_split:
        moe_rows = [
            {
                "stage": "MoE Gate/Up",
                "matrix": f"{ep_local_experts} experts x 2x[{tokens_per_expert},{args.hidden_size}]x[{args.hidden_size},{local_moe_intermediate}]",
                "per_pe": moe_per_pe,
                "compute_us": (serial_moe["gate_up_compute_us"] + serial_moe["swiglu_compute_us"]) * serial_moe["waves"],
                "communication_us": moe_input_bcast_us + serial_moe["gate_up_to_down_comm_us"] * serial_moe["waves"],
                "dram_load_us": moe_input_load_us + serial_moe["gate_up_load_us"] * serial_moe["waves"],
                "dram_store_us": serial_moe["gate_up_output_store_us"] * serial_moe["waves"],
                "e2e_conservative_us": moe_gate_conservative_us,
                "e2e_overlap_us": moe_gate_overlap_us,
            },
            {
                "stage": "MoE Down",
                "matrix": f"{ep_local_experts} experts x [{tokens_per_expert},{local_moe_intermediate}]x[{local_moe_intermediate},{args.hidden_size}]",
                "per_pe": moe_per_pe,
                "compute_us": serial_moe["down_compute_us"] * serial_moe["waves"],
                "communication_us": moe_output_comm_us + serial_moe["down_reduce_comm_us"] * serial_moe["waves"],
                "dram_load_us": (
                    (serial_moe["gate_up_output_load_us"] + serial_moe["down_load_us"]
                     + serial_moe["down_output_load_us"]) * serial_moe["waves"]
                ),
                "dram_store_us": serial_moe["down_output_store_us"] * serial_moe["waves"] + moe_output_store_us,
                "e2e_conservative_us": moe_down_conservative_us,
                "e2e_overlap_us": moe_down_overlap_us,
            },
        ]
    else:
        moe_rows = [
            {
                "stage": "MoE gate/up/down serial (o1)",
                "matrix": (
                    f"{ep_local_experts} experts x "
                    f"(2x[{tokens_per_expert},{args.hidden_size}]x[{args.hidden_size},{local_moe_intermediate}] + "
                    f"[{tokens_per_expert},{local_moe_intermediate}]x[{local_moe_intermediate},{args.hidden_size}])"
                ),
                "per_pe": moe_per_pe,
                "compute_us": serial_moe["compute_us"] * serial_moe["waves"],
                "communication_us": moe_comm_us,
                "dram_load_us": (
                    moe_input_load_us
                    + (serial_moe["dram_load_us"] + serial_moe["down_output_load_us"]) * serial_moe["waves"]
                ),
                "dram_store_us": serial_moe["dram_store_us"] * serial_moe["waves"] + moe_output_store_us,
                "e2e_conservative_us": moe_conservative_us,
                "e2e_overlap_us": moe_overlap_us,
            }
        ]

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
        *attention_rows,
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
        *moe_rows,
        {
            "stage": "MoE output LayerNorm",
            "matrix": f"hidden[{s},{args.hidden_size}] first-row chunks",
            "per_pe": f"[{s},{hidden_chunk}] on first-row PE",
            "compute_us": moe_ln_compute_us,
            "communication_us": moe_ln_comm_us,
            "dram_load_us": moe_ln_load_us,
            "dram_store_us": moe_ln_store_us,
            "e2e_conservative_us": moe_ln_conservative_us,
            "e2e_overlap_us": moe_ln_overlap_us,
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
    if o2:
        rows = [rows[0], attention_rows[0], *moe_rows, rows[-2], rows[-1]]

    attention_region_conservative_us = (
        qkv_attn_proj_conservative_us
        if o2
        else initial_ln_conservative_us
        + qkv_conservative_us
        + mha_conservative_us
        + oproj_conservative_us
        + oproj_ln_conservative_us
    )
    attention_region_overlap_us = (
        qkv_attn_proj_overlap_us
        if o2
        else initial_ln_overlap_us
        + qkv_overlap_us
        + mha_overlap_us
        + oproj_overlap_us
        + oproj_ln_overlap_us
    )

    summary = {
        "embedding_conservative_us": embedding_conservative_us,
        "embedding_overlap_us": embedding_overlap_us,
        "embedding_dram_load_us": embedding_load_us,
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
        "qkv_attn_proj_conservative_us": qkv_attn_proj_conservative_us,
        "qkv_attn_proj_overlap_us": qkv_attn_proj_overlap_us,
        "qkv_attn_proj_removed_boundary_us": qkv_attn_proj_removed_boundary_us,
        "qkv_attn_proj_local_kv_spill_us": o2_local_kv_spill_us,
        "mha_oproj_ln_conservative_us": mha_conservative_us + oproj_conservative_us + oproj_ln_conservative_us,
        "mha_oproj_ln_overlap_us": mha_overlap_us + oproj_overlap_us + oproj_ln_overlap_us,
        "moe_serial_conservative_us": moe_conservative_us,
        "moe_serial_overlap_us": moe_overlap_us,
        "moe_gate_conservative_us": moe_gate_conservative_us,
        "moe_gate_overlap_us": moe_gate_overlap_us,
        "moe_down_conservative_us": moe_down_conservative_us,
        "moe_down_overlap_us": moe_down_overlap_us,
        "moe_ln_conservative_us": moe_ln_conservative_us,
        "moe_ln_overlap_us": moe_ln_overlap_us,
        "lm_head_conservative_us": lm_head_conservative_us,
        "lm_head_overlap_us": lm_head_overlap_us,
        "e2e_serial_conservative_us": (
            embedding_conservative_us
            + attention_region_conservative_us
            + moe_conservative_us
            + moe_ln_conservative_us
            + lm_head_conservative_us
        ),
        "e2e_serial_overlap_us": (
            embedding_overlap_us
            + attention_region_overlap_us
            + moe_overlap_us
            + moe_ln_overlap_us
            + lm_head_overlap_us
        ),
        "initial_layernorm_compute_us": initial_ln_compute_us,
        "initial_layernorm_comm_us": initial_ln_comm_us,
        "initial_layernorm_input_load_us": initial_ln_input_us,
        "initial_layernorm_param_load_us": initial_ln_param_us,
        "initial_layernorm_output_store_us": initial_ln_store_us,
        "qkv_compute_us": qkv_compute_us,
        "qkv_comm_us": qkv_comm_us,
        "qkv_input_load_us": qkv_input_us,
        "qkv_weight_load_us": qkv_weight_us,
        "qkv_output_store_us": qkv_store_us,
        "qkv_input_comm_us": format_us(sum_latency(qkv_input_comm)),
        "qkv_output_comm_us": format_us(sum_latency(qkv_output_comm)),
        "mha_compute_us": mha_compute_us,
        "mha_comm_us": mha_comm_us,
        "mha_q_input_load_us": mha_q_input_us,
        "mha_kv_boundary_load_us": mha_boundary_load_us,
        "mha_kv_full_load_us": mha_load_us,
        "mha_kv_remote_store_us": mha_remote_store_us,
        "mha_output_store_us": mha_output_store_us,
        "oproj_compute_us": oproj_compute_us,
        "oproj_comm_us": oproj_comm_us,
        "oproj_weight_load_us": oproj_weight_load_us,
        "oproj_input_load_us": oproj_input_load_us,
        "oproj_output_store_us": oproj_store_us,
        "oproj_input_comm_us": format_us(sum_latency(oproj_input_comm)),
        "oproj_output_comm_us": format_us(sum_latency(oproj_output_comm)),
        "layernorm_compute_us": ln_compute_us,
        "post_attention_layernorm_comm_us": oproj_ln_comm_us,
        "post_attention_layernorm_output_bcast_us": oproj_ln_output_bcast_us,
        "post_attention_layernorm_input_load_us": oproj_ln_input_us,
        "post_attention_layernorm_param_load_us": oproj_ln_param_us,
        "post_attention_layernorm_output_store_us": oproj_ln_store_us,
        "moe_input_load_us": moe_input_load_us,
        "moe_input_bcast_us": moe_input_bcast_us,
        "moe_down_output_reload_us": moe_down_output_reload_us,
        "moe_output_comm_us": moe_output_comm_us,
        "moe_output_store_us": moe_output_store_us,
        "moe_input_overlap_extra_us": moe_input_overlap_extra_us,
        "moe_layernorm_compute_us": moe_ln_compute_us,
        "moe_layernorm_comm_us": moe_ln_comm_us,
        "moe_layernorm_input_load_us": moe_ln_input_us,
        "moe_layernorm_param_load_us": moe_ln_param_us,
        "moe_layernorm_output_store_us": moe_ln_store_us,
        "lm_head_compute_us": lm_head_compute_us,
        "lm_head_comm_us": lm_head_comm_us,
        "lm_head_input_load_us": lm_head_input_us,
        "lm_head_weight_load_us": lm_head_weight_us,
        "lm_head_output_store_us": lm_head_store_us,
        "lm_head_input_bcast_us": format_us(lm_head_input_bcast.latency_ns),
        "lm_head_row_reduce_us": format_us(lm_head_row_reduce.latency_ns),
        "mha_causal_scores_per_head": causal_scores,
        "mha_q_scatter_us": format_us(sum_latency(mha_q_comm)),
        "mha_kv_broadcast_us": format_us(sum_latency(mha_kv_comm)),
        "mha_kv_row_allgather_us": format_us(sum_latency(mha_kv_comm[:2])),
        "mha_kv_column_broadcast_us": format_us(sum_latency(mha_kv_comm[2:])),
        "mha_output_gather_us": format_us(sum_latency(mha_output_comm)),
    }
    if split_attention is not None:
        summary.update(
            {
                "qk_compute_us": qk_compute_us,
                "qk_comm_us": split_attention["qk"]["communication_us"],
                "qk_q_input_load_us": qk_q_input_us,
                "qk_k_input_load_us": qk_k_input_us,
                "qk_k_full_load_us": qk_k_full_load_us,
                "qk_k_remote_store_us": qk_remote_store_us,
                "qk_output_store_us": qk_store_us,
                "softmax_compute_us": softmax_compute_us,
                "softmax_input_load_us": softmax_input_us,
                "softmax_output_store_us": softmax_store_us,
                "sv_compute_us": sv_compute_us,
                "sv_comm_us": split_attention["sv"]["communication_us"],
                "sv_probability_input_load_us": sv_probability_input_us,
                "sv_v_input_load_us": sv_v_input_us,
                "sv_v_full_load_us": sv_v_full_load_us,
                "sv_v_remote_store_us": sv_remote_store_us,
                "sv_output_store_us": sv_store_us,
            }
        )

    moe_dram = {(item.label, item.operation): item for item in serial_moe["dram"]}

    def boundary_row(producer, store, consumer, loads, *, count=1):
        load_bytes = sum(item.bytes for item in loads)
        if store.bytes != load_bytes:
            raise RuntimeError(
                f"{producer} -> {consumer}: stored {store.bytes} bytes but reloads {load_bytes} bytes"
            )
        return {
            "producer": producer,
            "count": count,
            "output_mib": mib(store.bytes * count),
            "store_us": format_us(store.latency_ns * count),
            "consumer": consumer,
            "reload_us": format_us(sum(item.latency_ns for item in loads) * count),
        }

    if o2:
        dram_boundaries = [
            boundary_row(
                "Token embedding",
                dram[("qwen3_embedding_output", "store")],
                "QKV_ATTN_PROJ",
                [dram[("qwen3_initial_ln_input", "load")]],
            ),
            boundary_row(
                "QKV_ATTN_PROJ",
                dram[("qwen3_oproj_ln_output", "store")],
                "MoE Gate/Up",
                [dram[("qwen3_moe_input", "load")]],
            ),
        ]
    else:
        dram_boundaries = [
            boundary_row(
                "Token embedding",
                dram[("qwen3_embedding_output", "store")],
                "Initial LayerNorm",
                [dram[("qwen3_initial_ln_input", "load")]],
            ),
            boundary_row(
                "Initial LayerNorm",
                dram[("qwen3_initial_ln_output", "store")],
                "QKV",
                [dram[("qwen3_qkv_input", "load")]],
            ),
        ]
    if baseline:
        dram_boundaries.extend(
            [
                boundary_row(
                    "QKV",
                    dram[("qwen3_qkv_output", "store")],
                    "Q x K^T / S x V",
                    [
                        dram[("qwen3_baseline_qk_q_input", "load")],
                        dram[("qwen3_baseline_qk_k_input", "load")],
                        dram[("qwen3_baseline_sv_v_input", "load")],
                    ],
                ),
                boundary_row(
                    "Q x K^T",
                    dram[("qwen3_baseline_qk_scores", "store")],
                    "Softmax",
                    [dram[("qwen3_baseline_softmax_scores", "load")]],
                ),
                boundary_row(
                    "Softmax",
                    dram[("qwen3_baseline_softmax_probs", "store")],
                    "S x V",
                    [dram[("qwen3_baseline_sv_probs", "load")]],
                ),
            ]
        )
        attention_producer = "S x V"
    elif not o2:
        dram_boundaries.append(
            boundary_row(
                "QKV",
                dram[("qwen3_qkv_output", "store")],
                "MHA",
                [
                    dram[("qwen3_mha_q_input", "load")],
                    dram[("qwen3_mha_kv_slice", "load")],
                ],
            )
        )
        attention_producer = "MHA"
    if not o2:
        dram_boundaries.extend(
            [
            boundary_row(
                attention_producer,
                dram[("qwen3_mha_output", "store")],
                "Output Projection",
                [dram[("qwen3_oproj_input", "load")]],
            ),
            boundary_row(
                "Output Projection",
                dram[("qwen3_oproj_output", "store")],
                "Post-attention LayerNorm",
                [dram[("qwen3_oproj_ln_input", "load")]],
            ),
            boundary_row(
                "Post-attention LayerNorm",
                dram[("qwen3_oproj_ln_output", "store")],
                "MoE Gate/Up",
                [dram[("qwen3_moe_input", "load")]],
            ),
            ]
        )
    if moe_split:
        dram_boundaries.append(
            boundary_row(
                "MoE Gate/Up (per expert)",
                moe_dram[("qwen3_moe_serial_gate_up_output", "store")],
                "MoE Down",
                [moe_dram[("qwen3_moe_serial_gate_up_output", "load")]],
                count=serial_moe["waves"],
            )
        )
    dram_boundaries.extend(
        [
            boundary_row(
                "MoE Down (per expert)",
                moe_dram[("qwen3_moe_serial_down_output", "store")],
                "MoE output recombination",
                [moe_dram[("qwen3_moe_serial_down_output", "load")]],
                count=serial_moe["waves"],
            ),
            boundary_row(
                "MoE output recombination",
                dram[("qwen3_moe_output", "store")],
                "MoE output LayerNorm",
                [dram[("qwen3_moe_ln_input", "load")]],
            ),
            boundary_row(
                "MoE output LayerNorm",
                dram[("qwen3_moe_ln_output", "store")],
                "LM Head",
                [dram[("qwen3_lm_head_input", "load")]],
            ),
        ]
    )
    lm_head_output = dram[("qwen3_lm_head_output", "store")]
    dram_boundaries.append(
        {
            "producer": "LM Head",
            "count": 1,
            "output_mib": mib(lm_head_output.bytes),
            "store_us": format_us(lm_head_output.latency_ns),
            "consumer": "Final logits",
            "reload_us": 0.0,
        }
    )
    o2_fusion_savings = []
    if o2:
        fusion_specs = [
            (
                "LayerNorm1 -> QKV",
                dram[("qwen3_initial_ln_output", "store")],
                [dram[("qwen3_qkv_input", "load")]],
            ),
            (
                "QKV -> Attention",
                dram[("qwen3_qkv_output", "store")],
                [
                    dram[("qwen3_mha_q_input", "load")],
                    dram[("qwen3_mha_kv_slice", "load")],
                ],
            ),
            (
                "Attention -> Output Projection",
                dram[("qwen3_mha_output", "store")],
                [dram[("qwen3_oproj_input", "load")]],
            ),
            (
                "Output Projection -> LayerNorm2",
                dram[("qwen3_oproj_output", "store")],
                [dram[("qwen3_oproj_ln_input", "load")]],
            ),
        ]
        for boundary, store, loads in fusion_specs:
            load_bytes = sum(item.bytes for item in loads)
            if store.bytes != load_bytes:
                raise RuntimeError(
                    f"{boundary}: fusion removes {store.bytes} stored bytes but "
                    f"{load_bytes} reloaded bytes"
                )
            store_us = format_us(store.latency_ns)
            reload_us = format_us(sum(item.latency_ns for item in loads))
            o2_store_us = (
                format_us(dram[("qwen3_o2_mha_local_kv_spill", "store")].latency_ns)
                if boundary == "QKV -> Attention"
                else 0.0
            )
            o2_fusion_savings.append(
                {
                    "boundary": boundary,
                    "tensor_mib": mib(store.bytes),
                    "o1_store_us": store_us,
                    "o1_reload_us": reload_us,
                    "o2_store_us": o2_store_us,
                    "o2_reload_us": 0.0,
                    "saved_us": fmt_us(store_us + reload_us - o2_store_us),
                }
            )
    return {
        "dimensions": dims,
        "table": rows,
        "dram": dram_results,
        "communication": comm,
        "moe_serial": serial_moe,
        "summary": summary,
        "dram_boundaries": dram_boundaries,
        "mode": args.mode,
        "split_attention": split_attention,
        "baseline_softmax_precision": baseline_softmax_precision,
        "o2_fusion_savings": o2_fusion_savings,
        "model_name": args.model_name,
        "model_type": args.model_type,
        "prefill_mapping": args.prefill_mapping,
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
    dram = {(item.label, item.operation): item for item in prefill["dram"]}
    serial_moe = prefill["moe_serial"]
    moe_dram = {(item.label, item.operation): item for item in serial_moe["dram"]}
    lm_vocab_chunk = dim["lm_vocab_chunk"]
    token_mapping = prefill["prefill_mapping"] == "token"
    baseline = prefill["mode"] == "baseline"
    o2 = prefill["mode"] == "o2"
    moe_split = baseline or o2

    if token_mapping:
        qkv_choice = choose_gemm_tile(
            "QKV fused projection",
            dim["tokens_per_pe"],
            dim["hidden_size"],
            dim["qkv_tp_out"],
            dram[("qwen3_qkv_weight", "load")].bytes,
            summary["qkv_compute_us"],
            summary["qkv_weight_load_us"],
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
            dim["hidden_chunk"],
            dim["qkv_chunk"],
            dram[("qwen3_qkv_weight", "load")].bytes,
            summary["qkv_compute_us"],
            summary["qkv_weight_load_us"],
            limit_bytes,
            "LN output from first column，weight tile resident/stream，Q/K/V output staging",
            tile_overhead_us=args.tile_control_overhead_us,
            bank_efficiency=args.sram_bank_efficiency,
            keep_full_weight=True,
        )

    if baseline:
        qk_choice = choose_attention_subop_tile(
            "Q x K^T",
            "qk",
            dim["query_tokens_per_pe_max"],
            dim["seq_len"],
            dim["head_dim"],
            summary["qk_compute_us"],
            summary["qk_k_full_load_us"],
            dram[("qwen3_baseline_qk_k_full", "load")].bytes,
            limit_bytes,
            tile_overhead_us=args.tile_control_overhead_us,
            bank_efficiency=args.sram_bank_efficiency,
        )
        sv_choice = choose_attention_subop_tile(
            "S x V",
            "sv",
            dim["query_tokens_per_pe_max"],
            dim["seq_len"],
            dim["head_dim"],
            summary["sv_compute_us"],
            summary["sv_v_full_load_us"],
            dram[("qwen3_baseline_sv_v_full", "load")].bytes,
            limit_bytes,
            tile_overhead_us=args.tile_control_overhead_us,
            bank_efficiency=args.sram_bank_efficiency,
        )
        attention_choice = None
    else:
        attention_choice = choose_attention_tile(
            dim["query_tokens_per_pe_max"],
            dim["seq_len"],
            dim["head_dim"],
            summary["mha_compute_us"],
            summary["mha_kv_full_load_us"],
            dram[("qwen3_mha_kv_full" if token_mapping else "qwen3_mha_kv_slice", "load")].bytes,
            limit_bytes,
            tile_overhead_us=args.tile_control_overhead_us,
            bank_efficiency=args.sram_bank_efficiency,
        )

    if token_mapping:
        oproj_choice = choose_gemm_mkn_tile(
            "Output projection",
            dim["tokens_per_pe"],
            dim["local_attention_dim"],
            dim["hidden_size"],
            dram[("qwen3_oproj_weight", "load")].bytes,
            dram[("qwen3_oproj_input", "load")].bytes,
            summary["oproj_compute_us"],
            summary["oproj_weight_load_us"],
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
            dim["attn_chunk"],
            dim["hidden_chunk"],
            dram[("qwen3_oproj_weight", "load")].bytes,
            summary["oproj_compute_us"],
            summary["oproj_weight_load_us"]
            + (0.0 if o2 else summary["oproj_input_load_us"]),
            limit_bytes,
            "output projection weight resident，attention output 按 token tile 流入",
            tile_overhead_us=args.tile_control_overhead_us,
            bank_efficiency=args.sram_bank_efficiency,
            keep_full_weight=True,
        )

    gate_choice = choose_gemm_tile(
        "MoE gate/up projection",
        dim["tokens_per_expert_per_pe"] if token_mapping else dim["tokens_per_expert"],
        dim["hidden_size"] if token_mapping else dim["hidden_chunk"],
        dim["local_moe_intermediate"] if token_mapping else dim["expert_intermediate_chunk"],
        moe_dram[("qwen3_moe_serial_gate_up_weight", "load")].bytes,
        serial_moe["gate_up_compute_us"],
        serial_moe["gate_up_load_us"],
        limit_bytes,
        "gate/up 两套 expert weight 按 K tile 双缓冲，SwiGLU input/output tile staged",
        tile_overhead_us=args.tile_control_overhead_us,
        bank_efficiency=args.sram_bank_efficiency,
        projections=2,
    )

    down_choice = choose_gemm_tile(
        "MoE down projection",
        dim["tokens_per_expert_per_pe"] if token_mapping else dim["tokens_per_expert"],
        dim["local_moe_intermediate"] if token_mapping else dim["expert_intermediate_chunk"],
        dim["hidden_size"] if token_mapping else dim["hidden_chunk"],
        moe_dram[("qwen3_moe_serial_down_weight", "load")].bytes,
        serial_moe["down_compute_us"],
        serial_moe["down_load_us"],
        limit_bytes,
        "down expert weight 按 K tile 双缓冲，输出 tile staged",
        tile_overhead_us=args.tile_control_overhead_us,
        bank_efficiency=args.sram_bank_efficiency,
    )
    lm_head_choice = choose_gemm_tile(
        "LM head",
        dim["seq_len"],
        dim["hidden_chunk"],
        lm_vocab_chunk,
        dram[("qwen3_lm_head_weight", "load")].bytes,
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
    qkv_sram_us = (
        summary["qkv_input_load_us"]
        + max(summary["qkv_comm_us"], qkv_choice.pipelined_us)
        + summary["qkv_output_store_us"]
    )
    if baseline:
        if token_mapping:
            qk_capacity_comm_us = summary["qk_comm_us"]
            sv_capacity_comm_us = summary["sv_comm_us"]
        else:
            qk_capacity_comm_us = summary["qk_comm_us"] * qk_choice.dram_read_passes
            sv_capacity_comm_us = summary["sv_comm_us"] * sv_choice.dram_read_passes
        qk_sram_us = (
            summary["qk_q_input_load_us"]
            + summary["qk_k_input_load_us"]
            + qk_capacity_comm_us
            + summary["qk_k_remote_store_us"]
            + qk_choice.pipelined_us
            + summary["qk_output_store_us"]
        )
        softmax_sram_us = (
            summary["softmax_input_load_us"]
            + summary["softmax_compute_us"]
            + summary["softmax_output_store_us"]
        )
        sv_sram_us = (
            summary["sv_probability_input_load_us"]
            + summary["sv_v_input_load_us"]
            + sv_capacity_comm_us
            + summary["sv_v_remote_store_us"]
            + sv_choice.pipelined_us
            + summary["sv_output_store_us"]
        )
        mha_sram_us = qk_sram_us + softmax_sram_us + sv_sram_us
        mha_capacity_comm_us = qk_capacity_comm_us + sv_capacity_comm_us
    else:
        mha_fixed_comm_us = summary["mha_q_scatter_us"] + summary["mha_output_gather_us"]
        if token_mapping:
            mha_capacity_comm_us = mha_fixed_comm_us + summary["mha_kv_broadcast_us"]
        else:
            mha_capacity_comm_us = (
                mha_fixed_comm_us
                + summary["mha_kv_broadcast_us"] * attention_choice.dram_read_passes
            )
        mha_sram_us = (
            summary["mha_q_input_load_us"]
            + summary["mha_kv_boundary_load_us"]
            + mha_capacity_comm_us
            + summary["mha_kv_remote_store_us"]
            + attention_choice.pipelined_us
            + summary["mha_output_store_us"]
        )
    oproj_sram_us = (
        summary["oproj_input_load_us"]
        + max(summary["oproj_comm_us"], oproj_choice.pipelined_us)
        + summary["oproj_output_store_us"]
    )
    post_attn_ln_sram_us = summary["oproj_ln_overlap_us"]

    qkv_attn_proj_sram_removed_boundary_us = (
        summary["initial_layernorm_output_store_us"]
        + summary["qkv_input_load_us"]
        + summary["qkv_output_store_us"]
        + summary["mha_q_input_load_us"]
        + summary["mha_kv_boundary_load_us"]
        + summary["mha_output_store_us"]
        + summary["oproj_input_load_us"]
        + summary["oproj_output_store_us"]
        + summary["post_attention_layernorm_input_load_us"]
    )
    qkv_attn_proj_sram_us = (
        initial_ln_sram_us
        + qkv_sram_us
        + mha_sram_us
        + oproj_sram_us
        + post_attn_ln_sram_us
        - qkv_attn_proj_sram_removed_boundary_us
        + summary["qkv_attn_proj_local_kv_spill_us"]
    )

    down_compute_tail_us = max(0.0, down_choice.pipelined_us - down_choice.dram_load_us)
    moe_input_bcast_us = summary["moe_input_bcast_us"]
    gate_boundary_store_us = serial_moe["gate_up_output_store_us"] if moe_split else 0.0
    gate_boundary_load_us = serial_moe["gate_up_output_load_us"] if moe_split else 0.0
    gate_per_expert_sram_us = (
        gate_choice.pipelined_us
        + serial_moe["gate_up_to_down_comm_us"]
        + serial_moe["swiglu_compute_us"]
        + gate_boundary_store_us
    )
    down_per_expert_sram_us = (
        gate_boundary_load_us
        + down_choice.pipelined_us
        + max(serial_moe["down_reduce_comm_us"], serial_moe["down_output_store_us"])
    )
    if moe_split or token_mapping:
        moe_per_expert_sram_us = gate_per_expert_sram_us + down_per_expert_sram_us
    else:
        moe_per_expert_sram_us = (
            gate_choice.pipelined_us
            + serial_moe["swiglu_compute_us"]
            + max(serial_moe["gate_up_to_down_comm_us"], down_choice.dram_load_us)
            + down_compute_tail_us
            + max(serial_moe["down_reduce_comm_us"], serial_moe["down_output_store_us"])
        )
    moe_first_expert_sram_us = (
        moe_per_expert_sram_us + max(0.0, moe_input_bcast_us - gate_choice.pipelined_us)
    )
    moe_sram_us = (
        summary["moe_input_load_us"]
        + moe_first_expert_sram_us
        + (serial_moe["waves"] - 1) * moe_per_expert_sram_us
        + max(summary["moe_down_output_reload_us"], summary["moe_output_comm_us"])
        + summary["moe_output_store_us"]
    )
    moe_gate_stage_sram_us = (
        summary["moe_input_load_us"] + moe_input_bcast_us
        + serial_moe["waves"] * gate_per_expert_sram_us
    )
    moe_down_stage_sram_us = (
        serial_moe["waves"] * down_per_expert_sram_us
        + max(summary["moe_down_output_reload_us"], summary["moe_output_comm_us"])
        + summary["moe_output_store_us"]
    )
    moe_ln_sram_us = summary["moe_ln_overlap_us"]
    lm_head_sram_us = (
        summary["lm_head_input_load_us"]
        + max(summary["lm_head_comm_us"], lm_head_choice.pipelined_us)
        + summary["lm_head_output_store_us"]
    )

    def make_choice_metric(
        choice,
        communication_us,
        communication_detail,
        *,
        input_load_us=0.0,
        input_load_bytes=0,
        output_store_us=0.0,
        output_store_bytes=0,
        overlap_us=None,
        bottleneck=None,
    ):
        components = {
            "tile pipeline": choice.pipelined_us,
            "communication": communication_us,
        }
        return {
            "input_load_us": fmt_us(input_load_us),
            "input_load_mib": mib(input_load_bytes),
            "capacity_read_mib": mib(choice.streamed_bytes),
            "total_read_mib": mib(input_load_bytes + choice.streamed_bytes),
            "communication_us": fmt_us(communication_us),
            "communication_detail": communication_detail,
            "output_store_us": fmt_us(output_store_us),
            "output_store_mib": mib(output_store_bytes),
            "overlap_us": fmt_us(
                input_load_us + max(components.values()) + output_store_us
                if overlap_us is None else overlap_us
            ),
            "bottleneck": bottleneck or max(components, key=components.get),
        }

    qkv_comm_detail = (
        f'feature-to-token transpose {summary["qkv_input_comm_us"]:.6f}'
        if token_mapping
        else (
            f'input row broadcast {summary["qkv_input_comm_us"]:.6f} + '
            f'output column reduce {summary["qkv_output_comm_us"]:.6f}'
        )
    )
    oproj_comm_detail = (
        f'token-to-feature transpose {summary["oproj_output_comm_us"]:.6f}'
        if token_mapping
        else (
            f'input row broadcast {summary["oproj_input_comm_us"]:.6f} + '
            f'output column reduce {summary["oproj_output_comm_us"]:.6f}'
        )
    )
    choice_metrics = {
        qkv_choice.stage: make_choice_metric(
            qkv_choice,
            summary["qkv_comm_us"],
            qkv_comm_detail,
            input_load_us=0.0 if o2 else summary["qkv_input_load_us"],
            input_load_bytes=0 if o2 else dram[("qwen3_qkv_input", "load")].bytes,
            output_store_us=(
                summary["qkv_attn_proj_local_kv_spill_us"]
                if o2 else summary["qkv_output_store_us"]
            ),
            output_store_bytes=(
                dram[("qwen3_o2_mha_local_kv_spill", "store")].bytes
                if o2 else dram[("qwen3_qkv_output", "store")].bytes
            ),
            overlap_us=(
                max(summary["qkv_comm_us"], qkv_choice.pipelined_us)
                if o2 else qkv_sram_us
            ),
        ),
        oproj_choice.stage: make_choice_metric(
            oproj_choice,
            summary["oproj_comm_us"],
            oproj_comm_detail,
            input_load_us=0.0 if o2 else summary["oproj_input_load_us"],
            input_load_bytes=0 if o2 else dram[("qwen3_oproj_input", "load")].bytes,
            output_store_us=0.0 if o2 else summary["oproj_output_store_us"],
            output_store_bytes=0 if o2 else dram[("qwen3_oproj_output", "store")].bytes,
            overlap_us=(
                max(summary["oproj_comm_us"], oproj_choice.pipelined_us)
                if o2 else oproj_sram_us
            ),
        ),
        gate_choice.stage: make_choice_metric(
            gate_choice,
            serial_moe["gate_up_to_down_comm_us"],
            (
                f'per-expert internal transfer {serial_moe["gate_up_to_down_comm_us"]:.6f}; '
                f'one-time routed input {summary["moe_input_bcast_us"]:.6f} is reported separately'
            ),
            output_store_us=serial_moe["gate_up_output_store_us"],
            output_store_bytes=(
                moe_dram[("qwen3_moe_serial_gate_up_output", "store")].bytes
                if moe_split else 0
            ),
            overlap_us=gate_per_expert_sram_us,
        ),
        down_choice.stage: make_choice_metric(
            down_choice,
            serial_moe["down_reduce_comm_us"],
            (
                f'per-expert output reduce {serial_moe["down_reduce_comm_us"]:.6f}; '
                f'one-time routed output {summary["moe_output_comm_us"]:.6f} is reported separately'
            ),
            input_load_us=gate_boundary_load_us,
            input_load_bytes=(
                moe_dram[("qwen3_moe_serial_gate_up_output", "load")].bytes
                if moe_split else 0
            ),
            output_store_us=serial_moe["down_output_store_us"],
            output_store_bytes=moe_dram[("qwen3_moe_serial_down_output", "store")].bytes,
            overlap_us=down_per_expert_sram_us,
        ),
        lm_head_choice.stage: make_choice_metric(
            lm_head_choice,
            summary["lm_head_comm_us"],
            (
                f'input column broadcast {summary["lm_head_input_bcast_us"]:.6f} + '
                f'vocab row reduce {summary["lm_head_row_reduce_us"]:.6f}'
            ),
            input_load_us=summary["lm_head_input_load_us"],
            input_load_bytes=dram[("qwen3_lm_head_input", "load")].bytes,
            output_store_us=summary["lm_head_output_store_us"],
            output_store_bytes=dram[("qwen3_lm_head_output", "store")].bytes,
            overlap_us=lm_head_sram_us,
        ),
    }
    if baseline:
        choice_metrics[qk_choice.stage] = make_choice_metric(
            qk_choice,
            qk_capacity_comm_us,
            "one-time K all-gather then capacity-induced local K rescans" if token_mapping else "Q scatter plus repeated K distribution",
            input_load_us=summary["qk_q_input_load_us"] + summary["qk_k_input_load_us"],
            input_load_bytes=(
                dram[("qwen3_baseline_qk_q_input", "load")].bytes
                + dram[("qwen3_baseline_qk_k_input", "load")].bytes
            ),
            output_store_us=summary["qk_k_remote_store_us"] + summary["qk_output_store_us"],
            output_store_bytes=(
                (dram[("qwen3_baseline_qk_k_remote", "store")].bytes if token_mapping else 0)
                + dram[("qwen3_baseline_qk_scores", "store")].bytes
            ),
            overlap_us=qk_sram_us,
            bottleneck="materialized QK pipeline",
        )
        choice_metrics[sv_choice.stage] = make_choice_metric(
            sv_choice,
            sv_capacity_comm_us,
            "one-time V all-gather then capacity-induced local V rescans" if token_mapping else "repeated V distribution plus output gather",
            input_load_us=summary["sv_probability_input_load_us"] + summary["sv_v_input_load_us"],
            input_load_bytes=(
                dram[("qwen3_baseline_sv_probs", "load")].bytes
                + dram[("qwen3_baseline_sv_v_input", "load")].bytes
            ),
            output_store_us=summary["sv_v_remote_store_us"] + summary["sv_output_store_us"],
            output_store_bytes=(
                (dram[("qwen3_baseline_sv_v_remote", "store")].bytes if token_mapping else 0)
                + dram[("qwen3_mha_output", "store")].bytes
            ),
            overlap_us=sv_sram_us,
            bottleneck="materialized SV pipeline",
        )
    else:
        mha_comm_detail = (
            f'one-time 16-PE K/V all-gather {summary["mha_kv_broadcast_us"]:.6f}'
            if token_mapping
            else (
                f'Q scatter {summary["mha_q_scatter_us"]:.6f} + '
                f'K/V distribution {summary["mha_kv_broadcast_us"]:.6f} x '
                f'{attention_choice.dram_read_passes:.3f} + output gather '
                f'{summary["mha_output_gather_us"]:.6f}'
            )
        )
        choice_metrics[attention_choice.stage] = make_choice_metric(
            attention_choice,
            mha_capacity_comm_us,
            mha_comm_detail,
            input_load_us=(
                0.0
                if o2
                else summary["mha_q_input_load_us"] + summary["mha_kv_boundary_load_us"]
            ),
            input_load_bytes=(
                0
                if o2
                else dram[("qwen3_mha_q_input", "load")].bytes
                + dram[("qwen3_mha_kv_slice", "load")].bytes
            ),
            output_store_us=(
                summary["mha_kv_remote_store_us"]
                + (0.0 if o2 else summary["mha_output_store_us"])
            ),
            output_store_bytes=(
                (dram[("qwen3_mha_kv_remote", "store")].bytes if token_mapping else 0)
                + (0 if o2 else dram[("qwen3_mha_output", "store")].bytes)
            ),
            overlap_us=(
                mha_sram_us
                - summary["mha_q_input_load_us"]
                - summary["mha_kv_boundary_load_us"]
                - summary["mha_output_store_us"]
                if o2 else mha_sram_us
            ),
            bottleneck="local K/V rescan pipeline" if token_mapping else None,
        )

    timing = {
        "embedding_conservative_us": summary["embedding_conservative_us"],
        "initial_ln_conservative_us": 0.0 if o2 else summary["initial_ln_conservative_us"],
        "qkv_conservative_us": 0.0 if o2 else summary["qkv_conservative_us"],
        "mha_conservative_us": (
            summary["qkv_attn_proj_conservative_us"] if o2 else summary["mha_conservative_us"]
        ),
        "oproj_conservative_us": 0.0 if o2 else summary["oproj_conservative_us"],
        "post_attn_ln_conservative_us": 0.0 if o2 else summary["oproj_ln_conservative_us"],
        "moe_conservative_us": summary["moe_serial_conservative_us"],
        "moe_ln_conservative_us": summary["moe_ln_conservative_us"],
        "lm_head_conservative_us": summary["lm_head_conservative_us"],
        "baseline_conservative_us": summary["e2e_serial_conservative_us"],
        "embedding_step7_overlap_us": summary["embedding_overlap_us"],
        "initial_ln_step7_overlap_us": 0.0 if o2 else summary["initial_ln_overlap_us"],
        "qkv_step7_overlap_us": 0.0 if o2 else summary["qkv_overlap_us"],
        "mha_step7_overlap_us": (
            summary["qkv_attn_proj_overlap_us"] if o2 else summary["mha_overlap_us"]
        ),
        "oproj_step7_overlap_us": 0.0 if o2 else summary["oproj_overlap_us"],
        "post_attn_ln_step7_overlap_us": 0.0 if o2 else summary["oproj_ln_overlap_us"],
        "moe_step7_overlap_us": summary["moe_serial_overlap_us"],
        "moe_ln_step7_overlap_us": summary["moe_ln_overlap_us"],
        "lm_head_step7_overlap_us": summary["lm_head_overlap_us"],
        "step7_overlap_e2e_us": summary["e2e_serial_overlap_us"],
        "embedding_sram_us": fmt_us(embedding_sram_us),
        "initial_ln_sram_us": fmt_us(0.0 if o2 else initial_ln_sram_us),
        "qkv_sram_us": fmt_us(0.0 if o2 else qkv_sram_us),
        "mha_sram_us": fmt_us(qkv_attn_proj_sram_us if o2 else mha_sram_us),
        "oproj_sram_us": fmt_us(0.0 if o2 else oproj_sram_us),
        "post_attn_ln_sram_us": fmt_us(0.0 if o2 else post_attn_ln_sram_us),
        "moe_sram_us": fmt_us(moe_sram_us),
        "moe_ln_sram_us": fmt_us(moe_ln_sram_us),
        "lm_head_sram_us": fmt_us(lm_head_sram_us),
        "moe_per_expert_sram_us": fmt_us(moe_per_expert_sram_us),
        "moe_first_expert_sram_us": fmt_us(moe_first_expert_sram_us),
        "moe_down_compute_tail_us": fmt_us(down_compute_tail_us),
        "moe_gate_stage_sram_us": fmt_us(moe_gate_stage_sram_us),
        "moe_down_stage_sram_us": fmt_us(moe_down_stage_sram_us),
    }
    if baseline:
        timing.update(
            {
                "qk_sram_us": fmt_us(qk_sram_us),
                "softmax_sram_us": fmt_us(softmax_sram_us),
                "sv_sram_us": fmt_us(sv_sram_us),
            }
        )
    timing["sram_overlap_e2e_us"] = fmt_us(
        timing["embedding_sram_us"]
        + timing["initial_ln_sram_us"]
        + timing["qkv_sram_us"]
        + timing["mha_sram_us"]
        + timing["oproj_sram_us"]
        + timing["post_attn_ln_sram_us"]
        + timing["moe_sram_us"]
        + timing["moe_ln_sram_us"]
        + timing["lm_head_sram_us"]
    )

    if token_mapping:
        qkv_overlap_note = "feature shards 转置成 16 路 token shards；每 PE 本地生成完整 TP-local Q/K/V columns"
        mha_overlap_note = "K/V 仅做一次 16-PE all-gather 并落本地 3DDRAM；容量导致的 prefix rescan 不再占 NoC"
        oproj_overlap_note = "每 PE 计算本地 token shard 的完整 hidden output，再转置回四路 feature shards"
        moe_gate_note = "一次 routed feature-to-token 转置；之后每个 expert 在 PE 内完成 Gate/Up"
        moe_down_note = "每个 expert 的 Down 在 PE 内完成；全部 expert 后做一次 token-to-feature 转置"
        moe_total_note = "每个 expert 无片内 collective；仅首尾各一次 routed-assignment transpose"
    else:
        qkv_overlap_note = "LN output row-broadcast、权重/GEMM 与 column reduce overlap"
        mha_overlap_note = "Q scatter、K/V prefix distribution 与 attention；容量重扫会重复占用 NoC"
        oproj_overlap_note = "attention output row broadcast、权重/GEMM 与 output column reduce overlap"
        moe_gate_note = "一次 LN output column broadcast；每个 expert 的 Gate/Up 输出还需重排到 Down"
        moe_down_note = "每个 expert 的 Down output 做 column reduce；与 store 尽量 overlap"
        moe_total_note = "每个 expert 均重复 gate-to-down communication 和 down output reduce"

    if baseline:
        attention_overlap_rows = [
            {
                "stage": "Q x K^T",
                "overlap": "Q/K boundary reads, K all-gather/local rescan, compute, then FP32 score writeback",
                "sram": f"peak {mib(qk_choice.sram_bytes):.3f} MiB/PE; {qk_choice.reuse_mode}",
                "latency_us": qk_sram_us,
            },
            {
                "stage": "Softmax",
                "overlap": "stream FP32 scores from 3DDRAM, compute softmax, write BF16 probabilities",
                "sram": "streaming vector operator; no full score/probability tensor residency assumed",
                "latency_us": softmax_sram_us,
            },
            {
                "stage": "S x V",
                "overlap": "probability/V boundary reads, V all-gather/local rescan, compute, then output writeback",
                "sram": f"peak {mib(sv_choice.sram_bytes):.3f} MiB/PE; {sv_choice.reuse_mode}",
                "latency_us": sv_sram_us,
            },
        ]
    elif o2:
        attention_overlap_rows = [
            {
                "stage": "QKV_ATTN_PROJ",
                "overlap": (
                    "reload embedding output once; LayerNorm1/QKV/attention/Output Projection/"
                    "LayerNorm2 pass tiles on chip; only local K/V capacity spill and the fused output hit DRAM"
                ),
                "sram": (
                    f"sequential sub-stage peaks QKV/MHA/OProj = "
                    f"{mib(qkv_choice.sram_bytes):.3f}/{mib(attention_choice.sram_bytes):.3f}/"
                    f"{mib(oproj_choice.sram_bytes):.3f} MiB/PE; SRAM is reused across sub-stages"
                ),
                "latency_us": qkv_attn_proj_sram_us,
            }
        ]
    else:
        attention_overlap_rows = [
            {
                "stage": "MHA causal attention",
                "overlap": mha_overlap_note,
                "sram": f"peak {mib(attention_choice.sram_bytes):.3f} MiB/PE; {attention_choice.reuse_mode}",
                "latency_us": mha_sram_us,
            }
        ]

    rows = [
        {
            "stage": "Token embedding",
            "overlap": "first-column PEs gather embedding rows from local 3DDRAM, then materialize the hidden output",
            "sram": "token-tile staging; the full embedding output is not assumed resident",
            "latency_us": embedding_sram_us,
        },
        {
            "stage": "Initial LayerNorm",
            "overlap": "reload embedding output, perform stats exchange/norm, then materialize normalized hidden",
            "sram": "input/output tiles, stats, and LN parameters only",
            "latency_us": initial_ln_sram_us,
        },
        {
            "stage": "QKV",
            "overlap": qkv_overlap_note,
            "sram": f"峰值 {mib(qkv_choice.sram_bytes):.3f} MiB/PE，低于有效 {mib(limit_bytes):.3f} MiB",
            "latency_us": timing["qkv_sram_us"],
        },
        *attention_overlap_rows,
        {
            "stage": "Output Projection",
            "overlap": oproj_overlap_note,
            "sram": f"peak {mib(oproj_choice.sram_bytes):.3f} MiB/PE",
            "latency_us": oproj_sram_us,
        },
        {
            "stage": "Post-attention LayerNorm",
            "overlap": "reload projection output, perform stats/norm, and materialize normalized hidden",
            "sram": "input/output tiles, stats, and LN parameters only",
            "latency_us": post_attn_ln_sram_us,
        },
        {
            "stage": "MoE input redistribution (once)",
            "overlap": moe_gate_note,
            "sram": "one routed-assignment transpose; not a per-expert communication charge",
            "latency_us": summary["moe_input_load_us"] + summary["moe_input_bcast_us"],
        },
        {
            "stage": "MoE Gate/Up (per expert)",
            "overlap": (
                "capacity-aware weight pipeline plus SwiGLU; post-SwiGLU output is written to 3DDRAM"
                if moe_split else
                "capacity-aware weight pipeline plus SwiGLU; post-SwiGLU output stays on chip for Down"
            ),
            "sram": f"peak {mib(gate_choice.sram_bytes):.3f} MiB/PE",
            "latency_us": gate_per_expert_sram_us,
        },
        {
            "stage": "MoE Down (per expert)",
            "overlap": (
                "reload Gate/Up output; capacity-aware down-weight pipeline; result is written"
                if moe_split else
                "consume on-chip Gate/Up output; capacity-aware down-weight pipeline; result is written"
            ),
            "sram": f"peak {mib(down_choice.sram_bytes):.3f} MiB/PE",
            "latency_us": down_per_expert_sram_us,
        },
        {
            "stage": "MoE per expert total",
            "overlap": moe_total_note,
            "sram": "one expert body only; excludes one-time input/output routing",
            "latency_us": timing["moe_per_expert_sram_us"],
        },
        {
            "stage": "MoE Gate/Up total",
            "overlap": "one input boundary/route plus all serial expert Gate/Up bodies",
            "sram": "routing is charged once, expert weight traffic is charged per expert",
            "latency_us": timing["moe_gate_stage_sram_us"],
        },
        {
            "stage": "MoE Down + output total",
            "overlap": moe_down_note,
            "sram": "all expert Down bodies, output reload/recombination, and final writeback",
            "latency_us": timing["moe_down_stage_sram_us"],
        },
        {
            "stage": "MoE output LayerNorm",
            "overlap": "MoE down/recombine 后 first-row hidden chunks 做 stats reduce/broadcast 和本地 LN",
            "sram": "只需 first-row output chunk、stats 和 LN 参数",
            "latency_us": moe_ln_sram_us,
        },
        {
            "stage": "LM Head",
            "overlap": "final norm first-row chunks 按 FFN gate/up 方式 column broadcast；LM head vocab weight load/resident、GEMM 与 horizontal reduce overlap",
            "sram": f"peak {mib(lm_head_choice.sram_bytes):.3f} MiB/PE",
            "latency_us": lm_head_sram_us,
        },
    ]
    if o2:
        rows = [rows[0], attention_overlap_rows[0], *rows[6:]]
    choices = [qkv_choice]
    choices.extend([qk_choice, sv_choice] if baseline else [attention_choice])
    choices.extend([oproj_choice, gate_choice, down_choice, lm_head_choice])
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


def render_prefill_txt(args, result):
    dim = result["dimensions"]
    summary = result["summary"]
    vc_buffer_kib = args.vc_buffer_size * args.flit_width_bits / 8 / 1024
    serial_moe = result["moe_serial"]
    moe_operator_rows = [
        {
            "operator": "Routed input (once)",
            "count": 1,
            "compute_us": 0.0,
            "communication_us": summary["moe_input_bcast_us"],
            "dram_read_us": summary["moe_input_load_us"],
            "dram_write_us": 0.0,
        },
        {
            "operator": "Gate/Up + SwiGLU (per expert)",
            "count": 1,
            "compute_us": serial_moe["gate_up_compute_us"] + serial_moe["swiglu_compute_us"],
            "communication_us": serial_moe["gate_up_to_down_comm_us"],
            "dram_read_us": serial_moe["gate_up_load_us"],
            "dram_write_us": serial_moe["gate_up_output_store_us"],
        },
        {
            "operator": "Gate/Up + SwiGLU (all experts)",
            "count": serial_moe["waves"],
            "compute_us": (serial_moe["gate_up_compute_us"] + serial_moe["swiglu_compute_us"]) * serial_moe["waves"],
            "communication_us": serial_moe["gate_up_to_down_comm_us"] * serial_moe["waves"],
            "dram_read_us": serial_moe["gate_up_load_us"] * serial_moe["waves"],
            "dram_write_us": serial_moe["gate_up_output_store_us"] * serial_moe["waves"],
        },
        {
            "operator": "Down (per expert)",
            "count": 1,
            "compute_us": serial_moe["down_compute_us"],
            "communication_us": serial_moe["down_reduce_comm_us"],
            "dram_read_us": serial_moe["gate_up_output_load_us"] + serial_moe["down_load_us"],
            "dram_write_us": serial_moe["down_output_store_us"],
        },
        {
            "operator": "Down (all experts)",
            "count": serial_moe["waves"],
            "compute_us": serial_moe["down_compute_us"] * serial_moe["waves"],
            "communication_us": serial_moe["down_reduce_comm_us"] * serial_moe["waves"],
            "dram_read_us": (serial_moe["gate_up_output_load_us"] + serial_moe["down_load_us"]) * serial_moe["waves"],
            "dram_write_us": serial_moe["down_output_store_us"] * serial_moe["waves"],
        },
        {
            "operator": "Routed output/recombine (once)",
            "count": 1,
            "compute_us": 0.0,
            "communication_us": summary["moe_output_comm_us"],
            "dram_read_us": summary["moe_down_output_reload_us"],
            "dram_write_us": summary["moe_output_store_us"],
        },
    ]
    moe_rows = [
        {
            "scope": "single expert",
            "experts": 1,
            "tokens": serial_moe["tokens_per_expert"],
            "compute_us": serial_moe["compute_us"],
            "communication_us": serial_moe["communication_us"],
            "dram_load_us": serial_moe["dram_load_us"],
            "dram_store_us": serial_moe["dram_store_us"],
            "e2e_conservative_us": serial_moe["per_expert_conservative_us"],
            "e2e_overlap_us": serial_moe["per_expert_overlap_us"],
        },
        {
            "scope": "32 experts serial",
            "experts": serial_moe["waves"],
            "tokens": serial_moe["tokens_per_expert"] * serial_moe["waves"],
            "compute_us": serial_moe["compute_us"] * serial_moe["waves"],
            "communication_us": serial_moe["communication_us"] * serial_moe["waves"],
            "dram_load_us": serial_moe["dram_load_us"] * serial_moe["waves"],
            "dram_store_us": serial_moe["dram_store_us"] * serial_moe["waves"],
            "e2e_conservative_us": serial_moe["total_conservative_us"],
            "e2e_overlap_us": serial_moe["total_overlap_us"],
        },
    ]
    summary_rows = [
        {
            "metric": "Conservative serial MoE",
            "embedding_us": summary["embedding_conservative_us"],
            "initial_ln_us": summary["initial_ln_conservative_us"],
            "qkv_us": summary["qkv_conservative_us"],
            "mha_us": summary["mha_conservative_us"],
            "oproj_us": summary["oproj_conservative_us"],
            "post_attn_ln_us": summary["oproj_ln_conservative_us"],
            "moe_us": summary["moe_serial_conservative_us"],
            "moe_ln_us": summary["moe_ln_conservative_us"],
            "lm_head_us": summary["lm_head_conservative_us"],
            "e2e_us": summary["e2e_serial_conservative_us"],
        },
        {
            "metric": "Serial MoE overlap lower bound",
            "embedding_us": summary["embedding_overlap_us"],
            "initial_ln_us": summary["initial_ln_overlap_us"],
            "qkv_us": summary["qkv_overlap_us"],
            "mha_us": summary["mha_overlap_us"],
            "oproj_us": summary["oproj_overlap_us"],
            "post_attn_ln_us": summary["oproj_ln_overlap_us"],
            "moe_us": summary["moe_serial_overlap_us"],
            "moe_ln_us": summary["moe_ln_overlap_us"],
            "lm_head_us": summary["lm_head_overlap_us"],
            "e2e_us": summary["e2e_serial_overlap_us"],
        },
    ]
    summary_columns = [
        "metric",
        "embedding_us",
        "initial_ln_us",
        "qkv_us",
        "mha_us",
        "oproj_us",
        "post_attn_ln_us",
        "moe_us",
        "moe_ln_us",
        "lm_head_us",
        "e2e_us",
    ]
    if result["mode"] == "baseline":
        split_attention = result["split_attention"]
        summary_rows = [
            {
                "metric": "Conservative serial MoE",
                "embedding_us": summary["embedding_conservative_us"],
                "initial_ln_us": summary["initial_ln_conservative_us"],
                "qkv_us": summary["qkv_conservative_us"],
                "qk_us": split_attention["qk"]["conservative_us"],
                "softmax_us": split_attention["softmax"]["conservative_us"],
                "sv_us": split_attention["sv"]["conservative_us"],
                "oproj_us": summary["oproj_conservative_us"],
                "post_attn_ln_us": summary["oproj_ln_conservative_us"],
                "moe_us": summary["moe_serial_conservative_us"],
                "moe_ln_us": summary["moe_ln_conservative_us"],
                "lm_head_us": summary["lm_head_conservative_us"],
                "e2e_us": summary["e2e_serial_conservative_us"],
            },
            {
                "metric": "Serial MoE overlap lower bound",
                "embedding_us": summary["embedding_overlap_us"],
                "initial_ln_us": summary["initial_ln_overlap_us"],
                "qkv_us": summary["qkv_overlap_us"],
                "qk_us": split_attention["qk"]["overlap_us"],
                "softmax_us": split_attention["softmax"]["overlap_us"],
                "sv_us": split_attention["sv"]["overlap_us"],
                "oproj_us": summary["oproj_overlap_us"],
                "post_attn_ln_us": summary["oproj_ln_overlap_us"],
                "moe_us": summary["moe_serial_overlap_us"],
                "moe_ln_us": summary["moe_ln_overlap_us"],
                "lm_head_us": summary["lm_head_overlap_us"],
                "e2e_us": summary["e2e_serial_overlap_us"],
            },
        ]
        summary_columns = [
            "metric",
            "embedding_us",
            "initial_ln_us",
            "qkv_us",
            "qk_us",
            "softmax_us",
            "sv_us",
            "oproj_us",
            "post_attn_ln_us",
            "moe_us",
            "moe_ln_us",
            "lm_head_us",
            "e2e_us",
        ]
    elif result["mode"] == "o2":
        summary_rows = [
            {
                "metric": "Conservative serial MoE",
                "embedding_us": summary["embedding_conservative_us"],
                "qkv_attn_proj_us": summary["qkv_attn_proj_conservative_us"],
                "moe_us": summary["moe_serial_conservative_us"],
                "moe_ln_us": summary["moe_ln_conservative_us"],
                "lm_head_us": summary["lm_head_conservative_us"],
                "e2e_us": summary["e2e_serial_conservative_us"],
            },
            {
                "metric": "Serial MoE overlap lower bound",
                "embedding_us": summary["embedding_overlap_us"],
                "qkv_attn_proj_us": summary["qkv_attn_proj_overlap_us"],
                "moe_us": summary["moe_serial_overlap_us"],
                "moe_ln_us": summary["moe_ln_overlap_us"],
                "lm_head_us": summary["lm_head_overlap_us"],
                "e2e_us": summary["e2e_serial_overlap_us"],
            },
        ]
        summary_columns = [
            "metric",
            "embedding_us",
            "qkv_attn_proj_us",
            "moe_us",
            "moe_ln_us",
            "lm_head_us",
            "e2e_us",
        ]

    fusion_section = []
    if result["o2_fusion_savings"]:
        fusion_rows = [*result["o2_fusion_savings"]]
        fusion_rows.append(
            {
                "boundary": "Total removed internal boundaries",
                "tensor_mib": sum(row["tensor_mib"] for row in fusion_rows),
                "o1_store_us": sum(row["o1_store_us"] for row in fusion_rows),
                "o1_reload_us": sum(row["o1_reload_us"] for row in fusion_rows),
                "o2_store_us": sum(row["o2_store_us"] for row in fusion_rows),
                "o2_reload_us": 0.0,
                "saved_us": sum(row["saved_us"] for row in fusion_rows),
            }
        )
        fusion_section = [
            "QKV_ATTN_PROJ Fusion DRAM Savings",
            render_table(
                fusion_rows,
                [
                    "boundary",
                    "tensor_mib",
                    "o1_store_us",
                    "o1_reload_us",
                    "o2_store_us",
                    "o2_reload_us",
                    "saved_us",
                ],
            ),
            "",
        ]

    softmax_precision_section = []
    if result["baseline_softmax_precision"] is not None:
        softmax_precision_section = [
            "Baseline Softmax Precision Audit",
            render_table(
                [result["baseline_softmax_precision"]],
                [
                    "elements_per_pe",
                    "precision",
                    "bytes_per_element",
                    "score_mib_per_pe",
                    "read_passes",
                    "dram_read_us",
                ],
            ),
            "",
        ]
    dim_rows = [
        {"name": "model", "value": result["model_name"]},
        {"name": "model_type", "value": result["model_type"]},
        {"name": "mode", "value": result["mode"]},
        {"name": "prefill_mapping", "value": result["prefill_mapping"]},
        {"name": "global_batch", "value": dim["global_batch"]},
        {"name": "seq_len", "value": dim["seq_len"]},
        {"name": "vocab_size", "value": dim["vocab_size"]},
        {"name": "lm_vocab_tp / chunk", "value": f'{dim["lm_vocab_tp"]} / {dim["lm_vocab_chunk"]}'},
        {"name": "tp / ep", "value": f'{dim["tp"]} / {dim["ep"]}'},
        {"name": "hidden_size", "value": dim["hidden_size"]},
        {"name": "q_heads / kv_heads", "value": f'{dim["q_heads"]} / {dim["kv_heads"]}'},
        {"name": "head_dim", "value": dim["head_dim"]},
        {"name": "ep_local_experts", "value": dim["ep_local_experts"]},
        {"name": "tokens_per_expert", "value": dim["tokens_per_expert"]},
        {"name": "local_moe_intermediate", "value": dim["local_moe_intermediate"]},
        {"name": "noc_frequency_ghz", "value": args.noc_frequency_ghz},
        {"name": "noc_flit_width_bits", "value": args.flit_width_bits},
        {"name": "noc_vc_buffer_flits", "value": args.vc_buffer_size},
        {"name": "noc_vc_buffer_kib_per_vc", "value": f"{vc_buffer_kib:.3f}"},
    ]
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
    return "\n".join(
        [
            f'Qwen3 Prefill + MoE Latency ({result["mode"]})',
            "=" * 28,
            "",
            "Dimensions",
            render_table(dim_rows, ["name", "value"], right_align=["value"]),
            "",
            "Hardware Config",
            render_table(hardware_config_rows(args), ["name", "value"], right_align=["value"]),
            "",
            "Latency Table",
            render_table(result["table"], table_columns),
            "",
            *fusion_section,
            *softmax_precision_section,
            "MoE Operator Breakdown",
            render_table(
                moe_operator_rows,
                ["operator", "count", "compute_us", "communication_us", "dram_read_us", "dram_write_us"],
            ),
            "",
            "MoE Serial Experts",
            render_table(
                moe_rows,
                [
                    "scope",
                    "experts",
                    "tokens",
                    "compute_us",
                    "communication_us",
                    "dram_load_us",
                    "dram_store_us",
                    "e2e_conservative_us",
                    "e2e_overlap_us",
                ],
            ),
            "",
            "End-to-End",
            render_table(summary_rows, summary_columns),
            "",
            "Notes",
            "- Times are in microseconds.",
            "- BookSim vc_buf_size is fixed to the NoC VC buffer depth; packet_size still represents the payload flit count.",
            "- Scope is one physical device: one TP shard inside one EP rank on a 4x4 PE array.",
            "- EP ranks process different batch items, so EP ranks are not summed into one device latency.",
            "- Token embedding uses a deterministic synthetic random token-id trace over each first-column PE's compact local embedding shard.",
            "- Every listed operator boundary is materialized in local 3DDRAM and reloaded by its consumer.",
            "- O1 keeps the QKV projection fused and keeps QxK^T/Softmax/SxV inside one MHA operator; baseline materializes all three attention sub-operators.",
            "- O2 fuses LayerNorm1/QKV/attention/Output Projection/LayerNorm2 as QKV_ATTN_PROJ; local K/V may still spill to 3DDRAM for capacity-induced attention rescans.",
            "- Baseline and O2 materialize post-SwiGLU Gate/Up output before independent Down; O1 keeps that per-expert handoff on chip.",
            "- Baseline QK scores are FP32: Softmax reloads 4 bytes per score, while its output probabilities are BF16.",
            "- LM head reuses the FFN gate/up-style mapping: final normalized first-row hidden chunks column-broadcast to PE rows, and TP-local vocab shards are reduced horizontally.",
            "- One-time routed input/output communication is separated from per-expert Gate/Up and Down work.",
            "- MoE gate means expert gate_proj, not router logits; router softmax/topk is not modeled.",
            "- Cross-device TP all-reduce and EP all-to-all are not modeled.",
            "",
        ]
    )


def format_stage_time(value):
    return f"{value:.6f}".rstrip("0").rstrip(".")


def render_stage_times(prefill, timing):
    if prefill["mode"] == "baseline":
        stages = [
            ("Emb", timing["embedding_sram_us"]),
            ("layernorm", timing["initial_ln_sram_us"]),
            ("atten_qkv", timing["qkv_sram_us"]),
            ("atten_qk", timing["qk_sram_us"]),
            ("atten_softmax", timing["softmax_sram_us"]),
            ("atten_sv", timing["sv_sram_us"]),
            ("atten_linear", timing["oproj_sram_us"]),
            ("layernorm2", timing["post_attn_ln_sram_us"]),
            ("moe", timing["moe_sram_us"]),
            ("layernorm_post", timing["moe_ln_sram_us"]),
            ("logit_time", timing["lm_head_sram_us"]),
        ]
    elif prefill["mode"] == "o1":
        stages = [
            ("Emb", timing["embedding_sram_us"]),
            ("layernorm", timing["initial_ln_sram_us"]),
            ("atten_qkv", timing["qkv_sram_us"]),
            ("mha", timing["mha_sram_us"]),
            ("atten_linear", timing["oproj_sram_us"]),
            ("layernorm2", timing["post_attn_ln_sram_us"]),
            ("moe", timing["moe_sram_us"]),
            ("layernorm_post", timing["moe_ln_sram_us"]),
            ("logit_time", timing["lm_head_sram_us"]),
        ]
    else:
        stages = [
            ("Emb", timing["embedding_sram_us"]),
            ("qkv_attn_proj", timing["mha_sram_us"]),
            ("moe", timing["moe_sram_us"]),
            ("layernorm_post", timing["moe_ln_sram_us"]),
            ("logit_time", timing["lm_head_sram_us"]),
        ]
    lines = []
    for name, value in stages:
        lines.append(f"{name}:")
        lines.append(f"    time_gpu_avg: {format_stage_time(value)}")
    return lines


def render_sram_txt(args, prefill, sram):
    choices = sram["tile_choices"]
    choice_metrics = sram["choice_metrics"]
    timing = sram["timing"]
    dim = prefill["dimensions"]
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
            "boundary_read_mib": choice_metrics[choice.stage]["input_load_mib"],
            "capacity_read_mib": choice_metrics[choice.stage]["capacity_read_mib"],
            "total_read_mib": choice_metrics[choice.stage]["total_read_mib"],
            "write_mib": choice_metrics[choice.stage]["output_store_mib"],
            "read_passes": choice.dram_read_passes,
            "reuse": choice.reuse_mode,
            "compute_us": choice.compute_us,
            "capacity_read_us": choice.dram_load_us,
            "input_load_us": choice_metrics[choice.stage]["input_load_us"],
            "tile_pipeline_us": choice.pipelined_us,
            "communication_us": choice_metrics[choice.stage]["communication_us"],
            "output_store_us": choice_metrics[choice.stage]["output_store_us"],
            "latency_us": choice_metrics[choice.stage]["overlap_us"],
            "bottleneck": choice_metrics[choice.stage]["bottleneck"],
            "communication_detail": choice_metrics[choice.stage]["communication_detail"],
            "note": choice.note,
        }
        for choice in choices
    ]
    if prefill["mode"] == "baseline":
        precision = prefill["baseline_softmax_precision"]
        softmax_row = {
            "stage": "Softmax",
            "latency_us": timing["softmax_sram_us"],
            "tile": f'row<={dim["seq_len"]} scores, FP32->BF16',
            "tiles": dim["query_tokens_per_pe_max"],
            "sram_mib": mib(dim["seq_len"] * (ACC_BYTES + ELEM_BYTES)),
            "boundary_read_mib": precision["score_mib_per_pe"],
            "capacity_read_mib": 0.0,
            "total_read_mib": precision["score_mib_per_pe"],
            "write_mib": mib(dim["probability_output_bytes_per_pe"]),
            "read_passes": precision["read_passes"],
            "reuse": "one-pass FP32 row stream",
            "compute_us": prefill["summary"]["softmax_compute_us"],
            "capacity_read_us": 0.0,
            "input_load_us": prefill["summary"]["softmax_input_load_us"],
            "tile_pipeline_us": prefill["summary"]["softmax_compute_us"],
            "communication_us": 0.0,
            "output_store_us": prefill["summary"]["softmax_output_store_us"],
            "bottleneck": "serialized vector stream",
            "communication_detail": "none",
            "note": "read materialized FP32 QK scores once; write BF16 probabilities",
        }
        sv_index = next(index for index, row in enumerate(tile_rows) if row["stage"] == "S x V")
        tile_rows.insert(sv_index, softmax_row)
    timing_rows = [
        {
            "metric": f'{prefill["mode"]} no-capacity conservative',
            "embedding_us": timing["embedding_conservative_us"],
            "initial_ln_us": timing["initial_ln_conservative_us"],
            "qkv_us": timing["qkv_conservative_us"],
            "mha_us": timing["mha_conservative_us"],
            "oproj_us": timing["oproj_conservative_us"],
            "post_attn_ln_us": timing["post_attn_ln_conservative_us"],
            "moe_us": timing["moe_conservative_us"],
            "moe_ln_us": timing["moe_ln_conservative_us"],
            "lm_head_us": timing["lm_head_conservative_us"],
            "e2e_us": timing["baseline_conservative_us"],
        },
        {
            "metric": f'{prefill["mode"]} no-capacity overlap',
            "embedding_us": timing["embedding_step7_overlap_us"],
            "initial_ln_us": timing["initial_ln_step7_overlap_us"],
            "qkv_us": timing["qkv_step7_overlap_us"],
            "mha_us": timing["mha_step7_overlap_us"],
            "oproj_us": timing["oproj_step7_overlap_us"],
            "post_attn_ln_us": timing["post_attn_ln_step7_overlap_us"],
            "moe_us": timing["moe_step7_overlap_us"],
            "moe_ln_us": timing["moe_ln_step7_overlap_us"],
            "lm_head_us": timing["lm_head_step7_overlap_us"],
            "e2e_us": timing["step7_overlap_e2e_us"],
        },
        {
            "metric": f'{sram["sram_limit_mib_per_pe"]:g} MiB SRAM tile pipeline',
            "embedding_us": timing["embedding_sram_us"],
            "initial_ln_us": timing["initial_ln_sram_us"],
            "qkv_us": timing["qkv_sram_us"],
            "mha_us": timing["mha_sram_us"],
            "oproj_us": timing["oproj_sram_us"],
            "post_attn_ln_us": timing["post_attn_ln_sram_us"],
            "moe_us": timing["moe_sram_us"],
            "moe_ln_us": timing["moe_ln_sram_us"],
            "lm_head_us": timing["lm_head_sram_us"],
            "e2e_us": timing["sram_overlap_e2e_us"],
        },
    ]
    timing_columns = [
        "metric",
        "embedding_us",
        "initial_ln_us",
        "qkv_us",
        "mha_us",
        "oproj_us",
        "post_attn_ln_us",
        "moe_us",
        "moe_ln_us",
        "lm_head_us",
        "e2e_us",
    ]
    if prefill["mode"] == "baseline":
        split_attention = prefill["split_attention"]
        timing_rows = [
            {
                "metric": "baseline no-capacity conservative",
                "embedding_us": timing["embedding_conservative_us"],
                "initial_ln_us": timing["initial_ln_conservative_us"],
                "qkv_us": timing["qkv_conservative_us"],
                "qk_us": split_attention["qk"]["conservative_us"],
                "softmax_us": split_attention["softmax"]["conservative_us"],
                "sv_us": split_attention["sv"]["conservative_us"],
                "oproj_us": timing["oproj_conservative_us"],
                "post_attn_ln_us": timing["post_attn_ln_conservative_us"],
                "moe_us": timing["moe_conservative_us"],
                "moe_ln_us": timing["moe_ln_conservative_us"],
                "lm_head_us": timing["lm_head_conservative_us"],
                "e2e_us": timing["baseline_conservative_us"],
            },
            {
                "metric": "baseline no-capacity overlap",
                "embedding_us": timing["embedding_step7_overlap_us"],
                "initial_ln_us": timing["initial_ln_step7_overlap_us"],
                "qkv_us": timing["qkv_step7_overlap_us"],
                "qk_us": split_attention["qk"]["overlap_us"],
                "softmax_us": split_attention["softmax"]["overlap_us"],
                "sv_us": split_attention["sv"]["overlap_us"],
                "oproj_us": timing["oproj_step7_overlap_us"],
                "post_attn_ln_us": timing["post_attn_ln_step7_overlap_us"],
                "moe_us": timing["moe_step7_overlap_us"],
                "moe_ln_us": timing["moe_ln_step7_overlap_us"],
                "lm_head_us": timing["lm_head_step7_overlap_us"],
                "e2e_us": timing["step7_overlap_e2e_us"],
            },
            {
                "metric": f'{sram["sram_limit_mib_per_pe"]:g} MiB SRAM tile pipeline',
                "embedding_us": timing["embedding_sram_us"],
                "initial_ln_us": timing["initial_ln_sram_us"],
                "qkv_us": timing["qkv_sram_us"],
                "qk_us": timing["qk_sram_us"],
                "softmax_us": timing["softmax_sram_us"],
                "sv_us": timing["sv_sram_us"],
                "oproj_us": timing["oproj_sram_us"],
                "post_attn_ln_us": timing["post_attn_ln_sram_us"],
                "moe_us": timing["moe_sram_us"],
                "moe_ln_us": timing["moe_ln_sram_us"],
                "lm_head_us": timing["lm_head_sram_us"],
                "e2e_us": timing["sram_overlap_e2e_us"],
            },
        ]
        timing_columns = [
            "metric",
            "embedding_us",
            "initial_ln_us",
            "qkv_us",
            "qk_us",
            "softmax_us",
            "sv_us",
            "oproj_us",
            "post_attn_ln_us",
            "moe_us",
            "moe_ln_us",
            "lm_head_us",
            "e2e_us",
        ]
    elif prefill["mode"] == "o2":
        timing_rows = [
            {
                "metric": "o2 no-capacity conservative",
                "embedding_us": timing["embedding_conservative_us"],
                "qkv_attn_proj_us": timing["mha_conservative_us"],
                "moe_us": timing["moe_conservative_us"],
                "moe_ln_us": timing["moe_ln_conservative_us"],
                "lm_head_us": timing["lm_head_conservative_us"],
                "e2e_us": timing["baseline_conservative_us"],
            },
            {
                "metric": "o2 no-capacity overlap",
                "embedding_us": timing["embedding_step7_overlap_us"],
                "qkv_attn_proj_us": timing["mha_step7_overlap_us"],
                "moe_us": timing["moe_step7_overlap_us"],
                "moe_ln_us": timing["moe_ln_step7_overlap_us"],
                "lm_head_us": timing["lm_head_step7_overlap_us"],
                "e2e_us": timing["step7_overlap_e2e_us"],
            },
            {
                "metric": f'{sram["sram_limit_mib_per_pe"]:g} MiB SRAM tile pipeline',
                "embedding_us": timing["embedding_sram_us"],
                "qkv_attn_proj_us": timing["mha_sram_us"],
                "moe_us": timing["moe_sram_us"],
                "moe_ln_us": timing["moe_ln_sram_us"],
                "lm_head_us": timing["lm_head_sram_us"],
                "e2e_us": timing["sram_overlap_e2e_us"],
            },
        ]
        timing_columns = [
            "metric",
            "embedding_us",
            "qkv_attn_proj_us",
            "moe_us",
            "moe_ln_us",
            "lm_head_us",
            "e2e_us",
        ]
    serial_moe = prefill["moe_serial"]
    gate_choice = next(choice for choice in choices if choice.stage == "MoE gate/up projection")
    down_choice = next(choice for choice in choices if choice.stage == "MoE down projection")
    moe_sram_comparison = [
        {
            "operator": "Gate/Up per expert",
            "model": "no SRAM capacity",
            "compute_us": serial_moe["gate_up_compute_us"] + serial_moe["swiglu_compute_us"],
            "communication_us": serial_moe["gate_up_to_down_comm_us"],
            "dram_read_us": serial_moe["gate_up_load_us"],
            "dram_write_us": serial_moe["gate_up_output_store_us"],
            "operator_us": serial_moe["gate_up_overlap_us"],
        },
        {
            "operator": "Gate/Up per expert",
            "model": f'{sram["sram_limit_mib_per_pe"]:g} MiB SRAM',
            "compute_us": serial_moe["gate_up_compute_us"] + serial_moe["swiglu_compute_us"],
            "communication_us": serial_moe["gate_up_to_down_comm_us"],
            "dram_read_us": gate_choice.dram_load_us,
            "dram_write_us": serial_moe["gate_up_output_store_us"],
            "operator_us": choice_metrics[gate_choice.stage]["overlap_us"],
        },
        {
            "operator": "Down per expert",
            "model": "no SRAM capacity",
            "compute_us": serial_moe["down_compute_us"],
            "communication_us": serial_moe["down_reduce_comm_us"],
            "dram_read_us": serial_moe["gate_up_output_load_us"] + serial_moe["down_load_us"],
            "dram_write_us": serial_moe["down_output_store_us"],
            "operator_us": serial_moe["down_overlap_us"],
        },
        {
            "operator": "Down per expert",
            "model": f'{sram["sram_limit_mib_per_pe"]:g} MiB SRAM',
            "compute_us": serial_moe["down_compute_us"],
            "communication_us": serial_moe["down_reduce_comm_us"],
            "dram_read_us": serial_moe["gate_up_output_load_us"] + down_choice.dram_load_us,
            "dram_write_us": serial_moe["down_output_store_us"],
            "operator_us": choice_metrics[down_choice.stage]["overlap_us"],
        },
        {
            "operator": "Input routing once",
            "model": "both",
            "compute_us": 0.0,
            "communication_us": prefill["summary"]["moe_input_bcast_us"],
            "dram_read_us": prefill["summary"]["moe_input_load_us"],
            "dram_write_us": 0.0,
            "operator_us": prefill["summary"]["moe_input_load_us"] + prefill["summary"]["moe_input_bcast_us"],
        },
        {
            "operator": "Output routing once",
            "model": "both",
            "compute_us": 0.0,
            "communication_us": prefill["summary"]["moe_output_comm_us"],
            "dram_read_us": prefill["summary"]["moe_down_output_reload_us"],
            "dram_write_us": prefill["summary"]["moe_output_store_us"],
            "operator_us": max(
                prefill["summary"]["moe_down_output_reload_us"],
                prefill["summary"]["moe_output_comm_us"],
            ) + prefill["summary"]["moe_output_store_us"],
        },
    ]
    fusion_section = []
    if prefill["o2_fusion_savings"]:
        fusion_rows = [*prefill["o2_fusion_savings"]]
        fusion_rows.append(
            {
                "boundary": "Total removed internal boundaries",
                "tensor_mib": sum(row["tensor_mib"] for row in fusion_rows),
                "o1_store_us": sum(row["o1_store_us"] for row in fusion_rows),
                "o1_reload_us": sum(row["o1_reload_us"] for row in fusion_rows),
                "o2_store_us": sum(row["o2_store_us"] for row in fusion_rows),
                "o2_reload_us": 0.0,
                "saved_us": sum(row["saved_us"] for row in fusion_rows),
            }
        )
        fusion_section = [
            "QKV_ATTN_PROJ Fusion DRAM Savings",
            render_table(
                fusion_rows,
                [
                    "boundary",
                    "tensor_mib",
                    "o1_store_us",
                    "o1_reload_us",
                    "o2_store_us",
                    "o2_reload_us",
                    "saved_us",
                ],
            ),
            "",
        ]
    softmax_precision_section = []
    if prefill["baseline_softmax_precision"] is not None:
        softmax_precision_section = [
            "Baseline Softmax Precision Audit",
            render_table(
                [prefill["baseline_softmax_precision"]],
                [
                    "elements_per_pe",
                    "precision",
                    "bytes_per_element",
                    "score_mib_per_pe",
                    "read_passes",
                    "dram_read_us",
                ],
            ),
            "",
        ]
    return "\n".join(
        [
            f'Qwen3 Prefill SRAM Overlap Search ({prefill["mode"]}, {prefill["prefill_mapping"]} mapping)',
            "=" * 34,
            "",
            f'Physical SRAM/PE  : {sram["sram_limit_mib_per_pe"]:g} MiB ({sram["sram_limit_bytes_per_pe"]} bytes)',
            f'Usable SRAM/PE    : {sram["sram_effective_mib_per_pe"]:.3f} MiB ({sram["sram_effective_bytes_per_pe"]} bytes)',
            f'Usable model      : {sram["sram_usable_ratio"]:.2f} ratio, {sram["sram_reserve_kib"]:.1f} KiB reserved',
            f'Tile overhead     : {sram["tile_control_overhead_us"]:.6f} us/tile, bank efficiency {sram["sram_bank_efficiency"]:.2f}',
            f'Peak selected SRAM: {mib(peak.sram_bytes):.3f} MiB/PE ({peak.stage})',
            f'Seq length        : {dim["seq_len"]}',
            f'EP-local experts  : {dim["ep_local_experts"]}',
            f'Tokens per expert : {dim["tokens_per_expert"]}',
            f'SRAM overlap E2E  : {timing["sram_overlap_e2e_us"]:.6f} us',
            "",
            "Hardware Config",
            render_table(hardware_config_rows(args), ["name", "value"], right_align=["value"]),
            "",
            "Tile Choices",
            render_table(
                tile_rows,
                [
                    "stage",
                    "latency_us",
                    "tile",
                    "tiles",
                    "sram_mib",
                    "boundary_read_mib",
                    "capacity_read_mib",
                    "total_read_mib",
                    "write_mib",
                    "read_passes",
                    "reuse",
                    "compute_us",
                    "capacity_read_us",
                    "input_load_us",
                    "tile_pipeline_us",
                    "communication_us",
                    "output_store_us",
                    "bottleneck",
                    "communication_detail",
                    "note",
                ],
                right_align=[
                    "latency_us",
                    "tiles",
                    "sram_mib",
                    "boundary_read_mib",
                    "capacity_read_mib",
                    "total_read_mib",
                    "write_mib",
                    "read_passes",
                    "compute_us",
                    "capacity_read_us",
                    "input_load_us",
                    "tile_pipeline_us",
                    "communication_us",
                    "output_store_us",
                ],
            ),
            "",
            *fusion_section,
            *softmax_precision_section,
            "End-to-End Latency",
            render_table(
                timing_rows,
                timing_columns,
                right_align=[column for column in timing_columns if column != "metric"],
            ),
            "",
            *render_stage_times(prefill, timing),
            "",
        ]
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_QWEN3_CONFIG)
    parser.add_argument(
        "--mode",
        choices=("baseline", "o1", "o2"),
        default="o1",
        help=(
            "Operator organization: materialized split baseline, existing fused o1, "
            "or LayerNorm1+QKV+attention+OProj+LayerNorm2 fused o2 (default: o1)."
        ),
    )
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--ep", type=int, default=4)
    parser.add_argument(
        "--prefill-mapping",
        choices=("token", "legacy"),
        default="token",
        help="4x4 mapping for attention and MoE stages (default: token).",
    )
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--embedding-seed", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--num-attention-heads", type=int, default=None)
    parser.add_argument("--num-kv-heads", type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--num-experts-per-tok", type=int, default=None)
    parser.add_argument("--moe-intermediate-size", type=int, default=None)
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


def main():
    args = parse_args()
    args.model_config = resolve_path(args.model_config)
    args.ramulator = resolve_path(args.ramulator)
    args.ramulator_config = resolve_path(args.ramulator_config)
    args.booksim = resolve_path(args.booksim)
    args.work_dir = resolve_path(args.work_dir)
    args.output_dir = resolve_path(args.output_dir)
    apply_qwen3_config(args)
    validate_args(args)
    result = build_qwen3_prefill(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = "qwen3_prefill"
    if args.mode == "baseline":
        output_stem += "_baseline"
    elif args.mode == "o2":
        output_stem += "_o2"
    prefill_txt = args.output_dir / f"{output_stem}_latency.txt"
    prefill_txt.write_text(render_prefill_txt(args, result), encoding="utf-8")

    sram_txt = None
    sram = None
    if args.sram_mib is not None:
        sram = evaluate_sram(result, args)
        sram_txt = args.output_dir / f"{output_stem}_sram_overlap.txt"
        sram_txt.write_text(render_sram_txt(args, result, sram), encoding="utf-8")

    summary = result["summary"]
    print("Qwen3 prefill + MoE simulation complete")
    print(f"  mode                      : {args.mode}")
    print(f"  mapping                   : {args.prefill_mapping}")
    print(f"  global batch              : {args.batch}")
    print(f"  seq_len                   : {args.seq_len}")
    print(f"  TP / EP                   : {args.tp} / {args.ep}")
    print(f"  Token embedding           : {summary['embedding_conservative_us']:.6f} us")
    print(f"  MoE serial conservative   : {summary['moe_serial_conservative_us']:.6f} us")
    print(f"  MoE serial overlap        : {summary['moe_serial_overlap_us']:.6f} us")
    print(f"  LM head conservative      : {summary['lm_head_conservative_us']:.6f} us")
    print(f"  E2E serial conservative   : {summary['e2e_serial_conservative_us']:.6f} us")
    print(f"  E2E serial overlap        : {summary['e2e_serial_overlap_us']:.6f} us")
    print(f"  output                    : {prefill_txt}")
    if sram is not None:
        print(f"  SRAM limit per PE         : {args.sram_mib:.3f} MiB")
        print(f"  Effective SRAM per PE     : {sram['sram_effective_mib_per_pe']:.3f} MiB")
        print(f"  SRAM overlap E2E          : {sram['timing']['sram_overlap_e2e_us']:.6f} us")
        print(f"  output                    : {sram_txt}")


if __name__ == "__main__":
    main()
