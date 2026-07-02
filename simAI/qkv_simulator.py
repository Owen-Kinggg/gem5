#!/usr/bin/env python3

"""Model Llama2-70B decode QKV projection on a 4x4 HeLioS-style PE array."""

import argparse
import csv
import json
import random
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
GEM5_ROOT = HERE.parent
RAMULATOR_ROOT = GEM5_ROOT / "ext" / "ramulator2" / "ramulator2"
BOOKSIM_ROOT = GEM5_ROOT / "booksim2"
DEFAULT_MODEL_CONFIG = HERE / "config" / "llama2_70B.json"


@dataclass(frozen=True)
class DramResult:
    label: str
    operation: str
    bytes: int
    requests: int
    cycles: int
    latency_ns: float
    row_hits: int
    row_misses: int
    row_conflicts: int


@dataclass(frozen=True)
class CommResult:
    label: str
    cycles: float
    latency_ns: float
    packet_flits: int


def ceil_div(a, b):
    return (a + b - 1) // b


def load_model_config(path):
    with path.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


def apply_model_config(args, *, include_attention=True, include_intermediate=False):
    config = load_model_config(args.model_config)
    fields = (("hidden_size", "hidden_size"),)
    if include_attention:
        fields += (
            ("num_attention_heads", "num_attention_heads"),
            ("num_key_value_heads", "num_kv_heads"),
        )
    if include_intermediate:
        fields += (("intermediate_size", "intermediate_size"),)
    for config_key, arg_name in fields:
        if getattr(args, arg_name) is None:
            try:
                setattr(args, arg_name, int(config[config_key]))
            except KeyError as exc:
                raise KeyError(f"Model config {args.model_config} is missing {config_key}") from exc
    if include_attention and args.head_dim is None:
        if args.hidden_size % args.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        args.head_dim = args.hidden_size // args.num_attention_heads
    if hasattr(args, "vocab_size") and args.vocab_size is None:
        try:
            args.vocab_size = int(config["vocab_size"])
        except KeyError as exc:
            raise KeyError(f"Model config {args.model_config} is missing vocab_size") from exc
    args.model_name = config.get("_name_or_path", args.model_config.stem)


def run_command(command, cwd):
    proc = subprocess.run(
        [str(item) for item in command],
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(map(str, command))}\n{proc.stdout}")
    return proc.stdout


def parse_stat(text, name, cast=int):
    match = re.search(rf"\b{re.escape(name)}:\s*([0-9.]+)", text)
    if not match:
        raise RuntimeError(f"Ramulator output does not contain {name}")
    return cast(float(match.group(1)))


def sum_channel_stat(text, prefix):
    return sum(int(value) for value in re.findall(rf"\b{prefix}_\d+:\s*([0-9]+)", text))


def write_trace(path, operation, byte_count, burst_bytes):
    requests = ceil_div(byte_count, burst_bytes)
    op = "LD" if operation == "load" else "ST"
    with path.open("w", encoding="ascii") as trace:
        for request in range(requests):
            trace.write(f"{op} 0x{request * burst_bytes:x}\n")
    return requests


def embedding_token_ids(seq_len, vocab_size, seed):
    rng = random.Random(seed)
    return [rng.randrange(vocab_size) for _ in range(seq_len)]


def write_embedding_trace(path, token_ids, hidden_chunk_bytes, burst_bytes):
    requests = 0
    with path.open("w", encoding="ascii") as trace:
        for token_id in token_ids:
            base = token_id * hidden_chunk_bytes
            for offset in range(0, hidden_chunk_bytes, burst_bytes):
                trace.write(f"LD 0x{base + offset:x}\n")
                requests += 1
    return requests


def run_dram(label, operation, byte_count, args, work_dir):
    trace = work_dir / f"dram_{label}_{operation}.trace"
    requests = write_trace(trace, operation, byte_count, args.dram_burst_bytes)
    output = run_command(
        [
            args.ramulator,
            "-f",
            args.ramulator_config,
            "-p",
            f"Frontend.path={trace}",
        ],
        args.ramulator.parent,
    )
    cycles = parse_stat(output, "memory_system_cycles")
    simulated_requests = parse_stat(
        output,
        "total_num_read_requests" if operation == "load" else "total_num_write_requests",
    )
    if simulated_requests != requests:
        raise RuntimeError(
            f"{label}: generated {requests} requests but Ramulator accepted {simulated_requests}"
        )
    return DramResult(
        label=label,
        operation=operation,
        bytes=byte_count,
        requests=requests,
        cycles=cycles,
        latency_ns=cycles * args.dram_tck_ns,
        row_hits=sum_channel_stat(output, "row_hits"),
        row_misses=sum_channel_stat(output, "row_misses"),
        row_conflicts=sum_channel_stat(output, "row_conflicts"),
    )


def run_embedding_dram(label, seq_len, vocab_size, hidden_chunk_bytes, args, work_dir):
    trace = work_dir / f"dram_{label}_embedding.trace"
    token_ids = embedding_token_ids(seq_len, vocab_size, args.embedding_seed)
    requests = write_embedding_trace(trace, token_ids, hidden_chunk_bytes, args.dram_burst_bytes)
    output = run_command(
        [
            args.ramulator,
            "-f",
            args.ramulator_config,
            "-p",
            f"Frontend.path={trace}",
        ],
        args.ramulator.parent,
    )
    cycles = parse_stat(output, "memory_system_cycles")
    simulated_requests = parse_stat(output, "total_num_read_requests")
    if simulated_requests != requests:
        raise RuntimeError(
            f"{label}: generated {requests} embedding requests but Ramulator accepted {simulated_requests}"
        )
    return DramResult(
        label=label,
        operation="embedding",
        bytes=seq_len * hidden_chunk_bytes,
        requests=requests,
        cycles=cycles,
        latency_ns=cycles * args.dram_tck_ns,
        row_hits=sum_channel_stat(output, "row_hits"),
        row_misses=sum_channel_stat(output, "row_misses"),
        row_conflicts=sum_channel_stat(output, "row_conflicts"),
    )


def node_list(values):
    return "{" + ",".join(str(value) for value in values) + "}"


def booksim_config(args, sources, traffic, packet_flits, batch_size=1):
    return f"""topology = mesh;
k = 4;
n = 2;

routing_function = dor;

num_vcs = 8;
vc_buf_size = {args.vc_buffer_size};
wait_for_tail_credit = 1;

vc_allocator = islip;
sw_allocator = islip;
alloc_iters = 1;

credit_delay = 2;
routing_delay = 0;
vc_alloc_delay = 1;
sw_alloc_delay = 1;
st_final_delay = 1;

input_speedup = 1;
output_speedup = 1;
internal_speedup = 1.0;
channel_width = {args.flit_width_bits};

sim_type = batch;
batch_size = {batch_size};
batch_count = 1;
batch_sources = {node_list(sources)};
max_outstanding_requests = 0;

traffic = {traffic};
packet_size = {packet_flits};
use_read_write = 0;

include_queuing = 1;
seed = 0;
"""


def run_booksim_stage(label, sources, destinations, packet_bytes, args, work_dir, batch_size=1):
    packet_flits = max(1, ceil_div(packet_bytes * 8, args.flit_width_bits))
    if isinstance(destinations, str):
        traffic = destinations
    else:
        if len(destinations) != 16:
            raise ValueError("Fixed BookSim traffic needs 16 destinations")
        traffic = f"fixed({node_list(destinations)})"
    config_path = work_dir / f"booksim_{label}.cfg"
    config_path.write_text(
        booksim_config(args, sources, traffic, packet_flits, batch_size),
        encoding="ascii",
    )
    proc = subprocess.run(
        [str(args.booksim), str(config_path)],
        cwd=BOOKSIM_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output = proc.stdout
    matches = re.findall(r"Maximum batch duration = ([0-9.]+)", output)
    if not matches:
        raise RuntimeError(
            f"Cannot parse BookSim result for {label} (exit={proc.returncode})\n{output}"
        )
    cycles = float(matches[-1])
    return CommResult(
        label=label,
        cycles=cycles,
        latency_ns=cycles / args.noc_frequency_ghz,
        packet_flits=packet_flits,
    )


def identity_destinations():
    return list(range(16))


def measure_input_broadcast(input_chunk_bytes, args, work_dir):
    # One H_in chunk starts at the leftmost PE of each row and is replicated
    # to the other three PEs that hold different H_out weight tiles.
    leftmost_sources = [row * 4 for row in range(4)]
    return run_booksim_stage(
        "input_row_broadcast",
        leftmost_sources,
        "row_bcast(4)",
        input_chunk_bytes,
        args,
        work_dir,
        batch_size=3,
    )


def measure_q_communication(q_chunk_bytes, args, work_dir):
    root_row = 1
    reduce_sources = [node for node in range(16) if node // 4 != root_row]
    root_sources = [root_row * 4 + column for column in range(4)]
    all_sources = list(range(16))
    q_row_group_bytes = q_chunk_bytes // 4
    q_request_chunk_bytes = q_chunk_bytes // 16
    stages = [
        run_booksim_stage(
            "q_x_reduce", reduce_sources, f"col_reduce({{4,{root_row}}})",
            q_chunk_bytes, args, work_dir,
        ),
        run_booksim_stage(
            "q_x_row_group_scatter", root_sources, f"col_bcast({{4,{root_row}}})",
            q_row_group_bytes, args, work_dir, batch_size=3,
        ),
        run_booksim_stage(
            "q_y_request_gather", all_sources, "row_bcast(4)",
            q_request_chunk_bytes, args, work_dir, batch_size=3,
        ),
    ]
    return stages


def measure_kv_communication(kv_tensors, batch, kv_chunk, elem_bytes, args, work_dir):
    stages = []

    # Fig. 12(b), X step 1: outer rows feed the two central reduction roots.
    dest = identity_destinations()
    sources = []
    for column in range(4):
        sources.extend((column, 12 + column))
        dest[column] = 4 + column
        dest[12 + column] = 8 + column
    stages.append(run_booksim_stage(
        f"kv{kv_tensors}_x_outer_to_inner", sources, dest,
        batch * kv_chunk * kv_tensors * elem_bytes, args, work_dir,
    ))

    # X step 2: central roots exchange the half-batch assigned to the other root.
    dest = identity_destinations()
    sources = []
    for column in range(4):
        sources.extend((4 + column, 8 + column))
        dest[4 + column] = 8 + column
        dest[8 + column] = 4 + column
    stages.append(run_booksim_stage(
        f"kv{kv_tensors}_x_inner_exchange", sources, dest,
        (batch // 2) * kv_chunk * kv_tensors * elem_bytes, args, work_dir,
    ))

    # X step 3: each central root scatters four requests to its outer row.
    dest = identity_destinations()
    sources = []
    for column in range(4):
        sources.extend((4 + column, 8 + column))
        dest[4 + column] = column
        dest[8 + column] = 12 + column
    stages.append(run_booksim_stage(
        f"kv{kv_tensors}_x_scatter", sources, dest,
        (batch // 4) * kv_chunk * kv_tensors * elem_bytes, args, work_dir,
    ))

    # Y step 1: outer columns gather their chunks onto central PEs.
    dest = identity_destinations()
    sources = []
    for row in range(4):
        left = row * 4
        right = left + 3
        sources.extend((left, right))
        dest[left] = left + 1
        dest[right] = left + 2
    stages.append(run_booksim_stage(
        f"kv{kv_tensors}_y_outer_to_inner", sources, dest,
        (batch // 4) * kv_chunk * kv_tensors * elem_bytes, args, work_dir,
    ))

    # Y step 2: roots exchange two output chunks for the opposite request pair.
    dest = identity_destinations()
    sources = []
    for row in range(4):
        left_root = row * 4 + 1
        right_root = row * 4 + 2
        sources.extend((left_root, right_root))
        dest[left_root] = right_root
        dest[right_root] = left_root
    stages.append(run_booksim_stage(
        f"kv{kv_tensors}_y_inner_exchange", sources, dest,
        2 * 2 * kv_chunk * kv_tensors * elem_bytes, args, work_dir,
    ))

    # Y step 3: one complete vector is scattered to each outer target PE.
    dest = identity_destinations()
    sources = []
    full_kv_width = 4 * kv_chunk
    for row in range(4):
        left_root = row * 4 + 1
        right_root = row * 4 + 2
        sources.extend((left_root, right_root))
        dest[left_root] = row * 4
        dest[right_root] = row * 4 + 3
    stages.append(run_booksim_stage(
        f"kv{kv_tensors}_y_scatter", sources, dest,
        full_kv_width * kv_tensors * elem_bytes, args, work_dir,
    ))
    return stages


def sum_latency(stages):
    return sum(stage.latency_ns for stage in stages)


def format_us(ns):
    return ns / 1000.0


def write_outputs(args, dimensions, rows, dram_results, comm, summary):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "qkv_latency.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = args.output_dir / "qkv_latency.json"
    json_path.write_text(json.dumps({
        "dimensions": dimensions,
        "assumptions": {
            "datatype": "BF16",
            "pe_array": "4x4",
            "macs_per_pe": args.macs_per_pe,
            "compute_frequency_ghz": args.compute_frequency_ghz,
            "compute_utilization": args.compute_utilization,
            "noc_frequency_ghz": args.noc_frequency_ghz,
            "noc_flit_width_bits": args.flit_width_bits,
            "noc_unidirectional_bandwidth_gbps": (
                args.flit_width_bits * args.noc_frequency_ghz / 8.0
            ),
            "dram_tck_ns": args.dram_tck_ns,
            "dram_burst_bytes": args.dram_burst_bytes,
        },
        "table": rows,
        "dram": [asdict(item) for item in dram_results],
        "communication": {
            name: [asdict(stage) for stage in stages]
            for name, stages in comm.items()
        },
        "summary": summary,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return csv_path, json_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--num-attention-heads", type=int, default=None)
    parser.add_argument("--num-kv-heads", type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument("--macs-per-pe", type=int, default=16384)
    parser.add_argument("--compute-frequency-ghz", type=float, default=1.0)
    parser.add_argument("--compute-utilization", type=float, default=0.8)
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
        args.batch, args.tp, args.hidden_size, args.num_attention_heads,
        args.num_kv_heads, args.head_dim, args.macs_per_pe,
        args.compute_frequency_ghz, args.compute_utilization,
        args.noc_frequency_ghz, args.flit_width_bits, args.vc_buffer_size,
        args.dram_tck_ns, args.dram_burst_bytes,
    ) <= 0:
        raise ValueError("All dimensions and hardware parameters must be positive")
    if args.batch != 16:
        raise ValueError("Fig. 12(b) target mapping currently requires batch=16")
    if args.hidden_size % args.tp or args.num_attention_heads % args.tp or args.num_kv_heads % args.tp:
        raise ValueError("TP must evenly divide hidden, query-head, and KV-head dimensions")
    if not args.ramulator.exists() or not args.booksim.exists():
        raise FileNotFoundError("Build Ramulator2 and BookSim2 before running the simulator")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    elem_bytes = 2
    q_out = args.num_attention_heads * args.head_dim // args.tp
    kv_out = args.num_kv_heads * args.head_dim // args.tp
    in_chunk = args.hidden_size // 4
    q_chunk = q_out // 4
    kv_chunk = kv_out // 4

    input_bytes = args.batch * in_chunk * elem_bytes
    q_weight_bytes = in_chunk * q_chunk * elem_bytes
    k_weight_bytes = in_chunk * kv_chunk * elem_bytes
    v_weight_bytes = k_weight_bytes
    combined_load_bytes = q_weight_bytes + k_weight_bytes + v_weight_bytes
    left_pe_combined_load_bytes = input_bytes + combined_load_bytes
    k_store_bytes = kv_out * elem_bytes
    v_store_bytes = k_store_bytes
    combined_store_bytes = k_store_bytes + v_store_bytes

    dram_results = [
        run_dram("input_chunk", "load", input_bytes, args, args.work_dir),
        run_dram("q_weight", "load", q_weight_bytes, args, args.work_dir),
        run_dram("k_weight", "load", k_weight_bytes, args, args.work_dir),
        run_dram("v_weight", "load", v_weight_bytes, args, args.work_dir),
        run_dram("fused_qkv_weights", "load", combined_load_bytes, args, args.work_dir),
        run_dram(
            "left_pe_input_and_weights", "load", left_pe_combined_load_bytes,
            args, args.work_dir,
        ),
        run_dram("k_cache", "store", k_store_bytes, args, args.work_dir),
        run_dram("v_cache", "store", v_store_bytes, args, args.work_dir),
        run_dram("fused_kv_cache", "store", combined_store_bytes, args, args.work_dir),
    ]
    dram_by_key = {(item.label, item.operation): item for item in dram_results}

    input_comm = measure_input_broadcast(input_bytes, args, args.work_dir)
    q_comm = measure_q_communication(args.batch * q_chunk * elem_bytes, args, args.work_dir)
    k_comm = measure_kv_communication(1, args.batch, kv_chunk, elem_bytes, args, args.work_dir)
    kv_comm = measure_kv_communication(2, args.batch, kv_chunk, elem_bytes, args, args.work_dir)
    comm = {
        "input_broadcast": [input_comm],
        "q": q_comm,
        "k_or_v": k_comm,
        "packed_kv": kv_comm,
    }

    compute_capacity = (
        args.macs_per_pe * args.compute_frequency_ghz * 1e9 * args.compute_utilization
    )
    q_macs = args.batch * in_chunk * q_chunk
    k_macs = args.batch * in_chunk * kv_chunk
    v_macs = k_macs
    to_us = lambda macs: macs / compute_capacity * 1e6

    q_comm_us = format_us(sum_latency(q_comm))
    k_comm_us = format_us(sum_latency(k_comm))
    kv_comm_us = format_us(sum_latency(kv_comm))
    rows = [
        {
            "scope": "Input broadcast",
            "tp_local_matrix": f"[16,{args.hidden_size}]",
            "per_pe_matrix": f"left PE owns [16,{in_chunk}]",
            "compute_us": 0.0,
            "communication_us": format_us(input_comm.latency_ns),
            "dram_load_us": format_us(dram_by_key[("input_chunk", "load")].latency_ns),
            "dram_store_us": 0.0,
        },
        {
            "scope": "Q",
            "tp_local_matrix": f"[16,{args.hidden_size}]x[{args.hidden_size},{q_out}]",
            "per_pe_matrix": f"[16,{in_chunk}]x[{in_chunk},{q_chunk}]",
            "compute_us": to_us(q_macs),
            "communication_us": q_comm_us,
            "dram_load_us": format_us(dram_by_key[("q_weight", "load")].latency_ns),
            "dram_store_us": 0.0,
        },
        {
            "scope": "K",
            "tp_local_matrix": f"[16,{args.hidden_size}]x[{args.hidden_size},{kv_out}]",
            "per_pe_matrix": f"[16,{in_chunk}]x[{in_chunk},{kv_chunk}]",
            "compute_us": to_us(k_macs),
            "communication_us": k_comm_us,
            "dram_load_us": format_us(dram_by_key[("k_weight", "load")].latency_ns),
            "dram_store_us": format_us(dram_by_key[("k_cache", "store")].latency_ns),
        },
        {
            "scope": "V",
            "tp_local_matrix": f"[16,{args.hidden_size}]x[{args.hidden_size},{kv_out}]",
            "per_pe_matrix": f"[16,{in_chunk}]x[{in_chunk},{kv_chunk}]",
            "compute_us": to_us(v_macs),
            "communication_us": k_comm_us,
            "dram_load_us": format_us(dram_by_key[("v_weight", "load")].latency_ns),
            "dram_store_us": format_us(dram_by_key[("v_cache", "store")].latency_ns),
        },
    ]

    compute_us = to_us(q_macs + k_macs + v_macs)
    input_broadcast_us = format_us(input_comm.latency_ns)
    input_load_us = format_us(dram_by_key[("input_chunk", "load")].latency_ns)
    weight_load_us = format_us(dram_by_key[("fused_qkv_weights", "load")].latency_ns)
    left_combined_load_us = format_us(
        dram_by_key[("left_pe_input_and_weights", "load")].latency_ns
    )
    store_us = format_us(dram_by_key[("fused_kv_cache", "store")].latency_ns)
    communication_serial_us = q_comm_us + kv_comm_us
    communication_overlap_us = max(q_comm_us, kv_comm_us)
    input_and_weight_ready_us = input_load_us + max(input_broadcast_us, weight_load_us)
    projection_core_conservative_us = input_and_weight_ready_us + compute_us
    projection_core_optimistic_us = max(
        left_combined_load_us, input_broadcast_us, compute_us
    )
    conservative_us = projection_core_conservative_us + max(communication_serial_us, store_us)
    optimistic_us = projection_core_optimistic_us + max(communication_overlap_us, store_us)

    rows.append({
        "scope": "Fused QKV",
        "tp_local_matrix": f"[16,{args.hidden_size}]x[{args.hidden_size},{q_out + 2 * kv_out}]",
        "per_pe_matrix": f"[16,{in_chunk}]x[{in_chunk},{q_chunk + 2 * kv_chunk}]",
        "compute_us": compute_us,
        "communication_us": input_broadcast_us + communication_serial_us,
        "dram_load_us": left_combined_load_us,
        "dram_store_us": store_us,
    })

    dimensions = {
        "input": [args.batch, args.hidden_size],
        "q_weight_tp": [args.hidden_size, q_out],
        "k_weight_tp": [args.hidden_size, kv_out],
        "v_weight_tp": [args.hidden_size, kv_out],
        "per_pe_input": [args.batch, in_chunk],
        "per_pe_q_weight": [in_chunk, q_chunk],
        "per_pe_kv_weight": [in_chunk, kv_chunk],
    }
    summary = {
        "compute_us": compute_us,
        "input_broadcast_us": input_broadcast_us,
        "input_dram_load_us": input_load_us,
        "weight_dram_load_us": weight_load_us,
        "left_pe_combined_dram_load_us": left_combined_load_us,
        "dram_load_us": left_combined_load_us,
        "dram_store_us": store_us,
        "input_and_weight_ready_us": input_and_weight_ready_us,
        "projection_core_conservative_us": projection_core_conservative_us,
        "projection_core_optimistic_us": projection_core_optimistic_us,
        "q_communication_us": q_comm_us,
        "kv_communication_us": kv_comm_us,
        "communication_serial_us": communication_serial_us,
        "communication_overlap_us": communication_overlap_us,
        "noc_unidirectional_bandwidth_gbps": (
            args.flit_width_bits * args.noc_frequency_ghz / 8.0
        ),
        "e2e_conservative_us": conservative_us,
        "e2e_optimistic_us": optimistic_us,
        "dram_effective_bandwidth_gbps": (
            left_pe_combined_load_bytes / (left_combined_load_us * 1000.0)
        ),
        "dram_peak_bandwidth_gbps": 8 * 16 * args.dram_burst_bytes / args.dram_tck_ns,
    }
    summary["dram_bandwidth_efficiency"] = (
        summary["dram_effective_bandwidth_gbps"] /
        summary["dram_peak_bandwidth_gbps"]
    )
    summary["array_peak_bandwidth_tbps"] = (
        16 * summary["dram_peak_bandwidth_gbps"] / 1000.0
    )
    outputs = write_outputs(args, dimensions, rows, dram_results, comm, summary)

    print("Llama2-70B decode QKV simulation complete")
    print(f"  per-PE fused GEMM        : [16,{in_chunk}] x [{in_chunk},{q_chunk + 2 * kv_chunk}]")
    print(f"  compute                  : {compute_us:.6f} us")
    print(f"  input row broadcast      : {input_broadcast_us:.6f} us")
    print(f"  input DRAM load          : {input_load_us:.6f} us")
    print(f"  weight DRAM load         : {weight_load_us:.6f} us")
    print(f"  left PE combined load    : {left_combined_load_us:.6f} us")
    print(f"  DRAM store               : {store_us:.6f} us")
    print(f"  Q communication          : {q_comm_us:.6f} us")
    print(f"  packed K/V communication : {kv_comm_us:.6f} us")
    print(f"  E2E conservative         : {conservative_us:.6f} us")
    print(f"  E2E optimistic overlap   : {optimistic_us:.6f} us")
    for output in outputs:
        print(f"  output                    : {output}")


if __name__ == "__main__":
    main()
