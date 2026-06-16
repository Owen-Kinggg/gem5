#!/usr/bin/env python3

import argparse
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BF16_BITS = 16
DEFAULT_FLIT_WIDTH = 1024
DEFAULT_VC_BUFFER_SIZE = 256
REFERENCE_NODE_NM = 32
REFERENCE_METAL_PITCH_MM = 0.000080


def router_area_mm2(vc_buffer_size, flit_width, process_nm):
    ports = 5
    num_vcs = 8
    metal_pitch = REFERENCE_METAL_PITCH_MM * process_nm / REFERENCE_NODE_NM
    crossbar_pitch = 2 * metal_pitch

    buffer_words = num_vcs * vc_buffer_size
    buffer_area = (
        ports * (flit_width * 8) * (buffer_words * 6) * metal_pitch**2
    )
    crossbar_area = (
        ports * flit_width * crossbar_pitch
    ) * (ports * flit_width * crossbar_pitch)
    output_area = flit_width * (ports * 16 * 8) * metal_pitch**2
    return buffer_area + crossbar_area + output_area


def ceil_div(a, b):
    return (a + b - 1) // b


def matrix_flits(shape, bitwidth, flit_width):
    elements = shape[0] * shape[1]
    return max(1, ceil_div(elements * bitwidth, flit_width))


def mesh_config(
    array_size, traffic, packet_size, vc_buffer_size, flit_width, classes=1
):
    nodes = array_size * array_size
    sources = "{" + ",".join(str(node) for node in range(nodes)) + "}"
    return f"""topology = mesh;
k = {array_size};
n = 2;

routing_function = dor;

num_vcs = 8;
vc_buf_size = {vc_buffer_size};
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
channel_width = {flit_width};

sim_type = batch;
classes = {classes};
batch_size = {array_size - 1};
batch_count = 1;
batch_sources = {sources};
max_outstanding_requests = 0;

traffic = {traffic};
packet_size = {packet_size};
use_read_write = 0;

include_queuing = 1;
seed = 0;
"""


def run_booksim(booksim, config):
    proc = subprocess.run(
        [str(booksim), str(config)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    matches = re.findall(r"Maximum batch duration = ([0-9.]+)", proc.stdout)
    if not matches:
        raise RuntimeError(
            f"BookSim failed or produced no batch duration for {config}\n{proc.stdout}"
        )
    return float(matches[-1])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure concurrent row-A and column-W all-gather latency on a mesh."
    )
    parser.add_argument("--array-size", type=int, required=True, help="PE array edge length")
    parser.add_argument(
        "--x-size", type=int, nargs=2, required=True, metavar=("ROWS", "COLS"),
        help="shape of the local A matrix held by each PE",
    )
    parser.add_argument(
        "--w-size", type=int, nargs=2, required=True, metavar=("ROWS", "COLS"),
        help="shape of the local W matrix held by each PE",
    )
    parser.add_argument(
        "--flit-width", type=int, default=DEFAULT_FLIT_WIDTH,
        help="flit width in bits (default: 1024)",
    )
    parser.add_argument(
        "--noc-frequency-ghz", type=float, default=1.0,
        help="NoC frequency in GHz, used to report bandwidth and time (default: 1.0)",
    )
    parser.add_argument(
        "--vc-buffer-size", type=int, default=DEFAULT_VC_BUFFER_SIZE,
        help="depth of each VC in flits (default: 512)",
    )
    parser.add_argument("--booksim", type=Path, default=ROOT / "src" / "booksim")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runfiles" / "generated")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.array_size <= 1:
        raise ValueError("--array-size must be greater than 1")
    if min(
        *args.x_size,
        *args.w_size,
        args.flit_width,
        args.vc_buffer_size,
        args.noc_frequency_ghz,
    ) <= 0:
        raise ValueError("matrix dimensions, flit width, and VC buffer size must be positive")

    booksim = args.booksim if args.booksim.is_absolute() else ROOT / args.booksim
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    a_flits = matrix_flits(args.x_size, BF16_BITS, args.flit_width)
    w_flits = matrix_flits(args.w_size, BF16_BITS, args.flit_width)
    suffix = (
        f"{args.array_size}x{args.array_size}_bf16_"
        f"a{args.x_size[0]}x{args.x_size[1]}_w{args.w_size[0]}x{args.w_size[1]}_"
        f"vc{args.vc_buffer_size}"
    )
    a_config = out_dir / f"a_row_all_gather_{suffix}.cfg"
    w_config = out_dir / f"w_col_all_gather_{suffix}.cfg"
    combined_config = out_dir / f"2d_all_gather_{suffix}.cfg"

    a_config.write_text(
        mesh_config(
            args.array_size,
            f"row_bcast({args.array_size})",
            a_flits,
            args.vc_buffer_size,
            args.flit_width,
        ),
        encoding="utf-8",
    )
    w_config.write_text(
        mesh_config(
            args.array_size,
            f"col_all_gather({args.array_size})",
            w_flits,
            args.vc_buffer_size,
            args.flit_width,
        ),
        encoding="utf-8",
    )
    combined_config.write_text(
        mesh_config(
            args.array_size,
            f"{{row_bcast({args.array_size}),col_all_gather({args.array_size})}}",
            f"{{{a_flits},{w_flits}}}",
            args.vc_buffer_size,
            args.flit_width,
            classes=2,
        ),
        encoding="utf-8",
    )

    a_latency = run_booksim(booksim, a_config)
    w_latency = run_booksim(booksim, w_config)
    combined_latency = run_booksim(booksim, combined_config)

    print("2D all-gather configuration:")
    print(f"  PE array                 = {args.array_size} x {args.array_size}")
    print(f"  datatype                 = BF16 ({BF16_BITS} bit)")
    bandwidth_gbps = args.flit_width * args.noc_frequency_ghz / 8
    print(f"  NoC frequency            = {args.noc_frequency_ghz:g} GHz")
    print(f"  link bandwidth           = {bandwidth_gbps:g} GB/s per direction")
    print(f"  VC buffer depth          = {args.vc_buffer_size} flits per VC")
    router_buffer_kib = (
        5 * 8 * args.vc_buffer_size * args.flit_width / 8 / 1024
    )
    print(f"  buffer per 5-port router = {router_buffer_kib:g} KiB")
    print("  estimated router area    = " + ", ".join(
        f"{node}nm: {router_area_mm2(args.vc_buffer_size, args.flit_width, node):.3f} mm^2"
        for node in (28, 12)
    ))
    print(f"  local A matrix per PE    = {tuple(args.x_size)} -> {a_flits} flits")
    print(f"  local W matrix per PE    = {tuple(args.w_size)} -> {w_flits} flits")
    print(f"  packets sent per PE      = {args.array_size - 1} per all-gather")
    print()
    print("BookSim results:")
    print(f"  A row all-gather         = {a_latency:g} cycles")
    print(f"  W column all-gather      = {w_latency:g} cycles")
    print(f"  concurrent A + W         = {combined_latency:g} cycles")
    print(f"  sequential completion    = {a_latency + w_latency:g} cycles")


if __name__ == "__main__":
    main()
