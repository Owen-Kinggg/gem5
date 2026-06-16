#!/usr/bin/env python3

import argparse
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def ceil_div(a, b):
    return (a + b - 1) // b


def node_list(values):
    return "{" + ",".join(str(v) for v in values) + "}"


def packet_flits(elements, bitwidth, flit_width):
    return max(1, ceil_div(elements * bitwidth, flit_width))


def mesh_config(
    array_size, batch_size, batch_sources, traffic, packet_size, flit_width
):
    vc_buf_size = max(128, packet_size)
    return f"""topology = mesh;
k = {array_size};
n = 2;

routing_function = dor;

num_vcs = 8;
vc_buf_size = {vc_buf_size};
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
batch_size = {batch_size};
batch_count = 1;
batch_sources = {node_list(batch_sources)};
max_outstanding_requests = 0;

traffic = {traffic};
packet_size = {packet_size};
use_read_write = 0;

include_queuing = 1;
seed = 0;
"""


def write_config(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_booksim(booksim, config):
    proc = subprocess.run(
        [str(booksim), str(config)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    match = re.findall(r"Maximum batch duration = ([0-9.]+)", proc.stdout)
    if not match:
        raise RuntimeError(f"Cannot parse BookSim output for {config}\n{proc.stdout}")
    return float(match[-1]), proc.stdout


def make_configs(args):
    array_size = args.array_size
    x_rows, x_cols = args.x_size
    w_rows, w_cols = args.w_size
    root_row = (array_size - 1) // 2

    if w_rows != w_cols:
        raise ValueError("当前脚本假设 W 是方阵，请传入 --w-size w w")
    if x_cols != w_rows:
        raise ValueError("矩阵乘法维度不匹配：X 的列数需要等于 W 的行数")

    x_chunk_cols = ceil_div(x_cols, array_size)
    y_chunk_cols = ceil_div(w_cols, array_size)
    x_flits = packet_flits(x_rows * x_chunk_cols, args.bitwidth, args.flit_width)
    y_flits = packet_flits(x_rows * y_chunk_cols, args.bitwidth, args.flit_width)

    mid_col = array_size // 2
    x_sources = [row * array_size + mid_col for row in range(array_size)]
    x_traffic = f"row_mid_bcast({array_size})"

    root_sources = [root_row * array_size + col for col in range(array_size)]
    reduce_sources = [
        row * array_size + col
        for row in range(array_size)
        for col in range(array_size)
        if row != root_row
    ]

    out_dir = args.out_dir
    suffix = f"{array_size}x{array_size}_{args.bitwidth}b_x{x_rows}x{x_cols}_w{w_rows}x{w_cols}"
    x_config = out_dir / f"x_middle_{suffix}.cfg"
    reduce_config = out_dir / f"y_reduce_{suffix}.cfg"
    bcast_config = out_dir / f"y_bcast_{suffix}.cfg"

    write_config(
        x_config,
        mesh_config(
            array_size=array_size,
            batch_size=array_size - 1,
            batch_sources=x_sources,
            traffic=x_traffic,
            packet_size=x_flits,
            flit_width=args.flit_width,
        ),
    )
    write_config(
        reduce_config,
        mesh_config(
            array_size=array_size,
            batch_size=1,
            batch_sources=reduce_sources,
            traffic=f"col_reduce({{{array_size},{root_row}}})",
            packet_size=y_flits,
            flit_width=args.flit_width,
        ),
    )
    write_config(
        bcast_config,
        mesh_config(
            array_size=array_size,
            batch_size=array_size - 1,
            batch_sources=root_sources,
            traffic=f"col_bcast({{{array_size},{root_row}}})",
            packet_size=y_flits,
            flit_width=args.flit_width,
        ),
    )

    return {
        "x_config": x_config,
        "reduce_config": reduce_config,
        "bcast_config": bcast_config,
        "x_flits": x_flits,
        "y_flits": y_flits,
        "x_chunk_shape": (x_rows, x_chunk_cols),
        "y_chunk_shape": (x_rows, y_chunk_cols),
        "root_row": root_row,
        "x_sources": x_sources,
        "root_sources": root_sources,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate BookSim configs and measure X broadcast / Y all-reduce latency."
    )
    parser.add_argument("--array-size", type=int, required=True, help="PE 阵列边长，例如 4 或 16")
    parser.add_argument("--bitwidth", type=int, choices=[8, 16], required=True, help="数据位宽")
    parser.add_argument("--x-size", type=int, nargs=2, metavar=("X_ROWS", "X_COLS"), required=True)
    parser.add_argument("--w-size", type=int, nargs=2, metavar=("W_ROWS", "W_COLS"), required=True)
    parser.add_argument("--flit-width", type=int, default=1024, help="flit 宽度，默认 1024 bit")
    parser.add_argument(
        "--noc-frequency-ghz", type=float, default=1.0,
        help="NoC frequency in GHz, used to report bandwidth and time (default: 1.0)",
    )
    parser.add_argument("--booksim", type=Path, default=ROOT / "src" / "booksim")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runfiles" / "generated")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.array_size <= 1:
        raise ValueError("--array-size 必须大于 1")
    if args.flit_width <= 0 or args.noc_frequency_ghz <= 0:
        raise ValueError("--flit-width and --noc-frequency-ghz must be positive")
    if not args.out_dir.is_absolute():
        args.out_dir = ROOT / args.out_dir
    if not args.booksim.is_absolute():
        args.booksim = ROOT / args.booksim

    configs = make_configs(args)

    print("生成的配置文件：")
    print(f"  X broadcast : {configs['x_config'].relative_to(ROOT)}")
    print(f"  Y reduce    : {configs['reduce_config'].relative_to(ROOT)}")
    print(f"  Y broadcast : {configs['bcast_config'].relative_to(ROOT)}")
    print()
    print("自动换算：")
    print(f"  X 每行广播 chunk = {configs['x_chunk_shape']} -> {configs['x_flits']} flits")
    print(f"  Y 每列 all-reduce chunk = {configs['y_chunk_shape']} -> {configs['y_flits']} flits")
    print(f"  Y all-reduce root row = {configs['root_row']}")
    bandwidth_gbps = args.flit_width * args.noc_frequency_ghz / 8
    print(f"  单向单链路带宽 = {bandwidth_gbps:g} GB/s")
    print(f"  双向聚合带宽   = {2 * bandwidth_gbps:g} GB/s")

    print()
    x_latency, _ = run_booksim(args.booksim, configs["x_config"])
    reduce_latency, _ = run_booksim(args.booksim, configs["reduce_config"])
    bcast_latency, _ = run_booksim(args.booksim, configs["bcast_config"])

    print("BookSim 测量结果：")
    print(f"  X broadcast latency            = {x_latency:g} cycles")
    print(f"  Y reduce latency               = {reduce_latency:g} cycles")
    print(f"  Y broadcast latency            = {bcast_latency:g} cycles")
    print(f"  Y all-reduce communication     = {reduce_latency + bcast_latency:g} cycles")


if __name__ == "__main__":
    main()
