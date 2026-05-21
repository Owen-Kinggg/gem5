#!/usr/bin/env python3
import argparse
import math
import re
import subprocess
from pathlib import Path


def parse_args():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Generate a single-bank 3DDRAM matmul trace and run Ramulator2."
    )
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--elem-bytes", type=int, default=2)
    parser.add_argument("--burst-bytes", type=int, default=32)
    parser.add_argument(
        "--bank-bits",
        type=int,
        default=0,
        help="Number of bank address bits. Use 4 for 16-bank striping.",
    )
    parser.add_argument("--row-bits", type=int, default=13)
    parser.add_argument("--col-bits", type=int, default=7)
    parser.add_argument(
        "--dram-freq-mhz",
        type=float,
        default=800.0,
        help="DRAM clock frequency in MHz. Determines tCK for converting Ramulator2 cycles to time.",
    )
    parser.add_argument(
        "--logic-freq-mhz",
        type=float,
        default=1000.0,
        help="Logic die clock frequency in MHz. Used to express latency in logic-die cycles.",
    )
    parser.add_argument(
        "--loop-order",
        choices=("kn", "nk"),
        default="kn",
        help="kn streams W rows; nk computes one output element at a time.",
    )
    parser.add_argument(
        "--no-coalesce",
        action="store_true",
        help="Emit one DRAM request per 2B element access instead of merging consecutive accesses to the same burst.",
    )
    parser.add_argument(
        "--x-in-dram",
        action="store_true",
        help="Also emit reads for x. By default only W reads and optional Y writes touch DRAM.",
    )
    parser.add_argument(
        "--no-y-in-dram",
        action="store_false",
        dest="y_in_dram",
        help="Do not emit stores for y.",
    )
    parser.set_defaults(y_in_dram=True)
    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Output trace path. Defaults to ./tmp with a parameterized name.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "3ddram_ramulator2.yaml",
        help="Ramulator2 config path.",
    )
    parser.add_argument(
        "--ramulator",
        type=Path,
        default=root / "build" / "ramulator2",
        help="Ramulator2 executable path.",
    )
    parser.add_argument("--emit-only", action="store_true")
    args = parser.parse_args()
    if args.dram_freq_mhz <= 0:
        parser.error("--dram-freq-mhz must be positive.")
    if args.logic_freq_mhz <= 0:
        parser.error("--logic-freq-mhz must be positive.")
    args.dram_tck_ns = 1000.0 / args.dram_freq_mhz
    args.logic_tck_ns = 1000.0 / args.logic_freq_mhz
    if args.bank_bits < 0:
        parser.error("--bank-bits must be non-negative.")
    if args.trace is None:
        banks = 1 << args.bank_bits
        args.trace = Path.cwd() / "tmp" / (
            f"matmul_m{args.m}_n{args.n}_k{args.k}_read_{banks}bank.trace"
        )
    return args


class TraceBuilder:
    def __init__(self, args):
        self.args = args
        self.lines = []
        self.last = None
        self.reads = 0
        self.writes = 0
        self.skipped = 0

        self.num_banks = 1 << args.bank_bits
        self.bursts_per_row = 1 << args.col_bits
        self.bursts_per_aggregate_row = self.bursts_per_row * self.num_banks
        self.w_bursts = math.ceil(args.k * args.n * args.elem_bytes / args.burst_bytes)
        self.x_bursts = math.ceil(args.k * args.elem_bytes / args.burst_bytes)
        self.y_bursts = math.ceil(args.m * args.n * args.elem_bytes / args.burst_bytes)
        self.w_base = 0
        self.x_base = self.w_base + self.w_bursts
        self.y_base = self.x_base + self.x_bursts

    def burst_to_addr(self, burst_index):
        row = burst_index // self.bursts_per_aggregate_row
        row_offset = burst_index % self.bursts_per_aggregate_row
        bank = row_offset % self.num_banks
        col = row_offset // self.num_banks
        tx_offset = int(math.log2(self.args.burst_bytes))
        addr = (col << (self.args.row_bits + self.args.bank_bits))
        addr |= row << self.args.bank_bits
        addr |= bank
        return addr << tx_offset

    def element_burst(self, base_burst, element_index):
        byte_offset = element_index * self.args.elem_bytes
        return base_burst + byte_offset // self.args.burst_bytes

    def emit(self, op, burst_index):
        addr = self.burst_to_addr(burst_index)
        item = (op, addr)
        if not self.args.no_coalesce and item == self.last:
            self.skipped += 1
            return
        self.lines.append(f"{op} 0x{addr:x}\n")
        self.last = item
        if op == "LD":
            self.reads += 1
        else:
            self.writes += 1

    def emit_x(self, k):
        if self.args.x_in_dram:
            self.emit("LD", self.element_burst(self.x_base, k))

    def emit_w(self, k, n):
        # W is stored row-major as W[k][n].
        self.emit("LD", self.element_burst(self.w_base, k * self.args.n + n))

    def emit_y(self, n):
        if self.args.y_in_dram:
            self.emit("ST", self.element_burst(self.y_base, n))

    def generate(self):
        if self.args.m != 1:
            raise ValueError("This script currently models m=1 only.")

        if self.args.loop_order == "kn":
            for k in range(self.args.k):
                self.emit_x(k)
                for n in range(self.args.n):
                    self.emit_w(k, n)
            for n in range(self.args.n):
                self.emit_y(n)
        else:
            for n in range(self.args.n):
                for k in range(self.args.k):
                    self.emit_x(k)
                    self.emit_w(k, n)
                self.emit_y(n)

    def write(self):
        self.args.trace.parent.mkdir(parents=True, exist_ok=True)
        self.args.trace.write_text("".join(self.lines))


def parse_stats(stdout):
    stats = {}
    for name in (
        "total_num_read_requests",
        "total_num_write_requests",
        "memory_system_cycles",
    ):
        match = re.search(rf"\b{name}:\s*([0-9.]+)", stdout)
        if match:
            stats[name] = float(match.group(1)) if "." in match.group(1) else int(match.group(1))
    for name in ("row_hits", "row_misses", "row_conflicts"):
        values = [
            int(match.group(1))
            for match in re.finditer(rf"\b{name}_\d+:\s*([0-9]+)", stdout)
        ]
        if values:
            stats[name] = sum(values)
    avg_latencies = [
        float(match.group(1))
        for match in re.finditer(r"\bavg_read_latency_\d+:\s*([0-9.]+)", stdout)
    ]
    if avg_latencies:
        stats["avg_read_latency"] = sum(avg_latencies) / len(avg_latencies)
    return stats


def run_ramulator(args):
    cmd = [
        str(args.ramulator),
        "-f",
        str(args.config),
        "-p",
        f"Frontend.path={args.trace}",
    ]
    if args.bank_bits > 0:
        banks = 1 << args.bank_bits
        cmd.extend(
            [
                "-p",
                f"MemorySystem.DRAM.org.bank={banks}",
                "-p",
                f"MemorySystem.DRAM.org.density={256 * banks}",
            ]
        )
    result = subprocess.run(cmd, cwd=args.ramulator.parent, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)
    return result.stdout


def main():
    args = parse_args()
    # Resolve key paths to absolute paths so subprocess cwd won't break relative paths
    args.trace = args.trace.resolve()
    args.config = args.config.resolve()
    args.ramulator = args.ramulator.resolve()
    builder = TraceBuilder(args)
    builder.generate()
    builder.write()

    print(f"trace: {args.trace}")
    print(f"generated_requests: reads={builder.reads} writes={builder.writes} total={len(builder.lines)}")
    print(f"coalesced_element_accesses: {builder.skipped}")

    if args.emit_only:
        return

    stdout = run_ramulator(args)
    stats = parse_stats(stdout)
    cycles = stats.get("memory_system_cycles")
    if cycles is None:
        print(stdout)
        raise RuntimeError("Could not parse memory_system_cycles from Ramulator output.")

    latency_ns = cycles * args.dram_tck_ns
    logic_cycles = latency_ns / args.logic_tck_ns
    print(f"ramulator_reads: {stats.get('total_num_read_requests', 'n/a')}")
    print(f"ramulator_writes: {stats.get('total_num_write_requests', 'n/a')}")
    print(f"memory_system_cycles: {cycles}")
    print(f"dram_clock: freq_mhz={args.dram_freq_mhz:.3f} tck_ns={args.dram_tck_ns:.6f}")
    print(f"logic_clock: freq_mhz={args.logic_freq_mhz:.3f} tck_ns={args.logic_tck_ns:.6f}")
    print(f"latency_ns: {latency_ns:.3f}")
    print(f"latency_logic_cycles: {logic_cycles:.1f}")
    print(
        "row_stats: "
        f"hits={stats.get('row_hits', 'n/a')} "
        f"misses={stats.get('row_misses', 'n/a')} "
        f"conflicts={stats.get('row_conflicts', 'n/a')}"
    )


if __name__ == "__main__":
    main()
