#!/usr/bin/env python3

"""Explore GEMM mappings on the 4x4 Helios-style PE array.

The model uses BF16 operands, one MAC per MAC unit per cycle, and perfect
compute/DRAM overlap.  Runtime communication consists of input replication
along P_N and output all-reduce along P_K.  The Helios (1, 4, 4) mapping is
also measured with the BookSim collective implementation in this repository.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import collective_latency


ROOT = Path(__file__).resolve().parents[1]
LOGICAL_FACTORS = (1, 2, 4, 8, 16)


@dataclass(frozen=True)
class Hardware:
    pe_count: int = 16
    macs_per_pe: int = 4096
    frequency_ghz: float = 1.0
    bank_bandwidth_gbps: float = 500.0
    bank_capacity_bytes: int = 2 * 1024**3
    element_bytes: int = 2
    flit_width_bits: int = 1024


@dataclass(frozen=True)
class Mapping:
    p_m: int
    p_n: int
    p_k: int

    @property
    def active_pes(self):
        return self.p_m * self.p_n * self.p_k

    def label(self):
        return f"P_M={self.p_m}, P_N={self.p_n}, P_K={self.p_k}"


@dataclass(frozen=True)
class Estimate:
    mapping: Mapping
    compute_cycles: float
    memory_cycles: float
    communication_cycles: float
    total_cycles: float
    local_bytes: int

    @property
    def exposed_compute_cycles(self):
        return (
            self.compute_cycles
            if self.compute_cycles >= self.memory_cycles
            else 0.0
        )

    @property
    def exposed_memory_cycles(self):
        return (
            self.memory_cycles
            if self.memory_cycles > self.compute_cycles
            else 0.0
        )


def ceil_div(a, b):
    return (a + b - 1) // b


def tensor_flits(elements, hw):
    elements_per_flit = hw.flit_width_bits // (8 * hw.element_bytes)
    return ceil_div(elements, elements_per_flit)


def analytical_communication_cycles(local_m, local_n, local_k, mapping, hw):
    """Match the repository's unicast collectives for mapping exploration.

    Broadcast sends one packet to every other P_N participant.  The output
    all-reduce is represented as a centralized reduce plus broadcast.  The
    fixed 14/24-cycle terms reproduce the measured 4-way BookSim collectives;
    they only affect tiny messages and do not change the selected mappings.
    """

    a_flits = tensor_flits(local_m * local_k, hw)
    c_flits = tensor_flits(local_m * local_n, hw)
    broadcast = 0
    all_reduce = 0
    if mapping.p_n > 1:
        broadcast = (mapping.p_n - 1) * a_flits + 14
    if mapping.p_k > 1:
        all_reduce = 2 * (mapping.p_k - 1) * c_flits + 24
    return broadcast + all_reduce


def estimate(m, n, k, mapping, hw, communication_cycles=None):
    local_m = ceil_div(m, mapping.p_m)
    local_n = ceil_div(n, mapping.p_n)
    local_k = ceil_div(k, mapping.p_k)

    local_macs = local_m * local_n * local_k
    compute_cycles = local_macs / hw.macs_per_pe

    # Read one local A tile and one local weight tile, then write one C tile.
    local_elements = local_m * local_k + local_k * local_n + local_m * local_n
    local_bytes = local_elements * hw.element_bytes
    bank_bytes_per_cycle = hw.bank_bandwidth_gbps / hw.frequency_ghz
    memory_cycles = local_bytes / bank_bytes_per_cycle

    if communication_cycles is None:
        communication_cycles = analytical_communication_cycles(
            local_m, local_n, local_k, mapping, hw
        )

    total_cycles = max(compute_cycles, memory_cycles) + communication_cycles
    return Estimate(
        mapping=mapping,
        compute_cycles=compute_cycles,
        memory_cycles=memory_cycles,
        communication_cycles=communication_cycles,
        total_cycles=total_cycles,
        local_bytes=local_bytes,
    )


def candidate_mappings(m, hw):
    for p_m in LOGICAL_FACTORS:
        if p_m > m:
            continue
        for p_n in LOGICAL_FACTORS:
            for p_k in LOGICAL_FACTORS:
                mapping = Mapping(p_m, p_n, p_k)
                if mapping.active_pes <= hw.pe_count:
                    yield mapping


def find_best_mapping(m, n, k, hw):
    feasible = []
    for mapping in candidate_mappings(m, hw):
        result = estimate(m, n, k, mapping, hw)
        if result.local_bytes <= hw.bank_capacity_bytes:
            feasible.append(result)
    return min(feasible, key=lambda item: item.total_cycles)


def measure_helios_booksim(m, n, k, args):
    class ConfigArgs:
        pass

    config_args = ConfigArgs()
    config_args.array_size = 4
    config_args.x_size = (m, k)
    config_args.w_size = (k, n)
    config_args.bitwidth = 16
    config_args.flit_width = args.flit_width
    config_args.noc_frequency_ghz = args.frequency_ghz
    config_args.booksim = args.booksim
    config_args.out_dir = args.out_dir

    configs = collective_latency.make_configs(config_args)
    x_cycles, _ = collective_latency.run_booksim(args.booksim, configs["x_config"])
    reduce_cycles, _ = collective_latency.run_booksim(
        args.booksim, configs["reduce_config"]
    )
    bcast_cycles, _ = collective_latency.run_booksim(
        args.booksim, configs["bcast_config"]
    )
    return {
        "input_broadcast_cycles": x_cycles,
        "output_reduce_cycles": reduce_cycles,
        "output_broadcast_cycles": bcast_cycles,
        "total_cycles": x_cycles + reduce_cycles + bcast_cycles,
    }


def format_cycles(cycles):
    return f"{cycles:.3f}"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze Helios and optimal GEMM mappings on a 4x4 PE array."
    )
    parser.add_argument("--frequency-ghz", type=float, default=1.0)
    parser.add_argument("--bank-bandwidth-gbps", type=float, default=500.0)
    parser.add_argument("--macs-per-pe", type=int, default=4096)
    parser.add_argument("--flit-width", type=int, default=1024)
    parser.add_argument("--booksim", type=Path, default=ROOT / "src" / "booksim")
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "runfiles" / "generated"
    )
    parser.add_argument(
        "--skip-booksim",
        action="store_true",
        help="use the calibrated analytical communication model only",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if min(
        args.frequency_ghz,
        args.bank_bandwidth_gbps,
        args.macs_per_pe,
        args.flit_width,
    ) <= 0:
        raise ValueError("hardware parameters must be positive")
    if not args.booksim.is_absolute():
        args.booksim = ROOT / args.booksim
    if not args.out_dir.is_absolute():
        args.out_dir = ROOT / args.out_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hw = Hardware(
        macs_per_pe=args.macs_per_pe,
        frequency_ghz=args.frequency_ghz,
        bank_bandwidth_gbps=args.bank_bandwidth_gbps,
        flit_width_bits=args.flit_width,
    )
    workloads = (
        ("A", 1, 2048, 2048),
        ("B", 1024, 2048, 2048),
        ("C", 4096, 2048, 2048),
    )
    helios_mapping = Mapping(1, 4, 4)
    booksim_breakdowns = []

    print("Assumptions: BF16, 1 GHz, 1 MAC/cycle/MAC unit, perfect compute-memory overlap")
    print("Helios mapping: P_M=1, P_N=4, P_K=4")
    print()
    header = (
        "case mapping                         raw_compute_cycles raw_memory_cycles "
        "exposed_compute_cycles exposed_memory_cycles communication_cycles total_cycles"
    )
    print(header)
    print("-" * len(header))

    for name, m, n, k in workloads:
        communication = None
        if not args.skip_booksim:
            breakdown = measure_helios_booksim(m, n, k, args)
            booksim_breakdowns.append((name, breakdown))
            communication = breakdown["total_cycles"]
        helios = estimate(
            m, n, k, helios_mapping, hw, communication_cycles=communication
        )
        best = find_best_mapping(m, n, k, hw)
        for label, result in ((f"{name}-Helios", helios), (f"{name}-best", best)):
            print(
                f"{label:<12} {result.mapping.label():<31} "
                f"{format_cycles(result.compute_cycles):>18} "
                f"{format_cycles(result.memory_cycles):>17} "
                f"{format_cycles(result.exposed_compute_cycles):>22} "
                f"{format_cycles(result.exposed_memory_cycles):>21} "
                f"{format_cycles(result.communication_cycles):>20} "
                f"{format_cycles(result.total_cycles):>12}"
            )

    if booksim_breakdowns:
        print()
        print("Helios BookSim communication breakdown (cycles):")
        for name, breakdown in booksim_breakdowns:
            print(
                f"  {name}: input_broadcast="
                f"{format_cycles(breakdown['input_broadcast_cycles'])}, "
                f"reduce={format_cycles(breakdown['output_reduce_cycles'])}, "
                f"output_broadcast="
                f"{format_cycles(breakdown['output_broadcast_cycles'])}, "
                f"total={format_cycles(breakdown['total_cycles'])}"
            )


if __name__ == "__main__":
    main()
