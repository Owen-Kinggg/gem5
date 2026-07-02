#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from qkv_simulator import HERE, ceil_div, load_model_config


DEFAULT_QWEN3_CONFIG = HERE / "config" / "qwen3.json"
ELEM_BYTES = 2


@dataclass(frozen=True)
class Stage:
    name: str
    compute_us: float
    communication_us: float
    dram_load_us: float
    dram_store_us: float

    @property
    def conservative_us(self) -> float:
        return self.compute_us + self.communication_us + self.dram_load_us + self.dram_store_us

    @property
    def overlap_us(self) -> float:
        return max(self.compute_us, self.communication_us, self.dram_load_us, self.dram_store_us)


def us(value: float) -> float:
    return round(value, 6)


def dram_time_us(byte_count: int, args: argparse.Namespace, *, efficiency: float = 0.58) -> float:
    # Per-PE peak bandwidth follows the existing simAI hardware note:
    # 8 channels * 16 banks/channel * burst bytes / tCK.
    peak_gbps = 8 * 16 * args.dram_burst_bytes / args.dram_tck_ns
    return byte_count / (peak_gbps * efficiency * 1000.0) + args.dram_fixed_us


def noc_time_us(byte_count: int, args: argparse.Namespace, *, phases: float = 1.0) -> float:
    bandwidth_gbps = args.flit_width_bits * args.noc_frequency_ghz / 8.0
    payload_us = byte_count / (bandwidth_gbps * 1000.0)
    router_us = args.noc_base_cycles / (args.noc_frequency_ghz * 1000.0)
    return phases * (payload_us + router_us)


def compute_time_us(ops: float, args: argparse.Namespace, *, pe_fraction: float = 1.0) -> float:
    capacity = args.macs_per_pe * args.compute_frequency_ghz * 1e9 * args.compute_utilization
    return ops / (capacity * pe_fraction) * 1e6


def apply_qwen3_config(args: argparse.Namespace) -> None:
    config = load_model_config(args.model_config)
    args.hidden_size = args.hidden_size or int(config["hidden_size"])
    args.num_attention_heads = args.num_attention_heads or int(config["num_attention_heads"])
    args.num_kv_heads = args.num_kv_heads or int(config["num_key_value_heads"])
    args.head_dim = args.head_dim or int(config.get("head_dim", args.hidden_size // args.num_attention_heads))
    args.num_experts = args.num_experts or int(config["num_experts"])
    args.num_experts_per_tok = args.num_experts_per_tok or int(config["num_experts_per_tok"])
    args.moe_intermediate_size = args.moe_intermediate_size or int(config["moe_intermediate_size"])
    args.model_name = config.get("_name_or_path", "Qwen/Qwen3-235B-A22B")


def qwen3_decode_stages(args: argparse.Namespace) -> list[Stage]:
    apply_qwen3_config(args)
    if args.num_attention_heads % args.tp or args.num_kv_heads % args.tp:
        raise ValueError("TP must evenly divide Q and KV heads")
    if args.hidden_size % 4:
        raise ValueError("hidden_size must divide across 4 PE columns")
    if args.batch < 1 or args.decode_tokens < 1:
        raise ValueError("batch and decode_tokens must be positive")

    tokens = args.batch * args.decode_tokens
    hidden_chunk = args.hidden_size // 4
    q_out_tp = args.num_attention_heads * args.head_dim // args.tp
    kv_out_tp = args.num_kv_heads * args.head_dim // args.tp
    qkv_chunk = (q_out_tp + 2 * kv_out_tp) // 4
    local_attn_dim = q_out_tp
    attn_chunk = local_attn_dim // 4
    ep_local_experts = args.num_experts // args.ep
    routed_assignments = max(1, ceil_div(tokens * args.num_experts_per_tok, args.ep))
    tokens_per_expert = max(1, ceil_div(routed_assignments, ep_local_experts))
    expert_intermediate = args.moe_intermediate_size // args.tp // 4

    qkv_weight_bytes = hidden_chunk * qkv_chunk * ELEM_BYTES
    qkv_input_bytes = tokens * hidden_chunk * ELEM_BYTES
    qkv_output_bytes = tokens * qkv_chunk * ELEM_BYTES
    qkv_ops = tokens * hidden_chunk * qkv_chunk
    qkv = Stage(
        "QKV generation",
        us(compute_time_us(qkv_ops, args)),
        us(noc_time_us(qkv_input_bytes + qkv_output_bytes, args, phases=2.0)),
        us(dram_time_us(qkv_input_bytes + qkv_weight_bytes, args)),
        us(dram_time_us(tokens * 2 * kv_out_tp * ELEM_BYTES, args)),
    )

    q_heads_tp = args.num_attention_heads // args.tp
    kv_cache_bytes = tokens * args.input_length * 2 * (args.num_kv_heads // args.tp) * args.head_dim * ELEM_BYTES
    attn_ops = tokens * q_heads_tp * args.input_length * (2 * args.head_dim + args.softmax_ops_per_score)
    mha = Stage(
        "MHA KV-cache attention",
        us(compute_time_us(attn_ops, args)),
        0.0,
        us(dram_time_us(kv_cache_bytes, args, efficiency=args.kv_dram_efficiency)),
        0.0,
    )

    oproj_weight_bytes = attn_chunk * hidden_chunk * ELEM_BYTES
    oproj_ops = tokens * attn_chunk * hidden_chunk
    ln_ops = tokens * hidden_chunk * args.layernorm_ops_per_element
    oproj = Stage(
        "Output projection + LN",
        us(compute_time_us(oproj_ops + ln_ops, args)),
        us(noc_time_us(tokens * (local_attn_dim + args.hidden_size) * ELEM_BYTES, args, phases=3.0)),
        us(dram_time_us(oproj_weight_bytes + 2 * hidden_chunk * ELEM_BYTES, args)),
        0.0,
    )

    gate_weight_bytes = 2 * hidden_chunk * expert_intermediate * ELEM_BYTES
    down_weight_bytes = expert_intermediate * hidden_chunk * ELEM_BYTES
    gate_ops = 2 * tokens_per_expert * hidden_chunk * expert_intermediate
    down_ops = tokens_per_expert * expert_intermediate * hidden_chunk
    swiglu_ops = tokens_per_expert * expert_intermediate * args.swiglu_ops_per_element
    per_expert_compute = compute_time_us(gate_ops + down_ops + swiglu_ops, args)
    per_expert_comm = noc_time_us(tokens_per_expert * (expert_intermediate + hidden_chunk) * ELEM_BYTES, args, phases=2.0)
    per_expert_load = dram_time_us(gate_weight_bytes + down_weight_bytes, args)
    per_expert_store = dram_time_us(tokens_per_expert * hidden_chunk * ELEM_BYTES, args)
    moe = Stage(
        "MoE gate/up/down",
        us(per_expert_compute * ep_local_experts),
        us(per_expert_comm * ep_local_experts),
        us(per_expert_load * ep_local_experts),
        us(per_expert_store * ep_local_experts),
    )
    return [qkv, mha, oproj, moe]


def summarize(stages: list[Stage], args: argparse.Namespace) -> dict[str, object]:
    conservative = sum(stage.conservative_us for stage in stages)
    overlap = sum(stage.overlap_us for stage in stages)
    return {
        "model": args.model_name,
        "batch": args.batch,
        "decode_tokens": args.decode_tokens,
        "input_length": args.input_length,
        "tp": args.tp,
        "ep": args.ep,
        "stages": [asdict(stage) | {"conservative_us": us(stage.conservative_us), "overlap_us": us(stage.overlap_us)} for stage in stages],
        "summary": {
            "e2e_conservative_us_per_layer": us(conservative),
            "e2e_overlap_us_per_layer": us(overlap),
            "dominant_stage": max(stages, key=lambda item: item.overlap_us).name,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analytical Qwen3-MoE decode model for one 4x4 3DDRAM logic-die device.")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_QWEN3_CONFIG)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--decode-tokens", type=int, default=1)
    parser.add_argument("--input-length", type=int, default=512)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--ep", type=int, default=4)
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
    parser.add_argument("--noc-base-cycles", type=float, default=16.0)
    parser.add_argument("--dram-tck-ns", type=float, default=2.0)
    parser.add_argument("--dram-burst-bytes", type=int, default=32)
    parser.add_argument("--dram-fixed-us", type=float, default=0.03)
    parser.add_argument("--kv-dram-efficiency", type=float, default=0.70)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "qwen3_decode_latency.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages = qwen3_decode_stages(args)
    result = summarize(stages, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = result["summary"]
    print("Qwen3 decode simulation complete")
    print(f"  input_length              : {args.input_length}")
    print(f"  decode_tokens             : {args.decode_tokens}")
    print(f"  E2E conservative/layer    : {summary['e2e_conservative_us_per_layer']:.6f} us")
    print(f"  E2E overlap/layer         : {summary['e2e_overlap_us_per_layer']:.6f} us")
    print(f"  dominant stage            : {summary['dominant_stage']}")
    print(f"  output                    : {args.output}")


if __name__ == "__main__":
    main()
