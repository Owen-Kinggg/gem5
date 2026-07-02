#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from qkv_simulator import HERE, ceil_div
from qwen3_decode import (
    DEFAULT_QWEN3_CONFIG,
    ELEM_BYTES,
    apply_qwen3_config,
    compute_time_us,
    dram_time_us,
    noc_time_us,
    qwen3_decode_stages,
    us,
)


BUCKETS = (128, 256, 512, 1024, 4096)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def token_bucket(tokens: int) -> int:
    tokens = max(1, int(tokens))
    for bucket in BUCKETS:
        if tokens <= bucket:
            return bucket
    return BUCKETS[-1]


def stage_overlap(*values: float) -> float:
    return max(values) if values else 0.0


def qwen3_prefill_components(seq_len: int, args: argparse.Namespace) -> dict[str, float]:
    hidden_chunk = args.hidden_size // 4
    q_out_tp = args.num_attention_heads * args.head_dim // args.tp
    kv_out_tp = args.num_kv_heads * args.head_dim // args.tp
    qkv_chunk = (q_out_tp + 2 * kv_out_tp) // 4
    attn_chunk = q_out_tp // 4
    ep_local_experts = args.num_experts // args.ep
    routed_assignments = max(1, ceil_div(seq_len * args.moe_topk, args.ep))
    tokens_per_expert = max(1, ceil_div(routed_assignments, ep_local_experts))
    expert_intermediate = args.moe_intermediate_size // args.tp // 4

    qkv_compute = compute_time_us(seq_len * hidden_chunk * qkv_chunk, args)
    qkv_comm = noc_time_us(seq_len * (hidden_chunk + qkv_chunk) * ELEM_BYTES, args, phases=2.0)
    qkv_dram = dram_time_us(seq_len * hidden_chunk * ELEM_BYTES + hidden_chunk * qkv_chunk * ELEM_BYTES, args)
    qkv_store = dram_time_us(seq_len * 2 * kv_out_tp * ELEM_BYTES, args)
    qkv = stage_overlap(qkv_compute, qkv_comm, qkv_dram) + qkv_store

    causal_scores = seq_len * (seq_len + 1) // 2
    mha_compute = compute_time_us(causal_scores * (2 * args.head_dim + args.softmax_ops_per_score), args)
    mha_comm = noc_time_us(seq_len * (args.head_dim + 2 * kv_out_tp) * ELEM_BYTES, args, phases=3.0)
    mha_load = dram_time_us(seq_len * 2 * kv_out_tp * ELEM_BYTES, args, efficiency=args.kv_dram_efficiency)
    mha = stage_overlap(mha_compute, mha_comm, mha_load)

    oproj_compute = compute_time_us(seq_len * attn_chunk * hidden_chunk, args)
    ln_compute = compute_time_us(seq_len * hidden_chunk * args.layernorm_ops_per_element, args)
    oproj_comm = noc_time_us(seq_len * (attn_chunk + hidden_chunk) * ELEM_BYTES, args, phases=3.0)
    oproj_load = dram_time_us(attn_chunk * hidden_chunk * ELEM_BYTES + 2 * hidden_chunk * ELEM_BYTES, args)
    oproj_ln = stage_overlap(oproj_compute, oproj_comm, oproj_load) + ln_compute

    gate_weight = 2 * hidden_chunk * expert_intermediate * ELEM_BYTES
    down_weight = expert_intermediate * hidden_chunk * ELEM_BYTES
    gate_ops = 2 * tokens_per_expert * hidden_chunk * expert_intermediate
    down_ops = tokens_per_expert * expert_intermediate * hidden_chunk
    swiglu_ops = tokens_per_expert * expert_intermediate * args.swiglu_ops_per_element
    per_expert_compute = compute_time_us(gate_ops + down_ops + swiglu_ops, args)
    per_expert_comm = noc_time_us(tokens_per_expert * (expert_intermediate + hidden_chunk) * ELEM_BYTES, args, phases=2.0)
    per_expert_load = dram_time_us(gate_weight + down_weight, args)
    per_expert_store = dram_time_us(tokens_per_expert * hidden_chunk * ELEM_BYTES, args)
    moe = ep_local_experts * (stage_overlap(per_expert_compute, per_expert_load) + per_expert_comm + per_expert_store)

    return {
        "qkv_us": us(qkv),
        "mha_us": us(mha),
        "oproj_ln_us": us(oproj_ln),
        "moe_us": us(moe),
        "tokens_per_expert": float(tokens_per_expert),
    }


def apply_moe_mapping(moe_us: float, args: argparse.Namespace) -> float:
    if args.moe_schedule == "serial":
        return moe_us
    if args.moe_schedule == "expert_group":
        groups = max(1, min(args.expert_groups, args.num_experts // args.ep))
        efficiency = max(0.55, 0.92 - 0.012 * (groups - 1))
        return moe_us / (groups * efficiency) + args.expert_group_barrier_us
    if args.moe_schedule == "pipeline":
        groups = max(1, min(args.expert_groups, args.num_experts // args.ep))
        efficiency = max(0.60, 0.88 - 0.008 * (groups - 1))
        return moe_us / (groups * efficiency) + 2 * args.expert_group_barrier_us
    raise ValueError(f"Unknown MoE schedule: {args.moe_schedule}")


def mixed_time(prefill_us: float, decode_us: float, args: argparse.Namespace) -> float:
    if args.mixed_prefill_decode == "phase_serial":
        return prefill_us + decode_us
    reserve = max(1, min(args.decode_reserved_pes, 15)) / 16.0
    if args.mixed_prefill_decode == "static_partition":
        prefill_slowdown = 1.0 / max(0.05, 1.0 - reserve)
        decode_slowdown = 1.0 / reserve
        return max(prefill_us * prefill_slowdown, decode_us * decode_slowdown)
    if args.mixed_prefill_decode == "slack_steal":
        decode_bias = max(0.55, 1.0 - 0.02 * args.decode_reserved_pes)
        return max(prefill_us, decode_us * decode_bias) + 0.10 * min(prefill_us, decode_us)
    raise ValueError(f"Unknown mixed prefill/decode policy: {args.mixed_prefill_decode}")


def clone_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    values = vars(args).copy()
    values.update(updates)
    return SimpleNamespace(**values)


def estimate_call(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    delta_prefill = int(row.get("delta_prefill_tokens") or row.get("prompt_tokens") or 1)
    decode_tokens = max(1, int(row.get("decode_tokens") or 1))
    bucket = token_bucket(delta_prefill)
    prefill = qwen3_prefill_components(bucket, args)
    prefill_non_moe = prefill["qkv_us"] + prefill["mha_us"] + prefill["oproj_ln_us"]
    prefill_moe = apply_moe_mapping(prefill["moe_us"], args)
    prefill_layer_us = prefill_non_moe + prefill_moe

    decode_args = clone_args(args, batch=1, decode_tokens=1, input_length=max(bucket, int(row.get("prompt_tokens") or bucket)))
    decode_stages = qwen3_decode_stages(decode_args)
    decode_non_moe = sum(stage.overlap_us for stage in decode_stages if not stage.name.startswith("MoE"))
    decode_moe_raw = sum(stage.overlap_us for stage in decode_stages if stage.name.startswith("MoE"))
    decode_layer_us = decode_non_moe + apply_moe_mapping(decode_moe_raw, args)

    prefill_total = prefill_layer_us * args.num_layers
    decode_total = decode_layer_us * decode_tokens * args.num_layers
    e2e = mixed_time(prefill_total, decode_total, args)
    return {
        "workload": row.get("workload", ""),
        "episode": row.get("episode", ""),
        "step": row.get("step", ""),
        "prompt_tokens": int(row.get("prompt_tokens") or 0),
        "delta_prefill_tokens": delta_prefill,
        "decode_tokens": decode_tokens,
        "bucket": bucket,
        "prefill_us": us(prefill_total),
        "decode_us": us(decode_total),
        "e2e_us": us(e2e),
        "prefill_layer_us": us(prefill_layer_us),
        "decode_layer_us": us(decode_layer_us),
        "moe_schedule": args.moe_schedule,
        "expert_groups": args.expert_groups,
        "mixed_prefill_decode": args.mixed_prefill_decode,
        "decode_reserved_pes": args.decode_reserved_pes,
    }


def replay(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    call_rows = [estimate_call(row, args) for row in rows]
    episode_totals: dict[str, float] = defaultdict(float)
    for row in call_rows:
        episode_totals[str(row["episode"])] += row["e2e_us"]
    total_us = sum(row["e2e_us"] for row in call_rows)
    return {
        "config": {
            "model": args.model_name,
            "num_layers": args.num_layers,
            "moe_schedule": args.moe_schedule,
            "expert_groups": args.expert_groups,
            "mixed_prefill_decode": args.mixed_prefill_decode,
            "decode_reserved_pes": args.decode_reserved_pes,
            "moe_topk": args.moe_topk,
        },
        "summary": {
            "calls": len(call_rows),
            "episodes": len(episode_totals),
            "total_us": us(total_us),
            "mean_call_us": us(total_us / len(call_rows)) if call_rows else 0.0,
            "mean_episode_us": us(total_us / len(episode_totals)) if episode_totals else 0.0,
        },
        "episodes": [{"episode": key, "e2e_us": us(value)} for key, value in sorted(episode_totals.items())],
        "calls": call_rows,
    }


def baseline_args(args: argparse.Namespace) -> argparse.Namespace:
    return clone_args(
        args,
        moe_schedule="serial",
        expert_groups=1,
        mixed_prefill_decode="phase_serial",
        decode_reserved_pes=4,
        moe_topk=args.baseline_moe_topk,
    )


def sweep(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    base = replay(rows, baseline_args(args))["summary"]["total_us"]
    results = []
    for policy in ("phase_serial", "static_partition", "slack_steal"):
        for schedule in ("serial", "expert_group", "pipeline"):
            groups_iter = (1,) if schedule == "serial" else (1, 2, 4, 8, 16, 32)
            for groups in groups_iter:
                cfg = clone_args(
                    args,
                    mixed_prefill_decode=policy,
                    moe_schedule=schedule,
                    expert_groups=groups,
                )
                summary = replay(rows, cfg)["summary"]
                total = summary["total_us"]
                results.append(
                    {
                        "mixed_prefill_decode": policy,
                        "moe_schedule": schedule,
                        "expert_groups": groups,
                        "decode_reserved_pes": args.decode_reserved_pes,
                        "total_us": total,
                        "speedup_vs_baseline": us(base / total) if total else 0.0,
                        "mean_call_us": summary["mean_call_us"],
                    }
                )
    return sorted(results, key=lambda item: item["total_us"])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay standard AI-agent LLM traces on the Qwen3 3DDRAM model.")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "agent_trace_replay.json")
    parser.add_argument("--sweep-output", type=Path, default=HERE / "results" / "agent_mapping_sweep.csv")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_QWEN3_CONFIG)
    parser.add_argument("--num-layers", type=int, default=94)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--ep", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--num-attention-heads", type=int, default=None)
    parser.add_argument("--num-kv-heads", type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--num-experts-per-tok", type=int, default=None)
    parser.add_argument("--moe-intermediate-size", type=int, default=None)
    parser.add_argument("--moe-topk", type=int, default=8)
    parser.add_argument("--baseline-moe-topk", type=int, default=8)
    parser.add_argument("--moe-schedule", choices=("serial", "expert_group", "pipeline"), default="expert_group")
    parser.add_argument("--expert-groups", type=int, default=8)
    parser.add_argument("--expert-group-barrier-us", type=float, default=0.08)
    parser.add_argument("--mixed-prefill-decode", choices=("phase_serial", "static_partition", "slack_steal"), default="slack_steal")
    parser.add_argument("--decode-reserved-pes", type=int, default=4)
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_qwen3_config(args)
    rows = read_jsonl(args.trace)
    result = replay(rows, args)
    base = replay(rows, baseline_args(args))
    result["baseline"] = base["summary"]
    result["summary"]["speedup_vs_baseline"] = us(base["summary"]["total_us"] / result["summary"]["total_us"]) if result["summary"]["total_us"] else 0.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Agent trace replay complete")
    print(f"  calls                     : {result['summary']['calls']}")
    print(f"  baseline total            : {base['summary']['total_us']:.6f} us")
    print(f"  optimized total           : {result['summary']['total_us']:.6f} us")
    print(f"  speedup vs baseline       : {result['summary']['speedup_vs_baseline']:.6f}x")
    print(f"  output                    : {args.output}")

    if args.sweep:
        rows_out = sweep(rows, args)
        write_csv(args.sweep_output, rows_out)
        best = rows_out[0] if rows_out else {}
        print(f"  sweep output              : {args.sweep_output}")
        if best:
            print(
                "  best mapping              : "
                f"{best['mixed_prefill_decode']} / {best['moe_schedule']} g={best['expert_groups']} "
                f"speedup={best['speedup_vs_baseline']:.6f}x"
            )


if __name__ == "__main__":
    main()
