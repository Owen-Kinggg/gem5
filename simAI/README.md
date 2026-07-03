# Simualate with simAI

Llama 2 70B 128卡（TP8-DP2-PP8）训练 global batch size 64，micro batch=1，seq length=4096

```sh
cd gem5/simAI
python prefill_llama.py
```

Qwen3-235B MoE 256卡 （TP4-DP2-PP8-EP4）训练 global batch size 64，micro batch=4，seq length=4096
```sh
python prefill_qwen.py
```

以上两个程序可接受`--sram`作为参数，默认值2.5MB。添加后对单个PE的SRAM最大容量进行限制，并进行粗粒度的仿真看计算通信访存是否能够overlap。

# Agent inference replay

Qwen3-MoE agent 推理第一版走标准 LLM call trace，不需要重跑完整 agent：

```sh
python /login_home/wangzixuan/agent/export_llm_call_trace.py \
  --workload webshop \
  --input /login_home/wangzixuan/agent/WebShop/output/ep20-step15-num100000-qwen3fp8.jsonl \
  --output /tmp/webshop_llm_call_trace.jsonl

python qwen3_decode.py \
  --input-length 512 \
  --decode-tokens 1 \
  --output /tmp/qwen3_decode_latency.json

python agent_trace_replay.py \
  --trace /tmp/webshop_llm_call_trace.jsonl \
  --output /tmp/webshop_replay.json \
  --sweep \
  --sweep-output /tmp/webshop_mapping_sweep.csv
```

`agent_trace_replay.py` 支持以下 mapping 参数：

```sh
--moe-schedule serial|expert_group|pipeline
--expert-groups 1|2|4|8|16|32
--mixed-prefill-decode phase_serial|static_partition|slack_steal
--decode-reserved-pes 4
```

WebShop 新运行会自动额外写出标准 trace：

```sh
python agent/react.py ... --llm-call-trace output/llm_call_trace.jsonl
```

SWE-bench 新运行会在写完原始 trace 后导出标准 trace：

```sh
python run_react_swebench.py ... --llm-call-trace outputs/llm_call_trace.jsonl
```

# Hardware config

有4*4的PE，其中每个PE有16384个MAC。每个PE上面：8 channels, 16 banks/channel Column I/O 256b, row size 2KB Core frequency 500 MHz。Timing ：tRCD = 14ns, tRP = 14ns parameters tCCD = 2ns, tF AW = 30ns。

NOC单向带宽128GB/s；每个router有80KB input VC buffer，4x4阵列全体router共计1.25MB buffer。
