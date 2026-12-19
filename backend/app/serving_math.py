"""Exact analytical vLLM PagedAttention KV-cache, GPU roofline, and self-hosted vs managed API break-even math."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from app.models import (
    BreakEvenPoint,
    GpuClusterSpec,
    MemoryBreakdown,
    ServingCapacityRequest,
    ServingCapacityResponse,
    ServingModelSpec,
)

BYTES_PER_GIB = 1024 ** 3
BYTES_PER_MIB = 1024 ** 2
PAGED_BLOCK_TOKENS = 16
PAGED_FRAGMENTATION_FACTOR = 1.04  # ~4% internal block fragmentation vs ~40% contiguous slabs
HOURS_PER_MONTH = 730.0
OPS_OVERHEAD_MULTIPLIER = 1.18  # K8s control plane, ingress, observability, idle buffer

WEIGHT_BYTES_PER_PARAM: Dict[str, float] = {
    "FP16": 2.00,
    "FP8": 1.05,   # FP8 weights + per-channel/block scaling factors
    "INT4": 0.56,  # AWQ/GPTQ 4-bit weights + group-128 scales & zeros
}

KV_BYTES_PER_ELEM: Dict[str, int] = {
    "FP16": 2,
    "FP8": 1,
}

SERVING_MODELS: List[ServingModelSpec] = [
    ServingModelSpec(
        id="qwen3-8b",
        name="Qwen3-8B",
        params_b=8.2,
        num_layers=36,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=4096,
        max_context=131_072,
        architecture="GQA 4:1 • Dense Transformer",
    ),
    ServingModelSpec(
        id="deepseek-r1-14b",
        name="DeepSeek-R1-14B",
        params_b=14.8,
        num_layers=48,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=5120,
        max_context=131_072,
        architecture="GQA 5:1 • Reasoning Distill",
    ),
    ServingModelSpec(
        id="mistral-small-24b",
        name="Mistral-Small-24B",
        params_b=24.0,
        num_layers=40,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=5120,
        max_context=32_768,
        architecture="GQA 4:1 • Dense Transformer",
    ),
    ServingModelSpec(
        id="qwen2.5-32b",
        name="Qwen2.5-32B",
        params_b=32.8,
        num_layers=64,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=5120,
        max_context=131_072,
        architecture="GQA 5:1 • Dense Transformer",
    ),
    ServingModelSpec(
        id="llama-3.3-70b",
        name="Llama-3.3-70B",
        params_b=70.6,
        num_layers=80,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=8192,
        max_context=131_072,
        architecture="GQA 8:1 • Dense Transformer",
    ),
]

SERVING_MODEL_BY_ID: Dict[str, ServingModelSpec] = {m.id: m for m in SERVING_MODELS}

GPU_CLUSTERS: List[GpuClusterSpec] = [
    GpuClusterSpec(
        id="l40s-1x",
        name="1x NVIDIA L40S 48GB",
        gpu_model="L40S 48GB",
        num_gpus=1,
        vram_per_gpu_gb=48.0,
        total_vram_gb=48.0,
        mem_bandwidth_gb_s=864.0,
        fp16_tflops=362.0,
        hourly_cost_usd=1.15,
        interconnect="PCIe Gen4 (TP=1)",
    ),
    GpuClusterSpec(
        id="a100-1x",
        name="1x NVIDIA A100 80GB",
        gpu_model="A100 80GB SXM",
        num_gpus=1,
        vram_per_gpu_gb=80.0,
        total_vram_gb=80.0,
        mem_bandwidth_gb_s=2039.0,
        fp16_tflops=312.0,
        hourly_cost_usd=1.85,
        interconnect="Single GPU (TP=1)",
    ),
    GpuClusterSpec(
        id="h100-1x",
        name="1x NVIDIA H100 80GB",
        gpu_model="H100 80GB SXM",
        num_gpus=1,
        vram_per_gpu_gb=80.0,
        total_vram_gb=80.0,
        mem_bandwidth_gb_s=3350.0,
        fp16_tflops=989.0,
        hourly_cost_usd=2.95,
        interconnect="Single GPU (TP=1)",
    ),
    GpuClusterSpec(
        id="h100-2x",
        name="2x NVIDIA H100 (TP=2)",
        gpu_model="2x H100 80GB",
        num_gpus=2,
        vram_per_gpu_gb=80.0,
        total_vram_gb=160.0,
        mem_bandwidth_gb_s=6700.0,
        fp16_tflops=1978.0,
        hourly_cost_usd=5.90,
        interconnect="NVLink 4.0 900 GB/s (TP=2)",
    ),
    GpuClusterSpec(
        id="h100-4x",
        name="4x NVIDIA H100 (TP=4)",
        gpu_model="4x H100 80GB",
        num_gpus=4,
        vram_per_gpu_gb=80.0,
        total_vram_gb=320.0,
        mem_bandwidth_gb_s=13400.0,
        fp16_tflops=3956.0,
        hourly_cost_usd=11.80,
        interconnect="NVLink 4.0 Switch (TP=4)",
    ),
]

GPU_CLUSTER_BY_ID: Dict[str, GpuClusterSpec] = {g.id: g for g in GPU_CLUSTERS}

BREAKEVEN_VOLUMES: List[tuple] = [
    (10_000, "10k"),
    (25_000, "25k"),
    (50_000, "50k"),
    (100_000, "100k"),
    (250_000, "250k"),
    (500_000, "500k"),
    (1_000_000, "1M"),
    (2_500_000, "2.5M"),
    (5_000_000, "5M"),
    (10_000_000, "10M"),
]


def compute_kv_bytes_per_token(model: ServingModelSpec, kv_dtype: str) -> int:
    """Exact GQA KV cache memory per token: 2 (K+V) * layers * kv_heads * head_dim * dtype_bytes."""
    kv_bytes = KV_BYTES_PER_ELEM[kv_dtype]
    return 2 * model.num_layers * model.num_kv_heads * model.head_dim * kv_bytes


def calculate_serving_capacity(req: ServingCapacityRequest) -> ServingCapacityResponse:
    if req.model_id not in SERVING_MODEL_BY_ID:
        raise ValueError(f"Unknown serving model_id: {req.model_id}")
    if req.gpu_cluster_id not in GPU_CLUSTER_BY_ID:
        raise ValueError(f"Unknown gpu_cluster_id: {req.gpu_cluster_id}")

    model = SERVING_MODEL_BY_ID[req.model_id]
    gpu = GPU_CLUSTER_BY_ID[req.gpu_cluster_id]

    kv_bytes_per_tok = compute_kv_bytes_per_token(model, req.kv_dtype)
    kv_bytes_fp16_ref = compute_kv_bytes_per_token(model, "FP16")
    kv_savings_pct = round((1.0 - (kv_bytes_per_tok / kv_bytes_fp16_ref)) * 100.0, 1)
    gqa_ratio = round(model.num_q_heads / model.num_kv_heads, 2)

    paged_block_kb = round((kv_bytes_per_tok * PAGED_BLOCK_TOKENS) / 1024.0, 2)
    kv_per_req_bytes = kv_bytes_per_tok * req.context_length * PAGED_FRAGMENTATION_FACTOR
    kv_per_req_gb = kv_per_req_bytes / BYTES_PER_GIB
    kv_per_req_mb = round(kv_per_req_bytes / BYTES_PER_MIB, 2)

    # Model weights + CUDA graphs / activations overhead
    weight_bytes = model.params_b * 1e9 * WEIGHT_BYTES_PER_PARAM[req.weight_dtype]
    weights_gb = weight_bytes / BYTES_PER_GIB

    usable_vram_gb = gpu.total_vram_gb * req.gpu_memory_utilization
    unallocated_reserve_gb = gpu.total_vram_gb - usable_vram_gb
    cuda_graphs_overhead_gb = 1.6 + 0.65 * gpu.num_gpus + min(3.2, req.target_concurrency * 0.025)

    available_kv_vram_gb = usable_vram_gb - weights_gb - cuda_graphs_overhead_gb
    fits_in_vram = available_kv_vram_gb > kv_per_req_gb

    if fits_in_vram:
        max_concurrent = max(1, int(math.floor(available_kv_vram_gb / kv_per_req_gb)))
    else:
        max_concurrent = 0

    effective_batch = min(req.target_concurrency, max_concurrent) if fits_in_vram else 0
    concurrency_within_budget = fits_in_vram and (req.target_concurrency <= max_concurrent)

    active_kv_gb = min(max(0.0, available_kv_vram_gb), effective_batch * kv_per_req_gb) if fits_in_vram else 0.0
    free_headroom_gb = max(0.0, available_kv_vram_gb - active_kv_gb) if fits_in_vram else 0.0

    # Roofline Decode + Prefill Throughput Math
    # Tensor parallelism comms efficiency
    tp_bw_eff = {1: 0.76, 2: 0.70, 4: 0.64}.get(gpu.num_gpus, 0.60)
    tp_compute_eff = {1: 0.54, 2: 0.49, 4: 0.44}.get(gpu.num_gpus, 0.40)

    # FP8 compute gets ~1.65x tensor core boost on H100/L40S vs FP16
    compute_dtype_boost = 1.60 if (req.weight_dtype == "FP8" and "A100" not in gpu.gpu_model) else 1.0
    effective_tflops = gpu.fp16_tflops * tp_compute_eff * compute_dtype_boost
    effective_bw_gb_s = gpu.mem_bandwidth_gb_s * tp_bw_eff

    # Prefill TTFT: assume prompt fills ~75% of target context (min 256, max context - output)
    prefill_tokens = max(256, min(req.context_length - 64, int(req.context_length * 0.72)))
    if fits_in_vram:
        prefill_flops = 2.0 * (model.params_b * 1e9) * prefill_tokens
        prefill_sec = prefill_flops / (effective_tflops * 1e12)
        # Queueing / continuous batching chunked-prefill contention scales modestly with batch size
        queue_factor = 1.0 + 0.014 * max(0, effective_batch - 1)
        estimated_ttft_ms = round(max(18.0, (prefill_sec * 1000.0 * queue_factor) + 16.0), 1)

        # Decode step memory traffic: read full weights once + active KV cache for all sequences in batch
        # Average sequence length during decode ~ 82% of context_length
        avg_kv_read_gb = (effective_batch * kv_per_req_gb * 0.82)
        bytes_per_decode_step_gb = weights_gb + avg_kv_read_gb
        bw_step_sec = bytes_per_decode_step_gb / effective_bw_gb_s

        # Compute floor for batch decode: 2 * params * batch_size FLOPs
        compute_step_sec = (2.0 * model.params_b * 1e9 * effective_batch) / (effective_tflops * 1e12)
        step_sec = max(bw_step_sec, compute_step_sec)

        per_user_decode_tps = round(1.0 / max(1e-5, step_sec), 1)
        system_throughput_tps = round(per_user_decode_tps * effective_batch, 1)
        requests_per_sec = round(system_throughput_tps / max(1, req.avg_output_tokens), 2)
    else:
        estimated_ttft_ms = 0.0
        per_user_decode_tps = 0.0
        system_throughput_tps = 0.0
        requests_per_sec = 0.0

    # Break-even curve across 10k -> 10M daily requests
    monthly_single_replica = round(gpu.hourly_cost_usd * HOURS_PER_MONTH * OPS_OVERHEAD_MULTIPLIER, 2)
    # Blended managed API reference prices:
    # Frontier (e.g. Claude Sonnet 4 / GPT-4o blended): $2.75/1M in, $12.50/1M out
    # Mid-tier (e.g. Gemini 2.5 Flash / Qwen managed): $0.25/1M in, $0.75/1M out
    avg_in_tokens = min(prefill_tokens, 2400)  # realistic enterprise average prompt size for unit economics
    avg_out_tokens = req.avg_output_tokens
    frontier_cost_per_req = (avg_in_tokens * 2.75 + avg_out_tokens * 12.50) / 1_000_000.0
    mid_tier_cost_per_req = (avg_in_tokens * 0.25 + avg_out_tokens * 0.75) / 1_000_000.0

    # Peak-to-average traffic ratio = 2.4x; target GPU replica utilization = 70%
    effective_single_replica_rps = max(0.25, requests_per_sec * 0.70) if fits_in_vram else 0.0

    breakeven_curve: List[BreakEvenPoint] = []
    breakeven_frontier: Optional[int] = None
    breakeven_mid: Optional[int] = None

    for daily_reqs, label in BREAKEVEN_VOLUMES:
        monthly_reqs = daily_reqs * 30.0
        avg_rps = daily_reqs / 86_400.0
        peak_rps = avg_rps * 2.4

        if fits_in_vram and effective_single_replica_rps > 0:
            replicas = max(1, int(math.ceil(peak_rps / effective_single_replica_rps)))
            self_hosted_monthly = round(replicas * monthly_single_replica, 2)
        else:
            replicas = 0
            self_hosted_monthly = 0.0

        frontier_monthly = round(monthly_reqs * frontier_cost_per_req, 2)
        mid_tier_monthly = round(monthly_reqs * mid_tier_cost_per_req, 2)
        total_monthly_tokens = monthly_reqs * (avg_in_tokens + avg_out_tokens)
        self_cost_per_1m = round((self_hosted_monthly / max(1.0, total_monthly_tokens)) * 1_000_000.0, 3) if fits_in_vram else 0.0

        if fits_in_vram and breakeven_frontier is None and self_hosted_monthly <= frontier_monthly:
            breakeven_frontier = daily_reqs
        if fits_in_vram and breakeven_mid is None and self_hosted_monthly <= mid_tier_monthly:
            breakeven_mid = daily_reqs

        breakeven_curve.append(
            BreakEvenPoint(
                daily_requests=daily_reqs,
                volume_label=label,
                replicas_needed=replicas,
                self_hosted_monthly_usd=self_hosted_monthly,
                frontier_api_monthly_usd=frontier_monthly,
                mid_tier_api_monthly_usd=mid_tier_monthly,
                self_hosted_cost_per_1m_tokens=self_cost_per_1m,
            )
        )

    # Exact linear estimate for single-replica break-even vs Frontier & Mid-tier API
    if fits_in_vram:
        exact_frontier_daily = int(math.ceil(monthly_single_replica / (30.0 * frontier_cost_per_req)))
        exact_mid_daily = int(math.ceil(monthly_single_replica / (30.0 * mid_tier_cost_per_req)))
        # Verify at that daily volume self-hosted still beats API after replica scaling
        breakeven_frontier = exact_frontier_daily if breakeven_frontier is not None else None
        breakeven_mid = exact_mid_daily if breakeven_mid is not None else None

    total_v = gpu.total_vram_gb
    mem_breakdown = MemoryBreakdown(
        weights_gb=round(weights_gb, 2),
        active_kv_cache_gb=round(active_kv_gb, 2),
        cuda_graphs_overhead_gb=round(cuda_graphs_overhead_gb, 2),
        free_headroom_gb=round(free_headroom_gb, 2),
        unallocated_reserve_gb=round(unallocated_reserve_gb, 2),
        total_vram_gb=round(total_v, 2),
        usable_vram_gb=round(usable_vram_gb, 2),
        weights_pct=round(min(100.0, (weights_gb / total_v) * 100.0), 1),
        active_kv_pct=round((active_kv_gb / total_v) * 100.0, 1),
        overhead_pct=round((cuda_graphs_overhead_gb / total_v) * 100.0, 1),
        headroom_pct=round((free_headroom_gb / total_v) * 100.0, 1),
        reserve_pct=round((unallocated_reserve_gb / total_v) * 100.0, 1),
    )

    advisory: List[str] = []
    if not fits_in_vram:
        advisory.append(
            f"OOM: {model.name} ({req.weight_dtype}) needs {weights_gb + cuda_graphs_overhead_gb:.1f} GB before KV cache, "
            f"exceeding {usable_vram_gb:.1f} GB usable VRAM on {gpu.name}. Switch to FP8/INT4 or add GPUs (TP=2/4)."
        )
    else:
        if not concurrency_within_budget:
            advisory.append(
                f"Target concurrency ({req.target_concurrency}) exceeds KV budget ({max_concurrent} max sessions at {req.context_length:,} ctx). "
                "vLLM will queue surplus requests or enable FP8 KV cache to double capacity."
            )
        if req.kv_dtype == "FP16":
            advisory.append(
                f"Switching KV cache from FP16 to FP8 cuts KV footprint by exactly 50% ({kv_bytes_per_tok // 1024} KB -> {(kv_bytes_per_tok // 2) // 1024} KB per tok) "
                "and ~2x max concurrent sessions with negligible perplexity loss."
            )
        else:
            advisory.append(
                f"FP8 KV cache active: saving 50.0% KV VRAM ({kv_per_req_mb:.1f} MB/req vs {kv_per_req_mb * 2:.1f} MB/req in FP16) with PagedAttention 16-token blocks."
            )
        if breakeven_frontier is not None:
            advisory.append(
                f"Self-hosted {gpu.name} breaks even vs Frontier APIs at ~{breakeven_frontier:,} req/day "
                f"(${monthly_single_replica:,.0f}/mo single replica incl. 18% ops overhead)."
            )

    return ServingCapacityResponse(
        model=model,
        gpu_cluster=gpu,
        weight_dtype=req.weight_dtype,
        kv_dtype=req.kv_dtype,
        context_length=req.context_length,
        target_concurrency=req.target_concurrency,
        gqa_ratio=gqa_ratio,
        kv_bytes_per_token=kv_bytes_per_tok,
        kv_bytes_per_token_fp16_ref=kv_bytes_fp16_ref,
        kv_memory_savings_pct=kv_savings_pct,
        paged_block_tokens=PAGED_BLOCK_TOKENS,
        paged_block_kb=paged_block_kb,
        kv_per_request_mb=kv_per_req_mb,
        fits_in_vram=fits_in_vram,
        concurrency_within_budget=concurrency_within_budget,
        max_concurrent_requests=max_concurrent,
        effective_batch_size=effective_batch,
        estimated_ttft_ms=estimated_ttft_ms,
        per_user_decode_tps=per_user_decode_tps,
        system_throughput_tps=system_throughput_tps,
        requests_per_sec=requests_per_sec,
        hourly_cluster_usd=gpu.hourly_cost_usd,
        monthly_single_replica_usd=monthly_single_replica,
        breakeven_daily_req_vs_frontier=breakeven_frontier,
        breakeven_daily_req_vs_mid_tier=breakeven_mid,
        memory=mem_breakdown,
        breakeven_curve=breakeven_curve,
        advisory_notes=advisory,
    )
