"""Pydantic schemas and domain models for InferenceMesh AI."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


RoutingPolicy = Literal["cost_optimized", "latency_sla", "quality_first", "balanced"]
FaultMode = Literal["healthy", "rate_limit_429", "region_outage_503"]
WeightDtype = Literal["FP16", "FP8", "INT4"]
KvDtype = Literal["FP16", "FP8"]


class ModelEndpoint(BaseModel):
    id: str
    name: str
    provider: str
    cloud: str
    region: str
    deployment_type: Literal["managed_api", "self_hosted_vllm", "edge_quantized"]
    tier: Literal["edge", "fast", "mid", "high", "frontier"]
    input_cost_per_1m: float
    output_cost_per_1m: float
    base_ttft_ms: float
    decode_tps: float
    quality_index: float
    max_context_tokens: int
    sla_uptime_pct: float
    supports_json_mode: bool = True
    color_token: str


class PromptPreset(BaseModel):
    id: str
    label: str
    category: str
    prompt: str
    recommended_policy: RoutingPolicy
    expected_behavior: str


class ServingModelSpec(BaseModel):
    id: str
    name: str
    params_b: float
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    max_context: int
    architecture: str


class GpuClusterSpec(BaseModel):
    id: str
    name: str
    gpu_model: str
    num_gpus: int
    vram_per_gpu_gb: float
    total_vram_gb: float
    mem_bandwidth_gb_s: float
    fp16_tflops: float
    hourly_cost_usd: float
    interconnect: str


class CatalogResponse(BaseModel):
    endpoints: List[ModelEndpoint]
    presets: List[PromptPreset]
    serving_models: List[ServingModelSpec]
    gpu_clusters: List[GpuClusterSpec]
    seed_cache_size: int
    current_cache_size: int


class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=6000)
    policy: RoutingPolicy = "balanced"
    cache_enabled: bool = True
    cache_threshold: float = Field(default=0.84, ge=0.70, le=0.98)
    ttft_sla_ms: float = Field(default=350.0, ge=100.0, le=2000.0)
    faults: Dict[str, FaultMode] = Field(default_factory=dict)
    insert_on_miss: bool = True


class ComplexityAnalysis(BaseModel):
    score: float
    tier: Literal["simple", "moderate", "complex", "frontier_reasoning"]
    estimated_input_tokens: int
    estimated_output_tokens: int
    signals: List[str]


class CacheLookupResult(BaseModel):
    enabled: bool
    hit: bool
    threshold: float
    best_similarity: float
    lookup_latency_ms: float
    matched_entry_id: Optional[str] = None
    matched_query: Optional[str] = None
    matched_origin_model: Optional[str] = None
    cache_size_after: int
    inserted_new_entry: bool = False


class ProviderScoreRow(BaseModel):
    endpoint_id: str
    name: str
    provider: str
    cloud: str
    tier: str
    fault_state: FaultMode
    estimated_ttft_ms: float
    estimated_total_latency_ms: float
    estimated_cost_usd: float
    quality_index: float
    utility_score: float
    meets_ttft_sla: bool
    selected: bool
    failed_over: bool
    rank: int
    rationale: str


class WaterfallStep(BaseModel):
    step_index: int
    stage: str
    target: str
    status: Literal["hit", "miss", "routed", "failed_429", "failed_503", "completed", "degraded"]
    latency_ms: float
    detail: str


class RouteResponse(BaseModel):
    request_id: str
    policy: RoutingPolicy
    complexity: ComplexityAnalysis
    cache: CacheLookupResult
    selected_endpoint_id: Optional[str]
    selected_endpoint_name: str
    selected_provider: str
    selected_cloud: str
    served_from_cache: bool
    failover_triggered: bool
    failover_hops: int
    all_providers_failed: bool
    ttft_ms: float
    total_latency_ms: float
    failover_overhead_ms: float
    actual_cost_usd: float
    baseline_frontier_cost_usd: float
    cost_saved_usd: float
    cost_saved_pct: float
    response_preview: str
    waterfall: List[WaterfallStep]
    provider_scores: List[ProviderScoreRow]


class ServingCapacityRequest(BaseModel):
    model_id: str = "qwen2.5-32b"
    gpu_cluster_id: str = "h100-1x"
    weight_dtype: WeightDtype = "FP8"
    kv_dtype: KvDtype = "FP8"
    context_length: int = Field(default=8192, ge=512, le=131072)
    target_concurrency: int = Field(default=32, ge=1, le=512)
    gpu_memory_utilization: float = Field(default=0.90, ge=0.60, le=0.96)
    avg_output_tokens: int = Field(default=384, ge=32, le=8192)


class MemoryBreakdown(BaseModel):
    weights_gb: float
    active_kv_cache_gb: float
    cuda_graphs_overhead_gb: float
    free_headroom_gb: float
    unallocated_reserve_gb: float
    total_vram_gb: float
    usable_vram_gb: float
    weights_pct: float
    active_kv_pct: float
    overhead_pct: float
    headroom_pct: float
    reserve_pct: float


class BreakEvenPoint(BaseModel):
    daily_requests: int
    volume_label: str
    replicas_needed: int
    self_hosted_monthly_usd: float
    frontier_api_monthly_usd: float
    mid_tier_api_monthly_usd: float
    self_hosted_cost_per_1m_tokens: float


class ServingCapacityResponse(BaseModel):
    model: ServingModelSpec
    gpu_cluster: GpuClusterSpec
    weight_dtype: WeightDtype
    kv_dtype: KvDtype
    context_length: int
    target_concurrency: int
    gqa_ratio: float
    kv_bytes_per_token: int
    kv_bytes_per_token_fp16_ref: int
    kv_memory_savings_pct: float
    paged_block_tokens: int
    paged_block_kb: float
    kv_per_request_mb: float
    fits_in_vram: bool
    concurrency_within_budget: bool
    max_concurrent_requests: int
    effective_batch_size: int
    estimated_ttft_ms: float
    per_user_decode_tps: float
    system_throughput_tps: float
    requests_per_sec: float
    hourly_cluster_usd: float
    monthly_single_replica_usd: float
    breakeven_daily_req_vs_frontier: Optional[int]
    breakeven_daily_req_vs_mid_tier: Optional[int]
    memory: MemoryBreakdown
    breakeven_curve: List[BreakEvenPoint]
    advisory_notes: List[str]


class TrafficSimRequest(BaseModel):
    policy: RoutingPolicy = "balanced"
    cache_threshold: float = Field(default=0.84, ge=0.75, le=0.96)
    semantic_repeat_rate: float = Field(default=0.34, ge=0.0, le=0.70)
    provider_fault_rate: float = Field(default=0.06, ge=0.0, le=0.30)
    ttft_sla_ms: float = Field(default=350.0, ge=150.0, le=1200.0)
    daily_request_volume: int = Field(default=100000, ge=1000, le=20000000)
    seed: int = Field(default=42, ge=1, le=999999)


class StrategyMetrics(BaseModel):
    strategy_id: str
    strategy_name: str
    description: str
    p50_ttft_ms: float
    p95_ttft_ms: float
    avg_total_latency_ms: float
    cache_hit_rate_pct: float
    failover_recoveries: int
    unhandled_errors: int
    sla_pass_rate_pct: float
    avg_quality_index: float
    sample_100_cost_usd: float
    projected_monthly_usd: float
    monthly_savings_vs_frontier_usd: float
    monthly_savings_vs_frontier_pct: float


class ProviderTrafficShare(BaseModel):
    target_id: str
    label: str
    cloud: str
    request_count: int
    share_pct: float
    avg_ttft_ms: float
    total_cost_usd: float
    color_token: str


class CategorySummary(BaseModel):
    category: str
    count: int
    cache_hits: int
    avg_ttft_ms: float
    avg_cost_usd: float
    top_model: str


class ReplayRequestSample(BaseModel):
    seq: int
    category: str
    prompt_snippet: str
    complexity_tier: str
    routed_target: str
    served_from_cache: bool
    failover_triggered: bool
    ttft_ms: float
    cost_usd: float
    frontier_cost_usd: float


class TrafficSimResponse(BaseModel):
    total_requests: int
    daily_request_volume: int
    policy: RoutingPolicy
    strategies: List[StrategyMetrics]
    provider_distribution: List[ProviderTrafficShare]
    category_breakdown: List[CategorySummary]
    sample_requests: List[ReplayRequestSample]
    headline_savings_pct: float
    headline_monthly_saved_usd: float
    headline_cache_hit_pct: float
    headline_sla_pass_pct: float
