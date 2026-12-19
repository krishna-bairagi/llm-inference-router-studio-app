export type RoutingPolicy = "cost_optimized" | "latency_sla" | "quality_first" | "balanced";
export type FaultMode = "healthy" | "rate_limit_429" | "region_outage_503";
export type WeightDtype = "FP16" | "FP8" | "INT4";
export type KvDtype = "FP16" | "FP8";

export interface ModelEndpoint {
  id: string;
  name: string;
  provider: string;
  cloud: string;
  region: string;
  deployment_type: "managed_api" | "self_hosted_vllm" | "edge_quantized";
  tier: "edge" | "fast" | "mid" | "high" | "frontier";
  input_cost_per_1m: number;
  output_cost_per_1m: number;
  base_ttft_ms: number;
  decode_tps: number;
  quality_index: number;
  max_context_tokens: number;
  sla_uptime_pct: number;
  supports_json_mode: boolean;
  color_token: string;
}

export interface PromptPreset {
  id: string;
  label: string;
  category: string;
  prompt: string;
  recommended_policy: RoutingPolicy;
  expected_behavior: string;
}

export interface ServingModelSpec {
  id: string;
  name: string;
  params_b: number;
  num_layers: number;
  num_q_heads: number;
  num_kv_heads: number;
  head_dim: number;
  hidden_size: number;
  max_context: number;
  architecture: string;
}

export interface GpuClusterSpec {
  id: string;
  name: string;
  gpu_model: string;
  num_gpus: number;
  vram_per_gpu_gb: number;
  total_vram_gb: number;
  mem_bandwidth_gb_s: number;
  fp16_tflops: number;
  hourly_cost_usd: number;
  interconnect: string;
}

export interface CatalogResponse {
  endpoints: ModelEndpoint[];
  presets: PromptPreset[];
  serving_models: ServingModelSpec[];
  gpu_clusters: GpuClusterSpec[];
  seed_cache_size: number;
  current_cache_size: number;
}

export interface RouteRequestPayload {
  prompt: string;
  policy: RoutingPolicy;
  cache_enabled: boolean;
  cache_threshold: number;
  ttft_sla_ms: number;
  faults: Record<string, FaultMode>;
  insert_on_miss: boolean;
}

export interface ComplexityAnalysis {
  score: number;
  tier: "simple" | "moderate" | "complex" | "frontier_reasoning";
  estimated_input_tokens: number;
  estimated_output_tokens: number;
  signals: string[];
}

export interface CacheLookupResult {
  enabled: boolean;
  hit: boolean;
  threshold: number;
  best_similarity: number;
  lookup_latency_ms: number;
  matched_entry_id?: string | null;
  matched_query?: string | null;
  matched_origin_model?: string | null;
  cache_size_after: number;
  inserted_new_entry: boolean;
}

export interface ProviderScoreRow {
  endpoint_id: string;
  name: string;
  provider: string;
  cloud: string;
  tier: string;
  fault_state: FaultMode;
  estimated_ttft_ms: number;
  estimated_total_latency_ms: number;
  estimated_cost_usd: number;
  quality_index: number;
  utility_score: number;
  meets_ttft_sla: boolean;
  selected: boolean;
  failed_over: boolean;
  rank: number;
  rationale: string;
}

export interface WaterfallStep {
  step_index: number;
  stage: string;
  target: string;
  status: "hit" | "miss" | "routed" | "failed_429" | "failed_503" | "completed" | "degraded";
  latency_ms: number;
  detail: string;
}

export interface RouteResponse {
  request_id: string;
  policy: RoutingPolicy;
  complexity: ComplexityAnalysis;
  cache: CacheLookupResult;
  selected_endpoint_id: string | null;
  selected_endpoint_name: string;
  selected_provider: string;
  selected_cloud: string;
  served_from_cache: boolean;
  failover_triggered: boolean;
  failover_hops: number;
  all_providers_failed: boolean;
  ttft_ms: number;
  total_latency_ms: number;
  failover_overhead_ms: number;
  actual_cost_usd: number;
  baseline_frontier_cost_usd: number;
  cost_saved_usd: number;
  cost_saved_pct: number;
  response_preview: string;
  waterfall: WaterfallStep[];
  provider_scores: ProviderScoreRow[];
}

export interface ServingCapacityPayload {
  model_id: string;
  gpu_cluster_id: string;
  weight_dtype: WeightDtype;
  kv_dtype: KvDtype;
  context_length: number;
  target_concurrency: number;
  gpu_memory_utilization: number;
  avg_output_tokens: number;
}

export interface MemoryBreakdown {
  weights_gb: number;
  active_kv_cache_gb: number;
  cuda_graphs_overhead_gb: number;
  free_headroom_gb: number;
  unallocated_reserve_gb: number;
  total_vram_gb: number;
  usable_vram_gb: number;
  weights_pct: number;
  active_kv_pct: number;
  overhead_pct: number;
  headroom_pct: number;
  reserve_pct: number;
}

export interface BreakEvenPoint {
  daily_requests: number;
  volume_label: string;
  replicas_needed: number;
  self_hosted_monthly_usd: number;
  frontier_api_monthly_usd: number;
  mid_tier_api_monthly_usd: number;
  self_hosted_cost_per_1m_tokens: number;
}

export interface ServingCapacityResponse {
  model: ServingModelSpec;
  gpu_cluster: GpuClusterSpec;
  weight_dtype: WeightDtype;
  kv_dtype: KvDtype;
  context_length: number;
  target_concurrency: number;
  gqa_ratio: number;
  kv_bytes_per_token: number;
  kv_bytes_per_token_fp16_ref: number;
  kv_memory_savings_pct: number;
  paged_block_tokens: number;
  paged_block_kb: number;
  kv_per_request_mb: number;
  fits_in_vram: boolean;
  concurrency_within_budget: boolean;
  max_concurrent_requests: number;
  effective_batch_size: number;
  estimated_ttft_ms: number;
  per_user_decode_tps: number;
  system_throughput_tps: number;
  requests_per_sec: number;
  hourly_cluster_usd: number;
  monthly_single_replica_usd: number;
  breakeven_daily_req_vs_frontier: number | null;
  breakeven_daily_req_vs_mid_tier: number | null;
  memory: MemoryBreakdown;
  breakeven_curve: BreakEvenPoint[];
  advisory_notes: string[];
}

export interface TrafficSimPayload {
  policy: RoutingPolicy;
  cache_threshold: number;
  semantic_repeat_rate: number;
  provider_fault_rate: number;
  ttft_sla_ms: number;
  daily_request_volume: number;
  seed: number;
}

export interface StrategyMetrics {
  strategy_id: string;
  strategy_name: string;
  description: string;
  p50_ttft_ms: number;
  p95_ttft_ms: number;
  avg_total_latency_ms: number;
  cache_hit_rate_pct: number;
  failover_recoveries: number;
  unhandled_errors: number;
  sla_pass_rate_pct: number;
  avg_quality_index: number;
  sample_100_cost_usd: number;
  projected_monthly_usd: number;
  monthly_savings_vs_frontier_usd: number;
  monthly_savings_vs_frontier_pct: number;
}

export interface ProviderTrafficShare {
  target_id: string;
  label: string;
  cloud: string;
  request_count: number;
  share_pct: number;
  avg_ttft_ms: number;
  total_cost_usd: number;
  color_token: string;
}

export interface CategorySummary {
  category: string;
  count: number;
  cache_hits: number;
  avg_ttft_ms: number;
  avg_cost_usd: number;
  top_model: string;
}

export interface ReplayRequestSample {
  seq: number;
  category: string;
  prompt_snippet: string;
  complexity_tier: string;
  routed_target: string;
  served_from_cache: boolean;
  failover_triggered: boolean;
  ttft_ms: number;
  cost_usd: number;
  frontier_cost_usd: number;
}

export interface TrafficSimResponse {
  total_requests: number;
  daily_request_volume: number;
  policy: RoutingPolicy;
  strategies: StrategyMetrics[];
  provider_distribution: ProviderTrafficShare[];
  category_breakdown: CategorySummary[];
  sample_requests: ReplayRequestSample[];
  headline_savings_pct: number;
  headline_monthly_saved_usd: number;
  headline_cache_hit_pct: number;
  headline_sla_pass_pct: number;
}
