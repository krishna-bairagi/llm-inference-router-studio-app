"""100-request mixed-complexity enterprise traffic replay & FinOps/SLA audit simulator."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from app.models import (
    CategorySummary,
    FaultMode,
    ProviderTrafficShare,
    ReplayRequestSample,
    RouteRequest,
    StrategyMetrics,
    TrafficSimRequest,
    TrafficSimResponse,
)
from app.router_engine import (
    ENDPOINT_BY_ID,
    SemanticCacheStore,
    analyze_prompt_complexity,
    estimate_endpoint_cost,
    estimate_endpoint_latency,
    route_prompt,
)

# Realistic mixed-complexity enterprise prompt pools
REPEATABLE_PARAPHRASES: List[Tuple[str, str]] = [
    ("Simple FAQ", "How do I reset my Okta SSO password and MFA device after getting locked out?"),
    ("Simple FAQ", "Can you help me reset Okta password and MFA credentials after lockout?"),
    ("Simple FAQ", "How can I export monthly billing invoices and GST receipts in PDF format?"),
    ("Simple FAQ", "Where do I download our monthly billing receipts and PDF invoices?"),
    ("Simple FAQ", "What is our enterprise refund and subscription cancellation SLA policy?"),
    ("Simple FAQ", "Explain the enterprise cancellation notice and SLA uptime refund policy."),
    ("Simple FAQ", "What is our SOC2 Type II log retention policy for production audit trails?"),
    ("Simple FAQ", "How long do we retain production IAM and SOC2 Type II audit logs?"),
    ("SQL & Code Gen", "How can we diagnose and fix Kubernetes pod OOMKilled exit code 137 errors?"),
    ("SQL & Code Gen", "Troubleshoot Kubernetes containers crashing with OOMKill exit code 137."),
    ("SQL & Code Gen", "Write a SQL window function query to calculate YoY monthly revenue growth."),
    ("SQL & Code Gen", "How should we implement exponential backoff with jitter for HTTP 429 rate limits?"),
    ("Multi-Doc RAG", "What chunk size and overlap work best for hybrid dense plus BM25 RAG pipelines?"),
    ("Multi-Doc RAG", "Compare AWS Bedrock vs GCP Vertex AI data residency controls for EU tenants."),
    ("Multi-Doc RAG", "How does vLLM PagedAttention reduce KV cache memory fragmentation?"),
    ("Simple FAQ", "How do we rotate expiring TLS certificates on the API ingress gateway without downtime?"),
]

UNIQUE_PROMPTS: Dict[str, List[str]] = {
    "Simple FAQ": [
        "Classify this customer support ticket severity and routing queue: 'Webhook signature mismatch on sandbox.'",
        "Summarize the release notes for API version 2.8 focusing on pagination header changes.",
        "Extract customer email, workspace ID, and error code from this inbound support message.",
        "Translate this short outage status banner into German and Japanese for enterprise customers.",
        "What permissions are needed for a read-only FinOps analyst role in the billing dashboard?",
        "List the supported SSO SAML 2.0 attribute mappings for Azure AD enterprise login.",
        "Provide a 3-bullet status update explaining scheduled maintenance on EU worker nodes.",
        "Verify whether JSON schema strict mode is supported for streaming tool responses.",
    ],
    "SQL & Code Gen": [
        "Write a PostgreSQL CTE with window functions to compute rolling 30-day active workspace retention by plan tier.",
        "Refactor this Python asyncio worker pool to bound semaphore concurrency and propagate cancellation cleanly.",
        "Generate a Terraform module for an AWS Bedrock VPC private endpoint with least-privilege IAM policy.",
        "Optimize a ClickHouse materialized view query aggregating p95 TTFT latency buckets per tenant.",
        "Write a TypeScript token bucket rate limiter with Redis Lua script atomicity for API gateways.",
        "Create a Prometheus PromQL alert rule for detecting vLLM KV-cache utilization above 88% for 5 minutes.",
        "Write a Python pytest suite verifying cosine similarity threshold invariance and deterministic hashing.",
        "Generate a Kubernetes HPA manifest scaling GPU inference pods on custom vLLM queue depth metrics.",
    ],
    "Multi-Doc RAG": [
        "Synthesize our enterprise DPA, HIPAA BAA, and zero-data-retention addendum into a procurement FAQ table.",
        "Compare quarterly gross margin impact across self-hosted H100 vLLM vs AWS Bedrock provisioned throughput.",
        "Summarize findings from 4 incident postmortems regarding cross-AZ NAT gateway saturation and DNS caching.",
        "Cross-reference Q3 product telemetry docs and churn interviews to prioritize the top 5 reliability gaps.",
        "Draft an architecture decision record (ADR) comparing Qdrant hybrid search vs pgvector HNSW at 40M vectors.",
        "Consolidate regional latency benchmarks from Tokyo, Frankfurt, and Virginia PoPs into an SLA routing policy.",
    ],
    "Deep Reasoning": [
        "Design an active-active multi-cloud LLM control plane across AWS Bedrock, GCP Vertex AI, and self-hosted vLLM H100 clusters. Prove bounded cache staleness under tenant isolation and strict p95 TTFT < 350ms SLAs.",
        "Analyze the game-theoretic trade-offs between speculative decoding, FP8 KV-cache quantization, and continuous batching chunk size under bursty multi-tenant SaaS workloads.",
        "Evaluate formal security threat models for prompt injection across multi-agent tool gateways and design a defense-in-depth policy enforcement architecture with audit guarantees.",
        "Formulate a stochastic capacity planning model balancing reserved H100 GPU commitments against on-demand managed API overflow during 6x seasonal Black Friday traffic spikes.",
    ],
}

# Category distribution for 100 requests: 32 Simple FAQ, 28 SQL/Code, 24 Multi-Doc RAG, 16 Deep Reasoning
CATEGORY_COUNTS: List[Tuple[str, int]] = [
    ("Simple FAQ", 32),
    ("SQL & Code Gen", 28),
    ("Multi-Doc RAG", 24),
    ("Deep Reasoning", 16),
]


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


UNIQUE_DOMAINS = [
    "payments-ledger", "fraud-scoring", "warehouse-robotics", "clinical-triage",
    "telematics-fleet", "ad-bidding", "supply-chain-erp", "retail-pos",
    "biotech-lims", "energy-grid-scada", "shipping-customs", "payroll-tax",
    "insurance-claims", "mortgage-underwriting", "telecom-routing", "media-cdn",
    "cyber-siem", "iot-firmware", "saas-crm", "devtools-ci",
    "hr-onboarding", "legal-ediscovery", "pharma-trials", "aviation-ops",
    "rail-dispatch", "agritech-sensors", "fintech-kyc", "gaming-matchmaker",
    "marketplace-search", "edtech-grading", "climate-modeling", "semiconductor-fab",
]

UNIQUE_ARTIFACTS = [
    "gRPC protobuf contract", "Kafka partition rebalance plan", "ClickHouse materialized rollup",
    "GraphQL federation schema", "Snowflake dynamic table", "BigQuery slot reservation",
    "Envoy WASM filter", "Redis Streams consumer group", "Airflow DAG backfill",
    "Spark Delta compaction", "DuckDB parquet pipeline", "Postgres logical replication",
    "OpenTelemetry span processor", "eBPF socket monitor", "Terraform state lock",
    "ArgoCD canary rollout", "Vault dynamic lease", "Cloudflare Worker KV sync",
    "Triton ensemble config", "ONNX INT8 calibrator", "Ray Serve autoscaler",
    "Qdrant payload index", "Milvus IVF partition", "Elastic ingest pipeline",
    "Prometheus recording rule", "PagerDuty escalation tier", "Datadog SLO burn alert",
    "Istio mTLS peer policy", "Cilium L7 network rule", "NATS JetStream mirror",
    "Temporal workflow saga", "Flink stateful watermark",
]


def _build_workload(req: TrafficSimRequest) -> List[Tuple[str, str]]:
    rng = random.Random(req.seed)
    workload: List[Tuple[str, str]] = []
    repeat_by_cat: Dict[str, List[str]] = defaultdict(list)
    for cat, text in REPEATABLE_PARAPHRASES:
        repeat_by_cat[cat].append(text)

    unique_seq = 0
    for cat, count in CATEGORY_COUNTS:
        for _ in range(count):
            cat_repeats = repeat_by_cat.get(cat, [])
            eff_repeat_prob = req.semantic_repeat_rate * (
                1.30 if cat == "Simple FAQ" else 1.0 if cat in ("SQL & Code Gen", "Multi-Doc RAG") else 0.25
            )
            if cat_repeats and rng.random() < min(0.85, eff_repeat_prob):
                prompt = rng.choice(cat_repeats)
            else:
                domain = UNIQUE_DOMAINS[unique_seq % len(UNIQUE_DOMAINS)]
                artifact = UNIQUE_ARTIFACTS[(unique_seq * 5 + req.seed) % len(UNIQUE_ARTIFACTS)]
                unique_seq += 1
                if cat == "Simple FAQ":
                    prompt = f"Classify inbound ticket severity for {domain} regarding {artifact} status notification #{unique_seq}."
                elif cat == "SQL & Code Gen":
                    prompt = f"Write a SQL and Python validation script for {domain} auditing {artifact} latency anomalies in batch {unique_seq}."
                elif cat == "Multi-Doc RAG":
                    prompt = f"Synthesize compliance controls and operational telemetry across {domain} runbooks for {artifact} governance review {unique_seq}."
                else:
                    prompt = (
                        f"Design a multi-region active-active distributed architecture for {domain} orchestrating {artifact}. "
                        f"Prove consensus failover guarantees, formal compliance audit boundaries, and latency trade-offs for cohort {unique_seq}."
                    )
            workload.append((cat, prompt))

    rng.shuffle(workload)
    return workload


def run_traffic_simulation(req: TrafficSimRequest) -> TrafficSimResponse:
    workload = _build_workload(req)
    rng = random.Random(req.seed + 7919)
    sim_cache = SemanticCacheStore()

    frontier_ep = ENDPOINT_BY_ID["claude-sonnet-4"]
    mid_static_ep = ENDPOINT_BY_ID["gpt-4o-foundry"]

    # Accumulators for 3 strategies
    frontier_ttfts: List[float] = []
    frontier_totals: List[float] = []
    frontier_costs: List[float] = []
    frontier_errors = 0
    frontier_sla_ok = 0

    static_ttfts: List[float] = []
    static_totals: List[float] = []
    static_costs: List[float] = []
    static_errors = 0
    static_sla_ok = 0

    mesh_ttfts: List[float] = []
    mesh_totals: List[float] = []
    mesh_costs: List[float] = []
    mesh_qualities: List[float] = []
    mesh_cache_hits = 0
    mesh_failover_recoveries = 0
    mesh_errors = 0
    mesh_sla_ok = 0

    provider_counts: Counter = Counter()
    provider_ttft_sums: Dict[str, float] = defaultdict(float)
    provider_cost_sums: Dict[str, float] = defaultdict(float)

    cat_counts: Counter = Counter()
    cat_cache_hits: Counter = Counter()
    cat_ttft_sums: Dict[str, float] = defaultdict(float)
    cat_cost_sums: Dict[str, float] = defaultdict(float)
    cat_model_counts: Dict[str, Counter] = defaultdict(Counter)

    sample_requests: List[ReplayRequestSample] = []

    all_ep_ids = list(ENDPOINT_BY_ID.keys())

    for idx, (category, prompt) in enumerate(workload, start=1):
        complexity = analyze_prompt_complexity(prompt)
        # Transient fault injection for this request
        faults: Dict[str, FaultMode] = {}
        frontier_faulted = False
        static_faulted = False

        if req.provider_fault_rate > 0 and rng.random() < req.provider_fault_rate:
            fault_type: FaultMode = "rate_limit_429" if rng.random() < 0.65 else "region_outage_503"
            # Inject fault on the current primary routed cluster/cloud so circuit-breaker failover is exercised
            if req.policy == "quality_first":
                faulted_ep = rng.choice(["claude-sonnet-4", "gpt-4o-foundry"])
            elif req.policy == "latency_sla":
                faulted_ep = rng.choice(["deepseek-r1-distill-14b-edge", "gemini-2.5-flash", "qwen3-32b-vllm"])
            else:
                faulted_ep = rng.choice(["qwen3-32b-vllm", "deepseek-r1-distill-14b-edge", "llama-3.3-70b-fp8-vllm", "gemini-2.5-flash"])
            faults[faulted_ep] = fault_type
            # Single-provider baselines experience transient fault at provider_fault_rate
            frontier_faulted = True
            static_faulted = True

        # Strategy 1: All-Frontier Baseline (Claude Sonnet 4 only, no cache, no failover)
        f_ttft, f_total = estimate_endpoint_latency(
            frontier_ep, complexity.estimated_input_tokens, complexity.estimated_output_tokens
        )
        f_cost = estimate_endpoint_cost(
            frontier_ep, complexity.estimated_input_tokens, complexity.estimated_output_tokens
        )
        if frontier_faulted:
            frontier_errors += 1
            frontier_ttfts.append(f_ttft + 480.0)
            frontier_totals.append(f_total + 480.0)
        else:
            frontier_ttfts.append(f_ttft)
            frontier_totals.append(f_total)
            if f_ttft <= req.ttft_sla_ms:
                frontier_sla_ok += 1
        frontier_costs.append(f_cost)

        # Strategy 2: Static Single-Model (GPT-4o Azure only, no cache, no failover)
        s_ttft, s_total = estimate_endpoint_latency(
            mid_static_ep, complexity.estimated_input_tokens, complexity.estimated_output_tokens
        )
        s_cost = estimate_endpoint_cost(
            mid_static_ep, complexity.estimated_input_tokens, complexity.estimated_output_tokens
        )
        if static_faulted:
            static_errors += 1
            static_ttfts.append(s_ttft + 440.0)
            static_totals.append(s_total + 440.0)
        else:
            static_ttfts.append(s_ttft)
            static_totals.append(s_total)
            if s_ttft <= req.ttft_sla_ms:
                static_sla_ok += 1
        static_costs.append(s_cost)

        # Strategy 3: InferenceMesh Adaptive Router + Semantic Cache + Circuit-Breaker Failover
        mesh_res = route_prompt(
            RouteRequest(
                prompt=prompt,
                policy=req.policy,
                cache_enabled=True,
                cache_threshold=req.cache_threshold,
                ttft_sla_ms=req.ttft_sla_ms,
                faults=faults,
                insert_on_miss=True,
            ),
            cache_store=sim_cache,
        )

        mesh_ttfts.append(mesh_res.ttft_ms)
        mesh_totals.append(mesh_res.total_latency_ms)
        mesh_costs.append(mesh_res.actual_cost_usd)

        if mesh_res.served_from_cache:
            mesh_cache_hits += 1
            mesh_qualities.append(0.94)
            target_id = "semantic-cache"
        elif mesh_res.selected_endpoint_id and mesh_res.selected_endpoint_id in ENDPOINT_BY_ID:
            ep = ENDPOINT_BY_ID[mesh_res.selected_endpoint_id]
            mesh_qualities.append(ep.quality_index)
            target_id = ep.id
        else:
            mesh_errors += 1
            mesh_qualities.append(0.0)
            target_id = "degraded"

        if mesh_res.failover_triggered and not mesh_res.all_providers_failed:
            mesh_failover_recoveries += 1
        if not mesh_res.all_providers_failed and mesh_res.ttft_ms <= req.ttft_sla_ms:
            mesh_sla_ok += 1

        provider_counts[target_id] += 1
        provider_ttft_sums[target_id] += mesh_res.ttft_ms
        provider_cost_sums[target_id] += mesh_res.actual_cost_usd

        cat_counts[category] += 1
        if mesh_res.served_from_cache:
            cat_cache_hits[category] += 1
        cat_ttft_sums[category] += mesh_res.ttft_ms
        cat_cost_sums[category] += mesh_res.actual_cost_usd
        cat_model_counts[category][mesh_res.selected_endpoint_name] += 1

        if idx <= 16:
            snippet = prompt.split(" [tenant-")[0]
            if len(snippet) > 84:
                snippet = snippet[:81] + "..."
            sample_requests.append(
                ReplayRequestSample(
                    seq=idx,
                    category=category,
                    prompt_snippet=snippet,
                    complexity_tier=complexity.tier,
                    routed_target=mesh_res.selected_endpoint_name,
                    served_from_cache=mesh_res.served_from_cache,
                    failover_triggered=mesh_res.failover_triggered,
                    ttft_ms=mesh_res.ttft_ms,
                    cost_usd=round(mesh_res.actual_cost_usd, 6),
                    frontier_cost_usd=round(f_cost, 6),
                )
            )

    n = len(workload)
    monthly_scale = (req.daily_request_volume * 30.0) / n

    frontier_sample_cost = sum(frontier_costs)
    frontier_monthly = round(frontier_sample_cost * monthly_scale, 2)

    static_sample_cost = sum(static_costs)
    static_monthly = round(static_sample_cost * monthly_scale, 2)
    static_saved_usd = round(max(0.0, frontier_monthly - static_monthly), 2)
    static_saved_pct = round((static_saved_usd / frontier_monthly) * 100.0, 1) if frontier_monthly > 0 else 0.0

    mesh_sample_cost = sum(mesh_costs)
    mesh_monthly = round(mesh_sample_cost * monthly_scale, 2)
    mesh_saved_usd = round(max(0.0, frontier_monthly - mesh_monthly), 2)
    mesh_saved_pct = round((mesh_saved_usd / frontier_monthly) * 100.0, 1) if frontier_monthly > 0 else 0.0

    strategies: List[StrategyMetrics] = [
        StrategyMetrics(
            strategy_id="all_frontier",
            strategy_name="All-Frontier Baseline (Claude Sonnet 4)",
            description="Routes every prompt directly to AWS Bedrock Claude Sonnet 4 with no semantic cache or cross-cloud failover.",
            p50_ttft_ms=_percentile(frontier_ttfts, 50),
            p95_ttft_ms=_percentile(frontier_ttfts, 95),
            avg_total_latency_ms=round(sum(frontier_totals) / n, 1),
            cache_hit_rate_pct=0.0,
            failover_recoveries=0,
            unhandled_errors=frontier_errors,
            sla_pass_rate_pct=round((frontier_sla_ok / n) * 100.0, 1),
            avg_quality_index=frontier_ep.quality_index,
            sample_100_cost_usd=round(frontier_sample_cost, 4),
            projected_monthly_usd=frontier_monthly,
            monthly_savings_vs_frontier_usd=0.0,
            monthly_savings_vs_frontier_pct=0.0,
        ),
        StrategyMetrics(
            strategy_id="static_single",
            strategy_name="Static Single-Model (Azure GPT-4o)",
            description="Single-provider static deployment on Azure AI Foundry without complexity routing, caching, or circuit-breaker failover.",
            p50_ttft_ms=_percentile(static_ttfts, 50),
            p95_ttft_ms=_percentile(static_ttfts, 95),
            avg_total_latency_ms=round(sum(static_totals) / n, 1),
            cache_hit_rate_pct=0.0,
            failover_recoveries=0,
            unhandled_errors=static_errors,
            sla_pass_rate_pct=round((static_sla_ok / n) * 100.0, 1),
            avg_quality_index=mid_static_ep.quality_index,
            sample_100_cost_usd=round(static_sample_cost, 4),
            projected_monthly_usd=static_monthly,
            monthly_savings_vs_frontier_usd=static_saved_usd,
            monthly_savings_vs_frontier_pct=static_saved_pct,
        ),
        StrategyMetrics(
            strategy_id="inferencemesh",
            strategy_name=f"InferenceMesh Adaptive Router + Cache ({req.policy})",
            description="Complexity-aware multi-cloud routing with 256-dim semantic cache and automatic 429/503 circuit-breaker failover.",
            p50_ttft_ms=_percentile(mesh_ttfts, 50),
            p95_ttft_ms=_percentile(mesh_ttfts, 95),
            avg_total_latency_ms=round(sum(mesh_totals) / n, 1),
            cache_hit_rate_pct=round((mesh_cache_hits / n) * 100.0, 1),
            failover_recoveries=mesh_failover_recoveries,
            unhandled_errors=mesh_errors,
            sla_pass_rate_pct=round((mesh_sla_ok / n) * 100.0, 1),
            avg_quality_index=round(sum(mesh_qualities) / n, 3),
            sample_100_cost_usd=round(mesh_sample_cost, 4),
            projected_monthly_usd=mesh_monthly,
            monthly_savings_vs_frontier_usd=mesh_saved_usd,
            monthly_savings_vs_frontier_pct=mesh_saved_pct,
        ),
    ]

    # Build provider traffic distribution
    provider_distribution: List[ProviderTrafficShare] = []
    if provider_counts.get("semantic-cache", 0) > 0:
        c = provider_counts["semantic-cache"]
        provider_distribution.append(
            ProviderTrafficShare(
                target_id="semantic-cache",
                label="Semantic Cache Hit",
                cloud="Edge Vector Cache",
                request_count=c,
                share_pct=round((c / n) * 100.0, 1),
                avg_ttft_ms=round(provider_ttft_sums["semantic-cache"] / c, 1),
                total_cost_usd=0.0,
                color_token="emerald",
            )
        )

    for ep_id, ep in ENDPOINT_BY_ID.items():
        c = provider_counts.get(ep_id, 0)
        provider_distribution.append(
            ProviderTrafficShare(
                target_id=ep_id,
                label=ep.name,
                cloud=ep.cloud,
                request_count=c,
                share_pct=round((c / n) * 100.0, 1),
                avg_ttft_ms=round(provider_ttft_sums[ep_id] / c, 1) if c > 0 else ep.base_ttft_ms,
                total_cost_usd=round(provider_cost_sums[ep_id], 5),
                color_token=ep.color_token,
            )
        )
    provider_distribution.sort(key=lambda item: item.request_count, reverse=True)

    category_breakdown: List[CategorySummary] = []
    for cat, _ in CATEGORY_COUNTS:
        c = cat_counts[cat]
        top_model = cat_model_counts[cat].most_common(1)[0][0] if cat_model_counts[cat] else "N/A"
        category_breakdown.append(
            CategorySummary(
                category=cat,
                count=c,
                cache_hits=cat_cache_hits[cat],
                avg_ttft_ms=round(cat_ttft_sums[cat] / max(1, c), 1),
                avg_cost_usd=round(cat_cost_sums[cat] / max(1, c), 6),
                top_model=top_model,
            )
        )

    return TrafficSimResponse(
        total_requests=n,
        daily_request_volume=req.daily_request_volume,
        policy=req.policy,
        strategies=strategies,
        provider_distribution=provider_distribution,
        category_breakdown=category_breakdown,
        sample_requests=sample_requests,
        headline_savings_pct=mesh_saved_pct,
        headline_monthly_saved_usd=mesh_saved_usd,
        headline_cache_hit_pct=round((mesh_cache_hits / n) * 100.0, 1),
        headline_sla_pass_pct=round((mesh_sla_ok / n) * 100.0, 1),
    )
