"""Comprehensive unit, API, and Vercel entrypoint tests for InferenceMesh AI."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.models import RouteRequest, ServingCapacityRequest, TrafficSimRequest  # noqa: E402
from app.router_engine import (  # noqa: E402
    ENDPOINTS,
    GLOBAL_SEMANTIC_CACHE,
    SemanticCacheStore,
    analyze_prompt_complexity,
    cosine_similarity,
    embed_text_256,
    route_prompt,
)
from app.serving_math import (  # noqa: E402
    SERVING_MODEL_BY_ID,
    calculate_serving_capacity,
    compute_kv_bytes_per_token,
)
from app.traffic_sim import run_traffic_simulation  # noqa: E402

client = TestClient(app)


@pytest.fixture(autouse=True)
def _reset_global_cache() -> None:
    GLOBAL_SEMANTIC_CACHE.reset_to_seed()


# ---------------------------------------------------------------------------
# 1. Semantic Cache & Embedding Tests
# ---------------------------------------------------------------------------


def test_embedding_is_256_dim_unit_vector() -> None:
    vec = embed_text_256("How do I reset my Okta SSO password and MFA device?")
    assert len(vec) == 256
    norm_sq = sum(v * v for v in vec)
    assert abs(norm_sq - 1.0) < 1e-6


def test_paraphrase_hits_seed_semantic_cache_under_4ms_zero_cost() -> None:
    store = SemanticCacheStore()
    res = route_prompt(
        RouteRequest(
            prompt="How do I reset my Okta SSO password and MFA device after getting locked out?",
            policy="balanced",
            cache_enabled=True,
            cache_threshold=0.84,
        ),
        cache_store=store,
    )
    assert res.served_from_cache is True
    assert res.cache.hit is True
    assert res.cache.best_similarity >= 0.84
    assert res.cache.lookup_latency_ms < 4.0
    assert res.actual_cost_usd == 0.0
    assert res.cost_saved_pct == 100.0
    assert res.selected_endpoint_id == "semantic-cache"


def test_semantic_cache_threshold_controls_hit_vs_miss() -> None:
    store = SemanticCacheStore()
    paraphrase = "Can you help me reset Okta password and MFA credentials after lockout?"
    hit_res = route_prompt(
        RouteRequest(prompt=paraphrase, cache_threshold=0.78, insert_on_miss=False),
        cache_store=store,
    )
    miss_res = route_prompt(
        RouteRequest(prompt=paraphrase, cache_threshold=0.97, insert_on_miss=False),
        cache_store=store,
    )
    assert hit_res.served_from_cache is True
    assert miss_res.served_from_cache is False
    assert miss_res.cache.best_similarity < 0.97
    assert miss_res.actual_cost_usd > 0.0


def test_live_cache_insertion_serves_repeat_query_from_cache() -> None:
    store = SemanticCacheStore()
    initial_size = store.size()
    novel_prompt = "Build a Rust WebAssembly tokenizer for streaming multi-tenant JSON telemetry."
    first = route_prompt(
        RouteRequest(prompt=novel_prompt, cache_enabled=True, cache_threshold=0.84, insert_on_miss=True),
        cache_store=store,
    )
    assert first.served_from_cache is False
    assert first.cache.inserted_new_entry is True
    assert store.size() == initial_size + 1

    second = route_prompt(
        RouteRequest(prompt=novel_prompt, cache_enabled=True, cache_threshold=0.84, insert_on_miss=True),
        cache_store=store,
    )
    assert second.served_from_cache is True
    assert second.actual_cost_usd == 0.0
    assert second.cache.best_similarity >= 0.99


def test_unrelated_queries_have_low_cosine_similarity() -> None:
    v1 = embed_text_256("How do I export monthly billing invoices in PDF format?")
    v2 = embed_text_256("Prove consensus safety of Raft leader election under network partitions.")
    assert cosine_similarity(v1, v2) < 0.50


# ---------------------------------------------------------------------------
# 2. Complexity Classifier, Routing Policy & Circuit-Breaker Failover Tests
# ---------------------------------------------------------------------------


def test_complexity_classifier_distinguishes_simple_vs_frontier() -> None:
    simple = analyze_prompt_complexity("Classify this support ticket into billing or security.")
    frontier = analyze_prompt_complexity(
        "Design a multi-region active-active LLM inference control plane across AWS Bedrock and GCP Vertex AI. "
        "Prove bounded staleness, tenant isolation, compliance audit guarantees, and failover consensus under outage."
    )
    assert simple.tier == "simple"
    assert frontier.tier == "frontier_reasoning"
    assert frontier.score > simple.score + 0.4


def test_routing_policies_select_expected_tiers() -> None:
    hard_prompt = (
        "Design a multi-region active-active LLM gateway with formal security audit compliance, "
        "distributed consensus, and multi-cloud failover trade-off analysis."
    )
    simple_prompt = "Classify this short ticket severity: webhook 502 error."

    q_res = route_prompt(
        RouteRequest(prompt=hard_prompt, policy="quality_first", cache_enabled=False)
    )
    assert q_res.selected_endpoint_id == "claude-sonnet-4"

    l_res = route_prompt(
        RouteRequest(prompt=simple_prompt, policy="latency_sla", ttft_sla_ms=350.0, cache_enabled=False)
    )
    assert l_res.selected_endpoint_id in ("deepseek-r1-distill-14b-edge", "gemini-2.5-flash")
    assert l_res.ttft_ms <= 350.0

    c_res = route_prompt(
        RouteRequest(prompt=simple_prompt, policy="cost_optimized", cache_enabled=False)
    )
    assert c_res.cost_saved_pct >= 90.0


def test_circuit_breaker_failover_on_429_and_503() -> None:
    prompt = (
        "Design a multi-region active-active LLM gateway with formal security audit compliance, "
        "distributed consensus, and multi-cloud failover trade-off analysis."
    )
    # Without faults -> quality_first picks claude-sonnet-4
    healthy = route_prompt(
        RouteRequest(prompt=prompt, policy="quality_first", cache_enabled=False)
    )
    assert healthy.selected_endpoint_id == "claude-sonnet-4"
    assert healthy.failover_triggered is False

    # Inject 429 on Claude Sonnet 4 and 503 on GPT-4o -> must cascade across 2 hops to 3rd ranked provider!
    faulted = route_prompt(
        RouteRequest(
            prompt=prompt,
            policy="quality_first",
            cache_enabled=False,
            faults={
                "claude-sonnet-4": "rate_limit_429",
                "gpt-4o-foundry": "region_outage_503",
            },
        )
    )
    assert faulted.failover_triggered is True
    assert faulted.failover_hops == 2
    assert faulted.failover_overhead_ms == 110.0  # 42ms (429) + 68ms (503)
    assert faulted.selected_endpoint_id not in ("claude-sonnet-4", "gpt-4o-foundry")
    assert faulted.all_providers_failed is False
    statuses = [s.status for s in faulted.waterfall]
    assert "failed_429" in statuses
    assert "failed_503" in statuses
    assert "routed" in statuses


def test_all_providers_faulted_returns_graceful_degraded_response() -> None:
    all_faults = {ep.id: "region_outage_503" for ep in ENDPOINTS}
    res = route_prompt(
        RouteRequest(
            prompt="Generate a unique distributed tracing architecture.",
            policy="balanced",
            cache_enabled=False,
            faults=all_faults,
        )
    )
    assert res.all_providers_failed is True
    assert res.selected_endpoint_id is None
    assert res.failover_hops == len(ENDPOINTS)
    assert any(s.status == "degraded" for s in res.waterfall)


# ---------------------------------------------------------------------------
# 3. Exact GQA KV-Cache & vLLM Serving Capacity Math Tests
# ---------------------------------------------------------------------------


def test_exact_gqa_kv_cache_formula_and_fp8_is_half_fp16() -> None:
    for model_id, spec in SERVING_MODEL_BY_ID.items():
        fp16_bytes = compute_kv_bytes_per_token(spec, "FP16")
        fp8_bytes = compute_kv_bytes_per_token(spec, "FP8")
        expected_fp16 = 2 * spec.num_layers * spec.num_kv_heads * spec.head_dim * 2
        assert fp16_bytes == expected_fp16, f"Mismatch for {model_id}"
        assert fp8_bytes * 2 == fp16_bytes, f"FP8 must be exactly 50% of FP16 for {model_id}"


def test_llama_70b_kv_bytes_exact_value() -> None:
    # Llama-3.3-70B: 80 layers, 8 kv heads, 128 head_dim -> 2 * 80 * 8 * 128 * 2 = 327,680 B/tok in FP16
    spec = SERVING_MODEL_BY_ID["llama-3.3-70b"]
    assert compute_kv_bytes_per_token(spec, "FP16") == 327_680
    assert compute_kv_bytes_per_token(spec, "FP8") == 163_840


def test_fp8_kv_cache_roughly_doubles_max_concurrency() -> None:
    fp16 = calculate_serving_capacity(
        ServingCapacityRequest(
            model_id="qwen2.5-32b",
            gpu_cluster_id="h100-1x",
            weight_dtype="FP8",
            kv_dtype="FP16",
            context_length=8192,
            target_concurrency=32,
        )
    )
    fp8 = calculate_serving_capacity(
        ServingCapacityRequest(
            model_id="qwen2.5-32b",
            gpu_cluster_id="h100-1x",
            weight_dtype="FP8",
            kv_dtype="FP8",
            context_length=8192,
            target_concurrency=32,
        )
    )
    assert fp16.fits_in_vram is True
    assert fp8.fits_in_vram is True
    assert fp8.kv_memory_savings_pct == 50.0
    assert fp8.max_concurrent_requests >= fp16.max_concurrent_requests * 2 - 1


def test_oom_detected_when_70b_fp16_on_single_48gb_l40s() -> None:
    res = calculate_serving_capacity(
        ServingCapacityRequest(
            model_id="llama-3.3-70b",
            gpu_cluster_id="l40s-1x",
            weight_dtype="FP16",
            kv_dtype="FP16",
            context_length=8192,
            target_concurrency=8,
        )
    )
    assert res.fits_in_vram is False
    assert res.max_concurrent_requests == 0
    assert any("OOM" in note for note in res.advisory_notes)


def test_breakeven_curve_monotonicity_and_crossover() -> None:
    res = calculate_serving_capacity(
        ServingCapacityRequest(
            model_id="qwen2.5-32b",
            gpu_cluster_id="h100-1x",
            weight_dtype="FP8",
            kv_dtype="FP8",
            context_length=8192,
            target_concurrency=32,
        )
    )
    curve = res.breakeven_curve
    assert len(curve) == 10
    assert curve[0].daily_requests == 10_000
    assert curve[-1].daily_requests == 10_000_000

    for i in range(1, len(curve)):
        assert curve[i].daily_requests > curve[i - 1].daily_requests
        assert curve[i].self_hosted_monthly_usd >= curve[i - 1].self_hosted_monthly_usd
        assert curve[i].frontier_api_monthly_usd > curve[i - 1].frontier_api_monthly_usd
        assert curve[i].mid_tier_api_monthly_usd > curve[i - 1].mid_tier_api_monthly_usd

    # At 10M req/day, self-hosted must be dramatically cheaper than Frontier API
    assert curve[-1].self_hosted_monthly_usd < curve[-1].frontier_api_monthly_usd
    assert res.breakeven_daily_req_vs_frontier is not None
    assert res.breakeven_daily_req_vs_frontier > 0


# ---------------------------------------------------------------------------
# 4. 100-Request Traffic Replay & FinOps Audit Tests
# ---------------------------------------------------------------------------


def test_traffic_simulation_100_requests_beats_frontier_on_cost_and_sla() -> None:
    sim = run_traffic_simulation(
        TrafficSimRequest(
            policy="balanced",
            cache_threshold=0.84,
            semantic_repeat_rate=0.35,
            provider_fault_rate=0.08,
            ttft_sla_ms=350.0,
            daily_request_volume=100_000,
            seed=42,
        )
    )
    assert sim.total_requests == 100
    assert len(sim.strategies) == 3

    by_id = {s.strategy_id: s for s in sim.strategies}
    frontier = by_id["all_frontier"]
    mesh = by_id["inferencemesh"]

    assert mesh.projected_monthly_usd < frontier.projected_monthly_usd * 0.45
    assert mesh.monthly_savings_vs_frontier_pct >= 55.0
    assert mesh.cache_hit_rate_pct > 15.0
    assert mesh.unhandled_errors == 0
    assert mesh.sla_pass_rate_pct > frontier.sla_pass_rate_pct
    assert sum(p.request_count for p in sim.provider_distribution) == 100
    assert sum(c.count for c in sim.category_breakdown) == 100


def test_higher_repeat_rate_increases_cache_hit_rate() -> None:
    low_rep = run_traffic_simulation(TrafficSimRequest(semantic_repeat_rate=0.05, seed=99))
    high_rep = run_traffic_simulation(TrafficSimRequest(semantic_repeat_rate=0.55, seed=99))
    assert high_rep.headline_cache_hit_pct > low_rep.headline_cache_hit_pct


# ---------------------------------------------------------------------------
# 5. FastAPI HTTP Endpoints & Vercel Entrypoint Tests
# ---------------------------------------------------------------------------


def test_api_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["endpoints_configured"] == 6
    assert data["semantic_cache_entries"] >= 12


def test_api_catalog_endpoint() -> None:
    resp = client.get("/api/catalog")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["endpoints"]) == 6
    assert len(data["presets"]) >= 6
    assert len(data["serving_models"]) == 5
    assert len(data["gpu_clusters"]) == 5


def test_api_route_endpoint_and_cache_reset() -> None:
    resp = client.post(
        "/api/route",
        json={
            "prompt": "How do I reset my Okta SSO password and MFA device after getting locked out?",
            "policy": "balanced",
            "cache_enabled": True,
            "cache_threshold": 0.84,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["served_from_cache"] is True
    assert body["actual_cost_usd"] == 0.0

    reset = client.post("/api/cache/reset")
    assert reset.status_code == 200
    assert reset.json()["semantic_cache_entries"] == 12


def test_api_serving_capacity_endpoint_and_invalid_model() -> None:
    ok = client.post(
        "/api/serving/capacity",
        json={
            "model_id": "llama-3.3-70b",
            "gpu_cluster_id": "h100-2x",
            "weight_dtype": "FP8",
            "kv_dtype": "FP8",
            "context_length": 16384,
            "target_concurrency": 24,
        },
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["fits_in_vram"] is True
    assert data["kv_bytes_per_token"] == 163_840

    bad = client.post(
        "/api/serving/capacity",
        json={"model_id": "nonexistent-model", "gpu_cluster_id": "h100-1x"},
    )
    assert bad.status_code == 400


def test_api_traffic_simulate_endpoint() -> None:
    resp = client.post(
        "/api/traffic/simulate",
        json={
            "policy": "cost_optimized",
            "cache_threshold": 0.84,
            "semantic_repeat_rate": 0.34,
            "provider_fault_rate": 0.06,
            "daily_request_volume": 250000,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_requests"] == 100
    assert data["headline_savings_pct"] > 50.0


def test_vercel_entrypoint_serves_api_and_spa() -> None:
    spec = importlib.util.spec_from_file_location("vercel_api_index", ROOT_DIR / "api" / "index.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    vercel_client = TestClient(mod.app)

    health = vercel_client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    dist_index = ROOT_DIR / "frontend" / "dist" / "index.html"
    if dist_index.is_file():
        root_resp = vercel_client.get("/")
        assert root_resp.status_code == 200
        assert "InferenceMesh AI" in root_resp.text
