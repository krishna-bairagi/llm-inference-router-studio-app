"""FastAPI application for InferenceMesh AI — Multi-Provider LLM Gateway, Semantic Cache & KV-Cache Studio."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.models import (
    CatalogResponse,
    RouteRequest,
    RouteResponse,
    ServingCapacityRequest,
    ServingCapacityResponse,
    TrafficSimRequest,
    TrafficSimResponse,
)
from app.router_engine import (
    ENDPOINTS,
    GLOBAL_SEMANTIC_CACHE,
    PROMPT_PRESETS,
    SEED_CACHE_ITEMS,
    route_prompt,
)
from app.serving_math import GPU_CLUSTERS, SERVING_MODELS, calculate_serving_capacity
from app.traffic_sim import run_traffic_simulation

app = FastAPI(
    title="InferenceMesh AI",
    description="Multi-Provider LLM Gateway, Semantic Cache & vLLM KV-Cache Capacity Studio",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "inferencemesh-ai",
        "endpoints_configured": len(ENDPOINTS),
        "semantic_cache_entries": GLOBAL_SEMANTIC_CACHE.size(),
        "serving_models": len(SERVING_MODELS),
    }


@app.get("/api/catalog", response_model=CatalogResponse)
def get_catalog() -> CatalogResponse:
    return CatalogResponse(
        endpoints=ENDPOINTS,
        presets=PROMPT_PRESETS,
        serving_models=SERVING_MODELS,
        gpu_clusters=GPU_CLUSTERS,
        seed_cache_size=len(SEED_CACHE_ITEMS),
        current_cache_size=GLOBAL_SEMANTIC_CACHE.size(),
    )


@app.post("/api/route", response_model=RouteResponse)
def route_llm_request(payload: RouteRequest) -> RouteResponse:
    return route_prompt(payload)


@app.post("/api/cache/reset")
def reset_semantic_cache() -> dict:
    GLOBAL_SEMANTIC_CACHE.reset_to_seed()
    return {
        "status": "reset",
        "semantic_cache_entries": GLOBAL_SEMANTIC_CACHE.size(),
    }


@app.post("/api/serving/capacity", response_model=ServingCapacityResponse)
def compute_serving_capacity(payload: ServingCapacityRequest) -> ServingCapacityResponse:
    try:
        return calculate_serving_capacity(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/traffic/simulate", response_model=TrafficSimResponse)
def simulate_traffic(payload: TrafficSimRequest) -> TrafficSimResponse:
    return run_traffic_simulation(payload)
