# InferenceMesh AI — Multi-Provider LLM Gateway, Semantic Cache & vLLM KV-Cache Studio

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://llm-inference-router-studio-app.vercel.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%20%2B%20TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Tests](https://img.shields.io/badge/Pytest-22%20Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](#testing)

**InferenceMesh AI** is a full-stack multi-cloud LLM inference control plane, semantic caching simulator, and self-hosted vLLM capacity & FinOps break-even workbench. It demonstrates production patterns for routing enterprise prompts across **AWS Bedrock**, **GCP Vertex AI**, **Azure AI Foundry**, **self-hosted vLLM GPU clusters**, and **Edge INT4 runtimes** with deterministic sub-4 ms semantic caching, circuit-breaker failover, and exact Grouped-Query Attention (GQA) KV-cache serving math.

---

## Key Capabilities

### 1. Adaptive Multi-Provider Router, 256-Dim Semantic Cache & Circuit-Breaker Failover
- **6 Multi-Cloud Model Endpoints**:
  - `Gemini 2.5 Flash` (GCP Vertex AI)
  - `Claude Sonnet 4` (AWS Bedrock)
  - `GPT-4o` (Azure AI Foundry)
  - `Qwen3-32B` (Self-Hosted vLLM)
  - `Llama-3.3-70B FP8` (Self-Hosted vLLM)
  - `DeepSeek-R1-Distill-14B` (Edge INT4 Runtime)
- **Pure-Python 256-Dim Semantic Cache**: Signed feature hashing + canonical paraphrase normalization + L2 cosine similarity with tunable threshold (`0.78–0.96`), pre-warmed with 12 enterprise queries and live write-back indexing (`<4 ms` TTFT, `$0.0000` token cost on hit).
- **Complexity Classifier & Policy Engine**: Scores prompt reasoning/code complexity and ranks providers across `Balanced Utility`, `Cost-Optimized`, `Latency-SLA (<350ms TTFT)`, and `Quality-First` policies.
- **Interactive Circuit-Breaker Fault Injection**: Inject `429 Rate Limit` or `503 Region Outage` faults on any provider and inspect live automatic failover cascades, failover overhead latency, and graceful degraded guardrails.

### 2. Self-Hosted vLLM PagedAttention & GPU Break-Even Planner
- **Exact GQA KV-Cache Math**: Computes exact KV memory per token (`2 × num_layers × num_kv_heads × head_dim × kv_bytes`) across `Qwen3-8B`, `DeepSeek-R1-14B`, `Mistral-Small-24B`, `Qwen2.5-32B`, and `Llama-3.3-70B`, proving exact 50% KV savings from `FP8` vs `FP16` KV cache.
- **GPU Roofline & VRAM Budgeting**: Models `L40S 48GB`, `A100 80GB`, `H100 80GB`, `2x H100 (TP=2)`, and `4x H100 (TP=4)` with stacked VRAM allocation bars (Weights, Active KV Cache, CUDA Graphs, Headroom, Reserve), max concurrent sessions, prefill TTFT, and HBM bandwidth roofline decode tok/s.
- **Interactive Self-Hosted vs Managed API Break-Even Chart**: Log-scaled monthly TCO comparison from `10k` to `10M` daily requests including replica autoscaling and cluster ops overhead.

### 3. 100-Request Mixed-Complexity Workload Replay & FinOps Audit
- Replays 100 enterprise prompts (`32%` Simple FAQ, `28%` SQL/Code Gen, `24%` Multi-Doc RAG, `16%` Deep Reasoning) under configurable semantic repeat rates and transient `429/503` fault rates.
- Compares **All-Frontier Baseline (Claude Sonnet 4)** vs **Static Single-Model (Azure GPT-4o)** vs **InferenceMesh Adaptive Router + Semantic Cache** on P50/P95 TTFT, cache hit %, failover recoveries, unhandled errors, SLA pass rate, quality index, and projected monthly FinOps spend.

---

## Architecture

```text
llm-inference-router-studio-app/
├── api/index.py                 # Vercel serverless FastAPI + built React SPA entrypoint
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI REST endpoints (/api/health, /catalog, /route, /serving/capacity, /traffic/simulate)
│   │   ├── models.py            # Pydantic v2 request/response schemas
│   │   ├── router_engine.py     # Complexity classifier, 256-dim semantic cache, policy ranker & failover engine
│   │   ├── serving_math.py      # Exact GQA KV-cache, PagedAttention blocks, roofline tok/s & break-even math
│   │   └── traffic_sim.py       # 100-request workload replay & 3-strategy FinOps audit engine
│   └── tests/
│       └── test_inference_mesh.py
├── frontend/                    # React 18 + TypeScript + Vite SPA
└── vercel.json                  # Production build & serverless routing config
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Gateway health status, configured clouds & live semantic cache size |
| `GET` | `/api/catalog` | Returns 6 model endpoints, 6 enterprise presets, 5 serving models, and 5 GPU clusters |
| `POST` | `/api/route` | Routes a prompt with semantic cache lookup, policy scoring, circuit-breaker failover & cache write-back |
| `POST` | `/api/cache/reset` | Resets live semantic cache back to the 12 pre-warmed enterprise seed entries |
| `POST` | `/api/serving/capacity` | Computes exact GQA KV-cache bytes/tok, max concurrency, VRAM breakdown & break-even curve |
| `POST` | `/api/traffic/simulate` | Runs 100-request mixed-complexity workload replay across 3 routing strategies |

## Local Development

```bash
# Backend
pip install -r requirements.txt
uvicorn app.main:app --app-dir backend --reload --port 8000

# Frontend
cd frontend
npm install
npm run dev
```

## Testing

```bash
python3 -m pytest -v backend/tests/test_inference_mesh.py
```
