"""Adaptive multi-provider LLM router, pure-Python 256-dim semantic cache, and circuit-breaker failover engine."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.models import (
    CacheLookupResult,
    ComplexityAnalysis,
    FaultMode,
    ModelEndpoint,
    PromptPreset,
    ProviderScoreRow,
    RouteRequest,
    RouteResponse,
    RoutingPolicy,
    WaterfallStep,
)

EMBED_DIM = 256
MAX_CACHE_ENTRIES = 128

ENDPOINTS: List[ModelEndpoint] = [
    ModelEndpoint(
        id="gemini-2.5-flash",
        name="Gemini 2.5 Flash",
        provider="Google Vertex AI",
        cloud="GCP",
        region="us-central1",
        deployment_type="managed_api",
        tier="fast",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        base_ttft_ms=175.0,
        decode_tps=158.0,
        quality_index=0.87,
        max_context_tokens=1_000_000,
        sla_uptime_pct=99.95,
        color_token="sky",
    ),
    ModelEndpoint(
        id="claude-sonnet-4",
        name="Claude Sonnet 4",
        provider="AWS Bedrock",
        cloud="AWS",
        region="us-east-1",
        deployment_type="managed_api",
        tier="frontier",
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        base_ttft_ms=420.0,
        decode_tps=74.0,
        quality_index=0.97,
        max_context_tokens=200_000,
        sla_uptime_pct=99.95,
        color_token="violet",
    ),
    ModelEndpoint(
        id="gpt-4o-foundry",
        name="GPT-4o",
        provider="Azure AI Foundry",
        cloud="Azure",
        region="eastus2",
        deployment_type="managed_api",
        tier="frontier",
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        base_ttft_ms=360.0,
        decode_tps=88.0,
        quality_index=0.95,
        max_context_tokens=128_000,
        sla_uptime_pct=99.95,
        color_token="emerald",
    ),
    ModelEndpoint(
        id="qwen3-32b-vllm",
        name="Qwen3-32B",
        provider="Self-Hosted vLLM",
        cloud="Private GPU",
        region="us-west-gpu-01",
        deployment_type="self_hosted_vllm",
        tier="mid",
        input_cost_per_1m=0.22,
        output_cost_per_1m=0.52,
        base_ttft_ms=235.0,
        decode_tps=118.0,
        quality_index=0.90,
        max_context_tokens=131_072,
        sla_uptime_pct=99.90,
        color_token="cyan",
    ),
    ModelEndpoint(
        id="llama-3.3-70b-fp8-vllm",
        name="Llama-3.3-70B FP8",
        provider="Self-Hosted vLLM",
        cloud="Private GPU",
        region="us-west-gpu-02",
        deployment_type="self_hosted_vllm",
        tier="high",
        input_cost_per_1m=0.42,
        output_cost_per_1m=0.88,
        base_ttft_ms=305.0,
        decode_tps=94.0,
        quality_index=0.93,
        max_context_tokens=131_072,
        sla_uptime_pct=99.90,
        color_token="indigo",
    ),
    ModelEndpoint(
        id="deepseek-r1-distill-14b-edge",
        name="DeepSeek-R1-Distill-14B",
        provider="Edge INT4 Runtime",
        cloud="Edge PoP",
        region="edge-global-anycast",
        deployment_type="edge_quantized",
        tier="edge",
        input_cost_per_1m=0.08,
        output_cost_per_1m=0.24,
        base_ttft_ms=122.0,
        decode_tps=196.0,
        quality_index=0.83,
        max_context_tokens=65_536,
        sla_uptime_pct=99.85,
        color_token="amber",
    ),
]

ENDPOINT_BY_ID: Dict[str, ModelEndpoint] = {ep.id: ep for ep in ENDPOINTS}

PROMPT_PRESETS: List[PromptPreset] = [
    PromptPreset(
        id="cache-paraphrase-sso",
        label="Semantic Cache Hit (SSO Reset)",
        category="Enterprise FAQ",
        prompt="How do I reset my Okta SSO password and MFA device after getting locked out?",
        recommended_policy="balanced",
        expected_behavior="Hits pre-warmed semantic cache (<4 ms, $0.0000 cost)",
    ),
    PromptPreset(
        id="cache-paraphrase-k8s",
        label="Semantic Cache Hit (K8s OOMKill)",
        category="DevOps Runbook",
        prompt="How can we diagnose and fix Kubernetes pod OOMKilled exit code 137 errors?",
        recommended_policy="latency_sla",
        expected_behavior="Paraphrase matches pre-warmed K8s runbook in semantic cache",
    ),
    PromptPreset(
        id="sql-window-cohort",
        label="SQL Cohort Retention Query",
        category="SQL & Code Gen",
        prompt=(
            "Write a PostgreSQL query using CTEs and window functions to compute monthly "
            "net dollar retention (NDR) per enterprise cohort, excluding churned trial accounts "
            "and flagging accounts with >20% expansion."
        ),
        recommended_policy="balanced",
        expected_behavior="Moderate/complex code task -> routes to Qwen3-32B or Llama-3.3-70B FP8",
    ),
    PromptPreset(
        id="frontier-architecture",
        label="Multi-Region Consensus Architecture",
        category="Deep Reasoning",
        prompt=(
            "Design a multi-region active-active LLM inference control plane across AWS Bedrock, "
            "GCP Vertex AI, and self-hosted vLLM H100 clusters. Prove how bounded staleness in a "
            "distributed semantic cache interacts with tenant PII isolation, circuit-breaker half-open "
            "probes, and strict p95 TTFT < 350ms SLAs during an East-coast regional outage."
        ),
        recommended_policy="quality_first",
        expected_behavior="Frontier reasoning complexity -> routes to Claude Sonnet 4 / GPT-4o (or fails over if faulted)",
    ),
    PromptPreset(
        id="edge-triage",
        label="Ultra-Low-Latency Support Triage",
        category="Realtime Classification",
        prompt="Classify this support ticket into billing, security, or outage and extract severity: 'API gateway returning 502 intermittently for webhook deliveries.'",
        recommended_policy="latency_sla",
        expected_behavior="Simple + strict latency SLA -> routes to Edge INT4 or Gemini 2.5 Flash",
    ),
    PromptPreset(
        id="rag-synthesis",
        label="Multi-Doc Compliance RAG Audit",
        category="Multi-Doc RAG",
        prompt=(
            "Synthesize our SOC2 Type II audit controls, EU AI Act logging obligations, and "
            "HIPAA BAA retention schedules into a unified compliance gap matrix with remediation "
            "priorities and cross-document citations."
        ),
        recommended_policy="cost_optimized",
        expected_behavior="High-value synthesis -> balances quality floor with low self-hosted / Gemini cost",
    ),
]


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "about", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "do", "does", "did", "can", "could", "should", "would", "will", "shall",
    "i", "me", "my", "we", "our", "you", "your", "it", "its", "this", "that",
    "these", "those", "and", "or", "but", "if", "then", "so", "than", "when",
    "how", "what", "where", "which", "who", "why", "out", "get", "getting",
    "please", "tell", "explain", "give", "show", "help", "need", "want",
}

CANONICAL_SYNONYMS: Dict[str, str] = {
    "passwords": "password",
    "passcode": "password",
    "credentials": "password",
    "sso": "okta",
    "device": "mfa",
    "authenticator": "mfa",
    "resetting": "reset",
    "recover": "reset",
    "recovery": "reset",
    "unlock": "locked",
    "lockout": "locked",
    "invoices": "invoice",
    "receipts": "invoice",
    "billing": "billing",
    "bills": "billing",
    "download": "export",
    "downloading": "export",
    "exporting": "export",
    "oomkill": "oomkilled",
    "oom": "oomkilled",
    "pods": "pod",
    "containers": "pod",
    "k8s": "kubernetes",
    "troubleshoot": "diagnose",
    "troubleshooting": "diagnose",
    "debug": "diagnose",
    "debugging": "diagnose",
    "resolve": "fix",
    "fixing": "fix",
    "refunds": "refund",
    "reimbursement": "refund",
    "cancellation": "cancel",
    "cancelling": "cancel",
    "retaining": "retention",
    "retain": "retention",
    "certificates": "certificate",
    "certs": "certificate",
    "ssl": "tls",
    "renewing": "renewal",
    "renew": "renewal",
    "rotating": "renewal",
    "chunks": "chunking",
    "chunk": "chunking",
    "splitting": "chunking",
    "retries": "backoff",
    "retry": "backoff",
    "throttling": "ratelimit",
    "throttled": "ratelimit",
    "429": "ratelimit",
    "kv": "kvcache",
    "paged": "pagedattention",
    "quarterly": "quarter",
    "earnings": "revenue",
}


def _normalize_token(tok: str) -> str:
    t = tok.lower().strip()
    if t in CANONICAL_SYNONYMS:
        t = CANONICAL_SYNONYMS[t]
    # Lightweight suffix normalization for paraphrase matching
    for suffix in ("ings", "ing", "tion", "ions", "ment", "ness", "ers", "ies", "es", "ed", "s"):
        if len(t) > len(suffix) + 3 and t.endswith(suffix):
            if suffix == "ies":
                t = t[:-3] + "y"
            else:
                t = t[: -len(suffix)]
            break
    return CANONICAL_SYNONYMS.get(t, t)


def embed_text_256(text: str) -> List[float]:
    """Compute a deterministic L2-normalized 256-dim semantic vector using signed feature hashing."""
    cleaned = re.sub(r"[^a-z0-9\s\-_]", " ", text.lower())
    cleaned = cleaned.replace("rate limit", "ratelimit").replace("kv-cache", "kvcache").replace("kv cache", "kvcache")
    raw_tokens = [t for t in re.split(r"[\s\-_]+", cleaned) if len(t) >= 2]
    surface_tokens = [t for t in raw_tokens if t not in STOPWORDS]
    content_tokens = [_normalize_token(t) for t in surface_tokens]
    if not content_tokens:
        content_tokens = [_normalize_token(t) for t in raw_tokens] or ["empty"]

    vec = [0.0] * EMBED_DIM

    def _add_feature(feature: str, weight: float) -> None:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        idx1 = int.from_bytes(digest[0:2], "big") % EMBED_DIM
        sign1 = 1.0 if (digest[2] & 1) == 0 else -1.0
        idx2 = int.from_bytes(digest[3:5], "big") % EMBED_DIM
        sign2 = 1.0 if (digest[5] & 1) == 0 else -1.0
        vec[idx1] += sign1 * weight
        vec[idx2] += sign2 * (weight * 0.5)

    # Deduplicated canonical unigrams (highest weight for paraphrase robustness)
    unique_tokens = list(dict.fromkeys(content_tokens))
    for tok in unique_tokens:
        _add_feature(f"u:{tok}", 2.2)
        if len(tok) >= 4:
            for i in range(len(tok) - 3):
                _add_feature(f"c:{tok[i:i+4]}", 0.22)

    # Light surface tokens distinguish exact matches (1.00) from close paraphrases (~0.88-0.94)
    for tok in dict.fromkeys(surface_tokens):
        _add_feature(f"s:{tok}", 0.75)

    # Light canonical bigrams preserve multi-word technical phrases without hurting paraphrase recall
    for i in range(len(unique_tokens) - 1):
        _add_feature(f"b:{unique_tokens[i]}_{unique_tokens[i+1]}", 0.45)

    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return max(0.0, min(1.0, dot))


@dataclass
class SemanticCacheEntry:
    entry_id: str
    query: str
    vector: List[float]
    response_preview: str
    origin_model: str
    is_seed: bool = False


SEED_CACHE_ITEMS: List[Tuple[str, str, str, str]] = [
    (
        "seed-01",
        "How do I reset my Okta SSO password and MFA device when locked out?",
        "Gemini 2.5 Flash",
        "Open the IT Self-Service Portal -> Identity -> Reset Okta MFA & Password. Verify via backup passkey or manager approval ticket; Okta unlocks the session within 90 seconds.",
    ),
    (
        "seed-02",
        "How do I export monthly billing invoices and GST receipts in PDF format?",
        "DeepSeek-R1-Distill-14B",
        "Navigate to Console -> Billing -> Invoices -> Select fiscal period -> Export PDF/CSV bundle. Automated monthly invoice webhooks can also push directly to S3 or NetSuite.",
    ),
    (
        "seed-03",
        "How to diagnose and fix Kubernetes pod OOMKilled exit code 137 errors?",
        "Qwen3-32B",
        "Run `kubectl describe pod` to confirm `Reason: OOMKilled (Exit Code 137)`. Compare container RSS peak in Prometheus against `resources.limits.memory`, check JVM/Python heap caps, and raise memory limit or tune worker concurrency.",
    ),
    (
        "seed-04",
        "What is our SOC2 Type II log retention policy for production audit trails?",
        "Gemini 2.5 Flash",
        "Production authentication, IAM, and inference gateway audit logs must be retained in immutable WORM storage for 365 days hot/warm and 7 years archived with KMS encryption.",
    ),
    (
        "seed-05",
        "Write a SQL window function query to calculate YoY monthly revenue growth.",
        "Qwen3-32B",
        "Use `LAG(monthly_rev, 12) OVER (ORDER BY month)` inside a CTE, then compute `(monthly_rev - prior_year_rev) / NULLIF(prior_year_rev, 0) * 100.0 AS yoy_growth_pct`.",
    ),
    (
        "seed-06",
        "How does vLLM PagedAttention reduce KV cache memory fragmentation?",
        "Llama-3.3-70B FP8",
        "PagedAttention partitions each sequence's KV cache into fixed-size non-contiguous blocks (typically 16 tokens) managed via a block table, eliminating pre-allocated contiguous slab waste and enabling copy-on-write prefix sharing.",
    ),
    (
        "seed-07",
        "What is our enterprise refund and subscription cancellation SLA policy?",
        "DeepSeek-R1-Distill-14B",
        "Annual enterprise plans may cancel with 30-day notice before renewal; SLA uptime credits trigger automatically below 99.9% monthly availability and apply to the next billing cycle.",
    ),
    (
        "seed-08",
        "How should we implement exponential backoff with jitter for HTTP 429 rate limits?",
        "Qwen3-32B",
        "Respect the `Retry-After` header first; otherwise apply full-jitter backoff `sleep = random(0, min(cap, base * 2^attempt))`, cap retries at 3, and trip a circuit breaker to failover to a secondary cloud region.",
    ),
    (
        "seed-09",
        "What chunk size and overlap work best for hybrid dense plus BM25 RAG pipelines?",
        "Llama-3.3-70B FP8",
        "Start with 512-token structure-aware chunks and 10-15% overlap, fuse dense embeddings + BM25 via Reciprocal Rank Fusion (RRF), and rerank top-40 candidates down to top-6 before generation.",
    ),
    (
        "seed-10",
        "How do we rotate expiring TLS certificates on the API ingress gateway without downtime?",
        "Gemini 2.5 Flash",
        "Enable cert-manager ACME/Vault auto-renewal 30 days prior to expiry, stage the new leaf+intermediate bundle in Kubernetes Secret, and verify Envoy SDS hot-reload via `openssl s_client`.",
    ),
    (
        "seed-11",
        "Compare AWS Bedrock vs GCP Vertex AI data residency controls for EU tenants.",
        "Claude Sonnet 4",
        "Both AWS Bedrock (eu-central-1/eu-west-1) and GCP Vertex AI (europe-west4) enforce zero-data-retention (ZDR) and in-region inference; pair with cross-region routing guardrails so failover stays strictly within EEA endpoints.",
    ),
    (
        "seed-12",
        "Summarize Q4 executive KPI highlights template for board reporting.",
        "Gemini 2.5 Flash",
        "Structure into 4 blocks: (1) ARR & Net Dollar Retention, (2) Gross Margin & GPU Inference Unit Economics, (3) Enterprise Pipeline & Win-Rate, and (4) Top 3 Reliability/Compliance Risks.",
    ),
]


class SemanticCacheStore:
    """Thread-safe in-memory semantic cache with pre-warmed seed entries and live insertion."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: List[SemanticCacheEntry] = []
        self._counter = 0
        self.reset_to_seed()

    def reset_to_seed(self) -> None:
        with self._lock:
            self._entries = [
                SemanticCacheEntry(
                    entry_id=entry_id,
                    query=query,
                    vector=embed_text_256(query),
                    response_preview=preview,
                    origin_model=origin,
                    is_seed=True,
                )
                for entry_id, query, origin, preview in SEED_CACHE_ITEMS
            ]
            self._counter = len(self._entries)

    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    def lookup(self, prompt: str, threshold: float) -> Tuple[Optional[SemanticCacheEntry], float, float]:
        q_vec = embed_text_256(prompt)
        best_entry: Optional[SemanticCacheEntry] = None
        best_sim = 0.0
        with self._lock:
            for entry in self._entries:
                sim = cosine_similarity(q_vec, entry.vector)
                if sim > best_sim:
                    best_sim = sim
                    best_entry = entry
            n_entries = len(self._entries)

        # Realistic sub-4ms HNSW/flat SIMD lookup latency in microseconds -> ms
        lookup_ms = round(1.4 + min(2.1, n_entries * 0.018), 2)
        if best_entry is not None and best_sim >= threshold:
            return best_entry, round(best_sim, 4), lookup_ms
        return None, round(best_sim, 4), lookup_ms

    def insert(self, prompt: str, response_preview: str, origin_model: str) -> str:
        vec = embed_text_256(prompt)
        with self._lock:
            self._counter += 1
            entry_id = f"live-{self._counter:04d}"
            self._entries.append(
                SemanticCacheEntry(
                    entry_id=entry_id,
                    query=prompt[:240],
                    vector=vec,
                    response_preview=response_preview,
                    origin_model=origin_model,
                    is_seed=False,
                )
            )
            # Evict oldest non-seed entries if over cap
            if len(self._entries) > MAX_CACHE_ENTRIES:
                for idx, entry in enumerate(self._entries):
                    if not entry.is_seed:
                        self._entries.pop(idx)
                        break
            return entry_id


GLOBAL_SEMANTIC_CACHE = SemanticCacheStore()


COMPLEXITY_KEYWORDS_HIGH = {
    "prove", "architecture", "distributed", "consensus", "trade-off", "tradeoff",
    "active-active", "staleness", "isolation", "compliance", "remediation",
    "synthesize", "multi-region", "theorem", "formal", "audit", "matrix",
    "hipaa", "soc2", "eu ai act", "threat model", "defense-in-depth", "failover", "adversarial",
}
COMPLEXITY_KEYWORDS_CODE = {
    "sql", "postgresql", "cte", "window function", "python", "typescript",
    "kubernetes", "dockerfile", "regex", "algorithm", "optimize", "query",
    "code", "refactor", "latency", "vllm", "kv-cache", "pagedattention",
}
COMPLEXITY_KEYWORDS_SIMPLE = {
    "classify", "extract", "summarize", "reset", "password", "invoice",
    "faq", "status", "translate", "severity", "ticket", "refund",
}


def analyze_prompt_complexity(prompt: str) -> ComplexityAnalysis:
    lower = prompt.lower()
    words = re.findall(r"\b\w+\b", lower)
    word_count = max(1, len(words))

    score = 0.22
    signals: List[str] = []

    # Length contribution
    if word_count > 45:
        score += 0.24
        signals.append(f"long-prompt ({word_count} words)")
    elif word_count > 22:
        score += 0.13
        signals.append(f"multi-clause ({word_count} words)")
    else:
        signals.append(f"concise ({word_count} words)")

    high_hits = [kw for kw in COMPLEXITY_KEYWORDS_HIGH if kw in lower]
    code_hits = [kw for kw in COMPLEXITY_KEYWORDS_CODE if kw in lower]
    simple_hits = [kw for kw in COMPLEXITY_KEYWORDS_SIMPLE if kw in lower]

    if high_hits:
        score += min(0.42, 0.14 * len(high_hits))
        signals.append("reasoning:" + ",".join(sorted(high_hits)[:3]))
    if code_hits:
        score += min(0.26, 0.10 * len(code_hits))
        signals.append("technical:" + ",".join(sorted(code_hits)[:3]))
    if simple_hits and not high_hits:
        score -= min(0.14, 0.05 * len(simple_hits))
        signals.append("routine-intent:" + ",".join(sorted(simple_hits)[:2]))

    if ";" in prompt or "\n" in prompt or prompt.count(",") >= 3:
        score += 0.08
        signals.append("multi-constraint")

    score = round(max(0.08, min(0.98, score)), 3)

    if score >= 0.74:
        tier = "frontier_reasoning"
        out_tokens = 680
    elif score >= 0.50:
        tier = "complex"
        out_tokens = 460
    elif score >= 0.30:
        tier = "moderate"
        out_tokens = 280
    else:
        tier = "simple"
        out_tokens = 140

    est_input_tokens = max(24, int(word_count * 1.45) + 90)  # includes system prompt overhead
    return ComplexityAnalysis(
        score=score,
        tier=tier,
        estimated_input_tokens=est_input_tokens,
        estimated_output_tokens=out_tokens,
        signals=signals[:5],
    )


def estimate_endpoint_cost(endpoint: ModelEndpoint, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * endpoint.input_cost_per_1m + output_tokens * endpoint.output_cost_per_1m) / 1_000_000.0


def estimate_endpoint_latency(endpoint: ModelEndpoint, input_tokens: int, output_tokens: int) -> Tuple[float, float]:
    # Prefill scales gently with input length; decode scales with output_tokens / decode_tps
    prefill_extra_ms = (input_tokens / 1000.0) * (18.0 if endpoint.tier in ("edge", "fast") else 28.0)
    ttft_ms = round(endpoint.base_ttft_ms + prefill_extra_ms, 1)
    decode_ms = (output_tokens / endpoint.decode_tps) * 1000.0
    total_ms = round(ttft_ms + decode_ms, 1)
    return ttft_ms, total_ms


def _score_endpoints(
    complexity: ComplexityAnalysis,
    policy: RoutingPolicy,
    ttft_sla_ms: float,
    faults: Dict[str, FaultMode],
) -> List[ProviderScoreRow]:
    # Minimum desired quality floor based on complexity
    if complexity.tier == "frontier_reasoning":
        quality_floor = 0.93
    elif complexity.tier == "complex":
        quality_floor = 0.89
    elif complexity.tier == "moderate":
        quality_floor = 0.85
    else:
        quality_floor = 0.80

    costs = [
        estimate_endpoint_cost(ep, complexity.estimated_input_tokens, complexity.estimated_output_tokens)
        for ep in ENDPOINTS
    ]
    max_cost = max(costs) or 1e-6

    scored: List[ProviderScoreRow] = []
    for ep, cost in zip(ENDPOINTS, costs):
        ttft_ms, total_ms = estimate_endpoint_latency(
            ep, complexity.estimated_input_tokens, complexity.estimated_output_tokens
        )
        meets_sla = ttft_ms <= ttft_sla_ms

        # Normalized 0..1 component scores
        # Cost score uses log scaling so $0.0002 vs $0.015 differentiates sharply
        cost_norm = 1.0 - (math.log1p(cost * 10000.0) / math.log1p(max_cost * 10000.0))
        latency_norm = max(0.0, min(1.0, 1.0 - (ttft_ms - 100.0) / 480.0))
        quality_norm = max(0.0, min(1.0, (ep.quality_index - 0.78) / 0.20))

        # Complexity fit: penalize under-powered models on hard prompts, slight penalty for overkill on simple
        if ep.quality_index < quality_floor:
            fit_penalty = (quality_floor - ep.quality_index) * 3.8
        else:
            fit_penalty = 0.0

        overkill_penalty = 0.0
        if complexity.tier == "simple" and ep.tier == "frontier":
            overkill_penalty = 0.18

        if policy == "cost_optimized":
            utility = 0.56 * cost_norm + 0.26 * quality_norm + 0.18 * latency_norm - fit_penalty * 0.9 - overkill_penalty
            rationale = "Lowest $/token meeting complexity quality floor"
        elif policy == "latency_sla":
            sla_penalty = 0.0 if meets_sla else 0.42
            utility = 0.54 * latency_norm + 0.24 * quality_norm + 0.22 * cost_norm - sla_penalty - fit_penalty * 0.55
            rationale = "Meets TTFT SLA target" if meets_sla else f"Exceeds {int(ttft_sla_ms)}ms TTFT SLA"
        elif policy == "quality_first":
            utility = 0.85 * quality_norm + 0.10 * latency_norm + 0.05 * cost_norm - fit_penalty * 1.1
            rationale = "Maximizes reasoning quality & synthesis fidelity"
        else:  # balanced
            sla_bonus = 0.08 if meets_sla else -0.10
            utility = 0.36 * quality_norm + 0.36 * cost_norm + 0.28 * latency_norm + sla_bonus - fit_penalty - overkill_penalty * 0.6
            rationale = "Pareto-optimal quality, latency & FinOps balance"

        fault_state: FaultMode = faults.get(ep.id, "healthy")
        scored.append(
            ProviderScoreRow(
                endpoint_id=ep.id,
                name=ep.name,
                provider=ep.provider,
                cloud=ep.cloud,
                tier=ep.tier,
                fault_state=fault_state,
                estimated_ttft_ms=ttft_ms,
                estimated_total_latency_ms=total_ms,
                estimated_cost_usd=round(cost, 6),
                quality_index=ep.quality_index,
                utility_score=round(utility, 4),
                meets_ttft_sla=meets_sla,
                selected=False,
                failed_over=False,
                rank=0,
                rationale=rationale,
            )
        )

    scored.sort(key=lambda r: r.utility_score, reverse=True)
    for idx, row in enumerate(scored, start=1):
        row.rank = idx
    return scored


def _generate_response_preview(prompt: str, endpoint: ModelEndpoint, complexity: ComplexityAnalysis) -> str:
    snippet = prompt.strip().replace("\n", " ")
    if len(snippet) > 95:
        snippet = snippet[:92] + "..."
    if complexity.tier == "frontier_reasoning":
        return (
            f"[{endpoint.name} • {endpoint.cloud}] Synthesized architectural plan for \"{snippet}\": "
            "Enforce tenant-scoped cache keys, regional circuit breakers (30s cooldown, half-open probe at 10% traffic), "
            "and dual-cloud failover with bounded p95 TTFT < 350ms."
        )
    if complexity.tier == "complex":
        return (
            f"[{endpoint.name} • {endpoint.cloud}] Generated structured technical output for \"{snippet}\": "
            "Validated edge cases, optimized execution path, and attached verifiable citations/metrics."
        )
    if complexity.tier == "moderate":
        return (
            f"[{endpoint.name} • {endpoint.cloud}] Completed balanced inference for \"{snippet}\" "
            f"with ~{complexity.estimated_output_tokens} output tokens at {endpoint.decode_tps:.0f} tok/s."
        )
    return (
        f"[{endpoint.name} • {endpoint.cloud}] Fast-path classification/response for \"{snippet}\" "
        f"completed within edge latency budget."
    )


def route_prompt(
    req: RouteRequest,
    cache_store: Optional[SemanticCacheStore] = None,
) -> RouteResponse:
    store = cache_store or GLOBAL_SEMANTIC_CACHE
    complexity = analyze_prompt_complexity(req.prompt)
    frontier_ep = ENDPOINT_BY_ID["claude-sonnet-4"]
    baseline_frontier_cost = round(
        estimate_endpoint_cost(frontier_ep, complexity.estimated_input_tokens, complexity.estimated_output_tokens),
        6,
    )

    req_hash = hashlib.sha256(f"{req.prompt}|{req.policy}|{req.cache_threshold}".encode("utf-8")).hexdigest()[:10]
    request_id = f"mesh-{req_hash}"

    waterfall: List[WaterfallStep] = []
    step_idx = 1

    # Step 1: Complexity analysis
    waterfall.append(
        WaterfallStep(
            step_index=step_idx,
            stage="Complexity Classifier",
            target=f"{complexity.tier} (score {complexity.score:.2f})",
            status="completed",
            latency_ms=1.1,
            detail=f"Est. {complexity.estimated_input_tokens} in / {complexity.estimated_output_tokens} out tokens • {', '.join(complexity.signals[:3])}",
        )
    )
    step_idx += 1

    # Step 2: Semantic Cache Lookup
    matched_entry: Optional[SemanticCacheEntry] = None
    best_sim = 0.0
    lookup_ms = 0.0
    if req.cache_enabled:
        matched_entry, best_sim, lookup_ms = store.lookup(req.prompt, req.cache_threshold)
        if matched_entry is not None:
            waterfall.append(
                WaterfallStep(
                    step_index=step_idx,
                    stage="Semantic Cache (256-dim Cosine)",
                    target=f"CACHE HIT ({matched_entry.entry_id})",
                    status="hit",
                    latency_ms=lookup_ms,
                    detail=f"Cosine similarity {best_sim:.3f} >= threshold {req.cache_threshold:.2f} (origin: {matched_entry.origin_model})",
                )
            )
            scored_rows = _score_endpoints(complexity, req.policy, req.ttft_sla_ms, req.faults)
            total_ms = round(1.1 + lookup_ms, 2)
            return RouteResponse(
                request_id=request_id,
                policy=req.policy,
                complexity=complexity,
                cache=CacheLookupResult(
                    enabled=True,
                    hit=True,
                    threshold=req.cache_threshold,
                    best_similarity=best_sim,
                    lookup_latency_ms=lookup_ms,
                    matched_entry_id=matched_entry.entry_id,
                    matched_query=matched_entry.query,
                    matched_origin_model=matched_entry.origin_model,
                    cache_size_after=store.size(),
                    inserted_new_entry=False,
                ),
                selected_endpoint_id="semantic-cache",
                selected_endpoint_name="Semantic Cache Hit",
                selected_provider="InferenceMesh Edge Vector Cache",
                selected_cloud="In-Memory PoP",
                served_from_cache=True,
                failover_triggered=False,
                failover_hops=0,
                all_providers_failed=False,
                ttft_ms=total_ms,
                total_latency_ms=total_ms,
                failover_overhead_ms=0.0,
                actual_cost_usd=0.0,
                baseline_frontier_cost_usd=baseline_frontier_cost,
                cost_saved_usd=baseline_frontier_cost,
                cost_saved_pct=100.0,
                response_preview=matched_entry.response_preview,
                waterfall=waterfall,
                provider_scores=scored_rows,
            )
        else:
            waterfall.append(
                WaterfallStep(
                    step_index=step_idx,
                    stage="Semantic Cache (256-dim Cosine)",
                    target="CACHE MISS",
                    status="miss",
                    latency_ms=lookup_ms,
                    detail=f"Best cosine similarity {best_sim:.3f} < threshold {req.cache_threshold:.2f} — forwarding to adaptive router",
                )
            )
            step_idx += 1

    # Step 3: Policy Ranking + Circuit-Breaker Failover Cascade
    scored_rows = _score_endpoints(complexity, req.policy, req.ttft_sla_ms, req.faults)
    failover_overhead_ms = 0.0
    failover_hops = 0
    chosen_row: Optional[ProviderScoreRow] = None

    for row in scored_rows:
        if row.fault_state == "rate_limit_429":
            hop_ms = 42.0
            failover_overhead_ms += hop_ms
            failover_hops += 1
            row.failed_over = True
            waterfall.append(
                WaterfallStep(
                    step_index=step_idx,
                    stage="Circuit Breaker Failover",
                    target=f"{row.name} ({row.cloud})",
                    status="failed_429",
                    latency_ms=hop_ms,
                    detail="HTTP 429 Rate Limit Exceeded — tripped short-circuit breaker; cascading to next ranked provider",
                )
            )
            step_idx += 1
            continue
        if row.fault_state == "region_outage_503":
            hop_ms = 68.0
            failover_overhead_ms += hop_ms
            failover_hops += 1
            row.failed_over = True
            waterfall.append(
                WaterfallStep(
                    step_index=step_idx,
                    stage="Circuit Breaker Failover",
                    target=f"{row.name} ({row.cloud})",
                    status="failed_503",
                    latency_ms=hop_ms,
                    detail="HTTP 503 Region Outage — upstream health probe open; draining to healthy cloud provider",
                )
            )
            step_idx += 1
            continue

        chosen_row = row
        row.selected = True
        break

    if chosen_row is None:
        total_ms = round(1.1 + lookup_ms + failover_overhead_ms, 1)
        waterfall.append(
            WaterfallStep(
                step_index=step_idx,
                stage="Degraded Guardrail",
                target="All 6 Providers Circuit-Open",
                status="degraded",
                latency_ms=2.0,
                detail="Every configured endpoint is currently faulted. Return graceful 503 fallback payload.",
            )
        )
        return RouteResponse(
            request_id=request_id,
            policy=req.policy,
            complexity=complexity,
            cache=CacheLookupResult(
                enabled=req.cache_enabled,
                hit=False,
                threshold=req.cache_threshold,
                best_similarity=best_sim,
                lookup_latency_ms=lookup_ms,
                cache_size_after=store.size(),
                inserted_new_entry=False,
            ),
            selected_endpoint_id=None,
            selected_endpoint_name="No Healthy Endpoint (Circuit Open)",
            selected_provider="Degraded Mode",
            selected_cloud="None",
            served_from_cache=False,
            failover_triggered=True,
            failover_hops=failover_hops,
            all_providers_failed=True,
            ttft_ms=total_ms,
            total_latency_ms=total_ms,
            failover_overhead_ms=round(failover_overhead_ms, 1),
            actual_cost_usd=0.0,
            baseline_frontier_cost_usd=baseline_frontier_cost,
            cost_saved_usd=0.0,
            cost_saved_pct=0.0,
            response_preview="All 6 configured LLM providers are currently circuit-open due to simulated 429/503 faults. Clear at least one provider fault to restore routing.",
            waterfall=waterfall,
            provider_scores=scored_rows,
        )

    chosen_ep = ENDPOINT_BY_ID[chosen_row.endpoint_id]
    response_preview = _generate_response_preview(req.prompt, chosen_ep, complexity)

    waterfall.append(
        WaterfallStep(
            step_index=step_idx,
            stage="Primary Inference" if failover_hops == 0 else f"Failover Target (Hop #{failover_hops})",
            target=f"{chosen_ep.name} ({chosen_ep.provider})",
            status="routed",
            latency_ms=chosen_row.estimated_ttft_ms,
            detail=f"Utility {chosen_row.utility_score:.3f} • TTFT {chosen_row.estimated_ttft_ms:.0f} ms • Decode {chosen_ep.decode_tps:.0f} tok/s",
        )
    )
    step_idx += 1

    inserted_new = False
    if req.cache_enabled and req.insert_on_miss:
        new_id = store.insert(req.prompt, response_preview, chosen_ep.name)
        inserted_new = True
        waterfall.append(
            WaterfallStep(
                step_index=step_idx,
                stage="Semantic Cache Write-Back",
                target=f"Stored {new_id}",
                status="completed",
                latency_ms=0.8,
                detail="Indexed 256-dim vector asynchronously so repeat or paraphrased queries hit cache in <4 ms",
            )
        )

    ttft_ms = round(1.1 + lookup_ms + failover_overhead_ms + chosen_row.estimated_ttft_ms, 1)
    total_ms = round(1.1 + lookup_ms + failover_overhead_ms + chosen_row.estimated_total_latency_ms, 1)
    actual_cost = chosen_row.estimated_cost_usd
    saved_usd = round(max(0.0, baseline_frontier_cost - actual_cost), 6)
    saved_pct = round((saved_usd / baseline_frontier_cost) * 100.0, 1) if baseline_frontier_cost > 0 else 0.0

    return RouteResponse(
        request_id=request_id,
        policy=req.policy,
        complexity=complexity,
        cache=CacheLookupResult(
            enabled=req.cache_enabled,
            hit=False,
            threshold=req.cache_threshold,
            best_similarity=best_sim,
            lookup_latency_ms=lookup_ms,
            cache_size_after=store.size(),
            inserted_new_entry=inserted_new,
        ),
        selected_endpoint_id=chosen_ep.id,
        selected_endpoint_name=chosen_ep.name,
        selected_provider=chosen_ep.provider,
        selected_cloud=chosen_ep.cloud,
        served_from_cache=False,
        failover_triggered=failover_hops > 0,
        failover_hops=failover_hops,
        all_providers_failed=False,
        ttft_ms=ttft_ms,
        total_latency_ms=total_ms,
        failover_overhead_ms=round(failover_overhead_ms, 1),
        actual_cost_usd=actual_cost,
        baseline_frontier_cost_usd=baseline_frontier_cost,
        cost_saved_usd=saved_usd,
        cost_saved_pct=saved_pct,
        response_preview=response_preview,
        waterfall=waterfall,
        provider_scores=scored_rows,
    )
