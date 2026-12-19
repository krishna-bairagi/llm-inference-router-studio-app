import React, { useCallback, useEffect, useState } from "react";
import { Activity, Cpu, Network, Server } from "lucide-react";
import {
  computeServingCapacity,
  fetchCatalog,
  fetchHealth,
  resetSemanticCache,
  runRoutePrompt,
  runTrafficSimulation,
} from "./api";
import { RouterPlaygroundTab } from "./components/RouterPlaygroundTab";
import { ServingCapacityTab } from "./components/ServingCapacityTab";
import { TrafficReplayTab } from "./components/TrafficReplayTab";
import type {
  CatalogResponse,
  FaultMode,
  PromptPreset,
  RouteResponse,
  RoutingPolicy,
  ServingCapacityPayload,
  ServingCapacityResponse,
  TrafficSimPayload,
  TrafficSimResponse,
} from "./types";

type TabId = "router" | "serving" | "replay";

const FAULT_CYCLE: Record<FaultMode, FaultMode> = {
  healthy: "rate_limit_429",
  rate_limit_429: "region_outage_503",
  region_outage_503: "healthy",
};

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("router");
  const [apiOnline, setApiOnline] = useState<boolean>(true);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);

  // Tab 1: Router Playground state
  const [prompt, setPrompt] = useState<string>(
    "How do I reset my Okta SSO password and MFA device after getting locked out?"
  );
  const [policy, setPolicy] = useState<RoutingPolicy>("balanced");
  const [cacheEnabled, setCacheEnabled] = useState<boolean>(true);
  const [cacheThreshold, setCacheThreshold] = useState<number>(0.84);
  const [ttftSlaMs, setTtftSlaMs] = useState<number>(350);
  const [faults, setFaults] = useState<Record<string, FaultMode>>({});
  const [cacheSize, setCacheSize] = useState<number>(12);
  const [routeResult, setRouteResult] = useState<RouteResponse | null>(null);
  const [routeLoading, setRouteLoading] = useState<boolean>(false);

  // Tab 2: vLLM KV-Cache & GPU Break-Even state
  const [servingParams, setServingParams] = useState<ServingCapacityPayload>({
    model_id: "qwen2.5-32b",
    gpu_cluster_id: "h100-1x",
    weight_dtype: "FP8",
    kv_dtype: "FP8",
    context_length: 8192,
    target_concurrency: 32,
    gpu_memory_utilization: 0.9,
    avg_output_tokens: 384,
  });
  const [servingResult, setServingResult] = useState<ServingCapacityResponse | null>(null);
  const [servingLoading, setServingLoading] = useState<boolean>(false);

  // Tab 3: 100-Request Workload Replay state
  const [replayParams, setReplayParams] = useState<TrafficSimPayload>({
    policy: "balanced",
    cache_threshold: 0.84,
    semantic_repeat_rate: 0.34,
    provider_fault_rate: 0.06,
    ttft_sla_ms: 350,
    daily_request_volume: 100_000,
    seed: 42,
  });
  const [replayResult, setReplayResult] = useState<TrafficSimResponse | null>(null);
  const [replayLoading, setReplayLoading] = useState<boolean>(false);

  const executeRoute = useCallback(
    async (override?: {
      prompt?: string;
      policy?: RoutingPolicy;
      cacheEnabled?: boolean;
      cacheThreshold?: number;
      ttftSlaMs?: number;
      faults?: Record<string, FaultMode>;
    }) => {
      const p = override?.prompt ?? prompt;
      if (p.trim().length < 2) return;
      setRouteLoading(true);
      setErrorBanner(null);
      try {
        const res = await runRoutePrompt({
          prompt: p,
          policy: override?.policy ?? policy,
          cache_enabled: override?.cacheEnabled ?? cacheEnabled,
          cache_threshold: override?.cacheThreshold ?? cacheThreshold,
          ttft_sla_ms: override?.ttftSlaMs ?? ttftSlaMs,
          faults: override?.faults ?? faults,
          insert_on_miss: true,
        });
        setRouteResult(res);
        setCacheSize(res.cache.cache_size_after);
        setApiOnline(true);
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Failed to route prompt");
      } finally {
        setRouteLoading(false);
      }
    },
    [prompt, policy, cacheEnabled, cacheThreshold, ttftSlaMs, faults]
  );

  const executeServing = useCallback(async (nextParams: ServingCapacityPayload) => {
    setServingLoading(true);
    try {
      const res = await computeServingCapacity(nextParams);
      setServingResult(res);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to compute serving capacity");
    } finally {
      setServingLoading(false);
    }
  }, []);

  const executeReplay = useCallback(async (nextParams: TrafficSimPayload) => {
    setReplayLoading(true);
    try {
      const res = await runTrafficSimulation(nextParams);
      setReplayResult(res);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to simulate 100-request workload");
    } finally {
      setReplayLoading(false);
    }
  }, []);

  // Bootstrap all 3 views on mount
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [health, cat] = await Promise.all([fetchHealth(), fetchCatalog()]);
        if (!active) return;
        setApiOnline(health.status === "ok");
        setCatalog(cat);
        setCacheSize(cat.current_cache_size);
        const firstPrompt = cat.presets[0]?.prompt ?? prompt;
        setPrompt(firstPrompt);
        const [rRes, sRes, tRes] = await Promise.all([
          runRoutePrompt({
            prompt: firstPrompt,
            policy: "balanced",
            cache_enabled: true,
            cache_threshold: 0.84,
            ttft_sla_ms: 350,
            faults: {},
            insert_on_miss: true,
          }),
          computeServingCapacity(servingParams),
          runTrafficSimulation(replayParams),
        ]);
        if (!active) return;
        setRouteResult(rRes);
        setCacheSize(rRes.cache.cache_size_after);
        setServingResult(sRes);
        setReplayResult(tRes);
      } catch (err) {
        if (!active) return;
        setApiOnline(false);
        setErrorBanner(err instanceof Error ? err.message : "Backend API unreachable");
      }
    })();
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSelectPreset = (preset: PromptPreset) => {
    const enableCacheForPreset = preset.id.startsWith("cache-") ? true : cacheEnabled;
    setPrompt(preset.prompt);
    setPolicy(preset.recommended_policy);
    setCacheEnabled(enableCacheForPreset);
    void executeRoute({
      prompt: preset.prompt,
      policy: preset.recommended_policy,
      cacheEnabled: enableCacheForPreset,
    });
  };

  const handleCycleFault = (endpointId: string) => {
    const current: FaultMode = faults[endpointId] || "healthy";
    const nextMode = FAULT_CYCLE[current];
    const nextFaults: Record<string, FaultMode> = { ...faults, [endpointId]: nextMode };
    const hasAnyFault = Object.values(nextFaults).some((f) => f !== "healthy");
    const nextCacheEnabled = hasAnyFault ? false : cacheEnabled;
    setFaults(nextFaults);
    setCacheEnabled(nextCacheEnabled);
    void executeRoute({ faults: nextFaults, cacheEnabled: nextCacheEnabled });
  };

  const handleSetFaultPreset = (mode: "clear" | "frontier_outage") => {
    const nextFaults: Record<string, FaultMode> =
      mode === "clear"
        ? {}
        : {
            "claude-sonnet-4": "region_outage_503",
            "gpt-4o-foundry": "rate_limit_429",
          };
    const nextCacheEnabled = mode === "clear";
    setFaults(nextFaults);
    setCacheEnabled(nextCacheEnabled);
    void executeRoute({ faults: nextFaults, cacheEnabled: nextCacheEnabled });
  };

  const handleResetCache = async () => {
    try {
      const res = await resetSemanticCache();
      setCacheSize(res.semantic_cache_entries);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to reset cache");
    }
  };

  const handleServingChange = (partial: Partial<ServingCapacityPayload>) => {
    const next = { ...servingParams, ...partial };
    setServingParams(next);
    void executeServing(next);
  };

  const handleReplayParamChange = (partial: Partial<TrafficSimPayload>) => {
    const next = { ...replayParams, ...partial };
    setReplayParams(next);
    void executeReplay(next);
  };

  return (
    <div className="app-shell">
      {/* TOP CONTROL PLANE HEADER */}
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark" aria-hidden="true">
            <Network size={22} />
          </div>
          <div className="brand-copy">
            <div className="brand-title-row">
              <h1>InferenceMesh AI</h1>
              <span className="env-pill mono">Multi-Cloud LLM Gateway</span>
            </div>
            <p className="brand-subtitle">
              Adaptive Multi-Provider Routing, 256-dim Semantic Cache, Circuit-Breaker Failover &amp; vLLM KV-Cache Capacity Studio
            </p>
          </div>
        </div>

        <div className="topbar-right">
          <span className={`telemetry-chip mono ${apiOnline ? "chip-online" : "chip-offline"}`}>
            <span className={`pulse-dot ${apiOnline ? "dot-online" : "dot-offline"}`} />
            {apiOnline ? "Gateway Online" : "Gateway Offline"}
          </span>
          <span className="telemetry-chip mono">
            <Cpu size={13} className="text-sky" />
            {catalog ? `${catalog.endpoints.length} Clouds` : "6 Clouds"}
          </span>
          <span className="telemetry-chip mono">
            <Server size={13} className="text-emerald" />
            {cacheSize} Cache Vecs
          </span>
        </div>
      </header>

      {errorBanner && (
        <div className="alert-banner alert-rose" role="alert">
          <span>{errorBanner}</span>
          <button type="button" className="mini-btn" onClick={() => setErrorBanner(null)}>
            Dismiss
          </button>
        </div>
      )}

      {/* PRIMARY 3-TAB NAVIGATION */}
      <nav className="tab-nav" aria-label="Primary studio modules">
        <button
          type="button"
          className={`tab-btn ${activeTab === "router" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("router")}
        >
          <Network size={15} />
          <span>1. Adaptive Router &amp; Semantic Cache</span>
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "serving" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("serving")}
        >
          <Server size={15} />
          <span>2. vLLM KV-Cache &amp; GPU Break-Even</span>
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "replay" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("replay")}
        >
          <Activity size={15} />
          <span>3. 100-Request Workload Replay &amp; FinOps</span>
        </button>
      </nav>

      {/* ACTIVE TAB VIEW */}
      <main className="main-content">
        {activeTab === "router" && (
          <RouterPlaygroundTab
            endpoints={catalog?.endpoints ?? []}
            presets={catalog?.presets ?? []}
            prompt={prompt}
            policy={policy}
            cacheEnabled={cacheEnabled}
            cacheThreshold={cacheThreshold}
            ttftSlaMs={ttftSlaMs}
            faults={faults}
            cacheSize={cacheSize}
            loading={routeLoading}
            result={routeResult}
            onPromptChange={setPrompt}
            onPolicyChange={(nextPolicy) => {
              setPolicy(nextPolicy);
              void executeRoute({ policy: nextPolicy });
            }}
            onCacheEnabledChange={(nextEnabled) => {
              setCacheEnabled(nextEnabled);
              void executeRoute({ cacheEnabled: nextEnabled });
            }}
            onCacheThresholdChange={setCacheThreshold}
            onTtftSlaChange={setTtftSlaMs}
            onCycleFault={handleCycleFault}
            onSetFaultPreset={handleSetFaultPreset}
            onSelectPreset={handleSelectPreset}
            onRunRoute={() => void executeRoute()}
            onResetCache={() => void handleResetCache()}
          />
        )}

        {activeTab === "serving" && (
          <ServingCapacityTab
            models={catalog?.serving_models ?? []}
            gpuClusters={catalog?.gpu_clusters ?? []}
            params={servingParams}
            result={servingResult}
            loading={servingLoading}
            onChangeParams={handleServingChange}
          />
        )}

        {activeTab === "replay" && (
          <TrafficReplayTab
            params={replayParams}
            result={replayResult}
            loading={replayLoading}
            onChangeParams={handleReplayParamChange}
            onRunSimulation={() => void executeReplay(replayParams)}
          />
        )}
      </main>
    </div>
  );
}
