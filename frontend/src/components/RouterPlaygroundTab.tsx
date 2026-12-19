import React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Play,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Zap,
} from "lucide-react";
import type {
  FaultMode,
  ModelEndpoint,
  PromptPreset,
  RouteResponse,
  RoutingPolicy,
} from "../types";

interface RouterPlaygroundTabProps {
  endpoints: ModelEndpoint[];
  presets: PromptPreset[];
  prompt: string;
  policy: RoutingPolicy;
  cacheEnabled: boolean;
  cacheThreshold: number;
  ttftSlaMs: number;
  faults: Record<string, FaultMode>;
  cacheSize: number;
  loading: boolean;
  result: RouteResponse | null;
  onPromptChange: (val: string) => void;
  onPolicyChange: (val: RoutingPolicy) => void;
  onCacheEnabledChange: (val: boolean) => void;
  onCacheThresholdChange: (val: number) => void;
  onTtftSlaChange: (val: number) => void;
  onCycleFault: (endpointId: string) => void;
  onSetFaultPreset: (mode: "clear" | "frontier_outage") => void;
  onSelectPreset: (preset: PromptPreset) => void;
  onRunRoute: () => void;
  onResetCache: () => void;
}

const POLICY_OPTIONS: { id: RoutingPolicy; label: string; desc: string }[] = [
  { id: "balanced", label: "Balanced Utility", desc: "Pareto quality / cost / TTFT" },
  { id: "cost_optimized", label: "Cost-Optimized", desc: "Lowest $/1M tokens at quality floor" },
  { id: "latency_sla", label: "Latency-SLA", desc: "Enforces strict TTFT SLA ceiling" },
  { id: "quality_first", label: "Quality-First", desc: "Frontier reasoning priority" },
];

function formatUsd(val: number): string {
  if (val === 0) return "$0.0000";
  if (val < 0.001) return `$${val.toFixed(6)}`;
  return `$${val.toFixed(4)}`;
}

function faultLabel(mode: FaultMode): string {
  if (mode === "rate_limit_429") return "429 Rate Limit";
  if (mode === "region_outage_503") return "503 Outage";
  return "Healthy";
}

export const RouterPlaygroundTab: React.FC<RouterPlaygroundTabProps> = ({
  endpoints,
  presets,
  prompt,
  policy,
  cacheEnabled,
  cacheThreshold,
  ttftSlaMs,
  faults,
  cacheSize,
  loading,
  result,
  onPromptChange,
  onPolicyChange,
  onCacheEnabledChange,
  onCacheThresholdChange,
  onTtftSlaChange,
  onCycleFault,
  onSetFaultPreset,
  onSelectPreset,
  onRunRoute,
  onResetCache,
}) => {
  const activeFaultCount = Object.values(faults).filter((f) => f !== "healthy").length;

  return (
    <div className="tab-grid-two-col">
      {/* LEFT CONTROL COLUMN */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <Sparkles size={17} className="text-sky" />
              Gateway Request &amp; Routing Policy
            </h2>
            <p className="panel-subtitle">
              Test prompt complexity scoring, 256-dim semantic caching, and multi-cloud circuit-breaker failover.
            </p>
          </div>
          <span className="badge badge-sky mono">6 Multi-Cloud Endpoints</span>
        </div>

        {/* Preset Pills */}
        <div className="control-block">
          <div className="control-label-row">
            <span className="control-label">Quick Enterprise Presets</span>
            <span className="text-muted text-xs">Click to load &amp; route</span>
          </div>
          <div className="pill-bar">
            {presets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className={`pill-btn ${prompt === preset.prompt ? "pill-btn-active" : ""}`}
                onClick={() => onSelectPreset(preset)}
                title={preset.expected_behavior}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        {/* Prompt Input */}
        <div className="control-block">
          <div className="control-label-row">
            <label htmlFor="gateway-prompt" className="control-label">
              Incoming LLM Prompt
            </label>
            <span className="mono text-xs text-muted">{prompt.trim().split(/\s+/).filter(Boolean).length} words</span>
          </div>
          <textarea
            id="gateway-prompt"
            className="prompt-textarea"
            rows={4}
            value={prompt}
            onChange={(e) => onPromptChange(e.target.value)}
            placeholder="Enter an enterprise prompt or pick a preset above..."
          />
        </div>

        {/* Routing Policy */}
        <div className="control-block">
          <span className="control-label">Adaptive Routing Policy</span>
          <div className="policy-grid">
            {POLICY_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`policy-card ${policy === opt.id ? "policy-card-active" : ""}`}
                onClick={() => onPolicyChange(opt.id)}
              >
                <span className="policy-card-title">{opt.label}</span>
                <span className="policy-card-desc">{opt.desc}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Semantic Cache & TTFT SLA Sliders */}
        <div className="control-block sliders-two-col">
          <div className="slider-box">
            <div className="control-label-row">
              <span className="control-label">
                <Database size={14} className="text-emerald" /> Semantic Cache Threshold
              </span>
              <span className="mono text-emerald font-semibold">{cacheThreshold.toFixed(2)} cos</span>
            </div>
            <input
              type="range"
              min={0.78}
              max={0.96}
              step={0.01}
              value={cacheThreshold}
              onChange={(e) => onCacheThresholdChange(parseFloat(e.target.value))}
              className="range-slider"
              aria-label="Semantic cache cosine threshold"
            />
            <div className="slider-meta-row">
              <label className="checkbox-inline">
                <input
                  type="checkbox"
                  checked={cacheEnabled}
                  onChange={(e) => onCacheEnabledChange(e.target.checked)}
                />
                <span>Cache Enabled ({cacheSize} vectors)</span>
              </label>
              <button
                type="button"
                className="link-btn"
                onClick={onResetCache}
                title="Reset cache to 12 pre-warmed enterprise queries"
              >
                <RotateCcw size={12} /> Reset
              </button>
            </div>
          </div>

          <div className="slider-box">
            <div className="control-label-row">
              <span className="control-label">
                <Zap size={14} className="text-sky" /> Target TTFT SLA
              </span>
              <span className="mono text-sky font-semibold">{ttftSlaMs} ms</span>
            </div>
            <input
              type="range"
              min={150}
              max={600}
              step={25}
              value={ttftSlaMs}
              onChange={(e) => onTtftSlaChange(parseInt(e.target.value, 10))}
              className="range-slider"
              aria-label="Target TTFT SLA milliseconds"
            />
            <div className="slider-meta-row">
              <span className="text-xs text-muted">Penalizes models above SLA</span>
              <span className="mono text-xs text-muted">150–600 ms</span>
            </div>
          </div>
        </div>

        {/* Circuit-Breaker Fault Injection */}
        <div className="control-block">
          <div className="control-label-row">
            <span className="control-label">
              <ShieldAlert size={14} className="text-amber" /> Circuit-Breaker Fault Injection
              {activeFaultCount > 0 && (
                <span className="badge badge-rose mono">{activeFaultCount} faulted</span>
              )}
            </span>
            <div className="inline-actions">
              <button
                type="button"
                className="mini-btn mini-btn-warn"
                onClick={() => onSetFaultPreset("frontier_outage")}
              >
                Trip Bedrock + Azure
              </button>
              <button
                type="button"
                className="mini-btn"
                onClick={() => onSetFaultPreset("clear")}
                disabled={activeFaultCount === 0}
              >
                Clear Faults
              </button>
            </div>
          </div>
          <p className="text-xs text-muted" style={{ margin: "0 0 8px" }}>
            Click any endpoint card to cycle <span className="mono">Healthy → 429 Rate Limit → 503 Outage</span>.
          </p>
          <div className="fault-grid">
            {endpoints.map((ep) => {
              const state: FaultMode = faults[ep.id] || "healthy";
              return (
                <button
                  key={ep.id}
                  type="button"
                  className={`fault-card fault-${state}`}
                  onClick={() => onCycleFault(ep.id)}
                >
                  <div className="fault-card-top">
                    <span className="fault-ep-name">{ep.name}</span>
                    <span className={`fault-pill fault-pill-${state}`}>{faultLabel(state)}</span>
                  </div>
                  <div className="fault-card-sub">
                    <span>{ep.cloud}</span>
                    <span className="mono">{ep.base_ttft_ms}ms • ${ep.output_cost_per_1m}/1M</span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Execute Button */}
        <div className="action-row">
          <button
            type="button"
            className="primary-btn"
            onClick={onRunRoute}
            disabled={loading || prompt.trim().length < 2}
          >
            <Play size={15} />
            {loading ? "Routing Prompt..." : "Route Prompt Through Gateway"}
          </button>
        </div>
      </section>

      {/* RIGHT TELEMETRY & TRACE COLUMN */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <Cpu size={17} className="text-violet" />
              Live Routing Decision &amp; Waterfall Trace
            </h2>
            <p className="panel-subtitle">
              Inspect cache cosine match, circuit-breaker failover cascade, and 6-provider utility scoring.
            </p>
          </div>
          {result && <span className="badge badge-muted mono">{result.request_id}</span>}
        </div>

        {!result ? (
          <div className="empty-state">
            <p>Submit a prompt or select a preset to inspect live gateway routing telemetry.</p>
          </div>
        ) : (
          <div className="result-stack">
            {/* Hero Outcome Banner */}
            <div
              className={`outcome-banner ${
                result.all_providers_failed
                  ? "outcome-degraded"
                  : result.served_from_cache
                  ? "outcome-cache"
                  : result.failover_triggered
                  ? "outcome-failover"
                  : "outcome-routed"
              }`}
            >
              <div className="outcome-left">
                <div className="outcome-badge-row">
                  {result.all_providers_failed ? (
                    <span className="badge badge-rose">
                      <AlertTriangle size={12} /> ALL PROVIDERS CIRCUIT-OPEN
                    </span>
                  ) : result.served_from_cache ? (
                    <span className="badge badge-emerald">
                      <Database size={12} /> SEMANTIC CACHE HIT
                    </span>
                  ) : result.failover_triggered ? (
                    <span className="badge badge-amber">
                      <ShieldAlert size={12} /> FAILOVER RECOVERED ({result.failover_hops}{" "}
                      {result.failover_hops === 1 ? "HOP" : "HOPS"})
                    </span>
                  ) : (
                    <span className="badge badge-sky">
                      <CheckCircle2 size={12} /> PRIMARY ROUTE SELECTED
                    </span>
                  )}
                  <span className="badge badge-violet mono">
                    {result.complexity.tier.replace("_", " ")} ({result.complexity.score.toFixed(2)})
                  </span>
                </div>
                <h3 className="outcome-title">{result.selected_endpoint_name}</h3>
                <p className="outcome-meta">
                  {result.selected_provider} • {result.selected_cloud}
                  {result.served_from_cache && result.cache.matched_origin_model
                    ? ` • Warmed by ${result.cache.matched_origin_model}`
                    : ""}
                  {result.failover_triggered
                    ? ` • +${result.failover_overhead_ms}ms failover overhead`
                    : ""}
                </p>
              </div>
              <div className="outcome-right">
                <div className="outcome-savings-val mono">
                  {result.cost_saved_pct.toFixed(1)}%
                </div>
                <div className="outcome-savings-lbl">Saved vs Frontier</div>
              </div>
            </div>

            {/* 4 KPI Cards */}
            <div className="kpi-grid-4">
              <div className="kpi-card">
                <span className="kpi-label">TTFT Latency</span>
                <span
                  className={`kpi-value mono ${
                    result.served_from_cache
                      ? "text-emerald"
                      : result.ttft_ms <= ttftSlaMs
                      ? "text-sky"
                      : "text-amber"
                  }`}
                >
                  {result.ttft_ms.toFixed(1)} ms
                </span>
                <span className="kpi-sub">Total: {result.total_latency_ms.toFixed(1)} ms</span>
              </div>

              <div className="kpi-card">
                <span className="kpi-label">Actual Request Cost</span>
                <span className="kpi-value mono text-emerald">{formatUsd(result.actual_cost_usd)}</span>
                <span className="kpi-sub">
                  Frontier: {formatUsd(result.baseline_frontier_cost_usd)}
                </span>
              </div>

              <div className="kpi-card">
                <span className="kpi-label">Cache Cosine Match</span>
                <span
                  className={`kpi-value mono ${
                    result.cache.hit ? "text-emerald" : "text-secondary"
                  }`}
                >
                  {result.cache.enabled ? result.cache.best_similarity.toFixed(3) : "OFF"}
                </span>
                <span className="kpi-sub">
                  {result.cache.hit
                    ? `Hit in ${result.cache.lookup_latency_ms}ms`
                    : result.cache.inserted_new_entry
                    ? `Miss -> Indexed (${result.cache.cache_size_after} vecs)`
                    : `Threshold: ${result.cache.threshold.toFixed(2)}`}
                </span>
              </div>

              <div className="kpi-card">
                <span className="kpi-label">Token Estimate</span>
                <span className="kpi-value mono text-violet">
                  {result.complexity.estimated_input_tokens}/{result.complexity.estimated_output_tokens}
                </span>
                <span className="kpi-sub">in / out tokens</span>
              </div>
            </div>

            {/* Waterfall Execution Trace */}
            <div className="subpanel">
              <div className="subpanel-header">
                <h3>Cache &amp; Circuit-Breaker Execution Waterfall</h3>
                <span className="mono text-xs text-muted">{result.waterfall.length} pipeline stages</span>
              </div>
              <div className="waterfall-list">
                {result.waterfall.map((step) => {
                  const maxLat = Math.max(...result.waterfall.map((s) => s.latency_ms), 10);
                  const barPct = Math.max(4, Math.min(100, (step.latency_ms / maxLat) * 100));
                  return (
                    <div key={step.step_index} className="waterfall-row">
                      <div className="waterfall-head">
                        <div className="waterfall-stage-group">
                          <span className="mono waterfall-idx">0{step.step_index}</span>
                          <span className="waterfall-stage">{step.stage}</span>
                          <span className={`wf-status wf-status-${step.status}`}>
                            {step.status.replace("_", " ")}
                          </span>
                        </div>
                        <span className="mono waterfall-lat">{step.latency_ms.toFixed(1)} ms</span>
                      </div>
                      <div className="waterfall-target">{step.target}</div>
                      <div className="waterfall-detail">{step.detail}</div>
                      <div className="waterfall-bar-track">
                        <div
                          className={`waterfall-bar-fill wf-fill-${step.status}`}
                          style={{ width: `${barPct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Response Preview */}
            <div className="subpanel">
              <div className="subpanel-header">
                <h3>Gateway Response Preview</h3>
                <span className="text-xs text-muted">
                  {result.served_from_cache ? "Served directly from semantic vector cache" : "Live inference simulation"}
                </span>
              </div>
              <p className="response-preview-text">{result.response_preview}</p>
              {result.complexity.signals.length > 0 && (
                <div className="pill-bar" style={{ marginTop: 10 }}>
                  {result.complexity.signals.map((sig) => (
                    <span key={sig} className="signal-chip mono">
                      {sig}
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Provider Utility Scoring Table */}
            <div className="subpanel">
              <div className="subpanel-header">
                <h3>Multi-Cloud Provider Utility Ranking</h3>
                <span className="text-xs text-muted">Policy: {result.policy.replace("_", " ")}</span>
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Endpoint</th>
                      <th>Cloud</th>
                      <th>State</th>
                      <th>TTFT</th>
                      <th>Est. Cost</th>
                      <th>Quality</th>
                      <th>Utility</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.provider_scores.map((row) => (
                      <tr
                        key={row.endpoint_id}
                        className={
                          row.selected
                            ? "row-selected"
                            : row.failed_over
                            ? "row-failed"
                            : ""
                        }
                      >
                        <td className="mono">{row.rank}</td>
                        <td>
                          <div className="cell-strong">{row.name}</div>
                          <div className="cell-sub">{row.provider}</div>
                        </td>
                        <td>
                          <span className="cloud-tag">{row.cloud}</span>
                        </td>
                        <td>
                          <span className={`fault-pill fault-pill-${row.fault_state}`}>
                            {row.selected
                              ? "Selected"
                              : row.failed_over
                              ? `Tripped (${row.fault_state === "rate_limit_429" ? "429" : "503"})`
                              : faultLabel(row.fault_state)}
                          </span>
                        </td>
                        <td className={`mono ${row.meets_ttft_sla ? "text-emerald" : "text-amber"}`}>
                          {row.estimated_ttft_ms.toFixed(0)}ms
                        </td>
                        <td className="mono">{formatUsd(row.estimated_cost_usd)}</td>
                        <td className="mono">{(row.quality_index * 100).toFixed(0)}</td>
                        <td className="mono text-sky">{row.utility_score.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
