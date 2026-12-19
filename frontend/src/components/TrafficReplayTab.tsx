import React from "react";
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Database,
  DollarSign,
  Play,
  ShieldCheck,
} from "lucide-react";
import type {
  RoutingPolicy,
  TrafficSimPayload,
  TrafficSimResponse,
} from "../types";

interface TrafficReplayTabProps {
  params: TrafficSimPayload;
  result: TrafficSimResponse | null;
  loading: boolean;
  onChangeParams: (next: Partial<TrafficSimPayload>) => void;
  onRunSimulation: () => void;
}

const VOLUME_PRESETS = [
  { label: "50k / day", value: 50_000 },
  { label: "100k / day", value: 100_000 },
  { label: "250k / day", value: 250_000 },
  { label: "1M / day", value: 1_000_000 },
  { label: "5M / day", value: 5_000_000 },
];

const POLICY_PILLS: { id: RoutingPolicy; label: string }[] = [
  { id: "balanced", label: "Balanced" },
  { id: "cost_optimized", label: "Cost-Optimized" },
  { id: "latency_sla", label: "Latency-SLA" },
  { id: "quality_first", label: "Quality-First" },
];

function formatMoney(val: number): string {
  if (val >= 1_000_000) return `$${(val / 1_000_000).toFixed(2)}M`;
  if (val >= 10_000) return `$${(val / 1_000).toFixed(1)}k`;
  return `$${val.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
}

export const TrafficReplayTab: React.FC<TrafficReplayTabProps> = ({
  params,
  result,
  loading,
  onChangeParams,
  onRunSimulation,
}) => {
  return (
    <div className="replay-layout">
      {/* TOP CONTROL BAR PANEL */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <Activity size={17} className="text-sky" />
              100-Request Mixed-Complexity Workload Replay &amp; FinOps Audit
            </h2>
            <p className="panel-subtitle">
              Replays 100 enterprise prompts (32% FAQ, 28% SQL/Code, 24% Multi-Doc RAG, 16% Deep Reasoning) head-to-head across 3 strategies.
            </p>
          </div>
          <button
            type="button"
            className="primary-btn primary-btn-compact"
            onClick={onRunSimulation}
            disabled={loading}
          >
            <Play size={14} />
            {loading ? "Replaying 100 Reqs..." : "Run 100-Request Replay"}
          </button>
        </div>

        <div className="replay-controls-grid">
          <div className="slider-box">
            <span className="control-label">InferenceMesh Policy</span>
            <div className="pill-bar" style={{ marginTop: 8 }}>
              {POLICY_PILLS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`pill-btn ${params.policy === p.id ? "pill-btn-active" : ""}`}
                  onClick={() => onChangeParams({ policy: p.id })}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="slider-box">
            <div className="control-label-row">
              <span className="control-label">Semantic Repeat Rate</span>
              <span className="mono text-emerald font-semibold">
                {Math.round(params.semantic_repeat_rate * 100)}%
              </span>
            </div>
            <input
              type="range"
              min={0.05}
              max={0.65}
              step={0.05}
              value={params.semantic_repeat_rate}
              onChange={(e) => onChangeParams({ semantic_repeat_rate: parseFloat(e.target.value) })}
              className="range-slider"
              aria-label="Semantic repeat rate"
            />
            <span className="text-xs text-muted">Share of paraphrased / recurring enterprise intents</span>
          </div>

          <div className="slider-box">
            <div className="control-label-row">
              <span className="control-label">Transient Provider Fault Rate</span>
              <span className="mono text-amber font-semibold">
                {Math.round(params.provider_fault_rate * 100)}%
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={0.24}
              step={0.02}
              value={params.provider_fault_rate}
              onChange={(e) => onChangeParams({ provider_fault_rate: parseFloat(e.target.value) })}
              className="range-slider"
              aria-label="Provider 429/503 fault injection rate"
            />
            <span className="text-xs text-muted">Injected 429 rate limits &amp; 503 regional blips</span>
          </div>

          <div className="slider-box">
            <span className="control-label">Monthly Scale Projection</span>
            <div className="pill-bar" style={{ marginTop: 8 }}>
              {VOLUME_PRESETS.map((v) => (
                <button
                  key={v.value}
                  type="button"
                  className={`pill-btn mono ${params.daily_request_volume === v.value ? "pill-btn-emerald" : ""}`}
                  onClick={() => onChangeParams({ daily_request_volume: v.value })}
                >
                  {v.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {result && (
        <>
          {/* 4 HEADLINE FINOPS & SLA CALLOUTS */}
          <div className="kpi-grid-4">
            <div className="kpi-card kpi-card-highlight">
              <span className="kpi-label">
                <DollarSign size={13} className="text-emerald" /> Monthly Spend Reduction
              </span>
              <span className="kpi-value mono text-emerald">{result.headline_savings_pct.toFixed(1)}%</span>
              <span className="kpi-sub">vs All-Frontier Claude Sonnet 4</span>
            </div>

            <div className="kpi-card">
              <span className="kpi-label">Projected Monthly Saved</span>
              <span className="kpi-value mono text-sky">
                {formatMoney(result.headline_monthly_saved_usd)}/mo
              </span>
              <span className="kpi-sub">
                at {(result.daily_request_volume / 1000).toLocaleString()}k req/day
              </span>
            </div>

            <div className="kpi-card">
              <span className="kpi-label">
                <Database size={13} className="text-violet" /> Semantic Cache Hit Rate
              </span>
              <span className="kpi-value mono text-violet">{result.headline_cache_hit_pct.toFixed(1)}%</span>
              <span className="kpi-sub">Served in &lt;4 ms at $0.0000</span>
            </div>

            <div className="kpi-card">
              <span className="kpi-label">
                <ShieldCheck size={13} className="text-emerald" /> InferenceMesh SLA Pass
              </span>
              <span className="kpi-value mono text-emerald">{result.headline_sla_pass_pct.toFixed(1)}%</span>
              <span className="kpi-sub">0 unhandled 429/503 errors</span>
            </div>
          </div>

          {/* 3-STRATEGY COMPARISON TABLE */}
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">
                  <BarChart3 size={17} className="text-violet" />
                  3-Strategy FinOps &amp; SLA Benchmark Comparison
                </h2>
                <p className="panel-subtitle">
                  Identical 100-request workload evaluated under All-Frontier, Static Single-Model, and InferenceMesh.
                </p>
              </div>
              <span className="badge badge-emerald mono">TTFT SLA &lt;= {params.ttft_sla_ms} ms</span>
            </div>

            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Routing Strategy</th>
                    <th>P50 TTFT</th>
                    <th>P95 TTFT</th>
                    <th>Cache Hit %</th>
                    <th>Failovers / Errors</th>
                    <th>SLA Pass %</th>
                    <th>Quality</th>
                    <th>Monthly Spend</th>
                    <th>Savings</th>
                  </tr>
                </thead>
                <tbody>
                  {result.strategies.map((strat) => {
                    const isMesh = strat.strategy_id === "inferencemesh";
                    return (
                      <tr key={strat.strategy_id} className={isMesh ? "row-selected" : ""}>
                        <td>
                          <div className="cell-strong">
                            {isMesh && <CheckCircle2 size={13} className="text-emerald inline-icon" />}{" "}
                            {strat.strategy_name}
                          </div>
                          <div className="cell-sub">{strat.description}</div>
                        </td>
                        <td className="mono">{strat.p50_ttft_ms.toFixed(1)} ms</td>
                        <td className={`mono ${strat.p95_ttft_ms <= params.ttft_sla_ms ? "text-emerald" : "text-amber"}`}>
                          {strat.p95_ttft_ms.toFixed(1)} ms
                        </td>
                        <td className="mono text-sky">{strat.cache_hit_rate_pct.toFixed(1)}%</td>
                        <td className="mono">
                          <span className="text-emerald">{strat.failover_recoveries} rec</span>
                          {" / "}
                          <span className={strat.unhandled_errors > 0 ? "text-rose" : "text-muted"}>
                            {strat.unhandled_errors} err
                          </span>
                        </td>
                        <td className={`mono ${strat.sla_pass_rate_pct >= 90 ? "text-emerald" : "text-rose"}`}>
                          {strat.sla_pass_rate_pct.toFixed(1)}%
                        </td>
                        <td className="mono">{(strat.avg_quality_index * 100).toFixed(1)}</td>
                        <td className="mono cell-strong">{formatMoney(strat.projected_monthly_usd)}</td>
                        <td className="mono text-emerald">
                          {strat.monthly_savings_vs_frontier_pct > 0
                            ? `-${strat.monthly_savings_vs_frontier_pct.toFixed(1)}%`
                            : "Baseline"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* DISTRIBUTION + CATEGORY BREAKDOWN TWO-COL */}
          <div className="tab-grid-two-col">
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Provider Traffic Distribution</h2>
                  <p className="panel-subtitle">Share of 100 replayed requests handled by Semantic Cache &amp; each model.</p>
                </div>
              </div>
              <div className="dist-list">
                {result.provider_distribution.map((item) => (
                  <div key={item.target_id} className="dist-row">
                    <div className="dist-head">
                      <div className="dist-name-wrap">
                        <span className="cell-strong">{item.label}</span>
                        <span className="cloud-tag">{item.cloud}</span>
                      </div>
                      <div className="dist-stats mono">
                        <span>{item.request_count} reqs ({item.share_pct.toFixed(0)}%)</span>
                        <span className="text-muted">• {item.avg_ttft_ms.toFixed(0)}ms</span>
                      </div>
                    </div>
                    <div className="dist-bar-track">
                      <div
                        className={`dist-bar-fill token-${item.color_token}`}
                        style={{ width: `${Math.max(item.share_pct > 0 ? 3 : 0, item.share_pct)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Workload Category Economics</h2>
                  <p className="panel-subtitle">Latency, semantic cache absorption, and primary model per intent class.</p>
                </div>
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Category</th>
                      <th>Reqs</th>
                      <th>Cache Hits</th>
                      <th>Avg TTFT</th>
                      <th>Top Target</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.category_breakdown.map((cat) => (
                      <tr key={cat.category}>
                        <td className="cell-strong">{cat.category}</td>
                        <td className="mono">{cat.count}</td>
                        <td className="mono text-emerald">{cat.cache_hits}</td>
                        <td className="mono text-sky">{cat.avg_ttft_ms.toFixed(1)} ms</td>
                        <td className="text-xs">{cat.top_model}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>

          {/* SAMPLE REQUEST LOG */}
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Replay Request Audit Log (Sample 16 / 100)</h2>
                <p className="panel-subtitle">Per-request routing target, semantic cache hit status, circuit failover, and cost delta.</p>
              </div>
            </div>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Category</th>
                    <th>Prompt Snippet</th>
                    <th>Routed Target</th>
                    <th>TTFT</th>
                    <th>Cost vs Frontier</th>
                  </tr>
                </thead>
                <tbody>
                  {result.sample_requests.map((row) => (
                    <tr key={row.seq}>
                      <td className="mono text-muted">{row.seq}</td>
                      <td>
                        <span className="cloud-tag">{row.category}</span>
                      </td>
                      <td className="snippet-cell">{row.prompt_snippet}</td>
                      <td>
                        <div className="target-badge-row">
                          <span className="cell-strong">{row.routed_target}</span>
                          {row.served_from_cache && <span className="badge badge-emerald">CACHE</span>}
                          {row.failover_triggered && <span className="badge badge-amber">FAILOVER</span>}
                        </div>
                      </td>
                      <td className="mono text-sky">{row.ttft_ms.toFixed(1)} ms</td>
                      <td className="mono">
                        <span className="text-emerald">${row.cost_usd.toFixed(5)}</span>
                        <span className="text-muted"> / ${row.frontier_cost_usd.toFixed(4)}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
